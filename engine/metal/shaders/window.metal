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

// ============================================================================
// Extended General SQL Window Compute Shaders (metal_window_ext.mm -> Metal GPU)
// Covers FULL_PARTITION TG reduction, row-parallel ROW_NUMBER/NTILE/LAG/LEAD/FIRST/LAST,
// per-partition general SQL frames (ROWS/RANGE/GROUPS, EXCLUDE, IGNORE NULLS, FILTER,
// I128, VARCHAR, AVG_TIME_TZ, AVG_INTERVAL), and 2-pass GPU VARCHAR gather.
// ============================================================================
struct WinExtColDesc {
    ulong data;
    ulong offs;
    ulong lens;
    ulong valid;
    ulong codes;
    ulong dictValid;
    ulong indexedIds;
    uint dtype;
    uint width;
    uint isDict;
    uint isVarchar;
    uint hasIndexed;
    uint physRows;
};

struct WinExtCfg {
    uint count;
    uint numParts;
    uint func;
    uint frame;
    uint outDtype;
    uint outWidth;
    uint outIsVarchar;
    uint excludeKind;
    uint ignoreNulls;
    uint filtered;
    uint hasDefault;
    uint integerAvg;
    uint startKind;
    uint endKind;
    uint offsetIsFloat;
    uint ordDesc;
    uint rangeHasOffset;
    uint hasPayloadBits;
    long lagLeadOffset;
    ulong defaultBits;
    ulong avgScaleBits;
    long startOffsetI64;
    long endOffsetI64;
    ulong startOffsetF64;
    ulong endOffsetF64;
    WinExtColDesc valCol;
    WinExtColDesc ordCol;
};

constant long kWextI64Max = 9223372036854775807l;
constant long kWextI64Min = (-9223372036854775807l - 1l);
constant long kWextUsPerDay = 86400000000l;
constant long kWextTimeTzBias = 57599l;

inline bool wextBit(device const ulong *bits, uint r) {
    return ((bits[r >> 6u] >> (r & 63u)) & 1ul) != 0ul;
}

inline bool wextSf64IsNan(SoftF64 x) {
    return (x.bits & ~sf64_sign) > sf64_inf;
}

inline bool wextSf64Le(SoftF64 a, SoftF64 b) {
    if (wextSf64IsNan(a) || wextSf64IsNan(b)) return false;
    return f64_cmp_total_order(a, b) <= 0;
}

inline bool wextSf64Ge(SoftF64 a, SoftF64 b) {
    if (wextSf64IsNan(a) || wextSf64IsNan(b)) return false;
    return f64_cmp_total_order(a, b) >= 0;
}

inline bool wextCheckedAddI64(long a, long b, thread long &out) {
    if ((b > 0l && a > kWextI64Max - b) || (b < 0l && a < kWextI64Min - b)) return false;
    out = as_type<long>(as_type<ulong>(a) + as_type<ulong>(b)); return true;
}

inline bool wextCheckedSubI64(long a, long b, thread long &out) {
    if ((b > 0l && a < kWextI64Min + b) || (b < 0l && a > kWextI64Max + b)) return false;
    out = as_type<long>(as_type<ulong>(a) - as_type<ulong>(b)); return true;
}

inline bool wextCheckedAddI32(int a, int b, thread int &out) {
    long s = long(a) + long(b);
    if (s < -2147483648l || s > 2147483647l) return false;
    out = int(s); return true;
}

inline bool wextCheckedMulI64(long a, long b, thread long &out) {
    bool ovf = false;
    MetalI128 p = i128_mul(i128_from_i64(a), i128_from_i64(b), ovf);
    if (ovf || p.hi != (as_type<long>(p.lo) >> 63)) return false;
    out = as_type<long>(p.lo); return true;
}

inline bool wextResolveRow(WinExtColDesc c, uint r, thread uint &srOut) {
    if (c.hasIndexed) {
        int idx = ((device const int *)c.indexedIds)[r];
        if (idx < 0 || (c.physRows != 0u && uint(idx) >= c.physRows)) return false;
        srOut = uint(idx);
        return true;
    }
    srOut = r;
    return true;
}

inline bool wextIsNull(WinExtColDesc c, uint r) {
    uint sr = 0u;
    if (!wextResolveRow(c, r, sr)) return true;
    if (c.valid && !wextBit((device const ulong *)c.valid, sr)) return true;
    if (c.isVarchar && c.isDict) {
        uint code = ((device const uint *)c.codes)[sr];
        if (code == 0xFFFFFFFFu) return true;
        if (c.dictValid && !wextBit((device const ulong *)c.dictValid, code)) return true;
    }
    return false;
}

inline bool wextReadStr(WinExtColDesc c, uint r, device const uchar * thread &ptrOut, thread uint &lenOut) {
    uint sr = 0u;
    if (!wextResolveRow(c, r, sr)) return false;
    if (c.valid && !wextBit((device const ulong *)c.valid, sr)) return false;
    uint idx = sr;
    if (c.isDict) {
        idx = ((device const uint *)c.codes)[sr];
        if (idx == 0xFFFFFFFFu) return false;
        if (c.dictValid && !wextBit((device const ulong *)c.dictValid, idx)) return false;
    }
    device const uint *offs = (device const uint *)c.offs;
    uint off = offs[idx];
    uint len = c.lens ? ((device const uint *)c.lens)[idx] : (offs[idx + 1u] - off);
    if (len > 0u && !c.data) return false;
    ptrOut = (len > 0u) ? ((device const uchar *)c.data + off) : nullptr;
    lenOut = len;
    return true;
}

inline ulong wextReadRawU64(WinExtColDesc c, uint r) {
    uint sr = 0u;
    if (!wextResolveRow(c, r, sr)) return 0ul;
    return win_read((device const uchar *)c.data, sr, c.width);
}

inline MetalI128 wextReadI128(WinExtColDesc c, uint r) {
    uint sr = 0u;
    if (!wextResolveRow(c, r, sr)) return MetalI128{0ul, 0l};
    if (c.dtype == 12u) return ((device const MetalI128 *)c.data)[sr];
    ulong raw = win_read((device const uchar *)c.data, sr, c.width);
    return win_integer(raw, c.dtype, c.width);
}

inline SoftF64 wextReadF64(WinExtColDesc c, uint r) {
    if (c.dtype == 12u) {
        MetalI128 x = wextReadI128(c, r);
        if (x.hi == -1l) return f64_sub(SoftF64{f64_from_u64(~x.lo).bits | sf64_sign}, f64_from_u64(1ul));
        return f64_add(f64_from_u64(x.lo), f64_mul(f64_from_i64(x.hi), SoftF64{0x43f0000000000000ul}));
    }
    ulong raw = wextReadRawU64(c, r);
    if (c.dtype == 8u) return f64_from_f32(as_type<float>(uint(raw)));
    if (c.dtype == 9u) return SoftF64{raw};
    if (c.dtype < 4u) return f64_from_i64(as_type<long>(win_integer(raw, c.dtype, c.width).lo));
    return f64_from_u64(raw);
}

inline int wextCmpNonNull(WinExtColDesc c, uint ra, uint rb) {
    if (c.isVarchar) {
        device const uchar *pa = nullptr; device const uchar *pb = nullptr;
        uint la = 0u, lb = 0u;
        wextReadStr(c, ra, pa, la); wextReadStr(c, rb, pb, lb);
        uint m = min(la, lb);
        for (uint i = 0u; i < m; ++i) if (pa[i] != pb[i]) return (pa[i] < pb[i]) ? -1 : 1;
        return int(la > lb) - int(la < lb);
    }
    if (c.dtype == 12u) return i128_cmp(wextReadI128(c, ra), wextReadI128(c, rb));
    if (c.dtype == 8u || c.dtype == 9u) return f64_cmp_total_order(wextReadF64(c, ra), wextReadF64(c, rb));
    if (c.dtype <= 3u) {
        long a = as_type<long>(wextReadI128(c, ra).lo), b = as_type<long>(wextReadI128(c, rb).lo);
        return int(a > b) - int(a < b);
    }
    ulong a = wextReadRawU64(c, ra), b = wextReadRawU64(c, rb);
    return int(a > b) - int(a < b);
}

inline long wextAverageTicks(MetalI128 sum, ulong count) {
    bool neg = (sum.hi < 0l);
    MetalI128 mag = neg ? i128_neg(sum) : sum;
    MetalI128 rem; bool ovf = false;
    MetalI128 q = u128_divmod(mag, i128_from_u64(count), rem, ovf);
    ulong res = neg ? (0ul - q.lo) : (q.lo + ulong(rem.lo > (count >> 1u)));
    return as_type<long>(res);
}

inline long wextNormalizeTimeTz(ulong bits) {
    long off = kWextTimeTzBias - long(bits & 0xFFFFFFul);
    long utc = long(bits >> 24u) - off * 1000000l;
    long t = utc % kWextUsPerDay;
    return (t < 0l) ? (t + kWextUsPerDay) : t;
}

inline ulong wextEncodeTimeTzUtc(long ticks) {
    return (as_type<ulong>(ticks) << 24u) | ulong(kWextTimeTzBias);
}

struct WextIvSum { int months; int days; long micros; };

inline bool wextAddInterval(thread WextIvSum &sum, MetalI128 iv) {
    long up = long(as_type<ulong>(iv.hi) >> 32u);
    long mo = (iv.hi < 0l) ? (up - 4294967296l) : up;
    long da = long(uint(iv.hi)) - 2147483648l;
    long mi = (iv.lo >= (1ul << 63u)) ? long(iv.lo - (1ul << 63u)) : (kWextI64Min + long(iv.lo));
    WextIvSum nxt;
    if (!wextCheckedAddI32(sum.months, int(mo), nxt.months) ||
        !wextCheckedAddI32(sum.days, int(da), nxt.days) ||
        !wextCheckedAddI64(sum.micros, mi, nxt.micros)) return false;
    sum = nxt; return true;
}

inline bool wextAverageInterval(WextIvSum sum, ulong count, thread MetalI128 &out) {
    if (count == 0ul || count > 0xFFFFFFFFul) return false;
    long n = long(count);
    long monthDays = (long(sum.months) % n) * 30l;
    long days = long(sum.days) / n + monthDays / n;
    long dayRem = long(sum.days) % n + monthDays % n;
    long carry = 0l;
    if (!wextCheckedMulI64(dayRem, kWextUsPerDay, carry)) return false;
    long micros = 0l;
    if (!wextCheckedAddI64(sum.micros / n, sum.micros % n, micros) ||
        !wextCheckedAddI64(micros, carry / n, micros) ||
        days < -2147483648l || days > 2147483647l) return false;
    long bdays = long(int(days)) + 2147483648l;
    out = MetalI128{as_type<ulong>(micros) ^ (1ul << 63u), long(int(long(sum.months) / n)) * 4294967296l + bdays};
    return true;
}

inline bool wextExcluded(uint idx, uint excludeKind, uint pos, uint peer, uint peerEnd) {
    if (excludeKind == 1u) return idx == pos;
    if (excludeKind == 2u) return idx >= peer && idx < peerEnd;
    if (excludeKind == 3u) return idx >= peer && idx < peerEnd && idx != pos;
    return false;
}

inline bool wextRangeInBound(WinExtColDesc ordCol, uint curRow, uint candRow,
                             uint boundKind, bool isEnd, constant WinExtCfg &cfg) {
    if (wextIsNull(ordCol, curRow)) return wextIsNull(ordCol, candRow);
    if (wextIsNull(ordCol, candRow)) return false;
    SoftF64 curV = wextReadF64(ordCol, curRow);
    SoftF64 candV = wextReadF64(ordCol, candRow);
    SoftF64 off = cfg.offsetIsFloat
        ? SoftF64{isEnd ? cfg.endOffsetF64 : cfg.startOffsetF64}
        : f64_from_i64(isEnd ? cfg.endOffsetI64 : cfg.startOffsetI64);
    SoftF64 delta = cfg.ordDesc ? f64_sub(curV, candV) : f64_sub(candV, curV);
    SoftF64 negOff = SoftF64{off.bits ^ sf64_sign};
    if (boundKind == 1u) return isEnd ? wextSf64Le(delta, negOff) : wextSf64Ge(delta, negOff);
    if (boundKind == 3u) return isEnd ? wextSf64Le(delta, off) : wextSf64Ge(delta, off);
    return true;
}

// Kernel 1: Mark partition boundary heads for GPU select_nonzero compaction
kernel void win_ext_part_bounds(device const uchar *heads [[buffer(0)]],
                                device uchar *partFlags [[buffer(1)]],
                                constant uint &count [[buffer(2)]],
                                uint r [[thread_position_in_grid]]) {
    if (r >= count) return;
    partFlags[r] = (r == 0u || (heads[r] & 2u) != 0u) ? 1u : 0u;
}

// Kernel 2: 128-lane threadgroup-parallel FULL_PARTITION reduction & broadcast
kernel void win_ext_full_agg_tg(device const uint *ids [[buffer(0)]],
                                device const uint *partStarts [[buffer(1)]],
                                device const ulong *filterBits [[buffer(2)]],
                                device uchar *outData [[buffer(3)]],
                                device uint *outSrcRows [[buffer(4)]],
                                device uchar *flags [[buffer(5)]],
                                device atomic_uint *errCode [[buffer(6)]],
                                constant WinExtCfg &cfg [[buffer(7)]],
                                uint p [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
    threadgroup ulong sLo[128];
    threadgroup ulong sHi[128];
    threadgroup ulong sCnt[128];
    threadgroup uint sPos[128];
    threadgroup uint sRow[128];
    if (p >= cfg.numParts) return;
    uint begin = partStarts[p];
    uint stop = (p + 1u < cfg.numParts) ? partStarts[p + 1u] : cfg.count;
    uint func = cfg.func;
    bool isMinMax = (func == 8u || func == 9u || func == 16u || func == 17u);
    bool isFirstLast = (func == 12u || func == 13u);
    bool isMax = (func == 9u || func == 17u);

    ulong lo = 0ul, hi = 0ul, cnt = 0ul;
    uint bestPos = (func == 13u) ? 0u : 0xFFFFFFFFu;
    uint bestRow = 0xFFFFFFFFu;
    bool hasBest = false;

    for (uint pos = begin + lane; pos < stop; pos += 128u) {
        uint sr = ids[pos];
        if (isFirstLast) {
            if (cfg.ignoreNulls && wextIsNull(cfg.valCol, sr)) continue;
            if (!hasBest || (func == 12u ? (pos < bestPos) : (pos > bestPos))) {
                hasBest = true; bestPos = pos; bestRow = sr;
            }
            continue;
        }
        if (cfg.filtered && !wextBit(filterBits, sr)) continue;
        if (func == 11u) { ++cnt; continue; }
        if (wextIsNull(cfg.valCol, sr)) continue;
        if (func == 10u) { ++cnt; continue; }
        if (isMinMax) {
            if (!hasBest) { hasBest = true; bestPos = pos; bestRow = sr; }
            else {
                int c = wextCmpNonNull(cfg.valCol, sr, bestRow);
                if ((isMax ? (c > 0) : (c < 0)) || (c == 0 && pos < bestPos)) { bestPos = pos; bestRow = sr; }
            }
        } else if (func == 6u || (func == 7u && !cfg.integerAvg && cfg.outDtype != 3u)) {
            lo = f64_add(SoftF64{lo}, wextReadF64(cfg.valCol, sr)).bits;
            ++cnt;
        } else {
            MetalI128 addV = (func == 18u)
                ? i128_from_i64(wextNormalizeTimeTz(wextReadRawU64(cfg.valCol, sr)))
                : wextReadI128(cfg.valCol, sr);
            bool ovf = false;
            MetalI128 nxt = i128_add(u128_words(lo, hi), addV, ovf);
            if (ovf) atomic_store_explicit(&errCode[0], 8u, memory_order_relaxed);
            lo = nxt.lo; hi = as_type<ulong>(nxt.hi); ++cnt;
        }
    }
    sLo[lane] = lo; sHi[lane] = hi; sCnt[lane] = cnt;
    sPos[lane] = hasBest ? bestPos : 0xFFFFFFFFu;
    sRow[lane] = hasBest ? bestRow : 0xFFFFFFFFu;
    for (uint step = 64u; step != 0u; step >>= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < step) {
            if (isMinMax || isFirstLast) {
                uint rRow = sRow[lane + step], rPos = sPos[lane + step];
                if (rRow != 0xFFFFFFFFu) {
                    bool take = !hasBest;
                    if (!take) {
                        if (isFirstLast) take = (func == 12u) ? (rPos < bestPos) : (rPos > bestPos);
                        else {
                            int c = wextCmpNonNull(cfg.valCol, rRow, bestRow);
                            take = (isMax ? (c > 0) : (c < 0)) || (c == 0 && rPos < bestPos);
                        }
                    }
                    if (take) { hasBest = true; bestRow = rRow; bestPos = rPos; }
                }
                sRow[lane] = hasBest ? bestRow : 0xFFFFFFFFu;
                sPos[lane] = hasBest ? bestPos : 0xFFFFFFFFu;
            } else if (func == 10u || func == 11u) {
                cnt += sCnt[lane + step]; sCnt[lane] = cnt;
            } else if (func == 6u || (func == 7u && !cfg.integerAvg && cfg.outDtype != 3u)) {
                if (sCnt[lane + step] != 0ul) {
                    lo = (cnt == 0ul) ? sLo[lane + step] : f64_add(SoftF64{lo}, SoftF64{sLo[lane + step]}).bits;
                    cnt += sCnt[lane + step];
                }
                sLo[lane] = lo; sCnt[lane] = cnt;
            } else {
                if (sCnt[lane + step] != 0ul) {
                    bool ovf = false;
                    MetalI128 nxt = i128_add(u128_words(lo, hi), u128_words(sLo[lane + step], sHi[lane + step]), ovf);
                    if (ovf) atomic_store_explicit(&errCode[0], 8u, memory_order_relaxed);
                    lo = nxt.lo; hi = as_type<ulong>(nxt.hi); cnt += sCnt[lane + step];
                }
                sLo[lane] = lo; sHi[lane] = hi; sCnt[lane] = cnt;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool present = false;
    ulong outLo = 0ul, outHi = 0ul;
    uint chosenRow = 0u;
    if (isFirstLast) {
        uint hr = sRow[0];
        if (hr != 0xFFFFFFFFu && !wextIsNull(cfg.valCol, hr)) {
            present = true; chosenRow = hr;
            if (!cfg.outIsVarchar) {
                if (cfg.outDtype == 12u) { MetalI128 x = wextReadI128(cfg.valCol, hr); outLo = x.lo; outHi = as_type<ulong>(x.hi); }
                else outLo = wextReadRawU64(cfg.valCol, hr);
            }
        }
    } else if (isMinMax) {
        uint hr = sRow[0];
        if (hr != 0xFFFFFFFFu) {
            present = true; chosenRow = hr;
            if (func == 16u || func == 17u) outLo = as_type<ulong>(long(int(hr)));
            else if (!cfg.outIsVarchar) {
                if (cfg.outDtype == 12u) { MetalI128 x = wextReadI128(cfg.valCol, hr); outLo = x.lo; outHi = as_type<ulong>(x.hi); }
                else outLo = wextReadRawU64(cfg.valCol, hr);
            }
        }
    } else if (func == 10u || func == 11u) {
        present = true; outLo = sCnt[0];
    } else if (sCnt[0] != 0ul) {
        present = true;
        ulong tc = sCnt[0];
        if (func == 5u) { outLo = sLo[0]; outHi = sHi[0]; }
        else if (cfg.integerAvg) outLo = win_integer_average(u128_words(sLo[0], sHi[0]), uint(tc), cfg.avgScaleBits).bits;
        else if (func == 7u && cfg.outDtype == 3u) outLo = as_type<ulong>(wextAverageTicks(u128_words(sLo[0], sHi[0]), tc));
        else if (func == 18u) outLo = wextEncodeTimeTzUtc(wextAverageTicks(u128_words(sLo[0], sHi[0]), tc));
        else {
            SoftF64 res = (func == 7u) ? f64_div(SoftF64{sLo[0]}, f64_from_u64(tc)) : SoftF64{sLo[0]};
            outLo = (cfg.outDtype == 8u) ? ulong(as_type<uint>(f64_to_f32(res))) : res.bits;
        }
    }
    for (uint pos = begin + lane; pos < stop; pos += 128u) {
        uint row = ids[pos];
        flags[row] = present ? 1u : 0u;
        if (cfg.outIsVarchar) outSrcRows[row] = chosenRow;
        else win_write(outData, row, cfg.outWidth, outLo, outHi);
    }
}

// Kernel 3: 1-thread-per-row parallel evaluation (ROW_NUMBER, NTILE, !ignoreNulls LAG/LEAD, !ignoreNulls ROWS FIRST/LAST)
kernel void win_ext_row_parallel(device const uint *ids [[buffer(0)]],
                                 device const uint *partStarts [[buffer(1)]],
                                 device uchar *outData [[buffer(2)]],
                                 device uint *outSrcRows [[buffer(3)]],
                                 device uchar *flags [[buffer(4)]],
                                 device atomic_uint *errCode [[buffer(5)]],
                                 constant WinExtCfg &cfg [[buffer(6)]],
                                 uint pos [[thread_position_in_grid]]) {
    if (pos >= cfg.count) return;
    // Binary search largest p such that partStarts[p] <= pos
    uint lo = 0u, hi = cfg.numParts;
    while (lo + 1u < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        if (partStarts[mid] <= pos) lo = mid; else hi = mid;
    }
    uint begin = partStarts[lo];
    uint stop = (lo + 1u < cfg.numParts) ? partStarts[lo + 1u] : cfg.count;
    uint partSize = stop - begin;
    uint row = ids[pos];
    uint func = cfg.func;
    bool present = false;
    ulong outLo = 0ul, outHi = 0ul;
    uint chosenRow = 0u;

    if (func == 0u) {
        present = true; outLo = ulong(pos - begin + 1u);
    } else if (func == 22u) {
        if (!wextIsNull(cfg.valCol, row)) {
            long b = as_type<long>(wextReadRawU64(cfg.valCol, row));
            if (b <= 0l) { atomic_store_explicit(&errCode[0], 11u, memory_order_relaxed); return; }
            ulong idx = ulong(pos - begin), B = ulong(b), ps = ulong(partSize);
            if (B >= ps) outLo = idx + 1ul;
            else {
                ulong q = ps / B, rem = ps % B, thresh = rem * (q + 1ul);
                outLo = (idx < thresh) ? (idx / (q + 1ul) + 1ul) : (rem + (idx - thresh) / q + 1ul);
            }
            present = true;
        }
    } else if (func == 3u || func == 4u || func == 14u || func == 15u) {
        bool offsetRows = (func == 14u || func == 15u);
        bool isLead = (func == 4u || func == 15u);
        if (offsetRows && wextIsNull(cfg.valCol, row)) {
            present = true; outLo = as_type<ulong>(-2l);
        } else {
            long shift = offsetRows ? as_type<long>(wextReadRawU64(cfg.valCol, row)) : cfg.lagLeadOffset;
            long targetPos = -1l;
            if (offsetRows) {
                long local = long(pos - begin), tgt = 0l;
                bool ok = isLead ? wextCheckedAddI64(local, shift, tgt) : wextCheckedSubI64(local, shift, tgt);
                if (!ok) { atomic_store_explicit(&errCode[0], 9u, memory_order_relaxed); return; }
                if (tgt >= 0l && tgt < long(partSize)) targetPos = long(begin) + tgt;
            } else {
                long tp = long(pos) + (isLead ? shift : -shift);
                if (tp >= long(begin) && tp < long(stop)) targetPos = tp;
            }
            if (targetPos < 0l) {
                if (offsetRows) { present = true; outLo = as_type<ulong>(-1l); }
                else if (cfg.hasDefault && !cfg.outIsVarchar) { present = true; outLo = cfg.defaultBits; }
            } else {
                uint src = ids[uint(targetPos)];
                if (offsetRows) { present = true; outLo = as_type<ulong>(long(int(src))); }
                else if (!wextIsNull(cfg.valCol, src)) {
                    present = true; chosenRow = src;
                    if (!cfg.outIsVarchar) {
                        if (cfg.outDtype == 12u) { MetalI128 x = wextReadI128(cfg.valCol, src); outLo = x.lo; outHi = as_type<ulong>(x.hi); }
                        else outLo = wextReadRawU64(cfg.valCol, src);
                    }
                }
            }
        }
    } else if (func == 12u || func == 13u) {
        uint lower = begin, limit = (cfg.frame == 0u) ? stop : (pos + 1u);
        if (cfg.frame == 4u) {
            long span = long(stop - begin);
            long sOff = long(min(ulong(cfg.startOffsetI64), ulong(span)));
            long eOff = long(min(ulong(cfg.endOffsetI64), ulong(span)));
            long s = (cfg.startKind == 0u) ? long(begin) : ((cfg.startKind == 4u) ? long(stop)
                   : (long(pos) + ((cfg.startKind == 1u) ? -sOff : ((cfg.startKind == 3u) ? sOff : 0l))));
            long e = (cfg.endKind == 0u) ? long(begin) : ((cfg.endKind == 4u) ? long(stop)
                   : (long(pos) + ((cfg.endKind == 1u) ? -eOff : ((cfg.endKind == 3u) ? eOff : 0l)) + 1l));
            lower = uint(clamp(s, long(begin), long(stop)));
            limit = uint(clamp(e, long(begin), long(stop)));
            if (lower > limit) lower = limit;
        }
        if (lower < limit) {
            uint src = ids[(func == 12u) ? lower : (limit - 1u)];
            if (!wextIsNull(cfg.valCol, src)) {
                present = true; chosenRow = src;
                if (!cfg.outIsVarchar) {
                    if (cfg.outDtype == 12u) { MetalI128 x = wextReadI128(cfg.valCol, src); outLo = x.lo; outHi = as_type<ulong>(x.hi); }
                    else outLo = wextReadRawU64(cfg.valCol, src);
                }
            }
        }
    }
    flags[row] = present ? 1u : 0u;
    if (cfg.outIsVarchar) outSrcRows[row] = chosenRow;
    else win_write(outData, row, cfg.outWidth, outLo, outHi);
}

// Kernel 4: Per-partition general SQL window evaluator (RANK, DENSE_RANK, PERCENT_RANK,
// CUME_DIST, IGNORE NULLS, NTH_ROW_ID, bounded ROWS/RANGE/GROUPS, EXCLUDE, FILTER, I128, VARCHAR)
kernel void win_ext_eval_parts(device const uint *ids [[buffer(0)]],
                               device const uchar *heads [[buffer(1)]],
                               device const uint *partStarts [[buffer(2)]],
                               device const ulong *filterBits [[buffer(3)]],
                               device uchar *outData [[buffer(4)]],
                               device uint *outSrcRows [[buffer(5)]],
                               device uchar *flags [[buffer(6)]],
                               device atomic_uint *errCode [[buffer(7)]],
                               constant WinExtCfg &cfg [[buffer(8)]],
                               uint p [[thread_position_in_grid]]) {
    if (p >= cfg.numParts) return;
    uint begin = partStarts[p];
    uint stop = (p + 1u < cfg.numParts) ? partStarts[p + 1u] : cfg.count;
    uint partSize = stop - begin;
    uint func = cfg.func;
    uint peer = begin, peerEnd = begin, dense = 0u;

    uint runHi = begin;
    MetalI128 runI128 = {0ul, 0l};
    SoftF64 runF64 = {0ul};
    WextIvSum runIv = {0, 0, 0l};
    ulong runCnt = 0ul;
    bool runHasBest = false;
    uint runBestRow = 0u;

    for (uint pos = begin; pos < stop; ++pos) {
        if (pos == peerEnd) {
            peer = pos; ++dense; ++peerEnd;
            while (peerEnd < stop && heads[peerEnd] == 0u) ++peerEnd;
        }
        uint row = ids[pos];
        uint lower = begin, limit = stop;
        if (cfg.frame == 1u) { lower = begin; limit = pos + 1u; }
        else if (cfg.frame == 2u) { lower = begin; limit = peerEnd; }
        else if (cfg.frame == 4u) {
            long span = long(stop - begin);
            long sOff = long(min(ulong(cfg.startOffsetI64), ulong(span)));
            long eOff = long(min(ulong(cfg.endOffsetI64), ulong(span)));
            long s = (cfg.startKind == 0u) ? long(begin) : ((cfg.startKind == 4u) ? long(stop)
                   : (long(pos) + ((cfg.startKind == 1u) ? -sOff : ((cfg.startKind == 3u) ? sOff : 0l))));
            long e = (cfg.endKind == 0u) ? long(begin) : ((cfg.endKind == 4u) ? long(stop)
                   : (long(pos) + ((cfg.endKind == 1u) ? -eOff : ((cfg.endKind == 3u) ? eOff : 0l)) + 1l));
            lower = uint(clamp(s, long(begin), long(stop)));
            limit = uint(clamp(e, long(begin), long(stop)));
        } else if (cfg.frame == 6u) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint kind = (pass == 0u) ? cfg.startKind : cfg.endKind;
                long dist = (pass == 0u) ? cfg.startOffsetI64 : cfg.endOffsetI64;
                uint edge = peer;
                if (kind == 0u) edge = begin;
                else if (kind == 4u) edge = stop;
                else if (kind == 2u || dist == 0l) edge = (pass == 1u) ? peerEnd : peer;
                else {
                    bool underflow = false;
                    long rem = dist;
                    while (rem > 0l) {
                        if (kind == 1u) {
                            if (edge == begin) { underflow = true; break; }
                            --edge; while (edge > begin && heads[edge] == 0u) --edge;
                        } else {
                            ++edge; while (edge < stop && heads[edge] == 0u) ++edge;
                            if (edge == stop) break;
                        }
                        --rem;
                    }
                    if (underflow) edge = begin;
                    else if (pass == 1u && edge < stop) { ++edge; while (edge < stop && heads[edge] == 0u) ++edge; }
                }
                if (pass == 0u) lower = edge; else limit = edge;
            }
        } else if (cfg.frame == 5u) {
            if (cfg.startKind == 0u) lower = begin;
            else if (cfg.startKind == 2u) lower = peer;
            else { lower = begin; while (lower < stop && !wextRangeInBound(cfg.ordCol, row, ids[lower], cfg.startKind, false, cfg)) ++lower; }
            if (cfg.endKind == 4u) limit = stop;
            else if (cfg.endKind == 2u) limit = peerEnd;
            else { limit = stop; while (limit > begin && !wextRangeInBound(cfg.ordCol, row, ids[limit - 1u], cfg.endKind, true, cfg)) --limit; }
        }
        if (lower > limit) lower = limit;

        bool present = false;
        ulong outLo = 0ul, outHi = 0ul;
        uint chosenRow = 0u;

        if (func == 0u) { present = true; outLo = ulong(pos - begin + 1u); }
        else if (func == 1u) { present = true; outLo = ulong(peer - begin + 1u); }
        else if (func == 2u) { present = true; outLo = ulong(dense); }
        else if (func == 20u || func == 21u) {
            present = true;
            uint num = (func == 20u ? peer : peerEnd) - begin;
            uint den = partSize - uint(func == 20u);
            outLo = (den != 0u) ? f64_div(f64_from_u64(ulong(num)), f64_from_u64(ulong(den))).bits : 0ul;
        } else if (func == 3u || func == 4u || func == 14u || func == 15u) {
            bool offsetRows = (func == 14u || func == 15u), isLead = (func == 4u || func == 15u);
            if (offsetRows && wextIsNull(cfg.valCol, row)) { present = true; outLo = as_type<ulong>(-2l); }
            else {
                long shift = offsetRows ? as_type<long>(wextReadRawU64(cfg.valCol, row)) : cfg.lagLeadOffset;
                long targetPos = -1l;
                if (offsetRows) {
                    long local = long(pos - begin), tgt = 0l;
                    bool ok = isLead ? wextCheckedAddI64(local, shift, tgt) : wextCheckedSubI64(local, shift, tgt);
                    if (!ok) { atomic_store_explicit(&errCode[0], 9u, memory_order_relaxed); return; }
                    if (!cfg.hasPayloadBits || shift == 0l) {
                        if (tgt >= 0l && tgt < long(partSize)) targetPos = long(begin) + tgt;
                    } else {
                        bool fwd = (shift > 0l) == isLead;
                        ulong steps = (shift > 0l) ? ulong(shift) : (0ul - ulong(shift));
                        if (fwd) {
                            for (uint k = pos + 1u; k < stop; ++k) if (wextBit(filterBits, ids[k]) && --steps == 0ul) { targetPos = long(k); break; }
                        } else {
                            for (long k = long(pos) - 1l; k >= long(begin); --k) if (wextBit(filterBits, ids[uint(k)]) && --steps == 0ul) { targetPos = k; break; }
                        }
                    }
                } else if (cfg.ignoreNulls) {
                    long ss = isLead ? shift : -shift;
                    if (ss == 0l) targetPos = long(pos);
                    else if (ss > 0l) {
                        long rem = ss;
                        for (uint k = pos + 1u; k < stop; ++k) if (!wextIsNull(cfg.valCol, ids[k]) && --rem == 0l) { targetPos = long(k); break; }
                    } else {
                        long rem = -ss;
                        for (long k = long(pos) - 1l; k >= long(begin); --k) if (!wextIsNull(cfg.valCol, ids[uint(k)]) && --rem == 0l) { targetPos = k; break; }
                    }
                } else {
                    long tp = long(pos) + (isLead ? shift : -shift);
                    if (tp >= long(begin) && tp < long(stop)) targetPos = tp;
                }
                if (targetPos < 0l) {
                    if (offsetRows) { present = true; outLo = as_type<ulong>(-1l); }
                    else if (cfg.hasDefault && !cfg.outIsVarchar) { present = true; outLo = cfg.defaultBits; }
                } else {
                    uint src = ids[uint(targetPos)];
                    if (offsetRows) { present = true; outLo = as_type<ulong>(long(int(src))); }
                    else if (!wextIsNull(cfg.valCol, src)) {
                        present = true; chosenRow = src;
                        if (!cfg.outIsVarchar) {
                            if (cfg.outDtype == 12u) { MetalI128 x = wextReadI128(cfg.valCol, src); outLo = x.lo; outHi = as_type<ulong>(x.hi); }
                            else outLo = wextReadRawU64(cfg.valCol, src);
                        }
                    }
                }
            }
        } else if (func == 12u || func == 13u) {
            if (func == 12u) {
                for (uint k = lower; k < limit; ++k) {
                    if (wextExcluded(k, cfg.excludeKind, pos, peer, peerEnd)) continue;
                    uint src = ids[k];
                    if (cfg.ignoreNulls && wextIsNull(cfg.valCol, src)) continue;
                    if (!wextIsNull(cfg.valCol, src)) {
                        present = true; chosenRow = src;
                        if (!cfg.outIsVarchar) {
                            if (cfg.outDtype == 12u) { MetalI128 x = wextReadI128(cfg.valCol, src); outLo = x.lo; outHi = as_type<ulong>(x.hi); }
                            else outLo = wextReadRawU64(cfg.valCol, src);
                        }
                    }
                    break;
                }
            } else {
                for (uint k = limit; k > lower; --k) {
                    uint idx = k - 1u;
                    if (wextExcluded(idx, cfg.excludeKind, pos, peer, peerEnd)) continue;
                    uint src = ids[idx];
                    if (cfg.ignoreNulls && wextIsNull(cfg.valCol, src)) continue;
                    if (!wextIsNull(cfg.valCol, src)) {
                        present = true; chosenRow = src;
                        if (!cfg.outIsVarchar) {
                            if (cfg.outDtype == 12u) { MetalI128 x = wextReadI128(cfg.valCol, src); outLo = x.lo; outHi = as_type<ulong>(x.hi); }
                            else outLo = wextReadRawU64(cfg.valCol, src);
                        }
                    }
                    break;
                }
            }
        } else if (func == 23u) {
            present = true; outLo = as_type<ulong>(-1l);
            if (!wextIsNull(cfg.valCol, row)) {
                long nth = as_type<long>(wextReadRawU64(cfg.valCol, row));
                if (nth > 0l) {
                    long seen = 0l;
                    for (uint k = lower; k < limit; ++k) {
                        if (wextExcluded(k, cfg.excludeKind, pos, peer, peerEnd)) continue;
                        if (cfg.hasPayloadBits && !wextBit(filterBits, ids[k])) continue;
                        if (++seen == nth) { outLo = as_type<ulong>(long(int(ids[k]))); break; }
                    }
                }
            }
        } else if (func == 8u || func == 9u || func == 16u || func == 17u) {
            bool isMax = (func == 9u || func == 17u);
            uint bestRow = 0u;
            if (cfg.excludeKind == 0u && lower == begin) {
                if (limit < runHi) { runHi = begin; runHasBest = false; }
                while (runHi < limit) {
                    uint src = ids[runHi++];
                    if ((cfg.filtered && !wextBit(filterBits, src)) || wextIsNull(cfg.valCol, src)) continue;
                    if (!runHasBest) { runHasBest = true; runBestRow = src; }
                    else { int c = wextCmpNonNull(cfg.valCol, src, runBestRow); if (isMax ? (c > 0) : (c < 0)) runBestRow = src; }
                }
                present = runHasBest; bestRow = runBestRow;
            } else {
                for (uint k = lower; k < limit; ++k) {
                    if (wextExcluded(k, cfg.excludeKind, pos, peer, peerEnd)) continue;
                    uint src = ids[k];
                    if ((cfg.filtered && !wextBit(filterBits, src)) || wextIsNull(cfg.valCol, src)) continue;
                    if (!present) { present = true; bestRow = src; }
                    else { int c = wextCmpNonNull(cfg.valCol, src, bestRow); if (isMax ? (c > 0) : (c < 0)) bestRow = src; }
                }
            }
            if (present) {
                if (func == 16u || func == 17u) outLo = as_type<ulong>(long(int(bestRow)));
                else if (cfg.outIsVarchar) chosenRow = bestRow;
                else if (cfg.outDtype == 12u) { MetalI128 x = wextReadI128(cfg.valCol, bestRow); outLo = x.lo; outHi = as_type<ulong>(x.hi); }
                else outLo = wextReadRawU64(cfg.valCol, bestRow);
            }
        } else if (func == 10u || func == 11u) {
            ulong cnt = 0ul;
            if (cfg.excludeKind == 0u && lower == begin) {
                if (limit < runHi) { runHi = begin; runCnt = 0ul; }
                while (runHi < limit) {
                    uint src = ids[runHi++];
                    if (cfg.filtered && !wextBit(filterBits, src)) continue;
                    if (func == 10u && wextIsNull(cfg.valCol, src)) continue;
                    ++runCnt;
                }
                cnt = runCnt;
            } else {
                for (uint k = lower; k < limit; ++k) {
                    if (wextExcluded(k, cfg.excludeKind, pos, peer, peerEnd)) continue;
                    uint src = ids[k];
                    if (cfg.filtered && !wextBit(filterBits, src)) continue;
                    if (func == 10u && wextIsNull(cfg.valCol, src)) continue;
                    ++cnt;
                }
            }
            present = true; outLo = cnt;
        } else if (func == 5u || cfg.integerAvg || (func == 7u && cfg.outDtype == 3u) || func == 18u) {
            MetalI128 sum = {0ul, 0l}; ulong cnt = 0ul;
            if (cfg.excludeKind == 0u && lower == begin) {
                if (limit < runHi) { runHi = begin; runI128 = {0ul, 0l}; runCnt = 0ul; }
                while (runHi < limit) {
                    uint src = ids[runHi++];
                    if ((cfg.filtered && !wextBit(filterBits, src)) || wextIsNull(cfg.valCol, src)) continue;
                    MetalI128 av = (func == 18u) ? i128_from_i64(wextNormalizeTimeTz(wextReadRawU64(cfg.valCol, src))) : wextReadI128(cfg.valCol, src);
                    bool ovf = false; runI128 = i128_add(runI128, av, ovf);
                    if (ovf) { atomic_store_explicit(&errCode[0], 8u, memory_order_relaxed); return; }
                    ++runCnt;
                }
                sum = runI128; cnt = runCnt;
            } else {
                for (uint k = lower; k < limit; ++k) {
                    if (wextExcluded(k, cfg.excludeKind, pos, peer, peerEnd)) continue;
                    uint src = ids[k];
                    if ((cfg.filtered && !wextBit(filterBits, src)) || wextIsNull(cfg.valCol, src)) continue;
                    MetalI128 av = (func == 18u) ? i128_from_i64(wextNormalizeTimeTz(wextReadRawU64(cfg.valCol, src))) : wextReadI128(cfg.valCol, src);
                    bool ovf = false; sum = i128_add(sum, av, ovf);
                    if (ovf) { atomic_store_explicit(&errCode[0], 8u, memory_order_relaxed); return; }
                    ++cnt;
                }
            }
            if (cnt != 0ul) {
                present = true;
                if (func == 5u) { outLo = sum.lo; outHi = as_type<ulong>(sum.hi); }
                else if (cfg.integerAvg) outLo = win_integer_average(sum, uint(cnt), cfg.avgScaleBits).bits;
                else if (func == 18u) outLo = wextEncodeTimeTzUtc(wextAverageTicks(sum, cnt));
                else outLo = as_type<ulong>(wextAverageTicks(sum, cnt));
            }
        } else if (func == 6u || func == 7u) {
            SoftF64 sum = {0ul}; ulong cnt = 0ul;
            if (cfg.excludeKind == 0u && lower == begin) {
                if (limit < runHi) { runHi = begin; runF64 = {0ul}; runCnt = 0ul; }
                while (runHi < limit) {
                    uint src = ids[runHi++];
                    if ((cfg.filtered && !wextBit(filterBits, src)) || wextIsNull(cfg.valCol, src)) continue;
                    runF64 = f64_add(runF64, wextReadF64(cfg.valCol, src)); ++runCnt;
                }
                sum = runF64; cnt = runCnt;
            } else {
                for (uint k = lower; k < limit; ++k) {
                    if (wextExcluded(k, cfg.excludeKind, pos, peer, peerEnd)) continue;
                    uint src = ids[k];
                    if ((cfg.filtered && !wextBit(filterBits, src)) || wextIsNull(cfg.valCol, src)) continue;
                    sum = f64_add(sum, wextReadF64(cfg.valCol, src)); ++cnt;
                }
            }
            if (cnt != 0ul) {
                present = true;
                SoftF64 res = (func == 7u) ? f64_div(sum, f64_from_u64(cnt)) : sum;
                outLo = (cfg.outDtype == 8u) ? ulong(as_type<uint>(f64_to_f32(res))) : res.bits;
            }
        } else if (func == 19u) {
            WextIvSum isum = {0, 0, 0l}; ulong cnt = 0ul;
            if (cfg.excludeKind == 0u && lower == begin) {
                if (limit < runHi) { runHi = begin; runIv = {0, 0, 0l}; runCnt = 0ul; }
                while (runHi < limit) {
                    uint src = ids[runHi++];
                    if ((cfg.filtered && !wextBit(filterBits, src)) || wextIsNull(cfg.valCol, src)) continue;
                    if (!wextAddInterval(runIv, wextReadI128(cfg.valCol, src))) { atomic_store_explicit(&errCode[0], 10u, memory_order_relaxed); return; }
                    ++runCnt;
                }
                isum = runIv; cnt = runCnt;
            } else {
                for (uint k = lower; k < limit; ++k) {
                    if (wextExcluded(k, cfg.excludeKind, pos, peer, peerEnd)) continue;
                    uint src = ids[k];
                    if ((cfg.filtered && !wextBit(filterBits, src)) || wextIsNull(cfg.valCol, src)) continue;
                    if (!wextAddInterval(isum, wextReadI128(cfg.valCol, src))) { atomic_store_explicit(&errCode[0], 10u, memory_order_relaxed); return; }
                    ++cnt;
                }
            }
            if (cnt != 0ul) {
                MetalI128 avg = {0ul, 0l};
                if (!wextAverageInterval(isum, cnt, avg)) { atomic_store_explicit(&errCode[0], 10u, memory_order_relaxed); return; }
                present = true; outLo = avg.lo; outHi = as_type<ulong>(avg.hi);
            }
        }
        flags[row] = present ? 1u : 0u;
        if (cfg.outIsVarchar) outSrcRows[row] = chosenRow;
        else win_write(outData, row, cfg.outWidth, outLo, outHi);
    }
}

// Kernel 5: 2-pass VARCHAR gather Pass 1 (measure output string lengths)
kernel void win_ext_varchar_gather_len(device const uint *srcRows [[buffer(0)]],
                                       device const uchar *flags [[buffer(1)]],
                                       device ulong *sizesOut [[buffer(2)]],
                                       constant WinExtCfg &cfg [[buffer(3)]],
                                       uint r [[thread_position_in_grid]]) {
    if (r == 0u) sizesOut[cfg.count] = 0ul;
    if (r >= cfg.count) return;
    ulong len = 0ul;
    if (flags[r] != 0u) {
        device const uchar *sp = nullptr; uint sl = 0u;
        if (wextReadStr(cfg.valCol, srcRows[r], sp, sl)) len = ulong(sl);
    }
    sizesOut[r] = len;
}

// Kernel 6: 2-pass VARCHAR gather Pass 2 (parallel copy to outChars)
kernel void win_ext_varchar_gather_copy(device const uint *srcRows [[buffer(0)]],
                                        device const uchar *flags [[buffer(1)]],
                                        device const ulong *starts [[buffer(2)]],
                                        device const uint *lens [[buffer(3)]],
                                        device uchar *outChars [[buffer(4)]],
                                        constant WinExtCfg &cfg [[buffer(5)]],
                                        uint r [[thread_position_in_grid]]) {
    if (r >= cfg.count || flags[r] == 0u) return;
    uint len = lens[r];
    if (len == 0u) return;
    device const uchar *sp = nullptr; uint sl = 0u;
    if (!wextReadStr(cfg.valCol, srcRows[r], sp, sl)) return;
    device uchar *dp = outChars + starts[r];
    for (uint i = 0u; i < len; ++i) dp[i] = sp[i];
}
