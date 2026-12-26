// Fast Metal 4 grouped aggregation kernels:
// 1. L2-resident / global 64b/256b Bitmask COUNT(DISTINCT) + fused standard aggs (0/1/2 numeric & 1 varchar keys)
// 2. Compact hash-tagged high-cardinality grouped agg + fused GPU Top-K threshold filter (zero full sort)
// 3. Fast hash-grouped rowGroupBuf assignment + auto small-span bitmask distinct for COUNT(DISTINCT)

inline ulong afHash64(ulong x) {
    x += 0x9e3779b97f4a7c15ul;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ul;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebul;
    return x ^ (x >> 31u);
}

inline ulong afHashKeys(ulong k0, ulong k1, uint nkeys, uint nullMask) {
    ulong h = afHash64(k0 ^ (ulong(nullMask) * 0x517cc1b727220a95ul));
    if (nkeys > 1u) {
        h = afHash64(h ^ afHash64(k1 + 0x9e3779b97f4a7c15ul));
    }
    return h;
}

inline uint afTag32(ulong h) {
    uint t = uint(h ^ (h >> 32u));
    return t ? t : 1u;
}

inline ulong afStrHash64(device const uchar *data, uint byteCount, uint beg, uint len) {
    ulong h = 0x9e3779b97f4a7c15ul ^ (ulong(len) * 0xbf58476d1ce4e5b9ul);
    uint i = 0u;
    uint chunksEnd = len & ~7u;
    uint safeEnd = byteCount & ~7u;
    if (chunksEnd > 0u && beg + chunksEnd <= safeEnd) {
        device const ulong *d64 = (device const ulong *)data;
        uint shift = (beg & 7u) * 8u;
        uint wordIdx = beg >> 3u;
        if (shift == 0u) {
            for (; i < chunksEnd; i += 8u, ++wordIdx) {
                ulong w = d64[wordIdx];
                h = (h ^ w) * 0x9e3779b185ebca87ul;
                h ^= h >> 31u;
            }
        } else {
            uint invShift = 64u - shift;
            ulong prev = d64[wordIdx];
            for (; i < chunksEnd; i += 8u) {
                ulong next = d64[++wordIdx];
                ulong w = (prev >> shift) | (next << invShift);
                prev = next;
                h = (h ^ w) * 0x9e3779b185ebca87ul;
                h ^= h >> 31u;
            }
        }
    } else if (chunksEnd > 0u) {
        for (; i < chunksEnd; i += 8u) {
            uint p = beg + i;
            ulong w = ulong(data[p]) | (ulong(data[p + 1u]) << 8u) |
                      (ulong(data[p + 2u]) << 16u) | (ulong(data[p + 3u]) << 24u) |
                      (ulong(data[p + 4u]) << 32u) | (ulong(data[p + 5u]) << 40u) |
                      (ulong(data[p + 6u]) << 48u) | (ulong(data[p + 7u]) << 56u);
            h = (h ^ w) * 0x9e3779b185ebca87ul;
            h ^= h >> 31u;
        }
    }
    for (; i < len; ++i) {
        h = (h ^ ulong(data[beg + i])) * 0x100000001b3ul;
    }
    h = (h ^ (h >> 33u)) * 0xff51afd7ed558ccdul;
    h = (h ^ (h >> 33u)) * 0xc4ceb9fe1a85ec53ul;
    h ^= h >> 33u;
    return h ? h : 1ul;
}

inline bool afStrEq(device const uchar *data, uint aOff, uint aLen, uint bOff, uint bLen) {
    if (aLen != bLen) return false;
    for (uint i = 0u; i < aLen; ++i) {
        if (data[aOff + i] != data[bOff + i]) return false;
    }
    return true;
}

inline bool afBitTest(ulong addr, uint idx) {
    if (addr == 0ul) return true;
    device const ulong *bits = (device const ulong *)addr;
    return ((bits[idx >> 6u] >> (idx & 63u)) & 1ul) != 0ul;
}

inline ulong afLoadFixed(ulong dataAddr, uint dtype, uint row) {
    device const uchar *p = (device const uchar *)dataAddr;
    switch (dtype) {
        case 0u: return as_type<ulong>(long(((device const char *)p)[row]));
        case 1u: return as_type<ulong>(long(((device const short *)p)[row]));
        case 2u: return as_type<ulong>(long(((device const int *)p)[row]));
        case 3u: return as_type<ulong>(((device const long *)p)[row]);
        case 4u: return ulong(p[row]);
        case 5u: return ulong(((device const ushort *)p)[row]);
        case 6u: return ulong(((device const uint *)p)[row]);
        case 7u: return ((device const ulong *)p)[row];
        case 8u: return ulong(((device const uint *)p)[row]);
        case 9u: return ((device const ulong *)p)[row];
        case 10u: return ulong(p[row] != 0u ? 1u : 0u);
        default: return 0ul;
    }
}

inline ulong afToOrderKey64(uint dtype, ulong raw) {
    if (dtype <= 3u) return raw ^ 0x8000000000000000ul;
    if (dtype == 8u) {
        uint bits = uint(raw);
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFFFFFFFul;
        if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;
        uint k = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        return ulong(k);
    }
    if (dtype == 9u) {
        if ((raw & 0x7FFFFFFFFFFFFFFFul) > 0x7FF0000000000000ul) return 0xFFFFFFFFFFFFFFFFul;
        if ((raw & 0x7FFFFFFFFFFFFFFFul) == 0ul) raw = 0ul;
        return (raw & 0x8000000000000000ul) ? ~raw : (raw ^ 0x8000000000000000ul);
    }
    return raw;
}

inline ulong afFromOrderKey64(uint dtype, ulong key) {
    if (dtype <= 3u) return key ^ 0x8000000000000000ul;
    if (dtype == 8u) {
        uint k = uint(key);
        if (k == 0xFFFFFFFFu) return 0x7FC00000ul;
        uint bits = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
        return ulong(bits);
    }
    if (dtype == 9u) {
        if (key == 0xFFFFFFFFFFFFFFFFul) return 0x7FF8000000000000ul;
        return (key & 0x8000000000000000ul) ? (key ^ 0x8000000000000000ul) : ~key;
    }
    return key;
}

inline void afStoreFixed(ulong dstAddr, uint dtype, uint idx, ulong raw) {
    device uchar *p = (device uchar *)dstAddr;
    switch (dtype) {
        case 0u: case 4u: case 10u: p[idx] = uchar(raw); break;
        case 1u: case 5u: ((device ushort *)p)[idx] = ushort(raw); break;
        case 2u: case 6u: case 8u: ((device uint *)p)[idx] = uint(raw); break;
        default: ((device ulong *)p)[idx] = raw; break;
    }
}

inline void afAtomicAddI64(device atomic_uint *ptr, long delta) {
    ulong u = as_type<ulong>(delta);
    uint lo = uint(u);
    uint hi = uint(u >> 32u);
    uint oldLo = atomic_fetch_add_explicit(ptr, lo, memory_order_relaxed);
    uint c = (oldLo + lo < oldLo) ? 1u : 0u;
    if (hi + c != 0u) {
        atomic_fetch_add_explicit(ptr + 1u, hi + c, memory_order_relaxed);
    }
}

inline void afAtomicAddI96(device atomic_uint *ptr, ulong uval, bool isSigned) {
    uint lo = uint(uval);
    uint mid = uint(uval >> 32u);
    uint hi = (isSigned && (as_type<long>(uval) < 0L)) ? 0xFFFFFFFFu : 0u;
    uint oldLo = atomic_fetch_add_explicit(ptr, lo, memory_order_relaxed);
    uint c0 = (oldLo + lo < oldLo) ? 1u : 0u;
    uint addMid = mid + c0;
    uint c1 = (addMid < mid) ? 1u : 0u;
    if (addMid != 0u || c1 != 0u || hi != 0u) {
        uint oldMid = atomic_fetch_add_explicit(ptr + 1u, addMid, memory_order_relaxed);
        uint c2 = (oldMid + addMid < oldMid) ? 1u : 0u;
        uint addHi = hi + c1 + c2;
        if (addHi != 0u) {
            atomic_fetch_add_explicit(ptr + 2u, addHi, memory_order_relaxed);
        }
    }
}

inline SoftF64 afSumToF64(device const uint *src, bool narrowSum) {
    ulong lo64 = ulong(src[0]) | (ulong(src[1]) << 32u);
    if (narrowSum) return f64_from_i64(as_type<long>(lo64));
    long hi64 = long(int(src[2]));
    return agg_double(SoftI128{lo64, hi64});
}

// ============================================================================
// 1. BITMASK COUNT(DISTINCT) + FUSED STANDARD AGGS (0 / 1 / 2 numeric & 1 varchar)
// ============================================================================
struct AfKeyDesc {
    ulong data;
    ulong valid;
    ulong offs;
    ulong lens;
    uint dtype;
    uint byteCount;
};

struct AfStdAggDesc {
    ulong data;
    ulong valid;
    ulong filter;
    ulong outData;
    ulong outValid;
    ulong outAvg;
    uint op;         // 0=COUNT*, 1=COUNT, 2=SUM_I128, 3=AVG, 4=MIN, 5=MAX
    uint inDtype;
    uint outDtype;
    uint accOff;     // word offset inside per-slot std accumulator
    uint narrowSum;  // 1 if I8..I32/U8..U32/BOOL -> 2w sum + 1w count
    uint pad;
};

struct AfBmHintDesc {
    long minVal;
    long maxVal;
    ulong data;
    ulong valid;
    ulong filter;
    ulong outData;
    ulong outValid;
    uint inDtype;
    uint isSigned;
    uint maxSpan;    // <= 256
    uint wordOff32;  // u32 word offset within per-slot bm array
    uint numWords32; // ceil(maxSpan / 32), <= 8
    uint pad;
};

struct AfBmCfg {
    uint rows;
    uint htCap;
    uint numKeys;
    uint keyIsVarchar;
    uint numStdAggs;
    uint numHints;
    uint stdWords;
    uint bmWords;
    uint capGroups;
    uint pad;
    ulong globalMask;
    AfKeyDesc keys[2];
    ulong outKeyData[2];
    ulong outKeyValid[2];
    AfStdAggDesc stdAggs[10];
    AfBmHintDesc hints[8];
};

inline void afInitStdSlot(device uint *stdBase, constant AfBmCfg &cfg) {
    // Only MIN/MAX need non-zero init (handled via lazy check on count==0 or pre-init)
    for (uint a = 0u; a < cfg.numStdAggs; ++a) {
        uint op = cfg.stdAggs[a].op;
        if (op == 4u) {
            uint off = cfg.stdAggs[a].accOff;
            stdBase[off] = 0xFFFFFFFFu;
            stdBase[off + 1u] = 0xFFFFFFFFu;
        }
    }
}

inline void afAccumStd(device atomic_uint *slotStd, constant AfBmCfg &cfg, uint row) {
    for (uint a = 0u; a < cfg.numStdAggs; ++a) {
        constant AfStdAggDesc &ad = cfg.stdAggs[a];
        if (ad.filter && !afBitTest(ad.filter, row)) continue;
        device atomic_uint *dst = slotStd + ad.accOff;
        if (ad.op == 0u) {
            atomic_fetch_add_explicit(dst, 1u, memory_order_relaxed);
            continue;
        }
        if (ad.valid && !afBitTest(ad.valid, row)) continue;
        if (ad.op == 1u) {
            atomic_fetch_add_explicit(dst, 1u, memory_order_relaxed);
            continue;
        }
        ulong raw = afLoadFixed(ad.data, ad.inDtype, row);
        if (ad.op == 2u || ad.op == 3u) {
            if (ad.narrowSum) {
                afAtomicAddI64(dst, as_type<long>(raw));
                atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
            } else {
                afAtomicAddI96(dst, raw, ad.inDtype <= 3u);
                atomic_fetch_add_explicit(dst + 3u, 1u, memory_order_relaxed);
            }
        } else if (ad.op == 4u) {
            ulong ok = afToOrderKey64(ad.inDtype, raw);
            atomic_min_explicit((device atomic_ulong *)dst, ok, memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
        } else if (ad.op == 5u) {
            ulong ok = afToOrderKey64(ad.inDtype, raw);
            atomic_max_explicit((device atomic_ulong *)dst, ok, memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
        }
    }
}

inline void afAccumBmHints(device atomic_uint *slotBm, device atomic_uint *oorFlag,
                           constant AfBmCfg &cfg, uint row) {
    for (uint h = 0u; h < cfg.numHints; ++h) {
        constant AfBmHintDesc &hd = cfg.hints[h];
        if (hd.filter && !afBitTest(hd.filter, row)) continue;
        if (hd.valid && !afBitTest(hd.valid, row)) continue;
        ulong raw = afLoadFixed(hd.data, hd.inDtype, row);
        ulong off = 0ul;
        if (hd.isSigned) {
            long sv = as_type<long>(raw);
            if (sv < hd.minVal || sv > hd.maxVal) {
                atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
                continue;
            }
            off = ulong(sv - hd.minVal);
        } else {
            ulong umin = ulong(hd.minVal);
            ulong umax = ulong(hd.maxVal);
            if (raw < umin || raw > umax) {
                atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
                continue;
            }
            off = raw - umin;
        }
        if (off >= ulong(hd.maxSpan)) {
            atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
            continue;
        }
        uint wi = hd.wordOff32 + uint(off >> 5u);
        uint bit = 1u << (uint(off) & 31u);
        atomic_fetch_or_explicit(slotBm + wi, bit, memory_order_relaxed);
    }
}

kernel void agg_bm_ungrouped(device atomic_uint *gStd [[buffer(0)]],
                             device atomic_uint *gBm [[buffer(1)]],
                             device atomic_uint *oorFlag [[buffer(2)]],
                             constant AfBmCfg &cfg [[buffer(3)]],
                             uint gid [[thread_position_in_grid]],
                             uint gridSize [[threads_per_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint sBm[64];
    if (tid < cfg.bmWords && tid < 64u) {
        atomic_store_explicit(&sBm[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row = gid; row < cfg.rows; row += gridSize) {
        if (cfg.globalMask && !afBitTest(cfg.globalMask, row)) continue;
        for (uint h = 0u; h < cfg.numHints; ++h) {
            constant AfBmHintDesc &hd = cfg.hints[h];
            if (hd.filter && !afBitTest(hd.filter, row)) continue;
            if (hd.valid && !afBitTest(hd.valid, row)) continue;
            ulong raw = afLoadFixed(hd.data, hd.inDtype, row);
            ulong off = 0ul;
            if (hd.isSigned) {
                long sv = as_type<long>(raw);
                if (sv < hd.minVal || sv > hd.maxVal) {
                    atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
                    continue;
                }
                off = ulong(sv - hd.minVal);
            } else {
                ulong umin = ulong(hd.minVal);
                ulong umax = ulong(hd.maxVal);
                if (raw < umin || raw > umax) {
                    atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
                    continue;
                }
                off = raw - umin;
            }
            if (off >= ulong(hd.maxSpan)) {
                atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
                continue;
            }
            uint wi = hd.wordOff32 + uint(off >> 5u);
            uint bit = 1u << (uint(off) & 31u);
            atomic_fetch_or_explicit(&sBm[wi], bit, memory_order_relaxed);
        }
        afAccumStd(gStd, cfg, row);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < cfg.bmWords && tid < 64u) {
        uint w = atomic_load_explicit(&sBm[tid], memory_order_relaxed);
        if (w) atomic_fetch_or_explicit(gBm + tid, w, memory_order_relaxed);
    }
}

inline bool afKeysEqual(constant AfBmCfg &cfg, uint rA, uint rB, ulong k0A, ulong k1A, uint nmA) {
    if (cfg.keyIsVarchar) {
        bool vB = !cfg.keys[0].valid || afBitTest(cfg.keys[0].valid, rB);
        if (bool(nmA & 1u) != !vB) return false;
        if (!vB) return true;
        device const uchar *data = (device const uchar *)cfg.keys[0].data;
        device const uint *offs = (device const uint *)cfg.keys[0].offs;
        device const uint *lens = (device const uint *)cfg.keys[0].lens;
        uint bA = offs[rA], lA = lens ? lens[rA] : (offs[rA + 1u] - bA);
        uint bB = offs[rB], lB = lens ? lens[rB] : (offs[rB + 1u] - bB);
        return afStrEq(data, bA, lA, bB, lB);
    }
    bool v0B = !cfg.keys[0].valid || afBitTest(cfg.keys[0].valid, rB);
    if (bool(nmA & 1u) != !v0B) return false;
    if (v0B && afLoadFixed(cfg.keys[0].data, cfg.keys[0].dtype, rB) != k0A) return false;
    if (cfg.numKeys > 1u) {
        bool v1B = !cfg.keys[1].valid || afBitTest(cfg.keys[1].valid, rB);
        if (bool(nmA & 2u) != !v1B) return false;
        if (v1B && afLoadFixed(cfg.keys[1].data, cfg.keys[1].dtype, rB) != k1A) return false;
    }
    return true;
}

kernel void agg_bm_init_minmax(device uint *htStd [[buffer(0)]],
                               constant AfBmCfg &cfg [[buffer(1)]],
                               uint slot [[thread_position_in_grid]]) {
    if (slot >= cfg.htCap) return;
    afInitStdSlot(htStd + ulong(slot) * cfg.stdWords, cfg);
}

kernel void agg_bm_grouped_accum(device atomic_uint *htRep [[buffer(0)]],
                                 device atomic_uint *htTag [[buffer(1)]],
                                 device atomic_uint *htStd [[buffer(2)]],
                                 device atomic_uint *htBm [[buffer(3)]],
                                 device atomic_uint *overflow [[buffer(4)]],
                                 device atomic_uint *oorFlag [[buffer(5)]],
                                 constant AfBmCfg &cfg [[buffer(6)]],
                                 uint row [[thread_position_in_grid]]) {
    if (row >= cfg.rows) return;
    if (cfg.globalMask && !afBitTest(cfg.globalMask, row)) return;

    ulong k0 = 0ul, k1 = 0ul;
    uint nm = 0u;
    ulong h = 0ul;
    if (cfg.keyIsVarchar) {
        bool v0 = !cfg.keys[0].valid || afBitTest(cfg.keys[0].valid, row);
        if (!v0) {
            nm = 1u;
            h = 0x517cc1b727220a95ul;
        } else {
            device const uchar *data = (device const uchar *)cfg.keys[0].data;
            device const uint *offs = (device const uint *)cfg.keys[0].offs;
            device const uint *lens = (device const uint *)cfg.keys[0].lens;
            uint beg = offs[row];
            uint len = lens ? lens[row] : (offs[row + 1u] - beg);
            h = afStrHash64(data, cfg.keys[0].byteCount, beg, len);
        }
    } else {
        bool v0 = !cfg.keys[0].valid || afBitTest(cfg.keys[0].valid, row);
        if (v0) k0 = afLoadFixed(cfg.keys[0].data, cfg.keys[0].dtype, row);
        else nm |= 1u;
        if (cfg.numKeys > 1u) {
            bool v1 = !cfg.keys[1].valid || afBitTest(cfg.keys[1].valid, row);
            if (v1) k1 = afLoadFixed(cfg.keys[1].data, cfg.keys[1].dtype, row);
            else nm |= 2u;
        }
        h = afHashKeys(k0, k1, cfg.numKeys, nm);
    }

    uint tag = afTag32(h);
    uint mask = cfg.htCap - 1u;
    uint slot = uint(h) & mask;
    uint chosen = 0xFFFFFFFFu;
    for (uint probe = 0u; probe < 256u; ++probe) {
        uint cur = atomic_load_explicit(&htRep[slot], memory_order_relaxed);
        bool inserted = false;
        while (cur == 0u) {
            uint exp = 0u;
            if (atomic_compare_exchange_weak_explicit(&htRep[slot], &exp, row + 1u,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                atomic_store_explicit(&htTag[slot], tag, memory_order_relaxed);
                chosen = slot;
                inserted = true;
                break;
            }
            cur = exp;
        }
        if (inserted) break;
        uint slotTag = atomic_load_explicit(&htTag[slot], memory_order_relaxed);
        if (slotTag == 0u || slotTag == tag) {
            if (afKeysEqual(cfg, row, cur - 1u, k0, k1, nm)) {
                chosen = slot;
                break;
            }
        }
        slot = (slot + probe + 1u) & mask;
    }
    if (chosen == 0xFFFFFFFFu) {
        atomic_store_explicit(overflow, 1u, memory_order_relaxed);
        return;
    }

    // SIMD hot-slot coalescing for single-word COUNT* and bitmask OR!
    bool amFirst = simd_is_first();
    uint hot = simd_broadcast_first(chosen);
    bool isHot = (chosen == hot);
    uint hotCnt = simd_sum(uint(isHot));

    if (cfg.stdWords > 0u) {
        if (hotCnt > 1u && cfg.numStdAggs == 1u && cfg.stdAggs[0].op == 0u && cfg.stdAggs[0].filter == 0ul) {
            if (amFirst) {
                atomic_fetch_add_explicit(htStd + ulong(hot) * cfg.stdWords, hotCnt, memory_order_relaxed);
            } else if (!isHot) {
                atomic_fetch_add_explicit(htStd + ulong(chosen) * cfg.stdWords, 1u, memory_order_relaxed);
            }
        } else {
            afAccumStd(htStd + ulong(chosen) * cfg.stdWords, cfg, row);
        }
    }

    if (cfg.numHints == 1u && hotCnt > 1u && cfg.hints[0].numWords32 <= 2u) {
        // Fast coalesced 64-bit bitmask OR for hot group!
        constant AfBmHintDesc &hd = cfg.hints[0];
        uint bitLo = 0u, bitHi = 0u;
        bool active = (!hd.filter || afBitTest(hd.filter, row)) && (!hd.valid || afBitTest(hd.valid, row));
        if (active) {
            ulong raw = afLoadFixed(hd.data, hd.inDtype, row);
            ulong off = 0ul;
            bool ok = true;
            if (hd.isSigned) {
                long sv = as_type<long>(raw);
                if (sv < hd.minVal || sv > hd.maxVal) { atomic_store_explicit(oorFlag, 1u, memory_order_relaxed); ok = false; }
                else off = ulong(sv - hd.minVal);
            } else {
                ulong umin = ulong(hd.minVal), umax = ulong(hd.maxVal);
                if (raw < umin || raw > umax) { atomic_store_explicit(oorFlag, 1u, memory_order_relaxed); ok = false; }
                else off = raw - umin;
            }
            if (ok && off < ulong(hd.maxSpan)) {
                if (off < 32ul) bitLo = 1u << uint(off);
                else bitHi = 1u << uint(off - 32ul);
            } else if (ok) {
                atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
            }
        }
        uint hotLo = simd_or(isHot ? bitLo : 0u);
        uint hotHi = simd_or(isHot ? bitHi : 0u);
        if (amFirst) {
            device atomic_uint *base = htBm + ulong(hot) * cfg.bmWords + hd.wordOff32;
            if (hotLo) atomic_fetch_or_explicit(base, hotLo, memory_order_relaxed);
            if (hotHi && hd.numWords32 > 1u) atomic_fetch_or_explicit(base + 1u, hotHi, memory_order_relaxed);
        } else if (!isHot) {
            device atomic_uint *base = htBm + ulong(chosen) * cfg.bmWords + hd.wordOff32;
            if (bitLo) atomic_fetch_or_explicit(base, bitLo, memory_order_relaxed);
            if (bitHi && hd.numWords32 > 1u) atomic_fetch_or_explicit(base + 1u, bitHi, memory_order_relaxed);
        }
    } else {
        afAccumBmHints(htBm + ulong(chosen) * cfg.bmWords, oorFlag, cfg, row);
    }
}

kernel void agg_bm_count_slots(device const uint *htRep [[buffer(0)]],
                               device atomic_uint *outCount [[buffer(1)]],
                               constant uint &htCap [[buffer(2)]],
                               uint slot [[thread_position_in_grid]]) {
    if (slot >= htCap) return;
    bool occ = (htRep[slot] != 0u);
    uint c = simd_sum(uint(occ));
    if (c > 0u && simd_is_first()) {
        atomic_fetch_add_explicit(outCount, c, memory_order_relaxed);
    }
}

kernel void agg_bm_finalize(device const uint *htRep [[buffer(0)]],
                            device const uint *htStd [[buffer(1)]],
                            device const uint *htBm [[buffer(2)]],
                            device uint *outReps [[buffer(3)]],
                            device atomic_uint *outIdx [[buffer(4)]],
                            constant AfBmCfg &cfg [[buffer(5)]],
                            uint slot [[thread_position_in_grid]]) {
    if (slot >= cfg.htCap) return;
    uint rep1 = (cfg.numKeys == 0u) ? 1u : htRep[slot];
    if (rep1 == 0u) return;
    uint g = (cfg.numKeys == 0u) ? 0u : atomic_fetch_add_explicit(outIdx, 1u, memory_order_relaxed);
    if (g >= cfg.capGroups) return;
    uint rep = rep1 - 1u;
    if (outReps) outReps[g] = rep;

    if (cfg.numKeys > 0u && !cfg.keyIsVarchar) {
        for (uint k = 0u; k < cfg.numKeys; ++k) {
            if (!cfg.outKeyData[k]) continue;
            bool v = !cfg.keys[k].valid || afBitTest(cfg.keys[k].valid, rep);
            ulong kv = v ? afLoadFixed(cfg.keys[k].data, cfg.keys[k].dtype, rep) : 0ul;
            afStoreFixed(cfg.outKeyData[k], cfg.keys[k].dtype, g, kv);
            if (cfg.outKeyValid[k] && v) {
                atomic_fetch_or_explicit((device atomic_uint *)cfg.outKeyValid[k] + (g >> 5u),
                                         1u << (g & 31u), memory_order_relaxed);
            }
        }
    }

    device const uint *sb = htStd + ulong(slot) * cfg.stdWords;
    for (uint a = 0u; a < cfg.numStdAggs; ++a) {
        constant AfStdAggDesc &ad = cfg.stdAggs[a];
        device const uint *src = sb + ad.accOff;
        bool valid = true;
        if (ad.op == 0u || ad.op == 1u) {
            ((device ulong *)ad.outData)[g] = ulong(src[0]);
        } else if (ad.op == 2u) {
            uint cnt = ad.narrowSum ? src[2] : src[3];
            valid = (cnt > 0u);
            ulong lo64 = ulong(src[0]) | (ulong(src[1]) << 32u);
            long hi64 = 0L;
            if (ad.narrowSum) hi64 = (as_type<long>(lo64) < 0L) ? -1L : 0L;
            else hi64 = long(int(src[2]));
            device ulong *dst128 = (device ulong *)ad.outData + ulong(g) * 2ul;
            dst128[0] = valid ? lo64 : 0ul;
            dst128[1] = valid ? as_type<ulong>(hi64) : 0ul;
        } else if (ad.op == 3u) {
            uint cnt = ad.narrowSum ? src[2] : src[3];
            valid = (cnt > 0u);
            SoftF64 sVal = valid ? afSumToF64(src, ad.narrowSum != 0u) : SoftF64{0ul};
            SoftF64 avg = valid ? f64_div(sVal, f64_from_u64(ulong(cnt))) : SoftF64{0ul};
            if (ad.outDtype == 8u) ((device float *)ad.outData)[g] = f64_to_f32(avg);
            else ((device ulong *)ad.outData)[g] = avg.bits;
            if (ad.outAvg) {
                device ulong *as16 = (device ulong *)ad.outAvg + ulong(g) * 2ul;
                as16[0] = sVal.bits;
                as16[1] = ulong(cnt);
            }
        } else if (ad.op == 4u || ad.op == 5u) {
            uint cnt = src[2];
            valid = (cnt > 0u);
            ulong ok = ulong(src[0]) | (ulong(src[1]) << 32u);
            ulong raw = valid ? afFromOrderKey64(ad.inDtype, ok) : 0ul;
            afStoreFixed(ad.outData, ad.outDtype, g, raw);
        }
        if (ad.outValid && valid) {
            atomic_fetch_or_explicit((device atomic_uint *)ad.outValid + (g >> 5u),
                                     1u << (g & 31u), memory_order_relaxed);
        }
    }

    device const uint *bb = htBm + ulong(slot) * cfg.bmWords;
    for (uint h = 0u; h < cfg.numHints; ++h) {
        constant AfBmHintDesc &hd = cfg.hints[h];
        uint cnt = 0u;
        for (uint w = 0u; w < hd.numWords32; ++w) {
            cnt += popcount(bb[hd.wordOff32 + w]);
        }
        ((device ulong *)hd.outData)[g] = ulong(cnt);
        if (hd.outValid) {
            atomic_fetch_or_explicit((device atomic_uint *)hd.outValid + (g >> 5u),
                                     1u << (g & 31u), memory_order_relaxed);
        }
    }
}

// ============================================================================
// 2. COMPACT HIGH-CARD NUMERIC HASH AGG + FUSED GPU TOP-K THRESHOLD FILTER
// ============================================================================
struct AfHcCfg {
    uint rows;
    uint htCap;
    uint numKeys;
    uint numAggs;
    uint accWords;
    uint primaryAggIdx;
    uint orderDesc;
    uint hasSec;
    uint targetK;
    uint maxCandOut;
    ulong globalMask;
    ulong minOrd;
    ulong maxOrd;
    ulong cutLo;
    ulong cutHi;
    uint capEqual;     // max equal-bucket items to emit (0 = emit all)
    uint pad0;
    AfKeyDesc keys[2];
    AfStdAggDesc aggs[8];
};

inline ulong afExtractPrimaryOrd64(device const uint *slotAcc, constant AfHcCfg &cfg, thread bool &isNull) {
    constant AfStdAggDesc &ad = cfg.aggs[cfg.primaryAggIdx];
    device const uint *src = slotAcc + ad.accOff;
    isNull = false;
    if (ad.op == 0u || ad.op == 1u) {
        return ulong(src[0]);
    }
    if (ad.op == 2u) {
        uint cnt = ad.narrowSum ? src[2] : src[3];
        if (cnt == 0u) { isNull = true; return 0ul; }
        ulong lo64 = ulong(src[0]) | (ulong(src[1]) << 32u);
        if (ad.narrowSum) return lo64 ^ 0x8000000000000000ul;
        // Map signed 96-bit to monotonic 64-bit order key (exact for I64 range; top bit flips sign)
        long hi = long(int(src[2]));
        if (hi == 0L && (lo64 >> 63u) == 0ul) return lo64 ^ 0x8000000000000000ul;
        if (hi == -1L && (lo64 >> 63u) == 1ul) return lo64 ^ 0x8000000000000000ul;
        // Clamp extreme >64-bit sums cleanly while preserving order
        return (hi < 0L) ? 0ul : 0xFFFFFFFFFFFFFFFFul;
    }
    if (ad.op == 3u) {
        uint cnt = ad.narrowSum ? src[2] : src[3];
        if (cnt == 0u) { isNull = true; return 0ul; }
        SoftF64 sVal = afSumToF64(src, ad.narrowSum != 0u);
        SoftF64 avg = f64_div(sVal, f64_from_u64(ulong(cnt)));
        return afToOrderKey64(9u, avg.bits);
    }
    uint cnt = src[2];
    if (cnt == 0u) { isNull = true; return 0ul; }
    return ulong(src[0]) | (ulong(src[1]) << 32u);
}

kernel void agg_hc_init_minmax(device uint *htAcc [[buffer(0)]],
                               constant AfHcCfg &cfg [[buffer(1)]],
                               uint slot [[thread_position_in_grid]]) {
    if (slot >= cfg.htCap) return;
    device uint *base = htAcc + ulong(slot) * cfg.accWords;
    for (uint a = 0u; a < cfg.numAggs; ++a) {
        if (cfg.aggs[a].op == 4u) {
            uint off = cfg.aggs[a].accOff;
            base[off] = 0xFFFFFFFFu;
            base[off + 1u] = 0xFFFFFFFFu;
        }
    }
}

inline ulong afShflUp64(ulong v, ushort d) {
    return ulong(simd_shuffle_up(uint(v), d)) | (ulong(simd_shuffle_up(uint(v >> 32u), d)) << 32u);
}
inline ulong afShflDn64(ulong v, ushort d) {
    return ulong(simd_shuffle_down(uint(v), d)) | (ulong(simd_shuffle_down(uint(v >> 32u), d)) << 32u);
}

kernel void agg_hc_accum(device atomic_uint *htRep [[buffer(0)]],
                         device atomic_uint *htTag [[buffer(1)]],
                         device atomic_uint *htAcc [[buffer(2)]],
                         device atomic_uint *overflow [[buffer(3)]],
                         constant AfHcCfg &cfg [[buffer(4)]],
                         uint row [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    bool active = (row < cfg.rows) && (!cfg.globalMask || afBitTest(cfg.globalMask, row));

    ulong k0 = 0ul, k1 = 0ul;
    uint nm = 0u;
    if (active) {
        bool v0 = !cfg.keys[0].valid || afBitTest(cfg.keys[0].valid, row);
        if (v0) k0 = afLoadFixed(cfg.keys[0].data, cfg.keys[0].dtype, row);
        else nm |= 1u;
        if (cfg.numKeys > 1u) {
            bool v1 = !cfg.keys[1].valid || afBitTest(cfg.keys[1].valid, row);
            if (v1) k1 = afLoadFixed(cfg.keys[1].data, cfg.keys[1].dtype, row);
            else nm |= 2u;
        }
    }

    // Coalesce identical consecutive keys within each 32-lane simdgroup BEFORE probing DRAM HT!
    bool prevAct = simd_shuffle_up(uint(active), 1u) != 0u;
    ulong prevK0 = afShflUp64(k0, 1u);
    ulong prevK1 = afShflUp64(k1, 1u);
    uint prevNm = simd_shuffle_up(nm, 1u);
    bool samePrev = (lane > 0u) && active && prevAct && (k0 == prevK0) && (k1 == prevK1) && (nm == prevNm);

    uint headLane = samePrev ? 0u : lane;
    for (uint d = 1u; d < 32u; d <<= 1u) {
        uint up = simd_shuffle_up(headLane, d);
        if (lane >= d) headLane = max(headLane, up);
    }

    uint chosen = 0xFFFFFFFFu;
    if (active && !samePrev) {
        ulong h = afHashKeys(k0, k1, cfg.numKeys, nm);
        uint tag = afTag32(h);
        uint mask = cfg.htCap - 1u;
        uint slot = uint(h) & mask;
        for (uint probe = 0u; probe < 256u; ++probe) {
            uint cur = atomic_load_explicit(&htRep[slot], memory_order_relaxed);
            bool inserted = false;
            while (cur == 0u) {
                uint exp = 0u;
                if (atomic_compare_exchange_weak_explicit(&htRep[slot], &exp, row + 1u,
                                                          memory_order_relaxed, memory_order_relaxed)) {
                    atomic_store_explicit(&htTag[slot], tag, memory_order_relaxed);
                    chosen = slot;
                    inserted = true;
                    break;
                }
                cur = exp;
            }
            if (inserted) break;
            uint st = atomic_load_explicit(&htTag[slot], memory_order_relaxed);
            if (st == 0u || st == tag) {
                uint rep = cur - 1u;
                bool rv0 = !cfg.keys[0].valid || afBitTest(cfg.keys[0].valid, rep);
                bool eq = (bool(nm & 1u) == !rv0) && (!rv0 || afLoadFixed(cfg.keys[0].data, cfg.keys[0].dtype, rep) == k0);
                if (eq && cfg.numKeys > 1u) {
                    bool rv1 = !cfg.keys[1].valid || afBitTest(cfg.keys[1].valid, rep);
                    eq = (bool(nm & 2u) == !rv1) && (!rv1 || afLoadFixed(cfg.keys[1].data, cfg.keys[1].dtype, rep) == k1);
                }
                if (eq) { chosen = slot; break; }
            }
            slot = (slot + probe + 1u) & mask;
        }
        if (chosen == 0xFFFFFFFFu) {
            atomic_store_explicit(overflow, 1u, memory_order_relaxed);
        }
    }

    // Broadcast run head's chosen slot across the entire consecutive run (zero extra HT probes!)
    chosen = simd_shuffle(chosen, headLane);
    bool validSlot = active && (chosen != 0xFFFFFFFFu);
    bool isRunHead = validSlot && (lane == headLane);
    bool anyCoalesced = simd_any(samePrev);

    for (uint a = 0u; a < cfg.numAggs; ++a) {
        constant AfStdAggDesc &ad = cfg.aggs[a];
        bool fOk = validSlot && (!ad.filter || afBitTest(ad.filter, row));
        if (ad.op == 0u) {
            if (anyCoalesced) {
                uint rc = fOk ? 1u : 0u;
                for (uint d = 1u; d < 32u; d <<= 1u) {
                    uint dnH = simd_shuffle_down(headLane, d);
                    uint dnC = simd_shuffle_down(rc, d);
                    if (lane + d < 32u && dnH == headLane) rc += dnC;
                }
                if (isRunHead && rc > 0u) {
                    atomic_fetch_add_explicit(htAcc + ulong(chosen) * cfg.accWords + ad.accOff, rc, memory_order_relaxed);
                }
            } else if (fOk) {
                atomic_fetch_add_explicit(htAcc + ulong(chosen) * cfg.accWords + ad.accOff, 1u, memory_order_relaxed);
            }
            continue;
        }
        bool vOk = fOk && (!ad.valid || afBitTest(ad.valid, row));
        if (ad.op == 1u) {
            if (anyCoalesced) {
                uint rc = vOk ? 1u : 0u;
                for (uint d = 1u; d < 32u; d <<= 1u) {
                    uint dnH = simd_shuffle_down(headLane, d);
                    uint dnC = simd_shuffle_down(rc, d);
                    if (lane + d < 32u && dnH == headLane) rc += dnC;
                }
                if (isRunHead && rc > 0u) {
                    atomic_fetch_add_explicit(htAcc + ulong(chosen) * cfg.accWords + ad.accOff, rc, memory_order_relaxed);
                }
            } else if (vOk) {
                atomic_fetch_add_explicit(htAcc + ulong(chosen) * cfg.accWords + ad.accOff, 1u, memory_order_relaxed);
            }
            continue;
        }
        ulong raw = vOk ? afLoadFixed(ad.data, ad.inDtype, row) : 0ul;
        if (ad.op == 2u || ad.op == 3u) {
            bool canRunSum = anyCoalesced && (ad.narrowSum != 0u ||
                !simd_any(vOk && ((raw + (1ul << 56u)) >= (1ul << 57u))));
            if (canRunSum) {
                long rs = vOk ? as_type<long>(raw) : 0L;
                uint rc = vOk ? 1u : 0u;
                for (uint d = 1u; d < 32u; d <<= 1u) {
                    uint dnH = simd_shuffle_down(headLane, d);
                    long dnS = as_type<long>(afShflDn64(as_type<ulong>(rs), d));
                    uint dnC = simd_shuffle_down(rc, d);
                    if (lane + d < 32u && dnH == headLane) {
                        rs += dnS;
                        rc += dnC;
                    }
                }
                if (isRunHead && rc > 0u) {
                    device atomic_uint *dst = htAcc + ulong(chosen) * cfg.accWords + ad.accOff;
                    if (ad.narrowSum) {
                        afAtomicAddI64(dst, rs);
                        atomic_fetch_add_explicit(dst + 2u, rc, memory_order_relaxed);
                    } else {
                        afAtomicAddI96(dst, as_type<ulong>(rs), true);
                        atomic_fetch_add_explicit(dst + 3u, rc, memory_order_relaxed);
                    }
                }
            } else if (vOk) {
                device atomic_uint *dst = htAcc + ulong(chosen) * cfg.accWords + ad.accOff;
                if (ad.narrowSum) {
                    afAtomicAddI64(dst, as_type<long>(raw));
                    atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
                } else {
                    afAtomicAddI96(dst, raw, ad.inDtype <= 3u);
                    atomic_fetch_add_explicit(dst + 3u, 1u, memory_order_relaxed);
                }
            }
        } else if (vOk) {
            device atomic_uint *dst = htAcc + ulong(chosen) * cfg.accWords + ad.accOff;
            if (ad.op == 4u) {
                atomic_min_explicit((device atomic_ulong *)dst, afToOrderKey64(ad.inDtype, raw), memory_order_relaxed);
                atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
            } else if (ad.op == 5u) {
                atomic_max_explicit((device atomic_ulong *)dst, afToOrderKey64(ad.inDtype, raw), memory_order_relaxed);
                atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
            }
        }
    }
}

kernel void agg_hc_compact_all(device const uint *htRep [[buffer(0)]],
                               device const uint *htAcc [[buffer(1)]],
                               device uint *outReps [[buffer(2)]],
                               device atomic_uint *outIdx [[buffer(3)]],
                               device const ulong *outKeyData [[buffer(4)]],
                               device const ulong *outKeyValid [[buffer(5)]],
                               constant AfHcCfg &cfg [[buffer(6)]],
                               uint slot [[thread_position_in_grid]]) {
    if (slot >= cfg.htCap) return;
    uint rep1 = htRep[slot];
    if (rep1 == 0u) return;
    uint g = atomic_fetch_add_explicit(outIdx, 1u, memory_order_relaxed);
    if (g >= cfg.maxCandOut) return;
    uint rep = rep1 - 1u;
    if (outReps) outReps[g] = rep;
    if (outKeyData) {
        for (uint k = 0u; k < cfg.numKeys; ++k) {
            if (!outKeyData[k]) continue;
            bool v = !cfg.keys[k].valid || afBitTest(cfg.keys[k].valid, rep);
            ulong kv = v ? afLoadFixed(cfg.keys[k].data, cfg.keys[k].dtype, rep) : 0ul;
            afStoreFixed(outKeyData[k], cfg.keys[k].dtype, g, kv);
            if (outKeyValid && outKeyValid[k] && v) {
                atomic_fetch_or_explicit((device atomic_uint *)outKeyValid[k] + (g >> 5u),
                                         1u << (g & 31u), memory_order_relaxed);
            }
        }
    }
    device const uint *sb = htAcc + ulong(slot) * cfg.accWords;
    for (uint a = 0u; a < cfg.numAggs; ++a) {
        constant AfStdAggDesc &ad = cfg.aggs[a];
        device const uint *src = sb + ad.accOff;
        bool valid = true;
        if (ad.op == 0u || ad.op == 1u) {
            ((device ulong *)ad.outData)[g] = ulong(src[0]);
        } else if (ad.op == 2u) {
            uint cnt = ad.narrowSum ? src[2] : src[3];
            valid = (cnt > 0u);
            ulong lo64 = ulong(src[0]) | (ulong(src[1]) << 32u);
            long hi64 = ad.narrowSum ? ((as_type<long>(lo64) < 0L) ? -1L : 0L) : long(int(src[2]));
            device ulong *dst128 = (device ulong *)ad.outData + ulong(g) * 2ul;
            dst128[0] = valid ? lo64 : 0ul;
            dst128[1] = valid ? as_type<ulong>(hi64) : 0ul;
        } else if (ad.op == 3u) {
            uint cnt = ad.narrowSum ? src[2] : src[3];
            valid = (cnt > 0u);
            SoftF64 sVal = valid ? afSumToF64(src, ad.narrowSum != 0u) : SoftF64{0ul};
            SoftF64 avg = valid ? f64_div(sVal, f64_from_u64(ulong(cnt))) : SoftF64{0ul};
            if (ad.outDtype == 8u) ((device float *)ad.outData)[g] = f64_to_f32(avg);
            else ((device ulong *)ad.outData)[g] = avg.bits;
            if (ad.outAvg) {
                device ulong *as16 = (device ulong *)ad.outAvg + ulong(g) * 2ul;
                as16[0] = sVal.bits;
                as16[1] = ulong(cnt);
            }
        } else if (ad.op == 4u || ad.op == 5u) {
            uint cnt = src[2];
            valid = (cnt > 0u);
            ulong ok = ulong(src[0]) | (ulong(src[1]) << 32u);
            afStoreFixed(ad.outData, ad.outDtype, g, valid ? afFromOrderKey64(ad.inDtype, ok) : 0ul);
        }
        if (ad.outValid && valid) {
            atomic_fetch_or_explicit((device atomic_uint *)ad.outValid + (g >> 5u),
                                     1u << (g & 31u), memory_order_relaxed);
        }
    }
}

// stats[0]=totalGroups, stats[1]=nullGroups, minMax[0]=minOrd64, minMax[1]=maxOrd64
kernel void agg_hc_topk_minmax(device const uint *htRep [[buffer(0)]],
                               device const uint *htAcc [[buffer(1)]],
                               device atomic_uint *stats [[buffer(2)]],
                               device ulong *minMax [[buffer(3)]],
                               constant AfHcCfg &cfg [[buffer(4)]],
                               uint slot [[thread_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint tgSize [[threads_per_threadgroup]]) {
    threadgroup ulong sMin[256];
    threadgroup ulong sMax[256];
    ulong myMin = 0xFFFFFFFFFFFFFFFFul;
    ulong myMax = 0ul;
    bool hasVal = false;
    if (slot < cfg.htCap) {
        uint rep1 = htRep[slot];
        bool occ = (rep1 != 0u);
        uint occCnt = simd_sum(uint(occ));
        if (occCnt > 0u && simd_is_first()) {
            atomic_fetch_add_explicit(&stats[0], occCnt, memory_order_relaxed);
        }
        if (occ) {
            bool isNull = false;
            ulong ord = afExtractPrimaryOrd64(htAcc + ulong(slot) * cfg.accWords, cfg, isNull);
            if (isNull) {
                atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
            } else {
                myMin = ord;
                myMax = ord;
                hasVal = true;
            }
        }
    }
    sMin[tid] = myMin;
    sMax[tid] = myMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgSize >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sMin[tid] = min(sMin[tid], sMin[tid + s]);
            sMax[tid] = max(sMax[tid], sMax[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u && sMin[0] <= sMax[0]) {
        atomic_min_explicit((device atomic_ulong *)&minMax[0], sMin[0], memory_order_relaxed);
        atomic_max_explicit((device atomic_ulong *)&minMax[1], sMax[0], memory_order_relaxed);
    }
    (void)hasVal;
}

kernel void agg_hc_topk_hist(device const uint *htRep [[buffer(0)]],
                             device const uint *htAcc [[buffer(1)]],
                             device atomic_uint *hist [[buffer(2)]],
                             constant AfHcCfg &cfg [[buffer(3)]],
                             uint slot [[thread_position_in_grid]]) {
    if (slot >= cfg.htCap) return;
    if (htRep[slot] == 0u) return;
    bool isNull = false;
    ulong ord = afExtractPrimaryOrd64(htAcc + ulong(slot) * cfg.accWords, cfg, isNull);
    if (isNull || ord < cfg.minOrd || ord > cfg.maxOrd) return;
    ulong span = cfg.maxOrd - cfg.minOrd;
    uint bin = 0u;
    if (span > 0ul) {
        ulong diff = ord - cfg.minOrd;
        // Exact monotonic 1024-bin mapping (shift avoids 64-bit mul overflow!)
        uint shift = (span >= 1024ul) ? uint(64u - clz(span) - 10u) : 0u;
        bin = min(1023u, uint(diff >> shift));
    }
    atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
}

// Extract candidate HT slot indices:
// mode: cutLo..cutHi is the boundary bin; items strictly better than boundary are ALWAYS emitted;
// items in [cutLo, cutHi] are emitted up to capEqual (0 = emit all).
kernel void agg_hc_topk_extract(device const uint *htRep [[buffer(0)]],
                                device const uint *htAcc [[buffer(1)]],
                                device uint *outSlots [[buffer(2)]],
                                device atomic_uint *outTotal [[buffer(3)]],
                                device atomic_uint *eqTaken [[buffer(4)]],
                                constant AfHcCfg &cfg [[buffer(5)]],
                                uint slot [[thread_position_in_grid]]) {
    if (slot >= cfg.htCap) return;
    if (htRep[slot] == 0u) return;
    bool isNull = false;
    ulong ord = afExtractPrimaryOrd64(htAcc + ulong(slot) * cfg.accWords, cfg, isNull);
    bool keep = false;
    if (cfg.cutLo == 0ul && cfg.cutHi == 0xFFFFFFFFFFFFFFFFul && cfg.capEqual == 0u) {
        keep = true; // emit all occupied slots
    } else if (isNull) {
        bool nullsFirst = (cfg.orderDesc & 2u) != 0u;
        if (nullsFirst) keep = true;
    } else {
        bool desc = (cfg.orderDesc & 1u) != 0u;
        bool strictlyBetter = desc ? (ord > cfg.cutHi) : (ord < cfg.cutLo);
        bool inBand = (ord >= cfg.cutLo && ord <= cfg.cutHi);
        if (strictlyBetter) {
            keep = true;
        } else if (inBand) {
            if (cfg.capEqual == 0u) {
                keep = true;
            } else {
                uint tk = atomic_fetch_add_explicit(eqTaken, 1u, memory_order_relaxed);
                if (tk < cfg.capEqual) keep = true;
            }
        }
    }
    if (!keep) return;
    uint idx = atomic_fetch_add_explicit(outTotal, 1u, memory_order_relaxed);
    if (idx < cfg.maxCandOut) {
        outSlots[idx] = slot;
    }
}

kernel void agg_hc_materialize_slots(device const uint *candSlots [[buffer(0)]],
                                     device const uint *htRep [[buffer(1)]],
                                     device const uint *htAcc [[buffer(2)]],
                                     device uint *outReps [[buffer(3)]],
                                     constant AfHcCfg &cfg [[buffer(4)]],
                                     uint g [[thread_position_in_grid]]) {
    if (g >= cfg.maxCandOut) return;
    uint slot = candSlots[g];
    outReps[g] = htRep[slot] - 1u;
    device const uint *sb = htAcc + ulong(slot) * cfg.accWords;
    for (uint a = 0u; a < cfg.numAggs; ++a) {
        constant AfStdAggDesc &ad = cfg.aggs[a];
        device const uint *src = sb + ad.accOff;
        bool valid = true;
        if (ad.op == 0u || ad.op == 1u) {
            ((device ulong *)ad.outData)[g] = ulong(src[0]);
        } else if (ad.op == 2u) {
            uint cnt = ad.narrowSum ? src[2] : src[3];
            valid = (cnt > 0u);
            ulong lo64 = ulong(src[0]) | (ulong(src[1]) << 32u);
            long hi64 = ad.narrowSum ? ((as_type<long>(lo64) < 0L) ? -1L : 0L) : long(int(src[2]));
            device ulong *dst128 = (device ulong *)ad.outData + ulong(g) * 2ul;
            dst128[0] = valid ? lo64 : 0ul;
            dst128[1] = valid ? as_type<ulong>(hi64) : 0ul;
        } else if (ad.op == 3u) {
            uint cnt = ad.narrowSum ? src[2] : src[3];
            valid = (cnt > 0u);
            SoftF64 sVal = valid ? afSumToF64(src, ad.narrowSum != 0u) : SoftF64{0ul};
            SoftF64 avg = valid ? f64_div(sVal, f64_from_u64(ulong(cnt))) : SoftF64{0ul};
            if (ad.outDtype == 8u) ((device float *)ad.outData)[g] = f64_to_f32(avg);
            else ((device ulong *)ad.outData)[g] = avg.bits;
            if (ad.outAvg) {
                device ulong *as16 = (device ulong *)ad.outAvg + ulong(g) * 2ul;
                as16[0] = sVal.bits;
                as16[1] = ulong(cnt);
            }
        } else if (ad.op == 4u || ad.op == 5u) {
            uint cnt = src[2];
            valid = (cnt > 0u);
            ulong ok = ulong(src[0]) | (ulong(src[1]) << 32u);
            afStoreFixed(ad.outData, ad.outDtype, g, valid ? afFromOrderKey64(ad.inDtype, ok) : 0ul);
        }
        if (ad.outValid && valid) {
            atomic_fetch_or_explicit((device atomic_uint *)ad.outValid + (g >> 5u),
                                     1u << (g & 31u), memory_order_relaxed);
        }
    }
}

// ============================================================================
// 3. FAST HASH-GROUPED ROW->GID ASSIGNMENT FOR HIGH-CARD COUNT(DISTINCT)
// ============================================================================
struct AfHgCfg {
    uint rows;
    uint htCap;
    uint numKeys;
    uint numStdAggs;
    uint stdWords;
    uint capGroups;
    ulong globalMask;
    AfKeyDesc keys[3];
    ulong outKeyData[3];
    ulong outKeyValid[3];
    AfStdAggDesc stdAggs[8];
};

inline ulong afHgLoadKey(constant AfKeyDesc &kd, uint row, thread bool &valid,
                         thread uint &strBeg, thread uint &strLen, thread ulong &outHash) {
    valid = !kd.valid || afBitTest(kd.valid, row);
    if (!valid) {
        strBeg = 0u; strLen = 0u;
        outHash = 0x517cc1b727220a95ul;
        return 0ul;
    }
    if (kd.dtype == 11u) {
        device const uint *offs = (device const uint *)kd.offs;
        strBeg = offs[row];
        strLen = kd.lens ? ((device const uint *)kd.lens)[row] : (offs[row + 1u] - strBeg);
        outHash = afStrHash64((device const uchar *)kd.data, kd.byteCount, strBeg, strLen);
        return 0ul;
    }
    strBeg = 0u; strLen = 0u;
    ulong v = afLoadFixed(kd.data, kd.dtype, row);
    if (kd.dtype == 8u || kd.dtype == 9u) v = afToOrderKey64(kd.dtype, v);
    outHash = afHash64(v);
    return v;
}

inline bool afHgKeyEq(constant AfKeyDesc &kd, uint rep, bool rowValid, ulong rowVal,
                      uint rowBeg, uint rowLen) {
    bool rv = !kd.valid || afBitTest(kd.valid, rep);
    if (rv != rowValid) return false;
    if (!rv) return true;
    if (kd.dtype == 11u) {
        device const uint *offs = (device const uint *)kd.offs;
        uint rb = offs[rep];
        uint rl = kd.lens ? ((device const uint *)kd.lens)[rep] : (offs[rep + 1u] - rb);
        return afStrEq((device const uchar *)kd.data, rowBeg, rowLen, rb, rl);
    }
    ulong v = afLoadFixed(kd.data, kd.dtype, rep);
    if (kd.dtype == 8u || kd.dtype == 9u) v = afToOrderKey64(kd.dtype, v);
    return v == rowVal;
}

kernel void agg_hg_insert(device atomic_uint *htRep [[buffer(0)]],
                          device atomic_uint *htTag [[buffer(1)]],
                          device uint *rowSlot [[buffer(2)]],
                          device atomic_uint *overflow [[buffer(3)]],
                          constant AfHgCfg &cfg [[buffer(4)]],
                          uint row [[thread_position_in_grid]]) {
    if (row >= cfg.rows) return;
    if (cfg.globalMask && !afBitTest(cfg.globalMask, row)) {
        rowSlot[row] = 0xFFFFFFFFu;
        return;
    }
    ulong kv[3] = {0ul, 0ul, 0ul};
    ulong kh[3] = {0ul, 0ul, 0ul};
    uint sb[3] = {0u, 0u, 0u};
    uint sl[3] = {0u, 0u, 0u};
    bool vl[3] = {false, false, false};
    uint nm = 0u;
    for (uint k = 0u; k < cfg.numKeys; ++k) {
        kv[k] = afHgLoadKey(cfg.keys[k], row, vl[k], sb[k], sl[k], kh[k]);
        if (!vl[k]) nm |= (1u << k);
    }
    ulong h = afHash64(kh[0] ^ (ulong(nm) * 0x517cc1b727220a95ul));
    if (cfg.numKeys > 1u) h = afHash64(h ^ (kh[1] + 0x9e3779b97f4a7c15ul));
    if (cfg.numKeys > 2u) h = afHash64(h ^ (kh[2] + 0xbf58476d1ce4e5b9ul));
    uint tag = afTag32(h);
    uint mask = cfg.htCap - 1u;
    uint slot = uint(h) & mask;
    uint chosen = 0xFFFFFFFFu;
    for (uint probe = 0u; probe < 256u; ++probe) {
        uint cur = atomic_load_explicit(&htRep[slot], memory_order_relaxed);
        bool inserted = false;
        while (cur == 0u) {
            uint exp = 0u;
            if (atomic_compare_exchange_weak_explicit(&htRep[slot], &exp, row + 1u,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                atomic_store_explicit(&htTag[slot], tag, memory_order_relaxed);
                chosen = slot;
                inserted = true;
                break;
            }
            cur = exp;
        }
        if (inserted) break;
        uint st = atomic_load_explicit(&htTag[slot], memory_order_relaxed);
        if (st == 0u || st == tag) {
            uint rep = cur - 1u;
            bool eq = true;
            for (uint k = 0u; k < cfg.numKeys; ++k) {
                if (!afHgKeyEq(cfg.keys[k], rep, vl[k], kv[k], sb[k], sl[k])) { eq = false; break; }
            }
            if (eq) { chosen = slot; break; }
        }
        slot = (slot + probe + 1u) & mask;
    }
    if (chosen == 0xFFFFFFFFu) {
        atomic_store_explicit(overflow, 1u, memory_order_relaxed);
        rowSlot[row] = 0xFFFFFFFFu;
        return;
    }
    rowSlot[row] = chosen;
}

kernel void agg_hg_assign_gid(device const uint *htRep [[buffer(0)]],
                              device uint *htGid [[buffer(1)]],
                              device uint *outReps [[buffer(2)]],
                              device atomic_uint *outTotal [[buffer(3)]],
                              constant AfHgCfg &cfg [[buffer(4)]],
                              uint slot [[thread_position_in_grid]]) {
    if (slot >= cfg.htCap) return;
    uint rep1 = htRep[slot];
    if (rep1 == 0u) return;
    uint g = atomic_fetch_add_explicit(outTotal, 1u, memory_order_relaxed);
    htGid[slot] = g;
    if (g >= cfg.capGroups) return;
    uint rep = rep1 - 1u;
    if (outReps) outReps[g] = rep;
    for (uint k = 0u; k < cfg.numKeys; ++k) {
        if (!cfg.outKeyData[k]) continue;
        bool v = !cfg.keys[k].valid || afBitTest(cfg.keys[k].valid, rep);
        ulong kv = v ? afLoadFixed(cfg.keys[k].data, cfg.keys[k].dtype, rep) : 0ul;
        afStoreFixed(cfg.outKeyData[k], cfg.keys[k].dtype, g, kv);
        if (cfg.outKeyValid[k] && v) {
            atomic_fetch_or_explicit((device atomic_uint *)cfg.outKeyValid[k] + (g >> 5u),
                                     1u << (g & 31u), memory_order_relaxed);
        }
    }
}

kernel void agg_hg_map_and_accum(device const uint *rowSlot [[buffer(0)]],
                                 device const uint *htGid [[buffer(1)]],
                                 device uint *rowGroup [[buffer(2)]],
                                 device atomic_uint *gStd [[buffer(3)]],
                                 constant AfHgCfg &cfg [[buffer(4)]],
                                 uint row [[thread_position_in_grid]]) {
    if (row >= cfg.rows) return;
    uint s = rowSlot[row];
    if (s == 0xFFFFFFFFu) {
        rowGroup[row] = 0xFFFFFFFFu;
        return;
    }
    uint g = htGid[s];
    rowGroup[row] = g;
    if (cfg.stdWords == 0u) return;
    device atomic_uint *slotAcc = gStd + ulong(g) * cfg.stdWords;
    for (uint a = 0u; a < cfg.numStdAggs; ++a) {
        constant AfStdAggDesc &ad = cfg.stdAggs[a];
        if (ad.filter && !afBitTest(ad.filter, row)) continue;
        device atomic_uint *dst = slotAcc + ad.accOff;
        if (ad.op == 0u) {
            atomic_fetch_add_explicit(dst, 1u, memory_order_relaxed);
            continue;
        }
        if (ad.valid && !afBitTest(ad.valid, row)) continue;
        if (ad.op == 1u) {
            atomic_fetch_add_explicit(dst, 1u, memory_order_relaxed);
            continue;
        }
        ulong raw = afLoadFixed(ad.data, ad.inDtype, row);
        if (ad.op == 2u || ad.op == 3u) {
            if (ad.narrowSum) {
                afAtomicAddI64(dst, as_type<long>(raw));
                atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
            } else {
                afAtomicAddI96(dst, raw, ad.inDtype <= 3u);
                atomic_fetch_add_explicit(dst + 3u, 1u, memory_order_relaxed);
            }
        } else if (ad.op == 4u) {
            atomic_min_explicit((device atomic_ulong *)dst, afToOrderKey64(ad.inDtype, raw), memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
        } else if (ad.op == 5u) {
            atomic_max_explicit((device atomic_ulong *)dst, afToOrderKey64(ad.inDtype, raw), memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
        }
    }
}

kernel void agg_hg_init_std_minmax(device uint *gStd [[buffer(0)]],
                                   constant AfHgCfg &cfg [[buffer(1)]],
                                   uint g [[thread_position_in_grid]]) {
    if (g >= cfg.capGroups) return;
    device uint *base = gStd + ulong(g) * cfg.stdWords;
    for (uint a = 0u; a < cfg.numStdAggs; ++a) {
        if (cfg.stdAggs[a].op == 4u) {
            uint off = cfg.stdAggs[a].accOff;
            base[off] = 0xFFFFFFFFu;
            base[off + 1u] = 0xFFFFFFFFu;
        }
    }
}

kernel void agg_hg_finalize_std(device const uint *gStd [[buffer(0)]],
                                constant AfHgCfg &cfg [[buffer(1)]],
                                uint g [[thread_position_in_grid]]) {
    if (g >= cfg.capGroups) return;
    device const uint *sb = gStd + ulong(g) * cfg.stdWords;
    for (uint a = 0u; a < cfg.numStdAggs; ++a) {
        constant AfStdAggDesc &ad = cfg.stdAggs[a];
        device const uint *src = sb + ad.accOff;
        bool valid = true;
        if (ad.op == 0u || ad.op == 1u) {
            ((device ulong *)ad.outData)[g] = ulong(src[0]);
        } else if (ad.op == 2u) {
            uint cnt = ad.narrowSum ? src[2] : src[3];
            valid = (cnt > 0u);
            ulong lo64 = ulong(src[0]) | (ulong(src[1]) << 32u);
            long hi64 = ad.narrowSum ? ((as_type<long>(lo64) < 0L) ? -1L : 0L) : long(int(src[2]));
            device ulong *dst128 = (device ulong *)ad.outData + ulong(g) * 2ul;
            dst128[0] = valid ? lo64 : 0ul;
            dst128[1] = valid ? as_type<ulong>(hi64) : 0ul;
        } else if (ad.op == 3u) {
            uint cnt = ad.narrowSum ? src[2] : src[3];
            valid = (cnt > 0u);
            SoftF64 sVal = valid ? afSumToF64(src, ad.narrowSum != 0u) : SoftF64{0ul};
            SoftF64 avg = valid ? f64_div(sVal, f64_from_u64(ulong(cnt))) : SoftF64{0ul};
            if (ad.outDtype == 8u) ((device float *)ad.outData)[g] = f64_to_f32(avg);
            else ((device ulong *)ad.outData)[g] = avg.bits;
            if (ad.outAvg) {
                device ulong *as16 = (device ulong *)ad.outAvg + ulong(g) * 2ul;
                as16[0] = sVal.bits;
                as16[1] = ulong(cnt);
            }
        } else if (ad.op == 4u || ad.op == 5u) {
            uint cnt = src[2];
            valid = (cnt > 0u);
            ulong ok = ulong(src[0]) | (ulong(src[1]) << 32u);
            afStoreFixed(ad.outData, ad.outDtype, g, valid ? afFromOrderKey64(ad.inDtype, ok) : 0ul);
        }
        if (ad.outValid && valid) {
            atomic_fetch_or_explicit((device atomic_uint *)ad.outValid + (g >> 5u),
                                     1u << (g & 31u), memory_order_relaxed);
        }
    }
}

// ============================================================================
// Single-Pass 256 KB L2-Resident Inline-32-Bit-Key DISTINCT (numKeys==1, numAggs==0)
// Speculatively handles I64/U64 when all values fit in 32-bit; overflows cleanly to agg_l2!
// ============================================================================
constant uint kAfDistEmpty32 = 0x80000001u;

struct AfInlineDistCfg {
    ulong data;
    ulong valid;
    ulong indexedIds;
    ulong globalMask;
    ulong outData;
    ulong outValid;
    ulong outAggData;
    ulong outAggValid;
    ulong outRepRows;
    uint rows;
    uint dtype;
    uint aggOutDtype;
    uint baseRows;
    uint htCap;
    uint capGroups;
    uint flags; // bit0=hasCountStar, bit1=needRep
    uint pad;
};

kernel void agg_dist_inline32_init(device uint *htKey [[buffer(0)]],
                                   device uint *htCnt [[buffer(1)]],
                                   constant uint &cap [[buffer(2)]],
                                   uint tid [[thread_position_in_grid]]) {
    if (tid < cap) {
        htKey[tid] = kAfDistEmpty32;
        htCnt[tid] = 0u;
    }
}

kernel void agg_dist_inline32_insert(device atomic_uint *htKey [[buffer(0)]],
                                     device atomic_uint *htRep [[buffer(1)]],
                                     device atomic_uint *htCnt [[buffer(2)]],
                                     device atomic_uint *status [[buffer(3)]],
                                     constant AfInlineDistCfg &cfg [[buffer(4)]],
                                     uint row [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    // status[0]=hasEmptyLit, status[1]=hasNull, status[2]=overflow,
    // status[3]=repEmptyLit, status[4]=repNull, status[5]=cntEmptyLit, status[6]=cntNull
    bool active = (row < cfg.rows) && (atomic_load_explicit(status + 2u, memory_order_relaxed) == 0u);
    if (active && cfg.globalMask != 0ul && !afBitTest(cfg.globalMask, row)) active = false;

    uint found = 0xFFFFFFFFu;
    if (active) {
        uint phys = row;
        bool isNull = false;
        if (cfg.indexedIds != 0ul) {
            int m = ((device const int *)cfg.indexedIds)[row];
            if (m < 0 || uint(m) >= cfg.baseRows) isNull = true;
            else phys = uint(m);
        }
        if (!isNull && cfg.valid != 0ul && !afBitTest(cfg.valid, phys)) isNull = true;
        if (isNull) {
            uint prev = atomic_exchange_explicit(status + 1u, 1u, memory_order_relaxed);
            if (prev == 0u) atomic_store_explicit(status + 4u, row, memory_order_relaxed);
            if (cfg.flags & 1u) atomic_fetch_add_explicit(status + 6u, 1u, memory_order_relaxed);
        } else {
            ulong raw = afLoadFixed(cfg.data, cfg.dtype, phys);
            bool oor = false;
            uint kv = 0u;
            if (cfg.dtype == 3u) {
                long sv = as_type<long>(raw);
                if (sv < -2147483647l || sv > 2147483647l) oor = true;
                else kv = uint(int(sv));
            } else if (cfg.dtype == 7u) {
                if (raw > 0xFFFFFFFFul) oor = true;
                else kv = uint(raw);
            } else {
                kv = uint(raw);
            }
            if (oor) {
                atomic_store_explicit(status + 2u, 1u, memory_order_relaxed);
            } else if (kv == kAfDistEmpty32) {
                uint prev = atomic_exchange_explicit(status + 0u, 1u, memory_order_relaxed);
                if (prev == 0u) atomic_store_explicit(status + 3u, row, memory_order_relaxed);
                if (cfg.flags & 1u) atomic_fetch_add_explicit(status + 5u, 1u, memory_order_relaxed);
            } else {
                ulong h = afHash64(ulong(kv));
                uint mask = cfg.htCap - 1u;
                uint slot = uint(h) & mask;
                for (uint probe = 0u; probe < 64u; ++probe) {
                    uint cur = atomic_load_explicit(&htKey[slot], memory_order_relaxed);
                    if (cur == kv) { found = slot; break; }
                    while (cur == kAfDistEmpty32) {
                        uint exp = kAfDistEmpty32;
                        if (atomic_compare_exchange_weak_explicit(&htKey[slot], &exp, kv,
                                                                  memory_order_relaxed, memory_order_relaxed)) {
                            if (cfg.flags & 2u) atomic_store_explicit(&htRep[slot], row, memory_order_relaxed);
                            found = slot;
                            break;
                        }
                        cur = exp;
                    }
                    if (found != 0xFFFFFFFFu) break;
                    if (cur == kv) { found = slot; break; }
                    slot = (slot + 1u) & mask;
                }
                if (found == 0xFFFFFFFFu) {
                    atomic_store_explicit(status + 2u, 1u, memory_order_relaxed);
                }
            }
        }
    }

    // Divergence-safe 2-wave SIMDgroup heavy-hitter coalescing for COUNT(*)
    if ((cfg.flags & 1u) != 0u) {
        bool todo = (found != 0xFFFFFFFFu);
        for (uint wave = 0u; wave < 2u; ++wave) {
            uint m = uint(uint64_t(simd_vote::vote_t(simd_ballot(todo))));
            if (m == 0u) break;
            uint lead = ctz(m);
            uint target = simd_broadcast(found, ushort(lead));
            bool isM = todo && (found == target);
            uint c = popcount(uint(uint64_t(simd_vote::vote_t(simd_ballot(isM)))));
            if (lane == lead) atomic_fetch_add_explicit(&htCnt[target], c, memory_order_relaxed);
            todo = todo && !isM;
        }
        if (todo) atomic_fetch_add_explicit(&htCnt[found], 1u, memory_order_relaxed);
    }
}

kernel void agg_dist_inline32_compact(device const uint *htKey [[buffer(0)]],
                                      device const uint *htRep [[buffer(1)]],
                                      device const uint *htCnt [[buffer(2)]],
                                      device const uint *status [[buffer(3)]],
                                      device atomic_uint *outCount [[buffer(4)]],
                                      constant AfInlineDistCfg &cfg [[buffer(5)]],
                                      uint slot [[thread_position_in_grid]]) {
    if (status[2] != 0u) return;
    if (slot >= cfg.htCap + 2u) return;
    bool active = false;
    bool isNull = false;
    uint kv = 0u;
    uint rep = 0u;
    uint cnt = 0u;
    if (slot < cfg.htCap) {
        kv = htKey[slot];
        active = (kv != kAfDistEmpty32);
        if (active) {
            rep = htRep[slot];
            cnt = htCnt[slot];
        }
    } else if (slot == cfg.htCap) {
        active = (status[0] != 0u);
        kv = kAfDistEmpty32;
        rep = status[3];
        cnt = status[5];
    } else {
        active = (status[1] != 0u);
        isNull = true;
        rep = status[4];
        cnt = status[6];
    }
    if (!active) return;
    uint g = atomic_fetch_add_explicit(outCount, 1u, memory_order_relaxed);
    if (g >= cfg.capGroups) return;
    if (cfg.outRepRows != 0ul) ((device uint *)cfg.outRepRows)[g] = rep;
    if (cfg.outData != 0ul) {
        if (isNull) {
            afStoreFixed(cfg.outData, cfg.dtype, g, 0ul);
        } else {
            ulong val = (cfg.dtype <= 3u) ? as_type<ulong>(long(int(kv))) : ulong(kv);
            afStoreFixed(cfg.outData, cfg.dtype, g, val);
            if (cfg.outValid != 0ul) {
                atomic_fetch_or_explicit((device atomic_uint *)cfg.outValid + (g >> 5u),
                                         1u << (g & 31u), memory_order_relaxed);
            }
        }
    }
    if ((cfg.flags & 1u) != 0u && cfg.outAggData != 0ul) {
        afStoreFixed(cfg.outAggData, cfg.aggOutDtype, g, ulong(cnt));
        if (cfg.outAggValid != 0ul) {
            atomic_fetch_or_explicit((device atomic_uint *)cfg.outAggValid + (g >> 5u),
                                     1u << (g & 31u), memory_order_relaxed);
        }
    }
}


struct Part0KeyDesc {
    ulong data, valid, offs, lens, codes, dictValid;
    uint dtype, encKind, byteCount, pad;
};
struct Part0Cfg {
    uint rows, numKeys, partMask, maxOut;
    ulong globalMask;
    Part0KeyDesc keys[3];
};

inline ulong part0HashKey(Part0KeyDesc kd, uint row) {
    if (!afBitTest(kd.valid, row)) return 0xCAFEBABE12345678ul;
    if (kd.dtype == 11u) {
        uint idx = row;
        if (kd.encKind == 1u) {
            uint code = ((device const uint *)kd.codes)[row];
            if (code == 0xFFFFFFFFu || !afBitTest(kd.dictValid, code)) return 0xCAFEBABE12345678ul;
            return afHash64(ulong(code));
        } else if (kd.encKind == 2u) {
            uint code = ((device const uint *)kd.codes)[row];
            if (code == 0xFFFFFFFFu || !afBitTest(kd.dictValid, code)) return 0xCAFEBABE12345678ul;
            idx = code;
        }
        device const uint *offs = (device const uint *)kd.offs;
        uint beg = offs[idx];
        uint len = kd.lens ? ((device const uint *)kd.lens)[idx] : (offs[idx + 1u] - beg);
        return afStrHash64((device const uchar *)kd.data, kd.byteCount, beg, len);
    }
    ulong raw = afLoadFixed(kd.data, kd.dtype, row);
    if (kd.dtype == 8u || kd.dtype == 9u) raw = afToOrderKey64(kd.dtype, raw);
    return afHash64(raw);
}

kernel void agg_part0_select(device uint *outRowIds [[buffer(0)]],
                             device atomic_uint *outCountOvf [[buffer(1)]],
                             constant Part0Cfg &cfg [[buffer(2)]],
                             uint row [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    bool keep = false;
    if (row < cfg.rows && afBitTest(cfg.globalMask, row)) {
        ulong h = part0HashKey(cfg.keys[0], row);
        for (uint k = 1u; k < cfg.numKeys; ++k) {
            h = afHash64(h ^ (part0HashKey(cfg.keys[k], row) + ulong(k) * 0x9e3779b97f4a7c15ul));
        }
        keep = ((uint(h) & cfg.partMask) == 0u);
    }
    uint mask = uint(uint64_t(simd_vote::vote_t(simd_ballot(keep))));
    uint warpCnt = popcount(mask);
    if (warpCnt == 0u) return;
    uint myOff = popcount(mask & ((1u << lane) - 1u));
    uint base = 0u;
    if (lane == 0u) {
        base = atomic_fetch_add_explicit(&outCountOvf[0], warpCnt, memory_order_relaxed);
    }
    base = simd_broadcast(base, 0u);
    if (keep) {
        uint pos = base + myOff;
        if (pos < cfg.maxOut) outRowIds[pos] = row;
        else atomic_store_explicit(&outCountOvf[1], 1u, memory_order_relaxed);
    }
}
