// L2-cache-friendly 2-stage persistent-workgroup radix-partitioned hash aggregation
// (100% general SQL, zero query-specific assumptions, MSL 32-bit atomic_uint safe)

struct L2KeyDesc {
    ulong data;
    ulong valid;
    ulong offs;
    ulong lens;
    ulong dictCodes;
    ulong indexedIds;
    uint dtype;
    uint byteCount;
    uint encKind;   // 0 = fixed scalar, 1 = flat VARCHAR, 2 = canonical dict VARCHAR
    uint width;     // byte width for scalar (1/2/4/8)
};

struct L2AggCfg {
    uint rows;
    uint numParts;      // 256 or 512
    uint logParts;      // 8 or 9
    uint numHistBlocks; // <= 512
    uint htCap;         // per-worker power-of-2 HT capacity (e.g. 4096..65536)
    uint numWorkers;    // persistent threadgroup count (e.g. 24)
    uint numKeys;       // 1 or 2
    uint numStdAggs;    // 0..8
    uint numHints;      // 0..4
    uint stdWords;
    uint bmWords;
    uint totalAccWords; // even (8-byte aligned for atomic_ulong MIN/MAX)
    uint capGroups;     // output capacity (full mode) or maxCand (topK mode)
    uint topK;          // 0 = full output mode; 1..64 = exact per-partition Top-K mode
    uint primaryAggIdx;
    uint orderDesc;     // bit 0 = DESC, bit 1 = NULLS FIRST
    uint hasSec;
    uint secKeyIdx;
    uint secOrderDesc;  // bit 0 = DESC, bit 1 = NULLS FIRST
    uint hasMin;
    uint flags;         // bit 0 = needRepRows, bit 1 = tinyHasBm, bit 2 = tinyTwo64NonNull, bit 3 = primaryIsU32Count
    uint flatStrKeyIdx; // 0 or 1 if a single key is flat VARCHAR, else 0xFFFFFFFF
    ulong globalMask;
    L2KeyDesc keys[3];
    ulong outKeyData[3];
    ulong outKeyValid[3];
    AfStdAggDesc stdAggs[8];
    AfBmHintDesc hints[4];
};

struct L2WideRow {
    ulong k0;
    ulong k1;
    ulong v0;
    uint rowIdx;
    uint meta;
    // meta bits:
    //  0..1  : key null mask (bit k = 1 if key k is NULL)
    //  2     : agg0 valid & passes filter
    //  3     : bm0 valid & passes filter & in range
    //  4..11 : bm0 offset (0..255)
    //  12..23: flat VARCHAR key length (0..4094, 4095 = read d_lens via rowIdx)
    //  24..31: reserved / tag
};

struct L2MinMaxCfg {
    uint rows;
    uint dtype;
    ulong data;
    ulong valid;
    ulong filter;
    ulong globalMask;
};

kernel void agg_l2_minmax_i64(device atomic_ulong *minMaxOut [[buffer(0)]],
                              device atomic_uint *cntOut [[buffer(1)]],
                              constant L2MinMaxCfg &cfg [[buffer(2)]],
                              uint bid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint numGroups [[threadgroups_per_grid]]) {
    threadgroup ulong sMin[256];
    threadgroup ulong sMax[256];
    threadgroup uint sHas[256];
    ulong lMin = 0xFFFFFFFFFFFFFFFFul;
    ulong lMax = 0ul;
    uint lHas = 0u;
    const uint stride = numGroups * 256u;
    for (uint row = bid * 256u + tid; row < cfg.rows; row += stride) {
        if (cfg.globalMask && !afBitTest(cfg.globalMask, row)) continue;
        if (cfg.filter && !afBitTest(cfg.filter, row)) continue;
        if (cfg.valid && !afBitTest(cfg.valid, row)) continue;
        ulong raw = afLoadFixed(cfg.data, cfg.dtype, row);
        ulong ok = afToOrderKey64(cfg.dtype, raw);
        if (ok < lMin) lMin = ok;
        if (ok > lMax) lMax = ok;
        lHas = 1u;
    }
    sMin[tid] = lMin;
    sMax[tid] = lMax;
    sHas[tid] = lHas;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            if (sHas[tid + off]) {
                if (!sHas[tid] || sMin[tid + off] < sMin[tid]) sMin[tid] = sMin[tid + off];
                if (!sHas[tid] || sMax[tid + off] > sMax[tid]) sMax[tid] = sMax[tid + off];
                sHas[tid] = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u && sHas[0]) {
        atomic_min_explicit(&minMaxOut[0], sMin[0], memory_order_relaxed);
        atomic_max_explicit(&minMaxOut[1], sMax[0], memory_order_relaxed);
        atomic_fetch_add_explicit(&cntOut[0], 1u, memory_order_relaxed);
    }
}

inline uint l2MapRow(constant L2KeyDesc &kd, uint row) {
    if (!kd.indexedIds) return row;
    int id = ((device const int *)kd.indexedIds)[row];
    return (id < 0) ? 0xFFFFFFFFu : uint(id);
}

inline ulong l2LoadPrefix8(device const uchar *data, uint byteCount, uint off, uint len) {
    uint n = min(len, 8u);
    if (n == 0u) return 0ul;
    if (off + 8u <= byteCount) {
        ulong w = ulong(data[off]) | (ulong(data[off + 1u]) << 8u) |
                  (ulong(data[off + 2u]) << 16u) | (ulong(data[off + 3u]) << 24u) |
                  (ulong(data[off + 4u]) << 32u) | (ulong(data[off + 5u]) << 40u) |
                  (ulong(data[off + 6u]) << 48u) | (ulong(data[off + 7u]) << 56u);
        return (n == 8u) ? w : (w & ((1ul << (n * 8u)) - 1ul));
    }
    ulong w = 0ul;
    for (uint i = 0u; i < n; ++i) w |= ulong(data[off + i]) << (i * 8u);
    return w;
}

inline long l2FloorDiv(long a, long b) {
    long q = a / b, r = a % b;
    return (r != 0l && ((r < 0l) != (b < 0l))) ? (q - 1l) : q;
}

inline int3 l2CivilFromDays32(long days) {
    int z = int(days) + 719468;
    int era = (z >= 0 ? z : z - 146096) / 146097;
    uint doe = uint(z - era * 146097);
    uint yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
    int y = int(yoe) + era * 400;
    uint doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);
    uint mp = (5u * doy + 2u) / 153u;
    uint d = doy - (153u * mp + 2u) / 5u + 1u;
    uint m = mp + (mp < 10u ? 3u : uint(-9));
    return int3(y + int(m <= 2u), int(m), int(d));
}

inline ulong l2ApplyKeyXform(ulong raw, uint srcDtype, uint xformOp, thread bool &outNull) {
    int ik = 0;
    if (srcDtype == 2u) {
        int d32 = as_type<int>(uint(raw));
        if (d32 == 2147483647) ik = 1;
        else if (d32 == -2147483647) ik = -1;
        else if (d32 == (-2147483647 - 1)) ik = -2;
    } else {
        long r64 = as_type<long>(raw);
        if (r64 == 9223372036854775807l) ik = 1;
        else if (r64 == -9223372036854775807l) ik = -1;
        else if (r64 == (-9223372036854775807l - 1l)) ik = -2;
    }
    if (ik != 0) {
        if (xformOp >= 6u && xformOp <= 9u) {
            return ulong(ik == 1 ? 9223372036854775807l : (ik == -1 ? -9223372036854775807l : (-9223372036854775807l - 1l)));
        }
        if (xformOp == 10u) {
            return ulong(long(ik == 1 ? 2147483647 : (ik == -1 ? -2147483647 : (-2147483647 - 1))));
        }
        outNull = true;
        return 0ul;
    }
    long days = (srcDtype == 2u) ? long(as_type<int>(uint(raw))) : l2FloorDiv(as_type<long>(raw), 86400000000l);
    long us = (srcDtype == 2u) ? (days * 86400000000l) : as_type<long>(raw);
    long secs = (us - days * 86400000000l) / 1000000l;
    switch (xformOp) {
        case 1u: return ulong(long(l2CivilFromDays32(days).x));
        case 2u: return ulong(long(l2CivilFromDays32(days).y));
        case 3u: return ulong(long(l2CivilFromDays32(days).z));
        case 4u: return ulong(secs / 3600l);
        case 5u: return ulong((secs / 60l) % 60l);
        case 6u: return ulong(l2FloorDiv(us, 1000000l) * 1000000l);
        case 7u: return ulong(l2FloorDiv(us, 60000000l) * 60000000l);
        case 8u: return ulong(l2FloorDiv(us, 3600000000l) * 3600000000l);
        case 9u: return ulong(days * 86400000000l);
        case 10u: return ulong(days);
        case 11u: return ulong(secs % 60l);
        default: return raw;
    }
}

inline ulong l2LoadKeyAndHash(constant L2KeyDesc &kd, uint row, thread bool &isNull,
                             thread uint &outStrLen, thread ulong &outHash) {
    uint phys = l2MapRow(kd, row);
    if (phys == 0xFFFFFFFFu || (kd.valid && !afBitTest(kd.valid, phys))) {
        isNull = true;
        outStrLen = 0u;
        outHash = 0x517cc1b727220a95ul;
        return 0ul;
    }
    isNull = false;
    uint enc = kd.encKind & 0xFFu;
    uint xform = (kd.encKind >> 8u) & 0xFFu;
    if (enc == 0u) {
        ulong v = afLoadFixed(kd.data, kd.dtype, phys);
        if (xform != 0u) {
            bool xNull = false;
            v = l2ApplyKeyXform(v, kd.dtype, xform, xNull);
            if (xNull) {
                isNull = true;
                outStrLen = 0u;
                outHash = 0x517cc1b727220a95ul;
                return 0ul;
            }
        }
        outStrLen = 0u;
        outHash = afHash64(v);
        return v;
    }
    if (enc == 2u) {
        uint code = ((device const uint *)kd.dictCodes)[phys];
        outStrLen = 0u;
        outHash = afHash64(ulong(code));
        return ulong(code);
    }
    // Flat VARCHAR
    device const uint *offs = (device const uint *)kd.offs;
    uint beg = offs[phys];
    uint len = kd.lens ? ((device const uint *)kd.lens)[phys] : (offs[phys + 1u] - beg);
    outStrLen = (len < 4095u) ? len : 4095u;
    device const uchar *data = (device const uchar *)kd.data;
    ulong pref = l2LoadPrefix8(data, kd.byteCount, beg, len);
    if (len <= 8u) {
        outHash = afHash64(pref ^ (ulong(len) * 0xbf58476d1ce4e5b9ul));
    } else {
        outHash = afStrHash64(data, kd.byteCount, beg, len);
    }
    return pref;
}

inline ulong l2CombineHash3(ulong h0, ulong h1, ulong h2, uint numKeys, uint nullMask) {
    ulong h = afHash64(h0 ^ (ulong(nullMask) * 0x9e3779b97f4a7c15ul));
    if (numKeys > 1u) h = afHash64(h ^ (h1 + 0x9e3779b97f4a7c15ul));
    if (numKeys > 2u) h = afHash64(h ^ (h2 + 0xbf58476d1ce4e5b9ul));
    return h;
}

inline ulong l2CombineHash(ulong h0, ulong h1, uint numKeys, uint nullMask) {
    return l2CombineHash3(h0, h1, 0ul, numKeys, nullMask);
}

inline ulong l2RowHashFromTiny(uint4 t, constant L2AggCfg &cfg) {
    ulong k0 = ulong(t.x) | (ulong(t.y) << 32u);
    if (cfg.flags & (16u | 64u | 128u)) {
        return afHash64(k0);
    }
    if (cfg.flags & 4u) {
        ulong k1 = ulong(t.z) | (ulong(t.w) << 32u);
        return l2CombineHash(afHash64(k0), afHash64(k1), 2u, 0u);
    }
    uint nullMask = t.w & 3u;
    ulong h0 = (nullMask & 1u) ? 0x517cc1b727220a95ul : afHash64(k0);
    ulong h1 = 0ul;
    if (cfg.numKeys > 1u) {
        ulong k1 = (((cfg.keys[1].width >> 8u) ? ((cfg.keys[1].width >> 8u) - 1u) : cfg.keys[1].dtype) <= 3u) ? as_type<ulong>(long(int(t.z))) : ulong(t.z);
        h1 = (nullMask & 2u) ? 0x517cc1b727220a95ul : afHash64(k1);
    }
    return l2CombineHash(h0, h1, cfg.numKeys, nullMask);
}

inline ulong l2WideKeyHash(constant L2KeyDesc &kd, ulong kv, uint strLen, uint rowIdx, bool isNull) {
    if (isNull) return 0x517cc1b727220a95ul;
    if ((kd.encKind & 0xFFu) != 1u) return afHash64(kv);
    if (strLen <= 8u) return afHash64(kv ^ (ulong(strLen) * 0xbf58476d1ce4e5b9ul));
    uint phys = l2MapRow(kd, rowIdx);
    device const uint *offs = (device const uint *)kd.offs;
    uint beg = offs[phys];
    uint trueLen = (strLen == 4095u)
                       ? (kd.lens ? ((device const uint *)kd.lens)[phys] : (offs[phys + 1u] - beg))
                       : strLen;
    return afStrHash64((device const uchar *)kd.data, kd.byteCount, beg, trueLen);
}

inline bool l2WideKeyEq(constant L2KeyDesc &kd, ulong kvA, uint lenA, uint rowA, bool nullA,
                        ulong kvB, uint lenB, uint rowB, bool nullB) {
    if (nullA != nullB) return false;
    if (nullA) return true;
    if ((kd.encKind & 0xFFu) != 1u) return kvA == kvB;
    if (lenA != lenB || kvA != kvB) return false;
    if (lenA <= 8u) return true;
    uint pA = l2MapRow(kd, rowA);
    uint pB = l2MapRow(kd, rowB);
    device const uint *offs = (device const uint *)kd.offs;
    uint oA = offs[pA], oB = offs[pB];
    uint tA = (lenA == 4095u) ? (kd.lens ? ((device const uint *)kd.lens)[pA] : (offs[pA + 1u] - oA)) : lenA;
    uint tB = (lenB == 4095u) ? (kd.lens ? ((device const uint *)kd.lens)[pB] : (offs[pB + 1u] - oB)) : lenB;
    if (tA != tB) return false;
    device const uchar *data = (device const uchar *)kd.data;
    for (uint i = 8u; i < tA; ++i) {
        if (data[oA + i] != data[oB + i]) return false;
    }
    return true;
}

// ============================================================================
// PASS 1A: Threadgroup-local P-bin histogram (2 KB SMEM, zero global atomics!)
// ============================================================================
inline ulong l2SimdShuffleUpU64(ulong v, ushort d) {
    uint2 p = simd_shuffle_up(as_type<uint2>(v), d);
    return as_type<ulong>(p);
}
inline long l2SimdShuffleDownI64(long v, ushort d) {
    uint2 p = simd_shuffle_down(as_type<uint2>(v), d);
    return as_type<long>(p);
}
kernel void agg_l2_hist(device uint *blockHist [[buffer(0)]],
                        constant L2AggCfg &cfg [[buffer(1)]],
                        uint bid [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint sHist[512];
    const uint P = cfg.numParts;
    for (uint p = tid; p < P; p += 256u) {
        atomic_store_explicit(&sHist[p], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint shift = 64u - cfg.logParts;
    const uint stride = cfg.numHistBlocks * 256u;
    if ((cfg.flags & 32u) != 0u) {
        for (uint base = bid * 256u; base < cfg.rows; base += stride) {
            uint row = base + tid;
            bool active = (row < cfg.rows) && (!cfg.globalMask || afBitTest(cfg.globalMask, row));
            ulong k0 = 0ul;
            if (active) k0 = afLoadFixed(cfg.keys[0].data, cfg.keys[0].dtype, row);
            uint prevAct = simd_shuffle_up(active ? 1u : 0u, 1u);
            ulong prevK = l2SimdShuffleUpU64(k0, 1u);
            bool isHead = active && ((lane == 0u) || (prevAct == 0u) || (k0 != prevK));
            if (isHead) {
                ulong h = afHash64(k0);
                uint part = uint(h >> shift);
                atomic_fetch_add_explicit(&sHist[part], 1u, memory_order_relaxed);
            }
        }
    } else {
        for (uint row = bid * 256u + tid; row < cfg.rows; row += stride) {
            if (cfg.globalMask && !afBitTest(cfg.globalMask, row)) continue;
            bool n0 = false, n1 = false, n2 = false;
            uint sl0 = 0u, sl1 = 0u, sl2 = 0u;
            ulong h0 = 0ul, h1 = 0ul, h2 = 0ul;
            (void)l2LoadKeyAndHash(cfg.keys[0], row, n0, sl0, h0);
            if (cfg.numKeys > 1u) (void)l2LoadKeyAndHash(cfg.keys[1], row, n1, sl1, h1);
            if (cfg.numKeys > 2u) (void)l2LoadKeyAndHash(cfg.keys[2], row, n2, sl2, h2);
            uint nullMask = (n0 ? 1u : 0u) | (n1 ? 2u : 0u) | (n2 ? 4u : 0u);
            ulong h = l2CombineHash3(h0, h1, h2, cfg.numKeys, nullMask);
            uint part = uint(h >> shift);
            atomic_fetch_add_explicit(&sHist[part], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint *dst = blockHist + ulong(bid) * P;
    for (uint p = tid; p < P; p += 256u) {
        dst[p] = atomic_load_explicit(&sHist[p], memory_order_relaxed);
    }
}

// ============================================================================
// PASS 1B: Single-TG exact prefix sum over blockHist -> blockOff & partOff
// ============================================================================
kernel void agg_l2_prefix(device const uint *blockHist [[buffer(0)]],
                          device uint *blockOff [[buffer(1)]],
                          device uint *partOff [[buffer(2)]],
                          constant L2AggCfg &cfg [[buffer(3)]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sPartCnt[512];
    threadgroup uint sPartBase[512];
    const uint P = cfg.numParts;
    const uint B = cfg.numHistBlocks;

    for (uint p = tid; p < P; p += 256u) {
        uint acc = 0u;
        for (uint b = 0u; b < B; ++b) {
            uint idx = b * P + p;
            blockOff[idx] = acc;
            acc += blockHist[idx];
        }
        sPartCnt[p] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u;
        for (uint p = 0u; p < P; ++p) {
            sPartBase[p] = run;
            partOff[p] = run;
            run += sPartCnt[p];
        }
        partOff[P] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < P; p += 256u) {
        uint base = sPartBase[p];
        for (uint b = 0u; b < B; ++b) {
            blockOff[b * P + p] += base;
        }
    }
}

// ============================================================================
// PASS 1C (Tiny): Scatter 16-byte uint4 tuples into contiguous partitions
// ============================================================================
kernel void agg_l2_scatter_tiny(device const uint *blockOff [[buffer(0)]],
                                device uint4 *tuples [[buffer(1)]],
                                device atomic_uint *oorFlag [[buffer(2)]],
                                constant L2AggCfg &cfg [[buffer(3)]],
                                uint bid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint sOff[512];
    const uint P = cfg.numParts;
    device const uint *myOff = blockOff + ulong(bid) * P;
    for (uint p = tid; p < P; p += 256u) {
        atomic_store_explicit(&sOff[p], myOff[p], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint shift = 64u - cfg.logParts;
    const uint stride = cfg.numHistBlocks * 256u;
    if ((cfg.flags & 32u) != 0u) {
        const bool isSum = (cfg.flags & 16u) != 0u;
        const bool isMinMax = (cfg.flags & 64u) != 0u;
        const uint valDt = cfg.stdAggs[0].inDtype;
        const bool valSigned = (valDt <= 3u);
        const bool narrowRunSum = isSum && (cfg.stdAggs[0].narrowSum == 2u);
        const long sumOorLim = narrowRunSum ? ((1L << 62) / long(max(cfg.rows, 1u))) : (1L << 55);
        for (uint base = bid * 256u; base < cfg.rows; base += stride) {
            uint row = base + tid;
            bool active = (row < cfg.rows) && (!cfg.globalMask || afBitTest(cfg.globalMask, row));
            ulong k0 = 0ul;
            if (active) k0 = afLoadFixed(cfg.keys[0].data, cfg.keys[0].dtype, row);
            uint prevAct = simd_shuffle_up(active ? 1u : 0u, 1u);
            ulong prevK = l2SimdShuffleUpU64(k0, 1u);
            bool isHead = active && ((lane == 0u) || (prevAct == 0u) || (k0 != prevK));
            uint headMask = uint(simd_vote::vote_t(simd_ballot(isHead)));
            uint prefixMask = (lane == 31u) ? 0xFFFFFFFFu : ((1u << (lane + 1u)) - 1u);
            uint runId = active ? popcount(headMask & prefixMask) : 0xFFFFFFFFu;

            if (isSum) {
                long acc = 0L;
                if (active) {
                    ulong raw = afLoadFixed(cfg.stdAggs[0].data, valDt, row);
                    acc = valSigned ? as_type<long>(raw) : long(raw);
                    if ((narrowRunSum || valDt == 3u) && (acc >= sumOorLim || acc <= -sumOorLim)) {
                        atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
                    }
                }
                for (uint d = 1u; d < 32u; d <<= 1u) {
                    uint oId = simd_shuffle_down(runId, d);
                    long oV = l2SimdShuffleDownI64(acc, ushort(d));
                    if (active && (lane + d < 32u) && oId == runId) acc += oV;
                }
                if (isHead) {
                    uint part = uint(afHash64(k0) >> shift);
                    uint dst = atomic_fetch_add_explicit(&sOff[part], 1u, memory_order_relaxed);
                    ulong uAcc = as_type<ulong>(acc);
                    tuples[dst] = uint4(uint(k0), uint(k0 >> 32u), uint(uAcc), uint(uAcc >> 32u));
                }
            } else if (isMinMax) {
                uint rMin = 0xFFFFFFFFu;
                uint rMax = 0u;
                if (active) {
                    ulong raw = afLoadFixed(cfg.stdAggs[0].data, valDt, row);
                    uint ok32 = 0u;
                    if (valSigned) {
                        long sv = as_type<long>(raw);
                        if (long(int(sv)) != sv) atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
                        ok32 = uint(int(sv)) ^ 0x80000000u;
                    } else {
                        if (raw > 0xFFFFFFFFul) atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
                        ok32 = uint(raw);
                    }
                    rMin = ok32;
                    rMax = ok32;
                }
                for (uint d = 1u; d < 32u; d <<= 1u) {
                    uint oId = simd_shuffle_down(runId, d);
                    uint oMn = simd_shuffle_down(rMin, d);
                    uint oMx = simd_shuffle_down(rMax, d);
                    if (active && (lane + d < 32u) && oId == runId) {
                        rMin = min(rMin, oMn);
                        rMax = max(rMax, oMx);
                    }
                }
                if (isHead) {
                    uint part = uint(afHash64(k0) >> shift);
                    uint dst = atomic_fetch_add_explicit(&sOff[part], 1u, memory_order_relaxed);
                    tuples[dst] = uint4(uint(k0), uint(k0 >> 32u), rMin, rMax);
                }
            } else {
                // tiny1CountValid (flags & 128u): COUNT(*) or COUNT(col) with optional valid bitmask
                uint rCnt = 0u;
                if (active) {
                    rCnt = (cfg.stdAggs[0].op == 0u || !cfg.stdAggs[0].valid ||
                            afBitTest(cfg.stdAggs[0].valid, row)) ? 1u : 0u;
                }
                for (uint d = 1u; d < 32u; d <<= 1u) {
                    uint oId = simd_shuffle_down(runId, d);
                    uint oC = simd_shuffle_down(rCnt, d);
                    if (active && (lane + d < 32u) && oId == runId) rCnt += oC;
                }
                if (isHead) {
                    uint part = uint(afHash64(k0) >> shift);
                    uint dst = atomic_fetch_add_explicit(&sOff[part], 1u, memory_order_relaxed);
                    tuples[dst] = uint4(uint(k0), uint(k0 >> 32u), rCnt, 0u);
                }
            }
        }
        return;
    }
    const bool hasBm = (cfg.numHints > 0u);
    for (uint row = bid * 256u + tid; row < cfg.rows; row += stride) {
        if (cfg.globalMask && !afBitTest(cfg.globalMask, row)) continue;
        bool n0 = false, n1 = false;
        uint sl0 = 0u, sl1 = 0u;
        ulong h0 = 0ul, h1 = 0ul;
        ulong k0 = l2LoadKeyAndHash(cfg.keys[0], row, n0, sl0, h0);
        ulong k1 = 0ul;
        if (cfg.numKeys > 1u) k1 = l2LoadKeyAndHash(cfg.keys[1], row, n1, sl1, h1);
        uint nullMask = (n0 ? 1u : 0u) | (n1 ? 2u : 0u);
        ulong h = l2CombineHash(h0, h1, cfg.numKeys, nullMask);
        uint part = uint(h >> shift);
        uint dst = atomic_fetch_add_explicit(&sOff[part], 1u, memory_order_relaxed);

        uint bmVal = 0u;
        uint bmOk = 0u;
        if (hasBm) {
            constant AfBmHintDesc &hd = cfg.hints[0];
            bool pass = (!hd.filter || afBitTest(hd.filter, row)) &&
                        (!hd.valid || afBitTest(hd.valid, row));
            if (pass) {
                ulong raw = afLoadFixed(hd.data, hd.inDtype, row);
                ulong off = 0ul;
                bool ok = true;
                if (hd.isSigned) {
                    long sv = as_type<long>(raw);
                    if (sv < hd.minVal || sv > hd.maxVal) ok = false;
                    else off = ulong(sv - hd.minVal);
                } else {
                    ulong umin = ulong(hd.minVal), umax = ulong(hd.maxVal);
                    if (raw < umin || raw > umax) ok = false;
                    else off = raw - umin;
                }
                if (!ok || off >= ulong(hd.maxSpan)) {
                    atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
                } else {
                    bmVal = uint(off);
                    bmOk = 1u;
                }
            }
        }
        if (cfg.flags & 16u) {
            ulong raw = afLoadFixed(cfg.stdAggs[0].data, cfg.stdAggs[0].inDtype, row);
            tuples[dst] = uint4(uint(k0), uint(k0 >> 32u), uint(raw), uint(raw >> 32u));
        } else if (cfg.flags & 4u) {
            tuples[dst] = uint4(uint(k0), uint(k0 >> 32u), uint(k1), uint(k1 >> 32u));
        } else {
            uint z = (cfg.numKeys > 1u) ? uint(k1) : bmVal;
            uint meta = nullMask | (bmOk << 2u) | ((cfg.numKeys > 1u ? (bmVal & 0xFFu) : 0u) << 3u);
            tuples[dst] = uint4(uint(k0), uint(k0 >> 32u), z, meta);
        }
    }
}

// ============================================================================
// PASS 1D (Tiny 2-Level): 64 coarse buckets -> 32 fine micro-buckets each (2048 total, 100% L2 hit!)
// ============================================================================
kernel void agg_l2_subpart_tiny(device const uint *partOff1 [[buffer(0)]],
                                device const uint4 *tuplesIn [[buffer(1)]],
                                device uint4 *tuplesOut [[buffer(2)]],
                                device uint *partOff2 [[buffer(3)]],
                                constant L2AggCfg &cfg [[buffer(4)]],
                                uint bid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint sHist[64];
    threadgroup atomic_uint sOff[64];
    const uint subParts = cfg.numParts >> 6u; // 16 (1024), 32 (2048), or 64 (4096 total)
    const uint subMask = subParts - 1u;
    if (tid < subParts) atomic_store_explicit(&sHist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cStart = partOff1[bid];
    const uint cEnd = partOff1[bid + 1u];
    const uint cCnt = cEnd - cStart;
    for (uint i = tid; i < cCnt; i += 256u) {
        uint4 t = tuplesIn[cStart + i];
        uint sub = uint(l2RowHashFromTiny(t, cfg) >> (64u - cfg.logParts)) & subMask;
        atomic_fetch_add_explicit(&sHist[sub], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = cStart;
        for (uint s = 0u; s < subParts; ++s) {
            atomic_store_explicit(&sOff[s], run, memory_order_relaxed);
            partOff2[bid * subParts + s] = run;
            run += atomic_load_explicit(&sHist[s], memory_order_relaxed);
        }
        if (bid == 63u) partOff2[cfg.numParts] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < cCnt; i += 256u) {
        uint4 t = tuplesIn[cStart + i];
        uint sub = uint(l2RowHashFromTiny(t, cfg) >> (64u - cfg.logParts)) & subMask;
        uint dst = atomic_fetch_add_explicit(&sOff[sub], 1u, memory_order_relaxed);
        tuplesOut[dst] = t;
    }
}

kernel void agg_l2_subpart_wide(device const uint *partOff1 [[buffer(0)]],
                                device const L2WideRow *tuplesIn [[buffer(1)]],
                                device L2WideRow *tuplesOut [[buffer(2)]],
                                device uint *partOff2 [[buffer(3)]],
                                constant L2AggCfg &cfg [[buffer(4)]],
                                uint bid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint sHist[64];
    threadgroup atomic_uint sOff[64];
    const uint subParts = cfg.numParts >> 6u; // 16 (1024), 32 (2048), or 64 (4096 total)
    const uint subMask = subParts - 1u;
    if (tid < subParts) atomic_store_explicit(&sHist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cStart = partOff1[bid];
    const uint cEnd = partOff1[bid + 1u];
    const uint cCnt = cEnd - cStart;
    for (uint i = tid; i < cCnt; i += 256u) {
        uint sub = ((tuplesIn[cStart + i].meta >> 24u) >> (12u - cfg.logParts)) & subMask;
        atomic_fetch_add_explicit(&sHist[sub], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = cStart;
        for (uint s = 0u; s < subParts; ++s) {
            atomic_store_explicit(&sOff[s], run, memory_order_relaxed);
            partOff2[bid * subParts + s] = run;
            run += atomic_load_explicit(&sHist[s], memory_order_relaxed);
        }
        if (bid == 63u) partOff2[cfg.numParts] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < cCnt; i += 256u) {
        L2WideRow wr = tuplesIn[cStart + i];
        uint sub = ((wr.meta >> 24u) >> (12u - cfg.logParts)) & subMask;
        uint dst = atomic_fetch_add_explicit(&sOff[sub], 1u, memory_order_relaxed);
        tuplesOut[dst] = wr;
    }
}

// ============================================================================
// PASS 1C (Wide): Scatter 32-byte L2WideRow tuples (scalars + VARCHAR prefix8 + agg0 + bm0)
// ============================================================================
kernel void agg_l2_scatter_wide(device const uint *blockOff [[buffer(0)]],
                                device L2WideRow *tuples [[buffer(1)]],
                                device atomic_uint *oorFlag [[buffer(2)]],
                                constant L2AggCfg &cfg [[buffer(3)]],
                                uint bid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint sOff[512];
    const uint P = cfg.numParts;
    device const uint *myOff = blockOff + ulong(bid) * P;
    for (uint p = tid; p < P; p += 256u) {
        atomic_store_explicit(&sOff[p], myOff[p], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint shift = 64u - cfg.logParts;
    const uint stride = cfg.numHistBlocks * 256u;
    const bool cacheAgg0 = (cfg.numStdAggs > 0u && cfg.stdAggs[0].op >= 2u);
    const bool hasBm0 = (cfg.numHints > 0u);
    for (uint row = bid * 256u + tid; row < cfg.rows; row += stride) {
        if (cfg.globalMask && !afBitTest(cfg.globalMask, row)) continue;
        bool n0 = false, n1 = false, n2 = false;
        uint sl0 = 0u, sl1 = 0u, sl2 = 0u;
        ulong h0 = 0ul, h1 = 0ul, h2 = 0ul;
        ulong k0 = l2LoadKeyAndHash(cfg.keys[0], row, n0, sl0, h0);
        ulong k1 = 0ul, k2 = 0ul;
        if (cfg.numKeys > 1u) k1 = l2LoadKeyAndHash(cfg.keys[1], row, n1, sl1, h1);
        if (cfg.numKeys > 2u) k2 = l2LoadKeyAndHash(cfg.keys[2], row, n2, sl2, h2);
        uint nullMask = (n0 ? 1u : 0u) | (n1 ? 2u : 0u) | (n2 ? 4u : 0u);
        ulong h = l2CombineHash3(h0, h1, h2, cfg.numKeys, nullMask);
        uint part = uint(h >> shift);
        uint dst = atomic_fetch_add_explicit(&sOff[part], 1u, memory_order_relaxed);

        ulong v0 = (cfg.numKeys > 2u) ? k2 : 0ul;
        uint v0Valid = 0u;
        if (cacheAgg0 && cfg.numKeys <= 2u) {
            constant AfStdAggDesc &ad = cfg.stdAggs[0];
            bool ok = (!ad.filter || afBitTest(ad.filter, row)) &&
                      (!ad.valid || afBitTest(ad.valid, row));
            if (ok) {
                v0 = afLoadFixed(ad.data, ad.inDtype, row);
                v0Valid = 1u;
            }
        }
        uint bm0Ok = 0u, bm0Off = 0u;
        if (hasBm0) {
            constant AfBmHintDesc &hd = cfg.hints[0];
            bool pass = (!hd.filter || afBitTest(hd.filter, row)) &&
                        (!hd.valid || afBitTest(hd.valid, row));
            if (pass) {
                ulong raw = afLoadFixed(hd.data, hd.inDtype, row);
                ulong off = 0ul;
                bool ok = true;
                if (hd.isSigned) {
                    long sv = as_type<long>(raw);
                    if (sv < hd.minVal || sv > hd.maxVal) ok = false;
                    else off = ulong(sv - hd.minVal);
                } else {
                    ulong umin = ulong(hd.minVal), umax = ulong(hd.maxVal);
                    if (raw < umin || raw > umax) ok = false;
                    else off = raw - umin;
                }
                if (!ok || off >= ulong(hd.maxSpan)) {
                    atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
                } else {
                    bm0Off = uint(off) & 0xFFu;
                    bm0Ok = 1u;
                }
            }
        }
        uint slCache = (cfg.flatStrKeyIdx == 0u) ? sl0
                     : ((cfg.flatStrKeyIdx == 1u) ? sl1
                     : ((cfg.flatStrKeyIdx == 2u) ? sl2 : 0u));
        // When numKeys==3, bit 2 of meta stores key2-null (and cacheAgg0 is disabled)!
        // Store 5-bit sub-bucket in bits 24..28 for zero-rehash 2-level L2 micro-partitioning!
        uint sub5 = uint(h >> 52u) & 63u;
        uint meta = (cfg.numKeys > 2u)
                        ? (nullMask | (bm0Ok << 3u) | (bm0Off << 4u) | ((slCache & 0xFFFu) << 12u) | (sub5 << 24u))
                        : ((nullMask & 3u) | (v0Valid << 2u) | (bm0Ok << 3u) | (bm0Off << 4u) | ((slCache & 0xFFFu) << 12u) | (sub5 << 24u));
        L2WideRow wr;
        wr.k0 = k0;
        wr.k1 = k1;
        wr.v0 = v0;
        wr.rowIdx = row;
        wr.meta = meta;
        tuples[dst] = wr;
    }
}

// ============================================================================
// Shared Stage-2 Helpers: Order Key Extraction, Bitonic-256 Top-K, Finalization
// ============================================================================
inline void l2ExtractRank(device const uint *slotAcc, constant L2AggCfg &cfg,
                          thread uint &outNullTier, thread ulong &outRankP) {
    constant AfStdAggDesc &ad = cfg.stdAggs[cfg.primaryAggIdx];
    device const uint *src = slotAcc + ad.accOff;
    bool isNull = false;
    ulong ord = 0ul;
    if (ad.op == 0u || ad.op == 1u) {
        ord = ulong(src[0]);
    } else if (ad.op == 2u) {
        uint cnt = (ad.narrowSum == 2u) ? 1u : (ad.narrowSum ? src[2] : src[3]);
        if (cnt == 0u) {
            isNull = true;
        } else {
            ulong lo64 = ulong(src[0]) | (ulong(src[1]) << 32u);
            if (ad.narrowSum) {
                ord = lo64 ^ 0x8000000000000000ul;
            } else {
                long hi = long(int(src[2]));
                if (hi == 0L && (lo64 >> 63u) == 0ul) ord = lo64 ^ 0x8000000000000000ul;
                else if (hi == -1L && (lo64 >> 63u) == 1ul) ord = lo64 ^ 0x8000000000000000ul;
                else ord = (hi < 0L) ? 0ul : 0xFFFFFFFFFFFFFFFFul;
            }
        }
    } else if (ad.op == 3u) {
        uint cnt = ad.narrowSum ? src[2] : src[3];
        if (cnt == 0u) {
            isNull = true;
        } else {
            SoftF64 sVal = afSumToF64(src, ad.narrowSum != 0u);
            SoftF64 avg = f64_div(sVal, f64_from_u64(ulong(cnt)));
            ord = afToOrderKey64(9u, avg.bits);
        }
    } else {
        uint cnt = src[2];
        if (cnt == 0u) isNull = true;
        else ord = ulong(src[0]) | (ulong(src[1]) << 32u);
    }
    bool desc = (cfg.orderDesc & 1u) != 0u;
    bool nullsFirst = (cfg.orderDesc & 2u) != 0u;
    outNullTier = isNull ? (nullsFirst ? 3u : 1u) : 2u;
    outRankP = isNull ? 0ul : (desc ? ord : ~ord);
}

inline ulong l2ExtractSecRank(ulong rawKey, bool keyNull, uint dtype, uint secOrderDesc) {
    bool desc = (secOrderDesc & 1u) != 0u;
    bool nf = (secOrderDesc & 2u) != 0u;
    if (keyNull) return nf ? 0xFFFFFFFFFFFFFFFFul : 0ul;
    ulong ok = (dtype == 11u) ? rawKey : afToOrderKey64(dtype, rawKey);
    return desc ? ok : ~ok;
}

inline bool l2Better(uint nA, ulong pA, ulong sA, uint nB, ulong pB, ulong sB) {
    if (nA != nB) return nA > nB;
    if (pA != pB) return pA > pB;
    return sA > sB;
}

inline bool l2AtLeast(uint nA, ulong pA, ulong sA, uint nB, ulong pB, ulong sB) {
    if (nA != nB) return nA > nB;
    if (pA != pB) return pA > pB;
    return sA >= sB;
}

inline void l2BitonicSort256Desc(threadgroup uint *sN, threadgroup ulong *sP, threadgroup ulong *sS, uint tid) {
    for (uint k = 2u; k <= 256u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool wantDesc = ((tid & k) == 0u);
                uint nA = sN[tid], nB = sN[ixj];
                ulong pA = sP[tid], pB = sP[ixj];
                ulong sA = sS[tid], sB = sS[ixj];
                bool bBeatsA = l2Better(nB, pB, sB, nA, pA, sA);
                if (wantDesc ? bBeatsA : l2Better(nA, pA, sA, nB, pB, sB)) {
                    sN[tid] = nB; sN[ixj] = nA;
                    sP[tid] = pB; sP[ixj] = pA;
                    sS[tid] = sB; sS[ixj] = sA;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void l2WriteAggOutputs(device const uint *slotAcc, constant L2AggCfg &cfg, uint outIdx) {
    if ((cfg.flags & 64u) != 0u) {
        const uint minOk = slotAcc[0];
        const uint maxOk = slotAcc[1];
        for (uint a = 0u; a < cfg.numStdAggs; ++a) {
            constant AfStdAggDesc &ad = cfg.stdAggs[a];
            uint ok32 = (ad.op == 4u) ? minOk : maxOk;
            ulong raw = (ad.inDtype <= 3u) ? as_type<ulong>(long(int(ok32 ^ 0x80000000u))) : ulong(ok32);
            afStoreFixed(ad.outData, ad.outDtype, outIdx, raw);
            if (ad.outValid) {
                atomic_fetch_or_explicit((device atomic_uint *)ad.outValid + (outIdx >> 5u),
                                         1u << (outIdx & 31u), memory_order_relaxed);
            }
        }
        return;
    }
    for (uint a = 0u; a < cfg.numStdAggs; ++a) {
        constant AfStdAggDesc &ad = cfg.stdAggs[a];
        device const uint *src = slotAcc + ad.accOff;
        bool valid = true;
        if (ad.op == 0u || ad.op == 1u) {
            ((device ulong *)ad.outData)[outIdx] = ulong(src[0]);
        } else if (ad.op == 2u) {
            uint cnt = (ad.narrowSum == 2u) ? 1u : (ad.narrowSum ? src[2] : src[3]);
            if (cnt == 0u) {
                valid = false;
                if (ad.outDtype == 12u) {
                    ((device ulong *)ad.outData)[outIdx * 2u] = 0ul;
                    ((device ulong *)ad.outData)[outIdx * 2u + 1u] = 0ul;
                } else {
                    afStoreFixed(ad.outData, ad.outDtype, outIdx, 0ul);
                }
            } else {
                ulong lo64 = ulong(src[0]) | (ulong(src[1]) << 32u);
                if (ad.outDtype == 12u) {
                    long hi64 = ad.narrowSum ? ((as_type<long>(lo64) < 0L) ? -1L : 0L) : long(int(src[2]));
                    ((device ulong *)ad.outData)[outIdx * 2u] = lo64;
                    ((device ulong *)ad.outData)[outIdx * 2u + 1u] = as_type<ulong>(hi64);
                } else {
                    afStoreFixed(ad.outData, ad.outDtype, outIdx, lo64);
                }
            }
        } else if (ad.op == 3u) {
            uint cnt = ad.narrowSum ? src[2] : src[3];
            if (cnt == 0u) {
                valid = false;
                afStoreFixed(ad.outData, ad.outDtype, outIdx, 0ul);
                if (ad.outAvg) {
                    ((device ulong *)ad.outAvg)[outIdx * 2u] = 0ul;
                    ((device ulong *)ad.outAvg)[outIdx * 2u + 1u] = 0ul;
                }
            } else {
                SoftF64 sVal = afSumToF64(src, ad.narrowSum != 0u);
                SoftF64 avg = f64_div(sVal, f64_from_u64(ulong(cnt)));
                if (ad.outDtype == 8u) {
                    afStoreFixed(ad.outData, 8u, outIdx, ulong(as_type<uint>(f64_to_f32(avg))));
                } else {
                    ((device ulong *)ad.outData)[outIdx] = avg.bits;
                }
                if (ad.outAvg) {
                    ((device ulong *)ad.outAvg)[outIdx * 2u] = sVal.bits;
                    ((device ulong *)ad.outAvg)[outIdx * 2u + 1u] = ulong(cnt);
                }
            }
        } else {
            uint cnt = src[2];
            if (cnt == 0u) {
                valid = false;
                afStoreFixed(ad.outData, ad.outDtype, outIdx, 0ul);
            } else {
                ulong ok = ulong(src[0]) | (ulong(src[1]) << 32u);
                ulong raw = afFromOrderKey64(ad.inDtype, ok);
                afStoreFixed(ad.outData, ad.outDtype, outIdx, raw);
            }
        }
        if (valid && ad.outValid) {
            atomic_fetch_or_explicit((device atomic_uint *)ad.outValid + (outIdx >> 5u),
                                     1u << (outIdx & 31u), memory_order_relaxed);
        }
    }
    if (cfg.numHints > 0u) {
        device const uint *bm = slotAcc + cfg.stdWords;
        for (uint h = 0u; h < cfg.numHints; ++h) {
            constant AfBmHintDesc &hd = cfg.hints[h];
            uint cnt = 0u;
            for (uint w = 0u; w < hd.numWords32; ++w) cnt += popcount(bm[hd.wordOff32 + w]);
            ((device ulong *)hd.outData)[outIdx] = ulong(cnt);
            if (hd.outValid) {
                atomic_fetch_or_explicit((device atomic_uint *)hd.outValid + (outIdx >> 5u),
                                         1u << (outIdx & 31u), memory_order_relaxed);
            }
        }
    }
}

inline uint l2PartCap(uint pCnt, uint maxHtCap) {
    uint need = max(512u, pCnt * 2u);
    if (need >= maxHtCap) return maxHtCap;
    uint c = 512u;
    while (c < need && c < maxHtCap) c <<= 1u;
    return c;
}

inline void l2ClearWorkerHt(device atomic_uint *wRep, device atomic_uint *wAcc,
                            constant L2AggCfg &cfg, uint partCap, uint tid) {
    const uint totW = cfg.totalAccWords;
    for (uint s = tid; s < partCap; s += 256u) {
        atomic_store_explicit(&wRep[s], 0xFFFFFFFFu, memory_order_relaxed);
        device atomic_uint *base = wAcc + ulong(s) * totW;
        for (uint w = 0u; w < totW; ++w) {
            atomic_store_explicit(base + w, 0u, memory_order_relaxed);
        }
        if ((cfg.flags & 64u) != 0u) {
            atomic_store_explicit(base, 0xFFFFFFFFu, memory_order_relaxed);
            atomic_store_explicit(base + 1u, 0u, memory_order_relaxed);
        } else if (cfg.hasMin) {
            for (uint a = 0u; a < cfg.numStdAggs; ++a) {
                if (cfg.stdAggs[a].op == 4u) {
                    uint off = cfg.stdAggs[a].accOff;
                    atomic_store_explicit(base + off, 0xFFFFFFFFu, memory_order_relaxed);
                    atomic_store_explicit(base + off + 1u, 0xFFFFFFFFu, memory_order_relaxed);
                }
            }
        }
    }
}

// ============================================================================
// STAGE 2 (Tiny): Persistent-Workgroup L2-Resident Hash Agg on 16-byte tuples
// ============================================================================
kernel void agg_l2_reduce_tiny(device const uint *partOff [[buffer(0)]],
                               device const uint4 *tuples [[buffer(1)]],
                               device atomic_uint *htRep [[buffer(2)]],
                               device atomic_uint *htAcc [[buffer(3)]],
                               device atomic_uint *nextPart [[buffer(4)]],
                               device atomic_uint *outCount [[buffer(5)]],
                               device atomic_uint *globalCut [[buffer(6)]],
                               device atomic_uint *status [[buffer(7)]],
                               constant L2AggCfg &cfg [[buffer(8)]],
                               uint bid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sidx [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint sPart;
    threadgroup uint sOverflow;
    threadgroup uint sCnt[256];
    threadgroup uint sBase;
    threadgroup uint sN[256];
    threadgroup ulong sP[256];
    threadgroup ulong sS[256];
    threadgroup atomic_uint sTieCnt;
    threadgroup uint sTgTotal;

    const uint maxHtCap = cfg.htCap;
    const uint totW = cfg.totalAccWords;
    device atomic_uint *wRep = htRep + ulong(bid) * maxHtCap;
    device atomic_uint *wAcc = htAcc + ulong(bid) * maxHtCap * totW;
    const bool hasBm = (cfg.numHints > 0u);
    const bool twoKeys = (cfg.numKeys > 1u);
    const bool two64 = (cfg.flags & 4u) != 0u;
    const bool tiny1Sum = (cfg.flags & 16u) != 0u;
    const bool tiny1MinMax = (cfg.flags & 64u) != 0u;
    const bool tiny1CountV = (cfg.flags & 128u) != 0u;
    const bool tiny1Agg = tiny1Sum || tiny1MinMax || tiny1CountV;

    while (true) {
        if (tid == 0u) {
            uint np = cfg.numParts;
            if (atomic_load_explicit(&status[0], memory_order_relaxed) == 0u) {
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

        const uint htCap = l2PartCap(pCnt, maxHtCap);
        const uint htMask = htCap - 1u;
        l2ClearWorkerHt(wRep, wAcc, cfg, htCap, tid);
        threadgroup_barrier(mem_flags::mem_device);

        // Probe & accumulate completely inside L2!
        for (uint loc = tid; loc < pCnt; loc += 256u) {
            uint4 t = tuples[pStart + loc];
            ulong h = l2RowHashFromTiny(t, cfg);
            uint slot = uint(h) & htMask;
            uint found = 0xFFFFFFFFu;
            uint tNull = (two64 || tiny1Agg) ? 0u : (t.w & 3u);
            for (uint probe = 0u; probe < htCap; ++probe) {
                uint cur = atomic_load_explicit(&wRep[slot], memory_order_relaxed);
                if (cur == 0xFFFFFFFFu) {
                    uint exp = 0xFFFFFFFFu;
                    if (atomic_compare_exchange_weak_explicit(&wRep[slot], &exp, loc,
                                                              memory_order_relaxed, memory_order_relaxed)) {
                        found = slot;
                        break;
                    }
                    if (exp == 0xFFFFFFFFu) { --probe; continue; }
                    cur = exp;
                }
                uint4 ct = tuples[pStart + cur];
                bool eq = false;
                if (tiny1Agg) {
                    eq = (ct.x == t.x && ct.y == t.y);
                } else if (two64) {
                    eq = (ct.x == t.x && ct.y == t.y && ct.z == t.z && ct.w == t.w);
                } else {
                    uint cNull = ct.w & 3u;
                    eq = (cNull == tNull) &&
                         ((tNull & 1u) || (ct.x == t.x && ct.y == t.y)) &&
                         (!twoKeys || (tNull & 2u) || (ct.z == t.z));
                }
                if (eq) { found = slot; break; }
                slot = (slot + 1u) & htMask;
            }
            if (found == 0xFFFFFFFFu) {
                atomic_store_explicit(&status[0], 1u, memory_order_relaxed);
                break;
            }
            if (tiny1MinMax) {
                device atomic_uint *dst = wAcc + ulong(found) * totW;
                atomic_fetch_min_explicit(dst, t.z, memory_order_relaxed);
                atomic_fetch_max_explicit(dst + 1u, t.w, memory_order_relaxed);
            } else if (tiny1CountV) {
                device atomic_uint *dst = wAcc + ulong(found) * totW + cfg.stdAggs[0].accOff;
                if (t.z != 0u) atomic_fetch_add_explicit(dst, t.z, memory_order_relaxed);
            } else if (tiny1Sum) {
                constant AfStdAggDesc &ad = cfg.stdAggs[0];
                device atomic_uint *dst = wAcc + ulong(found) * totW + ad.accOff;
                ulong raw = ulong(t.z) | (ulong(t.w) << 32u);
                bool runSigned = ((cfg.flags & 32u) != 0u) || (ad.inDtype <= 3u);
                if (ad.narrowSum) {
                    afAtomicAddI64(dst, as_type<long>(raw));
                    if (ad.narrowSum == 1u) {
                        atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
                    }
                } else {
                    afAtomicAddI96(dst, raw, runSigned);
                    atomic_fetch_add_explicit(dst + 3u, 1u, memory_order_relaxed);
                }
            } else if (cfg.numStdAggs > 0u) {
                // SIMDgroup heavy-hitter coalescing for COUNT(*) / COUNT(non-null)
                uint hotS = simd_broadcast_first(found);
                bool isH = (found == hotS);
                uint hCnt = simd_sum(uint(isH));
                uint accOff0 = cfg.stdAggs[0].accOff;
                if (isH) {
                    if (simd_is_first()) {
                        atomic_fetch_add_explicit(wAcc + ulong(hotS) * totW + accOff0, hCnt, memory_order_relaxed);
                    }
                } else {
                    atomic_fetch_add_explicit(wAcc + ulong(found) * totW + accOff0, 1u, memory_order_relaxed);
                }
            }
            if (hasBm && !two64 && ((t.w & 4u) != 0u)) {
                uint bmOff = twoKeys ? ((t.w >> 3u) & 0xFFu) : t.z;
                uint wi = cfg.stdWords + cfg.hints[0].wordOff32 + (bmOff >> 5u);
                uint bit = 1u << (bmOff & 31u);
                atomic_fetch_or_explicit(wAcc + ulong(found) * totW + wi, bit, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) sOverflow = atomic_load_explicit(&status[0], memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sOverflow != 0u) break;

        if (cfg.topK == 0u) {
            // FULL OUTPUT MODE (only 2 TG barriers per partition!)
            uint myCnt = 0u;
            for (uint s = tid; s < htCap; s += 256u) {
                if (atomic_load_explicit(&wRep[s], memory_order_relaxed) != 0xFFFFFFFFu) ++myCnt;
            }
            sCnt[tid] = myCnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint sum = 0u;
                for (uint i = 0u; i < 256u; ++i) {
                    uint c = sCnt[i];
                    sCnt[i] = sum;
                    sum += c;
                }
                sBase = atomic_fetch_add_explicit(&outCount[0], sum, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint outIdx = sBase + sCnt[tid];
            const uint k0OutDt = (cfg.keys[0].width >> 8u) ? ((cfg.keys[0].width >> 8u) - 1u) : cfg.keys[0].dtype;
            const uint k1OutDt = twoKeys ? ((cfg.keys[1].width >> 8u) ? ((cfg.keys[1].width >> 8u) - 1u) : cfg.keys[1].dtype) : 0u;
            for (uint s = tid; s < htCap; s += 256u) {
                uint rep = atomic_load_explicit(&wRep[s], memory_order_relaxed);
                if (rep == 0xFFFFFFFFu) continue;
                uint idx = outIdx++;
                if (idx >= cfg.capGroups) continue;
                uint4 t = tuples[pStart + rep];
                uint nullMask = (two64 || tiny1Agg) ? 0u : (t.w & 3u);
                ulong k0 = ulong(t.x) | (ulong(t.y) << 32u);
                if (cfg.outKeyData[0]) {
                    if (!(nullMask & 1u)) {
                        afStoreFixed(cfg.outKeyData[0], k0OutDt, idx, k0);
                        if (cfg.outKeyValid[0]) {
                            atomic_fetch_or_explicit((device atomic_uint *)cfg.outKeyValid[0] + (idx >> 5u),
                                                     1u << (idx & 31u), memory_order_relaxed);
                        }
                    } else {
                        afStoreFixed(cfg.outKeyData[0], k0OutDt, idx, 0ul);
                    }
                }
                if (twoKeys && cfg.outKeyData[1]) {
                    if (!(nullMask & 2u)) {
                        ulong k1 = two64 ? (ulong(t.z) | (ulong(t.w) << 32u))
                                         : ((k1OutDt <= 3u) ? as_type<ulong>(long(int(t.z))) : ulong(t.z));
                        afStoreFixed(cfg.outKeyData[1], k1OutDt, idx, k1);
                        if (cfg.outKeyValid[1]) {
                            atomic_fetch_or_explicit((device atomic_uint *)cfg.outKeyValid[1] + (idx >> 5u),
                                                     1u << (idx & 31u), memory_order_relaxed);
                        }
                    } else {
                        afStoreFixed(cfg.outKeyData[1], k1OutDt, idx, 0ul);
                    }
                }
                l2WriteAggOutputs((device const uint *)(wAcc + ulong(s) * totW), cfg, idx);
            }
        } else {
            // EXACT PER-PARTITION TOP-K EXTRACTION MODE
            uint bN = 0u;
            ulong bP = 0ul, bS = 0ul;
            bool hasBest = false;
            uint myCnt = 0u;
            for (uint s = tid; s < htCap; s += 256u) {
                uint rep = atomic_load_explicit(&wRep[s], memory_order_relaxed);
                if (rep == 0xFFFFFFFFu) continue;
                ++myCnt;
                uint nT = 0u;
                ulong rP = 0ul;
                l2ExtractRank((device const uint *)(wAcc + ulong(s) * totW), cfg, nT, rP);
                ulong rS = 0ul;
                if (cfg.hasSec) {
                    uint4 t = tuples[pStart + rep];
                    uint nm = two64 ? 0u : (t.w & 3u);
                    bool kn = ((nm >> cfg.secKeyIdx) & 1u) != 0u;
                    ulong kv = (cfg.secKeyIdx == 0u)
                                   ? (ulong(t.x) | (ulong(t.y) << 32u))
                                   : (two64 ? (ulong(t.z) | (ulong(t.w) << 32u))
                                            : ((((cfg.keys[1].width >> 8u) ? ((cfg.keys[1].width >> 8u) - 1u) : cfg.keys[1].dtype) <= 3u) ? as_type<ulong>(long(int(t.z))) : ulong(t.z)));
                    rS = l2ExtractSecRank(kv, kn, cfg.keys[cfg.secKeyIdx].dtype, cfg.secOrderDesc);
                }
                if (!hasBest || l2Better(nT, rP, rS, bN, bP, bS)) {
                    bN = nT; bP = rP; bS = rS; hasBest = true;
                }
            }
            sCnt[tid] = myCnt;
            sN[tid] = hasBest ? bN : 0u;
            sP[tid] = hasBest ? bP : 0ul;
            sS[tid] = hasBest ? bS : 0ul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint tot = 0u;
                for (uint i = 0u; i < 256u; ++i) tot += sCnt[i];
                sTgTotal = tot;
                atomic_store_explicit(&sTieCnt, 0u, memory_order_relaxed);
            }
            l2BitonicSort256Desc(sN, sP, sS, tid);
            const uint K = cfg.topK;
            uint thN = (sTgTotal >= K) ? sN[K - 1u] : 0u;
            ulong thP = (sTgTotal >= K) ? sP[K - 1u] : 0ul;
            ulong thS = (sTgTotal >= K) ? sS[K - 1u] : 0ul;
            if (tid == 0u && sTgTotal >= K && thN == 2u && ((cfg.orderDesc & 2u) == 0u)) {
                uint pub = (cfg.flags & 8u) ? uint(thP) : uint(thP >> 32u);
                if (pub > 0u) atomic_fetch_max_explicit(&globalCut[0], pub, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device);
            uint gc = ((cfg.orderDesc & 2u) == 0u) ? atomic_load_explicit(&globalCut[0], memory_order_relaxed) : 0u;

            for (uint s = tid; s < htCap; s += 256u) {
                uint rep = atomic_load_explicit(&wRep[s], memory_order_relaxed);
                if (rep == 0xFFFFFFFFu) continue;
                uint nT = 0u;
                ulong rP = 0ul;
                l2ExtractRank((device const uint *)(wAcc + ulong(s) * totW), cfg, nT, rP);
                if (gc > 0u) {
                    if (nT == 1u) continue;
                    if (nT == 2u) {
                        uint curKey = (cfg.flags & 8u) ? uint(rP) : uint(rP >> 32u);
                        if (curKey < gc) continue;
                    }
                }
                ulong rS = 0ul;
                if (cfg.hasSec) {
                    uint4 t = tuples[pStart + rep];
                    uint nm = two64 ? 0u : (t.w & 3u);
                    bool kn = ((nm >> cfg.secKeyIdx) & 1u) != 0u;
                    ulong kv = (cfg.secKeyIdx == 0u)
                                   ? (ulong(t.x) | (ulong(t.y) << 32u))
                                   : (two64 ? (ulong(t.z) | (ulong(t.w) << 32u))
                                            : ((((cfg.keys[1].width >> 8u) ? ((cfg.keys[1].width >> 8u) - 1u) : cfg.keys[1].dtype) <= 3u) ? as_type<ulong>(long(int(t.z))) : ulong(t.z)));
                    rS = l2ExtractSecRank(kv, kn, cfg.keys[cfg.secKeyIdx].dtype, cfg.secOrderDesc);
                }
                if (sTgTotal >= K && thN > 0u) {
                    if (!l2AtLeast(nT, rP, rS, thN, thP, thS)) continue;
                    if (!cfg.hasSec && nT == thN && rP == thP &&
                        ((cfg.flags & 8u) || (rP != 0ul && rP != 0xFFFFFFFFFFFFFFFFul))) {
                        if (atomic_fetch_add_explicit(&sTieCnt, 1u, memory_order_relaxed) >= K) continue;
                    }
                }
                uint idx = atomic_fetch_add_explicit(&outCount[0], 1u, memory_order_relaxed);
                if (idx >= cfg.capGroups) {
                    atomic_store_explicit(&status[1], 1u, memory_order_relaxed);
                    continue;
                }
                uint4 t = tuples[pStart + rep];
                uint nullMask = (two64 || tiny1Agg) ? 0u : (t.w & 3u);
                ulong k0 = ulong(t.x) | (ulong(t.y) << 32u);
                if (cfg.outKeyData[0]) {
                    if (!(nullMask & 1u)) {
                        afStoreFixed(cfg.outKeyData[0], (cfg.keys[0].width >> 8u) ? ((cfg.keys[0].width >> 8u) - 1u) : cfg.keys[0].dtype, idx, k0);
                        if (cfg.outKeyValid[0]) {
                            atomic_fetch_or_explicit((device atomic_uint *)cfg.outKeyValid[0] + (idx >> 5u),
                                                     1u << (idx & 31u), memory_order_relaxed);
                        }
                    } else {
                        afStoreFixed(cfg.outKeyData[0], (cfg.keys[0].width >> 8u) ? ((cfg.keys[0].width >> 8u) - 1u) : cfg.keys[0].dtype, idx, 0ul);
                    }
                }
                if (twoKeys && cfg.outKeyData[1]) {
                    if (!(nullMask & 2u)) {
                        ulong k1 = two64 ? (ulong(t.z) | (ulong(t.w) << 32u))
                                         : ((((cfg.keys[1].width >> 8u) ? ((cfg.keys[1].width >> 8u) - 1u) : cfg.keys[1].dtype) <= 3u) ? as_type<ulong>(long(int(t.z))) : ulong(t.z));
                        afStoreFixed(cfg.outKeyData[1], (cfg.keys[1].width >> 8u) ? ((cfg.keys[1].width >> 8u) - 1u) : cfg.keys[1].dtype, idx, k1);
                        if (cfg.outKeyValid[1]) {
                            atomic_fetch_or_explicit((device atomic_uint *)cfg.outKeyValid[1] + (idx >> 5u),
                                                     1u << (idx & 31u), memory_order_relaxed);
                        }
                    } else {
                        afStoreFixed(cfg.outKeyData[1], (cfg.keys[1].width >> 8u) ? ((cfg.keys[1].width >> 8u) - 1u) : cfg.keys[1].dtype, idx, 0ul);
                    }
                }
                l2WriteAggOutputs((device const uint *)(wAcc + ulong(s) * totW), cfg, idx);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// STAGE 2 (Wide): Persistent-Workgroup L2-Resident Hash Agg on 32-byte L2WideRow
// ============================================================================
inline void l2AccumWideTuple(device atomic_uint *slotAcc, device atomic_uint *oorFlag,
                             constant L2AggCfg &cfg, L2WideRow wr, uint found,
                             device atomic_uint *wAcc, uint totW) {
    const uint row = wr.rowIdx;
    for (uint a = 0u; a < cfg.numStdAggs; ++a) {
        constant AfStdAggDesc &ad = cfg.stdAggs[a];
        if (ad.op == 0u) {
            bool okCs = (!ad.filter || afBitTest(ad.filter, row));
            uint hotS = simd_broadcast_first(found);
            bool isH = (found == hotS);
            uint hCnt = simd_sum(uint(isH && okCs));
            if (isH) {
                if (simd_is_first() && hCnt) {
                    atomic_fetch_add_explicit(wAcc + ulong(hotS) * totW + ad.accOff, hCnt, memory_order_relaxed);
                }
            } else if (okCs) {
                atomic_fetch_add_explicit(slotAcc + ad.accOff, 1u, memory_order_relaxed);
            }
            continue;
        }
        if (ad.op == 1u) {
            bool ok = (!ad.filter || afBitTest(ad.filter, row)) &&
                      (!ad.valid || afBitTest(ad.valid, row));
            if (ok) atomic_fetch_add_explicit(slotAcc + ad.accOff, 1u, memory_order_relaxed);
            continue;
        }
        bool ok = false;
        ulong raw = 0ul;
        if (a == 0u && cfg.numKeys <= 2u) {
            ok = ((wr.meta & 4u) != 0u);
            raw = wr.v0;
        } else {
            ok = (!ad.filter || afBitTest(ad.filter, row)) &&
                 (!ad.valid || afBitTest(ad.valid, row));
            if (ok) raw = afLoadFixed(ad.data, ad.inDtype, row);
        }
        if (!ok) continue;
        device atomic_uint *dst = slotAcc + ad.accOff;
        if (ad.op == 2u || ad.op == 3u) {
            if (ad.narrowSum) {
                afAtomicAddI64(dst, as_type<long>(raw));
                atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
            } else {
                afAtomicAddI96(dst, raw, ad.inDtype <= 3u);
                atomic_fetch_add_explicit(dst + 3u, 1u, memory_order_relaxed);
            }
        } else if (ad.op == 4u) {
            ulong okv = afToOrderKey64(ad.inDtype, raw);
            atomic_min_explicit((device atomic_ulong *)dst, okv, memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
        } else if (ad.op == 5u) {
            ulong okv = afToOrderKey64(ad.inDtype, raw);
            atomic_max_explicit((device atomic_ulong *)dst, okv, memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
        }
    }
    if (cfg.numHints > 0u) {
        device atomic_uint *slotBm = slotAcc + cfg.stdWords;
        if ((wr.meta & 8u) != 0u) {
            uint bm0Off = (wr.meta >> 4u) & 0xFFu;
            uint wi = cfg.hints[0].wordOff32 + (bm0Off >> 5u);
            atomic_fetch_or_explicit(slotBm + wi, 1u << (bm0Off & 31u), memory_order_relaxed);
        }
        for (uint h = 1u; h < cfg.numHints; ++h) {
            constant AfBmHintDesc &hd = cfg.hints[h];
            if (hd.filter && !afBitTest(hd.filter, row)) continue;
            if (hd.valid && !afBitTest(hd.valid, row)) continue;
            ulong raw = afLoadFixed(hd.data, hd.inDtype, row);
            ulong off = 0ul;
            bool ok = true;
            if (hd.isSigned) {
                long sv = as_type<long>(raw);
                if (sv < hd.minVal || sv > hd.maxVal) ok = false;
                else off = ulong(sv - hd.minVal);
            } else {
                ulong umin = ulong(hd.minVal), umax = ulong(hd.maxVal);
                if (raw < umin || raw > umax) ok = false;
                else off = raw - umin;
            }
            if (!ok || off >= ulong(hd.maxSpan)) {
                atomic_store_explicit(oorFlag, 1u, memory_order_relaxed);
                continue;
            }
            uint wi = hd.wordOff32 + uint(off >> 5u);
            atomic_fetch_or_explicit(slotBm + wi, 1u << (uint(off) & 31u), memory_order_relaxed);
        }
    }
}

kernel void agg_l2_reduce_wide(device const uint *partOff [[buffer(0)]],
                               device const L2WideRow *tuples [[buffer(1)]],
                               device atomic_uint *htRep [[buffer(2)]],
                               device atomic_uint *htAcc [[buffer(3)]],
                               device atomic_uint *nextPart [[buffer(4)]],
                               device atomic_uint *outCount [[buffer(5)]],
                               device atomic_uint *globalCut [[buffer(6)]],
                               device atomic_uint *status [[buffer(7)]],
                               device uint *outRepRows [[buffer(8)]],
                               device atomic_uint *oorFlag [[buffer(9)]],
                               constant L2AggCfg &cfg [[buffer(10)]],
                               uint bid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sPart;
    threadgroup uint sOverflow;
    threadgroup uint sCnt[256];
    threadgroup uint sBase;
    threadgroup uint sN[256];
    threadgroup ulong sP[256];
    threadgroup ulong sS[256];
    threadgroup atomic_uint sTieCnt;
    threadgroup uint sTgTotal;

    const uint maxHtCap = cfg.htCap;
    const uint totW = cfg.totalAccWords;
    device atomic_uint *wRep = htRep + ulong(bid) * maxHtCap;
    device atomic_uint *wAcc = htAcc + ulong(bid) * maxHtCap * totW;
    const bool twoKeys = (cfg.numKeys > 1u);
    const bool threeKeys = (cfg.numKeys > 2u);
    const bool needRep = (cfg.flags & 1u) != 0u;

    while (true) {
        if (tid == 0u) {
            uint np = cfg.numParts;
            if (atomic_load_explicit(&status[0], memory_order_relaxed) == 0u) {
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

        const uint htCap = l2PartCap(pCnt, maxHtCap);
        const uint htMask = htCap - 1u;
        l2ClearWorkerHt(wRep, wAcc, cfg, htCap, tid);
        threadgroup_barrier(mem_flags::mem_device);

        for (uint loc = tid; loc < pCnt; loc += 256u) {
            L2WideRow wr = tuples[pStart + loc];
            uint nm = wr.meta & (threeKeys ? 7u : 3u);
            uint slCache = (wr.meta >> 12u) & 0xFFFu;
            uint sl0 = (cfg.flatStrKeyIdx == 0u) ? slCache : 4095u;
            uint sl1 = (cfg.flatStrKeyIdx == 1u) ? slCache : 4095u;
            uint sl2 = (cfg.flatStrKeyIdx == 2u) ? slCache : 4095u;
            ulong h0 = l2WideKeyHash(cfg.keys[0], wr.k0, sl0, wr.rowIdx, (nm & 1u) != 0u);
            ulong h1 = twoKeys ? l2WideKeyHash(cfg.keys[1], wr.k1, sl1, wr.rowIdx, (nm & 2u) != 0u) : 0ul;
            ulong h2 = threeKeys ? l2WideKeyHash(cfg.keys[2], wr.v0, sl2, wr.rowIdx, (nm & 4u) != 0u) : 0ul;
            ulong h = l2CombineHash3(h0, h1, h2, cfg.numKeys, nm);
            uint slot = uint(h) & htMask;
            uint found = 0xFFFFFFFFu;
            for (uint probe = 0u; probe < htCap; ++probe) {
                uint cur = atomic_load_explicit(&wRep[slot], memory_order_relaxed);
                if (cur == 0xFFFFFFFFu) {
                    uint exp = 0xFFFFFFFFu;
                    if (atomic_compare_exchange_weak_explicit(&wRep[slot], &exp, loc,
                                                              memory_order_relaxed, memory_order_relaxed)) {
                        found = slot;
                        break;
                    }
                    if (exp == 0xFFFFFFFFu) { --probe; continue; }
                    cur = exp;
                }
                L2WideRow cr = tuples[pStart + cur];
                uint cnm = cr.meta & (threeKeys ? 7u : 3u);
                uint csl = (cr.meta >> 12u) & 0xFFFu;
                uint csl0 = (cfg.flatStrKeyIdx == 0u) ? csl : 4095u;
                uint csl1 = (cfg.flatStrKeyIdx == 1u) ? csl : 4095u;
                uint csl2 = (cfg.flatStrKeyIdx == 2u) ? csl : 4095u;
                bool eq = (cnm == nm) &&
                          l2WideKeyEq(cfg.keys[0], wr.k0, sl0, wr.rowIdx, (nm & 1u) != 0u,
                                      cr.k0, csl0, cr.rowIdx, (cnm & 1u) != 0u) &&
                          (!twoKeys || l2WideKeyEq(cfg.keys[1], wr.k1, sl1, wr.rowIdx, (nm & 2u) != 0u,
                                                   cr.k1, csl1, cr.rowIdx, (cnm & 2u) != 0u)) &&
                          (!threeKeys || l2WideKeyEq(cfg.keys[2], wr.v0, sl2, wr.rowIdx, (nm & 4u) != 0u,
                                                     cr.v0, csl2, cr.rowIdx, (cnm & 4u) != 0u));
                if (eq) { found = slot; break; }
                slot = (slot + 1u) & htMask;
            }
            if (found == 0xFFFFFFFFu) {
                atomic_store_explicit(&status[0], 1u, memory_order_relaxed);
                break;
            }
            l2AccumWideTuple(wAcc + ulong(found) * totW, oorFlag, cfg, wr, found, wAcc, totW);
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) sOverflow = atomic_load_explicit(&status[0], memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sOverflow != 0u) break;

        if (cfg.topK == 0u) {
            uint myCnt = 0u;
            for (uint s = tid; s < htCap; s += 256u) {
                if (atomic_load_explicit(&wRep[s], memory_order_relaxed) != 0xFFFFFFFFu) ++myCnt;
            }
            sCnt[tid] = myCnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint sum = 0u;
                for (uint i = 0u; i < 256u; ++i) {
                    uint c = sCnt[i];
                    sCnt[i] = sum;
                    sum += c;
                }
                sBase = atomic_fetch_add_explicit(&outCount[0], sum, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint outIdx = sBase + sCnt[tid];
            for (uint s = tid; s < htCap; s += 256u) {
                uint rep = atomic_load_explicit(&wRep[s], memory_order_relaxed);
                if (rep == 0xFFFFFFFFu) continue;
                uint idx = outIdx++;
                if (idx >= cfg.capGroups) continue;
                L2WideRow wr = tuples[pStart + rep];
                uint nm = wr.meta & (threeKeys ? 7u : 3u);
                if (needRep) outRepRows[idx] = wr.rowIdx;
                if (cfg.outKeyData[0] && (cfg.keys[0].encKind & 0xFFu) == 0u) {
                    if (!(nm & 1u)) {
                        afStoreFixed(cfg.outKeyData[0], (cfg.keys[0].width >> 8u) ? ((cfg.keys[0].width >> 8u) - 1u) : cfg.keys[0].dtype, idx, wr.k0);
                        if (cfg.outKeyValid[0]) {
                            atomic_fetch_or_explicit((device atomic_uint *)cfg.outKeyValid[0] + (idx >> 5u),
                                                     1u << (idx & 31u), memory_order_relaxed);
                        }
                    } else {
                        afStoreFixed(cfg.outKeyData[0], (cfg.keys[0].width >> 8u) ? ((cfg.keys[0].width >> 8u) - 1u) : cfg.keys[0].dtype, idx, 0ul);
                    }
                }
                if (twoKeys && cfg.outKeyData[1] && (cfg.keys[1].encKind & 0xFFu) == 0u) {
                    if (!(nm & 2u)) {
                        afStoreFixed(cfg.outKeyData[1], (cfg.keys[1].width >> 8u) ? ((cfg.keys[1].width >> 8u) - 1u) : cfg.keys[1].dtype, idx, wr.k1);
                        if (cfg.outKeyValid[1]) {
                            atomic_fetch_or_explicit((device atomic_uint *)cfg.outKeyValid[1] + (idx >> 5u),
                                                     1u << (idx & 31u), memory_order_relaxed);
                        }
                    } else {
                        afStoreFixed(cfg.outKeyData[1], (cfg.keys[1].width >> 8u) ? ((cfg.keys[1].width >> 8u) - 1u) : cfg.keys[1].dtype, idx, 0ul);
                    }
                }
                if (threeKeys && cfg.outKeyData[2] && (cfg.keys[2].encKind & 0xFFu) == 0u) {
                    if (!(nm & 4u)) {
                        afStoreFixed(cfg.outKeyData[2], (cfg.keys[2].width >> 8u) ? ((cfg.keys[2].width >> 8u) - 1u) : cfg.keys[2].dtype, idx, wr.v0);
                        if (cfg.outKeyValid[2]) {
                            atomic_fetch_or_explicit((device atomic_uint *)cfg.outKeyValid[2] + (idx >> 5u),
                                                     1u << (idx & 31u), memory_order_relaxed);
                        }
                    } else {
                        afStoreFixed(cfg.outKeyData[2], (cfg.keys[2].width >> 8u) ? ((cfg.keys[2].width >> 8u) - 1u) : cfg.keys[2].dtype, idx, 0ul);
                    }
                }
                l2WriteAggOutputs((device const uint *)(wAcc + ulong(s) * totW), cfg, idx);
            }
        } else {
            uint bN = 0u;
            ulong bP = 0ul, bS = 0ul;
            bool hasBest = false;
            uint myCnt = 0u;
            const bool secIsScalar = (cfg.hasSec != 0u && cfg.keys[cfg.secKeyIdx].encKind == 0u);
            for (uint s = tid; s < htCap; s += 256u) {
                uint rep = atomic_load_explicit(&wRep[s], memory_order_relaxed);
                if (rep == 0xFFFFFFFFu) continue;
                ++myCnt;
                uint nT = 0u;
                ulong rP = 0ul;
                l2ExtractRank((device const uint *)(wAcc + ulong(s) * totW), cfg, nT, rP);
                ulong rS = 0ul;
                if (secIsScalar) {
                    L2WideRow wr = tuples[pStart + rep];
                    uint nm = wr.meta & (threeKeys ? 7u : 3u);
                    bool kn = ((nm >> cfg.secKeyIdx) & 1u) != 0u;
                    ulong kv = (cfg.secKeyIdx == 0u) ? wr.k0 : ((cfg.secKeyIdx == 1u) ? wr.k1 : wr.v0);
                    rS = l2ExtractSecRank(kv, kn, cfg.keys[cfg.secKeyIdx].dtype, cfg.secOrderDesc);
                }
                if (!hasBest || l2Better(nT, rP, rS, bN, bP, bS)) {
                    bN = nT; bP = rP; bS = rS; hasBest = true;
                }
            }
            sCnt[tid] = myCnt;
            sN[tid] = hasBest ? bN : 0u;
            sP[tid] = hasBest ? bP : 0ul;
            sS[tid] = hasBest ? bS : 0ul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint tot = 0u;
                for (uint i = 0u; i < 256u; ++i) tot += sCnt[i];
                sTgTotal = tot;
                atomic_store_explicit(&sTieCnt, 0u, memory_order_relaxed);
            }
            l2BitonicSort256Desc(sN, sP, sS, tid);
            const uint K = cfg.topK;
            uint thN = (sTgTotal >= K) ? sN[K - 1u] : 0u;
            ulong thP = (sTgTotal >= K) ? sP[K - 1u] : 0ul;
            ulong thS = (sTgTotal >= K) ? sS[K - 1u] : 0ul;
            if (tid == 0u && sTgTotal >= K && thN == 2u && ((cfg.orderDesc & 2u) == 0u)) {
                uint pub = (cfg.flags & 8u) ? uint(thP) : uint(thP >> 32u);
                if (pub > 0u) atomic_fetch_max_explicit(&globalCut[0], pub, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device);
            uint gc = ((cfg.orderDesc & 2u) == 0u) ? atomic_load_explicit(&globalCut[0], memory_order_relaxed) : 0u;

            for (uint s = tid; s < htCap; s += 256u) {
                uint rep = atomic_load_explicit(&wRep[s], memory_order_relaxed);
                if (rep == 0xFFFFFFFFu) continue;
                uint nT = 0u;
                ulong rP = 0ul;
                l2ExtractRank((device const uint *)(wAcc + ulong(s) * totW), cfg, nT, rP);
                if (gc > 0u) {
                    if (nT == 1u) continue;
                    if (nT == 2u) {
                        uint curKey = (cfg.flags & 8u) ? uint(rP) : uint(rP >> 32u);
                        if (curKey < gc) continue;
                    }
                }
                ulong rS = 0ul;
                if (secIsScalar) {
                    L2WideRow wr = tuples[pStart + rep];
                    uint nm = wr.meta & (threeKeys ? 7u : 3u);
                    bool kn = ((nm >> cfg.secKeyIdx) & 1u) != 0u;
                    ulong kv = (cfg.secKeyIdx == 0u) ? wr.k0 : ((cfg.secKeyIdx == 1u) ? wr.k1 : wr.v0);
                    rS = l2ExtractSecRank(kv, kn, cfg.keys[cfg.secKeyIdx].dtype, cfg.secOrderDesc);
                }
                if (sTgTotal >= K && thN > 0u) {
                    if (cfg.hasSec && !secIsScalar) {
                        // VARCHAR secondary key: keep ALL ties on primary >= thP!
                        if (nT < thN || (nT == thN && rP < thP)) continue;
                    } else {
                        if (!l2AtLeast(nT, rP, rS, thN, thP, thS)) continue;
                        if (!cfg.hasSec && nT == thN && rP == thP &&
                            ((cfg.flags & 8u) || (rP != 0ul && rP != 0xFFFFFFFFFFFFFFFFul))) {
                            if (atomic_fetch_add_explicit(&sTieCnt, 1u, memory_order_relaxed) >= K) continue;
                        }
                    }
                }
                uint idx = atomic_fetch_add_explicit(&outCount[0], 1u, memory_order_relaxed);
                if (idx >= cfg.capGroups) {
                    atomic_store_explicit(&status[1], 1u, memory_order_relaxed);
                    continue;
                }
                L2WideRow wr = tuples[pStart + rep];
                outRepRows[idx] = wr.rowIdx;
                l2WriteAggOutputs((device const uint *)(wAcc + ulong(s) * totW), cfg, idx);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}


struct L2WinSet {
    uint winCount;
    uint pad[3];
    ulong k0[64];
    ulong k1[64];
    uint nm[64];
    uint ht[256]; // 0xFFFFFFFF = empty, else index 0..winCount-1
};

kernel void agg_l2_eval_topk_secondary(device const L2WinSet *ws [[buffer(0)]],
                                       device atomic_uint *secAcc [[buffer(1)]],
                                       constant L2AggCfg &cfg [[buffer(2)]],
                                       uint bid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint numGroups [[threadgroups_per_grid]]) {
    threadgroup uint sHt[256];
    threadgroup ulong sK0[64];
    threadgroup ulong sK1[64];
    threadgroup uint sNm[64];
    sHt[tid] = ws->ht[tid];
    if (tid < 64u) {
        sK0[tid] = ws->k0[tid];
        sK1[tid] = ws->k1[tid];
        sNm[tid] = ws->nm[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint winCount = ws->winCount;
    const bool twoKeys = (cfg.numKeys > 1u);
    const uint totW = cfg.totalAccWords;
    const uint stride = numGroups * 256u;

    for (uint row = bid * 256u + tid; row < cfg.rows; row += stride) {
        if (cfg.globalMask && !afBitTest(cfg.globalMask, row)) continue;
        bool n0 = false, n1 = false;
        uint sl0 = 0u, sl1 = 0u;
        ulong h0 = 0ul, h1 = 0ul;
        ulong k0 = l2LoadKeyAndHash(cfg.keys[0], row, n0, sl0, h0);
        ulong k1 = 0ul;
        if (twoKeys) k1 = l2LoadKeyAndHash(cfg.keys[1], row, n1, sl1, h1);
        uint nm = (n0 ? 1u : 0u) | (n1 ? 2u : 0u);
        ulong h = l2CombineHash(h0, h1, cfg.numKeys, nm);
        uint sl = uint(h) & 255u;
        uint matched = 0xFFFFFFFFu;
        for (uint p = 0u; p < 256u; ++p) {
            uint w = sHt[sl];
            if (w == 0xFFFFFFFFu) break;
            if (sNm[w] == nm && ((nm & 1u) || sK0[w] == k0) && (!twoKeys || (nm & 2u) || sK1[w] == k1)) {
                matched = w;
                break;
            }
            sl = (sl + 1u) & 255u;
        }
        if (matched >= winCount) continue;

        device atomic_uint *slotAcc = secAcc + ulong(matched) * totW;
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
                ulong okv = afToOrderKey64(ad.inDtype, raw);
                atomic_min_explicit((device atomic_ulong *)dst, okv, memory_order_relaxed);
                atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
            } else if (ad.op == 5u) {
                ulong okv = afToOrderKey64(ad.inDtype, raw);
                atomic_max_explicit((device atomic_ulong *)dst, okv, memory_order_relaxed);
                atomic_fetch_add_explicit(dst + 2u, 1u, memory_order_relaxed);
            }
        }
    }
}

kernel void agg_l2_finalize_topk_secondary(device const uint *secAcc [[buffer(0)]],
                                           constant L2AggCfg &cfg [[buffer(1)]],
                                           uint wIdx [[thread_position_in_grid]]) {
    if (wIdx >= cfg.capGroups) return;
    l2WriteAggOutputs(secAcc + ulong(wIdx) * cfg.totalAccWords, cfg, wIdx);
}
