// SPDX-License-Identifier: Apache-2.0
// Native Metal 4 GPU Fused Chained-Hash Join + Residual Predicate Shaders
#include <metal_stdlib>
using namespace metal;

struct JrColDesc {
    ulong data;
    ulong valid;
    ulong indexedIds;
    uint dtype;
    uint baseRows;
};

struct JrPred {
    uint op;        // 7..12 (EQ..GTE), 74 (IS_DISTINCT_FROM), 75 (IS_NOT_DISTINCT_FROM)
    uint cmpClass;  // 0=i64, 1=u64, 2=i128, 3=f32, 4=f64
    uint lhsKind;   // 0=buildCol, 1=probeCol, 2=const
    uint rhsKind;   // 0=buildCol, 1=probeCol, 2=const
    uint lhsCol;
    uint rhsCol;
    ulong lhsConstLo;
    long  lhsConstHi;
    ulong rhsConstLo;
    long  rhsConstHi;
};

struct JrBoolOp {
    uint kind; // 0=pred(a=predIdx), 1=AND(a,b), 2=OR(a,b), 3=NOT(a), 4=IS_TRUE(a), 5=IS_FALSE(a), 6=IS_NOT_TRUE(a), 7=IS_NOT_FALSE(a), 8=IS_NULL(a=colSlot,b=side), 9=IS_NOT_NULL(a=colSlot,b=side)
    uint a;
    uint b;
    uint dst;
};

struct JrCfg {
    uint builds;
    uint probes;
    uint htMask;
    uint joinKind;
    uint numPreds;
    uint hasInMask;
    uint numBoolOps;
    uint outBoolReg;
    uint useBloom;
    uint pad0;
    ulong capPairs;
    JrColDesc buildKey;
    JrColDesc probeKey;
    JrColDesc cols[8];
    JrPred preds[4];
    JrBoolOp boolOps[12];
};

inline bool jrBit(device const ulong *bits, uint r) {
    return ((bits[r >> 6u] >> (r & 63u)) & 1ul) != 0ul;
}

inline ulong jrHash64(ulong x) {
    x ^= x >> 33u;
    x *= 0xff51afd7ed558ccdul;
    x ^= x >> 33u;
    x *= 0xc4ceb9fe1a85ec53ul;
    x ^= x >> 33u;
    return x;
}

inline uint jrF32ToOrd(uint bits) {
    uint mag = bits & 0x7FFFFFFFu;
    if (mag == 0u) bits = 0u;
    if (mag > 0x7F800000u) bits = 0x7FC00000u;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

inline ulong jrF64ToOrd(ulong bits) {
    ulong mag = bits & 0x7FFFFFFFFFFFFFFFul;
    if (mag == 0ul) bits = 0ul;
    if (mag > 0x7FF0000000000000ul) bits = 0x7FF8000000000000ul;
    return (bits & 0x8000000000000000ul) ? ~bits : (bits ^ 0x8000000000000000ul);
}

inline bool jrResolveRow(JrColDesc c, uint r, thread uint &outRow) {
    if (c.indexedIds) {
        int raw = ((device const int *)c.indexedIds)[r];
        if (raw < 0) return false;
        outRow = uint(raw);
    } else {
        outRow = r;
    }
    if (outRow >= c.baseRows) return false;
    if (c.valid && !jrBit((device const ulong *)c.valid, outRow)) return false;
    return true;
}

inline ulong jrLoadKeyBits(ulong dataAddr, uint dtype, uint r) {
    switch (dtype) {
        case 0u: return ulong(long(((device const char *)dataAddr)[r]));
        case 1u: return ulong(long(((device const short *)dataAddr)[r]));
        case 2u: return ulong(long(((device const int *)dataAddr)[r]));
        case 3u: return ulong(((device const long *)dataAddr)[r]);
        case 4u: return ulong(((device const uchar *)dataAddr)[r]);
        case 5u: return ulong(((device const ushort *)dataAddr)[r]);
        case 6u: return ulong(((device const uint *)dataAddr)[r]);
        case 7u: return ((device const ulong *)dataAddr)[r];
        case 10u: return ulong(((device const uchar *)dataAddr)[r] != 0u);
        default: return 0ul;
    }
}

inline bool jrLoadKey(JrColDesc c, uint r, thread ulong &outKey) {
    uint rr = 0u;
    if (!jrResolveRow(c, r, rr)) return false;
    outKey = jrLoadKeyBits(c.data, c.dtype, rr);
    return true;
}

inline bool jrLoadOperand(constant JrCfg &cfg, uint kind, uint colIdx, ulong cLo, long cHi,
                          uint bRow, uint pRow, uint cmpClass,
                          thread ulong &outLo, thread long &outHi) {
    if (kind == 2u) {
        outLo = cLo;
        outHi = cHi;
        return true;
    }
    JrColDesc c = cfg.cols[colIdx];
    uint rr = 0u;
    if (!jrResolveRow(c, (kind == 0u) ? bRow : pRow, rr)) return false;
    if (cmpClass == 0u) {
        long v = 0l;
        switch (c.dtype) {
            case 0u: v = long(((device const char *)c.data)[rr]); break;
            case 1u: v = long(((device const short *)c.data)[rr]); break;
            case 2u: v = long(((device const int *)c.data)[rr]); break;
            case 3u: v = ((device const long *)c.data)[rr]; break;
            case 10u: v = long(((device const uchar *)c.data)[rr] != 0u); break;
            default: v = 0l; break;
        }
        outLo = ulong(v);
        outHi = (v < 0l) ? -1l : 0l;
    } else if (cmpClass == 1u) {
        ulong v = 0ul;
        switch (c.dtype) {
            case 4u: v = ulong(((device const uchar *)c.data)[rr]); break;
            case 5u: v = ulong(((device const ushort *)c.data)[rr]); break;
            case 6u: v = ulong(((device const uint *)c.data)[rr]); break;
            case 7u: v = ((device const ulong *)c.data)[rr]; break;
            default: v = 0ul; break;
        }
        outLo = v;
        outHi = 0l;
    } else if (cmpClass == 2u) {
        device const ulong *p128 = (device const ulong *)c.data;
        outLo = p128[ulong(rr) * 2ul];
        outHi = as_type<long>(p128[ulong(rr) * 2ul + 1ul]);
    } else if (cmpClass == 3u) {
        uint bits = ((device const uint *)c.data)[rr];
        outLo = ulong(jrF32ToOrd(bits));
        outHi = 0l;
    } else {
        ulong bits = ((device const ulong *)c.data)[rr];
        outLo = jrF64ToOrd(bits);
        outHi = 0l;
    }
    return true;
}

inline char jrEvalOnePred3VL(constant JrCfg &cfg, JrPred pr, uint bRow, uint pRow) {
    ulong lLo = 0ul, rLo = 0ul;
    long lHi = 0l, rHi = 0l;
    bool lOk = jrLoadOperand(cfg, pr.lhsKind, pr.lhsCol, pr.lhsConstLo, pr.lhsConstHi,
                             bRow, pRow, pr.cmpClass, lLo, lHi);
    bool rOk = jrLoadOperand(cfg, pr.rhsKind, pr.rhsCol, pr.rhsConstLo, pr.rhsConstHi,
                             bRow, pRow, pr.cmpClass, rLo, rHi);
    if (!lOk || !rOk) {
        if (pr.op == 74u) return (lOk != rOk) ? 1 : 0;
        if (pr.op == 75u) return (lOk == rOk) ? 1 : 0;
        return -1; // UNKNOWN
    }
    int cmp = 0;
    if (pr.cmpClass == 0u) {
        long lv = as_type<long>(lLo), rv = as_type<long>(rLo);
        cmp = int(lv > rv) - int(lv < rv);
    } else if (pr.cmpClass == 2u) {
        if (lHi != rHi) cmp = int(lHi > rHi) - int(lHi < rHi);
        else cmp = int(lLo > rLo) - int(lLo < rLo);
    } else {
        cmp = int(lLo > rLo) - int(lLo < rLo);
    }
    bool pass = false;
    switch (pr.op) {
        case 7u:  pass = (cmp == 0); break;
        case 8u:  pass = (cmp != 0); break;
        case 9u:  pass = (cmp < 0);  break;
        case 10u: pass = (cmp <= 0); break;
        case 11u: pass = (cmp > 0);  break;
        case 12u: pass = (cmp >= 0); break;
        case 74u: pass = (cmp != 0); break;
        case 75u: pass = (cmp == 0); break;
        default:  pass = false; break;
    }
    return pass ? 1 : 0;
}

inline bool jrEvalPreds(constant JrCfg &cfg, uint bRow, uint pRow) {
    char bregs[12];
    for (uint i = 0u; i < cfg.numBoolOps; ++i) {
        JrBoolOp bo = cfg.boolOps[i];
        char r = 0;
        if (bo.kind == 0u) {
            r = jrEvalOnePred3VL(cfg, cfg.preds[bo.a], bRow, pRow);
        } else if (bo.kind == 1u) {
            char x = bregs[bo.a], y = bregs[bo.b];
            r = (x == 0 || y == 0) ? 0 : ((x == 1 && y == 1) ? 1 : -1);
        } else if (bo.kind == 2u) {
            char x = bregs[bo.a], y = bregs[bo.b];
            r = (x == 1 || y == 1) ? 1 : ((x == 0 && y == 0) ? 0 : -1);
        } else if (bo.kind == 3u) {
            char x = bregs[bo.a];
            r = (x < 0) ? -1 : char(1 - x);
        } else if (bo.kind == 4u) {
            r = (bregs[bo.a] == 1) ? 1 : 0;
        } else if (bo.kind == 5u) {
            r = (bregs[bo.a] == 0) ? 1 : 0;
        } else if (bo.kind == 6u) {
            r = (bregs[bo.a] != 1) ? 1 : 0;
        } else if (bo.kind == 7u) {
            r = (bregs[bo.a] != 0) ? 1 : 0;
        } else if (bo.kind == 8u || bo.kind == 9u) {
            uint rr = 0u;
            bool ok = jrResolveRow(cfg.cols[bo.a], (bo.b == 0u) ? bRow : pRow, rr);
            r = (bo.kind == 8u) ? (ok ? 0 : 1) : (ok ? 1 : 0);
        }
        bregs[bo.dst] = r;
    }
    return bregs[cfg.outBoolReg] == 1;
}

kernel void jr_copy_u64(device const ulong *src [[buffer(0)]],
                        device ulong *dst [[buffer(1)]],
                        constant uint &words [[buffer(2)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid < words) dst[tid] = src[tid];
}

kernel void jr_hash_build(device atomic_uint *htHead [[buffer(0)]],
                          device uint *htNext [[buffer(1)]],
                          device atomic_uint *bloom [[buffer(2)]],
                          device ulong *htKey [[buffer(3)]],
                          constant JrCfg &cfg [[buffer(4)]],
                          uint b [[thread_position_in_grid]]) {
    if (b >= cfg.builds) return;
    ulong key = 0ul;
    if (!jrLoadKey(cfg.buildKey, b, key)) return;
    if ((cfg.useBloom & 2u) != 0u) htKey[b] = key;
    ulong h = jrHash64(key);
    if ((cfg.useBloom & 1u) != 0u && bloom) {
        uint w = uint(h) & 524287u;
        uint mask = (1u << (uint(h >> 19u) & 31u)) | (1u << (uint(h >> 24u) & 31u));
        atomic_fetch_or_explicit(&bloom[w], mask, memory_order_relaxed);
    }
    uint slot = uint(h) & cfg.htMask;
    uint prev = atomic_exchange_explicit(&htHead[slot], b, memory_order_relaxed);
    htNext[b] = prev;
}

inline bool jrBloomCheck(device const uint *bloom, ulong h, uint useBloom) {
    if ((useBloom & 1u) == 0u) return true;
    uint w = uint(h) & 524287u;
    uint mask = (1u << (uint(h >> 19u) & 31u)) | (1u << (uint(h >> 24u) & 31u));
    return (bloom[w] & mask) == mask;
}

kernel void jr_probe_semi_anti_mask(device const uint *htHead [[buffer(0)]],
                                    device const uint *htNext [[buffer(1)]],
                                    device const uint *bloom [[buffer(2)]],
                                    device const ulong *inMask [[buffer(3)]],
                                    device uint *outMaskU32 [[buffer(4)]],
                                    device atomic_uint *stats [[buffer(5)]],
                                    constant JrCfg &cfg [[buffer(6)]],
                                    uint p [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    bool active = (p < cfg.probes) && (!cfg.hasInMask || jrBit(inMask, p));
    bool matched = false;
    uint steps = 0u;
    if (active) {
        ulong pKey = 0ul;
        if (jrLoadKey(cfg.probeKey, p, pKey)) {
            ulong h = jrHash64(pKey);
            if (jrBloomCheck(bloom, h, cfg.useBloom)) {
                uint b = htHead[uint(h) & cfg.htMask];
                while (b != 0xFFFFFFFFu) {
                    ++steps;
                    ulong bKey = 0ul;
                    if (jrLoadKey(cfg.buildKey, b, bKey) && bKey == pKey && jrEvalPreds(cfg, b, p)) {
                        matched = true;
                        break;
                    }
                    b = htNext[b];
                }
            }
        }
    }
    bool keep = active && ((cfg.joinKind == 4u) ? matched : !matched);
    uint halfMask = uint(simd_vote::vote_t(simd_ballot(keep)));
    if (lane == 0u) {
        outMaskU32[p >> 5u] = halfMask;
        uint c = popcount(halfMask);
        if (c) atomic_fetch_add_explicit(&stats[0], c, memory_order_relaxed);
    }
    uint maxS = simd_max(steps);
    if (lane == 0u && maxS) {
        atomic_fetch_max_explicit(&stats[1], maxS, memory_order_relaxed);
    }
}

kernel void jr_probe_semi_anti_single_ids(device const uint *htHead [[buffer(0)]],
                                          device const uint *htNext [[buffer(1)]],
                                          device const uint *bloom [[buffer(2)]],
                                          device const ulong *inMask [[buffer(3)]],
                                          device uint *keepFlag [[buffer(4)]],
                                          device int *firstBuild [[buffer(5)]],
                                          device atomic_uint *stats [[buffer(6)]],
                                          constant JrCfg &cfg [[buffer(7)]],
                                          uint p [[thread_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    bool active = (p < cfg.probes) && (!cfg.hasInMask || jrBit(inMask, p));
    bool found = false;
    int fb = -1;
    uint steps = 0u;
    if (active) {
        ulong pKey = 0ul;
        if (jrLoadKey(cfg.probeKey, p, pKey)) {
            ulong h = jrHash64(pKey);
            if (jrBloomCheck(bloom, h, cfg.useBloom)) {
                uint b = htHead[uint(h) & cfg.htMask];
                while (b != 0xFFFFFFFFu) {
                    ++steps;
                    ulong bKey = 0ul;
                    if (jrLoadKey(cfg.buildKey, b, bKey) && bKey == pKey && jrEvalPreds(cfg, b, p)) {
                        if (!found) {
                            found = true;
                            fb = int(b);
                            if (cfg.joinKind != 7u) break; // SEMI/ANTI exit on first match
                        } else {
                            // SINGLE multi-match violation
                            atomic_store_explicit(&stats[2], 1u, memory_order_relaxed);
                            break;
                        }
                    }
                    b = htNext[b];
                }
            }
        }
    }
    bool keep = false;
    int outB = -1;
    if (active) {
        if (cfg.joinKind == 4u) { keep = found; outB = fb; }
        else if (cfg.joinKind == 5u) { keep = !found; outB = -1; }
        else { keep = true; outB = found ? fb : -1; } // SINGLE (7)
    }
    if (p < cfg.probes) {
        keepFlag[p] = keep ? 1u : 0u;
        firstBuild[p] = outB;
    }
    uint halfMask = uint(simd_vote::vote_t(simd_ballot(keep)));
    if (lane == 0u) {
        uint c = popcount(halfMask);
        if (c) atomic_fetch_add_explicit(&stats[0], c, memory_order_relaxed);
    }
    uint maxS = simd_max(steps);
    if (lane == 0u && maxS) {
        atomic_fetch_max_explicit(&stats[1], maxS, memory_order_relaxed);
    }
}

struct JrIndCfg {
    uint probeGroups;
    uint rightGroups;
    uint checkErr;
    uint totalIdx;
    ulong capPairs;
};

kernel void jr_make_indirect_semi(device const uint *stats [[buffer(0)]],
                                  device uint *indOut [[buffer(1)]],
                                  constant JrIndCfg &icfg [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    ulong total = ulong(stats[0]);
    bool err = (icfg.checkErr != 0u) && (stats[2] != 0u);
    bool ok = !err && total > 0ul && total <= icfg.capPairs;
    indOut[0] = ok ? icfg.probeGroups : 0u;
    indOut[1] = 1u;
    indOut[2] = 1u;
}

kernel void jr_emit_semi_anti_ids(device const uint *keepFlag [[buffer(0)]],
                                  device const int *firstBuild [[buffer(1)]],
                                  device const uint *offs [[buffer(2)]],
                                  device int *outP [[buffer(3)]],
                                  device int *outB [[buffer(4)]],
                                  constant JrCfg &cfg [[buffer(5)]],
                                  uint p [[thread_position_in_grid]]) {
    if (p >= cfg.probes || !keepFlag[p]) return;
    uint pos = offs[p];
    outP[pos] = int(p);
    if (outB) outB[pos] = firstBuild[p];
}

kernel void jr_probe_inner_append(device const uint *htHead [[buffer(0)]],
                                  device const uint *htNext [[buffer(1)]],
                                  device const uint *bloom [[buffer(2)]],
                                  device const ulong *htKey [[buffer(3)]],
                                  device const ulong *inMask [[buffer(4)]],
                                  device atomic_uint *outCount64 [[buffer(5)]],
                                  device int *outP [[buffer(6)]],
                                  device int *outB [[buffer(7)]],
                                  device atomic_uint *stats [[buffer(8)]],
                                  constant JrCfg &cfg [[buffer(9)]],
                                  uint p [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    bool active = (p < cfg.probes) && (!cfg.hasInMask || jrBit(inMask, p));
    bool inlineKey = (cfg.useBloom & 2u) != 0u;
    uint hits = 0u;
    uint steps = 0u;
    uint savedBucket = 0u;
    ulong pKey = 0ul;
    int cachedB[8];
    if (active && jrLoadKey(cfg.probeKey, p, pKey)) {
        ulong h = jrHash64(pKey);
        if (jrBloomCheck(bloom, h, cfg.useBloom)) {
            savedBucket = uint(h) & cfg.htMask;
            uint b = htHead[savedBucket];
            while (b != 0xFFFFFFFFu) {
                ++steps;
                ulong bKey = 0ul;
                bool keyMatch = inlineKey ? (htKey[b] == pKey)
                                          : (jrLoadKey(cfg.buildKey, b, bKey) && bKey == pKey);
                if (keyMatch && jrEvalPreds(cfg, b, p)) {
                    if (hits < 8u) cachedB[hits] = int(b);
                    ++hits;
                }
                b = htNext[b];
            }
        }
    }
    uint maxS = simd_max(steps);
    if (lane == 0u && maxS) {
        atomic_fetch_max_explicit(&stats[1], maxS, memory_order_relaxed);
    }
    uint warpHits = simd_sum(hits);
    if (warpHits == 0u) return;
    uint myOff = simd_prefix_exclusive_sum(hits);
    uint baseLo = 0u, skipStore = 0u;
    if (lane == 0u) {
        uint oldLo = atomic_fetch_add_explicit(&outCount64[0], warpHits, memory_order_relaxed);
        uint carry = (oldLo + warpHits < oldLo) ? 1u : 0u;
        uint oldHi = carry ? atomic_fetch_add_explicit(&outCount64[1], 1u, memory_order_relaxed)
                           : atomic_load_explicit(&outCount64[1], memory_order_relaxed);
        if (carry != 0u || oldHi != 0u) atomic_store_explicit(&stats[2], 1u, memory_order_relaxed);
        baseLo = oldLo;
        skipStore = (carry != 0u || oldHi != 0u || atomic_load_explicit(&stats[2], memory_order_relaxed) != 0u) ? 1u : 0u;
    }
    baseLo = simd_broadcast(baseLo, 0u);
    skipStore = simd_broadcast(skipStore, 0u);
    if (hits == 0u || skipStore != 0u) return;
    ulong basePos = ulong(baseLo) + ulong(myOff);
    if (basePos >= cfg.capPairs) return;
    uint cachedN = min(hits, 8u);
    for (uint i = 0u; i < cachedN; ++i) {
        ulong pos = basePos + ulong(i);
        if (pos >= cfg.capPairs) return;
        outP[pos] = int(p);
        outB[pos] = cachedB[i];
    }
    if (hits > 8u) {
        uint seen = 0u;
        uint b = htHead[savedBucket];
        while (b != 0xFFFFFFFFu) {
            ulong bKey = 0ul;
            bool keyMatch = inlineKey ? (htKey[b] == pKey)
                                      : (jrLoadKey(cfg.buildKey, b, bKey) && bKey == pKey);
            if (keyMatch && jrEvalPreds(cfg, b, p)) {
                if (seen >= 8u) {
                    ulong pos = basePos + ulong(seen);
                    if (pos >= cfg.capPairs) return;
                    outP[pos] = int(p);
                    outB[pos] = int(b);
                }
                ++seen;
            }
            b = htNext[b];
        }
    }
}

kernel void jr_probe_pairs_count(device const uint *htHead [[buffer(0)]],
                                 device const uint *htNext [[buffer(1)]],
                                 device const uint *bloom [[buffer(2)]],
                                 device const ulong *inMask [[buffer(3)]],
                                 device atomic_uint *buildMatched [[buffer(4)]],
                                 device ulong *counts [[buffer(5)]],
                                 device atomic_uint *stats [[buffer(6)]],
                                 constant JrCfg &cfg [[buffer(7)]],
                                 uint p [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    bool active = (p < cfg.probes) && (!cfg.hasInMask || jrBit(inMask, p));
    bool isLeft = (cfg.joinKind == 1u || cfg.joinKind == 3u);
    bool isRight = (cfg.joinKind == 2u || cfg.joinKind == 3u);
    uint cnt = 0u;
    uint steps = 0u;
    if (active) {
        ulong pKey = 0ul;
        if (jrLoadKey(cfg.probeKey, p, pKey)) {
            ulong h = jrHash64(pKey);
            if (jrBloomCheck(bloom, h, cfg.useBloom)) {
                uint b = htHead[uint(h) & cfg.htMask];
                while (b != 0xFFFFFFFFu) {
                    ++steps;
                    ulong bKey = 0ul;
                    if (jrLoadKey(cfg.buildKey, b, bKey) && bKey == pKey && jrEvalPreds(cfg, b, p)) {
                        ++cnt;
                        if (isRight) atomic_store_explicit(&buildMatched[b], 1u, memory_order_relaxed);
                    }
                    b = htNext[b];
                }
            }
        }
        if (isLeft && cnt == 0u) cnt = 1u;
    }
    if (p < cfg.probes) counts[p] = ulong(cnt);
    uint maxS = simd_max(steps);
    if (lane == 0u && maxS) {
        atomic_fetch_max_explicit(&stats[1], maxS, memory_order_relaxed);
    }
}

kernel void jr_right_unmatched_count(device const uint *buildMatched [[buffer(0)]],
                                     device ulong *counts [[buffer(1)]],
                                     constant JrCfg &cfg [[buffer(2)]],
                                     uint b [[thread_position_in_grid]]) {
    if (b >= cfg.builds) return;
    counts[cfg.probes + b] = (buildMatched[b] == 0u) ? 1ul : 0ul;
}

kernel void jr_make_indirect_pairs(device const ulong *offs [[buffer(0)]],
                                   device uint *indProbe [[buffer(1)]],
                                   device uint *indRight [[buffer(2)]],
                                   constant JrIndCfg &icfg [[buffer(3)]],
                                   uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    ulong total = offs[icfg.totalIdx];
    bool ok = total > 0ul && total <= icfg.capPairs;
    indProbe[0] = ok ? icfg.probeGroups : 0u;
    indProbe[1] = 1u;
    indProbe[2] = 1u;
    if (indRight) {
        indRight[0] = ok ? icfg.rightGroups : 0u;
        indRight[1] = 1u;
        indRight[2] = 1u;
    }
}

kernel void jr_probe_pairs_emit(device const uint *htHead [[buffer(0)]],
                                device const uint *htNext [[buffer(1)]],
                                device const ulong *inMask [[buffer(2)]],
                                device const ulong *offs [[buffer(3)]],
                                device int *outP [[buffer(4)]],
                                device int *outB [[buffer(5)]],
                                constant JrCfg &cfg [[buffer(6)]],
                                uint p [[thread_position_in_grid]]) {
    if (p >= cfg.probes) return;
    bool active = !cfg.hasInMask || jrBit(inMask, p);
    if (!active) return;
    ulong base = offs[p];
    ulong nextBase = offs[p + 1u];
    if (base == nextBase) return;
    ulong written = 0ul;
    ulong pKey = 0ul;
    if (jrLoadKey(cfg.probeKey, p, pKey)) {
        uint b = htHead[uint(jrHash64(pKey)) & cfg.htMask];
        while (b != 0xFFFFFFFFu) {
            ulong bKey = 0ul;
            if (jrLoadKey(cfg.buildKey, b, bKey) && bKey == pKey && jrEvalPreds(cfg, b, p)) {
                outP[base + written] = int(p);
                outB[base + written] = int(b);
                ++written;
            }
            b = htNext[b];
        }
    }
    if ((cfg.joinKind == 1u || cfg.joinKind == 3u) && written == 0ul) {
        outP[base] = int(p);
        outB[base] = -1;
    }
}

kernel void jr_right_unmatched_emit(device const uint *buildMatched [[buffer(0)]],
                                    device const ulong *offs [[buffer(1)]],
                                    device int *outP [[buffer(2)]],
                                    device int *outB [[buffer(3)]],
                                    constant JrCfg &cfg [[buffer(4)]],
                                    uint b [[thread_position_in_grid]]) {
    if (b >= cfg.builds || buildMatched[b] != 0u) return;
    ulong pos = offs[cfg.probes + b];
    outP[pos] = -1;
    outB[pos] = int(b);
}

// Reverse-Probe SEMI/ANTI with L2 Bloom Filter (when builds >> probes):
// Builds chained HT + 4M-bit (512 KB) L2 Bloom on the small probe side, then streams the large
// build side with L2 Bloom pre-reject + inline residual evaluation!
kernel void jr_rev_build_probe_ht(device atomic_uint *htHead [[buffer(0)]],
                                  device uint *htNext [[buffer(1)]],
                                  device atomic_uint *bloom [[buffer(2)]],
                                  device const ulong *inMask [[buffer(3)]],
                                  constant JrCfg &cfg [[buffer(4)]],
                                  uint p [[thread_position_in_grid]]) {
    if (p >= cfg.probes) return;
    if (cfg.hasInMask && !jrBit(inMask, p)) return;
    ulong key = 0ul;
    if (!jrLoadKey(cfg.probeKey, p, key)) return;
    ulong h = jrHash64(key);
    uint b0 = uint(h) & 16777215u;
    uint b1 = uint(h >> 32u) & 16777215u;
    atomic_fetch_or_explicit(&bloom[b0 >> 5u], 1u << (b0 & 31u), memory_order_relaxed);
    atomic_fetch_or_explicit(&bloom[b1 >> 5u], 1u << (b1 & 31u), memory_order_relaxed);
    uint slot = uint(h) & cfg.htMask;
    uint prev = atomic_exchange_explicit(&htHead[slot], p, memory_order_relaxed);
    htNext[p] = prev;
}

kernel void jr_rev_scan_build_semi_anti(device const uint *htHead [[buffer(0)]],
                                        device const uint *htNext [[buffer(1)]],
                                        device const uint *bloom [[buffer(2)]],
                                        device atomic_uint *probeMatched [[buffer(3)]],
                                        constant JrCfg &cfg [[buffer(4)]],
                                        uint b [[thread_position_in_grid]]) {
    if (b >= cfg.builds) return;
    ulong bKey = 0ul;
    if (!jrLoadKey(cfg.buildKey, b, bKey)) return;
    ulong h = jrHash64(bKey);
    uint b0 = uint(h) & 16777215u;
    if ((bloom[b0 >> 5u] & (1u << (b0 & 31u))) == 0u) return;
    uint b1 = uint(h >> 32u) & 16777215u;
    if ((bloom[b1 >> 5u] & (1u << (b1 & 31u))) == 0u) return;
    uint p = htHead[uint(h) & cfg.htMask];
    while (p != 0xFFFFFFFFu) {
        if (atomic_load_explicit(&probeMatched[p], memory_order_relaxed) == 0u) {
            ulong pKey = 0ul;
            if (jrLoadKey(cfg.probeKey, p, pKey) && pKey == bKey && jrEvalPreds(cfg, b, p)) {
                atomic_store_explicit(&probeMatched[p], b + 1u, memory_order_relaxed);
            }
        }
        p = htNext[p];
    }
}

kernel void jr_rev_finalize_mask(device const uint *probeMatched [[buffer(0)]],
                                 device const ulong *inMask [[buffer(1)]],
                                 device uint *outMaskU32 [[buffer(2)]],
                                 device atomic_uint *stats [[buffer(3)]],
                                 constant JrCfg &cfg [[buffer(4)]],
                                 uint p [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    bool active = (p < cfg.probes) && (!cfg.hasInMask || jrBit(inMask, p));
    bool matched = active && (probeMatched[p] != 0u);
    bool keep = active && ((cfg.joinKind == 4u) ? matched : !matched);
    uint halfMask = uint(simd_vote::vote_t(simd_ballot(keep)));
    if (lane == 0u) {
        outMaskU32[p >> 5u] = halfMask;
        uint c = popcount(halfMask);
        if (c) atomic_fetch_add_explicit(&stats[0], c, memory_order_relaxed);
    }
}

kernel void jr_rev_finalize_ids(device const uint *probeMatched [[buffer(0)]],
                                device const ulong *inMask [[buffer(1)]],
                                device uint *keepFlag [[buffer(2)]],
                                device atomic_uint *stats [[buffer(3)]],
                                constant JrCfg &cfg [[buffer(4)]],
                                uint p [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    bool active = (p < cfg.probes) && (!cfg.hasInMask || jrBit(inMask, p));
    bool matched = active && (probeMatched[p] != 0u);
    bool keep = active && ((cfg.joinKind == 4u) ? matched : !matched);
    if (p < cfg.probes) keepFlag[p] = keep ? 1u : 0u;
    uint halfMask = uint(simd_vote::vote_t(simd_ballot(keep)));
    if (lane == 0u) {
        uint c = popcount(halfMask);
        if (c) atomic_fetch_add_explicit(&stats[0], c, memory_order_relaxed);
    }
}

kernel void jr_rev_emit_ids_p(device const uint *keepFlag [[buffer(0)]],
                              device const uint *offs [[buffer(1)]],
                              device int *outP [[buffer(2)]],
                              constant JrCfg &cfg [[buffer(3)]],
                              uint p [[thread_position_in_grid]]) {
    if (p >= cfg.probes || !keepFlag[p]) return;
    outP[offs[p]] = int(p);
}

kernel void jr_rev_emit_ids_pb(device const uint *keepFlag [[buffer(0)]],
                               device const uint *probeMatched [[buffer(1)]],
                               device const uint *offs [[buffer(2)]],
                               device int *outP [[buffer(3)]],
                               device int *outB [[buffer(4)]],
                               constant JrCfg &cfg [[buffer(5)]],
                               uint p [[thread_position_in_grid]]) {
    if (p >= cfg.probes || !keepFlag[p]) return;
    uint pos = offs[p];
    outP[pos] = int(p);
    outB[pos] = (cfg.joinKind == 4u) ? (int(probeMatched[p]) - 1) : -1;
}
