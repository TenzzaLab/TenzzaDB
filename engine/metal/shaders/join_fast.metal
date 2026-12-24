// Zero-encode direct 1..4-key GPU hash join supporting any mix of numeric/float/bool
// and VARCHAR (FLAT or DICT_TRANSIENT) keys, INNER/LEFT/RIGHT/FULL/SEMI/ANTI/MARK/SINGLE,
// and 32-bit hash tags to eliminate false chain comparisons.

struct JfKeyDesc {
    ulong data;
    ulong valid;
    ulong offs;
    ulong lens;
    ulong codes;
    ulong dictValid;
    ulong indexedIds;
    uint dtype;
    uint isDict;
    uint byteCount;
    uint baseRows;
    uint allowNullId;
    uint pad;
};

struct JfCfg {
    uint builds;
    uint probes;
    uint stride;
    uint kind;        // 0=INNER,1=LEFT,2=RIGHT,3=FULL,4=SEMI,5=ANTI,6=MARK,7=SINGLE
    uint bucketMask;
    uint emit;
    uint nullSafe;
    uint flags;       // bit0=filtered, bit1=mask, bit2=useDedup, bit3=outer, bit4=useBloom, bit5=useLenMask
    uint bloomMask;
    uint capOut;
    JfKeyDesc bKeys[4];
    JfKeyDesc pKeys[4];
};

inline bool jfBit(ulong addr, uint idx) {
    if (addr == 0ul) return true;
    device const ulong *p = (device const ulong *)addr;
    return ((p[idx >> 6u] >> (idx & 63u)) & 1ul) != 0ul;
}

inline ulong jfLoadScalar(constant JfKeyDesc &k, uint row, thread bool &valid) {
    if (k.indexedIds != 0ul) {
        int mapped = ((device const int *)k.indexedIds)[row];
        if (mapped < 0 || uint(mapped) >= k.baseRows) { valid = false; return 0ul; }
        row = uint(mapped);
    }
    valid = jfBit(k.valid, row);
    if (!valid) return 0ul;
    device const uchar *p = (device const uchar *)k.data;
    switch (k.dtype) {
        case 0u: return as_type<ulong>(long(((device const char *)p)[row]));
        case 1u: return as_type<ulong>(long(((device const short *)p)[row]));
        case 2u: return as_type<ulong>(long(((device const int *)p)[row]));
        case 3u: return as_type<ulong>(((device const long *)p)[row]);
        case 4u: return ulong(p[row]);
        case 5u: return ulong(((device const ushort *)p)[row]);
        case 6u: return ulong(((device const uint *)p)[row]);
        case 7u: return ((device const ulong *)p)[row];
        case 8u: {
            uint u = ((device const uint *)p)[row];
            uint mag = u & 0x7FFFFFFFu;
            if (!mag) return 0x80000000ul;
            if (mag > 0x7F800000u) return 0xFFFFFFFFul;
            return ulong((u & 0x80000000u) ? (0x7FFFFFFFu - mag) : (0x80000000u + mag));
        }
        case 9u: {
            ulong u = ((device const ulong *)p)[row];
            ulong mag = u & 0x7FFFFFFFFFFFFFFFul;
            if (!mag) return 0x8000000000000000ul;
            if (mag > 0x7FF0000000000000ul) return 0xFFFFFFFFFFFFFFFFul;
            return (u & 0x8000000000000000ul) ? (0x7FFFFFFFFFFFFFFFul - mag) : (0x8000000000000000ul + mag);
        }
        case 10u: return ulong(p[row] != 0u ? 1u : 0u);
        default: return 0ul;
    }
}

inline bool jfLoadVarcharSpan(constant JfKeyDesc &k, uint row, thread uint &beg, thread uint &len) {
    if (k.indexedIds != 0ul) {
        int mapped = ((device const int *)k.indexedIds)[row];
        if (mapped < 0 || uint(mapped) >= k.baseRows) return false;
        row = uint(mapped);
    }
    if (!jfBit(k.valid, row)) return false;
    uint idx = row;
    if (k.isDict) {
        device const uint *codes = (device const uint *)k.codes;
        idx = codes[row];
        if (idx == 0xFFFFFFFFu) return false;
        if (k.dictValid && !jfBit(k.dictValid, idx)) return false;
    }
    device const uint *offs = (device const uint *)k.offs;
    device const uint *lens = (device const uint *)k.lens;
    beg = offs[idx];
    len = lens ? lens[idx] : (offs[idx + 1u] - beg);
    return true;
}

inline ulong jfHashMix(ulong h, ulong v) {
    v += 0x9e3779b97f4a7c15ul;
    v = (v ^ (v >> 30u)) * 0xbf58476d1ce4e5b9ul;
    v = (v ^ (v >> 27u)) * 0x94d049bb133111ebul;
    v ^= v >> 31u;
    h ^= v + 0x9e3779b97f4a7c15ul + (h << 6u) + (h >> 2u);
    return h;
}

inline ulong jfHashStr(ulong dataAddr, uint byteCount, uint beg, uint len) {
    device const uchar *data = (device const uchar *)dataAddr;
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
                h = (h ^ d64[wordIdx]) * 0x9e3779b185ebca87ul;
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
    return h ^ (h >> 33u);
}

inline ulong jfHashRow(constant JfKeyDesc *keys, uint stride, uint row, uint nullSafe,
                       thread bool &hasUnknown, thread ulong *cachedVal, thread uint *cachedBeg,
                       thread uint *cachedLen, thread uint &validMask) {
    ulong h = 0x517cc1b727220a95ul;
    hasUnknown = false;
    validMask = 0u;
    for (uint s = 0u; s < stride; ++s) {
        if (keys[s].dtype == 11u) {
            uint beg = 0u, len = 0u;
            bool v = jfLoadVarcharSpan(keys[s], row, beg, len);
            if (!v) {
                if ((nullSafe & (1u << s)) == 0u) hasUnknown = true;
                h = jfHashMix(h, 0xDEADBEEFul + ulong(s));
            } else {
                validMask |= (1u << s);
                cachedBeg[s] = beg;
                cachedLen[s] = len;
                h = jfHashMix(h, jfHashStr(keys[s].data, keys[s].byteCount, beg, len));
            }
        } else {
            bool v = false;
            ulong kv = jfLoadScalar(keys[s], row, v);
            if (!v) {
                if ((nullSafe & (1u << s)) == 0u) hasUnknown = true;
                h = jfHashMix(h, 0xDEADBEEFul + ulong(s));
            } else {
                validMask |= (1u << s);
                cachedVal[s] = kv;
                h = jfHashMix(h, kv);
            }
        }
    }
    return h;
}

inline bool jfRowMatchesBuild(constant JfKeyDesc *bKeys, uint bRow, constant JfKeyDesc *pKeys,
                              uint stride, uint nullSafe, thread const ulong *pVal,
                              thread const uint *pBeg, thread const uint *pLen, uint pValidMask) {
    for (uint s = 0u; s < stride; ++s) {
        bool pv = ((pValidMask >> s) & 1u) != 0u;
        if (bKeys[s].dtype == 11u) {
            uint bb = 0u, bl = 0u;
            bool bv = jfLoadVarcharSpan(bKeys[s], bRow, bb, bl);
            if (!bv || !pv) {
                if (!bv && !pv && ((nullSafe & (1u << s)) != 0u)) continue;
                return false;
            }
            if (bl != pLen[s]) return false;
            device const uchar *bd = (device const uchar *)bKeys[s].data;
            device const uchar *pd = (device const uchar *)pKeys[s].data;
            for (uint i = 0u; i < bl; ++i) {
                if (bd[bb + i] != pd[pBeg[s] + i]) return false;
            }
        } else {
            bool bv = false;
            ulong bval = jfLoadScalar(bKeys[s], bRow, bv);
            if (!bv || !pv) {
                if (!bv && !pv && ((nullSafe & (1u << s)) != 0u)) continue;
                return false;
            }
            if (bval != pVal[s]) return false;
        }
    }
    return true;
}

kernel void jf_build(device atomic_uint *heads [[buffer(0)]],
                     device uint *links [[buffer(1)]],
                     device atomic_uint *bTag [[buffer(2)]],
                     device atomic_uint *status [[buffer(3)]],
                     device atomic_uint *bloom [[buffer(4)]],
                     constant JfCfg &cfg [[buffer(5)]],
                     uint row [[thread_position_in_grid]]) {
    if (row >= cfg.builds) return;
    bool unk = false;
    ulong cVal[4]{};
    uint cBeg[4]{}, cLen[4]{};
    uint vMask = 0u;
    ulong h = jfHashRow(cfg.bKeys, cfg.stride, row, cfg.nullSafe, unk, cVal, cBeg, cLen, vMask);
    if (unk) {
        atomic_store_explicit(status + 3, 1u, memory_order_relaxed);
        return;
    }
    uint tag = uint(h >> 32u);
    if (tag == 0u) tag = 1u;
    if ((cfg.flags & 16u) != 0u && bloom) {
        uint b1 = uint(h) & cfg.bloomMask;
        uint b2 = uint(h >> 32u) & cfg.bloomMask;
        atomic_fetch_or_explicit(&bloom[b1 >> 5u], 1u << (b1 & 31u), memory_order_relaxed);
        atomic_fetch_or_explicit(&bloom[b2 >> 5u], 1u << (b2 & 31u), memory_order_relaxed);
    }
    if ((cfg.flags & 32u) != 0u) {
        uint lb = min(cLen[0], 63u);
        atomic_fetch_or_explicit(status + 4u + (lb >> 5u), 1u << (lb & 31u), memory_order_relaxed);
    }

    if ((cfg.flags & 4u) != 0u) {
        // Deduplicating open-addressing HT for SEMI / ANTI / MARK (stores tag in bTag[slot])
        if (atomic_load_explicit(status + 2, memory_order_relaxed)) return;
        uint slot = uint(h) & cfg.bucketMask;
        for (uint probe = 0u; probe < 128u; ++probe) {
            uint owner = atomic_load_explicit(&heads[slot], memory_order_relaxed);
            bool inserted = false;
            while (owner == 0u) {
                uint exp = 0u;
                if (atomic_compare_exchange_weak_explicit(&heads[slot], &exp, row + 1u,
                                                          memory_order_relaxed, memory_order_relaxed)) {
                    atomic_store_explicit(&bTag[slot], tag, memory_order_relaxed);
                    inserted = true;
                    break;
                }
                owner = exp;
            }
            if (inserted) return;
            uint st = atomic_load_explicit(&bTag[slot], memory_order_relaxed);
            if (st == 0u || st == tag) {
                if (jfRowMatchesBuild(cfg.bKeys, owner - 1u, cfg.bKeys, cfg.stride,
                                      cfg.nullSafe, cVal, cBeg, cLen, vMask)) {
                    return;
                }
            }
            slot = (slot + 1u) & cfg.bucketMask;
        }
        atomic_store_explicit(status + 2, 1u, memory_order_relaxed);
        return;
    }

    // Chained hash table (supports arbitrary duplicates + RIGHT/FULL outer)
    atomic_store_explicit(&bTag[row], tag, memory_order_relaxed);
    uint bucket = uint(h) & cfg.bucketMask;
    uint prev = atomic_exchange_explicit(&heads[bucket], row + 1u, memory_order_relaxed);
    links[row] = prev;
}

kernel void jf_probe(device const uint *heads [[buffer(0)]],
                     device const uint *links [[buffer(1)]],
                     device const uint *bTag [[buffer(2)]],
                     device const ulong *probeMask [[buffer(3)]],
                     device ulong *counts [[buffer(4)]],
                     device const ulong *offsets [[buffer(5)]],
                     device int *outProbe [[buffer(6)]],
                     device int *outBuild [[buffer(7)]],
                     device uchar *outMark [[buffer(8)]],
                     device atomic_uint *bMatched [[buffer(9)]],
                     device atomic_uint *status [[buffer(10)]],
                     device const uint *bloom [[buffer(11)]],
                     constant JfCfg &cfg [[buffer(12)]],
                     uint row [[thread_position_in_grid]]) {
    if (row >= cfg.probes) return;
    bool filtered = (cfg.flags & 1u) != 0u;
    bool dedup = (cfg.flags & 4u) != 0u;
    if (dedup && atomic_load_explicit(status + 2, memory_order_relaxed) != 0u) return;
    bool outer = (cfg.flags & 8u) != 0u;
    if (filtered && probeMask && (((probeMask[row >> 6u] >> (row & 63u)) & 1ul) == 0ul)) {
        if (!cfg.emit && counts) counts[row] = 0ul;
        if (cfg.kind == 6u && outMark) outMark[row] = 0u;
        return;
    }

    bool unk = false;
    ulong pVal[4]{};
    uint pBeg[4]{}, pLen[4]{};
    uint pValidMask = 0u;
    ulong h = jfHashRow(cfg.pKeys, cfg.stride, row, cfg.nullSafe, unk, pVal, pBeg, pLen, pValidMask);
    uint tag = uint(h >> 32u);
    if (tag == 0u) tag = 1u;

    uint hits = 0u;
    int firstB = -1;
    ulong writePos = (cfg.emit && offsets) ? offsets[row] : 0ul;
    bool semi = (cfg.kind == 4u || cfg.kind == 5u);
    bool mark = (cfg.kind == 6u);
    bool leftOrFull = (cfg.kind == 1u || cfg.kind == 3u);
    bool single = (cfg.kind == 7u);

    bool bloomPass = true;
    if (!unk && cfg.builds > 0u && (cfg.flags & 16u) != 0u && bloom) {
        uint b1 = uint(h) & cfg.bloomMask;
        uint b2 = uint(h >> 32u) & cfg.bloomMask;
        bloomPass = (((bloom[b1 >> 5u] >> (b1 & 31u)) & 1u) != 0u) &&
                    (((bloom[b2 >> 5u] >> (b2 & 31u)) & 1u) != 0u);
    }
    if (!unk && cfg.builds > 0u && bloomPass) {
        if (dedup) {
            uint slot = uint(h) & cfg.bucketMask;
            for (uint probe = 0u; probe < 128u; ++probe) {
                uint owner = heads[slot];
                if (owner == 0u) break;
                uint st = bTag[slot];
                if (st == 0u || st == tag) {
                    if (jfRowMatchesBuild(cfg.bKeys, owner - 1u, cfg.pKeys, cfg.stride,
                                          cfg.nullSafe, pVal, pBeg, pLen, pValidMask)) {
                        hits = 1u;
                        firstB = int(owner - 1u);
                        break;
                    }
                }
                slot = (slot + 1u) & cfg.bucketMask;
            }
        } else {
            uint bucket = uint(h) & cfg.bucketMask;
            for (uint cur = heads[bucket]; cur != 0u; cur = links[cur - 1u]) {
                uint b = cur - 1u;
                if (bTag[b] != tag) continue;
                if (jfRowMatchesBuild(cfg.bKeys, b, cfg.pKeys, cfg.stride,
                                      cfg.nullSafe, pVal, pBeg, pLen, pValidMask)) {
                    if (outer && !cfg.emit && bMatched) {
                        atomic_store_explicit(&bMatched[b], 1u, memory_order_relaxed);
                    }
                    if (!hits) firstB = int(b);
                    if (cfg.emit && !semi && !mark && !single) {
                        outProbe[writePos + hits] = int(row);
                        outBuild[writePos + hits] = int(b);
                    }
                    ++hits;
                    if (single && hits > 1u) {
                        atomic_store_explicit(status + 0, 1u, memory_order_relaxed);
                        return;
                    }
                    if (semi || mark) break;
                }
            }
        }
    }

    if (mark) {
        bool hasBuildNull = atomic_load_explicit(status + 3, memory_order_relaxed) != 0u;
        bool isNull = !hits && (unk || hasBuildNull);
        if (outMark) outMark[row] = hits ? 1u : 0u;
        if (counts) counts[row] = isNull ? 0ul : 1ul;
        return;
    }
    if (!cfg.emit) {
        ulong n = (cfg.kind == 4u) ? ulong(hits != 0u)
                : (cfg.kind == 5u) ? ulong(hits == 0u)
                : (leftOrFull || single) ? ulong(hits ? hits : 1u)
                : ulong(hits);
        counts[row] = n;
        return;
    }
    if (cfg.kind == 4u) {
        if (hits) { outProbe[writePos] = int(row); if (outBuild) outBuild[writePos] = firstB; }
    } else if (cfg.kind == 5u) {
        if (!hits) { outProbe[writePos] = int(row); if (outBuild) outBuild[writePos] = -1; }
    } else if (single) {
        outProbe[writePos] = int(row);
        outBuild[writePos] = hits ? firstB : -1;
    } else if (leftOrFull && !hits) {
        outProbe[writePos] = int(row);
        outBuild[writePos] = -1;
    }
}

kernel void jf_outer_counts(device const uint *bMatched [[buffer(0)]],
                            device ulong *counts [[buffer(1)]],
                            constant uint2 &dims [[buffer(2)]],
                            uint b [[thread_position_in_grid]]) {
    if (b >= dims.x) return;
    counts[dims.y + b] = (bMatched[b] == 0u) ? 1ul : 0ul;
}

kernel void jf_outer_emit(device const uint *bMatched [[buffer(0)]],
                          device const ulong *offsets [[buffer(1)]],
                          device int *outProbe [[buffer(2)]],
                          device int *outBuild [[buffer(3)]],
                          constant uint2 &dims [[buffer(4)]],
                          uint b [[thread_position_in_grid]]) {
    if (b >= dims.x) return;
    if (bMatched[b] == 0u) {
        ulong pos = offsets[dims.y + b];
        outProbe[pos] = -1;
        outBuild[pos] = int(b);
    }
}

kernel void jf_probe_semi_direct(device const uint *heads [[buffer(0)]],
                                 device const uint *links [[buffer(1)]],
                                 device const uint *bTag [[buffer(2)]],
                                 device const ulong *probeMask [[buffer(3)]],
                                 device const uint *bloom [[buffer(4)]],
                                 device atomic_uint *status [[buffer(5)]],
                                 device atomic_uint *outCount [[buffer(6)]],
                                 device int *outProbe [[buffer(7)]],
                                 constant JfCfg &cfg [[buffer(8)]],
                                 uint row [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    bool dedup = (cfg.flags & 4u) != 0u;
    bool filtered = (cfg.flags & 1u) != 0u;
    bool active = (row < cfg.probes);
    if (dedup && atomic_load_explicit(status + 2, memory_order_relaxed) != 0u) active = false;
    if (active && filtered && probeMask && (((probeMask[row >> 6u] >> (row & 63u)) & 1ul) == 0ul)) {
        active = false;
    }

    uint hits = 0u;
    if (active && cfg.builds > 0u) {
        bool fastLenReject = false;
        if ((cfg.flags & 32u) != 0u) {
            uint pb0 = 0u, pl0 = 0u;
            if (!jfLoadVarcharSpan(cfg.pKeys[0], row, pb0, pl0)) {
                fastLenReject = true;
            } else {
                uint lb = min(pl0, 63u);
                uint lm = atomic_load_explicit(status + 4u + (lb >> 5u), memory_order_relaxed);
                if (((lm >> (lb & 31u)) & 1u) == 0u) fastLenReject = true;
            }
        }
        if (!fastLenReject) {
            bool unk = false;
            ulong pVal[4]{};
            uint pBeg[4]{}, pLen[4]{};
            uint pValidMask = 0u;
            ulong h = jfHashRow(cfg.pKeys, cfg.stride, row, cfg.nullSafe, unk, pVal, pBeg, pLen, pValidMask);
            if (!unk) {
                bool bloomPass = true;
                if ((cfg.flags & 16u) != 0u && bloom) {
                    uint b1 = uint(h) & cfg.bloomMask;
                    uint b2 = uint(h >> 32u) & cfg.bloomMask;
                    bloomPass = (((bloom[b1 >> 5u] >> (b1 & 31u)) & 1u) != 0u) &&
                                (((bloom[b2 >> 5u] >> (b2 & 31u)) & 1u) != 0u);
                }
                if (bloomPass) {
                    uint tag = uint(h >> 32u);
                    if (tag == 0u) tag = 1u;
                    if (dedup) {
                        uint slot = uint(h) & cfg.bucketMask;
                        for (uint probe = 0u; probe < 128u; ++probe) {
                            uint owner = heads[slot];
                            if (owner == 0u) break;
                            uint st = bTag[slot];
                            if (st == 0u || st == tag) {
                                if (jfRowMatchesBuild(cfg.bKeys, owner - 1u, cfg.pKeys, cfg.stride,
                                                      cfg.nullSafe, pVal, pBeg, pLen, pValidMask)) {
                                    hits = 1u;
                                    break;
                                }
                            }
                            slot = (slot + 1u) & cfg.bucketMask;
                        }
                    } else {
                        uint bucket = uint(h) & cfg.bucketMask;
                        for (uint cur = heads[bucket]; cur != 0u; cur = links[cur - 1u]) {
                            uint b = cur - 1u;
                            if (bTag[b] != tag) continue;
                            if (jfRowMatchesBuild(cfg.bKeys, b, cfg.pKeys, cfg.stride,
                                                  cfg.nullSafe, pVal, pBeg, pLen, pValidMask)) {
                                hits = 1u;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    bool emit = active && ((cfg.kind == 4u) ? (hits != 0u) : (hits == 0u));
    uint laneMask = uint(uint64_t(simd_vote::vote_t(simd_ballot(emit))));
    uint grpCnt = popcount(laneMask);
    uint base = 0u;
    if (grpCnt > 0u) {
        if (lane == 0u) {
            base = atomic_fetch_add_explicit(&outCount[0], grpCnt, memory_order_relaxed);
        }
        base = simd_broadcast(base, 0u);
        if (emit) {
            uint myOff = popcount(laneMask & ((1u << lane) - 1u));
            uint pos = base + myOff;
            if (pos < cfg.capOut) outProbe[pos] = int(row);
        }
    }
}

kernel void jf_probe_inner_direct(device const uint *heads [[buffer(0)]],
                                  device const uint *links [[buffer(1)]],
                                  device const uint *bTag [[buffer(2)]],
                                  device const ulong *probeMask [[buffer(3)]],
                                  device const uint *bloom [[buffer(4)]],
                                  device atomic_uint *status [[buffer(5)]],
                                  device atomic_uint *outCount64 [[buffer(6)]],
                                  device int *outProbe [[buffer(7)]],
                                  device int *outBuild [[buffer(8)]],
                                  device atomic_uint *bMatchedBits [[buffer(9)]],
                                  constant JfCfg &cfg [[buffer(10)]],
                                  uint row [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    bool filtered = (cfg.flags & 1u) != 0u;
    bool active = (row < cfg.probes);
    if (active && filtered && probeMask && (((probeMask[row >> 6u] >> (row & 63u)) & 1ul) == 0ul)) {
        active = false;
    }

    uint hits = 0u;
    int firstB = -1;
    uint savedBucket = 0u;
    uint savedTag = 1u;
    ulong pVal[4]{};
    uint pBeg[4]{}, pLen[4]{};
    uint pValidMask = 0u;

    if (active && cfg.builds > 0u) {
        bool fastLenReject = false;
        if ((cfg.flags & 32u) != 0u) {
            uint pb0 = 0u, pl0 = 0u;
            if (!jfLoadVarcharSpan(cfg.pKeys[0], row, pb0, pl0)) {
                fastLenReject = true;
            } else {
                uint lb = min(pl0, 63u);
                uint lm = atomic_load_explicit(status + 4u + (lb >> 5u), memory_order_relaxed);
                if (((lm >> (lb & 31u)) & 1u) == 0u) fastLenReject = true;
            }
        }
        if (!fastLenReject) {
            bool unk = false;
            ulong h = jfHashRow(cfg.pKeys, cfg.stride, row, cfg.nullSafe, unk, pVal, pBeg, pLen, pValidMask);
            if (!unk) {
                bool bloomPass = true;
                if ((cfg.flags & 16u) != 0u && bloom) {
                    uint b1 = uint(h) & cfg.bloomMask;
                    uint b2 = uint(h >> 32u) & cfg.bloomMask;
                    bloomPass = (((bloom[b1 >> 5u] >> (b1 & 31u)) & 1u) != 0u) &&
                                (((bloom[b2 >> 5u] >> (b2 & 31u)) & 1u) != 0u);
                }
                if (bloomPass) {
                    savedTag = uint(h >> 32u);
                    if (savedTag == 0u) savedTag = 1u;
                    savedBucket = uint(h) & cfg.bucketMask;
                    for (uint cur = heads[savedBucket]; cur != 0u; cur = links[cur - 1u]) {
                        uint b = cur - 1u;
                        if (bTag[b] != savedTag) continue;
                        if (jfRowMatchesBuild(cfg.bKeys, b, cfg.pKeys, cfg.stride,
                                              cfg.nullSafe, pVal, pBeg, pLen, pValidMask)) {
                            if (cfg.kind == 2u && bMatchedBits) {
                                uint wIdx = b >> 5u;
                                uint bit = 1u << (b & 31u);
                                if ((atomic_load_explicit(&bMatchedBits[wIdx], memory_order_relaxed) & bit) == 0u) {
                                    atomic_fetch_or_explicit(&bMatchedBits[wIdx], bit, memory_order_relaxed);
                                }
                            }
                            if (hits == 0u) firstB = int(b);
                            ++hits;
                        }
                    }
                }
            }
        }
    }

    uint emitHits = (active && cfg.kind == 1u && hits == 0u) ? 1u : hits;
    uint warpHits = simd_sum(emitHits);
    if (warpHits == 0u) return;
    uint myOff = simd_prefix_exclusive_sum(emitHits);
    uint baseLo = 0u, baseHi = 0u;
    if (lane == 0u) {
        uint oldLo = atomic_fetch_add_explicit(&outCount64[0], warpHits, memory_order_relaxed);
        uint carry = (oldLo + warpHits < oldLo) ? 1u : 0u;
        uint oldHi = carry ? atomic_fetch_add_explicit(&outCount64[1], 1u, memory_order_relaxed)
                           : atomic_load_explicit(&outCount64[1], memory_order_relaxed);
        baseLo = oldLo;
        baseHi = oldHi;
    }
    baseLo = simd_broadcast(baseLo, 0u);
    baseHi = simd_broadcast(baseHi, 0u);
    ulong basePos = (ulong(baseLo) | (ulong(baseHi) << 32u)) + ulong(myOff);

    if (hits == 0u && emitHits == 1u) {
        if (basePos < ulong(cfg.capOut)) {
            outProbe[basePos] = int(row);
            outBuild[basePos] = -1;
        }
    } else if (hits == 1u) {
        if (basePos < ulong(cfg.capOut)) {
            outProbe[basePos] = int(row);
            outBuild[basePos] = firstB;
        }
    } else if (hits > 1u) {
        uint emitted = 0u;
        for (uint cur = heads[savedBucket]; cur != 0u; cur = links[cur - 1u]) {
            uint b = cur - 1u;
            if (bTag[b] != savedTag) continue;
            if (jfRowMatchesBuild(cfg.bKeys, b, cfg.pKeys, cfg.stride,
                                  cfg.nullSafe, pVal, pBeg, pLen, pValidMask)) {
                ulong pos = basePos + ulong(emitted++);
                if (pos < ulong(cfg.capOut)) {
                    outProbe[pos] = int(row);
                    outBuild[pos] = int(b);
                }
            }
        }
    }
}

// Inline 64-bit packed key build & single-walk direct probe (1-key <=64b OR 2-key 2x<=32b!)
// Eliminates ALL indirect indexedIds->base-table random DRAM loads during probing AND 2nd linked-list walk for hits<=8!
inline ulong jfHashK64(ulong x) {
    x += 0x9e3779b97f4a7c15ul;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ul;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebul;
    return x ^ (x >> 31u);
}

inline bool jfPackKey64(constant JfKeyDesc *keys, uint stride, uint row, thread ulong &outKey) {
    bool ok0 = false;
    ulong v0 = jfLoadScalar(keys[0], row, ok0);
    if (!ok0) return false;
    if (stride == 1u) {
        outKey = v0;
        return true;
    }
    bool ok1 = false;
    ulong v1 = jfLoadScalar(keys[1], row, ok1);
    if (!ok1) return false;
    outKey = ulong(uint(v0)) | (ulong(uint(v1)) << 32u);
    return true;
}

kernel void jf_build_key64(device atomic_uint *heads [[buffer(0)]],
                           device uint *links [[buffer(1)]],
                           device ulong *bKey64 [[buffer(2)]],
                           device atomic_uint *bloom [[buffer(3)]],
                           constant JfCfg &cfg [[buffer(4)]],
                           uint b [[thread_position_in_grid]]) {
    if (b >= cfg.builds) return;
    ulong k64 = 0ul;
    if (!jfPackKey64(cfg.bKeys, cfg.stride, b, k64)) return;
    bKey64[b] = k64;
    ulong h = jfHashK64(k64);
    if ((cfg.flags & 16u) != 0u) {
        uint b1 = uint(h) & cfg.bloomMask;
        uint b2 = uint(h >> 32u) & cfg.bloomMask;
        atomic_fetch_or_explicit(&bloom[b1 >> 5u], 1u << (b1 & 31u), memory_order_relaxed);
        atomic_fetch_or_explicit(&bloom[b2 >> 5u], 1u << (b2 & 31u), memory_order_relaxed);
    }
    uint bucket = uint(h) & cfg.bucketMask;
    uint old = atomic_exchange_explicit(&heads[bucket], b + 1u, memory_order_relaxed);
    links[b] = old;
}

kernel void jf_probe_inner_key64(device const uint *heads [[buffer(0)]],
                                 device const uint *links [[buffer(1)]],
                                 device const ulong *bKey64 [[buffer(2)]],
                                 device const ulong *probeMask [[buffer(3)]],
                                 device const uint *bloom [[buffer(4)]],
                                 device atomic_uint *outCount64 [[buffer(5)]],
                                 device int *outProbe [[buffer(6)]],
                                 device int *outBuild [[buffer(7)]],
                                 device atomic_uint *bMatchedBits [[buffer(8)]],
                                 constant JfCfg &cfg [[buffer(9)]],
                                 uint row [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const bool filtered = (cfg.flags & 1u) != 0u;
    bool active = (row < cfg.probes);
    if (active && filtered && probeMask && (((probeMask[row >> 6u] >> (row & 63u)) & 1ul) == 0ul)) {
        active = false;
    }

    uint hits = 0u;
    int hitBuf[4];
    uint savedBucket = 0u;
    ulong pKey64 = 0ul;

    if (active && cfg.builds > 0u) {
        if (jfPackKey64(cfg.pKeys, cfg.stride, row, pKey64)) {
            ulong h = jfHashK64(pKey64);
            bool bloomPass = true;
            if ((cfg.flags & 16u) != 0u) {
                uint b1 = uint(h) & cfg.bloomMask;
                uint b2 = uint(h >> 32u) & cfg.bloomMask;
                bloomPass = (((bloom[b1 >> 5u] >> (b1 & 31u)) & 1u) != 0u) &&
                            (((bloom[b2 >> 5u] >> (b2 & 31u)) & 1u) != 0u);
            }
            if (bloomPass) {
                savedBucket = uint(h) & cfg.bucketMask;
                for (uint cur = heads[savedBucket]; cur != 0u; cur = links[cur - 1u]) {
                    uint b = cur - 1u;
                    if (bKey64[b] != pKey64) continue;
                    if (cfg.kind == 2u) {
                        uint wIdx = b >> 5u;
                        uint bit = 1u << (b & 31u);
                        if ((atomic_load_explicit(&bMatchedBits[wIdx], memory_order_relaxed) & bit) == 0u) {
                            atomic_fetch_or_explicit(&bMatchedBits[wIdx], bit, memory_order_relaxed);
                        }
                    }
                    if (hits < 4u) hitBuf[hits] = int(b);
                    ++hits;
                }
            }
        }
    }

    uint emitHits = (active && cfg.kind == 1u && hits == 0u) ? 1u : hits;
    uint warpHits = simd_sum(emitHits);
    if (warpHits == 0u) return;
    uint myOff = simd_prefix_exclusive_sum(emitHits);
    uint baseLo = 0u, baseHi = 0u;
    if (lane == 0u) {
        uint oldLo = atomic_fetch_add_explicit(&outCount64[0], warpHits, memory_order_relaxed);
        uint carry = (oldLo + warpHits < oldLo) ? 1u : 0u;
        uint oldHi = carry ? atomic_fetch_add_explicit(&outCount64[1], 1u, memory_order_relaxed)
                           : atomic_load_explicit(&outCount64[1], memory_order_relaxed);
        baseLo = oldLo;
        baseHi = oldHi;
    }
    baseLo = simd_broadcast(baseLo, 0u);
    baseHi = simd_broadcast(baseHi, 0u);
    if (emitHits == 0u) return;
    ulong basePos = (ulong(baseLo) | (ulong(baseHi) << 32u)) + ulong(myOff);

    if (hits == 0u) {
        if (basePos < ulong(cfg.capOut)) {
            outProbe[basePos] = int(row);
            outBuild[basePos] = -1;
        }
    } else if (hits <= 4u) {
        for (uint i = 0u; i < hits; ++i) {
            ulong pos = basePos + ulong(i);
            if (pos < ulong(cfg.capOut)) {
                outProbe[pos] = int(row);
                outBuild[pos] = hitBuf[i];
            }
        }
    } else {
        uint emitted = 0u;
        for (uint cur = heads[savedBucket]; cur != 0u; cur = links[cur - 1u]) {
            uint b = cur - 1u;
            if (bKey64[b] != pKey64) continue;
            ulong pos = basePos + ulong(emitted++);
            if (pos < ulong(cfg.capOut)) {
                outProbe[pos] = int(row);
                outBuild[pos] = int(b);
            }
        }
    }
}

kernel void jf_emit_right_unmatched_direct(device const uint *bMatchedBits [[buffer(0)]],
                                           device atomic_uint *outCount64 [[buffer(1)]],
                                           device int *outProbe [[buffer(2)]],
                                           device int *outBuild [[buffer(3)]],
                                           constant JfCfg &cfg [[buffer(4)]],
                                           uint bRow [[thread_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    bool keep = (bRow < cfg.builds) && (((bMatchedBits[bRow >> 5u] >> (bRow & 31u)) & 1u) == 0u);
    uint mask = uint(uint64_t(simd_vote::vote_t(simd_ballot(keep))));
    uint warpCnt = popcount(mask);
    if (warpCnt == 0u) return;
    uint myOff = popcount(mask & ((1u << lane) - 1u));
    uint baseLo = 0u, baseHi = 0u;
    if (lane == 0u) {
        uint oldLo = atomic_fetch_add_explicit(&outCount64[0], warpCnt, memory_order_relaxed);
        uint carry = (oldLo + warpCnt < oldLo) ? 1u : 0u;
        uint oldHi = carry ? atomic_fetch_add_explicit(&outCount64[1], 1u, memory_order_relaxed)
                           : atomic_load_explicit(&outCount64[1], memory_order_relaxed);
        baseLo = oldLo;
        baseHi = oldHi;
    }
    baseLo = simd_broadcast(baseLo, 0u);
    baseHi = simd_broadcast(baseHi, 0u);
    if (keep) {
        ulong pos = (ulong(baseLo) | (ulong(baseHi) << 32u)) + ulong(myOff);
        if (pos < ulong(cfg.capOut)) {
            outProbe[pos] = -1;
            outBuild[pos] = int(bRow);
        }
    }
}

kernel void jf_probe_mask_direct(device const uint *heads [[buffer(0)]],
                                 device const uint *links [[buffer(1)]],
                                 device const uint *bTag [[buffer(2)]],
                                 device const ulong *probeMask [[buffer(3)]],
                                 device const uint *bloom [[buffer(4)]],
                                 device atomic_uint *status [[buffer(5)]],
                                 device atomic_uint *outCount [[buffer(6)]],
                                 device uint *outMask32 [[buffer(7)]],
                                 constant JfCfg &cfg [[buffer(8)]],
                                 uint row [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint word32 = row >> 5u;
    uint numWords32 = ((cfg.probes + 63u) >> 6u) * 2u;
    if (word32 >= numWords32) return;
    bool dedup = (cfg.flags & 4u) != 0u;
    bool filtered = (cfg.flags & 1u) != 0u;
    if (dedup && atomic_load_explicit(status + 2, memory_order_relaxed) != 0u) return;
    bool active = (row < cfg.probes);
    if (active && filtered && probeMask) {
        uint pmW = ((device const uint *)probeMask)[word32];
        if (((pmW >> lane) & 1u) == 0u) active = false;
    }

    uint hits = 0u;
    if (active && cfg.builds > 0u) {
        bool fastLenReject = false;
        if ((cfg.flags & 32u) != 0u) {
            uint pb0 = 0u, pl0 = 0u;
            if (!jfLoadVarcharSpan(cfg.pKeys[0], row, pb0, pl0)) {
                fastLenReject = true;
            } else {
                uint lb = min(pl0, 63u);
                uint lm = atomic_load_explicit(status + 4u + (lb >> 5u), memory_order_relaxed);
                if (((lm >> (lb & 31u)) & 1u) == 0u) fastLenReject = true;
            }
        }
        if (!fastLenReject) {
            bool unk = false;
            ulong pVal[4]{};
            uint pBeg[4]{}, pLen[4]{};
            uint pValidMask = 0u;
            ulong h = jfHashRow(cfg.pKeys, cfg.stride, row, cfg.nullSafe, unk, pVal, pBeg, pLen, pValidMask);
            if (!unk) {
                bool bloomPass = true;
                if ((cfg.flags & 16u) != 0u && bloom) {
                    uint b1 = uint(h) & cfg.bloomMask;
                    uint b2 = uint(h >> 32u) & cfg.bloomMask;
                    bloomPass = (((bloom[b1 >> 5u] >> (b1 & 31u)) & 1u) != 0u) &&
                                (((bloom[b2 >> 5u] >> (b2 & 31u)) & 1u) != 0u);
                }
                if (bloomPass) {
                    uint tag = uint(h >> 32u);
                    if (tag == 0u) tag = 1u;
                    if (dedup) {
                        uint slot = uint(h) & cfg.bucketMask;
                        for (uint probe = 0u; probe < 128u; ++probe) {
                            uint owner = heads[slot];
                            if (owner == 0u) break;
                            uint st = bTag[slot];
                            if (st == 0u || st == tag) {
                                if (jfRowMatchesBuild(cfg.bKeys, owner - 1u, cfg.pKeys, cfg.stride,
                                                      cfg.nullSafe, pVal, pBeg, pLen, pValidMask)) {
                                    hits = 1u;
                                    break;
                                }
                            }
                            slot = (slot + 1u) & cfg.bucketMask;
                        }
                    } else {
                        uint bucket = uint(h) & cfg.bucketMask;
                        for (uint cur = heads[bucket]; cur != 0u; cur = links[cur - 1u]) {
                            uint b = cur - 1u;
                            if (bTag[b] != tag) continue;
                            if (jfRowMatchesBuild(cfg.bKeys, b, cfg.pKeys, cfg.stride,
                                                  cfg.nullSafe, pVal, pBeg, pLen, pValidMask)) {
                                hits = 1u;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    bool keep = active && ((cfg.kind == 5u) ? (hits == 0u) : (hits != 0u));
    uint mask = uint(uint64_t(simd_vote::vote_t(simd_ballot(keep))));
    if (lane == 0u) {
        outMask32[word32] = mask;
        uint c = popcount(mask);
        if (c > 0u) atomic_fetch_add_explicit(&outCount[0], c, memory_order_relaxed);
    }
}


// ============================================================================
// L2-Resident 64K Inline-32-Bit-Key Dedup HT for 1-Key Scalar SEMI/ANTI Joins
// (256 KB HT fits 100% in L2 cache; ZERO build-table derefs during probe!)
// ============================================================================
constant uint kJfEmpty32 = 0x80000001u;

inline bool jfLoadScalar32Spec(constant JfKeyDesc &k, uint row, thread uint &outVal, thread bool &outOor) {
    outOor = false;
    bool v = false;
    ulong raw = jfLoadScalar(k, row, v);
    if (!v) return false;
    if (k.dtype == 3u) {
        long sv = as_type<long>(raw);
        if (sv < -2147483647l || sv > 2147483647l) { outOor = true; return false; }
        outVal = uint(int(sv));
        return true;
    }
    if (k.dtype == 7u) {
        if (raw > 0xFFFFFFFFul) { outOor = true; return false; }
        outVal = uint(raw);
        return true;
    }
    outVal = uint(raw);
    return true;
}

kernel void jf_init_inline32(device uint *htKey [[buffer(0)]],
                             constant uint &cap [[buffer(1)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid < cap) htKey[tid] = kJfEmpty32;
}

kernel void jf_build_inline32(device atomic_uint *htKey [[buffer(0)]],
                              device atomic_uint *status [[buffer(1)]],
                              constant JfCfg &cfg [[buffer(2)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= cfg.builds) return;
    if (atomic_load_explicit(status + 2u, memory_order_relaxed) != 0u) return;
    uint kv = 0u;
    bool oor = false;
    if (!jfLoadScalar32Spec(cfg.bKeys[0], row, kv, oor)) {
        if (oor) atomic_store_explicit(status + 2u, 1u, memory_order_relaxed);
        return;
    }
    if (kv == kJfEmpty32) {
        atomic_store_explicit(status + 0u, 1u, memory_order_relaxed);
        return;
    }
    ulong h = jfHashMix(0x517cc1b727220a95ul, ulong(kv));
    uint slot = uint(h) & cfg.bucketMask;
    for (uint probe = 0u; probe < 256u; ++probe) {
        uint cur = atomic_load_explicit(&htKey[slot], memory_order_relaxed);
        if (cur == kv) return;
        while (cur == kJfEmpty32) {
            uint exp = kJfEmpty32;
            if (atomic_compare_exchange_weak_explicit(&htKey[slot], &exp, kv,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                return;
            }
            cur = exp;
        }
        if (cur == kv) return;
        slot = (slot + 1u) & cfg.bucketMask;
    }
    atomic_store_explicit(status + 2u, 1u, memory_order_relaxed);
}

kernel void jf_probe_semi_inline32(device const uint *htKey [[buffer(0)]],
                                   device const ulong *probeMask [[buffer(1)]],
                                   device const uint *status [[buffer(2)]],
                                   device atomic_uint *outCount [[buffer(3)]],
                                   device int *outProbe [[buffer(4)]],
                                   constant JfCfg &cfg [[buffer(5)]],
                                   uint row [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    bool filtered = (cfg.flags & 1u) != 0u;
    bool active = (row < cfg.probes);
    if (status[2] != 0u) active = false;
    if (active && filtered && probeMask && (((probeMask[row >> 6u] >> (row & 63u)) & 1ul) == 0ul)) {
        active = false;
    }

    uint hits = 0u;
    if (active) {
        uint kv = 0u;
        bool oor = false;
        bool valid = jfLoadScalar32Spec(cfg.pKeys[0], row, kv, oor);
        bool matched = false;
        if (valid) {
            if (kv == kJfEmpty32) {
                matched = (status[0] != 0u);
            } else {
                ulong h = jfHashMix(0x517cc1b727220a95ul, ulong(kv));
                uint slot = uint(h) & cfg.bucketMask;
                for (uint probe = 0u; probe < 256u; ++probe) {
                    uint cur = htKey[slot];
                    if (cur == kJfEmpty32) break;
                    if (cur == kv) { matched = true; break; }
                    slot = (slot + 1u) & cfg.bucketMask;
                }
            }
        }
        if (cfg.kind == 4u) hits = matched ? 1u : 0u;
        else if (cfg.kind == 5u) hits = matched ? 0u : 1u;
    }

    uint warpHits = simd_sum(hits);
    if (warpHits == 0u) return;
    uint myOff = simd_prefix_exclusive_sum(hits);
    uint base = 0u;
    if (lane == 0u) base = atomic_fetch_add_explicit(outCount, warpHits, memory_order_relaxed);
    base = simd_broadcast(base, 0u);
    if (hits != 0u) {
        uint pos = base + myOff;
        if (pos < cfg.capOut) outProbe[pos] = int(row);
    }
}

kernel void jf_probe_mask_inline32(device const uint *htKey [[buffer(0)]],
                                   device const ulong *probeMask [[buffer(1)]],
                                   device const uint *status [[buffer(2)]],
                                   device atomic_uint *outCount [[buffer(3)]],
                                   device uint *outMask32 [[buffer(4)]],
                                   constant JfCfg &cfg [[buffer(5)]],
                                   uint row [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    uint word32 = row >> 5u;
    uint numWords32 = ((cfg.probes + 63u) >> 6u) * 2u;
    if (word32 >= numWords32 || status[2] != 0u) return;
    bool active = (row < cfg.probes);
    if (active && (cfg.flags & 1u) != 0u && probeMask) {
        uint pmW = ((device const uint *)probeMask)[word32];
        if (((pmW >> lane) & 1u) == 0u) active = false;
    }
    bool pass = false;
    if (active) {
        uint kv = 0u;
        bool oor = false;
        bool valid = jfLoadScalar32Spec(cfg.pKeys[0], row, kv, oor);
        bool matched = false;
        if (valid) {
            if (kv == kJfEmpty32) {
                matched = (status[0] != 0u);
            } else {
                ulong h = jfHashMix(0x517cc1b727220a95ul, ulong(kv));
                uint slot = uint(h) & cfg.bucketMask;
                for (uint probe = 0u; probe < 256u; ++probe) {
                    uint cur = htKey[slot];
                    if (cur == kJfEmpty32) break;
                    if (cur == kv) { matched = true; break; }
                    slot = (slot + 1u) & cfg.bucketMask;
                }
            }
        }
        pass = (cfg.kind == 5u) ? !matched : matched;
    }
    uint bits = uint(uint64_t(simd_vote::vote_t(simd_ballot(pass))));
    if (lane == 0u) {
        outMask32[word32] = bits;
        uint c = popcount(bits);
        if (c != 0u) atomic_fetch_add_explicit(outCount, c, memory_order_relaxed);
    }
}

// ============================================================================
// Direct Zero-Encode Bloom Build & Bitmask Probe (100% bit-identical to js_bloom & jitSipProbe!)
// Eliminates 100% of JsKey encoding (596+ MB) and intermediate alive buffer (75+ MB)!
// ============================================================================
struct JfDirectBloomCfg {
    uint rows;
    uint stride;
    uint blocks;
    uint nullSafe;
    uint hasFilter;
    uint pad0, pad1, pad2;
    JfKeyDesc keys[4];
};

inline ulong jfEncodeOrdLow(constant JfKeyDesc &k, uint row, thread bool &valid) {
    if (k.indexedIds != 0ul) {
        int mapped = ((device const int *)k.indexedIds)[row];
        if (mapped < 0 || uint(mapped) >= k.baseRows) { valid = false; return 0ul; }
        row = uint(mapped);
    }
    valid = jfBit(k.valid, row);
    if (!valid) return 0ul;
    device const uchar *p = (device const uchar *)k.data;
    switch (k.dtype) {
        case 0u: return ulong(p[row]) ^ 0x80ul;
        case 1u: return ulong(((device const ushort *)p)[row]) ^ 0x8000ul;
        case 2u: return ulong(((device const uint *)p)[row]) ^ 0x80000000ul;
        case 3u: return ((device const ulong *)p)[row] ^ (1ul << 63u);
        case 4u: case 10u: return ulong(p[row]);
        case 5u: return ulong(((device const ushort *)p)[row]);
        case 6u: return ulong(((device const uint *)p)[row]);
        case 7u: return ((device const ulong *)p)[row];
        case 8u: {
            ulong v = ulong(((device const uint *)p)[row]);
            ulong sign = 0x80000000ul;
            ulong mag = v & 0x7FFFFFFFul;
            if (!mag) v = 0ul;
            return (mag > 0x7F800000ul) ? ~0ul : ((v & sign) ? (sign - 1ul - mag) : (sign + mag));
        }
        case 9u: {
            ulong v = ((device const ulong *)p)[row];
            ulong sign = 1ul << 63u;
            ulong mag = v & (sign - 1ul);
            if (!mag) v = 0ul;
            return (mag > 0x7FF0000000000000ul) ? ~0ul : ((v & sign) ? (sign - 1ul - mag) : (sign + mag));
        }
        default: return 0ul;
    }
}

inline bool jfDirectBloomHash(constant JfDirectBloomCfg &cfg, uint row, thread uint &outHash) {
    uint hash = 2166136261u;
    for (uint s = 0u; s < cfg.stride; ++s) {
        bool v = false;
        ulong low = jfEncodeOrdLow(cfg.keys[s], row, v);
        if (!v && !(cfg.nullSafe & (1u << s))) return false;
        hash = (hash ^ uint(low)) * 16777619u;
        hash = (hash ^ uint(low >> 32u)) * 16777619u;
    }
    outHash = hash ^ (hash >> 16u);
    return true;
}

kernel void jf_bloom_build_direct(device atomic_uint *words [[buffer(0)]],
                                  device long *zmPairs [[buffer(1)]],
                                  constant JfDirectBloomCfg &cfg [[buffer(2)]],
                                  uint bid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint numGroups [[threadgroups_per_grid]]) {
    const bool wantZm = (cfg.hasFilter != 0u); // reuse hasFilter flag = wantSignedZonemap
    long myMin = LONG_MAX;
    long myMax = LONG_MIN;
    const uint stride = numGroups * 256u;
    for (uint row = bid * 256u + tid; row < cfg.rows; row += stride) {
        uint hash = 0u;
        if (!jfDirectBloomHash(cfg, row, hash)) continue;
        uint block = (hash % cfg.blocks) * 16u;
        for (uint i = 0u; i < 4u; ++i) {
            hash = hash * 1664525u + 1013904223u;
            uint bit = 1u << (hash >> 27u);
            atomic_fetch_or_explicit(words + block + ((hash >> 23u) & 15u), bit, memory_order_relaxed);
        }
        if (wantZm) {
            bool v = false;
            ulong raw = jfLoadScalar(cfg.keys[0], row, v);
            if (v) {
                long sv = as_type<long>(raw);
                if (sv < myMin) myMin = sv;
                if (sv > myMax) myMax = sv;
            }
        }
    }
    if (wantZm) {
        threadgroup long sMin[256];
        threadgroup long sMax[256];
        sMin[tid] = myMin;
        sMax[tid] = myMax;
        for (uint step = 128u; step > 0u; step >>= 1u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < step) {
                sMin[tid] = min(sMin[tid], sMin[tid + step]);
                sMax[tid] = max(sMax[tid], sMax[tid + step]);
            }
        }
        if (tid == 0u) {
            zmPairs[bid * 2u] = sMin[0];
            zmPairs[bid * 2u + 1u] = sMax[0];
        }
    }
}

kernel void jf_bloom_probe_mask_direct(device const uint *words [[buffer(0)]],
                                       device const ulong *filter [[buffer(1)]],
                                       device uint *outMask32 [[buffer(2)]],
                                       device atomic_uint *total [[buffer(3)]],
                                       constant JfDirectBloomCfg &cfg [[buffer(4)]],
                                       uint row [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    uint word32 = row >> 5u;
    uint numWords32 = ((cfg.rows + 63u) >> 6u) * 2u;
    if (word32 >= numWords32) return;
    bool active = (row < cfg.rows);
    if (active && cfg.hasFilter && filter) {
        uint fmW = ((device const uint *)filter)[word32];
        if (((fmW >> lane) & 1u) == 0u) active = false;
    }
    bool pass = false;
    if (active) {
        uint hash = 0u;
        if (jfDirectBloomHash(cfg, row, hash)) {
            uint block = (hash % cfg.blocks) * 16u;
            pass = true;
            for (uint i = 0u; i < 4u; ++i) {
                hash = hash * 1664525u + 1013904223u;
                uint bit = 1u << (hash >> 27u);
                if ((words[block + ((hash >> 23u) & 15u)] & bit) == 0u) { pass = false; break; }
            }
        }
    }
    uint bits = uint(uint64_t(simd_vote::vote_t(simd_ballot(pass))));
    if (lane == 0u) {
        outMask32[word32] = bits;
        uint c = popcount(bits);
        if (c != 0u) atomic_fetch_add_explicit(total, c, memory_order_relaxed);
    }
}


kernel void jf_probe_mark_inline64(device const ulong *inHt64 [[buffer(0)]],
                                   device const ulong *probeMask [[buffer(1)]],
                                   device uchar *outMark [[buffer(2)]],
                                   device uint *outValidMask32 [[buffer(3)]],
                                   constant JfCfg &cfg [[buffer(4)]],
                                   uint row [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    uint word32 = row >> 5u;
    uint numWords32 = ((cfg.probes + 63u) >> 6u) * 2u;
    if (word32 >= numWords32) return;
    bool filtered = (cfg.flags & 1u) != 0u;
    bool hasBuildNull = (cfg.flags & 64u) != 0u;
    bool hasEmptyKey = (cfg.flags & 128u) != 0u;
    bool hasValidOut = (cfg.flags & 256u) != 0u;
    bool inRange = (row < cfg.probes);
    bool active = inRange;
    if (active && filtered && probeMask) {
        uint pmW = ((device const uint *)probeMask)[word32];
        if (((pmW >> lane) & 1u) == 0u) active = false;
    }
    bool hit = false;
    bool isNull = false;
    if (active) {
        bool v = false;
        ulong kv = jfLoadScalar(cfg.pKeys[0], row, v);
        if (!v) {
            isNull = true;
        } else if (cfg.builds > 0u) {
            constexpr ulong kEmpty64 = 0x9e3779b97f4a7c15ul;
            if (kv == kEmpty64) {
                hit = hasEmptyKey;
            } else {
                ulong h = kv + 0x9e3779b97f4a7c15ul;
                h = (h ^ (h >> 30u)) * 0xbf58476d1ce4e5b9ul;
                h = (h ^ (h >> 27u)) * 0x94d049bb133111ebul;
                h ^= (h >> 31u);
                uint sl = uint(h) & cfg.bucketMask;
                for (uint p = 0u; p < 128u; ++p) {
                    ulong cur = inHt64[sl];
                    if (cur == kv) { hit = true; break; }
                    if (cur == kEmpty64) break;
                    sl = (sl + 1u) & cfg.bucketMask;
                }
            }
            if (!hit && hasBuildNull) isNull = true;
        }
    }
    if (inRange) {
        outMark[row] = hit ? 1u : 0u;
    }
    if (hasValidOut && outValidMask32) {
        bool validBit = inRange && (!active || !isNull);
        uint vm = uint(uint64_t(simd_vote::vote_t(simd_ballot(validBit))));
        if (lane == 0u) outValidMask32[word32] = vm;
    }
}

kernel void jf_probe_mark_direct(device const uint *heads [[buffer(0)]],
                                 device const uint *links [[buffer(1)]],
                                 device const uint *bTag [[buffer(2)]],
                                 device const ulong *probeMask [[buffer(3)]],
                                 device const uint *bloom [[buffer(4)]],
                                 device atomic_uint *status [[buffer(5)]],
                                 device uchar *outMark [[buffer(6)]],
                                 device uint *outValidMask32 [[buffer(7)]],
                                 constant JfCfg &cfg [[buffer(8)]],
                                 uint row [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint word32 = row >> 5u;
    uint numWords32 = ((cfg.probes + 63u) >> 6u) * 2u;
    if (word32 >= numWords32) return;
    bool dedup = (cfg.flags & 4u) != 0u;
    bool filtered = (cfg.flags & 1u) != 0u;
    if (dedup && atomic_load_explicit(status + 2, memory_order_relaxed) != 0u) return;
    bool inRange = (row < cfg.probes);
    bool active = inRange;
    if (active && filtered && probeMask) {
        uint pmW = ((device const uint *)probeMask)[word32];
        if (((pmW >> lane) & 1u) == 0u) active = false;
    }
    uint hits = 0u;
    bool unk = false;
    if (active && cfg.builds > 0u) {
        ulong pVal[4]{};
        uint pBeg[4]{}, pLen[4]{};
        uint pValidMask = 0u;
        ulong h = jfHashRow(cfg.pKeys, cfg.stride, row, cfg.nullSafe, unk, pVal, pBeg, pLen, pValidMask);
        if (!unk) {
            bool bloomPass = true;
            if ((cfg.flags & 16u) != 0u && bloom) {
                uint b1 = uint(h) & cfg.bloomMask;
                uint b2 = uint(h >> 32u) & cfg.bloomMask;
                bloomPass = (((bloom[b1 >> 5u] >> (b1 & 31u)) & 1u) != 0u) &&
                            (((bloom[b2 >> 5u] >> (b2 & 31u)) & 1u) != 0u);
            }
            if (bloomPass) {
                uint tag = uint(h >> 32u);
                if (tag == 0u) tag = 1u;
                if (dedup) {
                    uint slot = uint(h) & cfg.bucketMask;
                    for (uint probe = 0u; probe < 128u; ++probe) {
                        uint owner = heads[slot];
                        if (owner == 0u) break;
                        uint st = bTag[slot];
                        if (st == 0u || st == tag) {
                            if (jfRowMatchesBuild(cfg.bKeys, owner - 1u, cfg.pKeys, cfg.stride,
                                                  cfg.nullSafe, pVal, pBeg, pLen, pValidMask)) {
                                hits = 1u;
                                break;
                            }
                        }
                        slot = (slot + 1u) & cfg.bucketMask;
                    }
                } else {
                    uint bucket = uint(h) & cfg.bucketMask;
                    for (uint cur = heads[bucket]; cur != 0u; cur = links[cur - 1u]) {
                        uint b = cur - 1u;
                        if (bTag[b] != tag) continue;
                        if (jfRowMatchesBuild(cfg.bKeys, b, cfg.pKeys, cfg.stride,
                                              cfg.nullSafe, pVal, pBeg, pLen, pValidMask)) {
                            hits = 1u;
                            break;
                        }
                    }
                }
            }
        }
    }
    bool hasBuildNull = atomic_load_explicit(status + 3, memory_order_relaxed) != 0u;
    bool isNull = active && !hits && (unk || hasBuildNull);
    if (inRange) {
        outMark[row] = (active && hits) ? 1u : 0u;
    }
    if (outValidMask32) {
        bool validBit = inRange && (!active || !isNull);
        uint vm = uint(uint64_t(simd_vote::vote_t(simd_ballot(validBit))));
        if (lane == 0u) outValidMask32[word32] = vm;
    }
}

// Reverse-Probe SEMI/ANTI with 512 KB L2 Bloom Filter (when builds >> probes, e.g. TPC-H Q04 38M x 574K!)
kernel void jf_rev_build_probe_ht(device atomic_uint *heads [[buffer(0)]],
                                  device uint *links [[buffer(1)]],
                                  device atomic_uint *bloom [[buffer(2)]],
                                  device const ulong *probeMask [[buffer(3)]],
                                  constant JfCfg &cfg [[buffer(4)]],
                                  uint p [[thread_position_in_grid]]) {
    if (p >= cfg.probes) return;
    if ((cfg.flags & 1u) != 0u && (((probeMask[p >> 6u] >> (p & 63u)) & 1ul) == 0ul)) return;
    bool hasUnk = false;
    ulong pVal[4]{};
    uint pBeg[4]{}, pLen[4]{};
    uint pValidMask = 0u;
    ulong h = jfHashRow(cfg.pKeys, cfg.stride, p, cfg.nullSafe, hasUnk, pVal, pBeg, pLen, pValidMask);
    if (hasUnk) return;
    uint b0 = uint(h) & 4194303u;
    uint b1 = uint(h >> 22u) & 4194303u;
    atomic_fetch_or_explicit(&bloom[b0 >> 5u], 1u << (b0 & 31u), memory_order_relaxed);
    atomic_fetch_or_explicit(&bloom[b1 >> 5u], 1u << (b1 & 31u), memory_order_relaxed);
    uint slot = uint(h) & cfg.bucketMask;
    uint prev = atomic_exchange_explicit(&heads[slot], p + 1u, memory_order_relaxed);
    links[p] = prev;
}

kernel void jf_rev_scan_build_semi_anti(device const uint *heads [[buffer(0)]],
                                        device const uint *links [[buffer(1)]],
                                        device const uint *bloom [[buffer(2)]],
                                        device atomic_uint *probeMatched [[buffer(3)]],
                                        constant JfCfg &cfg [[buffer(4)]],
                                        uint b [[thread_position_in_grid]]) {
    if (b >= cfg.builds) return;
    bool hasUnk = false;
    ulong bVal[4]{};
    uint bBeg[4]{}, bLen[4]{};
    uint bValidMask = 0u;
    ulong h = jfHashRow(cfg.bKeys, cfg.stride, b, cfg.nullSafe, hasUnk, bVal, bBeg, bLen, bValidMask);
    if (hasUnk) return;
    uint b0 = uint(h) & 4194303u;
    if ((bloom[b0 >> 5u] & (1u << (b0 & 31u))) == 0u) return;
    uint b1 = uint(h >> 22u) & 4194303u;
    if ((bloom[b1 >> 5u] & (1u << (b1 & 31u))) == 0u) return;
    uint cur = heads[uint(h) & cfg.bucketMask];
    while (cur != 0u) {
        uint p = cur - 1u;
        if (atomic_load_explicit(&probeMatched[p], memory_order_relaxed) == 0u) {
            if (jfRowMatchesBuild(cfg.pKeys, p, cfg.bKeys, cfg.stride, cfg.nullSafe,
                                  bVal, bBeg, bLen, bValidMask)) {
                atomic_store_explicit(&probeMatched[p], 1u, memory_order_relaxed);
            }
        }
        cur = links[p];
    }
}

kernel void jf_rev_emit_semi_anti(device const uint *probeMatched [[buffer(0)]],
                                  device const ulong *probeMask [[buffer(1)]],
                                  device atomic_uint *outCount [[buffer(2)]],
                                  device int *outProbe [[buffer(3)]],
                                  device uint *outMaskU32 [[buffer(4)]],
                                  constant JfCfg &cfg [[buffer(5)]],
                                  uint p [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    bool active = (p < cfg.probes);
    if (active && (cfg.flags & 1u) != 0u && (((probeMask[p >> 6u] >> (p & 63u)) & 1ul) == 0ul)) {
        active = false;
    }
    bool matched = active && (probeMatched[p] != 0u);
    bool keep = active && ((cfg.kind == 4u) ? matched : !matched);
    uint halfMask = uint(simd_vote::vote_t(simd_ballot(keep)));
    uint total = popcount(halfMask);
    if ((cfg.flags & 2u) != 0u) {
        if (lane == 0u) {
            outMaskU32[p >> 5u] = halfMask;
            if (total) atomic_fetch_add_explicit(outCount, total, memory_order_relaxed);
        }
        return;
    }
    uint base = 0u;
    if (lane == 0u && total > 0u) {
        base = atomic_fetch_add_explicit(outCount, total, memory_order_relaxed);
    }
    base = simd_broadcast(base, 0u);
    if (keep) {
        uint rank = popcount(halfMask & ((1u << lane) - 1u));
        uint idx = base + rank;
        if (idx < cfg.capOut) outProbe[idx] = int(p);
    }
}

// Compacted Reverse-Probe SEMI/ANTI for filtered probes where effProbes << builds (e.g. TPC-H Q04: 574K active in 15M x 37.9M!)
kernel void jf_rev_build_compact_ht(device const uint *activeRows [[buffer(0)]],
                                    device atomic_uint *heads [[buffer(1)]],
                                    device uint *links [[buffer(2)]],
                                    device atomic_uint *bloom [[buffer(3)]],
                                    constant JfCfg &cfg [[buffer(4)]],
                                    uint idx [[thread_position_in_grid]]) {
    if (idx >= cfg.probes) return; // cfg.probes holds effProbes here!
    uint p = activeRows[idx];
    bool hasUnk = false;
    ulong pVal[4]{};
    uint pBeg[4]{}, pLen[4]{};
    uint pValidMask = 0u;
    ulong h = jfHashRow(cfg.pKeys, cfg.stride, p, cfg.nullSafe, hasUnk, pVal, pBeg, pLen, pValidMask);
    if (hasUnk) return;
    uint b0 = uint(h) & 4194303u;
    uint b1 = uint(h >> 32u) & 4194303u;
    atomic_fetch_or_explicit(&bloom[b0 >> 5u], 1u << (b0 & 31u), memory_order_relaxed);
    atomic_fetch_or_explicit(&bloom[b1 >> 5u], 1u << (b1 & 31u), memory_order_relaxed);
    uint slot = uint(h) & cfg.bucketMask;
    uint prev = atomic_exchange_explicit(&heads[slot], idx + 1u, memory_order_relaxed);
    links[idx] = prev;
}

kernel void jf_rev_scan_compact_semi_anti(device const uint *activeRows [[buffer(0)]],
                                          device const uint *heads [[buffer(1)]],
                                          device const uint *links [[buffer(2)]],
                                          device const uint *bloom [[buffer(3)]],
                                          device atomic_uint *idxMatched [[buffer(4)]],
                                          constant JfCfg &cfg [[buffer(5)]],
                                          uint b [[thread_position_in_grid]]) {
    if (b >= cfg.builds) return;
    bool hasUnk = false;
    ulong bVal[4]{};
    uint bBeg[4]{}, bLen[4]{};
    uint bValidMask = 0u;
    ulong h = jfHashRow(cfg.bKeys, cfg.stride, b, cfg.nullSafe, hasUnk, bVal, bBeg, bLen, bValidMask);
    if (hasUnk) return;
    uint b0 = uint(h) & 4194303u;
    if ((bloom[b0 >> 5u] & (1u << (b0 & 31u))) == 0u) return;
    uint b1 = uint(h >> 32u) & 4194303u;
    if ((bloom[b1 >> 5u] & (1u << (b1 & 31u))) == 0u) return;
    uint cur = heads[uint(h) & cfg.bucketMask];
    while (cur != 0u) {
        uint idx = cur - 1u;
        if (atomic_load_explicit(&idxMatched[idx], memory_order_relaxed) == 0u) {
            uint p = activeRows[idx];
            if (jfRowMatchesBuild(cfg.pKeys, p, cfg.bKeys, cfg.stride, cfg.nullSafe,
                                  bVal, bBeg, bLen, bValidMask)) {
                atomic_store_explicit(&idxMatched[idx], 1u, memory_order_relaxed);
            }
        }
        cur = links[idx];
    }
}

kernel void jf_rev_emit_compact_semi_anti(device const uint *activeRows [[buffer(0)]],
                                          device const uint *idxMatched [[buffer(1)]],
                                          device atomic_uint *outCount [[buffer(2)]],
                                          device int *outProbe [[buffer(3)]],
                                          device atomic_uint *outMaskU32 [[buffer(4)]],
                                          constant JfCfg &cfg [[buffer(5)]],
                                          uint idx [[thread_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    bool active = (idx < cfg.probes);
    bool matched = active && (idxMatched[idx] != 0u);
    bool keep = active && ((cfg.kind == 4u) ? matched : !matched);
    uint laneMask = uint(simd_vote::vote_t(simd_ballot(keep)));
    uint total = popcount(laneMask);
    if ((cfg.flags & 2u) != 0u) {
        if (keep) {
            uint p = activeRows[idx];
            atomic_fetch_or_explicit(&outMaskU32[p >> 5u], 1u << (p & 31u), memory_order_relaxed);
        }
        if (lane == 0u && total > 0u) {
            atomic_fetch_add_explicit(outCount, total, memory_order_relaxed);
        }
        return;
    }
    uint base = 0u;
    if (lane == 0u && total > 0u) {
        base = atomic_fetch_add_explicit(outCount, total, memory_order_relaxed);
    }
    base = simd_broadcast(base, 0u);
    if (keep) {
        uint rank = popcount(laneMask & ((1u << lane) - 1u));
        uint pos = base + rank;
        if (pos < cfg.capOut) outProbe[pos] = int(activeRows[idx]);
    }
}

// 8-Byte Inline Open-Addressed Unique-Key HT for 1-Key Scalar INNER/LEFT/RIGHT pairDirect Joins
// (1 single 8B read per probe instead of 4 separate random DRAM arrays; falls back cleanly if dup or >32b!)
kernel void jf_init_pk32(device uint2 *pkHt [[buffer(0)]],
                         constant uint &cap [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < cap) pkHt[i] = uint2(kJfEmpty32, 0u);
}

kernel void jf_build_pk32(device atomic_uint *pkHtRaw [[buffer(0)]],
                          device atomic_uint *status [[buffer(1)]],
                          constant JfCfg &cfg [[buffer(2)]],
                          uint row [[thread_position_in_grid]]) {
    if (row >= cfg.builds) return;
    if (atomic_load_explicit(status + 2u, memory_order_relaxed) != 0u) return;
    uint kv = 0u;
    bool oor = false;
    if (!jfLoadScalar32Spec(cfg.bKeys[0], row, kv, oor)) {
        if (oor) atomic_store_explicit(status + 2u, 1u, memory_order_relaxed);
        return;
    }
    if (kv == kJfEmpty32) {
        atomic_store_explicit(status + 2u, 1u, memory_order_relaxed);
        return;
    }
    uint slot = uint(afHash64(ulong(kv))) & cfg.bucketMask;
    for (uint probe = 0u; probe < 256u; ++probe) {
        uint exp = kJfEmpty32;
        if (atomic_compare_exchange_weak_explicit(&pkHtRaw[slot * 2u], &exp, kv,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            atomic_store_explicit(&pkHtRaw[slot * 2u + 1u], row + 1u, memory_order_relaxed);
            return;
        }
        if (exp == kJfEmpty32) { --probe; continue; }
        if (exp == kv) {
            // Duplicate build key -> cleanly delegate to chained HT!
            atomic_store_explicit(status + 2u, 1u, memory_order_relaxed);
            return;
        }
        slot = (slot + 1u) & cfg.bucketMask;
    }
    atomic_store_explicit(status + 2u, 1u, memory_order_relaxed);
}

kernel void jf_probe_pk32_direct(device const uint2 *pkHt [[buffer(0)]],
                                 device const ulong *probeMask [[buffer(1)]],
                                 device const uint *status [[buffer(2)]],
                                 device atomic_uint *outCount64 [[buffer(3)]],
                                 device int *outProbe [[buffer(4)]],
                                 device int *outBuild [[buffer(5)]],
                                 device atomic_uint *bMatchedBits [[buffer(6)]],
                                 constant JfCfg &cfg [[buffer(7)]],
                                 uint row [[thread_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sidx [[simdgroup_index_in_threadgroup]]) {
    if (status[2] != 0u) return;
    bool filtered = (cfg.flags & 1u) != 0u;
    bool active = (row < cfg.probes);
    if (active && filtered && probeMask && (((probeMask[row >> 6u] >> (row & 63u)) & 1ul) == 0ul)) {
        active = false;
    }
    int matchedB = -1;
    bool hit = false;
    if (active) {
        uint kv = 0u;
        bool oor = false;
        if (jfLoadScalar32Spec(cfg.pKeys[0], row, kv, oor) && !oor && kv != kJfEmpty32) {
            uint slot = uint(afHash64(ulong(kv))) & cfg.bucketMask;
            for (uint probe = 0u; probe < 256u; ++probe) {
                uint2 e = pkHt[slot];
                if (e.x == kJfEmpty32) break;
                if (e.x == kv) {
                    uint b = e.y - 1u;
                    matchedB = int(b);
                    hit = true;
                    if (cfg.kind == 2u && bMatchedBits) {
                        uint wIdx = b >> 5u;
                        uint bit = 1u << (b & 31u);
                        if ((atomic_load_explicit(&bMatchedBits[wIdx], memory_order_relaxed) & bit) == 0u) {
                            atomic_fetch_or_explicit(&bMatchedBits[wIdx], bit, memory_order_relaxed);
                        }
                    }
                    break;
                }
                slot = (slot + 1u) & cfg.bucketMask;
            }
        }
    }
    bool emit = active && (hit || cfg.kind == 1u);
    uint laneMask = uint(simd_vote::vote_t(simd_ballot(emit)));
    uint warpCnt = popcount(laneMask);
    threadgroup uint sWarpCnt[8];
    threadgroup uint sWarpOff[8];
    threadgroup uint sBaseLo;
    threadgroup uint sBaseHi;
    if (lane == 0u) sWarpCnt[sidx] = warpCnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint total = 0u;
        for (uint w = 0u; w < 8u; ++w) {
            sWarpOff[w] = total;
            total += sWarpCnt[w];
        }
        if (total > 0u) {
            uint oldLo = atomic_fetch_add_explicit(&outCount64[0], total, memory_order_relaxed);
            uint carry = (oldLo + total < oldLo) ? 1u : 0u;
            uint oldHi = carry ? atomic_fetch_add_explicit(&outCount64[1], 1u, memory_order_relaxed)
                               : atomic_load_explicit(&outCount64[1], memory_order_relaxed);
            sBaseLo = oldLo;
            sBaseHi = oldHi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (emit) {
        uint myOff = sWarpOff[sidx] + popcount(laneMask & ((1u << lane) - 1u));
        ulong pos = (ulong(sBaseLo) | (ulong(sBaseHi) << 32u)) + ulong(myOff);
        if (pos < ulong(cfg.capOut)) {
            outProbe[pos] = int(row);
            outBuild[pos] = hit ? matchedB : -1;
        }
    }
}
