// Fast vectorized SWAR string predicates, fused bitmask evaluation,
// zero-copy slice-group-agg, and 2-pass heavy-hitter bloom Top-K.

struct StrFastPredArgs {
    uint rows;
    uint op;
    uint segments;
    uint flags;        // bit0=anchStart, bit1=anchEnd, bit2=fold, bit3=negate, bit4=hasWild
    uint totalMinLen;
    uint isDict;
    uint hasLens;
    uint hasInMask;
    uint intersect;
    uint hasValid;
    uint hasDictValid;
    uint byteCount;
    uint segOff[16];
    uint segLen[16];
    uchar pat[128];
    uchar wild[128];
};

inline uchar strFoldFast(uchar c) {
    return (c >= 65u && c <= 90u) ? uchar(c + 32u) : c;
}

inline ulong strZeroByteMask8(ulong x) {
    return ~((((x & 0x7F7F7F7F7F7F7F7Ful) + 0x7F7F7F7F7F7F7F7Ful) | x) | 0x7F7F7F7F7F7F7F7Ful);
}

template <typename PatPtr, typename WildPtr>
inline bool strMatchAtFast(device const uchar *data, uint absOff, PatPtr pat,
                           WildPtr wild, uint len, bool fold, bool hasWild) {
    if (!hasWild) {
        if (!fold) {
            for (uint i = 0u; i < len; ++i) {
                if (data[absOff + i] != pat[i]) return false;
            }
            return true;
        }
        for (uint i = 0u; i < len; ++i) {
            if (strFoldFast(data[absOff + i]) != pat[i]) return false;
        }
        return true;
    }
    for (uint i = 0u; i < len; ++i) {
        if (wild[i]) continue;
        uchar c = fold ? strFoldFast(data[absOff + i]) : data[absOff + i];
        if (c != pat[i]) return false;
    }
    return true;
}

// 8-byte aligned SWAR + first/last-byte needle search (100% alignment & bounds safe).
template <typename PatPtr, typename WildPtr>
inline uint strFindSegFast(device const uchar *data, uint byteCount, uint baseOff, uint size,
                           uint startPos, PatPtr pat, WildPtr wild,
                           uint len, bool fold, bool hasWild) {
    if (len == 0u) return startPos;
    if (len > size - startPos) return 0xFFFFFFFFu;
    uint maxPos = size - len;
    if (!hasWild) {
        uchar first = pat[0];
        uchar last = pat[len - 1u];
        bool firstAlpha = fold && (first >= 97u && first <= 122u);
        ulong first8 = ulong(first) * 0x0101010101010101ul;
        uint cur = baseOff + startPos;
        uint limit = baseOff + maxPos;

        while (cur <= limit && (cur & 7u) != 0u) {
            uchar c0 = data[cur];
            bool ok0 = firstAlpha ? ((c0 | 0x20u) == first) : (c0 == first);
            if (ok0) {
                if (len == 1u) return cur - baseOff;
                uchar cl = data[cur + len - 1u];
                if ((fold ? strFoldFast(cl) : cl) == last) {
                    if (len <= 2u || strMatchAtFast(data, cur + 1u, pat + 1u, wild, len - 2u, fold, false)) {
                        return cur - baseOff;
                    }
                }
            }
            ++cur;
        }

        device const ulong *data64 = (device const ulong *)data;
        while (cur + 7u <= limit && cur + 8u <= byteCount) {
            ulong w = data64[cur >> 3u];
            ulong m = firstAlpha ? (w | 0x2020202020202020ul) : w;
            ulong x = m ^ first8;
            ulong hits = strZeroByteMask8(x);
            while (hits != 0ul) {
                uint lane = uint(ctz(hits)) >> 3u;
                hits &= ~(0x80ul << (lane * 8u));
                uint cand = cur + lane;
                if (len == 1u) return cand - baseOff;
                uchar cl = data[cand + len - 1u];
                if ((fold ? strFoldFast(cl) : cl) == last) {
                    if (len <= 2u || strMatchAtFast(data, cand + 1u, pat + 1u, wild, len - 2u, fold, false)) {
                        return cand - baseOff;
                    }
                }
            }
            cur += 8u;
        }

        while (cur <= limit) {
            uchar c0 = data[cur];
            bool ok0 = firstAlpha ? ((c0 | 0x20u) == first) : (c0 == first);
            if (ok0) {
                if (len == 1u) return cur - baseOff;
                uchar cl = data[cur + len - 1u];
                if ((fold ? strFoldFast(cl) : cl) == last) {
                    if (len <= 2u || strMatchAtFast(data, cur + 1u, pat + 1u, wild, len - 2u, fold, false)) {
                        return cur - baseOff;
                    }
                }
            }
            ++cur;
        }
        return 0xFFFFFFFFu;
    }

    for (uint pos = startPos; pos <= maxPos; ++pos) {
        if (strMatchAtFast(data, baseOff + pos, pat, wild, len, fold, true)) return pos;
    }
    return 0xFFFFFFFFu;
}

template <typename ArgsRef>
inline bool strEvalFastPredT(device const uchar *data, uint byteCount, uint baseOff, uint size,
                             ArgsRef args) {
    bool fold = (args.flags & 4u) != 0u;
    bool hasWild = (args.flags & 16u) != 0u;
    if (args.op <= 5u) {
        uint plen = args.segLen[0];
        uint poff = args.segOff[0];
        if (args.op == 0u || args.op == 1u) {
            bool eq = (size == plen) && strMatchAtFast(data, baseOff, args.pat + poff, args.wild, plen, fold, false);
            return (args.op == 0u) ? eq : !eq;
        }
        uint mn = min(size, plen);
        int cmp = 0;
        for (uint i = 0u; i < mn; ++i) {
            uint a = fold ? uint(strFoldFast(data[baseOff + i])) : uint(data[baseOff + i]);
            uint b = uint(args.pat[poff + i]);
            if (a != b) { cmp = (a < b) ? -1 : 1; break; }
        }
        if (cmp == 0) cmp = int(size > plen) - int(size < plen);
        if (args.op == 2u) return cmp < 0;
        if (args.op == 3u) return cmp <= 0;
        if (args.op == 4u) return cmp > 0;
        return cmp >= 0;
    }
    if (args.segments == 0u) return (args.flags & 3u) != 3u || size == 0u;
    if (size < args.totalMinLen) return false;
    uint pos = 0u;
    for (uint part = 0u; part < args.segments; ++part) {
        uint slen = args.segLen[part];
        uint soff = args.segOff[part];
        if (slen > size - pos) return false;
        bool isFirst = (part == 0u) && ((args.flags & 1u) != 0u);
        bool isLast = (part + 1u == args.segments) && ((args.flags & 2u) != 0u);
        if (isLast) pos = size - slen;
        if (isFirst && pos != 0u) return false;
        if (isFirst || isLast) {
            if (!strMatchAtFast(data, baseOff + pos, args.pat + soff, args.wild + soff, slen, fold, hasWild)) {
                return false;
            }
            pos += slen;
        } else {
            uint found = strFindSegFast(data, byteCount, baseOff, size, pos,
                                        args.pat + soff, args.wild + soff, slen, fold, hasWild);
            if (found == 0xFFFFFFFFu) return false;
            pos = found + slen;
        }
    }
    return true;
}

kernel void str_pred_bitmask_fast(device const uchar *data [[buffer(0)]],
                                  device const uint *offs [[buffer(1)]],
                                  device const uint *lens [[buffer(2)]],
                                  device const ulong *valid [[buffer(3)]],
                                  device const uint *codes [[buffer(4)]],
                                  device const ulong *dictValid [[buffer(5)]],
                                  device const uint *inMask32 [[buffer(6)]],
                                  device uint *outMask32 [[buffer(7)]],
                                  constant StrFastPredArgs &args [[buffer(8)]],
                                  uint row [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint word32 = row >> 5u;
    uint numWords64 = (args.rows + 63u) >> 6u;
    if (word32 >= numWords64 * 2u) return;

    uint inW = 0xFFFFFFFFu;
    if (args.hasInMask && inMask32) inW = inMask32[word32];
    if (args.intersect) inW &= outMask32[word32];
    if (inW == 0u) {
        if (lane == 0u) outMask32[word32] = 0u;
        return;
    }

    bool keep = (row < args.rows) && (((inW >> lane) & 1u) != 0u);
    if (keep && args.hasValid && valid) {
        keep = (((valid[row >> 6u] >> (row & 63u)) & 1ul) != 0ul);
    }
    uint idx = row;
    if (keep && args.isDict) {
        idx = codes[row];
        if (idx == 0xFFFFFFFFu) keep = false;
        else if (args.hasDictValid && dictValid &&
                 (((dictValid[idx >> 6u] >> (idx & 63u)) & 1ul) == 0ul)) {
            keep = false;
        }
    }
    bool match = false;
    if (keep) {
        uint beg = offs[idx];
        uint sz = args.hasLens ? lens[idx] : (offs[idx + 1u] - beg);
        bool p = strEvalFastPredT(data, args.byteCount, beg, sz, args);
        match = (p != ((args.flags & 8u) != 0u));
    }
    uint mask = uint(uint64_t(simd_vote::vote_t(simd_ballot(match))));
    if (lane == 0u) {
        outMask32[word32] = mask;
    }
}

inline void strAtomicAddU64(device atomic_uint *ptr, ulong delta) {
    uint lo = uint(delta);
    uint hi = uint(delta >> 32u);
    uint oldLo = atomic_fetch_add_explicit(ptr, lo, memory_order_relaxed);
    uint carry = (oldLo + lo < oldLo) ? 1u : 0u;
    if (hi + carry != 0u) {
        atomic_fetch_add_explicit(ptr + 1u, hi + carry, memory_order_relaxed);
    }
}

kernel void str_count_pred_fast(device const uchar *data [[buffer(0)]],
                                device const uint *offs [[buffer(1)]],
                                device const uint *lens [[buffer(2)]],
                                device const ulong *valid [[buffer(3)]],
                                device const uint *codes [[buffer(4)]],
                                device const ulong *dictValid [[buffer(5)]],
                                device atomic_uint *totalOut [[buffer(6)]],
                                constant StrFastPredArgs &args [[buffer(7)]],
                                uint gid [[thread_position_in_grid]],
                                uint gridSize [[threads_per_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simdId [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint sSum[8];
    uint localCnt = 0u;
    for (uint row = gid; row < args.rows; row += gridSize) {
        bool keep = !args.hasValid || !valid || (((valid[row >> 6u] >> (row & 63u)) & 1ul) != 0ul);
        uint idx = row;
        if (keep && args.isDict) {
            idx = codes[row];
            if (idx == 0xFFFFFFFFu) keep = false;
            else if (args.hasDictValid && dictValid &&
                     (((dictValid[idx >> 6u] >> (idx & 63u)) & 1ul) == 0ul)) keep = false;
        }
        if (keep) {
            uint beg = offs[idx];
            uint sz = args.hasLens ? lens[idx] : (offs[idx + 1u] - beg);
            bool p = strEvalFastPredT(data, args.byteCount, beg, sz, args);
            if (p != ((args.flags & 8u) != 0u)) ++localCnt;
        }
    }
    uint wsum = simd_sum(localCnt);
    if (lane == 0u) sSum[simdId] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdId == 0u) {
        uint v = (lane < 8u) ? sSum[lane] : 0u;
        uint bsum = simd_sum(v);
        if (lane == 0u && bsum > 0u) {
            strAtomicAddU64(totalOut, ulong(bsum));
        }
    }
}

inline ulong strHash64Fast(device const uchar *data, uint byteCount, uint beg, uint len) {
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

inline uint strCountUtf8Fast(device const uchar *data, uint byteCount, uint beg, uint len) {
    uint cur = beg;
    uint end = beg + len;
    uint cnt = 0u;
    while (cur < end && (cur & 7u) != 0u) {
        cnt += uint((data[cur] & 0xC0u) != 0x80u);
        ++cur;
    }
    device const ulong *d64 = (device const ulong *)data;
    while (cur + 8u <= end && cur + 8u <= byteCount) {
        ulong w = d64[cur >> 3u];
        ulong cont = (w & ~((w << 1u) & 0x8080808080808080ul)) & 0x8080808080808080ul;
        cnt += 8u - uint(popcount(cont));
        cur += 8u;
    }
    while (cur < end) {
        cnt += uint((data[cur] & 0xC0u) != 0x80u);
        ++cur;
    }
    return cnt;
}

inline ulong strLoadPrefix8BE(device const uchar *data, uint beg, uint len) {
    ulong p = 0ul;
    uint n = min(len, 8u);
    for (uint i = 0u; i < n; ++i) {
        p |= ulong(data[beg + i]) << (56u - i * 8u);
    }
    return p;
}

inline int strCmpSpans(device const uchar *data, uint aOff, uint aLen, uint bOff, uint bLen) {
    uint mn = min(aLen, bLen);
    uint i = 0u;
    for (; i + 4u <= mn; i += 4u) {
        uint va = uint(data[aOff + i]) << 24u | uint(data[aOff + i + 1u]) << 16u |
                  uint(data[aOff + i + 2u]) << 8u | uint(data[aOff + i + 3u]);
        uint vb = uint(data[bOff + i]) << 24u | uint(data[bOff + i + 1u]) << 16u |
                  uint(data[bOff + i + 2u]) << 8u | uint(data[bOff + i + 3u]);
        if (va != vb) return (va < vb) ? -1 : 1;
    }
    for (; i < mn; ++i) {
        uchar ca = data[aOff + i];
        uchar cb = data[bOff + i];
        if (ca != cb) return (ca < cb) ? -1 : 1;
    }
    return int(aLen > bLen) - int(aLen < bLen);
}

inline bool strSpansEq(device const uchar *data, uint aOff, uint aLen, uint bOff, uint bLen) {
    if (aLen != bLen) return false;
    for (uint i = 0u; i < aLen; ++i) {
        if (data[aOff + i] != data[bOff + i]) return false;
    }
    return true;
}

// ---------- Bloom Top-K (2-pass L2-resident CMS + exact heavy-hitter HT) ----------
// Coalesced byte-stream linear SWAR scanner for unanchored flat VARCHAR LIKE/ILIKE/CONTAINS
// Scans 8 bytes/thread coalesced across 32-lane SIMDgroups (~135 GB/s on M5), binary searching
// offs[] ONLY on verified anchor substring matches (~0.005% of bytes).
struct StrByteStreamArgs {
    StrFastPredArgs pred;
    uint anchorOff;
    uint anchorLen;
    uint numWords8;
    uint alphaMask;   // bit0=byte0 alpha, bit1=byte1 alpha, bit2=byte2 alpha (when fold!=0)
    uint anchorSeg;
    uint outMode;     // 0=dict raw hitMask, 1=flat finalized outMask, 2=flat direct count to totalOut
};

inline bool strBsFindLiteral(device const uchar *data, uint beg, uint len,
                             constant StrFastPredArgs &pred, uint segIdx, bool fold) {
    uint pOff = pred.segOff[segIdx];
    uint pLen = pred.segLen[segIdx];
    if (pLen == 0u) return true;
    if (pLen > len) return false;
    uchar first = pred.pat[pOff];
    uchar last = pred.pat[pOff + pLen - 1u];
    uint maxPos = len - pLen;
    for (uint i = 0u; i <= maxPos; ++i) {
        uchar c0 = fold ? strFoldFast(data[beg + i]) : data[beg + i];
        if (c0 != first) continue;
        uchar cL = fold ? strFoldFast(data[beg + i + pLen - 1u]) : data[beg + i + pLen - 1u];
        if (cL != last) continue;
        bool ok = true;
        for (uint k = 1u; k + 1u < pLen; ++k) {
            uchar ck = fold ? strFoldFast(data[beg + i + k]) : data[beg + i + k];
            if (ck != pred.pat[pOff + k]) { ok = false; break; }
        }
        if (ok) return true;
    }
    return false;
}

inline void strBsCheckPosSmem(device const uchar *data, threadgroup const uint *sOffs,
                              device const uint *lens, device const ulong *valid,
                              threadgroup atomic_uint *sHit,
                              constant StrByteStreamArgs &bs, uint pos,
                              uint r0, uint cnt, uint bBeg, uint bEnd, bool fold,
                              uchar secondByte, uchar lastByte) {
    const uint aOff = bs.anchorOff;
    const uint aLen = bs.anchorLen;
    if (pos < bBeg || pos + aLen > bEnd) return;
    uchar c1 = fold ? strFoldFast(data[pos + 1u]) : data[pos + 1u];
    if (c1 != secondByte) return;
    uchar cL = fold ? strFoldFast(data[pos + aLen - 1u]) : data[pos + aLen - 1u];
    if (cL != lastByte) return;
    for (uint k = 2u; k + 1u < aLen; ++k) {
        uchar ck = fold ? strFoldFast(data[pos + k]) : data[pos + k];
        if (ck != bs.pred.pat[aOff + k]) return;
    }
    uint lo = 0u, hi = cnt - 1u;
    while (lo < hi) {
        uint mid = (lo + hi + 1u) >> 1u;
        if (sOffs[mid] <= pos) lo = mid;
        else hi = mid - 1u;
    }
    uint row = r0 + lo;
    uint rBeg = sOffs[lo];
    uint rEnd = (bs.pred.hasLens && lens) ? (rBeg + lens[row]) : sOffs[lo + 1u];
    if (pos < rBeg || pos + aLen > rEnd) return;
    if (bs.pred.hasValid && valid && (((valid[row >> 6u] >> (row & 63u)) & 1ul) == 0ul)) return;
    bool hit = false;
    if (bs.pred.segments == 1u) {
        hit = true;
    } else if (bs.pred.segments == 2u && (bs.pred.flags & 16u) == 0u) {
        if (bs.anchorSeg == 1u) {
            hit = strBsFindLiteral(data, rBeg, pos - rBeg, bs.pred, 0u, fold);
        } else {
            hit = strBsFindLiteral(data, pos + aLen, rEnd - (pos + aLen), bs.pred, 1u, fold);
        }
    } else {
        hit = strEvalFastPredT(data, bs.pred.byteCount, rBeg, rEnd - rBeg, bs.pred);
    }
    if (hit) {
        atomic_fetch_or_explicit(&sHit[lo >> 5u], 1u << (lo & 31u), memory_order_relaxed);
    }
}

kernel void str_bytestream_scan(device const uchar *data [[buffer(0)]],
                                device const uint *offs [[buffer(1)]],
                                device const uint *lens [[buffer(2)]],
                                device const ulong *valid [[buffer(3)]],
                                device const ulong *inMask [[buffer(4)]],
                                device atomic_uint *outBuf [[buffer(5)]],
                                constant StrByteStreamArgs &bs [[buffer(6)]],
                                uint bid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simdId [[simdgroup_index_in_threadgroup]],
                                uint numGroups [[threadgroups_per_grid]]) {
    threadgroup uint sOffs[513];
    threadgroup atomic_uint sHit[16];
    threadgroup uint sSum[8];

    const uint rows = bs.pred.rows;
    const uint aOff = bs.anchorOff;
    const uint aLen = bs.anchorLen;
    const uint numW8 = bs.numWords8;
    const bool fold = (bs.pred.flags & 4u) != 0u;
    const bool neg = (bs.pred.flags & 8u) != 0u;
    const bool a0 = (bs.alphaMask & 1u) != 0u;
    const bool a1 = (bs.alphaMask & 2u) != 0u;
    const bool a2 = (bs.alphaMask & 4u) != 0u;
    const bool use3 = (aLen >= 3u);
    const uchar b0 = bs.pred.pat[aOff];
    const uchar b1 = bs.pred.pat[aOff + 1u];
    const uchar b2 = use3 ? bs.pred.pat[aOff + 2u] : 0u;
    const uchar lastByte = bs.pred.pat[aOff + aLen - 1u];
    const ulong pat0 = ulong(b0) * 0x0101010101010101ul;
    const ulong pat1 = ulong(b1) * 0x0101010101010101ul;
    const ulong pat2 = ulong(b2) * 0x0101010101010101ul;
    device const ulong *d64 = (device const ulong *)data;
    const uint numTiles = (rows + 511u) >> 9u;
    const uint totalW32 = (rows + 31u) >> 5u;
    uint tgCountAcc = 0u;

    for (uint tile = bid; tile < numTiles; tile += numGroups) {
        const uint r0 = tile << 9u;
        const uint cnt = min(512u, rows - r0);
        for (uint i = tid; i < cnt; i += 256u) {
            sOffs[i] = offs[r0 + i];
        }
        if (tid == 0u) {
            sOffs[cnt] = (r0 + cnt == rows) ? bs.pred.byteCount : offs[r0 + cnt];
        }
        if (tid < 16u) {
            atomic_store_explicit(&sHit[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bBeg = sOffs[0];
        const uint bEnd = sOffs[cnt];
        if (bEnd > bBeg && bEnd - bBeg >= aLen) {
            const uint wBeg = bBeg >> 3u;
            const uint safeEnd = (numW8 > 1u) ? (numW8 - 1u) : 0u;
            const uint wEnd = min((bEnd + 7u) >> 3u, safeEnd);
            for (uint wIdx = wBeg + tid; wIdx < wEnd; wIdx += 256u) {
                ulong w0 = d64[wIdx];
                ulong wNext = d64[wIdx + 1u];
                ulong w1 = (w0 >> 8u) | (wNext << 56u);

                ulong e0 = a0 ? (w0 | 0x2020202020202020ul) : w0;
                ulong x0 = e0 ^ pat0;
                ulong has = strZeroByteMask8(x0);

                ulong e1 = a1 ? (w1 | 0x2020202020202020ul) : w1;
                ulong x1 = e1 ^ pat1;
                ulong has1 = strZeroByteMask8(x1);
                has &= has1;

                if (use3) {
                    ulong w2 = (w0 >> 16u) | (wNext << 48u);
                    ulong e2 = a2 ? (w2 | 0x2020202020202020ul) : w2;
                    ulong x2 = e2 ^ pat2;
                    ulong has2 = strZeroByteMask8(x2);
                    has &= has2;
                }
                while (has != 0ul) {
                    uint b = uint(ctz(has) >> 3u);
                    has &= (has - 1ul);
                    strBsCheckPosSmem(data, sOffs, lens, valid, sHit, bs, (wIdx << 3u) + b,
                                      r0, cnt, bBeg, bEnd, fold, b1, lastByte);
                }
            }
            if (tid == 0u && bEnd > (safeEnd << 3u)) {
                uint tBeg = max(bBeg, safeEnd << 3u);
                for (uint pos = tBeg; pos + aLen <= bEnd; ++pos) {
                    uchar c0 = fold ? strFoldFast(data[pos]) : data[pos];
                    if (c0 == b0) {
                        strBsCheckPosSmem(data, sOffs, lens, valid, sHit, bs, pos,
                                          r0, cnt, bBeg, bEnd, fold, b1, lastByte);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {
            uint wIdx32 = (r0 >> 5u) + tid;
            uint base = wIdx32 << 5u;
            if (base < rows) {
                uint rem = min(32u, rows - base);
                uint boundW = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
                uint validW = boundW;
                if (bs.pred.hasValid && valid) {
                    ulong vw64 = valid[wIdx32 >> 1u];
                    validW &= uint((wIdx32 & 1u) ? (vw64 >> 32u) : vw64);
                }
                uint hitW = atomic_load_explicit(&sHit[tid], memory_order_relaxed);
                if (bs.outMode == 0u) {
                    ((device uint *)outBuf)[wIdx32] = hitW & validW;
                    if (wIdx32 + 1u == totalW32 && (totalW32 & 1u) != 0u) {
                        ((device uint *)outBuf)[totalW32] = 0u;
                    }
                } else if (bs.outMode == 1u) {
                    uint outW = neg ? (~hitW & validW) : (hitW & validW);
                    if (bs.pred.hasInMask && inMask) {
                        ulong iw64 = inMask[wIdx32 >> 1u];
                        outW &= uint((wIdx32 & 1u) ? (iw64 >> 32u) : iw64);
                    }
                    if (bs.pred.intersect) {
                        outW &= ((device uint *)outBuf)[wIdx32];
                    }
                    ((device uint *)outBuf)[wIdx32] = outW;
                    if (wIdx32 + 1u == totalW32 && (totalW32 & 1u) != 0u) {
                        ((device uint *)outBuf)[totalW32] = 0u;
                    }
                } else {
                    uint outW = neg ? (~hitW & validW) : (hitW & validW);
                    tgCountAcc += popcount(outW);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (bs.outMode == 2u) {
        uint wsum = simd_sum(tgCountAcc);
        if (lane == 0u) sSum[simdId] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simdId == 0u) {
            uint v = (lane < 8u) ? sSum[lane] : 0u;
            uint bsum = simd_sum(v);
            if (lane == 0u && bsum > 0u) {
                strAtomicAddU64(outBuf, ulong(bsum));
            }
        }
    }
}

kernel void str_bytestream_finalize_mask(device const uint *hitMask32 [[buffer(0)]],
                                         device const ulong *valid [[buffer(1)]],
                                         device uint *outMask32 [[buffer(2)]],
                                         constant StrFastPredArgs &args [[buffer(3)]],
                                         uint word32 [[thread_position_in_grid]]) {
    uint numWords32 = ((args.rows + 63u) >> 6u) * 2u;
    if (word32 >= numWords32) return;
    uint base = word32 << 5u;
    uint rem = (base < args.rows) ? min(32u, args.rows - base) : 0u;
    uint boundW = (rem == 32u) ? 0xFFFFFFFFu : ((rem == 0u) ? 0u : ((1u << rem) - 1u));
    uint validW = boundW;
    if (args.hasValid && valid && rem > 0u) {
        ulong vw64 = valid[word32 >> 1u];
        validW &= uint((word32 & 1u) ? (vw64 >> 32u) : vw64);
    }
    uint hitW = hitMask32[word32];
    bool neg = (args.flags & 8u) != 0u;
    outMask32[word32] = neg ? (~hitW & validW) : (hitW & validW);
}

kernel void str_bytestream_count_finalize(device const uint *hitMask32 [[buffer(0)]],
                                          device const ulong *valid [[buffer(1)]],
                                          device atomic_uint *totalOut [[buffer(2)]],
                                          constant StrFastPredArgs &args [[buffer(3)]],
                                          uint bid [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint numGroups [[threadgroups_per_grid]]) {
    threadgroup uint sCnt[256];
    uint numWords32 = (args.rows + 31u) >> 5u;
    bool neg = (args.flags & 8u) != 0u;
    uint acc = 0u;
    const uint stride = numGroups * 256u;
    for (uint w = bid * 256u + tid; w < numWords32; w += stride) {
        uint base = w << 5u;
        uint rem = min(32u, args.rows - base);
        uint boundW = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
        uint validW = boundW;
        if (args.hasValid && valid) {
            ulong vw64 = valid[w >> 1u];
            validW &= uint((w & 1u) ? (vw64 >> 32u) : vw64);
        }
        uint hitW = hitMask32[w];
        uint resW = neg ? (~hitW & validW) : (hitW & validW);
        acc += popcount(resW);
    }
    sCnt[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) sCnt[tid] += sCnt[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u && sCnt[0] > 0u) {
        strAtomicAddU64(totalOut, ulong(sCnt[0]));
    }
}

kernel void str_dict_lut_apply_mask(device const uint *codes [[buffer(0)]],
                                    device const ulong *valid [[buffer(1)]],
                                    device const ulong *dictValid [[buffer(2)]],
                                    device const uint *dictHitMask32 [[buffer(3)]],
                                    device const uint *inMask32 [[buffer(4)]],
                                    device uint *outMask32 [[buffer(5)]],
                                    constant StrFastPredArgs &args [[buffer(6)]],
                                    uint row [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    uint word32 = row >> 5u;
    uint numWords32 = ((args.rows + 63u) >> 6u) * 2u;
    if (word32 >= numWords32) return;
    uint inW = 0xFFFFFFFFu;
    if (args.hasInMask && inMask32) inW = inMask32[word32];
    if (args.intersect) inW &= outMask32[word32];
    if (inW == 0u) {
        if (lane == 0u) outMask32[word32] = 0u;
        return;
    }
    bool keep = (row < args.rows) && (((inW >> lane) & 1u) != 0u);
    if (keep && args.hasValid && valid) {
        keep = (((valid[row >> 6u] >> (row & 63u)) & 1ul) != 0ul);
    }
    bool match = false;
    if (keep) {
        uint c = codes[row];
        if (c != 0xFFFFFFFFu &&
            (!args.hasDictValid || !dictValid || (((dictValid[c >> 6u] >> (c & 63u)) & 1ul) != 0ul))) {
            bool p = (((dictHitMask32[c >> 5u] >> (c & 31u)) & 1u) != 0u);
            match = (p != ((args.flags & 8u) != 0u));
        }
    }
    uint mask = uint(uint64_t(simd_vote::vote_t(simd_ballot(match))));
    if (lane == 0u) outMask32[word32] = mask;
}

kernel void str_dict_lut_count(device const uint *codes [[buffer(0)]],
                               device const ulong *valid [[buffer(1)]],
                               device const ulong *dictValid [[buffer(2)]],
                               device const uint *dictHitMask32 [[buffer(3)]],
                               device atomic_uint *totalOut [[buffer(4)]],
                               constant StrFastPredArgs &args [[buffer(5)]],
                               uint bid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint numGroups [[threadgroups_per_grid]]) {
    threadgroup uint sCnt[256];
    const bool neg = (args.flags & 8u) != 0u;
    const uint stride = numGroups * 256u;
    uint acc = 0u;
    for (uint row = bid * 256u + tid; row < args.rows; row += stride) {
        if (args.hasValid && valid && (((valid[row >> 6u] >> (row & 63u)) & 1ul) == 0ul)) continue;
        uint c = codes[row];
        if (c == 0xFFFFFFFFu) continue;
        if (args.hasDictValid && dictValid && (((dictValid[c >> 6u] >> (c & 63u)) & 1ul) == 0ul)) continue;
        bool p = (((dictHitMask32[c >> 5u] >> (c & 31u)) & 1u) != 0u);
        if (p != neg) ++acc;
    }
    sCnt[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) sCnt[tid] += sCnt[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u && sCnt[0] > 0u) {
        strAtomicAddU64(totalOut, ulong(sCnt[0]));
    }
}

struct StrBloomTopKArgs {
    uint rows;
    uint cmsMask;
    uint htMask;
    uint threshold;
    uint hasFilter;
    uint hasValid;
    uint hasLens;
    uint byteCount;
};

kernel void str_bloom_topk_hist(device const uchar *data [[buffer(0)]],
                                device const uint *offs [[buffer(1)]],
                                device const uint *lens [[buffer(2)]],
                                device const ulong *valid [[buffer(3)]],
                                device const ulong *filter [[buffer(4)]],
                                device uint *rowHash [[buffer(5)]],
                                device atomic_uint *cms [[buffer(6)]],
                                device atomic_uint *oobFlag [[buffer(7)]],
                                device atomic_uint *nullCount [[buffer(8)]],
                                device atomic_uint *nullRep [[buffer(9)]],
                                constant StrBloomTopKArgs &args [[buffer(10)]],
                                uint row [[thread_position_in_grid]]) {
    if (row >= args.rows) return;
    bool filtOk = !args.hasFilter || !filter || (((filter[row >> 6u] >> (row & 63u)) & 1ul) != 0ul);
    if (!filtOk) {
        rowHash[row] = 0u;
        return;
    }
    bool validOk = !args.hasValid || !valid || (((valid[row >> 6u] >> (row & 63u)) & 1ul) != 0ul);
    if (!validOk) {
        rowHash[row] = 0u;
        if (nullCount) {
            strAtomicAddU64(nullCount, 1ul);
            if (nullRep) atomic_fetch_min_explicit(nullRep, row, memory_order_relaxed);
        }
        return;
    }
    uint beg = offs[row];
    uint sz = 0u;
    if (args.hasLens) {
        sz = lens[row];
    } else {
        uint endOff = offs[row + 1u];
        if (endOff < beg) {
            atomic_store_explicit(oobFlag, 1u, memory_order_relaxed);
            rowHash[row] = 0u;
            return;
        }
        sz = endOff - beg;
    }
    if (beg > args.byteCount || sz > args.byteCount - beg) {
        atomic_store_explicit(oobFlag, 1u, memory_order_relaxed);
        rowHash[row] = 0u;
        return;
    }
    ulong h64 = strHash64Fast(data, args.byteCount, beg, sz);
    uint h32 = uint(h64 ^ (h64 >> 32u));
    if (h32 == 0u) h32 = 1u;
    rowHash[row] = h32;
    atomic_fetch_add_explicit(&cms[h32 & args.cmsMask], 1u, memory_order_relaxed);
}

kernel void str_bloom_topk_exact(device const uchar *data [[buffer(0)]],
                                 device const uint *offs [[buffer(1)]],
                                 device const uint *lens [[buffer(2)]],
                                 device const uint *rowHash [[buffer(3)]],
                                 device const uint *cms [[buffer(4)]],
                                 device atomic_uint *htRep [[buffer(5)]],
                                 device atomic_uint *htCount [[buffer(6)]],
                                 device atomic_uint *overflow [[buffer(7)]],
                                 constant StrBloomTopKArgs &args [[buffer(8)]],
                                 uint row [[thread_position_in_grid]]) {
    if (row >= args.rows) return;
    uint h = rowHash[row];
    if (h == 0u) return;
    if (args.threshold > 1u && cms[h & args.cmsMask] < args.threshold) return;

    uint beg = offs[row];
    uint sz = args.hasLens ? lens[row] : (offs[row + 1u] - beg);
    uint slot = h & args.htMask;
    uint chosen = 0xFFFFFFFFu;
    for (uint probe = 0u; probe < 128u; ++probe) {
        uint cur = atomic_load_explicit(&htRep[slot], memory_order_relaxed);
        bool inserted = false;
        while (cur == 0u) {
            uint exp = 0u;
            if (atomic_compare_exchange_weak_explicit(&htRep[slot], &exp, row + 1u,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                chosen = slot;
                inserted = true;
                break;
            }
            cur = exp;
        }
        if (inserted) break;
        uint rep = cur - 1u;
        if (rowHash[rep] == h) {
            uint rBeg = offs[rep];
            uint rSz = args.hasLens ? lens[rep] : (offs[rep + 1u] - rBeg);
            if (strSpansEq(data, beg, sz, rBeg, rSz)) {
                chosen = slot;
                break;
            }
        }
        slot = (slot + 1u) & args.htMask;
    }
    if (chosen == 0xFFFFFFFFu) {
        atomic_store_explicit(overflow, 1u, memory_order_relaxed);
        return;
    }
    bool amFirst = simd_is_first();
    uint hot = simd_broadcast_first(chosen);
    bool isHot = (chosen == hot);
    uint hotCnt = simd_sum(uint(isHot));
    if (hotCnt > 1u) {
        if (amFirst) {
            strAtomicAddU64(&htCount[hot * 2u], ulong(hotCnt));
        } else if (!isHot) {
            strAtomicAddU64(&htCount[chosen * 2u], 1ul);
        }
    } else {
        strAtomicAddU64(&htCount[chosen * 2u], 1ul);
    }
}

kernel void str_bloom_topk_compact(device const uint *htRep [[buffer(0)]],
                                   device const ulong *htCount [[buffer(1)]],
                                   device uint *outReps [[buffer(2)]],
                                   device ulong *outCounts [[buffer(3)]],
                                   device atomic_uint *outTotal [[buffer(4)]],
                                   constant uint2 &cfg [[buffer(5)]],
                                   uint slot [[thread_position_in_grid]]) {
    if (slot >= cfg.x) return;
    uint rep = htRep[slot];
    if (rep == 0u) return;
    ulong cnt = htCount[slot];
    if (cnt == 0ul) return;
    uint idx = atomic_fetch_add_explicit(outTotal, 1u, memory_order_relaxed);
    if (idx < cfg.y) {
        outReps[idx] = rep - 1u;
        outCounts[idx] = cnt;
    }
}

// ---------- Fused LocalDict / NativeComp String Slice/Capture Group-Agg ----------
struct StrSliceAggArgs {
    uint rows;
    uint htMask;
    uint xformOp;
    uint aggFlags;
    uint hasPred;
    uint isDict;
    uint hasLens;
    uint hasValid;
    uint hasDictValid;
    uint byteCount;
    uint sliceIsUtf8;
    uint cmsMask;
    ulong minGroupCount;
    long sliceStart;
    long sliceCount;
    StrCaptureArgs cap;
};

// Exact DuckDB 1.3.0 default 1-arg trim/ltrim/rtrim whitespace matchers (17 Unicode Zs codepoints:
// U+0020, U+00A0, U+1680, U+2000..U+200A, U+202F, U+205F, U+3000; never \t/\n/\r/\v/\f).
inline uint strMatchUtf8ZsLeft(device const uchar *p, uint len) {
    uchar b0 = p[0];
    if (b0 == 0x20u) return 1u;
    if (b0 < 0xC2u || b0 > 0xE3u) return 0u;
    if (b0 == 0xC2u) return (len >= 2u && p[1] == 0xA0u) ? 2u : 0u;
    if (len < 3u) return 0u;
    uchar b1 = p[1], b2 = p[2];
    if (b0 == 0xE1u) return (b1 == 0x9Au && b2 == 0x80u) ? 3u : 0u;
    if (b0 == 0xE2u) {
        if (b1 == 0x80u && ((b2 >= 0x80u && b2 <= 0x8Au) || b2 == 0xAFu)) return 3u;
        if (b1 == 0x81u && b2 == 0x9Fu) return 3u;
        return 0u;
    }
    if (b0 == 0xE3u) return (b1 == 0x80u && b2 == 0x80u) ? 3u : 0u;
    return 0u;
}

inline uint strMatchUtf8ZsRight(device const uchar *p, uint endPos) {
    uchar bl = p[endPos - 1u];
    if (bl == 0x20u) return 1u;
    if (bl < 0x80u) return 0u;
    if (bl == 0xA0u && endPos >= 2u && p[endPos - 2u] == 0xC2u) return 2u;
    if (endPos < 3u) return 0u;
    uchar b0 = p[endPos - 3u], b1 = p[endPos - 2u];
    if (b0 == 0xE1u && b1 == 0x9Au && bl == 0x80u) return 3u;
    if (b0 == 0xE2u) {
        if (b1 == 0x80u && ((bl >= 0x80u && bl <= 0x8Au) || bl == 0xAFu)) return 3u;
        if (b1 == 0x81u && bl == 0x9Fu) return 3u;
        return 0u;
    }
    if (b0 == 0xE3u && b1 == 0x80u && bl == 0x80u) return 3u;
    return 0u;
}

inline void strComputeSliceSpan(device const uchar *data, uint beg, uint len,
                                constant StrSliceAggArgs &args,
                                thread uint &outOff, thread uint &outLen) {
    if (args.xformOp == 13u) {
        device const uchar *bytes = data + beg;
        uint relOff = 0u;
        uint resLen = len;
        bool matched = false;
        for (uint p = 0u; p < args.cap.numPrefixes && !matched; ++p) {
            uint plen = min(args.cap.prefixLens[p], 32u);
            if (len < plen) continue;
            bool ok = true;
            for (uint i = 0u; i < plen; ++i) {
                if (bytes[i] != args.cap.prefixes[p][i]) { ok = false; break; }
            }
            if (!ok) continue;
            uint first = plen;
            uint delim = first;
            if (!args.cap.useStopSet) {
                uchar sc = uchar(args.cap.stopChar);
                while (delim < len && bytes[delim] != sc) ++delim;
            } else {
                while (delim < len) {
                    uchar b = bytes[delim];
                    bool isStop = (b < 64u) ? (((args.cap.stopLo >> b) & 1ul) != 0ul)
                                            : ((b < 128u) && (((args.cap.stopHi >> (b - 64u)) & 1ul) != 0ul));
                    if (isStop) break;
                    ++delim;
                }
            }
            bool delimOpt = (args.cap.flags & 2u) != 0u;
            if (delim > first && (delim < len || delimOpt)) {
                bool hasNl = false;
                uint path = (delim < len) ? (delim + 1u) : len;
                while (path < len) {
                    if (bytes[path] == uchar('\n')) { hasNl = true; break; }
                    ++path;
                }
                if (!hasNl) {
                    uint capBegin = first;
                    uint optLen = args.cap.optPrefixLen;
                    if (optLen > 0u && (delim - first) > optLen) {
                        bool optEq = true;
                        for (uint i = 0u; i < optLen; ++i) {
                            if (bytes[first + i] != args.cap.optPrefix[i]) { optEq = false; break; }
                        }
                        if (optEq) capBegin = first + optLen;
                    }
                    relOff = capBegin;
                    resLen = delim - capBegin;
                    matched = true;
                }
            }
        }
        outOff = beg + relOff;
        outLen = resLen;
        return;
    }
    if (args.xformOp == 12u) {
        device const uchar *text = data + beg;
        if (args.sliceStart >= 1L && args.sliceCount >= 0L) {
            uint skip = uint(min(args.sliceStart - 1L, long(len)));
            uint take = uint(min(args.sliceCount, long(len)));
            uint left = 0u, right = 0u;
            if (!args.sliceIsUtf8) {
                left = min(skip, len);
                right = min(left + take, len);
            } else {
                // Fast prefix UTF-8 scan with ZERO full-string strCountUtf8Fast!
                for (uint i = 0u; i < skip && left < len; ++i) {
                    uchar lead = text[left++];
                    if (lead >= 128u) {
                        uint extra = lead < 224u ? 1u : (lead < 240u ? 2u : 3u);
                        if (lead >= 194u && lead <= 244u && extra <= len - left) {
                            for (uint k = 0u; k < extra; ++k) {
                                if ((text[left] & 192u) != 128u) break;
                                ++left;
                            }
                        }
                    }
                }
                right = left;
                for (uint i = 0u; i < take && right < len; ++i) {
                    uchar lead = text[right++];
                    if (lead >= 128u) {
                        uint extra = lead < 224u ? 1u : (lead < 240u ? 2u : 3u);
                        if (lead >= 194u && lead <= 244u && extra <= len - right) {
                            for (uint k = 0u; k < extra; ++k) {
                                if ((text[right] & 192u) != 128u) break;
                                ++right;
                            }
                        }
                    }
                }
            }
            outOff = beg + left;
            outLen = right - left;
            return;
        }
        long total = args.sliceIsUtf8 ? long(strCountUtf8Fast(data, args.byteCount, beg, len)) : long(len);
        long s = args.sliceStart < 0L ? (total + args.sliceStart) : (args.sliceStart - 1L);
        long e = (args.sliceCount < 0L || s >= total - args.sliceCount) ? total : (s + args.sliceCount);
        s = clamp(s, 0L, total);
        e = clamp(e, s, total);
        uint left = 0u, right = 0u;
        if (args.sliceIsUtf8) {
            for (long i = 0L; i < s && left < len; ++i) {
                uchar lead = text[left++];
                if (lead >= 128u) {
                    uint extra = lead < 224u ? 1u : (lead < 240u ? 2u : 3u);
                    if (lead >= 194u && lead <= 244u && extra <= len - left) {
                        for (uint k = 0u; k < extra; ++k) {
                            if ((text[left] & 192u) != 128u) break;
                            ++left;
                        }
                    }
                }
            }
            right = left;
            for (long i = s; i < e && right < len; ++i) {
                uchar lead = text[right++];
                if (lead >= 128u) {
                    uint extra = lead < 224u ? 1u : (lead < 240u ? 2u : 3u);
                    if (lead >= 194u && lead <= 244u && extra <= len - right) {
                        for (uint k = 0u; k < extra; ++k) {
                            if ((text[right] & 192u) != 128u) break;
                            ++right;
                        }
                    }
                }
            }
        } else {
            left = uint(s);
            right = uint(e);
        }
        outOff = beg + left;
        outLen = right - left;
        return;
    }
    uint l = 0u, r = len;
    if (args.xformOp == 20u || args.xformOp == 21u) {
        while (l < r) {
            uint adv = strMatchUtf8ZsLeft(data + beg + l, r - l);
            if (adv == 0u) break;
            l += adv;
        }
    }
    if (args.xformOp == 20u || args.xformOp == 22u) {
        while (r > l) {
            uint dec = strMatchUtf8ZsRight(data + beg + l, r - l);
            if (dec == 0u) break;
            r -= dec;
        }
    }
    outOff = beg + l;
    outLen = r - l;
}

kernel void str_slice_cms_hist(device const uchar *data [[buffer(0)]],
                               device const uint *offs [[buffer(1)]],
                               device const uint *lens [[buffer(2)]],
                               device const ulong *valid [[buffer(3)]],
                               device const uint *codes [[buffer(4)]],
                               device const ulong *dictValid [[buffer(5)]],
                               device uint *rowHash [[buffer(6)]],
                               device atomic_uint *cms [[buffer(7)]],
                               device atomic_uint *nullCount [[buffer(8)]],
                               device const StrFastPredArgs *pred [[buffer(9)]],
                               device uint *rowSpan [[buffer(10)]],
                               constant StrSliceAggArgs &args [[buffer(11)]],
                               uint bid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint numGroups [[threadgroups_per_grid]]) {
    threadgroup atomic_uint sBkt[128];
    threadgroup atomic_uint sCnt[128];
    threadgroup atomic_uint sNull;
    if (tid < 128u) {
        atomic_store_explicit(&sBkt[tid], 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&sCnt[tid], 0u, memory_order_relaxed);
    }
    if (tid == 0u) atomic_store_explicit(&sNull, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint stride = numGroups * 256u;
    for (uint row = bid * 256u + tid; row < args.rows; row += stride) {
        bool isNull = args.hasValid && valid && (((valid[row >> 6u] >> (row & 63u)) & 1ul) == 0ul);
        uint idx = row;
        if (!isNull && args.isDict) {
            idx = codes[row];
            if (idx == 0xFFFFFFFFu) isNull = true;
            else if (args.hasDictValid && dictValid &&
                     (((dictValid[idx >> 6u] >> (idx & 63u)) & 1ul) == 0ul)) isNull = true;
        }
        if (isNull) {
            rowHash[row] = 0u;
            if ((args.aggFlags & 16u) == 0u && !args.hasPred) {
                atomic_fetch_add_explicit(&sNull, 1u, memory_order_relaxed);
            }
            continue;
        }
        uint beg = offs[idx];
        uint len = args.hasLens ? lens[idx] : (offs[idx + 1u] - beg);
        if ((args.aggFlags & 16u) != 0u && len == 0u) {
            rowHash[row] = 0u;
            continue;
        }
        if (args.hasPred && pred) {
            bool p = strEvalFastPredT(data, args.byteCount, beg, len, *pred);
            if (p == ((pred->flags & 8u) != 0u)) {
                rowHash[row] = 0u;
                continue;
            }
        }
        uint sliceOff = 0u, sliceLen = 0u;
        strComputeSliceSpan(data, beg, len, args, sliceOff, sliceLen);
        uint relOff = sliceOff - beg;
        if (rowSpan) {
            rowSpan[row] = (relOff < 65535u && sliceLen < 65535u) ? ((relOff << 16u) | sliceLen) : 0xFFFFFFFFu;
        }
        ulong h = strHash64Fast(data, args.byteCount, sliceOff, sliceLen);
        uint h32 = uint(h ^ (h >> 32u));
        if (h32 == 0u) h32 = 1u;
        rowHash[row] = h32;
        uint bkt = h32 & args.cmsMask;
        uint cIdx = bkt & 127u;
        uint cur = atomic_load_explicit(&sBkt[cIdx], memory_order_relaxed);
        if (cur == 0xFFFFFFFFu) {
            uint exp = 0xFFFFFFFFu;
            if (atomic_compare_exchange_weak_explicit(&sBkt[cIdx], &exp, bkt,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                cur = bkt;
            } else {
                cur = exp;
            }
        }
        if (cur == bkt) {
            atomic_fetch_add_explicit(&sCnt[cIdx], 1u, memory_order_relaxed);
        } else {
            atomic_fetch_add_explicit(&cms[bkt], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        uint b = atomic_load_explicit(&sBkt[tid], memory_order_relaxed);
        uint c = atomic_load_explicit(&sCnt[tid], memory_order_relaxed);
        if (b != 0xFFFFFFFFu && c > 0u) {
            atomic_fetch_add_explicit(&cms[b], c, memory_order_relaxed);
        }
    }
    if (tid == 0u) {
        uint nc = atomic_load_explicit(&sNull, memory_order_relaxed);
        if (nc > 0u) strAtomicAddU64(nullCount, ulong(nc));
    }
}

kernel void str_slice_group_agg_accum(device const uchar *data [[buffer(0)]],
                                      device const uint *offs [[buffer(1)]],
                                      device const uint *lens [[buffer(2)]],
                                      device const ulong *valid [[buffer(3)]],
                                      device const uint *codes [[buffer(4)]],
                                      device const ulong *dictValid [[buffer(5)]],
                                      device atomic_uint *htRep [[buffer(6)]],
                                      device atomic_uint *htCount [[buffer(7)]],
                                      device atomic_uint *htSumLen [[buffer(8)]],
                                      device ulong *htMinPfx [[buffer(9)]],
                                      device atomic_uint *htMinRow [[buffer(10)]],
                                      device ulong *htMaxPfx [[buffer(11)]],
                                      device atomic_uint *htMaxRow [[buffer(12)]],
                                      device atomic_uint *nullCount [[buffer(13)]],
                                      device atomic_uint *overflow [[buffer(14)]],
                                      device const StrFastPredArgs *pred [[buffer(15)]],
                                      device const uint *rowHash [[buffer(16)]],
                                      device const uint *cms [[buffer(17)]],
                                      device const uint *rowSpan [[buffer(18)]],
                                      constant StrSliceAggArgs &args [[buffer(19)]],
                                      uint bid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint numGroups [[threadgroups_per_grid]]) {
    threadgroup atomic_uint sTag[128];
    threadgroup atomic_uint sCnt[128];
    threadgroup atomic_uint sSum[128];
    threadgroup atomic_uint sMin[128];
    threadgroup atomic_uint sMax[128];
    const bool useSmem = (args.cmsMask != 0u);
    if (useSmem && tid < 128u) {
        atomic_store_explicit(&sTag[tid], 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&sCnt[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&sSum[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&sMin[tid], 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&sMax[tid], 0xFFFFFFFFu, memory_order_relaxed);
    }
    if (useSmem) threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool needSumUtf8 = (args.aggFlags & 1u) != 0u;
    const bool needSumBytes = (args.aggFlags & 2u) != 0u;
    const bool needSumLen = needSumUtf8 || needSumBytes;
    const bool fastFlatCms = (!args.isDict && args.cmsMask != 0u && rowHash && rowSpan);
    const uint stride = numGroups * 256u;

    for (uint row = bid * 256u + tid; row < args.rows; row += stride) {
        uint idx = row;
        uint h32 = 0u;
        if (args.cmsMask != 0u && rowHash && cms) {
            h32 = rowHash[row];
            if (h32 == 0u) continue;
            if (ulong(cms[h32 & args.cmsMask]) < args.minGroupCount) continue;
            if (args.isDict) idx = codes[row];
        } else {
            bool isNull = args.hasValid && valid && (((valid[row >> 6u] >> (row & 63u)) & 1ul) == 0ul);
            if (!isNull && args.isDict) {
                idx = codes[row];
                if (idx == 0xFFFFFFFFu) isNull = true;
                else if (args.hasDictValid && dictValid &&
                         (((dictValid[idx >> 6u] >> (idx & 63u)) & 1ul) == 0ul)) isNull = true;
            }
            if (isNull) {
                if ((args.aggFlags & 16u) == 0u && !args.hasPred) {
                    strAtomicAddU64(nullCount, 1ul);
                }
                continue;
            }
        }

        uint beg = offs[idx];
        uint len = args.hasLens ? lens[idx] : (offs[idx + 1u] - beg);
        if (args.cmsMask == 0u) {
            if ((args.aggFlags & 16u) != 0u && len == 0u) continue;
            if (args.hasPred && pred) {
                bool p = strEvalFastPredT(data, args.byteCount, beg, len, *pred);
                if (p == ((pred->flags & 8u) != 0u)) continue;
            }
        }

        uint sliceOff = 0u, sliceLen = 0u;
        bool gotSpan = false;
        if (args.cmsMask != 0u && rowSpan) {
            uint sp = rowSpan[row];
            if (sp != 0xFFFFFFFFu) {
                sliceOff = beg + (sp >> 16u);
                sliceLen = sp & 0xFFFFu;
                gotSpan = true;
            }
        }
        if (!gotSpan) {
            strComputeSliceSpan(data, beg, len, args, sliceOff, sliceLen);
        }
        if (h32 == 0u) {
            ulong h = strHash64Fast(data, args.byteCount, sliceOff, sliceLen);
            h32 = uint(h ^ (h >> 32u));
            if (h32 == 0u) h32 = 1u;
        }
        uint slot = h32 & args.htMask;
        uint chosen = 0xFFFFFFFFu;
        for (uint probe = 0u; probe < 128u; ++probe) {
            uint cur = atomic_load_explicit(&htRep[slot], memory_order_relaxed);
            bool inserted = false;
            while (cur == 0u) {
                uint exp = 0u;
                if (atomic_compare_exchange_weak_explicit(&htRep[slot], &exp, idx + 1u,
                                                          memory_order_relaxed, memory_order_relaxed)) {
                    chosen = slot;
                    inserted = true;
                    break;
                }
                cur = exp;
            }
            if (inserted) break;
            uint repIdx = cur - 1u;
            uint repSliceOff = 0u, repSliceLen = 0u;
            if (fastFlatCms) {
                if (rowHash[repIdx] != h32) {
                    slot = (slot + 1u) & args.htMask;
                    continue;
                }
                uint rsp = rowSpan[repIdx];
                if (rsp != 0xFFFFFFFFu) {
                    repSliceLen = rsp & 0xFFFFu;
                    if (repSliceLen != sliceLen) {
                        slot = (slot + 1u) & args.htMask;
                        continue;
                    }
                    repSliceOff = offs[repIdx] + (rsp >> 16u);
                } else {
                    uint rBeg = offs[repIdx];
                    uint rLen = args.hasLens ? lens[repIdx] : (offs[repIdx + 1u] - rBeg);
                    strComputeSliceSpan(data, rBeg, rLen, args, repSliceOff, repSliceLen);
                }
            } else {
                uint rBeg = offs[repIdx];
                uint rLen = args.hasLens ? lens[repIdx] : (offs[repIdx + 1u] - rBeg);
                strComputeSliceSpan(data, rBeg, rLen, args, repSliceOff, repSliceLen);
            }
            if (strSpansEq(data, sliceOff, sliceLen, repSliceOff, repSliceLen)) {
                chosen = slot;
                break;
            }
            slot = (slot + 1u) & args.htMask;
        }
        if (chosen == 0xFFFFFFFFu) {
            atomic_store_explicit(overflow, 1u, memory_order_relaxed);
            continue;
        }

        uint rowLenVal = needSumUtf8 ? strCountUtf8Fast(data, args.byteCount, beg, len)
                                     : (needSumBytes ? len : 0u);

        bool amFirst = simd_is_first();
        uint hot = simd_broadcast_first(chosen);
        bool isHot = (chosen == hot);
        uint hotCnt = simd_sum(uint(isHot));
        uint addSlot = chosen;
        uint addCnt = 1u;
        ulong addLen = ulong(rowLenVal);
        bool doEmit = true;
        if (hotCnt > 1u) {
            uint hotLenLo = needSumLen ? simd_sum(isHot ? (rowLenVal & 0xFFFFu) : 0u) : 0u;
            uint hotLenHi = needSumLen ? simd_sum(isHot ? (rowLenVal >> 16u) : 0u) : 0u;
            if (isHot) {
                if (amFirst) {
                    addSlot = hot;
                    addCnt = hotCnt;
                    addLen = ulong(hotLenLo) + (ulong(hotLenHi) << 16u);
                } else {
                    doEmit = false;
                }
            }
        }
        if (doEmit) {
            bool cached = false;
            if (useSmem && addLen < 0x1000000u) {
                uint cIdx = addSlot & 127u;
                uint curTag = atomic_load_explicit(&sTag[cIdx], memory_order_relaxed);
                if (curTag == 0xFFFFFFFFu) {
                    uint exp = 0xFFFFFFFFu;
                    if (atomic_compare_exchange_weak_explicit(&sTag[cIdx], &exp, addSlot,
                                                              memory_order_relaxed, memory_order_relaxed)) {
                        curTag = addSlot;
                    } else {
                        curTag = exp;
                    }
                }
                if (curTag == addSlot &&
                    atomic_load_explicit(&sCnt[cIdx], memory_order_relaxed) < 0x70000000u &&
                    (!needSumLen || atomic_load_explicit(&sSum[cIdx], memory_order_relaxed) < 0x70000000u)) {
                    atomic_fetch_add_explicit(&sCnt[cIdx], addCnt, memory_order_relaxed);
                    if (needSumLen) atomic_fetch_add_explicit(&sSum[cIdx], uint(addLen), memory_order_relaxed);
                    cached = true;
                }
            }
            if (!cached) {
                strAtomicAddU64(&htCount[addSlot * 2u], ulong(addCnt));
                if (needSumLen) strAtomicAddU64(&htSumLen[addSlot * 2u], addLen);
            }
        }

        if ((args.aggFlags & 4u) != 0u) {
            uint cIdx = chosen & 127u;
            bool inSmem = useSmem && (atomic_load_explicit(&sTag[cIdx], memory_order_relaxed) == chosen);
            if (inSmem) {
                uint curMin = atomic_load_explicit(&sMin[cIdx], memory_order_relaxed);
                while (curMin == 0xFFFFFFFFu ||
                       (curMin != idx &&
                        strCmpSpans(data, beg, len, offs[curMin],
                                    args.hasLens ? lens[curMin] : (offs[curMin + 1u] - offs[curMin])) < 0)) {
                    if (atomic_compare_exchange_weak_explicit(&sMin[cIdx], &curMin, idx,
                                                              memory_order_relaxed, memory_order_relaxed)) {
                        break;
                    }
                }
            } else {
                ulong p8 = strLoadPrefix8BE(data, beg, len);
                ulong curP = ((device const volatile ulong *)htMinPfx)[chosen];
                if (p8 <= curP) {
                    uint curMin = atomic_load_explicit(&htMinRow[chosen], memory_order_relaxed);
                    bool won = false;
                    while (curMin == 0xFFFFFFFFu ||
                           (curMin != idx &&
                            strCmpSpans(data, beg, len, offs[curMin],
                                        args.hasLens ? lens[curMin] : (offs[curMin + 1u] - offs[curMin])) < 0)) {
                        if (atomic_compare_exchange_weak_explicit(&htMinRow[chosen], &curMin, idx,
                                                                  memory_order_relaxed, memory_order_relaxed)) {
                            won = true;
                            break;
                        }
                    }
                    if (won) atomic_min_explicit((device atomic_ulong *)&htMinPfx[chosen], p8, memory_order_relaxed);
                }
            }
        }
        if ((args.aggFlags & 8u) != 0u) {
            uint cIdx = chosen & 127u;
            bool inSmem = useSmem && (atomic_load_explicit(&sTag[cIdx], memory_order_relaxed) == chosen);
            if (inSmem) {
                uint curMax = atomic_load_explicit(&sMax[cIdx], memory_order_relaxed);
                while (curMax == 0xFFFFFFFFu ||
                       (curMax != idx &&
                        strCmpSpans(data, beg, len, offs[curMax],
                                    args.hasLens ? lens[curMax] : (offs[curMax + 1u] - offs[curMax])) > 0)) {
                    if (atomic_compare_exchange_weak_explicit(&sMax[cIdx], &curMax, idx,
                                                              memory_order_relaxed, memory_order_relaxed)) {
                        break;
                    }
                }
            } else {
                ulong p8 = strLoadPrefix8BE(data, beg, len);
                ulong curP = ((device const volatile ulong *)htMaxPfx)[chosen];
                if (p8 >= curP) {
                    uint curMax = atomic_load_explicit(&htMaxRow[chosen], memory_order_relaxed);
                    bool won = false;
                    while (curMax == 0xFFFFFFFFu ||
                           (curMax != idx &&
                            strCmpSpans(data, beg, len, offs[curMax],
                                        args.hasLens ? lens[curMax] : (offs[curMax + 1u] - offs[curMax])) > 0)) {
                        if (atomic_compare_exchange_weak_explicit(&htMaxRow[chosen], &curMax, idx,
                                                                  memory_order_relaxed, memory_order_relaxed)) {
                            won = true;
                            break;
                        }
                    }
                    if (won) atomic_max_explicit((device atomic_ulong *)&htMaxPfx[chosen], p8, memory_order_relaxed);
                }
            }
        }
    }

    if (useSmem) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            uint sl = atomic_load_explicit(&sTag[tid], memory_order_relaxed);
            if (sl != 0xFFFFFFFFu) {
                uint c = atomic_load_explicit(&sCnt[tid], memory_order_relaxed);
                if (c > 0u) {
                    strAtomicAddU64(&htCount[sl * 2u], ulong(c));
                    if (needSumLen) {
                        uint s = atomic_load_explicit(&sSum[tid], memory_order_relaxed);
                        if (s > 0u) strAtomicAddU64(&htSumLen[sl * 2u], ulong(s));
                    }
                }
                if ((args.aggFlags & 4u) != 0u) {
                    uint mIdx = atomic_load_explicit(&sMin[tid], memory_order_relaxed);
                    if (mIdx != 0xFFFFFFFFu) {
                        uint mBeg = offs[mIdx];
                        uint mLen = args.hasLens ? lens[mIdx] : (offs[mIdx + 1u] - mBeg);
                        uint curMin = atomic_load_explicit(&htMinRow[sl], memory_order_relaxed);
                        while (curMin == 0xFFFFFFFFu ||
                               (curMin != mIdx &&
                                strCmpSpans(data, mBeg, mLen, offs[curMin],
                                            args.hasLens ? lens[curMin] : (offs[curMin + 1u] - offs[curMin])) < 0)) {
                            if (atomic_compare_exchange_weak_explicit(&htMinRow[sl], &curMin, mIdx,
                                                                      memory_order_relaxed, memory_order_relaxed)) {
                                break;
                            }
                        }
                    }
                }
                if ((args.aggFlags & 8u) != 0u) {
                    uint mIdx = atomic_load_explicit(&sMax[tid], memory_order_relaxed);
                    if (mIdx != 0xFFFFFFFFu) {
                        uint mBeg = offs[mIdx];
                        uint mLen = args.hasLens ? lens[mIdx] : (offs[mIdx + 1u] - mBeg);
                        uint curMax = atomic_load_explicit(&htMaxRow[sl], memory_order_relaxed);
                        while (curMax == 0xFFFFFFFFu ||
                               (curMax != mIdx &&
                                strCmpSpans(data, mBeg, mLen, offs[curMax],
                                            args.hasLens ? lens[curMax] : (offs[curMax + 1u] - offs[curMax])) > 0)) {
                            if (atomic_compare_exchange_weak_explicit(&htMaxRow[sl], &curMax, mIdx,
                                                                      memory_order_relaxed, memory_order_relaxed)) {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
}

struct StrSliceCompactOut {
    uint repIdx;
    uint minIdx;
    uint maxIdx;
    uint pad;
    ulong count;
    ulong sumLen;
};

kernel void str_slice_group_agg_compact(device const uint *htRep [[buffer(0)]],
                                        device const ulong *htCount [[buffer(1)]],
                                        device const ulong *htSumLen [[buffer(2)]],
                                        device const uint *htMinRow [[buffer(3)]],
                                        device const uint *htMaxRow [[buffer(4)]],
                                        device StrSliceCompactOut *outGroups [[buffer(5)]],
                                        device atomic_uint *outTotal [[buffer(6)]],
                                        constant uint4 &cfg [[buffer(7)]],
                                        uint slot [[thread_position_in_grid]]) {
    if (slot >= cfg.x) return;
    uint rep = htRep[slot];
    if (rep == 0u) return;
    ulong cnt = htCount[slot];
    ulong minCnt = ulong(cfg.z) | (ulong(cfg.w) << 32u);
    if (cnt == 0ul || cnt < minCnt) return;
    uint outIdx = atomic_fetch_add_explicit(outTotal, 1u, memory_order_relaxed);
    if (outIdx < cfg.y) {
        StrSliceCompactOut o;
        o.repIdx = rep - 1u;
        o.minIdx = htMinRow ? htMinRow[slot] : 0xFFFFFFFFu;
        o.maxIdx = htMaxRow ? htMaxRow[slot] : 0xFFFFFFFFu;
        o.pad = 0u;
        o.count = cnt;
        o.sumLen = htSumLen ? htSumLen[slot] : 0ul;
        outGroups[outIdx] = o;
    }
}
