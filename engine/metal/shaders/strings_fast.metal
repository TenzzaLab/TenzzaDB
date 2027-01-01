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

// ============================================================================
// Dynamic Text 2-Pass Slice Kernels (TRIM/LTRIM/RTRIM, SPLIT_PART/EXTRACT,
// PARSE_PATH[_LIST_OP], ARRAY_SLICE/EXTRACT_STR)
// ============================================================================
struct StrTextSliceCfg {
    uint rows;
    uint op;
    uint subArg;
    uint hasFilter;
    uint hasS1;
    uint hasI1;
    uint hasI2;
    uint pad;
    StrTextColDesc s0;
    StrTextColDesc s1;
    StrTextNumDesc i1;
    StrTextNumDesc i2;
};

kernel void str_text_slice_pass1(device const ulong *filterBits [[buffer(0)]],
                                 device ulong *sizesOut [[buffer(1)]],
                                 device uint *relOffsOut [[buffer(2)]],
                                 device uint *outValidU32 [[buffer(3)]],
                                 device atomic_uint *anyNullFlag [[buffer(4)]],
                                 constant StrTextSliceCfg &cfg [[buffer(5)]],
                                 uint r [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (r == 0u) sizesOut[cfg.rows] = 0ul;
    bool inRange = (r < cfg.rows);
    bool act = inRange && (!cfg.hasFilter || stxtBit(filterBits, r));
    bool valid = false;
    uint relOff = 0u, outLen = 0u;
    if (act) {
        device const uchar *sp = nullptr; device const uchar *s1p = nullptr;
        uint sl = 0u, s1l = 0u;
        long v1 = 0l, v2 = 0l; bool h1 = false, h2 = false;
        bool sOk = stxtReadStr(cfg.s0, r, sp, sl);
        if (cfg.op == 3u) {
            bool dOk = stxtReadStr(cfg.s1, r, s1p, s1l);
            bool iOk = stxtReadInt(cfg.i1, r, v1, h1);
            if (cfg.subArg != 0u || (sOk && dOk && iOk)) {
                valid = true;
                if (sOk && iOk) {
                    if (!dOk) { if (!h1 && (v1 == 1l || v1 == -1l)) { relOff = 0u; outLen = sl; } }
                    else (void)stxtExtractSplitToken(sp, sl, false, s1p, s1l, v1, h1, relOff, outLen);
                }
            }
        } else if (cfg.op == 4u) {
            if (sOk && stxtReadInt(cfg.i1, r, v1, h1)) {
                bool dOk = stxtReadStr(cfg.s1, r, s1p, s1l);
                valid = stxtExtractSplitToken(sp, sl, !dOk, s1p, s1l, v1, h1, relOff, outLen);
            }
        } else if (sOk && (!cfg.hasS1 || stxtReadStr(cfg.s1, r, s1p, s1l)) &&
                   (!cfg.hasI1 || stxtReadInt(cfg.i1, r, v1, h1)) &&
                   (!cfg.hasI2 || stxtReadInt(cfg.i2, r, v2, h2))) {
            if (cfg.op <= 2u) {
                bool doL = (cfg.op != 2u), doR = (cfg.op != 1u);
                if (!cfg.hasS1) {
                    uint l = 0u, e = sl;
                    if (doL) while (l < e) { uint adv = strMatchUtf8ZsLeft(sp + l, e - l); if (!adv) break; l += adv; }
                    if (doR) while (e > l) { uint dec = strMatchUtf8ZsRight(sp + l, e - l); if (!dec) break; e -= dec; }
                    relOff = l; outLen = e - l;
                } else if (s1l == 0u || sl == 0u) {
                    relOff = 0u; outLen = sl;
                } else {
                    uint b = 0u, e = sl;
                    if (doL) {
                        while (b < e) {
                            uint st = 1u; uint cp = stxtDecodeUtf8Loose(sp, b, e, st);
                            bool hit = false;
                            for (uint i = 0u; i < s1l; ) { uint cs = 1u; if (stxtDecodeUtf8Loose(s1p, i, s1l, cs) == cp) { hit = true; break; } i += cs; }
                            if (!hit) break;
                            b += st;
                        }
                    }
                    if (doR) {
                        uint lk = b, p = b;
                        while (p < e) {
                            uint st = 1u; uint cp = stxtDecodeUtf8Loose(sp, p, e, st);
                            bool hit = false;
                            for (uint i = 0u; i < s1l; ) { uint cs = 1u; if (stxtDecodeUtf8Loose(s1p, i, s1l, cs) == cp) { hit = true; break; } i += cs; }
                            p += st;
                            if (!hit) lk = p;
                        }
                        e = lk;
                    }
                    relOff = b; outLen = e - b;
                }
                valid = true;
            } else if (cfg.op == 5u) {
                uint pop = cfg.subArg & 3u, sk = (cfg.subArg >> 2u) & 3u;
                valid = true;
                if (sl > 0u) {
                    if (pop == 0u) {
                        if (stxtIsPathSep(sp[0], sk)) outLen = 1u;
                        else for (uint i = 0u; i < sl; ++i) if (stxtIsPathSep(sp[i], sk)) { outLen = i; break; }
                    } else {
                        uint lastS = 0xFFFFFFFFu;
                        for (uint i = sl; i > 0u; --i) if (stxtIsPathSep(sp[i - 1u], sk)) { lastS = i - 1u; break; }
                        if (pop == 1u) { if (lastS != 0xFFFFFFFFu) outLen = (lastS == 0u && sl == 1u) ? 1u : lastS; }
                        else {
                            uint fs = (lastS == 0xFFFFFFFFu) ? 0u : (lastS + 1u);
                            uint fl = sl - fs;
                            if (pop == 3u) for (uint i = fl; i > 0u; --i) if (sp[fs + i - 1u] == uchar('.')) { fl = i - 1u; break; }
                            relOff = fs; outLen = fl;
                        }
                    }
                }
            } else if (cfg.op == 6u) {
                uint opK = cfg.subArg & 3u, sk = (cfg.subArg >> 2u) & 3u;
                if (!(opK == 1u && h1)) {
                    valid = stxtExtractPathPart(sp, sl, sk, (opK == 2u) ? 1l : ((opK == 3u) ? -1l : v1), relOff, outLen);
                }
            } else {
                valid = true;
                if (sl > 0u) {
                    uint ncp = 0u;
                    for (uint i = 0u; i < sl; ++i) if ((sp[i] & 0xC0u) != 0x80u) ++ncp;
                    long L = long(ncp);
                    if (cfg.op == 8u) {
                        if (!h1 && v1 != 0l) {
                            long tgt = (v1 > 0l) ? (v1 <= L ? v1 - 1l : -1l) : (v1 >= -L ? L + v1 : -1l);
                            if (tgt >= 0l && tgt < L) {
                                for (uint i = 0u, cur = 0u; i < sl; ++i) if ((sp[i] & 0xC0u) != 0x80u) {
                                    if (cur++ == uint(tgt)) {
                                        uint e = i + 1u; while (e < sl && (sp[e] & 0xC0u) == 0x80u) ++e;
                                        relOff = i; outLen = e - i; break;
                                    }
                                }
                            }
                        }
                    } else {
                        long bv = h1 ? 9223372036854775807l : v1;
                        long ev = h2 ? 9223372036854775807l : v2;
                        long b = (cfg.subArg & 1u) ? 1l : ((bv < -L || bv == 0l) ? 1l : ((bv < 0l) ? (L + bv + 1l) : bv));
                        long e = (cfg.subArg & 2u) ? L : ((ev < -L) ? 0l : ((ev < 0l) ? (L + ev + 1l) : min(ev, L)));
                        if (b <= e && b <= L && e >= 1l) {
                            uint sb = sl, eb = sl;
                            for (uint i = 0u, cur = 0u; i < sl; ++i) if ((sp[i] & 0xC0u) != 0x80u) {
                                if (cur == uint(b - 1l)) sb = i;
                                if (cur == uint(e)) { eb = i; break; }
                                ++cur;
                            }
                            if (sb < eb) { relOff = sb; outLen = eb - sb; }
                        }
                    }
                }
            }
        }
    }
    if (inRange) {
        relOffsOut[r] = relOff;
        sizesOut[r] = valid ? ulong(outLen) : 0ul;
    }
    uint halfMask = uint(simd_vote::vote_t(simd_ballot(valid)));
    uint nullMask = uint(simd_vote::vote_t(simd_ballot(inRange && !valid)));
    if (lane == 0u) {
        outValidU32[r >> 5u] = halfMask;
        if (nullMask != 0u) atomic_store_explicit(&anyNullFlag[0], 1u, memory_order_relaxed);
    }
}

kernel void str_text_slice_pass2(device const ulong *starts [[buffer(0)]],
                                 device const uint *lens [[buffer(1)]],
                                 device const uint *relOffs [[buffer(2)]],
                                 device uchar *outChars [[buffer(3)]],
                                 constant StrTextSliceCfg &cfg [[buffer(4)]],
                                 uint r [[thread_position_in_grid]]) {
    if (r >= cfg.rows) return;
    uint len = lens[r];
    if (len == 0u) return;
    device const uchar *sp = nullptr; uint sl = 0u;
    if (!stxtReadStr(cfg.s0, r, sp, sl)) return;
    uint rel = relOffs[r];
    device uchar *dp = outChars + starts[r];
    for (uint i = 0u; i < len; ++i) dp[i] = sp[rel + i];
}

// ============================================================================
// Dynamic Temporal, Math-Ext & Cast-Ext Metal Compute Shaders
// (metal_string_dyn_fmt_temp.mm -> Metal GPU; Howard Hinnant Gregorian + SoftF64 + MetalI128)
// ============================================================================
struct StrFtTemporalCfg {
    uint rows;
    uint mode;
    uint p0;
    uint p1;
    uint p2;
    uint hasFilter;
    uint hasIn1;
    uint hasIn2;
    StrTextNumDesc in0;
    StrTextNumDesc in1;
    StrTextNumDesc in2;
    uint outDtype;
    uint pad;
};

struct StrFtMathCastCfg {
    uint rows;
    uint mode;
    uint subop;
    uint p0;
    int p1;
    uint p2;
    uint hasFilter;
    uint hasIn1;
    uint outDtype;
    uint pad;
    StrTextNumDesc in0;
    StrTextNumDesc in1;
};

struct SftCivilDate { long year; int month; int day; };
struct SftTsComp { long year; int month; int day; int hour; int minute; int second; int microsecond; };
struct SftIvFields { int months; int days; long micros; };

inline long sftFloorDiv(long a, long b) { long q = a / b; if (a < 0l && (a % b) != 0l) --q; return q; }
inline long sftFloorMod(long a, long b) { long r = a % b; if (r < 0l) r += b; return r; }
inline bool sftTsFinite(long ts) { return ts != kSftI64Max && ts != -kSftI64Max && ts != kSftI64Min; }
inline bool sftDateFinite(int d) { return d != 2147483647 && d != -2147483647 && d != (-2147483647 - 1); }

inline bool sftCheckedAddI64(long a, long b, thread long &out) {
    if ((b > 0l && a > kSftI64Max - b) || (b < 0l && a < kSftI64Min - b)) return false;
    out = as_type<long>(as_type<ulong>(a) + as_type<ulong>(b)); return true;
}
inline bool sftCheckedMulI64(long a, long b, thread long &out) {
    bool ovf = false;
    MetalI128 p = i128_mul(i128_from_i64(a), i128_from_i64(b), ovf);
    if (ovf || p.hi != (as_type<long>(p.lo) >> 63)) return false;
    out = as_type<long>(p.lo); return true;
}
inline bool sftIsLeap(long y) { return ((y % 4l) == 0l && (y % 100l) != 0l) || ((y % 400l) == 0l); }
inline int sftDaysInMonth(long y, int m) {
    if (m == 2) return sftIsLeap(y) ? 29 : 28;
    return (m == 4 || m == 6 || m == 9 || m == 11) ? 30 : ((m >= 1 && m <= 12) ? 31 : 0);
}
inline SftCivilDate sftCivilFromDays(long days) {
    long z = days + 719468l;
    long era = (z >= 0l ? z : z - 146096l) / 146097l;
    ulong doe = ulong(z - era * 146097l);
    ulong yoe = (doe - doe / 1460ul + doe / 36524ul - doe / 146096ul) / 365ul;
    long y = long(yoe) + era * 400l;
    ulong doy = doe - (365ul * yoe + yoe / 4ul - yoe / 100ul);
    ulong mp = (5ul * doy + 2ul) / 153ul;
    ulong d = doy - (153ul * mp + 2ul) / 5ul + 1ul;
    ulong m = mp < 10ul ? (mp + 3ul) : (mp - 9ul);
    return SftCivilDate{y + (m <= 2ul ? 1l : 0l), int(m), int(d)};
}
inline long sftDaysFromCivil(long y, int m, int d) {
    y -= (m <= 2) ? 1l : 0l;
    long era = (y >= 0l ? y : y - 399l) / 400l;
    ulong yoe = ulong(y - era * 400l);
    ulong mp = ulong(m > 2 ? (m - 3) : (m + 9));
    ulong doy = (153ul * mp + 2ul) / 5ul + ulong(d) - 1ul;
    ulong doe = yoe * 365ul + yoe / 4ul - yoe / 100ul + doy;
    return era * 146097l + long(doe) - 719468l;
}
inline SftTsComp sftTsToComp(long ts) {
    long days = sftFloorDiv(ts, kSftUsPerDay);
    long rem = sftFloorMod(ts, kSftUsPerDay);
    SftCivilDate c = sftCivilFromDays(days);
    int h = int(rem / kSftUsPerHour); rem %= kSftUsPerHour;
    int mi = int(rem / kSftUsPerMin); rem %= kSftUsPerMin;
    int s = int(rem / kSftUsPerSec); int us = int(rem % kSftUsPerSec);
    return SftTsComp{c.year, c.month, c.day, h, mi, s, us};
}
inline MetalI128 sftPackInterval(int months, int days, long micros) {
    long bdays = long(days) + 2147483648l;
    return MetalI128{as_type<ulong>(micros) ^ (1ul << 63u), long(months) * 4294967296l + bdays};
}
inline bool sftAddMonthsDate(int d, long months, thread int &outDays) {
    if (!sftDateFinite(d)) { outDays = d; return true; }
    SftCivilDate c = sftCivilFromDays(long(d));
    long totM = 0l;
    if (!sftCheckedAddI64(long(c.month - 1), months, totM)) return false;
    long yDelta = sftFloorDiv(totM, 12l);
    int nMo = int(sftFloorMod(totM, 12l)) + 1;
    long nYr = 0l;
    if (!sftCheckedAddI64(c.year, yDelta, nYr) || nYr < -5877641l || nYr > 5881580l) return false;
    int maxD = sftDaysInMonth(nYr, nMo);
    long nd = sftDaysFromCivil(nYr, nMo, (c.day > maxD) ? maxD : c.day);
    if (nd < -2147483646l || nd > 2147483646l) return false;
    outDays = int(nd); return true;
}
inline bool sftAddMonthsTs(long ts, long months, thread long &outUs) {
    if (!sftTsFinite(ts)) { outUs = ts; return true; }
    long days = sftFloorDiv(ts, kSftUsPerDay);
    if (days < (kSftI64Min / kSftUsPerDay)) return false;
    long tod = sftFloorMod(ts, kSftUsPerDay);
    int nd = 0;
    if (!sftAddMonthsDate(int(days), months, nd)) return false;
    long baseUs = 0l, totUs = 0l;
    if (!sftCheckedMulI64(long(nd), kSftUsPerDay, baseUs) || !sftCheckedAddI64(baseUs, tod, totUs) ||
        totUs >= kSftI64Max || totUs <= -kSftI64Max) return false;
    outUs = totUs; return true;
}
inline bool sftComputeAge(long ts1, long ts2, thread SftIvFields &out) {
    if (!sftTsFinite(ts1) || !sftTsFinite(ts2)) return false;
    SftTsComp c1 = sftTsToComp(ts1), c2 = sftTsToComp(ts2);
    bool neg = (ts1 < ts2);
    long yd = c1.year - c2.year;
    int mod = c1.month - c2.month, dd = c1.day - c2.day, hd = c1.hour - c2.hour;
    int mid = c1.minute - c2.minute, sd = c1.second - c2.second, ud = c1.microsecond - c2.microsecond;
    if (neg) { yd = -yd; mod = -mod; dd = -dd; hd = -hd; mid = -mid; sd = -sd; ud = -ud; }
    while (ud < 0) { ud += 1000000; --sd; }
    while (sd < 0) { sd += 60; --mid; }
    while (mid < 0) { mid += 60; --hd; }
    while (hd < 0) { hd += 24; --dd; }
    while (dd < 0) { dd += neg ? sftDaysInMonth(c1.year, c1.month) : sftDaysInMonth(c2.year, c2.month); --mod; }
    while (mod < 0) { mod += 12; --yd; }
    if (neg) { yd = -yd; mod = -mod; dd = -dd; hd = -hd; mid = -mid; sd = -sd; ud = -ud; }
    out.months = int(yd * 12l + long(mod)); out.days = dd;
    out.micros = long(hd) * kSftUsPerHour + long(mid) * kSftUsPerMin + long(sd) * kSftUsPerSec + long(ud);
    return true;
}
inline long sftConvertTsResToUs(long raw, uint resKind) {
    if (!sftTsFinite(raw)) return raw;
    if (resKind == 1u) return raw * 1000000l;
    if (resKind == 2u) return raw * 1000l;
    if (resKind == 3u) return sftFloorDiv(raw, 1000l);
    return raw;
}
inline bool sftEvalExtractTsRes(long raw, uint resKind, uint unit, thread long &i64Out, thread ulong &f64Bits) {
    i64Out = 0l; f64Bits = 0ul;
    if (!sftTsFinite(raw)) return false;
    if (unit == 18u) {
        if (resKind == 1u) f64Bits = f64_from_i64(raw).bits;
        else if (resKind == 2u) f64Bits = f64_div(f64_from_i64(raw), SoftF64{0x408f400000000000ul}).bits;
        else if (resKind == 3u) f64Bits = f64_div(f64_from_i64(sftFloorDiv(raw, 1000l)), SoftF64{0x412e848000000000ul}).bits;
        else f64Bits = f64_div(f64_from_i64(raw), SoftF64{0x412e848000000000ul}).bits;
        return true;
    }
    long tsUs = sftConvertTsResToUs(raw, resKind);
    if (unit == 19u) { i64Out = sftFloorDiv(tsUs, 1000l); return true; }
    if (unit == 20u) { i64Out = tsUs; return true; }
    if (unit == 21u) { i64Out = (resKind == 3u) ? raw : (tsUs * 1000l); return true; }
    SftTsComp c = sftTsToComp(tsUs);
    long days = sftFloorDiv(tsUs, kSftUsPerDay);
    long mon = days - sftFloorMod(days + 3l, 7l);
    switch (unit) {
        case 1u: i64Out = c.year; break;
        case 2u: i64Out = long(c.month); break;
        case 3u: i64Out = long(c.day); break;
        case 4u: i64Out = c.year / 10l; break;
        case 5u: i64Out = (c.year > 0l) ? ((c.year - 1l) / 100l + 1l) : ((c.year / 100l) - 1l); break;
        case 6u: i64Out = (c.year > 0l) ? ((c.year - 1l) / 1000l + 1l) : ((c.year / 1000l) - 1l); break;
        case 7u: i64Out = long((c.month - 1) / 3 + 1); break;
        case 8u: i64Out = sftFloorMod(days + 4l, 7l); break;
        case 9u: i64Out = sftFloorMod(days + 3l, 7l) + 1l; break;
        case 10u: i64Out = days - sftDaysFromCivil(c.year, 1, 1) + 1l; break;
        case 11u: { long th = mon + 3l; long iy = sftCivilFromDays(th).year; i64Out = (th - sftDaysFromCivil(iy, 1, 1)) / 7l + 1l; break; }
        case 12u: i64Out = sftCivilFromDays(mon + 3l).year; break;
        case 13u: i64Out = long(c.hour); break;
        case 14u: i64Out = long(c.minute); break;
        case 15u: i64Out = long(c.second); break;
        case 16u: i64Out = long(c.second) * 1000l + long(c.microsecond / 1000); break;
        case 17u: i64Out = long(c.second) * 1000000l + long(c.microsecond); break;
        default: break;
    }
    return true;
}
inline long sftEvalDateDiffTsUs(long ts1Us, long ts2Us, uint unit, uint isSub) {
    if (unit >= 5u && unit <= 10u) {
        const long divs[6] = {kSftUsPerDay, kSftUsPerHour, kSftUsPerMin, kSftUsPerSec, 1000l, 1l};
        long d = divs[unit - 5u];
        return (isSub != 0u) ? ((ts2Us - ts1Us) / d) : (sftFloorDiv(ts2Us, d) - sftFloorDiv(ts1Us, d));
    }
    if (unit == 4u) {
        return (isSub != 0u) ? ((ts2Us - ts1Us) / (7l * kSftUsPerDay))
                             : ((sftFloorDiv(ts2Us, kSftUsPerDay) - sftFloorDiv(ts1Us, kSftUsPerDay)) / 7l);
    }
    if (isSub == 0u) {
        SftTsComp c1 = sftTsToComp(ts1Us), c2 = sftTsToComp(ts2Us);
        if (unit == 1u) return c2.year - c1.year;
        if (unit == 2u) return (c2.year - c1.year) * 12l + long(c2.month - c1.month);
        if (unit == 3u) return (c2.year - c1.year) * 4l + long((c2.month - 1) / 3 - (c1.month - 1) / 3);
        return 0l;
    }
    bool swapped = false;
    if (ts1Us > ts2Us) { long t = ts1Us; ts1Us = ts2Us; ts2Us = t; swapped = true; }
    SftTsComp c2 = sftTsToComp(ts2Us);
    int endDays = sftDaysInMonth(c2.year, c2.month);
    if (endDays == c2.day) {
        SftTsComp c1 = sftTsToComp(ts1Us);
        long sT = long(c1.hour) * kSftUsPerHour + long(c1.minute) * kSftUsPerMin + long(c1.second) * kSftUsPerSec + long(c1.microsecond);
        long eT = long(c2.hour) * kSftUsPerHour + long(c2.minute) * kSftUsPerMin + long(c2.second) * kSftUsPerSec + long(c2.microsecond);
        if (c1.day > endDays || (c1.day == endDays && sT < eT)) {
            ts1Us = sftDaysFromCivil(c1.year, c1.month, endDays) * kSftUsPerDay + sT;
        }
    }
    SftIvFields age{};
    long am = sftComputeAge(ts2Us, ts1Us, age) ? (swapped ? -long(age.months) : long(age.months)) : 0l;
    return (unit == 1u) ? (am / 12l) : ((unit == 2u) ? am : ((unit == 3u) ? (am / 3l) : 0l));
}

kernel void str_ft_temporal_eval(device const ulong *filterBits [[buffer(0)]],
                                 device uchar *outData [[buffer(1)]],
                                 device uint *outValidU32 [[buffer(2)]],
                                 device atomic_uint *anyNullFlag [[buffer(3)]],
                                 device atomic_uint *errCode [[buffer(4)]],
                                 constant StrFtTemporalCfg &cfg [[buffer(5)]],
                                 uint r [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    bool inRange = (r < cfg.rows);
    bool act = inRange && (!cfg.hasFilter || stxtBit(filterBits, r));
    bool ok = false;
    uint s0 = 0u, s1 = 0u, s2 = 0u;
    bool ok0 = act && stxtResolveNum(cfg.in0, r, s0);
    bool ok1 = act && (!cfg.hasIn1 || stxtResolveNum(cfg.in1, r, s1));
    bool ok2 = act && (cfg.hasIn2 && stxtResolveNum(cfg.in2, r, s2));
    if (ok0 && ok1) {
        if (cfg.mode == 0u) {
            long mo = 0l, da = 0l, mi = 0l;
            sftUnpackInterval(((device const MetalI128 *)cfg.in0.data)[s0], mo, da, mi);
            if (cfg.p0 == 1u) {
                long yrs = mo / 12l;
                long sec = (365l * yrs + 30l * (mo % 12l) + da) * 86400l + yrs * 21600l;
                SoftF64 ev = f64_add(f64_from_i64(sec), f64_div(f64_from_i64(mi), SoftF64{0x412e848000000000ul}));
                ((device ulong *)outData)[r] = ev.bits; ok = true;
            } else if (cfg.p0 == 2u) {
                long mm = 0l, md = 0l, tot = mi / 1000l;
                if (!sftCheckedMulI64(mo, 2592000000l, mm) || !sftCheckedMulI64(da, 86400000l, md) ||
                    !sftCheckedAddI64(tot, mm, tot) || !sftCheckedAddI64(tot, md, tot))
                    atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
                else { ((device long *)outData)[r] = tot; ok = true; }
            } else {
                long um = 0l, ud = 0l, tot = mi;
                if (!sftCheckedMulI64(mo, 2592000000000l, um) || !sftCheckedMulI64(da, kSftUsPerDay, ud) ||
                    !sftCheckedAddI64(tot, um, tot) || !sftCheckedAddI64(tot, ud, tot) ||
                    (cfg.p0 == 4u && !sftCheckedMulI64(tot, 1000l, tot)))
                    atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
                else { ((device long *)outData)[r] = tot; ok = true; }
            }
        } else if (cfg.mode == 1u) {
            long dUs = ((device const long *)cfg.in0.data)[s0];
            ((device MetalI128 *)outData)[r] = MetalI128{as_type<ulong>(dUs % kSftUsPerDay) ^ (1ul << 63u),
                                                         (dUs / kSftUsPerDay) + 2147483648l};
            ok = true;
        } else if (cfg.mode == 2u) {
            SftIvFields age{};
            if (sftComputeAge(((device const long *)cfg.in0.data)[s0], ((device const long *)cfg.in1.data)[s1], age)) {
                ((device MetalI128 *)outData)[r] = sftPackInterval(age.months, age.days, age.micros);
                ok = true;
            }
        } else if (cfg.mode == 3u) {
            long ns = sftLoadI64(cfg.in0, s0);
            if (ns == kSftI64Max || ns == -kSftI64Max) atomic_store_explicit(&errCode[0], 7u, memory_order_relaxed);
            else { ((device long *)outData)[r] = ns; ok = true; }
        } else if (cfg.mode == 4u) {
            bool isSubF = (cfg.p0 & 1u) != 0u, onlyMd = (cfg.p0 & 2u) != 0u, onlyUs = (cfg.p0 & 4u) != 0u;
            bool preUsNeg = (cfg.p0 & 8u) != 0u, postUsPos = (cfg.p0 & 16u) != 0u;
            long mo = 0l, da = 0l, mi = 0l;
            sftUnpackInterval(((device const MetalI128 *)cfg.in1.data)[s1], mo, da, mi);
            long sgn = isSubF ? -1l : 1l;
            bool negFirst = (sgn < 0l ? (mo > 0l || da > 0l || mi > 0l) : (mo < 0l || da < 0l || mi < 0l));
            long tsUs = 0l; bool bad = false;
            if (cfg.p1 != 0u) {
                int dv = ((device const int *)cfg.in0.data)[s0];
                if (dv == 2147483647) tsUs = kSftI64Max;
                else if (dv == -2147483647 || dv == (-2147483647 - 1)) tsUs = -kSftI64Max;
                else if (!sftCheckedMulI64(long(dv), kSftUsPerDay, tsUs) || tsUs >= kSftI64Max || tsUs <= -kSftI64Max) bad = true;
            } else {
                tsUs = ((onlyUs || postUsPos) && mo == 0l && da == 0l && ok2)
                     ? ((device const long *)cfg.in2.data)[s2] : ((device const long *)cfg.in0.data)[s0];
            }
            if (bad) atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
            else {
                long effMo = (onlyUs || preUsNeg || postUsPos) ? 0l : mo;
                long effDa = (onlyUs || preUsNeg || postUsPos) ? 0l : da;
                long effMi = onlyMd ? 0l : (preUsNeg ? (negFirst ? mi : 0l) : (postUsPos ? (negFirst ? 0l : mi) : mi));
                long outUs = tsUs;
                if (sftTsFinite(tsUs)) {
                    long tmpUs = tsUs;
                    if (effMo != 0l && !sftAddMonthsTs(tsUs, sgn * effMo, tmpUs)) bad = true;
                    if (!bad) {
                        bool o1 = false, o2 = false;
                        MetalI128 dPart = i128_mul(i128_from_i64(effDa), i128_from_i64(kSftUsPerDay), o1);
                        MetalI128 totD = i128_add(dPart, i128_from_i64(effMi), o2);
                        if (sgn < 0l) totD = i128_neg(totD);
                        bool o3 = false;
                        MetalI128 s128 = i128_add(i128_from_i64(tmpUs), totD, o3);
                        if (o1 || o2 || o3 || s128.hi != (as_type<long>(s128.lo) >> 63)) bad = true;
                        else {
                            long sv = as_type<long>(s128.lo);
                            if (sv >= kSftI64Max || sv <= -kSftI64Max) bad = true;
                            else outUs = sv;
                        }
                    }
                }
                if (bad) atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
                else {
                    ok = true;
                    if (cfg.p2 != 0u) ((device int *)outData)[r] = (outUs == kSftI64Max) ? 2147483647 : ((outUs == -kSftI64Max) ? -2147483647 : int(sftFloorDiv(outUs, kSftUsPerDay)));
                    else ((device long *)outData)[r] = outUs;
                }
            }
        } else if (cfg.mode == 5u) {
            long t = ((device const long *)cfg.in0.data)[s0];
            ok = true;
            if (cfg.p0 == 6u) ((device ulong *)outData)[r] = f64_div(f64_from_i64(t), SoftF64{0x412e848000000000ul}).bits;
            else {
                long rm = t % kSftUsPerMin;
                ((device long *)outData)[r] = (cfg.p0 == 1u) ? (t / kSftUsPerHour)
                    : ((cfg.p0 == 2u) ? ((t / kSftUsPerMin) % 60l)
                    : ((cfg.p0 == 3u) ? (rm / kSftUsPerSec) : ((cfg.p0 == 4u) ? (rm / 1000l) : ((cfg.p0 == 5u) ? rm : 0l))));
            }
        } else if (cfg.mode == 6u) {
            long iv = 0l; ulong fv = 0ul;
            if (sftEvalExtractTsRes(((device const long *)cfg.in0.data)[s0], cfg.p1, cfg.p0, iv, fv)) {
                ok = true;
                if (cfg.p0 == 18u) ((device ulong *)outData)[r] = fv;
                else ((device long *)outData)[r] = iv;
            }
        } else if (cfg.mode == 7u) {
            long t1 = ((device const long *)cfg.in0.data)[s0], t2 = ((device const long *)cfg.in1.data)[s1];
            const long td[5] = {kSftUsPerHour, kSftUsPerMin, kSftUsPerSec, 1000l, 1l};
            long d = (cfg.p0 >= 1u && cfg.p0 <= 5u) ? td[cfg.p0 - 1u] : 1l;
            ((device long *)outData)[r] = (cfg.p1 != 0u) ? ((t2 - t1) / d) : ((t2 / d) - (t1 / d));
            ok = true;
        } else if (cfg.mode == 8u) {
            long u1 = sftConvertTsResToUs(((device const long *)cfg.in0.data)[s0], cfg.p2 & 3u);
            long u2 = sftConvertTsResToUs(((device const long *)cfg.in1.data)[s1], (cfg.p2 >> 2u) & 3u);
            if (sftTsFinite(u1) && sftTsFinite(u2)) {
                ((device long *)outData)[r] = sftEvalDateDiffTsUs(u1, u2, cfg.p0, cfg.p1);
                ok = true;
            }
        } else if (cfg.mode == 9u) {
            long tsUs = 0l;
            if (cfg.p2 != 0u) {
                int d = ((device const int *)cfg.in0.data)[s0];
                tsUs = (d == 2147483647) ? kSftI64Max : ((d == -2147483647 || d == (-2147483647 - 1)) ? -kSftI64Max : long(d) * kSftUsPerDay);
            } else tsUs = ((device const long *)cfg.in0.data)[s0];
            long sgn = (cfg.p1 != 0u) ? -1l : 1l; long outUs = tsUs; bool bad = false;
            if (sftTsFinite(tsUs)) {
                long n = (cfg.in1.dtype == 2u) ? long(((device const int *)cfg.in1.data)[s1]) : ((device const long *)cfg.in1.data)[s1];
                if (cfg.p0 >= 1u && cfg.p0 <= 3u) {
                    long mult = (cfg.p0 == 1u) ? 12l : ((cfg.p0 == 3u) ? 3l : 1l);
                    long totMo = 0l;
                    if (!sftCheckedMulI64(n, mult, totMo) || (sgn < 0l && totMo == kSftI64Min) ||
                        !sftAddMonthsTs(tsUs, sgn * totMo, outUs)) bad = true;
                } else {
                    const long km[7] = {7l * kSftUsPerDay, kSftUsPerDay, kSftUsPerHour, kSftUsPerMin, kSftUsPerSec, 1000l, 1l};
                    long mult = (cfg.p0 >= 4u && cfg.p0 <= 10u) ? km[cfg.p0 - 4u] : 1l;
                    long dUs = 0l;
                    if (!sftCheckedMulI64(n, mult, dUs)) bad = true;
                    else {
                        bool o1 = false;
                        MetalI128 d128 = (sgn < 0l) ? i128_neg(i128_from_i64(dUs)) : i128_from_i64(dUs);
                        MetalI128 s128 = i128_add(i128_from_i64(tsUs), d128, o1);
                        if (o1 || s128.hi != (as_type<long>(s128.lo) >> 63)) bad = true;
                        else { long sv = as_type<long>(s128.lo); if (sv >= kSftI64Max || sv <= -kSftI64Max) bad = true; else outUs = sv; }
                    }
                }
            }
            if (bad) atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
            else { ((device long *)outData)[r] = outUs; ok = true; }
        }
    }
    uint halfMask = uint(simd_vote::vote_t(simd_ballot(ok)));
    uint nullMask = uint(simd_vote::vote_t(simd_ballot(inRange && !ok)));
    if (lane == 0u) {
        outValidU32[r >> 5u] = halfMask;
        if (nullMask != 0u) atomic_store_explicit(&anyNullFlag[0], 1u, memory_order_relaxed);
    }
}

inline long sftGcdI64(long a, long b, thread bool &ovf) {
    if ((a == kSftI64Min && b == -1l) || (a == -1l && b == kSftI64Min)) return 1l;
    while (true) {
        if (a == 0l) { if (b == kSftI64Min) { ovf = true; return 0l; } return b < 0l ? -b : b; }
        b %= a;
        if (b == 0l) { if (a == kSftI64Min) { ovf = true; return 0l; } return a < 0l ? -a : a; }
        a %= b;
    }
}

inline MetalI128 sftDecRoundI128(MetalI128 x, uint sc, int p1, uint subop) {
    if (subop == 20u && sc > 0u) {
        MetalI128 p10 = kVmPow10I128[sc];
        return (x.hi < 0l) ? i128_sub(i128_div(i128_add(x, i128_from_i64(1l)), p10), i128_from_i64(1l)) : i128_div(x, p10);
    }
    if (subop == 21u && sc > 0u) {
        MetalI128 p10 = kVmPow10I128[sc];
        return (x.hi < 0l || (x.hi == 0l && x.lo == 0ul)) ? i128_div(x, p10) : i128_add(i128_div(i128_sub(x, i128_from_i64(1l)), p10), i128_from_i64(1l));
    }
    if (subop == 22u && sc > 0u) return i128_div(x, kVmPow10I128[sc]);
    if (subop == 23u) {
        if (p1 < 0) {
            int sd = -p1 + int(sc);
            if (sd > 38) return i128_from_i64(0l);
            MetalI128 dp = kVmPow10I128[sd], mp = kVmPow10I128[-p1], half = i128_div(dp, i128_from_i64(2l));
            MetalI128 adj = (x.hi < 0l) ? i128_sub(x, half) : i128_add(x, half);
            return i128_mul(i128_div(adj, dp), mp);
        }
        if (p1 < int(sc)) {
            MetalI128 p10 = kVmPow10I128[sc - uint(p1)], half = i128_div(p10, i128_from_i64(2l));
            return i128_div((x.hi < 0l) ? i128_sub(x, half) : i128_add(x, half), p10);
        }
    }
    return x;
}

kernel void str_ft_math_cast_eval(device const ulong *filterBits [[buffer(0)]],
                                  device uchar *outData [[buffer(1)]],
                                  device uint *outValidU32 [[buffer(2)]],
                                  device atomic_uint *anyNullFlag [[buffer(3)]],
                                  device atomic_uint *errCode [[buffer(4)]],
                                  constant StrFtMathCastCfg &cfg [[buffer(5)]],
                                  uint r [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    bool inRange = (r < cfg.rows);
    bool act = inRange && (!cfg.hasFilter || stxtBit(filterBits, r));
    bool ok = false;
    uint s0 = 0u, s1 = 0u;
    if (act && stxtResolveNum(cfg.in0, r, s0) && (!cfg.hasIn1 || stxtResolveNum(cfg.in1, r, s1))) {
        if (cfg.mode == 0u || cfg.mode == 1u) {
            SoftF64 x = SoftF64{((device const ulong *)cfg.in0.data)[s0]};
            SoftF64 k = SoftF64{(cfg.mode == 0u) ? 0x404ca5dc1a63c1f8ul : 0x3f91df46a2529d39ul};
            ((device ulong *)outData)[r] = f64_mul(x, k).bits; ok = true;
        } else if (cfg.mode == 2u) {
            bool sb = (cfg.in0.dtype == 8u) ? ((((device const uint *)cfg.in0.data)[s0] >> 31u) != 0u)
                                            : ((((device const ulong *)cfg.in0.data)[s0] >> 63u) != 0ul);
            outData[r] = sb ? 1u : 0u; ok = true;
        } else if (cfg.mode == 3u) {
            long n = (cfg.in0.dtype == 2u) ? long(((device const int *)cfg.in0.data)[s0]) : ((device const long *)cfg.in0.data)[s0];
            if (n > 33l) atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
            else {
                MetalI128 acc = i128_from_i64(1l);
                for (long k = 2l; k <= n; ++k) acc = i128_mul(acc, i128_from_i64(k));
                ((device MetalI128 *)outData)[r] = acc; ok = true;
            }
        } else if (cfg.mode == 4u || cfg.mode == 5u) {
            long a = ((device const long *)cfg.in0.data)[s0], b = ((device const long *)cfg.in1.data)[s1];
            bool ovf = false; long res = 0l;
            if (cfg.mode == 4u) res = sftGcdI64(a, b, ovf);
            else if (a != 0l && b != 0l) {
                long g = sftGcdI64(a, b, ovf);
                if (ovf || g == 0l) ovf = true;
                else {
                    MetalI128 p = i128_mul(i128_from_i64(a), i128_from_i64(b / g), ovf);
                    MetalI128 ap = i128_magnitude(p);
                    if (ovf || ap.hi != 0l || ap.lo > 0x7FFFFFFFFFFFFFFFul) ovf = true;
                    else res = long(ap.lo);
                }
            }
            if (ovf) atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
            else { ((device long *)outData)[r] = res; ok = true; }
        } else if (cfg.mode == 6u) {
            int prec = ((device const int *)cfg.in1.data)[s1];
            long x = sftLoadI64(cfg.in0, s0), out = x;
            if (prec < 0) {
                if (prec <= -19) out = 0l;
                else { long p10 = long(kVmPow10U64[uint(-prec)]); out = ((x + ((x < 0l) ? -(p10 / 2l) : (p10 / 2l))) / p10) * p10; }
            }
            if (cfg.in0.dtype == 0u) ((device char *)outData)[r] = char(out);
            else if (cfg.in0.dtype == 1u) ((device short *)outData)[r] = short(out);
            else if (cfg.in0.dtype == 2u) ((device int *)outData)[r] = int(out);
            else ((device long *)outData)[r] = out;
            ok = true;
        } else if (cfg.mode == 7u) {
            char sgn = 0; uint dt0 = cfg.in0.dtype;
            if (dt0 == 8u) { float v = ((device const float *)cfg.in0.data)[s0]; sgn = (v == 0.0f || isnan(v)) ? 0 : ((v > 0.0f) ? 1 : -1); }
            else if (dt0 == 9u) {
                ulong b = ((device const ulong *)cfg.in0.data)[s0], m = b & ~sf64_sign;
                sgn = (m == 0ul || m > sf64_inf) ? 0 : ((b & sf64_sign) ? -1 : 1);
            } else if (dt0 == 12u) {
                MetalI128 v = ((device const MetalI128 *)cfg.in0.data)[s0];
                sgn = (cfg.p0 != 0u) ? (((as_type<ulong>(v.hi) ^ (1ul << 63u)) != 0ul || v.lo != 0ul) ? 1 : 0)
                                     : ((v.hi < 0l) ? -1 : ((v.hi > 0l || v.lo != 0ul) ? 1 : 0));
            } else if (dt0 >= 4u && dt0 <= 7u) {
                sgn = (as_type<ulong>(sftLoadI64(cfg.in0, s0)) > 0ul) ? 1 : 0;
            } else { long v = sftLoadI64(cfg.in0, s0); sgn = char((v > 0l) - (v < 0l)); }
            ((device char *)outData)[r] = sgn; ok = true;
        } else if (cfg.mode == 8u) {
            if (cfg.in0.dtype == 3u) {
                long x = ((device const long *)cfg.in0.data)[s0], res = x;
                if (cfg.subop == 20u && cfg.p0 > 0u) { long p10 = long(kVmPow10U64[cfg.p0]); res = (x < 0l) ? (((x + 1l) / p10) - 1l) : (x / p10); }
                else if (cfg.subop == 21u && cfg.p0 > 0u) { long p10 = long(kVmPow10U64[cfg.p0]); res = (x <= 0l) ? (x / p10) : (((x - 1l) / p10) + 1l); }
                else if (cfg.subop == 22u && cfg.p0 > 0u) res = x / long(kVmPow10U64[cfg.p0]);
                else if (cfg.subop == 23u) {
                    if (cfg.p1 < 0) {
                        int sd = -cfg.p1 + int(cfg.p0);
                        if (sd > 18) res = 0l;
                        else { long dp = long(kVmPow10U64[uint(sd)]), mp = long(kVmPow10U64[uint(-cfg.p1)]), add = dp / 2l; res = (((x < 0l) ? (x - add) : (x + add)) / dp) * mp; }
                    } else if (cfg.p1 < int(cfg.p0)) { long p10 = long(kVmPow10U64[cfg.p0 - uint(cfg.p1)]), add = p10 / 2l; res = ((x < 0l) ? (x - add) : (x + add)) / p10; }
                }
                ((device long *)outData)[r] = res;
            } else {
                ((device MetalI128 *)outData)[r] = sftDecRoundI128(sftLoadI128(cfg.in0, s0), cfg.p0, cfg.p1, cfg.subop);
            }
            ok = true;
        } else if (cfg.mode == 9u) {
            bool isInf = (cfg.in0.dtype == 2u) ? !sftDateFinite(((device const int *)cfg.in0.data)[s0])
                                               : !sftTsFinite(((device const long *)cfg.in0.data)[s0]);
            outData[r] = ((cfg.subop == 25u) ? isInf : !isInf) ? 1u : 0u; ok = true;
        } else if (cfg.mode == 10u) {
            long mo = 0l, da = 0l, mi = 0l;
            sftUnpackInterval(((device const MetalI128 *)cfg.in0.data)[s0], mo, da, mi);
            if (cfg.p0 == 14u) {
                long iy = mo / 12l, ie = (365l * iy + 30l * (mo % 12l) + da) * 86400l + iy * 21600l;
                ((device ulong *)outData)[r] = f64_add(f64_from_i64(ie), f64_div(f64_from_i64(mi), SoftF64{0x412e848000000000ul})).bits;
                ok = true;
            } else if (cfg.p0 >= 15u && cfg.p0 <= 17u) {
                bool o1 = false, o2 = false, o3 = false, o4 = false;
                MetalI128 cM = i128_mul(i128_from_i64(mo), i128_from_i64((cfg.p0 == 15u) ? 2592000000l : 2592000000000l), o1);
                MetalI128 cD = i128_mul(i128_from_i64(da), i128_from_i64((cfg.p0 == 15u) ? 86400000l : kSftUsPerDay), o2);
                MetalI128 tot = i128_add(i128_add(cM, cD, o3), i128_from_i64((cfg.p0 == 15u) ? (mi / 1000l) : mi), o4);
                bool bad = o1 || o2 || o3 || o4 || (tot.hi != (as_type<long>(tot.lo) >> 63));
                long tv = as_type<long>(tot.lo);
                if (!bad && cfg.p0 == 17u) { if (tv > kSftI64Max / 1000l || tv < kSftI64Min / 1000l) bad = true; else tv *= 1000l; }
                if (bad) atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
                else { ((device long *)outData)[r] = tv; ok = true; }
            } else {
                long out = 0l;
                switch (cfg.p0) {
                    case 1u: out = mo / 12l; break; case 2u: out = mo % 12l; break;
                    case 3u: out = (mo % 12l) / 3l + 1l; break; case 4u: out = mo / 120l; break;
                    case 5u: out = mo / 1200l; break; case 6u: out = mo / 12000l; break;
                    case 7u: out = da; break; case 8u: out = mi / kSftUsPerHour; break;
                    case 9u: out = (mi % kSftUsPerHour) / kSftUsPerMin; break;
                    case 10u: out = (mi % kSftUsPerMin) / kSftUsPerSec; break;
                    case 11u: out = (mi % kSftUsPerMin) / 1000l; break;
                    case 12u: out = mi % kSftUsPerMin; break;
                    case 13u: out = (mi % kSftUsPerMin) * 1000l; break;
                    default: break;
                }
                ((device long *)outData)[r] = out; ok = true;
            }
        } else if (cfg.mode == 11u) {
            bool okC = true;
            if (cfg.p1 == 0) {
                MetalI128 w = ((device const MetalI128 *)cfg.in0.data)[s0];
                ulong hiU = as_type<ulong>(w.hi) ^ (1ul << 63u);
                SoftF64 dv = f64_add(f64_mul(f64_from_u64(hiU), SoftF64{0x43f0000000000000ul}), f64_from_u64(w.lo));
                switch (cfg.outDtype) {
                    case 3u: if (hiU != 0ul || w.lo > 0x7FFFFFFFFFFFFFFFul) okC = false; else ((device long *)outData)[r] = long(w.lo); break;
                    case 7u: if (hiU != 0ul) okC = false; else ((device ulong *)outData)[r] = w.lo; break;
                    case 2u: if (hiU != 0ul || w.lo > 0x7FFFFFFFul) okC = false; else ((device int *)outData)[r] = int(w.lo); break;
                    case 6u: if (hiU != 0ul || w.lo > 0xFFFFFFFFul) okC = false; else ((device uint *)outData)[r] = uint(w.lo); break;
                    case 1u: if (hiU != 0ul || w.lo > 32767ul) okC = false; else ((device short *)outData)[r] = short(w.lo); break;
                    case 5u: if (hiU != 0ul || w.lo > 65535ul) okC = false; else ((device ushort *)outData)[r] = ushort(w.lo); break;
                    case 0u: if (hiU != 0ul || w.lo > 127ul) okC = false; else ((device char *)outData)[r] = char(w.lo); break;
                    case 4u: if (hiU != 0ul || w.lo > 255ul) okC = false; else outData[r] = uchar(w.lo); break;
                    case 12u: if ((hiU >> 63u) != 0ul) okC = false; else ((device MetalI128 *)outData)[r] = MetalI128{w.lo, as_type<long>(hiU)}; break;
                    case 9u: ((device ulong *)outData)[r] = dv.bits; break;
                    case 8u: ((device float *)outData)[r] = f64_to_f32(dv); break;
                    case 10u: outData[r] = (hiU != 0ul || w.lo != 0ul) ? 1u : 0u; break;
                    default: okC = false; break;
                }
            } else {
                MetalI128 uv = {0ul, 0l}; uint dt0 = cfg.in0.dtype;
                if (dt0 == 10u) uv = i128_from_u64(ulong(((device const uchar *)cfg.in0.data)[s0] != 0u));
                else if (dt0 == 7u) uv = i128_from_u64(((device const ulong *)cfg.in0.data)[s0]);
                else { MetalI128 sv = sftLoadI128(cfg.in0, s0); if (sv.hi < 0l) okC = false; else uv = sv; }
                if (okC) ((device MetalI128 *)outData)[r] = MetalI128{uv.lo, as_type<long>(as_type<ulong>(uv.hi) ^ (1ul << 63u))};
            }
            if (okC) ok = true;
            else if (cfg.p0 == 0u) atomic_store_explicit(&errCode[0], 7u, memory_order_relaxed);
        } else if (cfg.mode == 12u) {
            MetalI128 a = sftLoadI128(cfg.in0, s0), b = sftLoadI128(cfg.in1, s1);
            if (!(b.lo == 0ul && b.hi == 0l)) {
                bool isMin = (a.lo == 0ul && as_type<ulong>(a.hi) == (1ul << 63u));
                bool isNeg1 = (b.lo == ~0ul && b.hi == -1l);
                bool isDiv = (cfg.subop == 9u && cfg.p0 == 0u);
                if (isDiv && isMin && isNeg1) atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
                else {
                    bool ovf = false;
                    MetalI128 res = (isMin && isNeg1) ? i128_from_i64(0l) : (isDiv ? i128_div(a, b, ovf) : i128_mod(a, b, ovf));
                    if (cfg.outDtype == 1u) ((device short *)outData)[r] = short(res.lo);
                    else if (cfg.outDtype == 2u) ((device int *)outData)[r] = int(res.lo);
                    else if (cfg.outDtype == 3u) ((device long *)outData)[r] = as_type<long>(res.lo);
                    else ((device MetalI128 *)outData)[r] = res;
                    ok = true;
                }
            }
        } else if (cfg.mode == 13u) {
            MetalI128 lhs = ((device const MetalI128 *)cfg.in0.data)[s0];
            MetalI128 rhs = ((device const MetalI128 *)cfg.in1.data)[s1];
            bool ovf = false;
            MetalI128 prod = u128_mul(u128_words(lhs.lo, as_type<ulong>(lhs.hi) ^ (1ul << 63u)),
                                      u128_words(rhs.lo, as_type<ulong>(rhs.hi) ^ (1ul << 63u)), ovf);
            if (ovf) atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
            else { ((device MetalI128 *)outData)[r] = MetalI128{prod.lo, as_type<long>(as_type<ulong>(prod.hi) ^ (1ul << 63u))}; ok = true; }
        }
    }
    uint halfMask = uint(simd_vote::vote_t(simd_ballot(ok)));
    uint nullMask = uint(simd_vote::vote_t(simd_ballot(inRange && !ok)));
    if (lane == 0u) {
        outValidU32[r >> 5u] = halfMask;
        if (nullMask != 0u) atomic_store_explicit(&anyNullFlag[0], 1u, memory_order_relaxed);
    }
}
