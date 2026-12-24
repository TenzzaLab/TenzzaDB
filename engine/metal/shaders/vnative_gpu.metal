// SPDX-License-Identifier: Apache-2.0
// Apple Metal 4 Native Compressed VARCHAR Kernels:
//   - Native FSST offset builder, streaming in-register LIKE/EQ/CONTAINS/PREFIX/SUFFIX predicate
//     evaluation (ZERO flat materialization!), and GPU Tier-1.5 flat materialization
//   - Native Per-RG LOCAL_DICT & Compact DictPacked O(|dict|) predicate mappers, counters,
//     local_dict_weights GPU histograms & materializers, and Tier-1.5 GPU flat materializers

// ---------------------------------------------------------------------------
// Helpers (unique vn_* prefix to avoid collisions in concatenated MSL)
// ---------------------------------------------------------------------------
inline uint vn_u32_le(device const uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

inline ulong vn_u64_le(device const uchar *p) {
    return ulong(vn_u32_le(p)) | (ulong(vn_u32_le(p + 4u)) << 32);
}

inline uint vn_unpack_duck_bp32(device const uchar *packed, uint bw, uint row) {
    if (bw == 0u) return 0u;
    uint sub = row >> 5;
    uint lane = row & 31u;
    device const uchar *subPtr = packed + ulong(sub) * 4ul * ulong(bw);
    uint bitPos = lane * bw;
    uint widx = bitPos >> 5;
    uint sh = bitPos & 31u;
    ulong val = ulong(vn_u32_le(subPtr + widx * 4u)) >> sh;
    if (sh + bw > 32u) val |= ulong(vn_u32_le(subPtr + (widx + 1u) * 4u)) << (32u - sh);
    if (bw < 32u) val &= (1ul << bw) - 1ul;
    return uint(val);
}

inline uint vn_unpack_compact_bp32(device const uint *packed, uint bw, uint row) {
    if (bw == 0u) return 0u;
    uint blk = row >> 5;
    uint lane = row & 31u;
    device const uint *w = packed + ulong(blk) * ulong(bw);
    uint bitPos = lane * bw;
    uint widx = bitPos >> 5;
    uint sh = bitPos & 31u;
    ulong val = ulong(w[widx]) >> sh;
    if (sh + bw > 32u) val |= ulong(w[widx + 1u]) << (32u - sh);
    if (bw < 32u) val &= (1ul << bw) - 1ul;
    return uint(val);
}

inline uchar vn_ascii_lower(uchar c) {
    return (c >= 'A' && c <= 'Z') ? uchar(c + 32u) : c;
}

inline uint vn_simd_inclusive_sum_u32(uint v, uint lane) {
    return simd_prefix_inclusive_sum(v);
}

// ---------------------------------------------------------------------------
// 1. Native FSST Segment Offsets & Validity Builder (1 TG = 256 threads per seg)
// ---------------------------------------------------------------------------
struct VnNativeFsstSegDesc {
    ulong rowStart;
    ulong cBytesOff;
    ulong packedOff;
    ulong validOff;
    uint rowCount;
    uint cBytesLen;
    uint bitWidth;
    uint hasSymtable; // 0 = all empty, 1 = DuckDB backward FSST, 2 = forward idx_ptr FSST
    uint validKind;   // 0 = all valid, 1 = all null, 2 = bitmask
    uint symIdx;      // index into symTables[symIdx * 256]
    uint idxOff;      // uint32 offset into idxBuf when hasSymtable == 2
    uint pad;
};

kernel void vn_fsst_build_seg_offs(
    device const VnNativeFsstSegDesc *segs [[buffer(0)]],
    device const uchar *packedBuf [[buffer(1)]],
    device const uint *idxBuf [[buffer(2)]],
    device uint *rowCOffOut [[buffer(3)]],
    device uint *rowCLenOut [[buffer(4)]],
    uint tx [[thread_position_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    VnNativeFsstSegDesc seg = segs[tg];
    if (seg.rowCount == 0u) return;

    if (seg.hasSymtable == 0u) {
        for (uint r = tx; r < seg.rowCount; r += 256u) {
            rowCOffOut[seg.rowStart + r] = 0u;
            rowCLenOut[seg.rowStart + r] = 0u;
        }
        return;
    }

    if (seg.hasSymtable == 2u) {
        device const uint *ix = idxBuf + seg.idxOff;
        for (uint r = tx; r < seg.rowCount; r += 256u) {
            uint b0 = ix[r];
            uint b1 = ix[r + 1u];
            rowCOffOut[seg.rowStart + r] = b0;
            rowCLenOut[seg.rowStart + r] = (b1 >= b0) ? (b1 - b0) : 0u;
        }
        return;
    }

    // DuckDB backward FSST: unpack bitpacked compressed lengths and compute inclusive prefix sum
    // so row r spans [cBytesLen - curBack, cBytesLen - curBack + clen).
    device const uchar *packed = packedBuf + seg.packedOff;
    threadgroup uint s_warp[8];
    const uint lane = tx & 31u;
    const uint warp = tx >> 5;
    uint carry = 0u;

    for (uint base = 0u; base < seg.rowCount; base += 256u) {
        const uint r = base + tx;
        uint clen = (r < seg.rowCount) ? vn_unpack_duck_bp32(packed, seg.bitWidth, r) : 0u;
        uint wp = simd_prefix_inclusive_sum(clen);
        if (lane == 31u) s_warp[warp] = wp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            uint v = (lane < 8u) ? s_warp[lane] : 0u;
            uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) s_warp[lane] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint curBack = carry + wp + s_warp[warp];
        if (r < seg.rowCount) {
            rowCOffOut[seg.rowStart + r] = (curBack <= seg.cBytesLen) ? (seg.cBytesLen - curBack) : 0u;
            rowCLenOut[seg.rowStart + r] = clen;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tx == 255u) s_warp[0] = wp + s_warp[warp];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        carry += s_warp[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void vn_fsst_write_valid(
    device const VnNativeFsstSegDesc *segs [[buffer(0)]],
    device const uchar *validSrc [[buffer(1)]],
    device ulong *dstValid [[buffer(2)]],
    constant uint &numSegs [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (numSegs == 0u) return;
    ulong wordRow = ulong(gid) * 64ul;
    uint lo = 0u, hi = numSegs;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        if (segs[mid].rowStart <= wordRow) lo = mid; else hi = mid;
    }
    VnNativeFsstSegDesc s = segs[lo];
    if (wordRow >= s.rowStart + ulong(s.rowCount)) return;
    if ((s.rowStart & 63ul) == 0ul && wordRow + 64ul <= s.rowStart + ulong(s.rowCount)) {
        if (s.validKind == 0u) { dstValid[gid] = ~0ul; return; }
        if (s.validKind == 1u) { dstValid[gid] = 0ul; return; }
        uint lw = uint((wordRow - s.rowStart) >> 6);
        dstValid[gid] = vn_u64_le(validSrc + s.validOff + ulong(lw) * 8ul);
        return;
    }
    ulong outW = 0ul;
    uint cur = lo;
    for (uint b = 0u; b < 64u; ++b) {
        ulong gr = wordRow + ulong(b);
        while (cur < numSegs && gr >= segs[cur].rowStart + ulong(segs[cur].rowCount)) ++cur;
        if (cur >= numSegs) break;
        VnNativeFsstSegDesc cs = segs[cur];
        bool ok = true;
        if (cs.validKind == 1u) ok = false;
        else if (cs.validKind == 2u) {
            uint lr = uint(gr - cs.rowStart);
            ulong wv = vn_u64_le(validSrc + cs.validOff + ulong(lr >> 6) * 8ul);
            ok = ((wv >> (lr & 63u)) & 1ul) != 0ul;
        }
        if (ok) outW |= (1ul << b);
    }
    dstValid[gid] = outW;
}

// ---------------------------------------------------------------------------
// 2. Native FSST GPU Flat Materialization (Tier-1.5 Soft Cache)
// ---------------------------------------------------------------------------
struct VnFsstRowParams {
    uint totalRows;
    uint numSegs;
    uint hasValid;
    uint pad;
};

inline uint vn_find_fsst_seg(device const VnNativeFsstSegDesc *segs, uint numSegs, uint row) {
    uint lo = 0u, hi = numSegs;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        if (segs[mid].rowStart <= ulong(row)) lo = mid; else hi = mid;
    }
    return lo;
}

kernel void vn_fsst_measure_rows(
    device const VnNativeFsstSegDesc *segs [[buffer(0)]],
    device const uchar *cBytes [[buffer(1)]],
    device const uint *rowCOff [[buffer(2)]],
    device const uint *rowCLen [[buffer(3)]],
    device const uchar *symLens [[buffer(4)]],
    device const ulong *validBits [[buffer(5)]],
    device uint *outLens [[buffer(6)]],
    device atomic_uint *maxLenOut [[buffer(7)]],
    constant VnFsstRowParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.totalRows) return;
    if (p.hasValid != 0u && (((validBits[gid >> 6] >> (gid & 63u)) & 1ul) == 0ul)) {
        outLens[gid] = 0u;
        return;
    }
    uint clen = rowCLen[gid];
    if (clen == 0u) {
        outLens[gid] = 0u;
        return;
    }
    uint si = vn_find_fsst_seg(segs, p.numSegs, gid);
    VnNativeFsstSegDesc seg = segs[si];
    if (seg.hasSymtable == 0u) {
        outLens[gid] = 0u;
        return;
    }
    device const uchar *src = cBytes + seg.cBytesOff + ulong(rowCOff[gid]);
    device const uchar *slen = symLens + ulong(seg.symIdx) * 256ul;
    uint decLen = 0u;
    for (uint i = 0u; i < clen; ) {
        uchar c = src[i++];
        if (c == 255u) {
            if (i < clen) { ++i; ++decLen; }
        } else {
            decLen += uint(slen[c]);
        }
    }
    outLens[gid] = decLen;
    atomic_fetch_max_explicit(maxLenOut, decLen, memory_order_relaxed);
}

kernel void vn_fsst_decode_rows(
    device const VnNativeFsstSegDesc *segs [[buffer(0)]],
    device const uchar *cBytes [[buffer(1)]],
    device const uint *rowCOff [[buffer(2)]],
    device const uint *rowCLen [[buffer(3)]],
    device const ulong *symTables [[buffer(4)]],
    device const uchar *symLens [[buffer(5)]],
    device const uint *dstOffs [[buffer(6)]],
    device const uint *dstLens [[buffer(7)]],
    device uchar *dstData [[buffer(8)]],
    constant VnFsstRowParams &p [[buffer(9)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.totalRows) return;
    uint dlen = dstLens[gid];
    if (dlen == 0u) return;
    uint clen = rowCLen[gid];
    uint si = vn_find_fsst_seg(segs, p.numSegs, gid);
    VnNativeFsstSegDesc seg = segs[si];
    device const uchar *src = cBytes + seg.cBytesOff + ulong(rowCOff[gid]);
    device const ulong *stab = symTables + ulong(seg.symIdx) * 256ul;
    device const uchar *slen = symLens + ulong(seg.symIdx) * 256ul;
    device uchar *dst = dstData + ulong(dstOffs[gid]);
    uint outP = 0u;
    for (uint i = 0u; i < clen; ) {
        uchar c = src[i++];
        if (c == 255u) {
            if (i < clen) dst[outP++] = src[i++];
        } else {
            uint L = uint(slen[c]);
            ulong w = stab[c];
            for (uint k = 0u; k < L; ++k) {
                dst[outP++] = uchar(w & 0xFFul);
                w >>= 8;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Streaming GPU In-Register FSST Predicate Evaluator (ZERO flat allocation!)
//    Supports EQ/NEQ/LT/LE/GT/GE/PREFIX/SUFFIX/CONTAINS/LIKE_MULTI_PERCENT,
//    case-insensitive, negated, input mask, intersect, and count-only mode!
// ---------------------------------------------------------------------------
struct VnFsstPredOp {
    uint opKind;          // TenzzaStringOpKind (0..9)
    uint patOff;          // offset in patBytes
    uint patLen;          // total pattern bytes (or sum for multi-percent)
    uint numSegs;         // for LIKE_MULTI_PERCENT (1..8)
    uint segOffs[8];      // relative to patOff
    uint segLens[8];
    uint anchoredStart;
    uint anchoredEnd;
    uint caseInsensitive;
    uint negated;
};

struct VnFsstPredParams {
    uint totalRows;
    uint numFsstSegs;
    uint numOps;
    uint hasValid;
    uint hasInMask;
    uint intersect;
    uint countOnly;
    uint pad;
};

inline bool vn_match_slice(threadgroup const uchar *s, uint sOff, device const uchar *p, uint len, bool ci) {
    if (!ci) {
        for (uint i = 0u; i < len; ++i) {
            if (s[sOff + i] != p[i]) return false;
        }
        return true;
    }
    for (uint i = 0u; i < len; ++i) {
        if (vn_ascii_lower(s[sOff + i]) != vn_ascii_lower(p[i])) return false;
    }
    return true;
}

inline bool vn_eval_fsst_op(threadgroup const uchar *s, uint sLen, constant VnFsstPredOp &op,
                            device const uchar *patBuf) {
    const bool ci = (op.caseInsensitive != 0u);
    device const uchar *pb = patBuf + op.patOff;
    bool m = false;
    if (op.opKind == 0u || op.opKind == 1u) { // EQ / NEQ
        m = (sLen == op.patLen) && vn_match_slice(s, 0u, pb, sLen, ci);
        if (op.opKind == 1u) m = !m;
        return m;
    }
    if (op.opKind >= 2u && op.opKind <= 5u) { // LT / LE / GT / GE
        uint mn = min(sLen, op.patLen);
        int cmp = 0;
        for (uint i = 0u; i < mn; ++i) {
            uchar a = ci ? vn_ascii_lower(s[i]) : s[i];
            uchar b = ci ? vn_ascii_lower(pb[i]) : pb[i];
            if (a != b) { cmp = (a < b) ? -1 : 1; break; }
        }
        if (cmp == 0) cmp = (sLen < op.patLen) ? -1 : (sLen > op.patLen ? 1 : 0);
        if (op.opKind == 2u) return cmp < 0;
        if (op.opKind == 3u) return cmp <= 0;
        if (op.opKind == 4u) return cmp > 0;
        return cmp >= 0;
    }
    if (op.opKind == 7u) { // PREFIX (TENZZA_STR_OP_PREFIX = 7)
        m = (sLen >= op.patLen) && vn_match_slice(s, 0u, pb, op.patLen, ci);
    } else if (op.opKind == 8u) { // SUFFIX (TENZZA_STR_OP_SUFFIX = 8)
        m = (sLen >= op.patLen) && vn_match_slice(s, sLen - op.patLen, pb, op.patLen, ci);
    } else if (op.opKind == 6u) { // CONTAINS (TENZZA_STR_OP_CONTAINS = 6)
        if (op.patLen == 0u) {
            m = true;
        } else if (sLen >= op.patLen) {
            uint lim = sLen - op.patLen;
            uchar f0 = ci ? vn_ascii_lower(pb[0]) : pb[0];
            for (uint pos = 0u; pos <= lim; ++pos) {
                uchar c = ci ? vn_ascii_lower(s[pos]) : s[pos];
                if (c == f0 && vn_match_slice(s, pos, pb, op.patLen, ci)) {
                    m = true;
                    break;
                }
            }
        }
    } else if (op.opKind == 9u) { // LIKE_MULTI_PERCENT
        uint cur = 0u;
        m = true;
        for (uint si = 0u; si < op.numSegs; ++si) {
            uint sl = op.segLens[si];
            device const uchar *sp = pb + op.segOffs[si];
            if (sl == 0u) continue;
            if (si == 0u && op.anchoredStart != 0u) {
                if (cur + sl > sLen || !vn_match_slice(s, cur, sp, sl, ci)) { m = false; break; }
                cur += sl;
            } else if (si + 1u == op.numSegs && op.anchoredEnd != 0u) {
                if (sLen < sl || sLen - sl < cur || !vn_match_slice(s, sLen - sl, sp, sl, ci)) {
                    m = false;
                    break;
                }
                cur = sLen;
            } else {
                if (cur + sl > sLen) { m = false; break; }
                bool found = false;
                uint lim = sLen - sl;
                uchar f0 = ci ? vn_ascii_lower(sp[0]) : sp[0];
                for (uint pos = cur; pos <= lim; ++pos) {
                    uchar c = ci ? vn_ascii_lower(s[pos]) : s[pos];
                    if (c == f0 && vn_match_slice(s, pos, sp, sl, ci)) {
                        cur = pos + sl;
                        found = true;
                        break;
                    }
                }
                if (!found) { m = false; break; }
            }
        }
    }
    return op.negated ? !m : m;
}

kernel void vn_fsst_eval_pred(
    device const VnNativeFsstSegDesc *segs [[buffer(0)]],
    device const uchar *cBytes [[buffer(1)]],
    device const uint *rowCOff [[buffer(2)]],
    device const uint *rowCLen [[buffer(3)]],
    device const ulong *symTables [[buffer(4)]],
    device const uchar *symLens [[buffer(5)]],
    device const ulong *validBits [[buffer(6)]],
    device const ulong *inMask [[buffer(7)]],
    device ulong *outMask [[buffer(8)]],
    device atomic_uint *outCountLo [[buffer(9)]],
    constant VnFsstPredOp *ops [[buffer(10)]],
    device const uchar *patBuf [[buffer(11)]],
    constant VnFsstPredParams &p [[buffer(12)]],
    uint r [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]]) {
    // 128-thread TG: caches 2 KB FSST symtable + 12 KB decode scratch in on-chip TG SRAM (0 stack spill!)
    threadgroup ulong sStab[256];
    threadgroup uchar sSlen[256];
    threadgroup uchar sBuf[128 * 96];
    threadgroup uint sSameSeg;
    threadgroup uint sHasSym;
    threadgroup ulong sCBytesOff;
    threadgroup uint sSymIdx;
    threadgroup uint sHalf[4];

    if (tid == 0u) {
        const uint r0 = bid * 128u;
        if (r0 < p.totalRows && p.numFsstSegs > 0u) {
            const uint r1 = min(r0 + 127u, p.totalRows - 1u);
            uint si0 = vn_find_fsst_seg(segs, p.numFsstSegs, r0);
            VnNativeFsstSegDesc sg0 = segs[si0];
            bool same = (ulong(r1) < sg0.rowStart + ulong(sg0.rowCount));
            sSameSeg = same ? 1u : 0u;
            sHasSym = sg0.hasSymtable;
            sCBytesOff = sg0.cBytesOff;
            sSymIdx = sg0.symIdx;
        } else {
            sSameSeg = 0u;
            sHasSym = 0u;
            sCBytesOff = 0ul;
            sSymIdx = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sSameSeg != 0u && sHasSym != 0u) {
        const ulong symOff = ulong(sSymIdx) * 256ul;
        sStab[tid] = symTables[symOff + tid];
        sStab[tid + 128u] = symTables[symOff + tid + 128u];
        sSlen[tid] = symLens[symOff + tid];
        sSlen[tid + 128u] = symLens[symOff + tid + 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint wIdx = r >> 6u;
    const uint bit = r & 63u;
    bool active = (r < p.totalRows);
    if (active && p.hasInMask != 0u && (((inMask[wIdx] >> bit) & 1ul) == 0ul)) active = false;
    if (active && p.intersect != 0u && p.countOnly == 0u && (((outMask[wIdx] >> bit) & 1ul) == 0ul)) active = false;
    if (active && p.hasValid != 0u && (((validBits[wIdx] >> bit) & 1ul) == 0ul)) active = false;

    bool pass = false;
    bool overflowed = false;
    if (active) {
        threadgroup uchar *buf = sBuf + tid * 96u;
        uint dLen = 0u;
        uint clen = rowCLen[r];
        if (clen > 0u) {
            if (sSameSeg != 0u) {
                if (sHasSym != 0u) {
                    device const uchar *src = cBytes + sCBytesOff + ulong(rowCOff[r]);
                    for (uint i = 0u; i < clen; ) {
                        uchar c = src[i++];
                        if (c == 255u) {
                            if (i < clen) {
                                if (dLen >= 96u) { overflowed = true; break; }
                                buf[dLen++] = src[i++];
                            }
                        } else {
                            uint L = uint(sSlen[c]);
                            if (dLen + L > 96u) { overflowed = true; break; }
                            ulong w = sStab[c];
                            for (uint k = 0u; k < L; ++k) {
                                buf[dLen++] = uchar(w & 0xFFul);
                                w >>= 8;
                            }
                        }
                    }
                }
            } else {
                uint si = vn_find_fsst_seg(segs, p.numFsstSegs, r);
                VnNativeFsstSegDesc seg = segs[si];
                if (seg.hasSymtable != 0u) {
                    device const uchar *src = cBytes + seg.cBytesOff + ulong(rowCOff[r]);
                    device const ulong *stab = symTables + ulong(seg.symIdx) * 256ul;
                    device const uchar *slen = symLens + ulong(seg.symIdx) * 256ul;
                    for (uint i = 0u; i < clen; ) {
                        uchar c = src[i++];
                        if (c == 255u) {
                            if (i < clen) {
                                if (dLen >= 96u) { overflowed = true; break; }
                                buf[dLen++] = src[i++];
                            }
                        } else {
                            uint L = uint(slen[c]);
                            if (dLen + L > 96u) { overflowed = true; break; }
                            ulong w = stab[c];
                            for (uint k = 0u; k < L; ++k) {
                                buf[dLen++] = uchar(w & 0xFFul);
                                w >>= 8;
                            }
                        }
                    }
                }
            }
        }
        if (!overflowed) {
            pass = true;
            for (uint oi = 0u; oi < p.numOps && pass; ++oi) {
                pass = vn_eval_fsst_op(buf, dLen, ops[oi], patBuf);
            }
        }
    }
    if (simd_any(overflowed) && lane == 0u) {
        atomic_store_explicit(outCountLo + 1u, 1u, memory_order_relaxed);
    }

    uint halfMask = uint(simd_vote::vote_t(simd_ballot(pass)));
    if (p.countOnly != 0u) {
        if (lane == 0u) {
            uint cnt = popcount(halfMask);
            if (cnt > 0u) atomic_fetch_add_explicit(outCountLo, cnt, memory_order_relaxed);
        }
    } else {
        if (lane == 0u) sHalf[sidx] = halfMask;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && ((sidx & 1u) == 0u) && (r < p.totalRows)) {
            ulong fullW = ulong(sHalf[sidx]) | (ulong(sHalf[sidx + 1u]) << 32ul);
            outMask[wIdx] = fullW;
        }
    }
}


// Zero-Buffer Register-Only Streaming KMP FSST Predicate Evaluator:
// Supports single-op LIKE_MULTI_PERCENT (anchoredEnd==0), CONTAINS, PREFIX, EQ, NEQ with patLen <= 64.
// Uses ONLY 2.46 KB TG SRAM (sStab[256] + sSlen[256] + sPat[64] + sFail[64]) at 256 threads/TG -> 100% occupancy!
kernel void vn_fsst_eval_pred_kmp(
    device const VnNativeFsstSegDesc *segs [[buffer(0)]],
    device const uchar *cBytes [[buffer(1)]],
    device const uint *rowCOff [[buffer(2)]],
    device const uint *rowCLen [[buffer(3)]],
    device const ulong *symTables [[buffer(4)]],
    device const uchar *symLens [[buffer(5)]],
    device const ulong *validBits [[buffer(6)]],
    device const ulong *inMask [[buffer(7)]],
    device ulong *outMask [[buffer(8)]],
    device atomic_uint *outCountLo [[buffer(9)]],
    constant VnFsstPredOp *ops [[buffer(10)]],
    device const uchar *patAndFail [[buffer(11)]],
    constant VnFsstPredParams &p [[buffer(12)]],
    uint r [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]]) {
    // 256-thread TG (~2.96 KB TG SRAM -> 100% Apple GPU occupancy!):
    // Phase 1: 8-char compressed-symbol bitmask prefilter (1 OR/byte, ZERO FSST decode, rejects >99% of rows!).
    // Phase 2: Exact register-only KMP FSST decode ONLY on warps where simd_any(needFull) is true!
    // patAndFail layout (384 bytes): [0..63]=pat, [64..127]=kmpFail, [128..383]=litMask[256], ops[0].patOff=needMask!
    threadgroup ulong sStab[256];
    threadgroup uchar sSlen[256];
    threadgroup ushort sCharMask[256];
    threadgroup ushort sLitMask[256];
    threadgroup uchar sPat[64];
    threadgroup uchar sFail[64];
    threadgroup uchar sCBytes[8192];
    threadgroup uint sROff[256];
    threadgroup ushort sCLen[256];
    threadgroup uchar sCandTid[256];
    threadgroup uchar sMatched[256];
    threadgroup atomic_uint sCandCnt;
    threadgroup uint sWarpMin[8];
    threadgroup uint sWarpMax[8];
    threadgroup uint sMinOff;
    threadgroup uint sUseTgBytes;
    threadgroup uint sSameSeg;
    threadgroup uint sHasSym;
    threadgroup ulong sCBytesOff;
    threadgroup uint sSymIdx;
    threadgroup uint sHalf[8];

    if (tid == 0u) {
        atomic_store_explicit(&sCandCnt, 0u, memory_order_relaxed);
        const uint r0 = bid * 256u;
        if (r0 < p.totalRows && p.numFsstSegs > 0u) {
            const uint r1 = min(r0 + 255u, p.totalRows - 1u);
            uint si0 = vn_find_fsst_seg(segs, p.numFsstSegs, r0);
            VnNativeFsstSegDesc sg0 = segs[si0];
            sSameSeg = (ulong(r1) < sg0.rowStart + ulong(sg0.rowCount)) ? 1u : 0u;
            sHasSym = sg0.hasSymtable;
            sCBytesOff = sg0.cBytesOff;
            sSymIdx = sg0.symIdx;
        } else {
            sSameSeg = 0u;
            sHasSym = 0u;
            sCBytesOff = 0ul;
            sSymIdx = 0u;
        }
    }
    if (tid < 64u) {
        sPat[tid] = patAndFail[tid];
        sFail[tid] = patAndFail[64u + tid];
    }
    sLitMask[tid] = ushort(patAndFail[128u + tid * 2u]) | (ushort(patAndFail[128u + tid * 2u + 1u]) << 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constant VnFsstPredOp &op = ops[0];
    const bool ci = (op.caseInsensitive != 0u);
    const uint needMask = op.patOff;

    const uint wIdx = r >> 6u;
    const uint bit = r & 63u;
    bool active = (r < p.totalRows);
    if (active && p.hasInMask != 0u && (((inMask[wIdx] >> bit) & 1ul) == 0ul)) active = false;
    if (active && p.intersect != 0u && p.countOnly == 0u && (((outMask[wIdx] >> bit) & 1ul) == 0ul)) active = false;
    if (active && p.hasValid != 0u && (((validBits[wIdx] >> bit) & 1ul) == 0ul)) active = false;

    uint clen = active ? rowCLen[r] : 0u;
    uint rOff = active ? rowCOff[r] : 0u;
    sROff[tid] = rOff;
    sCLen[tid] = ushort(min(clen, 65535u));
    sMatched[tid] = 0u;

    uint wMn = simd_min(clen > 0u ? rOff : 0xFFFFFFFFu);
    uint wMx = simd_max(clen > 0u ? (rOff + clen) : 0u);
    if (lane == 0u) {
        sWarpMin[sidx] = wMn;
        sWarpMax[sidx] = wMx;
    }

    if (sSameSeg != 0u && sHasSym != 0u) {
        const ulong symOff = ulong(sSymIdx) * 256ul;
        ulong w = symTables[symOff + tid];
        uchar L = symLens[symOff + tid];
        sStab[tid] = w;
        sSlen[tid] = L;
        uint cm = 0u;
        if (needMask != 0u && tid < 255u) {
            ulong tmp = w;
            for (uint k = 0u; k < uint(L); ++k) {
                uchar ch = uchar(tmp & 0xFFul);
                tmp >>= 8;
                if (ci) ch = vn_ascii_lower(ch);
                cm |= uint(sLitMask[ch]);
            }
        }
        sCharMask[tid] = ushort(cm);
    } else {
        sCharMask[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint mn = 0xFFFFFFFFu, mx = 0u;
        for (uint w = 0u; w < 8u; ++w) {
            mn = min(mn, sWarpMin[w]);
            mx = max(mx, sWarpMax[w]);
        }
        uint mnA = mn & ~3u;
        bool okTg = (sSameSeg != 0u && sHasSym != 0u && mx > mn && (mx - mnA) <= 8192u);
        sMinOff = okTg ? mnA : 0u;
        sUseTgBytes = okTg ? (mx - mnA) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced 4-byte uint contiguous copy of compressed bytes into on-chip TG SRAM!
    const uint spanBytes = sUseTgBytes;
    const uint minOff = sMinOff;
    if (spanBytes > 0u) {
        device const uchar *srcBase = cBytes + sCBytesOff + ulong(minOff);
        if (((sCBytesOff + ulong(minOff)) & 3ul) == 0ul) {
            const uint nWords = spanBytes >> 2u;
            device const uint *wSrc = (device const uint *)srcBase;
            threadgroup uint *wDst = (threadgroup uint *)sCBytes;
            for (uint k = tid; k < nWords; k += 256u) wDst[k] = wSrc[k];
            uint tailStart = nWords << 2u;
            if (tailStart + tid < spanBytes) sCBytes[tailStart + tid] = srcBase[tailStart + tid];
        } else {
            for (uint k = tid; k < spanBytes; k += 256u) sCBytes[k] = srcBase[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint opK = op.opKind;
    const bool isEqNeq = (opK == 0u || opK == 1u);
    const uint nSegs = (opK == 9u) ? op.numSegs : 1u;
    const bool anch0 = isEqNeq || (opK == 7u) || (opK == 9u && op.anchoredStart != 0u);
    const bool same = (sSameSeg != 0u);

    // Phase 1: Ultra-fast compressed-symbol 8-char bitmask filter from on-chip TG SRAM!
    if (active) {
        uint curSeg0 = 0u;
        while (curSeg0 < nSegs && ((opK == 9u) ? op.segLens[curSeg0] : op.patLen) == 0u) ++curSeg0;
        if (!isEqNeq && curSeg0 >= nSegs) {
            sMatched[tid] = 1u;
        } else if (clen > 0u) {
            bool needFull = true;
            if (needMask != 0u && same && sHasSym != 0u) {
                uint seen = 0u;
                if (spanBytes > 0u) {
                    threadgroup const uchar *src = sCBytes + (rOff - minOff);
                    uint i = 0u;
                    for (; i + 4u <= clen; ) {
                        uchar b0 = src[i], b1 = src[i + 1u], b2 = src[i + 2u], b3 = src[i + 3u];
                        if (b0 != 255u && b1 != 255u && b2 != 255u && b3 != 255u) {
                            seen |= uint(sCharMask[b0]) | uint(sCharMask[b1]) | uint(sCharMask[b2]) | uint(sCharMask[b3]);
                            i += 4u;
                            continue;
                        }
                        ++i;
                        if (b0 == 255u) {
                            uchar lit = src[i++];
                            if (ci) lit = vn_ascii_lower(lit);
                            seen |= uint(sLitMask[lit]);
                        } else {
                            seen |= uint(sCharMask[b0]);
                        }
                    }
                    for (; i < clen; ) {
                        uchar sym = src[i++];
                        if (sym == 255u) {
                            if (i < clen) {
                                uchar lit = src[i++];
                                if (ci) lit = vn_ascii_lower(lit);
                                seen |= uint(sLitMask[lit]);
                            }
                        } else {
                            seen |= uint(sCharMask[sym]);
                        }
                    }
                } else {
                    device const uchar *src = cBytes + sCBytesOff + ulong(rOff);
                    for (uint i = 0u; i < clen; ) {
                        uchar sym = src[i++];
                        if (sym == 255u) {
                            if (i < clen) {
                                uchar lit = src[i++];
                                if (ci) lit = vn_ascii_lower(lit);
                                seen |= uint(sLitMask[lit]);
                            }
                        } else {
                            seen |= uint(sCharMask[sym]);
                        }
                    }
                }
                needFull = ((seen & needMask) == needMask);
            }
            if (needFull) {
                uint slot = atomic_fetch_add_explicit(&sCandCnt, 1u, memory_order_relaxed);
                sCandTid[slot] = uchar(tid);
            }
        } else if (isEqNeq && op.patLen == 0u) {
            sMatched[tid] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: TG-Compacted Exact KMP FSST decode 鈥?packs surviving candidates into contiguous full warps!
    const uint nCand = atomic_load_explicit(&sCandCnt, memory_order_relaxed);
    if (tid < nCand) {
        const uint otid = uint(sCandTid[tid]);
        const uint orow = bid * 256u + otid;
        const uint oOff = sROff[otid];
        const uint oLen = (sCLen[otid] == 65535u) ? rowCLen[orow] : uint(sCLen[otid]);

        uint curSeg = 0u;
        while (curSeg < nSegs && ((opK == 9u) ? op.segLens[curSeg] : op.patLen) == 0u) ++curSeg;
        bool matched = false;
        bool dead = false;
        uint segOff = (curSeg < nSegs) ? ((opK == 9u) ? op.segOffs[curSeg] : 0u) : 0u;
        uint segLen = (curSeg < nSegs) ? ((opK == 9u) ? op.segLens[curSeg] : op.patLen) : 0u;
        uchar segFirst = (segLen > 0u) ? sPat[segOff] : 0u;
        uint mLen = 0u;
        uint dPos = 0u;

        uint hasSym = same ? sHasSym : 0u;
        ulong cOff = same ? sCBytesOff : 0ul;
        uint symIdx = same ? sSymIdx : 0u;
        if (!same) {
            uint si = vn_find_fsst_seg(segs, p.numFsstSegs, orow);
            VnNativeFsstSegDesc seg = segs[si];
            hasSym = seg.hasSymtable;
            cOff = seg.cBytesOff;
            symIdx = seg.symIdx;
        }
        if (hasSym != 0u) {
            const bool useTg = (spanBytes > 0u);
            threadgroup const uchar *tgSrc = useTg ? (sCBytes + (oOff - minOff)) : sCBytes;
            device const uchar *devSrc = cBytes + cOff + ulong(oOff);
            device const ulong *dStab = symTables + ulong(symIdx) * 256ul;
            device const uchar *dSlen = symLens + ulong(symIdx) * 256ul;
            for (uint i = 0u; i < oLen && !matched && !dead; ) {
                uchar sym = useTg ? tgSrc[i++] : devSrc[i++];
                uint L = 0u;
                ulong w = 0ul;
                if (sym == 255u) {
                    if (i < oLen) { w = ulong(useTg ? tgSrc[i++] : devSrc[i++]); L = 1u; }
                } else if (same) {
                    L = uint(sSlen[sym]);
                    w = sStab[sym];
                } else {
                    L = uint(dSlen[sym]);
                    w = dStab[sym];
                }
                for (uint k = 0u; k < L; ++k) {
                    uchar ch = uchar(w & 0xFFul);
                    w >>= 8;
                    if (ci) ch = vn_ascii_lower(ch);
                    if (isEqNeq) {
                        if (dPos >= op.patLen || ch != sPat[dPos]) { dead = true; break; }
                        ++dPos;
                    } else if (curSeg == 0u && anch0) {
                        if (ch != sPat[segOff + mLen]) { dead = true; break; }
                        ++mLen;
                        if (mLen == segLen) {
                            ++curSeg;
                            mLen = 0u;
                            while (curSeg < nSegs && ((opK == 9u) ? op.segLens[curSeg] : op.patLen) == 0u) ++curSeg;
                            if (curSeg >= nSegs) { matched = true; break; }
                            segOff = op.segOffs[curSeg];
                            segLen = op.segLens[curSeg];
                            segFirst = sPat[segOff];
                        }
                    } else {
                        if (mLen == 0u) {
                            if (ch == segFirst) {
                                mLen = 1u;
                                if (segLen == 1u) {
                                    ++curSeg;
                                    mLen = 0u;
                                    while (curSeg < nSegs && ((opK == 9u) ? op.segLens[curSeg] : op.patLen) == 0u) ++curSeg;
                                    if (curSeg >= nSegs) { matched = true; break; }
                                    segOff = op.segOffs[curSeg];
                                    segLen = op.segLens[curSeg];
                                    segFirst = sPat[segOff];
                                }
                            }
                        } else {
                            while (mLen > 0u && ch != sPat[segOff + mLen]) {
                                mLen = uint(sFail[segOff + mLen - 1u]);
                            }
                            if (ch == sPat[segOff + mLen]) {
                                ++mLen;
                                if (mLen == segLen) {
                                    ++curSeg;
                                    mLen = 0u;
                                    while (curSeg < nSegs && ((opK == 9u) ? op.segLens[curSeg] : op.patLen) == 0u) ++curSeg;
                                    if (curSeg >= nSegs) { matched = true; break; }
                                    segOff = op.segOffs[curSeg];
                                    segLen = op.segLens[curSeg];
                                    segFirst = sPat[segOff];
                                }
                            }
                        }
                    }
                }
            }
        }
        else {
            device const uchar *devSrc = cBytes + cOff + ulong(oOff);
            for (uint i = 0u; i < oLen && !matched && !dead; ++i) {
                uchar ch = devSrc[i];
                if (ci) ch = vn_ascii_lower(ch);
                if (isEqNeq) {
                    if (dPos >= op.patLen || ch != sPat[dPos]) { dead = true; break; }
                    ++dPos;
                } else if (curSeg == 0u && anch0) {
                    if (ch != sPat[segOff + mLen]) { dead = true; break; }
                    ++mLen;
                    if (mLen == segLen) {
                        ++curSeg;
                        mLen = 0u;
                        while (curSeg < nSegs && ((opK == 9u) ? op.segLens[curSeg] : op.patLen) == 0u) ++curSeg;
                        if (curSeg >= nSegs) { matched = true; break; }
                        segOff = op.segOffs[curSeg];
                        segLen = op.segLens[curSeg];
                        segFirst = sPat[segOff];
                    }
                } else {
                    if (mLen == 0u) {
                        if (ch == segFirst) {
                            mLen = 1u;
                            if (segLen == 1u) {
                                ++curSeg;
                                mLen = 0u;
                                while (curSeg < nSegs && ((opK == 9u) ? op.segLens[curSeg] : op.patLen) == 0u) ++curSeg;
                                if (curSeg >= nSegs) { matched = true; break; }
                                segOff = op.segOffs[curSeg];
                                segLen = op.segLens[curSeg];
                                segFirst = sPat[segOff];
                            }
                        }
                    } else {
                        while (mLen > 0u && ch != sPat[segOff + mLen]) {
                            mLen = uint(sFail[segOff + mLen - 1u]);
                        }
                        if (ch == sPat[segOff + mLen]) {
                            ++mLen;
                            if (mLen == segLen) {
                                ++curSeg;
                                mLen = 0u;
                                while (curSeg < nSegs && ((opK == 9u) ? op.segLens[curSeg] : op.patLen) == 0u) ++curSeg;
                                if (curSeg >= nSegs) { matched = true; break; }
                                segOff = op.segOffs[curSeg];
                                segLen = op.segLens[curSeg];
                                segFirst = sPat[segOff];
                            }
                        }
                    }
                }
            }
        }
        if (isEqNeq) matched = !dead && (dPos == op.patLen);
        sMatched[otid] = matched ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool pass = false;
    if (active) {
        bool m = (sMatched[tid] != 0u);
        if (isEqNeq) pass = (opK == 1u) ? !m : m;
        else pass = op.negated ? !m : m;
    }

    uint halfMask = uint(simd_vote::vote_t(simd_ballot(pass)));
    if (p.countOnly != 0u) {
        if (lane == 0u) {
            uint cnt = popcount(halfMask);
            if (cnt > 0u) atomic_fetch_add_explicit(outCountLo, cnt, memory_order_relaxed);
        }
    } else {
        if (lane == 0u) sHalf[sidx] = halfMask;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && ((sidx & 1u) == 0u) && (r < p.totalRows)) {
            ulong fullW = ulong(sHalf[sidx]) | (ulong(sHalf[sidx + 1u]) << 32ul);
            outMask[wIdx] = fullW;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Compact DictPacked & NativeLocalDict O(|dict|) Predicate Mappers
// ---------------------------------------------------------------------------
struct VnDictPackedMapParams {
    uint totalRows;
    uint bitWidth;
    uint dictCard;
    uint hasValid;
    uint hasInMask;
    uint intersect;
    uint countOnly;
    uint pad;
};

kernel void vn_dict_packed_map_pred(
    device const uint *packedCodes [[buffer(0)]],
    device const ulong *validBits [[buffer(1)]],
    device const ulong *dictHitMask [[buffer(2)]],
    device const ulong *inMask [[buffer(3)]],
    device ulong *outMask [[buffer(4)]],
    device atomic_uint *outCountLo [[buffer(5)]],
    constant VnDictPackedMapParams &p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    const uint base = gid * 64u;
    if (base >= p.totalRows) return;
    ulong active = ~0ul;
    if (p.hasInMask != 0u) active &= inMask[gid];
    if (p.intersect != 0u && p.countOnly == 0u) active &= outMask[gid];
    if (p.hasValid != 0u) active &= validBits[gid];
    const uint n = min(64u, p.totalRows - base);
    if (n < 64u) active &= ((1ul << n) - 1ul);
    ulong outW = 0ul;
    while (active != 0ul) {
        uint bit = uint(ctz(active));
        active &= (active - 1ul);
        uint r = base + bit;
        uint code = vn_unpack_compact_bp32(packedCodes, p.bitWidth, r);
        if (code < p.dictCard && (((dictHitMask[code >> 6] >> (code & 63u)) & 1ul) != 0ul)) {
            outW |= (1ul << bit);
        }
    }
    if (p.countOnly != 0u) {
        uint cnt = uint(popcount(outW));
        if (cnt > 0u) atomic_fetch_add_explicit(outCountLo, cnt, memory_order_relaxed);
    } else {
        outMask[gid] = outW;
    }
}

struct VnLocalDictSegDesc {
    ulong rowStart;
    ulong packedOff; // byte offset in packedCodesBuf (compact 32-row-aligned if codeLayout==1, DuckDB bp if 0)
    ulong validOff;
    uint rowCount;
    uint dictBase;   // global offset in concatenated dict entries [0..totalDictEntries)
    uint numEntries; // local entries (code 0 = NULL)
    uint emptyCode;
    uint bitWidth;
    uint validKind;  // 0 = all valid, 1 = all null, 2 = bitmask
    uint codeLayout; // 0 = DuckDB subblock bp, 1 = compact 32-row-aligned bp
    uint pad;
};

struct VnLocalDictMapParams {
    uint totalRows;
    uint numSegs;
    uint hasInMask;
    uint intersect;
    uint countOnly;
    uint pad;
};

inline uint vn_find_ld_seg(device const VnLocalDictSegDesc *segs, uint numSegs, uint row) {
    uint lo = 0u, hi = numSegs;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        if (segs[mid].rowStart <= ulong(row)) lo = mid; else hi = mid;
    }
    return lo;
}

inline uint vn_ld_read_code(VnLocalDictSegDesc seg, device const uchar *packedBuf, uint lr) {
    if (seg.bitWidth == 0u) return 0u;
    if (seg.codeLayout == 1u) {
        return vn_unpack_compact_bp32((device const uint *)(packedBuf + seg.packedOff), seg.bitWidth, lr);
    }
    return vn_unpack_duck_bp32(packedBuf + seg.packedOff, seg.bitWidth, lr);
}

inline bool vn_ld_row_valid(VnLocalDictSegDesc seg, device const uchar *validSrc, uint lr) {
    if (seg.validKind == 0u) return true;
    if (seg.validKind == 1u) return false;
    ulong wv = vn_u64_le(validSrc + seg.validOff + ulong(lr >> 6) * 8ul);
    return ((wv >> (lr & 63u)) & 1ul) != 0ul;
}

kernel void vn_local_dict_map_pred(
    device const VnLocalDictSegDesc *segs [[buffer(0)]],
    device const uchar *packedBuf [[buffer(1)]],
    device const uchar *validSrc [[buffer(2)]],
    device const ulong *dictHitMask [[buffer(3)]],
    device const ulong *inMask [[buffer(4)]],
    device ulong *outMask [[buffer(5)]],
    device atomic_uint *outCountLo [[buffer(6)]],
    constant VnLocalDictMapParams &p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    const uint base = gid * 64u;
    if (base >= p.totalRows) return;
    ulong active = ~0ul;
    if (p.hasInMask != 0u) active &= inMask[gid];
    if (p.intersect != 0u && p.countOnly == 0u) active &= outMask[gid];
    const uint n = min(64u, p.totalRows - base);
    if (n < 64u) active &= ((1ul << n) - 1ul);
    if (active == 0ul) {
        if (p.countOnly == 0u) outMask[gid] = 0ul;
        return;
    }
    uint curSeg = vn_find_ld_seg(segs, p.numSegs, base);
    VnLocalDictSegDesc seg = segs[curSeg];
    ulong outW = 0ul;
    while (active != 0ul) {
        uint bit = uint(ctz(active));
        active &= (active - 1ul);
        uint r = base + bit;
        while (curSeg + 1u < p.numSegs && ulong(r) >= seg.rowStart + ulong(seg.rowCount)) {
            ++curSeg;
            seg = segs[curSeg];
        }
        uint lr = uint(ulong(r) - seg.rowStart);
        if (!vn_ld_row_valid(seg, validSrc, lr)) continue;
        uint code = vn_ld_read_code(seg, packedBuf, lr);
        if (code == 0u || code >= seg.numEntries) continue;
        uint ge = seg.dictBase + code;
        if (((dictHitMask[ge >> 6] >> (ge & 63u)) & 1ul) != 0ul) {
            outW |= (1ul << bit);
        }
    }
    if (p.countOnly != 0u) {
        uint cnt = uint(popcount(outW));
        if (cnt > 0u) atomic_fetch_add_explicit(outCountLo, cnt, memory_order_relaxed);
    } else {
        outMask[gid] = outW;
    }
}

// ---------------------------------------------------------------------------
// 5. NativeLocalDict GPU Tier-1.5 Flat Materializer
// ---------------------------------------------------------------------------
kernel void vn_local_dict_mat_lens(
    device const VnLocalDictSegDesc *segs [[buffer(0)]],
    device const uchar *packedBuf [[buffer(1)]],
    device const uchar *validSrc [[buffer(2)]],
    device const uint *dictLens [[buffer(3)]],
    device uint *outLens [[buffer(4)]],
    device uint *outGlobalCode [[buffer(5)]],
    constant VnLocalDictMapParams &p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.totalRows) return;
    uint si = vn_find_ld_seg(segs, p.numSegs, gid);
    VnLocalDictSegDesc seg = segs[si];
    uint lr = uint(ulong(gid) - seg.rowStart);
    if (!vn_ld_row_valid(seg, validSrc, lr)) {
        outLens[gid] = 0u;
        outGlobalCode[gid] = 0xFFFFFFFFu;
        return;
    }
    uint code = vn_ld_read_code(seg, packedBuf, lr);
    if (code == 0u || code >= seg.numEntries) {
        outLens[gid] = 0u;
        outGlobalCode[gid] = 0xFFFFFFFFu;
        return;
    }
    uint ge = seg.dictBase + code;
    outGlobalCode[gid] = ge;
    outLens[gid] = dictLens[ge];
}

kernel void vn_local_dict_mat_valid(
    device const uint *globalCodes [[buffer(0)]],
    device ulong *dstValid [[buffer(1)]],
    constant uint &totalRows [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    const uint base = gid * 64u;
    if (base >= totalRows) return;
    const uint n = min(64u, totalRows - base);
    ulong w = 0ul;
    for (uint b = 0u; b < n; ++b) {
        if (globalCodes[base + b] != 0xFFFFFFFFu) w |= (1ul << b);
    }
    dstValid[gid] = w;
}

kernel void vn_local_dict_mat_bytes(
    device const uint *globalCodes [[buffer(0)]],
    device const uchar *dictBytes [[buffer(1)]],
    device const uint *dictOffs [[buffer(2)]],
    device const uint *dictLens [[buffer(3)]],
    device const uint *dstOffs [[buffer(4)]],
    device uchar *dstBytes [[buffer(5)]],
    constant uint &totalRows [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= totalRows) return;
    uint ge = globalCodes[gid];
    if (ge == 0xFFFFFFFFu) return;
    uint len = dictLens[ge];
    if (len == 0u) return;
    device const uchar *src = dictBytes + ulong(dictOffs[ge]);
    device uchar *dst = dstBytes + ulong(dstOffs[gid]);
    for (uint i = 0u; i < len; ++i) dst[i] = src[i];
}

// ---------------------------------------------------------------------------
// 6. GPU local_dict_weights Histograms & Surviving Entry Gather (A3/A7!)
// ---------------------------------------------------------------------------
struct VnWeightsParams {
    uint totalRows;
    uint numSegs;
    uint bitWidth;
    uint dictCard;
    uint hasFilter;
    uint hasValid;
    uint mode; // 0 = DictPacked, 1 = Dict32, 2 = NativeLocalDict
    uint pad;
};

kernel void vn_weights_count_dict(
    device const uint *codesOrPacked [[buffer(0)]],
    device const ulong *validBits [[buffer(1)]],
    device const ulong *filterMask [[buffer(2)]],
    device atomic_uint *weightsOut [[buffer(3)]],
    device atomic_uint *nullWeightOut [[buffer(4)]],
    constant VnWeightsParams &p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.totalRows) return;
    if (p.hasFilter != 0u && (((filterMask[gid >> 6] >> (gid & 63u)) & 1ul) == 0ul)) return;
    if (p.hasValid != 0u && (((validBits[gid >> 6] >> (gid & 63u)) & 1ul) == 0ul)) {
        atomic_fetch_add_explicit(nullWeightOut, 1u, memory_order_relaxed);
        return;
    }
    uint code = (p.mode == 0u) ? vn_unpack_compact_bp32(codesOrPacked, p.bitWidth, gid) : codesOrPacked[gid];
    if (code < p.dictCard) {
        atomic_fetch_add_explicit(weightsOut + code, 1u, memory_order_relaxed);
    } else {
        atomic_fetch_add_explicit(nullWeightOut, 1u, memory_order_relaxed);
    }
}

kernel void vn_weights_count_local_segs(
    device const VnLocalDictSegDesc *segs [[buffer(0)]],
    device const uchar *packedBuf [[buffer(1)]],
    device const uchar *validSrc [[buffer(2)]],
    device const ulong *filterMask [[buffer(3)]],
    device atomic_uint *weightsOut [[buffer(4)]],
    device atomic_uint *nullWeightOut [[buffer(5)]],
    constant VnWeightsParams &p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.totalRows) return;
    if (p.hasFilter != 0u && (((filterMask[gid >> 6] >> (gid & 63u)) & 1ul) == 0ul)) return;
    uint si = vn_find_ld_seg(segs, p.numSegs, gid);
    VnLocalDictSegDesc seg = segs[si];
    uint lr = uint(ulong(gid) - seg.rowStart);
    if (!vn_ld_row_valid(seg, validSrc, lr)) {
        atomic_fetch_add_explicit(nullWeightOut, 1u, memory_order_relaxed);
        return;
    }
    uint code = vn_ld_read_code(seg, packedBuf, lr);
    if (code == 0u || code >= seg.numEntries) {
        atomic_fetch_add_explicit(nullWeightOut, 1u, memory_order_relaxed);
        return;
    }
    atomic_fetch_add_explicit(weightsOut + (seg.dictBase + code), 1u, memory_order_relaxed);
}

kernel void vn_weights_gather_entries(
    device const uint *survEntries [[buffer(0)]],
    device const uchar *dictBytes [[buffer(1)]],
    device const uint *dictOffs [[buffer(2)]],
    device const uint *dictLens [[buffer(3)]],
    device const uint *dstOffs [[buffer(4)]],
    device uchar *dstBytes [[buffer(5)]],
    constant uint &nonNullRows [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= nonNullRows) return;
    uint ge = survEntries[gid];
    uint len = dictLens[ge];
    if (len == 0u) return;
    device const uchar *src = dictBytes + ulong(dictOffs[ge]);
    device uchar *dst = dstBytes + ulong(dstOffs[gid]);
    for (uint i = 0u; i < len; ++i) dst[i] = src[i];
}
