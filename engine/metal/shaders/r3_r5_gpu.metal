// SPDX-License-Identifier: Apache-2.0
// Native Metal 4 GPU Compute Shaders for R3/R5 Modules:
//   - Dynamic 2-column string ops (str_dyn_cmp2col)
//   - Extended aggregates ungrouped parallel reduction (ext_agg_reduce_part)
//   - Extended full-partition window functions (win_ext_full_part)
//   - Nested STRUCT canonical sort-key FNV-1a + SplitMix64 hashing (nested_struct_hash)
#include <metal_stdlib>
using namespace metal;

inline bool r3Bit(device const ulong *bits, uint r) {
    return ((bits[r >> 6u] >> (r & 63u)) & 1ul) != 0ul;
}

inline uint r3F32ToOrd(uint bits) {
    uint mag = bits & 0x7FFFFFFFu;
    if (mag == 0u) bits = 0u;
    if (mag > 0x7F800000u) bits = 0x7FC00000u;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

inline ulong r3F64ToOrd(ulong bits) {
    ulong mag = bits & 0x7FFFFFFFFFFFFFFFul;
    if (mag == 0ul) bits = 0ul;
    if (mag > 0x7FF0000000000000ul) bits = 0x7FF8000000000000ul;
    return (bits & 0x8000000000000000ul) ? ~bits : (bits ^ 0x8000000000000000ul);
}

inline ulong r3LoadOrd64(device const uchar *data, uint dtype, uint r) {
    switch (dtype) {
        case 0u: return ulong(long(((device const char *)data)[r])) ^ 0x8000000000000000ul;
        case 1u: return ulong(long(((device const short *)data)[r])) ^ 0x8000000000000000ul;
        case 2u: return ulong(long(((device const int *)data)[r])) ^ 0x8000000000000000ul;
        case 3u: return ulong(((device const long *)data)[r]) ^ 0x8000000000000000ul;
        case 4u: return ulong(((device const uchar *)data)[r]);
        case 5u: return ulong(((device const ushort *)data)[r]);
        case 6u: return ulong(((device const uint *)data)[r]);
        case 7u: return ((device const ulong *)data)[r];
        case 8u: return ulong(r3F32ToOrd(((device const uint *)data)[r]));
        case 9u: return r3F64ToOrd(((device const ulong *)data)[r]);
        case 10u: return ulong(((device const uchar *)data)[r] != 0u);
        default: return 0ul;
    }
}

inline ulong r3LoadRawU64(device const uchar *data, uint dtype, uint r) {
    switch (dtype) {
        case 0u: return ulong(long(((device const char *)data)[r]));
        case 1u: return ulong(long(((device const short *)data)[r]));
        case 2u: return ulong(long(((device const int *)data)[r]));
        case 3u: return ulong(((device const long *)data)[r]);
        case 4u: return ulong(((device const uchar *)data)[r]);
        case 5u: return ulong(((device const ushort *)data)[r]);
        case 6u: return ulong(((device const uint *)data)[r]);
        case 7u: return ((device const ulong *)data)[r];
        case 8u: return ulong(((device const uint *)data)[r]);
        case 9u: return ((device const ulong *)data)[r];
        case 10u: return ulong(((device const uchar *)data)[r] != 0u);
        default: return 0ul;
    }
}

// ============================================================================
// 1. Dynamic 2-column string ops (CONTAINS_2COL, PREFIX_2COL, SUFFIX_2COL, STRPOS_2COL)
// ============================================================================
struct StrDynCol {
    ulong data;
    ulong offs;
    ulong lens;
    ulong valid;
    ulong codes;
    ulong dictValid;
    uint isDict;
    uint dictCard;
    uint isScalar;
    uint pad;
};

struct StrDynCmpCfg {
    uint rows;
    uint mode; // 0=CONTAINS, 1=STRPOS, 2=PREFIX, 3=SUFFIX
    uint hasFilter;
    uint pad;
    StrDynCol hay;
    StrDynCol ndl;
};

inline bool r3ReadStr(StrDynCol c, uint row,
                      thread device const uchar *&ptrOut, thread uint &lenOut) {
    uint r = c.isScalar ? 0u : row;
    if (c.valid && !r3Bit((device const ulong *)c.valid, r)) return false;
    uint entry = r;
    if (c.isDict) {
        uint code = ((device const uint *)c.codes)[r];
        if (code == 0xFFFFFFFFu || code >= c.dictCard) return false;
        if (c.dictValid && !r3Bit((device const ulong *)c.dictValid, code)) return false;
        entry = code;
    }
    device const uint *offs = (device const uint *)c.offs;
    uint off = offs[entry];
    uint len = c.lens ? ((device const uint *)c.lens)[entry] : (offs[entry + 1u] - off);
    ptrOut = (len > 0u && c.data) ? ((device const uchar *)c.data + off) : nullptr;
    lenOut = len;
    return true;
}

inline int r3FindNeedle(device const uchar *hay, uint hlen,
                        device const uchar *ndl, uint nlen) {
    if (nlen == 0u) return 0;
    if (nlen > hlen) return -1;
    uchar first = ndl[0];
    uint lim = hlen - nlen;
    for (uint i = 0u; i <= lim; ++i) {
        if (hay[i] != first) continue;
        bool eq = true;
        for (uint j = 1u; j < nlen; ++j) {
            if (hay[i + j] != ndl[j]) { eq = false; break; }
        }
        if (eq) return int(i);
    }
    return -1;
}

kernel void str_dyn_cmp2col(device const ulong *filterBits [[buffer(0)]],
                            device uchar *outData [[buffer(1)]],
                            device uint *outValidU32 [[buffer(2)]],
                            device atomic_uint *anyNullFlag [[buffer(3)]],
                            constant StrDynCmpCfg &cfg [[buffer(4)]],
                            uint r [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    bool inRange = (r < cfg.rows);
    bool ok = inRange && (!cfg.hasFilter || r3Bit(filterBits, r));
    device const uchar *hp = nullptr;
    device const uchar *np = nullptr;
    uint hlen = 0u, nlen = 0u;
    if (ok) {
        ok = r3ReadStr(cfg.hay, r, hp, hlen) && r3ReadStr(cfg.ndl, r, np, nlen);
    }
    if (inRange) {
        if (!ok) {
            if (cfg.mode == 1u) ((device long *)outData)[r] = 0l;
            else outData[r] = 0u;
        } else if (nlen == 0u) {
            if (cfg.mode == 1u) ((device long *)outData)[r] = 1l;
            else outData[r] = 1u;
        } else if (cfg.mode == 2u) {
            bool eq = (nlen <= hlen);
            for (uint j = 0u; eq && j < nlen; ++j) if (hp[j] != np[j]) eq = false;
            outData[r] = eq ? 1u : 0u;
        } else if (cfg.mode == 3u) {
            bool eq = (nlen <= hlen);
            uint base = eq ? (hlen - nlen) : 0u;
            for (uint j = 0u; eq && j < nlen; ++j) if (hp[base + j] != np[j]) eq = false;
            outData[r] = eq ? 1u : 0u;
        } else if (cfg.mode == 0u) {
            outData[r] = (r3FindNeedle(hp, hlen, np, nlen) >= 0) ? 1u : 0u;
        } else {
            int mp = r3FindNeedle(hp, hlen, np, nlen);
            if (mp < 0) {
                ((device long *)outData)[r] = 0l;
            } else {
                uint cp = 0u;
                for (uint i = 0u; i < uint(mp); ++i) cp += uint((hp[i] & 0xC0u) != 0x80u);
                ((device long *)outData)[r] = long(cp + 1u);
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

// ============================================================================
// 2. Extended Aggregates Ungrouped Parallel Block Reduction (ext_agg_reduce_part)
// ============================================================================
struct ExtAggPart {
    ulong acc;      // BIT_AND/OR/XOR / BOOL_AND/OR / COUNT / bestOrd
    ulong cnt;      // non-null row count in block
    uint bestRow;   // winning row index for MIN/MAX/ARG_MIN*/ARG_MAX*
    uint pad;
};

struct ExtAggGpuCfg {
    uint rows;
    uint op;        // 0=CNT*,1=CNT,2=BIT_AND,3=BIT_OR,4=BIT_XOR,5=BOOL_AND,6=BOOL_OR,7=MIN/ARG_MIN,8=MAX/ARG_MAX
    uint valDtype;
    uint ordDtype;
    uint hasValValid;
    uint hasOrdValid;
    uint hasGlobalMask;
    uint hasAggMask;
    uint isArg;
    uint allowNullVal;
    uint pad0;
    uint pad1;
};

kernel void ext_agg_reduce_part(device const uchar *valData [[buffer(0)]],
                                device const ulong *valValid [[buffer(1)]],
                                device const uchar *ordData [[buffer(2)]],
                                device const ulong *ordValid [[buffer(3)]],
                                device const ulong *globalMask [[buffer(4)]],
                                device const ulong *aggMask [[buffer(5)]],
                                device ExtAggPart *partials [[buffer(6)]],
                                constant ExtAggGpuCfg &cfg [[buffer(7)]],
                                uint bid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint nGroups [[threadgroups_per_grid]]) {
    threadgroup ulong sAcc[256];
    threadgroup ulong sCnt[256];
    threadgroup uint sRow[256];

    ulong acc = (cfg.op == 2u) ? ~0ul : ((cfg.op == 5u) ? 1ul : ((cfg.op == 7u) ? ~0ul : 0ul));
    ulong cnt = 0ul;
    uint bestRow = 0xFFFFFFFFu;
    const uint stride = nGroups * 256u;

    for (uint r = bid * 256u + tid; r < cfg.rows; r += stride) {
        if (cfg.hasGlobalMask && !r3Bit(globalMask, r)) continue;
        if (cfg.hasAggMask && !r3Bit(aggMask, r)) continue;
        if (cfg.op == 0u) {
            ++cnt;
            continue;
        }
        bool vOk = !cfg.hasValValid || r3Bit(valValid, r);
        if (cfg.isArg) {
            bool oOk = !cfg.hasOrdValid || r3Bit(ordValid, r);
            if (!oOk || (!cfg.allowNullVal && !vOk)) continue;
            ulong ord = r3LoadOrd64(ordData, cfg.ordDtype, r);
            if (cnt == 0ul ||
                (cfg.op == 7u ? (ord < acc || (ord == acc && r < bestRow))
                              : (ord > acc || (ord == acc && r < bestRow)))) {
                acc = ord;
                bestRow = r;
            }
            ++cnt;
            continue;
        }
        if (!vOk) continue;
        if (cfg.op == 1u) {
            ++cnt;
        } else if (cfg.op == 2u) {
            acc &= r3LoadRawU64(valData, cfg.valDtype, r);
            ++cnt;
        } else if (cfg.op == 3u) {
            acc |= r3LoadRawU64(valData, cfg.valDtype, r);
            ++cnt;
        } else if (cfg.op == 4u) {
            acc ^= r3LoadRawU64(valData, cfg.valDtype, r);
            ++cnt;
        } else if (cfg.op == 5u) {
            acc = (acc != 0ul && r3LoadRawU64(valData, cfg.valDtype, r) != 0ul) ? 1ul : 0ul;
            ++cnt;
        } else if (cfg.op == 6u) {
            acc = (acc != 0ul || r3LoadRawU64(valData, cfg.valDtype, r) != 0ul) ? 1ul : 0ul;
            ++cnt;
        } else {
            ulong ord = r3LoadOrd64(valData, cfg.valDtype, r);
            if (cnt == 0ul ||
                (cfg.op == 7u ? (ord < acc || (ord == acc && r < bestRow))
                              : (ord > acc || (ord == acc && r < bestRow)))) {
                acc = ord;
                bestRow = r;
            }
            ++cnt;
        }
    }

    sAcc[tid] = acc;
    sCnt[tid] = cnt;
    sRow[tid] = bestRow;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            ulong c0 = sCnt[tid], c1 = sCnt[tid + off];
            if (c1 > 0ul) {
                if (c0 == 0ul) {
                    sAcc[tid] = sAcc[tid + off];
                    sRow[tid] = sRow[tid + off];
                } else if (cfg.op == 2u) {
                    sAcc[tid] &= sAcc[tid + off];
                } else if (cfg.op == 3u) {
                    sAcc[tid] |= sAcc[tid + off];
                } else if (cfg.op == 4u) {
                    sAcc[tid] ^= sAcc[tid + off];
                } else if (cfg.op == 5u) {
                    sAcc[tid] = (sAcc[tid] != 0ul && sAcc[tid + off] != 0ul) ? 1ul : 0ul;
                } else if (cfg.op == 6u) {
                    sAcc[tid] = (sAcc[tid] != 0ul || sAcc[tid + off] != 0ul) ? 1ul : 0ul;
                } else if (cfg.op == 7u || cfg.op == 8u) {
                    ulong a0 = sAcc[tid], a1 = sAcc[tid + off];
                    uint r0 = sRow[tid], r1 = sRow[tid + off];
                    bool take1 = (cfg.op == 7u) ? (a1 < a0 || (a1 == a0 && r1 < r0))
                                                : (a1 > a0 || (a1 == a0 && r1 < r0));
                    if (take1) { sAcc[tid] = a1; sRow[tid] = r1; }
                }
                sCnt[tid] = c0 + c1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        partials[bid] = ExtAggPart{sAcc[0], sCnt[0], sRow[0], 0u};
    }
}

// ============================================================================
// 3. Extended Window Full-Partition Parallel Evaluator (win_ext_full_part)
// ============================================================================
struct WinExtFullCfg {
    uint numParts;
    uint funcKind;    // 0=MIN, 1=MAX, 2=MIN_ROW_ID, 3=MAX_ROW_ID, 4=COUNT_STAR, 5=COUNT
    uint valDtype;
    uint outDtype;
    uint hasValValid;
    uint hasFilter;
    uint pad0;
    uint pad1;
};

inline void r3WriteFixed(device uchar *outData, uint outDtype, uint row, ulong lo) {
    switch (outDtype) {
        case 0u: case 4u: case 10u: outData[row] = uchar(lo); break;
        case 1u: case 5u: ((device ushort *)outData)[row] = ushort(lo); break;
        case 2u: case 6u: case 8u: ((device uint *)outData)[row] = uint(lo); break;
        case 3u: case 7u: case 9u: ((device ulong *)outData)[row] = lo; break;
        default: break;
    }
}

kernel void win_ext_full_part(device const uint *ids [[buffer(0)]],
                              device const uint *partStarts [[buffer(1)]],
                              device const uint *partEnds [[buffer(2)]],
                              device const uchar *valData [[buffer(3)]],
                              device const ulong *valValid [[buffer(4)]],
                              device const ulong *filterValid [[buffer(5)]],
                              device uchar *outData [[buffer(6)]],
                              device uchar *outFlags [[buffer(7)]],
                              constant WinExtFullCfg &cfg [[buffer(8)]],
                              uint bid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    if (bid >= cfg.numParts) return;
    uint pStart = partStarts[bid];
    uint pEnd = partEnds[bid];

    threadgroup ulong sOrd[128];
    threadgroup ulong sCnt[128];
    threadgroup uint sRow[128];

    const bool isMax = (cfg.funcKind == 1u || cfg.funcKind == 3u);
    const bool isRowId = (cfg.funcKind == 2u || cfg.funcKind == 3u);
    const bool isCount = (cfg.funcKind == 4u || cfg.funcKind == 5u);

    ulong bestOrd = isMax ? 0ul : ~0ul;
    ulong cnt = 0ul;
    uint bestRow = 0xFFFFFFFFu;

    for (uint pos = pStart + tid; pos < pEnd; pos += 128u) {
        uint sr = ids[pos];
        if (cfg.hasFilter && !r3Bit(filterValid, sr)) continue;
        if (cfg.funcKind == 4u) {
            ++cnt;
            continue;
        }
        if (cfg.hasValValid && !r3Bit(valValid, sr)) continue;
        if (cfg.funcKind == 5u) {
            ++cnt;
            continue;
        }
        ulong ord = r3LoadOrd64(valData, cfg.valDtype, sr);
        if (cnt == 0ul || (isMax ? (ord > bestOrd || (ord == bestOrd && sr < bestRow))
                                 : (ord < bestOrd || (ord == bestOrd && sr < bestRow)))) {
            bestOrd = ord;
            bestRow = sr;
        }
        ++cnt;
    }

    sOrd[tid] = bestOrd;
    sCnt[tid] = cnt;
    sRow[tid] = bestRow;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 64u; off > 0u; off >>= 1u) {
        if (tid < off) {
            ulong c0 = sCnt[tid], c1 = sCnt[tid + off];
            if (c1 > 0ul) {
                if (!isCount) {
                    if (c0 == 0ul) {
                        sOrd[tid] = sOrd[tid + off];
                        sRow[tid] = sRow[tid + off];
                    } else {
                        ulong a0 = sOrd[tid], a1 = sOrd[tid + off];
                        uint r0 = sRow[tid], r1 = sRow[tid + off];
                        bool take1 = isMax ? (a1 > a0 || (a1 == a0 && r1 < r0))
                                           : (a1 < a0 || (a1 == a0 && r1 < r0));
                        if (take1) { sOrd[tid] = a1; sRow[tid] = r1; }
                    }
                }
                sCnt[tid] = c0 + c1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong finalCnt = sCnt[0];
    uint winRow = sRow[0];
    bool present = isCount || (finalCnt > 0ul);
    ulong outVal = 0ul;
    if (isCount) {
        outVal = finalCnt;
    } else if (present) {
        outVal = isRowId ? ulong(long(int(winRow))) : r3LoadRawU64(valData, cfg.valDtype, winRow);
    }

    for (uint pos = pStart + tid; pos < pEnd; pos += 128u) {
        uint dstRow = ids[pos];
        outFlags[dstRow] = present ? 1u : 0u;
        r3WriteFixed(outData, cfg.outDtype, dstRow, present ? outVal : 0ul);
    }
}

// ============================================================================
// 4. Nested STRUCT Canonical Sort-Key FNV-1a + SplitMix64 Hash (nested_struct_hash)
// ============================================================================
struct NestedFieldDesc {
    ulong data;
    ulong valid;
    uint dtype;
    uint pad;
};

struct NestedStructHashCfg {
    ulong parentValid;
    uint rows;
    uint numFields;
    NestedFieldDesc fields[8];
};

inline ulong r3FnvByte(ulong h, uchar b) {
    return (h ^ ulong(b)) * 1099511628211ul;
}
inline ulong r3FnvBeU32(ulong h, uint v) {
    h = r3FnvByte(h, uchar((v >> 24u) & 0xFFu));
    h = r3FnvByte(h, uchar((v >> 16u) & 0xFFu));
    h = r3FnvByte(h, uchar((v >> 8u) & 0xFFu));
    return r3FnvByte(h, uchar(v & 0xFFu));
}
inline ulong r3FnvBeU64(ulong h, ulong v) {
    h = r3FnvBeU32(h, uint(v >> 32u));
    return r3FnvBeU32(h, uint(v & 0xFFFFFFFFul));
}
inline ulong r3SplitMix64(ulong x) {
    x += 0x9e3779b97f4a7c15ul;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ul;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebul;
    return x ^ (x >> 31u);
}

kernel void nested_struct_hash(device ulong *hashesOut [[buffer(0)]],
                               constant NestedStructHashCfg &cfg [[buffer(1)]],
                               uint r [[thread_position_in_grid]]) {
    if (r >= cfg.rows) return;
    ulong h = 14695981039346656037ul;
    if (cfg.parentValid && !r3Bit((device const ulong *)cfg.parentValid, r)) {
        h = r3FnvByte(h, 0x02u);
        hashesOut[r] = r3SplitMix64(h);
        return;
    }
    h = r3FnvByte(h, 0x01u);
    for (uint c = 0u; c < cfg.numFields; ++c) {
        NestedFieldDesc f = cfg.fields[c];
        if (f.valid && !r3Bit((device const ulong *)f.valid, r)) {
            h = r3FnvByte(h, 0x02u);
            continue;
        }
        h = r3FnvByte(h, 0x01u);
        device const uchar *p = (device const uchar *)f.data;
        switch (f.dtype) {
            case 10u: h = r3FnvByte(h, p[r] ? 1u : 0u); break;
            case 4u:  h = r3FnvByte(h, p[r]); break;
            case 0u:  h = r3FnvByte(h, uchar(p[r] ^ 0x80u)); break;
            case 1u: {
                ushort u = ushort(((device const short *)p)[r]) ^ 0x8000u;
                h = r3FnvByte(h, uchar(u >> 8u));
                h = r3FnvByte(h, uchar(u & 0xFFu));
                break;
            }
            case 5u: {
                ushort u = ((device const ushort *)p)[r];
                h = r3FnvByte(h, uchar(u >> 8u));
                h = r3FnvByte(h, uchar(u & 0xFFu));
                break;
            }
            case 2u:  h = r3FnvBeU32(h, uint(((device const int *)p)[r]) ^ 0x80000000u); break;
            case 6u:  h = r3FnvBeU32(h, ((device const uint *)p)[r]); break;
            case 3u:  h = r3FnvBeU64(h, ulong(((device const long *)p)[r]) ^ 0x8000000000000000ul); break;
            case 7u:  h = r3FnvBeU64(h, ((device const ulong *)p)[r]); break;
            case 8u: {
                uint bits = ((device const uint *)p)[r];
                uint mag = bits & 0x7FFFFFFFu;
                uint u = (mag > 0x7F800000u) ? 0xFFFFFFFFu
                       : (mag == 0u ? 0x80000000u
                                    : ((bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u)));
                h = r3FnvBeU32(h, u);
                break;
            }
            case 9u: {
                ulong bits = ((device const ulong *)p)[r];
                ulong mag = bits & 0x7FFFFFFFFFFFFFFFul;
                ulong u = (mag > 0x7FF0000000000000ul) ? ~0ul
                        : (mag == 0ul ? 0x8000000000000000ul
                                      : ((bits & 0x8000000000000000ul) ? ~bits : (bits ^ 0x8000000000000000ul)));
                h = r3FnvBeU64(h, u);
                break;
            }
            case 12u: {
                device const ulong *p128 = (device const ulong *)p;
                h = r3FnvBeU64(h, p128[ulong(r) * 2ul + 1ul] ^ 0x8000000000000000ul);
                h = r3FnvBeU64(h, p128[ulong(r) * 2ul]);
                break;
            }
            default: break;
        }
    }
    hashesOut[r] = r3SplitMix64(h);
}
