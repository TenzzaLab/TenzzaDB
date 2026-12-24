// Metal 4 Zero-Materialization Star-Join -> Aggregation Engine (1..8 stages,
// ungrouped + grouped, inline multi-table expression VM, direct indexed row IDs,
// lock-free 32-bit atomic_uint hash tables — 100% Metal 4 memory-model safe).

struct ZmColDesc {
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
    uint tableIdx;
    uint allowNullId;
    uint baseRows;
};

struct ZmStageDesc {
    ulong headsAddr;
    ulong linksAddr;
    ulong bTagAddr;
    ulong bMatchedAddr;
    ulong bloomAddr;
    uint builds;
    uint stride;
    uint kind;       // 0=INNER, 1=LEFT, 2=RIGHT, 4=SEMI, 5=ANTI, 6=MARK
    uint bucketMask;
    uint nullSafe;
    uint useDedup;
    uint bloomMask;
    uint pad0;
    uint bCol[4];
    uint pCol[4];
};

struct ZmKeySpec {
    uint colIdx;
    uint exprIdx;    // 0xFFFFFFFFu if direct column
    uint dtype;
    uint tableIdx;
    uint outDtype;
    uint bitWidth;   // packed width in 32-bit key mode (0 if single-table rep mode)
};

struct ZmAggDesc {
    ulong outData;
    ulong outValid;
    ulong outAvg;
    uint op;         // 0=COUNT*, 1=COUNT, 2=SUM_I128, 3=SUM_F64, 4=AVG, 5=MIN, 6=MAX
    uint colIdx;
    uint inDtype;
    uint outDtype;
    uint accOff;     // u32 word offset (each agg uses 6 words: w0,w1,w2,w3,cntLo,cntHi)
    uint exprIdx;    // 0xFFFFFFFFu if direct column
    uint checked;    // 1 if checked I128
    uint pad;
};

struct ZmCfg {
    ulong globalMask;
    uint probes;
    uint numStages;
    uint numKeys;
    uint numAggs;
    uint accWords;
    uint htCap;
    uint capGroups;
    uint residualExprIdx; // 0xFFFFFFFFu if none
    uint mode;            // 0=ungrouped, 1=packed32_keys, 2=single_table_rep
    uint flags;           // bit0=hasMin, bit1=hasMax, bit2=hasGlobalMask
    uint keyTableIdx;     // owning table idx for mode 2 (single_table_rep)
    uint numBlocks;       // number of threadgroups for mode 0 partial output
    ZmKeySpec keys[8];
    ZmAggDesc aggs[8];
    ulong outKeyData[8];
    ulong outKeyValid[8];
};

constant uint kZmEmptyKey32 = 0x80000001u;

inline bool zmBit(ulong addr, uint idx) {
    if (addr == 0ul) return true;
    device const ulong *p = (device const ulong *)addr;
    return ((p[idx >> 6u] >> (idx & 63u)) & 1ul) != 0ul;
}

inline int zmResolveRow(ZmColDesc col, int logicalRow) {
    if (logicalRow < 0) return -1;
    uint r = uint(logicalRow);
    if (col.indexedIds != 0ul) {
        int mapped = ((device const int *)col.indexedIds)[r];
        if (mapped < 0) return -1;
        r = uint(mapped);
    }
    return (r < col.baseRows) ? int(r) : -1;
}

inline ulong zmLoadFixedComp(ZmColDesc col, uint row) {
    const uint bw = col.byteCount & 0xFFu;
    if (bw == 0u) return col.offs;
    if (bw <= 31u) {
        uint bp = (row & 31u) * bw;
        device const uint *pw = ((device const uint *)col.data) + ulong(row >> 5u) * ulong(bw) + (bp >> 5u);
        uint dl = uint((ulong(pw[0]) | (ulong(pw[1]) << 32u)) >> (bp & 31u)) & ((1u << bw) - 1u);
        return col.offs + ulong(dl);
    }
    uint blk = row >> 5u;
    uint lane = row & 31u;
    device const uint *w = ((device const uint *)col.data) + ulong(blk) * ulong(bw);
    uint bitPos = lane * bw;
    uint widx = bitPos >> 5u;
    uint sh = bitPos & 31u;
    ulong delta = ulong(w[widx]) >> sh;
    if (sh + bw > 32u) delta |= ulong(w[widx + 1u]) << (32u - sh);
    if (sh + bw > 64u) delta |= ulong(w[widx + 2u]) << (64u - sh);
    if (bw < 64u) delta &= ((1ul << bw) - 1ul);
    ulong val = col.offs + delta;
    uint sw = (col.byteCount >> 8u) & 0xFFu;
    bool sgn = (col.byteCount & 0x10000u) != 0u;
    if (sw == 1u) return sgn ? as_type<ulong>(long(char(val))) : ulong(uchar(val));
    if (sw == 2u) return sgn ? as_type<ulong>(long(short(val))) : ulong(ushort(val));
    if (sw == 4u) return sgn ? as_type<ulong>(long(int(val))) : ulong(uint(val));
    return val;
}

inline ulong zmLoadScalarRaw(ZmColDesc col, int logicalRow, thread bool &valid) {
    int phys = zmResolveRow(col, logicalRow);
    if (phys < 0) { valid = false; return 0ul; }
    uint row = uint(phys);
    valid = zmBit(col.valid, row);
    if (!valid) return 0ul;
    if (col.isDict == 2u) return zmLoadFixedComp(col, row);
    device const uchar *p = (device const uchar *)col.data;
    switch (col.dtype) {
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

inline bool zmLoadVarcharSpan(ZmColDesc col, int logicalRow, thread uint &beg, thread uint &len) {
    int phys = zmResolveRow(col, logicalRow);
    if (phys < 0) return false;
    uint row = uint(phys);
    if (!zmBit(col.valid, row)) return false;
    uint idx = row;
    if (col.isDict) {
        device const uint *codes = (device const uint *)col.codes;
        idx = codes[row];
        if (idx == 0xFFFFFFFFu) return false;
        if (col.dictValid && !zmBit(col.dictValid, idx)) return false;
    }
    device const uint *offs = (device const uint *)col.offs;
    device const uint *lens = (device const uint *)col.lens;
    beg = offs[idx];
    len = lens ? lens[idx] : (offs[idx + 1u] - beg);
    return true;
}

inline ulong zmHashMix(ulong h, ulong v) {
    v += 0x9e3779b97f4a7c15ul;
    v = (v ^ (v >> 30u)) * 0xbf58476d1ce4e5b9ul;
    v = (v ^ (v >> 27u)) * 0x94d049bb133111ebul;
    v ^= v >> 31u;
    h ^= v + 0x9e3779b97f4a7c15ul + (h << 6u) + (h >> 2u);
    return h;
}

inline ulong zmHashStr(ulong dataAddr, uint byteCount, uint beg, uint len) {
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
    }
    for (; i < len; ++i) {
        h = (h ^ ulong(data[beg + i])) * 0x100000001b3ul;
    }
    h = (h ^ (h >> 33u)) * 0xff51afd7ed558ccdul;
    h = (h ^ (h >> 33u)) * 0xc4ceb9fe1a85ec53ul;
    return h ^ (h >> 33u);
}

inline ulong zmHashStageKeys(device const ZmColDesc *cols, thread const uint *colIdxs, uint stride,
                             thread const int *rids, bool isBuild, uint buildRow, uint nullSafe,
                             thread bool &hasUnknown, thread ulong *cVal, thread uint *cBeg,
                             thread uint *cLen, thread uint &vMask) {
    ulong h = 0x517cc1b727220a95ul;
    hasUnknown = false;
    vMask = 0u;
    for (uint s = 0u; s < stride; ++s) {
        ZmColDesc col = cols[colIdxs[s]];
        int lrow = isBuild ? int(buildRow) : rids[col.tableIdx];
        if (col.dtype == 11u) {
            uint beg = 0u, len = 0u;
            bool v = zmLoadVarcharSpan(col, lrow, beg, len);
            if (!v) {
                if ((nullSafe & (1u << s)) == 0u) hasUnknown = true;
                h = zmHashMix(h, 0xDEADBEEFul + ulong(s));
            } else {
                vMask |= (1u << s);
                cBeg[s] = beg;
                cLen[s] = len;
                h = zmHashMix(h, zmHashStr(col.data, col.byteCount, beg, len));
            }
        } else {
            bool v = false;
            ulong kv = zmLoadScalarRaw(col, lrow, v);
            if (!v) {
                if ((nullSafe & (1u << s)) == 0u) hasUnknown = true;
                h = zmHashMix(h, 0xDEADBEEFul + ulong(s));
            } else {
                vMask |= (1u << s);
                cVal[s] = kv;
                h = zmHashMix(h, kv);
            }
        }
    }
    return h;
}

inline bool zmStageKeyMatchesBuild(device const ZmColDesc *cols, thread const uint *bColIdxs,
                                   thread const uint *pColIdxs, uint stride, uint bRow, uint nullSafe,
                                   thread const ulong *pVal, thread const uint *pBeg,
                                   thread const uint *pLen, uint pValidMask) {
    for (uint s = 0u; s < stride; ++s) {
        bool pv = ((pValidMask >> s) & 1u) != 0u;
        ZmColDesc bc = cols[bColIdxs[s]];
        if (bc.dtype == 11u) {
            uint bb = 0u, bl = 0u;
            bool bv = zmLoadVarcharSpan(bc, int(bRow), bb, bl);
            if (!bv || !pv) {
                if (!bv && !pv && ((nullSafe & (1u << s)) != 0u)) continue;
                return false;
            }
            if (bl != pLen[s]) return false;
            ZmColDesc pc = cols[pColIdxs[s]];
            device const uchar *bd = (device const uchar *)bc.data;
            device const uchar *pd = (device const uchar *)pc.data;
            for (uint i = 0u; i < bl; ++i) {
                if (bd[bb + i] != pd[pBeg[s] + i]) return false;
            }
        } else {
            bool bv = false;
            ulong bval = zmLoadScalarRaw(bc, int(bRow), bv);
            if (!bv || !pv) {
                if (!bv && !pv && ((nullSafe & (1u << s)) != 0u)) continue;
                return false;
            }
            if (bval != pVal[s]) return false;
        }
    }
    return true;
}

kernel void zm_stage_build(device const ZmColDesc *cols [[buffer(0)]],
                           device const ZmStageDesc *stages [[buffer(1)]],
                           device atomic_uint *status [[buffer(2)]],
                           constant uint &stageIdx [[buffer(3)]],
                           uint row [[thread_position_in_grid]]) {
    ZmStageDesc st = stages[stageIdx];
    if (row >= st.builds) return;
    uint bCols[4] = {st.bCol[0], st.bCol[1], st.bCol[2], st.bCol[3]};
    int dummyRids[1] = {0};
    bool unk = false;
    ulong cVal[4]{};
    uint cBeg[4]{}, cLen[4]{};
    uint vMask = 0u;
    ulong h = zmHashStageKeys(cols, bCols, st.stride, dummyRids, true, row, st.nullSafe,
                              unk, cVal, cBeg, cLen, vMask);
    if (unk) {
        atomic_store_explicit(status + 3, 1u, memory_order_relaxed);
        return;
    }
    uint tag = uint(h >> 32u);
    if (tag == 0u) tag = 1u;
    if (st.bloomAddr != 0ul) {
        device atomic_uint *blm = (device atomic_uint *)st.bloomAddr;
        uint b1 = uint(h) & st.bloomMask;
        uint b2 = uint(h >> 21u) & st.bloomMask;
        atomic_fetch_or_explicit(&blm[b1 >> 5u], 1u << (b1 & 31u), memory_order_relaxed);
        atomic_fetch_or_explicit(&blm[b2 >> 5u], 1u << (b2 & 31u), memory_order_relaxed);
    }
    device atomic_uint *heads = (device atomic_uint *)st.headsAddr;
    device atomic_uint *bTag = (device atomic_uint *)st.bTagAddr;
    if (st.useDedup != 0u) {
        if (atomic_load_explicit(status + 2, memory_order_relaxed) != 0u) return;
        uint slot = uint(h) & st.bucketMask;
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
            uint tg = atomic_load_explicit(&bTag[slot], memory_order_relaxed);
            if (tg == 0u || tg == tag) {
                if (zmStageKeyMatchesBuild(cols, bCols, bCols, st.stride, owner - 1u, st.nullSafe,
                                           cVal, cBeg, cLen, vMask)) {
                    return;
                }
            }
            slot = (slot + 1u) & st.bucketMask;
        }
        atomic_store_explicit(status + 2, 1u, memory_order_relaxed);
        return;
    }
    atomic_store_explicit(&bTag[row], tag, memory_order_relaxed);
    uint bucket = uint(h) & st.bucketMask;
    uint prev = atomic_exchange_explicit(&heads[bucket], row + 1u, memory_order_relaxed);
    device uint *links = (device uint *)st.linksAddr;
    links[row] = prev;
}

kernel void zm_init_keys32(device uint *htKey [[buffer(0)]],
                           constant uint &cap [[buffer(1)]],
                           uint slot [[thread_position_in_grid]]) {
    if (slot < cap) htKey[slot] = kZmEmptyKey32;
}

// ============================================================================
// Inline Multi-Table Expression VM Evaluator (exact match to expr_vm.metal)
// ============================================================================
inline VmValue zmLoadVmCol(device const ZmColDesc *cols, uint colIdx, thread const int *rids) {
    ZmColDesc col = cols[colIdx];
    int lrow = rids[col.tableIdx];
    int phys = zmResolveRow(col, lrow);
    if (phys < 0) return VmValue{{0ul, 0l}, col.dtype, false, false};
    uint row = uint(phys);
    if (!zmBit(col.valid, row)) return VmValue{{0ul, 0l}, col.dtype, false, false};
    VmValue value{{0ul, 0l}, col.dtype, true, false};
    if (col.isDict == 2u) {
        ulong v = zmLoadFixedComp(col, row);
        bool sgn = (col.dtype <= 3u);
        value.bits = sgn ? i128_from_i64(as_type<long>(v)) : MetalI128{v, 0L};
        return value;
    }
    device const uchar *data = (device const uchar *)col.data;
    switch (col.dtype) {
        case 0u: value.bits = i128_from_i64(long(((device const char *)data)[row])); break;
        case 1u: value.bits = i128_from_i64(long(((device const short *)data)[row])); break;
        case 2u: value.bits = i128_from_i64(long(((device const int *)data)[row])); break;
        case 3u: value.bits = i128_from_i64(((device const long *)data)[row]); break;
        case 4u: case 10u: value.bits.lo = ulong(data[row]); break;
        case 5u: value.bits.lo = ulong(((device const ushort *)data)[row]); break;
        case 6u: case 8u: value.bits.lo = ulong(((device const uint *)data)[row]); break;
        case 7u: case 9u: value.bits.lo = ((device const ulong *)data)[row]; break;
        case 11u: {
            uint beg = 0u, len = 0u;
            if (!zmLoadVarcharSpan(col, lrow, beg, len)) { value.valid = false; break; }
            value.bits = MetalI128{col.data + ulong(beg), long(len)};
            break;
        }
        case 12u: value.bits = ((device const MetalI128 *)data)[row]; break;
        default: value.valid = false; break;
    }
    return value;
}

inline uchar zmPoolByte(device const uchar *pool, MetalI128 slice, uint pos) {
    return slice.lo < 256ul ? pool[slice.lo + pos]
                            : ((device const uchar *)slice.lo)[pos];
}

inline int zmVmCompare(VmValue lhs, VmValue rhs, device const uchar *pool) {
    if (lhs.type == 11u) {
        uint mn = uint(min(lhs.bits.hi, rhs.bits.hi));
        for (uint pos = 0u; pos < mn; ++pos) {
            int diff = int(zmPoolByte(pool, lhs.bits, pos)) - int(zmPoolByte(pool, rhs.bits, pos));
            if (diff) return diff;
        }
        return int(lhs.bits.hi > rhs.bits.hi) - int(lhs.bits.hi < rhs.bits.hi);
    }
    if (vmFloat(lhs.type) || vmFloat(rhs.type)) return f64_cmp_total_order(vmDouble(lhs), vmDouble(rhs));
    return i128_cmp(lhs.bits, rhs.bits);
}

inline VmValue zmVmApply(VmInstruction ins, VmValue lhs, VmValue rhs, VmValue third,
                         device const uchar *pool) {
    uint op = ins.op;
    if (op == 17u) return lhs.error ? lhs : lhs.valid && vmTruth(lhs) ? rhs : third;
    if (op == 24u) return lhs;
    if (op == 25u) return lhs.valid || lhs.error ? lhs : rhs;
    if (lhs.error || rhs.error || third.error) return VmValue{{0ul, 0l}, 0u, false, true};
    if (op == 35u || op == 36u) return vmInt(lhs.valid == (op == 36u));
    if (op >= 77u && op <= 80u) return vmInt((lhs.valid && vmTruth(lhs) == bool(op & 1u)) != (op >= 79u));
    if (op == 13u || op == 14u) {
        bool decisive = (op == 14u);
        if ((lhs.valid && vmTruth(lhs) == decisive) || (rhs.valid && vmTruth(rhs) == decisive)) return vmInt(decisive);
        return (lhs.valid && rhs.valid) ? vmInt(!decisive) : VmValue{{0ul, 0l}, 0u, false, false};
    }
    if (op == 74u || op == 75u) {
        bool eq = (lhs.valid == rhs.valid) && (!lhs.valid || zmVmCompare(lhs, rhs, pool) == 0);
        return vmInt(eq == (op == 75u));
    }
    if (op == 66u || op == 67u) {
        if (!lhs.valid) return rhs;
        if (!rhs.valid) return lhs;
        return (zmVmCompare(lhs, rhs, pool) > 0) == (op == 66u) ? lhs : rhs;
    }
    if (!lhs.valid) return VmValue{{0ul, 0l}, 0u, false, false};
    if (op == 26u) return (rhs.valid && zmVmCompare(lhs, rhs, pool) == 0) ? VmValue{{0ul, 0l}, 0u, false, false} : lhs;
    if (op == 15u) return vmInt(!vmTruth(lhs));
    if (op == 16u || op == 76u) {
        ulong spec = (ins.flags & 8u) ? ins.extra : 0ul;
        VmValue res = vmCast(lhs, ins.type, int(uchar(spec >> 40u)) - int(uchar(spec >> 24u)), uchar(spec >> 32u));
        return (op == 76u && res.error) ? VmValue{{0ul, 0l}, 0u, false, false} : res;
    }
    if ((op >= 18u && op <= 20u) || (op >= 39u && op <= 55u) || op == 81u) return vmTime(op, lhs, ins.type);
    if (op == 37u || op == 38u) {
        if (vmFloat(lhs.type)) {
            SoftF64 num = vmDouble(lhs);
            num.bits = (op == 37u) ? (num.bits ^ (1ul << 63u)) : (num.bits & ~(1ul << 63u));
            return vmReal(num);
        }
        if (op == 37u || lhs.bits.hi < 0l) lhs.bits = i128_sub(i128_from_i64(0l), lhs.bits, lhs.error);
        return lhs;
    }
    if (op == 60u) return vmInt(zmVmCompare(lhs, vmInt(0l), pool));
    if (op != 73u && !rhs.valid) return VmValue{{0ul, 0l}, 0u, false, false};
    if (op >= 7u && op <= 12u) {
        int ord = zmVmCompare(lhs, rhs, pool);
        return vmInt(op == 7u ? ord == 0 : op == 8u ? ord != 0 : op == 9u ? ord < 0 :
                     op == 10u ? ord <= 0 : op == 11u ? ord > 0 : ord >= 0);
    }
    if (op >= 68u && op <= 73u) {
        ulong l = lhs.bits.lo, r = rhs.bits.lo;
        ulong b = op == 68u ? (l & r) : op == 69u ? (l | r) : op == 70u ? (l ^ r) :
                  op == 73u ? ~l : r >= 64ul ? 0ul : op == 71u ? (l << r) :
                  (lhs.type < 4u ? ulong(long(l) >> r) : (l >> r));
        uint sh = 64u - (8u << (ins.type & 3u));
        if (ins.type < 4u) return vmInt(as_type<long>(b << sh) >> sh);
        return VmValue{i128_from_u64(b & (~0ul >> sh)), ins.type, true, false};
    }
    if (vmFloat(ins.type)) {
        SoftF64 l = vmDouble(lhs), r = vmDouble(rhs);
        if (op == 3u) return vmReal(f64_add(l, r));
        if (op == 4u) return vmReal(f64_sub(l, r));
        if (op == 5u) return vmReal(f64_mul(l, r));
        return vmReal(f64_div(l, r));
    }
    MetalI128 l = lhs.bits, r = rhs.bits;
    VmValue res = vmInt(0l);
    const bool fast64 = (l.hi == (as_type<long>(l.lo) >> 63)) &&
                        (r.hi == (as_type<long>(r.lo) >> 63));
    if (op == 3u || op == 21u || op == 29u) {
        if (fast64) {
            long a = as_type<long>(l.lo), b = as_type<long>(r.lo);
            long s = as_type<long>(ulong(a) + ulong(b));
            if (((ulong(a ^ s) & ulong(b ^ s)) >> 63u) == 0ul) res.bits = i128_from_i64(s);
            else res.bits = i128_add(l, r, res.error);
        } else {
            res.bits = i128_add(l, r, res.error);
        }
    } else if (op == 4u || op == 22u || op == 30u) {
        if (fast64) {
            long a = as_type<long>(l.lo), b = as_type<long>(r.lo);
            long d = as_type<long>(ulong(a) - ulong(b));
            if (((ulong(a ^ b) & ulong(a ^ d)) >> 63u) == 0ul) res.bits = i128_from_i64(d);
            else res.bits = i128_sub(l, r, res.error);
        } else {
            res.bits = i128_sub(l, r, res.error);
        }
    } else if (op == 5u || op == 23u || op == 31u) {
        if (fast64) {
            long a = as_type<long>(l.lo), b = as_type<long>(r.lo);
            res.bits = MetalI128{ulong(a) * ulong(b), mulhi(a, b)};
        } else {
            res.bits = i128_mul(l, r, res.error);
        }
    } else {
        if (!vmTruth(rhs)) return VmValue{{0ul, 0l}, 0u, false, false};
        bool handledDiv64 = false;
        if (fast64 && (op < 86u || (ins.imm >= -18l && ins.imm <= 18l))) {
            long a = as_type<long>(l.lo), b = as_type<long>(r.lo);
            bool okScale = true;
            if (op >= 86u) {
                if (ins.imm > 0l) {
                    long f = long(vmPow10U64(uint(ins.imm)));
                    long lo = as_type<long>(ulong(a) * ulong(f));
                    if (mulhi(a, f) == (lo >> 63)) a = lo;
                    else okScale = false;
                } else if (ins.imm < 0l) {
                    long f = long(vmPow10U64(uint(-ins.imm)));
                    long lo = as_type<long>(ulong(b) * ulong(f));
                    if (mulhi(b, f) == (lo >> 63)) b = lo;
                    else okScale = false;
                }
            }
            if (okScale && !(a == (-9223372036854775807l - 1l) && b == -1l)) {
                res.bits = i128_from_i64(op == 28u ? (a % b) : (a / b));
                handledDiv64 = true;
            }
        }
        if (!handledDiv64) {
            if (op >= 86u) {
                if (ins.imm < -38l) return vmInt(0l);
                if (ins.imm > 38l) { res.error = vmTruth(lhs); return res; }
                if (ins.imm > 0l) l = i128_mul(l, vmPower(uint(ins.imm)), res.error);
                if (ins.imm < 0l) r = i128_mul(r, vmPower(uint(-ins.imm)), res.error);
                if (res.error) return (ins.imm < 0l) ? vmInt(0l) : res;
            }
            res.bits = (op == 28u) ? i128_mod(l, r, res.error) : i128_div(l, r, res.error);
        }
    }
    if ((op >= 21u && op <= 23u) || (op >= 29u && op <= 31u) || op >= 86u) {
        uint w = ins.aux ? uint(ins.aux) : ins.type == 12u ? 38u : ins.type == 2u ? 9u : 18u;
        if (w <= 18u && res.bits.hi == (as_type<long>(res.bits.lo) >> 63)) {
            long v = as_type<long>(res.bits.lo);
            ulong mag = (v < 0l) ? (0ul - ulong(v)) : ulong(v);
            res.error |= (mag >= vmPow10U64(w));
        } else {
            res.error |= (u128_cmp(i128_magnitude(res.bits), vmPower(w)) >= 0);
        }
    }
    return res;
}

inline VmValue zmEvalProg(device const ZmColDesc *cols, device const VmParams &prog,
                          thread const int *rids) {
    VmValue regs[24]{};
    for (uint pc = 0u; pc < uint(prog.count); ++pc) {
        VmInstruction ins = prog.code[pc];
        uint op = ins.op;
        VmValue val{{0ul, 0l}, ins.type, false, false};
        if (op == 1u) {
            val = zmLoadVmCol(cols, ins.first, rids);
        } else if (op == 2u || op == 32u) {
            if (!(ins.flags & 1u)) {
                val = vmInt(ins.imm);
                if (ins.type == 11u) {
                    ushort2 lit = prog.strings[ins.first];
                    val.bits = MetalI128{ulong(lit.x), long(lit.y)};
                } else if (ins.type == 12u) {
                    val.bits.hi = as_type<long>(ins.extra);
                } else if (ins.type == 7u || vmFloat(ins.type)) {
                    val.bits.hi = 0l;
                }
                val.type = ins.type;
            }
        } else {
            bool binary = (op >= 3u && op <= 14u) || op == 17u || (op >= 21u && op <= 31u && op != 24u) ||
                          (op >= 66u && op <= 75u && op != 73u) || op >= 86u;
            val = zmVmApply(ins, regs[ins.first], binary ? regs[ins.second] : VmValue{{0ul, 0l}, 0u, false, false},
                            (op == 17u) ? regs[ins.third] : VmValue{{0ul, 0l}, 0u, false, false}, prog.pool);
            if (val.valid && !val.error && val.type != ins.type) val = vmCast(val, ins.type, 0, 0u);
            if (val.valid && !vmFits(val.bits, ins.type)) val.error = true;
        }
        val.type = ins.type;
        regs[ins.dst] = val;
    }
    return regs[prog.result];
}

// ============================================================================
// Full 128-bit Atomic Sum + 64-bit Count (6 uints per agg: w0,w1,w2,w3,cLo,cHi)
// ============================================================================
inline void zmAtomicAddI128(device atomic_uint *p, MetalI128 v, bool checkOvf, device atomic_uint *errOut) {
    uint w0 = uint(v.lo);
    uint w1 = uint(v.lo >> 32u);
    uint w2 = uint(ulong(v.hi));
    uint w3 = uint(ulong(v.hi) >> 32u);
    uint old0 = atomic_fetch_add_explicit(p + 0u, w0, memory_order_relaxed);
    uint c0 = (old0 + w0 < old0) ? 1u : 0u;
    uint a1 = w1 + c0;
    uint c1 = (a1 < w1) ? 1u : 0u;
    if (a1 != 0u) {
        uint old1 = atomic_fetch_add_explicit(p + 1u, a1, memory_order_relaxed);
        c1 += (old1 + a1 < old1) ? 1u : 0u;
    }
    uint a2 = w2 + c1;
    uint c2 = (a2 < w2) ? 1u : 0u;
    if (a2 != 0u) {
        uint old2 = atomic_fetch_add_explicit(p + 2u, a2, memory_order_relaxed);
        c2 += (old2 + a2 < old2) ? 1u : 0u;
    }
    uint a3 = w3 + c2;
    if (a3 != 0u || checkOvf) {
        uint old3 = atomic_fetch_add_explicit(p + 3u, a3, memory_order_relaxed);
        if (checkOvf) {
            uint new3 = old3 + a3;
            bool sOld = (old3 & 0x80000000u) != 0u;
            bool sAdd = (v.hi < 0l);
            bool sNew = (new3 & 0x80000000u) != 0u;
            if (sOld == sAdd && sNew != sOld) {
                atomic_fetch_or_explicit(errOut, 1u, memory_order_relaxed);
            }
        }
    }
}

inline void zmAtomicAddU64(device atomic_uint *p, ulong delta) {
    uint lo = uint(delta);
    uint hi = uint(delta >> 32u);
    uint oldLo = atomic_fetch_add_explicit(p + 0u, lo, memory_order_relaxed);
    uint carry = (oldLo + lo < oldLo) ? 1u : 0u;
    if (hi + carry != 0u) atomic_fetch_add_explicit(p + 1u, hi + carry, memory_order_relaxed);
}

inline ulong zmOrdKey64(uint dtype, ulong raw) {
    if (dtype <= 3u) return raw ^ 0x8000000000000000ul;
    if (dtype == 8u) {
        uint u = uint(raw), mag = u & 0x7FFFFFFFu;
        if (!mag) return 0x80000000ul;
        if (mag > 0x7F800000u) return 0xFFFFFFFFul;
        return ulong((u & 0x80000000u) ? (0x7FFFFFFFu - mag) : (0x80000000u + mag));
    }
    if (dtype == 9u) {
        ulong mag = raw & 0x7FFFFFFFFFFFFFFFul;
        if (!mag) return 0x8000000000000000ul;
        if (mag > 0x7FF0000000000000ul) return 0xFFFFFFFFFFFFFFFFul;
        return (raw & 0x8000000000000000ul) ? (0x7FFFFFFFFFFFFFFFul - mag) : (0x8000000000000000ul + mag);
    }
    return raw;
}

inline ulong zmFromOrdKey64(uint dtype, ulong ord) {
    if (dtype <= 3u) return ord ^ 0x8000000000000000ul;
    if (dtype == 8u) {
        uint u = uint(ord);
        if (u == 0x80000000u) return 0ul;
        if (u == 0xFFFFFFFFu) return 0x7FC00000ul;
        return ulong((u < 0x80000000u) ? (0x80000000u | (0x7FFFFFFFu - u)) : (u - 0x80000000u));
    }
    if (dtype == 9u) {
        if (ord == 0x8000000000000000ul) return 0ul;
        if (ord == 0xFFFFFFFFFFFFFFFFul) return 0x7FF8000000000000ul;
        return (ord < 0x8000000000000000ul) ? (0x8000000000000000ul | (0x7FFFFFFFFFFFFFFFul - ord)) : (ord - 0x8000000000000000ul);
    }
    return ord;
}

inline void zmAccumSlot(device atomic_uint *slotAcc, device const ZmColDesc *cols,
                        device const VmParams *progs, constant ZmCfg &cfg,
                        thread const int *rids, device atomic_uint *errOut) {
    for (uint a = 0u; a < cfg.numAggs; ++a) {
        ZmAggDesc ad = cfg.aggs[a];
        device atomic_uint *ap = slotAcc + ad.accOff;
        if (ad.op == 0u) {
            zmAtomicAddU64(ap + 4u, 1ul);
            continue;
        }
        VmValue val{};
        if (ad.exprIdx != 0xFFFFFFFFu) {
            val = zmEvalProg(cols, progs[ad.exprIdx], rids);
            if (val.error) {
                atomic_fetch_or_explicit(errOut, 1u, memory_order_relaxed);
                return;
            }
        } else {
            val = zmLoadVmCol(cols, ad.colIdx, rids);
        }
        if (!val.valid) continue;
        if (ad.op == 1u) {
            zmAtomicAddU64(ap + 4u, 1ul);
        } else if (ad.op == 2u || ad.op == 4u) {
            zmAtomicAddI128(ap, val.bits, ad.checked != 0u && ad.inDtype == 12u, errOut);
            zmAtomicAddU64(ap + 4u, 1ul);
        } else if (ad.op == 5u || ad.op == 6u) {
            ulong ord = zmOrdKey64(ad.inDtype, val.bits.lo);
            device atomic_ulong *p64 = (device atomic_ulong *)ap;
            if (ad.op == 5u) atomic_min_explicit(p64, ord, memory_order_relaxed);
            else atomic_max_explicit(p64, ord, memory_order_relaxed);
            zmAtomicAddU64(ap + 4u, 1ul);
        }
    }
}

inline uint zmEvalPackedKey32(device const ZmColDesc *cols, device const VmParams *progs,
                              constant ZmCfg &cfg, thread const int *rids,
                              thread bool &isSentinel, device atomic_uint *overflow,
                              device atomic_uint *errOut) {
    uint packed = 0u;
    uint bitPos = 0u;
    for (uint k = 0u; k < cfg.numKeys; ++k) {
        ZmKeySpec ks = cfg.keys[k];
        VmValue val{};
        if (ks.exprIdx != 0xFFFFFFFFu) {
            val = zmEvalProg(cols, progs[ks.exprIdx], rids);
            if (val.error) atomic_fetch_or_explicit(errOut, 1u, memory_order_relaxed);
        } else {
            val = zmLoadVmCol(cols, ks.colIdx, rids);
        }
        uint w = ks.bitWidth;
        if (w == 33u) {
            // Speculative 32-bit packed single I64/U64 key (falls back cleanly to mode 2 if out of 32-bit range!)
            if (!val.valid) { isSentinel = true; return 1u; }
            uint v = 0u;
            if (ks.dtype == 3u) {
                long sv = as_type<long>(val.bits.lo);
                if (sv < -2147483647l || sv > 2147483647l) {
                    atomic_fetch_or_explicit(overflow, 2u, memory_order_relaxed);
                    isSentinel = true; return 0u;
                }
                v = uint(int(sv));
            } else {
                if (val.bits.lo > 0xFFFFFFFFul) {
                    atomic_fetch_or_explicit(overflow, 2u, memory_order_relaxed);
                    isSentinel = true; return 0u;
                }
                v = uint(val.bits.lo);
            }
            if (v == kZmEmptyKey32) { isSentinel = true; return 0u; }
            isSentinel = false;
            return v;
        }
        if (w == 32u) {
            if (!val.valid) { isSentinel = true; return 1u; }
            uint v = uint(val.bits.lo);
            if (ks.dtype == 8u) v = uint(zmOrdKey64(8u, ulong(v)));
            if (v == kZmEmptyKey32) { isSentinel = true; return 0u; }
            isSentinel = false;
            return v;
        }
        uint mask = (w >= 32u) ? 0xFFFFFFFFu : ((1u << w) - 1u);
        uint kv = val.valid ? (uint(val.bits.lo) & mask) : 0u;
        uint entry = (val.valid ? 1u : 0u) | (kv << 1u);
        packed |= (entry << bitPos);
        bitPos += (w + 1u);
    }
    if (packed == kZmEmptyKey32) { isSentinel = true; return 0u; }
    isSentinel = false;
    return packed;
}

inline bool zmSingleTblKeysEq(device const ZmColDesc *cols, device const VmParams *progs,
                              constant ZmCfg &cfg, int rowA, int rowB) {
    int ra[9]{}, rb[9]{};
    ra[cfg.keyTableIdx] = rowA;
    rb[cfg.keyTableIdx] = rowB;
    for (uint k = 0u; k < cfg.numKeys; ++k) {
        ZmKeySpec ks = cfg.keys[k];
        if (ks.exprIdx != 0xFFFFFFFFu) {
            VmValue va = zmEvalProg(cols, progs[ks.exprIdx], ra);
            VmValue vb = zmEvalProg(cols, progs[ks.exprIdx], rb);
            if (va.valid != vb.valid) return false;
            if (!va.valid) continue;
            if (zmVmCompare(va, vb, progs[ks.exprIdx].pool) != 0) return false;
        } else {
            ZmColDesc col = cols[ks.colIdx];
            if (col.dtype == 11u) {
                uint ab = 0u, al = 0u, bb = 0u, bl = 0u;
                bool va = zmLoadVarcharSpan(col, rowA, ab, al);
                bool vb = zmLoadVarcharSpan(col, rowB, bb, bl);
                if (va != vb) return false;
                if (!va) continue;
                if (al != bl) return false;
                device const uchar *d = (device const uchar *)col.data;
                for (uint i = 0u; i < al; ++i) if (d[ab + i] != d[bb + i]) return false;
            } else {
                bool va = false, vb = false;
                ulong ka = zmLoadScalarRaw(col, rowA, va);
                ulong kb = zmLoadScalarRaw(col, rowB, vb);
                if (va != vb) return false;
                if (va && ka != kb) return false;
            }
        }
    }
    return true;
}

inline ulong zmHashTupleKeys(device const ZmColDesc *cols, device const VmParams *progs,
                             constant ZmCfg &cfg, thread const int *rids,
                             device atomic_uint *errOut) {
    ulong h = 0x9e3779b97f4a7c15ul;
    for (uint k = 0u; k < cfg.numKeys; ++k) {
        ZmKeySpec ks = cfg.keys[k];
        if (ks.exprIdx != 0xFFFFFFFFu) {
            VmValue v = zmEvalProg(cols, progs[ks.exprIdx], rids);
            if (v.error) atomic_fetch_or_explicit(errOut, 1u, memory_order_relaxed);
            if (!v.valid) h = zmHashMix(h, 0xCAFEBABEul + ulong(k));
            else h = zmHashMix(h, v.bits.lo ^ ulong(v.bits.hi));
        } else {
            ZmColDesc col = cols[ks.colIdx];
            int lr = rids[col.tableIdx];
            if (col.dtype == 11u) {
                uint beg = 0u, len = 0u;
                if (!zmLoadVarcharSpan(col, lr, beg, len)) h = zmHashMix(h, 0xCAFEBABEul + ulong(k));
                else h = zmHashMix(h, zmHashStr(col.data, col.byteCount, beg, len));
            } else {
                bool v = false;
                ulong kv = zmLoadScalarRaw(col, lr, v);
                if (!v) h = zmHashMix(h, 0xCAFEBABEul + ulong(k));
                else h = zmHashMix(h, kv);
            }
        }
    }
    return h;
}

inline void zmSmemAddI128(threadgroup atomic_uint *p, MetalI128 v) {
    uint w0 = uint(v.lo);
    uint w1 = uint(v.lo >> 32u);
    uint w2 = uint(ulong(v.hi));
    uint w3 = uint(ulong(v.hi) >> 32u);
    uint old0 = atomic_fetch_add_explicit(p + 0u, w0, memory_order_relaxed);
    uint c0 = (old0 + w0 < old0) ? 1u : 0u;
    uint a1 = w1 + c0;
    uint c1 = (a1 < w1) ? 1u : 0u;
    if (a1 != 0u) {
        uint old1 = atomic_fetch_add_explicit(p + 1u, a1, memory_order_relaxed);
        c1 += (old1 + a1 < old1) ? 1u : 0u;
    }
    uint a2 = w2 + c1;
    uint c2 = (a2 < w2) ? 1u : 0u;
    if (a2 != 0u) {
        uint old2 = atomic_fetch_add_explicit(p + 2u, a2, memory_order_relaxed);
        c2 += (old2 + a2 < old2) ? 1u : 0u;
    }
    uint a3 = w3 + c2;
    if (a3 != 0u) atomic_fetch_add_explicit(p + 3u, a3, memory_order_relaxed);
}

inline uint zmInsertGlobalMode1(uint pk, constant ZmCfg &cfg, device atomic_uint *htKeyOrRep) {
    ulong h = zmHashMix(0x517cc1b727220a95ul, ulong(pk));
    uint mask = cfg.htCap - 1u;
    uint slot = uint(h) & mask;
    for (uint probe = 0u; probe < min(cfg.htCap, 256u); ++probe) {
        uint cur = atomic_load_explicit(&htKeyOrRep[slot], memory_order_relaxed);
        if (cur == pk) return slot;
        while (cur == kZmEmptyKey32) {
            uint exp = kZmEmptyKey32;
            if (atomic_compare_exchange_weak_explicit(&htKeyOrRep[slot], &exp, pk,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                return slot;
            }
            cur = exp;
        }
        if (cur == pk) return slot;
        slot = (slot + 1u) & mask;
    }
    return 0xFFFFFFFFu;
}

inline void zmProcessMatchedTuple(device const ZmColDesc *cols, device const VmParams *progs,
                                  constant ZmCfg &cfg, thread const int *rids,
                                  device atomic_uint *htKeyOrRep, device atomic_uint *htTag,
                                  device atomic_uint *htAcc, device atomic_uint *sentUsed,
                                  device atomic_uint *overflow, device atomic_uint *errOut,
                                  thread MetalI128 *uSum, thread SoftF64 *uFsum,
                                  thread ulong *uMM, thread ulong *uCnt,
                                  threadgroup atomic_uint *sKey, threadgroup atomic_uint *sSum4,
                                  threadgroup atomic_uint *sCnt, thread ulong &matchAcc) {
    if (cfg.residualExprIdx != 0xFFFFFFFFu) {
        VmValue rv = zmEvalProg(cols, progs[cfg.residualExprIdx], rids);
        if (rv.error) { atomic_fetch_or_explicit(errOut, 1u, memory_order_relaxed); return; }
        if (!rv.valid || !vmTruth(rv)) return;
    }
    ++matchAcc;
    if (cfg.mode == 0u) {
        for (uint a = 0u; a < cfg.numAggs; ++a) {
            ZmAggDesc ad = cfg.aggs[a];
            if (ad.op == 0u) { ++uCnt[a]; continue; }
            VmValue val = (ad.exprIdx != 0xFFFFFFFFu)
                              ? zmEvalProg(cols, progs[ad.exprIdx], rids)
                              : zmLoadVmCol(cols, ad.colIdx, rids);
            if (val.error) { atomic_fetch_or_explicit(errOut, 1u, memory_order_relaxed); return; }
            if (!val.valid) continue;
            if (ad.op == 1u) {
                ++uCnt[a];
            } else if (ad.op == 2u || ad.op == 4u) {
                if (vmFloat(ad.inDtype)) uFsum[a] = f64_add(uFsum[a], vmDouble(val));
                else {
                    bool ovf = false;
                    uSum[a] = i128_add(uSum[a], val.bits, ovf);
                    if (ovf && ad.checked) atomic_fetch_or_explicit(errOut, 1u, memory_order_relaxed);
                }
                ++uCnt[a];
            } else if (ad.op == 3u) {
                uFsum[a] = f64_add(uFsum[a], vmDouble(val));
                ++uCnt[a];
            } else if (ad.op == 5u || ad.op == 6u) {
                ulong ord = zmOrdKey64(ad.inDtype, val.bits.lo);
                if (uCnt[a] == 0ul) uMM[a] = ord;
                else uMM[a] = (ad.op == 5u) ? min(uMM[a], ord) : max(uMM[a], ord);
                ++uCnt[a];
            }
        }
        return;
    }

    uint chosen = 0xFFFFFFFFu;
    if (cfg.mode == 1u) {
        bool isSent = false;
        uint pk = zmEvalPackedKey32(cols, progs, cfg, rids, isSent, overflow, errOut);
        if (atomic_load_explicit(overflow, memory_order_relaxed) != 0u) return;
        if (isSent) {
            chosen = cfg.htCap + pk;
            atomic_store_explicit(&sentUsed[pk], 1u, memory_order_relaxed);
        } else if ((cfg.flags & 8u) != 0u && sKey != nullptr) {
            uint cIdx = (pk ^ (pk >> 6u) ^ (pk >> 12u)) & 63u;
            uint cur = atomic_load_explicit(&sKey[cIdx], memory_order_relaxed);
            if (cur == kZmEmptyKey32) {
                uint exp = kZmEmptyKey32;
                if (atomic_compare_exchange_weak_explicit(&sKey[cIdx], &exp, pk,
                                                          memory_order_relaxed, memory_order_relaxed)) {
                    cur = pk;
                } else {
                    cur = exp;
                }
            }
            if (cur == pk) {
                for (uint a = 0u; a < cfg.numAggs; ++a) {
                    ZmAggDesc ad = cfg.aggs[a];
                    uint idx = cIdx * 4u + a;
                    if (ad.op == 0u) {
                        atomic_fetch_add_explicit(&sCnt[idx], 1u, memory_order_relaxed);
                        continue;
                    }
                    VmValue val = (ad.exprIdx != 0xFFFFFFFFu)
                                      ? zmEvalProg(cols, progs[ad.exprIdx], rids)
                                      : zmLoadVmCol(cols, ad.colIdx, rids);
                    if (val.error) { atomic_fetch_or_explicit(errOut, 1u, memory_order_relaxed); return; }
                    if (!val.valid) continue;
                    atomic_fetch_add_explicit(&sCnt[idx], 1u, memory_order_relaxed);
                    if (ad.op == 2u || ad.op == 4u) {
                        zmSmemAddI128(&sSum4[idx * 4u], val.bits);
                    }
                }
                return;
            }
            chosen = zmInsertGlobalMode1(pk, cfg, htKeyOrRep);
        } else {
            chosen = zmInsertGlobalMode1(pk, cfg, htKeyOrRep);
        }
    } else if (cfg.mode == 2u) {
        // Single-table rep ID: encoded as uint(rids[keyTableIdx] + 2) so 0 = empty, 1 = NULL (-1), >=2 = row
        int kRow = rids[cfg.keyTableIdx];
        uint repCode = uint(kRow + 2);
        ulong h = zmHashTupleKeys(cols, progs, cfg, rids, errOut);
        uint tag = uint(h >> 32u);
        if (tag == 0u) tag = 1u;
        uint mask = cfg.htCap - 1u;
        uint slot = uint(h) & mask;
        for (uint probe = 0u; probe < min(cfg.htCap, 256u); ++probe) {
            uint cur = atomic_load_explicit(&htKeyOrRep[slot], memory_order_relaxed);
            while (cur == 0u) {
                uint exp = 0u;
                if (atomic_compare_exchange_weak_explicit(&htKeyOrRep[slot], &exp, repCode,
                                                          memory_order_relaxed, memory_order_relaxed)) {
                    atomic_store_explicit(&htTag[slot], tag, memory_order_relaxed);
                    chosen = slot;
                    break;
                }
                cur = exp;
            }
            if (chosen != 0xFFFFFFFFu) break;
            uint st = atomic_load_explicit(&htTag[slot], memory_order_relaxed);
            if (st == 0u || st == tag) {
                if (cur == repCode || zmSingleTblKeysEq(cols, progs, cfg, kRow, int(cur) - 2)) {
                    chosen = slot;
                    break;
                }
            }
            slot = (slot + 1u) & mask;
        }
    }

    if (chosen == 0xFFFFFFFFu) {
        atomic_fetch_or_explicit(overflow, 1u, memory_order_relaxed);
        return;
    }
    zmAccumSlot(htAcc + ulong(chosen) * ulong(cfg.accWords), cols, progs, cfg, rids, errOut);
}

kernel void zm_init_minmax(device uint *htAcc [[buffer(0)]],
                           constant ZmCfg &cfg [[buffer(1)]],
                           uint slot [[thread_position_in_grid]]) {
    uint totalSlots = (cfg.mode == 0u) ? 1u : (cfg.htCap + 2u);
    if (slot >= totalSlots) return;
    device uint *base = htAcc + ulong(slot) * ulong(cfg.accWords);
    for (uint a = 0u; a < cfg.numAggs; ++a) {
        if (cfg.aggs[a].op == 5u) {
            base[cfg.aggs[a].accOff + 0u] = 0xFFFFFFFFu;
            base[cfg.aggs[a].accOff + 1u] = 0xFFFFFFFFu;
        }
    }
}

kernel void zm_probe_agg(device const ZmColDesc *cols [[buffer(0)]],
                         device const ZmStageDesc *stages [[buffer(1)]],
                         device const VmParams *progs [[buffer(2)]],
                         device atomic_uint *htKeyOrRep [[buffer(3)]],
                         device atomic_uint *htTag [[buffer(4)]],
                         device atomic_uint *htAcc [[buffer(5)]],
                         device atomic_uint *sentUsed [[buffer(6)]],
                         device atomic_uint *overflow [[buffer(7)]],
                         device atomic_uint *errOut [[buffer(8)]],
                         constant ZmCfg &cfg [[buffer(9)]],
                         uint gid [[thread_position_in_grid]],
                         uint gridSize [[threads_per_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint bid [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint m1Key[64];
    threadgroup atomic_uint m1Sum4[64 * 4 * 4];
    threadgroup atomic_uint m1Cnt[64 * 4];
    const bool useSmem1 = (cfg.mode == 1u) && ((cfg.flags & 8u) != 0u);
    if (useSmem1) {
        if (tid < 64u) atomic_store_explicit(&m1Key[tid], kZmEmptyKey32, memory_order_relaxed);
        atomic_store_explicit(&m1Cnt[tid], 0u, memory_order_relaxed);
        for (uint k = tid; k < 64u * 4u * 4u; k += 256u) {
            atomic_store_explicit(&m1Sum4[k], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    MetalI128 uSum[8]{};
    SoftF64 uFsum[8]{};
    ulong uMM[8]{};
    ulong uCnt[8]{};

    ulong localMatches = 0ul;
    uint S = cfg.numStages;
    for (uint pRow = gid; pRow < cfg.probes; pRow += gridSize) {
        if ((cfg.flags & 4u) != 0u && !zmBit(cfg.globalMask, pRow)) continue;
        if (cfg.mode != 0u && atomic_load_explicit(overflow, memory_order_relaxed) != 0u) break;

        int rids[9];
        rids[S] = int(pRow);
        uint curNode[8];
        uint state[8];
        ulong pVal[8][4];
        uint pBeg[8][4], pLen[8][4];
        uint pTag[8], pVMask[8];
        bool matchedAny[8];
        int s = 0;
        state[0] = 0u;

        while (s >= 0) {
            if (uint(s) == S) {
                zmProcessMatchedTuple(cols, progs, cfg, rids, htKeyOrRep, htTag, htAcc,
                                      sentUsed, overflow, errOut, uSum, uFsum, uMM, uCnt,
                                      useSmem1 ? m1Key : nullptr, m1Sum4, m1Cnt, localMatches);
                --s;
                continue;
            }
            ZmStageDesc st = stages[s];
            uint bCols[4] = {st.bCol[0], st.bCol[1], st.bCol[2], st.bCol[3]};
            uint pCols[4] = {st.pCol[0], st.pCol[1], st.pCol[2], st.pCol[3]};
            if (state[s] == 0u) {
                matchedAny[s] = false;
                bool unk = false;
                ulong h = zmHashStageKeys(cols, pCols, st.stride, rids, false, 0u, st.nullSafe,
                                          unk, pVal[s], pBeg[s], pLen[s], pVMask[s]);
                uint tag = uint(h >> 32u);
                if (tag == 0u) tag = 1u;
                pTag[s] = tag;

                if (st.kind == 4u || st.kind == 5u) {
                    bool hit = false;
                    int hitB = -1;
                    if (!unk && st.builds > 0u) {
                        device const uint *heads = (device const uint *)st.headsAddr;
                        device const uint *bTag = (device const uint *)st.bTagAddr;
                        if (st.useDedup != 0u) {
                            uint slot = uint(h) & st.bucketMask;
                            for (uint pr = 0u; pr < 128u; ++pr) {
                                uint owner = heads[slot];
                                if (owner == 0u) break;
                                if (bTag[slot] == 0u || bTag[slot] == tag) {
                                    if (zmStageKeyMatchesBuild(cols, bCols, pCols, st.stride, owner - 1u,
                                                               st.nullSafe, pVal[s], pBeg[s], pLen[s], pVMask[s])) {
                                        hit = true;
                                        hitB = int(owner - 1u);
                                        break;
                                    }
                                }
                                slot = (slot + 1u) & st.bucketMask;
                            }
                        } else {
                            device const uint *links = (device const uint *)st.linksAddr;
                            uint bucket = uint(h) & st.bucketMask;
                            for (uint cur = heads[bucket]; cur != 0u; cur = links[cur - 1u]) {
                                uint b = cur - 1u;
                                if (bTag[b] != tag) continue;
                                if (zmStageKeyMatchesBuild(cols, bCols, pCols, st.stride, b, st.nullSafe,
                                                           pVal[s], pBeg[s], pLen[s], pVMask[s])) {
                                    hit = true;
                                    hitB = int(b);
                                    break;
                                }
                            }
                        }
                    }
                    state[s] = 2u;
                    if ((st.kind == 4u && hit) || (st.kind == 5u && !hit)) {
                        rids[s] = (st.kind == 4u) ? hitB : -1;
                        ++s;
                        if (uint(s) < S) state[s] = 0u;
                    } else {
                        --s;
                    }
                    continue;
                }

                bool bloomPass = true;
                if (!unk && st.bloomAddr != 0ul) {
                    device const uint *blm = (device const uint *)st.bloomAddr;
                    uint b1 = uint(h) & st.bloomMask;
                    uint b2 = uint(h >> 21u) & st.bloomMask;
                    bloomPass = (((blm[b1 >> 5u] >> (b1 & 31u)) & 1u) != 0u) &&
                                (((blm[b2 >> 5u] >> (b2 & 31u)) & 1u) != 0u);
                }
                if (!unk && bloomPass && st.builds > 0u) {
                    device const uint *heads = (device const uint *)st.headsAddr;
                    curNode[s] = heads[uint(h) & st.bucketMask];
                } else {
                    curNode[s] = 0u;
                }
                state[s] = 1u;
            }

            if (state[s] == 1u) {
                device const uint *links = (device const uint *)st.linksAddr;
                device const uint *bTag = (device const uint *)st.bTagAddr;
                bool found = false;
                while (curNode[s] != 0u) {
                    uint b = curNode[s] - 1u;
                    curNode[s] = links[b];
                    if (bTag[b] != pTag[s]) continue;
                    if (zmStageKeyMatchesBuild(cols, bCols, pCols, st.stride, b, st.nullSafe,
                                               pVal[s], pBeg[s], pLen[s], pVMask[s])) {
                        if (st.kind == 2u && st.bMatchedAddr != 0ul) {
                            device atomic_uint *bm = (device atomic_uint *)st.bMatchedAddr;
                            if (atomic_load_explicit(&bm[b], memory_order_relaxed) == 0u) {
                                atomic_store_explicit(&bm[b], 1u, memory_order_relaxed);
                            }
                        }
                        rids[s] = int(b);
                        matchedAny[s] = true;
                        found = true;
                        break;
                    }
                }
                if (found) {
                    ++s;
                    if (uint(s) < S) state[s] = 0u;
                } else {
                    state[s] = 2u;
                    if (st.kind == 1u && !matchedAny[s]) {
                        rids[s] = -1;
                        ++s;
                        if (uint(s) < S) state[s] = 0u;
                    } else {
                        --s;
                    }
                }
            } else {
                --s;
            }
        }
    }

    {
        threadgroup ulong sMatches[256];
        sMatches[tid] = localMatches;
        for (uint step = 128u; step > 0u; step >>= 1u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < step) sMatches[tid] += sMatches[tid + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u && sMatches[0] > 0ul) zmAtomicAddU64(errOut + 1u, sMatches[0]);
    }
    if (useSmem1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            uint pk = atomic_load_explicit(&m1Key[tid], memory_order_relaxed);
            if (pk != kZmEmptyKey32) {
                uint chosen = zmInsertGlobalMode1(pk, cfg, htKeyOrRep);
                if (chosen == 0xFFFFFFFFu) {
                    atomic_fetch_or_explicit(overflow, 1u, memory_order_relaxed);
                } else {
                    device atomic_uint *slotAcc = htAcc + ulong(chosen) * ulong(cfg.accWords);
                    for (uint a = 0u; a < cfg.numAggs; ++a) {
                        ZmAggDesc ad = cfg.aggs[a];
                        uint idx = tid * 4u + a;
                        uint cnt = atomic_load_explicit(&m1Cnt[idx], memory_order_relaxed);
                        if (cnt == 0u) continue;
                        device atomic_uint *ap = slotAcc + ad.accOff;
                        zmAtomicAddU64(ap + 4u, ulong(cnt));
                        if (ad.op == 2u || ad.op == 4u) {
                            uint w0 = atomic_load_explicit(&m1Sum4[idx * 4u + 0u], memory_order_relaxed);
                            uint w1 = atomic_load_explicit(&m1Sum4[idx * 4u + 1u], memory_order_relaxed);
                            uint w2 = atomic_load_explicit(&m1Sum4[idx * 4u + 2u], memory_order_relaxed);
                            uint w3 = atomic_load_explicit(&m1Sum4[idx * 4u + 3u], memory_order_relaxed);
                            MetalI128 sv{ulong(w0) | (ulong(w1) << 32u), long(ulong(w2) | (ulong(w3) << 32u))};
                            zmAtomicAddI128(ap, sv, false, errOut);
                        }
                    }
                }
            }
        }
    }

    if (cfg.mode == 0u) {
        // Reduce per threadgroup and write directly to htAcc[bid * accWords] (ZERO global atomics!)
        threadgroup ulong sLo[256];
        threadgroup long sHi[256];
        threadgroup ulong sCnt[256];
        device uint *blockOut = (device uint *)htAcc + ulong(bid) * ulong(cfg.accWords);
        for (uint a = 0u; a < cfg.numAggs; ++a) {
            ZmAggDesc ad = cfg.aggs[a];
            bool isF64 = (ad.op == 3u) || ((ad.op == 2u || ad.op == 4u) && vmFloat(ad.inDtype));
            if (isF64) {
                sLo[tid] = uFsum[a].bits;
                sHi[tid] = 0l;
            } else if (ad.op == 5u || ad.op == 6u) {
                sLo[tid] = uMM[a];
                sHi[tid] = 0l;
            } else {
                sLo[tid] = uSum[a].lo;
                sHi[tid] = uSum[a].hi;
            }
            sCnt[tid] = uCnt[a];
            for (uint step = 128u; step > 0u; step >>= 1u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < step) {
                    ulong rc = sCnt[tid + step];
                    if (rc > 0ul) {
                        ulong lc = sCnt[tid];
                        if (ad.op == 0u || ad.op == 1u) {
                            sCnt[tid] = lc + rc;
                        } else if (isF64) {
                            sLo[tid] = (lc == 0ul) ? sLo[tid + step] : f64_add(SoftF64{sLo[tid]}, SoftF64{sLo[tid + step]}).bits;
                            sCnt[tid] = lc + rc;
                        } else if (ad.op == 5u || ad.op == 6u) {
                            if (lc == 0ul) sLo[tid] = sLo[tid + step];
                            else sLo[tid] = (ad.op == 5u) ? min(sLo[tid], sLo[tid + step]) : max(sLo[tid], sLo[tid + step]);
                            sCnt[tid] = lc + rc;
                        } else {
                            bool ovf = false;
                            MetalI128 sm = i128_add(MetalI128{sLo[tid], sHi[tid]}, MetalI128{sLo[tid + step], sHi[tid + step]}, ovf);
                            if (ovf && ad.checked) atomic_fetch_or_explicit(errOut, 1u, memory_order_relaxed);
                            sLo[tid] = sm.lo;
                            sHi[tid] = sm.hi;
                            sCnt[tid] = lc + rc;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                device uint *ap = blockOut + ad.accOff;
                ap[0] = uint(sLo[0]);
                ap[1] = uint(sLo[0] >> 32u);
                ap[2] = uint(ulong(sHi[0]));
                ap[3] = uint(ulong(sHi[0]) >> 32u);
                ap[4] = uint(sCnt[0]);
                ap[5] = uint(sCnt[0] >> 32u);
            }
        }
    }
}

// Zero-VM helpers for zm_probe_agg_s1: NEVER reference zmEvalProg so Apple MSL compiler keeps registers tiny!
inline void zmAccumSlotNoVm(device atomic_uint *slotAcc, device const ZmColDesc *cols,
                            constant ZmCfg &cfg, int bRow, int pRow, device atomic_uint *errOut) {
    int rids2[2] = {bRow, pRow};
    for (uint a = 0u; a < cfg.numAggs; ++a) {
        ZmAggDesc ad = cfg.aggs[a];
        device atomic_uint *ap = slotAcc + ad.accOff;
        if (ad.op == 0u) {
            zmAtomicAddU64(ap + 4u, 1ul);
            continue;
        }
        ZmColDesc col = cols[ad.colIdx];
        int lr = rids2[col.tableIdx & 1u];
        bool ok = false;
        ulong raw = zmLoadScalarRaw(col, lr, ok);
        if (!ok) continue;
        if (ad.op == 1u) {
            zmAtomicAddU64(ap + 4u, 1ul);
        } else if (ad.op == 2u || ad.op == 4u) {
            MetalI128 bits = (ad.inDtype <= 3u)
                                 ? MetalI128{raw, (as_type<long>(raw) < 0l) ? -1l : 0l}
                                 : MetalI128{raw, 0l};
            zmAtomicAddI128(ap, bits, ad.checked != 0u && ad.inDtype == 12u, errOut);
            zmAtomicAddU64(ap + 4u, 1ul);
        } else if (ad.op == 5u || ad.op == 6u) {
            ulong ord = zmOrdKey64(ad.inDtype, raw);
            device atomic_ulong *p64 = (device atomic_ulong *)ap;
            if (ad.op == 5u) atomic_min_explicit(p64, ord, memory_order_relaxed);
            else atomic_max_explicit(p64, ord, memory_order_relaxed);
            zmAtomicAddU64(ap + 4u, 1ul);
        }
    }
}

inline uint zmEvalPackedKey32NoVm(device const ZmColDesc *cols, constant ZmCfg &cfg,
                                  int bRow, int pRow, thread bool &isSentinel,
                                  device atomic_uint *overflow) {
    int rids2[2] = {bRow, pRow};
    uint packed = 0u;
    uint bitPos = 0u;
    for (uint k = 0u; k < cfg.numKeys; ++k) {
        ZmKeySpec ks = cfg.keys[k];
        ZmColDesc col = cols[ks.colIdx];
        int lr = rids2[col.tableIdx & 1u];
        bool ok = false;
        ulong raw = zmLoadScalarRaw(col, lr, ok);
        uint w = ks.bitWidth;
        if (w == 33u) {
            if (!ok) { isSentinel = true; return 1u; }
            uint v = 0u;
            if (ks.dtype == 3u) {
                long sv = as_type<long>(raw);
                if (sv < -2147483647l || sv > 2147483647l) {
                    atomic_fetch_or_explicit(overflow, 2u, memory_order_relaxed);
                    isSentinel = true; return 0u;
                }
                v = uint(int(sv));
            } else {
                if (raw > 0xFFFFFFFFul) {
                    atomic_fetch_or_explicit(overflow, 2u, memory_order_relaxed);
                    isSentinel = true; return 0u;
                }
                v = uint(raw);
            }
            if (v == kZmEmptyKey32) { isSentinel = true; return 0u; }
            isSentinel = false;
            return v;
        }
        if (w == 32u) {
            if (!ok) { isSentinel = true; return 1u; }
            uint v = uint(raw);
            if (ks.dtype == 8u) v = uint(zmOrdKey64(8u, ulong(v)));
            if (v == kZmEmptyKey32) { isSentinel = true; return 0u; }
            isSentinel = false;
            return v;
        }
        uint mask = (w >= 32u) ? 0xFFFFFFFFu : ((1u << w) - 1u);
        uint kv = ok ? (uint(raw) & mask) : 0u;
        uint entry = (ok ? 1u : 0u) | (kv << 1u);
        packed |= (entry << bitPos);
        bitPos += (w + 1u);
    }
    if (packed == kZmEmptyKey32) { isSentinel = true; return 0u; }
    isSentinel = false;
    return packed;
}

inline ulong zmHashTupleKeysNoVm(device const ZmColDesc *cols, constant ZmCfg &cfg, int bRow, int pRow) {
    int rids2[2] = {bRow, pRow};
    ulong h = 0x9e3779b97f4a7c15ul;
    for (uint k = 0u; k < cfg.numKeys; ++k) {
        ZmColDesc col = cols[cfg.keys[k].colIdx];
        int lr = rids2[col.tableIdx & 1u];
        if (col.dtype == 11u) {
            uint beg = 0u, len = 0u;
            if (!zmLoadVarcharSpan(col, lr, beg, len)) h = zmHashMix(h, 0xCAFEBABEul + ulong(k));
            else h = zmHashMix(h, zmHashStr(col.data, col.byteCount, beg, len));
        } else {
            bool v = false;
            ulong kv = zmLoadScalarRaw(col, lr, v);
            if (!v) h = zmHashMix(h, 0xCAFEBABEul + ulong(k));
            else h = zmHashMix(h, kv);
        }
    }
    return h;
}

inline bool zmSingleTblKeysEqNoVm(device const ZmColDesc *cols, constant ZmCfg &cfg, int rowA, int rowB) {
    for (uint k = 0u; k < cfg.numKeys; ++k) {
        ZmColDesc col = cols[cfg.keys[k].colIdx];
        if (col.dtype == 11u) {
            uint ab = 0u, al = 0u, bb = 0u, bl = 0u;
            bool va = zmLoadVarcharSpan(col, rowA, ab, al);
            bool vb = zmLoadVarcharSpan(col, rowB, bb, bl);
            if (va != vb) return false;
            if (!va) continue;
            if (al != bl) return false;
            device const uchar *d = (device const uchar *)col.data;
            for (uint i = 0u; i < al; ++i) if (d[ab + i] != d[bb + i]) return false;
        } else {
            bool va = false, vb = false;
            ulong ka = zmLoadScalarRaw(col, rowA, va);
            ulong kb = zmLoadScalarRaw(col, rowB, vb);
            if (va != vb) return false;
            if (va && ka != kb) return false;
        }
    }
    return true;
}

// Lean 1-stage INNER grouped join-agg kernel (ZERO [8][4] multi-stage arrays, ZERO zmEvalProg in call graph!).
kernel void zm_probe_agg_s1(device const ZmColDesc *cols [[buffer(0)]],
                            device const ZmStageDesc *stages [[buffer(1)]],
                            device const VmParams *progs [[buffer(2)]],
                            device atomic_uint *htKeyOrRep [[buffer(3)]],
                            device atomic_uint *htTag [[buffer(4)]],
                            device atomic_uint *htAcc [[buffer(5)]],
                            device atomic_uint *sentUsed [[buffer(6)]],
                            device atomic_uint *overflow [[buffer(7)]],
                            device atomic_uint *errOut [[buffer(8)]],
                            constant ZmCfg &cfg [[buffer(9)]],
                            uint gid [[thread_position_in_grid]],
                            uint gridSize [[threads_per_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    (void)progs;
    threadgroup atomic_uint m1Key[64];
    threadgroup atomic_uint m1Sum4[64 * 4 * 4];
    threadgroup atomic_uint m1Cnt[64 * 4];
    const bool useSmem1 = (cfg.mode == 1u) && ((cfg.flags & 8u) != 0u);
    if (useSmem1) {
        if (tid < 64u) atomic_store_explicit(&m1Key[tid], kZmEmptyKey32, memory_order_relaxed);
        atomic_store_explicit(&m1Cnt[tid], 0u, memory_order_relaxed);
        for (uint k = tid; k < 64u * 4u * 4u; k += 256u) {
            atomic_store_explicit(&m1Sum4[k], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ZmStageDesc st = stages[0];
    if (st.builds == 0u) return;
    const uint bCols[4] = {st.bCol[0], st.bCol[1], st.bCol[2], st.bCol[3]};
    const uint pCols[4] = {st.pCol[0], st.pCol[1], st.pCol[2], st.pCol[3]};
    device const uint *heads = (device const uint *)st.headsAddr;
    device const uint *links = (device const uint *)st.linksAddr;
    device const uint *bTag = (device const uint *)st.bTagAddr;
    device const uint *blm = (device const uint *)st.bloomAddr;
    const bool hasMask = (cfg.flags & 4u) != 0u;
    const bool hasBloom = (st.bloomAddr != 0ul);
    const uint bloomMask = st.bloomMask;
    const uint bucketMask = st.bucketMask;
    const bool fastScalar12 = (st.stride <= 2u) && (st.nullSafe == 0u) &&
                              (cols[pCols[0]].dtype != 11u) && (cols[bCols[0]].dtype != 11u) &&
                              (st.stride == 1u || (cols[pCols[1]].dtype != 11u && cols[bCols[1]].dtype != 11u));
    const ZmColDesc pc0 = cols[pCols[0]];
    const ZmColDesc bc0 = cols[bCols[0]];
    const ZmColDesc pc1 = (st.stride >= 2u) ? cols[pCols[1]] : pc0;
    const ZmColDesc bc1 = (st.stride >= 2u) ? cols[bCols[1]] : bc0;
    ulong localMatches = 0ul;

    for (uint pRow = gid; pRow < cfg.probes; pRow += gridSize) {
        if (hasMask && !zmBit(cfg.globalMask, pRow)) continue;
        if (atomic_load_explicit(overflow, memory_order_relaxed) != 0u) break;

        ulong h = 0ul;
        ulong pv0 = 0ul, pv1 = 0ul;
        ulong pVal[4];
        uint pBeg[4], pLen[4];
        uint pVMask = 0u;
        if (fastScalar12) {
            bool ok0 = false;
            pv0 = zmLoadScalarRaw(pc0, int(pRow), ok0);
            if (!ok0) continue;
            h = zmHashMix(0x517cc1b727220a95ul, pv0);
            if (st.stride == 2u) {
                bool ok1 = false;
                pv1 = zmLoadScalarRaw(pc1, int(pRow), ok1);
                if (!ok1) continue;
                h = zmHashMix(h, pv1);
            }
        } else {
            int rids[9];
            rids[1] = int(pRow);
            bool unk = false;
            h = zmHashStageKeys(cols, pCols, st.stride, rids, false, 0u, st.nullSafe,
                                unk, pVal, pBeg, pLen, pVMask);
            if (unk) continue;
        }
        if (hasBloom) {
            uint b1 = uint(h) & bloomMask;
            uint b2 = uint(h >> 21u) & bloomMask;
            if ((((blm[b1 >> 5u] >> (b1 & 31u)) & 1u) == 0u) ||
                (((blm[b2 >> 5u] >> (b2 & 31u)) & 1u) == 0u)) {
                continue;
            }
        }
        uint tag = uint(h >> 32u);
        if (tag == 0u) tag = 1u;
        uint cur = heads[uint(h) & bucketMask];
        while (cur != 0u) {
            uint b = cur - 1u;
            cur = links[b];
            if (bTag[b] != tag) continue;
            if (fastScalar12) {
                bool bok0 = false;
                if (zmLoadScalarRaw(bc0, int(b), bok0) != pv0 || !bok0) continue;
                if (st.stride == 2u) {
                    bool bok1 = false;
                    if (zmLoadScalarRaw(bc1, int(b), bok1) != pv1 || !bok1) continue;
                }
            } else if (!zmStageKeyMatchesBuild(cols, bCols, pCols, st.stride, b, st.nullSafe,
                                               pVal, pBeg, pLen, pVMask)) {
                continue;
            }
            // Accumulate matched (b, pRow) with ZERO VM calls!
            ++localMatches;
            uint chosen = 0xFFFFFFFFu;
            if (cfg.mode == 1u) {
                bool isSent = false;
                uint pk = zmEvalPackedKey32NoVm(cols, cfg, int(b), int(pRow), isSent, overflow);
                if (atomic_load_explicit(overflow, memory_order_relaxed) != 0u) break;
                if (isSent) {
                    chosen = cfg.htCap + pk;
                    atomic_store_explicit(&sentUsed[pk], 1u, memory_order_relaxed);
                } else if (useSmem1) {
                    uint cIdx = (pk ^ (pk >> 6u) ^ (pk >> 12u)) & 63u;
                    uint ccur = atomic_load_explicit(&m1Key[cIdx], memory_order_relaxed);
                    if (ccur == kZmEmptyKey32) {
                        uint exp = kZmEmptyKey32;
                        if (atomic_compare_exchange_weak_explicit(&m1Key[cIdx], &exp, pk,
                                                                  memory_order_relaxed, memory_order_relaxed)) {
                            ccur = pk;
                        } else {
                            ccur = exp;
                        }
                    }
                    if (ccur == pk) {
                        int rids2[2] = {int(b), int(pRow)};
                        for (uint a = 0u; a < cfg.numAggs; ++a) {
                            ZmAggDesc ad = cfg.aggs[a];
                            uint idx = cIdx * 4u + a;
                            if (ad.op == 0u) {
                                atomic_fetch_add_explicit(&m1Cnt[idx], 1u, memory_order_relaxed);
                                continue;
                            }
                            ZmColDesc acol = cols[ad.colIdx];
                            bool aok = false;
                            ulong araw = zmLoadScalarRaw(acol, rids2[acol.tableIdx & 1u], aok);
                            if (!aok) continue;
                            atomic_fetch_add_explicit(&m1Cnt[idx], 1u, memory_order_relaxed);
                            if (ad.op == 2u || ad.op == 4u) {
                                MetalI128 abits = (ad.inDtype <= 3u)
                                                      ? MetalI128{araw, (as_type<long>(araw) < 0l) ? -1l : 0l}
                                                      : MetalI128{araw, 0l};
                                zmSmemAddI128(&m1Sum4[idx * 4u], abits);
                            }
                        }
                        continue;
                    }
                    chosen = zmInsertGlobalMode1(pk, cfg, htKeyOrRep);
                } else {
                    chosen = zmInsertGlobalMode1(pk, cfg, htKeyOrRep);
                }
            } else {
                int kRow = (cfg.keyTableIdx == 0u) ? int(b) : int(pRow);
                uint repCode = uint(kRow + 2);
                ulong kh = zmHashTupleKeysNoVm(cols, cfg, int(b), int(pRow));
                uint ktag = uint(kh >> 32u);
                if (ktag == 0u) ktag = 1u;
                uint kmask = cfg.htCap - 1u;
                uint kslot = uint(kh) & kmask;
                for (uint probe = 0u; probe < min(cfg.htCap, 256u); ++probe) {
                    uint kcur = atomic_load_explicit(&htKeyOrRep[kslot], memory_order_relaxed);
                    while (kcur == 0u) {
                        uint exp = 0u;
                        if (atomic_compare_exchange_weak_explicit(&htKeyOrRep[kslot], &exp, repCode,
                                                                  memory_order_relaxed, memory_order_relaxed)) {
                            atomic_store_explicit(&htTag[kslot], ktag, memory_order_relaxed);
                            chosen = kslot;
                            break;
                        }
                        kcur = exp;
                    }
                    if (chosen != 0xFFFFFFFFu) break;
                    uint stg = atomic_load_explicit(&htTag[kslot], memory_order_relaxed);
                    if (stg == 0u || stg == ktag) {
                        if (kcur == repCode || zmSingleTblKeysEqNoVm(cols, cfg, kRow, int(kcur) - 2)) {
                            chosen = kslot;
                            break;
                        }
                    }
                    kslot = (kslot + 1u) & kmask;
                }
            }
            if (chosen == 0xFFFFFFFFu) {
                atomic_fetch_or_explicit(overflow, 1u, memory_order_relaxed);
                break;
            }
            zmAccumSlotNoVm(htAcc + ulong(chosen) * ulong(cfg.accWords), cols, cfg, int(b), int(pRow), errOut);
        }
    }

    {
        threadgroup ulong sMatches[256];
        sMatches[tid] = localMatches;
        for (uint step = 128u; step > 0u; step >>= 1u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < step) sMatches[tid] += sMatches[tid + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u && sMatches[0] > 0ul) zmAtomicAddU64(errOut + 1u, sMatches[0]);
    }
    if (useSmem1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            uint pk = atomic_load_explicit(&m1Key[tid], memory_order_relaxed);
            if (pk != kZmEmptyKey32) {
                uint chosen = zmInsertGlobalMode1(pk, cfg, htKeyOrRep);
                if (chosen == 0xFFFFFFFFu) {
                    atomic_fetch_or_explicit(overflow, 1u, memory_order_relaxed);
                } else {
                    device atomic_uint *slotAcc = htAcc + ulong(chosen) * ulong(cfg.accWords);
                    for (uint a = 0u; a < cfg.numAggs; ++a) {
                        ZmAggDesc ad = cfg.aggs[a];
                        uint idx = tid * 4u + a;
                        uint cnt = atomic_load_explicit(&m1Cnt[idx], memory_order_relaxed);
                        if (cnt == 0u) continue;
                        device atomic_uint *ap = slotAcc + ad.accOff;
                        zmAtomicAddU64(ap + 4u, ulong(cnt));
                        if (ad.op == 2u || ad.op == 4u) {
                            uint w0 = atomic_load_explicit(&m1Sum4[idx * 4u + 0u], memory_order_relaxed);
                            uint w1 = atomic_load_explicit(&m1Sum4[idx * 4u + 1u], memory_order_relaxed);
                            uint w2 = atomic_load_explicit(&m1Sum4[idx * 4u + 2u], memory_order_relaxed);
                            uint w3 = atomic_load_explicit(&m1Sum4[idx * 4u + 3u], memory_order_relaxed);
                            MetalI128 sv{ulong(w0) | (ulong(w1) << 32u), long(ulong(w2) | (ulong(w3) << 32u))};
                            zmAtomicAddI128(ap, sv, false, errOut);
                        }
                    }
                }
            }
        }
    }
}

kernel void zm_right_unmatched_agg(device const ZmColDesc *cols [[buffer(0)]],
                                   device const ZmStageDesc *stages [[buffer(1)]],
                                   device const VmParams *progs [[buffer(2)]],
                                   device atomic_uint *htKeyOrRep [[buffer(3)]],
                                   device atomic_uint *htTag [[buffer(4)]],
                                   device atomic_uint *htAcc [[buffer(5)]],
                                   device atomic_uint *sentUsed [[buffer(6)]],
                                   device atomic_uint *overflow [[buffer(7)]],
                                   device atomic_uint *errOut [[buffer(8)]],
                                   constant ZmCfg &cfg [[buffer(9)]],
                                   uint gid [[thread_position_in_grid]],
                                   uint gridSize [[threads_per_grid]]) {
    ZmStageDesc st = stages[0];
    if (st.bMatchedAddr == 0ul) return;
    device const uint *bm = (device const uint *)st.bMatchedAddr;
    MetalI128 uSum[8]{};
    SoftF64 uFsum[8]{};
    ulong uMM[8]{};
    ulong uCnt[8]{};
    int rids[9];
    for (uint i = 0u; i < 9u; ++i) rids[i] = -1;
    for (uint b = gid; b < st.builds; b += gridSize) {
        if (atomic_load_explicit(overflow, memory_order_relaxed) != 0u) break;
        if (bm[b] != 0u) continue;
        rids[0] = int(b);
        rids[1] = -1;
        ulong rmDummy = 0ul;
        zmProcessMatchedTuple(cols, progs, cfg, rids, htKeyOrRep, htTag, htAcc,
                              sentUsed, overflow, errOut, uSum, uFsum, uMM, uCnt,
                              nullptr, nullptr, nullptr, rmDummy);
        if (rmDummy > 0ul) zmAtomicAddU64(errOut + 1u, rmDummy);
    }
}

kernel void zm_count_groups(device const uint *htKeyOrRep [[buffer(0)]],
                            device const uint *sentUsed [[buffer(1)]],
                            device atomic_uint *groupCount [[buffer(2)]],
                            constant ZmCfg &cfg [[buffer(3)]],
                            uint slot [[thread_position_in_grid]]) {
    uint totalSlots = cfg.htCap + ((cfg.mode == 1u) ? 2u : 0u);
    if (slot >= totalSlots) return;
    bool active = false;
    if (cfg.mode == 1u) {
        active = (slot < cfg.htCap) ? (htKeyOrRep[slot] != kZmEmptyKey32) : (sentUsed[slot - cfg.htCap] != 0u);
    } else {
        active = (htKeyOrRep[slot] != 0u);
    }
    uint wsum = simd_sum(uint(active));
    if (simd_is_first() && wsum > 0u) {
        atomic_fetch_add_explicit(groupCount, wsum, memory_order_relaxed);
    }
}

inline void zmWriteFixedVal(ulong dstAddr, uint dtype, uint g, ulong lo, long hi) {
    device uchar *p = (device uchar *)dstAddr;
    switch (dtype) {
        case 0u: case 4u: case 10u: p[g] = uchar(lo); break;
        case 1u: case 5u: ((device ushort *)p)[g] = ushort(lo); break;
        case 2u: case 6u: case 8u: ((device uint *)p)[g] = uint(lo); break;
        case 3u: case 7u: case 9u: ((device ulong *)p)[g] = lo; break;
        case 12u: ((device MetalI128 *)p)[g] = MetalI128{lo, hi}; break;
    }
}

inline void zmSetValidBit(ulong validAddr, uint g) {
    if (validAddr == 0ul) return;
    device atomic_uint *bits = (device atomic_uint *)validAddr;
    atomic_fetch_or_explicit(&bits[g >> 5u], 1u << (g & 31u), memory_order_relaxed);
}

kernel void zm_compact_out(device const ZmColDesc *cols [[buffer(0)]],
                           device const VmParams *progs [[buffer(1)]],
                           device const uint *htKeyOrRep [[buffer(2)]],
                           device const uint *htAcc [[buffer(3)]],
                           device const uint *sentUsed [[buffer(4)]],
                           device atomic_uint *outCursor [[buffer(5)]],
                           device int *outRepRows [[buffer(6)]],
                           constant ZmCfg &cfg [[buffer(7)]],
                           uint slot [[thread_position_in_grid]]) {
    uint totalSlots = cfg.htCap + ((cfg.mode == 1u) ? 2u : 0u);
    if (slot >= totalSlots) return;
    bool active = false;
    if (cfg.mode == 1u) {
        active = (slot < cfg.htCap) ? (htKeyOrRep[slot] != kZmEmptyKey32) : (sentUsed[slot - cfg.htCap] != 0u);
    } else if (cfg.mode == 2u) {
        active = (htKeyOrRep[slot] != 0u);
    }
    if (!active) return;

    uint g = atomic_fetch_add_explicit(outCursor, 1u, memory_order_relaxed);
    if (g >= cfg.capGroups) return;

    if (cfg.mode == 1u) {
        bool isSent = (slot >= cfg.htCap);
        uint sidx = isSent ? (slot - cfg.htCap) : 0u;
        uint pk = isSent ? kZmEmptyKey32 : htKeyOrRep[slot];
        uint bitPos = 0u;
        for (uint k = 0u; k < cfg.numKeys; ++k) {
            ZmKeySpec ks = cfg.keys[k];
            bool valid = true;
            ulong kv = 0ul;
            if (ks.bitWidth == 32u || ks.bitWidth == 33u) {
                if (isSent && sidx == 1u) valid = false;
                else {
                    kv = ulong(pk);
                    if (ks.dtype == 8u) kv = zmFromOrdKey64(8u, kv);
                    else if (ks.dtype <= 3u) kv = as_type<ulong>(long(int(pk)));
                }
            } else {
                uint w = ks.bitWidth;
                uint entry = pk >> bitPos;
                valid = (entry & 1u) != 0u;
                uint mask = (w >= 32u) ? 0xFFFFFFFFu : ((1u << w) - 1u);
                uint raw32 = (entry >> 1u) & mask;
                kv = ulong(raw32);
                if (ks.dtype <= 3u && w < 32u) {
                    uint sh = 32u - w;
                    kv = as_type<ulong>(long(int(raw32 << sh) >> sh));
                }
                bitPos += (w + 1u);
            }
            if (valid) {
                if (cfg.outKeyData[k]) zmWriteFixedVal(cfg.outKeyData[k], ks.outDtype, g, kv, 0l);
                zmSetValidBit(cfg.outKeyValid[k], g);
            } else if (cfg.outKeyData[k]) {
                zmWriteFixedVal(cfg.outKeyData[k], ks.outDtype, g, 0ul, 0l);
            }
        }
    } else if (cfg.mode == 2u) {
        int rids[9]{};
        int kRow = int(htKeyOrRep[slot]) - 2;
        rids[cfg.keyTableIdx] = kRow;
        for (uint k = 0u; k < cfg.numKeys; ++k) {
            ZmKeySpec ks = cfg.keys[k];
            if (ks.dtype == 11u) {
                if (outRepRows) {
                    int phys = zmResolveRow(cols[ks.colIdx], kRow);
                    outRepRows[ulong(k) * ulong(cfg.capGroups) + ulong(g)] = phys;
                }
                continue;
            }
            VmValue val = (ks.exprIdx != 0xFFFFFFFFu)
                              ? zmEvalProg(cols, progs[ks.exprIdx], rids)
                              : zmLoadVmCol(cols, ks.colIdx, rids);
            if (val.valid) {
                if (cfg.outKeyData[k]) zmWriteFixedVal(cfg.outKeyData[k], ks.outDtype, g, val.bits.lo, val.bits.hi);
                zmSetValidBit(cfg.outKeyValid[k], g);
            } else if (cfg.outKeyData[k]) {
                zmWriteFixedVal(cfg.outKeyData[k], ks.outDtype, g, 0ul, 0l);
            }
        }
    }

    device const uint *base = htAcc + ulong(slot) * ulong(cfg.accWords);
    for (uint a = 0u; a < cfg.numAggs; ++a) {
        ZmAggDesc ad = cfg.aggs[a];
        device const uint *ap = base + ad.accOff;
        ulong cnt = ulong(ap[4]) | (ulong(ap[5]) << 32u);
        if (ad.op == 0u || ad.op == 1u) {
            zmWriteFixedVal(ad.outData, ad.outDtype, g, cnt, 0l);
            zmSetValidBit(ad.outValid, g);
            continue;
        }
        if (cnt == 0ul) {
            zmWriteFixedVal(ad.outData, ad.outDtype, g, 0ul, 0l);
            continue;
        }
        zmSetValidBit(ad.outValid, g);
        if (ad.op == 2u) {
            ulong lo = ulong(ap[0]) | (ulong(ap[1]) << 32u);
            long hi = as_type<long>(ulong(ap[2]) | (ulong(ap[3]) << 32u));
            zmWriteFixedVal(ad.outData, ad.outDtype, g, lo, hi);
        } else if (ad.op == 4u) {
            ulong lo = ulong(ap[0]) | (ulong(ap[1]) << 32u);
            long hi = as_type<long>(ulong(ap[2]) | (ulong(ap[3]) << 32u));
            SoftF64 sumF = agg_double(SoftI128{lo, hi});
            SoftF64 avgF = f64_div(sumF, f64_from_u64(cnt));
            zmWriteFixedVal(ad.outData, ad.outDtype, g, avgF.bits, 0l);
            if (ad.outAvg != 0ul) {
                device ulong *av = (device ulong *)ad.outAvg;
                av[ulong(g) * 2ul + 0ul] = sumF.bits;
                av[ulong(g) * 2ul + 1ul] = cnt;
            }
        } else if (ad.op == 5u || ad.op == 6u) {
            ulong ord = ulong(ap[0]) | (ulong(ap[1]) << 32u);
            ulong raw = zmFromOrdKey64(ad.inDtype, ord);
            zmWriteFixedVal(ad.outData, ad.outDtype, g, raw, 0l);
        }
    }
}
