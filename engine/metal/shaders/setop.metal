kernel void set_init(device uchar *heads [[buffer(0)]], uint row [[thread_position_in_grid]]) {
    heads[row] = row ? 0 : 3;
}

kernel void set_chars(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                      constant ulong &base [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    dst[base + row] = src[row];
}

kernel void set_copy(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                     uint row [[thread_position_in_grid]]) { dst[row] = src[row]; }

kernel void set_heads(device const JsKey *keys [[buffer(0)]], device const uchar *chars [[buffer(1)]],
                      device const uint *ids [[buffer(2)]], device uchar *heads [[buffer(3)]],
                      constant uint &mask [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    if (row && js_cmp(keys[ids[row]], keys[ids[row - 1]], chars)) heads[row] |= uchar(mask);
}

struct SetConfig { uint count, split, kind; };
kernel void set_keep(device const uint *ids [[buffer(0)]], device const uchar *heads [[buffer(1)]],
                     device uchar *keep [[buffer(2)]], constant SetConfig &cfg [[buffer(3)]],
                     uint row [[thread_position_in_grid]]) {
    if (!heads[row]) return;
    uint stop = row + 1;
    while (stop < cfg.count && !heads[stop]) ++stop;
    uint pivot = row;
    while (pivot < stop && ids[pivot] < cfg.split) ++pivot;
    uint lhs = pivot - row, rhs = stop - pivot;
    uint take = cfg.kind == 0 ? 1u : cfg.kind == 2 ? uint(lhs && rhs) :
                cfg.kind == 3 ? min(lhs, rhs) : cfg.kind == 4 ? uint(lhs && !rhs) : lhs - min(lhs, rhs);
    for (uint pos = row; pos < stop; ++pos) keep[ids[pos]] = pos - row < take;
}

kernel void set_emit(device const uint *selected [[buffer(0)]], device uchar *side [[buffer(1)]],
                     device uint *ids [[buffer(2)]], constant SetConfig &cfg [[buffer(3)]],
                     uint row [[thread_position_in_grid]]) {
    uint index = cfg.kind == 1 ? row : selected[row];
    side[row] = index >= cfg.split;
    ids[row] = index >= cfg.split ? index - cfg.split : index;
}

struct SetColDesc {
    device const uchar *lData, *rData;
    device const uint *lValid, *rValid;
    device const uint *lOffs, *rOffs;
    device const uint *lLens, *rLens;
    uint dtype, pad;
};
struct SetUnionParams {
    uint leftRows, totalRows, numCols, pad;
    SetColDesc cols[4];
};

inline uint set_u_hash(constant SetUnionParams &cfg, uint gRow) {
    bool isR = gRow >= cfg.leftRows;
    uint r = isR ? (gRow - cfg.leftRows) : gRow;
    uint h = 2166136261u;
    for (uint c = 0; c < cfg.numCols; ++c) {
        SetColDesc cd = cfg.cols[c];
        device const uint *vb = isR ? cd.rValid : cd.lValid;
        bool valid = !vb || agg_bit(vb, r);
        if (!valid) { h = agg_mix(h ^ 0x9e3779b9u); continue; }
        device const uchar *data = isR ? cd.rData : cd.lData;
        if (cd.dtype == 11) {
            device const uint *offs = isR ? cd.rOffs : cd.lOffs;
            device const uint *lens = isR ? cd.rLens : cd.lLens;
            uint s = offs[r], l = lens ? lens[r] : (offs[r + 1] - s);
            uint d = 2166136261u;
            for (uint p = 0; p < l; ++p) d = (d ^ data[s + p]) * 16777619u;
            h = agg_mix(h ^ d ^ (l * 2654435761u));
        } else {
            MetalI128 kv = agg_key(data, cd.dtype, r, true);
            h = agg_mix(h ^ uint(kv.lo) ^ agg_mix(uint(kv.lo >> 32)) ^ agg_mix(uint(kv.hi)));
        }
    }
    return h;
}

inline bool set_u_eq(constant SetUnionParams &cfg, uint gA, uint gB) {
    bool rA = gA >= cfg.leftRows, rB = gB >= cfg.leftRows;
    uint iA = rA ? (gA - cfg.leftRows) : gA, iB = rB ? (gB - cfg.leftRows) : gB;
    for (uint c = 0; c < cfg.numCols; ++c) {
        SetColDesc cd = cfg.cols[c];
        device const uint *vA = rA ? cd.rValid : cd.lValid;
        device const uint *vB = rB ? cd.rValid : cd.lValid;
        bool okA = !vA || agg_bit(vA, iA), okB = !vB || agg_bit(vB, iB);
        if (okA != okB) return false;
        if (!okA) continue;
        device const uchar *dA = rA ? cd.rData : cd.lData;
        device const uchar *dB = rB ? cd.rData : cd.lData;
        if (cd.dtype == 11) {
            device const uint *oA = rA ? cd.rOffs : cd.lOffs;
            device const uint *oB = rB ? cd.rOffs : cd.lOffs;
            device const uint *lnA = rA ? cd.rLens : cd.lLens;
            device const uint *lnB = rB ? cd.rLens : cd.lLens;
            uint sA = oA[iA], sB = oB[iB];
            uint lA = lnA ? lnA[iA] : (oA[iA + 1] - sA);
            uint lB = lnB ? lnB[iB] : (oB[iB + 1] - sB);
            if (lA != lB) return false;
            for (uint p = 0; p < lA; ++p) if (dA[sA + p] != dB[sB + p]) return false;
        } else {
            MetalI128 a = agg_key(dA, cd.dtype, iA, true);
            MetalI128 b = agg_key(dB, cd.dtype, iB, true);
            if (a.lo != b.lo || a.hi != b.hi) return false;
        }
    }
    return true;
}

kernel void set_union_fast(device atomic_uint *htRep [[buffer(0)]],
                           device atomic_uint *overflowFlag [[buffer(1)]],
                           constant SetUnionParams &cfg [[buffer(2)]],
                           uint gid [[thread_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint gridSize [[threads_per_grid]]) {
    threadgroup atomic_uint cacheRep[128];
    if (tid < 128u) atomic_store_explicit(cacheRep + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(overflowFlag, memory_order_relaxed)) return;
    for (uint row = gid; row < cfg.totalRows; row += gridSize) {
        uint h = set_u_hash(cfg, row);
        uint cIdx = h & 127u;
        uint cRep = atomic_load_explicit(cacheRep + cIdx, memory_order_relaxed);
        if (cRep && set_u_eq(cfg, row, cRep - 1u)) continue;
        uint cur = h & 4095u;
        bool placed = false;
        for (uint probe = 0; probe < 64u; ++probe) {
            uint owner = atomic_load_explicit(htRep + cur, memory_order_relaxed);
            if (owner == 0u) {
                uint expected = 0u;
                while (!atomic_compare_exchange_weak_explicit(htRep + cur, &expected, row + 1u,
                                                              memory_order_relaxed, memory_order_relaxed) && expected == 0u) {}
                if (expected == 0u) {
                    atomic_store_explicit(cacheRep + cIdx, row + 1u, memory_order_relaxed);
                    placed = true;
                    break;
                }
                owner = expected;
            }
            if (set_u_eq(cfg, row, owner - 1u)) {
                atomic_store_explicit(cacheRep + cIdx, owner, memory_order_relaxed);
                placed = true;
                break;
            }
            cur = (cur + 1u) & 4095u;
        }
        if (!placed) {
            atomic_store_explicit(overflowFlag, 1u, memory_order_relaxed);
            return;
        }
    }
}

kernel void set_union_compact(device const uint *htRep [[buffer(0)]], device const uint *overflowFlag [[buffer(1)]],
                              device uint *outSelected [[buffer(2)]], device atomic_uint *outCount [[buffer(3)]],
                              uint slot [[thread_position_in_grid]]) {
    if (*overflowFlag) return;
    uint rep = htRep[slot];
    if (!rep) return;
    uint idx = atomic_fetch_add_explicit(outCount, 1u, memory_order_relaxed);
    outSelected[idx] = rep - 1u;
}

struct SetHashCfg {
    SetUnionParams base;
    uint htMask;
    uint mode;      // 0=UNION, 1=INTERSECT, 2=EXCEPT
    uint buildOff;
    uint buildCnt;
    uint probeOff;
    uint probeCnt;
};

kernel void set_hash_build(device atomic_uint *htRep [[buffer(0)]],
                           device atomic_uint *htTag [[buffer(1)]],
                           device atomic_uint *ovf [[buffer(2)]],
                           constant SetHashCfg &cfg [[buffer(3)]],
                           uint tid [[thread_position_in_grid]]) {
    if (tid >= cfg.buildCnt) return;
    if (atomic_load_explicit(ovf, memory_order_relaxed)) return;
    uint gRow = cfg.buildOff + tid;
    uint h = set_u_hash(cfg.base, gRow);
    uint tag = h ? h : 1u;
    uint slot = h & cfg.htMask;
    for (uint probe = 0u; probe < 128u; ++probe) {
        uint cur = atomic_load_explicit(&htRep[slot], memory_order_relaxed);
        bool inserted = false;
        while (cur == 0u) {
            uint exp = 0u;
            if (atomic_compare_exchange_weak_explicit(&htRep[slot], &exp, gRow + 1u,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                atomic_store_explicit(&htTag[slot], tag, memory_order_relaxed);
                inserted = true;
                break;
            }
            cur = exp;
        }
        if (inserted) return;
        uint st = atomic_load_explicit(&htTag[slot], memory_order_relaxed);
        if ((st == 0u || st == tag) && set_u_eq(cfg.base, gRow, cur - 1u)) return;
        slot = (slot + 1u) & cfg.htMask;
    }
    atomic_store_explicit(ovf, 1u, memory_order_relaxed);
}

kernel void set_hash_probe(device const uint *htRep [[buffer(0)]],
                           device const uint *htTag [[buffer(1)]],
                           device atomic_uint *htHit [[buffer(2)]],
                           device const uint *ovf [[buffer(3)]],
                           constant SetHashCfg &cfg [[buffer(4)]],
                           uint tid [[thread_position_in_grid]]) {
    if (tid >= cfg.probeCnt || *ovf) return;
    uint gRow = cfg.probeOff + tid;
    uint h = set_u_hash(cfg.base, gRow);
    uint tag = h ? h : 1u;
    uint slot = h & cfg.htMask;
    for (uint probe = 0u; probe < 128u; ++probe) {
        uint cur = htRep[slot];
        if (cur == 0u) return;
        uint st = htTag[slot];
        if ((st == 0u || st == tag) && set_u_eq(cfg.base, gRow, cur - 1u)) {
            atomic_store_explicit(&htHit[slot], 1u, memory_order_relaxed);
            return;
        }
        slot = (slot + 1u) & cfg.htMask;
    }
}

kernel void set_hash_compact(device const uint *htRep [[buffer(0)]],
                             device const uint *htHit [[buffer(1)]],
                             device const uint *ovf [[buffer(2)]],
                             device uint *outSel [[buffer(3)]],
                             device atomic_uint *outCnt [[buffer(4)]],
                             constant SetHashCfg &cfg [[buffer(5)]],
                             uint slot [[thread_position_in_grid]]) {
    if (*ovf || slot > cfg.htMask) return;
    uint rep = htRep[slot];
    if (rep == 0u) return;
    if (cfg.mode == 1u && htHit[slot] == 0u) return;
    if (cfg.mode == 2u && htHit[slot] != 0u) return;
    uint idx = atomic_fetch_add_explicit(outCnt, 1u, memory_order_relaxed);
    outSel[idx] = rep - 1u;
}
