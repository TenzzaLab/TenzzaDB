// SPDX-License-Identifier: Apache-2.0
// L2-Partitioned + SIMD-Adjacent-Dedup COUNT(DISTINCT) for Apple Silicon Metal 4
// (100% general, 32-bit atomics only, divergence-safe SIMD ops!)

struct DistL2Cfg {
    uint rows;
    uint groups;         // 1 for ungrouped, G for grouped
    uint numParts;       // 128..1024
    uint logParts;       // 7..10
    uint numHistBlocks;  // <= 512
    uint htCap;          // per-worker power-of-2 HT capacity (2048..65536)
    uint numWorkers;     // persistent threadgroups
    uint dtype;          // TenzzaDtype
    uint flags;          // bit0=hasValid, bit1=hasFilter, bit2=hasGlobalMask, bit3=isGrouped, bit4=isDictCode
    uint pad;
};

inline bool distBit(device const ulong *bits, uint idx) {
    return (((bits[idx >> 6u] >> (idx & 63u)) & 1ul) != 0ul);
}

inline ulong distMix64(ulong x) {
    x ^= x >> 30u;
    x *= 0xbf58476d1ce4e5b9ul;
    x ^= x >> 27u;
    x *= 0x94d049bb133111ebul;
    x ^= x >> 31u;
    return x;
}

inline ulong distLoadNorm(device const uchar *data, device const uint *codes,
                          uint dtype, uint isDict, uint row) {
    if (isDict) return ulong(codes[row]);
    switch (dtype) {
        case 0u: return ulong(long(((device const char *)data)[row]));
        case 1u: return ulong(long(((device const short *)data)[row]));
        case 2u: return ulong(long(((device const int *)data)[row]));
        case 3u: return ((device const ulong *)data)[row];
        case 4u: case 10u: return ulong(data[row]);
        case 5u: return ulong(((device const ushort *)data)[row]);
        case 6u: return ulong(((device const uint *)data)[row]);
        case 7u: return ((device const ulong *)data)[row];
        case 8u: {
            uint u = ((device const uint *)data)[row];
            uint m = u & 0x7FFFFFFFu;
            if (m == 0u) u = 0u;
            else if (m > 0x7F800000u) u = 0x7FC00000u;
            return ulong(u);
        }
        case 9u: {
            ulong u = ((device const ulong *)data)[row];
            ulong m = u & 0x7FFFFFFFFFFFFFFFul;
            if (m == 0ul) u = 0ul;
            else if (m > 0x7FF0000000000000ul) u = 0x7FF8000000000000ul;
            return u;
        }
        default: return 0ul;
    }
}

// Evaluate row eligibility + 1-cycle divergence-safe SIMDgroup adjacent dedup.
// Both dist_l2_hist and dist_l2_scatter iterate with IDENTICAL tile mapping, so `keep` is 100% deterministic!
inline bool distEvalAndDedup(device const uchar *data,
                             device const uint *codes,
                             device const ulong *valid,
                             device const ulong *filter,
                             device const ulong *globalMask,
                             device const uint *rowGroups,
                             constant DistL2Cfg &cfg,
                             uint row,
                             uint lane,
                             thread uint &outGid,
                             thread ulong &outVal,
                             thread ulong &outHash) {
    bool act = (row < cfg.rows);
    if (act && (cfg.flags & 4u) != 0u && globalMask && !distBit(globalMask, row)) act = false;
    if (act && (cfg.flags & 2u) != 0u && filter && !distBit(filter, row)) act = false;
    if (act && (cfg.flags & 1u) != 0u && valid && !distBit(valid, row)) act = false;
    uint gid = 0u;
    if (act && (cfg.flags & 8u) != 0u) {
        gid = rowGroups[row];
        if (gid >= cfg.groups) act = false;
    }
    ulong val = 0ul;
    if (act) {
        if ((cfg.flags & 16u) != 0u) {
            uint c = codes[row];
            if (c == 0xFFFFFFFFu) act = false;
            else val = ulong(c);
        } else {
            val = distLoadNorm(data, codes, cfg.dtype, 0u, row);
        }
    }
    // Unconditional divergence-safe simd_shuffle_up across all 32 lanes!
    uint prevAct = simd_shuffle_up(uint(act), 1u);
    uint prevGid = simd_shuffle_up(gid, 1u);
    uint2 v2 = as_type<uint2>(val);
    uint2 pv2 = simd_shuffle_up(v2, 1u);
    ulong prevVal = as_type<ulong>(pv2);
    if (act && lane > 0u && prevAct != 0u && prevGid == gid && prevVal == val) {
        act = false;
    }
    if (act) {
        outGid = gid;
        outVal = val;
        outHash = distMix64(val ^ (ulong(gid) * 0x9e3779b97f4a7c15ul));
    }
    return act;
}

kernel void dist_l2_hist(device const uchar *data [[buffer(0)]],
                         device const uint *codes [[buffer(1)]],
                         device const ulong *valid [[buffer(2)]],
                         device const ulong *filter [[buffer(3)]],
                         device const ulong *globalMask [[buffer(4)]],
                         device const uint *rowGroups [[buffer(5)]],
                         device uint *blockHist [[buffer(6)]],
                         constant DistL2Cfg &cfg [[buffer(7)]],
                         uint bid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint sHist[1024];
    const uint P = cfg.numParts;
    for (uint p = tid; p < P; p += 256u) {
        atomic_store_explicit(&sHist[p], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint shift = 64u - cfg.logParts;
    const uint stride = cfg.numHistBlocks * 256u;
    const uint nIters = (cfg.rows + stride - 1u) / stride;
    for (uint iter = 0u; iter < nIters; ++iter) {
        uint row = iter * stride + bid * 256u + tid;
        uint gid = 0u;
        ulong val = 0ul, h = 0ul;
        if (distEvalAndDedup(data, codes, valid, filter, globalMask, rowGroups, cfg, row, lane, gid, val, h)) {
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

kernel void dist_l2_prefix(device const uint *blockHist [[buffer(0)]],
                           device uint *blockOff [[buffer(1)]],
                           device uint *partOff [[buffer(2)]],
                           constant DistL2Cfg &cfg [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sPartCnt[1024];
    threadgroup uint sPartBase[1024];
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

kernel void dist_l2_scatter(device const uchar *data [[buffer(0)]],
                            device const uint *codes [[buffer(1)]],
                            device const ulong *valid [[buffer(2)]],
                            device const ulong *filter [[buffer(3)]],
                            device const ulong *globalMask [[buffer(4)]],
                            device const uint *rowGroups [[buffer(5)]],
                            device const uint *blockOff [[buffer(6)]],
                            device uint4 *tuples [[buffer(7)]],
                            constant DistL2Cfg &cfg [[buffer(8)]],
                            uint bid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint sOff[1024];
    const uint P = cfg.numParts;
    device const uint *myOff = blockOff + ulong(bid) * P;
    for (uint p = tid; p < P; p += 256u) {
        atomic_store_explicit(&sOff[p], myOff[p], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint shift = 64u - cfg.logParts;
    const uint stride = cfg.numHistBlocks * 256u;
    const uint nIters = (cfg.rows + stride - 1u) / stride;
    for (uint iter = 0u; iter < nIters; ++iter) {
        uint row = iter * stride + bid * 256u + tid;
        uint gid = 0u;
        ulong val = 0ul, h = 0ul;
        if (distEvalAndDedup(data, codes, valid, filter, globalMask, rowGroups, cfg, row, lane, gid, val, h)) {
            uint part = uint(h >> shift);
            uint dst = atomic_fetch_add_explicit(&sOff[part], 1u, memory_order_relaxed);
            tuples[dst] = uint4(uint(val), uint(val >> 32u), gid, uint(h));
        }
    }
}

kernel void dist_l2_reduce(device const uint *partOff [[buffer(0)]],
                           device const uint4 *tuples [[buffer(1)]],
                           device atomic_uint *htRep [[buffer(2)]],
                           device atomic_uint *nextPart [[buffer(3)]],
                           device atomic_uint *gCounts [[buffer(4)]],
                           device atomic_uint *overflow [[buffer(5)]],
                           constant DistL2Cfg &cfg [[buffer(6)]],
                           uint bid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sPart;
    threadgroup atomic_uint sSmemHt[2048]; // 8 KB on-chip SRAM fast path for small partitions!
    threadgroup atomic_uint sGrpCnt[512];  // 2 KB on-chip per-group distinct accumulator (eliminates global atomic storm!)
    const uint maxHtCap = cfg.htCap;
    device atomic_uint *wRep = htRep + ulong(bid) * maxHtCap;
    const bool singleGroup = (cfg.groups == 1u);
    const bool useLocalGrp = (cfg.groups <= 512u);

    while (true) {
        if (tid == 0u) {
            uint np = cfg.numParts;
            if (atomic_load_explicit(&overflow[0], memory_order_relaxed) == 0u) {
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

        if (useLocalGrp) {
            for (uint g = tid; g < cfg.groups; g += 256u) {
                atomic_store_explicit(&sGrpCnt[g], 0u, memory_order_relaxed);
            }
        }

        if (pCnt <= 1024u) {
            // 100% ON-CHIP THREADGROUP SRAM DEDUP (ZERO device HT traffic!)
            for (uint s = tid; s < 2048u; s += 256u) {
                atomic_store_explicit(&sSmemHt[s], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint localUniq = 0u;
            for (uint loc = tid; loc < pCnt; loc += 256u) {
                uint4 t = tuples[pStart + loc];
                uint slot = t.w & 2047u;
                bool inserted = false;
                for (uint probe = 0u; probe < 2048u; ++probe) {
                    uint cur = atomic_load_explicit(&sSmemHt[slot], memory_order_relaxed);
                    if (cur == 0u) {
                        uint exp = 0u;
                        if (atomic_compare_exchange_weak_explicit(&sSmemHt[slot], &exp, loc + 1u,
                                                                  memory_order_relaxed, memory_order_relaxed)) {
                            inserted = true;
                            break;
                        }
                        if (exp == 0u) { --probe; continue; }
                        cur = exp;
                    }
                    uint4 ct = tuples[pStart + (cur - 1u)];
                    if (ct.x == t.x && ct.y == t.y && ct.z == t.z) break;
                    slot = (slot + 1u) & 2047u;
                }
                if (inserted) {
                    if (singleGroup) ++localUniq;
                    else if (useLocalGrp) atomic_fetch_add_explicit(&sGrpCnt[t.z], 1u, memory_order_relaxed);
                    else atomic_fetch_add_explicit(&gCounts[t.z], 1u, memory_order_relaxed);
                }
            }
            if (singleGroup && localUniq) {
                atomic_fetch_add_explicit(&sGrpCnt[0], localUniq, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (useLocalGrp) {
                for (uint g = tid; g < cfg.groups; g += 256u) {
                    uint u = atomic_load_explicit(&sGrpCnt[g], memory_order_relaxed);
                    if (u) atomic_fetch_add_explicit(&gCounts[g], u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            continue;
        }

        // L2-resident worker hash table path (sized tightly to pCnt!)
        uint htCap = 2048u;
        uint need = pCnt * 2u;
        while (htCap < need && htCap < maxHtCap) htCap <<= 1u;
        const uint htMask = htCap - 1u;
        for (uint s = tid; s < htCap; s += 256u) {
            atomic_store_explicit(&wRep[s], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        uint localUniq = 0u;
        for (uint loc = tid; loc < pCnt; loc += 256u) {
            uint4 t = tuples[pStart + loc];
            uint slot = t.w & htMask;
            bool inserted = false;
            bool found = false;
            for (uint probe = 0u; probe < htCap; ++probe) {
                uint cur = atomic_load_explicit(&wRep[slot], memory_order_relaxed);
                if (cur == 0u) {
                    uint exp = 0u;
                    if (atomic_compare_exchange_weak_explicit(&wRep[slot], &exp, loc + 1u,
                                                              memory_order_relaxed, memory_order_relaxed)) {
                        inserted = true;
                        found = true;
                        break;
                    }
                    if (exp == 0u) { --probe; continue; }
                    cur = exp;
                }
                uint4 ct = tuples[pStart + (cur - 1u)];
                if (ct.x == t.x && ct.y == t.y && ct.z == t.z) { found = true; break; }
                slot = (slot + 1u) & htMask;
            }
            if (!found) {
                atomic_store_explicit(&overflow[0], 1u, memory_order_relaxed);
                break;
            }
            if (inserted) {
                if (singleGroup) ++localUniq;
                else if (useLocalGrp) atomic_fetch_add_explicit(&sGrpCnt[t.z], 1u, memory_order_relaxed);
                else atomic_fetch_add_explicit(&gCounts[t.z], 1u, memory_order_relaxed);
            }
        }
        if (singleGroup && localUniq) {
            atomic_fetch_add_explicit(&sGrpCnt[0], localUniq, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (useLocalGrp) {
            for (uint g = tid; g < cfg.groups; g += 256u) {
                uint u = atomic_load_explicit(&sGrpCnt[g], memory_order_relaxed);
                if (u) atomic_fetch_add_explicit(&gCounts[g], u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

kernel void dist_l2_write_u64(device const uint *gCounts [[buffer(0)]],
                              device ulong *out64 [[buffer(1)]],
                              constant uint &groups [[buffer(2)]],
                              uint g [[thread_position_in_grid]]) {
    if (g < groups) out64[g] = ulong(gCounts[g]);
}
