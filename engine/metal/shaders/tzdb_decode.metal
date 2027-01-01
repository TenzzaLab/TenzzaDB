// SPDX-License-Identifier: Apache-2.0
// Apple Metal 4 GPU Decompression & Compressed Residency Shaders:
// - 32-lane SIMD-parallel order-0 rANS32 outer block decoder
// - .tzdb fixed inner decoders (CONSTANT, RAW, RLE, FOR_BP, DELTA_FOR_BP, DICT_BP, BYTE_SPLIT, DICT_BS)
// - DuckDB FixedComp segment decoders (CONST, RLE, BITPACKING [CONST/CONST_DELTA/FOR/DELTA_FOR], UNCOMPRESSED)
// - Compact 32-row-aligned FOR+BP resident pack/unpack/minmax kernels
// - Varchar Native GPU kernels (BP code remap/pack/unpack, FSST GPU decode, 16-entry FC dict, LocalDict weights)

struct TzdbRansBlockDesc {
    ulong srcOffset;
    ulong dstOffset;
    uint srcBytes;
    uint dstBytes;
};

inline ushort tzdb_u16_le(device const uchar *p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

inline uint tzdb_u32_le(device const uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

inline ulong tzdb_u64_le(device const uchar *p) {
    return ulong(tzdb_u32_le(p)) | (ulong(tzdb_u32_le(p + 4)) << 32);
}

inline ulong tzdb_raw_u(device const uchar *p, uint w) {
    if (w == 1u) return ulong(p[0]);
    if (w == 2u) return ulong(tzdb_u16_le(p));
    if (w == 4u) return ulong(tzdb_u32_le(p));
    return tzdb_u64_le(p);
}

inline void tzdb_write_elem(device uchar *dst, ulong row, uint eb, ulong val) {
    device uchar *p = dst + row * ulong(eb);
    if (eb == 1u) {
        p[0] = uchar(val);
    } else if (eb == 2u) {
        p[0] = uchar(val);
        p[1] = uchar(val >> 8);
    } else if (eb == 4u) {
        *(device uint *)p = uint(val);
    } else if (eb == 8u) {
        *(device ulong *)p = val;
    }
}

inline ulong tzdb_extend_raw(ulong raw, uint w, uint isSigned) {
    if (w == 1u) return isSigned ? ulong(long(char(raw))) : ulong(uchar(raw));
    if (w == 2u) return isSigned ? ulong(long(short(raw))) : ulong(ushort(raw));
    if (w == 4u) return isSigned ? ulong(long(int(raw))) : ulong(uint(raw));
    return raw;
}

inline ulong tzdb_unpack_u64_le(device const uchar *packed, uint idx, uint bw) {
    if (bw == 0u) return 0ul;
    ulong bitPos = ulong(idx) * ulong(bw);
    ulong byteIdx = bitPos >> 3;
    uint bitOff = uint(bitPos & 7ul);
    ulong v = 0ul;
    uint needBytes = (bitOff + bw + 7u) >> 3;
    for (uint b = 0u; b < needBytes && b < 8u; ++b) {
        v |= ulong(packed[byteIdx + b]) << (b * 8u);
    }
    v >>= bitOff;
    if (needBytes == 9u && bitOff > 0u) {
        v |= ulong(packed[byteIdx + 8u]) << (64u - bitOff);
    }
    if (bw < 64u) v &= ((1ul << bw) - 1ul);
    return v;
}

inline uint tzdb_unpack_u32_le(device const uchar *packed, uint idx, uint bw) {
    if (bw == 0u) return 0u;
    ulong bitPos = ulong(idx) * ulong(bw);
    ulong byteIdx = bitPos >> 3;
    uint bitOff = uint(bitPos & 7ul);
    ulong v = 0ul;
    uint needBytes = (bitOff + bw + 7u) >> 3;
    for (uint b = 0u; b < needBytes && b < 5u; ++b) {
        v |= ulong(packed[byteIdx + b]) << (b * 8u);
    }
    v >>= bitOff;
    if (bw < 32u) v &= ((1ul << bw) - 1ul);
    return uint(v);
}

inline ulong tzdb_simd_inclusive_sum_u64(ulong v, uint lane) {
    uint2 p = as_type<uint2>(v);
    for (ushort d = 1u; d < 32u; d <<= 1) {
        uint lo = simd_shuffle_up(p.x, d);
        uint hi = simd_shuffle_up(p.y, d);
        if (lane >= uint(d)) {
            ulong acc = as_type<ulong>(p) + as_type<ulong>(uint2(lo, hi));
            p = as_type<uint2>(acc);
        }
    }
    return as_type<ulong>(p);
}

inline ulong tzdb_simd_exclusive_sum_u64(ulong v, uint lane) {
    return tzdb_simd_inclusive_sum_u64(v, lane) - v;
}

// ---------------------------------------------------------------------------
// 1. 32-lane SIMD-parallel order-0 rANS32 outer block decoder (TG size = 32)
// ---------------------------------------------------------------------------
kernel void tzdb_decode_rans32_blocks(
    device const TzdbRansBlockDesc *blocks [[buffer(0)]],
    device const uchar *srcBase [[buffer(1)]],
    device uchar *dstBase [[buffer(2)]],
    device int *status [[buffer(3)]],
    uint lane [[thread_position_in_threadgroup]],
    uint blk [[threadgroup_position_in_grid]]) {
    TzdbRansBlockDesc bd = blocks[blk];
    threadgroup ushort s_freq[256];
    threadgroup ushort s_cdf[257];
    threadgroup uchar s_lut[4096];

    uint bad = 0u;
    if (lane == 0u) {
        if (bd.dstBytes == 0u) {
            status[blk] = (bd.srcBytes == 0u) ? 0 : -3;
            bad = 2u;
        } else if (bd.srcBytes < 772u) {
            status[blk] = -3;
            bad = 1u;
        } else {
            uint rawSize = tzdb_u32_le(srcBase + bd.srcOffset);
            if (rawSize > bd.dstBytes) { status[blk] = -4; bad = 1u; }
            else if (rawSize < bd.dstBytes) { status[blk] = -3; bad = 1u; }
        }
    }
    if (simd_broadcast(bad, 0u) != 0u) return;

    device const uchar *src = srcBase + bd.srcOffset;
    device uchar *dst = dstBase + bd.dstOffset;

    for (uint s = lane; s < 256u; s += 32u) {
        s_freq[s] = tzdb_u16_le(src + 4u + (s << 1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        uint acc = 0u;
        for (uint s = 0u; s < 256u; ++s) {
            s_cdf[s] = ushort(acc);
            acc += uint(s_freq[s]);
        }
        s_cdf[256] = ushort(acc);
        if (acc != 4096u) {
            status[blk] = -3;
            bad = 1u;
        }
    }
    if (simd_broadcast(bad, 0u) != 0u) return;

    for (uint s = lane; s < 256u; s += 32u) {
        uint f = uint(s_freq[s]);
        uint c = uint(s_cdf[s]);
        for (uint k = 0u; k < f; ++k) s_lut[c + k] = uchar(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint st = tzdb_u32_le(src + 516u + (lane << 2));
    uint cnt = tzdb_u32_le(src + 644u + (lane << 2));
    uint wOff = simd_prefix_exclusive_sum(cnt);
    uint totWords = simd_broadcast(wOff + cnt, 31u);
    if (st < 65536u || ulong(772u) + (ulong(totWords) << 1) != ulong(bd.srcBytes)) {
        if (lane == 0u) status[blk] = -3;
        return;
    }

    device const uchar *wBase = src + 772u;
    uint wPos = wOff;
    uint wEnd = wOff + cnt;
    uint laneErr = 0u;
    for (uint pos = lane; pos < bd.dstBytes; pos += 32u) {
        uint slot = st & 4095u;
        uchar sym = s_lut[slot];
        dst[pos] = sym;
        st = uint(s_freq[sym]) * (st >> 12) + (slot - uint(s_cdf[sym]));
        if (st < 65536u) {
            if (wPos >= wEnd) { laneErr = 1u; break; }
            uint w = uint(tzdb_u16_le(wBase + (ulong(wPos) << 1)));
            ++wPos;
            st = (st << 16) | w;
        }
    }
    if (st != 65536u || wPos != wEnd) laneErr = 1u;
    uint anyErr = simd_or(laneErr);
    if (lane == 0u) status[blk] = anyErr ? -3 : 0;
}

// ---------------------------------------------------------------------------
// 2. .tzdb Fixed Inner GPU Decompression Kernels
// ---------------------------------------------------------------------------
struct TzdbFixedGpuJob {
    ulong innerOff;
    ulong dstRowOff;
    ulong baseVal;
    ulong auxU64;
    ulong validOff;
    uint rowCount;
    uint elemBytes;
    uint innerCodec;
    uint validityMode;
    uint auxU0;
    uint auxU1;
    uint dataOff;
    uint dictLimit;
};

struct TzdbTileDesc {
    uint jobIdx;
    uint localStart;
    uint localCount;
    uint pad;
};

kernel void tzdb_inner_fixed_decode_tiles(
    device const TzdbFixedGpuJob *jobs [[buffer(0)]],
    device const TzdbTileDesc *tiles [[buffer(1)]],
    device const uchar *innerBuf [[buffer(2)]],
    device const uint *rlePrefix [[buffer(3)]],
    device uchar *dstValues [[buffer(4)]],
    uint tx [[thread_position_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    TzdbTileDesc tile = tiles[tg];
    TzdbFixedGpuJob job = jobs[tile.jobIdx];
    const uint eb = job.elemBytes;
    device const uchar *in = innerBuf + job.innerOff;

    for (uint i = tx; i < tile.localCount; i += 256u) {
        const uint r = tile.localStart + i;
        const ulong gr = job.dstRowOff + ulong(r);
        if (job.validityMode == 1u) {
            device uchar *p = dstValues + gr * ulong(eb);
            for (uint b = 0u; b < eb; ++b) p[b] = 0u;
            continue;
        }
        if (job.innerCodec == 0u) {
            device uchar *p = dstValues + gr * ulong(eb);
            for (uint b = 0u; b < eb; ++b) p[b] = in[b];
        } else if (job.innerCodec == 5u) {
            device const uchar *s = in + job.dataOff + ulong(r) * ulong(eb);
            device uchar *p = dstValues + gr * ulong(eb);
            for (uint b = 0u; b < eb; ++b) p[b] = s[b];
        } else if (job.innerCodec == 2u) {
            ulong u = tzdb_unpack_u64_le(in + job.dataOff, r, job.auxU0);
            tzdb_write_elem(dstValues, gr, eb, job.baseVal + u);
        } else if (job.innerCodec == 4u) {
            uint code = tzdb_unpack_u32_le(in + job.dataOff + job.auxU1, r, job.auxU0);
            if (code < job.dictLimit) {
                device const uchar *s = in + job.dataOff + ulong(code) * ulong(eb);
                device uchar *p = dstValues + gr * ulong(eb);
                for (uint b = 0u; b < eb; ++b) p[b] = s[b];
            }
        } else if (job.innerCodec == 6u) {
            device const uchar *planes = in + job.dataOff;
            uint ab = job.auxU0;
            if (eb == 16u) {
                device uchar *p = dstValues + gr * 16ul;
                for (uint b = 0u; b < 16u; ++b) {
                    p[b] = (b < ab) ? planes[ulong(b) * ulong(job.rowCount) + ulong(r)] : 0u;
                }
            } else {
                ulong delta = 0ul;
                for (uint b = 0u; b < ab; ++b) {
                    delta |= ulong(planes[ulong(b) * ulong(job.rowCount) + ulong(r)]) << (b * 8u);
                }
                ulong scale = (job.auxU64 > 1ul) ? job.auxU64 : 1ul;
                tzdb_write_elem(dstValues, gr, eb, job.baseVal + delta * scale);
            }
        } else if (job.innerCodec == 7u) {
            device const uchar *dvals = in + job.dataOff;
            device const uchar *planes = dvals + job.auxU1;
            uint cb = job.auxU0;
            uint code = uint(planes[r]);
            if (cb >= 2u) code |= uint(planes[ulong(job.rowCount) + ulong(r)]) << 8;
            if (code < job.dictLimit) {
                device const uchar *s = dvals + ulong(code) * ulong(eb);
                device uchar *p = dstValues + gr * ulong(eb);
                for (uint b = 0u; b < eb; ++b) p[b] = s[b];
            }
        } else if (job.innerCodec == 1u) {
            uint nRuns = job.auxU0;
            device const uint *pref = rlePrefix + job.auxU1;
            uint lo = 0u, hi = nRuns;
            while (lo + 1u < hi) {
                uint mid = (lo + hi) >> 1;
                if (pref[mid] <= r) lo = mid; else hi = mid;
            }
            device const uchar *s = in + job.dataOff + ulong(lo) * ulong(eb);
            device uchar *p = dstValues + gr * ulong(eb);
            for (uint b = 0u; b < eb; ++b) p[b] = s[b];
        }
    }
}

kernel void tzdb_inner_fixed_delta_decode(
    device const TzdbFixedGpuJob *jobs [[buffer(0)]],
    device const uint *deltaJobIndices [[buffer(1)]],
    device const uchar *innerBuf [[buffer(2)]],
    device uchar *dstValues [[buffer(3)]],
    uint tx [[thread_position_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    TzdbFixedGpuJob job = jobs[deltaJobIndices[tg]];
    if (job.validityMode == 1u || job.rowCount == 0u) return;
    const uint eb = job.elemBytes;
    device const uchar *in = innerBuf + job.innerOff;

    threadgroup ulong s_warp[8];
    const uint lane = tx & 31u;
    const uint warp = tx >> 5;
    ulong carry = job.baseVal;
    if (tx == 0u) tzdb_write_elem(dstValues, job.dstRowOff, eb, carry);

    for (uint base = 1u; base < job.rowCount; base += 256u) {
        const uint r = base + tx;
        ulong d = 0ul;
        if (r < job.rowCount) {
            if (job.innerCodec == 3u) {
                d = job.auxU64 + tzdb_unpack_u64_le(in + job.dataOff, r - 1u, job.auxU0);
            } else {
                device const uchar *planes = in + job.dataOff;
                uint ab = job.auxU0;
                ulong zz = 0ul;
                for (uint b = 0u; b < ab; ++b) {
                    zz |= ulong(planes[ulong(b) * ulong(job.rowCount) + ulong(r)]) << (b * 8u);
                }
                ulong sdelta = (zz >> 1) ^ (0ul - (zz & 1ul));
                ulong scale = (job.auxU64 > 1ul) ? job.auxU64 : 1ul;
                d = sdelta * scale;
            }
        }
        ulong wp = tzdb_simd_inclusive_sum_u64(d, lane);
        if (lane == 31u) s_warp[warp] = wp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            ulong v = (lane < 8u) ? s_warp[lane] : 0ul;
            ulong ex = tzdb_simd_exclusive_sum_u64(v, lane);
            if (lane < 8u) s_warp[lane] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong totalPrefix = wp + s_warp[warp];
        if (r < job.rowCount) {
            tzdb_write_elem(dstValues, job.dstRowOff + ulong(r), eb, carry + totalPrefix);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tx == 255u) s_warp[0] = totalPrefix;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        carry += s_warp[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void tzdb_write_valid_words(
    device const TzdbFixedGpuJob *jobs [[buffer(0)]],
    device const uchar *innerBuf [[buffer(1)]],
    device ulong *dstValid [[buffer(2)]],
    constant uint &numJobs [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (numJobs == 0u) return;
    ulong wordRow = ulong(gid) * 64ul;
    if (wordRow + 64ul <= jobs[0].dstRowOff) return;
    TzdbFixedGpuJob lastJ = jobs[numJobs - 1u];
    if (wordRow >= lastJ.dstRowOff + ulong(lastJ.rowCount)) return;
    uint lo = 0u, hi = numJobs;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        if (jobs[mid].dstRowOff <= wordRow) lo = mid; else hi = mid;
    }
    TzdbFixedGpuJob j = jobs[lo];
    if (wordRow >= j.dstRowOff && wordRow + 64ul <= j.dstRowOff + ulong(j.rowCount)) {
        if (j.validityMode == 0u) { dstValid[gid] = ~0ul; return; }
        if (j.validityMode == 1u) { dstValid[gid] = 0ul; return; }
        if ((j.dstRowOff & 63ul) == 0ul) {
            uint lw = uint((wordRow - j.dstRowOff) >> 6);
            dstValid[gid] = tzdb_u64_le(innerBuf + j.validOff + ulong(lw) * 8ul);
            return;
        }
    }
    ulong outW = dstValid[gid];
    uint cur = lo;
    for (uint b = 0u; b < 64u; ++b) {
        ulong gr = wordRow + ulong(b);
        while (cur < numJobs && gr >= jobs[cur].dstRowOff + ulong(jobs[cur].rowCount)) ++cur;
        if (cur >= numJobs) break;
        TzdbFixedGpuJob cj = jobs[cur];
        if (gr < cj.dstRowOff) continue;
        bool v = true;
        if (cj.validityMode == 1u) v = false;
        else if (cj.validityMode == 2u) {
            uint lr = uint(gr - cj.dstRowOff);
            ulong w = tzdb_u64_le(innerBuf + cj.validOff + ulong(lr >> 6) * 8ul);
            v = ((w >> (lr & 63u)) & 1ul) != 0ul;
        }
        if (v) outW |= (1ul << b);
        else outW &= ~(1ul << b);
    }
    dstValid[gid] = outW;
}

// ---------------------------------------------------------------------------
// 3. DuckDB FixedComp Segment GPU Decoders (TenzzaFixedCompSegInput)
// ---------------------------------------------------------------------------
struct DuckFixedSegGpu {
    ulong rowStart;
    ulong payloadOff;
    ulong validOff;
    long constVal;
    uint rowCount;
    uint encoding;
    uint srcWidth;
    uint isSigned;
    uint validKind;
    uint entryCount;
    uint auxOff;
    uint rlePrefixOff;
};

struct DuckBpGroupTile {
    uint segIdx;
    uint groupIdx;
};

inline ulong duck_extract_bp_smem(threadgroup const uint *s_bp, uint sb, uint lane, uint bw) {
    if (bw == 0u) return 0ul;
    threadgroup const uint *words = s_bp + sb * bw;
    uint bitPos = lane * bw;
    uint widx = bitPos >> 5;
    uint sh = bitPos & 31u;
    ulong val = ulong(words[widx]) >> sh;
    if (sh + bw > 32u) val |= ulong(words[widx + 1u]) << (32u - sh);
    if (sh + bw > 64u) val |= ulong(words[widx + 2u]) << (64u - sh);
    if (bw < 64u) val &= (1ul << bw) - 1ul;
    return val;
}

kernel void fixed_comp_unpack_duckdb_bp(
    device const DuckFixedSegGpu *segs [[buffer(0)]],
    device const DuckBpGroupTile *groups [[buffer(1)]],
    device const uchar *payload [[buffer(2)]],
    device uchar *dstValues [[buffer(3)]],
    uint tx [[thread_position_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    DuckBpGroupTile gt = groups[tg];
    DuckFixedSegGpu seg = segs[gt.segIdx];
    const uint w = seg.srcWidth;
    const uint maxBits = w * 8u;
    device const uchar *segBase = payload + seg.payloadOff;

    const uint gRow0 = gt.groupIdx * 2048u;
    if (gRow0 >= seg.rowCount) return;
    const uint gRows = min(2048u, seg.rowCount - gRow0);

    uint metaPos = seg.auxOff - (gt.groupIdx + 1u) * 4u;
    uint enc = tzdb_u32_le(segBase + metaPos);
    uint mode = enc >> 24;
    uint off = enc & 0x00FFFFFFu;
    device const uchar *gptr = segBase + off;

    threadgroup uint s_bp[512];
    threadgroup ulong s_warp[8];

    if (mode == 2u) {
        ulong cval = tzdb_raw_u(gptr, w);
        for (uint i = tx; i < gRows; i += 256u) {
            tzdb_write_elem(dstValues, seg.rowStart + ulong(gRow0 + i), w, cval);
        }
    } else if (mode == 3u) {
        ulong frameRaw = tzdb_raw_u(gptr, w);
        ulong constRaw = tzdb_raw_u(gptr + w, w);
        for (uint i = tx; i < gRows; i += 256u) {
            ulong raw = constRaw * ulong(i) + frameRaw;
            tzdb_write_elem(dstValues, seg.rowStart + ulong(gRow0 + i), w, raw);
        }
    } else if (mode == 5u) {
        ulong frameRaw = tzdb_raw_u(gptr, w);
        uint bw = uint(tzdb_raw_u(gptr + w, w));
        if (bw > maxBits) bw = maxBits;
        device const uchar *packed = segBase + off + 2u * w;
        for (uint t0 = 0u; t0 < gRows; t0 += 256u) {
            uint tRows = min(256u, gRows - t0);
            uint sub0 = t0 >> 5;
            uint nsubs = (tRows + 31u) >> 5;
            uint nbytes = nsubs * 4u * bw;
            device const uchar *inPtr = packed + ulong(sub0) * 4ul * ulong(bw);
            threadgroup uchar *bpBytes = (threadgroup uchar *)s_bp;
            for (uint b = tx; b < nbytes; b += 256u) bpBytes[b] = inPtr[b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tx < tRows) {
                ulong u = duck_extract_bp_smem(s_bp, tx >> 5, tx & 31u, bw);
                tzdb_write_elem(dstValues, seg.rowStart + ulong(gRow0 + t0 + tx), w, u + frameRaw);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (mode == 4u) {
        ulong frameRaw = tzdb_raw_u(gptr, w);
        uint bw = uint(tzdb_raw_u(gptr + w, w));
        if (bw > maxBits) bw = maxBits;
        ulong deltaRaw = tzdb_raw_u(gptr + 2u * w, w);
        device const uchar *packed = segBase + off + 3u * w;
        ulong carry = deltaRaw;
        const uint lane = tx & 31u;
        const uint warp = tx >> 5;
        for (uint t0 = 0u; t0 < gRows; t0 += 256u) {
            uint tRows = min(256u, gRows - t0);
            uint sub0 = t0 >> 5;
            uint nsubs = (tRows + 31u) >> 5;
            uint nbytes = nsubs * 4u * bw;
            device const uchar *inPtr = packed + ulong(sub0) * 4ul * ulong(bw);
            threadgroup uchar *bpBytes = (threadgroup uchar *)s_bp;
            for (uint b = tx; b < nbytes; b += 256u) bpBytes[b] = inPtr[b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong du = 0ul;
            if (tx < tRows) {
                du = duck_extract_bp_smem(s_bp, tx >> 5, tx & 31u, bw) + frameRaw;
            }
            ulong wp = tzdb_simd_inclusive_sum_u64(du, lane);
            if (lane == 31u) s_warp[warp] = wp;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                ulong v = (lane < 8u) ? s_warp[lane] : 0ul;
                ulong ex = tzdb_simd_exclusive_sum_u64(v, lane);
                if (lane < 8u) s_warp[lane] = ex;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong pref = wp + s_warp[warp];
            if (tx < tRows) {
                tzdb_write_elem(dstValues, seg.rowStart + ulong(gRow0 + t0 + tx), w, carry + pref);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tx == 255u) s_warp[0] = pref;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            carry += s_warp[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void fixed_comp_unpack_duckdb_other(
    device const DuckFixedSegGpu *segs [[buffer(0)]],
    device const TzdbTileDesc *tiles [[buffer(1)]],
    device const uchar *payload [[buffer(2)]],
    device const uint *rlePrefix [[buffer(3)]],
    device uchar *dstValues [[buffer(4)]],
    uint tx [[thread_position_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    TzdbTileDesc tile = tiles[tg];
    DuckFixedSegGpu seg = segs[tile.jobIdx];
    const uint w = seg.srcWidth;

    for (uint i = tx; i < tile.localCount; i += 256u) {
        const uint lr = tile.localStart + i;
        const ulong gr = seg.rowStart + ulong(lr);
        if (seg.encoding == 1u) {
            tzdb_write_elem(dstValues, gr, w, 0ul);
        } else if (seg.encoding == 0u) {
            tzdb_write_elem(dstValues, gr, w, ulong(seg.constVal));
        } else if (seg.encoding == 4u) {
            ulong raw = tzdb_raw_u(payload + seg.payloadOff + ulong(lr) * ulong(w), w);
            tzdb_write_elem(dstValues, gr, w, raw);
        } else if (seg.encoding == 2u) {
            device const uint *pref = rlePrefix + seg.rlePrefixOff;
            uint lo = 0u, hi = seg.entryCount;
            while (lo + 1u < hi) {
                uint mid = (lo + hi) >> 1;
                if (pref[mid] <= lr) lo = mid; else hi = mid;
            }
            ulong raw = tzdb_raw_u(payload + seg.payloadOff + 8ul + ulong(lo) * ulong(w), w);
            tzdb_write_elem(dstValues, gr, w, raw);
        }
    }
}

kernel void fixed_comp_write_duckdb_valid(
    device const DuckFixedSegGpu *segs [[buffer(0)]],
    device const uchar *validSrc [[buffer(1)]],
    device ulong *dstValid [[buffer(2)]],
    constant uint &numSegs [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    ulong wordRow = ulong(gid) * 64ul;
    uint lo = 0u, hi = numSegs;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        if (segs[mid].rowStart <= wordRow) lo = mid; else hi = mid;
    }
    DuckFixedSegGpu s = segs[lo];
    if (wordRow >= s.rowStart + ulong(s.rowCount)) return;
    if ((s.rowStart & 63ul) == 0ul && wordRow + 64ul <= s.rowStart + ulong(s.rowCount)) {
        if (s.validKind == 0u) { dstValid[gid] = ~0ul; return; }
        if (s.validKind == 1u) { dstValid[gid] = 0ul; return; }
        uint lw = uint((wordRow - s.rowStart) >> 6);
        dstValid[gid] = tzdb_u64_le(validSrc + s.validOff + ulong(lw) * 8ul);
        return;
    }
    ulong outW = 0ul;
    uint cur = lo;
    for (uint b = 0u; b < 64u; ++b) {
        ulong gr = wordRow + ulong(b);
        while (cur < numSegs && gr >= segs[cur].rowStart + ulong(segs[cur].rowCount)) ++cur;
        if (cur >= numSegs) break;
        DuckFixedSegGpu cs = segs[cur];
        bool v = true;
        if (cs.validKind == 1u) v = false;
        else if (cs.validKind == 2u) {
            uint lr = uint(gr - cs.rowStart);
            ulong wv = tzdb_u64_le(validSrc + cs.validOff + ulong(lr >> 6) * 8ul);
            v = ((wv >> (lr & 63u)) & 1ul) != 0ul;
        }
        if (v) outW |= (1ul << b);
    }
    dstValid[gid] = outW;
}

// ---------------------------------------------------------------------------
// 4. Compact 32-Row-Aligned FOR+BP Resident Fixed Column Pack / Unpack / MinMax
// ---------------------------------------------------------------------------
struct FixedForBpParams {
    ulong baseVal;
    uint rows;
    uint srcWidth;
    uint dstWidth;
    uint bitWidth;
    uint isSigned;
    uint hasValid;
};

kernel void fixed_comp_minmax_reduce(
    device const uchar *src [[buffer(0)]],
    device const ulong *validBits [[buffer(1)]],
    device ulong *outBounds [[buffer(2)]],
    constant FixedForBpParams &p [[buffer(3)]],
    uint tx [[thread_position_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]],
    uint numGroups [[threadgroups_per_grid]]) {
    const bool sgn = (p.isSigned != 0u);
    ulong loU = sgn ? ulong(LONG_MAX) : ULONG_MAX;
    ulong hiU = sgn ? ulong(LONG_MIN) : 0ul;
    ulong cnt = 0ul;
    ulong stride = ulong(numGroups) * 256ul;
    for (ulong r = ulong(tg) * 256ul + ulong(tx); r < ulong(p.rows); r += stride) {
        if (p.hasValid != 0u && (((validBits[r >> 6] >> (r & 63ul)) & 1ul) == 0ul)) continue;
        ulong raw = tzdb_raw_u(src + r * ulong(p.srcWidth), p.srcWidth);
        ulong ext = tzdb_extend_raw(raw, p.srcWidth, p.isSigned);
        if (cnt == 0ul) {
            loU = ext;
            hiU = ext;
        } else if (sgn) {
            if (long(ext) < long(loU)) loU = ext;
            if (long(ext) > long(hiU)) hiU = ext;
        } else {
            if (ext < loU) loU = ext;
            if (ext > hiU) hiU = ext;
        }
        ++cnt;
    }
    threadgroup ulong s_lo[256];
    threadgroup ulong s_hi[256];
    threadgroup ulong s_cnt[256];
    s_lo[tx] = loU;
    s_hi[tx] = hiU;
    s_cnt[tx] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1) {
        if (tx < off && s_cnt[tx + off] > 0ul) {
            if (s_cnt[tx] == 0ul) {
                s_lo[tx] = s_lo[tx + off];
                s_hi[tx] = s_hi[tx + off];
            } else if (sgn) {
                if (long(s_lo[tx + off]) < long(s_lo[tx])) s_lo[tx] = s_lo[tx + off];
                if (long(s_hi[tx + off]) > long(s_hi[tx])) s_hi[tx] = s_hi[tx + off];
            } else {
                if (s_lo[tx + off] < s_lo[tx]) s_lo[tx] = s_lo[tx + off];
                if (s_hi[tx + off] > s_hi[tx]) s_hi[tx] = s_hi[tx + off];
            }
            s_cnt[tx] += s_cnt[tx + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tx == 0u) {
        outBounds[tg * 3u + 0u] = s_lo[0];
        outBounds[tg * 3u + 1u] = s_hi[0];
        outBounds[tg * 3u + 2u] = s_cnt[0];
    }
}

kernel void fixed_comp_pack_for_bp(
    device const uchar *src [[buffer(0)]],
    device const ulong *validBits [[buffer(1)]],
    device uint *packedOut [[buffer(2)]],
    constant FixedForBpParams &p [[buffer(3)]],
    uint blk [[thread_position_in_grid]]) {
    const uint bw = p.bitWidth;
    if (bw == 0u) return;
    const ulong row0 = ulong(blk) * 32ul;
    if (row0 >= ulong(p.rows)) return;
    device uint *dst = packedOut + ulong(blk) * ulong(bw);
    const ulong mask = (bw == 64u) ? ~0ul : ((1ul << bw) - 1ul);
    uint curWord = 0u;
    uint bitInWord = 0u;
    uint outIdx = 0u;
    for (uint lane = 0u; lane < 32u; ++lane) {
        ulong r = row0 + ulong(lane);
        ulong delta = 0ul;
        if (r < ulong(p.rows)) {
            bool ok = (p.hasValid == 0u) || (((validBits[r >> 6] >> (r & 63ul)) & 1ul) != 0ul);
            if (ok) {
                ulong ext = tzdb_extend_raw(tzdb_raw_u(src + r * ulong(p.srcWidth), p.srcWidth),
                                            p.srcWidth, p.isSigned);
                delta = (ext - p.baseVal) & mask;
            }
        }
        uint rem = bw;
        ulong v = delta;
        while (rem > 0u) {
            uint space = 32u - bitInWord;
            uint take = min(rem, space);
            uint part = uint(v & ((take == 32u) ? 0xFFFFFFFFul : ((1ul << take) - 1ul)));
            curWord |= (part << bitInWord);
            bitInWord += take;
            v >>= take;
            rem -= take;
            if (bitInWord == 32u) {
                dst[outIdx++] = curWord;
                curWord = 0u;
                bitInWord = 0u;
            }
        }
    }
    if (bitInWord > 0u && outIdx < bw) dst[outIdx] = curWord;
}

kernel void fixed_comp_unpack_for_bp(
    device const uint *packedIn [[buffer(0)]],
    device uchar *dstOut [[buffer(1)]],
    constant FixedForBpParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows) return;
    ulong delta = 0ul;
    const uint bw = p.bitWidth;
    if (bw > 0u) {
        uint blk = gid >> 5;
        uint lane = gid & 31u;
        device const uint *w = packedIn + ulong(blk) * ulong(bw);
        uint bitPos = lane * bw;
        uint widx = bitPos >> 5;
        uint sh = bitPos & 31u;
        delta = ulong(w[widx]) >> sh;
        if (sh + bw > 32u) delta |= ulong(w[widx + 1u]) << (32u - sh);
        if (sh + bw > 64u) delta |= ulong(w[widx + 2u]) << (64u - sh);
        if (bw < 64u) delta &= (1ul << bw) - 1ul;
    }
    ulong val = p.baseVal + delta;
    if (p.dstWidth > p.srcWidth) {
        val = tzdb_extend_raw(val, p.srcWidth, p.isSigned);
    }
    if (p.dstWidth == 16u) {
        device uchar *dp = dstOut + ulong(gid) * 16ul;
        *(device ulong *)dp = val;
        ulong hi = (p.isSigned != 0u && (long(val) < 0l)) ? ~0ul : 0ul;
        *(device ulong *)(dp + 8u) = hi;
    } else {
        tzdb_write_elem(dstOut, ulong(gid), p.dstWidth, val);
    }
}

// ---------------------------------------------------------------------------
// 5. Varchar Native Compressed GPU Kernels (BP remap, pack/unpack, FSST, FC-dict, LocalDict weights)
// ---------------------------------------------------------------------------
struct VnSegRemapDesc {
    ulong rowStart;
    ulong packedOff;
    ulong validOff;
    uint rowCount;
    uint bitWidth;
    uint validKind;
    uint mapOff;
    uint numEntries;
};

kernel void vnative_unpack_bp_remap(
    device const VnSegRemapDesc *segs [[buffer(0)]],
    device const TzdbTileDesc *tiles [[buffer(1)]],
    device const uchar *packedBase [[buffer(2)]],
    device const uint *codeMap [[buffer(3)]],
    device const uchar *validBase [[buffer(4)]],
    device uint *outCodes [[buffer(5)]],
    uint tx [[thread_position_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    TzdbTileDesc tile = tiles[tg];
    VnSegRemapDesc seg = segs[tile.jobIdx];
    for (uint i = tx; i < tile.localCount; i += 256u) {
        uint lr = tile.localStart + i;
        ulong gr = seg.rowStart + ulong(lr);
        bool ok = true;
        if (seg.validKind == 1u) ok = false;
        else if (seg.validKind == 2u) {
            ulong wv = tzdb_u64_le(validBase + seg.validOff + ulong(lr >> 6) * 8ul);
            ok = ((wv >> (lr & 63u)) & 1ul) != 0ul;
        }
        uint gc = 0xFFFFFFFFu;
        if (ok) {
            uint lc = tzdb_unpack_u32_le(packedBase + seg.packedOff, lr, seg.bitWidth);
            if (lc > 0u && lc < seg.numEntries) {
                gc = codeMap[seg.mapOff + lc];
            }
        }
        outCodes[gr] = gc;
    }
}

struct VnCodeBpParams {
    uint rows;
    uint bitWidth;
    uint nullCode;
    uint packedNullVal;
};

kernel void vnative_pack_codes_bp(
    device const uint *codesIn [[buffer(0)]],
    device uint *packedOut [[buffer(1)]],
    constant VnCodeBpParams &p [[buffer(2)]],
    uint blk [[thread_position_in_grid]]) {
    const uint bw = p.bitWidth;
    if (bw == 0u) return;
    const ulong row0 = ulong(blk) * 32ul;
    if (row0 >= ulong(p.rows)) return;
    device uint *dst = packedOut + ulong(blk) * ulong(bw);
    const uint mask = (bw == 32u) ? 0xFFFFFFFFu : ((1u << bw) - 1u);
    uint curWord = 0u;
    uint bitInWord = 0u;
    uint outIdx = 0u;
    for (uint lane = 0u; lane < 32u; ++lane) {
        ulong r = row0 + ulong(lane);
        uint c = 0u;
        if (r < ulong(p.rows)) {
            c = codesIn[r];
            if (c == p.nullCode) c = p.packedNullVal;
            c &= mask;
        }
        uint rem = bw;
        while (rem > 0u) {
            uint space = 32u - bitInWord;
            uint take = min(rem, space);
            uint part = c & ((take == 32u) ? 0xFFFFFFFFu : ((1u << take) - 1u));
            curWord |= (part << bitInWord);
            bitInWord += take;
            c >>= take;
            rem -= take;
            if (bitInWord == 32u) {
                dst[outIdx++] = curWord;
                curWord = 0u;
                bitInWord = 0u;
            }
        }
    }
    if (bitInWord > 0u && outIdx < bw) dst[outIdx] = curWord;
}

kernel void vnative_unpack_codes_bp(
    device const uint *packedIn [[buffer(0)]],
    device uint *codesOut [[buffer(1)]],
    constant VnCodeBpParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows) return;
    uint c = 0u;
    const uint bw = p.bitWidth;
    if (bw > 0u) {
        uint blk = gid >> 5;
        uint lane = gid & 31u;
        device const uint *w = packedIn + ulong(blk) * ulong(bw);
        uint bitPos = lane * bw;
        uint widx = bitPos >> 5;
        uint sh = bitPos & 31u;
        c = w[widx] >> sh;
        if (sh + bw > 32u) c |= w[widx + 1u] << (32u - sh);
        if (bw < 32u) c &= (1u << bw) - 1u;
    }
    if (p.packedNullVal != 0xFFFFFFFFu && c == p.packedNullVal) c = p.nullCode;
    codesOut[gid] = c;
}

struct VnFsstSegDesc {
    ulong cbytesOff;
    uint idxOff;
    uint entryStart;
    uint entryCount;
    uint symTableIdx;
    uint isBackwards;
    uint cbytesLen;
};

kernel void vnative_fsst_measure_lens(
    device const VnFsstSegDesc *segs [[buffer(0)]],
    device const uchar *cbytes [[buffer(1)]],
    device const uint *cidx [[buffer(2)]],
    device const uchar *symLens [[buffer(3)]],
    device uint *outLens [[buffer(4)]],
    uint tx [[thread_position_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    VnFsstSegDesc seg = segs[tg];
    threadgroup uchar s_len[256];
    s_len[tx] = symLens[ulong(seg.symTableIdx) * 256ul + ulong(tx)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *cb = cbytes + seg.cbytesOff;
    for (uint e = tx; e < seg.entryCount; e += 256u) {
        uint ge = seg.entryStart + e;
        uint sOff = 0u, clen = 0u;
        if (seg.isBackwards == 0u) {
            uint b0 = cidx[seg.idxOff + e];
            uint b1 = cidx[seg.idxOff + e + 1u];
            sOff = b0;
            clen = (b1 >= b0) ? (b1 - b0) : 0u;
        } else {
            uint endOff = cidx[seg.idxOff + e];
            uint prevOff = (e > 0u) ? cidx[seg.idxOff + e - 1u] : 0u;
            clen = (endOff >= prevOff) ? (endOff - prevOff) : 0u;
            sOff = (endOff <= seg.cbytesLen) ? (seg.cbytesLen - endOff) : 0u;
        }
        uint decLen = 0u;
        for (uint p = 0u; p < clen; ) {
            uchar code = cb[sOff + p++];
            if (code == 255u) {
                if (p < clen) { ++p; ++decLen; }
            } else {
                decLen += uint(s_len[code]);
            }
        }
        outLens[ge] = decLen;
    }
}

kernel void vnative_fsst_decode_bytes(
    device const VnFsstSegDesc *segs [[buffer(0)]],
    device const uchar *cbytes [[buffer(1)]],
    device const uint *cidx [[buffer(2)]],
    device const ulong *symTables [[buffer(3)]],
    device const uchar *symLens [[buffer(4)]],
    device const uint *outOffs [[buffer(5)]],
    device uchar *outBytes [[buffer(6)]],
    uint tx [[thread_position_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    VnFsstSegDesc seg = segs[tg];
    threadgroup ulong s_sym[256];
    threadgroup uchar s_len[256];
    s_sym[tx] = symTables[ulong(seg.symTableIdx) * 256ul + ulong(tx)];
    s_len[tx] = symLens[ulong(seg.symTableIdx) * 256ul + ulong(tx)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *cb = cbytes + seg.cbytesOff;
    for (uint e = tx; e < seg.entryCount; e += 256u) {
        uint ge = seg.entryStart + e;
        uint sOff = 0u, clen = 0u;
        if (seg.isBackwards == 0u) {
            uint b0 = cidx[seg.idxOff + e];
            uint b1 = cidx[seg.idxOff + e + 1u];
            sOff = b0;
            clen = (b1 >= b0) ? (b1 - b0) : 0u;
        } else {
            uint endOff = cidx[seg.idxOff + e];
            uint prevOff = (e > 0u) ? cidx[seg.idxOff + e - 1u] : 0u;
            clen = (endOff >= prevOff) ? (endOff - prevOff) : 0u;
            sOff = (endOff <= seg.cbytesLen) ? (seg.cbytesLen - endOff) : 0u;
        }
        uint dstPos = outOffs[ge];
        for (uint p = 0u; p < clen; ) {
            uchar code = cb[sOff + p++];
            if (code == 255u) {
                if (p < clen) outBytes[dstPos++] = cb[sOff + p++];
            } else {
                uchar L = s_len[code];
                ulong w = s_sym[code];
                for (uchar k = 0u; k < L; ++k) {
                    outBytes[dstPos++] = uchar(w & 0xFFul);
                    w >>= 8;
                }
            }
        }
    }
}

struct VnFcGroupJob {
    ulong fcStreamOff;
    ulong restartOffsOff;
    ulong restartOutOffsOff;
    ulong dstBytesOff;
    ulong dstEndsOff;
    uint dictEntries;
    uint totalDictBytes;
    uint fcStreamBytes;
    uint groupIdx;
    uint backwardsOut;
};

kernel void vnative_fc_dict_decode(
    device const VnFcGroupJob *jobs [[buffer(0)]],
    device const uchar *innerBuf [[buffer(1)]],
    device uchar *dstBytes [[buffer(2)]],
    device uint *dstEnds [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    VnFcGroupJob j = jobs[gid];
    uint eBegin = j.groupIdx * 16u;
    if (eBegin >= j.dictEntries) return;
    uint eEnd = min(eBegin + 16u, j.dictEntries);
    uint fpos = tzdb_u32_le(innerBuf + j.restartOffsOff + ulong(j.groupIdx) * 4ul);
    uint opos = tzdb_u32_le(innerBuf + j.restartOutOffsOff + ulong(j.groupIdx) * 4ul);
    device const uchar *fc = innerBuf + j.fcStreamOff;
    device uchar *outB = dstBytes + j.dstBytesOff;
    device uint *outE = dstEnds + j.dstEndsOff;

    uint prevOff = 0u;
    for (uint e = eBegin; e < eEnd; ++e) {
        if (fpos + 2u > j.fcStreamBytes) return;
        uint lcp = uint(fc[fpos++]);
        uint slen = uint(fc[fpos++]);
        if (slen == 255u) {
            if (fpos + 4u > j.fcStreamBytes) return;
            slen = tzdb_u32_le(fc + fpos);
            fpos += 4u;
        }
        if (fpos + slen > j.fcStreamBytes) return;
        uint flen = lcp + slen;
        if (opos + flen > j.totalDictBytes) return;
        if (j.backwardsOut != 0u) {
            uint newEnd = opos + flen;
            uint dstStart = j.totalDictBytes - newEnd;
            uint prevStart = j.totalDictBytes - opos;
            for (uint k = 0u; k < lcp; ++k) outB[dstStart + k] = outB[prevStart + k];
            for (uint k = 0u; k < slen; ++k) outB[dstStart + lcp + k] = fc[fpos + k];
            outE[e] = newEnd;
            fpos += slen;
            opos = newEnd;
        } else {
            for (uint k = 0u; k < lcp; ++k) outB[opos + k] = outB[prevOff + k];
            for (uint k = 0u; k < slen; ++k) outB[opos + lcp + k] = fc[fpos + k];
            outE[e] = opos;
            prevOff = opos;
            fpos += slen;
            opos += flen;
            if (e + 1u == j.dictEntries) outE[e + 1u] = opos;
        }
    }
}

struct VnWeightsSegDesc {
    ulong rowStart;
    ulong packedOff;
    uint rowCount;
    uint bitWidth;
    uint dictWeightsOff;
    uint numEntries;
    uint validKind;
    uint pad;
};

kernel void vnative_local_dict_count_weights(
    device const VnWeightsSegDesc *segs [[buffer(0)]],
    device const TzdbTileDesc *tiles [[buffer(1)]],
    device const uchar *packedBase [[buffer(2)]],
    device const ulong *filterMask [[buffer(3)]],
    device atomic_uint *weightsOut [[buffer(4)]],
    device atomic_uint *nullCountOut [[buffer(5)]],
    constant uint &hasFilter [[buffer(6)]],
    uint tx [[thread_position_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    TzdbTileDesc tile = tiles[tg];
    VnWeightsSegDesc seg = segs[tile.jobIdx];
    for (uint i = tx; i < tile.localCount; i += 256u) {
        uint lr = tile.localStart + i;
        ulong gr = seg.rowStart + ulong(lr);
        if (hasFilter != 0u && (((filterMask[gr >> 6] >> (gr & 63ul)) & 1ul) == 0ul)) continue;
        if (seg.validKind == 1u) {
            atomic_fetch_add_explicit(nullCountOut, 1u, memory_order_relaxed);
            continue;
        }
        uint lc = tzdb_unpack_u32_le(packedBase + seg.packedOff, lr, seg.bitWidth);
        if (lc == 0u || lc >= seg.numEntries) {
            atomic_fetch_add_explicit(nullCountOut, 1u, memory_order_relaxed);
        } else {
            atomic_fetch_add_explicit(weightsOut + seg.dictWeightsOff + lc, 1u, memory_order_relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. GPU-Based Scheduler Async Wave Kernels (Predicates, SIP Probe, Agg, Radix)
// ---------------------------------------------------------------------------
struct MetalSchedColGpu {
    ulong vals_gpu_addr;
    ulong pfx8_gpu_addr;
    ulong valid_gpu_addr;
};
struct MetalSchedPredGpu {
    uint col_slot;
    uint op;
    uint flags;
    uint in_set_off;
    uint in_set_cnt;
    uint _pad0;
    long lo_i64;
    long hi_i64;
    ulong lo_f64_bits;
    ulong hi_f64_bits;
};
struct MetalSchedPredCfg {
    uint num_rows;
    uint num_preds;
    uint rows_per_sp;
    uint num_sps;
    uint keep_existing_mask;
    uint _pad0;
};
struct MetalSchedSipCfg {
    ulong bloom_mask;
    ulong bloom_seed;
    ulong ht_slot_count;
    ulong row_start;
    uint num_rows;
    uint rows_per_sp;
    uint num_sps;
    uint join_kind;
    uint bloom_enabled;
    uint has_ht_payloads;
    uint pair_mode;
    uint max_pairs;
};
struct MetalSchedAggSpecGpu {
    uint agg_op;
    uint col_slot;
    uint is_signed;
    uint is_u64;
};
struct MetalSchedAggCfg {
    uint num_rows;
    uint num_group_keys;
    uint num_aggs;
    uint ht_cap;
    uint max_groups;
    uint use_row_pairs;
    uint key_slots[4];
    uint fd_strip_mask;
    uint _pad0;
};
struct MetalSchedRadixCfg {
    uint num_rows;
    uint num_group_keys;
    uint num_val_cols;
    uint num_parts;
    uint rec_stride_u64;
    uint phase;
    uint _pad0;
    uint _pad1;
};

inline ulong ms_mix64(ulong x) {
    x += 0x9E3779B97F4A7C15ul;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ul;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBul;
    return x ^ (x >> 31u);
}

inline bool ms_valid_bit(ulong addr, uint row) {
    if (addr == 0ul) return true;
    device const ulong *bits = reinterpret_cast<device const ulong *>(addr);
    return ((bits[row >> 6u] >> (row & 63u)) & 1ul) != 0ul;
}

inline ulong ms_load_u64(ulong addr, uint row) {
    if (addr == 0ul) return 0ul;
    return reinterpret_cast<device const ulong *>(addr)[row];
}

inline ulong ms_f64_total_key(ulong bits, bool preserveNegZero) {
    ulong mag = bits & 0x7FFFFFFFFFFFFFFFul;
    if (mag > 0x7FF0000000000000ul) bits = 0x7FF8000000000000ul;
    else if (!preserveNegZero && mag == 0ul) bits = 0ul;
    return (bits & 0x8000000000000000ul) ? (~bits) : (bits ^ 0x8000000000000000ul);
}

inline ulong ms_i64_order_key(ulong raw, uint isU64) {
    return (isU64 != 0u) ? raw : (raw ^ 0x8000000000000000ul);
}

inline void ms_atomic_add_u64(device atomic_uint *dst, ulong v) {
    uint lo = uint(v);
    uint hi = uint(v >> 32u);
    uint oldLo = atomic_fetch_add_explicit(dst, lo, memory_order_relaxed);
    uint carry = (oldLo + lo < oldLo) ? 1u : 0u;
    if (hi + carry != 0u) atomic_fetch_add_explicit(dst + 1u, hi + carry, memory_order_relaxed);
}

inline void ms_atomic_add_i128(device atomic_uint *dst, ulong raw, uint isSigned) {
    ulong hiFill = (isSigned != 0u && long(raw) < 0l) ? 0xFFFFFFFFFFFFFFFFul : 0ul;
    uint w[4] = {uint(raw), uint(raw >> 32u), uint(hiFill), uint(hiFill >> 32u)};
    uint c = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        uint add = w[i] + c;
        uint c1 = (add < w[i]) ? 1u : 0u;
        uint c2 = 0u;
        if (add != 0u) {
            uint old = atomic_fetch_add_explicit(dst + i, add, memory_order_relaxed);
            c2 = (old + add < old) ? 1u : 0u;
        }
        c = c1 + c2;
    }
}

inline void ms_atomic_add_f64_locked(device atomic_uint *dst, ulong f64Bits) {
    ulong mag = f64Bits & 0x7FFFFFFFFFFFFFFFul;
    if (mag > 0x7FF0000000000000ul) f64Bits = 0x7FF8000000000000ul;
    bool done = false;
    while (!done) {
        if (atomic_exchange_explicit(dst + 3u, 1u, memory_order_relaxed) == 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed, thread_scope_device);
            ulong cur = ulong(atomic_load_explicit(dst + 0u, memory_order_relaxed)) |
                        (ulong(atomic_load_explicit(dst + 1u, memory_order_relaxed)) << 32u);
            ulong next = f64_add(SoftF64{cur}, SoftF64{f64Bits}).bits;
            ulong nmag = next & 0x7FFFFFFFFFFFFFFFul;
            if (nmag > 0x7FF0000000000000ul) next = 0x7FF8000000000000ul;
            atomic_store_explicit(dst + 0u, uint(next), memory_order_relaxed);
            atomic_store_explicit(dst + 1u, uint(next >> 32u), memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed, thread_scope_device);
            atomic_exchange_explicit(dst + 3u, 0u, memory_order_relaxed);
            done = true;
        }
    }
}

inline void ms_update_agg_slot(device atomic_uint *accW, device atomic_uint *accCnt,
                               MetalSchedAggSpecGpu sp, bool valid, ulong raw) {
    if (sp.agg_op == 0u) {
        ms_atomic_add_u64(accW, 1ul);
        atomic_fetch_add_explicit(accCnt, 1u, memory_order_relaxed);
        return;
    }
    if (!valid) return;
    atomic_fetch_add_explicit(accCnt, 1u, memory_order_relaxed);
    if (sp.agg_op == 1u) ms_atomic_add_u64(accW, 1ul);
    else if (sp.agg_op == 2u) ms_atomic_add_i128(accW, raw, sp.is_signed);
    else if (sp.agg_op == 3u) ms_atomic_add_f64_locked(accW, raw);
    else if (sp.agg_op == 4u)
        atomic_min_explicit(reinterpret_cast<device atomic_ulong *>(accW),
                            ms_i64_order_key(raw, sp.is_u64), memory_order_relaxed);
    else if (sp.agg_op == 5u)
        atomic_max_explicit(reinterpret_cast<device atomic_ulong *>(accW),
                            ms_i64_order_key(raw, sp.is_u64), memory_order_relaxed);
    else if (sp.agg_op == 6u)
        atomic_min_explicit(reinterpret_cast<device atomic_ulong *>(accW),
                            ms_f64_total_key(raw, true), memory_order_relaxed);
    else if (sp.agg_op == 7u)
        atomic_max_explicit(reinterpret_cast<device atomic_ulong *>(accW),
                            ms_f64_total_key(raw, true), memory_order_relaxed);
}

kernel void metal_sched_eval_preds(
    device const MetalSchedColGpu *cols [[buffer(0)]],
    device const MetalSchedPredGpu *preds [[buffer(1)]],
    device const long *inSetVals [[buffer(2)]],
    device uchar *rowMask [[buffer(3)]],
    device atomic_uint *spHits [[buffer(4)]],
    constant MetalSchedPredCfg &cfg [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= cfg.num_rows) return;
    bool keep = (cfg.keep_existing_mask != 0u) ? (rowMask[gid] != 0u) : true;
    for (uint p = 0u; p < cfg.num_preds && keep; ++p) {
        MetalSchedPredGpu pr = preds[p];
        MetalSchedColGpu col = cols[pr.col_slot];
        bool valid = ms_valid_bit(col.valid_gpu_addr, gid);
        if (pr.op == 7u) { keep = !valid; continue; }
        if (pr.op == 8u) { keep = valid; continue; }
        if (!valid) { keep = false; break; }
        bool isFloat = (pr.flags & 1u) != 0u;
        bool isUns = (pr.flags & 2u) != 0u;
        bool usePfx8 = (pr.flags & 4u) != 0u;
        ulong raw = (usePfx8 && col.pfx8_gpu_addr != 0ul)
                        ? ms_load_u64(col.pfx8_gpu_addr, gid)
                        : ms_load_u64(col.vals_gpu_addr, gid);
        if (isFloat && !usePfx8) {
            ulong vk = ms_f64_total_key(raw, false);
            ulong lk = ms_f64_total_key(pr.lo_f64_bits, false);
            ulong hk = ms_f64_total_key(pr.hi_f64_bits, false);
            if (pr.op == 0u) keep = (vk == lk);
            else if (pr.op == 1u) keep = (vk != lk);
            else if (pr.op == 2u) keep = (vk < lk);
            else if (pr.op == 3u) keep = (vk <= lk);
            else if (pr.op == 4u) keep = (vk > lk);
            else if (pr.op == 5u) keep = (vk >= lk);
            else if (pr.op == 6u) keep = (vk >= lk && vk <= hk);
            else keep = false;
        } else if (isUns || usePfx8) {
            ulong ulo = ulong(pr.lo_i64), uhi = ulong(pr.hi_i64);
            if (pr.op == 0u) keep = (raw == ulo);
            else if (pr.op == 1u) keep = (raw != ulo);
            else if (pr.op == 2u) keep = (raw < ulo);
            else if (pr.op == 3u) keep = (raw <= ulo);
            else if (pr.op == 4u) keep = (raw > ulo);
            else if (pr.op == 5u) keep = (raw >= ulo);
            else if (pr.op == 6u) keep = (raw >= ulo && raw <= uhi);
            else if (pr.op == 9u) {
                bool found = false;
                for (uint i = 0u; i < pr.in_set_cnt; ++i)
                    if (raw == ulong(inSetVals[pr.in_set_off + i])) { found = true; break; }
                keep = found;
            } else keep = false;
        } else {
            long iv = long(raw);
            if (pr.op == 0u) keep = (iv == pr.lo_i64);
            else if (pr.op == 1u) keep = (iv != pr.lo_i64);
            else if (pr.op == 2u) keep = (iv < pr.lo_i64);
            else if (pr.op == 3u) keep = (iv <= pr.lo_i64);
            else if (pr.op == 4u) keep = (iv > pr.lo_i64);
            else if (pr.op == 5u) keep = (iv >= pr.lo_i64);
            else if (pr.op == 6u) keep = (iv >= pr.lo_i64 && iv <= pr.hi_i64);
            else if (pr.op == 9u) {
                bool found = false;
                for (uint i = 0u; i < pr.in_set_cnt; ++i)
                    if (iv == inSetVals[pr.in_set_off + i]) { found = true; break; }
                keep = found;
            } else keep = false;
        }
    }
    rowMask[gid] = keep ? 1u : 0u;
    if (keep && cfg.rows_per_sp > 0u && cfg.num_sps > 0u) {
        uint sp = gid / cfg.rows_per_sp;
        if (sp >= cfg.num_sps) sp = cfg.num_sps - 1u;
        atomic_fetch_add_explicit(&spHits[sp], 1u, memory_order_relaxed);
    }
}

inline bool ms_sip_bloom_test(device const ulong *bloomBits, ulong mask, ulong seed, long key) {
    ulong h1 = ms_mix64(ulong(key) ^ seed);
    ulong h2 = ms_mix64(h1 ^ 0x9E3779B97F4A7C15ul);
    ulong b0 = h1 & mask, b1 = h2 & mask, b2 = (h1 + h2) & mask;
    return (((bloomBits[b0 >> 6u] >> (b0 & 63u)) & 1ul) != 0ul) &&
           (((bloomBits[b1 >> 6u] >> (b1 & 63u)) & 1ul) != 0ul) &&
           (((bloomBits[b2 >> 6u] >> (b2 & 63u)) & 1ul) != 0ul);
}

inline void ms_emit_sip_pair(device uint *pairRowIdx, device ulong *pairBuildPay,
                             device uchar *pairBuildValid, device atomic_uint *pairMeta,
                             uint maxPairs, uint gid, bool bv, ulong bp) {
    uint pos = atomic_fetch_add_explicit(&pairMeta[0], 1u, memory_order_relaxed);
    if (pos < maxPairs) {
        pairRowIdx[pos] = gid;
        pairBuildPay[pos] = bv ? bp : 0ul;
        pairBuildValid[pos] = bv ? 1u : 0u;
    } else {
        atomic_store_explicit(&pairMeta[1], 1u, memory_order_relaxed);
    }
}

kernel void metal_sched_sip_probe(
    device const MetalSchedColGpu *keyCols [[buffer(0)]],
    device const ulong *bloomBits [[buffer(1)]],
    device const long *htKeys [[buffer(2)]],
    device const uchar *htOcc [[buffer(3)]],
    device const long *htPayloads [[buffer(4)]],
    device uchar *rowMask [[buffer(5)]],
    device atomic_uint *spStats [[buffer(6)]],
    device uint *pairRowIdx [[buffer(7)]],
    device ulong *pairBuildPay [[buffer(8)]],
    device uchar *pairBuildValid [[buffer(9)]],
    device atomic_uint *pairMeta [[buffer(10)]],
    constant MetalSchedSipCfg &cfg [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= cfg.num_rows || rowMask[gid] == 0u) return;
    bool trackSp = (cfg.num_sps > 0u);
    uint sp = (trackSp && cfg.rows_per_sp > 0u) ? (gid / cfg.rows_per_sp) : 0u;
    if (trackSp && sp >= cfg.num_sps) sp = cfg.num_sps - 1u;
    if (trackSp) atomic_fetch_add_explicit(&spStats[sp * 3u + 0u], 1u, memory_order_relaxed);
    MetalSchedColGpu k0 = keyCols[0];
    bool kv = ms_valid_bit(k0.valid_gpu_addr, gid);
    long jk = long(ms_load_u64(k0.vals_gpu_addr, gid));
    bool bloomHit = false;
    if (kv) {
        bloomHit = (cfg.bloom_enabled == 0u) ||
                   ms_sip_bloom_test(bloomBits, cfg.bloom_mask, cfg.bloom_seed, jk);
        if (bloomHit && trackSp) atomic_fetch_add_explicit(&spStats[sp * 3u + 1u], 1u, memory_order_relaxed);
    }
    uint emitted = 0u;
    if (cfg.join_kind == 2u) {
        bool matched = false;
        if (kv && cfg.ht_slot_count > 0ul && bloomHit) {
            ulong hmask = cfg.ht_slot_count - 1ul;
            ulong start = ms_mix64(ulong(jk) ^ cfg.bloom_seed) & hmask;
            for (ulong p = 0ul; p < cfg.ht_slot_count; ++p) {
                ulong sl = (start + p) & hmask;
                if (htOcc[sl] == 0u) break;
                if (htKeys[sl] == jk) { matched = true; break; }
            }
        }
        if (!matched) {
            emitted = 1u;
            ms_emit_sip_pair(pairRowIdx, pairBuildPay, pairBuildValid, pairMeta,
                             cfg.max_pairs, gid, false, 0ul);
        }
    } else {
        if (kv && cfg.ht_slot_count > 0ul && bloomHit) {
            ulong hmask = cfg.ht_slot_count - 1ul;
            ulong start = ms_mix64(ulong(jk) ^ cfg.bloom_seed) & hmask;
            for (ulong p = 0ul; p < cfg.ht_slot_count; ++p) {
                ulong sl = (start + p) & hmask;
                if (htOcc[sl] == 0u) break;
                if (htKeys[sl] == jk) {
                    ulong bp = (cfg.has_ht_payloads != 0u) ? ulong(htPayloads[sl]) : 0ul;
                    ms_emit_sip_pair(pairRowIdx, pairBuildPay, pairBuildValid, pairMeta,
                                     cfg.max_pairs, gid, true, bp);
                    ++emitted;
                    if (cfg.join_kind == 1u) break;
                }
            }
        }
        if (emitted == 0u && cfg.join_kind == 3u) {
            emitted = 1u;
            ms_emit_sip_pair(pairRowIdx, pairBuildPay, pairBuildValid, pairMeta,
                             cfg.max_pairs, gid, false, 0ul);
        }
    }
    if (emitted > 0u) {
        if (trackSp) atomic_fetch_add_explicit(&spStats[sp * 3u + 2u], emitted, memory_order_relaxed);
    } else rowMask[gid] = 0u;
}

kernel void metal_sched_wave_agg_grouped(
    device const MetalSchedColGpu *cols [[buffer(0)]],
    device const MetalSchedAggSpecGpu *aggSpecs [[buffer(1)]],
    device const uchar *rowMask [[buffer(2)]],
    device const uint *pairRowIdx [[buffer(3)]],
    device const ulong *pairBuildPay [[buffer(4)]],
    device const uchar *pairBuildValid [[buffer(5)]],
    device atomic_uint *htState [[buffer(6)]],
    device ulong *htKeys [[buffer(7)]],
    device atomic_uint *htAggWords [[buffer(8)]],
    device atomic_uint *htAggCnt [[buffer(9)]],
    device atomic_uint *htMeta [[buffer(10)]],
    constant MetalSchedAggCfg &cfg [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= cfg.num_rows) return;
    uint srcRow = gid;
    bool buildValid = false;
    ulong buildPay = 0ul;
    if (cfg.use_row_pairs != 0u) {
        srcRow = pairRowIdx[gid];
        buildPay = pairBuildPay[gid];
        buildValid = (pairBuildValid[gid] != 0u);
    } else if (rowMask[gid] == 0u) {
        return;
    }
    uint slot = 0u;
    if (cfg.num_group_keys > 0u) {
        uint gvalid = 0u;
        ulong gkeys[4] = {0ul, 0ul, 0ul, 0ul};
        for (uint k = 0u; k < cfg.num_group_keys; ++k) {
            uint cs = cfg.key_slots[k];
            if (cs == 0xFFFFFFFFu) {
                if (buildValid) { gkeys[k] = buildPay; gvalid |= (1u << k); }
            } else {
                MetalSchedColGpu kc = cols[cs];
                if (ms_valid_bit(kc.valid_gpu_addr, srcRow)) {
                    gkeys[k] = (kc.pfx8_gpu_addr != 0ul)
                                   ? ms_load_u64(kc.pfx8_gpu_addr, srcRow)
                                   : ms_load_u64(kc.vals_gpu_addr, srcRow);
                    gvalid |= (1u << k);
                }
            }
        }
        uint activeMask = ((1u << cfg.num_group_keys) - 1u) & (~cfg.fd_strip_mask);
        ulong h = ms_mix64(ulong(gvalid & activeMask) ^ 0x9E3779B97F4A7C15ul);
        for (uint k = 0u; k < cfg.num_group_keys; ++k) {
            if (((cfg.fd_strip_mask >> k) & 1u) != 0u) continue;
            ulong kv = ((gvalid >> k) & 1u) != 0u ? gkeys[k] : 0ul;
            h = ms_mix64(h ^ (kv + ulong(k + 1u) * 0xBF58476D1CE4E5B9ul));
        }
        uint cap = cfg.ht_cap, mask = cap - 1u, start = uint(h) & mask, chosen = 0xFFFFFFFFu;
        for (uint probe = 0u; probe < cap && chosen == 0xFFFFFFFFu; ) {
            uint sl = (start + probe) & mask;
            uint st = atomic_load_explicit(&htState[sl], memory_order_relaxed);
            if (st == 0u) {
                uint exp = 0u;
                if (atomic_compare_exchange_weak_explicit(&htState[sl], &exp, 1u,
                                                          memory_order_relaxed, memory_order_relaxed)) {
                    htKeys[sl * 5u + 0u] = ulong(gvalid);
                    for (uint k = 0u; k < 4u; ++k) htKeys[sl * 5u + 1u + k] = gkeys[k];
                    atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed, thread_scope_device);
                    atomic_store_explicit(&htState[sl], 2u, memory_order_relaxed);
                    if (atomic_fetch_add_explicit(&htMeta[0], 1u, memory_order_relaxed) >= cfg.max_groups)
                        atomic_store_explicit(&htMeta[1], 1u, memory_order_relaxed);
                    chosen = sl;
                }
            } else if (st == 2u) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed, thread_scope_device);
                bool eq = (uint(htKeys[sl * 5u + 0u]) & activeMask) == (gvalid & activeMask);
                for (uint k = 0u; k < cfg.num_group_keys && eq; ++k) {
                    if (((cfg.fd_strip_mask >> k) & 1u) != 0u) continue;
                    if (((gvalid >> k) & 1u) != 0u && htKeys[sl * 5u + 1u + k] != gkeys[k]) eq = false;
                }
                if (eq) chosen = sl;
                else ++probe;
            }
        }
        if (chosen == 0xFFFFFFFFu) {
            atomic_store_explicit(&htMeta[1], 1u, memory_order_relaxed);
            return;
        }
        slot = chosen;
    }
    for (uint a = 0u; a < cfg.num_aggs; ++a) {
        MetalSchedAggSpecGpu sp = aggSpecs[a];
        bool v = false;
        ulong raw = 0ul;
        if (sp.agg_op != 0u) {
            if (sp.col_slot == 0xFFFFFFFFu) { v = buildValid; raw = buildPay; }
            else {
                MetalSchedColGpu vc = cols[sp.col_slot];
                v = ms_valid_bit(vc.valid_gpu_addr, srcRow);
                if (v) raw = ms_load_u64(vc.vals_gpu_addr, srcRow);
            }
        }
        ulong idx = ulong(slot) * ulong(cfg.num_aggs) + ulong(a);
        ms_update_agg_slot(&htAggWords[idx * 4ul], &htAggCnt[idx], sp, v, raw);
    }
}

kernel void metal_sched_radix_partition(
    device const MetalSchedColGpu *keyCols [[buffer(0)]],
    device const MetalSchedColGpu *valCols [[buffer(1)]],
    device uint *rowPart [[buffer(2)]],
    device uint *rowPartSlot [[buffer(3)]],
    device atomic_uint *partCounts [[buffer(4)]],
    device const uint *partOffsets [[buffer(5)]],
    device ulong *outRecords [[buffer(6)]],
    constant MetalSchedRadixCfg &cfg [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= cfg.num_rows) return;
    uint gvalid = 0u;
    ulong gkeys[4] = {0ul, 0ul, 0ul, 0ul};
    for (uint k = 0u; k < cfg.num_group_keys; ++k) {
        if (ms_valid_bit(keyCols[k].valid_gpu_addr, gid)) {
            gkeys[k] = ms_load_u64(keyCols[k].vals_gpu_addr, gid);
            gvalid |= (1u << k);
        }
    }
    if (cfg.phase == 0u) {
        uint part = 0u;
        if (cfg.num_group_keys > 0u) {
            ulong h = ms_mix64(ulong(gvalid) ^ 0x9E3779B97F4A7C15ul);
            for (uint k = 0u; k < cfg.num_group_keys; ++k)
                h = ms_mix64(h ^ ms_mix64(gkeys[k] + ulong(k + 1u) * 0xBF58476D1CE4E5B9ul));
            part = uint(h >> 32u) & (cfg.num_parts - 1u);
        }
        rowPart[gid] = part;
        rowPartSlot[gid] = atomic_fetch_add_explicit(&partCounts[part], 1u, memory_order_relaxed);
    } else {
        uint part = rowPart[gid];
        uint dstIdx = partOffsets[part] + rowPartSlot[gid];
        uint vvalid = 0u;
        device ulong *rec = outRecords + ulong(dstIdx) * ulong(cfg.rec_stride_u64);
        for (uint k = 0u; k < cfg.num_group_keys; ++k) rec[1u + k] = gkeys[k];
        for (uint u = 0u; u < cfg.num_val_cols; ++u) {
            ulong vv = 0ul;
            if (ms_valid_bit(valCols[u].valid_gpu_addr, gid)) {
                vv = ms_load_u64(valCols[u].vals_gpu_addr, gid);
                vvalid |= (1u << u);
            }
            rec[1u + cfg.num_group_keys + u] = vv;
        }
        rec[0] = ulong(gvalid) | (ulong(vvalid) << 32u);
    }
}

kernel void metal_sched_radix_prefix(
    device const uint *partCounts [[buffer(0)]],
    device uint *partOffsets [[buffer(1)]],
    constant uint &numParts [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]]) {
    if (tid != 0u) return;
    uint acc = 0u;
    for (uint p = 0u; p < numParts; ++p) {
        partOffsets[p] = acc;
        acc += partCounts[p];
    }
    partOffsets[numParts] = acc;
}
