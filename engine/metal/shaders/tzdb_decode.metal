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
