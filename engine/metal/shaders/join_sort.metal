struct JsKey { ulong low, high; uint valid, text; };
struct JsPack { ulong base; uint stride, slot, type, lengths, offset, dict; };
struct JsOrder { uint count, stride, slot, flags, width, part; };
struct JsPlan { uint builds, probes, stride, kind, variant, equal, emit, nullSafe, op[16], radixBits, bucketMask; };

inline bool js_valid(device const ulong *bits, uint row) {
    return !bits || ((bits[row >> 6] >> (row & 63)) & 1ul) != 0;
}

kernel void js_pack(device const uchar *data [[buffer(0)]], device const uint *offs [[buffer(1)]],
                    device const uint *lens [[buffer(2)]], device const ulong *bits [[buffer(3)]],
                    device const uint *codes [[buffer(4)]], device const ulong *dictBits [[buffer(5)]],
                    device JsKey *keys [[buffer(6)]], constant JsPack &cfg [[buffer(7)]],
                    uint row [[thread_position_in_grid]]) {
    JsKey key = {0, 0, uint(js_valid(bits, row)), uint(cfg.type == 11)};
    uint idx = row;
    if (key.valid && cfg.dict) {
        idx = codes[row];
        if (idx == 0xffffffffu) key.valid = 0u;
        else key.valid = uint(js_valid(dictBits, idx));
    }
    if (key.valid && key.text) {
        key.low = cfg.base + offs[idx];
        key.high = cfg.lengths ? lens[idx] : offs[idx + 1] - offs[idx];
    } else if (key.valid) {
        uint size = cfg.type < 8 ? 1u << (cfg.type & 3) :
                    cfg.type == 8 ? 4 : cfg.type == 9 ? 8 : cfg.type == 12 ? 16 : 1;
        device const uchar *src = data + ulong(idx) * size;
        for (uint pos = 0; pos < min(size, 8u); ++pos) key.low |= ulong(src[pos]) << (8 * pos);
        if (size == 16) {
            for (uint pos = 0; pos < 8; ++pos) key.high |= ulong(src[pos + 8]) << (8 * pos);
            key.high ^= 1ul << 63;
        } else if (cfg.type < 4) key.low ^= 1ul << (size * 8 - 1);
        else if (cfg.type == 8 || cfg.type == 9) {
            ulong sign = 1ul << (size * 8 - 1);
            ulong mag = key.low & (sign - 1);
            if (!mag) key.low = 0;
            ulong inf = size == 8 ? 0x7ff0000000000000ul : 0x7f800000ul;
            key.low = mag > inf ? ~0ul : (key.low & sign) ? (sign - 1 - mag) : sign + mag;
        }
    }
    keys[ulong(cfg.offset + row) * cfg.stride + cfg.slot] = key;
}

inline int js_cmp(JsKey lhs, JsKey rhs, device const uchar *chars) {
    if (!lhs.valid || !rhs.valid) return int(lhs.valid) - int(rhs.valid);
    if (lhs.text) {
        for (ulong pos = 0; pos < min(lhs.high, rhs.high); ++pos) {
            int diff = int(chars[lhs.low + pos]) - int(chars[rhs.low + pos]);
            if (diff) return diff;
        }
        return int(lhs.high > rhs.high) - int(lhs.high < rhs.high);
    }
    if (lhs.high != rhs.high) return lhs.high < rhs.high ? -1 : 1;
    return int(lhs.low > rhs.low) - int(lhs.low < rhs.low);
}

kernel void js_sequence(device uint *ids [[buffer(0)]], uint row [[thread_position_in_grid]]) { ids[row] = row; }

kernel void js_digit(device const JsKey *keys [[buffer(0)]], device const uint *ids [[buffer(1)]],
                     device ulong *digits [[buffer(2)]], constant JsOrder &cfg [[buffer(3)]],
                     uint row [[thread_position_in_grid]]) {
    JsKey key = keys[ulong(ids[row]) * cfg.stride + cfg.slot];
    digits[row] = cfg.part == 2 ? ulong(key.valid ^ (cfg.flags >> 1)) : cfg.part ? key.high : key.low;
}

kernel void js_merge(device const JsKey *keys [[buffer(0)]], device const uchar *chars [[buffer(1)]],
                     device const uint *ids [[buffer(2)]], device uint *out [[buffer(3)]],
                     constant JsOrder &cfg [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    uint start = row / cfg.width * cfg.width;
    bool right = (start & cfg.width) != 0;
    uint other = start ^ cfg.width;
    uint lower = other, upper = min(cfg.count, other + cfg.width);
    JsKey key = keys[ulong(ids[row]) * cfg.stride + cfg.slot];
    while (lower < upper) {
        uint mid = lower + (upper - lower) / 2;
        JsKey peer = keys[ulong(ids[mid]) * cfg.stride + cfg.slot];
        int diff = js_cmp(peer, key, chars);
        if (cfg.flags & ((!peer.valid || !key.valid) ? 2u : 1u)) diff = -diff;
        if (diff < 0 || (!diff && right)) lower = mid + 1;
        else upper = mid;
    }
    out[min(start, other) + (row - start) + (lower - other)] = ids[row];
}

inline uint js_hash(device const JsKey *keys, device const uchar *chars, uint count) {
    uint hash = 2166136261u;
    for (uint slot = 0; slot < count; ++slot) {
        JsKey key = keys[slot];
        if (key.text) {
            for (ulong pos = 0; pos < key.high; ++pos) hash = (hash ^ chars[key.low + pos]) * 16777619u;
        } else {
            hash = (hash ^ uint(key.low) ^ uint(key.high >> 32)) * 16777619u;
            hash = (hash ^ uint(key.low >> 32) ^ uint(key.high)) * 16777619u;
        }
    }
    return hash ^ (hash >> 16);
}

inline uint js_radix_key(uint hash, uint bits) {
    return (hash << ((32u - bits) & 31u)) | (hash >> (bits & 31u));
}

kernel void js_partition(device const JsKey *keys [[buffer(0)]], device const uchar *chars [[buffer(1)]],
                         device uint *digits [[buffer(2)]], device uint *sequence [[buffer(3)]],
                         constant uint *args [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    uint hash = js_hash(keys + ulong(args[0] + row) * args[1], chars, args[1]);
    digits[row] = js_radix_key(hash, args[2]);
    sequence[row] = row;
}

inline uint js_hash_bound(device const uint *digits, uint count, uint target, bool after) {
    uint start = 0;
    while (start < count) {
        uint mid = start + (count - start) / 2;
        uint value = digits[mid];
        if (value < target || (after && value == target)) start = mid + 1;
        else count = mid;
    }
    return start;
}

inline bool js_unknown_key(device const JsKey *tuple, constant JsPlan &cfg) {
    for (uint slot = 0; slot < cfg.equal; ++slot)
        if (!tuple[slot].valid && !(cfg.nullSafe & (1u << slot))) return true;
    return false;
}

inline uint js_bloom_index(uint block, uint hash) {
    return block * 16u + ((hash >> 23) & 15u);
}

kernel void js_build(device const JsKey *keys [[buffer(0)]], device const uchar *chars [[buffer(1)]],
                     device atomic_uint *heads [[buffer(2)]], device uint *links [[buffer(3)]],
                     device atomic_uint *bloom [[buffer(4)]], device atomic_uint *status [[buffer(5)]],
                     constant JsPlan &cfg [[buffer(6)]], uint row [[thread_position_in_grid]]) {
    device const JsKey *tuple = keys + ulong(row) * cfg.stride;
    uint hash = js_hash(tuple, chars, cfg.equal);
    uint bucket = hash & cfg.bucketMask;
    if (js_unknown_key(tuple, cfg)) {
        atomic_store_explicit(status + 3, 1u, memory_order_relaxed);
        if (cfg.variant == 4) return;
    }
    if (cfg.variant == 4) {
        uint block = hash % ((cfg.builds + 31u) / 32u);
        for (uint idx = 0; idx < 4; ++idx) {
            hash = hash * 1664525u + 1013904223u;
            atomic_fetch_or_explicit(bloom + js_bloom_index(block, hash), 1u << (hash >> 27), memory_order_relaxed);
        }
    }
    links[row] = atomic_exchange_explicit(heads + bucket, row + 1, memory_order_relaxed);
}

inline uint js_bound(device const JsKey *keys, device const JsKey *probe, device const uchar *chars,
                     device const uint *ids, uint stride, uint count, uint lower, uint upper, bool after) {
    while (lower < upper) {
        uint mid = lower + (upper - lower) / 2;
        device const JsKey *build = keys + ulong(ids[mid]) * stride;
        int diff = 0;
        for (uint slot = 0; slot < count && !diff; ++slot) diff = js_cmp(build[slot], probe[slot], chars);
        if (diff < 0 || (!diff && after)) lower = mid + 1;
        else upper = mid;
    }
    return lower;
}

kernel void js_probe(device const JsKey *keys [[buffer(0)]], device const uchar *chars [[buffer(1)]],
                     device const uint *heads [[buffer(2)]], device const uint *links [[buffer(3)]],
                     device const uint *ids [[buffer(4)]], device const ulong *filter [[buffer(5)]],
                     device ulong *counts [[buffer(6)]], device const ulong *offsets [[buffer(7)]],
                     device atomic_uint *matched [[buffer(8)]], device int *probeOut [[buffer(9)]],
                     device int *buildOut [[buffer(10)]], device uchar *marks [[buffer(11)]],
                     device atomic_uint *status [[buffer(12)]], device const ulong *multiplicity [[buffer(13)]],
                     constant JsPlan &cfg [[buffer(14)]],
                     uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                     uint lanes [[threads_per_threadgroup]]) {
    uint row = cfg.variant == 3 && cfg.builds ? links[tid] : tid;
    threadgroup JsKey broadcast[256];
    const bool useBroadcast = (cfg.variant == 1 && cfg.builds * cfg.stride <= 256u);
    if (useBroadcast) {
        for (uint pos = lane; pos < cfg.builds * cfg.stride; pos += lanes) broadcast[pos] = keys[pos];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ulong copies = multiplicity ? multiplicity[row] : 1ul;
    if (!copies || !js_valid(filter, row)) { counts[row] = 0; return; }
    device const JsKey *probe = keys + ulong(cfg.builds + row) * cfg.stride;
    uint lower = 0, upper = cfg.builds;
    bool chained = (cfg.variant == 2 || cfg.variant == 4) && cfg.builds != 0;
    bool markFullScan = (cfg.kind == 6 && cfg.builds != 0 &&
        (js_unknown_key(probe, cfg) || atomic_load_explicit(status + 3, memory_order_relaxed)));
    if (markFullScan) chained = false;
    if (cfg.variant == 3 && cfg.builds && !markFullScan) {
        uint target = js_radix_key(js_hash(probe, chars, cfg.equal), cfg.radixBits);
        lower = js_hash_bound(heads, cfg.builds, target, false);
        upper = js_hash_bound(heads, cfg.builds, target, true);
    } else if (chained) {
        uint hash = js_hash(probe, chars, cfg.equal);
        uint bucket = hash & cfg.bucketMask;
        bool keep = true;
        if (cfg.variant == 4) {
            uint block = hash % ((cfg.builds + 31u) / 32u);
            for (uint idx = 0; idx < 4; ++idx) {
                hash = hash * 1664525u + 1013904223u;
                if (!(ids[js_bloom_index(block, hash)] & (1u << (hash >> 27)))) { keep = false; break; }
            }
            if (!keep && !cfg.emit) atomic_fetch_add_explicit(status + 2, 1u, memory_order_relaxed);
        }
        lower = keep ? heads[bucket] - 1 : upper;
    } else if (cfg.variant >= 7) {
        uint eq = cfg.equal;
        lower = js_bound(keys, probe, chars, ids, cfg.stride, eq, 0, upper, false);
        upper = js_bound(keys, probe, chars, ids, cfg.stride, eq, lower, upper, true);
        uint cmp = cfg.op[eq];
        uint cut = js_bound(keys, probe, chars, ids, cfg.stride, eq + 1, lower, upper, cmp == 1 || cmp == 4);
        if (cmp <= 2) {
            lower = cut;
            if (cfg.variant == 8) upper = min(upper, lower + 1);
        } else if (cmp <= 4) {
            upper = cut;
            if (cfg.variant == 8 && upper > lower) lower = upper - 1;
        }
    }
    uint hits = 0, depth = 0;
    int first = -1;
    bool unknown = false;
    ulong base = cfg.emit ? offsets[row] : 0;
    for (uint pos = lower; pos < upper; pos = chained ? links[pos] - 1 : pos + 1) {
        uint build = (cfg.variant == 3 || cfg.variant >= 7) ? ids[pos] : pos;
        ++depth;
        bool match = true, missing = false;
        for (uint slot = 0; slot < cfg.stride && match; ++slot) {
            JsKey lhs = probe[slot];
            JsKey rhs;
            if (useBroadcast) rhs = broadcast[build * cfg.stride + slot];
            else rhs = keys[ulong(build) * cfg.stride + slot];
            if ((!lhs.valid || !rhs.valid) && !(cfg.nullSafe & (1u << slot))) { missing = true; continue; }
            int diff = js_cmp(lhs, rhs, chars);
            uint cmp = cfg.op[slot];
            match = cmp == 0 ? diff == 0 : cmp == 1 ? diff < 0 : cmp == 2 ? diff <= 0 :
                    cmp == 3 ? diff > 0 : cmp == 4 ? diff >= 0 : diff != 0;
        }
        if (!match) continue;
        if (missing) { unknown = true; continue; }
        if (cfg.kind == 2 || cfg.kind == 3) atomic_store_explicit(matched + build, 1u, memory_order_relaxed);
        if (cfg.emit && cfg.kind != 4 && cfg.kind != 5) {
            for (ulong copyIdx = 0; copyIdx < copies; ++copyIdx) {
                probeOut[base + hits * copies + copyIdx] = int(row);
                buildOut[base + hits * copies + copyIdx] = int(build);
            }
        }
        if (cfg.kind == 4) first = int(build);
        ++hits;
        if (cfg.kind >= 4 && cfg.kind <= 6) break;
        if (cfg.kind == 7 && hits > 1) { atomic_store_explicit(status, 1u, memory_order_relaxed); break; }
    }
    if (chained || cfg.variant == 3) {
        uint maxD = simd_max(depth);
        if (simd_is_first() && maxD > atomic_load_explicit(status + 1, memory_order_relaxed)) {
            atomic_fetch_max_explicit(status + 1, maxD, memory_order_relaxed);
        }
    }
    if (cfg.kind == 6) {
        marks[row] = uchar(hits != 0);
        counts[row] = ulong(hits || !unknown);
        return;
    }
    bool singleRow = (cfg.kind == 4 && hits) || (cfg.kind == 5 && !hits) ||
                     (!hits && (cfg.kind == 1 || cfg.kind == 3 || cfg.kind == 7));
    if (cfg.kind == 4 || cfg.kind == 5) hits = 0;
    if (singleRow) {
        if (cfg.emit) for (ulong copyIdx = 0; copyIdx < copies; ++copyIdx) {
            probeOut[base + copyIdx] = int(row);
            if (buildOut) buildOut[base + copyIdx] = first;
        }
        hits = 1;
    }
    counts[row] = hits;
}

kernel void js_outer(device const uint *matched [[buffer(0)]], device ulong *counts [[buffer(1)]],
                     device const ulong *offsets [[buffer(2)]], device int *probeOut [[buffer(3)]],
                     device int *buildOut [[buffer(4)]], constant JsPlan &cfg [[buffer(5)]],
                     uint row [[thread_position_in_grid]]) {
    uint idx = cfg.probes + row;
    counts[idx] = ulong(!matched[row]);
    if (cfg.emit && !matched[row]) { probeOut[offsets[idx]] = -1; buildOut[offsets[idx]] = int(row); }
}

kernel void js_mask(device const ulong *counts [[buffer(0)]], device ulong *mask [[buffer(1)]],
                    constant uint &count [[buffer(2)]], uint word [[thread_position_in_grid]]) {
    ulong bits = 0;
    for (uint bit = 0; bit < 64 && word * 64 + bit < count; ++bit)
        bits |= ulong(counts[word * 64 + bit] != 0) << bit;
    mask[word] = bits;
}

kernel void js_widen(device const uint *src [[buffer(0)]], device ulong *dst [[buffer(1)]],
                     uint row [[thread_position_in_grid]]) { dst[row] = src[row]; }

kernel void js_expand(device const ulong *offsets [[buffer(0)]], device const int *slots [[buffer(1)]],
                      device const uint *starts [[buffer(2)]], device int *probeOut [[buffer(3)]],
                      device int *buildOut [[buffer(4)]], constant uint &count [[buffer(5)]],
                      uint row [[thread_position_in_grid]]) {
    uint lower = 0, upper = count;
    while (lower + 1 < upper) {
        uint mid = lower + (upper - lower) / 2;
        if (offsets[mid] <= row) lower = mid;
        else upper = mid;
    }
    probeOut[row] = int(lower);
    ulong pos = (starts ? ulong(starts[lower]) : offsets[lower]) + row - offsets[lower];
    buildOut[row] = slots ? slots[pos] : int(pos);
}

kernel void js_signed_bounds(device const JsKey *keys [[buffer(0)]],
                             device long2 *bounds [[buffer(1)]],
                             constant uint *params [[buffer(2)]], uint lane [[thread_position_in_grid]]) {
    long2 interval = long2(0x7fffffffffffffffl, -0x7fffffffffffffffl - 1l);
    ulong bias = 1ul << (params[2] - 1);
    for (uint row = lane; row < params[0]; row += params[1]) {
        if (!keys[row].valid) continue;
        long value = as_type<long>(keys[row].low - bias);
        interval.x = min(interval.x, value);
        interval.y = max(interval.y, value);
    }
    bounds[lane] = interval;
}

struct JsBloom { uint stride, blocks, insert, safe; };
kernel void js_bloom(device const JsKey *keys [[buffer(0)]], device const uchar *chars [[buffer(1)]],
                     device atomic_uint *words [[buffer(2)]], device const ulong *filter [[buffer(3)]],
                     device ulong *alive [[buffer(4)]], device atomic_uint *total [[buffer(5)]],
                     constant JsBloom &cfg [[buffer(6)]], uint row [[thread_position_in_grid]]) {
    device const JsKey *tuple = keys + ulong(row) * cfg.stride;
    bool keep = js_valid(filter, row);
    for (uint slot = 0; slot < cfg.stride; ++slot)
        if (!tuple[slot].valid && !(cfg.safe & (1u << slot))) keep = false;
    if (keep) {
        uint hash = js_hash(tuple, chars, cfg.stride);
        uint block = (hash % cfg.blocks) * 16;
        for (uint idx = 0; idx < 4; ++idx) {
            hash = hash * 1664525u + 1013904223u;
            uint bit = 1u << (hash >> 27);
            device atomic_uint *word = words + block + (hash >> 23 & 15u);
            if (cfg.insert) atomic_fetch_or_explicit(word, bit, memory_order_relaxed);
            else if (!(atomic_load_explicit(word, memory_order_relaxed) & bit)) keep = false;
        }
    }
    if (!cfg.insert) {
        alive[row] = ulong(keep);
        if (keep) atomic_fetch_add_explicit(total, 1u, memory_order_relaxed);
    }
}

kernel void js_digit_u32(device const JsKey *keys [[buffer(0)]], device const uint *ids [[buffer(1)]],
                         device uint *digits [[buffer(2)]], constant JsOrder &cfg [[buffer(3)]],
                         uint row [[thread_position_in_grid]]) {
    JsKey key = keys[ulong(ids[row]) * cfg.stride + cfg.slot];
    digits[row] = cfg.part == 2 ? uint(key.valid ^ (cfg.flags >> 1)) : uint(key.low);
}

struct JsSmallSortCfg {
    uint count, stride, numKeys, pad;
    uint flags[16];
};

inline bool js_tuple_less(device const JsKey *keys, device const uchar *chars,
                          uint a, uint b, constant JsSmallSortCfg &cfg) {
    device const JsKey *ka = keys + ulong(a) * cfg.stride;
    device const JsKey *kb = keys + ulong(b) * cfg.stride;
    for (uint s = 0; s < cfg.numKeys; ++s) {
        JsKey la = ka[s], lb = kb[s];
        int diff = js_cmp(la, lb, chars);
        if (!diff) continue;
        uint fl = cfg.flags[s];
        if (!la.valid || !lb.valid) return (fl & 2u) ? (diff > 0) : (diff < 0);
        return (fl & 1u) ? (diff > 0) : (diff < 0);
    }
    return a < b;
}

kernel void js_sort_small(device const JsKey *keys [[buffer(0)]], device const uchar *chars [[buffer(1)]],
                          device uint *ids [[buffer(2)]], constant JsSmallSortCfg &cfg [[buffer(3)]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sIds[2048];
    uint n = cfg.count;
    uint pow2 = 1u;
    while (pow2 < n) pow2 <<= 1;
    for (uint i = tid; i < pow2; i += 256u) sIds[i] = i < n ? ids[i] : 0xffffffffu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2u; k <= pow2; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint i = tid; i < pow2; i += 256u) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    uint a = sIds[i], b = sIds[ixj];
                    bool asc = ((i & k) == 0u);
                    bool aGreater;
                    if (a == 0xffffffffu || b == 0xffffffffu) {
                        aGreater = (a == 0xffffffffu && b != 0xffffffffu);
                    } else {
                        aGreater = js_tuple_less(keys, chars, b, a, cfg);
                    }
                    if (asc ? aGreater : !aGreater) {
                        sIds[i] = b;
                        sIds[ixj] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = tid; i < n; i += 256u) ids[i] = sIds[i];
}

// === Multi-Key 11-bit GPU Top-N Threshold Pruner (Zero CPU Sync Across Passes!) ===
struct TopNState {
    ulong prefix;
    uint kRem, nullTarget, doneNull, numBetter, numTies, pad;
};
struct TopNPassCfg {
    uint count, dtype, flags, shift, bits, hasIds, modeRowId, passIdx;
};

inline void topn_key(device const uchar *data, device const ulong *validBits, uint row,
                     constant TopNPassCfg &cfg, thread uint &nullOrd, thread ulong &valOrd) {
    if (cfg.modeRowId) {
        nullOrd = 0u;
        valOrd = ulong(row);
        return;
    }
    bool ok = js_valid(validBits, row);
    nullOrd = uint(ok) ^ ((cfg.flags >> 1) & 1u);
    if (!ok) { valOrd = 0ul; return; }
    ulong v = 0ul;
    uint sz = cfg.dtype < 8 ? (1u << (cfg.dtype & 3)) : (cfg.dtype == 8 ? 4u : cfg.dtype == 9 ? 8u : 1u);
    switch (sz) {
        case 1: v = ulong(data[row]); break;
        case 2: v = ulong(reinterpret_cast<device const ushort *>(data)[row]); break;
        case 4: v = ulong(reinterpret_cast<device const uint *>(data)[row]); break;
        case 8: v = reinterpret_cast<device const ulong *>(data)[row]; break;
    }
    if (cfg.dtype < 4) {
        v ^= 1ul << (sz * 8u - 1u);
    } else if (cfg.dtype == 8 || cfg.dtype == 9) {
        ulong sign = 1ul << (sz * 8u - 1u);
        ulong mag = v & (sign - 1ul);
        if (!mag) v = 0ul;
        ulong inf = (sz == 8u) ? 0x7ff0000000000000ul : 0x7f800000ul;
        v = mag > inf ? ~0ul : ((v & sign) ? (sign - 1ul - mag) : (sign + mag));
    }
    ulong mask = (sz == 8u) ? ~0ul : ((1ul << (sz * 8u)) - 1ul);
    valOrd = (cfg.flags & 1u) ? ((~v) & mask) : v;
}

kernel void topn_hist_null(device const ulong *validBits [[buffer(0)]], device const uint *inIds [[buffer(1)]],
                           device atomic_uint *hist [[buffer(2)]], constant TopNPassCfg &cfg [[buffer(3)]],
                           uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint gridSize [[threads_per_grid]]) {
    uint c0 = 0u, c1 = 0u;
    uint flip = (cfg.flags >> 1) & 1u;
    for (uint i = gid; i < cfg.count; i += gridSize) {
        uint row = cfg.hasIds ? inIds[i] : i;
        uint b = uint(js_valid(validBits, row)) ^ flip;
        c0 += (b == 0u);
        c1 += (b == 1u);
    }
    c0 = simd_sum(c0);
    c1 = simd_sum(c1);
    if ((tid & 31u) == 0u) {
        if (c0) atomic_fetch_add_explicit(hist + 0, c0, memory_order_relaxed);
        if (c1) atomic_fetch_add_explicit(hist + 1, c1, memory_order_relaxed);
    }
}

kernel void topn_pick_null(device uint *hist [[buffer(0)]], device TopNState *st [[buffer(1)]],
                           uint tid [[thread_index_in_threadgroup]]) {
    if (tid == 0u) {
        uint c0 = hist[0];
        if (c0 >= st->kRem) {
            st->nullTarget = 0u;
        } else {
            st->kRem -= c0;
            st->nullTarget = 1u;
        }
        st->doneNull = 1u;
        hist[0] = 0u;
        hist[1] = 0u;
    }
}

kernel void topn_hist_11(device const uchar *data [[buffer(0)]], device const ulong *validBits [[buffer(1)]],
                         device const uint *inIds [[buffer(2)]], device atomic_uint *hist [[buffer(3)]],
                         device const TopNState *st [[buffer(4)]], constant TopNPassCfg &cfg [[buffer(5)]],
                         uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint gridSize [[threads_per_grid]]) {
    threadgroup atomic_uint localBins[2048];
    uint numBins = 1u << cfg.bits;
    for (uint b = tid; b < numBins; b += 256u) atomic_store_explicit(localBins + b, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong pref = st->prefix;
    uint nullT = st->nullTarget;
    bool checkNull = (st->doneNull != 0u);
    uint upperShift = cfg.shift + cfg.bits;
    ulong upperMask = (upperShift >= 64u) ? 0ul : (~0ul << upperShift);
    uint binMask = numBins - 1u;
    for (uint i = gid; i < cfg.count; i += gridSize) {
        uint row = cfg.hasIds ? inIds[i] : i;
        uint nOrd; ulong vOrd;
        topn_key(data, validBits, row, cfg, nOrd, vOrd);
        if (checkNull && nOrd != nullT) continue;
        if (cfg.passIdx && ((vOrd & upperMask) != pref)) continue;
        uint bucket = uint(vOrd >> cfg.shift) & binMask;
        atomic_fetch_add_explicit(localBins + bucket, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < numBins; b += 256u) {
        uint c = atomic_load_explicit(localBins + b, memory_order_relaxed);
        if (c) atomic_fetch_add_explicit(hist + b, c, memory_order_relaxed);
    }
}

kernel void topn_pick_11(device uint *hist [[buffer(0)]], device TopNState *st [[buffer(1)]],
                         constant TopNPassCfg &cfg [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint wbuf[8];
    uint numBins = 1u << cfg.bits;
    uint perThread = (numBins + 255u) >> 8;
    uint lo = tid * perThread;
    uint hi = min(numBins, lo + perThread);
    uint s = 0u;
    for (uint b = lo; b < hi; ++b) s += hist[b];
    uint ps = simd_prefix_exclusive_sum(s);
    uint ws = simd_sum(s);
    if ((tid & 31u) == 0u) wbuf[tid >> 5] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        uint wv = tid < 8u ? wbuf[tid] : 0u;
        uint wp = simd_prefix_exclusive_sum(wv);
        if (tid < 8u) wbuf[tid] = wp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = ps + wbuf[tid >> 5];
    uint target = st->kRem;
    if (base < target && base + s >= target) {
        uint acc = base;
        for (uint b = lo; b < hi; ++b) {
            uint c = hist[b];
            if (acc + c >= target) {
                st->prefix |= (ulong(b) << cfg.shift);
                st->kRem = target - acc;
                break;
            }
            acc += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = lo; b < hi; ++b) hist[b] = 0u;
}

kernel void topn_split(device const uchar *data [[buffer(0)]], device const ulong *validBits [[buffer(1)]],
                       device const uint *inIds [[buffer(2)]], device uint *betterOut [[buffer(3)]],
                       device uint *tieOut [[buffer(4)]], device atomic_uint *counters [[buffer(5)]],
                       device const TopNState *st [[buffer(6)]], constant TopNPassCfg &cfg [[buffer(7)]],
                       uint gid [[thread_position_in_grid]], uint gridSize [[threads_per_grid]]) {
    ulong thresh = st->prefix;
    uint nullT = st->nullTarget;
    bool checkNull = (st->doneNull != 0u);
    for (uint i = gid; i < cfg.count; i += gridSize) {
        uint row = cfg.hasIds ? inIds[i] : i;
        uint nOrd; ulong vOrd;
        topn_key(data, validBits, row, cfg, nOrd, vOrd);
        bool isBetter = false, isTie = false;
        if (checkNull) {
            if (nOrd < nullT) isBetter = true;
            else if (nOrd == nullT) {
                if (vOrd < thresh) isBetter = true;
                else if (vOrd == thresh) isTie = true;
            }
        } else {
            if (vOrd < thresh) isBetter = true;
            else if (vOrd == thresh) isTie = true;
        }
        if (isBetter) {
            uint pos = atomic_fetch_add_explicit(counters + 0, 1u, memory_order_relaxed);
            betterOut[pos] = row;
        } else if (isTie) {
            uint pos = atomic_fetch_add_explicit(counters + 1, 1u, memory_order_relaxed);
            tieOut[pos] = row;
        }
    }
}

inline bool js_keys_eq(device const JsKey *a, device const JsKey *b, device const uchar *chars, uint stride) {
    for (uint s = 0u; s < stride; ++s) {
        if (a[s].valid != b[s].valid) return false;
        if (!a[s].valid) continue;
        if (js_cmp(a[s], b[s], chars) != 0) return false;
    }
    return true;
}

kernel void js_build_dedup(device const JsKey *keys [[buffer(0)]],
                           device const uchar *chars [[buffer(1)]],
                           device atomic_uint *ht [[buffer(2)]],
                           device atomic_uint *status [[buffer(3)]],
                           constant JsPlan &cfg [[buffer(4)]],
                           uint row [[thread_position_in_grid]]) {
    if (atomic_load_explicit(status + 2, memory_order_relaxed)) return;
    device const JsKey *tuple = keys + ulong(row) * cfg.stride;
    if (js_unknown_key(tuple, cfg)) {
        atomic_store_explicit(status + 3, 1u, memory_order_relaxed);
        return;
    }
    uint hash = js_hash(tuple, chars, cfg.equal);
    uint mask = cfg.bucketMask;
    uint slot = hash & mask;
    for (uint probe = 0u; probe < 128u; ++probe) {
        uint owner = atomic_load_explicit(ht + slot, memory_order_relaxed);
        if (owner == 0u) {
            uint expected = 0u;
            while (!atomic_compare_exchange_weak_explicit(ht + slot, &expected, row + 1u,
                                                          memory_order_relaxed, memory_order_relaxed) && expected == 0u) {}
            if (expected == 0u) return;
            owner = expected;
        }
        device const JsKey *other = keys + ulong(owner - 1u) * cfg.stride;
        if (js_keys_eq(tuple, other, chars, cfg.equal)) return;
        slot = (slot + 1u) & mask;
    }
    atomic_store_explicit(status + 2, 1u, memory_order_relaxed);
}

kernel void js_probe_dedup(device const JsKey *keys [[buffer(0)]],
                           device const uchar *chars [[buffer(1)]],
                           device const uint *ht [[buffer(2)]],
                           device const ulong *filter [[buffer(3)]],
                           device ulong *counts [[buffer(4)]],
                           device const ulong *offsets [[buffer(5)]],
                           device int *probeOut [[buffer(6)]],
                           device int *buildOut [[buffer(7)]],
                           device uchar *marks [[buffer(8)]],
                           device atomic_uint *status [[buffer(9)]],
                           constant JsPlan &cfg [[buffer(10)]],
                           uint row [[thread_position_in_grid]]) {
    if (!js_valid(filter, row)) {
        counts[row] = 0ul;
        if (cfg.kind == 6) marks[row] = 0u;
        return;
    }
    device const JsKey *probe = keys + ulong(cfg.builds + row) * cfg.stride;
    bool probeUnknown = js_unknown_key(probe, cfg);
    bool buildHasNull = atomic_load_explicit(status + 3, memory_order_relaxed) != 0u;
    int first = -1;
    bool hit = false;
    if (!probeUnknown && cfg.builds > 0u) {
        uint hash = js_hash(probe, chars, cfg.equal);
        uint mask = cfg.bucketMask;
        uint slot = hash & mask;
        for (uint p = 0u; p < 128u; ++p) {
            uint owner = ht[slot];
            if (owner == 0u) break;
            uint b = owner - 1u;
            if (js_keys_eq(probe, keys + ulong(b) * cfg.stride, chars, cfg.equal)) {
                hit = true;
                first = int(b);
                break;
            }
            slot = (slot + 1u) & mask;
        }
    }
    if (cfg.kind == 6) {
        marks[row] = uchar(hit ? 1u : 0u);
        counts[row] = ulong(hit || (!probeUnknown && !buildHasNull));
    } else if (cfg.kind == 4) {
        counts[row] = ulong(hit ? 1u : 0u);
        if (cfg.emit && hit) {
            ulong base = offsets[row];
            probeOut[base] = int(row);
            if (buildOut) buildOut[base] = first;
        }
    } else {
        bool keep = !hit;
        counts[row] = ulong(keep ? 1u : 0u);
        if (cfg.emit && keep) {
            ulong base = offsets[row];
            probeOut[base] = int(row);
            if (buildOut) buildOut[base] = -1;
        }
    }
}


struct TopNStrCfg {
    uint count, flags, shift, bits, hasIds, isDict, passIdx, pad;
};

inline void topn_str_key(device const uchar *data, device const uint *offs, device const uint *lens,
                         device const ulong *validBits, device const uint *dictCodes,
                         device const ulong *dictValid, uint row, constant TopNStrCfg &cfg,
                         thread uint &nullOrd, thread ulong &valOrd) {
    bool valid = js_valid(validBits, row);
    uint idx = row;
    if (valid && cfg.isDict) {
        idx = dictCodes[row];
        if (idx == 0xffffffffu || !js_valid(dictValid, idx)) valid = false;
    }
    nullOrd = uint(valid) ^ ((cfg.flags >> 1) & 1u);
    if (!valid) { valOrd = 0ul; return; }
    uint beg = offs[idx];
    uint len = lens ? lens[idx] : (offs[idx + 1u] - beg);
    ulong p = 0ul;
    uint n = min(len, 8u);
    for (uint i = 0u; i < n; ++i) p |= ulong(data[beg + i]) << ((7u - i) * 8u);
    valOrd = (cfg.flags & 1u) ? (~p) : p;
}

kernel void topn_hist_str_null(device const ulong *validBits [[buffer(0)]],
                               device const uint *dictCodes [[buffer(1)]],
                               device const ulong *dictValid [[buffer(2)]],
                               device const uint *inIds [[buffer(3)]],
                               device atomic_uint *hist [[buffer(4)]],
                               constant TopNStrCfg &cfg [[buffer(5)]],
                               uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint gridSize [[threads_per_grid]]) {
    uint c0 = 0u, c1 = 0u;
    uint flip = (cfg.flags >> 1) & 1u;
    for (uint i = gid; i < cfg.count; i += gridSize) {
        uint row = cfg.hasIds ? inIds[i] : i;
        bool valid = js_valid(validBits, row);
        if (valid && cfg.isDict) {
            uint idx = dictCodes[row];
            if (idx == 0xffffffffu || !js_valid(dictValid, idx)) valid = false;
        }
        uint b = uint(valid) ^ flip;
        c0 += (b == 0u);
        c1 += (b == 1u);
    }
    c0 = simd_sum(c0);
    c1 = simd_sum(c1);
    if ((tid & 31u) == 0u) {
        if (c0) atomic_fetch_add_explicit(hist + 0, c0, memory_order_relaxed);
        if (c1) atomic_fetch_add_explicit(hist + 1, c1, memory_order_relaxed);
    }
}

kernel void topn_hist_str_11(device const uchar *data [[buffer(0)]], device const uint *offs [[buffer(1)]],
                             device const uint *lens [[buffer(2)]], device const ulong *validBits [[buffer(3)]],
                             device const uint *dictCodes [[buffer(4)]], device const ulong *dictValid [[buffer(5)]],
                             device const uint *inIds [[buffer(6)]], device atomic_uint *hist [[buffer(7)]],
                             device const TopNState *st [[buffer(8)]], constant TopNStrCfg &cfg [[buffer(9)]],
                             uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint gridSize [[threads_per_grid]]) {
    threadgroup atomic_uint localBins[2048];
    uint numBins = 1u << cfg.bits;
    for (uint b = tid; b < numBins; b += 256u) atomic_store_explicit(localBins + b, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong pref = st->prefix;
    uint nullT = st->nullTarget;
    bool checkNull = (st->doneNull != 0u);
    uint upperShift = cfg.shift + cfg.bits;
    ulong upperMask = (upperShift >= 64u) ? 0ul : (~0ul << upperShift);
    uint binMask = numBins - 1u;
    for (uint i = gid; i < cfg.count; i += gridSize) {
        uint row = cfg.hasIds ? inIds[i] : i;
        uint nOrd; ulong vOrd;
        topn_str_key(data, offs, lens, validBits, dictCodes, dictValid, row, cfg, nOrd, vOrd);
        if (checkNull && nOrd != nullT) continue;
        if (cfg.passIdx && ((vOrd & upperMask) != pref)) continue;
        uint bucket = uint(vOrd >> cfg.shift) & binMask;
        atomic_fetch_add_explicit(localBins + bucket, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < numBins; b += 256u) {
        uint c = atomic_load_explicit(localBins + b, memory_order_relaxed);
        if (c) atomic_fetch_add_explicit(hist + b, c, memory_order_relaxed);
    }
}

kernel void topn_split_str(device const uchar *data [[buffer(0)]], device const uint *offs [[buffer(1)]],
                           device const uint *lens [[buffer(2)]], device const ulong *validBits [[buffer(3)]],
                           device const uint *dictCodes [[buffer(4)]], device const ulong *dictValid [[buffer(5)]],
                           device const uint *inIds [[buffer(6)]], device uint *betterOut [[buffer(7)]],
                           device uint *tieOut [[buffer(8)]], device atomic_uint *counters [[buffer(9)]],
                           device const TopNState *st [[buffer(10)]], constant TopNStrCfg &cfg [[buffer(11)]],
                           uint gid [[thread_position_in_grid]], uint gridSize [[threads_per_grid]]) {
    ulong thresh = st->prefix;
    uint nullT = st->nullTarget;
    bool checkNull = (st->doneNull != 0u);
    for (uint i = gid; i < cfg.count; i += gridSize) {
        uint row = cfg.hasIds ? inIds[i] : i;
        uint nOrd; ulong vOrd;
        topn_str_key(data, offs, lens, validBits, dictCodes, dictValid, row, cfg, nOrd, vOrd);
        bool isBetter = false, isTie = false;
        if (checkNull) {
            if (nOrd < nullT) isBetter = true;
            else if (nOrd == nullT) {
                if (vOrd < thresh) isBetter = true;
                else if (vOrd == thresh) isTie = true;
            }
        } else {
            if (vOrd < thresh) isBetter = true;
            else if (vOrd == thresh) isTie = true;
        }
        if (isBetter) {
            uint pos = atomic_fetch_add_explicit(counters + 0, 1u, memory_order_relaxed);
            betterOut[pos] = row;
        } else if (isTie) {
            uint pos = atomic_fetch_add_explicit(counters + 1, 1u, memory_order_relaxed);
            tieOut[pos] = row;
        }
    }
}

struct FastIntJoinCfg {
    uint builds, probes, bType, pType, kind, bucketMask, emit, flags;
};

inline ulong js_fast_int_load(device const uchar *data, uint dtype, uint row) {
    switch (dtype) {
        case 0: return ulong(long(((device const char *)data)[row]));
        case 1: return ulong(long(((device const short *)data)[row]));
        case 2: return ulong(long(((device const int *)data)[row]));
        case 3: return ((device const ulong *)data)[row];
        case 4: case 10: return ulong(data[row]);
        case 5: return ulong(((device const ushort *)data)[row]);
        case 6: return ulong(((device const uint *)data)[row]);
        default: return ((device const ulong *)data)[row];
    }
}

inline uint js_fast_int_hash(ulong k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdul;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ul;
    k ^= k >> 33;
    return uint(k);
}

kernel void js_fast_int_build(device const uchar *bData [[buffer(0)]],
                              device const ulong *bValid [[buffer(1)]],
                              device atomic_uint *heads [[buffer(2)]],
                              device uint *links [[buffer(3)]],
                              device atomic_uint *status [[buffer(4)]],
                              constant FastIntJoinCfg &cfg [[buffer(5)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= cfg.builds) return;
    bool valid = js_valid(bValid, row);
    bool nullSafe = (cfg.flags & 1u) != 0u;
    if (!valid && !nullSafe) {
        atomic_store_explicit(status + 3, 1u, memory_order_relaxed);
        return;
    }
    ulong kv = valid ? js_fast_int_load(bData, cfg.bType, row) : 0ul;
    uint h = valid ? js_fast_int_hash(kv) : 0x9e3779b9u;
    if (cfg.flags & 8u) {
        // Deduplicating open-addressing table for SEMI / ANTI / MARK
        if (atomic_load_explicit(status + 2, memory_order_relaxed)) return;
        uint slot = h & cfg.bucketMask;
        for (uint probe = 0u; probe < 128u; ++probe) {
            uint owner = atomic_load_explicit(heads + slot, memory_order_relaxed);
            if (owner == 0u) {
                uint expected = 0u;
                while (!atomic_compare_exchange_weak_explicit(heads + slot, &expected, row + 1u,
                                                              memory_order_relaxed, memory_order_relaxed) && expected == 0u) {}
                if (expected == 0u) return;
                owner = expected;
            }
            uint other = owner - 1u;
            bool ov = js_valid(bValid, other);
            if (ov == valid && (!valid || js_fast_int_load(bData, cfg.bType, other) == kv)) return;
            slot = (slot + 1u) & cfg.bucketMask;
        }
        atomic_store_explicit(status + 2, 1u, memory_order_relaxed);
        return;
    }
    uint bucket = h & cfg.bucketMask;
    uint prev = atomic_exchange_explicit(heads + bucket, row + 1u, memory_order_relaxed);
    links[row] = prev;
}

kernel void js_fast_int_probe(device const uchar *bData [[buffer(0)]],
                              device const ulong *bValid [[buffer(1)]],
                              device const uchar *pData [[buffer(2)]],
                              device const ulong *pValid [[buffer(3)]],
                              device const uint *heads [[buffer(4)]],
                              device const uint *links [[buffer(5)]],
                              device const ulong *probeMask [[buffer(6)]],
                              device ulong *counts [[buffer(7)]],
                              device const ulong *offsets [[buffer(8)]],
                              device int *outProbe [[buffer(9)]],
                              device int *outBuild [[buffer(10)]],
                              device uchar *outMark [[buffer(11)]],
                              device atomic_uint *status [[buffer(12)]],
                              constant FastIntJoinCfg &cfg [[buffer(13)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= cfg.probes) return;
    bool filtered = (cfg.flags & 2u) != 0u;
    bool dedup = (cfg.flags & 8u) != 0u;
    bool nullSafe = (cfg.flags & 1u) != 0u;
    if (filtered && !js_valid(probeMask, row)) {
        if (!cfg.emit && counts) counts[row] = 0ul;
        if (cfg.kind == 6u && outMark) outMark[row] = 0u;
        return;
    }
    bool valid = js_valid(pValid, row);
    ulong kv = valid ? js_fast_int_load(pData, cfg.pType, row) : 0ul;
    bool unknown = !valid && !nullSafe;
    uint hits = 0u;
    int firstB = -1;
    ulong writePos = (cfg.emit && offsets) ? offsets[row] : 0ul;
    bool semi = (cfg.kind == 4u || cfg.kind == 5u);
    bool mark = (cfg.kind == 6u);
    bool left = (cfg.kind == 1u);
    bool single = (cfg.kind == 7u);
    if (!unknown && cfg.builds) {
        uint h = valid ? js_fast_int_hash(kv) : 0x9e3779b9u;
        if (dedup) {
            uint slot = h & cfg.bucketMask;
            for (uint probe = 0u; probe < 128u; ++probe) {
                uint owner = heads[slot];
                if (!owner) break;
                uint b = owner - 1u;
                bool bv = js_valid(bValid, b);
                if (bv == valid && (!valid || js_fast_int_load(bData, cfg.bType, b) == kv)) {
                    hits = 1u;
                    firstB = int(b);
                    break;
                }
                slot = (slot + 1u) & cfg.bucketMask;
            }
        } else {
            uint bucket = h & cfg.bucketMask;
            for (uint cur = heads[bucket]; cur; cur = links[cur - 1u]) {
                uint b = cur - 1u;
                bool bv = js_valid(bValid, b);
                if (bv == valid && (!valid || js_fast_int_load(bData, cfg.bType, b) == kv)) {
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
        bool isNull = !hits && (unknown || hasBuildNull);
        if (outMark) outMark[row] = hits ? 1u : 0u;
        if (counts) counts[row] = isNull ? 0ul : 1ul;
        return;
    }
    if (!cfg.emit) {
        ulong n = (cfg.kind == 4u) ? ulong(hits != 0u)
                : (cfg.kind == 5u) ? ulong(hits == 0u)
                : (left || single) ? ulong(hits ? hits : 1u)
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
    } else if (left && !hits) {
        outProbe[writePos] = int(row);
        outBuild[writePos] = -1;
    }
}

struct FastStrProbeCfg {
    ulong lenMask;
    uint probes, htMask, kind, emit, isDict, nullSafe, filtered, maskOut;
};

inline uint js_fnv1a(device const uchar *p, uint len) {
    uint h = 2166136261u;
    for (uint i = 0u; i < len; ++i) h = (h ^ uint(p[i])) * 16777619u;
    return h ^ (h >> 16);
}

kernel void js_fast_str_probe(device const uchar *bData [[buffer(0)]],
                              device const uint *bOffs [[buffer(1)]],
                              device const uint *bLens [[buffer(2)]],
                              device const uint *bHashes [[buffer(3)]],
                              device const uint *heads [[buffer(4)]],
                              device const uint *links [[buffer(5)]],
                              device const uchar *pData [[buffer(6)]],
                              device const uint *pOffs [[buffer(7)]],
                              device const uint *pLens [[buffer(8)]],
                              device const ulong *pValid [[buffer(9)]],
                              device const uint *pDictCodes [[buffer(10)]],
                              device const ulong *pDictValid [[buffer(11)]],
                              device const ulong *probeMask [[buffer(12)]],
                              device ulong *counts [[buffer(13)]],
                              device const ulong *offsets [[buffer(14)]],
                              device int *outProbe [[buffer(15)]],
                              device int *outBuild [[buffer(16)]],
                              device uchar *outMark [[buffer(17)]],
                              device const uint *statusIn [[buffer(18)]],
                              constant FastStrProbeCfg &cfg [[buffer(19)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= cfg.probes) return;
    if (cfg.filtered && !js_valid(probeMask, row)) {
        if (!cfg.emit && counts) counts[row] = 0ul;
        if (cfg.kind == 6u && outMark) outMark[row] = 0u;
        return;
    }
    bool valid = js_valid(pValid, row);
    uint idx = row;
    if (valid && cfg.isDict) {
        idx = pDictCodes[row];
        if (idx == 0xffffffffu || !js_valid(pDictValid, idx)) valid = false;
    }
    bool unknown = !valid && !cfg.nullSafe;
    uint hits = 0u;
    ulong writePos = (cfg.emit && offsets) ? offsets[row] : 0ul;
    bool semi = (cfg.kind == 4u || cfg.kind == 5u);
    bool mark = (cfg.kind == 6u);
    bool left = (cfg.kind == 1u);
    if (!unknown) {
        if (valid) {
            uint pBeg = pOffs[idx];
            uint pLen = pLens ? pLens[idx] : (pOffs[idx + 1u] - pBeg);
            if (cfg.lenMask & (1ul << min(pLen, 63u))) {
                uint h = js_fnv1a(pData + pBeg, pLen);
                uint bucket = h & cfg.htMask;
                for (uint cur = heads[bucket]; cur; cur = links[cur - 1u]) {
                    uint b = cur - 1u;
                    if (bHashes[b] != h) continue;
                    uint bLen = bLens[b];
                    if (bLen != pLen) continue;
                    uint bBeg = bOffs[b];
                    bool eq = true;
                    for (uint i = 0u; i < pLen; ++i) {
                        if (bData[bBeg + i] != pData[pBeg + i]) { eq = false; break; }
                    }
                    if (eq) {
                        if (cfg.emit && !semi && !mark) {
                            outProbe[writePos + hits] = int(row);
                            outBuild[writePos + hits] = int(b);
                        }
                        ++hits;
                        if (semi || mark) break;
                    }
                }
            }
        } else {
            // nullSafe && !valid: bucket 0 sentinel stored in statusIn[1]..
            uint bucket = 0x9e3779b9u & cfg.htMask;
            for (uint cur = heads[bucket]; cur; cur = links[cur - 1u]) {
                uint b = cur - 1u;
                if (bHashes[b] == 0xffffffffu && bLens[b] == 0xffffffffu) {
                    if (cfg.emit && !semi && !mark) {
                        outProbe[writePos + hits] = int(row);
                        outBuild[writePos + hits] = int(b);
                    }
                    ++hits;
                    if (semi || mark) break;
                }
            }
        }
    }
    if (mark) {
        bool hasBuildNull = statusIn[0] != 0u;
        bool isNull = !hits && (unknown || hasBuildNull);
        if (outMark) outMark[row] = hits ? 1u : 0u;
        if (counts) counts[row] = isNull ? 0ul : 1ul;
        return;
    }
    if (!cfg.emit) {
        ulong n = (cfg.kind == 4u) ? ulong(hits != 0u)
                : (cfg.kind == 5u) ? ulong(hits == 0u)
                : left ? ulong(hits ? hits : 1u)
                : ulong(hits);
        counts[row] = n;
        return;
    }
    if (cfg.kind == 4u) {
        if (hits) outProbe[writePos] = int(row);
    } else if (cfg.kind == 5u) {
        if (!hits) outProbe[writePos] = int(row);
    } else if (left && !hits) {
        outProbe[writePos] = int(row);
        outBuild[writePos] = -1;
    }
}
