struct PrimArgs {
    uint count, rows, width, type, mode, pass;
    ulong first, step;
};

inline bool prim_valid(device const ulong *bits, uint row) {
    return !bits || ((bits[row >> 6] >> (row & 63)) & 1ul);
}

inline ulong prim_load(device const uchar *data, uint row, uint width) {
    switch (width) {
        case 1: return data[row];
        case 2: return reinterpret_cast<device const ushort *>(data)[row];
        case 4: return reinterpret_cast<device const uint *>(data)[row];
        case 8: return reinterpret_cast<device const ulong *>(data)[row];
        default: {
            ulong value = 0;
            for (uint byte = 0; byte < min(width, 8u); ++byte)
                value |= ulong(data[ulong(row) * width + byte]) << (8 * byte);
            return value;
        }
    }
}

inline void prim_store(device uchar *data, uint row, uint width, ulong value) {
    switch (width) {
        case 1: data[row] = uchar(value); break;
        case 2: reinterpret_cast<device ushort *>(data)[row] = ushort(value); break;
        case 4: reinterpret_cast<device uint *>(data)[row] = uint(value); break;
        case 8: reinterpret_cast<device ulong *>(data)[row] = value; break;
        default:
            for (uint byte = 0; byte < width; ++byte)
                data[ulong(row) * width + byte] = uchar(value >> (8 * byte));
            break;
    }
}

inline ulong prim_order(ulong value, uint type, uint width) {
    ulong sign = 1ul << (8 * width - 1);
    if (type < 4) return value ^ sign;
    if (type != 8 && type != 9) return value;
    ulong magnitude = value & (sign - 1);
    if (magnitude == 0) return sign;
    if (magnitude > (type == 8 ? 0x7f800000ul : 0x7ff0000000000000ul))
        return sign | (sign - 1);
    return (value & sign) ? sign - 1 - magnitude : sign | magnitude;
}

kernel void prim_pack_equal_u8(device const uchar *keys [[buffer(0)]], device const ulong *valid [[buffer(1)]],
                               device atomic_uint *total [[buffer(2)]], device ulong *bits [[buffer(3)]],
                               constant PrimArgs &arg [[buffer(4)]], uint word [[thread_position_in_grid]]) {
    const uint begin = word * 64u;
    if (begin >= arg.count) return;
    const uint size = min(64u, arg.count - begin);
    ulong matches = 0ul;
    for (uint b = 0u; b < size; ++b)
        matches |= ulong(keys[begin + b] == uchar(arg.first)) << b;
    if (valid) matches &= valid[word];
    bits[word] = matches;
    if (matches) atomic_fetch_add_explicit(total, uint(popcount(matches)), memory_order_relaxed);
}

kernel void prim_pack(device const uchar *flags [[buffer(0)]], device const ulong *valid [[buffer(1)]],
                      device const ulong *mask [[buffer(2)]], device ulong *output [[buffer(3)]],
                      device atomic_uint *anyNull [[buffer(4)]], constant PrimArgs &arg [[buffer(5)]],
                      uint word [[thread_position_in_grid]]) {
    uint begin = word * 64, size = min(64u, arg.count - begin);
    ulong full = ~0ul >> (64 - size), result = full;
    if (flags) {
        result = 0;
        for (uint bit = 0; bit < size; ++bit) result |= ulong(flags[begin + bit] != 0) << bit;
    }
    if (valid) result &= valid[word];
    if (mask) result &= mask[word];
    if (arg.mode) result &= output[word];
    if (output) output[word] = result;
    if (anyNull && result != full) atomic_store_explicit(anyNull, 1u, memory_order_relaxed);
}

kernel void prim_gather(device const uchar *source [[buffer(0)]], device const ulong *valid [[buffer(1)]],
                        device const int *ids [[buffer(2)]], device uchar *output [[buffer(3)]],
                        device uchar *flags [[buffer(4)]], device atomic_uint *error [[buffer(5)]],
                        device const uint *offsets [[buffer(6)]], device const uint *lengths [[buffer(7)]],
                        device uint *sizes [[buffer(8)]], constant PrimArgs &arg [[buffer(9)]],
                        uint row [[thread_position_in_grid]]) {
    uint index = arg.pass ? row : uint(ids[row]);
    bool ok = index < arg.rows;
    if (!ok && !arg.mode) atomic_store_explicit(error, 1u, memory_order_relaxed);
    ok = ok && prim_valid(valid, index);
    if (flags) flags[row] = uchar(ok);
    if (sizes) {
        uint size = ok ? (lengths ? lengths[index] : offsets[index + 1] - offsets[index]) : 0;
        if (ok && ulong(offsets[index]) + size > arg.first)
            atomic_store_explicit(error, 1u, memory_order_relaxed);
        sizes[row] = size;
        if (row == 0u) sizes[arg.count] = 0u;
    } else {
        switch (arg.width) {
            case 1: output[row] = ok ? source[index] : 0; break;
            case 2: reinterpret_cast<device ushort *>(output)[row] = ok ? reinterpret_cast<device const ushort *>(source)[index] : 0; break;
            case 4: reinterpret_cast<device uint *>(output)[row] = ok ? reinterpret_cast<device const uint *>(source)[index] : 0; break;
            case 8: reinterpret_cast<device ulong *>(output)[row] = ok ? reinterpret_cast<device const ulong *>(source)[index] : 0; break;
            case 16: reinterpret_cast<device ulong2 *>(output)[row] = ok ? reinterpret_cast<device const ulong2 *>(source)[index] : ulong2(0ul, 0ul); break;
            default:
                for (uint byte = 0; byte < arg.width; ++byte)
                    output[ulong(row) * arg.width + byte] = ok ? source[ulong(index) * arg.width + byte] : 0;
                break;
        }
    }
}

kernel void prim_strings(device const uchar *source [[buffer(0)]], device const int *ids [[buffer(1)]],
                         device const uint *offsets [[buffer(2)]], device const uint *sizes [[buffer(3)]],
                         device const uint *starts [[buffer(4)]], device uchar *output [[buffer(5)]],
                         uint row [[thread_position_in_grid]]) {
    uint sz = sizes[row];
    if (!sz) return;
    uint idx = ids ? uint(ids[row]) : row;
    device const uchar *src = source + offsets[idx];
    device uchar *dst = output + starts[row];
    for (uint byte = 0; byte < sz; ++byte) dst[byte] = src[byte];
}

struct PrimStrIndCfg {
    uint count;
    uint hasDstData;
    uint hasDstLens;
    uint pad;
};

kernel void prim_strings_ind(device const uchar *source [[buffer(0)]], device const int *ids [[buffer(1)]],
                             device const uint *offsets [[buffer(2)]], device const uint *sizes [[buffer(3)]],
                             device const uint *starts [[buffer(4)]], device uchar *output [[buffer(5)]],
                             device uint *dstLens [[buffer(6)]], constant PrimStrIndCfg &cfg [[buffer(7)]],
                             uint row [[thread_position_in_grid]]) {
    if (row >= cfg.count) return;
    uint sz = sizes[row];
    if (cfg.hasDstLens && dstLens) dstLens[row] = sz;
    if (!sz || !cfg.hasDstData || !output || !source) return;
    uint idx = ids ? uint(ids[row]) : row;
    device const uchar *src = source + offsets[idx];
    device uchar *dst = output + starts[row];
    for (uint byte = 0; byte < sz; ++byte) dst[byte] = src[byte];
}

struct PrimIndIfZeroCfg {
    uint groups;
    uint checkCount;
    uint maxAllowed;
    uint pad;
};

kernel void prim_make_indirect_if_zero(device const uint *status [[buffer(0)]],
                                       device const uint *countPtr [[buffer(1)]],
                                       device uint *indArgs [[buffer(2)]],
                                       constant PrimIndIfZeroCfg &cfg [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (gid != 0u) return;
    bool ok = (status[0] == 0u);
    if (ok && cfg.checkCount && countPtr) {
        uint c = countPtr[0];
        ok = (c > 0u) && (c <= cfg.maxAllowed);
    }
    indArgs[0] = ok ? cfg.groups : 0u;
    indArgs[1] = 1u;
    indArgs[2] = 1u;
}

struct PrimIndStrCopyCfg {
    uint count;
    uint groups;
    uint hasCap;
    uint capBytes;
    uint hasDstData;
    uint hasDstLens;
    uint pad0;
    uint pad1;
};

kernel void prim_make_indirect_str_copy(device const uint *dictErr [[buffer(0)]],
                                        device const uint *gatherErr [[buffer(1)]],
                                        device const uint *dstOffs [[buffer(2)]],
                                        device uint *indArgs [[buffer(3)]],
                                        constant PrimIndStrCopyCfg &cfg [[buffer(4)]],
                                        uint gid [[thread_position_in_grid]]) {
    if (gid != 0u) return;
    bool ok = (!dictErr || dictErr[0] == 0u) && (gatherErr[0] == 0u);
    uint total = dstOffs[cfg.count];
    if (ok && cfg.hasDstData && total > 0u && cfg.hasCap && total > cfg.capBytes) ok = false;
    bool needWork = ok && ((cfg.hasDstData && total > 0u) || cfg.hasDstLens != 0u);
    indArgs[0] = needWork ? cfg.groups : 0u;
    indArgs[1] = 1u;
    indArgs[2] = 1u;
}

struct PrimIndJoinEmitCfg {
    uint lastIdx;
    uint probeGroups;
    uint outerGroups;
    uint checkDedup;
    ulong capLimit;
};

kernel void prim_make_indirect_join_emit(device const ulong *offsets [[buffer(0)]],
                                         device const ulong *counts [[buffer(1)]],
                                         device const uint *status [[buffer(2)]],
                                         device uint *indProbe [[buffer(3)]],
                                         device uint *indOuter [[buffer(4)]],
                                         constant PrimIndJoinEmitCfg &cfg [[buffer(5)]],
                                         uint gid [[thread_position_in_grid]]) {
    if (gid != 0u) return;
    ulong total = offsets[cfg.lastIdx] + counts[cfg.lastIdx];
    bool ok = (status[0] == 0u) && (!cfg.checkDedup || status[2] == 0u) &&
              (total > 0ul) && (total <= cfg.capLimit);
    indProbe[0] = ok ? cfg.probeGroups : 0u;
    indProbe[1] = 1u;
    indProbe[2] = 1u;
    if (indOuter) {
        indOuter[0] = ok ? cfg.outerGroups : 0u;
        indOuter[1] = 1u;
        indOuter[2] = 1u;
    }
}

kernel void prim_dict_codes(device const uint *codes [[buffer(0)]], device const ulong *valid [[buffer(1)]],
                            device const int *ids [[buffer(2)]], device int *outCodes [[buffer(3)]],
                            device atomic_uint *error [[buffer(4)]], constant PrimArgs &arg [[buffer(5)]],
                            uint row [[thread_position_in_grid]]) {
    uint index = arg.pass ? row : uint(ids[row]);
    bool ok = index < arg.rows;
    if (!ok && !arg.mode) atomic_store_explicit(error, 1u, memory_order_relaxed);
    ok = ok && prim_valid(valid, index);
    uint code = ok ? codes[index] : 0xffffffffu;
    outCodes[row] = int(code);
}

kernel void prim_select(device const uchar *flags [[buffer(0)]], device const ulong *valid [[buffer(1)]],
                        device uint *counts [[buffer(2)]], device uint *output [[buffer(3)]],
                        constant PrimArgs &arg [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                        uint localId [[thread_index_in_threadgroup]]) {
    uint rBase = tg * 1024u + localId * 4u;
    uint v4 = 0xfu;
    if (valid && rBase < arg.count) v4 = uint((valid[rBase >> 6] >> (rBase & 63u)) & 0xful);
    uint k0 = (rBase + 0u < arg.count) && (!flags || flags[rBase + 0u]) && ((v4 & 1u) != 0u);
    uint k1 = (rBase + 1u < arg.count) && (!flags || flags[rBase + 1u]) && ((v4 & 2u) != 0u);
    uint k2 = (rBase + 2u < arg.count) && (!flags || flags[rBase + 2u]) && ((v4 & 4u) != 0u);
    uint k3 = (rBase + 3u < arg.count) && (!flags || flags[rBase + 3u]) && ((v4 & 8u) != 0u);
    uint keep = k0 + k1 + k2 + k3;
    uint rank = simd_prefix_exclusive_sum(keep);
    uint total = simd_sum(keep);
    threadgroup uint sums[8];
    if ((localId & 31u) == 0u) sums[localId >> 5] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (localId < 32u) {
        uint wv = localId < 8u ? sums[localId] : 0u;
        uint wp = simd_prefix_exclusive_sum(wv);
        if (localId < 8u) sums[localId] = wp;
        if (localId == 7u && !arg.mode) counts[tg] = wp + wv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (arg.mode && keep) {
        uint dst = counts[tg] + sums[localId >> 5] + rank;
        if (k0) output[dst++] = rBase + 0u;
        if (k1) output[dst++] = rBase + 1u;
        if (k2) output[dst++] = rBase + 2u;
        if (k3) output[dst++] = rBase + 3u;
    }
}

inline ulong prim_add(ulong left, ulong right, uint type) {
    if (type == 9) return f64_add(SoftF64{left}, SoftF64{right}).bits;
    if (type == 8) return as_type<uint>(as_type<float>(uint(left)) + as_type<float>(uint(right)));
    return left + right;
}

kernel void prim_element(device const uchar *cond [[buffer(0)]], device const uchar *lhs [[buffer(1)]],
                         device const uchar *rhs [[buffer(2)]], device const ulong *lv [[buffer(3)]],
                         device const ulong *rv [[buffer(4)]], device uchar *dst [[buffer(5)]],
                         device uchar *flags [[buffer(6)]], constant PrimArgs &arg [[buffer(7)]],
                         uint row [[thread_position_in_grid]]) {
    if (arg.mode >= 4) {
        bool left = prim_valid(lv, row), right = prim_valid(rv, row);
        flags[row] = arg.mode == 4 ? left && right : arg.mode == 5 ? left || right : !left;
    } else if (arg.mode == 0 || arg.mode == 2) {
        bool left = arg.mode == 0 ? cond[row] != 0 : row < arg.rows;
        uint index = arg.mode == 2 && !left ? row - arg.rows : row;
        flags[row] = prim_valid(left ? lv : rv, index);
        device const uchar *src = left ? lhs : rhs;
        for (uint byte = 0; byte < arg.width; ++byte)
            dst[ulong(row) * arg.width + byte] = src[ulong(index) * arg.width + byte];
    } else {
        flags[row] = 1;
        ulong value = arg.mode == 1 ? arg.first + row * arg.step : arg.first;
        for (uint byte = 0; byte < arg.width; ++byte)
            dst[ulong(row) * arg.width + byte] = uchar((byte < 8 ? value : arg.step) >> (8 * (byte & 7)));
    }
}

kernel void prim_compress(device const uchar *chars [[buffer(0)]], device const uint *offsets [[buffer(1)]],
                          device const uint *lengths [[buffer(2)]], device const ulong *valid [[buffer(3)]],
                          device uchar *dst [[buffer(4)]], device atomic_uint *error [[buffer(5)]],
                          constant PrimArgs &arg [[buffer(6)]], uint row [[thread_position_in_grid]]) {
    ulong value = 0;
    if (prim_valid(valid, row)) {
        ulong start = offsets[row];
        ulong size = lengths ? ulong(lengths[row]) : ulong(offsets[row + 1]) - start;
        if (start > arg.first || size > arg.first - start)
            atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        else if (size > max(1u, arg.width - 1))
            atomic_fetch_or_explicit(error, 2u, memory_order_relaxed);
        else if (arg.width == 1) value = size ? 1u + chars[start] : 0u;
        else {
            value = size;
            for (uint byte = 0; byte < size; ++byte)
                value |= ulong(chars[start + byte]) << (8 * (arg.width - byte - 1));
        }
    }
    prim_store(dst, row, arg.width, value);
}

kernel void prim_link(device const uint *ids [[buffer(0)]], device atomic_uint *heads [[buffer(1)]],
                      device uint *links [[buffer(2)]], device atomic_uint *error [[buffer(3)]],
                      constant PrimArgs &arg [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    uint bin = ids[row];
    if (bin < arg.rows) links[row] = atomic_exchange_explicit(heads + bin, row, memory_order_relaxed);
    else if (arg.mode) atomic_store_explicit(error, 1u, memory_order_relaxed);
}

kernel void prim_bins(device const uint *heads [[buffer(0)]], device const uint *links [[buffer(1)]],
                      device const uchar *weights [[buffer(2)]], device const ulong *valid [[buffer(3)]],
                      device uchar *dst [[buffer(4)]], constant PrimArgs &arg [[buffer(5)]],
                      uint bin [[thread_position_in_grid]]) {
    ulong sum = 0;
    for (uint row = heads[bin]; row < arg.count; row = links[row]) {
        if (!prim_valid(valid, row)) continue;
        ulong value = arg.pass ? prim_load(weights, row, arg.pass) : 1ul;
        if (arg.mode) {
            if (value) { sum = 1; break; }
            continue;
        }
        if (arg.pass == 4 && arg.type == 3) value = ulong(long(as_type<int>(uint(value))));
        if (arg.pass == 4 && arg.type == 9) value = f64_from_f32(as_type<float>(uint(value))).bits;
        sum = prim_add(sum, value, arg.type);
    }
    prim_store(dst, bin, arg.width, sum);
}

kernel void prim_scan(device const uchar *source [[buffer(0)]], device const ulong *valid [[buffer(1)]],
                      device const uchar *heads [[buffer(2)]], device uchar *output [[buffer(3)]],
                      device ulong *blocks [[buffer(4)]], device uint *resets [[buffer(5)]],
                      constant PrimArgs &arg [[buffer(6)]], uint row [[thread_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ulong sums[256];
    threadgroup uint starts[256];
    bool activeRow = row < arg.count;
    ulong orig = activeRow && prim_valid(valid, row) ? prim_load(source, row, arg.width) : 0ul;
    if (!heads && arg.type < 8) {
        if (tid < 8u) sums[tid] = 0ul;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lane = tid & 31u;
        ulong s = orig;
        if (arg.width == 4) {
            s = ulong(simd_prefix_inclusive_sum(uint(orig)));
        } else {
            for (ushort d = 1; d < 32; d <<= 1) {
                ulong up = as_type<ulong>(simd_shuffle_up(as_type<uint2>(s), d));
                if (lane >= d) s += up;
            }
        }
        if (lane == 31u) sums[tid >> 5] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            ulong w = tid < 8u ? sums[tid] : 0ul;
            ulong wp = w;
            for (ushort d = 1; d < 8; d <<= 1) {
                ulong up = as_type<ulong>(simd_shuffle_up(as_type<uint2>(wp), d));
                if (lane >= d) wp += up;
            }
            if (tid < 8u) sums[tid] = wp - w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong inc = s + sums[tid >> 5];
        if (tid == 255u) {
            blocks[row >> 8] = inc;
            resets[row >> 8] = 256u;
        }
        if (activeRow) {
            ulong outVal = arg.mode ? (inc - orig) : inc;
            prim_store(output, row, arg.width, outVal);
        }
        return;
    }
    bool head = activeRow && heads && heads[row];
    ulong value = orig;
    uint start = head ? tid + 1 : 0;
    sums[tid] = value;
    starts[tid] = start;
    for (uint stride = 1; stride < 256; stride <<= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= stride && !start) {
            value = prim_add(sums[tid - stride], value, arg.type);
            start = starts[tid - stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sums[tid] = value;
        starts[tid] = start;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 255) {
        blocks[row >> 8] = value;
        resets[row >> 8] = 256;
        for (uint pos = 0; pos < 256; ++pos) {
            if (starts[pos]) { resets[row >> 8] = pos; break; }
        }
    }
    if (activeRow) {
        if (arg.mode) value = head || !tid ? 0 : sums[tid - 1];
        prim_store(output, row, arg.width, value);
    }
}

kernel void prim_carry_scan(device ulong *blocks [[buffer(0)]], device const uint *resets [[buffer(1)]],
                            device ulong *parentVals [[buffer(2)]], device uint *parentResets [[buffer(3)]],
                            constant PrimArgs &arg [[buffer(4)]], uint gid [[thread_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup ulong sums[256];
    threadgroup uint flags[256];
    bool active = gid < arg.rows;
    ulong val = active ? blocks[gid] : 0ul;
    uint hasReset = (active && resets[gid] < 256u) ? 1u : 0u;
    sums[tid] = val;
    flags[tid] = hasReset;
    for (uint stride = 1; stride < 256; stride <<= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= stride && !hasReset) {
            val = prim_add(sums[tid - stride], val, arg.type);
            hasReset = flags[tid - stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sums[tid] = val;
        flags[tid] = hasReset;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 255u) {
        if (parentVals) parentVals[tg] = val;
        if (parentResets) {
            uint firstR = 256u;
            for (uint p = 0; p < 256u; ++p) {
                if (flags[p]) { firstR = p; break; }
            }
            parentResets[tg] = firstR;
        }
    }
    if (active) blocks[gid] = (tid == 0u) ? 0ul : sums[tid - 1u];
}

kernel void prim_carry_apply(device ulong *blocks [[buffer(0)]], device const ulong *parentVals [[buffer(1)]],
                             device const uint *parentResets [[buffer(2)]], constant PrimArgs &arg [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= 256u && gid < arg.rows && (gid & 255u) <= parentResets[gid >> 8]) {
        blocks[gid] = prim_add(parentVals[gid >> 8], blocks[gid], arg.type);
    }
}

kernel void prim_apply(device uchar *output [[buffer(0)]], device const ulong *blocks [[buffer(1)]],
                       device const uint *resets [[buffer(2)]], constant PrimArgs &arg [[buffer(3)]],
                       uint row [[thread_position_in_grid]]) {
    if (row >= 256 && (row & 255) < resets[row >> 8])
        prim_store(output, row, arg.width, prim_add(blocks[row >> 8], prim_load(output, row, arg.width), arg.type));
}

inline uint prim_digit(device const uchar *keys, device const ulong *valid, uint index, PrimArgs arg) {
    bool ok = prim_valid(valid, index);
    if (arg.pass == arg.width) return uint(ok) ^ ((arg.mode >> 1) & 1);
    if (!ok) return 0;
    uint digit = keys[ulong(index) * arg.width + arg.pass];
    if (arg.width <= 8) {
        ulong key = prim_order(prim_load(keys, index, arg.width), arg.type, arg.width);
        digit = uint(key >> (8 * arg.pass)) & 255;
    } else if (arg.pass == 15) digit ^= 128;
    return (arg.mode & 1) ? 255 - digit : digit;
}

kernel void prim_radix_small(device const uchar *keys [[buffer(0)]], device const ulong *valid [[buffer(1)]],
                             device uint *outIds [[buffer(2)]], constant PrimArgs &arg [[buffer(3)]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint ids[2][2048];
    threadgroup ushort counts[16][256];
    threadgroup uint totals[16];
    threadgroup uint wbuf[8];
    uint n = arg.count;
    uint chunk = (n + 255u) >> 8;
    uint begin = tid * chunk;
    uint end = min(n, begin + chunk);
    for (uint i = begin; i < end; ++i) ids[0][i] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = 0;
    uint totalPasses = (arg.width * 2u) + (valid != nullptr ? 1u : 0u);
    for (uint p = 0; p < totalPasses; ++p) {
        bool nullPass = (p == arg.width * 2u);
        uint byteIdx = p >> 1;
        uint nibbleShift = (p & 1u) << 2;
        ushort localC[16];
        for (uint d = 0; d < 16u; ++d) localC[d] = 0;
        for (uint i = begin; i < end; ++i) {
            uint row = ids[cur][i];
            uint d;
            if (nullPass) {
                d = uint(prim_valid(valid, row)) ^ ((arg.mode >> 1) & 1u);
            } else {
                PrimArgs pa = arg;
                pa.pass = byteIdx;
                d = (prim_digit(keys, valid, row, pa) >> nibbleShift) & 15u;
            }
            ++localC[d];
        }
        for (uint d = 0; d < 16u; ++d) counts[d][tid] = localC[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 0; d < 16u; ++d) {
            uint v = uint(counts[d][tid]);
            uint s = simd_prefix_exclusive_sum(v);
            uint wsum = simd_sum(v);
            if ((tid & 31u) == 0u) wbuf[tid >> 5] = wsum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 32u) {
                uint wv = tid < 8u ? wbuf[tid] : 0u;
                uint wp = simd_prefix_exclusive_sum(wv);
                if (tid < 8u) wbuf[tid] = wp;
                if (tid == 7u) totals[d] = wp + wv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            counts[d][tid] = ushort(s + wbuf[tid >> 5]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < 32u) {
            uint tv = tid < 16u ? totals[tid] : 0u;
            uint tp = simd_prefix_exclusive_sum(tv);
            if (tid < 16u) totals[tid] = tp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ushort off[16];
        for (uint d = 0; d < 16u; ++d) off[d] = ushort(totals[d] + uint(counts[d][tid]));
        for (uint i = begin; i < end; ++i) {
            uint row = ids[cur][i];
            uint d;
            if (nullPass) {
                d = uint(prim_valid(valid, row)) ^ ((arg.mode >> 1) & 1u);
            } else {
                PrimArgs pa = arg;
                pa.pass = byteIdx;
                d = (prim_digit(keys, valid, row, pa) >> nibbleShift) & 15u;
            }
            ids[1u - cur][off[d]++] = row;
        }
        cur = 1u - cur;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = begin; i < end; ++i) outIds[i] = ids[cur][i];
}

kernel void prim_radix_hist(device const uchar *keys [[buffer(0)]], device const ulong *valid [[buffer(1)]],
                            device const uint *ids [[buffer(2)]], device uint *hist [[buffer(3)]],
                            constant PrimArgs &arg [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint localHist[256];
    atomic_store_explicit(localHist + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = tg * 1024u;
    for (uint sub = 0; sub < 4u; ++sub) {
        uint row = base + sub * 256u + tid;
        if (row < arg.count) {
            uint index = (arg.mode & 8u) ? row : ids[row];
            uint digit = prim_digit(keys, valid, index, arg);
            atomic_fetch_add_explicit(localHist + digit, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hist[tid * arg.rows + tg] = atomic_load_explicit(localHist + tid, memory_order_relaxed);
}

kernel void prim_radix_scan_tiles(device uint *hist [[buffer(0)]], device uint *digitTotals [[buffer(1)]],
                                  constant PrimArgs &arg [[buffer(2)]], uint digit [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    uint numTiles = arg.rows;
    uint start = digit * numTiles;
    uint chunk = (numTiles + 255u) >> 8;
    uint lo = tid * chunk;
    uint hi = min(numTiles, lo + chunk);
    uint sum = 0;
    for (uint t = lo; t < hi; ++t) sum += hist[start + t];
    uint s = simd_prefix_exclusive_sum(sum);
    uint wsum = simd_sum(sum);
    threadgroup uint wbuf[8];
    if ((tid & 31u) == 0u) wbuf[tid >> 5] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        uint wv = tid < 8u ? wbuf[tid] : 0u;
        uint wp = simd_prefix_exclusive_sum(wv);
        if (tid < 8u) wbuf[tid] = wp;
        if (tid == 7u) digitTotals[digit] = wp + wv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint acc = s + wbuf[tid >> 5];
    for (uint t = lo; t < hi; ++t) {
        uint c = hist[start + t];
        hist[start + t] = acc;
        acc += c;
    }
}

kernel void prim_radix_digit_base(device uint *digitTotals [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    uint v = digitTotals[tid];
    uint s = simd_prefix_exclusive_sum(v);
    uint wsum = simd_sum(v);
    threadgroup uint wbuf[8];
    if ((tid & 31u) == 0u) wbuf[tid >> 5] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        uint wv = tid < 8u ? wbuf[tid] : 0u;
        uint wp = simd_prefix_exclusive_sum(wv);
        if (tid < 8u) wbuf[tid] = wp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    digitTotals[tid] = s + wbuf[tid >> 5];
}

kernel void prim_radix_scatter(device const uchar *keys [[buffer(0)]], device const ulong *valid [[buffer(1)]],
                               device const uint *ids [[buffer(2)]], device uint *outIds [[buffer(3)]],
                               device const uint *hist [[buffer(4)]], device const uint *digitBase [[buffer(5)]],
                               constant PrimArgs &arg [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint votes[2048];
    threadgroup uint running[256];
    running[tid] = digitBase[tid] + hist[tid * arg.rows + tg];
    uint base = tg * 1024u;
    uint bit = 1u << (tid & 31u);
    uint warp = tid >> 5;
    for (uint sub = 0; sub < 4u; ++sub) {
        for (uint slot = tid; slot < 2048u; slot += 256u)
            atomic_store_explicit(votes + slot, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint row = base + sub * 256u + tid;
        bool active = row < arg.count;
        uint index = active ? ((arg.mode & 8u) ? row : ids[row]) : 0u;
        uint digit = active ? prim_digit(keys, valid, index, arg) : 0u;
        if (active) atomic_fetch_or_explicit(votes + digit * 8u + warp, bit, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            uint rank = 0;
            for (uint slot = 0; slot <= warp; ++slot) {
                uint bits = atomic_load_explicit(votes + digit * 8u + slot, memory_order_relaxed);
                rank += popcount(slot == warp ? (bits & (bit - 1u)) : bits);
            }
            outIds[running[digit] + rank] = index;
        }
        uint subCnt = 0;
        for (uint slot = 0; slot < 8u; ++slot)
            subCnt += popcount(atomic_load_explicit(votes + tid * 8u + slot, memory_order_relaxed));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        running[tid] += subCnt;
    }
}

kernel void prim_payload(device const uint *ids [[buffer(0)]], device const uint *values [[buffer(1)]],
                         device uint *output [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    output[row] = values ? values[ids[row]] : ids[row];
}

kernel void prim_compose(device const int *base [[buffer(0)]], device const int *ids [[buffer(1)]],
                         device int *output [[buffer(2)]], device atomic_uint *error [[buffer(3)]],
                         constant PrimArgs &arg [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    int index = ids[row];
    if (index < 0 && arg.mode) output[row] = -1;
    else if (uint(index) >= arg.rows) atomic_store_explicit(error, 1u, memory_order_relaxed);
    else output[row] = base ? base[index] : index;
}

kernel void prim_spans(device const uint *starts [[buffer(0)]], device const uint *offsets [[buffer(1)]],
                       device const uint *lengths [[buffer(2)]], device uint *output [[buffer(3)]],
                       uint row [[thread_position_in_grid]]) {
    for (uint pos = 0; pos < lengths[row]; ++pos) output[offsets[row] + pos] = starts[row] + pos;
}

kernel void prim_search(device const uchar *keys [[buffer(0)]], device const uchar *needles [[buffer(1)]],
                        device uint *output [[buffer(2)]], constant PrimArgs &arg [[buffer(3)]],
                        uint row [[thread_position_in_grid]]) {
    ulong key = arg.pass ? row : prim_order(prim_load(needles, row, arg.width), arg.type, arg.width);
    uint low = 0, high = arg.rows;
    while (low < high) {
        uint mid = low + (high - low) / 2;
        ulong candidate = prim_order(prim_load(keys, mid, arg.width), arg.type, arg.width);
        bool advance = arg.mode ? candidate <= key : candidate < key;
        low = advance ? mid + 1 : low;
        high = advance ? high : mid;
    }
    output[row] = low;
}

kernel void prim_heads(device const uchar *keys [[buffer(0)]], device const ulong *valid [[buffer(1)]],
                       device uchar *heads [[buffer(2)]], constant PrimArgs &arg [[buffer(3)]],
                       uint row [[thread_position_in_grid]]) {
    bool ok = prim_valid(valid, row);
    heads[row] = !row || ok != prim_valid(valid, row - 1) ||
        (ok && prim_order(prim_load(keys, row, arg.width), arg.type, arg.width) !=
               prim_order(prim_load(keys, row - 1, arg.width), arg.type, arg.width));
}

kernel void prim_lengths(device const uint *ids [[buffer(0)]], device uint *lengths [[buffer(1)]],
                         uint row [[thread_position_in_grid]]) {
    lengths[row] = ids[row + 1] - ids[row];
}

kernel void prim_reduce(device const uint *ids [[buffer(0)]], device const uchar *values [[buffer(1)]],
                        device const ulong *valid [[buffer(2)]], device uchar *output [[buffer(3)]],
                        device uchar *flags [[buffer(4)]], constant PrimArgs &arg [[buffer(5)]],
                        uint group [[thread_position_in_grid]]) {
    ulong sum = 0, high = 0;
    bool seen = false;
    for (uint row = ids[group]; row < ids[group + 1]; ++row) {
        if (!prim_valid(valid, row)) continue;
        ulong value = arg.mode ? prim_load(values, row, arg.width) : 1;
        if (arg.mode == 2 || arg.mode == 3) {
            ulong key = prim_order(value, arg.type, arg.width);
            ulong best = prim_order(sum, arg.type, arg.width);
            if (!seen || (arg.mode == 2 ? key < best : key > best)) sum = value;
            if ((arg.type == 8 || arg.type == 9) && key == (1ul << (8 * arg.width - 1))) sum = 0;
        } else {
            if (arg.mode && arg.type < 4) {
                uint shift = 64 - arg.width * 8;
                value = ulong(long(value << shift) >> shift);
                high -= value >> 63;
            }
            if (arg.mode && arg.type == 8 && arg.pass == 8)
                value = f64_from_f32(as_type<float>(uint(value))).bits;
            sum = prim_add(sum, value, uint(arg.first));
            high += ulong(sum < value);
        }
        seen = true;
    }
    flags[group] = seen || !arg.mode;
    if (arg.pass == 16) {
        prim_store(output, 2 * group, 8, sum);
        prim_store(output, 2 * group + 1, 8, high);
    } else prim_store(output, group, arg.pass, sum);
}

kernel void prim_radix_diff_mask(device const uchar *keys [[buffer(0)]],
                                 device const ulong *valid [[buffer(1)]],
                                 device atomic_uint *diffOut [[buffer(2)]],
                                 constant PrimArgs &arg [[buffer(3)]],
                                 uint bid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint numGroups [[threadgroups_per_grid]]) {
    threadgroup ulong sOr[256];
    ulong k0 = prim_valid(valid, 0u) ? prim_order(prim_load(keys, 0u, arg.width), arg.type, arg.width) : 0ul;
    ulong acc = 0ul;
    uint stride = numGroups * 256u;
    for (uint row = bid * 256u + tid; row < arg.count; row += stride) {
        ulong kr = prim_valid(valid, row) ? prim_order(prim_load(keys, row, arg.width), arg.type, arg.width) : 0ul;
        acc |= (kr ^ k0);
    }
    sOr[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) sOr[tid] |= sOr[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u && sOr[0] != 0ul) {
        atomic_fetch_or_explicit(&diffOut[0], uint(sOr[0]), memory_order_relaxed);
        atomic_fetch_or_explicit(&diffOut[1], uint(sOr[0] >> 32u), memory_order_relaxed);
    }
}

kernel void prim_iota(device uint *out [[buffer(0)]], uint row [[thread_position_in_grid]]) {
    out[row] = row;
}
