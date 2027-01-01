struct AggArgs {
    uint rows, groups, slots, flags;
    uint dtype, op, outputType, workers;
};

inline bool agg_bit(device const uint* bits, uint row) {
    return ((bits[row >> 5] >> (row & 31u)) & 1u) != 0;
}

kernel void agg_filter_words(device const uchar* values [[buffer(0)]], device const ulong* valid [[buffer(1)]],
                             device const ulong* prior [[buffer(2)]], device ulong* output [[buffer(3)]],
                             constant uint2& config [[buffer(4)]], uint word [[thread_position_in_grid]]) {
    ulong bits = 0;
    for (uint bit = 0; bit < 64 && word * 64 + bit < config.x; ++bit)
        bits |= ulong(values[word * 64 + bit] != 0) << bit;
    output[word] = bits & valid[word] & (config.y ? prior[word] : ~0ul);
}

inline MetalI128 agg_load(device const uchar* data, uint type, uint row) {
    switch (type) {
        case 0: return i128_from_i64(((device const char*)data)[row]);
        case 1: return i128_from_i64(((device const short*)data)[row]);
        case 2: return i128_from_i64(((device const int*)data)[row]);
        case 3: return i128_from_i64(((device const long*)data)[row]);
        case 5: return i128_from_u64(((device const ushort*)data)[row]);
        case 6: return i128_from_u64(((device const uint*)data)[row]);
        case 7: case 9: return i128_from_u64(((device const ulong*)data)[row]);
        case 8: return i128_from_u64(f64_from_f32(((device const float*)data)[row]).bits);
        case 12: return ((device const MetalI128*)data)[row];
        default: return i128_from_u64(data[row]);
    }
}

inline long agg_load_i64(device const uchar* data, uint type, uint row) {
    switch (type) {
        case 0: return long(((device const char*)data)[row]);
        case 1: return long(((device const short*)data)[row]);
        case 2: return long(((device const int*)data)[row]);
        case 3: return ((device const long*)data)[row];
        case 5: return long(((device const ushort*)data)[row]);
        case 6: return long(((device const uint*)data)[row]);
        case 7: return as_type<long>(((device const ulong*)data)[row]);
        default: return long(data[row]);
    }
}

inline uint agg_ord_u32(device const uchar* data, uint type, uint row) {
    switch (type) {
        case 0: return uint(int(((device const char*)data)[row]) + 128);
        case 1: return uint(int(((device const short*)data)[row]) + 32768);
        case 2: return as_type<uint>(((device const int*)data)[row]) ^ 0x80000000u;
        case 5: return uint(((device const ushort*)data)[row]);
        case 6: return ((device const uint*)data)[row];
        default: return uint(data[row]);
    }
}

inline MetalI128 agg_unord_u32(uint ord, uint type) {
    switch (type) {
        case 0: return i128_from_i64(long(int(ord) - 128));
        case 1: return i128_from_i64(long(int(ord) - 32768));
        case 2: return i128_from_i64(long(as_type<int>(ord ^ 0x80000000u)));
        default: return i128_from_u64(ulong(ord));
    }
}

inline ulong agg_ord_u64(device const uchar* data, uint type, uint row) {
    switch (type) {
        case 3: return ((device const ulong*)data)[row] ^ 0x8000000000000000ul;
        case 7: return ((device const ulong*)data)[row];
        case 8: return F64ToOrderedU64(f64_from_f32(((device const float*)data)[row]).bits);
        case 9: return F64ToOrderedU64(((device const ulong*)data)[row]);
        default: return ulong(agg_ord_u32(data, type, row));
    }
}

inline MetalI128 agg_unord_u64(ulong ord, uint type) {
    switch (type) {
        case 3: return i128_from_i64(as_type<long>(ord ^ 0x8000000000000000ul));
        case 7: return i128_from_u64(ord);
        case 8:
        case 9: {
            ulong bits = (ord & 0x8000000000000000ul) ? (ord ^ 0x8000000000000000ul) : (~ord);
            return i128_from_u64(bits);
        }
        default: return agg_unord_u32(uint(ord), type);
    }
}

inline SoftF64 agg_double(MetalI128 value) {
    MetalI128 mag = i128_magnitude(value);
    SoftF64 result = f64_from_u64(mag.lo);
    if (mag.hi != 0) {
        int shift = sf64_msb(ulong(mag.hi)) + 9;
        ulong sig = shift < 64 ? (ulong(mag.hi) << (64 - shift)) | sf64_jam(mag.lo, shift)
                               : sf64_jam(ulong(mag.hi), shift - 64) | ulong(mag.lo != 0);
        result = sf64_pack(0ul, shift + 55, sig);
    }
    if (value.hi < 0) result.bits |= sf64_sign;
    return result;
}

inline uint agg_mix(uint word) {
    word = (word ^ (word >> 16)) * 0x7feb352du;
    word = (word ^ (word >> 15)) * 0x846ca68bu;
    return word ^ (word >> 16);
}

inline MetalI128 agg_key(device const uchar* data, uint type, uint row, bool valid) {
    if (!valid) return MetalI128{0ul, 0l};
    MetalI128 key = agg_load(data, type, row);
    if (type == 8 || type == 9) key.lo = F64ToOrderedU64(key.lo);
    return key;
}

kernel void agg_classify(device const uchar* data [[buffer(0)]],
                         device const uint* validity [[buffer(1)]],
                         device const uint* filter [[buffer(2)]],
                         device const uint* previous [[buffer(3)]],
                         device atomic_uint* owners [[buffer(4)]],
                         device uint* labels [[buffer(5)]],
                         device const uint* offs [[buffer(6)]], device const uint* lens [[buffer(7)]],
                         device const uint* order [[buffer(8)]], device const uint* starts [[buffer(9)]],
                         constant AggArgs& args [[buffer(10)]], uint tid [[thread_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_threadgroup]]) {
    threadgroup atomic_uint cache[128];
    threadgroup uint resolved[128];
    bool useCache = (args.flags & 16u) != 0;
    bool compactTry = (args.flags & 128u) != 0;
    if (useCache) {
        for (uint bin = lane; bin < 128; bin += width) atomic_store_explicit(cache + bin, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (compactTry && atomic_load_explicit(owners + args.slots, memory_order_relaxed)) return;
    uint row = (args.flags & 64u) ? order[tid] : tid;
    bool included = !(args.flags & 2u) || agg_bit(filter, row);
    bool valid = included && (!(args.flags & 1u) || agg_bit(validity, row));
    bool text = args.dtype == 11;
    MetalI128 key = agg_key(data, args.dtype, row, valid && !text);
    uint length = 0;
    if (valid && text) {
        length = lens ? lens[row] : offs[row + 1] - offs[row];
        uint digest = 2166136261u;
        for (uint pos = 0; pos < length; ++pos) digest = (digest ^ data[offs[row] + pos]) * 16777619u;
        key.lo = ulong(digest) | (ulong(length) << 32);
    }
    if (args.flags & 8u) {
        labels[row] = included ? (valid ? uint(uchar(key.lo)) : 256u) : 0xffffffffu;
        return;
    }
    uint prior = (args.flags & 4u) ? previous[row] : 0u;
    uint hash = agg_mix(uint(key.lo) ^ agg_mix(uint(key.lo >> 32)) ^ agg_mix(prior + 37u));
    hash ^= agg_mix(uint(key.hi) ^ agg_mix(uint(ulong(key.hi) >> 32)) ^ uint(valid));
    if (args.flags & 32u) {
        uint digit = hash & (args.slots - 1);
        atomic_fetch_add_explicit(owners + digit, 1u, memory_order_relaxed);
        labels[row] = digit;
        return;
    }
    uint base = 0, span = args.slots;
    if (args.flags & 64u) {
        uint digit = hash & (args.workers - 1);
        base = starts[digit] * 2u;
        span = starts[digit + 1] * 2u - base;
        hash = agg_mix(hash);
    }
    uint bin = hash & 127u;
    uint slot = base + ((args.flags & 64u) ? hash % span : hash & (span - 1));
    uint maxProbe = compactTry ? min(span, 64u) : (span + uint(useCache));
    bool cached = false, follower = false, found = !included;
    for (uint probe = 0; included && probe < maxProbe; ++probe) {
        uint owner = 0;
        bool localProbe = useCache && probe == 0;
        if (localProbe) {
            while (!atomic_compare_exchange_weak_explicit(cache + bin, &owner, row + 1,
                                                         memory_order_relaxed, memory_order_relaxed) && owner == 0) {}
            if (owner == 0) {
                cached = true;
                continue;
            }
        } else {
            while (!atomic_compare_exchange_weak_explicit(owners + slot, &owner, row + 1,
                                                         memory_order_relaxed, memory_order_relaxed) && owner == 0) {}
            if (owner == 0) { found = true; break; }
        }
        uint other = owner - 1;
        follower = localProbe;
        if (!(args.flags & 4u) || previous[other] == prior) {
            bool present = !(args.flags & 1u) || agg_bit(validity, other);
            if (present == valid) {
                if (!valid) { found = true; break; }
                if (text) {
                    uint otherLength = lens ? lens[other] : offs[other + 1] - offs[other];
                    if (length == otherLength) {
                        uint pos = 0;
                        while (pos < length && data[offs[row] + pos] == data[offs[other] + pos]) ++pos;
                        if (pos == length) { found = true; break; }
                    }
                } else if (i128_cmp(key, agg_key(data, args.dtype, other, true)) == 0) { found = true; break; }
            }
        }
        follower = false;
        if (localProbe) atomic_store_explicit(owners + args.slots, 1u, memory_order_relaxed);
        else if (++slot == base + span) slot = base;
    }
    if (compactTry && included && !found) {
        atomic_store_explicit(owners + args.slots, 1u, memory_order_relaxed);
        return;
    }
    if (useCache) {
        if (cached) resolved[bin] = slot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (follower) slot = resolved[bin];
    }
    labels[row] = included ? slot : 0xffffffffu;
}

kernel void agg_histogram(device const uint* labels [[buffer(0)]],
                          device atomic_uint* counts [[buffer(1)]],
                          constant AggArgs& args [[buffer(2)]], uint row [[thread_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint bins[260];
    if (args.slots == 257) {
        for (uint bin = lane; bin < 257; bin += 256) atomic_store_explicit(bins + bin, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row < args.rows && labels[row] < 257) atomic_fetch_add_explicit(bins + labels[row], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint bin = lane; bin < 257; bin += 256) {
            uint count = atomic_load_explicit(bins + bin, memory_order_relaxed);
            if (count) atomic_fetch_add_explicit(counts + bin, count, memory_order_relaxed);
        }
    } else if (row < args.rows && labels[row] < args.slots) {
        atomic_fetch_add_explicit(counts + labels[row], 1u, memory_order_relaxed);
    }
}

kernel void agg_ranges(device const uint* offsets [[buffer(0)]], device uint2* ranges [[buffer(1)]],
                       device atomic_uint* total [[buffer(2)]], constant AggArgs& args [[buffer(3)]],
                       uint slot [[thread_position_in_grid]]) {
    uint begin = offsets[slot], end = offsets[slot + 1];
    if (begin == end) return;
    uint group = atomic_fetch_add_explicit(total, 1u, memory_order_relaxed);
    if (group < args.groups) ranges[group] = uint2(begin, end);
}

kernel void agg_scatter(device const uint* labels [[buffer(0)]], device atomic_uint* offsets [[buffer(1)]],
                        device uint* indices [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    uint slot = labels[row];
    if (slot != 0xffffffffu) indices[atomic_fetch_add_explicit(offsets + slot, 1u, memory_order_relaxed)] = row;
}

kernel void agg_sorted_ranges(device const uint* ends [[buffer(0)]], device uint2* ranges [[buffer(1)]],
                              uint group [[thread_position_in_grid]]) {
    ranges[group] = uint2(group ? ends[group - 1] : 0u, ends[group]);
}

kernel void agg_reps(device const uint2* ranges [[buffer(0)]], device const uint* indices [[buffer(1)]],
                     device uint* reps [[buffer(2)]], constant uint& findMin [[buffer(3)]],
                     uint group [[thread_position_in_grid]]) {
    uint2 b = ranges[group];
    uint best = indices[b.x];
    if (findMin) {
        for (uint pos = b.x + 1u; pos < b.y; ++pos) best = min(best, indices[pos]);
    }
    reps[group] = best;
}

struct AggState { MetalI128 value; uint count; uint overflow; };

struct ResidentArgs { long literal; uint rows, dtype, flags, kind, transform, pad; };

inline bool resident_test(long value, bool valid, uint op, long literal) {
    if (op == 6) return !valid;
    if (!valid) return false;
    switch (op) {
        case 0: return value == literal;
        case 1: return value != literal;
        case 2: return value < literal;
        case 3: return value <= literal;
        case 4: return value > literal;
        case 5: return value >= literal;
        default: return op == 7;
    }
}

inline long resident_transform(long value, uint op, long literal) {
    if (!op) return value;
    if (op >= 6) {
        const uint predicates[6] = {1, 0, 4, 5, 2, 3};
        return long(resident_test(value, true, predicates[op - 6], literal));
    }
    if (op <= 2) {
        long micros = value % 86400000000l;
        if (micros < 0) micros += 86400000000l;
        return op == 1 ? micros / 3600000000l : micros / 60000000l % 60;
    }
    long days = value + 719468;
    long era = (days >= 0 ? days : days - 146096) / 146097;
    uint day = uint(days - era * 146097);
    uint year = (day - day / 1460 + day / 36524 - day / 146096) / 365;
    day -= 365 * year + year / 4 - year / 100;
    uint march = (5 * day + 2) / 153;
    if (op == 3) return day - (153 * march + 2) / 5 + 1;
    if (op == 4) return march < 10 ? march + 3 : march - 9;
    return era * 400 + long(year) + long(march >= 10);
}

kernel void agg_res_filter(device const uchar* data [[buffer(0)]], device const uint* bits [[buffer(1)]],
                           device uint* mask [[buffer(2)]], constant ResidentArgs& args [[buffer(3)]],
                           uint word [[thread_position_in_grid]]) {
    uint keep = mask[word];
    for (uint bit = 0; bit < 32 && word * 32 + bit < args.rows; ++bit) {
        uint row = word * 32 + bit;
        bool valid = !(args.flags & 1u) || agg_bit(bits, row);
        long value = valid ? agg_load_i64(data, args.dtype, row) : 0l;
        if (!resident_test(value, valid, args.kind, args.literal)) keep &= ~(1u << bit);
    }
    mask[word] = keep;
}

kernel void agg_res_key(device const uchar* data [[buffer(0)]], device const uint* bits [[buffer(1)]],
                        device long* output [[buffer(2)]], constant ResidentArgs& args [[buffer(3)]],
                        uint row [[thread_position_in_grid]]) {
    bool valid = !(args.flags & 1u) || agg_bit(bits, row);
    output[row] = valid ? resident_transform(agg_load_i64(data, args.dtype, row), args.transform, args.literal) : 0l;
}

kernel void agg_res_reduce(device const uchar* data [[buffer(0)]], device const uint* bits [[buffer(1)]],
                           device const uint* mask [[buffer(2)]], device const uint* indices [[buffer(3)]],
                           device const uint2* ranges [[buffer(4)]], device uint* owners [[buffer(5)]],
                           device AggState* output [[buffer(6)]], constant ResidentArgs& args [[buffer(7)]],
                           uint group [[thread_position_in_grid]]) {
    uint2 bounds = (args.flags & 8u) ? ranges[group] : uint2(0u, args.rows);
    AggState state = {{0ul, 0l}, 0u, 0u};
    for (uint pos = bounds.x; pos < bounds.y; ++pos) {
        uint row = (args.flags & 8u) ? indices[pos] : pos;
        if ((args.flags & 4u) && !agg_bit(mask, row)) continue;
        bool valid = !(args.flags & 1u) || agg_bit(bits, row);
        if (args.kind == 0 || args.kind == 1) { state.count += uint(valid); continue; }
        if (!valid && args.kind != 6) continue;
        long value = valid ? agg_load_i64(data, args.dtype, row) : 0l;
        if (args.kind == 6) {
            state.value.lo += ulong(resident_test(value, valid, args.transform, args.literal));
        } else if (args.kind == 7) {
            uint slots = 2 * (bounds.y - bounds.x);
            uint slot = agg_mix(uint(value) ^ agg_mix(uint(ulong(value) >> 32))) % slots;
            uint base = 2 * bounds.x;
            while (owners[base + slot] != 0) {
                uint other = owners[base + slot] - 1;
                if (agg_load_i64(data, args.dtype, other) == value) break;
                slot = (slot + 1) % slots;
            }
            if (owners[base + slot]) continue;
            owners[base + slot] = row + 1;
        } else if (args.kind <= 3) {
            ulong prev = state.value.lo;
            state.value.lo += ulong(value);
            state.value.hi += (value < 0 ? -1l : 0l) + long(state.value.lo < prev);
        } else {
            value = resident_transform(value, args.transform, args.literal);
            if (!state.count || (args.kind == 4 ? value < long(state.value.lo) : value > long(state.value.lo)))
                state.value = i128_from_i64(value);
        }
        ++state.count;
    }
    if (args.kind <= 1 || args.kind == 7) state.value.lo = state.count;
    output[group] = state;
}

kernel void agg_res_reduce_a0(device const uchar* data [[buffer(0)]], device const uint* bits [[buffer(1)]],
                              device const uint* mask [[buffer(2)]], device AggState* partials [[buffer(3)]],
                              constant ResidentArgs& args [[buffer(4)]], uint gid [[thread_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
                              uint gridSize [[threads_per_grid]]) {
    threadgroup AggState tree[256];
    ulong lo = 0ul;
    long hi = 0l;
    uint cnt = 0u;
    long ext = 0l;
    for (uint row = gid; row < args.rows; row += gridSize) {
        if ((args.flags & 4u) && !agg_bit(mask, row)) continue;
        bool valid = !(args.flags & 1u) || agg_bit(bits, row);
        if (args.kind <= 1) { cnt += uint(valid); continue; }
        if (!valid && args.kind != 6) continue;
        long value = valid ? agg_load_i64(data, args.dtype, row) : 0l;
        if (args.kind == 6) {
            lo += ulong(resident_test(value, valid, args.transform, args.literal));
        } else if (args.kind <= 3) {
            ulong prev = lo;
            lo += ulong(value);
            hi += (value < 0 ? -1l : 0l) + long(lo < prev);
        } else {
            value = resident_transform(value, args.transform, args.literal);
            if (!cnt || (args.kind == 4 ? value < ext : value > ext)) ext = value;
        }
        ++cnt;
    }
    AggState st = {{(args.kind == 4 || args.kind == 5) ? ulong(ext) : lo,
                    (args.kind == 4 || args.kind == 5) ? (ext < 0 ? -1l : 0l) : hi}, cnt, 0u};
    tree[tid] = st;
    for (uint step = 128u; step; step >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < step) {
            AggState rhs = tree[tid + step];
            if (rhs.count) {
                if (!st.count) {
                    st = rhs;
                } else if (args.kind == 4 || args.kind == 5) {
                    long a = long(st.value.lo), b = long(rhs.value.lo);
                    if (args.kind == 4 ? b < a : b > a) st.value = rhs.value;
                    st.count += rhs.count;
                } else {
                    ulong prev = st.value.lo;
                    st.value.lo += rhs.value.lo;
                    st.value.hi += rhs.value.hi + long(st.value.lo < prev);
                    st.count += rhs.count;
                }
            }
            tree[tid] = st;
        }
    }
    if (tid == 0u) {
        if (args.kind <= 1) st.value = i128_from_u64(st.count);
        partials[tg] = st;
    }
}

inline void agg_merge(thread AggState& acc, AggState rhs, constant AggArgs& args) {
    if (!rhs.count) return;
    bool fp = args.dtype == 8 || args.dtype == 9;
    if (!acc.count) {
        acc = rhs;
        if (fp && (args.op == 2 || args.op == 3 || args.op == 4 || args.op == 33 || args.op == 36)) {
            acc.value.lo = f64_add(SoftF64{0ul}, SoftF64{rhs.value.lo}).bits;
        }
        return;
    }
    acc.count += rhs.count;
    acc.overflow |= rhs.overflow;
    switch (args.op) {
        case 2: case 3: case 4: case 33: case 36:
            if (fp) acc.value.lo = f64_add(SoftF64{acc.value.lo}, SoftF64{rhs.value.lo}).bits;
            else {
                bool overflow = false;
                acc.value = i128_add(acc.value, rhs.value, overflow);
                acc.overflow |= uint(overflow);
            }
            break;
        case 5: case 6: {
            int cmp = fp ? f64_cmp_total_order(SoftF64{rhs.value.lo}, SoftF64{acc.value.lo})
                         : i128_cmp(rhs.value, acc.value);
            if ((args.op == 5 ? cmp < 0 : cmp > 0) ||
                (fp && cmp == 0 && ulong(rhs.value.hi) < ulong(acc.value.hi))) {
                acc.value = rhs.value;
            }
            break;
        }
        case 14: case 16: acc.value.lo &= rhs.value.lo; acc.value.hi &= rhs.value.hi; break;
        case 15: case 17: acc.value.lo |= rhs.value.lo; acc.value.hi |= rhs.value.hi; break;
        case 18: acc.value.lo ^= rhs.value.lo; acc.value.hi ^= rhs.value.hi; break;
    }
}

inline void agg_write(device uchar* output, uint type, uint group, MetalI128 value) {
    switch (type) {
        case 0: case 4: case 10: output[group] = uchar(value.lo); break;
        case 1: case 5: ((device ushort*)output)[group] = ushort(value.lo); break;
        case 2: case 6: ((device uint*)output)[group] = uint(value.lo); break;
        case 8: ((device float*)output)[group] = f64_to_f32(SoftF64{value.lo}); break;
        case 12: ((device MetalI128*)output)[group] = value; break;
        default: ((device ulong*)output)[group] = value.lo; break;
    }
}

kernel void agg_distinct(device const uchar* data [[buffer(0)]], device const uint* validity [[buffer(1)]],
                         device const uint* filter [[buffer(2)]], device const uint* globalMask [[buffer(3)]],
                         device const uint* indices [[buffer(4)]], device const uint2* ranges [[buffer(5)]],
                         device ulong* output [[buffer(6)]], device atomic_uint* validOut [[buffer(7)]],
                         device uint* slots [[buffer(8)]], constant AggArgs& args [[buffer(9)]],
                         uint group [[thread_position_in_grid]]) {
    uint2 bounds = (args.flags & 8u) ? ranges[group] : uint2(0, args.rows);
    uint capacity = 2 * (bounds.y - bounds.x);
    device uint* table = slots + 2 * bounds.x;
    uint total = 0;
    for (uint pos = bounds.x; pos < bounds.y; ++pos) {
        uint row = (args.flags & 8u) ? indices[pos] : pos;
        if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
        if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
        if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
        MetalI128 key = agg_key(data, args.dtype, row, true);
        ulong hash = key.lo ^ ulong(key.hi);
        uint slot = (uint(hash ^ (hash >> 32)) * 2654435761u) % capacity;
        while (table[slot]) {
            MetalI128 other = agg_key(data, args.dtype, table[slot] - 1, true);
            if (other.lo == key.lo && other.hi == key.hi) break;
            slot = slot + 1 == capacity ? 0 : slot + 1;
        }
        if (!table[slot]) {
            table[slot] = row + 1;
            ++total;
        }
    }
    output[group] = total;
    if (args.flags & 64u) atomic_fetch_or_explicit(validOut + (group >> 5), 1u << (group & 31), memory_order_relaxed);
}

kernel void agg_pick(device const uchar* data [[buffer(0)]], device const uint* validity [[buffer(1)]],
                     device const uint* filter [[buffer(2)]], device const uint* globalMask [[buffer(3)]],
                     device const uint* indices [[buffer(4)]], device const uint2* ranges [[buffer(5)]],
                     device uchar* output [[buffer(6)]], device atomic_uint* validOut [[buffer(7)]],
                     device atomic_uint* errors [[buffer(8)]], constant AggArgs& args [[buffer(9)]],
                     uint group [[thread_position_in_grid]]) {
    uint2 bounds = (args.flags & 8u) ? ranges[group] : uint2(0, args.rows);
    uint picked = args.rows;
    for (uint pos = bounds.x; pos < bounds.y; ++pos) {
        uint row = (args.flags & 8u) ? indices[pos] : pos;
        if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
        if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
        if (args.op == 27 && (args.flags & 1u) && !agg_bit(validity, row)) continue;
        if (picked == args.rows || (args.op == 28 ? row > picked : row < picked)) picked = row;
        if (!(args.flags & 8u) && args.op != 28) break;
    }
    bool valid = picked < args.rows && (!(args.flags & 1u) || agg_bit(validity, picked));
    agg_write(output, args.outputType, group, valid ? agg_load(data, args.dtype, picked) : i128_from_i64(0));
    if (valid && (args.flags & 64u)) atomic_fetch_or_explicit(validOut + (group >> 5), 1u << (group & 31), memory_order_relaxed);
    if (!valid && !(args.flags & 64u)) atomic_store_explicit(errors + 1, 1u, memory_order_relaxed);
}

kernel void agg_scaled_average(device const ulong2* states [[buffer(0)]], device ulong* output [[buffer(1)]],
                               constant ulong& scale [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    ulong2 state = states[row];
    if (state.y) output[row] = f64_div(SoftF64{state.x}, f64_mul(f64_from_u64(state.y), SoftF64{scale})).bits;
}

kernel void agg_reduce_a0_part(device const uchar* data [[buffer(0)]], device const uint* validity [[buffer(1)]],
                               device const uint* filter [[buffer(2)]], device const uint* globalMask [[buffer(3)]],
                               device AggState* partials [[buffer(4)]], constant AggArgs& args [[buffer(5)]],
                               uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint tg [[threadgroup_position_in_grid]], uint gridSize [[threads_per_grid]]) {
    threadgroup AggState tree[256];
    bool fastIntSum = (args.op == 2 || args.op == 4 || args.op == 33 || args.op == 36) &&
                      (args.dtype <= 7 || args.dtype == 10);
    bool isSigned = args.dtype <= 3;
    AggState acc = {{0ul, 0l}, 0u, 0u};
    if (args.op <= 1) {
        uint cnt = 0u;
        for (uint row = gid; row < args.rows; row += gridSize) {
            if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
            if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
            if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
            ++cnt;
        }
        acc.count = cnt;
    } else if (fastIntSum && isSigned && args.dtype <= 2u) {
        long sum64 = 0l;
        uint cnt = 0u;
        for (uint row = gid; row < args.rows; row += gridSize) {
            if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
            if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
            if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
            sum64 += agg_load_i64(data, args.dtype, row);
            ++cnt;
        }
        acc.value = i128_from_i64(sum64);
        acc.count = cnt;
    } else if (fastIntSum && isSigned) {
        long sum64 = 0l;
        MetalI128 sum128 = {0ul, 0l};
        bool promoted = false;
        uint cnt = 0u;
        for (uint row = gid; row < args.rows; row += gridSize) {
            if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
            if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
            if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
            long v = ((device const long*)data)[row];
            if (!promoted) {
                long s = as_type<long>(ulong(sum64) + ulong(v));
                if (((ulong(sum64 ^ s) & ulong(v ^ s)) >> 63u) == 0ul) {
                    sum64 = s;
                } else {
                    sum128 = i128_add(i128_from_i64(sum64), i128_from_i64(v));
                    promoted = true;
                }
            } else {
                ulong prev = sum128.lo;
                sum128.lo += ulong(v);
                sum128.hi += (v < 0l ? -1l : 0l) + long(sum128.lo < prev);
            }
            ++cnt;
        }
        acc.value = promoted ? sum128 : i128_from_i64(sum64);
        acc.count = cnt;
    } else if (fastIntSum) {
        ulong lo = 0ul;
        long hi = 0l;
        uint cnt = 0u;
        for (uint row = gid; row < args.rows; row += gridSize) {
            if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
            if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
            if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
            ulong v = (args.dtype == 7) ? ((device const ulong*)data)[row] : ulong(agg_load_i64(data, args.dtype, row));
            ulong prev = lo;
            lo += v;
            hi += long(lo < prev);
            ++cnt;
        }
        acc.value = MetalI128{lo, hi};
        acc.count = cnt;
    } else if ((args.op == 2 || args.op == 4 || args.op == 33 || args.op == 36) && args.dtype == 12u) {
        long sum64 = 0l;
        MetalI128 sum128 = {0ul, 0l};
        bool promoted = false;
        uint ovf = 0u;
        uint cnt = 0u;
        device const MetalI128* d128 = (device const MetalI128*)data;
        for (uint row = gid; row < args.rows; row += gridSize) {
            if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
            if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
            if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
            MetalI128 v = d128[row];
            if (!promoted && v.hi == (as_type<long>(v.lo) >> 63)) {
                long v64 = as_type<long>(v.lo);
                long s = as_type<long>(ulong(sum64) + ulong(v64));
                if (((ulong(sum64 ^ s) & ulong(v64 ^ s)) >> 63u) == 0ul) {
                    sum64 = s;
                    ++cnt;
                    continue;
                }
            }
            if (!promoted) { sum128 = i128_from_i64(sum64); promoted = true; }
            bool o = false;
            sum128 = i128_add(sum128, v, o);
            ovf |= uint(o);
            ++cnt;
        }
        acc.value = promoted ? sum128 : i128_from_i64(sum64);
        acc.overflow = ovf;
        acc.count = cnt;
    } else {
        for (uint row = gid; row < args.rows; row += gridSize) {
            if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
            if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
            if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
            MetalI128 v = agg_load(data, args.dtype, row);
            if ((args.dtype == 8 || args.dtype == 9) && (args.op == 5 || args.op == 6)) v.hi = long(row);
            agg_merge(acc, AggState{v, 1u, 0u}, args);
        }
    }
    tree[tid] = acc;
    for (uint step = 128u; step; step >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < step) {
            agg_merge(acc, tree[tid + step], args);
            tree[tid] = acc;
        }
    }
    if (tid == 0u) partials[tg] = acc;
}

kernel void agg_reduce(device const uchar* data [[buffer(0)]], device const uint* validity [[buffer(1)]],
                       device const uint* filter [[buffer(2)]], device const uint* globalMask [[buffer(3)]],
                       device const uint* indices [[buffer(4)]], device const uint2* ranges [[buffer(5)]],
                       device AggState* partials [[buffer(6)]], device uchar* output [[buffer(7)]],
                       device atomic_uint* validOut [[buffer(8)]], device atomic_uint* errors [[buffer(9)]],
                       device ulong2* averages [[buffer(10)]],
                       constant AggArgs& args [[buffer(11)]], uint tid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    threadgroup AggState tree[256];
    uint group = tid / args.workers;
    uint localLane = tid % args.workers;
    AggState acc = {{0ul, 0l}, 0u, 0u};
    bool fastIntSum = (args.op == 2 || args.op == 4 || args.op == 33 || args.op == 36) &&
                      (args.dtype <= 7 || args.dtype == 10);
    bool isSigned = args.dtype <= 3;
    if (group < args.groups) {
        if (args.flags & 32u) {
            for (uint pos = localLane; pos < args.rows; pos += args.workers) agg_merge(acc, partials[pos], args);
        } else {
            uint2 bounds = uint2(0u, args.rows);
            if (args.flags & 8u) bounds = ranges[group];
            if (args.flags & 16u) bounds = uint2(group * 4096u, min(args.rows, (group + 1) * 4096u));
            if (args.op <= 1) {
                uint cnt = 0u;
                for (uint pos = bounds.x + localLane; pos < bounds.y; pos += args.workers) {
                    uint row = (args.flags & 8u) ? indices[pos] : pos;
                    if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
                    if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
                    if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
                    ++cnt;
                }
                acc.count = cnt;
            } else if (fastIntSum && isSigned && args.dtype <= 2u) {
                long sum64 = 0l;
                uint cnt = 0u;
                for (uint pos = bounds.x + localLane; pos < bounds.y; pos += args.workers) {
                    uint row = (args.flags & 8u) ? indices[pos] : pos;
                    if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
                    if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
                    if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
                    sum64 += agg_load_i64(data, args.dtype, row);
                    ++cnt;
                }
                acc.value = i128_from_i64(sum64);
                acc.count = cnt;
            } else if (fastIntSum) {
                ulong lo = 0ul;
                long hi = 0l;
                uint cnt = 0u;
                for (uint pos = bounds.x + localLane; pos < bounds.y; pos += args.workers) {
                    uint row = (args.flags & 8u) ? indices[pos] : pos;
                    if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
                    if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
                    if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
                    if (isSigned) {
                        long v = agg_load_i64(data, args.dtype, row);
                        ulong prev = lo;
                        lo += ulong(v);
                        hi += (v < 0 ? -1l : 0l) + long(lo < prev);
                    } else {
                        ulong v = (args.dtype == 7) ? ((device const ulong*)data)[row] : ulong(agg_load_i64(data, args.dtype, row));
                        ulong prev = lo;
                        lo += v;
                        hi += long(lo < prev);
                    }
                    ++cnt;
                }
                acc.value = MetalI128{lo, hi};
                acc.count = cnt;
            } else if ((args.op == 2 || args.op == 4 || args.op == 33 || args.op == 36) && args.dtype == 12u) {
                long sum64 = 0l;
                MetalI128 sum128 = {0ul, 0l};
                bool promoted = false;
                uint ovf = 0u;
                uint cnt = 0u;
                device const MetalI128* d128 = (device const MetalI128*)data;
                for (uint pos = bounds.x + localLane; pos < bounds.y; pos += args.workers) {
                    uint row = (args.flags & 8u) ? indices[pos] : pos;
                    if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
                    if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
                    if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
                    MetalI128 v = d128[row];
                    if (!promoted && v.hi == (as_type<long>(v.lo) >> 63)) {
                        long v64 = as_type<long>(v.lo);
                        long s = as_type<long>(ulong(sum64) + ulong(v64));
                        if (((ulong(sum64 ^ s) & ulong(v64 ^ s)) >> 63u) == 0ul) {
                            sum64 = s;
                            ++cnt;
                            continue;
                        }
                    }
                    if (!promoted) { sum128 = i128_from_i64(sum64); promoted = true; }
                    bool o = false;
                    sum128 = i128_add(sum128, v, o);
                    ovf |= uint(o);
                    ++cnt;
                }
                acc.value = promoted ? sum128 : i128_from_i64(sum64);
                acc.overflow = ovf;
                acc.count = cnt;
            } else {
                for (uint pos = bounds.x + localLane; pos < bounds.y; pos += args.workers) {
                    uint row = (args.flags & 8u) ? indices[pos] : pos;
                    if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
                    if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
                    if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
                    MetalI128 v = agg_load(data, args.dtype, row);
                    if ((args.dtype == 8 || args.dtype == 9) && (args.op == 5 || args.op == 6)) v.hi = long(row);
                    agg_merge(acc, AggState{v, 1u, 0u}, args);
                }
            }
        }
    }
    tree[lane] = acc;
    for (uint step = args.workers >> 1; step; step >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (localLane < step) {
            agg_merge(acc, tree[lane + step], args);
            tree[lane] = acc;
        }
    }
    if (localLane || group >= args.groups) return;
    if (args.flags & 16u) { partials[group] = acc; return; }
    if (acc.overflow) atomic_store_explicit(errors, 1u, memory_order_relaxed);
    if (args.op <= 1) acc.value = i128_from_u64(acc.count);
    else if (args.op == 4 || args.op == 33) {
        SoftF64 sum = args.dtype == 8 || args.dtype == 9 ? SoftF64{acc.value.lo} : agg_double(acc.value);
        averages[group] = ulong2(sum.bits, acc.count);
        if (acc.count) acc.value.lo = f64_div(sum, f64_from_u64(acc.count)).bits;
    }
    agg_write(output, args.outputType, group, acc.value);
    if (acc.count || args.op <= 1) {
        if (args.flags & 64u) atomic_fetch_or_explicit(validOut + (group >> 5), 1u << (group & 31u), memory_order_relaxed);
    } else if (!(args.flags & 64u)) atomic_store_explicit(errors + 1, 1u, memory_order_relaxed);
}

// === Single-Pass Wait-Free SMEM Hash Pre-Aggregation (G <= 192, 1..4 keys, 1..6 aggs) ===
struct FastKeyDesc {
    device const uchar* data;
    device const uint* validity;
    device const uint* offs;
    device const uint* lens;
    uint dtype, pad;
};
struct FastAggDesc {
    device const uchar* data;
    device const uint* validity;
    device const uint* filter;
    device uchar* outData;
    device atomic_uint* outValid;
    device ulong2* outAvg;
    uint op, dtype, outType, mode, smemOff, hasValidOut;
};
struct FastGroupedParams {
    device const uint* globalMask;
    uint rows, numKeys, numAggs, numBlocks, smemTotalWords, htSlots, capGroups, pad;
    FastKeyDesc keys[4];
    FastAggDesc aggs[10];
};

inline uint fast_key_hash(constant FastGroupedParams& cfg, uint row) {
    uint h = 2166136261u;
    for (uint k = 0; k < cfg.numKeys; ++k) {
        FastKeyDesc kd = cfg.keys[k];
        bool valid = !kd.validity || agg_bit(kd.validity, row);
        if (!valid) {
            h = agg_mix(h ^ 0x9e3779b9u);
            continue;
        }
        if (kd.dtype == 11) {
            uint start = kd.offs[row];
            uint len = kd.lens ? kd.lens[row] : (kd.offs[row + 1] - start);
            uint d = 2166136261u;
            for (uint p = 0; p < len; ++p) d = (d ^ kd.data[start + p]) * 16777619u;
            h = agg_mix(h ^ d ^ (len * 2654435761u));
        } else {
            MetalI128 kv = agg_key(kd.data, kd.dtype, row, true);
            h = agg_mix(h ^ uint(kv.lo) ^ agg_mix(uint(kv.lo >> 32)) ^ agg_mix(uint(kv.hi)));
        }
    }
    return h;
}

inline bool fast_keys_equal(constant FastGroupedParams& cfg, uint rowA, uint rowB) {
    for (uint k = 0; k < cfg.numKeys; ++k) {
        FastKeyDesc kd = cfg.keys[k];
        bool vA = !kd.validity || agg_bit(kd.validity, rowA);
        bool vB = !kd.validity || agg_bit(kd.validity, rowB);
        if (vA != vB) return false;
        if (!vA) continue;
        if (kd.dtype == 11) {
            uint sA = kd.offs[rowA], sB = kd.offs[rowB];
            uint lA = kd.lens ? kd.lens[rowA] : (kd.offs[rowA + 1] - sA);
            uint lB = kd.lens ? kd.lens[rowB] : (kd.offs[rowB + 1] - sB);
            if (lA != lB) return false;
            for (uint p = 0; p < lA; ++p) if (kd.data[sA + p] != kd.data[sB + p]) return false;
        } else {
            MetalI128 a = agg_key(kd.data, kd.dtype, rowA, true);
            MetalI128 b = agg_key(kd.data, kd.dtype, rowB, true);
            if (a.lo != b.lo || a.hi != b.hi) return false;
        }
    }
    return true;
}

kernel void agg_grouped_smem_part(device atomic_uint* htRep [[buffer(0)]],
                                  device atomic_uint* overflowFlag [[buffer(1)]],
                                  device AggState* blockPartials [[buffer(2)]],
                                  constant FastGroupedParams& cfg [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint gridSize [[threads_per_grid]]) {
    threadgroup atomic_uint smem[6144];
    threadgroup atomic_uint cacheSlot[128];
    const uint htSlots = cfg.htSlots;
    const uint htMask = htSlots - 1u;
    const uint maxProbe = htSlots >= 256u ? 64u : 48u;
    if (tid < 128u) atomic_store_explicit(cacheSlot + tid, 0xffffffffu, memory_order_relaxed);
    for (uint i = tid; i < cfg.smemTotalWords; i += 256u)
        atomic_store_explicit(smem + i, 0u, memory_order_relaxed);
    for (uint s = tid; s < htSlots; s += 256u) {
        for (uint a = 0; a < cfg.numAggs; ++a) {
            if (cfg.aggs[a].mode == 2u) {
                uint base = cfg.aggs[a].smemOff * htSlots;
                atomic_store_explicit(smem + base + s, 0xffffffffu, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint iter = 0u;
    uint maskWords = cfg.globalMask ? ((cfg.rows + 31u) >> 5u) : 0u;
    uint outerEnd = cfg.globalMask ? maskWords : cfg.rows;
    for (uint outerIdx = gid; outerIdx < outerEnd; outerIdx += gridSize) {
        if ((iter++ & 15u) == 0u && atomic_load_explicit(overflowFlag, memory_order_relaxed)) break;
        uint activeBits = cfg.globalMask ? cfg.globalMask[outerIdx] : 1u;
        if (!activeBits) continue;
        while (activeBits) {
            uint row = outerIdx;
            if (cfg.globalMask) {
                uint bit = ctz(activeBits);
                activeBits &= activeBits - 1u;
                row = (outerIdx << 5u) + bit;
                if (row >= cfg.rows) break;
            } else {
                activeBits = 0u;
            }
        uint h = fast_key_hash(cfg, row);
        uint cIdx = h & 127u;
        uint cSlot = atomic_load_explicit(cacheSlot + cIdx, memory_order_relaxed);
        uint slot = 0xffffffffu;
        if (cSlot < htSlots) {
            uint cRep = atomic_load_explicit(htRep + cSlot, memory_order_relaxed);
            if (cRep && fast_keys_equal(cfg, row, cRep - 1u)) {
                if (row + 1u < cRep) atomic_fetch_min_explicit(htRep + cSlot, row + 1u, memory_order_relaxed);
                slot = cSlot;
            }
        }
        if (slot == 0xffffffffu) {
            uint cur = h & htMask;
            for (uint probe = 0; probe < maxProbe; ++probe) {
                uint owner = atomic_load_explicit(htRep + cur, memory_order_relaxed);
                if (owner == 0u) {
                    uint expected = 0u;
                    while (!atomic_compare_exchange_weak_explicit(htRep + cur, &expected, row + 1u,
                                                                  memory_order_relaxed, memory_order_relaxed) && expected == 0u) {}
                    if (expected == 0u) {
                        slot = cur;
                        break;
                    }
                    owner = expected;
                }
                if (fast_keys_equal(cfg, row, owner - 1u)) {
                    if (row + 1u < owner) atomic_fetch_min_explicit(htRep + cur, row + 1u, memory_order_relaxed);
                    slot = cur;
                    break;
                }
                cur = (cur + 1u) & htMask;
            }
            if (slot == 0xffffffffu) {
                atomic_store_explicit(overflowFlag, 1u, memory_order_relaxed);
                break;
            }
            atomic_store_explicit(cacheSlot + cIdx, slot, memory_order_relaxed);
        }
        for (uint a = 0; a < cfg.numAggs; ++a) {
            FastAggDesc ad = cfg.aggs[a];
            if (ad.filter && !agg_bit(ad.filter, row)) continue;
            if (ad.op != 0u && ad.validity && !agg_bit(ad.validity, row)) continue;
            uint base = ad.smemOff * htSlots;
            if (ad.mode == 0u) {
                atomic_fetch_add_explicit(smem + base + slot, 1u, memory_order_relaxed);
            } else if (ad.mode == 1u) {
                long v = agg_load_i64(ad.data, ad.dtype, row);
                uint lo = uint(ulong(v));
                uint hi = uint(ulong(v) >> 32);
                uint oldLo = atomic_fetch_add_explicit(smem + base + slot, lo, memory_order_relaxed);
                uint carry0 = ((oldLo + lo) < oldLo) ? 1u : 0u;
                uint hiAdd = hi + carry0;
                uint oldHi = atomic_fetch_add_explicit(smem + base + htSlots + slot, hiAdd, memory_order_relaxed);
                int carryHi = (ad.dtype == 7u ? 0 : (v < 0 ? -1 : 0)) + int(hiAdd < carry0) + int((oldHi + hiAdd) < oldHi);
                if (carryHi) atomic_fetch_add_explicit(smem + base + 2u * htSlots + slot, uint(carryHi), memory_order_relaxed);
                atomic_fetch_add_explicit(smem + base + 3u * htSlots + slot, 1u, memory_order_relaxed);
            } else if (ad.mode == 4u) {
                MetalI128 v = ((device const MetalI128*)ad.data)[row];
                uint u0 = uint(v.lo), u1 = uint(v.lo >> 32);
                uint u2 = uint(ulong(v.hi)), u3 = uint(ulong(v.hi) >> 32);
                uint old0 = atomic_fetch_add_explicit(smem + base + slot, u0, memory_order_relaxed);
                uint c0 = ((old0 + u0) < old0) ? 1u : 0u;
                uint a1 = u1 + c0;
                uint old1 = atomic_fetch_add_explicit(smem + base + htSlots + slot, a1, memory_order_relaxed);
                uint c1 = uint(a1 < c0) + uint((old1 + a1) < old1);
                uint a2 = u2 + c1;
                uint old2 = atomic_fetch_add_explicit(smem + base + 2u * htSlots + slot, a2, memory_order_relaxed);
                uint c2 = uint(a2 < c1) + uint((old2 + a2) < old2);
                uint a3 = u3 + c2;
                uint old3 = atomic_fetch_add_explicit(smem + base + 3u * htSlots + slot, a3, memory_order_relaxed);
                int c3 = (v.hi < 0 ? -1 : 0) + int(a3 < c2) + int((old3 + a3) < old3);
                if (c3) atomic_fetch_add_explicit(smem + base + 4u * htSlots + slot, uint(c3), memory_order_relaxed);
                atomic_fetch_add_explicit(smem + base + 5u * htSlots + slot, 1u, memory_order_relaxed);
            } else if (ad.mode == 2u) {
                uint ord = agg_ord_u32(ad.data, ad.dtype, row);
                atomic_fetch_min_explicit(smem + base + slot, ord, memory_order_relaxed);
                atomic_fetch_add_explicit(smem + base + htSlots + slot, 1u, memory_order_relaxed);
            } else if (ad.mode == 3u) {
                uint ord = agg_ord_u32(ad.data, ad.dtype, row);
                atomic_fetch_max_explicit(smem + base + slot, ord, memory_order_relaxed);
                atomic_fetch_add_explicit(smem + base + htSlots + slot, 1u, memory_order_relaxed);
            }
        }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(overflowFlag, memory_order_relaxed)) return;
    for (uint s = tid; s < htSlots; s += 256u) {
        for (uint a = 0; a < cfg.numAggs; ++a) {
            FastAggDesc ad = cfg.aggs[a];
            uint base = ad.smemOff * htSlots;
            AggState st = {{0ul, 0l}, 0u, 0u};
            if (ad.mode == 0u) {
                st.count = atomic_load_explicit(smem + base + s, memory_order_relaxed);
            } else if (ad.mode == 1u) {
                uint s0 = atomic_load_explicit(smem + base + s, memory_order_relaxed);
                uint s1 = atomic_load_explicit(smem + base + htSlots + s, memory_order_relaxed);
                int s2 = as_type<int>(atomic_load_explicit(smem + base + 2u * htSlots + s, memory_order_relaxed));
                st.value = MetalI128{ulong(s0) | (ulong(s1) << 32), long(s2)};
                st.count = atomic_load_explicit(smem + base + 3u * htSlots + s, memory_order_relaxed);
            } else if (ad.mode == 4u) {
                uint s0 = atomic_load_explicit(smem + base + s, memory_order_relaxed);
                uint s1 = atomic_load_explicit(smem + base + htSlots + s, memory_order_relaxed);
                uint s2 = atomic_load_explicit(smem + base + 2u * htSlots + s, memory_order_relaxed);
                uint s3 = atomic_load_explicit(smem + base + 3u * htSlots + s, memory_order_relaxed);
                int s4 = as_type<int>(atomic_load_explicit(smem + base + 4u * htSlots + s, memory_order_relaxed));
                st.value = MetalI128{ulong(s0) | (ulong(s1) << 32), as_type<long>(ulong(s2) | (ulong(s3) << 32))};
                st.overflow = (s4 != (as_type<int>(s3) >> 31)) ? 1u : 0u;
                st.count = atomic_load_explicit(smem + base + 5u * htSlots + s, memory_order_relaxed);
            } else {
                st.value.lo = ulong(atomic_load_explicit(smem + base + s, memory_order_relaxed));
                st.count = atomic_load_explicit(smem + base + htSlots + s, memory_order_relaxed);
            }
            blockPartials[(a * cfg.numBlocks + tg) * htSlots + s] = st;
        }
    }
}

kernel void agg_grouped_smem_finalize(device const uint* htRep [[buffer(0)]],
                                      device const uint* overflowFlag [[buffer(1)]],
                                      device const AggState* blockPartials [[buffer(2)]],
                                      device uint* repsOut [[buffer(3)]],
                                      device uint* numGroupsOut [[buffer(4)]],
                                      device atomic_uint* errors [[buffer(5)]],
                                      constant FastGroupedParams& cfg [[buffer(6)]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint activeSlots[512];
    threadgroup uint wbuf[8];
    threadgroup uint totalFound;
    if (*overflowFlag) return;
    const uint htSlots = cfg.htSlots;
    if (tid == 0u) totalFound = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint baseS = 0u; baseS < htSlots; baseS += 256u) {
        uint s = baseS + tid;
        uint rep = s < htSlots ? htRep[s] : 0u;
        uint active = rep != 0u ? 1u : 0u;
        uint rank = simd_prefix_exclusive_sum(active);
        uint wsum = simd_sum(active);
        if ((tid & 31u) == 0u) wbuf[tid >> 5] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prevTot = totalFound;
        if (tid < 32u) {
            uint wv = tid < 8u ? wbuf[tid] : 0u;
            uint wp = simd_prefix_exclusive_sum(wv);
            if (tid < 8u) wbuf[tid] = wp;
            if (tid == 7u) totalFound = prevTot + wp + wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g = prevTot + rank + wbuf[tid >> 5];
        if (active && g < 512u) {
            activeSlots[g] = s;
            repsOut[g] = rep - 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) *numGroupsOut = totalFound;
    uint totalG = totalFound;
    if (totalG > cfg.capGroups) return;
    for (uint gIdx = tid; gIdx < totalG; gIdx += 256u) {
    uint slot = activeSlots[gIdx];
    for (uint a = 0; a < cfg.numAggs; ++a) {
        FastAggDesc ad = cfg.aggs[a];
        AggState acc = {{0ul, 0l}, 0u, 0u};
        for (uint b = 0; b < cfg.numBlocks; ++b) {
            AggState rhs = blockPartials[(a * cfg.numBlocks + b) * htSlots + slot];
            if (!rhs.count) continue;
            if (!acc.count) {
                acc = rhs;
            } else if (ad.mode == 0u) {
                acc.count += rhs.count;
            } else if (ad.mode == 1u || ad.mode == 4u) {
                bool ovf = false;
                acc.value = i128_add(acc.value, rhs.value, ovf);
                acc.overflow |= rhs.overflow | uint(ovf);
                acc.count += rhs.count;
            } else if (ad.mode == 2u) {
                if (rhs.value.lo < acc.value.lo) acc.value.lo = rhs.value.lo;
                acc.count += rhs.count;
            } else if (ad.mode == 3u) {
                if (rhs.value.lo > acc.value.lo) acc.value.lo = rhs.value.lo;
                acc.count += rhs.count;
            }
        }
        if (acc.overflow) atomic_store_explicit(errors, 1u, memory_order_relaxed);
        MetalI128 outVal = acc.value;
        if (ad.mode == 0u) {
            outVal = i128_from_u64(acc.count);
        } else if (ad.op == 4u || ad.op == 33u) {
            SoftF64 sum = agg_double(acc.value);
            if (ad.outAvg) ad.outAvg[gIdx] = ulong2(sum.bits, acc.count);
            outVal = acc.count ? i128_from_u64(f64_div(sum, f64_from_u64(acc.count)).bits) : i128_from_i64(0);
        } else if (ad.mode == 2u || ad.mode == 3u) {
            outVal = acc.count ? agg_unord_u32(uint(acc.value.lo), ad.dtype) : i128_from_i64(0);
        }
        agg_write(ad.outData, ad.outType, gIdx, outVal);
        if (acc.count || ad.mode == 0u) {
            if (ad.hasValidOut)
                atomic_fetch_or_explicit(ad.outValid + (gIdx >> 5), 1u << (gIdx & 31u), memory_order_relaxed);
        } else if (!ad.hasValidOut) {
            atomic_store_explicit(errors + 1, 1u, memory_order_relaxed);
        }
    }
    }
}

inline ulong fast_int_key(FastKeyDesc kd, uint row) {
    switch (kd.dtype) {
        case 2: return ulong(long(((device const int*)kd.data)[row]));
        case 3: return ((device const ulong*)kd.data)[row];
        case 6: return ulong(((device const uint*)kd.data)[row]);
        default: return ((device const ulong*)kd.data)[row];
    }
}

inline void agg_global_hash_row(device atomic_uint* htRep,
                                  device atomic_uint* htAcc,
                                  device atomic_uint* overflowFlag,
                                  constant FastGroupedParams& cfg,
                                  uint row) {
    if (atomic_load_explicit(overflowFlag, memory_order_relaxed)) return;
    uint h = 0u;
    if (cfg.numKeys == 1u && cfg.keys[0].dtype != 11u) {
        FastKeyDesc kd = cfg.keys[0];
        bool valid = !kd.validity || agg_bit(kd.validity, row);
        if (kd.dtype == 2u || kd.dtype == 3u || kd.dtype == 6u || kd.dtype == 7u) {
            ulong kval = valid ? fast_int_key(kd, row) : 0ul;
            h = valid ? agg_mix(uint(kval) ^ agg_mix(uint(kval >> 32))) : 0x9e3779b9u;
        } else {
            h = fast_key_hash(cfg, row);
        }
    } else {
        h = fast_key_hash(cfg, row);
    }
    uint mask = cfg.htSlots - 1u;
    uint cur = h & mask;
    uint slot = 0xffffffffu;
    for (uint probe = 0u; probe < 96u; ++probe) {
        uint owner = atomic_load_explicit(htRep + cur, memory_order_relaxed);
        if (owner == 0u) {
            uint expected = 0u;
            while (!atomic_compare_exchange_weak_explicit(htRep + cur, &expected, row + 1u,
                                                          memory_order_relaxed, memory_order_relaxed) && expected == 0u) {}
            if (expected == 0u) { slot = cur; break; }
            owner = expected;
        }
        uint other = owner - 1u;
        if (fast_keys_equal(cfg, other, row)) {
            if (row + 1u < owner) atomic_fetch_min_explicit(htRep + cur, row + 1u, memory_order_relaxed);
            slot = cur;
            break;
        }
        cur = (cur + 1u) & mask;
    }
    if (slot == 0xffffffffu) {
        atomic_store_explicit(overflowFlag, 1u, memory_order_relaxed);
        return;
    }
    ulong slotBase = ulong(slot) * ulong(cfg.smemTotalWords);
    for (uint a = 0; a < cfg.numAggs; ++a) {
        FastAggDesc ad = cfg.aggs[a];
        if (ad.filter && !agg_bit(ad.filter, row)) continue;
        if (ad.op != 0u && ad.validity && !agg_bit(ad.validity, row)) continue;
        device atomic_uint* dst = htAcc + slotBase + ad.smemOff;
        if (ad.mode == 0u) {
            atomic_fetch_add_explicit(dst, 1u, memory_order_relaxed);
        } else if (ad.mode == 1u) {
            long v = agg_load_i64(ad.data, ad.dtype, row);
            uint lo = uint(ulong(v));
            uint hi = uint(ulong(v) >> 32);
            uint oldLo = atomic_fetch_add_explicit(dst + 0, lo, memory_order_relaxed);
            uint c0 = ((oldLo + lo) < oldLo) ? 1u : 0u;
            uint hiAdd = hi + c0;
            uint oldHi = atomic_fetch_add_explicit(dst + 1, hiAdd, memory_order_relaxed);
            int c1 = (ad.dtype == 7u ? 0 : (v < 0 ? -1 : 0)) + int(hiAdd < c0) + int((oldHi + hiAdd) < oldHi);
            if (c1) atomic_fetch_add_explicit(dst + 2, uint(c1), memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 3, 1u, memory_order_relaxed);
        } else if (ad.mode == 4u) {
            MetalI128 v = ((device const MetalI128*)ad.data)[row];
            uint u0 = uint(v.lo), u1 = uint(v.lo >> 32);
            uint u2 = uint(ulong(v.hi)), u3 = uint(ulong(v.hi) >> 32);
            uint old0 = atomic_fetch_add_explicit(dst + 0, u0, memory_order_relaxed);
            uint c0 = ((old0 + u0) < old0) ? 1u : 0u;
            uint a1 = u1 + c0;
            uint old1 = atomic_fetch_add_explicit(dst + 1, a1, memory_order_relaxed);
            uint c1 = uint(a1 < c0) + uint((old1 + a1) < old1);
            uint a2 = u2 + c1;
            uint old2 = atomic_fetch_add_explicit(dst + 2, a2, memory_order_relaxed);
            uint c2 = uint(a2 < c1) + uint((old2 + a2) < old2);
            uint a3 = u3 + c2;
            uint old3 = atomic_fetch_add_explicit(dst + 3, a3, memory_order_relaxed);
            int c3 = (v.hi < 0 ? -1 : 0) + int(a3 < c2) + int((old3 + a3) < old3);
            if (c3) atomic_fetch_add_explicit(dst + 4, uint(c3), memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 5, 1u, memory_order_relaxed);
        } else if (ad.mode == 5u) {
            // F32/F64 SUM_F64 / AVG via SIMD-safe per-slot 32-bit spinlock in dst[3]
            SoftF64 val = (ad.dtype == 8u) ? f64_from_f32(((device const float*)ad.data)[row])
                                           : SoftF64{((device const ulong*)ad.data)[row]};
            bool done = false;
            while (!done) {
                if (atomic_exchange_explicit(dst + 3, 1u, memory_order_relaxed) == 0u) {
                    atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed, thread_scope_device);
                    uint lo = atomic_load_explicit(dst + 0, memory_order_relaxed);
                    uint hi = atomic_load_explicit(dst + 1, memory_order_relaxed);
                    ulong next = f64_add(SoftF64{ulong(lo) | (ulong(hi) << 32)}, val).bits;
                    atomic_store_explicit(dst + 0, uint(next), memory_order_relaxed);
                    atomic_store_explicit(dst + 1, uint(next >> 32), memory_order_relaxed);
                    atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed, thread_scope_device);
                    atomic_exchange_explicit(dst + 3, 0u, memory_order_relaxed);
                    done = true;
                }
            }
            atomic_fetch_add_explicit(dst + 2, 1u, memory_order_relaxed);
        } else if (ad.mode == 6u || ad.mode == 7u) {
            // 64-bit MIN (mode 6: ~ord) / MAX (mode 7: ord) via native 64-bit atomic max
            ulong ord = agg_ord_u64(ad.data, ad.dtype, row);
            ulong cand = (ad.mode == 6u) ? (~ord) : ord;
            atomic_max_explicit((device atomic_ulong*)dst, cand, memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 2, 1u, memory_order_relaxed);
        } else if (ad.mode == 2u) {
            uint ord = agg_ord_u32(ad.data, ad.dtype, row);
            atomic_fetch_max_explicit(dst + 0, ~ord, memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 1, 1u, memory_order_relaxed);
        } else {
            uint ord = agg_ord_u32(ad.data, ad.dtype, row);
            atomic_fetch_max_explicit(dst + 0, ord, memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 1, 1u, memory_order_relaxed);
        }
    }
}

kernel void agg_global_hash_accum(device atomic_uint* htRep [[buffer(0)]],
                                  device atomic_uint* htAcc [[buffer(1)]],
                                  device atomic_uint* overflowFlag [[buffer(2)]],
                                  constant FastGroupedParams& cfg [[buffer(3)]],
                                  uint row [[thread_position_in_grid]]) {
    if (row >= cfg.rows) return;
    if (cfg.globalMask && !agg_bit(cfg.globalMask, row)) return;
    agg_global_hash_row(htRep, htAcc, overflowFlag, cfg, row);
}

kernel void agg_global_hash_accum_masked(device atomic_uint* htRep [[buffer(0)]],
                                         device atomic_uint* htAcc [[buffer(1)]],
                                         device atomic_uint* overflowFlag [[buffer(2)]],
                                         constant FastGroupedParams& cfg [[buffer(3)]],
                                         uint wordIdx [[thread_position_in_grid]]) {
    uint bits = cfg.globalMask[wordIdx];
    if (!bits) return;
    while (bits) {
        uint b = ctz(bits);
        bits &= bits - 1u;
        uint row = (wordIdx << 5u) + b;
        if (row >= cfg.rows) break;
        agg_global_hash_row(htRep, htAcc, overflowFlag, cfg, row);
    }
}

kernel void agg_global_hash_count(device const uint* htRep [[buffer(0)]],
                                  device const uint* overflowFlag [[buffer(1)]],
                                  device uint* tileCounts [[buffer(2)]],
                                  constant FastGroupedParams& cfg [[buffer(3)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint localId [[thread_index_in_threadgroup]]) {
    threadgroup uint sums[8];
    if (*overflowFlag) { if (localId == 0u) tileCounts[tg] = 0u; return; }
    uint base = tg * 1024u + localId * 4u;
    uint c = uint(htRep[base + 0u] != 0u) + uint(htRep[base + 1u] != 0u) +
             uint(htRep[base + 2u] != 0u) + uint(htRep[base + 3u] != 0u);
    uint wsum = simd_sum(c);
    if ((localId & 31u) == 0u) sums[localId >> 5] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (localId < 32u) {
        uint wv = localId < 8u ? sums[localId] : 0u;
        uint tot = simd_sum(wv);
        if (localId == 0u) tileCounts[tg] = tot;
    }
}

kernel void agg_global_hash_compact(device const uint* htRep [[buffer(0)]],
                                    device const uint* htAcc [[buffer(1)]],
                                    device const uint* tileOffsets [[buffer(2)]],
                                    device uint* repsOut [[buffer(3)]],
                                    device uchar* keyOut [[buffer(4)]],
                                    device atomic_uint* keyValidOut [[buffer(5)]],
                                    device atomic_uint* errors [[buffer(6)]],
                                    constant FastGroupedParams& cfg [[buffer(7)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    uint localId [[thread_index_in_threadgroup]]) {
    threadgroup uint sums[8];
    uint base = tg * 1024u + localId * 4u;
    uint r0 = htRep[base + 0u], r1 = htRep[base + 1u], r2 = htRep[base + 2u], r3 = htRep[base + 3u];
    uint c = uint(r0 != 0u) + uint(r1 != 0u) + uint(r2 != 0u) + uint(r3 != 0u);
    uint rank = simd_prefix_exclusive_sum(c);
    uint wsum = simd_sum(c);
    if ((localId & 31u) == 0u) sums[localId >> 5] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (localId < 32u) {
        uint wv = localId < 8u ? sums[localId] : 0u;
        uint wp = simd_prefix_exclusive_sum(wv);
        if (localId < 8u) sums[localId] = wp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!c) return;
    uint outG = tileOffsets[tg] + sums[localId >> 5] + rank;
    FastKeyDesc kd = cfg.keys[0];
    uint reps[4] = {r0, r1, r2, r3};
    for (uint k = 0; k < 4u; ++k) {
        uint rep = reps[k];
        if (!rep) continue;
        uint slot = base + k;
        uint row = rep - 1u;
        uint g = outG++;
        if (repsOut) repsOut[g] = row;
        if (keyOut) {
            bool kv = !kd.validity || agg_bit(kd.validity, row);
            ulong v = kv ? fast_int_key(kd, row) : 0ul;
            if (kd.dtype == 2 || kd.dtype == 6) ((device uint*)keyOut)[g] = uint(v);
            else ((device ulong*)keyOut)[g] = v;
            if (kv && keyValidOut)
                atomic_fetch_or_explicit(keyValidOut + (g >> 5), 1u << (g & 31u), memory_order_relaxed);
        }
        ulong slotBase = ulong(slot) * ulong(cfg.smemTotalWords);
        for (uint a = 0; a < cfg.numAggs; ++a) {
            FastAggDesc ad = cfg.aggs[a];
            device const uint* src = htAcc + slotBase + ad.smemOff;
            uint cnt = 0u;
            MetalI128 outVal = {0ul, 0l};
            if (ad.mode == 0u) {
                cnt = src[0];
                outVal = i128_from_u64(cnt);
            } else if (ad.mode == 1u) {
                uint s0 = src[0], s1 = src[1];
                int s2 = as_type<int>(src[2]);
                cnt = src[3];
                MetalI128 sum = {ulong(s0) | (ulong(s1) << 32), long(s2)};
                if (ad.op == 4u || ad.op == 33u) {
                    SoftF64 dsum = agg_double(sum);
                    if (ad.outAvg) ad.outAvg[g] = ulong2(dsum.bits, cnt);
                    outVal = cnt ? i128_from_u64(f64_div(dsum, f64_from_u64(cnt)).bits) : i128_from_i64(0);
                } else {
                    outVal = sum;
                }
            } else if (ad.mode == 4u) {
                uint s0 = src[0], s1 = src[1], s2 = src[2], s3 = src[3];
                int s4 = as_type<int>(src[4]);
                cnt = src[5];
                MetalI128 sum = {ulong(s0) | (ulong(s1) << 32), as_type<long>(ulong(s2) | (ulong(s3) << 32))};
                if ((ad.op == 32u || ad.op == 33u) && s4 != (as_type<int>(s3) >> 31))
                    atomic_store_explicit(errors, 1u, memory_order_relaxed);
                if (ad.op == 4u || ad.op == 33u) {
                    SoftF64 dsum = agg_double(sum);
                    if (ad.outAvg) ad.outAvg[g] = ulong2(dsum.bits, cnt);
                    outVal = cnt ? i128_from_u64(f64_div(dsum, f64_from_u64(cnt)).bits) : i128_from_i64(0);
                } else {
                    outVal = sum;
                }
            } else if (ad.mode == 5u) {
                ulong bits = ulong(src[0]) | (ulong(src[1]) << 32);
                cnt = src[2];
                SoftF64 dsum = SoftF64{bits};
                if (ad.op == 4u || ad.op == 33u) {
                    if (ad.outAvg) ad.outAvg[g] = ulong2(dsum.bits, cnt);
                    outVal = cnt ? i128_from_u64(f64_div(dsum, f64_from_u64(cnt)).bits) : i128_from_i64(0);
                } else {
                    outVal = i128_from_u64(dsum.bits);
                }
            } else if (ad.mode == 6u) {
                ulong raw = ulong(src[0]) | (ulong(src[1]) << 32);
                cnt = src[2];
                outVal = cnt ? agg_unord_u64(~raw, ad.dtype) : i128_from_i64(0);
            } else if (ad.mode == 7u) {
                ulong raw = ulong(src[0]) | (ulong(src[1]) << 32);
                cnt = src[2];
                outVal = cnt ? agg_unord_u64(raw, ad.dtype) : i128_from_i64(0);
            } else if (ad.mode == 2u) {
                cnt = src[1];
                outVal = cnt ? agg_unord_u32(~src[0], ad.dtype) : i128_from_i64(0);
            } else {
                cnt = src[1];
                outVal = cnt ? agg_unord_u32(src[0], ad.dtype) : i128_from_i64(0);
            }
            agg_write(ad.outData, ad.outType, g, outVal);
            if (cnt || ad.mode == 0u) {
                if (ad.hasValidOut)
                    atomic_fetch_or_explicit(ad.outValid + (g >> 5), 1u << (g & 31u), memory_order_relaxed);
            } else if (!ad.hasValidOut) {
                atomic_store_explicit(errors + 1, 1u, memory_order_relaxed);
            }
        }
    }
}

kernel void agg_fill_row_groups(device const uint* indices [[buffer(0)]],
                                device const uint2* ranges [[buffer(1)]],
                                device uint* rowGroup [[buffer(2)]],
                                constant AggArgs& args [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    uint group = gid / args.workers;
    uint worker = gid % args.workers;
    if (group >= args.groups) return;
    uint2 b = ranges[group];
    for (uint pos = b.x + worker; pos < b.y; pos += args.workers) {
        rowGroup[indices[pos]] = group;
    }
}

struct DistinctHtArgs {
    uint rows, groups, htSlots, flags, dtype, isVarchar, isDict, pad;
};

inline uint distinct_val_hash(device const uchar* data, device const uint* offs, device const uint* lens,
                              device const uint* dictCodes, constant DistinctHtArgs& args, uint row, uint g) {
    if (args.isDict) {
        return agg_mix(g ^ agg_mix(dictCodes[row] * 2654435761u));
    }
    if (args.isVarchar) {
        uint idx = dictCodes ? dictCodes[row] : row;
        uint start = offs[idx];
        uint len = lens ? lens[idx] : (offs[idx + 1u] - start);
        uint h = 2166136261u ^ g;
        for (uint p = 0u; p < len; ++p) h = (h ^ data[start + p]) * 16777619u;
        return agg_mix(h ^ (len * 2654435761u));
    }
    MetalI128 kv = agg_key(data, args.dtype, row, true);
    return agg_mix(g ^ agg_mix(uint(kv.lo)) ^ agg_mix(uint(kv.lo >> 32)) ^ agg_mix(uint(kv.hi)));
}

inline bool distinct_val_eq(device const uchar* data, device const uint* offs, device const uint* lens,
                            device const uint* dictCodes, constant DistinctHtArgs& args, uint a, uint b) {
    if (args.isDict) {
        return dictCodes[a] == dictCodes[b];
    }
    if (args.isVarchar) {
        uint ia = dictCodes ? dictCodes[a] : a;
        uint ib = dictCodes ? dictCodes[b] : b;
        uint sa = offs[ia], sb = offs[ib];
        uint la = lens ? lens[ia] : (offs[ia + 1u] - sa);
        uint lb = lens ? lens[ib] : (offs[ib + 1u] - sb);
        if (la != lb) return false;
        for (uint p = 0u; p < la; ++p) if (data[sa + p] != data[sb + p]) return false;
        return true;
    }
    MetalI128 ka = agg_key(data, args.dtype, a, true);
    MetalI128 kb = agg_key(data, args.dtype, b, true);
    return ka.lo == kb.lo && ka.hi == kb.hi;
}

kernel void agg_distinct_ht(device const uchar* data [[buffer(0)]],
                            device const uint* offs [[buffer(1)]],
                            device const uint* lens [[buffer(2)]],
                            device const uint* dictCodes [[buffer(3)]],
                            device const uint* validity [[buffer(4)]],
                            device const uint* filter [[buffer(5)]],
                            device const uint* globalMask [[buffer(6)]],
                            device const uint* rowGroup [[buffer(7)]],
                            device atomic_uint* htRep [[buffer(8)]],
                            device atomic_uint* groupCounts [[buffer(9)]],
                            device atomic_uint* overflowFlag [[buffer(10)]],
                            constant DistinctHtArgs& args [[buffer(11)]],
                            uint row [[thread_position_in_grid]]) {
    if (row >= args.rows) return;
    if (atomic_load_explicit(overflowFlag, memory_order_relaxed)) return;
    if ((args.flags & 4u) && !agg_bit(globalMask, row)) return;
    if ((args.flags & 2u) && !agg_bit(filter, row)) return;
    if ((args.flags & 1u) && !agg_bit(validity, row)) return;
    if (dictCodes && dictCodes[row] == 0xffffffffu) return;
    uint g = (args.flags & 8u) ? rowGroup[row] : 0u;
    if (g >= args.groups) return;
    uint mask = args.htSlots - 1u;
    uint cur = distinct_val_hash(data, offs, lens, dictCodes, args, row, g) & mask;
    for (uint probe = 0u; probe < 128u; ++probe) {
        uint owner = atomic_load_explicit(htRep + cur, memory_order_relaxed);
        if (owner == 0u) {
            uint expected = 0u;
            while (!atomic_compare_exchange_weak_explicit(htRep + cur, &expected, row + 1u,
                                                          memory_order_relaxed, memory_order_relaxed) && expected == 0u) {}
            if (expected == 0u) {
                atomic_fetch_add_explicit(groupCounts + g, 1u, memory_order_relaxed);
                return;
            }
            owner = expected;
        }
        uint other = owner - 1u;
        uint og = (args.flags & 8u) ? rowGroup[other] : 0u;
        if (og == g && distinct_val_eq(data, offs, lens, dictCodes, args, other, row)) return;
        cur = (cur + 1u) & mask;
    }
    atomic_store_explicit(overflowFlag, 1u, memory_order_relaxed);
}

inline int agg_str_cmp_rows(device const uchar* data, device const uint* offs, device const uint* lens,
                            device const uint* dictCodes, uint a, uint b) {
    uint ia = dictCodes ? dictCodes[a] : a;
    uint ib = dictCodes ? dictCodes[b] : b;
    uint sa = offs[ia], sb = offs[ib];
    uint la = lens ? lens[ia] : (offs[ia + 1u] - sa);
    uint lb = lens ? lens[ib] : (offs[ib + 1u] - sb);
    uint mn = min(la, lb);
    for (uint p = 0u; p < mn; ++p) {
        int d = int(data[sa + p]) - int(data[sb + p]);
        if (d != 0) return d;
    }
    return int(la > lb) - int(la < lb);
}

kernel void agg_varchar_win(device const uchar* data [[buffer(0)]],
                            device const uint* offs [[buffer(1)]],
                            device const uint* lens [[buffer(2)]],
                            device const uint* dictCodes [[buffer(3)]],
                            device const uint* validity [[buffer(4)]],
                            device const uint* filter [[buffer(5)]],
                            device const uint* globalMask [[buffer(6)]],
                            device const uint* indices [[buffer(7)]],
                            device const uint2* ranges [[buffer(8)]],
                            device int* winnersOut [[buffer(9)]],
                            constant AggArgs& args [[buffer(10)]],
                            uint gid [[thread_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
    threadgroup int tree[256];
    uint group = gid / args.workers;
    uint localLane = gid % args.workers;
    int best = -1;
    if (group < args.groups) {
        uint2 bounds = (args.flags & 8u) ? ranges[group] : uint2(0u, args.rows);
        for (uint pos = bounds.x + localLane; pos < bounds.y; pos += args.workers) {
            uint row = (args.flags & 8u) ? indices[pos] : pos;
            if ((args.flags & 4u) && !agg_bit(globalMask, row)) continue;
            if ((args.flags & 2u) && !agg_bit(filter, row)) continue;
            if ((args.flags & 1u) && !agg_bit(validity, row)) continue;
            if (dictCodes && dictCodes[row] == 0xffffffffu) continue;
            if (best < 0) {
                best = int(row);
            } else if (args.op == 5u) {
                if (agg_str_cmp_rows(data, offs, lens, dictCodes, row, uint(best)) < 0) best = int(row);
            } else if (args.op == 6u) {
                if (agg_str_cmp_rows(data, offs, lens, dictCodes, row, uint(best)) > 0) best = int(row);
            } else if (args.op == 28u) {
                if (int(row) > best) best = int(row);
            } else {
                // FIRST / ANY_VALUE: deterministic lowest row_id
                if (int(row) < best) best = int(row);
            }
        }
    }
    tree[lane] = best;
    for (uint step = args.workers >> 1u; step; step >>= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (localLane < step) {
            int rhs = tree[lane + step];
            if (rhs >= 0) {
                if (best < 0) best = rhs;
                else if (args.op == 5u) {
                    if (agg_str_cmp_rows(data, offs, lens, dictCodes, uint(rhs), uint(best)) < 0) best = rhs;
                } else if (args.op == 6u) {
                    if (agg_str_cmp_rows(data, offs, lens, dictCodes, uint(rhs), uint(best)) > 0) best = rhs;
                } else if (args.op == 28u) {
                    if (rhs > best) best = rhs;
                } else {
                    if (rhs < best) best = rhs;
                }
            }
            tree[lane] = best;
        }
    }
    if (localLane == 0u && group < args.groups) winnersOut[group] = best;
}

// ============================================================================
// Extended Grouped & Ungrouped CSR Aggregate Compute Shaders
// (metal_agg_ext.mm -> Metal GPU; SoftF64 + bit-exact sqrt + MetalI128 + HLL++)
// ============================================================================
struct AggExtColDesc {
    ulong data;
    ulong offs;
    ulong lens;
    ulong valid;
    ulong codes;
    ulong dictValid;
    ulong indexedIds;
    uint dtype;
    uint isDict;
    uint dictCard;
    uint isConstNull;
    uint valTransform;
    uint hasIndexed;
};

struct AggExtCsrCfg {
    uint groups;
    uint workers;
    uint op;
    uint outDtype;
    uint hasAggMask;
    uint hasOrd;
    uint allowNullVal;
    uint hasValidOut;
    AggExtColDesc valCol;
    AggExtColDesc ordCol;
};

constant long kAextI64Max = 9223372036854775807l;
constant long kAextI64Min = (-9223372036854775807l - 1l);
constant long kAextUsPerDay = 86400000000l;
constant long kAextTimeTzBias = 57599l;

inline bool aextBit(device const ulong *bits, uint r) {
    return ((bits[r >> 6u] >> (r & 63u)) & 1ul) != 0ul;
}

inline bool aextSf64IsFinite(SoftF64 x) {
    return (x.bits & ~sf64_sign) < sf64_inf;
}

inline SoftF64 aextSf64Canon(SoftF64 x) {
    ulong m = x.bits & ~sf64_sign;
    if (m == 0ul) return SoftF64{0ul};
    if (m > sf64_inf) return SoftF64{sf64_nan};
    return x;
}

// Bit-exact IEEE-754 binary64 round-to-nearest-even restoring square root (zero double).
inline SoftF64 aextSf64Sqrt(SoftF64 x) {
    ulong mag = x.bits & ~sf64_sign;
    bool neg = (x.bits & sf64_sign) != 0ul;
    if (mag > sf64_inf) return SoftF64{sf64_nan};
    if (mag == 0ul) return x;
    if (neg) return SoftF64{sf64_nan};
    if (mag == sf64_inf) return SoftF64{sf64_inf};
    Sf64Finite f = sf64_unpack(mag);
    int odd = f.exponent & 1;
    int outExp = (f.exponent - odd) / 2;
    ulong m = f.sig << uint(odd);
    ulong rem = 0ul, q = 0ul;
    for (int i = 53; i >= 0; --i) {
        ulong b2 = (i >= 27) ? ((m >> uint(2 * i - 54)) & 3ul) : 0ul;
        rem = (rem << 2u) | b2;
        ulong trial = (q << 2u) | 1ul;
        q <<= 1u;
        if (rem >= trial) { rem -= trial; q |= 1ul; }
    }
    return sf64_pack(0ul, outExp, (q << 2u) | ulong(rem != 0ul));
}

inline bool aextResolveRow(AggExtColDesc c, uint r, thread uint &entryOut) {
    if (c.isConstNull) return false;
    uint rr = r;
    if (c.hasIndexed) {
        int mapped = ((device const int *)c.indexedIds)[r];
        if (mapped < 0) return false;
        rr = uint(mapped);
    }
    if (c.valid && !aextBit((device const ulong *)c.valid, rr)) return false;
    if (c.isDict) {
        uint code = ((device const uint *)c.codes)[rr];
        if (code == 0xFFFFFFFFu || code >= c.dictCard) return false;
        if (c.dictValid && !aextBit((device const ulong *)c.dictValid, code)) return false;
        entryOut = code;
    } else {
        entryOut = rr;
    }
    return true;
}

inline bool aextReadStr(AggExtColDesc c, uint r, device const uchar * thread &ptrOut, thread uint &lenOut) {
    uint e = 0u;
    if (!aextResolveRow(c, r, e)) return false;
    device const uint *offs = (device const uint *)c.offs;
    uint o = offs[e];
    uint l = c.lens ? ((device const uint *)c.lens)[e] : (offs[e + 1u] - o);
    if (l > 0u && !c.data) return false;
    ptrOut = (l > 0u) ? ((device const uchar *)c.data + o) : nullptr;
    lenOut = l;
    return true;
}

inline bool aextReadI128(AggExtColDesc c, uint r, thread MetalI128 &outVal) {
    if (c.valTransform != 0u) {
        device const uchar *sp = nullptr; uint sl = 0u;
        if (!aextReadStr(c, r, sp, sl)) return false;
        if (c.valTransform == 2u) { outVal = i128_from_u64(ulong(sl)); return true; }
        ulong cp = 0ul;
        for (uint i = 0u; i < sl; ++i) if ((sp[i] & 0xC0u) != 0x80u) ++cp;
        outVal = i128_from_u64(cp);
        return true;
    }
    uint e = 0u;
    if (!aextResolveRow(c, r, e)) return false;
    device const uchar *p = (device const uchar *)c.data;
    switch (c.dtype) {
        case 10u: outVal = i128_from_i64(p[e] != 0u ? 1l : 0l); return true;
        case 0u:  outVal = i128_from_i64(long(((device const char *)p)[e])); return true;
        case 1u:  outVal = i128_from_i64(long(((device const short *)p)[e])); return true;
        case 2u:  outVal = i128_from_i64(long(((device const int *)p)[e])); return true;
        case 3u:  outVal = i128_from_i64(((device const long *)p)[e]); return true;
        case 4u:  outVal = i128_from_u64(ulong(p[e])); return true;
        case 5u:  outVal = i128_from_u64(ulong(((device const ushort *)p)[e])); return true;
        case 6u:  outVal = i128_from_u64(ulong(((device const uint *)p)[e])); return true;
        case 7u:  outVal = i128_from_u64(((device const ulong *)p)[e]); return true;
        case 12u: outVal = ((device const MetalI128 *)p)[e]; return true;
        default:  return false;
    }
}

inline bool aextReadF64(AggExtColDesc c, uint r, thread SoftF64 &outVal) {
    if (c.valTransform != 0u) {
        MetalI128 iv;
        if (!aextReadI128(c, r, iv)) return false;
        outVal = agg_double(iv); return true;
    }
    uint e = 0u;
    if (!aextResolveRow(c, r, e)) return false;
    device const uchar *p = (device const uchar *)c.data;
    if (c.dtype == 8u) { outVal = f64_from_f32(((device const float *)p)[e]); return true; }
    if (c.dtype == 9u) { outVal = SoftF64{((device const ulong *)p)[e]}; return true; }
    if (c.dtype == 7u) { outVal = f64_from_u64(((device const ulong *)p)[e]); return true; }
    MetalI128 iv;
    if (!aextReadI128(c, r, iv)) return false;
    outVal = agg_double(iv); return true;
}

inline int aextCmpRowsNonNull(AggExtColDesc c, uint r0, uint r1) {
    uint dt = (c.valTransform != 0u) ? 3u : c.dtype;
    if (dt == 11u) {
        device const uchar *a = nullptr; device const uchar *b = nullptr;
        uint la = 0u, lb = 0u;
        aextReadStr(c, r0, a, la); aextReadStr(c, r1, b, lb);
        uint mn = min(la, lb);
        for (uint i = 0u; i < mn; ++i) {
            if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
        }
        return int(la > lb) - int(la < lb);
    }
    if (dt == 8u || dt == 9u) {
        SoftF64 a = {0ul}, b = {0ul};
        aextReadF64(c, r0, a); aextReadF64(c, r1, b);
        return f64_cmp_total_order(a, b);
    }
    MetalI128 a = {0ul, 0l}, b = {0ul, 0l};
    aextReadI128(c, r0, a); aextReadI128(c, r1, b);
    return i128_cmp(a, b);
}

inline void aextZeroOut(device uchar *outData, uint dt, uint g) {
    switch (dt) {
        case 0u: case 4u: case 10u: outData[g] = 0u; break;
        case 1u: case 5u: ((device ushort *)outData)[g] = 0u; break;
        case 2u: case 6u: case 8u: ((device uint *)outData)[g] = 0u; break;
        case 12u: ((device MetalI128 *)outData)[g] = MetalI128{0ul, 0l}; break;
        default: ((device ulong *)outData)[g] = 0ul; break;
    }
}

inline void aextWriteIntOut(device uchar *outData, uint dt, uint g, MetalI128 v) {
    switch (dt) {
        case 10u: outData[g] = (v.lo != 0ul || v.hi != 0l) ? 1u : 0u; break;
        case 0u:  ((device char *)outData)[g] = char(v.lo); break;
        case 4u:  outData[g] = uchar(v.lo); break;
        case 1u:  ((device short *)outData)[g] = short(v.lo); break;
        case 5u:  ((device ushort *)outData)[g] = ushort(v.lo); break;
        case 2u:  ((device int *)outData)[g] = int(v.lo); break;
        case 6u:  ((device uint *)outData)[g] = uint(v.lo); break;
        case 3u:  ((device long *)outData)[g] = as_type<long>(v.lo); break;
        case 7u:  ((device ulong *)outData)[g] = v.lo; break;
        case 12u: ((device MetalI128 *)outData)[g] = v; break;
        case 8u:  ((device float *)outData)[g] = f64_to_f32(agg_double(v)); break;
        case 9u:  ((device ulong *)outData)[g] = agg_double(v).bits; break;
        default: break;
    }
}

inline void aextWriteF64Out(device uchar *outData, uint dt, uint g, SoftF64 v) {
    if (dt == 8u) ((device float *)outData)[g] = f64_to_f32(v);
    else ((device ulong *)outData)[g] = v.bits;
}

inline long aextAverageTicks(MetalI128 sum, ulong count) {
    bool neg = (sum.hi < 0l);
    MetalI128 mag = neg ? i128_neg(sum) : sum;
    MetalI128 rem; bool ovf = false;
    MetalI128 q = u128_divmod(mag, i128_from_u64(count), rem, ovf);
    ulong res = neg ? (0ul - q.lo) : (q.lo + ulong(rem.lo > (count >> 1u)));
    return as_type<long>(res);
}

inline long aextNormalizeTimeTz(ulong bits) {
    long off = kAextTimeTzBias - long(bits & 0xFFFFFFul);
    long utc = long(bits >> 24u) - off * 1000000l;
    long t = utc % kAextUsPerDay;
    return (t < 0l) ? (t + kAextUsPerDay) : t;
}

inline ulong aextEncodeTimeTzUtc(long ticks) {
    return (as_type<ulong>(ticks) << 24u) | ulong(kAextTimeTzBias);
}

struct AextIvSum { int months; int days; long micros; };

inline bool aextCheckedAddI32(int a, int b, thread int &out) {
    long s = long(a) + long(b);
    if (s < -2147483648l || s > 2147483647l) return false;
    out = int(s); return true;
}

inline bool aextCheckedAddI64(long a, long b, thread long &out) {
    if ((b > 0l && a > kAextI64Max - b) || (b < 0l && a < kAextI64Min - b)) return false;
    out = as_type<long>(as_type<ulong>(a) + as_type<ulong>(b)); return true;
}

inline bool aextCheckedMulI64(long a, long b, thread long &out) {
    bool ovf = false;
    MetalI128 p = i128_mul(i128_from_i64(a), i128_from_i64(b), ovf);
    if (ovf || p.hi != (as_type<long>(p.lo) >> 63)) return false;
    out = as_type<long>(p.lo); return true;
}

inline bool aextAddInterval(thread AextIvSum &sum, MetalI128 iv) {
    long up = long(as_type<ulong>(iv.hi) >> 32u);
    long mo = (iv.hi < 0l) ? (up - 4294967296l) : up;
    long da = long(uint(iv.hi)) - 2147483648l;
    long mi = (iv.lo >= (1ul << 63u)) ? long(iv.lo - (1ul << 63u)) : (kAextI64Min + long(iv.lo));
    AextIvSum nxt;
    if (!aextCheckedAddI32(sum.months, int(mo), nxt.months) ||
        !aextCheckedAddI32(sum.days, int(da), nxt.days) ||
        !aextCheckedAddI64(sum.micros, mi, nxt.micros)) return false;
    sum = nxt; return true;
}

inline bool aextAverageInterval(AextIvSum sum, ulong count, thread MetalI128 &out) {
    if (count == 0ul || count > 0xFFFFFFFFul) return false;
    long n = long(count);
    long monthDays = (long(sum.months) % n) * 30l;
    long days = long(sum.days) / n + monthDays / n;
    long dayRem = long(sum.days) % n + monthDays % n;
    long carry = 0l;
    if (!aextCheckedMulI64(dayRem, kAextUsPerDay, carry)) return false;
    long micros = 0l;
    if (!aextCheckedAddI64(sum.micros / n, sum.micros % n, micros) ||
        !aextCheckedAddI64(micros, carry / n, micros) ||
        days < -2147483648l || days > 2147483647l) return false;
    long bdays = long(int(days)) + 2147483648l;
    out = MetalI128{as_type<ulong>(micros) ^ (1ul << 63u), long(int(long(sum.months) / n)) * 4294967296l + bdays};
    return true;
}

inline ulong aextMurmur64(ulong x) {
    x ^= x >> 32u; x *= 0xD6E8FEB86659FD93ul;
    x ^= x >> 32u; x *= 0xD6E8FEB86659FD93ul;
    return x ^ (x >> 32u);
}

inline ulong aextHashBytes64(device const uchar *p, uint len) {
    ulong h = 0xE17A1465ul ^ (ulong(len) * 0xC6A4A7935BD1E995ul);
    uint pos = 0u;
    for (; pos + 8u <= len; pos += 8u) {
        ulong w = ulong(p[pos]) | (ulong(p[pos + 1u]) << 8u) | (ulong(p[pos + 2u]) << 16u) |
                  (ulong(p[pos + 3u]) << 24u) | (ulong(p[pos + 4u]) << 32u) |
                  (ulong(p[pos + 5u]) << 40u) | (ulong(p[pos + 6u]) << 48u) |
                  (ulong(p[pos + 7u]) << 56u);
        h = (h ^ w) * 0xD6E8FEB86659FD93ul;
    }
    uint rem = len - pos;
    if (rem > 0u) {
        ulong hr = 0ul;
        for (uint k = 0u; k < rem; ++k) hr |= ulong(p[pos + k]) << (k << 3u);
        h = (h ^ hr) * 0xD6E8FEB86659FD93ul;
    }
    return aextMurmur64(h);
}

inline bool aextDuckDbHashRow(AggExtColDesc c, uint r, thread ulong &hOut) {
    if (c.dtype == 11u && c.valTransform == 0u) {
        device const uchar *sp = nullptr; uint sl = 0u;
        if (!aextReadStr(c, r, sp, sl)) return false;
        hOut = aextHashBytes64(sp, sl);
        return true;
    }
    uint e = 0u;
    if (!aextResolveRow(c, r, e)) return false;
    device const uchar *p = (device const uchar *)c.data;
    switch (c.dtype) {
        case 10u: hOut = aextMurmur64(ulong(uint(int(p[e] != 0u ? 1 : 0)))); return true;
        case 0u:  hOut = aextMurmur64(ulong(uint(int(((device const char *)p)[e])))); return true;
        case 1u:  hOut = aextMurmur64(ulong(uint(int(((device const short *)p)[e])))); return true;
        case 2u:  hOut = aextMurmur64(ulong(uint(((device const int *)p)[e]))); return true;
        case 3u:  hOut = aextMurmur64(as_type<ulong>(((device const long *)p)[e])); return true;
        case 4u:  hOut = aextMurmur64(ulong(p[e])); return true;
        case 5u:  hOut = aextMurmur64(ulong(((device const ushort *)p)[e])); return true;
        case 6u:  hOut = aextMurmur64(ulong(((device const uint *)p)[e])); return true;
        case 7u:  hOut = aextMurmur64(((device const ulong *)p)[e]); return true;
        case 12u: {
            MetalI128 v = ((device const MetalI128 *)p)[e];
            hOut = aextMurmur64(v.lo) ^ aextMurmur64(as_type<ulong>(v.hi));
            return true;
        }
        case 8u: {
            uint b = ((device const uint *)p)[e], mag = b & 0x7FFFFFFFu;
            if (mag == 0u) b = 0u;
            else if (mag > 0x7F800000u) b = 0x7FC00000u;
            hOut = aextMurmur64(ulong(b)); return true;
        }
        case 9u: {
            ulong b = ((device const ulong *)p)[e], mag = b & ~sf64_sign;
            if (mag == 0ul) b = 0ul;
            else if (mag > sf64_inf) b = sf64_nan;
            hOut = aextMurmur64(b); return true;
        }
        default: return false;
    }
}

inline bool aextWinBetter(AggExtColDesc cmpCol, uint op, int rA, uint pA, int rB, uint pB) {
    if (rA < 0) return false;
    if (rB < 0) return true;
    if (op == 0u || op == 2u) return pA < pB;
    if (op == 1u) return pA > pB;
    int c = aextCmpRowsNonNull(cmpCol, uint(rA), uint(rB));
    bool isMax = (op == 4u || op == 6u || op == 8u);
    if (c != 0) return isMax ? (c > 0) : (c < 0);
    return pA < pB;
}

kernel void agg_ext_group_winners(device const uint *grpOffsets [[buffer(0)]],
                                  device const uint *grpRows [[buffer(1)]],
                                  device const ulong *aggMask [[buffer(2)]],
                                  device int *winnersOut [[buffer(3)]],
                                  constant AggExtCsrCfg &cfg [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
    threadgroup int tgRow[256];
    threadgroup uint tgPos[256];
    uint group = gid / cfg.workers;
    uint localLane = gid % cfg.workers;
    bool isArg = (cfg.op >= 5u && cfg.op <= 8u);
    AggExtColDesc cmpCol = isArg ? cfg.ordCol : cfg.valCol;
    int bestRow = -1;
    uint bestPos = (cfg.op == 1u) ? 0u : 0xFFFFFFFFu;
    if (group < cfg.groups) {
        uint st = grpOffsets[group], en = grpOffsets[group + 1u];
        for (uint pos = st + localLane; pos < en; pos += cfg.workers) {
            uint r = grpRows[pos];
            if (cfg.hasAggMask && !aextBit(aggMask, r)) continue;
            if (cfg.op == 0u) { bestRow = int(r); bestPos = pos; break; }
            if (cfg.op == 1u) { bestRow = int(r); bestPos = pos; continue; }
            uint dummy = 0u;
            if (cfg.op == 2u) {
                if (aextResolveRow(cfg.valCol, r, dummy)) { bestRow = int(r); bestPos = pos; break; }
                continue;
            }
            if (!aextResolveRow(cmpCol, r, dummy)) continue;
            if (isArg && !cfg.allowNullVal && !aextResolveRow(cfg.valCol, r, dummy)) continue;
            if (aextWinBetter(cmpCol, cfg.op, int(r), pos, bestRow, bestPos)) {
                bestRow = int(r); bestPos = pos;
            }
        }
    }
    tgRow[lane] = bestRow;
    tgPos[lane] = bestPos;
    for (uint step = cfg.workers >> 1u; step != 0u; step >>= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (localLane < step) {
            int rhsRow = tgRow[lane + step];
            uint rhsPos = tgPos[lane + step];
            if (aextWinBetter(cmpCol, cfg.op, rhsRow, rhsPos, bestRow, bestPos)) {
                bestRow = rhsRow; bestPos = rhsPos;
            }
            tgRow[lane] = bestRow;
            tgPos[lane] = bestPos;
        }
    }
    if (localLane == 0u && group < cfg.groups) winnersOut[group] = bestRow;
}

struct AextBasicLane { ulong lo; ulong hi; ulong cnt; };

kernel void agg_ext_group_basic(device const uint *grpOffsets [[buffer(0)]],
                                device const uint *grpRows [[buffer(1)]],
                                device const ulong *aggMask [[buffer(2)]],
                                device uchar *outData [[buffer(3)]],
                                device atomic_uint *outValidU32 [[buffer(4)]],
                                device atomic_uint *anyNullFlag [[buffer(5)]],
                                device atomic_uint *errCode [[buffer(6)]],
                                constant AggExtCsrCfg &cfg [[buffer(7)]],
                                uint gid [[thread_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
    threadgroup AextBasicLane tg[256];
    uint group = gid / cfg.workers;
    uint localLane = gid % cfg.workers;
    bool seqOnly = (cfg.op == 3u || cfg.op == 5u || cfg.op == 16u || cfg.op == 17u || cfg.op == 18u);
    if (seqOnly) {
        if (group >= cfg.groups || localLane != 0u) return;
        uint st = grpOffsets[group], en = grpOffsets[group + 1u];
        ulong cnt = 0ul;
        if (cfg.op == 3u || cfg.op == 5u) {
            MetalI128 sum = {0ul, 0l};
            for (uint pos = st; pos < en; ++pos) {
                uint r = grpRows[pos];
                if (cfg.hasAggMask && !aextBit(aggMask, r)) continue;
                MetalI128 v;
                if (!aextReadI128(cfg.valCol, r, v)) continue;
                bool ovf = false;
                sum = i128_add(sum, v, ovf);
                if (ovf) { atomic_store_explicit(&errCode[0], 1u, memory_order_relaxed); return; }
                ++cnt;
            }
            if (cnt == 0ul) {
                aextZeroOut(outData, cfg.outDtype, group);
                atomic_store_explicit(&anyNullFlag[0], 1u, memory_order_relaxed);
            } else {
                if (cfg.op == 5u) aextWriteF64Out(outData, cfg.outDtype, group, f64_div(agg_double(sum), f64_from_u64(cnt)));
                else aextWriteIntOut(outData, cfg.outDtype, group, sum);
                if (cfg.hasValidOut) atomic_fetch_or_explicit(&outValidU32[group >> 5u], 1u << (group & 31u), memory_order_relaxed);
            }
        } else if (cfg.op == 16u) {
            AextIvSum sum = {0, 0, 0l};
            for (uint pos = st; pos < en; ++pos) {
                uint r = grpRows[pos];
                if (cfg.hasAggMask && !aextBit(aggMask, r)) continue;
                uint e = 0u;
                if (!aextResolveRow(cfg.valCol, r, e)) continue;
                if (!aextAddInterval(sum, ((device const MetalI128 *)cfg.valCol.data)[e])) {
                    atomic_store_explicit(&errCode[0], 1u, memory_order_relaxed); return;
                }
                ++cnt;
            }
            if (cnt == 0ul) {
                aextZeroOut(outData, cfg.outDtype, group);
                atomic_store_explicit(&anyNullFlag[0], 1u, memory_order_relaxed);
            } else {
                MetalI128 outIv = {0ul, 0l};
                if (!aextAverageInterval(sum, cnt, outIv)) {
                    atomic_store_explicit(&errCode[0], 1u, memory_order_relaxed); return;
                }
                ((device MetalI128 *)outData)[group] = outIv;
                if (cfg.hasValidOut) atomic_fetch_or_explicit(&outValidU32[group >> 5u], 1u << (group & 31u), memory_order_relaxed);
            }
        } else {
            // FSUM (17) / FAVG (18): exact DuckDB Kahan State + Finalize merge
            SoftF64 val = {0ul}, err = {0ul};
            for (uint pos = st; pos < en; ++pos) {
                uint r = grpRows[pos];
                if (cfg.hasAggMask && !aextBit(aggMask, r)) continue;
                SoftF64 x;
                if (!aextReadF64(cfg.valCol, r, x)) continue;
                SoftF64 diff = f64_sub(x, err);
                SoftF64 nxt = f64_add(val, diff);
                err = f64_sub(f64_sub(nxt, val), diff);
                val = nxt;
                ++cnt;
            }
            if (cnt == 0ul) {
                aextZeroOut(outData, cfg.outDtype, group);
                atomic_store_explicit(&anyNullFlag[0], 1u, memory_order_relaxed);
            } else {
                SoftF64 mv = {0ul}, me = {0ul};
                SoftF64 d0 = f64_sub(val, me), n0 = f64_add(mv, d0); me = f64_sub(f64_sub(n0, mv), d0); mv = n0;
                SoftF64 d1 = f64_sub(err, me), n1 = f64_add(mv, d1); me = f64_sub(f64_sub(n1, mv), d1); mv = n1;
                SoftF64 res = (cfg.op == 18u) ? f64_add(f64_div(mv, f64_from_u64(cnt)), f64_div(me, f64_from_u64(cnt))) : mv;
                aextWriteF64Out(outData, cfg.outDtype, group, aextSf64Canon(res));
                if (cfg.hasValidOut) atomic_fetch_or_explicit(&outValidU32[group >> 5u], 1u << (group & 31u), memory_order_relaxed);
            }
        }
        return;
    }

    AextBasicLane acc = {0ul, 0ul, 0ul};
    if (cfg.op == 9u) acc.lo = 0x3FF0000000000000ul;
    else if (cfg.op == 10u) { acc.lo = ~0ul; acc.hi = ~0ul; }
    else if (cfg.op == 13u) acc.lo = 1ul;
    if (group < cfg.groups) {
        uint st = grpOffsets[group], en = grpOffsets[group + 1u];
        for (uint pos = st + localLane; pos < en; pos += cfg.workers) {
            uint r = grpRows[pos];
            if (cfg.hasAggMask && !aextBit(aggMask, r)) continue;
            if (cfg.op == 0u) { ++acc.cnt; continue; }
            if (cfg.op == 1u) { uint d = 0u; if (aextResolveRow(cfg.valCol, r, d)) ++acc.cnt; continue; }
            if (cfg.op >= 7u && cfg.op <= 9u) {
                SoftF64 x;
                if (!aextReadF64(cfg.valCol, r, x)) continue;
                acc.lo = (cfg.op == 9u) ? f64_mul(SoftF64{acc.lo}, x).bits : f64_add(SoftF64{acc.lo}, x).bits;
                ++acc.cnt;
            } else {
                MetalI128 v;
                if (!aextReadI128(cfg.valCol, r, v)) continue;
                if (cfg.op == 15u) v = i128_from_i64(aextNormalizeTimeTz(v.lo));
                if (cfg.op == 2u || cfg.op == 4u || cfg.op == 6u || cfg.op == 15u) {
                    MetalI128 s = i128_add(u128_words(acc.lo, acc.hi), v);
                    acc.lo = s.lo; acc.hi = as_type<ulong>(s.hi);
                } else if (cfg.op == 10u) { acc.lo &= v.lo; acc.hi &= as_type<ulong>(v.hi); }
                else if (cfg.op == 11u) { acc.lo |= v.lo; acc.hi |= as_type<ulong>(v.hi); }
                else if (cfg.op == 12u) { acc.lo ^= v.lo; acc.hi ^= as_type<ulong>(v.hi); }
                else if (cfg.op == 13u) { acc.lo &= ulong(v.lo != 0ul || v.hi != 0l); }
                else if (cfg.op == 14u) { acc.lo |= ulong(v.lo != 0ul || v.hi != 0l); }
                ++acc.cnt;
            }
        }
    }
    tg[lane] = acc;
    for (uint step = cfg.workers >> 1u; step != 0u; step >>= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (localLane < step) {
            AextBasicLane rhs = tg[lane + step];
            if (cfg.op == 0u || cfg.op == 1u) {
                acc.cnt += rhs.cnt;
            } else if (rhs.cnt != 0ul) {
                if (acc.cnt == 0ul) { acc = rhs; }
                else {
                    if (cfg.op == 7u || cfg.op == 8u) acc.lo = f64_add(SoftF64{acc.lo}, SoftF64{rhs.lo}).bits;
                    else if (cfg.op == 9u) acc.lo = f64_mul(SoftF64{acc.lo}, SoftF64{rhs.lo}).bits;
                    else if (cfg.op == 2u || cfg.op == 4u || cfg.op == 6u || cfg.op == 15u) {
                        MetalI128 s = i128_add(u128_words(acc.lo, acc.hi), u128_words(rhs.lo, rhs.hi));
                        acc.lo = s.lo; acc.hi = as_type<ulong>(s.hi);
                    } else if (cfg.op == 10u) { acc.lo &= rhs.lo; acc.hi &= rhs.hi; }
                    else if (cfg.op == 11u) { acc.lo |= rhs.lo; acc.hi |= rhs.hi; }
                    else if (cfg.op == 12u) { acc.lo ^= rhs.lo; acc.hi ^= rhs.hi; }
                    else if (cfg.op == 13u) { acc.lo &= rhs.lo; }
                    else if (cfg.op == 14u) { acc.lo |= rhs.lo; }
                    acc.cnt += rhs.cnt;
                }
            }
            tg[lane] = acc;
        }
    }
    if (localLane == 0u && group < cfg.groups) {
        if (cfg.op == 0u || cfg.op == 1u) {
            aextWriteIntOut(outData, cfg.outDtype, group, i128_from_u64(acc.cnt));
            if (cfg.hasValidOut) atomic_fetch_or_explicit(&outValidU32[group >> 5u], 1u << (group & 31u), memory_order_relaxed);
        } else if (acc.cnt == 0ul) {
            aextZeroOut(outData, cfg.outDtype, group);
            atomic_store_explicit(&anyNullFlag[0], 1u, memory_order_relaxed);
        } else {
            if (cfg.op == 7u || cfg.op == 9u) aextWriteF64Out(outData, cfg.outDtype, group, SoftF64{acc.lo});
            else if (cfg.op == 8u) aextWriteF64Out(outData, cfg.outDtype, group, f64_div(SoftF64{acc.lo}, f64_from_u64(acc.cnt)));
            else if (cfg.op == 4u) aextWriteF64Out(outData, cfg.outDtype, group, f64_div(agg_double(u128_words(acc.lo, acc.hi)), f64_from_u64(acc.cnt)));
            else if (cfg.op == 6u) aextWriteIntOut(outData, cfg.outDtype, group, i128_from_i64(aextAverageTicks(u128_words(acc.lo, acc.hi), acc.cnt)));
            else if (cfg.op == 15u) aextWriteIntOut(outData, cfg.outDtype, group, i128_from_i64(as_type<long>(aextEncodeTimeTzUtc(aextAverageTicks(u128_words(acc.lo, acc.hi), acc.cnt)))));
            else if (cfg.op == 13u || cfg.op == 14u) aextWriteIntOut(outData, cfg.outDtype, group, i128_from_i64(acc.lo != 0ul ? 1l : 0l));
            else aextWriteIntOut(outData, cfg.outDtype, group, u128_words(acc.lo, acc.hi));
            if (cfg.hasValidOut) atomic_fetch_or_explicit(&outValidU32[group >> 5u], 1u << (group & 31u), memory_order_relaxed);
        }
    }
}

struct AextWelfordState { ulong cnt, mx, my, m2x, m2y, cxy; };

inline AextWelfordState aextWelfordMerge(AextWelfordState a, AextWelfordState b, bool isBivar) {
    if (b.cnt == 0ul) return a;
    if (a.cnt == 0ul) return b;
    ulong tot = a.cnt + b.cnt;
    SoftF64 fa = f64_from_u64(a.cnt), fb = f64_from_u64(b.cnt), ft = f64_from_u64(tot);
    SoftF64 wB = f64_div(fb, ft);
    SoftF64 sc = f64_mul(fa, wB);
    SoftF64 dx = f64_sub(SoftF64{b.mx}, SoftF64{a.mx});
    AextWelfordState r;
    r.cnt = tot;
    r.mx = f64_add(SoftF64{a.mx}, f64_mul(dx, wB)).bits;
    r.m2x = f64_add(f64_add(SoftF64{a.m2x}, SoftF64{b.m2x}), f64_mul(f64_mul(dx, dx), sc)).bits;
    if (isBivar) {
        SoftF64 dy = f64_sub(SoftF64{b.my}, SoftF64{a.my});
        r.my = f64_add(SoftF64{a.my}, f64_mul(dy, wB)).bits;
        r.m2y = f64_add(f64_add(SoftF64{a.m2y}, SoftF64{b.m2y}), f64_mul(f64_mul(dy, dy), sc)).bits;
        r.cxy = f64_add(f64_add(SoftF64{a.cxy}, SoftF64{b.cxy}), f64_mul(f64_mul(dx, dy), sc)).bits;
    } else {
        r.my = 0ul; r.m2y = 0ul; r.cxy = 0ul;
    }
    return r;
}

kernel void agg_ext_group_welford(device const uint *grpOffsets [[buffer(0)]],
                                  device const uint *grpRows [[buffer(1)]],
                                  device const ulong *aggMask [[buffer(2)]],
                                  device uchar *outData [[buffer(3)]],
                                  device atomic_uint *outValidU32 [[buffer(4)]],
                                  device atomic_uint *anyNullFlag [[buffer(5)]],
                                  device atomic_uint *errCode [[buffer(6)]],
                                  constant AggExtCsrCfg &cfg [[buffer(7)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
    threadgroup AextWelfordState tg[256];
    uint group = gid / cfg.workers;
    uint localLane = gid % cfg.workers;
    bool isBivar = (cfg.op >= 4u);
    AextWelfordState st = {0ul, 0ul, 0ul, 0ul, 0ul, 0ul};
    if (group < cfg.groups) {
        uint beg = grpOffsets[group], en = grpOffsets[group + 1u];
        for (uint pos = beg + localLane; pos < en; pos += cfg.workers) {
            uint r = grpRows[pos];
            if (cfg.hasAggMask && !aextBit(aggMask, r)) continue;
            if (!isBivar) {
                SoftF64 x;
                if (!aextReadF64(cfg.valCol, r, x)) continue;
                ++st.cnt;
                SoftF64 d = f64_sub(x, SoftF64{st.mx});
                SoftF64 nm = f64_add(SoftF64{st.mx}, f64_div(d, f64_from_u64(st.cnt)));
                st.mx = nm.bits;
                st.m2x = f64_add(SoftF64{st.m2x}, f64_mul(d, f64_sub(x, nm))).bits;
            } else {
                SoftF64 y, x;
                if (!aextReadF64(cfg.valCol, r, y) || !aextReadF64(cfg.ordCol, r, x)) continue;
                ++st.cnt;
                SoftF64 fn = f64_from_u64(st.cnt);
                SoftF64 dx = f64_sub(x, SoftF64{st.mx}), dy = f64_sub(y, SoftF64{st.my});
                SoftF64 nmx = f64_add(SoftF64{st.mx}, f64_div(dx, fn));
                SoftF64 nmy = f64_add(SoftF64{st.my}, f64_div(dy, fn));
                SoftF64 dx2 = f64_sub(x, nmx), dy2 = f64_sub(y, nmy);
                st.mx = nmx.bits; st.my = nmy.bits;
                st.m2x = f64_add(SoftF64{st.m2x}, f64_mul(dx, dx2)).bits;
                st.m2y = f64_add(SoftF64{st.m2y}, f64_mul(dy, dy2)).bits;
                st.cxy = f64_add(SoftF64{st.cxy}, f64_mul(dx, dy2)).bits;
            }
        }
    }
    tg[lane] = st;
    for (uint step = cfg.workers >> 1u; step != 0u; step >>= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (localLane < step) {
            st = aextWelfordMerge(st, tg[lane + step], isBivar);
            tg[lane] = st;
        }
    }
    if (localLane == 0u && group < cfg.groups) {
        bool isSamp = (cfg.op == 0u || cfg.op == 2u || cfg.op == 6u);
        if (st.cnt == 0ul || (isSamp && st.cnt < 2ul)) {
            aextZeroOut(outData, cfg.outDtype, group);
            atomic_store_explicit(&anyNullFlag[0], 1u, memory_order_relaxed);
            return;
        }
        SoftF64 outV = {0ul};
        if (!isBivar) {
            if (st.cnt == 1ul) {
                outV = aextSf64IsFinite(SoftF64{st.mx}) ? SoftF64{0ul} : SoftF64{sf64_nan};
            } else {
                SoftF64 v = f64_div(SoftF64{st.m2x}, f64_from_u64(isSamp ? (st.cnt - 1ul) : st.cnt));
                if (f64_cmp_total_order(v, SoftF64{0ul}) < 0 &&
                    f64_cmp_total_order(v, SoftF64{0xbd719799812dea11ul}) > 0) v = SoftF64{0ul};
                outV = (cfg.op == 2u || cfg.op == 3u) ? aextSf64Sqrt(v) : v;
            }
        } else if (st.cnt == 1ul) {
            outV = (cfg.op == 4u || !aextSf64IsFinite(SoftF64{st.mx}) || !aextSf64IsFinite(SoftF64{st.my}))
                 ? SoftF64{sf64_nan} : SoftF64{0ul};
        } else if (cfg.op == 4u) {
            if (!aextSf64IsFinite(SoftF64{st.m2x}) || !aextSf64IsFinite(SoftF64{st.m2y}) || !aextSf64IsFinite(SoftF64{st.cxy})) {
                atomic_store_explicit(&errCode[0], 1u, memory_order_relaxed);
                return;
            }
            SoftF64 den = aextSf64Sqrt(f64_mul(SoftF64{st.m2x}, SoftF64{st.m2y}));
            outV = ((den.bits & ~sf64_sign) == 0ul || !aextSf64IsFinite(den))
                 ? SoftF64{sf64_nan} : f64_div(SoftF64{st.cxy}, den);
        } else {
            outV = f64_div(SoftF64{st.cxy}, f64_from_u64(isSamp ? (st.cnt - 1ul) : st.cnt));
        }
        aextWriteF64Out(outData, cfg.outDtype, group, outV);
        if (cfg.hasValidOut) atomic_fetch_or_explicit(&outValidU32[group >> 5u], 1u << (group & 31u), memory_order_relaxed);
    }
}

kernel void agg_ext_group_hll(device const uint *grpOffsets [[buffer(0)]],
                              device const uint *grpRows [[buffer(1)]],
                              device const ulong *aggMask [[buffer(2)]],
                              device uchar *outRegs [[buffer(3)]],
                              constant AggExtCsrCfg &cfg [[buffer(4)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tgRegs[64];
    if (group >= cfg.groups) return;
    atomic_store_explicit(&tgRegs[lane], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint st = grpOffsets[group], en = grpOffsets[group + 1u];
    for (uint pos = st + lane; pos < en; pos += 64u) {
        uint r = grpRows[pos];
        if (cfg.hasAggMask && !aextBit(aggMask, r)) continue;
        ulong h = 0ul;
        if (!aextDuckDbHashRow(cfg.valCol, r, h)) continue;
        uint regIdx = uint(h & 63ul);
        ulong shifted = (h >> 6u) | (1ul << 58u);
        uint z = uint(ctz(shifted)) + 1u;
        atomic_fetch_max_explicit(&tgRegs[regIdx], z, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    outRegs[group * 64u + lane] = uchar(atomic_load_explicit(&tgRegs[lane], memory_order_relaxed));
}
