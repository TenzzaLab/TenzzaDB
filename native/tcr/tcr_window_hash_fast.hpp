// SPDX-License-Identifier: Apache-2.0
// Included by tcr_window_bounded.hip before tcr_window_frames.hpp.
// Zero-sort fast paths for:
//   1. Global unordered FULL_PARTITION windows: OVER ()
//   2. Partitioned unordered FULL_PARTITION windows: OVER (PARTITION BY p) via L2-resident
//      hash-aggregate + portable SMEM pre-aggregation + O(1) broadcast probe
//   3. Partitioned QUALIFY ROW_NUMBER() OVER (PARTITION BY p ORDER BY o...) = 1 via single-pass
//      lock-free hash ARG_MIN/ARG_MAX (zero full-table sort, zero spin-locks)
// 100% portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

namespace tqex_tcr_win_ext {
namespace {

constexpr uint64_t kWinHashEmptyKey = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint32_t kWinHashCombSlots = 256u;
constexpr uint32_t kWinHashMultiCombSlots = 64u;
constexpr uint32_t kWinHashMaxBatch = 8u;
constexpr uint64_t kWinHashMaxProbe = 128ULL;
constexpr uint32_t kWinHashMaxBlocks = 2048u;

inline uint64_t WinNextPow2(uint64_t v) {
    if (v <= 1ULL) return 1ULL;
    --v;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    v |= v >> 32u;
    return v + 1ULL;
}

__device__ __forceinline__ uint64_t WinSplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__device__ __forceinline__ uint64_t WinAtomicAddU64(uint64_t *addr, uint64_t val) {
    return static_cast<uint64_t>(atomicAdd(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(val)));
}

__device__ __forceinline__ uint64_t WinAtomicCasU64(uint64_t *addr, uint64_t expected,
                                                    uint64_t desired) {
    return static_cast<uint64_t>(atomicCAS(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(expected),
                                           static_cast<unsigned long long>(desired)));
}

__device__ __forceinline__ uint64_t WinAtomicLoadU64(const uint64_t *addr) {
    return *reinterpret_cast<const volatile uint64_t *>(addr);
}

__device__ __forceinline__ uint32_t WinAtomicLoadU32(const uint32_t *addr) {
    return *reinterpret_cast<const volatile uint32_t *>(addr);
}

__device__ __forceinline__ void WinAtomicMinU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    if (val >= static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(uaddr)))
        return;
    atomicMin(uaddr, static_cast<unsigned long long>(val));
}

__device__ __forceinline__ void WinAtomicMaxU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    if (val <= static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(uaddr)))
        return;
    atomicMax(uaddr, static_cast<unsigned long long>(val));
}

__device__ __forceinline__ void WinAtomicAddF64(double *addr, double val) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600) || defined(__HIP_DEVICE_COMPILE__)
    atomicAdd(addr, val);
#else
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = *uaddr;
    unsigned long long assumed = 0ULL;
    do {
        assumed = old;
        const double next = __longlong_as_double(static_cast<long long>(assumed)) + val;
        old = atomicCAS(uaddr, assumed,
                        static_cast<unsigned long long>(__double_as_longlong(next)));
    } while (old != assumed);
#endif
}

__device__ __forceinline__ void WinAtomicAddI128(uint64_t *lo_ptr, uint64_t *hi_ptr,
                                                 TqexTcrI128 v) {
    const uint64_t old_lo = WinAtomicAddU64(lo_ptr, v.lo);
    const uint64_t carry = ((old_lo + v.lo) < old_lo) ? 1ULL : 0ULL;
    const uint64_t hi_delta = static_cast<uint64_t>(v.hi) + carry;
    if (hi_delta != 0ULL) WinAtomicAddU64(hi_ptr, hi_delta);
}

inline bool IsFixed64WinDType(int32_t dt) {
    return dt != TQEX_TCR_VARCHAR && dt != TQEX_TCR_I128;
}

inline bool IsFixed32WinDType(int32_t dt) {
    return dt == TQEX_TCR_I8 || dt == TQEX_TCR_I16 || dt == TQEX_TCR_I32 || dt == TQEX_TCR_U8 ||
           dt == TQEX_TCR_U16 || dt == TQEX_TCR_U32 || dt == TQEX_TCR_F32 || dt == TQEX_TCR_BOOL;
}

inline bool WinColMaybeNullable(const WinDeviceCol &col) {
    return col.valid_bits != nullptr || col.valid_u8 != nullptr || col.is_flex_str != 0u;
}

// ---------------------------------------------------------------------------
// Unified Partition Key Hash Extractor (1 fixed <=64b key or 2 non-null <=32b keys)
// ---------------------------------------------------------------------------

struct WinPartKeySpec {
    WinDeviceCol c0;
    WinDeviceCol c1;
    uint8_t mode; // 0 = single non-null, 1 = single nullable, 2 = pair32 non-null
};

inline bool TryBuildWinPartKeySpec(const WinDeviceCol *keys, uint32_t num_part_keys,
                                   WinPartKeySpec &out) {
    out = WinPartKeySpec{};
    if (num_part_keys == 1u) {
        if (!IsFixed64WinDType(keys[0].dtype)) return false;
        out.c0 = keys[0];
        out.mode = WinColMaybeNullable(keys[0]) ? 1u : 0u;
        return true;
    }
    if (num_part_keys == 2u) {
        if (!IsFixed32WinDType(keys[0].dtype) || !IsFixed32WinDType(keys[1].dtype)) return false;
        if (WinColMaybeNullable(keys[0]) || WinColMaybeNullable(keys[1])) return false;
        out.c0 = keys[0];
        out.c1 = keys[1];
        out.mode = 2u;
        return true;
    }
    return false;
}

__device__ __forceinline__ bool ExtractWinPartKey(const WinPartKeySpec &pk, uint64_t row,
                                                  uint64_t &key_out) {
    if (pk.mode == 1u && !WinColRowValid(pk.c0, row)) {
        key_out = 0ULL;
        return false; // NULL -> dedicated slot (ht_cap + 1)
    }
    if (pk.mode == 2u) {
        const uint64_t hi = EncodeWinColOrderU64(pk.c0, row) & 0xFFFFFFFFULL;
        const uint64_t lo = EncodeWinColOrderU64(pk.c1, row) & 0xFFFFFFFFULL;
        key_out = (hi << 32u) | lo;
        return true;
    }
    key_out = EncodeWinColOrderU64(pk.c0, row);
    return true;
}

__device__ __forceinline__ uint32_t InsertWinPartSlot(const WinPartKeySpec &pk, uint64_t row,
                                                      uint64_t *d_ht_keys, uint64_t ht_cap,
                                                      uint64_t max_probe, uint32_t *d_overflow) {
    uint64_t key = 0ULL;
    if (!ExtractWinPartKey(pk, row, key)) return static_cast<uint32_t>(ht_cap + 1ULL);
    if (key == kWinHashEmptyKey) return static_cast<uint32_t>(ht_cap);
    const uint64_t mask = ht_cap - 1ULL;
    uint64_t sl = WinSplitMix64(key) & mask;
    for (uint64_t step = 0ULL; step < max_probe; ++step) {
        const uint64_t cur = WinAtomicLoadU64(&d_ht_keys[sl]);
        if (cur == key) return static_cast<uint32_t>(sl);
        if (cur == kWinHashEmptyKey) {
            const uint64_t prev = WinAtomicCasU64(&d_ht_keys[sl], kWinHashEmptyKey, key);
            if (prev == kWinHashEmptyKey || prev == key) return static_cast<uint32_t>(sl);
        }
        sl = (sl + 1ULL) & mask;
    }
    atomicOr(d_overflow, 1u);
    return 0xFFFFFFFFu;
}

__device__ __forceinline__ uint32_t ProbeWinPartSlot(const WinPartKeySpec &pk, uint64_t row,
                                                     const uint64_t *d_ht_keys, uint64_t ht_cap,
                                                     uint64_t max_probe) {
    uint64_t key = 0ULL;
    if (!ExtractWinPartKey(pk, row, key)) return static_cast<uint32_t>(ht_cap + 1ULL);
    if (key == kWinHashEmptyKey) return static_cast<uint32_t>(ht_cap);
    const uint64_t mask = ht_cap - 1ULL;
    uint64_t sl = WinSplitMix64(key) & mask;
    for (uint64_t step = 0ULL; step < max_probe; ++step) {
        if (d_ht_keys[sl] == key) return static_cast<uint32_t>(sl);
        sl = (sl + 1ULL) & mask;
    }
    return 0xFFFFFFFFu;
}

// ---------------------------------------------------------------------------
// Unordered FULL_PARTITION Aggregate State & Finalizer
// ---------------------------------------------------------------------------

constexpr uint32_t kWinF64NaN = 1u;
constexpr uint32_t kWinF64PInf = 2u;
constexpr uint32_t kWinF64NInf = 4u;

struct alignas(8) WinHashAggSlot {
    uint64_t u0;      // count / i128.lo / min-max ord_key
    uint64_t u1;      // i128.hi
    uint64_t cnt;     // valid row count
    double f0;        // finite f64 sum
    uint32_t special; // kWinF64NaN | kWinF64PInf | kWinF64NInf
    uint32_t _pad;
};

struct WinHashAggItem {
    WinDeviceCol val_col;
    int32_t fn;
    int32_t out_dtype;
    uint8_t use_int_sum;
    uint8_t is_float_sum;
    uint8_t is_minmax;
    uint8_t _pad;
};

inline bool CanUseUnorderedAggFast(const TqexTcrWindowSpec &spec, const WinDeviceCol &val_col,
                                   const TqexTcrColumnView &dst) {
    if (spec.frame_kind != TQEX_WIN_FRAME_FULL_PARTITION || spec.num_order_keys != 0u) return false;
    switch (spec.func_kind) {
    case TQEX_WIN_COUNT_STAR:
    case TQEX_WIN_COUNT:
        return true;
    case TQEX_WIN_SUM_I128:
    case TQEX_WIN_SUM_F64:
    case TQEX_WIN_AVG:
        return val_col.dtype != TQEX_TCR_I128 && val_col.dtype != TQEX_TCR_VARCHAR &&
               dst.dtype != TQEX_TCR_VARCHAR;
    case TQEX_WIN_MIN:
    case TQEX_WIN_MAX:
        return IsFixed64WinDType(val_col.dtype) && IsFixed64WinDType(dst.dtype);
    default:
        return false;
    }
}

inline WinHashAggItem MakeWinHashAggItem(const TqexTcrWindowSpec &spec, const WinDeviceCol &val_col,
                                         const TqexTcrColumnView &dst) {
    WinHashAggItem it{};
    it.val_col = val_col;
    it.fn = spec.func_kind;
    it.out_dtype = dst.dtype;
    it.use_int_sum = IsIntegralSum(spec.func_kind, val_col.dtype) ? 1u : 0u;
    it.is_float_sum =
        ((spec.func_kind == TQEX_WIN_SUM_F64 || spec.func_kind == TQEX_WIN_AVG) && !it.use_int_sum)
            ? 1u
            : 0u;
    it.is_minmax = (spec.func_kind == TQEX_WIN_MIN || spec.func_kind == TQEX_WIN_MAX) ? 1u : 0u;
    return it;
}

__device__ __forceinline__ void InitWinHashSlot(WinHashAggSlot &s, int32_t fn) {
    s.u0 = (fn == TQEX_WIN_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    s.u1 = 0ULL;
    s.cnt = 0ULL;
    s.f0 = 0.0;
    s.special = 0u;
    s._pad = 0u;
}

__device__ __forceinline__ void AccumWinRowAtomic(const WinHashAggItem &it, uint64_t row,
                                                  WinHashAggSlot &dst) {
    if (it.fn == TQEX_WIN_COUNT_STAR) {
        WinAtomicAddU64(&dst.u0, 1ULL);
        return;
    }
    if (!WinColRowValid(it.val_col, row)) return;
    if (it.fn == TQEX_WIN_COUNT) {
        WinAtomicAddU64(&dst.u0, 1ULL);
        return;
    }
    if (it.use_int_sum) {
        const TqexTcrI128 v = LoadWinColAsI128(it.val_col, row);
        WinAtomicAddI128(&dst.u0, &dst.u1, v);
        WinAtomicAddU64(&dst.cnt, 1ULL);
        return;
    }
    if (it.is_float_sum) {
        const double v = LoadWinColAsDouble(it.val_col, row);
        if (tqex_semantics::IsNaNF64(v)) atomicOr(&dst.special, kWinF64NaN);
        else if (IsPosInfF64(v)) atomicOr(&dst.special, kWinF64PInf);
        else if (IsNegInfF64(v)) atomicOr(&dst.special, kWinF64NInf);
        else WinAtomicAddF64(&dst.f0, v);
        WinAtomicAddU64(&dst.cnt, 1ULL);
        return;
    }
    if (it.is_minmax) {
        const uint64_t k = EncodeWinColOrderU64(it.val_col, row);
        if (it.fn == TQEX_WIN_MIN) WinAtomicMinU64(&dst.u0, k);
        else WinAtomicMaxU64(&dst.u0, k);
        if (WinAtomicLoadU64(&dst.cnt) == 0ULL) WinAtomicAddU64(&dst.cnt, 1ULL);
    }
}

__device__ __forceinline__ void FlushWinHashSlotAtomic(const WinHashAggItem &it,
                                                       const WinHashAggSlot &src,
                                                       WinHashAggSlot &dst) {
    if (it.fn == TQEX_WIN_COUNT_STAR || it.fn == TQEX_WIN_COUNT) {
        if (src.u0 != 0ULL) WinAtomicAddU64(&dst.u0, src.u0);
        return;
    }
    if (src.cnt == 0ULL) return;
    if (it.use_int_sum) {
        WinAtomicAddI128(&dst.u0, &dst.u1, TqexTcrI128{src.u0, static_cast<int64_t>(src.u1)});
        WinAtomicAddU64(&dst.cnt, src.cnt);
    } else if (it.is_float_sum) {
        if (src.f0 != 0.0) WinAtomicAddF64(&dst.f0, src.f0);
        if (src.special != 0u) atomicOr(&dst.special, src.special);
        WinAtomicAddU64(&dst.cnt, src.cnt);
    } else if (it.is_minmax) {
        if (it.fn == TQEX_WIN_MIN) WinAtomicMinU64(&dst.u0, src.u0);
        else WinAtomicMaxU64(&dst.u0, src.u0);
        if (WinAtomicLoadU64(&dst.cnt) == 0ULL) WinAtomicAddU64(&dst.cnt, 1ULL);
    }
}

__device__ __forceinline__ uint8_t WriteWinHashAggOutput(const WinHashAggItem &it,
                                                         const WinHashAggSlot &s, uint64_t out_row,
                                                         void *dst_data) {
    if (it.fn == TQEX_WIN_COUNT_STAR || it.fn == TQEX_WIN_COUNT) {
        WriteIntValue(dst_data, it.out_dtype, out_row, s.u0);
        return 1u;
    }
    if (s.cnt == 0ULL) {
        WriteZeroFixed(dst_data, it.out_dtype, out_row);
        return 0u;
    }
    if (it.use_int_sum) {
        const TqexTcrI128 sum{s.u0, static_cast<int64_t>(s.u1)};
        if (it.fn == TQEX_WIN_SUM_I128) {
            static_cast<TqexTcrI128 *>(dst_data)[out_row] = sum;
        } else if (it.out_dtype == TQEX_TCR_I64) {
            static_cast<int64_t *>(dst_data)[out_row] =
                tqex_temporal::AverageTicks(sum.lo, static_cast<uint64_t>(sum.hi), s.cnt);
        } else {
            double v = I128ToDouble(sum);
            if (it.fn == TQEX_WIN_AVG) v /= static_cast<double>(s.cnt);
            if (it.out_dtype == TQEX_TCR_F32)
                static_cast<float *>(dst_data)[out_row] = static_cast<float>(v);
            else static_cast<double *>(dst_data)[out_row] = v;
        }
        return 1u;
    }
    if (it.is_float_sum) {
        double res = 0.0;
        if ((s.special & kWinF64NaN) != 0u ||
            ((s.special & kWinF64PInf) != 0u && (s.special & kWinF64NInf) != 0u)) {
            res = QuietNaNF64();
        } else if ((s.special & kWinF64PInf) != 0u) {
            res = PosInfF64();
        } else if ((s.special & kWinF64NInf) != 0u) {
            res = NegInfF64();
        } else {
            res = (it.fn == TQEX_WIN_AVG) ? (s.f0 / static_cast<double>(s.cnt)) : s.f0;
        }
        if (it.out_dtype == TQEX_TCR_F32)
            static_cast<float *>(dst_data)[out_row] = static_cast<float>(res);
        else static_cast<double *>(dst_data)[out_row] = res;
        return 1u;
    }
    DecodeOrderU64(dst_data, it.out_dtype, out_row, s.u0);
    return 1u;
}

// ---------------------------------------------------------------------------
// Fast Path 1: Global OVER () Scalar Reduction + Constant Fill Kernels
// ---------------------------------------------------------------------------

__global__ void GlobalUnorderedReduceKernel(WinHashAggItem it, uint64_t n,
                                            WinHashAggSlot *d_out) {
    __shared__ WinHashAggSlot s_blk[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    WinHashAggSlot loc{};
    InitWinHashSlot(loc, it.fn);

    TQEX_WIN_GRID_STRIDE(r, n) {
        if (it.fn == TQEX_WIN_COUNT_STAR) {
            ++loc.u0;
            continue;
        }
        if (!WinColRowValid(it.val_col, r)) continue;
        if (it.fn == TQEX_WIN_COUNT) {
            ++loc.u0;
        } else if (it.use_int_sum) {
            const TqexTcrI128 v = LoadWinColAsI128(it.val_col, r);
            const TqexTcrI128 next =
                AddI128Vals(TqexTcrI128{loc.u0, static_cast<int64_t>(loc.u1)}, v);
            loc.u0 = next.lo;
            loc.u1 = static_cast<uint64_t>(next.hi);
            ++loc.cnt;
        } else if (it.is_float_sum) {
            const double v = LoadWinColAsDouble(it.val_col, r);
            if (tqex_semantics::IsNaNF64(v)) loc.special |= kWinF64NaN;
            else if (IsPosInfF64(v)) loc.special |= kWinF64PInf;
            else if (IsNegInfF64(v)) loc.special |= kWinF64NInf;
            else loc.f0 += v;
            ++loc.cnt;
        } else if (it.is_minmax) {
            const uint64_t k = EncodeWinColOrderU64(it.val_col, r);
            if (loc.cnt == 0ULL) {
                loc.u0 = k;
                loc.cnt = 1ULL;
            } else if (it.fn == TQEX_WIN_MIN) {
                if (k < loc.u0) loc.u0 = k;
            } else {
                if (k > loc.u0) loc.u0 = k;
            }
        }
    }

    s_blk[tid] = loc;
    __syncthreads();
    for (uint32_t step = kBlockThreads >> 1u; step > 0u; step >>= 1u) {
        if (tid < step) {
            WinHashAggSlot &a = s_blk[tid];
            const WinHashAggSlot &b = s_blk[tid + step];
            if (it.fn == TQEX_WIN_COUNT_STAR || it.fn == TQEX_WIN_COUNT) {
                a.u0 += b.u0;
            } else if (b.cnt != 0ULL) {
                if (it.use_int_sum) {
                    const TqexTcrI128 s =
                        AddI128Vals(TqexTcrI128{a.u0, static_cast<int64_t>(a.u1)},
                                    TqexTcrI128{b.u0, static_cast<int64_t>(b.u1)});
                    a.u0 = s.lo;
                    a.u1 = static_cast<uint64_t>(s.hi);
                    a.cnt += b.cnt;
                } else if (it.is_float_sum) {
                    a.f0 += b.f0;
                    a.special |= b.special;
                    a.cnt += b.cnt;
                } else if (it.is_minmax) {
                    if (a.cnt == 0ULL) {
                        a.u0 = b.u0;
                        a.cnt = 1ULL;
                    } else if (it.fn == TQEX_WIN_MIN) {
                        if (b.u0 < a.u0) a.u0 = b.u0;
                    } else {
                        if (b.u0 > a.u0) a.u0 = b.u0;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0u) FlushWinHashSlotAtomic(it, s_blk[0], d_out[0]);
}

__global__ void FillFromGlobalStateKernel(WinHashAggItem it, const WinHashAggSlot *d_state,
                                          uint64_t n, void *dst_data, uint64_t *dst_valid,
                                          uint32_t *d_any_null) {
    const WinHashAggSlot s = d_state[0];
    TQEX_WIN_GRID_STRIDE(r, n) {
        const uint8_t ok = WriteWinHashAggOutput(it, s, r, dst_data);
        if (r == 0ULL && ok == 0u && d_any_null != nullptr) *d_any_null = 1u;
    }
    if (dst_valid != nullptr) {
        const bool is_valid =
            (it.fn == TQEX_WIN_COUNT_STAR || it.fn == TQEX_WIN_COUNT || s.cnt != 0ULL);
        const uint64_t nw = (n + 63ULL) >> 6u;
        TQEX_WIN_GRID_STRIDE(w, nw) {
            dst_valid[w] = is_valid ? WordTailMask(w, nw, n) : 0ULL;
        }
    }
}

__global__ void FillConstIntWindowKernel(void *dst_data, int32_t out_dtype, uint64_t val,
                                         uint64_t n, uint64_t *dst_valid) {
    TQEX_WIN_GRID_STRIDE(r, n) { WriteIntValue(dst_data, out_dtype, r, val); }
    if (dst_valid != nullptr) {
        const uint64_t nw = (n + 63ULL) >> 6u;
        TQEX_WIN_GRID_STRIDE(w, nw) { dst_valid[w] = WordTailMask(w, nw, n); }
    }
}

// ---------------------------------------------------------------------------
// Fast Path 2: Partitioned Unordered FULL_PARTITION Hash-Aggregate + Broadcast
// ---------------------------------------------------------------------------

__global__ void InitWinHashSlotsKernel(WinHashAggSlot *d_states, uint64_t total_slots,
                                       int32_t fn) {
    TQEX_WIN_GRID_STRIDE(i, total_slots) { InitWinHashSlot(d_states[i], fn); }
}

__global__ void WinHashBuildSingleKernel(WinPartKeySpec pk, WinHashAggItem it, uint64_t n,
                                         uint64_t *d_ht_keys, uint64_t ht_cap, uint64_t max_probe,
                                         WinHashAggSlot *d_states, uint32_t *d_overflow) {
    __shared__ uint32_t s_slot[kWinHashCombSlots];
    __shared__ WinHashAggSlot s_acc[kWinHashCombSlots];
    const uint32_t tid = threadIdx.x;
    if (tid < kWinHashCombSlots) {
        s_slot[tid] = 0xFFFFFFFFu;
        InitWinHashSlot(s_acc[tid], it.fn);
    }
    __syncthreads();

    TQEX_WIN_GRID_STRIDE(r, n) {
        if (WinAtomicLoadU32(d_overflow) != 0u) break;
        const uint32_t sl = InsertWinPartSlot(pk, r, d_ht_keys, ht_cap, max_probe, d_overflow);
        if (sl == 0xFFFFFFFFu) break;
        const uint32_t cs = sl & (kWinHashCombSlots - 1u);
        uint32_t owner = WinAtomicLoadU32(&s_slot[cs]);
        if (owner == 0xFFFFFFFFu) {
            const uint32_t prev = atomicCAS(&s_slot[cs], 0xFFFFFFFFu, sl);
            owner = (prev == 0xFFFFFFFFu) ? sl : prev;
        }
        if (owner == sl) {
            AccumWinRowAtomic(it, r, s_acc[cs]);
        } else {
            AccumWinRowAtomic(it, r, d_states[sl]);
        }
    }
    __syncthreads();
    if (tid < kWinHashCombSlots && WinAtomicLoadU32(d_overflow) == 0u) {
        const uint32_t sl = s_slot[tid];
        if (sl != 0xFFFFFFFFu) FlushWinHashSlotAtomic(it, s_acc[tid], d_states[sl]);
    }
}

struct WinHashMultiBatch {
    WinHashAggItem items[kWinHashMaxBatch];
    uint32_t count;
};

__global__ void WinHashBuildMultiKernel(WinPartKeySpec pk, WinHashMultiBatch batch, uint64_t n,
                                        uint64_t *d_ht_keys, uint64_t ht_cap, uint64_t total_slots,
                                        uint64_t max_probe, WinHashAggSlot *d_states,
                                        uint32_t *d_overflow) {
    __shared__ uint32_t s_slot[kWinHashMultiCombSlots];
    __shared__ WinHashAggSlot s_acc[4u * kWinHashMultiCombSlots];
    const bool use_smem = (batch.count <= 4u);
    const uint32_t tid = threadIdx.x;
    if (use_smem) {
        if (tid < kWinHashMultiCombSlots) s_slot[tid] = 0xFFFFFFFFu;
        for (uint32_t idx = tid; idx < batch.count * kWinHashMultiCombSlots; idx += kBlockThreads) {
            const uint32_t a = idx / kWinHashMultiCombSlots;
            InitWinHashSlot(s_acc[idx], batch.items[a].fn);
        }
        __syncthreads();
    }

    TQEX_WIN_GRID_STRIDE(r, n) {
        if (WinAtomicLoadU32(d_overflow) != 0u) break;
        const uint32_t sl = InsertWinPartSlot(pk, r, d_ht_keys, ht_cap, max_probe, d_overflow);
        if (sl == 0xFFFFFFFFu) break;
        if (use_smem) {
            const uint32_t cs = sl & (kWinHashMultiCombSlots - 1u);
            uint32_t owner = WinAtomicLoadU32(&s_slot[cs]);
            if (owner == 0xFFFFFFFFu) {
                const uint32_t prev = atomicCAS(&s_slot[cs], 0xFFFFFFFFu, sl);
                owner = (prev == 0xFFFFFFFFu) ? sl : prev;
            }
            if (owner == sl) {
                for (uint32_t a = 0u; a < batch.count; ++a) {
                    AccumWinRowAtomic(batch.items[a], r, s_acc[a * kWinHashMultiCombSlots + cs]);
                }
                continue;
            }
        }
        for (uint32_t a = 0u; a < batch.count; ++a) {
            AccumWinRowAtomic(batch.items[a], r,
                              d_states[static_cast<uint64_t>(a) * total_slots + sl]);
        }
    }

    if (use_smem) {
        __syncthreads();
        if (WinAtomicLoadU32(d_overflow) == 0u) {
            for (uint32_t idx = tid; idx < batch.count * kWinHashMultiCombSlots;
                 idx += kBlockThreads) {
                const uint32_t a = idx / kWinHashMultiCombSlots;
                const uint32_t cs = idx - a * kWinHashMultiCombSlots;
                const uint32_t sl = s_slot[cs];
                if (sl != 0xFFFFFFFFu) {
                    FlushWinHashSlotAtomic(
                        batch.items[a], s_acc[idx],
                        d_states[static_cast<uint64_t>(a) * total_slots + sl]);
                }
            }
        }
    }
}

__global__ void WinHashProbeEmitKernel(WinPartKeySpec pk, WinHashAggItem it, uint64_t n,
                                       const uint64_t *d_ht_keys, uint64_t ht_cap,
                                       uint64_t max_probe, const WinHashAggSlot *d_states,
                                       void *dst_data, uint8_t *d_valid_flags_or_null) {
    TQEX_WIN_GRID_STRIDE(r, n) {
        const uint32_t sl = ProbeWinPartSlot(pk, r, d_ht_keys, ht_cap, max_probe);
        if (sl == 0xFFFFFFFFu) {
            WriteZeroFixed(dst_data, it.out_dtype, r);
            if (d_valid_flags_or_null != nullptr) d_valid_flags_or_null[r] = 0u;
            continue;
        }
        const uint8_t ok = WriteWinHashAggOutput(it, d_states[sl], r, dst_data);
        if (d_valid_flags_or_null != nullptr) d_valid_flags_or_null[r] = ok;
    }
}

// Entrypoint invoked by EvalFrames when num_order_keys == 0 and all specs are FULL_PARTITION.
// Sets `used_fast = true` if handled; sets `used_fast = false` to fall back cleanly to sort path.
int32_t TryEvalUnorderedFullPartitionFast(const TqexTcrWindowSpec *specs,
                                          const WinDeviceCol *key_cols,
                                          const WinDeviceCol *val_cols, uint32_t count, uint64_t n,
                                          TqexTcrColumnView *outputs, int32_t device_id,
                                          bool &used_fast) {
    used_fast = false;
    if (count == 0u || count > kWinHashMaxBatch || n == 0ULL) return TQEX_TCR_RA_OK;
    if (specs[0].num_order_keys != 0u) return TQEX_TCR_RA_OK;
    for (uint32_t i = 0u; i < count; ++i) {
        if (!CanUseUnorderedAggFast(specs[i], val_cols[i], outputs[i])) return TQEX_TCR_RA_OK;
    }

    const uint32_t part_keys = specs[0].num_partition_keys;

    // Case A: Global OVER () (0 partition keys, 0 order keys) -> < 4 KiB scratch, 1-pass scalar!
    if (part_keys == 0u) {
        const size_t state_bytes = AlignUp(count * sizeof(WinHashAggSlot));
        const size_t flag_bytes = AlignUp(count * sizeof(uint32_t));
        const size_t need = state_bytes + flag_bytes;
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need,
                                                       device_id);
        if (!sc || !sc.Ensure(need, flag_bytes + 64u, device_id)) return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

        auto *d_states = reinterpret_cast<WinHashAggSlot *>(sc.d_base());
        auto *d_any_null = reinterpret_cast<uint32_t *>(sc.d_base() + state_bytes);
        if (HipFail(hipMemsetAsync(d_any_null, 0, count * sizeof(uint32_t), stream)))
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

        const uint32_t rgrid = std::min<uint32_t>(kWinHashMaxBlocks, GridBlocksFor(n));
        const uint32_t fgrid = GridBlocksFor(n);
        for (uint32_t i = 0u; i < count; ++i) {
            const WinHashAggItem it = MakeWinHashAggItem(specs[i], val_cols[i], outputs[i]);
            if (it.fn == TQEX_WIN_COUNT_STAR ||
                (it.fn == TQEX_WIN_COUNT && !WinColMaybeNullable(it.val_col))) {
                FillConstIntWindowKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                    outputs[i].data, outputs[i].dtype, n, n, outputs[i].valid_bits);
                if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
                continue;
            }
            InitWinHashSlotsKernel<<<1u, 1u, 0, stream>>>(d_states + i, 1ULL, it.fn);
            GlobalUnorderedReduceKernel<<<rgrid, kBlockThreads, 0, stream>>>(it, n, d_states + i);
            FillFromGlobalStateKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                it, d_states + i, n, outputs[i].data, outputs[i].valid_bits, d_any_null + i);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipMemcpyAsync(sc.h_meta(), d_any_null, count * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        const auto *h_nulls = reinterpret_cast<const uint32_t *>(sc.h_meta());
        for (uint32_t i = 0u; i < count; ++i) {
            outputs[i].row_count = n;
            outputs[i].has_nulls = (h_nulls[i] != 0u) ? 1u : 0u;
        }
        used_fast = true;
        return TQEX_TCR_RA_OK;
    }

    // Case B: Partitioned OVER (PARTITION BY p) hash-aggregate + O(1) broadcast probe.
    if (n < 4096ULL) return TQEX_TCR_RA_OK;
    WinPartKeySpec pk{};
    if (!TryBuildWinPartKeySpec(key_cols, part_keys, pk)) return TQEX_TCR_RA_OK;

    const auto &prof = tqex_hw::GetGpuDeviceProfile(device_id);
    size_t free_b = 0u, total_b = 0u;
    if (HipFail(hipMemGetInfo(&free_b, &total_b))) return TQEX_TCR_RA_OK;
    const uint64_t soft_cap = prof.ScratchSoftCapBytes(static_cast<uint64_t>(free_b));
    const uint64_t bytes_per_slot =
        sizeof(uint64_t) + static_cast<uint64_t>(count) * sizeof(WinHashAggSlot);
    const uint64_t valid_flag_bytes = static_cast<uint64_t>(n) * sizeof(uint8_t);
    if (soft_cap <= valid_flag_bytes + (4ULL << 20)) return TQEX_TCR_RA_OK;
    const uint64_t ht_budget = (soft_cap - valid_flag_bytes) / 2ULL;
    const uint64_t max_ht_cap = std::min<uint64_t>(
        WinNextPow2(std::min<uint64_t>(n, 16ULL << 20)),
        std::min<uint64_t>(16ULL << 20, ht_budget / bytes_per_slot));
    if (max_ht_cap < 4096ULL) return TQEX_TCR_RA_OK;

    const uint64_t l2_target = prof.L2PartitionTargetBytes();
    uint64_t ht_cap = WinNextPow2(std::min<uint64_t>(
        max_ht_cap, std::max<uint64_t>(4096ULL, std::min<uint64_t>(262144ULL,
                                                                   l2_target / bytes_per_slot))));

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TQEX_TCR_RA_OK;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

    auto *d_meta_flags = reinterpret_cast<uint32_t *>(sc.d_base());
    WinHashMultiBatch batch{};
    batch.count = count;
    for (uint32_t i = 0u; i < count; ++i) {
        batch.items[i] = MakeWinHashAggItem(specs[i], val_cols[i], outputs[i]);
    }

    const uint32_t bgrid = std::min<uint32_t>(kWinHashMaxBlocks, GridBlocksFor(n));
    WinStreamSyncGuard guard;
    guard.Arm(stream);
    ScopedDeviceRaw d_ht_keys_buf, d_states_buf, d_vflags_buf;
    bool built = false;

    for (int attempt = 0; attempt < 6; ++attempt) {
        const uint64_t total_slots = ht_cap + 2ULL;
        const size_t key_bytes = static_cast<size_t>(ht_cap) * sizeof(uint64_t);
        const size_t st_bytes =
            static_cast<size_t>(total_slots) * static_cast<size_t>(count) * sizeof(WinHashAggSlot);
        if (!AllocRaw(d_ht_keys_buf, key_bytes) || !AllocRaw(d_states_buf, st_bytes)) {
            guard.Disarm();
            return TQEX_TCR_RA_OK; // fall back to sort path cleanly
        }
        if (HipFail(hipMemsetAsync(d_ht_keys_buf.ptr, 0xFF, key_bytes, stream)) ||
            HipFail(hipMemsetAsync(d_meta_flags, 0, (count + 1u) * sizeof(uint32_t), stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        auto *d_states = static_cast<WinHashAggSlot *>(d_states_buf.ptr);
        for (uint32_t i = 0u; i < count; ++i) {
            InitWinHashSlotsKernel<<<GridBlocksFor(total_slots), kBlockThreads, 0, stream>>>(
                d_states + static_cast<uint64_t>(i) * total_slots, total_slots, batch.items[i].fn);
        }
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

        const uint64_t max_probe = std::min<uint64_t>(ht_cap, kWinHashMaxProbe);
        if (count == 1u) {
            WinHashBuildSingleKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                pk, batch.items[0], n, static_cast<uint64_t *>(d_ht_keys_buf.ptr), ht_cap,
                max_probe, d_states, d_meta_flags);
        } else {
            WinHashBuildMultiKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                pk, batch, n, static_cast<uint64_t *>(d_ht_keys_buf.ptr), ht_cap, total_slots,
                max_probe, d_states, d_meta_flags);
        }
        uint32_t h_ovf = 0u;
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        const int32_t crc = CopyScalarToHostSync(stream, d_meta_flags, sc.h_meta(), h_ovf);
        if (crc != TQEX_TCR_RA_OK) return crc;
        if (h_ovf == 0u) {
            built = true;
            break;
        }
        if (ht_cap >= max_ht_cap) break;
        ht_cap = std::min<uint64_t>(max_ht_cap, ht_cap * 4ULL);
    }

    if (!built) {
        guard.Disarm();
        return TQEX_TCR_RA_OK; // seamless fallback to multi-pass LSD radix sort
    }

    bool any_nullable_out = false;
    for (uint32_t i = 0u; i < count; ++i) {
        if (batch.items[i].fn != TQEX_WIN_COUNT_STAR && batch.items[i].fn != TQEX_WIN_COUNT) {
            any_nullable_out = true;
            break;
        }
    }
    if (any_nullable_out && !AllocRaw(d_vflags_buf, static_cast<size_t>(n) * sizeof(uint8_t))) {
        guard.Disarm();
        return TQEX_TCR_RA_OK;
    }

    const uint64_t total_slots = ht_cap + 2ULL;
    const uint64_t max_probe = std::min<uint64_t>(ht_cap, kWinHashMaxProbe);
    const uint32_t pgrid = GridBlocksFor(n);
    const uint32_t wgrid = GridBlocksFor(NumBitmaskWords(n));
    auto *d_states = static_cast<const WinHashAggSlot *>(d_states_buf.ptr);
    auto *d_any_nulls = d_meta_flags + 1u;

    for (uint32_t i = 0u; i < count; ++i) {
        const bool is_cnt =
            (batch.items[i].fn == TQEX_WIN_COUNT_STAR || batch.items[i].fn == TQEX_WIN_COUNT);
        WinHashProbeEmitKernel<<<pgrid, kBlockThreads, 0, stream>>>(
            pk, batch.items[i], n, static_cast<const uint64_t *>(d_ht_keys_buf.ptr), ht_cap,
            max_probe, d_states + static_cast<uint64_t>(i) * total_slots, outputs[i].data,
            is_cnt ? nullptr : static_cast<uint8_t *>(d_vflags_buf.ptr));
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        if (is_cnt) {
            if (outputs[i].valid_bits != nullptr) {
                FillAllValidBitmaskKernel<<<wgrid, kBlockThreads, 0, stream>>>(
                    outputs[i].valid_bits, n);
            }
        } else {
            PackFlagsToBitmaskKernel<<<wgrid, kBlockThreads, 0, stream>>>(
                static_cast<const uint8_t *>(d_vflags_buf.ptr), n, outputs[i].valid_bits,
                d_any_nulls + i);
        }
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }

    if (HipFail(hipMemcpyAsync(sc.h_meta(), d_any_nulls, count * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    guard.Disarm();

    const auto *h_nulls = reinterpret_cast<const uint32_t *>(sc.h_meta());
    for (uint32_t i = 0u; i < count; ++i) {
        outputs[i].row_count = n;
        outputs[i].has_nulls = (h_nulls[i] != 0u) ? 1u : 0u;
    }
    used_fast = true;
    return TQEX_TCR_RA_OK;
}

// ---------------------------------------------------------------------------
// Fast Path 3: Partitioned QUALIFY ROW_NUMBER() = 1 Single-Pass Hash ARG_MIN/MAX
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t ComputeWinOrderBound64(const WinDeviceCol &col, uint64_t row,
                                                           bool desc, bool nulls_last) {
    if (col.dtype == TQEX_TCR_VARCHAR) {
        return EncodeWinVarcharSlice64(col, row, 0u, desc, nulls_last);
    }
    if (!WinColRowValid(col, row)) {
        return nulls_last ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    }
    if (col.dtype == TQEX_TCR_I128) {
        const uint64_t hi_ord =
            static_cast<uint64_t>(static_cast<const TqexTcrI128 *>(col.data)[row].hi) ^
            0x8000000000000000ULL;
        return desc ? ~hi_ord : hi_ord;
    }
    const uint64_t k = EncodeWinColOrderU64(col, row);
    return desc ? ~k : k;
}

__global__ void QualifyTop1Packed32HashKernel(WinPartKeySpec pk, WinDeviceCol ord_col,
                                              bool has_order, bool ord_desc, uint64_t n,
                                              uint64_t *d_ht_keys, uint64_t ht_cap,
                                              uint64_t max_probe, uint64_t *d_winner,
                                              uint32_t *d_overflow) {
    TQEX_WIN_GRID_STRIDE(r, n) {
        if (WinAtomicLoadU32(d_overflow) != 0u) return;
        const uint32_t sl = InsertWinPartSlot(pk, r, d_ht_keys, ht_cap, max_probe, d_overflow);
        if (sl == 0xFFFFFFFFu) return;
        uint32_t ord32 = 0u;
        if (has_order) {
            ord32 = static_cast<uint32_t>(EncodeWinColOrderU64(ord_col, r));
            if (ord_desc) ord32 = ~ord32;
        }
        const uint64_t packed = (static_cast<uint64_t>(ord32) << 32u) | static_cast<uint64_t>(r);
        if (packed < WinAtomicLoadU64(&d_winner[sl])) {
            WinAtomicMinU64(&d_winner[sl], packed);
        }
    }
}

__global__ void QualifyTop1GeneralHashKernel(WinPartKeySpec pk, const WinDeviceCol *ord_cols,
                                             const uint32_t *ord_flags, uint32_t num_ord_keys,
                                             uint64_t n, uint64_t *d_ht_keys, uint64_t ht_cap,
                                             uint64_t max_probe, uint32_t *d_best_row,
                                             uint64_t *d_best_bound, uint32_t *d_overflow) {
    const bool desc0 = (ord_flags[0] & TQEX_TCR_ORDER_DESC) != 0u;
    const bool nl0 = (ord_flags[0] & TQEX_TCR_ORDER_NULLS_LAST) != 0u;
    TQEX_WIN_GRID_STRIDE(r, n) {
        if (WinAtomicLoadU32(d_overflow) != 0u) return;
        const uint32_t sl = InsertWinPartSlot(pk, r, d_ht_keys, ht_cap, max_probe, d_overflow);
        if (sl == 0xFFFFFFFFu) return;
        const uint64_t cand_b = ComputeWinOrderBound64(ord_cols[0], r, desc0, nl0);
        if (cand_b > WinAtomicLoadU64(&d_best_bound[sl])) continue;

        const uint32_t cand_row = static_cast<uint32_t>(r);
        uint32_t cur = WinAtomicLoadU32(&d_best_row[sl]);
        for (;;) {
            if (cur != kNullRowSentinel) {
                if (cur == cand_row) break;
                if (cand_b > WinAtomicLoadU64(&d_best_bound[sl])) break;
                int cmp = 0;
                for (uint32_t k = 0u; k < num_ord_keys; ++k) {
                    const uint32_t fl = ord_flags[k];
                    cmp = CompareWinColPair(ord_cols[k], cand_row, ord_cols[k], cur,
                                            (fl & TQEX_TCR_ORDER_DESC) != 0u,
                                            (fl & TQEX_TCR_ORDER_NULLS_LAST) != 0u);
                    if (cmp != 0) break;
                }
                if (cmp > 0 || (cmp == 0 && cand_row > cur)) break;
            }
            const uint32_t prev = atomicCAS(&d_best_row[sl], cur, cand_row);
            if (prev == cur) {
                WinAtomicMinU64(&d_best_bound[sl], cand_b);
                break;
            }
            cur = prev;
        }
    }
}

// Portable block-prefix compaction of winning row IDs (1 global atomicAdd per block, wave32/64 safe).
template <bool kFromPacked64>
__global__ void CompactQualifyWinnersKernel(const void *d_winners, uint64_t total_slots,
                                            uint32_t *d_out_rows, uint64_t *d_out_count) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < total_slots;
         base += block_stride) {
        const uint64_t idx = base + tid;
        uint32_t win_row = kNullRowSentinel;
        if (idx < total_slots) {
            if constexpr (kFromPacked64) {
                const uint64_t p = static_cast<const uint64_t *>(d_winners)[idx];
                if (p != 0xFFFFFFFFFFFFFFFFULL) win_row = static_cast<uint32_t>(p & 0xFFFFFFFFULL);
            } else {
                win_row = static_cast<const uint32_t *>(d_winners)[idx];
            }
        }
        const uint32_t keep = (win_row != kNullRowSentinel) ? 1u : 0u;
        s_scan[tid] = keep;
        __syncthreads();
        for (uint32_t offset = 1u; offset < kBlockThreads; offset <<= 1u) {
            const uint32_t val = (tid >= offset) ? s_scan[tid - offset] : 0u;
            __syncthreads();
            s_scan[tid] += val;
            __syncthreads();
        }
        const uint32_t blk_total = s_scan[kBlockThreads - 1u];
        if (tid == 0u && blk_total != 0u) {
            s_base = static_cast<uint32_t>(
                WinAtomicAddU64(d_out_count, static_cast<uint64_t>(blk_total)));
        }
        __syncthreads();
        if (keep != 0u) {
            const uint32_t local_off = s_scan[tid] - 1u;
            d_out_rows[s_base + local_off] = win_row;
        }
        __syncthreads();
    }
}

int32_t TryQualifyPartitionedTop1Hash(const TqexTcrWindowSpec *spec, const WinDeviceCol *h_key_cols,
                                      uint64_t n, uint64_t max_rank_incl, uint32_t *d_out_row_ids,
                                      uint64_t *h_out_count,
                                      TqexTcrColumnView *out_rank_col_or_null, uint64_t rank_cap,
                                      int32_t device_id, bool &used_fast) {
    used_fast = false;
    if (spec->func_kind != TQEX_WIN_ROW_NUMBER || max_rank_incl != 1ULL ||
        spec->num_partition_keys == 0u || n < 4096ULL) {
        return TQEX_TCR_RA_OK;
    }
    WinPartKeySpec pk{};
    if (!TryBuildWinPartKeySpec(h_key_cols, spec->num_partition_keys, pk)) return TQEX_TCR_RA_OK;

    const bool packed32_ord =
        (spec->num_order_keys == 0u) ||
        (spec->num_order_keys == 1u &&
         IsFixed32WinDType(h_key_cols[spec->num_partition_keys].dtype) &&
         !WinColMaybeNullable(h_key_cols[spec->num_partition_keys]));

    const auto &prof = tqex_hw::GetGpuDeviceProfile(device_id);
    size_t free_b = 0u, total_b = 0u;
    if (HipFail(hipMemGetInfo(&free_b, &total_b))) return TQEX_TCR_RA_OK;
    const uint64_t soft_cap = prof.ScratchSoftCapBytes(static_cast<uint64_t>(free_b));
    const uint64_t bytes_per_slot = packed32_ord ? 16ULL : 20ULL;
    if (soft_cap <= (4ULL << 20)) return TQEX_TCR_RA_OK;
    const uint64_t max_ht_cap = std::min<uint64_t>(
        WinNextPow2(std::min<uint64_t>(n, 16ULL << 20)),
        std::min<uint64_t>(16ULL << 20, (soft_cap / 2ULL) / bytes_per_slot));
    if (max_ht_cap < 4096ULL) return TQEX_TCR_RA_OK;

    const uint64_t l2_target = prof.L2PartitionTargetBytes();
    uint64_t ht_cap = WinNextPow2(std::min<uint64_t>(
        max_ht_cap, std::max<uint64_t>(4096ULL, std::min<uint64_t>(262144ULL,
                                                                   l2_target / bytes_per_slot))));

    const size_t ord_cols_bytes =
        packed32_ord ? 0u : AlignUp(spec->num_order_keys * sizeof(WinDeviceCol));
    const size_t ord_flags_bytes =
        packed32_ord ? 0u : AlignUp(spec->num_order_keys * sizeof(uint32_t));
    const size_t meta_bytes = AlignUp(64u) + ord_cols_bytes + ord_flags_bytes;

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, meta_bytes,
                                                   device_id);
    if (!sc || !sc.Ensure(meta_bytes, meta_bytes + 64u, device_id)) return TQEX_TCR_RA_OK;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

    auto *d_ovf = reinterpret_cast<uint32_t *>(sc.d_base());
    auto *d_out_cnt = reinterpret_cast<uint64_t *>(sc.d_base() + 16u);
    WinDeviceCol *d_ord_cols = nullptr;
    uint32_t *d_ord_flags = nullptr;
    if (!packed32_ord) {
        d_ord_cols = reinterpret_cast<WinDeviceCol *>(sc.d_base() + AlignUp(64u));
        d_ord_flags =
            reinterpret_cast<uint32_t *>(sc.d_base() + AlignUp(64u) + ord_cols_bytes);
        uint8_t *h_stage = sc.h_meta() + 64u;
        std::memcpy(h_stage, h_key_cols + spec->num_partition_keys,
                    spec->num_order_keys * sizeof(WinDeviceCol));
        std::memcpy(h_stage + ord_cols_bytes, spec->order_flags,
                    spec->num_order_keys * sizeof(uint32_t));
        if (HipFail(hipMemcpyAsync(d_ord_cols, h_stage,
                                   spec->num_order_keys * sizeof(WinDeviceCol),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_ord_flags, h_stage + ord_cols_bytes,
                                   spec->num_order_keys * sizeof(uint32_t), hipMemcpyHostToDevice,
                                   stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
    }

    const uint32_t bgrid = std::min<uint32_t>(kWinHashMaxBlocks, GridBlocksFor(n));
    WinStreamSyncGuard guard;
    guard.Arm(stream);
    ScopedDeviceRaw d_ht_keys_buf, d_win_buf, d_bound_buf;
    bool built = false;

    for (int attempt = 0; attempt < 6; ++attempt) {
        const uint64_t total_slots = ht_cap + 2ULL;
        const size_t key_bytes = static_cast<size_t>(ht_cap) * sizeof(uint64_t);
        if (!AllocRaw(d_ht_keys_buf, key_bytes)) {
            guard.Disarm();
            return TQEX_TCR_RA_OK;
        }
        if (packed32_ord) {
            if (!AllocRaw(d_win_buf, static_cast<size_t>(total_slots) * sizeof(uint64_t))) {
                guard.Disarm();
                return TQEX_TCR_RA_OK;
            }
            if (HipFail(hipMemsetAsync(d_ht_keys_buf.ptr, 0xFF, key_bytes, stream)) ||
                HipFail(hipMemsetAsync(d_win_buf.ptr, 0xFF,
                                       static_cast<size_t>(total_slots) * sizeof(uint64_t),
                                       stream)) ||
                HipFail(hipMemsetAsync(d_ovf, 0, 32u, stream))) {
                return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            }
            const bool has_ord = (spec->num_order_keys > 0u);
            const WinDeviceCol ord0 = has_ord ? h_key_cols[spec->num_partition_keys] : WinDeviceCol{};
            const bool ord_desc = has_ord && ((spec->order_flags[0] & TQEX_TCR_ORDER_DESC) != 0u);
            QualifyTop1Packed32HashKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                pk, ord0, has_ord, ord_desc, n, static_cast<uint64_t *>(d_ht_keys_buf.ptr), ht_cap,
                std::min<uint64_t>(ht_cap, kWinHashMaxProbe),
                static_cast<uint64_t *>(d_win_buf.ptr), d_ovf);
        } else {
            if (!AllocRaw(d_win_buf, static_cast<size_t>(total_slots) * sizeof(uint32_t)) ||
                !AllocRaw(d_bound_buf, static_cast<size_t>(total_slots) * sizeof(uint64_t))) {
                guard.Disarm();
                return TQEX_TCR_RA_OK;
            }
            if (HipFail(hipMemsetAsync(d_ht_keys_buf.ptr, 0xFF, key_bytes, stream)) ||
                HipFail(hipMemsetAsync(d_win_buf.ptr, 0xFF,
                                       static_cast<size_t>(total_slots) * sizeof(uint32_t),
                                       stream)) ||
                HipFail(hipMemsetAsync(d_bound_buf.ptr, 0xFF,
                                       static_cast<size_t>(total_slots) * sizeof(uint64_t),
                                       stream)) ||
                HipFail(hipMemsetAsync(d_ovf, 0, 32u, stream))) {
                return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            }
            QualifyTop1GeneralHashKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                pk, d_ord_cols, d_ord_flags, spec->num_order_keys, n,
                static_cast<uint64_t *>(d_ht_keys_buf.ptr), ht_cap,
                std::min<uint64_t>(ht_cap, kWinHashMaxProbe),
                static_cast<uint32_t *>(d_win_buf.ptr), static_cast<uint64_t *>(d_bound_buf.ptr),
                d_ovf);
        }
        uint32_t h_ovf = 0u;
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        const int32_t crc = CopyScalarToHostSync(stream, d_ovf, sc.h_meta(), h_ovf);
        if (crc != TQEX_TCR_RA_OK) return crc;
        if (h_ovf == 0u) {
            built = true;
            break;
        }
        if (ht_cap >= max_ht_cap) break;
        ht_cap = std::min<uint64_t>(max_ht_cap, ht_cap * 4ULL);
    }

    if (!built) {
        guard.Disarm();
        return TQEX_TCR_RA_OK; // fall back to multi-pass LSD radix sort
    }

    const uint64_t total_slots = ht_cap + 2ULL;
    const uint32_t cgrid = std::min<uint32_t>(kWinHashMaxBlocks, GridBlocksFor(total_slots));
    if (packed32_ord) {
        CompactQualifyWinnersKernel<true><<<cgrid, kBlockThreads, 0, stream>>>(
            d_win_buf.ptr, total_slots, d_out_row_ids, d_out_cnt);
    } else {
        CompactQualifyWinnersKernel<false><<<cgrid, kBlockThreads, 0, stream>>>(
            d_win_buf.ptr, total_slots, d_out_row_ids, d_out_cnt);
    }
    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    uint64_t surviving = 0ULL;
    const int32_t crc = CopyScalarToHostSync(stream, d_out_cnt, sc.h_meta(), surviving);
    if (crc != TQEX_TCR_RA_OK) return crc;

    *h_out_count = surviving;
    if (out_rank_col_or_null != nullptr) {
        if (rank_cap != 0ULL && rank_cap < surviving) {
            guard.Disarm();
            used_fast = true;
            return TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL;
        }
        if (surviving > 0ULL) {
            FillConstRankKernel<<<GridBlocksFor(surviving), kBlockThreads, 0, stream>>>(
                out_rank_col_or_null->data, out_rank_col_or_null->dtype, surviving, 1ULL);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            if (out_rank_col_or_null->valid_bits != nullptr) {
                FillAllValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(surviving)),
                                            kBlockThreads, 0, stream>>>(
                    out_rank_col_or_null->valid_bits, surviving);
                if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            }
            if (HipFail(hipStreamSynchronize(stream))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        out_rank_col_or_null->row_count = surviving;
        out_rank_col_or_null->has_nulls = 0u;
    }
    guard.Disarm();
    used_fast = true;
    return TQEX_TCR_RA_OK;
}

} // namespace
} // namespace tqex_tcr_win_ext
