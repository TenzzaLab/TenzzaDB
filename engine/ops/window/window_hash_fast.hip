// SPDX-License-Identifier: Apache-2.0
// Zero-sort GPU fast paths for unordered FULL_PARTITION windows and partitioned
// QUALIFY ROW_NUMBER() = 1 single-pass hash ARG_MIN/ARG_MAX.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "ops/window/window_bounded_internal.hpp"
#include "runtime/temporal_average.hpp"

namespace tenzza::window::ext {
namespace {


constexpr uint64_t kWinHashEmptyKey = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint32_t kWinHashCombSlots = 256u;
constexpr uint64_t kWinHashMaxProbe = 128ULL;
constexpr uint32_t kWinHashMaxBlocks = 2048u;
constexpr uint32_t kWinHashMultiSmemBytes = 24576u;
constexpr uint64_t kWinSampleMaxRows = 65536ULL;
constexpr uint64_t kWinSampleTableCap = 131072ULL;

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

inline uint64_t WinFloorPow2(uint64_t v) {
    if (v <= 1ULL) return v;
    const uint64_t up = WinNextPow2(v);
    return (up == v) ? v : (up >> 1u);
}

inline uint64_t ComputeWinEffectiveFreeVram(int32_t device_id) {
    size_t free_b = 0u, total_b = 0u;
    const bool have_hip = !HipFail(hipMemGetInfo(&free_b, &total_b));
    TenzzaMemoryArbitratorStats mst{};
    const bool have_arb =
        (tenzza_mem_arbitrator_stats(device_id, &mst) == TENZZA_PRIM_OK);
    const uint64_t idle_pool =
        have_arb ? mst.query_pool_cached_bytes : tenzza_pool_idle_bytes(device_id);
    const uint64_t phys_avail = have_hip ? (static_cast<uint64_t>(free_b) + idle_pool) : 0ULL;
    uint64_t eff_free = phys_avail;
    if (have_arb && mst.effective_budget_bytes > 0ULL) {
        const uint64_t used_b =
            mst.store_live_bytes + mst.query_live_bytes + mst.scratch_live_bytes;
        const uint64_t arb_rem =
            (mst.effective_budget_bytes > used_b) ? (mst.effective_budget_bytes - used_b) : 0ULL;
        eff_free = have_hip ? std::min<uint64_t>(phys_avail, arb_rem) : arb_rem;
    }
    return eff_free;
}

__host__ __device__ __forceinline__ int WinHashClz64(uint64_t x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __clzll(static_cast<long long>(x));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(x);
#else
    int n = 0;
    for (int b = 63; b >= 0; --b) {
        if ((x >> b) & 1ULL) break;
        ++n;
    }
    return n;
#endif
}

// Bit-exact DuckDB 1.3.0 AVG(BIGINT/I128) finalizer: emulates IEEE-754 80-bit extended
// precision (64-bit significand round-to-nearest-even) for
//   double(Hugeint::Cast<long double>(sum) / static_cast<long double>(cnt))
// with portable 64-bit integer arithmetic (handles cnt == 0, sum == 0, INT128_MIN).
__host__ __device__ inline double WinDivI128ByU64ToDoubleExact(TenzzaI128 sum, uint64_t cnt) {
    if (cnt == 0ULL || (sum.lo == 0ULL && sum.hi == 0LL)) return 0.0;
    const bool neg = (sum.hi < 0LL);
    uint64_t lo = sum.lo;
    uint64_t hi = static_cast<uint64_t>(sum.hi);
    if (neg) {
        lo = 0ULL - lo;
        hi = ~hi + ((lo == 0ULL) ? 1ULL : 0ULL);
    }
    const int n_msb = (hi != 0ULL) ? (127 - WinHashClz64(hi)) : (63 - WinHashClz64(lo));
    uint64_t m64 = lo;
    int shift_sum = 0;
    if (n_msb >= 64) {
        const uint32_t drop = static_cast<uint32_t>(n_msb - 63);
        shift_sum = static_cast<int>(drop);
        uint64_t q = 0ULL;
        uint64_t half = 0ULL;
        bool sticky = false;
        if (drop == 64u) {
            q = hi;
            half = (lo >> 63u) & 1ULL;
            sticky = (lo & 0x7FFFFFFFFFFFFFFFULL) != 0ULL;
        } else {
            q = (hi << (64u - drop)) | (lo >> drop);
            half = (lo >> (drop - 1u)) & 1ULL;
            sticky = (drop > 1u) && ((lo & ((1ULL << (drop - 1u)) - 1ULL)) != 0ULL);
        }
        if (half != 0ULL && (sticky || ((q & 1ULL) != 0ULL))) {
            ++q;
            if (q == 0ULL) {
                q = 1ULL << 63u;
                ++shift_sum;
            }
        }
        m64 = q;
    }

    const int m_msb = 63 - WinHashClz64(m64);
    const int d_msb = 63 - WinHashClz64(cnt);
    const uint64_t m_norm = m64 << static_cast<uint32_t>(63 - m_msb);
    const uint64_t d_norm = cnt << static_cast<uint32_t>(63 - d_msb);
    int exp_q = (m_msb + shift_sum) - d_msb;

    uint64_t num_hi = 0ULL;
    uint64_t num_lo = 0ULL;
    if (m_norm >= d_norm) {
        num_hi = m_norm >> 1u;
        num_lo = m_norm << 63u;
    } else {
        num_hi = m_norm;
        num_lo = 0ULL;
        --exp_q;
    }

    uint64_t rem = num_hi;
    uint64_t q64 = 0ULL;
    for (int i = 63; i >= 0; --i) {
        const uint64_t top = rem >> 63u;
        rem = (rem << 1u) | ((num_lo >> static_cast<uint32_t>(i)) & 1ULL);
        if (top != 0ULL || rem >= d_norm) {
            rem -= d_norm;
            q64 |= (1ULL << static_cast<uint32_t>(i));
        }
    }

    const uint64_t rhs = d_norm - rem;
    if (rem > rhs || (rem == rhs && ((q64 & 1ULL) != 0ULL))) {
        ++q64;
        if (q64 == 0ULL) {
            q64 = 1ULL << 63u;
            ++exp_q;
        }
    }

    uint64_t sig53 = q64 >> 11u;
    const uint64_t rem11 = q64 & 0x7FFULL;
    if (rem11 > 0x400ULL || (rem11 == 0x400ULL && ((sig53 & 1ULL) != 0ULL))) {
        ++sig53;
        if (sig53 >= (1ULL << 53u)) {
            sig53 >>= 1u;
            ++exp_q;
        }
    }

    const int biased = exp_q + 1023;
    const uint64_t sign_bits = neg ? (1ULL << 63u) : 0ULL;
    if (biased >= 2047) {
        return tenzza::runtime::semantics::BitsToDouble(sign_bits | 0x7FF0000000000000ULL);
    }
    if (biased <= 0) {
        const int rshift = 1 - biased;
        if (rshift >= 54) return tenzza::runtime::semantics::BitsToDouble(sign_bits);
        return tenzza::runtime::semantics::BitsToDouble(
            sign_bits | (sig53 >> static_cast<uint32_t>(rshift)));
    }
    const uint64_t bits =
        sign_bits | (static_cast<uint64_t>(biased) << 52u) | (sig53 & 0x000FFFFFFFFFFFFFULL);
    return tenzza::runtime::semantics::BitsToDouble(bits);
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

__device__ __forceinline__ uint64_t WinAtomicMinRetU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    return static_cast<uint64_t>(atomicMin(uaddr, static_cast<unsigned long long>(val)));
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
                                                 TenzzaI128 v) {
    const uint64_t old_lo = WinAtomicAddU64(lo_ptr, v.lo);
    const uint64_t carry = ((old_lo + v.lo) < old_lo) ? 1ULL : 0ULL;
    const uint64_t hi_delta = static_cast<uint64_t>(v.hi) + carry;
    if (hi_delta != 0ULL) WinAtomicAddU64(hi_ptr, hi_delta);
}

inline bool IsFixed64WinDType(int32_t dt) {
    return dt != TENZZA_DTYPE_VARCHAR && dt != TENZZA_DTYPE_I128;
}

inline bool IsFixed32WinDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U8 ||
           dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_BOOL;
}

inline bool WinColMaybeNullable(const WinDeviceCol &col) {
    return col.valid_bits != nullptr || col.valid_u8 != nullptr || col.is_flex_str != 0u;
}

// ---------------------------------------------------------------------------
// Compact Partition Key Hash Extractor:
//   mode 0 = single fixed <=64b non-null
//   mode 1 = single fixed <=64b nullable
//   mode 2 = pair of fixed <=32b non-null
//   mode 3 = single IsSingleSegDictFsst canonical uint32_t code (NULL -> slot ht_cap+1)
//   mode 4 = single TENZZA_COL_VARCHAR_DICT canonical uint32_t code (NULL -> slot ht_cap+1)
// ---------------------------------------------------------------------------

struct WinPartKeySpec {
    WinFixedColLight c0;
    WinFixedColLight c1;
    const uint8_t *vn_packed;
    const uint64_t *vn_vwords;
    const int32_t *vn_row_ids;
    uint32_t vn_row_count;
    uint32_t vn_num_entries;
    uint8_t vn_bit_width;
    uint8_t vn_valid_kind;
    uint8_t mode;
    uint8_t _pad[5];
};

inline bool TryBuildWinPartKeySpec(const WinDeviceCol *keys, uint32_t num_part_keys,
                                   WinPartKeySpec &out) {
    out = WinPartKeySpec{};
    if (num_part_keys == 1u) {
        if (IsFixed64WinDType(keys[0].dtype)) {
            out.c0 = MakeWinFixedColLight(keys[0]);
            out.mode = WinColMaybeNullable(keys[0]) ? 1u : 0u;
            return true;
        }
        if (keys[0].dtype == TENZZA_DTYPE_VARCHAR && keys[0].is_flex_str != 0u) {
            const auto &fx = keys[0].flex_str;
            if (fx.kind == 1 && fx.vn.num_segs == 1u && fx.vn.d_segs != nullptr &&
                fx.vn.d_packed != nullptr) {
                tenzza::storage::internal::VarcharNativeSegDesc seg0{};
                if (hipMemcpy(&seg0, fx.vn.d_segs, sizeof(seg0), hipMemcpyDeviceToHost) ==
                        hipSuccess &&
                    tenzza::common::storage_views::IsSingleSegDictFsst(1u, seg0) &&
                    seg0.row_start == 0ULL &&
                    seg0.num_entries > 0u) {
                    out.vn_packed = fx.vn.d_packed + seg0.packed_off;
                    out.vn_vwords = (seg0.valid_kind == TENZZA_VALID_BITMASK &&
                                     fx.vn.d_valid_bits != nullptr)
                                        ? (fx.vn.d_valid_bits + (seg0.valid_off >> 3u))
                                        : nullptr;
                    out.vn_row_ids = fx.d_row_ids;
                    out.vn_row_count = seg0.row_count;
                    out.vn_num_entries = seg0.num_entries;
                    out.vn_bit_width = seg0.bit_width;
                    out.vn_valid_kind = seg0.valid_kind;
                    out.mode = 3u;
                    return true;
                }
                (void)hipGetLastError();
            } else if (fx.kind == 2 && fx.d_dict_codes != nullptr) {
                out.c0.data = fx.d_dict_codes;
                out.vn_row_ids = fx.d_row_ids;
                out.vn_num_entries = fx.dict_num_unique;
                out.mode = 4u;
                return true;
            }
        }
        return false;
    }
    if (num_part_keys == 2u) {
        if (!IsFixed32WinDType(keys[0].dtype) || !IsFixed32WinDType(keys[1].dtype)) return false;
        if (WinColMaybeNullable(keys[0]) || WinColMaybeNullable(keys[1])) return false;
        out.c0 = MakeWinFixedColLight(keys[0]);
        out.c1 = MakeWinFixedColLight(keys[1]);
        out.mode = 2u;
        return true;
    }
    return false;
}

__device__ __forceinline__ bool ExtractWinPartKey(const WinPartKeySpec &pk, uint64_t row,
                                                  uint64_t &key_out) {
    if (pk.mode == 3u) {
        uint64_t r = row;
        if (pk.vn_row_ids != nullptr) {
            const int32_t mapped = pk.vn_row_ids[row];
            if (mapped < 0) {
                key_out = 0ULL;
                return false;
            }
            r = static_cast<uint64_t>(mapped);
        }
        if (r >= static_cast<uint64_t>(pk.vn_row_count)) {
            key_out = 0ULL;
            return false;
        }
        const uint32_t lr = static_cast<uint32_t>(r);
        if (!tenzza::tl::ValidityBitIsValid(pk.vn_valid_kind, pk.vn_vwords, lr)) {
            key_out = 0ULL;
            return false;
        }
        const uint32_t code = tenzza::tl::UnpackBitpackedU32(pk.vn_packed, lr, pk.vn_bit_width);
        if (code == 0u || code >= pk.vn_num_entries) {
            key_out = 0ULL;
            return false;
        }
        key_out = static_cast<uint64_t>(code);
        return true;
    }
    if (pk.mode == 4u) {
        uint64_t r = row;
        if (pk.vn_row_ids != nullptr) {
            const int32_t mapped = pk.vn_row_ids[row];
            if (mapped < 0) {
                key_out = 0ULL;
                return false;
            }
            r = static_cast<uint64_t>(mapped);
        }
        const uint32_t code = static_cast<const uint32_t *>(pk.c0.data)[r];
        if (code == 0xFFFFFFFFu) {
            key_out = 0ULL;
            return false;
        }
        key_out = (code > pk.vn_num_entries) ? 0ULL : static_cast<uint64_t>(code);
        return true;
    }
    if (pk.mode == 1u && !WinFixedColRowValid(pk.c0, row)) {
        key_out = 0ULL;
        return false; // NULL -> dedicated slot (ht_cap + 1)
    }
    if (pk.mode == 2u) {
        const uint64_t hi = EncodeWinFixedColOrderU64(pk.c0, row) & 0xFFFFFFFFULL;
        const uint64_t lo = EncodeWinFixedColOrderU64(pk.c1, row) & 0xFFFFFFFFULL;
        key_out = (hi << 32u) | lo;
        return true;
    }
    key_out = EncodeWinFixedColOrderU64(pk.c0, row);
    return true;
}

__device__ __forceinline__ uint32_t InsertWinPartKeyVal(bool valid, uint64_t key,
                                                        uint64_t *d_ht_keys, uint64_t ht_cap,
                                                        uint64_t max_probe, uint32_t *d_overflow) {
    if (!valid) return static_cast<uint32_t>(ht_cap + 1ULL);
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

__device__ __forceinline__ uint32_t InsertWinPartSlot(const WinPartKeySpec &pk, uint64_t row,
                                                      uint64_t *d_ht_keys, uint64_t ht_cap,
                                                      uint64_t max_probe, uint32_t *d_overflow) {
    uint64_t key = 0ULL;
    const bool valid = ExtractWinPartKey(pk, row, key);
    return InsertWinPartKeyVal(valid, key, d_ht_keys, ht_cap, max_probe, d_overflow);
}

__device__ __forceinline__ uint32_t ProbeWinPartKeyVal(bool valid, uint64_t key,
                                                       const uint64_t *d_ht_keys, uint64_t ht_cap,
                                                       uint64_t max_probe) {
    if (!valid) return static_cast<uint32_t>(ht_cap + 1ULL);
    if (key == kWinHashEmptyKey) return static_cast<uint32_t>(ht_cap);
    const uint64_t mask = ht_cap - 1ULL;
    uint64_t sl = WinSplitMix64(key) & mask;
    for (uint64_t step = 0ULL; step < max_probe; ++step) {
        if (d_ht_keys[sl] == key) return static_cast<uint32_t>(sl);
        sl = (sl + 1ULL) & mask;
    }
    return 0xFFFFFFFFu;
}

__device__ __forceinline__ void ComputeWinBlockTileRange(uint64_t n, uint64_t &t_beg,
                                                         uint64_t &t_end) {
    const uint64_t total_tiles = (n + kBlockThreads - 1ULL) / kBlockThreads;
    const uint64_t tiles_per_blk =
        (total_tiles + static_cast<uint64_t>(gridDim.x) - 1ULL) / static_cast<uint64_t>(gridDim.x);
    t_beg = static_cast<uint64_t>(blockIdx.x) * tiles_per_blk;
    const uint64_t t_lim = t_beg + tiles_per_blk;
    t_end = (t_lim < total_tiles) ? t_lim : total_tiles;
}

// ---------------------------------------------------------------------------
// 64K-Row Strided Chao1 Sample NDV Pre-Check (ArenaPool FAST lane, <0.2ms)
// ---------------------------------------------------------------------------

__global__ void WinPartSampleInsertKernel(WinPartKeySpec pk, uint64_t n, uint64_t sample_n,
                                          uint64_t *d_samp_keys, uint32_t *d_samp_cnt,
                                          uint64_t samp_cap, uint32_t *d_ovf) {
    TENZZA_WIN_GRID_STRIDE(i, sample_n) {
        const uint64_t r = (i * n) / sample_n;
        const uint32_t sl = InsertWinPartSlot(pk, r, d_samp_keys, samp_cap, kWinHashMaxProbe, d_ovf);
        if (sl != 0xFFFFFFFFu) atomicAdd(&d_samp_cnt[sl], 1u);
    }
}

__global__ void WinPartSampleSummarizeKernel(const uint32_t *d_samp_cnt, uint64_t total_slots,
                                             uint32_t *d_stats) {
    __shared__ uint32_t s_u[kBlockThreads];
    __shared__ uint32_t s_f1[kBlockThreads];
    __shared__ uint32_t s_f2[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t lu = 0u, lf1 = 0u, lf2 = 0u;
    TENZZA_WIN_GRID_STRIDE(i, total_slots) {
        const uint32_t c = d_samp_cnt[i];
        if (c > 0u) {
            ++lu;
            if (c == 1u) ++lf1;
            else if (c == 2u) ++lf2;
        }
    }
    s_u[tid] = lu;
    s_f1[tid] = lf1;
    s_f2[tid] = lf2;
    __syncthreads();
    for (uint32_t step = kBlockThreads >> 1u; step > 0u; step >>= 1u) {
        if (tid < step) {
            s_u[tid] += s_u[tid + step];
            s_f1[tid] += s_f1[tid + step];
            s_f2[tid] += s_f2[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_u[0] != 0u) atomicAdd(&d_stats[1], s_u[0]);
        if (s_f1[0] != 0u) atomicAdd(&d_stats[2], s_f1[0]);
        if (s_f2[0] != 0u) atomicAdd(&d_stats[3], s_f2[0]);
    }
}

// Reuses a single caller ExecSlotLease (`sc`, already fenced) to run a 64K-row sample NDV check.
inline bool EstimateWinPartNdvViaSample(const WinPartKeySpec &pk, uint64_t n, int32_t device_id,
                                        tenzza::runtime::arena_pool::ExecSlotLease &sc, uint64_t &est_ndv_out) {
    est_ndv_out = n;
    const uint64_t sample_n = std::min<uint64_t>(n, kWinSampleMaxRows);
    const uint64_t samp_cap = kWinSampleTableCap;
    const uint64_t samp_total = samp_cap + 2ULL;
    const size_t need = AlignUp(4u * sizeof(uint32_t)) +
                        AlignUp(static_cast<size_t>(samp_cap) * sizeof(uint64_t)) +
                        AlignUp(static_cast<size_t>(samp_total) * sizeof(uint32_t));
    if (!sc.Ensure(need, 256u, device_id)) return false;
    hipStream_t stream = sc.stream();
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_stats = ba.Alloc<uint32_t>(4u);
    auto *d_samp_keys = ba.Alloc<uint64_t>(static_cast<size_t>(samp_cap));
    auto *d_samp_cnt = ba.Alloc<uint32_t>(static_cast<size_t>(samp_total));
    if (!d_stats || !d_samp_keys || !d_samp_cnt) return false;
    if (HipFail(hipMemsetAsync(d_stats, 0, 4u * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_samp_keys, 0xFF, static_cast<size_t>(samp_cap) * sizeof(uint64_t),
                               stream)) ||
        HipFail(hipMemsetAsync(d_samp_cnt, 0, static_cast<size_t>(samp_total) * sizeof(uint32_t),
                               stream))) {
        return false;
    }
    WinPartSampleInsertKernel<<<GridBlocksFor(sample_n), kBlockThreads, 0, stream>>>(
        pk, n, sample_n, d_samp_keys, d_samp_cnt, samp_cap, d_stats);
    WinPartSampleSummarizeKernel<<<std::min<uint32_t>(256u, GridBlocksFor(samp_total)),
                                   kBlockThreads, 0, stream>>>(d_samp_cnt, samp_total, d_stats);
    if (HipFail(hipGetLastError())) return false;
    auto *h_st = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_st, d_stats, 4u * sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return false;
    }
    const uint32_t ovf = h_st[0];
    const uint32_t u = h_st[1];
    const uint32_t f1 = h_st[2];
    const uint32_t f2 = h_st[3];
    if (ovf != 0u || static_cast<uint64_t>(u) >= sample_n) {
        est_ndv_out = n;
        return true;
    }
    if (f1 == 0u) {
        est_ndv_out = static_cast<uint64_t>(u);
        return true;
    }
    const uint64_t chao1 = static_cast<uint64_t>(u) +
                           (static_cast<uint64_t>(f1) * static_cast<uint64_t>(f1 - 1u)) /
                               (2ULL * (static_cast<uint64_t>(f2) + 1ULL));
    est_ndv_out = std::min<uint64_t>(n, std::max<uint64_t>(static_cast<uint64_t>(u), chao1));
    return true;
}

// Acquires/grows a single ExecSlotLease cleanly without ever holding 2 slots simultaneously.
inline bool AcquireOrGrowWinSlot(tenzza::runtime::arena_pool::ExecSlotLease &sc, size_t need_dev,
                                 size_t need_host, int32_t device_id, hipStream_t &stream_out) {
    const auto want_lane = LaneForBytes(need_dev);
    if (sc && need_dev <= sc.d_cap() && sc.Ensure(need_dev, need_host, device_id)) {
        stream_out = sc.stream();
        return true;
    }
    if (sc && want_lane == tenzza::runtime::arena_pool::ExecLane::FAST &&
        sc.Ensure(need_dev, need_host, device_id)) {
        stream_out = sc.stream();
        return true;
    }
    if (sc) {
        (void)hipStreamSynchronize(sc.stream());
        sc.Release();
    }
    sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(want_lane, need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) {
        sc.Release();
        return false;
    }
    stream_out = sc.stream();
    return true;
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
    uint8_t is_float_minmax;
};

struct WinHashEmitOutDesc {
    void *dst_data[kWinHashMaxBatch];
    uint64_t *dst_valid[kWinHashMaxBatch];
    uint32_t *d_any_nulls;
    uint32_t count;
    uint32_t _pad;
};

inline bool CanUseUnorderedAggFast(const TenzzaWindowSpec &spec, const WinDeviceCol &val_col,
                                   const TenzzaColumnView &dst) {
    if (spec.frame_kind != TENZZA_WIN_FRAME_FULL_PARTITION || spec.num_order_keys != 0u) return false;
    switch (spec.func_kind) {
    case TENZZA_WIN_COUNT_STAR:
    case TENZZA_WIN_COUNT:
        return true;
    case TENZZA_WIN_SUM_I128:
    case TENZZA_WIN_SUM_F64:
    case TENZZA_WIN_AVG:
        return val_col.dtype != TENZZA_DTYPE_I128 && val_col.dtype != TENZZA_DTYPE_VARCHAR &&
               dst.dtype != TENZZA_DTYPE_VARCHAR;
    case TENZZA_WIN_MIN:
    case TENZZA_WIN_MAX:
        return IsFixed64WinDType(val_col.dtype) && IsFixed64WinDType(dst.dtype);
    default:
        return false;
    }
}

inline WinHashAggItem MakeWinHashAggItem(const TenzzaWindowSpec &spec, const WinDeviceCol &val_col,
                                         const TenzzaColumnView &dst) {
    WinHashAggItem it{};
    it.val_col = val_col;
    it.fn = spec.func_kind;
    it.out_dtype = dst.dtype;
    it.use_int_sum = IsIntegralSum(spec.func_kind, val_col.dtype) ? 1u : 0u;
    it.is_float_sum =
        ((spec.func_kind == TENZZA_WIN_SUM_F64 || spec.func_kind == TENZZA_WIN_AVG) && !it.use_int_sum)
            ? 1u
            : 0u;
    it.is_minmax = (spec.func_kind == TENZZA_WIN_MIN || spec.func_kind == TENZZA_WIN_MAX) ? 1u : 0u;
    it.is_float_minmax =
        (it.is_minmax != 0u &&
         (val_col.dtype == TENZZA_DTYPE_F32 || val_col.dtype == TENZZA_DTYPE_F64))
            ? 1u
            : 0u;
    return it;
}

__device__ __forceinline__ void InitWinHashSlot(WinHashAggSlot &s, int32_t fn) {
    s.u0 = (fn == TENZZA_WIN_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    s.u1 = (fn == TENZZA_WIN_MIN || fn == TENZZA_WIN_MAX) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    s.cnt = 0ULL;
    s.f0 = 0.0;
    s.special = 0u;
    s._pad = 0u;
}

__device__ __forceinline__ void AccumWinRowLocal(const WinHashAggItem &it, uint64_t row,
                                                 WinHashAggSlot &dst) {
    if (it.fn == TENZZA_WIN_COUNT_STAR) {
        ++dst.u0;
        return;
    }
    if (!WinColRowValid(it.val_col, row)) return;
    if (it.fn == TENZZA_WIN_COUNT) {
        ++dst.u0;
        return;
    }
    if (it.use_int_sum) {
        const TenzzaI128 v = LoadWinColAsI128(it.val_col, row);
        const TenzzaI128 next = AddI128Vals(TenzzaI128{dst.u0, static_cast<int64_t>(dst.u1)}, v);
        dst.u0 = next.lo;
        dst.u1 = static_cast<uint64_t>(next.hi);
        ++dst.cnt;
        return;
    }
    if (it.is_float_sum) {
        const double v = LoadWinColAsDouble(it.val_col, row);
        if (tenzza::runtime::semantics::IsNaNF64(v)) dst.special |= kWinF64NaN;
        else if (IsPosInfF64(v)) dst.special |= kWinF64PInf;
        else if (IsNegInfF64(v)) dst.special |= kWinF64NInf;
        else dst.f0 += tenzza::runtime::semantics::CanonicalizeSignedZeroDev(v);
        ++dst.cnt;
        return;
    }
    if (it.is_minmax) {
        const uint64_t k = EncodeWinColOrderU64(it.val_col, row);
        if (dst.cnt == 0ULL) {
            dst.u0 = k;
            dst.cnt = 1ULL;
        } else if (it.fn == TENZZA_WIN_MIN) {
            if (k < dst.u0) dst.u0 = k;
        } else {
            if (k > dst.u0) dst.u0 = k;
        }
        if (it.is_float_minmax != 0u) {
            const uint64_t zero_key =
                (it.val_col.dtype == TENZZA_DTYPE_F32)
                    ? tenzza::runtime::semantics::MinMaxZeroTag::kCanonZeroF32Key
                    : tenzza::runtime::semantics::MinMaxZeroTag::kCanonZeroF64Key;
            if (k == zero_key) {
                const uint64_t zpack =
                    tenzza::runtime::semantics::MinMaxZeroTag::PackWindowHashZeroRow(
                        it.val_col.dtype, it.val_col.data, row);
                if (zpack < dst.u1) dst.u1 = zpack;
            }
        }
    }
}

__device__ __forceinline__ void FlushWinHashSlotAtomic(const WinHashAggItem &it,
                                                       const WinHashAggSlot &src,
                                                       WinHashAggSlot &dst) {
    if (it.fn == TENZZA_WIN_COUNT_STAR || it.fn == TENZZA_WIN_COUNT) {
        if (src.u0 != 0ULL) WinAtomicAddU64(&dst.u0, src.u0);
        return;
    }
    if (src.cnt == 0ULL) return;
    if (it.use_int_sum) {
        WinAtomicAddI128(&dst.u0, &dst.u1, TenzzaI128{src.u0, static_cast<int64_t>(src.u1)});
        WinAtomicAddU64(&dst.cnt, src.cnt);
    } else if (it.is_float_sum) {
        if (src.f0 != 0.0) WinAtomicAddF64(&dst.f0, src.f0);
        if (src.special != 0u) atomicOr(&dst.special, src.special);
        WinAtomicAddU64(&dst.cnt, src.cnt);
    } else if (it.is_minmax) {
        if (it.fn == TENZZA_WIN_MIN) WinAtomicMinU64(&dst.u0, src.u0);
        else WinAtomicMaxU64(&dst.u0, src.u0);
        if (it.is_float_minmax != 0u && src.u1 != 0xFFFFFFFFFFFFFFFFULL) {
            WinAtomicMinU64(&dst.u1, src.u1);
        }
        if (WinAtomicLoadU64(&dst.cnt) == 0ULL) WinAtomicAddU64(&dst.cnt, 1ULL);
    }
}

__device__ __forceinline__ uint8_t WriteWinHashAggOutput(const WinHashAggItem &it,
                                                         const WinHashAggSlot &s, uint64_t out_row,
                                                         void *dst_data) {
    if (it.fn == TENZZA_WIN_COUNT_STAR || it.fn == TENZZA_WIN_COUNT) {
        WriteIntValue(dst_data, it.out_dtype, out_row, s.u0);
        return 1u;
    }
    if (s.cnt == 0ULL) {
        WriteZeroFixed(dst_data, it.out_dtype, out_row);
        return 0u;
    }
    if (it.use_int_sum) {
        const TenzzaI128 sum{s.u0, static_cast<int64_t>(s.u1)};
        if (it.fn == TENZZA_WIN_SUM_I128) {
            static_cast<TenzzaI128 *>(dst_data)[out_row] = sum;
        } else if (it.out_dtype == TENZZA_DTYPE_I64) {
            static_cast<int64_t *>(dst_data)[out_row] =
                tenzza::runtime::temporal::AverageTicks(sum.lo, static_cast<uint64_t>(sum.hi), s.cnt);
        } else {
            const double v = (it.fn == TENZZA_WIN_AVG)
                                 ? WinDivI128ByU64ToDoubleExact(sum, s.cnt)
                                 : I128ToDouble(sum);
            if (it.out_dtype == TENZZA_DTYPE_F32)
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
            res = (it.fn == TENZZA_WIN_AVG) ? (s.f0 / static_cast<double>(s.cnt)) : s.f0;
        }
        if (it.out_dtype == TENZZA_DTYPE_F32)
            static_cast<float *>(dst_data)[out_row] =
                tenzza::runtime::semantics::CanonicalizeF32(static_cast<float>(res));
        else static_cast<double *>(dst_data)[out_row] =
            tenzza::runtime::semantics::CanonicalizeF64(res);
        return 1u;
    }
    if (it.is_float_minmax != 0u &&
        tenzza::runtime::semantics::MinMaxZeroTag::IsWindowHashNegZero(it.out_dtype, s.u0, s.u1)) {
        if (it.out_dtype == TENZZA_DTYPE_F32) {
            static_cast<float *>(dst_data)[out_row] = tenzza::runtime::semantics::NegZeroF32();
        } else {
            static_cast<double *>(dst_data)[out_row] = tenzza::runtime::semantics::NegZeroF64();
        }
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

    TENZZA_WIN_GRID_STRIDE(r, n) { AccumWinRowLocal(it, r, loc); }

    s_blk[tid] = loc;
    __syncthreads();
    for (uint32_t step = kBlockThreads >> 1u; step > 0u; step >>= 1u) {
        if (tid < step) {
            WinHashAggSlot &a = s_blk[tid];
            const WinHashAggSlot &b = s_blk[tid + step];
            if (it.fn == TENZZA_WIN_COUNT_STAR || it.fn == TENZZA_WIN_COUNT) {
                a.u0 += b.u0;
            } else if (b.cnt != 0ULL) {
                if (it.use_int_sum) {
                    const TenzzaI128 s =
                        AddI128Vals(TenzzaI128{a.u0, static_cast<int64_t>(a.u1)},
                                    TenzzaI128{b.u0, static_cast<int64_t>(b.u1)});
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
                        a.u1 = b.u1;
                        a.cnt = 1ULL;
                    } else {
                        if (it.fn == TENZZA_WIN_MIN) {
                            if (b.u0 < a.u0) a.u0 = b.u0;
                        } else {
                            if (b.u0 > a.u0) a.u0 = b.u0;
                        }
                        if (b.u1 < a.u1) a.u1 = b.u1;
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
    TENZZA_WIN_GRID_STRIDE(r, n) {
        const uint8_t ok = WriteWinHashAggOutput(it, s, r, dst_data);
        if (r == 0ULL && ok == 0u && d_any_null != nullptr) *d_any_null = 1u;
    }
    if (dst_valid != nullptr) {
        const bool is_valid =
            (it.fn == TENZZA_WIN_COUNT_STAR || it.fn == TENZZA_WIN_COUNT || s.cnt != 0ULL);
        const uint64_t nw = (n + 63ULL) >> 6u;
        TENZZA_WIN_GRID_STRIDE(w, nw) {
            dst_valid[w] = is_valid ? WordTailMask(w, nw, n) : 0ULL;
        }
    }
}

__global__ void FillConstIntWindowKernel(void *dst_data, int32_t out_dtype, uint64_t val,
                                         uint64_t n, uint64_t *dst_valid) {
    TENZZA_WIN_GRID_STRIDE(r, n) { WriteIntValue(dst_data, out_dtype, r, val); }
    if (dst_valid != nullptr) {
        const uint64_t nw = (n + 63ULL) >> 6u;
        TENZZA_WIN_GRID_STRIDE(w, nw) { dst_valid[w] = WordTailMask(w, nw, n); }
    }
}

// ---------------------------------------------------------------------------
// Fast Path 2: Partitioned Unordered FULL_PARTITION Hash-Aggregate + Broadcast
// ---------------------------------------------------------------------------

__global__ void InitWinHashSlotsKernel(WinHashAggSlot *d_states, uint64_t total_slots,
                                       int32_t fn) {
    TENZZA_WIN_GRID_STRIDE(i, total_slots) { InitWinHashSlot(d_states[i], fn); }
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

    uint32_t last_sl = 0xFFFFFFFFu;
    uint64_t last_key = 0ULL;
    bool has_last_key = false;
    bool last_key_valid = false;
    WinHashAggSlot reg_acc{};
    InitWinHashSlot(reg_acc, it.fn);

    auto flush_reg = [&]() {
        if (last_sl == 0xFFFFFFFFu) return;
        const uint32_t cs = last_sl & (kWinHashCombSlots - 1u);
        uint32_t owner = WinAtomicLoadU32(&s_slot[cs]);
        if (owner == 0xFFFFFFFFu) {
            const uint32_t prev = atomicCAS(&s_slot[cs], 0xFFFFFFFFu, last_sl);
            owner = (prev == 0xFFFFFFFFu) ? last_sl : prev;
        }
        if (owner == last_sl) FlushWinHashSlotAtomic(it, reg_acc, s_acc[cs]);
        else FlushWinHashSlotAtomic(it, reg_acc, d_states[last_sl]);
        InitWinHashSlot(reg_acc, it.fn);
        last_sl = 0xFFFFFFFFu;
        has_last_key = false;
    };

    uint64_t t_beg = 0ULL, t_end = 0ULL;
    ComputeWinBlockTileRange(n, t_beg, t_end);
    uint32_t iter = 0u;
    for (uint64_t ti = t_beg; ti < t_end; ++ti) {
        const uint64_t r = ti * kBlockThreads + tid;
        if (r >= n) break;
        if (((iter++ & 255u) == 0u) && WinAtomicLoadU32(d_overflow) != 0u) break;
        uint64_t key = 0ULL;
        const bool valid = ExtractWinPartKey(pk, r, key);
        if (has_last_key && valid == last_key_valid && (!valid || key == last_key)) {
            AccumWinRowLocal(it, r, reg_acc);
            continue;
        }
        const uint32_t sl = InsertWinPartKeyVal(valid, key, d_ht_keys, ht_cap, max_probe, d_overflow);
        if (sl == 0xFFFFFFFFu) break;
        if (sl != last_sl) {
            flush_reg();
            last_sl = sl;
        }
        has_last_key = true;
        last_key_valid = valid;
        last_key = key;
        AccumWinRowLocal(it, r, reg_acc);
    }
    flush_reg();

    __syncthreads();
    if (tid < kWinHashCombSlots && WinAtomicLoadU32(d_overflow) == 0u) {
        const uint32_t sl = s_slot[tid];
        if (sl != 0xFFFFFFFFu) FlushWinHashSlotAtomic(it, s_acc[tid], d_states[sl]);
    }
}

template <uint32_t kMaxReg>
__global__ void WinHashBuildMultiKernel(WinPartKeySpec pk, const WinHashAggItem *d_items,
                                        uint32_t count, uint64_t n, uint64_t *d_ht_keys,
                                        uint64_t ht_cap, uint64_t total_slots, uint64_t max_probe,
                                        WinHashAggSlot *d_states, uint32_t *d_overflow) {
    __shared__ alignas(16) uint8_t s_raw[kWinHashMultiSmemBytes];
    const uint32_t tid = threadIdx.x;
    const uint32_t comb_slots = (count <= 2u) ? 256u : ((count <= 4u) ? 128u : 64u);
    const uint32_t tag_bytes = (comb_slots * sizeof(uint32_t) + 15u) & ~15u;
    auto *s_slot = reinterpret_cast<uint32_t *>(s_raw);
    auto *s_acc = reinterpret_cast<WinHashAggSlot *>(s_raw + tag_bytes);

    alignas(WinHashAggItem) unsigned char items_buf[kMaxReg * sizeof(WinHashAggItem)];
    auto *items = reinterpret_cast<WinHashAggItem *>(items_buf);
    WinHashAggSlot reg_acc[kMaxReg];
    for (uint32_t a = 0u; a < count; ++a) {
        items[a] = d_items[a];
        InitWinHashSlot(reg_acc[a], items[a].fn);
    }
    for (uint32_t i = tid; i < comb_slots; i += kBlockThreads) s_slot[i] = 0xFFFFFFFFu;
    const uint32_t tot_comb = count * comb_slots;
    for (uint32_t idx = tid; idx < tot_comb; idx += kBlockThreads) {
        const uint32_t a = idx / comb_slots;
        InitWinHashSlot(s_acc[idx], items[a].fn);
    }
    __syncthreads();

    uint32_t last_sl = 0xFFFFFFFFu;
    uint64_t last_key = 0ULL;
    bool has_last_key = false;
    bool last_key_valid = false;

    auto flush_reg = [&]() {
        if (last_sl == 0xFFFFFFFFu) return;
        const uint32_t cs = last_sl & (comb_slots - 1u);
        uint32_t owner = WinAtomicLoadU32(&s_slot[cs]);
        if (owner == 0xFFFFFFFFu) {
            const uint32_t prev = atomicCAS(&s_slot[cs], 0xFFFFFFFFu, last_sl);
            owner = (prev == 0xFFFFFFFFu) ? last_sl : prev;
        }
        if (owner == last_sl) {
            for (uint32_t a = 0u; a < count; ++a) {
                FlushWinHashSlotAtomic(items[a], reg_acc[a], s_acc[a * comb_slots + cs]);
                InitWinHashSlot(reg_acc[a], items[a].fn);
            }
        } else {
            for (uint32_t a = 0u; a < count; ++a) {
                FlushWinHashSlotAtomic(items[a], reg_acc[a],
                                       d_states[static_cast<uint64_t>(a) * total_slots + last_sl]);
                InitWinHashSlot(reg_acc[a], items[a].fn);
            }
        }
        last_sl = 0xFFFFFFFFu;
        has_last_key = false;
    };

    uint64_t t_beg = 0ULL, t_end = 0ULL;
    ComputeWinBlockTileRange(n, t_beg, t_end);
    uint32_t iter = 0u;
    for (uint64_t ti = t_beg; ti < t_end; ++ti) {
        const uint64_t r = ti * kBlockThreads + tid;
        if (r >= n) break;
        if (((iter++ & 255u) == 0u) && WinAtomicLoadU32(d_overflow) != 0u) break;
        uint64_t key = 0ULL;
        const bool valid = ExtractWinPartKey(pk, r, key);
        if (has_last_key && valid == last_key_valid && (!valid || key == last_key)) {
            for (uint32_t a = 0u; a < count; ++a) AccumWinRowLocal(items[a], r, reg_acc[a]);
            continue;
        }
        const uint32_t sl = InsertWinPartKeyVal(valid, key, d_ht_keys, ht_cap, max_probe, d_overflow);
        if (sl == 0xFFFFFFFFu) break;
        if (sl != last_sl) {
            flush_reg();
            last_sl = sl;
        }
        has_last_key = true;
        last_key_valid = valid;
        last_key = key;
        for (uint32_t a = 0u; a < count; ++a) AccumWinRowLocal(items[a], r, reg_acc[a]);
    }
    flush_reg();

    __syncthreads();
    if (WinAtomicLoadU32(d_overflow) == 0u) {
        for (uint32_t idx = tid; idx < tot_comb; idx += kBlockThreads) {
            const uint32_t a = idx / comb_slots;
            const uint32_t cs = idx - a * comb_slots;
            const uint32_t sl = s_slot[cs];
            if (sl != 0xFFFFFFFFu) {
                FlushWinHashSlotAtomic(items[a], s_acc[idx],
                                       d_states[static_cast<uint64_t>(a) * total_slots + sl]);
            }
        }
    }
}

// Single-pass fused probe + emit for 1..8 aggs with direct portable 32-thread SMEM bitpacking.
__global__ void WinHashProbeEmitFusedKernel(WinPartKeySpec pk, const WinHashAggItem *d_items,
                                            WinHashEmitOutDesc out_desc, uint64_t n,
                                            const uint64_t *d_ht_keys, uint64_t ht_cap,
                                            uint64_t total_slots, uint64_t max_probe,
                                            const WinHashAggSlot *d_states) {
    __shared__ uint8_t s_ok[kBlockThreads];
    __shared__ uint8_t s_packed[32u];
    const uint32_t tid = threadIdx.x;
    const uint32_t count = out_desc.count;
    const uint64_t nw = ((n + 63ULL) >> 6u);
    uint64_t t_beg = 0ULL, t_end = 0ULL;
    ComputeWinBlockTileRange(n, t_beg, t_end);
    bool has_last_key = false;
    bool last_key_valid = false;
    uint64_t last_key = 0ULL;
    uint32_t last_sl = 0xFFFFFFFFu;

    uint32_t my_any_null[kWinHashMaxBatch]{};
    for (uint64_t ti = t_beg; ti < t_end; ++ti) {
        const uint64_t bb = ti * kBlockThreads;
        const uint64_t r = bb + tid;
        const bool act = (r < n);
        uint32_t sl = 0xFFFFFFFFu;
        if (act) {
            uint64_t key = 0ULL;
            const bool valid = ExtractWinPartKey(pk, r, key);
            if (has_last_key && valid == last_key_valid && (!valid || key == last_key)) {
                sl = last_sl;
            } else {
                sl = ProbeWinPartKeyVal(valid, key, d_ht_keys, ht_cap, max_probe);
                if (sl != 0xFFFFFFFFu) {
                    has_last_key = true;
                    last_key_valid = valid;
                    last_key = key;
                    last_sl = sl;
                }
            }
        }

        for (uint32_t i = 0u; i < count; ++i) {
            const WinHashAggItem &it = d_items[i];
            const bool is_cnt = (it.fn == TENZZA_WIN_COUNT_STAR || it.fn == TENZZA_WIN_COUNT);
            uint8_t ok = 0u;
            if (act) {
                if (sl == 0xFFFFFFFFu) {
                    WriteZeroFixed(out_desc.dst_data[i], it.out_dtype, r);
                    ok = 0u;
                } else {
                    ok = WriteWinHashAggOutput(
                        it, d_states[static_cast<uint64_t>(i) * total_slots + sl], r,
                        out_desc.dst_data[i]);
                }
            }
            uint64_t *vb = out_desc.dst_valid[i];
            if (is_cnt) {
                if (vb != nullptr && tid < 4u) {
                    const uint64_t w_idx = (bb >> 6u) + static_cast<uint64_t>(tid);
                    if (w_idx < nw) vb[w_idx] = WordTailMask(w_idx, nw, n);
                }
            } else if (vb != nullptr) {
                s_ok[tid] = ok;
                __syncthreads();
                if (tid < 32u) {
                    const uint32_t base_t = tid << 3u;
                    uint32_t b = 0u;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        b |= static_cast<uint32_t>(s_ok[base_t + k]) << k;
                    }
                    s_packed[tid] = static_cast<uint8_t>(b);
                }
                __syncthreads();
                if (tid < 4u) {
                    const uint64_t w_idx = (bb >> 6u) + static_cast<uint64_t>(tid);
                    if (w_idx < nw) {
                        const uint32_t base_b = tid << 3u;
                        uint64_t word = 0ULL;
                        #pragma unroll
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            word |= static_cast<uint64_t>(s_packed[base_b + k]) << (k << 3u);
                        }
                        vb[w_idx] = word;
                        if (word != WordTailMask(w_idx, nw, n)) my_any_null[i] = 1u;
                    }
                }
                __syncthreads();
            } else if (act && ok == 0u) {
                my_any_null[i] = 1u;
            }
        }
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (my_any_null[i] != 0u) atomicOr(&out_desc.d_any_nulls[i], 1u);
    }
}


} // namespace

// Entrypoint invoked by EvalFrames when num_order_keys == 0 and all specs are FULL_PARTITION.
// Sets `used_fast = true` if handled; sets `used_fast = false` to fall back cleanly to sort path.
int32_t TryEvalUnorderedFullPartitionFast(const TenzzaWindowSpec *specs,
                                          const WinDeviceCol *key_cols,
                                          const WinDeviceCol *val_cols, uint32_t count, uint64_t n,
                                          TenzzaColumnView *outputs, int32_t device_id,
                                          bool &used_fast) {
    used_fast = false;
    if (count == 0u || count > kWinHashMaxBatch || n == 0ULL) return TENZZA_WIN_OK;
    if (specs[0].num_order_keys != 0u) return TENZZA_WIN_OK;
    for (uint32_t i = 0u; i < count; ++i) {
        if (!CanUseUnorderedAggFast(specs[i], val_cols[i], outputs[i])) return TENZZA_WIN_OK;
    }

    const uint32_t part_keys = specs[0].num_partition_keys;

    // Case A: Global OVER () (0 partition keys, 0 order keys) -> < 4 KiB scratch, 1-pass scalar!
    if (part_keys == 0u) {
        const size_t state_bytes = AlignUp(count * sizeof(WinHashAggSlot));
        const size_t flag_bytes = AlignUp(count * sizeof(uint32_t));
        const size_t need = state_bytes + flag_bytes;
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, need,
                                                       device_id);
        if (!sc || !sc.Ensure(need, flag_bytes + 64u, device_id)) return TENZZA_WIN_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

        auto *d_states = reinterpret_cast<WinHashAggSlot *>(sc.d_base());
        auto *d_any_null = reinterpret_cast<uint32_t *>(sc.d_base() + state_bytes);
        if (HipFail(hipMemsetAsync(d_any_null, 0, count * sizeof(uint32_t), stream)))
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;

        const uint32_t rgrid = std::min<uint32_t>(kWinHashMaxBlocks, GridBlocksFor(n));
        const uint32_t fgrid = GridBlocksFor(n);
        for (uint32_t i = 0u; i < count; ++i) {
            const WinHashAggItem it = MakeWinHashAggItem(specs[i], val_cols[i], outputs[i]);
            if (it.fn == TENZZA_WIN_COUNT_STAR ||
                (it.fn == TENZZA_WIN_COUNT && !WinColMaybeNullable(it.val_col))) {
                FillConstIntWindowKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                    outputs[i].d_data, outputs[i].dtype, n, n, outputs[i].d_valid_bits);
                if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
                continue;
            }
            InitWinHashSlotsKernel<<<1u, 1u, 0, stream>>>(d_states + i, 1ULL, it.fn);
            GlobalUnorderedReduceKernel<<<rgrid, kBlockThreads, 0, stream>>>(it, n, d_states + i);
            FillFromGlobalStateKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                it, d_states + i, n, outputs[i].d_data, outputs[i].d_valid_bits, d_any_null + i);
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipMemcpyAsync(sc.h_meta(), d_any_null, count * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        const auto *h_nulls = reinterpret_cast<const uint32_t *>(sc.h_meta());
        for (uint32_t i = 0u; i < count; ++i) {
            outputs[i].row_count = n;
            outputs[i].has_nulls = (h_nulls[i] != 0u) ? 1u : 0u;
        }
        used_fast = true;
        return TENZZA_WIN_OK;
    }

    // Case B: Partitioned OVER (PARTITION BY p) via ArenaPool + Chao1 NDV pre-check.
    if (n < 4096ULL) return TENZZA_WIN_OK;
    WinPartKeySpec pk{};
    if (!TryBuildWinPartKeySpec(key_cols, part_keys, pk)) return TENZZA_WIN_OK;

    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint64_t eff_free = ComputeWinEffectiveFreeVram(device_id);
    const uint64_t soft_cap = (eff_free > 0ULL) ? prof.ScratchSoftCapBytes(eff_free) : 0ULL;
    const uint64_t bytes_per_slot =
        sizeof(uint64_t) + static_cast<uint64_t>(count) * sizeof(WinHashAggSlot);
    if (soft_cap <= (4ULL << 20)) return TENZZA_WIN_OK;
    const uint64_t max_ht_cap = WinFloorPow2(std::min<uint64_t>(
        WinNextPow2(std::min<uint64_t>(n, 64ULL << 20)),
        std::min<uint64_t>(64ULL << 20, (soft_cap / 2ULL) / bytes_per_slot)));
    if (max_ht_cap < 256ULL) return TENZZA_WIN_OK;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 2ULL << 20,
                                                   device_id);
    if (!sc) return TENZZA_WIN_OK;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

    uint64_t est_ndv = n;
    if (!EstimateWinPartNdvViaSample(pk, n, device_id, sc, est_ndv)) return TENZZA_WIN_OK;
    if (est_ndv > max_ht_cap / 2ULL) {
        return TENZZA_WIN_OK; // High NDV: bail immediately to radix sort with zero 100M overflow storm!
    }
    uint64_t ht_cap = WinNextPow2(
        std::min<uint64_t>(max_ht_cap, std::max<uint64_t>(256ULL, est_ndv * 3ULL)));

    WinHashAggItem h_items[kWinHashMaxBatch]{};
    WinHashEmitOutDesc out_desc{};
    out_desc.count = count;
    for (uint32_t i = 0u; i < count; ++i) {
        h_items[i] = MakeWinHashAggItem(specs[i], val_cols[i], outputs[i]);
        out_desc.dst_data[i] = outputs[i].d_data;
        out_desc.dst_valid[i] = outputs[i].d_valid_bits;
    }

    const uint32_t persist_grid = std::max<uint32_t>(1u, prof.multiprocessor_count * 4u);
    const uint32_t bgrid = std::min<uint32_t>(GridBlocksFor(n), persist_grid);
    const size_t items_bytes = AlignUp(count * sizeof(WinHashAggItem));
    const size_t meta_host_bytes = std::max<size_t>(256u, items_bytes + 128u);

    uint32_t *d_meta_flags = nullptr;
    WinHashAggItem *d_items = nullptr;
    uint64_t *d_ht_keys = nullptr;
    WinHashAggSlot *d_states = nullptr;
    bool built = false;

    for (int attempt = 0; attempt < 3; ++attempt) {
        const uint64_t total_slots = ht_cap + 2ULL;
        const size_t key_bytes = static_cast<size_t>(ht_cap) * sizeof(uint64_t);
        const size_t st_bytes =
            static_cast<size_t>(total_slots) * static_cast<size_t>(count) * sizeof(WinHashAggSlot);
        const size_t need_dev = AlignUp((count + 1u) * sizeof(uint32_t)) + items_bytes +
                                AlignUp(key_bytes) + AlignUp(st_bytes);
        if (!AcquireOrGrowWinSlot(sc, need_dev, meta_host_bytes, device_id, stream)) {
            return TENZZA_WIN_OK;
        }
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        d_meta_flags = ba.Alloc<uint32_t>(count + 1u);
        d_items = ba.Alloc<WinHashAggItem>(count);
        d_ht_keys = ba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
        d_states = ba.Alloc<WinHashAggSlot>(static_cast<size_t>(total_slots) * count);
        if (!d_meta_flags || !d_items || !d_ht_keys || !d_states || !sc.h_meta()) return TENZZA_WIN_OK;

        std::memcpy(sc.h_meta() + 64u, h_items, count * sizeof(WinHashAggItem));
        if (HipFail(hipMemcpyAsync(d_items, sc.h_meta() + 64u, count * sizeof(WinHashAggItem),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemsetAsync(d_ht_keys, 0xFF, key_bytes, stream)) ||
            HipFail(hipMemsetAsync(d_meta_flags, 0, (count + 1u) * sizeof(uint32_t), stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            InitWinHashSlotsKernel<<<GridBlocksFor(total_slots), kBlockThreads, 0, stream>>>(
                d_states + static_cast<uint64_t>(i) * total_slots, total_slots, h_items[i].fn);
        }
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

        const uint64_t max_probe = std::min<uint64_t>(ht_cap, kWinHashMaxProbe);
        if (count == 1u) {
            WinHashBuildSingleKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                pk, h_items[0], n, d_ht_keys, ht_cap, max_probe, d_states, d_meta_flags);
        } else if (count <= 2u) {
            WinHashBuildMultiKernel<2u><<<bgrid, kBlockThreads, 0, stream>>>(
                pk, d_items, count, n, d_ht_keys, ht_cap, total_slots, max_probe, d_states,
                d_meta_flags);
        } else if (count <= 4u) {
            WinHashBuildMultiKernel<4u><<<bgrid, kBlockThreads, 0, stream>>>(
                pk, d_items, count, n, d_ht_keys, ht_cap, total_slots, max_probe, d_states,
                d_meta_flags);
        } else {
            WinHashBuildMultiKernel<kWinHashMaxBatch><<<bgrid, kBlockThreads, 0, stream>>>(
                pk, d_items, count, n, d_ht_keys, ht_cap, total_slots, max_probe, d_states,
                d_meta_flags);
        }
        uint32_t h_ovf = 0u;
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        const int32_t crc = CopyScalarToHostSync(stream, d_meta_flags, sc.h_meta(), h_ovf);
        if (crc != TENZZA_WIN_OK) return crc;
        if (h_ovf == 0u) {
            built = true;
            break;
        }
        if (ht_cap >= max_ht_cap) break;
        ht_cap = (attempt == 1) ? max_ht_cap : std::min<uint64_t>(max_ht_cap, ht_cap * 4ULL);
    }

    if (!built) return TENZZA_WIN_OK; // fallback cleanly to radix sort

    const uint64_t total_slots = ht_cap + 2ULL;
    const uint64_t max_probe = std::min<uint64_t>(ht_cap, kWinHashMaxProbe);
    const uint32_t pgrid =
        std::min<uint32_t>(GridBlocksFor(n), std::max<uint32_t>(1u, prof.multiprocessor_count * 8u));
    out_desc.d_any_nulls = d_meta_flags + 1u;

    WinHashProbeEmitFusedKernel<<<pgrid, kBlockThreads, 0, stream>>>(
        pk, d_items, out_desc, n, d_ht_keys, ht_cap, total_slots, max_probe, d_states);
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(sc.h_meta(), out_desc.d_any_nulls, count * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }

    const auto *h_nulls = reinterpret_cast<const uint32_t *>(sc.h_meta());
    for (uint32_t i = 0u; i < count; ++i) {
        outputs[i].row_count = n;
        outputs[i].has_nulls = (h_nulls[i] != 0u) ? 1u : 0u;
    }
    used_fast = true;
    return TENZZA_WIN_OK;
}

namespace {

// ---------------------------------------------------------------------------
// Fast Path 3: Partitioned QUALIFY ROW_NUMBER() = 1 Single-Pass Hash ARG_MIN/MAX
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t ComputeWinOrderBound64(const WinDeviceCol &col, uint64_t row,
                                                           bool desc, bool nulls_last) {
    if (col.dtype == TENZZA_DTYPE_VARCHAR) {
        return EncodeWinVarcharSlice64(col, row, 0u, desc, nulls_last);
    }
    if (!WinColRowValid(col, row)) {
        return nulls_last ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    }
    if (col.dtype == TENZZA_DTYPE_I128) {
        const uint64_t hi_ord =
            static_cast<uint64_t>(static_cast<const TenzzaI128 *>(col.data)[row].hi) ^
            0x8000000000000000ULL;
        return desc ? ~hi_ord : hi_ord;
    }
    const uint64_t k = EncodeWinColOrderU64(col, row);
    return desc ? ~k : k;
}

__device__ __forceinline__ uint64_t ComputeWinFixedOrderBound64(const WinFixedColLight &col,
                                                                uint64_t row, bool nullable,
                                                                bool desc, bool nulls_last) {
    if (nullable && !WinFixedColRowValid(col, row)) {
        return nulls_last ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    }
    const uint64_t k = EncodeWinFixedColOrderU64(col, row);
    return desc ? ~k : k;
}

__global__ void QualifyTop1Packed32HashKernel(WinPartKeySpec pk, WinFixedColLight ord_col,
                                              bool has_order, bool ord_desc, uint64_t n,
                                              uint64_t *d_ht_keys, uint64_t ht_cap,
                                              uint64_t max_probe, uint64_t *d_winner,
                                              uint32_t *d_overflow) {
    uint64_t t_beg = 0ULL, t_end = 0ULL;
    ComputeWinBlockTileRange(n, t_beg, t_end);
    const uint32_t tid = threadIdx.x;
    bool has_last = false;
    bool last_valid = false;
    bool has_best = false;
    uint64_t last_key = 0ULL;
    uint32_t last_sl = 0xFFFFFFFFu;
    uint64_t best_packed = 0xFFFFFFFFFFFFFFFFULL;

    auto flush_best = [&]() {
        if (has_best && last_sl != 0xFFFFFFFFu) {
            if (best_packed < WinAtomicLoadU64(&d_winner[last_sl])) {
                WinAtomicMinU64(&d_winner[last_sl], best_packed);
            }
            has_best = false;
            best_packed = 0xFFFFFFFFFFFFFFFFULL;
        }
    };

    uint32_t iter = 0u;
    for (uint64_t ti = t_beg; ti < t_end; ++ti) {
        const uint64_t r = ti * kBlockThreads + tid;
        if (r >= n) break;
        if (((iter++ & 255u) == 0u) && WinAtomicLoadU32(d_overflow) != 0u) return;
        uint64_t key = 0ULL;
        const bool valid = ExtractWinPartKey(pk, r, key);
        if (!(has_last && valid == last_valid && (!valid || key == last_key))) {
            const uint32_t sl =
                InsertWinPartKeyVal(valid, key, d_ht_keys, ht_cap, max_probe, d_overflow);
            if (sl == 0xFFFFFFFFu) return;
            if (sl != last_sl) {
                flush_best();
                last_sl = sl;
            }
            has_last = true;
            last_valid = valid;
            last_key = key;
        }
        uint32_t ord32 = 0u;
        if (has_order) {
            ord32 = static_cast<uint32_t>(EncodeWinFixedColOrderU64(ord_col, r));
            if (ord_desc) ord32 = ~ord32;
        }
        const uint64_t packed = (static_cast<uint64_t>(ord32) << 32u) | static_cast<uint64_t>(r);
        if (!has_best || packed < best_packed) {
            best_packed = packed;
            has_best = true;
        }
    }
    flush_best();
}

// 64-bit single-order fast path: updates d_best_bound[sl] FIRST via atomicMin, skipping
// CAS spin-loops completely on non-improving and tied rows.
__global__ void QualifyTop1Single64HashKernel(WinPartKeySpec pk, WinFixedColLight ord0,
                                              bool nullable0, bool desc0, bool nl0, uint64_t n,
                                              uint64_t *d_ht_keys, uint64_t ht_cap,
                                              uint64_t max_probe, uint32_t *d_best_row,
                                              uint64_t *d_best_bound, uint32_t *d_overflow) {
    uint64_t t_beg = 0ULL, t_end = 0ULL;
    ComputeWinBlockTileRange(n, t_beg, t_end);
    const uint32_t tid = threadIdx.x;
    bool has_last = false;
    bool last_valid = false;
    uint64_t last_key = 0ULL;
    uint32_t last_sl = 0xFFFFFFFFu;
    uint32_t iter = 0u;
    for (uint64_t ti = t_beg; ti < t_end; ++ti) {
        const uint64_t r = ti * kBlockThreads + tid;
        if (r >= n) break;
        if (((iter++ & 255u) == 0u) && WinAtomicLoadU32(d_overflow) != 0u) return;
        uint64_t key = 0ULL;
        const bool valid = ExtractWinPartKey(pk, r, key);
        uint32_t sl = last_sl;
        if (!(has_last && valid == last_valid && (!valid || key == last_key))) {
            sl = InsertWinPartKeyVal(valid, key, d_ht_keys, ht_cap, max_probe, d_overflow);
            if (sl == 0xFFFFFFFFu) return;
            has_last = true;
            last_valid = valid;
            last_key = key;
            last_sl = sl;
        }

        const uint64_t cand_b = ComputeWinFixedOrderBound64(ord0, r, nullable0, desc0, nl0);
        const uint64_t cur_b = WinAtomicLoadU64(&d_best_bound[sl]);
        if (cand_b > cur_b) continue;
        if (cand_b < cur_b) {
            const uint64_t prev_b = WinAtomicMinRetU64(&d_best_bound[sl], cand_b);
            if (cand_b > prev_b) continue;
        }

        const uint32_t cand_row = static_cast<uint32_t>(r);
        uint32_t cur = WinAtomicLoadU32(&d_best_row[sl]);

        const bool cand_valid = !nullable0 || WinFixedColRowValid(ord0, cand_row);
        for (;;) {
            if (cur != kNullRowSentinel) {
                if (cur == cand_row) break;
                if (cand_b > WinAtomicLoadU64(&d_best_bound[sl])) break;
                const uint64_t cur_row_b =
                    ComputeWinFixedOrderBound64(ord0, cur, nullable0, desc0, nl0);
                if (cand_b > cur_row_b) break;
                if (cand_b == cur_row_b) {
                    if (nullable0) {
                        const bool cur_valid = WinFixedColRowValid(ord0, cur);
                        if (cand_valid != cur_valid) {
                            const bool cand_wins = nl0 ? cand_valid : !cand_valid;
                            if (!cand_wins) break;
                        } else if (cand_row > cur) {
                            break;
                        }
                    } else if (cand_row > cur) {
                        break;
                    }
                }
            }
            const uint32_t prev = atomicCAS(&d_best_row[sl], cur, cand_row);
            if (prev == cur) break;
            cur = prev;
        }
    }
}

__global__ void QualifyTop1GeneralHashKernel(WinPartKeySpec pk, const WinDeviceCol *ord_cols,
                                             const uint32_t *ord_flags, uint32_t num_ord_keys,
                                             uint64_t n, uint64_t *d_ht_keys, uint64_t ht_cap,
                                             uint64_t max_probe, uint32_t *d_best_row,
                                             uint64_t *d_best_bound, uint32_t *d_overflow) {
    const bool desc0 = (ord_flags[0] & TENZZA_ORDER_DESC) != 0u;
    const bool nl0 = (ord_flags[0] & TENZZA_ORDER_NULLS_LAST) != 0u;
    uint64_t t_beg = 0ULL, t_end = 0ULL;
    ComputeWinBlockTileRange(n, t_beg, t_end);
    const uint32_t tid = threadIdx.x;
    bool has_last = false;
    bool last_valid = false;
    uint64_t last_key = 0ULL;
    uint32_t last_sl = 0xFFFFFFFFu;
    uint32_t iter = 0u;
    for (uint64_t ti = t_beg; ti < t_end; ++ti) {
        const uint64_t r = ti * kBlockThreads + tid;
        if (r >= n) break;
        if (((iter++ & 255u) == 0u) && WinAtomicLoadU32(d_overflow) != 0u) return;
        uint64_t key = 0ULL;
        const bool valid = ExtractWinPartKey(pk, r, key);
        uint32_t sl = last_sl;
        if (!(has_last && valid == last_valid && (!valid || key == last_key))) {
            sl = InsertWinPartKeyVal(valid, key, d_ht_keys, ht_cap, max_probe, d_overflow);
            if (sl == 0xFFFFFFFFu) return;
            has_last = true;
            last_valid = valid;
            last_key = key;
            last_sl = sl;
        }
        const uint64_t cand_b = ComputeWinOrderBound64(ord_cols[0], r, desc0, nl0);
        const uint64_t cur_b = WinAtomicLoadU64(&d_best_bound[sl]);
        if (cand_b > cur_b) continue;
        if (cand_b < cur_b) {
            const uint64_t prev_b = WinAtomicMinRetU64(&d_best_bound[sl], cand_b);
            if (cand_b > prev_b) continue;
        }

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
                                            (fl & TENZZA_ORDER_DESC) != 0u,
                                            (fl & TENZZA_ORDER_NULLS_LAST) != 0u);
                    if (cmp != 0) break;
                }
                if (cmp > 0 || (cmp == 0 && cand_row > cur)) break;
            }
            const uint32_t prev = atomicCAS(&d_best_row[sl], cur, cand_row);
            if (prev == cur) break;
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
        const uint32_t has = (win_row != kNullRowSentinel) ? 1u : 0u;
        s_scan[tid] = has;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t v = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += v;
            __syncthreads();
        }
        if (tid == kBlockThreads - 1u) {
            const uint32_t cnt = s_scan[tid];
            s_base = (cnt > 0u) ? static_cast<uint32_t>(WinAtomicAddU64(d_out_count, cnt)) : 0u;
        }
        __syncthreads();
        if (has != 0u) {
            const uint32_t pos = s_base + s_scan[tid] - 1u;
            d_out_rows[pos] = win_row;
        }
        __syncthreads();
    }
}

__global__ void WinHashFillConstRankKernel(void *dst, int32_t dtype, uint64_t n, uint64_t val) {
    TENZZA_WIN_GRID_STRIDE(i, n) { WriteIntValue(dst, dtype, i, val); }
}


} // namespace

int32_t TryQualifyPartitionedTop1Hash(const TenzzaWindowSpec *spec, const WinDeviceCol *h_key_cols,
                                      uint64_t n, uint64_t max_rank_incl, uint32_t *d_out_row_ids,
                                      uint64_t *h_out_count,
                                      TenzzaColumnView *out_rank_col_or_null, uint64_t rank_cap,
                                      int32_t device_id, bool &used_fast) {
    used_fast = false;
    if (spec->func_kind != TENZZA_WIN_ROW_NUMBER || max_rank_incl != 1ULL ||
        spec->num_partition_keys == 0u || n < 4096ULL) {
        return TENZZA_WIN_OK;
    }

    WinPartKeySpec pk{};
    if (!TryBuildWinPartKeySpec(h_key_cols, spec->num_partition_keys, pk)) return TENZZA_WIN_OK;

    const bool packed32_ord =
        (spec->num_order_keys == 0u) ||
        (spec->num_order_keys == 1u &&
         IsFixed32WinDType(h_key_cols[spec->num_partition_keys].dtype) &&
         !WinColMaybeNullable(h_key_cols[spec->num_partition_keys]));
    const bool single64_ord =
        !packed32_ord && spec->num_order_keys == 1u &&
        IsFixed64WinDType(h_key_cols[spec->num_partition_keys].dtype);

    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint64_t eff_free = ComputeWinEffectiveFreeVram(device_id);
    const uint64_t soft_cap = (eff_free > 0ULL) ? prof.ScratchSoftCapBytes(eff_free) : 0ULL;
    const uint64_t bytes_per_slot = packed32_ord ? 16ULL : 20ULL;
    if (soft_cap <= (4ULL << 20)) return TENZZA_WIN_OK;
    const uint64_t max_ht_cap = WinFloorPow2(std::min<uint64_t>(
        WinNextPow2(std::min<uint64_t>(n, 64ULL << 20)),
        std::min<uint64_t>(64ULL << 20, (soft_cap / 2ULL) / bytes_per_slot)));
    if (max_ht_cap < 256ULL) return TENZZA_WIN_OK;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 2ULL << 20,
                                                   device_id);
    if (!sc) return TENZZA_WIN_OK;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

    uint64_t est_ndv = n;
    if (!EstimateWinPartNdvViaSample(pk, n, device_id, sc, est_ndv)) return TENZZA_WIN_OK;
    if (est_ndv > max_ht_cap / 2ULL) {
        return TENZZA_WIN_OK; // High NDV: bail directly to multi-pass LSD radix sort!
    }
    uint64_t ht_cap = WinNextPow2(
        std::min<uint64_t>(max_ht_cap, std::max<uint64_t>(256ULL, est_ndv * 3ULL)));

    const bool need_gen_ord = (!packed32_ord && !single64_ord);
    const size_t ord_cols_bytes =
        need_gen_ord ? AlignUp(spec->num_order_keys * sizeof(WinDeviceCol)) : 0u;
    const size_t ord_flags_bytes =
        need_gen_ord ? AlignUp(spec->num_order_keys * sizeof(uint32_t)) : 0u;
    const size_t meta_bytes = AlignUp(64u) + ord_cols_bytes + ord_flags_bytes;
    const size_t meta_host_bytes = std::max<size_t>(256u, 64u + ord_cols_bytes + ord_flags_bytes);

    const uint32_t persist_grid = std::max<uint32_t>(1u, prof.multiprocessor_count * 8u);
    const uint32_t bgrid = std::min<uint32_t>(GridBlocksFor(n), persist_grid);

    uint32_t *d_ovf = nullptr;
    uint64_t *d_out_cnt = nullptr;
    void *d_win_ptr = nullptr;
    bool built = false;

    for (int attempt = 0; attempt < 3; ++attempt) {
        const uint64_t total_slots = ht_cap + 2ULL;
        const size_t key_bytes = static_cast<size_t>(ht_cap) * sizeof(uint64_t);
        const size_t win_bytes =
            static_cast<size_t>(total_slots) * (packed32_ord ? sizeof(uint64_t) : sizeof(uint32_t));
        const size_t bound_bytes =
            packed32_ord ? 0u : (static_cast<size_t>(total_slots) * sizeof(uint64_t));
        const size_t need_dev =
            meta_bytes + AlignUp(key_bytes) + AlignUp(win_bytes) + AlignUp(bound_bytes);
        if (!AcquireOrGrowWinSlot(sc, need_dev, meta_host_bytes, device_id, stream)) {
            return TENZZA_WIN_OK;
        }
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_ctrl = ba.AllocBytes(64u);
        d_ovf = reinterpret_cast<uint32_t *>(d_ctrl);
        d_out_cnt = reinterpret_cast<uint64_t *>(static_cast<uint8_t *>(d_ctrl) + 16u);
        WinDeviceCol *d_ord_cols =
            need_gen_ord ? ba.Alloc<WinDeviceCol>(spec->num_order_keys) : nullptr;
        uint32_t *d_ord_flags = need_gen_ord ? ba.Alloc<uint32_t>(spec->num_order_keys) : nullptr;
        auto *d_ht_keys = ba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
        d_win_ptr = ba.AllocBytes(win_bytes);
        auto *d_bound =
            packed32_ord ? nullptr : ba.Alloc<uint64_t>(static_cast<size_t>(total_slots));
        if (!d_ctrl || !d_ht_keys || !d_win_ptr || (need_gen_ord && (!d_ord_cols || !d_ord_flags)) ||
            (!packed32_ord && !d_bound)) {
            return TENZZA_WIN_OK;
        }

        if (need_gen_ord) {
            uint8_t *h_stage = sc.h_meta() + 64u;
            std::memcpy(h_stage, h_key_cols + spec->num_partition_keys,
                        spec->num_order_keys * sizeof(WinDeviceCol));
            std::memcpy(h_stage + ord_cols_bytes, spec->order_flags,
                        spec->num_order_keys * sizeof(uint32_t));
            if (HipFail(hipMemcpyAsync(d_ord_cols, h_stage,
                                       spec->num_order_keys * sizeof(WinDeviceCol),
                                       hipMemcpyHostToDevice, stream)) ||
                HipFail(hipMemcpyAsync(d_ord_flags, h_stage + ord_cols_bytes,
                                       spec->num_order_keys * sizeof(uint32_t),
                                       hipMemcpyHostToDevice, stream))) {
                return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
        }

        if (HipFail(hipMemsetAsync(d_ht_keys, 0xFF, key_bytes, stream)) ||
            HipFail(hipMemsetAsync(d_win_ptr, 0xFF, win_bytes, stream)) ||
            (!packed32_ord && HipFail(hipMemsetAsync(d_bound, 0xFF, bound_bytes, stream))) ||
            HipFail(hipMemsetAsync(d_ovf, 0, 32u, stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }

        const uint64_t max_probe = std::min<uint64_t>(ht_cap, kWinHashMaxProbe);
        if (packed32_ord) {
            const bool has_ord = (spec->num_order_keys > 0u);
            const WinFixedColLight ord0 =
                has_ord ? MakeWinFixedColLight(h_key_cols[spec->num_partition_keys])
                        : WinFixedColLight{};
            const bool ord_desc = has_ord && ((spec->order_flags[0] & TENZZA_ORDER_DESC) != 0u);
            QualifyTop1Packed32HashKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                pk, ord0, has_ord, ord_desc, n, d_ht_keys, ht_cap, max_probe,
                static_cast<uint64_t *>(d_win_ptr), d_ovf);
        } else if (single64_ord) {
            const WinDeviceCol &oc = h_key_cols[spec->num_partition_keys];
            const WinFixedColLight ord0 = MakeWinFixedColLight(oc);
            const bool nullable0 = WinColMaybeNullable(oc);
            const bool desc0 = (spec->order_flags[0] & TENZZA_ORDER_DESC) != 0u;
            const bool nl0 = (spec->order_flags[0] & TENZZA_ORDER_NULLS_LAST) != 0u;
            QualifyTop1Single64HashKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                pk, ord0, nullable0, desc0, nl0, n, d_ht_keys, ht_cap, max_probe,
                static_cast<uint32_t *>(d_win_ptr), d_bound, d_ovf);
        } else {
            QualifyTop1GeneralHashKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                pk, d_ord_cols, d_ord_flags, spec->num_order_keys, n, d_ht_keys, ht_cap, max_probe,
                static_cast<uint32_t *>(d_win_ptr), d_bound, d_ovf);
        }
        uint32_t h_ovf = 0u;
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        const int32_t crc = CopyScalarToHostSync(stream, d_ovf, sc.h_meta(), h_ovf);
        if (crc != TENZZA_WIN_OK) return crc;
        if (h_ovf == 0u) {
            built = true;
            break;
        }
        if (ht_cap >= max_ht_cap) break;
        ht_cap = (attempt == 1) ? max_ht_cap : std::min<uint64_t>(max_ht_cap, ht_cap * 4ULL);
    }

    if (!built) return TENZZA_WIN_OK; // fall back to multi-pass LSD radix sort

    const uint64_t total_slots = ht_cap + 2ULL;
    const uint32_t cgrid = std::min<uint32_t>(kWinHashMaxBlocks, GridBlocksFor(total_slots));
    if (packed32_ord) {
        CompactQualifyWinnersKernel<true><<<cgrid, kBlockThreads, 0, stream>>>(
            d_win_ptr, total_slots, d_out_row_ids, d_out_cnt);
    } else {
        CompactQualifyWinnersKernel<false><<<cgrid, kBlockThreads, 0, stream>>>(
            d_win_ptr, total_slots, d_out_row_ids, d_out_cnt);
    }
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    uint64_t surviving = 0ULL;
    const int32_t crc = CopyScalarToHostSync(stream, d_out_cnt, sc.h_meta(), surviving);
    if (crc != TENZZA_WIN_OK) return crc;

    *h_out_count = surviving;
    if (out_rank_col_or_null != nullptr) {
        if (rank_cap != 0ULL && rank_cap < surviving) {
            used_fast = true;
            return TENZZA_WIN_ERR_BUFFER_TOO_SMALL;
        }
        if (surviving > 0ULL) {
            WinHashFillConstRankKernel<<<GridBlocksFor(surviving), kBlockThreads, 0, stream>>>(
                out_rank_col_or_null->d_data, out_rank_col_or_null->dtype, surviving, 1ULL);
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            if (out_rank_col_or_null->d_valid_bits != nullptr) {
                LaunchFillAllValidBitmask(stream, GridBlocksFor(NumBitmaskWords(surviving)),
                                          out_rank_col_or_null->d_valid_bits, surviving);
                if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
            if (HipFail(hipStreamSynchronize(stream))) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        out_rank_col_or_null->row_count = surviving;
        out_rank_col_or_null->has_nulls = 0u;
    }
    used_fast = true;
    return TENZZA_WIN_OK;
}


} // namespace tenzza::window::ext
