// SPDX-License-Identifier: Apache-2.0
// Device kernels and O(log N)/O(1) primitives for Tier-1 General Standard SQL Window Execution:
//   - Parallel O(log P) binary-search RANGE bounds (ASC/DESC, NULLS FIRST/LAST, I8..U64/I128/F32/F64)
//   - O(1) GROUPS peer-group bounds and O(1) ROWS bounds
//   - Universal EXCLUDE {NO_OTHERS, CURRENT_ROW, GROUP, TIES} -> 0..3 disjoint sorted FrameSpans
//   - Level-by-level 1D binary Segment Tree (<= 2N + 34 nodes, O(N) build, O(log N) query) for
//     MIN/MAX/MIN_ROW_ID/MAX_ROW_ID and cancellation-free floating-point SUM/AVG
//   - O(N) dense non-null compaction + O(1) rank lookup for IGNORE NULLS
//   - Per-row FILTER (WHERE ...) bitmask gating for all aggregates
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe). Zero direct CUB/rocPRIM includes.
#if !defined(__CUDACC__) && !defined(__HIPCC__)
#error "window_general_kernels.hpp is device-TU-only; never include from host .cpp!"
#endif

#pragma once

#include "ops/window/window_bounded_internal.hpp"
#include "ops/window/window_general_t1.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/temporal_average.hpp"

namespace tenzza::window::general {

using tenzza::window::ext::AddIntervalPrefix;
using tenzza::window::ext::CopyWinColFixedElem;
using tenzza::window::ext::DecodeOrderU64;
using tenzza::window::ext::DecodeWinMinMaxStateU64;
using tenzza::window::ext::Difference;
using tenzza::window::ext::EncodeWinColOrderU64;
using tenzza::window::ext::MakeWinMinMaxStateU64;
using tenzza::window::ext::FloatSumState;
using tenzza::window::ext::I128SumState;
using tenzza::window::ext::I128ToDouble;
using tenzza::window::ext::IntervalPrefix;
using tenzza::window::ext::IsFiniteF64;
using tenzza::window::ext::IsNegInfF64;
using tenzza::window::ext::IsPosInfF64;
using tenzza::window::ext::kBlockThreads;
using tenzza::window::ext::kI64Max;
using tenzza::window::ext::kI64Min;
using tenzza::window::ext::kNullRowSentinel;
using tenzza::window::ext::LoadWinColAsDouble;
using tenzza::window::ext::LoadWinColAsI128;
using tenzza::window::ext::MaxI128ValidOp;
using tenzza::window::ext::MaxU64ValidOp;
using tenzza::window::ext::MinI128ValidOp;
using tenzza::window::ext::MinU64ValidOp;
using tenzza::window::ext::NegInfF64;
using tenzza::window::ext::PlusI128SumOp;
using tenzza::window::ext::PlusU64Op;
using tenzza::window::ext::PosInfF64;
using tenzza::window::ext::QuietNaNF64;
using tenzza::window::ext::ReadVarcharWinRowDev;
using tenzza::window::ext::ReadWindowIndex;
using tenzza::window::ext::RowExtremumOp;
using tenzza::window::ext::SelectFrameExtremum;
using tenzza::window::ext::StoreDefaultFixed;
using tenzza::window::ext::SubI128Vals;
using tenzza::window::ext::ValidState;
using tenzza::window::ext::VarcharGatherMeta;
using tenzza::window::ext::WinColRowValid;
using tenzza::window::ext::WinDeviceCol;
using tenzza::window::ext::WordTailMask;
using tenzza::window::ext::WriteIntValue;
using tenzza::window::ext::WriteZeroFixed;

constexpr uint32_t kGenErrOverflow = 1u;
constexpr uint32_t kGenErrOffsetOverflow = 2u;
constexpr uint32_t kGenErrBucketCount = 4u;
constexpr uint32_t kSegTreeMaxLevels = 34u;

__host__ __device__ __forceinline__ int WinGenClz64(uint64_t x) {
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
    const int n_msb = (hi != 0ULL) ? (127 - WinGenClz64(hi)) : (63 - WinGenClz64(lo));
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

    const int m_msb = 63 - WinGenClz64(m64);
    const int d_msb = 63 - WinGenClz64(cnt);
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

// ---------------------------------------------------------------------------
// Core POD Descriptors & Segment-Tree Metadata
// ---------------------------------------------------------------------------

// Surviving frame sub-intervals [lo[k], hi[k]) in strictly ascending sorted-index order
// after applying EXCLUDE {NO_OTHERS, CURRENT_ROW, GROUP, TIES}.
struct FrameSpans {
    uint64_t part_lo;
    uint64_t lo[3];
    uint64_t hi[3];
    uint32_t count;
};

struct SegTreeMeta {
    uint64_t level_offs[kSegTreeMaxLevels];
    uint64_t level_lens[kSegTreeMaxLevels];
    uint64_t total_nodes;
    uint32_t num_levels;
    uint32_t _pad;
};

inline SegTreeMeta ComputeSegTreeMeta(uint64_t n) {
    SegTreeMeta meta{};
    if (n == 0ULL) return meta;
    uint64_t off = 0ULL;
    uint64_t len = n;
    uint32_t lvl = 0u;
    while (lvl < kSegTreeMaxLevels) {
        meta.level_offs[lvl] = off;
        meta.level_lens[lvl] = len;
        off += len;
        ++lvl;
        if (len <= 1ULL) break;
        len = (len + 1ULL) >> 1u;
    }
    meta.total_nodes = off;
    meta.num_levels = lvl;
    return meta;
}

// Overflow-safe compensated TwoSum functor for floating-point segment tree merges.
// Placed in named namespace for clean device template instantiation on CUDA & ROCm.
struct SafePlusFloatSumOp {
    __host__ __device__ __forceinline__ FloatSumState operator()(const FloatSumState &a,
                                                                 const FloatSumState &b) const {
        if (a.cnt_valid == 0u) return b;
        if (b.cnt_valid == 0u) return a;
        const double sum = a.finite_sum + b.finite_sum;
        double corr = 0.0;
        if (IsFiniteF64(sum)) {
            const double b_hi = sum - a.finite_sum;
            const double error = (a.finite_sum - (sum - b_hi)) + (b.finite_sum - b_hi);
            corr = (a.correction + b.correction) + error;
        }
        return FloatSumState{sum,
                             a.cnt_valid + b.cnt_valid,
                             a.cnt_nan + b.cnt_nan,
                             a.cnt_pinf + b.cnt_pinf,
                             a.cnt_ninf + b.cnt_ninf,
                             corr};
    }
};

// ---------------------------------------------------------------------------
// Device Helpers: Filter, Frame Spans (EXCLUDE), RANGE Binary Search & SegTree
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool FilterPasses(const uint64_t *d_filter_bits, uint64_t orig_row) {
    return (d_filter_bits == nullptr) ||
           tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, orig_row);
}

__device__ __forceinline__ bool ShouldAbort(uint32_t iter, const volatile uint32_t *d_abort) {
    return (iter > 0u) && ((iter & 255u) == 0u) &&
           tenzza::runtime::DeviceCancelFlagTripped(d_abort);
}

__device__ __forceinline__ FrameSpans BuildFrameSpans(
    uint64_t part_lo, uint64_t win_lo, uint64_t win_hi, uint64_t s,
    uint64_t peer_lo, uint64_t peer_hi, int32_t exclude_kind) {
    FrameSpans out{};
    out.part_lo = part_lo;
    out.count = 0u;
    if (win_lo >= win_hi) {
        return out;
    }
    if (exclude_kind == TENZZA_WIN_EXCLUDE_NO_OTHERS) {
        out.lo[0] = win_lo;
        out.hi[0] = win_hi;
        out.count = 1u;
        return out;
    }
    if (exclude_kind == TENZZA_WIN_EXCLUDE_CURRENT_ROW) {
        const uint64_t left_hi = (win_hi < s) ? win_hi : s;
        if (win_lo < left_hi) {
            out.lo[out.count] = win_lo;
            out.hi[out.count] = left_hi;
            ++out.count;
        }
        const uint64_t right_lo = (win_lo > s + 1ULL) ? win_lo : (s + 1ULL);
        if (right_lo < win_hi) {
            out.lo[out.count] = right_lo;
            out.hi[out.count] = win_hi;
            ++out.count;
        }
        return out;
    }
    if (exclude_kind == TENZZA_WIN_EXCLUDE_GROUP) {
        const uint64_t left_hi = (win_hi < peer_lo) ? win_hi : peer_lo;
        if (win_lo < left_hi) {
            out.lo[out.count] = win_lo;
            out.hi[out.count] = left_hi;
            ++out.count;
        }
        const uint64_t right_lo = (win_lo > peer_hi) ? win_lo : peer_hi;
        if (right_lo < win_hi) {
            out.lo[out.count] = right_lo;
            out.hi[out.count] = win_hi;
            ++out.count;
        }
        return out;
    }
    // TENZZA_WIN_EXCLUDE_TIES: exclude [peer_lo, s) and [s + 1, peer_hi); keep {s} iff in frame.
    const uint64_t left_hi = (win_hi < peer_lo) ? win_hi : peer_lo;
    if (win_lo < left_hi) {
        out.lo[out.count] = win_lo;
        out.hi[out.count] = left_hi;
        ++out.count;
    }
    if (win_lo <= s && s < win_hi) {
        out.lo[out.count] = s;
        out.hi[out.count] = s + 1ULL;
        ++out.count;
    }
    const uint64_t right_lo = (win_lo > peer_hi) ? win_lo : peer_hi;
    if (right_lo < win_hi) {
        out.lo[out.count] = right_lo;
        out.hi[out.count] = win_hi;
        ++out.count;
    }
    return out;
}

__device__ __forceinline__ FrameSpans LoadFrameSpans(
    uint64_t s, const uint32_t *parts, const uint32_t *part_starts,
    const uint32_t *peers, const uint32_t *peer_starts,
    const uint32_t *win_lo_arr, const uint32_t *win_hi_arr,
    int32_t exclude_kind) {
    const uint64_t part_lo = static_cast<uint64_t>(part_starts[parts[s]]);
    const uint64_t w_lo = static_cast<uint64_t>(win_lo_arr[s]);
    const uint64_t w_hi = static_cast<uint64_t>(win_hi_arr[s]);
    uint64_t peer_lo = s;
    uint64_t peer_hi = s + 1ULL;
    if (exclude_kind == TENZZA_WIN_EXCLUDE_GROUP || exclude_kind == TENZZA_WIN_EXCLUDE_TIES) {
        const uint32_t g = peers[s];
        peer_lo = static_cast<uint64_t>(peer_starts[g]);
        peer_hi = static_cast<uint64_t>(peer_starts[g + 1u]);
    }
    return BuildFrameSpans(part_lo, w_lo, w_hi, s, peer_lo, peer_hi, exclude_kind);
}

__device__ __forceinline__ int64_t EvalOrdinalBoundI64(int32_t kind, int64_t offset, int64_t pos,
                                                       int64_t min_incl, int64_t max_incl) {
    switch (kind) {
    case TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING:
        return min_incl;
    case TENZZA_WIN_BOUND_PRECEDING:
        return pos - offset;
    case TENZZA_WIN_BOUND_CURRENT_ROW:
        return pos;
    case TENZZA_WIN_BOUND_FOLLOWING: {
        const int64_t max_add = kI64Max - pos;
        return (offset > max_add) ? kI64Max : (pos + offset);
    }
    case TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING:
        return max_incl;
    default:
        return max_incl + 1LL;
    }
}

// Branch-free O(log P) binary search inside non-null partition range [nn_lo, nn_hi) for bounded
// RANGE PRECEDING/FOLLOWING. Supports I8..U64, I128 (exact SignedI128 arithmetic with overflow
// clamping) and F32/F64 (DuckDB 1.3.0 canonical total order: -Inf < finite < +Inf < NaN, -0==+0).
__device__ __forceinline__ uint64_t RangeSearchBound(
    const WinDeviceCol &ord_col, const uint32_t *rows, uint64_t nn_lo, uint64_t nn_hi,
    uint32_t cur_row, bool is_following, bool is_end, bool desc, bool offset_is_float,
    int64_t off_i64, double off_f64) {
    const bool is_add = (is_following != desc);
    const bool use_float = (ord_col.dtype == TENZZA_DTYPE_F32) ||
                           (ord_col.dtype == TENZZA_DTYPE_F64) || offset_is_float;
    if (use_float) {
        const double x = LoadWinColAsDouble(ord_col, cur_row);
        const double off = offset_is_float ? off_f64 : static_cast<double>(off_i64);
        uint64_t target_key = 0ULL;
        if (!IsFiniteF64(x)) {
            target_key = tenzza::runtime::semantics::DoubleToCanonicalOrderKey(x);
        } else {
            const double tgt = is_add ? (x + off) : (x - off);
            target_key = tenzza::runtime::semantics::DoubleToCanonicalOrderKey(tgt);
        }
        uint64_t l = nn_lo;
        uint64_t r = nn_hi;
        while (l < r) {
            const uint64_t mid = l + ((r - l) >> 1u);
            const double y = LoadWinColAsDouble(ord_col, rows[mid]);
            const uint64_t yk = tenzza::runtime::semantics::DoubleToCanonicalOrderKey(y);
            const int cmp = (yk < target_key) ? -1 : ((yk > target_key) ? 1 : 0);
            const int dir_cmp = desc ? -cmp : cmp;
            const bool go_right = is_end ? (dir_cmp <= 0) : (dir_cmp < 0);
            l = go_right ? (mid + 1ULL) : l;
            r = go_right ? r : mid;
        }
        return l;
    }

    const TenzzaI128 xv = LoadWinColAsI128(ord_col, cur_row);
    const tenzza::runtime::semantics::SignedI128 sx{xv.lo, xv.hi};
    const tenzza::runtime::semantics::SignedI128 soff{static_cast<uint64_t>(off_i64), 0LL};
    tenzza::runtime::semantics::SignedI128 target{0ULL, 0LL};
    if (is_add) {
        if (!tenzza::runtime::semantics::CheckedAddI128(sx, soff, target)) {
            return desc ? nn_lo : nn_hi;
        }
    } else {
        if (!tenzza::runtime::semantics::CheckedSubI128(sx, soff, target)) {
            return desc ? nn_hi : nn_lo;
        }
    }

    uint64_t l = nn_lo;
    uint64_t r = nn_hi;
    while (l < r) {
        const uint64_t mid = l + ((r - l) >> 1u);
        const TenzzaI128 yv = LoadWinColAsI128(ord_col, rows[mid]);
        const int cmp = tenzza::runtime::semantics::CmpI128(
            tenzza::runtime::semantics::SignedI128{yv.lo, yv.hi}, target);
        const int dir_cmp = desc ? -cmp : cmp;
        const bool go_right = is_end ? (dir_cmp <= 0) : (dir_cmp < 0);
        l = go_right ? (mid + 1ULL) : l;
        r = go_right ? r : mid;
    }
    return l;
}

template <typename StateT, typename CombineOp>
__device__ __forceinline__ StateT QuerySegTreeRange(
    uint64_t l, uint64_t r, const StateT *nodes, const SegTreeMeta &meta,
    StateT identity, CombineOp combine) {
    StateT left_acc = identity;
    StateT right_acc = identity;
    uint32_t lvl = 0u;
    while (l < r && lvl < meta.num_levels) {
        const StateT *lvl_ptr = nodes + meta.level_offs[lvl];
        if ((l & 1ULL) != 0ULL) {
            left_acc = combine(left_acc, lvl_ptr[l]);
            ++l;
        }
        if ((r & 1ULL) != 0ULL) {
            --r;
            right_acc = combine(lvl_ptr[r], right_acc);
        }
        l >>= 1u;
        r >>= 1u;
        ++lvl;
    }
    return combine(left_acc, right_acc);
}

template <typename StateT, typename CombineOp>
__device__ __forceinline__ StateT QuerySegTreeSpans(
    const FrameSpans &spans, const StateT *nodes, const SegTreeMeta &meta,
    StateT identity, CombineOp combine) {
    StateT acc = identity;
    for (uint32_t k = 0u; k < spans.count; ++k) {
        const StateT seg = QuerySegTreeRange(spans.lo[k], spans.hi[k], nodes, meta,
                                             identity, combine);
        acc = combine(acc, seg);
    }
    return acc;
}

__device__ __forceinline__ I128SumState QueryI128PrefixSpans(
    const FrameSpans &spans, const I128SumState *inc) {
    I128SumState acc{};
    const PlusI128SumOp add{};
    for (uint32_t k = 0u; k < spans.count; ++k) {
        const uint64_t a = spans.lo[k];
        const uint64_t b = spans.hi[k];
        const I128SumState seg =
            (a == spans.part_lo) ? inc[b - 1ULL] : Difference(inc[b - 1ULL], inc[a - 1ULL]);
        acc = add(acc, seg);
    }
    return acc;
}

__device__ __forceinline__ IntervalPrefix QueryIntervalPrefixSpans(
    const FrameSpans &spans, const IntervalPrefix *inc) {
    IntervalPrefix acc{};
    const AddIntervalPrefix add{};
    for (uint32_t k = 0u; k < spans.count; ++k) {
        const uint64_t a = spans.lo[k];
        const uint64_t b = spans.hi[k];
        IntervalPrefix seg = inc[b - 1ULL];
        if (a > spans.part_lo) {
            const IntervalPrefix left = inc[a - 1ULL];
            seg.months -= left.months;
            seg.days -= left.days;
            seg.ticks = SubI128Vals(seg.ticks, left.ticks);
            seg.count -= left.count;
            seg.large -= left.large;
        }
        acc = add(acc, seg);
    }
    return acc;
}

__device__ __forceinline__ bool IntervalPrefixFits(const IntervalPrefix &v) {
    return v.months >= INT32_MIN && v.months <= INT32_MAX &&
           v.days >= INT32_MIN && v.days <= INT32_MAX &&
           v.ticks.hi == (static_cast<int64_t>(v.ticks.lo) < 0 ? -1LL : 0LL);
}

// ---------------------------------------------------------------------------
// Kernel 1: Unified Frame Bounds Computation (ROWS / RANGE / GROUPS)
// ---------------------------------------------------------------------------

__global__ void ComputeGeneralFrameBoundsKernel(
    GeneralFrameConfig cfg, WinDeviceCol ord_col, uint8_t ord_desc, uint8_t ord_nulls_last,
    const uint32_t *rows, const uint32_t *parts, const uint32_t *part_starts,
    const uint32_t *peers, const uint32_t *peer_starts, uint64_t n,
    uint32_t *win_lo_out, uint32_t *win_hi_out, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t p = parts[s];
        const uint64_t part_lo = static_cast<uint64_t>(part_starts[p]);
        const uint64_t part_hi = static_cast<uint64_t>(part_starts[p + 1u]);
        uint64_t w_lo = part_lo;
        uint64_t w_hi = part_lo;

        if (cfg.frame_kind == TENZZA_WIN_FRAME_FULL_PARTITION) {
            w_lo = part_lo;
            w_hi = part_hi;
        } else if (cfg.frame_kind == TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT) {
            w_lo = part_lo;
            w_hi = s + 1ULL;
        } else if (cfg.frame_kind == TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT) {
            const uint32_t g = peers[s];
            w_lo = part_lo;
            w_hi = static_cast<uint64_t>(peer_starts[g + 1u]);
        } else if (cfg.frame_kind == TENZZA_WIN_FRAME_ROWS_BOUNDED) {
            const int64_t s_i64 = static_cast<int64_t>(s);
            const int64_t p_lo = static_cast<int64_t>(part_lo);
            const int64_t p_hi_incl = static_cast<int64_t>(part_hi) - 1LL;
            const int64_t raw_lo =
                EvalOrdinalBoundI64(cfg.start_kind, cfg.start_offset_i64, s_i64, p_lo, p_hi_incl);
            const int64_t raw_hi =
                EvalOrdinalBoundI64(cfg.end_kind, cfg.end_offset_i64, s_i64, p_lo, p_hi_incl);
            const int64_t lo = (raw_lo > p_lo) ? raw_lo : p_lo;
            const int64_t hi = (raw_hi < p_hi_incl) ? raw_hi : p_hi_incl;
            if (lo <= hi) {
                w_lo = static_cast<uint64_t>(lo);
                w_hi = static_cast<uint64_t>(hi) + 1ULL;
            }
        } else if (cfg.frame_kind == TENZZA_WIN_FRAME_GROUPS_BOUNDED ||
                   (cfg.frame_kind == TENZZA_WIN_FRAME_RANGE_BOUNDED &&
                    cfg.has_numeric_range_offset == 0u)) {
            const int64_t g = static_cast<int64_t>(peers[s]);
            const int64_t gp_lo = static_cast<int64_t>(peers[part_lo]);
            const int64_t gp_hi = static_cast<int64_t>(peers[part_hi - 1ULL]);
            const int64_t raw_g_lo =
                EvalOrdinalBoundI64(cfg.start_kind, cfg.start_offset_i64, g, gp_lo, gp_hi);
            const int64_t raw_g_hi =
                EvalOrdinalBoundI64(cfg.end_kind, cfg.end_offset_i64, g, gp_lo, gp_hi);
            const int64_t g_lo = (raw_g_lo > gp_lo) ? raw_g_lo : gp_lo;
            const int64_t g_hi = (raw_g_hi < gp_hi) ? raw_g_hi : gp_hi;
            if (g_lo <= g_hi) {
                w_lo = static_cast<uint64_t>(peer_starts[static_cast<uint32_t>(g_lo)]);
                w_hi = static_cast<uint64_t>(peer_starts[static_cast<uint32_t>(g_hi) + 1u]);
            }
        } else if (cfg.frame_kind == TENZZA_WIN_FRAME_RANGE_BOUNDED) {
            const uint32_t g = peers[s];
            const uint64_t peer_lo = static_cast<uint64_t>(peer_starts[g]);
            const uint64_t peer_hi = static_cast<uint64_t>(peer_starts[g + 1u]);
            const uint32_t cur_row = rows[s];
            if (!WinColRowValid(ord_col, cur_row)) {
                // NULL order key: bounded offsets match only NULL peers [peer_lo, peer_hi).
                w_lo = (cfg.start_kind == TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING)
                           ? part_lo
                           : ((cfg.start_kind == TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING) ? part_hi
                                                                                       : peer_lo);
                w_hi = (cfg.end_kind == TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING)
                           ? part_hi
                           : ((cfg.end_kind == TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING) ? part_lo
                                                                                     : peer_hi);
            } else {
                uint64_t nn_lo = part_lo;
                uint64_t nn_hi = part_hi;
                if (ord_nulls_last == 0u) {
                    if (!WinColRowValid(ord_col, rows[part_lo])) {
                        nn_lo = static_cast<uint64_t>(peer_starts[peers[part_lo] + 1u]);
                    }
                } else {
                    if (!WinColRowValid(ord_col, rows[part_hi - 1ULL])) {
                        nn_hi = static_cast<uint64_t>(peer_starts[peers[part_hi - 1ULL]]);
                    }
                }
                const bool desc = (ord_desc != 0u);
                const bool is_flt = (cfg.offset_is_float != 0u);

                switch (cfg.start_kind) {
                case TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING:
                    w_lo = part_lo;
                    break;
                case TENZZA_WIN_BOUND_CURRENT_ROW:
                    w_lo = peer_lo;
                    break;
                case TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING:
                    w_lo = part_hi;
                    break;
                case TENZZA_WIN_BOUND_PRECEDING:
                case TENZZA_WIN_BOUND_FOLLOWING:
                    w_lo = RangeSearchBound(ord_col, rows, nn_lo, nn_hi, cur_row,
                                            cfg.start_kind == TENZZA_WIN_BOUND_FOLLOWING, false,
                                            desc, is_flt, cfg.start_offset_i64,
                                            cfg.start_offset_f64);
                    break;
                default:
                    w_lo = part_hi;
                    break;
                }

                switch (cfg.end_kind) {
                case TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING:
                    w_hi = part_lo;
                    break;
                case TENZZA_WIN_BOUND_CURRENT_ROW:
                    w_hi = peer_hi;
                    break;
                case TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING:
                    w_hi = part_hi;
                    break;
                case TENZZA_WIN_BOUND_PRECEDING:
                case TENZZA_WIN_BOUND_FOLLOWING:
                    w_hi = RangeSearchBound(ord_col, rows, nn_lo, nn_hi, cur_row,
                                            cfg.end_kind == TENZZA_WIN_BOUND_FOLLOWING, true,
                                            desc, is_flt, cfg.end_offset_i64, cfg.end_offset_f64);
                    break;
                default:
                    w_hi = part_lo;
                    break;
                }
            }
            if (w_lo >= w_hi) {
                w_lo = part_lo;
                w_hi = part_lo;
            }
        }

        win_lo_out[s] = static_cast<uint32_t>(w_lo);
        win_hi_out[s] = static_cast<uint32_t>(w_hi);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Level-by-Level 1D Binary Segment Tree Builder
// ---------------------------------------------------------------------------

template <typename StateT, typename CombineOp>
__global__ void BuildSegTreeLevelKernel(const StateT *prev_lvl, uint64_t prev_len,
                                        StateT *curr_lvl, uint64_t curr_len,
                                        CombineOp combine, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(i, curr_len) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint64_t left = i << 1u;
        const uint64_t right = left + 1ULL;
        curr_lvl[i] = (right < prev_len) ? combine(prev_lvl[left], prev_lvl[right]) : prev_lvl[left];
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Dense Non-Null Compaction for O(1) IGNORE NULLS
// ---------------------------------------------------------------------------

__global__ void PrepNonNullMaskKernel(const uint32_t *rows, WinDeviceCol val_col,
                                      const uint64_t *payload_valid_bits, uint8_t use_payload_mask,
                                      uint64_t n, uint32_t *nn_flags,
                                      const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t r = rows[s];
        const bool ok = (use_payload_mask != 0u) ? FilterPasses(payload_valid_bits, r)
                                                 : WinColRowValid(val_col, r);
        nn_flags[s] = ok ? 1u : 0u;
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        nn_flags[n] = 0u;
    }
}

__global__ void ScatterNonNullPosKernel(const uint32_t *nn_flags, const uint32_t *nn_excl,
                                        uint64_t n, uint32_t *nn_pos,
                                        const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        if (nn_flags[s] != 0u) {
            nn_pos[nn_excl[s]] = static_cast<uint32_t>(s);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Ranking & Distribution Functions
// ---------------------------------------------------------------------------

__global__ void EvalRankGeneralKernel(int32_t func_kind, const uint32_t *rows,
                                      const uint32_t *parts, const uint32_t *peers,
                                      const uint32_t *part_starts, const uint32_t *peer_starts,
                                      uint64_t n, int32_t out_dtype, void *dst_data,
                                      const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t p_start = part_starts[parts[s]];
        uint64_t val = 0ULL;
        if (func_kind == TENZZA_WIN_ROW_NUMBER) {
            val = (s - static_cast<uint64_t>(p_start)) + 1ULL;
        } else if (func_kind == TENZZA_WIN_RANK) {
            val = static_cast<uint64_t>(peer_starts[peers[s]] - p_start) + 1ULL;
        } else {
            val = static_cast<uint64_t>(peers[s] - peers[p_start]) + 1ULL;
        }
        WriteIntValue(dst_data, out_dtype, rows[s], val);
    }
}

__global__ void EvalRelativeRankGeneralKernel(bool cumulative, uint64_t n, const uint32_t *rows,
                                              const uint32_t *parts, const uint32_t *part_starts,
                                              const uint32_t *peers, const uint32_t *peer_starts,
                                              double *out, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t part = parts[s];
        const uint32_t first = part_starts[part];
        const uint32_t count = part_starts[part + 1u] - first;
        const uint32_t num =
            peer_starts[peers[s] + static_cast<uint32_t>(cumulative)] - first;
        const uint32_t den = count - static_cast<uint32_t>(!cumulative);
        out[rows[s]] = (den != 0u) ? (static_cast<double>(num) / static_cast<double>(den)) : 0.0;
    }
}

__global__ void EvalNtileGeneralKernel(WinDeviceCol buckets, uint64_t n, const uint32_t *rows,
                                       const uint32_t *parts, const uint32_t *part_starts,
                                       int64_t *out, uint8_t *valid, uint32_t *err_status,
                                       const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t row = rows[s];
        const bool present = WinColRowValid(buckets, row);
        const int64_t requested = present ? ReadWindowIndex(buckets, row) : 0LL;
        if (requested <= 0LL) {
            if (present) atomicOr(err_status, kGenErrBucketCount);
            out[row] = 0LL;
            valid[row] = 0u;
            continue;
        }
        const uint32_t part = parts[s];
        const uint32_t count = part_starts[part + 1u] - part_starts[part];
        const uint32_t pos = static_cast<uint32_t>(s - static_cast<uint64_t>(part_starts[part]));
        const uint32_t groups = (requested >= static_cast<int64_t>(count))
                                    ? count
                                    : static_cast<uint32_t>(requested);
        const uint32_t small = count / groups;
        const uint32_t extra = count % groups;
        const uint64_t cutoff = static_cast<uint64_t>(extra) * (static_cast<uint64_t>(small) + 1ULL);
        out[row] = (static_cast<uint64_t>(pos) < cutoff)
                       ? (1LL + static_cast<int64_t>(static_cast<uint64_t>(pos) /
                                                     (static_cast<uint64_t>(small) + 1ULL)))
                       : (1LL + static_cast<int64_t>(extra) +
                          static_cast<int64_t>((static_cast<uint64_t>(pos) - cutoff) /
                                               static_cast<uint64_t>(small)));
        valid[row] = 1u;
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: LAG / LEAD / LAG_ROW_ID / LEAD_ROW_ID (RESPECT & IGNORE NULLS)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool ResolveLagLeadTarget(
    bool is_lead, int64_t offset, bool ignore_nulls, uint64_t s, uint64_t part_lo, uint64_t part_hi,
    const uint32_t *nn_excl, const uint32_t *nn_pos, uint64_t &target_s_out) {
    if (offset == 0LL) {
        target_s_out = s;
        return true;
    }
    const bool forward = (offset > 0LL) ? is_lead : !is_lead;
    const uint64_t mag = (offset > 0LL)
                             ? static_cast<uint64_t>(offset)
                             : ((offset == kI64Min)
                                    ? (static_cast<uint64_t>(kI64Max) + 1ULL)
                                    : static_cast<uint64_t>(-offset));
    if (!ignore_nulls) {
        if (forward) {
            if (mag >= part_hi - s) return false;
            target_s_out = s + mag;
            return true;
        }
        if (mag > s - part_lo) return false;
        target_s_out = s - mag;
        return true;
    }
    if (forward) {
        const uint64_t after_start = static_cast<uint64_t>(nn_excl[s + 1ULL]);
        const uint64_t part_nn_hi = static_cast<uint64_t>(nn_excl[part_hi]);
        if (mag > part_nn_hi - after_start) return false;
        target_s_out = static_cast<uint64_t>(nn_pos[after_start + (mag - 1ULL)]);
        return true;
    }
    const uint64_t before_end = static_cast<uint64_t>(nn_excl[s]);
    const uint64_t part_nn_lo = static_cast<uint64_t>(nn_excl[part_lo]);
    if (mag > before_end - part_nn_lo) return false;
    target_s_out = static_cast<uint64_t>(nn_pos[before_end - mag]);
    return true;
}

__global__ void EvalLagLeadFixedGeneralKernel(
    bool is_lead, int64_t offset, uint8_t has_default, int64_t def_bits, bool ignore_nulls,
    const uint32_t *rows, const uint32_t *parts, const uint32_t *part_starts,
    const uint32_t *nn_excl, const uint32_t *nn_pos, WinDeviceCol val_col, uint64_t n,
    void *dst_data, uint8_t *out_valid, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t orig_row = rows[s];
        const uint32_t p = parts[s];
        const uint64_t part_lo = static_cast<uint64_t>(part_starts[p]);
        const uint64_t part_hi = static_cast<uint64_t>(part_starts[p + 1u]);
        uint64_t target_s = 0ULL;
        const bool in_bounds = ResolveLagLeadTarget(is_lead, offset, ignore_nulls, s, part_lo,
                                                    part_hi, nn_excl, nn_pos, target_s);
        if (in_bounds) {
            const uint32_t src_row = rows[target_s];
            if (WinColRowValid(val_col, src_row)) {
                CopyWinColFixedElem(val_col, dst_data, src_row, orig_row);
                out_valid[orig_row] = 1u;
            } else {
                WriteZeroFixed(dst_data, val_col.dtype, orig_row);
                out_valid[orig_row] = 0u;
            }
        } else if (has_default != 0u) {
            StoreDefaultFixed(dst_data, val_col.dtype, orig_row, def_bits);
            out_valid[orig_row] = 1u;
        } else {
            WriteZeroFixed(dst_data, val_col.dtype, orig_row);
            out_valid[orig_row] = 0u;
        }
    }
}

__global__ void EvalLagLeadVarcharIdsGeneralKernel(
    bool is_lead, int64_t offset, bool ignore_nulls, const uint32_t *rows, const uint32_t *parts,
    const uint32_t *part_starts, const uint32_t *nn_excl, const uint32_t *nn_pos, uint64_t n,
    uint32_t *out_src_row_ids, uint8_t *out_valid, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t orig_row = rows[s];
        const uint32_t p = parts[s];
        const uint64_t part_lo = static_cast<uint64_t>(part_starts[p]);
        const uint64_t part_hi = static_cast<uint64_t>(part_starts[p + 1u]);
        uint64_t target_s = 0ULL;
        const bool in_bounds = ResolveLagLeadTarget(is_lead, offset, ignore_nulls, s, part_lo,
                                                    part_hi, nn_excl, nn_pos, target_s);
        if (in_bounds) {
            out_src_row_ids[orig_row] = rows[target_s];
            out_valid[orig_row] = 1u;
        } else {
            out_src_row_ids[orig_row] = 0u;
            out_valid[orig_row] = 0u;
        }
    }
}

__global__ void EvalOffsetRowsGeneralKernel(
    bool is_lead, bool ignore_nulls, const uint32_t *rows, const uint32_t *parts,
    const uint32_t *part_starts, const uint32_t *nn_excl, const uint32_t *nn_pos,
    WinDeviceCol offsets, uint64_t n, int32_t *out, uint32_t *err_status,
    const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t row = rows[s];
        if (!WinColRowValid(offsets, row)) {
            out[row] = -2;
            continue;
        }
        const int64_t offset = ReadWindowIndex(offsets, row);
        const uint32_t p = parts[s];
        const uint64_t part_lo = static_cast<uint64_t>(part_starts[p]);
        const uint64_t part_hi = static_cast<uint64_t>(part_starts[p + 1u]);
        const int64_t pos = static_cast<int64_t>(s - part_lo);
        int64_t checked_dst = 0LL;
        const bool ok = is_lead
                            ? tenzza::runtime::semantics::CheckedAddI64(pos, offset, checked_dst)
                            : tenzza::runtime::semantics::CheckedSubI64(pos, offset, checked_dst);
        if (!ok) {
            atomicOr(err_status, kGenErrOffsetOverflow);
            out[row] = -1;
            continue;
        }
        (void)checked_dst;
        uint64_t target_s = 0ULL;
        const bool in_bounds = ResolveLagLeadTarget(is_lead, offset, ignore_nulls, s, part_lo,
                                                    part_hi, nn_excl, nn_pos, target_s);
        out[row] = in_bounds ? static_cast<int32_t>(rows[target_s]) : -1;
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: FIRST_VALUE / LAST_VALUE / NTH_ROW_ID (EXCLUDE + IGNORE NULLS)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool SelectFirstLastTarget(
    bool is_last, bool ignore_nulls, const FrameSpans &spans,
    const uint32_t *nn_excl, const uint32_t *nn_pos, uint64_t &target_s_out) {
    if (spans.count == 0u) return false;
    if (!ignore_nulls) {
        target_s_out = is_last ? (spans.hi[spans.count - 1u] - 1ULL) : spans.lo[0];
        return true;
    }
    if (!is_last) {
        for (uint32_t k = 0u; k < spans.count; ++k) {
            const uint32_t r0 = nn_excl[spans.lo[k]];
            const uint32_t r1 = nn_excl[spans.hi[k]];
            if (r0 < r1) {
                target_s_out = static_cast<uint64_t>(nn_pos[r0]);
                return true;
            }
        }
        return false;
    }
    for (uint32_t k = spans.count; k > 0u; --k) {
        const uint32_t idx = k - 1u;
        const uint32_t r0 = nn_excl[spans.lo[idx]];
        const uint32_t r1 = nn_excl[spans.hi[idx]];
        if (r0 < r1) {
            target_s_out = static_cast<uint64_t>(nn_pos[r1 - 1u]);
            return true;
        }
    }
    return false;
}

__global__ void EvalFirstLastFixedGeneralKernel(
    bool is_last, bool ignore_nulls, int32_t exclude_kind, const uint32_t *rows,
    const uint32_t *parts, const uint32_t *part_starts, const uint32_t *peers,
    const uint32_t *peer_starts, const uint32_t *win_lo_arr, const uint32_t *win_hi_arr,
    const uint32_t *nn_excl, const uint32_t *nn_pos, WinDeviceCol val_col, uint64_t n,
    void *dst_data, uint8_t *out_valid, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t orig_row = rows[s];
        const FrameSpans spans = LoadFrameSpans(s, parts, part_starts, peers, peer_starts,
                                                win_lo_arr, win_hi_arr, exclude_kind);
        uint64_t target_s = 0ULL;
        if (!SelectFirstLastTarget(is_last, ignore_nulls, spans, nn_excl, nn_pos, target_s)) {
            WriteZeroFixed(dst_data, val_col.dtype, orig_row);
            out_valid[orig_row] = 0u;
            continue;
        }
        const uint32_t src_row = rows[target_s];
        if (WinColRowValid(val_col, src_row)) {
            CopyWinColFixedElem(val_col, dst_data, src_row, orig_row);
            out_valid[orig_row] = 1u;
        } else {
            WriteZeroFixed(dst_data, val_col.dtype, orig_row);
            out_valid[orig_row] = 0u;
        }
    }
}

__global__ void EvalFirstLastVarcharIdsGeneralKernel(
    bool is_last, bool ignore_nulls, int32_t exclude_kind, const uint32_t *rows,
    const uint32_t *parts, const uint32_t *part_starts, const uint32_t *peers,
    const uint32_t *peer_starts, const uint32_t *win_lo_arr, const uint32_t *win_hi_arr,
    const uint32_t *nn_excl, const uint32_t *nn_pos, uint64_t n,
    uint32_t *out_src_row_ids, uint8_t *out_valid, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t orig_row = rows[s];
        const FrameSpans spans = LoadFrameSpans(s, parts, part_starts, peers, peer_starts,
                                                win_lo_arr, win_hi_arr, exclude_kind);
        uint64_t target_s = 0ULL;
        if (!SelectFirstLastTarget(is_last, ignore_nulls, spans, nn_excl, nn_pos, target_s)) {
            out_src_row_ids[orig_row] = 0u;
            out_valid[orig_row] = 0u;
        } else {
            out_src_row_ids[orig_row] = rows[target_s];
            out_valid[orig_row] = 1u;
        }
    }
}

__global__ void EvalNthRowGeneralKernel(
    bool ignore_nulls, int32_t exclude_kind, const uint32_t *rows, const uint32_t *parts,
    const uint32_t *part_starts, const uint32_t *peers, const uint32_t *peer_starts,
    const uint32_t *win_lo_arr, const uint32_t *win_hi_arr, const uint32_t *nn_excl,
    const uint32_t *nn_pos, WinDeviceCol positions, uint64_t n, int32_t *out,
    const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t orig_row = rows[s];
        const int64_t index =
            WinColRowValid(positions, orig_row) ? ReadWindowIndex(positions, orig_row) : 0LL;
        if (index <= 0LL) {
            out[orig_row] = -1;
            continue;
        }
        const FrameSpans spans = LoadFrameSpans(s, parts, part_starts, peers, peer_starts,
                                                win_lo_arr, win_hi_arr, exclude_kind);
        uint64_t rem = static_cast<uint64_t>(index - 1LL);
        int32_t selected = -1;
        if (!ignore_nulls) {
            for (uint32_t k = 0u; k < spans.count; ++k) {
                const uint64_t seg_len = spans.hi[k] - spans.lo[k];
                if (rem < seg_len) {
                    selected = static_cast<int32_t>(rows[spans.lo[k] + rem]);
                    break;
                }
                rem -= seg_len;
            }
        } else {
            for (uint32_t k = 0u; k < spans.count; ++k) {
                const uint64_t r0 = static_cast<uint64_t>(nn_excl[spans.lo[k]]);
                const uint64_t r1 = static_cast<uint64_t>(nn_excl[spans.hi[k]]);
                const uint64_t seg_nn = r1 - r0;
                if (rem < seg_nn) {
                    selected = static_cast<int32_t>(rows[nn_pos[r0 + rem]]);
                    break;
                }
                rem -= seg_nn;
            }
        }
        out[orig_row] = selected;
    }
}

// ---------------------------------------------------------------------------
// Kernel 7: COUNT(*) / COUNT(x) with FILTER & EXCLUDE (O(1) per row)
// ---------------------------------------------------------------------------

__global__ void EvalCountStarGeneralKernel(
    int32_t exclude_kind, const uint32_t *rows, const uint32_t *parts,
    const uint32_t *part_starts, const uint32_t *peers, const uint32_t *peer_starts,
    const uint32_t *win_lo_arr, const uint32_t *win_hi_arr, uint64_t n, int32_t out_dtype,
    void *dst_data, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const FrameSpans spans = LoadFrameSpans(s, parts, part_starts, peers, peer_starts,
                                                win_lo_arr, win_hi_arr, exclude_kind);
        uint64_t cnt = 0ULL;
        for (uint32_t k = 0u; k < spans.count; ++k) {
            cnt += (spans.hi[k] - spans.lo[k]);
        }
        WriteIntValue(dst_data, out_dtype, rows[s], cnt);
    }
}

__global__ void PrepCountGeneralKernel(const uint32_t *rows, WinDeviceCol val_col, bool check_val,
                                       const uint64_t *d_filter_bits, uint64_t n, uint64_t *out,
                                       const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t r = rows[s];
        const bool pass = FilterPasses(d_filter_bits, r) &&
                          (!check_val || WinColRowValid(val_col, r));
        out[s] = pass ? 1ULL : 0ULL;
    }
}

__global__ void EvalCountPrefixGeneralKernel(
    int32_t exclude_kind, const uint32_t *rows, const uint32_t *parts,
    const uint32_t *part_starts, const uint32_t *peers, const uint32_t *peer_starts,
    const uint32_t *win_lo_arr, const uint32_t *win_hi_arr, const uint64_t *cnt_inc,
    uint64_t n, int32_t out_dtype, void *dst_data, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const FrameSpans spans = LoadFrameSpans(s, parts, part_starts, peers, peer_starts,
                                                win_lo_arr, win_hi_arr, exclude_kind);
        uint64_t cnt = 0ULL;
        for (uint32_t k = 0u; k < spans.count; ++k) {
            const uint64_t a = spans.lo[k];
            const uint64_t b = spans.hi[k];
            uint64_t seg = cnt_inc[b - 1ULL];
            if (a > spans.part_lo) seg -= cnt_inc[a - 1ULL];
            cnt += seg;
        }
        WriteIntValue(dst_data, out_dtype, rows[s], cnt);
    }
}

// ---------------------------------------------------------------------------
// Kernel 8: Integral SUM_I128 / AVG / AVG_TIME_TZ & Interval AVG (O(1) per row)
// ---------------------------------------------------------------------------

__global__ void PrepI128GeneralKernel(const uint32_t *rows, WinDeviceCol val_col,
                                      const uint64_t *d_filter_bits, uint64_t n, uint64_t safe_high,
                                      bool time_tz, I128SumState *out,
                                      const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t r = rows[s];
        if (FilterPasses(d_filter_bits, r) && WinColRowValid(val_col, r)) {
            TenzzaI128 value = LoadWinColAsI128(val_col, r);
            if (time_tz) {
                value.lo = static_cast<uint64_t>(tenzza::runtime::temporal::NormalizeTimeTz(value.lo));
                value.hi = 0LL;
            }
            const uint64_t mag = static_cast<uint64_t>(value.hi < 0LL ? ~value.hi : value.hi);
            out[s] = I128SumState{value, 0LL, 1u, static_cast<uint32_t>(mag >= safe_high)};
        } else {
            out[s] = I128SumState{};
        }
    }
}

template <bool Wide>
__global__ void EvalI128GeneralKernel(
    int32_t fn, int32_t exclude_kind, const uint32_t *rows, const uint32_t *parts,
    const uint32_t *part_starts, const uint32_t *peers, const uint32_t *peer_starts,
    const uint32_t *win_lo_arr, const uint32_t *win_hi_arr, const I128SumState *inc, uint64_t n,
    int32_t out_dtype, void *dst_data, uint8_t *out_valid, uint32_t *err_status,
    const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t orig_row = rows[s];
        const FrameSpans spans = LoadFrameSpans(s, parts, part_starts, peers, peer_starts,
                                                win_lo_arr, win_hi_arr, exclude_kind);
        const I128SumState frame = QueryI128PrefixSpans(spans, inc);
        if (frame.count == 0u) {
            WriteZeroFixed(dst_data, out_dtype, orig_row);
            out_valid[orig_row] = 0u;
            continue;
        }
        if constexpr (Wide) {
            if (frame.wraps != 0LL) {
                atomicOr(err_status, kGenErrOverflow);
                WriteZeroFixed(dst_data, out_dtype, orig_row);
                out_valid[orig_row] = 0u;
                continue;
            }
        } else {
            (void)err_status;
        }
        if (fn == TENZZA_WIN_SUM_I128) {
            static_cast<TenzzaI128 *>(dst_data)[orig_row] = frame.sum;
        } else if (out_dtype == TENZZA_DTYPE_I64) {
            const int64_t ticks = tenzza::runtime::temporal::AverageTicks(
                frame.sum.lo, static_cast<uint64_t>(frame.sum.hi), frame.count);
            static_cast<int64_t *>(dst_data)[orig_row] =
                (fn == TENZZA_WIN_AVG_TIME_TZ)
                    ? static_cast<int64_t>(tenzza::runtime::temporal::EncodeTimeTzUtc(ticks))
                    : ticks;
        } else {
            const double v = (fn == TENZZA_WIN_AVG)
                                 ? WinDivI128ByU64ToDoubleExact(frame.sum, static_cast<uint64_t>(frame.count))
                                 : I128ToDouble(frame.sum);
            if (out_dtype == TENZZA_DTYPE_F32) {
                static_cast<float *>(dst_data)[orig_row] = static_cast<float>(v);
            } else {
                static_cast<double *>(dst_data)[orig_row] = v;
            }
        }
        out_valid[orig_row] = 1u;
    }
}

__global__ void PrepIntervalGeneralKernel(const uint32_t *rows, WinDeviceCol val_col,
                                          const uint64_t *d_filter_bits, uint64_t n,
                                          int64_t safe_date, int64_t safe_time,
                                          IntervalPrefix *prefix,
                                          const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t r = rows[s];
        IntervalPrefix v{};
        if (FilterPasses(d_filter_bits, r) && WinColRowValid(val_col, r)) {
            const TenzzaI128 packed = static_cast<const TenzzaI128 *>(val_col.data)[r];
            int64_t micros = 0LL;
            tenzza::expr::cast::UnpackIntervalFields(
                tenzza::runtime::semantics::SignedI128{packed.lo, packed.hi},
                v.months, v.days, micros);
            v.ticks = TenzzaI128{static_cast<uint64_t>(micros), micros < 0LL ? -1LL : 0LL};
            v.count = 1u;
            v.large = static_cast<uint32_t>(
                v.months < -safe_date || v.months > safe_date ||
                v.days < -safe_date || v.days > safe_date ||
                micros < -safe_time || micros > safe_time);
        }
        prefix[s] = v;
    }
}

__global__ void EvalIntervalGeneralKernel(
    int32_t exclude_kind, const uint32_t *rows, const uint32_t *parts,
    const uint32_t *part_starts, const uint32_t *peers, const uint32_t *peer_starts,
    const uint32_t *win_lo_arr, const uint32_t *win_hi_arr, const IntervalPrefix *prefix,
    uint64_t n, TenzzaI128 *dst, uint8_t *valid, uint32_t *err_status,
    const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t orig_row = rows[s];
        dst[orig_row] = TenzzaI128{0ULL, 0LL};
        valid[orig_row] = 0u;
        const FrameSpans spans = LoadFrameSpans(s, parts, part_starts, peers, peer_starts,
                                                win_lo_arr, win_hi_arr, exclude_kind);
        const IntervalPrefix frame = QueryIntervalPrefixSpans(spans, prefix);
        if (frame.count == 0u) continue;
        if (!IntervalPrefixFits(frame)) {
            atomicOr(err_status, kGenErrOverflow);
            continue;
        }
        const tenzza::runtime::temporal::IntervalSum sum{
            static_cast<int32_t>(frame.months),
            static_cast<int32_t>(frame.days),
            static_cast<int64_t>(frame.ticks.lo)};
        tenzza::runtime::semantics::SignedI128 result{0ULL, 0LL};
        if (!tenzza::runtime::temporal::AverageInterval(sum, frame.count, result)) {
            atomicOr(err_status, kGenErrOverflow);
            continue;
        }
        dst[orig_row] = TenzzaI128{result.lo, result.hi};
        valid[orig_row] = 1u;
    }
}

// ---------------------------------------------------------------------------
// Kernel 9: Floating-Point SUM_F64 / AVG via Segment Tree (O(log N), zero cancellation)
// ---------------------------------------------------------------------------

__global__ void PrepFloatSegTreeKernel(const uint32_t *rows, WinDeviceCol val_col,
                                       const uint64_t *d_filter_bits, uint64_t n,
                                       FloatSumState *leaves, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t r = rows[s];
        if (!FilterPasses(d_filter_bits, r) || !WinColRowValid(val_col, r)) {
            leaves[s] = FloatSumState{0.0, 0u, 0u, 0u, 0u, 0.0};
            continue;
        }
        const double v = LoadWinColAsDouble(val_col, r);
        if (tenzza::runtime::semantics::IsNaNF64(v)) {
            leaves[s] = FloatSumState{0.0, 1u, 1u, 0u, 0u, 0.0};
        } else if (IsPosInfF64(v)) {
            leaves[s] = FloatSumState{0.0, 1u, 0u, 1u, 0u, 0.0};
        } else if (IsNegInfF64(v)) {
            leaves[s] = FloatSumState{0.0, 1u, 0u, 0u, 1u, 0.0};
        } else {
            leaves[s] = FloatSumState{
                tenzza::runtime::semantics::CanonicalizeSignedZeroDev(v), 1u, 0u, 0u, 0u, 0.0};
        }
    }
}

__global__ void EvalFloatSegTreeKernel(
    bool is_avg, int32_t exclude_kind, const uint32_t *rows, const uint32_t *parts,
    const uint32_t *part_starts, const uint32_t *peers, const uint32_t *peer_starts,
    const uint32_t *win_lo_arr, const uint32_t *win_hi_arr, const FloatSumState *nodes,
    SegTreeMeta meta, uint64_t n, int32_t out_dtype, void *dst_data, uint8_t *out_valid,
    const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t orig_row = rows[s];
        const FrameSpans spans = LoadFrameSpans(s, parts, part_starts, peers, peer_starts,
                                                win_lo_arr, win_hi_arr, exclude_kind);
        const FloatSumState id{0.0, 0u, 0u, 0u, 0u, 0.0};
        const FloatSumState acc = QuerySegTreeSpans(spans, nodes, meta, id, SafePlusFloatSumOp{});
        if (acc.cnt_valid == 0u) {
            WriteZeroFixed(dst_data, out_dtype, orig_row);
            out_valid[orig_row] = 0u;
            continue;
        }
        double res = 0.0;
        if (acc.cnt_nan > 0u || (acc.cnt_pinf > 0u && acc.cnt_ninf > 0u)) {
            res = QuietNaNF64();
        } else if (acc.cnt_pinf > 0u) {
            res = PosInfF64();
        } else if (acc.cnt_ninf > 0u) {
            res = NegInfF64();
        } else {
            const double sum = acc.finite_sum + acc.correction;
            res = is_avg ? (sum / static_cast<double>(acc.cnt_valid)) : sum;
        }
        if (out_dtype == TENZZA_DTYPE_F32) {
            static_cast<float *>(dst_data)[orig_row] =
                tenzza::runtime::semantics::CanonicalizeF32(static_cast<float>(res));
        } else {
            static_cast<double *>(dst_data)[orig_row] =
                tenzza::runtime::semantics::CanonicalizeF64(res);
        }
        out_valid[orig_row] = 1u;
    }
}

// ---------------------------------------------------------------------------
// Kernel 10: MIN / MAX / MIN_ROW_ID / MAX_ROW_ID via Segment Tree (O(log N))
// ---------------------------------------------------------------------------

__global__ void PrepMinMaxU64SegTreeKernel(const uint32_t *rows, WinDeviceCol val_col,
                                           const uint64_t *d_filter_bits, uint64_t n,
                                           ValidState<uint64_t> *leaves,
                                           const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t r = rows[s];
        const bool ok = FilterPasses(d_filter_bits, r) && WinColRowValid(val_col, r);
        leaves[s] = ok ? MakeWinMinMaxStateU64(val_col, r) : ValidState<uint64_t>{0ULL, 0ULL};
    }
}

__global__ void PrepMinMaxI128SegTreeKernel(const uint32_t *rows, WinDeviceCol val_col,
                                            const uint64_t *d_filter_bits, uint64_t n,
                                            ValidState<TenzzaI128> *leaves,
                                            const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t r = rows[s];
        const bool ok = FilterPasses(d_filter_bits, r) && WinColRowValid(val_col, r);
        leaves[s] = ok ? ValidState<TenzzaI128>{LoadWinColAsI128(val_col, r), 1ULL}
                       : ValidState<TenzzaI128>{TenzzaI128{0ULL, 0LL}, 0ULL};
    }
}

__global__ void PrepMinMaxRowsSegTreeKernel(const uint32_t *rows, WinDeviceCol val_col,
                                            const uint64_t *d_filter_bits, uint64_t n,
                                            uint32_t *leaves,
                                            const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t r = rows[s];
        const bool ok = FilterPasses(d_filter_bits, r) && WinColRowValid(val_col, r);
        leaves[s] = ok ? r : kNullRowSentinel;
    }
}

template <typename CombineOp>
__global__ void EvalMinMaxU64SegTreeKernel(
    int32_t exclude_kind, const uint32_t *rows, const uint32_t *parts,
    const uint32_t *part_starts, const uint32_t *peers, const uint32_t *peer_starts,
    const uint32_t *part_tree_offsets,
    const uint32_t *win_lo_arr, const uint32_t *win_hi_arr, const ValidState<uint64_t> *nodes,
    SegTreeMeta meta, uint64_t n, int32_t out_dtype, void *dst_data, uint8_t *out_valid,
    CombineOp combine, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t orig_row = rows[s];
        ValidState<uint64_t> best{0ULL, 0ULL};
        if (out_dtype == TENZZA_DTYPE_F32 || out_dtype == TENZZA_DTYPE_F64) {
            const uint32_t p = parts[s];
            const uint64_t part_lo = static_cast<uint64_t>(part_starts[p]);
            const uint64_t part_hi = static_cast<uint64_t>(part_starts[p + 1u]);
            const uint64_t tree_off =
                part_tree_offsets ? static_cast<uint64_t>(part_tree_offsets[p]) : 0ULL;
            const uint64_t w_lo = static_cast<uint64_t>(win_lo_arr[s]);
            const uint64_t w_hi = static_cast<uint64_t>(win_hi_arr[s]);
            const ValidState<uint64_t> id{0ULL, 0ULL};
            auto q_range = [&](uint64_t a, uint64_t b) {
                return QuerySegTreeRange(a, b, nodes, meta, id, combine);
            };
            if (w_lo < w_hi) {
                if (exclude_kind == TENZZA_WIN_EXCLUDE_NO_OTHERS) {
                    const bool is_full_part =
                        (w_lo == part_lo) && (w_hi == part_hi) &&
                        (static_cast<uint64_t>(win_lo_arr[part_lo]) == part_lo) &&
                        (static_cast<uint64_t>(win_hi_arr[part_lo]) == part_hi) &&
                        (static_cast<uint64_t>(win_lo_arr[part_hi - 1ULL]) == part_lo) &&
                        (static_cast<uint64_t>(win_hi_arr[part_hi - 1ULL]) == part_hi);
                    best = is_full_part
                        ? q_range(w_lo, w_hi)
                        : SelectFrameExtremum(part_lo, w_lo, w_hi, id, q_range, combine, false,
                                              0ULL, tree_off);
                } else if (exclude_kind == TENZZA_WIN_EXCLUDE_CURRENT_ROW) {
                    const uint64_t left_hi = (w_hi < s) ? w_hi : s;
                    const uint64_t right_lo = (w_lo > s + 1ULL) ? w_lo : (s + 1ULL);
                    const ValidState<uint64_t> l_st = SelectFrameExtremum(
                        part_lo, w_lo, left_hi, id, q_range, combine, false, 0ULL, tree_off);
                    const ValidState<uint64_t> r_st = SelectFrameExtremum(
                        part_lo, right_lo, w_hi, id, q_range, combine, false, 0ULL, tree_off);
                    best = combine(l_st, r_st);
                } else {
                    const uint64_t peer_lo = (peers != nullptr && peer_starts != nullptr)
                                                 ? static_cast<uint64_t>(peer_starts[peers[s]])
                                                 : s;
                    const uint64_t peer_hi = (peers != nullptr && peer_starts != nullptr)
                                                 ? static_cast<uint64_t>(peer_starts[peers[s] + 1u])
                                                 : (s + 1ULL);
                    const uint64_t left_hi = (w_hi < peer_lo) ? w_hi : peer_lo;
                    const uint64_t right_lo = (w_lo > peer_hi) ? w_lo : peer_hi;
                    const bool inject_cur =
                        (exclude_kind == TENZZA_WIN_EXCLUDE_TIES) && (w_lo <= s && s < w_hi);
                    const ValidState<uint64_t> l_st = SelectFrameExtremum(
                        part_lo, w_lo, left_hi, id, q_range, combine, false, 0ULL, tree_off);
                    const ValidState<uint64_t> r_st = SelectFrameExtremum(
                        part_lo, right_lo, w_hi, id, q_range, combine, inject_cur, s, tree_off);
                    best = combine(l_st, r_st);
                }
            }
        } else {
            const FrameSpans spans = LoadFrameSpans(s, parts, part_starts, peers, peer_starts,
                                                    win_lo_arr, win_hi_arr, exclude_kind);
            best = QuerySegTreeSpans(spans, nodes, meta, ValidState<uint64_t>{0ULL, 0ULL}, combine);
        }
        if (best.has_val != 0ULL) {
            DecodeWinMinMaxStateU64(dst_data, out_dtype, orig_row, best);
            out_valid[orig_row] = 1u;
        } else {
            WriteZeroFixed(dst_data, out_dtype, orig_row);
            out_valid[orig_row] = 0u;
        }
    }
}

template <typename CombineOp>
__global__ void EvalMinMaxI128SegTreeKernel(
    int32_t exclude_kind, const uint32_t *rows, const uint32_t *parts,
    const uint32_t *part_starts, const uint32_t *peers, const uint32_t *peer_starts,
    const uint32_t *win_lo_arr, const uint32_t *win_hi_arr, const ValidState<TenzzaI128> *nodes,
    SegTreeMeta meta, uint64_t n, void *dst_data, uint8_t *out_valid, CombineOp combine,
    const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t orig_row = rows[s];
        const FrameSpans spans = LoadFrameSpans(s, parts, part_starts, peers, peer_starts,
                                                win_lo_arr, win_hi_arr, exclude_kind);
        const ValidState<TenzzaI128> best = QuerySegTreeSpans(
            spans, nodes, meta, ValidState<TenzzaI128>{TenzzaI128{0ULL, 0LL}, 0ULL}, combine);
        if (best.has_val != 0ULL) {
            static_cast<TenzzaI128 *>(dst_data)[orig_row] = best.val;
            out_valid[orig_row] = 1u;
        } else {
            static_cast<TenzzaI128 *>(dst_data)[orig_row] = TenzzaI128{0ULL, 0LL};
            out_valid[orig_row] = 0u;
        }
    }
}

__global__ void EvalMinMaxRowsSegTreeKernel(
    int32_t exclude_kind, const uint32_t *rows, const uint32_t *parts,
    const uint32_t *part_starts, const uint32_t *peers, const uint32_t *peer_starts,
    const uint32_t *win_lo_arr, const uint32_t *win_hi_arr, const uint32_t *nodes,
    SegTreeMeta meta, uint64_t n, uint32_t *out_src_row_ids, uint8_t *out_valid,
    RowExtremumOp combine, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        const uint32_t orig_row = rows[s];
        const FrameSpans spans = LoadFrameSpans(s, parts, part_starts, peers, peer_starts,
                                                win_lo_arr, win_hi_arr, exclude_kind);
        const uint32_t best = QuerySegTreeSpans(spans, nodes, meta, kNullRowSentinel, combine);
        out_src_row_ids[orig_row] = best;
        out_valid[orig_row] = (best != kNullRowSentinel) ? 1u : 0u;
    }
}

// ---------------------------------------------------------------------------
// Kernel 11: Output Bitmask Packing & 2-Pass VARCHAR Gather
// ---------------------------------------------------------------------------

__global__ void FillAllValidGeneralKernel(uint64_t *valid_bits, uint64_t n) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TENZZA_WIN_GRID_STRIDE(w, nw) { valid_bits[w] = WordTailMask(w, nw, n); }
}

__global__ void PackGeneralValidBitmaskKernel(const uint8_t *flags, uint64_t n, uint64_t *valid_out,
                                              uint32_t *any_null_out) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TENZZA_WIN_GRID_STRIDE(w, nw) {
        uint64_t word = 0ULL;
        const uint64_t base = w << 6u;
        const uint64_t limit = (base + 64ULL < n) ? 64ULL : (n - base);
        for (uint64_t b = 0ULL; b < limit; ++b) {
            if (flags[base + b] != 0u) word |= (1ULL << b);
        }
        if (valid_out != nullptr) valid_out[w] = word;
        if (any_null_out != nullptr && word != WordTailMask(w, nw, n)) atomicOr(any_null_out, 1u);
    }
}

__global__ void MeasureVarcharGeneralKernel(WinDeviceCol val_col, const uint32_t *src_row_ids,
                                            uint8_t *valid_flags, uint64_t n, uint32_t *out_lens,
                                            uint32_t *dst_lengths_or_null,
                                            unsigned long long *d_total_bytes,
                                            const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(r, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        uint32_t len = 0u;
        if (valid_flags[r] != 0u) {
            const uint32_t src_r = src_row_ids[r];
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp = ReadVarcharWinRowDev(val_col, src_r, sym, slen);
            if (sp.is_null != 0u) {
                valid_flags[r] = 0u;
            } else {
                len = tenzza::storage::internal::VNativeRowDecodedLenDev(sp, slen);
            }
        }
        out_lens[r] = len;
        if (dst_lengths_or_null != nullptr) dst_lengths_or_null[r] = len;
        if (len > 0u) atomicAdd(d_total_bytes, static_cast<unsigned long long>(len));
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        out_lens[n] = 0u;
    }
}

__global__ void CopyVarcharGeneralKernel(WinDeviceCol val_col, const uint32_t *src_row_ids,
                                         const uint8_t *valid_flags, const uint32_t *lens,
                                         const uint32_t *dst_offsets, uint64_t n,
                                         uint8_t *dst_data, const volatile uint32_t *d_abort) {
    uint32_t iter = 0u;
    TENZZA_WIN_GRID_STRIDE(r, n) {
        if (ShouldAbort(iter++, d_abort)) return;
        if (valid_flags[r] == 0u || lens[r] == 0u) continue;
        const uint32_t src_r = src_row_ids[r];
        const uint32_t dst_off = dst_offsets[r];
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadVarcharWinRowDev(val_col, src_r, sym, slen);
        (void)tenzza::storage::internal::VNativeRowCopyBytesDev(sp, sym, slen, dst_data, dst_off);
    }
}

} // namespace tenzza::window::general
