// SPDX-License-Identifier: Apache-2.0
// M2 TransientDict (VARCHAR_DICT_TRANSIENT) & E1 Dictionary-Domain String Transform Engine.
// Exports:
//   - tenzza_expr_eval_transient_dict_string
//   - tenzza_dict_canonicalize
//   - tenzza_dict_materialize_flat
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero external framework).

#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include "runtime/gpu_compat.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"
#include "storage/vnative_dict_view.hpp"
#include "string/string_unicode_case_lut.hpp"
#include "tilelang/tl_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::string::ucase {
void LaunchDictCase(tenzza::storage::internal::VNativeColView source, const uint32_t *prefix,
                    uint32_t count, bool upper, uint32_t *lengths, unsigned long long *meta,
                    const uint32_t *offsets, uint8_t *data, hipStream_t stream);
}

namespace tenzza::expr::transient_dict {
namespace {

using U64 = unsigned long long;

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr uint32_t kMaxLocalDictEntries = 4194304u;
constexpr uint32_t kMaxTransientDictOps = 8u;
constexpr uint32_t kNullDictCode = 0xFFFFFFFFu;

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TENZZA_EXPR_ERR_INVALID_ARG;
    return TENZZA_EXPR_OK;
}

inline uint64_t NumBitmaskWords(uint64_t count) {
    return (count + 63ULL) >> 6u;
}

using tenzza::runtime::DefaultStreamFence;
using tenzza::runtime::StreamScopedDeviceBuf;
using tenzza::runtime::StreamSyncGuard;

struct OwnedDictBuf {
    StreamScopedDeviceBuf data;
    StreamScopedDeviceBuf offs;
    StreamScopedDeviceBuf lens;
    StreamScopedDeviceBuf valid_bits;
    uint32_t cardinality = 0u;
    uint64_t byte_count = 0ULL;
    uint8_t has_dict_nulls = 0u;

    OwnedDictBuf() noexcept = default;
    OwnedDictBuf(int32_t d, hipStream_t s) noexcept
        : data(d, s), offs(d, s), lens(d, s), valid_bits(d, s) {}
};

// ---------------------------------------------------------------------------
// Device String Helpers (Exact DuckDB 1.3.0 Parity with string_flat_ops.hip)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t CountUtf8CodepointsDev(const uint8_t *p, uint32_t len) {
    uint32_t cnt = 0u;
    uint32_t i = 0u;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t misalign = static_cast<uint32_t>(addr & 7u);
    if (misalign != 0u) {
        const uint32_t pre = (8u - misalign < len) ? (8u - misalign) : len;
        for (; i < pre; ++i) {
            cnt += ((p[i] & 0xC0u) != 0x80u) ? 1u : 0u;
        }
    }
    while (i + 8u <= len) {
        uint64_t w = 0ULL;
        __builtin_memcpy(&w, p + i, sizeof(uint64_t));
        if ((w & 0x8080808080808080ULL) == 0ULL) {
            cnt += 8u;
        } else {
            const uint64_t cont = ((~w) << 1u) & w & 0x8080808080808080ULL;
            cnt += 8u - static_cast<uint32_t>(__popcll(static_cast<U64>(cont)));
        }
        i += 8u;
    }
    for (; i < len; ++i) {
        cnt += ((p[i] & 0xC0u) != 0x80u) ? 1u : 0u;
    }
    return cnt;
}

__device__ __forceinline__ void ComputeDuckDbSliceBounds(uint32_t n, int64_t start_pos,
                                                         int64_t slice_len, uint32_t &s0_out,
                                                         uint32_t &e0_out) {
    if (n == 0u || slice_len == 0) {
        s0_out = 0u;
        e0_out = 0u;
        return;
    }
    int64_t start0 = 0;
    if (start_pos >= 0) {
        start0 = start_pos - 1;
        if (start0 >= static_cast<int64_t>(n)) {
            s0_out = 0u;
            e0_out = 0u;
            return;
        }
    } else {
        start0 = static_cast<int64_t>(n) + start_pos;
    }
    if (slice_len < 0) {
        s0_out = (start0 < 0) ? 0u : static_cast<uint32_t>(start0);
        e0_out = n;
        return;
    }
    const uint64_t ulen = static_cast<uint64_t>(slice_len);
    if (start0 >= 0) {
        const uint32_t s = static_cast<uint32_t>(start0);
        const uint64_t rem = static_cast<uint64_t>(n - s);
        s0_out = s;
        e0_out = (ulen >= rem) ? n : static_cast<uint32_t>(static_cast<uint64_t>(s) + ulen);
    } else {
        const uint64_t neg_dist = static_cast<uint64_t>(-(start0 + 1)) + 1ULL;
        if (ulen <= neg_dist) {
            s0_out = 0u;
            e0_out = 0u;
            return;
        }
        const uint64_t pos_end = ulen - neg_dist;
        s0_out = 0u;
        e0_out = (pos_end >= static_cast<uint64_t>(n)) ? n : static_cast<uint32_t>(pos_end);
    }
}

__device__ __forceinline__ void ComputeSubstringSpanDev(const uint8_t *p, uint32_t row_len,
                                                        int64_t start_pos, int64_t slice_len,
                                                        uint8_t is_utf8, uint32_t &rel_off,
                                                        uint32_t &out_len) {
    if (row_len == 0u || slice_len == 0 || p == nullptr) {
        rel_off = 0u;
        out_len = 0u;
        return;
    }
    if (is_utf8 == 0u) {
        uint32_t s0 = 0u;
        uint32_t e0 = 0u;
        ComputeDuckDbSliceBounds(row_len, start_pos, slice_len, s0, e0);
        rel_off = s0;
        out_len = (e0 > s0) ? (e0 - s0) : 0u;
        return;
    }
    uint32_t cp_start = 0u;
    uint32_t cp_end = 0u;
    bool to_end = false;
    if (start_pos >= 0) {
        const int64_t start0 = start_pos - 1;
        if (start0 >= static_cast<int64_t>(row_len)) {
            rel_off = 0u;
            out_len = 0u;
            return;
        }
        if (start0 < 0) {
            cp_start = 0u;
            if (slice_len < 0) {
                to_end = true;
            } else if (slice_len <= 1) {
                rel_off = 0u;
                out_len = 0u;
                return;
            } else {
                const uint64_t e64 = static_cast<uint64_t>(slice_len) - 1ULL;
                if (e64 >= static_cast<uint64_t>(row_len)) to_end = true;
                else cp_end = static_cast<uint32_t>(e64);
            }
        } else {
            cp_start = static_cast<uint32_t>(start0);
            if (slice_len < 0) {
                to_end = true;
            } else {
                const uint64_t e64 =
                    static_cast<uint64_t>(cp_start) + static_cast<uint64_t>(slice_len);
                if (e64 >= static_cast<uint64_t>(row_len)) to_end = true;
                else cp_end = static_cast<uint32_t>(e64);
            }
        }
    } else {
        const uint32_t total_cp = CountUtf8CodepointsDev(p, row_len);
        ComputeDuckDbSliceBounds(total_cp, start_pos, slice_len, cp_start, cp_end);
        if (cp_end <= cp_start) {
            rel_off = 0u;
            out_len = 0u;
            return;
        }
        if (cp_end >= total_cp) to_end = true;
    }
    if (cp_start == 0u && to_end) {
        rel_off = 0u;
        out_len = row_len;
        return;
    }
    uint32_t cp_idx = 0u;
    uint32_t byte_start = row_len;
    uint32_t byte_end = row_len;
    for (uint32_t k = 0u; k < row_len; ++k) {
        if ((p[k] & 0xC0u) != 0x80u) {
            if (cp_idx == cp_start) {
                byte_start = k;
                if (to_end) break;
            }
            if (!to_end && cp_idx == cp_end) {
                byte_end = k;
                break;
            }
            ++cp_idx;
        }
    }
    if (byte_start >= byte_end) {
        rel_off = 0u;
        out_len = 0u;
    } else {
        rel_off = byte_start;
        out_len = byte_end - byte_start;
    }
}

__device__ __forceinline__ void HashBytesDual64(const uint8_t *p, uint32_t len, uint64_t &h1_out,
                                                uint64_t &h2_out) {
    uint64_t h1 = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint64_t h2 = 0xD6E8FEB86659FD93ULL ^ (static_cast<uint64_t>(len) * 0x94D049BB133111EBULL);
    uint32_t pos = 0u;
    while (pos + 8u <= len) {
        uint64_t w = 0ULL;
        __builtin_memcpy(&w, p + pos, sizeof(uint64_t));
        h1 ^= w;
        h1 *= 0x9E3779B185EBCA87ULL;
        h1 ^= h1 >> 31u;
        h2 ^= (w + 0x517CC1B727220A95ULL);
        h2 *= 0xC2B2AE3D27D4EB4FULL;
        h2 ^= h2 >> 29u;
        pos += 8u;
    }
    uint64_t tail = 0ULL;
    for (uint32_t shift = 0u; pos < len; ++pos, shift += 8u) {
        tail |= static_cast<uint64_t>(p[pos]) << shift;
    }
    h1 ^= tail;
    h1 *= 0xFF51AFD7ED558CCDULL;
    h1 ^= h1 >> 33u;
    h1 *= 0xC4CEB9FE1A85EC53ULL;
    h1 ^= h1 >> 33u;
    h2 ^= tail * 0x165667B19E3779F9ULL;
    h2 *= 0x94D049BB133111EBULL;
    h2 ^= h2 >> 31u;
    h1_out = h1;
    h2_out = h2;
}

__device__ __forceinline__ bool BytesEqDev(const uint8_t *a, uint32_t la, const uint8_t *b,
                                           uint32_t lb) {
    if (la != lb) return false;
    if (la == 0u) return true;
    uint32_t i = 0u;
    while (i + 8u <= la) {
        uint64_t wa = 0ULL;
        uint64_t wb = 0ULL;
        __builtin_memcpy(&wa, a + i, sizeof(uint64_t));
        __builtin_memcpy(&wb, b + i, sizeof(uint64_t));
        if (wa != wb) return false;
        i += 8u;
    }
    for (; i < la; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

__device__ __forceinline__ uint32_t FindSegByPrefixDev(const uint32_t *d_seg_prefix,
                                                       uint32_t num_segs, uint32_t entry_id) {
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_seg_prefix[mid] <= entry_id) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ void BlockReduceSumU64(uint64_t val, uint64_t *s_red, U64 *d_total) {
    const uint32_t tid = threadIdx.x;
    s_red[tid] = val;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_red[0] > 0ULL) atomicAdd(d_total, static_cast<U64>(s_red[0]));
}

// ---------------------------------------------------------------------------
// Extraction Kernels: LOCAL_DICT & VARCHAR_DICT_REF -> Flat Dictionary
// ---------------------------------------------------------------------------

__global__ void MeasureLocalDictEntriesKernel(tenzza::storage::internal::VNativeColView vn,
                                              const uint32_t *d_seg_prefix, uint32_t num_segs,
                                              uint32_t total_entries, uint32_t *d_lens_out,
                                              U64 *d_total_bytes) {
    __shared__ uint64_t s_red[kBlockThreads];
    uint64_t local_bytes = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t e = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         e < total_entries; e += stride) {
        const uint32_t eid = static_cast<uint32_t>(e);
        const uint32_t sidx = FindSegByPrefixDev(d_seg_prefix, num_segs, eid);
        const auto &seg = vn.d_segs[sidx];
        const uint32_t lc = (eid - d_seg_prefix[sidx]) + 1u;
        const auto sv = tenzza::storage::VNativeDictSegView::FromColView(vn, seg);
        const auto sp = sv.ReadEntryRaw(lc);
        uint32_t len = (sp.is_null != 0u) ? 0u : sp.len;
        if (len > 0u && sp.ptr != nullptr && sv.HasGlobalFsstSlens()) {
            len = tenzza::tl::FsstMeasureLen(sp.ptr, 0u, sp.len, sv.fsst_slens);
        }
        d_lens_out[eid] = len;
        local_bytes += static_cast<uint64_t>(len);
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) d_lens_out[total_entries] = 0u;
    BlockReduceSumU64(local_bytes, s_red, d_total_bytes);
}

__global__ void CopyLocalDictEntriesKernel(tenzza::storage::internal::VNativeColView vn,
                                           const uint32_t *d_seg_prefix, uint32_t num_segs,
                                           uint32_t total_entries, const uint32_t *d_offs,
                                           uint8_t *d_dst_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t e = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         e < total_entries; e += stride) {
        const uint32_t eid = static_cast<uint32_t>(e);
        const uint32_t sidx = FindSegByPrefixDev(d_seg_prefix, num_segs, eid);
        const auto &seg = vn.d_segs[sidx];
        const uint32_t lc = (eid - d_seg_prefix[sidx]) + 1u;
        const auto sv = tenzza::storage::VNativeDictSegView::FromColView(vn, seg);
        const auto sp = sv.ReadEntryRaw(lc);
        if (sp.is_null == 0u && sp.len > 0u && sp.ptr != nullptr) {
            uint8_t *dst = d_dst_bytes + d_offs[eid];
            if (sv.HasGlobalFsstTables()) {
                (void)tenzza::tl::FsstDecompressTo(sp.ptr, 0u, sp.len, sv.fsst_syms, sv.fsst_slens,
                                                   dst, 0u);
            } else {
                for (uint32_t i = 0u; i < sp.len; ++i) dst[i] = sp.ptr[i];
            }
        }
    }
}

__global__ void MeasureGlobalDictEntriesKernel(const uint32_t *d_dict_len, uint32_t total_entries,
                                               uint32_t *d_lens_out, U64 *d_total_bytes) {
    __shared__ uint64_t s_red[kBlockThreads];
    uint64_t local_bytes = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t e = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         e < total_entries; e += stride) {
        const uint32_t len = (e == 0ULL) ? 0u : d_dict_len[e];
        d_lens_out[e] = len;
        local_bytes += static_cast<uint64_t>(len);
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) d_lens_out[total_entries] = 0u;
    BlockReduceSumU64(local_bytes, s_red, d_total_bytes);
}

__global__ void CopyGlobalDictEntriesKernel(const uint8_t *d_src_bytes, const uint32_t *d_src_off,
                                            const uint32_t *d_src_len, uint32_t total_entries,
                                            const uint32_t *d_dst_offs, uint8_t *d_dst_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t e = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         e < total_entries; e += stride) {
        if (e == 0ULL) continue;
        const uint32_t len = d_src_len[e];
        if (len == 0u) continue;
        const uint8_t *src = d_src_bytes + d_src_off[e];
        uint8_t *dst = d_dst_bytes + d_dst_offs[e];
        for (uint32_t i = 0u; i < len; ++i) dst[i] = src[i];
    }
}

// ---------------------------------------------------------------------------
// Dictionary-Domain Transform Kernels (M Entries Only!)
// ---------------------------------------------------------------------------

__global__ void MeasureDictOpKernel(const uint8_t *src_bytes, const uint32_t *src_offs,
                                    const uint32_t *src_lens, const uint64_t *src_valid_bits,
                                    uint32_t m, TenzzaTransientDictOpDesc op,
                                    uint32_t *d_span_beg, uint32_t *d_out_lens,
                                    U64 *d_total_bytes, uint32_t *d_bad_utf8) {
    __shared__ uint64_t s_red[kBlockThreads];
    uint64_t local_bytes = 0ULL;
    uint32_t local_bad = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t e = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; e < m;
         e += stride) {
        if (src_valid_bits != nullptr && !tenzza::runtime::prim::BitmaskRowValid(src_valid_bits, e)) {
            d_span_beg[e] = 0u;
            d_out_lens[e] = 0u;
            continue;
        }
        const uint32_t off = src_offs[e];
        const uint32_t len = (src_lens != nullptr) ? src_lens[e] : (src_offs[e + 1ULL] - off);
        const uint8_t *p = (len > 0u && src_bytes != nullptr) ? (src_bytes + off) : nullptr;
        uint32_t rel = 0u;
        uint32_t out_l = len;
        switch (op.op_kind) {
        case TENZZA_TDICT_OP_IDENTITY:
            break;
        case TENZZA_TDICT_OP_LOWER_ASCII:
            if (len > 0u && !tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p, len, out_l)) {
                local_bad = 1u;
                out_l = 0u;
            }
            break;
        case TENZZA_TDICT_OP_UPPER_ASCII:
            if (len > 0u && !tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p, len, out_l)) {
                local_bad = 1u;
                out_l = 0u;
            }
            break;
        case TENZZA_TDICT_OP_TRIM_WS:
        case TENZZA_TDICT_OP_LTRIM_WS:
        case TENZZA_TDICT_OP_RTRIM_WS:
            if (len > 0u && p != nullptr) {
                tenzza::string::utf8_case::ComputeTrimWsSpan(
                    p, len, op.op_kind != TENZZA_TDICT_OP_RTRIM_WS,
                    op.op_kind != TENZZA_TDICT_OP_LTRIM_WS, rel, out_l);
            } else {
                rel = 0u;
                out_l = 0u;
            }
            break;
        case TENZZA_TDICT_OP_SUBSTRING_UTF8:
            ComputeSubstringSpanDev(p, len, op.param0, op.param1, 1u, rel, out_l);
            break;
        case TENZZA_TDICT_OP_SUBSTRING_ASCII:
            ComputeSubstringSpanDev(p, len, op.param0, op.param1, 0u, rel, out_l);
            break;
        default:
            out_l = 0u;
            break;
        }
        d_span_beg[e] = off + rel;
        d_out_lens[e] = out_l;
        local_bytes += static_cast<uint64_t>(out_l);
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) d_out_lens[m] = 0u;
    if (local_bad != 0u) atomicOr(d_bad_utf8, 1u);
    BlockReduceSumU64(local_bytes, s_red, d_total_bytes);
}

__global__ void ApplyDictOpKernel(const uint8_t *src_bytes, const uint32_t *d_span_beg,
                                  const uint32_t *d_out_offs, const uint32_t *d_out_lens,
                                  uint32_t m, int32_t op_kind, uint8_t *dst_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t e = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; e < m;
         e += stride) {
        const uint32_t out_l = d_out_lens[e];
        if (out_l == 0u) continue;
        const uint8_t *sp = src_bytes + d_span_beg[e];
        uint8_t *dp = dst_bytes + d_out_offs[e];
        if (op_kind == TENZZA_TDICT_OP_LOWER_ASCII) {
            tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<false>(dp, sp, out_l);
        } else if (op_kind == TENZZA_TDICT_OP_UPPER_ASCII) {
            tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<true>(dp, sp, out_l);
        } else {
            for (uint32_t i = 0u; i < out_l; ++i) dp[i] = sp[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Dictionary Canonicalization (GPU Hash-Sort + Collision-Safe Dedup)
// ---------------------------------------------------------------------------

__global__ void HashDictEntriesKernel(const uint8_t *bytes, const uint32_t *offs,
                                      const uint32_t *lens, const uint64_t *valid_bits, uint32_t m,
                                      uint64_t *d_h1, uint64_t *d_h2, uint32_t *d_idx,
                                      uint32_t *d_valid_flags) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t e = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; e < m;
         e += stride) {
        const uint32_t eid = static_cast<uint32_t>(e);
        d_idx[eid] = eid;
        if (valid_bits != nullptr && !tenzza::runtime::prim::BitmaskRowValid(valid_bits, e)) {
            d_h1[eid] = 0ULL;
            d_h2[eid] = 0ULL;
            if (d_valid_flags != nullptr) d_valid_flags[eid] = 0u;
            continue;
        }
        const uint32_t off = offs[eid];
        const uint32_t len = (lens != nullptr) ? lens[eid] : (offs[eid + 1u] - off);
        const uint8_t *p = (len > 0u && bytes != nullptr) ? (bytes + off) : nullptr;
        uint64_t h1 = 0ULL;
        uint64_t h2 = 0ULL;
        HashBytesDual64(p, len, h1, h2);
        d_h1[eid] = h1;
        d_h2[eid] = h2;
        if (d_valid_flags != nullptr) d_valid_flags[eid] = 1u;
    }
    if (d_valid_flags != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
        d_valid_flags[m] = 0u;
    }
}

__global__ void CompactValidHashesKernel(const uint64_t *d_h1_all, const uint32_t *d_valid_flags,
                                         const uint32_t *d_valid_offs, uint32_t m,
                                         uint64_t *d_h1_compact, uint32_t *d_idx_compact) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t e = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; e < m;
         e += stride) {
        if (d_valid_flags[e] != 0u) {
            const uint32_t dst = d_valid_offs[e];
            d_h1_compact[dst] = d_h1_all[e];
            d_idx_compact[dst] = static_cast<uint32_t>(e);
        }
    }
}

__global__ void MarkUniqueHashRunsKernel(const uint64_t *d_h1_sorted, const uint32_t *d_idx_sorted,
                                         const uint64_t *d_h2_by_entry, const uint8_t *bytes,
                                         const uint32_t *offs, const uint32_t *lens,
                                         uint32_t m_valid, uint32_t *d_is_rep,
                                         uint32_t *d_rep_pos) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         idx < m_valid; idx += stride) {
        const uint32_t i = static_cast<uint32_t>(idx);
        const uint64_t hi = d_h1_sorted[i];
        if (i == 0u || d_h1_sorted[i - 1u] != hi) {
            d_is_rep[i] = 1u;
            d_rep_pos[i] = i;
            continue;
        }
        // Binary search for start of the contiguous equal-h1 run (O(log M) even for huge runs).
        uint32_t lo = 0u;
        uint32_t r = i;
        while (lo < r) {
            const uint32_t mid = lo + ((r - lo) >> 1u);
            if (d_h1_sorted[mid] < hi) lo = mid + 1u;
            else r = mid;
        }
        const uint32_t run_start = lo;
        const uint32_t ei = d_idx_sorted[i];
        const uint32_t oi = offs[ei];
        const uint32_t li = (lens != nullptr) ? lens[ei] : (offs[ei + 1u] - oi);
        const uint8_t *pi = (li > 0u && bytes != nullptr) ? (bytes + oi) : nullptr;
        const uint64_t h2i = d_h2_by_entry[ei];

        // O(1) fast check against run head handles 100% of non-colliding duplicates.
        const uint32_t e0 = d_idx_sorted[run_start];
        const uint32_t o0 = offs[e0];
        const uint32_t l0 = (lens != nullptr) ? lens[e0] : (offs[e0 + 1u] - o0);
        const uint8_t *p0 = (l0 > 0u && bytes != nullptr) ? (bytes + o0) : nullptr;
        if (h2i == d_h2_by_entry[e0] && BytesEqDev(pi, li, p0, l0)) {
            d_is_rep[i] = 0u;
            d_rep_pos[i] = run_start;
            continue;
        }
        // Rare 64-bit hash collision: exact scan within equal-h1 run to find earliest match.
        uint32_t match_pos = i;
        for (uint32_t j = run_start + 1u; j < i; ++j) {
            const uint32_t ej = d_idx_sorted[j];
            if (h2i != d_h2_by_entry[ej]) continue;
            const uint32_t oj = offs[ej];
            const uint32_t lj = (lens != nullptr) ? lens[ej] : (offs[ej + 1u] - oj);
            const uint8_t *pj = (lj > 0u && bytes != nullptr) ? (bytes + oj) : nullptr;
            if (BytesEqDev(pi, li, pj, lj)) {
                match_pos = j;
                break;
            }
        }
        d_is_rep[i] = (match_pos == i) ? 1u : 0u;
        d_rep_pos[i] = match_pos;
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) d_is_rep[m_valid] = 0u;
}

__global__ void BuildCanonMapAndLensKernel(const uint32_t *d_idx_sorted, const uint32_t *d_is_rep,
                                           const uint32_t *d_rep_pos, const uint32_t *d_canon_ids,
                                           const uint32_t *src_offs, const uint32_t *src_lens,
                                           uint32_t m_valid, uint32_t m_canon,
                                           uint32_t *d_old_to_new, uint32_t *d_canon_src,
                                           uint32_t *d_canon_lens, U64 *d_total_bytes) {
    __shared__ uint64_t s_red[kBlockThreads];
    uint64_t local_bytes = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         idx < m_valid; idx += stride) {
        const uint32_t i = static_cast<uint32_t>(idx);
        const uint32_t e = d_idx_sorted[i];
        const uint32_t cid = d_canon_ids[d_rep_pos[i]];
        d_old_to_new[e] = cid;
        if (d_is_rep[i] != 0u) {
            d_canon_src[cid] = e;
            const uint32_t len = (src_lens != nullptr) ? src_lens[e] : (src_offs[e + 1u] - src_offs[e]);
            d_canon_lens[cid] = len;
            local_bytes += static_cast<uint64_t>(len);
        }
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) d_canon_lens[m_canon] = 0u;
    BlockReduceSumU64(local_bytes, s_red, d_total_bytes);
}

__global__ void CopyCanonStringsKernel(const uint8_t *src_bytes, const uint32_t *src_offs,
                                       const uint32_t *d_canon_src, const uint32_t *d_canon_offs,
                                       const uint32_t *d_canon_lens, uint32_t m_canon,
                                       uint8_t *dst_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t cid = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         cid < m_canon; cid += stride) {
        const uint32_t len = d_canon_lens[cid];
        if (len == 0u) continue;
        const uint32_t src_e = d_canon_src[cid];
        const uint8_t *sp = src_bytes + src_offs[src_e];
        uint8_t *dp = dst_bytes + d_canon_offs[cid];
        for (uint32_t i = 0u; i < len; ++i) dp[i] = sp[i];
    }
}

// ---------------------------------------------------------------------------
// Row-Code Remap, Single-Pass Fused LOCAL_DICT Code Build, & Flat Materialize
// ---------------------------------------------------------------------------

__global__ void RemapRowCodesKernel(const uint32_t *src_codes, const uint64_t *src_valid_bits,
                                    const int32_t *src_row_ids, const uint64_t *src_dict_valid_bits,
                                    const uint32_t *d_old_to_new, uint32_t src_card, uint64_t n,
                                    uint32_t *dst_codes, uint32_t *d_any_null) {
    uint32_t local_null = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; r < n;
         r += stride) {
        if (src_valid_bits != nullptr && !tenzza::runtime::prim::BitmaskRowValid(src_valid_bits, r)) {
            dst_codes[r] = kNullDictCode;
            local_null = 1u;
            continue;
        }
        uint64_t eff_r = r;
        if (src_row_ids != nullptr) {
            const int32_t mapped = src_row_ids[r];
            if (mapped < 0) {
                dst_codes[r] = kNullDictCode;
                local_null = 1u;
                continue;
            }
            eff_r = static_cast<uint64_t>(mapped);
        }
        const uint32_t c = src_codes[eff_r];
        if (c == kNullDictCode || c >= src_card ||
            (src_dict_valid_bits != nullptr &&
             !tenzza::runtime::prim::BitmaskRowValid(src_dict_valid_bits, c))) {
            dst_codes[r] = kNullDictCode;
            local_null = 1u;
            continue;
        }
        const uint32_t nc = (d_old_to_new != nullptr) ? d_old_to_new[c] : c;
        if (nc == kNullDictCode) local_null = 1u;
        dst_codes[r] = nc;
    }
    if (local_null != 0u && d_any_null != nullptr) atomicOr(d_any_null, 1u);
}

__global__ void BuildLocalDictRowCodesKernel(tenzza::storage::internal::VNativeColView vn,
                                             const uint32_t *d_seg_prefix,
                                             const uint32_t *d_old_to_new,
                                             const uint64_t *src_valid_bits,
                                             const int32_t *src_row_ids, uint64_t n,
                                             uint32_t *dst_codes, uint32_t *d_any_null) {
    const uint64_t g = static_cast<uint64_t>(gridDim.x);
    const uint64_t chunk = (n + g - 1ULL) / g;
    uint64_t row_begin = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (row_begin > n) row_begin = n;
    uint64_t row_end = row_begin + chunk;
    if (row_end > n) row_end = n;

    uint32_t cur_seg = 0xFFFFFFFFu;
    uint64_t cur_start = 0ULL;
    uint64_t cur_end = 0ULL;
    uint32_t local_null = 0u;

    for (uint64_t r = row_begin + threadIdx.x; r < row_end; r += kBlockThreads) {
        if (src_valid_bits != nullptr && !tenzza::runtime::prim::BitmaskRowValid(src_valid_bits, r)) {
            dst_codes[r] = kNullDictCode;
            local_null = 1u;
            continue;
        }
        uint64_t eff_r = r;
        if (src_row_ids != nullptr) {
            const int32_t mapped = src_row_ids[r];
            if (mapped < 0) {
                dst_codes[r] = kNullDictCode;
                local_null = 1u;
                continue;
            }
            eff_r = static_cast<uint64_t>(mapped);
        }
        uint32_t sidx = cur_seg;
        uint32_t r_in_seg = 0u;
        if (sidx != 0xFFFFFFFFu && eff_r >= cur_start && eff_r < cur_end) {
            r_in_seg = static_cast<uint32_t>(eff_r - cur_start);
        } else {
            sidx = tenzza::storage::internal::FindVNativeSegDev(vn, eff_r, r_in_seg);
            if (sidx == 0xFFFFFFFFu) {
                dst_codes[r] = kNullDictCode;
                local_null = 1u;
                continue;
            }
            cur_seg = sidx;
            cur_start = vn.d_segs[sidx].row_start;
            cur_end = cur_start + static_cast<uint64_t>(vn.d_segs[sidx].row_count);
        }
        const auto &seg = vn.d_segs[sidx];
        const uint64_t *vwords =
            (seg.valid_kind == TENZZA_VALID_BITMASK && vn.d_valid_bits != nullptr)
                ? (vn.d_valid_bits + (seg.valid_off >> 3u))
                : nullptr;
        if (!tenzza::tl::ValidityBitIsValid(seg.valid_kind, vwords, r_in_seg) ||
            seg.num_entries <= 1u) {
            dst_codes[r] = kNullDictCode;
            local_null = 1u;
            continue;
        }
        const uint32_t lc = tenzza::tl::UnpackBitpackedU32(
            vn.d_packed ? (vn.d_packed + seg.packed_off) : nullptr, r_in_seg, seg.bit_width);
        if (lc == 0u || lc >= seg.num_entries) {
            dst_codes[r] = kNullDictCode;
            local_null = 1u;
            continue;
        }
        const uint32_t raw_id = d_seg_prefix[sidx] + (lc - 1u);
        const uint32_t out_c = (d_old_to_new != nullptr) ? d_old_to_new[raw_id] : raw_id;
        if (out_c == kNullDictCode) local_null = 1u;
        dst_codes[r] = out_c;
    }
    if (local_null != 0u && d_any_null != nullptr) atomicOr(d_any_null, 1u);
}

__global__ void MeasureFlatFromDictKernel(const uint32_t *d_dict_codes, const uint32_t *d_dict_offs,
                                          const uint32_t *d_dict_lens,
                                          const uint64_t *d_dict_valid_bits,
                                          const uint64_t *d_row_valid_bits,
                                          const int32_t *d_indexed_row_ids, uint32_t card,
                                          uint64_t n, uint32_t *d_out_lens,
                                          uint64_t *d_out_valid_bits, U64 *d_total_bytes,
                                          uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_red[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint64_t num_words = (n + 63ULL) >> 6u;
    uint64_t local_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; block_row < n;
         block_row += block_stride) {
        const uint64_t r = block_row + tid;
        uint8_t vf = 0u;
        if (r < n) {
            bool ok = (d_row_valid_bits == nullptr) ||
                      tenzza::runtime::prim::BitmaskRowValid(d_row_valid_bits, r);
            uint64_t eff_r = r;
            if (ok && d_indexed_row_ids != nullptr) {
                const int32_t mapped = d_indexed_row_ids[r];
                if (mapped < 0) ok = false;
                else eff_r = static_cast<uint64_t>(mapped);
            }
            uint32_t len = 0u;
            if (ok && d_dict_codes != nullptr) {
                const uint32_t c = d_dict_codes[eff_r];
                if (c != kNullDictCode && c < card &&
                    (d_dict_valid_bits == nullptr ||
                     tenzza::runtime::prim::BitmaskRowValid(d_dict_valid_bits, c))) {
                    vf = 1u;
                    len = (d_dict_lens != nullptr) ? d_dict_lens[c]
                                                   : (d_dict_offs[c + 1u] - d_dict_offs[c]);
                    local_bytes += static_cast<uint64_t>(len);
                }
            }
            d_out_lens[r] = len;
        }
        s_valid[tid] = vf;
        __syncthreads();
        if (tid < 4u) {
            const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid);
            if (word_idx < num_words) {
                uint64_t word = 0ULL;
                const uint32_t base = tid << 6u;
                for (uint32_t b = 0u; b < 64u; ++b) {
                    if (s_valid[base + b] != 0u) word |= (1ULL << b);
                }
                if (d_out_valid_bits != nullptr) d_out_valid_bits[word_idx] = word;
                const uint64_t expected =
                    (word_idx + 1ULL < num_words || (n & 63ULL) == 0ULL)
                        ? ~0ULL
                        : ((1ULL << (n & 63ULL)) - 1ULL);
                if ((word & expected) != expected && d_any_null != nullptr) {
                    atomicOr(d_any_null, 1u);
                }
            }
        }
        __syncthreads();
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) d_out_lens[n] = 0u;
    BlockReduceSumU64(local_bytes, s_red, d_total_bytes);
}

__global__ void CopyFlatFromDictKernel(const uint8_t *d_dict_bytes, const uint32_t *d_dict_offs,
                                       const uint32_t *d_dict_codes, const int32_t *d_indexed_row_ids,
                                       const uint32_t *d_out_offs, const uint32_t *d_out_lens,
                                       uint64_t n, uint8_t *d_out_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; r < n;
         r += stride) {
        const uint32_t len = d_out_lens[r];
        if (len == 0u) continue;
        const uint64_t eff_r =
            (d_indexed_row_ids != nullptr) ? static_cast<uint64_t>(d_indexed_row_ids[r]) : r;
        const uint32_t c = d_dict_codes[eff_r];
        const uint8_t *sp = d_dict_bytes + d_dict_offs[c];
        uint8_t *dp = d_out_bytes + d_out_offs[r];
        for (uint32_t i = 0u; i < len; ++i) dp[i] = sp[i];
    }
}

// ---------------------------------------------------------------------------
// Host Pipeline Helpers: ExclusiveSum, Transform Chain, Canonicalize
// ---------------------------------------------------------------------------

int32_t RunExclusiveSumU32(const uint32_t *d_in, uint32_t *d_out, size_t count, int32_t device_id,
                           hipStream_t stream) {
    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, temp_bytes, d_in, d_out, count,
                                                    stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    StreamScopedDeviceBuf d_tmp(device_id, stream);
    if (!d_tmp.Alloc(std::max<size_t>(temp_bytes, 256u), device_id, stream)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    size_t exec_bytes = std::max<size_t>(temp_bytes, 256u);
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_tmp.ptr, exec_bytes, d_in, d_out, count,
                                                    stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    return TENZZA_EXPR_OK;
}

int32_t ApplySingleOpToDict(const uint8_t *src_bytes, const uint32_t *src_offs,
                            const uint32_t *src_lens, const uint64_t *src_valid_bits, uint32_t m,
                            const TenzzaTransientDictOpDesc &op, int32_t device_id,
                            hipStream_t stream, OwnedDictBuf &out) {
    out = OwnedDictBuf(device_id, stream);
    out.cardinality = m;
    if (m == 0u) {
        if (!out.offs.AllocElems<uint32_t>(1u, device_id, stream) ||
            HipFail(hipMemsetAsync(out.offs.ptr, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        return TENZZA_EXPR_OK;
    }

    StreamScopedDeviceBuf d_span_beg(device_id, stream);
    StreamScopedDeviceBuf d_meta(device_id, stream);
    if (!out.lens.AllocElems<uint32_t>(static_cast<uint64_t>(m) + 1ULL, device_id, stream) ||
        !out.offs.AllocElems<uint32_t>(static_cast<uint64_t>(m) + 1ULL, device_id, stream) ||
        !d_span_beg.AllocElems<uint32_t>(m, device_id, stream) ||
        !d_meta.Alloc(sizeof(U64) + sizeof(uint32_t) * 2u, device_id, stream)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_meta.ptr, 0, sizeof(U64) + sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    auto *d_total_bytes = d_meta.As<U64>();
    auto *d_bad_utf8 = reinterpret_cast<uint32_t *>(d_total_bytes + 1);

    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(m));
    MeasureDictOpKernel<<<grid, kBlockThreads, 0, stream>>>(
        src_bytes, src_offs, src_lens, src_valid_bits, m, op, d_span_beg.As<uint32_t>(),
        out.lens.As<uint32_t>(), d_total_bytes, d_bad_utf8);
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    struct {
        U64 total_bytes;
        uint32_t bad_utf8;
        uint32_t pad;
    } h_meta{0ULL, 0u, 0u};
    if (HipFail(hipMemcpyAsync(&h_meta, d_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (h_meta.bad_utf8 != 0u) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (h_meta.total_bytes > static_cast<U64>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }

    const int32_t scan_rc = RunExclusiveSumU32(out.lens.As<uint32_t>(), out.offs.As<uint32_t>(),
                                               static_cast<size_t>(m) + 1u, device_id, stream);
    if (scan_rc != TENZZA_EXPR_OK) return scan_rc;

    out.byte_count = static_cast<uint64_t>(h_meta.total_bytes);
    if (out.byte_count > 0ULL) {
        if (!out.data.Alloc(out.byte_count, device_id, stream)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        ApplyDictOpKernel<<<grid, kBlockThreads, 0, stream>>>(
            src_bytes, d_span_beg.As<uint32_t>(), out.offs.As<uint32_t>(), out.lens.As<uint32_t>(),
            m, op.op_kind, out.data.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
    }
    return TENZZA_EXPR_OK;
}

int32_t ApplyOpChainToDict(const uint8_t *src_bytes, const uint32_t *src_offs,
                           const uint32_t *src_lens, const uint64_t *src_valid_bits, uint32_t m,
                           const TenzzaTransientDictOpDesc *ops, uint32_t num_ops,
                           int32_t device_id, hipStream_t stream, OwnedDictBuf &out) {
    OwnedDictBuf cur(device_id, stream);
    int32_t rc = ApplySingleOpToDict(src_bytes, src_offs, src_lens, src_valid_bits, m, ops[0],
                                     device_id, stream, cur);
    if (rc != TENZZA_EXPR_OK) return rc;
    for (uint32_t i = 1u; i < num_ops; ++i) {
        OwnedDictBuf nxt(device_id, stream);
        rc = ApplySingleOpToDict(cur.data.As<uint8_t>(), cur.offs.As<uint32_t>(),
                                 cur.lens.As<uint32_t>(), src_valid_bits, m, ops[i], device_id,
                                 stream, nxt);
        if (rc != TENZZA_EXPR_OK) return rc;
        cur = std::move(nxt);
    }
    out = std::move(cur);
    return TENZZA_EXPR_OK;
}

int32_t CanonicalizeDictEntries(const uint8_t *src_bytes, const uint32_t *src_offs,
                                const uint32_t *src_lens, const uint64_t *src_valid_bits,
                                uint32_t m, bool allow_already_unique_shortcut, int32_t device_id,
                                hipStream_t stream, OwnedDictBuf &canon_out,
                                StreamScopedDeviceBuf &old_to_new_out, bool &was_already_unique_out) {
    canon_out = OwnedDictBuf(device_id, stream);
    old_to_new_out.Reset();
    was_already_unique_out = false;
    if (m == 0u) {
        if (!canon_out.offs.AllocElems<uint32_t>(1u, device_id, stream) ||
            HipFail(hipMemsetAsync(canon_out.offs.ptr, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        return TENZZA_EXPR_OK;
    }

    const uint32_t grid_m = std::max<uint32_t>(1u, GridBlocksFor(m));
    StreamScopedDeviceBuf d_h1(device_id, stream);
    StreamScopedDeviceBuf d_h2(device_id, stream);
    StreamScopedDeviceBuf d_idx(device_id, stream);
    StreamScopedDeviceBuf d_valid_flags(device_id, stream);
    StreamScopedDeviceBuf d_valid_offs(device_id, stream);
    if (!d_h1.AllocElems<uint64_t>(m, device_id, stream) || !d_h2.AllocElems<uint64_t>(m, device_id, stream) ||
        !d_idx.AllocElems<uint32_t>(m, device_id, stream)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    if (src_valid_bits != nullptr) {
        if (!d_valid_flags.AllocElems<uint32_t>(static_cast<uint64_t>(m) + 1ULL, device_id, stream) ||
            !d_valid_offs.AllocElems<uint32_t>(static_cast<uint64_t>(m) + 1ULL, device_id, stream)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
    }

    HashDictEntriesKernel<<<grid_m, kBlockThreads, 0, stream>>>(
        src_bytes, src_offs, src_lens, src_valid_bits, m, d_h1.As<uint64_t>(), d_h2.As<uint64_t>(),
        d_idx.As<uint32_t>(), d_valid_flags.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    uint32_t m_valid = m;
    const uint64_t *d_sort_h1_in = d_h1.As<uint64_t>();
    const uint32_t *d_sort_idx_in = d_idx.As<uint32_t>();
    StreamScopedDeviceBuf d_h1_comp(device_id, stream);
    StreamScopedDeviceBuf d_idx_comp(device_id, stream);
    if (src_valid_bits != nullptr) {
        const int32_t sc = RunExclusiveSumU32(d_valid_flags.As<uint32_t>(),
                                              d_valid_offs.As<uint32_t>(),
                                              static_cast<size_t>(m) + 1u, device_id, stream);
        if (sc != TENZZA_EXPR_OK) return sc;
        if (HipFail(hipMemcpyAsync(&m_valid, d_valid_offs.As<uint32_t>() + m, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if (m_valid == 0u) {
            if (!old_to_new_out.AllocElems<uint32_t>(m, device_id, stream) ||
                !canon_out.offs.AllocElems<uint32_t>(1u, device_id, stream) ||
                HipFail(hipMemsetAsync(old_to_new_out.ptr, 0xFF,
                                       static_cast<size_t>(m) * sizeof(uint32_t), stream)) ||
                HipFail(hipMemsetAsync(canon_out.offs.ptr, 0, sizeof(uint32_t), stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            return TENZZA_EXPR_OK;
        }
        if (m_valid < m) {
            if (!d_h1_comp.AllocElems<uint64_t>(m_valid, device_id, stream) ||
                !d_idx_comp.AllocElems<uint32_t>(m_valid, device_id, stream)) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            CompactValidHashesKernel<<<grid_m, kBlockThreads, 0, stream>>>(
                d_h1.As<uint64_t>(), d_valid_flags.As<uint32_t>(), d_valid_offs.As<uint32_t>(), m,
                d_h1_comp.As<uint64_t>(), d_idx_comp.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            d_sort_h1_in = d_h1_comp.As<uint64_t>();
            d_sort_idx_in = d_idx_comp.As<uint32_t>();
        }
    }

    StreamScopedDeviceBuf d_h1_sorted(device_id, stream);
    StreamScopedDeviceBuf d_idx_sorted(device_id, stream);
    if (!d_h1_sorted.AllocElems<uint64_t>(m_valid, device_id, stream) ||
        !d_idx_sorted.AllocElems<uint32_t>(m_valid, device_id, stream)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    size_t sort_tmp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(
            nullptr, sort_tmp_bytes, d_sort_h1_in, d_h1_sorted.As<uint64_t>(), d_sort_idx_in,
            d_idx_sorted.As<uint32_t>(), static_cast<size_t>(m_valid), false, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    StreamScopedDeviceBuf d_sort_tmp(device_id, stream);
    if (!d_sort_tmp.Alloc(std::max<size_t>(sort_tmp_bytes, 256u), device_id, stream)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    size_t exec_sort = std::max<size_t>(sort_tmp_bytes, 256u);
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(
            d_sort_tmp.ptr, exec_sort, d_sort_h1_in, d_h1_sorted.As<uint64_t>(), d_sort_idx_in,
            d_idx_sorted.As<uint32_t>(), static_cast<size_t>(m_valid), false, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    StreamScopedDeviceBuf d_is_rep(device_id, stream);
    StreamScopedDeviceBuf d_rep_pos(device_id, stream);
    StreamScopedDeviceBuf d_canon_ids(device_id, stream);
    if (!d_is_rep.AllocElems<uint32_t>(static_cast<uint64_t>(m_valid) + 1ULL, device_id, stream) ||
        !d_rep_pos.AllocElems<uint32_t>(m_valid, device_id, stream) ||
        !d_canon_ids.AllocElems<uint32_t>(static_cast<uint64_t>(m_valid) + 1ULL, device_id, stream)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    const uint32_t grid_v = std::max<uint32_t>(1u, GridBlocksFor(m_valid));
    MarkUniqueHashRunsKernel<<<grid_v, kBlockThreads, 0, stream>>>(
        d_h1_sorted.As<uint64_t>(), d_idx_sorted.As<uint32_t>(), d_h2.As<uint64_t>(), src_bytes,
        src_offs, src_lens, m_valid, d_is_rep.As<uint32_t>(), d_rep_pos.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    const int32_t cid_rc = RunExclusiveSumU32(d_is_rep.As<uint32_t>(), d_canon_ids.As<uint32_t>(),
                                              static_cast<size_t>(m_valid) + 1u, device_id, stream);
    if (cid_rc != TENZZA_EXPR_OK) return cid_rc;

    uint32_t m_canon = 0u;
    if (HipFail(hipMemcpyAsync(&m_canon, d_canon_ids.As<uint32_t>() + m_valid, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    if (allow_already_unique_shortcut && src_valid_bits == nullptr && m_canon == m) {
        was_already_unique_out = true;
        return TENZZA_EXPR_OK;
    }

    StreamScopedDeviceBuf d_canon_src(device_id, stream);
    StreamScopedDeviceBuf d_total_bytes(device_id, stream);
    if (!old_to_new_out.AllocElems<uint32_t>(m, device_id, stream) ||
        !d_canon_src.AllocElems<uint32_t>(m_canon, device_id, stream) ||
        !canon_out.lens.AllocElems<uint32_t>(static_cast<uint64_t>(m_canon) + 1ULL, device_id, stream) ||
        !canon_out.offs.AllocElems<uint32_t>(static_cast<uint64_t>(m_canon) + 1ULL, device_id, stream) ||
        !d_total_bytes.Alloc(sizeof(U64), device_id, stream)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(old_to_new_out.ptr, 0xFF,
                               static_cast<size_t>(m) * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_total_bytes.ptr, 0, sizeof(U64), stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    BuildCanonMapAndLensKernel<<<grid_v, kBlockThreads, 0, stream>>>(
        d_idx_sorted.As<uint32_t>(), d_is_rep.As<uint32_t>(), d_rep_pos.As<uint32_t>(),
        d_canon_ids.As<uint32_t>(), src_offs, src_lens, m_valid, m_canon,
        old_to_new_out.As<uint32_t>(), d_canon_src.As<uint32_t>(), canon_out.lens.As<uint32_t>(),
        d_total_bytes.As<U64>());
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    U64 h_bytes = 0ULL;
    if (HipFail(hipMemcpyAsync(&h_bytes, d_total_bytes.ptr, sizeof(U64), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (h_bytes > static_cast<U64>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }

    const int32_t coff_rc = RunExclusiveSumU32(canon_out.lens.As<uint32_t>(),
                                               canon_out.offs.As<uint32_t>(),
                                               static_cast<size_t>(m_canon) + 1u, device_id,
                                               stream);
    if (coff_rc != TENZZA_EXPR_OK) return coff_rc;

    canon_out.cardinality = m_canon;
    canon_out.byte_count = static_cast<uint64_t>(h_bytes);
    if (canon_out.byte_count > 0ULL) {
        if (!canon_out.data.Alloc(canon_out.byte_count, device_id, stream)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        CopyCanonStringsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(m_canon)), kBlockThreads, 0,
                                 stream>>>(
            src_bytes, src_offs, d_canon_src.As<uint32_t>(), canon_out.offs.As<uint32_t>(),
            canon_out.lens.As<uint32_t>(), m_canon, canon_out.data.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
    }
    return TENZZA_EXPR_OK;
}

bool ValidateOps(const TenzzaTransientDictOpDesc *ops, uint32_t num_ops, bool &all_identity_out) {
    all_identity_out = true;
    if (!ops || num_ops == 0u || num_ops > kMaxTransientDictOps) return false;
    for (uint32_t i = 0u; i < num_ops; ++i) {
        const int32_t k = ops[i].op_kind;
        if (k < TENZZA_TDICT_OP_IDENTITY || k > TENZZA_TDICT_OP_SUBSTRING_ASCII) return false;
        if (k != TENZZA_TDICT_OP_IDENTITY) all_identity_out = false;
    }
    return true;
}

} // namespace
} // namespace tenzza::expr::transient_dict

extern "C" {

int32_t tenzza_expr_eval_transient_dict_string(const TenzzaColumnView *src_col,
                                               const TenzzaTransientDictOpDesc *ops,
                                               uint32_t num_ops, uint8_t canonicalize,
                                               TenzzaColumnView *dst_out, uint8_t *owns_codes_out,
                                               int32_t device_id) {
    using namespace tenzza::expr::transient_dict;
    if (!src_col || !dst_out || !owns_codes_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    *dst_out = TenzzaColumnView{};
    *owns_codes_out = 0u;

    bool all_identity = false;
    if (!ValidateOps(ops, num_ops, all_identity)) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (src_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_UNSUPPORTED;

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_EXPR_OK) return drc;

    const uint64_t n = src_col->row_count;
    if (n == 0ULL) {
        dst_out->dtype = TENZZA_DTYPE_VARCHAR;
        dst_out->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
        dst_out->row_count = 0ULL;
        dst_out->dict_cardinality = 0u;
        dst_out->dict_is_canonical = 1u;
        dst_out->dict_is_sorted_lex = 1u;
        return TENZZA_EXPR_OK;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    guard.dirty = true;

    // -----------------------------------------------------------------------
    // Case 1: Input is already TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT
    // -----------------------------------------------------------------------
    if (src_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (!src_col->d_dict_codes) return TENZZA_EXPR_ERR_INVALID_ARG;
        const uint32_t m = src_col->dict_cardinality;
        if (m > 0u && (!src_col->d_offs || (src_col->byte_count > 0ULL && !src_col->d_data))) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        const bool can_share_codes = (src_col->d_indexed_row_ids == nullptr);
        if (m == 0u) {
            StreamScopedDeviceBuf d_codes(device_id, stream);
            StreamScopedDeviceBuf d_offs(device_id, stream);
            if (!d_offs.AllocElems<uint32_t>(1u, device_id, stream) ||
                HipFail(hipMemsetAsync(d_offs.ptr, 0, sizeof(uint32_t), stream))) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            if (can_share_codes) {
                dst_out->d_dict_codes = src_col->d_dict_codes;
                dst_out->d_valid_bits = src_col->d_valid_bits;
                *owns_codes_out = 0u;
            } else {
                if (!d_codes.AllocElems<uint32_t>(n, device_id, stream) ||
                    HipFail(hipMemsetAsync(d_codes.ptr, 0xFF, static_cast<size_t>(n) * sizeof(uint32_t),
                                           stream))) {
                    return TENZZA_EXPR_ERR_DEVICE_ALLOC;
                }
            }
            if (HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            guard.dirty = false;
            if (!can_share_codes) {
                dst_out->d_dict_codes = static_cast<const uint32_t *>(d_codes.Release());
                *owns_codes_out = 1u;
            }
            dst_out->dtype = TENZZA_DTYPE_VARCHAR;
            dst_out->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
            dst_out->row_count = n;
            dst_out->d_offs = static_cast<uint32_t *>(d_offs.Release());
            dst_out->dict_cardinality = 0u;
            dst_out->dict_is_canonical = 1u;
            dst_out->dict_is_sorted_lex = 1u;
            dst_out->has_nulls = 1u;
            return TENZZA_EXPR_OK;
        }

        OwnedDictBuf xform(device_id, stream);
        const int32_t trc = ApplyOpChainToDict(
            static_cast<const uint8_t *>(src_col->d_data), src_col->d_offs, src_col->d_lens,
            src_col->d_dict_valid_bits, m, ops, num_ops, device_id, stream, xform);
        if (trc != TENZZA_EXPR_OK) return trc;

        if (canonicalize != 0u) {
            OwnedDictBuf canon(device_id, stream);
            StreamScopedDeviceBuf old_to_new(device_id, stream);
            bool already_unique =
                (all_identity && src_col->dict_is_canonical != 0u &&
                 src_col->d_dict_valid_bits == nullptr);
            if (!already_unique) {
                const int32_t crc = CanonicalizeDictEntries(
                    xform.data.As<uint8_t>(), xform.offs.As<uint32_t>(), xform.lens.As<uint32_t>(),
                    src_col->d_dict_valid_bits, m, /*allow_already_unique_shortcut=*/true,
                    device_id, stream, canon, old_to_new, already_unique);
                if (crc != TENZZA_EXPR_OK) return crc;
            }

            if (already_unique && can_share_codes && src_col->d_dict_valid_bits == nullptr) {
                guard.dirty = false;
                dst_out->dtype = TENZZA_DTYPE_VARCHAR;
                dst_out->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
                dst_out->row_count = n;
                dst_out->byte_count = xform.byte_count;
                dst_out->d_data = xform.data.Release();
                dst_out->d_offs = static_cast<uint32_t *>(xform.offs.Release());
                dst_out->d_lens = static_cast<uint32_t *>(xform.lens.Release());
                dst_out->d_dict_codes = src_col->d_dict_codes;
                dst_out->d_valid_bits = src_col->d_valid_bits;
                dst_out->dict_cardinality = xform.cardinality;
                dst_out->dict_is_canonical = 1u;
                dst_out->dict_is_sorted_lex =
                    (all_identity ? src_col->dict_is_sorted_lex
                                  : ((xform.cardinality <= 1u) ? 1u : 0u));
                dst_out->has_nulls = src_col->has_nulls;
                *owns_codes_out = 0u;
                return TENZZA_EXPR_OK;
            }

            OwnedDictBuf &out_dict = already_unique ? xform : canon;
            const uint32_t *remap_ptr = already_unique ? nullptr : old_to_new.As<uint32_t>();
            StreamScopedDeviceBuf d_new_codes(device_id, stream);
            StreamScopedDeviceBuf d_any_null(device_id, stream);
            if (!d_new_codes.AllocElems<uint32_t>(n, device_id, stream) ||
                !d_any_null.Alloc(sizeof(uint32_t), device_id, stream)) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            RemapRowCodesKernel<<<std::max<uint32_t>(1u, GridBlocksFor(n)), kBlockThreads, 0,
                                  stream>>>(
                src_col->d_dict_codes, src_col->d_valid_bits, src_col->d_indexed_row_ids,
                src_col->d_dict_valid_bits, remap_ptr, m, n, d_new_codes.As<uint32_t>(),
                d_any_null.As<uint32_t>());
            uint32_t h_any_null = 0u;
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(&h_any_null, d_any_null.ptr, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            guard.dirty = false;
            dst_out->dtype = TENZZA_DTYPE_VARCHAR;
            dst_out->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
            dst_out->row_count = n;
            dst_out->byte_count = out_dict.byte_count;
            dst_out->d_data = out_dict.data.Release();
            dst_out->d_offs = static_cast<uint32_t *>(out_dict.offs.Release());
            dst_out->d_lens = static_cast<uint32_t *>(out_dict.lens.Release());
            dst_out->d_dict_codes = static_cast<const uint32_t *>(d_new_codes.Release());
            dst_out->dict_cardinality = out_dict.cardinality;
            dst_out->dict_is_canonical = 1u;
            dst_out->dict_is_sorted_lex =
                (already_unique && all_identity)
                    ? src_col->dict_is_sorted_lex
                    : ((out_dict.cardinality <= 1u) ? 1u : 0u);
            dst_out->has_nulls = (h_any_null != 0u) ? 1u : 0u;
            *owns_codes_out = 1u;
            return TENZZA_EXPR_OK;
        }

        // !canonicalize on VARCHAR_DICT_TRANSIENT
        StreamScopedDeviceBuf d_dict_vb_copy(device_id, stream);
        if (src_col->d_dict_valid_bits != nullptr) {
            const uint64_t vb_bytes = NumBitmaskWords(m) * sizeof(uint64_t);
            if (!d_dict_vb_copy.Alloc(vb_bytes, device_id, stream)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            if (HipFail(hipMemcpyAsync(d_dict_vb_copy.ptr, src_col->d_dict_valid_bits, vb_bytes,
                                       hipMemcpyDeviceToDevice, stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
        }
        if (can_share_codes) {
            if (HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            guard.dirty = false;
            dst_out->dtype = TENZZA_DTYPE_VARCHAR;
            dst_out->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
            dst_out->row_count = n;
            dst_out->byte_count = xform.byte_count;
            dst_out->d_data = xform.data.Release();
            dst_out->d_offs = static_cast<uint32_t *>(xform.offs.Release());
            dst_out->d_lens = static_cast<uint32_t *>(xform.lens.Release());
            dst_out->d_dict_codes = src_col->d_dict_codes;
            dst_out->d_valid_bits = src_col->d_valid_bits;
            dst_out->d_dict_valid_bits = static_cast<const uint64_t *>(d_dict_vb_copy.Release());
            dst_out->dict_cardinality = xform.cardinality;
            dst_out->dict_is_canonical = all_identity ? src_col->dict_is_canonical : 0u;
            dst_out->dict_is_sorted_lex = all_identity ? src_col->dict_is_sorted_lex : 0u;
            dst_out->has_nulls = (src_col->has_nulls != 0u || src_col->d_dict_valid_bits != nullptr)
                                     ? 1u
                                     : 0u;
            *owns_codes_out = 0u;
            return TENZZA_EXPR_OK;
        }

        StreamScopedDeviceBuf d_new_codes(device_id, stream);
        StreamScopedDeviceBuf d_any_null(device_id, stream);
        if (!d_new_codes.AllocElems<uint32_t>(n, device_id, stream) ||
            !d_any_null.Alloc(sizeof(uint32_t), device_id, stream)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        RemapRowCodesKernel<<<std::max<uint32_t>(1u, GridBlocksFor(n)), kBlockThreads, 0, stream>>>(
            src_col->d_dict_codes, src_col->d_valid_bits, src_col->d_indexed_row_ids,
            src_col->d_dict_valid_bits, nullptr, m, n, d_new_codes.As<uint32_t>(),
            d_any_null.As<uint32_t>());
        uint32_t h_any_null = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(&h_any_null, d_any_null.ptr, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        dst_out->dtype = TENZZA_DTYPE_VARCHAR;
        dst_out->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
        dst_out->row_count = n;
        dst_out->byte_count = xform.byte_count;
        dst_out->d_data = xform.data.Release();
        dst_out->d_offs = static_cast<uint32_t *>(xform.offs.Release());
        dst_out->d_lens = static_cast<uint32_t *>(xform.lens.Release());
        dst_out->d_dict_codes = static_cast<const uint32_t *>(d_new_codes.Release());
        dst_out->dict_cardinality = xform.cardinality;
        dst_out->dict_is_canonical = all_identity ? src_col->dict_is_canonical : 0u;
        dst_out->dict_is_sorted_lex = all_identity ? src_col->dict_is_sorted_lex : 0u;
        dst_out->has_nulls = (h_any_null != 0u) ? 1u : 0u;
        *owns_codes_out = 1u;
        return TENZZA_EXPR_OK;
    }

    // -----------------------------------------------------------------------
    // Case 2: Resident Global Dictionary (TENZZA_STORAGE_VARCHAR_DICT_REF)
    // -----------------------------------------------------------------------
    if (src_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        if (device_id != 0) return TENZZA_EXPR_ERR_UNSUPPORTED;
        const uint64_t ref_rows =
            (src_col->store_table_rows != 0ULL) ? src_col->store_table_rows : n;
        TenzzaColKey ck{src_col->store_table_hash, ref_rows, src_col->store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry || entry->layout != TENZZA_COL_VARCHAR_DICT || !entry->vdict ||
            !entry->vdict->d_row_codes) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
        const auto &vd = *entry->vdict;
        if (src_col->d_indexed_row_ids == nullptr && vd.total_rows < n) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        if (vd.num_unique == std::numeric_limits<uint32_t>::max()) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
        const uint32_t m = vd.num_unique + 1u; // entry 0 = "", entries 1..num_unique = strings
        if (num_ops == 1u && ops[0].op_kind == TENZZA_TDICT_OP_IDENTITY && ops[0].param0 > 0LL &&
            static_cast<uint64_t>(m) > static_cast<uint64_t>(ops[0].param0)) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }

        // Extract global dict into compact flat M-entry buffer, then apply op chain.
        OwnedDictBuf raw_dict(device_id, stream);
        raw_dict.cardinality = m;
        StreamScopedDeviceBuf d_raw_bytes_cnt(device_id, stream);
        if (!raw_dict.lens.AllocElems<uint32_t>(static_cast<uint64_t>(m) + 1ULL, device_id, stream) ||
            !raw_dict.offs.AllocElems<uint32_t>(static_cast<uint64_t>(m) + 1ULL, device_id, stream) ||
            !d_raw_bytes_cnt.Alloc(sizeof(U64), device_id, stream) ||
            HipFail(hipMemsetAsync(d_raw_bytes_cnt.ptr, 0, sizeof(U64), stream))) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        const uint32_t grid_m = std::max<uint32_t>(1u, GridBlocksFor(m));
        MeasureGlobalDictEntriesKernel<<<grid_m, kBlockThreads, 0, stream>>>(
            vd.d_dict_len, m, raw_dict.lens.As<uint32_t>(), d_raw_bytes_cnt.As<U64>());
        U64 h_raw_bytes = 0ULL;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(&h_raw_bytes, d_raw_bytes_cnt.ptr, sizeof(U64),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if (h_raw_bytes > static_cast<U64>(std::numeric_limits<uint32_t>::max())) {
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        const int32_t rsc = RunExclusiveSumU32(raw_dict.lens.As<uint32_t>(),
                                               raw_dict.offs.As<uint32_t>(),
                                               static_cast<size_t>(m) + 1u, device_id, stream);
        if (rsc != TENZZA_EXPR_OK) return rsc;
        raw_dict.byte_count = static_cast<uint64_t>(h_raw_bytes);
        if (raw_dict.byte_count > 0ULL) {
            if (!raw_dict.data.Alloc(raw_dict.byte_count, device_id, stream)) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            CopyGlobalDictEntriesKernel<<<grid_m, kBlockThreads, 0, stream>>>(
                vd.d_dict_bytes, vd.d_dict_off, vd.d_dict_len, m, raw_dict.offs.As<uint32_t>(),
                raw_dict.data.As<uint8_t>());
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
        }

        OwnedDictBuf xform(device_id, stream);
        if (all_identity) {
            xform = std::move(raw_dict);
        } else {
            const int32_t trc = ApplyOpChainToDict(
                raw_dict.data.As<uint8_t>(), raw_dict.offs.As<uint32_t>(),
                raw_dict.lens.As<uint32_t>(), nullptr, m, ops, num_ops, device_id, stream, xform);
            if (trc != TENZZA_EXPR_OK) return trc;
            raw_dict = OwnedDictBuf(device_id, stream);
        }

        const bool can_share_codes =
            (src_col->d_valid_bits == nullptr) && (src_col->d_indexed_row_ids == nullptr);

        OwnedDictBuf canon(device_id, stream);
        StreamScopedDeviceBuf old_to_new(device_id, stream);
        bool use_canon_buf = false;
        uint8_t out_is_canon = all_identity ? 1u : 0u;
        if (canonicalize != 0u && !all_identity) {
            bool already_unique = false;
            const int32_t crc = CanonicalizeDictEntries(
                xform.data.As<uint8_t>(), xform.offs.As<uint32_t>(), xform.lens.As<uint32_t>(),
                nullptr, m, /*allow_already_unique_shortcut=*/true, device_id, stream, canon,
                old_to_new, already_unique);
            if (crc != TENZZA_EXPR_OK) return crc;
            use_canon_buf = !already_unique;
            out_is_canon = 1u;
        }
        OwnedDictBuf &out_dict = use_canon_buf ? canon : xform;

        // Skip RemapRowCodesKernel whenever codes require no remapping and no validity/gather
        // folding; copy resident store row_codes into a caller-owned slab buffer while `entry` is
        // pinned so downstream ops are 100% immune to Store LRU eviction (zero UAF / double-free).
        if (!use_canon_buf && can_share_codes) {
            StreamScopedDeviceBuf d_owned_codes(device_id, stream);
            if (!d_owned_codes.AllocElems<uint32_t>(n, device_id, stream)) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemcpyAsync(d_owned_codes.ptr, vd.d_row_codes,
                                       static_cast<size_t>(n) * sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            guard.dirty = false;
            dst_out->dtype = TENZZA_DTYPE_VARCHAR;
            dst_out->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
            dst_out->row_count = n;
            dst_out->byte_count = out_dict.byte_count;
            dst_out->d_data = out_dict.data.Release();
            dst_out->d_offs = static_cast<uint32_t *>(out_dict.offs.Release());
            dst_out->d_lens = static_cast<uint32_t *>(out_dict.lens.Release());
            dst_out->d_dict_codes = static_cast<const uint32_t *>(d_owned_codes.Release());
            dst_out->dict_cardinality = out_dict.cardinality;
            dst_out->dict_is_canonical = out_is_canon;
            dst_out->dict_is_sorted_lex = (out_is_canon != 0u && out_dict.cardinality <= 1u) ? 1u : 0u;
            dst_out->has_nulls = (vd.null_rows > 0ULL || src_col->has_nulls != 0u) ? 1u : 0u;
            *owns_codes_out = 1u;
            return TENZZA_EXPR_OK;
        }

        StreamScopedDeviceBuf d_new_codes(device_id, stream);
        StreamScopedDeviceBuf d_any_null(device_id, stream);
        if (!d_new_codes.AllocElems<uint32_t>(n, device_id, stream) ||
            !d_any_null.Alloc(sizeof(uint32_t), device_id, stream) ||
            HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        const uint32_t *remap_ptr = use_canon_buf ? old_to_new.As<uint32_t>() : nullptr;
        RemapRowCodesKernel<<<std::max<uint32_t>(1u, GridBlocksFor(n)), kBlockThreads, 0, stream>>>(
            vd.d_row_codes, src_col->d_valid_bits, src_col->d_indexed_row_ids, nullptr, remap_ptr,
            m, n, d_new_codes.As<uint32_t>(), d_any_null.As<uint32_t>());
        uint32_t h_any_null = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(&h_any_null, d_any_null.ptr, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        dst_out->dtype = TENZZA_DTYPE_VARCHAR;
        dst_out->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
        dst_out->row_count = n;
        dst_out->byte_count = out_dict.byte_count;
        dst_out->d_data = out_dict.data.Release();
        dst_out->d_offs = static_cast<uint32_t *>(out_dict.offs.Release());
        dst_out->d_lens = static_cast<uint32_t *>(out_dict.lens.Release());
        dst_out->d_dict_codes = static_cast<const uint32_t *>(d_new_codes.Release());
        dst_out->dict_cardinality = out_dict.cardinality;
        dst_out->dict_is_canonical = out_is_canon;
        dst_out->dict_is_sorted_lex = (out_is_canon != 0u && out_dict.cardinality <= 1u) ? 1u : 0u;
        dst_out->has_nulls = (h_any_null != 0u) ? 1u : 0u;
        *owns_codes_out = 1u;
        return TENZZA_EXPR_OK;
    }

    // -----------------------------------------------------------------------
    // Case 3: Resident Multi-Segment LOCAL_DICT (TENZZA_STORAGE_VARCHAR_NATIVE_REF)
    // DOUBLE-WIN: Transform + Canonicalize M dictionary entries FIRST, then write
    // final canonical codes in ONE single GPU pass over N rows!
    // -----------------------------------------------------------------------
    if (src_col->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
        if (device_id != 0) return TENZZA_EXPR_ERR_UNSUPPORTED;
        const uint64_t ref_rows =
            (src_col->store_table_rows != 0ULL) ? src_col->store_table_rows : n;
        TenzzaColKey ck{src_col->store_table_hash, ref_rows, src_col->store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry || entry->layout != TENZZA_COL_VARCHAR_NATIVE_COMP || !entry->vnative) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
        const auto &vn = *entry->vnative;
        if (vn.num_segs == 0u || vn.h_segs.size() != vn.num_segs || !vn.d_segs) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
        if (src_col->d_indexed_row_ids == nullptr && vn.total_rows < n) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }

        const bool is_single_df = tenzza::storage::IsSingleSegDictFsst(vn);
        const bool single_df_ident = is_single_df && all_identity;
        const bool dict_case = num_ops == 1u && (ops[0].op_kind == TENZZA_TDICT_OP_LOWER_ASCII ||
                                                 ops[0].op_kind == TENZZA_TDICT_OP_UPPER_ASCII);
        const uint64_t eff_max_entries =
            (single_df_ident || dict_case) ? 33554432ULL : static_cast<uint64_t>(kMaxLocalDictEntries);
        std::vector<uint32_t> h_seg_prefix(static_cast<size_t>(vn.num_segs) + 1u, 0u);
        uint64_t total_m = 0ULL;
        for (uint32_t s = 0u; s < vn.num_segs; ++s) {
            const auto &seg = vn.h_segs[s];
            h_seg_prefix[s] = static_cast<uint32_t>(total_m);
            if (seg.valid_kind == TENZZA_VALID_ALL_NULL) {
                continue;
            }
            const bool seg_dict_ok =
                tenzza::storage::IsDecodableDictSeg(seg, vn.d_fsst_syms, vn.d_fsst_slens);
            if (!seg_dict_ok || seg.num_entries == 0u) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            const uint32_t valid_ents = (seg.num_entries > 1u) ? (seg.num_entries - 1u) : 0u;
            total_m += static_cast<uint64_t>(valid_ents);
            if (total_m > eff_max_entries) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
        }
        h_seg_prefix[vn.num_segs] = static_cast<uint32_t>(total_m);
        const uint64_t card_cap = std::min<uint64_t>(
            std::max<uint64_t>(n / 2ULL, 65536ULL), eff_max_entries);
        if (total_m > card_cap) return TENZZA_EXPR_ERR_UNSUPPORTED;

        const uint32_t m = static_cast<uint32_t>(total_m);
        if (m == 0u) {
            StreamScopedDeviceBuf d_codes(device_id, stream);
            StreamScopedDeviceBuf d_offs(device_id, stream);
            if (!d_codes.AllocElems<uint32_t>(n, device_id, stream) ||
                !d_offs.AllocElems<uint32_t>(1u, device_id, stream) ||
                HipFail(hipMemsetAsync(d_codes.ptr, 0xFF,
                                       static_cast<size_t>(n) * sizeof(uint32_t), stream)) ||
                HipFail(hipMemsetAsync(d_offs.ptr, 0, sizeof(uint32_t), stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            guard.dirty = false;
            dst_out->dtype = TENZZA_DTYPE_VARCHAR;
            dst_out->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
            dst_out->row_count = n;
            dst_out->d_offs = static_cast<uint32_t *>(d_offs.Release());
            dst_out->d_dict_codes = static_cast<const uint32_t *>(d_codes.Release());
            dst_out->dict_cardinality = 0u;
            dst_out->dict_is_canonical = 1u;
            dst_out->dict_is_sorted_lex = 1u;
            dst_out->has_nulls = 1u;
            *owns_codes_out = 1u;
            return TENZZA_EXPR_OK;
        }

        StreamScopedDeviceBuf d_seg_prefix(device_id, stream);
        if (!d_seg_prefix.AllocElems<uint32_t>(h_seg_prefix.size(), device_id, stream) ||
            HipFail(hipMemcpyAsync(d_seg_prefix.ptr, h_seg_prefix.data(),
                                   h_seg_prefix.size() * sizeof(uint32_t), hipMemcpyHostToDevice,
                                   stream))) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }

        // Step 1: Extract M raw LOCAL_DICT strings ONCE.
        const auto vn_view = tenzza::storage::internal::MakeVNativeColView(vn);
        OwnedDictBuf raw_dict(device_id, stream);
        raw_dict.cardinality = m;
        StreamScopedDeviceBuf d_raw_bytes_cnt(device_id, stream);
        U64 meta[2]{};
        if (!raw_dict.lens.AllocElems<uint32_t>(static_cast<uint64_t>(m) + 1ULL, device_id, stream) ||
            !raw_dict.offs.AllocElems<uint32_t>(static_cast<uint64_t>(m) + 1ULL, device_id, stream) ||
            !d_raw_bytes_cnt.Alloc(sizeof(meta), device_id, stream) ||
            HipFail(hipMemsetAsync(d_raw_bytes_cnt.ptr, 0, sizeof(meta), stream))) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        const uint32_t grid_m = std::max<uint32_t>(1u, GridBlocksFor(m));
        auto launch_case = [&](uint8_t *data) {
            tenzza::string::ucase::LaunchDictCase(vn_view, d_seg_prefix.As<uint32_t>(), m,
                ops[0].op_kind == TENZZA_TDICT_OP_UPPER_ASCII, raw_dict.lens.As<uint32_t>(),
                d_raw_bytes_cnt.As<U64>(), raw_dict.offs.As<uint32_t>(), data, stream);
        };
        if (dict_case) launch_case(nullptr);
        else MeasureLocalDictEntriesKernel<<<grid_m, kBlockThreads, 0, stream>>>(
                vn_view, d_seg_prefix.As<uint32_t>(), vn.num_segs, m, raw_dict.lens.As<uint32_t>(),
                d_raw_bytes_cnt.As<U64>());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(meta, d_raw_bytes_cnt.ptr, sizeof(meta),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if (dict_case && tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        if (meta[1]) return TENZZA_EXPR_ERR_UNSUPPORTED;
        const U64 h_raw_bytes = meta[0];
        if (h_raw_bytes > static_cast<U64>(std::numeric_limits<uint32_t>::max())) {
            if (dict_case) return TENZZA_EXPR_ERR_UNSUPPORTED;
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        if (dict_case || (single_df_ident && m > kMaxLocalDictEntries)) {
            size_t free_b = 0u, total_b = 0u;
            uint64_t eff_free = 0ULL;
            if (!HipFail(hipMemGetInfo(&free_b, &total_b))) {
                eff_free = static_cast<uint64_t>(free_b) + tenzza_pool_idle_bytes(device_id);
            }
            TenzzaMemoryArbitratorStats mst{};
            if (tenzza_mem_arbitrator_stats(device_id, &mst) == TENZZA_PRIM_OK &&
                mst.effective_budget_bytes > 0ULL) {
                const uint64_t used_b =
                    mst.store_live_bytes + mst.query_live_bytes + mst.scratch_live_bytes;
                const uint64_t arb_rem = (mst.effective_budget_bytes > used_b)
                                             ? (mst.effective_budget_bytes - used_b)
                                             : 0ULL;
                eff_free = (eff_free > 0ULL) ? std::min<uint64_t>(eff_free, arb_rem) : arb_rem;
            }
            const uint64_t canon_bytes = dict_case && canonicalize ? h_raw_bytes + 80ULL * m : 0ULL;
            const uint64_t need_b = h_raw_bytes + n * sizeof(uint32_t) + canon_bytes + (64ULL << 20);
            if ((!dict_case && h_raw_bytes > (2048ULL << 20)) || eff_free == 0ULL ||
                need_b > (dict_case ? eff_free : eff_free / 2ULL)) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
        }
        const int32_t rsc = RunExclusiveSumU32(raw_dict.lens.As<uint32_t>(),
                                               raw_dict.offs.As<uint32_t>(),
                                               static_cast<size_t>(m) + 1u, device_id, stream);
        if (rsc != TENZZA_EXPR_OK) return rsc;
        raw_dict.byte_count = static_cast<uint64_t>(h_raw_bytes);
        if (raw_dict.byte_count > 0ULL) {
            if (!raw_dict.data.Alloc(raw_dict.byte_count, device_id, stream)) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            if (dict_case) launch_case(raw_dict.data.As<uint8_t>());
            else CopyLocalDictEntriesKernel<<<grid_m, kBlockThreads, 0, stream>>>(
                vn_view, d_seg_prefix.As<uint32_t>(), vn.num_segs, m, raw_dict.offs.As<uint32_t>(),
                raw_dict.data.As<uint8_t>());
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
        }

        // Step 2: Transform M dictionary entries ONCE (skip on identity).
        OwnedDictBuf final_dict(device_id, stream);
        if (dict_case && tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        if (all_identity || dict_case) {
            final_dict = std::move(raw_dict);
        } else {
            const int32_t trc = ApplyOpChainToDict(
                raw_dict.data.As<uint8_t>(), raw_dict.offs.As<uint32_t>(),
                raw_dict.lens.As<uint32_t>(), nullptr, m, ops, num_ops, device_id, stream,
                final_dict);
            if (trc != TENZZA_EXPR_OK) return trc;
            raw_dict = OwnedDictBuf(device_id, stream);
        }

        // Step 3: If canonicalize != 0, deduplicate M entries FIRST to get tiny old_to_new[M]
        // (single-segment DICT_FSST identity codes are already globally unique -> zero sort!).
        StreamScopedDeviceBuf old_to_new(device_id, stream);
        uint8_t is_canon = single_df_ident ? 1u : 0u;
        if (canonicalize != 0u && !single_df_ident) {
            OwnedDictBuf canon(device_id, stream);
            bool already_unique = false;
            const int32_t crc = CanonicalizeDictEntries(
                final_dict.data.As<uint8_t>(), final_dict.offs.As<uint32_t>(),
                final_dict.lens.As<uint32_t>(), nullptr, m, /*allow_already_unique_shortcut=*/true,
                device_id, stream, canon, old_to_new, already_unique);
            if (crc != TENZZA_EXPR_OK) return crc;
            if (!already_unique) final_dict = std::move(canon);
            is_canon = 1u;
        }

        // Step 4: ONE single GPU pass over N rows directly writing canonical codes!
        StreamScopedDeviceBuf d_codes(device_id, stream);
        StreamScopedDeviceBuf d_any_null(device_id, stream);
        if (!d_codes.AllocElems<uint32_t>(n, device_id, stream) ||
            !d_any_null.Alloc(sizeof(uint32_t), device_id, stream) ||
            HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
        const uint32_t sm_grid = std::clamp<uint32_t>(prof.multiprocessor_count * 16u, 128u, 4096u);
        const uint32_t row_grid = std::min<uint32_t>(std::max<uint32_t>(1u, GridBlocksFor(n)), sm_grid);
        BuildLocalDictRowCodesKernel<<<row_grid, kBlockThreads, 0, stream>>>(
            vn_view, d_seg_prefix.As<uint32_t>(), old_to_new.As<uint32_t>(), src_col->d_valid_bits,
            src_col->d_indexed_row_ids, n, d_codes.As<uint32_t>(), d_any_null.As<uint32_t>());
        uint32_t h_any_null = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(&h_any_null, d_any_null.ptr, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        dst_out->dtype = TENZZA_DTYPE_VARCHAR;
        dst_out->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
        dst_out->row_count = n;
        dst_out->byte_count = final_dict.byte_count;
        dst_out->d_data = final_dict.data.Release();
        dst_out->d_offs = static_cast<uint32_t *>(final_dict.offs.Release());
        dst_out->d_lens = static_cast<uint32_t *>(final_dict.lens.Release());
        dst_out->d_dict_codes = static_cast<const uint32_t *>(d_codes.Release());
        dst_out->dict_cardinality = final_dict.cardinality;
        dst_out->dict_is_canonical = is_canon;
        dst_out->dict_is_sorted_lex = (is_canon != 0u && final_dict.cardinality <= 1u) ? 1u : 0u;
        dst_out->has_nulls = (h_any_null != 0u) ? 1u : 0u;
        *owns_codes_out = 1u;
        return TENZZA_EXPR_OK;
    }

    return TENZZA_EXPR_ERR_UNSUPPORTED;
}

int32_t tenzza_dict_canonicalize(const TenzzaColumnView *src_dict, TenzzaColumnView *dst_canon_out,
                                 int32_t device_id) {
    using namespace tenzza::expr::transient_dict;
    if (!src_dict || !dst_canon_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    *dst_canon_out = TenzzaColumnView{};
    if (src_dict->dtype != TENZZA_DTYPE_VARCHAR ||
        src_dict->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_EXPR_OK) return drc;

    const uint64_t n = src_dict->row_count;
    if (n == 0ULL) {
        dst_canon_out->dtype = TENZZA_DTYPE_VARCHAR;
        dst_canon_out->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
        dst_canon_out->row_count = 0ULL;
        dst_canon_out->dict_cardinality = 0u;
        dst_canon_out->dict_is_canonical = 1u;
        dst_canon_out->dict_is_sorted_lex = 1u;
        return TENZZA_EXPR_OK;
    }
    if (!src_dict->d_dict_codes) return TENZZA_EXPR_ERR_INVALID_ARG;
    const uint32_t m = src_dict->dict_cardinality;
    if (m > 0u && (!src_dict->d_offs || (src_dict->byte_count > 0ULL && !src_dict->d_data))) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    guard.dirty = true;

    OwnedDictBuf canon(device_id, stream);
    StreamScopedDeviceBuf old_to_new(device_id, stream);
    bool dummy_unique = false;
    const int32_t crc = CanonicalizeDictEntries(
        static_cast<const uint8_t *>(src_dict->d_data), src_dict->d_offs, src_dict->d_lens,
        src_dict->d_dict_valid_bits, m, /*allow_already_unique_shortcut=*/false, device_id, stream,
        canon, old_to_new, dummy_unique);
    if (crc != TENZZA_EXPR_OK) return crc;

    StreamScopedDeviceBuf d_new_codes(device_id, stream);
    StreamScopedDeviceBuf d_any_null(device_id, stream);
    if (!d_new_codes.AllocElems<uint32_t>(n, device_id, stream) ||
        !d_any_null.Alloc(sizeof(uint32_t), device_id, stream) ||
        HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    RemapRowCodesKernel<<<std::max<uint32_t>(1u, GridBlocksFor(n)), kBlockThreads, 0, stream>>>(
        src_dict->d_dict_codes, src_dict->d_valid_bits, src_dict->d_indexed_row_ids,
        src_dict->d_dict_valid_bits, old_to_new.As<uint32_t>(), m, n, d_new_codes.As<uint32_t>(),
        d_any_null.As<uint32_t>());
    uint32_t h_any_null = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_any_null, d_any_null.ptr, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    guard.dirty = false;
    dst_canon_out->dtype = TENZZA_DTYPE_VARCHAR;
    dst_canon_out->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    dst_canon_out->row_count = n;
    dst_canon_out->byte_count = canon.byte_count;
    dst_canon_out->d_data = canon.data.Release();
    dst_canon_out->d_offs = static_cast<uint32_t *>(canon.offs.Release());
    dst_canon_out->d_lens = static_cast<uint32_t *>(canon.lens.Release());
    dst_canon_out->d_dict_codes = static_cast<const uint32_t *>(d_new_codes.Release());
    dst_canon_out->dict_cardinality = canon.cardinality;
    dst_canon_out->dict_is_canonical = 1u;
    dst_canon_out->dict_is_sorted_lex = (canon.cardinality <= 1u) ? 1u : 0u;
    dst_canon_out->has_nulls = (h_any_null != 0u) ? 1u : 0u;
    return TENZZA_EXPR_OK;
}

int32_t tenzza_dict_materialize_flat(const TenzzaColumnView *src_dict,
                                     TenzzaColumnView *dst_flat_out, int32_t device_id) {
    using namespace tenzza::expr::transient_dict;
    if (!src_dict || !dst_flat_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    *dst_flat_out = TenzzaColumnView{};
    if (src_dict->dtype != TENZZA_DTYPE_VARCHAR ||
        src_dict->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_EXPR_OK) return drc;

    const uint64_t n = src_dict->row_count;
    if (n == 0ULL) {
        dst_flat_out->dtype = TENZZA_DTYPE_VARCHAR;
        dst_flat_out->storage_kind = TENZZA_STORAGE_FLAT;
        dst_flat_out->row_count = 0ULL;
        return TENZZA_EXPR_OK;
    }
    if (!src_dict->d_dict_codes) return TENZZA_EXPR_ERR_INVALID_ARG;
    const uint32_t m = src_dict->dict_cardinality;
    if (m > 0u && (!src_dict->d_offs || (src_dict->byte_count > 0ULL && !src_dict->d_data))) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    guard.dirty = true;

    StreamScopedDeviceBuf d_offs(device_id, stream);
    StreamScopedDeviceBuf d_lens(device_id, stream);
    StreamScopedDeviceBuf d_valid(device_id, stream);
    StreamScopedDeviceBuf d_meta(device_id, stream);
    if (!d_offs.AllocElems<uint32_t>(n + 1ULL, device_id, stream) ||
        !d_lens.AllocElems<uint32_t>(n + 1ULL, device_id, stream) ||
        !d_valid.AllocElems<uint64_t>(NumBitmaskWords(n), device_id, stream) ||
        !d_meta.Alloc(sizeof(U64) + sizeof(uint32_t) * 2u, device_id, stream) ||
        HipFail(hipMemsetAsync(d_meta.ptr, 0, sizeof(U64) + sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    auto *d_total_bytes = d_meta.As<U64>();
    auto *d_any_null = reinterpret_cast<uint32_t *>(d_total_bytes + 1);

    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(n));
    MeasureFlatFromDictKernel<<<grid, kBlockThreads, 0, stream>>>(
        src_dict->d_dict_codes, src_dict->d_offs, src_dict->d_lens, src_dict->d_dict_valid_bits,
        src_dict->d_valid_bits, src_dict->d_indexed_row_ids, m, n, d_lens.As<uint32_t>(),
        d_valid.As<uint64_t>(), d_total_bytes, d_any_null);
    struct {
        U64 total_bytes;
        uint32_t any_null;
        uint32_t pad;
    } h_meta{0ULL, 0u, 0u};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_meta, d_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (h_meta.total_bytes > static_cast<U64>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }

    const int32_t scan_rc = RunExclusiveSumU32(d_lens.As<uint32_t>(), d_offs.As<uint32_t>(),
                                               static_cast<size_t>(n) + 1u, device_id, stream);
    if (scan_rc != TENZZA_EXPR_OK) return scan_rc;

    StreamScopedDeviceBuf d_data(device_id, stream);
    if (h_meta.total_bytes > 0ULL) {
        if (!d_data.Alloc(static_cast<uint64_t>(h_meta.total_bytes), device_id, stream)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        CopyFlatFromDictKernel<<<grid, kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(src_dict->d_data), src_dict->d_offs,
            src_dict->d_dict_codes, src_dict->d_indexed_row_ids, d_offs.As<uint32_t>(),
            d_lens.As<uint32_t>(), n, d_data.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
    }

    guard.dirty = false;
    dst_flat_out->dtype = TENZZA_DTYPE_VARCHAR;
    dst_flat_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_flat_out->row_count = n;
    dst_flat_out->byte_count = static_cast<uint64_t>(h_meta.total_bytes);
    dst_flat_out->d_data = d_data.Release();
    dst_flat_out->d_offs = static_cast<uint32_t *>(d_offs.Release());
    dst_flat_out->d_lens = static_cast<uint32_t *>(d_lens.Release());
    if (h_meta.any_null != 0u) {
        dst_flat_out->d_valid_bits = static_cast<uint64_t *>(d_valid.Release());
        dst_flat_out->has_nulls = 1u;
    } else {
        dst_flat_out->d_valid_bits = nullptr;
        dst_flat_out->has_nulls = 0u;
    }
    return TENZZA_EXPR_OK;
}

} // extern "C"
