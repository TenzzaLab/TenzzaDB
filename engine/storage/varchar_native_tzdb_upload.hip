// SPDX-License-Identifier: Apache-2.0
// Direct & double-buffered streaming .tzdb VARCHAR GPU-compressed ingestion
// into TENZZA_COL_VARCHAR_NATIVE_COMP.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#include "storage/varchar_native_internal.hpp"
#include "storage/varchar_localdict_fsst.hpp"
#include "runtime/prim_compat.hpp"

namespace tenzza::storage::internal {
namespace {
using namespace vnative_detail;

// Portable Wave32 (CUDA / RDNA) + Wave64 (CDNA) subgroup reduction primitive.
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
template <class T>
__device__ __forceinline__ T VNativeSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down(val, delta);
}
#else
template <class T>
__device__ __forceinline__ T VNativeSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down_sync(0xFFFFFFFFu, val, delta);
}
#endif

__device__ __forceinline__ uint64_t VNativeBlockReduceSum256U64(uint64_t val) {
    __shared__ uint64_t s_wave_sums[8];
    const unsigned tx = threadIdx.x;
    const unsigned ws = static_cast<unsigned>(warpSize);
    const unsigned lane = tx & (ws - 1u);
    const unsigned wid = tx / ws;
    const unsigned nwaves = 256u / ws;
    for (unsigned off = ws >> 1; off > 0u; off >>= 1) {
        val += VNativeSubgroupShflDown(val, off);
    }
    if (lane == 0u) s_wave_sums[wid] = val;
    __syncthreads();
    uint64_t total = 0ULL;
    if (tx == 0u) {
        for (unsigned w = 0u; w < nwaves; ++w) total += s_wave_sums[w];
    }
    return total;
}

__global__ void SumTzdbVarcharNullEmptyKernel(const VarcharNativeSegDesc *__restrict__ d_segs,
                                              const uint8_t *__restrict__ d_is_raw,
                                              uint32_t num_segs,
                                              const uint32_t *__restrict__ d_idx,
                                              const uint32_t *__restrict__ d_local_weights,
                                              uint64_t *__restrict__ d_stats) {
    const uint32_t tx = threadIdx.x;
    uint64_t loc_empty = 0ULL;
    uint64_t loc_null = 0ULL;

    for (uint32_t s = blockIdx.x; s < num_segs; s += gridDim.x) {
        const VarcharNativeSegDesc seg = d_segs[s];
        if (seg.num_entries == 0u) continue;
        const uint32_t *w = d_local_weights + seg.weights_off;
        if (d_is_raw[s] != 0u) {
            const uint32_t *idx_buf = d_idx + seg.idx_off;
            if (tx == 0u) {
                loc_null += static_cast<uint64_t>(w[0]);
            }
            for (uint32_t e = 1u + tx; e < seg.num_entries; e += 256u) {
                if (idx_buf[e] == idx_buf[e - 1u]) {
                    loc_empty += static_cast<uint64_t>(w[e]);
                }
            }
        } else if (tx == 0u) {
            loc_null += static_cast<uint64_t>(w[0]);
            if (seg.empty_code != 0xFFFFFFFFu && seg.empty_code > 0u &&
                seg.empty_code < seg.num_entries) {
                loc_empty += static_cast<uint64_t>(w[seg.empty_code]);
            }
        }
    }

    const uint64_t b_empty = VNativeBlockReduceSum256U64(loc_empty);
    __syncthreads();
    const uint64_t b_null = VNativeBlockReduceSum256U64(loc_null);
    if (tx == 0u) {
        if (b_empty != 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[0]), static_cast<U64>(b_empty));
        }
        if (b_null != 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[1]), static_cast<U64>(b_null));
        }
    }
}

__global__ void WarmupVarcharNativeNoopKernel() {}

static inline uint8_t ComputeVNativeCodeBitWidth(uint32_t dict_entries) {
    if (dict_entries <= 1u) return 0u;
    const uint32_t max_code = dict_entries - 1u;
    uint8_t bw = 1u;
    while (bw < 32u && (max_code >> bw) != 0u) ++bw;
    return bw;
}

__device__ __forceinline__ uint32_t CompactFindSegByEid(const uint32_t *__restrict__ d_seg_prefix,
                                                        uint32_t num_segs, uint32_t eid) {
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_seg_prefix[mid] <= eid) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ uint32_t CompactFindSegByRow(const VarcharNativeSegDesc *__restrict__ d_segs,
                                                        uint32_t num_segs, uint64_t row) {
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_segs[mid].row_start <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ uint64_t CompactHashBytes64(const uint8_t *p, uint32_t len) {
    uint64_t h = 0xCBF29CE484222325ULL ^ (static_cast<uint64_t>(len) * 0x9E3779B97F4A7C15ULL);
    uint32_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0ULL;
        __builtin_memcpy(&w, p + i, 8u);
        h ^= w;
        h *= 0x100000001B3ULL;
        h ^= (h >> 33u);
        i += 8u;
    }
    while (i < len) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
        ++i;
    }
    h ^= (h >> 33u);
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= (h >> 33u);
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= (h >> 33u);
    return h;
}

__device__ __forceinline__ bool CompactBytesEqual(const uint8_t *a, const uint8_t *b, uint32_t len) {
    uint32_t i = 0u;
    while (i + 8u <= len) {
        uint64_t wa = 0ULL, wb = 0ULL;
        __builtin_memcpy(&wa, a + i, 8u);
        __builtin_memcpy(&wb, b + i, 8u);
        if (wa != wb) return false;
        i += 8u;
    }
    while (i < len) {
        if (a[i] != b[i]) return false;
        ++i;
    }
    return true;
}

__device__ __forceinline__ void CompactCopyBytes(uint8_t *dst, const uint8_t *src, uint32_t len) {
    uint32_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0ULL;
        __builtin_memcpy(&w, src + i, 8u);
        __builtin_memcpy(dst + i, &w, 8u);
        i += 8u;
    }
    while (i < len) {
        dst[i] = src[i];
        ++i;
    }
}

__global__ void CompactLocalDictDedupKernel(
    const VarcharNativeSegDesc *__restrict__ d_segs, const uint32_t *__restrict__ d_seg_prefix,
    uint32_t num_segs, const uint32_t *__restrict__ d_idx, const uint8_t *__restrict__ d_bytes,
    const uint32_t *__restrict__ d_local_weights, uint32_t total_entries,
    uint32_t *__restrict__ d_ht, uint32_t ht_mask, uint32_t max_probe,
    uint32_t *__restrict__ d_eid_to_winner, uint32_t *__restrict__ d_flags,
    uint64_t *__restrict__ d_stats) {
    uint32_t loc_ovf = 0u;
    uint32_t loc_has_empty = 0u;
    uint64_t loc_null_w = 0ULL;
    uint64_t loc_empty_w = 0ULL;
    uint64_t loc_uniq_cnt = 0ULL;
    uint64_t loc_uniq_bytes = 0ULL;

    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t eid = blockIdx.x * 256u + threadIdx.x; eid < total_entries; eid += stride) {
        const uint32_t seg_idx = CompactFindSegByEid(d_seg_prefix, num_segs, eid);
        const uint32_t code = eid - d_seg_prefix[seg_idx];
        const VarcharNativeSegDesc seg = d_segs[seg_idx];
        const uint32_t w = d_local_weights[eid];
        if (seg.valid_kind == TENZZA_VALID_ALL_NULL || code == 0u) {
            d_eid_to_winner[eid] = 0xFFFFFFFFu;
            loc_null_w += static_cast<uint64_t>(w);
            continue;
        }
        if (w == 0u) {
            d_eid_to_winner[eid] = 0xFFFFFFFFu;
            continue;
        }
        const auto sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
            code, seg.num_entries, seg.empty_code, seg.bytes_len, d_idx + seg.idx_off,
            d_bytes + seg.bytes_off);
        if (sp.is_null != 0u) {
            d_eid_to_winner[eid] = 0xFFFFFFFFu;
            loc_null_w += static_cast<uint64_t>(w);
            continue;
        }
        if (sp.len == 0u || sp.ptr == nullptr) {
            d_eid_to_winner[eid] = 0xFFFFFFFEu;
            loc_has_empty = 1u;
            loc_empty_w += static_cast<uint64_t>(w);
            continue;
        }

        const uint64_t h = CompactHashBytes64(sp.ptr, sp.len);
        uint32_t pos = static_cast<uint32_t>(h & static_cast<uint64_t>(ht_mask));
        uint32_t winner = 0xFFFFFFFFu;
        for (uint32_t step = 0u; step < max_probe; ++step) {
            const uint32_t cur = atomicCAS(&d_ht[pos], 0xFFFFFFFFu, eid);
            if (cur == 0xFFFFFFFFu) {
                winner = eid;
                loc_uniq_cnt += 1ULL;
                loc_uniq_bytes += static_cast<uint64_t>(sp.len);
                break;
            }
            const uint32_t cseg_idx = CompactFindSegByEid(d_seg_prefix, num_segs, cur);
            const uint32_t ccode = cur - d_seg_prefix[cseg_idx];
            const VarcharNativeSegDesc cseg = d_segs[cseg_idx];
            const auto csp = tenzza::tl::VarcharNativeReadLocalDictEntry(
                ccode, cseg.num_entries, cseg.empty_code, cseg.bytes_len, d_idx + cseg.idx_off,
                d_bytes + cseg.bytes_off);
            if (csp.is_null == 0u && csp.len == sp.len && csp.ptr != nullptr &&
                CompactBytesEqual(sp.ptr, csp.ptr, sp.len)) {
                winner = cur;
                break;
            }
            pos = (pos + 1u) & ht_mask;
        }
        if (winner == 0xFFFFFFFFu) loc_ovf = 1u;
        d_eid_to_winner[eid] = winner;
    }

    const uint64_t b_null = VNativeBlockReduceSum256U64(loc_null_w);
    __syncthreads();
    const uint64_t b_empty = VNativeBlockReduceSum256U64(loc_empty_w);
    __syncthreads();
    const uint64_t b_ucnt = VNativeBlockReduceSum256U64(loc_uniq_cnt);
    __syncthreads();
    const uint64_t b_ubytes = VNativeBlockReduceSum256U64(loc_uniq_bytes);
    if (threadIdx.x == 0u) {
        if (b_null != 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[0]), static_cast<U64>(b_null));
        }
        if (b_empty != 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[1]), static_cast<U64>(b_empty));
        }
        if (b_ucnt != 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[2]), static_cast<U64>(b_ucnt));
        }
        if (b_ubytes != 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[3]), static_cast<U64>(b_ubytes));
        }
    }
    if (loc_ovf != 0u) atomicOr(&d_flags[0], 1u);
    if (loc_has_empty != 0u) atomicOr(&d_flags[1], 1u);
}

__global__ void CompactAssignCodesKernel(
    const VarcharNativeSegDesc *__restrict__ d_segs, const uint32_t *__restrict__ d_seg_prefix,
    uint32_t num_segs, const uint32_t *__restrict__ d_idx,
    const uint32_t *__restrict__ d_eid_to_winner, uint32_t total_entries,
    uint32_t *__restrict__ d_counter, uint32_t *__restrict__ d_eid_to_new_code,
    uint32_t *__restrict__ d_winner_old_eid, uint32_t *__restrict__ d_new_len) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t eid = blockIdx.x * 256u + threadIdx.x; eid < total_entries; eid += stride) {
        if (d_eid_to_winner[eid] != eid) continue;
        const uint32_t nc = atomicAdd(d_counter, 1u);
        d_eid_to_new_code[eid] = nc;
        d_winner_old_eid[nc] = eid;
        if (d_new_len != nullptr) {
            const uint32_t seg_idx = CompactFindSegByEid(d_seg_prefix, num_segs, eid);
            const uint32_t code = eid - d_seg_prefix[seg_idx];
            const VarcharNativeSegDesc seg = d_segs[seg_idx];
            const uint32_t *idx_buf = d_idx + seg.idx_off;
            const uint32_t end_off = idx_buf[code];
            const uint32_t prev_off = idx_buf[code - 1u];
            d_new_len[nc] = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
        }
    }
}

__global__ void CompactFillWinnerLensKernel(
    const VarcharNativeSegDesc *__restrict__ d_segs, const uint32_t *__restrict__ d_seg_prefix,
    uint32_t num_segs, const uint32_t *__restrict__ d_idx,
    const uint32_t *__restrict__ d_winner_old_eid, uint32_t base_code, uint32_t new_num_entries,
    uint32_t *__restrict__ d_new_len) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t nc = base_code + blockIdx.x * 256u + threadIdx.x; nc < new_num_entries;
         nc += stride) {
        const uint32_t eid = d_winner_old_eid[nc];
        const uint32_t seg_idx = CompactFindSegByEid(d_seg_prefix, num_segs, eid);
        const uint32_t code = eid - d_seg_prefix[seg_idx];
        const VarcharNativeSegDesc seg = d_segs[seg_idx];
        const uint32_t *idx_buf = d_idx + seg.idx_off;
        const uint32_t end_off = idx_buf[code];
        const uint32_t prev_off = idx_buf[code - 1u];
        d_new_len[nc] = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
    }
}

__global__ void CompactResolveAndWeightKernel(
    const uint32_t *__restrict__ d_eid_to_winner, const uint32_t *__restrict__ d_local_weights,
    uint32_t total_entries, uint32_t null_w_u32, uint32_t empty_w_u32, uint8_t has_empty,
    uint32_t *__restrict__ d_eid_to_new_code, uint32_t *__restrict__ d_new_weights) {
    if (d_new_weights != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
        d_new_weights[0] = null_w_u32;
        if (has_empty != 0u) d_new_weights[1] = empty_w_u32;
    }
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t eid = blockIdx.x * 256u + threadIdx.x; eid < total_entries; eid += stride) {
        const uint32_t win = d_eid_to_winner[eid];
        if (win == 0xFFFFFFFFu) {
            d_eid_to_new_code[eid] = 0u;
            continue;
        }
        if (win == 0xFFFFFFFEu) {
            d_eid_to_new_code[eid] = 1u;
            continue;
        }
        const uint32_t w = d_local_weights[eid];
        if (win == eid) {
            // Winners are strictly read-only here (already populated by CompactAssignCodesKernel).
            const uint32_t nc = d_eid_to_new_code[eid];
            if (d_new_weights != nullptr && w > 0u) atomicAdd(&d_new_weights[nc], w);
        } else {
            const uint32_t nc = d_eid_to_new_code[win];
            d_eid_to_new_code[eid] = nc;
            if (d_new_weights != nullptr && w > 0u) atomicAdd(&d_new_weights[nc], w);
        }
    }
}

__global__ void CompactAccumWeightsOnlyKernel(
    const uint32_t *__restrict__ d_eid_to_new_code, const uint32_t *__restrict__ d_local_weights,
    uint32_t total_entries, uint32_t null_w_u32, uint32_t empty_w_u32, uint8_t has_empty,
    uint32_t base_code, uint32_t *__restrict__ d_new_weights) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_new_weights[0] = null_w_u32;
        if (has_empty != 0u) d_new_weights[1] = empty_w_u32;
    }
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t eid = blockIdx.x * 256u + threadIdx.x; eid < total_entries; eid += stride) {
        const uint32_t nc = d_eid_to_new_code[eid];
        if (nc >= base_code) {
            const uint32_t w = d_local_weights[eid];
            if (w > 0u) atomicAdd(&d_new_weights[nc], w);
        }
    }
}

__global__ void CompactCopyStringsKernel(
    const VarcharNativeSegDesc *__restrict__ d_old_segs, const uint32_t *__restrict__ d_seg_prefix,
    uint32_t num_old_segs, const uint32_t *__restrict__ d_old_idx,
    const uint8_t *__restrict__ d_old_bytes, const uint32_t *__restrict__ d_winner_old_eid,
    const uint32_t *__restrict__ d_new_idx, uint32_t base_code, uint32_t new_num_entries,
    uint32_t total_new_bytes, uint8_t *__restrict__ d_new_bytes) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t nc = base_code + blockIdx.x * 256u + threadIdx.x; nc < new_num_entries;
         nc += stride) {
        const uint32_t eid = d_winner_old_eid[nc];
        const uint32_t seg_idx = CompactFindSegByEid(d_seg_prefix, num_old_segs, eid);
        const uint32_t code = eid - d_seg_prefix[seg_idx];
        const VarcharNativeSegDesc seg = d_old_segs[seg_idx];
        const auto sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
            code, seg.num_entries, seg.empty_code, seg.bytes_len, d_old_idx + seg.idx_off,
            d_old_bytes + seg.bytes_off);
        const uint32_t end_off = d_new_idx[nc];
        const uint32_t prev_off = d_new_idx[nc - 1u];
        const uint32_t len = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
        if (len > 0u && sp.ptr != nullptr && sp.len == len && end_off <= total_new_bytes) {
            CompactCopyBytes(d_new_bytes + (total_new_bytes - end_off), sp.ptr, len);
        }
    }
}

__global__ void CompactRepackCodesKernel(
    const VarcharNativeSegDesc *__restrict__ d_old_segs, const uint32_t *__restrict__ d_seg_prefix,
    uint32_t num_old_segs, const uint8_t *__restrict__ d_old_packed,
    const uint32_t *__restrict__ d_eid_to_new_code, uint64_t total_rows, uint8_t new_bw,
    uint64_t num_words, uint32_t *__restrict__ d_new_packed_words) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    const uint64_t bw64 = static_cast<uint64_t>(new_bw);
    for (uint64_t w_idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         w_idx < num_words; w_idx += stride) {
        const uint64_t bit_lo = w_idx * 32ULL;
        const uint64_t r_first = bit_lo / bw64;
        uint64_t r_last = (bit_lo + 31ULL) / bw64;
        if (r_last >= total_rows) r_last = total_rows - 1ULL;

        uint32_t seg_idx = CompactFindSegByRow(d_old_segs, num_old_segs, r_first);
        VarcharNativeSegDesc seg = d_old_segs[seg_idx];
        uint32_t word = 0u;
        for (uint64_t r = r_first; r <= r_last; ++r) {
            while (r >= seg.row_start + static_cast<uint64_t>(seg.row_count) &&
                   seg_idx + 1u < num_old_segs) {
                ++seg_idx;
                seg = d_old_segs[seg_idx];
            }
            uint32_t new_code = 0u;
            if (seg.valid_kind != TENZZA_VALID_ALL_NULL && seg.num_entries > 1u) {
                const uint32_t r_in_seg = static_cast<uint32_t>(r - seg.row_start);
                const uint32_t old_code = tenzza::tl::UnpackBitpackedU32(
                    d_old_packed + seg.packed_off, r_in_seg, seg.bit_width);
                if (old_code > 0u && old_code < seg.num_entries) {
                    new_code = d_eid_to_new_code[d_seg_prefix[seg_idx] + old_code];
                }
            }
            const uint64_t bit_pos = r * bw64;
            if (bit_pos >= bit_lo) {
                const uint32_t sh = static_cast<uint32_t>(bit_pos - bit_lo);
                word |= (new_code << sh);
            } else {
                const uint32_t sh = static_cast<uint32_t>(bit_lo - bit_pos);
                word |= (new_code >> sh);
            }
        }
        d_new_packed_words[w_idx] = word;
    }
}

using vnative_fsst::CompactNoEvictBuf;

// Cross-RG GPU LocalDict deduplication & FSST compaction.
// Eliminates redundant per-RG dictionary string copies across row groups by merging
// all-LOCAL_DICT segments into either a deduplicated FSST segment (when FSST-compressing
// the unique string pool saves substantial VRAM) or a single deduplicated LOCAL_DICT
// segment. Uses strictly non-evicting allocations so compaction can never displace
// resident base columns.
void CompactTzdbVarcharLocalDictsIfBeneficial(GpuVarcharNativeCompCol &col, hipStream_t stream) {
    if (col.num_segs == 0u || col.h_segs.size() != col.num_segs || col.total_rows == 0ULL ||
        col.total_rows > 0x7FFFFFFFULL || !col.d_segs || !col.d_packed || !col.d_idx ||
        !col.d_bytes || !col.d_local_weights) {
        return;
    }
    if (col.bytes_len < (4ULL << 20) || col.total_local_entries < 64ULL ||
        col.total_local_entries >= static_cast<uint64_t>(kVNativeMaxLocalId)) {
        return;
    }

    const uint32_t num_segs = col.num_segs;
    std::vector<uint32_t> h_seg_prefix(static_cast<size_t>(num_segs) + 1u, 0u);
    uint64_t run_entries = 0ULL;
    uint64_t run_rows = 0ULL;
    for (uint32_t s = 0u; s < num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        if (seg.encoding != TENZZA_VNATIVE_SEG_LOCAL_DICT ||
            (seg.valid_kind != TENZZA_VALID_ALL_VALID && seg.valid_kind != TENZZA_VALID_ALL_NULL) ||
            seg.num_entries == 0u || seg.idx_off != run_entries || seg.weights_off != run_entries ||
            seg.row_start != run_rows) {
            return;
        }
        h_seg_prefix[s] = static_cast<uint32_t>(run_entries);
        run_entries += static_cast<uint64_t>(seg.num_entries);
        run_rows += static_cast<uint64_t>(seg.row_count);
    }
    if (run_entries != col.total_local_entries || run_rows != col.total_rows) return;
    h_seg_prefix[num_segs] = static_cast<uint32_t>(run_entries);
    const uint32_t total_entries = static_cast<uint32_t>(run_entries);

    CompactNoEvictBuf d_seg_prefix;
    CompactNoEvictBuf d_eid_to_winner;
    CompactNoEvictBuf d_meta;
    if (!d_seg_prefix.Alloc<uint32_t>(h_seg_prefix.size(), stream) ||
        !d_eid_to_winner.Alloc<uint32_t>(total_entries, stream) ||
        !d_meta.Alloc<uint64_t>(8u, stream)) {
        return;
    }
    if (hipMemcpyAsync(d_seg_prefix.ptr, h_seg_prefix.data(),
                       h_seg_prefix.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        (void)hipGetLastError();
        return;
    }

    uint64_t ht_cap = 1024ULL;
    while (ht_cap < static_cast<uint64_t>(total_entries) && ht_cap < (1ULL << 27u)) {
        ht_cap <<= 1u;
    }
    const uint64_t max_ht_cap = std::min<uint64_t>(1ULL << 27u, ht_cap << 1u);

    uint32_t h_flags[2] = {0u, 0u};
    uint64_t h_stats[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    bool dedup_ok = false;
    const uint32_t dedup_grid =
        std::min<uint32_t>(4096u, std::max<uint32_t>(1u, (total_entries + 255u) / 256u));
    uint32_t *d_flags = reinterpret_cast<uint32_t *>(d_meta.ptr);
    uint64_t *d_stats = reinterpret_cast<uint64_t *>(d_meta.As<uint8_t>() + 16u);

    for (int attempt = 0; attempt < 2 && ht_cap <= max_ht_cap; ++attempt) {
        CompactNoEvictBuf d_ht;
        if (!d_ht.Alloc<uint32_t>(static_cast<size_t>(ht_cap), stream)) return;
        if (hipMemsetAsync(d_ht.ptr, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint32_t),
                           stream) != hipSuccess ||
            hipMemsetAsync(d_meta.ptr, 0, 64u, stream) != hipSuccess) {
            (void)hipGetLastError();
            return;
        }
        const uint32_t max_probe = (attempt == 0) ? 256u : 512u;
        CompactLocalDictDedupKernel<<<dedup_grid, 256u, 0, stream>>>(
            col.d_segs, d_seg_prefix.As<uint32_t>(), num_segs, col.d_idx, col.d_bytes,
            col.d_local_weights, total_entries, d_ht.As<uint32_t>(),
            static_cast<uint32_t>(ht_cap - 1ULL), max_probe, d_eid_to_winner.As<uint32_t>(),
            d_flags, d_stats);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_flags, d_flags, sizeof(h_flags), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipMemcpyAsync(h_stats, d_stats, sizeof(h_stats), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return;
        }
        d_ht.sync_stream = nullptr;
        d_ht.Reset();
        if (h_flags[0] == 0u) {
            dedup_ok = true;
            break;
        }
        ht_cap <<= 1u;
    }
    if (!dedup_ok) return;

    const bool has_empty = (h_flags[1] != 0u);
    const uint64_t null_w = h_stats[0];
    const uint64_t empty_w = h_stats[1];
    const uint64_t uniq_ne = h_stats[2];
    const uint64_t uniq_bytes = h_stats[3];
    const uint64_t new_num_entries_u64 = 1ULL + (has_empty ? 1ULL : 0ULL) + uniq_ne;
    constexpr uint64_t kMaxCompactSegBytes = 0xD8000000ULL;
    constexpr uint64_t kMaxCompactPackedBytes = 0xF0000000ULL;
    if (new_num_entries_u64 == 0ULL ||
        new_num_entries_u64 >= static_cast<uint64_t>(kVNativeMaxLocalId)) {
        return;
    }
    const uint32_t new_num_entries = static_cast<uint32_t>(new_num_entries_u64);
    const uint8_t new_bw = ComputeVNativeCodeBitWidth(new_num_entries);
    const uint64_t new_packed_bytes_u64 =
        (new_bw == 0u)
            ? 0ULL
            : (((col.total_rows * static_cast<uint64_t>(new_bw) + 31ULL) / 32ULL) * 4ULL);

    const bool ld_feasible =
        (uniq_bytes <= kMaxCompactSegBytes) && (new_packed_bytes_u64 <= kMaxCompactPackedBytes);
    const size_t new_b_segs = Align256(sizeof(VarcharNativeSegDesc));
    const size_t new_b_packed =
        std::max<size_t>(16u, Align256(static_cast<size_t>(new_packed_bytes_u64) + 16u));
    const size_t new_b_idx =
        std::max<size_t>(16u, Align256(static_cast<size_t>(new_num_entries) * sizeof(uint32_t)));
    const size_t new_b_bytes =
        ld_feasible ? std::max<size_t>(16u, Align256(static_cast<size_t>(uniq_bytes) + 16u)) : 0u;
    const size_t new_b_weights = new_b_idx;
    const size_t new_vram_bytes =
        new_b_segs + new_b_packed + new_b_idx + new_b_bytes + new_b_weights;
    const bool ld_wins = ld_feasible && (col.num_segs >= 4u) &&
                         (new_vram_bytes + (16ULL << 20) < col.vram_bytes);

    const size_t best_non_fsst_vram = ld_wins ? new_vram_bytes : col.vram_bytes;
    const size_t min_fsst_savings =
        (best_non_fsst_vram >= (128ULL << 20)) ? (32ULL << 20) : (2ULL << 20);
    const size_t flat_fsst_row_overhead =
        2u * Align256(static_cast<size_t>(col.total_rows) * sizeof(uint32_t)) +
        ((null_w > 0ULL) ? Align256(static_cast<size_t>((col.total_rows + 63ULL) >> 6u) * 8u) : 0u);
    const size_t dict_fsst_row_overhead = new_b_packed + new_b_idx + new_b_weights;
    const size_t fsst_row_overhead =
        (new_bw >= 1u && new_packed_bytes_u64 <= kMaxCompactPackedBytes &&
         dict_fsst_row_overhead < flat_fsst_row_overhead)
            ? dict_fsst_row_overhead
            : flat_fsst_row_overhead;
    const bool fsst_possible =
        (uniq_ne >= 64ULL) && (uniq_bytes >= (4ULL << 20)) &&
        (fsst_row_overhead + min_fsst_savings < best_non_fsst_vram);

    if (!ld_wins && !fsst_possible) return;

    const uint32_t base_code = has_empty ? 2u : 1u;
    CompactNoEvictBuf d_eid_to_new_code;
    CompactNoEvictBuf d_winner_old_eid;
    if (!d_eid_to_new_code.Alloc<uint32_t>(total_entries, stream) ||
        !d_winner_old_eid.Alloc<uint32_t>(new_num_entries, stream)) {
        return;
    }

    uint32_t *d_counter = reinterpret_cast<uint32_t *>(d_meta.ptr);
    if (hipMemcpyAsync(d_counter, &base_code, sizeof(uint32_t), hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        (void)hipGetLastError();
        return;
    }

    // Assign compact winner IDs and resolve per-entry remapping first so deduplicated FSST
    // compression can execute without ever allocating an uncompressed multi-GiB d_new_bytes pool.
    CompactAssignCodesKernel<<<dedup_grid, 256u, 0, stream>>>(
        col.d_segs, d_seg_prefix.As<uint32_t>(), num_segs, col.d_idx,
        d_eid_to_winner.As<uint32_t>(), total_entries, d_counter, d_eid_to_new_code.As<uint32_t>(),
        d_winner_old_eid.As<uint32_t>(), nullptr);
    CompactResolveAndWeightKernel<<<dedup_grid, 256u, 0, stream>>>(
        d_eid_to_winner.As<uint32_t>(), col.d_local_weights, total_entries,
        static_cast<uint32_t>(null_w), static_cast<uint32_t>(empty_w), has_empty ? 1u : 0u,
        d_eid_to_new_code.As<uint32_t>(), nullptr);
    if (hipGetLastError() != hipSuccess) {
        (void)hipGetLastError();
        return;
    }

    // Free d_eid_to_winner before FSST/LocalDict output allocations to lower peak VRAM.
    if (hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return;
    }
    d_eid_to_winner.sync_stream = nullptr;
    d_eid_to_winner.Reset();

    if (fsst_possible &&
        vnative_fsst::TryCompactLocalDictWinnersToFsst(
            col, d_seg_prefix.As<uint32_t>(), num_segs, total_entries,
            d_eid_to_new_code.As<uint32_t>(), d_winner_old_eid.As<uint32_t>(), has_empty,
            base_code, new_num_entries, new_bw, new_packed_bytes_u64, uniq_ne, uniq_bytes, null_w,
            empty_w, best_non_fsst_vram, min_fsst_savings, kMaxCompactSegBytes,
            kMaxCompactPackedBytes, stream)) {
        d_seg_prefix.sync_stream = nullptr;
        d_meta.sync_stream = nullptr;
        d_eid_to_new_code.sync_stream = nullptr;
        d_winner_old_eid.sync_stream = nullptr;
        return;
    }
    if (!ld_wins) {
        d_seg_prefix.sync_stream = nullptr;
        d_meta.sync_stream = nullptr;
        d_eid_to_new_code.sync_stream = nullptr;
        d_winner_old_eid.sync_stream = nullptr;
        return;
    }

    VarcharNativeSegDesc new_seg{};
    CompactNoEvictBuf d_new_len;
    CompactNoEvictBuf d_scan_tmp;
    CompactNoEvictBuf d_new_segs;
    CompactNoEvictBuf d_new_packed;
    CompactNoEvictBuf d_new_idx;
    CompactNoEvictBuf d_new_bytes;
    CompactNoEvictBuf d_new_weights;

    size_t scan_tmp_bytes = 0u;
    if (tenzza::runtime::prim::InclusiveSum(nullptr, scan_tmp_bytes,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr),
                                            static_cast<size_t>(new_num_entries), stream) !=
        hipSuccess) {
        (void)hipGetLastError();
        return;
    }

    if (!d_new_len.Alloc<uint32_t>(new_num_entries, stream) ||
        !d_scan_tmp.Alloc<uint8_t>(std::max<size_t>(256u, scan_tmp_bytes), stream) ||
        !d_new_segs.Alloc<VarcharNativeSegDesc>(1u, stream) ||
        !d_new_packed.Alloc<uint8_t>(new_b_packed, stream) ||
        !d_new_idx.Alloc<uint32_t>(new_num_entries, stream) ||
        !d_new_bytes.Alloc<uint8_t>(new_b_bytes, stream) ||
        !d_new_weights.Alloc<uint32_t>(new_num_entries, stream)) {
        return;
    }

    if (hipMemsetAsync(d_new_len.ptr, 0, static_cast<size_t>(base_code) * sizeof(uint32_t),
                       stream) != hipSuccess ||
        hipMemsetAsync(d_new_weights.ptr, 0,
                       static_cast<size_t>(new_num_entries) * sizeof(uint32_t), stream) !=
            hipSuccess ||
        hipMemsetAsync(d_new_bytes.As<uint8_t>() + uniq_bytes, 0, 16u, stream) != hipSuccess ||
        hipMemsetAsync(d_new_packed.As<uint8_t>() + new_packed_bytes_u64, 0, 16u, stream) !=
            hipSuccess) {
        (void)hipGetLastError();
        return;
    }

    if (uniq_ne > 0ULL) {
        const uint32_t wlen_grid = std::min<uint32_t>(
            4096u, std::max<uint32_t>(1u, static_cast<uint32_t>((uniq_ne + 255ULL) / 256ULL)));
        CompactFillWinnerLensKernel<<<wlen_grid, 256u, 0, stream>>>(
            col.d_segs, d_seg_prefix.As<uint32_t>(), num_segs, col.d_idx,
            d_winner_old_eid.As<uint32_t>(), base_code, new_num_entries, d_new_len.As<uint32_t>());
    }
    CompactAccumWeightsOnlyKernel<<<dedup_grid, 256u, 0, stream>>>(
        d_eid_to_new_code.As<uint32_t>(), col.d_local_weights, total_entries,
        static_cast<uint32_t>(null_w), static_cast<uint32_t>(empty_w), has_empty ? 1u : 0u,
        base_code, d_new_weights.As<uint32_t>());

    size_t exec_scan_tmp = d_scan_tmp.bytes;
    if (hipGetLastError() != hipSuccess ||
        tenzza::runtime::prim::InclusiveSum(d_scan_tmp.ptr, exec_scan_tmp,
                                            d_new_len.As<uint32_t>(), d_new_idx.As<uint32_t>(),
                                            static_cast<size_t>(new_num_entries), stream) !=
            hipSuccess) {
        (void)hipGetLastError();
        return;
    }

    if (uniq_ne > 0ULL && uniq_bytes > 0ULL) {
        const uint32_t copy_grid =
            std::min<uint32_t>(4096u, std::max<uint32_t>(1u, static_cast<uint32_t>((uniq_ne + 255ULL) / 256ULL)));
        CompactCopyStringsKernel<<<copy_grid, 256u, 0, stream>>>(
            col.d_segs, d_seg_prefix.As<uint32_t>(), num_segs, col.d_idx, col.d_bytes,
            d_winner_old_eid.As<uint32_t>(), d_new_idx.As<uint32_t>(), base_code, new_num_entries,
            static_cast<uint32_t>(uniq_bytes), d_new_bytes.As<uint8_t>());
    }

    const uint64_t num_words = new_packed_bytes_u64 / 4ULL;
    if (new_bw > 0u && num_words > 0ULL) {
        const uint32_t pack_grid =
            std::min<uint32_t>(4096u, std::max<uint32_t>(1u, static_cast<uint32_t>((num_words + 255ULL) / 256ULL)));
        CompactRepackCodesKernel<<<pack_grid, 256u, 0, stream>>>(
            col.d_segs, d_seg_prefix.As<uint32_t>(), num_segs, col.d_packed,
            d_eid_to_new_code.As<uint32_t>(), col.total_rows, new_bw, num_words,
            d_new_packed.As<uint32_t>());
    }

    new_seg = VarcharNativeSegDesc{};
    new_seg.row_start = 0ULL;
    new_seg.row_count = static_cast<uint32_t>(col.total_rows);
    new_seg.encoding = TENZZA_VNATIVE_SEG_LOCAL_DICT;
    new_seg.bit_width = new_bw;
    new_seg.has_symtable = 0u;
    new_seg.seg_has_null = (null_w > 0ULL) ? 1u : 0u;
    new_seg.valid_kind = (new_num_entries == 1u)
                             ? static_cast<uint8_t>(TENZZA_VALID_ALL_NULL)
                             : static_cast<uint8_t>(TENZZA_VALID_ALL_VALID);
    new_seg.num_entries = new_num_entries;
    new_seg.empty_code = has_empty ? 1u : 0xFFFFFFFFu;
    new_seg.fsst_seg_id = 0xFFFFFFFFu;
    new_seg.is_sorted_lex = (new_num_entries <= 2u) ? 1u : 0u;
    new_seg.packed_off = 0ULL;
    new_seg.packed_bytes = static_cast<uint32_t>(new_packed_bytes_u64);
    new_seg.idx_off = 0ULL;
    new_seg.idx_count = new_num_entries;
    new_seg.bytes_off = 0ULL;
    new_seg.bytes_len = static_cast<uint32_t>(uniq_bytes);
    new_seg.weights_off = 0ULL;
    new_seg.fsst_row_off = 0ULL;
    new_seg.valid_off = 0ULL;
    new_seg.valid_bytes = 0u;

    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(d_new_segs.ptr, &new_seg, sizeof(VarcharNativeSegDesc),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return;
    }

    d_seg_prefix.sync_stream = nullptr;
    d_eid_to_winner.sync_stream = nullptr;
    d_meta.sync_stream = nullptr;
    d_eid_to_new_code.sync_stream = nullptr;
    d_winner_old_eid.sync_stream = nullptr;
    d_new_len.sync_stream = nullptr;
    d_scan_tmp.sync_stream = nullptr;

    (void)hipFree(col.d_segs);
    (void)hipFree(col.d_packed);
    (void)hipFree(col.d_idx);
    (void)hipFree(col.d_bytes);
    (void)hipFree(col.d_local_weights);

    col.d_segs = d_new_segs.Release<VarcharNativeSegDesc>();
    col.d_packed = d_new_packed.Release<uint8_t>();
    col.d_idx = d_new_idx.Release<uint32_t>();
    col.d_bytes = d_new_bytes.Release<uint8_t>();
    col.d_local_weights = d_new_weights.Release<uint32_t>();
    col.num_segs = 1u;
    col.h_segs.assign(1u, new_seg);
    col.total_local_entries = new_num_entries;
    col.packed_bytes = static_cast<size_t>(new_packed_bytes_u64);
    col.idx_count = static_cast<size_t>(new_num_entries);
    col.bytes_len = static_cast<size_t>(uniq_bytes);
    col.local_weights_bytes = new_b_weights;
    col.empty_rows = empty_w;
    col.null_rows = null_w;
    col.has_null = (null_w > 0ULL);
    col.all_segs_sorted_lex = (new_seg.is_sorted_lex != 0u);
    col.vram_bytes = new_vram_bytes;
}

} // namespace

using namespace vnative_detail;

std::shared_ptr<GpuVarcharNativeCompCol> BuildTzdbVarcharNativeCompCol(
    const ::TzdbVarcharDecodeChunkDesc *chunks, uint32_t num_chunks, const uint8_t *src_buf,
    size_t src_total_bytes, uint64_t total_rows, int32_t has_null, bool attach_hash_idx,
    uint64_t &compressed_segs_out, uint64_t allowed_base_row) {
    (void)has_null;
    (void)attach_hash_idx;
    compressed_segs_out = 0ULL;
    if (!chunks || num_chunks == 0u || total_rows == 0ULL || total_rows > (1ULL << 30)) {
        return nullptr;
    }

    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return nullptr;
    }

    std::vector<::TzdbVarcharDecodeChunkDesc> work_chunks;
    work_chunks.reserve(num_chunks);
    bool all_zero_row_start = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (chunks[i].row_count > 0u && chunks[i].row_start != 0ULL) {
            all_zero_row_start = false;
            break;
        }
    }

    uint64_t base_row = 0ULL;
    bool base_row_set = false;
    uint64_t accum_rows = 0ULL;
    uint64_t cap_bytes = 0ULL;
    uint64_t cap_entries = 0ULL;
    bool all_sizes_exact = true;

    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const ::TzdbVarcharDecodeChunkDesc &c = chunks[i];
        if (c.row_count == 0u) continue;
        if (c.row_count >= kVNativeMaxLocalId) return nullptr;
        if (c.validity_mode > TZDB_VAL_BITMASK) return nullptr;
        if (!all_zero_row_start) {
            if (!base_row_set) {
                base_row = c.row_start;
                if (base_row != 0ULL && base_row != allowed_base_row) return nullptr;
                base_row_set = true;
            }
            if (c.row_start != base_row + accum_rows) return nullptr;
        }

        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            cap_entries += 1ULL;
        } else {
            if (c.src_offset > src_total_bytes ||
                static_cast<size_t>(c.compressed_bytes) > src_total_bytes - c.src_offset) {
                return nullptr;
            }
            if (c.compressed_bytes > 0u && !src_buf) return nullptr;

            if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                cap_entries += 2ULL;
                if (c.dict_entries >= 2u) {
                    cap_bytes += static_cast<uint64_t>(c.total_dict_bytes);
                } else {
                    cap_bytes += static_cast<uint64_t>(c.uncompressed_bytes);
                    all_sizes_exact = false;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
                       c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                if (c.dict_entries > 0u) {
                    if (c.dict_entries >= kVNativeMaxLocalId) return nullptr;
                    cap_entries += static_cast<uint64_t>(c.dict_entries);
                    cap_bytes += static_cast<uint64_t>(c.total_dict_bytes);
                } else {
                    cap_entries += static_cast<uint64_t>(c.row_count) + 1ULL;
                    cap_bytes += static_cast<uint64_t>(c.uncompressed_bytes);
                    all_sizes_exact = false;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW ||
                       c.inner_codec == TZDB_INNER_VARCHAR_FSST) {
                if (static_cast<uint64_t>(c.row_count) + 1ULL >= kVNativeMaxLocalId) return nullptr;
                cap_entries += static_cast<uint64_t>(c.row_count) + 1ULL;
                if (c.dict_entries > 0u) {
                    cap_bytes += static_cast<uint64_t>(c.total_dict_bytes);
                } else {
                    cap_bytes += static_cast<uint64_t>(c.uncompressed_bytes);
                    all_sizes_exact = false;
                }
            } else {
                return nullptr;
            }
        }
        work_chunks.push_back(c);
        accum_rows += static_cast<uint64_t>(c.row_count);
    }

    if (work_chunks.empty() || accum_rows != total_rows || work_chunks.size() >= kVNativeMaxSegs) {
        return nullptr;
    }

    const uint32_t num_segs = static_cast<uint32_t>(work_chunks.size());
    cap_bytes += static_cast<uint64_t>(num_segs) * 16ULL;
    auto col = std::make_shared<GpuVarcharNativeCompCol>();
    col->total_rows = total_rows;
    col->num_segs = num_segs;
    col->num_fsst_segs = 0u;
    col->total_fsst_rows = 0ULL;
    col->h_segs.resize(num_segs);

    size_t b_segs = Align256(static_cast<size_t>(num_segs) * sizeof(VarcharNativeSegDesc));
    size_t b_packed = std::max<size_t>(16u, Align256(static_cast<size_t>(total_rows) * sizeof(uint32_t)));
    size_t b_idx = std::max<size_t>(16u, Align256(static_cast<size_t>(cap_entries) * sizeof(uint32_t)));
    size_t b_bytes = std::max<size_t>(16u, Align256(static_cast<size_t>(cap_bytes)));
    size_t b_weights = std::max<size_t>(16u, Align256(static_cast<size_t>(cap_entries) * sizeof(uint32_t)));
    const size_t base_vram = b_segs + b_packed + b_idx + b_bytes + b_weights;

    const size_t initial_vram = base_vram;
    const bool compact_candidate =
        (num_segs >= 4u && total_rows <= 0x7FFFFFFFULL && cap_bytes >= (32ULL << 20) &&
         cap_entries >= 131072ULL && cap_entries < static_cast<uint64_t>(kVNativeMaxLocalId));
    if (compact_candidate) {
        EnsureColdUploadVramHeadroom(initial_vram);
    } else {
        EvictStoreForBudgetOutsideLock(initial_vram);
    }

    if (!StoreAllocWithEvict(&col->d_segs, b_segs) ||
        !StoreAllocWithEvict(&col->d_packed, b_packed) ||
        !StoreAllocWithEvict(&col->d_idx, b_idx) ||
        !StoreAllocWithEvict(&col->d_bytes, b_bytes) ||
        !StoreAllocWithEvict(&col->d_local_weights, b_weights)) {
        return nullptr;
    }


    size_t est_h2d = b_segs;
    for (const auto &c : work_chunks) {
        if (c.validity_mode != TZDB_VAL_ALL_NULL) {
            est_h2d += static_cast<size_t>(c.compressed_bytes);
        }
    }
    const size_t req_slot =
        (est_h2d >= (1ULL << 20))
            ? tenzza::runtime::fast_pool::kPinnedSlotBytes
            : std::min<size_t>(std::max<size_t>(est_h2d * 2u, 65536u),
                               tenzza::runtime::fast_pool::kPinnedSlotBytes);
    tenzza::runtime::fast_pool::PinnedSlotLease lease = tenzza::runtime::fast_pool::AcquirePinnedSlot(req_slot, true);
    if (!lease.valid) return nullptr;
    PinnedStreamUploader up(lease);

    std::vector<::TzdbVarcharDecodedRgMeta> h_rg_meta(num_segs);
    uint64_t batch_bytes_off = 0ULL;
    uint64_t batch_entries_off = 0ULL;
    uint64_t batch_rows_off = 0ULL;

    {
        TempGpuBuf d_src_buf;
        d_src_buf.sync_stream = lease.stream;
        size_t d_src_cap = 0u;

        constexpr uint64_t kMaxBatchUncompBytes = 128ULL << 20;
        std::vector<::TzdbVarcharDecodeChunkDesc> batch_descs;
        std::vector<UploadSpan> batch_spans;

        uint32_t c0 = 0u;
        while (c0 < num_segs) {
            batch_descs.clear();
            batch_spans.clear();
            uint64_t batch_uncomp = 0ULL;
            uint64_t batch_compacted = 0ULL;

            uint32_t c1 = c0;
            while (c1 < num_segs) {
                const auto &c = work_chunks[c1];
                const uint64_t add_u = (c.validity_mode == TZDB_VAL_ALL_NULL)
                                           ? 0ULL
                                           : static_cast<uint64_t>(c.uncompressed_bytes);
                if (!batch_descs.empty() && batch_uncomp + add_u > kMaxBatchUncompBytes) {
                    break;
                }
                ::TzdbVarcharDecodeChunkDesc bd = c;
                if (c.validity_mode == TZDB_VAL_ALL_NULL) {
                    bd.src_offset = 0ULL;
                    bd.compressed_bytes = 0u;
                } else {
                    batch_compacted = tzdb_align_up_u64(batch_compacted, 8u);
                    bd.src_offset = batch_compacted;
                    if (c.compressed_bytes > 0u) {
                        batch_spans.push_back(
                            {src_buf + c.src_offset, static_cast<size_t>(c.compressed_bytes),
                             static_cast<size_t>(batch_compacted)});
                        batch_compacted += static_cast<uint64_t>(c.compressed_bytes);
                    }
                }
                batch_descs.push_back(bd);
                batch_uncomp += add_u;
                ++c1;
            }

            const size_t need_src =
                std::max<size_t>(256u, Align256(static_cast<size_t>(batch_compacted)));
            if (need_src > d_src_cap) {
                if (d_src_buf.ptr) {
                    (void)hipStreamSynchronize(lease.stream);
                    d_src_buf.Reset();
                    d_src_cap = 0u;
                }
                if (!d_src_buf.Alloc<uint8_t>(need_src)) return nullptr;
                d_src_cap = d_src_buf.bytes;
            }
            if (!batch_spans.empty() &&
                !up.UploadSpans(d_src_buf.As<uint8_t>(), batch_spans.data(), batch_spans.size(),
                                static_cast<size_t>(batch_compacted))) {
                return nullptr;
            }

            const uint32_t batch_n = c1 - c0;
            int32_t dec_rc = TENZZA_CODEC_ERR_DEVICE;
            for (int attempt = 0; attempt < 64; ++attempt) {
                ::TzdbVarcharDecodedBatchOut bout{};
                bout.d_bytes = col->d_bytes + batch_bytes_off;
                bout.d_dict_ends = col->d_idx + batch_entries_off;
                bout.d_codes = reinterpret_cast<uint32_t *>(col->d_packed) + batch_rows_off;
                bout.d_dict_weights = col->d_local_weights + batch_entries_off;
                bout.out_rg_meta = h_rg_meta.data() + c0;
                bout.bytes_cap = static_cast<size_t>(cap_bytes - batch_bytes_off);
                bout.dict_ends_cap = static_cast<size_t>(cap_entries - batch_entries_off);
                bout.codes_cap = static_cast<size_t>(total_rows - batch_rows_off);

                dec_rc = tenzza_tzdb_decode_varchar_batch(
                    batch_descs.data(), batch_n, d_src_buf.As<uint8_t>(),
                    static_cast<size_t>(batch_compacted), &bout,
                    TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE,
                    static_cast<void *>(lease.stream));
                if (dec_rc == TENZZA_CODEC_OK) break;

                if (dec_rc == TENZZA_CODEC_ERR_OUTPUT_OVERFLOW && !all_sizes_exact) {
                    // Synthetic caller omitted dict_entries / total_dict_bytes; grow buffers using
                    // exact per-RG metadata populated by tenzza_tzdb_decode_varchar_batch.
                    uint64_t wave_need_bytes = 0ULL;
                    uint64_t wave_need_entries = 0ULL;
                    for (uint32_t k = 0u; k < batch_n; ++k) {
                        wave_need_bytes +=
                            tzdb_align_up_u64(static_cast<uint64_t>(h_rg_meta[c0 + k].bytes_len), 16u);
                        wave_need_entries += static_cast<uint64_t>(h_rg_meta[c0 + k].dict_entries);
                    }
                    const uint64_t min_bytes = batch_bytes_off + wave_need_bytes;
                    const uint64_t min_entries = batch_entries_off + wave_need_entries;
                    if (min_bytes > cap_bytes) {
                        const uint64_t new_cap =
                            std::max<uint64_t>(min_bytes, cap_bytes + (cap_bytes >> 1u) + 4096ULL);
                        const size_t new_b = std::max<size_t>(16u, Align256(static_cast<size_t>(new_cap)));
                        uint8_t *new_ptr = nullptr;
                        if (!StoreAllocWithEvict(&new_ptr, new_b)) return nullptr;
                        if (batch_bytes_off > 0ULL &&
                            (hipMemcpyAsync(new_ptr, col->d_bytes, static_cast<size_t>(batch_bytes_off),
                                            hipMemcpyDeviceToDevice, lease.stream) != hipSuccess ||
                             hipStreamSynchronize(lease.stream) != hipSuccess)) {
                            (void)hipFree(new_ptr);
                            return nullptr;
                        }
                        (void)hipFree(col->d_bytes);
                        col->d_bytes = new_ptr;
                        b_bytes = new_b;
                        cap_bytes = new_cap;
                    }
                    if (min_entries > cap_entries) {
                        const uint64_t new_cap =
                            std::max<uint64_t>(min_entries, cap_entries + (cap_entries >> 1u) + 256ULL);
                        const size_t new_bi =
                            std::max<size_t>(16u, Align256(static_cast<size_t>(new_cap) * sizeof(uint32_t)));
                        uint32_t *new_idx = nullptr;
                        uint32_t *new_wt = nullptr;
                        if (!StoreAllocWithEvict(&new_idx, new_bi) ||
                            !StoreAllocWithEvict(&new_wt, new_bi)) {
                            if (new_idx) (void)hipFree(new_idx);
                            if (new_wt) (void)hipFree(new_wt);
                            return nullptr;
                        }
                        if (batch_entries_off > 0ULL &&
                            (hipMemcpyAsync(new_idx, col->d_idx,
                                            static_cast<size_t>(batch_entries_off) * sizeof(uint32_t),
                                            hipMemcpyDeviceToDevice, lease.stream) != hipSuccess ||
                             hipMemcpyAsync(new_wt, col->d_local_weights,
                                            static_cast<size_t>(batch_entries_off) * sizeof(uint32_t),
                                            hipMemcpyDeviceToDevice, lease.stream) != hipSuccess ||
                             hipStreamSynchronize(lease.stream) != hipSuccess)) {
                            (void)hipFree(new_idx);
                            (void)hipFree(new_wt);
                            return nullptr;
                        }
                        (void)hipFree(col->d_idx);
                        (void)hipFree(col->d_local_weights);
                        col->d_idx = new_idx;
                        col->d_local_weights = new_wt;
                        b_idx = new_bi;
                        b_weights = new_bi;
                        cap_entries = new_cap;
                    }
                    up.MarkStreamSynced();
                    continue;
                }

                if (dec_rc == TENZZA_CODEC_ERR_DEVICE) {
                    if (attempt == 0) {
                        DrainAllIdleScratchPools(0);
                        continue;
                    }
                    std::vector<std::shared_ptr<void>> garbage;
                    bool evicted = false;
                    {
                        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
                        std::unique_lock<std::shared_mutex> lk(Store().mu);
                        evicted = Store().EvictOneOldestLocked(garbage);
                    }
                    garbage.clear();
                    if (evicted) continue;
                }
                break;
            }
            if (dec_rc != TENZZA_CODEC_OK) return nullptr;

            // tenzza_tzdb_decode_varchar_batch synchronizes lease.stream before returning.
            up.MarkStreamSynced();

            uint64_t wave_bytes_end = 0ULL;
            uint64_t add_entries = 0ULL;
            uint64_t add_rows = 0ULL;
            for (uint32_t k = 0u; k < batch_n; ++k) {
                auto &m = h_rg_meta[c0 + k];
                const uint64_t local_end =
                    tzdb_align_up_u64(m.bytes_off + static_cast<uint64_t>(m.bytes_len), 16u);
                if (local_end > wave_bytes_end) wave_bytes_end = local_end;
                m.bytes_off += batch_bytes_off;
                m.dict_ends_off += batch_entries_off;
                m.codes_off += batch_rows_off;
                add_entries += static_cast<uint64_t>(m.dict_entries);
                add_rows += static_cast<uint64_t>(m.row_count);
            }
            batch_bytes_off = tzdb_align_up_u64(batch_bytes_off + wave_bytes_end, 16u);
            batch_entries_off += add_entries;
            batch_rows_off += add_rows;
            c0 = c1;
        }
        d_src_buf.sync_stream = nullptr;
    }

    if (batch_rows_off != total_rows) return nullptr;

    std::vector<uint8_t> h_is_raw(num_segs, 0u);
    bool all_sorted_lex = (num_segs > 0u);
    uint64_t seg_row_cursor = 0ULL;
    for (uint32_t s = 0u; s < num_segs; ++s) {
        const auto &c = work_chunks[s];
        const auto &m = h_rg_meta[s];
        if (m.dict_entries == 0u || m.dict_entries >= kVNativeMaxLocalId) return nullptr;

        VarcharNativeSegDesc &d = col->h_segs[s];
        d = VarcharNativeSegDesc{};
        d.row_start = seg_row_cursor; // normalized 0-based within this GpuVarcharNativeCompCol
        d.row_count = m.row_count;
        d.encoding = TENZZA_VNATIVE_SEG_LOCAL_DICT;
        d.bit_width = 32u;
        d.has_symtable = 0u;
        d.seg_has_null = (m.has_null != 0u || c.validity_mode == TZDB_VAL_ALL_NULL) ? 1u : 0u;
        d.valid_kind = (c.validity_mode == TZDB_VAL_ALL_NULL)
                           ? static_cast<uint8_t>(TENZZA_VALID_ALL_NULL)
                           : static_cast<uint8_t>(TENZZA_VALID_ALL_VALID);
        d.num_entries = m.dict_entries;
        d.empty_code = m.empty_code;
        d.fsst_seg_id = 0xFFFFFFFFu;
        d.is_sorted_lex = ((c.validity_mode == TZDB_VAL_ALL_NULL && m.dict_entries == 1u) ||
                           (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT && m.dict_entries <= 2u) ||
                           (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT))
                              ? 1u
                              : 0u;
        if (d.is_sorted_lex == 0u) all_sorted_lex = false;
        d.packed_off = m.codes_off * sizeof(uint32_t);
        d.packed_bytes =
            static_cast<uint32_t>(static_cast<uint64_t>(m.row_count) * sizeof(uint32_t));
        d.idx_off = m.dict_ends_off;
        d.idx_count = m.dict_entries;
        d.bytes_off = m.bytes_off;
        d.bytes_len = m.bytes_len;
        d.weights_off = m.dict_ends_off;
        d.fsst_row_off = 0ULL;
        d.valid_off = 0ULL;
        d.valid_bytes = 0u;

        if (c.validity_mode != TZDB_VAL_ALL_NULL && (c.inner_codec == TZDB_INNER_VARCHAR_RAW || c.inner_codec == TZDB_INNER_VARCHAR_FSST)) {
            h_is_raw[s] = 1u;
        }
        seg_row_cursor += static_cast<uint64_t>(m.row_count);
    }
    col->all_segs_sorted_lex = all_sorted_lex;

    if (!up.BeginTarget(col->d_segs) ||
        !up.Append(col->h_segs.data(), static_cast<size_t>(num_segs) * sizeof(VarcharNativeSegDesc),
                   0u) ||
        !up.Flush()) {
        return nullptr;
    }

    TempGpuBuf aux;
    aux.sync_stream = lease.stream;
    const size_t aux_bytes = 512u + Align256(static_cast<size_t>(num_segs));
    if (!aux.Alloc<uint8_t>(aux_bytes)) return nullptr;
    BumpAlloc aba(aux.As<uint8_t>(), aux.bytes);
    uint64_t *d_stats = aba.Alloc<uint64_t>(2u);
    uint8_t *d_is_raw = aba.Alloc<uint8_t>(num_segs);
    if (!d_stats || !d_is_raw) return nullptr;

    if (hipMemsetAsync(d_stats, 0, 2u * sizeof(uint64_t), lease.stream) != hipSuccess ||
        !up.BeginTarget(d_is_raw) || !up.Append(h_is_raw.data(), num_segs, 0u) || !up.Flush()) {
        return nullptr;
    }

    const uint32_t grid = std::min<uint32_t>(num_segs, 4096u);
    SumTzdbVarcharNullEmptyKernel<<<grid, 256, 0, lease.stream>>>(
        col->d_segs, d_is_raw, num_segs, col->d_idx, col->d_local_weights, d_stats);

    uint64_t *h_stats = reinterpret_cast<uint64_t *>(lease.pinned);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_stats, d_stats, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost,
                       lease.stream) != hipSuccess ||
        hipStreamSynchronize(lease.stream) != hipSuccess) {
        return nullptr;
    }

    col->empty_rows = h_stats[0];
    col->null_rows = h_stats[1];
    col->has_null = (col->null_rows > 0ULL);
    col->total_local_entries = batch_entries_off;
    col->packed_bytes = static_cast<size_t>(total_rows) * sizeof(uint32_t);
    col->idx_count = static_cast<size_t>(batch_entries_off);
    col->bytes_len = static_cast<size_t>(batch_bytes_off);
    col->valid_bytes = 0u;
    col->local_weights_bytes = b_weights;
    col->vram_bytes = b_segs + b_packed + b_idx + b_bytes + b_weights;

    CompactTzdbVarcharLocalDictsIfBeneficial(*col, lease.stream);

    aux.sync_stream = nullptr;
    up.MarkStreamSynced();
    lease.Release();
    compressed_segs_out = static_cast<uint64_t>(num_segs);
    return col;
}

int StoreUploadTzdbVarcharCol(TenzzaColKey key, const ::TzdbVarcharDecodeChunkDesc *chunks,
                              uint32_t num_chunks, const uint8_t *src_buf, size_t src_total_bytes,
                              uint64_t total_rows, int32_t has_null) {
    if (!chunks || num_chunks == 0u || total_rows == 0ULL) return -1;
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    uint64_t comp_segs = 0ULL;
    auto col = BuildTzdbVarcharNativeCompCol(chunks, num_chunks, src_buf, src_total_bytes,
                                             total_rows, has_null, /*attach_hash_idx=*/true,
                                             comp_segs, 0ULL);
    if (!col) return -1;

    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = TENZZA_COL_VARCHAR_NATIVE_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->vnative = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry), comp_segs);
    flight.MarkSuccess();
    return 0;
}

using TzdbVarcharWaveReadFn = int (*)(void *ctx, uint32_t rg_begin, uint32_t rg_end,
                                      uint8_t *dst_pinned_4k, size_t dst_cap,
                                      ::TzdbVarcharDecodeChunkDesc *wave_descs,
                                      size_t *out_bytes_written);

void *TzdbVarcharAsync3Begin(uint32_t max_wave_chunks, uint32_t total_segs, hipStream_t stream);
void TzdbVarcharAsync3Destroy(void *sess_opaque);
int32_t TzdbVarcharAsync3EnqueueWave(
    void *sess_opaque, int ring_slot, uint32_t wave_seg_base,
    const ::TzdbVarcharDecodeChunkDesc *chunks, uint32_t num_chunks, const uint8_t *d_src_buf,
    const uint8_t *h_src_buf, size_t src_total_bytes, const uint8_t *seg_bw,
    const uint64_t *seg_packed_off, uint8_t *d_bytes, size_t bytes_cap, uint32_t *d_dict_ends,
    size_t dict_ends_cap, uint8_t *d_packed_base, uint32_t *d_dict_weights,
    ::TzdbVarcharDecodedRgMeta *out_rg_meta, hipStream_t stream);
int32_t TzdbVarcharAsync3FinishAndSync(void *sess_opaque, uint32_t total_segs,
                                       ::TzdbVarcharDecodedRgMeta *out_rg_meta,
                                       bool *out_need_hdr_fallback, hipStream_t stream);

constexpr int kVNativePipeRingSlots = 3;

// Immortal 4-slot pool of non-blocking copy streams & timing-disabled events so 4-stage streaming
// cold uploads overlap NVMe, H2D DMA, and GPU outer-decomp + decode without stream/event churn.
struct VNativeAsyncPipeSlot {
    hipStream_t copy_stream = nullptr;
    hipEvent_t h2d_done[kVNativePipeRingSlots] = {nullptr, nullptr, nullptr};
    hipEvent_t compute_done[kVNativePipeRingSlots] = {nullptr, nullptr, nullptr};
    bool ready = false;
};

struct VNativeAsyncPipePool {
    static constexpr uint32_t kNumSlots = 4u;
    std::mutex mu;
    uint32_t busy_mask = 0u;
    VNativeAsyncPipeSlot slots[kNumSlots]{};

    static VNativeAsyncPipePool &Instance() {
        static auto *inst = new VNativeAsyncPipePool();
        return *inst;
    }
};

struct VNativeAsyncPipeLease {
    hipStream_t copy_stream = nullptr;
    hipStream_t compute_stream = nullptr;
    hipEvent_t h2d_done[kVNativePipeRingSlots] = {nullptr, nullptr, nullptr};
    hipEvent_t compute_done[kVNativePipeRingSlots] = {nullptr, nullptr, nullptr};
    int slot_idx = -1;
    bool owned = false;
    bool dirty = false;

    bool Acquire(hipStream_t comp_stream) {
        compute_stream = comp_stream;
        auto &pool = VNativeAsyncPipePool::Instance();
        int picked = -1;
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            for (uint32_t i = 0u; i < VNativeAsyncPipePool::kNumSlots; ++i) {
                if ((pool.busy_mask & (1u << i)) == 0u) {
                    pool.busy_mask |= (1u << i);
                    picked = static_cast<int>(i);
                    break;
                }
            }
        }
        if (picked >= 0) {
            auto &sl = pool.slots[picked];
            if (!sl.ready) {
                bool ok = (hipStreamCreateWithFlags(&sl.copy_stream, hipStreamNonBlocking) ==
                           hipSuccess);
                for (int k = 0; ok && k < kVNativePipeRingSlots; ++k) {
                    ok = (hipEventCreateWithFlags(&sl.h2d_done[k], hipEventDisableTiming) ==
                          hipSuccess) &&
                         (hipEventCreateWithFlags(&sl.compute_done[k], hipEventDisableTiming) ==
                          hipSuccess);
                }
                if (!ok) {
                    (void)hipGetLastError();
                    if (sl.copy_stream) {
                        (void)hipStreamDestroy(sl.copy_stream);
                        sl.copy_stream = nullptr;
                    }
                    for (int k = 0; k < kVNativePipeRingSlots; ++k) {
                        if (sl.h2d_done[k]) {
                            (void)hipEventDestroy(sl.h2d_done[k]);
                            sl.h2d_done[k] = nullptr;
                        }
                        if (sl.compute_done[k]) {
                            (void)hipEventDestroy(sl.compute_done[k]);
                            sl.compute_done[k] = nullptr;
                        }
                    }
                    std::lock_guard<std::mutex> lk(pool.mu);
                    pool.busy_mask &= ~(1u << static_cast<uint32_t>(picked));
                    return false;
                }
                sl.ready = true;
            }
            slot_idx = picked;
            copy_stream = sl.copy_stream;
            for (int k = 0; k < kVNativePipeRingSlots; ++k) {
                h2d_done[k] = sl.h2d_done[k];
                compute_done[k] = sl.compute_done[k];
            }
            return true;
        }
        owned = true;
        bool ok = (hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking) == hipSuccess);
        for (int k = 0; ok && k < kVNativePipeRingSlots; ++k) {
            ok = (hipEventCreateWithFlags(&h2d_done[k], hipEventDisableTiming) == hipSuccess) &&
                 (hipEventCreateWithFlags(&compute_done[k], hipEventDisableTiming) == hipSuccess);
        }
        if (!ok) {
            (void)hipGetLastError();
            Release();
            return false;
        }
        return true;
    }

    void MarkDirty() { dirty = true; }
    void ClearDirty() { dirty = false; }

    void Release() {
        if (dirty) {
            if (copy_stream) (void)hipStreamSynchronize(copy_stream);
            if (compute_stream) (void)hipStreamSynchronize(compute_stream);
            (void)hipGetLastError();
            dirty = false;
        }
        if (owned) {
            for (int k = 0; k < kVNativePipeRingSlots; ++k) {
                if (h2d_done[k]) {
                    (void)hipEventDestroy(h2d_done[k]);
                    h2d_done[k] = nullptr;
                }
                if (compute_done[k]) {
                    (void)hipEventDestroy(compute_done[k]);
                    compute_done[k] = nullptr;
                }
            }
            if (copy_stream) {
                (void)hipStreamDestroy(copy_stream);
                copy_stream = nullptr;
            }
            owned = false;
        }
        if (slot_idx >= 0) {
            auto &pool = VNativeAsyncPipePool::Instance();
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.busy_mask &= ~(1u << static_cast<uint32_t>(slot_idx));
            slot_idx = -1;
        }
        copy_stream = nullptr;
        compute_stream = nullptr;
    }

    ~VNativeAsyncPipeLease() { Release(); }
};

static std::shared_ptr<GpuVarcharNativeCompCol> BuildTzdbVarcharNativeCompColStream(
    const ::TzdbVarcharDecodeChunkDesc *chunks, uint32_t num_chunks, uint64_t total_rows,
    int32_t has_null, bool attach_hash_idx, TzdbVarcharWaveReadFn wave_read_fn, void *wave_ctx,
    uint64_t &compressed_segs_out) {
    (void)has_null;
    (void)attach_hash_idx;
    compressed_segs_out = 0ULL;
    if (!chunks || num_chunks == 0u || total_rows == 0ULL || total_rows > (1ULL << 30) ||
        !wave_read_fn) {
        return nullptr;
    }

    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return nullptr;
    }

    bool has_fsst_chunks = false;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (chunks[i].validity_mode != TZDB_VAL_ALL_NULL &&
            chunks[i].inner_codec == TZDB_INNER_VARCHAR_FSST) {
            has_fsst_chunks = true;
            break;
        }
    }

    uint64_t accum_rows = 0ULL;
    uint64_t cap_bytes = 0ULL;
    uint64_t cap_entries = 0ULL;
    std::vector<uint8_t> seg_bw(num_chunks, 0u);
    std::vector<uint64_t> seg_packed_off(num_chunks, 0ULL);
    std::vector<uint32_t> seg_packed_bytes(num_chunks, 0u);
    uint64_t total_packed_bytes = 0ULL;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u || c.row_count >= kVNativeMaxLocalId ||
            c.validity_mode > TZDB_VAL_BITMASK) {
            return nullptr;
        }
        uint32_t max_seg_entries = 1u;
        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            cap_entries += 1ULL;
            max_seg_entries = 1u;
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            cap_entries += 2ULL;
            cap_bytes += (c.dict_entries >= 2u) ? static_cast<uint64_t>(c.total_dict_bytes)
                                                : static_cast<uint64_t>(c.uncompressed_bytes);
            max_seg_entries = 2u;
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
                   c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            if (c.dict_entries == 0u || c.dict_entries >= kVNativeMaxLocalId) return nullptr;
            cap_entries += static_cast<uint64_t>(c.dict_entries);
            cap_bytes += static_cast<uint64_t>(c.total_dict_bytes);
            max_seg_entries = c.dict_entries;
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW ||
                   c.inner_codec == TZDB_INNER_VARCHAR_FSST) {
            if (static_cast<uint64_t>(c.row_count) + 1ULL >= kVNativeMaxLocalId) return nullptr;
            cap_entries += static_cast<uint64_t>(c.row_count) + 1ULL;
            cap_bytes += (c.dict_entries > 0u) ? static_cast<uint64_t>(c.total_dict_bytes)
                                               : static_cast<uint64_t>(c.uncompressed_bytes);
            max_seg_entries = c.row_count + 1u;
        } else {
            return nullptr;
        }
        const uint8_t bw = has_fsst_chunks ? 32u : ComputeVNativeCodeBitWidth(max_seg_entries);
        const uint64_t pbytes =
            (bw == 0u) ? 0ULL
                       : (((static_cast<uint64_t>(c.row_count) * static_cast<uint64_t>(bw) + 31ULL) /
                           32ULL) *
                          4ULL);
        seg_bw[i] = bw;
        seg_packed_off[i] = total_packed_bytes;
        seg_packed_bytes[i] = static_cast<uint32_t>(pbytes);
        total_packed_bytes += pbytes;
        accum_rows += static_cast<uint64_t>(c.row_count);
    }
    if (accum_rows != total_rows || num_chunks >= kVNativeMaxSegs) return nullptr;

    const uint32_t num_segs = num_chunks;
    cap_bytes += static_cast<uint64_t>(num_segs) * 16ULL;
    auto col = std::make_shared<GpuVarcharNativeCompCol>();
    col->total_rows = total_rows;
    col->num_segs = num_segs;
    col->num_fsst_segs = 0u;
    col->total_fsst_rows = 0ULL;
    col->h_segs.resize(num_segs);

    size_t b_segs = Align256(static_cast<size_t>(num_segs) * sizeof(VarcharNativeSegDesc));
    size_t b_packed = std::max<size_t>(16u, Align256(static_cast<size_t>(total_packed_bytes) + 16u));
    size_t b_idx = std::max<size_t>(16u, Align256(static_cast<size_t>(cap_entries) * sizeof(uint32_t)));
    size_t b_bytes = std::max<size_t>(16u, Align256(static_cast<size_t>(cap_bytes)));
    size_t b_weights = std::max<size_t>(16u, Align256(static_cast<size_t>(cap_entries) * sizeof(uint32_t)));
    const size_t base_vram = b_segs + b_packed + b_idx + b_bytes + b_weights;

    const bool compact_candidate =
        (num_segs >= 4u && total_rows <= 0x7FFFFFFFULL && cap_bytes >= (32ULL << 20) &&
         cap_entries >= 131072ULL && cap_entries < static_cast<uint64_t>(kVNativeMaxLocalId));
    if (compact_candidate) {
        EnsureColdUploadVramHeadroom(base_vram);
    } else {
        EvictStoreForBudgetOutsideLock(base_vram);
    }

    if (!StoreAllocWithEvict(&col->d_segs, b_segs) ||
        !StoreAllocWithEvict(&col->d_packed, b_packed) ||
        !StoreAllocWithEvict(&col->d_idx, b_idx) ||
        !StoreAllocWithEvict(&col->d_bytes, b_bytes) ||
        !StoreAllocWithEvict(&col->d_local_weights, b_weights)) {
        return nullptr;
    }

    size_t est_uncomp_total = 0u;
    for (uint32_t i = 0u; i < num_segs; ++i) {
        if (chunks[i].validity_mode != TZDB_VAL_ALL_NULL) {
            est_uncomp_total += static_cast<size_t>(tzdb_align_up_u64(
                std::max<uint64_t>(chunks[i].uncompressed_bytes, chunks[i].compressed_bytes), 4096u));
        }
    }
    const size_t want_slot = std::min<size_t>(
        tenzza::runtime::fast_pool::DefaultPinnedSlotBytes(),
        std::max<size_t>(8ULL << 20, est_uncomp_total * 2u + (2ULL << 20)));
    tenzza::runtime::fast_pool::PinnedSlotLease lease = tenzza::runtime::fast_pool::AcquirePinnedSlot(want_slot, true);
    if (!lease.valid) return nullptr;

    // Partition chunks into waves matching one-third of the acquired PinnedSlotLease so the
    // 3-slot ring (NVMe N+2 || H2D N+1 || GPU outer-decomp + decode + bitpack N) borrows straight
    // from PinnedSlotLease with ZERO extra hipHostMalloc and ZERO per-wave sync!
    const size_t kMaxWaveBytes =
        (lease.bytes >= (256ULL << 20)) ? (80ULL << 20)
        : (lease.bytes >= (128ULL << 20)) ? (40ULL << 20)
        : (lease.bytes >= (64ULL << 20)) ? (20ULL << 20)
        : (lease.bytes >= (32ULL << 20)) ? (10ULL << 20)
        : (lease.bytes >= (16ULL << 20)) ? (5ULL << 20)
                                         : (3ULL << 20);
    struct WaveRange {
        uint32_t c0;
        uint32_t c1;
        size_t need_buf;
        uint64_t wave_rows;
    };
    std::vector<WaveRange> waves;
    size_t max_slot_bytes = 0u;
    uint32_t max_wave_segs = 0u;
    for (uint32_t c0 = 0u; c0 < num_segs;) {
        uint32_t c1 = c0;
        size_t w_bytes = 0u;
        uint64_t w_rows = 0ULL;
        while (c1 < num_segs) {
            const auto &c = chunks[c1];
            const size_t u = (c.validity_mode == TZDB_VAL_ALL_NULL)
                                 ? 0u
                                 : static_cast<size_t>(tzdb_align_up_u64(c.uncompressed_bytes, 4096u));
            const size_t k = (c.validity_mode == TZDB_VAL_ALL_NULL)
                                 ? 0u
                                 : static_cast<size_t>(tzdb_align_up_u64(c.compressed_bytes, 4096u));
            const size_t add = std::max<size_t>(u, k) + 8192u;
            if (c1 > c0 && w_bytes + add > kMaxWaveBytes) {
                break;
            }
            w_bytes += add;
            w_rows += static_cast<uint64_t>(c.row_count);
            ++c1;
        }
        const size_t need = tzdb_align_up_u64(std::max<size_t>(4096u, w_bytes + 65536u), 4096u);
        waves.push_back(WaveRange{c0, c1, need, w_rows});
        if (need > max_slot_bytes) max_slot_bytes = need;
        if (c1 - c0 > max_wave_segs) max_wave_segs = c1 - c0;
        c0 = c1;
    }

    const int num_ring_slots =
        (waves.size() >= static_cast<size_t>(kVNativePipeRingSlots))
            ? kVNativePipeRingSlots
            : std::max<int>(1, static_cast<int>(waves.size()));

    // Check whether all chunks provide exact dict_entries/total_dict_bytes metadata so the
    // 4-stage zero-per-wave-sync compressed pipeline can defer VarcharBatchMetaOut readback once.
    bool all_can_skip_hdr = !has_fsst_chunks;
    for (uint32_t i = 0u; i < num_segs; ++i) {
        const auto &c = chunks[i];
        if (c.validity_mode == TZDB_VAL_ALL_NULL) continue;
        if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM ||
            c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
            if (c.dict_entries == 0u || (c.dict_entries > 2u && c.total_dict_bytes == 0u)) {
                all_can_skip_hdr = false;
                break;
            }
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            if (c.dict_entries != 2u || c.total_dict_bytes > c.uncompressed_bytes) {
                all_can_skip_hdr = false;
                break;
            }
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
            if (c.dict_entries != c.row_count + 1u || c.total_dict_bytes > c.uncompressed_bytes) {
                all_can_skip_hdr = false;
                break;
            }
        } else {
            all_can_skip_hdr = false;
            break;
        }
    }

    // Strict reverse-order RAII declaration:
    //   lease -> sess3_guard -> sess_guard -> ring -> d_src_extra -> pipe -> rs -> reader_thr/join_guard
    struct AsyncVarchar3Guard {
        void *sess = nullptr;
        ~AsyncVarchar3Guard() {
            if (sess) {
                TzdbVarcharAsync3Destroy(sess);
                sess = nullptr;
            }
        }
    } sess3_guard;
    if (all_can_skip_hdr) {
        sess3_guard.sess = TzdbVarcharAsync3Begin(max_wave_segs, num_segs, lease.stream);
        if (!sess3_guard.sess) return nullptr;
    }

    struct AsyncVarcharSessionGuard {
        void *sess = nullptr;
        ~AsyncVarcharSessionGuard() {
            if (sess) {
                TzdbVarcharAsyncDestroy(sess);
                sess = nullptr;
            }
        }
    } sess_guard;
    if (!all_can_skip_hdr && !has_fsst_chunks) {
        sess_guard.sess = TzdbVarcharAsyncBegin(max_wave_segs, static_cast<void *>(lease.stream));
        if (!sess_guard.sess) return nullptr;
    }

    if (hipMemsetAsync(col->d_local_weights, 0, b_weights, lease.stream) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }

    struct PinnedRing3 {
        uint8_t *buf[kVNativePipeRingSlots] = {nullptr, nullptr, nullptr};
        int nslots = 1;
        size_t cap = 0u;
        bool owned = false;
        bool Init(size_t bytes, int n_slots, uint8_t *pool_pinned, size_t pool_bytes) {
            nslots = std::max<int>(1, std::min<int>(n_slots, kVNativePipeRingSlots));
            const size_t slice =
                (pool_bytes / static_cast<size_t>(nslots)) & ~static_cast<size_t>(4095u);
            if (pool_pinned != nullptr && bytes <= slice) {
                for (int s = 0; s < nslots; ++s) {
                    buf[s] = pool_pinned + static_cast<size_t>(s) * slice;
                }
                cap = slice;
                owned = false;
                return true;
            }
            cap = bytes;
            owned = true;
            for (int s = 0; s < nslots; ++s) {
                if (hipHostMalloc(&buf[s], bytes, hipHostMallocNonCoherent) != hipSuccess) {
                    (void)hipGetLastError();
                    Free();
                    return false;
                }
            }
            return true;
        }
        void Free() {
            if (owned) {
                for (int s = 0; s < kVNativePipeRingSlots; ++s) {
                    if (buf[s]) {
                        (void)hipHostFree(buf[s]);
                        buf[s] = nullptr;
                    }
                }
            } else {
                for (int s = 0; s < kVNativePipeRingSlots; ++s) buf[s] = nullptr;
            }
            cap = 0u;
            owned = false;
        }
        ~PinnedRing3() { Free(); }
    } ring;
    if (!ring.Init(max_slot_bytes, num_ring_slots, lease.pinned, lease.bytes)) return nullptr;

    TempGpuBuf d_src_extra[kVNativePipeRingSlots];
    uint8_t *d_src[kVNativePipeRingSlots] = {nullptr, nullptr, nullptr};
    size_t d_src_cap[kVNativePipeRingSlots] = {0u, 0u, 0u};
    {
        const size_t slice_dev =
            (lease.device_staging_bytes / static_cast<size_t>(num_ring_slots)) &
            ~static_cast<size_t>(255u);
        const size_t want_dev = std::max<size_t>(256u, Align256(max_slot_bytes));
        if (lease.device_staging != nullptr && want_dev <= slice_dev) {
            for (int s = 0; s < num_ring_slots; ++s) {
                d_src[s] = lease.device_staging + static_cast<size_t>(s) * slice_dev;
                d_src_cap[s] = slice_dev;
            }
        } else {
            for (int s = 0; s < num_ring_slots; ++s) {
                if (s == 0 && lease.device_staging != nullptr &&
                    want_dev <= lease.device_staging_bytes) {
                    d_src[0] = lease.device_staging;
                    d_src_cap[0] = lease.device_staging_bytes;
                } else {
                    if (!d_src_extra[s].Alloc<uint8_t>(want_dev)) return nullptr;
                    d_src[s] = d_src_extra[s].As<uint8_t>();
                    d_src_cap[s] = d_src_extra[s].bytes;
                }
            }
        }
    }

    VNativeAsyncPipeLease pipe;
    if (!pipe.Acquire(lease.stream)) return nullptr;

    std::vector<::TzdbVarcharDecodedRgMeta> h_rg_meta(num_segs);
    uint64_t batch_bytes_off = 0ULL;
    uint64_t batch_entries_off = 0ULL;
    uint64_t batch_rows_off = 0ULL;
    bool slot_h2d_recorded[kVNativePipeRingSlots] = {false, false, false};
    bool slot_compute_pending[kVNativePipeRingSlots] = {false, false, false};

    {
        struct RingState {
            std::mutex mu;
            std::condition_variable cv;
            bool ready[kVNativePipeRingSlots] = {false, false, false};
            bool need_h2d_wait[kVNativePipeRingSlots] = {false, false, false};
            bool failed = false;
            bool abort = false;
            size_t wave_bytes[kVNativePipeRingSlots] = {0u, 0u, 0u};
            std::vector<::TzdbVarcharDecodeChunkDesc> wave_descs[kVNativePipeRingSlots];
        } rs;

        int reader_dev = 0;
        (void)hipGetDevice(&reader_dev);
        std::thread reader_thr([&, reader_dev]() {
            (void)hipSetDevice(reader_dev);
            for (size_t wi = 0u; wi < waves.size(); ++wi) {
                const int s = static_cast<int>(wi % static_cast<size_t>(num_ring_slots));
                bool wait_h2d = false;
                {
                    std::unique_lock<std::mutex> lk(rs.mu);
                    rs.cv.wait(lk, [&]() { return !rs.ready[s] || rs.abort; });
                    if (rs.abort) return;
                    wait_h2d = rs.need_h2d_wait[s];
                    rs.need_h2d_wait[s] = false;
                }
                if (wait_h2d) {
                    (void)hipEventSynchronize(pipe.h2d_done[s]);
                }
                const WaveRange &wr = waves[wi];
                const uint32_t wn = wr.c1 - wr.c0;
                std::vector<::TzdbVarcharDecodeChunkDesc> descs(wn);
                for (uint32_t k = 0u; k < wn; ++k) {
                    descs[k] = chunks[wr.c0 + k];
                }
                size_t got_bytes = 0u;
                const int rrc = wave_read_fn(wave_ctx, wr.c0, wr.c1, ring.buf[s], ring.cap,
                                             descs.data(), &got_bytes);
                {
                    std::lock_guard<std::mutex> lk(rs.mu);
                    if (rrc != 0 || got_bytes > ring.cap) {
                        rs.failed = true;
                        rs.ready[s] = true;
                        rs.cv.notify_all();
                        return;
                    }
                    rs.wave_descs[s] = std::move(descs);
                    rs.wave_bytes[s] = got_bytes;
                    rs.ready[s] = true;
                    rs.cv.notify_all();
                }
            }
        });

        struct ThreadJoinGuard {
            std::thread &t;
            RingState &rs;
            ~ThreadJoinGuard() {
                {
                    std::lock_guard<std::mutex> lk(rs.mu);
                    rs.abort = true;
                    rs.cv.notify_all();
                }
                if (t.joinable()) t.join();
            }
        } join_guard{reader_thr, rs};

        for (size_t wi = 0u; wi < waves.size(); ++wi) {
            const int s = static_cast<int>(wi % static_cast<size_t>(num_ring_slots));
            size_t got_bytes = 0u;
            std::vector<::TzdbVarcharDecodeChunkDesc> batch_descs;
            {
                std::unique_lock<std::mutex> lk(rs.mu);
                rs.cv.wait(lk, [&]() { return rs.ready[s]; });
                if (rs.failed) return nullptr;
                got_bytes = rs.wave_bytes[s];
                batch_descs = std::move(rs.wave_descs[s]);
            }

            const WaveRange &wr = waves[wi];
            const uint32_t batch_n = wr.c1 - wr.c0;
            const size_t need_src = std::max<size_t>(256u, Align256(got_bytes));

            // Wait ONLY for wave (wi - num_ring_slots) on slot `s`; earlier waves stay overlapped.
            if (slot_compute_pending[s]) {
                if (hipEventSynchronize(pipe.compute_done[s]) != hipSuccess) {
                    (void)hipGetLastError();
                    return nullptr;
                }
                slot_compute_pending[s] = false;
            }

            if (need_src > d_src_cap[s]) {
                if (hipStreamSynchronize(pipe.copy_stream) != hipSuccess ||
                    hipStreamSynchronize(lease.stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return nullptr;
                }
                for (int k = 0; k < kVNativePipeRingSlots; ++k) slot_compute_pending[k] = false;
                d_src_extra[s].Reset();
                if (!d_src_extra[s].Alloc<uint8_t>(need_src)) return nullptr;
                d_src[s] = d_src_extra[s].As<uint8_t>();
                d_src_cap[s] = d_src_extra[s].bytes;
            }

            pipe.MarkDirty();
            if (has_fsst_chunks) {
                if (hipStreamSynchronize(lease.stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return nullptr;
                }
                for (int k = 0; k < kVNativePipeRingSlots; ++k) slot_compute_pending[k] = false;
                if (got_bytes > 0u &&
                    hipMemcpyAsync(d_src[s], ring.buf[s], got_bytes, hipMemcpyHostToDevice,
                                   lease.stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return nullptr;
                }
                ::TzdbVarcharDecodedBatchOut bout{};
                bout.d_bytes = col->d_bytes + batch_bytes_off;
                bout.bytes_cap = static_cast<size_t>(cap_bytes - batch_bytes_off);
                bout.d_dict_ends = col->d_idx + batch_entries_off;
                bout.dict_ends_cap = static_cast<size_t>(cap_entries - batch_entries_off);
                bout.d_codes = reinterpret_cast<uint32_t *>(col->d_packed) + batch_rows_off;
                bout.codes_cap = static_cast<size_t>(total_rows - batch_rows_off);
                bout.d_dict_weights = col->d_local_weights + batch_entries_off;
                bout.out_rg_meta = h_rg_meta.data() + wr.c0;
                const int32_t dec_rc = tenzza_tzdb_decode_varchar_batch(
                    batch_descs.data(), batch_n, d_src[s], got_bytes, &bout,
                    TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE,
                    static_cast<void *>(lease.stream));
                if (dec_rc != TENZZA_CODEC_OK) return nullptr;
                {
                    std::lock_guard<std::mutex> lk(rs.mu);
                    rs.need_h2d_wait[s] = false;
                    rs.ready[s] = false;
                    rs.cv.notify_all();
                }
            } else if (sess3_guard.sess != nullptr) {
                // 4-stage zero-sync async pipeline for BOTH uncompressed AND compressed-outer
                // (LZ4/RANS/LZ4_RANS/Snappy/Zstd) VARCHAR waves:
                //   NVMe N+2 || H2D N+1 (copy_stream) || GPU outer-decomp + inner-decode +
                //   bitpack N (lease.stream) || release N-1
                if (got_bytes > 0u) {
                    if (hipMemcpyAsync(d_src[s], ring.buf[s], got_bytes, hipMemcpyHostToDevice,
                                       pipe.copy_stream) != hipSuccess ||
                        hipEventRecord(pipe.h2d_done[s], pipe.copy_stream) != hipSuccess ||
                        hipStreamWaitEvent(lease.stream, pipe.h2d_done[s], 0u) != hipSuccess) {
                        (void)hipGetLastError();
                        return nullptr;
                    }
                    slot_h2d_recorded[s] = true;
                }

                int32_t dec_rc = TENZZA_CODEC_ERR_DEVICE;
                for (int attempt = 0; attempt < 32; ++attempt) {
                    dec_rc = TzdbVarcharAsync3EnqueueWave(
                        sess3_guard.sess, s, wr.c0, batch_descs.data(), batch_n, d_src[s],
                        ring.buf[s], got_bytes, seg_bw.data() + wr.c0,
                        seg_packed_off.data() + wr.c0, col->d_bytes + batch_bytes_off,
                        static_cast<size_t>(cap_bytes - batch_bytes_off),
                        col->d_idx + batch_entries_off,
                        static_cast<size_t>(cap_entries - batch_entries_off), col->d_packed,
                        col->d_local_weights + batch_entries_off, h_rg_meta.data() + wr.c0,
                        lease.stream);
                    if (dec_rc != TENZZA_CODEC_ERR_DEVICE) break;
                    if (attempt == 0) {
                        DrainAllIdleScratchPools(0);
                        continue;
                    }
                    std::vector<std::shared_ptr<void>> garbage;
                    bool evicted = false;
                    {
                        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(
                            tenzza::runtime::lock_order::kStoreMu);
                        std::unique_lock<std::shared_mutex> lk(Store().mu);
                        evicted = Store().EvictOneOldestLocked(garbage);
                    }
                    garbage.clear();
                    if (!evicted) break;
                }
                if (dec_rc != TENZZA_CODEC_OK) return nullptr;

                if (hipEventRecord(pipe.compute_done[s], lease.stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return nullptr;
                }
                slot_compute_pending[s] = true;

                // Release pinned slot immediately; reader_thr waits only on h2d_done[s].
                {
                    std::lock_guard<std::mutex> lk(rs.mu);
                    rs.need_h2d_wait[s] = (got_bytes > 0u);
                    rs.ready[s] = false;
                    rs.cv.notify_all();
                }
            } else {
                // Fallback for synthetic chunks lacking exact dict_entries/total_dict_bytes hints.
                bool wave_all_none = true;
                for (uint32_t k = 0u; k < batch_n; ++k) {
                    if (batch_descs[k].validity_mode != TZDB_VAL_ALL_NULL &&
                        batch_descs[k].uncompressed_bytes > 0u &&
                        batch_descs[k].outer_codec != TENZZA_CODEC_NONE) {
                        wave_all_none = false;
                        break;
                    }
                }
                if (wave_all_none) {
                    if (got_bytes > 0u) {
                        if (hipMemcpyAsync(d_src[s], ring.buf[s], got_bytes, hipMemcpyHostToDevice,
                                           pipe.copy_stream) != hipSuccess ||
                            hipEventRecord(pipe.h2d_done[s], pipe.copy_stream) != hipSuccess ||
                            hipStreamWaitEvent(lease.stream, pipe.h2d_done[s], 0u) != hipSuccess) {
                            (void)hipGetLastError();
                            return nullptr;
                        }
                        slot_h2d_recorded[s] = true;
                    }
                    bool did_sync = false;
                    const int32_t dec_rc = TzdbVarcharAsyncEnqueueWave(
                        sess_guard.sess, s, batch_descs.data(), batch_n, d_src[s], ring.buf[s],
                        got_bytes, seg_bw.data() + wr.c0, seg_packed_off.data() + wr.c0,
                        col->d_bytes + batch_bytes_off,
                        static_cast<size_t>(cap_bytes - batch_bytes_off),
                        col->d_idx + batch_entries_off,
                        static_cast<size_t>(cap_entries - batch_entries_off), col->d_packed,
                        col->d_local_weights + batch_entries_off, h_rg_meta.data() + wr.c0,
                        /*weights_prezeroed=*/true, &did_sync);
                    if (dec_rc != TENZZA_CODEC_OK) return nullptr;
                    if (hipEventRecord(pipe.compute_done[s], lease.stream) != hipSuccess) {
                        (void)hipGetLastError();
                        return nullptr;
                    }
                    slot_compute_pending[s] = true;
                    {
                        std::lock_guard<std::mutex> lk(rs.mu);
                        rs.need_h2d_wait[s] = (got_bytes > 0u);
                        rs.ready[s] = false;
                        rs.cv.notify_all();
                    }
                } else {
                    if (hipStreamSynchronize(lease.stream) != hipSuccess) {
                        (void)hipGetLastError();
                        return nullptr;
                    }
                    for (int k = 0; k < kVNativePipeRingSlots; ++k) slot_compute_pending[k] = false;
                    if (got_bytes > 0u) {
                        if (hipMemcpyAsync(d_src[s], ring.buf[s], got_bytes, hipMemcpyHostToDevice,
                                           lease.stream) != hipSuccess) {
                            (void)hipGetLastError();
                            return nullptr;
                        }
                    }
                    bool did_sync = false;
                    const int32_t dec_rc = TzdbVarcharAsyncEnqueueWave(
                        sess_guard.sess, s, batch_descs.data(), batch_n, d_src[s], ring.buf[s],
                        got_bytes, seg_bw.data() + wr.c0, seg_packed_off.data() + wr.c0,
                        col->d_bytes + batch_bytes_off,
                        static_cast<size_t>(cap_bytes - batch_bytes_off),
                        col->d_idx + batch_entries_off,
                        static_cast<size_t>(cap_entries - batch_entries_off), col->d_packed,
                        col->d_local_weights + batch_entries_off, h_rg_meta.data() + wr.c0,
                        /*weights_prezeroed=*/false, &did_sync);
                    if (dec_rc != TENZZA_CODEC_OK) return nullptr;
                    {
                        std::lock_guard<std::mutex> lk(rs.mu);
                        rs.need_h2d_wait[s] = false;
                        rs.ready[s] = false;
                        rs.cv.notify_all();
                    }
                }
            }

            uint64_t wave_bytes_end = 0ULL;
            uint64_t add_entries = 0ULL;
            uint64_t add_rows = 0ULL;
            for (uint32_t k = 0u; k < batch_n; ++k) {
                const uint32_t seg_idx = wr.c0 + k;
                auto &m = h_rg_meta[seg_idx];
                const uint8_t bw = seg_bw[seg_idx];
                const uint64_t max_allowed_entries =
                    (bw == 0u) ? 1ULL : ((bw >= 32u) ? (1ULL << 32u) : (1ULL << bw));
                if (static_cast<uint64_t>(m.dict_entries) > max_allowed_entries) {
                    return nullptr;
                }
                const uint64_t local_end =
                    tzdb_align_up_u64(m.bytes_off + static_cast<uint64_t>(m.bytes_len), 16u);
                if (local_end > wave_bytes_end) wave_bytes_end = local_end;
                m.bytes_off += batch_bytes_off;
                m.dict_ends_off += batch_entries_off;
                m.codes_off += batch_rows_off;
                add_entries += static_cast<uint64_t>(m.dict_entries);
                add_rows += static_cast<uint64_t>(m.row_count);
            }
            batch_bytes_off = tzdb_align_up_u64(batch_bytes_off + wave_bytes_end, 16u);
            batch_entries_off += add_entries;
            batch_rows_off += add_rows;
        }
    }

    if (batch_rows_off != total_rows) return nullptr;

    // Single final sync + D2H readback of deferred per-RG VarcharBatchMetaOut + error flags.
    if (sess3_guard.sess != nullptr) {
        bool need_hdr_fallback = false;
        const int32_t fin_rc = TzdbVarcharAsync3FinishAndSync(
            sess3_guard.sess, num_segs, h_rg_meta.data(), &need_hdr_fallback, lease.stream);
        if (fin_rc != TENZZA_CODEC_OK) return nullptr;
    }

    std::vector<uint8_t> h_is_raw(num_segs, 0u);
    bool all_sorted_lex = (num_segs > 0u);
    uint64_t seg_row_cursor = 0ULL;
    for (uint32_t s = 0u; s < num_segs; ++s) {
        const auto &c = chunks[s];
        const auto &m = h_rg_meta[s];
        if (m.dict_entries == 0u || m.dict_entries >= kVNativeMaxLocalId) return nullptr;

        VarcharNativeSegDesc &d = col->h_segs[s];
        d = VarcharNativeSegDesc{};
        d.row_start = seg_row_cursor;
        d.row_count = m.row_count;
        d.encoding = TENZZA_VNATIVE_SEG_LOCAL_DICT;
        d.bit_width = seg_bw[s];
        d.has_symtable = 0u;
        d.seg_has_null = (m.has_null != 0u || c.validity_mode == TZDB_VAL_ALL_NULL) ? 1u : 0u;
        d.valid_kind = (c.validity_mode == TZDB_VAL_ALL_NULL)
                           ? static_cast<uint8_t>(TENZZA_VALID_ALL_NULL)
                           : static_cast<uint8_t>(TENZZA_VALID_ALL_VALID);
        d.num_entries = m.dict_entries;
        d.empty_code = m.empty_code;
        d.fsst_seg_id = 0xFFFFFFFFu;
        d.is_sorted_lex = ((c.validity_mode == TZDB_VAL_ALL_NULL && m.dict_entries == 1u) ||
                           (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT && m.dict_entries <= 2u) ||
                           (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT))
                              ? 1u
                              : 0u;
        if (d.is_sorted_lex == 0u) all_sorted_lex = false;
        d.packed_off = seg_packed_off[s];
        d.packed_bytes = seg_packed_bytes[s];
        d.idx_off = m.dict_ends_off;
        d.idx_count = m.dict_entries;
        d.bytes_off = m.bytes_off;
        d.bytes_len = m.bytes_len;
        d.weights_off = m.dict_ends_off;
        d.fsst_row_off = 0ULL;
        d.valid_off = 0ULL;
        d.valid_bytes = 0u;
        if (c.validity_mode != TZDB_VAL_ALL_NULL && (c.inner_codec == TZDB_INNER_VARCHAR_RAW || c.inner_codec == TZDB_INNER_VARCHAR_FSST)) {
            h_is_raw[s] = 1u;
        }
        seg_row_cursor += static_cast<uint64_t>(m.row_count);
    }
    col->all_segs_sorted_lex = all_sorted_lex;

    // Ensure copy_stream finished reading lease.pinned before reusing lease.pinned for segs/stats.
    for (int s = 0; s < kVNativePipeRingSlots; ++s) {
        if (slot_h2d_recorded[s]) {
            if (hipEventSynchronize(pipe.h2d_done[s]) != hipSuccess) {
                (void)hipGetLastError();
                return nullptr;
            }
        }
    }

    TempGpuBuf aux;
    const size_t aux_bytes = 512u + Align256(static_cast<size_t>(num_segs));
    uint8_t *aux_dev_ptr = nullptr;
    size_t aux_dev_cap = 0u;
    if (lease.device_staging != nullptr && aux_bytes <= lease.device_staging_bytes) {
        // Safe to reuse lease.device_staging on lease.stream (FIFO ordered after all wave kernels,
        // and copy_stream already completed all H2D copies above).
        aux_dev_ptr = lease.device_staging;
        aux_dev_cap = lease.device_staging_bytes;
    } else {
        aux.sync_stream = lease.stream;
        if (!aux.Alloc<uint8_t>(aux_bytes)) return nullptr;
        aux_dev_ptr = aux.As<uint8_t>();
        aux_dev_cap = aux.bytes;
    }
    BumpAlloc aba(aux_dev_ptr, aux_dev_cap);
    uint64_t *d_stats = aba.Alloc<uint64_t>(2u);
    uint8_t *d_is_raw = aba.Alloc<uint8_t>(num_segs);
    if (!d_stats || !d_is_raw) return nullptr;

    const size_t segs_h2d_bytes = static_cast<size_t>(num_segs) * sizeof(VarcharNativeSegDesc);
    const size_t raw_h2d_bytes = static_cast<size_t>(num_segs);
    const size_t stage_off = 256u; // Keep [0..256) reserved for pinned D2H h_stats + h_err readback.
    const void *segs_src = col->h_segs.data();
    const void *raw_src = h_is_raw.data();
    if (lease.pinned != nullptr &&
        stage_off + Align256(segs_h2d_bytes) + raw_h2d_bytes <= lease.bytes) {
        uint8_t *p_segs = lease.pinned + stage_off;
        uint8_t *p_raw = p_segs + Align256(segs_h2d_bytes);
        std::memcpy(p_segs, col->h_segs.data(), segs_h2d_bytes);
        std::memcpy(p_raw, h_is_raw.data(), raw_h2d_bytes);
        segs_src = p_segs;
        raw_src = p_raw;
    }
    if (hipMemcpyAsync(col->d_segs, segs_src, segs_h2d_bytes, hipMemcpyHostToDevice,
                       lease.stream) != hipSuccess ||
        hipMemsetAsync(d_stats, 0, 2u * sizeof(uint64_t), lease.stream) != hipSuccess ||
        hipMemcpyAsync(d_is_raw, raw_src, raw_h2d_bytes, hipMemcpyHostToDevice, lease.stream) !=
            hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }

    const uint32_t grid = std::min<uint32_t>(num_segs, 4096u);
    SumTzdbVarcharNullEmptyKernel<<<grid, 256, 0, lease.stream>>>(
        col->d_segs, d_is_raw, num_segs, col->d_idx, col->d_local_weights, d_stats);

    uint64_t *h_stats = reinterpret_cast<uint64_t *>(lease.pinned);
    uint32_t *h_err = reinterpret_cast<uint32_t *>(lease.pinned + 32u);
    *h_err = 0u;
    uint32_t *d_err = sess_guard.sess ? TzdbVarcharAsyncErrDevPtr(sess_guard.sess) : nullptr;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_stats, d_stats, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost,
                       lease.stream) != hipSuccess ||
        (d_err != nullptr &&
         hipMemcpyAsync(h_err, d_err, sizeof(uint32_t), hipMemcpyDeviceToHost, lease.stream) !=
             hipSuccess) ||
        hipStreamSynchronize(lease.stream) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }

    if (sess_guard.sess) TzdbVarcharAsyncMarkSynced(sess_guard.sess);
    pipe.ClearDirty();
    aux.sync_stream = nullptr;
    if (*h_err != 0u) return nullptr;

    col->empty_rows = h_stats[0];
    col->null_rows = h_stats[1];
    col->has_null = (col->null_rows > 0ULL);
    col->total_local_entries = batch_entries_off;
    col->packed_bytes = static_cast<size_t>(total_packed_bytes);
    col->idx_count = static_cast<size_t>(batch_entries_off);
    col->bytes_len = static_cast<size_t>(batch_bytes_off);
    col->valid_bytes = 0u;
    col->local_weights_bytes = b_weights;
    col->vram_bytes = b_segs + b_packed + b_idx + b_bytes + b_weights;

    CompactTzdbVarcharLocalDictsIfBeneficial(*col, lease.stream);

    compressed_segs_out = static_cast<uint64_t>(num_segs);
    return col;
}

int StoreUploadTzdbVarcharStream(TenzzaColKey key, const ::TzdbVarcharDecodeChunkDesc *chunks,
                                 uint32_t num_chunks, uint64_t total_rows, int32_t has_null,
                                 TzdbVarcharWaveReadFn wave_read_fn, void *wave_ctx) {
    if (!chunks || num_chunks == 0u || total_rows == 0ULL || !wave_read_fn) return -1;
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    uint64_t comp_segs = 0ULL;
    auto col = BuildTzdbVarcharNativeCompColStream(chunks, num_chunks, total_rows, has_null,
                                                   /*attach_hash_idx=*/true, wave_read_fn,
                                                   wave_ctx, comp_segs);
    if (!col) return -1;

    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = TENZZA_COL_VARCHAR_NATIVE_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->vnative = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry), comp_segs);
    flight.MarkSuccess();
    return 0;
}


void WarmupVarcharNativeModule(hipStream_t stream) {
    WarmupVarcharNativeNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
    WarmupVarcharNativeUploadModule(stream);
}

} // namespace tenzza::storage::internal
