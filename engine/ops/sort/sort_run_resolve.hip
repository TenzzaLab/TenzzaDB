// SPDX-License-Identifier: Apache-2.0
// Localized >7B equal-prefix VARCHAR run tie-breaking and general multi-key MergeSort fallback.
// Portable NVIDIA CUDA + AMD ROCm HIP.

#include "ops/sort/sort_internal.hpp"

namespace tenzza::sort {
namespace {

template <typename CompareOp>
__device__ __forceinline__ bool SameLongVarcharPrefixRun(const SortKeyColDev *keys,
                                                         const CompareOp &cmp, uint32_t lk,
                                                         uint32_t slot_a, uint32_t slot_b,
                                                         uint8_t check_prefix12) {
    const SortKeyColDev &vcol = keys[lk];
    const uint32_t ra = ResolveSlotRow(vcol, slot_a), rb = ResolveSlotRow(vcol, slot_b);
    if (!RowValidCol(vcol, slot_a, ra) || !RowValidCol(vcol, slot_b, rb)) return false;
    const uint64_t pa = vcol.radix257_keys[slot_a] & kRadix257Mask57;
    const uint64_t pb = vcol.radix257_keys[slot_b] & kRadix257Mask57;
    if (pa != pb || (pa % kRadix257Base) == 0ULL) return false;
    if (check_prefix12 != 0u) {
        const uint8_t *ba = nullptr, *bb = nullptr;
        uint32_t la = 0u, lb = 0u;
        if (vcol.is_flex_str != 0u) {
            const uint64_t *sym_a = nullptr, *sym_b = nullptr;
            const uint8_t *slen_a = nullptr, *slen_b = nullptr;
            const auto sa = tenzza::storage::internal::ReadFlexStrRowDev(vcol.flex_str, ra, sym_a, slen_a);
            const auto sb = tenzza::storage::internal::ReadFlexStrRowDev(vcol.flex_str, rb, sym_b, slen_b);
            if (!sa.is_fsst && !sb.is_fsst) {
                if (sa.len < 12u || sb.len < 12u) return false;
                for (uint32_t i = kRadix257Bytes; i < 12u; ++i) {
                    if (sa.ptr[i] != sb.ptr[i]) return false;
                }
            }
        } else {
            ResolveVarcharSpan(vcol, ra, ba, la);
            ResolveVarcharSpan(vcol, rb, bb, lb);
            if (la < 12u || lb < 12u) return false;
            for (uint32_t i = kRadix257Bytes; i < 12u; ++i) {
                if (ba[i] != bb[i]) return false;
            }
        }
    }
    for (uint32_t k = 0u; k < lk; ++k) {
        const SortKeyColDev &col = keys[k];
        const uint32_t r0 = ResolveSlotRow(col, slot_a), r1 = ResolveSlotRow(col, slot_b);
        const bool va = RowValidCol(col, slot_a, r0), vb = RowValidCol(col, slot_b, r1);
        if (va != vb || (va && cmp.CompareKeyValue(col, slot_a, slot_b, r0, r1) != 0)) return false;
    }
    return true;
}

template <typename CompareOp>
__global__ void ResolveSmallRunsAndMarkLargeKernel(
    const uint32_t *d_in, uint32_t *d_out, uint64_t sort_n, uint64_t slice_begin, uint64_t slice_end,
    const SortKeyColDev *d_keys, uint32_t lk, uint8_t check_prefix12, CompareOp cmp,
    uint32_t *d_large_s, uint32_t *d_large_e, uint32_t *d_s_cnt, uint32_t *d_e_cnt,
    uint32_t max_large) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint64_t *r257 = d_keys[lk].radix257_keys;
    const uint64_t need_flag = (check_prefix12 != 0u) ? kFlexGt12Flag : kFlexLongFlag;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < sort_n; i += stride) {
        const uint32_t cur_s = d_in[i];
        const bool sp = (i > 0ULL) && SameLongVarcharPrefixRun(d_keys, cmp, lk, d_in[i - 1ULL], cur_s, check_prefix12);
        const bool sn = (i + 1ULL < sort_n) && SameLongVarcharPrefixRun(d_keys, cmp, lk, cur_s, d_in[i + 1ULL], check_prefix12);
        if (!sp && sn) {
            uint32_t buf[kSmallRunMaxLen];
            buf[0] = cur_s;
            bool any_long = (r257[cur_s] & need_flag) != 0ULL;
            uint32_t len = 1u;
            while (len <= kSmallRunMaxLen && i + len < sort_n) {
                const uint32_t nxt = d_in[i + len];
                if (!SameLongVarcharPrefixRun(d_keys, cmp, lk, cur_s, nxt, check_prefix12)) break;
                if (len < kSmallRunMaxLen) {
                    buf[len] = nxt;
                    if ((r257[nxt] & need_flag) != 0ULL) any_long = true;
                }
                ++len;
            }
            if (len <= kSmallRunMaxLen) {
                if (any_long && i + len > slice_begin && i < slice_end) {
                    for (uint32_t a = 1u; a < len; ++a) {
                        const uint32_t ks = buf[a];
                        uint32_t b = a;
                        while (b > 0u && cmp(ks, buf[b - 1u])) { buf[b] = buf[b - 1u]; --b; }
                        buf[b] = ks;
                    }
                    for (uint32_t a = 0u; a < len; ++a) d_out[i + a] = buf[a];
                }
            } else {
                const uint32_t pos = atomicAdd(d_s_cnt, 1u);
                if (pos < max_large) d_large_s[pos] = static_cast<uint32_t>(i);
            }
        }
        if (sp && !sn) {
            uint32_t back = 1u;
            while (back <= kSmallRunMaxLen && i >= back && SameLongVarcharPrefixRun(d_keys, cmp, lk, d_in[i - back], cur_s, check_prefix12)) ++back;
            if (back > kSmallRunMaxLen) {
                const uint32_t pos = atomicAdd(d_e_cnt, 1u);
                if (pos < max_large) d_large_e[pos] = static_cast<uint32_t>(i + 1ULL);
            }
        }
    }
}

template <typename CompareOp>
__global__ void SortMediumRunsBitonicKernel(uint32_t *d_slots, const uint32_t *d_starts,
                                            const uint32_t *d_ends, uint32_t num_runs,
                                            uint64_t slice_begin, uint64_t slice_end,
                                            const uint64_t *r257_lk, uint64_t need_flag,
                                            CompareOp cmp, uint32_t *d_giant_s,
                                            uint32_t *d_giant_e, uint32_t *d_giant_cnt,
                                            uint32_t max_giants) {
    __shared__ uint32_t s_slots[kMedRunMaxLen];
    __shared__ uint32_t s_any_long;
    const uint32_t tid = threadIdx.x;
    for (uint32_t r = blockIdx.x; r < num_runs; r += gridDim.x) {
        const uint32_t s = d_starts[r], e = d_ends[r];
        if (e <= s || e <= slice_begin || s >= slice_end) continue;
        const uint32_t len = e - s;
        if (len > kMedRunMaxLen) {
            if (tid == 0u) {
                const uint32_t pos = atomicAdd(d_giant_cnt, 1u);
                if (pos < max_giants) { d_giant_s[pos] = s; d_giant_e[pos] = e; }
            }
            continue;
        }
        uint32_t P = 64u;
        while (P < len) P <<= 1u;
        if (tid == 0u) s_any_long = 0u;
        __syncthreads();
        uint32_t l_long = 0u;
        for (uint32_t i = tid; i < P; i += kBlockThreads) {
            if (i < len) {
                const uint32_t sl = d_slots[s + i];
                s_slots[i] = sl;
                if ((r257_lk[sl] & need_flag) != 0ULL) l_long = 1u;
            } else {
                s_slots[i] = 0xFFFFFFFFu;
            }
        }
        if (l_long != 0u) atomicOr(&s_any_long, 1u);
        __syncthreads();
        if (s_any_long == 0u) continue;
        for (uint32_t k = 2u; k <= P; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint32_t i = tid; i < P; i += kBlockThreads) {
                    const uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        const uint32_t a = s_slots[i], b = s_slots[ixj];
                        auto less_s = [&](uint32_t x, uint32_t y) -> bool {
                            if (x == 0xFFFFFFFFu) return false;
                            if (y == 0xFFFFFFFFu) return true;
                            return cmp(x, y);
                        };
                        if (((i & k) == 0u) ? less_s(b, a) : less_s(a, b)) { s_slots[i] = b; s_slots[ixj] = a; }
                    }
                }
                __syncthreads();
            }
        }
        for (uint32_t i = tid; i < len; i += kBlockThreads) d_slots[s + i] = s_slots[i];
        __syncthreads();
    }
}

__global__ void CheckRunAnyLongKernel(const uint32_t *d_slots, const uint64_t *r257_lk,
                                      uint64_t need_flag, uint32_t start, uint32_t len,
                                      uint32_t *d_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < len; i += stride) {
        if ((r257_lk[d_slots[start + i]] & need_flag) != 0ULL) { atomicOr(d_flag, 1u); return; }
    }
}


} // namespace

int32_t ResolveLongVarcharFullSort(uint32_t *&d_cur, uint32_t *&d_nxt, uint64_t *d_rad_in,
                                   uint64_t *d_rad_out, void *d_temp, size_t temp_alloc,
                                   uint32_t *d_aux_flags, uint8_t *h_meta, size_t /*h_meta_cap*/,
                                   const SortKeyColDev *keys_host, SortKeyColDev *d_keys_desc,
                                   uint32_t num_keys, const uint32_t *h_has_long_per_key,
                                   uint64_t sort_n, uint64_t slice_begin, uint64_t slice_end,
                                   MultiKeyRowCompare cmp, hipStream_t stream,
                                   const uint32_t *h_suffix12_done) {
    const size_t keys_bytes = num_keys * sizeof(SortKeyColDev);
    std::memcpy(h_meta, keys_host, keys_bytes);
    if (HipFail(hipMemcpyAsync(d_keys_desc, h_meta, keys_bytes, hipMemcpyHostToDevice, stream))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    const uint32_t max_large = static_cast<uint32_t>(sort_n / (kSmallRunMaxLen + 1u) + 2u);
    const uint32_t max_giants = static_cast<uint32_t>(sort_n / (kMedRunMaxLen + 1u) + 2u);
    uint32_t *d_large_s = reinterpret_cast<uint32_t *>(d_rad_in);
    uint32_t *d_large_e = d_large_s + max_large;
    uint32_t *d_sorted_s = reinterpret_cast<uint32_t *>(d_rad_out);
    uint32_t *d_sorted_e = d_sorted_s + max_large;
    uint32_t *d_giant_s = d_large_s, *d_giant_e = d_large_s + max_giants;
    auto *h_cnts = reinterpret_cast<uint32_t *>(h_meta + AlignUp(keys_bytes, 64u));
    const uint32_t grid = GridBlocksFor(sort_n);

    ScopedSortDevBufs giant_bufs;
    void *d_giant_temp = nullptr;
    size_t giant_temp_cap = 0u;
    auto ensure_tmp = [&](size_t need, void *&ptr_out, size_t &cap_out) -> bool {
        if (need <= temp_alloc) { ptr_out = d_temp; cap_out = temp_alloc; return true; }
        if (need > giant_temp_cap) {
            d_giant_temp = giant_bufs.AllocBytes(AlignUp(need));
            if (!d_giant_temp) return false;
            giant_temp_cap = AlignUp(need);
        }
        ptr_out = d_giant_temp; cap_out = giant_temp_cap;
        return true;
    };
    auto d2h_sync = [&](void *dst, const void *src, size_t bytes) -> bool {
        return !HipFail(hipGetLastError()) &&
               !HipFail(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream)) &&
               !HipFail(hipStreamSynchronize(stream));
    };

    for (uint32_t lk = 0u; lk < num_keys; ++lk) {
        if (h_has_long_per_key[lk] == 0u) continue;
        const uint8_t p12 = (h_suffix12_done != nullptr && h_suffix12_done[lk] != 0u) ? 1u : 0u;
        const uint64_t need_flag = (p12 != 0u) ? kFlexGt12Flag : kFlexLongFlag;
        if (HipFail(hipMemcpyAsync(d_nxt, d_cur, static_cast<size_t>(sort_n) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream)) ||
            HipFail(hipMemsetAsync(d_aux_flags, 0, sizeof(uint32_t) * 4u, stream))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        ResolveSmallRunsAndMarkLargeKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_cur, d_nxt, sort_n, slice_begin, slice_end, d_keys_desc, lk, p12, cmp, d_large_s,
            d_large_e, d_aux_flags + 0, d_aux_flags + 1, max_large);
        if (!d2h_sync(h_cnts, d_aux_flags, sizeof(uint32_t) * 2u)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        std::swap(d_cur, d_nxt);
        const uint32_t n_large = h_cnts[0];
        if (n_large == 0u) continue;
        if (n_large != h_cnts[1] || n_large > max_large) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        size_t need_rk = 0u, rk_cap = 0u;
        void *rk_tmp = nullptr;
        if (HipFail(tenzza::runtime::prim::RadixSortKeys(nullptr, need_rk, d_large_s, d_sorted_s, n_large, false, stream))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        if (!ensure_tmp(need_rk, rk_tmp, rk_cap)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
        size_t es = rk_cap, ee = rk_cap;
        if (HipFail(tenzza::runtime::prim::RadixSortKeys(rk_tmp, es, d_large_s, d_sorted_s, n_large, false, stream)) ||
            HipFail(tenzza::runtime::prim::RadixSortKeys(rk_tmp, ee, d_large_e, d_sorted_e, n_large, false, stream)) ||
            HipFail(hipMemsetAsync(d_aux_flags + 2, 0, sizeof(uint32_t), stream))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        SortMediumRunsBitonicKernel<<<std::min<uint32_t>(n_large, 4096u), kBlockThreads, 0, stream>>>(
            d_cur, d_sorted_s, d_sorted_e, n_large, slice_begin, slice_end,
            keys_host[lk].radix257_keys, need_flag, cmp, d_giant_s, d_giant_e, d_aux_flags + 2,
            max_giants);
        if (!d2h_sync(h_cnts, d_aux_flags + 2, sizeof(uint32_t))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        const uint32_t n_giants = h_cnts[0];
        if (n_giants == 0u) continue;
        if (n_giants > max_giants) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        std::vector<uint32_t> h_gs(n_giants), h_ge(n_giants);
        const size_t g_bytes = static_cast<size_t>(n_giants) * sizeof(uint32_t);
        if (HipFail(hipMemcpyAsync(h_gs.data(), d_giant_s, g_bytes, hipMemcpyDeviceToHost, stream)) ||
            !d2h_sync(h_ge.data(), d_giant_e, g_bytes)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        for (uint32_t g = 0u; g < n_giants; ++g) {
            if (h_ge[g] <= h_gs[g]) continue;
            const uint32_t gs = h_gs[g], glen = h_ge[g] - gs;
            if (HipFail(hipMemsetAsync(d_aux_flags + 3, 0, sizeof(uint32_t), stream))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            CheckRunAnyLongKernel<<<std::min<uint32_t>(GridBlocksFor(glen), 1024u), kBlockThreads, 0, stream>>>(
                d_cur, keys_host[lk].radix257_keys, need_flag, gs, glen, d_aux_flags + 3);
            if (!d2h_sync(h_cnts, d_aux_flags + 3, sizeof(uint32_t))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            if (h_cnts[0] == 0u) continue;
            size_t need_m = 0u, use_cap = 0u;
            void *use_tmp = nullptr;
            if (HipFail(tenzza::runtime::prim::MergeSortPairs(nullptr, need_m, d_cur + gs, d_nxt + gs, glen, cmp, stream))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            if (!ensure_tmp(need_m, use_tmp, use_cap)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
            size_t exec_m = use_cap;
            if (HipFail(tenzza::runtime::prim::MergeSortPairs(use_tmp, exec_m, d_cur + gs, d_nxt + gs, glen, cmp, stream))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
    }
    return TENZZA_SORT_OK;
}

hipError_t QueryMultiKeyMergeSortTempBytes(size_t n_sz, uint32_t num_keys, uint8_t stable_tiebreak,
                                           size_t &temp_bytes_out) {
    const MultiKeyRowCompare dummy_cmp{nullptr, num_keys, stable_tiebreak};
    temp_bytes_out = 0u;
    return tenzza::runtime::prim::MergeSortPairs(nullptr, temp_bytes_out,
                                                 static_cast<uint32_t *>(nullptr),
                                                 static_cast<uint32_t *>(nullptr), n_sz, dummy_cmp,
                                                 nullptr);
}

hipError_t RunMultiKeyFallbackMergeSort(void *d_temp, size_t &temp_bytes, uint32_t *d_rows_a,
                                        uint32_t *d_rows_b, size_t n_sz, MultiKeyRowCompare cmp,
                                        hipStream_t stream) {
    return tenzza::runtime::prim::MergeSortPairs(d_temp, temp_bytes, d_rows_a, d_rows_b, n_sz, cmp,
                                                 stream);
}

} // namespace tenzza::sort
