// SPDX-License-Identifier: Apache-2.0
// GPU `.tzdb` (`TZDB0001`) VARCHAR dedup, lexicographical sort, front-coding & batch encoder.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#include "storage/tzdb_codec_internal.hpp"

namespace tenzza::storage::tzdb {
namespace {

// ============================================================================
// GPU VARCHAR Dedup, Lexicographical Sort, Front-Coding Encode & Decode Kernels
// ============================================================================

__device__ __forceinline__ bool DevBytesEq(const uint8_t *a, const uint8_t *b, uint32_t len) {
    uint32_t i = 0u;
    while (i + 8u <= len) {
        uint64_t wa, wb;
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

__device__ __forceinline__ bool DevVarcharItemLess(const VarcharSortItem &a,
                                                   const VarcharSortItem &b,
                                                   const uint32_t *offsets,
                                                   const uint8_t *bytes) {
    if (a.rep == 0xFFFFFFFFu) return false;
    if (b.rep == 0xFFFFFFFFu) return true;
    if (a.key8 != b.key8) return a.key8 < b.key8;
    if (a.rep == b.rep) return false;
    const uint32_t common = (a.len < b.len) ? a.len : b.len;
    if (common > 8u) {
        const uint8_t *pa = bytes + offsets[a.rep] + 8u;
        const uint8_t *pb = bytes + offsets[b.rep] + 8u;
        const uint32_t tail = common - 8u;
        for (uint32_t i = 0u; i < tail; ++i) {
            if (pa[i] != pb[i]) return pa[i] < pb[i];
        }
    }
    return a.len < b.len;
}

__global__ void VarcharHashDedupKernel(const uint32_t *offsets, const uint8_t *bytes,
                                       const uint64_t *valid_bits, uint32_t row_count,
                                       uint8_t has_null, uint32_t ht_mask, uint32_t *d_ht_rep,
                                       uint32_t *d_row_rep, VarcharDedupMetaDev *d_vmeta) {
    __shared__ uint32_t s_null[kBlockThreads];
    __shared__ uint64_t s_bloom[kBlockThreads];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + tid;
    uint32_t t_null = 0u;
    uint64_t t_bloom = 0ULL;

    if (r < row_count) {
        if (has_null && !DevValidBit(valid_bits, r)) {
            t_null = 1u;
            d_row_rep[r] = 0xFFFFFFFFu;
        } else {
            const uint32_t off0 = offsets[r];
            const uint32_t len = offsets[r + 1u] - off0;
            const uint64_t h = DevHashBytes64(bytes + off0, len);
            t_bloom = DevBloomMask(h);

            uint32_t slot = static_cast<uint32_t>(h) & ht_mask;
            for (;;) {
                const uint32_t cur = atomicCAS(&d_ht_rep[slot], 0xFFFFFFFFu, r);
                if (cur == 0xFFFFFFFFu) {
                    d_row_rep[r] = r;
                    break;
                }
                const uint32_t c0 = offsets[cur];
                const uint32_t clen = offsets[cur + 1u] - c0;
                if (clen == len && DevBytesEq(bytes + c0, bytes + off0, len)) {
                    d_row_rep[r] = cur;
                    break;
                }
                slot = (slot + 1u) & ht_mask;
            }
        }
    }

    s_null[tid] = t_null;
    s_bloom[tid] = t_bloom;
    __syncthreads();
    for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_null[tid] += s_null[tid + stride];
            s_bloom[tid] |= s_bloom[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_null[0] != 0u) (void)atomicAdd(&d_vmeta->null_count, s_null[0]);
        if (s_bloom[0] != 0ULL) {
            (void)atomicOr(reinterpret_cast<unsigned long long *>(&d_vmeta->bloom64),
                           static_cast<unsigned long long>(s_bloom[0]));
        }
    }
}

__global__ void VarcharCollectUniqueKernel(const uint32_t *offsets, const uint8_t *bytes,
                                           const uint32_t *d_row_rep, uint32_t row_count,
                                           VarcharSortItem *d_unique_items,
                                           uint32_t *d_num_unique) {
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_base;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();

    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + tid;
    const bool is_rep = (r < row_count && d_row_rep[r] == r);
    uint32_t local_id = 0u;
    if (is_rep) {
        local_id = atomicAdd(&s_cnt, 1u);
    }
    __syncthreads();
    if (tid == 0u && s_cnt > 0u) {
        s_base = atomicAdd(d_num_unique, s_cnt);
    }
    __syncthreads();
    if (is_rep) {
        const uint32_t uid = s_base + local_id;
        const uint32_t off0 = offsets[r];
        const uint32_t len = offsets[r + 1u] - off0;
        d_unique_items[uid].key8 = DevStrPrefix8Be(bytes + off0, len);
        d_unique_items[uid].rep = r;
        d_unique_items[uid].len = len;
    }
}

__global__ void VarcharPadSortItemsKernel(VarcharSortItem *items, uint32_t num_unique,
                                          uint32_t sort_n) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    const uint32_t pos = num_unique + idx;
    if (pos < sort_n) {
        items[pos].key8 = 0xFFFFFFFFFFFFFFFFULL;
        items[pos].rep = 0xFFFFFFFFu;
        items[pos].len = 0u;
    }
}

// Local shared-memory bitonic sort for tiles of 512 items (256 threads x 2 items).
__global__ void VarcharBitonicLocal512Kernel(VarcharSortItem *items, uint32_t sort_n,
                                             const uint32_t *offsets, const uint8_t *bytes) {
    __shared__ VarcharSortItem s[512];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t base = static_cast<uint32_t>(blockIdx.x) * 512u;
    const uint32_t i0 = base + tid;
    const uint32_t i1 = base + tid + 256u;

    s[tid] = (i0 < sort_n) ? items[i0] : VarcharSortItem{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFu, 0u};
    s[tid + 256u] =
        (i1 < sort_n) ? items[i1] : VarcharSortItem{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFu, 0u};
    __syncthreads();

    for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const uint32_t ix = (tid / j) * (2u * j) + (tid % j);
            const uint32_t iy = ix + j;
            const uint32_t global_ix = base + ix;
            const bool asc = ((global_ix & k) == 0u);
            const VarcharSortItem a = s[ix];
            const VarcharSortItem b = s[iy];
            const bool swap_needed = asc ? DevVarcharItemLess(b, a, offsets, bytes)
                                         : DevVarcharItemLess(a, b, offsets, bytes);
            if (swap_needed) {
                s[ix] = b;
                s[iy] = a;
            }
            __syncthreads();
        }
    }

    if (i0 < sort_n) items[i0] = s[tid];
    if (i1 < sort_n) items[i1] = s[tid + 256u];
}

__global__ void VarcharBitonicGlobalStepKernel(VarcharSortItem *items, uint32_t sort_n, uint32_t k,
                                               uint32_t j, const uint32_t *offsets,
                                               const uint8_t *bytes) {
    const uint32_t tid = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    const uint32_t pairs = sort_n >> 1u;
    if (tid >= pairs) return;
    const uint32_t ix = (tid / j) * (2u * j) + (tid % j);
    const uint32_t iy = ix + j;
    const bool asc = ((ix & k) == 0u);
    const VarcharSortItem a = items[ix];
    const VarcharSortItem b = items[iy];
    const bool swap_needed = asc ? DevVarcharItemLess(b, a, offsets, bytes)
                                 : DevVarcharItemLess(a, b, offsets, bytes);
    if (swap_needed) {
        items[ix] = b;
        items[iy] = a;
    }
}

__global__ void VarcharBitonicMergeLocal512Kernel(VarcharSortItem *items, uint32_t sort_n,
                                                  uint32_t k, const uint32_t *offsets,
                                                  const uint8_t *bytes) {
    __shared__ VarcharSortItem s[512];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t base = static_cast<uint32_t>(blockIdx.x) * 512u;
    const uint32_t i0 = base + tid;
    const uint32_t i1 = base + tid + 256u;

    s[tid] = (i0 < sort_n) ? items[i0] : VarcharSortItem{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFu, 0u};
    s[tid + 256u] =
        (i1 < sort_n) ? items[i1] : VarcharSortItem{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFu, 0u};
    __syncthreads();

    const bool asc = ((base & k) == 0u);
    for (uint32_t j = 256u; j > 0u; j >>= 1u) {
        const uint32_t ix = (tid / j) * (2u * j) + (tid % j);
        const uint32_t iy = ix + j;
        const VarcharSortItem a = s[ix];
        const VarcharSortItem b = s[iy];
        const bool swap_needed = asc ? DevVarcharItemLess(b, a, offsets, bytes)
                                     : DevVarcharItemLess(a, b, offsets, bytes);
        if (swap_needed) {
            s[ix] = b;
            s[iy] = a;
        }
        __syncthreads();
    }

    if (i0 < sort_n) items[i0] = s[tid];
    if (i1 < sort_n) items[i1] = s[tid + 256u];
}

__global__ void VarcharMapSortedCodesKernel(const VarcharSortItem *sorted, uint32_t num_unique,
                                            uint32_t *d_rep_to_code) {
    const uint32_t rank = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (rank < num_unique) {
        d_rep_to_code[sorted[rank].rep] = rank + 1u; // Code 0 is reserved for NULL
    }
}

__device__ __forceinline__ uint32_t DevComputeLcp255(const uint8_t *a, uint32_t la,
                                                     const uint8_t *b, uint32_t lb) {
    uint32_t lim = (la < lb) ? la : lb;
    if (lim > 255u) lim = 255u;
    uint32_t lcp = 0u;
    while (lcp < lim && a[lcp] == b[lcp]) ++lcp;
    return lcp;
}

__global__ void VarcharMeasureFcGroupsKernel(const VarcharSortItem *sorted, const uint32_t *offsets,
                                             const uint8_t *bytes, uint32_t dict_entries,
                                             uint32_t num_groups, uint32_t *d_group_fc_bytes,
                                             uint32_t *d_group_raw_bytes) {
    const uint32_t g = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (g >= num_groups) return;

    const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
    uint32_t e_end = e_begin + TZDB_FC_RESTART_INTERVAL;
    if (e_end > dict_entries) e_end = dict_entries;

    uint32_t fc_bytes = 0u;
    uint32_t raw_bytes = 0u;
    const uint8_t *prev_ptr = nullptr;
    uint32_t prev_len = 0u;

    for (uint32_t e = e_begin; e < e_end; ++e) {
        if (e == 0u) {
            // NULL sentinel entry: lcp=0, suffix_len=0 -> 2 bytes.
            fc_bytes += 2u;
            prev_ptr = nullptr;
            prev_len = 0u;
            continue;
        }
        const uint32_t rep = sorted[e - 1u].rep;
        const uint32_t off0 = offsets[rep];
        const uint32_t len = offsets[rep + 1u] - off0;
        const uint8_t *cur_ptr = bytes + off0;
        const uint32_t lcp =
            (e == e_begin || prev_len == 0u) ? 0u : DevComputeLcp255(prev_ptr, prev_len, cur_ptr, len);
        const uint32_t suf_len = len - lcp;
        fc_bytes += 1u + ((suf_len < 255u) ? 1u : 5u) + suf_len;
        raw_bytes += len;
        prev_ptr = cur_ptr;
        prev_len = len;
    }

    d_group_fc_bytes[g] = fc_bytes;
    d_group_raw_bytes[g] = raw_bytes;
}

__global__ void VarcharEmitFcGroupsKernel(const VarcharSortItem *sorted, const uint32_t *offsets,
                                          const uint8_t *bytes, uint32_t dict_entries,
                                          uint32_t num_groups, const uint32_t *restart_offsets,
                                          uint8_t *fc_stream) {
    const uint32_t g = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (g >= num_groups) return;

    const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
    uint32_t e_end = e_begin + TZDB_FC_RESTART_INTERVAL;
    if (e_end > dict_entries) e_end = dict_entries;

    uint8_t *out = fc_stream + restart_offsets[g];
    const uint8_t *prev_ptr = nullptr;
    uint32_t prev_len = 0u;

    for (uint32_t e = e_begin; e < e_end; ++e) {
        if (e == 0u) {
            *out++ = 0u;
            *out++ = 0u;
            prev_ptr = nullptr;
            prev_len = 0u;
            continue;
        }
        const uint32_t rep = sorted[e - 1u].rep;
        const uint32_t off0 = offsets[rep];
        const uint32_t len = offsets[rep + 1u] - off0;
        const uint8_t *cur_ptr = bytes + off0;
        const uint32_t lcp =
            (e == e_begin || prev_len == 0u) ? 0u : DevComputeLcp255(prev_ptr, prev_len, cur_ptr, len);
        const uint32_t suf_len = len - lcp;
        *out++ = static_cast<uint8_t>(lcp);
        if (suf_len < 255u) {
            *out++ = static_cast<uint8_t>(suf_len);
        } else {
            *out++ = 255u;
            out[0] = static_cast<uint8_t>(suf_len & 0xFFu);
            out[1] = static_cast<uint8_t>((suf_len >> 8u) & 0xFFu);
            out[2] = static_cast<uint8_t>((suf_len >> 16u) & 0xFFu);
            out[3] = static_cast<uint8_t>((suf_len >> 24u) & 0xFFu);
            out += 4u;
        }
        for (uint32_t k = 0u; k < suf_len; ++k) {
            out[k] = cur_ptr[lcp + k];
        }
        out += suf_len;
        prev_ptr = cur_ptr;
        prev_len = len;
    }
}

__global__ void VarcharBitpackCodesKernel(const uint32_t *d_row_rep, const uint32_t *d_rep_to_code,
                                          uint32_t row_count, uint32_t bit_width,
                                          uint32_t num_words, uint32_t *out_words) {
    const uint32_t w = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (w >= num_words) return;

    const uint64_t bit_lo = static_cast<uint64_t>(w) * 32ULL;
    const uint64_t bit_hi = bit_lo + 31ULL;
    const uint32_t r_start = static_cast<uint32_t>(bit_lo / bit_width);
    uint32_t r_end = static_cast<uint32_t>(bit_hi / bit_width);
    if (r_end >= row_count) r_end = row_count - 1u;

    uint32_t word = 0u;
    for (uint32_t r = r_start; r <= r_end; ++r) {
        const uint32_t rep = d_row_rep[r];
        const uint32_t code = (rep == 0xFFFFFFFFu) ? 0u : d_rep_to_code[rep];
        const int64_t shift = static_cast<int64_t>(r) * bit_width - static_cast<int64_t>(bit_lo);
        if (shift >= 0) {
            word |= (code << static_cast<uint32_t>(shift));
        } else {
            word |= (code >> static_cast<uint32_t>(-shift));
        }
    }
    out_words[w] = word;
}

} // namespace
} // namespace tenzza::storage::tzdb

extern "C" int32_t tenzza_tzdb_encode_varchar_rg(const TzdbVarcharEncodeInput *input,
                                                      uint32_t outer_codec_pref,
                                                      uint32_t io_flags,
                                                      void *stream_opaque,
                                                      uint8_t *dst_buf,
                                                      size_t dst_cap,
                                                      TzdbChunkDesc *out_chunk_desc) {
    using namespace tenzza::storage::tzdb;

    if ((io_flags & ~kValidIoFlags) != 0u || !input || !out_chunk_desc) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    if (input->row_count > 0u && input->offsets == nullptr) return TENZZA_CODEC_ERR_INVALID_ARG;
    if (input->bytes_len > 0u && input->bytes == nullptr) return TENZZA_CODEC_ERR_INVALID_ARG;
    if (input->has_null && input->row_count > 0u && input->valid_bits == nullptr) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }

    std::memset(out_chunk_desc, 0, sizeof(*out_chunk_desc));
    out_chunk_desc->row_start = input->row_start;
    out_chunk_desc->row_count = input->row_count;

    const bool src_is_device = (io_flags & TENZZA_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dst_is_device = (io_flags & TENZZA_CODEC_FLAG_DST_DEVICE) != 0u;

    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return TENZZA_CODEC_ERR_DEVICE;
    TzdbEncodeWorkspaceLease lease;
    if (!lease.Acquire(dev, stream_opaque)) return TENZZA_CODEC_ERR_DEVICE;
    hipStream_t stream = lease.stream();
    TzdbEncodeWorkspaceSlot &ws = lease.ws();

    if (input->row_count == 0u) {
        TzdbInnerVarcharRawHeader hdr{0u, 0u, 0u, 0u};
        uint32_t zero_off = 0u;
        const uint32_t sz = sizeof(hdr) + sizeof(zero_off);
        out_chunk_desc->inner_codec = TZDB_INNER_VARCHAR_RAW;
        out_chunk_desc->outer_codec = TENZZA_CODEC_NONE;
        out_chunk_desc->validity_mode = TZDB_VAL_ALL_VALID;
        out_chunk_desc->uncompressed_bytes = sz;
        out_chunk_desc->compressed_bytes = sz;
        if (dst_buf == nullptr || dst_cap < sz) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        uint8_t tmp[sizeof(hdr) + sizeof(zero_off)];
        std::memcpy(tmp, &hdr, sizeof(hdr));
        std::memcpy(tmp + sizeof(hdr), &zero_off, sizeof(zero_off));
        if (dst_is_device) {
            if (hipMemcpyAsync(dst_buf, tmp, sz, hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        } else {
            std::memcpy(dst_buf, tmp, sz);
        }
        return TENZZA_CODEC_OK;
    }

    // Stage input arrays into reusable workspace arenas if host-resident (ZERO per-call hipMalloc).
    const uint32_t *d_offsets = input->offsets;
    const uint8_t *d_bytes = input->bytes;
    const uint64_t *d_valid = input->has_null ? input->valid_bits : nullptr;

    if (!src_is_device) {
        const size_t off_count = static_cast<size_t>(input->row_count) + 1u;
        if (!ws.d_str_offsets.Ensure(off_count)) return TENZZA_CODEC_ERR_DEVICE;
        if (hipMemcpyAsync(ws.d_str_offsets.ptr, input->offsets, off_count * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        d_offsets = ws.d_str_offsets.ptr;
        lease.MarkStreamDirty();

        if (input->bytes_len > 0u) {
            if (!ws.d_in.Ensure(input->bytes_len) ||
                hipMemcpyAsync(ws.d_in.ptr, input->bytes, input->bytes_len, hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            d_bytes = ws.d_in.ptr;
        } else {
            d_bytes = nullptr;
        }
        if (input->has_null) {
            const uint32_t vbytes = tzdb_valid_bitmask_bytes(input->row_count);
            if (!ws.d_valid.Ensure(vbytes / 8u) ||
                hipMemcpyAsync(ws.d_valid.ptr, input->valid_bits, vbytes, hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            d_valid = ws.d_valid.ptr;
        }
    }

    // Step 1: Lock-free GPU string hash deduplication + block-reduced ZoneMap.
    uint32_t ht_cap = 256u;
    while (ht_cap < input->row_count * 2u && ht_cap < (1u << 30u)) ht_cap <<= 1u;
    if (ht_cap <= input->row_count) return TENZZA_CODEC_ERR_INVALID_ARG;

    uint32_t sort_cap = input->row_count;
    if (src_is_device) {
        sort_cap = 2u;
        while (sort_cap < input->row_count && sort_cap < (1u << 30u)) sort_cap <<= 1u;
    }

    if (!ws.d_hash_rep.Ensure(ht_cap) || !ws.d_row_rep.Ensure(input->row_count) ||
        !ws.d_vmeta.Ensure(1u) || !ws.d_sort_items.Ensure(sort_cap) ||
        !ws.h_pinned.Ensure(sizeof(VarcharDedupMetaDev))) {
        return TENZZA_CODEC_ERR_DEVICE;
    }
    if (hipMemsetAsync(ws.d_hash_rep.ptr, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint32_t),
                       stream) != hipSuccess ||
        hipMemsetAsync(ws.d_vmeta.ptr, 0, sizeof(VarcharDedupMetaDev), stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    lease.MarkStreamDirty();

    const uint32_t rblocks = (input->row_count + kBlockThreads - 1u) / kBlockThreads;
    VarcharHashDedupKernel<<<rblocks, kBlockThreads, 0, stream>>>(
        d_offsets, d_bytes, d_valid, input->row_count, input->has_null, ht_cap - 1u,
        ws.d_hash_rep.ptr, ws.d_row_rep.ptr, ws.d_vmeta.ptr);
    VarcharCollectUniqueKernel<<<rblocks, kBlockThreads, 0, stream>>>(
        d_offsets, d_bytes, ws.d_row_rep.ptr, input->row_count, ws.d_sort_items.ptr,
        &ws.d_vmeta.ptr->num_unique);

    auto *h_vmeta = reinterpret_cast<VarcharDedupMetaDev *>(ws.h_pinned.ptr);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_vmeta, ws.d_vmeta.ptr, sizeof(VarcharDedupMetaDev), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    lease.ClearStreamDirty();

    const uint32_t null_count = h_vmeta->null_count;
    const uint32_t num_unique = h_vmeta->num_unique;
    out_chunk_desc->zone_map.null_count = null_count;
    out_chunk_desc->zone_map.distinct_count = num_unique;
    out_chunk_desc->zone_map.bloom64 = h_vmeta->bloom64;

    // Special case 1: ALL NULL.
    if (num_unique == 0u) {
        out_chunk_desc->inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_chunk_desc->outer_codec = TENZZA_CODEC_NONE;
        out_chunk_desc->validity_mode = TZDB_VAL_ALL_NULL;
        out_chunk_desc->uncompressed_bytes = 0u;
        out_chunk_desc->compressed_bytes = 0u;
        out_chunk_desc->extra_u32_0 = 1u;
        out_chunk_desc->extra_u32_1 = 0u;
        return TENZZA_CODEC_OK;
    }

    uint32_t inner_total_bytes = 0u;

    // Special case 2: Single constant non-null string.
    if (num_unique == 1u) {
        VarcharSortItem only_item{};
        if (hipMemcpyAsync(&only_item, ws.d_sort_items.ptr, sizeof(only_item),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        uint32_t str_off0 = 0u;
        const uint32_t slen = only_item.len;
        if (!src_is_device) {
            str_off0 = input->offsets[only_item.rep];
        } else if (slen > 0u) {
            if (hipMemcpyAsync(&str_off0, d_offsets + only_item.rep, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        }
        out_chunk_desc->zone_map.has_min_max = 1u;
        out_chunk_desc->zone_map.min_str8 = only_item.key8;
        out_chunk_desc->zone_map.max_str8 = only_item.key8;
        out_chunk_desc->inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_chunk_desc->validity_mode = (null_count > 0u) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
        out_chunk_desc->extra_u32_0 = 2u;
        out_chunk_desc->extra_u32_1 = slen;

        const uint32_t data_sz = sizeof(TzdbInnerVarcharConstHeader) + slen;
        const uint32_t vbytes = (null_count > 0u) ? tzdb_valid_bitmask_bytes(input->row_count) : 0u;
        inner_total_bytes = (null_count > 0u) ? (tzdb_align_up_u32(data_sz, 8u) + vbytes) : data_sz;
        if (!ws.d_inner.Ensure(inner_total_bytes) ||
            !ws.h_pinned_valid.Ensure(sizeof(TzdbInnerVarcharConstHeader)) ||
            hipMemsetAsync(ws.d_inner.ptr, 0, inner_total_bytes, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        TzdbInnerVarcharConstHeader hdr{input->row_count, slen, 0u, 0u};
        std::memcpy(ws.h_pinned_valid.ptr, &hdr, sizeof(hdr));
        if (hipMemcpyAsync(ws.d_inner.ptr, ws.h_pinned_valid.ptr, sizeof(hdr),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        lease.MarkStreamDirty();
        if (slen > 0u &&
            hipMemcpyAsync(ws.d_inner.ptr + sizeof(hdr), d_bytes + str_off0, slen,
                           hipMemcpyDeviceToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (null_count > 0u &&
            hipMemcpyAsync(ws.d_inner.ptr + tzdb_align_up_u32(data_sz, 8u), d_valid, vbytes,
                           hipMemcpyDeviceToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
    } else {
        // Step 2: Exact lexicographical sort of unique non-null entries.
        uint32_t empty_code = static_cast<uint32_t>(TZDB_NO_EMPTY_CODE);
        if (!src_is_device) {
            // Ultra-fast prefix-8 host-assisted sort (1 D2H + std::sort + 1 H2D instead of ~150 bitonic launches).
            const size_t items_bytes = static_cast<size_t>(num_unique) * sizeof(VarcharSortItem);
            if (!ws.h_pinned.Ensure(items_bytes)) return TENZZA_CODEC_ERR_DEVICE;
            auto *h_items = reinterpret_cast<VarcharSortItem *>(ws.h_pinned.ptr);
            if (hipMemcpyAsync(h_items, ws.d_sort_items.ptr, items_bytes, hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }

            const uint32_t *h_offsets = input->offsets;
            const uint8_t *h_bytes = input->bytes;
            std::sort(h_items, h_items + num_unique,
                      [h_offsets, h_bytes](const VarcharSortItem &a, const VarcharSortItem &b) {
                          if (a.key8 != b.key8) return a.key8 < b.key8;
                          const uint32_t common = (a.len < b.len) ? a.len : b.len;
                          if (common > 8u) {
                              const uint8_t *pa = h_bytes + h_offsets[a.rep] + 8u;
                              const uint8_t *pb = h_bytes + h_offsets[b.rep] + 8u;
                              const int cmp = std::memcmp(pa, pb, common - 8u);
                              if (cmp != 0) return cmp < 0;
                          }
                          return a.len < b.len;
                      });

            out_chunk_desc->zone_map.has_min_max = 1u;
            out_chunk_desc->zone_map.min_str8 = h_items[0].key8;
            out_chunk_desc->zone_map.max_str8 = h_items[num_unique - 1u].key8;
            if (h_items[0].len == 0u) empty_code = 1u;

            if (hipMemcpyAsync(ws.d_sort_items.ptr, h_items, items_bytes, hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            lease.MarkStreamDirty();
        } else {
            // Device-only caller path: exact GPU bitonic sort.
            uint32_t sort_n = 2u;
            while (sort_n < num_unique) sort_n <<= 1u;
            if (sort_n > num_unique) {
                const uint32_t pad_cnt = sort_n - num_unique;
                const uint32_t pblocks = (pad_cnt + kBlockThreads - 1u) / kBlockThreads;
                VarcharPadSortItemsKernel<<<pblocks, kBlockThreads, 0, stream>>>(
                    ws.d_sort_items.ptr, num_unique, sort_n);
            }
            const uint32_t local_tiles = (sort_n + 511u) / 512u;
            VarcharBitonicLocal512Kernel<<<local_tiles, kBlockThreads, 0, stream>>>(
                ws.d_sort_items.ptr, sort_n, d_offsets, d_bytes);
            for (uint32_t k = 1024u; k <= sort_n; k <<= 1u) {
                for (uint32_t j = k >> 1u; j >= 512u; j >>= 1u) {
                    const uint32_t pairs = sort_n >> 1u;
                    const uint32_t gblocks = (pairs + kBlockThreads - 1u) / kBlockThreads;
                    VarcharBitonicGlobalStepKernel<<<gblocks, kBlockThreads, 0, stream>>>(
                        ws.d_sort_items.ptr, sort_n, k, j, d_offsets, d_bytes);
                }
                VarcharBitonicMergeLocal512Kernel<<<local_tiles, kBlockThreads, 0, stream>>>(
                    ws.d_sort_items.ptr, sort_n, k, d_offsets, d_bytes);
            }
            lease.MarkStreamDirty();

            VarcharSortItem min_item{}, max_item{};
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(&min_item, ws.d_sort_items.ptr, sizeof(min_item),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(&max_item, ws.d_sort_items.ptr + (num_unique - 1u), sizeof(max_item),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            lease.ClearStreamDirty();
            out_chunk_desc->zone_map.has_min_max = 1u;
            out_chunk_desc->zone_map.min_str8 = min_item.key8;
            out_chunk_desc->zone_map.max_str8 = max_item.key8;
            if (min_item.len == 0u) empty_code = 1u;
        }

        // Step 3: Measure 16-entry restart Front-Coding groups on GPU with single-sync dual scan.
        const uint32_t dict_entries = num_unique + 1u; // Entry 0 = NULL sentinel
        const uint32_t num_groups =
            (dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;

        if (!ws.d_fc_a.Ensure(num_groups) || !ws.d_fc_b.Ensure(num_groups) ||
            !ws.d_fc_c.Ensure(num_groups) || !ws.d_fc_d.Ensure(num_groups) ||
            !ws.d_fc_inc.Ensure(num_groups) ||
            !ws.d_scan_u32.Ensure(ComputeScanScratchElems(num_groups))) {
            return TENZZA_CODEC_ERR_DEVICE;
        }

        const uint32_t gblocks = (num_groups + kBlockThreads - 1u) / kBlockThreads;
        VarcharMeasureFcGroupsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
            ws.d_sort_items.ptr, d_offsets, d_bytes, dict_entries, num_groups, ws.d_fc_a.ptr,
            ws.d_fc_b.ptr);
        lease.MarkStreamDirty();

        uint32_t h_totals[2] = {0u, 0u};
        if (hipGetLastError() != hipSuccess ||
            !RunGpuExclusiveScanAsync<uint32_t>(ws.d_fc_a.ptr, ws.d_fc_c.ptr, ws.d_fc_inc.ptr,
                                                num_groups, ws.d_scan_u32, stream) ||
            hipMemcpyAsync(&h_totals[0], ws.d_fc_inc.ptr + (num_groups - 1u), sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            !RunGpuExclusiveScanAsync<uint32_t>(ws.d_fc_b.ptr, ws.d_fc_d.ptr, ws.d_fc_inc.ptr,
                                                num_groups, ws.d_scan_u32, stream) ||
            hipMemcpyAsync(&h_totals[1], ws.d_fc_inc.ptr + (num_groups - 1u), sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        lease.ClearStreamDirty();

        const uint32_t total_fc_bytes = h_totals[0];
        const uint32_t total_dict_bytes = h_totals[1];

        const uint32_t bit_width = tzdb_bits_required_u64(dict_entries - 1u);
        const uint32_t codes_bytes = tzdb_bitpack_bytes_u32(input->row_count, bit_width);
        const uint32_t fc_padded = tzdb_align_up_u32(total_fc_bytes, 4u);
        const uint64_t fc_inner_sz64 = sizeof(TzdbInnerVarcharFcDictHeader) +
                                       static_cast<uint64_t>(num_groups) * 8ULL + fc_padded +
                                       codes_bytes;

        const uint64_t raw_data_sz64 = sizeof(TzdbInnerVarcharRawHeader) +
                                       (static_cast<uint64_t>(input->row_count) + 1ULL) * 4ULL +
                                       input->bytes_len;
        const uint64_t raw_inner_sz64 =
            (null_count > 0u)
                ? (tzdb_align_up_u64(raw_data_sz64, 8u) + tzdb_valid_bitmask_bytes(input->row_count))
                : raw_data_sz64;

        // Prefer SORTED_FC_DICT whenever <= RAW (or within 5%, since GPU LOCAL_DICT decode is faster).
        if (fc_inner_sz64 <= raw_inner_sz64 + (raw_inner_sz64 / 20u)) {
            inner_total_bytes = static_cast<uint32_t>(fc_inner_sz64);
            if (!ws.d_inner.Ensure(inner_total_bytes) ||
                !ws.d_rep_to_code.Ensure(input->row_count) ||
                !ws.h_pinned_valid.Ensure(sizeof(TzdbInnerVarcharFcDictHeader)) ||
                hipMemsetAsync(ws.d_inner.ptr, 0, inner_total_bytes, stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            lease.MarkStreamDirty();

            TzdbInnerVarcharFcDictHeader hdr{};
            hdr.dict_entries = dict_entries;
            hdr.has_null = (null_count > 0u) ? 1u : 0u;
            hdr.empty_code = empty_code;
            hdr.total_dict_bytes = total_dict_bytes;
            hdr.fc_stream_bytes = total_fc_bytes;
            hdr.bit_width = bit_width;
            hdr.codes_bytes = codes_bytes;
            hdr.restart_interval = TZDB_FC_RESTART_INTERVAL;
            std::memcpy(ws.h_pinned_valid.ptr, &hdr, sizeof(hdr));

            const size_t off_restart = sizeof(hdr);
            const size_t off_restart_out = off_restart + static_cast<size_t>(num_groups) * 4u;
            const size_t off_fc = off_restart_out + static_cast<size_t>(num_groups) * 4u;
            const size_t off_codes = off_fc + fc_padded;

            if (hipMemcpyAsync(ws.d_inner.ptr, ws.h_pinned_valid.ptr, sizeof(hdr),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(ws.d_inner.ptr + off_restart, ws.d_fc_c.ptr,
                               static_cast<size_t>(num_groups) * 4u, hipMemcpyDeviceToDevice,
                               stream) != hipSuccess ||
                hipMemcpyAsync(ws.d_inner.ptr + off_restart_out, ws.d_fc_d.ptr,
                               static_cast<size_t>(num_groups) * 4u, hipMemcpyDeviceToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }

            const uint32_t ublocks = (num_unique + kBlockThreads - 1u) / kBlockThreads;
            VarcharMapSortedCodesKernel<<<ublocks, kBlockThreads, 0, stream>>>(
                ws.d_sort_items.ptr, num_unique, ws.d_rep_to_code.ptr);
            VarcharEmitFcGroupsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
                ws.d_sort_items.ptr, d_offsets, d_bytes, dict_entries, num_groups, ws.d_fc_c.ptr,
                ws.d_inner.ptr + off_fc);

            if (bit_width > 0u && codes_bytes > 0u) {
                const uint32_t nwords = codes_bytes / 4u;
                const uint32_t wblocks = (nwords + kBlockThreads - 1u) / kBlockThreads;
                VarcharBitpackCodesKernel<<<wblocks, kBlockThreads, 0, stream>>>(
                    ws.d_row_rep.ptr, ws.d_rep_to_code.ptr, input->row_count, bit_width, nwords,
                    reinterpret_cast<uint32_t *>(ws.d_inner.ptr + off_codes));
            }
            if (hipGetLastError() != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }

            out_chunk_desc->inner_codec = TZDB_INNER_VARCHAR_SORTED_FC_DICT;
            out_chunk_desc->validity_mode = (null_count > 0u) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
            out_chunk_desc->extra_u32_0 = dict_entries;
            out_chunk_desc->extra_u32_1 = total_dict_bytes;
        } else {
            inner_total_bytes = static_cast<uint32_t>(raw_inner_sz64);
            if (!ws.d_inner.Ensure(inner_total_bytes) ||
                !ws.h_pinned_valid.Ensure(sizeof(TzdbInnerVarcharRawHeader)) ||
                hipMemsetAsync(ws.d_inner.ptr, 0, inner_total_bytes, stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            lease.MarkStreamDirty();

            TzdbInnerVarcharRawHeader hdr{input->row_count, input->bytes_len, 0u, 0u};
            std::memcpy(ws.h_pinned_valid.ptr, &hdr, sizeof(hdr));
            const size_t off_bytes =
                sizeof(hdr) + (static_cast<size_t>(input->row_count) + 1u) * sizeof(uint32_t);
            if (hipMemcpyAsync(ws.d_inner.ptr, ws.h_pinned_valid.ptr, sizeof(hdr),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(ws.d_inner.ptr + sizeof(hdr), d_offsets,
                               (static_cast<size_t>(input->row_count) + 1u) * sizeof(uint32_t),
                               hipMemcpyDeviceToDevice, stream) != hipSuccess ||
                (input->bytes_len > 0u &&
                 hipMemcpyAsync(ws.d_inner.ptr + off_bytes, d_bytes, input->bytes_len,
                                hipMemcpyDeviceToDevice, stream) != hipSuccess)) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            if (null_count > 0u) {
                const uint32_t vbytes = tzdb_valid_bitmask_bytes(input->row_count);
                if (hipMemcpyAsync(
                        ws.d_inner.ptr + tzdb_align_up_u32(static_cast<uint32_t>(raw_data_sz64), 8u),
                        d_valid, vbytes, hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TENZZA_CODEC_ERR_DEVICE;
                }
            }
            out_chunk_desc->inner_codec = TZDB_INNER_VARCHAR_RAW;
            out_chunk_desc->validity_mode = (null_count > 0u) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
            out_chunk_desc->extra_u32_0 = input->row_count + 1u;
            out_chunk_desc->extra_u32_1 = input->bytes_len;
        }
    }

    out_chunk_desc->uncompressed_bytes = inner_total_bytes;

    // Step 4: Outer 16 KiB single-pass micro-block compression (same stream, zero extra sync).
    std::vector<OuterChunkSlice> slices = {
        OuterChunkSlice{0u, inner_total_bytes, out_chunk_desc->inner_codec}};
    std::vector<uint8_t> h_encoded;
    std::vector<OuterChunkResult> outer_res;
    const int32_t outer_rc = CompressOuterChunksFromDevice(
        ws.d_inner.ptr, inner_total_bytes, slices, outer_codec_pref, stream, ws, h_encoded,
        outer_res);
    if (outer_rc != TENZZA_CODEC_OK) return outer_rc;
    lease.ClearStreamDirty();

    out_chunk_desc->outer_codec = outer_res[0].outer_codec;
    out_chunk_desc->compressed_bytes = outer_res[0].compressed_bytes;
    if (h_encoded.size() > 0u) {
        if (dst_buf == nullptr || dst_cap < h_encoded.size()) {
            return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        if (dst_is_device) {
            if (hipMemcpyAsync(dst_buf, h_encoded.data(), h_encoded.size(), hipMemcpyHostToDevice,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        } else {
            std::memcpy(dst_buf, h_encoded.data(), h_encoded.size());
        }
    }
    return TENZZA_CODEC_OK;
}
