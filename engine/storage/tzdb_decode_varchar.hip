// SPDX-License-Identifier: Apache-2.0
// GPU `.tzdb` (`TZDB0001`) batched VARCHAR inner decoder (direct to LOCAL_DICT).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#include "storage/block_fsst_sym_cache.hpp"
#include "storage/tzdb_codec_internal.hpp"

namespace tenzza::storage::tzdb {
namespace {

// ============================================================================
// Batched Multi-RG GPU VARCHAR Inner Decode Kernels (Direct to LOCAL_DICT)
// ============================================================================

__device__ __forceinline__ uint16_t DevEncodeVNativeLen(uint32_t len) {
    if (len == 0u) return 0u;
    return (len >= 32766u) ? static_cast<uint16_t>(0x7FFEu) : static_cast<uint16_t>(len);
}

__device__ __forceinline__ uint32_t DevBitsRequiredU32(uint32_t max_val) {
    uint32_t bits = 0u;
    while (max_val != 0u) {
        max_val >>= 1u;
        ++bits;
    }
    return bits;
}

__device__ __forceinline__ void DevFindVarcharJobByRowTile(const VarcharBatchJob *jobs,
                                                           uint32_t num_jobs, uint32_t tile_id,
                                                           uint32_t &out_job_idx,
                                                           uint32_t &out_local_tile) {
    uint32_t lo = 0u, hi = num_jobs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (jobs[mid].row_tile_end <= tile_id) lo = mid + 1u;
        else hi = mid;
    }
    out_job_idx = lo;
    const uint32_t prev = (lo == 0u) ? 0u : jobs[lo - 1u].row_tile_end;
    out_local_tile = tile_id - prev;
}

__device__ __forceinline__ void DevFindVarcharJobByByteTile(const VarcharBatchJob *jobs,
                                                            uint32_t num_jobs, uint32_t tile_id,
                                                            uint32_t &out_job_idx,
                                                            uint32_t &out_local_tile) {
    uint32_t lo = 0u, hi = num_jobs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (jobs[mid].byte_tile_end <= tile_id) lo = mid + 1u;
        else hi = mid;
    }
    out_job_idx = lo;
    const uint32_t prev = (lo == 0u) ? 0u : jobs[lo - 1u].byte_tile_end;
    out_local_tile = tile_id - prev;
}

__device__ __forceinline__ void DevFindVarcharJobByEntryTile(const VarcharBatchJob *jobs,
                                                             uint32_t num_jobs, uint32_t tile_id,
                                                             uint32_t &out_job_idx,
                                                             uint32_t &out_local_tile) {
    uint32_t lo = 0u, hi = num_jobs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (jobs[mid].entry_tile_end <= tile_id) lo = mid + 1u;
        else hi = mid;
    }
    out_job_idx = lo;
    const uint32_t prev = (lo == 0u) ? 0u : jobs[lo - 1u].entry_tile_end;
    out_local_tile = tile_id - prev;
}

__device__ __forceinline__ void DevFindVarcharJobByGroupTile(const VarcharBatchJob *jobs,
                                                             uint32_t num_jobs, uint32_t tile_id,
                                                             uint32_t &out_job_idx,
                                                             uint32_t &out_local_tile) {
    uint32_t lo = 0u, hi = num_jobs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (jobs[mid].group_tile_end <= tile_id) lo = mid + 1u;
        else hi = mid;
    }
    out_job_idx = lo;
    const uint32_t prev = (lo == 0u) ? 0u : jobs[lo - 1u].group_tile_end;
    out_local_tile = tile_id - prev;
}

// Validates a TZDB_INNER_VARCHAR_DICT_SUBSTREAM header directly on GPU.
// Returns 0 if valid, 1 on corrupt input, 2 on caller meta-hint mismatch.
__device__ __forceinline__ uint32_t DevValidateDictSubstreamHdr(
    const VarcharBatchJob &job, const uint8_t *d_in, TzdbInnerVarcharDictSubstreamHeader &sh) {
    if (job.in_len < sizeof(sh)) return 1u;
    __builtin_memcpy(&sh, d_in, sizeof(sh));
    if (sh.num_rows != job.row_count || sh.dict_entries == 0u ||
        sh.code_bytes < 1u || sh.code_bytes > 3u) {
        return 1u;
    }
    const uint64_t codes_bytes =
        static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(job.row_count);
    if (sh.ends_mode == 2u) {
        const uint32_t ng =
            (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
        const uint32_t exp_ends_bytes = ng * 8u;
        const uint64_t ends_padded = (static_cast<uint64_t>(sh.ends_bytes) + 7ULL) & ~7ULL;
        const uint64_t fc_padded = (static_cast<uint64_t>(sh.fc_stream_bytes) + 7ULL) & ~7ULL;
        if (sh.bytes_backwards != 2u || sh.ends_bytes != exp_ends_bytes ||
            static_cast<uint64_t>(sizeof(sh)) + ends_padded + fc_padded + codes_bytes >
                static_cast<uint64_t>(job.in_len)) {
            return 1u;
        }
    } else {
        const uint32_t exp_ends_bytes =
            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
        const uint64_t ends_padded = (static_cast<uint64_t>(sh.ends_bytes) + 7ULL) & ~7ULL;
        const uint64_t bytes_padded = (static_cast<uint64_t>(sh.total_dict_bytes) + 7ULL) & ~7ULL;
        if ((sh.ends_mode != 0u && sh.ends_mode != 1u) || sh.ends_bytes != exp_ends_bytes ||
            static_cast<uint64_t>(sizeof(sh)) + ends_padded + bytes_padded + codes_bytes >
                static_cast<uint64_t>(job.in_len)) {
            return 1u;
        }
    }
    if ((job.flags & 0x100u) != 0u &&
        (sh.dict_entries != job.dict_entries || sh.total_dict_bytes != job.bytes_len)) {
        return 2u;
    }
    return 0u;
}

__device__ __forceinline__ void DevDecodeFcGroup(
    const uint8_t *fc_stream, uint32_t fc_stream_bytes, const uint8_t *ro_bytes,
    const uint8_t *roo_bytes, uint32_t g, uint32_t dict_entries, uint32_t total_dict_bytes,
    uint32_t restart_interval, uint8_t *rg_bytes, uint32_t *rg_dict_ends,
    uint64_t *rg_dict_full_hash, uint16_t *rg_dict_entry_len, uint32_t *d_err) {
    const uint32_t e_begin = g * restart_interval;
    uint32_t e_end = e_begin + restart_interval;
    if (e_end > dict_entries) e_end = dict_entries;

    uint32_t fpos = DevReadU32Le(ro_bytes + static_cast<size_t>(g) * 4u);
    uint32_t cum_out = DevReadU32Le(roo_bytes + static_cast<size_t>(g) * 4u);
    if (fpos > fc_stream_bytes || cum_out > total_dict_bytes) {
        (void)atomicOr(d_err, 1u);
        return;
    }

    const uint8_t *prev_ptr = nullptr;
    uint32_t prev_len = 0u;

    for (uint32_t e = e_begin; e < e_end; ++e) {
        if (fpos + 2u > fc_stream_bytes) {
            (void)atomicOr(d_err, 1u);
            return;
        }
        const uint32_t lcp = static_cast<uint32_t>(fc_stream[fpos++]);
        uint32_t suf_len = static_cast<uint32_t>(fc_stream[fpos++]);
        if (suf_len == 255u) {
            if (fpos + 4u > fc_stream_bytes) {
                (void)atomicOr(d_err, 1u);
                return;
            }
            suf_len = DevReadU32Le(fc_stream + fpos);
            fpos += 4u;
        }
        if (lcp > prev_len || suf_len > fc_stream_bytes - fpos) {
            (void)atomicOr(d_err, 1u);
            return;
        }
        const uint32_t full_len = lcp + suf_len;
        if (full_len > total_dict_bytes - cum_out) {
            (void)atomicOr(d_err, 1u);
            return;
        }

        const uint32_t cum_end = cum_out + full_len;
        rg_dict_ends[e] = cum_end;

        if (e == 0u) {
            if (rg_dict_full_hash) rg_dict_full_hash[0] = 0ULL;
            if (rg_dict_entry_len) rg_dict_entry_len[0] = 0xFFFFu;
            fpos += suf_len;
            cum_out = cum_end;
            prev_ptr = nullptr;
            prev_len = 0u;
            continue;
        }

        uint8_t *cur_ptr = nullptr;
        if (full_len > 0u) {
            cur_ptr = rg_bytes + (total_dict_bytes - cum_end);
            for (uint32_t k = 0u; k < lcp; ++k) {
                cur_ptr[k] = prev_ptr[k];
            }
            for (uint32_t k = 0u; k < suf_len; ++k) {
                cur_ptr[lcp + k] = fc_stream[fpos + k];
            }
        }
        fpos += suf_len;
        cum_out = cum_end;

        if (rg_dict_full_hash) {
            rg_dict_full_hash[e] = (full_len > 0u) ? DevHashBytes64(cur_ptr, full_len) : 0ULL;
        }
        if (rg_dict_entry_len) {
            rg_dict_entry_len[e] = DevEncodeVNativeLen(full_len);
        }
        prev_ptr = cur_ptr;
        prev_len = full_len;
    }
}

// 1-launch batched dictionary ends/lens-scan (or legacy FC decode) for all DICT_SUBSTREAM RGs.
// Fuses u16->u32 length expansion + tiled SMEM inclusive prefix sum for arbitrary dict_entries.
__global__ void BatchDecodeVarcharDictSubstreamDictKernel(
    const VarcharBatchJob *jobs, uint32_t num_jobs, const uint8_t *inner_base, uint8_t *d_bytes,
    uint32_t *d_ends, uint64_t *d_hash, uint16_t *d_len, VarcharBatchMetaOut *d_vmeta_out,
    uint32_t *d_err) {
    __shared__ uint32_t s_tile[kDecodeTileRows];
    __shared__ uint32_t s_scan[2][kBlockThreads];
    __shared__ TzdbInnerVarcharDictSubstreamHeader s_sh;
    __shared__ uint32_t s_status;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t j = static_cast<uint32_t>(blockIdx.x); j < num_jobs;
         j += static_cast<uint32_t>(gridDim.x)) {
        if (j != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        const VarcharBatchJob job = jobs[j];
        const uint8_t *d_in = inner_base + job.in_off;
        if (tid == 0u) {
            TzdbInnerVarcharDictSubstreamHeader sh{};
            const uint32_t st = DevValidateDictSubstreamHdr(job, d_in, sh);
            s_status = st;
            if (st != 0u) {
                (void)atomicOr(d_err, st);
            } else {
                s_sh = sh;
                if (d_vmeta_out != nullptr) {
                    d_vmeta_out[job.orig_idx].empty_code = sh.empty_code;
                    d_vmeta_out[job.orig_idx].has_null = static_cast<uint32_t>(sh.has_null);
                    d_vmeta_out[job.orig_idx].bit_width = sh.code_bytes * 8u;
                    d_vmeta_out[job.orig_idx]._pad = 0u;
                }
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const TzdbInnerVarcharDictSubstreamHeader sh = s_sh;
        uint32_t *rg_ends = d_ends + job.dict_ends_off;

        if (sh.ends_mode == 1u) {
            const uint8_t *lens_p = d_in + sizeof(sh);
            const bool lens_aligned2 = ((reinterpret_cast<uintptr_t>(lens_p) & 1u) == 0u);
            const uint16_t *lens_u16 =
                lens_aligned2 ? reinterpret_cast<const uint16_t *>(lens_p) : nullptr;
            const uint32_t n = sh.dict_entries;
            uint32_t carry = 0u;
            for (uint32_t base = 0u; base < n; base += kDecodeTileRows) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t local = tid + k * kBlockThreads;
                    const uint32_t idx = base + local;
                    if (idx < n) {
                        s_tile[local] = lens_aligned2
                                            ? static_cast<uint32_t>(lens_u16[idx])
                                            : static_cast<uint32_t>(DevReadU16Le(
                                                  lens_p + static_cast<size_t>(idx) * 2u));
                    } else {
                        s_tile[local] = 0u;
                    }
                }
                __syncthreads();

                const uint32_t b4 = tid * 4u;
                const uint32_t v0 = s_tile[b4 + 0u];
                const uint32_t v1 = v0 + s_tile[b4 + 1u];
                const uint32_t v2 = v1 + s_tile[b4 + 2u];
                const uint32_t v3 = v2 + s_tile[b4 + 3u];

                uint32_t tile_total = 0u;
                const uint32_t t_inc =
                    DevBlockInclusiveScan256<uint32_t>(v3, tid, s_scan, &tile_total);
                const uint32_t t_exc = carry + (t_inc - v3);

                s_tile[b4 + 0u] = t_exc + v0;
                s_tile[b4 + 1u] = t_exc + v1;
                s_tile[b4 + 2u] = t_exc + v2;
                s_tile[b4 + 3u] = t_exc + v3;
                __syncthreads();

                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t local = tid + k * kBlockThreads;
                    const uint32_t idx = base + local;
                    if (idx < n) {
                        rg_ends[idx] = s_tile[local];
                    }
                }
                __syncthreads();
                carry += tile_total;
            }
        } else if (sh.ends_mode == 0u) {
            const uint8_t *ends_p = d_in + sizeof(sh);
            const bool ends_aligned4 = ((reinterpret_cast<uintptr_t>(ends_p) & 3u) == 0u);
            const uint32_t *ends_u32 =
                ends_aligned4 ? reinterpret_cast<const uint32_t *>(ends_p) : nullptr;
            const uint32_t n = sh.dict_entries;
            for (uint32_t e = tid; e < n; e += kBlockThreads) {
                rg_ends[e] = ends_aligned4 ? ends_u32[e]
                                           : DevReadU32Le(ends_p + static_cast<size_t>(e) * 4u);
            }
            __syncthreads();
        } else {
            // Legacy ends_mode == 2: 16-entry Front-Coded dict inside DICT_SUBSTREAM.
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            const size_t off_ro = sizeof(sh);
            const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
            const size_t off_fc = sizeof(sh) + ((static_cast<size_t>(sh.ends_bytes) + 7u) & ~7u);
            uint8_t *rg_bytes = d_bytes ? (d_bytes + job.bytes_off) : nullptr;
            uint64_t *rg_hash = d_hash ? (d_hash + job.dict_ends_off) : nullptr;
            uint16_t *rg_len = d_len ? (d_len + job.dict_ends_off) : nullptr;
            for (uint32_t g = tid; g < ng; g += kBlockThreads) {
                DevDecodeFcGroup(d_in + off_fc, sh.fc_stream_bytes, d_in + off_ro, d_in + off_roo,
                                 g, sh.dict_entries, sh.total_dict_bytes, TZDB_FC_RESTART_INTERVAL,
                                 rg_bytes, rg_ends, rg_hash, rg_len, d_err);
            }
            __syncthreads();
        }
    }
}

// 1-launch tiled vectorized HBM copy (or legacy forward->backwards reversal) of dict string bytes
// across all DICT_SUBSTREAM RGs (replaces N per-RG D2D hipMemcpyAsync calls).
__global__ void BatchCopyVarcharDictBytesKernel(const VarcharBatchJob *jobs, uint32_t num_jobs,
                                                uint32_t total_byte_tiles,
                                                const uint8_t *inner_base, const uint32_t *d_ends,
                                                uint8_t *d_bytes, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ TzdbInnerVarcharDictSubstreamHeader s_sh;
    __shared__ uint32_t s_status;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_byte_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tid == 0u) {
            DevFindVarcharJobByByteTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const VarcharBatchJob &job = jobs[s_job_idx];
            TzdbInnerVarcharDictSubstreamHeader sh{};
            s_status = DevValidateDictSubstreamHdr(job, inner_base + job.in_off, sh);
            if (s_status == 0u) {
                s_sh = sh;
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const TzdbInnerVarcharDictSubstreamHeader sh = s_sh;
        if (sh.ends_mode == 2u || sh.total_dict_bytes == 0u) continue;

        const VarcharBatchJob job = jobs[s_job_idx];
        const size_t off_bytes = sizeof(sh) + ((static_cast<size_t>(sh.ends_bytes) + 7u) & ~7u);
        const uint8_t *src_base = inner_base + job.in_off + off_bytes;
        uint8_t *dst_base = d_bytes + job.bytes_off;

        if (sh.bytes_backwards != 0u) {
            const uint32_t b_begin = s_local_tile * kCopyTileBytes;
            if (b_begin < sh.total_dict_bytes) {
                const uint32_t b_end = (b_begin + kCopyTileBytes < sh.total_dict_bytes)
                                           ? (b_begin + kCopyTileBytes)
                                           : sh.total_dict_bytes;
                const uint32_t len = b_end - b_begin;
                const uint8_t *s = src_base + b_begin;
                uint8_t *d = dst_base + b_begin;
                const uintptr_t align_bits =
                    reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d);
                if (len >= 64u && (align_bits & 15u) == 0u) {
                    const uint32_t n16 = len >> 4u;
                    const uint4 *s16 = reinterpret_cast<const uint4 *>(s);
                    uint4 *d16 = reinterpret_cast<uint4 *>(d);
                    for (uint32_t i = tid; i < n16; i += kBlockThreads) {
                        d16[i] = s16[i];
                    }
                    const uint32_t tail = n16 << 4u;
                    for (uint32_t i = tail + tid; i < len; i += kBlockThreads) {
                        d[i] = s[i];
                    }
                } else if (len >= 32u && (align_bits & 7u) == 0u) {
                    const uint32_t n8 = len >> 3u;
                    const uint2 *s8 = reinterpret_cast<const uint2 *>(s);
                    uint2 *d8 = reinterpret_cast<uint2 *>(d);
                    for (uint32_t i = tid; i < n8; i += kBlockThreads) {
                        d8[i] = s8[i];
                    }
                    const uint32_t tail = n8 << 3u;
                    for (uint32_t i = tail + tid; i < len; i += kBlockThreads) {
                        d[i] = s[i];
                    }
                } else if (len >= 16u && (align_bits & 3u) == 0u) {
                    const uint32_t n4 = len >> 2u;
                    const uint32_t *s4 = reinterpret_cast<const uint32_t *>(s);
                    uint32_t *d4 = reinterpret_cast<uint32_t *>(d);
                    for (uint32_t i = tid; i < n4; i += kBlockThreads) {
                        d4[i] = s4[i];
                    }
                    const uint32_t tail = n4 << 2u;
                    for (uint32_t i = tail + tid; i < len; i += kBlockThreads) {
                        d[i] = s[i];
                    }
                } else {
                    for (uint32_t i = tid; i < len; i += kBlockThreads) {
                        d[i] = s[i];
                    }
                }
            }
        } else if (s_local_tile == 0u) {
            const uint32_t *rg_ends = d_ends + job.dict_ends_off;
            for (uint32_t e = 1u + tid; e < sh.dict_entries; e += kBlockThreads) {
                const uint32_t off0 = rg_ends[e - 1u];
                const uint32_t off1 = rg_ends[e];
                if (off0 > off1 || off1 > sh.total_dict_bytes) {
                    (void)atomicOr(d_err, 1u);
                } else {
                    const uint32_t slen = off1 - off0;
                    if (slen > 0u) {
                        uint8_t *dst = dst_base + (sh.total_dict_bytes - off1);
                        for (uint32_t k = 0u; k < slen; ++k) {
                            dst[k] = src_base[off0 + k];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchHashLocalDictEntriesKernel(const VarcharBatchJob *jobs, uint32_t num_jobs,
                                                uint32_t total_entry_tiles,
                                                const uint8_t *inner_base, const uint8_t *d_bytes,
                                                const uint32_t *d_ends, uint64_t *d_hash,
                                                uint16_t *d_len, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ TzdbInnerVarcharDictSubstreamHeader s_sh;
    __shared__ uint32_t s_status;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_entry_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tid == 0u) {
            DevFindVarcharJobByEntryTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const VarcharBatchJob &job = jobs[s_job_idx];
            TzdbInnerVarcharDictSubstreamHeader sh{};
            s_status = DevValidateDictSubstreamHdr(job, inner_base + job.in_off, sh);
            if (s_status == 0u) {
                s_sh = sh;
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const TzdbInnerVarcharDictSubstreamHeader sh = s_sh;
        if (sh.ends_mode == 2u) continue;

        const VarcharBatchJob job = jobs[s_job_idx];
        const uint32_t e_begin = s_local_tile * kDecodeTileRows;
        const uint32_t e_end = (e_begin + kDecodeTileRows < sh.dict_entries)
                                   ? (e_begin + kDecodeTileRows)
                                   : sh.dict_entries;
        const uint8_t *rg_bytes = d_bytes ? (d_bytes + job.bytes_off) : nullptr;
        const uint32_t *rg_ends = d_ends + job.dict_ends_off;
        uint64_t *rg_hash = d_hash ? (d_hash + job.dict_ends_off) : nullptr;
        uint16_t *rg_len = d_len ? (d_len + job.dict_ends_off) : nullptr;

        for (uint32_t e = e_begin + tid; e < e_end; e += kBlockThreads) {
            if (e == 0u) {
                if (rg_hash) rg_hash[0] = 0ULL;
                if (rg_len) rg_len[0] = 0xFFFFu;
                continue;
            }
            const uint32_t off0 = rg_ends[e - 1u];
            const uint32_t off1 = rg_ends[e];
            if (off0 > off1 || off1 > sh.total_dict_bytes) {
                (void)atomicOr(d_err, 1u);
                continue;
            }
            const uint32_t len = off1 - off0;
            if (rg_hash) {
                rg_hash[e] =
                    (len > 0u) ? DevHashBytes64(rg_bytes + (sh.total_dict_bytes - off1), len) : 0ULL;
            }
            if (rg_len) {
                rg_len[e] = DevEncodeVNativeLen(len);
            }
        }
        __syncthreads();
    }
}

// Packs up to kDecodeTileRows (1024) decoded u32 codes from shared memory directly into
// word-aligned dst_tile_words at exact bit-width dst_bw (1..32). Because 1024 is a multiple
// of 32, every tile starts on an exact 32-bit word boundary (tile * 32 * dst_bw) with zero
// cross-tile overlap and zero 64-bit divisions.
__device__ __forceinline__ void DevPackTile1024ToBitpacked(const uint32_t *s_codes,
                                                           uint32_t tile_rows, uint32_t dst_bw,
                                                           uint32_t tx, uint32_t *dst_tile_words) {
    if (dst_bw == 0u || tile_rows == 0u) return;
    if (dst_bw >= 32u) {
        for (uint32_t i = tx; i < tile_rows; i += kBlockThreads) {
            dst_tile_words[i] = s_codes[i];
        }
        return;
    }
    const uint32_t tile_words = (tile_rows * dst_bw + 31u) >> 5u;
    if (dst_bw == 16u) {
        for (uint32_t w = tx; w < tile_words; w += kBlockThreads) {
            const uint32_t i0 = w << 1u;
            uint32_t out_w = s_codes[i0] & 0xFFFFu;
            if (i0 + 1u < tile_rows) {
                out_w |= (s_codes[i0 + 1u] & 0xFFFFu) << 16u;
            }
            dst_tile_words[w] = out_w;
        }
        return;
    }
    if (dst_bw == 8u) {
        for (uint32_t w = tx; w < tile_words; w += kBlockThreads) {
            const uint32_t i0 = w << 2u;
            uint32_t out_w = s_codes[i0] & 0xFFu;
            if (i0 + 1u < tile_rows) out_w |= (s_codes[i0 + 1u] & 0xFFu) << 8u;
            if (i0 + 2u < tile_rows) out_w |= (s_codes[i0 + 2u] & 0xFFu) << 16u;
            if (i0 + 3u < tile_rows) out_w |= (s_codes[i0 + 3u] & 0xFFu) << 24u;
            dst_tile_words[w] = out_w;
        }
        return;
    }
    if (dst_bw == 1u) {
        for (uint32_t w = tx; w < tile_words; w += kBlockThreads) {
            const uint32_t i0 = w << 5u;
            const uint32_t n = (tile_rows - i0 < 32u) ? (tile_rows - i0) : 32u;
            uint32_t out_w = 0u;
            for (uint32_t b = 0u; b < n; ++b) {
                out_w |= (s_codes[i0 + b] & 1u) << b;
            }
            dst_tile_words[w] = out_w;
        }
        return;
    }
    const uint32_t mask = (1u << dst_bw) - 1u;
    for (uint32_t w = tx; w < tile_words; w += kBlockThreads) {
        const uint32_t bit_start = w << 5u;
        const uint32_t bit_end = bit_start + 32u;
        uint32_t e = bit_start / dst_bw;
        uint32_t eb = e * dst_bw;
        uint32_t out_w = 0u;
        while (e < tile_rows && eb < bit_end) {
            const uint32_t code = s_codes[e] & mask;
            if (eb >= bit_start) {
                out_w |= (code << (eb - bit_start));
            } else {
                out_w |= (code >> (bit_start - eb));
            }
            eb += dst_bw;
            ++e;
        }
        dst_tile_words[w] = out_w;
    }
}

// 1-launch tiled multi-RG byte-split code decoder + SMEM-reduced weight histogram
// (with optional fused SMEM->bitpacked output when (job.flags & 0x200u) != 0u).
__global__ void BatchDecodeVarcharByteSplitCodesKernel(
    const VarcharBatchJob *jobs, uint32_t num_jobs, uint32_t total_row_tiles,
    const uint8_t *inner_base, uint32_t *d_codes, uint32_t *d_weights, uint32_t *d_err) {
    struct alignas(16) DecodeTileMeta {
        uint32_t job_idx;
        uint32_t local_tile;
        uint32_t code_bytes;
        uint32_t dict_entries;
        uint64_t off_codes;
        uint32_t status;
        uint32_t pad;
    };
    struct alignas(16) HotCodeSlot {
        uint32_t code;
        uint32_t pad[3];
    };
    __shared__ uint32_t s_codes[kDecodeTileRows];
    __shared__ uint32_t s_hist[kBlockThreads];
    __shared__ uint32_t s_hot_cnt[kBlockThreads];
    // Isolate phase-2-written s_hot from phase-1 read-only s_meta so 128-bit
    // vectorized SMEM loads of s_meta cannot alias s_hot across warps.
    __shared__ DecodeTileMeta s_meta;
    __shared__ HotCodeSlot s_hot;
    const uint32_t tx = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_row_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tx == 0u) {
            DevFindVarcharJobByRowTile(jobs, num_jobs, tile_id, s_meta.job_idx, s_meta.local_tile);
            const VarcharBatchJob &job = jobs[s_meta.job_idx];
            TzdbInnerVarcharDictSubstreamHeader sh{};
            const uint32_t st = DevValidateDictSubstreamHdr(job, inner_base + job.in_off, sh);
            s_meta.status = st;
            if (st == 0u) {
                s_meta.code_bytes = sh.code_bytes;
                s_meta.dict_entries = sh.dict_entries;
                const uint64_t ends_padded = (static_cast<uint64_t>(sh.ends_bytes) + 7ULL) & ~7ULL;
                const uint64_t mid_padded =
                    (sh.ends_mode == 2u)
                        ? ((static_cast<uint64_t>(sh.fc_stream_bytes) + 7ULL) & ~7ULL)
                        : ((static_cast<uint64_t>(sh.total_dict_bytes) + 7ULL) & ~7ULL);
                s_meta.off_codes = static_cast<uint64_t>(sizeof(sh)) + ends_padded + mid_padded;
            }
            s_hot.code = 0xFFFFFFFFu;
        }
        if (d_weights != nullptr) {
            s_hist[tx] = 0u;
            s_hot_cnt[tx] = 0u;
        }
        __syncthreads();
        if (s_meta.status != 0u) continue;

        const VarcharBatchJob job = jobs[s_meta.job_idx];
        const bool bitpacked = ((job.flags & 0x200u) != 0u);
        const uint32_t dst_bw = (job.flags >> 16u) & 0x3Fu;
        const bool pack_smem = (bitpacked && dst_bw > 0u && dst_bw < 32u);
        const uint32_t local_tile = s_meta.local_tile;
        const uint32_t r_begin = local_tile * kDecodeTileRows;
        const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                   ? (r_begin + kDecodeTileRows)
                                   : job.row_count;
        const uint8_t *code_planes = inner_base + job.in_off + s_meta.off_codes;
        const uint32_t code_bytes = s_meta.code_bytes;
        const uint32_t dict_entries = s_meta.dict_entries;
        uint32_t *rg_codes = d_codes + job.codes_off;
        uint32_t *rg_weights = d_weights ? (d_weights + job.dict_ends_off) : nullptr;

        uint32_t c_reg[4];
        bool v_reg[4];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t local = tx + k * kBlockThreads;
            const uint32_t r = r_begin + local;
            if (r < r_end) {
                uint32_t code = static_cast<uint32_t>(code_planes[r]);
                if (code_bytes >= 2u) {
                    code |= static_cast<uint32_t>(
                                code_planes[static_cast<size_t>(job.row_count) + r])
                            << 8u;
                }
                if (code_bytes >= 3u) {
                    code |= static_cast<uint32_t>(
                                code_planes[static_cast<size_t>(job.row_count) * 2u + r])
                            << 16u;
                }
                if (code >= dict_entries) {
                    (void)atomicOr(d_err, 1u);
                    v_reg[k] = false;
                    c_reg[k] = 0u;
                    if (pack_smem) s_codes[local] = 0u;
                } else {
                    if (!bitpacked || dst_bw >= 32u) {
                        rg_codes[r] = code;
                    } else if (pack_smem) {
                        s_codes[local] = code;
                    }
                    v_reg[k] = true;
                    c_reg[k] = code;
                    if (k == 0u && tx == 0u && rg_weights != nullptr) s_hot.code = code;
                }
            } else {
                v_reg[k] = false;
                c_reg[k] = 0u;
            }
        }

        if (pack_smem || rg_weights != nullptr) {
            __syncthreads();
        }
        if (pack_smem) {
            DevPackTile1024ToBitpacked(
                s_codes, r_end - r_begin, dst_bw, tx,
                rg_codes + static_cast<size_t>(local_tile) * 32u * static_cast<size_t>(dst_bw));
        }

        if (rg_weights != nullptr) {
            const uint32_t hot = s_hot.code;
            uint32_t local_hot = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                if (v_reg[k]) {
                    const uint32_t code = c_reg[k];
                    if (code == hot) {
                        ++local_hot;
                    } else if (code < kBlockThreads) {
                        (void)atomicAdd(&s_hist[code], 1u);
                    } else {
                        (void)atomicAdd(&rg_weights[code], 1u);
                    }
                }
            }
            s_hot_cnt[tx] = local_hot;
            __syncthreads();

            for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
                if (tx < stride) {
                    s_hot_cnt[tx] += s_hot_cnt[tx + stride];
                }
                __syncthreads();
            }
            if (tx == 0u && hot < dict_entries && s_hot_cnt[0] != 0u) {
                (void)atomicAdd(&rg_weights[hot], s_hot_cnt[0]);
            }
            if (tx < dict_entries && s_hist[tx] != 0u) {
                (void)atomicAdd(&rg_weights[tx], s_hist[tx]);
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeVarcharConstKernel(const VarcharBatchJob *jobs, uint32_t num_jobs,
                                              uint32_t total_row_tiles, const uint8_t *inner_base,
                                              uint8_t *d_bytes, uint32_t *d_ends,
                                              uint32_t *d_codes, uint32_t *d_weights,
                                              uint64_t *d_hash, uint16_t *d_len,
                                              VarcharBatchMetaOut *d_vmeta_out, uint32_t *d_err) {
    __shared__ uint32_t s_codes[kDecodeTileRows];
    __shared__ uint32_t s_cnt0[kBlockThreads];
    __shared__ uint32_t s_cnt1[kBlockThreads];
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_str_len;
    __shared__ uint32_t s_status;
    const uint32_t tx = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_row_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tx == 0u) {
            DevFindVarcharJobByRowTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const VarcharBatchJob &job = jobs[s_job_idx];
            const uint8_t vmode = static_cast<uint8_t>(job.flags & 0xFFu);
            s_status = 0u;
            s_str_len = 0u;
            if (vmode != TZDB_VAL_ALL_NULL) {
                const uint32_t vbytes =
                    (vmode == TZDB_VAL_BITMASK) ? (((job.row_count + 63u) / 64u) * 8u) : 0u;
                if (job.in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) {
                    s_status = 1u;
                    (void)atomicOr(d_err, 1u);
                } else {
                    TzdbInnerVarcharConstHeader ch{};
                    __builtin_memcpy(&ch, inner_base + job.in_off, sizeof(ch));
                    if (ch.num_rows != job.row_count ||
                        static_cast<uint64_t>(sizeof(ch)) + static_cast<uint64_t>(ch.str_len) +
                                static_cast<uint64_t>(vbytes) >
                            static_cast<uint64_t>(job.in_len)) {
                        s_status = 1u;
                        (void)atomicOr(d_err, 1u);
                    } else if ((job.flags & 0x100u) != 0u &&
                               (2u != job.dict_entries || ch.str_len != job.bytes_len)) {
                        s_status = 2u;
                        (void)atomicOr(d_err, 2u);
                    } else {
                        s_str_len = ch.str_len;
                    }
                }
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const VarcharBatchJob job = jobs[s_job_idx];
        const bool bitpacked = ((job.flags & 0x200u) != 0u);
        const uint32_t dst_bw = (job.flags >> 16u) & 0x3Fu;
        const bool pack_smem = (bitpacked && dst_bw > 0u && dst_bw < 32u);
        const uint8_t vmode = static_cast<uint8_t>(job.flags & 0xFFu);
        uint8_t *rg_bytes = d_bytes ? (d_bytes + job.bytes_off) : nullptr;
        uint32_t *rg_ends = d_ends + job.dict_ends_off;
        uint32_t *rg_codes = d_codes ? (d_codes + job.codes_off) : nullptr;
        uint32_t *rg_weights = d_weights ? (d_weights + job.dict_ends_off) : nullptr;
        uint64_t *rg_hash = d_hash ? (d_hash + job.dict_ends_off) : nullptr;
        uint16_t *rg_len = d_len ? (d_len + job.dict_ends_off) : nullptr;

        if (s_local_tile == 0u) {
            const uint32_t slen = s_str_len;
            const uint8_t *str_src =
                (vmode != TZDB_VAL_ALL_NULL)
                    ? (inner_base + job.in_off + sizeof(TzdbInnerVarcharConstHeader))
                    : nullptr;
            if (tx == 0u) {
                rg_ends[0] = 0u;
                if (rg_hash) rg_hash[0] = 0ULL;
                if (rg_len) rg_len[0] = 0xFFFFu;
                if (vmode != TZDB_VAL_ALL_NULL) {
                    rg_ends[1] = slen;
                    if (rg_hash) rg_hash[1] = (slen > 0u) ? DevHashBytes64(str_src, slen) : 0ULL;
                    if (rg_len) rg_len[1] = DevEncodeVNativeLen(slen);
                    if (d_vmeta_out != nullptr) {
                        d_vmeta_out[job.orig_idx].empty_code =
                            (slen == 0u) ? 1u : static_cast<uint32_t>(TZDB_NO_EMPTY_CODE);
                        d_vmeta_out[job.orig_idx].has_null =
                            (vmode == TZDB_VAL_BITMASK) ? 1u : 0u;
                        d_vmeta_out[job.orig_idx].bit_width = 1u;
                        d_vmeta_out[job.orig_idx]._pad = 0u;
                    }
                } else if (d_vmeta_out != nullptr) {
                    d_vmeta_out[job.orig_idx].empty_code = static_cast<uint32_t>(TZDB_NO_EMPTY_CODE);
                    d_vmeta_out[job.orig_idx].has_null = (job.row_count > 0u) ? 1u : 0u;
                    d_vmeta_out[job.orig_idx].bit_width = 0u;
                    d_vmeta_out[job.orig_idx]._pad = 0u;
                }
            }
            if (vmode != TZDB_VAL_ALL_NULL && slen > 0u) {
                for (uint32_t k = tx; k < slen; k += kBlockThreads) {
                    rg_bytes[k] = str_src[k];
                }
            }
        }

        const uint32_t r_begin = s_local_tile * kDecodeTileRows;
        const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                   ? (r_begin + kDecodeTileRows)
                                   : job.row_count;
        const uint32_t vbytes =
            (vmode == TZDB_VAL_BITMASK) ? (((job.row_count + 63u) / 64u) * 8u) : 0u;
        const uint8_t *vptr =
            (vmode == TZDB_VAL_BITMASK) ? (inner_base + job.in_off + (job.in_len - vbytes)) : nullptr;

        uint32_t c0 = 0u, c1 = 0u;
        for (uint32_t r = r_begin + tx; r < r_end; r += kBlockThreads) {
            uint32_t code = 1u;
            if (vmode == TZDB_VAL_ALL_NULL) {
                code = 0u;
            } else if (vmode == TZDB_VAL_BITMASK && vptr != nullptr) {
                code = DevValidBitBytes(vptr, r) ? 1u : 0u;
            }
            if (!bitpacked || dst_bw >= 32u) {
                if (rg_codes) rg_codes[r] = code;
            } else if (pack_smem) {
                s_codes[r - r_begin] = code;
            }
            if (code == 0u) ++c0;
            else ++c1;
        }

        if (pack_smem) {
            __syncthreads();
            if (rg_codes) {
                DevPackTile1024ToBitpacked(
                    s_codes, r_end - r_begin, dst_bw, tx,
                    rg_codes + static_cast<size_t>(s_local_tile) * 32u * static_cast<size_t>(dst_bw));
            }
        }

        if (rg_weights != nullptr) {
            s_cnt0[tx] = c0;
            s_cnt1[tx] = c1;
            __syncthreads();
            for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
                if (tx < stride) {
                    s_cnt0[tx] += s_cnt0[tx + stride];
                    s_cnt1[tx] += s_cnt1[tx + stride];
                }
                __syncthreads();
            }
            if (tx == 0u) {
                if (s_cnt0[0] != 0u) (void)atomicAdd(&rg_weights[0], s_cnt0[0]);
                if (s_cnt1[0] != 0u && vmode != TZDB_VAL_ALL_NULL) {
                    (void)atomicAdd(&rg_weights[1], s_cnt1[0]);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeVarcharRawKernel(const VarcharBatchJob *jobs, uint32_t num_jobs,
                                            uint32_t total_row_tiles, const uint8_t *inner_base,
                                            uint8_t *d_bytes, uint32_t *d_ends, uint32_t *d_codes,
                                            uint32_t *d_weights, uint64_t *d_hash, uint16_t *d_len,
                                            VarcharBatchMetaOut *d_vmeta_out, uint32_t *d_err) {
    __shared__ uint32_t s_codes[kDecodeTileRows];
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_total_bytes;
    __shared__ uint32_t s_status;
    const uint32_t tx = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_row_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tx == 0u) {
            DevFindVarcharJobByRowTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const VarcharBatchJob &job = jobs[s_job_idx];
            const uint8_t vmode = static_cast<uint8_t>(job.flags & 0xFFu);
            const uint32_t vbytes =
                (vmode == TZDB_VAL_BITMASK) ? (((job.row_count + 63u) / 64u) * 8u) : 0u;
            s_status = 0u;
            s_total_bytes = 0u;
            if (job.in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) {
                s_status = 1u;
                (void)atomicOr(d_err, 1u);
            } else {
                TzdbInnerVarcharRawHeader rh{};
                __builtin_memcpy(&rh, inner_base + job.in_off, sizeof(rh));
                const uint64_t need = static_cast<uint64_t>(sizeof(rh)) +
                                      (static_cast<uint64_t>(job.row_count) + 1ULL) * 4ULL +
                                      static_cast<uint64_t>(rh.total_bytes);
                if (rh.num_rows != job.row_count ||
                    need + static_cast<uint64_t>(vbytes) > static_cast<uint64_t>(job.in_len)) {
                    s_status = 1u;
                    (void)atomicOr(d_err, 1u);
                } else if ((job.flags & 0x100u) != 0u &&
                           ((job.row_count + 1u) != job.dict_entries ||
                            rh.total_bytes != job.bytes_len)) {
                    s_status = 2u;
                    (void)atomicOr(d_err, 2u);
                } else {
                    s_total_bytes = rh.total_bytes;
                }
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const VarcharBatchJob job = jobs[s_job_idx];
        const bool bitpacked = ((job.flags & 0x200u) != 0u);
        const uint32_t dst_bw = (job.flags >> 16u) & 0x3Fu;
        const bool pack_smem = (bitpacked && dst_bw > 0u && dst_bw < 32u);
        const uint8_t vmode = static_cast<uint8_t>(job.flags & 0xFFu);
        const uint32_t total_bytes = s_total_bytes;
        const uint8_t *d_in = inner_base + job.in_off;
        const uint8_t *offs_bytes = d_in + sizeof(TzdbInnerVarcharRawHeader);
        const uint8_t *raw_bytes =
            offs_bytes + (static_cast<size_t>(job.row_count) + 1u) * sizeof(uint32_t);
        const uint32_t vbytes =
            (vmode == TZDB_VAL_BITMASK) ? (((job.row_count + 63u) / 64u) * 8u) : 0u;
        const uint8_t *vptr = (vmode == TZDB_VAL_BITMASK) ? (d_in + (job.in_len - vbytes)) : nullptr;

        uint8_t *rg_bytes = d_bytes ? (d_bytes + job.bytes_off) : nullptr;
        uint32_t *rg_ends = d_ends + job.dict_ends_off;
        uint32_t *rg_codes = d_codes ? (d_codes + job.codes_off) : nullptr;
        uint32_t *rg_weights = d_weights ? (d_weights + job.dict_ends_off) : nullptr;
        uint64_t *rg_hash = d_hash ? (d_hash + job.dict_ends_off) : nullptr;
        uint16_t *rg_len = d_len ? (d_len + job.dict_ends_off) : nullptr;

        if (s_local_tile == 0u && tx == 0u) {
            rg_ends[0] = 0u;
            if (rg_hash) rg_hash[0] = 0ULL;
            if (rg_len) rg_len[0] = 0xFFFFu;
            if (d_vmeta_out != nullptr) {
                d_vmeta_out[job.orig_idx].empty_code = static_cast<uint32_t>(TZDB_NO_EMPTY_CODE);
                d_vmeta_out[job.orig_idx].has_null = (vmode == TZDB_VAL_BITMASK) ? 1u : 0u;
                d_vmeta_out[job.orig_idx].bit_width = DevBitsRequiredU32(job.row_count);
                d_vmeta_out[job.orig_idx]._pad = 0u;
            }
        }

        const uint32_t r_begin = s_local_tile * kDecodeTileRows;
        const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                   ? (r_begin + kDecodeTileRows)
                                   : job.row_count;
        for (uint32_t r = r_begin + tx; r < r_end; r += kBlockThreads) {
            const uint32_t off0 = DevReadU32Le(offs_bytes + static_cast<size_t>(r) * 4u);
            const uint32_t off1 = DevReadU32Le(offs_bytes + static_cast<size_t>(r + 1u) * 4u);
            if (off0 > off1 || off1 > total_bytes) {
                if (pack_smem) s_codes[r - r_begin] = 0u;
                (void)atomicOr(d_err, 1u);
                continue;
            }
            const uint32_t len = off1 - off0;
            const uint32_t e = r + 1u;
            rg_ends[e] = off1;
            uint8_t *dst_ptr = nullptr;
            if (len > 0u) {
                dst_ptr = rg_bytes + (total_bytes - off1);
                for (uint32_t k = 0u; k < len; ++k) dst_ptr[k] = raw_bytes[off0 + k];
            }
            if (rg_hash) rg_hash[e] = (len > 0u) ? DevHashBytes64(dst_ptr, len) : 0ULL;
            if (rg_len) rg_len[e] = DevEncodeVNativeLen(len);
            bool valid = true;
            if (vmode == TZDB_VAL_ALL_NULL) valid = false;
            else if (vmode == TZDB_VAL_BITMASK && vptr != nullptr) valid = DevValidBitBytes(vptr, r);
            const uint32_t code = valid ? e : 0u;
            if (!bitpacked || dst_bw >= 32u) {
                if (rg_codes) rg_codes[r] = code;
            } else if (pack_smem) {
                s_codes[r - r_begin] = code;
            }
            if (rg_weights) (void)atomicAdd(&rg_weights[code], 1u);
        }
        if (pack_smem) {
            __syncthreads();
            if (rg_codes) {
                DevPackTile1024ToBitpacked(
                    s_codes, r_end - r_begin, dst_bw, tx,
                    rg_codes + static_cast<size_t>(s_local_tile) * 32u * static_cast<size_t>(dst_bw));
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeVarcharFcDictGroupsKernel(
    const VarcharBatchJob *jobs, uint32_t num_jobs, uint32_t total_group_tiles,
    const uint8_t *inner_base, uint8_t *d_bytes, uint32_t *d_ends, uint64_t *d_hash,
    uint16_t *d_len, VarcharBatchMetaOut *d_vmeta_out, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ TzdbInnerVarcharFcDictHeader s_fh;
    __shared__ uint32_t s_ng;
    __shared__ uint32_t s_status;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_group_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tid == 0u) {
            DevFindVarcharJobByGroupTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const VarcharBatchJob &job = jobs[s_job_idx];
            s_status = 0u;
            s_ng = 0u;
            if (job.in_len < sizeof(TzdbInnerVarcharFcDictHeader)) {
                s_status = 1u;
                (void)atomicOr(d_err, 1u);
            } else {
                TzdbInnerVarcharFcDictHeader fh{};
                __builtin_memcpy(&fh, inner_base + job.in_off, sizeof(fh));
                if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
                    s_status = 1u;
                    (void)atomicOr(d_err, 1u);
                } else {
                    const uint32_t ng =
                        (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
                    const uint64_t fc_pad = (static_cast<uint64_t>(fh.fc_stream_bytes) + 3ULL) & ~3ULL;
                    const uint64_t need = static_cast<uint64_t>(sizeof(fh)) +
                                          static_cast<uint64_t>(ng) * 8ULL + fc_pad +
                                          static_cast<uint64_t>(fh.codes_bytes);
                    if (need > static_cast<uint64_t>(job.in_len) ||
                        fh.codes_bytes < DevBitpackBytesU32(job.row_count, fh.bit_width)) {
                        s_status = 1u;
                        (void)atomicOr(d_err, 1u);
                    } else if ((job.flags & 0x100u) != 0u &&
                               (fh.dict_entries != job.dict_entries ||
                                fh.total_dict_bytes != job.bytes_len ||
                                fh.restart_interval != TZDB_FC_RESTART_INTERVAL)) {
                        s_status = 2u;
                        (void)atomicOr(d_err, 2u);
                    } else {
                        s_fh = fh;
                        s_ng = ng;
                        if (s_local_tile == 0u && d_vmeta_out != nullptr) {
                            d_vmeta_out[job.orig_idx].empty_code = fh.empty_code;
                            d_vmeta_out[job.orig_idx].has_null = fh.has_null;
                            d_vmeta_out[job.orig_idx].bit_width = fh.bit_width;
                            d_vmeta_out[job.orig_idx]._pad = 0u;
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const uint32_t g = s_local_tile * kBlockThreads + tid;
        if (g < s_ng) {
            const VarcharBatchJob job = jobs[s_job_idx];
            const TzdbInnerVarcharFcDictHeader fh = s_fh;
            const uint8_t *d_in = inner_base + job.in_off;
            const size_t off_ro = sizeof(fh);
            const size_t off_roo = off_ro + static_cast<size_t>(s_ng) * 4u;
            const size_t off_fc = off_roo + static_cast<size_t>(s_ng) * 4u;
            uint8_t *rg_bytes = d_bytes ? (d_bytes + job.bytes_off) : nullptr;
            uint32_t *rg_ends = d_ends + job.dict_ends_off;
            uint64_t *rg_hash = d_hash ? (d_hash + job.dict_ends_off) : nullptr;
            uint16_t *rg_len = d_len ? (d_len + job.dict_ends_off) : nullptr;
            DevDecodeFcGroup(d_in + off_fc, fh.fc_stream_bytes, d_in + off_ro, d_in + off_roo, g,
                             fh.dict_entries, fh.total_dict_bytes, fh.restart_interval, rg_bytes,
                             rg_ends, rg_hash, rg_len, d_err);
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeVarcharFcCodesKernel(const VarcharBatchJob *jobs, uint32_t num_jobs,
                                                uint32_t total_row_tiles, const uint8_t *inner_base,
                                                uint32_t *d_codes, uint32_t *d_weights,
                                                uint32_t *d_err) {
    struct alignas(16) DecodeTileMeta {
        uint32_t job_idx;
        uint32_t local_tile;
        uint32_t bit_width;
        uint32_t dict_entries;
        uint64_t off_codes;
        uint32_t status;
        uint32_t pad;
    };
    struct alignas(16) HotCodeSlot {
        uint32_t code;
        uint32_t pad[3];
    };
    __shared__ uint32_t s_codes[kDecodeTileRows];
    __shared__ uint32_t s_hist[kBlockThreads];
    __shared__ uint32_t s_hot_cnt[kBlockThreads];
    // Isolate phase-2-written s_hot from phase-1 read-only s_meta so 128-bit
    // vectorized SMEM loads of s_meta cannot alias s_hot across warps.
    __shared__ DecodeTileMeta s_meta;
    __shared__ HotCodeSlot s_hot;
    const uint32_t tx = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_row_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tx == 0u) {
            DevFindVarcharJobByRowTile(jobs, num_jobs, tile_id, s_meta.job_idx, s_meta.local_tile);
            const VarcharBatchJob &job = jobs[s_meta.job_idx];
            s_meta.status = 0u;
            s_hot.code = 0xFFFFFFFFu;
            if (job.in_len < sizeof(TzdbInnerVarcharFcDictHeader)) {
                s_meta.status = 1u;
            } else {
                TzdbInnerVarcharFcDictHeader fh{};
                __builtin_memcpy(&fh, inner_base + job.in_off, sizeof(fh));
                if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
                    s_meta.status = 1u;
                } else {
                    const uint32_t ng =
                        (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
                    const uint64_t fc_pad = (static_cast<uint64_t>(fh.fc_stream_bytes) + 3ULL) & ~3ULL;
                    const uint64_t off_codes = static_cast<uint64_t>(sizeof(fh)) +
                                               static_cast<uint64_t>(ng) * 8ULL + fc_pad;
                    if (off_codes + static_cast<uint64_t>(fh.codes_bytes) >
                            static_cast<uint64_t>(job.in_len) ||
                        fh.codes_bytes < DevBitpackBytesU32(job.row_count, fh.bit_width)) {
                        s_meta.status = 1u;
                    } else if ((job.flags & 0x100u) != 0u &&
                               (fh.dict_entries != job.dict_entries ||
                                fh.total_dict_bytes != job.bytes_len ||
                                fh.restart_interval != TZDB_FC_RESTART_INTERVAL)) {
                        s_meta.status = 2u;
                    } else {
                        s_meta.bit_width = fh.bit_width;
                        s_meta.dict_entries = fh.dict_entries;
                        s_meta.off_codes = off_codes;
                    }
                }
            }
        }
        if (d_weights != nullptr) {
            s_hist[tx] = 0u;
            s_hot_cnt[tx] = 0u;
        }
        __syncthreads();
        if (s_meta.status != 0u) continue;

        const VarcharBatchJob job = jobs[s_meta.job_idx];
        const bool bitpacked = ((job.flags & 0x200u) != 0u);
        const uint32_t dst_bw = (job.flags >> 16u) & 0x3Fu;
        const bool pack_smem = (bitpacked && dst_bw > 0u && dst_bw < 32u);
        const uint32_t local_tile = s_meta.local_tile;
        const uint32_t r_begin = local_tile * kDecodeTileRows;
        const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                   ? (r_begin + kDecodeTileRows)
                                   : job.row_count;
        const uint8_t *packed_codes = inner_base + job.in_off + s_meta.off_codes;
        const uint32_t bw = s_meta.bit_width;
        const uint32_t dict_entries = s_meta.dict_entries;
        uint32_t *rg_codes = d_codes + job.codes_off;
        uint32_t *rg_weights = d_weights ? (d_weights + job.dict_ends_off) : nullptr;

        uint32_t c_reg[4];
        bool v_reg[4];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t local = tx + k * kBlockThreads;
            const uint32_t r = r_begin + local;
            if (r < r_end) {
                const uint32_t code = DevUnpackU32(packed_codes, r, bw);
                if (code >= dict_entries) {
                    (void)atomicOr(d_err, 1u);
                    v_reg[k] = false;
                    c_reg[k] = 0u;
                    if (pack_smem) s_codes[local] = 0u;
                } else {
                    if (!bitpacked || dst_bw >= 32u) {
                        rg_codes[r] = code;
                    } else if (pack_smem) {
                        s_codes[local] = code;
                    }
                    v_reg[k] = true;
                    c_reg[k] = code;
                    if (k == 0u && tx == 0u && rg_weights != nullptr) s_hot.code = code;
                }
            } else {
                v_reg[k] = false;
                c_reg[k] = 0u;
            }
        }

        if (pack_smem || rg_weights != nullptr) {
            __syncthreads();
        }
        if (pack_smem) {
            DevPackTile1024ToBitpacked(
                s_codes, r_end - r_begin, dst_bw, tx,
                rg_codes + static_cast<size_t>(local_tile) * 32u * static_cast<size_t>(dst_bw));
        }

        if (rg_weights != nullptr) {
            const uint32_t hot = s_hot.code;
            uint32_t local_hot = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                if (v_reg[k]) {
                    const uint32_t code = c_reg[k];
                    if (code == hot) {
                        ++local_hot;
                    } else if (code < kBlockThreads) {
                        (void)atomicAdd(&s_hist[code], 1u);
                    } else {
                        (void)atomicAdd(&rg_weights[code], 1u);
                    }
                }
            }
            s_hot_cnt[tx] = local_hot;
            __syncthreads();

            for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
                if (tx < stride) {
                    s_hot_cnt[tx] += s_hot_cnt[tx + stride];
                }
                __syncthreads();
            }
            if (tx == 0u && hot < dict_entries && s_hot_cnt[0] != 0u) {
                (void)atomicAdd(&rg_weights[hot], s_hot_cnt[0]);
            }
            if (tx < dict_entries && s_hist[tx] != 0u) {
                (void)atomicAdd(&rg_weights[tx], s_hist[tx]);
            }
        }
        __syncthreads();
    }
}


__device__ __forceinline__ uint64_t DevFsstBlockInclusiveScan256(uint64_t val, uint32_t tid,
                                                                 uint64_t s_scan[2][kBlockThreads],
                                                                 uint64_t *out_total) {
    uint32_t src = 0u;
    uint32_t dst = 1u;
    s_scan[src][tid] = val;
    __syncthreads();
    for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
        const uint64_t prev = (tid >= off) ? s_scan[src][tid - off] : 0ULL;
        s_scan[dst][tid] = s_scan[src][tid] + prev;
        __syncthreads();
        const uint32_t tmp = src;
        src = dst;
        dst = tmp;
    }
    if (out_total) *out_total = s_scan[src][kBlockThreads - 1u];
    const uint64_t res = s_scan[src][tid];
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint32_t DevFsstReadLen(const uint8_t *p, uint32_t idx, uint8_t w) {
    if (w == 1u) return static_cast<uint32_t>(p[idx]);
    if (w == 2u) {
        const size_t off = static_cast<size_t>(idx) * 2u;
        return static_cast<uint32_t>(p[off]) | (static_cast<uint32_t>(p[off + 1u]) << 8u);
    }
    return DevReadU32Le(p + static_cast<size_t>(idx) * 4u);
}

__global__ void BatchDecodeVarcharFsstKernel(
    const VarcharBatchJob *jobs, uint32_t num_jobs, const uint8_t *inner_base,
    uint8_t *d_bytes, uint32_t *d_ends, uint32_t *d_codes, uint32_t *d_weights,
    uint64_t *d_hash, uint16_t *d_len, VarcharBatchMetaOut *d_vmeta_out, uint32_t *d_err) {
    __shared__ TzdbInnerVarcharFsstHeader s_hdr;
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint64_t s_rlen[kDecodeTileRows];
    __shared__ uint64_t s_clen[kDecodeTileRows];
    __shared__ uint64_t s_scan[2][kBlockThreads];
    __shared__ uint64_t s_off_sym;
    __shared__ uint64_t s_off_rlens;
    __shared__ uint64_t s_off_clens;
    __shared__ uint64_t s_off_pay;
    __shared__ uint32_t s_status;
    const uint32_t tx = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t j = static_cast<uint32_t>(blockIdx.x); j < num_jobs;
         j += static_cast<uint32_t>(gridDim.x)) {
        if (j != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        const VarcharBatchJob job = jobs[j];
        const uint8_t vmode = static_cast<uint8_t>(job.flags & 0xFFu);
        const uint32_t vbytes =
            (vmode == TZDB_VAL_BITMASK) ? (((job.row_count + 63u) / 64u) * 8u) : 0u;
        const uint8_t *d_in = inner_base + job.in_off;

        if (tx == 0u) {
            s_status = 0u;
            if (job.in_len < sizeof(TzdbInnerVarcharFsstHeader) + vbytes) {
                s_status = 1u;
                (void)atomicOr(d_err, 1u);
            } else {
                TzdbInnerVarcharFsstHeader hdr{};
                __builtin_memcpy(&hdr, d_in, sizeof(hdr));
                const bool w_ok =
                    (hdr.raw_len_bytes == 1u || hdr.raw_len_bytes == 2u || hdr.raw_len_bytes == 4u) &&
                    (hdr.num_symbols == 0u
                         ? (hdr.comp_len_bytes == 0u)
                         : (hdr.comp_len_bytes == 1u || hdr.comp_len_bytes == 2u ||
                            hdr.comp_len_bytes == 4u));
                const uint64_t off_p = sizeof(hdr);
                const uint64_t off_s = off_p + ((static_cast<uint64_t>(hdr.prefix_len) + 7ULL) & ~7ULL);
                const uint64_t off_rl =
                    off_s + ((hdr.num_symbols > 0u) ? static_cast<uint64_t>(TZDB_FSST_TABLE_BYTES) : 0ULL);
                const uint64_t off_cl =
                    off_rl + ((static_cast<uint64_t>(hdr.num_rows) * hdr.raw_len_bytes + 7ULL) & ~7ULL);
                const uint64_t off_pay =
                    off_cl + ((hdr.num_symbols > 0u)
                                  ? ((static_cast<uint64_t>(hdr.num_rows) * hdr.comp_len_bytes + 7ULL) & ~7ULL)
                                  : 0ULL);
                const uint64_t dend = off_pay + static_cast<uint64_t>(hdr.total_comp_bytes);
                const uint64_t need = (vbytes > 0u) ? (((dend + 7ULL) & ~7ULL) + vbytes) : dend;
                if (hdr.num_rows != job.row_count || hdr.num_symbols > 255u || !w_ok ||
                    need > static_cast<uint64_t>(job.in_len)) {
                    s_status = 1u;
                    (void)atomicOr(d_err, 1u);
                } else if ((job.flags & 0x100u) != 0u &&
                           ((job.row_count + 1u) != job.dict_entries ||
                            hdr.total_raw_bytes != job.bytes_len)) {
                    s_status = 2u;
                    (void)atomicOr(d_err, 2u);
                } else {
                    s_hdr = hdr;
                    s_off_sym = off_s;
                    s_off_rlens = off_rl;
                    s_off_clens = off_cl;
                    s_off_pay = off_pay;
                }
            }
        }
        __syncthreads();
        if (s_status != 0u) continue;

        const TzdbInnerVarcharFsstHeader hdr = s_hdr;
        if (hdr.num_symbols > 0u) {
            const uint8_t *sym_src = d_in + s_off_sym;
            uint64_t sw = 0ULL;
            __builtin_memcpy(&sw, sym_src + 256u + static_cast<size_t>(tx) * 8u, 8u);
            s_fsst.sym[tx] = sw;
            s_fsst.slen[tx] = sym_src[tx];
        }
        __syncthreads();

        const uint8_t *prefix_ptr = d_in + sizeof(TzdbInnerVarcharFsstHeader);
        const uint8_t *rlens_ptr = d_in + s_off_rlens;
        const uint8_t *clens_ptr = (hdr.num_symbols > 0u) ? (d_in + s_off_clens) : nullptr;
        const uint8_t *pay = d_in + s_off_pay;
        const uint8_t *vptr = (vmode == TZDB_VAL_BITMASK) ? (d_in + (job.in_len - vbytes)) : nullptr;

        uint8_t *rg_bytes = d_bytes ? (d_bytes + job.bytes_off) : nullptr;
        uint32_t *rg_ends = d_ends + job.dict_ends_off;
        uint32_t *rg_codes = d_codes ? (d_codes + job.codes_off) : nullptr;
        uint32_t *rg_weights = d_weights ? (d_weights + job.dict_ends_off) : nullptr;
        uint64_t *rg_hash = d_hash ? (d_hash + job.dict_ends_off) : nullptr;
        uint16_t *rg_len = d_len ? (d_len + job.dict_ends_off) : nullptr;

        if (tx == 0u) {
            rg_ends[0] = 0u;
            if (rg_hash) rg_hash[0] = 0ULL;
            if (rg_len) rg_len[0] = 0xFFFFu;
            if (d_vmeta_out != nullptr) {
                d_vmeta_out[job.orig_idx].empty_code = static_cast<uint32_t>(TZDB_NO_EMPTY_CODE);
                d_vmeta_out[job.orig_idx].has_null = (vmode == TZDB_VAL_BITMASK) ? 1u : 0u;
                d_vmeta_out[job.orig_idx].bit_width = DevBitsRequiredU32(job.row_count);
                d_vmeta_out[job.orig_idx]._pad = 0u;
            }
        }

        uint64_t raw_carry = 0ULL;
        uint64_t comp_carry = 0ULL;
        const uint64_t tot_raw_u64 = static_cast<uint64_t>(hdr.total_raw_bytes);
        const uint64_t tot_comp_u64 = static_cast<uint64_t>(hdr.total_comp_bytes);
        for (uint32_t base = 0u; base < job.row_count; base += kDecodeTileRows) {
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t local = tx + k * kBlockThreads;
                const uint32_t r = base + local;
                uint32_t rl = 0u;
                uint32_t cl = 0u;
                if (r < job.row_count) {
                    const bool valid =
                        (vmode != TZDB_VAL_ALL_NULL) &&
                        (vmode != TZDB_VAL_BITMASK || vptr == nullptr || DevValidBitBytes(vptr, r));
                    rl = DevFsstReadLen(rlens_ptr, r, hdr.raw_len_bytes);
                    if (hdr.num_symbols > 0u) {
                        cl = DevFsstReadLen(clens_ptr, r, hdr.comp_len_bytes);
                    } else if (valid) {
                        cl = (rl >= hdr.prefix_len) ? (rl - hdr.prefix_len) : 0u;
                    }
                    if (rl > hdr.total_raw_bytes || cl > hdr.total_comp_bytes) {
                        (void)atomicOr(d_err, 1u);
                        rl = 0u;
                        cl = 0u;
                    }
                }
                s_rlen[local] = static_cast<uint64_t>(rl);
                s_clen[local] = static_cast<uint64_t>(cl);
            }
            __syncthreads();

            const uint32_t b4 = tx * 4u;
            const uint64_t r0 = s_rlen[b4 + 0u];
            const uint64_t r1 = r0 + s_rlen[b4 + 1u];
            const uint64_t r2 = r1 + s_rlen[b4 + 2u];
            const uint64_t r3 = r2 + s_rlen[b4 + 3u];
            uint64_t r_tile_tot = 0ULL;
            const uint64_t r_inc = DevFsstBlockInclusiveScan256(r3, tx, s_scan, &r_tile_tot);
            const uint64_t r_exc = raw_carry + (r_inc - r3);
            s_rlen[b4 + 0u] = r_exc + r0;
            s_rlen[b4 + 1u] = r_exc + r1;
            s_rlen[b4 + 2u] = r_exc + r2;
            s_rlen[b4 + 3u] = r_exc + r3;

            const uint64_t c0 = s_clen[b4 + 0u];
            const uint64_t c1 = c0 + s_clen[b4 + 1u];
            const uint64_t c2 = c1 + s_clen[b4 + 2u];
            const uint64_t c3 = c2 + s_clen[b4 + 3u];
            uint64_t c_tile_tot = 0ULL;
            const uint64_t c_inc = DevFsstBlockInclusiveScan256(c3, tx, s_scan, &c_tile_tot);
            const uint64_t c_exc = comp_carry + (c_inc - c3);
            s_clen[b4 + 0u] = c_exc + c0;
            s_clen[b4 + 1u] = c_exc + c1;
            s_clen[b4 + 2u] = c_exc + c2;
            s_clen[b4 + 3u] = c_exc + c3;
            __syncthreads();

            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t local = tx + k * kBlockThreads;
                const uint32_t r = base + local;
                if (r < job.row_count) {
                    const uint64_t raw_end = s_rlen[local];
                    const uint64_t raw_beg = (local == 0u) ? raw_carry : s_rlen[local - 1u];
                    const uint64_t comp_end = s_clen[local];
                    const uint64_t comp_beg = (local == 0u) ? comp_carry : s_clen[local - 1u];
                    const bool bounds_ok =
                        (raw_beg <= raw_end && comp_beg <= comp_end &&
                         raw_end <= tot_raw_u64 && comp_end <= tot_comp_u64);
                    const uint32_t rlen = bounds_ok ? static_cast<uint32_t>(raw_end - raw_beg) : 0u;
                    const uint32_t clen = bounds_ok ? static_cast<uint32_t>(comp_end - comp_beg) : 0u;
                    const uint32_t e = r + 1u;
                    const bool valid =
                        (vmode != TZDB_VAL_ALL_NULL) &&
                        (vmode != TZDB_VAL_BITMASK || vptr == nullptr || DevValidBitBytes(vptr, r));
                    rg_ends[e] = bounds_ok ? static_cast<uint32_t>(raw_end) : 0u;
                    uint8_t *dst_ptr = nullptr;
                    if (!bounds_ok) {
                        (void)atomicOr(d_err, 1u);
                    } else if (!valid) {
                        if (rlen != 0u) (void)atomicOr(d_err, 1u);
                    } else if (rlen < hdr.prefix_len) {
                        (void)atomicOr(d_err, 1u);
                    } else if (rlen > 0u) {
                        dst_ptr = rg_bytes + (tot_raw_u64 - raw_end);
                        for (uint32_t pi = 0u; pi < hdr.prefix_len; ++pi) {
                            dst_ptr[pi] = prefix_ptr[pi];
                        }
                        uint32_t cur = hdr.prefix_len;
                        if (hdr.num_symbols == 0u) {
                            const uint32_t cb32 = static_cast<uint32_t>(comp_beg);
                            for (uint32_t si = 0u; si < clen; ++si) {
                                dst_ptr[cur++] = pay[cb32 + si];
                            }
                        } else {
                            uint32_t p = static_cast<uint32_t>(comp_beg);
                            const uint32_t ce32 = static_cast<uint32_t>(comp_end);
                            while (p < ce32) {
                                const uint8_t code = pay[p++];
                                if (code == TZDB_FSST_ESCAPE_CODE) {
                                    if (p >= ce32 || cur >= rlen) {
                                        (void)atomicOr(d_err, 1u);
                                        break;
                                    }
                                    dst_ptr[cur++] = pay[p++];
                                } else {
                                    if (code >= hdr.num_symbols) {
                                        (void)atomicOr(d_err, 1u);
                                        break;
                                    }
                                    const uint32_t sl = static_cast<uint32_t>(s_fsst.slen[code]);
                                    if (sl == 0u || sl > 8u || sl > rlen - cur) {
                                        (void)atomicOr(d_err, 1u);
                                        break;
                                    }
                                    uint64_t sw = s_fsst.sym[code];
                                    for (uint32_t si = 0u; si < sl; ++si) {
                                        dst_ptr[cur++] = static_cast<uint8_t>(sw & 0xFFu);
                                        sw >>= 8u;
                                    }
                                }
                            }
                        }
                        if (cur != rlen) (void)atomicOr(d_err, 1u);
                    }
                    if (rg_hash) rg_hash[e] = (dst_ptr != nullptr && rlen > 0u) ? DevHashBytes64(dst_ptr, rlen) : 0ULL;
                    if (rg_len) rg_len[e] = DevEncodeVNativeLen((bounds_ok && valid && rlen >= hdr.prefix_len) ? rlen : 0u);
                    const uint32_t code = valid ? e : 0u;
                    if (rg_codes) rg_codes[r] = code;
                    if (rg_weights) (void)atomicAdd(&rg_weights[code], 1u);
                }
            }
            __syncthreads();
            raw_carry += r_tile_tot;
            comp_carry += c_tile_tot;
        }
        if (tx == 0u && (raw_carry != tot_raw_u64 || comp_carry != tot_comp_u64)) {
            (void)atomicOr(d_err, 1u);
        }
    }
}

__global__ void WarmupTzdbDecodeVarcharNoopKernel() {}

} // namespace

void WarmupTzdbDecodeVarcharModule(hipStream_t stream) {
    WarmupTzdbDecodeVarcharNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}

int32_t LaunchVarcharAsyncWaveKernels(
    const VarcharBatchJob *d_slot_jobs, uint32_t off_sub, uint32_t num_sub, uint32_t sub_byte_tiles,
    uint32_t sub_row_tiles, uint32_t off_const, uint32_t num_const, uint32_t const_row_tiles,
    uint32_t off_raw, uint32_t num_raw, uint32_t raw_row_tiles, uint32_t off_fc, uint32_t num_fc,
    uint32_t fc_group_tiles, uint32_t fc_row_tiles, const uint8_t *inner_dev_base, uint8_t *d_bytes,
    uint32_t *d_dict_ends, uint32_t *d_packed_u32, uint32_t *d_dict_weights,
    VarcharBatchMetaOut *d_vmeta_out, uint32_t *wave_err_ptr, hipStream_t stream) {
    if (num_sub > 0u) {
        const uint32_t dgrid = std::min<uint32_t>(num_sub, kMaxGridBlocks);
        BatchDecodeVarcharDictSubstreamDictKernel<<<dgrid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_sub, num_sub, inner_dev_base, d_bytes, d_dict_ends, nullptr, nullptr,
            d_vmeta_out, wave_err_ptr);
        if (sub_byte_tiles > 0u) {
            const uint32_t bgrid = std::min<uint32_t>(sub_byte_tiles, kMaxGridBlocks);
            BatchCopyVarcharDictBytesKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                d_slot_jobs + off_sub, num_sub, sub_byte_tiles, inner_dev_base, d_dict_ends,
                d_bytes, wave_err_ptr);
        }
        if (sub_row_tiles > 0u) {
            const uint32_t rgrid = std::min<uint32_t>(sub_row_tiles, kMaxGridBlocks);
            BatchDecodeVarcharByteSplitCodesKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                d_slot_jobs + off_sub, num_sub, sub_row_tiles, inner_dev_base, d_packed_u32,
                d_dict_weights, wave_err_ptr);
        }
    }
    if (num_const > 0u) {
        const uint32_t grid = std::min<uint32_t>(const_row_tiles, kMaxGridBlocks);
        BatchDecodeVarcharConstKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_const, num_const, const_row_tiles, inner_dev_base, d_bytes,
            d_dict_ends, d_packed_u32, d_dict_weights, nullptr, nullptr, d_vmeta_out, wave_err_ptr);
    }
    if (num_raw > 0u) {
        const uint32_t grid = std::min<uint32_t>(raw_row_tiles, kMaxGridBlocks);
        BatchDecodeVarcharRawKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_raw, num_raw, raw_row_tiles, inner_dev_base, d_bytes, d_dict_ends,
            d_packed_u32, d_dict_weights, nullptr, nullptr, d_vmeta_out, wave_err_ptr);
    }
    if (num_fc > 0u) {
        const uint32_t ggrid = std::min<uint32_t>(fc_group_tiles, kMaxGridBlocks);
        BatchDecodeVarcharFcDictGroupsKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_fc, num_fc, fc_group_tiles, inner_dev_base, d_bytes, d_dict_ends,
            nullptr, nullptr, d_vmeta_out, wave_err_ptr);
        if (fc_row_tiles > 0u) {
            const uint32_t rgrid = std::min<uint32_t>(fc_row_tiles, kMaxGridBlocks);
            BatchDecodeVarcharFcCodesKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                d_slot_jobs + off_fc, num_fc, fc_row_tiles, inner_dev_base, d_packed_u32,
                d_dict_weights, wave_err_ptr);
        }
    }
    if (hipGetLastError() != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    return TENZZA_CODEC_OK;
}

} // namespace tenzza::storage::tzdb

extern "C" int32_t tenzza_tzdb_decode_varchar_batch(const TzdbVarcharDecodeChunkDesc *chunks,
                                                         uint32_t num_chunks,
                                                         const uint8_t *src_buf,
                                                         size_t src_total_bytes,
                                                         TzdbVarcharDecodedBatchOut *out,
                                                         uint32_t io_flags,
                                                         void *stream_opaque) {
    using namespace tenzza::storage::tzdb;

    if ((io_flags & ~kValidIoFlags) != 0u || !out) return TENZZA_CODEC_ERR_INVALID_ARG;
    if (num_chunks == 0u) return TENZZA_CODEC_OK;
    if (!chunks || !out->out_rg_meta) return TENZZA_CODEC_ERR_INVALID_ARG;

    const bool src_is_device = (io_flags & TENZZA_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dst_is_device = (io_flags & TENZZA_CODEC_FLAG_DST_DEVICE) != 0u;

    std::vector<ChunkOuterMeta> outer_meta(num_chunks);
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        outer_meta[i] = ChunkOuterMeta{chunks[i].src_offset, chunks[i].compressed_bytes,
                                       chunks[i].uncompressed_bytes, chunks[i].outer_codec,
                                       chunks[i].validity_mode};
    }

    // Declare host staging vectors BEFORE lease so ~lease() syncs before freeing host memory.
    std::vector<uint8_t> h_host_stage;
    std::vector<VarcharBatchJob> all_jobs;
    std::vector<uint32_t> h_vmeta_raw;

    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return TENZZA_CODEC_ERR_DEVICE;
    TzdbEncodeWorkspaceLease lease;
    if (!lease.Acquire(dev, stream_opaque)) return TENZZA_CODEC_ERR_DEVICE;
    hipStream_t stream = lease.stream();
    TzdbEncodeWorkspaceSlot &ws = lease.ws();

    // Step 1: Prepare device-resident uncompressed inner payloads (0 extra kernels on NONE).
    bool all_outer_none = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (outer_meta[i].validity_mode != TZDB_VAL_ALL_NULL &&
            outer_meta[i].uncompressed_bytes > 0u &&
            outer_meta[i].outer_codec != TENZZA_CODEC_NONE) {
            all_outer_none = false;
            break;
        }
    }
    std::vector<uint64_t> inner_offsets;
    const uint8_t *inner_dev_base = nullptr;
    if (all_outer_none && src_is_device) {
        inner_offsets.resize(num_chunks, 0ULL);
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            if (outer_meta[i].validity_mode == TZDB_VAL_ALL_NULL ||
                outer_meta[i].uncompressed_bytes == 0u) {
                continue;
            }
            if (outer_meta[i].compressed_bytes != outer_meta[i].uncompressed_bytes ||
                outer_meta[i].src_offset > src_total_bytes ||
                outer_meta[i].compressed_bytes > src_total_bytes - outer_meta[i].src_offset) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            inner_offsets[i] = outer_meta[i].src_offset;
        }
        inner_dev_base = src_buf;
    } else if (all_outer_none && !src_is_device) {
        const int32_t stage_rc = StageAllNoneHostToDevice(
            outer_meta, src_buf, src_total_bytes, stream, ws, ws.d_inner, h_host_stage,
            inner_offsets);
        if (stage_rc != TENZZA_CODEC_OK) return stage_rc;
        lease.MarkStreamDirty();
        inner_dev_base = ws.d_inner.ptr;
    } else {
        const int32_t outer_rc = DecompressOuterChunksToDevice(
            outer_meta, src_buf, src_total_bytes, src_is_device, stream, ws, ws.d_inner, inner_offsets);
        if (outer_rc != TENZZA_CODEC_OK) return outer_rc;
        lease.MarkStreamDirty();
        inner_dev_base = ws.d_inner.ptr;
    }

    // Decide whether we can bypass `GatherBatch32BHeaders` completely (eliminates ScatterCopy +
    // mid-wave D2H + mid-wave sync!) by trusting valid caller dict_entries/total_dict_bytes hints
    // and validating them on-GPU inside the batched decode kernels (error bit 2 triggers fallback).
    bool can_skip_hdr = !(all_outer_none && !src_is_device);
    if (can_skip_hdr) {
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            if (c.validity_mode == TZDB_VAL_ALL_NULL) continue;
            if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM ||
                c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
                if (c.dict_entries == 0u || (c.dict_entries > 2u && c.total_dict_bytes == 0u)) {
                    can_skip_hdr = false;
                    break;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                if (c.dict_entries != 2u || c.total_dict_bytes > c.uncompressed_bytes) {
                    can_skip_hdr = false;
                    break;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
                if (c.dict_entries != c.row_count + 1u ||
                    c.total_dict_bytes > c.uncompressed_bytes) {
                    can_skip_hdr = false;
                    break;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_FSST) {
                if (c.dict_entries != c.row_count + 1u) {
                    can_skip_hdr = false;
                    break;
                }
            } else {
                return TENZZA_CODEC_ERR_UNSUPPORTED;
            }
        }
    }

    // Step 2-4: Plan offsets and dispatch batched multi-RG VARCHAR decode kernels.
    // Pass 0 skips header gather when hints are present; pass 1 falls back to GatherBatch32BHeaders
    // only if a synthetic caller supplied stale hints (error bit 2) or exceeded output cap.
    const int max_passes = can_skip_hdr ? 2 : 1;
    std::vector<uint8_t> h_all_hdrs;

    DevBuf<uint8_t> st_bytes;
    DevBuf<uint32_t> st_ends, st_codes, st_weights;
    DevBuf<uint64_t> st_hash;
    DevBuf<uint16_t> st_len;
    uint64_t total_bytes = 0u;
    uint64_t total_dict_entries = 0u;
    uint64_t total_rows = 0u;
    uint8_t *d_bytes = out->d_bytes;
    uint32_t *d_ends = out->d_dict_ends;
    uint32_t *d_codes = out->d_codes;
    uint32_t *d_weights = out->d_dict_weights;
    uint64_t *d_hash = out->d_dict_full_hash;
    uint16_t *d_len = out->d_dict_entry_len;

    for (int pass = 0; pass < max_passes; ++pass) {
        const bool skip_hdr = (pass == 0 && can_skip_hdr);
        if (!skip_hdr) {
            h_all_hdrs.clear();
            if (!GatherBatch32BHeaders(outer_meta, inner_dev_base, inner_offsets,
                                       (all_outer_none && !src_is_device) ? src_buf : nullptr,
                                       stream, ws, h_all_hdrs)) {
                return TENZZA_CODEC_ERR_DEVICE;
            }
            if (!(all_outer_none && !src_is_device)) {
                lease.ClearStreamDirty();
            }
        }

        total_bytes = 0u;
        total_dict_entries = 0u;
        total_rows = 0u;

        std::vector<VarcharBatchJob> sub_jobs;
        std::vector<VarcharBatchJob> const_jobs;
        std::vector<VarcharBatchJob> raw_jobs;
        std::vector<VarcharBatchJob> fc_jobs;
        std::vector<VarcharBatchJob> fsst_jobs;
        uint32_t sub_row_tiles = 0u;
        uint32_t sub_byte_tiles = 0u;
        uint32_t sub_entry_tiles = 0u;
        uint32_t const_row_tiles = 0u;
        uint32_t raw_row_tiles = 0u;
        uint32_t fc_row_tiles = 0u;
        uint32_t fc_group_tiles = 0u;

        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            TzdbVarcharDecodedRgMeta &meta = out->out_rg_meta[i];
            std::memset(&meta, 0, sizeof(meta));
            meta.row_start = c.row_start;
            meta.row_count = c.row_count;
            meta.bytes_off = total_bytes;
            meta.dict_ends_off = total_dict_entries;
            meta.codes_off = total_rows;
            meta.empty_code = TZDB_NO_EMPTY_CODE;

            if (c.validity_mode == TZDB_VAL_ALL_NULL) {
                meta.dict_entries = 1u;
                meta.has_null = (c.row_count > 0u) ? 1u : 0u;
                meta.bytes_len = 0u;

                VarcharBatchJob job{};
                job.in_off = 0ULL;
                job.bytes_off = meta.bytes_off;
                job.dict_ends_off = meta.dict_ends_off;
                job.codes_off = meta.codes_off;
                job.row_count = c.row_count;
                job.in_len = 0u;
                job.dict_entries = 1u;
                job.bytes_len = 0u;
                job.orig_idx = i;
                job.flags = static_cast<uint32_t>(TZDB_VAL_ALL_NULL);
                const uint32_t rtiles =
                    (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows)
                                       : 1u;
                const_row_tiles += rtiles;
                job.row_tile_end = const_row_tiles;
                const_jobs.push_back(job);

                total_dict_entries += 1u;
                total_rows += c.row_count;
                continue;
            }

            const uint32_t in_len = c.uncompressed_bytes;
            const uint8_t *h_hdr =
                skip_hdr ? nullptr : (h_all_hdrs.data() + static_cast<size_t>(i) * 32u);
            uint32_t fc_ng = 0u;

            if (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
                if (skip_hdr) {
                    meta.dict_entries = c.dict_entries;
                    meta.bytes_len = c.total_dict_bytes;
                    fc_ng = (c.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) /
                            TZDB_FC_RESTART_INTERVAL;
                } else {
                    if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharFcDictHeader fh{};
                    std::memcpy(&fh, h_hdr, sizeof(fh));
                    if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    fc_ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
                    const uint64_t need = sizeof(fh) + static_cast<uint64_t>(fc_ng) * 8ULL +
                                          tzdb_align_up_u64(fh.fc_stream_bytes, 4u) +
                                          fh.codes_bytes;
                    if (need > in_len ||
                        fh.codes_bytes < tzdb_bitpack_bytes_u32(c.row_count, fh.bit_width)) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = fh.dict_entries;
                    meta.empty_code = fh.empty_code;
                    meta.has_null = fh.has_null;
                    meta.bit_width = fh.bit_width;
                    meta.bytes_len = fh.total_dict_bytes;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                if (skip_hdr) {
                    meta.dict_entries = 2u;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    const uint32_t vbytes = (c.validity_mode == TZDB_VAL_BITMASK)
                                                ? tzdb_valid_bitmask_bytes(c.row_count)
                                                : 0u;
                    if (in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharConstHeader ch{};
                    std::memcpy(&ch, h_hdr, sizeof(ch));
                    if (ch.num_rows != c.row_count || sizeof(ch) + ch.str_len + vbytes > in_len) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = 2u;
                    meta.empty_code = (ch.str_len == 0u) ? 1u : TZDB_NO_EMPTY_CODE;
                    meta.has_null = (c.validity_mode == TZDB_VAL_BITMASK) ? 1u : 0u;
                    meta.bit_width = 1u;
                    meta.bytes_len = ch.str_len;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
                if (skip_hdr) {
                    meta.dict_entries = c.row_count + 1u;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    const uint32_t vbytes = (c.validity_mode == TZDB_VAL_BITMASK)
                                                ? tzdb_valid_bitmask_bytes(c.row_count)
                                                : 0u;
                    if (in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharRawHeader rh{};
                    std::memcpy(&rh, h_hdr, sizeof(rh));
                    const uint64_t need =
                        sizeof(rh) + (static_cast<uint64_t>(c.row_count) + 1ULL) * 4ULL +
                        rh.total_bytes;
                    if (rh.num_rows != c.row_count || need + vbytes > in_len) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = c.row_count + 1u;
                    meta.empty_code = TZDB_NO_EMPTY_CODE;
                    meta.has_null = (c.validity_mode == TZDB_VAL_BITMASK) ? 1u : 0u;
                    meta.bit_width = tzdb_bits_required_u64(c.row_count);
                    meta.bytes_len = rh.total_bytes;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_FSST) {
                if (skip_hdr) {
                    meta.dict_entries = c.row_count + 1u;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    const uint32_t vbytes = (c.validity_mode == TZDB_VAL_BITMASK)
                                                ? tzdb_valid_bitmask_bytes(c.row_count)
                                                : 0u;
                    if (in_len < sizeof(TzdbInnerVarcharFsstHeader) + vbytes) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharFsstHeader fh{};
                    std::memcpy(&fh, h_hdr, 24u);
                    if (fh.num_rows != c.row_count || fh.num_symbols > 255u) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = c.row_count + 1u;
                    meta.empty_code = TZDB_NO_EMPTY_CODE;
                    meta.has_null = (c.validity_mode == TZDB_VAL_BITMASK) ? 1u : 0u;
                    meta.bit_width = tzdb_bits_required_u64(c.row_count);
                    meta.bytes_len = fh.total_raw_bytes;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                if (skip_hdr) {
                    meta.dict_entries = c.dict_entries;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharDictSubstreamHeader sh{};
                    std::memcpy(&sh, h_hdr, sizeof(sh));
                    const uint64_t codes_bytes =
                        static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(c.row_count);
                    if (sh.num_rows != c.row_count || sh.dict_entries == 0u ||
                        (sh.code_bytes < 1u || sh.code_bytes > 3u)) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    if (sh.ends_mode == 2u) {
                        const uint32_t ng =
                            (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) /
                            TZDB_FC_RESTART_INTERVAL;
                        const uint32_t exp_ends_bytes = ng * 8u;
                        const uint64_t ends_padded = tzdb_align_up_u64(sh.ends_bytes, 8u);
                        const uint64_t fc_padded = tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
                        if (sh.bytes_backwards != 2u || sh.ends_bytes != exp_ends_bytes ||
                            sizeof(sh) + ends_padded + fc_padded + codes_bytes > in_len) {
                            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        }
                    } else {
                        const uint32_t exp_ends_bytes =
                            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
                        const uint64_t ends_padded = tzdb_align_up_u64(sh.ends_bytes, 8u);
                        const uint64_t bytes_padded = tzdb_align_up_u64(sh.total_dict_bytes, 8u);
                        if ((sh.ends_mode != 0u && sh.ends_mode != 1u) ||
                            sh.ends_bytes != exp_ends_bytes ||
                            sizeof(sh) + ends_padded + bytes_padded + codes_bytes > in_len) {
                            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        }
                    }
                    meta.dict_entries = sh.dict_entries;
                    meta.empty_code = sh.empty_code;
                    meta.has_null = sh.has_null;
                    meta.bit_width = sh.code_bytes * 8u;
                    meta.bytes_len = sh.total_dict_bytes;
                }
            } else {
                return TENZZA_CODEC_ERR_UNSUPPORTED;
            }

            VarcharBatchJob job{};
            job.in_off = inner_offsets[i];
            job.bytes_off = meta.bytes_off;
            job.dict_ends_off = meta.dict_ends_off;
            job.codes_off = meta.codes_off;
            job.row_count = c.row_count;
            job.in_len = in_len;
            job.dict_entries = meta.dict_entries;
            job.bytes_len = meta.bytes_len;
            job.orig_idx = i;
            job.flags = static_cast<uint32_t>(c.validity_mode) | (skip_hdr ? 0x100u : 0u);

            if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                const uint32_t rtiles =
                    (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;
                const uint32_t btiles =
                    (meta.bytes_len > 0u) ? ((meta.bytes_len + kCopyTileBytes - 1u) / kCopyTileBytes)
                                          : 0u;
                const uint32_t etiles =
                    (meta.dict_entries + kDecodeTileRows - 1u) / kDecodeTileRows;
                sub_row_tiles += rtiles;
                sub_byte_tiles += btiles;
                sub_entry_tiles += etiles;
                job.row_tile_end = sub_row_tiles;
                job.byte_tile_end = sub_byte_tiles;
                job.entry_tile_end = sub_entry_tiles;
                sub_jobs.push_back(job);
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                const uint32_t rtiles =
                    (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows)
                                       : 1u;
                const_row_tiles += rtiles;
                job.row_tile_end = const_row_tiles;
                const_jobs.push_back(job);
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
                const uint32_t rtiles =
                    (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows)
                                       : 1u;
                raw_row_tiles += rtiles;
                job.row_tile_end = raw_row_tiles;
                raw_jobs.push_back(job);
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_FSST) {
                job.row_tile_end = static_cast<uint32_t>(fsst_jobs.size() + 1u);
                fsst_jobs.push_back(job);
            } else {
                const uint32_t rtiles =
                    (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;
                const uint32_t gtiles =
                    (fc_ng > 0u) ? ((fc_ng + kBlockThreads - 1u) / kBlockThreads) : 1u;
                fc_row_tiles += rtiles;
                fc_group_tiles += gtiles;
                job.row_tile_end = fc_row_tiles;
                job.group_tile_end = fc_group_tiles;
                fc_jobs.push_back(job);
            }

            // 16-byte align every RG's dictionary byte slice for vectorized uint4 loads.
            total_bytes = tzdb_align_up_u64(total_bytes + meta.bytes_len, 16u);
            total_dict_entries += meta.dict_entries;
            total_rows += c.row_count;
        }

        if (total_bytes > out->bytes_cap || total_dict_entries > out->dict_ends_cap ||
            total_rows > out->codes_cap) {
            if (skip_hdr) continue; // Retry with exact header gather before failing overflow.
            return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        if ((total_bytes > 0u && !out->d_bytes) ||
            (total_dict_entries > 0u && !out->d_dict_ends) ||
            (total_rows > 0u && !out->d_codes)) {
            if (skip_hdr) continue;
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }

        d_bytes = out->d_bytes;
        d_ends = out->d_dict_ends;
        d_codes = out->d_codes;
        d_weights = out->d_dict_weights;
        d_hash = out->d_dict_full_hash;
        d_len = out->d_dict_entry_len;

        if (!dst_is_device) {
            if (total_bytes > 0u) {
                if (!st_bytes.Alloc(static_cast<size_t>(total_bytes))) return TENZZA_CODEC_ERR_DEVICE;
                d_bytes = st_bytes.ptr;
            }
            if (total_dict_entries > 0u) {
                if (!st_ends.Alloc(static_cast<size_t>(total_dict_entries))) {
                    return TENZZA_CODEC_ERR_DEVICE;
                }
                d_ends = st_ends.ptr;
                if (out->d_dict_weights) {
                    if (!st_weights.Alloc(static_cast<size_t>(total_dict_entries))) {
                        return TENZZA_CODEC_ERR_DEVICE;
                    }
                    d_weights = st_weights.ptr;
                }
                if (out->d_dict_full_hash) {
                    if (!st_hash.Alloc(static_cast<size_t>(total_dict_entries))) {
                        return TENZZA_CODEC_ERR_DEVICE;
                    }
                    d_hash = st_hash.ptr;
                }
                if (out->d_dict_entry_len) {
                    if (!st_len.Alloc(static_cast<size_t>(total_dict_entries))) {
                        return TENZZA_CODEC_ERR_DEVICE;
                    }
                    d_len = st_len.ptr;
                }
            }
            if (total_rows > 0u) {
                if (!st_codes.Alloc(static_cast<size_t>(total_rows))) return TENZZA_CODEC_ERR_DEVICE;
                d_codes = st_codes.ptr;
            }
        }

        if (d_weights != nullptr && total_dict_entries > 0u) {
            if (hipMemsetAsync(d_weights, 0,
                               static_cast<size_t>(total_dict_entries) * sizeof(uint32_t),
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        }

        // Combined error flag (first 16B) + optional VarcharBatchMetaOut[num_chunks] readback.
        const size_t meta_u32_count =
            4u + (skip_hdr ? (static_cast<size_t>(num_chunks) * 4u) : 0u);
        if (!ws.d_vbatch_meta.Ensure(meta_u32_count) ||
            hipMemsetAsync(ws.d_vbatch_meta.ptr, 0, meta_u32_count * sizeof(uint32_t), stream) !=
                hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        uint32_t *d_err = ws.d_vbatch_meta.ptr;
        VarcharBatchMetaOut *d_vmeta_out =
            skip_hdr ? reinterpret_cast<VarcharBatchMetaOut *>(ws.d_vbatch_meta.ptr + 4u)
                     : nullptr;

        // Pack all VARCHAR job groups into ONE descriptor array and upload with ONE H2D.
        all_jobs.clear();
        all_jobs.reserve(sub_jobs.size() + const_jobs.size() + raw_jobs.size() + fc_jobs.size() +
                         fsst_jobs.size());
        auto append_vgroup = [&](const std::vector<VarcharBatchJob> &g) -> size_t {
            const size_t off = all_jobs.size();
            all_jobs.insert(all_jobs.end(), g.begin(), g.end());
            return off;
        };
        const size_t off_sub = append_vgroup(sub_jobs);
        const size_t off_const = append_vgroup(const_jobs);
        const size_t off_raw = append_vgroup(raw_jobs);
        const size_t off_fc = append_vgroup(fc_jobs);
        const size_t off_fsst = append_vgroup(fsst_jobs);

        if (!all_jobs.empty()) {
            const size_t jobs_bytes = all_jobs.size() * sizeof(VarcharBatchJob);
            if (!ws.d_varchar_jobs.Ensure(all_jobs.size())) return TENZZA_CODEC_ERR_DEVICE;
            const void *jobs_src_ptr = all_jobs.data();
            if (jobs_bytes <= kMaxPinnedStageBytes && ws.h_pinned.Ensure(jobs_bytes)) {
                std::memcpy(ws.h_pinned.ptr, all_jobs.data(), jobs_bytes);
                jobs_src_ptr = ws.h_pinned.ptr;
            }
            if (hipMemcpyAsync(ws.d_varchar_jobs.ptr, jobs_src_ptr, jobs_bytes,
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        }
        lease.MarkStreamDirty();

        // Launch batched multi-RG VARCHAR decode kernels (at most 3-4 launches total for ALL RGs!).
        if (!sub_jobs.empty()) {
            const uint32_t dgrid =
                std::min<uint32_t>(static_cast<uint32_t>(sub_jobs.size()), kMaxGridBlocks);
            BatchDecodeVarcharDictSubstreamDictKernel<<<dgrid, kBlockThreads, 0, stream>>>(
                ws.d_varchar_jobs.ptr + off_sub, static_cast<uint32_t>(sub_jobs.size()),
                inner_dev_base, d_bytes, d_ends, d_hash, d_len, d_vmeta_out, d_err);
            if (sub_byte_tiles > 0u) {
                const uint32_t bgrid = std::min<uint32_t>(sub_byte_tiles, kMaxGridBlocks);
                BatchCopyVarcharDictBytesKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                    ws.d_varchar_jobs.ptr + off_sub, static_cast<uint32_t>(sub_jobs.size()),
                    sub_byte_tiles, inner_dev_base, d_ends, d_bytes, d_err);
            }
            if ((d_hash != nullptr || d_len != nullptr) && sub_entry_tiles > 0u) {
                const uint32_t egrid = std::min<uint32_t>(sub_entry_tiles, kMaxGridBlocks);
                BatchHashLocalDictEntriesKernel<<<egrid, kBlockThreads, 0, stream>>>(
                    ws.d_varchar_jobs.ptr + off_sub, static_cast<uint32_t>(sub_jobs.size()),
                    sub_entry_tiles, inner_dev_base, d_bytes, d_ends, d_hash, d_len, d_err);
            }
            if (sub_row_tiles > 0u) {
                const uint32_t rgrid = std::min<uint32_t>(sub_row_tiles, kMaxGridBlocks);
                BatchDecodeVarcharByteSplitCodesKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    ws.d_varchar_jobs.ptr + off_sub, static_cast<uint32_t>(sub_jobs.size()),
                    sub_row_tiles, inner_dev_base, d_codes, d_weights, d_err);
            }
        }
        if (!const_jobs.empty()) {
            const uint32_t grid = std::min<uint32_t>(const_row_tiles, kMaxGridBlocks);
            BatchDecodeVarcharConstKernel<<<grid, kBlockThreads, 0, stream>>>(
                ws.d_varchar_jobs.ptr + off_const, static_cast<uint32_t>(const_jobs.size()),
                const_row_tiles, inner_dev_base, d_bytes, d_ends, d_codes, d_weights, d_hash, d_len,
                d_vmeta_out, d_err);
        }
        if (!raw_jobs.empty()) {
            const uint32_t grid = std::min<uint32_t>(raw_row_tiles, kMaxGridBlocks);
            BatchDecodeVarcharRawKernel<<<grid, kBlockThreads, 0, stream>>>(
                ws.d_varchar_jobs.ptr + off_raw, static_cast<uint32_t>(raw_jobs.size()),
                raw_row_tiles, inner_dev_base, d_bytes, d_ends, d_codes, d_weights, d_hash, d_len,
                d_vmeta_out, d_err);
        }
        if (!fc_jobs.empty()) {
            const uint32_t ggrid = std::min<uint32_t>(fc_group_tiles, kMaxGridBlocks);
            BatchDecodeVarcharFcDictGroupsKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                ws.d_varchar_jobs.ptr + off_fc, static_cast<uint32_t>(fc_jobs.size()),
                fc_group_tiles, inner_dev_base, d_bytes, d_ends, d_hash, d_len, d_vmeta_out, d_err);
            if (fc_row_tiles > 0u) {
                const uint32_t rgrid = std::min<uint32_t>(fc_row_tiles, kMaxGridBlocks);
                BatchDecodeVarcharFcCodesKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    ws.d_varchar_jobs.ptr + off_fc, static_cast<uint32_t>(fc_jobs.size()),
                    fc_row_tiles, inner_dev_base, d_codes, d_weights, d_err);
            }
        }
        if (!fsst_jobs.empty()) {
            const uint32_t fgrid =
                std::min<uint32_t>(static_cast<uint32_t>(fsst_jobs.size()), kMaxGridBlocks);
            BatchDecodeVarcharFsstKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                ws.d_varchar_jobs.ptr + off_fsst, static_cast<uint32_t>(fsst_jobs.size()),
                inner_dev_base, d_bytes, d_ends, d_codes, d_weights, d_hash, d_len, d_vmeta_out,
                d_err);
        }

        const size_t meta_bytes = meta_u32_count * sizeof(uint32_t);
        const uint32_t *h_vmeta_ptr = nullptr;
        if (meta_bytes <= kMaxPinnedStageBytes && ws.h_pinned_valid.Ensure(meta_bytes)) {
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(ws.h_pinned_valid.ptr, ws.d_vbatch_meta.ptr, meta_bytes,
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            h_vmeta_ptr = reinterpret_cast<const uint32_t *>(ws.h_pinned_valid.ptr);
        } else {
            h_vmeta_raw.resize(meta_u32_count);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_vmeta_raw.data(), ws.d_vbatch_meta.ptr, meta_bytes,
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            h_vmeta_ptr = h_vmeta_raw.data();
        }
        lease.ClearStreamDirty();

        const uint32_t h_err = h_vmeta_ptr[0];
        if ((h_err & 1u) != 0u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        if ((h_err & 2u) != 0u) {
            if (skip_hdr) continue; // Hint mismatch -> fall back to exact header gather.
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        if (skip_hdr) {
            const auto *h_vmeta =
                reinterpret_cast<const VarcharBatchMetaOut *>(h_vmeta_ptr + 4u);
            for (uint32_t i = 0u; i < num_chunks; ++i) {
                out->out_rg_meta[i].empty_code = h_vmeta[i].empty_code;
                out->out_rg_meta[i].has_null = static_cast<uint8_t>(h_vmeta[i].has_null);
                out->out_rg_meta[i].bit_width = h_vmeta[i].bit_width;
            }
        }
        break;
    }

    if (!dst_is_device) {
        if (total_bytes > 0u &&
            hipMemcpyAsync(out->d_bytes, d_bytes, static_cast<size_t>(total_bytes),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (total_dict_entries > 0u &&
            hipMemcpyAsync(out->d_dict_ends, d_ends,
                           static_cast<size_t>(total_dict_entries) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (total_rows > 0u &&
            hipMemcpyAsync(out->d_codes, d_codes,
                           static_cast<size_t>(total_rows) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (out->d_dict_weights && total_dict_entries > 0u &&
            hipMemcpyAsync(out->d_dict_weights, d_weights,
                           static_cast<size_t>(total_dict_entries) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (out->d_dict_full_hash && total_dict_entries > 0u &&
            hipMemcpyAsync(out->d_dict_full_hash, d_hash,
                           static_cast<size_t>(total_dict_entries) * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (out->d_dict_entry_len && total_dict_entries > 0u &&
            hipMemcpyAsync(out->d_dict_entry_len, d_len,
                           static_cast<size_t>(total_dict_entries) * sizeof(uint16_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
    }
    return TENZZA_CODEC_OK;
}
