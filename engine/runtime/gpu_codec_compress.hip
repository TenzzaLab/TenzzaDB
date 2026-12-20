// SPDX-License-Identifier: Apache-2.0
// Portable batched GPU outer block compression (NONE, LZ4_RAW, RANS_32, LZ4_RANS).
// Pure native GPU, DuckDB, or vendor-specific headers; wave32/wave64 safe.

#include "runtime/gpu_codec_internal.hpp"

namespace tenzza::runtime::codec {
namespace {

// ============================================================================
// Portable Batched GPU Block Compression Kernel (NONE, LZ4_RAW, RANS_32, LZ4_RANS)
// ============================================================================

struct RansEncodeSmem {
    uint32_t hist[256];
    uint16_t freq[256];
    uint16_t cdf[257];
    uint32_t final_state[kRansLanes];
    uint32_t lane_words[kRansLanes];
    uint32_t lane_off[kRansLanes + 1u];
    uint32_t src_buf_u32[(kFastSmemPageBytes + 4u) / 4u];
};

struct Lz4Fast16kSmem {
    uint16_t ht16[kLz4HashEntries];
    uint32_t src_buf_u32[(kFastSmemPageBytes + 4u) / 4u];
};

union CompressScratchSmem {
    uint32_t lz4_ht[kLz4HashEntries];
    Lz4Fast16kSmem lz4_16k;
    RansEncodeSmem rans;
};

__device__ __forceinline__ uint32_t ReadU32LeAligned4Buf(const uint32_t *buf32, uint32_t pos) {
    const uint32_t wi = pos >> 2u;
    const uint32_t sh = (pos & 3u) << 3u;
    const uint32_t w0 = buf32[wi];
    if (sh == 0u) return w0;
    const uint32_t w1 = buf32[wi + 1u];
    return (w0 >> sh) | (w1 << (32u - sh));
}

__device__ __forceinline__ void CopySmemLitToGlobal(uint8_t *dst, const uint8_t *s_src,
                                                    const uint32_t *s32, uint32_t anchor,
                                                    uint32_t lit_len) {
    if (lit_len >= 12u) {
        uint32_t k = 0u;
        const uint32_t head =
            static_cast<uint32_t>((4u - (reinterpret_cast<uintptr_t>(dst) & 3u)) & 3u);
        for (; k < head; ++k) {
            dst[k] = s_src[anchor + k];
        }
        uint32_t *dst32 = reinterpret_cast<uint32_t *>(dst + k);
        uint32_t wi = 0u;
        for (; k + 4u <= lit_len; k += 4u, ++wi) {
            dst32[wi] = ReadU32LeAligned4Buf(s32, anchor + k);
        }
        for (; k < lit_len; ++k) {
            dst[k] = s_src[anchor + k];
        }
    } else {
        for (uint32_t k = 0u; k < lit_len; ++k) {
            dst[k] = s_src[anchor + k];
        }
    }
}

__device__ __forceinline__ uint32_t Lz4Hash4(uint32_t v) {
    return (v * 2654435761u) >> (32u - kLz4HashBits);
}

__device__ __forceinline__ uint32_t Lz4ExtraLenBytes(uint32_t len_minus_15) {
    return (len_minus_15 / 255u) + 1u;
}

__device__ int32_t EncodeLz4RawCore(uint32_t tid, uint32_t block_threads, const uint8_t *src,
                                    uint32_t src_len, uint8_t *dst, uint32_t max_out,
                                    CompressScratchSmem &s_buf, int32_t &s_status,
                                    uint32_t &s_out_len) {
    if (src_len == 0u) {
        if (tid == 0u) {
            s_status = TENZZA_CODEC_OK;
            s_out_len = 0u;
        }
        __syncthreads();
        return s_status;
    }

    if (src_len <= kFastSmemPageBytes) {
        Lz4Fast16kSmem &sm16 = s_buf.lz4_16k;
        uint8_t *s_src = reinterpret_cast<uint8_t *>(sm16.src_buf_u32);
        if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
            const uint32_t full_words = src_len >> 2u;
            const uint32_t *src32 = reinterpret_cast<const uint32_t *>(src);
            for (uint32_t w = tid; w < full_words; w += block_threads) {
                sm16.src_buf_u32[w] = src32[w];
            }
            const uint32_t tail_start = full_words << 2u;
            for (uint32_t k = tail_start + tid; k < src_len; k += block_threads) {
                s_src[k] = src[k];
            }
        } else {
            for (uint32_t k = tid; k < src_len; k += block_threads) {
                s_src[k] = src[k];
            }
        }
        if (tid < 4u) {
            s_src[src_len + tid] = 0u;
        }
        uint32_t *ht32 = reinterpret_cast<uint32_t *>(sm16.ht16);
        for (uint32_t i = tid; i < (kLz4HashEntries >> 1u); i += block_threads) {
            ht32[i] = 0xFFFFFFFFu;
        }
        __syncthreads();

        if (tid == 0u) {
            constexpr uint32_t kMinMatch = 4u;
            constexpr uint32_t kLastLiterals = 5u;
            constexpr uint32_t kMfLimit = 12u;

            const uint32_t *s32 = sm16.src_buf_u32;
            uint32_t op = 0u;
            uint32_t anchor = 0u;
            int32_t status = TENZZA_CODEC_OK;

            if (src_len >= kMfLimit) {
                const uint32_t mflimit = src_len - kMfLimit;
                const uint32_t matchlimit = src_len - kLastLiterals;
                sm16.ht16[Lz4Hash4(ReadU32LeAligned4Buf(s32, 0u))] = 0u;
                uint32_t ip = 1u;

                while (ip <= mflimit) {
                    uint32_t search_match_nb = 1u << 6u;
                    uint32_t match_pos = 0xFFFFFFFFu;

                    while (ip <= mflimit) {
                        const uint32_t v = ReadU32LeAligned4Buf(s32, ip);
                        const uint32_t h = Lz4Hash4(v);
                        const uint32_t cand = static_cast<uint32_t>(sm16.ht16[h]);
                        sm16.ht16[h] = static_cast<uint16_t>(ip);
                        if (cand < ip && ReadU32LeAligned4Buf(s32, cand) == v) {
                            match_pos = cand;
                            break;
                        }
                        const uint32_t step = search_match_nb >> 6u;
                        ++search_match_nb;
                        if (step > mflimit - ip) {
                            ip = mflimit + 1u;
                            break;
                        }
                        ip += step;
                    }

                    if (match_pos == 0xFFFFFFFFu) {
                        break;
                    }

                    while (ip > anchor && match_pos > 0u &&
                           s_src[ip - 1u] == s_src[match_pos - 1u]) {
                        --ip;
                        --match_pos;
                    }

                    uint32_t match_len = kMinMatch;
                    while (ip + match_len + 4u <= matchlimit &&
                           ReadU32LeAligned4Buf(s32, ip + match_len) ==
                               ReadU32LeAligned4Buf(s32, match_pos + match_len)) {
                        match_len += 4u;
                    }
                    while (ip + match_len < matchlimit &&
                           s_src[ip + match_len] == s_src[match_pos + match_len]) {
                        ++match_len;
                    }

                    const uint32_t lit_len = ip - anchor;
                    const uint32_t offset = ip - match_pos;
                    const uint32_t ml_code = match_len - kMinMatch;

                    const uint32_t lit_extra =
                        (lit_len >= 15u) ? Lz4ExtraLenBytes(lit_len - 15u) : 0u;
                    const uint32_t ml_extra =
                        (ml_code >= 15u) ? Lz4ExtraLenBytes(ml_code - 15u) : 0u;
                    const uint64_t need = 1ULL + lit_extra + lit_len + 2ULL + ml_extra;
                    if (need > static_cast<uint64_t>(max_out - op)) {
                        status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                        break;
                    }

                    const uint32_t lit_nib = (lit_len < 15u) ? lit_len : 15u;
                    const uint32_t ml_nib = (ml_code < 15u) ? ml_code : 15u;
                    dst[op++] = static_cast<uint8_t>((lit_nib << 4u) | ml_nib);

                    if (lit_len >= 15u) {
                        uint32_t rem = lit_len - 15u;
                        while (rem >= 255u) {
                            dst[op++] = 255u;
                            rem -= 255u;
                        }
                        dst[op++] = static_cast<uint8_t>(rem);
                    }
                    CopySmemLitToGlobal(dst + op, s_src, s32, anchor, lit_len);
                    op += lit_len;

                    dst[op++] = static_cast<uint8_t>(offset & 0xFFu);
                    dst[op++] = static_cast<uint8_t>((offset >> 8u) & 0xFFu);

                    if (ml_code >= 15u) {
                        uint32_t rem = ml_code - 15u;
                        while (rem >= 255u) {
                            dst[op++] = 255u;
                            rem -= 255u;
                        }
                        dst[op++] = static_cast<uint8_t>(rem);
                    }

                    ip += match_len;
                    anchor = ip;
                    if (ip <= mflimit) {
                        const uint32_t prev_p = ip - 2u;
                        sm16.ht16[Lz4Hash4(ReadU32LeAligned4Buf(s32, prev_p))] =
                            static_cast<uint16_t>(prev_p);
                    }
                }
            }

            if (status == TENZZA_CODEC_OK) {
                const uint32_t last_lit = src_len - anchor;
                const uint32_t lit_extra =
                    (last_lit >= 15u) ? Lz4ExtraLenBytes(last_lit - 15u) : 0u;
                const uint64_t need = 1ULL + lit_extra + last_lit;
                if (need > static_cast<uint64_t>(max_out - op)) {
                    status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                } else {
                    const uint32_t lit_nib = (last_lit < 15u) ? last_lit : 15u;
                    dst[op++] = static_cast<uint8_t>(lit_nib << 4u);
                    if (last_lit >= 15u) {
                        uint32_t rem = last_lit - 15u;
                        while (rem >= 255u) {
                            dst[op++] = 255u;
                            rem -= 255u;
                        }
                        dst[op++] = static_cast<uint8_t>(rem);
                    }
                    CopySmemLitToGlobal(dst + op, s_src, s32, anchor, last_lit);
                    op += last_lit;
                }
            }

            s_status = status;
            s_out_len = (status == TENZZA_CODEC_OK) ? op : 0u;
        }
        __syncthreads();
        return s_status;
    }

    uint32_t *s_ht = s_buf.lz4_ht;
    for (uint32_t i = tid; i < kLz4HashEntries; i += block_threads) {
        s_ht[i] = 0xFFFFFFFFu;
    }
    __syncthreads();

    if (tid == 0u) {
        constexpr uint32_t kMinMatch = 4u;
        constexpr uint32_t kLastLiterals = 5u;
        constexpr uint32_t kMfLimit = 12u;

        uint32_t op = 0u;
        uint32_t anchor = 0u;
        int32_t status = TENZZA_CODEC_OK;

        if (src_len >= kMfLimit) {
            const uint32_t mflimit = src_len - kMfLimit;
            const uint32_t matchlimit = src_len - kLastLiterals;
            s_ht[Lz4Hash4(DevReadU32Le(src))] = 0u;
            uint32_t ip = 1u;

            while (ip <= mflimit) {
                uint32_t search_match_nb = 1u << 6u;
                uint32_t match_pos = 0xFFFFFFFFu;

                while (ip <= mflimit) {
                    const uint32_t v = DevReadU32Le(src + ip);
                    const uint32_t h = Lz4Hash4(v);
                    const uint32_t cand = s_ht[h];
                    s_ht[h] = ip;
                    if (cand != 0xFFFFFFFFu && ip > cand && (ip - cand) <= 65535u &&
                        DevReadU32Le(src + cand) == v) {
                        match_pos = cand;
                        break;
                    }
                    const uint32_t step = search_match_nb >> 6u;
                    ++search_match_nb;
                    if (step > mflimit - ip) {
                        ip = mflimit + 1u;
                        break;
                    }
                    ip += step;
                }

                if (match_pos == 0xFFFFFFFFu) {
                    break;
                }

                // Extend match backwards into preceding literals when possible.
                while (ip > anchor && match_pos > 0u && src[ip - 1u] == src[match_pos - 1u]) {
                    --ip;
                    --match_pos;
                }

                // Extend match forwards strictly below matchlimit (preserving last 5 literals).
                uint32_t match_len = kMinMatch;
                while (ip + match_len + 4u <= matchlimit &&
                       DevReadU32Le(src + ip + match_len) ==
                           DevReadU32Le(src + match_pos + match_len)) {
                    match_len += 4u;
                }
                while (ip + match_len < matchlimit &&
                       src[ip + match_len] == src[match_pos + match_len]) {
                    ++match_len;
                }

                const uint32_t lit_len = ip - anchor;
                const uint32_t offset = ip - match_pos;
                const uint32_t ml_code = match_len - kMinMatch;

                const uint32_t lit_extra = (lit_len >= 15u) ? Lz4ExtraLenBytes(lit_len - 15u) : 0u;
                const uint32_t ml_extra = (ml_code >= 15u) ? Lz4ExtraLenBytes(ml_code - 15u) : 0u;
                const uint64_t need = 1ULL + lit_extra + lit_len + 2ULL + ml_extra;
                if (need > static_cast<uint64_t>(max_out - op)) {
                    status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                    break;
                }

                const uint32_t lit_nib = (lit_len < 15u) ? lit_len : 15u;
                const uint32_t ml_nib = (ml_code < 15u) ? ml_code : 15u;
                dst[op++] = static_cast<uint8_t>((lit_nib << 4u) | ml_nib);

                if (lit_len >= 15u) {
                    uint32_t rem = lit_len - 15u;
                    while (rem >= 255u) {
                        dst[op++] = 255u;
                        rem -= 255u;
                    }
                    dst[op++] = static_cast<uint8_t>(rem);
                }
                for (uint32_t k = 0u; k < lit_len; ++k) {
                    dst[op + k] = src[anchor + k];
                }
                op += lit_len;

                dst[op++] = static_cast<uint8_t>(offset & 0xFFu);
                dst[op++] = static_cast<uint8_t>((offset >> 8u) & 0xFFu);

                if (ml_code >= 15u) {
                    uint32_t rem = ml_code - 15u;
                    while (rem >= 255u) {
                        dst[op++] = 255u;
                        rem -= 255u;
                    }
                    dst[op++] = static_cast<uint8_t>(rem);
                }

                ip += match_len;
                anchor = ip;
                if (ip <= mflimit) {
                    const uint32_t prev_p = ip - 2u;
                    s_ht[Lz4Hash4(DevReadU32Le(src + prev_p))] = prev_p;
                }
            }
        }

        if (status == TENZZA_CODEC_OK) {
            const uint32_t last_lit = src_len - anchor;
            const uint32_t lit_extra = (last_lit >= 15u) ? Lz4ExtraLenBytes(last_lit - 15u) : 0u;
            const uint64_t need = 1ULL + lit_extra + last_lit;
            if (need > static_cast<uint64_t>(max_out - op)) {
                status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            } else {
                const uint32_t lit_nib = (last_lit < 15u) ? last_lit : 15u;
                dst[op++] = static_cast<uint8_t>(lit_nib << 4u);
                if (last_lit >= 15u) {
                    uint32_t rem = last_lit - 15u;
                    while (rem >= 255u) {
                        dst[op++] = 255u;
                        rem -= 255u;
                    }
                    dst[op++] = static_cast<uint8_t>(rem);
                }
                for (uint32_t k = 0u; k < last_lit; ++k) {
                    dst[op + k] = src[anchor + k];
                }
                op += last_lit;
            }
        }

        s_status = status;
        s_out_len = (status == TENZZA_CODEC_OK) ? op : 0u;
    }
    __syncthreads();
    return s_status;
}

__device__ int32_t EncodeRans32Core(uint32_t tid, uint32_t block_threads, const uint8_t *src,
                                    uint32_t src_len, uint8_t *dst, uint32_t max_out,
                                    RansEncodeSmem &sm, int32_t &s_status, uint32_t &s_out_len) {
    if (src_len == 0u) {
        if (tid == 0u) {
            s_status = TENZZA_CODEC_OK;
            s_out_len = 0u;
        }
        __syncthreads();
        return s_status;
    }
    if (max_out < kRansHeaderBytes) {
        if (tid == 0u) {
            s_status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            s_out_len = 0u;
        }
        __syncthreads();
        return s_status;
    }

    for (uint32_t s = tid; s < 256u; s += block_threads) {
        sm.hist[s] = 0u;
    }
    const uint8_t *in_src = src;
    if (src_len <= kFastSmemPageBytes) {
        uint8_t *s_src = reinterpret_cast<uint8_t *>(sm.src_buf_u32);
        if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
            const uint32_t full_words = src_len >> 2u;
            const uint32_t *src32 = reinterpret_cast<const uint32_t *>(src);
            for (uint32_t w = tid; w < full_words; w += block_threads) {
                sm.src_buf_u32[w] = src32[w];
            }
            const uint32_t tail_start = full_words << 2u;
            for (uint32_t k = tail_start + tid; k < src_len; k += block_threads) {
                s_src[k] = src[k];
            }
        } else {
            for (uint32_t k = tid; k < src_len; k += block_threads) {
                s_src[k] = src[k];
            }
        }
        in_src = s_src;
    }
    __syncthreads();

    for (uint32_t i = tid; i < src_len; i += block_threads) {
        (void)atomicAdd(&sm.hist[in_src[i]], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t sum_f = 0u;
        for (uint32_t s = 0u; s < 256u; ++s) {
            const uint32_t h = sm.hist[s];
            if (h == 0u) {
                sm.freq[s] = 0u;
            } else {
                uint32_t f = static_cast<uint32_t>(
                    (static_cast<uint64_t>(h) * static_cast<uint64_t>(kRansM) +
                     static_cast<uint64_t>(src_len >> 1u)) /
                    static_cast<uint64_t>(src_len));
                if (f == 0u) f = 1u;
                if (f > kRansM) f = kRansM;
                sm.freq[s] = static_cast<uint16_t>(f);
                sum_f += f;
            }
        }
        if (sum_f > kRansM) {
            uint32_t excess = sum_f - kRansM;
            while (excess > 0u) {
                uint32_t best_s = 0u;
                uint32_t best_f = 0u;
                for (uint32_t s = 0u; s < 256u; ++s) {
                    if (sm.freq[s] > best_f) {
                        best_f = sm.freq[s];
                        best_s = s;
                    }
                }
                --sm.freq[best_s];
                --excess;
            }
        } else if (sum_f < kRansM) {
            const uint32_t deficit = kRansM - sum_f;
            uint32_t best_s = 0u;
            uint32_t best_h = 0u;
            for (uint32_t s = 0u; s < 256u; ++s) {
                if (sm.hist[s] > best_h) {
                    best_h = sm.hist[s];
                    best_s = s;
                }
            }
            sm.freq[best_s] = static_cast<uint16_t>(static_cast<uint32_t>(sm.freq[best_s]) + deficit);
        }

        uint32_t acc = 0u;
        for (uint32_t s = 0u; s < 256u; ++s) {
            sm.cdf[s] = static_cast<uint16_t>(acc);
            acc += static_cast<uint32_t>(sm.freq[s]);
        }
        sm.cdf[256] = static_cast<uint16_t>(acc);
    }
    __syncthreads();

    // Pass 1 (dry run): compute exact word counts & final states per lane in registers.
    if (tid < kRansLanes) {
        const uint32_t lane = tid;
        uint32_t state = kRansL;
        uint32_t words = 0u;
        if (lane < src_len) {
            const uint32_t count = ((src_len - 1u - lane) / kRansLanes) + 1u;
            uint32_t pos = lane + (count - 1u) * kRansLanes;
            for (uint32_t step = 0u; step < count; ++step) {
                const uint8_t sym = in_src[pos];
                const uint32_t f = static_cast<uint32_t>(sm.freq[sym]);
                const uint32_t c = static_cast<uint32_t>(sm.cdf[sym]);
                if ((state >> 20u) >= f) {
                    state >>= 16u;
                    ++words;
                }
                const uint32_t q = state / f;
                state = (q << kRansLogM) + (state - q * f) + c;
                pos -= kRansLanes;
            }
        }
        sm.final_state[lane] = state;
        sm.lane_words[lane] = words;
    }
    __syncthreads();

    if (tid == 0u) {
        uint64_t total_words = 0ULL;
        for (uint32_t k = 0u; k < kRansLanes; ++k) {
            sm.lane_off[k] = static_cast<uint32_t>(total_words);
            total_words += static_cast<uint64_t>(sm.lane_words[k]);
        }
        sm.lane_off[kRansLanes] = static_cast<uint32_t>(total_words);
        const uint64_t total_bytes =
            static_cast<uint64_t>(kRansHeaderBytes) + (total_words << 1u);
        if (total_bytes > static_cast<uint64_t>(max_out)) {
            s_status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            s_out_len = 0u;
        } else {
            s_status = TENZZA_CODEC_OK;
            s_out_len = static_cast<uint32_t>(total_bytes);
        }
    }
    __syncthreads();
    if (s_status != TENZZA_CODEC_OK) {
        return s_status;
    }

    // Write 772-byte wire header cooperatively.
    if (tid == 0u) {
        DevWriteU32Le(dst, src_len);
    }
    for (uint32_t s = tid; s < 256u; s += block_threads) {
        DevWriteU16Le(dst + 4u + (s << 1u), sm.freq[s]);
    }
    if (tid < kRansLanes) {
        DevWriteU32Le(dst + 516u + (tid << 2u), sm.final_state[tid]);
        DevWriteU32Le(dst + 644u + (tid << 2u), sm.lane_words[tid]);
    }

    // Pass 2: emit uint16 renormalization words backwards into each lane's slice so decode reads forward.
    if (tid < kRansLanes) {
        const uint32_t lane = tid;
        uint32_t state = kRansL;
        uint32_t write_idx = sm.lane_off[lane + 1u];
        uint8_t *words_base = dst + kRansHeaderBytes;
        if (lane < src_len) {
            const uint32_t count = ((src_len - 1u - lane) / kRansLanes) + 1u;
            uint32_t pos = lane + (count - 1u) * kRansLanes;
            for (uint32_t step = 0u; step < count; ++step) {
                const uint8_t sym = in_src[pos];
                const uint32_t f = static_cast<uint32_t>(sm.freq[sym]);
                const uint32_t c = static_cast<uint32_t>(sm.cdf[sym]);
                if ((state >> 20u) >= f) {
                    --write_idx;
                    DevWriteU16Le(words_base + (write_idx << 1u),
                                  static_cast<uint16_t>(state & 0xFFFFu));
                    state >>= 16u;
                }
                const uint32_t q = state / f;
                state = (q << kRansLogM) + (state - q * f) + c;
                pos -= kRansLanes;
            }
        }
    }
    __syncthreads();
    return TENZZA_CODEC_OK;
}

__global__ void CompressBatchPortableKernel(const DeviceCompressPageDesc *pages, uint32_t num_pages,
                                            const uint8_t *src_base, uint8_t *dst_base,
                                            uint8_t *scratch_base, uint32_t *out_comp_bytes,
                                            int32_t *out_status, int32_t *d_global_err) {
    __shared__ CompressScratchSmem s_buf;
    __shared__ int32_t s_status;
    __shared__ uint32_t s_out_len;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t block_threads = static_cast<uint32_t>(blockDim.x);

    for (uint32_t page_idx = static_cast<uint32_t>(blockIdx.x); page_idx < num_pages;
         page_idx += static_cast<uint32_t>(gridDim.x)) {
        const DeviceCompressPageDesc desc = pages[page_idx];
        const uint8_t *src = src_base ? (src_base + desc.src_offset) : nullptr;
        uint8_t *dst = dst_base ? (dst_base + desc.dst_offset) : nullptr;
        uint8_t *scratch =
            (scratch_base && desc.scratch_cap > 0u) ? (scratch_base + desc.scratch_offset) : nullptr;

        if (desc.codec == TENZZA_CODEC_NONE) {
            if (desc.uncompressed_bytes > desc.max_compressed_bytes) {
                if (tid == 0u) {
                    RecordPageResult(page_idx, TENZZA_CODEC_ERR_OUTPUT_OVERFLOW, 0u, out_comp_bytes,
                                     out_status, d_global_err);
                }
            } else {
                for (uint32_t k = tid; k < desc.uncompressed_bytes; k += block_threads) {
                    dst[k] = src[k];
                }
                if (tid == 0u) {
                    RecordPageResult(page_idx, TENZZA_CODEC_OK, desc.uncompressed_bytes,
                                     out_comp_bytes, out_status, d_global_err);
                }
            }
        } else if (desc.codec == TENZZA_CODEC_LZ4_RAW) {
            const uint32_t cap =
                (desc.uncompressed_bytes == 0u)
                    ? 0u
                    : ((desc.max_compressed_bytes < desc.uncompressed_bytes - 1u)
                           ? desc.max_compressed_bytes
                           : (desc.uncompressed_bytes - 1u));
            const int32_t st = EncodeLz4RawCore(tid, block_threads, src, desc.uncompressed_bytes,
                                                dst, cap, s_buf, s_status, s_out_len);
            if (tid == 0u) {
                RecordPageResult(page_idx, st, s_out_len, out_comp_bytes, out_status, d_global_err);
            }
        } else if (desc.codec == TENZZA_CODEC_RANS_32) {
            const uint32_t cap =
                (desc.uncompressed_bytes == 0u)
                    ? 0u
                    : ((desc.max_compressed_bytes < desc.uncompressed_bytes - 1u)
                           ? desc.max_compressed_bytes
                           : (desc.uncompressed_bytes - 1u));
            const int32_t st = EncodeRans32Core(tid, block_threads, src, desc.uncompressed_bytes,
                                                dst, cap, s_buf.rans, s_status, s_out_len);
            if (tid == 0u) {
                RecordPageResult(page_idx, st, s_out_len, out_comp_bytes, out_status, d_global_err);
            }
        } else if (desc.codec == TENZZA_CODEC_LZ4_RANS) {
            if (desc.uncompressed_bytes == 0u) {
                if (tid == 0u) {
                    RecordPageResult(page_idx, TENZZA_CODEC_OK, 0u, out_comp_bytes, out_status,
                                     d_global_err);
                }
            } else if (scratch == nullptr || desc.scratch_cap < 4u) {
                if (tid == 0u) {
                    RecordPageResult(page_idx, TENZZA_CODEC_ERR_OUTPUT_OVERFLOW, 0u, out_comp_bytes,
                                     out_status, d_global_err);
                }
            } else {
                const uint32_t lz4_cap =
                    (desc.scratch_cap - 4u < desc.uncompressed_bytes)
                        ? (desc.scratch_cap - 4u)
                        : desc.uncompressed_bytes;
                const int32_t st1 = EncodeLz4RawCore(tid, block_threads, src,
                                                     desc.uncompressed_bytes, scratch + 4u, lz4_cap,
                                                     s_buf, s_status, s_out_len);
                if (st1 != TENZZA_CODEC_OK) {
                    if (tid == 0u) {
                        RecordPageResult(page_idx, st1, 0u, out_comp_bytes, out_status,
                                         d_global_err);
                    }
                } else {
                    const uint32_t lz4_len = s_out_len;
                    if (tid == 0u) {
                        DevWriteU32Le(scratch, lz4_len);
                    }
                    __syncthreads();
                    const uint32_t rans_cap =
                        (desc.max_compressed_bytes < desc.uncompressed_bytes - 1u)
                            ? desc.max_compressed_bytes
                            : (desc.uncompressed_bytes - 1u);
                    const int32_t st2 = EncodeRans32Core(tid, block_threads, scratch, 4u + lz4_len,
                                                         dst, rans_cap, s_buf.rans, s_status,
                                                         s_out_len);
                    if (tid == 0u) {
                        RecordPageResult(page_idx, st2, s_out_len, out_comp_bytes, out_status,
                                         d_global_err);
                    }
                }
            }
        } else {
            if (tid == 0u) {
                RecordPageResult(page_idx, TENZZA_CODEC_ERR_UNSUPPORTED, 0u, out_comp_bytes,
                                 out_status, d_global_err);
            }
        }
        __syncthreads();
    }
}

} // namespace
} // namespace tenzza::runtime::codec

extern "C" int32_t tenzza_codec_compress_batch(const TenzzaCodecCompressPageDesc *pages,
                                              uint32_t num_pages, const uint8_t *src_buf,
                                              size_t src_total_bytes, uint8_t *dst_buf,
                                              size_t dst_total_bytes, uint32_t io_flags,
                                              void *stream_opaque, uint32_t *out_compressed_bytes,
                                              int32_t *out_page_status) {
    using namespace tenzza::runtime::codec;

    if ((io_flags & ~kValidIoFlags) != 0u) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    if (num_pages == 0u) {
        return TENZZA_CODEC_OK;
    }
    if (pages == nullptr) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    if ((src_total_bytes > 0u && src_buf == nullptr) ||
        (dst_total_bytes > 0u && dst_buf == nullptr)) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }

    const uint64_t src_tot = static_cast<uint64_t>(src_total_bytes);
    const uint64_t dst_tot = static_cast<uint64_t>(dst_total_bytes);

    uint64_t min_src_off = UINT64_MAX;
    uint64_t max_src_end = 0u;
    uint64_t sum_src_bytes = 0u;
    uint64_t sum_dst_cap_bytes = 0u;
    uint64_t total_scratch_bytes = 0u;
    uint32_t supported_pages = 0u;

    for (uint32_t i = 0u; i < num_pages; ++i) {
        const TenzzaCodecCompressPageDesc &p = pages[i];
        if (p.flags != 0u) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        const uint64_t src_off = p.src_offset;
        const uint64_t raw_len = static_cast<uint64_t>(p.uncompressed_bytes);
        const uint64_t dst_off = p.dst_offset;
        const uint64_t dst_cap = static_cast<uint64_t>(p.max_compressed_bytes);

        if (src_off > src_tot || raw_len > src_tot - src_off) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (dst_off > dst_tot || dst_cap > dst_tot - dst_off) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (raw_len > 0u && src_buf == nullptr) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (dst_cap > 0u && dst_buf == nullptr) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (raw_len > 0u) {
            if (src_off < min_src_off) min_src_off = src_off;
            if (src_off + raw_len > max_src_end) max_src_end = src_off + raw_len;
        }
        if (raw_len > UINT64_MAX - sum_src_bytes || dst_cap > UINT64_MAX - sum_dst_cap_bytes) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        sum_src_bytes += raw_len;
        sum_dst_cap_bytes += dst_cap;

        if (p.codec == TENZZA_CODEC_NONE || p.codec == TENZZA_CODEC_LZ4_RAW ||
            p.codec == TENZZA_CODEC_RANS_32 || p.codec == TENZZA_CODEC_LZ4_RANS) {
            ++supported_pages;
            if (p.codec == TENZZA_CODEC_LZ4_RANS && raw_len > 0u) {
                const uint64_t need = AlignUp64(static_cast<size_t>(raw_len + 16u));
                if (need > UINT64_MAX - total_scratch_bytes) {
                    return TENZZA_CODEC_ERR_INVALID_ARG;
                }
                total_scratch_bytes += need;
            }
        }
    }

    if (supported_pages == 0u) {
        for (uint32_t i = 0u; i < num_pages; ++i) {
            if (out_compressed_bytes) out_compressed_bytes[i] = 0u;
            if (out_page_status) out_page_status[i] = TENZZA_CODEC_ERR_UNSUPPORTED;
        }
        return TENZZA_CODEC_ERR_UNSUPPORTED;
    }

    int dev = 0;
    if (!EnsureActiveDevice(&dev)) {
        return TENZZA_CODEC_ERR_DEVICE;
    }

    const bool src_is_device = (io_flags & TENZZA_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dst_is_device = (io_flags & TENZZA_CODEC_FLAG_DST_DEVICE) != 0u;

    std::vector<uint8_t> h_src_compact;

    CodecWorkspaceLease lease;
    if (!lease.Acquire(dev, reinterpret_cast<hipStream_t>(stream_opaque))) {
        return TENZZA_CODEC_ERR_DEVICE;
    }
    if (stream_opaque == nullptr && (src_is_device || dst_is_device)) {
        if (!lease.WaitForDefaultStream()) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
    }
    hipStream_t stream = lease.stream();

    const size_t desc_bytes = static_cast<size_t>(num_pages) * sizeof(DeviceCompressPageDesc);
    const size_t off_err = AlignUp64(desc_bytes);
    const size_t off_actual = AlignUp64(off_err + sizeof(int32_t));
    const size_t off_status =
        AlignUp64(off_actual + static_cast<size_t>(num_pages) * sizeof(uint32_t));
    const size_t meta_total =
        AlignUp64(off_status + static_cast<size_t>(num_pages) * sizeof(int32_t));

    uint8_t *d_meta = nullptr;
    uint8_t *h_meta = nullptr;
    if (!lease.EnsureMeta(meta_total, &d_meta, &h_meta)) {
        return TENZZA_CODEC_ERR_DEVICE;
    }

    auto *h_dev_pages = reinterpret_cast<DeviceCompressPageDesc *>(h_meta);
    auto *h_global_err = reinterpret_cast<int32_t *>(h_meta + off_err);
    auto *h_actual = reinterpret_cast<uint32_t *>(h_meta + off_actual);
    auto *h_status = reinterpret_cast<int32_t *>(h_meta + off_status);
    *h_global_err = 0;

    const uint8_t *d_src_base = nullptr;
    bool use_span_h2d = false;
    size_t src_stage_bytes = 0u;
    if (src_is_device) {
        d_src_base = src_buf;
    } else if (sum_src_bytes > 0u) {
        const uint64_t src_span = max_src_end - min_src_off;
        if (src_span <= sum_src_bytes + kSparseSrcGapThreshold) {
            use_span_h2d = true;
            src_stage_bytes = static_cast<size_t>(src_span);
        } else {
            src_stage_bytes = static_cast<size_t>(sum_src_bytes);
            h_src_compact.resize(src_stage_bytes);
        }
        uint8_t *d_src_stage = nullptr;
        if (!lease.EnsureSrcStage(src_stage_bytes, &d_src_stage)) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        d_src_base = d_src_stage;
    }

    uint8_t *d_dst_base = nullptr;
    if (dst_is_device) {
        d_dst_base = dst_buf;
    } else if (sum_dst_cap_bytes > 0u) {
        uint8_t *d_dst_stage = nullptr;
        if (!lease.EnsureDstStage(static_cast<size_t>(sum_dst_cap_bytes), &d_dst_stage)) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        d_dst_base = d_dst_stage;
    }

    uint8_t *d_scratch_base = nullptr;
    if (total_scratch_bytes > 0u) {
        if (!lease.EnsureScratchStage(static_cast<size_t>(total_scratch_bytes), &d_scratch_base)) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
    }

    uint64_t compact_src_cursor = 0u;
    uint64_t compact_dst_cursor = 0u;
    uint64_t scratch_cursor = 0u;
    for (uint32_t i = 0u; i < num_pages; ++i) {
        const TenzzaCodecCompressPageDesc &p = pages[i];
        DeviceCompressPageDesc dp{};
        dp.uncompressed_bytes = p.uncompressed_bytes;
        dp.max_compressed_bytes = p.max_compressed_bytes;
        dp.codec = p.codec;
        dp.flags = 0u;
        dp.scratch_offset = 0u;
        dp.scratch_cap = 0u;
        if (p.codec == TENZZA_CODEC_LZ4_RANS && p.uncompressed_bytes > 0u) {
            const uint64_t need =
                AlignUp64(static_cast<size_t>(static_cast<uint64_t>(p.uncompressed_bytes) + 16u));
            dp.scratch_offset = scratch_cursor;
            dp.scratch_cap = static_cast<uint32_t>(need);
            scratch_cursor += need;
        }

        if (src_is_device || p.uncompressed_bytes == 0u) {
            dp.src_offset = src_is_device ? p.src_offset : 0u;
        } else if (use_span_h2d) {
            dp.src_offset = p.src_offset - min_src_off;
        } else {
            dp.src_offset = compact_src_cursor;
            std::memcpy(h_src_compact.data() + compact_src_cursor, src_buf + p.src_offset,
                        p.uncompressed_bytes);
            compact_src_cursor += static_cast<uint64_t>(p.uncompressed_bytes);
        }

        if (dst_is_device) {
            dp.dst_offset = p.dst_offset;
        } else {
            dp.dst_offset = compact_dst_cursor;
            compact_dst_cursor += static_cast<uint64_t>(p.max_compressed_bytes);
        }

        h_dev_pages[i] = dp;
    }

    if (!src_is_device && src_stage_bytes > 0u) {
        const uint8_t *h_src_ptr =
            use_span_h2d ? (src_buf + min_src_off) : h_src_compact.data();
        if (hipMemcpyAsync(const_cast<uint8_t *>(d_src_base), h_src_ptr, src_stage_bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        lease.MarkStreamDirty();
    }

    const size_t h2d_meta_bytes = off_err + sizeof(int32_t);
    if (hipMemcpyAsync(d_meta, h_meta, h2d_meta_bytes, hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    lease.MarkStreamDirty();

    auto *d_dev_pages = reinterpret_cast<const DeviceCompressPageDesc *>(d_meta);
    auto *d_global_err = reinterpret_cast<int32_t *>(d_meta + off_err);
    auto *d_actual = reinterpret_cast<uint32_t *>(d_meta + off_actual);
    auto *d_status = reinterpret_cast<int32_t *>(d_meta + off_status);

    const uint32_t grid_blocks = std::min<uint32_t>(num_pages, kMaxGridBlocks);
    CompressBatchPortableKernel<<<grid_blocks, kCodecBlockThreads, 0, stream>>>(
        d_dev_pages, num_pages, d_src_base, d_dst_base, d_scratch_base, d_actual, d_status,
        d_global_err);
    if (hipGetLastError() != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        (void)hipGetLastError();
        lease.ClearStreamDirty();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    if (hipMemcpyAsync(h_meta + off_err, d_meta + off_err, meta_total - off_err,
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        lease.ClearStreamDirty();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    lease.ClearStreamDirty();

    int32_t overall_status = TENZZA_CODEC_OK;
    bool any_ok_nonempty = false;
    for (uint32_t i = 0u; i < num_pages; ++i) {
        if (h_status[i] != TENZZA_CODEC_OK) {
            if (overall_status == TENZZA_CODEC_OK) {
                overall_status = h_status[i];
            }
        } else if (h_actual[i] > 0u) {
            any_ok_nonempty = true;
        }
        if (out_compressed_bytes) {
            out_compressed_bytes[i] = h_actual[i];
        }
        if (out_page_status) {
            out_page_status[i] = h_status[i];
        }
    }
    if (overall_status == TENZZA_CODEC_OK && *h_global_err != 0) {
        overall_status = *h_global_err;
    }

    if (!dst_is_device && any_ok_nonempty && sum_dst_cap_bytes > 0u) {
        if (num_pages == 1u && h_status[0] == TENZZA_CODEC_OK) {
            if (hipMemcpyAsync(dst_buf + pages[0].dst_offset, d_dst_base,
                               static_cast<size_t>(h_actual[0]), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        } else {
            std::vector<uint8_t> h_dst_tmp(static_cast<size_t>(sum_dst_cap_bytes));
            if (hipMemcpyAsync(h_dst_tmp.data(), d_dst_base, static_cast<size_t>(sum_dst_cap_bytes),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            for (uint32_t i = 0u; i < num_pages; ++i) {
                if (h_status[i] == TENZZA_CODEC_OK && h_actual[i] > 0u) {
                    std::memcpy(dst_buf + pages[i].dst_offset,
                                h_dst_tmp.data() + h_dev_pages[i].dst_offset, h_actual[i]);
                }
            }
        }
    }

    return overall_status;
}
