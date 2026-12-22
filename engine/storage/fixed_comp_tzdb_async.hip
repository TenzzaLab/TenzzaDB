// SPDX-License-Identifier: Apache-2.0
// Zero-per-wave-sync 3-slot GPU outer-frame decompression ring and async VARCHAR streaming helper
// for 4-stage out-of-core `.tzdb` uploads (NVMe N+2 || H2D N+1 || GPU decomp+decode N || release).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).

#include "runtime/gpu_compat.hpp"
#include "runtime/gpu_zstd.hpp"
#include "storage/tzdb_codec_internal.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_tzdb_format.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace tenzza::storage::internal {

void TzdbAsyncOuterRingDestroy(void *ring_opaque);
void TzdbAsyncOuterRingMarkSynced(void *ring_opaque);

namespace {

using tenzza::runtime::gpu_zstd::ZstdDevicePageDesc;
using tenzza::runtime::gpu_zstd::ZstdScratchLease;
using tenzza::storage::tzdb::AlignUp64;
using tenzza::storage::tzdb::EnsureActiveDevice;
using tenzza::storage::tzdb::kBlockThreads;
using tenzza::storage::tzdb::kCopyTileBytes;
using tenzza::storage::tzdb::kDecodeTileRows;
using tenzza::storage::tzdb::kMaxGridBlocks;
using tenzza::storage::tzdb::LaunchVarcharAsyncWaveKernels;
using tenzza::storage::tzdb::ReusableDevBuf;
using tenzza::storage::tzdb::ReusablePinnedBuf;
using tenzza::storage::tzdb::VarcharBatchJob;
using tenzza::storage::tzdb::VarcharBatchMetaOut;

constexpr uint32_t kOuterRingSlots = 3u;
constexpr uint32_t kOuterPortableThreads = 64u;
constexpr uint32_t kCoopCopyThreshold = 256u;
constexpr uint32_t kSkipPortableFlag = 1u << 0;

constexpr uint32_t kCmdDone = 0u;
constexpr uint32_t kCmdCopyLit = 1u;
constexpr uint32_t kCmdCopyNonOverlap = 2u;
constexpr uint32_t kCmdFillByte = 3u;

constexpr uint32_t kRansLogM = TZDB_RANS32_LOG_M;
constexpr uint32_t kRansM = TZDB_RANS32_M;
constexpr uint32_t kRansL = TZDB_RANS32_L;
constexpr uint32_t kRansLanes = TZDB_RANS32_LANES;
constexpr uint32_t kRansHeaderBytes = TZDB_RANS32_HEADER_BYTES;

__device__ __forceinline__ uint16_t OuterReadU16Le(const uint8_t *p) {
    return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) |
                                 (static_cast<uint32_t>(p[1]) << 8u));
}

__device__ __forceinline__ uint32_t OuterReadU32Le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

__device__ __forceinline__ void RecordOuterErr(int32_t status, int32_t *d_global_err) {
    if (status != TENZZA_CODEC_OK && d_global_err != nullptr) {
        (void)atomicCAS(d_global_err, 0, status);
    }
}

__device__ __forceinline__ void ExecuteOuterCoopCmd(uint32_t cmd, uint32_t tid,
                                                    uint32_t block_threads, const uint8_t *src,
                                                    uint8_t *dst, uint32_t src_off,
                                                    uint32_t dst_off, uint32_t len, uint8_t fill) {
    if (cmd == kCmdCopyLit) {
        for (uint32_t k = tid; k < len; k += block_threads) {
            dst[dst_off + k] = src[src_off + k];
        }
    } else if (cmd == kCmdCopyNonOverlap) {
        for (uint32_t k = tid; k < len; k += block_threads) {
            dst[dst_off + k] = dst[src_off + k];
        }
    } else if (cmd == kCmdFillByte) {
        for (uint32_t k = tid; k < len; k += block_threads) {
            dst[dst_off + k] = fill;
        }
    }
}

__device__ void DecodeNoneBlock(uint32_t tid, uint32_t block_threads, const uint8_t *src,
                                uint32_t src_end, uint8_t *dst, uint32_t dst_end,
                                int32_t *d_global_err) {
    if (src_end != dst_end) {
        if (tid == 0u) {
            RecordOuterErr((src_end > dst_end) ? TENZZA_CODEC_ERR_OUTPUT_OVERFLOW
                                               : TENZZA_CODEC_ERR_CORRUPT_INPUT,
                           d_global_err);
        }
        return;
    }
    if (src_end == 0u) return;
    const uintptr_t sa = reinterpret_cast<uintptr_t>(src);
    const uintptr_t da = reinterpret_cast<uintptr_t>(dst);
    if (src_end >= 16u && ((sa | da) & 3u) == 0u) {
        const uint32_t words = src_end >> 2u;
        const auto *s32 = reinterpret_cast<const uint32_t *>(src);
        auto *d32 = reinterpret_cast<uint32_t *>(dst);
        for (uint32_t w = tid; w < words; w += block_threads) {
            d32[w] = s32[w];
        }
        const uint32_t tail = words << 2u;
        for (uint32_t k = tail + tid; k < src_end; k += block_threads) {
            dst[k] = src[k];
        }
    } else {
        for (uint32_t k = tid; k < src_end; k += block_threads) {
            dst[k] = src[k];
        }
    }
}

__device__ void DecodeSnappyBlock(uint32_t tid, uint32_t block_threads, const uint8_t *src,
                                  uint32_t src_end, uint8_t *dst, uint32_t dst_end,
                                  int32_t *d_global_err, uint32_t &s_cmd, uint32_t &s_src_off,
                                  uint32_t &s_dst_off, uint32_t &s_len, uint8_t &s_fill) {
    uint32_t src_pos = 0u;
    uint32_t dst_pos = 0u;
    bool header_parsed = false;
    int32_t status = TENZZA_CODEC_OK;

    for (;;) {
        if (tid == 0u) {
            bool need_coop = false;
            if (!header_parsed) {
                header_parsed = true;
                uint32_t declared_len = 0u;
                uint32_t shift = 0u;
                bool varint_ok = false;
                while (src_pos < src_end && shift <= 28u) {
                    const uint8_t b = src[src_pos++];
                    if (shift == 28u && (b & 0xF0u) != 0u) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    declared_len |= static_cast<uint32_t>(b & 0x7Fu) << shift;
                    if ((b & 0x80u) == 0u) {
                        varint_ok = true;
                        break;
                    }
                    shift += 7u;
                }
                if (status == TENZZA_CODEC_OK) {
                    if (!varint_ok || declared_len < dst_end) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    } else if (declared_len > dst_end) {
                        status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                    }
                }
            }

            while (status == TENZZA_CODEC_OK && src_pos < src_end) {
                const uint8_t tag = src[src_pos++];
                const uint32_t tag_type = static_cast<uint32_t>(tag & 0x03u);
                if (tag_type == 0u) {
                    const uint32_t len_code = static_cast<uint32_t>(tag >> 2u);
                    uint64_t lit_len64 = 0ULL;
                    if (len_code < 60u) {
                        lit_len64 = static_cast<uint64_t>(len_code) + 1ULL;
                    } else {
                        const uint32_t extra_bytes = len_code - 59u;
                        if (extra_bytes > src_end - src_pos) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        for (uint32_t b = 0u; b < extra_bytes; ++b) {
                            lit_len64 |= static_cast<uint64_t>(src[src_pos++]) << (b * 8u);
                        }
                        lit_len64 += 1ULL;
                    }
                    if (lit_len64 > static_cast<uint64_t>(src_end - src_pos)) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    if (lit_len64 > static_cast<uint64_t>(dst_end - dst_pos)) {
                        status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                        break;
                    }
                    const uint32_t lit_len = static_cast<uint32_t>(lit_len64);
                    if (lit_len >= kCoopCopyThreshold) {
                        s_cmd = kCmdCopyLit;
                        s_src_off = src_pos;
                        s_dst_off = dst_pos;
                        s_len = lit_len;
                        src_pos += lit_len;
                        dst_pos += lit_len;
                        need_coop = true;
                        break;
                    }
                    for (uint32_t k = 0u; k < lit_len; ++k) {
                        dst[dst_pos + k] = src[src_pos + k];
                    }
                    src_pos += lit_len;
                    dst_pos += lit_len;
                } else {
                    uint32_t copy_len = 0u;
                    uint32_t offset = 0u;
                    if (tag_type == 1u) {
                        if (src_pos >= src_end) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        copy_len = ((static_cast<uint32_t>(tag) >> 2u) & 0x07u) + 4u;
                        offset = (static_cast<uint32_t>(tag & 0xE0u) << 3u) |
                                 static_cast<uint32_t>(src[src_pos++]);
                    } else if (tag_type == 2u) {
                        if (src_end - src_pos < 2u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        copy_len = (static_cast<uint32_t>(tag) >> 2u) + 1u;
                        offset = static_cast<uint32_t>(src[src_pos]) |
                                 (static_cast<uint32_t>(src[src_pos + 1u]) << 8u);
                        src_pos += 2u;
                    } else {
                        if (src_end - src_pos < 4u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        copy_len = (static_cast<uint32_t>(tag) >> 2u) + 1u;
                        offset = OuterReadU32Le(src + src_pos);
                        src_pos += 4u;
                    }
                    if (offset == 0u || offset > dst_pos) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    if (copy_len > dst_end - dst_pos) {
                        status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                        break;
                    }
                    const uint32_t copy_src = dst_pos - offset;
                    for (uint32_t k = 0u; k < copy_len; ++k) {
                        dst[dst_pos + k] = dst[copy_src + k];
                    }
                    dst_pos += copy_len;
                }
            }

            if (!need_coop) {
                if (status == TENZZA_CODEC_OK && (src_pos != src_end || dst_pos != dst_end)) {
                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                }
                RecordOuterErr(status, d_global_err);
                s_cmd = kCmdDone;
            }
        }

        __syncthreads();
        const uint32_t cmd = s_cmd;
        if (cmd == kCmdDone) break;
        ExecuteOuterCoopCmd(cmd, tid, block_threads, src, dst, s_src_off, s_dst_off, s_len, s_fill);
        __syncthreads();
    }
}

struct OuterRansSmem {
    uint16_t freq[256];
    uint16_t cdf[257];
    uint8_t sym_lut[kRansM];
    uint32_t lane_off[kRansLanes + 1u];
    uint32_t final_state[kRansLanes];
    int32_t status;
    uint32_t aux_u32;
};

__device__ int32_t DecodeLz4RawCore(uint32_t tid, uint32_t block_threads, const uint8_t *src,
                                    uint32_t src_end, uint8_t *dst, uint32_t dst_end,
                                    uint32_t &s_cmd, uint32_t &s_src_off, uint32_t &s_dst_off,
                                    uint32_t &s_len, uint8_t &s_fill, int32_t &s_status) {
    uint32_t src_pos = 0u;
    uint32_t dst_pos = 0u;
    bool pending_match = false;
    uint8_t saved_token = 0u;
    int32_t status = TENZZA_CODEC_OK;

    for (;;) {
        if (tid == 0u) {
            bool need_coop = false;
            while (status == TENZZA_CODEC_OK) {
                if (!pending_match) {
                    if (src_pos >= src_end) break;
                    saved_token = src[src_pos++];
                    uint64_t lit_len64 = static_cast<uint64_t>(saved_token >> 4u);
                    if (lit_len64 == 15ULL) {
                        for (;;) {
                            if (src_pos >= src_end) {
                                status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }
                            const uint8_t extra = src[src_pos++];
                            lit_len64 += static_cast<uint64_t>(extra);
                            if (lit_len64 > static_cast<uint64_t>(src_end - src_pos)) {
                                status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }
                            if (extra != 255u) break;
                        }
                        if (status != TENZZA_CODEC_OK) break;
                    }
                    if (lit_len64 > static_cast<uint64_t>(src_end - src_pos)) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    if (lit_len64 > static_cast<uint64_t>(dst_end - dst_pos)) {
                        status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                        break;
                    }
                    const uint32_t lit_len = static_cast<uint32_t>(lit_len64);
                    pending_match = true;
                    if (lit_len >= kCoopCopyThreshold) {
                        s_cmd = kCmdCopyLit;
                        s_src_off = src_pos;
                        s_dst_off = dst_pos;
                        s_len = lit_len;
                        src_pos += lit_len;
                        dst_pos += lit_len;
                        need_coop = true;
                        break;
                    }
                    for (uint32_t k = 0u; k < lit_len; ++k) {
                        dst[dst_pos + k] = src[src_pos + k];
                    }
                    src_pos += lit_len;
                    dst_pos += lit_len;
                }

                pending_match = false;
                if (src_pos == src_end) break;
                if (src_end - src_pos < 2u) {
                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    break;
                }
                const uint32_t offset = static_cast<uint32_t>(src[src_pos]) |
                                        (static_cast<uint32_t>(src[src_pos + 1u]) << 8u);
                src_pos += 2u;
                if (offset == 0u || offset > dst_pos) {
                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    break;
                }

                const uint32_t match_nibble = static_cast<uint32_t>(saved_token & 0x0Fu);
                uint64_t match_len64 = static_cast<uint64_t>(match_nibble) + 4ULL;
                if (match_nibble == 15u) {
                    for (;;) {
                        if (src_pos >= src_end) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        const uint8_t extra = src[src_pos++];
                        match_len64 += static_cast<uint64_t>(extra);
                        if (match_len64 > static_cast<uint64_t>(dst_end - dst_pos)) {
                            status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                            break;
                        }
                        if (extra != 255u) break;
                    }
                    if (status != TENZZA_CODEC_OK) break;
                }
                if (match_len64 > static_cast<uint64_t>(dst_end - dst_pos)) {
                    status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                    break;
                }
                const uint32_t match_len = static_cast<uint32_t>(match_len64);
                if (offset == 1u && match_len >= kCoopCopyThreshold) {
                    s_cmd = kCmdFillByte;
                    s_dst_off = dst_pos;
                    s_len = match_len;
                    s_fill = dst[dst_pos - 1u];
                    dst_pos += match_len;
                    need_coop = true;
                    break;
                }
                if (offset >= match_len && match_len >= kCoopCopyThreshold) {
                    s_cmd = kCmdCopyNonOverlap;
                    s_src_off = dst_pos - offset;
                    s_dst_off = dst_pos;
                    s_len = match_len;
                    dst_pos += match_len;
                    need_coop = true;
                    break;
                }
                const uint32_t match_src = dst_pos - offset;
                for (uint32_t k = 0u; k < match_len; ++k) {
                    dst[dst_pos + k] = dst[match_src + k];
                }
                dst_pos += match_len;
            }

            if (!need_coop) {
                if (status == TENZZA_CODEC_OK && (src_pos != src_end || dst_pos != dst_end)) {
                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                }
                s_status = status;
                s_cmd = kCmdDone;
            }
        }

        __syncthreads();
        const uint32_t cmd = s_cmd;
        if (cmd == kCmdDone) break;
        ExecuteOuterCoopCmd(cmd, tid, block_threads, src, dst, s_src_off, s_dst_off, s_len, s_fill);
        __syncthreads();
    }
    return s_status;
}

__device__ int32_t DecodeRans32Core(uint32_t tid, uint32_t block_threads, const uint8_t *src,
                                    uint32_t src_end, uint8_t *dst, uint32_t dst_end,
                                    OuterRansSmem &sm) {
    if (dst_end == 0u) {
        if (tid == 0u) {
            sm.status = (src_end == 0u) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        __syncthreads();
        return sm.status;
    }

    if (tid == 0u) {
        if (src_end < kRansHeaderBytes) {
            sm.status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
        } else {
            const uint32_t raw_size = OuterReadU32Le(src);
            if (raw_size > dst_end) {
                sm.status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            } else if (raw_size < dst_end) {
                sm.status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
            } else {
                sm.status = TENZZA_CODEC_OK;
            }
        }
    }
    __syncthreads();
    if (sm.status != TENZZA_CODEC_OK) return sm.status;

    for (uint32_t s = tid; s < 256u; s += block_threads) {
        sm.freq[s] = OuterReadU16Le(src + 4u + (s << 1u));
    }
    if (tid < kRansLanes) {
        sm.final_state[tid] = OuterReadU32Le(src + 516u + (tid << 2u));
        sm.lane_off[tid] = OuterReadU32Le(src + 644u + (tid << 2u));
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u;
        for (uint32_t s = 0u; s < 256u; ++s) {
            sm.cdf[s] = static_cast<uint16_t>(acc);
            acc += static_cast<uint32_t>(sm.freq[s]);
        }
        sm.cdf[256] = static_cast<uint16_t>(acc);
        if (acc != kRansM) {
            sm.status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
        } else {
            uint64_t total_words = 0ULL;
            for (uint32_t k = 0u; k < kRansLanes; ++k) {
                if (sm.final_state[k] < kRansL) {
                    sm.status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    break;
                }
                const uint32_t cnt = sm.lane_off[k];
                if (total_words > 0xFFFFFFFFULL - static_cast<uint64_t>(cnt)) {
                    sm.status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    break;
                }
                sm.lane_off[k] = static_cast<uint32_t>(total_words);
                total_words += static_cast<uint64_t>(cnt);
            }
            sm.lane_off[kRansLanes] = static_cast<uint32_t>(total_words);
            if (sm.status == TENZZA_CODEC_OK) {
                const uint64_t expected_src =
                    static_cast<uint64_t>(kRansHeaderBytes) + (total_words << 1u);
                if (expected_src != static_cast<uint64_t>(src_end)) {
                    sm.status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                }
            }
        }
    }
    __syncthreads();
    if (sm.status != TENZZA_CODEC_OK) return sm.status;

    for (uint32_t slot = tid; slot < kRansM; slot += block_threads) {
        uint32_t lo = 0u;
        uint32_t hi = 256u;
        while (lo + 1u < hi) {
            const uint32_t mid = (lo + hi) >> 1u;
            if (static_cast<uint32_t>(sm.cdf[mid]) <= slot) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        sm.sym_lut[slot] = static_cast<uint8_t>(lo);
    }
    __syncthreads();

    if (tid < kRansLanes) {
        const uint32_t lane = tid;
        uint32_t state = sm.final_state[lane];
        uint32_t wpos = sm.lane_off[lane];
        const uint32_t wend = sm.lane_off[lane + 1u];
        const uint8_t *words_base = src + kRansHeaderBytes;
        bool lane_ok = true;

        for (uint32_t pos = lane; pos < dst_end; pos += kRansLanes) {
            const uint32_t slot = state & (kRansM - 1u);
            const uint8_t sym = sm.sym_lut[slot];
            dst[pos] = sym;
            const uint32_t f = static_cast<uint32_t>(sm.freq[sym]);
            const uint32_t c = static_cast<uint32_t>(sm.cdf[sym]);
            state = f * (state >> kRansLogM) + (slot - c);
            if (state < kRansL) {
                if (wpos >= wend) {
                    lane_ok = false;
                    break;
                }
                const uint32_t w = static_cast<uint32_t>(OuterReadU16Le(words_base + (wpos << 1u)));
                ++wpos;
                state = (state << 16u) | w;
            }
        }
        if (!lane_ok || state != kRansL || wpos != wend) {
            (void)atomicExch(&sm.status, TENZZA_CODEC_ERR_CORRUPT_INPUT);
        }
    }
    __syncthreads();
    return sm.status;
}

__global__ void TzdbAsyncOuterPortableKernel(const ZstdDevicePageDesc *pages, uint32_t num_pages,
                                             const uint8_t *src_base, uint8_t *dst_base,
                                             uint8_t *scratch_base, int32_t *d_global_err) {
    __shared__ uint32_t s_cmd;
    __shared__ uint32_t s_src_off;
    __shared__ uint32_t s_dst_off;
    __shared__ uint32_t s_len;
    __shared__ uint8_t s_fill;
    __shared__ int32_t s_status;
    __shared__ OuterRansSmem s_rans;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t block_threads = static_cast<uint32_t>(blockDim.x);

    for (uint32_t page_idx = static_cast<uint32_t>(blockIdx.x); page_idx < num_pages;
         page_idx += static_cast<uint32_t>(gridDim.x)) {
        const ZstdDevicePageDesc desc = pages[page_idx];
        if ((desc.flags & kSkipPortableFlag) != 0u) {
            __syncthreads();
            continue;
        }
        const uint8_t *src = src_base ? (src_base + desc.src_offset) : nullptr;
        uint8_t *dst = dst_base ? (dst_base + desc.dst_offset) : nullptr;
        uint8_t *scratch =
            (scratch_base && desc.scratch_cap > 0u) ? (scratch_base + desc.scratch_offset) : nullptr;

        if (desc.codec == TENZZA_CODEC_NONE) {
            DecodeNoneBlock(tid, block_threads, src, desc.compressed_bytes, dst,
                            desc.expected_uncompressed_bytes, d_global_err);
        } else if (desc.codec == TENZZA_CODEC_SNAPPY) {
            DecodeSnappyBlock(tid, block_threads, src, desc.compressed_bytes, dst,
                              desc.expected_uncompressed_bytes, d_global_err, s_cmd, s_src_off,
                              s_dst_off, s_len, s_fill);
        } else if (desc.codec == TENZZA_CODEC_LZ4_RAW) {
            const int32_t st = DecodeLz4RawCore(tid, block_threads, src, desc.compressed_bytes, dst,
                                                desc.expected_uncompressed_bytes, s_cmd, s_src_off,
                                                s_dst_off, s_len, s_fill, s_status);
            if (tid == 0u) RecordOuterErr(st, d_global_err);
        } else if (desc.codec == TENZZA_CODEC_RANS_32) {
            const int32_t st = DecodeRans32Core(tid, block_threads, src, desc.compressed_bytes, dst,
                                                desc.expected_uncompressed_bytes, s_rans);
            if (tid == 0u) RecordOuterErr(st, d_global_err);
        } else if (desc.codec == TENZZA_CODEC_LZ4_RANS) {
            if (desc.expected_uncompressed_bytes == 0u) {
                if (tid == 0u && desc.compressed_bytes != 0u) {
                    RecordOuterErr(TENZZA_CODEC_ERR_CORRUPT_INPUT, d_global_err);
                }
            } else {
                if (tid == 0u) {
                    if (desc.compressed_bytes < kRansHeaderBytes || scratch == nullptr) {
                        s_rans.status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        s_rans.aux_u32 = 0u;
                    } else {
                        const uint32_t rans_raw = OuterReadU32Le(src);
                        if (rans_raw < 4u) {
                            s_rans.status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            s_rans.aux_u32 = 0u;
                        } else if (rans_raw > desc.scratch_cap) {
                            s_rans.status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                            s_rans.aux_u32 = 0u;
                        } else {
                            s_rans.status = TENZZA_CODEC_OK;
                            s_rans.aux_u32 = rans_raw;
                        }
                    }
                }
                __syncthreads();
                if (s_rans.status != TENZZA_CODEC_OK) {
                    if (tid == 0u) RecordOuterErr(s_rans.status, d_global_err);
                } else {
                    const uint32_t rans_raw = s_rans.aux_u32;
                    const int32_t st1 = DecodeRans32Core(tid, block_threads, src,
                                                         desc.compressed_bytes, scratch, rans_raw,
                                                         s_rans);
                    if (st1 != TENZZA_CODEC_OK) {
                        if (tid == 0u) RecordOuterErr(st1, d_global_err);
                    } else {
                        if (tid == 0u) {
                            const uint32_t lz4_len = OuterReadU32Le(scratch);
                            if (lz4_len != rans_raw - 4u) {
                                s_rans.status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                s_rans.aux_u32 = 0u;
                            } else {
                                s_rans.status = TENZZA_CODEC_OK;
                                s_rans.aux_u32 = lz4_len;
                            }
                        }
                        __syncthreads();
                        if (s_rans.status != TENZZA_CODEC_OK) {
                            if (tid == 0u) RecordOuterErr(s_rans.status, d_global_err);
                        } else {
                            const uint32_t lz4_len = s_rans.aux_u32;
                            const int32_t st2 = DecodeLz4RawCore(
                                tid, block_threads, scratch + 4u, lz4_len, dst,
                                desc.expected_uncompressed_bytes, s_cmd, s_src_off, s_dst_off,
                                s_len, s_fill, s_status);
                            if (tid == 0u) RecordOuterErr(st2, d_global_err);
                        }
                    }
                }
            }
        } else {
            if (tid == 0u) {
                RecordOuterErr(TENZZA_CODEC_ERR_UNSUPPORTED, d_global_err);
            }
        }
        __syncthreads();
    }
}

struct OuterRingSlot {
    ReusableDevBuf<uint8_t> d_inner;
    ReusableDevBuf<uint8_t> d_scratch;
    ReusableDevBuf<ZstdDevicePageDesc> d_pages;
    ReusablePinnedBuf h_pages;
    ReusableDevBuf<uint32_t> d_zstd_idx;
    ReusablePinnedBuf h_zstd_idx;
    ReusableDevBuf<uint32_t> d_zstd_actual;
    ReusableDevBuf<int32_t> d_zstd_status;
    ZstdScratchLease zstd_lease;
    uint32_t zstd_leased_pages = 0u;
};

struct TzdbAsyncOuterRingState {
    OuterRingSlot slots[kOuterRingSlots];
    ReusableDevBuf<int32_t> d_global_err;
    hipStream_t stream = nullptr;
    int device_id = 0;
    bool dirty = false;

    ~TzdbAsyncOuterRingState() {
        if (dirty && stream != nullptr) {
            (void)hipStreamSynchronize(stream);
            (void)hipGetLastError();
            dirty = false;
        }
        for (uint32_t s = 0u; s < kOuterRingSlots; ++s) {
            slots[s].zstd_lease.ClearStreamDirty();
            slots[s].zstd_lease.Release();
        }
    }
};

struct TzdbVarcharAsync3State {
    void *outer_ring = nullptr;
    ReusableDevBuf<VarcharBatchJob> d_jobs[kOuterRingSlots];
    ReusablePinnedBuf h_jobs[kOuterRingSlots];
    ReusableDevBuf<VarcharBatchMetaOut> d_all_vmeta;
    ReusableDevBuf<uint32_t> d_err;
    hipStream_t stream = nullptr;
    uint32_t max_wave_chunks = 0u;
    uint32_t total_segs = 0u;
    bool dirty = false;

    std::vector<VarcharBatchJob> sub_jobs;
    std::vector<VarcharBatchJob> const_jobs;
    std::vector<VarcharBatchJob> raw_jobs;
    std::vector<VarcharBatchJob> fc_jobs;
    std::vector<VarcharBatchJob> all_jobs;
    std::vector<uint8_t> seg_is_all_null;

    ~TzdbVarcharAsync3State() {
        if (dirty && stream != nullptr) {
            (void)hipStreamSynchronize(stream);
            (void)hipGetLastError();
            dirty = false;
        }
        if (outer_ring != nullptr) {
            TzdbAsyncOuterRingMarkSynced(outer_ring);
            TzdbAsyncOuterRingDestroy(outer_ring);
            outer_ring = nullptr;
        }
    }
};

} // namespace

struct TzdbAsyncOuterChunkReq {
    uint64_t src_offset;
    uint32_t compressed_bytes;
    uint32_t uncompressed_bytes;
    uint8_t outer_codec;
    uint8_t validity_mode;
};

void *TzdbAsyncOuterRingBegin(hipStream_t stream) {
    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return nullptr;
    auto *st = new TzdbAsyncOuterRingState();
    st->device_id = dev;
    st->stream = stream;
    if (!st->d_global_err.Ensure(1u) ||
        hipMemsetAsync(st->d_global_err.ptr, 0, sizeof(int32_t), stream) != hipSuccess) {
        (void)hipGetLastError();
        delete st;
        return nullptr;
    }
    st->dirty = true;
    return static_cast<void *>(st);
}

void TzdbAsyncOuterRingDestroy(void *ring_opaque) {
    if (!ring_opaque) return;
    delete static_cast<TzdbAsyncOuterRingState *>(ring_opaque);
}

int32_t *TzdbAsyncOuterRingErrDevPtr(void *ring_opaque) {
    if (!ring_opaque) return nullptr;
    return static_cast<TzdbAsyncOuterRingState *>(ring_opaque)->d_global_err.ptr;
}

void TzdbAsyncOuterRingMarkSynced(void *ring_opaque) {
    if (!ring_opaque) return;
    auto *st = static_cast<TzdbAsyncOuterRingState *>(ring_opaque);
    st->dirty = false;
    for (uint32_t s = 0u; s < kOuterRingSlots; ++s) {
        st->slots[s].zstd_lease.ClearStreamDirty();
    }
}

int32_t TzdbAsyncOuterRingCheckErrorAndEnd(void *ring_opaque, hipStream_t stream) {
    if (!ring_opaque) return TENZZA_CODEC_OK;
    auto *st = static_cast<TzdbAsyncOuterRingState *>(ring_opaque);
    int32_t h_err = TENZZA_CODEC_OK;
    const hipError_t cpy_rc = hipMemcpyAsync(&h_err, st->d_global_err.ptr, sizeof(int32_t),
                                             hipMemcpyDeviceToHost, stream);
    const hipError_t sync_rc = hipStreamSynchronize(stream);
    TzdbAsyncOuterRingMarkSynced(ring_opaque);
    delete st;
    if (cpy_rc != hipSuccess || sync_rc != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    return h_err;
}

int32_t TzdbAsyncOuterRingEnqueue(void *ring_opaque, int ring_slot,
                                  const TzdbAsyncOuterChunkReq *reqs, uint32_t num_reqs,
                                  const uint8_t *d_src_buf, const uint8_t *h_src_buf,
                                  size_t src_total_bytes, hipStream_t stream,
                                  uint8_t **out_d_inner_ptr, size_t *out_inner_bytes,
                                  uint64_t *out_inner_offsets) {
    if (!ring_opaque || !out_d_inner_ptr || !out_inner_bytes || ring_slot < 0) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    *out_d_inner_ptr = nullptr;
    *out_inner_bytes = 0u;
    if (num_reqs == 0u) return TENZZA_CODEC_OK;
    if (!reqs || !out_inner_offsets) return TENZZA_CODEC_ERR_INVALID_ARG;

    bool all_none = true;
    for (uint32_t i = 0u; i < num_reqs; ++i) {
        if (reqs[i].validity_mode != TZDB_VAL_ALL_NULL && reqs[i].uncompressed_bytes > 0u &&
            reqs[i].outer_codec != TENZZA_CODEC_NONE) {
            all_none = false;
            break;
        }
    }
    if (all_none) {
        for (uint32_t i = 0u; i < num_reqs; ++i) {
            if (reqs[i].validity_mode == TZDB_VAL_ALL_NULL || reqs[i].uncompressed_bytes == 0u) {
                out_inner_offsets[i] = 0ULL;
                continue;
            }
            if (reqs[i].compressed_bytes != reqs[i].uncompressed_bytes ||
                reqs[i].src_offset > src_total_bytes ||
                reqs[i].compressed_bytes > src_total_bytes - reqs[i].src_offset) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            out_inner_offsets[i] = reqs[i].src_offset;
        }
        *out_d_inner_ptr = const_cast<uint8_t *>(d_src_buf);
        *out_inner_bytes = src_total_bytes;
        return TENZZA_CODEC_OK;
    }

    if (!d_src_buf || !h_src_buf) return TENZZA_CODEC_ERR_INVALID_ARG;

    auto *st = static_cast<TzdbAsyncOuterRingState *>(ring_opaque);
    st->stream = stream;
    OuterRingSlot &sl = st->slots[static_cast<uint32_t>(ring_slot) % kOuterRingSlots];

    std::vector<ZstdDevicePageDesc> pages;
    pages.reserve(static_cast<size_t>(num_reqs) * 4u);
    std::vector<uint32_t> zstd_indices;
    uint32_t num_portable_pages = 0u;
    uint32_t max_zstd_exp = 0u;
    uint64_t dst_cursor = 0ULL;
    uint64_t total_scratch = 0ULL;

    for (uint32_t i = 0u; i < num_reqs; ++i) {
        const auto &r = reqs[i];
        if (r.validity_mode == TZDB_VAL_ALL_NULL || r.uncompressed_bytes == 0u) {
            out_inner_offsets[i] = 0ULL;
            continue;
        }
        if (r.src_offset > src_total_bytes ||
            static_cast<size_t>(r.compressed_bytes) > src_total_bytes - r.src_offset) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }

        dst_cursor = tzdb_align_up_u64(dst_cursor, 8u);
        out_inner_offsets[i] = dst_cursor;

        if (r.outer_codec == TENZZA_CODEC_NONE) {
            if (r.compressed_bytes != r.uncompressed_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            ZstdDevicePageDesc pd{};
            pd.src_offset = r.src_offset;
            pd.dst_offset = dst_cursor;
            pd.compressed_bytes = r.compressed_bytes;
            pd.expected_uncompressed_bytes = r.uncompressed_bytes;
            pd.codec = TENZZA_CODEC_NONE;
            pd.flags = 0u;
            pages.push_back(pd);
            ++num_portable_pages;
            dst_cursor += static_cast<uint64_t>(r.uncompressed_bytes);
            continue;
        }

        if (r.compressed_bytes < sizeof(TzdbOuterFrameHeader)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        TzdbOuterFrameHeader fhdr{};
        std::memcpy(&fhdr, h_src_buf + r.src_offset, sizeof(fhdr));
        if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
            fhdr.uncompressed_bytes != r.uncompressed_bytes) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint64_t table_bytes =
            static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
        if (sizeof(TzdbOuterFrameHeader) + table_bytes > static_cast<uint64_t>(r.compressed_bytes)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint64_t hdr_total = sizeof(TzdbOuterFrameHeader) + table_bytes;
        const uint64_t pay_base = r.src_offset + hdr_total;
        const uint64_t pay_avail = static_cast<uint64_t>(r.compressed_bytes) - hdr_total;
        const uint8_t *blocks_bytes = h_src_buf + r.src_offset + sizeof(TzdbOuterFrameHeader);

        uint64_t sum_uncomp = 0ULL;
        for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
            TzdbOuterBlockDesc bd{};
            std::memcpy(&bd, blocks_bytes + static_cast<size_t>(b) * sizeof(TzdbOuterBlockDesc),
                        sizeof(bd));
            if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
                static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
                static_cast<uint64_t>(bd.uncompressed_bytes) >
                    static_cast<uint64_t>(r.uncompressed_bytes) - sum_uncomp) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            if (bd.uncompressed_bytes == 0u) continue;
            if (bd.codec != TENZZA_CODEC_NONE && bd.codec != TENZZA_CODEC_LZ4_RAW &&
                bd.codec != TENZZA_CODEC_RANS_32 && bd.codec != TENZZA_CODEC_LZ4_RANS &&
                bd.codec != TENZZA_CODEC_SNAPPY && bd.codec != TENZZA_CODEC_ZSTD) {
                return TENZZA_CODEC_ERR_UNSUPPORTED;
            }
            ZstdDevicePageDesc pd{};
            pd.src_offset = pay_base + static_cast<uint64_t>(bd.payload_offset);
            pd.dst_offset = dst_cursor;
            pd.compressed_bytes = bd.compressed_bytes;
            pd.expected_uncompressed_bytes = bd.uncompressed_bytes;
            pd.codec = static_cast<int32_t>(bd.codec);
            pd.flags = 0u;
            if (bd.codec == TENZZA_CODEC_LZ4_RANS) {
                const uint64_t exp = static_cast<uint64_t>(bd.uncompressed_bytes);
                const uint64_t need = AlignUp64(static_cast<size_t>(exp + (exp / 255ULL) + 32ULL));
                pd.scratch_offset = total_scratch;
                pd.scratch_cap = static_cast<uint32_t>(need);
                total_scratch += need;
            }
            if (bd.codec == TENZZA_CODEC_ZSTD) {
                pd.flags = kSkipPortableFlag;
                zstd_indices.push_back(static_cast<uint32_t>(pages.size()));
                if (bd.uncompressed_bytes > max_zstd_exp) max_zstd_exp = bd.uncompressed_bytes;
            } else {
                ++num_portable_pages;
            }
            pages.push_back(pd);
            dst_cursor += static_cast<uint64_t>(bd.uncompressed_bytes);
            sum_uncomp += static_cast<uint64_t>(bd.uncompressed_bytes);
        }
        if (sum_uncomp != static_cast<uint64_t>(r.uncompressed_bytes)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
    }

    const size_t need_inner = std::max<size_t>(256u, static_cast<size_t>(dst_cursor));
    if (!sl.d_inner.Ensure(need_inner)) {
        return TENZZA_CODEC_ERR_DEVICE;
    }
    if (total_scratch > 0ULL && !sl.d_scratch.Ensure(static_cast<size_t>(total_scratch))) {
        return TENZZA_CODEC_ERR_DEVICE;
    }
    if (pages.empty()) {
        *out_d_inner_ptr = sl.d_inner.ptr;
        *out_inner_bytes = static_cast<size_t>(dst_cursor);
        return TENZZA_CODEC_OK;
    }

    const uint32_t num_pages = static_cast<uint32_t>(pages.size());
    const size_t pages_bytes = static_cast<size_t>(num_pages) * sizeof(ZstdDevicePageDesc);
    if (!sl.d_pages.Ensure(num_pages) || !sl.h_pages.Ensure(pages_bytes)) {
        return TENZZA_CODEC_ERR_DEVICE;
    }

    // Hoist all Zstd buffer allocations and scratch lease acquisition before mutating
    // pinned host staging or enqueueing any GPU work so an OOM failure leaves the stream clean.
    const uint32_t num_zstd = static_cast<uint32_t>(zstd_indices.size());
    const size_t zidx_bytes = static_cast<size_t>(num_zstd) * sizeof(uint32_t);
    if (num_zstd > 0u) {
        if (!sl.d_zstd_idx.Ensure(num_zstd) || !sl.h_zstd_idx.Ensure(zidx_bytes) ||
            !sl.d_zstd_actual.Ensure(num_pages) || !sl.d_zstd_status.Ensure(num_pages)) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (sl.zstd_lease.d_lit_scratch() == nullptr ||
            max_zstd_exp > sl.zstd_lease.lit_stride() || num_zstd > sl.zstd_leased_pages) {
            sl.zstd_lease.ClearStreamDirty();
            if (!sl.zstd_lease.Acquire(st->device_id, num_zstd, max_zstd_exp, stream)) {
                return TENZZA_CODEC_ERR_DEVICE;
            }
            sl.zstd_leased_pages = num_zstd;
        }
    }

    std::memcpy(sl.h_pages.ptr, pages.data(), pages_bytes);
    if (hipMemcpyAsync(sl.d_pages.ptr, sl.h_pages.ptr, pages_bytes, hipMemcpyHostToDevice,
                       stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    st->dirty = true;

    if (num_portable_pages > 0u) {
        const uint32_t grid = std::min<uint32_t>(num_pages, kMaxGridBlocks);
        TzdbAsyncOuterPortableKernel<<<grid, kOuterPortableThreads, 0, stream>>>(
            sl.d_pages.ptr, num_pages, d_src_buf, sl.d_inner.ptr,
            total_scratch > 0ULL ? sl.d_scratch.ptr : nullptr, st->d_global_err.ptr);
        if (hipGetLastError() != hipSuccess) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
    }

    if (num_zstd > 0u) {
        std::memcpy(sl.h_zstd_idx.ptr, zstd_indices.data(), zidx_bytes);
        if (hipMemcpyAsync(sl.d_zstd_idx.ptr, sl.h_zstd_idx.ptr, zidx_bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (tenzza::runtime::gpu_zstd::LaunchPortableZstdDecompressBatch(
                sl.d_pages.ptr, sl.d_zstd_idx.ptr, num_zstd, d_src_buf, sl.d_inner.ptr,
                sl.zstd_lease, sl.d_zstd_actual.ptr, sl.d_zstd_status.ptr, st->d_global_err.ptr,
                stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
    }

    *out_d_inner_ptr = sl.d_inner.ptr;
    *out_inner_bytes = static_cast<size_t>(dst_cursor);
    return TENZZA_CODEC_OK;
}

// ============================================================================
// Zero-Per-Wave-Sync 3-Slot Async VARCHAR Streaming Enqueuer (skip_hdr=true)
// ============================================================================

void *TzdbVarcharAsync3Begin(uint32_t max_wave_chunks, uint32_t total_segs, hipStream_t stream) {
    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return nullptr;
    auto *st = new TzdbVarcharAsync3State();
    st->stream = stream;
    st->max_wave_chunks = std::max<uint32_t>(16u, max_wave_chunks);
    st->total_segs = total_segs;
    st->outer_ring = TzdbAsyncOuterRingBegin(stream);
    if (!st->outer_ring) {
        delete st;
        return nullptr;
    }
    const size_t meta_n = std::max<size_t>(1u, static_cast<size_t>(total_segs));
    if (!st->d_all_vmeta.Ensure(meta_n) || !st->d_err.Ensure(1u) ||
        hipMemsetAsync(st->d_all_vmeta.ptr, 0, meta_n * sizeof(VarcharBatchMetaOut), stream) !=
            hipSuccess ||
        hipMemsetAsync(st->d_err.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
        (void)hipGetLastError();
        delete st;
        return nullptr;
    }
    for (uint32_t s = 0u; s < kOuterRingSlots; ++s) {
        if (!st->d_jobs[s].Ensure(st->max_wave_chunks) ||
            !st->h_jobs[s].Ensure(static_cast<size_t>(st->max_wave_chunks) *
                                  sizeof(VarcharBatchJob))) {
            delete st;
            return nullptr;
        }
    }
    st->sub_jobs.reserve(st->max_wave_chunks);
    st->const_jobs.reserve(st->max_wave_chunks);
    st->raw_jobs.reserve(st->max_wave_chunks);
    st->fc_jobs.reserve(st->max_wave_chunks);
    st->all_jobs.reserve(st->max_wave_chunks);
    st->seg_is_all_null.assign(total_segs, 0u);
    st->dirty = true;
    return static_cast<void *>(st);
}

void TzdbVarcharAsync3Destroy(void *sess_opaque) {
    if (!sess_opaque) return;
    delete static_cast<TzdbVarcharAsync3State *>(sess_opaque);
}

int32_t TzdbVarcharAsync3EnqueueWave(
    void *sess_opaque, int ring_slot, uint32_t wave_seg_base,
    const ::TzdbVarcharDecodeChunkDesc *chunks, uint32_t num_chunks, const uint8_t *d_src_buf,
    const uint8_t *h_src_buf, size_t src_total_bytes, const uint8_t *seg_bw,
    const uint64_t *seg_packed_off, uint8_t *d_bytes, size_t bytes_cap, uint32_t *d_dict_ends,
    size_t dict_ends_cap, uint8_t *d_packed_base, uint32_t *d_dict_weights,
    ::TzdbVarcharDecodedRgMeta *out_rg_meta, hipStream_t stream) {
    if (!sess_opaque || !chunks || !seg_bw || !seg_packed_off || !out_rg_meta || ring_slot < 0) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    if (num_chunks == 0u) return TENZZA_CODEC_OK;

    auto *st = static_cast<TzdbVarcharAsync3State *>(sess_opaque);
    if (wave_seg_base + num_chunks > st->total_segs) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    st->stream = stream;
    const uint32_t slot = static_cast<uint32_t>(ring_slot) % kOuterRingSlots;

    std::vector<TzdbAsyncOuterChunkReq> outer_reqs(num_chunks);
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        outer_reqs[i] = TzdbAsyncOuterChunkReq{c.src_offset, c.compressed_bytes,
                                               c.uncompressed_bytes, c.outer_codec,
                                               c.validity_mode};
    }

    uint8_t *inner_dev_base = nullptr;
    size_t inner_bytes = 0u;
    std::vector<uint64_t> inner_offsets(num_chunks, 0ULL);
    const int32_t outer_rc = TzdbAsyncOuterRingEnqueue(
        st->outer_ring, ring_slot, outer_reqs.data(), num_chunks, d_src_buf, h_src_buf,
        src_total_bytes, stream, &inner_dev_base, &inner_bytes, inner_offsets.data());
    if (outer_rc != TENZZA_CODEC_OK) return outer_rc;
    (void)inner_bytes;

    uint64_t total_bytes = 0ULL;
    uint64_t total_dict_entries = 0ULL;
    uint64_t total_rows = 0ULL;

    st->sub_jobs.clear();
    st->const_jobs.clear();
    st->raw_jobs.clear();
    st->fc_jobs.clear();
    uint32_t sub_row_tiles = 0u;
    uint32_t sub_byte_tiles = 0u;
    uint32_t const_row_tiles = 0u;
    uint32_t raw_row_tiles = 0u;
    uint32_t fc_row_tiles = 0u;
    uint32_t fc_group_tiles = 0u;

    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        const uint8_t bw = seg_bw[i];
        const uint64_t p_off = seg_packed_off[i];
        if ((p_off & 3ULL) != 0ULL) return TENZZA_CODEC_ERR_INVALID_ARG;

        ::TzdbVarcharDecodedRgMeta &meta = out_rg_meta[i];
        std::memset(&meta, 0, sizeof(meta));
        meta.row_start = c.row_start;
        meta.row_count = c.row_count;
        meta.bytes_off = total_bytes;
        meta.dict_ends_off = total_dict_entries;
        meta.codes_off = total_rows;
        meta.empty_code = TZDB_NO_EMPTY_CODE;

        const uint32_t bp_flags = 0x200u | (static_cast<uint32_t>(bw) << 16u);
        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            st->seg_is_all_null[wave_seg_base + i] = 1u;
            meta.dict_entries = 1u;
            meta.has_null = (c.row_count > 0u) ? 1u : 0u;
            meta.bytes_len = 0u;
            meta.bit_width = 0u;

            VarcharBatchJob job{};
            job.in_off = 0ULL;
            job.bytes_off = meta.bytes_off;
            job.dict_ends_off = meta.dict_ends_off;
            job.codes_off = p_off >> 2u;
            job.row_count = c.row_count;
            job.in_len = 0u;
            job.dict_entries = 1u;
            job.bytes_len = 0u;
            job.orig_idx = i;
            job.flags = static_cast<uint32_t>(TZDB_VAL_ALL_NULL) | bp_flags;
            const uint32_t rtiles =
                (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows) : 1u;
            const_row_tiles += rtiles;
            job.row_tile_end = const_row_tiles;
            st->const_jobs.push_back(job);

            total_dict_entries += 1ULL;
            total_rows += c.row_count;
            continue;
        }

        uint32_t fc_ng = 0u;
        if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            meta.dict_entries = c.dict_entries;
            meta.bytes_len = c.total_dict_bytes;
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            meta.dict_entries = 2u;
            meta.bytes_len = c.total_dict_bytes;
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
            meta.dict_entries = c.row_count + 1u;
            meta.bytes_len = c.total_dict_bytes;
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
            meta.dict_entries = c.dict_entries;
            meta.bytes_len = c.total_dict_bytes;
            fc_ng = (c.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
        } else {
            return TENZZA_CODEC_ERR_UNSUPPORTED;
        }

        const uint64_t max_allowed_entries =
            (bw == 0u) ? 1ULL : ((bw >= 32u) ? (1ULL << 32u) : (1ULL << bw));
        if (static_cast<uint64_t>(meta.dict_entries) > max_allowed_entries) {
            return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        }

        VarcharBatchJob job{};
        job.in_off = inner_offsets[i];
        job.bytes_off = meta.bytes_off;
        job.dict_ends_off = meta.dict_ends_off;
        job.codes_off = p_off >> 2u;
        job.row_count = c.row_count;
        job.in_len = c.uncompressed_bytes;
        job.dict_entries = meta.dict_entries;
        job.bytes_len = meta.bytes_len;
        job.orig_idx = i;
        job.flags = static_cast<uint32_t>(c.validity_mode) | 0x100u | bp_flags;

        if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            const uint32_t rtiles = (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;
            const uint32_t btiles =
                (meta.bytes_len > 0u) ? ((meta.bytes_len + kCopyTileBytes - 1u) / kCopyTileBytes)
                                      : 0u;
            sub_row_tiles += rtiles;
            sub_byte_tiles += btiles;
            job.row_tile_end = sub_row_tiles;
            job.byte_tile_end = sub_byte_tiles;
            job.entry_tile_end = 0u;
            st->sub_jobs.push_back(job);
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            const uint32_t rtiles =
                (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows) : 1u;
            const_row_tiles += rtiles;
            job.row_tile_end = const_row_tiles;
            st->const_jobs.push_back(job);
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
            const uint32_t rtiles =
                (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows) : 1u;
            raw_row_tiles += rtiles;
            job.row_tile_end = raw_row_tiles;
            st->raw_jobs.push_back(job);
        } else {
            const uint32_t rtiles = (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;
            const uint32_t gtiles =
                (fc_ng > 0u) ? ((fc_ng + kBlockThreads - 1u) / kBlockThreads) : 1u;
            fc_row_tiles += rtiles;
            fc_group_tiles += gtiles;
            job.row_tile_end = fc_row_tiles;
            job.group_tile_end = fc_group_tiles;
            st->fc_jobs.push_back(job);
        }

        total_bytes = tzdb_align_up_u64(total_bytes + meta.bytes_len, 16u);
        total_dict_entries += meta.dict_entries;
        total_rows += c.row_count;
    }

    if (total_bytes > bytes_cap || total_dict_entries > dict_ends_cap) {
        return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
    }

    st->all_jobs.clear();
    auto append_grp = [&](const std::vector<VarcharBatchJob> &g) -> uint32_t {
        const uint32_t off = static_cast<uint32_t>(st->all_jobs.size());
        st->all_jobs.insert(st->all_jobs.end(), g.begin(), g.end());
        return off;
    };
    const uint32_t off_sub = append_grp(st->sub_jobs);
    const uint32_t off_const = append_grp(st->const_jobs);
    const uint32_t off_raw = append_grp(st->raw_jobs);
    const uint32_t off_fc = append_grp(st->fc_jobs);

    if (!st->all_jobs.empty()) {
        const size_t n_jobs = st->all_jobs.size();
        const size_t jobs_bytes = n_jobs * sizeof(VarcharBatchJob);
        if (!st->d_jobs[slot].Ensure(n_jobs) || !st->h_jobs[slot].Ensure(jobs_bytes)) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        std::memcpy(st->h_jobs[slot].ptr, st->all_jobs.data(), jobs_bytes);
        if (hipMemcpyAsync(st->d_jobs[slot].ptr, st->h_jobs[slot].ptr, jobs_bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
    }
    st->dirty = true;

    auto *d_packed_u32 = reinterpret_cast<uint32_t *>(d_packed_base);
    return LaunchVarcharAsyncWaveKernels(
        st->d_jobs[slot].ptr, off_sub, static_cast<uint32_t>(st->sub_jobs.size()), sub_byte_tiles,
        sub_row_tiles, off_const, static_cast<uint32_t>(st->const_jobs.size()), const_row_tiles,
        off_raw, static_cast<uint32_t>(st->raw_jobs.size()), raw_row_tiles, off_fc,
        static_cast<uint32_t>(st->fc_jobs.size()), fc_group_tiles, fc_row_tiles, inner_dev_base,
        d_bytes, d_dict_ends, d_packed_u32, d_dict_weights,
        st->d_all_vmeta.ptr + static_cast<size_t>(wave_seg_base), st->d_err.ptr, stream);
}

int32_t TzdbVarcharAsync3FinishAndSync(void *sess_opaque, uint32_t total_segs,
                                       ::TzdbVarcharDecodedRgMeta *out_rg_meta,
                                       bool *out_need_hdr_fallback, hipStream_t stream) {
    if (out_need_hdr_fallback) *out_need_hdr_fallback = false;
    if (!sess_opaque || !out_rg_meta) return TENZZA_CODEC_ERR_INVALID_ARG;
    auto *st = static_cast<TzdbVarcharAsync3State *>(sess_opaque);
    if (total_segs != st->total_segs) return TENZZA_CODEC_ERR_INVALID_ARG;

    std::vector<VarcharBatchMetaOut> h_vmeta(total_segs);
    uint32_t h_vmeta_err = 0u;
    int32_t h_outer_err = TENZZA_CODEC_OK;
    int32_t *d_outer_err = TzdbAsyncOuterRingErrDevPtr(st->outer_ring);

    if ((total_segs > 0u &&
         hipMemcpyAsync(h_vmeta.data(), st->d_all_vmeta.ptr,
                        static_cast<size_t>(total_segs) * sizeof(VarcharBatchMetaOut),
                        hipMemcpyDeviceToHost, stream) != hipSuccess) ||
        hipMemcpyAsync(&h_vmeta_err, st->d_err.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        (d_outer_err != nullptr &&
         hipMemcpyAsync(&h_outer_err, d_outer_err, sizeof(int32_t), hipMemcpyDeviceToHost,
                        stream) != hipSuccess) ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }

    st->dirty = false;
    TzdbAsyncOuterRingMarkSynced(st->outer_ring);

    if (h_outer_err != TENZZA_CODEC_OK) return h_outer_err;
    if ((h_vmeta_err & 1u) != 0u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    if ((h_vmeta_err & 2u) != 0u) {
        if (out_need_hdr_fallback) *out_need_hdr_fallback = true;
        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }

    for (uint32_t i = 0u; i < total_segs; ++i) {
        if (st->seg_is_all_null[i] != 0u) continue;
        out_rg_meta[i].empty_code = h_vmeta[i].empty_code;
        out_rg_meta[i].has_null = static_cast<uint8_t>(h_vmeta[i].has_null);
        out_rg_meta[i].bit_width = h_vmeta[i].bit_width;
    }
    return TENZZA_CODEC_OK;
}

} // namespace tenzza::storage::internal
