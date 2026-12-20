// SPDX-License-Identifier: Apache-2.0
// Portable batched GPU outer block decompression (NONE, SNAPPY, LZ4_RAW, RANS_32, LZ4_RANS,
// in-tree ZSTD, and optional runtime-bound nvCOMP ZSTD / GZIP) + capability probe.
// Pure native GPU, DuckDB, or vendor-specific headers; wave32/wave64 safe.

#include "runtime/gpu_codec_internal.hpp"

#include <dlfcn.h>

namespace tenzza::runtime::codec {

CodecWorkspacePool &CodecWorkspacePool::Instance() {
    // Immortal singleton so process exit never races with GPU runtime teardown.
    static CodecWorkspacePool *inst = new CodecWorkspacePool();
    return *inst;
}

namespace {

// ============================================================================
// Optional Runtime nvCOMP Binding (ZSTD & GZIP, v3/v4 Low-Level Batched C ABI)
// ============================================================================

using NvcompGetTempSizeFn = int (*)(size_t num_chunks, size_t max_uncompressed_chunk_bytes,
                                    size_t *temp_bytes);
using NvcompDecompressAsyncFn = int (*)(const void *const *device_compressed_ptrs,
                                        const size_t *device_compressed_bytes,
                                        const size_t *device_uncompressed_bytes,
                                        size_t *device_actual_uncompressed_bytes,
                                        size_t batch_size, void *device_temp_ptr,
                                        size_t temp_bytes,
                                        void *const *device_uncompressed_ptrs,
                                        int *device_statuses, hipStream_t stream);

struct NvcompDispatch {
    void *handle = nullptr;
    NvcompGetTempSizeFn zstd_get_temp = nullptr;
    NvcompDecompressAsyncFn zstd_decompress = nullptr;
    NvcompGetTempSizeFn gzip_get_temp = nullptr;
    NvcompDecompressAsyncFn gzip_decompress = nullptr;
    bool has_zstd = false;
    bool has_gzip = false;

    NvcompDispatch() {
#if !defined(TENZZA_GPU_BACKEND_ROCM)
        static const char *const kLibNames[] = {
            "libnvcomp.so",
            "libnvcomp.so.4",
            "libnvcomp.so.3",
        };
        for (const char *name : kLibNames) {
            void *h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (!h) {
                continue;
            }
            // Reject v5+ libraries whose batched C API changed to pass options structs by value.
            if (dlsym(h, "nvcompBatchedZstdDecompressGetTempSizeAsync") != nullptr ||
                dlsym(h, "nvcompBatchedGzipDecompressGetTempSizeAsync") != nullptr) {
                (void)dlclose(h);
                continue;
            }
            auto z_tmp = reinterpret_cast<NvcompGetTempSizeFn>(
                dlsym(h, "nvcompBatchedZstdDecompressGetTempSize"));
            auto z_dec = reinterpret_cast<NvcompDecompressAsyncFn>(
                dlsym(h, "nvcompBatchedZstdDecompressAsync"));
            auto g_tmp = reinterpret_cast<NvcompGetTempSizeFn>(
                dlsym(h, "nvcompBatchedGzipDecompressGetTempSize"));
            auto g_dec = reinterpret_cast<NvcompDecompressAsyncFn>(
                dlsym(h, "nvcompBatchedGzipDecompressAsync"));
            const bool z_ok = (z_tmp != nullptr && z_dec != nullptr);
            const bool g_ok = (g_tmp != nullptr && g_dec != nullptr);
            if (z_ok || g_ok) {
                handle = h;
                if (z_ok) {
                    zstd_get_temp = z_tmp;
                    zstd_decompress = z_dec;
                    has_zstd = true;
                }
                if (g_ok) {
                    gzip_get_temp = g_tmp;
                    gzip_decompress = g_dec;
                    has_gzip = true;
                }
                break;
            }
            (void)dlclose(h);
        }
#else
        // Optional ROCm hipCOMP-core dynamic binding (ZSTD) when installed on host.
        static const char *const kHipCompNames[] = {
            "libhipcomp.so",
            "libhipcomp.so.4",
            "libhipcomp.so.3",
            "libhipcomp_core.so",
        };
        for (const char *name : kHipCompNames) {
            void *h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (!h) {
                continue;
            }
            if (dlsym(h, "hipcompBatchedZstdDecompressGetTempSizeAsync") != nullptr) {
                (void)dlclose(h);
                continue;
            }
            auto z_tmp = reinterpret_cast<NvcompGetTempSizeFn>(
                dlsym(h, "hipcompBatchedZstdDecompressGetTempSize"));
            auto z_dec = reinterpret_cast<NvcompDecompressAsyncFn>(
                dlsym(h, "hipcompBatchedZstdDecompressAsync"));
            if (z_tmp != nullptr && z_dec != nullptr) {
                handle = h;
                zstd_get_temp = z_tmp;
                zstd_decompress = z_dec;
                has_zstd = true;
                break;
            }
            (void)dlclose(h);
        }
#endif
    }

    static const NvcompDispatch &Instance() {
        // Immortal singleton avoids teardown ordering hazards with dynamic libraries.
        static const NvcompDispatch *inst = new NvcompDispatch();
        return *inst;
    }
};

// ============================================================================
// Portable Batched GPU Block Decompression Kernel (NONE, SNAPPY, LZ4_RAW)
// ============================================================================
// One thread block (`kCodecBlockThreads` = 64) per page in a grid-stride loop.
// All `__syncthreads()` barriers are textually uniform across the entire block
// (100% wave32/wave64 safe, zero spin-locks, strict per-tag bounds verification).

__device__ __forceinline__ void ExecuteCoopCmd(uint32_t cmd, uint32_t tid, uint32_t block_threads,
                                               const uint8_t *src, uint8_t *dst, uint32_t s_off,
                                               uint32_t d_off, uint32_t len, uint8_t fill_byte) {
    if (cmd == kCmdCopyLit) {
        for (uint32_t k = tid; k < len; k += block_threads) {
            dst[d_off + k] = src[s_off + k];
        }
    } else if (cmd == kCmdCopyNonOverlap) {
        for (uint32_t k = tid; k < len; k += block_threads) {
            dst[d_off + k] = dst[s_off + k];
        }
    } else if (cmd == kCmdFillByte) {
        for (uint32_t k = tid; k < len; k += block_threads) {
            dst[d_off + k] = fill_byte;
        }
    }
}

__device__ void DecodeNonePage(uint32_t page_idx, uint32_t tid, uint32_t block_threads,
                               const uint8_t *src, uint32_t src_end, uint8_t *dst,
                               uint32_t dst_end, uint32_t *out_actual, int32_t *out_status,
                               int32_t *d_global_err) {
    if (src_end != dst_end) {
        if (tid == 0u) {
            const int32_t st = (src_end > dst_end) ? TENZZA_CODEC_ERR_OUTPUT_OVERFLOW
                                                   : TENZZA_CODEC_ERR_CORRUPT_INPUT;
            RecordPageResult(page_idx, st, 0u, out_actual, out_status, d_global_err);
        }
        return;
    }
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
    if (src_end >= 16u && ((src_addr | dst_addr) & 3u) == 0u) {
        const uint32_t words = src_end >> 2;
        const uint32_t *src32 = reinterpret_cast<const uint32_t *>(src);
        uint32_t *dst32 = reinterpret_cast<uint32_t *>(dst);
        for (uint32_t w = tid; w < words; w += block_threads) {
            dst32[w] = src32[w];
        }
        const uint32_t tail_start = words << 2;
        for (uint32_t k = tail_start + tid; k < src_end; k += block_threads) {
            dst[k] = src[k];
        }
    } else {
        for (uint32_t k = tid; k < src_end; k += block_threads) {
            dst[k] = src[k];
        }
    }
    if (tid == 0u) {
        RecordPageResult(page_idx, TENZZA_CODEC_OK, src_end, out_actual, out_status, d_global_err);
    }
}

__device__ void DecodeSnappyPage(uint32_t page_idx, uint32_t tid, uint32_t block_threads,
                                 const uint8_t *src, uint32_t src_end, uint8_t *dst,
                                 uint32_t dst_end, uint32_t *out_actual, int32_t *out_status,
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
                    if (!varint_ok) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    } else if (declared_len > dst_end) {
                        status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                    } else if (declared_len < dst_end) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                }
            }

            while (status == TENZZA_CODEC_OK && src_pos < src_end) {
                const uint8_t tag = src[src_pos++];
                const uint32_t tag_type = static_cast<uint32_t>(tag & 0x03u);

                if (tag_type == 0u) {
                    // Literal tag: length 1..60 inline, 60..63 -> 1..4 LE length bytes + 1.
                    const uint32_t len_code = static_cast<uint32_t>(tag >> 2);
                    uint64_t lit_len64 = 0u;
                    if (len_code < 60u) {
                        lit_len64 = static_cast<uint64_t>(len_code) + 1u;
                    } else {
                        const uint32_t extra_bytes = len_code - 59u;
                        if (extra_bytes > src_end - src_pos) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        for (uint32_t b = 0u; b < extra_bytes; ++b) {
                            lit_len64 |= static_cast<uint64_t>(src[src_pos++]) << (b * 8u);
                        }
                        lit_len64 += 1u;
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
                        copy_len = ((static_cast<uint32_t>(tag) >> 2) & 0x07u) + 4u;
                        offset = (static_cast<uint32_t>(tag & 0xE0u) << 3) |
                                 static_cast<uint32_t>(src[src_pos++]);
                    } else if (tag_type == 2u) {
                        if (src_end - src_pos < 2u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        copy_len = (static_cast<uint32_t>(tag) >> 2) + 1u;
                        offset = static_cast<uint32_t>(src[src_pos]) |
                                 (static_cast<uint32_t>(src[src_pos + 1u]) << 8);
                        src_pos += 2u;
                    } else {
                        if (src_end - src_pos < 4u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        copy_len = (static_cast<uint32_t>(tag) >> 2) + 1u;
                        offset = static_cast<uint32_t>(src[src_pos]) |
                                 (static_cast<uint32_t>(src[src_pos + 1u]) << 8) |
                                 (static_cast<uint32_t>(src[src_pos + 2u]) << 16) |
                                 (static_cast<uint32_t>(src[src_pos + 3u]) << 24);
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
                RecordPageResult(page_idx, status, dst_pos, out_actual, out_status, d_global_err);
                s_cmd = kCmdDone;
            }
        }

        __syncthreads();
        const uint32_t cmd = s_cmd;
        if (cmd == kCmdDone) {
            break;
        }
        ExecuteCoopCmd(cmd, tid, block_threads, src, dst, s_src_off, s_dst_off, s_len, s_fill);
        __syncthreads();
    }
}

struct RansDecodeSmem {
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
                                    uint32_t &s_len, uint8_t &s_fill, int32_t &s_status,
                                    uint32_t &s_actual) {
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
                    if (src_pos >= src_end) {
                        break;
                    }
                    saved_token = src[src_pos++];
                    uint64_t lit_len64 = static_cast<uint64_t>(saved_token >> 4);
                    if (lit_len64 == 15u) {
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
                            if (extra != 255u) {
                                break;
                            }
                        }
                        if (status != TENZZA_CODEC_OK) {
                            break;
                        }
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

                // Match phase for current sequence; LZ4 raw block's final sequence has no match.
                pending_match = false;
                if (src_pos == src_end) {
                    break;
                }
                if (src_end - src_pos < 2u) {
                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    break;
                }
                const uint32_t offset = static_cast<uint32_t>(src[src_pos]) |
                                        (static_cast<uint32_t>(src[src_pos + 1u]) << 8);
                src_pos += 2u;
                if (offset == 0u || offset > dst_pos) {
                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    break;
                }

                const uint32_t match_nibble = static_cast<uint32_t>(saved_token & 0x0Fu);
                uint64_t match_len64 = static_cast<uint64_t>(match_nibble) + 4u;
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
                        if (extra != 255u) {
                            break;
                        }
                    }
                    if (status != TENZZA_CODEC_OK) {
                        break;
                    }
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
                s_actual = (status == TENZZA_CODEC_OK) ? dst_pos : 0u;
                s_cmd = kCmdDone;
            }
        }

        __syncthreads();
        const uint32_t cmd = s_cmd;
        if (cmd == kCmdDone) {
            break;
        }
        ExecuteCoopCmd(cmd, tid, block_threads, src, dst, s_src_off, s_dst_off, s_len, s_fill);
        __syncthreads();
    }
    return s_status;
}

__device__ void DecodeLz4RawPage(uint32_t page_idx, uint32_t tid, uint32_t block_threads,
                                 const uint8_t *src, uint32_t src_end, uint8_t *dst,
                                 uint32_t dst_end, uint32_t *out_actual, int32_t *out_status,
                                 int32_t *d_global_err, uint32_t &s_cmd, uint32_t &s_src_off,
                                 uint32_t &s_dst_off, uint32_t &s_len, uint8_t &s_fill,
                                 int32_t &s_status, uint32_t &s_actual) {
    const int32_t st = DecodeLz4RawCore(tid, block_threads, src, src_end, dst, dst_end, s_cmd,
                                        s_src_off, s_dst_off, s_len, s_fill, s_status, s_actual);
    if (tid == 0u) {
        RecordPageResult(page_idx, st, s_actual, out_actual, out_status, d_global_err);
    }
}

__device__ int32_t DecodeRans32Core(uint32_t tid, uint32_t block_threads, const uint8_t *src,
                                    uint32_t src_end, uint8_t *dst, uint32_t dst_end,
                                    RansDecodeSmem &sm) {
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
            const uint32_t raw_size = DevReadU32Le(src);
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
    if (sm.status != TENZZA_CODEC_OK) {
        return sm.status;
    }

    for (uint32_t s = tid; s < 256u; s += block_threads) {
        sm.freq[s] = DevReadU16Le(src + 4u + (s << 1u));
    }
    if (tid < kRansLanes) {
        sm.final_state[tid] = DevReadU32Le(src + 516u + (tid << 2u));
        sm.lane_off[tid] = DevReadU32Le(src + 644u + (tid << 2u));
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
    if (sm.status != TENZZA_CODEC_OK) {
        return sm.status;
    }

    // Load-balanced parallel sym_lut[0..4095] construction (exact for any distribution).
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

    // 32-lane interleaved parallel decode (100% identical on CUDA wave32 & ROCm wave64).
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
                const uint32_t w = static_cast<uint32_t>(DevReadU16Le(words_base + (wpos << 1u)));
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

__device__ void DecodeRans32Page(uint32_t page_idx, uint32_t tid, uint32_t block_threads,
                                 const uint8_t *src, uint32_t src_end, uint8_t *dst,
                                 uint32_t dst_end, uint32_t *out_actual, int32_t *out_status,
                                 int32_t *d_global_err, RansDecodeSmem &sm) {
    const int32_t st = DecodeRans32Core(tid, block_threads, src, src_end, dst, dst_end, sm);
    if (tid == 0u) {
        RecordPageResult(page_idx, st, (st == TENZZA_CODEC_OK) ? dst_end : 0u, out_actual, out_status,
                         d_global_err);
    }
}

__device__ void DecodeLz4RansPage(uint32_t page_idx, uint32_t tid, uint32_t block_threads,
                                  const uint8_t *src, uint32_t src_end, uint8_t *dst,
                                  uint32_t dst_end, uint8_t *scratch, uint32_t scratch_cap,
                                  uint32_t *out_actual, int32_t *out_status, int32_t *d_global_err,
                                  RansDecodeSmem &sm, uint32_t &s_cmd, uint32_t &s_src_off,
                                  uint32_t &s_dst_off, uint32_t &s_len, uint8_t &s_fill,
                                  int32_t &s_status, uint32_t &s_actual) {
    if (dst_end == 0u) {
        if (tid == 0u) {
            const int32_t st = (src_end == 0u) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
            RecordPageResult(page_idx, st, 0u, out_actual, out_status, d_global_err);
        }
        return;
    }

    if (tid == 0u) {
        if (src_end < kRansHeaderBytes || scratch == nullptr) {
            sm.status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
            sm.aux_u32 = 0u;
        } else {
            const uint32_t rans_raw = DevReadU32Le(src);
            if (rans_raw < 4u) {
                sm.status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                sm.aux_u32 = 0u;
            } else if (rans_raw > scratch_cap) {
                sm.status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                sm.aux_u32 = 0u;
            } else {
                sm.status = TENZZA_CODEC_OK;
                sm.aux_u32 = rans_raw;
            }
        }
    }
    __syncthreads();
    if (sm.status != TENZZA_CODEC_OK) {
        if (tid == 0u) {
            RecordPageResult(page_idx, sm.status, 0u, out_actual, out_status, d_global_err);
        }
        return;
    }

    const uint32_t rans_raw = sm.aux_u32;
    const int32_t st1 = DecodeRans32Core(tid, block_threads, src, src_end, scratch, rans_raw, sm);
    if (st1 != TENZZA_CODEC_OK) {
        if (tid == 0u) {
            RecordPageResult(page_idx, st1, 0u, out_actual, out_status, d_global_err);
        }
        return;
    }

    if (tid == 0u) {
        const uint32_t lz4_len = DevReadU32Le(scratch);
        if (lz4_len != rans_raw - 4u) {
            sm.status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
            sm.aux_u32 = 0u;
        } else {
            sm.status = TENZZA_CODEC_OK;
            sm.aux_u32 = lz4_len;
        }
    }
    __syncthreads();
    if (sm.status != TENZZA_CODEC_OK) {
        if (tid == 0u) {
            RecordPageResult(page_idx, sm.status, 0u, out_actual, out_status, d_global_err);
        }
        return;
    }

    const uint32_t lz4_len = sm.aux_u32;
    const int32_t st2 = DecodeLz4RawCore(tid, block_threads, scratch + 4u, lz4_len, dst, dst_end,
                                         s_cmd, s_src_off, s_dst_off, s_len, s_fill, s_status,
                                         s_actual);
    if (tid == 0u) {
        RecordPageResult(page_idx, st2, s_actual, out_actual, out_status, d_global_err);
    }
}

__global__ void DecompressBatchPortableKernel(const DevicePageDesc *pages, uint32_t num_pages,
                                              const uint8_t *src_base, uint8_t *dst_base,
                                              uint8_t *scratch_base, uint32_t *out_actual,
                                              int32_t *out_status, int32_t *d_global_err) {
    __shared__ uint32_t s_cmd;
    __shared__ uint32_t s_src_off;
    __shared__ uint32_t s_dst_off;
    __shared__ uint32_t s_len;
    __shared__ uint8_t s_fill;
    __shared__ int32_t s_status;
    __shared__ uint32_t s_actual;
    __shared__ RansDecodeSmem s_rans;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t block_threads = static_cast<uint32_t>(blockDim.x);

    for (uint32_t page_idx = static_cast<uint32_t>(blockIdx.x); page_idx < num_pages;
         page_idx += static_cast<uint32_t>(gridDim.x)) {
        const DevicePageDesc desc = pages[page_idx];
        if ((desc.flags & kDevPageSkipPortable) != 0u) {
            __syncthreads();
            continue;
        }
        const uint8_t *src = src_base ? (src_base + desc.src_offset) : nullptr;
        uint8_t *dst = dst_base ? (dst_base + desc.dst_offset) : nullptr;
        uint8_t *scratch =
            (scratch_base && desc.scratch_cap > 0u) ? (scratch_base + desc.scratch_offset) : nullptr;

        if (desc.codec == TENZZA_CODEC_NONE) {
            DecodeNonePage(page_idx, tid, block_threads, src, desc.compressed_bytes, dst,
                           desc.expected_uncompressed_bytes, out_actual, out_status, d_global_err);
        } else if (desc.codec == TENZZA_CODEC_SNAPPY) {
            DecodeSnappyPage(page_idx, tid, block_threads, src, desc.compressed_bytes, dst,
                             desc.expected_uncompressed_bytes, out_actual, out_status, d_global_err,
                             s_cmd, s_src_off, s_dst_off, s_len, s_fill);
        } else if (desc.codec == TENZZA_CODEC_LZ4_RAW) {
            DecodeLz4RawPage(page_idx, tid, block_threads, src, desc.compressed_bytes, dst,
                             desc.expected_uncompressed_bytes, out_actual, out_status, d_global_err,
                             s_cmd, s_src_off, s_dst_off, s_len, s_fill, s_status, s_actual);
        } else if (desc.codec == TENZZA_CODEC_RANS_32) {
            DecodeRans32Page(page_idx, tid, block_threads, src, desc.compressed_bytes, dst,
                             desc.expected_uncompressed_bytes, out_actual, out_status, d_global_err,
                             s_rans);
        } else if (desc.codec == TENZZA_CODEC_LZ4_RANS) {
            DecodeLz4RansPage(page_idx, tid, block_threads, src, desc.compressed_bytes, dst,
                              desc.expected_uncompressed_bytes, scratch, desc.scratch_cap,
                              out_actual, out_status, d_global_err, s_rans, s_cmd, s_src_off,
                              s_dst_off, s_len, s_fill, s_status, s_actual);
        } else {
            if (tid == 0u) {
                RecordPageResult(page_idx, TENZZA_CODEC_ERR_UNSUPPORTED, 0u, out_actual, out_status,
                                 d_global_err);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Optional nvCOMP Batched Execution Helper (ZSTD / GZIP)
// ============================================================================

struct NvcompSubBatchResult {
    bool ok = false;
    int32_t device_err = TENZZA_CODEC_OK;
};

NvcompSubBatchResult RunNvcompSubBatch(NvcompGetTempSizeFn get_temp_fn,
                                       NvcompDecompressAsyncFn decompress_fn,
                                       const std::vector<uint32_t> &indices,
                                       const DevicePageDesc *dev_pages, const uint8_t *d_src_base,
                                       uint8_t *d_dst_base, hipStream_t stream,
                                       uint32_t *h_actual_all, int32_t *h_status_all) {
    NvcompSubBatchResult res{};
    if (indices.empty()) {
        res.ok = true;
        return res;
    }

    const size_t n = indices.size();
    std::vector<const void *> h_comp_ptrs(n, nullptr);
    std::vector<size_t> h_comp_bytes(n, 0u);
    std::vector<size_t> h_uncomp_cap(n, 0u);
    std::vector<void *> h_uncomp_ptrs(n, nullptr);
    size_t max_chunk = 0u;

    for (size_t j = 0u; j < n; ++j) {
        const DevicePageDesc &p = dev_pages[indices[j]];
        h_comp_ptrs[j] = d_src_base ? static_cast<const void *>(d_src_base + p.src_offset) : nullptr;
        h_comp_bytes[j] = static_cast<size_t>(p.compressed_bytes);
        h_uncomp_cap[j] = static_cast<size_t>(p.expected_uncompressed_bytes);
        h_uncomp_ptrs[j] = d_dst_base ? static_cast<void *>(d_dst_base + p.dst_offset) : nullptr;
        if (h_uncomp_cap[j] > max_chunk) {
            max_chunk = h_uncomp_cap[j];
        }
    }

    size_t temp_bytes = 0u;
    if (get_temp_fn(n, max_chunk, &temp_bytes) != 0) {
        for (uint32_t idx : indices) {
            h_actual_all[idx] = 0u;
            h_status_all[idx] = TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        res.ok = true;
        return res;
    }

    const void **d_comp_ptrs = nullptr;
    size_t *d_comp_bytes = nullptr;
    size_t *d_uncomp_cap = nullptr;
    size_t *d_actual_bytes = nullptr;
    void **d_uncomp_ptrs = nullptr;
    int *d_statuses = nullptr;
    void *d_temp = nullptr;

    auto cleanup = [&]() {
        if (d_temp) (void)hipFree(d_temp);
        if (d_statuses) (void)hipFree(d_statuses);
        if (d_uncomp_ptrs) (void)hipFree(d_uncomp_ptrs);
        if (d_actual_bytes) (void)hipFree(d_actual_bytes);
        if (d_uncomp_cap) (void)hipFree(d_uncomp_cap);
        if (d_comp_bytes) (void)hipFree(d_comp_bytes);
        if (d_comp_ptrs) (void)hipFree(d_comp_ptrs);
    };

    if (hipMalloc(&d_comp_ptrs, n * sizeof(const void *)) != hipSuccess ||
        hipMalloc(&d_comp_bytes, n * sizeof(size_t)) != hipSuccess ||
        hipMalloc(&d_uncomp_cap, n * sizeof(size_t)) != hipSuccess ||
        hipMalloc(&d_actual_bytes, n * sizeof(size_t)) != hipSuccess ||
        hipMalloc(&d_uncomp_ptrs, n * sizeof(void *)) != hipSuccess ||
        hipMalloc(&d_statuses, n * sizeof(int)) != hipSuccess ||
        (temp_bytes > 0u && hipMalloc(&d_temp, temp_bytes) != hipSuccess)) {
        (void)hipGetLastError();
        cleanup();
        res.device_err = TENZZA_CODEC_ERR_DEVICE;
        return res;
    }

    if (hipMemcpyAsync(d_comp_ptrs, h_comp_ptrs.data(), n * sizeof(const void *),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_comp_bytes, h_comp_bytes.data(), n * sizeof(size_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_uncomp_cap, h_uncomp_cap.data(), n * sizeof(size_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_uncomp_ptrs, h_uncomp_ptrs.data(), n * sizeof(void *),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        (void)hipGetLastError();
        cleanup();
        res.device_err = TENZZA_CODEC_ERR_DEVICE;
        return res;
    }

    const int nv_rc =
        decompress_fn(d_comp_ptrs, d_comp_bytes, d_uncomp_cap, d_actual_bytes, n, d_temp,
                      temp_bytes, d_uncomp_ptrs, d_statuses, stream);
    if (nv_rc != 0) {
        (void)hipStreamSynchronize(stream);
        (void)hipGetLastError();
        cleanup();
        for (uint32_t idx : indices) {
            h_actual_all[idx] = 0u;
            h_status_all[idx] = TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        res.ok = true;
        return res;
    }

    std::vector<size_t> h_actual_sub(n, 0u);
    std::vector<int> h_status_sub(n, 0);
    if (hipMemcpyAsync(h_actual_sub.data(), d_actual_bytes, n * sizeof(size_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_status_sub.data(), d_statuses, n * sizeof(int), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        (void)hipGetLastError();
        cleanup();
        res.device_err = TENZZA_CODEC_ERR_DEVICE;
        return res;
    }

    cleanup();

    for (size_t j = 0u; j < n; ++j) {
        const uint32_t idx = indices[j];
        const uint32_t exp_bytes = dev_pages[idx].expected_uncompressed_bytes;
        if (h_status_sub[j] != 0) {
            h_actual_all[idx] = 0u;
            h_status_all[idx] = (h_actual_sub[j] > static_cast<size_t>(exp_bytes))
                                    ? TENZZA_CODEC_ERR_OUTPUT_OVERFLOW
                                    : TENZZA_CODEC_ERR_CORRUPT_INPUT;
        } else if (h_actual_sub[j] != static_cast<size_t>(exp_bytes)) {
            h_actual_all[idx] = 0u;
            h_status_all[idx] = (h_actual_sub[j] > static_cast<size_t>(exp_bytes))
                                    ? TENZZA_CODEC_ERR_OUTPUT_OVERFLOW
                                    : TENZZA_CODEC_ERR_CORRUPT_INPUT;
        } else {
            h_actual_all[idx] = exp_bytes;
            h_status_all[idx] = TENZZA_CODEC_OK;
        }
    }
    res.ok = true;
    return res;
}

} // namespace
} // namespace tenzza::runtime::codec

extern "C" uint32_t tenzza_codec_probe(void) {
    using namespace tenzza::runtime::codec;
    int dev = 0;
    if (!EnsureActiveDevice(&dev)) {
        return static_cast<uint32_t>(TENZZA_CODEC_CAP_NONE);
    }
    // In-tree portable GPU kernels cover SNAPPY, LZ4_RAW, ZSTD, RANS_32, LZ4_RANS
    // across both NVIDIA CUDA and AMD ROCm HIP with zero external dependencies.
    uint32_t caps = static_cast<uint32_t>(TENZZA_CODEC_CAP_SNAPPY) |
                    static_cast<uint32_t>(TENZZA_CODEC_CAP_LZ4_RAW) |
                    static_cast<uint32_t>(TENZZA_CODEC_CAP_ZSTD) |
                    static_cast<uint32_t>(TENZZA_CODEC_CAP_RANS_32) |
                    static_cast<uint32_t>(TENZZA_CODEC_CAP_LZ4_RANS) |
                    static_cast<uint32_t>(TENZZA_CODEC_CAP_COMPRESS);
    const auto &nvcomp = NvcompDispatch::Instance();
    if (nvcomp.has_gzip) {
        caps |= static_cast<uint32_t>(TENZZA_CODEC_CAP_GZIP);
    }
    return caps;
}

extern "C" int32_t tenzza_codec_decompress_batch(const TenzzaCodecPageDesc *pages,
                                                uint32_t num_pages, const uint8_t *src_buf,
                                                size_t src_total_bytes, uint8_t *dst_buf,
                                                size_t dst_total_bytes, uint32_t io_flags,
                                                void *stream_opaque, uint32_t *out_actual_bytes,
                                                int32_t *out_page_status) {
    using namespace tenzza::runtime::codec;

    // 1. Strict overflow-safe host-side pre-validation before touching any GPU state.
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

    const auto &nvcomp = NvcompDispatch::Instance();
    const uint64_t src_tot = static_cast<uint64_t>(src_total_bytes);
    const uint64_t dst_tot = static_cast<uint64_t>(dst_total_bytes);

    uint64_t min_src_off = UINT64_MAX;
    uint64_t max_src_end = 0u;
    uint64_t sum_comp_bytes = 0u;
    uint64_t sum_exp_bytes = 0u;

    uint32_t portable_work_pages = 0u;
    uint32_t unsupported_pages = 0u;
    uint32_t max_portable_zstd_exp = 0u;
    std::vector<uint32_t> portable_zstd_indices;
    std::vector<uint32_t> zstd_indices;
    std::vector<uint32_t> gzip_indices;

    for (uint32_t i = 0u; i < num_pages; ++i) {
        const TenzzaCodecPageDesc &p = pages[i];
        if (p.flags != 0u) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        const uint64_t src_off = p.src_offset;
        const uint64_t comp_len = static_cast<uint64_t>(p.compressed_bytes);
        const uint64_t dst_off = p.dst_offset;
        const uint64_t exp_len = static_cast<uint64_t>(p.expected_uncompressed_bytes);

        if (src_off > src_tot || comp_len > src_tot - src_off) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (dst_off > dst_tot || exp_len > dst_tot - dst_off) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (comp_len > 0u && src_buf == nullptr) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (exp_len > 0u && dst_buf == nullptr) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }

        if (comp_len > 0u) {
            if (src_off < min_src_off) {
                min_src_off = src_off;
            }
            if (src_off + comp_len > max_src_end) {
                max_src_end = src_off + comp_len;
            }
        }
        if (comp_len > UINT64_MAX - sum_comp_bytes || exp_len > UINT64_MAX - sum_exp_bytes) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        sum_comp_bytes += comp_len;
        sum_exp_bytes += exp_len;

        if (p.codec == TENZZA_CODEC_NONE || p.codec == TENZZA_CODEC_SNAPPY ||
            p.codec == TENZZA_CODEC_LZ4_RAW || p.codec == TENZZA_CODEC_RANS_32 ||
            p.codec == TENZZA_CODEC_LZ4_RANS) {
            ++portable_work_pages;
        } else if (p.codec == TENZZA_CODEC_ZSTD) {
            if (nvcomp.has_zstd) {
                zstd_indices.push_back(i);
            } else {
                portable_zstd_indices.push_back(i);
                if (p.expected_uncompressed_bytes > max_portable_zstd_exp) {
                    max_portable_zstd_exp = p.expected_uncompressed_bytes;
                }
            }
        } else if (p.codec == TENZZA_CODEC_GZIP && nvcomp.has_gzip) {
            gzip_indices.push_back(i);
        } else {
            ++unsupported_pages;
        }
    }

    // Fast fail-closed path when every page in the batch requests an unsupported codec.
    if (portable_work_pages == 0u && portable_zstd_indices.empty() && zstd_indices.empty() &&
        gzip_indices.empty()) {
        for (uint32_t i = 0u; i < num_pages; ++i) {
            if (out_actual_bytes) {
                out_actual_bytes[i] = 0u;
            }
            if (out_page_status) {
                out_page_status[i] = TENZZA_CODEC_ERR_UNSUPPORTED;
            }
        }
        return TENZZA_CODEC_ERR_UNSUPPORTED;
    }

    // 2. Ensure active GPU device & acquire reusable stream/staging workspace.
    int dev = 0;
    if (!EnsureActiveDevice(&dev)) {
        return TENZZA_CODEC_ERR_DEVICE;
    }

    const bool src_is_device = (io_flags & TENZZA_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dst_is_device = (io_flags & TENZZA_CODEC_FLAG_DST_DEVICE) != 0u;

    // Declare host staging vector before lease so lease's destructor always synchronizes
    // the stream before h_src_compact is released on any early-return error path.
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

    // Acquire reusable persistent-block literal scratch when portable Zstd pages are present.
    tenzza::runtime::gpu_zstd::ZstdScratchLease zstd_lease;
    if (!portable_zstd_indices.empty()) {
        if (!zstd_lease.Acquire(dev, static_cast<uint32_t>(portable_zstd_indices.size()),
                                max_portable_zstd_exp, stream)) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
    }

    // 3. Plan packed metadata buffer layout:
    //    [DevicePageDesc[num_pages] | (optional zstd_indices) | global_err | actual | status]
    const bool need_zstd_idx_table =
        (!portable_zstd_indices.empty() && portable_zstd_indices.size() < num_pages);
    const size_t desc_bytes = static_cast<size_t>(num_pages) * sizeof(DevicePageDesc);
    const size_t off_zstd_idx = AlignUp64(desc_bytes);
    const size_t zstd_idx_bytes =
        need_zstd_idx_table ? (portable_zstd_indices.size() * sizeof(uint32_t)) : 0u;
    const size_t off_err = AlignUp64(off_zstd_idx + zstd_idx_bytes);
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

    auto *h_dev_pages = reinterpret_cast<DevicePageDesc *>(h_meta);
    if (need_zstd_idx_table) {
        std::memcpy(h_meta + off_zstd_idx, portable_zstd_indices.data(), zstd_idx_bytes);
    }
    auto *h_global_err = reinterpret_cast<int32_t *>(h_meta + off_err);
    auto *h_actual = reinterpret_cast<uint32_t *>(h_meta + off_actual);
    auto *h_status = reinterpret_cast<int32_t *>(h_meta + off_status);
    *h_global_err = 0;

    // 4. Plan source staging (H2D when host-resident, zero-copy when device-resident).
    const uint8_t *d_src_base = nullptr;
    bool use_span_h2d = false;
    size_t src_stage_bytes = 0u;

    if (src_is_device) {
        d_src_base = src_buf;
    } else if (sum_comp_bytes > 0u) {
        const uint64_t src_span = max_src_end - min_src_off;
        if (src_span <= sum_comp_bytes + kSparseSrcGapThreshold) {
            use_span_h2d = true;
            src_stage_bytes = static_cast<size_t>(src_span);
        } else {
            src_stage_bytes = static_cast<size_t>(sum_comp_bytes);
            h_src_compact.resize(src_stage_bytes);
        }
        uint8_t *d_src_stage = nullptr;
        if (!lease.EnsureSrcStage(src_stage_bytes, &d_src_stage)) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        d_src_base = d_src_stage;
    }

    // 5. Plan destination staging (compact isolated slices on device when host-resident,
    //    direct in-place VRAM writes when device-resident).
    uint8_t *d_dst_base = nullptr;
    bool host_dst_contiguous = !dst_is_device;
    uint64_t host_dst_base_off = 0u;
    bool host_dst_has_nonempty = false;

    if (dst_is_device) {
        d_dst_base = dst_buf;
    } else if (sum_exp_bytes > 0u) {
        uint8_t *d_dst_stage = nullptr;
        if (!lease.EnsureDstStage(static_cast<size_t>(sum_exp_bytes), &d_dst_stage)) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        d_dst_base = d_dst_stage;
    }

    uint64_t total_scratch_bytes = 0u;
    for (uint32_t i = 0u; i < num_pages; ++i) {
        if (pages[i].codec == TENZZA_CODEC_LZ4_RANS && pages[i].expected_uncompressed_bytes > 0u) {
            const uint64_t exp = static_cast<uint64_t>(pages[i].expected_uncompressed_bytes);
            const uint64_t need = AlignUp64(static_cast<size_t>(exp + (exp / 255u) + 32u));
            if (need > UINT64_MAX - total_scratch_bytes) {
                return TENZZA_CODEC_ERR_INVALID_ARG;
            }
            total_scratch_bytes += need;
        }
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
        const TenzzaCodecPageDesc &p = pages[i];
        DevicePageDesc dp{};
        dp.compressed_bytes = p.compressed_bytes;
        dp.expected_uncompressed_bytes = p.expected_uncompressed_bytes;
        dp.codec = p.codec;
        dp.flags = 0u;
        dp.scratch_offset = 0u;
        dp.scratch_cap = 0u;
        if (p.codec == TENZZA_CODEC_LZ4_RANS && p.expected_uncompressed_bytes > 0u) {
            const uint64_t exp = static_cast<uint64_t>(p.expected_uncompressed_bytes);
            const uint64_t need = AlignUp64(static_cast<size_t>(exp + (exp / 255u) + 32u));
            dp.scratch_offset = scratch_cursor;
            dp.scratch_cap = static_cast<uint32_t>(need);
            scratch_cursor += need;
        }
        if (p.codec == TENZZA_CODEC_ZSTD || (p.codec == TENZZA_CODEC_GZIP && nvcomp.has_gzip)) {
            dp.flags |= kDevPageSkipPortable;
        }

        if (src_is_device || p.compressed_bytes == 0u) {
            dp.src_offset = src_is_device ? p.src_offset : 0u;
        } else if (use_span_h2d) {
            dp.src_offset = p.src_offset - min_src_off;
        } else {
            dp.src_offset = compact_src_cursor;
            std::memcpy(h_src_compact.data() + compact_src_cursor, src_buf + p.src_offset,
                        p.compressed_bytes);
            compact_src_cursor += static_cast<uint64_t>(p.compressed_bytes);
        }

        if (dst_is_device) {
            dp.dst_offset = p.dst_offset;
        } else {
            dp.dst_offset = compact_dst_cursor;
            if (p.expected_uncompressed_bytes > 0u) {
                if (!host_dst_has_nonempty) {
                    host_dst_base_off = p.dst_offset;
                    host_dst_has_nonempty = true;
                } else if (p.dst_offset < host_dst_base_off ||
                           (p.dst_offset - host_dst_base_off) != compact_dst_cursor) {
                    host_dst_contiguous = false;
                }
            }
            compact_dst_cursor += static_cast<uint64_t>(p.expected_uncompressed_bytes);
        }

        h_dev_pages[i] = dp;
    }

    // 6. Stage host source bytes + device page descriptors H2D on stream.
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

    // 7. Launch portable batched GPU decompression kernels for NONE / SNAPPY / LZ4_RAW /
    //    RANS_32 / LZ4_RANS and in-tree portable RFC 8878 ZSTD back-to-back on `stream`,
    //    followed by ONE single D2H status readback + sync.
    const bool run_portable_kernel = (portable_work_pages > 0u || unsupported_pages > 0u);
    const bool run_portable_zstd = !portable_zstd_indices.empty();
    auto *d_dev_pages = reinterpret_cast<const DevicePageDesc *>(d_meta);
    const uint32_t *d_zstd_idx =
        need_zstd_idx_table ? reinterpret_cast<const uint32_t *>(d_meta + off_zstd_idx) : nullptr;
    auto *d_global_err = reinterpret_cast<int32_t *>(d_meta + off_err);
    auto *d_actual = reinterpret_cast<uint32_t *>(d_meta + off_actual);
    auto *d_status = reinterpret_cast<int32_t *>(d_meta + off_status);

    if (run_portable_kernel || run_portable_zstd) {
        if (run_portable_kernel) {
            const uint32_t grid_blocks = std::min<uint32_t>(num_pages, kMaxGridBlocks);
            DecompressBatchPortableKernel<<<grid_blocks, kCodecBlockThreads, 0, stream>>>(
                d_dev_pages, num_pages, d_src_base, d_dst_base, d_scratch_base, d_actual, d_status,
                d_global_err);
            if (hipGetLastError() != hipSuccess) {
                (void)hipStreamSynchronize(stream);
                (void)hipGetLastError();
                lease.ClearStreamDirty();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        }
        if (run_portable_zstd) {
            const uint32_t zstd_items =
                need_zstd_idx_table ? static_cast<uint32_t>(portable_zstd_indices.size())
                                    : num_pages;
            zstd_lease.MarkStreamDirty();
            if (tenzza::runtime::gpu_zstd::LaunchPortableZstdDecompressBatch(
                    d_dev_pages, d_zstd_idx, zstd_items, d_src_base, d_dst_base, zstd_lease,
                    d_actual, d_status, d_global_err, stream) != hipSuccess) {
                (void)hipStreamSynchronize(stream);
                (void)hipGetLastError();
                lease.ClearStreamDirty();
                zstd_lease.ClearStreamDirty();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        }
        if (hipMemcpyAsync(h_meta + off_err, d_meta + off_err, meta_total - off_err,
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            lease.ClearStreamDirty();
            zstd_lease.ClearStreamDirty();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        lease.ClearStreamDirty();
        zstd_lease.ClearStreamDirty();
    } else {
        for (uint32_t i = 0u; i < num_pages; ++i) {
            h_actual[i] = 0u;
            h_status[i] = TENZZA_CODEC_OK;
        }
    }

    // 8. Run optional runtime-bound nvCOMP sub-batches for ZSTD / GZIP when present.
    if (!zstd_indices.empty()) {
        const auto r = RunNvcompSubBatch(nvcomp.zstd_get_temp, nvcomp.zstd_decompress, zstd_indices,
                                         h_dev_pages, d_src_base, d_dst_base, stream, h_actual,
                                         h_status);
        if (!r.ok) {
            return r.device_err;
        }
        lease.ClearStreamDirty();
    }
    if (!gzip_indices.empty()) {
        const auto r = RunNvcompSubBatch(nvcomp.gzip_get_temp, nvcomp.gzip_decompress, gzip_indices,
                                         h_dev_pages, d_src_base, d_dst_base, stream, h_actual,
                                         h_status);
        if (!r.ok) {
            return r.device_err;
        }
        lease.ClearStreamDirty();
    }

    // 9. Determine deterministic overall status and populate caller per-page outputs.
    int32_t overall_status = TENZZA_CODEC_OK;
    bool all_pages_ok = true;
    for (uint32_t i = 0u; i < num_pages; ++i) {
        if (h_status[i] != TENZZA_CODEC_OK) {
            all_pages_ok = false;
            if (overall_status == TENZZA_CODEC_OK) {
                overall_status = h_status[i];
            }
        }
        if (out_actual_bytes) {
            out_actual_bytes[i] = h_actual[i];
        }
        if (out_page_status) {
            out_page_status[i] = h_status[i];
        }
    }
    if (overall_status == TENZZA_CODEC_OK && *h_global_err != 0) {
        overall_status = *h_global_err;
        all_pages_ok = false;
    }

    // 10. Copy uncompressed outputs D2H when dst_buf is host-resident.
    //     Contiguous all-OK batches use a single direct D2H transfer; sparse/gap or partial-error
    //     batches copy only successful pages to their exact slices so surrounding sentinel bytes
    //     and gap regions in dst_buf are never modified.
    if (!dst_is_device && sum_exp_bytes > 0u) {
        if (all_pages_ok && host_dst_contiguous && host_dst_has_nonempty) {
            if (hipMemcpyAsync(dst_buf + host_dst_base_off, d_dst_base,
                               static_cast<size_t>(sum_exp_bytes), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        } else {
            bool any_ok_nonempty = false;
            for (uint32_t i = 0u; i < num_pages; ++i) {
                if (h_status[i] == TENZZA_CODEC_OK && h_actual[i] > 0u) {
                    any_ok_nonempty = true;
                    break;
                }
            }
            if (any_ok_nonempty) {
                std::vector<uint8_t> h_dst_tmp(static_cast<size_t>(sum_exp_bytes));
                if (hipMemcpyAsync(h_dst_tmp.data(), d_dst_base, static_cast<size_t>(sum_exp_bytes),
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
    }

    return overall_status;
}
