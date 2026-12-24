// SPDX-License-Identifier: Apache-2.0
// Apple Metal 4 Zero-Copy UMA Codec, MTLIOCommandQueue Transport, and .tzdb GPU Decompressor.
#include "metal_tzdb_codec.hpp"
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits.h>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace m8 {

UmaGpuView::~UmaGpuView() {
    if (ptr && (ownedDeviceAlloc || ownedExternalNoCopy)) {
        tenzza_device_free(ptr, 0);
    }
    ptr = nullptr;
}

bool UmaGpuView::bindReadOnly(const void *src, size_t bytes, bool isDevice) {
    if (!bytes) return true;
    if (!src) return false;
    ResolvedAlloc r{};
    if (resolveAlloc(src, r, bytes)) {
        ptr = const_cast<void *>(src);
        return true;
    }
    if (isDevice) return false;
    // Zero-copy mmap / page-aligned host wrap via newBufferWithBytesNoCopy on Apple Silicon UMA!
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    if ((addr & 4095u) == 0u && (bytes & 4095u) == 0u && bytes >= 4096u) {
        @autoreleasepool {
            id<MTLBuffer> wrapped = [device() newBufferWithBytesNoCopy:const_cast<void *>(src)
                                                                length:bytes
                                                               options:MTLResourceStorageModeShared
                                                           deallocator:nil];
            if (wrapped && registerExternalStoreBuffer(wrapped, bytes, &ptr) == 0 && ptr) {
                ownedExternalNoCopy = true;
                return true;
            }
        }
    }
    if (tenzza_device_alloc(bytes, &ptr, 0) != 0 || !ptr) return false;
    ownedDeviceAlloc = true;
    std::memcpy(ptr, src, bytes);
    return true;
}

bool UmaGpuView::bindWrite(void *dst, size_t bytes, bool isDevice) {
    if (!bytes) return true;
    if (!dst) return false;
    ResolvedAlloc r{};
    if (resolveAlloc(dst, r, bytes)) {
        ptr = dst;
        return true;
    }
    if (isDevice) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    if ((addr & 4095u) == 0u && (bytes & 4095u) == 0u && bytes >= 4096u) {
        @autoreleasepool {
            id<MTLBuffer> wrapped = [device() newBufferWithBytesNoCopy:dst
                                                                length:bytes
                                                               options:MTLResourceStorageModeShared
                                                           deallocator:nil];
            if (wrapped && registerExternalStoreBuffer(wrapped, bytes, &ptr) == 0 && ptr) {
                ownedExternalNoCopy = true;
                return true;
            }
        }
    }
    if (tenzza_device_alloc(bytes, &ptr, 0) != 0 || !ptr) return false;
    ownedDeviceAlloc = true;
    return true;
}

bool UmaGpuView::copyBackIfNeeded(void *dst, size_t bytes) const {
    if (!bytes || !ownedDeviceAlloc || !ptr || !dst) return true;
    std::memcpy(dst, ptr, bytes);
    return true;
}

uint64_t tzdbHashBytes64(const uint8_t *bytes, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (uint64_t(len) * 0xBF58476D1CE4E5B9ULL);
    uint32_t pos = 0u;
    while (pos + 8u <= len) {
        uint64_t w = 0ULL;
        std::memcpy(&w, bytes + pos, 8u);
        h ^= w;
        h *= 0x9E3779B185EBCA87ULL;
        h ^= h >> 31u;
        pos += 8u;
    }
    uint64_t tail = 0ULL;
    for (uint32_t shift = 0u; pos < len; ++pos, shift += 8u) {
        tail |= uint64_t(bytes[pos]) << shift;
    }
    h ^= tail;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

} // namespace m8

namespace {

struct DevBuf {
    void *ptr = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    ~DevBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t n) {
        if (ptr) { tenzza_device_free(ptr, 0); ptr = nullptr; bytes = 0; }
        if (!n) return true;
        if (tenzza_device_alloc(n, &ptr, 0) != 0 || !ptr) return false;
        bytes = n;
        return true;
    }
};

struct GpuRansBlockDesc {
    uint64_t srcOffset;
    uint64_t dstOffset;
    uint32_t srcBytes;
    uint32_t dstBytes;
};
static_assert(sizeof(GpuRansBlockDesc) == 24u);

struct GpuFixedJob {
    uint64_t innerOff;
    uint64_t dstRowOff;
    uint64_t baseVal;
    uint64_t auxU64;
    uint64_t validOff;
    uint32_t rowCount;
    uint32_t elemBytes;
    uint32_t innerCodec;
    uint32_t validityMode;
    uint32_t auxU0;
    uint32_t auxU1;
    uint32_t dataOff;
    uint32_t dictLimit;
};
static_assert(sizeof(GpuFixedJob) == 72u);

struct GpuTileDesc {
    uint32_t jobIdx;
    uint32_t localStart;
    uint32_t localCount;
    uint32_t pad;
};
static_assert(sizeof(GpuTileDesc) == 16u);

struct GpuFcGroupJob {
    uint64_t fcStreamOff;
    uint64_t restartOffsOff;
    uint64_t restartOutOffsOff;
    uint64_t dstBytesOff;
    uint64_t dstEndsOff;
    uint32_t dictEntries;
    uint32_t totalDictBytes;
    uint32_t fcStreamBytes;
    uint32_t groupIdx;
    uint32_t backwardsOut;
};
static_assert(sizeof(GpuFcGroupJob) == 64u);

// ---------------------------------------------------------------------------
// Apple MTLIOCommandQueue Cached Transport (Direct NVMe -> MTLBuffer on macOS 13+)
// ---------------------------------------------------------------------------
struct MetalIoState {
    std::mutex mu;
    id<MTLIOCommandQueue> queue = nil;
    bool probed = false;
    struct CachedHandle {
        dev_t stDev = 0;
        ino_t stIno = 0;
        id<MTLIOFileHandle> handle = nil;
    };
    std::unordered_map<int32_t, CachedHandle> handles;

    id<MTLIOCommandQueue> getQueue() {
        if (!probed) {
            probed = true;
            if (@available(macOS 13.0, *)) {
                auto desc = [MTLIOCommandQueueDescriptor new];
                desc.type = MTLIOCommandQueueTypeConcurrent;
                desc.priority = MTLIOPriorityHigh;
                NSError *err = nil;
                queue = [m8::device() newIOCommandQueueWithDescriptor:desc error:&err];
            }
        }
        return queue;
    }

    id<MTLIOFileHandle> handleForFd(int32_t fd) {
        if (fd < 0) return nil;
        struct stat st{};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) return nil;
        std::lock_guard lk(mu);
        auto it = handles.find(fd);
        if (it != handles.end() && it->second.stDev == st.st_dev && it->second.stIno == st.st_ino) {
            return it->second.handle;
        }
        char pathBuf[PATH_MAX]{};
        if (fcntl(fd, F_GETPATH, pathBuf) != 0 || !pathBuf[0]) return nil;
        if (@available(macOS 13.0, *)) {
            @autoreleasepool {
                NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:pathBuf]];
                NSError *err = nil;
                id<MTLIOFileHandle> h = [m8::device() newIOFileHandleWithURL:url error:&err];
                if (h) {
                    handles[fd] = CachedHandle{st.st_dev, st.st_ino, h};
                    return h;
                }
            }
        }
        return nil;
    }

    void releaseFd(int32_t fd) {
        std::lock_guard lk(mu);
        handles.erase(fd);
    }
};

MetalIoState &ioState() {
    static auto *st = new MetalIoState();
    return *st;
}

// Fast LZ4 raw compressor for outer block encoding (RFC / LZ4 block format, hash-table 16K).
uint32_t compressLz4RawHost(const uint8_t *src, uint32_t srcLen, uint8_t *dst, uint32_t dstCap) {
    if (!srcLen) return 0u;
    if (dstCap < srcLen + (srcLen / 255u) + 16u && dstCap < 16u) return 0u;
    constexpr uint32_t kHashBits = 14u;
    constexpr uint32_t kHashSize = 1u << kHashBits;
    std::vector<uint32_t> ht(kHashSize, 0xFFFFFFFFu);

    auto emitLen = [&](uint32_t len, uint32_t &op) -> bool {
        while (len >= 255u) {
            if (op >= dstCap) return false;
            dst[op++] = 255u;
            len -= 255u;
        }
        if (op >= dstCap) return false;
        dst[op++] = static_cast<uint8_t>(len);
        return true;
    };

    uint32_t anchor = 0u, ip = 0u, op = 0u;
    const uint32_t mflimit = (srcLen > 12u) ? (srcLen - 12u) : 0u;
    const uint32_t matchLimit = (srcLen > 5u) ? (srcLen - 5u) : 0u;

    while (ip < mflimit) {
        uint32_t v = 0u;
        std::memcpy(&v, src + ip, 4u);
        uint32_t h = (v * 2654435761u) >> (32u - kHashBits);
        uint32_t ref = ht[h];
        ht[h] = ip;
        if (ref != 0xFFFFFFFFu && ip > ref && (ip - ref) <= 65535u &&
            std::memcmp(src + ref, src + ip, 4u) == 0) {
            uint32_t litLen = ip - anchor;
            uint32_t ml = 4u;
            while (ip + ml < matchLimit && src[ref + ml] == src[ip + ml]) ++ml;
            if (op >= dstCap) return 0u;
            uint32_t tokPos = op++;
            uint8_t tok = static_cast<uint8_t>((std::min<uint32_t>(litLen, 15u) << 4u) |
                                               std::min<uint32_t>(ml - 4u, 15u));
            dst[tokPos] = tok;
            if (litLen >= 15u && !emitLen(litLen - 15u, op)) return 0u;
            if (op + litLen + 2u > dstCap) return 0u;
            if (litLen) std::memcpy(dst + op, src + anchor, litLen);
            op += litLen;
            uint16_t dist = static_cast<uint16_t>(ip - ref);
            dst[op++] = static_cast<uint8_t>(dist & 0xFFu);
            dst[op++] = static_cast<uint8_t>(dist >> 8u);
            if (ml - 4u >= 15u && !emitLen(ml - 4u - 15u, op)) return 0u;
            ip += ml;
            anchor = ip;
        } else {
            ++ip;
        }
    }
    uint32_t lastLit = srcLen - anchor;
    if (op >= dstCap) return 0u;
    dst[op++] = static_cast<uint8_t>(std::min<uint32_t>(lastLit, 15u) << 4u);
    if (lastLit >= 15u && !emitLen(lastLit - 15u, op)) return 0u;
    if (op + lastLit > dstCap) return 0u;
    if (lastLit) std::memcpy(dst + op, src + anchor, lastLit);
    op += lastLit;
    return op;
}

// 32-lane interleaved rANS encoder matching TZDB_RANS32_HEADER_BYTES (772B) + 16-bit word stream.
uint32_t compressRans32Host(const uint8_t *src, uint32_t srcLen, uint8_t *dst, uint32_t dstCap) {
    if (!srcLen) return 0u;
    if (dstCap <= TZDB_RANS32_HEADER_BYTES) return 0u;

    uint32_t rawFreq[256]{};
    for (uint32_t i = 0u; i < srcLen; ++i) ++rawFreq[src[i]];

    uint16_t freq[256]{};
    uint32_t activeCount = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
        if (rawFreq[s] > 0u) ++activeCount;
    }
    if (activeCount == 0u) return 0u;

    uint32_t sumFreq = 0u;
    uint32_t maxSym = 0u;
    uint32_t maxRaw = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
        if (rawFreq[s] == 0u) continue;
        uint64_t scaled = (uint64_t(rawFreq[s]) * TZDB_RANS32_M + (srcLen >> 1u)) / srcLen;
        uint16_t f = uint16_t(std::clamp<uint64_t>(scaled, 1ull, TZDB_RANS32_M - activeCount + 1u));
        freq[s] = f;
        sumFreq += f;
        if (rawFreq[s] > maxRaw) { maxRaw = rawFreq[s]; maxSym = s; }
    }
    while (sumFreq > TZDB_RANS32_M) {
        uint32_t pick = 256u;
        uint32_t best = 1u;
        for (uint32_t s = 0u; s < 256u; ++s) {
            if (freq[s] > best) { best = freq[s]; pick = s; }
        }
        if (pick >= 256u) return 0u;
        --freq[pick];
        --sumFreq;
    }
    if (sumFreq < TZDB_RANS32_M) {
        freq[maxSym] = uint16_t(freq[maxSym] + (TZDB_RANS32_M - sumFreq));
        sumFreq = TZDB_RANS32_M;
    }

    uint16_t cdf[256]{};
    uint32_t acc = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
        cdf[s] = uint16_t(acc);
        acc += freq[s];
    }

    uint32_t states[TZDB_RANS32_LANES];
    uint32_t counts[TZDB_RANS32_LANES]{};
    std::vector<uint16_t> laneWords[TZDB_RANS32_LANES];
    size_t totalWords = 0u;

    for (uint32_t lane = 0u; lane < TZDB_RANS32_LANES; ++lane) {
        uint32_t st = TZDB_RANS32_L;
        if (lane < srcLen) {
            uint32_t lastIdx = lane + ((srcLen - 1u - lane) / TZDB_RANS32_LANES) * TZDB_RANS32_LANES;
            auto &wvec = laneWords[lane];
            wvec.reserve((srcLen / TZDB_RANS32_LANES) / 2u + 8u);
            for (int64_t pos = int64_t(lastIdx); pos >= int64_t(lane); pos -= int64_t(TZDB_RANS32_LANES)) {
                const uint8_t sym = src[pos];
                const uint32_t f = freq[sym];
                const uint64_t xMax = uint64_t(f) << 20u; // ((L >> 12) << 16) * f = 16 * 65536 * f
                while (uint64_t(st) >= xMax) {
                    wvec.push_back(uint16_t(st & 0xFFFFu));
                    st >>= 16u;
                }
                st = ((st / f) << TZDB_RANS32_LOG_M) + uint32_t(cdf[sym]) + (st % f);
            }
            std::reverse(wvec.begin(), wvec.end());
            counts[lane] = uint32_t(wvec.size());
            totalWords += wvec.size();
        }
        states[lane] = st;
    }

    const size_t totalBytes = size_t(TZDB_RANS32_HEADER_BYTES) + (totalWords << 1u);
    if (totalBytes > dstCap) return 0u;

    std::memcpy(dst, &srcLen, 4u);
    std::memcpy(dst + 4u, freq, 512u);
    std::memcpy(dst + 516u, states, 128u);
    std::memcpy(dst + 644u, counts, 128u);
    size_t off = TZDB_RANS32_HEADER_BYTES;
    for (uint32_t lane = 0u; lane < TZDB_RANS32_LANES; ++lane) {
        if (!laneWords[lane].empty()) {
            const size_t nb = laneWords[lane].size() * 2u;
            std::memcpy(dst + off, laneWords[lane].data(), nb);
            off += nb;
        }
    }
    return uint32_t(totalBytes);
}

uint32_t compressLz4RansHost(const uint8_t *src, uint32_t srcLen, uint8_t *dst, uint32_t dstCap) {
    if (!srcLen || dstCap <= TZDB_RANS32_HEADER_BYTES) return 0u;
    const uint32_t maxLz4 = srcLen + (srcLen / 255u) + 32u;
    std::vector<uint8_t> mid(4u + maxLz4);
    uint32_t lz4Len = compressLz4RawHost(src, srcLen, mid.data() + 4u, maxLz4);
    if (lz4Len == 0u) return 0u;
    std::memcpy(mid.data(), &lz4Len, 4u);
    return compressRans32Host(mid.data(), 4u + lz4Len, dst, dstCap);
}

} // namespace

// ============================================================================
// Lakehouse Direct I/O: Apple MTLIOCommandQueue with transparent pread fallback
// ============================================================================
extern "C" int32_t tenzza_lakehouse_io_probe_transport(int32_t device) {
    if (device) return TENZZA_ERR_INVALID_ARG;
    return TENZZA_IO_TRANSPORT_PREAD;
}

extern "C" int32_t tenzza_lakehouse_io_read_batch(const TenzzaLakehouseIoReadReq *requests,
                                                  uint32_t count, TenzzaStream,
                                                  int32_t *transport, int32_t device) {
    if (device || (count && !requests)) return TENZZA_ERR_INVALID_ARG;
    if (transport) *transport = TENZZA_IO_TRANSPORT_PREAD;
    if (!count) return TENZZA_OK;

    // Validate all requests up front and measure total bytes for MTLIOCommandQueue eligibility.
    uint64_t totalBytes = 0;
    bool allCanMetalIo = true;
    struct ResolvedReq {
        id<MTLBuffer> buf = nil;
        size_t offset = 0;
        uint8_t *dst = nullptr;
        id<MTLIOFileHandle> fileHandle = nil;
    };
    std::vector<ResolvedReq> resolved(count);

    @autoreleasepool {
        auto ioQ = ioState().getQueue();
        if (!ioQ) allCanMetalIo = false;
        for (uint32_t index = 0; index < count; ++index) {
            const auto &req = requests[index];
            if (!req.byte_length) continue;
            size_t offset = 0;
            auto buffer = m8::resolve(req.d_dst_buf, offset);
            if (!buffer || req.flags || req.byte_length > buffer.length - offset ||
                req.file_offset > INT64_MAX - req.byte_length) {
                return TENZZA_ERR_INVALID_ARG;
            }
            resolved[index].buf = buffer;
            resolved[index].offset = offset;
            resolved[index].dst = static_cast<uint8_t *>(buffer.contents) + offset;
            totalBytes += req.byte_length;
            if (allCanMetalIo) {
                resolved[index].fileHandle = ioState().handleForFd(req.fd);
                if (!resolved[index].fileHandle) allCanMetalIo = false;
            }
        }
        // Flush any pending GPU kernels touching destination buffers before DMA read.
        if (m8::hasPendingWork()) m8::flush();

        // Use Apple Metal 3/4 MTLIOCommandQueue for substantial NVMe->UMA buffer transfers!
        if (allCanMetalIo && totalBytes >= (64ULL << 10)) {
            if (@available(macOS 13.0, *)) {
                auto ioCmd = [ioQ commandBuffer];
                if (ioCmd) {
                    for (uint32_t index = 0; index < count; ++index) {
                        const auto &req = requests[index];
                        if (!req.byte_length) continue;
                        [ioCmd loadBuffer:resolved[index].buf
                                   offset:resolved[index].offset
                                     size:req.byte_length
                             sourceHandle:resolved[index].fileHandle
                       sourceHandleOffset:req.file_offset];
                    }
                    [ioCmd commit];
                    [ioCmd waitUntilCompleted];
                    if (ioCmd.status == MTLIOStatusComplete) {
                        return TENZZA_OK;
                    }
                }
            }
        }
    }

    // Transparent pread fallback (small reads, non-regular fds, or MTLIO unavailable)
    for (uint32_t index = 0; index < count; ++index) {
        const auto &request = requests[index];
        if (!request.byte_length) continue;
        uint8_t *dst = resolved[index].dst;
        uint64_t done = 0;
        while (done < request.byte_length) {
            if (m8::cancelled()) return TENZZA_ERR_CANCELLED;
            ssize_t nread = pread(request.fd, dst + done, request.byte_length - done,
                                  request.file_offset + done);
            if (nread < 0 && errno == EINTR) continue;
            if (nread <= 0) return TENZZA_ERR_CORRUPT_INPUT;
            done += static_cast<uint64_t>(nread);
        }
    }
    return TENZZA_OK;
}

extern "C" void tenzza_lakehouse_io_release_fd(int32_t fd) {
    ioState().releaseFd(fd);
}

// ============================================================================
// Zero-Copy UMA Batched GPU Block Codec (NONE, SNAPPY, LZ4_RAW, RANS_32, LZ4_RANS)
// ============================================================================
extern "C" uint32_t tenzza_codec_probe() {
    return TENZZA_CODEC_CAP_SNAPPY | TENZZA_CODEC_CAP_LZ4_RAW |
           TENZZA_CODEC_CAP_RANS_32 | TENZZA_CODEC_CAP_LZ4_RANS |
           TENZZA_CODEC_CAP_COMPRESS;
}

extern "C" int32_t tenzza_codec_decompress_batch(const TenzzaCodecPageDesc *pages, uint32_t count,
    const uint8_t *src, size_t srcSize, uint8_t *dst, size_t dstSize, uint32_t flags,
    TenzzaStream, uint32_t *actual, int32_t *status) try {
    if (!count) return TENZZA_CODEC_OK;
    if (!pages || !src || !dst || flags > 3u) return TENZZA_CODEC_ERR_INVALID_ARG;

    std::vector<std::pair<size_t, size_t>> spans;
    spans.reserve(count);
    std::vector<uint32_t> basicIdx;
    std::vector<uint32_t> ransIdx;
    std::vector<uint32_t> lz4RansIdx;
    std::vector<uint32_t> unsupportedIdx;
    size_t lz4RansMidBytes = 0;

    for (uint32_t idx = 0; idx < count; ++idx) {
        const auto &page = pages[idx];
        if (page.flags || page.src_offset > srcSize || page.compressed_bytes > srcSize - page.src_offset ||
            page.dst_offset > dstSize || page.expected_uncompressed_bytes > dstSize - page.dst_offset) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (page.codec == TENZZA_CODEC_NONE || page.codec == TENZZA_CODEC_SNAPPY ||
            page.codec == TENZZA_CODEC_LZ4_RAW) {
            basicIdx.push_back(idx);
        } else if (page.codec == TENZZA_CODEC_RANS_32) {
            ransIdx.push_back(idx);
        } else if (page.codec == TENZZA_CODEC_LZ4_RANS) {
            lz4RansIdx.push_back(idx);
            if (page.compressed_bytes < 4u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            uint32_t midLen = 0u;
            std::memcpy(&midLen, src + page.src_offset, 4u);
            lz4RansMidBytes += (size_t(midLen) + 15u) & ~size_t(15u);
        } else {
            unsupportedIdx.push_back(idx);
        }
        if (page.expected_uncompressed_bytes) {
            spans.emplace_back(page.dst_offset, page.dst_offset + page.expected_uncompressed_bytes);
        }
    }
    std::sort(spans.begin(), spans.end());
    for (size_t idx = 1; idx < spans.size(); ++idx) {
        if (spans[idx].first < spans[idx - 1].second) return TENZZA_CODEC_ERR_INVALID_ARG;
    }

    const bool srcDev = (flags & TENZZA_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dstDev = (flags & TENZZA_CODEC_FLAG_DST_DEVICE) != 0u;
    if (m8::hasPendingWork() && (!srcDev || !dstDev)) m8::flush();

    m8::UmaGpuView srcView, dstView;
    if (!srcView.bindReadOnly(src, srcSize, srcDev) || !dstView.bindWrite(dst, dstSize, dstDev)) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }

    std::vector<int32_t> pageRc(count, TENZZA_CODEC_OK);
    for (uint32_t u : unsupportedIdx) pageRc[u] = TENZZA_CODEC_ERR_UNSUPPORTED;

    // Stage A: NONE / SNAPPY / LZ4_RAW via GPU decode_pages
    if (!basicIdx.empty()) {
        DevBuf descs, res;
        if (!descs.alloc(basicIdx.size() * sizeof(TenzzaCodecPageDesc)) ||
            !res.alloc(basicIdx.size() * sizeof(int32_t))) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        auto *dp = static_cast<TenzzaCodecPageDesc *>(descs.ptr);
        for (size_t k = 0; k < basicIdx.size(); ++k) dp[k] = pages[basicIdx[k]];
        if (!m8::dispatch("decode_pages", basicIdx.size(),
                          {descs.ptr, srcView.ptr, dstView.ptr, res.ptr})) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (!m8::flush()) return TENZZA_CODEC_ERR_DEVICE;
        const auto *rp = static_cast<const int32_t *>(res.ptr);
        for (size_t k = 0; k < basicIdx.size(); ++k) pageRc[basicIdx[k]] = rp[k];
    }

    // Stage B: RANS_32 via 32-lane SIMD-parallel tzdb_decode_rans32_blocks
    if (!ransIdx.empty()) {
        DevBuf rdescs, rres;
        if (!rdescs.alloc(ransIdx.size() * sizeof(GpuRansBlockDesc)) ||
            !rres.alloc(ransIdx.size() * sizeof(int32_t))) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        auto *rp = static_cast<GpuRansBlockDesc *>(rdescs.ptr);
        for (size_t k = 0; k < ransIdx.size(); ++k) {
            const auto &p = pages[ransIdx[k]];
            rp[k] = GpuRansBlockDesc{p.src_offset, p.dst_offset, p.compressed_bytes,
                                     p.expected_uncompressed_bytes};
        }
        if (!m8::dispatchGroups("tzdb_decode_rans32_blocks", ransIdx.size(), 32u,
                                {rdescs.ptr, srcView.ptr, dstView.ptr, rres.ptr})) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (!m8::flush()) return TENZZA_CODEC_ERR_DEVICE;
        const auto *rs = static_cast<const int32_t *>(rres.ptr);
        for (size_t k = 0; k < ransIdx.size(); ++k) pageRc[ransIdx[k]] = rs[k];
    }

    // Stage C: LZ4_RANS (two-stage GPU pipeline: rANS32 -> LZ4_RAW)
    if (!lz4RansIdx.empty()) {
        DevBuf midBuf, rdescs, rres, ldescs, lres;
        if (!midBuf.alloc(std::max<size_t>(16u, lz4RansMidBytes)) ||
            !rdescs.alloc(lz4RansIdx.size() * sizeof(GpuRansBlockDesc)) ||
            !rres.alloc(lz4RansIdx.size() * sizeof(int32_t)) ||
            !ldescs.alloc(lz4RansIdx.size() * sizeof(TenzzaCodecPageDesc)) ||
            !lres.alloc(lz4RansIdx.size() * sizeof(int32_t))) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        auto *rdp = static_cast<GpuRansBlockDesc *>(rdescs.ptr);
        auto *ldp = static_cast<TenzzaCodecPageDesc *>(ldescs.ptr);
        size_t midOff = 0;
        const auto *srcBytes = static_cast<const uint8_t *>(srcView.ptr);
        for (size_t k = 0; k < lz4RansIdx.size(); ++k) {
            const auto &p = pages[lz4RansIdx[k]];
            uint32_t lz4Bytes = 0u;
            std::memcpy(&lz4Bytes, srcBytes + p.src_offset, 4u);
            rdp[k] = GpuRansBlockDesc{p.src_offset + 4u, midOff, p.compressed_bytes - 4u, lz4Bytes};
            ldp[k] = TenzzaCodecPageDesc{midOff, p.dst_offset, lz4Bytes,
                                         p.expected_uncompressed_bytes, TENZZA_CODEC_LZ4_RAW, 0u};
            midOff += (size_t(lz4Bytes) + 15u) & ~size_t(15u);
        }
        if (!m8::dispatchGroups("tzdb_decode_rans32_blocks", lz4RansIdx.size(), 32u,
                                {rdescs.ptr, srcView.ptr, midBuf.ptr, rres.ptr}) ||
            !m8::dispatch("decode_pages", lz4RansIdx.size(),
                          {ldescs.ptr, midBuf.ptr, dstView.ptr, lres.ptr})) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (!m8::flush()) return TENZZA_CODEC_ERR_DEVICE;
        const auto *rrs = static_cast<const int32_t *>(rres.ptr);
        const auto *lrs = static_cast<const int32_t *>(lres.ptr);
        for (size_t k = 0; k < lz4RansIdx.size(); ++k) {
            pageRc[lz4RansIdx[k]] = rrs[k] ? rrs[k] : lrs[k];
        }
    }

    if (dstView.ownedDeviceAlloc && !dstDev) {
        const auto *dOut = static_cast<const uint8_t *>(dstView.ptr);
        for (uint32_t idx = 0; idx < count; ++idx) {
            if (pageRc[idx] == TENZZA_CODEC_OK && pages[idx].expected_uncompressed_bytes) {
                std::memcpy(dst + pages[idx].dst_offset, dOut + pages[idx].dst_offset,
                            pages[idx].expected_uncompressed_bytes);
            }
        }
    }
    int32_t overall = TENZZA_CODEC_OK;
    for (uint32_t idx = 0; idx < count; ++idx) {
        if (status) status[idx] = pageRc[idx];
        if (actual) actual[idx] = pageRc[idx] ? 0u : pages[idx].expected_uncompressed_bytes;
        if (pageRc[idx] && overall == TENZZA_CODEC_OK) overall = pageRc[idx];
    }
    return overall;
} catch (...) {
    return TENZZA_CODEC_ERR_DEVICE;
}

extern "C" int32_t tenzza_codec_compress_batch(const TenzzaCodecCompressPageDesc *pages, uint32_t count,
                                               const uint8_t *src, size_t srcSize, uint8_t *dst,
                                               size_t dstSize, uint32_t flags, TenzzaStream,
                                               uint32_t *outCompressed, int32_t *outStatus) try {
    if (!count) return TENZZA_CODEC_OK;
    if (!pages || !src || !dst || flags > 3u) return TENZZA_CODEC_ERR_INVALID_ARG;
    if (m8::hasPendingWork()) m8::flush();
    int32_t overall = TENZZA_CODEC_OK;
    for (uint32_t i = 0; i < count; ++i) {
        const auto &p = pages[i];
        if (p.flags || p.src_offset > srcSize || p.uncompressed_bytes > srcSize - p.src_offset ||
            p.dst_offset > dstSize || p.max_compressed_bytes > dstSize - p.dst_offset) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        int32_t rc = TENZZA_CODEC_OK;
        uint32_t cbytes = 0u;
        if (p.codec == TENZZA_CODEC_NONE) {
            if (p.uncompressed_bytes > p.max_compressed_bytes) {
                rc = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            } else {
                if (p.uncompressed_bytes) {
                    std::memcpy(dst + p.dst_offset, src + p.src_offset, p.uncompressed_bytes);
                }
                cbytes = p.uncompressed_bytes;
            }
        } else if (p.codec == TENZZA_CODEC_LZ4_RAW) {
            cbytes = compressLz4RawHost(src + p.src_offset, p.uncompressed_bytes,
                                        dst + p.dst_offset, p.max_compressed_bytes);
            if (p.uncompressed_bytes > 0u && cbytes == 0u) rc = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        } else if (p.codec == TENZZA_CODEC_RANS_32) {
            cbytes = compressRans32Host(src + p.src_offset, p.uncompressed_bytes,
                                        dst + p.dst_offset, p.max_compressed_bytes);
            if (p.uncompressed_bytes > 0u && cbytes == 0u) rc = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        } else if (p.codec == TENZZA_CODEC_LZ4_RANS) {
            cbytes = compressLz4RansHost(src + p.src_offset, p.uncompressed_bytes,
                                         dst + p.dst_offset, p.max_compressed_bytes);
            if (p.uncompressed_bytes > 0u && cbytes == 0u) rc = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        } else {
            return TENZZA_CODEC_ERR_UNSUPPORTED;
        }
        if (outCompressed) outCompressed[i] = cbytes;
        if (outStatus) outStatus[i] = rc;
        if (rc && overall == TENZZA_CODEC_OK) overall = rc;
    }
    return overall;
} catch (...) {
    return TENZZA_CODEC_ERR_DEVICE;
}

extern "C" int32_t tenzza_tzdb_compress_outer_blob(const uint8_t *srcHost, uint32_t srcBytes,
                                                   uint32_t outerPref, TenzzaStream,
                                                   uint8_t *dstHost, size_t dstCap,
                                                   uint8_t *outOuterCodec,
                                                   uint32_t *outCompressedBytes) try {
    if (!outOuterCodec || !outCompressedBytes || (srcBytes && !srcHost) || (dstCap && !dstHost)) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    if (!srcBytes) {
        *outOuterCodec = TENZZA_CODEC_NONE;
        *outCompressedBytes = 0u;
        return TENZZA_CODEC_OK;
    }
    if (outerPref == TENZZA_TZDB_OUTER_PREF_NONE || srcBytes < 512u) {
        if (dstCap < srcBytes) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        std::memcpy(dstHost, srcHost, srcBytes);
        *outOuterCodec = TENZZA_CODEC_NONE;
        *outCompressedBytes = srcBytes;
        return TENZZA_CODEC_OK;
    }
    // Compress framed 128 KiB micro-blocks honoring outerPref (LZ4_RANS / RANS_32 / LZ4_RAW / AUTO).
    const uint32_t blkSz = TZDB_MICROBLOCK_BYTES;
    const uint32_t nBlocks = (srcBytes + blkSz - 1u) / blkSz;
    const size_t hdrBytes = sizeof(TzdbOuterFrameHeader) + size_t(nBlocks) * sizeof(TzdbOuterBlockDesc);
    std::vector<uint8_t> tmp(hdrBytes + srcBytes + size_t(nBlocks) * 64u);
    std::vector<uint8_t> altBuf;
    std::vector<TzdbOuterBlockDesc> bds(nBlocks);
    size_t payOff = 0u;
    uint8_t domCodec = TENZZA_CODEC_NONE;
    const bool tryLz4Rans = (outerPref == TENZZA_TZDB_OUTER_PREF_LZ4_RANS ||
                             outerPref == TENZZA_TZDB_OUTER_PREF_AUTO);
    const bool tryRans = (outerPref == TENZZA_TZDB_OUTER_PREF_RANS_32 ||
                          outerPref == TENZZA_TZDB_OUTER_PREF_LZ4_RANS ||
                          outerPref == TENZZA_TZDB_OUTER_PREF_AUTO);
    const bool tryLz4 = (outerPref == TENZZA_TZDB_OUTER_PREF_LZ4_RAW ||
                         outerPref == TENZZA_TZDB_OUTER_PREF_LZ4_RANS ||
                         outerPref == TENZZA_TZDB_OUTER_PREF_AUTO);
    for (uint32_t b = 0; b < nBlocks; ++b) {
        const uint32_t sOff = b * blkSz;
        const uint32_t uLen = std::min<uint32_t>(blkSz, srcBytes - sOff);
        uint32_t bestLen = uLen;
        uint8_t bestCodec = TENZZA_CODEC_NONE;
        uint8_t *slot = tmp.data() + hdrBytes + payOff;
        if (tryLz4Rans && uLen > TZDB_RANS32_HEADER_BYTES + 32u) {
            uint32_t cLen = compressLz4RansHost(srcHost + sOff, uLen, slot, bestLen - 1u);
            if (cLen > 0u && cLen < bestLen) {
                bestLen = cLen;
                bestCodec = TENZZA_CODEC_LZ4_RANS;
            }
        }
        if (tryLz4 && uLen > 64u) {
            altBuf.resize(bestLen);
            uint32_t cLen = compressLz4RawHost(srcHost + sOff, uLen, altBuf.data(), bestLen - 1u);
            if (cLen > 0u && cLen < bestLen) {
                std::memcpy(slot, altBuf.data(), cLen);
                bestLen = cLen;
                bestCodec = TENZZA_CODEC_LZ4_RAW;
            }
        }
        if (tryRans && uLen > TZDB_RANS32_HEADER_BYTES + 32u) {
            altBuf.resize(bestLen);
            uint32_t cLen = compressRans32Host(srcHost + sOff, uLen, altBuf.data(), bestLen - 1u);
            if (cLen > 0u && cLen < bestLen) {
                std::memcpy(slot, altBuf.data(), cLen);
                bestLen = cLen;
                bestCodec = TENZZA_CODEC_RANS_32;
            }
        }
        if (bestCodec == TENZZA_CODEC_NONE) {
            std::memcpy(slot, srcHost + sOff, uLen);
            bds[b] = TzdbOuterBlockDesc{uint32_t(payOff), uLen, uLen, TENZZA_CODEC_NONE, {0, 0, 0}};
            payOff += uLen;
        } else {
            bds[b] = TzdbOuterBlockDesc{uint32_t(payOff), bestLen, uLen, bestCodec, {0, 0, 0}};
            payOff += bestLen;
            if (bestCodec == TENZZA_CODEC_LZ4_RANS) domCodec = TENZZA_CODEC_LZ4_RANS;
            else if (domCodec != TENZZA_CODEC_LZ4_RANS) domCodec = bestCodec;
        }
    }
    const size_t totBytes = hdrBytes + payOff;
    if (domCodec != TENZZA_CODEC_NONE && totBytes < srcBytes && totBytes <= dstCap) {
        TzdbOuterFrameHeader fhdr{TZDB_OUTER_FRAME_MAGIC, nBlocks, blkSz, srcBytes};
        std::memcpy(tmp.data(), &fhdr, sizeof(fhdr));
        std::memcpy(tmp.data() + sizeof(fhdr), bds.data(), size_t(nBlocks) * sizeof(TzdbOuterBlockDesc));
        std::memcpy(dstHost, tmp.data(), totBytes);
        *outOuterCodec = domCodec;
        *outCompressedBytes = uint32_t(totBytes);
        return TENZZA_CODEC_OK;
    }
    if (dstCap < srcBytes) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
    std::memcpy(dstHost, srcHost, srcBytes);
    *outOuterCodec = TENZZA_CODEC_NONE;
    *outCompressedBytes = srcBytes;
    return TENZZA_CODEC_OK;
} catch (...) {
    return TENZZA_CODEC_ERR_DEVICE;
}

// ============================================================================
// Shared .tzdb Outer-Frame GPU Decompressor (Batched across all RGs)
// ============================================================================
int32_t m8::gpuDecompressTzdbOuterChunks(uint32_t numChunks,
                                         const uint64_t *srcOffsets,
                                         const uint32_t *compBytes,
                                         const uint32_t *uncompBytes,
                                         const uint8_t *outerCodecs,
                                         const uint8_t *srcBuf,
                                         size_t srcTotalBytes,
                                         bool srcIsDevice,
                                         uint8_t *dInnerOut,
                                         size_t innerTotalBytes,
                                         uint64_t *innerOffsOut) {
    m8::UmaGpuView srcView;
    if (srcTotalBytes > 0u && !srcView.bindReadOnly(srcBuf, srcTotalBytes, srcIsDevice)) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    const auto *base = static_cast<const uint8_t *>(srcView.ptr);
    std::vector<TenzzaCodecPageDesc> gpuPages;
    uint64_t dstCursor = 0;

    for (uint32_t i = 0; i < numChunks; ++i) {
        dstCursor = (dstCursor + 15ull) & ~15ull;
        innerOffsOut[i] = dstCursor;
        const uint32_t uLen = uncompBytes[i];
        const uint32_t cLen = compBytes[i];
        if (!uLen) {
            if (cLen != 0u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            continue;
        }
        if (srcOffsets[i] > srcTotalBytes || cLen > srcTotalBytes - srcOffsets[i] ||
            dstCursor + uLen > innerTotalBytes) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        const uint8_t oc = outerCodecs[i];
        if (oc == TENZZA_CODEC_NONE) {
            if (cLen != uLen) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(dInnerOut + dstCursor, base + srcOffsets[i], uLen);
            dstCursor += uLen;
            continue;
        }
        if (cLen < sizeof(TzdbOuterFrameHeader)) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        TzdbOuterFrameHeader fhdr{};
        std::memcpy(&fhdr, base + srcOffsets[i], sizeof(fhdr));
        if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
            fhdr.uncompressed_bytes != uLen) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint64_t hdrTot =
            sizeof(TzdbOuterFrameHeader) + uint64_t(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
        if (hdrTot > cLen) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        const uint64_t payBaseOff = srcOffsets[i] + hdrTot;
        const uint64_t payAvail = cLen - hdrTot;
        uint32_t blkDst = 0;
        for (uint32_t b = 0; b < fhdr.num_blocks; ++b) {
            TzdbOuterBlockDesc bd{};
            std::memcpy(&bd, base + srcOffsets[i] + sizeof(fhdr) + size_t(b) * sizeof(bd), sizeof(bd));
            if (bd.payload_offset > payAvail || bd.compressed_bytes > payAvail - bd.payload_offset ||
                bd.uncompressed_bytes > uLen - blkDst) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            if (bd.codec == TENZZA_CODEC_NONE) {
                std::memcpy(dInnerOut + dstCursor + blkDst, base + payBaseOff + bd.payload_offset,
                            bd.uncompressed_bytes);
            } else if (bd.codec == TENZZA_CODEC_SNAPPY || bd.codec == TENZZA_CODEC_LZ4_RAW ||
                       bd.codec == TENZZA_CODEC_RANS_32 || bd.codec == TENZZA_CODEC_LZ4_RANS) {
                gpuPages.push_back(TenzzaCodecPageDesc{
                    payBaseOff + bd.payload_offset, dstCursor + blkDst, bd.compressed_bytes,
                    bd.uncompressed_bytes, int32_t(bd.codec), 0u});
            } else {
                // ZSTD/GZIP outer fallback via CPU ref
                int32_t rc = tenzza_cpu_block_decompress(
                    int32_t(bd.codec), base + payBaseOff + bd.payload_offset, bd.compressed_bytes,
                    dInnerOut + dstCursor + blkDst, bd.uncompressed_bytes, nullptr);
                if (rc != TENZZA_CODEC_OK) return rc;
            }
            blkDst += bd.uncompressed_bytes;
        }
        if (blkDst != uLen) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        dstCursor += uLen;
    }

    if (!gpuPages.empty()) {
        int32_t rc = tenzza_codec_decompress_batch(
            gpuPages.data(), uint32_t(gpuPages.size()),
            static_cast<const uint8_t *>(srcView.ptr), srcTotalBytes,
            dInnerOut, innerTotalBytes,
            TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE,
            nullptr, nullptr, nullptr);
        if (rc != TENZZA_CODEC_OK) return rc;
    }
    return TENZZA_CODEC_OK;
}

// ============================================================================
// GPU .tzdb Fixed Batch Decoder (Outer + Inner on Metal 4 GPU!)
// ============================================================================
extern "C" int32_t tenzza_tzdb_decode_fixed_batch(const TzdbFixedDecodeChunkDesc *chunks,
                                                  uint32_t numChunks, const uint8_t *srcBuf,
                                                  size_t srcTotalBytes, void *dstValues,
                                                  size_t dstValuesBytes, uint64_t *dstValidBits,
                                                  size_t dstValidBytes, uint32_t ioFlags,
                                                  TenzzaStream) try {
    if (!numChunks) return TENZZA_CODEC_OK;
    if (!chunks || !dstValues || ioFlags > 3u) return TENZZA_CODEC_ERR_INVALID_ARG;
    const bool srcDev = (ioFlags & TENZZA_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dstDev = (ioFlags & TENZZA_CODEC_FLAG_DST_DEVICE) != 0u;

    size_t innerTotal = 16u;
    uint64_t maxRowEnd = 0;
    std::vector<uint64_t> srcOffs(numChunks);
    std::vector<uint32_t> cBytes(numChunks), uBytes(numChunks);
    std::vector<uint8_t> oCodecs(numChunks);

    for (uint32_t i = 0; i < numChunks; ++i) {
        const auto &c = chunks[i];
        if (c.elem_bytes != 1u && c.elem_bytes != 2u && c.elem_bytes != 4u &&
            c.elem_bytes != 8u && c.elem_bytes != 16u) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        const size_t valOff = size_t(c.dst_row_offset) * c.elem_bytes;
        const size_t valLen = size_t(c.row_count) * c.elem_bytes;
        if (valOff > dstValuesBytes || valLen > dstValuesBytes - valOff) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        maxRowEnd = std::max(maxRowEnd, c.dst_row_offset + uint64_t(c.row_count));
        srcOffs[i] = c.src_offset;
        cBytes[i] = (c.validity_mode == TZDB_VAL_ALL_NULL) ? 0u : c.compressed_bytes;
        uBytes[i] = (c.validity_mode == TZDB_VAL_ALL_NULL) ? 0u : c.uncompressed_bytes;
        oCodecs[i] = (c.validity_mode == TZDB_VAL_ALL_NULL) ? uint8_t(TENZZA_CODEC_NONE) : c.outer_codec;
        innerTotal = ((innerTotal + 15u) & ~size_t(15u)) + uBytes[i];
    }

    DevBuf dInner;
    if (!dInner.alloc(std::max<size_t>(16u, innerTotal))) return TENZZA_CODEC_ERR_DEVICE;
    std::vector<uint64_t> innerOffs(numChunks, 0);
    int32_t orc = m8::gpuDecompressTzdbOuterChunks(
        numChunks, srcOffs.data(), cBytes.data(), uBytes.data(), oCodecs.data(),
        srcBuf, srcTotalBytes, srcDev, static_cast<uint8_t *>(dInner.ptr), dInner.bytes,
        innerOffs.data());
    if (orc != TENZZA_CODEC_OK) return orc;

    // Parse inner chunk headers on UMA (zero-copy!) and build GPU jobs + RLE prefix table
    const auto *inBase = static_cast<const uint8_t *>(dInner.ptr);
    std::vector<GpuFixedJob> jobs(numChunks);
    std::vector<GpuTileDesc> tiles;
    std::vector<uint32_t> deltaJobs;
    std::vector<uint32_t> rlePrefix;
    constexpr uint32_t kTileRows = 1024u;

    for (uint32_t i = 0; i < numChunks; ++i) {
        const auto &c = chunks[i];
        GpuFixedJob j{};
        j.innerOff = innerOffs[i];
        j.dstRowOff = c.dst_row_offset;
        j.rowCount = c.row_count;
        j.elemBytes = c.elem_bytes;
        j.innerCodec = c.inner_codec;
        j.validityMode = c.validity_mode;
        const uint32_t inLen = uBytes[i];
        const uint32_t vbytes = (c.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(c.row_count) : 0u;
        if (c.validity_mode != TZDB_VAL_ALL_NULL && vbytes > inLen) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        j.validOff = (c.validity_mode == TZDB_VAL_BITMASK) ? (innerOffs[i] + inLen - vbytes) : 0ull;

        const uint8_t *in = inBase + innerOffs[i];
        bool isDelta = false;

        if (c.row_count == 0u) {
            jobs[i] = j;
            continue;
        }
        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            // handled directly in tile kernel
        } else if (c.inner_codec == TZDB_INNER_CONSTANT) {
            const uint32_t need = (c.elem_bytes == 16u) ? 16u : 8u;
            if (inLen < need + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        } else if (c.inner_codec == TZDB_INNER_RAW_FIXED) {
            TzdbInnerRawFixedHeader hdr{};
            if (inLen < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(&hdr, in, sizeof(hdr));
            if (hdr.num_rows != c.row_count || hdr.elem_bytes != c.elem_bytes ||
                sizeof(hdr) + uint64_t(c.row_count) * c.elem_bytes + vbytes > inLen) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            j.dataOff = sizeof(hdr);
        } else if (c.inner_codec == TZDB_INNER_FOR_BP) {
            TzdbInnerForBpHeader hdr{};
            if (inLen < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(&hdr, in, sizeof(hdr));
            const uint32_t pbytes = tzdb_bitpack_bytes_u64(c.row_count, hdr.bit_width);
            if (hdr.num_rows != c.row_count || hdr.elem_bytes != c.elem_bytes || hdr.bit_width > 64u ||
                sizeof(hdr) + pbytes + vbytes > inLen) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            std::memcpy(&j.baseVal, &hdr.base_val, 8u);
            j.auxU0 = hdr.bit_width;
            j.dataOff = sizeof(hdr);
        } else if (c.inner_codec == TZDB_INNER_DELTA_FOR_BP) {
            TzdbInnerDeltaForBpHeader hdr{};
            if (inLen < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(&hdr, in, sizeof(hdr));
            const uint32_t nd = (c.row_count > 1u) ? (c.row_count - 1u) : 0u;
            const uint32_t pbytes = tzdb_bitpack_bytes_u64(nd, hdr.bit_width);
            if (hdr.num_rows != c.row_count || hdr.elem_bytes != c.elem_bytes || hdr.bit_width > 64u ||
                sizeof(hdr) + pbytes + vbytes > inLen) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            std::memcpy(&j.baseVal, &hdr.first_val, 8u);
            std::memcpy(&j.auxU64, &hdr.min_delta, 8u);
            j.auxU0 = hdr.bit_width;
            j.dataOff = sizeof(hdr);
            isDelta = true;
        } else if (c.inner_codec == TZDB_INNER_DICT_BP) {
            TzdbInnerDictBpHeader hdr{};
            if (inLen < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(&hdr, in, sizeof(hdr));
            const uint32_t dpad = tzdb_align_up_u32(hdr.num_dict * c.elem_bytes, 4u);
            const uint32_t pbytes = tzdb_bitpack_bytes_u32(c.row_count, hdr.bit_width);
            if (hdr.num_dict == 0u || hdr.num_rows != c.row_count || hdr.elem_bytes != c.elem_bytes ||
                hdr.bit_width > 32u || sizeof(hdr) + dpad + pbytes + vbytes > inLen) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            j.auxU0 = hdr.bit_width;
            j.auxU1 = dpad;
            j.dataOff = sizeof(hdr);
            j.dictLimit = hdr.num_dict;
        } else if (c.inner_codec == TZDB_INNER_BYTE_SPLIT) {
            TzdbInnerByteSplitHeader hdr{};
            if (inLen < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(&hdr, in, sizeof(hdr));
            const uint64_t pbytes = uint64_t(hdr.active_bytes) * c.row_count;
            if (hdr.num_rows != c.row_count || hdr.elem_bytes != c.elem_bytes ||
                hdr.active_bytes == 0u || hdr.active_bytes > c.elem_bytes ||
                sizeof(hdr) + pbytes + vbytes > inLen) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            j.baseVal = hdr.base_val;
            j.auxU64 = ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ull) ? hdr.scale_factor : 1ull;
            j.auxU0 = hdr.active_bytes;
            j.dataOff = sizeof(hdr);
            isDelta = (hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u;
        } else if (c.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
            TzdbInnerDictBsHeader hdr{};
            if (inLen < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(&hdr, in, sizeof(hdr));
            const uint32_t dpad = tzdb_align_up_u32(hdr.num_dict * c.elem_bytes, 8u);
            const uint64_t pbytes = uint64_t(hdr.code_bytes) * c.row_count;
            if (hdr.num_dict == 0u || hdr.num_rows != c.row_count || hdr.elem_bytes != c.elem_bytes ||
                (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
                sizeof(hdr) + dpad + pbytes + vbytes > inLen) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            j.auxU0 = hdr.code_bytes;
            j.auxU1 = dpad;
            j.dataOff = sizeof(hdr);
            j.dictLimit = hdr.num_dict;
        } else if (c.inner_codec == TZDB_INNER_RLE) {
            TzdbInnerRleHeader hdr{};
            if (inLen < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(&hdr, in, sizeof(hdr));
            const uint32_t vpad = tzdb_align_up_u32(hdr.num_runs * c.elem_bytes, 4u);
            if (hdr.num_runs == 0u || hdr.num_rows != c.row_count || hdr.elem_bytes != c.elem_bytes ||
                sizeof(hdr) + vpad + uint64_t(hdr.num_runs) * 4ull + vbytes > inLen) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            j.auxU0 = hdr.num_runs;
            j.auxU1 = uint32_t(rlePrefix.size());
            j.dataOff = sizeof(hdr);
            const uint8_t *lens = in + sizeof(hdr) + vpad;
            uint32_t acc = 0;
            for (uint32_t r = 0; r < hdr.num_runs; ++r) {
                rlePrefix.push_back(acc);
                uint32_t rl = tzdb_read_u32_le(lens + size_t(r) * 4u);
                if (rl > c.row_count - acc) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                acc += rl;
            }
            if (acc != c.row_count) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        } else {
            return TENZZA_CODEC_ERR_UNSUPPORTED;
        }

        jobs[i] = j;
        if (isDelta) {
            deltaJobs.push_back(i);
        } else {
            for (uint32_t s = 0; s < c.row_count; s += kTileRows) {
                tiles.push_back(GpuTileDesc{i, s, std::min<uint32_t>(kTileRows, c.row_count - s), 0u});
            }
        }
    }

    m8::UmaGpuView dstValView, dstValidView;
    if (!dstValView.bindWrite(dstValues, dstValuesBytes, dstDev)) return TENZZA_CODEC_ERR_INVALID_ARG;
    if (dstValidBits && !dstValidView.bindWrite(dstValidBits, dstValidBytes, dstDev)) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }

    DevBuf dJobs, dTiles, dDelta, dRle;
    if (!dJobs.alloc(jobs.size() * sizeof(GpuFixedJob))) return TENZZA_CODEC_ERR_DEVICE;
    std::memcpy(dJobs.ptr, jobs.data(), jobs.size() * sizeof(GpuFixedJob));
    if (!rlePrefix.empty()) {
        if (!dRle.alloc(rlePrefix.size() * 4u)) return TENZZA_CODEC_ERR_DEVICE;
        std::memcpy(dRle.ptr, rlePrefix.data(), rlePrefix.size() * 4u);
    }

    {
        m8::BatchScope batch;
        if (!tiles.empty()) {
            if (!dTiles.alloc(tiles.size() * sizeof(GpuTileDesc))) return TENZZA_CODEC_ERR_DEVICE;
            std::memcpy(dTiles.ptr, tiles.data(), tiles.size() * sizeof(GpuTileDesc));
            if (!m8::dispatchGroups("tzdb_inner_fixed_decode_tiles", tiles.size(), 256u,
                                    {dJobs.ptr, dTiles.ptr, dInner.ptr, dRle.ptr, dstValView.ptr})) {
                return TENZZA_CODEC_ERR_DEVICE;
            }
        }
        if (!deltaJobs.empty()) {
            if (!dDelta.alloc(deltaJobs.size() * 4u)) return TENZZA_CODEC_ERR_DEVICE;
            std::memcpy(dDelta.ptr, deltaJobs.data(), deltaJobs.size() * 4u);
            if (!m8::dispatchGroups("tzdb_inner_fixed_delta_decode", deltaJobs.size(), 256u,
                                    {dJobs.ptr, dDelta.ptr, dInner.ptr, dstValView.ptr})) {
                return TENZZA_CODEC_ERR_DEVICE;
            }
        }
        if (dstValidBits && maxRowEnd > 0u) {
            const size_t totalWords = size_t((maxRowEnd + 63ull) / 64ull);
            if (totalWords * 8u > dstValidBytes) return TENZZA_CODEC_ERR_INVALID_ARG;
            uint32_t nj = numChunks;
            if (!m8::dispatch("tzdb_write_valid_words", totalWords,
                              {dJobs.ptr, dInner.ptr, dstValidView.ptr}, &nj, sizeof(nj))) {
                return TENZZA_CODEC_ERR_DEVICE;
            }
        }
    }
    if (!m8::flush()) return TENZZA_CODEC_ERR_DEVICE;
    dstValView.copyBackIfNeeded(dstValues, dstValuesBytes);
    if (dstValidBits) dstValidView.copyBackIfNeeded(dstValidBits, dstValidBytes);
    return TENZZA_CODEC_OK;
} catch (...) {
    return TENZZA_CODEC_ERR_DEVICE;
}

// ============================================================================
// GPU .tzdb Varchar Batch Decoder (Outer GPU + FC Dict GPU + Backwards LOCAL_DICT)
// ============================================================================
extern "C" int32_t tenzza_tzdb_decode_varchar_batch(const TzdbVarcharDecodeChunkDesc *chunks,
                                                    uint32_t numChunks, const uint8_t *srcBuf,
                                                    size_t srcTotalBytes,
                                                    TzdbVarcharDecodedBatchOut *out,
                                                    uint32_t ioFlags, TenzzaStream) try {
    if (!numChunks) return TENZZA_CODEC_OK;
    if (!chunks || !out || !out->out_rg_meta || ioFlags > 3u) return TENZZA_CODEC_ERR_INVALID_ARG;
    const bool srcDev = (ioFlags & TENZZA_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dstDev = (ioFlags & TENZZA_CODEC_FLAG_DST_DEVICE) != 0u;

    size_t innerTotal = 16u;
    std::vector<uint64_t> srcOffs(numChunks);
    std::vector<uint32_t> cBytes(numChunks), uBytes(numChunks);
    std::vector<uint8_t> oCodecs(numChunks);
    for (uint32_t i = 0; i < numChunks; ++i) {
        const auto &c = chunks[i];
        srcOffs[i] = c.src_offset;
        cBytes[i] = (c.validity_mode == TZDB_VAL_ALL_NULL) ? 0u : c.compressed_bytes;
        uBytes[i] = (c.validity_mode == TZDB_VAL_ALL_NULL) ? 0u : c.uncompressed_bytes;
        oCodecs[i] = (c.validity_mode == TZDB_VAL_ALL_NULL) ? uint8_t(TENZZA_CODEC_NONE) : c.outer_codec;
        innerTotal = ((innerTotal + 15u) & ~size_t(15u)) + uBytes[i];
    }

    DevBuf dInner;
    if (!dInner.alloc(std::max<size_t>(16u, innerTotal))) return TENZZA_CODEC_ERR_DEVICE;
    std::vector<uint64_t> innerOffs(numChunks, 0);
    int32_t orc = m8::gpuDecompressTzdbOuterChunks(
        numChunks, srcOffs.data(), cBytes.data(), uBytes.data(), oCodecs.data(),
        srcBuf, srcTotalBytes, srcDev, static_cast<uint8_t *>(dInner.ptr), dInner.bytes,
        innerOffs.data());
    if (orc != TENZZA_CODEC_OK) return orc;

    if (m8::hasPendingWork() && dstDev) m8::flush();
    const auto *inBase = static_cast<const uint8_t *>(dInner.ptr);

    uint64_t bytesCursor = 0, endsCursor = 0, codesCursor = 0;
    std::vector<GpuFcGroupJob> fcJobs;

    for (uint32_t i = 0; i < numChunks; ++i) {
        const auto &c = chunks[i];
        auto &meta = out->out_rg_meta[i];
        meta = {};
        meta.row_start = c.row_start;
        meta.row_count = c.row_count;
        meta.empty_code = TZDB_NO_EMPTY_CODE;
        meta.bytes_off = bytesCursor;
        meta.dict_ends_off = endsCursor;
        meta.codes_off = codesCursor;

        if (codesCursor + c.row_count > out->codes_cap) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        uint32_t *rgCodes = out->d_codes ? (out->d_codes + codesCursor) : nullptr;
        const uint8_t *in = inBase + innerOffs[i];
        const uint32_t inLen = uBytes[i];

        if (c.validity_mode == TZDB_VAL_ALL_NULL || c.row_count == 0u) {
            meta.dict_entries = 1u;
            meta.has_null = (c.row_count > 0u) ? 1u : 0u;
            meta.bit_width = 0u;
            meta.bytes_len = 0u;
            if (endsCursor + 1u > out->dict_ends_cap) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            if (out->d_dict_ends) out->d_dict_ends[endsCursor] = 0u;
            if (rgCodes && c.row_count) std::memset(rgCodes, 0, size_t(c.row_count) * 4u);
            if (out->d_dict_weights) out->d_dict_weights[endsCursor] = c.row_count;
            if (out->d_dict_full_hash) out->d_dict_full_hash[endsCursor] = 0ull;
            if (out->d_dict_entry_len) out->d_dict_entry_len[endsCursor] = 0xFFFFu;
            endsCursor += 1u;
            codesCursor += c.row_count;
            continue;
        }

        if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            const uint32_t vbytes = (c.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(c.row_count) : 0u;
            TzdbInnerVarcharConstHeader hdr{};
            if (inLen < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(&hdr, in, sizeof(hdr));
            if (hdr.num_rows != c.row_count || sizeof(hdr) + hdr.str_len + vbytes > inLen) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            if (endsCursor + 2u > out->dict_ends_cap || bytesCursor + hdr.str_len > out->bytes_cap) {
                return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            }
            meta.dict_entries = 2u;
            meta.empty_code = (hdr.str_len == 0u) ? 1u : TZDB_NO_EMPTY_CODE;
            meta.has_null = (c.validity_mode == TZDB_VAL_BITMASK) ? 1u : 0u;
            meta.bit_width = 1u;
            meta.bytes_len = hdr.str_len;
            if (hdr.str_len && out->d_bytes) std::memcpy(out->d_bytes + bytesCursor, in + sizeof(hdr), hdr.str_len);
            if (out->d_dict_ends) {
                out->d_dict_ends[endsCursor] = 0u;
                out->d_dict_ends[endsCursor + 1u] = hdr.str_len;
            }
            const auto *vw = (c.validity_mode == TZDB_VAL_BITMASK)
                ? reinterpret_cast<const uint64_t *>(in + inLen - vbytes) : nullptr;
            uint32_t w0 = 0u, w1 = 0u;
            for (uint32_t r = 0; r < c.row_count; ++r) {
                const bool ok = !vw || (((vw[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
                if (rgCodes) rgCodes[r] = ok ? 1u : 0u;
                if (ok) ++w1; else ++w0;
            }
            if (out->d_dict_weights) { out->d_dict_weights[endsCursor] = w0; out->d_dict_weights[endsCursor + 1u] = w1; }
            if (out->d_dict_full_hash) {
                out->d_dict_full_hash[endsCursor] = 0ull;
                out->d_dict_full_hash[endsCursor + 1u] = hdr.str_len ? m8::tzdbHashBytes64(in + sizeof(hdr), hdr.str_len) : 0ull;
            }
            if (out->d_dict_entry_len) {
                out->d_dict_entry_len[endsCursor] = 0xFFFFu;
                out->d_dict_entry_len[endsCursor + 1u] = uint16_t(std::min<uint32_t>(hdr.str_len, 0xFFFEu));
            }
            bytesCursor += hdr.str_len;
            endsCursor += 2u;
            codesCursor += c.row_count;
            continue;
        }

        if (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
            TzdbInnerVarcharFcDictHeader fh{};
            if (inLen < sizeof(fh)) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(&fh, in, sizeof(fh));
            if (fh.dict_entries == 0u || fh.restart_interval != TZDB_FC_RESTART_INTERVAL || fh.bit_width > 32u) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            const uint32_t ng = (fh.dict_entries + 15u) / 16u;
            const size_t offRo = sizeof(fh);
            const size_t offRoo = offRo + size_t(ng) * 4u;
            const size_t offFc = offRoo + size_t(ng) * 4u;
            const size_t offCodes = offFc + tzdb_align_up_u32(fh.fc_stream_bytes, 4u);
            if (offCodes + fh.codes_bytes > inLen) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            if (endsCursor + fh.dict_entries > out->dict_ends_cap ||
                bytesCursor + fh.total_dict_bytes > out->bytes_cap) {
                return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            }
            meta.dict_entries = fh.dict_entries;
            meta.empty_code = fh.empty_code;
            meta.has_null = fh.has_null;
            meta.bit_width = fh.bit_width;
            meta.bytes_len = fh.total_dict_bytes;

            for (uint32_t g = 0; g < ng; ++g) {
                fcJobs.push_back(GpuFcGroupJob{
                    innerOffs[i] + offFc, innerOffs[i] + offRo, innerOffs[i] + offRoo,
                    bytesCursor, endsCursor, fh.dict_entries, fh.total_dict_bytes,
                    fh.fc_stream_bytes, g, 1u});
            }
            if (out->d_dict_weights) std::memset(out->d_dict_weights + endsCursor, 0, size_t(fh.dict_entries) * 4u);
            const uint8_t *packed = in + offCodes;
            for (uint32_t r = 0; r < c.row_count; ++r) {
                const uint32_t code = tzdb_unpack_u32(packed, r, fh.bit_width);
                if (code >= fh.dict_entries) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                if (rgCodes) rgCodes[r] = code;
                if (out->d_dict_weights) ++out->d_dict_weights[endsCursor + code];
            }
            bytesCursor += fh.total_dict_bytes;
            endsCursor += fh.dict_entries;
            codesCursor += c.row_count;
            continue;
        }

        if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            TzdbInnerVarcharDictSubstreamHeader sh{};
            if (inLen < sizeof(sh)) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(&sh, in, sizeof(sh));
            const uint64_t codePlaneBytes = uint64_t(sh.code_bytes) * c.row_count;
            if (sh.num_rows != c.row_count || sh.dict_entries == 0u || sh.code_bytes < 1u || sh.code_bytes > 3u) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            if (endsCursor + sh.dict_entries > out->dict_ends_cap ||
                bytesCursor + sh.total_dict_bytes > out->bytes_cap) {
                return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            }
            meta.dict_entries = sh.dict_entries;
            meta.empty_code = sh.empty_code;
            meta.has_null = sh.has_null;
            meta.bit_width = (sh.dict_entries <= 1u) ? 0u : (32u - uint32_t(__builtin_clz(sh.dict_entries - 1u)));
            meta.bytes_len = sh.total_dict_bytes;

            const size_t offEnds = sizeof(sh);
            const uint8_t *cp = nullptr;
            if (sh.ends_mode == 2u) {
                const uint32_t ng = (sh.dict_entries + 15u) / 16u;
                const size_t offRo = offEnds;
                const size_t offRoo = offRo + size_t(ng) * 4u;
                const size_t offFc = offEnds + tzdb_align_up_u64(sh.ends_bytes, 8u);
                const size_t offCodes = offFc + tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
                if (offCodes + codePlaneBytes > inLen) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                cp = in + offCodes;
                for (uint32_t g = 0; g < ng; ++g) {
                    fcJobs.push_back(GpuFcGroupJob{
                        innerOffs[i] + offFc, innerOffs[i] + offRo, innerOffs[i] + offRoo,
                        bytesCursor, endsCursor, sh.dict_entries, sh.total_dict_bytes,
                        sh.fc_stream_bytes, g, 1u});
                }
            } else {
                const size_t offBytes = offEnds + tzdb_align_up_u64(sh.ends_bytes, 8u);
                const size_t offCodes = offBytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
                if (offCodes + codePlaneBytes > inLen) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                cp = in + offCodes;
                uint32_t *rgEnds = out->d_dict_ends ? (out->d_dict_ends + endsCursor) : nullptr;
                if (rgEnds) {
                    if (sh.ends_mode == 0u) {
                        std::memcpy(rgEnds, in + offEnds, size_t(sh.dict_entries) * 4u);
                    } else {
                        uint32_t acc = 0;
                        rgEnds[0] = 0;
                        for (uint32_t e = 1; e < sh.dict_entries; ++e) {
                            uint16_t l16 = 0;
                            std::memcpy(&l16, in + offEnds + size_t(e) * 2u, 2u);
                            acc += l16;
                            rgEnds[e] = acc;
                        }
                    }
                }
                if (sh.total_dict_bytes && out->d_bytes) {
                    if (sh.bytes_backwards == 1u) {
                        std::memcpy(out->d_bytes + bytesCursor, in + offBytes, sh.total_dict_bytes);
                    } else if (rgEnds) {
                        // Convert forward bytes to backwards LOCAL_DICT layout
                        for (uint32_t e = 1; e < sh.dict_entries; ++e) {
                            uint32_t e0 = rgEnds[e - 1u], e1 = rgEnds[e];
                            uint32_t sl = (e1 >= e0) ? (e1 - e0) : 0u;
                            if (sl) {
                                std::memcpy(out->d_bytes + bytesCursor + (sh.total_dict_bytes - e1),
                                            in + offBytes + e0, sl);
                            }
                        }
                    }
                }
            }
            if (out->d_dict_weights) std::memset(out->d_dict_weights + endsCursor, 0, size_t(sh.dict_entries) * 4u);
            for (uint32_t r = 0; r < c.row_count; ++r) {
                uint32_t code = cp[r];
                if (sh.code_bytes >= 2u) code |= uint32_t(cp[size_t(c.row_count) + r]) << 8u;
                if (sh.code_bytes >= 3u) code |= uint32_t(cp[size_t(2u) * c.row_count + r]) << 16u;
                if (code >= sh.dict_entries) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                if (rgCodes) rgCodes[r] = code;
                if (out->d_dict_weights) ++out->d_dict_weights[endsCursor + code];
            }
            bytesCursor += sh.total_dict_bytes;
            endsCursor += sh.dict_entries;
            codesCursor += c.row_count;
            continue;
        }

        if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
            const uint32_t vbytes = (c.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(c.row_count) : 0u;
            TzdbInnerVarcharRawHeader hdr{};
            if (inLen < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(&hdr, in, sizeof(hdr));
            const size_t offBytes = sizeof(hdr) + (size_t(c.row_count) + 1u) * 4u;
            if (hdr.num_rows != c.row_count || offBytes + hdr.total_bytes + vbytes > inLen) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            const uint32_t dictEntries = c.row_count + 1u;
            if (endsCursor + dictEntries > out->dict_ends_cap ||
                bytesCursor + hdr.total_bytes > out->bytes_cap) {
                return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            }
            meta.dict_entries = dictEntries;
            meta.has_null = (c.validity_mode == TZDB_VAL_BITMASK) ? 1u : 0u;
            meta.bit_width = (dictEntries <= 1u) ? 0u : (32u - uint32_t(__builtin_clz(dictEntries - 1u)));
            meta.bytes_len = hdr.total_bytes;
            const auto *vw = (c.validity_mode == TZDB_VAL_BITMASK)
                ? reinterpret_cast<const uint64_t *>(in + inLen - vbytes) : nullptr;
            if (out->d_dict_ends) out->d_dict_ends[endsCursor] = 0u;
            if (out->d_dict_weights) out->d_dict_weights[endsCursor] = 0u;
            uint32_t acc = 0;
            for (uint32_t r = 0; r < c.row_count; ++r) {
                const bool ok = !vw || (((vw[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
                const uint32_t b0 = tzdb_read_u32_le(in + sizeof(hdr) + size_t(r) * 4u);
                const uint32_t b1 = tzdb_read_u32_le(in + sizeof(hdr) + size_t(r + 1u) * 4u);
                const uint32_t sl = (ok && b1 >= b0) ? (b1 - b0) : 0u;
                acc += sl;
                if (sl && out->d_bytes) {
                    std::memcpy(out->d_bytes + bytesCursor + (hdr.total_bytes - acc), in + offBytes + b0, sl);
                }
                if (out->d_dict_ends) out->d_dict_ends[endsCursor + 1u + r] = acc;
                if (rgCodes) rgCodes[r] = ok ? (r + 1u) : 0u;
                if (out->d_dict_weights) {
                    if (ok) out->d_dict_weights[endsCursor + 1u + r] = 1u;
                    else { out->d_dict_weights[endsCursor + 1u + r] = 0u; ++out->d_dict_weights[endsCursor]; }
                }
                if (ok && sl == 0u && meta.empty_code == TZDB_NO_EMPTY_CODE) meta.empty_code = r + 1u;
            }
            bytesCursor += hdr.total_bytes;
            endsCursor += dictEntries;
            codesCursor += c.row_count;
            continue;
        }
        return TENZZA_CODEC_ERR_UNSUPPORTED;
    }

    // Dispatch all 16-entry Front-Coded dictionary restart groups in parallel on Metal 4 GPU!
    if (!fcJobs.empty() && out->d_bytes && out->d_dict_ends) {
        m8::UmaGpuView bytesView, endsView;
        if (!bytesView.bindWrite(out->d_bytes, std::max<size_t>(16u, bytesCursor), dstDev) ||
            !endsView.bindWrite(out->d_dict_ends, std::max<size_t>(16u, endsCursor * 4u), dstDev)) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        DevBuf dFc;
        if (!dFc.alloc(fcJobs.size() * sizeof(GpuFcGroupJob))) return TENZZA_CODEC_ERR_DEVICE;
        std::memcpy(dFc.ptr, fcJobs.data(), fcJobs.size() * sizeof(GpuFcGroupJob));
        if (!m8::dispatch("vnative_fc_dict_decode", fcJobs.size(),
                          {dFc.ptr, dInner.ptr, bytesView.ptr, endsView.ptr}) ||
            !m8::flush()) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        bytesView.copyBackIfNeeded(out->d_bytes, bytesCursor);
        endsView.copyBackIfNeeded(out->d_dict_ends, endsCursor * 4u);
    }

    // Populate optional hash / entry_len arrays for decoded dictionaries
    if (out->d_dict_full_hash || out->d_dict_entry_len) {
        for (uint32_t i = 0; i < numChunks; ++i) {
            const auto &m = out->out_rg_meta[i];
            if (m.dict_entries == 0u) continue;
            if (out->d_dict_full_hash) out->d_dict_full_hash[m.dict_ends_off] = 0ull;
            if (out->d_dict_entry_len) out->d_dict_entry_len[m.dict_ends_off] = 0xFFFFu;
            for (uint32_t e = 1u; e < m.dict_entries; ++e) {
                const uint32_t e0 = out->d_dict_ends[m.dict_ends_off + e - 1u];
                const uint32_t e1 = out->d_dict_ends[m.dict_ends_off + e];
                const uint32_t sl = (e1 >= e0) ? (e1 - e0) : 0u;
                if (out->d_dict_full_hash) {
                    out->d_dict_full_hash[m.dict_ends_off + e] =
                        sl ? m8::tzdbHashBytes64(out->d_bytes + m.bytes_off + (m.bytes_len - e1), sl) : 0ull;
                }
                if (out->d_dict_entry_len) {
                    out->d_dict_entry_len[m.dict_ends_off + e] = uint16_t(std::min<uint32_t>(sl, 0xFFFEu));
                }
            }
        }
    }
    return TENZZA_CODEC_OK;
} catch (...) {
    return TENZZA_CODEC_ERR_DEVICE;
}
