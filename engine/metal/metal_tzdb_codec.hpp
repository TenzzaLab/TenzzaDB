#pragma once

#include "tenzza_storage_api.h"
#include "tenzza_tzdb_format.h"
#include <cstddef>
#include <cstdint>

namespace m8 {

// Zero-copy UMA buffer handle: if `hostPtr` is already a registered Metal device buffer OR is
// 4 KiB page-aligned with `len` page-aligned (or zero-copy mappable), wraps with ZERO copy via
// `[MTLDevice newBufferWithBytesNoCopy:length:options:deallocator:]`; otherwise stages once.
struct UmaGpuView {
    void *ptr = nullptr;
    bool ownedDeviceAlloc = false;
    bool ownedExternalNoCopy = false;
    UmaGpuView() = default;
    UmaGpuView(const UmaGpuView &) = delete;
    UmaGpuView &operator=(const UmaGpuView &) = delete;
    ~UmaGpuView();
    bool bindReadOnly(const void *src, size_t bytes, bool isDevice);
    bool bindWrite(void *dst, size_t bytes, bool isDevice);
    bool copyBackIfNeeded(void *dst, size_t bytes) const;
};

// Batch outer-frame decompression of `.tzdb` chunks on Metal 4 GPU (NONE / SNAPPY / LZ4_RAW /
// RANS_32 / LZ4_RANS). Writes concatenated inner payloads into `dInnerOut` with per-chunk offsets
// in `innerOffsOut[i]`. Returns TENZZA_CODEC_OK (0) on success.
int32_t gpuDecompressTzdbOuterChunks(uint32_t numChunks,
                                     const uint64_t *srcOffsets,
                                     const uint32_t *compBytes,
                                     const uint32_t *uncompBytes,
                                     const uint8_t *outerCodecs,
                                     const uint8_t *srcBuf,
                                     size_t srcTotalBytes,
                                     bool srcIsDevice,
                                     uint8_t *dInnerOut,
                                     size_t innerTotalBytes,
                                     uint64_t *innerOffsOut);

// GPU hash helper matching CUDA DevHashBytes64 bit-for-bit.
uint64_t tzdbHashBytes64(const uint8_t *bytes, uint32_t len);

} // namespace m8
