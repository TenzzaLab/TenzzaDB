#pragma once

#include "tenzza_storage_api.h"
#include "tenzza_types.h"
#include <cstddef>
#include <cstdint>
#include <memory>

namespace m8 {

// Direct O(1) random-access compressed view of a resident 32-row-aligned FOR+BP fixed column.
// Each 32-row block occupies `bitWidth` uint32_t words (bitWidth in 0..63; 0 = constant column).
struct FixedCompView {
    const uint32_t *packed = nullptr;
    const uint64_t *validBits = nullptr;
    uint64_t baseVal = 0;
    uint64_t rowCount = 0;
    uint8_t bitWidth = 0;
    uint8_t srcWidth = 0;
    uint8_t isSigned = 0;
    uint8_t hasNulls = 0;
};

// DuckDB compressed fixed segment GPU uploader -> compact FOR+BP COL_FIXED_COMP residency.
int uploadFixedComp(TenzzaColKey key, const TenzzaFixedCompSegInput *segs, uint32_t numSegs,
                    uint64_t totalRows, int32_t srcWidthBytes, int32_t isSigned, int32_t hasNull);

// Direct `.tzdb` compressed fixed GPU uploader -> compact FOR+BP COL_FIXED_COMP residency.
int uploadTzdbFixedCol(TenzzaColKey key, const TzdbFixedDecodeChunkDesc *chunks, uint32_t numChunks,
                       const uint8_t *srcBuf, size_t srcTotalBytes, uint64_t totalRows,
                       int32_t hasNull, int32_t colType);

// Zero-copy UMA streaming `.tzdb` fixed GPU uploader -> compact FOR+BP COL_FIXED_COMP residency.
int uploadTzdbFixedStream(TenzzaColKey key, const TzdbFixedDecodeChunkDesc *chunks,
                          uint32_t numChunks, uint64_t totalRows, int32_t hasNull, int32_t colType,
                          TenzzaTzdbFixedWaveReadFn waveReadFn, void *waveCtx);

// Install a GPU-decoded fixed column (transfers ownership of `dData`/`dBits`, compresses to
// 32-row-aligned FOR+BP if beneficial unless `allowCompress == false`).
int installGpuFixedColumn(TenzzaColKey key, void *&dFlatInOut, size_t flatBytes, void *&dBitsInOut,
                          size_t bitsBytes, uint64_t totalRows, uint32_t srcWidth, bool isSigned,
                          bool allowCompress, uint64_t compSegsDelta, int32_t reportedLayout);

} // namespace m8
