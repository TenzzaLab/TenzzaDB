#pragma once

#include "tenzza_storage_api.h"
#include "tenzza_string_api.h"
#include "tenzza_types.h"
#include <cstddef>
#include <cstdint>
#include <memory>

namespace m8 {

enum class VarcharMode : uint8_t {
    Flat = 0,
    Dict32 = 1,
    DictPacked = 2,
    NativeLocalDict = 3,
    NativeFsst = 4,
};

struct VarcharBuf {
    void *ptr = nullptr;
    size_t bytes = 0;
    VarcharBuf() = default;
    VarcharBuf(const VarcharBuf &) = delete;
    VarcharBuf &operator=(const VarcharBuf &) = delete;
    ~VarcharBuf();
};

// Detachable Tier-1.5 soft cache (reclaimed BEFORE ever evicting base resident columns).
struct VarcharSoftCache {
    VarcharBuf lazyCodes;  // for DictPacked -> 32-bit dCodes
    VarcharBuf lazyData;   // for NativeLocalDict / NativeFsst -> flat dData
    VarcharBuf lazyOffs;   // flat dOffs[rows + 1]
    VarcharBuf lazyLens;   // flat dLens[rows]
    VarcharBuf lazyValid;  // flat dValidBits (when NativeLocalDict materializes)
    uint64_t flatByteCount = 0;
    bool flatHasNulls = false;
    uint64_t totalBytes() const {
        return lazyCodes.bytes + lazyData.bytes + lazyOffs.bytes + lazyLens.bytes + lazyValid.bytes;
    }
};

struct VarcharEntry {
    VarcharMode mode = VarcharMode::Flat;
    int32_t reportedLayout = TENZZA_COL_VARCHAR_FLAT;
    bool isDict = false;
    bool isMonotonicFlat = false;
    uint64_t totalRows = 0;
    uint32_t dictCard = 0;
    uint64_t byteCount = 0;
    bool hasNulls = false;
    bool pinned = false;
    uint64_t lastUsed = 0;
    uint64_t lastQueryEpoch = 0;

    // Base flat / dict buffers (owned by VarcharEntry)
    void *dData = nullptr;
    uint32_t *dOffs = nullptr;
    uint32_t *dLens = nullptr;
    uint32_t *dCodes = nullptr;       // Dict32 only
    uint64_t *dValidBits = nullptr;

    // DictPacked compact bitpacked codes (32-row aligned, codeBitWidth in 0..16)
    uint32_t *dPackedCodes = nullptr;
    uint32_t codeBitWidth = 0;

    // NativeLocalDict per-RG compressed storage (concatenated dict in dData/dOffs/dLens)
    void *dLdSegs = nullptr;
    void *dLdPacked = nullptr;
    void *dLdValidSrc = nullptr;
    uint32_t numLdSegs = 0;
    uint32_t totalLdEntries = 0;

    // NativeFsst per-RG compressed FSST storage (ZERO flat decode on upload!)
    void *dFsstSegs = nullptr;
    void *dFsstCBytes = nullptr;
    uint32_t *dFsstRowCOff = nullptr;
    uint32_t *dFsstRowCLen = nullptr;
    uint64_t *dFsstSymTables = nullptr;
    uint8_t *dFsstSymLens = nullptr;
    uint32_t numFsstSegs = 0;

    // Detachable Tier-1.5 soft cache (protected by store mutex)
    std::shared_ptr<VarcharSoftCache> softCache;

    size_t residentBytes = 0;
    ~VarcharEntry();
};

// Pin a resident VARCHAR column for general operators (materializes lazyCodes/lazyFlat on GPU
// into Tier-1.5 softCache if needed, and retains both entry + softCache for pending GPU work).
std::shared_ptr<const VarcharEntry> pinVarchar(const TenzzaColumnView &src);

// Pin a resident VARCHAR column directly in compressed form WITHOUT triggering lazy materialization.
std::shared_ptr<VarcharEntry> pinVarcharRaw(uint64_t tableHash, uint64_t rows, uint32_t colIdx);

void fillVarcharView(const VarcharEntry &entry, TenzzaColumnView &out);
void installVarcharEntry(TenzzaColKey key, std::shared_ptr<VarcharEntry> entry, uint64_t compSegsDelta);

int32_t varcharHasCol(TenzzaColKey key);
void varcharClearAll();
uint64_t varcharResidentBytes();
uint64_t varcharInvalidateTable(uint64_t tableHash);
uint64_t varcharSetTablePinned(uint64_t tableHash, const uint32_t *colIds, uint32_t numCols, int32_t pinned);
uint64_t varcharPinnedBytes();
uint64_t varcharEvictUnpinned(uint64_t bytesNeeded);
uint64_t varcharSoftCacheReclaim(uint64_t bytesNeeded);
uint64_t varcharEvictionCount();

// Compressed VARCHAR uploaders (DuckDB native segments + Zero-Copy .tzdb)
int uploadVarcharNativeComp(TenzzaColKey key, const TenzzaVarcharNativeSegInput *segs,
                            uint32_t numSegs, uint64_t totalRows, int32_t hasNull);
int uploadVarcharNativeFallback(TenzzaColKey key, const TenzzaVarcharNativeSegInput *segs,
                                uint32_t numSegs, uint64_t totalRows, int32_t hasNull);
int uploadTzdbVarcharCol(TenzzaColKey key, const TzdbVarcharDecodeChunkDesc *chunks,
                         uint32_t numChunks, const uint8_t *srcBuf, size_t srcTotalBytes,
                         uint64_t totalRows, int32_t hasNull);
int uploadTzdbVarcharStream(TenzzaColKey key, const TzdbVarcharDecodeChunkDesc *chunks,
                            uint32_t numChunks, uint64_t totalRows, int32_t hasNull,
                            TenzzaTzdbVarcharWaveReadFn waveReadFn, void *waveCtx);

// Direct compressed string predicate pushdown (ZERO flat/lazyCodes allocation!):
// Returns 0 if handled natively, 1 if ineligible (caller falls back), <0 on error.
int32_t tryEvalNativeVarcharPredBitmask(const TenzzaColumnView *src, const TenzzaStringOpDesc *ops,
                                        uint32_t count, const uint64_t *inputMask,
                                        uint64_t *outputMask, uint8_t intersect);
int32_t tryCountNativeVarcharPred(const TenzzaColumnView *src, int32_t opKind,
                                  const TenzzaLikePatternDesc *pat, uint64_t *countOut);

int uploadVarcharFlat(TenzzaColKey key, const uint8_t *bytes, uint64_t nbytes,
                      const uint32_t *ends, const uint32_t *neRowIds, uint32_t neRows,
                      const uint16_t *rowLen, uint64_t totalRows,
                      uint64_t emptyRows, uint64_t nullRows);

void *dictBuilderCreate(TenzzaColKey key, uint64_t totalRows);
int dictBuilderPushDictSeg(void *builder, const uint8_t *dictBytes, uint32_t dictNbytes,
                           const uint32_t *dictEnds, uint32_t numEntries,
                           const uint32_t *rowSegCodes, uint32_t segStartRow,
                           uint32_t segRows, uint32_t emptyCode);
int dictBuilderPushFsstSeg(void *builder, const uint8_t *cbytes, uint32_t cbytesLen,
                           const uint32_t *coffs, const uint32_t *clens,
                           const uint32_t *absRowIds, uint32_t numNeRows,
                           const uint64_t symTable[256], const uint8_t symLen[256]);
int dictBuilderPushFlatRows(void *builder, const uint8_t *bytes, uint32_t nbytes,
                            const uint32_t *ends, const uint32_t *absRowIds, uint32_t numNeRows);
int dictBuilderMarkNulls(void *builder, const uint32_t *nullRowIds, uint32_t numNulls,
                         uint64_t emptyRowsDelta);
int dictBuilderFinish(void *builder);
void dictBuilderDestroy(void *builder);

} // namespace m8
