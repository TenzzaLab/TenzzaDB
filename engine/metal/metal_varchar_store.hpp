#pragma once

#include "tenzza_storage_api.h"
#include "tenzza_types.h"
#include <cstddef>
#include <cstdint>
#include <memory>

namespace m8 {

struct VarcharEntry {
    bool isDict = false;
    uint64_t totalRows = 0;
    uint32_t dictCard = 0;
    uint64_t byteCount = 0;
    bool hasNulls = false;
    bool pinned = false;
    uint64_t lastUsed = 0;
    void *dData = nullptr;
    uint32_t *dOffs = nullptr;
    uint32_t *dLens = nullptr;
    uint32_t *dCodes = nullptr;
    uint64_t *dValidBits = nullptr;
    size_t residentBytes = 0;
    ~VarcharEntry();
};

std::shared_ptr<const VarcharEntry> pinVarchar(const TenzzaColumnView &src);
void fillVarcharView(const VarcharEntry &entry, TenzzaColumnView &out);

int32_t varcharHasCol(TenzzaColKey key);
void varcharClearAll();
uint64_t varcharResidentBytes();
uint64_t varcharInvalidateTable(uint64_t tableHash);
uint64_t varcharSetTablePinned(uint64_t tableHash, const uint32_t *colIds, uint32_t numCols, int32_t pinned);
uint64_t varcharPinnedBytes();
uint64_t varcharEvictUnpinned(uint64_t bytesNeeded);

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
