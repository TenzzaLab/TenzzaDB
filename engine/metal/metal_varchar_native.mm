// SPDX-License-Identifier: Apache-2.0
// Apple Metal 4 Native Compressed VARCHAR Residency, Zero-Copy .tzdb Varchar Uploaders,
// Real GPU local_dict_weights (A3/A7), and Direct O(|dict|) / Streaming-FSST Predicate Pushdown.
#include "metal_varchar_store.hpp"
#include "metal_column_store.hpp"
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_tzdb_codec.hpp"
#include "common/storage_views/vn_dict_view.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"
#include "tenzza_string_api.h"
#include "tenzza_tzdb_format.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct DevBuf {
    void *ptr = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    ~DevBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t n) {
        bytes = std::max<size_t>(16u, n);
        return tenzza_device_alloc(bytes, &ptr, 0) == 0 && ptr != nullptr;
    }
};

struct VnSegRemapDesc {
    uint64_t rowStart;
    uint64_t packedOff;
    uint64_t validOff;
    uint32_t rowCount;
    uint32_t bitWidth;
    uint32_t validKind;
    uint32_t mapOff;
    uint32_t numEntries;
};

struct TzdbTileDesc {
    uint32_t jobIdx;
    uint32_t localStart;
    uint32_t localCount;
    uint32_t pad;
};

struct VnCodeBpParams {
    uint32_t rows;
    uint32_t bitWidth;
    uint32_t nullCode;
    uint32_t packedNullVal;
};

struct VnNativeFsstSegDesc {
    uint64_t rowStart;
    uint64_t cBytesOff;
    uint64_t packedOff;
    uint64_t validOff;
    uint32_t rowCount;
    uint32_t cBytesLen;
    uint32_t bitWidth;
    uint32_t hasSymtable;
    uint32_t validKind;
    uint32_t symIdx;
    uint32_t idxOff;
    uint32_t pad;
};

struct VnLocalDictSegDesc {
    uint64_t rowStart;
    uint64_t packedOff;
    uint64_t validOff;
    uint32_t rowCount;
    uint32_t dictBase;
    uint32_t numEntries;
    uint32_t emptyCode;
    uint32_t bitWidth;
    uint32_t validKind;
    uint32_t codeLayout;
    uint32_t pad;
};

struct VnFsstPredOp {
    uint32_t opKind;
    uint32_t patOff;
    uint32_t patLen;
    uint32_t numSegs;
    uint32_t segOffs[8];
    uint32_t segLens[8];
    uint32_t anchoredStart;
    uint32_t anchoredEnd;
    uint32_t caseInsensitive;
    uint32_t negated;
};

struct VnFsstPredParams {
    uint32_t totalRows;
    uint32_t numFsstSegs;
    uint32_t numOps;
    uint32_t hasValid;
    uint32_t hasInMask;
    uint32_t intersect;
    uint32_t countOnly;
    uint32_t pad;
};

struct VnDictPackedMapParams {
    uint32_t totalRows;
    uint32_t bitWidth;
    uint32_t dictCard;
    uint32_t hasValid;
    uint32_t hasInMask;
    uint32_t intersect;
    uint32_t countOnly;
    uint32_t pad;
};

struct VnLocalDictMapParams {
    uint32_t totalRows;
    uint32_t numSegs;
    uint32_t hasInMask;
    uint32_t intersect;
    uint32_t countOnly;
    uint32_t pad;
};

struct VnWeightsParams {
    uint32_t totalRows;
    uint32_t numSegs;
    uint32_t bitWidth;
    uint32_t dictCard;
    uint32_t hasFilter;
    uint32_t hasValid;
    uint32_t mode;
    uint32_t pad;
};

constexpr uint32_t kMaxCompactDictCard = 65536u;

inline uint32_t bitsForCardinality(uint32_t card) {
    if (card <= 1u) return 0u;
    return 32u - static_cast<uint32_t>(__builtin_clz(card - 1u));
}

inline void decodeFsstHost(const uint8_t *src, uint32_t clen, const uint64_t *symTable,
                           const uint8_t *symLen, std::vector<uint8_t> &out) {
    out.clear();
    for (uint32_t i = 0u; i < clen; ) {
        const uint8_t c = src[i++];
        if (c == 255u) {
            if (i < clen) out.push_back(src[i++]);
        } else {
            uint8_t L = symLen[c];
            uint64_t w = symTable[c];
            for (uint8_t k = 0u; k < L; ++k) {
                out.push_back(uint8_t(w & 0xFFu));
                w >>= 8u;
            }
        }
    }
}

template <class T>
bool allocStoreCopy(T *&dst, size_t count, const void *src, size_t copyBytes, size_t &accum) {
    const size_t n = std::max<size_t>(16u, count * sizeof(T));
    void *raw = nullptr;
    if (m8::allocStore(n, &raw) != 0 || !raw) return false;
    if (src && copyBytes) std::memcpy(raw, src, copyBytes);
    else std::memset(raw, 0, n);
    dst = static_cast<T *>(raw);
    accum += n;
    return true;
}


void sortDictLexicographically(std::vector<uint8_t> &dictBytes, std::vector<uint32_t> &dictOffs,
                               std::vector<uint32_t> &codeMap) {
    const uint32_t card = uint32_t(dictOffs.size() - 1u);
    if (card <= 2u) return;
    std::vector<uint32_t> order(card);
    for (uint32_t i = 0u; i < card; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const uint32_t oa = dictOffs[a], la = dictOffs[a + 1u] - oa;
        const uint32_t ob = dictOffs[b], lb = dictOffs[b + 1u] - ob;
        const uint32_t mn = std::min(la, lb);
        if (mn) {
            int cmp = std::memcmp(dictBytes.data() + oa, dictBytes.data() + ob, mn);
            if (cmp != 0) return cmp < 0;
        }
        return la < lb;
    });
    std::vector<uint32_t> oldToNew(card);
    std::vector<uint8_t> newBytes;
    newBytes.reserve(dictBytes.size());
    std::vector<uint32_t> newOffs;
    newOffs.reserve(dictOffs.size());
    newOffs.push_back(0u);
    for (uint32_t ni = 0u; ni < card; ++ni) {
        const uint32_t oi = order[ni];
        oldToNew[oi] = ni;
        const uint32_t off = dictOffs[oi], len = dictOffs[oi + 1u] - off;
        if (len) newBytes.insert(newBytes.end(), dictBytes.data() + off, dictBytes.data() + off + len);
        newOffs.push_back(uint32_t(newBytes.size()));
    }
    dictBytes.swap(newBytes);
    dictOffs.swap(newOffs);
    for (uint32_t &c : codeMap) {
        if (c < card) c = oldToNew[c];
    }
}

// Fast Path 1 & 2: All segments are LOCAL_DICT or DICT_FSST(has_symtable <= 1).
//   - If merged unique dictionary entries <= 65,536 -> GPU remap + bitpack -> VarcharMode::DictPacked!
//   - Otherwise -> keep per-RG dictionaries natively compressed on GPU -> VarcharMode::NativeLocalDict!
int uploadNativeDictSegments(TenzzaColKey key, const TenzzaVarcharNativeSegInput *segs,
                             uint32_t numSegs, uint64_t totalRows, int32_t /*hasNull*/) {
    // 1. Validate segments & decode any DICT_FSST dictionary entries (ONLY unique dict entries!).
    std::vector<uint8_t> globalDictBytes;
    std::vector<uint32_t> globalDictOffs;
    globalDictOffs.reserve(1024u);
    globalDictOffs.push_back(0u);
    globalDictOffs.push_back(0u); // code 0 = ""

    std::unordered_map<std::string, uint32_t> globalMap;
    globalMap.reserve(1024u);
    globalMap.emplace(std::string(), 0u);

    bool fitGlobal = true;
    std::vector<uint32_t> codeMap;
    std::vector<uint32_t> segMapOff(numSegs, 0u);
    size_t totPackedBytes = 16u;
    size_t totValidSrcBytes = 16u;
    bool maybeNull = true; // code==0 in LOCAL_DICT/DICT_FSST encodes NULL even when valid_kind==ALL_VALID

    // Also keep decoded per-RG entries if we switch to NativeLocalDict (high-card)
    std::vector<uint8_t> ldBytes;
    std::vector<uint32_t> ldOffs;
    std::vector<uint32_t> ldLens;
    std::vector<uint32_t> segDictBase(numSegs, 0u);
    std::vector<uint8_t> tmpDec;

    auto appendLdEntry = [&](const uint8_t *p, uint32_t len) {
        ldOffs.push_back(uint32_t(ldBytes.size()));
        ldLens.push_back(len);
        if (len) ldBytes.insert(ldBytes.end(), p, p + len);
    };

    for (uint32_t s = 0u; s < numSegs; ++s) {
        const auto &seg = segs[s];
        if (seg.row_start + uint64_t(seg.row_count) > totalRows ||
            seg.bit_width > 32u || seg.num_entries == 0u ||
            seg.idx_count != seg.num_entries || !seg.idx_ptr) {
            return -1;
        }
        const bool isDictFsst =
            (tenzza::common::storage_views::IsDictFsstSeg(seg.encoding) && seg.has_symtable == 1u);
        if (isDictFsst && seg.bytes_len > 0u && (!seg.fsst_sym_table || !seg.fsst_sym_len)) {
            return -1;
        }
        if (seg.valid_kind == TENZZA_VALID_BITMASK) {
            const uint32_t minVb = ((seg.row_count + 63u) / 64u) * 8u;
            if (minVb > 0u && (!seg.valid_bits_ptr || seg.valid_bytes < minVb)) return -1;
            totValidSrcBytes += (size_t(seg.valid_bytes) + 7u) & ~size_t(7u);
            maybeNull = true;
        } else if (seg.valid_kind == TENZZA_VALID_ALL_NULL || seg.seg_has_null) {
            maybeNull = true;
        }
        if (seg.packed_bytes > 0u) {
            if (!seg.packed_ptr) return -1;
            totPackedBytes += (size_t(seg.packed_bytes) + 15u) & ~size_t(15u);
        }

        segMapOff[s] = uint32_t(codeMap.size());
        if (fitGlobal) codeMap.resize(codeMap.size() + seg.num_entries, 0xFFFFFFFFu);

        if (fitGlobal) {
            for (uint32_t e = 1u; e < seg.num_entries; ++e) {
                if (e == seg.empty_code) {
                    codeMap[segMapOff[s] + e] = 0u;
                    continue;
                }
                const uint32_t endOff = seg.idx_ptr[e];
                const uint32_t prevOff = seg.idx_ptr[e - 1u];
                const uint32_t rawLen = (endOff >= prevOff) ? (endOff - prevOff) : 0u;
                const uint8_t *sp = nullptr;
                uint32_t slen = 0u;
                if (rawLen > 0u) {
                    if (!seg.bytes_ptr || endOff > seg.bytes_len) return -1;
                    const uint8_t *rawPtr =
                        tenzza::common::storage_views::IsDictFsstSeg(seg.encoding)
                            ? (seg.bytes_ptr + prevOff)
                            : (seg.bytes_ptr + (seg.bytes_len - endOff));
                    if (isDictFsst) {
                        decodeFsstHost(rawPtr, rawLen,
                                       seg.fsst_sym_table, seg.fsst_sym_len, tmpDec);
                        sp = tmpDec.data();
                        slen = uint32_t(tmpDec.size());
                    } else {
                        sp = rawPtr;
                        slen = rawLen;
                    }
                }
                std::string keyStr(reinterpret_cast<const char *>(sp ? sp : reinterpret_cast<const uint8_t *>("")), slen);
                auto [it, ins] = globalMap.emplace(std::move(keyStr), uint32_t(globalDictOffs.size() - 1u));
                if (ins) {
                    if (globalDictOffs.size() - 1u >= kMaxCompactDictCard ||
                        globalDictBytes.size() + slen > 0x7FFFFFFFu) {
                        fitGlobal = false;
                        break;
                    }
                    if (slen) globalDictBytes.insert(globalDictBytes.end(), sp, sp + slen);
                    globalDictOffs.push_back(uint32_t(globalDictBytes.size()));
                }
                codeMap[segMapOff[s] + e] = it->second;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Path 1: Ultra-compact GPU DictPacked (<= 65,536 unique strings!)
    // -----------------------------------------------------------------------
    if (fitGlobal) {
        sortDictLexicographically(globalDictBytes, globalDictOffs, codeMap);
        const uint32_t card = uint32_t(globalDictOffs.size() - 1u);
        const uint32_t codeBw = bitsForCardinality(card);

        DevBuf segBuf, tileBuf, packedBuf, mapBuf, validSrcBuf, tmpCodesBuf;
        std::vector<VnSegRemapDesc> gSegs(numSegs);
        std::vector<TzdbTileDesc> tiles;
        if (!segBuf.alloc(size_t(numSegs) * sizeof(VnSegRemapDesc)) ||
            !packedBuf.alloc(totPackedBytes) ||
            !mapBuf.alloc(std::max<size_t>(16u, codeMap.size() * sizeof(uint32_t))) ||
            !validSrcBuf.alloc(totValidSrcBytes) ||
            !tmpCodesBuf.alloc(std::max<size_t>(16u, size_t(totalRows) * sizeof(uint32_t)))) {
            return -1;
        }
        if (!codeMap.empty()) std::memcpy(mapBuf.ptr, codeMap.data(), codeMap.size() * sizeof(uint32_t));

        size_t pOff = 0u, vOff = 0u;
        auto *gPack = static_cast<uint8_t *>(packedBuf.ptr);
        auto *gVal = static_cast<uint8_t *>(validSrcBuf.ptr);
        for (uint32_t s = 0u; s < numSegs; ++s) {
            const auto &seg = segs[s];
            VnSegRemapDesc d{};
            d.rowStart = seg.row_start;
            d.rowCount = seg.row_count;
            d.bitWidth = seg.bit_width;
            d.validKind = seg.valid_kind;
            d.mapOff = segMapOff[s];
            d.numEntries = seg.num_entries;
            if (seg.packed_bytes > 0u) {
                d.packedOff = pOff;
                std::memcpy(gPack + pOff, seg.packed_ptr, seg.packed_bytes);
                pOff += (size_t(seg.packed_bytes) + 15u) & ~size_t(15u);
            }
            if (seg.valid_kind == TENZZA_VALID_BITMASK && seg.valid_bytes > 0u) {
                d.validOff = vOff;
                std::memcpy(gVal + vOff, seg.valid_bits_ptr, seg.valid_bytes);
                vOff += (size_t(seg.valid_bytes) + 7u) & ~size_t(7u);
            }
            gSegs[s] = d;
            for (uint32_t off = 0u; off < seg.row_count; off += 4096u) {
                tiles.push_back(TzdbTileDesc{s, off, std::min<uint32_t>(4096u, seg.row_count - off), 0u});
            }
        }
        std::memcpy(segBuf.ptr, gSegs.data(), gSegs.size() * sizeof(VnSegRemapDesc));
        if (!tiles.empty()) {
            if (!tileBuf.alloc(tiles.size() * sizeof(TzdbTileDesc))) return -1;
            std::memcpy(tileBuf.ptr, tiles.data(), tiles.size() * sizeof(TzdbTileDesc));
            if (!m8::dispatchGroups("vnative_unpack_bp_remap", tiles.size(), 256u,
                                    {segBuf.ptr, tileBuf.ptr, packedBuf.ptr, mapBuf.ptr,
                                     validSrcBuf.ptr, tmpCodesBuf.ptr})) {
                return -1;
            }
        }

        auto entry = std::make_shared<m8::VarcharEntry>();
        entry->mode = m8::VarcharMode::DictPacked;
        entry->reportedLayout = TENZZA_COL_VARCHAR_DICT;
        entry->isDict = true;
        entry->isMonotonicFlat = true;
        entry->totalRows = totalRows;
        entry->dictCard = card;
        entry->byteCount = globalDictBytes.size();
        entry->codeBitWidth = codeBw;
        size_t rbytes = 0u;

        std::vector<uint32_t> dictLens(card);
        for (uint32_t i = 0u; i < card; ++i) dictLens[i] = globalDictOffs[i + 1u] - globalDictOffs[i];
        uint8_t *rawData = nullptr;
        if (!allocStoreCopy(rawData, std::max<size_t>(16u, globalDictBytes.size()),
                            globalDictBytes.empty() ? nullptr : globalDictBytes.data(),
                            globalDictBytes.size(), rbytes) ||
            !allocStoreCopy(entry->dOffs, globalDictOffs.size(), globalDictOffs.data(),
                            globalDictOffs.size() * 4u, rbytes) ||
            !allocStoreCopy(entry->dLens, card, dictLens.data(), card * 4u, rbytes)) {
            return -1;
        }
        entry->dData = rawData;

        // Build validity mask on GPU if any segment could have NULLs (checks code == 0xFFFFFFFFu!)
        const size_t validWords = (totalRows > 0u) ? size_t((totalRows + 63ull) >> 6) : 0u;
        DevBuf tmpValid;
        if (maybeNull && validWords > 0u) {
            if (!tmpValid.alloc(validWords * 8u)) return -1;
            uint32_t nRows = uint32_t(totalRows);
            if (!m8::dispatch("vn_local_dict_mat_valid", validWords, {tmpCodesBuf.ptr, tmpValid.ptr},
                              &nRows, sizeof(nRows))) {
                return -1;
            }
        }

        // Pack 32-bit remapped codes into compact 32-row-aligned bitpacked codes on GPU!
        if (totalRows > 0u && codeBw > 0u) {
            const uint64_t nBlks = (totalRows + 31ull) >> 5;
            const size_t compactBytes = size_t(nBlks) * size_t(codeBw) * 4u;
            void *dPacked = nullptr;
            if (m8::allocStore(compactBytes, &dPacked) != 0 || !dPacked) return -1;
            entry->dPackedCodes = static_cast<uint32_t *>(dPacked);
            rbytes += compactBytes;
            VnCodeBpParams bp{uint32_t(totalRows), codeBw, 0xFFFFFFFFu, 0u};
            if (!m8::dispatch("vnative_pack_codes_bp", nBlks, {tmpCodesBuf.ptr, entry->dPackedCodes},
                              &bp, sizeof(bp))) {
                return -1;
            }
        }
        if (!m8::flush()) return -1;

        if (maybeNull && validWords > 0u) {
            // Check if any NULL actually occurred; omit dValidBits when all valid to save RAM!
            const auto *vw = static_cast<const uint64_t *>(tmpValid.ptr);
            bool anyZero = false;
            for (size_t w = 0; w + 1u < validWords; ++w) {
                if (vw[w] != ~0ull) { anyZero = true; break; }
            }
            if (!anyZero) {
                const uint32_t rem = uint32_t(totalRows & 63ull);
                const uint64_t tailMask = (rem == 0u) ? ~0ull : ((1ull << rem) - 1ull);
                if ((vw[validWords - 1u] & tailMask) != tailMask) anyZero = true;
            }
            if (anyZero) {
                entry->hasNulls = true;
                if (!allocStoreCopy(entry->dValidBits, validWords, tmpValid.ptr, validWords * 8u, rbytes)) {
                    return -1;
                }
            }
        }
        entry->residentBytes = rbytes;
        m8::installVarcharEntry(key, std::move(entry), numSegs);
        return 0;
    }

    // -----------------------------------------------------------------------
    // Path 2: High-Card Native Per-RG LOCAL_DICT on GPU (ZERO flat bloat!)
    // -----------------------------------------------------------------------
    uint64_t totEntries = 0u;
    for (uint32_t s = 0u; s < numSegs; ++s) totEntries += segs[s].num_entries;
    if (totEntries > 0x7FFFFFFFull) return -1;
    ldOffs.reserve(size_t(totEntries) + 1u);
    ldLens.reserve(size_t(totEntries));

    std::vector<VnLocalDictSegDesc> ldSegs(numSegs);
    std::vector<uint8_t> packedHost;
    std::vector<uint8_t> validHost;
    packedHost.reserve(totPackedBytes);
    validHost.reserve(totValidSrcBytes);

    for (uint32_t s = 0u; s < numSegs; ++s) {
        const auto &seg = segs[s];
        const bool isDictFsst =
            (tenzza::common::storage_views::IsDictFsstSeg(seg.encoding) && seg.has_symtable == 1u);
        segDictBase[s] = uint32_t(ldOffs.size());

        // Entry 0 per segment is reserved for NULL
        appendLdEntry(nullptr, 0u);
        for (uint32_t e = 1u; e < seg.num_entries; ++e) {
            if (e == seg.empty_code) {
                appendLdEntry(nullptr, 0u);
                continue;
            }
            const uint32_t endOff = seg.idx_ptr[e];
            const uint32_t prevOff = seg.idx_ptr[e - 1u];
            const uint32_t rawLen = (endOff >= prevOff) ? (endOff - prevOff) : 0u;
            if (rawLen == 0u) {
                appendLdEntry(nullptr, 0u);
            } else {
                if (!seg.bytes_ptr || endOff > seg.bytes_len) return -1;
                const uint8_t *rawPtr =
                    tenzza::common::storage_views::IsDictFsstSeg(seg.encoding)
                        ? (seg.bytes_ptr + prevOff)
                        : (seg.bytes_ptr + (seg.bytes_len - endOff));
                if (isDictFsst) {
                    decodeFsstHost(rawPtr, rawLen,
                                   seg.fsst_sym_table, seg.fsst_sym_len, tmpDec);
                    if (ldBytes.size() + tmpDec.size() > 0xEFFFFFFFull) return -1;
                    appendLdEntry(tmpDec.data(), uint32_t(tmpDec.size()));
                } else {
                    if (ldBytes.size() + rawLen > 0xEFFFFFFFull) return -1;
                    appendLdEntry(rawPtr, rawLen);
                }
            }
        }

        VnLocalDictSegDesc d{};
        d.rowStart = seg.row_start;
        d.rowCount = seg.row_count;
        d.dictBase = segDictBase[s];
        d.numEntries = seg.num_entries;
        d.emptyCode = seg.empty_code;
        d.bitWidth = seg.bit_width;
        d.validKind = seg.valid_kind;
        d.codeLayout = 0u; // DuckDB subblock bitpacking
        if (seg.packed_bytes > 0u) {
            while (packedHost.size() & 15u) packedHost.push_back(0u);
            d.packedOff = packedHost.size();
            packedHost.insert(packedHost.end(), seg.packed_ptr, seg.packed_ptr + seg.packed_bytes);
        }
        if (seg.valid_kind == TENZZA_VALID_BITMASK && seg.valid_bytes > 0u) {
            while (validHost.size() & 7u) validHost.push_back(0u);
            d.validOff = validHost.size();
            const auto *vb = reinterpret_cast<const uint8_t *>(seg.valid_bits_ptr);
            validHost.insert(validHost.end(), vb, vb + seg.valid_bytes);
        }
        ldSegs[s] = d;
    }
    ldOffs.push_back(uint32_t(ldBytes.size()));

    auto entry = std::make_shared<m8::VarcharEntry>();
    entry->mode = m8::VarcharMode::NativeLocalDict;
    entry->reportedLayout = TENZZA_COL_VARCHAR_NATIVE_COMP;
    entry->isDict = false;
    entry->isMonotonicFlat = true;
    entry->totalRows = totalRows;
    entry->byteCount = ldBytes.size();
    entry->hasNulls = maybeNull;
    entry->numLdSegs = numSegs;
    entry->totalLdEntries = uint32_t(totEntries);
    size_t rbytes = 0u;

    uint8_t *rawDict = nullptr;
    uint8_t *rawSegs = nullptr;
    uint8_t *rawPacked = nullptr;
    uint8_t *rawValid = nullptr;
    if (!allocStoreCopy(rawDict, std::max<size_t>(16u, ldBytes.size()),
                        ldBytes.empty() ? nullptr : ldBytes.data(), ldBytes.size(), rbytes) ||
        !allocStoreCopy(entry->dOffs, ldOffs.size(), ldOffs.data(), ldOffs.size() * 4u, rbytes) ||
        !allocStoreCopy(entry->dLens, ldLens.size(), ldLens.data(), ldLens.size() * 4u, rbytes) ||
        !allocStoreCopy(rawSegs, ldSegs.size() * sizeof(VnLocalDictSegDesc), ldSegs.data(),
                        ldSegs.size() * sizeof(VnLocalDictSegDesc), rbytes) ||
        !allocStoreCopy(rawPacked, std::max<size_t>(16u, packedHost.size()),
                        packedHost.empty() ? nullptr : packedHost.data(), packedHost.size(), rbytes) ||
        !allocStoreCopy(rawValid, std::max<size_t>(16u, validHost.size()),
                        validHost.empty() ? nullptr : validHost.data(), validHost.size(), rbytes)) {
        return -1;
    }
    entry->dData = rawDict;
    entry->dLdSegs = rawSegs;
    entry->dLdPacked = rawPacked;
    entry->dLdValidSrc = rawValid;
    entry->residentBytes = rbytes;
    m8::installVarcharEntry(key, std::move(entry), numSegs);
    return 0;
}

// Fast Path 3: All segments are FSST or DICT_FSST(has_symtable == 2).
// Keeps compressed FSST bytes natively on GPU (ZERO CPU FSST decode, ZERO 808 MB flat bloat!).
int uploadNativeFsstSegments(TenzzaColKey key, const TenzzaVarcharNativeSegInput *segs,
                             uint32_t numSegs, uint64_t totalRows, int32_t hasNull) {
    size_t totCBytes = 16u, totPacked = 16u, totIdx = 4u, totValidSrc = 16u;
    uint32_t numSymTables = 0u;
    bool maybeNull = (hasNull != 0);
    for (uint32_t s = 0u; s < numSegs; ++s) {
        const auto &seg = segs[s];
        if (seg.row_start + uint64_t(seg.row_count) > totalRows) return -1;
        const bool isForward =
            (tenzza::common::storage_views::IsDictFsstSeg(seg.encoding) && seg.has_symtable == 2u);
        if (isForward) {
            if (!seg.idx_ptr || seg.idx_count != seg.row_count + 1u) return -1;
            totIdx += size_t(seg.idx_count);
            if (seg.fsst_sym_table && seg.fsst_sym_len) ++numSymTables;
        } else {
            if (seg.bit_width > 32u) return -1;
            if (seg.has_symtable) {
                if (!seg.fsst_sym_table || !seg.fsst_sym_len) return -1;
                ++numSymTables;
                if (seg.packed_bytes > 0u) {
                    if (!seg.packed_ptr) return -1;
                    totPacked += (size_t(seg.packed_bytes) + 15u) & ~size_t(15u);
                }
            }
        }
        if (seg.bytes_len > 0u) {
            if (!seg.bytes_ptr) return -1;
            totCBytes += (size_t(seg.bytes_len) + 15u) & ~size_t(15u);
        }
        if (seg.valid_kind == TENZZA_VALID_BITMASK) {
            const uint32_t minVb = ((seg.row_count + 63u) / 64u) * 8u;
            if (minVb > 0u && (!seg.valid_bits_ptr || seg.valid_bytes < minVb)) return -1;
            totValidSrc += (size_t(seg.valid_bytes) + 7u) & ~size_t(7u);
            maybeNull = true;
        } else if (seg.valid_kind == TENZZA_VALID_ALL_NULL || seg.seg_has_null) {
            maybeNull = true;
        }
    }

    auto entry = std::make_shared<m8::VarcharEntry>();
    entry->mode = m8::VarcharMode::NativeFsst;
    entry->reportedLayout = TENZZA_COL_VARCHAR_NATIVE_COMP;
    entry->isDict = false;
    entry->isMonotonicFlat = true;
    entry->totalRows = totalRows;
    entry->numFsstSegs = numSegs;
    entry->hasNulls = maybeNull;

    size_t rbytes = 0u;
    void *dSegs = nullptr, *dCBytes = nullptr;
    if (m8::allocStore(std::max<size_t>(16u, size_t(numSegs) * sizeof(VnNativeFsstSegDesc)), &dSegs) != 0 ||
        m8::allocStore(totCBytes, &dCBytes) != 0) {
        if (dSegs) tenzza_device_free(dSegs, 0);
        if (dCBytes) tenzza_device_free(dCBytes, 0);
        return -1;
    }
    entry->dFsstSegs = dSegs;
    entry->dFsstCBytes = dCBytes;
    rbytes += std::max<size_t>(16u, size_t(numSegs) * sizeof(VnNativeFsstSegDesc)) + totCBytes;

    const size_t symCnt = std::max<size_t>(1u, numSymTables);
    if (!allocStoreCopy(entry->dFsstSymTables, symCnt * 256u, nullptr, 0u, rbytes) ||
        !allocStoreCopy(entry->dFsstSymLens, symCnt * 256u, nullptr, 0u, rbytes) ||
        !allocStoreCopy(entry->dFsstRowCOff, std::max<size_t>(16u, size_t(totalRows)), nullptr, 0u, rbytes) ||
        !allocStoreCopy(entry->dFsstRowCLen, std::max<size_t>(16u, size_t(totalRows)), nullptr, 0u, rbytes)) {
        return -1;
    }

    DevBuf packedTmp, idxTmp, validSrcTmp;
    if (!packedTmp.alloc(totPacked) || !idxTmp.alloc(totIdx * sizeof(uint32_t)) ||
        !validSrcTmp.alloc(totValidSrc)) {
        return -1;
    }

    auto *gSegs = static_cast<VnNativeFsstSegDesc *>(entry->dFsstSegs);
    auto *gCBytes = static_cast<uint8_t *>(entry->dFsstCBytes);
    auto *gPacked = static_cast<uint8_t *>(packedTmp.ptr);
    auto *gIdx = static_cast<uint32_t *>(idxTmp.ptr);
    auto *gValSrc = static_cast<uint8_t *>(validSrcTmp.ptr);

    size_t cOff = 0u, pOff = 0u, vOff = 0u;
    uint32_t idxOff = 0u, symIdx = 0u;
    for (uint32_t s = 0u; s < numSegs; ++s) {
        const auto &seg = segs[s];
        const bool isForward =
            (tenzza::common::storage_views::IsDictFsstSeg(seg.encoding) && seg.has_symtable == 2u);
        VnNativeFsstSegDesc d{};
        d.rowStart = seg.row_start;
        d.rowCount = seg.row_count;
        d.cBytesLen = seg.bytes_len;
        d.bitWidth = seg.bit_width;
        d.validKind = seg.valid_kind;
        if (seg.bytes_len > 0u) {
            d.cBytesOff = cOff;
            std::memcpy(gCBytes + cOff, seg.bytes_ptr, seg.bytes_len);
            cOff += (size_t(seg.bytes_len) + 15u) & ~size_t(15u);
        }
        if (isForward) {
            d.hasSymtable = (seg.fsst_sym_table && seg.fsst_sym_len) ? 2u : 0u;
            d.idxOff = idxOff;
            std::memcpy(gIdx + idxOff, seg.idx_ptr, size_t(seg.idx_count) * sizeof(uint32_t));
            idxOff += seg.idx_count;
            if (d.hasSymtable == 2u) {
                d.symIdx = symIdx++;
                std::memcpy(entry->dFsstSymTables + size_t(d.symIdx) * 256u, seg.fsst_sym_table, 256u * 8u);
                std::memcpy(entry->dFsstSymLens + size_t(d.symIdx) * 256u, seg.fsst_sym_len, 256u);
            }
        } else {
            d.hasSymtable = seg.has_symtable ? 1u : 0u;
            if (d.hasSymtable == 1u) {
                d.symIdx = symIdx++;
                std::memcpy(entry->dFsstSymTables + size_t(d.symIdx) * 256u, seg.fsst_sym_table, 256u * 8u);
                std::memcpy(entry->dFsstSymLens + size_t(d.symIdx) * 256u, seg.fsst_sym_len, 256u);
                if (seg.packed_bytes > 0u) {
                    d.packedOff = pOff;
                    std::memcpy(gPacked + pOff, seg.packed_ptr, seg.packed_bytes);
                    pOff += (size_t(seg.packed_bytes) + 15u) & ~size_t(15u);
                }
            }
        }
        if (seg.valid_kind == TENZZA_VALID_BITMASK && seg.valid_bytes > 0u) {
            d.validOff = vOff;
            std::memcpy(gValSrc + vOff, seg.valid_bits_ptr, seg.valid_bytes);
            vOff += (size_t(seg.valid_bytes) + 7u) & ~size_t(7u);
        }
        gSegs[s] = d;
    }

    const size_t validWords = (maybeNull && totalRows > 0u) ? size_t((totalRows + 63ull) >> 6) : 0u;
    if (validWords > 0u) {
        if (!allocStoreCopy(entry->dValidBits, validWords, nullptr, 0u, rbytes)) return -1;
    }

    {
        m8::BatchScope batch;
        if (!m8::dispatchGroups("vn_fsst_build_seg_offs", numSegs, 256u,
                                {entry->dFsstSegs, packedTmp.ptr, idxTmp.ptr,
                                 entry->dFsstRowCOff, entry->dFsstRowCLen})) {
            return -1;
        }
        if (validWords > 0u) {
            uint32_t ns = numSegs;
            if (!m8::dispatch("vn_fsst_write_valid", validWords,
                              {entry->dFsstSegs, validSrcTmp.ptr, entry->dValidBits}, &ns, sizeof(ns))) {
                return -1;
            }
        }
    }
    if (!m8::flush()) return -1;

    entry->byteCount = totCBytes;
    entry->residentBytes = rbytes;
    m8::installVarcharEntry(key, std::move(entry), numSegs);
    return 0;
}

// Host FSST symbol-table trainer & deduplicated NativeFsst compaction for large .tzdb dicts
// (matches CUDA/HIP varchar_localdict_fsst.hpp Boncz 8-generation longest-match algorithm).
struct TzdbFsstSym { uint64_t val = 0ull; uint8_t len = 0u; };
struct TzdbFsstEnc {
    uint64_t bktWord[256]{};
    uint64_t bktMask[256]{};
    uint16_t bktStart[256]{};
    uint16_t bktEnd[256]{};
    uint8_t bktCode[256]{};
    uint8_t bktLen[256]{};
    uint8_t singleCode[256]{};
};

inline uint64_t fsstLenMaskHost(uint8_t len) {
    return (len >= 8u) ? ~0ull : ((len == 0u) ? 0ull : ((1ull << (uint32_t(len) * 8u)) - 1ull));
}

inline uint64_t fsstLoadUpTo8Host(const uint8_t *p, uint32_t rem) {
    uint64_t w = 0ull;
    if (rem >= 8u) { std::memcpy(&w, p, 8u); return w; }
    for (uint32_t k = 0u; k < rem; ++k) w |= uint64_t(p[k]) << (k << 3u);
    return w;
}

void buildTzdbFsstEnc(const std::vector<TzdbFsstSym> &syms, TzdbFsstEnc &enc) {
    enc = TzdbFsstEnc{};
    std::memset(enc.singleCode, 0xFF, sizeof(enc.singleCode));
    struct Rec { uint8_t b0, len, code; uint64_t word; };
    std::vector<Rec> multis;
    multis.reserve(syms.size());
    for (size_t i = 0u; i < syms.size() && i < 255u; ++i) {
        const uint8_t l = syms[i].len, c = uint8_t(i);
        if (l == 1u) enc.singleCode[uint8_t(syms[i].val & 0xFFull)] = c;
        else if (l >= 2u && l <= 8u) multis.push_back(Rec{uint8_t(syms[i].val & 0xFFull), l, c, syms[i].val});
    }
    std::sort(multis.begin(), multis.end(), [](const Rec &a, const Rec &b) {
        if (a.b0 != b.b0) return a.b0 < b.b0;
        if (a.len != b.len) return a.len > b.len;
        return a.code < b.code;
    });
    uint16_t cur = 0u;
    for (uint32_t b = 0u; b < 256u; ++b) {
        enc.bktStart[b] = cur;
        while (cur < multis.size() && multis[cur].b0 == uint8_t(b)) {
            enc.bktWord[cur] = multis[cur].word;
            enc.bktMask[cur] = fsstLenMaskHost(multis[cur].len);
            enc.bktCode[cur] = multis[cur].code;
            enc.bktLen[cur] = multis[cur].len;
            ++cur;
        }
        enc.bktEnd[b] = cur;
    }
}

void encodeTzdbFsstStr(const TzdbFsstEnc &enc, const uint8_t *p, uint32_t slen, std::vector<uint8_t> &out) {
    uint32_t pos = 0u;
    while (pos < slen) {
        const uint32_t rem = slen - pos;
        const uint8_t b0 = p[pos];
        const uint32_t lo = enc.bktStart[b0], hi = enc.bktEnd[b0];
        uint32_t mlen = 0u;
        uint8_t code = 255u;
        if (lo < hi && rem >= 2u) {
            const uint64_t w = fsstLoadUpTo8Host(p + pos, rem);
            for (uint32_t k = lo; k < hi; ++k) {
                const uint32_t cl = enc.bktLen[k];
                if (cl <= rem && ((w ^ enc.bktWord[k]) & enc.bktMask[k]) == 0ull) {
                    mlen = cl; code = enc.bktCode[k]; break;
                }
            }
        }
        if (mlen > 0u) {
            out.push_back(code);
            pos += mlen;
        } else if (enc.singleCode[b0] != 255u) {
            out.push_back(enc.singleCode[b0]);
            ++pos;
        } else {
            out.push_back(255u);
            out.push_back(b0);
            ++pos;
        }
    }
}

bool trainTzdbFsstTable(const std::vector<uint8_t> &sBytes, const std::vector<uint32_t> &sOffs,
                        const std::vector<uint32_t> &sLens, uint64_t symTable[256],
                        uint8_t symLen[256], TzdbFsstEnc &encOut,
                        uint64_t &sampleRawOut, uint64_t &sampleCompOut) {
    sampleRawOut = 0ull; sampleCompOut = 0ull;
    if (sLens.empty() || sBytes.size() < 1024u) return false;
    std::vector<TzdbFsstSym> syms;
    syms.reserve(255u);
    TzdbFsstEnc curEnc{};
    static constexpr uint32_t kGenPct[8] = {12u, 24u, 38u, 52u, 68u, 84u, 100u, 100u};
    std::vector<uint32_t> c1(512u, 0u), c2(512u * 512u, 0u);
    std::vector<uint16_t> active;
    active.reserve(512u);

    for (uint32_t gen = 0u; gen < 8u; ++gen) {
        buildTzdbFsstEnc(syms, curEnc);
        std::fill(c1.begin(), c1.end(), 0u);
        std::fill(c2.begin(), c2.end(), 0u);
        const uint32_t budget = std::max<uint32_t>(4096u, uint32_t((uint64_t(sBytes.size()) * kGenPct[gen]) / 100ull));
        uint32_t seen = 0u;
        for (size_t si = 0u; si < sLens.size() && seen < budget; ++si) {
            const uint32_t sl = sLens[si], so = sOffs[si];
            if (sl == 0u || so > sBytes.size() || sl > sBytes.size() - so) continue;
            const uint8_t *p = sBytes.data() + so;
            uint32_t pos = 0u, prevVc = 512u;
            while (pos < sl) {
                const uint32_t rem = sl - pos;
                const uint8_t b0 = p[pos];
                const uint32_t lo = curEnc.bktStart[b0], hi = curEnc.bktEnd[b0];
                uint32_t mlen = 0u, vc = 256u + b0;
                if (lo < hi && rem >= 2u) {
                    const uint64_t w = fsstLoadUpTo8Host(p + pos, rem);
                    for (uint32_t k = lo; k < hi; ++k) {
                        const uint32_t cl = curEnc.bktLen[k];
                        if (cl <= rem && ((w ^ curEnc.bktWord[k]) & curEnc.bktMask[k]) == 0ull) {
                            mlen = cl; vc = curEnc.bktCode[k]; break;
                        }
                    }
                }
                if (mlen == 0u) {
                    if (curEnc.singleCode[b0] != 255u) vc = curEnc.singleCode[b0];
                    mlen = 1u;
                }
                ++c1[vc];
                if (prevVc < 512u) ++c2[prevVc * 512u + vc];
                prevVc = vc;
                pos += mlen;
            }
            seen += sl;
        }
        auto vcSym = [&](uint32_t vc) -> TzdbFsstSym {
            return (vc < syms.size()) ? syms[vc] : TzdbFsstSym{uint64_t(vc - 256u), 1u};
        };
        active.clear();
        for (uint32_t c = 0u; c < 512u; ++c) if (c1[c] > 0u) active.push_back(uint16_t(c));
        if (active.empty()) return false;
        struct CK {
            uint64_t v; uint8_t l;
            bool operator==(const CK &o) const noexcept { return v == o.v && l == o.l; }
        };
        struct CKH {
            size_t operator()(const CK &k) const noexcept {
                uint64_t h = k.v ^ (uint64_t(k.l) * 0x9E3779B97F4A7C15ull);
                h = (h ^ (h >> 33u)) * 0xFF51AFD7ED558CCDull;
                return size_t(h ^ (h >> 33u));
            }
        };
        std::unordered_map<CK, uint64_t, CKH> gains;
        gains.reserve(active.size() * 8u);
        for (uint16_t a1 : active) {
            const TzdbFsstSym s1 = vcSym(a1);
            if (s1.len == 0u || s1.len > 8u) continue;
            const uint64_t g1 = uint64_t(c1[a1]) * uint64_t(s1.len);
            gains[CK{s1.val, s1.len}] += (s1.len == 1u) ? (g1 * 8ull) : g1;
            if (s1.len >= 8u) continue;
            const uint32_t *row2 = c2.data() + size_t(a1) * 512u;
            for (uint16_t a2 : active) {
                const uint32_t cnt2 = row2[a2];
                if (cnt2 < 2u) continue;
                const TzdbFsstSym s2 = vcSym(a2);
                const uint32_t ml = uint32_t(s1.len) + uint32_t(s2.len);
                if (s2.len == 0u || ml > 8u) continue;
                gains[CK{s1.val | (s2.val << (uint32_t(s1.len) * 8u)), uint8_t(ml)}] += uint64_t(cnt2) * ml;
            }
        }
        struct SC { uint64_t v, g; uint8_t l; };
        std::vector<SC> ranked;
        ranked.reserve(gains.size());
        for (const auto &kv : gains) ranked.push_back(SC{kv.first.v, kv.second, kv.first.l});
        const size_t keep = std::min<size_t>(255u, ranked.size());
        if (keep == 0u) return false;
        std::partial_sort(ranked.begin(), ranked.begin() + ptrdiff_t(keep), ranked.end(),
                          [](const SC &a, const SC &b) {
                              if (a.g != b.g) return a.g > b.g;
                              if (a.l != b.l) return a.l > b.l;
                              return a.v < b.v;
                          });
        syms.clear();
        for (size_t i = 0u; i < keep; ++i) syms.push_back(TzdbFsstSym{ranked[i].v, ranked[i].l});
    }
    if (syms.empty()) return false;
    std::memset(symTable, 0, 256u * sizeof(uint64_t));
    std::memset(symLen, 0, 256u);
    for (size_t c = 0u; c < syms.size() && c < 255u; ++c) {
        symTable[c] = syms[c].val & fsstLenMaskHost(syms[c].len);
        symLen[c] = syms[c].len;
    }
    buildTzdbFsstEnc(syms, encOut);
    std::vector<uint8_t> scratch;
    scratch.reserve(1024u);
    for (size_t si = 0u; si < sLens.size(); ++si) {
        const uint32_t sl = sLens[si], so = sOffs[si];
        if (sl == 0u || so > sBytes.size() || sl > sBytes.size() - so) continue;
        sampleRawOut += sl;
        scratch.clear();
        encodeTzdbFsstStr(encOut, sBytes.data() + so, sl, scratch);
        sampleCompOut += scratch.size();
    }
    return sampleRawOut > 0ull;
}

int tryInstallTzdbFsstCompacted(TenzzaColKey key, uint32_t numChunks, uint64_t totalRows, bool anyNull,
                                uint32_t card, uint32_t codeBw, const std::vector<uint8_t> &gBytes,
                                const std::vector<uint32_t> &gOffs, const uint32_t *outC) {
    if (card < 64u || gBytes.size() < (4ULL << 20)) return 0;
    const size_t validWords = (anyNull && totalRows > 0u) ? size_t((totalRows + 63ull) >> 6) : 0u;
    const size_t bpBytes = (totalRows > 0u && codeBw > 0u)
                               ? size_t((totalRows + 31ull) >> 5) * size_t(codeBw) * 4u
                               : 0u;
    const size_t dictResEst = std::max<size_t>(16u, gBytes.size()) + gOffs.size() * 4u +
                              size_t(card) * 4u + validWords * 8u + bpBytes;

    std::vector<uint8_t> sBytes;
    std::vector<uint32_t> sOffs, sLens;
    constexpr uint32_t kMaxSampleStrs = 4096u, kMaxSamplePerStr = 512u, kMaxSampleBytes = 256u << 10;
    sBytes.reserve(kMaxSampleBytes);
    const uint32_t stride = std::max<uint32_t>(1u, card / kMaxSampleStrs);
    for (uint32_t e = 0u; e < card && sLens.size() < kMaxSampleStrs && sBytes.size() < kMaxSampleBytes; e += stride) {
        const uint32_t sl = gOffs[e + 1u] - gOffs[e];
        if (sl == 0u) continue;
        const uint32_t take = std::min<uint32_t>(sl, std::min<uint32_t>(kMaxSamplePerStr, kMaxSampleBytes - uint32_t(sBytes.size())));
        sOffs.push_back(uint32_t(sBytes.size()));
        sLens.push_back(take);
        sBytes.insert(sBytes.end(), gBytes.data() + gOffs[e], gBytes.data() + gOffs[e] + take);
    }

    uint64_t symTable[256]{};
    uint8_t symLen[256]{};
    TzdbFsstEnc enc{};
    uint64_t sRaw = 0ull, sComp = 0ull;
    if (!trainTzdbFsstTable(sBytes, sOffs, sLens, symTable, symLen, enc, sRaw, sComp)) return 0;
    if (sComp * 100ull >= sRaw * 90ull) return 0;

    std::vector<uint8_t> cBytes;
    cBytes.reserve(std::max<size_t>(1024u, gBytes.size() / 2u));
    std::vector<uint32_t> eCOff(card, 0u), eCLen(card, 0u);
    for (uint32_t e = 0u; e < card; ++e) {
        const uint32_t sl = gOffs[e + 1u] - gOffs[e];
        eCOff[e] = uint32_t(cBytes.size());
        if (sl > 0u) {
            encodeTzdbFsstStr(enc, gBytes.data() + gOffs[e], sl, cBytes);
            if (cBytes.size() > 0x7FFFFFFFu) return 0;
            eCLen[e] = uint32_t(cBytes.size()) - eCOff[e];
        }
    }

    const size_t cBytesAlloc = std::max<size_t>(16u, (cBytes.size() + 15u) & ~size_t(15u));
    const size_t fsstResEst = std::max<size_t>(16u, sizeof(VnNativeFsstSegDesc)) + cBytesAlloc +
                              256u * 8u + 256u +
                              std::max<size_t>(16u, size_t(totalRows)) * 8u + validWords * 8u;
    if (fsstResEst >= dictResEst || fsstResEst >= gBytes.size()) return 0;

    auto entry = std::make_shared<m8::VarcharEntry>();
    entry->mode = m8::VarcharMode::NativeFsst;
    entry->reportedLayout = TENZZA_COL_VARCHAR_NATIVE_COMP;
    entry->isDict = false;
    entry->isMonotonicFlat = true;
    entry->totalRows = totalRows;
    entry->numFsstSegs = 1u;
    entry->hasNulls = anyNull;

    size_t rbytes = 0u;
    void *dSegs = nullptr, *dCBytes = nullptr;
    if (m8::allocStore(std::max<size_t>(16u, sizeof(VnNativeFsstSegDesc)), &dSegs) != 0 || !dSegs) return -1;
    entry->dFsstSegs = dSegs;
    rbytes += std::max<size_t>(16u, sizeof(VnNativeFsstSegDesc));
    if (m8::allocStore(cBytesAlloc, &dCBytes) != 0 || !dCBytes) return -1;
    entry->dFsstCBytes = dCBytes;
    rbytes += cBytesAlloc;
    if (!cBytes.empty()) std::memcpy(dCBytes, cBytes.data(), cBytes.size());

    if (!allocStoreCopy(entry->dFsstSymTables, 256u, symTable, 256u * sizeof(uint64_t), rbytes) ||
        !allocStoreCopy(entry->dFsstSymLens, 256u, symLen, 256u, rbytes) ||
        !allocStoreCopy(entry->dFsstRowCOff, std::max<size_t>(16u, size_t(totalRows)), nullptr, 0u, rbytes) ||
        !allocStoreCopy(entry->dFsstRowCLen, std::max<size_t>(16u, size_t(totalRows)), nullptr, 0u, rbytes)) {
        return -1;
    }
    if (validWords > 0u) {
        if (!allocStoreCopy(entry->dValidBits, validWords, nullptr, 0u, rbytes)) return -1;
        std::memset(entry->dValidBits, 0, validWords * sizeof(uint64_t));
    }

    VnNativeFsstSegDesc seg0{};
    seg0.rowStart = 0ull;
    seg0.cBytesOff = 0ull;
    seg0.rowCount = uint32_t(totalRows);
    seg0.cBytesLen = uint32_t(cBytes.size());
    seg0.hasSymtable = 2u;
    seg0.validKind = anyNull ? TENZZA_VALID_BITMASK : TENZZA_VALID_ALL_VALID;
    seg0.symIdx = 0u;
    *static_cast<VnNativeFsstSegDesc *>(dSegs) = seg0;

    for (uint64_t r = 0u; r < totalRows; ++r) {
        const uint32_t code = outC[r];
        if (code < card) {
            entry->dFsstRowCOff[r] = eCOff[code];
            entry->dFsstRowCLen[r] = eCLen[code];
            if (entry->dValidBits) entry->dValidBits[r >> 6u] |= (1ull << (r & 63u));
        } else {
            entry->dFsstRowCOff[r] = 0u;
            entry->dFsstRowCLen[r] = 0u;
        }
    }

    entry->byteCount = cBytes.size();
    entry->residentBytes = rbytes;
    m8::installVarcharEntry(key, std::move(entry), numChunks);
    return 1;
}

// Convert decoded .tzdb per-RG local dicts (backwards bytes, dict_ends, 32-bit local codes) into
// compact DictPacked (<= 65K unique), NativeFsst (>= 4 MiB unique compressible), or NativeLocalDict.
int installDecodedTzdbVarchar(TenzzaColKey key, uint32_t numChunks, uint64_t totalRows, int32_t hasNull,
                              const std::vector<TzdbVarcharDecodedRgMeta> &metas,
                              const uint8_t *dictBytesBack, const uint32_t *dictEnds,
                              const uint32_t *rowCodes) {
    // Check if merged unique strings fit in <= 65,536 DictPacked!
    std::vector<uint8_t> gBytes;
    std::vector<uint32_t> gOffs;
    gOffs.push_back(0u);
    gOffs.push_back(0u); // code 0 = ""
    std::unordered_map<std::string, uint32_t> gMap;
    gMap.emplace(std::string(), 0u);

    bool fitGlobal = true;
    std::vector<uint32_t> codeMap;
    std::vector<uint32_t> segMapOff(numChunks, 0u);
    bool anyNull = (hasNull != 0);

    for (uint32_t rg = 0u; rg < numChunks; ++rg) {
        const auto &m = metas[rg];
        if (m.has_null) anyNull = true;
        segMapOff[rg] = uint32_t(codeMap.size());
        if (fitGlobal) {
            codeMap.resize(codeMap.size() + m.dict_entries, 0xFFFFFFFFu);
            const uint8_t *rgBytes = dictBytesBack + m.bytes_off;
            const uint32_t *rgEnds = dictEnds + m.dict_ends_off;
            for (uint32_t e = 1u; e < m.dict_entries; ++e) {
                if (e == m.empty_code) {
                    codeMap[segMapOff[rg] + e] = 0u;
                    continue;
                }
                const uint32_t e1 = rgEnds[e];
                const uint32_t e0 = rgEnds[e - 1u];
                const uint32_t sl = (e1 >= e0) ? (e1 - e0) : 0u;
                const uint8_t *sp = (sl && e1 <= m.bytes_len) ? (rgBytes + (m.bytes_len - e1)) : nullptr;
                std::string str(reinterpret_cast<const char *>(sp ? sp : reinterpret_cast<const uint8_t *>("")), sl);
                auto [it, ins] = gMap.emplace(std::move(str), uint32_t(gOffs.size() - 1u));
                if (ins) {
                    if (gOffs.size() - 1u >= kMaxCompactDictCard || gBytes.size() + sl > 0x7FFFFFFFu) {
                        fitGlobal = false;
                        break;
                    }
                    if (sl && sp) gBytes.insert(gBytes.end(), sp, sp + sl);
                    gOffs.push_back(uint32_t(gBytes.size()));
                }
                codeMap[segMapOff[rg] + e] = it->second;
            }
        }
    }

    if (fitGlobal) {
        sortDictLexicographically(gBytes, gOffs, codeMap);
        const uint32_t card = uint32_t(gOffs.size() - 1u);
        const uint32_t codeBw = bitsForCardinality(card);
        DevBuf remappedCodes;
        if (!remappedCodes.alloc(std::max<size_t>(16u, size_t(totalRows) * sizeof(uint32_t)))) return -1;
        auto *outC = static_cast<uint32_t *>(remappedCodes.ptr);
        for (uint32_t rg = 0u; rg < numChunks; ++rg) {
            const auto &m = metas[rg];
            const uint32_t *rc = rowCodes + m.codes_off;
            const uint32_t mOff = segMapOff[rg];
            for (uint32_t r = 0u; r < m.row_count; ++r) {
                uint32_t lc = rc[r];
                outC[m.row_start + r] = (lc > 0u && lc < m.dict_entries) ? codeMap[mOff + lc] : 0xFFFFFFFFu;
            }
        }

        if (const int fsstRc = tryInstallTzdbFsstCompacted(
                key, numChunks, totalRows, anyNull, card, codeBw, gBytes, gOffs, outC);
            fsstRc != 0) {
            return (fsstRc > 0) ? 0 : -1;
        }

        auto entry = std::make_shared<m8::VarcharEntry>();
        entry->mode = m8::VarcharMode::DictPacked;
        entry->reportedLayout = TENZZA_COL_VARCHAR_NATIVE_COMP;
        entry->isDict = true;
        entry->isMonotonicFlat = true;
        entry->totalRows = totalRows;
        entry->dictCard = card;
        entry->byteCount = gBytes.size();
        entry->codeBitWidth = codeBw;
        size_t rbytes = 0u;

        std::vector<uint32_t> dictLens(card);
        for (uint32_t i = 0u; i < card; ++i) dictLens[i] = gOffs[i + 1u] - gOffs[i];
        uint8_t *rawData = nullptr;
        if (!allocStoreCopy(rawData, std::max<size_t>(16u, gBytes.size()),
                            gBytes.empty() ? nullptr : gBytes.data(), gBytes.size(), rbytes) ||
            !allocStoreCopy(entry->dOffs, gOffs.size(), gOffs.data(), gOffs.size() * 4u, rbytes) ||
            !allocStoreCopy(entry->dLens, card, dictLens.data(), card * 4u, rbytes)) {
            return -1;
        }
        entry->dData = rawData;

        const size_t validWords = (anyNull && totalRows > 0u) ? size_t((totalRows + 63ull) >> 6) : 0u;
        if (validWords > 0u) {
            if (!allocStoreCopy(entry->dValidBits, validWords, nullptr, 0u, rbytes)) return -1;
            entry->hasNulls = true;
            uint32_t nRows = uint32_t(totalRows);
            if (!m8::dispatch("vn_local_dict_mat_valid", validWords, {remappedCodes.ptr, entry->dValidBits},
                              &nRows, sizeof(nRows))) {
                return -1;
            }
        }
        if (totalRows > 0u && codeBw > 0u) {
            const uint64_t nBlks = (totalRows + 31ull) >> 5;
            const size_t compactBytes = size_t(nBlks) * size_t(codeBw) * 4u;
            void *dPacked = nullptr;
            if (m8::allocStore(compactBytes, &dPacked) != 0 || !dPacked) return -1;
            entry->dPackedCodes = static_cast<uint32_t *>(dPacked);
            rbytes += compactBytes;
            VnCodeBpParams bp{uint32_t(totalRows), codeBw, 0xFFFFFFFFu, 0u};
            if (!m8::dispatch("vnative_pack_codes_bp", nBlks, {remappedCodes.ptr, entry->dPackedCodes},
                              &bp, sizeof(bp))) {
                return -1;
            }
        }
        if (!m8::flush()) return -1;
        entry->residentBytes = rbytes;
        m8::installVarcharEntry(key, std::move(entry), numChunks);
        return 0;
    }

    // High-Card .tzdb VARCHAR -> NativeLocalDict with compact 32-row-aligned bitpacked codes per RG!
    std::vector<uint8_t> ldBytes;
    std::vector<uint32_t> ldOffs;
    std::vector<uint32_t> ldLens;
    std::vector<VnLocalDictSegDesc> ldSegs(numChunks);
    size_t totPackedBytes = 16u;
    uint64_t totEntries = 0u;
    for (uint32_t rg = 0u; rg < numChunks; ++rg) {
        totEntries += metas[rg].dict_entries;
        uint32_t bw = bitsForCardinality(metas[rg].dict_entries);
        if (bw > 0u && metas[rg].row_count > 0u) {
            size_t nb = size_t((metas[rg].row_count + 31u) >> 5) * size_t(bw) * 4u;
            totPackedBytes += (nb + 15u) & ~size_t(15u);
        }
    }
    if (totEntries > 0x7FFFFFFFull) return -1;
    ldOffs.reserve(size_t(totEntries) + 1u);
    ldLens.reserve(size_t(totEntries));

    auto entry = std::make_shared<m8::VarcharEntry>();
    entry->mode = m8::VarcharMode::NativeLocalDict;
    entry->reportedLayout = TENZZA_COL_VARCHAR_NATIVE_COMP;
    entry->isDict = false;
    entry->isMonotonicFlat = true;
    entry->totalRows = totalRows;
    entry->hasNulls = anyNull;
    entry->numLdSegs = numChunks;
    entry->totalLdEntries = uint32_t(totEntries);
    size_t rbytes = 0u;

    void *dPackedAll = nullptr;
    if (m8::allocStore(totPackedBytes, &dPackedAll) != 0 || !dPackedAll) return -1;
    std::memset(dPackedAll, 0, totPackedBytes);
    entry->dLdPacked = dPackedAll;
    rbytes += totPackedBytes;

    size_t pOff = 0u;
    {
        m8::BatchScope batch;
        for (uint32_t rg = 0u; rg < numChunks; ++rg) {
            const auto &m = metas[rg];
            const uint32_t dictBase = uint32_t(ldOffs.size());
            const uint8_t *rgBytes = dictBytesBack + m.bytes_off;
            const uint32_t *rgEnds = dictEnds + m.dict_ends_off;

            // Entry 0 = NULL
            ldOffs.push_back(uint32_t(ldBytes.size()));
            ldLens.push_back(0u);
            for (uint32_t e = 1u; e < m.dict_entries; ++e) {
                ldOffs.push_back(uint32_t(ldBytes.size()));
                if (e == m.empty_code) {
                    ldLens.push_back(0u);
                    continue;
                }
                const uint32_t e1 = rgEnds[e];
                const uint32_t e0 = rgEnds[e - 1u];
                const uint32_t sl = (e1 >= e0) ? (e1 - e0) : 0u;
                ldLens.push_back(sl);
                if (sl > 0u && e1 <= m.bytes_len) {
                    if (ldBytes.size() + sl > 0xEFFFFFFFull) return -1;
                    const uint8_t *sp = rgBytes + (m.bytes_len - e1);
                    ldBytes.insert(ldBytes.end(), sp, sp + sl);
                }
            }

            const uint32_t bw = bitsForCardinality(m.dict_entries);
            VnLocalDictSegDesc d{};
            d.rowStart = m.row_start;
            d.rowCount = m.row_count;
            d.dictBase = dictBase;
            d.numEntries = m.dict_entries;
            d.emptyCode = m.empty_code;
            d.bitWidth = bw;
            d.validKind = 0u; // code 0 encodes NULL!
            d.codeLayout = 1u; // compact 32-row-aligned bitpacking
            if (bw > 0u && m.row_count > 0u) {
                d.packedOff = pOff;
                const uint64_t nBlks = (m.row_count + 31u) >> 5;
                const size_t nb = size_t(nBlks) * size_t(bw) * 4u;
                VnCodeBpParams bp{m.row_count, bw, 0xFFFFFFFFu, 0u};
                void *dstSlice = static_cast<uint8_t *>(entry->dLdPacked) + pOff;
                if (!m8::dispatch("vnative_pack_codes_bp", nBlks,
                                  {rowCodes + m.codes_off, dstSlice}, &bp, sizeof(bp))) {
                    return -1;
                }
                pOff += (nb + 15u) & ~size_t(15u);
            }
            ldSegs[rg] = d;
        }
    }
    if (!m8::flush()) return -1;
    ldOffs.push_back(uint32_t(ldBytes.size()));

    uint8_t *rawDict = nullptr;
    uint8_t *rawSegs = nullptr;
    uint8_t *rawValid = nullptr;
    if (!allocStoreCopy(rawDict, std::max<size_t>(16u, ldBytes.size()),
                        ldBytes.empty() ? nullptr : ldBytes.data(), ldBytes.size(), rbytes) ||
        !allocStoreCopy(entry->dOffs, ldOffs.size(), ldOffs.data(), ldOffs.size() * 4u, rbytes) ||
        !allocStoreCopy(entry->dLens, ldLens.size(), ldLens.data(), ldLens.size() * 4u, rbytes) ||
        !allocStoreCopy(rawSegs, ldSegs.size() * sizeof(VnLocalDictSegDesc), ldSegs.data(),
                        ldSegs.size() * sizeof(VnLocalDictSegDesc), rbytes) ||
        !allocStoreCopy(rawValid, 16u, nullptr, 0u, rbytes)) {
        return -1;
    }
    entry->dData = rawDict;
    entry->dLdSegs = rawSegs;
    entry->dLdValidSrc = rawValid;
    entry->byteCount = ldBytes.size();
    entry->residentBytes = rbytes;
    m8::installVarcharEntry(key, std::move(entry), numChunks);
    return 0;
}

bool buildFsstPredOps(const TenzzaStringOpDesc *ops, uint32_t count,
                      std::vector<VnFsstPredOp> &gpuOps, std::vector<uint8_t> &patBytes) {
    if (!count || count > 8u) return false;
    gpuOps.resize(count);
    for (uint32_t i = 0u; i < count; ++i) {
        const auto &op = ops[i];
        const auto *pat = op.pattern;
        if (!pat || pat->collation_is_non_binary || pat->wildcard_mask) return false;
        if (op.op_kind < TENZZA_STR_OP_EQ || op.op_kind > TENZZA_STR_OP_LIKE_MULTI_PERCENT) {
            return false;
        }
        VnFsstPredOp g{};
        g.opKind = uint32_t(op.op_kind);
        g.patOff = uint32_t(patBytes.size());
        g.patLen = pat->total_pattern_bytes;
        g.anchoredStart = pat->anchored_start;
        g.anchoredEnd = pat->anchored_end;
        g.caseInsensitive = pat->case_insensitive;
        g.negated = pat->negated;
        if (op.op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT) {
            if (pat->num_segments == 0u || pat->num_segments > 8u) {
                return false;
            }
            g.numSegs = pat->num_segments;
            for (uint32_t s = 0u; s < pat->num_segments; ++s) {
                g.segOffs[s] = pat->seg_offsets[s];
                g.segLens[s] = pat->seg_lengths[s];
            }
        }
        if (pat->total_pattern_bytes > 0u) {
            if (!pat->pattern_bytes) return false;
            patBytes.insert(patBytes.end(), pat->pattern_bytes,
                            pat->pattern_bytes + pat->total_pattern_bytes);
        }
        gpuOps[i] = g;
    }
    return true;
}

struct LocalDictWeightsHandle {
    std::shared_ptr<m8::VarcharEntry> entry;
    uint64_t outRows = 0u;
    uint64_t outNonNull = 0u;
    uint64_t outBytes = 0u;
    uint8_t outHasNulls = 0u;
    std::vector<uint32_t> survEntries;
    std::vector<uint32_t> survOffs;
    std::vector<uint32_t> survLens;
    std::vector<int64_t> survWeights;
};

} // namespace

namespace m8 {

int uploadVarcharNativeComp(TenzzaColKey key, const TenzzaVarcharNativeSegInput *segs,
                            uint32_t numSegs, uint64_t totalRows, int32_t hasNull) try {
    if (totalRows > INT32_MAX || (numSegs > 0u && !segs)) return -1;
    if (numSegs == 0u || totalRows == 0u) {
        return uploadVarcharNativeFallback(key, segs, numSegs, totalRows, hasNull);
    }
    bool allDict = true;
    bool allFsst = true;
    for (uint32_t s = 0u; s < numSegs; ++s) {
        const auto &seg = segs[s];
        const bool isDictSeg =
            tenzza::common::storage_views::IsLocalDictSeg(seg.encoding) ||
            (tenzza::common::storage_views::IsDictFsstSeg(seg.encoding) && seg.has_symtable <= 1u);
        const bool isFsstSeg =
            tenzza::common::storage_views::IsFsstFlatSeg(seg.encoding) ||
            (tenzza::common::storage_views::IsDictFsstSeg(seg.encoding) && seg.has_symtable == 2u);
        if (!isDictSeg) allDict = false;
        if (!isFsstSeg) allFsst = false;
    }
    if (allDict) {
        int rc = uploadNativeDictSegments(key, segs, numSegs, totalRows, hasNull);
        if (rc == 0) return 0;
    } else if (allFsst) {
        int rc = uploadNativeFsstSegments(key, segs, numSegs, totalRows, hasNull);
        if (rc == 0) return 0;
    }
    return uploadVarcharNativeFallback(key, segs, numSegs, totalRows, hasNull);
} catch (...) {
    return -1;
}

int uploadTzdbVarcharCol(TenzzaColKey key, const TzdbVarcharDecodeChunkDesc *chunks,
                         uint32_t numChunks, const uint8_t *srcBuf, size_t srcTotalBytes,
                         uint64_t totalRows, int32_t hasNull) try {
    if (totalRows != key.row_count || totalRows > INT32_MAX || (numChunks && !chunks)) return -1;
    if (!numChunks || !totalRows) {
        auto entry = std::make_shared<VarcharEntry>();
        entry->mode = VarcharMode::Flat;
        entry->reportedLayout = TENZZA_COL_VARCHAR_NATIVE_COMP;
        entry->totalRows = 0u;
        installVarcharEntry(key, std::move(entry), numChunks);
        return 0;
    }

    uint64_t estEntries = 0u, estBytes = 0u;
    for (uint32_t i = 0u; i < numChunks; ++i) {
        const auto &c = chunks[i];
        estEntries += std::max<uint64_t>(c.dict_entries, uint64_t(c.row_count) + 2ull);
        estBytes += std::max<uint64_t>(c.total_dict_bytes, uint64_t(c.uncompressed_bytes) + 64ull);
    }
    DevBuf dBytes, dEnds, dCodes;
    if (!dBytes.alloc(std::max<size_t>(16u, size_t(estBytes))) ||
        !dEnds.alloc(std::max<size_t>(16u, size_t(estEntries) * sizeof(uint32_t))) ||
        !dCodes.alloc(std::max<size_t>(16u, size_t(totalRows) * sizeof(uint32_t)))) {
        return -1;
    }
    std::vector<TzdbVarcharDecodedRgMeta> metas(numChunks);
    TzdbVarcharDecodedBatchOut out{};
    out.d_bytes = static_cast<uint8_t *>(dBytes.ptr);
    out.bytes_cap = dBytes.bytes;
    out.d_dict_ends = static_cast<uint32_t *>(dEnds.ptr);
    out.dict_ends_cap = dEnds.bytes / sizeof(uint32_t);
    out.d_codes = static_cast<uint32_t *>(dCodes.ptr);
    out.codes_cap = totalRows;
    out.out_rg_meta = metas.data();

    int32_t rc = tenzza_tzdb_decode_varchar_batch(
        chunks, numChunks, srcBuf, srcTotalBytes, &out, TENZZA_CODEC_FLAG_DST_DEVICE, nullptr);
    if (rc != TENZZA_CODEC_OK) return -1;

    return installDecodedTzdbVarchar(key, numChunks, totalRows, hasNull, metas,
                                     out.d_bytes, out.d_dict_ends, out.d_codes);
} catch (...) {
    return -1;
}

int uploadTzdbVarcharStream(TenzzaColKey key, const TzdbVarcharDecodeChunkDesc *chunks,
                            uint32_t numChunks, uint64_t totalRows, int32_t hasNull,
                            TenzzaTzdbVarcharWaveReadFn waveReadFn, void *waveCtx) try {
    if (totalRows != key.row_count || totalRows > INT32_MAX ||
        (numChunks && (!chunks || !waveReadFn))) {
        return -1;
    }
    if (!numChunks || !totalRows) {
        auto entry = std::make_shared<VarcharEntry>();
        entry->mode = VarcharMode::Flat;
        entry->reportedLayout = TENZZA_COL_VARCHAR_NATIVE_COMP;
        entry->totalRows = 0u;
        installVarcharEntry(key, std::move(entry), numChunks);
        return 0;
    }

    size_t maxChunkBytes = 0u;
    uint64_t estEntries = 0u, estBytes = 0u;
    for (uint32_t i = 0u; i < numChunks; ++i) {
        const auto &c = chunks[i];
        const size_t cb = (c.validity_mode == TZDB_VAL_ALL_NULL)
                              ? 0u
                              : size_t(c.outer_codec == TENZZA_CODEC_ZSTD
                                           ? std::max(c.compressed_bytes, c.uncompressed_bytes)
                                           : c.compressed_bytes);
        maxChunkBytes = std::max(maxChunkBytes, cb);
        uint64_t ce = (c.dict_entries > 0u) ? c.dict_entries : (uint64_t(c.row_count) + 2ull);
        uint64_t cby = (c.total_dict_bytes > 0u) ? c.total_dict_bytes : (uint64_t(c.uncompressed_bytes) + 64ull);
        estEntries += ce;
        estBytes += cby;
    }
    constexpr size_t kDefaultWaveCap = 64ULL << 20;
    const size_t waveCap =
        std::max<size_t>(kDefaultWaveCap, ((maxChunkBytes + 65535u) & ~size_t(65535u)) + 4096u);

    // Zero-copy Apple UMA wave buffer (shared MTLBuffer read straight from disk!)
    DevBuf waveBuf, dBytes, dEnds, dCodes;
    if (!waveBuf.alloc(waveCap) ||
        !dBytes.alloc(std::max<size_t>(16u, size_t(estBytes))) ||
        !dEnds.alloc(std::max<size_t>(16u, size_t(estEntries) * sizeof(uint32_t))) ||
        !dCodes.alloc(std::max<size_t>(16u, size_t(totalRows) * sizeof(uint32_t)))) {
        return -1;
    }

    std::vector<TzdbVarcharDecodedRgMeta> metas(numChunks);
    std::vector<TzdbVarcharDecodeChunkDesc> waveDescs;
    const size_t targetWaveBytes = (waveCap >= (8ULL << 20)) ? (waveCap - (4ULL << 20)) : waveCap;
    uint64_t bytesOff = 0u, endsOff = 0u, codesOff = 0u;

    uint32_t rg = 0u;
    while (rg < numChunks) {
        const uint32_t rgBegin = rg;
        size_t est = 0u;
        while (rg < numChunks) {
            const size_t rawB = (chunks[rg].outer_codec == TENZZA_CODEC_ZSTD)
                                    ? std::max(chunks[rg].compressed_bytes, chunks[rg].uncompressed_bytes)
                                    : chunks[rg].compressed_bytes;
            const size_t cb = (chunks[rg].validity_mode == TZDB_VAL_ALL_NULL)
                                  ? 0u
                                  : ((size_t(rawB) + 4095u) & ~size_t(4095u));
            if (rg > rgBegin && est + cb > targetWaveBytes) break;
            est += cb;
            ++rg;
        }
        const uint32_t wn = rg - rgBegin;
        waveDescs.assign(chunks + rgBegin, chunks + rg);
        size_t bytesWritten = 0u;
        if (waveReadFn(waveCtx, rgBegin, rg, static_cast<uint8_t *>(waveBuf.ptr), waveCap,
                       waveDescs.data(), &bytesWritten) != 0 || bytesWritten > waveCap) {
            return -1;
        }
        TzdbVarcharDecodedBatchOut wout{};
        wout.d_bytes = static_cast<uint8_t *>(dBytes.ptr) + bytesOff;
        wout.bytes_cap = (dBytes.bytes >= bytesOff) ? (dBytes.bytes - bytesOff) : 0u;
        wout.d_dict_ends = static_cast<uint32_t *>(dEnds.ptr) + endsOff;
        wout.dict_ends_cap = (dEnds.bytes / sizeof(uint32_t) >= endsOff)
                                 ? (dEnds.bytes / sizeof(uint32_t) - endsOff)
                                 : 0u;
        wout.d_codes = static_cast<uint32_t *>(dCodes.ptr) + codesOff;
        wout.codes_cap = (totalRows >= codesOff) ? (totalRows - codesOff) : 0u;
        wout.out_rg_meta = metas.data() + rgBegin;

        int32_t drc = tenzza_tzdb_decode_varchar_batch(
            waveDescs.data(), wn, static_cast<const uint8_t *>(waveBuf.ptr), bytesWritten, &wout,
            TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE, nullptr);
        if (drc != TENZZA_CODEC_OK) return -1;

        uint64_t wBytesUsed = 0u, wEndsUsed = 0u, wCodesUsed = 0u;
        for (uint32_t k = 0u; k < wn; ++k) {
            auto &m = metas[rgBegin + k];
            wBytesUsed = std::max<uint64_t>(wBytesUsed, m.bytes_off + m.bytes_len);
            wEndsUsed = std::max<uint64_t>(wEndsUsed, m.dict_ends_off + m.dict_entries);
            wCodesUsed = std::max<uint64_t>(wCodesUsed, m.codes_off + m.row_count);
            m.bytes_off += bytesOff;
            m.dict_ends_off += endsOff;
            m.codes_off += codesOff;
        }
        bytesOff += wBytesUsed;
        endsOff += wEndsUsed;
        codesOff += wCodesUsed;
    }

    return installDecodedTzdbVarchar(key, numChunks, totalRows, hasNull, metas,
                                     static_cast<const uint8_t *>(dBytes.ptr),
                                     static_cast<const uint32_t *>(dEnds.ptr),
                                     static_cast<const uint32_t *>(dCodes.ptr));
} catch (...) {
    return -1;
}

// ============================================================================
// Direct Compressed String Predicate Pushdown (ZERO flat/lazyCodes allocation!)
// ============================================================================
static bool tryBuildKmpPatAndFail(VnFsstPredOp &op, const std::vector<uint8_t> &patBytes,
                                  uint8_t out640[640]) {
    if (op.patLen > 64u) return false;
    if (op.opKind != 0u && op.opKind != 1u && op.opKind != 6u && op.opKind != 7u && op.opKind != 9u) {
        return false;
    }
    if (op.opKind == 9u && op.anchoredEnd != 0u) return false;
    std::memset(out640, 0, 640u);
    auto lower = [](uint8_t c) -> uint8_t { return (c >= 'A' && c <= 'Z') ? uint8_t(c + 32u) : c; };
    for (uint32_t i = 0u; i < op.patLen; ++i) {
        uint8_t c = patBytes[op.patOff + i];
        out640[i] = op.caseInsensitive ? lower(c) : c;
    }
    auto buildFail = [&](uint32_t off, uint32_t len) {
        if (len == 0u) return;
        out640[64u + off] = 0u;
        for (uint32_t i = 1u; i < len; ++i) {
            uint32_t k = out640[64u + off + i - 1u];
            while (k > 0u && out640[off + i] != out640[off + k]) k = out640[64u + off + k - 1u];
            if (out640[off + i] == out640[off + k]) ++k;
            out640[64u + off + i] = uint8_t(k);
        }
    };
    if (op.opKind == 9u) {
        for (uint32_t s = 0u; s < op.numSegs; ++s) buildFail(op.segOffs[s], op.segLens[s]);
    } else if (op.opKind == 6u) {
        buildFail(0u, op.patLen);
    }
    // Build 16-char compressed-symbol bitmask prefilter for CONTAINS / LIKE_MULTI_PERCENT (100% exact!)
    // Tracks up to 16 distinct rarest characters in uint16_t litMask[256] at offset 128..639!
    uint32_t needMask = 0u;
    if ((op.opKind == 6u || op.opKind == 9u) && op.patLen > 0u) {
        static const char kRarity[] = "zqxjkvbpygfwmucldrhsnioate ";
        auto rarityScore = [](uint8_t ch) -> int {
            uint8_t lc = (ch >= 'A' && ch <= 'Z') ? uint8_t(ch + 32u) : ch;
            for (int r = 0; kRarity[r]; ++r) {
                if (uint8_t(kRarity[r]) == lc) return r + 1;
            }
            return 0;
        };
        std::vector<uint8_t> uniq;
        bool seenC[256]{};
        for (uint32_t i = 0u; i < op.patLen; ++i) {
            uint8_t c = out640[i];
            if (!seenC[c]) { seenC[c] = true; uniq.push_back(c); }
        }
        std::sort(uniq.begin(), uniq.end(), [&](uint8_t a, uint8_t b) {
            int sa = rarityScore(a), sb = rarityScore(b);
            return (sa != sb) ? (sa < sb) : (a < b);
        });
        const uint32_t nBits = std::min<uint32_t>(16u, uint32_t(uniq.size()));
        for (uint32_t b = 0u; b < nBits; ++b) {
            const uint16_t bit = uint16_t(1u << b);
            std::memcpy(out640 + 128u + size_t(uniq[b]) * 2u, &bit, 2u);
            needMask |= uint32_t(bit);
        }
    }
    op.patOff = needMask;
    return true;
}

int32_t tryEvalNativeVarcharPredBitmask(const TenzzaColumnView *src, const TenzzaStringOpDesc *ops,
                                        uint32_t count, const uint64_t *inputMask,
                                        uint64_t *outputMask, uint8_t intersect) try {
    if (!src || src->d_indexed_row_ids ||
        (src->storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF &&
         src->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_REF)) {
        return 1;
    }
    auto entry = pinVarcharRaw(src->store_table_hash, src->store_table_rows, src->store_col_idx);
    if (!entry) return 1;
    const uint64_t rows = entry->totalRows;
    if (rows == 0u) return 0;
    if (rows > UINT32_MAX) return 1;
    const size_t rowWords = size_t((rows + 63ull) >> 6);

    // 1. DictPacked: O(|dict|) eval on tiny dict -> 1 GPU map pass over bitpacked dPackedCodes!
    if (entry->mode == VarcharMode::DictPacked) {
        TenzzaColumnView dictView{};
        dictView.dtype = TENZZA_DTYPE_VARCHAR;
        dictView.storage_kind = TENZZA_STORAGE_FLAT;
        dictView.row_count = entry->dictCard;
        dictView.byte_count = entry->byteCount;
        dictView.d_data = entry->dData;
        dictView.d_offs = entry->dOffs;
        dictView.d_lens = entry->dLens;

        const size_t dictWords = size_t((uint64_t(entry->dictCard) + 63ull) >> 6);
        DevBuf dictHitMask, dummyCnt;
        if (!dictHitMask.alloc(std::max<size_t>(16u, dictWords * 8u)) || !dummyCnt.alloc(16u)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        int32_t rc = tenzza_string_eval_pred_bitmask(&dictView, ops, count, nullptr,
                                                     static_cast<uint64_t *>(dictHitMask.ptr), 0u, 0);
        if (rc != TENZZA_STRING_OK) return rc;

        VnDictPackedMapParams mp{};
        mp.totalRows = uint32_t(rows);
        mp.bitWidth = entry->codeBitWidth;
        mp.dictCard = entry->dictCard;
        mp.hasValid = entry->dValidBits ? 1u : 0u;
        mp.hasInMask = inputMask ? 1u : 0u;
        mp.intersect = intersect ? 1u : 0u;
        mp.countOnly = 0u;
        const void *packedPtr = entry->dPackedCodes ? static_cast<const void *>(entry->dPackedCodes) : entry->dData;
        const void *validPtr = entry->dValidBits ? static_cast<const void *>(entry->dValidBits) : outputMask;
        const void *inPtr = inputMask ? static_cast<const void *>(inputMask) : outputMask;
        if (!m8::dispatch("vn_dict_packed_map_pred", rowWords,
                          {packedPtr, validPtr, dictHitMask.ptr, inPtr, outputMask, dummyCnt.ptr},
                          &mp, sizeof(mp))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        return TENZZA_STRING_OK;
    }

    // 2. NativeLocalDict: O(|dict|) eval on concatenated unique dicts -> 1 GPU map pass!
    if (entry->mode == VarcharMode::NativeLocalDict && entry->totalLdEntries > 0u) {
        TenzzaColumnView dictView{};
        dictView.dtype = TENZZA_DTYPE_VARCHAR;
        dictView.storage_kind = TENZZA_STORAGE_FLAT;
        dictView.row_count = entry->totalLdEntries;
        dictView.byte_count = entry->byteCount;
        dictView.d_data = entry->dData;
        dictView.d_offs = entry->dOffs;
        dictView.d_lens = entry->dLens;

        const size_t dictWords = size_t((uint64_t(entry->totalLdEntries) + 63ull) >> 6);
        DevBuf dictHitMask, dummyCnt;
        if (!dictHitMask.alloc(std::max<size_t>(16u, dictWords * 8u)) || !dummyCnt.alloc(16u)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        int32_t rc = tenzza_string_eval_pred_bitmask(&dictView, ops, count, nullptr,
                                                     static_cast<uint64_t *>(dictHitMask.ptr), 0u, 0);
        if (rc != TENZZA_STRING_OK) return rc;

        VnLocalDictMapParams lp{};
        lp.totalRows = uint32_t(rows);
        lp.numSegs = entry->numLdSegs;
        lp.hasInMask = inputMask ? 1u : 0u;
        lp.intersect = intersect ? 1u : 0u;
        lp.countOnly = 0u;
        const void *inPtr = inputMask ? static_cast<const void *>(inputMask) : outputMask;
        if (!m8::dispatch("vn_local_dict_map_pred", rowWords,
                          {entry->dLdSegs, entry->dLdPacked, entry->dLdValidSrc,
                           dictHitMask.ptr, inPtr, outputMask, dummyCnt.ptr},
                          &lp, sizeof(lp))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        return TENZZA_STRING_OK;
    }

    // 3. NativeFsst: streaming GPU in-register FSST decode + predicate evaluation!
    if (entry->mode == VarcharMode::NativeFsst) {
        std::vector<VnFsstPredOp> gpuOps;
        std::vector<uint8_t> patBytes;
        if (!buildFsstPredOps(ops, count, gpuOps, patBytes)) return 1;

        DevBuf opsBuf, patBuf, statsBuf, tmpMask;
        if (!opsBuf.alloc(gpuOps.size() * sizeof(VnFsstPredOp)) ||
            !patBuf.alloc(std::max<size_t>(16u, patBytes.size())) ||
            !statsBuf.alloc(16u)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        std::memcpy(opsBuf.ptr, gpuOps.data(), gpuOps.size() * sizeof(VnFsstPredOp));
        if (!patBytes.empty()) std::memcpy(patBuf.ptr, patBytes.data(), patBytes.size());
        std::memset(statsBuf.ptr, 0, 16u);

        // If intersect == 1, stage into tmpMask first so outputMask stays intact if any row > 256B!
        uint64_t *dstMask = outputMask;
        if (intersect) {
            if (!tmpMask.alloc(rowWords * 8u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
            dstMask = static_cast<uint64_t *>(tmpMask.ptr);
        }
        VnFsstPredParams fp{};
        fp.totalRows = uint32_t(rows);
        fp.numFsstSegs = entry->numFsstSegs;
        fp.numOps = count;
        fp.hasValid = entry->dValidBits ? 1u : 0u;
        fp.hasInMask = inputMask ? 1u : 0u;
        fp.intersect = 0u;
        fp.countOnly = 0u;
        const void *validPtr = entry->dValidBits ? static_cast<const void *>(entry->dValidBits) : dstMask;
        const void *inPtr = inputMask ? static_cast<const void *>(inputMask) : dstMask;
        uint8_t kmp640[640];
        VnFsstPredOp kmpOp = gpuOps[0];
        if (count == 1u && tryBuildKmpPatAndFail(kmpOp, patBytes, kmp640)) {
            DevBuf kmpBuf;
            if (!kmpBuf.alloc(640u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
            std::memcpy(opsBuf.ptr, &kmpOp, sizeof(kmpOp));
            std::memcpy(kmpBuf.ptr, kmp640, 640u);
            const size_t kmpGroups = (rowWords + 3u) >> 2u;
            fp.intersect = intersect ? 1u : 0u;
            const void *kValid = entry->dValidBits ? static_cast<const void *>(entry->dValidBits) : outputMask;
            const void *kIn = inputMask ? static_cast<const void *>(inputMask) : outputMask;
            if (!m8::dispatchGroups("vn_fsst_eval_pred_kmp", kmpGroups, 256u,
                                    {entry->dFsstSegs, entry->dFsstCBytes, entry->dFsstRowCOff,
                                     entry->dFsstRowCLen, entry->dFsstSymTables, entry->dFsstSymLens,
                                     kValid, kIn, outputMask, statsBuf.ptr, opsBuf.ptr, kmpBuf.ptr},
                                    &fp, sizeof(fp))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            return TENZZA_STRING_OK;
        }
        const size_t fsstGroups = (rowWords + 1u) >> 1u;
        if (!m8::dispatchGroups("vn_fsst_eval_pred", fsstGroups, 128u,
                                {entry->dFsstSegs, entry->dFsstCBytes, entry->dFsstRowCOff,
                                 entry->dFsstRowCLen, entry->dFsstSymTables, entry->dFsstSymLens,
                                 validPtr, inPtr, dstMask, statsBuf.ptr, opsBuf.ptr, patBuf.ptr},
                                &fp, sizeof(fp)) || !m8::flush()) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const auto *st = static_cast<const uint32_t *>(statsBuf.ptr);
        if (st[1] != 0u) return 1; // row > 256B -> fallback cleanly to Tier-1.5 GPU lazyFlat!
        if (intersect) {
            const auto *tm = static_cast<const uint64_t *>(tmpMask.ptr);
            for (size_t w = 0u; w < rowWords; ++w) outputMask[w] &= tm[w];
        }
        return TENZZA_STRING_OK;
    }

    return 1;
} catch (...) {
    return 1;
}

int32_t tryCountNativeVarcharPred(const TenzzaColumnView *src, int32_t opKind,
                                  const TenzzaLikePatternDesc *pat, uint64_t *countOut) try {
    if (!src || !pat || !countOut || src->d_indexed_row_ids ||
        (src->storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF &&
         src->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_REF)) {
        return 1;
    }
    auto entry = pinVarcharRaw(src->store_table_hash, src->store_table_rows, src->store_col_idx);
    if (!entry) return 1;
    const uint64_t rows = entry->totalRows;
    if (rows == 0u) { *countOut = 0u; return 0; }
    if (rows > UINT32_MAX) return 1;
    const size_t rowWords = size_t((rows + 63ull) >> 6);

    TenzzaStringOpDesc op{};
    op.op_kind = opKind;
    op.pattern = pat;

    if (entry->mode == VarcharMode::DictPacked) {
        TenzzaColumnView dictView{};
        dictView.dtype = TENZZA_DTYPE_VARCHAR;
        dictView.storage_kind = TENZZA_STORAGE_FLAT;
        dictView.row_count = entry->dictCard;
        dictView.byte_count = entry->byteCount;
        dictView.d_data = entry->dData;
        dictView.d_offs = entry->dOffs;
        dictView.d_lens = entry->dLens;

        const size_t dictWords = size_t((uint64_t(entry->dictCard) + 63ull) >> 6);
        DevBuf dictHitMask, statsBuf;
        if (!dictHitMask.alloc(std::max<size_t>(16u, dictWords * 8u)) || !statsBuf.alloc(16u)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        std::memset(statsBuf.ptr, 0, 16u);
        int32_t rc = tenzza_string_eval_pred_bitmask(&dictView, &op, 1u, nullptr,
                                                     static_cast<uint64_t *>(dictHitMask.ptr), 0u, 0);
        if (rc != TENZZA_STRING_OK) return rc;

        VnDictPackedMapParams mp{};
        mp.totalRows = uint32_t(rows);
        mp.bitWidth = entry->codeBitWidth;
        mp.dictCard = entry->dictCard;
        mp.hasValid = entry->dValidBits ? 1u : 0u;
        mp.countOnly = 1u;
        const void *packedPtr = entry->dPackedCodes ? static_cast<const void *>(entry->dPackedCodes) : entry->dData;
        const void *validPtr = entry->dValidBits ? static_cast<const void *>(entry->dValidBits) : dictHitMask.ptr;
        if (!m8::dispatch("vn_dict_packed_map_pred", rowWords,
                          {packedPtr, validPtr, dictHitMask.ptr, dictHitMask.ptr, dictHitMask.ptr, statsBuf.ptr},
                          &mp, sizeof(mp)) || !m8::flush()) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        *countOut = *static_cast<const uint32_t *>(statsBuf.ptr);
        return TENZZA_STRING_OK;
    }

    if (entry->mode == VarcharMode::NativeLocalDict && entry->totalLdEntries > 0u) {
        TenzzaColumnView dictView{};
        dictView.dtype = TENZZA_DTYPE_VARCHAR;
        dictView.storage_kind = TENZZA_STORAGE_FLAT;
        dictView.row_count = entry->totalLdEntries;
        dictView.byte_count = entry->byteCount;
        dictView.d_data = entry->dData;
        dictView.d_offs = entry->dOffs;
        dictView.d_lens = entry->dLens;

        const size_t dictWords = size_t((uint64_t(entry->totalLdEntries) + 63ull) >> 6);
        DevBuf dictHitMask, statsBuf;
        if (!dictHitMask.alloc(std::max<size_t>(16u, dictWords * 8u)) || !statsBuf.alloc(16u)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        std::memset(statsBuf.ptr, 0, 16u);
        int32_t rc = tenzza_string_eval_pred_bitmask(&dictView, &op, 1u, nullptr,
                                                     static_cast<uint64_t *>(dictHitMask.ptr), 0u, 0);
        if (rc != TENZZA_STRING_OK) return rc;

        VnLocalDictMapParams lp{};
        lp.totalRows = uint32_t(rows);
        lp.numSegs = entry->numLdSegs;
        lp.countOnly = 1u;
        if (!m8::dispatch("vn_local_dict_map_pred", rowWords,
                          {entry->dLdSegs, entry->dLdPacked, entry->dLdValidSrc,
                           dictHitMask.ptr, dictHitMask.ptr, dictHitMask.ptr, statsBuf.ptr},
                          &lp, sizeof(lp)) || !m8::flush()) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        *countOut = *static_cast<const uint32_t *>(statsBuf.ptr);
        return TENZZA_STRING_OK;
    }

    if (entry->mode == VarcharMode::NativeFsst) {
        std::vector<VnFsstPredOp> gpuOps;
        std::vector<uint8_t> patBytes;
        if (!buildFsstPredOps(&op, 1u, gpuOps, patBytes)) return 1;
        DevBuf opsBuf, patBuf, statsBuf;
        if (!opsBuf.alloc(sizeof(VnFsstPredOp)) ||
            !patBuf.alloc(std::max<size_t>(16u, patBytes.size())) ||
            !statsBuf.alloc(16u)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        std::memcpy(opsBuf.ptr, gpuOps.data(), sizeof(VnFsstPredOp));
        if (!patBytes.empty()) std::memcpy(patBuf.ptr, patBytes.data(), patBytes.size());
        std::memset(statsBuf.ptr, 0, 16u);

        VnFsstPredParams fp{};
        fp.totalRows = uint32_t(rows);
        fp.numFsstSegs = entry->numFsstSegs;
        fp.numOps = 1u;
        fp.hasValid = entry->dValidBits ? 1u : 0u;
        fp.countOnly = 1u;
        const void *validPtr = entry->dValidBits ? static_cast<const void *>(entry->dValidBits) : statsBuf.ptr;
        uint8_t kmp640[640];
        VnFsstPredOp kmpOp = gpuOps[0];
        if (tryBuildKmpPatAndFail(kmpOp, patBytes, kmp640)) {
            DevBuf kmpBuf;
            if (!kmpBuf.alloc(640u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
            std::memcpy(opsBuf.ptr, &kmpOp, sizeof(kmpOp));
            std::memcpy(kmpBuf.ptr, kmp640, 640u);
            const size_t kmpGroups = (rowWords + 3u) >> 2u;
            if (!m8::dispatchGroups("vn_fsst_eval_pred_kmp", kmpGroups, 256u,
                                    {entry->dFsstSegs, entry->dFsstCBytes, entry->dFsstRowCOff,
                                     entry->dFsstRowCLen, entry->dFsstSymTables, entry->dFsstSymLens,
                                     validPtr, statsBuf.ptr, statsBuf.ptr, statsBuf.ptr, opsBuf.ptr, kmpBuf.ptr},
                                    &fp, sizeof(fp)) || !m8::flush()) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            *countOut = *static_cast<const uint32_t *>(statsBuf.ptr);
            return TENZZA_STRING_OK;
        }
        const size_t fsstGroups = (rowWords + 1u) >> 1u;
        if (!m8::dispatchGroups("vn_fsst_eval_pred", fsstGroups, 128u,
                                {entry->dFsstSegs, entry->dFsstCBytes, entry->dFsstRowCOff,
                                 entry->dFsstRowCLen, entry->dFsstSymTables, entry->dFsstSymLens,
                                 validPtr, statsBuf.ptr, statsBuf.ptr, statsBuf.ptr, opsBuf.ptr, patBuf.ptr},
                                &fp, sizeof(fp)) || !m8::flush()) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const auto *st = static_cast<const uint32_t *>(statsBuf.ptr);
        if (st[1] != 0u) return 1;
        *countOut = st[0];
        return TENZZA_STRING_OK;
    }
    return 1;
} catch (...) {
    return 1;
}

} // namespace m8

// ============================================================================
// Real GPU tenzza_storage_local_dict_weights_{prepare,materialize,destroy} (A3/A7!)
// ============================================================================
extern "C" int32_t tenzza_storage_local_dict_weights_prepare(
    uint64_t tableHash, uint64_t refTableRows, uint32_t colIdx,
    const uint64_t *dFilterBitmaskOrNull, uint64_t rowCount, uint64_t maxEntriesCap,
    TenzzaLocalDictWeightsPlan *outPlan, void **outHandle, int32_t deviceId) try {
    if (deviceId != 0 || !outPlan || !outHandle) return TENZZA_ERR_INVALID_ARG;
    *outPlan = {};
    *outHandle = nullptr;
    if (rowCount > UINT32_MAX) return 1;

    auto entry = m8::pinVarcharRaw(tableHash, refTableRows, colIdx);
    if (!entry || entry->totalRows != rowCount) return 1;
    if (entry->mode != m8::VarcharMode::DictPacked &&
        entry->mode != m8::VarcharMode::Dict32 &&
        entry->mode != m8::VarcharMode::NativeLocalDict) {
        return 1;
    }

    const uint32_t numEntries = (entry->mode == m8::VarcharMode::NativeLocalDict)
                                    ? entry->totalLdEntries
                                    : entry->dictCard;
    if (numEntries == 0u || rowCount == 0u) {
        auto h = std::make_unique<LocalDictWeightsHandle>();
        h->entry = entry;
        *outHandle = h.release();
        return 0;
    }

    DevBuf weightsBuf, nullBuf;
    if (!weightsBuf.alloc(size_t(numEntries) * sizeof(uint32_t)) || !nullBuf.alloc(16u)) {
        return TENZZA_ERR_DEVICE_ALLOC;
    }
    std::memset(weightsBuf.ptr, 0, size_t(numEntries) * sizeof(uint32_t));
    std::memset(nullBuf.ptr, 0, 16u);

    VnWeightsParams wp{};
    wp.totalRows = uint32_t(rowCount);
    wp.numSegs = entry->numLdSegs;
    wp.bitWidth = entry->codeBitWidth;
    wp.dictCard = entry->dictCard;
    wp.hasFilter = dFilterBitmaskOrNull ? 1u : 0u;
    wp.hasValid = entry->dValidBits ? 1u : 0u;
    wp.mode = (entry->mode == m8::VarcharMode::DictPacked) ? 0u
            : (entry->mode == m8::VarcharMode::Dict32) ? 1u : 2u;

    const void *filterPtr = dFilterBitmaskOrNull ? static_cast<const void *>(dFilterBitmaskOrNull) : weightsBuf.ptr;
    if (entry->mode == m8::VarcharMode::NativeLocalDict) {
        if (!m8::dispatch("vn_weights_count_local_segs", rowCount,
                          {entry->dLdSegs, entry->dLdPacked, entry->dLdValidSrc, filterPtr,
                           weightsBuf.ptr, nullBuf.ptr},
                          &wp, sizeof(wp)) || !m8::flush()) {
            return TENZZA_ERR_DEVICE_ALLOC;
        }
    } else {
        const void *codesPtr = (entry->mode == m8::VarcharMode::DictPacked)
            ? (entry->dPackedCodes ? static_cast<const void *>(entry->dPackedCodes) : entry->dData)
            : static_cast<const void *>(entry->dCodes);
        const void *validPtr = entry->dValidBits ? static_cast<const void *>(entry->dValidBits) : weightsBuf.ptr;
        if (!m8::dispatch("vn_weights_count_dict", rowCount,
                          {codesPtr, validPtr, filterPtr, weightsBuf.ptr, nullBuf.ptr},
                          &wp, sizeof(wp)) || !m8::flush()) {
            return TENZZA_ERR_DEVICE_ALLOC;
        }
    }

    const auto *wArr = static_cast<const uint32_t *>(weightsBuf.ptr);
    const uint64_t nullWeight = *static_cast<const uint32_t *>(nullBuf.ptr);
    const uint32_t *dLens = entry->dLens;

    auto h = std::make_unique<LocalDictWeightsHandle>();
    h->entry = entry;
    uint64_t bytesAcc = 0u;
    for (uint32_t e = 0u; e < numEntries; ++e) {
        uint32_t w = wArr[e];
        if (!w) continue;
        h->survEntries.push_back(e);
        h->survOffs.push_back(uint32_t(bytesAcc));
        uint32_t len = dLens[e];
        h->survLens.push_back(len);
        h->survWeights.push_back(int64_t(w));
        bytesAcc += len;
        if (bytesAcc > 0x7FFFFFFFull) return 1;
        if (maxEntriesCap > 0u && h->survEntries.size() + (nullWeight ? 1u : 0u) > maxEntriesCap) {
            return 1;
        }
    }
    h->outNonNull = h->survEntries.size();
    if (nullWeight > 0u) {
        h->outHasNulls = 1u;
        h->survOffs.push_back(uint32_t(bytesAcc));
        h->survLens.push_back(0u);
        h->survWeights.push_back(int64_t(nullWeight));
    }
    h->outRows = h->outNonNull + (h->outHasNulls ? 1u : 0u);
    h->outBytes = bytesAcc;
    if (maxEntriesCap > 0u && h->outRows > maxEntriesCap) return 1;

    outPlan->out_rows = h->outRows;
    outPlan->out_bytes = h->outBytes;
    outPlan->out_has_nulls = h->outHasNulls;
    *outHandle = h.release();
    return 0;
} catch (...) {
    return TENZZA_ERR_DEVICE_ALLOC;
}

extern "C" int32_t tenzza_storage_local_dict_weights_materialize(
    void *handle, void *dVarcharBytes, uint32_t *dVarcharOffsets, uint32_t *dVarcharLengths,
    uint64_t *dVarcharValid, int64_t *dWeights, int32_t deviceId) try {
    if (!handle || !dVarcharOffsets || !dVarcharLengths || !dWeights || deviceId != 0) {
        return TENZZA_ERR_INVALID_ARG;
    }
    const auto *h = static_cast<const LocalDictWeightsHandle *>(handle);
    if (h->outRows == 0u) return 0;
    if (h->outBytes > 0u && !dVarcharBytes) return TENZZA_ERR_INVALID_ARG;
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_ERR_DEVICE_ALLOC;

    std::memcpy(dVarcharOffsets, h->survOffs.data(), size_t(h->outRows) * sizeof(uint32_t));
    std::memcpy(dVarcharLengths, h->survLens.data(), size_t(h->outRows) * sizeof(uint32_t));
    std::memcpy(dWeights, h->survWeights.data(), size_t(h->outRows) * sizeof(int64_t));

    if (dVarcharValid) {
        const size_t vWords = size_t((h->outRows + 63ull) >> 6);
        std::memset(dVarcharValid, 0, vWords * sizeof(uint64_t));
        for (uint64_t i = 0u; i < h->outNonNull; ++i) {
            dVarcharValid[i >> 6] |= (1ull << (i & 63u));
        }
    }
    if (h->outNonNull > 0u && h->outBytes > 0u) {
        DevBuf survBuf;
        if (!survBuf.alloc(size_t(h->outNonNull) * sizeof(uint32_t))) return TENZZA_ERR_DEVICE_ALLOC;
        std::memcpy(survBuf.ptr, h->survEntries.data(), size_t(h->outNonNull) * sizeof(uint32_t));
        uint32_t nn = uint32_t(h->outNonNull);
        if (!m8::dispatch("vn_weights_gather_entries", h->outNonNull,
                          {survBuf.ptr, h->entry->dData, h->entry->dOffs, h->entry->dLens,
                           dVarcharOffsets, dVarcharBytes},
                          &nn, sizeof(nn)) || !m8::flush()) {
            return TENZZA_ERR_DEVICE_ALLOC;
        }
    }
    return 0;
} catch (...) {
    return TENZZA_ERR_DEVICE_ALLOC;
}

extern "C" void tenzza_storage_local_dict_weights_destroy(void *handle) {
    delete static_cast<LocalDictWeightsHandle *>(handle);
}
