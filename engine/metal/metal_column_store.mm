// SPDX-License-Identifier: Apache-2.0
// Global pinned-byte reporting in set_table_pinned is licensed under LicenseRef-MITNAR-1.0.
#include "metal_column_store.hpp"
#include "metal_context.hpp"
#include "metal_fixed_comp.hpp"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

namespace {
using Column = TenzzaColumnView;
using U32 = uint32_t;
constexpr int invalid = TENZZA_AGG_ERR_INVALID_ARG;
constexpr int unsupported = TENZZA_AGG_ERR_UNSUPPORTED;
constexpr int allocation = TENZZA_AGG_ERR_DEVICE_ALLOC;

struct StoreBuf {
    void *ptr = nullptr;
    size_t bytes = 0;
    StoreBuf() = default;
    StoreBuf(const StoreBuf &) = delete;
    StoreBuf &operator=(const StoreBuf &) = delete;
    ~StoreBuf() { if (ptr) tenzza_device_free(ptr, 0); }
};

struct FixedForBpParams {
    uint64_t baseVal;
    uint32_t rows;
    uint32_t srcWidth;
    uint32_t dstWidth;
    uint32_t bitWidth;
    uint32_t isSigned;
    uint32_t hasValid;
};
static_assert(sizeof(FixedForBpParams) == 32u);

struct FixedColumn {
    StoreBuf data;          // flat payload when !isComp; 32-row FOR+BP words when isComp
    StoreBuf bits;          // validity bitmap (optional)
    Column view{};
    int32_t storedWidth = 0;
    int32_t reportedLayout = TENZZA_COL_FIXED;
    bool isComp = false;
    uint64_t compBase = 0;
    uint8_t compBw = 0;
    uint8_t compIsSigned = 0;
    // Detachable Tier-1.5 soft caches (reclaimed BEFORE ever evicting base resident columns).
    std::shared_ptr<StoreBuf> lazyFlat;
    std::map<int32_t, std::shared_ptr<StoreBuf>> widened;
    uint64_t bytes = 0;
    bool pinned = false;      // Cached invariant: userPinned || (guardPinCount > 0u)
    bool userPinned = false;
    uint32_t guardPinCount = 0u;
    uint64_t lastUsed = 0;
    uint64_t lastQueryEpoch = 0;
    void syncPinnedFlag() noexcept { pinned = userPinned || (guardPinCount > 0u); }
};

using FixedKey = std::tuple<uint64_t, uint64_t, U32>;
struct FixedStore {
    std::mutex mutex;
    uint64_t lruClock = 0;
    std::map<FixedKey, std::shared_ptr<FixedColumn>> columns;
};

FixedStore &fixedStore() {
    static FixedStore store;
    return store;
}

std::atomic<uint64_t> gFixedEvictionCount{0};
std::atomic<uint64_t> gCompressedSegsLoaded{0};
std::atomic<int32_t> gLastColLayout{TENZZA_COL_ABSENT};

bool gpuUnpackFixedCompToBuf(const FixedColumn &col, uint32_t dstW, bool dstSigned, void *dstPtr) {
    const uint64_t rows = col.view.row_count;
    if (!rows) return true;
    FixedForBpParams params{};
    params.baseVal = col.compBase;
    params.rows = static_cast<uint32_t>(rows);
    params.srcWidth = static_cast<uint32_t>(col.storedWidth);
    params.dstWidth = dstW;
    params.bitWidth = col.compBw;
    params.isSigned = dstSigned ? 1u : 0u;
    params.hasValid = 0u;
    const void *packedPtr = col.data.ptr ? col.data.ptr : dstPtr;
    if (!m8::dispatch("fixed_comp_unpack_for_bp", rows, {packedPtr, dstPtr}, &params,
                      sizeof(params))) {
        return false;
    }
    return m8::flush();
}

std::shared_ptr<StoreBuf> ensureLazyFlat(const std::shared_ptr<FixedColumn> &colPtr) {
    {
        auto &store = fixedStore();
        std::lock_guard lock(store.mutex);
        if (colPtr->lazyFlat) return colPtr->lazyFlat;
    }
    auto buf = std::make_shared<StoreBuf>();
    const size_t nbytes = size_t(colPtr->view.row_count) * size_t(colPtr->storedWidth);
    if (nbytes) {
        if (m8::allocStore(nbytes, &buf->ptr) || !buf->ptr) return {};
        buf->bytes = nbytes;
        if (!gpuUnpackFixedCompToBuf(*colPtr, static_cast<uint32_t>(colPtr->storedWidth),
                                     colPtr->compIsSigned != 0u, buf->ptr)) {
            return {};
        }
    }
    std::shared_ptr<StoreBuf> chosen;
    {
        auto &store = fixedStore();
        std::lock_guard lock(store.mutex);
        if (!colPtr->lazyFlat) colPtr->lazyFlat = std::move(buf);
        chosen = colPtr->lazyFlat;
    }
    return chosen;
}

int uploadFixed(TenzzaColKey key, const void *data, int32_t width, const uint8_t *valid,
                uint64_t rows, int32_t hasNull) try {
    if (rows != key.row_count || rows > INT32_MAX || (rows && (!data || (hasNull && !valid))) ||
        (width != 1 && width != 2 && width != 4 && width != 8)) return invalid;
    auto column = std::make_shared<FixedColumn>();
    size_t maskBytes = hasNull ? (rows + 63) / 64 * 8 : 0;
    if (rows * width) {
        if (m8::allocStore(rows * width, &column->data.ptr) || !column->data.ptr) return allocation;
        column->data.bytes = rows * width;
        column->bytes += rows * width;
    }
    if (maskBytes) {
        if (m8::allocStore(maskBytes, &column->bits.ptr) || !column->bits.ptr) return allocation;
        column->bits.bytes = maskBytes;
        column->bytes += maskBytes;
    }
    if (rows) std::memcpy(column->data.ptr, data, rows * width);
    column->storedWidth = width;
    column->reportedLayout = TENZZA_COL_FIXED;
    auto &view = column->view;
    view.d_data = column->data.ptr;
    view.row_count = rows;
    view.dtype = width == 1 ? TENZZA_DTYPE_I8 : width == 2 ? TENZZA_DTYPE_I16 :
                 width == 4 ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    if (maskBytes) {
        view.has_nulls = 1;
        view.d_valid_bits = static_cast<uint64_t *>(column->bits.ptr);
        std::memset(column->bits.ptr, 0, maskBytes);
        for (size_t row = 0; row < rows; ++row)
            if (valid[row]) view.d_valid_bits[row >> 6] |= uint64_t(1) << (row & 63);
    }
    {
        auto &store = fixedStore();
        std::lock_guard lock(store.mutex);
        column->lastUsed = m8::nextStoreLruTick();
        if (uint64_t ep = m8::activeQueryEpoch()) column->lastQueryEpoch = ep;
        const FixedKey fk{key.table_hash, rows, key.col_idx};
        if (auto prev = store.columns.find(fk); prev != store.columns.end() && prev->second) {
            column->userPinned = prev->second->userPinned;
            column->guardPinCount = prev->second->guardPinCount;
            column->syncPinnedFlag();
        }
        store.columns[fk] = std::move(column);
    }
    gLastColLayout.store(TENZZA_COL_FIXED, std::memory_order_relaxed);
    return 0;
} catch (...) { return allocation; }

} // namespace

namespace m8 {

void noteCompressedSegsLoaded(uint64_t delta, int32_t layout) {
    if (delta) gCompressedSegsLoaded.fetch_add(delta, std::memory_order_relaxed);
    if (layout != TENZZA_COL_ABSENT) gLastColLayout.store(layout, std::memory_order_relaxed);
}

int installGpuFixedColumn(TenzzaColKey key, void *&dFlatInOut, size_t flatBytes, void *&dBitsInOut,
                          size_t bitsBytes, uint64_t totalRows, uint32_t srcWidth, bool isSigned,
                          bool allowCompress, uint64_t compSegsDelta, int32_t reportedLayout) try {
    auto column = std::make_shared<FixedColumn>();
    column->storedWidth = static_cast<int32_t>(srcWidth);
    column->reportedLayout = reportedLayout;
    column->compIsSigned = isSigned ? 1u : 0u;

    bool packedOk = false;
    if (allowCompress && totalRows > 0u && dFlatInOut && (srcWidth == 1u || srcWidth == 2u ||
        srcWidth == 4u || srcWidth == 8u)) {
        const uint32_t numGroups =
            static_cast<uint32_t>(std::min<uint64_t>(256u, (totalRows + 255u) / 256u));
        void *dBounds = nullptr;
        if (tenzza_device_alloc(size_t(numGroups) * 3u * sizeof(uint64_t), &dBounds, 0) == 0 &&
            dBounds) {
            FixedForBpParams mp{};
            mp.rows = static_cast<uint32_t>(totalRows);
            mp.srcWidth = srcWidth;
            mp.dstWidth = srcWidth;
            mp.isSigned = isSigned ? 1u : 0u;
            mp.hasValid = (dBitsInOut && bitsBytes) ? 1u : 0u;
            const void *validPtr = mp.hasValid ? dBitsInOut : dFlatInOut;
            if (m8::dispatchGroups("fixed_comp_minmax_reduce", numGroups, 256u,
                                   {dFlatInOut, validPtr, dBounds}, &mp, sizeof(mp)) &&
                m8::flush()) {
                const auto *b = static_cast<const uint64_t *>(dBounds);
                uint64_t loU = 0u, hiU = 0u, totCnt = 0u;
                for (uint32_t g = 0; g < numGroups; ++g) {
                    const uint64_t c = b[g * 3u + 2u];
                    if (!c) continue;
                    const uint64_t glo = b[g * 3u + 0u];
                    const uint64_t ghi = b[g * 3u + 1u];
                    if (totCnt == 0u) {
                        loU = glo;
                        hiU = ghi;
                    } else if (isSigned) {
                        if (static_cast<int64_t>(glo) < static_cast<int64_t>(loU)) loU = glo;
                        if (static_cast<int64_t>(ghi) > static_cast<int64_t>(hiU)) hiU = ghi;
                    } else {
                        if (glo < loU) loU = glo;
                        if (ghi > hiU) hiU = ghi;
                    }
                    totCnt += c;
                }
                uint32_t bw = 0u;
                if (totCnt > 0u) {
                    const uint64_t span = hiU - loU;
                    if (span == 0u) bw = 0u;
                    else if (span >= (1ULL << 63)) bw = 64u;
                    else bw = 64u - static_cast<uint32_t>(__builtin_clzll(span));
                }
                const uint64_t numBlocks = (totalRows + 31ULL) >> 5;
                const size_t packedBytes =
                    (bw == 0u) ? 0u : (static_cast<size_t>(numBlocks) * size_t(bw) + 1u) * 4u;
                if (bw < srcWidth * 8u && (bw == 0u || packedBytes * 100ULL <= flatBytes * 85ULL)) {
                    if (bw == 0u) {
                        column->isComp = true;
                        column->compBase = (totCnt > 0u) ? loU : 0ULL;
                        column->compBw = 0u;
                        packedOk = true;
                    } else {
                        void *dPacked = nullptr;
                        if (m8::allocStore(packedBytes, &dPacked) == 0 && dPacked) {
                            FixedForBpParams pp = mp;
                            pp.baseVal = loU;
                            pp.bitWidth = bw;
                            if (m8::dispatch("fixed_comp_pack_for_bp", numBlocks,
                                             {dFlatInOut, validPtr, dPacked}, &pp, sizeof(pp)) &&
                                m8::flush()) {
                                column->isComp = true;
                                column->compBase = loU;
                                column->compBw = static_cast<uint8_t>(bw);
                                column->data.ptr = dPacked;
                                column->data.bytes = packedBytes;
                                column->bytes += packedBytes;
                                packedOk = true;
                            } else {
                                tenzza_device_free(dPacked, 0);
                            }
                        }
                    }
                }
            }
            tenzza_device_free(dBounds, 0);
        }
    }

    if (packedOk) {
        if (dFlatInOut) {
            tenzza_device_free(dFlatInOut, 0);
            dFlatInOut = nullptr;
        }
    } else if (dFlatInOut && flatBytes) {
        // Move flat buffer into STORE pool so arbitrator accounting stays exact.
        void *dStoreFlat = nullptr;
        if (m8::allocStore(flatBytes, &dStoreFlat) || !dStoreFlat) return allocation;
        std::memcpy(dStoreFlat, dFlatInOut, flatBytes);
        tenzza_device_free(dFlatInOut, 0);
        dFlatInOut = nullptr;
        column->data.ptr = dStoreFlat;
        column->data.bytes = flatBytes;
        column->bytes += flatBytes;
    }

    if (dBitsInOut && bitsBytes) {
        column->bits.ptr = dBitsInOut;
        column->bits.bytes = bitsBytes;
        column->bytes += bitsBytes;
        dBitsInOut = nullptr;
    }

    auto &view = column->view;
    view.d_data = column->isComp ? nullptr : column->data.ptr;
    view.row_count = totalRows;
    view.dtype = srcWidth == 1 ? (isSigned ? TENZZA_DTYPE_I8 : TENZZA_DTYPE_U8)
               : srcWidth == 2 ? (isSigned ? TENZZA_DTYPE_I16 : TENZZA_DTYPE_U16)
               : srcWidth == 4 ? (isSigned ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_U32)
               : (isSigned ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_U64);
    if (column->bits.ptr) {
        view.has_nulls = 1;
        view.d_valid_bits = static_cast<uint64_t *>(column->bits.ptr);
    }

    {
        auto &store = fixedStore();
        std::lock_guard lock(store.mutex);
        column->lastUsed = m8::nextStoreLruTick();
        if (uint64_t ep = m8::activeQueryEpoch()) column->lastQueryEpoch = ep;
        const FixedKey fk{key.table_hash, totalRows, key.col_idx};
        if (auto prev = store.columns.find(fk); prev != store.columns.end() && prev->second) {
            column->userPinned = prev->second->userPinned;
            column->guardPinCount = prev->second->guardPinCount;
            column->syncPinnedFlag();
        }
        store.columns[fk] = std::move(column);
    }
    noteCompressedSegsLoaded(compSegsDelta, reportedLayout);
    return 0;
} catch (...) {
    return allocation;
}

std::shared_ptr<void> pinFixedComp(const TenzzaColumnView &view, FixedCompView &out) {
    if (view.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) return {};
    std::shared_ptr<FixedColumn> colPtr;
    {
        auto &store = fixedStore();
        std::lock_guard lock(store.mutex);
        auto it = store.columns.find({view.store_table_hash, view.store_table_rows, view.store_col_idx});
        if (it == store.columns.end() || !it->second->isComp) return {};
        colPtr = it->second;
        colPtr->lastUsed = m8::nextStoreLruTick();
        if (uint64_t ep = m8::activeQueryEpoch()) colPtr->lastQueryEpoch = ep;
    }
    out.packed = static_cast<const uint32_t *>(colPtr->data.ptr);
    out.validBits = colPtr->view.d_valid_bits;
    out.baseVal = colPtr->compBase;
    out.rowCount = colPtr->view.row_count;
    out.bitWidth = colPtr->compBw;
    out.srcWidth = static_cast<uint8_t>(colPtr->storedWidth);
    out.isSigned = colPtr->compIsSigned;
    out.hasNulls = colPtr->view.has_nulls;
    m8::retainForPendingWork(colPtr);
    return colPtr;
}

std::shared_ptr<void> pinFixedByKey(uint64_t tableHash, uint64_t rows, uint32_t colIdx,
                                    TenzzaColumnView &viewOut) {
    std::shared_ptr<FixedColumn> colPtr;
    bool needFlat = false;
    {
        auto &store = fixedStore();
        std::lock_guard lock(store.mutex);
        auto it = store.columns.find({tableHash, rows, colIdx});
        if (it == store.columns.end()) return {};
        colPtr = it->second;
        colPtr->lastUsed = m8::nextStoreLruTick();
        if (uint64_t ep = m8::activeQueryEpoch()) colPtr->lastQueryEpoch = ep;
        viewOut = colPtr->view;
        needFlat = colPtr->isComp && colPtr->view.row_count > 0;
        if (needFlat && colPtr->lazyFlat) {
            auto lf = colPtr->lazyFlat;
            viewOut.d_data = lf->ptr;
            m8::retainForPendingWork(colPtr);
            m8::retainForPendingWork(lf);
            return lf;
        }
    }
    if (needFlat) {
        auto lf = ensureLazyFlat(colPtr);
        if (!lf) return {};
        viewOut.d_data = lf->ptr;
        m8::retainForPendingWork(colPtr);
        m8::retainForPendingWork(lf);
        return lf;
    }
    m8::retainForPendingWork(colPtr);
    return colPtr;
}

std::shared_ptr<void> pinFixed(TenzzaColumnView &view) {
    auto &store = fixedStore();
    const auto type = view.dtype;
    const size_t dstW = (type == TENZZA_DTYPE_I8 || type == TENZZA_DTYPE_U8 || type == TENZZA_DTYPE_BOOL) ? 1u
                      : (type == TENZZA_DTYPE_I16 || type == TENZZA_DTYPE_U16) ? 2u
                      : (type == TENZZA_DTYPE_I32 || type == TENZZA_DTYPE_U32 || type == TENZZA_DTYPE_F32) ? 4u
                      : (type == TENZZA_DTYPE_I64 || type == TENZZA_DTYPE_U64 || type == TENZZA_DTYPE_F64) ? 8u
                      : (type == TENZZA_DTYPE_I128) ? 16u : 0u;
    std::shared_ptr<FixedColumn> colPtr;
    std::shared_ptr<StoreBuf> cachedPin;
    int32_t srcW = 0;
    bool isComp = false;
    {
        std::lock_guard lock(store.mutex);
        auto it = store.columns.find({view.store_table_hash, view.store_table_rows, view.store_col_idx});
        if (it == store.columns.end()) return {};
        colPtr = it->second;
        colPtr->lastUsed = m8::nextStoreLruTick();
        if (uint64_t ep = m8::activeQueryEpoch()) colPtr->lastQueryEpoch = ep;
        srcW = colPtr->storedWidth;
        isComp = colPtr->isComp;
        view = colPtr->view;
        view.dtype = type;
        if (colPtr->view.row_count == 0) {
            m8::retainForPendingWork(colPtr);
            return colPtr;
        }
        if (!isComp) {
            if (dstW == 0 || int32_t(dstW) == srcW) {
                m8::retainForPendingWork(colPtr);
                return colPtr;
            }
            auto wit = colPtr->widened.find(type);
            if (wit != colPtr->widened.end()) {
                cachedPin = wit->second;
                view.d_data = cachedPin->ptr;
            }
        } else if (dstW == 0 || int32_t(dstW) == srcW) {
            if (colPtr->lazyFlat) {
                cachedPin = colPtr->lazyFlat;
                view.d_data = cachedPin->ptr;
            }
        } else {
            auto wit = colPtr->widened.find(type);
            if (wit != colPtr->widened.end()) {
                cachedPin = wit->second;
                view.d_data = cachedPin->ptr;
            }
        }
    }
    if (cachedPin) {
        m8::retainForPendingWork(colPtr);
        m8::retainForPendingWork(cachedPin);
        return cachedPin;
    }

    // Compressed same-width flat unpack on Metal 4 GPU into Tier-1.5 lazyFlat soft cache.
    if (isComp && (dstW == 0 || int32_t(dstW) == srcW)) {
        auto lf = ensureLazyFlat(colPtr);
        if (!lf) return {};
        view.d_data = lf->ptr;
        m8::retainForPendingWork(colPtr);
        m8::retainForPendingWork(lf);
        return lf;
    }

    // Allocate widened buffer outside store.mutex to avoid lock recursion via allocStore().
    auto buf = std::make_shared<StoreBuf>();
    const size_t n = size_t(colPtr->view.row_count);
    const size_t nbytes = n * dstW;
    if (m8::allocStore(nbytes, &buf->ptr) || !buf->ptr) return {};
    buf->bytes = nbytes;
    const bool isUnsigned = (type >= TENZZA_DTYPE_U8 && type <= TENZZA_DTYPE_U64) ||
                            type == TENZZA_DTYPE_BOOL;

    if (isComp) {
        // Direct 1-pass GPU unpack + widen straight from FOR+BP (skips lazyFlat completely!).
        if (!gpuUnpackFixedCompToBuf(*colPtr, static_cast<uint32_t>(dstW), !isUnsigned, buf->ptr)) {
            return {};
        }
    } else {
        const auto *sp = static_cast<const uint8_t *>(colPtr->view.d_data);
        auto *dp = static_cast<uint8_t *>(buf->ptr);
        for (size_t r = 0; r < n; ++r) {
            int64_t sv = 0;
            uint64_t uv = 0;
            if (srcW == 1) {
                sv = reinterpret_cast<const int8_t *>(sp)[r];
                uv = sp[r];
            } else if (srcW == 2) {
                int16_t s16 = 0; uint16_t u16 = 0;
                std::memcpy(&s16, sp + r * 2u, 2u);
                std::memcpy(&u16, sp + r * 2u, 2u);
                sv = s16; uv = u16;
            } else if (srcW == 4) {
                int32_t s32 = 0; uint32_t u32 = 0;
                std::memcpy(&s32, sp + r * 4u, 4u);
                std::memcpy(&u32, sp + r * 4u, 4u);
                sv = s32; uv = u32;
            } else if (srcW == 8) {
                std::memcpy(&sv, sp + r * 8u, 8u);
                std::memcpy(&uv, sp + r * 8u, 8u);
            }
            if (dstW == 1) {
                dp[r] = isUnsigned ? uint8_t(uv) : uint8_t(int8_t(sv));
            } else if (dstW == 2) {
                uint16_t v = isUnsigned ? uint16_t(uv) : uint16_t(int16_t(sv));
                std::memcpy(dp + r * 2u, &v, 2u);
            } else if (dstW == 4) {
                uint32_t v = isUnsigned ? uint32_t(uv) : uint32_t(int32_t(sv));
                std::memcpy(dp + r * 4u, &v, 4u);
            } else if (dstW == 8) {
                uint64_t v = isUnsigned ? uv : uint64_t(sv);
                std::memcpy(dp + r * 8u, &v, 8u);
            } else if (dstW == 16) {
                __int128 v = isUnsigned ? __int128(uv) : __int128(sv);
                std::memcpy(dp + r * 16u, &v, 16u);
            }
        }
    }

    std::shared_ptr<StoreBuf> chosen;
    {
        std::lock_guard lock(store.mutex);
        auto [wit, inserted] = colPtr->widened.try_emplace(type, std::move(buf));
        chosen = wit->second;
    }
    view.d_data = chosen->ptr;
    m8::retainForPendingWork(colPtr);
    m8::retainForPendingWork(chosen);
    return chosen;
}

uint64_t fixedSoftCacheReclaim(uint64_t bytesNeeded) {
    if (!bytesNeeded) return 0;
    if (m8::hasPendingWork() || m8::deferredFreeBytes() > 0) m8::flush();
    std::vector<std::shared_ptr<StoreBuf>> victims;
    uint64_t freed = 0;
    {
        auto &store = fixedStore();
        std::lock_guard lock(store.mutex);
        struct Candidate {
            uint64_t lastUsed;
            FixedKey key;
            int32_t type; // -1 = lazyFlat, >= 0 = widened[type]
            uint64_t bytes;
        };
        std::vector<Candidate> cands;
        for (const auto &kv : store.columns) {
            if (kv.second->lazyFlat && kv.second->lazyFlat.use_count() == 1) {
                cands.push_back({kv.second->lastUsed, kv.first, -1, kv.second->lazyFlat->bytes});
            }
            for (const auto &w : kv.second->widened) {
                if (w.second && w.second.use_count() == 1) {
                    cands.push_back({kv.second->lastUsed, kv.first, w.first, w.second->bytes});
                }
            }
        }
        std::sort(cands.begin(), cands.end(),
                  [](const Candidate &a, const Candidate &b) { return a.lastUsed < b.lastUsed; });
        for (const auto &c : cands) {
            auto it = store.columns.find(c.key);
            if (it == store.columns.end()) continue;
            if (c.type < 0) {
                if (it->second->lazyFlat && it->second->lazyFlat.use_count() == 1) {
                    freed += it->second->lazyFlat->bytes;
                    victims.push_back(std::move(it->second->lazyFlat));
                }
            } else {
                auto wit = it->second->widened.find(c.type);
                if (wit != it->second->widened.end() && wit->second && wit->second.use_count() == 1) {
                    freed += wit->second->bytes;
                    victims.push_back(std::move(wit->second));
                    it->second->widened.erase(wit);
                }
            }
            if (freed >= bytesNeeded) break;
        }
    }
    victims.clear();
    return freed;
}

uint64_t fixedEvictUnpinned(uint64_t bytesNeeded) {
    if (!bytesNeeded) return 0;
    if (m8::hasPendingWork() || m8::deferredFreeBytes() > 0) m8::flush();
    std::vector<std::shared_ptr<FixedColumn>> victims;
    uint64_t freed = 0;
    uint64_t evictedCols = 0;
    const uint64_t curEp = m8::activeQueryEpoch();
    {
        auto &store = fixedStore();
        std::lock_guard lock(store.mutex);
        std::vector<std::pair<uint64_t, FixedKey>> cands;
        for (const auto &kv : store.columns) {
            if (!kv.second->pinned && kv.second.use_count() == 1 &&
                (curEp == 0 || kv.second->lastQueryEpoch != curEp)) {
                cands.push_back({kv.second->lastUsed, kv.first});
            }
        }
        std::sort(cands.begin(), cands.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
        for (const auto &c : cands) {
            auto it = store.columns.find(c.second);
            if (it == store.columns.end()) continue;
            if (it->second->pinned || it->second.use_count() > 1) continue;
            uint64_t colBytes = it->second->bytes;
            if (it->second->lazyFlat) colBytes += it->second->lazyFlat->bytes;
            for (const auto &w : it->second->widened) {
                if (w.second) colBytes += w.second->bytes;
            }
            freed += colBytes;
            ++evictedCols;
            victims.push_back(std::move(it->second));
            store.columns.erase(it);
            if (freed >= bytesNeeded) break;
        }
    }
    victims.clear();
    if (evictedCols) gFixedEvictionCount.fetch_add(evictedCols, std::memory_order_relaxed);
    return freed;
}

uint64_t pinnedStoreBytes() {
    uint64_t bytes = 0;
    {
        auto &store = fixedStore();
        std::lock_guard lock(store.mutex);
        for (const auto &kv : store.columns) {
            if (kv.second->pinned) bytes += kv.second->bytes;
        }
    }
    return bytes + m8::varcharPinnedBytes();
}

const TenzzaColumnStoreAPI *residentStore() {
    static const auto api = [] {
        TenzzaColumnStoreAPI result{};
        result.upload_fixed = uploadFixed;
        result.upload_fixed_comp = m8::uploadFixedComp;
        result.upload_tzdb_fixed_col = m8::uploadTzdbFixedCol;
        result.upload_tzdb_fixed_stream = m8::uploadTzdbFixedStream;
        result.upload_tzdb_varchar_col = m8::uploadTzdbVarcharCol;
        result.upload_tzdb_varchar_stream = m8::uploadTzdbVarcharStream;
        result.upload_varchar_flat = m8::uploadVarcharFlat;
        result.upload_varchar_comp = [](TenzzaColKey, const TenzzaVarcharCompUpload *) -> int {
            return unsupported;
        };
        result.has_col = [](TenzzaColKey key) -> int32_t {
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                if (auto it = store.columns.find({key.table_hash, key.row_count, key.col_idx});
                    it != store.columns.end()) {
                    it->second->lastUsed = m8::nextStoreLruTick();
                    if (uint64_t ep = m8::activeQueryEpoch()) it->second->lastQueryEpoch = ep;
                    return it->second->reportedLayout;
                }
            }
            return m8::varcharHasCol(key);
        };
        result.clear_all = [] {
            if (m8::hasPendingWork() || m8::deferredFreeBytes() > 0) m8::flush();
            std::vector<std::shared_ptr<FixedColumn>> dropped;
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                for (auto &kv : store.columns) dropped.push_back(std::move(kv.second));
                store.columns.clear();
            }
            dropped.clear();
            m8::varcharClearAll();
            tenzza_pool_trim(0);
            m8::commitResidencyIfNeeded();
        };
        result.resident_bytes = [] {
            uint64_t bytes = 0;
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                for (const auto &entry : store.columns) bytes += entry.second->bytes;
            }
            return bytes + m8::varcharResidentBytes();
        };
        result.dict_builder_create = m8::dictBuilderCreate;
        result.dict_builder_push_dict_seg = m8::dictBuilderPushDictSeg;
        result.dict_builder_push_fsst_seg = m8::dictBuilderPushFsstSeg;
        result.dict_builder_push_flat_rows = m8::dictBuilderPushFlatRows;
        result.dict_builder_mark_nulls = m8::dictBuilderMarkNulls;
        result.dict_builder_finish = m8::dictBuilderFinish;
        result.dict_builder_destroy = m8::dictBuilderDestroy;
        result.upload_varchar_native_comp = m8::uploadVarcharNativeComp;
        result.invalidate_table = [](uint64_t hash, uint64_t *freed) {
            if (m8::hasPendingWork() || m8::deferredFreeBytes() > 0) m8::flush();
            uint64_t bytes = 0;
            std::vector<std::shared_ptr<FixedColumn>> dropped;
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                for (auto it = store.columns.begin(); it != store.columns.end(); ) {
                    if (std::get<0>(it->first) == hash) {
                        bytes += it->second->bytes;
                        dropped.push_back(std::move(it->second));
                        it = store.columns.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            dropped.clear();
            bytes += m8::varcharInvalidateTable(hash);
            if (bytes) m8::commitResidencyIfNeeded();
            if (freed) *freed = bytes;
            return 0;
        };
        m8::registerSoftCacheReclaimer(+[](uint64_t need) -> uint64_t {
            uint64_t freed = m8::fixedSoftCacheReclaim(need);
            if (freed < need) freed += m8::varcharSoftCacheReclaim(need - freed);
            return freed;
        });
        m8::registerStoreEvictor(+[](uint64_t need) -> uint64_t {
            uint64_t freed = m8::fixedEvictUnpinned(need);
            if (freed < need) freed += m8::varcharEvictUnpinned(need - freed);
            return freed;
        });
        result.evict_to_free = [](uint64_t targetBytes, uint64_t *freed) -> int32_t {
            uint64_t f = 0;
            if (targetBytes) {
                f += m8::fixedSoftCacheReclaim(targetBytes);
                if (f < targetBytes) f += m8::varcharSoftCacheReclaim(targetBytes - f);
                if (f < targetBytes) {
                    uint64_t baseFreed = m8::fixedEvictUnpinned(targetBytes - f);
                    if (f + baseFreed < targetBytes) {
                        baseFreed += m8::varcharEvictUnpinned(targetBytes - (f + baseFreed));
                    }
                    if (baseFreed > 0) m8::recordStoreEvictionReclaim(baseFreed);
                    f += baseFreed;
                }
                tenzza_pool_trim(0);
                m8::commitResidencyIfNeeded();
            }
            if (freed) *freed = f;
            return 0;
        };
        result.set_table_pinned = [](uint64_t hash, const uint32_t *colIds, uint32_t numCols,
                                     int32_t pinned, uint64_t *pinnedOut) -> int {
            uint64_t matched = 0u;
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                for (auto &entry : store.columns) {
                    if (std::get<0>(entry.first) != hash) continue;
                    if (numCols && colIds) {
                        bool match = false;
                        for (uint32_t i = 0; i < numCols; ++i)
                            if (colIds[i] == std::get<2>(entry.first)) { match = true; break; }
                        if (!match) continue;
                    }
                    ++matched;
                    if (pinned == 2) {
                        if (entry.second->guardPinCount < std::numeric_limits<uint32_t>::max()) {
                            ++entry.second->guardPinCount;
                        }
                        entry.second->lastUsed = m8::nextStoreLruTick();
                    } else if (pinned == -2) {
                        if (entry.second->guardPinCount > 0u) --entry.second->guardPinCount;
                    } else {
                        entry.second->userPinned = (pinned != 0);
                        if (pinned != 0) entry.second->lastUsed = m8::nextStoreLruTick();
                    }
                    entry.second->syncPinnedFlag();
                }
            }
            matched += m8::varcharSetTablePinned(hash, colIds, numCols, pinned);
            if (pinnedOut) *pinnedOut = m8::pinnedStoreBytes();
            return (pinned == 2) ? (matched > 0u ? 1 : 0) : 0;
        };
        result.pinned_bytes = []() -> uint64_t {
            return m8::pinnedStoreBytes();
        };
        result.get_storage_stats = [](TenzzaStorageStats *out) {
            if (!out) return invalid;
            *out = {};
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                for (const auto &entry : store.columns) out->resident_bytes += entry.second->bytes;
            }
            out->resident_bytes += m8::varcharResidentBytes();
            out->eviction_count = gFixedEvictionCount.load(std::memory_order_relaxed) +
                                  m8::varcharEvictionCount();
            out->compressed_segs_loaded = gCompressedSegsLoaded.load(std::memory_order_relaxed);
            out->last_col_layout = gLastColLayout.load(std::memory_order_relaxed);
            return 0;
        };
        result.warmup_runtime = []() -> int { return tenzza_warmup_runtime(); };
        result.gpu_decompress_batch = tenzza_codec_decompress_batch;
        result.arena_pool_stats = tenzza_storage_arena_pool_stats;
        return result;
    }();
    return &api;
}

} // namespace m8
