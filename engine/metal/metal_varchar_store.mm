#include "metal_varchar_store.hpp"
#include "metal_column_store.hpp"
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "common/storage_views/vn_dict_view.hpp"
#include <atomic>
#include "tenzza_primitives_api.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace m8 {

VarcharBuf::~VarcharBuf() {
    if (ptr) tenzza_device_free(ptr, 0);
}

VarcharEntry::~VarcharEntry() {
    softCache.reset();
    if (dData) tenzza_device_free(dData, 0);
    if (dOffs) tenzza_device_free(dOffs, 0);
    if (dLens) tenzza_device_free(dLens, 0);
    if (dCodes) tenzza_device_free(dCodes, 0);
    if (dValidBits) tenzza_device_free(dValidBits, 0);
    if (dPackedCodes) tenzza_device_free(dPackedCodes, 0);
    if (dLdSegs) tenzza_device_free(dLdSegs, 0);
    if (dLdPacked) tenzza_device_free(dLdPacked, 0);
    if (dLdValidSrc) tenzza_device_free(dLdValidSrc, 0);
    if (dFsstSegs) tenzza_device_free(dFsstSegs, 0);
    if (dFsstCBytes) tenzza_device_free(dFsstCBytes, 0);
    if (dFsstRowCOff) tenzza_device_free(dFsstRowCOff, 0);
    if (dFsstRowCLen) tenzza_device_free(dFsstRowCLen, 0);
    if (dFsstSymTables) tenzza_device_free(dFsstSymTables, 0);
    if (dFsstSymLens) tenzza_device_free(dFsstSymLens, 0);
}

namespace {

using StoreKey = std::tuple<uint64_t, uint64_t, uint32_t>;

struct VarcharPinState {
    bool userPinned = false;
    uint32_t guardPinCount = 0u;
    bool isPinned() const noexcept { return userPinned || (guardPinCount > 0u); }
};

struct VarcharStore {
    std::mutex mutex;
    uint64_t lruClock = 0;
    std::map<StoreKey, std::shared_ptr<VarcharEntry>> columns;
    std::map<StoreKey, VarcharPinState> pinStates;
};

VarcharStore &store() {
    static VarcharStore instance;
    return instance;
}

void installVarcharLocked(VarcharStore &st, const StoreKey &sk, std::shared_ptr<VarcharEntry> entry) {
    entry->lastUsed = m8::nextStoreLruTick();
    if (uint64_t ep = m8::activeQueryEpoch()) entry->lastQueryEpoch = ep;
    if (auto pit = st.pinStates.find(sk); pit != st.pinStates.end()) {
        entry->pinned = pit->second.isPinned();
    } else if (auto prev = st.columns.find(sk); prev != st.columns.end() && prev->second && prev->second->pinned) {
        VarcharPinState ps;
        ps.userPinned = true;
        st.pinStates[sk] = ps;
        entry->pinned = true;
    }
    st.columns[sk] = std::move(entry);
}

constexpr uint32_t kMaxDictCard = 65536u;
constexpr uint32_t kNullCode = 0xffffffffu;

inline uint64_t fnv1a64(const uint8_t *data, uint32_t len) {
    uint64_t h = 14695981039346656037ull;
    for (uint32_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct DictBuilder {
    TenzzaColKey key{};
    uint64_t totalRows = 0;
    std::mutex mu;
    bool flatMode = false;
    bool failed = false;
    bool hasNulls = false;
    std::vector<uint8_t> isNull; // 1 bit per row

    // Dictionary mode state (code 0 is always "")
    std::vector<uint8_t> dictBytes;
    std::vector<uint32_t> dictOffs; // size == dictCard + 1
    std::vector<uint32_t> htSlots;  // open-addressing slots storing code + 1 (0 = empty)
    std::vector<uint32_t> rowCodes; // size == totalRows (0 = "", kNullCode = NULL)

    // Flat mode fallback state (activated when unique strings > kMaxDictCard)
    std::vector<uint8_t> flatPool;
    std::vector<uint32_t> flatRowOff;
    std::vector<uint32_t> flatRowLen;

    DictBuilder(TenzzaColKey k, uint64_t rows)
        : key(k), totalRows(rows), isNull((rows + 7ull) / 8ull, 0u), rowCodes(size_t(rows), 0u) {
        dictOffs.reserve(1024);
        dictOffs.push_back(0u);
        dictOffs.push_back(0u); // entry 0 = ""
        htSlots.assign(2048u, 0u);
        insertHt(0u, fnv1a64(nullptr, 0u));
    }

    uint32_t dictCard() const { return uint32_t(dictOffs.size() - 1u); }

    void rehash(size_t newCap) {
        std::vector<uint32_t> next(newCap, 0u);
        size_t mask = newCap - 1u;
        uint32_t card = dictCard();
        for (uint32_t code = 0; code < card; ++code) {
            uint32_t off = dictOffs[code];
            uint32_t len = dictOffs[code + 1u] - off;
            size_t slot = size_t(fnv1a64(len ? dictBytes.data() + off : nullptr, len)) & mask;
            while (next[slot]) slot = (slot + 1u) & mask;
            next[slot] = code + 1u;
        }
        htSlots.swap(next);
    }

    void insertHt(uint32_t code, uint64_t h) {
        size_t mask = htSlots.size() - 1u;
        size_t slot = size_t(h) & mask;
        while (htSlots[slot]) slot = (slot + 1u) & mask;
        htSlots[slot] = code + 1u;
    }

    void switchToFlat() {
        if (flatMode) return;
        flatMode = true;
        flatPool.swap(dictBytes);
        flatRowOff.assign(size_t(totalRows), 0u);
        flatRowLen.assign(size_t(totalRows), 0u);
        for (size_t r = 0; r < totalRows; ++r) {
            uint32_t c = rowCodes[r];
            if (c != 0u && c != kNullCode) {
                uint32_t off = dictOffs[c];
                flatRowOff[r] = off;
                flatRowLen[r] = dictOffs[c + 1u] - off;
            }
        }
        std::vector<uint32_t>().swap(rowCodes);
        std::vector<uint32_t>().swap(dictOffs);
        std::vector<uint32_t>().swap(htSlots);
    }

    uint32_t intern(const uint8_t *ptr, uint32_t len) {
        if (!len) return 0u;
        uint64_t h = fnv1a64(ptr, len);
        size_t mask = htSlots.size() - 1u;
        size_t slot = size_t(h) & mask;
        while (uint32_t ent = htSlots[slot]) {
            uint32_t code = ent - 1u;
            uint32_t off = dictOffs[code];
            uint32_t elen = dictOffs[code + 1u] - off;
            if (elen == len && std::memcmp(dictBytes.data() + off, ptr, len) == 0) return code;
            slot = (slot + 1u) & mask;
        }
        uint32_t card = dictCard();
        if (card >= kMaxDictCard || dictBytes.size() + len > 0x7fffffffu) {
            switchToFlat();
            return kNullCode;
        }
        if ((card + 1u) * 2u >= htSlots.size()) {
            rehash(htSlots.size() * 2u);
        }
        dictBytes.insert(dictBytes.end(), ptr, ptr + len);
        dictOffs.push_back(uint32_t(dictBytes.size()));
        insertHt(card, h);
        return card;
    }

    void pushRowLocked(uint32_t absRow, const uint8_t *ptr, uint32_t len) {
        if (absRow >= totalRows) { failed = true; return; }
        if (!flatMode) {
            uint32_t code = intern(ptr, len);
            if (!flatMode) {
                rowCodes[absRow] = code;
                return;
            }
        }
        if (len) {
            if (flatPool.size() + len > 0xEFFFFFFFull) { failed = true; return; }
            uint32_t off = uint32_t(flatPool.size());
            flatPool.insert(flatPool.end(), ptr, ptr + len);
            flatRowOff[absRow] = off;
            flatRowLen[absRow] = len;
        }
    }

    void markNullLocked(uint32_t absRow) {
        if (absRow >= totalRows) { failed = true; return; }
        hasNulls = true;
        isNull[absRow >> 3] |= uint8_t(1u << (absRow & 7u));
        if (!flatMode) {
            rowCodes[absRow] = kNullCode;
        } else {
            flatRowLen[absRow] = 0u;
        }
    }
};

template<class T>
bool allocAndCopy(T *&dst, size_t count, const void *src, size_t copyBytes, size_t &accumBytes) {
    size_t allocBytes = std::max<size_t>(16u, count * sizeof(T));
    void *raw = nullptr;
    if (m8::allocStore(allocBytes, &raw) || !raw) return false;
    if (src && copyBytes) std::memcpy(raw, src, copyBytes);
    dst = static_cast<T *>(raw);
    accumBytes += allocBytes;
    return true;
}

} // namespace

static std::atomic<uint64_t> gVarcharEvictionCount{0};

uint64_t varcharEvictionCount() {
    return gVarcharEvictionCount.load(std::memory_order_relaxed);
}

namespace {

struct VnCodeBpParamsHost {
    uint32_t rows;
    uint32_t bitWidth;
    uint32_t nullCode;
    uint32_t packedNullVal;
};

struct VnFsstRowParamsHost {
    uint32_t totalRows;
    uint32_t numSegs;
    uint32_t hasValid;
    uint32_t pad;
};

struct VnLocalDictMapParamsHost {
    uint32_t totalRows;
    uint32_t numSegs;
    uint32_t hasInMask;
    uint32_t intersect;
    uint32_t countOnly;
    uint32_t pad;
};

std::shared_ptr<VarcharSoftCache> buildVarcharSoftCache(const VarcharEntry &entry) {
    auto sc = std::make_shared<VarcharSoftCache>();
    const uint64_t rows = entry.totalRows;
    if (entry.mode == VarcharMode::DictPacked) {
        if (rows > 0u) {
            const size_t cbytes = size_t(rows) * sizeof(uint32_t);
            if (m8::allocStore(cbytes, &sc->lazyCodes.ptr) || !sc->lazyCodes.ptr) return {};
            sc->lazyCodes.bytes = cbytes;
            VnCodeBpParamsHost bp{uint32_t(rows), entry.codeBitWidth, 0xFFFFFFFFu, 0xFFFFFFFFu};
            const void *packedPtr = entry.dPackedCodes ? static_cast<const void *>(entry.dPackedCodes) : sc->lazyCodes.ptr;
            if (!m8::dispatch("vnative_unpack_codes_bp", rows, {packedPtr, sc->lazyCodes.ptr},
                              &bp, sizeof(bp)) || !m8::flush()) {
                return {};
            }
        }
        return sc;
    }

    if (entry.mode == VarcharMode::NativeFsst) {
        const size_t offsBytes = (size_t(rows) + 1u) * sizeof(uint32_t);
        const size_t lensBytes = std::max<size_t>(16u, size_t(rows) * sizeof(uint32_t));
        if (m8::allocStore(offsBytes, &sc->lazyOffs.ptr) || !sc->lazyOffs.ptr) return {};
        sc->lazyOffs.bytes = offsBytes;
        if (m8::allocStore(lensBytes, &sc->lazyLens.ptr) || !sc->lazyLens.ptr) return {};
        sc->lazyLens.bytes = lensBytes;
        if (rows == 0u) {
            static_cast<uint32_t *>(sc->lazyOffs.ptr)[0] = 0u;
            sc->flatByteCount = 0u;
            sc->flatHasNulls = entry.hasNulls;
            return sc;
        }
        void *dMaxLen = nullptr;
        if (tenzza_device_alloc(16u, &dMaxLen, 0) != 0 || !dMaxLen) return {};
        *static_cast<uint32_t *>(dMaxLen) = 0u;
        VnFsstRowParamsHost rp{uint32_t(rows), entry.numFsstSegs, entry.dValidBits ? 1u : 0u, 0u};
        const void *validPtr = entry.dValidBits ? static_cast<const void *>(entry.dValidBits) : sc->lazyLens.ptr;
        bool ok = m8::dispatch("vn_fsst_measure_rows", rows,
                               {entry.dFsstSegs, entry.dFsstCBytes, entry.dFsstRowCOff,
                                entry.dFsstRowCLen, entry.dFsstSymLens, validPtr,
                                sc->lazyLens.ptr, dMaxLen},
                               &rp, sizeof(rp)) && m8::flush();
        tenzza_device_free(dMaxLen, 0);
        if (!ok) return {};
        const auto *lens = static_cast<const uint32_t *>(sc->lazyLens.ptr);
        auto *offs = static_cast<uint32_t *>(sc->lazyOffs.ptr);
        uint64_t acc = 0u;
        for (uint64_t r = 0; r < rows; ++r) {
            offs[r] = uint32_t(acc);
            acc += lens[r];
        }
        offs[rows] = uint32_t(acc);
        if (acc > 0xEFFFFFFFull) return {};
        sc->flatByteCount = acc;
        sc->flatHasNulls = entry.hasNulls;
        const size_t dataBytes = std::max<size_t>(16u, size_t(acc));
        if (m8::allocStore(dataBytes, &sc->lazyData.ptr) || !sc->lazyData.ptr) return {};
        sc->lazyData.bytes = dataBytes;
        if (acc > 0u) {
            if (!m8::dispatch("vn_fsst_decode_rows", rows,
                              {entry.dFsstSegs, entry.dFsstCBytes, entry.dFsstRowCOff,
                               entry.dFsstRowCLen, entry.dFsstSymTables, entry.dFsstSymLens,
                               sc->lazyOffs.ptr, sc->lazyLens.ptr, sc->lazyData.ptr},
                              &rp, sizeof(rp)) || !m8::flush()) {
                return {};
            }
        }
        return sc;
    }

    if (entry.mode == VarcharMode::NativeLocalDict) {
        const size_t offsBytes = (size_t(rows) + 1u) * sizeof(uint32_t);
        const size_t lensBytes = std::max<size_t>(16u, size_t(rows) * sizeof(uint32_t));
        if (m8::allocStore(offsBytes, &sc->lazyOffs.ptr) || !sc->lazyOffs.ptr) return {};
        sc->lazyOffs.bytes = offsBytes;
        if (m8::allocStore(lensBytes, &sc->lazyLens.ptr) || !sc->lazyLens.ptr) return {};
        sc->lazyLens.bytes = lensBytes;
        if (rows == 0u) {
            static_cast<uint32_t *>(sc->lazyOffs.ptr)[0] = 0u;
            sc->flatByteCount = 0u;
            sc->flatHasNulls = entry.hasNulls;
            return sc;
        }
        void *dGlobalCodes = nullptr;
        if (tenzza_device_alloc(size_t(rows) * sizeof(uint32_t), &dGlobalCodes, 0) != 0 || !dGlobalCodes) {
            return {};
        }
        VnLocalDictMapParamsHost lp{uint32_t(rows), entry.numLdSegs, 0u, 0u, 0u, 0u};
        bool ok = m8::dispatch("vn_local_dict_mat_lens", rows,
                               {entry.dLdSegs, entry.dLdPacked, entry.dLdValidSrc,
                                entry.dLens, sc->lazyLens.ptr, dGlobalCodes},
                               &lp, sizeof(lp)) && m8::flush();
        if (!ok) {
            tenzza_device_free(dGlobalCodes, 0);
            return {};
        }
        if (entry.hasNulls) {
            const size_t vWords = size_t((rows + 63ull) >> 6);
            if (m8::allocStore(vWords * 8u, &sc->lazyValid.ptr) || !sc->lazyValid.ptr) {
                tenzza_device_free(dGlobalCodes, 0);
                return {};
            }
            sc->lazyValid.bytes = vWords * 8u;
            uint32_t nRows = uint32_t(rows);
            if (!m8::dispatch("vn_local_dict_mat_valid", vWords, {dGlobalCodes, sc->lazyValid.ptr},
                              &nRows, sizeof(nRows))) {
                tenzza_device_free(dGlobalCodes, 0);
                return {};
            }
        }
        const auto *lens = static_cast<const uint32_t *>(sc->lazyLens.ptr);
        auto *offs = static_cast<uint32_t *>(sc->lazyOffs.ptr);
        uint64_t acc = 0u;
        for (uint64_t r = 0; r < rows; ++r) {
            offs[r] = uint32_t(acc);
            acc += lens[r];
        }
        offs[rows] = uint32_t(acc);
        if (acc > 0xEFFFFFFFull) {
            tenzza_device_free(dGlobalCodes, 0);
            return {};
        }
        sc->flatByteCount = acc;
        sc->flatHasNulls = entry.hasNulls;
        const size_t dataBytes = std::max<size_t>(16u, size_t(acc));
        if (m8::allocStore(dataBytes, &sc->lazyData.ptr) || !sc->lazyData.ptr) {
            tenzza_device_free(dGlobalCodes, 0);
            return {};
        }
        sc->lazyData.bytes = dataBytes;
        if (acc > 0u) {
            uint32_t nRows = uint32_t(rows);
            if (!m8::dispatch("vn_local_dict_mat_bytes", rows,
                              {dGlobalCodes, entry.dData, entry.dOffs, entry.dLens,
                               sc->lazyOffs.ptr, sc->lazyData.ptr},
                              &nRows, sizeof(nRows))) {
                tenzza_device_free(dGlobalCodes, 0);
                return {};
            }
        }
        bool flushed = m8::flush();
        tenzza_device_free(dGlobalCodes, 0);
        if (!flushed) return {};
        return sc;
    }
    return sc;
}

} // namespace

uint64_t varcharSoftCacheReclaim(uint64_t bytesNeeded) {
    if (!bytesNeeded) return 0;
    if (m8::hasPendingWork() || m8::deferredFreeBytes() > 0) m8::flush();
    std::vector<std::shared_ptr<VarcharSoftCache>> victims;
    uint64_t freed = 0;
    {
        auto &st = store();
        std::lock_guard lock(st.mutex);
        std::vector<std::pair<uint64_t, StoreKey>> cands;
        for (const auto &kv : st.columns) {
            if (kv.second->softCache && kv.second->softCache.use_count() == 1) {
                cands.push_back({kv.second->lastUsed, kv.first});
            }
        }
        std::sort(cands.begin(), cands.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
        for (const auto &c : cands) {
            auto it = st.columns.find(c.second);
            if (it == st.columns.end()) continue;
            if (it->second->softCache && it->second->softCache.use_count() == 1) {
                freed += it->second->softCache->totalBytes();
                victims.push_back(std::move(it->second->softCache));
                if (freed >= bytesNeeded) break;
            }
        }
    }
    victims.clear();
    return freed;
}

std::shared_ptr<VarcharEntry> pinVarcharRaw(uint64_t tableHash, uint64_t rows, uint32_t colIdx) {
    std::shared_ptr<VarcharEntry> entry;
    {
        auto &st = store();
        std::lock_guard lock(st.mutex);
        auto it = st.columns.find({tableHash, rows, colIdx});
        if (it == st.columns.end()) return nullptr;
        it->second->lastUsed = m8::nextStoreLruTick();
        if (uint64_t ep = m8::activeQueryEpoch()) it->second->lastQueryEpoch = ep;
        entry = it->second;
    }
    m8::retainForPendingWork(entry);
    return entry;
}

void installVarcharEntry(TenzzaColKey key, std::shared_ptr<VarcharEntry> entry, uint64_t compSegsDelta) {
    const int32_t layout = entry->reportedLayout;
    {
        auto &st = store();
        std::lock_guard lock(st.mutex);
        installVarcharLocked(st, {key.table_hash, key.row_count, key.col_idx}, std::move(entry));
    }
    m8::noteCompressedSegsLoaded(compSegsDelta, layout);
}

std::shared_ptr<const VarcharEntry> pinVarchar(const TenzzaColumnView &src) {
    std::shared_ptr<VarcharEntry> entry;
    std::shared_ptr<VarcharSoftCache> sc;
    bool needSoft = false;
    {
        auto &st = store();
        std::lock_guard lock(st.mutex);
        auto it = st.columns.find({src.store_table_hash, src.store_table_rows, src.store_col_idx});
        if (it == st.columns.end()) return nullptr;
        it->second->lastUsed = m8::nextStoreLruTick();
        if (uint64_t ep = m8::activeQueryEpoch()) it->second->lastQueryEpoch = ep;
        entry = it->second;
        needSoft = (entry->mode == VarcharMode::DictPacked ||
                    entry->mode == VarcharMode::NativeLocalDict ||
                    entry->mode == VarcharMode::NativeFsst);
        if (needSoft) sc = entry->softCache;
    }
    if (needSoft && !sc) {
        auto built = buildVarcharSoftCache(*entry);
        if (!built) return nullptr;
        auto &st = store();
        std::lock_guard lock(st.mutex);
        if (!entry->softCache) entry->softCache = std::move(built);
        sc = entry->softCache;
    }
    if (sc) {
        auto holder = std::make_shared<std::pair<std::shared_ptr<VarcharEntry>, std::shared_ptr<VarcharSoftCache>>>(
            entry, sc);
        m8::retainForPendingWork(holder);
        return std::shared_ptr<const VarcharEntry>(holder, entry.get());
    }
    m8::retainForPendingWork(entry);
    return entry;
}

void fillVarcharView(const VarcharEntry &entry, TenzzaColumnView &out) {
    out.dtype = TENZZA_DTYPE_VARCHAR;
    out.row_count = entry.totalRows;
    if (entry.mode == VarcharMode::Dict32) {
        out.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
        out.has_nulls = entry.hasNulls ? 1u : 0u;
        out.d_data = entry.dData;
        out.d_offs = entry.dOffs;
        out.d_lens = entry.dLens;
        out.d_valid_bits = entry.dValidBits;
        out.byte_count = entry.byteCount;
        out.d_dict_codes = entry.dCodes;
        out.dict_cardinality = entry.dictCard;
        out.dict_is_canonical = 1u;
        out.dict_is_sorted_lex = 0u;
        out.d_dict_valid_bits = nullptr;
    } else if (entry.mode == VarcharMode::DictPacked) {
        out.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
        out.has_nulls = entry.hasNulls ? 1u : 0u;
        out.d_data = entry.dData;
        out.d_offs = entry.dOffs;
        out.d_lens = entry.dLens;
        out.d_valid_bits = entry.dValidBits;
        out.byte_count = entry.byteCount;
        out.d_dict_codes = entry.softCache ? static_cast<uint32_t *>(entry.softCache->lazyCodes.ptr) : nullptr;
        out.dict_cardinality = entry.dictCard;
        out.dict_is_canonical = 1u;
        out.dict_is_sorted_lex = 1u;
        out.d_dict_valid_bits = nullptr;
    } else if (entry.mode == VarcharMode::NativeLocalDict || entry.mode == VarcharMode::NativeFsst) {
        auto sc = entry.softCache;
        out.storage_kind = TENZZA_STORAGE_FLAT;
        out.has_nulls = entry.hasNulls ? 1u : 0u;
        out.d_data = sc ? sc->lazyData.ptr : nullptr;
        out.d_offs = sc ? static_cast<uint32_t *>(sc->lazyOffs.ptr) : nullptr;
        out.d_lens = sc ? static_cast<uint32_t *>(sc->lazyLens.ptr) : nullptr;
        out.d_valid_bits = (entry.mode == VarcharMode::NativeLocalDict && sc && sc->lazyValid.ptr)
                               ? static_cast<uint64_t *>(sc->lazyValid.ptr)
                               : entry.dValidBits;
        out.byte_count = sc ? sc->flatByteCount : 0ull;
        out.d_dict_codes = nullptr;
        out.dict_cardinality = 0u;
        out.dict_is_canonical = 0u;
        out.dict_is_sorted_lex = 0u;
        out.d_dict_valid_bits = nullptr;
    } else {
        out.storage_kind = TENZZA_STORAGE_FLAT;
        out.has_nulls = entry.hasNulls ? 1u : 0u;
        out.d_data = entry.dData;
        out.d_offs = entry.dOffs;
        out.d_lens = entry.dLens;
        out.d_valid_bits = entry.dValidBits;
        out.byte_count = entry.byteCount;
        out.d_dict_codes = nullptr;
        out.dict_cardinality = 0u;
        out.dict_is_canonical = 0u;
        out.dict_is_sorted_lex = 0u;
        out.d_dict_valid_bits = nullptr;
    }
}

int32_t varcharHasCol(TenzzaColKey key) {
    auto &st = store();
    std::lock_guard lock(st.mutex);
    auto it = st.columns.find({key.table_hash, key.row_count, key.col_idx});
    if (it == st.columns.end()) return 0;
    it->second->lastUsed = m8::nextStoreLruTick();
    if (uint64_t ep = m8::activeQueryEpoch()) it->second->lastQueryEpoch = ep;
    return it->second->reportedLayout;
}

void varcharClearAll() {
    auto &st = store();
    std::lock_guard lock(st.mutex);
    st.columns.clear();
    st.pinStates.clear();
}

uint64_t varcharResidentBytes() {
    auto &st = store();
    std::lock_guard lock(st.mutex);
    uint64_t total = 0;
    for (const auto &kv : st.columns) total += kv.second->residentBytes;
    return total;
}

uint64_t varcharInvalidateTable(uint64_t tableHash) {
    auto &st = store();
    std::lock_guard lock(st.mutex);
    uint64_t freed = 0;
    std::erase_if(st.columns, [&](const auto &kv) {
        if (std::get<0>(kv.first) != tableHash) return false;
        freed += kv.second->residentBytes;
        return true;
    });
    std::erase_if(st.pinStates, [&](const auto &kv) {
        return std::get<0>(kv.first) == tableHash;
    });
    return freed;
}

uint64_t varcharSetTablePinned(uint64_t tableHash, const uint32_t *colIds, uint32_t numCols, int32_t pinned) {
    auto &st = store();
    std::lock_guard lock(st.mutex);
    uint64_t matched = 0u;
    for (auto &kv : st.columns) {
        if (std::get<0>(kv.first) != tableHash) continue;
        if (numCols && colIds) {
            bool match = false;
            for (uint32_t i = 0; i < numCols; ++i)
                if (colIds[i] == std::get<2>(kv.first)) { match = true; break; }
            if (!match) continue;
        }
        ++matched;
        VarcharPinState &ps = st.pinStates[kv.first];
        if (pinned == 2) {
            if (ps.guardPinCount < std::numeric_limits<uint32_t>::max()) ++ps.guardPinCount;
            kv.second->lastUsed = m8::nextStoreLruTick();
        } else if (pinned == -2) {
            if (ps.guardPinCount > 0u) --ps.guardPinCount;
        } else {
            ps.userPinned = (pinned != 0);
            if (pinned != 0) kv.second->lastUsed = m8::nextStoreLruTick();
        }
        kv.second->pinned = ps.isPinned();
        if (!kv.second->pinned) st.pinStates.erase(kv.first);
    }
    return matched;
}

uint64_t varcharPinnedBytes() {
    auto &st = store();
    std::lock_guard lock(st.mutex);
    uint64_t total = 0;
    for (const auto &kv : st.columns) {
        if (kv.second->pinned) total += kv.second->residentBytes;
    }
    return total;
}

uint64_t varcharEvictUnpinned(uint64_t bytesNeeded) {
    if (!bytesNeeded) return 0;
    if (m8::hasPendingWork() || m8::deferredFreeBytes() > 0) m8::flush();
    std::vector<std::shared_ptr<VarcharEntry>> evicted;
    uint64_t freed = 0;
    uint64_t count = 0;
    {
        auto &st = store();
        std::lock_guard lock(st.mutex);
        const uint64_t curEp = m8::activeQueryEpoch();
        std::vector<std::pair<uint64_t, StoreKey>> candidates;
        for (const auto &kv : st.columns) {
            if (!kv.second->pinned && kv.second.use_count() == 1 &&
                (!curEp || kv.second->lastQueryEpoch != curEp)) {
                candidates.emplace_back(kv.second->lastUsed, kv.first);
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
        for (const auto &cand : candidates) {
            auto it = st.columns.find(cand.second);
            if (it == st.columns.end() || it->second->pinned || it->second.use_count() != 1 ||
                (curEp && it->second->lastQueryEpoch == curEp)) continue;
            freed += it->second->residentBytes + (it->second->softCache ? it->second->softCache->totalBytes() : 0ull);
            ++count;
            evicted.push_back(std::move(it->second));
            st.pinStates.erase(it->first);
            st.columns.erase(it);
            if (freed >= bytesNeeded) break;
        }
    }
    if (count) gVarcharEvictionCount.fetch_add(count, std::memory_order_relaxed);
    evicted.clear();
    return freed;
}

void *dictBuilderCreate(TenzzaColKey key, uint64_t totalRows) try {
    if (totalRows > INT32_MAX) return nullptr;
    return new DictBuilder(key, totalRows);
} catch (...) { return nullptr; }

int dictBuilderPushDictSeg(void *raw, const uint8_t *dictBytes, uint32_t dictNbytes,
                           const uint32_t *dictEnds, uint32_t numEntries,
                           const uint32_t *rowSegCodes, uint32_t segStartRow,
                           uint32_t segRows, uint32_t emptyCode) try {
    auto *b = static_cast<DictBuilder *>(raw);
    if (!b || !dictEnds || !numEntries || (segRows && !rowSegCodes)) return -1;
    std::lock_guard lock(b->mu);
    if (b->failed) return -1;
    if (uint64_t(segStartRow) + segRows > b->totalRows) { b->failed = true; return -1; }
    if (!b->flatMode) {
        std::vector<uint32_t> segMap(numEntries, kNullCode);
        segMap[0] = kNullCode;
        for (uint32_t e = 1u; e < numEntries && !b->flatMode; ++e) {
            if (e == emptyCode) {
                segMap[e] = 0u;
                continue;
            }
            uint32_t s = dictEnds[e], en = dictEnds[e + 1u];
            if (en < s || en > dictNbytes) { b->failed = true; return -1; }
            segMap[e] = b->intern(en > s ? dictBytes + s : nullptr, en - s);
        }
        if (!b->flatMode) {
            for (uint32_t i = 0; i < segRows; ++i) {
                uint32_t sc = rowSegCodes[i];
                if (sc == 0u || sc >= numEntries) {
                    b->markNullLocked(segStartRow + i);
                } else {
                    b->rowCodes[segStartRow + i] = segMap[sc];
                }
            }
            return b->failed ? -1 : 0;
        }
    }
    // Flat mode: copy each referenced non-empty entry into flatPool (reusing pool offsets per segment entry!)
    std::vector<uint32_t> poolOff(numEntries, 0u);
    std::vector<uint32_t> poolLen(numEntries, 0u);
    for (uint32_t e = 1u; e < numEntries; ++e) {
        if (e == emptyCode) continue;
        uint32_t s = dictEnds[e], en = dictEnds[e + 1u];
        if (en < s || en > dictNbytes) { b->failed = true; return -1; }
        uint32_t len = en - s;
        if (!len) continue;
        if (b->flatPool.size() + len > 0xEFFFFFFFull) { b->failed = true; return -1; }
        poolOff[e] = uint32_t(b->flatPool.size());
        poolLen[e] = len;
        b->flatPool.insert(b->flatPool.end(), dictBytes + s, dictBytes + en);
    }
    for (uint32_t i = 0; i < segRows; ++i) {
        uint32_t sc = rowSegCodes[i];
        uint32_t absRow = segStartRow + i;
        if (sc == 0u || sc >= numEntries) {
            b->markNullLocked(absRow);
        } else if (sc != emptyCode && poolLen[sc]) {
            b->flatRowOff[absRow] = poolOff[sc];
            b->flatRowLen[absRow] = poolLen[sc];
        }
    }
    return b->failed ? -1 : 0;
} catch (...) { return -1; }

int dictBuilderPushFsstSeg(void *raw, const uint8_t *cbytes, uint32_t cbytesLen,
                           const uint32_t *coffs, const uint32_t *clens,
                           const uint32_t *absRowIds, uint32_t numNeRows,
                           const uint64_t symTable[256], const uint8_t symLen[256]) try {
    auto *b = static_cast<DictBuilder *>(raw);
    if (!b || !symTable || !symLen || (numNeRows && (!cbytes || !coffs || !clens || !absRowIds))) return -1;
    if (!numNeRows) return 0;
    // Decode FSST strings in parallel OUTSIDE mutex!
    std::vector<uint8_t> decoded;
    std::vector<uint32_t> ends;
    decoded.reserve(size_t(cbytesLen) * 2u + 64u);
    ends.reserve(size_t(numNeRows) + 1u);
    ends.push_back(0u);
    for (uint32_t i = 0; i < numNeRows; ++i) {
        uint32_t off = coffs[i], clen = clens[i];
        if (off > cbytesLen || clen > cbytesLen - off) return -1;
        const uint8_t *src = cbytes + off;
        for (uint32_t p = 0; p < clen; ) {
            uint8_t c = src[p++];
            if (c == 255u) {
                if (p < clen) decoded.push_back(src[p++]);
            } else {
                uint8_t L = symLen[c];
                uint64_t w = symTable[c];
                for (uint8_t k = 0; k < L; ++k) {
                    decoded.push_back(uint8_t(w & 0xFFu));
                    w >>= 8u;
                }
            }
        }
        ends.push_back(uint32_t(decoded.size()));
    }
    std::lock_guard lock(b->mu);
    if (b->failed) return -1;
    for (uint32_t i = 0; i < numNeRows && !b->failed; ++i) {
        uint32_t s = ends[i], en = ends[i + 1u];
        b->pushRowLocked(absRowIds[i], en > s ? decoded.data() + s : nullptr, en - s);
    }
    return b->failed ? -1 : 0;
} catch (...) { return -1; }

int dictBuilderPushFlatRows(void *raw, const uint8_t *bytes, uint32_t nbytes,
                            const uint32_t *ends, const uint32_t *absRowIds, uint32_t numNeRows) try {
    auto *b = static_cast<DictBuilder *>(raw);
    if (!b || (numNeRows && (!ends || !absRowIds))) return -1;
    if (!numNeRows) return 0;
    std::lock_guard lock(b->mu);
    if (b->failed) return -1;
    for (uint32_t i = 0; i < numNeRows && !b->failed; ++i) {
        uint32_t s = ends[i], en = ends[i + 1u];
        if (en < s || en > nbytes) { b->failed = true; return -1; }
        b->pushRowLocked(absRowIds[i], en > s ? bytes + s : nullptr, en - s);
    }
    return b->failed ? -1 : 0;
} catch (...) { return -1; }

int dictBuilderMarkNulls(void *raw, const uint32_t *nullRowIds, uint32_t numNulls,
                         uint64_t /*emptyRowsDelta*/) try {
    auto *b = static_cast<DictBuilder *>(raw);
    if (!b || (numNulls && !nullRowIds)) return -1;
    if (!numNulls) return 0;
    std::lock_guard lock(b->mu);
    if (b->failed) return -1;
    for (uint32_t i = 0; i < numNulls && !b->failed; ++i) b->markNullLocked(nullRowIds[i]);
    return b->failed ? -1 : 0;
} catch (...) { return -1; }

int dictBuilderFinish(void *raw) try {
    auto *b = static_cast<DictBuilder *>(raw);
    if (!b) return -1;
    std::lock_guard lock(b->mu);
    if (b->failed) return -1;
    auto entry = std::make_shared<VarcharEntry>();
    entry->totalRows = b->totalRows;
    entry->hasNulls = b->hasNulls;
    size_t rbytes = 0;

    if (b->hasNulls && b->totalRows) {
        size_t words = (b->totalRows + 63ull) / 64ull;
        std::vector<uint64_t> valid(words, ~0ull);
        for (size_t r = 0; r < b->totalRows; ++r) {
            if (b->isNull[r >> 3] & uint8_t(1u << (r & 7u)))
                valid[r >> 6] &= ~(1ull << (r & 63u));
        }
        if (!allocAndCopy(entry->dValidBits, words, valid.data(), words * 8u, rbytes)) return -1;
    }

    if (!b->flatMode) {
        uint32_t card = b->dictCard();
        entry->mode = VarcharMode::Dict32;
        entry->reportedLayout = TENZZA_COL_VARCHAR_DICT;
        entry->isDict = true;
        entry->isMonotonicFlat = true;
        entry->dictCard = card;
        entry->byteCount = b->dictBytes.size();
        std::vector<uint32_t> lens(card);
        for (uint32_t i = 0; i < card; ++i) lens[i] = b->dictOffs[i + 1u] - b->dictOffs[i];
        uint8_t *rawData = nullptr;
        if (!allocAndCopy(rawData, std::max<size_t>(16u, b->dictBytes.size()),
                          b->dictBytes.empty() ? nullptr : b->dictBytes.data(), b->dictBytes.size(), rbytes) ||
            !allocAndCopy(entry->dOffs, size_t(card) + 1u, b->dictOffs.data(), (size_t(card) + 1u) * 4u, rbytes) ||
            !allocAndCopy(entry->dLens, std::max<size_t>(1u, card), lens.data(), size_t(card) * 4u, rbytes) ||
            !allocAndCopy(entry->dCodes, std::max<size_t>(1u, size_t(b->totalRows)),
                          b->rowCodes.empty() ? nullptr : b->rowCodes.data(), size_t(b->totalRows) * 4u, rbytes)) {
            if (rawData) tenzza_device_free(rawData, 0);
            return -1;
        }
        entry->dData = rawData;
    } else {
        entry->isDict = false;
        entry->isMonotonicFlat = true;
        uint64_t totalBytes = 0;
        for (size_t r = 0; r < b->totalRows; ++r) totalBytes += b->flatRowLen[r];
        if (totalBytes > UINT32_MAX) return -1;
        entry->byteCount = totalBytes;
        uint8_t *rawData = nullptr;
        if (!allocAndCopy(rawData, std::max<size_t>(16u, size_t(totalBytes)), nullptr, 0, rbytes) ||
            !allocAndCopy(entry->dOffs, size_t(b->totalRows) + 1u, nullptr, 0, rbytes) ||
            !allocAndCopy(entry->dLens, std::max<size_t>(1u, size_t(b->totalRows)), nullptr, 0, rbytes)) {
            if (rawData) tenzza_device_free(rawData, 0);
            return -1;
        }
        entry->dData = rawData;
        uint32_t cursor = 0;
        for (size_t r = 0; r < b->totalRows; ++r) {
            entry->dOffs[r] = cursor;
            uint32_t len = b->flatRowLen[r];
            entry->dLens[r] = len;
            if (len) {
                std::memcpy(rawData + cursor, b->flatPool.data() + b->flatRowOff[r], len);
                cursor += len;
            }
        }
        entry->dOffs[b->totalRows] = cursor;
    }

    entry->residentBytes = rbytes;
    {
        auto &st = store();
        std::lock_guard stLock(st.mutex);
        installVarcharLocked(st, {b->key.table_hash, b->key.row_count, b->key.col_idx}, std::move(entry));
    }
    return 0;
} catch (...) { return -1; }


namespace {
inline uint32_t unpackSegCode(const TenzzaVarcharNativeSegInput &seg, uint32_t r) {
    if (!seg.packed_ptr || seg.bit_width == 0u) return 0u;
    return tenzza::common::storage_views::UnpackBitpackedU32(
        seg.packed_ptr, r, static_cast<uint8_t>(seg.bit_width));
}

inline bool segRowValid(const TenzzaVarcharNativeSegInput &seg, uint32_t r) {
    return tenzza::common::storage_views::ValidityBitIsValid(
        seg.valid_kind, seg.valid_bits_ptr, r);
}

inline void decodeFsstBytes(const uint8_t *src, uint32_t clen,
                            const uint64_t *symTable, const uint8_t *symLen,
                            std::vector<uint8_t> &out) {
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
} // namespace

int uploadVarcharNativeFallback(TenzzaColKey key, const TenzzaVarcharNativeSegInput *segs,
                            uint32_t numSegs, uint64_t totalRows, int32_t /*hasNull*/) try {
    if (totalRows > INT32_MAX || (numSegs > 0u && !segs)) return -1;
    void *builder = dictBuilderCreate(key, totalRows);
    if (!builder) return -1;
    auto *b = static_cast<DictBuilder *>(builder);
    std::vector<uint8_t> tmpDec;
    tmpDec.reserve(256u);

    for (uint32_t s = 0u; s < numSegs; ++s) {
        const auto &seg = segs[s];
        if (seg.row_start + uint64_t(seg.row_count) > totalRows) {
            dictBuilderDestroy(builder);
            return -1;
        }
        if (!tenzza::common::storage_views::IsValidSegKind(seg.encoding) ||
            seg.valid_kind > TENZZA_VALID_BITMASK) {
            dictBuilderDestroy(builder);
            return -1;
        }
        if (seg.valid_kind == TENZZA_VALID_BITMASK) {
            const uint32_t minVb = ((seg.row_count + 63u) / 64u) * 8u;
            if (minVb > 0u && (!seg.valid_bits_ptr || seg.valid_bytes < minVb)) {
                dictBuilderDestroy(builder);
                return -1;
            }
        }
        if (tenzza::common::storage_views::IsLocalDictSeg(seg.encoding) ||
            (tenzza::common::storage_views::IsDictFsstSeg(seg.encoding) && seg.has_symtable <= 1u)) {
            const bool isDictFsst =
                (tenzza::common::storage_views::IsDictFsstSeg(seg.encoding) && seg.has_symtable == 1u);
            if (seg.bit_width > 32u || seg.num_entries == 0u || seg.idx_count != seg.num_entries || !seg.idx_ptr) {
                dictBuilderDestroy(builder);
                return -1;
            }
            if (isDictFsst && seg.bytes_len > 0u && (!seg.fsst_sym_table || !seg.fsst_sym_len)) {
                dictBuilderDestroy(builder);
                return -1;
            }
            std::vector<std::vector<uint8_t>> decDict;
            if (isDictFsst) {
                decDict.resize(seg.num_entries);
                for (uint32_t e = 1u; e < seg.num_entries; ++e) {
                    uint32_t endOff = seg.idx_ptr[e];
                    uint32_t prevOff = seg.idx_ptr[e - 1u];
                    uint32_t clen = (endOff >= prevOff) ? (endOff - prevOff) : 0u;
                    if (clen > 0u && seg.bytes_ptr && endOff <= seg.bytes_len) {
                        decodeFsstBytes(seg.bytes_ptr + prevOff, clen,
                                        seg.fsst_sym_table, seg.fsst_sym_len, decDict[e]);
                    }
                }
            }
            for (uint32_t r = 0u; r < seg.row_count; ++r) {
                const uint32_t absRow = uint32_t(seg.row_start + r);
                const uint32_t code = unpackSegCode(seg, r);
                if (!segRowValid(seg, r) || code == 0u || code >= seg.num_entries) {
                    b->markNullLocked(absRow);
                } else if (code == seg.empty_code) {
                    // entry 0 is already ""
                } else if (isDictFsst) {
                    const auto &v = decDict[code];
                    if (!v.empty()) b->pushRowLocked(absRow, v.data(), uint32_t(v.size()));
                } else {
                    const uint32_t endOff = seg.idx_ptr[code];
                    const uint32_t prevOff = seg.idx_ptr[code - 1u];
                    const uint32_t len = (endOff >= prevOff) ? (endOff - prevOff) : 0u;
                    if (len > 0u) {
                        if (!seg.bytes_ptr || endOff > seg.bytes_len) {
                            dictBuilderDestroy(builder);
                            return -1;
                        }
                        const uint8_t *rawPtr =
                            tenzza::common::storage_views::IsDictFsstSeg(seg.encoding)
                                ? (seg.bytes_ptr + prevOff)
                                : (seg.bytes_ptr + (seg.bytes_len - endOff));
                        b->pushRowLocked(absRow, rawPtr, len);
                    }
                }
            }
        } else if (tenzza::common::storage_views::IsFsstFlatSeg(seg.encoding)) {
            if (seg.bit_width > 32u) { dictBuilderDestroy(builder); return -1; }
            if (seg.has_symtable && (!seg.fsst_sym_table || !seg.fsst_sym_len)) {
                dictBuilderDestroy(builder);
                return -1;
            }
            uint32_t curBack = 0u;
            for (uint32_t r = 0u; r < seg.row_count; ++r) {
                const uint32_t absRow = uint32_t(seg.row_start + r);
                const bool ok = segRowValid(seg, r);
                const uint32_t clen = seg.has_symtable ? unpackSegCode(seg, r) : 0u;
                curBack += clen;
                if (!ok) {
                    b->markNullLocked(absRow);
                } else if (seg.has_symtable && clen > 0u) {
                    if (!seg.bytes_ptr || curBack > seg.bytes_len) {
                        dictBuilderDestroy(builder);
                        return -1;
                    }
                    decodeFsstBytes(seg.bytes_ptr + (seg.bytes_len - curBack), clen,
                                    seg.fsst_sym_table, seg.fsst_sym_len, tmpDec);
                    if (!tmpDec.empty()) b->pushRowLocked(absRow, tmpDec.data(), uint32_t(tmpDec.size()));
                }
            }
        } else if (tenzza::common::storage_views::IsDictFsstSeg(seg.encoding) &&
                   seg.has_symtable == 2u) {
            if (!seg.idx_ptr || seg.idx_count != seg.row_count + 1u) {
                dictBuilderDestroy(builder);
                return -1;
            }
            const bool hasSym = (seg.fsst_sym_table && seg.fsst_sym_len);
            for (uint32_t r = 0u; r < seg.row_count; ++r) {
                const uint32_t absRow = uint32_t(seg.row_start + r);
                if (!segRowValid(seg, r)) { b->markNullLocked(absRow); continue; }
                const uint32_t b0 = seg.idx_ptr[r], b1 = seg.idx_ptr[r + 1u];
                const uint32_t clen = (b1 >= b0) ? (b1 - b0) : 0u;
                if (clen > 0u) {
                    if (!hasSym || !seg.bytes_ptr || b1 > seg.bytes_len) {
                        dictBuilderDestroy(builder);
                        return -1;
                    }
                    decodeFsstBytes(seg.bytes_ptr + b0, clen, seg.fsst_sym_table, seg.fsst_sym_len, tmpDec);
                    if (!tmpDec.empty()) b->pushRowLocked(absRow, tmpDec.data(), uint32_t(tmpDec.size()));
                }
            }
        } else if (tenzza::common::storage_views::IsUncompInblockSeg(seg.encoding)) {
            if (seg.idx_count != seg.row_count || (seg.row_count > 0u && !seg.idx_ptr)) {
                dictBuilderDestroy(builder);
                return -1;
            }
            for (uint32_t r = 0u; r < seg.row_count; ++r) {
                const uint32_t absRow = uint32_t(seg.row_start + r);
                if (!segRowValid(seg, r)) { b->markNullLocked(absRow); continue; }
                const uint32_t endOff = seg.idx_ptr[r];
                const uint32_t prevOff = (r > 0u) ? seg.idx_ptr[r - 1u] : 0u;
                const uint32_t len = (endOff >= prevOff) ? (endOff - prevOff) : 0u;
                if (len > 0u) {
                    if (!seg.bytes_ptr || endOff > seg.bytes_len) {
                        dictBuilderDestroy(builder);
                        return -1;
                    }
                    b->pushRowLocked(absRow, seg.bytes_ptr + (seg.bytes_len - endOff), len);
                }
            }
        } else {
            // Fallback flat segment
            if (seg.idx_count != seg.row_count + 1u || !seg.idx_ptr) {
                dictBuilderDestroy(builder);
                return -1;
            }
            for (uint32_t r = 0u; r < seg.row_count; ++r) {
                const uint32_t absRow = uint32_t(seg.row_start + r);
                if (!segRowValid(seg, r)) { b->markNullLocked(absRow); continue; }
                const uint32_t b0 = seg.idx_ptr[r], b1 = seg.idx_ptr[r + 1u];
                const uint32_t len = (b1 >= b0) ? (b1 - b0) : 0u;
                if (len > 0u) {
                    if (!seg.bytes_ptr || b1 > seg.bytes_len) {
                        dictBuilderDestroy(builder);
                        return -1;
                    }
                    b->pushRowLocked(absRow, seg.bytes_ptr + b0, len);
                }
            }
        }
        if (b->failed) { dictBuilderDestroy(builder); return -1; }
    }
    int rc = dictBuilderFinish(builder);
    dictBuilderDestroy(builder);
    if (rc == 0) {
        auto &st = store();
        std::lock_guard stLock(st.mutex);
        auto it = st.columns.find({key.table_hash, key.row_count, key.col_idx});
        if (it != st.columns.end() && it->second && !it->second->isDict) {
            it->second->reportedLayout = TENZZA_COL_VARCHAR_NATIVE_COMP;
        }
    }
    return rc;
} catch (...) { return -1; }

int uploadVarcharFlat(TenzzaColKey key, const uint8_t *bytes, uint64_t nbytes,
                      const uint32_t *ends, const uint32_t *neRowIds, uint32_t neRows,
                      const uint16_t *rowLen, uint64_t totalRows,
                      uint64_t /*emptyRows*/, uint64_t nullRows) try {
    if (totalRows > INT32_MAX || nbytes > UINT32_MAX || (nbytes && !bytes) ||
        (neRows && (!ends || !neRowIds))) return -1;
    auto entry = std::make_shared<VarcharEntry>();
    entry->isDict = false;
    entry->totalRows = totalRows;
    entry->byteCount = nbytes;
    entry->hasNulls = (nullRows > 0 && rowLen != nullptr);
    size_t rbytes = 0;

    uint8_t *rawData = nullptr;
    if (!allocAndCopy(rawData, std::max<size_t>(16u, size_t(nbytes)),
                      nbytes ? bytes : nullptr, size_t(nbytes), rbytes) ||
        !allocAndCopy(entry->dOffs, size_t(totalRows) + 1u, nullptr, 0, rbytes) ||
        !allocAndCopy(entry->dLens, std::max<size_t>(1u, size_t(totalRows)), nullptr, 0, rbytes)) {
        if (rawData) tenzza_device_free(rawData, 0);
        return -1;
    }
    entry->dData = rawData;
    std::memset(entry->dOffs, 0, (size_t(totalRows) + 1u) * 4u);
    if (totalRows) std::memset(entry->dLens, 0, size_t(totalRows) * 4u);

    // Check if neRowIds is strictly ascending so dOffs is monotonic (valid even without dLens)
    bool monotonic = true;
    for (uint32_t i = 1; i < neRows; ++i) {
        if (neRowIds[i] <= neRowIds[i - 1]) { monotonic = false; break; }
    }
    entry->isMonotonicFlat = monotonic;
    if (monotonic) {
        uint32_t cursor = 0, neIdx = 0;
        for (uint64_t r = 0; r < totalRows; ++r) {
            entry->dOffs[r] = cursor;
            if (neIdx < neRows && neRowIds[neIdx] == r) {
                uint32_t beg = ends[neIdx], en = ends[neIdx + 1u];
                entry->dOffs[r] = beg;
                entry->dLens[r] = en - beg;
                cursor = en;
                ++neIdx;
            }
        }
        entry->dOffs[totalRows] = cursor;
    } else {
        for (uint32_t i = 0; i < neRows; ++i) {
            uint32_t r = neRowIds[i];
            if (r < totalRows) {
                entry->dOffs[r] = ends[i];
                entry->dLens[r] = ends[i + 1u] - ends[i];
            }
        }
        entry->dOffs[totalRows] = uint32_t(nbytes);
    }

    if (entry->hasNulls && totalRows) {
        size_t words = (size_t(totalRows) + 63u) / 64u;
        if (!allocAndCopy(entry->dValidBits, words, nullptr, 0, rbytes)) return -1;
        std::memset(entry->dValidBits, 0xFF, words * 8u);
        for (uint64_t r = 0; r < totalRows; ++r) {
            if (rowLen[r] == 0xFFFFu) entry->dValidBits[r >> 6u] &= ~(1ull << (r & 63u));
        }
    }
    entry->residentBytes = rbytes;
    {
        auto &st = store();
        std::lock_guard lock(st.mutex);
        installVarcharLocked(st, {key.table_hash, key.row_count, key.col_idx}, std::move(entry));
    }
    return 0;
} catch (...) { return -1; }

void dictBuilderDestroy(void *raw) {
    delete static_cast<DictBuilder *>(raw);
}

} // namespace m8
