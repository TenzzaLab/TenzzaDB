// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Resident scan value structs, RAII pin guard, compressed scan footprint bound,
// filter column encoding classification, and store-ref table builder extracted
// from scan_source.cpp / ops_internal.hpp.
// Strict -std=c++11; ZERO executor/ or optimizer/ includes (SC-12).
#pragma once

#include "abi/column_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/storage/storage_index.hpp"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {

class DuckTableEntry;

namespace tenzza {

struct StoreScanSource {
    std::shared_ptr<TzdbTableHandle> tz;
    DuckTableEntry *dt;
    uint64_t table_hash;
    uint64_t total_rows;
    const TenzzaColumnStoreAPI *store;

    StoreScanSource() : dt(nullptr), table_hash(0ULL), total_rows(0ULL), store(nullptr) {}
};

struct StoreColSpec {
    StorageIndex storage_idx;
    uint32_t cidx;
    LogicalType logical_type;
    TenzzaDType dtype;
    bool is_varchar;
    bool is_row_id;

    StoreColSpec() : cidx(0u), dtype(TENZZA_DTYPE_I64), is_varchar(false), is_row_id(false) {}
};

enum StoreFilterColEnc : uint8_t {
    STORE_FENC_UNKNOWN = 0u,
    STORE_FENC_FIXED_CONST_RLE = 1u,
    STORE_FENC_FIXED_BITPACKED = 2u,
    STORE_FENC_FIXED_FLAT = 3u,
    STORE_FENC_VARCHAR_DICT = 4u,
    STORE_FENC_VARCHAR_RAW_FSST = 5u
};

inline bool IsTzdbDictInnerCodec(uint8_t c) {
    return c == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
           c == TZDB_INNER_VARCHAR_DICT_SUBSTREAM ||
           c == TZDB_INNER_DICT_BP ||
           c == TZDB_INNER_DICT_BYTE_SPLIT;
}

bool IsStoreColResident(const StoreScanSource &src, const StoreColSpec &sp,
                        const std::unordered_map<uint32_t, DeviceColumn> *refs,
                        TenzzaColumnStorageKind *sk_out = nullptr);

enum class ScanStorePinStatus : uint8_t {
    Pinned = 0,
    NotResident = 1,
    Failed = 2,
};

// RAII pin guard for active compressed-store scan columns (projected outputs and filter inputs).
// Verifies residency before and after set_table_pinned and unpins only columns whose pinned state
// transitioned from false to true (preserving user pins).
class ScopedScanStorePinGuard {
public:
    explicit ScopedScanStorePinGuard(const TenzzaColumnStoreAPI *store);
    ~ScopedScanStorePinGuard();
    ScopedScanStorePinGuard(const ScopedScanStorePinGuard &) = delete;
    ScopedScanStorePinGuard &operator=(const ScopedScanStorePinGuard &) = delete;

    ScanStorePinStatus Pin(const StoreScanSource &src, uint32_t cidx, bool is_varchar);
    bool PinStoreRefColumn(const StoreScanSource &src, const DeviceColumn &col);
    bool PinTableRefs(const StoreScanSource &src, const DeviceTable &tbl);
    bool PinLoadedRef(const StoreScanSource &src, const DeviceColumn &col,
                      const StoreColSpec &sp);
    void ReleaseOwnedPins();

private:
    bool HasTracked(const std::pair<uint64_t, uint32_t> &key) const;

    const TenzzaColumnStoreAPI *store_;
    std::vector<std::pair<uint64_t, uint32_t>> tracked_pins_;
    std::vector<std::pair<uint64_t, uint32_t>> owned_pins_;
};

// Saturating live-VRAM bound for mask/predicate evaluation and selected output materialization
// inside ExecuteStoreScanOrFilterCore (above N/16 emit_lazy retains zero-copy StoreRef + bitmask,
// synthesizing only rowid when projected; at or below N/16 MaterializeSelectedStoreColsOnGpu
// compacts at most ceil(N/16) rows).
uint64_t ComputeFilteredCompressedScanEvalBytes(uint64_t total_rows,
                                                const std::vector<StoreColSpec> &out_cols,
                                                const std::vector<StoreColSpec> &flt_cols);

uint8_t ClassifyTzdbFilterColEncoding(const TzdbTableHandle &tz, const StoreColSpec &sp);

bool BuildStoreTableFromRefs(const StoreScanSource &src,
                             const std::vector<StoreColSpec> &specs,
                             const vector<ColumnBinding> &binds,
                             const std::vector<uint8_t> &amask,
                             const std::unordered_map<uint32_t, DeviceColumn> &refs,
                             int32_t dev, DeviceTable &tbl);

} // namespace tenzza
} // namespace duckdb
