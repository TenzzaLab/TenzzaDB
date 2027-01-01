// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Resident scan helper implementations extracted from scan_source.cpp.
// Strict -std=c++11; ZERO executor/ or optimizer/ includes (SC-12).

#include "storage/tzdb_scan_helpers.hpp"

#include "storage/tzdb_gpu_rg_loader.hpp"

#include <algorithm>
#include <limits>
#include <unordered_set>

namespace duckdb {
namespace tenzza {

namespace {

inline uint64_t SaturatingMulU64(uint64_t a, uint64_t b) {
    if (!a || !b) return 0ULL;
    const uint64_t m = std::numeric_limits<uint64_t>::max();
    return (a > m / b) ? m : (a * b);
}

inline uint64_t SaturatingAddU64(uint64_t a, uint64_t b) {
    const uint64_t m = std::numeric_limits<uint64_t>::max();
    return (a > m - b) ? m : (a + b);
}

} // namespace

bool IsStoreColResident(const StoreScanSource &src, const StoreColSpec &sp,
                        const std::unordered_map<uint32_t, DeviceColumn> *refs,
                        TenzzaColumnStorageKind *sk_out) {
    if (refs && refs->find(sp.cidx) != refs->end()) return true;
    if (!src.store) return false;
    TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
    if (!MapTzdbStoreLayoutToStorageKind(
            src.store->has_col({src.table_hash, src.total_rows, sp.cidx, 0u}),
            sp.is_varchar, sk)) {
        return false;
    }
    if (sk_out) *sk_out = sk;
    return true;
}

ScopedScanStorePinGuard::ScopedScanStorePinGuard(const TenzzaColumnStoreAPI *store)
    : store_(store) {}

ScopedScanStorePinGuard::~ScopedScanStorePinGuard() {
    ReleaseOwnedPins();
}

ScanStorePinStatus ScopedScanStorePinGuard::Pin(const StoreScanSource &src, uint32_t cidx,
                                                bool is_varchar) {
    if (!store_ || !store_->has_col || !store_->set_table_pinned) {
        return ScanStorePinStatus::Failed;
    }
    const std::pair<uint64_t, uint32_t> key(src.table_hash, cidx);
    StoreColSpec check_sp;
    check_sp.cidx = cidx;
    check_sp.is_varchar = is_varchar;
    if (HasTracked(key)) {
        return IsStoreColResident(src, check_sp, nullptr)
                   ? ScanStorePinStatus::Pinned
                   : ScanStorePinStatus::NotResident;
    }
    if (!IsStoreColResident(src, check_sp, nullptr)) {
        return ScanStorePinStatus::NotResident;
    }
    const int rc = store_->set_table_pinned(src.table_hash, &cidx, 1u, 2, nullptr);
    if (rc < 0) {
        return ScanStorePinStatus::Failed;
    }
    if (rc == 0) {
        return ScanStorePinStatus::NotResident;
    }
    if (!IsStoreColResident(src, check_sp, nullptr)) {
        (void)store_->set_table_pinned(src.table_hash, &cidx, 1u, -2, nullptr);
        return ScanStorePinStatus::NotResident;
    }
    tracked_pins_.push_back(key);
    owned_pins_.push_back(key);
    return ScanStorePinStatus::Pinned;
}

bool ScopedScanStorePinGuard::PinStoreRefColumn(const StoreScanSource &src,
                                                const DeviceColumn &col) {
    if (!col.IsStoreRef()) return true;
    if (col.ref_table_hash != src.table_hash || col.ref_table_rows != src.total_rows ||
        col.row_count != src.total_rows) {
        return false;
    }
    return Pin(src, col.ref_col_idx, col.dtype == TENZZA_DTYPE_VARCHAR) ==
           ScanStorePinStatus::Pinned;
}

bool ScopedScanStorePinGuard::PinTableRefs(const StoreScanSource &src, const DeviceTable &tbl) {
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        if (!PinStoreRefColumn(src, tbl.columns[c])) {
            return false;
        }
    }
    return true;
}

bool ScopedScanStorePinGuard::PinLoadedRef(const StoreScanSource &src, const DeviceColumn &col,
                                           const StoreColSpec &sp) {
    if (col.row_count != src.total_rows || col.dtype != sp.dtype ||
        (col.dtype == TENZZA_DTYPE_VARCHAR) != sp.is_varchar) {
        return false;
    }
    if (!col.IsStoreRef()) {
        if (!col.IsFlat()) return false;
        if (src.total_rows > 0ULL) {
            if (col.dtype == TENZZA_DTYPE_VARCHAR) {
                const uint64_t off_bytes = SaturatingMulU64(
                    SaturatingAddU64(src.total_rows, 1ULL), sizeof(uint32_t));
                if (col.offsets.Empty() || col.offsets.SizeBytes() < off_bytes ||
                    (col.byte_count > 0ULL &&
                     (col.data.Empty() || col.data.SizeBytes() < col.byte_count))) {
                    return false;
                }
            } else {
                const uint64_t elem_bytes = DTypeElementBytes(col.dtype);
                if (col.data.Empty() || elem_bytes == 0ULL ||
                    col.data.SizeBytes() < SaturatingMulU64(src.total_rows, elem_bytes)) {
                    return false;
                }
            }
            if (col.has_nulls &&
                (col.valid_bits.Empty() ||
                 col.valid_bits.SizeBytes() <
                     SaturatingMulU64(BitmaskWordCount(src.total_rows), sizeof(uint64_t)))) {
                return false;
            }
        }
        return true;
    }
    if (col.ref_col_idx != sp.cidx) return false;
    return PinStoreRefColumn(src, col);
}

void ScopedScanStorePinGuard::ReleaseOwnedPins() {
    if (!store_ || !store_->set_table_pinned) {
        owned_pins_.clear();
        tracked_pins_.clear();
        return;
    }
    for (size_t i = owned_pins_.size(); i > 0u; --i) {
        const uint32_t cid = owned_pins_[i - 1u].second;
        (void)store_->set_table_pinned(owned_pins_[i - 1u].first, &cid, 1u, -2, nullptr);
    }
    owned_pins_.clear();
    tracked_pins_.clear();
}

bool ScopedScanStorePinGuard::HasTracked(const std::pair<uint64_t, uint32_t> &key) const {
    for (size_t i = 0u; i < tracked_pins_.size(); ++i) {
        if (tracked_pins_[i] == key) return true;
    }
    return false;
}

uint64_t ComputeFilteredCompressedScanEvalBytes(uint64_t total_rows,
                                                const std::vector<StoreColSpec> &out_cols,
                                                const std::vector<StoreColSpec> &flt_cols) {
    if (total_rows == 0ULL) return 0ULL;
    const uint64_t mask_bytes = SaturatingMulU64(BitmaskWordCount(total_rows), sizeof(uint64_t));
    const uint64_t bool_pred_bytes = SaturatingAddU64(total_rows, mask_bytes);
    const uint64_t rids_bytes = SaturatingMulU64(total_rows, sizeof(uint32_t));
    uint64_t eval_bytes =
        SaturatingAddU64(SaturatingAddU64(mask_bytes, bool_pred_bytes), rids_bytes);

    bool any_rowid = false;
    for (size_t i = 0u; i < out_cols.size(); ++i) {
        if (out_cols[i].is_row_id) any_rowid = true;
    }
    const uint64_t compact_rows =
        (total_rows <= 4096ULL) ? total_rows : ((total_rows + 15ULL) / 16ULL);
    const uint64_t compact_valid_bytes =
        SaturatingMulU64(BitmaskWordCount(compact_rows), sizeof(uint64_t));
    uint64_t out_bytes = 0ULL;
    for (size_t i = 0u; i < out_cols.size(); ++i) {
        const uint64_t elem_b =
            out_cols[i].is_varchar ? 32ULL
                                   : static_cast<uint64_t>(DTypeElementBytes(out_cols[i].dtype));
        const uint64_t col_out =
            SaturatingAddU64(SaturatingMulU64(compact_rows, elem_b),
                             out_cols[i].is_row_id ? 0ULL : compact_valid_bytes);
        out_bytes = SaturatingAddU64(out_bytes, col_out);
    }
    const uint64_t full_rowid_synth_bytes =
        any_rowid ? SaturatingAddU64(SaturatingMulU64(total_rows, 16ULL), total_rows) : 0ULL;
    eval_bytes = SaturatingAddU64(
        eval_bytes,
        std::max<uint64_t>(mask_bytes, std::max<uint64_t>(out_bytes, full_rowid_synth_bytes)));

    std::unordered_set<uint32_t> seen_vflt;
    const uint64_t vflt_chunk_bytes =
        SaturatingMulU64(std::min<uint64_t>(total_rows, 2097152ULL), 32ULL);
    for (size_t i = 0u; i < flt_cols.size(); ++i) {
        if (flt_cols[i].is_varchar && seen_vflt.insert(flt_cols[i].cidx).second) {
            eval_bytes = SaturatingAddU64(eval_bytes, vflt_chunk_bytes);
        }
    }
    return eval_bytes;
}

uint8_t ClassifyTzdbFilterColEncoding(const TzdbTableHandle &tz, const StoreColSpec &sp) {
    if (sp.is_row_id || sp.cidx >= tz.num_cols() || !tz.rg_count()) return STORE_FENC_UNKNOWN;
    const uint32_t srgs = std::min<uint32_t>(tz.rg_count(), 16u);
    uint32_t ne = 0u, dr = 0u, cr = 0u, bp = 0u;
    for (uint32_t rg = 0u; rg < srgs; ++rg) {
        const auto &cd = tz.chunk(sp.cidx, rg);
        if (!cd.row_count) continue;
        ++ne;
        if (sp.is_varchar) {
            if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.inner_codec == TZDB_INNER_CONSTANT ||
                IsTzdbDictInnerCodec(cd.inner_codec)) {
                ++dr;
            }
        } else if (cd.validity_mode == TZDB_VAL_ALL_NULL ||
                   cd.inner_codec == TZDB_INNER_CONSTANT || cd.inner_codec == TZDB_INNER_RLE) {
            ++cr;
        } else if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT ||
                   cd.inner_codec == TZDB_INNER_FOR_BP ||
                   cd.inner_codec == TZDB_INNER_DELTA_FOR_BP ||
                   IsTzdbDictInnerCodec(cd.inner_codec)) {
            ++bp;
        }
    }
    if (!ne) return STORE_FENC_UNKNOWN;
    if (sp.is_varchar) return (dr == ne) ? STORE_FENC_VARCHAR_DICT : STORE_FENC_VARCHAR_RAW_FSST;
    return (cr == ne) ? STORE_FENC_FIXED_CONST_RLE
                      : ((cr + bp == ne) ? STORE_FENC_FIXED_BITPACKED : STORE_FENC_FIXED_FLAT);
}

bool BuildStoreTableFromRefs(const StoreScanSource &src,
                             const std::vector<StoreColSpec> &specs,
                             const vector<ColumnBinding> &binds,
                             const std::vector<uint8_t> &amask,
                             const std::unordered_map<uint32_t, DeviceColumn> &refs,
                             int32_t dev, DeviceTable &tbl) {
    tbl = DeviceTable();
    tbl.row_count = src.total_rows;
    tbl.device_id = dev;
    tbl.bindings = binds;
    tbl.columns.resize(specs.size());
    for (size_t i = 0u; i < specs.size(); ++i) {
        if (!amask[i]) {
            tbl.columns[i].logical_type = specs[i].logical_type;
            tbl.columns[i].dtype = specs[i].dtype;
            tbl.columns[i].row_count = src.total_rows;
            tbl.columns[i].device_id = dev;
            continue;
        }
        auto rit = refs.find(specs[i].cidx);
        if (rit == refs.end()) return false;
        DeviceColumn c = ShareColumn(rit->second);
        c.logical_type = specs[i].logical_type;
        tbl.columns[i] = std::move(c);
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
