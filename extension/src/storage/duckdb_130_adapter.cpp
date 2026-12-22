// SPDX-License-Identifier: Apache-2.0
// Read-only DuckDB 1.3.0 compressed storage adapter implementing CompressedStorageSource.
// Wraps duckdb_segment_reader.hpp under TENZZA_PACKED_VARCHAR_130 and preserves zero-copy
// DirectReadOnlyFileView POSIX mmap with automatic fail-closed fallback to BufferManager::Pin.
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/duckdb_130_adapter.hpp"
#include "storage/tzdb_duck_bridge.hpp"

#ifdef TENZZA_PACKED_VARCHAR_130
#include "storage/duckdb_segment_reader.hpp"
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

#ifdef TENZZA_PACKED_VARCHAR_130

static uint64_t Fnv1a64Update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

struct DuckDBPinGuard : public StoragePinGuard {
    SegmentPinOwner owner;
    FsstSymTablePool fsst_syms;
    bool served_by_direct_view;

    DuckDBPinGuard() : served_by_direct_view(false) {}
};

static StorageValidityView MapValidity(uint8_t valid_kind, uint32_t valid_bytes,
                                       const uint64_t *valid_bits_ptr) {
    StorageValidityView v;
    if (valid_kind == static_cast<uint8_t>(TENZZA_VALID_ALL_VALID)) {
        v.encoding = StorageValidityEncoding::ALL_VALID;
    } else if (valid_kind == static_cast<uint8_t>(TENZZA_VALID_ALL_NULL)) {
        v.encoding = StorageValidityEncoding::ALL_NULL;
    } else {
        v.encoding = StorageValidityEncoding::BITMASK_LSB;
        v.bitmask_words = valid_bits_ptr;
        v.bitmask_bytes = valid_bytes;
    }
    return v;
}

static StorageEncodingTag ClassifyBitpackingEncoding(
    const TenzzaFixedCompSegInput &seg) {
    if (!seg.payload_ptr || seg.entry_count == 0u ||
        seg.aux_off < 8u + seg.entry_count * 4u || seg.aux_off > seg.payload_bytes) {
        return StorageEncodingTag::BITPACKING_FOR;
    }
    bool all_const_delta = true;
    bool has_delta_for = false;
    for (uint32_t g = 0u; g < seg.entry_count; ++g) {
        uint32_t enc = 0u;
        std::memcpy(&enc, seg.payload_ptr + seg.aux_off - (g + 1u) * 4u, sizeof(uint32_t));
        const uint8_t mode = static_cast<uint8_t>(enc >> 24u);
        if (mode != TENZZA_BP_CONSTANT_DELTA) {
            all_const_delta = false;
        }
        if (mode == TENZZA_BP_DELTA_FOR) {
            has_delta_for = true;
        }
    }
    if (all_const_delta) {
        return StorageEncodingTag::BITPACKING_CONST_DELTA;
    }
    if (has_delta_for) {
        return StorageEncodingTag::BITPACKING_DELTA_FOR;
    }
    return StorageEncodingTag::BITPACKING_FOR;
}

static std::string DiagnoseColumnScanFailure(ColumnScanState &col_scan, bool is_varchar) {
    for (ColumnSegment *seg = col_scan.current; seg;
         seg = col_scan.segment_tree ? col_scan.segment_tree->GetNextSegment(seg) : nullptr) {
        if (seg->count.load() == 0) {
            continue;
        }
        if (seg->segment_type != ColumnSegmentType::PERSISTENT) {
            return "transient DuckDB column segment is ineligible";
        }
        const CompressionType ct = seg->GetCompressionFunction().type;
        if (ct == CompressionType::COMPRESSION_ALP || ct == CompressionType::COMPRESSION_ALPRD ||
            ct == CompressionType::COMPRESSION_CHIMP || ct == CompressionType::COMPRESSION_PATAS ||
            ct == CompressionType::COMPRESSION_ZSTD ||
            ct == CompressionType::COMPRESSION_DICT_FSST ||
            ct == CompressionType::COMPRESSION_ROARING) {
            return "unsupported DuckDB compression type: " + CompressionTypeToString(ct);
        }
        if (is_varchar && ct == CompressionType::COMPRESSION_UNCOMPRESSED) {
            optional_ptr<CompressedSegmentState> seg_state = seg->GetSegmentState();
            if (seg_state) {
                const auto &ustr_state = seg_state->Cast<UncompressedStringSegmentState>();
                if (!ustr_state.on_disk_blocks.empty()) {
                    return "unsupported DuckDB >4 KB overflow VARCHAR segment";
                }
            }
        }
    }
    if (!col_scan.child_states.empty()) {
        ColumnScanState &vs = col_scan.child_states[0];
        ColumnSegment *vseg = vs.segment_tree ? vs.segment_tree->GetRootSegment() : vs.current;
        for (; vseg; vseg = vs.segment_tree ? vs.segment_tree->GetNextSegment(vseg) : nullptr) {
            if (vseg->count.load() == 0) {
                continue;
            }
            if (vseg->segment_type != ColumnSegmentType::PERSISTENT) {
                return "transient DuckDB validity segment is ineligible";
            }
            const CompressionType vct = vseg->GetCompressionFunction().type;
            if (vct != CompressionType::COMPRESSION_CONSTANT &&
                vct != CompressionType::COMPRESSION_UNCOMPRESSED) {
                return "unsupported DuckDB validity compression: " + CompressionTypeToString(vct);
            }
        }
    }
    return is_varchar ? "unsupported or overflow DuckDB VARCHAR segment"
                      : "unsupported DuckDB column segment";
}

static bool PinFloatOrDoubleRowGroup(RowGroup *rg, idx_t col_primary_idx,
                                     const LogicalType &col_type, ColumnScanState &col_scan,
                                     const std::shared_ptr<DuckDBPinGuard> &guard,
                                     std::vector<StorageChunkView> &out_chunks,
                                     std::string *fail_reason) {
    const PhysicalType pt = col_type.InternalType();
    const uint8_t width = (pt == PhysicalType::FLOAT) ? 4u : 8u;
    const idx_t rg_count = rg->count.load();
    const idx_t rg_start = rg->start;
    unique_ptr<BaseStatistics> rg_stats = rg->GetStatistics(col_primary_idx);

    idx_t rg_rows_read = 0;
    for (ColumnSegment *seg = col_scan.current; seg;
         seg = col_scan.segment_tree ? col_scan.segment_tree->GetNextSegment(seg) : nullptr) {
        const idx_t scount = seg->count.load();
        if (scount == 0) {
            continue;
        }
        if (seg->segment_type != ColumnSegmentType::PERSISTENT) {
            if (fail_reason) {
                *fail_reason = "transient DuckDB floating-point segment is ineligible";
            }
            out_chunks.clear();
            return false;
        }
        if (seg->start != rg_start + rg_rows_read || rg_rows_read + scount > rg_count) {
            if (fail_reason) {
                *fail_reason = "DuckDB floating-point segment row range mismatch";
            }
            out_chunks.clear();
            return false;
        }
        const CompressionType ct = seg->GetCompressionFunction().type;
        if (ct != CompressionType::COMPRESSION_CONSTANT &&
            ct != CompressionType::COMPRESSION_UNCOMPRESSED) {
            if (fail_reason) {
                *fail_reason =
                    "unsupported DuckDB floating-point compression: " + CompressionTypeToString(ct);
            }
            out_chunks.clear();
            return false;
        }

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats.get(), col_scan, guard->owner, vview)) {
            if (fail_reason) {
                *fail_reason = DiagnoseColumnScanFailure(col_scan, false);
            }
            out_chunks.clear();
            return false;
        }

        StorageChunkView chunk;
        chunk.row_start = static_cast<uint64_t>(rg_start + rg_rows_read);
        chunk.row_count = static_cast<uint32_t>(scount);
        chunk.outer_codec = TENZZA_CODEC_NONE;
        chunk.value_width_bytes = width;
        chunk.is_signed = true;
        chunk.is_floating = true;
        chunk.seg_has_null =
            (vview.valid_kind != static_cast<uint8_t>(TENZZA_VALID_ALL_VALID));
        chunk.validity = MapValidity(vview.valid_kind, vview.valid_bytes, vview.valid_bits_ptr);

        if (ct == CompressionType::COMPRESSION_CONSTANT) {
            chunk.encoding = StorageEncodingTag::CONSTANT;
            const BaseStatistics &sstats = seg->stats.statistics;
            if (sstats.CanHaveNoNull() && NumericStats::HasMinMax(sstats)) {
                if (width == 4u) {
                    const float fv = NumericStats::GetMin<float>(sstats);
                    uint32_t bits = 0u;
                    std::memcpy(&bits, &fv, 4u);
                    chunk.const_i64 = static_cast<int64_t>(bits);
                } else {
                    const double dv = NumericStats::GetMin<double>(sstats);
                    int64_t bits = 0;
                    std::memcpy(&bits, &dv, 8u);
                    chunk.const_i64 = bits;
                }
            } else {
                chunk.validity.encoding = StorageValidityEncoding::ALL_NULL;
                chunk.seg_has_null = true;
            }
        } else {
            detail::ResolvedSegmentBlock blk;
            if (!detail::ResolveSegmentBlockData(seg, guard->owner, blk)) {
                if (fail_reason) {
                    *fail_reason = "failed to resolve DuckDB floating-point block";
                }
                out_chunks.clear();
                return false;
            }
            const idx_t off = seg->GetBlockOffset();
            const idx_t blk_sz = seg->GetBlockManager().GetBlockSize();
            if (off >= blk_sz) {
                if (fail_reason) {
                    *fail_reason = "DuckDB floating-point block offset out of bounds";
                }
                out_chunks.clear();
                return false;
            }
            const idx_t seg_sz = std::min<idx_t>(seg->SegmentSize(), blk_sz - off);
            const uint64_t raw_bytes = static_cast<uint64_t>(scount) * width;
            if (raw_bytes > static_cast<uint64_t>(seg_sz)) {
                if (fail_reason) {
                    *fail_reason = "DuckDB floating-point payload exceeds segment bounds";
                }
                out_chunks.clear();
                return false;
            }
            blk.CommitTo(guard->owner);
            const uint8_t *base = blk.block_data + off;
            if (blk.used_direct) {
                DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(raw_bytes));
            }
            chunk.encoding = StorageEncodingTag::UNCOMPRESSED_FIXED;
            chunk.data_ptr = base;
            chunk.data_bytes = raw_bytes;
            chunk.uncompressed_bytes = raw_bytes;
        }

        chunk.pin_handle = guard;
        out_chunks.push_back(chunk);
        rg_rows_read += scount;
    }

    if (rg_rows_read != rg_count) {
        if (fail_reason) {
            *fail_reason = "DuckDB floating-point segments did not cover RowGroup row count";
        }
        out_chunks.clear();
        return false;
    }
    return true;
}

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace

struct DuckDBSegmentAdapter::Impl {
#ifdef TENZZA_PACKED_VARCHAR_130
    ClientContext *ctx;
    DuckTableEntry *table;
    TableScanState hold_scan_state;
    RowGroupCollection *collection;
    std::vector<RowGroup *> row_groups;
    std::vector<LogicalType> col_types;
    std::vector<StorageIndex> col_storage_indices;
    std::shared_ptr<DirectReadOnlyFileView> direct_view;
    BlockManager *direct_bm;

    Impl() : ctx(nullptr), table(nullptr), collection(nullptr), direct_bm(nullptr) {}
#endif
};

DuckDBSegmentAdapter::DuckDBSegmentAdapter()
    : table_identity_hash_(0ULL),
      total_row_count_(0ULL),
      col_count_(0u),
      block_count_(0u),
      impl_(new Impl()) {}

DuckDBSegmentAdapter::~DuckDBSegmentAdapter() {}

bool DuckDBSegmentAdapter::SupportsDirectGpuCompressed() const {
#ifdef TENZZA_PACKED_VARCHAR_130
    return impl_ && impl_->table != nullptr;
#else
    return false;
#endif
}

bool DuckDBSegmentAdapter::HasDirectFileView() const {
#ifdef TENZZA_PACKED_VARCHAR_130
    return impl_ && impl_->direct_view != nullptr && impl_->direct_bm != nullptr &&
           !impl_->direct_view->IsIneligible();
#else
    return false;
#endif
}

bool DuckDBSegmentAdapter::WasServedByDirectFileView(const StorageChunkView &chunk) {
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!chunk.pin_handle) {
        return false;
    }
    const DuckDBPinGuard *guard = dynamic_cast<const DuckDBPinGuard *>(chunk.pin_handle.get());
    return guard != nullptr && guard->served_by_direct_view;
#else
    (void)chunk;
    return false;
#endif
}

std::shared_ptr<DuckDBSegmentAdapter> DuckDBSegmentAdapter::Create(
    ClientContext &ctx, DuckTableEntry &dt, std::string *fail_reason) {
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!dt.ParentCatalog().GetAttached().IsReadOnly() ||
        !IsReadOnlyCheckpointedTableForSegments(ctx, dt)) {
        if (fail_reason) {
            *fail_reason = "DuckDB table is not a read-only checkpointed local persistent table";
        }
        return std::shared_ptr<DuckDBSegmentAdapter>();
    }

    const ColumnList &cols = dt.GetColumns();
    const idx_t phys_cols = cols.PhysicalColumnCount();
    if (phys_cols == 0) {
        if (fail_reason) {
            *fail_reason = "DuckDB table has zero physical columns";
        }
        return std::shared_ptr<DuckDBSegmentAdapter>();
    }

    std::shared_ptr<DuckDBSegmentAdapter> adapter(new DuckDBSegmentAdapter());
    adapter->impl_->ctx = &ctx;
    adapter->impl_->table = &dt;
    adapter->col_count_ = static_cast<uint32_t>(phys_cols);
    adapter->total_row_count_ = TenzzaGetTableTotalRows(ctx, dt);

    adapter->impl_->col_types.reserve(static_cast<size_t>(phys_cols));
    adapter->impl_->col_storage_indices.reserve(static_cast<size_t>(phys_cols));
    for (idx_t c = 0; c < phys_cols; ++c) {
        const ColumnDefinition &col = cols.GetColumn(PhysicalIndex(c));
        adapter->impl_->col_types.push_back(col.Type());
        adapter->impl_->col_storage_indices.push_back(StorageIndex(c));
    }

    // Acquire zero-copy DirectReadOnlyFileView (POSIX mmap fast path, fail-closed to BufferManager::Pin).
    adapter->impl_->direct_view = DirectReadOnlyFileView::AcquireForAttached(
        dt.ParentCatalog().GetAttached(), &adapter->impl_->direct_bm);

    // Hold a TableScanState checkpoint lock and collect committed RowGroup pointers.
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);
    vector<StorageIndex> init_col_ids;
    init_col_ids.push_back(StorageIndex(0));
    dt.GetStorage().InitializeScan(ctx, tx, adapter->impl_->hold_scan_state, init_col_ids, nullptr);
    RowGroup *rg0 = adapter->impl_->hold_scan_state.table_state.row_group;
    if (rg0 != nullptr) {
        adapter->impl_->collection = &rg0->GetCollection();
        for (int64_t rg_idx = 0;; ++rg_idx) {
            RowGroup *rg = adapter->impl_->collection->GetRowGroup(rg_idx);
            if (!rg) {
                break;
            }
            adapter->impl_->row_groups.push_back(rg);
        }
    }
    adapter->block_count_ = static_cast<uint32_t>(adapter->impl_->row_groups.size());

    // Deterministic 64-bit table identity hash over DB path, schema, table name, and row count.
    const std::string db_path = dt.ParentCatalog().GetAttached().GetStorageManager().GetDBPath();
    const std::string schema_name = dt.schema.name;
    const std::string table_name = dt.name;
    uint64_t h = 14695981039346656037ULL;
    h = Fnv1a64Update(h, db_path.data(), db_path.size());
    h = Fnv1a64Update(h, schema_name.data(), schema_name.size());
    h = Fnv1a64Update(h, table_name.data(), table_name.size());
    h = Fnv1a64Update(h, &adapter->total_row_count_, sizeof(adapter->total_row_count_));
    adapter->table_identity_hash_ = h;
    return adapter;
#else
    (void)ctx;
    (void)dt;
    if (fail_reason) {
        *fail_reason = "DuckDBSegmentAdapter requires DuckDB 1.3.0 (TENZZA_PACKED_VARCHAR_130)";
    }
    return std::shared_ptr<DuckDBSegmentAdapter>();
#endif
}

bool DuckDBSegmentAdapter::GetBlockStats(uint32_t rg_idx, uint32_t col_idx,
                                         StorageBlockStats &out) const {
    out = StorageBlockStats();
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!impl_ || rg_idx >= impl_->row_groups.size() || col_idx >= impl_->col_types.size()) {
        return false;
    }
    RowGroup *rg = impl_->row_groups[rg_idx];
    if (!rg) {
        return false;
    }
    const idx_t rg_count = rg->count.load();
    out.row_start = static_cast<uint64_t>(rg->start);
    out.row_count = static_cast<uint32_t>(rg_count);
    out.committed_exact = (rg->GetCommittedRowCount() == rg_count);

    const LogicalType &col_type = impl_->col_types[col_idx];
    const PhysicalType pt = col_type.InternalType();
    out.is_floating = (pt == PhysicalType::FLOAT || pt == PhysicalType::DOUBLE);

    // Pure metadata probe: zero data block pins!
    unique_ptr<BaseStatistics> stats =
        rg->GetStatistics(impl_->col_storage_indices[col_idx].GetPrimaryIndex());
    if (!stats) {
        out.has_null = true;
        out.all_null = false;
        return true;
    }

    out.has_null = stats->CanHaveNull();
    out.all_null = (!stats->CanHaveNoNull() && out.row_count > 0u);
    if (out.all_null || stats->GetStatsType() != StatisticsType::NUMERIC_STATS ||
        !NumericStats::HasMinMax(*stats) || stats->GetType().InternalType() != pt) {
        return true;
    }

    switch (pt) {
    case PhysicalType::INT8:
        out.min_i64 = static_cast<int64_t>(NumericStats::GetMin<int8_t>(*stats));
        out.max_i64 = static_cast<int64_t>(NumericStats::GetMax<int8_t>(*stats));
        out.has_min_max = (out.min_i64 <= out.max_i64);
        break;
    case PhysicalType::INT16:
        out.min_i64 = static_cast<int64_t>(NumericStats::GetMin<int16_t>(*stats));
        out.max_i64 = static_cast<int64_t>(NumericStats::GetMax<int16_t>(*stats));
        out.has_min_max = (out.min_i64 <= out.max_i64);
        break;
    case PhysicalType::INT32:
        out.min_i64 = static_cast<int64_t>(NumericStats::GetMin<int32_t>(*stats));
        out.max_i64 = static_cast<int64_t>(NumericStats::GetMax<int32_t>(*stats));
        out.has_min_max = (out.min_i64 <= out.max_i64);
        break;
    case PhysicalType::INT64:
        out.min_i64 = NumericStats::GetMin<int64_t>(*stats);
        out.max_i64 = NumericStats::GetMax<int64_t>(*stats);
        out.has_min_max = (out.min_i64 <= out.max_i64);
        break;
    case PhysicalType::UINT8:
        out.min_i64 = static_cast<int64_t>(NumericStats::GetMin<uint8_t>(*stats));
        out.max_i64 = static_cast<int64_t>(NumericStats::GetMax<uint8_t>(*stats));
        out.has_min_max = (out.min_i64 <= out.max_i64);
        break;
    case PhysicalType::UINT16:
        out.min_i64 = static_cast<int64_t>(NumericStats::GetMin<uint16_t>(*stats));
        out.max_i64 = static_cast<int64_t>(NumericStats::GetMax<uint16_t>(*stats));
        out.has_min_max = (out.min_i64 <= out.max_i64);
        break;
    case PhysicalType::UINT32:
        out.min_i64 = static_cast<int64_t>(NumericStats::GetMin<uint32_t>(*stats));
        out.max_i64 = static_cast<int64_t>(NumericStats::GetMax<uint32_t>(*stats));
        out.has_min_max = (out.min_i64 <= out.max_i64);
        break;
    case PhysicalType::UINT64: {
        const uint64_t mn = NumericStats::GetMin<uint64_t>(*stats);
        const uint64_t mx = NumericStats::GetMax<uint64_t>(*stats);
        const uint64_t lim = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        if (mn <= mx && mx <= lim) {
            out.min_i64 = static_cast<int64_t>(mn);
            out.max_i64 = static_cast<int64_t>(mx);
            out.has_min_max = true;
        }
        break;
    }
    case PhysicalType::FLOAT: {
        const float mn = NumericStats::GetMin<float>(*stats);
        const float mx = NumericStats::GetMax<float>(*stats);
        if (!std::isnan(mn) && !std::isnan(mx) && mn <= mx) {
            out.min_f64 = static_cast<double>(mn);
            out.max_f64 = static_cast<double>(mx);
            out.has_min_max = true;
        }
        break;
    }
    case PhysicalType::DOUBLE: {
        const double mn = NumericStats::GetMin<double>(*stats);
        const double mx = NumericStats::GetMax<double>(*stats);
        if (!std::isnan(mn) && !std::isnan(mx) && mn <= mx) {
            out.min_f64 = mn;
            out.max_f64 = mx;
            out.has_min_max = true;
        }
        break;
    }
    default:
        break;
    }
    return true;
#else
    (void)rg_idx;
    (void)col_idx;
    return false;
#endif
}

bool DuckDBSegmentAdapter::PinCompressedSegment(uint32_t rg_idx, uint32_t col_idx,
                                                std::vector<StorageChunkView> &out_chunks,
                                                std::string *fail_reason) const {
    out_chunks.clear();
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!impl_ || !impl_->ctx || !impl_->table || !impl_->collection ||
        rg_idx >= impl_->row_groups.size() || col_idx >= impl_->col_types.size()) {
        if (fail_reason) {
            *fail_reason = "DuckDB RowGroup or column index out of range";
        }
        return false;
    }

    RowGroup *rg = impl_->row_groups[rg_idx];
    if (!rg) {
        if (fail_reason) {
            *fail_reason = "null DuckDB RowGroup pointer";
        }
        return false;
    }
    const idx_t rg_count = rg->count.load();
    if (rg->GetCommittedRowCount() != rg_count) {
        if (fail_reason) {
            *fail_reason = "DuckDB RowGroup has uncommitted or deleted rows";
        }
        return false;
    }
    if (rg_count == 0) {
        return true;
    }

    const LogicalType &col_type = impl_->col_types[col_idx];
    const StorageIndex col_storage_idx = impl_->col_storage_indices[col_idx];
    const idx_t col_primary_idx = col_storage_idx.GetPrimaryIndex();

    vector<StorageIndex> col_ids;
    col_ids.push_back(col_storage_idx);
    TableScanState rg_scan;
    rg_scan.Initialize(col_ids, *impl_->ctx, nullptr);
    if (!RowGroupCollection::InitializeScanInRowGroup(rg_scan.table_state, *impl_->collection, *rg,
                                                      0, rg->start + rg_count)) {
        if (fail_reason) {
            *fail_reason = "failed to initialize DuckDB RowGroup scan state";
        }
        return false;
    }
    ColumnScanState &col_scan = rg_scan.table_state.column_scans[0];

    std::shared_ptr<DuckDBPinGuard> guard(new DuckDBPinGuard());
    guard->owner.direct_view = impl_->direct_view;
    guard->owner.direct_block_manager = impl_->direct_bm;
    guard->owner.direct_view_resolved = true;

    uint8_t src_w = 0u;
    uint8_t is_signed = 1u;
    if (ResolveFixedLogicalType(col_type, src_w, is_signed)) {
        FixedCompSegmentBatch batch;
        batch.owner.direct_view = impl_->direct_view;
        batch.owner.direct_block_manager = impl_->direct_bm;
        batch.owner.direct_view_resolved = true;

        if (!ReadPersistentFixedRowGroupSegments(rg, col_primary_idx, col_type, col_scan,
                                                 static_cast<uint64_t>(rg->start), batch)) {
            if (fail_reason) {
                *fail_reason = DiagnoseColumnScanFailure(col_scan, false);
            }
            return false;
        }
        guard->owner.AppendFrom(batch.owner);
        guard->served_by_direct_view =
            (impl_->direct_view != nullptr && !impl_->direct_view->IsIneligible() &&
             guard->owner.pins.empty());

        out_chunks.reserve(batch.segs.size());
        for (size_t i = 0; i < batch.segs.size(); ++i) {
            const TenzzaFixedCompSegInput &s = batch.segs[i];
            StorageChunkView chunk;
            chunk.row_start = s.row_start;
            chunk.row_count = s.row_count;
            chunk.outer_codec = TENZZA_CODEC_NONE;
            chunk.value_width_bytes = s.src_width;
            chunk.is_signed = (s.is_signed != 0u);
            chunk.is_floating = false;
            chunk.seg_has_null = (s.seg_has_null != 0u);
            chunk.validity = MapValidity(s.valid_kind, s.valid_bytes, s.valid_bits_ptr);

            switch (s.encoding) {
            case TENZZA_FIXED_SEG_CONST_VAL:
                chunk.encoding = StorageEncodingTag::CONSTANT;
                chunk.const_i64 = s.const_val;
                break;
            case TENZZA_FIXED_SEG_CONST_ALL_NULL:
                chunk.encoding = StorageEncodingTag::CONSTANT;
                chunk.validity.encoding = StorageValidityEncoding::ALL_NULL;
                chunk.seg_has_null = true;
                break;
            case TENZZA_FIXED_SEG_RLE:
                chunk.encoding = StorageEncodingTag::RLE;
                chunk.data_ptr = s.payload_ptr;
                chunk.data_bytes = s.payload_bytes;
                chunk.uncompressed_bytes = s.payload_bytes;
                chunk.aux_off = s.aux_off;
                chunk.entry_count = s.entry_count;
                break;
            case TENZZA_FIXED_SEG_BITPACKING:
                chunk.encoding = ClassifyBitpackingEncoding(s);
                chunk.data_ptr = s.payload_ptr;
                chunk.data_bytes = s.payload_bytes;
                chunk.uncompressed_bytes = s.payload_bytes;
                chunk.aux_off = s.aux_off;
                chunk.entry_count = s.entry_count;
                break;
            case TENZZA_FIXED_SEG_UNCOMPRESSED:
                chunk.encoding = StorageEncodingTag::UNCOMPRESSED_FIXED;
                chunk.data_ptr = s.payload_ptr;
                chunk.data_bytes = s.payload_bytes;
                chunk.uncompressed_bytes = s.payload_bytes;
                break;
            default:
                if (fail_reason) {
                    *fail_reason = "unsupported DuckDB fixed segment encoding";
                }
                out_chunks.clear();
                return false;
            }
            chunk.pin_handle = guard;
            out_chunks.push_back(chunk);
        }
        return true;
    }

    if (col_type.InternalType() == PhysicalType::FLOAT ||
        col_type.InternalType() == PhysicalType::DOUBLE) {
        if (!PinFloatOrDoubleRowGroup(rg, col_primary_idx, col_type, col_scan, guard, out_chunks,
                                      fail_reason)) {
            return false;
        }
        guard->served_by_direct_view =
            (impl_->direct_view != nullptr && !impl_->direct_view->IsIneligible() &&
             guard->owner.pins.empty());
        return true;
    }

    if (col_type.InternalType() == PhysicalType::VARCHAR) {
        VarcharNativeSegmentBatch batch;
        batch.owner.direct_view = impl_->direct_view;
        batch.owner.direct_block_manager = impl_->direct_bm;
        batch.owner.direct_view_resolved = true;

        // Strict fail-closed on >4 KB overflow VARCHAR (allow_overflow_seg_fallback = false).
        if (!ReadPersistentVarcharRowGroupSegments(rg, col_primary_idx, col_scan,
                                                   static_cast<uint64_t>(rg->start), batch,
                                                   /*allow_overflow_seg_fallback=*/false)) {
            if (fail_reason) {
                *fail_reason = DiagnoseColumnScanFailure(col_scan, true);
            }
            return false;
        }
        guard->owner.AppendFrom(batch.owner);
        guard->fsst_syms.AppendFrom(batch.fsst_syms);
        guard->served_by_direct_view =
            (impl_->direct_view != nullptr && !impl_->direct_view->IsIneligible() &&
             guard->owner.pins.empty());

        out_chunks.reserve(batch.segs.size());
        for (size_t i = 0; i < batch.segs.size(); ++i) {
            const TenzzaVarcharNativeSegInput &s = batch.segs[i];
            StorageChunkView chunk;
            chunk.row_start = s.row_start;
            chunk.row_count = s.row_count;
            chunk.outer_codec = TENZZA_CODEC_NONE;
            chunk.value_width_bytes = 0u;
            chunk.is_signed = false;
            chunk.is_floating = false;
            chunk.seg_has_null = (s.seg_has_null != 0u);
            chunk.bit_width = s.bit_width;
            chunk.has_symtable = s.has_symtable;
            chunk.entry_count = s.num_entries;
            chunk.empty_code = s.empty_code;
            chunk.data_ptr = s.packed_ptr;
            chunk.data_bytes = s.packed_bytes;
            chunk.uncompressed_bytes = s.packed_bytes;
            chunk.idx_ptr = s.idx_ptr;
            chunk.idx_count = s.idx_count;
            chunk.bytes_ptr = s.bytes_ptr;
            chunk.bytes_len = s.bytes_len;
            chunk.fsst_sym_table = s.fsst_sym_table;
            chunk.fsst_sym_len = s.fsst_sym_len;
            chunk.fsst_sym_utf8_len = s.fsst_sym_utf8_len;
            chunk.fsst_sym_has_nl = s.fsst_sym_has_nl;
            chunk.validity = MapValidity(s.valid_kind, s.valid_bytes, s.valid_bits_ptr);

            switch (s.encoding) {
            case TENZZA_VNATIVE_SEG_LOCAL_DICT:
                chunk.encoding = StorageEncodingTag::LOCAL_DICT;
                break;
            case TENZZA_VNATIVE_SEG_FSST:
                chunk.encoding = StorageEncodingTag::FSST;
                break;
            case TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK:
                chunk.encoding = StorageEncodingTag::UNCOMPRESSED_VARCHAR_BACKWARDS;
                break;
            default:
                if (fail_reason) {
                    *fail_reason = "unsupported DuckDB VARCHAR segment encoding";
                }
                out_chunks.clear();
                return false;
            }
            chunk.pin_handle = guard;
            out_chunks.push_back(chunk);
        }
        return true;
    }

    if (fail_reason) {
        *fail_reason = "unsupported DuckDB column logical type: " + col_type.ToString();
    }
    return false;
#else
    (void)rg_idx;
    (void)col_idx;
    if (fail_reason) {
        *fail_reason = "DuckDBSegmentAdapter requires DuckDB 1.3.0 (TENZZA_PACKED_VARCHAR_130)";
    }
    return false;
#endif
}

} // namespace tenzza
} // namespace duckdb

// ============================================================================
// Standalone C++11 Unit Test Executable (TENZZA_STORAGE_ADAPTERS_TEST_MAIN)
// ============================================================================

#ifdef TENZZA_STORAGE_ADAPTERS_TEST_MAIN

#include "duckdb.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "parquet_types.h"
#include "storage/parquet_direct_adapter.hpp"
#include "thrift/protocol/TCompactProtocol.h"
#include "thrift/transport/TVirtualTransport.h"

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] line " << __LINE__ << ": " << (msg) << std::endl;             \
            ++g_failures;                                                                      \
            return;                                                                            \
        }                                                                                      \
    } while (0)

std::string MakeTempDir() {
    char tmpl[] = "/tmp/tenzza_storage_test_XXXXXX";
    char *dir = ::mkdtemp(tmpl);
    return dir ? std::string(dir) : std::string();
}

void WriteRawFile(const std::string &path, const void *data, size_t len) {
    FILE *fp = std::fopen(path.c_str(), "wb");
    if (fp) {
        if (len > 0u) {
            std::fwrite(data, 1u, len, fp);
        }
        std::fclose(fp);
    }
}

class WriteBufferTransport
    : public apache::thrift::transport::TVirtualTransport<WriteBufferTransport> {
public:
    bool isOpen() const override { return true; }
    void write(const uint8_t *buf, uint32_t len) {
        if (len > 0u) {
            out_.insert(out_.end(), buf, buf + len);
        }
    }
    const std::vector<uint8_t> &Bytes() const { return out_; }

private:
    std::vector<uint8_t> out_;
};

void WriteSyntheticParquet(const std::string &path,
                           const duckdb_parquet::FileMetaData &meta,
                           const char magic[4]) {
    std::shared_ptr<WriteBufferTransport> sink(new WriteBufferTransport());
    apache::thrift::protocol::TCompactProtocolT<WriteBufferTransport> proto(sink);
    meta.write(&proto);
    const std::vector<uint8_t> &footer = sink->Bytes();
    const uint32_t footer_len = static_cast<uint32_t>(footer.size());

    std::vector<uint8_t> bytes;
    bytes.insert(bytes.end(), magic, magic + 4);
    bytes.insert(bytes.end(), footer.begin(), footer.end());
    const uint8_t *fl = reinterpret_cast<const uint8_t *>(&footer_len);
    bytes.insert(bytes.end(), fl, fl + 4);
    bytes.insert(bytes.end(), magic, magic + 4);
    WriteRawFile(path, bytes.data(), bytes.size());
}

void TestAsyncIoTransports(const std::string &tmp_dir) {
    using namespace duckdb::tenzza;
    const std::string data_path = tmp_dir + "/io_payload.bin";
    const size_t total_len = 262144u;
    std::vector<uint8_t> payload(total_len);
    for (size_t i = 0; i < total_len; ++i) {
        payload[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    WriteRawFile(data_path, payload.data(), payload.size());

    const int fd = ::open(data_path.c_str(), O_RDONLY);
    CHECK_TRUE(fd >= 0, "open io_payload.bin");

    const char *modes[4] = {"pread", "io_uring", "gds", ""};
    for (int m = 0; m < 4; ++m) {
        if (modes[m][0] == '\0') {
            ::unsetenv("TENZZA_IO_TRANSPORT");
        } else {
            ::setenv("TENZZA_IO_TRANSPORT", modes[m], 1);
        }
        std::shared_ptr<AsyncIoTransport> io = CreateBestAsyncIoTransport(data_path);
        CHECK_TRUE(io != nullptr, "CreateBestAsyncIoTransport returned null");
        if (std::strcmp(modes[m], "pread") == 0) {
            CHECK_TRUE(io->Kind() == IoTransportKind::PREAD, "forced pread must select PREAD");
        }

        // Single-range read
        std::vector<uint8_t> single(4096u, 0u);
        std::string err;
        CHECK_TRUE(io->ReadRange(fd, 12345ULL, single.size(), single.data(), false, &err),
                   "ReadRange single failed: " + err);
        CHECK_TRUE(std::memcmp(single.data(), payload.data() + 12345u, single.size()) == 0,
                   "ReadRange single payload mismatch");

        // Multi-range batch read (20 slices)
        std::vector<std::vector<uint8_t> > bufs(20u);
        std::vector<IoReadRequest> reqs(20u);
        for (size_t i = 0; i < reqs.size(); ++i) {
            const size_t off = i * 11000u + 7u;
            const size_t len = 4000u + (i * 137u);
            bufs[i].assign(len, 0u);
            reqs[i].fd = fd;
            reqs[i].file_offset = static_cast<uint64_t>(off);
            reqs[i].byte_length = static_cast<uint64_t>(len);
            reqs[i].dst_buffer = bufs[i].data();
            reqs[i].dst_is_device = false;
        }
        CHECK_TRUE(io->ReadBatch(reqs, &err), "ReadBatch failed: " + err);
        for (size_t i = 0; i < reqs.size(); ++i) {
            const size_t off = static_cast<size_t>(reqs[i].file_offset);
            CHECK_TRUE(std::memcmp(bufs[i].data(), payload.data() + off, bufs[i].size()) == 0,
                       "ReadBatch payload mismatch");
        }

        // Unexpected EOF must fail closed cleanly
        std::vector<uint8_t> eof_buf(1024u, 0u);
        CHECK_TRUE(!io->ReadRange(fd, total_len - 100ULL, 1024ULL, eof_buf.data(), false, &err),
                   "EOF read must fail");

        // Device destination without native GDS must fail closed cleanly
        if (io->Kind() != IoTransportKind::GDS) {
            CHECK_TRUE(!io->ReadRange(fd, 0ULL, 64ULL, single.data(), true, &err),
                       "host transport must reject device destination");
        }
    }

    ::unsetenv("TENZZA_IO_TRANSPORT");
    ::close(fd);
    std::cout << "[PASS] AsyncIoTransport (pread / io_uring / gds fail-closed)" << std::endl;
}

void TestParquetEligibilityGuards(const std::string &tmp_dir) {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    const char *remote_uris[] = {
        "s3://bucket/data.parquet",
        "http://example.com/data.parquet",
        "https://example.com/data.parquet",
        "gs://bucket/data.parquet",
        "hf://datasets/org/data.parquet",
        "abfs://container/data.parquet",
        "r2://bucket/data.parquet",
        "gcs://bucket/data.parquet",
    };
    for (size_t i = 0; i < sizeof(remote_uris) / sizeof(remote_uris[0]); ++i) {
        ParquetEligibilityRequest req;
        req.file_paths.push_back(remote_uris[i]);
        std::string reason;
        CHECK_TRUE(!ParquetBindEligibilityCheck(req, &reason),
                   std::string("remote URI must be rejected: ") + remote_uris[i]);
        CHECK_TRUE(!reason.empty(), "rejection must provide clear reason");
    }

    // Valid local request passes
    {
        ParquetEligibilityRequest req;
        req.file_paths.push_back(tmp_dir + "/local.parquet");
        req.projected_column_names.push_back("c_int");
        req.projected_column_types.push_back(LogicalType::INTEGER);
        std::string reason;
        CHECK_TRUE(ParquetBindEligibilityCheck(req, &reason),
                   "valid local parquet request should pass: " + reason);
    }

    // hive_partitioning, union_by_name, filename, file_row_number, encrypted
    {
        std::string reason;
        ParquetEligibilityRequest r1;
        r1.file_paths.push_back("/tmp/a.parquet");
        r1.hive_partitioning = true;
        CHECK_TRUE(ParquetBindEligibilityCheck(r1, &reason),
                   "local hive_partitioning should succeed: " + reason);

        ParquetEligibilityRequest r2;
        r2.file_paths.push_back("/tmp/a.parquet");
        r2.union_by_name = true;
        CHECK_TRUE(ParquetBindEligibilityCheck(r2, &reason),
                   "local union_by_name should succeed: " + reason);

        ParquetEligibilityRequest r3;
        r3.file_paths.push_back("/tmp/a.parquet");
        r3.has_filename_column = true;
        CHECK_TRUE(!ParquetBindEligibilityCheck(r3, &reason), "filename virtual col must fail");

        ParquetEligibilityRequest r4;
        r4.file_paths.push_back("/tmp/a.parquet");
        r4.has_file_row_number_column = true;
        CHECK_TRUE(!ParquetBindEligibilityCheck(r4, &reason), "file_row_number must fail");

        ParquetEligibilityRequest r5;
        r5.file_paths.push_back("/tmp/a.parquet");
        r5.encrypted = true;
        CHECK_TRUE(!ParquetBindEligibilityCheck(r5, &reason), "encrypted parquet must fail");
    }

    // Nested LogicalTypes (LIST, STRUCT, MAP, ARRAY, UNION)
    {
        child_list_t<LogicalType> members;
        members.push_back(std::make_pair(std::string("a"), LogicalType::INTEGER));
        std::vector<LogicalType> nested_types;
        nested_types.push_back(LogicalType::LIST(LogicalType::INTEGER));
        nested_types.push_back(LogicalType::STRUCT(members));
        nested_types.push_back(LogicalType::MAP(LogicalType::VARCHAR, LogicalType::INTEGER));
        nested_types.push_back(LogicalType::ARRAY(LogicalType::INTEGER, 4));
        nested_types.push_back(LogicalType::UNION(members));
        for (size_t i = 0; i < nested_types.size(); ++i) {
            ParquetEligibilityRequest req;
            req.file_paths.push_back("/tmp/a.parquet");
            req.projected_column_types.push_back(nested_types[i]);
            std::string reason;
            CHECK_TRUE(!ParquetBindEligibilityCheck(req, &reason),
                       "nested type must fail: " + nested_types[i].ToString());
        }
    }

    // Synthetic PARE encrypted magic, footer_signing_key_metadata, INT96, LZO, deprecated LZ4, BYTE_STREAM_SPLIT
    {
        duckdb_parquet::FileMetaData base_meta;
        base_meta.version = 2;
        base_meta.num_rows = 4;
        duckdb_parquet::SchemaElement root;
        root.name = "schema";
        root.__set_num_children(1);
        duckdb_parquet::SchemaElement leaf;
        leaf.name = "c0";
        leaf.__set_type(duckdb_parquet::Type::INT32);
        leaf.__set_repetition_type(duckdb_parquet::FieldRepetitionType::REQUIRED);
        base_meta.schema.push_back(root);
        base_meta.schema.push_back(leaf);

        duckdb_parquet::RowGroup rg;
        rg.num_rows = 4;
        rg.total_byte_size = 16;
        duckdb_parquet::ColumnChunk cc;
        cc.meta_data.type = duckdb_parquet::Type::INT32;
        cc.meta_data.codec = duckdb_parquet::CompressionCodec::UNCOMPRESSED;
        cc.meta_data.num_values = 4;
        cc.meta_data.data_page_offset = 4;
        cc.meta_data.total_compressed_size = 16;
        cc.meta_data.total_uncompressed_size = 16;
        cc.meta_data.encodings.push_back(duckdb_parquet::Encoding::PLAIN);
        cc.__isset.meta_data = true;
        rg.columns.push_back(cc);
        base_meta.row_groups.push_back(rg);

        // 1. PARE magic
        const std::string pare_path = tmp_dir + "/enc_pare.parquet";
        WriteSyntheticParquet(pare_path, base_meta, "PARE");
        std::string reason;
        CHECK_TRUE(!ParquetDirectAdapter::Open(pare_path, nullptr, &reason),
                   "PARE encrypted parquet must fail closed");

        // 2. Plaintext footer with footer_signing_key_metadata
        duckdb_parquet::FileMetaData enc_meta = base_meta;
        enc_meta.__set_footer_signing_key_metadata("key-id-0");
        const std::string fsk_path = tmp_dir + "/enc_fsk.parquet";
        WriteSyntheticParquet(fsk_path, enc_meta, "PAR1");
        CHECK_TRUE(!ParquetDirectAdapter::Open(fsk_path, nullptr, &reason),
                   "footer_signing_key_metadata must fail closed");

        // 3. INT96 physical type
        duckdb_parquet::FileMetaData int96_meta = base_meta;
        int96_meta.schema[1].__set_type(duckdb_parquet::Type::INT96);
        int96_meta.row_groups[0].columns[0].meta_data.type = duckdb_parquet::Type::INT96;
        const std::string int96_path = tmp_dir + "/int96.parquet";
        WriteSyntheticParquet(int96_path, int96_meta, "PAR1");
        auto ad96 = ParquetDirectAdapter::Open(int96_path, nullptr, &reason);
        CHECK_TRUE(ad96 != nullptr, "INT96 file opens for metadata inspection");
        CHECK_TRUE(!ad96->IsColumnEligible(0u, &reason), "INT96 column must be ineligible");
        std::vector<StorageChunkView> chunks;
        CHECK_TRUE(!ad96->PinCompressedSegment(0u, 0u, chunks, &reason),
                   "INT96 PinCompressedSegment must fail closed");

        // 4. LZO & deprecated LZ4 codecs
        const duckdb_parquet::CompressionCodec::type bad_codecs[2] = {
            duckdb_parquet::CompressionCodec::LZO,
            duckdb_parquet::CompressionCodec::LZ4,
        };
        for (int i = 0; i < 2; ++i) {
            duckdb_parquet::FileMetaData cm = base_meta;
            cm.row_groups[0].columns[0].meta_data.codec = bad_codecs[i];
            const std::string cp = tmp_dir + "/bad_codec_" + std::to_string(i) + ".parquet";
            WriteSyntheticParquet(cp, cm, "PAR1");
            auto ad = ParquetDirectAdapter::Open(cp, nullptr, &reason);
            CHECK_TRUE(ad != nullptr, "bad codec file opens");
            CHECK_TRUE(!ad->IsColumnEligible(0u, &reason), "bad codec must be ineligible");
            CHECK_TRUE(!ad->PinCompressedSegment(0u, 0u, chunks, &reason),
                       "bad codec PinCompressedSegment must fail closed");
        }

        // 5. BYTE_STREAM_SPLIT encoding: eligible on fixed physical types (INT32/INT64/FLOAT/DOUBLE/FLBA),
        //    strictly ineligible on BYTE_ARRAY.
        duckdb_parquet::FileMetaData bss_meta = base_meta;
        bss_meta.row_groups[0].columns[0].meta_data.encodings[0] =
            duckdb_parquet::Encoding::BYTE_STREAM_SPLIT;
        const std::string bss_path = tmp_dir + "/bss.parquet";
        WriteSyntheticParquet(bss_path, bss_meta, "PAR1");
        auto adbss = ParquetDirectAdapter::Open(bss_path, nullptr, &reason);
        CHECK_TRUE(adbss != nullptr, "BYTE_STREAM_SPLIT file opens");
        CHECK_TRUE(adbss->IsColumnEligible(0u, &reason),
                   "BYTE_STREAM_SPLIT on INT32 should be eligible: " + reason);

        duckdb_parquet::FileMetaData bss_ba_meta = bss_meta;
        bss_ba_meta.schema[1].__set_type(duckdb_parquet::Type::BYTE_ARRAY);
        bss_ba_meta.row_groups[0].columns[0].meta_data.type = duckdb_parquet::Type::BYTE_ARRAY;
        const std::string bss_ba_path = tmp_dir + "/bss_byte_array.parquet";
        WriteSyntheticParquet(bss_ba_path, bss_ba_meta, "PAR1");
        auto adbss_ba = ParquetDirectAdapter::Open(bss_ba_path, nullptr, &reason);
        CHECK_TRUE(adbss_ba != nullptr, "BYTE_STREAM_SPLIT BYTE_ARRAY file opens");
        CHECK_TRUE(!adbss_ba->IsColumnEligible(0u, &reason),
                   "BYTE_STREAM_SPLIT on BYTE_ARRAY must remain ineligible");
        CHECK_TRUE(!adbss_ba->PinCompressedSegment(0u, 0u, chunks, &reason),
                   "BYTE_STREAM_SPLIT BYTE_ARRAY PinCompressedSegment must fail closed");
    }

    std::cout << "[PASS] ParquetBindEligibilityCheck & fail-closed guards" << std::endl;
}

void TestParquetRealFiles(const std::string &tmp_dir) {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 4;
    DuckDB db(nullptr, &cfg);
    Connection con(db);

    // 1. Multi-RowGroup UNCOMPRESSED V1 & V2 Parquet with INT32, INT64, FLOAT, DOUBLE,
    //    VARCHAR (dict & plain), DECIMAL(18,2), nullable column, all-null RG, sorted DELTA_BP.
    const char *versions[2] = {"V1", "V2"};
    for (int v = 0; v < 2; ++v) {
        const std::string pq_path =
            tmp_dir + "/real_uncompressed_" + std::string(versions[v]) + ".parquet";
        const bool is_v2 = (v == 1);
        std::ostringstream sql;
        sql << "COPY ("
            << "  SELECT "
            << "    CAST(i AS INTEGER) AS c_i32,"
            << "    CAST(i * 1000000000 AS BIGINT) AS c_i64,"
            << (is_v2 ? "    CAST(((i // 2048) * 16 + (i % 16)) * 0.5 AS FLOAT) AS c_f32,"
                      : "    CAST(i * 0.5 AS FLOAT) AS c_f32,")
            << (is_v2 ? "    CAST(((i // 2048) * 16 + (i % 16)) * 0.25 AS DOUBLE) AS c_f64,"
                      : "    CAST(i * 0.25 AS DOUBLE) AS c_f64,")
            << "    CASE WHEN i % 4 = 0 THEN NULL ELSE CAST(i AS INTEGER) END AS c_nullable,"
            << "    CASE WHEN i < 2048 THEN NULL ELSE CAST(i AS INTEGER) END AS c_rg0_allnull,"
            << "    CASE WHEN i % 5 = 0 THEN NULL ELSE 'cat_' || CAST(i % 7 AS VARCHAR) END AS c_dict_str,"
            << "    CAST(i - 4096 AS DECIMAL(20, 2)) AS c_dec,"
            << "    CAST(i * 3 + 10 AS BIGINT) AS c_sorted"
            << "  FROM range(0, 8192) AS t(i)"
            << ") TO '" << pq_path << "' (FORMAT PARQUET, COMPRESSION UNCOMPRESSED, "
            << "PARQUET_VERSION " << versions[v] << ", ROW_GROUP_SIZE 2048);";
        auto res = con.Query(sql.str());
        CHECK_TRUE(!res->HasError(), "COPY parquet failed: " + res->GetError());

        std::string reason;
        auto adapter = ParquetDirectAdapter::Open(pq_path, nullptr, &reason);
        CHECK_TRUE(adapter != nullptr, "ParquetDirectAdapter::Open failed: " + reason);
        CHECK_TRUE(adapter->BackendKind() == StorageBackendKind::PARQUET, "backend must be PARQUET");
        CHECK_TRUE(adapter->GetTotalRowCount() == 8192ULL, "total_rows == 8192");
        CHECK_TRUE(adapter->GetColumnCount() == 9u, "col_count == 9");
        CHECK_TRUE(adapter->GetBlockCount() == 4u, "block_count (RowGroups) == 4");
        std::cout << "  [info] Parquet " << versions[v]
                  << " footer_parse_ms=" << adapter->FooterParseMilliseconds()
                  << " transport=" << IoTransportKindToName(adapter->TransportKind()) << std::endl;

        // Verify ZoneMap statistics across all 4 RowGroups (zero data page reads!)
        for (uint32_t rg = 0u; rg < 4u; ++rg) {
            StorageBlockStats st_i32;
            CHECK_TRUE(adapter->GetBlockStats(rg, 0u, st_i32), "GetBlockStats c_i32");
            CHECK_TRUE(st_i32.row_start == rg * 2048ULL && st_i32.row_count == 2048u,
                       "rg row range");
            CHECK_TRUE(st_i32.has_min_max && !st_i32.is_floating, "c_i32 has_min_max");
            CHECK_TRUE(st_i32.min_i64 == static_cast<int64_t>(rg * 2048u) &&
                           st_i32.max_i64 == static_cast<int64_t>(rg * 2048u + 2047u),
                       "c_i32 min/max exact");
            CHECK_TRUE(!st_i32.has_null && !st_i32.all_null && st_i32.committed_exact,
                       "c_i32 null flags");

            StorageBlockStats st_f64;
            CHECK_TRUE(adapter->GetBlockStats(rg, 3u, st_f64), "GetBlockStats c_f64");
            CHECK_TRUE(st_f64.has_min_max && st_f64.is_floating, "c_f64 floating min/max");
            const double exp_f64_min = is_v2 ? (rg * 16.0 * 0.25) : (rg * 512.0);
            const double exp_f64_max =
                is_v2 ? ((rg * 16.0 + 15.0) * 0.25) : ((rg * 2048u + 2047u) * 0.25);
            CHECK_TRUE(std::fabs(st_f64.min_f64 - exp_f64_min) < 1e-9 &&
                           std::fabs(st_f64.max_f64 - exp_f64_max) < 1e-9,
                       "c_f64 exact bounds");

            StorageBlockStats st_allnull;
            CHECK_TRUE(adapter->GetBlockStats(rg, 5u, st_allnull), "GetBlockStats c_rg0_allnull");
            if (rg == 0u) {
                CHECK_TRUE(st_allnull.has_null && st_allnull.all_null, "RG 0 must be all_null");
            } else {
                CHECK_TRUE(!st_allnull.has_null && !st_allnull.all_null, "RG >0 non-null");
            }

            StorageBlockStats st_dec;
            CHECK_TRUE(adapter->GetBlockStats(rg, 7u, st_dec), "GetBlockStats c_dec");
            CHECK_TRUE(st_dec.has_min_max, "decimal column must extract min/max");
            CHECK_TRUE(st_dec.min_i64 == (static_cast<int64_t>(rg * 2048) - 4096) * 100 &&
                           st_dec.max_i64 == (static_cast<int64_t>(rg * 2048 + 2047) - 4096) * 100,
                       "decimal unscaled min/max (including negative values) exact");
        }

        // Verify PinCompressedSegment + exact value & NULL decoding on RG 0!
        bool saw_plain = false;
        bool saw_rle_dict = false;
        bool saw_delta_bp = false;
        const ParquetColumnInfo *dec_info = adapter->GetColumnInfo(7u);
        CHECK_TRUE(dec_info != nullptr && dec_info->is_decimal &&
                       dec_info->physical_type == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY,
                   "DECIMAL(20,2) must map to FIXED_LEN_BYTE_ARRAY");
        for (uint32_t col : std::vector<uint32_t>{0u, 1u, 4u, 5u, 6u, 7u, 8u}) {
            std::vector<StorageChunkView> chunks;
            CHECK_TRUE(adapter->PinCompressedSegment(0u, col, chunks, &reason),
                       "PinCompressedSegment failed col=" + std::to_string(col) + ": " + reason);
            CHECK_TRUE(!chunks.empty(), "chunks non-empty");
            uint64_t rows_acc = 0ULL;
            for (size_t p = 0; p < chunks.size(); ++p) {
                if (chunks[p].encoding == StorageEncodingTag::UNCOMPRESSED_FIXED) {
                    saw_plain = true;
                } else if (chunks[p].encoding == StorageEncodingTag::PARQUET_RLE_DICT) {
                    saw_rle_dict = true;
                } else if (chunks[p].encoding == StorageEncodingTag::PARQUET_DELTA_BP) {
                    saw_delta_bp = true;
                }
                CHECK_TRUE(chunks[p].outer_codec == TENZZA_CODEC_NONE, "uncompressed outer_codec");
                if (col == 5u) {
                    CHECK_TRUE(chunks[p].validity.encoding == StorageValidityEncoding::ALL_NULL,
                               "RG 0 c_rg0_allnull must be ALL_NULL");
                }
                if (col == 4u) {
                    CHECK_TRUE(chunks[p].validity.encoding ==
                                   StorageValidityEncoding::PARQUET_DEF_LEVELS_RLE,
                               "c_nullable must use PARQUET_DEF_LEVELS_RLE");
                }
                if (chunks[p].encoding == StorageEncodingTag::PARQUET_RLE_DICT) {
                    ParquetDictionaryPageView dv;
                    CHECK_TRUE(ParquetDirectAdapter::GetDictionaryPageForChunk(chunks[p], dv) &&
                                   dv.present && dv.num_values > 0u,
                               "dictionary page must be attached");
                }

                std::vector<int64_t> vals;
                std::vector<std::string> strs;
                std::vector<uint8_t> valid;
                std::string dec_err;
                CHECK_TRUE(DecodeUncompressedParquetPageForTest(
                               chunks[p], (col == 6u) ? nullptr : &vals,
                               (col == 6u) ? &strs : nullptr, &valid, &dec_err),
                           "DecodeUncompressedParquetPageForTest failed col=" +
                               std::to_string(col) + ": " + dec_err);
                for (uint32_t r = 0u; r < chunks[p].row_count; ++r) {
                    const uint64_t row_id = chunks[p].row_start + r;
                    if (col == 0u) {
                        CHECK_TRUE(valid[r] == 1u && vals[r] == static_cast<int64_t>(row_id),
                                   "c_i32 exact parity");
                    } else if (col == 4u) {
                        const bool exp_valid = (row_id % 4u) != 0u;
                        CHECK_TRUE((valid[r] != 0u) == exp_valid, "c_nullable validity parity");
                        if (exp_valid) {
                            CHECK_TRUE(vals[r] == static_cast<int64_t>(row_id),
                                       "c_nullable value parity");
                        }
                    } else if (col == 6u) {
                        const bool exp_valid = (row_id % 5u) != 0u;
                        CHECK_TRUE((valid[r] != 0u) == exp_valid, "c_dict_str validity parity");
                        if (exp_valid) {
                            const std::string exp =
                                "cat_" + std::to_string(static_cast<unsigned>(row_id % 7u));
                            CHECK_TRUE(strs[r] == exp, "c_dict_str value parity");
                        }
                    } else if (col == 7u) {
                        CHECK_TRUE(valid[r] == 1u &&
                                       vals[r] == (static_cast<int64_t>(row_id) - 4096) * 100,
                                   "c_dec unscaled parity");
                    } else if (col == 8u) {
                        CHECK_TRUE(valid[r] == 1u &&
                                       vals[r] == static_cast<int64_t>(row_id * 3ULL + 10ULL),
                                   "c_sorted parity");
                    }
                }
                rows_acc += chunks[p].row_count;
            }
            CHECK_TRUE(rows_acc == 2048ULL, "sum of page row_counts == RG num_rows");
        }
        CHECK_TRUE(saw_plain, "expected at least one PLAIN column");
        CHECK_TRUE(saw_rle_dict, "expected at least one PARQUET_RLE_DICT column");
        if (v == 1) {
            CHECK_TRUE(saw_delta_bp, "expected PARQUET_DELTA_BP on V2 integer column");
        }
    }

    // 2. Verify outer codecs: SNAPPY, LZ4_RAW, ZSTD, GZIP (and BROTLI fail-closed!)
    struct CodecCase {
        const char *sql_codec;
        TenzzaBlockCodecKind expected_codec;
        bool should_succeed;
    };
    const CodecCase cases[] = {
        {"SNAPPY", TENZZA_CODEC_SNAPPY, true},
        {"LZ4_RAW", TENZZA_CODEC_LZ4_RAW, true},
        {"ZSTD", TENZZA_CODEC_ZSTD, true},
        {"GZIP", TENZZA_CODEC_GZIP, true},
        {"BROTLI", TENZZA_CODEC_NONE, false},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const std::string cp = tmp_dir + "/codec_" + std::string(cases[i].sql_codec) + ".parquet";
        std::ostringstream sql;
        sql << "COPY (SELECT CAST(i AS BIGINT) AS c0, 'val_' || CAST(i % 10 AS VARCHAR) AS c1 "
            << "FROM range(0, 2000) AS t(i)) TO '" << cp
            << "' (FORMAT PARQUET, COMPRESSION " << cases[i].sql_codec << ");";
        auto res = con.Query(sql.str());
        CHECK_TRUE(!res->HasError(), "COPY codec parquet failed: " + res->GetError());

        std::string reason;
        auto adapter = ParquetDirectAdapter::Open(cp, nullptr, &reason);
        CHECK_TRUE(adapter != nullptr, "Open codec parquet failed: " + reason);
        std::vector<StorageChunkView> chunks;
        const bool ok = adapter->PinCompressedSegment(0u, 0u, chunks, &reason);
        CHECK_TRUE(ok == cases[i].should_succeed,
                   std::string("codec ") + cases[i].sql_codec + " unexpected Pin result");
        if (cases[i].should_succeed) {
            CHECK_TRUE(!chunks.empty() && chunks[0].outer_codec == cases[i].expected_codec,
                       std::string("codec ") + cases[i].sql_codec + " outer_codec mismatch");
            CHECK_TRUE(chunks[0].data_bytes > 0u && chunks[0].uncompressed_bytes > 0u,
                       "compressed page bytes must be populated");
        }
    }

    // 3. Real nested Parquet columns (LIST, STRUCT, MAP) must fail closed in PinCompressedSegment
    {
        const std::string np = tmp_dir + "/nested.parquet";
        auto res = con.Query(
            "COPY (SELECT [1, 2, 3] AS c_list, {'a': 1, 'b': 2} AS c_struct, "
            "MAP {'k': 10} AS c_map FROM range(0, 10)) TO '" +
            np + "' (FORMAT PARQUET);");
        CHECK_TRUE(!res->HasError(), "COPY nested parquet failed: " + res->GetError());
        std::string reason;
        auto adapter = ParquetDirectAdapter::Open(np, nullptr, &reason);
        CHECK_TRUE(adapter != nullptr, "Open nested parquet failed");
        for (uint32_t c = 0u; c < adapter->GetColumnCount(); ++c) {
            CHECK_TRUE(!adapter->IsColumnEligible(c, &reason),
                       "nested leaf column must be ineligible");
            std::vector<StorageChunkView> chunks;
            CHECK_TRUE(!adapter->PinCompressedSegment(0u, c, chunks, &reason),
                       "nested column PinCompressedSegment must fail closed");
        }
    }

    std::cout << "[PASS] ParquetDirectAdapter (V1/V2, codecs, dict, delta, def-levels, ZoneMap)"
              << std::endl;
}

void TestDuckDB130Adapter(const std::string &tmp_dir) {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    const std::string db_path = tmp_dir + "/segments_130.duckdb";
    {
        DBConfig cfg;
        cfg.options.maximum_threads = 4;
        DuckDB db(db_path, &cfg);
        Connection con(db);

        // Create tables with explicit DuckDB 1.3.0 compressions and checkpoint to persistent blocks.
        CHECK_TRUE(!con.Query(
                          "CREATE TABLE t_const (x INTEGER);"
                          "INSERT INTO t_const SELECT 42 FROM range(0, 5000);"
                          "CHECKPOINT;")
                        ->HasError(),
                   "create t_const");

        CHECK_TRUE(!con.Query(
                          "PRAGMA force_compression = 'rle';"
                          "CREATE TABLE t_rle (x INTEGER);"
                          "INSERT INTO t_rle SELECT CAST(i // 500 AS INTEGER) FROM range(0, 5000) AS t(i);"
                          "CHECKPOINT;")
                        ->HasError(),
                   "create t_rle");

        CHECK_TRUE(!con.Query(
                          "PRAGMA force_compression = 'bitpacking';"
                          "CREATE TABLE t_bp (x INTEGER);"
                          "INSERT INTO t_bp SELECT CAST(i AS INTEGER) FROM range(0, 5000) AS t(i);"
                          "CHECKPOINT;")
                        ->HasError(),
                   "create t_bp");

        CHECK_TRUE(!con.Query(
                          "PRAGMA force_compression = 'uncompressed';"
                          "CREATE TABLE t_uncomp (x BIGINT, s VARCHAR);"
                          "INSERT INTO t_uncomp SELECT i, 'row_' || CAST(i AS VARCHAR) "
                          "FROM range(0, 5000) AS t(i);"
                          "CHECKPOINT;")
                        ->HasError(),
                   "create t_uncomp");

        CHECK_TRUE(!con.Query(
                          "PRAGMA force_compression = 'dictionary';"
                          "CREATE TABLE t_dict (s VARCHAR);"
                          "INSERT INTO t_dict SELECT 'bucket_' || CAST(i % 16 AS VARCHAR) "
                          "FROM range(0, 5000) AS t(i);"
                          "CHECKPOINT;")
                        ->HasError(),
                   "create t_dict");

        CHECK_TRUE(!con.Query(
                          "PRAGMA force_compression = 'fsst';"
                          "CREATE TABLE t_fsst (s VARCHAR);"
                          "INSERT INTO t_fsst SELECT "
                          "'https://prefix.example.org/resource/segment/' || CAST(i AS VARCHAR) "
                          "FROM range(0, 5000) AS t(i);"
                          "CHECKPOINT;")
                        ->HasError(),
                   "create t_fsst");

        CHECK_TRUE(!con.Query(
                          "PRAGMA force_compression = 'alp';"
                          "CREATE TABLE t_alp (d DOUBLE);"
                          "INSERT INTO t_alp SELECT CAST(i AS DOUBLE) * 0.125 FROM range(0, 5000) AS t(i);"
                          "CHECKPOINT;")
                        ->HasError(),
                   "create t_alp");

        CHECK_TRUE(!con.Query(
                          "PRAGMA force_compression = 'uncompressed';"
                          "CREATE TABLE t_overflow (s VARCHAR);"
                          "INSERT INTO t_overflow SELECT repeat('A', 6000) FROM range(0, 10);"
                          "CHECKPOINT;")
                        ->HasError(),
                   "create t_overflow");

        // Writable connection must fail closed in DuckDBSegmentAdapter::Create!
        con.BeginTransaction();
        auto &cat = Catalog::GetEntry<TableCatalogEntry>(
            *con.context, INVALID_CATALOG, DEFAULT_SCHEMA, "t_bp");
        std::string reason;
        auto bad = DuckDBSegmentAdapter::Create(*con.context, cat.Cast<DuckTableEntry>(), &reason);
        CHECK_TRUE(!bad, "writable DuckDB connection must fail closed");
        con.Rollback();
    }

    // Reopen strictly READ_ONLY and verify DirectReadOnlyFileView + every encoding + fail-closed!
    DBConfig ro_cfg;
    ro_cfg.options.maximum_threads = 4;
    ro_cfg.options.access_mode = AccessMode::READ_ONLY;
    DuckDB ro_db(db_path, &ro_cfg);
    Connection ro_con(ro_db);
    ro_con.BeginTransaction();

    auto open_adapter = [&](const char *tbl) -> std::shared_ptr<DuckDBSegmentAdapter> {
        auto &entry = Catalog::GetEntry<TableCatalogEntry>(
            *ro_con.context, INVALID_CATALOG, DEFAULT_SCHEMA, tbl);
        std::string reason;
        return DuckDBSegmentAdapter::Create(*ro_con.context, entry.Cast<DuckTableEntry>(), &reason);
    };

    // 1. Constant
    {
        auto ad = open_adapter("t_const");
        CHECK_TRUE(ad != nullptr && ad->HasDirectFileView(),
                   "t_const adapter + DirectReadOnlyFileView");
        StorageBlockStats st;
        CHECK_TRUE(ad->GetBlockStats(0u, 0u, st) && st.has_min_max &&
                       st.min_i64 == 42 && st.max_i64 == 42 && st.row_count == 5000u,
                   "t_const GetBlockStats exact");
        std::vector<StorageChunkView> chunks;
        std::string reason;
        CHECK_TRUE(ad->PinCompressedSegment(0u, 0u, chunks, &reason) && !chunks.empty(),
                   "t_const PinCompressedSegment: " + reason);
        CHECK_TRUE(chunks[0].encoding == StorageEncodingTag::CONSTANT && chunks[0].const_i64 == 42,
                   "t_const encoding == CONSTANT");
    }

    // 2. RLE + DirectReadOnlyFileView preservation
    {
        auto ad = open_adapter("t_rle");
        CHECK_TRUE(ad != nullptr && ad->HasDirectFileView(), "t_rle DirectReadOnlyFileView");
        std::vector<StorageChunkView> chunks;
        std::string reason;
        CHECK_TRUE(ad->PinCompressedSegment(0u, 0u, chunks, &reason) && !chunks.empty(),
                   "t_rle PinCompressedSegment: " + reason);
        CHECK_TRUE(chunks[0].encoding == StorageEncodingTag::RLE, "t_rle encoding == RLE");
        CHECK_TRUE(DuckDBSegmentAdapter::WasServedByDirectFileView(chunks[0]),
                   "t_rle must use zero-copy DirectReadOnlyFileView");
    }

    // 3. BitPacking
    {
        auto ad = open_adapter("t_bp");
        CHECK_TRUE(ad != nullptr && ad->HasDirectFileView(), "t_bp DirectReadOnlyFileView");
        std::vector<StorageChunkView> chunks;
        std::string reason;
        CHECK_TRUE(ad->PinCompressedSegment(0u, 0u, chunks, &reason) && !chunks.empty(),
                   "t_bp PinCompressedSegment: " + reason);
        const StorageEncodingTag enc = chunks[0].encoding;
        CHECK_TRUE(enc == StorageEncodingTag::BITPACKING_FOR ||
                       enc == StorageEncodingTag::BITPACKING_DELTA_FOR ||
                       enc == StorageEncodingTag::BITPACKING_CONST_DELTA,
                   "t_bp encoding must be BITPACKING_*");
        CHECK_TRUE(DuckDBSegmentAdapter::WasServedByDirectFileView(chunks[0]),
                   "t_bp must use zero-copy DirectReadOnlyFileView");
    }

    // 4. Uncompressed fixed & backwards VARCHAR
    {
        auto ad = open_adapter("t_uncomp");
        CHECK_TRUE(ad != nullptr && ad->HasDirectFileView(), "t_uncomp DirectReadOnlyFileView");
        std::vector<StorageChunkView> chunks;
        std::string reason;
        CHECK_TRUE(ad->PinCompressedSegment(0u, 0u, chunks, &reason) && !chunks.empty(),
                   "t_uncomp fixed PinCompressedSegment");
        CHECK_TRUE(chunks[0].encoding == StorageEncodingTag::UNCOMPRESSED_FIXED,
                   "t_uncomp col 0 == UNCOMPRESSED_FIXED");
        CHECK_TRUE(ad->PinCompressedSegment(0u, 1u, chunks, &reason) && !chunks.empty(),
                   "t_uncomp varchar PinCompressedSegment");
        CHECK_TRUE(chunks[0].encoding == StorageEncodingTag::UNCOMPRESSED_VARCHAR_BACKWARDS,
                   "t_uncomp col 1 == UNCOMPRESSED_VARCHAR_BACKWARDS");
        CHECK_TRUE(DuckDBSegmentAdapter::WasServedByDirectFileView(chunks[0]),
                   "t_uncomp must use zero-copy DirectReadOnlyFileView");
    }

    // 5. LocalDict VARCHAR
    {
        auto ad = open_adapter("t_dict");
        CHECK_TRUE(ad != nullptr, "t_dict adapter");
        std::vector<StorageChunkView> chunks;
        std::string reason;
        CHECK_TRUE(ad->PinCompressedSegment(0u, 0u, chunks, &reason) && !chunks.empty(),
                   "t_dict PinCompressedSegment: " + reason);
        CHECK_TRUE(chunks[0].encoding == StorageEncodingTag::LOCAL_DICT,
                   "t_dict encoding == LOCAL_DICT");
    }

    // 6. FSST VARCHAR
    {
        auto ad = open_adapter("t_fsst");
        CHECK_TRUE(ad != nullptr, "t_fsst adapter");
        std::vector<StorageChunkView> chunks;
        std::string reason;
        CHECK_TRUE(ad->PinCompressedSegment(0u, 0u, chunks, &reason) && !chunks.empty(),
                   "t_fsst PinCompressedSegment: " + reason);
        CHECK_TRUE(chunks[0].encoding == StorageEncodingTag::FSST &&
                       chunks[0].has_symtable == 1u && chunks[0].fsst_sym_table != nullptr,
                   "t_fsst encoding == FSST with symbol table");
    }

    // 7. Fail-closed on ALP float compression
    {
        auto ad = open_adapter("t_alp");
        CHECK_TRUE(ad != nullptr, "t_alp adapter");
        std::vector<StorageChunkView> chunks;
        std::string reason;
        CHECK_TRUE(!ad->PinCompressedSegment(0u, 0u, chunks, &reason),
                   "ALP column must fail closed");
        CHECK_TRUE(!reason.empty(), "ALP fail-closed must report reason");
    }

    // 8. Fail-closed on >4 KB overflow VARCHAR
    {
        auto ad = open_adapter("t_overflow");
        CHECK_TRUE(ad != nullptr, "t_overflow adapter");
        std::vector<StorageChunkView> chunks;
        std::string reason;
        CHECK_TRUE(!ad->PinCompressedSegment(0u, 0u, chunks, &reason),
                   ">4 KB overflow VARCHAR must fail closed");
        CHECK_TRUE(!reason.empty(), "overflow VARCHAR fail-closed must report reason");
    }

    // 9. BufferManager::Pin fallback when TENZZA_DIRECT_FILE_VIEW=0
    {
        ::setenv("TENZZA_DIRECT_FILE_VIEW", "0", 1);
        auto ad = open_adapter("t_rle");
        CHECK_TRUE(ad != nullptr && !ad->HasDirectFileView(),
                   "TENZZA_DIRECT_FILE_VIEW=0 disables direct view");
        std::vector<StorageChunkView> chunks;
        std::string reason;
        CHECK_TRUE(ad->PinCompressedSegment(0u, 0u, chunks, &reason) && !chunks.empty(),
                   "BufferManager::Pin fallback must succeed: " + reason);
        CHECK_TRUE(!DuckDBSegmentAdapter::WasServedByDirectFileView(chunks[0]),
                   "fallback must report !WasServedByDirectFileView");
        ::unsetenv("TENZZA_DIRECT_FILE_VIEW");
    }

    ro_con.Rollback();
    std::cout << "[PASS] DuckDBSegmentAdapter (Constant/RLE/BitPacking/LocalDict/FSST/"
                 "Uncompressed/ALP+overflow fail-closed/DirectReadOnlyFileView)"
              << std::endl;
}

} // namespace

int main() {
    const std::string tmp_dir = MakeTempDir();
    if (tmp_dir.empty()) {
        std::cerr << "[FAIL] mkdtemp failed" << std::endl;
        return 1;
    }

    TestAsyncIoTransports(tmp_dir);
    TestParquetEligibilityGuards(tmp_dir);
    TestParquetRealFiles(tmp_dir);
    TestDuckDB130Adapter(tmp_dir);

    if (g_failures > 0) {
        std::cerr << "FAILED: " << g_failures << " test assertion(s) failed." << std::endl;
        return 1;
    }
    std::cout << "ALL STORAGE ADAPTER TESTS PASSED." << std::endl;
    return 0;
}

#endif // TENZZA_STORAGE_ADAPTERS_TEST_MAIN
