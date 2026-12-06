// SPDX-License-Identifier: Apache-2.0
// General-purpose DuckDB 1.3.0 persistent VARCHAR block reader (COMPRESSION_DICTIONARY + COMPRESSION_FSST).
// Enables zero-DataChunk weighted dictionary dedup & zero-CPU-decode raw FSST streaming to GPU TileLang kernels.
// Falls back cleanly to standard RowGroup::Scan for uncompressed/transient/roaring segments.

// Temporarily exit physical_tqex_execution.cpp's enclosing anonymous/tqex/duckdb namespaces
// so standalone headers compile cleanly at file scope under strict -std=c++11.
} // namespace
} // namespace tqex
} // namespace duckdb

#include "duckdb_segment_reader.hpp"
#include "row_group_pruner.hpp"

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130
// Explicit -std=c++11 template instantiations proving all 8 fixed-width types compile cleanly.
#define TQEX_INSTANTIATE_FIXED_SEG_READER(T)                                                     \
    template bool ReadPersistentFixedSegment<T>(ColumnSegment *, uint64_t,                       \
                                                const BaseStatistics *, ColumnScanState &,       \
                                                SegmentPinOwner &,                               \
                                                tqex_gpu_store::TqexFixedCompSegInput &);        \
    template bool ReadPersistentFixedRowGroupSegments<T>(RowGroup *, idx_t, ColumnScanState &,   \
                                                         uint64_t, FixedCompSegmentBatch &);     \
    template bool ReadPersistentFixedColumnSegments<T>(ClientContext &, DuckTableEntry &,        \
                                                       StorageIndex, FixedCompSegmentBatch &)

TQEX_INSTANTIATE_FIXED_SEG_READER(int8_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(int16_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(int32_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(int64_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(uint8_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(uint16_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(uint32_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(uint64_t);

#undef TQEX_INSTANTIATE_FIXED_SEG_READER
#endif // TQEX_PACKED_VARCHAR_130

// Compile/link anchor exercising non-template reader and RowGroupPruner entrypoints under C++11.
uintptr_t TqexSegmentReaderPrunerCompileCheck() {
    uintptr_t acc = 0u;
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::EvalPredOnStats);
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::EvalTableFilterOnStats);
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(RowGroupCollection &, const std::vector<RgFilterPred> &,
                             RowGroupPruneResult &)>(&RowGroupPruner::PruneRowGroups));
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(ClientContext &, DuckTableEntry &, const std::vector<RgFilterPred> &,
                             RowGroupCollectionView &, RowGroupPruneResult &)>(
            &RowGroupPruner::PruneRowGroups));
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::PruneRowGroupsFromTableFilters);
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::OrderRowGroupsForTopK);
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::CanTerminateTopKBeforeRowGroup);
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::ComputeTableZoneMapSummary);
#ifdef TQEX_PACKED_VARCHAR_130
    acc ^= reinterpret_cast<uintptr_t>(&ReadValiditySegmentView);
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(RowGroup *, idx_t, const LogicalType &, ColumnScanState &, uint64_t,
                             FixedCompSegmentBatch &)>(&ReadPersistentFixedRowGroupSegments));
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(ClientContext &, DuckTableEntry &, StorageIndex, const LogicalType &,
                             FixedCompSegmentBatch &)>(&ReadPersistentFixedColumnSegments));
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentFixedRowGroupByIdx);
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentVarcharSegment);
    acc ^= reinterpret_cast<uintptr_t>(&MaterializeUncompressedOverflowVarcharSegmentFlat);
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentVarcharRowGroupSegments);
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentVarcharColumnSegments);
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentVarcharRowGroupByIdx);
#endif // TQEX_PACKED_VARCHAR_130
    return acc;
}

namespace {

#ifdef TQEX_PACKED_VARCHAR_130

namespace {

static bool TqexIsReadOnlyCheckpointedTable(ClientContext &ctx, DuckTableEntry &dt) {
    if (!dt.ParentCatalog().GetAttached().IsReadOnly()) return false;
    auto &manager = dt.ParentCatalog().GetAttached().GetStorageManager();
    if (!dynamic_cast<SingleFileStorageManager *>(&manager) || !manager.IsLoaded() ||
        manager.InMemory() || manager.GetWALSize() != 0) {
        return false;
    }
    return !LocalStorage::Get(DuckTransaction::Get(ctx, dt.catalog)).Find(dt.GetStorage());
}

// Self-contained, bounds-checked FSST symbol table importer (shared with duckdb_segment_reader.hpp).
// Populates sym_out[256], len_out[256], and optionally utf8_len_out[256] & has_newline_out[4].
static size_t TqexImportFsstDecoder(const uint8_t *buf, size_t max_bytes,
                                    uint64_t sym_out[256], uint8_t len_out[256],
                                    uint8_t utf8_len_out[256] = nullptr,
                                    uint64_t has_newline_out[4] = nullptr) {
    return duckdb::tqex::ImportFsstDecoder(buf, max_bytes, sym_out, len_out, utf8_len_out,
                                           has_newline_out);
}

struct PackedDictBlockView {
    BufferHandle pin;
    const uint8_t *base = nullptr;
    const uint8_t *packed_codes = nullptr;
    const uint32_t *idx_buf = nullptr;
    uint32_t dict_size = 0;
    uint32_t dict_end = 0;
    uint32_t entries = 0;
    uint32_t empty_code = UINT32_MAX;
    idx_t seg_count = 0;
    bitpacking_width_t width = 0;

    bool Pin(ColumnSegment *seg) {
        if (!seg || !seg->block || seg->segment_type != ColumnSegmentType::PERSISTENT ||
            seg->GetCompressionFunction().type != CompressionType::COMPRESSION_DICTIONARY) {
            return false;
        }
        pin = BufferManager::GetBufferManager(seg->db).Pin(seg->block);
        const idx_t offset = seg->GetBlockOffset();
        const idx_t block_size = seg->GetBlockManager().GetBlockSize();
        if (offset >= block_size) return false;
        const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
        if (seg_size < 20u) return false;
        base = pin.Ptr() + offset;
        dict_size = Load<uint32_t>(const_cast<data_ptr_t>(base));
        dict_end = Load<uint32_t>(const_cast<data_ptr_t>(base + 4));
        const uint32_t idx_off = Load<uint32_t>(const_cast<data_ptr_t>(base + 8));
        entries = Load<uint32_t>(const_cast<data_ptr_t>(base + 12));
        const uint32_t bits = Load<uint32_t>(const_cast<data_ptr_t>(base + 16));
        seg_count = seg->count.load();
        if (bits > 32u || dict_end > seg_size || dict_size > dict_end || entries == 0u) return false;
        width = static_cast<bitpacking_width_t>(bits);
        if (idx_off != 20u + BitpackingPrimitives::GetRequiredSize(seg_count, width) ||
            idx_off > dict_end - dict_size || entries > (dict_end - dict_size - idx_off) / 4u) {
            return false;
        }
        idx_buf = reinterpret_cast<const uint32_t *>(base + idx_off);
        if (idx_buf[0] != 0u) return false;
        empty_code = UINT32_MAX;
        uint32_t prev = 0u;
        for (uint32_t i = 1u; i < entries; ++i) {
            const uint32_t at = idx_buf[i];
            if (at < prev || at > dict_size) return false;
            if (at == prev) {
                if (empty_code != UINT32_MAX) return false;
                empty_code = i;
            }
            prev = at;
        }
        if (prev != dict_size) return false;
        packed_codes = base + 20u;
        return true;
    }

    const uint8_t *StringPtr(uint32_t code, uint32_t &len_out) const {
        if (code == 0u || code >= entries) {
            len_out = 0u;
            return nullptr;
        }
        const uint32_t end_off = idx_buf[code];
        len_out = end_off - idx_buf[code - 1u];
        return base + dict_end - end_off;
    }
};

struct PackedFsstBlockView {
    BufferHandle pin;
    const uint8_t *base = nullptr;
    const uint8_t *packed_lens = nullptr;
    const uint8_t *payload_start = nullptr;
    uint32_t dict_size = 0; // exact payload span [payload_start .. base + dict_end)
    uint32_t dict_end = 0;
    idx_t seg_count = 0;
    bitpacking_width_t width = 0;
    bool has_symtable = false;
    uint64_t sym_table[256]{};
    uint8_t sym_len[256]{};
    uint8_t sym_utf8_len[256]{};
    uint64_t sym_has_newline[4]{};

    bool Pin(ColumnSegment *seg) {
        if (!seg || !seg->block || seg->segment_type != ColumnSegmentType::PERSISTENT ||
            seg->GetCompressionFunction().type != CompressionType::COMPRESSION_FSST) {
            return false;
        }
        pin = BufferManager::GetBufferManager(seg->db).Pin(seg->block);
        const idx_t offset = seg->GetBlockOffset();
        const idx_t block_size = seg->GetBlockManager().GetBlockSize();
        if (offset >= block_size) return false;
        const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
        if (seg_size < 16u) return false;
        base = pin.Ptr() + offset;
        // Note: DuckDB FSSTCompressionState::Finalize only updates header->dict_size on compacted
        // blocks; full blocks leave header->dict_size == 0 while dict_end == block_size and all
        // compressed strings sit immediately before base + dict_end (after sym_off + sym_bytes).
        dict_end = Load<uint32_t>(const_cast<data_ptr_t>(base + 4));
        const uint32_t bits = Load<uint32_t>(const_cast<data_ptr_t>(base + 8));
        const uint32_t sym_off = Load<uint32_t>(const_cast<data_ptr_t>(base + 12));
        seg_count = seg->count.load();
        if (bits > 32u || dict_end > seg_size) return false;
        width = static_cast<bitpacking_width_t>(bits);
        if (sym_off != 16u + BitpackingPrimitives::GetRequiredSize(seg_count, width) ||
            sym_off > dict_end) {
            return false;
        }
        packed_lens = base + 16u;
        const size_t sym_avail = static_cast<size_t>(dict_end - sym_off);
        const size_t sym_bytes = TqexImportFsstDecoder(base + sym_off, sym_avail, sym_table,
                                                       sym_len, sym_utf8_len, sym_has_newline);
        if (sym_bytes == 0u) {
            // No FSST symbol table => segment contains only empty strings / NULLs (fsst.cpp:742).
            has_symtable = false;
            dict_size = 0u;
            payload_start = nullptr;
            std::memset(sym_table, 0, sizeof(sym_table));
            std::memset(sym_len, 0, sizeof(sym_len));
            std::memset(sym_utf8_len, 0, sizeof(sym_utf8_len));
            std::memset(sym_has_newline, 0, sizeof(sym_has_newline));
        } else {
            has_symtable = true;
            const uint32_t payload_off = sym_off + static_cast<uint32_t>(sym_bytes);
            if (payload_off > dict_end) return false;
            payload_start = base + payload_off;
            dict_size = dict_end - payload_off;
        }
        return true;
    }
};

// Lightweight random/sequential validity bit reader for one RowGroup's child validity column.
struct PackedValidityReader {
    ColumnSegment *seg = nullptr;
    ColumnSegment *pinned = nullptr;
    ColumnSegmentTree *tree = nullptr;
    BufferHandle pin;
    const validity_t *words = nullptr;
    bool is_constant = false;
    bool const_valid = true;
    bool all_valid_fast = true;

    bool Init(RowGroup *group, idx_t col_primary_idx, ColumnScanState &col_scan) {
        pinned = nullptr;
        words = nullptr;
        auto stats = group->GetStatistics(col_primary_idx);
        if (stats && !stats->CanHaveNull()) {
            all_valid_fast = true;
            return true;
        }
        all_valid_fast = false;
        if (col_scan.child_states.empty()) return false;
        auto &vs = col_scan.child_states[0];
        if (!vs.current) return false;
        for (auto *s = vs.current; s; s = vs.segment_tree->GetNextSegment(s)) {
            if (s->segment_type != ColumnSegmentType::PERSISTENT) return false;
            const auto ct = s->GetCompressionFunction().type;
            if (ct != CompressionType::COMPRESSION_CONSTANT &&
                ct != CompressionType::COMPRESSION_UNCOMPRESSED) {
                return false;
            }
            if (ct == CompressionType::COMPRESSION_UNCOMPRESSED && !s->block) return false;
        }
        seg = vs.current;
        tree = vs.segment_tree;
        return true;
    }

    bool IsValid(idx_t abs_row) {
        if (all_valid_fast) return true;
        while (seg && abs_row >= seg->start + seg->count) {
            seg = tree->GetNextSegment(seg);
        }
        if (!seg || abs_row < seg->start) return false;
        if (seg != pinned) {
            const auto ct = seg->GetCompressionFunction().type;
            if (ct == CompressionType::COMPRESSION_CONSTANT) {
                is_constant = true;
                const_valid = !seg->stats.statistics.CanHaveNull();
                words = nullptr;
            } else {
                is_constant = false;
                pin = BufferManager::GetBufferManager(seg->db).Pin(seg->block);
                words = reinterpret_cast<const validity_t *>(pin.Ptr() + seg->GetBlockOffset());
            }
            pinned = seg;
        }
        if (is_constant) return const_valid;
        const idx_t rel = abs_row - seg->start;
        ValidityMask mask(const_cast<validity_t *>(words), seg->count);
        return mask.RowIsValidUnsafe(rel);
    }
};

// Reusable helper: scans a single VARCHAR column in parallel over persistent DuckDB segments,
// routing COMPRESSION_DICTIONARY to `on_dict`, COMPRESSION_FSST to `on_fsst`, and any
// remaining row groups (uncompressed/transient/roaring) to `on_fallback_chunk`.
template <class OnDictFn, class OnFsstFn, class OnFallbackChunkFn>
static bool TqexParallelScanPackedVarchar(
    ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
    unsigned workers, bool need_null_vs_empty,
    const OnDictFn &on_dict, const OnFsstFn &on_fsst, const OnFallbackChunkFn &on_fallback_chunk) {
    ParallelTableScanState parallel;
    dt.GetStorage().InitializeParallelScan(ctx, parallel);
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);
    const idx_t col_primary = col_idx.GetPrimaryIndex();

    std::atomic<bool> failed{false};
    vector<std::exception_ptr> errors(workers);

    auto run_worker = [&](unsigned worker) {
        try {
            TableScanState scan_state;
            scan_state.Initialize({col_idx}, ctx, nullptr);
            DataChunk fallback_chunk;
            fallback_chunk.Initialize(ctx, {LogicalType::VARCHAR});
            std::vector<uint32_t> dict_counts;
            std::vector<uint32_t> unpack_buf(STANDARD_VECTOR_SIZE + 64u);
            std::vector<uint32_t> fsst_lens;

            while (!failed.load(std::memory_order_relaxed)) {
                if (!dt.GetStorage().NextParallelScan(ctx, parallel, scan_state)) break;
                auto &ts = scan_state.table_state;
                RowGroup *group = ts.row_group;
                if (!group) continue;

                bool fast_rg = (group->GetCommittedRowCount() == group->count);
                auto &cs = ts.column_scans[0];
                if (fast_rg && !cs.current) fast_rg = false;
                if (fast_rg) {
                    for (auto *s = cs.current; s; s = cs.segment_tree->GetNextSegment(s)) {
                        const auto ct = s->GetCompressionFunction().type;
                        if (!s->block || s->segment_type != ColumnSegmentType::PERSISTENT ||
                            (ct != CompressionType::COMPRESSION_DICTIONARY &&
                             ct != CompressionType::COMPRESSION_FSST)) {
                            fast_rg = false;
                            break;
                        }
                    }
                }
                PackedValidityReader vreader;
                if (fast_rg && need_null_vs_empty && !vreader.Init(group, col_primary, cs)) {
                    fast_rg = false;
                }

                if (!fast_rg) {
                    for (;;) {
                        fallback_chunk.Reset();
                        group->Scan(tx, ts, fallback_chunk);
                        if (!fallback_chunk.size()) break;
                        if (!on_fallback_chunk(worker, fallback_chunk)) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                    continue;
                }

                // Fast persistent segment path: iterate every DICTIONARY and FSST segment directly!
                for (auto *seg = cs.current; seg; seg = cs.segment_tree->GetNextSegment(seg)) {
                    if (failed.load(std::memory_order_relaxed)) return;
                    const auto ct = seg->GetCompressionFunction().type;
                    if (ct == CompressionType::COMPRESSION_DICTIONARY) {
                        PackedDictBlockView dv;
                        if (!dv.Pin(seg)) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        dict_counts.assign(dv.entries, 0u);
                        if (dv.width == 0u) {
                            dict_counts[0] = static_cast<uint32_t>(dv.seg_count);
                        } else {
                            for (idx_t base_r = 0; base_r < dv.seg_count; base_r += STANDARD_VECTOR_SIZE) {
                                const idx_t n = std::min<idx_t>(STANDARD_VECTOR_SIZE, dv.seg_count - base_r);
                                const idx_t read = BitpackingPrimitives::RoundUpToAlgorithmGroupSize(n);
                                BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                    data_ptr_cast(unpack_buf.data()),
                                    const_cast<data_ptr_t>(dv.packed_codes + (base_r * dv.width) / 8u),
                                    read, dv.width);
                                for (idx_t i = 0; i < n; ++i) {
                                    const uint32_t code = unpack_buf[i];
                                    if (code >= dv.entries) {
                                        failed.store(true, std::memory_order_relaxed);
                                        return;
                                    }
                                    dict_counts[code] += 1u;
                                }
                            }
                        }
                        if (!on_dict(worker, dv, dict_counts)) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                    } else {
                        PackedFsstBlockView fv;
                        if (!fv.Pin(seg)) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        const idx_t cnt = fv.seg_count;
                        const idx_t aligned_cnt = BitpackingPrimitives::RoundUpToAlgorithmGroupSize(cnt);
                        if (fsst_lens.size() < aligned_cnt) fsst_lens.resize(aligned_cnt);
                        if (fv.width == 0u) {
                            std::memset(fsst_lens.data(), 0, cnt * sizeof(uint32_t));
                        } else {
                            BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                data_ptr_cast(fsst_lens.data()),
                                const_cast<data_ptr_t>(fv.packed_lens),
                                aligned_cnt, fv.width);
                        }
                        if (!on_fsst(worker, seg->start, fv, fsst_lens.data(), vreader)) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            }
        } catch (...) {
            errors[worker] = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
        }
    };

    vector<std::thread> threads;
    try {
        for (unsigned w = 1; w < workers; ++w) threads.emplace_back(run_worker, w);
        run_worker(0);
    } catch (...) {
        failed.store(true, std::memory_order_relaxed);
        for (auto &t : threads) t.join();
        throw;
    }
    for (auto &t : threads) t.join();
    for (auto &e : errors) {
        if (e) std::rethrow_exception(e);
    }
    return !failed.load();
}

static inline void TqexSetSlotWeight(tqex_tcr_fused::StringDistinctSlot &, unsigned, uint32_t) {}
template <class SlotT>
static inline void TqexSetSlotWeight(SlotT &slot, unsigned idx, uint32_t w) {
    slot.weights[idx] = w;
}

// Per-worker double-buffered pusher switching seamlessly between weighted uncompressed slots
// (for COMPRESSION_DICTIONARY & fallback chunks) and GPU FSST batch slots (for COMPRESSION_FSST).
template <class UncompSlotT, class AcqUncompFn, class SubUncompFn, class AcqFsstFn, class SubFsstFn>
struct TqexDualStringPusher {
    unsigned worker;
    unsigned max_uncomp_rows;
    unsigned max_uncomp_bytes;
    bool fill_fsst_weights;
    AcqUncompFn acq_uncomp;
    SubUncompFn sub_uncomp;
    AcqFsstFn acq_fsst;
    SubFsstFn sub_fsst;

    enum Mode { NONE = 0, UNCOMP = 1, FSST = 2 };
    Mode mode;
    unsigned slot_idx;
    UncompSlotT uslot;
    unsigned unr;
    unsigned unb;
    tqex_tcr_fused::FsstBatchSlot fslot;
    unsigned fnr;
    unsigned fcb;
    unsigned fns;
    unsigned fnblks;

    TqexDualStringPusher(unsigned w, unsigned max_r, unsigned max_b, bool f_wt,
                         AcqUncompFn au, SubUncompFn su, AcqFsstFn af, SubFsstFn sf)
        : worker(w), max_uncomp_rows(max_r), max_uncomp_bytes(max_b), fill_fsst_weights(f_wt),
          acq_uncomp(au), sub_uncomp(su), acq_fsst(af), sub_fsst(sf),
          mode(NONE), slot_idx(0), uslot{}, unr(0), unb(0),
          fslot{}, fnr(0), fcb(0), fns(0), fnblks(0) {}

    bool Flush() {
        if (mode == UNCOMP && unr > 0) {
            if (sub_uncomp(worker, slot_idx, unr, unb) != 0) return false;
            unr = 0;
            unb = 0;
            slot_idx ^= 1u;
        } else if (mode == FSST && fnr > 0) {
            if (sub_fsst(worker, slot_idx, fnr, fcb, fns, fnblks) != 0) return false;
            fnr = 0;
            fcb = 0;
            fns = 0;
            fnblks = 0;
            slot_idx ^= 1u;
        }
        mode = NONE;
        return true;
    }

    bool EnsureUncomp() {
        if (mode == UNCOMP) return true;
        if (!Flush()) return false;
        if (acq_uncomp(worker, slot_idx, &uslot) != 0) return false;
        uslot.ends[0] = 0u;
        unr = 0;
        unb = 0;
        mode = UNCOMP;
        return true;
    }

    bool EnsureFsst() {
        if (mode == FSST) return true;
        if (!Flush()) return false;
        if (acq_fsst(worker, slot_idx, &fslot) != 0) return false;
        fnr = 0;
        fcb = 0;
        fns = 0;
        fnblks = 0;
        mode = FSST;
        return true;
    }

    bool PushString(const uint8_t *ptr, uint32_t len, uint32_t weight) {
        if (len > max_uncomp_bytes) return false;
        if (!EnsureUncomp()) return false;
        if (unr == max_uncomp_rows || unb + len > max_uncomp_bytes) {
            if (!Flush() || !EnsureUncomp()) return false;
        }
        if (len > 0 && ptr) std::memcpy(uslot.bytes + unb, ptr, len);
        TqexSetSlotWeight(uslot, unr, weight);
        unb += len;
        uslot.ends[++unr] = unb;
        return true;
    }

    bool PushFsstSegment(idx_t seg_start, const PackedFsstBlockView &fv, const uint32_t *clens,
                         PackedValidityReader &vreader, bool check_null_vs_empty,
                         uint64_t &empty_cnt_out, uint64_t &null_cnt_out) {
        using namespace tqex_tcr_fused;
        if (fv.dict_size > kFsstMaxCBytes) return false;
        if (fv.dict_size == 0u) {
            if (check_null_vs_empty) {
                for (idx_t r = 0; r < fv.seg_count; ++r) {
                    if (vreader.IsValid(seg_start + r)) ++empty_cnt_out;
                    else ++null_cnt_out;
                }
            } else {
                empty_cnt_out += static_cast<uint64_t>(fv.seg_count);
            }
            return true;
        }

        uint32_t running_end = 0;
        idx_t r = 0;
        while (r < fv.seg_count) {
            while (r < fv.seg_count && clens[r] == 0u) {
                if (check_null_vs_empty) {
                    if (vreader.IsValid(seg_start + r)) ++empty_cnt_out;
                    else ++null_cnt_out;
                } else {
                    ++empty_cnt_out;
                }
                ++r;
            }
            if (r >= fv.seg_count) break;

            if (!EnsureFsst()) return false;
            if (fns == kFsstMaxSegs || fcb + fv.dict_size > kFsstMaxCBytes ||
                fnr >= kFsstMaxRows || fnblks >= kFsstMaxBlocks) {
                if (!Flush() || !EnsureFsst()) return false;
            }
            const unsigned seg_id = fns++;
            const unsigned cbase = fcb;
            std::memcpy(fslot.cbytes + cbase, fv.payload_start, fv.dict_size);
            fcb += fv.dict_size;
            std::memcpy(fslot.sym_table + size_t(seg_id) * 256u, fv.sym_table, 256u * sizeof(uint64_t));
            std::memcpy(fslot.sym_len + size_t(seg_id) * 256u, fv.sym_len, 256u);

            const unsigned avail_rows =
                std::min<unsigned>(kFsstMaxRows - fnr, (kFsstMaxBlocks - fnblks) * 256u);
            const unsigned r_begin = fnr;
            unsigned added = 0;
            while (r < fv.seg_count && added < avail_rows) {
                const uint32_t cl = clens[r];
                if (cl == 0u) {
                    if (check_null_vs_empty) {
                        if (vreader.IsValid(seg_start + r)) ++empty_cnt_out;
                        else ++null_cnt_out;
                    } else {
                        ++empty_cnt_out;
                    }
                    ++r;
                    continue;
                }
                running_end += cl;
                if (running_end > fv.dict_size) return false;
                fslot.coffs[fnr] = cbase + (fv.dict_size - running_end);
                fslot.clens[fnr] = cl;
                if (fill_fsst_weights) fslot.weights[fnr] = 1u;
                ++fnr;
                ++added;
                ++r;
            }
            for (unsigned cur = r_begin; cur < fnr; cur += 256u) {
                fslot.blk_seg[fnblks] = seg_id;
                fslot.blk_rstart[fnblks] = cur;
                fslot.blk_rend[fnblks] = std::min<unsigned>(cur + 256u, fnr);
                ++fnblks;
            }
        }
        return true;
    }
};

} // namespace
#endif // TQEX_PACKED_VARCHAR_130
