// SPDX-License-Identifier: Apache-2.0
// General-purpose DuckDB 1.3.0 persistent VARCHAR block reader (COMPRESSION_DICTIONARY + COMPRESSION_FSST).
// Enables zero-DataChunk weighted dictionary dedup & zero-CPU-decode raw FSST streaming to GPU TileLang kernels.
// Falls back cleanly to standard RowGroup::Scan for uncompressed/transient/roaring segments.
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

// Self-contained, bounds-checked FSST symbol table importer (exact match to duckdb_fsst_import).
// Returns serialized symbol-table byte length (>0) on success, or 0 if no symbol table / invalid.
static size_t TqexImportFsstDecoder(const uint8_t *buf, size_t max_bytes,
                                    uint64_t sym_out[256], uint8_t len_out[256]) {
    constexpr uint64_t kFsstVersion = 20190218ULL;
    if (max_bytes < 17u) return 0u;
    uint64_t version = 0;
    std::memcpy(&version, buf, 8);
    if ((version >> 32) != kFsstVersion) return 0u;
    const uint8_t zero_term = buf[8] & 1u;
    uint8_t len_histo[8];
    std::memcpy(len_histo, buf + 9, 8);

    std::memset(sym_out, 0, 256u * sizeof(uint64_t));
    std::memset(len_out, 0, 256u);
    len_out[0] = 1u;
    sym_out[0] = 0ULL;

    uint32_t code = zero_term;
    if (zero_term) {
        if (len_histo[0] == 0) return 0u;
        len_histo[0]--;
    }
    size_t pos = 17u;
    for (uint32_t l = 1u; l <= 8u; ++l) {
        const uint32_t count = len_histo[l & 7u];
        const uint8_t slen = static_cast<uint8_t>((l & 7u) + 1u);
        for (uint32_t i = 0; i < count; ++i, ++code) {
            if (code >= 255u || pos + slen > max_bytes) return 0u;
            len_out[code] = slen;
            uint64_t sym = 0;
            for (uint32_t j = 0; j < slen; ++j) {
                sym |= static_cast<uint64_t>(buf[pos++]) << (j << 3);
            }
            sym_out[code] = sym;
        }
    }
    return pos;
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
        const size_t sym_bytes = TqexImportFsstDecoder(base + sym_off, sym_avail, sym_table, sym_len);
        if (sym_bytes == 0u) {
            // No FSST symbol table => segment contains only empty strings / NULLs (fsst.cpp:742).
            has_symtable = false;
            dict_size = 0u;
            payload_start = nullptr;
            std::memset(sym_table, 0, sizeof(sym_table));
            std::memset(sym_len, 0, sizeof(sym_len));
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
