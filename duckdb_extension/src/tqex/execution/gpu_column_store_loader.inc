// SPDX-License-Identifier: Apache-2.0
// General-purpose parallel DuckDB 1.3.0 -> GPU Resident Column Store loader.
// Populates per-column VRAM resident representations lazily on first access for read-only
// checkpointed tables; subsequent queries hit VRAM in O(1) with zero disk/CPU scan and zero H2D.
#ifdef TQEX_PACKED_VARCHAR_130

namespace {

static bool TqexGpuStoreEnabled() {
    const char *env = std::getenv("TQEX_GPU_COLUMN_STORE");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    return true;
}

static uint64_t TqexGpuTableHash(DuckTableEntry &dt) {
    uint64_t h = 0xCBF29CE484222325ULL;
    auto mix_str = [&](const std::string &s) {
        for (unsigned char c : s) {
            h ^= c;
            h *= 0x100000001B3ULL;
        }
        h ^= 0xFFu;
        h *= 0x100000001B3ULL;
    };
    mix_str(dt.ParentCatalog().GetAttached().GetStorageManager().GetDBPath());
    mix_str(dt.schema.name);
    mix_str(dt.name);
    const uint64_t ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&dt.GetStorage()));
    h ^= ptr;
    h *= 0xBF58476D1CE4E5B9ULL;
    return h ^ (h >> 31);
}

static uint32_t TqexHostFsstMeasureLen(const uint8_t *p, uint32_t clen, const uint8_t sym_len[256]) {
    uint32_t out = 0;
    for (uint32_t i = 0; i < clen;) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) out += 1u;
            i += 2u;
        } else {
            out += sym_len[c];
            i += 1u;
        }
    }
    return out;
}

static uint32_t TqexHostFsstDecode(const uint8_t *p, uint32_t clen,
                                   const uint64_t sym_table[256], const uint8_t sym_len[256],
                                   uint8_t *dst) {
    uint32_t pos = 0;
    for (uint32_t i = 0; i < clen;) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) dst[pos++] = p[i + 1u];
            i += 2u;
        } else {
            uint64_t w = sym_table[c];
            const uint32_t L = sym_len[c];
            for (uint32_t k = 0; k < L; ++k) {
                dst[pos++] = static_cast<uint8_t>(w & 0xFFu);
                w >>= 8u;
            }
            i += 1u;
        }
    }
    return pos;
}

template <class T>
static void TqexCopyFixedChunkTyped(const UnifiedVectorFormat &f, idx_t n, idx_t abs_row,
                                    bool all_valid, uint8_t *raw_data, std::vector<uint8_t> &valid) {
    const T *src = UnifiedVectorFormat::GetData<T>(f);
    T *dst = reinterpret_cast<T *>(raw_data) + abs_row;
    if (all_valid && !f.sel->IsSet()) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(T));
    } else {
        for (idx_t i = 0; i < n; ++i) {
            const auto j = f.sel->get_index(i);
            const bool ok = all_valid || f.validity.RowIsValid(j);
            dst[i] = ok ? src[j] : T(0);
            if (!ok) valid[abs_row + i] = 0u;
        }
    }
}

static unsigned TqexGpuStoreWorkers(ClientContext &ctx, uint64_t total_rows) {
    const idx_t hw = idx_t(TaskScheduler::GetScheduler(ctx).NumberOfThreads());
    return static_cast<unsigned>(
        std::max<idx_t>(1, std::min<idx_t>({8, hw, total_rows / 131072 + 1})));
}

static bool EnsureGpuFixedColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt, uint64_t th,
                                         uint64_t total_rows, StorageIndex col_idx,
                                         const LogicalType &col_type, unsigned workers,
                                         const tqex_gpu_store::GpuColumnStoreAPI *store) {
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{th, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED || cur == tqex_gpu_store::COL_FIXED_COMP) {
        tqex::SetStorageColLayout(cur);
        return true;
    }

    int32_t src_w = 0;
    switch (col_type.id()) {
    case LogicalTypeId::TINYINT: src_w = 1; break;
    case LogicalTypeId::SMALLINT: src_w = 2; break;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: src_w = 4; break;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: src_w = 8; break;
    default: return false;
    }

    std::vector<uint8_t> raw(size_t(total_rows) * src_w);
    std::vector<uint8_t> valid;
    std::atomic<bool> has_null{false};
    std::atomic<bool> failed{false};
    std::mutex valid_mu;

    ParallelTableScanState parallel;
    dt.GetStorage().InitializeParallelScan(ctx, parallel);
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);

    auto worker_fn = [&](unsigned) {
        try {
            TableScanState st;
            st.Initialize({col_idx}, ctx, nullptr);
            DataChunk chunk;
            chunk.Initialize(ctx, {col_type});
            while (!failed.load(std::memory_order_relaxed)) {
                if (!dt.GetStorage().NextParallelScan(ctx, parallel, st)) break;
                auto &ts = st.table_state;
                RowGroup *rg = ts.row_group;
                if (!rg || rg->GetCommittedRowCount() != rg->count) {
                    failed.store(true);
                    return;
                }
                idx_t abs_row = rg->start + ts.vector_index * STANDARD_VECTOR_SIZE;
                for (;;) {
                    chunk.Reset();
                    rg->Scan(tx, ts, chunk);
                    const idx_t n = chunk.size();
                    if (!n) break;
                    if (abs_row + n > total_rows) {
                        failed.store(true);
                        return;
                    }
                    UnifiedVectorFormat f;
                    chunk.data[0].ToUnifiedFormat(n, f);
                    const bool all_valid = f.validity.AllValid();
                    if (!all_valid) {
                        std::lock_guard<std::mutex> lk(valid_mu);
                        if (valid.empty()) valid.assign(size_t(total_rows), 1u);
                        has_null.store(true, std::memory_order_release);
                    }
                    if (src_w == 1) TqexCopyFixedChunkTyped<int8_t>(f, n, abs_row, all_valid, raw.data(), valid);
                    else if (src_w == 2) TqexCopyFixedChunkTyped<int16_t>(f, n, abs_row, all_valid, raw.data(), valid);
                    else if (src_w == 4) TqexCopyFixedChunkTyped<int32_t>(f, n, abs_row, all_valid, raw.data(), valid);
                    else TqexCopyFixedChunkTyped<int64_t>(f, n, abs_row, all_valid, raw.data(), valid);
                    abs_row += n;
                }
            }
        } catch (...) {
            failed.store(true);
        }
    };

    const unsigned nw = std::max(1u, std::min(workers, 8u));
    vector<std::thread> threads;
    for (unsigned w = 1; w < nw; ++w) threads.emplace_back(worker_fn, w);
    worker_fn(0);
    for (auto &t : threads) t.join();
    if (failed.load()) return false;

    const bool hn = has_null.load(std::memory_order_acquire);
    if (store->upload_fixed(key, raw.data(), src_w, hn ? valid.data() : nullptr,
                            total_rows, hn ? 1 : 0) != 0) {
        return false;
    }
    tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED);
    return true;
}

static bool EnsureGpuFixedColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                 const LogicalType &col_type, unsigned workers,
                                 const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) return false;
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (!total_rows || total_rows > (1ULL << 30)) return false;

    const uint64_t th = TqexGpuTableHash(dt);
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{th, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED || cur == tqex_gpu_store::COL_FIXED_COMP) {
        tqex::SetStorageColLayout(cur);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(th, cidx);
    return EnsureGpuFixedColumnUnlocked(ctx, dt, th, total_rows, col_idx, col_type, workers, store);
}

static bool EnsureGpuVarcharColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt, uint64_t th,
                                           uint64_t total_rows, StorageIndex col_idx,
                                           unsigned workers,
                                           const tqex_gpu_store::GpuColumnStoreAPI *store) {
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{th, total_rows, cidx, 0};
    const int32_t cur_layout = store->has_col(key);
    if (cur_layout == tqex_gpu_store::COL_VARCHAR_DICT ||
        cur_layout == tqex_gpu_store::COL_VARCHAR_FLAT ||
        cur_layout == tqex_gpu_store::COL_VARCHAR_COMP) {
        tqex::SetStorageColLayout(cur_layout);
        return true;
    }

    const unsigned nw = std::max(1u, std::min(workers, 8u));

    // Try streaming GPU Global Dictionary (COL_VARCHAR_DICT) FIRST!
    // Interns strings directly on GPU in lock-free spin-free hash table; zero host CPU FSST decode,
    // zero giant host materialization buffers, and enables O(1) dictionary-coded resident GPU kernels.
    if (store->dict_builder_create && store->dict_builder_push_dict_seg &&
        store->dict_builder_push_fsst_seg && store->dict_builder_push_flat_rows &&
        store->dict_builder_mark_nulls && store->dict_builder_finish &&
        store->dict_builder_destroy) {
        void *builder = store->dict_builder_create(key, total_rows);
        if (builder) {
            ParallelTableScanState d_parallel;
            dt.GetStorage().InitializeParallelScan(ctx, d_parallel);
            auto &d_tx = DuckTransaction::Get(ctx, dt.catalog);
            const idx_t d_col_primary = col_idx.GetPrimaryIndex();
            std::atomic<bool> d_failed(false);

            auto dict_worker_fn = [&](unsigned) {
                try {
                    TableScanState st;
                    st.Initialize({col_idx}, ctx, nullptr);
                    DataChunk fb_chunk;
                    fb_chunk.Initialize(ctx, {LogicalType::VARCHAR});

                    std::vector<uint32_t> seg_codes;
                    std::vector<uint8_t> seg_dict_bytes;
                    std::vector<uint32_t> seg_dict_ends;
                    std::vector<uint32_t> fsst_lens;
                    std::vector<uint32_t> fsst_coffs;
                    std::vector<uint32_t> fsst_clens;
                    std::vector<uint32_t> fsst_rids;
                    std::vector<uint32_t> null_rids;

                    static const uint32_t kFbMaxRows = 65536u;
                    static const uint32_t kFbMaxBytes = 8u << 20;
                    std::vector<uint8_t> fb_bytes;
                    std::vector<uint32_t> fb_ends;
                    std::vector<uint32_t> fb_rids;
                    std::vector<uint32_t> fb_null_rids;
                    fb_ends.reserve(static_cast<size_t>(kFbMaxRows) + 1u);
                    fb_rids.reserve(static_cast<size_t>(kFbMaxRows));
                    fb_ends.push_back(0u);
                    uint64_t fb_empty = 0;

                    auto flush_fb = [&]() -> bool {
                        if (!fb_rids.empty()) {
                            if (store->dict_builder_push_flat_rows(
                                    builder,
                                    fb_bytes.empty() ? nullptr : fb_bytes.data(),
                                    static_cast<uint32_t>(fb_bytes.size()),
                                    fb_ends.data(), fb_rids.data(),
                                    static_cast<uint32_t>(fb_rids.size())) != 0) {
                                return false;
                            }
                            fb_bytes.clear();
                            fb_ends.clear();
                            fb_ends.push_back(0u);
                            fb_rids.clear();
                        }
                        if (!fb_null_rids.empty() || fb_empty > 0) {
                            if (store->dict_builder_mark_nulls(
                                    builder,
                                    fb_null_rids.empty() ? nullptr : fb_null_rids.data(),
                                    static_cast<uint32_t>(fb_null_rids.size()),
                                    fb_empty) != 0) {
                                return false;
                            }
                            fb_null_rids.clear();
                            fb_empty = 0;
                        }
                        return true;
                    };

                    while (!d_failed.load(std::memory_order_relaxed)) {
                        if (!dt.GetStorage().NextParallelScan(ctx, d_parallel, st)) break;
                        auto &ts = st.table_state;
                        RowGroup *rg = ts.row_group;
                        if (!rg || rg->GetCommittedRowCount() != rg->count) {
                            d_failed.store(true);
                            return;
                        }

                        auto &cs = ts.column_scans[0];
                        bool fast_rg = (cs.current != nullptr);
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
                        if (fast_rg && !vreader.Init(rg, d_col_primary, cs)) {
                            fast_rg = false;
                        }

                        if (!fast_rg) {
                            idx_t abs_r = rg->start;
                            for (;;) {
                                fb_chunk.Reset();
                                rg->Scan(d_tx, ts, fb_chunk);
                                const idx_t n = fb_chunk.size();
                                if (!n) break;
                                UnifiedVectorFormat f;
                                fb_chunk.data[0].ToUnifiedFormat(n, f);
                                const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
                                const bool all_valid = f.validity.AllValid();
                                for (idx_t i = 0; i < n; ++i, ++abs_r) {
                                    const auto j = f.sel->get_index(i);
                                    if (!all_valid && !f.validity.RowIsValid(j)) {
                                        fb_null_rids.push_back(static_cast<uint32_t>(abs_r));
                                        continue;
                                    }
                                    const auto &sv = strs[j];
                                    const uint32_t len = static_cast<uint32_t>(sv.GetSize());
                                    if (len == 0u) {
                                        ++fb_empty;
                                        continue;
                                    }
                                    if (len > kFbMaxBytes) {
                                        if (!flush_fb()) {
                                            d_failed.store(true);
                                            return;
                                        }
                                        uint32_t one_ends[2] = {0u, len};
                                        uint32_t one_rid = static_cast<uint32_t>(abs_r);
                                        if (store->dict_builder_push_flat_rows(
                                                builder,
                                                reinterpret_cast<const uint8_t *>(sv.GetData()),
                                                len, one_ends, &one_rid, 1u) != 0) {
                                            d_failed.store(true);
                                            return;
                                        }
                                        continue;
                                    }
                                    if (fb_rids.size() >= kFbMaxRows ||
                                        fb_bytes.size() + len > kFbMaxBytes) {
                                        if (!flush_fb()) {
                                            d_failed.store(true);
                                            return;
                                        }
                                    }
                                    const uint8_t *p = reinterpret_cast<const uint8_t *>(sv.GetData());
                                    fb_bytes.insert(fb_bytes.end(), p, p + len);
                                    fb_ends.push_back(static_cast<uint32_t>(fb_bytes.size()));
                                    fb_rids.push_back(static_cast<uint32_t>(abs_r));
                                }
                            }
                            if (!flush_fb()) {
                                d_failed.store(true);
                                return;
                            }
                            continue;
                        }

                        // Fast persistent segment streaming path
                        for (auto *seg = cs.current; seg; seg = cs.segment_tree->GetNextSegment(seg)) {
                            if (d_failed.load(std::memory_order_relaxed)) return;
                            const auto ct = seg->GetCompressionFunction().type;
                            if (ct == CompressionType::COMPRESSION_DICTIONARY) {
                                PackedDictBlockView dv;
                                if (!dv.Pin(seg)) {
                                    d_failed.store(true);
                                    return;
                                }
                                const uint32_t seg_count = static_cast<uint32_t>(dv.seg_count);
                                const uint32_t seg_start = static_cast<uint32_t>(seg->start);
                                if (seg_count == 0u) continue;
                                if (dv.width == 0u) {
                                    // All code 0 => all NULL
                                    null_rids.resize(static_cast<size_t>(seg_count));
                                    for (uint32_t i = 0u; i < seg_count; ++i) {
                                        null_rids[i] = seg_start + i;
                                    }
                                    if (store->dict_builder_mark_nulls(
                                            builder, null_rids.data(), seg_count, 0ULL) != 0) {
                                        d_failed.store(true);
                                        return;
                                    }
                                    continue;
                                }
                                const idx_t aligned =
                                    BitpackingPrimitives::RoundUpToAlgorithmGroupSize(dv.seg_count);
                                if (seg_codes.size() < static_cast<size_t>(aligned)) {
                                    seg_codes.resize(static_cast<size_t>(aligned));
                                }
                                BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                    data_ptr_cast(seg_codes.data()),
                                    const_cast<data_ptr_t>(dv.packed_codes),
                                    aligned, dv.width);

                                seg_dict_ends.resize(static_cast<size_t>(dv.entries) + 1u);
                                seg_dict_bytes.clear();
                                if (seg_dict_bytes.capacity() < static_cast<size_t>(dv.dict_size)) {
                                    seg_dict_bytes.reserve(static_cast<size_t>(dv.dict_size));
                                }
                                seg_dict_ends[0] = 0u;
                                seg_dict_ends[1] = 0u; // entry 0 = NULL
                                for (uint32_t e = 1u; e < dv.entries; ++e) {
                                    if (e == dv.empty_code) {
                                        seg_dict_ends[e + 1u] = static_cast<uint32_t>(seg_dict_bytes.size());
                                        continue;
                                    }
                                    uint32_t slen = 0u;
                                    const uint8_t *sp = dv.StringPtr(e, slen);
                                    if (slen > 0u && sp) {
                                        seg_dict_bytes.insert(seg_dict_bytes.end(), sp, sp + slen);
                                    }
                                    seg_dict_ends[e + 1u] = static_cast<uint32_t>(seg_dict_bytes.size());
                                }
                                if (store->dict_builder_push_dict_seg(
                                        builder,
                                        seg_dict_bytes.empty() ? nullptr : seg_dict_bytes.data(),
                                        static_cast<uint32_t>(seg_dict_bytes.size()),
                                        seg_dict_ends.data(), dv.entries,
                                        seg_codes.data(), seg_start, seg_count,
                                        dv.empty_code) != 0) {
                                    d_failed.store(true);
                                    return;
                                }
                            } else {
                                // COMPRESSION_FSST segment: zero CPU decode, zero CPU string byte copy!
                                PackedFsstBlockView fv;
                                if (!fv.Pin(seg)) {
                                    d_failed.store(true);
                                    return;
                                }
                                const idx_t cnt = fv.seg_count;
                                const idx_t aligned =
                                    BitpackingPrimitives::RoundUpToAlgorithmGroupSize(cnt);
                                if (fsst_lens.size() < static_cast<size_t>(aligned)) {
                                    fsst_lens.resize(static_cast<size_t>(aligned));
                                }
                                if (fv.width == 0u) {
                                    std::memset(fsst_lens.data(), 0,
                                                static_cast<size_t>(cnt) * sizeof(uint32_t));
                                } else {
                                    BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                        data_ptr_cast(fsst_lens.data()),
                                        const_cast<data_ptr_t>(fv.packed_lens), aligned, fv.width);
                                }

                                null_rids.clear();
                                uint64_t seg_empty = 0;

                                if (!fv.has_symtable) {
                                    for (idx_t i = 0; i < cnt; ++i) {
                                        const idx_t abs_r = seg->start + i;
                                        if (!vreader.IsValid(abs_r)) {
                                            null_rids.push_back(static_cast<uint32_t>(abs_r));
                                        } else {
                                            ++seg_empty;
                                        }
                                    }
                                    if (!null_rids.empty() || seg_empty > 0) {
                                        if (store->dict_builder_mark_nulls(
                                                builder,
                                                null_rids.empty() ? nullptr : null_rids.data(),
                                                static_cast<uint32_t>(null_rids.size()),
                                                seg_empty) != 0) {
                                            d_failed.store(true);
                                            return;
                                        }
                                    }
                                    continue;
                                }

                                uint32_t seg_ne = 0;
                                uint32_t total_cbytes = 0;
                                for (idx_t i = 0; i < cnt; ++i) {
                                    if (fsst_lens[i] > 0u) {
                                        ++seg_ne;
                                        total_cbytes += fsst_lens[i];
                                    }
                                }
                                if (total_cbytes > fv.dict_size) {
                                    d_failed.store(true);
                                    return;
                                }

                                fsst_coffs.clear();
                                fsst_clens.clear();
                                fsst_rids.clear();
                                if (seg_ne > 0u) {
                                    if (fsst_coffs.capacity() < static_cast<size_t>(seg_ne)) {
                                        fsst_coffs.reserve(static_cast<size_t>(seg_ne));
                                        fsst_clens.reserve(static_cast<size_t>(seg_ne));
                                        fsst_rids.reserve(static_cast<size_t>(seg_ne));
                                    }
                                }

                                uint32_t run_end = 0;
                                for (idx_t i = 0; i < cnt; ++i) {
                                    const uint32_t clen = fsst_lens[i];
                                    const idx_t abs_r = seg->start + i;
                                    if (clen == 0u) {
                                        if (!vreader.IsValid(abs_r)) {
                                            null_rids.push_back(static_cast<uint32_t>(abs_r));
                                        } else {
                                            ++seg_empty;
                                        }
                                        continue;
                                    }
                                    run_end += clen;
                                    if (run_end > total_cbytes) {
                                        d_failed.store(true);
                                        return;
                                    }
                                    if (!vreader.all_valid_fast && !vreader.IsValid(abs_r)) {
                                        null_rids.push_back(static_cast<uint32_t>(abs_r));
                                        continue;
                                    }
                                    fsst_coffs.push_back(total_cbytes - run_end);
                                    fsst_clens.push_back(clen);
                                    fsst_rids.push_back(static_cast<uint32_t>(abs_r));
                                }

                                if (!fsst_rids.empty()) {
                                    const uint8_t *seg_cbytes = fv.base + fv.dict_end - total_cbytes;
                                    if (store->dict_builder_push_fsst_seg(
                                            builder, seg_cbytes, total_cbytes,
                                            fsst_coffs.data(), fsst_clens.data(),
                                            fsst_rids.data(),
                                            static_cast<uint32_t>(fsst_rids.size()),
                                            fv.sym_table, fv.sym_len) != 0) {
                                        d_failed.store(true);
                                        return;
                                    }
                                }
                                if (!null_rids.empty() || seg_empty > 0) {
                                    if (store->dict_builder_mark_nulls(
                                            builder,
                                            null_rids.empty() ? nullptr : null_rids.data(),
                                            static_cast<uint32_t>(null_rids.size()),
                                            seg_empty) != 0) {
                                        d_failed.store(true);
                                        return;
                                    }
                                }
                            }
                        }
                    }
                    if (!d_failed.load(std::memory_order_relaxed)) {
                        if (!flush_fb()) {
                            d_failed.store(true);
                        }
                    }
                } catch (...) {
                    d_failed.store(true);
                }
            };

            vector<std::thread> d_threads;
            for (unsigned w = 1; w < nw; ++w) d_threads.emplace_back(dict_worker_fn, w);
            dict_worker_fn(0);
            for (auto &t : d_threads) t.join();

            int finish_rc = 1;
            if (!d_failed.load()) {
                finish_rc = store->dict_builder_finish(builder);
            }
            store->dict_builder_destroy(builder);
            if (finish_rc == 0) {
                tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_DICT);
                return true;
            }
        }
    }

    // Fallback when global dictionary overflows (>3.9 GiB unique bytes or >33M uniques):
    // build COL_VARCHAR_FLAT or COL_VARCHAR_COMP.
    struct WorkerBuf {
        std::vector<uint8_t> dict_bytes;
        std::vector<uint32_t> dict_lens;
        std::vector<uint32_t> dict_weights;
        std::vector<uint32_t> dict_first_row; // only used if flat layout chosen

        std::vector<uint8_t> fsst_cbytes;
        std::vector<uint32_t> fsst_coffs;
        std::vector<uint32_t> fsst_clens;
        std::vector<uint32_t> fsst_row_ids;
        std::vector<uint32_t> fsst_row_seg;
        std::vector<uint64_t> fsst_sym_table;
        std::vector<uint8_t> fsst_sym_len;
        std::vector<uint32_t> fsst_blk_seg;
        std::vector<uint32_t> fsst_blk_rstart;
        std::vector<uint32_t> fsst_blk_rend;

        // Track row ranges owned by this worker for O(1) parallel rebasing of row_ref
        std::vector<std::pair<uint32_t, uint32_t>> row_ranges;
        uint64_t empty_rows = 0;
        uint64_t null_rows = 0;
        uint64_t raw_nonempty_bytes = 0;
        uint64_t nonempty_rows = 0;
        bool has_len_overflow = false;
    };
    std::vector<WorkerBuf> wbufs(nw);
    std::vector<uint16_t> row_len(size_t(total_rows), 0u);
    std::vector<uint32_t> row_ref(size_t(total_rows), 0xFFFFFFFFu);

    ParallelTableScanState parallel;
    dt.GetStorage().InitializeParallelScan(ctx, parallel);
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);
    const idx_t col_primary = col_idx.GetPrimaryIndex();
    std::atomic<bool> failed{false};

    auto worker_fn = [&](unsigned w) {
        try {
            auto &wb = wbufs[w];
            TableScanState st;
            st.Initialize({col_idx}, ctx, nullptr);
            DataChunk fb_chunk;
            fb_chunk.Initialize(ctx, {LogicalType::VARCHAR});
            std::vector<uint32_t> unpack_buf(STANDARD_VECTOR_SIZE + 64u);
            std::vector<uint32_t> fsst_lens;
            std::vector<uint32_t> dict_counts;
            std::vector<uint32_t> dict_map;

            while (!failed.load(std::memory_order_relaxed)) {
                if (!dt.GetStorage().NextParallelScan(ctx, parallel, st)) break;
                auto &ts = st.table_state;
                RowGroup *rg = ts.row_group;
                if (!rg || rg->GetCommittedRowCount() != rg->count) {
                    failed.store(true);
                    return;
                }
                const uint32_t rg_start = static_cast<uint32_t>(rg->start);
                const uint32_t rg_end = static_cast<uint32_t>(rg->start + rg->count);
                wb.row_ranges.emplace_back(rg_start, rg_end);

                auto &cs = ts.column_scans[0];
                bool fast_rg = (cs.current != nullptr);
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
                if (fast_rg && !vreader.Init(rg, col_primary, cs)) {
                    fast_rg = false;
                }

                if (!fast_rg) {
                    idx_t abs_r = rg->start;
                    for (;;) {
                        fb_chunk.Reset();
                        rg->Scan(tx, ts, fb_chunk);
                        const idx_t n = fb_chunk.size();
                        if (!n) break;
                        UnifiedVectorFormat f;
                        fb_chunk.data[0].ToUnifiedFormat(n, f);
                        const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
                        const bool all_valid = f.validity.AllValid();
                        for (idx_t i = 0; i < n; ++i, ++abs_r) {
                            const auto j = f.sel->get_index(i);
                            if (!all_valid && !f.validity.RowIsValid(j)) {
                                row_len[abs_r] = 0xFFFFu;
                                row_ref[abs_r] = 0xFFFFFFFFu;
                                wb.null_rows++;
                                continue;
                            }
                            const auto &sv = strs[j];
                            const uint32_t len = static_cast<uint32_t>(sv.GetSize());
                            if (len == 0u) {
                                row_len[abs_r] = 0u;
                                row_ref[abs_r] = 0xFFFFFFFFu;
                                wb.empty_rows++;
                                continue;
                            }
                            const uint32_t did = static_cast<uint32_t>(wb.dict_lens.size());
                            const uint8_t *p = reinterpret_cast<const uint8_t *>(sv.GetData());
                            wb.dict_bytes.insert(wb.dict_bytes.end(), p, p + len);
                            wb.dict_lens.push_back(len);
                            wb.dict_weights.push_back(1u);
                            wb.dict_first_row.push_back(static_cast<uint32_t>(abs_r));
                            row_len[abs_r] = (len >= 65534u) ? 0xFFFEu : static_cast<uint16_t>(len);
                            if (len >= 65534u) wb.has_len_overflow = true;
                            row_ref[abs_r] = did;
                            wb.raw_nonempty_bytes += len;
                            wb.nonempty_rows++;
                        }
                    }
                    continue;
                }

                // Fast persistent segment path
                for (auto *seg = cs.current; seg; seg = cs.segment_tree->GetNextSegment(seg)) {
                    if (failed.load(std::memory_order_relaxed)) return;
                    const auto ct = seg->GetCompressionFunction().type;
                    if (ct == CompressionType::COMPRESSION_DICTIONARY) {
                        PackedDictBlockView dv;
                        if (!dv.Pin(seg)) {
                            failed.store(true);
                            return;
                        }
                        dict_counts.assign(dv.entries, 0u);
                        dict_map.assign(dv.entries, 0xFFFFFFFFu);

                        // Pass 1: unpack codes, count multiplicities, record row_len & temp code
                        if (dv.width == 0u) {
                            // All code 0 => all NULL
                            for (idx_t i = 0; i < dv.seg_count; ++i) {
                                row_len[seg->start + i] = 0xFFFFu;
                                row_ref[seg->start + i] = 0xFFFFFFFFu;
                            }
                            wb.null_rows += dv.seg_count;
                            continue;
                        }
                        for (idx_t br = 0; br < dv.seg_count; br += STANDARD_VECTOR_SIZE) {
                            const idx_t n = std::min<idx_t>(STANDARD_VECTOR_SIZE, dv.seg_count - br);
                            const idx_t read = BitpackingPrimitives::RoundUpToAlgorithmGroupSize(n);
                            BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                data_ptr_cast(unpack_buf.data()),
                                const_cast<data_ptr_t>(dv.packed_codes + (br * dv.width) / 8u),
                                read, dv.width);
                            for (idx_t i = 0; i < n; ++i) {
                                const uint32_t code = unpack_buf[i];
                                if (code >= dv.entries) {
                                    failed.store(true);
                                    return;
                                }
                                dict_counts[code]++;
                                const idx_t abs_r = seg->start + br + i;
                                if (code == 0u) {
                                    row_len[abs_r] = 0xFFFFu;
                                    row_ref[abs_r] = 0xFFFFFFFFu;
                                } else if (code == dv.empty_code) {
                                    row_len[abs_r] = 0u;
                                    row_ref[abs_r] = 0xFFFFFFFFu;
                                } else {
                                    const uint32_t slen = dv.idx_buf[code] - dv.idx_buf[code - 1u];
                                    row_len[abs_r] = (slen >= 65534u) ? 0xFFFEu : static_cast<uint16_t>(slen);
                                    if (slen >= 65534u) wb.has_len_overflow = true;
                                    if (dict_map[code] == 0xFFFFFFFFu) {
                                        const uint32_t did = static_cast<uint32_t>(wb.dict_lens.size());
                                        dict_map[code] = did;
                                        uint32_t ltmp = 0;
                                        const uint8_t *sp = dv.StringPtr(code, ltmp);
                                        wb.dict_bytes.insert(wb.dict_bytes.end(), sp, sp + ltmp);
                                        wb.dict_lens.push_back(ltmp);
                                        wb.dict_weights.push_back(0u);
                                        wb.dict_first_row.push_back(static_cast<uint32_t>(abs_r));
                                    }
                                    row_ref[abs_r] = dict_map[code];
                                }
                            }
                        }
                        wb.null_rows += dict_counts[0];
                        if (dv.empty_code != UINT32_MAX) wb.empty_rows += dict_counts[dv.empty_code];
                        for (uint32_t code = 1u; code < dv.entries; ++code) {
                            const uint32_t cnt = dict_counts[code];
                            if (!cnt || code == dv.empty_code) continue;
                            const uint32_t did = dict_map[code];
                            wb.dict_weights[did] = cnt;
                            wb.raw_nonempty_bytes += uint64_t(cnt) * wb.dict_lens[did];
                            wb.nonempty_rows += cnt;
                        }
                    } else {
                        // COMPRESSION_FSST segment
                        PackedFsstBlockView fv;
                        if (!fv.Pin(seg)) {
                            failed.store(true);
                            return;
                        }
                        const idx_t cnt = fv.seg_count;
                        const idx_t aligned = BitpackingPrimitives::RoundUpToAlgorithmGroupSize(cnt);
                        if (fsst_lens.size() < aligned) fsst_lens.resize(aligned);
                        if (fv.width == 0u) {
                            std::memset(fsst_lens.data(), 0, cnt * sizeof(uint32_t));
                        } else {
                            BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                data_ptr_cast(fsst_lens.data()),
                                const_cast<data_ptr_t>(fv.packed_lens), aligned, fv.width);
                        }
                        if (!fv.has_symtable) {
                            for (idx_t i = 0; i < cnt; ++i) {
                                const idx_t abs_r = seg->start + i;
                                if (!vreader.IsValid(abs_r)) {
                                    row_len[abs_r] = 0xFFFFu;
                                    wb.null_rows++;
                                } else {
                                    row_len[abs_r] = 0u;
                                    wb.empty_rows++;
                                }
                                row_ref[abs_r] = 0xFFFFFFFFu;
                            }
                            continue;
                        }

                        // Count non-empty FSST rows in this segment first
                        uint32_t seg_ne = 0;
                        uint32_t total_cbytes = 0;
                        for (idx_t i = 0; i < cnt; ++i) {
                            if (fsst_lens[i] > 0u) {
                                ++seg_ne;
                                total_cbytes += fsst_lens[i];
                            }
                        }
                        if (seg_ne == 0u) {
                            for (idx_t i = 0; i < cnt; ++i) {
                                const idx_t abs_r = seg->start + i;
                                if (!vreader.IsValid(abs_r)) {
                                    row_len[abs_r] = 0xFFFFu;
                                    wb.null_rows++;
                                } else {
                                    row_len[abs_r] = 0u;
                                    wb.empty_rows++;
                                }
                                row_ref[abs_r] = 0xFFFFFFFFu;
                            }
                            continue;
                        }

                        const uint32_t seg_id = static_cast<uint32_t>(wb.fsst_sym_table.size() / 256u);
                        wb.fsst_sym_table.insert(wb.fsst_sym_table.end(), fv.sym_table, fv.sym_table + 256);
                        wb.fsst_sym_len.insert(wb.fsst_sym_len.end(), fv.sym_len, fv.sym_len + 256);

                        const uint32_t seg_row_base = static_cast<uint32_t>(wb.fsst_coffs.size());
                        const uint32_t cbyte_base = static_cast<uint32_t>(wb.fsst_cbytes.size());
                        uint32_t run_end = 0;
                        for (idx_t i = 0; i < cnt; ++i) {
                            const uint32_t clen = fsst_lens[i];
                            const idx_t abs_r = seg->start + i;
                            if (clen == 0u) {
                                if (!vreader.IsValid(abs_r)) {
                                    row_len[abs_r] = 0xFFFFu;
                                    wb.null_rows++;
                                } else {
                                    row_len[abs_r] = 0u;
                                    wb.empty_rows++;
                                }
                                row_ref[abs_r] = 0xFFFFFFFFu;
                                continue;
                            }
                            run_end += clen;
                            if (run_end > fv.dict_size) {
                                failed.store(true);
                                return;
                            }
                            const uint8_t *cp = fv.base + fv.dict_end - run_end;
                            const uint32_t dlen = TqexHostFsstMeasureLen(cp, clen, fv.sym_len);
                            row_len[abs_r] = (dlen >= 65534u) ? 0xFFFEu : static_cast<uint16_t>(dlen);
                            if (dlen >= 65534u) wb.has_len_overflow = true;

                            const uint32_t fidx = static_cast<uint32_t>(wb.fsst_coffs.size());
                            const uint32_t coff = static_cast<uint32_t>(wb.fsst_cbytes.size());
                            wb.fsst_cbytes.insert(wb.fsst_cbytes.end(), cp, cp + clen);
                            wb.fsst_coffs.push_back(coff);
                            wb.fsst_clens.push_back(clen);
                            wb.fsst_row_ids.push_back(static_cast<uint32_t>(abs_r));
                            wb.fsst_row_seg.push_back(seg_id);
                            row_ref[abs_r] = 0x80000000u | fidx;
                            wb.raw_nonempty_bytes += dlen;
                            wb.nonempty_rows++;
                        }
                        const uint32_t seg_row_end = static_cast<uint32_t>(wb.fsst_coffs.size());
                        for (uint32_t r = seg_row_base; r < seg_row_end; r += 256u) {
                            wb.fsst_blk_seg.push_back(seg_id);
                            wb.fsst_blk_rstart.push_back(r);
                            wb.fsst_blk_rend.push_back(std::min<uint32_t>(r + 256u, seg_row_end));
                        }
                        (void)cbyte_base;
                    }
                }
            }
        } catch (...) {
            failed.store(true);
        }
    };

    vector<std::thread> threads;
    for (unsigned w = 1; w < nw; ++w) threads.emplace_back(worker_fn, w);
    worker_fn(0);
    for (auto &t : threads) t.join();
    if (failed.load()) return false;

    uint64_t tot_raw = 0, tot_ne = 0, tot_empty = 0, tot_null = 0;
    bool any_overflow = false;
    for (unsigned w = 0; w < nw; ++w) {
        tot_raw += wbufs[w].raw_nonempty_bytes;
        tot_ne += wbufs[w].nonempty_rows;
        tot_empty += wbufs[w].empty_rows;
        tot_null += wbufs[w].null_rows;
        any_overflow = any_overflow || wbufs[w].has_len_overflow;
    }

    // Automatic general-purpose layout selection:
    //   <= 1.2 GiB total raw string bytes => STR_LAYOUT_FLAT (zero-copy direct VRAM access!)
    //   >  1.2 GiB total raw string bytes => STR_LAYOUT_COMPRESSED (Weighted Dict + GPU FSST!)
    constexpr uint64_t kFlatRawThreshold = 1200ULL << 20;
    if (tot_raw <= kFlatRawThreshold && tot_ne <= (1ULL << 30)) {
        // Compute per-worker flat prefix offsets
        std::vector<uint64_t> w_byte_off(nw + 1, 0), w_ne_off(nw + 1, 0);
        for (unsigned w = 0; w < nw; ++w) {
            w_byte_off[w + 1] = w_byte_off[w] + wbufs[w].raw_nonempty_bytes;
            w_ne_off[w + 1] = w_ne_off[w] + wbufs[w].nonempty_rows;
        }
        std::vector<uint8_t> flat_bytes(static_cast<size_t>(tot_raw));
        std::vector<uint32_t> flat_ends(static_cast<size_t>(tot_ne) + 1u, 0u);
        std::vector<uint32_t> flat_row_ids(static_cast<size_t>(tot_ne), 0u);

        auto build_flat = [&](unsigned w) {
            const auto &wb = wbufs[w];
            // Build local dict byte offsets
            std::vector<uint64_t> d_offs(wb.dict_lens.size() + 1u, 0u);
            for (size_t i = 0; i < wb.dict_lens.size(); ++i) d_offs[i + 1] = d_offs[i] + wb.dict_lens[i];

            uint64_t bpos = w_byte_off[w];
            uint64_t rpos = w_ne_off[w];
            for (const auto &rng : wb.row_ranges) {
                for (uint32_t r = rng.first; r < rng.second; ++r) {
                    const uint32_t ref = row_ref[r];
                    if (ref == 0xFFFFFFFFu) continue;
                    flat_ends[rpos] = static_cast<uint32_t>(bpos);
                    flat_row_ids[rpos] = r;
                    if ((ref & 0x80000000u) == 0u) {
                        const uint32_t len = wb.dict_lens[ref];
                        if (len) std::memcpy(flat_bytes.data() + bpos, wb.dict_bytes.data() + d_offs[ref], len);
                        bpos += len;
                    } else {
                        const uint32_t fi = ref & 0x7FFFFFFFu;
                        const uint32_t seg = wb.fsst_row_seg[fi];
                        const uint32_t dlen = TqexHostFsstDecode(
                            wb.fsst_cbytes.data() + wb.fsst_coffs[fi], wb.fsst_clens[fi],
                            wb.fsst_sym_table.data() + seg * 256u,
                            wb.fsst_sym_len.data() + seg * 256u,
                            flat_bytes.data() + bpos);
                        bpos += dlen;
                    }
                    ++rpos;
                }
            }
        };
        threads.clear();
        for (unsigned w = 1; w < nw; ++w) threads.emplace_back(build_flat, w);
        build_flat(0);
        for (auto &t : threads) t.join();
        flat_ends[tot_ne] = static_cast<uint32_t>(tot_raw);

        if (store->upload_varchar_flat(key, flat_bytes.data(), tot_raw, flat_ends.data(),
                                       flat_row_ids.data(), static_cast<uint32_t>(tot_ne),
                                       row_len.data(), total_rows, tot_empty, tot_null) != 0) {
            return false;
        }
        tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_FLAT);
        return true;
    }

    // Compressed Dict + Raw FSST layout for wide VARCHAR columns!
    std::vector<uint64_t> db_off(nw + 1, 0), de_off(nw + 1, 0);
    std::vector<uint64_t> fcb_off(nw + 1, 0), fr_off(nw + 1, 0), fseg_off(nw + 1, 0), fblk_off(nw + 1, 0);
    for (unsigned w = 0; w < nw; ++w) {
        const auto &wb = wbufs[w];
        db_off[w + 1] = db_off[w] + wb.dict_bytes.size();
        de_off[w + 1] = de_off[w] + wb.dict_lens.size();
        fcb_off[w + 1] = fcb_off[w] + wb.fsst_cbytes.size();
        fr_off[w + 1] = fr_off[w] + wb.fsst_coffs.size();
        fseg_off[w + 1] = fseg_off[w] + wb.fsst_sym_table.size() / 256u;
        fblk_off[w + 1] = fblk_off[w] + wb.fsst_blk_seg.size();
    }
    if (db_off[nw] >= (1ULL << 32) || fcb_off[nw] >= (1ULL << 32)) return false;

    std::vector<uint8_t> g_dict_bytes(static_cast<size_t>(db_off[nw]));
    std::vector<uint32_t> g_dict_ends(static_cast<size_t>(de_off[nw]) + 1u, 0u);
    std::vector<uint32_t> g_dict_weights(static_cast<size_t>(de_off[nw]), 0u);

    std::vector<uint8_t> g_fsst_cbytes(static_cast<size_t>(fcb_off[nw]));
    std::vector<uint32_t> g_fsst_coffs(static_cast<size_t>(fr_off[nw]));
    std::vector<uint32_t> g_fsst_clens(static_cast<size_t>(fr_off[nw]));
    std::vector<uint32_t> g_fsst_row_ids(static_cast<size_t>(fr_off[nw]));
    std::vector<uint32_t> g_fsst_row_seg(static_cast<size_t>(fr_off[nw]));
    std::vector<uint64_t> g_fsst_sym_table(static_cast<size_t>(fseg_off[nw]) * 256u);
    std::vector<uint8_t> g_fsst_sym_len(static_cast<size_t>(fseg_off[nw]) * 256u);
    std::vector<uint32_t> g_fsst_blk_seg(static_cast<size_t>(fblk_off[nw]));
    std::vector<uint32_t> g_fsst_blk_rstart(static_cast<size_t>(fblk_off[nw]));
    std::vector<uint32_t> g_fsst_blk_rend(static_cast<size_t>(fblk_off[nw]));

    auto merge_comp = [&](unsigned w) {
        const auto &wb = wbufs[w];
        if (!wb.dict_bytes.empty()) {
            std::memcpy(g_dict_bytes.data() + db_off[w], wb.dict_bytes.data(), wb.dict_bytes.size());
        }
        uint32_t cur_db = static_cast<uint32_t>(db_off[w]);
        for (size_t i = 0; i < wb.dict_lens.size(); ++i) {
            g_dict_ends[de_off[w] + i] = cur_db;
            g_dict_weights[de_off[w] + i] = wb.dict_weights[i];
            cur_db += wb.dict_lens[i];
        }
        if (!wb.fsst_cbytes.empty()) {
            std::memcpy(g_fsst_cbytes.data() + fcb_off[w], wb.fsst_cbytes.data(), wb.fsst_cbytes.size());
        }
        const uint32_t cb_add = static_cast<uint32_t>(fcb_off[w]);
        const uint32_t seg_add = static_cast<uint32_t>(fseg_off[w]);
        const uint32_t fr_add = static_cast<uint32_t>(fr_off[w]);
        for (size_t i = 0; i < wb.fsst_coffs.size(); ++i) {
            g_fsst_coffs[fr_add + i] = wb.fsst_coffs[i] + cb_add;
            g_fsst_clens[fr_add + i] = wb.fsst_clens[i];
            g_fsst_row_ids[fr_add + i] = wb.fsst_row_ids[i];
            g_fsst_row_seg[fr_add + i] = wb.fsst_row_seg[i] + seg_add;
        }
        if (!wb.fsst_sym_table.empty()) {
            std::memcpy(g_fsst_sym_table.data() + seg_add * 256u, wb.fsst_sym_table.data(),
                        wb.fsst_sym_table.size() * sizeof(uint64_t));
            std::memcpy(g_fsst_sym_len.data() + seg_add * 256u, wb.fsst_sym_len.data(),
                        wb.fsst_sym_len.size());
        }
        const uint32_t blk_add = static_cast<uint32_t>(fblk_off[w]);
        for (size_t i = 0; i < wb.fsst_blk_seg.size(); ++i) {
            g_fsst_blk_seg[blk_add + i] = wb.fsst_blk_seg[i] + seg_add;
            g_fsst_blk_rstart[blk_add + i] = wb.fsst_blk_rstart[i] + fr_add;
            g_fsst_blk_rend[blk_add + i] = wb.fsst_blk_rend[i] + fr_add;
        }
        // Rebase row_ref for all row groups owned by this worker
        const uint32_t de_add = static_cast<uint32_t>(de_off[w]);
        if (de_add > 0 || fr_add > 0) {
            for (const auto &rng : wb.row_ranges) {
                for (uint32_t r = rng.first; r < rng.second; ++r) {
                    const uint32_t ref = row_ref[r];
                    if (ref == 0xFFFFFFFFu) continue;
                    if ((ref & 0x80000000u) == 0u) row_ref[r] = ref + de_add;
                    else row_ref[r] = 0x80000000u | ((ref & 0x7FFFFFFFu) + fr_add);
                }
            }
        }
    };

    threads.clear();
    for (unsigned w = 1; w < nw; ++w) threads.emplace_back(merge_comp, w);
    merge_comp(0);
    for (auto &t : threads) t.join();
    g_dict_ends[de_off[nw]] = static_cast<uint32_t>(db_off[nw]);

    tqex_gpu_store::VarcharCompUpload up{};
    up.dict_bytes = g_dict_bytes.data();
    up.dict_nbytes = db_off[nw];
    up.dict_ends = g_dict_ends.data();
    up.dict_weights = g_dict_weights.data();
    up.num_dict_entries = static_cast<uint32_t>(de_off[nw]);
    up.fsst_cbytes = g_fsst_cbytes.data();
    up.fsst_cbytes_len = fcb_off[nw];
    up.fsst_coffs = g_fsst_coffs.data();
    up.fsst_clens = g_fsst_clens.data();
    up.fsst_row_ids = g_fsst_row_ids.data();
    up.fsst_row_seg = g_fsst_row_seg.data();
    up.fsst_sym_table = g_fsst_sym_table.data();
    up.fsst_sym_len = g_fsst_sym_len.data();
    up.fsst_blk_seg = g_fsst_blk_seg.data();
    up.fsst_blk_rstart = g_fsst_blk_rstart.data();
    up.fsst_blk_rend = g_fsst_blk_rend.data();
    up.num_fsst_rows = static_cast<uint32_t>(fr_off[nw]);
    up.num_fsst_segs = static_cast<uint32_t>(fseg_off[nw]);
    up.num_fsst_blocks = static_cast<uint32_t>(fblk_off[nw]);
    up.row_len = row_len.data();
    up.row_ref = row_ref.data();
    up.has_len_overflow = any_overflow ? 1 : 0;
    up.total_rows = total_rows;
    up.empty_rows = tot_empty;
    up.null_rows = tot_null;

    if (store->upload_varchar_comp(key, &up) != 0) {
        return false;
    }
    tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_COMP);
    return true;
}

static bool EnsureGpuVarcharColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                   unsigned workers,
                                   const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) return false;
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (!total_rows || total_rows > (1ULL << 30)) return false;

    const uint64_t th = TqexGpuTableHash(dt);
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{th, total_rows, cidx, 0};
    const int32_t cur_layout = store->has_col(key);
    if (cur_layout == tqex_gpu_store::COL_VARCHAR_DICT ||
        cur_layout == tqex_gpu_store::COL_VARCHAR_FLAT ||
        cur_layout == tqex_gpu_store::COL_VARCHAR_COMP) {
        tqex::SetStorageColLayout(cur_layout);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(th, cidx);
    return EnsureGpuVarcharColumnUnlocked(ctx, dt, th, total_rows, col_idx, workers, store);
}

// ============================================================================
// Compressed Persistent Column & Sparse RowGroup Loaders (Strict -std=c++11)
// ============================================================================

struct GpuFixedCompColSpec {
    StorageIndex col_idx;
    LogicalType col_type;

    GpuFixedCompColSpec() : col_idx(), col_type(LogicalType::INVALID) {}
    GpuFixedCompColSpec(StorageIndex idx, const LogicalType &type)
        : col_idx(idx), col_type(type) {}
};

static bool EnsureGpuFixedCompColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt,
                                             uint64_t table_hash, uint64_t total_rows,
                                             StorageIndex col_idx, const LogicalType &col_type,
                                             const tqex_gpu_store::GpuColumnStoreAPI *store,
                                             bool allow_fallback, unsigned fallback_workers,
                                             size_t read_threads = 12u) {
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
        tqex::SetStorageColLayout(cur);
        return true;
    }

    if (store->upload_fixed_comp) {
        tqex::FixedCompSegmentBatch batch;
        if (tqex::ReadPersistentFixedColumnSegmentsParallel(ctx, dt, col_idx, col_type, batch,
                                                            read_threads) &&
            !batch.segs.empty() && batch.total_rows == total_rows) {
            if (store->upload_fixed_comp(
                    key, batch.segs.data(), static_cast<uint32_t>(batch.segs.size()), total_rows,
                    static_cast<int32_t>(batch.src_width), static_cast<int32_t>(batch.is_signed),
                    batch.has_null ? 1 : 0) == 0) {
                tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
                tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(batch.segs.size()));
                return true;
            }
        }
    }

    tqex::AddStorageRgScanFallback(1);
    if (!allow_fallback) {
        return false;
    }
    return EnsureGpuFixedColumnUnlocked(ctx, dt, table_hash, total_rows, col_idx, col_type,
                                        fallback_workers, store);
}

static bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                     uint64_t total_rows, StorageIndex col_idx,
                                     const LogicalType &col_type,
                                     const tqex_gpu_store::GpuColumnStoreAPI *store,
                                     bool allow_fallback = true) {
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
        tqex::SetStorageColLayout(cur);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    const unsigned fb_workers = TqexGpuStoreWorkers(ctx, total_rows);
    return EnsureGpuFixedCompColumnUnlocked(ctx, dt, table_hash, total_rows, col_idx, col_type,
                                            store, allow_fallback, fb_workers);
}

static bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                     const LogicalType &col_type,
                                     const tqex_gpu_store::GpuColumnStoreAPI *store,
                                     bool allow_fallback = true) {
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    return EnsureGpuFixedCompColumn(ctx, dt, TqexGpuTableHash(dt), total_rows, col_idx, col_type,
                                    store, allow_fallback);
}

static bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                      uint64_t total_rows,
                                      const std::vector<GpuFixedCompColSpec> &cols,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback = true) {
    if (cols.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    std::vector<GpuFixedCompColSpec> missing;
    std::vector<uint32_t> missing_cidxs;
    std::unordered_set<uint32_t> seen;
    missing.reserve(cols.size());
    missing_cidxs.reserve(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        const uint32_t cidx = static_cast<uint32_t>(cols[i].col_idx.GetPrimaryIndex());
        if (!seen.insert(cidx).second) {
            continue;
        }
        const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        missing.push_back(cols[i]);
        missing_cidxs.push_back(cidx);
    }
    if (missing.empty()) {
        return true;
    }
    if (missing.size() == 1u) {
        return EnsureGpuFixedCompColumn(ctx, dt, table_hash, total_rows, missing[0].col_idx,
                                        missing[0].col_type, store, allow_fallback);
    }

    // Acquire all required stripes once in ascending global order, then upload up to 4 columns
    // concurrently (bounded by the 4 PinnedRingPool slots to avoid contention).
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, missing_cidxs);
    const size_t num_workers = std::min<size_t>(4u, missing.size());
    const size_t read_threads =
        (num_workers <= 1u) ? 12u : std::max<size_t>(3u, (12u + num_workers - 1u) / num_workers);
    const unsigned fb_workers = std::max<unsigned>(
        1u, TqexGpuStoreWorkers(ctx, total_rows) / static_cast<unsigned>(num_workers));

    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&]() {
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= missing.size()) {
                    return;
                }
                if (!EnsureGpuFixedCompColumnUnlocked(ctx, dt, table_hash, total_rows,
                                                      missing[idx].col_idx, missing[idx].col_type,
                                                      store, allow_fallback, fb_workers,
                                                      read_threads)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    vector<std::thread> threads;
    try {
        for (size_t w = 1u; w < num_workers; ++w) {
            threads.emplace_back(worker_fn);
        }
    } catch (...) {
        failed.store(true, std::memory_order_release);
        for (size_t w = 0u; w < threads.size(); ++w) {
            if (threads[w].joinable()) {
                threads[w].join();
            }
        }
        return false;
    }
    worker_fn();
    for (size_t w = 0u; w < threads.size(); ++w) {
        if (threads[w].joinable()) {
            threads[w].join();
        }
    }
    return !failed.load(std::memory_order_acquire);
}

static bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                                      const std::vector<GpuFixedCompColSpec> &cols,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback = true) {
    if (cols.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    return EnsureGpuFixedCompColumns(ctx, dt, TqexGpuTableHash(dt), total_rows, cols, store,
                                     allow_fallback);
}

static bool EnsureGpuVarcharNativeCompColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt,
                                                     uint64_t table_hash, uint64_t total_rows,
                                                     StorageIndex col_idx,
                                                     const tqex_gpu_store::GpuColumnStoreAPI *store,
                                                     bool allow_fallback, unsigned fallback_workers,
                                                     size_t read_threads = 12u) {
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
    const int32_t cur_locked = store->has_col(key);
    if (cur_locked == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
        tqex::SetStorageColLayout(cur_locked);
        return true;
    }
    if (allow_fallback && (cur_locked == tqex_gpu_store::COL_VARCHAR_DICT ||
                           cur_locked == tqex_gpu_store::COL_VARCHAR_FLAT ||
                           cur_locked == tqex_gpu_store::COL_VARCHAR_COMP)) {
        tqex::SetStorageColLayout(cur_locked);
        return true;
    }

    if (store->upload_varchar_native_comp) {
        tqex::VarcharNativeSegmentBatch batch;
        if (tqex::ReadPersistentVarcharColumnSegmentsParallel(ctx, dt, col_idx, batch, true,
                                                              read_threads) &&
            !batch.segs.empty() && batch.total_rows == total_rows) {
            if (store->upload_varchar_native_comp(
                    key, batch.segs.data(), static_cast<uint32_t>(batch.segs.size()), total_rows,
                    batch.has_null ? 1 : 0) == 0) {
                tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
                const uint64_t comp_segs = (batch.segs.size() >= batch.fallback_segments)
                                               ? (batch.segs.size() - batch.fallback_segments)
                                               : 0ULL;
                if (comp_segs > 0ULL) {
                    tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(comp_segs));
                }
                if (batch.fallback_segments > 0ULL) {
                    tqex::AddStorageRgScanFallback(static_cast<int64_t>(batch.fallback_segments));
                }
                return true;
            }
        }
    }

    tqex::AddStorageRgScanFallback(1);
    if (!allow_fallback) {
        return false;
    }
    return EnsureGpuVarcharColumnUnlocked(ctx, dt, table_hash, total_rows, col_idx,
                                          fallback_workers, store);
}

static bool EnsureGpuVarcharNativeCompColumn(ClientContext &ctx, DuckTableEntry &dt,
                                             uint64_t table_hash, uint64_t total_rows,
                                             StorageIndex col_idx,
                                             const tqex_gpu_store::GpuColumnStoreAPI *store,
                                             bool allow_fallback = true) {
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
        tqex::SetStorageColLayout(cur);
        return true;
    }
    if (allow_fallback && (cur == tqex_gpu_store::COL_VARCHAR_DICT ||
                           cur == tqex_gpu_store::COL_VARCHAR_FLAT ||
                           cur == tqex_gpu_store::COL_VARCHAR_COMP)) {
        tqex::SetStorageColLayout(cur);
        return true;
    }

    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    const unsigned fb_workers = TqexGpuStoreWorkers(ctx, total_rows);
    return EnsureGpuVarcharNativeCompColumnUnlocked(ctx, dt, table_hash, total_rows, col_idx, store,
                                                    allow_fallback, fb_workers, 12u);
}

static bool EnsureGpuVarcharNativeCompColumn(ClientContext &ctx, DuckTableEntry &dt,
                                             StorageIndex col_idx,
                                             const tqex_gpu_store::GpuColumnStoreAPI *store,
                                             bool allow_fallback = true) {
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    return EnsureGpuVarcharNativeCompColumn(ctx, dt, TqexGpuTableHash(dt), total_rows, col_idx,
                                            store, allow_fallback);
}

static size_t GpuVarcharConcurrentMemCap(ClientContext &ctx, DuckTableEntry &dt,
                                         uint64_t total_rows, size_t max_cols) {
    size_t cap = std::min<size_t>(4u, max_cols);
    if (tqex::CanUseDirectReadOnlyFileView(dt)) {
        // DirectReadOnlyFileView maps persistent blocks read-only via POSIX mmap with 0 bytes
        // pinned in DuckDB BufferManager, so up to 4 concurrent column loaders are safe.
        return cap;
    }
    if (total_rows >= 20000000ULL) {
        const idx_t max_mem = BufferManager::GetBufferManager(ctx).GetMaxMemory();
        if (max_mem > 0) {
            const size_t mem_cap =
                std::max<size_t>(1u, static_cast<size_t>(max_mem / (5ULL << 30)));
            if (cap > mem_cap) {
                cap = mem_cap;
            }
        }
    }
    return cap;
}

static bool EnsureGpuVarcharNativeCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                                              uint64_t table_hash, uint64_t total_rows,
                                              const std::vector<StorageIndex> &cols,
                                              const tqex_gpu_store::GpuColumnStoreAPI *store,
                                              bool allow_fallback = true) {
    if (cols.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    std::vector<StorageIndex> missing;
    std::vector<uint32_t> missing_cidxs;
    std::unordered_set<uint32_t> seen;
    missing.reserve(cols.size());
    missing_cidxs.reserve(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        const uint32_t cidx = static_cast<uint32_t>(cols[i].GetPrimaryIndex());
        if (!seen.insert(cidx).second) {
            continue;
        }
        const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        if (allow_fallback && (cur == tqex_gpu_store::COL_VARCHAR_DICT ||
                               cur == tqex_gpu_store::COL_VARCHAR_FLAT ||
                               cur == tqex_gpu_store::COL_VARCHAR_COMP)) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        missing.push_back(cols[i]);
        missing_cidxs.push_back(cidx);
    }
    if (missing.empty()) {
        return true;
    }
    if (missing.size() == 1u) {
        return EnsureGpuVarcharNativeCompColumn(ctx, dt, table_hash, total_rows, missing[0], store,
                                                allow_fallback);
    }

    // Acquire all required stripes once in ascending global order, then upload up to 4 string
    // columns concurrently (bounded by PinnedRingPool slots and BufferManager memory limit).
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, missing_cidxs);
    const size_t num_workers = GpuVarcharConcurrentMemCap(ctx, dt, total_rows, missing.size());
    const unsigned fb_workers = std::max<unsigned>(
        1u, TqexGpuStoreWorkers(ctx, total_rows) / static_cast<unsigned>(num_workers));
    const size_t read_threads =
        (num_workers <= 1u) ? 12u : std::max<size_t>(4u, (16u + num_workers - 1u) / num_workers);

    if (num_workers <= 1u) {
        for (size_t i = 0; i < missing.size(); ++i) {
            if (!EnsureGpuVarcharNativeCompColumnUnlocked(ctx, dt, table_hash, total_rows,
                                                          missing[i], store, allow_fallback,
                                                          fb_workers, 12u)) {
                return false;
            }
        }
        return true;
    }

    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&]() {
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= missing.size()) {
                    return;
                }
                if (!EnsureGpuVarcharNativeCompColumnUnlocked(ctx, dt, table_hash, total_rows,
                                                              missing[idx], store, allow_fallback,
                                                              fb_workers, read_threads)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    vector<std::thread> threads;
    try {
        for (size_t w = 1u; w < num_workers; ++w) {
            threads.emplace_back(worker_fn);
        }
    } catch (...) {
        failed.store(true, std::memory_order_release);
        for (size_t w = 0u; w < threads.size(); ++w) {
            if (threads[w].joinable()) {
                threads[w].join();
            }
        }
        return false;
    }
    worker_fn();
    for (size_t w = 0u; w < threads.size(); ++w) {
        if (threads[w].joinable()) {
            threads[w].join();
        }
    }
    return !failed.load(std::memory_order_acquire);
}

static bool EnsureGpuVarcharNativeCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                                              const std::vector<StorageIndex> &cols,
                                              const tqex_gpu_store::GpuColumnStoreAPI *store,
                                              bool allow_fallback = true) {
    if (cols.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    return EnsureGpuVarcharNativeCompColumns(ctx, dt, TqexGpuTableHash(dt), total_rows, cols, store,
                                             allow_fallback);
}

// Concurrently loads missing fixed and VARCHAR native compressed columns under one ascending-order
// ScopedGpuUploadStripes acquisition (bounded by PinnedRingPool slots and BufferManager memory).
static bool EnsureGpuMixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                      uint64_t total_rows,
                                      const std::vector<GpuFixedCompColSpec> &fixed_cols,
                                      const std::vector<StorageIndex> &str_cols,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback = true) {
    if (fixed_cols.empty() && str_cols.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    std::vector<GpuFixedCompColSpec> missing_fixed;
    std::vector<StorageIndex> missing_str;
    std::vector<uint32_t> all_cidxs;
    std::unordered_set<uint32_t> seen_fixed;
    std::unordered_set<uint32_t> seen_str;

    for (size_t i = 0; i < fixed_cols.size(); ++i) {
        const uint32_t cidx = static_cast<uint32_t>(fixed_cols[i].col_idx.GetPrimaryIndex());
        if (!seen_fixed.insert(cidx).second) {
            continue;
        }
        const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        missing_fixed.push_back(fixed_cols[i]);
        all_cidxs.push_back(cidx);
    }
    for (size_t i = 0; i < str_cols.size(); ++i) {
        const uint32_t cidx = static_cast<uint32_t>(str_cols[i].GetPrimaryIndex());
        if (!seen_str.insert(cidx).second) {
            continue;
        }
        const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        if (allow_fallback && (cur == tqex_gpu_store::COL_VARCHAR_DICT ||
                               cur == tqex_gpu_store::COL_VARCHAR_FLAT ||
                               cur == tqex_gpu_store::COL_VARCHAR_COMP)) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        missing_str.push_back(str_cols[i]);
        all_cidxs.push_back(cidx);
    }

    if (missing_str.empty() && missing_fixed.empty()) {
        return true;
    }
    if (missing_str.empty()) {
        const bool ok = EnsureGpuFixedCompColumns(ctx, dt, table_hash, total_rows, missing_fixed,
                                                  store, allow_fallback);
        if (ok && !str_cols.empty()) {
            const uint32_t last_scidx = static_cast<uint32_t>(str_cols.back().GetPrimaryIndex());
            const tqex_gpu_store::ColKey skey{table_hash, total_rows, last_scidx, 0};
            const int32_t slayout = store->has_col(skey);
            if (slayout != tqex_gpu_store::COL_ABSENT) {
                tqex::SetStorageColLayout(slayout);
            }
        }
        return ok;
    }
    if (missing_fixed.empty()) {
        return EnsureGpuVarcharNativeCompColumns(ctx, dt, table_hash, total_rows, missing_str,
                                                 store, allow_fallback);
    }

    struct MixedColTask {
        bool is_str;
        StorageIndex col_idx;
        LogicalType col_type;
    };
    std::vector<MixedColTask> tasks;
    tasks.reserve(missing_str.size() + missing_fixed.size());
    for (size_t i = 0; i < missing_str.size(); ++i) {
        MixedColTask t;
        t.is_str = true;
        t.col_idx = missing_str[i];
        t.col_type = LogicalType::VARCHAR;
        tasks.push_back(t);
    }
    for (size_t i = 0; i < missing_fixed.size(); ++i) {
        MixedColTask t;
        t.is_str = false;
        t.col_idx = missing_fixed[i].col_idx;
        t.col_type = missing_fixed[i].col_type;
        tasks.push_back(t);
    }

    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, all_cidxs);
    const size_t num_workers = std::min<size_t>(4u, tasks.size());
    const size_t str_mem_cap = GpuVarcharConcurrentMemCap(ctx, dt, total_rows, missing_str.size());
    const bool serialize_str = (missing_str.size() > 1u && str_mem_cap <= 1u);
    const unsigned fb_workers = std::max<unsigned>(
        1u, TqexGpuStoreWorkers(ctx, total_rows) / static_cast<unsigned>(num_workers));
    const size_t read_threads =
        (num_workers <= 1u) ? 12u : std::max<size_t>(4u, (16u + num_workers - 1u) / num_workers);

    std::mutex str_serial_mu;
    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&]() {
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= tasks.size()) {
                    return;
                }
                const MixedColTask &task = tasks[idx];
                bool ok = false;
                if (task.is_str) {
                    if (serialize_str) {
                        std::lock_guard<std::mutex> slk(str_serial_mu);
                        ok = EnsureGpuVarcharNativeCompColumnUnlocked(
                            ctx, dt, table_hash, total_rows, task.col_idx, store, allow_fallback,
                            fb_workers, read_threads);
                    } else {
                        ok = EnsureGpuVarcharNativeCompColumnUnlocked(
                            ctx, dt, table_hash, total_rows, task.col_idx, store, allow_fallback,
                            fb_workers, read_threads);
                    }
                } else {
                    ok = EnsureGpuFixedCompColumnUnlocked(ctx, dt, table_hash, total_rows,
                                                          task.col_idx, task.col_type, store,
                                                          allow_fallback, fb_workers, read_threads);
                }
                if (!ok) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    vector<std::thread> threads;
    try {
        for (size_t w = 1u; w < num_workers; ++w) {
            threads.emplace_back(worker_fn);
        }
    } catch (...) {
        failed.store(true, std::memory_order_release);
        for (size_t w = 0u; w < threads.size(); ++w) {
            if (threads[w].joinable()) {
                threads[w].join();
            }
        }
        return false;
    }
    worker_fn();
    for (size_t w = 0u; w < threads.size(); ++w) {
        if (threads[w].joinable()) {
            threads[w].join();
        }
    }
    if (failed.load(std::memory_order_acquire)) {
        return false;
    }
    if (!missing_str.empty()) {
        const uint32_t last_scidx = static_cast<uint32_t>(missing_str.back().GetPrimaryIndex());
        const tqex_gpu_store::ColKey skey{table_hash, total_rows, last_scidx, 0};
        const int32_t slayout = store->has_col(skey);
        if (slayout != tqex_gpu_store::COL_ABSENT) {
            tqex::SetStorageColLayout(slayout);
        }
    }
    return true;
}

static bool EnsureGpuSparseRgFixed(ClientContext &ctx, RowGroupCollection &coll,
                                   uint64_t table_hash, uint64_t total_rows, StorageIndex col_idx,
                                   const LogicalType &col_type,
                                   const std::vector<tqex::RowGroupInfo> &surviving,
                                   const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (surviving.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !store->has_sparse_rg ||
        !store->upload_sparse_rg_fixed || total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    bool any_missing = false;
    for (size_t i = 0; i < surviving.size(); ++i) {
        if (surviving[i].row_count == 0u) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, surviving[i].rg_idx) !=
            tqex_gpu_store::COL_FIXED_COMP) {
            any_missing = true;
            break;
        }
    }
    if (!any_missing) {
        tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
        return true;
    }

    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    std::vector<tqex::RowGroupInfo> missing_rgs;
    std::unordered_set<uint32_t> seen_rgs;
    missing_rgs.reserve(surviving.size());
    for (size_t i = 0; i < surviving.size(); ++i) {
        const tqex::RowGroupInfo &rg = surviving[i];
        if (rg.row_count == 0u || !seen_rgs.insert(rg.rg_idx).second) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, rg.rg_idx) ==
            tqex_gpu_store::COL_FIXED_COMP) {
            continue;
        }
        missing_rgs.push_back(rg);
    }
    if (missing_rgs.empty()) {
        tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
        return true;
    }

    if (missing_rgs.size() < 8u) {
        tqex::FixedCompSegmentBatch batch;
        for (size_t i = 0; i < missing_rgs.size(); ++i) {
            const tqex::RowGroupInfo &rg = missing_rgs[i];
            if (!tqex::ReadPersistentFixedRowGroupByIdx(ctx, coll, rg.rg_idx, col_idx, col_type,
                                                        true, batch) ||
                batch.segs.empty() || batch.total_rows != rg.row_count) {
                tqex::AddStorageRgScanFallback(1);
                return false;
            }
            if (store->upload_sparse_rg_fixed(
                    table_hash, total_rows, cidx, rg.rg_idx, rg.row_start, rg.row_count,
                    batch.segs.data(), static_cast<uint32_t>(batch.segs.size()),
                    static_cast<int32_t>(batch.src_width), static_cast<int32_t>(batch.is_signed),
                    batch.has_null ? 1 : 0) != 0) {
                return false;
            }
            tqex::AddStorageRgLoaded(1);
            tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(batch.segs.size()));
        }
        tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
        return true;
    }

    const size_t num_workers = std::min<size_t>(4u, missing_rgs.size());
    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&]() {
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            tqex::FixedCompSegmentBatch batch;
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= missing_rgs.size()) {
                    return;
                }
                const tqex::RowGroupInfo &rg = missing_rgs[idx];
                if (!tqex::ReadPersistentFixedRowGroupByIdx(ctx, coll, rg.rg_idx, col_idx, col_type,
                                                            true, batch) ||
                    batch.segs.empty() || batch.total_rows != rg.row_count) {
                    tqex::AddStorageRgScanFallback(1);
                    failed.store(true, std::memory_order_release);
                    return;
                }
                if (store->upload_sparse_rg_fixed(
                        table_hash, total_rows, cidx, rg.rg_idx, rg.row_start, rg.row_count,
                        batch.segs.data(), static_cast<uint32_t>(batch.segs.size()),
                        static_cast<int32_t>(batch.src_width),
                        static_cast<int32_t>(batch.is_signed), batch.has_null ? 1 : 0) != 0) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
                tqex::AddStorageRgLoaded(1);
                tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(batch.segs.size()));
                batch.Clear();
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    vector<std::thread> threads;
    try {
        for (size_t w = 1u; w < num_workers; ++w) {
            threads.emplace_back(worker_fn);
        }
    } catch (...) {
        failed.store(true, std::memory_order_release);
        for (size_t w = 0u; w < threads.size(); ++w) {
            if (threads[w].joinable()) {
                threads[w].join();
            }
        }
        return false;
    }
    worker_fn();
    for (size_t w = 0u; w < threads.size(); ++w) {
        if (threads[w].joinable()) {
            threads[w].join();
        }
    }
    if (failed.load(std::memory_order_acquire)) {
        return false;
    }
    tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
    return true;
}

static bool EnsureGpuSparseRgVarchar(ClientContext &ctx, RowGroupCollection &coll,
                                     uint64_t table_hash, uint64_t total_rows, StorageIndex col_idx,
                                     const std::vector<tqex::RowGroupInfo> &surviving,
                                     const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (surviving.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !store->has_sparse_rg ||
        !store->upload_sparse_rg_varchar || total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    bool any_missing = false;
    for (size_t i = 0; i < surviving.size(); ++i) {
        if (surviving[i].row_count == 0u) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, surviving[i].rg_idx) !=
            tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
            any_missing = true;
            break;
        }
    }
    if (!any_missing) {
        tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
        return true;
    }

    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    std::vector<tqex::RowGroupInfo> missing_rgs;
    std::unordered_set<uint32_t> seen_rgs;
    missing_rgs.reserve(surviving.size());
    for (size_t i = 0; i < surviving.size(); ++i) {
        const tqex::RowGroupInfo &rg = surviving[i];
        if (rg.row_count == 0u || !seen_rgs.insert(rg.rg_idx).second) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, rg.rg_idx) ==
            tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
            continue;
        }
        missing_rgs.push_back(rg);
    }
    if (missing_rgs.empty()) {
        tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
        return true;
    }

    if (missing_rgs.size() < 8u) {
        tqex::VarcharNativeSegmentBatch batch;
        for (size_t i = 0; i < missing_rgs.size(); ++i) {
            const tqex::RowGroupInfo &rg = missing_rgs[i];
            if (!tqex::ReadPersistentVarcharRowGroupByIdx(ctx, coll, rg.rg_idx, col_idx, true,
                                                          batch, true) ||
                batch.segs.empty() || batch.total_rows != rg.row_count) {
                tqex::AddStorageRgScanFallback(1);
                return false;
            }
            if (store->upload_sparse_rg_varchar(
                    table_hash, total_rows, cidx, rg.rg_idx, rg.row_start, rg.row_count,
                    batch.segs.data(), static_cast<uint32_t>(batch.segs.size()),
                    batch.has_null ? 1 : 0) != 0) {
                return false;
            }
            tqex::AddStorageRgLoaded(1);
            const uint64_t comp_segs = (batch.segs.size() >= batch.fallback_segments)
                                           ? (batch.segs.size() - batch.fallback_segments)
                                           : 0ULL;
            if (comp_segs > 0ULL) {
                tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(comp_segs));
            }
            if (batch.fallback_segments > 0ULL) {
                tqex::AddStorageRgScanFallback(static_cast<int64_t>(batch.fallback_segments));
            }
        }
        tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
        return true;
    }

    const size_t num_workers = std::min<size_t>(4u, missing_rgs.size());
    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&]() {
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            tqex::VarcharNativeSegmentBatch batch;
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= missing_rgs.size()) {
                    return;
                }
                const tqex::RowGroupInfo &rg = missing_rgs[idx];
                if (!tqex::ReadPersistentVarcharRowGroupByIdx(ctx, coll, rg.rg_idx, col_idx, true,
                                                              batch, true) ||
                    batch.segs.empty() || batch.total_rows != rg.row_count) {
                    tqex::AddStorageRgScanFallback(1);
                    failed.store(true, std::memory_order_release);
                    return;
                }
                if (store->upload_sparse_rg_varchar(
                        table_hash, total_rows, cidx, rg.rg_idx, rg.row_start, rg.row_count,
                        batch.segs.data(), static_cast<uint32_t>(batch.segs.size()),
                        batch.has_null ? 1 : 0) != 0) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
                tqex::AddStorageRgLoaded(1);
                const uint64_t comp_segs = (batch.segs.size() >= batch.fallback_segments)
                                               ? (batch.segs.size() - batch.fallback_segments)
                                               : 0ULL;
                if (comp_segs > 0ULL) {
                    tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(comp_segs));
                }
                if (batch.fallback_segments > 0ULL) {
                    tqex::AddStorageRgScanFallback(static_cast<int64_t>(batch.fallback_segments));
                }
                batch.Clear();
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    vector<std::thread> threads;
    try {
        for (size_t w = 1u; w < num_workers; ++w) {
            threads.emplace_back(worker_fn);
        }
    } catch (...) {
        failed.store(true, std::memory_order_release);
        for (size_t w = 0u; w < threads.size(); ++w) {
            if (threads[w].joinable()) {
                threads[w].join();
            }
        }
        return false;
    }
    worker_fn();
    for (size_t w = 0u; w < threads.size(); ++w) {
        if (threads[w].joinable()) {
            threads[w].join();
        }
    }
    if (failed.load(std::memory_order_acquire)) {
        return false;
    }
    tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
    return true;
}

static bool TqexExtractIntConstant(const Value &v, int64_t &out) {
    if (v.IsNull()) return false;
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT: out = v.GetValue<int8_t>(); return true;
    case LogicalTypeId::SMALLINT: out = v.GetValue<int16_t>(); return true;
    case LogicalTypeId::INTEGER: out = v.GetValue<int32_t>(); return true;
    case LogicalTypeId::BIGINT: out = v.GetValue<int64_t>(); return true;
    case LogicalTypeId::DATE: out = v.GetValue<date_t>().days; return true;
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: out = v.GetValue<timestamp_t>().value; return true;
    default: return false;
    }
}

static bool TqexExtractSingleIntFilter(const TableFilter &tf, int32_t &pred_op_out, int64_t &val_out) {
    using namespace tqex_tcr_fused;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) {
        const auto &opt = tf.Cast<OptionalFilter>();
        return opt.child_filter && TqexExtractSingleIntFilter(*opt.child_filter, pred_op_out, val_out);
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        const TableFilter *found = nullptr;
        for (const auto &ch : conj.child_filters) {
            if (!ch) continue;
            if (ch->filter_type == TableFilterType::IS_NOT_NULL) continue;
            if (found) return false;
            found = ch.get();
        }
        return found && TqexExtractSingleIntFilter(*found, pred_op_out, val_out);
    }
    if (tf.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &cmp = tf.Cast<ConstantFilter>();
    int64_t c = 0;
    if (!TqexExtractIntConstant(cmp.constant, c)) return false;
    switch (cmp.comparison_type) {
    case ExpressionType::COMPARE_NOTEQUAL:
        pred_op_out = PRED_NE;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_EQUAL:
        pred_op_out = PRED_EQ;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        pred_op_out = PRED_GT;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_LESSTHAN:
        pred_op_out = PRED_LT;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        if (c == std::numeric_limits<int64_t>::min()) return false;
        pred_op_out = PRED_GT;
        val_out = c - 1LL;
        return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        if (c == std::numeric_limits<int64_t>::max()) return false;
        pred_op_out = PRED_LT;
        val_out = c + 1LL;
        return true;
    default:
        return false;
    }
}

} // namespace
#endif // TQEX_PACKED_VARCHAR_130
