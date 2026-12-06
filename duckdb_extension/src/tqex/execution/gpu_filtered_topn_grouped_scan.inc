// SPDX-License-Identifier: Apache-2.0
// Resident GPU Filtered Point-Lookup, Top-N & Selective Grouped Dispatchers (strict C++11 compatible!):
//   - TryGpuPointSelect         (selective point-equality FILTERED_SCAN)
//   - TryGpuFilteredTopN        (filtered ORDER BY LIMIT Top-N scan)
//   - TryGpuSelectiveGrouped    (selective multi-predicate grouped COUNT(*))
// Zero benchmark hacks; fail-closed on any unsupported filter/expression/order/type.

#ifdef TQEX_PACKED_VARCHAR_130

namespace {

static bool GpuFiltTopNTraceEnabled() {
    const char *v = std::getenv("TQEX_RES_FILTERED_TOPN_TRACE");
    return v && std::strcmp(v, "1") == 0;
}

static bool GpuFiltTopNIsFixedType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        return true;
    default:
        return false;
    }
}

static bool GpuFiltTopNExtractConstForType(const Value &val, const LogicalType &col_type,
                                        int64_t &out) {
    if (val.IsNull()) return false;
    try {
        const Value cast_v = (val.type() == col_type) ? val : val.DefaultCastAs(col_type);
        return TqexExtractIntConstant(cast_v, out);
    } catch (...) {
        return false;
    }
}

static Value GpuFiltTopNFixedValue(const LogicalType &type, int64_t v) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
        return Value::TINYINT(NumericCast<int8_t>(v));
    case LogicalTypeId::SMALLINT:
        return Value::SMALLINT(NumericCast<int16_t>(v));
    case LogicalTypeId::INTEGER:
        return Value::INTEGER(NumericCast<int32_t>(v));
    case LogicalTypeId::BIGINT:
        return Value::BIGINT(v);
    case LogicalTypeId::DATE:
        return Value::DATE(date_t(NumericCast<int32_t>(v)));
    case LogicalTypeId::TIMESTAMP:
        return Value::TIMESTAMP(timestamp_t(v));
    case LogicalTypeId::TIMESTAMP_TZ:
        return Value::TIMESTAMPTZ(timestamp_tz_t(v));
    default:
        throw InternalException("unsupported resident GPU fixed output type");
    }
}

// Self-contained streaming DuckDB -> GPU Global Dictionary (COL_VARCHAR_DICT) loader.
// Fast-paths in O(1) if the column is already resident as COL_VARCHAR_DICT.
struct GpuFiltTopNDictBuilderGuard {
    void *builder;
    const tqex_gpu_store::GpuColumnStoreAPI *store;
    GpuFiltTopNDictBuilderGuard(void *b, const tqex_gpu_store::GpuColumnStoreAPI *s)
        : builder(b), store(s) {}
    ~GpuFiltTopNDictBuilderGuard() {
        if (builder && store && store->dict_builder_destroy) {
            store->dict_builder_destroy(builder);
        }
    }
};

static bool EnsureGpuFiltTopNVarcharDict(ClientContext &ctx, DuckTableEntry &dt,
                                      StorageIndex col_idx, unsigned workers,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (!total_rows || total_rows > (1ULL << 30)) return false;

    const uint64_t th = TqexGpuTableHash(dt);
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{th, total_rows, cidx, 0};
    const int32_t cur_layout = store->has_col(key);
    if (cur_layout == tqex_gpu_store::COL_VARCHAR_DICT) return true;
    if (cur_layout == tqex_gpu_store::COL_ABSENT) {
        if (EnsureGpuVarcharColumn(ctx, dt, col_idx, workers, store) &&
            store->has_col(key) == tqex_gpu_store::COL_VARCHAR_DICT) {
            return true;
        }
    }

    if (!store->dict_builder_create || !store->dict_builder_push_fsst_seg ||
        !store->dict_builder_push_flat_rows || !store->dict_builder_mark_nulls ||
        !store->dict_builder_finish || !store->dict_builder_destroy) {
        return false;
    }

    void *builder = store->dict_builder_create(key, total_rows);
    if (!builder) return false;
    GpuFiltTopNDictBuilderGuard guard(builder, store);

    ParallelTableScanState parallel;
    dt.GetStorage().InitializeParallelScan(ctx, parallel);
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);
    const idx_t col_primary = col_idx.GetPrimaryIndex();

    std::mutex builder_mu;
    std::atomic<bool> failed(false);

    const unsigned nw = std::max(1u, std::min(workers, 8u));
    auto worker_fn = [&](unsigned) {
        try {
            TableScanState st;
            st.Initialize({col_idx}, ctx, nullptr);
            DataChunk fb_chunk;
            fb_chunk.Initialize(ctx, {LogicalType::VARCHAR});
            std::vector<uint32_t> unpack_buf(static_cast<size_t>(STANDARD_VECTOR_SIZE) + 64u);
            std::vector<uint32_t> fsst_lens;

            std::vector<uint8_t> flat_bytes;
            std::vector<uint32_t> flat_ends;
            std::vector<uint32_t> flat_rids;
            std::vector<uint32_t> null_rids;
            uint64_t empty_delta = 0ULL;
            flat_ends.push_back(0u);

            std::vector<uint8_t> fsst_cbytes;
            std::vector<uint32_t> fsst_coffs;
            std::vector<uint32_t> fsst_clens;
            std::vector<uint32_t> fsst_rids;

            auto flush_flat = [&]() -> bool {
                if (flat_rids.empty()) return true;
                std::lock_guard<std::mutex> lk(builder_mu);
                if (failed.load(std::memory_order_relaxed)) return false;
                const int rc = store->dict_builder_push_flat_rows(
                    builder,
                    flat_bytes.empty() ? nullptr : flat_bytes.data(),
                    static_cast<uint32_t>(flat_bytes.size()),
                    flat_ends.data(),
                    flat_rids.data(),
                    static_cast<uint32_t>(flat_rids.size()));
                flat_bytes.clear();
                flat_ends.clear();
                flat_ends.push_back(0u);
                flat_rids.clear();
                if (rc != 0) {
                    failed.store(true);
                    return false;
                }
                return true;
            };

            auto flush_nulls = [&]() -> bool {
                if (null_rids.empty() && empty_delta == 0ULL) return true;
                std::lock_guard<std::mutex> lk(builder_mu);
                if (failed.load(std::memory_order_relaxed)) return false;
                const int rc = store->dict_builder_mark_nulls(
                    builder,
                    null_rids.empty() ? nullptr : null_rids.data(),
                    static_cast<uint32_t>(null_rids.size()),
                    empty_delta);
                null_rids.clear();
                empty_delta = 0ULL;
                if (rc != 0) {
                    failed.store(true);
                    return false;
                }
                return true;
            };

            while (!failed.load(std::memory_order_relaxed)) {
                if (!dt.GetStorage().NextParallelScan(ctx, parallel, st)) break;
                auto &ts = st.table_state;
                RowGroup *rg = ts.row_group;
                if (!rg || rg->GetCommittedRowCount() != rg->count) {
                    failed.store(true);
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
                        if (abs_r + n > total_rows) {
                            failed.store(true);
                            return;
                        }
                        UnifiedVectorFormat f;
                        fb_chunk.data[0].ToUnifiedFormat(n, f);
                        const string_t *strs = UnifiedVectorFormat::GetData<string_t>(f);
                        const bool all_valid = f.validity.AllValid();
                        for (idx_t i = 0; i < n; ++i, ++abs_r) {
                            const idx_t j = f.sel->get_index(i);
                            if (!all_valid && !f.validity.RowIsValid(j)) {
                                null_rids.push_back(static_cast<uint32_t>(abs_r));
                                if (null_rids.size() >= 65536u && !flush_nulls()) return;
                                continue;
                            }
                            const string_t &sv = strs[j];
                            const uint32_t len = static_cast<uint32_t>(sv.GetSize());
                            if (len == 0u) {
                                ++empty_delta;
                                continue;
                            }
                            if (len > (64u << 20)) {
                                failed.store(true);
                                return;
                            }
                            if (flat_bytes.size() + len > (8u << 20) || flat_rids.size() >= 65536u) {
                                if (!flush_flat()) return;
                            }
                            const uint8_t *p = reinterpret_cast<const uint8_t *>(sv.GetData());
                            flat_bytes.insert(flat_bytes.end(), p, p + len);
                            flat_ends.push_back(static_cast<uint32_t>(flat_bytes.size()));
                            flat_rids.push_back(static_cast<uint32_t>(abs_r));
                        }
                    }
                    continue;
                }

                for (auto *seg = cs.current; seg; seg = cs.segment_tree->GetNextSegment(seg)) {
                    if (failed.load(std::memory_order_relaxed)) return;
                    const auto ct = seg->GetCompressionFunction().type;
                    if (ct == CompressionType::COMPRESSION_DICTIONARY) {
                        PackedDictBlockView dv;
                        if (!dv.Pin(seg)) {
                            failed.store(true);
                            return;
                        }
                        if (dv.width == 0u) {
                            for (idx_t i = 0; i < dv.seg_count; ++i) {
                                null_rids.push_back(static_cast<uint32_t>(seg->start + i));
                                if (null_rids.size() >= 65536u && !flush_nulls()) return;
                            }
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
                                const idx_t abs_r = seg->start + br + i;
                                if (code == 0u) {
                                    null_rids.push_back(static_cast<uint32_t>(abs_r));
                                    if (null_rids.size() >= 65536u && !flush_nulls()) return;
                                } else if (code == dv.empty_code) {
                                    ++empty_delta;
                                } else {
                                    uint32_t slen = 0u;
                                    const uint8_t *sp = dv.StringPtr(code, slen);
                                    if (slen == 0u) {
                                        ++empty_delta;
                                        continue;
                                    }
                                    if (slen > (64u << 20)) {
                                        failed.store(true);
                                        return;
                                    }
                                    if (flat_bytes.size() + slen > (8u << 20) ||
                                        flat_rids.size() >= 65536u) {
                                        if (!flush_flat()) return;
                                    }
                                    flat_bytes.insert(flat_bytes.end(), sp, sp + slen);
                                    flat_ends.push_back(static_cast<uint32_t>(flat_bytes.size()));
                                    flat_rids.push_back(static_cast<uint32_t>(abs_r));
                                }
                            }
                        }
                    } else {
                        // COMPRESSION_FSST segment -> push raw compressed bytes directly to GPU!
                        PackedFsstBlockView fv;
                        if (!fv.Pin(seg)) {
                            failed.store(true);
                            return;
                        }
                        const idx_t cnt = fv.seg_count;
                        const idx_t aligned = BitpackingPrimitives::RoundUpToAlgorithmGroupSize(cnt);
                        if (fsst_lens.size() < aligned) fsst_lens.resize(static_cast<size_t>(aligned));
                        if (fv.width == 0u) {
                            std::memset(fsst_lens.data(), 0, static_cast<size_t>(cnt) * sizeof(uint32_t));
                        } else {
                            BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                data_ptr_cast(fsst_lens.data()),
                                const_cast<data_ptr_t>(fv.packed_lens), aligned, fv.width);
                        }
                        if (!fv.has_symtable) {
                            for (idx_t i = 0; i < cnt; ++i) {
                                const idx_t abs_r = seg->start + i;
                                if (!vreader.IsValid(abs_r)) {
                                    null_rids.push_back(static_cast<uint32_t>(abs_r));
                                    if (null_rids.size() >= 65536u && !flush_nulls()) return;
                                } else {
                                    ++empty_delta;
                                }
                            }
                            continue;
                        }

                        fsst_cbytes.clear();
                        fsst_coffs.clear();
                        fsst_clens.clear();
                        fsst_rids.clear();
                        uint32_t run_end = 0u;
                        for (idx_t i = 0; i < cnt; ++i) {
                            const uint32_t clen = fsst_lens[i];
                            const idx_t abs_r = seg->start + i;
                            if (clen == 0u) {
                                if (!vreader.IsValid(abs_r)) {
                                    null_rids.push_back(static_cast<uint32_t>(abs_r));
                                    if (null_rids.size() >= 65536u && !flush_nulls()) return;
                                } else {
                                    ++empty_delta;
                                }
                                continue;
                            }
                            run_end += clen;
                            if (run_end > fv.dict_size) {
                                failed.store(true);
                                return;
                            }
                            const uint8_t *cp = fv.base + fv.dict_end - run_end;
                            const uint32_t coff = static_cast<uint32_t>(fsst_cbytes.size());
                            fsst_cbytes.insert(fsst_cbytes.end(), cp, cp + clen);
                            fsst_coffs.push_back(coff);
                            fsst_clens.push_back(clen);
                            fsst_rids.push_back(static_cast<uint32_t>(abs_r));
                        }
                        if (!fsst_rids.empty()) {
                            std::lock_guard<std::mutex> lk(builder_mu);
                            if (failed.load(std::memory_order_relaxed)) return;
                            const int rc = store->dict_builder_push_fsst_seg(
                                builder, fsst_cbytes.data(),
                                static_cast<uint32_t>(fsst_cbytes.size()),
                                fsst_coffs.data(), fsst_clens.data(), fsst_rids.data(),
                                static_cast<uint32_t>(fsst_rids.size()),
                                fv.sym_table, fv.sym_len);
                            if (rc != 0) {
                                failed.store(true);
                                return;
                            }
                        }
                    }
                }
            }
            if (!failed.load(std::memory_order_relaxed)) {
                (void)flush_flat();
                (void)flush_nulls();
            }
        } catch (...) {
            failed.store(true);
        }
    };

    vector<std::thread> threads;
    for (unsigned w = 1u; w < nw; ++w) threads.emplace_back(worker_fn, w);
    worker_fn(0u);
    for (size_t i = 0; i < threads.size(); ++i) threads[i].join();
    if (failed.load()) return false;

    if (store->dict_builder_finish(builder) != 0) return false;
    return store->has_col(key) == tqex_gpu_store::COL_VARCHAR_DICT;
}

// ============================================================================
// Unified Fail-Closed Predicate Extraction (table_filters + filter_clauses + string_filters)
// ============================================================================
struct GpuFiltTopNPredItem {
    idx_t scan_slot;
    int32_t op;       // tqex_gpu_store::ResPredOp
    int32_t in_count; // 1..8
    int64_t vals[8];
};

struct GpuFiltTopNPredSet {
    std::vector<GpuFiltTopNPredItem> fixed_preds;
    bool has_nonempty_str;
    idx_t nonempty_str_slot;
    bool has_like;
    idx_t like_slot;
    int32_t like_negate;
    std::vector<uint8_t> like_lit;

    GpuFiltTopNPredSet()
        : has_nonempty_str(false), nonempty_str_slot(DConstants::INVALID_INDEX),
          has_like(false), like_slot(DConstants::INVALID_INDEX), like_negate(0) {}
};

static bool GpuFiltTopNMapExprCmp(ExpressionType et, int32_t &op_out) {
    switch (et) {
    case ExpressionType::COMPARE_EQUAL: op_out = tqex_gpu_store::RP_EQ; return true;
    case ExpressionType::COMPARE_NOTEQUAL: op_out = tqex_gpu_store::RP_NE; return true;
    case ExpressionType::COMPARE_LESSTHAN: op_out = tqex_gpu_store::RP_LT; return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: op_out = tqex_gpu_store::RP_LE; return true;
    case ExpressionType::COMPARE_GREATERTHAN: op_out = tqex_gpu_store::RP_GT; return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: op_out = tqex_gpu_store::RP_GE; return true;
    default: return false;
    }
}

static bool GpuFiltTopNMapClauseCmp(int32_t ck, int32_t &op_out) {
    switch (ck) {
    case TQEX_FILTER_COMPARE_EQ: op_out = tqex_gpu_store::RP_EQ; return true;
    case TQEX_FILTER_COMPARE_NE: op_out = tqex_gpu_store::RP_NE; return true;
    case TQEX_FILTER_COMPARE_LT: op_out = tqex_gpu_store::RP_LT; return true;
    case TQEX_FILTER_COMPARE_LE: op_out = tqex_gpu_store::RP_LE; return true;
    case TQEX_FILTER_COMPARE_GT: op_out = tqex_gpu_store::RP_GT; return true;
    case TQEX_FILTER_COMPARE_GE: op_out = tqex_gpu_store::RP_GE; return true;
    default: return false;
    }
}

static void GpuFiltTopNAddPredDedup(std::vector<GpuFiltTopNPredItem> &preds, GpuFiltTopNPredItem item) {
    if (item.op == tqex_gpu_store::RP_IN && item.in_count > 1) {
        std::sort(item.vals, item.vals + item.in_count);
        int32_t uniq = 1;
        for (int32_t i = 1; i < item.in_count; ++i) {
            if (item.vals[i] != item.vals[uniq - 1]) {
                item.vals[uniq++] = item.vals[i];
            }
        }
        item.in_count = uniq;
    }
    if (item.op == tqex_gpu_store::RP_IN && item.in_count == 1) {
        item.op = tqex_gpu_store::RP_EQ;
    }
    for (size_t i = 0; i < preds.size(); ++i) {
        const GpuFiltTopNPredItem &ex = preds[i];
        if (ex.scan_slot == item.scan_slot && ex.op == item.op && ex.in_count == item.in_count) {
            bool same = true;
            for (int32_t k = 0; k < item.in_count; ++k) {
                if (ex.vals[k] != item.vals[k]) {
                    same = false;
                    break;
                }
            }
            if (same) return;
        }
    }
    preds.push_back(item);
}

static bool GpuFiltTopNCollectTableOrEq(const TableFilter &tf, const LogicalType &col_type,
                                     std::vector<int64_t> &vals, int depth) {
    if (depth > 16) return false;
    if (tf.filter_type == TableFilterType::CONJUNCTION_OR) {
        const auto &or_f = tf.Cast<ConjunctionOrFilter>();
        if (or_f.child_filters.empty()) return false;
        for (size_t i = 0; i < or_f.child_filters.size(); ++i) {
            if (!or_f.child_filters[i] ||
                !GpuFiltTopNCollectTableOrEq(*or_f.child_filters[i], col_type, vals, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (tf.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &cmp = tf.Cast<ConstantFilter>();
    if (cmp.comparison_type != ExpressionType::COMPARE_EQUAL) return false;
    int64_t v = 0;
    if (!GpuFiltTopNExtractConstForType(cmp.constant, col_type, v)) return false;
    if (vals.size() >= 8u) return false;
    vals.push_back(v);
    return true;
}

static bool GpuFiltTopNHasInClauseForSlot(const NativePlan &plan, idx_t slot) {
    for (size_t i = 0; i < plan.filter_clauses.size(); ++i) {
        const NativeFilterClauseSpec &c = plan.filter_clauses[i];
        if (c.kind == TQEX_FILTER_CLAUSE_IN && c.column_index >= 0 &&
            static_cast<size_t>(c.column_index) < plan.filter_input_indices.size() &&
            plan.filter_input_indices[static_cast<size_t>(c.column_index)] == slot) {
            return true;
        }
    }
    return false;
}

static bool GpuFiltTopNExtractFixedTableFilter(const NativePlan &plan, const TableFilter &tf,
                                            idx_t slot, const LogicalType &col_type,
                                            std::vector<GpuFiltTopNPredItem> &out_preds,
                                            bool &saw_value_pred, int depth) {
    if (depth > 16) return false;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) {
        // Dynamic performance hint only; DuckDB guarantees correctness without it.
        return true;
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &and_f = tf.Cast<ConjunctionAndFilter>();
        if (and_f.child_filters.empty()) return false;
        bool local_val_pred = false;
        bool saw_not_null = false;
        for (size_t i = 0; i < and_f.child_filters.size(); ++i) {
            if (!and_f.child_filters[i]) continue;
            if (and_f.child_filters[i]->filter_type == TableFilterType::IS_NOT_NULL) {
                saw_not_null = true;
                continue;
            }
            if (!GpuFiltTopNExtractFixedTableFilter(plan, *and_f.child_filters[i], slot, col_type,
                                                 out_preds, local_val_pred, depth + 1)) {
                return false;
            }
        }
        // Only ignore IS_NOT_NULL when a value comparison on the same column already rejects NULLs.
        if (saw_not_null && !local_val_pred) return false;
        if (local_val_pred) saw_value_pred = true;
        return true;
    }
    if (tf.filter_type == TableFilterType::CONSTANT_COMPARISON) {
        const auto &cmp = tf.Cast<ConstantFilter>();
        int32_t op = 0;
        if (!GpuFiltTopNMapExprCmp(cmp.comparison_type, op)) return false;
        int64_t v = 0;
        if (!GpuFiltTopNExtractConstForType(cmp.constant, col_type, v)) return false;
        GpuFiltTopNPredItem item;
        item.scan_slot = slot;
        item.op = op;
        item.in_count = 1;
        for (int k = 0; k < 8; ++k) item.vals[k] = 0;
        item.vals[0] = v;
        GpuFiltTopNAddPredDedup(out_preds, item);
        saw_value_pred = true;
        return true;
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_OR) {
        std::vector<int64_t> vals;
        if (!GpuFiltTopNCollectTableOrEq(tf, col_type, vals, 0) || vals.empty()) return false;
        GpuFiltTopNPredItem item;
        item.scan_slot = slot;
        item.op = tqex_gpu_store::RP_IN;
        item.in_count = static_cast<int32_t>(vals.size());
        for (int k = 0; k < 8; ++k) item.vals[k] = 0;
        for (size_t k = 0; k < vals.size(); ++k) item.vals[k] = vals[k];
        GpuFiltTopNAddPredDedup(out_preds, item);
        saw_value_pred = true;
        return true;
    }
    if (tf.filter_type == TableFilterType::IN_FILTER) {
        // StorageOwnsGroupedComparison & NativeScanOwnsIntegerComparison never skip IN_FILTER,
        // so native_plan.cpp ALWAYS lowers IN_FILTER into plan.filter_clauses (TQEX_FILTER_CLAUSE_IN).
        if (!GpuFiltTopNHasInClauseForSlot(plan, slot)) return false;
        saw_value_pred = true;
        return true;
    }
    return false;
}

static bool GpuFiltTopNVerifyVarcharTableFilter(const NativePlan &plan, const TableFilter &tf,
                                             idx_t slot, int depth) {
    if (depth > 16) return false;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) return true;
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &and_f = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0; i < and_f.child_filters.size(); ++i) {
            if (!and_f.child_filters[i]) continue;
            if (!GpuFiltTopNVerifyVarcharTableFilter(plan, *and_f.child_filters[i], slot, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (tf.filter_type == TableFilterType::CONSTANT_COMPARISON) {
        const auto &cmp = tf.Cast<ConstantFilter>();
        if (cmp.constant.IsNull() || cmp.constant.type().id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        int32_t expect_kind = 0;
        if (cmp.comparison_type == ExpressionType::COMPARE_EQUAL) {
            expect_kind = TQEX_STRING_PREDICATE_EQ;
        } else if (cmp.comparison_type == ExpressionType::COMPARE_NOTEQUAL) {
            expect_kind = TQEX_STRING_PREDICATE_NE;
        } else {
            return false;
        }
        const string lit = cmp.constant.GetValue<string>();
        for (size_t i = 0; i < plan.string_filters.size(); ++i) {
            const NativeStringFilterSpec &sf = plan.string_filters[i];
            if (sf.input_index == slot && sf.negate == 0 && sf.kind == expect_kind &&
                sf.literal.size() == lit.size() &&
                (lit.empty() || std::memcmp(sf.literal.data(), lit.data(), lit.size()) == 0)) {
                return true;
            }
        }
        return false;
    }
    if (tf.filter_type == TableFilterType::EXPRESSION_FILTER) {
        for (size_t i = 0; i < plan.string_filters.size(); ++i) {
            const NativeStringFilterSpec &sf = plan.string_filters[i];
            if (sf.input_index == slot && sf.kind == TQEX_STRING_PREDICATE_LIKE) {
                return true;
            }
        }
        return false;
    }
    return false;
}

static bool GpuFiltTopNCollectClauseOrEq(const NativePlan &plan, int32_t clause_idx,
                                      int32_t &col_idx_out, std::vector<int64_t> &vals,
                                      int depth) {
    if (depth > 32 || clause_idx < 0 ||
        static_cast<size_t>(clause_idx) >= plan.filter_clauses.size()) {
        return false;
    }
    const NativeFilterClauseSpec &c = plan.filter_clauses[static_cast<size_t>(clause_idx)];
    if (c.kind == TQEX_FILTER_CLAUSE_OR) {
        return GpuFiltTopNCollectClauseOrEq(plan, c.left_index, col_idx_out, vals, depth + 1) &&
               GpuFiltTopNCollectClauseOrEq(plan, c.right_index, col_idx_out, vals, depth + 1);
    }
    if (c.kind != TQEX_FILTER_CLAUSE_COMPARE || c.compare_kind != TQEX_FILTER_COMPARE_EQ) {
        return false;
    }
    if (c.column_index < 0 ||
        static_cast<size_t>(c.column_index) >= plan.filter_input_indices.size()) {
        return false;
    }
    if (col_idx_out < 0) {
        col_idx_out = c.column_index;
    } else if (col_idx_out != c.column_index) {
        return false;
    }
    const idx_t slot = plan.filter_input_indices[static_cast<size_t>(c.column_index)];
    if (slot >= plan.scan->output_types.size()) return false;
    const LogicalType &col_type = plan.scan->output_types[slot];
    if (!GpuFiltTopNIsFixedType(col_type)) return false;
    int64_t v = 0;
    if (!GpuFiltTopNExtractConstForType(c.scalar_value, col_type, v)) return false;
    if (vals.size() >= 8u) return false;
    vals.push_back(v);
    return true;
}

static bool GpuFiltTopNExtractClauseTree(const NativePlan &plan, int32_t clause_idx,
                                      std::vector<GpuFiltTopNPredItem> &out_preds, int depth) {
    if (depth > 64 || clause_idx < 0 ||
        static_cast<size_t>(clause_idx) >= plan.filter_clauses.size()) {
        return false;
    }
    const NativeFilterClauseSpec &c = plan.filter_clauses[static_cast<size_t>(clause_idx)];
    if (c.kind == TQEX_FILTER_CLAUSE_AND) {
        return GpuFiltTopNExtractClauseTree(plan, c.left_index, out_preds, depth + 1) &&
               GpuFiltTopNExtractClauseTree(plan, c.right_index, out_preds, depth + 1);
    }
    if (c.kind == TQEX_FILTER_CLAUSE_COMPARE) {
        if (c.column_index < 0 ||
            static_cast<size_t>(c.column_index) >= plan.filter_input_indices.size()) {
            return false;
        }
        const idx_t slot = plan.filter_input_indices[static_cast<size_t>(c.column_index)];
        if (slot >= plan.scan->output_types.size() || slot >= plan.scan->column_ids.size() ||
            plan.scan->column_ids[slot].IsVirtualColumn()) {
            return false;
        }
        const LogicalType &col_type = plan.scan->output_types[slot];
        if (!GpuFiltTopNIsFixedType(col_type)) return false;
        int32_t op = 0;
        if (!GpuFiltTopNMapClauseCmp(c.compare_kind, op)) return false;
        int64_t v = 0;
        if (!GpuFiltTopNExtractConstForType(c.scalar_value, col_type, v)) return false;
        GpuFiltTopNPredItem item;
        item.scan_slot = slot;
        item.op = op;
        item.in_count = 1;
        for (int k = 0; k < 8; ++k) item.vals[k] = 0;
        item.vals[0] = v;
        GpuFiltTopNAddPredDedup(out_preds, item);
        return true;
    }
    if (c.kind == TQEX_FILTER_CLAUSE_IN) {
        if (c.column_index < 0 ||
            static_cast<size_t>(c.column_index) >= plan.filter_input_indices.size() ||
            c.in_values.empty() || c.in_values.size() > 8u) {
            return false;
        }
        const idx_t slot = plan.filter_input_indices[static_cast<size_t>(c.column_index)];
        if (slot >= plan.scan->output_types.size() || slot >= plan.scan->column_ids.size() ||
            plan.scan->column_ids[slot].IsVirtualColumn()) {
            return false;
        }
        const LogicalType &col_type = plan.scan->output_types[slot];
        if (!GpuFiltTopNIsFixedType(col_type)) return false;
        GpuFiltTopNPredItem item;
        item.scan_slot = slot;
        item.op = tqex_gpu_store::RP_IN;
        item.in_count = static_cast<int32_t>(c.in_values.size());
        for (int k = 0; k < 8; ++k) item.vals[k] = 0;
        for (size_t k = 0; k < c.in_values.size(); ++k) {
            if (!GpuFiltTopNExtractConstForType(c.in_values[k], col_type, item.vals[k])) {
                return false;
            }
        }
        GpuFiltTopNAddPredDedup(out_preds, item);
        return true;
    }
    if (c.kind == TQEX_FILTER_CLAUSE_OR) {
        int32_t col_idx = -1;
        std::vector<int64_t> vals;
        if (!GpuFiltTopNCollectClauseOrEq(plan, clause_idx, col_idx, vals, 0) ||
            col_idx < 0 || vals.empty()) {
            return false;
        }
        const idx_t slot = plan.filter_input_indices[static_cast<size_t>(col_idx)];
        if (slot >= plan.scan->column_ids.size() || plan.scan->column_ids[slot].IsVirtualColumn()) {
            return false;
        }
        GpuFiltTopNPredItem item;
        item.scan_slot = slot;
        item.op = tqex_gpu_store::RP_IN;
        item.in_count = static_cast<int32_t>(vals.size());
        for (int k = 0; k < 8; ++k) item.vals[k] = 0;
        for (size_t k = 0; k < vals.size(); ++k) item.vals[k] = vals[k];
        GpuFiltTopNAddPredDedup(out_preds, item);
        return true;
    }
    return false;
}

static bool GpuFiltTopNExtractAllPredicates(const NativePlan &plan, bool allow_like,
                                         size_t max_fixed_preds, GpuFiltTopNPredSet &out) {
    if (!plan.scan) return false;
    const NativeScanSpec &scan = *plan.scan;

    // 1. Inspect every pushed table filter (fail closed on any unknown filter)
    if (scan.table_filters) {
        for (auto it = scan.table_filters->filters.begin();
             it != scan.table_filters->filters.end(); ++it) {
            const idx_t slot = it->first;
            const TableFilter *tf = it->second.get();
            if (!tf) continue;
            if (tf->filter_type == TableFilterType::OPTIONAL_FILTER) continue;
            if (slot >= scan.output_types.size() || slot >= scan.column_ids.size() ||
                scan.column_ids[slot].IsVirtualColumn()) {
                return false;
            }
            const LogicalType &col_type = scan.output_types[slot];
            if (col_type.id() == LogicalTypeId::VARCHAR) {
                if (!StringType::GetCollation(col_type).empty()) return false;
                if (!GpuFiltTopNVerifyVarcharTableFilter(plan, *tf, slot, 0)) return false;
            } else if (GpuFiltTopNIsFixedType(col_type)) {
                bool saw_val = false;
                if (!GpuFiltTopNExtractFixedTableFilter(plan, *tf, slot, col_type,
                                                     out.fixed_preds, saw_val, 0)) {
                    return false;
                }
            } else {
                return false;
            }
        }
    }

    // 2. Inspect residual / native filter_clauses
    if (!plan.filter_clauses.empty()) {
        if (plan.filter_root_index < 0 ||
            static_cast<size_t>(plan.filter_root_index) >= plan.filter_clauses.size()) {
            return false;
        }
        if (!GpuFiltTopNExtractClauseTree(plan, plan.filter_root_index, out.fixed_preds, 0)) {
            return false;
        }
    } else if (plan.filter_root_index >= 0) {
        return false;
    }

    if (out.fixed_preds.size() > max_fixed_preds) return false;

    // 3. Inspect all string_filters
    for (size_t i = 0; i < plan.string_filters.size(); ++i) {
        const NativeStringFilterSpec &sf = plan.string_filters[i];
        if (sf.input_index >= scan.output_types.size() ||
            sf.input_index >= scan.column_ids.size() ||
            scan.column_ids[sf.input_index].IsVirtualColumn() ||
            scan.output_types[sf.input_index].id() != LogicalTypeId::VARCHAR ||
            !StringType::GetCollation(scan.output_types[sf.input_index]).empty()) {
            return false;
        }
        if (sf.kind == TQEX_STRING_PREDICATE_NE && sf.negate == 0 && sf.literal.empty()) {
            if (out.has_nonempty_str && out.nonempty_str_slot != sf.input_index) return false;
            out.has_nonempty_str = true;
            out.nonempty_str_slot = sf.input_index;
            continue;
        }
        if (allow_like && sf.kind == TQEX_STRING_PREDICATE_LIKE &&
            sf.like_kind == TQEX_STRING_LIKE_CONTAINS && sf.literal.size() <= 64u) {
            if (out.has_like) return false;
            out.has_like = true;
            out.like_slot = sf.input_index;
            out.like_negate = sf.negate ? 1 : 0;
            out.like_lit = sf.literal;
            continue;
        }
        return false;
    }
    return true;
}

} // namespace

// ============================================================================
// Entry Point 1: TryGpuPointSelect (Selective Point Lookup)
// ============================================================================
static bool TryGpuPointSelect(ExecutionContext &ctx, const NativePlan &plan,
                                   TqexExecutionSourceState &state, DataChunk &out) {
    if (plan.kind != NativePlanKind::FILTERED_SCAN || !plan.scan || !plan.scan->bind_data ||
        plan.scan->function.name != "seq_scan" || !plan.scan->projection_ids.empty() ||
        state.resident_cache_hit || state.resident_cache_build ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !plan.string_filters.empty() || !plan.string_transforms.empty() || plan.string_case ||
        !plan.expression_instructions.empty() || !plan.expression_outputs.empty() ||
        plan.fused_expression_program || plan.filtered_output_sources.empty() ||
        plan.filtered_output_sources.size() != plan.types.size()) {
        return false;
    }

    const tqex_gpu_store::GpuColumnStoreAPI *store =
        plan.aggregate_backend.Metadata()->GpuColumnStoreAPI();
    if (!store || !store->res_point_select_i64 || !TqexGpuStoreEnabled()) return false;

    const NativeScanSpec &scan = *plan.scan;
    auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table_entry.IsDuckTable()) return false;
    auto &dt = table_entry.Cast<DuckTableEntry>();
    if (!TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) return false;

    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (!total_rows || total_rows > (1ULL << 30)) return false;

    GpuFiltTopNPredSet pset;
    if (!GpuFiltTopNExtractAllPredicates(plan, false, 1u, pset)) return false;
    if (pset.has_nonempty_str || pset.has_like || pset.fixed_preds.size() != 1u) return false;
    const GpuFiltTopNPredItem &pred = pset.fixed_preds[0];
    if (pred.op != tqex_gpu_store::RP_EQ) return false;

    // Validate all output projections upfront
    bool all_output_is_filter_col = true;
    for (idx_t c = 0; c < plan.filtered_output_sources.size(); ++c) {
        const idx_t src = plan.filtered_output_sources[c];
        if (src >= scan.column_ids.size() || src >= scan.output_types.size() ||
            scan.column_ids[src].IsVirtualColumn() || scan.output_types[src] != plan.types[c]) {
            return false;
        }
        if (src != pred.scan_slot) all_output_is_filter_col = false;
    }

    const StorageIndex filter_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[pred.scan_slot]);
    const unsigned sw = TqexGpuStoreWorkers(ctx.client, total_rows);
    plan.aggregate_backend.Wait();
    if (!EnsureGpuFixedColumn(ctx.client, dt, filter_si, scan.output_types[pred.scan_slot], sw, store)) {
        return false;
    }

    std::vector<uint32_t> row_ids(static_cast<size_t>(STANDARD_VECTOR_SIZE), 0u);
    uint32_t match_cnt = 0u;
    const int rc = store->res_point_select_i64(
        TqexGpuTableHash(dt), total_rows,
        static_cast<uint32_t>(filter_si.GetPrimaryIndex()), pred.vals[0],
        static_cast<uint32_t>(STANDARD_VECTOR_SIZE), row_ids.data(), &match_cnt);
    if (GpuFiltTopNTraceEnabled()) {
        std::fprintf(stderr, "TQEX_RES_FILTERED_TOPN_TRACE op=point_select rc=%d matches=%u\n",
                     rc, static_cast<unsigned>(match_cnt));
    }
    if (rc != 0) return false;

    if (match_cnt == 0u) {
        out.SetCardinality(0);
        return true;
    }

    if (all_output_is_filter_col) {
        out.SetCardinality(match_cnt);
        for (idx_t c = 0; c < plan.filtered_output_sources.size(); ++c) {
            const Value v = GpuFiltTopNFixedValue(plan.types[c], pred.vals[0]);
            for (uint32_t r = 0u; r < match_cnt; ++r) {
                out.SetValue(c, r, v);
            }
        }
        return true;
    }

    vector<StorageIndex> storage_cols;
    storage_cols.reserve(plan.filtered_output_sources.size());
    for (idx_t c = 0; c < plan.filtered_output_sources.size(); ++c) {
        storage_cols.push_back(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[plan.filtered_output_sources[c]]));
    }
    Vector rowid_vec(LogicalType::ROW_TYPE, match_cnt);
    row_t *rdata = FlatVector::GetData<row_t>(rowid_vec);
    for (uint32_t i = 0u; i < match_cnt; ++i) rdata[i] = static_cast<row_t>(row_ids[i]);
    auto &tx = DuckTransaction::Get(ctx.client, dt.catalog);
    ColumnFetchState fetch_state;
    DataChunk fetched;
    fetched.Initialize(ctx.client, plan.types);
    dt.GetStorage().Fetch(tx, fetched, storage_cols, rowid_vec, match_cnt, fetch_state);
    if (fetched.size() != match_cnt) {
        throw InternalException("resident GPU point select rowid was not visible in query transaction");
    }
    for (idx_t col = 0; col < fetched.ColumnCount(); ++col) {
        VectorOperations::Copy(fetched.data[col], out.data[col], match_cnt, 0, 0);
    }
    out.SetCardinality(match_cnt);
    return true;
}

// ============================================================================
// Entry Point 2: TryGpuFilteredTopN (Filtered ORDER BY LIMIT)
// ============================================================================
static bool TryGpuFilteredTopN(ExecutionContext &ctx, const NativePlan &plan,
                                    TqexExecutionSourceState &state, DataChunk &out) {
    if (plan.kind != NativePlanKind::ORDERED_FILTERED_SCAN || !plan.scan || !plan.scan->bind_data ||
        plan.scan->function.name != "seq_scan" || !plan.scan->projection_ids.empty() ||
        state.resident_cache_hit || state.resident_cache_build ||
        state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !plan.expression_instructions.empty() || !plan.expression_outputs.empty() ||
        plan.fused_expression_program || !plan.string_transforms.empty() || plan.string_case ||
        plan.ordered_sort_keys.empty() || plan.ordered_sort_keys.size() > 2u ||
        plan.ordered_limit < 0 || plan.ordered_offset < 0 || plan.types.empty()) {
        return false;
    }

    if (plan.ordered_limit == 0) {
        out.SetCardinality(0);
        return true;
    }
    if (plan.ordered_offset > 1024 || plan.ordered_limit > 1024 - plan.ordered_offset) {
        return false;
    }
    const uint32_t window = static_cast<uint32_t>(plan.ordered_limit + plan.ordered_offset);
    if (window == 0u || window > 1024u) return false;

    const tqex_gpu_store::GpuColumnStoreAPI *store =
        plan.aggregate_backend.Metadata()->GpuColumnStoreAPI();
    if (!store || !store->res_filtered_topn || !TqexGpuStoreEnabled()) return false;

    const NativeScanSpec &scan = *plan.scan;
    auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table_entry.IsDuckTable()) return false;
    auto &dt = table_entry.Cast<DuckTableEntry>();
    if (!TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) return false;

    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (!total_rows || total_rows > (1ULL << 30)) return false;

    // Validate ORDER BY keys (1..2 keys, NULLS LAST, fixed or binary VARCHAR)
    for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
        const NativeOrderedSortKeySpec &key = plan.ordered_sort_keys[k];
        if (key.null_order != 0 || (key.order_type != 0 && key.order_type != 1) ||
            key.source_index >= scan.output_types.size() ||
            key.source_index >= scan.column_ids.size() ||
            scan.column_ids[key.source_index].IsVirtualColumn() ||
            scan.output_types[key.source_index] != key.type) {
            return false;
        }
        const bool is_str = (key.type.id() == LogicalTypeId::VARCHAR &&
                             StringType::GetCollation(key.type).empty());
        if (!is_str && !GpuFiltTopNIsFixedType(key.type)) return false;
    }

    GpuFiltTopNPredSet pset;
    if (!GpuFiltTopNExtractAllPredicates(plan, true, 4u, pset)) return false;

    // Validate output projection & check single-VARCHAR direct VRAM emission
    bool direct_single_str = false;
    StorageIndex emit_str_si;
    if (plan.ordered_late_materialized) {
        if (!plan.ordered_fetch_scan || !plan.ordered_fetch_scan->bind_data ||
            plan.ordered_fetch_output_sources.size() != plan.types.size()) {
            return false;
        }
        auto &ftable = plan.ordered_fetch_scan->bind_data->Cast<TableScanBindData>().table;
        if (!ftable.IsDuckTable() ||
            &ftable.Cast<DuckTableEntry>().GetStorage() != &dt.GetStorage()) {
            return false;
        }
        for (idx_t c = 0; c < plan.ordered_fetch_output_sources.size(); ++c) {
            const idx_t src = plan.ordered_fetch_output_sources[c];
            if (src >= plan.ordered_fetch_scan->column_ids.size() ||
                src >= plan.ordered_fetch_scan->output_types.size() ||
                plan.ordered_fetch_scan->column_ids[src].IsVirtualColumn() ||
                plan.ordered_fetch_scan->output_types[src] != plan.types[c]) {
                return false;
            }
        }
        if (plan.types.size() == 1u && plan.types[0].id() == LogicalTypeId::VARCHAR &&
            StringType::GetCollation(plan.types[0]).empty()) {
            const idx_t src = plan.ordered_fetch_output_sources[0];
            emit_str_si = ResolveLateFetchStorageIndex(dt, plan.ordered_fetch_scan->column_ids[src]);
            direct_single_str = true;
        }
    } else {
        if (plan.ordered_output_sources.size() != plan.types.size()) return false;
        for (idx_t c = 0; c < plan.ordered_output_sources.size(); ++c) {
            const idx_t src = plan.ordered_output_sources[c];
            if (src >= scan.column_ids.size() || src >= scan.output_types.size() ||
                scan.column_ids[src].IsVirtualColumn() || scan.output_types[src] != plan.types[c]) {
                return false;
            }
        }
        if (plan.types.size() == 1u && plan.types[0].id() == LogicalTypeId::VARCHAR &&
            StringType::GetCollation(plan.types[0]).empty()) {
            const idx_t src = plan.ordered_output_sources[0];
            emit_str_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[src]);
            direct_single_str = true;
        }
    }

    // Ensure all required columns are resident in the GPU Column Store
    const unsigned sw = TqexGpuStoreWorkers(ctx.client, total_rows);
    plan.aggregate_backend.Wait();

    tqex_gpu_store::ResFilteredTopNSpec spec{};
    spec.table_hash = TqexGpuTableHash(dt);
    spec.row_count = total_rows;
    spec.like_col_idx = tqex_gpu_store::kNoCol;
    spec.nonempty_str_col_idx = tqex_gpu_store::kNoCol;
    spec.num_preds = static_cast<uint32_t>(pset.fixed_preds.size());
    spec.num_order_keys = static_cast<uint32_t>(plan.ordered_sort_keys.size());
    spec.window = window;

    if (pset.has_like) {
        const StorageIndex like_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.like_slot]);
        if (!EnsureGpuFiltTopNVarcharDict(ctx.client, dt, like_si, sw, store)) return false;
        spec.like_col_idx = static_cast<uint32_t>(like_si.GetPrimaryIndex());
        spec.like_lit = pset.like_lit.empty() ? nullptr : pset.like_lit.data();
        spec.like_len = static_cast<uint32_t>(pset.like_lit.size());
        spec.like_negate = pset.like_negate;
    }

    if (pset.has_nonempty_str) {
        const StorageIndex ne_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.nonempty_str_slot]);
        if (!EnsureGpuFiltTopNVarcharDict(ctx.client, dt, ne_si, sw, store)) return false;
        spec.nonempty_str_col_idx = static_cast<uint32_t>(ne_si.GetPrimaryIndex());
    }

    for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
        const GpuFiltTopNPredItem &pr = pset.fixed_preds[p];
        const StorageIndex psi = ResolveLateFetchStorageIndex(dt, scan.column_ids[pr.scan_slot]);
        if (!EnsureGpuFixedColumn(ctx.client, dt, psi, scan.output_types[pr.scan_slot], sw, store)) {
            return false;
        }
        spec.preds[p].col_idx = static_cast<uint32_t>(psi.GetPrimaryIndex());
        spec.preds[p].op = pr.op;
        spec.preds[p].in_count = pr.in_count;
        for (int k = 0; k < 8; ++k) spec.preds[p].vals[k] = pr.vals[k];
    }

    for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
        const NativeOrderedSortKeySpec &key = plan.ordered_sort_keys[k];
        const StorageIndex ksi = ResolveLateFetchStorageIndex(dt, scan.column_ids[key.source_index]);
        const bool is_str = (key.type.id() == LogicalTypeId::VARCHAR);
        if (is_str) {
            if (!EnsureGpuFiltTopNVarcharDict(ctx.client, dt, ksi, sw, store)) return false;
        } else {
            if (!EnsureGpuFixedColumn(ctx.client, dt, ksi, key.type, sw, store)) return false;
        }
        spec.order_col_idx[k] = static_cast<uint32_t>(ksi.GetPrimaryIndex());
        spec.order_is_str[k] = is_str ? 1 : 0;
        spec.order_desc[k] = key.order_type ? 1 : 0;
    }

    uint32_t emit_col_idx = tqex_gpu_store::kNoCol;
    if (direct_single_str) {
        if (!EnsureGpuFiltTopNVarcharDict(ctx.client, dt, emit_str_si, sw, store)) return false;
        emit_col_idx = static_cast<uint32_t>(emit_str_si.GetPrimaryIndex());
    }

    struct ResTopNStrRow {
        string text;
        bool is_null;
        ResTopNStrRow() : is_null(false) {}
    };
    std::vector<ResTopNStrRow> emitted_strs;
    auto str_cb = [](void *u, uint32_t, const uint8_t *bytes, uint32_t len, int32_t is_null) -> int {
        std::vector<ResTopNStrRow> &vec = *static_cast<std::vector<ResTopNStrRow> *>(u);
        ResTopNStrRow row;
        row.is_null = (is_null != 0);
        if (!row.is_null && bytes && len > 0u) {
            row.text.assign(reinterpret_cast<const char *>(bytes), len);
        }
        vec.push_back(std::move(row));
        return 0;
    };

    const bool skip_rowids = (direct_single_str && spec.num_order_keys == 1u &&
                              spec.order_is_str[0] == 1 && emit_col_idx == spec.order_col_idx[0]);
    std::vector<uint32_t> row_ids(skip_rowids ? 0u : static_cast<size_t>(window), 0u);
    uint32_t got_count = 0u;

    const int rc = store->res_filtered_topn(
        &spec,
        skip_rowids ? nullptr : row_ids.data(),
        &got_count,
        direct_single_str ? emit_col_idx : tqex_gpu_store::kNoCol,
        direct_single_str ? static_cast<tqex_gpu_store::ResTopNStrEmitFn>(str_cb) : nullptr,
        direct_single_str ? static_cast<void *>(&emitted_strs) : nullptr);
    if (GpuFiltTopNTraceEnabled()) {
        std::fprintf(stderr,
                     "TQEX_RES_FILTERED_TOPN_TRACE op=filtered_topn rc=%d got=%u ord0_str=%d nkeys=%u "
                     "like=%d ne=%d skip_rids=%d\n",
                     rc, static_cast<unsigned>(got_count), static_cast<int>(spec.order_is_str[0]),
                     static_cast<unsigned>(spec.num_order_keys),
                     static_cast<int>(spec.like_col_idx != tqex_gpu_store::kNoCol),
                     static_cast<int>(spec.nonempty_str_col_idx != tqex_gpu_store::kNoCol),
                     static_cast<int>(skip_rowids));
    }
    if (rc != 0) return false;

    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(plan.ordered_offset),
                                        static_cast<idx_t>(got_count));
    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(plan.ordered_limit),
                                      static_cast<idx_t>(got_count));
    const idx_t out_n = end - begin;
    if (out_n == 0) {
        out.SetCardinality(0);
        return true;
    }

    if (direct_single_str) {
        if (emitted_strs.size() < end) return false;
        out.SetCardinality(out_n);
        for (idx_t i = begin; i < end; ++i) {
            const ResTopNStrRow &r = emitted_strs[static_cast<size_t>(i)];
            out.SetValue(0, i - begin, r.is_null ? Value(LogicalType::VARCHAR) : Value(r.text));
        }
        return true;
    }

    if (plan.ordered_late_materialized) {
        vector<int64_t> slice_rids;
        slice_rids.reserve(out_n);
        for (idx_t i = begin; i < end; ++i) {
            slice_rids.push_back(static_cast<int64_t>(row_ids[static_cast<size_t>(i)]));
        }
        FetchLateMaterializedRows(ctx, out, plan, slice_rids);
        return true;
    }

    // Non-late-materialized general fetch for <= 1024 winning row IDs
    vector<StorageIndex> storage_cols;
    storage_cols.reserve(plan.ordered_output_sources.size());
    for (idx_t c = 0; c < plan.ordered_output_sources.size(); ++c) {
        storage_cols.push_back(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[plan.ordered_output_sources[c]]));
    }
    Vector rowid_vec(LogicalType::ROW_TYPE, out_n);
    row_t *rdata = FlatVector::GetData<row_t>(rowid_vec);
    for (idx_t i = 0; i < out_n; ++i) {
        rdata[i] = static_cast<row_t>(row_ids[static_cast<size_t>(begin + i)]);
    }
    auto &tx = DuckTransaction::Get(ctx.client, dt.catalog);
    ColumnFetchState fetch_state;
    DataChunk fetched;
    fetched.Initialize(ctx.client, plan.types);
    dt.GetStorage().Fetch(tx, fetched, storage_cols, rowid_vec, out_n, fetch_state);
    if (fetched.size() != out_n) {
        throw InternalException("resident GPU Top-N rowid was not visible in query transaction");
    }
    for (idx_t col = 0; col < fetched.ColumnCount(); ++col) {
        VectorOperations::Copy(fetched.data[col], out.data[col], out_n, 0, 0);
    }
    out.SetCardinality(out_n);
    return true;
}

// ============================================================================
// Entry Point 3: TryGpuSelectiveGrouped (Selective Multi-Predicate Grouped COUNT(*))
// ============================================================================
static bool TryGpuSelectiveGrouped(ExecutionContext &ctx, const NativePlan &plan,
                                        TqexExecutionSourceState &state, DataChunk &out) {
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan || !plan.scan->bind_data ||
        plan.scan->function.name != "seq_scan" || !plan.scan->projection_ids.empty() ||
        state.resident_cache_hit || state.resident_cache_build ||
        state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        plan.grouped_filtered_topn || plan.grouped_unordered_limit || plan.grouped_ordered_full ||
        plan.grouped_having_count_greater_than >= 0 ||
        !plan.grouped_affine_outputs.empty() || !plan.grouped_literal_outputs.empty() ||
        plan.fused_expression_program || !plan.string_transforms.empty() ||
        plan.grouped_aggregates.size() != 1u || plan.grouped_aggregates[0].string_min ||
        plan.grouped_aggregates[0].backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        plan.grouped_aggregates[0].result_type != LogicalType::BIGINT ||
        plan.grouped_limit < 0 || plan.grouped_limit > static_cast<int64_t>(STANDARD_VECTOR_SIZE) ||
        plan.grouped_offset < 0 || plan.grouped_offset > 1000000 ||
        plan.grouped_output_sources.size() != plan.types.size()) {
        return false;
    }

    if (plan.grouped_limit == 0) {
        out.SetCardinality(0);
        return true;
    }

    const tqex_gpu_store::GpuColumnStoreAPI *store =
        plan.aggregate_backend.Metadata()->GpuColumnStoreAPI();
    if (!store || !store->res_selective_grouped_topn || !TqexGpuStoreEnabled()) return false;

    const NativeScanSpec &scan = *plan.scan;
    auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table_entry.IsDuckTable()) return false;
    auto &dt = table_entry.Cast<DuckTableEntry>();
    if (!TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) return false;

    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (!total_rows || total_rows > (1ULL << 30)) return false;

    // Require >= 1 selective fixed predicate (and no LIKE predicates)
    GpuFiltTopNPredSet pset;
    if (!GpuFiltTopNExtractAllPredicates(plan, false, 8u, pset)) return false;
    if (pset.fixed_preds.empty() || pset.has_like) return false;

    // Inspect optional expressions:
    //   E0: none
    //   E1: string_case (CASE WHEN (col0 == val0 AND col1 == val1) THEN str_col ELSE '' END)
    //   E2: single DATE_TRUNC('minute', ts) or EXTRACT(minute FROM ts)
    bool has_case = false;
    idx_t case_c0_slot = DConstants::INVALID_INDEX;
    idx_t case_c1_slot = DConstants::INVALID_INDEX;
    idx_t case_ref_slot = DConstants::INVALID_INDEX;
    idx_t case_out_slot = DConstants::INVALID_INDEX;
    int64_t case_val0 = 0;
    int64_t case_val1 = 0;

    bool has_ts_tr = false;
    idx_t ts_in_slot = DConstants::INVALID_INDEX;
    idx_t ts_out_slot = DConstants::INVALID_INDEX;
    int32_t ts_transform = tqex_gpu_store::RES_TR_IDENTITY;

    if (plan.string_case) {
        if (plan.expression_instructions.size() != 7u || plan.expression_outputs.size() != 1u ||
            plan.expression_output_indices.size() != 1u ||
            plan.expression_output_indices[0] != plan.string_case->condition_output_index ||
            plan.expression_outputs[0].instruction_offset != 0 ||
            plan.expression_outputs[0].instruction_count != 7 ||
            plan.expression_outputs[0].result_type != TQEX_EXPRESSION_SCALAR_BOOL) {
            return false;
        }
        const tqex_expression_instruction &i0 = plan.expression_instructions[0];
        const tqex_expression_instruction &i1 = plan.expression_instructions[1];
        const tqex_expression_instruction &i2 = plan.expression_instructions[2];
        const tqex_expression_instruction &i3 = plan.expression_instructions[3];
        const tqex_expression_instruction &i4 = plan.expression_instructions[4];
        const tqex_expression_instruction &i5 = plan.expression_instructions[5];
        const tqex_expression_instruction &i6 = plan.expression_instructions[6];
        if (i0.opcode != TQEX_EXPRESSION_OPCODE_COLUMN ||
            i1.opcode != TQEX_EXPRESSION_OPCODE_CONSTANT || i1.is_null != 0 ||
            i2.opcode != TQEX_EXPRESSION_OPCODE_EQUAL ||
            i3.opcode != TQEX_EXPRESSION_OPCODE_COLUMN ||
            i4.opcode != TQEX_EXPRESSION_OPCODE_CONSTANT || i4.is_null != 0 ||
            i5.opcode != TQEX_EXPRESSION_OPCODE_EQUAL ||
            i6.opcode != TQEX_EXPRESSION_OPCODE_AND ||
            i0.input_index < 0 || static_cast<size_t>(i0.input_index) >= plan.expression_input_indices.size() ||
            i3.input_index < 0 || static_cast<size_t>(i3.input_index) >= plan.expression_input_indices.size()) {
            return false;
        }
        case_c0_slot = plan.expression_input_indices[static_cast<size_t>(i0.input_index)];
        case_c1_slot = plan.expression_input_indices[static_cast<size_t>(i3.input_index)];
        case_val0 = i1.int64_value;
        case_val1 = i4.int64_value;
        case_ref_slot = plan.string_case->source_input_index;
        case_out_slot = plan.string_case->output_index;
        if (case_c0_slot >= scan.output_types.size() || case_c0_slot >= scan.column_ids.size() ||
            scan.column_ids[case_c0_slot].IsVirtualColumn() ||
            !GpuFiltTopNIsFixedType(scan.output_types[case_c0_slot]) ||
            case_c1_slot >= scan.output_types.size() || case_c1_slot >= scan.column_ids.size() ||
            scan.column_ids[case_c1_slot].IsVirtualColumn() ||
            !GpuFiltTopNIsFixedType(scan.output_types[case_c1_slot]) ||
            case_ref_slot >= scan.output_types.size() || case_ref_slot >= scan.column_ids.size() ||
            scan.column_ids[case_ref_slot].IsVirtualColumn() ||
            scan.output_types[case_ref_slot].id() != LogicalTypeId::VARCHAR ||
            !StringType::GetCollation(scan.output_types[case_ref_slot]).empty()) {
            return false;
        }
        has_case = true;
    } else if (!plan.expression_instructions.empty() || !plan.expression_outputs.empty()) {
        if (plan.expression_instructions.size() != 2u || plan.expression_outputs.size() != 1u ||
            plan.expression_input_indices.size() != 1u ||
            plan.expression_output_indices.size() != 1u ||
            plan.expression_outputs[0].instruction_offset != 0 ||
            plan.expression_outputs[0].instruction_count != 2) {
            return false;
        }
        const tqex_expression_instruction &c_ins = plan.expression_instructions[0];
        const tqex_expression_instruction &t_ins = plan.expression_instructions[1];
        if (c_ins.opcode != TQEX_EXPRESSION_OPCODE_COLUMN ||
            c_ins.result_type != TQEX_EXPRESSION_SCALAR_TIMESTAMP ||
            c_ins.input_index != 0) {
            return false;
        }
        if (t_ins.opcode == TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE &&
            t_ins.result_type == TQEX_EXPRESSION_SCALAR_TIMESTAMP) {
            ts_transform = tqex_gpu_store::RES_TR_DATE_TRUNC_MINUTE_US;
        } else if (t_ins.opcode == TQEX_EXPRESSION_OPCODE_EXTRACT_MINUTE &&
                   t_ins.result_type == TQEX_EXPRESSION_SCALAR_INT64) {
            ts_transform = tqex_gpu_store::RES_TR_EXTRACT_MINUTE_US;
        } else {
            return false;
        }
        ts_in_slot = plan.expression_input_indices[0];
        ts_out_slot = plan.expression_output_indices[0];
        if (ts_in_slot >= scan.output_types.size() || ts_in_slot >= scan.column_ids.size() ||
            scan.column_ids[ts_in_slot].IsVirtualColumn() ||
            (scan.output_types[ts_in_slot].id() != LogicalTypeId::TIMESTAMP &&
             scan.output_types[ts_in_slot].id() != LogicalTypeId::TIMESTAMP_TZ)) {
            return false;
        }
        has_ts_tr = true;
    }

    // Map SQL group keys -> up to 3 int keys and up to 2 str keys
    const idx_t num_keys = GroupedKeyCount(plan);
    if (num_keys == 0 || num_keys > 5) return false;

    uint32_t num_int_keys = 0u;
    idx_t int_key_slots[3] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX, DConstants::INVALID_INDEX};
    int32_t int_key_tr[3] = {tqex_gpu_store::RES_TR_IDENTITY, tqex_gpu_store::RES_TR_IDENTITY,
                             tqex_gpu_store::RES_TR_IDENTITY};

    uint32_t num_str_keys = 0u;
    idx_t str_key_slots[2] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX};

    bool key_is_str[5] = {false, false, false, false, false};
    uint32_t key_sub_idx[5] = {0u, 0u, 0u, 0u, 0u};
    LogicalType key_types[5];

    bool saw_case_key = false;
    bool saw_ts_key = false;

    for (idx_t g = 0; g < num_keys; ++g) {
        const idx_t src = plan.grouped_keys.empty()
                              ? plan.grouped_group_key_input_index
                              : plan.grouped_keys[g].runtime_source_index;
        const LogicalType &kt = GroupedKeyType(plan, g);
        key_types[g] = kt;

        if (has_case && src == case_out_slot) {
            if (saw_case_key || kt.id() != LogicalTypeId::VARCHAR || num_str_keys >= 2u) {
                return false;
            }
            // CASE key MUST occupy str_key[0]; if a direct VARCHAR key is already at 0, shift it to 1.
            if (num_str_keys == 1u) {
                str_key_slots[1] = str_key_slots[0];
                for (idx_t prev = 0; prev < g; ++prev) {
                    if (key_is_str[prev] && key_sub_idx[prev] == 0u) key_sub_idx[prev] = 1u;
                }
            }
            str_key_slots[0] = case_ref_slot;
            key_is_str[g] = true;
            key_sub_idx[g] = 0u;
            ++num_str_keys;
            saw_case_key = true;
            continue;
        }

        if (has_ts_tr && src == ts_out_slot) {
            if (saw_ts_key || num_int_keys >= 3u) return false;
            if (ts_transform == tqex_gpu_store::RES_TR_DATE_TRUNC_MINUTE_US &&
                kt.id() != LogicalTypeId::TIMESTAMP && kt.id() != LogicalTypeId::TIMESTAMP_TZ) {
                return false;
            }
            if (ts_transform == tqex_gpu_store::RES_TR_EXTRACT_MINUTE_US &&
                kt.id() != LogicalTypeId::BIGINT) {
                return false;
            }
            int_key_slots[num_int_keys] = ts_in_slot;
            int_key_tr[num_int_keys] = ts_transform;
            key_is_str[g] = false;
            key_sub_idx[g] = num_int_keys;
            ++num_int_keys;
            saw_ts_key = true;
            continue;
        }

        if (src >= scan.output_types.size() || src >= scan.column_ids.size() ||
            scan.column_ids[src].IsVirtualColumn() || scan.output_types[src] != kt) {
            return false;
        }
        if (GpuFiltTopNIsFixedType(kt)) {
            if (num_int_keys >= 3u) return false;
            int_key_slots[num_int_keys] = src;
            int_key_tr[num_int_keys] = tqex_gpu_store::RES_TR_IDENTITY;
            key_is_str[g] = false;
            key_sub_idx[g] = num_int_keys;
            ++num_int_keys;
        } else if (kt.id() == LogicalTypeId::VARCHAR && StringType::GetCollation(kt).empty()) {
            if (num_str_keys >= 2u) return false;
            str_key_slots[num_str_keys] = src;
            key_is_str[g] = true;
            key_sub_idx[g] = num_str_keys;
            ++num_str_keys;
        } else {
            return false;
        }
    }

    if ((has_case && !saw_case_key) || (has_ts_tr && !saw_ts_key)) return false;

    // Validate ORDER BY: either COUNT(*) DESC or int_key ASC (NULLS LAST)
    const idx_t agg_offset = GroupedAggregateSourceOffset(plan);
    if (plan.grouped_order_sources.size() != 1u || plan.grouped_order_descending.size() != 1u) {
        return false;
    }
    int32_t order_by_key0_asc = 0;
    const idx_t ord_src = plan.grouped_order_sources[0];
    if (ord_src == agg_offset && plan.grouped_order_descending[0] != 0) {
        order_by_key0_asc = 0;
    } else if (ord_src < num_keys && !key_is_str[ord_src] &&
               plan.grouped_order_descending[0] == 0 &&
               (plan.grouped_order_nulls_first.empty() || plan.grouped_order_nulls_first[0] == 0)) {
        const uint32_t sub = key_sub_idx[ord_src];
        if (sub != 0u) {
            std::swap(int_key_slots[0], int_key_slots[sub]);
            std::swap(int_key_tr[0], int_key_tr[sub]);
            for (idx_t g = 0; g < num_keys; ++g) {
                if (!key_is_str[g]) {
                    if (key_sub_idx[g] == 0u) key_sub_idx[g] = sub;
                    else if (key_sub_idx[g] == sub) key_sub_idx[g] = 0u;
                }
            }
        }
        order_by_key0_asc = 1;
    } else {
        return false;
    }

    // Validate grouped_output_sources
    for (idx_t col = 0; col < plan.grouped_output_sources.size(); ++col) {
        const idx_t src = plan.grouped_output_sources[col];
        if (src > agg_offset) return false;
        if (src < num_keys && plan.types[col] != key_types[src]) return false;
        if (src == agg_offset && plan.types[col] != LogicalType::BIGINT) return false;
    }

    // Load all required columns into the GPU Resident Store
    const unsigned sw = TqexGpuStoreWorkers(ctx.client, total_rows);
    plan.aggregate_backend.Wait();

    tqex_gpu_store::ResSelectiveGroupSpec spec{};
    spec.table_hash = TqexGpuTableHash(dt);
    spec.row_count = total_rows;
    spec.num_preds = static_cast<uint32_t>(pset.fixed_preds.size());
    spec.nonempty_str_col_idx = tqex_gpu_store::kNoCol;
    spec.num_int_keys = num_int_keys;
    spec.num_str_keys = num_str_keys;
    spec.has_case_str0 = has_case ? 1 : 0;
    spec.order_by_key0_asc = order_by_key0_asc;
    spec.limit = static_cast<uint32_t>(plan.grouped_limit);
    spec.offset = static_cast<uint32_t>(plan.grouped_offset);

    for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
        const GpuFiltTopNPredItem &pr = pset.fixed_preds[p];
        const StorageIndex psi = ResolveLateFetchStorageIndex(dt, scan.column_ids[pr.scan_slot]);
        if (!EnsureGpuFixedColumn(ctx.client, dt, psi, scan.output_types[pr.scan_slot], sw, store)) {
            return false;
        }
        spec.preds[p].col_idx = static_cast<uint32_t>(psi.GetPrimaryIndex());
        spec.preds[p].op = pr.op;
        spec.preds[p].in_count = pr.in_count;
        for (int k = 0; k < 8; ++k) spec.preds[p].vals[k] = pr.vals[k];
    }

    if (pset.has_nonempty_str) {
        const StorageIndex ne_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.nonempty_str_slot]);
        if (!EnsureGpuFiltTopNVarcharDict(ctx.client, dt, ne_si, sw, store)) return false;
        spec.nonempty_str_col_idx = static_cast<uint32_t>(ne_si.GetPrimaryIndex());
    }

    for (uint32_t k = 0u; k < num_int_keys; ++k) {
        const StorageIndex ksi = ResolveLateFetchStorageIndex(dt, scan.column_ids[int_key_slots[k]]);
        if (!EnsureGpuFixedColumn(ctx.client, dt, ksi, scan.output_types[int_key_slots[k]], sw, store)) {
            return false;
        }
        spec.int_key_col_idx[k] = static_cast<uint32_t>(ksi.GetPrimaryIndex());
        spec.int_key_transform[k] = int_key_tr[k];
    }

    for (uint32_t k = 0u; k < num_str_keys; ++k) {
        const StorageIndex ksi = ResolveLateFetchStorageIndex(dt, scan.column_ids[str_key_slots[k]]);
        if (!EnsureGpuFiltTopNVarcharDict(ctx.client, dt, ksi, sw, store)) return false;
        spec.str_key_col_idx[k] = static_cast<uint32_t>(ksi.GetPrimaryIndex());
    }

    if (has_case) {
        const StorageIndex c0_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[case_c0_slot]);
        const StorageIndex c1_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[case_c1_slot]);
        if (!EnsureGpuFixedColumn(ctx.client, dt, c0_si, scan.output_types[case_c0_slot], sw, store) ||
            !EnsureGpuFixedColumn(ctx.client, dt, c1_si, scan.output_types[case_c1_slot], sw, store)) {
            return false;
        }
        spec.case_col0 = static_cast<uint32_t>(c0_si.GetPrimaryIndex());
        spec.case_val0 = case_val0;
        spec.case_col1 = static_cast<uint32_t>(c1_si.GetPrimaryIndex());
        spec.case_val1 = case_val1;
    }

    struct ResSelRow {
        int64_t ik[3];
        uint8_t ivmask;
        string s0;
        string s1;
        bool s0_null;
        bool s1_null;
        uint64_t count;
        ResSelRow() : ivmask(0u), s0_null(true), s1_null(true), count(0ULL) {
            ik[0] = 0; ik[1] = 0; ik[2] = 0;
        }
    };
    std::vector<ResSelRow> rows;
    auto emit_cb = [](void *u, const int64_t int_keys[3], uint8_t int_valid_mask,
                      const uint8_t *str0_bytes, uint32_t str0_len, int32_t str0_null,
                      const uint8_t *str1_bytes, uint32_t str1_len, int32_t str1_null,
                      uint64_t count) -> int {
        std::vector<ResSelRow> &vec = *static_cast<std::vector<ResSelRow> *>(u);
        ResSelRow row;
        row.ik[0] = int_keys[0];
        row.ik[1] = int_keys[1];
        row.ik[2] = int_keys[2];
        row.ivmask = int_valid_mask;
        row.s0_null = (str0_null != 0);
        if (!row.s0_null && str0_bytes && str0_len > 0u) {
            row.s0.assign(reinterpret_cast<const char *>(str0_bytes), str0_len);
        }
        row.s1_null = (str1_null != 0);
        if (!row.s1_null && str1_bytes && str1_len > 0u) {
            row.s1.assign(reinterpret_cast<const char *>(str1_bytes), str1_len);
        }
        row.count = count;
        vec.push_back(std::move(row));
        return 0;
    };

    const int rc = store->res_selective_grouped_topn(&spec, emit_cb, &rows);
    if (GpuFiltTopNTraceEnabled()) {
        std::fprintf(stderr,
                     "TQEX_RES_FILTERED_TOPN_TRACE op=selective_grouped rc=%d rows=%llu npreds=%u "
                     "nint=%u nstr=%u\n",
                     rc, static_cast<unsigned long long>(rows.size()),
                     static_cast<unsigned>(spec.num_preds),
                     static_cast<unsigned>(spec.num_int_keys),
                     static_cast<unsigned>(spec.num_str_keys));
    }
    if (rc != 0) return false;

    out.SetCardinality(rows.size());
    for (idx_t r = 0; r < rows.size(); ++r) {
        const ResSelRow &row = rows[static_cast<size_t>(r)];
        for (idx_t col = 0; col < plan.grouped_output_sources.size(); ++col) {
            const idx_t src = plan.grouped_output_sources[col];
            if (src == agg_offset) {
                out.SetValue(col, r, Value::BIGINT(NumericCast<int64_t>(row.count)));
            } else if (key_is_str[src]) {
                const uint32_t si = key_sub_idx[src];
                if (si == 0u) {
                    out.SetValue(col, r, row.s0_null ? Value(LogicalType::VARCHAR) : Value(row.s0));
                } else {
                    out.SetValue(col, r, row.s1_null ? Value(LogicalType::VARCHAR) : Value(row.s1));
                }
            } else {
                const uint32_t ii = key_sub_idx[src];
                const bool valid = ((row.ivmask & (1u << ii)) != 0u);
                out.SetValue(col, r, valid ? GpuFiltTopNFixedValue(plan.types[col], row.ik[ii])
                                           : Value(plan.types[col]));
            }
        }
    }
    return true;
}

#else

static bool TryGpuPointSelect(ExecutionContext &, const NativePlan &,
                                   TqexExecutionSourceState &, DataChunk &) {
    return false;
}

static bool TryGpuFilteredTopN(ExecutionContext &, const NativePlan &,
                                    TqexExecutionSourceState &, DataChunk &) {
    return false;
}

static bool TryGpuSelectiveGrouped(ExecutionContext &, const NativePlan &,
                                        TqexExecutionSourceState &, DataChunk &) {
    return false;
}

#endif // TQEX_PACKED_VARCHAR_130
