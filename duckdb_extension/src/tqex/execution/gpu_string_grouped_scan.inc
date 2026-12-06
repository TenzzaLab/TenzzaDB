// SPDX-License-Identifier: Apache-2.0
// Resident GPU String & Composite Group-By Dispatchers (C++11 compatible):
//   1. ResCompositeStrCountTopN  (composite string + integer/timestamp COUNT(*) Top-N / LIMIT)
//   2. ResStrDistinctGroupAgg    (string + optional integer key COUNT(DISTINCT))
//   3. ResContainsGroupedAgg     (substring LIKE/NOT LIKE filtered string-key grouped agg)
// Included inside physical_tqex_execution.cpp after gpu_column_store_loader.inc and GroupedKeyValue.

#ifndef TQEX_PACKED_VARCHAR_130

static bool TryGpuStringGroupedScan(ExecutionContext &ctx, const NativePlan &p,
                                   TqexExecutionSourceState &state, DataChunk &out) {
    (void)ctx;
    (void)p;
    (void)state;
    (void)out;
    return false;
}

#else

namespace {

static bool GpuStrGroupIsFixedIntType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        return true;
    default:
        return false;
    }
}

static bool GpuStrGroupEnsureVarcharDict(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_si,
                                      uint64_t total_rows, unsigned workers,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store) {
    const tqex_gpu_store::ColKey key = {
        TqexGpuTableHash(dt), total_rows, static_cast<uint32_t>(col_si.GetPrimaryIndex()), 0u};
    if (store->has_col(key) == tqex_gpu_store::COL_VARCHAR_DICT) return true;
    if (!EnsureGpuVarcharColumn(ctx, dt, col_si, workers, store)) return false;
    return store->has_col(key) == tqex_gpu_store::COL_VARCHAR_DICT;
}

static bool GpuStrGroupTableFilterIsNonEmptyStr(const TableFilter &tf) {
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) {
        const auto &opt = tf.Cast<OptionalFilter>();
        return opt.child_filter && GpuStrGroupTableFilterIsNonEmptyStr(*opt.child_filter);
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        const TableFilter *found = nullptr;
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            const auto &ch = conj.child_filters[i];
            if (!ch) continue;
            if (ch->filter_type == TableFilterType::IS_NOT_NULL) continue;
            if (found) return false;
            found = ch.get();
        }
        return found && GpuStrGroupTableFilterIsNonEmptyStr(*found);
    }
    if (tf.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &cmp = tf.Cast<ConstantFilter>();
    return cmp.comparison_type == ExpressionType::COMPARE_NOTEQUAL &&
           !cmp.constant.IsNull() && cmp.constant.type() == LogicalType::VARCHAR &&
           cmp.constant.GetValue<string>().empty();
}

static bool GpuStrGroupCheckOptionalNonEmptyFilter(const NativePlan &p, idx_t str_scan_idx,
                                                bool &filter_nonempty_out) {
    filter_nonempty_out = false;
    if (ScanFiltersPushed(p)) {
        const auto &tfs = p.scan->table_filters->filters;
        if (tfs.size() != 1 || p.string_filters.size() != 1) return false;
        const auto &tf_entry = *tfs.begin();
        const auto &sf = p.string_filters[0];
        if (tf_entry.first != str_scan_idx || sf.input_index != str_scan_idx ||
            sf.kind != TQEX_STRING_PREDICATE_NE || sf.negate || !sf.literal.empty() ||
            !tf_entry.second || !GpuStrGroupTableFilterIsNonEmptyStr(*tf_entry.second)) {
            return false;
        }
        filter_nonempty_out = true;
        return true;
    }
    if (p.string_filters.empty()) {
        filter_nonempty_out = false;
        return true;
    }
    if (p.string_filters.size() == 1) {
        const auto &sf = p.string_filters[0];
        if (sf.input_index == str_scan_idx && sf.kind == TQEX_STRING_PREDICATE_NE &&
            !sf.negate && sf.literal.empty()) {
            filter_nonempty_out = true;
            return true;
        }
    }
    return false;
}

// ============================================================================
// Dispatcher 1: ResCompositeStrCountTopN (composite string + integer COUNT(*) Top-N / LIMIT)
// ============================================================================
struct GpuStrGroupCompStrRow {
    int64_t k0;
    int64_t k1;
    uint8_t int_valid_mask;
    bool str_null;
    string str;
    uint64_t count;
};

static int GpuStrGroupCompStrEmitCb(void *u, int64_t k0, int64_t k1, uint8_t int_valid_mask,
                                 const uint8_t *str_bytes, uint32_t str_len, int32_t str_is_null,
                                 uint64_t count) {
    try {
        std::vector<GpuStrGroupCompStrRow> &rows =
            *static_cast<std::vector<GpuStrGroupCompStrRow> *>(u);
        GpuStrGroupCompStrRow r;
        r.k0 = k0;
        r.k1 = k1;
        r.int_valid_mask = int_valid_mask;
        r.str_null = (str_is_null != 0);
        if (!r.str_null && str_bytes && str_len > 0u) {
            r.str.assign(reinterpret_cast<const char *>(str_bytes), str_len);
        }
        r.count = count;
        rows.push_back(std::move(r));
        return 0;
    } catch (...) {
        return -1;
    }
}

static bool TryGpuCompositeStrCount(ExecutionContext &ctx, const NativePlan &p,
                                         TqexExecutionSourceState &state, DataChunk &out,
                                         DuckTableEntry &dt, uint64_t total_rows,
                                         const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store->res_composite_str_count_topn) return false;
    if (p.grouped_filtered_topn || p.grouped_ordered_full ||
        p.grouped_having_count_greater_than >= 0 ||
        !p.grouped_affine_outputs.empty() ||
        !p.filter_clauses.empty() || p.filter_root_index >= 0 ||
        p.filter_program || p.fused_expression_program ||
        !p.string_transforms.empty() || p.string_case ||
        p.grouped_aggregates.size() != 1 ||
        p.grouped_aggregates[0].string_min ||
        p.grouped_aggregates[0].backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        p.grouped_aggregates[0].result_type != LogicalType::BIGINT ||
        p.grouped_limit < 1 || p.grouped_limit > 1024 ||
        p.grouped_offset < 0 || p.grouped_offset > 1024) {
        return false;
    }

    const idx_t key_count = GroupedKeyCount(p);
    const idx_t agg_offset = GroupedAggregateSourceOffset(p);
    if (key_count < 1 || key_count > 3) return false;

    const bool ordered_desc = !p.grouped_unordered_limit &&
                              p.grouped_order_sources.size() == 1 &&
                              p.grouped_order_sources[0] == agg_offset &&
                              p.grouped_order_descending.size() == 1 &&
                              p.grouped_order_descending[0];
    const bool unordered_lim = p.grouped_unordered_limit && p.grouped_order_sources.empty();
    if (!ordered_desc && !unordered_lim) return false;

    const auto &scan = *p.scan;

    // Parse optional timestamp minute extract / date_trunc expressions
    struct ExprKeyMap {
        idx_t out_runtime_idx;
        idx_t src_scan_col;
        int32_t transform;
        LogicalType out_type;
    };
    std::vector<ExprKeyMap> expr_maps;
    if (!p.expression_outputs.empty() || !p.expression_instructions.empty()) {
        if (p.expression_outputs.size() != p.expression_output_indices.size() ||
            p.expression_outputs.size() > 2) {
            return false;
        }
        idx_t total_ins = 0;
        for (idx_t eo = 0; eo < p.expression_outputs.size(); ++eo) {
            const auto &ospec = p.expression_outputs[eo];
            if (ospec.instruction_count != 2 || ospec.instruction_offset < 0 ||
                static_cast<idx_t>(ospec.instruction_offset + 2) > p.expression_instructions.size()) {
                return false;
            }
            const auto &ins0 = p.expression_instructions[static_cast<idx_t>(ospec.instruction_offset)];
            const auto &ins1 = p.expression_instructions[static_cast<idx_t>(ospec.instruction_offset + 1)];
            if (ins0.opcode != TQEX_EXPRESSION_OPCODE_COLUMN ||
                ins0.result_type != TQEX_EXPRESSION_SCALAR_TIMESTAMP ||
                ins0.input_index < 0 ||
                static_cast<idx_t>(ins0.input_index) >= p.expression_input_indices.size() ||
                static_cast<idx_t>(ins0.input_index) >= p.expression_input_scalar_types.size() ||
                p.expression_input_scalar_types[static_cast<idx_t>(ins0.input_index)] !=
                    TQEX_BATCH_SCALAR_INT64) {
                return false;
            }
            const idx_t src_col = p.expression_input_indices[static_cast<idx_t>(ins0.input_index)];
            if (src_col >= scan.output_types.size() || src_col >= scan.column_ids.size() ||
                scan.column_ids[src_col].IsVirtualColumn() ||
                scan.output_types[src_col].id() != LogicalTypeId::TIMESTAMP) {
                return false;
            }
            ExprKeyMap em;
            em.out_runtime_idx = p.expression_output_indices[eo];
            em.src_scan_col = src_col;
            if (ins1.opcode == TQEX_EXPRESSION_OPCODE_EXTRACT_MINUTE &&
                ins1.result_type == TQEX_EXPRESSION_SCALAR_INT64 &&
                ospec.result_type == TQEX_EXPRESSION_SCALAR_INT64) {
                em.transform = tqex_gpu_store::RES_TR_EXTRACT_MINUTE_US;
                em.out_type = LogicalType::BIGINT;
            } else if (ins1.opcode == TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE &&
                       ins1.result_type == TQEX_EXPRESSION_SCALAR_TIMESTAMP &&
                       ospec.result_type == TQEX_EXPRESSION_SCALAR_TIMESTAMP) {
                em.transform = tqex_gpu_store::RES_TR_DATE_TRUNC_MINUTE_US;
                em.out_type = LogicalType::TIMESTAMP;
            } else {
                return false;
            }
            expr_maps.push_back(em);
            total_ins += 2;
        }
        if (total_ins != p.expression_instructions.size()) return false;
    }

    idx_t str_key_pos = DConstants::INVALID_INDEX;
    idx_t str_scan_idx = DConstants::INVALID_INDEX;
    uint32_t num_int_keys = 0u;
    idx_t int_key_pos[2] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX};
    idx_t int_scan_idx[2] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX};
    int32_t int_tr[2] = {tqex_gpu_store::RES_TR_IDENTITY, tqex_gpu_store::RES_TR_IDENTITY};
    LogicalType int_out_type[2] = {LogicalType::BIGINT, LogicalType::BIGINT};

    for (idx_t k = 0; k < key_count; ++k) {
        const idx_t src = p.grouped_keys.empty() ? p.grouped_group_key_input_index
                                                 : p.grouped_keys[k].runtime_source_index;
        if (!p.grouped_keys.empty() &&
            p.grouped_keys[k].dictionary_kind == NativeGroupedKeySpec::DictionaryKind::STRING_CASE) {
            return false;
        }
        const LogicalType &kt = GroupedKeyType(p, k);
        if (kt == LogicalType::VARCHAR) {
            if (str_key_pos != DConstants::INVALID_INDEX || !StringType::GetCollation(kt).empty() ||
                src >= scan.output_types.size() || src >= scan.column_ids.size() ||
                scan.column_ids[src].IsVirtualColumn() ||
                scan.output_types[src] != LogicalType::VARCHAR) {
                return false;
            }
            str_key_pos = k;
            str_scan_idx = src;
        } else {
            if (num_int_keys >= 2u) return false;
            bool matched_expr = false;
            for (size_t e = 0; e < expr_maps.size(); ++e) {
                if (expr_maps[e].out_runtime_idx == src) {
                    if (kt != expr_maps[e].out_type) return false;
                    int_key_pos[num_int_keys] = k;
                    int_scan_idx[num_int_keys] = expr_maps[e].src_scan_col;
                    int_tr[num_int_keys] = expr_maps[e].transform;
                    int_out_type[num_int_keys] = kt;
                    ++num_int_keys;
                    matched_expr = true;
                    break;
                }
            }
            if (!matched_expr) {
                if (!GpuStrGroupIsFixedIntType(kt) || src >= scan.output_types.size() ||
                    src >= scan.column_ids.size() || scan.column_ids[src].IsVirtualColumn() ||
                    scan.output_types[src] != kt) {
                    return false;
                }
                int_key_pos[num_int_keys] = k;
                int_scan_idx[num_int_keys] = src;
                int_tr[num_int_keys] = tqex_gpu_store::RES_TR_IDENTITY;
                int_out_type[num_int_keys] = kt;
                ++num_int_keys;
            }
        }
    }

    if (str_key_pos == DConstants::INVALID_INDEX) return false;
    // Leave 1-key ordered string COUNT(*) to dense single-column dictionary count.
    if (num_int_keys == 0u && !unordered_lim) return false;

    bool filter_nonempty = false;
    if (!GpuStrGroupCheckOptionalNonEmptyFilter(p, str_scan_idx, filter_nonempty)) return false;

    if (p.grouped_output_sources.size() != p.types.size()) return false;
    for (idx_t c = 0; c < p.grouped_output_sources.size(); ++c) {
        if (p.grouped_output_sources[c] > agg_offset) return false;
    }

    const unsigned sw = TqexGpuStoreWorkers(ctx.client, total_rows);
    const StorageIndex str_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[str_scan_idx]);
    StorageIndex int_si[2];
    uint32_t int_col_idx[2] = {tqex_gpu_store::kNoCol, tqex_gpu_store::kNoCol};
    for (uint32_t i = 0u; i < num_int_keys; ++i) {
        int_si[i] = ResolveLateFetchStorageIndex(dt, scan.column_ids[int_scan_idx[i]]);
        int_col_idx[i] = static_cast<uint32_t>(int_si[i].GetPrimaryIndex());
    }

    p.aggregate_backend.Wait();
    if (!GpuStrGroupEnsureVarcharDict(ctx.client, dt, str_si, total_rows, sw, store)) return false;
    for (uint32_t i = 0u; i < num_int_keys; ++i) {
        if (!EnsureGpuFixedColumn(ctx.client, dt, int_si[i], scan.output_types[int_scan_idx[i]], sw, store)) {
            return false;
        }
    }

    std::vector<GpuStrGroupCompStrRow> emitted;
    const unsigned window = static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
    const int rc = store->res_composite_str_count_topn(
        TqexGpuTableHash(dt), total_rows, static_cast<uint32_t>(str_si.GetPrimaryIndex()),
        filter_nonempty ? 1 : 0, num_int_keys, int_col_idx, int_tr,
        unordered_lim ? 1 : 0, window, GpuStrGroupCompStrEmitCb, &emitted);
    if (rc != 0) return false;

    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(p.grouped_offset), emitted.size());
    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(p.grouped_limit), emitted.size());
    out.SetCardinality(end - begin);
    for (idx_t i = begin; i < end; ++i) {
        const GpuStrGroupCompStrRow &r = emitted[i];
        const Value str_val = r.str_null ? Value(LogicalType::VARCHAR) : Value(r.str);
        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
            const idx_t src = p.grouped_output_sources[col];
            Value val;
            if (src == str_key_pos) {
                val = str_val;
            } else if (num_int_keys >= 1u && src == int_key_pos[0]) {
                val = (r.int_valid_mask & 1u) ? GroupedKeyValue(int_out_type[0], r.k0)
                                              : Value(int_out_type[0]);
            } else if (num_int_keys >= 2u && src == int_key_pos[1]) {
                val = (r.int_valid_mask & 2u) ? GroupedKeyValue(int_out_type[1], r.k1)
                                              : Value(int_out_type[1]);
            } else if (src == agg_offset) {
                val = Value::BIGINT(static_cast<int64_t>(r.count));
            } else {
                val = GroupedLiteralOutputValue(p, src - key_count);
            }
            out.SetValue(col, i - begin, std::move(val));
        }
    }
    if (std::getenv("TQEX_RES_STRING_GROUPED_TRACE")) {
        std::fprintf(stderr, "TQEX_RES_STRING_GROUPED_COMP_STR rows=%llu nint=%u ne=%d unord=%d\n",
                     static_cast<unsigned long long>(end - begin), num_int_keys,
                     filter_nonempty ? 1 : 0, unordered_lim ? 1 : 0);
    }
    (void)state;
    return true;
}

// ============================================================================
// Dispatcher 2: ResStrDistinctGroupAgg (string + optional integer COUNT(DISTINCT))
// ============================================================================
struct GpuStrGroupStrDistRow {
    int64_t ikey;
    bool ikey_null;
    bool str_null;
    string str;
    uint64_t distinct_cnt;
};

static int GpuStrGroupStrDistEmitCb(void *u, int64_t ikey, int32_t ikey_is_null,
                                 const uint8_t *str_bytes, uint32_t str_len, int32_t str_is_null,
                                 uint64_t distinct_cnt) {
    try {
        std::vector<GpuStrGroupStrDistRow> &rows =
            *static_cast<std::vector<GpuStrGroupStrDistRow> *>(u);
        GpuStrGroupStrDistRow r;
        r.ikey = ikey;
        r.ikey_null = (ikey_is_null != 0);
        r.str_null = (str_is_null != 0);
        if (!r.str_null && str_bytes && str_len > 0u) {
            r.str.assign(reinterpret_cast<const char *>(str_bytes), str_len);
        }
        r.distinct_cnt = distinct_cnt;
        rows.push_back(std::move(r));
        return 0;
    } catch (...) {
        return -1;
    }
}

static bool TryGpuStrDistinctGroup(ExecutionContext &ctx, const NativePlan &p,
                                        TqexExecutionSourceState &state, DataChunk &out,
                                        DuckTableEntry &dt, uint64_t total_rows,
                                        const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store->res_str_distinct_group_agg) return false;
    if (p.grouped_filtered_topn || p.grouped_unordered_limit || p.grouped_ordered_full ||
        p.grouped_having_count_greater_than >= 0 ||
        !p.grouped_affine_outputs.empty() ||
        !p.filter_clauses.empty() || p.filter_root_index >= 0 ||
        p.filter_program || p.fused_expression_program ||
        !p.string_transforms.empty() || p.string_case ||
        !p.expression_instructions.empty() || !p.expression_outputs.empty() ||
        p.grouped_aggregates.size() != 1 ||
        p.grouped_aggregates[0].string_min ||
        p.grouped_aggregates[0].backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT ||
        p.grouped_aggregates[0].result_type != LogicalType::BIGINT ||
        p.grouped_limit < 1 || p.grouped_limit > 1024 ||
        p.grouped_offset < 0 || p.grouped_offset > 1024) {
        return false;
    }

    const idx_t key_count = GroupedKeyCount(p);
    const idx_t agg_offset = GroupedAggregateSourceOffset(p);
    if (key_count < 1 || key_count > 2) return false;
    if (p.grouped_order_sources.size() != 1 || p.grouped_order_sources[0] != agg_offset ||
        p.grouped_order_descending.size() != 1 || !p.grouped_order_descending[0]) {
        return false;
    }

    const auto &scan = *p.scan;
    const auto &agg = p.grouped_aggregates[0];
    const idx_t dist_scan_idx = agg.runtime_input_index;
    if (dist_scan_idx >= scan.output_types.size() || dist_scan_idx >= scan.column_ids.size() ||
        scan.column_ids[dist_scan_idx].IsVirtualColumn() ||
        !GpuStrGroupIsFixedIntType(agg.input_type) ||
        scan.output_types[dist_scan_idx] != agg.input_type) {
        return false;
    }

    idx_t str_key_pos = DConstants::INVALID_INDEX;
    idx_t str_scan_idx = DConstants::INVALID_INDEX;
    idx_t int_key_pos = DConstants::INVALID_INDEX;
    idx_t int_scan_idx = DConstants::INVALID_INDEX;
    LogicalType int_key_type = LogicalType::BIGINT;

    for (idx_t k = 0; k < key_count; ++k) {
        const idx_t src = p.grouped_keys.empty() ? p.grouped_group_key_input_index
                                                 : p.grouped_keys[k].runtime_source_index;
        if (!p.grouped_keys.empty() &&
            p.grouped_keys[k].dictionary_kind == NativeGroupedKeySpec::DictionaryKind::STRING_CASE) {
            return false;
        }
        const LogicalType &kt = GroupedKeyType(p, k);
        if (src >= scan.output_types.size() || src >= scan.column_ids.size() ||
            scan.column_ids[src].IsVirtualColumn() || scan.output_types[src] != kt) {
            return false;
        }
        if (kt == LogicalType::VARCHAR) {
            if (str_key_pos != DConstants::INVALID_INDEX || !StringType::GetCollation(kt).empty()) {
                return false;
            }
            str_key_pos = k;
            str_scan_idx = src;
        } else if (GpuStrGroupIsFixedIntType(kt)) {
            if (int_key_pos != DConstants::INVALID_INDEX) return false;
            int_key_pos = k;
            int_scan_idx = src;
            int_key_type = kt;
        } else {
            return false;
        }
    }
    if (str_key_pos == DConstants::INVALID_INDEX) return false;
    if (key_count == 2 && int_key_pos == DConstants::INVALID_INDEX) return false;

    bool filter_nonempty = false;
    if (!GpuStrGroupCheckOptionalNonEmptyFilter(p, str_scan_idx, filter_nonempty)) return false;

    if (p.grouped_output_sources.size() != p.types.size()) return false;
    for (idx_t c = 0; c < p.grouped_output_sources.size(); ++c) {
        if (p.grouped_output_sources[c] > agg_offset) return false;
    }

    const unsigned sw = TqexGpuStoreWorkers(ctx.client, total_rows);
    const StorageIndex str_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[str_scan_idx]);
    const StorageIndex dist_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[dist_scan_idx]);
    uint32_t int_col_idx = tqex_gpu_store::kNoCol;
    StorageIndex int_si;
    if (int_key_pos != DConstants::INVALID_INDEX) {
        int_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[int_scan_idx]);
        int_col_idx = static_cast<uint32_t>(int_si.GetPrimaryIndex());
    }

    p.aggregate_backend.Wait();
    if (!GpuStrGroupEnsureVarcharDict(ctx.client, dt, str_si, total_rows, sw, store)) return false;
    if (!EnsureGpuFixedColumn(ctx.client, dt, dist_si, agg.input_type, sw, store)) return false;
    if (int_key_pos != DConstants::INVALID_INDEX) {
        if (!EnsureGpuFixedColumn(ctx.client, dt, int_si, int_key_type, sw, store)) return false;
    }

    std::vector<GpuStrGroupStrDistRow> emitted;
    const unsigned window = static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
    const int rc = store->res_str_distinct_group_agg(
        TqexGpuTableHash(dt), total_rows, static_cast<uint32_t>(str_si.GetPrimaryIndex()),
        filter_nonempty ? 1 : 0, int_col_idx, static_cast<uint32_t>(dist_si.GetPrimaryIndex()),
        window, GpuStrGroupStrDistEmitCb, &emitted);
    if (rc != 0) return false;

    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(p.grouped_offset), emitted.size());
    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(p.grouped_limit), emitted.size());
    out.SetCardinality(end - begin);
    for (idx_t i = begin; i < end; ++i) {
        const GpuStrGroupStrDistRow &r = emitted[i];
        const Value str_val = r.str_null ? Value(LogicalType::VARCHAR) : Value(r.str);
        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
            const idx_t src = p.grouped_output_sources[col];
            Value val;
            if (src == str_key_pos) {
                val = str_val;
            } else if (int_key_pos != DConstants::INVALID_INDEX && src == int_key_pos) {
                val = r.ikey_null ? Value(int_key_type) : GroupedKeyValue(int_key_type, r.ikey);
            } else if (src == agg_offset) {
                val = Value::BIGINT(static_cast<int64_t>(r.distinct_cnt));
            } else {
                val = GroupedLiteralOutputValue(p, src - key_count);
            }
            out.SetValue(col, i - begin, std::move(val));
        }
    }
    if (std::getenv("TQEX_RES_STRING_GROUPED_TRACE")) {
        std::fprintf(stderr, "TQEX_RES_STRING_GROUPED_STR_DIST rows=%llu has_ikey=%d ne=%d\n",
                     static_cast<unsigned long long>(end - begin),
                     int_key_pos != DConstants::INVALID_INDEX ? 1 : 0,
                     filter_nonempty ? 1 : 0);
    }
    (void)state;
    return true;
}

// ============================================================================
// Dispatcher 3: ResContainsGroupedAgg (LIKE/NOT LIKE filtered string-key grouped agg)
// ============================================================================
struct GpuStrGroupContainsRow {
    bool key_null;
    string key;
    bool min0_null;
    string min0;
    bool min1_null;
    string min1;
    uint64_t count;
    uint64_t distinct_cnt;
};

static int GpuStrGroupContainsEmitCb(void *u,
                                  const uint8_t *key_bytes, uint32_t key_len, int32_t key_is_null,
                                  const uint8_t *min0_bytes, uint32_t min0_len, int32_t min0_is_null,
                                  const uint8_t *min1_bytes, uint32_t min1_len, int32_t min1_is_null,
                                  uint64_t count, uint64_t distinct_cnt) {
    try {
        std::vector<GpuStrGroupContainsRow> &rows =
            *static_cast<std::vector<GpuStrGroupContainsRow> *>(u);
        GpuStrGroupContainsRow r;
        r.key_null = (key_is_null != 0);
        if (!r.key_null && key_bytes && key_len > 0u) {
            r.key.assign(reinterpret_cast<const char *>(key_bytes), key_len);
        }
        r.min0_null = (min0_is_null != 0);
        if (!r.min0_null && min0_bytes && min0_len > 0u) {
            r.min0.assign(reinterpret_cast<const char *>(min0_bytes), min0_len);
        }
        r.min1_null = (min1_is_null != 0);
        if (!r.min1_null && min1_bytes && min1_len > 0u) {
            r.min1.assign(reinterpret_cast<const char *>(min1_bytes), min1_len);
        }
        r.count = count;
        r.distinct_cnt = distinct_cnt;
        rows.push_back(std::move(r));
        return 0;
    } catch (...) {
        return -1;
    }
}

static bool TryGpuContainsGrouped(ExecutionContext &ctx, const NativePlan &p,
                                       TqexExecutionSourceState &state, DataChunk &out,
                                       DuckTableEntry &dt, uint64_t total_rows,
                                       const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store->res_contains_grouped_agg) return false;
    if (p.string_filters.empty() || p.string_filters.size() > 3) return false;
    if (p.grouped_filtered_topn || p.grouped_unordered_limit || p.grouped_ordered_full ||
        p.grouped_having_count_greater_than >= 0 ||
        GroupedKeyCount(p) != 1 ||
        !p.grouped_affine_outputs.empty() || !p.grouped_literal_outputs.empty() ||
        !p.filter_clauses.empty() || p.filter_root_index >= 0 ||
        p.filter_program || p.fused_expression_program ||
        !p.string_transforms.empty() || p.string_case ||
        !p.expression_instructions.empty() || !p.expression_outputs.empty() ||
        p.grouped_order_sources.size() != 1 || p.grouped_order_descending.size() != 1 ||
        !p.grouped_order_descending[0] ||
        p.grouped_limit < 1 || p.grouped_limit > 1024 ||
        p.grouped_offset < 0 || p.grouped_offset > 1024) {
        return false;
    }

    const auto &scan = *p.scan;
    const LogicalType &key_type = GroupedKeyType(p, 0);
    const idx_t key_col = p.grouped_keys.empty() ? p.grouped_group_key_input_index
                                                 : p.grouped_keys[0].runtime_source_index;
    if (key_type != LogicalType::VARCHAR || !StringType::GetCollation(key_type).empty() ||
        key_col >= scan.output_types.size() || key_col >= scan.column_ids.size() ||
        scan.column_ids[key_col].IsVirtualColumn() ||
        scan.output_types[key_col] != LogicalType::VARCHAR) {
        return false;
    }

    // Verify ALL pushed storage table filters are VARCHAR and owned by p.string_filters
    // (StorageOwnsAllStringPredicates skips non-VARCHAR table filters, so check explicitly!)
    if (ScanFiltersPushed(p)) {
        const auto &tfs = scan.table_filters->filters;
        for (auto it = tfs.begin(); it != tfs.end(); ++it) {
            if (it->first >= scan.output_types.size() ||
                scan.output_types[it->first] != LogicalType::VARCHAR) {
                return false;
            }
        }
        if (!StorageOwnsAllStringPredicates(p)) return false;
    }

    // Partition p.string_filters into optional (key <> ''), required like1, optional like2.
    // Prefer placing a positive LIKE in like1 so sparse-first filtering shrinks fastest.
    const NativeStringFilterSpec *sf_key = nullptr;
    const NativeStringFilterSpec *sf_like1 = nullptr;
    const NativeStringFilterSpec *sf_like2 = nullptr;
    for (idx_t i = 0; i < p.string_filters.size(); ++i) {
        const NativeStringFilterSpec &sf = p.string_filters[i];
        if (sf.input_index >= scan.output_types.size() || sf.input_index >= scan.column_ids.size() ||
            scan.column_ids[sf.input_index].IsVirtualColumn() ||
            scan.output_types[sf.input_index] != LogicalType::VARCHAR ||
            !StringType::GetCollation(scan.output_types[sf.input_index]).empty()) {
            return false;
        }
        if (sf.input_index == key_col && sf.kind == TQEX_STRING_PREDICATE_NE &&
            !sf.negate && sf.literal.empty()) {
            if (sf_key) return false;
            sf_key = &sf;
        } else if (sf.kind == TQEX_STRING_PREDICATE_LIKE &&
                   sf.like_kind == TQEX_STRING_LIKE_CONTAINS &&
                   !sf.literal.empty() &&
                   sf.literal.size() <= tqex_tcr_fused::kStrContainsMaxLiteral) {
            if (!sf_like1) {
                sf_like1 = &sf;
            } else if (!sf_like2) {
                if (sf_like1->negate && !sf.negate) {
                    sf_like2 = sf_like1;
                    sf_like1 = &sf;
                } else {
                    sf_like2 = &sf;
                }
            } else {
                return false;
            }
        } else {
            return false;
        }
    }
    if (!sf_like1) return false;

    // Validate aggregates: 1 COUNT(*) (ordered DESC), 0..2 MIN(VARCHAR), 0..1 COUNT(DISTINCT fixed)
    idx_t cnt_idx = DConstants::INVALID_INDEX;
    idx_t dist_idx = DConstants::INVALID_INDEX;
    idx_t dist_col = DConstants::INVALID_INDEX;
    LogicalType dist_type = LogicalType::SQLNULL;
    idx_t min_agg_idx[2] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX};
    idx_t min_col[2] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX};
    int32_t num_min = 0;

    for (idx_t i = 0; i < p.grouped_aggregates.size(); ++i) {
        const NativeGroupedAggregateSpec &a = p.grouped_aggregates[i];
        if (a.string_min) {
            if (num_min >= 2 || a.result_type != LogicalType::VARCHAR ||
                a.runtime_input_index >= scan.output_types.size() ||
                a.runtime_input_index >= scan.column_ids.size() ||
                scan.column_ids[a.runtime_input_index].IsVirtualColumn() ||
                scan.output_types[a.runtime_input_index] != LogicalType::VARCHAR ||
                !StringType::GetCollation(scan.output_types[a.runtime_input_index]).empty()) {
                return false;
            }
            min_agg_idx[num_min] = i;
            min_col[num_min] = a.runtime_input_index;
            ++num_min;
        } else if (a.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
            if (cnt_idx != DConstants::INVALID_INDEX || a.result_type != LogicalType::BIGINT) {
                return false;
            }
            cnt_idx = i;
        } else if (a.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT) {
            if (dist_idx != DConstants::INVALID_INDEX || a.result_type != LogicalType::BIGINT ||
                a.runtime_input_index >= scan.output_types.size() ||
                a.runtime_input_index >= scan.column_ids.size() ||
                scan.column_ids[a.runtime_input_index].IsVirtualColumn() ||
                !GpuStrGroupIsFixedIntType(a.input_type) ||
                scan.output_types[a.runtime_input_index] != a.input_type) {
                return false;
            }
            dist_idx = i;
            dist_col = a.runtime_input_index;
            dist_type = a.input_type;
        } else {
            return false;
        }
    }
    if (cnt_idx == DConstants::INVALID_INDEX || p.grouped_order_sources[0] != 1 + cnt_idx) {
        return false;
    }
    if (p.grouped_output_sources.size() != p.types.size()) return false;
    for (idx_t c = 0; c < p.grouped_output_sources.size(); ++c) {
        if (p.grouped_output_sources[c] > p.grouped_aggregates.size()) return false;
    }

    const unsigned sw = TqexGpuStoreWorkers(ctx.client, total_rows);
    const StorageIndex key_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[key_col]);
    const StorageIndex l1_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[sf_like1->input_index]);
    StorageIndex l2_si, m0_si, m1_si, dist_si;
    if (sf_like2) l2_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[sf_like2->input_index]);
    if (num_min >= 1) m0_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[min_col[0]]);
    if (num_min >= 2) m1_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[min_col[1]]);
    if (dist_idx != DConstants::INVALID_INDEX) {
        dist_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[dist_col]);
    }

    p.aggregate_backend.Wait();
    if (!GpuStrGroupEnsureVarcharDict(ctx.client, dt, key_si, total_rows, sw, store)) return false;
    if (!GpuStrGroupEnsureVarcharDict(ctx.client, dt, l1_si, total_rows, sw, store)) return false;
    if (sf_like2 && !GpuStrGroupEnsureVarcharDict(ctx.client, dt, l2_si, total_rows, sw, store)) return false;
    if (num_min >= 1 && !GpuStrGroupEnsureVarcharDict(ctx.client, dt, m0_si, total_rows, sw, store)) return false;
    if (num_min >= 2 && !GpuStrGroupEnsureVarcharDict(ctx.client, dt, m1_si, total_rows, sw, store)) return false;
    if (dist_idx != DConstants::INVALID_INDEX &&
        !EnsureGpuFixedColumn(ctx.client, dt, dist_si, dist_type, sw, store)) {
        return false;
    }

    tqex_gpu_store::ResContainsGroupSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.table_hash = TqexGpuTableHash(dt);
    spec.row_count = total_rows;
    spec.key_str_col_idx = static_cast<uint32_t>(key_si.GetPrimaryIndex());
    spec.filter_key_nonempty = sf_key ? 1 : 0;
    spec.like1_col_idx = static_cast<uint32_t>(l1_si.GetPrimaryIndex());
    spec.like1_lit = sf_like1->literal.data();
    spec.like1_len = static_cast<uint32_t>(sf_like1->literal.size());
    spec.like1_negate = sf_like1->negate ? 1 : 0;
    spec.like2_col_idx = sf_like2 ? static_cast<uint32_t>(l2_si.GetPrimaryIndex()) : tqex_gpu_store::kNoCol;
    spec.like2_lit = sf_like2 ? sf_like2->literal.data() : nullptr;
    spec.like2_len = sf_like2 ? static_cast<uint32_t>(sf_like2->literal.size()) : 0u;
    spec.like2_negate = (sf_like2 && sf_like2->negate) ? 1 : 0;
    spec.min0_str_col_idx = (num_min >= 1) ? static_cast<uint32_t>(m0_si.GetPrimaryIndex()) : tqex_gpu_store::kNoCol;
    spec.min1_str_col_idx = (num_min >= 2) ? static_cast<uint32_t>(m1_si.GetPrimaryIndex()) : tqex_gpu_store::kNoCol;
    spec.distinct_col_idx = (dist_idx != DConstants::INVALID_INDEX)
                                ? static_cast<uint32_t>(dist_si.GetPrimaryIndex())
                                : tqex_gpu_store::kNoCol;
    spec.window = static_cast<uint32_t>(p.grouped_limit + p.grouped_offset);

    std::vector<GpuStrGroupContainsRow> emitted;
    const int rc = store->res_contains_grouped_agg(&spec, GpuStrGroupContainsEmitCb, &emitted);
    if (rc != 0) return false;

    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(p.grouped_offset), emitted.size());
    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(p.grouped_limit), emitted.size());
    out.SetCardinality(end - begin);
    for (idx_t i = begin; i < end; ++i) {
        const GpuStrGroupContainsRow &r = emitted[i];
        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
            const idx_t src = p.grouped_output_sources[col];
            Value val;
            if (src == 0) {
                val = r.key_null ? Value(LogicalType::VARCHAR) : Value(r.key);
            } else if (src == 1 + cnt_idx) {
                val = Value::BIGINT(static_cast<int64_t>(r.count));
            } else if (dist_idx != DConstants::INVALID_INDEX && src == 1 + dist_idx) {
                val = Value::BIGINT(static_cast<int64_t>(r.distinct_cnt));
            } else if (num_min >= 1 && src == 1 + min_agg_idx[0]) {
                val = r.min0_null ? Value(LogicalType::VARCHAR) : Value(r.min0);
            } else if (num_min >= 2 && src == 1 + min_agg_idx[1]) {
                val = r.min1_null ? Value(LogicalType::VARCHAR) : Value(r.min1);
            }
            out.SetValue(col, i - begin, std::move(val));
        }
    }
    if (std::getenv("TQEX_RES_STRING_GROUPED_TRACE")) {
        std::fprintf(stderr, "TQEX_RES_STRING_GROUPED_CONTAINS rows=%llu l2=%d nmin=%d dist=%d ne=%d\n",
                     static_cast<unsigned long long>(end - begin), sf_like2 ? 1 : 0, num_min,
                     dist_idx != DConstants::INVALID_INDEX ? 1 : 0, sf_key ? 1 : 0);
    }
    (void)state;
    return true;
}

} // namespace

// ============================================================================
// Unified Resident String & Composite Group-By Entry Point
// ============================================================================
static bool TryGpuStringGroupedScan(ExecutionContext &ctx, const NativePlan &p,
                                   TqexExecutionSourceState &state, DataChunk &out) {
    if (p.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN ||
        !p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !p.scan || !p.scan->bind_data || p.scan->function.name != "seq_scan" ||
        !p.scan->projection_ids.empty() ||
        state.resident_cache_hit || state.resident_cache_build ||
        state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED) {
        return false;
    }

    const tqex_gpu_store::GpuColumnStoreAPI *store = p.aggregate_backend.Metadata()->GpuColumnStoreAPI();
    if (!store || !TqexGpuStoreEnabled()) return false;

    auto &entry = p.scan->bind_data->Cast<TableScanBindData>().table;
    if (!entry.IsDuckTable()) return false;
    DuckTableEntry &dt = entry.Cast<DuckTableEntry>();
    if (!TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) return false;

    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0ULL || total_rows > 0xFFFFFFFEULL) return false;

    // 1. LIKE/NOT LIKE filtered string-key grouped aggregation
    if (TryGpuContainsGrouped(ctx, p, state, out, dt, total_rows, store)) {
        if (state.hook_state_ref) {
            state.hook_state_ref->RecordExecutionPath("fused", "filtered_string_contains_grouped_agg");
        }
        return true;
    }
    // 2. String (+ optional integer) grouped COUNT(DISTINCT)
    if (TryGpuStrDistinctGroup(ctx, p, state, out, dt, total_rows, store)) {
        if (state.hook_state_ref) {
            state.hook_state_ref->RecordExecutionPath("fused", "grouped_string_distinct_agg");
        }
        return true;
    }
    // 3. Composite (string + 0..2 int/minute) COUNT(*) Top-N / unordered LIMIT
    if (TryGpuCompositeStrCount(ctx, p, state, out, dt, total_rows, store)) {
        if (state.hook_state_ref) {
            state.hook_state_ref->RecordExecutionPath("fused", "grouped_composite_string_count_topn");
        }
        return true;
    }
    return false;
}

#endif // TQEX_PACKED_VARCHAR_130
