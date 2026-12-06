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

static bool GpuStrGroupIsFullFixedResident(const tqex_gpu_store::GpuColumnStoreAPI *store,
                                           uint64_t th, uint64_t total_rows, uint32_t cidx) {
    const tqex_gpu_store::ColKey key = {th, total_rows, cidx, 0u};
    const int32_t layout = store->has_col(key);
    return layout == tqex_gpu_store::COL_FIXED || layout == tqex_gpu_store::COL_FIXED_COMP;
}

static bool GpuStrGroupIsFullStrResident(const tqex_gpu_store::GpuColumnStoreAPI *store,
                                         uint64_t th, uint64_t total_rows, uint32_t cidx) {
    const tqex_gpu_store::ColKey key = {th, total_rows, cidx, 0u};
    const int32_t layout = store->has_col(key);
    return layout == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP ||
           layout == tqex_gpu_store::COL_VARCHAR_DICT;
}

static int64_t GpuStrGroupReadFixedUnified(const UnifiedVectorFormat &f, idx_t j,
                                           const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
        return static_cast<int64_t>(UnifiedVectorFormat::GetData<int8_t>(f)[j]);
    case LogicalTypeId::SMALLINT:
        return static_cast<int64_t>(UnifiedVectorFormat::GetData<int16_t>(f)[j]);
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
        return static_cast<int64_t>(UnifiedVectorFormat::GetData<int32_t>(f)[j]);
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        return UnifiedVectorFormat::GetData<int64_t>(f)[j];
    default:
        return 0LL;
    }
}

// Zero-pin RowGroup pruning using DuckDB StringStats metadata for string emptiness or LIKE bounds.
static void GpuStrGroupPruneByStringStats(RowGroupCollection &coll, idx_t str_cidx,
                                          bool require_nonempty, uint32_t positive_like_min_len,
                                          bool is_not_like,
                                          std::vector<tqex::RowGroupInfo> &surviving_inout,
                                          uint64_t &surviving_rows_inout,
                                          uint32_t &extra_pruned_out) {
    extra_pruned_out = 0u;
    if (!require_nonempty && positive_like_min_len == 0u && !is_not_like) {
        return;
    }
    std::vector<tqex::RowGroupInfo> kept;
    kept.reserve(surviving_inout.size());
    uint64_t kept_rows = 0ULL;
    for (size_t i = 0; i < surviving_inout.size(); ++i) {
        const tqex::RowGroupInfo &info = surviving_inout[i];
        RowGroup *rg = coll.GetRowGroup(static_cast<int64_t>(info.rg_idx));
        bool keep = true;
        if (rg) {
            unique_ptr<BaseStatistics> st = rg->GetStatistics(str_cidx);
            if (st) {
                if (!st->CanHaveNoNull()) {
                    keep = false;
                } else if ((require_nonempty || positive_like_min_len > 0u) &&
                           st->GetStatsType() == StatisticsType::STRING_STATS &&
                           StringStats::HasMaxStringLength(*st)) {
                    const uint32_t max_len = StringStats::MaxStringLength(*st);
                    if (require_nonempty && max_len == 0u) {
                        keep = false;
                    }
                    if (positive_like_min_len > 0u && max_len < positive_like_min_len) {
                        keep = false;
                    }
                }
            }
        }
        if (keep) {
            kept.push_back(info);
            kept_rows += static_cast<uint64_t>(info.row_count);
        } else {
            extra_pruned_out += 1u;
        }
    }
    if (extra_pruned_out > 0u) {
        surviving_inout.swap(kept);
        surviving_rows_inout = kept_rows;
    }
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

    const uint64_t th = TqexGpuTableHash(dt);
    const StorageIndex str_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[str_scan_idx]);
    StorageIndex int_si[2];
    uint32_t int_col_idx[2] = {tqex_gpu_store::kNoCol, tqex_gpu_store::kNoCol};
    std::vector<GpuFixedCompColSpec> fixed_specs;
    for (uint32_t i = 0u; i < num_int_keys; ++i) {
        int_si[i] = ResolveLateFetchStorageIndex(dt, scan.column_ids[int_scan_idx[i]]);
        int_col_idx[i] = static_cast<uint32_t>(int_si[i].GetPrimaryIndex());
        fixed_specs.push_back(GpuFixedCompColSpec(int_si[i], scan.output_types[int_scan_idx[i]]));
    }

    p.aggregate_backend.Wait();
    std::vector<StorageIndex> comp_str_cols;
    comp_str_cols.push_back(str_si);
    if (!EnsureGpuMixedCompColumns(ctx.client, dt, th, total_rows, fixed_specs, comp_str_cols,
                                   store)) {
        return false;
    }

    std::vector<GpuStrGroupCompStrRow> emitted;
    const unsigned window = static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
    const int rc = store->res_composite_str_count_topn(
        th, total_rows, static_cast<uint32_t>(str_si.GetPrimaryIndex()),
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

    const uint64_t th = TqexGpuTableHash(dt);
    const StorageIndex str_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[str_scan_idx]);
    const StorageIndex dist_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[dist_scan_idx]);
    uint32_t int_col_idx = tqex_gpu_store::kNoCol;
    StorageIndex int_si;
    std::vector<GpuFixedCompColSpec> fixed_specs;
    fixed_specs.push_back(GpuFixedCompColSpec(dist_si, agg.input_type));
    if (int_key_pos != DConstants::INVALID_INDEX) {
        int_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[int_scan_idx]);
        int_col_idx = static_cast<uint32_t>(int_si.GetPrimaryIndex());
        fixed_specs.push_back(GpuFixedCompColSpec(int_si, int_key_type));
    }

    p.aggregate_backend.Wait();
    std::vector<StorageIndex> dist_str_cols;
    dist_str_cols.push_back(str_si);
    if (!EnsureGpuMixedCompColumns(ctx.client, dt, th, total_rows, fixed_specs, dist_str_cols,
                                   store)) {
        return false;
    }

    std::vector<GpuStrGroupStrDistRow> emitted;
    const unsigned window = static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
    const int rc = store->res_str_distinct_group_agg(
        th, total_rows, static_cast<uint32_t>(str_si.GetPrimaryIndex()),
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

static bool GpuStrGroupContainsBytes(const char *hay, size_t hlen,
                                     const char *ned, size_t nlen) {
    if (nlen == 0u) return true;
    if (hlen < nlen) return false;
    const unsigned char first = static_cast<unsigned char>(ned[0]);
    if (nlen == 1u) {
        return std::memchr(hay, first, hlen) != nullptr;
    }
    const size_t limit = hlen - nlen;
    size_t pos = 0u;
    while (pos <= limit) {
        const void *hit = std::memchr(hay + pos, first, (limit - pos) + 1u);
        if (!hit) return false;
        const size_t idx = static_cast<size_t>(static_cast<const char *>(hit) - hay);
        if (std::memcmp(hay + idx + 1u, ned + 1u, nlen - 1u) == 0) {
            return true;
        }
        pos = idx + 1u;
    }
    return false;
}

static bool GpuStrGroupBytesLess(const char *a, size_t alen,
                                 const char *b, size_t blen) {
    const size_t common = (alen < blen) ? alen : blen;
    if (common > 0u) {
        const int cmp = std::memcmp(a, b, common);
        if (cmp != 0) return cmp < 0;
    }
    return alen < blen;
}

struct GpuStrGroupLateMatKey {
    bool is_null;
    std::string val;

    GpuStrGroupLateMatKey() : is_null(false), val() {}
    bool operator==(const GpuStrGroupLateMatKey &o) const {
        return is_null == o.is_null && (is_null || val == o.val);
    }
};

struct GpuStrGroupLateMatKeyHash {
    size_t operator()(const GpuStrGroupLateMatKey &k) const {
        if (k.is_null) {
            return static_cast<size_t>(0x9E3779B97F4A7C15ULL);
        }
        return std::hash<std::string>()(k.val) ^ static_cast<size_t>(0xBF58476D1CE4E5B9ULL);
    }
};

struct GpuStrGroupLateMatAcc {
    uint64_t count;
    bool min0_valid;
    std::string min0;
    bool min1_valid;
    std::string min1;
    std::unordered_set<int64_t> dist_set;

    GpuStrGroupLateMatAcc()
        : count(0ULL), min0_valid(false), min0(), min1_valid(false), min1(), dist_set() {}
};

struct GpuStrGroupContainsRowLess {
    bool operator()(const GpuStrGroupContainsRow &a,
                    const GpuStrGroupContainsRow &b) const {
        if (a.count != b.count) return a.count > b.count;
        if (a.key_null != b.key_null) return !a.key_null;
        return GpuStrGroupBytesLess(a.key.data(), a.key.size(),
                                    b.key.data(), b.key.size());
    }
};

struct GpuStrGroupFlatStrPool {
    std::vector<char> bytes;
    std::vector<uint32_t> offs;
    std::vector<uint32_t> lens;
    std::vector<uint8_t> nulls;

    void Reserve(size_t n_rows, size_t est_bytes) {
        offs.reserve(n_rows);
        lens.reserve(n_rows);
        nulls.reserve(n_rows);
        bytes.reserve(est_bytes);
    }
    void Clear() {
        bytes.clear();
        offs.clear();
        lens.clear();
        nulls.clear();
    }
    void Push(const char *p, uint32_t len, bool is_null) {
        offs.push_back(static_cast<uint32_t>(bytes.size()));
        if (is_null) {
            lens.push_back(0u);
            nulls.push_back(1u);
        } else {
            lens.push_back(len);
            nulls.push_back(0u);
            if (len > 0u && p) {
                bytes.insert(bytes.end(), p, p + len);
            }
        }
    }
    size_t Size() const { return nulls.size(); }
};

struct GpuStrGroupArenaSpan {
    uint32_t worker_id;
    uint32_t off;
    uint32_t len;
    uint8_t is_null;
    uint8_t passed;
    GpuStrGroupArenaSpan() : worker_id(0u), off(0u), len(0u), is_null(1u), passed(0u) {}
};

struct GpuStrGroupRgSpan {
    uint32_t rg_idx;
    uint64_t row_start;
    uint32_t row_count;
};

struct GpuStrGroupLateRgWork {
    uint32_t rg_idx;
    uint32_t rid_begin;
    uint32_t rid_end;
};

static inline uint32_t GpuStrGroupUnpackBitpackedU32(const uint8_t *packed, uint32_t row_in_seg,
                                                     uint8_t bit_width) {
    if (bit_width == 0u) return 0u;
    const uint32_t w = static_cast<uint32_t>(bit_width);
    if (w >= 32u) {
        uint32_t val = 0u;
        std::memcpy(&val, packed + static_cast<uint64_t>(row_in_seg) * 4ULL, 4u);
        return val;
    }
    const uint64_t bit_pos = static_cast<uint64_t>(row_in_seg) * static_cast<uint64_t>(w);
    const uint64_t word_idx = bit_pos >> 5u;
    const uint32_t bit_in_word = static_cast<uint32_t>(bit_pos & 31ULL);
    uint32_t w0 = 0u;
    std::memcpy(&w0, packed + (word_idx << 2u), 4u);
    const uint32_t mask = (1u << w) - 1u;
    if (bit_in_word + w <= 32u) {
        return (w0 >> bit_in_word) & mask;
    }
    uint32_t w1 = 0u;
    std::memcpy(&w1, packed + ((word_idx + 1ULL) << 2u), 4u);
    return ((w0 >> bit_in_word) | (w1 << (32u - bit_in_word))) & mask;
}

static int GpuStrGroupLateEmitKeyCb(void *u, uint32_t, const uint8_t *bytes, uint32_t len,
                                    int32_t is_null) {
    try {
        GpuStrGroupFlatStrPool &pool = *static_cast<GpuStrGroupFlatStrPool *>(u);
        pool.Push(reinterpret_cast<const char *>(bytes), len, is_null != 0);
        return 0;
    } catch (...) {
        return -1;
    }
}

static bool GpuStrGroupReadUncompInblockRow(const uint8_t *base, uint32_t dict_size,
                                            uint32_t dict_end, uint32_t rel,
                                            const uint8_t *&ptr_out, uint32_t &len_out) {
    int32_t cur = 0;
    std::memcpy(&cur, base + 8u + static_cast<size_t>(rel) * sizeof(int32_t), sizeof(int32_t));
    if (cur < 0) return false; // external >4 KB overflow block -> fallback
    uint32_t prev_abs = 0u;
    if (rel > 0u) {
        int32_t prev = 0;
        std::memcpy(&prev, base + 8u + static_cast<size_t>(rel - 1u) * sizeof(int32_t),
                    sizeof(int32_t));
        prev_abs = (prev < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(prev))
                              : static_cast<uint32_t>(prev);
    }
    const uint32_t cur_u = static_cast<uint32_t>(cur);
    if (cur_u < prev_abs || cur_u > dict_size || cur_u > dict_end) return false;
    len_out = cur_u - prev_abs;
    ptr_out = (len_out > 0u) ? (base + dict_end - cur_u) : nullptr;
    return true;
}

static int64_t GpuStrGroupReadFixedRawPtr(const uint8_t *ptr, const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT: {
        int8_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case LogicalTypeId::SMALLINT: {
        int16_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: {
        int32_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: {
        int64_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return v;
    }
    default:
        return 0LL;
    }
}

static size_t GpuStrGroupFixedWidthBytes(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT: return 1u;
    case LogicalTypeId::SMALLINT: return 2u;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: return 4u;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: return 8u;
    default: return 0u;
    }
}

static bool GpuStrGroupTableColAllValid(ClientContext &ctx, DuckTableEntry &dt,
                                        StorageIndex col_si) {
    try {
        unique_ptr<BaseStatistics> st =
            dt.GetStorage().GetStatistics(ctx, col_si.GetPrimaryIndex());
        return st && !st->CanHaveNull();
    } catch (...) {
        return false;
    }
}

// Scoped reusable worker pool (zero static/global threads, zero-alloc Run dispatch, cleanly
// joined in destructor) created right before the GPU filter so thread startup overlaps 100% with
// GPU execution and is shared across Phase 2 (l2) and Phase 3 (winning payload fetch).
struct GpuStrGroupScopedPool {
    size_t nw;
    vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    void (*job_fn)(void *, size_t);
    void *job_ctx;
    uint64_t gen;
    size_t remaining;
    bool exit_after_job;
    bool stop;

    explicit GpuStrGroupScopedPool(size_t n_threads)
        : nw(n_threads < 1u ? 1u : n_threads), job_fn(nullptr), job_ctx(nullptr), gen(0ULL),
          remaining(0u), exit_after_job(false), stop(false) {
        if (nw > 1u) {
            workers.reserve(nw - 1u);
            try {
                for (size_t t = 1u; t < nw; ++t) {
                    workers.emplace_back([this, t]() { WorkerLoop(t); });
                }
            } catch (...) {
                nw = workers.size() + 1u;
            }
        }
    }

    ~GpuStrGroupScopedPool() {
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_start.notify_all();
            for (size_t i = 0u; i < workers.size(); ++i) {
                if (workers[i].joinable()) workers[i].join();
            }
        }
    }

    void WorkerLoop(size_t tid) {
        uint64_t seen = 0ULL;
        for (;;) {
            void (*fn)(void *, size_t) = nullptr;
            void *ctx_ptr = nullptr;
            bool should_exit = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_start.wait(lk, [&]() { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
                fn = job_fn;
                ctx_ptr = job_ctx;
                should_exit = exit_after_job;
            }
            if (fn) fn(ctx_ptr, tid);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--remaining == 0u) {
                    cv_done.notify_one();
                }
            }
            if (should_exit) return;
        }
    }

    template <typename Fn>
    void Run(Fn &&fn, bool last_job = false) {
        if (workers.empty()) {
            fn(0u);
            return;
        }
        typedef typename std::remove_reference<Fn>::type FnT;
        FnT *fp = &fn;
        auto thunk = [](void *p, size_t tid) { (*static_cast<FnT *>(p))(tid); };
        {
            std::lock_guard<std::mutex> lk(mu);
            job_fn = thunk;
            job_ctx = static_cast<void *>(fp);
            exit_after_job = last_job;
            remaining = workers.size();
            ++gen;
        }
        cv_start.notify_all();
        fn(0u);
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return remaining == 0u; });
            job_fn = nullptr;
            job_ctx = nullptr;
            if (last_job) stop = true;
        }
    }
};

// Segment-batched selective fixed integer reader for one RowGroup:
// Jumps straight to abs_rids[0]'s segment via ColumnData::InitializeScanWithOffset, handles
// COMPRESSION_RLE with 4x-unrolled 64-bit run skipping, skips per-RG statistics when
// col_all_valid is known at the table level, and lazily initializes fb_chunk ONLY on fallback.
static bool GpuStrGroupFetchRgFixedRows(ClientContext &ctx, RowGroupCollection &coll, RowGroup *rg,
                                        DuckTransaction &tx, StorageIndex col_si,
                                        const LogicalType &col_type, bool col_all_valid,
                                        const uint32_t *abs_rids, size_t count,
                                        TableScanState &scan_st, DataChunk &fb_chunk,
                                        bool &fb_chunk_ready, ColumnFetchState &fb_state,
                                        int64_t *out_vals, uint8_t *out_valids) {
    if (count == 0u) return true;
    if (!rg || rg->GetCommittedRowCount() != rg->count) return false;
    const size_t elem_w = GpuStrGroupFixedWidthBytes(col_type);
    if (elem_w == 0u) return false;

    const idx_t col_primary = col_si.GetPrimaryIndex();
    auto fallback_range = [&](size_t s_begin, size_t s_end) -> bool {
        if (!fb_chunk_ready) {
            vector<LogicalType> dtypes(1u, col_type);
            fb_chunk.Initialize(ctx, dtypes);
            fb_chunk_ready = true;
        }
        vector<StorageIndex> single_col(1u, col_si);
        for (size_t pos = s_begin; pos < s_end;) {
            const idx_t bn = static_cast<idx_t>(std::min<size_t>(
                static_cast<size_t>(STANDARD_VECTOR_SIZE), s_end - pos));
            fb_chunk.Reset();
            for (idx_t j = 0; j < bn; ++j) {
                rg->FetchRow(TransactionData(tx), fb_state, single_col,
                             static_cast<row_t>(abs_rids[pos + static_cast<size_t>(j)]), fb_chunk,
                             j);
            }
            fb_chunk.SetCardinality(bn);
            UnifiedVectorFormat df;
            fb_chunk.data[0].ToUnifiedFormat(bn, df);
            const bool dav = df.validity.AllValid();
            for (idx_t j = 0; j < bn; ++j) {
                const idx_t dj = df.sel->get_index(j);
                if (dav || df.validity.RowIsValid(dj)) {
                    out_valids[pos + static_cast<size_t>(j)] = 1u;
                    out_vals[pos + static_cast<size_t>(j)] =
                        GpuStrGroupReadFixedUnified(df, dj, col_type);
                } else {
                    out_valids[pos + static_cast<size_t>(j)] = 0u;
                    out_vals[pos + static_cast<size_t>(j)] = 0LL;
                }
            }
            pos += static_cast<size_t>(bn);
        }
        return true;
    };

    const idx_t first_rel =
        (static_cast<idx_t>(abs_rids[0]) >= rg->start)
            ? (static_cast<idx_t>(abs_rids[0]) - rg->start)
            : 0u;
    const idx_t vec_off = first_rel / STANDARD_VECTOR_SIZE;
    if (!RowGroupCollection::InitializeScanInRowGroup(scan_st.table_state, coll, *rg, vec_off,
                                                      rg->start + rg->count)) {
        return fallback_range(0u, count);
    }
    ColumnScanState &cs = scan_st.table_state.column_scans[0];
    if (!cs.current || !cs.segment_tree) {
        return fallback_range(0u, count);
    }

    PackedValidityReader vreader;
    bool vreader_ok = true;
    if (!col_all_valid) {
        vreader_ok = vreader.Init(rg, col_primary, cs);
    }

    size_t idx = 0u;
    ColumnSegment *seg = cs.current;
    while (seg && idx < count) {
        const idx_t seg_start = seg->start;
        const idx_t seg_end = seg_start + seg->count;
        if (static_cast<idx_t>(abs_rids[idx]) >= seg_end) {
            seg = cs.segment_tree->GetNextSegment(seg);
            continue;
        }
        if (static_cast<idx_t>(abs_rids[idx]) < seg_start) {
            return fallback_range(idx, count);
        }
        size_t s_end = idx;
        while (s_end < count && static_cast<idx_t>(abs_rids[s_end]) < seg_end) {
            ++s_end;
        }

        bool seg_handled = false;
        if (seg->GetCompressionFunction().type == CompressionType::COMPRESSION_RLE &&
            seg->segment_type == ColumnSegmentType::PERSISTENT && seg->block && vreader_ok) {
            BufferHandle pin = BufferManager::GetBufferManager(seg->db).Pin(seg->block);
            const idx_t offset = seg->GetBlockOffset();
            const idx_t block_size = seg->GetBlockManager().GetBlockSize();
            if (offset < block_size) {
                const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
                if (seg_size >= 8u) {
                    const uint8_t *base = pin.Ptr() + offset;
                    uint64_t rle_count_offset = 0ULL;
                    std::memcpy(&rle_count_offset, base, sizeof(uint64_t));
                    if (rle_count_offset >= 8u &&
                        rle_count_offset <= static_cast<uint64_t>(seg_size)) {
                        const uint64_t max_entries = std::min<uint64_t>(
                            (rle_count_offset - 8u) / elem_w,
                            (static_cast<uint64_t>(seg_size) - rle_count_offset) /
                                sizeof(uint16_t));
                        const uint8_t *rl_base = base + rle_count_offset;
                        uint64_t run_end = 0ULL;
                        size_t k = idx;
                        uint64_t target_rel =
                            static_cast<uint64_t>(static_cast<idx_t>(abs_rids[k]) - seg_start);
                        uint64_t e = 0ULL;
                        while (e < max_entries && k < s_end) {
                            if (e + 4ULL <= max_entries) {
                                uint64_t w4 = 0ULL;
                                std::memcpy(&w4, rl_base + e * sizeof(uint16_t), sizeof(uint64_t));
                                const uint64_t r0 = w4 & 0xFFFFULL;
                                const uint64_t r1 = (w4 >> 16u) & 0xFFFFULL;
                                const uint64_t r2 = (w4 >> 32u) & 0xFFFFULL;
                                const uint64_t r3 = (w4 >> 48u) & 0xFFFFULL;
                                const uint64_t s4 = r0 + r1 + r2 + r3;
                                if (run_end + s4 <= target_rel && r0 != 0ULL && r1 != 0ULL &&
                                    r2 != 0ULL && r3 != 0ULL) {
                                    run_end += s4;
                                    e += 4ULL;
                                    continue;
                                }
                            }
                            uint16_t rl = 0u;
                            std::memcpy(&rl, rl_base + e * sizeof(uint16_t), sizeof(uint16_t));
                            if (rl == 0u) break;
                            run_end += static_cast<uint64_t>(rl);
                            if (target_rel < run_end) {
                                const int64_t val =
                                    GpuStrGroupReadFixedRawPtr(base + 8u + e * elem_w, col_type);
                                while (k < s_end && target_rel < run_end) {
                                    if (col_all_valid ||
                                        vreader.IsValid(static_cast<idx_t>(abs_rids[k]))) {
                                        out_valids[k] = 1u;
                                        out_vals[k] = val;
                                    } else {
                                        out_valids[k] = 0u;
                                        out_vals[k] = 0LL;
                                    }
                                    ++k;
                                    if (k < s_end) {
                                        target_rel = static_cast<uint64_t>(
                                            static_cast<idx_t>(abs_rids[k]) - seg_start);
                                    }
                                }
                            }
                            ++e;
                        }
                        if (k == s_end) {
                            seg_handled = true;
                        }
                    }
                }
            }
        }
        if (!seg_handled) {
            if (!fallback_range(idx, s_end)) return false;
        }
        idx = s_end;
        seg = cs.segment_tree->GetNextSegment(seg);
    }
    if (idx < count) {
        return fallback_range(idx, count);
    }
    return true;
}

// Zero-copy segment-batched selective VARCHAR visitor for one RowGroup:
// Jumps straight to abs_rids[0]'s segment via ColumnData::InitializeScanWithOffset, pins each
// touched FSST / DICTIONARY / UNCOMPRESSED_INBLOCK segment ONCE, skips per-RG statistics when
// col_all_valid is known at the table level, and invokes on_row(k, is_null, ptr, len) directly.
template <typename OnRowFn>
static bool GpuStrGroupVisitRgVarcharRows(ClientContext &ctx, RowGroupCollection &coll,
                                          RowGroup *rg, DuckTransaction &tx, StorageIndex col_si,
                                          bool col_all_valid, const uint32_t *abs_rids,
                                          size_t count, TableScanState &scan_st,
                                          DataChunk &fb_chunk, bool &fb_chunk_ready,
                                          ColumnFetchState &fb_state,
                                          std::vector<uint32_t> &fsst_lens,
                                          std::vector<uint8_t> &decode_buf, OnRowFn &&on_row) {
    if (count == 0u) return true;
    if (!rg || rg->GetCommittedRowCount() != rg->count) return false;

    const idx_t col_primary = col_si.GetPrimaryIndex();
    auto fallback_range = [&](size_t s_begin, size_t s_end) -> bool {
        if (!fb_chunk_ready) {
            vector<LogicalType> stypes(1u, LogicalType::VARCHAR);
            fb_chunk.Initialize(ctx, stypes);
            fb_chunk_ready = true;
        }
        vector<StorageIndex> single_col(1u, col_si);
        for (size_t pos = s_begin; pos < s_end;) {
            const idx_t bn = static_cast<idx_t>(std::min<size_t>(
                static_cast<size_t>(STANDARD_VECTOR_SIZE), s_end - pos));
            fb_chunk.Reset();
            for (idx_t j = 0; j < bn; ++j) {
                rg->FetchRow(TransactionData(tx), fb_state, single_col,
                             static_cast<row_t>(abs_rids[pos + static_cast<size_t>(j)]), fb_chunk,
                             j);
            }
            fb_chunk.SetCardinality(bn);
            UnifiedVectorFormat uf;
            fb_chunk.data[0].ToUnifiedFormat(bn, uf);
            const string_t *strs = UnifiedVectorFormat::GetData<string_t>(uf);
            const bool av = uf.validity.AllValid();
            for (idx_t j = 0; j < bn; ++j) {
                const idx_t sj = uf.sel->get_index(j);
                const size_t k = pos + static_cast<size_t>(j);
                if (!av && !uf.validity.RowIsValid(sj)) {
                    on_row(k, true, static_cast<const char *>(nullptr), 0u);
                } else {
                    const string_t &sv = strs[sj];
                    const uint32_t slen = static_cast<uint32_t>(sv.GetSize());
                    on_row(k, false, slen > 0u ? sv.GetData() : nullptr, slen);
                }
            }
            pos += static_cast<size_t>(bn);
        }
        return true;
    };

    const idx_t first_rel =
        (static_cast<idx_t>(abs_rids[0]) >= rg->start)
            ? (static_cast<idx_t>(abs_rids[0]) - rg->start)
            : 0u;
    const idx_t vec_off = first_rel / STANDARD_VECTOR_SIZE;
    if (!RowGroupCollection::InitializeScanInRowGroup(scan_st.table_state, coll, *rg, vec_off,
                                                      rg->start + rg->count)) {
        return fallback_range(0u, count);
    }
    ColumnScanState &cs = scan_st.table_state.column_scans[0];
    if (!cs.current || !cs.segment_tree) {
        return fallback_range(0u, count);
    }

    PackedValidityReader vreader;
    bool vreader_ok = true;
    if (!col_all_valid) {
        vreader_ok = vreader.Init(rg, col_primary, cs);
    }

    size_t idx = 0u;
    ColumnSegment *seg = cs.current;
    while (seg && idx < count) {
        const idx_t seg_start = seg->start;
        const idx_t seg_end = seg_start + seg->count;
        if (static_cast<idx_t>(abs_rids[idx]) >= seg_end) {
            seg = cs.segment_tree->GetNextSegment(seg);
            continue;
        }
        if (static_cast<idx_t>(abs_rids[idx]) < seg_start) {
            return fallback_range(idx, count);
        }
        size_t s_end = idx;
        while (s_end < count && static_cast<idx_t>(abs_rids[s_end]) < seg_end) {
            ++s_end;
        }

        const CompressionType ct = seg->GetCompressionFunction().type;
        bool seg_handled = false;

        if (ct == CompressionType::COMPRESSION_DICTIONARY) {
            PackedDictBlockView dv;
            if (dv.Pin(seg)) {
                for (size_t k = idx; k < s_end; ++k) {
                    const uint32_t rel =
                        static_cast<uint32_t>(static_cast<idx_t>(abs_rids[k]) - seg_start);
                    const uint32_t code =
                        GpuStrGroupUnpackBitpackedU32(dv.packed_codes, rel, dv.width);
                    if (code == 0u || code >= dv.entries) {
                        on_row(k, true, static_cast<const char *>(nullptr), 0u);
                    } else {
                        uint32_t slen = 0u;
                        const uint8_t *sp = dv.StringPtr(code, slen);
                        on_row(k, false, (slen > 0u && sp) ? reinterpret_cast<const char *>(sp)
                                                           : nullptr,
                               slen);
                    }
                }
                seg_handled = true;
            }
        } else if (ct == CompressionType::COMPRESSION_UNCOMPRESSED &&
                   seg->segment_type == ColumnSegmentType::PERSISTENT && seg->block && vreader_ok) {
            BufferHandle pin = BufferManager::GetBufferManager(seg->db).Pin(seg->block);
            const idx_t offset = seg->GetBlockOffset();
            const idx_t block_size = seg->GetBlockManager().GetBlockSize();
            if (offset < block_size) {
                const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
                const idx_t seg_cnt = seg->count.load();
                if (seg_size >= 8u) {
                    const uint8_t *base = pin.Ptr() + offset;
                    uint32_t dict_size = 0u, dict_end = 0u;
                    std::memcpy(&dict_size, base, 4u);
                    std::memcpy(&dict_end, base + 4u, 4u);
                    if (dict_end <= seg_size && dict_size <= dict_end &&
                        8ULL + static_cast<uint64_t>(seg_cnt) * sizeof(int32_t) <=
                            static_cast<uint64_t>(dict_end - dict_size)) {
                        for (size_t k = idx; k < s_end; ++k) {
                            if (!col_all_valid &&
                                !vreader.IsValid(static_cast<idx_t>(abs_rids[k]))) {
                                on_row(k, true, static_cast<const char *>(nullptr), 0u);
                                continue;
                            }
                            const uint32_t rel =
                                static_cast<uint32_t>(static_cast<idx_t>(abs_rids[k]) - seg_start);
                            const uint8_t *sp = nullptr;
                            uint32_t slen = 0u;
                            if (GpuStrGroupReadUncompInblockRow(base, dict_size, dict_end, rel, sp,
                                                                slen)) {
                                on_row(k, false,
                                       (slen > 0u && sp) ? reinterpret_cast<const char *>(sp)
                                                         : nullptr,
                                       slen);
                            } else {
                                if (!fallback_range(k, k + 1u)) return false;
                            }
                        }
                        seg_handled = true;
                    }
                }
            }
        } else if (ct == CompressionType::COMPRESSION_FSST && vreader_ok) {
            PackedFsstBlockView fv;
            if (fv.Pin(seg)) {
                if (!fv.has_symtable) {
                    for (size_t k = idx; k < s_end; ++k) {
                        const bool is_null =
                            !col_all_valid && !vreader.IsValid(static_cast<idx_t>(abs_rids[k]));
                        on_row(k, is_null, static_cast<const char *>(nullptr), 0u);
                    }
                    seg_handled = true;
                } else {
                    const idx_t max_rel = static_cast<idx_t>(abs_rids[s_end - 1u]) - seg_start;
                    const idx_t need_n = max_rel + 1u;
                    const idx_t aligned_n =
                        BitpackingPrimitives::RoundUpToAlgorithmGroupSize(need_n);
                    if (fsst_lens.size() < aligned_n) {
                        fsst_lens.resize(aligned_n);
                    }
                    if (fv.width == 0u) {
                        std::memset(fsst_lens.data(), 0, need_n * sizeof(uint32_t));
                    } else {
                        BitpackingPrimitives::UnPackBuffer<uint32_t>(
                            data_ptr_cast(fsst_lens.data()),
                            const_cast<data_ptr_t>(fv.packed_lens), aligned_n, fv.width);
                    }
                    uint32_t run_end = 0u;
                    size_t k = idx;
                    idx_t next_rel = static_cast<idx_t>(abs_rids[k]) - seg_start;
                    bool fsst_ok = true;
                    for (idx_t i = 0; i <= max_rel; ++i) {
                        const uint32_t clen = fsst_lens[i];
                        run_end += clen;
                        if (i == next_rel) {
                            if (run_end > fv.dict_size) {
                                fsst_ok = false;
                                break;
                            }
                            if (!col_all_valid &&
                                !vreader.IsValid(static_cast<idx_t>(abs_rids[k]))) {
                                on_row(k, true, static_cast<const char *>(nullptr), 0u);
                            } else if (clen == 0u) {
                                on_row(k, false, static_cast<const char *>(nullptr), 0u);
                            } else {
                                const size_t max_out = static_cast<size_t>(clen) * 8u;
                                if (decode_buf.size() < max_out) {
                                    decode_buf.resize(max_out);
                                }
                                const uint8_t *cp = fv.base + fv.dict_end - run_end;
                                const uint32_t dlen = TqexHostFsstDecode(
                                    cp, clen, fv.sym_table, fv.sym_len, decode_buf.data());
                                on_row(k, false,
                                       dlen > 0u ? reinterpret_cast<const char *>(decode_buf.data())
                                                 : nullptr,
                                       dlen);
                            }
                            ++k;
                            if (k >= s_end) break;
                            next_rel = static_cast<idx_t>(abs_rids[k]) - seg_start;
                        }
                    }
                    if (fsst_ok) {
                        seg_handled = true;
                    }
                }
            }
        }

        if (!seg_handled) {
            if (!fallback_range(idx, s_end)) return false;
        }
        idx = s_end;
        seg = cs.segment_tree->GetNextSegment(seg);
    }

    if (idx < count) {
        return fallback_range(idx, count);
    }
    return true;
}

static bool GpuStrGroupBuildRgBucketsFromSpans(const std::vector<GpuStrGroupRgSpan> &spans,
                                               const uint32_t *sorted_rids, uint32_t n_rids,
                                               std::vector<GpuStrGroupLateRgWork> &out_work) {
    out_work.clear();
    if (n_rids == 0u) return true;
    out_work.reserve(std::min<size_t>(spans.size(), static_cast<size_t>(n_rids)));
    uint32_t rpos = 0u;
    for (size_t i = 0; i < spans.size() && rpos < n_rids; ++i) {
        const GpuStrGroupRgSpan &sp = spans[i];
        const uint64_t rg_end = sp.row_start + static_cast<uint64_t>(sp.row_count);
        while (rpos < n_rids && static_cast<uint64_t>(sorted_rids[rpos]) < sp.row_start) {
            ++rpos;
        }
        const uint32_t b = rpos;
        while (rpos < n_rids && static_cast<uint64_t>(sorted_rids[rpos]) < rg_end) {
            ++rpos;
        }
        if (rpos > b) {
            GpuStrGroupLateRgWork w;
            w.rg_idx = sp.rg_idx;
            w.rid_begin = b;
            w.rid_end = rpos;
            out_work.push_back(w);
        }
    }
    return rpos == n_rids;
}

static bool GpuStrGroupParallelFetchVarcharArena(
    ClientContext &ctx, DuckTableEntry &dt, RowGroupCollection &coll, DuckTransaction &tx,
    GpuStrGroupScopedPool &pool, const std::vector<GpuStrGroupLateRgWork> &rg_work,
    StorageIndex col_si, const uint32_t *sorted_rids, uint32_t n_rids, bool eval_like,
    const char *like_pat, size_t like_plen, bool like_neg, bool store_bytes,
    std::vector<std::vector<char>> &worker_bytes, std::vector<GpuStrGroupArenaSpan> &out_spans) {
    out_spans.assign(static_cast<size_t>(n_rids), GpuStrGroupArenaSpan());
    worker_bytes.clear();
    if (n_rids == 0u) return true;

    const bool col_all_valid = GpuStrGroupTableColAllValid(ctx, dt, col_si);
    const size_t nw = pool.nw;
    worker_bytes.resize(nw);

    std::atomic<size_t> next_w(0u);
    std::atomic<bool> failed(false);
    pool.Run([&](size_t tid) {
        try {
            std::vector<char> &lbuf = worker_bytes[tid];
            if (store_bytes) {
                lbuf.reserve(static_cast<size_t>(std::max<size_t>(4096u, (n_rids / nw + 1u) * 96u)));
            }
            TableScanState scan_st;
            vector<StorageIndex> one(1u, col_si);
            scan_st.Initialize(one, ctx, nullptr);
            DataChunk fb_chunk;
            bool fb_ready = false;
            ColumnFetchState fb_state;
            std::vector<uint32_t> fsst_lens;
            std::vector<uint8_t> decode_buf;
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) return;
                const size_t wi = next_w.fetch_add(1u, std::memory_order_relaxed);
                if (wi >= rg_work.size()) return;
                const GpuStrGroupLateRgWork &item = rg_work[wi];
                RowGroup *rg = coll.GetRowGroup(static_cast<int64_t>(item.rg_idx));
                const uint32_t base_idx = item.rid_begin;
                const size_t cnt = static_cast<size_t>(item.rid_end - item.rid_begin);
                auto on_row = [&](size_t k, bool is_null, const char *ptr, uint32_t len) {
                    GpuStrGroupArenaSpan &sp = out_spans[base_idx + k];
                    sp.is_null = is_null ? 1u : 0u;
                    bool pass = true;
                    if (eval_like) {
                        if (is_null) {
                            pass = false;
                        } else {
                            const bool hit = GpuStrGroupContainsBytes(ptr, len, like_pat, like_plen);
                            pass = like_neg ? !hit : hit;
                        }
                    }
                    sp.passed = pass ? 1u : 0u;
                    if (store_bytes && pass && !is_null && len > 0u && ptr) {
                        sp.worker_id = static_cast<uint32_t>(tid);
                        sp.off = static_cast<uint32_t>(lbuf.size());
                        sp.len = len;
                        lbuf.insert(lbuf.end(), ptr, ptr + len);
                    } else {
                        sp.worker_id = 0u;
                        sp.off = 0u;
                        sp.len = 0u;
                    }
                };
                if (!GpuStrGroupVisitRgVarcharRows(ctx, coll, rg, tx, col_si, col_all_valid,
                                                   sorted_rids + base_idx, cnt, scan_st, fb_chunk,
                                                   fb_ready, fb_state, fsst_lens, decode_buf,
                                                   on_row)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    });
    return !failed.load(std::memory_order_acquire);
}

struct GpuStrGroupWinRowRef {
    uint32_t row_id;
    uint32_t win_grp;
    bool operator<(const GpuStrGroupWinRowRef &o) const {
        return row_id < o.row_id;
    }
};

struct GpuStrGroupSliceKey {
    const char *ptr;
    uint32_t len;
    uint8_t is_null;
    bool operator==(const GpuStrGroupSliceKey &o) const {
        if (is_null != o.is_null) return false;
        if (is_null) return true;
        return len == o.len && (len == 0u || std::memcmp(ptr, o.ptr, len) == 0);
    }
};

struct GpuStrGroupSliceKeyHash {
    size_t operator()(const GpuStrGroupSliceKey &k) const {
        if (k.is_null) return static_cast<size_t>(0x9E3779B97F4A7C15ULL);
        uint64_t h = 14695981039346656037ULL;
        const uint8_t *p = reinterpret_cast<const uint8_t *>(k.ptr);
        for (uint32_t i = 0u; i < k.len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return static_cast<size_t>(h);
    }
};

struct GpuStrGroupSliceGroupEntry {
    GpuStrGroupSliceKey key;
    int32_t head;
    uint32_t count;
};

struct GpuStrGroupSliceGroupEntryLess {
    bool operator()(const GpuStrGroupSliceGroupEntry &a,
                    const GpuStrGroupSliceGroupEntry &b) const {
        if (a.count != b.count) return a.count > b.count;
        if (a.key.is_null != b.key.is_null) return !a.key.is_null;
        return GpuStrGroupBytesLess(a.key.ptr, a.key.len, b.key.ptr, b.key.len);
    }
};

// Single-pass fused parallel payload fetcher for winning Top-(offset+limit) groups:
// Reuses the warm scoped thread pool from Phase 2, fetches any unloaded MIN(VARCHAR) columns
// (reducing directly into per-thread local_min arrays) AND COUNT(DISTINCT) fixed integer column.
static bool GpuStrGroupParallelFetchWinningPayloads(
    ClientContext &ctx, DuckTableEntry &dt, RowGroupCollection &coll, DuckTransaction &tx,
    GpuStrGroupScopedPool &pool, const std::vector<GpuStrGroupLateRgWork> &win_rg_work,
    const uint32_t *win_rids, const GpuStrGroupWinRowRef *win_refs, uint32_t n_win, size_t w_cnt,
    bool need_m0, StorageIndex m0_si, bool need_m1, StorageIndex m1_si, bool need_dist,
    StorageIndex dist_si, const LogicalType &dist_type,
    std::vector<GpuStrGroupContainsRow> &emitted, std::vector<int64_t> &dist_vals,
    std::vector<uint8_t> &dist_valids) {
    if (n_win == 0u || w_cnt == 0u) return true;
    if (need_dist) {
        dist_vals.assign(static_cast<size_t>(n_win), 0LL);
        dist_valids.assign(static_cast<size_t>(n_win), 0u);
    }

    const bool m0_all_valid = need_m0 ? GpuStrGroupTableColAllValid(ctx, dt, m0_si) : true;
    const bool m1_all_valid = need_m1 ? GpuStrGroupTableColAllValid(ctx, dt, m1_si) : true;
    const bool dist_all_valid = need_dist ? GpuStrGroupTableColAllValid(ctx, dt, dist_si) : true;
    const size_t nw = pool.nw;

    struct WorkerMins {
        std::vector<uint8_t> m0_valid;
        std::vector<string> m0_val;
        std::vector<uint8_t> m1_valid;
        std::vector<string> m1_val;
    };
    std::vector<WorkerMins> wmins(nw);
    for (size_t t = 0u; t < nw; ++t) {
        if (need_m0) {
            wmins[t].m0_valid.assign(w_cnt, 0u);
            wmins[t].m0_val.resize(w_cnt);
        }
        if (need_m1) {
            wmins[t].m1_valid.assign(w_cnt, 0u);
            wmins[t].m1_val.resize(w_cnt);
        }
    }

    std::atomic<size_t> next_w(0u);
    std::atomic<bool> failed(false);
    pool.Run([&](size_t tid) {
        try {
            WorkerMins &wm = wmins[tid];
            TableScanState scan_m0, scan_m1, scan_d;
            if (need_m0) {
                vector<StorageIndex> one(1u, m0_si);
                scan_m0.Initialize(one, ctx, nullptr);
            }
            if (need_m1) {
                vector<StorageIndex> one(1u, m1_si);
                scan_m1.Initialize(one, ctx, nullptr);
            }
            if (need_dist) {
                vector<StorageIndex> one(1u, dist_si);
                scan_d.Initialize(one, ctx, nullptr);
            }
            DataChunk fb_str_chunk, fb_d_chunk;
            bool fb_str_ready = false, fb_d_ready = false;
            ColumnFetchState fb_state_m0, fb_state_m1, fb_state_d;
            std::vector<uint32_t> fsst_lens;
            std::vector<uint8_t> decode_buf;

            for (;;) {
                if (failed.load(std::memory_order_relaxed)) return;
                const size_t wi = next_w.fetch_add(1u, std::memory_order_relaxed);
                if (wi >= win_rg_work.size()) return;
                const GpuStrGroupLateRgWork &item = win_rg_work[wi];
                RowGroup *rg = coll.GetRowGroup(static_cast<int64_t>(item.rg_idx));
                const uint32_t base_idx = item.rid_begin;
                const size_t cnt = static_cast<size_t>(item.rid_end - item.rid_begin);

                if (need_m0) {
                    auto on_m0 = [&](size_t k, bool is_null, const char *ptr, uint32_t len) {
                        if (is_null) return;
                        const uint32_t wg = win_refs[base_idx + k].win_grp;
                        if (wm.m0_valid[wg] == 0u ||
                            GpuStrGroupBytesLess(ptr, len, wm.m0_val[wg].data(),
                                                 wm.m0_val[wg].size())) {
                            wm.m0_valid[wg] = 1u;
                            if (len > 0u && ptr) {
                                wm.m0_val[wg].assign(ptr, len);
                            } else {
                                wm.m0_val[wg].clear();
                            }
                        }
                    };
                    if (!GpuStrGroupVisitRgVarcharRows(ctx, coll, rg, tx, m0_si, m0_all_valid,
                                                       win_rids + base_idx, cnt, scan_m0,
                                                       fb_str_chunk, fb_str_ready, fb_state_m0,
                                                       fsst_lens, decode_buf, on_m0)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                }
                if (need_m1) {
                    auto on_m1 = [&](size_t k, bool is_null, const char *ptr, uint32_t len) {
                        if (is_null) return;
                        const uint32_t wg = win_refs[base_idx + k].win_grp;
                        if (wm.m1_valid[wg] == 0u ||
                            GpuStrGroupBytesLess(ptr, len, wm.m1_val[wg].data(),
                                                 wm.m1_val[wg].size())) {
                            wm.m1_valid[wg] = 1u;
                            if (len > 0u && ptr) {
                                wm.m1_val[wg].assign(ptr, len);
                            } else {
                                wm.m1_val[wg].clear();
                            }
                        }
                    };
                    if (!GpuStrGroupVisitRgVarcharRows(ctx, coll, rg, tx, m1_si, m1_all_valid,
                                                       win_rids + base_idx, cnt, scan_m1,
                                                       fb_str_chunk, fb_str_ready, fb_state_m1,
                                                       fsst_lens, decode_buf, on_m1)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                }
                if (need_dist) {
                    if (!GpuStrGroupFetchRgFixedRows(ctx, coll, rg, tx, dist_si, dist_type,
                                                     dist_all_valid, win_rids + base_idx, cnt,
                                                     scan_d, fb_d_chunk, fb_d_ready, fb_state_d,
                                                     dist_vals.data() + base_idx,
                                                     dist_valids.data() + base_idx)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    }, true);
    if (failed.load(std::memory_order_acquire)) return false;

    for (size_t t = 0u; t < nw; ++t) {
        const WorkerMins &wm = wmins[t];
        if (need_m0) {
            for (size_t w = 0u; w < w_cnt; ++w) {
                if (wm.m0_valid[w] == 0u) continue;
                if (emitted[w].min0_null ||
                    GpuStrGroupBytesLess(wm.m0_val[w].data(), wm.m0_val[w].size(),
                                         emitted[w].min0.data(), emitted[w].min0.size())) {
                    emitted[w].min0_null = false;
                    emitted[w].min0 = wm.m0_val[w];
                }
            }
        }
        if (need_m1) {
            for (size_t w = 0u; w < w_cnt; ++w) {
                if (wm.m1_valid[w] == 0u) continue;
                if (emitted[w].min1_null ||
                    GpuStrGroupBytesLess(wm.m1_val[w].data(), wm.m1_val[w].size(),
                                         emitted[w].min1.data(), emitted[w].min1.size())) {
                    emitted[w].min1_null = false;
                    emitted[w].min1 = wm.m1_val[w];
                }
            }
        }
    }
    return true;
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

    const uint64_t th = TqexGpuTableHash(dt);
    const StorageIndex key_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[key_col]);
    const StorageIndex l1_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[sf_like1->input_index]);
    StorageIndex l2_si, m0_si, m1_si, dist_si;
    if (sf_like2) l2_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[sf_like2->input_index]);
    if (num_min >= 1) m0_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[min_col[0]]);
    if (num_min >= 2) m1_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[min_col[1]]);
    if (dist_idx != DConstants::INVALID_INDEX) {
        dist_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[dist_col]);
    }

    const uint32_t key_cidx = static_cast<uint32_t>(key_si.GetPrimaryIndex());
    const uint32_t l1_cidx = static_cast<uint32_t>(l1_si.GetPrimaryIndex());
    const uint32_t l2_cidx =
        sf_like2 ? static_cast<uint32_t>(l2_si.GetPrimaryIndex()) : tqex_gpu_store::kNoCol;
    const uint32_t m0_cidx =
        (num_min >= 1) ? static_cast<uint32_t>(m0_si.GetPrimaryIndex()) : tqex_gpu_store::kNoCol;
    const uint32_t m1_cidx =
        (num_min >= 2) ? static_cast<uint32_t>(m1_si.GetPrimaryIndex()) : tqex_gpu_store::kNoCol;
    const uint32_t dist_cidx = (dist_idx != DConstants::INVALID_INDEX)
                                   ? static_cast<uint32_t>(dist_si.GetPrimaryIndex())
                                   : tqex_gpu_store::kNoCol;

    tqex_gpu_store::ResContainsGroupSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.table_hash = th;
    spec.row_count = total_rows;
    spec.key_str_col_idx = key_cidx;
    spec.filter_key_nonempty = sf_key ? 1 : 0;
    spec.like1_col_idx = l1_cidx;
    spec.like1_lit = sf_like1->literal.data();
    spec.like1_len = static_cast<uint32_t>(sf_like1->literal.size());
    spec.like1_negate = sf_like1->negate ? 1 : 0;
    spec.like2_col_idx = l2_cidx;
    spec.like2_lit = sf_like2 ? sf_like2->literal.data() : nullptr;
    spec.like2_len = sf_like2 ? static_cast<uint32_t>(sf_like2->literal.size()) : 0u;
    spec.like2_negate = (sf_like2 && sf_like2->negate) ? 1 : 0;
    spec.min0_str_col_idx = m0_cidx;
    spec.min1_str_col_idx = m1_cidx;
    spec.distinct_col_idx = dist_cidx;
    spec.window = static_cast<uint32_t>(p.grouped_limit + p.grouped_offset);

    const bool trace_en = (std::getenv("TQEX_RES_STRING_GROUPED_TRACE") != nullptr);
    const auto ts_now = []() { return std::chrono::steady_clock::now(); };
    const auto ts_ms = [](const std::chrono::steady_clock::time_point &a,
                          const std::chrono::steady_clock::time_point &b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t_start = trace_en ? ts_now() : std::chrono::steady_clock::time_point();

    const bool primary_already_resident =
        GpuStrGroupIsFullStrResident(store, th, total_rows, key_cidx) &&
        GpuStrGroupIsFullStrResident(store, th, total_rows, l1_cidx);
    bool all_full_resident =
        primary_already_resident &&
        (!sf_like2 || GpuStrGroupIsFullStrResident(store, th, total_rows, l2_cidx)) &&
        (num_min < 1 || GpuStrGroupIsFullStrResident(store, th, total_rows, m0_cidx)) &&
        (num_min < 2 || GpuStrGroupIsFullStrResident(store, th, total_rows, m1_cidx)) &&
        (dist_idx == DConstants::INVALID_INDEX ||
         GpuStrGroupIsFullFixedResident(store, th, total_rows, dist_cidx));

    // Stage 1: Zero-pin RowGroup ZoneMap / StringStats pruning before Cold uploads.
    // When primary predicate columns are already resident in VRAM, skip the 800-RG StringStats
    // scan and only bind RowGroupCollectionView (O(1)) for direct late-materialization bucketing.
    tqex::RowGroupCollectionView rg_view;
    tqex::RowGroupPruneResult pr;
    bool rg_view_ok = false;
    bool pruned_ok = false;
    {
        std::vector<StorageIndex> empty_cols;
        rg_view_ok = rg_view.Init(ctx.client, dt, empty_cols);
        if (rg_view_ok && !primary_already_resident) {
            vector<StorageIndex> scan_storage_cols;
            scan_storage_cols.reserve(scan.column_ids.size());
            for (idx_t ci = 0; ci < scan.column_ids.size(); ++ci) {
                if (scan.column_ids[ci].IsVirtualColumn()) {
                    scan_storage_cols.push_back(StorageIndex());
                } else {
                    scan_storage_cols.push_back(ResolveLateFetchStorageIndex(dt, scan.column_ids[ci]));
                }
            }
            pruned_ok = tqex::RowGroupPruner::PruneRowGroupsFromTableFilters(
                *rg_view.Collection(), scan.table_filters.get(), scan_storage_cols,
                scan.output_types, pr);
        }
    }
    if (pruned_ok) {
        uint32_t total_pruned = pr.pruned_rgs;
        if (sf_key && !pr.surviving.empty()) {
            uint32_t ep = 0u;
            GpuStrGroupPruneByStringStats(*rg_view.Collection(), key_si.GetPrimaryIndex(),
                                          true, 0u, false, pr.surviving, pr.surviving_rows, ep);
            total_pruned += ep;
        }
        if (!pr.surviving.empty()) {
            uint32_t ep = 0u;
            const uint32_t l1_min =
                (sf_like1->negate == 0) ? static_cast<uint32_t>(sf_like1->literal.size()) : 0u;
            GpuStrGroupPruneByStringStats(*rg_view.Collection(), l1_si.GetPrimaryIndex(),
                                          false, l1_min, sf_like1->negate != 0, pr.surviving,
                                          pr.surviving_rows, ep);
            total_pruned += ep;
        }
        if (sf_like2 && !pr.surviving.empty()) {
            uint32_t ep = 0u;
            const uint32_t l2_min =
                (sf_like2->negate == 0) ? static_cast<uint32_t>(sf_like2->literal.size()) : 0u;
            GpuStrGroupPruneByStringStats(*rg_view.Collection(), l2_si.GetPrimaryIndex(),
                                          false, l2_min, sf_like2->negate != 0, pr.surviving,
                                          pr.surviving_rows, ep);
            total_pruned += ep;
        }
        pr.pruned_rgs = total_pruned;
        if (total_pruned > 0u) {
            tqex::AddStorageRgPruned(static_cast<int64_t>(total_pruned));
        }
        if (pr.surviving.empty()) {
            out.SetCardinality(0);
            return true;
        }
    }

    p.aggregate_backend.Wait();

    std::vector<GpuStrGroupContainsRow> emitted;
    bool executed = false;

    auto run_sparse_contains = [&](const std::vector<tqex::RowGroupInfo> &target_rgs) -> bool {
        if (!pruned_ok || target_rgs.empty() || !store->res_sparse_contains_grouped) {
            return false;
        }
        RowGroupCollection &coll = *rg_view.Collection();
        std::unordered_set<uint32_t> loaded_str;
        bool uploaded_any_sparse = false;

        auto ensure_ss = [&](StorageIndex si, uint32_t cidx) -> bool {
            if (!loaded_str.insert(cidx).second) return true;
            if (GpuStrGroupIsFullStrResident(store, th, total_rows, cidx)) return true;
            if (!EnsureGpuSparseRgVarchar(ctx.client, coll, th, total_rows, si, target_rgs, store)) {
                return false;
            }
            uploaded_any_sparse = true;
            return true;
        };

        if (!ensure_ss(key_si, key_cidx)) return false;
        if (!ensure_ss(l1_si, l1_cidx)) return false;
        if (sf_like2 && !ensure_ss(l2_si, l2_cidx)) return false;
        if (num_min >= 1 && !ensure_ss(m0_si, m0_cidx)) return false;
        if (num_min >= 2 && !ensure_ss(m1_si, m1_cidx)) return false;
        if (dist_idx != DConstants::INVALID_INDEX &&
            !GpuStrGroupIsFullFixedResident(store, th, total_rows, dist_cidx)) {
            if (!EnsureGpuSparseRgFixed(ctx.client, coll, th, total_rows, dist_si, dist_type,
                                        target_rgs, store)) {
                return false;
            }
            uploaded_any_sparse = true;
        }
        if (!uploaded_any_sparse) {
            if (!EnsureGpuSparseRgVarchar(ctx.client, coll, th, total_rows, key_si, target_rgs,
                                          store)) {
                return false;
            }
        }

        std::vector<uint32_t> rg_ids;
        rg_ids.reserve(target_rgs.size());
        for (size_t i = 0; i < target_rgs.size(); ++i) {
            rg_ids.push_back(target_rgs[i].rg_idx);
        }
        emitted.clear();
        return store->res_sparse_contains_grouped(
                   &spec, rg_ids.data(), static_cast<uint32_t>(rg_ids.size()),
                   GpuStrGroupContainsEmitCb, &emitted) == 0;
    };

    // Stage 2: If Stage 1 already pruned RowGroups meaningfully, execute sparse-RG directly.
    if (!all_full_resident && pruned_ok && pr.pruned_rgs > 0u &&
        (pr.surviving_rows * 2ULL <= pr.total_rows || pr.surviving.size() <= 16u)) {
        executed = run_sparse_contains(pr.surviving);
    }

    bool late_mat_used = false;
    bool emitted_already_sliced = false;
    uint32_t late_mat_probe_got = 0u;
    double ms_stage1 = 0.0, ms_ensure = 0.0, ms_gpu_probe = 0.0, ms_l2 = 0.0, ms_group = 0.0,
           ms_m0 = 0.0, ms_m1 = 0.0, ms_dist = 0.0;
    uint32_t n_win_trace = 0u;
    if (trace_en) ms_stage1 = ts_ms(t_start, ts_now());

    // Stage 3: Strict cost-ordered predicate-first chaining + 3-phase selective late materialization:
    //   1) Load key_si (for key <> '') and l1_si (positive LIKE) concurrently as
    //      COL_VARCHAR_NATIVE_COMP via EnsureGpuVarcharNativeCompColumns.
    //   2) When extra payload/secondary-predicate columns (l2, min0, min1, distinct) are NOT yet
    //      resident in VRAM, run the unordered GPU row-ID collector (res_filtered_topn with
    //      num_order_keys = 0) over (key <> '' AND like1) while emitting key strings straight from
    //      VRAM. If <= 65536 rows match:
    //        - Phase 2: fetch ONLY l2_si (if present & distinct from key) in parallel via
    //          segment-batched Dict/FSST/Uncompressed readers and apply sf_like2;
    //        - Phase 3: group by key, pick ONLY the Top-(offset+limit) winning groups, and fetch
    //          unloaded MIN / COUNT(DISTINCT) columns strictly for those winning groups' rows!
    //   3) Otherwise (all columns resident or > 65536 rows matched), execute full-VRAM
    //      res_contains_grouped_agg.
    if (!executed) {
        std::vector<StorageIndex> primary_str_cols;
        primary_str_cols.push_back(key_si);
        if (l1_cidx != key_cidx) {
            primary_str_cols.push_back(l1_si);
        }
        const auto t_ens0 = trace_en ? ts_now() : std::chrono::steady_clock::time_point();
        if (!EnsureGpuVarcharNativeCompColumns(ctx.client, dt, th, total_rows, primary_str_cols,
                                               store)) {
            return false;
        }
        if (trace_en) ms_ensure = ts_ms(t_ens0, ts_now());

        const bool has_unloaded_extra =
            (sf_like2 && l2_cidx != key_cidx && l2_cidx != l1_cidx &&
             !GpuStrGroupIsFullStrResident(store, th, total_rows, l2_cidx)) ||
            (num_min >= 1 && m0_cidx != key_cidx && m0_cidx != l1_cidx &&
             !GpuStrGroupIsFullStrResident(store, th, total_rows, m0_cidx)) ||
            (num_min >= 2 && m1_cidx != key_cidx && m1_cidx != l1_cidx &&
             !GpuStrGroupIsFullStrResident(store, th, total_rows, m1_cidx)) ||
            (dist_idx != DConstants::INVALID_INDEX &&
             !GpuStrGroupIsFullFixedResident(store, th, total_rows, dist_cidx));

        static const uint32_t kProbeWindow = 65536u;
        const bool skip_probe_negated_only =
            (sf_like1->negate != 0 && !sf_key && total_rows > static_cast<uint64_t>(kProbeWindow));

        if (has_unloaded_extra && !skip_probe_negated_only && store->res_filtered_topn != nullptr) {
            const tqex_gpu_store::ColKey k_key = {th, total_rows, key_cidx, 0u};
            const tqex_gpu_store::ColKey l1_key = {th, total_rows, l1_cidx, 0u};
            const int32_t k_layout = store->has_col(k_key);
            const int32_t l1_layout = store->has_col(l1_key);
            const bool primary_supported =
                (k_layout == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP ||
                 k_layout == tqex_gpu_store::COL_VARCHAR_DICT ||
                 k_layout == tqex_gpu_store::COL_VARCHAR_FLAT ||
                 k_layout == tqex_gpu_store::COL_VARCHAR_COMP) &&
                (l1_layout == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP ||
                 l1_layout == tqex_gpu_store::COL_VARCHAR_DICT ||
                 l1_layout == tqex_gpu_store::COL_VARCHAR_FLAT ||
                 l1_layout == tqex_gpu_store::COL_VARCHAR_COMP);
            if (primary_supported) {
                tqex_gpu_store::ResFilteredTopNSpec pspec;
                std::memset(&pspec, 0, sizeof(pspec));
                pspec.table_hash = th;
                pspec.row_count = total_rows;
                pspec.like_col_idx = l1_cidx;
                pspec.like_lit = sf_like1->literal.data();
                pspec.like_len = static_cast<uint32_t>(sf_like1->literal.size());
                pspec.like_negate = sf_like1->negate ? 1 : 0;
                pspec.nonempty_str_col_idx = sf_key ? key_cidx : tqex_gpu_store::kNoCol;
                pspec.num_preds = 0u;
                pspec.num_order_keys = 0u;
                pspec.window = kProbeWindow;

                const bool can_emit_key_gpu =
                    (k_layout == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP ||
                     k_layout == tqex_gpu_store::COL_VARCHAR_DICT);
                // Overlap scoped worker pool thread startup with the GPU filter kernel!
                const size_t hw = static_cast<size_t>(
                    std::max<idx_t>(1, TaskScheduler::GetScheduler(ctx.client).NumberOfThreads()));
                const size_t pool_nw =
                    (total_rows >= static_cast<uint64_t>(dt.GetStorage().GetRowGroupSize()) * 8ULL &&
                     hw > 1u)
                        ? std::min<size_t>(hw, 16u)
                        : 1u;
                GpuStrGroupScopedPool pool(pool_nw);

                std::unique_ptr<uint32_t[]> probe_rids(new uint32_t[kProbeWindow]);
                GpuStrGroupFlatStrPool key_pool;
                if (can_emit_key_gpu) {
                    key_pool.Reserve(8192u, 262144u);
                }
                uint32_t probe_got = 0u;
                const auto t_p0 = trace_en ? ts_now() : std::chrono::steady_clock::time_point();
                const int prc = store->res_filtered_topn(
                    &pspec, probe_rids.get(), &probe_got,
                    can_emit_key_gpu ? key_cidx : tqex_gpu_store::kNoCol,
                    can_emit_key_gpu ? GpuStrGroupLateEmitKeyCb : nullptr,
                    can_emit_key_gpu ? static_cast<void *>(&key_pool) : nullptr);
                if (trace_en) ms_gpu_probe = ts_ms(t_p0, ts_now());
                if (prc == 0 && probe_got == 0u) {
                    if (pruned_ok) {
                        tqex::AddStorageRgPruned(static_cast<int64_t>(pr.surviving.size()));
                    } else if (rg_view_ok && rg_view.Collection()) {
                        int64_t nrg = 0;
                        RowGroupCollection &coll = *rg_view.Collection();
                        while (coll.GetRowGroup(nrg) != nullptr) ++nrg;
                        if (nrg > 0) tqex::AddStorageRgPruned(nrg);
                    }
                    out.SetCardinality(0);
                    return true;
                }
                if (prc == 0 && probe_got <= kProbeWindow) {
                    const char *l2_pat =
                        sf_like2 ? reinterpret_cast<const char *>(sf_like2->literal.data())
                                 : nullptr;
                    const size_t l2_plen = sf_like2 ? sf_like2->literal.size() : 0u;
                    const bool l2_neg = (sf_like2 && sf_like2->negate != 0);

                    auto &tx = DuckTransaction::Get(ctx.client, dt.catalog);
                    bool late_ok = false;

                    if (rg_view_ok && rg_view.Collection()) {
                        RowGroupCollection &coll = *rg_view.Collection();
                        std::vector<GpuStrGroupRgSpan> rg_spans;
                        if (pruned_ok && !pr.surviving.empty()) {
                            rg_spans.reserve(pr.surviving.size());
                            for (size_t i = 0; i < pr.surviving.size(); ++i) {
                                GpuStrGroupRgSpan sp;
                                sp.rg_idx = pr.surviving[i].rg_idx;
                                sp.row_start = pr.surviving[i].row_start;
                                sp.row_count = pr.surviving[i].row_count;
                                rg_spans.push_back(sp);
                            }
                        } else {
                            for (int64_t gi = 0;; ++gi) {
                                RowGroup *rg = coll.GetRowGroup(gi);
                                if (!rg) break;
                                GpuStrGroupRgSpan sp;
                                sp.rg_idx = static_cast<uint32_t>(gi);
                                sp.row_start = static_cast<uint64_t>(rg->start);
                                sp.row_count = static_cast<uint32_t>(rg->count);
                                rg_spans.push_back(sp);
                            }
                        }

                        std::vector<GpuStrGroupLateRgWork> rg_work;
                        if (!rg_spans.empty() &&
                            GpuStrGroupBuildRgBucketsFromSpans(rg_spans, probe_rids.get(),
                                                               probe_got, rg_work)) {
                            const size_t newly_pruned =
                                (rg_spans.size() > rg_work.size())
                                    ? (rg_spans.size() - rg_work.size())
                                    : 0u;
                            if (newly_pruned > 0u) {
                                tqex::AddStorageRgPruned(static_cast<int64_t>(newly_pruned));
                            }

                            late_ok = true;
                            std::vector<std::vector<char>> key_fallback_bufs;
                            std::vector<GpuStrGroupArenaSpan> key_fallback_spans;
                            const bool use_key_pool =
                                (key_pool.Size() == static_cast<size_t>(probe_got));
                            if (!use_key_pool) {
                                late_ok = GpuStrGroupParallelFetchVarcharArena(
                                    ctx.client, dt, coll, tx, pool, rg_work, key_si,
                                    probe_rids.get(), probe_got, false, nullptr, 0u, false, true,
                                    key_fallback_bufs, key_fallback_spans);
                            }

                            auto get_key_slice = [&](uint32_t pidx) -> GpuStrGroupSliceKey {
                                GpuStrGroupSliceKey sk;
                                if (use_key_pool) {
                                    sk.is_null = key_pool.nulls[pidx];
                                    sk.len = key_pool.lens[pidx];
                                    sk.ptr = (!sk.is_null && sk.len > 0u)
                                                 ? (key_pool.bytes.data() + key_pool.offs[pidx])
                                                 : nullptr;
                                } else {
                                    const GpuStrGroupArenaSpan &as = key_fallback_spans[pidx];
                                    sk.is_null = as.is_null;
                                    sk.len = as.len;
                                    sk.ptr = (!sk.is_null && sk.len > 0u)
                                                 ? (key_fallback_bufs[as.worker_id].data() + as.off)
                                                 : nullptr;
                                }
                                return sk;
                            };

                            // Phase 2: evaluate sf_like2 inside worker threads (zero per-row mallocs!)
                            const auto t_l20 =
                                trace_en ? ts_now() : std::chrono::steady_clock::time_point();
                            std::vector<std::vector<char>> l2_worker_bufs;
                            std::vector<GpuStrGroupArenaSpan> l2_spans;
                            const bool l2_aliased_to_min =
                                sf_like2 && ((num_min >= 1 && m0_cidx == l2_cidx) ||
                                             (num_min >= 2 && m1_cidx == l2_cidx));
                            std::vector<uint32_t> surv_indices;
                            if (late_ok) {
                                if (sf_like2) {
                                    if (l2_cidx == key_cidx) {
                                        surv_indices.reserve(static_cast<size_t>(probe_got));
                                        for (uint32_t i = 0u; i < probe_got; ++i) {
                                            const GpuStrGroupSliceKey kv = get_key_slice(i);
                                            if (kv.is_null) continue;
                                            const bool hit = GpuStrGroupContainsBytes(
                                                kv.ptr, kv.len, l2_pat, l2_plen);
                                            if (l2_neg ? hit : !hit) continue;
                                            surv_indices.push_back(i);
                                        }
                                    } else {
                                        late_ok = GpuStrGroupParallelFetchVarcharArena(
                                            ctx.client, dt, coll, tx, pool, rg_work, l2_si,
                                            probe_rids.get(), probe_got, true, l2_pat, l2_plen,
                                            l2_neg, l2_aliased_to_min, l2_worker_bufs, l2_spans);
                                        if (late_ok) {
                                            surv_indices.reserve(static_cast<size_t>(probe_got));
                                            for (uint32_t i = 0u; i < probe_got; ++i) {
                                                if (l2_spans[i].passed != 0u) {
                                                    surv_indices.push_back(i);
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    surv_indices.resize(static_cast<size_t>(probe_got));
                                    for (uint32_t i = 0u; i < probe_got; ++i) surv_indices[i] = i;
                                }
                            }

                            // Phase 3: Zero-copy slice grouping + intrusive row chains + single fused
                            // parallel payload pass for winning Top-[offset..offset+limit) groups!
                            if (trace_en) ms_l2 = ts_ms(t_l20, ts_now());
                            const auto t_g0 =
                                trace_en ? ts_now() : std::chrono::steady_clock::time_point();
                            if (late_ok) {
                                // Flat open-addressing hash table (1 allocation, zero per-key heap nodes!)
                                size_t ht_cap = 256u;
                                const size_t ht_min = surv_indices.size() * 2u + 32u;
                                while (ht_cap < ht_min) ht_cap <<= 1u;
                                const size_t ht_mask = ht_cap - 1u;
                                std::vector<uint32_t> ht_slot(ht_cap, UINT32_MAX);
                                std::vector<uint64_t> ht_hash(ht_cap, 0ULL);
                                std::vector<GpuStrGroupSliceGroupEntry> grp_list;
                                std::vector<int32_t> row_next(static_cast<size_t>(probe_got), -1);
                                grp_list.reserve(std::min<size_t>(surv_indices.size(), 4096u));
                                GpuStrGroupSliceKeyHash hasher;

                                for (size_t si = 0; si < surv_indices.size(); ++si) {
                                    const uint32_t pidx = surv_indices[si];
                                    const GpuStrGroupSliceKey gk = get_key_slice(pidx);
                                    const uint64_t kh = static_cast<uint64_t>(hasher(gk));
                                    size_t slot = static_cast<size_t>(kh) & ht_mask;
                                    for (;;) {
                                        const uint32_t gi = ht_slot[slot];
                                        if (gi == UINT32_MAX) {
                                            const uint32_t ngi =
                                                static_cast<uint32_t>(grp_list.size());
                                            ht_slot[slot] = ngi;
                                            ht_hash[slot] = kh;
                                            GpuStrGroupSliceGroupEntry ent;
                                            ent.key = gk;
                                            ent.head = static_cast<int32_t>(pidx);
                                            ent.count = 1u;
                                            grp_list.push_back(ent);
                                            break;
                                        }
                                        if (ht_hash[slot] == kh && grp_list[gi].key == gk) {
                                            GpuStrGroupSliceGroupEntry &ent = grp_list[gi];
                                            row_next[pidx] = ent.head;
                                            ent.head = static_cast<int32_t>(pidx);
                                            ++ent.count;
                                            break;
                                        }
                                        slot = (slot + 1u) & ht_mask;
                                    }
                                }

                                const size_t w_begin = std::min<size_t>(
                                    static_cast<size_t>(p.grouped_offset), grp_list.size());
                                const size_t w_end = std::min<size_t>(
                                    w_begin + static_cast<size_t>(p.grouped_limit),
                                    grp_list.size());
                                const size_t w_cnt = w_end - w_begin;

                                if (w_end < grp_list.size()) {
                                    std::partial_sort(grp_list.begin(),
                                                      grp_list.begin() + static_cast<ptrdiff_t>(w_end),
                                                      grp_list.end(),
                                                      GpuStrGroupSliceGroupEntryLess());
                                } else {
                                    std::sort(grp_list.begin(), grp_list.end(),
                                              GpuStrGroupSliceGroupEntryLess());
                                }

                                emitted.clear();
                                emitted.resize(w_cnt);
                                for (size_t w = 0u; w < w_cnt; ++w) {
                                    const GpuStrGroupSliceGroupEntry &ge = grp_list[w_begin + w];
                                    emitted[w].key_null = (ge.key.is_null != 0u);
                                    if (!emitted[w].key_null && ge.key.len > 0u && ge.key.ptr) {
                                        emitted[w].key.assign(ge.key.ptr, ge.key.len);
                                    }
                                    emitted[w].min0_null = true;
                                    emitted[w].min1_null = true;
                                    emitted[w].count = static_cast<uint64_t>(ge.count);
                                    emitted[w].distinct_cnt = 0ULL;
                                }

                                auto fold_min_from_key = [&](bool is_m1) {
                                    for (size_t w = 0u; w < w_cnt; ++w) {
                                        bool &is_null = is_m1 ? emitted[w].min1_null
                                                              : emitted[w].min0_null;
                                        string &dst = is_m1 ? emitted[w].min1 : emitted[w].min0;
                                        const GpuStrGroupSliceKey &kv = grp_list[w_begin + w].key;
                                        if (!kv.is_null) {
                                            is_null = false;
                                            if (kv.len > 0u && kv.ptr) {
                                                dst.assign(kv.ptr, kv.len);
                                            } else {
                                                dst.clear();
                                            }
                                        }
                                    }
                                };
                                auto fold_min_from_l2 = [&](bool is_m1) {
                                    for (size_t w = 0u; w < w_cnt; ++w) {
                                        bool &is_null = is_m1 ? emitted[w].min1_null
                                                              : emitted[w].min0_null;
                                        string &dst = is_m1 ? emitted[w].min1 : emitted[w].min0;
                                        const char *best_p = nullptr;
                                        uint32_t best_l = 0u;
                                        bool has_best = false;
                                        for (int32_t cur = grp_list[w_begin + w].head; cur >= 0;
                                             cur = row_next[static_cast<size_t>(cur)]) {
                                            const GpuStrGroupArenaSpan &sp =
                                                l2_spans[static_cast<size_t>(cur)];
                                            if (sp.is_null != 0u) continue;
                                            const char *pstr =
                                                (sp.len > 0u)
                                                    ? (l2_worker_bufs[sp.worker_id].data() + sp.off)
                                                    : nullptr;
                                            if (!has_best ||
                                                GpuStrGroupBytesLess(pstr, sp.len, best_p, best_l)) {
                                                has_best = true;
                                                best_p = pstr;
                                                best_l = sp.len;
                                            }
                                        }
                                        if (has_best) {
                                            is_null = false;
                                            if (best_l > 0u && best_p) {
                                                dst.assign(best_p, best_l);
                                            } else {
                                                dst.clear();
                                            }
                                        }
                                    }
                                };

                                bool need_m0_fetch = false;
                                if (num_min >= 1 && w_cnt > 0u) {
                                    if (m0_cidx == key_cidx) {
                                        fold_min_from_key(false);
                                    } else if (sf_like2 && m0_cidx == l2_cidx) {
                                        fold_min_from_l2(false);
                                    } else {
                                        need_m0_fetch = true;
                                    }
                                }
                                bool need_m1_fetch = false;
                                if (num_min >= 2 && w_cnt > 0u) {
                                    if (m1_cidx == key_cidx) {
                                        fold_min_from_key(true);
                                    } else if (sf_like2 && m1_cidx == l2_cidx) {
                                        fold_min_from_l2(true);
                                    } else {
                                        need_m1_fetch = true;
                                    }
                                }
                                const bool need_dist_fetch =
                                    (dist_idx != DConstants::INVALID_INDEX && w_cnt > 0u);
                                if (trace_en) ms_group = ts_ms(t_g0, ts_now());

                                if (need_m0_fetch || need_m1_fetch || need_dist_fetch) {
                                    std::vector<GpuStrGroupWinRowRef> win_refs;
                                    size_t total_win_rows = 0u;
                                    for (size_t w = 0u; w < w_cnt; ++w) {
                                        total_win_rows +=
                                            static_cast<size_t>(grp_list[w_begin + w].count);
                                    }
                                    win_refs.reserve(total_win_rows);
                                    for (size_t w = 0u; w < w_cnt; ++w) {
                                        for (int32_t cur = grp_list[w_begin + w].head; cur >= 0;
                                             cur = row_next[static_cast<size_t>(cur)]) {
                                            GpuStrGroupWinRowRef wr;
                                            wr.row_id = probe_rids[static_cast<size_t>(cur)];
                                            wr.win_grp = static_cast<uint32_t>(w);
                                            win_refs.push_back(wr);
                                        }
                                    }
                                    std::sort(win_refs.begin(), win_refs.end());
                                    const uint32_t n_win = static_cast<uint32_t>(win_refs.size());
                                    n_win_trace = n_win;
                                    std::vector<uint32_t> win_rids(n_win);
                                    for (uint32_t i = 0u; i < n_win; ++i) {
                                        win_rids[i] = win_refs[i].row_id;
                                    }
                                    std::vector<GpuStrGroupLateRgWork> win_rg_work;
                                    late_ok = GpuStrGroupBuildRgBucketsFromSpans(
                                        rg_spans, win_rids.data(), n_win, win_rg_work);

                                    const bool m1_alias_m0 =
                                        (need_m0_fetch && need_m1_fetch && m1_cidx == m0_cidx);
                                    std::vector<int64_t> d_vals;
                                    std::vector<uint8_t> d_valids;
                                    const auto t_p30 =
                                        trace_en ? ts_now() : std::chrono::steady_clock::time_point();
                                    if (late_ok) {
                                        late_ok = GpuStrGroupParallelFetchWinningPayloads(
                                            ctx.client, dt, coll, tx, pool, win_rg_work,
                                            win_rids.data(), win_refs.data(), n_win, w_cnt,
                                            need_m0_fetch, m0_si, need_m1_fetch && !m1_alias_m0,
                                            m1_si, need_dist_fetch, dist_si, dist_type, emitted,
                                            d_vals, d_valids);
                                    }
                                    if (late_ok && m1_alias_m0) {
                                        for (size_t w = 0u; w < w_cnt; ++w) {
                                            emitted[w].min1_null = emitted[w].min0_null;
                                            emitted[w].min1 = emitted[w].min0;
                                        }
                                    }
                                    if (late_ok && need_dist_fetch) {
                                        std::vector<std::vector<int64_t>> gvals(w_cnt);
                                        for (size_t w = 0u; w < w_cnt; ++w) {
                                            gvals[w].reserve(
                                                static_cast<size_t>(emitted[w].count));
                                        }
                                        for (uint32_t i = 0u; i < n_win; ++i) {
                                            if (d_valids[i] != 0u) {
                                                gvals[win_refs[i].win_grp].push_back(d_vals[i]);
                                            }
                                        }
                                        for (size_t w = 0u; w < w_cnt; ++w) {
                                            std::vector<int64_t> &gv = gvals[w];
                                            std::sort(gv.begin(), gv.end());
                                            emitted[w].distinct_cnt = static_cast<uint64_t>(
                                                std::unique(gv.begin(), gv.end()) - gv.begin());
                                        }
                                    }
                                    if (trace_en) ms_dist = ts_ms(t_p30, ts_now());
                                }

                                if (late_ok) {
                                    executed = true;
                                    emitted_already_sliced = true;
                                    late_mat_used = true;
                                    late_mat_probe_got = probe_got;
                                }
                            }
                        }
                    }

                    if (!late_ok) {
                        // Clean generic fallback via dt.GetStorage().Fetch when RG metadata unavailable.
                        typedef std::unordered_map<GpuStrGroupLateMatKey, GpuStrGroupLateMatAcc,
                                                   GpuStrGroupLateMatKeyHash>
                            LateGroupMap;
                        LateGroupMap merged_groups;
                        vector<StorageIndex> fetch_col_ids;
                        vector<LogicalType> fetch_types;
                        std::unordered_map<uint32_t, idx_t> cidx_to_slot;
                        auto add_fetch_col = [&](const StorageIndex &si,
                                                 const LogicalType &lt) -> idx_t {
                            const uint32_t cidx = static_cast<uint32_t>(si.GetPrimaryIndex());
                            std::unordered_map<uint32_t, idx_t>::const_iterator it =
                                cidx_to_slot.find(cidx);
                            if (it != cidx_to_slot.end()) {
                                return it->second;
                            }
                            const idx_t slot = static_cast<idx_t>(fetch_col_ids.size());
                            fetch_col_ids.push_back(si);
                            fetch_types.push_back(lt);
                            cidx_to_slot[cidx] = slot;
                            return slot;
                        };
                        const idx_t key_slot = add_fetch_col(key_si, LogicalType::VARCHAR);
                        const idx_t l2_slot =
                            sf_like2 ? add_fetch_col(l2_si, LogicalType::VARCHAR)
                                     : DConstants::INVALID_INDEX;
                        const idx_t m0_slot =
                            (num_min >= 1) ? add_fetch_col(m0_si, LogicalType::VARCHAR)
                                           : DConstants::INVALID_INDEX;
                        const idx_t m1_slot =
                            (num_min >= 2) ? add_fetch_col(m1_si, LogicalType::VARCHAR)
                                           : DConstants::INVALID_INDEX;
                        const idx_t dist_slot =
                            (dist_idx != DConstants::INVALID_INDEX)
                                ? add_fetch_col(dist_si, dist_type)
                                : DConstants::INVALID_INDEX;

                        ColumnFetchState fetch_state;
                        DataChunk fetch_chunk;
                        fetch_chunk.Initialize(ctx.client, fetch_types);
                        std::vector<UnifiedVectorFormat> ufs(fetch_col_ids.size());
                        std::vector<uint8_t> all_valids(fetch_col_ids.size(), 0u);
                        bool fetch_ok = true;

                        for (uint32_t pos = 0u; pos < probe_got;) {
                            const idx_t bn = static_cast<idx_t>(std::min<uint32_t>(
                                static_cast<uint32_t>(STANDARD_VECTOR_SIZE), probe_got - pos));
                            Vector rowid_vec(LogicalType::ROW_TYPE, bn);
                            row_t *rdata = FlatVector::GetData<row_t>(rowid_vec);
                            for (idx_t j = 0; j < bn; ++j) {
                                rdata[j] =
                                    static_cast<row_t>(probe_rids[pos + static_cast<uint32_t>(j)]);
                            }
                            fetch_chunk.Reset();
                            dt.GetStorage().Fetch(tx, fetch_chunk, fetch_col_ids, rowid_vec, bn,
                                                  fetch_state);
                            if (fetch_chunk.size() != bn) {
                                fetch_ok = false;
                                break;
                            }
                            for (size_t s = 0; s < fetch_col_ids.size(); ++s) {
                                fetch_chunk.data[s].ToUnifiedFormat(bn, ufs[s]);
                                all_valids[s] = ufs[s].validity.AllValid() ? 1u : 0u;
                            }
                            const string_t *key_strs =
                                UnifiedVectorFormat::GetData<string_t>(ufs[key_slot]);
                            const string_t *l2_strs =
                                sf_like2 ? UnifiedVectorFormat::GetData<string_t>(ufs[l2_slot])
                                         : nullptr;
                            const string_t *m0_strs =
                                (num_min >= 1) ? UnifiedVectorFormat::GetData<string_t>(ufs[m0_slot])
                                               : nullptr;
                            const string_t *m1_strs =
                                (num_min >= 2) ? UnifiedVectorFormat::GetData<string_t>(ufs[m1_slot])
                                               : nullptr;

                            for (idx_t j = 0; j < bn; ++j) {
                                if (sf_like2) {
                                    const idx_t l2j = ufs[l2_slot].sel->get_index(j);
                                    if (!all_valids[l2_slot] &&
                                        !ufs[l2_slot].validity.RowIsValid(l2j)) {
                                        continue;
                                    }
                                    const string_t &l2sv = l2_strs[l2j];
                                    const bool hit = GpuStrGroupContainsBytes(
                                        l2sv.GetData(), static_cast<size_t>(l2sv.GetSize()), l2_pat,
                                        l2_plen);
                                    if (l2_neg ? hit : !hit) continue;
                                }
                                GpuStrGroupLateMatKey gkey;
                                const idx_t kj = ufs[key_slot].sel->get_index(j);
                                if (!all_valids[key_slot] && !ufs[key_slot].validity.RowIsValid(kj)) {
                                    gkey.is_null = true;
                                } else {
                                    gkey.is_null = false;
                                    const string_t &ksv = key_strs[kj];
                                    const size_t klen = static_cast<size_t>(ksv.GetSize());
                                    if (klen > 0u) gkey.val.assign(ksv.GetData(), klen);
                                }
                                GpuStrGroupLateMatAcc &acc = merged_groups[gkey];
                                acc.count += 1ULL;
                                if (num_min >= 1) {
                                    const idx_t m0j = ufs[m0_slot].sel->get_index(j);
                                    if (all_valids[m0_slot] ||
                                        ufs[m0_slot].validity.RowIsValid(m0j)) {
                                        const string_t &sv = m0_strs[m0j];
                                        const size_t slen = static_cast<size_t>(sv.GetSize());
                                        if (!acc.min0_valid ||
                                            GpuStrGroupBytesLess(sv.GetData(), slen, acc.min0.data(),
                                                                 acc.min0.size())) {
                                            acc.min0_valid = true;
                                            acc.min0.assign(sv.GetData(), slen);
                                        }
                                    }
                                }
                                if (num_min >= 2) {
                                    const idx_t m1j = ufs[m1_slot].sel->get_index(j);
                                    if (all_valids[m1_slot] ||
                                        ufs[m1_slot].validity.RowIsValid(m1j)) {
                                        const string_t &sv = m1_strs[m1j];
                                        const size_t slen = static_cast<size_t>(sv.GetSize());
                                        if (!acc.min1_valid ||
                                            GpuStrGroupBytesLess(sv.GetData(), slen, acc.min1.data(),
                                                                 acc.min1.size())) {
                                            acc.min1_valid = true;
                                            acc.min1.assign(sv.GetData(), slen);
                                        }
                                    }
                                }
                                if (dist_idx != DConstants::INVALID_INDEX) {
                                    const idx_t dj = ufs[dist_slot].sel->get_index(j);
                                    if (all_valids[dist_slot] ||
                                        ufs[dist_slot].validity.RowIsValid(dj)) {
                                        acc.dist_set.insert(GpuStrGroupReadFixedUnified(
                                            ufs[dist_slot], dj, dist_type));
                                    }
                                }
                            }
                            pos += static_cast<uint32_t>(bn);
                        }
                        if (fetch_ok) {
                            emitted.clear();
                            emitted.reserve(merged_groups.size());
                            for (LateGroupMap::iterator it = merged_groups.begin();
                                 it != merged_groups.end(); ++it) {
                                GpuStrGroupContainsRow row;
                                row.key_null = it->first.is_null;
                                if (!row.key_null) row.key = it->first.val;
                                row.min0_null = !it->second.min0_valid;
                                if (!row.min0_null) row.min0 = std::move(it->second.min0);
                                row.min1_null = !it->second.min1_valid;
                                if (!row.min1_null) row.min1 = std::move(it->second.min1);
                                row.count = it->second.count;
                                row.distinct_cnt =
                                    static_cast<uint64_t>(it->second.dist_set.size());
                                emitted.push_back(std::move(row));
                            }
                            std::sort(emitted.begin(), emitted.end(), GpuStrGroupContainsRowLess());
                            executed = true;
                            late_mat_used = true;
                            late_mat_probe_got = probe_got;
                        }
                    }
                }
            }
        }

        if (!executed) {
            std::unordered_set<uint32_t> loaded_str;
            loaded_str.insert(key_cidx);
            loaded_str.insert(l1_cidx);
            std::vector<StorageIndex> extra_str_cols;
            if (sf_like2 && loaded_str.insert(l2_cidx).second) {
                extra_str_cols.push_back(l2_si);
            }
            if (num_min >= 1 && loaded_str.insert(m0_cidx).second) {
                extra_str_cols.push_back(m0_si);
            }
            if (num_min >= 2 && loaded_str.insert(m1_cidx).second) {
                extra_str_cols.push_back(m1_si);
            }
            std::vector<GpuFixedCompColSpec> extra_fixed_cols;
            if (dist_idx != DConstants::INVALID_INDEX) {
                extra_fixed_cols.push_back(GpuFixedCompColSpec(dist_si, dist_type));
            }
            if (!extra_str_cols.empty() || !extra_fixed_cols.empty()) {
                if (!EnsureGpuMixedCompColumns(ctx.client, dt, th, total_rows, extra_fixed_cols,
                                               extra_str_cols, store)) {
                    return false;
                }
            }

            emitted.clear();
            const int rc = store->res_contains_grouped_agg(&spec, GpuStrGroupContainsEmitCb, &emitted);
            if (rc != 0) return false;
            executed = true;
        }
    }

    const idx_t begin = emitted_already_sliced
                            ? static_cast<idx_t>(0)
                            : std::min<idx_t>(static_cast<idx_t>(p.grouped_offset), emitted.size());
    const idx_t end = emitted_already_sliced
                          ? static_cast<idx_t>(emitted.size())
                          : std::min<idx_t>(begin + static_cast<idx_t>(p.grouped_limit),
                                            emitted.size());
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
    if (trace_en) {
        std::fprintf(stderr,
                     "TQEX_RES_STRING_GROUPED_CONTAINS rows=%llu l2=%d nmin=%d dist=%d ne=%d "
                     "late_mat=%d probe_got=%u n_win=%u ms(s1=%.2f ens=%.2f gpu=%.2f l2=%.2f "
                     "grp=%.2f m0=%.2f m1=%.2f dist=%.2f tot=%.2f)\n",
                     static_cast<unsigned long long>(end - begin), sf_like2 ? 1 : 0, num_min,
                     dist_idx != DConstants::INVALID_INDEX ? 1 : 0, sf_key ? 1 : 0,
                     late_mat_used ? 1 : 0, static_cast<unsigned>(late_mat_probe_got),
                     static_cast<unsigned>(n_win_trace), ms_stage1, ms_ensure, ms_gpu_probe, ms_l2,
                     ms_group, ms_m0, ms_m1, ms_dist, ts_ms(t_start, ts_now()));
    }
    (void)state;
    return true;
}

// ============================================================================
// Dispatcher 4: General Unordered GROUP BY ... LIMIT K [OFFSET M]
// Strictly requires NO ORDER BY and NO HAVING!
//   - Path 1 (plan.grouped_aggregate_free == true): true RG early-stop once K+M
//     distinct keys are collected (supports fixed-only, string-only, fixed+string).
//   - Path 2 (with COUNT(*)): 2-pass exact RowGroup-pruned global counting:
//     Pass 1 collects K+M seed keys from earliest RGs; Pass 2 prunes RGs via
//     MakeInSeedPred (with sound seed_has_null guard), probes compressed fixed key
//     first (skipping string load completely on non-matching RGs/rows), and emits
//     100% exact global counts.
// ============================================================================
struct UnordFixedTuple {
    int64_t ik[3];
    uint8_t ivmask;
    UnordFixedTuple() : ivmask(0u) {
        ik[0] = 0LL;
        ik[1] = 0LL;
        ik[2] = 0LL;
    }
    bool operator==(const UnordFixedTuple &o) const {
        return ivmask == o.ivmask && ik[0] == o.ik[0] && ik[1] == o.ik[1] && ik[2] == o.ik[2];
    }
};

struct UnordFixedTupleHash {
    size_t operator()(const UnordFixedTuple &k) const {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(k.ivmask);
        for (int i = 0; i < 3; ++i) {
            h ^= static_cast<uint64_t>(k.ik[i]) * 0xBF58476D1CE4E5B9ULL;
            h ^= (h >> 30u);
        }
        return static_cast<size_t>(h ^ (h >> 31u));
    }
};

struct UnordGroupKey {
    UnordFixedTuple fixed;
    bool str_null;
    std::string str;

    UnordGroupKey() : fixed(), str_null(true), str() {}
    bool operator==(const UnordGroupKey &o) const {
        return fixed == o.fixed && str_null == o.str_null && (str_null || str == o.str);
    }
};

struct UnordGroupKeyHash {
    size_t operator()(const UnordGroupKey &k) const {
        uint64_t h = static_cast<uint64_t>(UnordFixedTupleHash()(k.fixed));
        h ^= (k.str_null ? 0xD6E8FEB86659FD93ULL : 0x94D049BB133111EBULL);
        if (!k.str_null) {
            h ^= static_cast<uint64_t>(std::hash<std::string>()(k.str)) * 0x94D049BB133111EBULL;
        }
        return static_cast<size_t>(h ^ (h >> 31u));
    }
};

static bool TryGpuUnorderedGroupedLimit(ExecutionContext &ctx, const NativePlan &p,
                                        TqexExecutionSourceState &state, DataChunk &out,
                                        DuckTableEntry &dt, uint64_t total_rows,
                                        const tqex_gpu_store::GpuColumnStoreAPI *store,
                                        bool &has_str_key_out) {
    has_str_key_out = false;
    // Strict guard: ONLY unordered GROUP BY ... LIMIT K [OFFSET M] with NO ORDER BY and NO HAVING.
    if (!p.grouped_unordered_limit || !p.grouped_order_sources.empty() ||
        !p.grouped_order_descending.empty() || p.grouped_having_count_greater_than >= 0 ||
        p.grouped_filtered_topn || p.grouped_ordered_full ||
        !p.grouped_affine_outputs.empty() ||
        !p.filter_clauses.empty() || p.filter_root_index >= 0 ||
        p.filter_program || p.fused_expression_program ||
        !p.string_transforms.empty() || p.string_case ||
        !p.expression_instructions.empty() || !p.expression_outputs.empty() ||
        p.grouped_limit < 0 || p.grouped_limit > 1024 ||
        p.grouped_offset < 0 || p.grouped_offset > 1024 ||
        p.grouped_output_sources.size() != p.types.size()) {
        return false;
    }

    const idx_t key_count = GroupedKeyCount(p);
    const idx_t agg_offset = GroupedAggregateSourceOffset(p);
    if (key_count < 1 || key_count > 3) return false;

    if (p.grouped_aggregate_free) {
        for (idx_t c = 0; c < p.grouped_output_sources.size(); ++c) {
            if (p.grouped_output_sources[c] >= agg_offset) {
                return false;
            }
        }
    } else {
        if (p.grouped_aggregates.size() != 1 || p.grouped_aggregates[0].string_min ||
            p.grouped_aggregates[0].backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
            p.grouped_aggregates[0].result_type != LogicalType::BIGINT) {
            return false;
        }
        for (idx_t c = 0; c < p.grouped_output_sources.size(); ++c) {
            if (p.grouped_output_sources[c] > agg_offset) {
                return false;
            }
        }
    }

    const NativeScanSpec &scan = *p.scan;
    idx_t str_key_pos = DConstants::INVALID_INDEX;
    idx_t str_scan_idx = DConstants::INVALID_INDEX;
    uint32_t num_int_keys = 0u;
    idx_t int_key_pos[3] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX,
                            DConstants::INVALID_INDEX};
    idx_t int_scan_idx[3] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX,
                             DConstants::INVALID_INDEX};
    LogicalType int_key_types[3] = {LogicalType::BIGINT, LogicalType::BIGINT, LogicalType::BIGINT};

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
            if (num_int_keys >= 3u) return false;
            int_key_pos[num_int_keys] = k;
            int_scan_idx[num_int_keys] = src;
            int_key_types[num_int_keys] = kt;
            ++num_int_keys;
        } else {
            return false;
        }
    }

    const bool has_str_key = (str_key_pos != DConstants::INVALID_INDEX);
    has_str_key_out = has_str_key;

    bool filter_nonempty = false;
    if (has_str_key) {
        if (!GpuStrGroupCheckOptionalNonEmptyFilter(p, str_scan_idx, filter_nonempty)) {
            return false;
        }
    } else {
        if (ScanFiltersPushed(p) || !p.string_filters.empty()) {
            return false;
        }
    }

    if (p.grouped_limit == 0) {
        out.SetCardinality(0);
        return true;
    }

    const uint64_t th = TqexGpuTableHash(dt);
    StorageIndex str_si;
    uint32_t str_cidx = tqex_gpu_store::kNoCol;
    if (has_str_key) {
        str_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[str_scan_idx]);
        str_cidx = static_cast<uint32_t>(str_si.GetPrimaryIndex());
    }
    StorageIndex int_si[3];
    uint32_t int_cidx[3] = {tqex_gpu_store::kNoCol, tqex_gpu_store::kNoCol, tqex_gpu_store::kNoCol};
    for (uint32_t i = 0u; i < num_int_keys; ++i) {
        int_si[i] = ResolveLateFetchStorageIndex(dt, scan.column_ids[int_scan_idx[i]]);
        int_cidx[i] = static_cast<uint32_t>(int_si[i].GetPrimaryIndex());
    }

    // Enumerate RowGroups with zero data block pins.
    tqex::RowGroupCollectionView rg_view;
    tqex::RowGroupPruneResult pr_all;
    {
        std::vector<tqex::RgFilterPred> empty_preds;
        if (!tqex::RowGroupPruner::PruneRowGroups(ctx.client, dt, empty_preds, rg_view, pr_all)) {
            return false;
        }
    }
    RowGroupCollection &coll = *rg_view.Collection();
    if (filter_nonempty && !pr_all.surviving.empty()) {
        uint32_t ne_pruned = 0u;
        GpuStrGroupPruneByStringStats(coll, str_si.GetPrimaryIndex(), true, 0u, false,
                                      pr_all.surviving, pr_all.surviving_rows, ne_pruned);
        if (ne_pruned > 0u) {
            tqex::AddStorageRgPruned(static_cast<int64_t>(ne_pruned));
        }
    }
    if (pr_all.surviving.empty()) {
        out.SetCardinality(0);
        return true;
    }

    const size_t limit_n = static_cast<size_t>(p.grouped_limit);
    const size_t offset_n = static_cast<size_t>(p.grouped_offset);
    const size_t target_window = limit_n + offset_n;

    auto emit_results = [&](const std::vector<UnordGroupKey> &keys_vec,
                            const std::vector<uint64_t> &cnts_vec, size_t begin_idx,
                            size_t end_idx) {
        const idx_t out_n = static_cast<idx_t>(end_idx - begin_idx);
        out.SetCardinality(out_n);
        for (size_t i = begin_idx; i < end_idx; ++i) {
            const UnordGroupKey &rk = keys_vec[i];
            const uint64_t cnt = (i < cnts_vec.size()) ? cnts_vec[i] : 0ULL;
            const Value str_val = rk.str_null ? Value(LogicalType::VARCHAR) : Value(rk.str);
            for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
                const idx_t src = p.grouped_output_sources[col];
                Value val;
                if (has_str_key && src == str_key_pos) {
                    val = str_val;
                } else if (num_int_keys >= 1u && src == int_key_pos[0]) {
                    val = (rk.fixed.ivmask & 1u) ? GroupedKeyValue(int_key_types[0], rk.fixed.ik[0])
                                                 : Value(int_key_types[0]);
                } else if (num_int_keys >= 2u && src == int_key_pos[1]) {
                    val = (rk.fixed.ivmask & 2u) ? GroupedKeyValue(int_key_types[1], rk.fixed.ik[1])
                                                 : Value(int_key_types[1]);
                } else if (num_int_keys >= 3u && src == int_key_pos[2]) {
                    val = (rk.fixed.ivmask & 4u) ? GroupedKeyValue(int_key_types[2], rk.fixed.ik[2])
                                                 : Value(int_key_types[2]);
                } else if (src == agg_offset) {
                    val = Value::BIGINT(static_cast<int64_t>(cnt));
                } else {
                    val = GroupedLiteralOutputValue(p, src - key_count);
                }
                out.SetValue(col, static_cast<idx_t>(i - begin_idx), std::move(val));
            }
        }
    };

    // Pass 1: Stream from RG 0 (pinning ONLY as many RGs as needed) to collect K+M distinct seeds.
    auto &tx = DuckTransaction::Get(ctx.client, dt.catalog);
    vector<StorageIndex> p1_cols;
    vector<LogicalType> p1_types;
    for (uint32_t i = 0u; i < num_int_keys; ++i) {
        p1_cols.push_back(int_si[i]);
        p1_types.push_back(int_key_types[i]);
    }
    const idx_t p1_str_slot = p1_cols.size();
    if (has_str_key) {
        p1_cols.push_back(str_si);
        p1_types.push_back(LogicalType::VARCHAR);
    }

    TableScanState p1_st;
    p1_st.Initialize(p1_cols, ctx.client, nullptr);
    DataChunk p1_chunk;
    p1_chunk.Initialize(ctx.client, p1_types);

    std::vector<UnordGroupKey> seeds;
    std::vector<uint64_t> p1_counts;
    seeds.reserve(target_window);
    p1_counts.reserve(target_window);
    std::unordered_map<UnordGroupKey, size_t, UnordGroupKeyHash> p1_map;
    p1_map.reserve(target_window * 2u);

    bool stopped_early = false;
    size_t p1_rgs_touched = 0u;
    for (size_t ri = 0; ri < pr_all.surviving.size() && !stopped_early; ++ri) {
        RowGroup *rg = coll.GetRowGroup(static_cast<int64_t>(pr_all.surviving[ri].rg_idx));
        if (!rg) return false;
        const idx_t rg_cnt = rg->count.load();
        if (rg->GetCommittedRowCount() != rg_cnt) return false;
        if (rg_cnt == 0) continue;
        if (!RowGroupCollection::InitializeScanInRowGroup(p1_st.table_state, coll, *rg, 0,
                                                          rg->start + rg_cnt)) {
            return false;
        }
        ++p1_rgs_touched;
        for (;;) {
            p1_chunk.Reset();
            rg->Scan(tx, p1_st.table_state, p1_chunk);
            const idx_t n = p1_chunk.size();
            if (n == 0) break;

            UnifiedVectorFormat int_f[3];
            bool int_all_valid[3] = {true, true, true};
            for (uint32_t k = 0u; k < num_int_keys; ++k) {
                p1_chunk.data[k].ToUnifiedFormat(n, int_f[k]);
                int_all_valid[k] = int_f[k].validity.AllValid();
            }
            UnifiedVectorFormat str_f;
            const string_t *strs = nullptr;
            bool str_all_valid = true;
            if (has_str_key) {
                p1_chunk.data[p1_str_slot].ToUnifiedFormat(n, str_f);
                strs = UnifiedVectorFormat::GetData<string_t>(str_f);
                str_all_valid = str_f.validity.AllValid();
            }

            for (idx_t row = 0; row < n; ++row) {
                UnordGroupKey key;
                if (has_str_key) {
                    const idx_t sj = str_f.sel->get_index(row);
                    if (!str_all_valid && !str_f.validity.RowIsValid(sj)) {
                        if (filter_nonempty) continue;
                        key.str_null = true;
                    } else {
                        const string_t &sv = strs[sj];
                        const idx_t slen = sv.GetSize();
                        if (filter_nonempty && slen == 0) continue;
                        key.str_null = false;
                        if (slen > 0) {
                            key.str.assign(sv.GetData(), static_cast<size_t>(slen));
                        }
                    }
                }
                for (uint32_t k = 0u; k < num_int_keys; ++k) {
                    const idx_t kj = int_f[k].sel->get_index(row);
                    if (int_all_valid[k] || int_f[k].validity.RowIsValid(kj)) {
                        key.fixed.ivmask |= static_cast<uint8_t>(1u << k);
                        key.fixed.ik[k] = GpuStrGroupReadFixedUnified(int_f[k], kj, int_key_types[k]);
                    }
                }
                std::unordered_map<UnordGroupKey, size_t, UnordGroupKeyHash>::iterator it =
                    p1_map.find(key);
                if (it != p1_map.end()) {
                    p1_counts[it->second] += 1ULL;
                } else {
                    const size_t sid = seeds.size();
                    p1_map.emplace(key, sid);
                    seeds.push_back(std::move(key));
                    p1_counts.push_back(1ULL);
                    if (seeds.size() >= target_window) {
                        stopped_early = true;
                        break;
                    }
                }
            }
            if (stopped_early) break;
        }
    }

    if (seeds.size() <= offset_n) {
        out.SetCardinality(0);
        return true;
    }
    const size_t out_end = std::min<size_t>(target_window, seeds.size());

    // Path 1 (aggregate-free) OR entire table already exhausted in Pass 1: emit immediately!
    if (p.grouped_aggregate_free || !stopped_early) {
        tqex::AddStorageRgLoaded(static_cast<int64_t>(p1_rgs_touched));
        if (pr_all.surviving.size() > p1_rgs_touched) {
            tqex::AddStorageRgPruned(static_cast<int64_t>(pr_all.surviving.size() - p1_rgs_touched));
        }
        emit_results(seeds, p1_counts, offset_n, out_end);
        if (std::getenv("TQEX_RES_STRING_GROUPED_TRACE")) {
            std::fprintf(stderr,
                         "TQEX_RES_STRING_GROUPED_UNORD_LIMIT path=p1_early rows=%llu agg_free=%d "
                         "rgs=%llu/%llu\n",
                         static_cast<unsigned long long>(out_end - offset_n),
                         p.grouped_aggregate_free ? 1 : 0,
                         static_cast<unsigned long long>(p1_rgs_touched),
                         static_cast<unsigned long long>(pr_all.surviving.size()));
        }
        (void)state;
        return true;
    }

    // Path 2 (with COUNT(*)): compute 100% exact global counts for ONLY the K output seeds
    // `out_seeds = seeds[offset_n .. out_end)`.
    const size_t out_k = out_end - offset_n;
    std::vector<UnordGroupKey> out_seeds;
    out_seeds.reserve(out_k);
    std::vector<uint64_t> out_counts(out_k, 0ULL);
    std::unordered_map<UnordGroupKey, size_t, UnordGroupKeyHash> out_seed_map;
    out_seed_map.reserve(out_k * 2u);
    for (size_t i = offset_n; i < out_end; ++i) {
        const size_t oi = out_seeds.size();
        out_seed_map.emplace(seeds[i], oi);
        out_seeds.push_back(seeds[i]);
    }

    // Path 2B: String-only (0 fixed keys) -> compute exact global counts over COL_VARCHAR_NATIVE_COMP.
    if (num_int_keys == 0u) {
        if (target_window <= 64u && store->res_composite_str_count_topn != nullptr) {
            p.aggregate_backend.Wait();
            if (EnsureGpuVarcharNativeCompColumn(ctx.client, dt, th, total_rows, str_si, store)) {
                uint32_t no_int_cols[2] = {tqex_gpu_store::kNoCol, tqex_gpu_store::kNoCol};
                int32_t no_int_tr[2] = {tqex_gpu_store::RES_TR_IDENTITY,
                                        tqex_gpu_store::RES_TR_IDENTITY};
                std::vector<GpuStrGroupCompStrRow> emitted;
                const int rc = store->res_composite_str_count_topn(
                    th, total_rows, str_cidx, filter_nonempty ? 1 : 0, 0u, no_int_cols, no_int_tr,
                    1, static_cast<unsigned>(target_window), GpuStrGroupCompStrEmitCb, &emitted);
                if (rc == 0) {
                    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(offset_n), emitted.size());
                    const idx_t end =
                        std::min<idx_t>(begin + static_cast<idx_t>(limit_n), emitted.size());
                    out.SetCardinality(end - begin);
                    for (idx_t i = begin; i < end; ++i) {
                        const GpuStrGroupCompStrRow &r = emitted[static_cast<size_t>(i)];
                        const Value str_val = r.str_null ? Value(LogicalType::VARCHAR) : Value(r.str);
                        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
                            const idx_t src = p.grouped_output_sources[col];
                            Value val;
                            if (src == str_key_pos) {
                                val = str_val;
                            } else if (src == agg_offset) {
                                val = Value::BIGINT(static_cast<int64_t>(r.count));
                            } else {
                                val = GroupedLiteralOutputValue(p, src - key_count);
                            }
                            out.SetValue(col, i - begin, std::move(val));
                        }
                    }
                    (void)state;
                    return true;
                }
            }
        }
        // General exact count across all surviving RGs for arbitrary K+M > 64.
        vector<StorageIndex> scols;
        scols.push_back(str_si);
        vector<LogicalType> stypes;
        stypes.push_back(LogicalType::VARCHAR);
        TableScanState sst;
        sst.Initialize(scols, ctx.client, nullptr);
        DataChunk schunk;
        schunk.Initialize(ctx.client, stypes);
        for (size_t ri = 0; ri < pr_all.surviving.size(); ++ri) {
            RowGroup *rg = coll.GetRowGroup(static_cast<int64_t>(pr_all.surviving[ri].rg_idx));
            if (!rg) return false;
            const idx_t rg_cnt = rg->count.load();
            if (rg_cnt == 0) continue;
            if (!RowGroupCollection::InitializeScanInRowGroup(sst.table_state, coll, *rg, 0,
                                                              rg->start + rg_cnt)) {
                return false;
            }
            for (;;) {
                schunk.Reset();
                rg->Scan(tx, sst.table_state, schunk);
                const idx_t n = schunk.size();
                if (n == 0) break;
                UnifiedVectorFormat sf;
                schunk.data[0].ToUnifiedFormat(n, sf);
                const string_t *strs = UnifiedVectorFormat::GetData<string_t>(sf);
                const bool all_valid = sf.validity.AllValid();
                for (idx_t row = 0; row < n; ++row) {
                    const idx_t sj = sf.sel->get_index(row);
                    UnordGroupKey key;
                    if (!all_valid && !sf.validity.RowIsValid(sj)) {
                        if (filter_nonempty) continue;
                        key.str_null = true;
                    } else {
                        const string_t &sv = strs[sj];
                        const idx_t slen = sv.GetSize();
                        if (filter_nonempty && slen == 0) continue;
                        key.str_null = false;
                        if (slen > 0) key.str.assign(sv.GetData(), static_cast<size_t>(slen));
                    }
                    std::unordered_map<UnordGroupKey, size_t, UnordGroupKeyHash>::iterator it =
                        out_seed_map.find(key);
                    if (it != out_seed_map.end()) {
                        out_counts[it->second] += 1ULL;
                    }
                }
            }
        }
        emit_results(out_seeds, out_counts, 0u, out_k);
        (void)state;
        return true;
    }

    // Path 2A: >= 1 fixed key -> MakeInSeedPred (preserving CanHaveNull() whenever any seed has
    // fixed_key IS NULL!) + RowGroupPruner + fixed-key-first compressed scan (skipping string load
    // completely on every non-matching RowGroup/row!).
    std::vector<int64_t> seed_vals[3];
    bool seed_has_null[3] = {false, false, false};
    std::vector<tqex::RgFilterPred> seed_preds;
    seed_preds.reserve(num_int_keys);

    for (uint32_t k = 0u; k < num_int_keys; ++k) {
        std::unordered_set<int64_t> uniq_v;
        for (size_t i = 0; i < out_k; ++i) {
            if ((out_seeds[i].fixed.ivmask & static_cast<uint8_t>(1u << k)) == 0u) {
                seed_has_null[k] = true;
            } else if (uniq_v.insert(out_seeds[i].fixed.ik[k]).second) {
                seed_vals[k].push_back(out_seeds[i].fixed.ik[k]);
            }
        }
        std::sort(seed_vals[k].begin(), seed_vals[k].end());
        seed_preds.push_back(tqex::RowGroupPruner::MakeInSeedPred(
            int_si[k].GetPrimaryIndex(), int_key_types[k], seed_vals[k], seed_has_null[k]));
    }

    tqex::RowGroupPruneResult pr2;
    if (!tqex::RowGroupPruner::PruneRowGroups(coll, seed_preds, pr2)) {
        return false;
    }
    if (filter_nonempty && !pr2.surviving.empty()) {
        uint32_t ne_pruned = 0u;
        GpuStrGroupPruneByStringStats(coll, str_si.GetPrimaryIndex(), true, 0u, false,
                                      pr2.surviving, pr2.surviving_rows, ne_pruned);
        pr2.pruned_rgs += ne_pruned;
    }
    if (pr2.pruned_rgs > 0u) {
        tqex::AddStorageRgPruned(static_cast<int64_t>(pr2.pruned_rgs));
    }

    // Choose best non-null fixed key for compressed GPU IN-seed probing.
    uint32_t probe_k = num_int_keys;
    for (uint32_t k = 0u; k < num_int_keys; ++k) {
        if (!seed_has_null[k] && !seed_vals[k].empty() && seed_vals[k].size() <= 32u) {
            if (probe_k == num_int_keys || seed_vals[k].size() < seed_vals[probe_k].size()) {
                probe_k = k;
            }
        }
    }

    bool pass2_done = false;
    if (probe_k < num_int_keys && !pr2.surviving.empty()) {
        const uint32_t probe_cidx = int_cidx[probe_k];
        const bool probe_full_res = GpuStrGroupIsFullFixedResident(store, th, total_rows, probe_cidx);
        const bool use_sparse_probe =
            !probe_full_res && pr2.pruned_rgs > 0u &&
            (pr2.surviving_rows * 2ULL <= pr2.total_rows || pr2.surviving.size() <= 16u) &&
            store->res_sparse_filtered_topn != nullptr;
        const bool use_full_probe =
            !use_sparse_probe && (probe_full_res || pr2.surviving_rows >= 250000ULL) &&
            store->res_filtered_topn != nullptr;

        if (use_sparse_probe || use_full_probe) {
            p.aggregate_backend.Wait();
            bool loaded_probe = false;
            std::vector<uint32_t> pr2_rg_ids;
            if (use_sparse_probe) {
                loaded_probe = EnsureGpuSparseRgFixed(ctx.client, coll, th, total_rows,
                                                      int_si[probe_k], int_key_types[probe_k],
                                                      pr2.surviving, store);
                if (loaded_probe) {
                    pr2_rg_ids.reserve(pr2.surviving.size());
                    for (size_t i = 0; i < pr2.surviving.size(); ++i) {
                        pr2_rg_ids.push_back(pr2.surviving[i].rg_idx);
                    }
                }
            } else {
                loaded_probe = EnsureGpuFixedCompColumn(ctx.client, dt, th, total_rows,
                                                        int_si[probe_k], int_key_types[probe_k],
                                                        store);
            }

            if (loaded_probe) {
                static const uint32_t kSeedChunkWin = 1024u;
                std::vector<uint32_t> chunk_rids(static_cast<size_t>(kSeedChunkWin), 0u);
                std::vector<uint32_t> matched_rids;
                bool probe_ok = true;
                const std::vector<int64_t> &pvals = seed_vals[probe_k];

                for (size_t off = 0; off < pvals.size(); off += 8u) {
                    const size_t cn = std::min<size_t>(8u, pvals.size() - off);
                    tqex_gpu_store::ResFilteredTopNSpec fspec;
                    std::memset(&fspec, 0, sizeof(fspec));
                    fspec.table_hash = th;
                    fspec.row_count = total_rows;
                    fspec.like_col_idx = tqex_gpu_store::kNoCol;
                    fspec.nonempty_str_col_idx = tqex_gpu_store::kNoCol;
                    fspec.num_preds = 1u;
                    fspec.preds[0].col_idx = probe_cidx;
                    fspec.preds[0].op =
                        (cn == 1u) ? tqex_gpu_store::RP_EQ : tqex_gpu_store::RP_IN;
                    fspec.preds[0].in_count = static_cast<int32_t>(cn);
                    for (size_t j = 0; j < cn; ++j) {
                        fspec.preds[0].vals[j] = pvals[off + j];
                    }
                    fspec.num_order_keys = 1u;
                    fspec.order_col_idx[0] = probe_cidx;
                    fspec.order_is_str[0] = 0;
                    fspec.order_desc[0] = 0;
                    fspec.window = kSeedChunkWin;

                    uint32_t got = 0u;
                    const int frc =
                        use_sparse_probe
                            ? store->res_sparse_filtered_topn(
                                  &fspec, pr2_rg_ids.data(),
                                  static_cast<uint32_t>(pr2_rg_ids.size()), chunk_rids.data(), &got,
                                  tqex_gpu_store::kNoCol, nullptr, nullptr)
                            : store->res_filtered_topn(&fspec, chunk_rids.data(), &got,
                                                       tqex_gpu_store::kNoCol, nullptr, nullptr);
                    if (frc == 0 && got < kSeedChunkWin) {
                        for (uint32_t j = 0u; j < got; ++j) {
                            matched_rids.push_back(chunk_rids[static_cast<size_t>(j)]);
                        }
                        continue;
                    }
                    // Batch overflow (>= 1024 combined rows): split this chunk into per-value
                    // Tier-A compressed point lookups (up to 8192 rows/value) or single-value
                    // sparse probes before falling back to the RowGroup-pruned host scan.
                    bool split_ok = false;
                    if (!use_sparse_probe && store->res_point_select_i64 != nullptr) {
                        static const uint32_t kPerValMax = 8192u;
                        std::vector<uint32_t> eq_rids(static_cast<size_t>(kPerValMax), 0u);
                        split_ok = true;
                        for (size_t j = 0; j < cn; ++j) {
                            uint32_t eq_got = 0u;
                            const int erc = store->res_point_select_i64(
                                th, total_rows, probe_cidx, pvals[off + j], kPerValMax,
                                eq_rids.data(), &eq_got);
                            if (erc != 0 || eq_got >= kPerValMax) {
                                split_ok = false;
                                break;
                            }
                            for (uint32_t r = 0u; r < eq_got; ++r) {
                                matched_rids.push_back(eq_rids[static_cast<size_t>(r)]);
                            }
                        }
                    } else if (use_sparse_probe && cn > 1u) {
                        split_ok = true;
                        for (size_t j = 0; j < cn; ++j) {
                            fspec.preds[0].op = tqex_gpu_store::RP_EQ;
                            fspec.preds[0].in_count = 1;
                            fspec.preds[0].vals[0] = pvals[off + j];
                            uint32_t eq_got = 0u;
                            const int erc = store->res_sparse_filtered_topn(
                                &fspec, pr2_rg_ids.data(),
                                static_cast<uint32_t>(pr2_rg_ids.size()), chunk_rids.data(),
                                &eq_got, tqex_gpu_store::kNoCol, nullptr, nullptr);
                            if (erc != 0 || eq_got >= kSeedChunkWin) {
                                split_ok = false;
                                break;
                            }
                            for (uint32_t r = 0u; r < eq_got; ++r) {
                                matched_rids.push_back(chunk_rids[static_cast<size_t>(r)]);
                            }
                        }
                    }
                    if (!split_ok) {
                        probe_ok = false;
                        break;
                    }
                }

                if (probe_ok) {
                    std::sort(matched_rids.begin(), matched_rids.end());
                    // Fetch ONLY the exact matching row IDs (zero full string column load!).
                    ColumnFetchState fetch_state;
                    DataChunk fetched;
                    fetched.Initialize(ctx.client, p1_types);
                    for (size_t pos = 0; pos < matched_rids.size();) {
                        const idx_t bn = static_cast<idx_t>(std::min<size_t>(
                            static_cast<size_t>(STANDARD_VECTOR_SIZE), matched_rids.size() - pos));
                        Vector rowid_vec(LogicalType::ROW_TYPE, bn);
                        row_t *rdata = FlatVector::GetData<row_t>(rowid_vec);
                        for (idx_t j = 0; j < bn; ++j) {
                            rdata[j] = static_cast<row_t>(matched_rids[pos + static_cast<size_t>(j)]);
                        }
                        fetched.Reset();
                        dt.GetStorage().Fetch(tx, fetched, p1_cols, rowid_vec, bn, fetch_state);
                        if (fetched.size() != bn) {
                            probe_ok = false;
                            break;
                        }
                        UnifiedVectorFormat int_f[3];
                        bool int_av[3] = {true, true, true};
                        for (uint32_t k = 0u; k < num_int_keys; ++k) {
                            fetched.data[k].ToUnifiedFormat(bn, int_f[k]);
                            int_av[k] = int_f[k].validity.AllValid();
                        }
                        UnifiedVectorFormat str_f;
                        const string_t *strs = nullptr;
                        bool str_av = true;
                        if (has_str_key) {
                            fetched.data[p1_str_slot].ToUnifiedFormat(bn, str_f);
                            strs = UnifiedVectorFormat::GetData<string_t>(str_f);
                            str_av = str_f.validity.AllValid();
                        }
                        for (idx_t row = 0; row < bn; ++row) {
                            UnordGroupKey key;
                            if (has_str_key) {
                                const idx_t sj = str_f.sel->get_index(row);
                                if (!str_av && !str_f.validity.RowIsValid(sj)) {
                                    if (filter_nonempty) continue;
                                    key.str_null = true;
                                } else {
                                    const string_t &sv = strs[sj];
                                    const idx_t slen = sv.GetSize();
                                    if (filter_nonempty && slen == 0) continue;
                                    key.str_null = false;
                                    if (slen > 0) {
                                        key.str.assign(sv.GetData(), static_cast<size_t>(slen));
                                    }
                                }
                            }
                            for (uint32_t k = 0u; k < num_int_keys; ++k) {
                                const idx_t kj = int_f[k].sel->get_index(row);
                                if (int_av[k] || int_f[k].validity.RowIsValid(kj)) {
                                    key.fixed.ivmask |= static_cast<uint8_t>(1u << k);
                                    key.fixed.ik[k] =
                                        GpuStrGroupReadFixedUnified(int_f[k], kj, int_key_types[k]);
                                }
                            }
                            std::unordered_map<UnordGroupKey, size_t, UnordGroupKeyHash>::iterator
                                it = out_seed_map.find(key);
                            if (it != out_seed_map.end()) {
                                out_counts[it->second] += 1ULL;
                            }
                        }
                        pos += static_cast<size_t>(bn);
                    }
                    if (probe_ok) {
                        pass2_done = true;
                    } else {
                        out_counts.assign(out_k, 0ULL);
                    }
                }
            }
        }
    }

    // Sub-path 2A-2: RowGroup-pruned fixed-key-first host scan (handles seed_has_null, small/pruned
    // RG sets, >32 seeds, or high-multiplicity seeds while skipping string loads on non-matching RGs/rows).
    if (!pass2_done) {
        std::unordered_set<UnordFixedTuple, UnordFixedTupleHash> fixed_seed_set;
        fixed_seed_set.reserve(out_k * 2u);
        for (size_t i = 0; i < out_k; ++i) {
            fixed_seed_set.insert(out_seeds[i].fixed);
        }

        vector<StorageIndex> f_cols;
        vector<LogicalType> f_types;
        for (uint32_t k = 0u; k < num_int_keys; ++k) {
            f_cols.push_back(int_si[k]);
            f_types.push_back(int_key_types[k]);
        }
        TableScanState f_st;
        f_st.Initialize(f_cols, ctx.client, nullptr);
        DataChunk f_chunk;
        f_chunk.Initialize(ctx.client, f_types);

        vector<StorageIndex> s_cols;
        vector<LogicalType> s_types;
        TableScanState s_st;
        DataChunk s_chunk;
        if (has_str_key) {
            s_cols.push_back(str_si);
            s_types.push_back(LogicalType::VARCHAR);
            s_st.Initialize(s_cols, ctx.client, nullptr);
            s_chunk.Initialize(ctx.client, s_types);
        }

        struct RgFixedMatch {
            uint32_t local_row;
            uint64_t abs_row;
            UnordFixedTuple fixed;
        };
        std::vector<RgFixedMatch> rg_matches;
        ColumnFetchState str_fetch_state;

        for (size_t ri = 0; ri < pr2.surviving.size(); ++ri) {
            RowGroup *rg = coll.GetRowGroup(static_cast<int64_t>(pr2.surviving[ri].rg_idx));
            if (!rg) return false;
            const idx_t rg_cnt = rg->count.load();
            if (rg->GetCommittedRowCount() != rg_cnt) return false;
            if (rg_cnt == 0) continue;
            if (!RowGroupCollection::InitializeScanInRowGroup(f_st.table_state, coll, *rg, 0,
                                                              rg->start + rg_cnt)) {
                return false;
            }
            rg_matches.clear();
            uint32_t local_r = 0u;
            const uint64_t rg_start = static_cast<uint64_t>(rg->start);
            for (;;) {
                f_chunk.Reset();
                rg->Scan(tx, f_st.table_state, f_chunk);
                const idx_t n = f_chunk.size();
                if (n == 0) break;
                UnifiedVectorFormat int_f[3];
                bool int_av[3] = {true, true, true};
                for (uint32_t k = 0u; k < num_int_keys; ++k) {
                    f_chunk.data[k].ToUnifiedFormat(n, int_f[k]);
                    int_av[k] = int_f[k].validity.AllValid();
                }
                for (idx_t row = 0; row < n; ++row, ++local_r) {
                    UnordFixedTuple ft;
                    for (uint32_t k = 0u; k < num_int_keys; ++k) {
                        const idx_t kj = int_f[k].sel->get_index(row);
                        if (int_av[k] || int_f[k].validity.RowIsValid(kj)) {
                            ft.ivmask |= static_cast<uint8_t>(1u << k);
                            ft.ik[k] = GpuStrGroupReadFixedUnified(int_f[k], kj, int_key_types[k]);
                        }
                    }
                    if (fixed_seed_set.find(ft) != fixed_seed_set.end()) {
                        if (!has_str_key) {
                            UnordGroupKey key;
                            key.fixed = ft;
                            std::unordered_map<UnordGroupKey, size_t, UnordGroupKeyHash>::iterator
                                it = out_seed_map.find(key);
                            if (it != out_seed_map.end()) {
                                out_counts[it->second] += 1ULL;
                            }
                        } else {
                            RgFixedMatch m;
                            m.local_row = local_r;
                            m.abs_row = rg_start + static_cast<uint64_t>(local_r);
                            m.fixed = ft;
                            rg_matches.push_back(m);
                        }
                    }
                }
            }

            // String column is NEVER pinned or read for this RG when 0 rows matched the fixed seeds!
            if (!has_str_key || rg_matches.empty()) {
                continue;
            }

            if (rg_matches.size() <= 4096u) {
                for (size_t pos = 0; pos < rg_matches.size();) {
                    const idx_t bn = static_cast<idx_t>(std::min<size_t>(
                        static_cast<size_t>(STANDARD_VECTOR_SIZE), rg_matches.size() - pos));
                    Vector rowid_vec(LogicalType::ROW_TYPE, bn);
                    row_t *rdata = FlatVector::GetData<row_t>(rowid_vec);
                    for (idx_t j = 0; j < bn; ++j) {
                        rdata[j] = static_cast<row_t>(rg_matches[pos + static_cast<size_t>(j)].abs_row);
                    }
                    s_chunk.Reset();
                    dt.GetStorage().Fetch(tx, s_chunk, s_cols, rowid_vec, bn, str_fetch_state);
                    if (s_chunk.size() != bn) return false;
                    UnifiedVectorFormat sf;
                    s_chunk.data[0].ToUnifiedFormat(bn, sf);
                    const string_t *strs = UnifiedVectorFormat::GetData<string_t>(sf);
                    const bool all_valid = sf.validity.AllValid();
                    for (idx_t j = 0; j < bn; ++j) {
                        const idx_t sj = sf.sel->get_index(j);
                        UnordGroupKey key;
                        key.fixed = rg_matches[pos + static_cast<size_t>(j)].fixed;
                        if (!all_valid && !sf.validity.RowIsValid(sj)) {
                            if (filter_nonempty) continue;
                            key.str_null = true;
                        } else {
                            const string_t &sv = strs[sj];
                            const idx_t slen = sv.GetSize();
                            if (filter_nonempty && slen == 0) continue;
                            key.str_null = false;
                            if (slen > 0) key.str.assign(sv.GetData(), static_cast<size_t>(slen));
                        }
                        std::unordered_map<UnordGroupKey, size_t, UnordGroupKeyHash>::iterator it =
                            out_seed_map.find(key);
                        if (it != out_seed_map.end()) {
                            out_counts[it->second] += 1ULL;
                        }
                    }
                    pos += static_cast<size_t>(bn);
                }
            } else {
                // Dense matches within this single RG: sequential two-pointer scan over str_si.
                if (!RowGroupCollection::InitializeScanInRowGroup(s_st.table_state, coll, *rg, 0,
                                                                  rg->start + rg_cnt)) {
                    return false;
                }
                uint32_t cur_lr = 0u;
                size_t m_idx = 0u;
                for (;;) {
                    s_chunk.Reset();
                    rg->Scan(tx, s_st.table_state, s_chunk);
                    const idx_t n = s_chunk.size();
                    if (n == 0) break;
                    const uint32_t end_lr = cur_lr + static_cast<uint32_t>(n);
                    if (m_idx < rg_matches.size() && rg_matches[m_idx].local_row < end_lr) {
                        UnifiedVectorFormat sf;
                        s_chunk.data[0].ToUnifiedFormat(n, sf);
                        const string_t *strs = UnifiedVectorFormat::GetData<string_t>(sf);
                        const bool all_valid = sf.validity.AllValid();
                        while (m_idx < rg_matches.size() && rg_matches[m_idx].local_row < end_lr) {
                            const idx_t row = static_cast<idx_t>(rg_matches[m_idx].local_row - cur_lr);
                            const idx_t sj = sf.sel->get_index(row);
                            UnordGroupKey key;
                            key.fixed = rg_matches[m_idx].fixed;
                            if (!all_valid && !sf.validity.RowIsValid(sj)) {
                                if (!filter_nonempty) {
                                    key.str_null = true;
                                    std::unordered_map<UnordGroupKey, size_t,
                                                       UnordGroupKeyHash>::iterator it =
                                        out_seed_map.find(key);
                                    if (it != out_seed_map.end()) out_counts[it->second] += 1ULL;
                                }
                            } else {
                                const string_t &sv = strs[sj];
                                const idx_t slen = sv.GetSize();
                                if (!filter_nonempty || slen > 0) {
                                    key.str_null = false;
                                    if (slen > 0) {
                                        key.str.assign(sv.GetData(), static_cast<size_t>(slen));
                                    }
                                    std::unordered_map<UnordGroupKey, size_t,
                                                       UnordGroupKeyHash>::iterator it =
                                        out_seed_map.find(key);
                                    if (it != out_seed_map.end()) out_counts[it->second] += 1ULL;
                                }
                            }
                            ++m_idx;
                        }
                    }
                    cur_lr = end_lr;
                    if (m_idx >= rg_matches.size()) break;
                }
            }
        }
    }

    emit_results(out_seeds, out_counts, 0u, out_k);
    if (std::getenv("TQEX_RES_STRING_GROUPED_TRACE")) {
        std::fprintf(stderr,
                     "TQEX_RES_STRING_GROUPED_UNORD_LIMIT path=p2_exact rows=%llu nint=%u "
                     "has_str=%d pr2_surv=%llu pr2_pruned=%u gpu_probe=%d\n",
                     static_cast<unsigned long long>(out_k), num_int_keys, has_str_key ? 1 : 0,
                     static_cast<unsigned long long>(pr2.surviving.size()),
                     static_cast<unsigned>(pr2.pruned_rgs), pass2_done ? 1 : 0);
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
    // 3. General unordered GROUP BY ... LIMIT K [OFFSET M] (strictly NO ORDER BY, NO HAVING)
    bool unord_has_str = false;
    if (TryGpuUnorderedGroupedLimit(ctx, p, state, out, dt, total_rows, store, unord_has_str)) {
        if (state.hook_state_ref) {
            if (unord_has_str) {
                state.hook_state_ref->RecordExecutionPath("fused",
                                                          "grouped_composite_string_count_topn");
            } else {
                state.hook_state_ref->RecordExecutionPath("fused", "grouped_fixed_count_topn");
            }
        }
        return true;
    }
    // 4. Composite (string + 0..2 int/minute) COUNT(*) Top-N / unordered LIMIT
    if (TryGpuCompositeStrCount(ctx, p, state, out, dt, total_rows, store)) {
        if (state.hook_state_ref) {
            state.hook_state_ref->RecordExecutionPath("fused", "grouped_composite_string_count_topn");
        }
        return true;
    }
    return false;
}

#endif // TQEX_PACKED_VARCHAR_130
