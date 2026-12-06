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

struct GpuStrGroupRowStartLess {
    bool operator()(const tqex::RowGroupInfo &a, uint64_t row_id) const {
        return (a.row_start + static_cast<uint64_t>(a.row_count)) <= row_id;
    }
};

static void GpuStrGroupMapRowIdsToRgs(const std::vector<tqex::RowGroupInfo> &sorted_rgs,
                                      const uint32_t *row_ids, uint32_t count,
                                      std::vector<tqex::RowGroupInfo> &out_rgs) {
    out_rgs.clear();
    if (sorted_rgs.empty() || !row_ids || count == 0u) {
        return;
    }
    std::vector<uint8_t> hit(sorted_rgs.size(), 0u);
    for (uint32_t i = 0u; i < count; ++i) {
        const uint64_t rid = static_cast<uint64_t>(row_ids[i]);
        std::vector<tqex::RowGroupInfo>::const_iterator it = std::lower_bound(
            sorted_rgs.begin(), sorted_rgs.end(), rid, GpuStrGroupRowStartLess());
        if (it != sorted_rgs.end() && rid >= it->row_start &&
            rid < it->row_start + static_cast<uint64_t>(it->row_count)) {
            hit[static_cast<size_t>(it - sorted_rgs.begin())] = 1u;
        }
    }
    for (size_t i = 0; i < sorted_rgs.size(); ++i) {
        if (hit[i] != 0u) {
            out_rgs.push_back(sorted_rgs[i]);
        }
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

    // Stage 1: Zero-pin RowGroup ZoneMap / StringStats pruning on pushed filters, <> '', and LIKEs.
    tqex::RowGroupCollectionView rg_view;
    tqex::RowGroupPruneResult pr;
    bool pruned_ok = false;
    {
        std::vector<StorageIndex> empty_cols;
        if (rg_view.Init(ctx.client, dt, empty_cols)) {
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

    bool all_full_resident =
        GpuStrGroupIsFullStrResident(store, th, total_rows, key_cidx) &&
        GpuStrGroupIsFullStrResident(store, th, total_rows, l1_cidx) &&
        (!sf_like2 || GpuStrGroupIsFullStrResident(store, th, total_rows, l2_cidx)) &&
        (num_min < 1 || GpuStrGroupIsFullStrResident(store, th, total_rows, m0_cidx)) &&
        (num_min < 2 || GpuStrGroupIsFullStrResident(store, th, total_rows, m1_cidx)) &&
        (dist_idx == DConstants::INVALID_INDEX ||
         GpuStrGroupIsFullFixedResident(store, th, total_rows, dist_cidx));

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

    // Stage 3: Strict cost-ordered predicate-first chaining:
    //   1) Load key_si (for key <> '') and l1_si (positive LIKE) concurrently as
    //      COL_VARCHAR_NATIVE_COMP via EnsureGpuVarcharNativeCompColumns.
    //   2) If secondary predicate/payload columns (l2, min0, min1, distinct) are not yet loaded,
    //      probe surviving row IDs on GPU over (key <> '' AND like1) first so payload columns on
    //      non-matching RowGroups are NEVER pinned or loaded when selectivity is high!
    //   3) Otherwise load ALL remaining compressed string & fixed columns concurrently via
    //      EnsureGpuMixedCompColumns and execute res_contains_grouped_agg.
    if (!executed) {
        std::vector<StorageIndex> primary_str_cols;
        primary_str_cols.push_back(key_si);
        if (l1_cidx != key_cidx) {
            primary_str_cols.push_back(l1_si);
        }
        if (!EnsureGpuVarcharNativeCompColumns(ctx.client, dt, th, total_rows, primary_str_cols,
                                               store)) {
            return false;
        }

        const bool has_unloaded_extra =
            (sf_like2 && l2_cidx != key_cidx && l2_cidx != l1_cidx &&
             !GpuStrGroupIsFullStrResident(store, th, total_rows, l2_cidx)) ||
            (num_min >= 1 && m0_cidx != key_cidx && m0_cidx != l1_cidx &&
             !GpuStrGroupIsFullStrResident(store, th, total_rows, m0_cidx)) ||
            (num_min >= 2 && m1_cidx != key_cidx && m1_cidx != l1_cidx &&
             !GpuStrGroupIsFullStrResident(store, th, total_rows, m1_cidx)) ||
            (dist_idx != DConstants::INVALID_INDEX &&
             !GpuStrGroupIsFullFixedResident(store, th, total_rows, dist_cidx));

        const bool skip_probe_negated_only = (sf_like1->negate != 0 && !sf_key);
        if (has_unloaded_extra && !skip_probe_negated_only && pruned_ok &&
            store->res_filtered_topn != nullptr && store->res_sparse_contains_grouped != nullptr) {
            const tqex_gpu_store::ColKey k_key = {th, total_rows, key_cidx, 0u};
            const tqex_gpu_store::ColKey l1_key = {th, total_rows, l1_cidx, 0u};
            if (store->has_col(k_key) == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP &&
                store->has_col(l1_key) == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
                static const uint32_t kProbeWindow = 1024u;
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
                pspec.num_order_keys = 1u;
                pspec.order_col_idx[0] = key_cidx;
                pspec.order_is_str[0] = 1;
                pspec.order_desc[0] = 0;
                pspec.window = kProbeWindow;

                std::vector<uint32_t> probe_rids(static_cast<size_t>(kProbeWindow), 0u);
                uint32_t probe_got = 0u;
                const int prc = store->res_filtered_topn(
                    &pspec, probe_rids.data(), &probe_got, tqex_gpu_store::kNoCol, nullptr,
                    nullptr);
                if (prc == 0 && probe_got == 0u) {
                    tqex::AddStorageRgPruned(static_cast<int64_t>(pr.surviving.size()));
                    out.SetCardinality(0);
                    return true;
                }
                if (prc == 0 && probe_got < kProbeWindow) {
                    std::vector<tqex::RowGroupInfo> active_rgs;
                    GpuStrGroupMapRowIdsToRgs(pr.surviving, probe_rids.data(), probe_got,
                                              active_rgs);
                    if (!active_rgs.empty() &&
                        (active_rgs.size() * 2u <= pr.total_rgs || active_rgs.size() <= 16u)) {
                        const size_t newly_pruned =
                            (pr.surviving.size() > active_rgs.size())
                                ? (pr.surviving.size() - active_rgs.size())
                                : 0u;
                        if (newly_pruned > 0u) {
                            tqex::AddStorageRgPruned(static_cast<int64_t>(newly_pruned));
                        }
                        executed = run_sparse_contains(active_rgs);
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
