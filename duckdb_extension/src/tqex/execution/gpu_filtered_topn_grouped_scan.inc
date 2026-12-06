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

static bool GpuFiltTopNIsFullFixedResident(const tqex_gpu_store::GpuColumnStoreAPI *store,
                                           uint64_t th, uint64_t total_rows, uint32_t cidx) {
    const tqex_gpu_store::ColKey key = {th, total_rows, cidx, 0u};
    const int32_t layout = store->has_col(key);
    return layout == tqex_gpu_store::COL_FIXED || layout == tqex_gpu_store::COL_FIXED_COMP;
}

static bool GpuFiltTopNIsFullStrResident(const tqex_gpu_store::GpuColumnStoreAPI *store,
                                         uint64_t th, uint64_t total_rows, uint32_t cidx) {
    const tqex_gpu_store::ColKey key = {th, total_rows, cidx, 0u};
    const int32_t layout = store->has_col(key);
    return layout == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP ||
           layout == tqex_gpu_store::COL_VARCHAR_DICT;
}

static bool GpuFiltTopNShouldUseSparse(uint32_t pruned_rgs, size_t surviving_rgs,
                                       uint32_t total_rgs, uint64_t surviving_rows,
                                       uint64_t total_rows) {
    (void)total_rgs;
    if (pruned_rgs == 0u || surviving_rgs == 0u) {
        return false;
    }
    return (surviving_rows * 2ULL <= total_rows) || (surviving_rgs <= 16u);
}

// Zero-pin RowGroup pruning using DuckDB StringStats metadata for string emptiness or LIKE bounds.
// Soundness: prunes only all-NULL RGs or RGs whose exact MaxStringLength proves 0 matching rows.
static void GpuFiltTopNPruneByStringStats(RowGroupCollection &coll, idx_t str_cidx,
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
                    // All rows in this RG are SQL NULL: <> '', LIKE, and NOT LIKE are all UNKNOWN.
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

static bool GpuFiltTopNFetchSingleFixedValue(ClientContext &ctx, DuckTableEntry &dt,
                                             StorageIndex col_si, const LogicalType &col_type,
                                             uint32_t row_id, bool &is_null_out,
                                             int64_t &val_out) {
    is_null_out = false;
    val_out = 0LL;
    try {
        vector<StorageIndex> cols;
        cols.push_back(col_si);
        vector<LogicalType> types;
        types.push_back(col_type);
        Vector rowid_vec(LogicalType::ROW_TYPE, 1u);
        FlatVector::GetData<row_t>(rowid_vec)[0] = static_cast<row_t>(row_id);
        auto &tx = DuckTransaction::Get(ctx, dt.catalog);
        ColumnFetchState fetch_state;
        DataChunk fetched;
        fetched.Initialize(ctx, types);
        dt.GetStorage().Fetch(tx, fetched, cols, rowid_vec, 1u, fetch_state);
        if (fetched.size() != 1u) {
            return false;
        }
        const Value v = fetched.GetValue(0, 0);
        if (v.IsNull()) {
            is_null_out = true;
            return true;
        }
        return TqexExtractIntConstant(v, val_out);
    } catch (...) {
        return false;
    }
}

static void GpuFiltTopNExtractRgIds(const std::vector<tqex::RowGroupInfo> &rgs,
                                    std::vector<uint32_t> &out_ids) {
    out_ids.clear();
    out_ids.reserve(rgs.size());
    for (size_t i = 0; i < rgs.size(); ++i) {
        out_ids.push_back(rgs[i].rg_idx);
    }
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
                                             idx_t slot, bool &saw_value_pred, int depth) {
    if (depth > 16) return false;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) return true;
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
            if (!GpuFiltTopNVerifyVarcharTableFilter(plan, *and_f.child_filters[i], slot,
                                                     local_val_pred, depth + 1)) {
                return false;
            }
        }
        // Only ignore IS_NOT_NULL when a non-null VARCHAR comparison/LIKE on the same slot already rejects NULLs.
        if (saw_not_null && !local_val_pred) return false;
        if (local_val_pred) saw_value_pred = true;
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
                saw_value_pred = true;
                return true;
            }
        }
        return false;
    }
    if (tf.filter_type == TableFilterType::EXPRESSION_FILTER) {
        for (size_t i = 0; i < plan.string_filters.size(); ++i) {
            const NativeStringFilterSpec &sf = plan.string_filters[i];
            if (sf.input_index == slot && sf.kind == TQEX_STRING_PREDICATE_LIKE) {
                saw_value_pred = true;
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
                bool saw_v = false;
                if (!GpuFiltTopNVerifyVarcharTableFilter(plan, *tf, slot, saw_v, 0)) return false;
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
    const uint32_t filter_cidx = static_cast<uint32_t>(filter_si.GetPrimaryIndex());
    const uint64_t th = TqexGpuTableHash(dt);

    // Zero-pin RowGroup ZoneMap pruning before loading any column blocks.
    tqex_gpu_store::ResFixedPred rp;
    std::memset(&rp, 0, sizeof(rp));
    rp.col_idx = filter_cidx;
    rp.op = pred.op;
    rp.in_count = pred.in_count;
    rp.vals[0] = pred.vals[0];

    tqex::RowGroupCollectionView rg_view;
    tqex::RowGroupPruneResult pr;
    bool pruned_ok = false;
    tqex::RgFilterPred rgp;
    if (tqex::RowGroupPruner::FromResFixedPred(rp, scan.output_types[pred.scan_slot], rgp)) {
        std::vector<tqex::RgFilterPred> rg_preds;
        rg_preds.push_back(rgp);
        pruned_ok = tqex::RowGroupPruner::PruneRowGroups(ctx.client, dt, rg_preds, rg_view, pr);
    }
    if (pruned_ok) {
        if (pr.pruned_rgs > 0u) {
            tqex::AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));
        }
        if (pr.surviving.empty()) {
            out.SetCardinality(0);
            return true;
        }
    }

    const bool full_resident = GpuFiltTopNIsFullFixedResident(store, th, total_rows, filter_cidx);
    plan.aggregate_backend.Wait();

    std::vector<uint32_t> row_ids(static_cast<size_t>(STANDARD_VECTOR_SIZE), 0u);
    uint32_t match_cnt = 0u;
    bool sparse_done = false;

    // Sparse-RG path when ZoneMap pruned RowGroups and full column is not yet resident.
    if (!full_resident && pruned_ok &&
        GpuFiltTopNShouldUseSparse(pr.pruned_rgs, pr.surviving.size(), pr.total_rgs,
                                   pr.surviving_rows, pr.total_rows) &&
        store->res_sparse_filtered_topn != nullptr) {
        if (EnsureGpuSparseRgFixed(ctx.client, *rg_view.Collection(), th, total_rows, filter_si,
                                   scan.output_types[pred.scan_slot], pr.surviving, store)) {
            static const uint32_t kSparsePointWindow = 1024u;
            tqex_gpu_store::ResFilteredTopNSpec sp_spec;
            std::memset(&sp_spec, 0, sizeof(sp_spec));
            sp_spec.table_hash = th;
            sp_spec.row_count = total_rows;
            sp_spec.like_col_idx = tqex_gpu_store::kNoCol;
            sp_spec.nonempty_str_col_idx = tqex_gpu_store::kNoCol;
            sp_spec.num_preds = 1u;
            sp_spec.preds[0] = rp;
            sp_spec.num_order_keys = 1u;
            sp_spec.order_col_idx[0] = filter_cidx;
            sp_spec.order_is_str[0] = 0;
            sp_spec.order_desc[0] = 0;
            sp_spec.window = kSparsePointWindow;

            std::vector<uint32_t> rg_ids;
            GpuFiltTopNExtractRgIds(pr.surviving, rg_ids);
            uint32_t sp_cnt = 0u;
            const int sp_rc = store->res_sparse_filtered_topn(
                &sp_spec, rg_ids.data(), static_cast<uint32_t>(rg_ids.size()), row_ids.data(),
                &sp_cnt, tqex_gpu_store::kNoCol, nullptr, nullptr);
            if (GpuFiltTopNTraceEnabled()) {
                std::fprintf(stderr,
                             "TQEX_RES_FILTERED_TOPN_TRACE op=point_select_sparse rc=%d "
                             "matches=%u surv_rgs=%llu pruned_rgs=%u\n",
                             sp_rc, static_cast<unsigned>(sp_cnt),
                             static_cast<unsigned long long>(pr.surviving.size()),
                             static_cast<unsigned>(pr.pruned_rgs));
            }
            if (sp_rc == 0 && sp_cnt < kSparsePointWindow) {
                match_cnt = sp_cnt;
                sparse_done = true;
            }
        }
    }

    if (!sparse_done) {
        if (!EnsureGpuFixedCompColumn(ctx.client, dt, th, total_rows, filter_si,
                                      scan.output_types[pred.scan_slot], store)) {
            return false;
        }
        const int rc = store->res_point_select_i64(
            th, total_rows, filter_cidx, pred.vals[0],
            static_cast<uint32_t>(STANDARD_VECTOR_SIZE), row_ids.data(), &match_cnt);
        if (GpuFiltTopNTraceEnabled()) {
            std::fprintf(stderr, "TQEX_RES_FILTERED_TOPN_TRACE op=point_select rc=%d matches=%u\n",
                         rc, static_cast<unsigned>(match_cnt));
        }
        if (rc != 0) return false;
    }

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

    // Resolve all storage indices upfront and populate spec before any I/O.
    const uint64_t th = TqexGpuTableHash(dt);
    tqex_gpu_store::ResFilteredTopNSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.table_hash = th;
    spec.row_count = total_rows;
    spec.like_col_idx = tqex_gpu_store::kNoCol;
    spec.nonempty_str_col_idx = tqex_gpu_store::kNoCol;
    spec.num_preds = static_cast<uint32_t>(pset.fixed_preds.size());
    spec.num_order_keys = static_cast<uint32_t>(plan.ordered_sort_keys.size());
    spec.window = window;

    StorageIndex like_si;
    StorageIndex ne_si;
    StorageIndex pred_si[4];
    StorageIndex ord_si[2];

    if (pset.has_like) {
        like_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.like_slot]);
        spec.like_col_idx = static_cast<uint32_t>(like_si.GetPrimaryIndex());
        spec.like_lit = pset.like_lit.empty() ? nullptr : pset.like_lit.data();
        spec.like_len = static_cast<uint32_t>(pset.like_lit.size());
        spec.like_negate = pset.like_negate;
    }
    if (pset.has_nonempty_str) {
        ne_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.nonempty_str_slot]);
        spec.nonempty_str_col_idx = static_cast<uint32_t>(ne_si.GetPrimaryIndex());
    }
    for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
        const GpuFiltTopNPredItem &pr_item = pset.fixed_preds[p];
        pred_si[p] = ResolveLateFetchStorageIndex(dt, scan.column_ids[pr_item.scan_slot]);
        spec.preds[p].col_idx = static_cast<uint32_t>(pred_si[p].GetPrimaryIndex());
        spec.preds[p].op = pr_item.op;
        spec.preds[p].in_count = pr_item.in_count;
        for (int k = 0; k < 8; ++k) spec.preds[p].vals[k] = pr_item.vals[k];
    }
    for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
        const NativeOrderedSortKeySpec &key = plan.ordered_sort_keys[k];
        ord_si[k] = ResolveLateFetchStorageIndex(dt, scan.column_ids[key.source_index]);
        const bool is_str = (key.type.id() == LogicalTypeId::VARCHAR);
        spec.order_col_idx[k] = static_cast<uint32_t>(ord_si[k].GetPrimaryIndex());
        spec.order_is_str[k] = is_str ? 1 : 0;
        spec.order_desc[k] = key.order_type ? 1 : 0;
    }
    const uint32_t emit_col_idx = direct_single_str
                                      ? static_cast<uint32_t>(emit_str_si.GetPrimaryIndex())
                                      : tqex_gpu_store::kNoCol;

    // Zero-pin RowGroup ZoneMap pruning on fixed predicates and string metadata.
    std::vector<tqex::RgFilterPred> rg_preds;
    rg_preds.reserve(pset.fixed_preds.size());
    for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
        tqex::RgFilterPred rgp;
        if (tqex::RowGroupPruner::FromResFixedPred(
                spec.preds[p], scan.output_types[pset.fixed_preds[p].scan_slot], rgp)) {
            rg_preds.push_back(rgp);
        }
    }
    tqex::RowGroupCollectionView rg_view;
    tqex::RowGroupPruneResult pr;
    const bool pruned_ok = tqex::RowGroupPruner::PruneRowGroups(ctx.client, dt, rg_preds, rg_view, pr);
    if (pruned_ok) {
        uint32_t total_pruned = pr.pruned_rgs;
        if (pset.has_nonempty_str && !pr.surviving.empty()) {
            uint32_t ne_pruned = 0u;
            GpuFiltTopNPruneByStringStats(*rg_view.Collection(), ne_si.GetPrimaryIndex(),
                                          true, 0u, false, pr.surviving, pr.surviving_rows,
                                          ne_pruned);
            total_pruned += ne_pruned;
        }
        if (pset.has_like && !pr.surviving.empty()) {
            uint32_t lk_pruned = 0u;
            const uint32_t min_len =
                (pset.like_negate == 0) ? static_cast<uint32_t>(pset.like_lit.size()) : 0u;
            GpuFiltTopNPruneByStringStats(*rg_view.Collection(), like_si.GetPrimaryIndex(),
                                          false, min_len, pset.like_negate != 0, pr.surviving,
                                          pr.surviving_rows, lk_pruned);
            total_pruned += lk_pruned;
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

    // Check whether every required column is already resident in the full GPU column store.
    bool all_full_resident = true;
    for (size_t p = 0; p < pset.fixed_preds.size() && all_full_resident; ++p) {
        if (!GpuFiltTopNIsFullFixedResident(store, th, total_rows, spec.preds[p].col_idx)) {
            all_full_resident = false;
        }
    }
    for (size_t k = 0; k < plan.ordered_sort_keys.size() && all_full_resident; ++k) {
        if (spec.order_is_str[k]) {
            if (!GpuFiltTopNIsFullStrResident(store, th, total_rows, spec.order_col_idx[k])) {
                all_full_resident = false;
            }
        } else {
            if (!GpuFiltTopNIsFullFixedResident(store, th, total_rows, spec.order_col_idx[k])) {
                all_full_resident = false;
            }
        }
    }
    if (all_full_resident && pset.has_like &&
        !GpuFiltTopNIsFullStrResident(store, th, total_rows, spec.like_col_idx)) {
        all_full_resident = false;
    }
    if (all_full_resident && pset.has_nonempty_str &&
        !GpuFiltTopNIsFullStrResident(store, th, total_rows, spec.nonempty_str_col_idx)) {
        all_full_resident = false;
    }
    if (all_full_resident && direct_single_str &&
        !GpuFiltTopNIsFullStrResident(store, th, total_rows, emit_col_idx)) {
        all_full_resident = false;
    }

    plan.aggregate_backend.Wait();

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

    std::vector<uint32_t> row_ids(static_cast<size_t>(window), 0u);
    uint32_t got_count = 0u;
    bool executed_sparse = false;
    bool use_direct_emitted_strs = false;

    // Helper: load non-full-resident columns for a specific RG slice into GpuSparseRgCache.
    // Ensures at least one anchor column is present in sparse_rgs so ResolveRgBounds succeeds.
    auto load_sparse_topn_slice = [&](const std::vector<tqex::RowGroupInfo> &rg_slice,
                                      bool load_emit_str) -> bool {
        RowGroupCollection &coll = *rg_view.Collection();
        std::unordered_set<uint32_t> loaded_fixed;
        std::unordered_set<uint32_t> loaded_str;
        bool uploaded_any_sparse = false;

        auto ensure_f = [&](StorageIndex si, const LogicalType &lt, bool force_sparse) -> bool {
            const uint32_t cidx = static_cast<uint32_t>(si.GetPrimaryIndex());
            if (!loaded_fixed.insert(cidx).second) {
                return true;
            }
            if (!force_sparse && GpuFiltTopNIsFullFixedResident(store, th, total_rows, cidx)) {
                return true;
            }
            if (!EnsureGpuSparseRgFixed(ctx.client, coll, th, total_rows, si, lt, rg_slice, store)) {
                return false;
            }
            uploaded_any_sparse = true;
            return true;
        };
        auto ensure_s = [&](StorageIndex si, bool force_sparse) -> bool {
            const uint32_t cidx = static_cast<uint32_t>(si.GetPrimaryIndex());
            if (!loaded_str.insert(cidx).second) {
                return true;
            }
            if (!force_sparse && GpuFiltTopNIsFullStrResident(store, th, total_rows, cidx)) {
                return true;
            }
            if (!EnsureGpuSparseRgVarchar(ctx.client, coll, th, total_rows, si, rg_slice, store)) {
                return false;
            }
            uploaded_any_sparse = true;
            return true;
        };

        for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
            if (!ensure_f(pred_si[p], scan.output_types[pset.fixed_preds[p].scan_slot], false)) {
                return false;
            }
        }
        for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
            if (spec.order_is_str[k]) {
                if (!ensure_s(ord_si[k], false)) return false;
            } else {
                if (!ensure_f(ord_si[k], plan.ordered_sort_keys[k].type, false)) return false;
            }
        }
        if (pset.has_nonempty_str && !ensure_s(ne_si, false)) return false;
        if (pset.has_like && !ensure_s(like_si, false)) return false;
        if (load_emit_str && direct_single_str && !ensure_s(emit_str_si, false)) return false;

        if (!uploaded_any_sparse) {
            if (spec.order_is_str[0]) {
                if (!EnsureGpuSparseRgVarchar(ctx.client, coll, th, total_rows, ord_si[0],
                                              rg_slice, store)) {
                    return false;
                }
            } else {
                if (!EnsureGpuSparseRgFixed(ctx.client, coll, th, total_rows, ord_si[0],
                                            plan.ordered_sort_keys[0].type, rg_slice, store)) {
                    return false;
                }
            }
        }
        return true;
    };

    // Path A: Fixed/temporal primary ORDER BY -> Top-K ZoneMap-ordered progressive sparse-RG scan!
    if (spec.order_is_str[0] == 0 && !all_full_resident && pruned_ok &&
        store->res_sparse_filtered_topn != nullptr) {
        const bool ord0_desc = (plan.ordered_sort_keys[0].order_type != 0);
        const bool ord0_nulls_first = (plan.ordered_sort_keys[0].null_order != 0);
        if (tqex::RowGroupPruner::OrderRowGroupsForTopK(
                *rg_view.Collection(), ord_si[0].GetPrimaryIndex(),
                plan.ordered_sort_keys[0].type, ord0_desc, ord0_nulls_first, pr.surviving)) {
            std::vector<tqex::RowGroupInfo> carry_rgs;
            std::vector<tqex::RowGroupInfo> active_rgs;
            std::vector<uint32_t> active_rg_ids;
            size_t loaded_end = 0u;
            size_t upper_bound_end = pr.surviving.size();

            // Check whether a leading prefix of pr.surviving is ALREADY resident in
            // GpuSparseRgCache for all required non-full-resident columns (order keys + predicates).
            // On Cold (cached_prefix_len == 0), start at batch_sz = 1 for minimal I/O; on Hot,
            // process the entire resident prefix in ONE single res_sparse_filtered_topn call!
            size_t cached_prefix_len = 0u;
            if (store->has_sparse_rg != nullptr) {
                struct SparseReqCol {
                    uint32_t cidx;
                    int32_t layout;
                };
                std::vector<SparseReqCol> req_cols;
                std::unordered_set<uint32_t> req_seen;
                auto add_req_fixed = [&](uint32_t cidx) {
                    if (!req_seen.insert(cidx).second) return;
                    if (GpuFiltTopNIsFullFixedResident(store, th, total_rows, cidx)) return;
                    SparseReqCol rc_item;
                    rc_item.cidx = cidx;
                    rc_item.layout = tqex_gpu_store::COL_FIXED_COMP;
                    req_cols.push_back(rc_item);
                };
                auto add_req_str = [&](uint32_t cidx) {
                    if (!req_seen.insert(cidx).second) return;
                    if (GpuFiltTopNIsFullStrResident(store, th, total_rows, cidx)) return;
                    SparseReqCol rc_item;
                    rc_item.cidx = cidx;
                    rc_item.layout = tqex_gpu_store::COL_VARCHAR_NATIVE_COMP;
                    req_cols.push_back(rc_item);
                };
                for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
                    add_req_fixed(spec.preds[p].col_idx);
                }
                for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
                    if (spec.order_is_str[k]) {
                        add_req_str(spec.order_col_idx[k]);
                    } else {
                        add_req_fixed(spec.order_col_idx[k]);
                    }
                }
                if (pset.has_nonempty_str) add_req_str(spec.nonempty_str_col_idx);
                if (pset.has_like) add_req_str(spec.like_col_idx);
                if (req_cols.empty()) {
                    SparseReqCol anchor;
                    anchor.cidx = spec.order_col_idx[0];
                    anchor.layout = tqex_gpu_store::COL_FIXED_COMP;
                    req_cols.push_back(anchor);
                }

                for (size_t i = 0; i < upper_bound_end; ++i) {
                    const uint32_t rg_idx = pr.surviving[i].rg_idx;
                    bool all_cached = true;
                    for (size_t c = 0; c < req_cols.size(); ++c) {
                        if (store->has_sparse_rg(th, total_rows, req_cols[c].cidx, rg_idx) !=
                            req_cols[c].layout) {
                            all_cached = false;
                            break;
                        }
                    }
                    if (!all_cached) {
                        break;
                    }
                    ++cached_prefix_len;
                }
            }

            bool first_cached_batch = (cached_prefix_len > 0u);
            size_t batch_sz = first_cached_batch ? cached_prefix_len : 1u;
            bool prog_ok = true;

            while (loaded_end < upper_bound_end) {
                const size_t next_end = std::min<size_t>(upper_bound_end, loaded_end + batch_sz);
                std::vector<tqex::RowGroupInfo> batch_slice(
                    pr.surviving.begin() + static_cast<std::ptrdiff_t>(loaded_end),
                    pr.surviving.begin() + static_cast<std::ptrdiff_t>(next_end));

                if (!load_sparse_topn_slice(batch_slice, false)) {
                    prog_ok = false;
                    break;
                }

                active_rgs = carry_rgs;
                std::unordered_set<uint32_t> active_seen;
                active_seen.reserve(active_rgs.size() + batch_slice.size());
                for (size_t i = 0; i < active_rgs.size(); ++i) {
                    active_seen.insert(active_rgs[i].rg_idx);
                }
                for (size_t i = 0; i < batch_slice.size(); ++i) {
                    if (active_seen.insert(batch_slice[i].rg_idx).second) {
                        active_rgs.push_back(batch_slice[i]);
                    }
                }
                GpuFiltTopNExtractRgIds(active_rgs, active_rg_ids);

                got_count = 0u;
                const int sp_rc = store->res_sparse_filtered_topn(
                    &spec, active_rg_ids.data(), static_cast<uint32_t>(active_rg_ids.size()),
                    row_ids.data(), &got_count, tqex_gpu_store::kNoCol, nullptr, nullptr);
                if (sp_rc != 0) {
                    prog_ok = false;
                    break;
                }

                loaded_end = next_end;
                if (loaded_end >= upper_bound_end) {
                    const size_t topk_pruned = pr.surviving.size() - loaded_end;
                    if (topk_pruned > 0u) {
                        tqex::AddStorageRgPruned(static_cast<int64_t>(topk_pruned));
                    }
                    executed_sparse = true;
                    break;
                }

                // Strict tie-safe Top-K early termination & horizon tightening against ordered RGs.
                if (got_count >= window) {
                    bool kth_is_null = false;
                    int64_t kth_val = 0LL;
                    if (GpuFiltTopNFetchSingleFixedValue(
                            ctx.client, dt, ord_si[0], plan.ordered_sort_keys[0].type,
                            row_ids[static_cast<size_t>(window - 1u)], kth_is_null, kth_val)) {
                        // Because OrderRowGroupsForTopK orders RGs monotonically and adding rows can
                        // only improve kth_val, any RG where CanTerminateTopKBeforeRowGroup is true
                        // (and all subsequent RGs) can never contribute to the final Top-K.
                        size_t term_idx = loaded_end;
                        while (term_idx < upper_bound_end &&
                               !tqex::RowGroupPruner::CanTerminateTopKBeforeRowGroup(
                                   static_cast<uint64_t>(got_count), static_cast<uint64_t>(window),
                                   kth_is_null, kth_val, pr.surviving[term_idx], ord0_desc,
                                   ord0_nulls_first)) {
                            ++term_idx;
                        }
                        if (term_idx < upper_bound_end) {
                            upper_bound_end = term_idx;
                        }
                        if (loaded_end >= upper_bound_end) {
                            const size_t topk_pruned = pr.surviving.size() - loaded_end;
                            if (topk_pruned > 0u) {
                                tqex::AddStorageRgPruned(static_cast<int64_t>(topk_pruned));
                            }
                            executed_sparse = true;
                            break;
                        }
                    }
                }

                // Bail out to full-column compressed scan if ZoneMaps overlap across many RGs.
                if (loaded_end >= 128u && (upper_bound_end - loaded_end) > 128u) {
                    prog_ok = false;
                    break;
                }

                // Keep only RGs that contributed at least one row to the current Top-K window.
                carry_rgs.clear();
                std::unordered_set<uint32_t> kept_rg_idxs;
                for (uint32_t i = 0u; i < got_count; ++i) {
                    const uint64_t rid = static_cast<uint64_t>(row_ids[static_cast<size_t>(i)]);
                    for (size_t a = 0; a < active_rgs.size(); ++a) {
                        const tqex::RowGroupInfo &ri = active_rgs[a];
                        if (rid >= ri.row_start && rid < ri.row_start + ri.row_count) {
                            if (kept_rg_idxs.insert(ri.rg_idx).second) {
                                carry_rgs.push_back(ri);
                            }
                            break;
                        }
                    }
                }
                if (first_cached_batch) {
                    first_cached_batch = false;
                    batch_sz = 1u;
                } else {
                    batch_sz = std::min<size_t>(batch_sz * 2u, 64u);
                }
            }
            if (GpuFiltTopNTraceEnabled() && executed_sparse) {
                std::fprintf(stderr,
                             "TQEX_RES_FILTERED_TOPN_TRACE op=filtered_topn_sparse_topk got=%u "
                             "scanned_rgs=%llu total_surv=%llu\n",
                             static_cast<unsigned>(got_count),
                             static_cast<unsigned long long>(loaded_end),
                             static_cast<unsigned long long>(pr.surviving.size()));
            }
            (void)prog_ok;
        }
    }

    // Path B: String primary ORDER BY with selective ZoneMap RG pruning -> sparse-RG Top-N.
    if (!executed_sparse && spec.order_is_str[0] != 0 && !all_full_resident && pruned_ok &&
        GpuFiltTopNShouldUseSparse(pr.pruned_rgs, pr.surviving.size(), pr.total_rgs,
                                   pr.surviving_rows, pr.total_rows) &&
        store->res_sparse_filtered_topn != nullptr) {
        if (load_sparse_topn_slice(pr.surviving, direct_single_str)) {
            std::vector<uint32_t> rg_ids;
            GpuFiltTopNExtractRgIds(pr.surviving, rg_ids);
            emitted_strs.clear();
            got_count = 0u;
            const int sp_rc = store->res_sparse_filtered_topn(
                &spec, rg_ids.data(), static_cast<uint32_t>(rg_ids.size()),
                row_ids.data(), &got_count,
                direct_single_str ? emit_col_idx : tqex_gpu_store::kNoCol,
                direct_single_str ? static_cast<tqex_gpu_store::ResTopNStrEmitFn>(str_cb) : nullptr,
                direct_single_str ? static_cast<void *>(&emitted_strs) : nullptr);
            if (sp_rc == 0) {
                executed_sparse = true;
                use_direct_emitted_strs = direct_single_str;
            }
        }
    }

    // Path C: Full-column compressed path (EnsureGpuFixedCompColumns + EnsureGpuVarcharNativeCompColumn).
    if (!executed_sparse) {
        std::vector<GpuFixedCompColSpec> fixed_specs;
        for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
            fixed_specs.push_back(
                GpuFixedCompColSpec(pred_si[p], scan.output_types[pset.fixed_preds[p].scan_slot]));
        }
        for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
            if (!spec.order_is_str[k]) {
                fixed_specs.push_back(GpuFixedCompColSpec(ord_si[k], plan.ordered_sort_keys[k].type));
            }
        }
        std::vector<StorageIndex> str_cols;
        if (pset.has_like) str_cols.push_back(like_si);
        if (pset.has_nonempty_str) str_cols.push_back(ne_si);
        for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
            if (spec.order_is_str[k]) str_cols.push_back(ord_si[k]);
        }
        if (direct_single_str) str_cols.push_back(emit_str_si);

        if (!EnsureGpuMixedCompColumns(ctx.client, dt, th, total_rows, fixed_specs, str_cols,
                                       store)) {
            return false;
        }

        // If string primary ORDER BY uses COL_VARCHAR_NATIVE_COMP, NativeVarcharFilteredTopN
        // requires companion string columns in the same query to also be COL_VARCHAR_NATIVE_COMP.
        if (spec.order_is_str[0] != 0) {
            const tqex_gpu_store::ColKey ord0_key = {th, total_rows, spec.order_col_idx[0], 0u};
            if (store->has_col(ord0_key) == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
                std::unordered_set<uint32_t> upgraded;
                for (size_t i = 0; i < str_cols.size(); ++i) {
                    const uint32_t cidx = static_cast<uint32_t>(str_cols[i].GetPrimaryIndex());
                    if (!upgraded.insert(cidx).second) continue;
                    const tqex_gpu_store::ColKey sk = {th, total_rows, cidx, 0u};
                    if (store->has_col(sk) != tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
                        if (!EnsureGpuVarcharNativeCompColumn(ctx.client, dt, th, total_rows,
                                                              str_cols[i], store, false)) {
                            return false;
                        }
                    }
                }
            }
        }

        const bool skip_rowids = (direct_single_str && spec.num_order_keys == 1u &&
                                  spec.order_is_str[0] == 1 && emit_col_idx == spec.order_col_idx[0]);
        emitted_strs.clear();
        got_count = 0u;
        const int rc = store->res_filtered_topn(
            &spec,
            skip_rowids ? nullptr : row_ids.data(),
            &got_count,
            direct_single_str ? emit_col_idx : tqex_gpu_store::kNoCol,
            direct_single_str ? static_cast<tqex_gpu_store::ResTopNStrEmitFn>(str_cb) : nullptr,
            direct_single_str ? static_cast<void *>(&emitted_strs) : nullptr);
        if (GpuFiltTopNTraceEnabled()) {
            std::fprintf(stderr,
                         "TQEX_RES_FILTERED_TOPN_TRACE op=filtered_topn rc=%d got=%u ord0_str=%d "
                         "nkeys=%u like=%d ne=%d skip_rids=%d\n",
                         rc, static_cast<unsigned>(got_count), static_cast<int>(spec.order_is_str[0]),
                         static_cast<unsigned>(spec.num_order_keys),
                         static_cast<int>(spec.like_col_idx != tqex_gpu_store::kNoCol),
                         static_cast<int>(spec.nonempty_str_col_idx != tqex_gpu_store::kNoCol),
                         static_cast<int>(skip_rowids));
        }
        if (rc != 0) return false;
        use_direct_emitted_strs = direct_single_str;
    }

    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(plan.ordered_offset),
                                        static_cast<idx_t>(got_count));
    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(plan.ordered_limit),
                                      static_cast<idx_t>(got_count));
    const idx_t out_n = end - begin;
    if (out_n == 0) {
        out.SetCardinality(0);
        return true;
    }

    if (use_direct_emitted_strs) {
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

    // Resolve all storage indices upfront and populate spec before any I/O.
    const uint64_t th = TqexGpuTableHash(dt);
    tqex_gpu_store::ResSelectiveGroupSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.table_hash = th;
    spec.row_count = total_rows;
    spec.num_preds = static_cast<uint32_t>(pset.fixed_preds.size());
    spec.nonempty_str_col_idx = tqex_gpu_store::kNoCol;
    spec.num_int_keys = num_int_keys;
    spec.num_str_keys = num_str_keys;
    spec.has_case_str0 = has_case ? 1 : 0;
    spec.order_by_key0_asc = order_by_key0_asc;
    spec.limit = static_cast<uint32_t>(plan.grouped_limit);
    spec.offset = static_cast<uint32_t>(plan.grouped_offset);

    StorageIndex pred_si[8];
    StorageIndex ne_si;
    StorageIndex int_key_si[3];
    StorageIndex str_key_si[2];
    StorageIndex case_c0_si;
    StorageIndex case_c1_si;

    for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
        const GpuFiltTopNPredItem &pr_item = pset.fixed_preds[p];
        pred_si[p] = ResolveLateFetchStorageIndex(dt, scan.column_ids[pr_item.scan_slot]);
        spec.preds[p].col_idx = static_cast<uint32_t>(pred_si[p].GetPrimaryIndex());
        spec.preds[p].op = pr_item.op;
        spec.preds[p].in_count = pr_item.in_count;
        for (int k = 0; k < 8; ++k) spec.preds[p].vals[k] = pr_item.vals[k];
    }
    if (pset.has_nonempty_str) {
        ne_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.nonempty_str_slot]);
        spec.nonempty_str_col_idx = static_cast<uint32_t>(ne_si.GetPrimaryIndex());
    }
    for (uint32_t k = 0u; k < num_int_keys; ++k) {
        int_key_si[k] = ResolveLateFetchStorageIndex(dt, scan.column_ids[int_key_slots[k]]);
        spec.int_key_col_idx[k] = static_cast<uint32_t>(int_key_si[k].GetPrimaryIndex());
        spec.int_key_transform[k] = int_key_tr[k];
    }
    for (uint32_t k = 0u; k < num_str_keys; ++k) {
        str_key_si[k] = ResolveLateFetchStorageIndex(dt, scan.column_ids[str_key_slots[k]]);
        spec.str_key_col_idx[k] = static_cast<uint32_t>(str_key_si[k].GetPrimaryIndex());
    }
    if (has_case) {
        case_c0_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[case_c0_slot]);
        case_c1_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[case_c1_slot]);
        spec.case_col0 = static_cast<uint32_t>(case_c0_si.GetPrimaryIndex());
        spec.case_val0 = case_val0;
        spec.case_col1 = static_cast<uint32_t>(case_c1_si.GetPrimaryIndex());
        spec.case_val1 = case_val1;
    }

    // Zero-pin RowGroup ZoneMap pruning on fixed predicates (and optional <> '' string stats) first!
    std::vector<tqex::RgFilterPred> rg_preds;
    rg_preds.reserve(pset.fixed_preds.size());
    for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
        tqex::RgFilterPred rgp;
        if (tqex::RowGroupPruner::FromResFixedPred(
                spec.preds[p], scan.output_types[pset.fixed_preds[p].scan_slot], rgp)) {
            rg_preds.push_back(rgp);
        }
    }
    tqex::RowGroupCollectionView rg_view;
    tqex::RowGroupPruneResult pr;
    const bool pruned_ok = tqex::RowGroupPruner::PruneRowGroups(ctx.client, dt, rg_preds, rg_view, pr);
    if (pruned_ok) {
        uint32_t total_pruned = pr.pruned_rgs;
        if (pset.has_nonempty_str && !pr.surviving.empty()) {
            uint32_t ne_pruned = 0u;
            GpuFiltTopNPruneByStringStats(*rg_view.Collection(), ne_si.GetPrimaryIndex(),
                                          true, 0u, false, pr.surviving, pr.surviving_rows,
                                          ne_pruned);
            total_pruned += ne_pruned;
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

    bool all_full_resident = true;
    for (size_t p = 0; p < pset.fixed_preds.size() && all_full_resident; ++p) {
        if (!GpuFiltTopNIsFullFixedResident(store, th, total_rows, spec.preds[p].col_idx)) {
            all_full_resident = false;
        }
    }
    if (all_full_resident && pset.has_nonempty_str &&
        !GpuFiltTopNIsFullStrResident(store, th, total_rows, spec.nonempty_str_col_idx)) {
        all_full_resident = false;
    }
    for (uint32_t k = 0u; k < num_int_keys && all_full_resident; ++k) {
        if (!GpuFiltTopNIsFullFixedResident(store, th, total_rows, spec.int_key_col_idx[k])) {
            all_full_resident = false;
        }
    }
    for (uint32_t k = 0u; k < num_str_keys && all_full_resident; ++k) {
        if (!GpuFiltTopNIsFullStrResident(store, th, total_rows, spec.str_key_col_idx[k])) {
            all_full_resident = false;
        }
    }
    if (all_full_resident && has_case &&
        (!GpuFiltTopNIsFullFixedResident(store, th, total_rows, spec.case_col0) ||
         !GpuFiltTopNIsFullFixedResident(store, th, total_rows, spec.case_col1))) {
        all_full_resident = false;
    }

    plan.aggregate_backend.Wait();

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

    bool executed_sparse = false;

    // Predicate-first fixed-column probe before loading heavy unloaded string columns:
    // If ZoneMaps left many RGs surviving (e.g., unsorted equality/range filter) and >= 1 required
    // string column is not yet cached, evaluate the cheap fixed predicates on GPU first.
    // When 0 rows match -> return empty with ZERO string I/O; when < 1024 rows match -> restrict
    // `pr.surviving` to ONLY the exact matching RGs so payload strings on empty RGs are never pinned!
    if (!all_full_resident && pruned_ok && pr.surviving.size() > 8u &&
        (num_str_keys > 0u || pset.has_nonempty_str) && pset.fixed_preds.size() <= 4u &&
        store->res_filtered_topn != nullptr && store->res_sparse_selective_grouped != nullptr) {
        auto str_col_missing_for_rgs = [&](uint32_t cidx) -> bool {
            if (GpuFiltTopNIsFullStrResident(store, th, total_rows, cidx)) return false;
            if (!store->has_sparse_rg) return true;
            for (size_t i = 0; i < pr.surviving.size(); ++i) {
                if (store->has_sparse_rg(th, total_rows, cidx, pr.surviving[i].rg_idx) == 0) {
                    return true;
                }
            }
            return false;
        };
        bool has_unloaded_str = false;
        if (pset.has_nonempty_str && str_col_missing_for_rgs(spec.nonempty_str_col_idx)) {
            has_unloaded_str = true;
        }
        for (uint32_t k = 0u; k < num_str_keys && !has_unloaded_str; ++k) {
            if (str_col_missing_for_rgs(spec.str_key_col_idx[k])) {
                has_unloaded_str = true;
            }
        }

        if (has_unloaded_str) {
            const bool probe_sparse =
                GpuFiltTopNShouldUseSparse(pr.pruned_rgs, pr.surviving.size(), pr.total_rgs,
                                           pr.surviving_rows, pr.total_rows) &&
                store->res_sparse_filtered_topn != nullptr;
            bool probe_loaded = false;
            std::vector<uint32_t> probe_rg_ids;
            if (probe_sparse) {
                RowGroupCollection &coll = *rg_view.Collection();
                std::unordered_set<uint32_t> pseen;
                bool any_sp = false;
                probe_loaded = true;
                for (size_t p = 0; p < pset.fixed_preds.size() && probe_loaded; ++p) {
                    const uint32_t cid = spec.preds[p].col_idx;
                    if (!pseen.insert(cid).second) continue;
                    if (GpuFiltTopNIsFullFixedResident(store, th, total_rows, cid)) continue;
                    if (!EnsureGpuSparseRgFixed(ctx.client, coll, th, total_rows, pred_si[p],
                                                scan.output_types[pset.fixed_preds[p].scan_slot],
                                                pr.surviving, store)) {
                        probe_loaded = false;
                        break;
                    }
                    any_sp = true;
                }
                if (probe_loaded && !any_sp) {
                    probe_loaded = EnsureGpuSparseRgFixed(
                        ctx.client, coll, th, total_rows, pred_si[0],
                        scan.output_types[pset.fixed_preds[0].scan_slot], pr.surviving, store);
                }
                if (probe_loaded) {
                    GpuFiltTopNExtractRgIds(pr.surviving, probe_rg_ids);
                }
            } else {
                std::vector<GpuFixedCompColSpec> pred_specs;
                for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
                    pred_specs.push_back(GpuFixedCompColSpec(
                        pred_si[p], scan.output_types[pset.fixed_preds[p].scan_slot]));
                }
                probe_loaded =
                    EnsureGpuFixedCompColumns(ctx.client, dt, th, total_rows, pred_specs, store);
            }

            if (probe_loaded) {
                static const uint32_t kSelProbeWindow = 1024u;
                tqex_gpu_store::ResFilteredTopNSpec pspec;
                std::memset(&pspec, 0, sizeof(pspec));
                pspec.table_hash = th;
                pspec.row_count = total_rows;
                pspec.like_col_idx = tqex_gpu_store::kNoCol;
                pspec.nonempty_str_col_idx = tqex_gpu_store::kNoCol;
                pspec.num_preds = static_cast<uint32_t>(pset.fixed_preds.size());
                for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
                    pspec.preds[p] = spec.preds[p];
                }
                pspec.num_order_keys = 1u;
                pspec.order_col_idx[0] = spec.preds[0].col_idx;
                pspec.order_is_str[0] = 0;
                pspec.order_desc[0] = 0;
                pspec.window = kSelProbeWindow;

                std::vector<uint32_t> probe_rids(static_cast<size_t>(kSelProbeWindow), 0u);
                uint32_t probe_got = 0u;
                const int prc =
                    probe_sparse
                        ? store->res_sparse_filtered_topn(
                              &pspec, probe_rg_ids.data(),
                              static_cast<uint32_t>(probe_rg_ids.size()), probe_rids.data(),
                              &probe_got, tqex_gpu_store::kNoCol, nullptr, nullptr)
                        : store->res_filtered_topn(&pspec, probe_rids.data(), &probe_got,
                                                   tqex_gpu_store::kNoCol, nullptr, nullptr);
                if (prc == 0 && probe_got == 0u) {
                    tqex::AddStorageRgPruned(static_cast<int64_t>(pr.surviving.size()));
                    out.SetCardinality(0);
                    return true;
                }
                if (prc == 0 && probe_got < kSelProbeWindow) {
                    std::unordered_set<uint32_t> hit_rgs;
                    std::vector<tqex::RowGroupInfo> narrowed;
                    uint64_t narrowed_rows = 0ULL;
                    for (uint32_t i = 0u; i < probe_got; ++i) {
                        const uint64_t rid = static_cast<uint64_t>(probe_rids[static_cast<size_t>(i)]);
                        size_t lo = 0u;
                        size_t hi = pr.surviving.size();
                        while (lo < hi) {
                            const size_t mid = lo + (hi - lo) / 2u;
                            if (rid < pr.surviving[mid].row_start) {
                                hi = mid;
                            } else if (rid >= pr.surviving[mid].row_start + pr.surviving[mid].row_count) {
                                lo = mid + 1u;
                            } else {
                                if (hit_rgs.insert(pr.surviving[mid].rg_idx).second) {
                                    narrowed.push_back(pr.surviving[mid]);
                                    narrowed_rows += pr.surviving[mid].row_count;
                                }
                                break;
                            }
                        }
                    }
                    if (!narrowed.empty() && narrowed.size() < pr.surviving.size()) {
                        std::sort(narrowed.begin(), narrowed.end(),
                                  [](const tqex::RowGroupInfo &a, const tqex::RowGroupInfo &b) {
                                      return a.rg_idx < b.rg_idx;
                                  });
                        const size_t newly_pruned = pr.surviving.size() - narrowed.size();
                        tqex::AddStorageRgPruned(static_cast<int64_t>(newly_pruned));
                        pr.pruned_rgs += static_cast<uint32_t>(newly_pruned);
                        pr.surviving.swap(narrowed);
                        pr.surviving_rows = narrowed_rows;
                    }
                }
            }
        }
    }

    // Sparse-RG path: when RowGroups are pruned and not all columns are full-resident, load ONLY
    // surviving RGs into GpuSparseRgCache (payload strings on pruned RGs are never pinned!).
    if (!all_full_resident && pruned_ok &&
        GpuFiltTopNShouldUseSparse(pr.pruned_rgs, pr.surviving.size(), pr.total_rgs,
                                   pr.surviving_rows, pr.total_rows) &&
        store->res_sparse_selective_grouped != nullptr) {
        RowGroupCollection &coll = *rg_view.Collection();
        std::unordered_set<uint32_t> loaded_fixed;
        std::unordered_set<uint32_t> loaded_str;
        bool sparse_load_ok = true;
        bool uploaded_any_sparse = false;

        auto ensure_sf = [&](StorageIndex si, const LogicalType &lt) -> bool {
            const uint32_t cidx = static_cast<uint32_t>(si.GetPrimaryIndex());
            if (!loaded_fixed.insert(cidx).second) return true;
            if (GpuFiltTopNIsFullFixedResident(store, th, total_rows, cidx)) return true;
            if (!EnsureGpuSparseRgFixed(ctx.client, coll, th, total_rows, si, lt, pr.surviving,
                                        store)) {
                return false;
            }
            uploaded_any_sparse = true;
            return true;
        };
        auto ensure_ss = [&](StorageIndex si) -> bool {
            const uint32_t cidx = static_cast<uint32_t>(si.GetPrimaryIndex());
            if (!loaded_str.insert(cidx).second) return true;
            if (GpuFiltTopNIsFullStrResident(store, th, total_rows, cidx)) return true;
            if (!EnsureGpuSparseRgVarchar(ctx.client, coll, th, total_rows, si, pr.surviving,
                                          store)) {
                return false;
            }
            uploaded_any_sparse = true;
            return true;
        };

        for (size_t p = 0; p < pset.fixed_preds.size() && sparse_load_ok; ++p) {
            sparse_load_ok = ensure_sf(pred_si[p], scan.output_types[pset.fixed_preds[p].scan_slot]);
        }
        if (sparse_load_ok && pset.has_nonempty_str) {
            sparse_load_ok = ensure_ss(ne_si);
        }
        for (uint32_t k = 0u; k < num_int_keys && sparse_load_ok; ++k) {
            sparse_load_ok = ensure_sf(int_key_si[k], scan.output_types[int_key_slots[k]]);
        }
        for (uint32_t k = 0u; k < num_str_keys && sparse_load_ok; ++k) {
            sparse_load_ok = ensure_ss(str_key_si[k]);
        }
        if (sparse_load_ok && has_case) {
            sparse_load_ok = ensure_sf(case_c0_si, scan.output_types[case_c0_slot]) &&
                             ensure_sf(case_c1_si, scan.output_types[case_c1_slot]);
        }
        if (sparse_load_ok && !uploaded_any_sparse) {
            sparse_load_ok = EnsureGpuSparseRgFixed(
                ctx.client, coll, th, total_rows, pred_si[0],
                scan.output_types[pset.fixed_preds[0].scan_slot], pr.surviving, store);
        }

        if (sparse_load_ok) {
            std::vector<uint32_t> rg_ids;
            GpuFiltTopNExtractRgIds(pr.surviving, rg_ids);
            rows.clear();
            const int sp_rc = store->res_sparse_selective_grouped(
                &spec, rg_ids.data(), static_cast<uint32_t>(rg_ids.size()), emit_cb, &rows);
            if (GpuFiltTopNTraceEnabled()) {
                std::fprintf(stderr,
                             "TQEX_RES_FILTERED_TOPN_TRACE op=selective_grouped_sparse rc=%d "
                             "rows=%llu surv_rgs=%llu pruned_rgs=%u\n",
                             sp_rc, static_cast<unsigned long long>(rows.size()),
                             static_cast<unsigned long long>(pr.surviving.size()),
                             static_cast<unsigned>(pr.pruned_rgs));
            }
            if (sp_rc == 0) {
                executed_sparse = true;
            }
        }
    }

    // Non-selective / full-resident compressed path: EnsureGpuFixedCompColumns +
    // EnsureGpuVarcharNativeCompColumn (zero forced cold COL_VARCHAR_DICT).
    if (!executed_sparse) {
        std::vector<GpuFixedCompColSpec> fixed_specs;
        for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
            fixed_specs.push_back(
                GpuFixedCompColSpec(pred_si[p], scan.output_types[pset.fixed_preds[p].scan_slot]));
        }
        for (uint32_t k = 0u; k < num_int_keys; ++k) {
            fixed_specs.push_back(
                GpuFixedCompColSpec(int_key_si[k], scan.output_types[int_key_slots[k]]));
        }
        if (has_case) {
            fixed_specs.push_back(GpuFixedCompColSpec(case_c0_si, scan.output_types[case_c0_slot]));
            fixed_specs.push_back(GpuFixedCompColSpec(case_c1_si, scan.output_types[case_c1_slot]));
        }
        std::vector<StorageIndex> str_cols;
        if (pset.has_nonempty_str) {
            str_cols.push_back(ne_si);
        }
        for (uint32_t k = 0u; k < num_str_keys; ++k) {
            str_cols.push_back(str_key_si[k]);
        }
        if (!EnsureGpuMixedCompColumns(ctx.client, dt, th, total_rows, fixed_specs, str_cols,
                                       store)) {
            return false;
        }

        rows.clear();
        const int rc = store->res_selective_grouped_topn(&spec, emit_cb, &rows);
        if (GpuFiltTopNTraceEnabled()) {
            std::fprintf(stderr,
                         "TQEX_RES_FILTERED_TOPN_TRACE op=selective_grouped rc=%d rows=%llu "
                         "npreds=%u nint=%u nstr=%u\n",
                         rc, static_cast<unsigned long long>(rows.size()),
                         static_cast<unsigned>(spec.num_preds),
                         static_cast<unsigned>(spec.num_int_keys),
                         static_cast<unsigned>(spec.num_str_keys));
        }
        if (rc != 0) return false;
    }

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
