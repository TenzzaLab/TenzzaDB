// SPDX-License-Identifier: Apache-2.0
// Coarse-grained TileLang-backed fused TCR GPU streaming executors.
// Zero LibTorch dependency; operates directly on libtqex_rocm_fast.so (CUDA & ROCm).

namespace {

static bool TlIsIntegralType(const LogicalType &t) {
    return t == LogicalType::TINYINT || t == LogicalType::SMALLINT ||
           t == LogicalType::INTEGER || t == LogicalType::BIGINT;
}

static bool TlTableFilterIsNonEmptyString(const TableFilter &tf) {
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) {
        const auto &opt = tf.Cast<OptionalFilter>();
        return opt.child_filter && TlTableFilterIsNonEmptyString(*opt.child_filter);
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
        return found && TlTableFilterIsNonEmptyString(*found);
    }
    if (tf.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &cmp = tf.Cast<ConstantFilter>();
    return cmp.comparison_type == ExpressionType::COMPARE_NOTEQUAL &&
           !cmp.constant.IsNull() && cmp.constant.type() == LogicalType::VARCHAR &&
           cmp.constant.GetValue<string>().empty();
}

#ifdef TQEX_PACKED_VARCHAR_130
static bool TlExtractSinglePlanIntFilter(const NativePlan &plan, idx_t &scan_col_out,
                                         int32_t &pred_op_out, int64_t &val_out) {
    using namespace tqex_tcr_fused;
    if (plan.filter_clauses.empty() || plan.filter_root_index < 0 ||
        static_cast<idx_t>(plan.filter_root_index) >= plan.filter_clauses.size()) {
        return false;
    }
    const NativeFilterClauseSpec *cmp_clause = nullptr;
    const NativeFilterClauseSpec &root =
        plan.filter_clauses[static_cast<idx_t>(plan.filter_root_index)];
    if (root.kind == TQEX_FILTER_CLAUSE_COMPARE) {
        cmp_clause = &root;
    } else if (root.kind == TQEX_FILTER_CLAUSE_AND &&
               root.left_index >= 0 && root.right_index >= 0 &&
               static_cast<idx_t>(root.left_index) < plan.filter_clauses.size() &&
               static_cast<idx_t>(root.right_index) < plan.filter_clauses.size()) {
        const NativeFilterClauseSpec &lhs =
            plan.filter_clauses[static_cast<idx_t>(root.left_index)];
        const NativeFilterClauseSpec &rhs =
            plan.filter_clauses[static_cast<idx_t>(root.right_index)];
        if (lhs.kind == TQEX_FILTER_CLAUSE_IS_NOT_NULL &&
            rhs.kind == TQEX_FILTER_CLAUSE_COMPARE &&
            lhs.column_index == rhs.column_index) {
            cmp_clause = &rhs;
        } else if (rhs.kind == TQEX_FILTER_CLAUSE_IS_NOT_NULL &&
                   lhs.kind == TQEX_FILTER_CLAUSE_COMPARE &&
                   lhs.column_index == rhs.column_index) {
            cmp_clause = &lhs;
        }
    }
    if (!cmp_clause || cmp_clause->column_index < 0 ||
        static_cast<idx_t>(cmp_clause->column_index) >= plan.filter_input_indices.size()) {
        return false;
    }
    int64_t c = 0;
    if (!TqexExtractIntConstant(cmp_clause->scalar_value, c)) {
        return false;
    }
    switch (cmp_clause->compare_kind) {
    case TQEX_FILTER_COMPARE_NE:
        pred_op_out = PRED_NE;
        val_out = c;
        break;
    case TQEX_FILTER_COMPARE_EQ:
        pred_op_out = PRED_EQ;
        val_out = c;
        break;
    case TQEX_FILTER_COMPARE_GT:
        pred_op_out = PRED_GT;
        val_out = c;
        break;
    case TQEX_FILTER_COMPARE_LT:
        pred_op_out = PRED_LT;
        val_out = c;
        break;
    case TQEX_FILTER_COMPARE_GE:
        if (c == std::numeric_limits<int64_t>::min()) return false;
        pred_op_out = PRED_GT;
        val_out = c - 1LL;
        break;
    case TQEX_FILTER_COMPARE_LE:
        if (c == std::numeric_limits<int64_t>::max()) return false;
        pred_op_out = PRED_LT;
        val_out = c + 1LL;
        break;
    default:
        return false;
    }
    scan_col_out = plan.filter_input_indices[static_cast<idx_t>(cmp_clause->column_index)];
    return true;
}
#endif

static bool TlFixedScanCommonEligible(const NativePlan &plan,
                                      const TqexExecutionSourceState &state,
                                      bool allow_plan_filter = false) {
    if (state.resident_cache_hit || plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan" ||
        (!allow_plan_filter &&
         (plan.filter_program || !plan.filter_clauses.empty() || plan.filter_root_index >= 0)) ||
        plan.fused_expression_program || !plan.string_filters.empty() ||
        !plan.string_transforms.empty() || plan.string_case ||
        !plan.expression_instructions.empty() || !plan.expression_outputs.empty() ||
        !plan.varchar_dictionary_requests.empty()) {
        return false;
    }
    auto &table = plan.scan->bind_data->Cast<TableScanBindData>().table;
    if (!table.IsDuckTable() || !table.ParentCatalog().GetAttached().IsReadOnly()) {
        return false;
    }
    return true;
}

static void TlCopyIntegralAsI64(Vector &vec, const LogicalType &type, idx_t rows, int64_t *dst,
                                uint8_t *valid, uint8_t bit, bool &has_null, idx_t dst_offset) {
    UnifiedVectorFormat f;
    vec.ToUnifiedFormat(rows, f);
    const bool all_valid = f.validity.AllValid();
    if (type == LogicalType::BIGINT && all_valid && !f.sel->IsSet()) {
        std::memcpy(dst + dst_offset, UnifiedVectorFormat::GetData<int64_t>(f),
                    rows * sizeof(int64_t));
        if (has_null) {
            if (bit == 1) {
                std::memset(valid + dst_offset, 1, rows);
            } else {
                for (idx_t i = 0; i < rows; ++i) valid[dst_offset + i] |= bit;
            }
        }
        return;
    }
    if (!all_valid && !has_null) {
        std::memset(valid, bit == 1 ? 1 : 3, dst_offset);
        has_null = true;
    }
    auto read_val = [&](idx_t j) -> int64_t {
        switch (type.id()) {
        case LogicalTypeId::TINYINT:
            return UnifiedVectorFormat::GetData<int8_t>(f)[j];
        case LogicalTypeId::SMALLINT:
            return UnifiedVectorFormat::GetData<int16_t>(f)[j];
        case LogicalTypeId::INTEGER:
            return UnifiedVectorFormat::GetData<int32_t>(f)[j];
        default:
            return UnifiedVectorFormat::GetData<int64_t>(f)[j];
        }
    };
    for (idx_t i = 0; i < rows; ++i) {
        const auto j = f.sel->get_index(i);
        const bool ok = all_valid || f.validity.RowIsValid(j);
        dst[dst_offset + i] = ok ? read_val(j) : 0LL;
        if (has_null) {
            if (bit == 1) {
                valid[dst_offset + i] = ok ? 1u : 0u;
            } else if (ok) {
                valid[dst_offset + i] |= bit;
            }
        }
    }
}

template <class T>
static void TlCopyFixedColumn(Vector &vec, idx_t rows, T *dst, uint8_t *valid, uint8_t bit,
                              bool &has_null, idx_t dst_offset) {
    UnifiedVectorFormat f;
    vec.ToUnifiedFormat(rows, f);
    const auto *src = UnifiedVectorFormat::GetData<T>(f);
    const bool all_valid = f.validity.AllValid();
    if (all_valid && !f.sel->IsSet()) {
        std::memcpy(dst + dst_offset, src, rows * sizeof(T));
        if (has_null) {
            if (bit == 1) {
                std::memset(valid + dst_offset, 1, rows);
            } else {
                for (idx_t i = 0; i < rows; ++i) valid[dst_offset + i] |= bit;
            }
        }
        return;
    }
    if (!all_valid && !has_null) {
        std::memset(valid, bit == 1 ? 1 : 3, dst_offset);
        has_null = true;
    }
    for (idx_t i = 0; i < rows; ++i) {
        const auto j = f.sel->get_index(i);
        const bool ok = all_valid || f.validity.RowIsValid(j);
        dst[dst_offset + i] = ok ? src[j] : T(0);
        if (has_null) {
            if (bit == 1) {
                valid[dst_offset + i] = ok ? 1u : 0u;
            } else if (ok) {
                valid[dst_offset + i] |= bit;
            }
        }
    }
}

static bool TryTlFixedScanReduce(ExecutionContext &ctx, const NativePlan &plan,
                                 const TqexExecutionSourceState &state,
                                 vector<tqex_aggregate_result> &results) {
    using namespace tqex_tcr_fused;
    if (!TlFixedScanCommonEligible(plan, state, /*allow_plan_filter=*/true) ||
        plan.aggregates.empty()) {
        return false;
    }
    const bool has_plan_filter =
        plan.filter_program || !plan.filter_clauses.empty() || plan.filter_root_index >= 0;
    const auto *api = plan.aggregate_backend.Metadata()->FixedReduceTLAPI();
    if (!api) {
        return false;
    }
    const auto &scan = *plan.scan;
    const auto total_table_rows =
        scan.bind_data->Cast<TableScanBindData>().table.GetStorage().GetTotalRows();
    if (total_table_rows > (1ull << 28)) {
        return false;
    }

    int32_t mode = -1;
    int32_t pred_op = PRED_NE;
    int32_t cmp_val = 0;
    bool filtered_count_star_only = false;

    if (plan.aggregates.size() == 1 &&
        plan.aggregates[0].backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR &&
        plan.aggregates[0].result_type == LogicalType::BIGINT &&
        plan.ungrouped_affine_outputs.empty() &&
        (ScanFiltersPushed(plan) || has_plan_filter)) {
        mode = FIXED_FILTER_COUNT_I16;
        pred_op = PRED_NE;
        cmp_val = 0;
        filtered_count_star_only = true;
    } else if (has_plan_filter) {
        return false;
    } else if (scan.projection_ids.empty() && scan.output_types.size() == 1 &&
               scan.output_types[0] == LogicalType::SMALLINT) {
        bool ok = true;
        for (const auto &agg : plan.aggregates) {
            const auto k = agg.backend_spec.kind;
            if (k == TQEX_AGGREGATE_KIND_COUNT_STAR && agg.result_type == LogicalType::BIGINT) {
                continue;
            }
            if (agg.backend_spec.input_index != 0 || agg.input_type != LogicalType::SMALLINT) {
                ok = false;
                break;
            }
            if ((k == TQEX_AGGREGATE_KIND_SUM && agg.result_type == LogicalType::HUGEINT) ||
                (k == TQEX_AGGREGATE_KIND_COUNT_VALUE && agg.result_type == LogicalType::BIGINT) ||
                (k == TQEX_AGGREGATE_KIND_AVG && agg.result_type == LogicalType::DOUBLE)) {
                continue;
            }
            ok = false;
            break;
        }
        if (ok) {
            mode = FIXED_REDUCE_1COL_I16;
        }
    } else if (scan.projection_ids.empty() && scan.output_types.size() == 2 &&
               scan.output_types[0] == LogicalType::SMALLINT &&
               scan.output_types[1] == LogicalType::SMALLINT &&
               plan.ungrouped_affine_outputs.empty()) {
        bool ok = true;
        for (const auto &agg : plan.aggregates) {
            const auto k = agg.backend_spec.kind;
            if (k == TQEX_AGGREGATE_KIND_COUNT_STAR && agg.result_type == LogicalType::BIGINT) {
                continue;
            }
            if ((agg.backend_spec.input_index != 0 && agg.backend_spec.input_index != 1) ||
                agg.input_type != LogicalType::SMALLINT) {
                ok = false;
                break;
            }
            if ((k == TQEX_AGGREGATE_KIND_SUM && agg.result_type == LogicalType::HUGEINT) ||
                (k == TQEX_AGGREGATE_KIND_COUNT_VALUE && agg.result_type == LogicalType::BIGINT) ||
                (k == TQEX_AGGREGATE_KIND_AVG && agg.result_type == LogicalType::DOUBLE)) {
                continue;
            }
            ok = false;
            break;
        }
        if (ok) {
            mode = FIXED_REDUCE_2COL_I16;
        }
    } else if (scan.projection_ids.empty() && scan.output_types.size() == 1 &&
               TlIsIntegralType(scan.output_types[0])) {
        bool ok = true;
        for (const auto &agg : plan.aggregates) {
            const auto k = agg.backend_spec.kind;
            if (k == TQEX_AGGREGATE_KIND_COUNT_STAR && agg.result_type == LogicalType::BIGINT) {
                continue;
            }
            if (agg.backend_spec.input_index != 0 || agg.input_type != scan.output_types[0]) {
                ok = false;
                break;
            }
            if ((k == TQEX_AGGREGATE_KIND_SUM && agg.result_type == LogicalType::HUGEINT) ||
                (k == TQEX_AGGREGATE_KIND_COUNT_VALUE && agg.result_type == LogicalType::BIGINT) ||
                (k == TQEX_AGGREGATE_KIND_AVG && agg.result_type == LogicalType::DOUBLE)) {
                continue;
            }
            ok = false;
            break;
        }
        if (ok) {
            mode = FIXED_REDUCE_1COL_I64_128;
        }
    } else if (scan.projection_ids.empty() && scan.output_types.size() == 2 &&
               TlIsIntegralType(scan.output_types[0]) && TlIsIntegralType(scan.output_types[1]) &&
               plan.ungrouped_affine_outputs.empty()) {
        bool ok = true;
        for (const auto &agg : plan.aggregates) {
            const auto k = agg.backend_spec.kind;
            if (k == TQEX_AGGREGATE_KIND_COUNT_STAR && agg.result_type == LogicalType::BIGINT) {
                continue;
            }
            if ((agg.backend_spec.input_index != 0 && agg.backend_spec.input_index != 1) ||
                agg.input_type != scan.output_types[agg.backend_spec.input_index]) {
                ok = false;
                break;
            }
            if ((k == TQEX_AGGREGATE_KIND_SUM && agg.result_type == LogicalType::HUGEINT) ||
                (k == TQEX_AGGREGATE_KIND_COUNT_VALUE && agg.result_type == LogicalType::BIGINT) ||
                (k == TQEX_AGGREGATE_KIND_AVG && agg.result_type == LogicalType::DOUBLE)) {
                continue;
            }
            ok = false;
            break;
        }
        if (ok) {
            mode = FIXED_REDUCE_2COL_I64_128;
        }
    }
    bool minmax_stream_unsupported = false;
    if (mode < 0 && scan.projection_ids.empty() && scan.output_types.size() == 1 &&
        (TlIsIntegralType(scan.output_types[0]) ||
         scan.output_types[0] == LogicalType::DATE ||
         scan.output_types[0] == LogicalType::TIMESTAMP ||
         scan.output_types[0] == LogicalType::TIMESTAMP_TZ) &&
        plan.ungrouped_affine_outputs.empty()) {
        bool ok = true;
        for (const auto &agg : plan.aggregates) {
            const auto k = agg.backend_spec.kind;
            if (k == TQEX_AGGREGATE_KIND_COUNT_STAR && agg.result_type == LogicalType::BIGINT) {
                continue;
            }
            if (agg.backend_spec.input_index != 0 || agg.input_type != scan.output_types[0]) {
                ok = false;
                break;
            }
            if ((k == TQEX_AGGREGATE_KIND_MIN && agg.result_type == scan.output_types[0]) ||
                (k == TQEX_AGGREGATE_KIND_MAX && agg.result_type == scan.output_types[0]) ||
                (k == TQEX_AGGREGATE_KIND_COUNT_VALUE && agg.result_type == LogicalType::BIGINT)) {
                continue;
            }
            ok = false;
            break;
        }
        if (ok) {
            mode = FIXED_MINMAX_I32;
            minmax_stream_unsupported =
                (scan.output_types[0] != LogicalType::INTEGER &&
                 scan.output_types[0] != LogicalType::DATE);
        }
    }

    if (mode < 0) {
#ifdef TQEX_PACKED_VARCHAR_130
        if (total_table_rows > 0 && TqexGpuStoreEnabled() &&
            plan.aggregate_backend.Metadata()->GpuColumnStoreAPI() != nullptr) {
            bool has_float_col = false;
            for (idx_t i = 0; i < scan.output_types.size(); ++i) {
                const LogicalTypeId tid = scan.output_types[i].id();
                if (tid == LogicalTypeId::FLOAT || tid == LogicalTypeId::DOUBLE) {
                    has_float_col = true;
                    break;
                }
            }
            if (has_float_col) {
                auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
                if (table_entry.IsDuckTable() &&
                    TqexIsReadOnlyCheckpointedTable(ctx.client, table_entry.Cast<DuckTableEntry>())) {
                    tqex::AddStorageRgScanFallback(1);
                }
            }
        }
#endif
        return false;
    }

#ifdef TQEX_PACKED_VARCHAR_130
    if (total_table_rows > 0) {
        auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
        const auto *store = plan.aggregate_backend.Metadata()->GpuColumnStoreAPI();
        if (store && TqexGpuStoreEnabled() && table_entry.IsDuckTable()) {
            auto &dt = table_entry.Cast<DuckTableEntry>();
            if (TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
                int32_t res_op = -1;
                int32_t res_pred = PRED_NE;
                int64_t res_cmp = 0;
                StorageIndex si0, si1;
                LogicalType t0, t1;
                bool res_ok = false;

                if (filtered_count_star_only) {
                    if (ScanFiltersPushed(plan) && !has_plan_filter &&
                        scan.table_filters->filters.size() == 1) {
                        const auto &tf_entry = *scan.table_filters->filters.begin();
                        if (tf_entry.first < scan.column_ids.size() &&
                            !scan.column_ids[tf_entry.first].IsVirtualColumn() &&
                            TqexExtractSingleIntFilter(*tf_entry.second, res_pred, res_cmp)) {
                            const auto &cid = scan.column_ids[tf_entry.first];
                            t0 = dt.GetColumn(cid.ToLogical()).GetType();
                            if (TlIsIntegralType(t0) || t0 == LogicalType::DATE ||
                                t0 == LogicalType::TIMESTAMP || t0 == LogicalType::TIMESTAMP_TZ) {
                                si0 = ResolveLateFetchStorageIndex(dt, cid);
                                res_op = tqex_gpu_store::RES_OP_FILTER_COUNT;
                                res_ok = true;
                            }
                        }
                    } else if (!ScanFiltersPushed(plan) && has_plan_filter) {
                        idx_t fcol = 0;
                        if (TlExtractSinglePlanIntFilter(plan, fcol, res_pred, res_cmp) &&
                            fcol < scan.column_ids.size() &&
                            !scan.column_ids[fcol].IsVirtualColumn()) {
                            const auto &cid = scan.column_ids[fcol];
                            t0 = dt.GetColumn(cid.ToLogical()).GetType();
                            if (TlIsIntegralType(t0) || t0 == LogicalType::DATE ||
                                t0 == LogicalType::TIMESTAMP || t0 == LogicalType::TIMESTAMP_TZ) {
                                si0 = ResolveLateFetchStorageIndex(dt, cid);
                                res_op = tqex_gpu_store::RES_OP_FILTER_COUNT;
                                res_ok = true;
                            }
                        }
                    }
                } else if (!ScanFiltersPushed(plan) && !has_plan_filter) {
                    if ((mode == FIXED_REDUCE_1COL_I16 || mode == FIXED_REDUCE_1COL_I64_128 ||
                         mode == FIXED_MINMAX_I32) &&
                        !scan.column_ids.empty() && !scan.column_ids[0].IsVirtualColumn()) {
                        si0 = ResolveLateFetchStorageIndex(dt, scan.column_ids[0]);
                        t0 = scan.output_types[0];
                        res_op = (mode == FIXED_MINMAX_I32) ? tqex_gpu_store::RES_OP_MINMAX
                                                            : tqex_gpu_store::RES_OP_REDUCE_1COL;
                        res_ok = true;
                    } else if ((mode == FIXED_REDUCE_2COL_I16 || mode == FIXED_REDUCE_2COL_I64_128) &&
                               scan.column_ids.size() >= 2 &&
                               !scan.column_ids[0].IsVirtualColumn() &&
                               !scan.column_ids[1].IsVirtualColumn()) {
                        si0 = ResolveLateFetchStorageIndex(dt, scan.column_ids[0]);
                        si1 = ResolveLateFetchStorageIndex(dt, scan.column_ids[1]);
                        t0 = scan.output_types[0];
                        t1 = scan.output_types[1];
                        res_op = tqex_gpu_store::RES_OP_REDUCE_2COL;
                        res_ok = true;
                    }
                }

                if (res_ok) {
                    if (res_op == tqex_gpu_store::RES_OP_MINMAX) {
                        bool need_nonnull_count = false;
                        for (idx_t i = 0; i < plan.aggregates.size(); ++i) {
                            if (plan.aggregates[i].backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                                need_nonnull_count = true;
                                break;
                            }
                        }
                        tqex::RowGroupCollectionView rg_view;
                        std::vector<StorageIndex> empty_cols;
                        tqex::TableZoneMapSummary summary;
                        if (rg_view.Init(ctx.client, dt, empty_cols) &&
                            tqex::RowGroupPruner::ComputeTableZoneMapSummary(
                                *rg_view.Collection(), si0.GetPrimaryIndex(), t0, summary) &&
                            summary.valid && summary.has_minmax &&
                            (!need_nonnull_count || !summary.can_have_null)) {
                            tqex::AddStorageRgPruned(static_cast<int64_t>(summary.total_rgs));
                            results.assign(plan.aggregates.size(), {});
                            for (idx_t i = 0; i < plan.aggregates.size(); ++i) {
                                const auto &agg = plan.aggregates[i];
                                auto &out_res = results[i];
                                const auto k = agg.backend_spec.kind;
                                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                if (k == TQEX_AGGREGATE_KIND_COUNT_STAR ||
                                    k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                                    out_res.int64_value = static_cast<int64_t>(summary.total_rows);
                                } else if (k == TQEX_AGGREGATE_KIND_MIN) {
                                    out_res.int64_value = summary.min_val;
                                    out_res.is_null = false;
                                } else if (k == TQEX_AGGREGATE_KIND_MAX) {
                                    out_res.int64_value = summary.max_val;
                                    out_res.is_null = false;
                                }
                            }
                            TraceFixedScanReduce("tl_res_minmax_zonemap", summary.total_rows);
                            return true;
                        }
                    }

                    const uint64_t th = TqexGpuTableHash(dt);
                    plan.aggregate_backend.Wait();
                    bool loaded = false;
                    if (store->res_fixed_reduce) {
                        if (res_op == tqex_gpu_store::RES_OP_REDUCE_2COL) {
                            std::vector<GpuFixedCompColSpec> cols;
                            cols.reserve(2u);
                            cols.push_back(GpuFixedCompColSpec(si0, t0));
                            cols.push_back(GpuFixedCompColSpec(si1, t1));
                            loaded = EnsureGpuFixedCompColumns(ctx.client, dt, th, total_table_rows,
                                                               cols, store);
                        } else {
                            loaded = EnsureGpuFixedCompColumn(ctx.client, dt, th, total_table_rows,
                                                              si0, t0, store);
                        }
                    }
                    if (loaded) {
                        FixedReduceResult reduced{};
                        const int rc = store->res_fixed_reduce(
                            th, total_table_rows,
                            static_cast<uint32_t>(si0.GetPrimaryIndex()),
                            res_op == tqex_gpu_store::RES_OP_REDUCE_2COL
                                ? static_cast<uint32_t>(si1.GetPrimaryIndex())
                                : 0u,
                            res_op, res_pred, res_cmp, &reduced);
                        if (rc == 0) {
                            results.assign(plan.aggregates.size(), {});
                            for (idx_t i = 0; i < plan.aggregates.size(); ++i) {
                                const auto &agg = plan.aggregates[i];
                                auto &out_res = results[i];
                                const auto k = agg.backend_spec.kind;
                                if (k == TQEX_AGGREGATE_KIND_COUNT_STAR) {
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                    out_res.int64_value = filtered_count_star_only
                                                              ? reduced.count0
                                                              : static_cast<int64_t>(total_table_rows);
                                    continue;
                                }
                                if (res_op == tqex_gpu_store::RES_OP_MINMAX) {
                                    const int64_t c = reduced.count0;
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                    if (k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                                        out_res.int64_value = c;
                                    } else if (k == TQEX_AGGREGATE_KIND_MIN) {
                                        out_res.int64_value = reduced.min_i32;
                                        out_res.is_null = c == 0;
                                    } else if (k == TQEX_AGGREGATE_KIND_MAX) {
                                        out_res.int64_value = reduced.max_i32;
                                        out_res.is_null = c == 0;
                                    }
                                    continue;
                                }
                                const int32_t col = agg.backend_spec.input_index;
                                const int64_t hi = col == 0 ? reduced.sum0_hi : reduced.sum1_hi;
                                const int64_t lo = col == 0 ? reduced.sum0_lo : reduced.sum1;
                                const int64_t c = col == 0 ? reduced.count0 : reduced.count1;
                                const __int128 sum128 =
                                    (static_cast<__int128>(hi) << 32) + static_cast<__int128>(lo);
                                if (k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                    out_res.int64_value = c;
                                } else if (k == TQEX_AGGREGATE_KIND_SUM) {
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
                                    out_res.int128_lower = static_cast<uint64_t>(sum128);
                                    out_res.int128_upper = static_cast<int64_t>(sum128 >> 64);
                                    out_res.is_null = c == 0;
                                } else if (k == TQEX_AGGREGATE_KIND_AVG) {
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
                                    out_res.double_value =
                                        c ? static_cast<double>(sum128) / static_cast<double>(c) : 0.0;
                                    out_res.is_null = c == 0;
                                }
                            }
                            TraceFixedScanReduce("tl_res_fixed_reduce", total_table_rows);
                            return true;
                        }
                    }
                }
            }
        }
    }
#endif

    if (minmax_stream_unsupported || has_plan_filter) {
        return false;
    }
    if (state.resident_cache_build &&
        total_table_rows <= TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS) {
        return false;
    }

    const auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    const auto workers = FixedScanWorkers(ctx, runtime);
    if (!workers) {
        return false;
    }

    plan.aggregate_backend.Wait();
    std::unique_ptr<void, decltype(api->destroy)> gpu(
        api->create(mode, workers, pred_op, cmp_val), api->destroy);
    if (!gpu) {
        return false;
    }

    std::atomic<int64_t> total_rows_seen{0};
    const bool completed = RunFixedScanWorkers(
        ctx, scan, runtime, workers,
        [&](unsigned worker, DataChunk &chunk, const std::function<bool()> &next) {
            unsigned slot_idx = 0;
            FixedReduceSlot slot{};
            if (api->acquire_slot(gpu.get(), worker, slot_idx, &slot)) {
                return false;
            }
            unsigned size = 0;
            bool has_null = false;
            int64_t local_rows = 0;

            auto flush = [&]() -> bool {
                if (!size) {
                    return true;
                }
                if (api->submit_slot(gpu.get(), worker, slot_idx, size, has_null ? 1 : 0)) {
                    return false;
                }
                size = 0;
                has_null = false;
                slot_idx ^= 1u;
                return api->acquire_slot(gpu.get(), worker, slot_idx, &slot) == 0;
            };

            while (next()) {
                const auto rows = chunk.size();
                local_rows += static_cast<int64_t>(rows);
                if (size + rows > kPacketRows && !flush()) {
                    return false;
                }
                if (filtered_count_star_only) {
                    auto *dst = static_cast<int16_t *>(slot.col0) + size;
                    for (idx_t i = 0; i < rows; ++i) dst[i] = 1;
                } else if (mode == FIXED_REDUCE_1COL_I16) {
                    TlCopyFixedColumn<int16_t>(chunk.data[0], rows,
                                               static_cast<int16_t *>(slot.col0), slot.valid, 1,
                                               has_null, size);
                } else if (mode == FIXED_REDUCE_2COL_I16) {
                    UnifiedVectorFormat f0, f1;
                    chunk.data[0].ToUnifiedFormat(rows, f0);
                    chunk.data[1].ToUnifiedFormat(rows, f1);
                    const auto *s0 = UnifiedVectorFormat::GetData<int16_t>(f0);
                    const auto *s1 = UnifiedVectorFormat::GetData<int16_t>(f1);
                    auto *d0 = static_cast<int16_t *>(slot.col0) + size;
                    auto *d1 = static_cast<int16_t *>(slot.col1) + size;
                    const bool all0 = f0.validity.AllValid();
                    const bool all1 = f1.validity.AllValid();
                    if ((!all0 || !all1) && !has_null) {
                        std::memset(slot.valid, 3, size);
                        has_null = true;
                    }
                    if (all0 && !f0.sel->IsSet() && all1 && !f1.sel->IsSet()) {
                        std::memcpy(d0, s0, rows * sizeof(int16_t));
                        std::memcpy(d1, s1, rows * sizeof(int16_t));
                        if (has_null) std::memset(slot.valid + size, 3, rows);
                    } else {
                        for (idx_t i = 0; i < rows; ++i) {
                            const auto j0 = f0.sel->get_index(i);
                            const auto j1 = f1.sel->get_index(i);
                            const bool ok0 = all0 || f0.validity.RowIsValid(j0);
                            const bool ok1 = all1 || f1.validity.RowIsValid(j1);
                            d0[i] = ok0 ? s0[j0] : 0;
                            d1[i] = ok1 ? s1[j1] : 0;
                            if (has_null) {
                                slot.valid[size + i] =
                                    static_cast<uint8_t>((ok0 ? 1u : 0u) | (ok1 ? 2u : 0u));
                            }
                        }
                    }
                } else if (mode == FIXED_REDUCE_1COL_I64_128) {
                    TlCopyIntegralAsI64(chunk.data[0], scan.output_types[0], rows,
                                        static_cast<int64_t *>(slot.col0), slot.valid, 1,
                                        has_null, size);
                } else if (mode == FIXED_REDUCE_2COL_I64_128) {
                    TlCopyIntegralAsI64(chunk.data[0], scan.output_types[0], rows,
                                        static_cast<int64_t *>(slot.col0), slot.valid, 1,
                                        has_null, size);
                    TlCopyIntegralAsI64(chunk.data[1], scan.output_types[1], rows,
                                        static_cast<int64_t *>(slot.col1), slot.valid, 2,
                                        has_null, size);
                } else if (mode == FIXED_MINMAX_I32) {
                    TlCopyFixedColumn<int32_t>(chunk.data[0], rows,
                                               static_cast<int32_t *>(slot.col0), slot.valid, 1,
                                               has_null, size);
                }
                size += static_cast<unsigned>(rows);
            }
            if (size) {
                if (api->submit_slot(gpu.get(), worker, slot_idx, size, has_null ? 1 : 0)) {
                    return false;
                }
            }
            total_rows_seen.fetch_add(local_rows, std::memory_order_relaxed);
            return true;
        });

    if (!completed) {
        return false;
    }

    FixedReduceResult reduced{};
    if (api->finish(gpu.get(), &reduced)) {
        return false;
    }

    const int64_t total_rows = total_rows_seen.load(std::memory_order_relaxed);
    results.assign(plan.aggregates.size(), {});
    for (idx_t i = 0; i < plan.aggregates.size(); ++i) {
        const auto &agg = plan.aggregates[i];
        auto &out_res = results[i];
        const auto k = agg.backend_spec.kind;
        if (k == TQEX_AGGREGATE_KIND_COUNT_STAR) {
            out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
            out_res.int64_value = filtered_count_star_only ? reduced.count0 : total_rows;
            continue;
        }
        const int32_t col = agg.backend_spec.input_index;
        if (mode == FIXED_REDUCE_1COL_I16 || mode == FIXED_REDUCE_2COL_I16) {
            const int64_t s = col == 0 ? reduced.sum0_lo : reduced.sum1;
            const int64_t c = col == 0 ? reduced.count0 : reduced.count1;
            if (k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                out_res.int64_value = c;
            } else if (k == TQEX_AGGREGATE_KIND_SUM) {
                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
                out_res.int128_lower = static_cast<uint64_t>(s);
                out_res.int128_upper = s < 0 ? -1 : 0;
                out_res.is_null = c == 0;
            } else if (k == TQEX_AGGREGATE_KIND_AVG) {
                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
                out_res.double_value = c ? static_cast<double>(s) / static_cast<double>(c) : 0.0;
                out_res.is_null = c == 0;
            }
        } else if (mode == FIXED_REDUCE_1COL_I64_128 || mode == FIXED_REDUCE_2COL_I64_128) {
            const int64_t hi = col == 0 ? reduced.sum0_hi : reduced.sum1_hi;
            const int64_t lo = col == 0 ? reduced.sum0_lo : reduced.sum1;
            const int64_t c = col == 0 ? reduced.count0 : reduced.count1;
            const __int128 sum128 = (static_cast<__int128>(hi) << 32) + static_cast<__int128>(lo);
            if (k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                out_res.int64_value = c;
            } else if (k == TQEX_AGGREGATE_KIND_SUM) {
                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
                out_res.int128_lower = static_cast<uint64_t>(sum128);
                out_res.int128_upper = static_cast<int64_t>(sum128 >> 64);
                out_res.is_null = c == 0;
            } else if (k == TQEX_AGGREGATE_KIND_AVG) {
                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
                out_res.double_value = c ? static_cast<double>(sum128) / static_cast<double>(c) : 0.0;
                out_res.is_null = c == 0;
            }
        } else if (mode == FIXED_MINMAX_I32) {
            const int64_t c = reduced.count0;
            out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
            if (k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                out_res.int64_value = c;
            } else if (k == TQEX_AGGREGATE_KIND_MIN) {
                out_res.int64_value = reduced.min_i32;
                out_res.is_null = c == 0;
            } else if (k == TQEX_AGGREGATE_KIND_MAX) {
                out_res.int64_value = reduced.max_i32;
                out_res.is_null = c == 0;
            }
        }
    }
    TraceFixedScanReduce("tl_fixed_reduce", static_cast<uint64_t>(total_rows));
    return true;
}

static bool TryTlDistinctI64Scan(ExecutionContext &ctx, const NativePlan &plan,
                                 const TqexExecutionSourceState &state,
                                 vector<tqex_aggregate_result> &results) {
    using namespace tqex_tcr_fused;
    if (!TlFixedScanCommonEligible(plan, state) || plan.aggregates.size() != 1 ||
        !plan.ungrouped_affine_outputs.empty()) {
        return false;
    }
    const auto &agg = plan.aggregates[0];
    const auto &scan = *plan.scan;
    const bool supported_distinct_type =
        TlIsIntegralType(agg.input_type) || agg.input_type == LogicalType::DATE ||
        agg.input_type == LogicalType::TIMESTAMP || agg.input_type == LogicalType::TIMESTAMP_TZ;
    if (agg.string_distinct || agg.decimal_product_sum ||
        agg.backend_spec.kind != TQEX_AGGREGATE_KIND_COUNT_DISTINCT ||
        agg.backend_spec.input_index != 0 || !supported_distinct_type ||
        agg.result_type != LogicalType::BIGINT || !scan.projection_ids.empty() ||
        scan.output_types.size() != 1 || scan.output_types[0] != agg.input_type) {
        return false;
    }
    const auto *api = plan.aggregate_backend.Metadata()->DistinctI64TLAPI();
    if (!api) {
        return false;
    }
    const auto total_rows =
        scan.bind_data->Cast<TableScanBindData>().table.GetStorage().GetTotalRows();
    if (total_rows > (1ull << 27)) {
        return false;
    }
#ifdef TQEX_PACKED_VARCHAR_130
    if (total_rows > 0 && !ScanFiltersPushed(plan) && !scan.column_ids.empty() &&
        !scan.column_ids[0].IsVirtualColumn()) {
        auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
        const auto *store = plan.aggregate_backend.Metadata()->GpuColumnStoreAPI();
        if (store && store->res_distinct_i64 && TqexGpuStoreEnabled() &&
            table_entry.IsDuckTable()) {
            auto &dt = table_entry.Cast<DuckTableEntry>();
            if (TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
                const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[0]);
                const uint64_t th = TqexGpuTableHash(dt);
                plan.aggregate_backend.Wait();
                if (EnsureGpuFixedCompColumn(ctx.client, dt, th, total_rows, col_si,
                                             scan.output_types[0], store)) {
                    uint64_t distinct_count = 0;
                    if (store->res_distinct_i64(th, total_rows,
                                                static_cast<uint32_t>(col_si.GetPrimaryIndex()),
                                                &distinct_count) == 0) {
                        results.assign(1, {});
                        results[0].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                        results[0].int64_value = static_cast<int64_t>(distinct_count);
                        TraceFixedScanReduce("tl_res_distinct_i64", distinct_count);
                        return true;
                    }
                }
            }
        }
    }
#endif
    if (agg.input_type != LogicalType::BIGINT) {
        return false;
    }
    if (state.resident_cache_build && total_rows <= TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS) {
        return false;
    }
    const auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    const auto workers = FixedScanWorkers(ctx, runtime);
    if (!workers) {
        return false;
    }

    plan.aggregate_backend.Wait();
    const uint64_t budget =
        std::min(TqexResidentTotalLiveBytes(), TqexResidentExecutionHeadroomBytes());
    std::unique_ptr<void, decltype(api->destroy)> gpu(
        api->create(workers, total_rows, budget), api->destroy);
    if (!gpu) {
        return false;
    }

    const bool completed = RunFixedScanWorkers(
        ctx, scan, runtime, workers,
        [&](unsigned worker, DataChunk &chunk, const std::function<bool()> &next) {
            unsigned slot_idx = 0;
            DistinctI64Slot slot{};
            if (api->acquire_slot(gpu.get(), worker, slot_idx, &slot)) {
                return false;
            }
            unsigned size = 0;
            bool has_null = false;
            auto flush = [&]() -> bool {
                if (!size) {
                    return true;
                }
                if (api->submit_slot(gpu.get(), worker, slot_idx, size, has_null ? 1 : 0)) {
                    return false;
                }
                size = 0;
                has_null = false;
                slot_idx ^= 1u;
                return api->acquire_slot(gpu.get(), worker, slot_idx, &slot) == 0;
            };
            while (next()) {
                const auto rows = chunk.size();
                if (size + rows > kPacketRows && !flush()) {
                    return false;
                }
                TlCopyFixedColumn<int64_t>(chunk.data[0], rows, slot.values, slot.valid, 1,
                                           has_null, size);
                size += static_cast<unsigned>(rows);
            }
            if (size) {
                if (api->submit_slot(gpu.get(), worker, slot_idx, size, has_null ? 1 : 0)) {
                    return false;
                }
            }
            return true;
        });

    if (!completed) {
        return false;
    }
    uint64_t distinct_count = 0;
    const int rc = api->finish(gpu.get(), &distinct_count);
    if (rc != 0) {
        return false;
    }
    results.assign(1, {});
    results[0].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
    results[0].int64_value = static_cast<int64_t>(distinct_count);
    TraceFixedScanReduce("tl_distinct_i64", distinct_count);
    return true;
}

struct TlPairHeavyLayout {
    idx_t key0 = 0, key1 = 0, sum = 0, avg = 0;
    LogicalType key0_type, key1_type, sum_type, avg_type;
};

static bool GetTlPairHeavyLayout(const NativePlan &p, const TqexExecutionSourceState &s,
                                 TlPairHeavyLayout &layout) {
    using namespace tqex_tcr_fused;
    if (p.grouped_keys.size() != 2 || p.grouped_aggregates.size() != 3 ||
        !p.scan || !p.scan->bind_data || p.scan->function.name != "seq_scan" ||
        !p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        s.resident_cache_hit || p.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        s.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !p.scan->projection_ids.empty() ||
        p.filter_program || !p.filter_clauses.empty() || p.string_case ||
        !p.string_transforms.empty() || !p.expression_instructions.empty() ||
        !p.expression_outputs.empty() || p.grouped_filtered_topn || p.grouped_ordered_full ||
        p.grouped_having_count_greater_than >= 0 || GroupedAggregateSourceOffset(p) != 2 ||
        p.grouped_order_sources.size() != 1 || p.grouped_order_descending.size() != 1 ||
        !p.grouped_order_descending[0] || p.grouped_limit < 1 ||
        p.grouped_limit > kPairHeavyMaxWindow || p.grouped_offset < 0 ||
        p.grouped_offset > kPairHeavyMaxWindow - p.grouped_limit) {
        return false;
    }

    if (ScanFiltersPushed(p)) {
        if (p.scan->table_filters->filters.size() != 1 || p.string_filters.size() != 1) {
            return false;
        }
        const auto &filter = p.string_filters[0];
        const auto &storage = *p.scan->table_filters->filters.begin();
        if (storage.first != filter.input_index || filter.negate || !filter.literal.empty() ||
            filter.kind != TQEX_STRING_PREDICATE_NE ||
            !TlTableFilterIsNonEmptyString(*storage.second)) {
            return false;
        }
    } else if (!p.string_filters.empty()) {
        if (p.string_filters.size() != 1) {
            return false;
        }
        const auto &filter = p.string_filters[0];
        if (filter.negate || !filter.literal.empty() ||
            filter.kind != TQEX_STRING_PREDICATE_NE ||
            filter.input_index >= p.scan->output_types.size() ||
            p.scan->output_types[filter.input_index] != LogicalType::VARCHAR) {
            return false;
        }
    }

    const auto &types = p.scan->output_types;
    layout.key0 = p.grouped_keys[0].runtime_source_index;
    layout.key1 = p.grouped_keys[1].runtime_source_index;
    if (layout.key0 >= types.size() || layout.key1 >= types.size() ||
        p.grouped_keys[0].logical_type != types[layout.key0] ||
        p.grouped_keys[1].logical_type != types[layout.key1] ||
        !TlIsIntegralType(types[layout.key0]) || !TlIsIntegralType(types[layout.key1])) {
        return false;
    }
    layout.key0_type = types[layout.key0];
    layout.key1_type = types[layout.key1];

    const auto &count = p.grouped_aggregates[0];
    const auto &sum = p.grouped_aggregates[1];
    const auto &avg = p.grouped_aggregates[2];
    if (p.grouped_order_sources[0] != 2 ||
        count.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        sum.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_SUM ||
        avg.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_AVG ||
        count.result_type != LogicalType::BIGINT || sum.result_type != LogicalType::HUGEINT ||
        avg.result_type != LogicalType::DOUBLE) {
        return false;
    }
    layout.sum = sum.runtime_input_index;
    layout.avg = avg.runtime_input_index;
    if (layout.sum >= types.size() || layout.avg >= types.size() ||
        !TlIsIntegralType(types[layout.sum]) || !TlIsIntegralType(types[layout.avg])) {
        return false;
    }
    layout.sum_type = types[layout.sum];
    layout.avg_type = types[layout.avg];
    for (auto source : p.grouped_output_sources) {
        if (source >= 5) {
            return false;
        }
    }
    auto &table = p.scan->bind_data->Cast<TableScanBindData>().table;
    return table.IsDuckTable() && table.ParentCatalog().GetAttached().IsReadOnly();
}

static int64_t TlReadInt(const UnifiedVectorFormat &f, const LogicalType &t, idx_t j) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
        return UnifiedVectorFormat::GetData<int8_t>(f)[j];
    case LogicalTypeId::SMALLINT:
        return UnifiedVectorFormat::GetData<int16_t>(f)[j];
    case LogicalTypeId::INTEGER:
        return UnifiedVectorFormat::GetData<int32_t>(f)[j];
    default:
        return UnifiedVectorFormat::GetData<int64_t>(f)[j];
    }
}

static bool TryTlPairHeavyScan(ExecutionContext &ctx, const NativePlan &p,
                               TqexExecutionSourceState &state, DataChunk &out) {
    using namespace tqex_tcr_fused;
    TlPairHeavyLayout layout;
    if (!GetTlPairHeavyLayout(p, state, layout)) {
        return false;
    }
#ifdef TQEX_PACKED_VARCHAR_130
    if (TryResPairHeavyScan(ctx, p, state, layout, out)) {
        return true;
    }
#endif
    if (state.resident_cache_build || (!p.string_filters.empty() && !ScanFiltersPushed(p))) {
        return false;
    }
    const auto *api = p.aggregate_backend.Metadata()->PairHeavyTLAPI();
    if (!api) {
        return false;
    }
    const auto &scan = *p.scan;
    const auto total_rows =
        scan.bind_data->Cast<TableScanBindData>().table.GetStorage().GetTotalRows();
    if (total_rows == 0 || total_rows > (1ull << 27)) {
        return false;
    }

    p.aggregate_backend.Wait();
    const uint64_t budget =
        std::min(TqexResidentTotalLiveBytes(), TqexResidentExecutionHeadroomBytes());

    const bool filtered = ScanFiltersPushed(p);
    const uint64_t row_caps[2] = {
        filtered ? std::min<uint64_t>(total_rows, 20000000ULL) : total_rows,
        total_rows,
    };
    const int cap_attempts = (row_caps[0] < row_caps[1]) ? 2 : 1;

    for (int cap_idx = 0; cap_idx < cap_attempts; ++cap_idx)
    for (int32_t track_nulls = 0; track_nulls <= 1; ++track_nulls) {
        auto runtime = CreateNativeScanRuntimeState(ctx, scan);
        auto *global = runtime.global_state.get();
        if (!global || !runtime.local_state) {
            return false;
        }
        const unsigned workers = std::min<idx_t>(
            {kMaxWorkers, idx_t(TaskScheduler::GetScheduler(ctx.client).NumberOfThreads()),
             std::max<idx_t>(1, global->MaxThreads())});
        if (!workers) {
            return false;
        }
        std::unique_ptr<void, decltype(api->destroy)> session(
            api->create(workers, row_caps[cap_idx], budget, track_nulls), api->destroy);
        if (!session) {
            return false;
        }

        std::atomic<bool> retry_nulls{false};
        std::atomic<bool> abort_path{false};
        vector<std::exception_ptr> errors(workers);
        const bool all_i64 = layout.key0_type == LogicalType::BIGINT &&
                             layout.key1_type == LogicalType::BIGINT &&
                             layout.sum_type == LogicalType::BIGINT &&
                             layout.avg_type == LogicalType::BIGINT;

        auto run = [&](unsigned worker) {
            try {
                TableFunctionInitInput init(scan.bind_data.get(), scan.column_ids,
                                            scan.projection_ids, scan.table_filters.get());
                auto local = worker ? scan.function.init_local(ctx, init, global)
                                    : std::move(runtime.local_state);
                if (!local) {
                    abort_path = true;
                    return;
                }
                TableFunctionInput args(scan.bind_data.get(), local.get(), global);
                DataChunk chunk;
                chunk.Initialize(ctx.client, scan.output_types);

                unsigned slot_idx = 0;
                PairHeavySlot slot{};
                if (api->acquire_slot(session.get(), worker, slot_idx, &slot)) {
                    abort_path = true;
                    return;
                }
                unsigned size = 0;
                bool has_null = false;

                auto flush = [&]() -> bool {
                    if (!size) {
                        return true;
                    }
                    const int rc =
                        api->submit_slot(session.get(), worker, slot_idx, size, has_null ? 1 : 0);
                    if (rc == 1) {
                        if (has_null && !track_nulls) {
                            retry_nulls = true;
                        } else {
                            abort_path = true;
                        }
                        return false;
                    }
                    if (rc != 0) {
                        throw ExecutorException("TileLang pair heavy-hitter upload failed");
                    }
                    size = 0;
                    has_null = false;
                    slot_idx ^= 1u;
                    return api->acquire_slot(session.get(), worker, slot_idx, &slot) == 0;
                };

                while (!abort_path.load(std::memory_order_relaxed) &&
                       !retry_nulls.load(std::memory_order_relaxed)) {
                    chunk.Reset();
                    scan.function.function(ctx.client, args, chunk);
                    const auto n = chunk.size();
                    if (!n) {
                        break;
                    }
                    if (size + n > kPairHeavyPacketRows && !flush()) {
                        break;
                    }
                    UnifiedVectorFormat k0f, k1f, sumf, avgf;
                    chunk.data[layout.key0].ToUnifiedFormat(n, k0f);
                    chunk.data[layout.key1].ToUnifiedFormat(n, k1f);
                    chunk.data[layout.sum].ToUnifiedFormat(n, sumf);
                    chunk.data[layout.avg].ToUnifiedFormat(n, avgf);

                    const bool all_ok = k0f.validity.AllValid() && k1f.validity.AllValid() &&
                                        sumf.validity.AllValid() && avgf.validity.AllValid();
                    if (!all_ok && !track_nulls) {
                        retry_nulls = true;
                        break;
                    }
                    if (!all_ok && !has_null) {
                        std::memset(slot.valid, 15, size);
                        has_null = true;
                    }
                    const bool flat = !k0f.sel->IsSet() && !k1f.sel->IsSet() &&
                                      !sumf.sel->IsSet() && !avgf.sel->IsSet();
                    if (all_ok && flat && all_i64) {
                        std::memcpy(slot.k0 + size, UnifiedVectorFormat::GetData<int64_t>(k0f),
                                    n * sizeof(int64_t));
                        std::memcpy(slot.k1 + size, UnifiedVectorFormat::GetData<int64_t>(k1f),
                                    n * sizeof(int64_t));
                        std::memcpy(slot.v_sum + size, UnifiedVectorFormat::GetData<int64_t>(sumf),
                                    n * sizeof(int64_t));
                        std::memcpy(slot.v_avg + size, UnifiedVectorFormat::GetData<int64_t>(avgf),
                                    n * sizeof(int64_t));
                        if (has_null) {
                            std::memset(slot.valid + size, 15, n);
                        }
                    } else {
                        for (idx_t i = 0; i < n; ++i) {
                            uint8_t v = 0;
                            const auto j0 = k0f.sel->get_index(i);
                            if (k0f.validity.RowIsValid(j0)) {
                                v |= 1u;
                                slot.k0[size + i] = TlReadInt(k0f, layout.key0_type, j0);
                            } else {
                                slot.k0[size + i] = 0;
                            }
                            const auto j1 = k1f.sel->get_index(i);
                            if (k1f.validity.RowIsValid(j1)) {
                                v |= 2u;
                                slot.k1[size + i] = TlReadInt(k1f, layout.key1_type, j1);
                            } else {
                                slot.k1[size + i] = 0;
                            }
                            const auto js = sumf.sel->get_index(i);
                            if (sumf.validity.RowIsValid(js)) {
                                v |= 4u;
                                slot.v_sum[size + i] = TlReadInt(sumf, layout.sum_type, js);
                            } else {
                                slot.v_sum[size + i] = 0;
                            }
                            const auto ja = avgf.sel->get_index(i);
                            if (avgf.validity.RowIsValid(ja)) {
                                v |= 8u;
                                slot.v_avg[size + i] = TlReadInt(avgf, layout.avg_type, ja);
                            } else {
                                slot.v_avg[size + i] = 0;
                            }
                            if (has_null) {
                                slot.valid[size + i] = v;
                            }
                        }
                    }
                    size += static_cast<unsigned>(n);
                }
                if (!abort_path.load(std::memory_order_relaxed) &&
                    !retry_nulls.load(std::memory_order_relaxed) && size) {
                    const int rc =
                        api->submit_slot(session.get(), worker, slot_idx, size, has_null ? 1 : 0);
                    if (rc == 1) {
                        if (has_null && !track_nulls) retry_nulls = true;
                        else abort_path = true;
                    } else if (rc != 0) {
                        throw ExecutorException("TileLang pair heavy-hitter upload failed");
                    }
                }
            } catch (...) {
                errors[worker] = std::current_exception();
                abort_path = true;
            }
        };

        vector<std::thread> threads;
        try {
            for (unsigned w = 1; w < workers; ++w) threads.emplace_back(run, w);
            run(0);
        } catch (...) {
            abort_path = true;
            for (auto &t : threads) t.join();
            throw;
        }
        for (auto &t : threads) t.join();
        for (auto &e : errors) {
            if (e) std::rethrow_exception(e);
        }
        if (retry_nulls.load() && !track_nulls) {
            continue;
        }
        if (abort_path.load()) {
            if (cap_idx + 1 < cap_attempts) break;
            return false;
        }

        PairHeavyRow results[kPairHeavyMaxWindow];
        unsigned count = 0;
        const int rc =
            api->finish(session.get(), p.grouped_limit + p.grouped_offset, results, &count);
        if (rc == 1) {
            return false;
        }
        if (rc != 0) {
            throw ExecutorException("TileLang pair heavy-hitter finish failed");
        }
        const auto offset = std::min<unsigned>(count, p.grouped_offset);
        for (unsigned i = offset; i < count; ++i) {
            const auto &r = results[i];
            Value values[] = {
                !(r.key_valid & 1u) ? Value(layout.key0_type) : GroupedKeyValue(layout.key0_type, r.k0),
                !(r.key_valid & 2u) ? Value(layout.key1_type) : GroupedKeyValue(layout.key1_type, r.k1),
                Value::BIGINT(r.count),
                r.sum_count ? Value::HUGEINT(hugeint_t(r.sum)) : Value(LogicalType::HUGEINT),
                r.avg_count ? Value::DOUBLE(double(r.avg_sum) / double(r.avg_count))
                            : Value(LogicalType::DOUBLE),
            };
            for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
                out.SetValue(col, i - offset, values[p.grouped_output_sources[col]]);
            }
        }
        out.SetCardinality(count - offset);
        if (std::getenv("TQEX_PAIR_STATS_TRACE")) {
            std::fprintf(stderr, "TQEX_TL_PAIR_HEAVY rows_out=%u\n", count - offset);
        }
        return true;
    }
    return false;
}

static bool TryTlStringDistinctScan(ExecutionContext &ctx, const NativePlan &plan,
                                    const TqexExecutionSourceState &state,
                                    vector<tqex_aggregate_result> &results) {
    using namespace tqex_tcr_fused;
    if (state.resident_cache_hit || plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan" ||
        plan.filter_program || !plan.filter_clauses.empty() || plan.filter_root_index >= 0 ||
        plan.fused_expression_program || !plan.string_filters.empty() ||
        !plan.string_transforms.empty() || plan.string_case ||
        !plan.expression_instructions.empty() || !plan.expression_outputs.empty() ||
        !plan.ungrouped_affine_outputs.empty() || plan.aggregates.size() != 1) {
        return false;
    }
    const auto &agg = plan.aggregates[0];
    const auto &scan = *plan.scan;
    if (!agg.string_distinct || agg.decimal_product_sum ||
        agg.backend_spec.input_index < 0 ||
        NumericCast<idx_t>(agg.backend_spec.input_index) >= scan.output_types.size() ||
        scan.output_types[agg.backend_spec.input_index].id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(scan.output_types[agg.backend_spec.input_index]).empty() ||
        agg.result_type != LogicalType::BIGINT || !scan.projection_ids.empty()) {
        return false;
    }
    auto &table = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table.IsDuckTable() || !table.ParentCatalog().GetAttached().IsReadOnly()) {
        return false;
    }
    const auto total_rows = table.GetStorage().GetTotalRows();
    if (total_rows == 0 || total_rows > (1ull << 27)) {
        return false;
    }
    const auto *api = plan.aggregate_backend.Metadata()->StringDistinctTLAPI();
    if (!api) {
        return false;
    }
    const idx_t src_col_pre = NumericCast<idx_t>(agg.backend_spec.input_index);
#ifdef TQEX_PACKED_VARCHAR_130
    if (!scan.column_ids[src_col_pre].IsVirtualColumn() && !ScanFiltersPushed(plan)) {
        auto &dt = table.Cast<DuckTableEntry>();
        const auto *store = plan.aggregate_backend.Metadata()->GpuColumnStoreAPI();
        if (store && store->res_string_distinct && TqexGpuStoreEnabled() &&
            TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
            const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[src_col_pre]);
            const uint64_t th = TqexGpuTableHash(dt);
            plan.aggregate_backend.Wait();
            if (EnsureGpuVarcharNativeCompColumn(ctx.client, dt, th, total_rows, col_si, store)) {
                uint64_t distinct_count = 0;
                if (store->res_string_distinct(th, total_rows,
                                               static_cast<uint32_t>(col_si.GetPrimaryIndex()),
                                               &distinct_count) == 0) {
                    results.assign(1, {});
                    results[0].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                    results[0].int64_value = static_cast<int64_t>(distinct_count);
                    TraceFixedScanReduce("tl_res_string_distinct", distinct_count);
                    return true;
                }
            }
        }
    }
#endif
    if (state.resident_cache_build && total_rows <= TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS) {
        return false;
    }
    const auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    const auto workers = FixedScanWorkers(ctx, runtime);
    if (!workers) {
        return false;
    }

    plan.aggregate_backend.Wait();
    const uint64_t budget =
        std::min(TqexResidentTotalLiveBytes(), TqexResidentExecutionHeadroomBytes());
    std::unique_ptr<void, decltype(api->destroy)> gpu(
        api->create(workers, total_rows, budget), api->destroy);
    if (!gpu) {
        return false;
    }

    const idx_t src_col = NumericCast<idx_t>(agg.backend_spec.input_index);
    std::atomic<bool> saw_empty{false};

    bool completed = false;
#ifdef TQEX_PACKED_VARCHAR_130
    if (!scan.column_ids[src_col].IsVirtualColumn() && !ScanFiltersPushed(plan)) {
        auto &dt = table.Cast<DuckTableEntry>();
        if (TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
            const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[src_col]);
            auto acq_u = [&](unsigned w, unsigned s, StringDistinctSlot *out_s) {
                return api->acquire_slot(gpu.get(), w, s, out_s);
            };
            auto sub_u = [&](unsigned w, unsigned s, unsigned r, unsigned b) {
                return api->submit_slot(gpu.get(), w, s, r, b);
            };
            auto acq_f = [&](unsigned w, unsigned s, FsstBatchSlot *out_s) {
                return api->acquire_fsst_slot(gpu.get(), w, s, out_s);
            };
            auto sub_f = [&](unsigned w, unsigned s, unsigned r, unsigned cb, unsigned ns, unsigned nb) {
                return api->submit_fsst_slot(gpu.get(), w, s, r, cb, ns, nb);
            };
            using Pusher = TqexDualStringPusher<StringDistinctSlot, decltype(acq_u), decltype(sub_u),
                                                decltype(acq_f), decltype(sub_f)>;
            std::vector<std::unique_ptr<Pusher>> pushers;
            pushers.reserve(workers);
            for (unsigned w = 0; w < workers; ++w) {
                pushers.emplace_back(new Pusher(w, kStrDistinctMaxRows, kStrDistinctMaxBytes, false,
                                                acq_u, sub_u, acq_f, sub_f));
            }
            struct alignas(64) DistinctCtr { uint64_t empties = 0; uint64_t nulls = 0; };
            std::vector<DistinctCtr> ctrs(workers);

            completed = TqexParallelScanPackedVarchar(
                ctx.client, dt, col_si, workers, /*need_null_vs_empty=*/true,
                [&](unsigned w, const PackedDictBlockView &dv, const std::vector<uint32_t> &counts) -> bool {
                    auto &p = *pushers[w];
                    for (uint32_t code = 1u; code < dv.entries; ++code) {
                        if (!counts[code]) continue;
                        uint32_t len = 0;
                        const uint8_t *ptr = dv.StringPtr(code, len);
                        if (len == 0u) {
                            ctrs[w].empties += counts[code];
                            continue;
                        }
                        if (!p.PushString(ptr, len, 1u)) return false;
                    }
                    return true;
                },
                [&](unsigned w, idx_t seg_start, const PackedFsstBlockView &fv, const uint32_t *clens,
                    PackedValidityReader &vreader) -> bool {
                    return pushers[w]->PushFsstSegment(seg_start, fv, clens, vreader,
                                                       /*check_null_vs_empty=*/true,
                                                       ctrs[w].empties, ctrs[w].nulls);
                },
                [&](unsigned w, DataChunk &chunk) -> bool {
                    auto &p = *pushers[w];
                    UnifiedVectorFormat f;
                    chunk.data[0].ToUnifiedFormat(chunk.size(), f);
                    const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
                    const bool all_valid = f.validity.AllValid();
                    for (idx_t i = 0; i < chunk.size(); ++i) {
                        const auto j = f.sel->get_index(i);
                        if (!all_valid && !f.validity.RowIsValid(j)) continue;
                        const uint32_t len = static_cast<uint32_t>(strs[j].GetSize());
                        if (len == 0u) {
                            ++ctrs[w].empties;
                            continue;
                        }
                        if (!p.PushString(reinterpret_cast<const uint8_t *>(strs[j].GetData()), len, 1u)) {
                            return false;
                        }
                    }
                    return true;
                });
            if (completed) {
                for (unsigned w = 0; w < workers; ++w) {
                    if (!pushers[w]->Flush()) { completed = false; break; }
                    if (ctrs[w].empties > 0) saw_empty.store(true, std::memory_order_relaxed);
                }
            }
            if (completed) goto tl_string_distinct_finish;
            return false;
        }
    }
#endif

    completed = RunFixedScanWorkers(
        ctx, scan, runtime, workers,
        [&](unsigned worker, DataChunk &chunk, const std::function<bool()> &next) {
            unsigned slot_idx = 0;
            StringDistinctSlot slot{};
            if (api->acquire_slot(gpu.get(), worker, slot_idx, &slot)) {
                return false;
            }
            unsigned nr = 0;
            unsigned nb = 0;
            slot.ends[0] = 0u;
            bool local_empty = false;

            // L1-resident direct-mapped dedup cache for DICTIONARY_VECTOR chunks
            constexpr uint32_t kCacheMask = 1023u;
            uint32_t seen_sel[1024]{};
            uint32_t seen_gen[1024]{};
            uint32_t gen = 0u;

            auto flush = [&]() -> bool {
                if (!nr) return true;
                if (api->submit_slot(gpu.get(), worker, slot_idx, nr, nb)) return false;
                nr = 0;
                nb = 0;
                slot_idx ^= 1u;
                if (api->acquire_slot(gpu.get(), worker, slot_idx, &slot)) return false;
                slot.ends[0] = 0u;
                return true;
            };

            while (next()) {
                const auto rows = chunk.size();
                auto &vec = chunk.data[src_col];
                const bool is_dict = vec.GetVectorType() == VectorType::DICTIONARY_VECTOR;
                UnifiedVectorFormat f;
                vec.ToUnifiedFormat(rows, f);
                const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
                const bool all_valid = f.validity.AllValid();
                if (is_dict) {
                    if (++gen == 0u) {
                        std::memset(seen_gen, 0, sizeof(seen_gen));
                        gen = 1u;
                    }
                }
                const char *prev_data = nullptr;
                uint32_t prev_len = UINT32_MAX;

                for (idx_t i = 0; i < rows; ++i) {
                    const auto j = f.sel->get_index(i);
                    if (!all_valid && !f.validity.RowIsValid(j)) continue;
                    if (is_dict) {
                        const uint32_t h = static_cast<uint32_t>(j) & kCacheMask;
                        if (seen_gen[h] == gen && seen_sel[h] == static_cast<uint32_t>(j)) continue;
                        seen_gen[h] = gen;
                        seen_sel[h] = static_cast<uint32_t>(j);
                    }
                    const auto &s = strs[j];
                    const uint32_t len = static_cast<uint32_t>(s.GetSize());
                    if (len == 0u) {
                        local_empty = true;
                        continue;
                    }
                    if (len > kStrDistinctMaxBytes) return false;
                    const char *ptr = s.GetData();
                    if (len == prev_len && prev_data && std::memcmp(ptr, prev_data, len) == 0) {
                        continue;
                    }
                    if (nr == kStrDistinctMaxRows || nb + len > kStrDistinctMaxBytes) {
                        if (!flush()) return false;
                        prev_data = nullptr;
                        prev_len = UINT32_MAX;
                    }
                    std::memcpy(slot.bytes + nb, ptr, len);
                    prev_data = reinterpret_cast<const char *>(slot.bytes + nb);
                    prev_len = len;
                    nb += len;
                    slot.ends[++nr] = nb;
                }
            }
            if (local_empty) saw_empty.store(true, std::memory_order_relaxed);
            if (nr && api->submit_slot(gpu.get(), worker, slot_idx, nr, nb)) return false;
            return true;
        });

    if (!completed) {
        return false;
    }
#ifdef TQEX_PACKED_VARCHAR_130
tl_string_distinct_finish:
#endif
    uint64_t distinct_count = 0;
    const int rc = api->finish(gpu.get(), &distinct_count);
    if (rc != 0) {
        return false;
    }
    if (saw_empty.load(std::memory_order_relaxed)) {
        distinct_count += 1ULL;
    }
    results.assign(1, {});
    results[0].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
    results[0].int64_value = static_cast<int64_t>(distinct_count);
    TraceFixedScanReduce("tl_string_distinct", distinct_count);
    return true;
}

static bool TryTlStringKeyAggScan(ExecutionContext &ctx, const NativePlan &p,
                                  TqexExecutionSourceState &state, DataChunk &out) {
    using namespace tqex_tcr_fused;
    if (!p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !p.scan || !p.scan->bind_data || p.scan->function.name != "seq_scan" ||
        state.resident_cache_hit || p.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !p.grouped_filtered_topn || p.grouped_unordered_limit || p.grouped_ordered_full ||
        p.grouped_keys.size() != 1 || p.grouped_keys[0].logical_type != LogicalType::VARCHAR ||
        !StringType::GetCollation(p.grouped_keys[0].logical_type).empty() ||
        !p.grouped_affine_outputs.empty() || !p.grouped_literal_outputs.empty() ||
        !p.scan->projection_ids.empty() || !p.filter_clauses.empty() || p.filter_program ||
        p.fused_expression_program || p.string_case || !p.expression_instructions.empty() ||
        !p.expression_outputs.empty() || p.string_filters.size() != 1 ||
        p.string_transforms.empty() || p.string_transforms.size() > 2 ||
        p.grouped_order_sources.size() != 1 || p.grouped_order_descending.size() != 1 ||
        p.grouped_limit < 1 || p.grouped_limit > 1024 || p.grouped_offset < 0 ||
        p.grouped_offset > 1024 || p.grouped_having_count_greater_than < 0) {
        return false;
    }

    // Identify transforms: length transform (BYTE_LENGTH or UTF8_CODEPOINT_LENGTH) + optional host extract.
    const NativeStringTransformSpec *len_tr = nullptr;
    const NativeStringTransformSpec *host_tr = nullptr;
    for (const auto &tr : p.string_transforms) {
        if (tr.kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH ||
            tr.kind == TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH) {
            if (len_tr) return false;
            len_tr = &tr;
        } else if (tr.kind == TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT) {
            if (host_tr) return false;
            host_tr = &tr;
        } else {
            return false;
        }
    }
    if (!len_tr) return false;
    const idx_t src_col = len_tr->input_index;
    if (host_tr && host_tr->input_index != src_col) return false;
    if (src_col >= p.scan->output_types.size() ||
        p.scan->output_types[src_col].id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(p.scan->output_types[src_col]).empty()) {
        return false;
    }
    const idx_t key_src = p.grouped_keys[0].runtime_source_index;
    if (host_tr) {
        if (key_src != host_tr->output_index) return false;
    } else {
        if (key_src != src_col) return false;
    }

    // Validate VARCHAR <> '' filter on src_col (pushed or unpushed single string filter).
    const auto &sf = p.string_filters[0];
    if (sf.input_index != src_col || sf.negate ||
        sf.kind != TQEX_STRING_PREDICATE_NE || !sf.literal.empty()) {
        return false;
    }
    if (ScanFiltersPushed(p)) {
        if (p.scan->table_filters->filters.size() != 1) return false;
        const auto &tf_entry = *p.scan->table_filters->filters.begin();
        if (tf_entry.first != src_col || !TlTableFilterIsNonEmptyString(*tf_entry.second)) {
            return false;
        }
    }

    // Validate aggregates: AVG(len), COUNT(*), optional MIN(src_col).
    const idx_t avg_idx = p.grouped_order_avg_aggregate_index;
    const idx_t cnt_idx = p.grouped_having_count_aggregate_index;
    if (avg_idx >= p.grouped_aggregates.size() || cnt_idx >= p.grouped_aggregates.size() ||
        avg_idx == cnt_idx || p.grouped_aggregates.size() < 2 || p.grouped_aggregates.size() > 3 ||
        p.grouped_order_sources[0] != 1 + avg_idx) {
        return false;
    }
    idx_t min_idx = DConstants::INVALID_INDEX;
    for (idx_t i = 0; i < p.grouped_aggregates.size(); ++i) {
        const auto &a = p.grouped_aggregates[i];
        if (i == avg_idx) {
            if (a.string_min || a.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_AVG ||
                a.runtime_input_index != len_tr->output_index ||
                a.result_type != LogicalType::DOUBLE)
                return false;
        } else if (i == cnt_idx) {
            if (a.string_min || a.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
                a.result_type != LogicalType::BIGINT)
                return false;
        } else {
            if (!a.string_min || a.runtime_input_index != src_col ||
                a.result_type != LogicalType::VARCHAR || min_idx != DConstants::INVALID_INDEX)
                return false;
            min_idx = i;
        }
    }
    for (auto src : p.grouped_output_sources) {
        if (src > p.grouped_aggregates.size()) return false;
    }

    const auto &scan = *p.scan;
    auto &table = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table.IsDuckTable() || !table.ParentCatalog().GetAttached().IsReadOnly()) {
        return false;
    }
    const auto total_rows = table.GetStorage().GetTotalRows();
    if (total_rows == 0 || total_rows > (1ull << 27)) {
        return false;
    }
    const auto *api = p.aggregate_backend.Metadata()->StringKeyAggTLAPI();
    if (!api) {
        return false;
    }
#ifdef TQEX_PACKED_VARCHAR_130
    if (!scan.column_ids[src_col].IsVirtualColumn()) {
        auto &dt = table.Cast<DuckTableEntry>();
        const auto *store = p.aggregate_backend.Metadata()->GpuColumnStoreAPI();
        if (store && store->res_string_key_agg && TqexGpuStoreEnabled() &&
            TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
            const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[src_col]);
            const uint64_t th = TqexGpuTableHash(dt);
            p.aggregate_backend.Wait();
            if (EnsureGpuVarcharNativeCompColumn(ctx.client, dt, th, total_rows, col_si, store)) {
                struct ResEmitRow {
                    string key;
                    uint64_t count = 0;
                    uint64_t len_sum = 0;
                    string min_val;
                    bool min_is_null = true;
                };
                std::vector<ResEmitRow> res_emitted;
                auto res_emit_cb = [](void *u, const uint8_t *kb, uint32_t kl, uint64_t cnt, uint64_t lsum,
                                      const uint8_t *mb, uint32_t ml, int32_t min_null) -> int {
                    auto &vec = *static_cast<std::vector<ResEmitRow> *>(u);
                    ResEmitRow r;
                    if (kb && kl) r.key.assign(reinterpret_cast<const char *>(kb), kl);
                    r.count = cnt;
                    r.len_sum = lsum;
                    r.min_is_null = min_null != 0;
                    if (!r.min_is_null && mb && ml) r.min_val.assign(reinterpret_cast<const char *>(mb), ml);
                    vec.push_back(std::move(r));
                    return 0;
                };
                const int32_t do_host_r = host_tr ? 1 : 0;
                const int32_t byte_len_r = (len_tr->kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH) ? 1 : 0;
                const int32_t want_min_r = (min_idx != DConstants::INVALID_INDEX) ? 1 : 0;
                const unsigned window_r = static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
                const int res_rc = store->res_string_key_agg(
                    th, total_rows, static_cast<uint32_t>(col_si.GetPrimaryIndex()),
                    do_host_r, byte_len_r, want_min_r, /*filter_nonempty=*/1,
                    static_cast<uint64_t>(p.grouped_having_count_greater_than),
                    p.grouped_order_descending[0] ? 1 : 0, window_r, res_emit_cb, &res_emitted);
                if (res_rc == 0) {
                    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(p.grouped_offset), res_emitted.size());
                    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(p.grouped_limit), res_emitted.size());
                    out.SetCardinality(end - begin);
                    for (idx_t i = begin; i < end; ++i) {
                        const auto &r = res_emitted[i];
                        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
                            const auto src = p.grouped_output_sources[col];
                            Value val;
                            if (src == 0) {
                                val = Value(r.key);
                            } else if (src == 1 + avg_idx) {
                                val = Value::DOUBLE(double(r.len_sum) / double(r.count));
                            } else if (src == 1 + cnt_idx) {
                                val = Value::BIGINT(static_cast<int64_t>(r.count));
                            } else if (min_idx != DConstants::INVALID_INDEX && src == 1 + min_idx) {
                                val = r.min_is_null ? Value(LogicalType::VARCHAR) : Value(r.min_val);
                            }
                            out.SetValue(col, i - begin, std::move(val));
                        }
                    }
                    if (std::getenv("TQEX_LENGTH_AVG_TRACE")) {
                        std::fprintf(stderr, "TQEX_RES_STRING_KEY_AGG rows_out=%llu host=%d byte_len=%d\n",
                                     static_cast<unsigned long long>(end - begin), do_host_r, byte_len_r);
                    }
                    return true;
                }
            }
        }
    }
#endif
    if (state.resident_cache_build || !ScanFiltersPushed(p)) {
        return false;
    }

    const auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    const auto workers = FixedScanWorkers(ctx, runtime);
    if (!workers) {
        return false;
    }

    p.aggregate_backend.Wait();
    const uint64_t budget =
        std::min(TqexResidentTotalLiveBytes(), TqexResidentExecutionHeadroomBytes());
    const int32_t do_host = host_tr ? 1 : 0;
    const int32_t byte_len = (len_tr->kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH) ? 1 : 0;
    const int32_t want_min = (min_idx != DConstants::INVALID_INDEX) ? 1 : 0;
    std::unique_ptr<void, decltype(api->destroy)> gpu(
        api->create(workers, total_rows, budget, do_host, byte_len, want_min), api->destroy);
    if (!gpu) {
        if (std::getenv("TQEX_LENGTH_AVG_TRACE")) {
            std::fprintf(stderr, "TQEX_TL_STRING_KEY_AGG create_failed rows=%llu budget=%llu\n",
                         static_cast<unsigned long long>(total_rows),
                         static_cast<unsigned long long>(budget));
        }
        return false;
    }

    bool completed = false;
#ifdef TQEX_PACKED_VARCHAR_130
    if (!scan.column_ids[src_col].IsVirtualColumn()) {
        auto &dt = table.Cast<DuckTableEntry>();
        if (TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
            const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[src_col]);
            auto acq_u = [&](unsigned w, unsigned s, StringKeyAggSlot *out_s) {
                return api->acquire_slot(gpu.get(), w, s, out_s);
            };
            auto sub_u = [&](unsigned w, unsigned s, unsigned r, unsigned b) {
                return api->submit_slot(gpu.get(), w, s, r, b);
            };
            auto acq_f = [&](unsigned w, unsigned s, FsstBatchSlot *out_s) {
                return api->acquire_fsst_slot(gpu.get(), w, s, out_s);
            };
            auto sub_f = [&](unsigned w, unsigned s, unsigned r, unsigned cb, unsigned ns, unsigned nb) {
                return api->submit_fsst_slot(gpu.get(), w, s, r, cb, ns, nb);
            };
            using Pusher = TqexDualStringPusher<StringKeyAggSlot, decltype(acq_u), decltype(sub_u),
                                                decltype(acq_f), decltype(sub_f)>;
            std::vector<std::unique_ptr<Pusher>> pushers;
            pushers.reserve(workers);
            for (unsigned w = 0; w < workers; ++w) {
                pushers.emplace_back(new Pusher(w, kStrAggMaxRows, kStrAggMaxBytes, true,
                                                acq_u, sub_u, acq_f, sub_f));
            }
            struct alignas(64) DummyCtr { uint64_t e = 0; uint64_t n = 0; };
            std::vector<DummyCtr> ctrs(workers);

            completed = TqexParallelScanPackedVarchar(
                ctx.client, dt, col_si, workers, /*need_null_vs_empty=*/false,
                [&](unsigned w, const PackedDictBlockView &dv, const std::vector<uint32_t> &counts) -> bool {
                    auto &p_w = *pushers[w];
                    for (uint32_t code = 1u; code < dv.entries; ++code) {
                        const uint32_t wt = counts[code];
                        if (!wt) continue;
                        uint32_t len = 0;
                        const uint8_t *ptr = dv.StringPtr(code, len);
                        if (len == 0u) continue;
                        if (!p_w.PushString(ptr, len, wt)) return false;
                    }
                    return true;
                },
                [&](unsigned w, idx_t seg_start, const PackedFsstBlockView &fv, const uint32_t *clens,
                    PackedValidityReader &vreader) -> bool {
                    return pushers[w]->PushFsstSegment(seg_start, fv, clens, vreader,
                                                       /*check_null_vs_empty=*/false,
                                                       ctrs[w].e, ctrs[w].n);
                },
                [&](unsigned w, DataChunk &chunk) -> bool {
                    auto &p_w = *pushers[w];
                    UnifiedVectorFormat f;
                    chunk.data[0].ToUnifiedFormat(chunk.size(), f);
                    const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
                    const bool all_valid = f.validity.AllValid();
                    for (idx_t i = 0; i < chunk.size(); ++i) {
                        const auto j = f.sel->get_index(i);
                        if (!all_valid && !f.validity.RowIsValid(j)) continue;
                        const uint32_t len = static_cast<uint32_t>(strs[j].GetSize());
                        if (len == 0u) continue;
                        if (!p_w.PushString(reinterpret_cast<const uint8_t *>(strs[j].GetData()), len, 1u)) {
                            return false;
                        }
                    }
                    return true;
                });
            if (completed) {
                for (unsigned w = 0; w < workers; ++w) {
                    if (!pushers[w]->Flush()) { completed = false; break; }
                }
            }
            if (completed) goto tl_string_key_agg_finish;
            return false;
        }
    }
#endif

    completed = RunFixedScanWorkers(
        ctx, scan, runtime, workers,
        [&](unsigned worker, DataChunk &chunk, const std::function<bool()> &next) {
            unsigned slot_idx = 0;
            StringKeyAggSlot slot{};
            if (api->acquire_slot(gpu.get(), worker, slot_idx, &slot)) {
                return false;
            }
            unsigned nr = 0;
            unsigned nb = 0;
            slot.ends[0] = 0u;

            // Direct-to-pinned-slot DictionaryId dedup (zero double-copy, zero vector alloc!)
            constexpr uint32_t kUnseen = UINT32_MAX;
            constexpr uint32_t kSkipMarker = UINT32_MAX - 1u;
            std::string cur_dict_id;
            std::vector<uint32_t> dict_slot_pos;

            auto flush = [&]() -> bool {
                if (!nr) return true;
                if (api->submit_slot(gpu.get(), worker, slot_idx, nr, nb)) return false;
                nr = 0;
                nb = 0;
                slot_idx ^= 1u;
                if (api->acquire_slot(gpu.get(), worker, slot_idx, &slot)) return false;
                slot.ends[0] = 0u;
                if (!dict_slot_pos.empty()) {
                    dict_slot_pos.assign(dict_slot_pos.size(), kUnseen);
                }
                return true;
            };

            while (next()) {
                const auto rows = chunk.size();
                auto &vec = chunk.data[src_col];
                const bool is_dict =
                    vec.GetVectorType() == VectorType::DICTIONARY_VECTOR &&
                    DictionaryVector::DictionarySize(vec).IsValid() &&
                    !DictionaryVector::DictionaryId(vec).empty() &&
                    DictionaryVector::Child(vec).GetVectorType() == VectorType::FLAT_VECTOR;
                UnifiedVectorFormat f;
                vec.ToUnifiedFormat(rows, f);
                const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
                const bool all_valid = f.validity.AllValid();

                if (is_dict) {
                    const auto &did = DictionaryVector::DictionaryId(vec);
                    const idx_t dsize = DictionaryVector::DictionarySize(vec).GetIndex();
                    if (did != cur_dict_id || dsize != dict_slot_pos.size()) {
                        cur_dict_id = did;
                        dict_slot_pos.assign(dsize, kUnseen);
                    }
                    for (idx_t i = 0; i < rows; ++i) {
                        const uint32_t j = static_cast<uint32_t>(f.sel->get_index(i));
                        uint32_t pos = dict_slot_pos[j];
                        if (pos != kUnseen) {
                            if (pos != kSkipMarker) slot.weights[pos] += 1u;
                            continue;
                        }
                        if (!all_valid && !f.validity.RowIsValid(j)) {
                            dict_slot_pos[j] = kSkipMarker;
                            continue;
                        }
                        const auto &s = strs[j];
                        const uint32_t len = static_cast<uint32_t>(s.GetSize());
                        if (len == 0u) {
                            dict_slot_pos[j] = kSkipMarker;
                            continue;
                        }
                        if (len > kStrAggMaxBytes) return false;
                        if (nr == kStrAggMaxRows || nb + len > kStrAggMaxBytes) {
                            if (!flush()) return false;
                        }
                        pos = nr;
                        std::memcpy(slot.bytes + nb, s.GetData(), len);
                        nb += len;
                        slot.weights[pos] = 1u;
                        slot.ends[++nr] = nb;
                        dict_slot_pos[j] = pos;
                    }
                    continue;
                }

                if (!cur_dict_id.empty()) {
                    cur_dict_id.clear();
                    dict_slot_pos.clear();
                }

                const char *prev_data = nullptr;
                uint32_t prev_len = UINT32_MAX;
                for (idx_t i = 0; i < rows; ++i) {
                    const auto j = f.sel->get_index(i);
                    if (!all_valid && !f.validity.RowIsValid(j)) {
                        continue;
                    }
                    const auto &s = strs[j];
                    const uint32_t len = static_cast<uint32_t>(s.GetSize());
                    if (len == 0u) continue;
                    if (len > kStrAggMaxBytes) return false;
                    const char *ptr = s.GetData();
                    if (nr > 0 && len == prev_len && prev_data &&
                        std::memcmp(ptr, prev_data, len) == 0) {
                        slot.weights[nr - 1u] += 1u;
                        continue;
                    }
                    if (nr == kStrAggMaxRows || nb + len > kStrAggMaxBytes) {
                        if (!flush()) return false;
                        prev_data = nullptr;
                        prev_len = UINT32_MAX;
                    }
                    std::memcpy(slot.bytes + nb, ptr, len);
                    prev_data = reinterpret_cast<const char *>(slot.bytes + nb);
                    prev_len = len;
                    nb += len;
                    slot.weights[nr] = 1u;
                    slot.ends[++nr] = nb;
                }
            }
            if (nr && api->submit_slot(gpu.get(), worker, slot_idx, nr, nb)) return false;
            return true;
        });

    if (!completed) {
        return false;
    }
#ifdef TQEX_PACKED_VARCHAR_130
tl_string_key_agg_finish:
#endif

    struct EmitRow {
        string key;
        uint64_t count = 0;
        uint64_t len_sum = 0;
        string min_val;
        bool min_is_null = true;
    };
    std::vector<EmitRow> emitted;
    auto emit_cb = [](void *u, const uint8_t *kb, uint32_t kl, uint64_t cnt, uint64_t lsum,
                      const uint8_t *mb, uint32_t ml, int32_t min_null) -> int {
        auto &vec = *static_cast<std::vector<EmitRow> *>(u);
        EmitRow r;
        if (kb && kl) r.key.assign(reinterpret_cast<const char *>(kb), kl);
        r.count = cnt;
        r.len_sum = lsum;
        r.min_is_null = min_null != 0;
        if (!r.min_is_null && mb && ml) r.min_val.assign(reinterpret_cast<const char *>(mb), ml);
        vec.push_back(std::move(r));
        return 0;
    };

    const unsigned window = static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
    const int rc = api->finish(gpu.get(), static_cast<uint64_t>(p.grouped_having_count_greater_than),
                               p.grouped_order_descending[0] ? 1 : 0, window, emit_cb, &emitted);
    if (rc == 1) {
        if (std::getenv("TQEX_LENGTH_AVG_TRACE")) {
            std::fprintf(stderr, "TQEX_TL_STRING_KEY_AGG finish_retry\n");
        }
        return false;
    }
    if (rc != 0) {
        throw ExecutorException("TileLang string key agg finish failed");
    }

    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(p.grouped_offset), emitted.size());
    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(p.grouped_limit), emitted.size());
    out.SetCardinality(end - begin);
    for (idx_t i = begin; i < end; ++i) {
        const auto &r = emitted[i];
        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
            const auto src = p.grouped_output_sources[col];
            Value val;
            if (src == 0) {
                val = Value(r.key);
            } else if (src == 1 + avg_idx) {
                val = Value::DOUBLE(double(r.len_sum) / double(r.count));
            } else if (src == 1 + cnt_idx) {
                val = Value::BIGINT(static_cast<int64_t>(r.count));
            } else if (min_idx != DConstants::INVALID_INDEX && src == 1 + min_idx) {
                val = r.min_is_null ? Value(LogicalType::VARCHAR) : Value(r.min_val);
            }
            out.SetValue(col, i - begin, std::move(val));
        }
    }
    if (std::getenv("TQEX_LENGTH_AVG_TRACE")) {
        std::fprintf(stderr, "TQEX_TL_STRING_KEY_AGG rows_out=%llu host=%d byte_len=%d\n",
                     static_cast<unsigned long long>(end - begin), do_host, byte_len);
    }
    return true;
}

static bool TryTlStringContainsCountScan(ExecutionContext &ctx, const NativePlan &plan,
                                         const TqexExecutionSourceState &state,
                                         vector<tqex_aggregate_result> &results) {
    using namespace tqex_tcr_fused;
    const bool tr = std::getenv("TQEX_FIXED_SCAN_TRACE") != nullptr;
    if (plan.aggregates.size() != 1 || plan.string_filters.size() != 1) {
        if (tr) std::fprintf(stderr, "tl_contains_count skip agg=%zu sf=%zu\n",
                             plan.aggregates.size(), plan.string_filters.size());
        return false;
    }
    if (state.resident_cache_hit || plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan" ||
        !plan.scan->projection_ids.empty() || plan.filter_program || !plan.filter_clauses.empty() ||
        plan.filter_root_index >= 0 || plan.fused_expression_program ||
        !plan.string_transforms.empty() || plan.string_case ||
        !plan.expression_instructions.empty() || !plan.expression_outputs.empty() ||
        !plan.ungrouped_affine_outputs.empty()) {
        if (tr) std::fprintf(stderr, "tl_contains_count reject=base hit=%d filt=%d proj=%zu root=%d\n",
                             (int)state.resident_cache_hit, (int)plan.filter_clauses.size(),
                             plan.scan ? plan.scan->projection_ids.size() : 0, plan.filter_root_index);
        return false;
    }
    const auto &agg = plan.aggregates[0];
    const auto &sf = plan.string_filters[0];
    const auto &scan = *plan.scan;
    if (agg.string_distinct || agg.decimal_product_sum ||
        agg.backend_spec.kind != TQEX_AGGREGATE_KIND_COUNT_STAR ||
        agg.result_type != LogicalType::BIGINT ||
        sf.kind != TQEX_STRING_PREDICATE_LIKE || sf.like_kind != TQEX_STRING_LIKE_CONTAINS ||
        sf.literal.empty() || sf.literal.size() > kStrContainsMaxLiteral ||
        sf.input_index >= scan.output_types.size() ||
        scan.output_types[sf.input_index].id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(scan.output_types[sf.input_index]).empty()) {
        if (tr) std::fprintf(stderr, "tl_contains_count reject=spec kind=%d sf_kind=%d like=%d in=%llu out=%zu\n",
                             (int)agg.backend_spec.kind, (int)sf.kind, (int)sf.like_kind,
                             (unsigned long long)sf.input_index, scan.output_types.size());
        return false;
    }
    // Verify no non-VARCHAR or extra pushed filters would be skipped when scanning raw column.
    if (scan.table_filters && !scan.table_filters->filters.empty()) {
        if (scan.table_filters->filters.size() != 1 ||
            !scan.table_filters->filters.count(sf.input_index) ||
            !StorageOwnsAllStringPredicates(plan)) {
            if (tr) std::fprintf(stderr, "tl_contains_count reject=tf size=%zu owns=%d\n",
                                 scan.table_filters->filters.size(), (int)StorageOwnsAllStringPredicates(plan));
            return false;
        }
    }
    auto &table = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table.IsDuckTable() || !table.ParentCatalog().GetAttached().IsReadOnly()) {
        return false;
    }
    const auto total_rows = table.GetStorage().GetTotalRows();
    if (total_rows == 0 || total_rows > (1ull << 27)) {
        return false;
    }
    const auto *api = plan.aggregate_backend.Metadata()->StringContainsTLAPI();
    if (!api) {
        if (tr) std::fprintf(stderr, "tl_contains_count reject=no_api\n");
        return false;
    }
#ifdef TQEX_PACKED_VARCHAR_130
    if (!scan.column_ids[sf.input_index].IsVirtualColumn()) {
        auto &dt = table.Cast<DuckTableEntry>();
        const auto *store = plan.aggregate_backend.Metadata()->GpuColumnStoreAPI();
        if (store && store->res_string_contains_count && TqexGpuStoreEnabled() &&
            TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
            const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[sf.input_index]);
            const uint64_t th = TqexGpuTableHash(dt);
            plan.aggregate_backend.Wait();
            if (EnsureGpuVarcharNativeCompColumn(ctx.client, dt, th, total_rows, col_si, store)) {
                uint64_t matched = 0;
                if (store->res_string_contains_count(
                        th, total_rows, static_cast<uint32_t>(col_si.GetPrimaryIndex()),
                        reinterpret_cast<const uint8_t *>(sf.literal.data()),
                        static_cast<uint32_t>(sf.literal.size()),
                        sf.negate ? 1 : 0, &matched) == 0) {
                    results.assign(1, {});
                    results[0].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                    results[0].int64_value = static_cast<int64_t>(matched);
                    TraceFixedScanReduce("tl_res_contains_count", matched);
                    return true;
                }
            }
        }
    }
#endif
    if (state.resident_cache_build && total_rows <= TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS) {
        if (tr) std::fprintf(stderr, "tl_contains_count reject=cache_build rows=%llu\n",
                             (unsigned long long)total_rows);
        return false;
    }

    // Scan ONLY the single filter column with empty table_filters (no ROW_ID, no CPU contains()).
    NativeScanSpec slim_scan;
    slim_scan.function = scan.function;
    slim_scan.bind_data = scan.bind_data->Copy();
    slim_scan.column_ids.push_back(scan.column_ids[sf.input_index]);
    slim_scan.output_types.push_back(scan.output_types[sf.input_index]);
    TableFilterSet empty_filters;
    auto runtime = CreateNativeScanRuntimeState(ctx, slim_scan, &empty_filters, true);
    auto *global = runtime.global_state.get();
    if (!global || !runtime.local_state) {
        if (tr) std::fprintf(stderr, "tl_contains_count reject=no_rt\n");
        return false;
    }
    const unsigned workers = std::min<idx_t>(
        {kMaxWorkers, idx_t(TaskScheduler::GetScheduler(ctx.client).NumberOfThreads()),
         std::max<idx_t>(1, global->MaxThreads())});
    if (!workers) {
        return false;
    }

    const auto t0_c = std::chrono::steady_clock::now();
    plan.aggregate_backend.Wait();
    std::unique_ptr<void, decltype(api->destroy)> gpu(
        api->create(workers, sf.literal.data(), static_cast<unsigned>(sf.literal.size()),
                    sf.negate ? 1 : 0, /*count_only=*/1),
        api->destroy);
    const auto t1_c = std::chrono::steady_clock::now();
    if (!gpu) {
        if (tr) std::fprintf(stderr, "tl_contains_count reject=create_fail w=%u\n", workers);
        return false;
    }

    const uint32_t pat_len = static_cast<uint32_t>(sf.literal.size());
    const bool negate = sf.negate != 0;
    std::atomic<uint64_t> short_matches{0};

#ifdef TQEX_PACKED_VARCHAR_130
    if (!scan.column_ids[sf.input_index].IsVirtualColumn()) {
        auto &dt = table.Cast<DuckTableEntry>();
        if (TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
            const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[sf.input_index]);
            auto acq_u = [&](unsigned w, unsigned s, StringContainsSlot *out_s) {
                return api->acquire_slot(gpu.get(), w, s, out_s);
            };
            auto sub_u = [&](unsigned w, unsigned s, unsigned r, unsigned b) {
                return api->submit_slot(gpu.get(), w, s, r, b, 0);
            };
            auto acq_f = [&](unsigned w, unsigned s, FsstBatchSlot *out_s) {
                return api->acquire_fsst_slot(gpu.get(), w, s, out_s);
            };
            auto sub_f = [&](unsigned w, unsigned s, unsigned r, unsigned cb, unsigned ns, unsigned nb) {
                return api->submit_fsst_slot(gpu.get(), w, s, r, cb, ns, nb);
            };
            using Pusher = TqexDualStringPusher<StringContainsSlot, decltype(acq_u), decltype(sub_u),
                                                decltype(acq_f), decltype(sub_f)>;
            std::vector<std::unique_ptr<Pusher>> pushers;
            pushers.reserve(workers);
            for (unsigned w = 0; w < workers; ++w) {
                pushers.emplace_back(new Pusher(w, kStrContainsMaxRows, kStrContainsMaxBytes, true,
                                                acq_u, sub_u, acq_f, sub_f));
            }
            struct alignas(64) ContainsCtr { uint64_t short_m = 0; uint64_t empties = 0; uint64_t nulls = 0; };
            std::vector<ContainsCtr> ctrs(workers);

            bool ok_packed = TqexParallelScanPackedVarchar(
                ctx.client, dt, col_si, workers, /*need_null_vs_empty=*/negate,
                [&](unsigned w, const PackedDictBlockView &dv, const std::vector<uint32_t> &counts) -> bool {
                    auto &p_w = *pushers[w];
                    for (uint32_t code = 1u; code < dv.entries; ++code) {
                        const uint32_t wt = counts[code];
                        if (!wt) continue;
                        uint32_t len = 0;
                        const uint8_t *ptr = dv.StringPtr(code, len);
                        if (len < pat_len) {
                            if (negate) ctrs[w].short_m += wt;
                            continue;
                        }
                        if (!p_w.PushString(ptr, len, wt)) return false;
                    }
                    return true;
                },
                [&](unsigned w, idx_t seg_start, const PackedFsstBlockView &fv, const uint32_t *clens,
                    PackedValidityReader &vreader) -> bool {
                    return pushers[w]->PushFsstSegment(seg_start, fv, clens, vreader,
                                                       /*check_null_vs_empty=*/negate,
                                                       ctrs[w].empties, ctrs[w].nulls);
                },
                [&](unsigned w, DataChunk &chunk) -> bool {
                    auto &p_w = *pushers[w];
                    UnifiedVectorFormat f;
                    chunk.data[0].ToUnifiedFormat(chunk.size(), f);
                    const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
                    const bool all_valid = f.validity.AllValid();
                    for (idx_t i = 0; i < chunk.size(); ++i) {
                        const auto j = f.sel->get_index(i);
                        if (!all_valid && !f.validity.RowIsValid(j)) continue;
                        const uint32_t len = static_cast<uint32_t>(strs[j].GetSize());
                        if (len < pat_len) {
                            if (negate) ++ctrs[w].short_m;
                            continue;
                        }
                        if (!p_w.PushString(reinterpret_cast<const uint8_t *>(strs[j].GetData()), len, 1u)) {
                            return false;
                        }
                    }
                    return true;
                });
            if (ok_packed) {
                uint64_t extra = 0;
                for (unsigned w = 0; w < workers; ++w) {
                    if (!pushers[w]->Flush()) { ok_packed = false; break; }
                    extra += ctrs[w].short_m + (negate ? ctrs[w].empties : 0ULL);
                }
                if (ok_packed) {
                    const auto t2_c = std::chrono::steady_clock::now();
                    short_matches.store(extra, std::memory_order_relaxed);
                    uint64_t gpu_count = 0;
                    if (api->finish_count(gpu.get(), &gpu_count) != 0) return false;
                    const auto t3_c = std::chrono::steady_clock::now();
                    if (std::getenv("TQEX_FIXED_SCAN_TRACE")) {
                        auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
                            return std::chrono::duration<double, std::milli>(b - a).count();
                        };
                        std::fprintf(stderr, "TQEX_TL_CONTAINS_PHASE create=%.1fms scan=%.1fms finish=%.1fms\n",
                                     ms(t0_c, t1_c), ms(t1_c, t2_c), ms(t2_c, t3_c));
                    }
                    const uint64_t total = gpu_count + short_matches.load(std::memory_order_relaxed);
                    results.assign(1, {});
                    results[0].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                    results[0].int64_value = static_cast<int64_t>(total);
                    TraceFixedScanReduce("tl_string_contains_count", total);
                    return true;
                }
            }
            return false;
        }
    }
#endif

    std::atomic<bool> failed{false};
    vector<std::exception_ptr> errors(workers);

    auto run = [&](unsigned worker) {
        try {
            TableFunctionInitInput init(slim_scan.bind_data.get(), slim_scan.column_ids,
                                        slim_scan.projection_ids, &empty_filters);
            auto local = worker ? slim_scan.function.init_local(ctx, init, global)
                                : std::move(runtime.local_state);
            if (!local) {
                failed = true;
                return;
            }
            TableFunctionInput args(slim_scan.bind_data.get(), local.get(), global);
            DataChunk chunk;
            chunk.Initialize(ctx.client, slim_scan.output_types);

            unsigned slot_idx = 0;
            StringContainsSlot slot{};
            if (api->acquire_slot(gpu.get(), worker, slot_idx, &slot)) {
                failed = true;
                return;
            }
            unsigned nr = 0;
            unsigned nb = 0;
            slot.ends[0] = 0u;
            uint64_t local_short = 0;

            // Direct-to-pinned-slot DictionaryId dedup (zero double-copy, zero vector alloc!)
            constexpr uint32_t kUnseen = UINT32_MAX;
            constexpr uint32_t kNullMarker = UINT32_MAX - 1u;
            constexpr uint32_t kShortMarker = UINT32_MAX - 2u;
            std::string cur_dict_id;
            std::vector<uint32_t> dict_slot_pos;

            auto flush = [&]() -> bool {
                if (!nr) return true;
                if (api->submit_slot(gpu.get(), worker, slot_idx, nr, nb, 0)) return false;
                nr = 0;
                nb = 0;
                slot_idx ^= 1u;
                if (api->acquire_slot(gpu.get(), worker, slot_idx, &slot)) return false;
                slot.ends[0] = 0u;
                if (!dict_slot_pos.empty()) {
                    dict_slot_pos.assign(dict_slot_pos.size(), kUnseen);
                }
                return true;
            };

            while (!failed.load(std::memory_order_relaxed)) {
                chunk.Reset();
                slim_scan.function.function(ctx.client, args, chunk);
                const auto rows = chunk.size();
                if (!rows) break;
                auto &vec = chunk.data[0];
                const bool is_dict =
                    vec.GetVectorType() == VectorType::DICTIONARY_VECTOR &&
                    DictionaryVector::DictionarySize(vec).IsValid() &&
                    !DictionaryVector::DictionaryId(vec).empty() &&
                    DictionaryVector::Child(vec).GetVectorType() == VectorType::FLAT_VECTOR;
                UnifiedVectorFormat f;
                vec.ToUnifiedFormat(rows, f);
                const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
                const bool all_valid = f.validity.AllValid();

                if (is_dict) {
                    const auto &did = DictionaryVector::DictionaryId(vec);
                    const idx_t dsize = DictionaryVector::DictionarySize(vec).GetIndex();
                    if (did != cur_dict_id || dsize != dict_slot_pos.size()) {
                        cur_dict_id = did;
                        dict_slot_pos.assign(dsize, kUnseen);
                    }
                    for (idx_t i = 0; i < rows; ++i) {
                        const uint32_t j = static_cast<uint32_t>(f.sel->get_index(i));
                        uint32_t pos = dict_slot_pos[j];
                        if (pos != kUnseen) {
                            if (pos < kShortMarker) {
                                slot.weights[pos] += 1u;
                            } else if (pos == kShortMarker && negate) {
                                ++local_short;
                            }
                            continue;
                        }
                        if (!all_valid && !f.validity.RowIsValid(j)) {
                            dict_slot_pos[j] = kNullMarker;
                            continue;
                        }
                        const auto &s = strs[j];
                        const uint32_t len = static_cast<uint32_t>(s.GetSize());
                        if (len < pat_len) {
                            dict_slot_pos[j] = kShortMarker;
                            if (negate) ++local_short;
                            continue;
                        }
                        if (len > kStrContainsMaxBytes) {
                            failed = true;
                            return;
                        }
                        if (nr == kStrContainsMaxRows || nb + len > kStrContainsMaxBytes) {
                            if (!flush()) {
                                failed = true;
                                return;
                            }
                        }
                        pos = nr;
                        std::memcpy(slot.bytes + nb, s.GetData(), len);
                        nb += len;
                        slot.weights[pos] = 1u;
                        slot.ends[++nr] = nb;
                        dict_slot_pos[j] = pos;
                    }
                    continue;
                }

                if (!cur_dict_id.empty()) {
                    cur_dict_id.clear();
                    dict_slot_pos.clear();
                }

                const char *prev_data = nullptr;
                uint32_t prev_len = UINT32_MAX;
                for (idx_t i = 0; i < rows; ++i) {
                    const auto j = f.sel->get_index(i);
                    if (!all_valid && !f.validity.RowIsValid(j)) continue;
                    const auto &s = strs[j];
                    const uint32_t len = static_cast<uint32_t>(s.GetSize());
                    if (len < pat_len) {
                        if (negate) ++local_short;
                        continue;
                    }
                    if (len > kStrContainsMaxBytes) {
                        failed = true;
                        return;
                    }
                    const char *ptr = s.GetData();
                    if (nr > 0 && len == prev_len && prev_data &&
                        std::memcmp(ptr, prev_data, len) == 0) {
                        slot.weights[nr - 1u] += 1u;
                        continue;
                    }
                    if (nr == kStrContainsMaxRows || nb + len > kStrContainsMaxBytes) {
                        if (!flush()) {
                            failed = true;
                            return;
                        }
                        prev_data = nullptr;
                        prev_len = UINT32_MAX;
                    }
                    std::memcpy(slot.bytes + nb, ptr, len);
                    prev_data = reinterpret_cast<const char *>(slot.bytes + nb);
                    prev_len = len;
                    nb += len;
                    slot.weights[nr] = 1u;
                    slot.ends[++nr] = nb;
                }
            }
            if (!failed.load(std::memory_order_relaxed) && nr) {
                if (api->submit_slot(gpu.get(), worker, slot_idx, nr, nb, 0)) {
                    failed = true;
                }
            }
            if (local_short) short_matches.fetch_add(local_short, std::memory_order_relaxed);
        } catch (...) {
            errors[worker] = std::current_exception();
            failed = true;
        }
    };

    vector<std::thread> threads;
    try {
        for (unsigned w = 1; w < workers; ++w) threads.emplace_back(run, w);
        run(0);
    } catch (...) {
        failed = true;
        for (auto &t : threads) t.join();
        throw;
    }
    for (auto &t : threads) t.join();
    for (auto &e : errors) {
        if (e) std::rethrow_exception(e);
    }
    if (failed.load()) {
        return false;
    }

    uint64_t gpu_count = 0;
    if (api->finish_count(gpu.get(), &gpu_count) != 0) {
        return false;
    }
    const uint64_t total = gpu_count + short_matches.load(std::memory_order_relaxed);
    results.assign(1, {});
    results[0].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
    results[0].int64_value = static_cast<int64_t>(total);
    TraceFixedScanReduce("tl_string_contains_count", total);
    return true;
}

static bool TryTlStreamedTextGroupedScan(ExecutionContext &ctx, const NativePlan &p,
                                         TqexExecutionSourceState &state, DataChunk &out) {
    using namespace tqex_tcr_fused;
    const bool tr = std::getenv("TQEX_SMALL_GROUP_TRACE") != nullptr;
    if (p.string_filters.size() < 2 || p.string_filters.size() > 3) {
        return false;
    }
    const LogicalType key_type =
        p.grouped_keys.empty() ? p.grouped_group_key_type : p.grouped_keys[0].logical_type;
    if (!p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !p.scan || !p.scan->bind_data || p.scan->function.name != "seq_scan" ||
        !p.scan->projection_ids.empty() || !p.scan->table_filters ||
        state.resident_cache_hit || state.resident_cache_build ||
        state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        p.grouped_filtered_topn || p.grouped_unordered_limit || p.grouped_ordered_full ||
        p.grouped_keys.size() > 1 || key_type != LogicalType::VARCHAR ||
        !StringType::GetCollation(key_type).empty() ||
        !p.grouped_affine_outputs.empty() || !p.grouped_literal_outputs.empty() ||
        !p.filter_clauses.empty() || p.filter_program || p.fused_expression_program ||
        !p.string_transforms.empty() || p.string_case ||
        !p.expression_instructions.empty() || !p.expression_outputs.empty() ||
        p.grouped_order_sources.size() != 1 || p.grouped_order_descending.size() != 1 ||
        !p.grouped_order_descending[0] || p.grouped_limit < 1 || p.grouped_limit > 1024 ||
        p.grouped_offset < 0 || p.grouped_offset > 1024) {
        if (tr) std::fprintf(stderr, "tl_streamed_text reject=base\n");
        return false;
    }

    const auto &scan = *p.scan;
    const auto &orig_filters = scan.table_filters->filters;
    if (orig_filters.size() != p.string_filters.size() || !StorageOwnsAllStringPredicates(p)) {
        if (tr) std::fprintf(stderr, "tl_streamed_text reject=tf orig=%zu sf=%zu owns=%d\n",
                             orig_filters.size(), p.string_filters.size(),
                             (int)StorageOwnsAllStringPredicates(p));
        return false;
    }

    const idx_t key_col =
        p.grouped_keys.empty() ? p.grouped_group_key_input_index : p.grouped_keys[0].runtime_source_index;
    if (key_col >= scan.output_types.size() || scan.output_types[key_col] != LogicalType::VARCHAR ||
        !orig_filters.count(key_col)) {
        return false;
    }
    const auto &key_tf = *orig_filters.at(key_col);
    if (key_tf.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &key_cmp = key_tf.Cast<ConstantFilter>();
    if (key_cmp.comparison_type != ExpressionType::COMPARE_NOTEQUAL || key_cmp.constant.IsNull() ||
        key_cmp.constant.type() != LogicalType::VARCHAR || !key_cmp.constant.GetValue<string>().empty()) {
        return false;
    }

    // Partition string_filters into: (1) key <> '', (2) positive LIKE '%lit%', (3) optional 2nd [NOT] LIKE '%lit%'
    const NativeStringFilterSpec *sf_key = nullptr;
    const NativeStringFilterSpec *sf_pos = nullptr;
    const NativeStringFilterSpec *sf_opt = nullptr;
    for (const auto &sf : p.string_filters) {
        if (sf.input_index >= scan.output_types.size() ||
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
                   !sf.literal.empty() && sf.literal.size() <= kStrContainsMaxLiteral) {
            if (!sf.negate && !sf_pos) {
                sf_pos = &sf;
            } else if (!sf_opt) {
                sf_opt = &sf;
            } else {
                return false;
            }
        } else {
            return false;
        }
    }
    if (!sf_key || !sf_pos || sf_pos->input_index == key_col) return false;
    if (sf_opt && (sf_opt->input_index == key_col || sf_opt->input_index == sf_pos->input_index)) {
        return false;
    }
    const idx_t pos_col = sf_pos->input_index;

    // Validate aggregates: 1 COUNT(*) (ordered), 0..2 MIN(VARCHAR), 0..1 COUNT(DISTINCT integral)
    idx_t cnt_idx = DConstants::INVALID_INDEX;
    idx_t dist_idx = DConstants::INVALID_INDEX;
    idx_t dist_col = DConstants::INVALID_INDEX;
    LogicalType dist_type = LogicalType::SQLNULL;
    idx_t min_agg_idx[2] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX};
    idx_t min_col[2] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX};
    int32_t num_min = 0;

    for (idx_t i = 0; i < p.grouped_aggregates.size(); ++i) {
        const auto &a = p.grouped_aggregates[i];
        if (a.string_min) {
            if (num_min >= 2 || a.result_type != LogicalType::VARCHAR ||
                a.runtime_input_index >= scan.output_types.size() ||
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
                a.runtime_input_index >= scan.output_types.size()) {
                return false;
            }
            const auto &dt_col = scan.output_types[a.runtime_input_index];
            if (dt_col != LogicalType::TINYINT && dt_col != LogicalType::SMALLINT &&
                dt_col != LogicalType::INTEGER && dt_col != LogicalType::BIGINT) {
                return false;
            }
            dist_idx = i;
            dist_col = a.runtime_input_index;
            dist_type = dt_col;
        } else {
            return false;
        }
    }
    if (cnt_idx == DConstants::INVALID_INDEX || p.grouped_order_sources[0] != 1 + cnt_idx) {
        return false;
    }
    for (auto src : p.grouped_output_sources) {
        if (src > p.grouped_aggregates.size()) return false;
    }

    // Require read-only checkpointed DuckDB base table so SegmentedTextCursor + Fetch are exact.
    auto &entry = scan.bind_data->Cast<TableScanBindData>().table;
    if (!entry.IsDuckTable() || !entry.ParentCatalog().GetAttached().IsReadOnly()) return false;
    auto &dt = entry.Cast<DuckTableEntry>();
    auto &manager = entry.ParentCatalog().GetAttached().GetStorageManager();
    if (!dynamic_cast<SingleFileStorageManager *>(&manager) || !manager.IsLoaded() ||
        manager.InMemory() || manager.GetWALSize() != 0 ||
        LocalStorage::Get(DuckTransaction::Get(ctx.client, dt.catalog)).Find(dt.GetStorage())) {
        return false;
    }
    if (scan.column_ids[key_col].IsVirtualColumn() || scan.column_ids[pos_col].IsVirtualColumn() ||
        (sf_opt && scan.column_ids[sf_opt->input_index].IsVirtualColumn()) ||
        (num_min >= 1 && scan.column_ids[min_col[0]].IsVirtualColumn()) ||
        (num_min >= 2 && scan.column_ids[min_col[1]].IsVirtualColumn()) ||
        (dist_idx != DConstants::INVALID_INDEX && scan.column_ids[dist_col].IsVirtualColumn())) {
        if (tr) std::fprintf(stderr, "tl_streamed_text reject=virtual\n");
        return false;
    }

    const auto *contains_api = p.aggregate_backend.Metadata()->StringContainsTLAPI();
    const auto *small_api = p.aggregate_backend.Metadata()->SmallGroupedAggTLAPI();
    if (!contains_api || !small_api) return false;

    const unsigned workers = std::min<idx_t>(
        {kMaxWorkers, idx_t(TaskScheduler::GetScheduler(ctx.client).NumberOfThreads()),
         std::max<idx_t>(1, dt.GetStorage().GetTotalRows() / 131072 + 1)});
    if (!workers) return false;

    p.aggregate_backend.Wait();
    std::unique_ptr<void, decltype(contains_api->destroy)> gpu(
        contains_api->create(workers, sf_pos->literal.data(),
                             static_cast<unsigned>(sf_pos->literal.size()),
                             /*negate=*/0, /*count_only=*/0),
        contains_api->destroy);
    if (!gpu) return false;

    ParallelTableScanState parallel;
    dt.GetStorage().InitializeParallelScan(ctx.client, parallel);

    struct MatchedHit {
        row_t rowid;
        string pos_text;
    };
    vector<vector<MatchedHit>> per_worker(workers);
    vector<std::exception_ptr> errors(workers);
    std::atomic<bool> retry{false};
    std::atomic<idx_t> matched_rows{0};
    std::atomic<idx_t> matched_bytes{0};
    constexpr idx_t kMaxMatchBytes = 32u << 20;
    const uint32_t pat_len = static_cast<uint32_t>(sf_pos->literal.size());

    auto run = [&](unsigned worker) {
        try {
            SegmentedTextCursor cursor(
                ctx.client, dt, parallel,
                ResolveLateFetchStorageIndex(dt, scan.column_ids[key_col]),
                ResolveLateFetchStorageIndex(dt, scan.column_ids[pos_col]), key_tf,
                /*full_row_ids=*/true, /*null_text_as_empty=*/true);

            StringContainsSlot slots[2]{};
            unsigned active = 0;
            bool pending[2]{false, false};
            unsigned nr[2]{0, 0};
            unsigned nb[2]{0, 0};
            std::vector<row_t> rowids[2];
            rowids[0].reserve(kStrContainsMaxRows);
            rowids[1].reserve(kStrContainsMaxRows);

            if (contains_api->acquire_slot(gpu.get(), worker, 0, &slots[0])) {
                retry = true;
                return;
            }
            slots[0].ends[0] = 0u;

            auto collect_slot = [&](unsigned s) {
                if (!pending[s]) return;
                uint32_t mcnt = 0;
                if (contains_api->wait_slot(gpu.get(), worker, s, &mcnt)) {
                    throw ExecutorException("TileLang string contains wait failed");
                }
                pending[s] = false;
                if (mcnt > 0) {
                    const auto &sl = slots[s];
                    const unsigned n = nr[s];
                    for (unsigned i = 0; i < n; ++i) {
                        if (!sl.flags[i]) continue;
                        const uint32_t b0 = sl.ends[i];
                        const uint32_t b1 = sl.ends[i + 1u];
                        const uint32_t len = b1 - b0;
                        if (matched_rows.fetch_add(1) >= kSmallGroupedMaxRows ||
                            matched_bytes.fetch_add(len) + len > kMaxMatchBytes) {
                            throw CompactScanLimit{};
                        }
                        per_worker[worker].push_back(
                            {rowids[s][i], string(reinterpret_cast<const char *>(sl.bytes + b0), len)});
                    }
                }
                nr[s] = 0;
                nb[s] = 0;
                rowids[s].clear();
            };

            auto submit_active = [&]() {
                if (!nr[active]) return;
                if (contains_api->submit_slot(gpu.get(), worker, active, nr[active], nb[active], 0)) {
                    throw ExecutorException("TileLang string contains submit failed");
                }
                pending[active] = true;
                active ^= 1u;
                collect_slot(active);
                if (contains_api->acquire_slot(gpu.get(), worker, active, &slots[active])) {
                    throw ExecutorException("TileLang string contains acquire failed");
                }
                slots[active].ends[0] = 0u;
            };

            auto sink = [&](Vector &row_ids_vec, const string_t *values, idx_t count) {
                UnifiedVectorFormat rf;
                row_ids_vec.ToUnifiedFormat(count, rf);
                const auto *ids = UnifiedVectorFormat::GetData<row_t>(rf);
                for (idx_t i = 0; i < count; ++i) {
                    const uint32_t len = static_cast<uint32_t>(values[i].GetSize());
                    if (len < pat_len) continue;
                    if (len > kStrContainsMaxBytes) throw CompactScanLimit{};
                    if (nr[active] == kStrContainsMaxRows ||
                        nb[active] + len > kStrContainsMaxBytes) {
                        submit_active();
                    }
                    const auto rj = rf.sel->get_index(i);
                    if (!rf.validity.RowIsValid(rj) || ids[rj] < 0 || ids[rj] >= MAX_ROW_ID) {
                        throw CompactScanLimit{};
                    }
                    auto &sl = slots[active];
                    const unsigned pos = nr[active];
                    const unsigned off = nb[active];
                    std::memcpy(sl.bytes + off, values[i].GetData(), len);
                    nb[active] = off + len;
                    sl.ends[pos + 1u] = nb[active];
                    nr[active] = pos + 1u;
                    rowids[active].push_back(ids[rj]);
                }
                if (nr[active] >= kStrContainsMaxRows || nb[active] >= (3u << 20)) {
                    submit_active();
                }
            };

            DataChunk dummy;
            dummy.Initialize(ctx.client, scan.output_types);
            while (!retry.load(std::memory_order_relaxed)) {
                dummy.Reset();
                if (cursor.Read<true>(dummy, key_col, pos_col, sink)) continue;
                if (dummy.size() > 0) {
                    // Uncompressed non-FSST row group without row_ids: fall back cleanly.
                    throw CompactScanLimit{};
                }
                break;
            }
            if (!retry.load(std::memory_order_relaxed)) {
                submit_active();
                collect_slot(active ^ 1u);
            }
        } catch (const CompactScanLimit &) {
            retry = true;
        } catch (...) {
            retry = true;
            errors[worker] = std::current_exception();
        }
    };

    const auto t0_scan = std::chrono::steady_clock::now();
    vector<std::thread> threads;
    try {
        for (unsigned w = 1; w < workers; ++w) threads.emplace_back(run, w);
        run(0);
    } catch (...) {
        retry = true;
        for (auto &t : threads) t.join();
        throw;
    }
    for (auto &t : threads) t.join();
    // Release streaming pool lease BEFORE SmallGroupedAgg acquires the pool!
    gpu.reset();
    const auto t1_scan = std::chrono::steady_clock::now();

    for (auto &e : errors) {
        if (e) std::rethrow_exception(e);
    }
    if (retry.load()) return false;

    const idx_t total_hits = matched_rows.load();
    if (total_hits == 0) {
        out.SetCardinality(0);
        return true;
    }

    std::vector<MatchedHit> hits;
    hits.reserve(total_hits);
    for (auto &wvec : per_worker) {
        for (auto &h : wvec) hits.push_back(std::move(h));
    }
    std::sort(hits.begin(), hits.end(),
              [](const MatchedHit &a, const MatchedHit &b) { return a.rowid < b.rowid; });

    // Build compact list of extra columns to late-fetch for the surviving rowids.
    vector<idx_t> fetch_scan_cols;
    auto add_fetch_col = [&](idx_t sc) -> idx_t {
        for (idx_t i = 0; i < fetch_scan_cols.size(); ++i) {
            if (fetch_scan_cols[i] == sc) return i;
        }
        fetch_scan_cols.push_back(sc);
        return fetch_scan_cols.size() - 1;
    };

    const idx_t key_fi = add_fetch_col(key_col);
    const idx_t opt_fi = sf_opt ? add_fetch_col(sf_opt->input_index) : DConstants::INVALID_INDEX;
    idx_t min_fi[2] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX};
    for (int32_t m = 0; m < num_min; ++m) {
        if (min_col[m] != pos_col) {
            min_fi[m] = add_fetch_col(min_col[m]);
        }
    }
    const idx_t dist_fi = (dist_idx != DConstants::INVALID_INDEX) ? add_fetch_col(dist_col)
                                                                  : DConstants::INVALID_INDEX;

    vector<StorageIndex> fetch_storage_cols;
    vector<LogicalType> fetch_types;
    fetch_storage_cols.reserve(fetch_scan_cols.size());
    fetch_types.reserve(fetch_scan_cols.size());
    for (idx_t sc : fetch_scan_cols) {
        fetch_storage_cols.push_back(ResolveLateFetchStorageIndex(dt, scan.column_ids[sc]));
        fetch_types.push_back(scan.output_types[sc]);
    }

    struct HostTextBuf {
        std::vector<uint8_t> bytes;
        std::vector<uint32_t> ends{0u};
        std::vector<uint8_t> valid;
        bool has_null = false;

        SmallTextCol View() const {
            return {bytes.empty() ? nullptr : bytes.data(), ends.data(),
                    has_null ? valid.data() : nullptr, static_cast<uint32_t>(bytes.size())};
        }
        Value ValueAt(uint32_t row) const {
            if (has_null && !valid[row]) return Value(LogicalType::VARCHAR);
            const uint32_t a = ends[row], b = ends[row + 1u];
            return Value(string(reinterpret_cast<const char *>(bytes.data() + a), b - a));
        }
    };

    vector<HostTextBuf> text_bufs(fetch_scan_cols.size());
    std::vector<int64_t> dist_vals;
    std::vector<uint8_t> dist_valid;
    bool dist_has_null = false;
    if (dist_idx != DConstants::INVALID_INDEX) {
        dist_vals.reserve(hits.size());
        dist_valid.reserve(hits.size());
    }

    auto &tx = DuckTransaction::Get(ctx.client, dt.catalog);
    const unsigned fetch_threads =
        (hits.size() >= 128 && workers > 1)
            ? std::min<unsigned>(workers, static_cast<unsigned>((hits.size() + 63) / 64))
            : 1u;

    if (fetch_threads == 1u) {
        DataChunk fetched;
        fetched.Initialize(ctx.client, fetch_types);
        Vector id_vec(LogicalType::ROW_TYPE);
        ColumnFetchState fetch_pins;
        for (idx_t base = 0; base < hits.size(); base += STANDARD_VECTOR_SIZE) {
            const idx_t n = std::min<idx_t>(STANDARD_VECTOR_SIZE, hits.size() - base);
            auto *id_ptr = FlatVector::GetData<row_t>(id_vec);
            for (idx_t i = 0; i < n; ++i) id_ptr[i] = hits[base + i].rowid;
            fetched.Reset();
            dt.GetStorage().Fetch(tx, fetched, fetch_storage_cols, id_vec, n, fetch_pins);
            if (fetched.size() != n) return false;

            for (idx_t fi = 0; fi < fetch_scan_cols.size(); ++fi) {
                UnifiedVectorFormat vf;
                fetched.data[fi].ToUnifiedFormat(n, vf);
                if (fi == dist_fi) {
                    for (idx_t i = 0; i < n; ++i) {
                        const auto j = vf.sel->get_index(i);
                        const bool ok = vf.validity.RowIsValid(j);
                        if (!ok) dist_has_null = true;
                        dist_valid.push_back(ok ? 1u : 0u);
                        dist_vals.push_back(ok ? TlReadInt(vf, dist_type, j) : 0);
                    }
                } else {
                    auto &tb = text_bufs[fi];
                    const auto *strs = UnifiedVectorFormat::GetData<string_t>(vf);
                    for (idx_t i = 0; i < n; ++i) {
                        const auto j = vf.sel->get_index(i);
                        const bool ok = vf.validity.RowIsValid(j);
                        if (!ok) tb.has_null = true;
                        tb.valid.push_back(ok ? 1u : 0u);
                        if (ok) {
                            const auto len = strs[j].GetSize();
                            if (len) {
                                const auto *ptr = reinterpret_cast<const uint8_t *>(strs[j].GetData());
                                tb.bytes.insert(tb.bytes.end(), ptr, ptr + len);
                            }
                        }
                        tb.ends.push_back(static_cast<uint32_t>(tb.bytes.size()));
                    }
                }
            }
        }
    } else {
        struct SliceOut {
            vector<HostTextBuf> text_bufs;
            std::vector<int64_t> dist_vals;
            std::vector<uint8_t> dist_valid;
            bool dist_has_null = false;
        };
        vector<SliceOut> slices(fetch_threads);
        vector<std::exception_ptr> ferrs(fetch_threads);
        std::atomic<bool> ffail{false};

        auto run_fetch = [&](unsigned tid) {
            try {
                const idx_t lo = (hits.size() * tid) / fetch_threads;
                const idx_t hi = (hits.size() * (tid + 1)) / fetch_threads;
                auto &so = slices[tid];
                so.text_bufs.resize(fetch_scan_cols.size());
                if (dist_idx != DConstants::INVALID_INDEX) {
                    so.dist_vals.reserve(hi - lo);
                    so.dist_valid.reserve(hi - lo);
                }
                DataChunk fetched;
                fetched.Initialize(ctx.client, fetch_types);
                Vector id_vec(LogicalType::ROW_TYPE);
                ColumnFetchState fetch_pins;
                for (idx_t base = lo; base < hi; base += STANDARD_VECTOR_SIZE) {
                    const idx_t n = std::min<idx_t>(STANDARD_VECTOR_SIZE, hi - base);
                    auto *id_ptr = FlatVector::GetData<row_t>(id_vec);
                    for (idx_t i = 0; i < n; ++i) id_ptr[i] = hits[base + i].rowid;
                    fetched.Reset();
                    dt.GetStorage().Fetch(tx, fetched, fetch_storage_cols, id_vec, n, fetch_pins);
                    if (fetched.size() != n) {
                        ffail = true;
                        return;
                    }
                    for (idx_t fi = 0; fi < fetch_scan_cols.size(); ++fi) {
                        UnifiedVectorFormat vf;
                        fetched.data[fi].ToUnifiedFormat(n, vf);
                        if (fi == dist_fi) {
                            for (idx_t i = 0; i < n; ++i) {
                                const auto j = vf.sel->get_index(i);
                                const bool ok = vf.validity.RowIsValid(j);
                                if (!ok) so.dist_has_null = true;
                                so.dist_valid.push_back(ok ? 1u : 0u);
                                so.dist_vals.push_back(ok ? TlReadInt(vf, dist_type, j) : 0);
                            }
                        } else {
                            auto &tb = so.text_bufs[fi];
                            const auto *strs = UnifiedVectorFormat::GetData<string_t>(vf);
                            for (idx_t i = 0; i < n; ++i) {
                                const auto j = vf.sel->get_index(i);
                                const bool ok = vf.validity.RowIsValid(j);
                                if (!ok) tb.has_null = true;
                                tb.valid.push_back(ok ? 1u : 0u);
                                if (ok) {
                                    const auto len = strs[j].GetSize();
                                    if (len) {
                                        const auto *ptr = reinterpret_cast<const uint8_t *>(strs[j].GetData());
                                        tb.bytes.insert(tb.bytes.end(), ptr, ptr + len);
                                    }
                                }
                                tb.ends.push_back(static_cast<uint32_t>(tb.bytes.size()));
                            }
                        }
                    }
                }
            } catch (...) {
                ferrs[tid] = std::current_exception();
                ffail = true;
            }
        };
        vector<std::thread> fthreads;
        try {
            for (unsigned t = 1; t < fetch_threads; ++t) fthreads.emplace_back(run_fetch, t);
            run_fetch(0);
        } catch (...) {
            ffail = true;
            for (auto &th : fthreads) th.join();
            throw;
        }
        for (auto &th : fthreads) th.join();
        for (auto &e : ferrs) {
            if (e) std::rethrow_exception(e);
        }
        if (ffail.load()) return false;

        for (unsigned tid = 0; tid < fetch_threads; ++tid) {
            auto &so = slices[tid];
            if (dist_idx != DConstants::INVALID_INDEX) {
                if (so.dist_has_null) dist_has_null = true;
                dist_vals.insert(dist_vals.end(), so.dist_vals.begin(), so.dist_vals.end());
                dist_valid.insert(dist_valid.end(), so.dist_valid.begin(), so.dist_valid.end());
            }
            for (idx_t fi = 0; fi < fetch_scan_cols.size(); ++fi) {
                if (fi == dist_fi) continue;
                auto &dst = text_bufs[fi];
                const auto &src = so.text_bufs[fi];
                if (src.has_null) dst.has_null = true;
                const uint32_t base_off = static_cast<uint32_t>(dst.bytes.size());
                dst.bytes.insert(dst.bytes.end(), src.bytes.begin(), src.bytes.end());
                dst.valid.insert(dst.valid.end(), src.valid.begin(), src.valid.end());
                for (size_t k = 1; k < src.ends.size(); ++k) {
                    dst.ends.push_back(base_off + src.ends[k]);
                }
            }
        }
    }

    // Build pos_text buffer only if one of the MIN columns references pos_col.
    HostTextBuf pos_buf;
    bool need_pos_buf = false;
    for (int32_t m = 0; m < num_min; ++m) {
        if (min_col[m] == pos_col) need_pos_buf = true;
    }
    if (need_pos_buf) {
        pos_buf.ends.reserve(hits.size() + 1);
        for (const auto &h : hits) {
            if (!h.pos_text.empty()) {
                const auto *ptr = reinterpret_cast<const uint8_t *>(h.pos_text.data());
                pos_buf.bytes.insert(pos_buf.bytes.end(), ptr, ptr + h.pos_text.size());
            }
            pos_buf.ends.push_back(static_cast<uint32_t>(pos_buf.bytes.size()));
        }
    }

    // Order min0/min1 so if either matches opt_col it sits in slot 0 and aliases filter_col!
    int32_t min_slot_for_agg[2] = {0, 1};
    bool swap_min = (num_min == 2 && sf_opt && min_col[1] == sf_opt->input_index &&
                     min_col[0] != sf_opt->input_index);
    if (swap_min) {
        std::swap(min_agg_idx[0], min_agg_idx[1]);
        std::swap(min_col[0], min_col[1]);
        std::swap(min_fi[0], min_fi[1]);
        min_slot_for_agg[0] = 1;
        min_slot_for_agg[1] = 0;
    }
    (void)min_slot_for_agg;

    auto min_buf_ref = [&](int32_t m) -> const HostTextBuf & {
        return (min_col[m] == pos_col) ? pos_buf : text_bufs[min_fi[m]];
    };

    SmallGroupedAggInput agg_in{};
    agg_in.rows = static_cast<unsigned>(hits.size());
    agg_in.key = text_bufs[key_fi].View();
    if (sf_opt) {
        agg_in.has_filter = 1;
        agg_in.filter_col = text_bufs[opt_fi].View();
        agg_in.filter_literal = sf_opt->literal.data();
        agg_in.filter_lit_len = static_cast<uint32_t>(sf_opt->literal.size());
        agg_in.filter_negate = sf_opt->negate ? 1 : 0;
    }
    agg_in.num_min_cols = num_min;
    if (num_min >= 1) {
        agg_in.min0 = min_buf_ref(0).View();
        if (sf_opt && min_col[0] == sf_opt->input_index) agg_in.min0_aliases_filter = 1;
    }
    if (num_min >= 2) {
        agg_in.min1 = min_buf_ref(1).View();
    }
    if (dist_idx != DConstants::INVALID_INDEX) {
        agg_in.has_distinct_i64 = 1;
        agg_in.distinct_vals = dist_vals.data();
        agg_in.distinct_valid = dist_has_null ? dist_valid.data() : nullptr;
    }

    const auto t2_fetch = std::chrono::steady_clock::now();
    const unsigned window = static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
    std::vector<SmallGroupedAggRow> winners(window);
    unsigned written = 0;
    const int rc = small_api->run(&agg_in, window, winners.data(), &written);
    const auto t3_gpu = std::chrono::steady_clock::now();
    if (rc == 1) return false;
    if (rc != 0) throw ExecutorException("TileLang small grouped agg failed");

    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(p.grouped_offset), written);
    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(p.grouped_limit), written);
    out.SetCardinality(end - begin);
    for (idx_t i = begin; i < end; ++i) {
        const auto &w = winners[i];
        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
            const auto src = p.grouped_output_sources[col];
            Value val;
            if (src == 0) {
                val = text_bufs[key_fi].ValueAt(w.key_row);
            } else if (src == 1 + cnt_idx) {
                val = Value::BIGINT(static_cast<int64_t>(w.count));
            } else if (dist_idx != DConstants::INVALID_INDEX && src == 1 + dist_idx) {
                val = Value::BIGINT(static_cast<int64_t>(w.distinct_count));
            } else if (num_min >= 1 && src == 1 + min_agg_idx[0]) {
                val = (w.min0_row == UINT32_MAX) ? Value(LogicalType::VARCHAR)
                                                 : min_buf_ref(0).ValueAt(w.min0_row);
            } else if (num_min >= 2 && src == 1 + min_agg_idx[1]) {
                val = (w.min1_row == UINT32_MAX) ? Value(LogicalType::VARCHAR)
                                                 : min_buf_ref(1).ValueAt(w.min1_row);
            }
            out.SetValue(col, i - begin, std::move(val));
        }
    }
    if (std::getenv("TQEX_SMALL_GROUP_TRACE")) {
        auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr, "TQEX_TL_STREAMED_TEXT_GROUPED hits=%llu rows_out=%llu scan_ms=%.1f fetch_ms=%.1f agg_ms=%.1f\n",
                     static_cast<unsigned long long>(hits.size()),
                     static_cast<unsigned long long>(end - begin),
                     ms(t0_scan, t1_scan), ms(t1_scan, t2_fetch), ms(t2_fetch, t3_gpu));
    }
    return true;
}

static bool TryTlStringCountTopNScan(ExecutionContext &ctx, const NativePlan &p,
                                     TqexExecutionSourceState &state, DataChunk &out) {
#ifndef TQEX_PACKED_VARCHAR_130
    (void)ctx; (void)p; (void)state; (void)out;
    return false;
#else
    using namespace tqex_tcr_fused;
    const LogicalType key_type =
        p.grouped_keys.empty() ? p.grouped_group_key_type : p.grouped_keys[0].logical_type;
    if (!p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !p.scan || !p.scan->bind_data || p.scan->function.name != "seq_scan" ||
        !p.scan->projection_ids.empty() ||
        state.resident_cache_hit || p.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        p.grouped_filtered_topn || p.grouped_unordered_limit || p.grouped_ordered_full ||
        p.grouped_having_count_greater_than >= 0 ||
        p.grouped_keys.size() > 1 || key_type != LogicalType::VARCHAR ||
        !StringType::GetCollation(key_type).empty() ||
        !p.grouped_affine_outputs.empty() ||
        !p.filter_clauses.empty() || p.filter_program || p.fused_expression_program ||
        !p.string_transforms.empty() || p.string_case ||
        !p.expression_instructions.empty() || !p.expression_outputs.empty() ||
        p.grouped_aggregates.size() != 1 ||
        p.grouped_aggregates[0].string_min ||
        p.grouped_aggregates[0].backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        p.grouped_aggregates[0].result_type != LogicalType::BIGINT ||
        p.grouped_order_sources.size() != 1 ||
        p.grouped_order_sources[0] != GroupedAggregateSourceOffset(p) ||
        p.grouped_order_descending.size() != 1 || !p.grouped_order_descending[0] ||
        p.grouped_limit < 1 || p.grouped_limit > 1024 ||
        p.grouped_offset < 0 || p.grouped_offset > 1024) {
        return false;
    }
    const auto &scan = *p.scan;
    const idx_t key_col =
        p.grouped_keys.empty() ? p.grouped_group_key_input_index : p.grouped_keys[0].runtime_source_index;
    if (key_col >= scan.output_types.size() || key_col >= scan.column_ids.size() ||
        scan.column_ids[key_col].IsVirtualColumn() ||
        scan.output_types[key_col] != LogicalType::VARCHAR) {
        return false;
    }

    bool filter_nonempty = false;
    if (ScanFiltersPushed(p)) {
        if (scan.table_filters->filters.size() != 1 || p.string_filters.size() != 1) {
            return false;
        }
        const auto &sf = p.string_filters[0];
        const auto &tf_entry = *scan.table_filters->filters.begin();
        if (sf.input_index != key_col || tf_entry.first != key_col || sf.negate ||
            sf.kind != TQEX_STRING_PREDICATE_NE || !sf.literal.empty() ||
            !TlTableFilterIsNonEmptyString(*tf_entry.second)) {
            return false;
        }
        filter_nonempty = true;
    } else if (!p.string_filters.empty()) {
        if (p.string_filters.size() != 1) {
            return false;
        }
        const auto &sf = p.string_filters[0];
        if (sf.input_index != key_col || sf.negate ||
            sf.kind != TQEX_STRING_PREDICATE_NE || !sf.literal.empty()) {
            return false;
        }
        filter_nonempty = true;
    }

    const idx_t agg_offset = GroupedAggregateSourceOffset(p);
    for (auto src : p.grouped_output_sources) {
        if (src > agg_offset) return false;
    }

    auto &entry = scan.bind_data->Cast<TableScanBindData>().table;
    if (!entry.IsDuckTable()) return false;
    auto &dt = entry.Cast<DuckTableEntry>();
    if (!TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) return false;
    const auto total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0 || total_rows > (1ull << 27)) return false;

    const auto *api = p.aggregate_backend.Metadata()->StringCountTopNTLAPI();
    if (!api) return false;

    {
        const auto *store = p.aggregate_backend.Metadata()->GpuColumnStoreAPI();
        if (store && store->res_string_count_topn && TqexGpuStoreEnabled()) {
            const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[key_col]);
            const uint64_t th = TqexGpuTableHash(dt);
            p.aggregate_backend.Wait();
            if (EnsureGpuVarcharNativeCompColumn(ctx.client, dt, th, total_rows, col_si, store)) {
                struct ResEmitRow {
                    string key;
                    bool is_null = false;
                    uint64_t count = 0;
                };
                std::vector<ResEmitRow> res_emitted;
                auto res_emit_cb = [](void *u, const uint8_t *kb, uint32_t kl, int32_t is_null,
                                      uint64_t cnt) -> int {
                    auto &vec = *static_cast<std::vector<ResEmitRow> *>(u);
                    ResEmitRow r;
                    r.is_null = is_null != 0;
                    if (!r.is_null && kb && kl) r.key.assign(reinterpret_cast<const char *>(kb), kl);
                    r.count = cnt;
                    vec.push_back(std::move(r));
                    return 0;
                };
                const unsigned window_r = static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
                const int res_rc = store->res_string_count_topn(
                    th, total_rows, static_cast<uint32_t>(col_si.GetPrimaryIndex()),
                    filter_nonempty ? 1 : 0, window_r, res_emit_cb, &res_emitted);
                if (res_rc == 0) {
                    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(p.grouped_offset), res_emitted.size());
                    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(p.grouped_limit), res_emitted.size());
                    out.SetCardinality(end - begin);
                    for (idx_t i = begin; i < end; ++i) {
                        const auto &r = res_emitted[i];
                        const Value key_val = r.is_null ? Value(LogicalType::VARCHAR) : Value(r.key);
                        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
                            const auto src = p.grouped_output_sources[col];
                            out.SetValue(col, i - begin,
                                         src == 0 ? key_val
                                         : src == agg_offset ? Value::BIGINT(static_cast<int64_t>(r.count))
                                                             : GroupedLiteralOutputValue(p, src - 1));
                        }
                    }
                    if (std::getenv("TQEX_COMPACT_COUNT_TRACE")) {
                        std::fprintf(stderr, "TQEX_RES_STRING_COUNT_TOPN rows_out=%llu ne=%d\n",
                                     static_cast<unsigned long long>(end - begin), filter_nonempty ? 1 : 0);
                    }
                    return true;
                }
            }
        }
    }

    if (state.resident_cache_build) {
        return false;
    }

    const unsigned workers = std::min<idx_t>(
        {kMaxWorkers, idx_t(TaskScheduler::GetScheduler(ctx.client).NumberOfThreads()),
         std::max<idx_t>(1, total_rows / 131072 + 1)});
    if (!workers) return false;

    const auto t0_sc = std::chrono::steady_clock::now();
    p.aggregate_backend.Wait();
    const uint64_t budget =
        std::min(TqexResidentTotalLiveBytes(), TqexResidentExecutionHeadroomBytes());
    const uint64_t est_rows = filter_nonempty ? std::max<uint64_t>(1ULL, total_rows / 5ULL) : total_rows;
    std::unique_ptr<void, decltype(api->destroy)> gpu(
        api->create(workers, est_rows, budget), api->destroy);
    const auto t1_sc = std::chrono::steady_clock::now();
    if (!gpu) return false;

    const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[key_col]);
    auto acq_u = [&](unsigned w, unsigned s, StringCountSlot *out_s) {
        return api->acquire_slot(gpu.get(), w, s, out_s);
    };
    auto sub_u = [&](unsigned w, unsigned s, unsigned r, unsigned b) {
        return api->submit_slot(gpu.get(), w, s, r, b);
    };
    auto acq_f = [&](unsigned w, unsigned s, FsstBatchSlot *out_s) {
        return api->acquire_fsst_slot(gpu.get(), w, s, out_s);
    };
    auto sub_f = [&](unsigned w, unsigned s, unsigned r, unsigned cb, unsigned ns, unsigned nb) {
        return api->submit_fsst_slot(gpu.get(), w, s, r, cb, ns, nb);
    };
    using Pusher = TqexDualStringPusher<StringCountSlot, decltype(acq_u), decltype(sub_u),
                                        decltype(acq_f), decltype(sub_f)>;
    std::vector<std::unique_ptr<Pusher>> pushers;
    pushers.reserve(workers);
    for (unsigned w = 0; w < workers; ++w) {
        pushers.emplace_back(new Pusher(w, kStrCountMaxRows, kStrCountMaxBytes, false,
                                        acq_u, sub_u, acq_f, sub_f));
    }
    struct alignas(64) CountCtr { uint64_t empties = 0; uint64_t nulls = 0; };
    std::vector<CountCtr> ctrs(workers);

    bool completed = TqexParallelScanPackedVarchar(
        ctx.client, dt, col_si, workers, /*need_null_vs_empty=*/!filter_nonempty,
        [&](unsigned w, const PackedDictBlockView &dv, const std::vector<uint32_t> &counts) -> bool {
            auto &p_w = *pushers[w];
            if (!filter_nonempty && counts[0] > 0) ctrs[w].nulls += counts[0];
            for (uint32_t code = 1u; code < dv.entries; ++code) {
                const uint32_t wt = counts[code];
                if (!wt) continue;
                uint32_t len = 0;
                const uint8_t *ptr = dv.StringPtr(code, len);
                if (len == 0u) {
                    if (!filter_nonempty) ctrs[w].empties += wt;
                    continue;
                }
                if (!p_w.PushString(ptr, len, wt)) return false;
            }
            return true;
        },
        [&](unsigned w, idx_t seg_start, const PackedFsstBlockView &fv, const uint32_t *clens,
            PackedValidityReader &vreader) -> bool {
            return pushers[w]->PushFsstSegment(seg_start, fv, clens, vreader,
                                               /*check_null_vs_empty=*/!filter_nonempty,
                                               ctrs[w].empties, ctrs[w].nulls);
        },
        [&](unsigned w, DataChunk &chunk) -> bool {
            auto &p_w = *pushers[w];
            UnifiedVectorFormat f;
            chunk.data[0].ToUnifiedFormat(chunk.size(), f);
            const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
            const bool all_valid = f.validity.AllValid();
            for (idx_t i = 0; i < chunk.size(); ++i) {
                const auto j = f.sel->get_index(i);
                if (!all_valid && !f.validity.RowIsValid(j)) {
                    if (!filter_nonempty) ++ctrs[w].nulls;
                    continue;
                }
                const uint32_t len = static_cast<uint32_t>(strs[j].GetSize());
                if (len == 0u) {
                    if (!filter_nonempty) ++ctrs[w].empties;
                    continue;
                }
                if (!p_w.PushString(reinterpret_cast<const uint8_t *>(strs[j].GetData()), len, 1u)) {
                    return false;
                }
            }
            return true;
        });
    if (!completed) return false;

    uint64_t total_empties = 0, total_nulls = 0;
    for (unsigned w = 0; w < workers; ++w) {
        total_empties += ctrs[w].empties;
        total_nulls += ctrs[w].nulls;
    }
    if (!filter_nonempty && total_empties > 0) {
        while (total_empties > 0) {
            const uint32_t chunk_w = static_cast<uint32_t>(
                std::min<uint64_t>(total_empties, UINT32_MAX));
            if (!pushers[0]->PushString(nullptr, 0u, chunk_w)) return false;
            total_empties -= chunk_w;
        }
    }
    for (unsigned w = 0; w < workers; ++w) {
        if (!pushers[w]->Flush()) return false;
    }
    if (!filter_nonempty && total_nulls > 0) {
        if (api->add_null_count(gpu.get(), total_nulls) != 0) return false;
    }

    struct EmitRow {
        string key;
        bool is_null = false;
        uint64_t count = 0;
    };
    std::vector<EmitRow> emitted;
    auto emit_cb = [](void *u, const uint8_t *kb, uint32_t kl, int32_t is_null, uint64_t cnt) -> int {
        auto &vec = *static_cast<std::vector<EmitRow> *>(u);
        EmitRow r;
        r.is_null = is_null != 0;
        if (!r.is_null && kb && kl) r.key.assign(reinterpret_cast<const char *>(kb), kl);
        r.count = cnt;
        vec.push_back(std::move(r));
        return 0;
    };
    const auto t2_sc = std::chrono::steady_clock::now();
    const unsigned window = static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
    const int rc = api->finish(gpu.get(), window, emit_cb, &emitted);
    const auto t3_sc = std::chrono::steady_clock::now();
    if (std::getenv("TQEX_COMPACT_COUNT_TRACE")) {
        auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr, "STR_COUNT_PHASE create=%.1fms scan=%.1fms finish=%.1fms\n",
                     ms(t0_sc, t1_sc), ms(t1_sc, t2_sc), ms(t2_sc, t3_sc));
    }
    if (rc == 1) return false;
    if (rc != 0) throw ExecutorException("TileLang string count top-n finish failed");

    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(p.grouped_offset), emitted.size());
    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(p.grouped_limit), emitted.size());
    out.SetCardinality(end - begin);
    for (idx_t i = begin; i < end; ++i) {
        const auto &r = emitted[i];
        const Value key_val = r.is_null ? Value(LogicalType::VARCHAR) : Value(r.key);
        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
            const auto src = p.grouped_output_sources[col];
            out.SetValue(col, i - begin,
                         src == 0 ? key_val
                         : src == agg_offset ? Value::BIGINT(static_cast<int64_t>(r.count))
                                             : GroupedLiteralOutputValue(p, src - 1));
        }
    }
    if (std::getenv("TQEX_COMPACT_COUNT_TRACE")) {
        std::fprintf(stderr, "TQEX_TL_STRING_COUNT_TOPN rows_out=%llu filter_nonempty=%d\n",
                     static_cast<unsigned long long>(end - begin), filter_nonempty ? 1 : 0);
    }
    return true;
#endif
}

} // namespace
