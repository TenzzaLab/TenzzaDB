// SPDX-License-Identifier: Apache-2.0
namespace {
using PackedSparseKey = std::array<uint8_t, 1 + 2 * sizeof(int64_t)>;

static int64_t SparseKeyInteger(date_t date) {
    return date.days;
}

template <class T>
static int64_t SparseKeyInteger(T value) {
    return value;
}

template <class T>
static void PackSparseKeyColumn(const UnifiedVectorFormat &format, PackedSparseKey *keys,
                                idx_t count, idx_t column) {
    const auto *values = UnifiedVectorFormat::GetData<T>(format);
    for (idx_t row = 0; row < count; ++row) {
        const auto index = format.sel->get_index(row);
        if (format.validity.RowIsValid(index)) {
            keys[row][0] |= uint8_t(1u << column);
            const int64_t value = SparseKeyInteger(values[index]);
            std::memcpy(keys[row].data() + 1 + column * sizeof(value), &value, sizeof(value));
        }
    }
}

static void PackSparseKeyColumn(const LogicalType &type, const UnifiedVectorFormat &format,
                                PackedSparseKey *keys, idx_t count, idx_t column) {
    switch (type.id()) {
    case LogicalTypeId::DATE: return PackSparseKeyColumn<date_t>(format, keys, count, column);
    case LogicalTypeId::TINYINT: return PackSparseKeyColumn<int8_t>(format, keys, count, column);
    case LogicalTypeId::SMALLINT: return PackSparseKeyColumn<int16_t>(format, keys, count, column);
    case LogicalTypeId::INTEGER: return PackSparseKeyColumn<int32_t>(format, keys, count, column);
    case LogicalTypeId::BIGINT: return PackSparseKeyColumn<int64_t>(format, keys, count, column);
    default: throw InternalException("unexpected sparse fixed-key type");
    }
}
}

static bool TrySparseFixedKeyCount(ExecutionContext &context, const NativePlan &plan,
                                   const TqexExecutionSourceState &state, DataChunk &out) {
    NativePreparedMultiCountWindowShape shape;
    if (!plan.aggregate_backend || plan.aggregate_backend->DeviceIndex() != 0 ||
        !ScanFiltersPushed(plan) || !plan.scan->projection_ids.empty() ||
        plan.fused_expression_program || !plan.string_filters.empty() ||
        state.resident_cache_hit || state.resident_cache_build ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        plan.grouped_keys.size() != 2 || plan.grouped_limit > STANDARD_VECTOR_SIZE ||
        !TryGetPreparedMultiCountWindowShape(plan, shape, false) ||
        shape.has_case_key || shape.has_key_transforms || !shape.spec.window.descending) {
        return false;
    }

    const auto &scan = *plan.scan;
    auto &table = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table.IsDuckTable() || !table.GetStorage().GetTotalRows() || !table.ParentCatalog().GetAttached().IsReadOnly()) {
        return false;
    }
    LogicalType types[2] = {plan.grouped_keys[0].logical_type, plan.grouped_keys[1].logical_type};
    for (auto &type : types) {
        if (type != LogicalType::DATE && type != LogicalType::TINYINT &&
            type != LogicalType::SMALLINT && type != LogicalType::INTEGER &&
            type != LogicalType::BIGINT) {
            return false;
        }
    }

    constexpr uint32_t ROW_CAP = 1u << 18;
    constexpr uint32_t PACKET_ROWS = 8192;
    constexpr uint32_t KEY_BYTES = sizeof(PackedSparseKey);
    const auto budget = std::min<uint64_t>(512ULL << 20,
        std::min(TqexResidentExecutionHeadroomBytes(), TqexResidentTotalLiveBytes()));
    const auto api = plan.aggregate_backend->CompactTextCountAPI();
    const auto finish = plan.aggregate_backend->CompactCountWindowAPI();
    if (!api || !finish) return false;
    unique_ptr<TableFilterSet> filters;
    if (!plan.filter_clauses.empty() || plan.filter_program || plan.filter_root_index >= 0) {
        // An optional scan hint is insufficient to enforce an IN/OR predicate.
        // Where the only residual is equality-or-equality on one scan column,
        // copy that exact condition into the query-local storage scan.
        if (plan.filter_clauses.size() != 3 || plan.filter_root_index != 2) return false;
        const auto &left = plan.filter_clauses[0];
        const auto &right = plan.filter_clauses[1];
        const auto &root = plan.filter_clauses[2];
        if (root.kind != TQEX_FILTER_CLAUSE_OR || root.left_index != 0 || root.right_index != 1 ||
            left.kind != TQEX_FILTER_CLAUSE_COMPARE || right.kind != TQEX_FILTER_CLAUSE_COMPARE ||
            left.compare_kind != TQEX_FILTER_COMPARE_EQ || right.compare_kind != TQEX_FILTER_COMPARE_EQ ||
            left.column_index < 0 || left.column_index != right.column_index ||
            static_cast<idx_t>(left.column_index) >= plan.filter_input_indices.size()) {
            return false;
        }
        const auto source = plan.filter_input_indices[left.column_index];
        if (source >= scan.output_types.size() ||
            !scan.output_types[source].IsIntegral() ||
            left.scalar_value.IsNull() || left.scalar_value.type() != scan.output_types[source] ||
            right.scalar_value.IsNull() || right.scalar_value.type() != scan.output_types[source]) {
            return false;
        }
        auto either = make_uniq<ConjunctionOrFilter>();
        either->child_filters.push_back(make_uniq<ConstantFilter>(ExpressionType::COMPARE_EQUAL, left.scalar_value));
        either->child_filters.push_back(make_uniq<ConstantFilter>(ExpressionType::COMPARE_EQUAL, right.scalar_value));
        filters = scan.table_filters->Copy();
        filters->PushFilter(ColumnIndex(source), std::move(either));
    }
    auto runtime = CreateNativeScanRuntimeState(context, scan, filters.get());
    const auto workers = FixedScanWorkers(context, runtime);
    if (!workers) return false;

    // Local states share the same storage predicates and consume disjoint
    // row groups. Keep only the two raw fixed-width keys after selection.
    std::array<std::vector<PackedSparseKey>, tqex_fixed_scan_reduce::MaxWorkers> packets;
    std::atomic<idx_t> total{0};
    if (!RunFixedScanWorkers(context, scan, runtime, workers,
            [&](unsigned worker, DataChunk &batch, const std::function<bool()> &next) {
                auto &packet = packets[worker];
                while (next()) {
                    const auto count = batch.size();
                    if (total.fetch_add(count, std::memory_order_relaxed) + count > ROW_CAP)
                        return false;
                    const auto first = packet.size();
                    packet.resize(first + count);
                    for (idx_t i = 0; i < 2; ++i) {
                        UnifiedVectorFormat format;
                        batch.data[shape.spec.window.keys[i].slot].ToUnifiedFormat(count, format);
                        PackSparseKeyColumn(types[i], format, packet.data() + first, count, i);
                    }
                }
                return true;
            }, filters.get())) return false;

    const auto rows = total.load(std::memory_order_relaxed);
    if (!rows) {
        out.SetCardinality(0);
        return true;
    }
    char error[256] {};
    void *raw = nullptr;
    const auto status = api->create(static_cast<unsigned>(rows), 1, budget, &raw, error);
    if (status == TQEX_COMPACT_RETRY) return false;
    if (status != TQEX_COMPACT_OK) throw ExecutorException("sparse grouped create: %s", error);
    std::unique_ptr<void, decltype(api->destroy)> session(raw, api->destroy);

    std::vector<uint32_t> codes(PACKET_ROWS), ends(PACKET_ROWS + 1);
    std::vector<int64_t> positions(PACKET_ROWS);
    for (uint32_t index = 0; index < PACKET_ROWS; ++index) {
        codes[index] = index;
        ends[index + 1] = (index + 1) * KEY_BYTES;
    }
    idx_t position = 0;
    for (const auto &keys : packets) {
        for (idx_t start = 0; start < keys.size(); start += PACKET_ROWS) {
            const auto count = static_cast<unsigned>(std::min<idx_t>(PACKET_ROWS, keys.size() - start));
            for (unsigned i = 0; i < count; ++i)
                positions[i] = position++;
            tqex_compact_packet packet {keys[start].data(), ends.data(), codes.data(), positions.data(),
                                        count * KEY_BYTES, count, count};
            const auto rc = api->push(session.get(), 0, &packet, error);
            if (rc == TQEX_COMPACT_RETRY) return false;
            if (rc != TQEX_COMPACT_OK) throw ExecutorException("sparse grouped push: %s", error);
        }
    }

    struct Result {
        const LogicalType *types;
        vector<vector<Value>> rows;
        std::exception_ptr error;
    } result {types, {}, {}};
    const auto emit = [](void *opaque, unsigned, const tqex_compact_winner *winner,
                         const uint8_t *key, unsigned size) {
        auto &result = *static_cast<Result *>(opaque);
        try {
            if (!key || size != KEY_BYTES) throw InternalException("invalid packed group key");
            vector<Value> row;
            for (idx_t column = 0; column < 2; ++column) {
                int64_t value;
                std::memcpy(&value, key + 1 + column * sizeof(value), sizeof(value));
                row.push_back(*key & (1u << column) ? GroupedKeyValue(result.types[column], value)
                                                   : Value(result.types[column]));
            }
            row.push_back(Value::BIGINT(NumericCast<int64_t>(winner->count)));
            result.rows.push_back(std::move(row));
            return 0;
        } catch (...) {
            result.error = std::current_exception();
            return -1;
        }
    };
    const auto rc = finish(session.get(), plan.grouped_limit + plan.grouped_offset,
                           plan.grouped_offset, 0, emit, &result, error);
    if (result.error) std::rethrow_exception(result.error);
    if (rc == TQEX_COMPACT_RETRY) return false;
    if (rc != TQEX_COMPACT_OK) throw ExecutorException("sparse grouped finish: %s", error);
    out.SetCardinality(result.rows.size());
    for (idx_t row = 0; row < result.rows.size(); ++row) {
        for (idx_t column = 0; column < plan.grouped_output_sources.size(); ++column) {
            out.SetValue(column, row, result.rows[row][plan.grouped_output_sources[column]]);
        }
    }
    if (std::getenv("TQEX_COMPACT_COUNT_TRACE")) {
        std::fprintf(stderr, "sparse fixed-key count rows=%llu workers=%u\n",
                     static_cast<unsigned long long>(rows), workers);
    }
    return true;
}
