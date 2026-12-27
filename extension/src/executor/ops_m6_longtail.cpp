#include "executor/ops_m6_longtail.hpp"
#include "abi/m6_longtail_loader.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace duckdb {
namespace tenzza {
namespace {

bool Fold(ClientContext &client, const Expression &expr, Value &value) {
    return expr.IsFoldable() && expr.IsScalar() && !expr.IsVolatile() && !expr.HasParameter() &&
           !expr.HasSubquery() && !ExprContainsErrorFunction(expr) &&
           ExpressionExecutor::TryEvaluateScalar(client, expr, value);
}

bool ConstantText(ClientContext &client, const Expression &expr, string &text) {
    bool is_null = false;
    if (expr.return_type.id() != LogicalTypeId::VARCHAR ||
        !ExtractConstVarcharValue(expr, is_null, text, &client) || is_null) return false;
    return text.size() <= UINT32_MAX && text.find('\0') == string::npos;
}

uint64_t MaskWords(uint64_t rows) { return rows / 64 + (rows % 64 != 0); }

struct EngineOutput {
    TenzzaColumnView view;
    int32_t device;

    explicit EngineOutput(int32_t device_id) : view(), device(device_id) {}
    EngineOutput(const EngineOutput &) = delete;
    EngineOutput &operator=(const EngineOutput &) = delete;

    ~EngineOutput() {
        const auto release = GetPrimitivesApi().device_free;
        void *buffers[] = {view.d_data, view.d_offs, view.d_lens, view.d_valid_bits,
                           const_cast<uint32_t *>(view.d_dict_codes),
                           const_cast<uint64_t *>(view.d_dict_valid_bits)};
        for (auto ptr : buffers) if (ptr && release) release(ptr, device);
    }

    template <typename Element>
    DeviceBuffer Take(Element *&ptr, uint64_t bytes) {
        auto result = DeviceBuffer::Adopt(const_cast<void *>(static_cast<const void *>(ptr)), bytes, device);
        ptr = nullptr;
        return result;
    }

    bool Finish(int32_t status, ExecRuntimeState &state, const LogicalType &type, uint64_t rows,
                TenzzaDType dtype, const char *variant, DeviceColumn &out) {
        if (status == TENZZA_EXPR_ERR_UNSUPPORTED) return false;
        if (status != 0) {
            if (state.exec_ctx.client.interrupted) throw InterruptException();
            throw InvalidInputException("%s failed (engine status %d)", variant, status);
        }
        const bool dict = view.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
        const bool text = dtype == TENZZA_DTYPE_VARCHAR;
        const uint64_t entries = dict ? view.dict_cardinality : rows;
        if (view.row_count != rows || view.dtype != dtype ||
            (!dict && view.storage_kind != TENZZA_STORAGE_FLAT) ||
            (dict && (!text || (rows && !view.d_dict_codes))) ||
            (rows && view.has_nulls && !view.d_valid_bits && !view.d_dict_valid_bits) ||
            (text && entries && (!view.d_offs || !view.d_lens)) ||
            ((text ? view.byte_count : rows) && !view.d_data)) {
            throw InternalException("[OWNER:EXECUTOR_EXEC] Invalid column returned by %s", variant);
        }
        DeviceColumn result;
        result.logical_type = type;
        result.dtype = dtype;
        result.device_id = device;
        result.row_count = rows;
        result.storage_kind = static_cast<TenzzaColumnStorageKind>(view.storage_kind);
        result.has_nulls = view.has_nulls != 0 || view.d_dict_valid_bits != nullptr;
        result.valid_bits = Take(view.d_valid_bits, MaskWords(rows) * sizeof(uint64_t));
        if (text) {
            result.byte_count = view.byte_count;
            result.data = Take(view.d_data, view.byte_count);
            result.offsets = Take(view.d_offs, (entries + 1) * sizeof(uint32_t));
            result.lengths = Take(view.d_lens, entries * sizeof(uint32_t));
        } else {
            const uint64_t width = dtype == TENZZA_DTYPE_BOOL ? 1 : dtype == TENZZA_DTYPE_F32 ? 4 : 8;
            result.data = Take(view.d_data, rows * width);
        }
        if (dict) {
            result.dict_cardinality = view.dict_cardinality;
            result.dict_is_canonical = view.dict_is_canonical != 0;
            result.dict_is_sorted_lex = view.dict_is_sorted_lex != 0;
            result.dict_codes = Take(view.d_dict_codes, rows * sizeof(uint32_t));
            result.dict_valid_bits = Take(view.d_dict_valid_bits, MaskWords(entries) * sizeof(uint64_t));
        }
        state.RecordVariant(variant, "expr");
        state.RecordKernelLaunch();
        out = std::move(result);
        return true;
    }
};

int32_t DatePart(const string &name) {
    static const char *const names[] = {"second", "minute", "hour", "day", "week", "month",
                                        "quarter", "year", "dow", "doy"};
    static const char *const plurals[] = {"seconds", "minutes", "hours", "days", "weeks",
                                          "months", "quarters", "years"};
    for (int32_t i = 0; i < 10; ++i) if (name == names[i]) return i;
    for (int32_t i = 0; i < 8; ++i) if (name == plurals[i]) return i;
    if (name == "dayofweek") return TENZZA_TZ_PART_DOW;
    if (name == "dayofyear") return TENZZA_TZ_PART_DOY;
    return -1;
}

struct VectorInput {
    TenzzaColumnView view = {};
    DeviceBuffer folded_mask;

    bool Prepare(const DeviceColumn &column, uint32_t dim) {
        const uint64_t rows = column.row_count;
        if (!dim || column.host_source || column.dtype != TENZZA_DTYPE_FIXED_VECTOR ||
            column.storage_kind != TENZZA_STORAGE_FIXED_VECTOR || column.fixed_vec_dim != dim ||
            column.fixed_vec_elem_dtype != TENZZA_DTYPE_F32 || column.nested_children.size() > 1 ||
            rows > (std::numeric_limits<int32_t>::max() - 1u) / dim ||
            column.data.SizeBytes() < rows * dim * sizeof(float) ||
            (rows && column.has_nulls && !column.ValidBitsPtr())) return false;
        view = column.MakeView();
        view.nested_children = nullptr;
        view.nested_num_children = 0;
        if (!rows || column.nested_children.empty()) return true;
        const auto &child = column.nested_children.front();
        if (child.row_count != rows * dim || child.device_id != column.device_id) return false;
        if (!child.ValidBitsPtr()) return !child.has_nulls;
        const auto copy = GetPrimitivesApi().memcpy_d2h;
        if (!copy) return false;
        std::vector<uint64_t> elements(MaskWords(child.row_count));
        std::vector<uint64_t> valid(MaskWords(rows), UINT64_MAX);
        const uint64_t bytes = valid.size() * sizeof(uint64_t);
        if (copy(elements.data(), child.ValidBitsPtr(), elements.size() * sizeof(uint64_t), column.device_id) ||
            (view.d_valid_bits && copy(valid.data(), view.d_valid_bits, bytes, column.device_id))) {
            throw IOException("Failed to copy fixed-vector validity");
        }
        for (uint64_t idx = 0; idx < elements.size(); ++idx) {
            if (elements[idx] == UINT64_MAX) continue;
            const uint64_t start = idx * 64;
            const uint64_t end = std::min<uint64_t>(start + 64, child.row_count);
            for (uint64_t pos = start; pos < end; ++pos) {
                if ((elements[idx] >> (pos - start)) & 1ULL) continue;
                const uint64_t row = pos / dim;
                // DuckDB raises InvalidInputException when a non-NULL ARRAY contains NULL elements.
                if ((valid[row / 64] >> (row % 64)) & 1ULL) return false;
            }
        }
        return true;
    }
};

int32_t VectorMetric(const string &name) {
    if (name == "array_distance" || name == "<->") return TENZZA_VEC_METRIC_L2;
    if (name == "array_cosine_similarity") return TENZZA_VEC_METRIC_COSINE_SIM;
    if (name == "array_cosine_distance" || name == "<=>") return TENZZA_VEC_METRIC_COSINE_DIST;
    if (name == "array_inner_product" || name == "array_dot_product") return TENZZA_VEC_METRIC_INNER_PROD;
    return -1;
}

struct CapabilityState : public GlobalTableFunctionState { bool finished = false; };

unique_ptr<FunctionData> BindCapabilities(ClientContext &, TableFunctionBindInput &,
                                          vector<LogicalType> &types, vector<string> &names) {
    names = {"json_eval", "tzdb_zone", "vector_distance", "vector_topk", "vector_ivfpq"};
    types.assign(names.size(), LogicalType::BOOLEAN);
    return nullptr;
}

unique_ptr<GlobalTableFunctionState> InitCapabilities(ClientContext &, TableFunctionInitInput &) {
    return make_uniq<CapabilityState>();
}

void ReadCapabilities(ClientContext &, TableFunctionInput &input, DataChunk &output) {
    auto &state = input.global_state->Cast<CapabilityState>();
    if (state.finished) return;
    const auto &api = GetM6LongTailApi();
    output.SetCardinality(1);
    output.SetValue(0, 0, Value::BOOLEAN(api.eval_json != nullptr));
    output.SetValue(1, 0, Value::BOOLEAN(api.eval_tzdb_zone != nullptr));
    output.SetValue(2, 0, Value::BOOLEAN(api.vector_distance_eval != nullptr));
    output.SetValue(3, 0, Value::BOOLEAN(api.vector_topk_eval != nullptr));
    output.SetValue(4, 0, Value::BOOLEAN(api.HasIvfPq()));
    state.finished = true;
}

} // namespace

bool EvalM6JsonOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                     const BoundFunctionExpression &fn, ExprLoweringSite site, DeviceColumn &out,
                     const CompiledExprNode *compiled_opt) {
    const CompiledExprNode *cn = dyn_dispatch::ResolveCompiledExprNode(state, fn, compiled_opt);
    if (cn && cn->kind != ExprOpDispatchKind::Unset && cn->kind != ExprOpDispatchKind::M6Longtail) return false;
    const auto &args = fn.children;
    if (args.empty() || args.size() > 2 || args[0]->return_type.id() != LogicalTypeId::VARCHAR) return false;
    const string name = (cn && !cn->canonical_name.empty()) ? cn->canonical_name : CanonicalFuncName(fn);
    TenzzaJsonEvalSpec spec = {};
    TenzzaDType dtype = TENZZA_DTYPE_VARCHAR;
    const auto result_id = fn.return_type.id();
    if (name == "json_extract" || name == "json_extract_path" || name == "->") spec.op_kind = TENZZA_JSON_EXTRACT;
    else if (name == "json_extract_string" || name == "json_extract_path_text" || name == "->>") spec.op_kind = TENZZA_JSON_EXTRACT_STRING;
    else if (name == "json_type") spec.op_kind = TENZZA_JSON_TYPE;
    else if (name == "json_array_length") {
        if (result_id != LogicalTypeId::BIGINT && result_id != LogicalTypeId::UBIGINT) return false;
        spec.op_kind = TENZZA_JSON_ARRAY_LENGTH;
        dtype = TENZZA_DTYPE_I64;
    } else if (name == "json_exists") {
        if (result_id != LogicalTypeId::BOOLEAN) return false;
        spec.op_kind = TENZZA_JSON_EXISTS;
        dtype = TENZZA_DTYPE_BOOL;
    } else return false;
    if (dtype == TENZZA_DTYPE_VARCHAR && result_id != LogicalTypeId::VARCHAR) return false;
    string path = "$";
    if (args.size() == 1) {
        if (spec.op_kind != TENZZA_JSON_TYPE && spec.op_kind != TENZZA_JSON_ARRAY_LENGTH) return false;
    } else if (!ConstantText(state.exec_ctx.client, *args[1], path) || path.empty() || path[0] == '/') return false;
    const auto evaluate = GetM6LongTailApi().eval_json;
    if (!evaluate || !GetPrimitivesApi().device_free) return false;
    spec.h_path_utf8 = path.c_str();
    spec.path_len = static_cast<uint32_t>(path.size());
    auto source = EvaluateExprOnGpu(state, input, *args[0], site);
    if (source.host_source || source.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (source.IsIndexedStoreRef()) source = MaterializeStoreRefToFlatOnGpu(source, state.device_id);
    const auto view = source.MakeView();
    EngineOutput output(state.device_id);
    const auto status = evaluate(&view, &spec, &output.view, state.device_id);
    if (dtype == TENZZA_DTYPE_I64 && output.view.dtype == TENZZA_DTYPE_U64) dtype = TENZZA_DTYPE_U64;
    if (!output.Finish(status, state, fn.return_type, input.row_count, dtype, "json_eval", out)) return false;
    if (result_id == LogicalTypeId::UBIGINT) out.dtype = TENZZA_DTYPE_U64;
    if (result_id == LogicalTypeId::BIGINT) out.dtype = TENZZA_DTYPE_I64;
    return true;
}

bool EvalM6TzdbOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                     const BoundFunctionExpression &fn, ExprLoweringSite site, DeviceColumn &out,
                     const CompiledExprNode *compiled_opt) {
    const CompiledExprNode *cn = dyn_dispatch::ResolveCompiledExprNode(state, fn, compiled_opt);
    if (cn && cn->kind != ExprOpDispatchKind::Unset && cn->kind != ExprOpDispatchKind::TemporalExt &&
        cn->kind != ExprOpDispatchKind::DynamicString && cn->kind != ExprOpDispatchKind::M6Longtail) return false;
    const auto &args = fn.children;
    if (args.empty() || args.size() > 2) return false;
    const string name = (cn && !cn->canonical_name.empty()) ? cn->canonical_name : CanonicalFuncName(fn);
    auto &client = state.exec_ctx.client;
    TenzzaTzdbEvalSpec spec = {};
    string zone, format;
    idx_t source_idx = 0;
    auto expected = LogicalTypeId::BIGINT;
    if (name == "timezone") {
        if (args.size() != 2 || !ConstantText(client, *args[0], zone)) return false;
        if (zone.empty() || zone[0] == '+' || zone[0] == '-' || StringUtil::Lower(zone) == "z") return false;
        if (zone.size() == 10u && StringUtil::Lower(zone.substr(0u, 7u)) == "etc/gmt" &&
            (zone[7] == '+' || zone[7] == '-') && zone[8] == '0') return false;
        source_idx = 1;
        if (args[1]->return_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
            spec.op_kind = TENZZA_TZ_TO_LOCAL_TS;
            expected = LogicalTypeId::TIMESTAMP;
        } else if (args[1]->return_type.id() == LogicalTypeId::TIMESTAMP) {
            spec.op_kind = TENZZA_TZ_FROM_LOCAL_TS;
            expected = LogicalTypeId::TIMESTAMP_TZ;
        } else return false;
    } else {
        if (args.size() == 2 && args[0]->return_type.id() == LogicalTypeId::VARCHAR) source_idx = 1;
        if (args[source_idx]->return_type.id() != LogicalTypeId::TIMESTAMP_TZ) return false;
        if (name == "strftime" && args.size() == 2) {
            if (!ConstantText(client, *args[1 - source_idx], format)) return false;
            if (format.find("%z") != string::npos || format.find("%Z") != string::npos) return false;
            spec.op_kind = TENZZA_TZ_STRFTIME;
            spec.h_fmt_utf8 = format.c_str();
            spec.fmt_len = static_cast<uint32_t>(format.size());
            expected = LogicalTypeId::VARCHAR;
        } else {
            string part = name;
            if (args.size() == 2) {
                if (!source_idx || (name != "date_trunc" && name != "datetrunc" &&
                                    name != "date_part" && name != "datepart" && name != "extract") ||
                    !ConstantText(client, *args[0], part)) return false;
            }
            spec.date_part = DatePart(StringUtil::Lower(part));
            if (spec.date_part < 0) return false;
            if (name == "date_trunc" || name == "datetrunc") {
                if (spec.date_part > TENZZA_TZ_PART_YEAR) return false;
                spec.op_kind = TENZZA_TZ_DATE_TRUNC;
                expected = LogicalTypeId::TIMESTAMP_TZ;
            } else spec.op_kind = TENZZA_TZ_EXTRACT;
        }
        Value setting;
        if (!client.TryGetCurrentSetting("TimeZone", setting) || setting.IsNull()) return false;
        zone = setting.GetValue<string>();
        if (client.TryGetCurrentSetting("Calendar", setting) && !setting.IsNull() &&
            StringUtil::Lower(setting.GetValue<string>()) != "gregorian") return false;
    }
    if (fn.return_type.id() != expected || zone.empty() || zone.size() > UINT32_MAX ||
        zone.find('\0') != string::npos) return false;
    const auto evaluate = GetM6LongTailApi().eval_tzdb_zone;
    if (!evaluate || !GetPrimitivesApi().device_free) return false;
    spec.h_tz_name = zone.c_str();
    spec.tz_name_len = static_cast<uint32_t>(zone.size());
    auto source = EvaluateExprOnGpu(state, input, *args[source_idx], site);
    if (source.host_source || source.dtype != TENZZA_DTYPE_I64) return false;
    if (source.IsGpuColumnStoreRef()) source = MaterializeStoreRefToFlatOnGpu(source, state.device_id);
    if (!source.IsFlat() || source.row_count != input.row_count) return false;
    const auto view = source.MakeView();
    const bool text = spec.op_kind == TENZZA_TZ_STRFTIME;
    const auto dtype = text ? TENZZA_DTYPE_VARCHAR : TENZZA_DTYPE_I64;
    uint64_t capacity = 0;
    if (text) {
        if (format.size() > 256 || input.row_count > UINT32_MAX) return false;
        capacity = std::min<uint64_t>(1ULL << 30, std::max<uint64_t>(64, input.row_count * std::max<uint64_t>(16, format.size())));
    }
    for (int attempt = 0; attempt < 3; ++attempt) {
        auto result = AllocateDeviceColumn(fn.return_type, dtype, input.row_count, capacity,
                                           text || view.d_valid_bits != nullptr, state.device_id);
        auto dst = result.MakeMutableView();
        const auto status = evaluate(&view, &spec, &dst, state.device_id);
        if (status == TENZZA_EXPR_ERR_UNSUPPORTED) return false;
        if (text && status == TENZZA_EXPR_ERR_BUFFER_TOO_SMALL) {
            if (dst.byte_count > UINT32_MAX || capacity == UINT32_MAX) return false;
            capacity = dst.byte_count > capacity ? dst.byte_count : std::min<uint64_t>(UINT32_MAX, capacity * 2);
            continue;
        }
        if (status != TENZZA_EXPR_OK) {
            if (state.exec_ctx.client.interrupted) throw InterruptException();
            throw InvalidInputException("tzdb_zone failed (engine status %d)", status);
        }
        if (dst.row_count != input.row_count || dst.byte_count > capacity || (dst.has_nulls && !dst.d_valid_bits))
            throw InternalException("[OWNER:EXECUTOR_EXEC] Invalid column returned by tzdb_zone");
        result.has_nulls = dst.has_nulls != 0;
        result.byte_count = dst.byte_count;
        if (text) EnsureVarcharLengthsOnGpu(result, state.device_id);
        state.RecordVariant("tzdb_zone", "expr");
        state.RecordKernelLaunch();
        out = std::move(result);
        return true;
    }
    return false;
}

void RegisterM6LongTailFunctions(const Connection &con) {
    TableFunction capabilities("tenzza_longtail_capabilities", {}, ReadCapabilities, BindCapabilities, InitCapabilities);
    CreateTableFunctionInfo info(capabilities);
    Catalog::GetSystemCatalog(*con.context).CreateTableFunction(*con.context, info);
}

bool EvalM6VectorOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                       const BoundFunctionExpression &fn, ExprLoweringSite site, DeviceColumn &out,
                       const CompiledExprNode *compiled_opt) {
    const CompiledExprNode *cn = dyn_dispatch::ResolveCompiledExprNode(state, fn, compiled_opt);
    if (cn && cn->kind != ExprOpDispatchKind::Unset && cn->kind != ExprOpDispatchKind::M6Longtail) return false;
    if (fn.children.size() != 2 || fn.return_type.id() != LogicalTypeId::FLOAT) return false;
    const string name = (cn && !cn->canonical_name.empty()) ? cn->canonical_name : CanonicalFuncName(fn);
    TenzzaVectorSearchSpec spec = {};
    spec.metric_kind = VectorMetric(name);
    if (spec.metric_kind < 0) return false;
    const Expression *left = fn.children[0].get(), *right = fn.children[1].get();
    if (left->return_type.id() != LogicalTypeId::ARRAY || left->return_type != right->return_type ||
        ArrayType::GetChildType(left->return_type).id() != LogicalTypeId::FLOAT) return false;
    const auto dim = ArrayType::GetSize(left->return_type);
    if (!dim || dim > UINT32_MAX) return false;
    spec.vector_dim = static_cast<uint32_t>(dim);
    const auto evaluate = GetM6LongTailApi().vector_distance_eval;
    if (!evaluate || !GetPrimitivesApi().device_free) return false;
    if (left->IsFoldable()) std::swap(left, right);
    if (left->IsFoldable()) return false;
    auto first = EvaluateExprOnGpu(state, input, *left, site);
    VectorInput first_input, second_input;
    if (first.device_id != state.device_id || first.row_count != input.row_count ||
        !first_input.Prepare(first, spec.vector_dim)) return false;
    DeviceColumn second;
    std::vector<float> query;
    if (right->IsFoldable()) {
        Value value;
        if (!Fold(state.exec_ctx.client, *right, value)) return false;
        if (value.IsNull()) {
            auto result = AllocateDeviceColumn(fn.return_type, TENZZA_DTYPE_F32, input.row_count, 0, true, state.device_id);
            if (input.row_count) {
                result.valid_bits.Memset(0, result.valid_bits.SizeBytes());
                result.data.Memset(0, result.data.SizeBytes());
                result.has_nulls = true;
            }
            out = std::move(result);
            return true;
        }
        const auto &entries = ArrayValue::GetChildren(value);
        if (entries.size() != dim) return false;
        query.reserve(dim);
        for (const auto &entry : entries) {
            if (entry.IsNull()) return false;
            query.push_back(entry.GetValue<float>());
        }
        spec.h_query_vec = query.data();
    } else {
        second = EvaluateExprOnGpu(state, input, *right, site);
        if (second.device_id != state.device_id || second.row_count != input.row_count ||
            !second_input.Prepare(second, spec.vector_dim)) return false;
    }
    EngineOutput output(state.device_id);
    const auto status = evaluate(&first_input.view, spec.h_query_vec ? nullptr : &second_input.view,
                                 &spec, &output.view, state.device_id);
    return output.Finish(status, state, fn.return_type, input.row_count, TENZZA_DTYPE_F32, "vector_distance", out);
}

bool ExecuteM6VectorSearchOnGpu(const DeviceColumn &vectors, const TenzzaVectorSearchSpec &spec,
                                const TenzzaIvfPqParams *ann, M6VectorMatches &matches) {
    if (!spec.h_query_vec || !spec.top_k || spec.descending > 1 || !spec.vector_dim ||
        spec.metric_kind < TENZZA_VEC_METRIC_L2 || spec.metric_kind > TENZZA_VEC_METRIC_INNER_PROD) return false;
    const auto &api = GetM6LongTailApi();
    if (ann) {
        if (!api.HasIvfPq() || ann->vector_dim != spec.vector_dim || !ann->num_lists || !ann->nprobe ||
            ann->nprobe > ann->num_lists || !ann->pq_m || ann->vector_dim % ann->pq_m ||
            ann->pq_ksub != 256) return false;
    } else if (!api.vector_topk_eval) return false;
    VectorInput prepared;
    if (!prepared.Prepare(vectors, spec.vector_dim)) return false;
    M6VectorMatches result;
    if (!vectors.row_count) { matches = std::move(result); return true; }
    const uint64_t capacity = std::min<uint64_t>(vectors.row_count, spec.top_k);
    const auto device = vectors.device_id;
    result.row_ids.Allocate(capacity * sizeof(uint32_t), device);
    result.scores.Allocate(capacity * sizeof(float), device);
    auto *ids = result.row_ids.As<uint32_t>();
    auto *scores = result.scores.As<float>();
    auto request = spec;
    request.top_k = static_cast<uint32_t>(capacity);
    int32_t status;
    if (ann) {
        TenzzaIvfPqHandle handle = nullptr;
        status = api.vector_ivfpq_build(&prepared.view, ann, &handle, device);
        std::unique_ptr<void, decltype(api.vector_ivfpq_destroy)> owner(handle, api.vector_ivfpq_destroy);
        if (!status) {
            if (!handle) throw InternalException("[OWNER:EXECUTOR_EXEC] Missing IVF-PQ index after successful build");
            status = api.vector_ivfpq_search(handle, &request, ann->nprobe, ids, scores, &result.count, device);
        }
    } else {
        status = api.vector_topk_eval(&prepared.view, &request, ids, scores, &result.count, device);
    }
    if (status == TENZZA_SETOP_ERR_UNSUPPORTED_OP) return false;
    if (status) throw InvalidInputException("Vector search failed (engine status %d)", status);
    if (result.count > capacity) throw InternalException("[OWNER:EXECUTOR_EXEC] Invalid vector search result count");
    matches = std::move(result);
    return true;
}

}
}
