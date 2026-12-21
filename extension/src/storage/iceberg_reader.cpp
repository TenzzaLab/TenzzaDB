#include "storage/iceberg_reader.hpp"
#include "storage/iceberg_manifest_parser.hpp"
#include "storage/parquet_vortex_lakehouse.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "tenzza_optimizer_hook.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/function/function_set.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"

#include <algorithm>
#include <cstdlib>
#include <dirent.h>
#include <map>
#include <set>
#include <sstream>
#include <unordered_set>

namespace duckdb {
namespace tenzza {
namespace {
using namespace duckdb_yyjson;
using iceberg::ReadDocument;
typedef yyjson_val *Json;

void Check(bool ok, const string &message) {
    if (!ok) {
        throw InvalidInputException("Iceberg: %s", message);
    }
}

Json Field(Json obj, const char *name) {
    Json value = yyjson_obj_get(obj, name);
    return yyjson_is_null(value) ? nullptr : value;
}

int64_t Number(Json value) {
    Check(yyjson_is_int(value) && !(yyjson_is_uint(value) && yyjson_get_uint(value) > INT64_MAX),
          "expected signed integer");
    return yyjson_get_sint(value);
}

int64_t Get(Json obj, const char *name, int64_t fallback) {
    Json value = Field(obj, name);
    return value ? Number(value) : fallback;
}

string Text(Json value) {
    Check(yyjson_is_str(value), "expected string or unsupported nested type");
    return string(yyjson_get_str(value), yyjson_get_len(value));
}

vector<Json> Items(Json array) {
    Check(yyjson_is_arr(array), "expected array");
    vector<Json> values;
    size_t index, count;
    Json item;
    yyjson_arr_foreach(array, index, count, item) {
        values.push_back(item);
    }
    return values;
}

Json SelectId(Json array, const char *key, int64_t id) {
    for (Json item : Items(array)) {
        if (Number(Field(item, key)) == id) {
            return item;
        }
    }
    throw InvalidInputException("Iceberg: unknown %s %lld", key, static_cast<long long>(id));
}

string Local(string path, const string &root = ".") {
    if (path.find("file:///") == 0) {
        path.erase(0, 7);
    }
    Check(!path.empty() && path.find("://") == string::npos && path.find('\0') == string::npos,
          "only local paths supported");
    return path[0] == '/' ? path : root + "/" + path;
}

string Parent(const string &path) {
    const auto slash = path.rfind('/');
    if (slash == string::npos) return ".";
    return slash == 0 ? "/" : path.substr(0, slash);
}

string MetadataPath(const string &path) {
    const string suffix = ".metadata.json";
    if (path.size() >= suffix.size() && path.substr(path.size() - suffix.size()) == suffix) {
        return path;
    }
    const string directory = path + "/metadata/";
    int64_t version = -1;
    std::ifstream hint(directory + "version-hint.text");
    if ((hint >> version) && version >= 0) {
        string candidate = directory + "v" + std::to_string(version) + suffix;
        if (std::ifstream(candidate).good()) {
            return candidate;
        }
    }
    std::unique_ptr<DIR, int (*)(DIR *)> dir(opendir(directory.c_str()), closedir);
    Check(dir != nullptr, "cannot open metadata directory");
    version = -1;
    string selected;
    while (dirent *entry = readdir(dir.get())) {
        string name(entry->d_name);
        size_t end = name.find_first_not_of("0123456789", 1);
        if (name[0] != 'v' || end == string::npos || end <= 1 || name.substr(end) != suffix) {
            continue;
        }
        int64_t candidate = std::stoll(name.substr(1, end - 1));
        if (candidate > version) {
            version = candidate;
            selected = directory + name;
        }
    }
    Check(!selected.empty(), "missing metadata JSON");
    return selected;
}

LogicalType ColumnType(const string &kind) {
    static const std::map<string, LogicalType> types = {
        {"boolean", LogicalType::BOOLEAN}, {"int", LogicalType::INTEGER}, {"long", LogicalType::BIGINT},
        {"float", LogicalType::FLOAT}, {"double", LogicalType::DOUBLE}, {"date", LogicalType::DATE},
        {"time", LogicalType::TIME}, {"timestamp", LogicalType::TIMESTAMP},
        {"timestamptz", LogicalType::TIMESTAMP_TZ}, {"string", LogicalType::VARCHAR},
        {"binary", LogicalType::BLOB}, {"uuid", LogicalType::UUID}};
    auto found = types.find(kind);
    if (found != types.end()) {
        return found->second;
    }
    if (kind.find("decimal(") == 0) {
        std::istringstream input(kind.substr(8));
        int precision, scale;
        char comma, close;
        Check((input >> precision >> comma >> scale >> close) && comma == ',' && close == ')' &&
              input.peek() == std::char_traits<char>::eof() && precision > 0 && precision <= 38 && scale >= 0 && scale <= precision,
              "invalid decimal type");
        return LogicalType::DECIMAL(static_cast<uint8_t>(precision), static_cast<uint8_t>(scale));
    }
    throw InvalidInputException("Iceberg: unsupported type %s", kind);
}

struct Predicate {
    idx_t column;
    ExpressionType op;
    Value constant;
};

struct PartitionField {
    string name;
    int64_t source;
    bool identity;
};

struct Binding : TableFunctionData {
    string root;
    int64_t version = 0;
    vector<string> names;
    vector<LogicalType> types;
    vector<int64_t> ids;
    std::map<int64_t, idx_t> columns;
    std::map<int64_t, vector<PartitionField>> specs;
    vector<Predicate> predicates;
    std::shared_ptr<yyjson_doc> metadata;
    Json snapshot = nullptr;

    unique_ptr<FunctionData> Copy() const override {
        auto copy = make_uniq<Binding>();
        copy->root = root;
        copy->version = version;
        copy->names = names;
        copy->types = types;
        copy->ids = ids;
        copy->columns = columns;
        copy->specs = specs;
        copy->predicates = predicates;
        copy->metadata = metadata;
        copy->snapshot = snapshot;
        return std::move(copy);
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto &other = other_p.Cast<Binding>();
        return root == other.root && version == other.version &&
               metadata.get() == other.metadata.get() && snapshot == other.snapshot &&
               names == other.names && ids == other.ids;
    }
};

unique_ptr<FunctionData> Bind(ClientContext &context, TableFunctionBindInput &input,
                              vector<LogicalType> &types, vector<string> &names) {
    Check(DBConfig::GetConfig(context).options.enable_external_access, "external access disabled");
    Check(!input.inputs[0].IsNull(), "NULL table path");
    auto binding = make_uniq<Binding>();
    string path = MetadataPath(Local(input.inputs[0].ToString()));
    auto owned_doc = ReadDocument(path);
    binding->metadata = std::shared_ptr<yyjson_doc>(owned_doc.release(), yyjson_doc_free);
    Json doc = yyjson_doc_get_root(binding->metadata.get());
    binding->version = Number(Field(doc, "format-version"));
    Check(binding->version == 1 || binding->version == 2, "unsupported format-version");
    binding->root = Field(doc, "location") ? Local(Text(Field(doc, "location"))) : Parent(Parent(path));
    auto named = input.named_parameters.find("snapshot_id");
    bool explicit_id = input.inputs.size() == 2 || named != input.named_parameters.end();
    Check(input.inputs.size() != 2 || named == input.named_parameters.end(), "duplicate snapshot_id");
    int64_t snapshot_id = Get(doc, "current-snapshot-id", -1);
    if (explicit_id) {
        const Value &arg = input.inputs.size() == 2 ? input.inputs[1] : named->second;
        Check(!arg.IsNull(), "NULL snapshot_id");
        snapshot_id = arg.GetValue<int64_t>();
    }
    if (explicit_id || snapshot_id != -1) {
        Check(Field(doc, "snapshots") != nullptr, "unknown snapshot");
        binding->snapshot = SelectId(Field(doc, "snapshots"), "snapshot-id", snapshot_id);
    }
    int64_t schema_id = Get(doc, "current-schema-id", 0);
    if (explicit_id) {
        schema_id = Get(binding->snapshot, "schema-id", schema_id);
    }
    Json schema = Field(doc, "schemas") ? SelectId(Field(doc, "schemas"), "schema-id", schema_id)
                                       : Field(doc, "schema");
    for (Json field : Items(Field(schema, "fields"))) {
        int64_t id = Number(Field(field, "id"));
        Check(id > 0 && binding->columns.emplace(id, names.size()).second, "invalid field ID");
        binding->ids.push_back(id);
        names.push_back(Text(Field(field, "name")));
        types.push_back(ColumnType(Text(Field(field, "type"))));
    }
    Check(!names.empty(), "empty schema");
    binding->names = names;
    binding->types = types;
    Json specs = Field(doc, "partition-specs");
    for (Json spec : specs ? Items(specs) : vector<Json>{doc}) {
        auto &fields = binding->specs[Get(spec, "spec-id", 0)];
        Json parts = Field(spec, specs ? "fields" : "partition-spec");
        if (parts) {
            for (Json field : Items(parts)) {
                fields.push_back({Text(Field(field, "name")), Number(Field(field, "source-id")),
                                  Text(Field(field, "transform")) == "identity"});
            }
        }
    }
    return std::move(binding);
}

void PushPredicates(ClientContext &, LogicalGet &get, FunctionData *bind_data,
                    vector<unique_ptr<Expression>> &filters) {
    auto &binding = (bind_data ? bind_data : get.bind_data.get())->Cast<Binding>();
    const auto &ids = get.GetColumnIds();
    for (const auto &expr : filters) {
        if (expr->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
            continue;
        }
        const auto &cmp = expr->Cast<BoundComparisonExpression>();
        const Expression *column = cmp.left.get(), *constant = cmp.right.get();
        ExpressionType op = cmp.GetExpressionType();
        if (column->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            std::swap(column, constant);
            op = FlipComparisonExpression(op);
        }
        if (column->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
            constant->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            continue;
        }
        const auto &ref = column->Cast<BoundColumnRefExpression>().binding;
        if (ref.table_index == get.table_index && ref.column_index < ids.size()) {
            binding.predicates.push_back({ids[ref.column_index].GetPrimaryIndex(), op,
                                          constant->Cast<BoundConstantExpression>().value});
        }
    }
    for (const auto &entry : get.table_filters.filters) {
        if (entry.second->filter_type == TableFilterType::CONSTANT_COMPARISON &&
            entry.first < ids.size()) {
            const auto &filter = entry.second->Cast<ConstantFilter>();
            binding.predicates.push_back(
                {ids[entry.first].GetPrimaryIndex(), filter.comparison_type, filter.constant});
        }
    }
}

Json Metric(Json metrics, int64_t id) {
    if (yyjson_is_arr(metrics)) {
        for (Json item : Items(metrics)) {
            if (Number(Field(item, "key")) == id) {
                return Field(item, "value");
            }
        }
        return nullptr;
    }
    return Field(metrics, std::to_string(id).c_str());
}

Value Bound(Json value, const LogicalType &type, bool binary) {
    if (!value) {
        return Value(type);
    }
    if (type.id() == LogicalTypeId::VARCHAR && yyjson_is_str(value)) {
        return Value(Text(value));
    }
    if (type.id() != LogicalTypeId::INTEGER && type.id() != LogicalTypeId::BIGINT) {
        return Value(type);
    }
    if (yyjson_is_int(value)) {
        return Value::BIGINT(Number(value)).DefaultCastAs(type);
    }
    if (binary && yyjson_is_str(value)) {
        string bytes = Text(value);
        if (bytes.size() == 4 || (bytes.size() == 8 && type.id() == LogicalTypeId::BIGINT)) {
            uint64_t bits = 0;
            for (size_t index = bytes.size(); index > 0; --index) {
                bits = (bits << 8) | static_cast<unsigned char>(bytes[index - 1]);
            }
            return Value::BIGINT(bytes.size() == 4 ? static_cast<int32_t>(bits) : static_cast<int64_t>(bits))
                .DefaultCastAs(type);
        }
    }
    return Value(type);
}

bool Excludes(const Predicate &pred, const Value &lower, const Value &upper) {
    const Value &key = pred.constant;
    if (key.IsNull() || key.type() != lower.type()) {
        return false;
    }
    switch (pred.op) {
    case ExpressionType::COMPARE_EQUAL:
        return (!lower.IsNull() && key < lower) || (!upper.IsNull() && key > upper);
    case ExpressionType::COMPARE_LESSTHAN: return !lower.IsNull() && lower >= key;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: return !lower.IsNull() && lower > key;
    case ExpressionType::COMPARE_GREATERTHAN: return !upper.IsNull() && upper <= key;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return !upper.IsNull() && upper < key;
    default: return false;
    }
}

struct File {
    string path;
    int64_t content, sequence, spec, rows;
    vector<string> partition;
    vector<idx_t> keys;
    std::unordered_set<int64_t> removed;
};

bool Prune(const Binding &binding, Json obj, const vector<PartitionField> &fields, bool manifest, bool binary) {
    Json summaries = Field(obj, "partitions");
    for (const auto &pred : binding.predicates) {
        if (pred.column >= binding.ids.size() || pred.op == ExpressionType::COMPARE_DISTINCT_FROM ||
            pred.op == ExpressionType::COMPARE_NOT_DISTINCT_FROM || pred.constant.IsNull()) {
            continue;
        }
        const auto id = binding.ids[pred.column];
        const auto &type = binding.types[pred.column];
        for (idx_t index = 0; index < fields.size(); ++index) {
            const auto &field = fields[index];
            if (!field.identity || field.source != id) {
                continue;
            }
            if (manifest) {
                Json summary = yyjson_arr_get(summaries, index);
                if (Excludes(pred, Bound(Field(summary, "lower_bound"), type, binary),
                                   Bound(Field(summary, "upper_bound"), type, binary))) {
                    return true;
                }
            } else {
                Json part = yyjson_obj_get(Field(obj, "partition"), field.name.c_str());
                Value value = Bound(part, type, false);
                if (yyjson_is_null(part) || Excludes(pred, value, value)) {
                    return true;
                }
            }
        }
        if (!manifest) {
            Json nulls = Metric(Field(obj, "null_value_counts"), id);
            if ((nulls && Number(nulls) == Number(Field(obj, "record_count"))) ||
                Excludes(pred, Bound(Metric(Field(obj, "lower_bounds"), id), type, binary),
                               Bound(Metric(Field(obj, "upper_bounds"), id), type, binary))) {
                return true;
            }
        }
    }
    return false;
}

string PartitionValue(Json value) {
    Check(value != nullptr, "missing partition field");
    if (yyjson_is_str(value)) {
        return "s" + Text(value);
    }
    Check(yyjson_is_num(value) || yyjson_is_null(value) || yyjson_is_bool(value), "invalid partition");
    std::unique_ptr<char, decltype(&std::free)> encoded(yyjson_val_write(value, 0, nullptr), std::free);
    Check(encoded != nullptr, "invalid partition value");
    return string(encoded.get());
}

void PlanFiles(const Binding &binding, vector<File> &data, vector<File> &deletes) {
    if (!binding.snapshot) {
        return;
    }
    auto list = Field(binding.snapshot, "manifest-list");
    auto manifests = Field(binding.snapshot, "manifests");
    iceberg::manifest_detail::Document document(nullptr, yyjson_doc_free);
    bool binary = false;
    if (list) {
        string path = Local(Text(list), binding.root);
        document = ReadDocument(path, &binary);
        manifests = yyjson_doc_get_root(document.get());
        if (yyjson_is_obj(manifests)) {
            manifests = Field(manifests, "manifests");
        }
    }
    std::set<string> live;
    for (Json manifest : Items(manifests)) {
        const string path = Local(Text(yyjson_is_str(manifest) ? manifest : Field(manifest, "manifest_path")), binding.root);
        const int64_t spec = Get(manifest, "partition_spec_id", 0);
        auto found = binding.specs.find(spec);
        Check(found != binding.specs.end(), "unknown partition spec");
        const auto &fields = found->second;
        const int64_t kind = Get(manifest, "content", 0);
        Check(!Field(manifest, "key_metadata"), "encrypted manifest unsupported");
        if (kind == 0 && Prune(binding, manifest, fields, true, binary)) {
            AddStorageRgPruned(1);
            continue;
        }
        bool avro = false;
        auto entries = ReadDocument(path, &avro);
        Json root = yyjson_doc_get_root(entries.get());
        for (Json entry : Items(yyjson_is_arr(root) ? root : Field(root, "entries"))) {
            int64_t status = Number(Field(entry, "status"));
            if (status == 2) {
                continue;
            }
            Check(status == 0 || status == 1, "invalid entry status");
            Json obj = Field(entry, "data_file");
            File file;
            file.spec = spec;
            file.content = Get(obj, "content", 0);
            Check(file.content >= 0 && file.content <= 2 && kind == (file.content ? 1 : 0), "invalid file content");
            Check(Text(Field(obj, "file_format")) == "PARQUET", "only PARQUET format supported");
            Check(!Field(obj, "key_metadata"), "encrypted Parquet unsupported");
            file.path = Local(Text(Field(obj, "file_path")), binding.root);
            Check(live.insert(file.path).second, "duplicate live file");
            file.rows = Number(Field(obj, "record_count"));
            int64_t inherited = Get(manifest, "sequence_number", binding.version == 1 ? 0 : -1);
            file.sequence = Get(entry, "sequence_number", status == 1 || inherited == 0 ? inherited : -1);
            Check(file.sequence >= 0 && file.rows >= 0, "invalid sequence number or record count");
            for (const auto &field : fields) {
                file.partition.push_back(PartitionValue(yyjson_obj_get(Field(obj, "partition"), field.name.c_str())));
            }
            if (file.content == 2) {
                for (Json key : Items(Field(obj, "equality_ids"))) {
                    auto column = binding.columns.find(Number(key));
                    Check(column != binding.columns.end(), "unknown equality field ID");
                    file.keys.push_back(column->second);
                }
                Check(!file.keys.empty(), "missing equality keys");
            }
            if (!file.content && Prune(binding, obj, fields, false, avro)) {
                AddStorageRgPruned(1);
                continue;
            }
            (file.content ? deletes : data).push_back(std::move(file));
        }
    }
}

typedef vector<Value> Key;
struct KeyHash {
    size_t operator()(const Key &key) const {
        size_t hash = 0;
        for (const auto &value : key) {
            hash = hash * 131 + value.Hash();
        }
        return hash;
    }
};
struct KeyEqual {
    bool operator()(const Key &left, const Key &right) const {
        return left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin(), Value::NotDistinctFrom);
    }
};
struct Equality {
    vector<idx_t> columns;
    std::unordered_set<Key, KeyHash, KeyEqual> values;
};

struct Stream {
    LakehouseParquetFile source;
    unique_ptr<QueryResult> result;
    vector<idx_t> columns;
    int64_t remaining;

    Stream(Connection &connection, const Binding &binding, const File &file)
        : source(file.path), remaining(file.rows) {
        (void)connection.Query("SET tenzza_execution_mode='duckdb'");
        result = connection.SendQuery("SELECT * FROM read_parquet('" + source.Path() +
            "', hive_partitioning=false" + (file.content ? ")" : ", file_row_number=true)"));
        if (result->HasError()) {
            throw InvalidInputException("Iceberg Parquet: %s", result->GetError());
        }
        if (file.content == 1) {
            columns.push_back(Find("file_path", LogicalType::VARCHAR));
            columns.push_back(Find("pos", LogicalType::BIGINT));
        } else if (file.content == 2) {
            for (idx_t key : file.keys) {
                columns.push_back(Find(binding.names[key], binding.types[key]));
            }
        } else {
            for (idx_t index = 0; index < binding.names.size(); ++index) {
                Check(binding.names[index] != "file_row_number", "reserved Parquet column");
                columns.push_back(Find(binding.names[index], binding.types[index]));
            }
            columns.push_back(Find("file_row_number", LogicalType::BIGINT));
        }
    }

    idx_t Find(const string &name, const LogicalType &type) const {
        auto found = std::find(result->names.begin(), result->names.end(), name);
        Check(found != result->names.end(), "missing Parquet field: " + name);
        idx_t index = found - result->names.begin();
        Check(result->types[index] == type, "incompatible Parquet type: " + name);
        return index;
    }

    unique_ptr<DataChunk> Next() {
        auto chunk = result->Fetch();
        if (result->HasError()) {
            throw InvalidInputException("Iceberg Parquet: %s", result->GetError());
        }
        if (source.Transport()) {
            SetStorageIoTransport(source.Transport());
        }
        if (!chunk || !chunk->size()) {
            Check(remaining == 0, "record count mismatch");
            return nullptr;
        }
        remaining -= static_cast<int64_t>(chunk->size());
        Check(remaining >= 0, "record count mismatch");
        return chunk;
    }
};

struct ScanState : GlobalTableFunctionState {
    Connection connection;
    vector<File> data;
    vector<Equality> equality;
    vector<vector<idx_t>> applicable;
    idx_t current = 0;
    unique_ptr<Stream> stream;

    explicit ScanState(ClientContext &context) : connection(DatabaseInstance::GetDatabase(context)) {}
};

bool SamePartition(const File &left, const File &right) {
    return left.spec == right.spec && left.partition == right.partition;
}

void LoadDeletes(ScanState &state, const Binding &binding, const vector<File> &deletes) {
    std::map<string, idx_t> paths;
    state.applicable.resize(state.data.size());
    for (idx_t index = 0; index < state.data.size(); ++index) {
        paths.emplace(state.data[index].path, index);
    }
    for (const auto &file : deletes) {
        if (file.content == 2) {
            bool needed = false;
            for (idx_t index = 0; index < state.data.size(); ++index) {
                const auto &data = state.data[index];
                if (file.sequence > data.sequence && (file.partition.empty() || SamePartition(data, file))) {
                    state.applicable[index].push_back(state.equality.size());
                    needed = true;
                }
            }
            if (!needed) {
                continue;
            }
            state.equality.emplace_back();
            state.equality.back().columns = file.keys;
        }
        Stream reader(state.connection, binding, file);
        while (auto chunk = reader.Next()) {
            for (idx_t row = 0; row < chunk->size(); ++row) {
                if (file.content == 1) {
                    auto target = chunk->GetValue(reader.columns[0], row);
                    auto position = chunk->GetValue(reader.columns[1], row);
                    Check(!target.IsNull() && !position.IsNull(), "NULL position delete");
                    auto found = paths.find(Local(target.GetValue<string>(), binding.root));
                    if (found != paths.end()) {
                        auto &data = state.data[found->second];
                        if (file.sequence >= data.sequence && SamePartition(data, file)) {
                            auto pos = position.GetValue<int64_t>();
                            Check(pos >= 0 && pos < data.rows, "invalid delete position");
                            data.removed.insert(pos);
                        }
                    }
                } else {
                    Key key;
                    for (idx_t col : reader.columns) {
                        key.push_back(chunk->GetValue(col, row));
                    }
                    state.equality.back().values.insert(std::move(key));
                }
            }
        }
    }
}

unique_ptr<GlobalTableFunctionState> Init(ClientContext &context, TableFunctionInitInput &input) {
    auto hook = GetOrCreateTenzzaState(context);
    auto stats = hook ? hook->GetOrCreateStorageStatsState() : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext scope(stats.get());
    ResetStorageStats();
    SetStorageBackend("iceberg");
    auto state = make_uniq<ScanState>(context);
    const auto &binding = input.bind_data->Cast<Binding>();
    vector<File> deletes;
    PlanFiles(binding, state->data, deletes);
    if (!state->data.empty()) {
        LoadDeletes(*state, binding, deletes);
    }
    return std::move(state);
}

void Scan(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
    auto hook = GetOrCreateTenzzaState(context);
    auto stats = hook ? hook->GetOrCreateStorageStatsState() : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext scope(stats.get());
    auto &state = input.global_state->Cast<ScanState>();
    const auto &binding = input.bind_data->Cast<Binding>();
    while (state.current < state.data.size()) {
        auto &file = state.data[state.current];
        if (!state.stream) {
            state.stream = make_uniq<Stream>(state.connection, binding, file);
            AddStorageRgLoaded(1);
        }
        auto chunk = state.stream->Next();
        if (!chunk) {
            state.stream.reset();
            ++state.current;
            continue;
        }
        const auto &columns = state.stream->columns;
        SelectionVector alive(STANDARD_VECTOR_SIZE);
        idx_t count = 0;
        for (idx_t row = 0; row < chunk->size(); ++row) {
            if (!file.removed.empty() && file.removed.count(chunk->GetValue(columns.back(), row).GetValue<int64_t>())) {
                continue;
            }
            bool deleted = false;
            for (idx_t index : state.applicable[state.current]) {
                const auto &rule = state.equality[index];
                Key key;
                for (idx_t col : rule.columns) {
                    key.push_back(chunk->GetValue(columns[col], row));
                }
                if (rule.values.count(key)) {
                    deleted = true;
                    break;
                }
            }
            if (!deleted) {
                alive.set_index(count++, row);
            }
        }
        if (count) {
            for (idx_t col = 0; col < binding.names.size(); ++col) {
                output.data[col].Slice(chunk->data[columns[col]], alive, count);
            }
            output.SetCardinality(count);
            return;
        }
    }
    output.SetCardinality(0);
}
} // namespace

void RegisterReadIcebergTableFunction(const Connection &con) {
    RegisterLakehouseFileSystem(con);
    TableFunctionSet functions("read_iceberg");
    TableFunction current("read_iceberg", {LogicalType::VARCHAR}, Scan, Bind, Init);
    current.named_parameters["snapshot_id"] = LogicalType::BIGINT;
    current.pushdown_complex_filter = PushPredicates;
    functions.AddFunction(current);
    TableFunction historical("read_iceberg", {LogicalType::VARCHAR, LogicalType::BIGINT}, Scan, Bind, Init);
    historical.pushdown_complex_filter = PushPredicates;
    functions.AddFunction(historical);
    CreateTableFunctionInfo info(std::move(functions));
    Catalog::GetSystemCatalog(*con.context).CreateTableFunction(*con.context, info);
}

} // namespace tenzza
} // namespace duckdb
