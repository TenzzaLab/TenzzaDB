// SPDX-License-Identifier: Apache-2.0
// Native local Apache Iceberg v1/v2 reader with JSON & Avro OCF manifest parsing,
// partition & bounds pruning, position/equality delete application, zero-bounce direct
// ParquetDirectAdapter / host AsyncIoTransport reading, and StorageSourceFactory plan resolution.
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/iceberg_reader.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/iceberg_manifest_parser.hpp"
#include "storage/local_file_metadata_cache.hpp"
#include "storage/parquet_direct_adapter.hpp"
#include "storage/parquet_vortex_lakehouse.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/vector.hpp"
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
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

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
    const vector<Json> items = Items(array);
    for (size_t i = 0u; i < items.size(); ++i) {
        if (Number(Field(items[i], key)) == id) {
            return items[i];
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
    const size_t slash = path.rfind('/');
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
    std::map<string, LogicalType>::const_iterator found = types.find(kind);
    if (found != types.end()) {
        return found->second;
    }
    if (kind.find("decimal(") == 0) {
        std::istringstream input(kind.substr(8));
        int precision = 0, scale = 0;
        char comma = 0, close = 0;
        Check((input >> precision >> comma >> scale >> close) && comma == ',' && close == ')' &&
              input.peek() == std::char_traits<char>::eof() && precision > 0 && precision <= 38 &&
              scale >= 0 && scale <= precision,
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
    std::map<int64_t, vector<PartitionField> > specs;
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
        return unique_ptr<FunctionData>(copy.release());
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
    binding->root =
        Field(doc, "location") ? Local(Text(Field(doc, "location"))) : Parent(Parent(path));
    auto named = input.named_parameters.find("snapshot_id");
    bool explicit_id = input.inputs.size() == 2 || named != input.named_parameters.end();
    Check(input.inputs.size() != 2 || named == input.named_parameters.end(),
          "duplicate snapshot_id");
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
    const vector<Json> schema_fields = Items(Field(schema, "fields"));
    for (size_t i = 0u; i < schema_fields.size(); ++i) {
        Json field = schema_fields[i];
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
    const vector<Json> spec_list = specs ? Items(specs) : vector<Json>(1u, doc);
    for (size_t i = 0u; i < spec_list.size(); ++i) {
        Json spec = spec_list[i];
        auto &fields = binding->specs[Get(spec, "spec-id", 0)];
        Json parts = Field(spec, specs ? "fields" : "partition-spec");
        if (parts) {
            const vector<Json> part_items = Items(parts);
            for (size_t j = 0u; j < part_items.size(); ++j) {
                Json field = part_items[j];
                PartitionField pf;
                pf.name = Text(Field(field, "name"));
                pf.source = Number(Field(field, "source-id"));
                pf.identity = (Text(Field(field, "transform")) == "identity");
                fields.push_back(pf);
            }
        }
    }
    return unique_ptr<FunctionData>(binding.release());
}

void PushPredicates(ClientContext &, LogicalGet &get, FunctionData *bind_data,
                    vector<unique_ptr<Expression> > &filters) {
    auto &binding = (bind_data ? bind_data : get.bind_data.get())->Cast<Binding>();
    const auto &ids = get.GetColumnIds();
    for (size_t i = 0u; i < filters.size(); ++i) {
        const auto &expr = filters[i];
        if (expr->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
            continue;
        }
        const auto &cmp = expr->Cast<BoundComparisonExpression>();
        const Expression *column = cmp.left.get();
        const Expression *constant = cmp.right.get();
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
            Predicate pred;
            pred.column = ids[ref.column_index].GetPrimaryIndex();
            pred.op = op;
            pred.constant = constant->Cast<BoundConstantExpression>().value;
            binding.predicates.push_back(pred);
        }
    }
    for (auto it = get.table_filters.filters.begin(); it != get.table_filters.filters.end(); ++it) {
        if (it->second->filter_type == TableFilterType::CONSTANT_COMPARISON &&
            it->first < ids.size()) {
            const auto &filter = it->second->Cast<ConstantFilter>();
            Predicate pred;
            pred.column = ids[it->first].GetPrimaryIndex();
            pred.op = filter.comparison_type;
            pred.constant = filter.constant;
            binding.predicates.push_back(pred);
        }
    }
}

Json Metric(Json metrics, int64_t id) {
    if (yyjson_is_arr(metrics)) {
        const vector<Json> items = Items(metrics);
        for (size_t i = 0u; i < items.size(); ++i) {
            if (Number(Field(items[i], "key")) == id) {
                return Field(items[i], "value");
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
            return Value::BIGINT(bytes.size() == 4 ? static_cast<int32_t>(bits)
                                                   : static_cast<int64_t>(bits))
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
    int64_t content;
    int64_t sequence;
    int64_t spec;
    int64_t rows;
    vector<string> partition;
    vector<idx_t> keys;
    std::unordered_set<int64_t> removed;

    File() : content(0), sequence(0), spec(0), rows(0) {}
};

bool SamePartition(const File &left, const File &right) {
    return left.spec == right.spec && left.partition == right.partition;
}

bool Prune(const Binding &binding, Json obj, const vector<PartitionField> &fields, bool manifest,
           bool binary) {
    Json summaries = Field(obj, "partitions");
    for (size_t pi = 0u; pi < binding.predicates.size(); ++pi) {
        const Predicate &pred = binding.predicates[pi];
        if (pred.column >= binding.ids.size() || pred.op == ExpressionType::COMPARE_DISTINCT_FROM ||
            pred.op == ExpressionType::COMPARE_NOT_DISTINCT_FROM || pred.constant.IsNull()) {
            continue;
        }
        const int64_t id = binding.ids[pred.column];
        const LogicalType &type = binding.types[pred.column];
        for (idx_t index = 0; index < fields.size(); ++index) {
            const PartitionField &field = fields[index];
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
    Check(yyjson_is_num(value) || yyjson_is_null(value) || yyjson_is_bool(value),
          "invalid partition");
    std::unique_ptr<char, decltype(&std::free)> encoded(yyjson_val_write(value, 0, nullptr),
                                                        std::free);
    Check(encoded != nullptr, "invalid partition value");
    return string(encoded.get());
}

void PlanFiles(const Binding &binding, vector<File> &data, vector<File> &deletes,
               int64_t *pruned_out, bool record_storage_stats) {
    if (pruned_out) {
        *pruned_out = 0;
    }
    if (!binding.snapshot) {
        return;
    }
    Json list = Field(binding.snapshot, "manifest-list");
    Json manifests = Field(binding.snapshot, "manifests");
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
    const vector<Json> manifest_items = Items(manifests);
    for (size_t mi = 0u; mi < manifest_items.size(); ++mi) {
        Json manifest = manifest_items[mi];
        const string path = Local(
            Text(yyjson_is_str(manifest) ? manifest : Field(manifest, "manifest_path")),
            binding.root);
        const int64_t spec = Get(manifest, "partition_spec_id", 0);
        auto found = binding.specs.find(spec);
        Check(found != binding.specs.end(), "unknown partition spec");
        const auto &fields = found->second;
        const int64_t kind = Get(manifest, "content", 0);
        Check(!Field(manifest, "key_metadata"), "encrypted manifest unsupported");
        if (kind == 0 && Prune(binding, manifest, fields, true, binary)) {
            if (pruned_out) { ++(*pruned_out); }
            if (record_storage_stats) { AddStorageRgPruned(1); }
            continue;
        }
        bool avro = false;
        auto entries = ReadDocument(path, &avro);
        Json root = yyjson_doc_get_root(entries.get());
        const vector<Json> entry_items = Items(yyjson_is_arr(root) ? root : Field(root, "entries"));
        for (size_t ei = 0u; ei < entry_items.size(); ++ei) {
            Json entry = entry_items[ei];
            int64_t status = Number(Field(entry, "status"));
            if (status == 2) {
                continue;
            }
            Check(status == 0 || status == 1, "invalid entry status");
            Json obj = Field(entry, "data_file");
            File file;
            file.spec = spec;
            file.content = Get(obj, "content", 0);
            Check(file.content >= 0 && file.content <= 2 && kind == (file.content ? 1 : 0),
                  "invalid file content");
            Check(Text(Field(obj, "file_format")) == "PARQUET", "only PARQUET format supported");
            Check(!Field(obj, "key_metadata"), "encrypted Parquet unsupported");
            file.path = Local(Text(Field(obj, "file_path")), binding.root);
            Check(live.insert(file.path).second, "duplicate live file");
            file.rows = Number(Field(obj, "record_count"));
            int64_t inherited = Get(manifest, "sequence_number", binding.version == 1 ? 0 : -1);
            file.sequence =
                Get(entry, "sequence_number", status == 1 || inherited == 0 ? inherited : -1);
            Check(file.sequence >= 0 && file.rows >= 0, "invalid sequence number or record count");
            for (size_t fi = 0u; fi < fields.size(); ++fi) {
                file.partition.push_back(
                    PartitionValue(yyjson_obj_get(Field(obj, "partition"), fields[fi].name.c_str())));
            }
            if (file.content == 2) {
                const vector<Json> eq_ids = Items(Field(obj, "equality_ids"));
                for (size_t ki = 0u; ki < eq_ids.size(); ++ki) {
                    auto column = binding.columns.find(Number(eq_ids[ki]));
                    Check(column != binding.columns.end(), "unknown equality field ID");
                    file.keys.push_back(column->second);
                }
                Check(!file.keys.empty(), "missing equality keys");
            }
            if (!file.content && Prune(binding, obj, fields, false, avro)) {
                if (pruned_out) { ++(*pruned_out); }
                if (record_storage_stats) { AddStorageRgPruned(1); }
                continue;
            }
            (file.content ? deletes : data).push_back(std::move(file));
        }
    }
}

// ============================================================================
// Direct Zero-Bounce Parquet Stream (ParquetDirectAdapter + AsyncIoTransport)
// ============================================================================

bool IsExactDirectIcebergColumnMatch(const ParquetDirectAdapter &adapter, uint32_t phys_col,
                                     const LogicalType &expected_type) {
    const ParquetColumnInfo *ci = adapter.GetColumnInfo(phys_col);
    if (!ci || ci->is_nested || ci->max_rep_level > 0u || ci->is_decimal) {
        return false;
    }
    // Verify the Parquet schema element has no DATE/TIME/TIMESTAMP/UUID logical annotation
    // that would distinguish it from a plain INTEGER/BIGINT/VARCHAR.
    std::shared_ptr<const ParquetCachedMetadata> meta = adapter.GetCachedMetadata();
    if (!meta) {
        return false;
    }
    uint32_t leaf_cursor = 0u;
    const duckdb_parquet::SchemaElement *leaf_elem = nullptr;
    for (size_t i = 1u; i < meta->file_meta.schema.size(); ++i) {
        const duckdb_parquet::SchemaElement &el = meta->file_meta.schema[i];
        const bool is_group = (el.__isset.num_children && el.num_children > 0);
        if (is_group) { continue; }
        if (leaf_cursor == phys_col) {
            leaf_elem = &el;
            break;
        }
        ++leaf_cursor;
    }
    if (leaf_elem) {
        if (leaf_elem->__isset.logicalType) {
            const duckdb_parquet::LogicalType &lt = leaf_elem->logicalType;
            if (lt.__isset.DATE || lt.__isset.TIME || lt.__isset.TIMESTAMP || lt.__isset.UUID ||
                lt.__isset.DECIMAL || lt.__isset.JSON || lt.__isset.BSON) {
                return false;
            }
        }
        if (leaf_elem->__isset.converted_type) {
            const duckdb_parquet::ConvertedType::type ct = leaf_elem->converted_type;
            if (ct == duckdb_parquet::ConvertedType::DATE ||
                ct == duckdb_parquet::ConvertedType::TIME_MILLIS ||
                ct == duckdb_parquet::ConvertedType::TIME_MICROS ||
                ct == duckdb_parquet::ConvertedType::TIMESTAMP_MILLIS ||
                ct == duckdb_parquet::ConvertedType::TIMESTAMP_MICROS ||
                ct == duckdb_parquet::ConvertedType::DECIMAL ||
                ct == duckdb_parquet::ConvertedType::JSON ||
                ct == duckdb_parquet::ConvertedType::BSON) {
                return false;
            }
        }
    }

    switch (expected_type.id()) {
    case LogicalTypeId::BOOLEAN:
        return ci->physical_type == ParquetPhysicalType::BOOLEAN;
    case LogicalTypeId::INTEGER:
        return ci->physical_type == ParquetPhysicalType::INT32 && ci->is_signed;
    case LogicalTypeId::BIGINT:
        return ci->physical_type == ParquetPhysicalType::INT64 && ci->is_signed;
    case LogicalTypeId::FLOAT:
        return ci->physical_type == ParquetPhysicalType::FLOAT;
    case LogicalTypeId::DOUBLE:
        return ci->physical_type == ParquetPhysicalType::DOUBLE;
    case LogicalTypeId::VARCHAR:
        return ci->physical_type == ParquetPhysicalType::BYTE_ARRAY &&
               leaf_elem &&
               ((leaf_elem->__isset.logicalType && leaf_elem->logicalType.__isset.STRING) ||
                (leaf_elem->__isset.converted_type &&
                 leaf_elem->converted_type == duckdb_parquet::ConvertedType::UTF8));
    default:
        return false;
    }
}

struct DirectIcebergParquetReader {
    std::shared_ptr<ParquetDirectAdapter> adapter;
    vector<LogicalType> out_types;
    vector<uint32_t> phys_cols;
    bool append_file_row_number;
    uint32_t current_rg;
    uint64_t rg_row_start;
    uint32_t rg_row_count;
    uint32_t rg_cursor;
    bool rg_loaded;

    struct DecodedCol {
        LogicalType type;
        std::vector<uint8_t> valid;
        std::vector<int64_t> i64_vals;
        std::vector<std::string> str_vals;
    };
    std::vector<DecodedCol> decoded;

    DirectIcebergParquetReader()
        : append_file_row_number(false),
          current_rg(0u),
          rg_row_start(0ULL),
          rg_row_count(0u),
          rg_cursor(0u),
          rg_loaded(false) {}

    bool TryInit(const Binding &binding, const File &file) {
        std::shared_ptr<AsyncIoTransport> io = CreateBestAsyncIoTransport(file.path);
        std::string err;
        adapter = ParquetDirectAdapter::Open(file.path, io, &err);
        if (!adapter) {
            return false;
        }
        if (static_cast<int64_t>(adapter->GetTotalRowCount()) != file.rows) {
            return false;
        }

        // Build name -> physical index lookup.
        std::unordered_map<std::string, uint32_t> by_name;
        const uint32_t nc = adapter->GetColumnCount();
        for (uint32_t c = 0u; c < nc; ++c) {
            const ParquetColumnInfo *ci = adapter->GetColumnInfo(c);
            if (ci) {
                by_name[ci->name] = c;
            }
        }

        std::vector<std::pair<std::string, LogicalType> > wanted;
        append_file_row_number = (file.content == 0);
        if (file.content == 1) {
            wanted.push_back(std::make_pair(std::string("file_path"), LogicalType::VARCHAR));
            wanted.push_back(std::make_pair(std::string("pos"), LogicalType::BIGINT));
        } else if (file.content == 2) {
            for (size_t i = 0u; i < file.keys.size(); ++i) {
                const idx_t k = file.keys[i];
                wanted.push_back(std::make_pair(binding.names[k], binding.types[k]));
            }
        } else {
            for (idx_t i = 0u; i < binding.names.size(); ++i) {
                if (binding.names[i] == "file_row_number") {
                    return false;
                }
                wanted.push_back(std::make_pair(binding.names[i], binding.types[i]));
            }
        }

        phys_cols.clear();
        out_types.clear();
        const uint32_t num_rgs = adapter->GetBlockCount();
        for (size_t i = 0u; i < wanted.size(); ++i) {
            std::unordered_map<std::string, uint32_t>::const_iterator it =
                by_name.find(wanted[i].first);
            if (it == by_name.end()) {
                return false;
            }
            const uint32_t pc = it->second;
            if (!adapter->IsColumnEligible(pc, nullptr) ||
                !IsExactDirectIcebergColumnMatch(*adapter, pc, wanted[i].second)) {
                return false;
            }
            const std::shared_ptr<const ParquetCachedMetadata> cached = adapter->GetCachedMetadata();
            if (!cached) {
                return false;
            }
            for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
                TenzzaBlockCodecKind codec = TENZZA_CODEC_NONE;
                if (!adapter->GetColumnBlockCodec(rg, pc, codec, nullptr) ||
                    codec != TENZZA_CODEC_NONE) {
                    return false;
                }
                if (rg >= cached->file_meta.row_groups.size() ||
                    pc >= cached->file_meta.row_groups[rg].columns.size() ||
                    !cached->file_meta.row_groups[rg].columns[pc].__isset.meta_data) {
                    return false;
                }
                const std::vector<duckdb_parquet::Encoding::type> &encs =
                    cached->file_meta.row_groups[rg].columns[pc].meta_data.encodings;
                for (size_t ei = 0u; ei < encs.size(); ++ei) {
                    const duckdb_parquet::Encoding::type enc = encs[ei];
                    if (enc == duckdb_parquet::Encoding::DELTA_LENGTH_BYTE_ARRAY ||
                        enc == duckdb_parquet::Encoding::DELTA_BYTE_ARRAY) {
                        return false;
                    }
                    if (wanted[i].second.id() == LogicalTypeId::BOOLEAN &&
                        enc == duckdb_parquet::Encoding::RLE) {
                        return false;
                    }
                }
            }
            phys_cols.push_back(pc);
            out_types.push_back(wanted[i].second);
        }
        if (append_file_row_number) {
            out_types.push_back(LogicalType::BIGINT);
        }
        return true;
    }

    bool LoadNextRowGroup() {
        const uint32_t num_rgs = adapter->GetBlockCount();
        while (current_rg < num_rgs) {
            StorageBlockStats st;
            if (phys_cols.empty() || !adapter->GetBlockStats(current_rg, phys_cols[0], st)) {
                ++current_rg;
                continue;
            }
            rg_row_start = st.row_start;
            rg_row_count = st.row_count;
            rg_cursor = 0u;
            if (rg_row_count == 0u) {
                ++current_rg;
                continue;
            }

            std::vector<std::pair<uint32_t, uint32_t> > pairs;
            pairs.reserve(phys_cols.size());
            for (size_t i = 0u; i < phys_cols.size(); ++i) {
                pairs.push_back(std::make_pair(current_rg, phys_cols[i]));
            }
            std::vector<std::vector<StorageChunkView> > pinned;
            std::string err;
            if (!adapter->PinCompressedSegmentsBatch(pairs, pinned, &err)) {
                throw InvalidInputException("Iceberg Parquet: %s", err);
            }

            decoded.clear();
            decoded.resize(phys_cols.size());
            for (size_t c = 0u; c < phys_cols.size(); ++c) {
                DecodedCol &dc = decoded[c];
                dc.type = out_types[c];
                const bool is_str = (dc.type.id() == LogicalTypeId::VARCHAR);
                dc.valid.reserve(rg_row_count);
                if (is_str) {
                    dc.str_vals.reserve(rg_row_count);
                } else {
                    dc.i64_vals.reserve(rg_row_count);
                }
                for (size_t p = 0u; p < pinned[c].size(); ++p) {
                    std::vector<int64_t> page_i64;
                    std::vector<std::string> page_str;
                    std::vector<uint8_t> page_valid;
                    if (!DecodeUncompressedParquetPageForTest(
                            pinned[c][p], is_str ? nullptr : &page_i64,
                            is_str ? &page_str : nullptr, &page_valid, &err)) {
                        throw InvalidInputException("Iceberg Parquet: %s", err);
                    }
                    dc.valid.insert(dc.valid.end(), page_valid.begin(), page_valid.end());
                    if (is_str) {
                        dc.str_vals.insert(dc.str_vals.end(), page_str.begin(), page_str.end());
                    } else {
                        dc.i64_vals.insert(dc.i64_vals.end(), page_i64.begin(), page_i64.end());
                    }
                }
                Check(dc.valid.size() == rg_row_count, "record count mismatch");
            }

            SetStorageIoTransport(IoTransportKindToName(adapter->TransportKind()));
            AddStorageCompressedSegsLoaded(static_cast<int64_t>(phys_cols.size()));
            rg_loaded = true;
            return true;
        }
        return false;
    }

    unique_ptr<DataChunk> NextChunk(ClientContext &ctx) {
        for (;;) {
            if (!rg_loaded && !LoadNextRowGroup()) {
                return nullptr;
            }
            if (rg_cursor >= rg_row_count) {
                rg_loaded = false;
                decoded.clear();
                ++current_rg;
                continue;
            }
            const uint32_t take = std::min<uint32_t>(
                static_cast<uint32_t>(STANDARD_VECTOR_SIZE), rg_row_count - rg_cursor);
            unique_ptr<DataChunk> chunk = make_uniq<DataChunk>();
            chunk->Initialize(Allocator::Get(ctx), out_types);
            for (size_t c = 0u; c < decoded.size(); ++c) {
                const DecodedCol &dc = decoded[c];
                Vector &vec = chunk->data[c];
                auto &validity = FlatVector::Validity(vec);
                validity.SetAllValid(take);
                switch (dc.type.id()) {
                case LogicalTypeId::BOOLEAN: {
                    auto *dst = FlatVector::GetData<bool>(vec);
                    for (uint32_t i = 0u; i < take; ++i) {
                        const uint32_t r = rg_cursor + i;
                        if (dc.valid[r] == 0u) { validity.SetInvalid(i); dst[i] = false; }
                        else { dst[i] = (dc.i64_vals[r] != 0); }
                    }
                    break;
                }
                case LogicalTypeId::INTEGER: {
                    auto *dst = FlatVector::GetData<int32_t>(vec);
                    for (uint32_t i = 0u; i < take; ++i) {
                        const uint32_t r = rg_cursor + i;
                        if (dc.valid[r] == 0u) { validity.SetInvalid(i); dst[i] = 0; }
                        else { dst[i] = static_cast<int32_t>(dc.i64_vals[r]); }
                    }
                    break;
                }
                case LogicalTypeId::BIGINT: {
                    auto *dst = FlatVector::GetData<int64_t>(vec);
                    for (uint32_t i = 0u; i < take; ++i) {
                        const uint32_t r = rg_cursor + i;
                        if (dc.valid[r] == 0u) { validity.SetInvalid(i); dst[i] = 0; }
                        else { dst[i] = dc.i64_vals[r]; }
                    }
                    break;
                }
                case LogicalTypeId::FLOAT: {
                    auto *dst = FlatVector::GetData<float>(vec);
                    for (uint32_t i = 0u; i < take; ++i) {
                        const uint32_t r = rg_cursor + i;
                        if (dc.valid[r] == 0u) { validity.SetInvalid(i); dst[i] = 0.0f; }
                        else {
                            const uint32_t bits = static_cast<uint32_t>(dc.i64_vals[r]);
                            std::memcpy(&dst[i], &bits, sizeof(float));
                        }
                    }
                    break;
                }
                case LogicalTypeId::DOUBLE: {
                    auto *dst = FlatVector::GetData<double>(vec);
                    for (uint32_t i = 0u; i < take; ++i) {
                        const uint32_t r = rg_cursor + i;
                        if (dc.valid[r] == 0u) { validity.SetInvalid(i); dst[i] = 0.0; }
                        else {
                            std::memcpy(&dst[i], &dc.i64_vals[r], sizeof(double));
                        }
                    }
                    break;
                }
                case LogicalTypeId::VARCHAR: {
                    auto *dst = FlatVector::GetData<string_t>(vec);
                    for (uint32_t i = 0u; i < take; ++i) {
                        const uint32_t r = rg_cursor + i;
                        if (dc.valid[r] == 0u) { validity.SetInvalid(i); }
                        else {
                            dst[i] = StringVector::AddString(vec, dc.str_vals[r]);
                        }
                    }
                    break;
                }
                default:
                    break;
                }
            }
            if (append_file_row_number) {
                Vector &rvec = chunk->data[decoded.size()];
                auto *dst = FlatVector::GetData<int64_t>(rvec);
                for (uint32_t i = 0u; i < take; ++i) {
                    dst[i] = static_cast<int64_t>(rg_row_start + rg_cursor + i);
                }
            }
            rg_cursor += take;
            chunk->SetCardinality(take);
            return chunk;
        }
    }
};

typedef vector<Value> Key;
struct KeyHash {
    size_t operator()(const Key &key) const {
        size_t hash = 0;
        for (size_t i = 0u; i < key.size(); ++i) {
            hash = hash * 131 + key[i].Hash();
        }
        return hash;
    }
};
struct KeyEqual {
    bool operator()(const Key &left, const Key &right) const {
        return left.size() == right.size() &&
               std::equal(left.begin(), left.end(), right.begin(), Value::NotDistinctFrom);
    }
};
struct Equality {
    vector<idx_t> columns;
    std::unordered_set<Key, KeyHash, KeyEqual> values;
};

struct Stream {
    ClientContext &context;
    std::unique_ptr<DirectIcebergParquetReader> direct;
    std::unique_ptr<LakehouseParquetFile> fallback_source;
    unique_ptr<QueryResult> result;
    vector<idx_t> columns;
    int64_t remaining;

    Stream(ClientContext &ctx, Connection &connection, const Binding &binding, const File &file)
        : context(ctx), remaining(file.rows) {
        std::unique_ptr<DirectIcebergParquetReader> cand(new DirectIcebergParquetReader());
        if (cand->TryInit(binding, file)) {
            direct = std::move(cand);
            for (idx_t i = 0u; i < direct->out_types.size(); ++i) {
                columns.push_back(i);
            }
            SetStorageIoTransport(IoTransportKindToName(direct->adapter->TransportKind()));
            return;
        }

        // Fallback via host-only zero-bounce LakehouseParquetFile (AsyncIoTransport).
        fallback_source.reset(new LakehouseParquetFile(file.path));
        (void)connection.Query("SET tenzza_execution_mode='duckdb'");
        result = connection.SendQuery(
            "SELECT * FROM read_parquet('" + fallback_source->Path() +
            "', hive_partitioning=false" + (file.content ? ")" : ", file_row_number=true)"));
        if (result->HasError()) {
            throw InvalidInputException("Iceberg Parquet: %s", result->GetError());
        }
        if (file.content == 1) {
            columns.push_back(Find("file_path", LogicalType::VARCHAR));
            columns.push_back(Find("pos", LogicalType::BIGINT));
        } else if (file.content == 2) {
            for (size_t i = 0u; i < file.keys.size(); ++i) {
                const idx_t key = file.keys[i];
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
        idx_t index = static_cast<idx_t>(found - result->names.begin());
        Check(result->types[index] == type, "incompatible Parquet type: " + name);
        return index;
    }

    unique_ptr<DataChunk> Next() {
        if (direct) {
            auto chunk = direct->NextChunk(context);
            if (!chunk || !chunk->size()) {
                Check(remaining == 0, "record count mismatch");
                return nullptr;
            }
            remaining -= static_cast<int64_t>(chunk->size());
            Check(remaining >= 0, "record count mismatch");
            return chunk;
        }
        auto chunk = result->Fetch();
        if (result->HasError()) {
            throw InvalidInputException("Iceberg Parquet: %s", result->GetError());
        }
        if (fallback_source && fallback_source->Transport()) {
            SetStorageIoTransport(fallback_source->Transport());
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
    vector<vector<idx_t> > applicable;
    idx_t current;
    unique_ptr<Stream> stream;

    explicit ScanState(ClientContext &context)
        : connection(DatabaseInstance::GetDatabase(context)), current(0) {}
};

void LoadDeletes(ClientContext &context, ScanState &state, const Binding &binding,
                 const vector<File> &deletes) {
    std::map<string, idx_t> paths;
    state.applicable.resize(state.data.size());
    for (idx_t index = 0; index < state.data.size(); ++index) {
        paths.emplace(state.data[index].path, index);
    }
    for (size_t di = 0u; di < deletes.size(); ++di) {
        const File &file = deletes[di];
        if (file.content == 2) {
            bool needed = false;
            for (idx_t index = 0; index < state.data.size(); ++index) {
                const File &data = state.data[index];
                if (file.sequence > data.sequence &&
                    (file.partition.empty() || SamePartition(data, file))) {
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
        Stream reader(context, state.connection, binding, file);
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
                    for (size_t ci = 0u; ci < reader.columns.size(); ++ci) {
                        key.push_back(chunk->GetValue(reader.columns[ci], row));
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
    PlanFiles(binding, state->data, deletes, nullptr, true);
    if (!state->data.empty()) {
        LoadDeletes(context, *state, binding, deletes);
    }
    return unique_ptr<GlobalTableFunctionState>(state.release());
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
            state.stream = make_uniq<Stream>(context, state.connection, binding, file);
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
            if (!file.removed.empty() &&
                file.removed.count(chunk->GetValue(columns.back(), row).GetValue<int64_t>())) {
                continue;
            }
            bool deleted = false;
            for (size_t ai = 0u; ai < state.applicable[state.current].size(); ++ai) {
                const Equality &rule = state.equality[state.applicable[state.current][ai]];
                Key key;
                for (size_t ci = 0u; ci < rule.columns.size(); ++ci) {
                    key.push_back(chunk->GetValue(columns[rule.columns[ci]], row));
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

bool TryResolveIcebergLocalParquetFiles(const FunctionData *bind_data,
                                        IcebergResolvedLocalPlan &out,
                                        std::string *fail_reason) {
    out = IcebergResolvedLocalPlan();
    const Binding *binding = dynamic_cast<const Binding *>(bind_data);
    if (!binding) {
        if (fail_reason) {
            *fail_reason = "bind_data is not an Iceberg Binding";
        }
        return false;
    }
    try {
        vector<File> data;
        vector<File> deletes;
        int64_t pruned = 0;
        PlanFiles(*binding, data, deletes, &pruned, false);

        out.column_names.assign(binding->names.begin(), binding->names.end());
        out.column_types.assign(binding->types.begin(), binding->types.end());
        out.files_pruned = pruned;

        // Determine whether any delete file actually applies to the surviving data files.
        bool active_deletes = false;
        for (size_t di = 0u; di < deletes.size() && !active_deletes; ++di) {
            const File &del = deletes[di];
            for (size_t fi = 0u; fi < data.size(); ++fi) {
                const File &df = data[fi];
                if (del.content == 1) {
                    if (del.sequence >= df.sequence && SamePartition(df, del)) {
                        active_deletes = true;
                        break;
                    }
                } else if (del.content == 2) {
                    if (del.sequence > df.sequence &&
                        (del.partition.empty() || SamePartition(df, del))) {
                        active_deletes = true;
                        break;
                    }
                }
            }
        }
        out.has_deletes = active_deletes;

        out.data_file_paths.reserve(data.size());
        for (size_t i = 0u; i < data.size(); ++i) {
            if (IsRemoteOrUnsupportedParquetPath(data[i].path, fail_reason)) {
                return false;
            }
            out.data_file_paths.push_back(data[i].path);
        }
        return true;
    } catch (const std::exception &ex) {
        if (fail_reason) {
            *fail_reason = std::string("failed to resolve Iceberg local Parquet files: ") + ex.what();
        }
        return false;
    }
}

void RegisterReadIcebergTableFunction(const Connection &con) {
    RegisterLakehouseFileSystem(con);
    TableFunctionSet functions("read_iceberg");
    TableFunction current("read_iceberg", {LogicalType::VARCHAR}, Scan, Bind, Init);
    current.named_parameters["snapshot_id"] = LogicalType::BIGINT;
    current.pushdown_complex_filter = PushPredicates;
    functions.AddFunction(current);
    TableFunction historical("read_iceberg", {LogicalType::VARCHAR, LogicalType::BIGINT}, Scan, Bind,
                             Init);
    historical.pushdown_complex_filter = PushPredicates;
    functions.AddFunction(historical);
    CreateTableFunctionInfo info(std::move(functions));
    Catalog::GetSystemCatalog(*con.context).CreateTableFunction(*con.context, info);
}

} // namespace tenzza
} // namespace duckdb
