#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;

namespace {

constexpr int TAG_OBJECT = 1;
constexpr int TAG_ARRAY = 2;
constexpr int TAG_SCALAR = 4;
constexpr int TYPE_NULL = 1;
constexpr int TYPE_BOOL = 2;
constexpr int TYPE_INT = 4;
constexpr int TYPE_FLOAT = 8;
constexpr int TYPE_STRING = 16;

struct PathData {
    int tags = 0;
    std::unique_ptr<py::list> entries;
    std::vector<int64_t> object_rows;

    py::list& ensure_entries() {
        if (!entries) entries = std::make_unique<py::list>();
        return *entries;
    }
};

struct ScalarData {
    int type_mask = 0;
    std::vector<int64_t> null_rows;
    std::vector<int64_t> bool_rows;
    std::vector<uint8_t> bool_values;
    std::vector<int64_t> int_rows;
    std::vector<int64_t> int_values;
    std::vector<int64_t> float_rows;
    std::vector<double> float_values;
    std::vector<int64_t> string_rows;
    std::vector<std::string> string_values;
    std::vector<int64_t> string_starts;
    std::vector<int32_t> string_lengths;
    std::vector<uint8_t> string_bytes;
    std::vector<int32_t> string_codes;
    std::vector<std::string> string_categories;
    std::unordered_map<std::string, int32_t> string_code_map;
};

struct PathNode {
    std::string path;
    PathData values;
    ScalarData scalars;
    std::vector<std::pair<std::string, std::unique_ptr<PathNode>>> children;
    std::unordered_map<std::string, PathNode*> child_index;

    PathNode& child(std::string_view key) {
        std::string key_string(key);
        auto existing = child_index.find(key_string);
        if (existing != child_index.end()) {
            return *existing->second;
        }
        std::string full_path;
        if (path.empty()) {
            full_path.assign(key.data(), key.size());
        } else {
            full_path.reserve(path.size() + 1 + key.size());
            full_path.append(path);
            full_path.push_back('.');
            full_path.append(key.data(), key.size());
        }
        auto node = std::make_unique<PathNode>();
        node->path = std::move(full_path);
        PathNode* node_ptr = node.get();
        children.emplace_back(std::move(key_string), std::move(node));
        child_index.emplace(children.back().first, node_ptr);
        return *children.back().second;
    }
};

class Parser {
public:
    Parser(const std::string& text,
           int64_t row_id,
           PathNode& root,
           bool emit_scalar_entries,
           bool emit_string_bytes,
           bool emit_string_encode,
           bool emit_string_values,
           const std::unordered_set<std::string>* target_paths = nullptr,
           const std::unordered_set<std::string>* target_prefixes = nullptr)
        : s_(text), row_id_(row_id), root_(root),
          emit_scalar_entries_(emit_scalar_entries),
          emit_string_bytes_(emit_string_bytes),
          emit_string_encode_(emit_string_encode),
          emit_string_values_(emit_string_values),
          target_paths_(target_paths), target_prefixes_(target_prefixes) {}

    void parse_root() {
        skip_ws();
        if (peek() == '{') {
            parse_object(root_);
        }
    }

private:
    const std::string& s_;
    size_t pos_ = 0;
    int64_t row_id_;
    PathNode& root_;
    bool emit_scalar_entries_;
    bool emit_string_bytes_;
    bool emit_string_encode_;
    bool emit_string_values_;
    const std::unordered_set<std::string>* target_paths_;
    const std::unordered_set<std::string>* target_prefixes_;

    static std::string uppercase_path(std::string_view path) {
        std::string upper(path);
        std::transform(upper.begin(), upper.end(), upper.begin(), [](unsigned char c) {
            return static_cast<char>(std::toupper(c));
        });
        return upper;
    }

    char peek() const {
        return pos_ < s_.size() ? s_[pos_] : '\0';
    }

    char get() {
        return pos_ < s_.size() ? s_[pos_++] : '\0';
    }

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    void expect(char c) {
        skip_ws();
        if (get() != c) {
            throw std::runtime_error("invalid JSON");
        }
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < s_.size()) {
            char c = get();
            if (c == '"') {
                break;
            }
            if (c == '\\') {
                char e = get();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        // Keep non-ASCII escape decoding conservative for the
                        // first native init path. The fallback Python parser
                        // remains available for strict unicode reconstruction.
                        out += "\\u";
                        for (int i = 0; i < 4 && pos_ < s_.size(); ++i) {
                            out.push_back(get());
                        }
                        break;
                    default:
                        out.push_back(e);
                        break;
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

    std::string_view parse_key(std::string& escaped) {
        skip_ws();
        if (get() != '"') {
            throw std::runtime_error("invalid JSON key");
        }
        const size_t start = pos_;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') {
                return std::string_view(s_.data() + start, pos_ - start - 1);
            }
            if (c == '\\') {
                pos_ = start - 1;
                escaped = parse_string();
                return escaped;
            }
        }
        throw std::runtime_error("unterminated JSON key");
    }

    void parse_number_native(bool* is_float_out, int64_t* int_out, double* double_out) {
        size_t start = pos_;
        if (peek() == '-') ++pos_;
        while (std::isdigit(static_cast<unsigned char>(peek()))) ++pos_;
        bool is_float = false;
        if (peek() == '.') {
            is_float = true;
            ++pos_;
            while (std::isdigit(static_cast<unsigned char>(peek()))) ++pos_;
        }
        if (peek() == 'e' || peek() == 'E') {
            is_float = true;
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            while (std::isdigit(static_cast<unsigned char>(peek()))) ++pos_;
        }
        const char* begin = s_.data() + start;
        const char* end = s_.data() + pos_;
        if (is_float) {
            char* parsed_end = nullptr;
            errno = 0;
            double v = std::strtod(begin, &parsed_end);
            if (parsed_end != end || errno == ERANGE) {
                throw std::runtime_error("invalid JSON number");
            }
            if (is_float_out) *is_float_out = true;
            if (double_out) *double_out = v;
            return;
        }
        int64_t v = 0;
        auto result = std::from_chars(begin, end, v);
        if (result.ec != std::errc() || result.ptr != end) {
            throw std::runtime_error("invalid JSON integer");
        }
        if (is_float_out) *is_float_out = false;
        if (int_out) *int_out = v;
    }

    py::object parse_number() {
        bool is_float = false;
        int64_t int_value = 0;
        double double_value = 0.0;
        parse_number_native(&is_float, &int_value, &double_value);
        if (is_float) {
            return py::float_(double_value);
        }
        return py::int_(int_value);
    }

    bool consume_literal(const char* lit) {
        size_t i = 0;
        while (lit[i] != '\0') {
            if (pos_ + i >= s_.size() || s_[pos_ + i] != lit[i]) return false;
            ++i;
        }
        pos_ += i;
        return true;
    }

    py::object parse_value_as_object() {
        skip_ws();
        char c = peek();
        if (c == '"') return py::str(parse_string());
        if (c == '{') return parse_object_to_dict();
        if (c == '[') return parse_array_to_list();
        if (c == 't') {
            if (!consume_literal("true")) throw std::runtime_error("invalid true");
            return py::bool_(true);
        }
        if (c == 'f') {
            if (!consume_literal("false")) throw std::runtime_error("invalid false");
            return py::bool_(false);
        }
        if (c == 'n') {
            if (!consume_literal("null")) throw std::runtime_error("invalid null");
            return py::none();
        }
        return parse_number();
    }

    py::dict parse_object_to_dict() {
        py::dict d;
        expect('{');
        skip_ws();
        if (peek() == '}') {
            get();
            return d;
        }
        while (pos_ < s_.size()) {
            std::string key = parse_string();
            expect(':');
            d[py::str(key)] = parse_value_as_object();
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("invalid object");
            skip_ws();
        }
        return d;
    }

    py::list parse_array_to_list() {
        py::list arr;
        expect('[');
        skip_ws();
        if (peek() == ']') {
            get();
            return arr;
        }
        while (pos_ < s_.size()) {
            arr.append(parse_value_as_object());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("invalid array");
            skip_ws();
        }
        return arr;
    }

    void skip_value() {
        skip_ws();
        const char c = peek();
        if (c == '"') {
            parse_string();
            return;
        }
        if (c == '{') {
            expect('{');
            skip_ws();
            if (peek() == '}') {
                get();
                return;
            }
            while (pos_ < s_.size()) {
                std::string escaped_key;
                parse_key(escaped_key);
                expect(':');
                skip_value();
                skip_ws();
                const char separator = get();
                if (separator == '}') return;
                if (separator != ',') throw std::runtime_error("invalid object separator");
            }
            throw std::runtime_error("unterminated object");
        }
        if (c == '[') {
            expect('[');
            skip_ws();
            if (peek() == ']') {
                get();
                return;
            }
            while (pos_ < s_.size()) {
                skip_value();
                skip_ws();
                const char separator = get();
                if (separator == ']') return;
                if (separator != ',') throw std::runtime_error("invalid array separator");
            }
            throw std::runtime_error("unterminated array");
        }
        if (c == 't') {
            if (!consume_literal("true")) throw std::runtime_error("invalid true");
            return;
        }
        if (c == 'f') {
            if (!consume_literal("false")) throw std::runtime_error("invalid false");
            return;
        }
        if (c == 'n') {
            if (!consume_literal("null")) throw std::runtime_error("invalid null");
            return;
        }
        parse_number_native(nullptr, nullptr, nullptr);
    }

    void add_entry(PathNode& node, int tag, const char* marker, py::object value) {
        auto& pd = node.values;
        pd.tags |= tag;
        pd.ensure_entries().append(py::make_tuple(row_id_, py::make_tuple(marker, value)));
    }

    void add_null_scalar(PathNode& node) {
        auto& sd = node.scalars;
        sd.type_mask |= TYPE_NULL;
        sd.null_rows.push_back(row_id_);
        node.values.tags |= TAG_SCALAR;
        if (emit_scalar_entries_) add_entry(node, TAG_SCALAR, "SCALAR", py::none());
    }

    void add_bool_scalar(PathNode& node, bool value) {
        auto& sd = node.scalars;
        sd.type_mask |= TYPE_BOOL;
        sd.bool_rows.push_back(row_id_);
        sd.bool_values.push_back(value ? 1 : 0);
        node.values.tags |= TAG_SCALAR;
        if (emit_scalar_entries_) add_entry(node, TAG_SCALAR, "SCALAR", py::bool_(value));
    }

    void add_int_scalar(PathNode& node, int64_t value) {
        auto& sd = node.scalars;
        sd.type_mask |= TYPE_INT;
        sd.int_rows.push_back(row_id_);
        sd.int_values.push_back(value);
        node.values.tags |= TAG_SCALAR;
        if (emit_scalar_entries_) add_entry(node, TAG_SCALAR, "SCALAR", py::int_(value));
    }

    void add_float_scalar(PathNode& node, double value) {
        auto& sd = node.scalars;
        sd.type_mask |= TYPE_FLOAT;
        sd.float_rows.push_back(row_id_);
        sd.float_values.push_back(value);
        node.values.tags |= TAG_SCALAR;
        if (emit_scalar_entries_) add_entry(node, TAG_SCALAR, "SCALAR", py::float_(value));
    }

    void add_string_scalar(PathNode& node, const std::string& value) {
        auto& sd = node.scalars;
        sd.type_mask |= TYPE_STRING;
        sd.string_rows.push_back(row_id_);
        if (emit_string_values_) {
            sd.string_values.push_back(value);
        }
        if (emit_string_encode_) {
            auto it = sd.string_code_map.find(value);
            int32_t code = 0;
            if (it == sd.string_code_map.end()) {
                code = static_cast<int32_t>(sd.string_categories.size());
                sd.string_code_map.emplace(value, code);
                sd.string_categories.push_back(value);
            } else {
                code = it->second;
            }
            sd.string_codes.push_back(code);
        }
        if (emit_string_bytes_) {
            sd.string_starts.push_back(static_cast<int64_t>(sd.string_bytes.size()));
            sd.string_lengths.push_back(static_cast<int32_t>(value.size()));
            sd.string_bytes.insert(sd.string_bytes.end(), value.begin(), value.end());
        }
        node.values.tags |= TAG_SCALAR;
        if (emit_scalar_entries_) add_entry(node, TAG_SCALAR, "SCALAR", py::str(value));
    }

    void parse_object(PathNode& parent) {
        expect('{');
        skip_ws();
        if (peek() == '}') {
            get();
            return;
        }
        while (pos_ < s_.size()) {
            std::string escaped_key;
            std::string_view key = parse_key(escaped_key);
            expect(':');
            if (target_paths_ && !target_paths_->empty()) {
                std::string path = parent.path.empty()
                    ? std::string(key)
                    : parent.path + "." + std::string(key);
                const std::string upper = uppercase_path(path);
                if (target_paths_->find(upper) != target_paths_->end()) {
                    parse_value_for_path(parent.child(key));
                } else if (target_prefixes_ &&
                           target_prefixes_->find(upper) != target_prefixes_->end()) {
                    skip_ws();
                    if (peek() == '{') {
                        parse_object(parent.child(key));
                    } else {
                        skip_value();
                    }
                } else {
                    skip_value();
                }
            } else {
                parse_value_for_path(parent.child(key));
            }
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("invalid object separator");
            skip_ws();
        }
    }

    void parse_value_for_path(PathNode& node) {
        skip_ws();
        char c = peek();
        if (c == '{') {
            auto& pd = node.values;
            pd.tags |= TAG_OBJECT;
            pd.object_rows.push_back(row_id_);
            parse_object(node);
            return;
        }
        if (c == '[') {
            py::gil_scoped_acquire acquire;
            add_entry(node, TAG_ARRAY, "ARRAY", parse_array_to_list());
            return;
        }
        if (c == '"') {
            add_string_scalar(node, parse_string());
            return;
        }
        if (c == 't') {
            if (!consume_literal("true")) throw std::runtime_error("invalid true");
            add_bool_scalar(node, true);
            return;
        }
        if (c == 'f') {
            if (!consume_literal("false")) throw std::runtime_error("invalid false");
            add_bool_scalar(node, false);
            return;
        }
        if (c == 'n') {
            if (!consume_literal("null")) throw std::runtime_error("invalid null");
            add_null_scalar(node);
            return;
        }
        bool is_float = false;
        int64_t int_value = 0;
        double double_value = 0.0;
        parse_number_native(&is_float, &int_value, &double_value);
        if (is_float) {
            add_float_scalar(node, double_value);
        } else {
            add_int_scalar(node, int_value);
        }
    }
};

template <typename T>
py::array_t<T> move_to_array(std::vector<T>& values) {
    // Transfer the parser buffer to NumPy instead of retaining the native tree
    // and a second full-sized copy until parse_jsonl() returns.
    auto* owner = new std::vector<T>(std::move(values));
    py::capsule lifetime(owner, [](void* ptr) {
        delete reinterpret_cast<std::vector<T>*>(ptr);
    });
    return py::array_t<T>(
        {static_cast<py::ssize_t>(owner->size())},
        {static_cast<py::ssize_t>(sizeof(T))},
        owner->data(),
        lifetime);
}

void collect_path_nodes(PathNode& parent, std::vector<PathNode*>& out) {
    for (auto& item : parent.children) {
        PathNode* node = item.second.get();
        if (node->values.tags != 0) {
            out.push_back(node);
        }
        collect_path_nodes(*node, out);
    }
}

template <typename T>
void append_values(std::vector<T>& dst, std::vector<T>& src) {
    dst.insert(dst.end(), std::make_move_iterator(src.begin()), std::make_move_iterator(src.end()));
}

void append_rows(std::vector<int64_t>& dst, const std::vector<int64_t>& src, int64_t row_offset) {
    dst.reserve(dst.size() + src.size());
    for (int64_t row : src) dst.push_back(row + row_offset);
}

void merge_node_data(PathNode& dst, PathNode& src, int64_t row_offset) {
    PathData& dst_values = dst.values;
    PathData& src_values = src.values;
    dst_values.tags |= src_values.tags;
    append_rows(dst_values.object_rows, src_values.object_rows, row_offset);
    if (src_values.entries) {
        py::list& dst_entries = dst_values.ensure_entries();
        for (py::handle item : *src_values.entries) {
            py::tuple entry = py::reinterpret_borrow<py::tuple>(item);
            const int64_t row = py::cast<int64_t>(entry[0]);
            dst_entries.append(py::make_tuple(row + row_offset, entry[1]));
        }
    }

    ScalarData& d = dst.scalars;
    ScalarData& s = src.scalars;
    d.type_mask |= s.type_mask;
    append_rows(d.null_rows, s.null_rows, row_offset);
    append_rows(d.bool_rows, s.bool_rows, row_offset);
    append_values(d.bool_values, s.bool_values);
    append_rows(d.int_rows, s.int_rows, row_offset);
    append_values(d.int_values, s.int_values);
    append_rows(d.float_rows, s.float_rows, row_offset);
    append_values(d.float_values, s.float_values);
    append_rows(d.string_rows, s.string_rows, row_offset);
    append_values(d.string_values, s.string_values);

    const int64_t byte_offset = static_cast<int64_t>(d.string_bytes.size());
    d.string_starts.reserve(d.string_starts.size() + s.string_starts.size());
    for (int64_t start : s.string_starts) d.string_starts.push_back(start + byte_offset);
    append_values(d.string_lengths, s.string_lengths);
    append_values(d.string_bytes, s.string_bytes);
}

void merge_path_tree(PathNode& dst, PathNode& src, int64_t row_offset) {
    for (auto& item : src.children) {
        PathNode& src_child = *item.second;
        PathNode& dst_child = dst.child(item.first);
        merge_node_data(dst_child, src_child, row_offset);
        merge_path_tree(dst_child, src_child, row_offset);
    }
}

struct ShardResult {
    PathNode root;
    int64_t row_count = 0;
    std::exception_ptr error;
};

void parse_file_shard(const std::string& path, std::streamoff start, std::streamoff end,
                      bool emit_string_bytes, bool emit_string_values,
                      const std::unordered_set<std::string>* target_paths,
                      const std::unordered_set<std::string>* target_prefixes,
                      ShardResult& result) {
    try {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open JSONL shard: " + path);
        if (start > 0) {
            in.seekg(start - 1);
            char previous = '\0';
            in.get(previous);
            if (previous != '\n') {
                std::string partial;
                std::getline(in, partial);
            }
        } else {
            in.seekg(0);
        }

        std::string line;
        while (in) {
            const std::streamoff line_start = static_cast<std::streamoff>(in.tellg());
            if (line_start < 0 || line_start >= end) break;
            if (!std::getline(in, line)) break;
            if (line.empty()) continue;
            try {
                Parser parser(line, result.row_count, result.root, false,
                              emit_string_bytes, false, emit_string_values,
                              target_paths, target_prefixes);
                parser.parse_root();
            } catch (const std::exception&) {
                // Preserve logical row positions for malformed records.
            }
            ++result.row_count;
        }
    } catch (...) {
        result.error = std::current_exception();
    }
}

py::tuple parse_jsonl(const std::string& path, int64_t max_rows, bool emit_scalar_entries,
                      bool emit_string_bytes, bool emit_string_encode,
                      bool emit_string_values, int num_threads,
                      int64_t byte_start, int64_t byte_end,
                      const std::vector<std::string>& materialized_paths) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open JSONL file: " + path);
    }

    int64_t row_count = 0;
    PathNode root;
    std::unordered_set<std::string> target_paths;
    std::unordered_set<std::string> target_prefixes;
    for (const std::string& raw_path : materialized_paths) {
        std::string path = raw_path;
        std::transform(path.begin(), path.end(), path.begin(), [](unsigned char c) {
            return static_cast<char>(std::toupper(c));
        });
        if (path.empty()) continue;
        target_paths.insert(path);
        size_t dot = path.find('.');
        while (dot != std::string::npos) {
            target_prefixes.insert(path.substr(0, dot));
            dot = path.find('.', dot + 1);
        }
    }
    const auto* target_paths_ptr = target_paths.empty() ? nullptr : &target_paths;
    const auto* target_prefixes_ptr = target_paths.empty() ? nullptr : &target_prefixes;
    const bool byte_range = byte_start > 0 || byte_end > 0;
    const bool parallel = (num_threads > 1 || byte_range) && max_rows <= 0 &&
                          !emit_scalar_entries && !emit_string_encode;
    if (parallel) {
        in.seekg(0, std::ios::end);
        const std::streamoff file_size = static_cast<std::streamoff>(in.tellg());
        in.close();
        const std::streamoff range_start = std::min<std::streamoff>(
            std::max<int64_t>(0, byte_start), file_size);
        const std::streamoff range_end = byte_end > 0
            ? std::min<std::streamoff>(byte_end, file_size)
            : file_size;
        const std::streamoff range_size = std::max<std::streamoff>(
            0, range_end - range_start);
        if (range_size <= 0) {
            num_threads = 1;
        } else if (range_size < static_cast<std::streamoff>(num_threads)) {
            num_threads = static_cast<int>(range_size);
        }
        std::vector<ShardResult> shards(static_cast<size_t>(num_threads));
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(num_threads));
        {
            py::gil_scoped_release release;
            for (int i = 0; i < num_threads; ++i) {
                const std::streamoff start = range_start + range_size * i / num_threads;
                const std::streamoff end = range_start + range_size * (i + 1) / num_threads;
                workers.emplace_back(parse_file_shard, std::cref(path), start, end,
                                     emit_string_bytes, emit_string_values,
                                     target_paths_ptr, target_prefixes_ptr,
                                     std::ref(shards[static_cast<size_t>(i)]));
            }
            for (auto& worker : workers) worker.join();
        }
        int64_t row_offset = 0;
        for (ShardResult& shard : shards) {
            if (shard.error) std::rethrow_exception(shard.error);
            merge_path_tree(root, shard.root, row_offset);
            row_offset += shard.row_count;
            // Moved-from vectors retain their capacity. Destroy each shard as
            // soon as it is merged so parallel parsing does not keep a second
            // dataset-sized allocation alive through result conversion.
            shard.root = PathNode{};
        }
        row_count = row_offset;
    } else {
        std::string line;
        while (std::getline(in, line)) {
            if (max_rows > 0 && row_count >= max_rows) break;
            if (line.empty()) continue;
            try {
                Parser parser(line, row_count, root, emit_scalar_entries,
                              emit_string_bytes, emit_string_encode, emit_string_values,
                              target_paths_ptr, target_prefixes_ptr);
                parser.parse_root();
            } catch (const std::exception&) {
                // Match the Python init behavior: malformed rows are skipped, but
                // still counted because their logical row position exists.
            }
            ++row_count;
        }
    }

    py::set keys;
    py::dict path_values;
    py::dict path_tags;
    py::dict scalar_buffers;
    std::vector<PathNode*> nodes;
    collect_path_nodes(root, nodes);
    for (PathNode* node : nodes) {
        PathData& values = node->values;
        if ((values.tags & TAG_OBJECT) && (values.tags & (TAG_ARRAY | TAG_SCALAR))) {
            for (int64_t row : values.object_rows) {
                values.ensure_entries().append(
                    py::make_tuple(row, py::make_tuple("OBJECT", py::dict())));
            }
        }
        py::str key(node->path);
        keys.add(key);
        path_values[key] = values.entries ? *values.entries : py::list();
        path_tags[key] = values.tags;
    }
    for (PathNode* node : nodes) {
        ScalarData& sd = node->scalars;
        if (sd.type_mask == 0 && (!byte_range || node->values.object_rows.empty())) continue;
        py::dict meta;
        meta["type_mask"] = sd.type_mask;
        meta["object_rows"] = move_to_array(node->values.object_rows);
        const int non_null_types = sd.type_mask & ~TYPE_NULL;
        const int path_tags_for_value = node->values.tags;
        const bool mixed_with_container =
            (path_tags_for_value & TAG_SCALAR) &&
            (path_tags_for_value & (TAG_OBJECT | TAG_ARRAY));
        if (emit_string_values) {
            py::list values;
            for (const std::string& value : sd.string_values) {
                values.append(py::str(value));
            }
            meta["string_values"] = std::move(values);
            std::vector<std::string>().swap(sd.string_values);
        } else if ((non_null_types != TYPE_STRING || mixed_with_container) && emit_string_bytes) {
            py::list values;
            for (size_t i = 0; i < sd.string_starts.size(); ++i) {
                const auto start = static_cast<size_t>(sd.string_starts[i]);
                const auto length = static_cast<size_t>(sd.string_lengths[i]);
                const char* data = reinterpret_cast<const char*>(sd.string_bytes.data() + start);
                values.append(py::str(data, length));
            }
            meta["string_values"] = std::move(values);
        }
        meta["null_rows"] = move_to_array(sd.null_rows);
        meta["bool_rows"] = move_to_array(sd.bool_rows);
        meta["bool_values"] = move_to_array(sd.bool_values);
        meta["int_rows"] = move_to_array(sd.int_rows);
        meta["int_values"] = move_to_array(sd.int_values);
        meta["float_rows"] = move_to_array(sd.float_rows);
        meta["float_values"] = move_to_array(sd.float_values);
        meta["string_rows"] = move_to_array(sd.string_rows);
        if (emit_string_bytes) {
            meta["string_starts"] = move_to_array(sd.string_starts);
            meta["string_lengths"] = move_to_array(sd.string_lengths);
            meta["string_bytes"] = move_to_array(sd.string_bytes);
        }
        if (emit_string_encode) {
            meta["string_codes"] = move_to_array(sd.string_codes);
            py::list categories;
            for (const std::string& value : sd.string_categories) {
                categories.append(py::str(value));
            }
            meta["string_categories"] = std::move(categories);
            std::vector<std::string>().swap(sd.string_categories);
            std::unordered_map<std::string, int32_t>().swap(sd.string_code_map);
        }
        scalar_buffers[py::str(node->path)] = meta;
    }
    return py::make_tuple(row_count, keys, path_values, path_tags, scalar_buffers);
}

}  // namespace

PYBIND11_MODULE(json_init_ext, m) {
    m.doc() = "Native JSONL full-init parser for TenSDA";
    m.def("parse_jsonl", &parse_jsonl, py::arg("path"), py::arg("max_rows") = 0,
          py::arg("emit_scalar_entries") = true, py::arg("emit_string_bytes") = false,
          py::arg("emit_string_encode") = true, py::arg("emit_string_values") = true,
          py::arg("num_threads") = 1, py::arg("byte_start") = 0,
          py::arg("byte_end") = 0,
          py::arg("materialized_paths") = std::vector<std::string>());
}
