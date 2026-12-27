// SPDX-License-Identifier: Apache-2.0
// Native Apple Silicon UMA implementations of:
//   - tenzza_expr_eval_json (full RFC-8259 / DuckDB 1.3.0 JSON path extraction, type, array_length, exists)
//   - tenzza_vector_distance_eval / tenzza_vector_topk_eval (L2, L2_SQ, COSINE_SIM, COSINE_DIST, INNER_PROD)
//   - tenzza_vector_ivfpq_build / tenzza_vector_ivfpq_search / tenzza_vector_ivfpq_destroy (IVF + PQ ADC)
// 100% single-source parity with engine/expr/json_eval.hip and engine/ops/vector/vector_{distance,ivfpq}.hip.
#include "common/semantics/duckdb_semantics.hpp"
#include "expr/json_eval.hpp"
#include "metal_context.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_setop_api.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace m8 {
namespace {

using tenzza::common::semantics::FloatTotalOrderKey;
using tenzza::expr::json::Cursor;
using tenzza::expr::json::JsonPath;
using tenzza::expr::json::JsonPathStep;
using tenzza::expr::json::Sink;

struct ScopedDevBuf {
    void *ptr = nullptr;
    ScopedDevBuf() = default;
    ScopedDevBuf(const ScopedDevBuf &) = delete;
    ScopedDevBuf &operator=(const ScopedDevBuf &) = delete;
    ~ScopedDevBuf() {
        if (ptr) tenzza_device_free(ptr, 0);
    }
    bool alloc(size_t bytes) {
        if (ptr) {
            tenzza_device_free(ptr, 0);
            ptr = nullptr;
        }
        if (bytes == 0u) return true;
        return tenzza_device_alloc(bytes, &ptr, 0) == 0 && ptr != nullptr;
    }
    void *release() { return std::exchange(ptr, nullptr); }
    template <typename T>
    T *as() const {
        return static_cast<T *>(ptr);
    }
};

inline bool bitValid(const uint64_t *bits, uint64_t idx) {
    return !bits || (((bits[idx >> 6u] >> (idx & 63u)) & 1ull) != 0ull);
}

inline void setBit(uint64_t *bits, uint64_t idx) {
    bits[idx >> 6u] |= (1ull << (idx & 63u));
}

inline size_t maskWords(uint64_t rows) {
    return size_t((rows + 63ull) / 64ull);
}

// ============================================================================
// 1. JSON Path Evaluation (matching engine/expr/json_eval.hip verbatim)
// ============================================================================
namespace json_uma {

enum Kind : uint8_t { Missing, Object, Array, String, Unsigned, Signed, Real, Boolean, Null };

struct Match {
    uint64_t start = 0;
    uint64_t length = 0;
    int64_t elements = 0;
    Kind kind = Missing;
};

constexpr uint32_t kMalformed = 1u;
constexpr uint32_t kDepth = 2u;
constexpr uint32_t kOverflow = 4u;
constexpr uint32_t kNull = 16u;

inline const char *label(Kind kind) {
    switch (kind) {
        case Object: return "OBJECT";
        case Array: return "ARRAY";
        case String: return "VARCHAR";
        case Unsigned: return "UBIGINT";
        case Signed: return "BIGINT";
        case Real: return "DOUBLE";
        case Boolean: return "BOOLEAN";
        case Null: return "NULL";
        default: return "";
    }
}

inline void spaces(Cursor &input) {
    while (input.current == ' ' || input.current == '\t' || input.current == '\n' ||
           input.current == '\r') {
        input.take();
    }
}

inline bool literal(Cursor &input, const char *text) {
    while (*text) {
        if (!input.eat(*text++)) return false;
    }
    return true;
}

inline bool digits(Cursor &input) {
    if (!input.digit()) return false;
    do {
        input.take();
    } while (input.digit());
    return true;
}

inline Kind number(Cursor &input, bool &nonCanonicalNum) {
    nonCanonicalNum = false;
    bool negative = input.eat('-');
    if (!input.digit()) return Missing;
    uint64_t magnitude = 0;
    uint32_t sigDigits = 0;
    bool real = false;
    bool overflow = false;
    if (!input.eat('0')) {
        do {
            uint32_t digit = uint32_t(input.take() - '0');
            if (magnitude > (UINT64_MAX - digit) / 10u) {
                real = true;
                overflow = true;
            }
            magnitude = magnitude * 10u + digit;
            ++sigDigits;
        } while (input.digit());
    }
    if (input.eat('.')) {
        if (!input.digit()) return Missing;
        uint32_t fracDigits = 0;
        int lastDigit = 0;
        do {
            lastDigit = input.take();
            ++fracDigits;
            if (sigDigits > 0u || lastDigit != '0') ++sigDigits;
        } while (input.digit());
        if (fracDigits > 1u && lastDigit == '0') nonCanonicalNum = true;
        real = true;
    }
    if (input.eat('e') || input.eat('E')) {
        if (!input.eat('+')) input.eat('-');
        if (!digits(input)) return Missing;
        real = true;
        nonCanonicalNum = true;
    }
    if (real || (negative && magnitude > (1ull << 63))) {
        if (overflow || sigDigits > 15u || (negative && magnitude > (1ull << 63))) {
            nonCanonicalNum = true;
        }
        return Real;
    }
    if (negative && magnitude == 0u) nonCanonicalNum = true;
    return negative ? Signed : Unsigned;
}

inline Kind token(Cursor &input, Sink &sink, bool &nonCanonicalNum) {
    nonCanonicalNum = false;
    switch (input.current) {
        case '{': input.take(); return Object;
        case '[': input.take(); return Array;
        case '"': return tenzza::expr::json::quoted(input, sink) ? String : Missing;
        case 't': return literal(input, "true") ? Boolean : Missing;
        case 'f': return literal(input, "false") ? Boolean : Missing;
        case 'n': return literal(input, "null") ? Null : Missing;
        default: return number(input, nonCanonicalNum);
    }
}

uint32_t scan(Cursor &input, const JsonPath &path, const uint8_t *keys, int op, Match &result) {
    uint64_t objects[16]{};
    uint32_t depth = 0, matched = 0;
    uint64_t index = 0;
    uint64_t captureLen = 0;
    bool active = true, first = true, capturing = false;
    input.load();
    for (;;) {
        spaces(input);
        bool candidate = (depth == 0u);
        if (depth) {
            uint32_t level = depth - 1u;
            bool object = ((objects[level / 64u] >> (level % 64u)) & 1ull) != 0ull;
            if (input.eat(object ? '}' : ']')) {
                --depth;
                if (capturing) {
                    ++captureLen;
                    if (depth == path.count) {
                        result.length = captureLen;
                        capturing = false;
                    }
                } else if (depth == path.count && result.kind != Missing && !result.length &&
                           (result.kind == Array || result.kind == Object)) {
                    result.length = input.pos - result.start;
                }
                if (depth <= matched) active = false;
                if (!depth) break;
                first = false;
                continue;
            }
            if (!first) {
                if (!input.eat(',')) return kMalformed;
                if (capturing) ++captureLen;
                spaces(input);
            }
            const JsonPathStep *step = (active && depth == matched + 1u && matched < path.count)
                                           ? &path.steps[matched]
                                           : nullptr;
            if (object) {
                Sink key{};
                if (capturing) {
                    key.escape_json = true;
                    key.putRaw('"');
                } else if (step && step->kind == tenzza::expr::json::OBJECT_KEY) {
                    key.key = keys ? keys + step->offset : nullptr;
                    key.limit = step->length;
                }
                if (!tenzza::expr::json::quoted(input, key)) return kMalformed;
                if (capturing) {
                    key.putRaw('"');
                    captureLen += key.count;
                }
                candidate = step && step->kind == tenzza::expr::json::OBJECT_KEY && key.equal &&
                            key.count == key.limit;
                spaces(input);
                if (!input.eat(':')) return kMalformed;
                if (capturing) ++captureLen;
                spaces(input);
            } else {
                if (depth == path.count + 1u && result.kind == Array && !result.length) {
                    ++result.elements;
                }
                if (step && step->kind == tenzza::expr::json::ARRAY_INDEX) {
                    candidate = (index++ == step->index);
                }
            }
            if (candidate) {
                ++matched;
                index = 0;
            }
        }
        uint64_t start = input.pos;
        const bool isTarget = candidate && matched == path.count;
        const bool isTextExtract =
            (op == TENZZA_JSON_EXTRACT || op == TENZZA_JSON_EXTRACT_STRING);
        const bool escapeStr =
            ((op == TENZZA_JSON_EXTRACT && (capturing || isTarget)) ||
             (op == TENZZA_JSON_EXTRACT_STRING && capturing)) &&
            input.current == '"';
        Sink sink{};
        if (escapeStr) {
            sink.escape_json = true;
            sink.putRaw('"');
        }
        bool nonCanonicalNum = false;
        Kind kind = token(input, sink, nonCanonicalNum);
        if (kind == Missing) return kMalformed;
        if (isTextExtract && (capturing || isTarget) && nonCanonicalNum) return kDepth;
        if (escapeStr) sink.putRaw('"');
        bool container = (kind == Object || kind == Array);
        if (capturing) {
            captureLen += container ? 1u : (kind == String ? sink.count : (input.pos - start));
        } else if (isTarget) {
            result.kind = kind;
            result.start = start;
            if (container) {
                if (isTextExtract) {
                    capturing = true;
                    captureLen = 1;
                }
            } else if (kind == String && isTextExtract) {
                result.length = sink.count;
            } else {
                result.length = input.pos - start;
            }
            active = false;
        } else if (candidate && !container) {
            active = false;
        }
        if (!container) {
            if (!depth) break;
            first = false;
            continue;
        }
        if (depth == 1024u) return kDepth;
        uint64_t bit = 1ull << (depth % 64u);
        if (kind == Object) objects[depth / 64u] |= bit;
        else objects[depth / 64u] &= ~bit;
        ++depth;
        first = true;
    }
    spaces(input);
    return input.current == -1 ? 0u : kMalformed;
}

bool renderContainer(Cursor &input, uint8_t *output, uint32_t length) {
    uint64_t objects[16]{};
    uint32_t depth = 0;
    bool first = true;
    Sink sink{output, nullptr, length, 0, true, true};
    for (;;) {
        spaces(input);
        if (depth) {
            uint32_t level = depth - 1u;
            bool object = ((objects[level / 64u] >> (level % 64u)) & 1ull) != 0ull;
            if (input.eat(object ? '}' : ']')) {
                sink.putRaw(uint8_t(object ? '}' : ']'));
                --depth;
                if (!depth) return sink.count == length;
                first = false;
                continue;
            }
            if (!first) {
                if (!input.eat(',')) return false;
                sink.putRaw(',');
                spaces(input);
            }
            if (object) {
                sink.putRaw('"');
                if (!tenzza::expr::json::quoted(input, sink)) return false;
                sink.putRaw('"');
                spaces(input);
                if (!input.eat(':')) return false;
                sink.putRaw(':');
                spaces(input);
            }
        }
        if (input.current == '{' || input.current == '[') {
            const bool isObj = (input.take() == '{');
            sink.putRaw(uint8_t(isObj ? '{' : '['));
            if (depth == 1024u) return false;
            uint64_t bit = 1ull << (depth % 64u);
            if (isObj) objects[depth / 64u] |= bit;
            else objects[depth / 64u] &= ~bit;
            ++depth;
            first = true;
            continue;
        }
        if (input.current == '"') {
            sink.putRaw('"');
            if (!tenzza::expr::json::quoted(input, sink)) return false;
            sink.putRaw('"');
        } else {
            while (input.current >= 0 && input.current != ',' && input.current != '}' &&
                   input.current != ']' && input.current != ' ' && input.current != '\t' &&
                   input.current != '\n' && input.current != '\r') {
                sink.putRaw(uint8_t(input.take()));
            }
        }
        if (!depth) return sink.count == length;
        first = false;
    }
}

bool render(const uint8_t *bytes, uint32_t byteLen, const Match &match, int op,
            uint8_t *output, uint32_t length) {
    if (op == TENZZA_JSON_TYPE) {
        const char *text = label(match.kind);
        std::memcpy(output, text, length);
        return true;
    }
    Cursor input{bytes, byteLen};
    input.next = uint32_t(match.start);
    input.load();
    if (op == TENZZA_JSON_EXTRACT_STRING && match.kind == String) {
        Sink sink{output, nullptr, length};
        return tenzza::expr::json::quoted(input, sink) && sink.count == length;
    }
    if (op == TENZZA_JSON_EXTRACT && match.kind == String) {
        Sink sink{output, nullptr, length, 0, true, true};
        sink.putRaw('"');
        if (!tenzza::expr::json::quoted(input, sink)) return false;
        sink.putRaw('"');
        return sink.count == length;
    }
    if ((op == TENZZA_JSON_EXTRACT || op == TENZZA_JSON_EXTRACT_STRING) &&
        (match.kind == Object || match.kind == Array)) {
        return renderContainer(input, output, length);
    }
    for (uint32_t b = 0; b < length; ++b) {
        int value = input.take();
        if (value < 0) return false;
        output[b] = uint8_t(value);
    }
    return true;
}

inline bool validResult(const Match &match, int op) {
    if (op == TENZZA_JSON_EXISTS) return true;
    if (op == TENZZA_JSON_ARRAY_LENGTH) return match.kind == Array;
    return match.kind != Missing && !(match.kind == Null && op == TENZZA_JSON_EXTRACT_STRING);
}

inline void writeScalar(void *data, uint64_t row, const Match &match, int op) {
    if (op == TENZZA_JSON_EXISTS) {
        static_cast<uint8_t *>(data)[row] = (match.kind != Missing) ? 1u : 0u;
    } else {
        static_cast<int64_t *>(data)[row] = match.elements;
    }
}

} // namespace json_uma

// ============================================================================
// 2. Vector Distance, Top-K & IVF-PQ (matching vector_distance.hip & vector_ivfpq.hip)
// ============================================================================
namespace vec_uma {

inline int32_t validateColumn(const TenzzaColumnView *col, uint32_t dim) {
    if (!col || dim == 0u || col->fixed_vec_dim != dim ||
        col->storage_kind != TENZZA_STORAGE_FIXED_VECTOR ||
        col->dtype != TENZZA_DTYPE_FIXED_VECTOR ||
        col->fixed_vec_elem_dtype != TENZZA_DTYPE_F32 ||
        (col->has_nulls && !col->d_valid_bits) || col->d_indexed_row_ids != nullptr ||
        (col->row_count > 0u && !col->d_data)) {
        return TENZZA_SETOP_ERR_INVALID_ARG;
    }
    if (dim > uint32_t(INT_MAX - 127) || col->row_count > uint64_t(INT_MAX - 1) / dim) {
        return TENZZA_SETOP_ERR_UNSUPPORTED_OP;
    }
    return TENZZA_SETOP_OK;
}

inline int32_t validateSearch(const TenzzaVectorSearchSpec *spec) {
    if (!spec || !spec->h_query_vec || spec->top_k == 0u || spec->descending > 1u ||
        spec->metric_kind < TENZZA_VEC_METRIC_L2 || spec->metric_kind > TENZZA_VEC_METRIC_INNER_PROD) {
        return TENZZA_SETOP_ERR_INVALID_ARG;
    }
    return TENZZA_SETOP_OK;
}

inline float evalPairScore(const float *a, const float *b, uint32_t dim, int32_t metric) {
    if (metric == TENZZA_VEC_METRIC_L2 || metric == TENZZA_VEC_METRIC_L2_SQ) {
        float sum = 0.0f;
        for (uint32_t d = 0u; d < dim; ++d) {
            float diff = a[d] - b[d];
            sum += diff * diff;
        }
        return (metric == TENZZA_VEC_METRIC_L2) ? std::sqrt(sum) : sum;
    }
    float dot = 0.0f;
    float na = 0.0f;
    float nb = 0.0f;
    for (uint32_t d = 0u; d < dim; ++d) {
        float x = a[d];
        float y = b[d];
        dot += x * y;
        if (metric != TENZZA_VEC_METRIC_INNER_PROD) {
            na += x * x;
            nb += y * y;
        }
    }
    if (metric == TENZZA_VEC_METRIC_INNER_PROD) return dot;
    const double denom = std::sqrt(double(na) * double(nb));
    const float ratio = (denom == 0.0) ? -1.0f : static_cast<float>(dot / denom);
    const float sim = !(ratio <= 1.0f) ? (ratio > 1.0f ? 1.0f : -1.0f)
                                       : (ratio < -1.0f ? -1.0f : ratio);
    return (metric == TENZZA_VEC_METRIC_COSINE_SIM) ? sim : (1.0f - sim);
}

uint32_t selectTopK(uint32_t count, const float *scores, const uint32_t *ids,
                    const uint64_t *mask, uint32_t limit, bool descending,
                    uint32_t *outIds, float *outScores) {
    if (count == 0u || limit == 0u) return 0u;
    struct Ranked {
        uint64_t key;
        uint32_t pos;
    };
    std::vector<Ranked> items;
    items.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
        if (!bitValid(mask, i)) continue;
        const float score = scores[i];
        const uint32_t ord = std::isnan(score)
                                 ? 0xFFFFFFFFu
                                 : (descending ? ~FloatTotalOrderKey(score)
                                               : FloatTotalOrderKey(score));
        const uint32_t rid = ids ? ids[i] : i;
        items.push_back(Ranked{(uint64_t(ord) << 32u) | uint64_t(rid), i});
    }
    const uint32_t total = uint32_t(std::min<size_t>(items.size(), limit));
    if (total == 0u) return 0u;
    std::partial_sort(items.begin(), items.begin() + total, items.end(),
                      [](const Ranked &a, const Ranked &b) { return a.key < b.key; });
    for (uint32_t i = 0u; i < total; ++i) {
        const uint32_t p = items[i].pos;
        outIds[i] = ids ? ids[p] : p;
        outScores[i] = scores[p];
    }
    return total;
}

inline float squaredDist(const float *a, const float *b, uint32_t width) {
    float sum = 0.0f;
    for (uint32_t c = 0u; c < width; ++c) {
        float diff = a[c] - b[c];
        sum += diff * diff;
    }
    return sum;
}

void fitKMeans(uint32_t count, uint32_t dim, uint32_t groups, uint32_t clusters,
               const float *data, float *centers, uint32_t *labels, uint32_t iterations) {
    const uint32_t width = dim / groups;
    for (uint32_t g = 0u; g < groups; ++g) {
        for (uint32_t c = 0u; c < clusters; ++c) {
            const uint32_t sample = uint32_t(uint64_t(c) * count / clusters);
            const float *src = data + size_t(sample) * dim + size_t(g) * width;
            float *dst = centers + (size_t(g) * clusters + c) * width;
            std::memcpy(dst, src, size_t(width) * sizeof(float));
        }
    }
    std::vector<float> sums(size_t(clusters) * dim, 0.0f);
    std::vector<uint32_t> sizes(size_t(clusters) * groups, 0u);
    auto assignAll = [&](bool accumulate) {
        for (uint32_t r = 0u; r < count; ++r) {
            for (uint32_t g = 0u; g < groups; ++g) {
                const uint32_t base = g * clusters;
                const float *sample = data + size_t(r) * dim + size_t(g) * width;
                uint32_t best = 0u;
                float minimum = std::numeric_limits<float>::infinity();
                for (uint32_t c = 0u; c < clusters; ++c) {
                    const float sc = squaredDist(sample, centers + size_t(base + c) * width, width);
                    if (sc < minimum) {
                        minimum = sc;
                        best = c;
                    }
                }
                labels[size_t(r) * groups + g] = best;
                if (accumulate) {
                    sizes[base + best] += 1u;
                    float *acc = sums.data() + size_t(base + best) * width;
                    for (uint32_t col = 0u; col < width; ++col) acc[col] += sample[col];
                }
            }
        }
    };
    for (uint32_t iter = 0u; iter < iterations; ++iter) {
        std::fill(sums.begin(), sums.end(), 0.0f);
        std::fill(sizes.begin(), sizes.end(), 0u);
        assignAll(true);
        for (uint32_t g = 0u; g < groups; ++g) {
            for (uint32_t c = 0u; c < clusters; ++c) {
                const uint32_t sz = sizes[size_t(g) * clusters + c];
                if (sz > 0u) {
                    const float inv = 1.0f / float(sz);
                    float *dst = centers + (size_t(g) * clusters + c) * width;
                    const float *src = sums.data() + (size_t(g) * clusters + c) * width;
                    for (uint32_t col = 0u; col < width; ++col) dst[col] = src[col] * inv;
                }
            }
        }
    }
    assignAll(false);
}

struct MetalIvfPqIndex {
    int32_t device = 0;
    TenzzaIvfPqParams params{};
    uint32_t count = 0u;
    std::vector<float> centers;      // num_lists * dim
    std::vector<float> book;         // pq_m * pq_ksub * (dim / pq_m)
    std::vector<uint32_t> offsets;   // num_lists + 1
    std::vector<uint32_t> rows;      // count
    std::vector<uint8_t> codes;      // count * pq_m
};

} // namespace vec_uma
} // namespace

// ============================================================================
// Public m8:: entry points (wired from metal_optional.mm C ABI exports)
// ============================================================================

int32_t evalJson(const TenzzaColumnView *srcJsonCol, const TenzzaJsonEvalSpec *spec,
                 TenzzaColumnView *dstOut, int32_t deviceId) {
    if (!dstOut || srcJsonCol == dstOut) return TENZZA_EXPR_ERR_INVALID_ARG;
    *dstOut = {};
    if (!srcJsonCol || !spec || (spec->path_len && !spec->h_path_utf8) ||
        srcJsonCol->dtype != TENZZA_DTYPE_VARCHAR) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (spec->flags || spec->op_kind < TENZZA_JSON_EXTRACT || spec->op_kind > TENZZA_JSON_EXISTS ||
        (srcJsonCol->d_indexed_row_ids &&
         srcJsonCol->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (deviceId != 0) return TENZZA_EXPR_ERR_INVALID_ARG;

    try {
        JsonPath path{};
        std::vector<uint8_t> keys;
        if (!tenzza::expr::json::compilePath(*spec, path, keys)) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
        if (hasPendingWork() && !flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        TenzzaColumnView resolved = *srcJsonCol;
        std::shared_ptr<const VarcharEntry> vpin;
        if (srcJsonCol->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            srcJsonCol->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            vpin = pinVarchar(*srcJsonCol);
            if (!vpin) return TENZZA_EXPR_ERR_INVALID_ARG;
            fillVarcharView(*vpin, resolved);
            resolved.d_indexed_row_ids = srcJsonCol->d_indexed_row_ids;
            resolved.row_count = srcJsonCol->row_count;
        } else if (srcJsonCol->storage_kind != TENZZA_STORAGE_FLAT &&
                   srcJsonCol->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }

        const bool isDict = (resolved.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT);
        const uint64_t rows = resolved.row_count;
        const int op = spec->op_kind;
        const bool isText = (op <= TENZZA_JSON_TYPE);
        const uint64_t count = isDict ? uint64_t(resolved.dict_cardinality) : rows;

        if (rows > 0u) {
            if (isDict && (!resolved.d_dict_codes || (count > 0u && !resolved.d_offs))) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            if (!isDict && !resolved.d_offs) return TENZZA_EXPR_ERR_INVALID_ARG;
        }

        TenzzaColumnView result{};
        result.dtype = isText ? TENZZA_DTYPE_VARCHAR
                              : (op == TENZZA_JSON_EXISTS ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_I64);
        result.storage_kind = TENZZA_STORAGE_FLAT;
        result.row_count = rows;
        if (rows == 0u) {
            *dstOut = result;
            return TENZZA_EXPR_OK;
        }
        if (rows > SIZE_MAX / sizeof(json_uma::Match) || (isText && count >= uint64_t(INT32_MAX))) {
            return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
        }

        const size_t rowMaskBytes = maskWords(rows) * sizeof(uint64_t);
        const size_t dictMaskBytes = maskWords(count) * sizeof(uint64_t);
        const size_t scalarSize = (op == TENZZA_JSON_EXISTS) ? sizeof(uint8_t) : sizeof(int64_t);

        ScopedDevBuf rowValid, dictValid, codes, lengths, offsets, data;
        if (!rowValid.alloc(rowMaskBytes)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        std::memset(rowValid.ptr, 0, rowMaskBytes);
        if (isDict) {
            if (!dictValid.alloc(dictMaskBytes) || !codes.alloc(size_t(rows) * sizeof(uint32_t))) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            if (dictMaskBytes) std::memset(dictValid.ptr, 0, dictMaskBytes);
            std::memset(codes.ptr, 0xFF, size_t(rows) * sizeof(uint32_t));
        }
        if (isText) {
            if (!lengths.alloc(size_t(count + 1u) * sizeof(uint32_t)) ||
                !offsets.alloc(size_t(count + 1u) * sizeof(uint32_t))) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            std::memset(lengths.ptr, 0, size_t(count + 1u) * sizeof(uint32_t));
            std::memset(offsets.ptr, 0, size_t(count + 1u) * sizeof(uint32_t));
        } else {
            if (!data.alloc(size_t(rows) * scalarSize)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            std::memset(data.ptr, 0, size_t(rows) * scalarSize);
        }

        uint32_t flags = 0u;
        std::vector<uint8_t> used(isDict ? size_t(count) : 0u, 0u);
        if (isDict) {
            auto *outCodes = codes.as<uint32_t>();
            for (uint64_t r = 0u; r < rows; ++r) {
                uint64_t srcRow = r;
                if (resolved.d_indexed_row_ids) {
                    int32_t mapped = resolved.d_indexed_row_ids[r];
                    if (mapped < 0) continue;
                    srcRow = uint64_t(mapped);
                }
                if (!bitValid(resolved.d_valid_bits, srcRow)) continue;
                uint32_t code = resolved.d_dict_codes[srcRow];
                if (code == UINT32_MAX) continue;
                if (code >= count) {
                    flags |= json_uma::kMalformed;
                    continue;
                }
                if (!bitValid(resolved.d_dict_valid_bits, code)) continue;
                outCodes[r] = code;
                used[code] = 1u;
            }
        }

        std::vector<json_uma::Match> matches((isDict || isText) ? size_t(count) : 0u);
        uint64_t totalBytes = 0ull;
        auto *outValid = isDict ? dictValid.as<uint64_t>() : rowValid.as<uint64_t>();
        auto *outLens = isText ? lengths.as<uint32_t>() : nullptr;
        const auto *inBytes = static_cast<const uint8_t *>(resolved.d_data);
        const uint8_t *keyBytes = keys.empty() ? nullptr : keys.data();

        for (uint64_t i = 0u; i < count; ++i) {
            if (isDict && !used[i]) continue;
            if (!isDict && !bitValid(resolved.d_valid_bits, i)) {
                flags |= json_uma::kNull;
                continue;
            }
            const uint64_t begin = resolved.d_offs[i];
            const uint64_t end =
                resolved.d_lens ? (begin + resolved.d_lens[i]) : uint64_t(resolved.d_offs[i + 1u]);
            if (end < begin || end > resolved.byte_count || (end > begin && !inBytes)) {
                flags |= json_uma::kMalformed;
                continue;
            }
            Cursor cur{end > begin ? (inBytes + begin) : nullptr, uint32_t(end - begin)};
            json_uma::Match match{};
            const uint32_t err = json_uma::scan(cur, path, keyBytes, op, match);
            if (err != 0u) {
                flags |= err;
                continue;
            }
            if (!json_uma::validResult(match, op)) {
                flags |= json_uma::kNull;
                continue;
            }
            setBit(outValid, i);
            if (isText) {
                if (op == TENZZA_JSON_TYPE) {
                    match.length = std::strlen(json_uma::label(match.kind));
                }
                if (match.length > UINT32_MAX) {
                    flags |= json_uma::kOverflow;
                    continue;
                }
                outLens[i] = uint32_t(match.length);
                totalBytes += match.length;
                matches[i] = match;
            } else if (isDict) {
                matches[i] = match;
            } else {
                json_uma::writeScalar(data.ptr, i, match, op);
            }
        }

        if (isDict) {
            auto *outCodes = codes.as<uint32_t>();
            auto *rValid = rowValid.as<uint64_t>();
            const auto *dValid = dictValid.as<uint64_t>();
            for (uint64_t r = 0u; r < rows; ++r) {
                uint32_t code = outCodes[r];
                if (code == UINT32_MAX || !bitValid(dValid, code)) {
                    outCodes[r] = UINT32_MAX;
                    flags |= json_uma::kNull;
                    continue;
                }
                setBit(rValid, r);
                if (!isText) json_uma::writeScalar(data.ptr, r, matches[code], op);
            }
        }

        if (flags & json_uma::kMalformed) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (flags & json_uma::kDepth) return TENZZA_EXPR_ERR_UNSUPPORTED;
        if ((flags & json_uma::kOverflow) || totalBytes > UINT32_MAX) {
            return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
        }

        if (isText) {
            auto *outOffs = offsets.as<uint32_t>();
            uint32_t cursor = 0u;
            for (uint64_t i = 0u; i < count; ++i) {
                outOffs[i] = cursor;
                cursor += outLens[i];
            }
            outOffs[count] = cursor;
            if (!data.alloc(size_t(totalBytes))) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            auto *outBytes = data.as<uint8_t>();
            for (uint64_t i = 0u; i < count; ++i) {
                if (outLens[i] == 0u) continue;
                const uint64_t begin = resolved.d_offs[i];
                const uint64_t end = resolved.d_lens ? (begin + resolved.d_lens[i])
                                                     : uint64_t(resolved.d_offs[i + 1u]);
                if (!json_uma::render(inBytes + begin, uint32_t(end - begin), matches[i], op,
                                      outBytes + outOffs[i], outLens[i])) {
                    return TENZZA_EXPR_ERR_INVALID_ARG;
                }
            }
            result.byte_count = totalBytes;
            result.d_lens = static_cast<uint32_t *>(lengths.release());
            result.d_offs = static_cast<uint32_t *>(offsets.release());
            if (isDict) {
                result.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
                result.dict_cardinality = uint32_t(count);
                result.d_dict_codes = static_cast<uint32_t *>(codes.release());
                result.d_dict_valid_bits = static_cast<uint64_t *>(dictValid.release());
            }
        }
        if (flags & json_uma::kNull) {
            result.d_valid_bits = static_cast<uint64_t *>(rowValid.release());
            result.has_nulls = 1u;
        }
        result.d_data = data.release();
        *dstOut = result;
        return TENZZA_EXPR_OK;
    } catch (...) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
}

int32_t vectorDistanceEval(const TenzzaColumnView *left, const TenzzaColumnView *right,
                           const TenzzaVectorSearchSpec *spec, TenzzaColumnView *output,
                           int32_t device) {
    if (device != 0) return TENZZA_SETOP_ERR_INVALID_ARG;
    if (!output || output == left || output == right || !spec || (!right && !spec->h_query_vec) ||
        spec->descending > 1u || spec->metric_kind < TENZZA_VEC_METRIC_L2 ||
        spec->metric_kind > TENZZA_VEC_METRIC_INNER_PROD) {
        return TENZZA_SETOP_ERR_INVALID_ARG;
    }
    if (int32_t rc = vec_uma::validateColumn(left, spec->vector_dim); rc != TENZZA_SETOP_OK) {
        return rc;
    }
    if (right) {
        if (int32_t rc = vec_uma::validateColumn(right, spec->vector_dim); rc != TENZZA_SETOP_OK) {
            return rc;
        }
        if (left->row_count != right->row_count) return TENZZA_SETOP_ERR_INVALID_ARG;
    }
    if (hasPendingWork() && !flush()) return TENZZA_SETOP_ERR_KERNEL_LAUNCH;

    try {
        const uint64_t count = left->row_count;
        const uint32_t dim = spec->vector_dim;
        const uint64_t *leftBits = left->d_valid_bits;
        const uint64_t *rightBits = right ? right->d_valid_bits : nullptr;
        const uint64_t *filter = spec->d_filter_bits_or_null;
        const bool masked = (leftBits != nullptr || rightBits != nullptr || filter != nullptr);

        ScopedDevBuf scoresBuf, maskBuf;
        if (count > 0u) {
            if (!scoresBuf.alloc(size_t(count) * sizeof(float))) {
                return TENZZA_SETOP_ERR_DEVICE_ALLOC;
            }
            if (masked) {
                const size_t mb = maskWords(count) * sizeof(uint64_t);
                if (!maskBuf.alloc(mb)) return TENZZA_SETOP_ERR_DEVICE_ALLOC;
                std::memset(maskBuf.ptr, 0, mb);
            }
            auto *scores = scoresBuf.as<float>();
            auto *outMask = masked ? maskBuf.as<uint64_t>() : nullptr;
            const auto *first = static_cast<const float *>(left->d_data);
            const auto *second = right ? static_cast<const float *>(right->d_data) : spec->h_query_vec;
            const float invalidScore = spec->descending ? -std::numeric_limits<float>::infinity()
                                                        : std::numeric_limits<float>::infinity();
            for (uint64_t r = 0u; r < count; ++r) {
                if (!bitValid(leftBits, r) || !bitValid(rightBits, r) || !bitValid(filter, r)) {
                    scores[r] = invalidScore;
                    continue;
                }
                if (outMask) setBit(outMask, r);
                const float *lhs = first + size_t(r) * dim;
                const float *rhs = right ? (second + size_t(r) * dim) : second;
                scores[r] = vec_uma::evalPairScore(lhs, rhs, dim, spec->metric_kind);
            }
        }

        TenzzaColumnView view{};
        view.row_count = count;
        view.dtype = TENZZA_DTYPE_F32;
        view.storage_kind = TENZZA_STORAGE_FLAT;
        view.d_data = scoresBuf.release();
        view.d_valid_bits = static_cast<uint64_t *>(maskBuf.release());
        view.has_nulls = (view.d_valid_bits != nullptr) ? 1u : 0u;
        *output = view;
        return TENZZA_SETOP_OK;
    } catch (...) {
        return TENZZA_SETOP_ERR_DEVICE_ALLOC;
    }
}

int32_t vectorTopkEval(const TenzzaColumnView *column, const TenzzaVectorSearchSpec *spec,
                       uint32_t *ids, float *scores, uint64_t *count, int32_t device) {
    if (count) *count = 0u;
    if (device != 0 || !count || !ids || !scores) return TENZZA_SETOP_ERR_INVALID_ARG;
    if (int32_t rc = vec_uma::validateSearch(spec); rc != TENZZA_SETOP_OK) return rc;
    if (int32_t rc = vec_uma::validateColumn(column, spec->vector_dim); rc != TENZZA_SETOP_OK) {
        return rc;
    }
    if (hasPendingWork() && !flush()) return TENZZA_SETOP_ERR_KERNEL_LAUNCH;

    try {
        const uint32_t n = uint32_t(column->row_count);
        if (n == 0u) return TENZZA_SETOP_OK;
        const uint32_t dim = spec->vector_dim;
        const auto *first = static_cast<const float *>(column->d_data);
        const float *query = spec->h_query_vec;
        const uint64_t *leftBits = column->d_valid_bits;
        const uint64_t *filter = spec->d_filter_bits_or_null;
        const bool masked = (leftBits != nullptr || filter != nullptr);

        std::vector<float> allScores(n, 0.0f);
        std::vector<uint64_t> mask(masked ? maskWords(n) : 0u, 0ull);
        const float invalidScore = spec->descending ? -std::numeric_limits<float>::infinity()
                                                    : std::numeric_limits<float>::infinity();
        for (uint32_t r = 0u; r < n; ++r) {
            if (!bitValid(leftBits, r) || !bitValid(filter, r)) {
                allScores[r] = invalidScore;
                continue;
            }
            if (masked) setBit(mask.data(), r);
            allScores[r] = vec_uma::evalPairScore(first + size_t(r) * dim, query, dim,
                                                  spec->metric_kind);
        }
        *count = vec_uma::selectTopK(n, allScores.data(), nullptr, masked ? mask.data() : nullptr,
                                     spec->top_k, spec->descending != 0u, ids, scores);
        return TENZZA_SETOP_OK;
    } catch (...) {
        return TENZZA_SETOP_ERR_DEVICE_ALLOC;
    }
}

int32_t vectorIvfPqBuild(const TenzzaColumnView *column, const TenzzaIvfPqParams *params,
                         TenzzaIvfPqHandle *output, int32_t device) {
    if (output) *output = nullptr;
    if (device != 0 || !output || !params || params->pq_m == 0u || params->pq_ksub != 256u ||
        params->num_lists == 0u || params->nprobe > params->num_lists ||
        params->vector_dim % params->pq_m != 0u) {
        return TENZZA_SETOP_ERR_INVALID_ARG;
    }
    const uint32_t dim = params->vector_dim;
    if (int32_t rc = vec_uma::validateColumn(column, dim); rc != TENZZA_SETOP_OK) return rc;
    if (column->row_count < params->num_lists || dim > uint32_t(INT_MAX) / params->pq_ksub) {
        return TENZZA_SETOP_ERR_INVALID_ARG;
    }
    if (hasPendingWork() && !flush()) return TENZZA_SETOP_ERR_KERNEL_LAUNCH;

    try {
        const uint32_t count = uint32_t(column->row_count);
        const auto *src = static_cast<const float *>(column->d_data);
        std::vector<float> data;
        std::vector<uint32_t> ids;
        ids.reserve(count);
        for (uint32_t r = 0u; r < count; ++r) {
            if (!bitValid(column->d_valid_bits, r)) continue;
            const float *vec = src + size_t(r) * dim;
            for (uint32_t d = 0u; d < dim; ++d) {
                if (!std::isfinite(vec[d])) return TENZZA_SETOP_ERR_INVALID_ARG;
            }
            ids.push_back(r);
        }
        const uint32_t alive = uint32_t(ids.size());
        if (alive < params->num_lists) return TENZZA_SETOP_ERR_INVALID_ARG;
        data.resize(size_t(alive) * dim);
        for (uint32_t i = 0u; i < alive; ++i) {
            std::memcpy(data.data() + size_t(i) * dim, src + size_t(ids[i]) * dim,
                        size_t(dim) * sizeof(float));
        }

        auto index = std::make_unique<vec_uma::MetalIvfPqIndex>();
        index->device = device;
        index->params = *params;
        index->count = alive;
        const uint32_t lists = params->num_lists;
        const uint32_t groups = params->pq_m;
        const uint32_t ksub = params->pq_ksub;
        const uint32_t iterations = params->kmeans_iters ? params->kmeans_iters : 10u;

        index->centers.resize(size_t(lists) * dim, 0.0f);
        index->book.resize(size_t(ksub) * dim, 0.0f);
        index->offsets.assign(size_t(lists) + 1u, 0u);
        index->rows.resize(alive, 0u);
        index->codes.resize(size_t(alive) * groups, 0u);

        std::vector<uint32_t> coarseLabels(alive, 0u);
        vec_uma::fitKMeans(alive, dim, 1u, lists, data.data(), index->centers.data(),
                           coarseLabels.data(), iterations);

        std::vector<uint32_t> listSizes(lists, 0u);
        for (uint32_t r = 0u; r < alive; ++r) {
            const uint32_t list = coarseLabels[r];
            listSizes[list] += 1u;
            float *rowPtr = data.data() + size_t(r) * dim;
            const float *cPtr = index->centers.data() + size_t(list) * dim;
            for (uint32_t d = 0u; d < dim; ++d) rowPtr[d] -= cPtr[d];
        }
        uint32_t off = 0u;
        for (uint32_t l = 0u; l < lists; ++l) {
            index->offsets[l] = off;
            off += listSizes[l];
        }
        index->offsets[lists] = off;

        std::vector<uint32_t> order(alive);
        std::vector<uint32_t> cursors(index->offsets.begin(), index->offsets.begin() + lists);
        for (uint32_t r = 0u; r < alive; ++r) {
            order[cursors[coarseLabels[r]]++] = r;
        }

        std::vector<uint32_t> pqLabels(size_t(alive) * groups, 0u);
        vec_uma::fitKMeans(alive, dim, groups, ksub, data.data(), index->book.data(),
                           pqLabels.data(), iterations);

        for (uint32_t pos = 0u; pos < alive; ++pos) {
            const uint32_t srcIdx = order[pos];
            index->rows[pos] = ids[srcIdx];
            for (uint32_t g = 0u; g < groups; ++g) {
                index->codes[size_t(pos) * groups + g] =
                    static_cast<uint8_t>(pqLabels[size_t(srcIdx) * groups + g]);
            }
        }
        *output = index.release();
        return TENZZA_SETOP_OK;
    } catch (...) {
        return TENZZA_SETOP_ERR_DEVICE_ALLOC;
    }
}

int32_t vectorIvfPqSearch(TenzzaIvfPqHandle handle, const TenzzaVectorSearchSpec *spec,
                          uint32_t probes, uint32_t *ids, float *scores, uint64_t *count,
                          int32_t device) {
    if (count) *count = 0u;
    const auto *index = static_cast<const vec_uma::MetalIvfPqIndex *>(handle);
    if (!index || index->device != device || device != 0 || !ids || !scores || !count) {
        return TENZZA_SETOP_ERR_INVALID_ARG;
    }
    if (int32_t rc = vec_uma::validateSearch(spec); rc != TENZZA_SETOP_OK) return rc;
    if (probes == 0u) probes = index->params.nprobe;
    if (probes == 0u || probes > index->params.num_lists ||
        spec->vector_dim != index->params.vector_dim) {
        return TENZZA_SETOP_ERR_INVALID_ARG;
    }
    if (hasPendingWork() && !flush()) return TENZZA_SETOP_ERR_KERNEL_LAUNCH;

    try {
        const uint32_t dim = index->params.vector_dim;
        const uint32_t groups = index->params.pq_m;
        const uint32_t ksub = index->params.pq_ksub;
        const uint32_t width = dim / groups;
        const uint32_t entries = groups * ksub;
        const bool cosine = (spec->metric_kind == TENZZA_VEC_METRIC_COSINE_SIM ||
                             spec->metric_kind == TENZZA_VEC_METRIC_COSINE_DIST);
        const bool euclidean = (spec->metric_kind <= TENZZA_VEC_METRIC_L2_SQ);

        double queryNorm = 0.0;
        for (uint32_t d = 0u; d < dim; ++d) {
            const double val = spec->h_query_vec[d];
            if (!std::isfinite(val)) return TENZZA_SETOP_ERR_INVALID_ARG;
            queryNorm += val * val;
        }

        TenzzaColumnView centersView{};
        centersView.dtype = TENZZA_DTYPE_FIXED_VECTOR;
        centersView.storage_kind = TENZZA_STORAGE_FIXED_VECTOR;
        centersView.row_count = index->params.num_lists;
        centersView.fixed_vec_dim = dim;
        centersView.fixed_vec_elem_dtype = TENZZA_DTYPE_F32;
        centersView.d_data = const_cast<float *>(index->centers.data());

        TenzzaVectorSearchSpec probeSpec = *spec;
        probeSpec.top_k = probes;
        probeSpec.d_filter_bits_or_null = nullptr;
        std::vector<uint32_t> probeLists(probes, 0u);
        std::vector<float> probeScores(probes, 0.0f);
        uint64_t returned = 0u;
        int32_t prc = vectorTopkEval(&centersView, &probeSpec, probeLists.data(),
                                     probeScores.data(), &returned, device);
        if (prc != TENZZA_SETOP_OK) return prc;
        if (returned != probes) return TENZZA_SETOP_ERR_INVALID_ARG;

        uint32_t capacity = 0u;
        for (uint32_t list : probeLists) {
            capacity += (index->offsets[list + 1u] - index->offsets[list]);
        }
        if (capacity == 0u) return TENZZA_SETOP_OK;

        std::vector<uint32_t> candRows;
        std::vector<float> candScores;
        candRows.reserve(capacity);
        candScores.reserve(capacity);
        std::vector<float> lut(entries, 0.0f);
        std::vector<float> normLut(cosine ? entries : 0u, 0.0f);

        for (uint32_t list : probeLists) {
            const uint32_t first = index->offsets[list];
            const uint32_t length = index->offsets[list + 1u] - first;
            if (length == 0u) continue;
            const float *center = index->centers.data() + size_t(list) * dim;
            for (uint32_t pos = 0u; pos < entries; ++pos) {
                const uint32_t g = pos / ksub;
                const uint32_t baseCol = g * width;
                const float *bookPtr = index->book.data() + size_t(pos) * width;
                float sum = 0.0f;
                float nrm = 0.0f;
                for (uint32_t col = 0u; col < width; ++col) {
                    const float val = center[baseCol + col] + bookPtr[col];
                    const float target = spec->h_query_vec[baseCol + col];
                    const float diff = val - target;
                    sum += euclidean ? (diff * diff) : (val * target);
                    nrm += val * val;
                }
                lut[pos] = sum;
                if (cosine) normLut[pos] = nrm;
            }
            for (uint32_t i = 0u; i < length; ++i) {
                const uint32_t origRow = index->rows[first + i];
                if (!bitValid(spec->d_filter_bits_or_null, origRow)) continue;
                const uint8_t *codeRow = index->codes.data() + size_t(first + i) * groups;
                float sc = 0.0f;
                float rn = 0.0f;
                for (uint32_t g = 0u; g < groups; ++g) {
                    const uint32_t idx = g * ksub + uint32_t(codeRow[g]);
                    sc += lut[idx];
                    if (cosine) rn += normLut[idx];
                }
                if (spec->metric_kind == TENZZA_VEC_METRIC_L2) {
                    sc = std::sqrt(sc);
                } else if (cosine) {
                    const double denom = std::sqrt(queryNorm * double(rn));
                    const float ratio = (denom == 0.0) ? -1.0f : static_cast<float>(sc / denom);
                    const float sim = !(ratio <= 1.0f) ? (ratio > 1.0f ? 1.0f : -1.0f)
                                                       : (ratio < -1.0f ? -1.0f : ratio);
                    sc = (spec->metric_kind == TENZZA_VEC_METRIC_COSINE_SIM) ? sim : (1.0f - sim);
                }
                candRows.push_back(origRow);
                candScores.push_back(sc);
            }
        }
        *count = vec_uma::selectTopK(uint32_t(candRows.size()), candScores.data(), candRows.data(),
                                     nullptr, spec->top_k, spec->descending != 0u, ids, scores);
        return TENZZA_SETOP_OK;
    } catch (...) {
        return TENZZA_SETOP_ERR_DEVICE_ALLOC;
    }
}

void vectorIvfPqDestroy(TenzzaIvfPqHandle handle) {
    delete static_cast<vec_uma::MetalIvfPqIndex *>(handle);
}

} // namespace m8
