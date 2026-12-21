#include "runtime/gpu_compat.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/prim_compat.hpp"
#include "expr/json_eval.hpp"
#include "string/string_extended_ops_common.hpp"

namespace tenzza::expr::json {
namespace {

namespace ext = tenzza::string::ext;
using ext::ExtStrInputDev;
using ext::ExtStrRowRawOrFsst;
using ext::ScopedDeviceBuf;
using ext::HipFail;
using tenzza::runtime::prim::BitmaskRowValid;

enum Kind : uint8_t { Missing, Object, Array, String, Unsigned, Signed, Real, Boolean, Null };
struct Match {
    uint64_t start = 0;
    uint64_t length = 0;
    int64_t elements = 0;
    Kind kind = Missing;
};

__device__ const char *label(Kind kind) {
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

__device__ void spaces(Cursor &input) {
    while (input.current == ' ' || input.current == '\t' || input.current == '\n' || input.current == '\r')
        input.take();
}

__device__ bool literal(Cursor &input, const char *text) {
    while (*text) if (!input.eat(*text++)) return false;
    return true;
}

__device__ bool digits(Cursor &input) {
    if (!input.digit()) return false;
    do { input.take(); } while (input.digit());
    return true;
}

__device__ Kind number(Cursor &input, bool &non_canonical_num) {
    non_canonical_num = false;
    bool negative = input.eat('-');
    if (!input.digit()) return Missing;
    uint64_t magnitude = 0;
    uint32_t sig_digits = 0;
    bool real = false;
    bool overflow = false;
    if (!input.eat('0')) {
        do {
            uint32_t digit = uint32_t(input.take() - '0');
            if (magnitude > (UINT64_MAX - digit) / 10) {
                real = true;
                overflow = true;
            }
            magnitude = magnitude * 10 + digit;
            ++sig_digits;
        } while (input.digit());
    }
    if (input.eat('.')) {
        if (!input.digit()) return Missing;
        uint32_t frac_digits = 0;
        int last_digit = 0;
        do {
            last_digit = input.take();
            ++frac_digits;
            if (sig_digits > 0 || last_digit != '0') ++sig_digits;
        } while (input.digit());
        if (frac_digits > 1 && last_digit == '0') non_canonical_num = true;
        real = true;
    }
    if (input.eat('e') || input.eat('E')) {
        if (!input.eat('+')) input.eat('-');
        if (!digits(input)) return Missing;
        real = true;
        non_canonical_num = true;
    }
    if (real || (negative && magnitude > (1ULL << 63))) {
        if (overflow || sig_digits > 15 || (negative && magnitude > (1ULL << 63))) {
            non_canonical_num = true;
        }
        return Real;
    }
    if (negative && magnitude == 0) non_canonical_num = true;
    return negative ? Signed : Unsigned;
}

__device__ Kind token(Cursor &input, Sink &sink, bool &non_canonical_num) {
    non_canonical_num = false;
    switch (input.current) {
        case '{': input.take(); return Object;
        case '[': input.take(); return Array;
        case '"': return quoted(input, sink) ? String : Missing;
        case 't': return literal(input, "true") ? Boolean : Missing;
        case 'f': return literal(input, "false") ? Boolean : Missing;
        case 'n': return literal(input, "null") ? Null : Missing;
        default: return number(input, non_canonical_num);
    }
}

constexpr uint32_t kMalformed = 1, kDepth = 2, kOverflow = 4, kCancelled = 8, kNull = 16;

__device__ uint32_t scan(Cursor &input, const JsonPath &path, const uint8_t *keys,
                         int op, Match &result) {
    uint64_t objects[16]{};
    uint32_t depth = 0, matched = 0;
    uint64_t index = 0;
    uint64_t capture_len = 0;
    bool active = true, first = true, capturing = false;
    input.load();
    for (;;) {
        spaces(input);
        bool candidate = depth == 0;
        if (depth) {
            uint32_t level = depth - 1;
            bool object = (objects[level / 64] >> (level % 64)) & 1ULL;
            if (input.eat(object ? '}' : ']')) {
                --depth;
                if (capturing) {
                    ++capture_len;
                    if (depth == path.count) {
                        result.length = capture_len;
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
                if (capturing) ++capture_len;
                spaces(input);
            }
            const JsonPathStep *step = active && depth == matched + 1 && matched < path.count
                                           ? &path.steps[matched] : nullptr;
            if (object) {
                Sink key{};
                if (capturing) {
                    key.escape_json = true;
                    key.putRaw('"');
                } else if (step && step->kind == OBJECT_KEY) {
                    key.key = keys ? keys + step->offset : nullptr;
                    key.limit = step->length;
                }
                if (!quoted(input, key)) return kMalformed;
                if (capturing) {
                    key.putRaw('"');
                    capture_len += key.count;
                }
                candidate = step && step->kind == OBJECT_KEY && key.equal && key.count == key.limit;
                spaces(input);
                if (!input.eat(':')) return kMalformed;
                if (capturing) ++capture_len;
                spaces(input);
            } else {
                if (depth == path.count + 1 && result.kind == Array && !result.length) ++result.elements;
                if (step && step->kind == ARRAY_INDEX) candidate = index++ == step->index;
            }
            if (candidate) {
                ++matched;
                index = 0;
            }
        }
        uint64_t start = input.pos;
        const bool is_target = candidate && matched == path.count;
        const bool is_text_extract =
            (op == TENZZA_JSON_EXTRACT || op == TENZZA_JSON_EXTRACT_STRING);
        const bool escape_str =
            ((op == TENZZA_JSON_EXTRACT && (capturing || is_target)) ||
             (op == TENZZA_JSON_EXTRACT_STRING && capturing)) &&
            input.current == '"';
        Sink sink{};
        if (escape_str) {
            sink.escape_json = true;
            sink.putRaw('"');
        }
        bool non_canonical_num = false;
        Kind kind = token(input, sink, non_canonical_num);
        if (kind == Missing) return kMalformed;
        if (is_text_extract && (capturing || is_target) && non_canonical_num) {
            return kDepth;
        }
        if (escape_str) sink.putRaw('"');
        bool container = kind == Object || kind == Array;
        if (capturing) {
            capture_len += container ? 1 : (kind == String ? sink.count : (input.pos - start));
        } else if (is_target) {
            result.kind = kind;
            result.start = start;
            if (container) {
                if (is_text_extract) {
                    capturing = true;
                    capture_len = 1;
                }
            } else if (kind == String && is_text_extract) {
                result.length = sink.count;
            } else {
                result.length = input.pos - start;
            }
            active = false;
        } else if (candidate && !container) active = false;
        if (!container) {
            if (!depth) break;
            first = false;
            continue;
        }
        if (depth == 1024) return kDepth;
        uint64_t bit = 1ULL << (depth % 64);
        if (kind == Object) objects[depth / 64] |= bit;
        else objects[depth / 64] &= ~bit;
        ++depth;
        first = true;
    }
    spaces(input);
    return input.current == -1 ? 0u : kMalformed;
}

__device__ Cursor reader(const ExtStrRowRawOrFsst &row) {
    return Cursor{row.ptr, row.len, row.fsst_syms, row.fsst_slens};
}

__device__ bool renderContainer(Cursor &input, uint8_t *output, uint32_t length) {
    uint64_t objects[16]{};
    uint32_t depth = 0;
    bool first = true;
    Sink sink{output, nullptr, length, 0, true, true};
    for (;;) {
        spaces(input);
        if (depth) {
            uint32_t level = depth - 1;
            bool object = (objects[level / 64] >> (level % 64)) & 1ULL;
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
                if (!quoted(input, sink)) return false;
                sink.putRaw('"');
                spaces(input);
                if (!input.eat(':')) return false;
                sink.putRaw(':');
                spaces(input);
            }
        }
        if (input.current == '{' || input.current == '[') {
            const bool is_obj = input.take() == '{';
            sink.putRaw(uint8_t(is_obj ? '{' : '['));
            if (depth == 1024) return false;
            uint64_t bit = 1ULL << (depth % 64);
            if (is_obj) objects[depth / 64] |= bit;
            else objects[depth / 64] &= ~bit;
            ++depth;
            first = true;
            continue;
        }
        if (input.current == '"') {
            sink.putRaw('"');
            if (!quoted(input, sink)) return false;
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

__device__ bool render(const ExtStrRowRawOrFsst &row, const Match &match, int op,
                       uint8_t *output, uint32_t length) {
    if (op == TENZZA_JSON_TYPE) {
        const char *text = label(match.kind);
        for (uint32_t byte = 0; byte < length; ++byte) output[byte] = uint8_t(text[byte]);
        return true;
    }
    Cursor input = reader(row);
    if (!row.is_fsst) input.next = uint32_t(match.start);
    input.load();
    if (row.is_fsst) while (input.pos < match.start) if (input.take() < 0) return false;
    if (op == TENZZA_JSON_EXTRACT_STRING && match.kind == String) {
        Sink sink{output, nullptr, length};
        return quoted(input, sink) && sink.count == length;
    }
    if (op == TENZZA_JSON_EXTRACT && match.kind == String) {
        Sink sink{output, nullptr, length, 0, true, true};
        sink.putRaw('"');
        if (!quoted(input, sink)) return false;
        sink.putRaw('"');
        return sink.count == length;
    }
    if ((op == TENZZA_JSON_EXTRACT || op == TENZZA_JSON_EXTRACT_STRING) &&
        (match.kind == Object || match.kind == Array)) {
        return renderContainer(input, output, length);
    }
    for (uint32_t byte = 0; byte < length; ++byte) {
        int value = input.take();
        if (value < 0) return false;
        output[byte] = uint8_t(value);
    }
    return true;
}

struct Status {
    unsigned long long bytes;
    uint32_t flags;
};

__device__ void setBit(uint64_t *bits, uint64_t index) {
    atomicOr(reinterpret_cast<uint32_t *>(bits) + (index >> 5), 1u << (index & 31));
}

__device__ bool cancelled(uint64_t iter, const volatile uint32_t *abortFlag, Status *status) {
    if (iter > 0u && (iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(abortFlag)) {
        atomicOr(&status->flags, kCancelled);
        return true;
    }
    return false;
}

__global__ void mapCodes(ExtStrInputDev input, uint32_t *codes, uint64_t *used,
                         Status *status, const volatile uint32_t *abortFlag) {
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x, iter = 0; base < input.row_count;
         base += uint64_t(gridDim.x) * blockDim.x, ++iter) {
        if (cancelled(iter, abortFlag, status)) return;
        uint64_t row = base + threadIdx.x;
        if (row >= input.row_count) continue;
        codes[row] = UINT32_MAX;
        uint64_t source = row;
        if (input.d_indexed_row_ids) {
            int32_t mapped = input.d_indexed_row_ids[row];
            if (mapped < 0) continue;
            source = uint64_t(mapped);
        }
        if (!BitmaskRowValid(input.d_valid_bits, source)) continue;
        uint32_t code = input.d_codes[source];
        if (code == UINT32_MAX) continue;
        if (input.kind == ext::kInGlobalDict) {
            if (!code) {
                atomicOr(&status->flags, kMalformed);
                continue;
            }
            --code;
        }
        if (code >= input.num_segs_or_unique) {
            atomicOr(&status->flags, kMalformed);
            continue;
        }
        if (!BitmaskRowValid(input.d_dict_valid_bits, code)) continue;
        codes[row] = code;
        setBit(used, code);
    }
}

__device__ bool validResult(const Match &match, int op) {
    if (op == TENZZA_JSON_EXISTS) return true;
    if (op == TENZZA_JSON_ARRAY_LENGTH) return match.kind == Array;
    return match.kind != Missing && !(match.kind == Null && op == TENZZA_JSON_EXTRACT_STRING);
}

__device__ void scalar(void *data, uint64_t row, const Match &match, int op) {
    if (op == TENZZA_JSON_EXISTS) static_cast<uint8_t *>(data)[row] = match.kind != Missing;
    else static_cast<int64_t *>(data)[row] = match.elements;
}

struct Buffers {
    Match *matches;
    uint32_t *lengths;
    uint32_t *offsets;
    uint64_t *valid;
    void *data;
    Status *status;
    const volatile uint32_t *abortFlag;
};

__global__ void measure(ExtStrInputDev input, JsonPath path, const uint8_t *keys,
                        const uint64_t *used, int op, Buffers out) {
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x, iter = 0; base < input.row_count;
         base += uint64_t(gridDim.x) * blockDim.x, ++iter) {
        if (cancelled(iter, out.abortFlag, out.status)) return;
        uint64_t row = base + threadIdx.x;
        if (row >= input.row_count) continue;
        if (out.lengths) out.lengths[row] = 0;
        if (!BitmaskRowValid(used, row)) continue;
        if (input.kind == ext::kInFlat && BitmaskRowValid(input.d_valid_bits, row)) {
            uint64_t begin = input.d_offsets[row];
            uint64_t end = input.d_lengths ? begin + input.d_lengths[row] : input.d_offsets[row + 1];
            if (end < begin || end > input.byte_count) {
                atomicOr(&out.status->flags, kMalformed);
                continue;
            }
        }
        ExtStrRowRawOrFsst span{};
        if (!ext::ReadExtStrRowSpanDev(input, row, span)) {
            atomicOr(&out.status->flags, kNull);
            continue;
        }
        Cursor inputBytes = reader(span);
        Match match{};
        uint32_t error = scan(inputBytes, path, keys, op, match);
        if (error) {
            atomicOr(&out.status->flags, error);
            continue;
        }
        if (!validResult(match, op)) {
            atomicOr(&out.status->flags, kNull);
            continue;
        }
        setBit(out.valid, row);
        if (out.lengths) {
            if (op == TENZZA_JSON_TYPE) {
                const char *text = label(match.kind);
                match.length = 0;
                while (*text++) ++match.length;
            }
            if (match.length > UINT32_MAX) {
                atomicOr(&out.status->flags, kOverflow);
                continue;
            }
            out.lengths[row] = uint32_t(match.length);
            atomicAdd(&out.status->bytes, static_cast<unsigned long long>(match.length));
            out.matches[row] = match;
        } else if (used) {
            out.matches[row] = match;
        } else {
            scalar(out.data, row, match, op);
        }
    }
}

__global__ void gather(uint64_t count, uint32_t *codes, uint64_t *valid, int op, Buffers out) {
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x, iter = 0; base < count;
         base += uint64_t(gridDim.x) * blockDim.x, ++iter) {
        if (cancelled(iter, out.abortFlag, out.status)) return;
        uint64_t row = base + threadIdx.x;
        if (row >= count) continue;
        uint32_t code = codes[row];
        if (code == UINT32_MAX || !BitmaskRowValid(out.valid, code)) {
            codes[row] = UINT32_MAX;
            atomicOr(&out.status->flags, kNull);
            continue;
        }
        setBit(valid, row);
        if (!out.lengths) scalar(out.data, row, out.matches[code], op);
    }
}

__global__ void writeBytes(ExtStrInputDev input, int op, Buffers out) {
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x, iter = 0; base < input.row_count;
         base += uint64_t(gridDim.x) * blockDim.x, ++iter) {
        if (cancelled(iter, out.abortFlag, out.status)) return;
        uint64_t row = base + threadIdx.x;
        if (row >= input.row_count || !out.lengths[row]) continue;
        ExtStrRowRawOrFsst span{};
        if (!ext::ReadExtStrRowSpanDev(input, row, span) ||
            !render(span, out.matches[row], op, static_cast<uint8_t *>(out.data) + out.offsets[row],
                    out.lengths[row])) atomicOr(&out.status->flags, kMalformed);
    }
}

int32_t readStatus(Status *device, Status &host) {
    if (HipFail(hipGetLastError()) || HipFail(hipMemcpy(&host, device, sizeof(host), hipMemcpyDeviceToHost)) ||
        (host.flags & kCancelled) || tenzza::runtime::IsActiveThreadCancelled())
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    if (host.flags & kMalformed) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (host.flags & kDepth) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if ((host.flags & kOverflow) || host.bytes > UINT32_MAX) return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
    return TENZZA_EXPR_OK;
}

int32_t evaluate(const TenzzaColumnView &source, const TenzzaJsonEvalSpec &spec,
                 TenzzaColumnView &dst, int32_t device) {
    JsonPath path{};
    std::vector<uint8_t> keys;
    if (!compilePath(spec, path, keys)) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (ext::ValidateDevice(device) != TENZZA_STRING_OK) return TENZZA_EXPR_ERR_INVALID_ARG;
    std::vector<std::shared_ptr<ext::GpuColEntry>> pins;
    ExtStrInputDev input{};
    if (ext::ResolveStringInput(source, input, pins) != TENZZA_STRING_OK) return TENZZA_EXPR_ERR_INVALID_ARG;
    const uint64_t rows = input.row_count;
    const int op = spec.op_kind;
    const bool text = op <= TENZZA_JSON_TYPE;
    const bool global = input.kind == ext::kInGlobalDict;
    const bool dict = global || input.kind == ext::kInTransientDict;
    const uint64_t count = dict ? input.num_segs_or_unique : rows;
    dst.dtype = text ? TENZZA_DTYPE_VARCHAR : op == TENZZA_JSON_EXISTS ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_I64;
    dst.storage_kind = TENZZA_STORAGE_FLAT;
    dst.row_count = rows;
    if (!rows) return TENZZA_EXPR_OK;
    if (rows > SIZE_MAX / sizeof(Match) || (text && count >= INT32_MAX))
        return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
    if (global && count && (!input.d_offsets || !input.d_lengths || (input.byte_count && !input.d_bytes)))
        return TENZZA_EXPR_ERR_INVALID_ARG;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    ScopedDeviceBuf keyBytes(device), status(device), used(device), codes(device), matches(device);
    ScopedDeviceBuf rowValid(device), dictValid(device), lengths(device), offsets(device), data(device), temp(device);
    const uint64_t rowMask = ext::NumBitmaskWords(rows) * sizeof(uint64_t);
    const uint64_t dictMask = ext::NumBitmaskWords(count) * sizeof(uint64_t);
    const uint64_t scalarSize = op == TENZZA_JSON_EXISTS ? sizeof(uint8_t) : sizeof(int64_t);
    if (!keyBytes.Alloc(keys.size()) || !status.Alloc(sizeof(Status)) || !rowValid.Alloc(rowMask) ||
        (dict && (!used.Alloc(dictMask) || !dictValid.Alloc(dictMask) || !codes.Alloc(rows * sizeof(uint32_t)))) ||
        ((dict || text) && !matches.Alloc(count * sizeof(Match))) ||
        (text && (!lengths.Alloc((count + 1) * sizeof(uint32_t)) || !offsets.Alloc((count + 1) * sizeof(uint32_t)))) ||
        (!text && !data.Alloc(rows * scalarSize))) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

    if ((!keys.empty() && HipFail(hipMemcpy(keyBytes.ptr, keys.data(), keys.size(), hipMemcpyHostToDevice))) ||
        HipFail(hipMemset(status.ptr, 0, sizeof(Status))) || HipFail(hipMemset(rowValid.ptr, 0, rowMask)) ||
        (dict && count && (HipFail(hipMemset(used.ptr, 0, dictMask)) || HipFail(hipMemset(dictValid.ptr, 0, dictMask)))) ||
        (dict && HipFail(hipMemset(codes.ptr, 255, rows * sizeof(uint32_t)))) ||
        (text && HipFail(hipMemset(lengths.As<uint32_t>() + count, 0, sizeof(uint32_t)))) ||
        (!text && HipFail(hipMemset(data.ptr, 0, rows * scalarSize)))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    Buffers out{matches.As<Match>(), lengths.As<uint32_t>(), offsets.As<uint32_t>(),
                dict ? dictValid.As<uint64_t>() : rowValid.As<uint64_t>(), data.ptr,
                status.As<Status>(), tenzza::runtime::GetActiveThreadCancelFlag()};
    const uint32_t blocks = ext::GridBlocksFor(rows);
    const uint32_t entryBlocks = ext::GridBlocksFor(count);
    if (dict) {
        mapCodes<<<blocks, ext::kBlockThreads>>>(input, codes.As<uint32_t>(), used.As<uint64_t>(),
                                                out.status, out.abortFlag);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        if (global && count) {
            ++input.d_offsets;
            ++input.d_lengths;
        }
        input.kind = ext::kInFlat;
        input.row_count = count;
        input.d_valid_bits = nullptr;
        input.d_indexed_row_ids = nullptr;
    }
    if (count) {
        measure<<<entryBlocks, ext::kBlockThreads>>>(input, path, keyBytes.As<uint8_t>(),
                                                    used.As<uint64_t>(), op, out);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (dict) {
        gather<<<blocks, ext::kBlockThreads>>>(rows, codes.As<uint32_t>(), rowValid.As<uint64_t>(), op, out);
    }
    Status host{};
    int32_t rc = readStatus(out.status, host);
    if (rc != TENZZA_EXPR_OK) return rc;
    if (text) {
        size_t scratch = 0;
        using tenzza::runtime::prim::ExclusiveSum;
        if (HipFail(ExclusiveSum(nullptr, scratch, out.lengths, out.offsets, count + 1, nullptr)))
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        if (!scratch) scratch = 1;
        if (!temp.Alloc(scratch)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        if (HipFail(ExclusiveSum(temp.ptr, scratch, out.lengths, out.offsets, count + 1, nullptr)))
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        if (!data.Alloc(host.bytes)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        out.data = data.ptr;
        if (host.bytes) writeBytes<<<entryBlocks, ext::kBlockThreads>>>(input, op, out);
        rc = readStatus(out.status, host);
        if (rc != TENZZA_EXPR_OK) return rc;
        dst.byte_count = host.bytes;
        dst.d_lens = static_cast<uint32_t *>(lengths.Release());
        dst.d_offs = static_cast<uint32_t *>(offsets.Release());
        if (dict) {
            dst.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
            dst.dict_cardinality = uint32_t(count);
            dst.d_dict_codes = static_cast<uint32_t *>(codes.Release());
            dst.d_dict_valid_bits = static_cast<uint64_t *>(dictValid.Release());
        }
    }
    if (host.flags & kNull) {
        dst.d_valid_bits = static_cast<uint64_t *>(rowValid.Release());
        dst.has_nulls = 1;
    }
    dst.d_data = data.Release();
    return TENZZA_EXPR_OK;
}

}
}

extern "C" int32_t tenzza_expr_eval_json(const TenzzaColumnView *src_json_col,
                                         const TenzzaJsonEvalSpec *spec,
                                         TenzzaColumnView *dst_out, int32_t device_id) {
    if (!dst_out || src_json_col == dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    *dst_out = {};
    if (!src_json_col || !spec || (spec->path_len && !spec->h_path_utf8) ||
        src_json_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (spec->flags || spec->op_kind < TENZZA_JSON_EXTRACT || spec->op_kind > TENZZA_JSON_EXISTS ||
        (src_json_col->d_indexed_row_ids && src_json_col->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT))
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    try {
        TenzzaColumnView result{};
        int32_t rc = tenzza::expr::json::evaluate(*src_json_col, *spec, result, device_id);
        if (rc == TENZZA_EXPR_OK) *dst_out = result;
        return rc;
    } catch (...) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
}
