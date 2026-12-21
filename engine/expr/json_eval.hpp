#pragma once

#include "tenzza_expr_api.h"
#include <cstdint>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TENZZA_JSON_HD __host__ __device__
#else
#define TENZZA_JSON_HD
#endif

namespace tenzza::expr::json {

enum StepKind : uint32_t { OBJECT_KEY, ARRAY_INDEX };
struct JsonPathStep {
    StepKind kind;
    uint32_t offset;
    uint32_t length;
    uint32_t index;
};
struct JsonPath {
    JsonPathStep steps[16];
    uint32_t count;
};

struct Cursor {
    const uint8_t *bytes;
    uint32_t size;
    const uint64_t *symbols = nullptr;
    const uint8_t *lengths = nullptr;
    uint32_t next = 0;
    uint64_t word = 0;
    uint32_t remaining = 0;
    uint64_t pos = 0;
    int current = -1;

    TENZZA_JSON_HD void load() {
        if (!remaining) {
            if (next == size) {
                current = -1;
                return;
            }
            const uint8_t code = bytes[next++];
            if (!symbols) {
                current = code;
                return;
            }
            if (code == 255) {
                current = next < size ? int(bytes[next++]) : -2;
                return;
            }
            remaining = lengths[code];
            if (!remaining || remaining > 8) {
                current = -2;
                return;
            }
            word = symbols[code];
        }
        current = int(word & 255u);
        word >>= 8;
        --remaining;
    }

    TENZZA_JSON_HD int take() {
        int value = current;
        if (value >= 0) {
            ++pos;
            load();
        }
        return value;
    }
    TENZZA_JSON_HD bool eat(int value) {
        if (current != value) return false;
        take();
        return true;
    }
    TENZZA_JSON_HD bool digit() const { return current >= '0' && current <= '9'; }

    TENZZA_JSON_HD int hex4() {
        int value = 0;
        for (int part = 0; part < 4; ++part) {
            int ch = take();
            if (ch >= '0' && ch <= '9') value = value * 16 + ch - '0';
            else if ((ch | 32) >= 'a' && (ch | 32) <= 'f') value = value * 16 + (ch | 32) - 'a' + 10;
            else return -1;
        }
        return value;
    }
};

struct Sink {
    uint8_t *output = nullptr;
    const uint8_t *key = nullptr;
    uint32_t limit = 0;
    uint64_t count = 0;
    bool equal = true;
    bool escape_json = false;

    TENZZA_JSON_HD void putRaw(uint8_t byte) {
        if (output && count < limit) output[count] = byte;
        if (key && (count >= limit || key[count] != byte)) equal = false;
        ++count;
    }
    TENZZA_JSON_HD void put(uint8_t byte) {
        if (!escape_json) {
            putRaw(byte);
            return;
        }
        if (byte == '"' || byte == '\\') {
            putRaw('\\');
            putRaw(byte);
        } else if (byte == '\b') {
            putRaw('\\');
            putRaw('b');
        } else if (byte == '\f') {
            putRaw('\\');
            putRaw('f');
        } else if (byte == '\n') {
            putRaw('\\');
            putRaw('n');
        } else if (byte == '\r') {
            putRaw('\\');
            putRaw('r');
        } else if (byte == '\t') {
            putRaw('\\');
            putRaw('t');
        } else if (byte < 0x20u) {
            constexpr char kHex[] = "0123456789ABCDEF";
            putRaw('\\');
            putRaw('u');
            putRaw('0');
            putRaw('0');
            putRaw(uint8_t(kHex[byte >> 4]));
            putRaw(uint8_t(kHex[byte & 0x0Fu]));
        } else {
            putRaw(byte);
        }
    }
    TENZZA_JSON_HD void encode(int scalar) {
        if (scalar < 128) {
            put(uint8_t(scalar));
            return;
        }
        if (scalar < 0x800) put(uint8_t(0xc0 | (scalar >> 6)));
        else {
            if (scalar < 0x10000) put(uint8_t(0xe0 | (scalar >> 12)));
            else {
                put(uint8_t(0xf0 | (scalar >> 18)));
                put(uint8_t(0x80 | ((scalar >> 12) & 63)));
            }
            put(uint8_t(0x80 | ((scalar >> 6) & 63)));
        }
        put(uint8_t(0x80 | (scalar & 63)));
    }
};

TENZZA_JSON_HD inline bool literalByte(Cursor &input, Sink &sink) {
    int lead = input.take();
    if (lead < 0x20) return false;
    sink.put(uint8_t(lead));
    if (lead < 128) return true;
    if (lead < 0xc2 || lead > 0xf4) return false;
    int tail = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
    if ((lead == 0xe0 && input.current < 0xa0) || (lead == 0xed && input.current >= 0xa0) ||
        (lead == 0xf0 && input.current < 0x90) || (lead == 0xf4 && input.current >= 0x90)) return false;
    while (tail--) {
        int byte = input.take();
        if (byte < 128 || byte > 191) return false;
        sink.put(uint8_t(byte));
    }
    return true;
}

TENZZA_JSON_HD inline bool quoted(Cursor &input, Sink &sink, int quote = '"') {
    if (!input.eat(quote)) return false;
    while (!input.eat(quote)) {
        if (!input.eat('\\')) {
            if (!literalByte(input, sink)) return false;
            continue;
        }
        int escape = input.take();
        switch (escape) {
            case '\'': if (quote != '\'') return false; sink.put('\''); break;
            case '"': case '/': case '\\': sink.put(uint8_t(escape)); break;
            case 'b': sink.put('\b'); break;
            case 'f': sink.put('\f'); break;
            case 'n': sink.put('\n'); break;
            case 'r': sink.put('\r'); break;
            case 't': sink.put('\t'); break;
            case 'u': {
                int scalar = input.hex4();
                if (scalar < 0 || (scalar >= 0xdc00 && scalar <= 0xdfff)) return false;
                if (scalar >= 0xd800 && scalar < 0xdc00) {
                    if (!input.eat('\\') || !input.eat('u')) return false;
                    int low = input.hex4();
                    if (low < 0xdc00 || low > 0xdfff) return false;
                    scalar = 0x10000 + ((scalar - 0xd800) << 10) + low - 0xdc00;
                }
                sink.encode(scalar);
                break;
            }
            default: return false;
        }
    }
    return true;
}

inline bool compilePath(const TenzzaJsonEvalSpec &spec, JsonPath &path, std::vector<uint8_t> &keys) {
    path = {};
    if (!spec.h_path_utf8 || spec.path_len == 0 || spec.h_path_utf8[0] == '/') return false;
    keys.resize(spec.path_len);
    Cursor input{reinterpret_cast<const uint8_t *>(spec.h_path_utf8), spec.path_len};
    input.load();
    Sink sink{keys.data(), nullptr, spec.path_len};
    const bool rooted = input.eat('$');
    while (input.current >= 0) {
        if (path.count == 16) return false;
        auto &step = path.steps[path.count++];
        bool bracket = rooted && input.eat('[');
        if (bracket && input.digit()) {
            step.kind = ARRAY_INDEX;
            do {
                uint32_t digit = uint32_t(input.take() - '0');
                if (step.index > (UINT32_MAX - digit) / 10) return false;
                step.index = step.index * 10 + digit;
            } while (input.digit());
        } else {
            if (rooted && !bracket && !input.eat('.')) return false;
            step.kind = OBJECT_KEY;
            step.offset = uint32_t(sink.count);
            if (input.current == '"' || input.current == '\'') {
                if (!quoted(input, sink, input.current)) return false;
            } else {
                if (bracket) return false;
                while (input.current >= 0 && (!rooted || (input.current != '.' && input.current != '['))) {
                    if (input.current == '*' || (rooted && (input.current == ']' || input.current == '\\' ||
                        input.current == '"' || input.current == '?'))) return false;
                    if (!literalByte(input, sink)) return false;
                }
                if (sink.count == step.offset) return false;
            }
            step.length = uint32_t(sink.count - step.offset);
        }
        if (bracket && !input.eat(']')) return false;
        if (!rooted && input.current >= 0) return false;
    }
    keys.resize(sink.count);
    return true;
}

}
#undef TENZZA_JSON_HD
