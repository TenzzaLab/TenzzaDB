// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
#pragma once

#include <cstdint>

namespace tenzza {
namespace common {
namespace text {

// Shared by C++11 plan validation and both Unicode VM host compilers.
struct RegexEscape {
    enum Kind { Invalid, Literal, PerlClass, BeginText, EndText, WordBoundary, NotWordBoundary, AnyByte };
    Kind kind;
    uint32_t value; // codepoint for Literal, character class mask for PerlClass
    RegexEscape(Kind kind, uint32_t value = 0) : kind(kind), value(value) {}
};

// Quotation is lexical. A quantifier after \E binds to the last literal
// alone. Keep byte offsets so quoted digits never extend an octal escape.
template <class Char, class Index>
inline void SkipRegexQuotes(const Char *pattern, Index size, Index &pos, bool &quoted) {
    while (pos + 1u < size && pattern[pos] == '\\' && pattern[pos + 1u] == (quoted ? 'E' : 'Q')) {
        quoted = !quoted;
        pos += 2u;
    }
}

// pos points just past the backslash. Class and assertion escapes are
// distinct from scalar escapes, including when parsing range endpoints.
template <class Char, class Index>
inline RegexEscape ReadRegexEscape(const Char *pattern, Index size, Index &pos) {
    using E = RegexEscape;
    if (pos >= size) return E::Invalid;
    const uint8_t c = static_cast<uint8_t>(pattern[pos++]);
    switch (c) {
    case 'd': return E(E::PerlClass, 1u);
    case 'w': return E(E::PerlClass, 2u);
    case 's': return E(E::PerlClass, 4u);
    case 'D': return E(E::PerlClass, 8u);
    case 'W': return E(E::PerlClass, 16u);
    case 'S': return E(E::PerlClass, 32u);
    case 'A': return E::BeginText;
    case 'z': return E::EndText;
    case 'b': return E::WordBoundary;
    case 'B': return E::NotWordBoundary;
    case 'C': return E::AnyByte;
    case 'a': return E(E::Literal, '\a');
    case 'n': return E(E::Literal, '\n');
    case 'r': return E(E::Literal, '\r');
    case 't': return E(E::Literal, '\t');
    case 'f': return E(E::Literal, '\f');
    case 'v': return E(E::Literal, '\v');
    case 'x': {
        const bool braced = pos < size && pattern[pos] == '{';
        if (braced) ++pos;
        const Index begin = pos;
        uint32_t value = 0;
        while (pos < size && (braced ? pattern[pos] != '}' : pos - begin < 2u)) {
            const uint8_t ch = static_cast<uint8_t>(pattern[pos++]);
            if (ch >= '0' && ch <= '9') value = value * 16u + (ch - '0');
            else if (ch >= 'a' && ch <= 'f') value = value * 16u + (ch - 'a' + 10);
            else if (ch >= 'A' && ch <= 'F') value = value * 16u + (ch - 'A' + 10);
            else return E::Invalid;
            if (value > 0x10FFFFu) return E::Invalid;
        }
        if (braced) {
            if (pos == begin || pos == size) return E::Invalid;
            ++pos;
        } else if (pos - begin != 2u) {
            return E::Invalid;
        }
        return E(E::Literal, value);
    }
    default:
        if (c >= '0' && c <= '7') {
            // RE2 accepts up to three octal digits. A lone nonzero digit
            // would be a backreference, which is outside the grammar.
            const Index begin = pos;
            uint32_t value = c - '0';
            while (pos < size && pos - begin < 2u && pattern[pos] >= '0' && pattern[pos] <= '7') {
                value = value * 8u + (pattern[pos++] - '0');
            }
            if (pos == begin && c != '0') return E::Invalid;
            return E(E::Literal, value);
        }
        if (c >= 0x80u || (c >= '8' && c <= '9') || (c >= 'A' && c <= 'Z') ||
            (c >= 'a' && c <= 'z')) return E::Invalid;
        return E(E::Literal, c);
    }
}

} // namespace text
} // namespace common
} // namespace tenzza
