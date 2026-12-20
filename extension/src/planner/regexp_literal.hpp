// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tenzza_string_api.h"
#include <string>

namespace duckdb {
namespace tenzza {

// Prove that the RE2 match and rewrite are byte literals. Anything requiring
// regex interpretation (including escaped patterns or capture substitutions)
// belongs to a separate evaluator. Strip anchors only after checking options.
inline bool ParseLiteralRegexpReplace(std::string &pattern, const std::string &rewrite,
                                      const std::string &options, uint8_t &mode) {
    if (pattern.size() > UINT32_MAX || rewrite.size() > UINT32_MAX ||
        rewrite.find('\\') != std::string::npos) return false;
    bool global = false;
    for (char c : options) {
        if (c == 'g') global = true;
        else if (c != 'c') return false;
    }
    const bool prefix = !pattern.empty() && pattern.front() == '^';
    const bool suffix = !pattern.empty() && pattern.back() == '$';
    const size_t begin = prefix ? 1u : 0u;
    const size_t end = pattern.size() - (suffix ? 1u : 0u);
    const size_t meta = pattern.find_first_of(".^$*+?()[]{}|\\", begin);
    if (meta < end) return false;
    pattern = pattern.substr(begin, end - begin);
    mode = prefix && suffix ? TENZZA_REPLACE_LITERAL_WHOLE
         : prefix ? TENZZA_REPLACE_LITERAL_PREFIX
         : suffix ? TENZZA_REPLACE_LITERAL_SUFFIX
         : global ? TENZZA_REPLACE_LITERAL_GLOBAL : TENZZA_REPLACE_LITERAL_FIRST;
    return true;
}

namespace regexp_replace_detail {

inline bool IsValidUtf8LeadAndStep(const std::string &s, size_t pos, size_t &step_out) {
    if (pos >= s.size()) return false;
    const unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80u) {
        step_out = 1u;
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u) {
        if (pos + 1u >= s.size()) return false;
        const unsigned char b1 = static_cast<unsigned char>(s[pos + 1u]);
        if ((b1 & 0xC0u) != 0x80u) return false;
        const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x1Fu) << 6u) |
                             static_cast<uint32_t>(b1 & 0x3Fu));
        if (cp < 0x80u) return false;
        step_out = 2u;
        return true;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (pos + 2u >= s.size()) return false;
        const unsigned char b1 = static_cast<unsigned char>(s[pos + 1u]);
        const unsigned char b2 = static_cast<unsigned char>(s[pos + 2u]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
        const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                             (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                             static_cast<uint32_t>(b2 & 0x3Fu));
        if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
        step_out = 3u;
        return true;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (pos + 3u >= s.size()) return false;
        const unsigned char b1 = static_cast<unsigned char>(s[pos + 1u]);
        const unsigned char b2 = static_cast<unsigned char>(s[pos + 2u]);
        const unsigned char b3 = static_cast<unsigned char>(s[pos + 3u]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
            return false;
        }
        const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                             (static_cast<uint32_t>(b1 & 0x3Fu) << 12u) |
                             (static_cast<uint32_t>(b2 & 0x3Fu) << 6u) |
                             static_cast<uint32_t>(b3 & 0x3Fu));
        if (cp < 0x10000u || cp > 0x10FFFFu) return false;
        step_out = 4u;
        return true;
    }
    return false;
}

class GeneralRegexValidator {
public:
    GeneralRegexValidator(const std::string &pat, bool ci, const uint8_t used_groups[10])
        : pat_(pat), pos_(0u), ci_(ci), states_(0u), classes_(0u), groups_(0u) {
        for (int i = 0; i < 10; ++i) used_groups_[i] = used_groups[i];
    }

    bool Validate(uint32_t &num_groups_out) {
        num_groups_out = 0u;
        if (pat_.size() > 512u) return false;
        if (ci_) {
            for (size_t i = 0u; i < pat_.size(); ++i) {
                if (static_cast<unsigned char>(pat_[i]) >= 0x80u) return false;
            }
        }
        if (!AddStates(3u)) return false; // outer group 0 SAVE + SAVE + MATCH
        if (!ParseAlt()) return false;
        if (pos_ != pat_.size()) return false;
        num_groups_out = groups_;
        return true;
    }

private:
    bool AddStates(uint32_t n) {
        if (states_ + n > 128u) return false;
        states_ += n;
        return true;
    }

    bool ParseAlt() {
        uint32_t dummy = 0u;
        if (!ParseConcat(dummy)) return false;
        while (pos_ < pat_.size() && pat_[pos_] == '|') {
            ++pos_;
            if (!AddStates(1u)) return false;
            if (!ParseConcat(dummy)) return false;
        }
        return true;
    }

    bool ParseConcat(uint32_t &atom_states_out) {
        const uint32_t before = states_;
        bool any = false;
        while (pos_ < pat_.size() && pat_[pos_] != '|' && pat_[pos_] != ')') {
            any = true;
            if (!ParseQuantified()) return false;
        }
        if (!any) {
            if (!AddStates(1u)) return false; // empty branch JMP
        }
        atom_states_out = states_ - before;
        return true;
    }

    bool ParseQuantified() {
        const uint32_t before = states_;
        if (!ParseAtom()) return false;
        const uint32_t atom_len = states_ - before;
        if (pos_ >= pat_.size()) return true;
        const char q = pat_[pos_];
        if (q == '*' || q == '+' || q == '?') {
            ++pos_;
            if (pos_ < pat_.size() && pat_[pos_] == '?') ++pos_;
            if (pos_ < pat_.size() &&
                (pat_[pos_] == '*' || pat_[pos_] == '+' || pat_[pos_] == '?' || pat_[pos_] == '{')) {
                return false;
            }
            return AddStates(1u);
        }
        if (q == '{') {
            ++pos_;
            uint32_t m = 0u, n = 0u;
            bool has_m = false, has_comma = false, has_n = false;
            while (pos_ < pat_.size() && pat_[pos_] >= '0' && pat_[pos_] <= '9') {
                has_m = true;
                m = m * 10u + static_cast<uint32_t>(pat_[pos_] - '0');
                if (m > 32u) return false;
                ++pos_;
            }
            if (!has_m) return false;
            if (pos_ < pat_.size() && pat_[pos_] == ',') {
                has_comma = true;
                ++pos_;
                while (pos_ < pat_.size() && pat_[pos_] >= '0' && pat_[pos_] <= '9') {
                    has_n = true;
                    n = n * 10u + static_cast<uint32_t>(pat_[pos_] - '0');
                    if (n > 32u) return false;
                    ++pos_;
                }
            }
            if (pos_ >= pat_.size() || pat_[pos_] != '}') return false;
            ++pos_;
            if (pos_ < pat_.size() && pat_[pos_] == '?') ++pos_;
            if (pos_ < pat_.size() &&
                (pat_[pos_] == '*' || pat_[pos_] == '+' || pat_[pos_] == '?' || pat_[pos_] == '{')) {
                return false;
            }
            if (!has_comma) n = m;
            if (has_n && n < m) return false;
            if (m == 0u && !has_comma) return AddStates(1u);
            if (has_comma && !has_n) {
                const uint32_t clones = (m > 0u) ? (m - 1u) : 0u;
                return AddStates(clones * atom_len + 1u);
            }
            const uint32_t total_copies = n;
            const uint32_t extra_copies = (total_copies > 0u) ? (total_copies - 1u) : 0u;
            const uint32_t opt_splits = (n > m) ? (n - m) : 0u;
            return AddStates(extra_copies * atom_len + opt_splits);
        }
        return true;
    }

    bool ParseAtom() {
        if (pos_ >= pat_.size()) return false;
        const unsigned char ch = static_cast<unsigned char>(pat_[pos_]);
        if (ch == '*' || ch == '+' || ch == '?' || ch == ')' || ch == '|' || ch == '{') {
            return false;
        }
        if (ch == '(') {
            ++pos_;
            bool non_cap = false;
            if (pos_ < pat_.size() && pat_[pos_] == '?') {
                if (pos_ + 1u < pat_.size() && pat_[pos_ + 1u] == ':') {
                    non_cap = true;
                    pos_ += 2u;
                } else {
                    return false; // Reject lookarounds & inline flags (?i), (?=...), etc.
                }
            }
            bool emit_save = false;
            if (!non_cap) {
                ++groups_;
                if (groups_ > 9u) return false;
                emit_save = (used_groups_[groups_] != 0u);
            }
            if (emit_save && !AddStates(2u)) return false;
            if (!ParseAlt()) return false;
            if (pos_ >= pat_.size() || pat_[pos_] != ')') return false;
            ++pos_;
            return true;
        }
        if (ch == '[') return ParseCharClass();
        if (ch == '^' || ch == '$' || ch == '.') {
            ++pos_;
            return AddStates(1u);
        }
        if (ch == '\\') {
            ++pos_;
            if (pos_ >= pat_.size()) return false;
            const unsigned char esc = static_cast<unsigned char>(pat_[pos_++]);
            if (esc == 'd' || esc == 'D' || esc == 'w' || esc == 'W' ||
                esc == 's' || esc == 'S') {
                if (classes_ >= 32u) return false;
                ++classes_;
                return AddStates(1u);
            }
            if (esc == 'n' || esc == 'r' || esc == 't' || esc == 'f' || esc == 'v' ||
                (esc >= 0x20u && esc < 0x7Fu &&
                 !((esc >= '0' && esc <= '9') || (esc >= 'A' && esc <= 'Z') ||
                   (esc >= 'a' && esc <= 'z')))) {
                return AddStates(1u);
            }
            return false; // Reject backrefs \1..\9, \p{...}, \b, \A, \z, etc.
        }
        if (ch < 0x80u) {
            ++pos_;
            return AddStates(1u);
        }
        size_t step = 0u;
        if (!IsValidUtf8LeadAndStep(pat_, pos_, step) || step < 2u) return false;
        pos_ += step;
        return AddStates(1u);
    }

    bool ReadClassChar(unsigned char &out_ch, bool &is_predef) {
        is_predef = false;
        if (pos_ >= pat_.size()) return false;
        const unsigned char c = static_cast<unsigned char>(pat_[pos_++]);
        if (c >= 0x80u) return false; // Fail closed on non-ASCII inside [...]
        if (c != '\\') {
            out_ch = c;
            return true;
        }
        if (pos_ >= pat_.size()) return false;
        const unsigned char esc = static_cast<unsigned char>(pat_[pos_++]);
        if (esc == 'd' || esc == 'D' || esc == 'w' || esc == 'W' ||
            esc == 's' || esc == 'S') {
            is_predef = true;
            return true;
        }
        if (esc == 'n') { out_ch = '\n'; return true; }
        if (esc == 'r') { out_ch = '\r'; return true; }
        if (esc == 't') { out_ch = '\t'; return true; }
        if (esc == 'f') { out_ch = '\f'; return true; }
        if (esc == 'v') { out_ch = '\v'; return true; }
        if (esc >= 0x20u && esc < 0x7Fu &&
            !((esc >= '0' && esc <= '9') || (esc >= 'A' && esc <= 'Z') ||
              (esc >= 'a' && esc <= 'z'))) {
            out_ch = esc;
            return true;
        }
        return false;
    }

    bool ParseCharClass() {
        ++pos_; // skip '['
        if (pos_ >= pat_.size()) return false;
        if (pat_[pos_] == '^') ++pos_;
        bool first = true;
        bool any = false;
        while (pos_ < pat_.size()) {
            if (!first && pat_[pos_] == ']') {
                ++pos_;
                if (!any || classes_ >= 32u) return false;
                ++classes_;
                return AddStates(1u);
            }
            if (pat_[pos_] == '[' && pos_ + 1u < pat_.size() && pat_[pos_ + 1u] == ':') {
                return false; // POSIX classes fail closed
            }
            first = false;
            unsigned char c1 = 0u;
            bool pre1 = false;
            if (!ReadClassChar(c1, pre1)) return false;
            any = true;
            if (!pre1 && pos_ + 1u < pat_.size() && pat_[pos_] == '-' && pat_[pos_ + 1u] != ']') {
                ++pos_;
                unsigned char c2 = 0u;
                bool pre2 = false;
                if (!ReadClassChar(c2, pre2) || pre2 || c2 < c1) return false;
            }
        }
        return false;
    }

    const std::string &pat_;
    size_t pos_;
    bool ci_;
    uint32_t states_;
    uint32_t classes_;
    uint32_t groups_;
    uint8_t used_groups_[10];
};

} // namespace regexp_replace_detail

// Exact C++11 mirror of native `EvalRegexReplaceHost` (`RegexHostCompiler` +
// `ParseRegexRewriteHost`) so plan-time admission and GPU execution agree 100%.
inline bool ValidateGeneralRegexpReplace(const std::string &pattern, const std::string &rewrite,
                                         const std::string &options, std::string &fail_reason) {
    bool ci = false;
    for (size_t i = 0u; i < options.size(); ++i) {
        const char o = options[i];
        if (o == 'i') ci = true;
        else if (o == 'c') ci = false;
        else if (o == 'g' || o == 's' || o == 'p') {}
        else {
            fail_reason = "unsupported REGEXP_REPLACE option flag";
            return false;
        }
    }

    uint8_t used_groups[10];
    for (int g = 0; g < 10; ++g) used_groups[g] = 0u;
    used_groups[0] = 1u;
    uint32_t max_group_ref = 0u;
    uint32_t num_tokens = 0u;
    uint32_t lit_bytes = 0u;
    uint32_t cur_lit = 0u;
    for (size_t i = 0u; i < rewrite.size();) {
        const unsigned char c = static_cast<unsigned char>(rewrite[i]);
        if (c == '\\') {
            if (i + 1u >= rewrite.size()) {
                fail_reason = "trailing backslash in REGEXP_REPLACE rewrite";
                return false;
            }
            const unsigned char nxt = static_cast<unsigned char>(rewrite[i + 1u]);
            if (nxt == '\\') {
                if (lit_bytes >= 256u) {
                    fail_reason = "REGEXP_REPLACE rewrite literal exceeds 256 bytes";
                    return false;
                }
                ++lit_bytes;
                ++cur_lit;
                i += 2u;
                continue;
            }
            if (nxt >= '0' && nxt <= '9') {
                if (cur_lit > 0u) {
                    if (++num_tokens > 64u) {
                        fail_reason = "REGEXP_REPLACE rewrite exceeds 64 tokens";
                        return false;
                    }
                    cur_lit = 0u;
                }
                const uint32_t gid = static_cast<uint32_t>(nxt - '0');
                if (gid > max_group_ref) max_group_ref = gid;
                used_groups[gid] = 1u;
                if (++num_tokens > 64u) {
                    fail_reason = "REGEXP_REPLACE rewrite exceeds 64 tokens";
                    return false;
                }
                i += 2u;
                continue;
            }
            fail_reason = "unsupported escape sequence in REGEXP_REPLACE rewrite";
            return false;
        }
        if (lit_bytes >= 256u) {
            fail_reason = "REGEXP_REPLACE rewrite literal exceeds 256 bytes";
            return false;
        }
        ++lit_bytes;
        ++cur_lit;
        ++i;
    }
    if (cur_lit > 0u && ++num_tokens > 64u) {
        fail_reason = "REGEXP_REPLACE rewrite exceeds 64 tokens";
        return false;
    }

    uint32_t num_groups = 0u;
    regexp_replace_detail::GeneralRegexValidator validator(pattern, ci, used_groups);
    if (!validator.Validate(num_groups)) {
        fail_reason = "REGEXP_REPLACE pattern outside GPU Thompson-NFA subset";
        return false;
    }
    if (max_group_ref > num_groups) {
        fail_reason = "REGEXP_REPLACE rewrite references non-existent capture group";
        return false;
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
