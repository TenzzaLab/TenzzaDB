// SPDX-License-Identifier: Apache-2.0
// Eligibility for the Unicode PikeVM used by fused string-list operations.
#pragma once

#include "plan/func_alias_canonical.hpp"
#include "re2/re2.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace plan {

inline bool CanCompileUnicodeRegex(const std::string &pat, const std::string *rew, const std::string &opts) {
    if (opts.size() > 255u || pat.size() > 255u || (rew != nullptr && rew->size() > 255u)) return false;
    bool lit_mode = false;
    for (size_t i = 0u; i < opts.size(); ++i) {
        if (opts[i] == 'l') lit_mode = true;
        if (!opts[i] || (opts[i] == 'g' && rew == nullptr) || !std::strchr("icspmgl", opts[i])) return false;
    }
    if (lit_mode) return pat.size() <= 120u;
    // Conservatively bound UniRegexProg (128 insts, 16 classes, 32 ranges/class, 10 captures, 32 outs).
    // The Unicode VM treats unknown escaped letters as ordinary letters. RE2
    // assigns meaning to quoting, octal, bell, byte escapes and properties.
    auto supported_escape = [](char c) {
        if (c >= '0' && c <= '9') return false;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))
            return std::strchr("dDwWsSnrtfvAzbBx", c) != nullptr;
        return c != 0;
    };
    auto hx = [](char h) -> int { return (h >= '0' && h <= '9') ? (h - '0') : ((h >= 'a' && h <= 'f') ? (h - 'a' + 10) : ((h >= 'A' && h <= 'F') ? (h - 'A' + 10) : -1)); };
    auto dec = [&](size_t &p) -> uint32_t {
        unsigned char b = static_cast<unsigned char>(pat[p++]);
        uint32_t cp = (b < 0x80u) ? b : ((b >= 0xF0u) ? (b & 7u) : ((b >= 0xE0u) ? (b & 15u) : (b & 31u)));
        if (b >= 0x80u) while (p < pat.size() && (static_cast<unsigned char>(pat[p]) & 0xC0u) == 0x80u) cp = (cp << 6) | (static_cast<unsigned char>(pat[p++]) & 0x3Fu);
        return cp;
    };
    uint32_t est = 3u, grps = 1u, clss = 0u, outs = 1u, last = 1u; std::vector<uint32_t> gs;
    for (size_t i = 0u; i < pat.size(); ++i) {
        if ((static_cast<unsigned char>(pat[i]) & 0xC0u) == 0x80u) continue;
        const char c = pat[i];
        if (c == '\\') {
            if (++i >= pat.size()) return false;
            const char nx = pat[i];
            if (!supported_escape(nx)) return false;
            if (nx == 'x') { if (i + 2u >= pat.size() || hx(pat[i + 1u]) < 0 || hx(pat[i + 2u]) < 0) return false; i += 2u; }
            if (std::strchr("dDwWsS", nx)) ++clss;
            ++est; last = 1u;
        } else if (c == '[') {
            ++clss; ++i; uint32_t rngs = 0u; bool first = true, cl = false;
            if (i < pat.size() && pat[i] == '^') ++i;
            auto cc_cp = [&](bool &is_cls, bool allow_cls, uint32_t &cp) -> bool {
                is_cls = false; if (i >= pat.size()) return false;
                if (pat[i] != '\\') { cp = dec(i); return true; }
                if (++i >= pat.size()) return false;
                const char nx = pat[i++];
                if (!supported_escape(nx) || std::strchr("AzbB", nx)) return false;
                if (std::strchr("dDwWsS", nx)) { is_cls = true; return allow_cls; }
                if (nx == 'x') { if (i + 2u > pat.size() || hx(pat[i]) < 0 || hx(pat[i + 1u]) < 0) return false; cp = static_cast<uint32_t>((hx(pat[i]) << 4) | hx(pat[i + 1u])); i += 2u; return true; }
                cp = (nx == 'n') ? '\n' : (nx == 'r') ? '\r' : (nx == 't') ? '\t' : (nx == 'f') ? '\f' : (nx == 'v') ? '\v' : (--i, dec(i));
                return true;
            };
            while (i < pat.size()) {
                if (pat[i] == ']' && !first) { cl = true; break; }
                first = false;
                if (pat[i] == '[' && i + 1u < pat.size() && pat[i + 1u] == ':') {
                    const size_t e = pat.find(":]", i + 2u); if (e == std::string::npos) return false;
                    const std::string nm = pat.substr(i + 2u, e - (i + 2u));
                    if (nm == "lower" || nm == "upper" || nm == "space") rngs += 1u; else if (nm == "alpha") rngs += 2u;
                    else if (nm == "alnum" || nm == "xdigit") rngs += 3u;
                    else if (nm != "digit" && nm != "word") return false;
                    i = e + 2u;
                } else {
                    bool is_cls = false, is_cls2 = false; uint32_t cp1 = 0u, cp2 = 0u;
                    if (!cc_cp(is_cls, true, cp1)) return false;
                    if (!is_cls) {
                        if (i + 1u < pat.size() && pat[i] == '-' && pat[i + 1u] != ']') { ++i; if (!cc_cp(is_cls2, false, cp2) || cp1 > cp2) return false; }
                        ++rngs;
                    }
                }
                if (rngs > 32u) return false;
            }
            if (!cl) return false;
            ++est; last = 1u;
        } else if (c == '(') {
            if (i + 1u < pat.size() && pat[i + 1u] == '?') { if (i + 2u >= pat.size() || pat[i + 2u] != ':') return false; gs.push_back(est); i += 2u; }
            else { if (++grps > 10u) return false; gs.push_back(est); est += 2u; }
        } else if (c == ')') { if (gs.empty()) return false; last = std::max<uint32_t>(1u, est - gs.back()); gs.pop_back(); }
        else if (c == '|') { est += 2u; ++outs; last = 1u; }
        else if (c == '*' || c == '+' || c == '?') { est += 2u; if (c == '?') ++outs; }
        else if (c == '{') {
            size_t j = i + 1u; uint32_t m = 0u, n = 0u; bool hm = false, hc = false, hn = false;
            // RE2 parses a leading-zero repetition such as {01} as literal text.
            auto leading_zero = [&](size_t p) {
                return p + 1u < pat.size() && pat[p] == '0' && pat[p + 1u] >= '0' && pat[p + 1u] <= '9';
            };
            if (leading_zero(j)) return false;
            while (j < pat.size() && pat[j] >= '0' && pat[j] <= '9') { hm = true; m = std::min<uint32_t>(200u, m * 10u + static_cast<uint32_t>(pat[j++] - '0')); }
            if (j < pat.size() && pat[j] == ',') { hc = true; ++j; if (leading_zero(j)) return false; while (j < pat.size() && pat[j] >= '0' && pat[j] <= '9') { hn = true; n = std::min<uint32_t>(200u, n * 10u + static_cast<uint32_t>(pat[j++] - '0')); } }
            if (m > 16u || n > 16u || (hn && n < m)) return false;
            if (j < pat.size() && pat[j] == '}' && hm) { if (hn && n > m) ++outs; est += (hn ? n : (hc ? m + 1u : m)) * (last + 1u) + 2u; i = j; }
            else { ++est; last = 1u; }
        } else { ++est; last = 1u; }
        if (est > 120u || clss > 16u || outs > 32u) return false;
    }
    return gs.empty() && est <= 120u && clss <= 16u && outs <= 32u;
}

// DuckDB uses m, n and p as synonyms for non-newline-sensitive dot
// behavior. Canonicalize once for the CUDA, ROCm and Metal option parsers.
inline void NormalizeListRegexOptions(std::string &opts) {
    size_t n = 0;
    for (char flag : opts) {
        if (flag == ' ' || flag == '\t' || flag == '\n') continue;
        opts[n++] = (flag == 'm' || flag == 'n') ? 'p' : flag;
    }
    opts.resize(n);
}

// Check RE2 syntax and real capture count independently of the VM's group
// index limit. An out-of-range group throws only on matching input rows.
inline bool IsInfallibleRegexOrPathConfig(const Expression &expr, bool *nullable_elements = nullptr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = expr.Cast<BoundFunctionExpression>();
    if (fn.children.empty() || !fn.children[0] ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR) return false;
    const std::string name = CanonicalFuncName(fn);
    const bool extract = name == "regexp_extract_all";
    const bool split = name == "string_split_regex" || name == "str_split_regex" ||
                       name == "regexp_split_to_array";
    const size_t n = fn.children.size();
    for (size_t i = 1; i < n; ++i) {
        if (!fn.children[i] || fn.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT)
            return false;
    }
    if (name == "parse_path") {
        if (n == 1u) return true;
        if (n != 2u) return false;
        const Value &v = fn.children[1]->Cast<BoundConstantExpression>().value;
        return v.IsNull() || v.type().id() == LogicalTypeId::VARCHAR;
    }
    const size_t max_args = extract ? 4u : 3u;
    if ((!extract && !split) || n < 2u || n > max_args ||
        fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) return false;
    std::string opts;
    if (n == max_args) {
        const auto &v = fn.children.back()->Cast<BoundConstantExpression>().value;
        if (v.IsNull() || v.type().id() != LogicalTypeId::VARCHAR) return false;
        opts = StringValue::Get(v);
        NormalizeListRegexOptions(opts);
    }
    int64_t group = 0;
    if (extract && n >= 3u) {
        const auto &v = fn.children[2]->Cast<BoundConstantExpression>().value;
        if (!v.type().IsIntegral()) return false;
        if (!v.IsNull()) {
            group = v.GetValue<int64_t>();
            if (group < 0 || group > 9) return false;
        }
    }
    duckdb_re2::RE2::Options re_opts;
    re_opts.set_log_errors(false);
    for (const char flag : opts) {
        switch (flag) {
        case 'c': case 'i': re_opts.set_case_sensitive(flag == 'c'); break;
        case 'l': re_opts.set_literal(true); break;
        case 'p': case 's': re_opts.set_dot_nl(flag == 's'); break;
        default: return false;
        }
    }
    const auto &pattern = fn.children[1]->Cast<BoundConstantExpression>().value;
    if (pattern.IsNull()) return true;
    const auto &pat = StringValue::Get(pattern);
    if (!CanCompileUnicodeRegex(pat, nullptr, opts)) return false;
    duckdb_re2::RE2 re(duckdb_re2::StringPiece(pat.data(), pat.size()), re_opts);
    if (!re.ok() || group > re.NumberOfCapturingGroups()) return false;
    if (nullable_elements) *nullable_elements = group != 0;
    return true;
}

} // namespace plan
} // namespace tenzza
} // namespace duckdb
