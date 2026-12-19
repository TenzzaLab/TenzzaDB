// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex_string_engine_c_api.h"
#include <string>

namespace duckdb {
namespace tqex {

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
    mode = prefix && suffix ? TQEX_REPLACE_LITERAL_WHOLE
         : prefix ? TQEX_REPLACE_LITERAL_PREFIX
         : suffix ? TQEX_REPLACE_LITERAL_SUFFIX
         : global ? TQEX_REPLACE_LITERAL_GLOBAL : TQEX_REPLACE_LITERAL_FIRST;
    return true;
}

} // namespace tqex
} // namespace duckdb
