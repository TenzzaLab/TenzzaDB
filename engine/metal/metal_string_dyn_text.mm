// SPDX-License-Identifier: Apache-2.0
// Tuple hash continuation and nested sequence changes are licensed under LicenseRef-MITNAR-1.0.
// The Unicode replacement, escape, assertion and accent normalization changes are licensed under LicenseRef-MITNAR-1.0.
// Native Metal UMA Dynamic Text, Grapheme, Hash, Encode, Path, Glob, Regex-Unicode,
// and Similarity Operators (TenzzaStringDynamicMode 19..36, 41..62, 64, 66..76).
// Backed by single-source engine/common/ LUTs, hash primitives, and DuckDB semantics.
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include "common/hash_and_keys/hash_primitives.hpp"
#include "common/hash_and_keys/hash_chain.hpp"
#include "common/semantics/duckdb_semantics.hpp"
#include "common/text_and_format/regex_escape.hpp"
#include "common/text_and_format/regex_fragment.hpp"
#include "common/text_and_format/regex_replace.hpp"
#include "common/text_and_format/strip_accents_writer.hpp"
#include "common/text_and_format/unicode_case_strip_lut.hpp"
#include "common/text_and_format/unicode_grapheme_lut.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_string_api.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::m8 {
namespace {

namespace chash = tenzza::common::hash;
namespace sem = tenzza::common::semantics;
namespace ucase = tenzza::common::text::utf8_case;
namespace sacc = tenzza::common::text::strip_accents;
namespace ugr = tenzza::common::text::grapheme;

constexpr int64_t kSubstrMaxBound = 4294967295LL;
constexpr int64_t kSubstrMinBound = -4294967296LL;
constexpr int64_t kDynI64Min = std::numeric_limits<int64_t>::min();
constexpr int64_t kDynI64Max = std::numeric_limits<int64_t>::max();
constexpr uint64_t kMaxOutBytes = 0xFFFFFFFEULL;

inline bool bitValid(const uint64_t *bits, uint64_t row) {
    return !bits || (((bits[row >> 6u] >> (row & 63u)) & 1ull) != 0ull);
}

struct DevBuf {
    void *ptr = nullptr;
    ~DevBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t bytes) {
        return !tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) && ptr != nullptr;
    }
    void *release() { void *p = ptr; ptr = nullptr; return p; }
};

inline void resetOut(TenzzaColumnView *dst, int32_t dt) {
    std::memset(dst, 0, sizeof(*dst));
    dst->dtype = dt;
    dst->storage_kind = TENZZA_STORAGE_FLAT;
}

inline bool badBroadcast(uint64_t r, uint64_t rows) { return r != rows && r != 1ull; }

inline int32_t finalizeEmptyVarchar(TenzzaColumnView *dstOut) {
    resetOut(dstOut, TENZZA_DTYPE_VARCHAR);
    DevBuf offs;
    if (!offs.alloc(4u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    static_cast<uint32_t *>(offs.ptr)[0] = 0u;
    dstOut->d_offs = static_cast<uint32_t *>(offs.release());
    dstOut->row_count = 0ull;
    return TENZZA_STRING_OK;
}

struct FixedOut {
    DevBuf data, valid;
    uint64_t *vbits = nullptr;
    bool anyNull = false;
    bool init(uint64_t rows, size_t esz) {
        const size_t mw = size_t((rows + 63ull) / 64ull);
        if (!data.alloc(size_t(rows) * esz) || !valid.alloc(mw * 8u)) return false;
        std::memset(data.ptr, 0, size_t(rows) * esz);
        std::memset(valid.ptr, 0, mw * 8u);
        vbits = static_cast<uint64_t *>(valid.ptr);
        return true;
    }
    template <typename T> T *as() { return static_cast<T *>(data.ptr); }
    void setValid(uint64_t r) { vbits[r >> 6u] |= (1ull << (r & 63u)); }
    int32_t finish(TenzzaColumnView *dst, uint64_t rows) {
        dst->d_data = data.release();
        if (anyNull) { dst->d_valid_bits = static_cast<uint64_t *>(valid.release()); dst->has_nulls = 1u; }
        dst->row_count = rows;
        return TENZZA_STRING_OK;
    }
};

struct StrReader {
    TenzzaColumnView view{};
    std::shared_ptr<const void> pin;
    bool isConstNull = false, isDict = false;
    uint64_t rowCount = 0;

    bool init(const TenzzaColumnView &src, bool &anyPending) {
        if (src.dtype != TENZZA_DTYPE_VARCHAR) return false;
        rowCount = src.row_count;
        if (src.storage_kind == TENZZA_STORAGE_FLAT && src.row_count == 1ull &&
            src.has_nulls && !src.d_offs && !src.d_data && !src.d_valid_bits) {
            isConstNull = true; return true;
        }
        view = src;
        if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            src.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            auto vp = ::m8::pinVarchar(src);
            if (!vp) return false;
            ::m8::fillVarcharView(*vp, view);
            view.d_indexed_row_ids = src.d_indexed_row_ids;
            view.indexed_allow_null_sentinel = src.indexed_allow_null_sentinel;
            if (src.d_indexed_row_ids) view.row_count = src.row_count;
            pin = std::move(vp);
        }
        if (view.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            if (!view.d_dict_codes || !view.d_offs) return false;
            isDict = true;
        } else if (view.storage_kind == TENZZA_STORAGE_FLAT) {
            if (view.row_count > 0 && !view.d_offs) return false;
            isDict = false;
        } else return false;
        if (::m8::isPtrPending(view.d_data) || ::m8::isPtrPending(view.d_offs) ||
            ::m8::isPtrPending(view.d_lens) || ::m8::isPtrPending(view.d_valid_bits) ||
            ::m8::isPtrPending(view.d_dict_codes) || ::m8::isPtrPending(view.d_dict_valid_bits) ||
            ::m8::isPtrPending(view.d_indexed_row_ids)) anyPending = true;
        return true;
    }

    bool read(uint64_t row, const uint8_t *&ptrOut, uint32_t &lenOut) const {
        if (isConstNull || rowCount == 0ull) return false;
        uint64_t r = (rowCount == 1ull) ? 0ull : row;
        if (view.d_indexed_row_ids) {
            const int32_t m = view.d_indexed_row_ids[r];
            if (m < 0) return false;
            r = uint64_t(m);
        }
        if (!bitValid(view.d_valid_bits, r)) return false;
        uint64_t entry = r;
        if (isDict) {
            const uint32_t code = view.d_dict_codes[r];
            if (code == UINT32_MAX || code >= view.dict_cardinality) return false;
            if (!bitValid(view.d_dict_valid_bits, code)) return false;
            entry = code;
        }
        const uint32_t off = view.d_offs[entry];
        const uint32_t len = view.d_lens ? view.d_lens[entry] : (view.d_offs[entry + 1u] - off);
        ptrOut = (len > 0u && view.d_data) ? (static_cast<const uint8_t *>(view.d_data) + off) : nullptr;
        lenOut = len;
        return true;
    }
};

struct FlatReader {
    TenzzaColumnView view{};
    std::shared_ptr<void> pin;
    bool isConstNull = false;
    uint64_t rowCount = 0;

    bool init(const TenzzaColumnView &src, bool &anyPending) {
        rowCount = src.row_count;
        if (src.storage_kind == TENZZA_STORAGE_FLAT && src.row_count == 1ull &&
            src.has_nulls && !src.d_data && !src.d_valid_bits) {
            view = src; isConstNull = true; return true;
        }
        view = src;
        if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            pin = ::m8::pinFixed(view);
            if (!pin) return false;
            view.d_indexed_row_ids = src.d_indexed_row_ids;
            view.indexed_allow_null_sentinel = src.indexed_allow_null_sentinel;
            if (src.d_indexed_row_ids) view.row_count = src.row_count;
        }
        if (view.storage_kind != TENZZA_STORAGE_FLAT) return false;
        if (view.row_count > 0 && !view.d_data) return false;
        if (::m8::isPtrPending(view.d_data) || ::m8::isPtrPending(view.d_valid_bits) ||
            ::m8::isPtrPending(view.d_indexed_row_ids)) anyPending = true;
        return true;
    }

    bool resolveRow(uint64_t row, uint64_t &idxOut) const {
        if (isConstNull || rowCount == 0ull || !view.d_data) return false;
        uint64_t r = (rowCount == 1ull) ? 0ull : row;
        if (view.d_indexed_row_ids) {
            const int32_t m = view.d_indexed_row_ids[r];
            if (m < 0) return false;
            r = uint64_t(m);
        }
        if (!bitValid(view.d_valid_bits, r)) return false;
        idxOut = r; return true;
    }

    bool readInt(uint64_t row, int64_t &valOut, bool &u64Hi) const {
        u64Hi = false; valOut = 0ll; uint64_t r = 0ull;
        if (!resolveRow(row, r)) return false;
        switch (view.dtype) {
        case TENZZA_DTYPE_I8: valOut = static_cast<const int8_t *>(view.d_data)[r]; return true;
        case TENZZA_DTYPE_I16: valOut = static_cast<const int16_t *>(view.d_data)[r]; return true;
        case TENZZA_DTYPE_I32: valOut = static_cast<const int32_t *>(view.d_data)[r]; return true;
        case TENZZA_DTYPE_I64: valOut = static_cast<const int64_t *>(view.d_data)[r]; return true;
        case TENZZA_DTYPE_U8: valOut = static_cast<const uint8_t *>(view.d_data)[r]; return true;
        case TENZZA_DTYPE_U16: valOut = static_cast<const uint16_t *>(view.d_data)[r]; return true;
        case TENZZA_DTYPE_U32: valOut = static_cast<const uint32_t *>(view.d_data)[r]; return true;
        case TENZZA_DTYPE_U64: {
            const uint64_t uv = static_cast<const uint64_t *>(view.d_data)[r];
            if (uv > uint64_t(kDynI64Max)) { u64Hi = true; valOut = kDynI64Max; } else valOut = int64_t(uv);
            return true;
        }
        default: return false;
        }
    }
};

inline bool isIntDtype(int32_t dt) { return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64; }
inline uint8_t asciiLower(uint8_t b) { return (b >= 'A' && b <= 'Z') ? uint8_t(b + 32u) : b; }
inline bool isUtf8Lead(uint8_t b) { return (b & 0xC0u) != 0x80u; }
inline bool isAllAscii(const uint8_t *p, uint32_t len) {
    for (uint32_t i = 0u; i < len; ++i) if (p[i] & 0x80u) return false;
    return true;
}

inline bool decodeUtf8Strict(const uint8_t *p, uint32_t i, uint32_t len, uint32_t &cpOut, uint32_t &szOut) {
    cpOut = 0u; szOut = 1u;
    if (!p || i >= len) return false;
    const uint8_t b0 = p[i];
    if (b0 < 0x80u) { cpOut = b0; return true; }
    if ((b0 & 0xE0u) == 0xC0u) {
        if (i + 1u >= len || (p[i + 1u] & 0xC0u) != 0x80u) return false;
        const uint32_t cp = (uint32_t(b0 & 0x1Fu) << 6u) | uint32_t(p[i + 1u] & 0x3Fu);
        if (cp < 0x80u) return false;
        cpOut = cp; szOut = 2u; return true;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (i + 2u >= len || (p[i + 1u] & 0xC0u) != 0x80u || (p[i + 2u] & 0xC0u) != 0x80u) return false;
        const uint32_t cp = (uint32_t(b0 & 0x0Fu) << 12u) | (uint32_t(p[i + 1u] & 0x3Fu) << 6u) | uint32_t(p[i + 2u] & 0x3Fu);
        if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
        cpOut = cp; szOut = 3u; return true;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (i + 3u >= len || (p[i + 1u] & 0xC0u) != 0x80u || (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) return false;
        const uint32_t cp = (uint32_t(b0 & 0x07u) << 18u) | (uint32_t(p[i + 1u] & 0x3Fu) << 12u) |
                            (uint32_t(p[i + 2u] & 0x3Fu) << 6u) | uint32_t(p[i + 3u] & 0x3Fu);
        if (cp < 0x10000u || cp > 0x10FFFFu) return false;
        cpOut = cp; szOut = 4u; return true;
    }
    return false;
}

inline bool writeAccents(const uint8_t *sp, uint32_t len, sacc::Writer &writer) {
    for (uint32_t pos = 0; pos < len;) {
        if (sp[pos] < 0x80u) {
            if (!writer.Byte(sp[pos++])) break;
        } else {
            uint32_t cp = 0u, sz = 1u;
            if (!decodeUtf8Strict(sp, pos, len, cp, sz)) return false;
            if (!writer.NonAscii(cp)) break;
            pos += sz;
        }
    }
    return true;
}

inline uint32_t decodeUtf8Loose(const uint8_t *p, uint32_t i, uint32_t len, uint32_t &szOut) {
    uint32_t cp = 0u;
    if (decodeUtf8Strict(p, i, len, cp, szOut)) return cp;
    szOut = 1u; return (p && i < len) ? uint32_t(p[i]) : 0u;
}

inline bool encodeUtf8Cp(int64_t cp, uint8_t out[4], uint32_t &lenOut) {
    if (cp < 0ll || cp > 0x10FFFFll || (cp >= 0xD800ll && cp <= 0xDFFFll)) { lenOut = 0u; return false; }
    const uint32_t u = uint32_t(cp);
    if (u <= 0x7Fu) { out[0] = uint8_t(u); lenOut = 1u; }
    else if (u <= 0x7FFu) { out[0] = uint8_t(0xC0u | (u >> 6u)); out[1] = uint8_t(0x80u | (u & 0x3Fu)); lenOut = 2u; }
    else if (u <= 0xFFFFu) { out[0] = uint8_t(0xE0u | (u >> 12u)); out[1] = uint8_t(0x80u | ((u >> 6u) & 0x3Fu)); out[2] = uint8_t(0x80u | (u & 0x3Fu)); lenOut = 3u; }
    else { out[0] = uint8_t(0xF0u | (u >> 18u)); out[1] = uint8_t(0x80u | ((u >> 12u) & 0x3Fu)); out[2] = uint8_t(0x80u | ((u >> 6u) & 0x3Fu)); out[3] = uint8_t(0x80u | (u & 0x3Fu)); lenOut = 4u; }
    return true;
}

inline bool graphemeBreakStateful(int32_t c1, int32_t c2, int32_t &state) {
    const uint8_t p1 = ugr::LookupGraphemeProps(c1), p2 = ugr::LookupGraphemeProps(c2);
    const uint8_t c1Bc = p1 & 0x1Fu, c2Bc = p2 & 0x1Fu;
    const uint8_t c1Icb = (p1 >> 5u) & 0x3u, c2Icb = (p2 >> 5u) & 0x3u;
    int32_t sBc = state & 0xFF, sIcb = state >> 8;
    if (sIcb == 0) {
        if (c1Icb == ugr::kIcbConsonant) sIcb = (c2Icb == ugr::kIcbLinker) ? 2 : ((c2Icb == ugr::kIcbExtend) ? 1 : 0);
    } else if (sIcb == 1) {
        if (c2Icb == ugr::kIcbLinker) sIcb = 2; else if (c2Icb != ugr::kIcbExtend) sIcb = 0;
    } else if (sIcb == 2) {
        if (c2Icb == ugr::kIcbConsonant) { state = ugr::kBcStart; return false; }
        if (c2Icb != ugr::kIcbExtend && c2Icb != ugr::kIcbLinker) sIcb = 0;
    }
    if (sBc == ugr::kBcStart) sBc = int32_t(c1Bc);
    bool gb = false;
    if (sBc == ugr::kBcExtPict && c2Bc == ugr::kBcZwj) sBc = ugr::kBcEZwg;
    else if (sBc == ugr::kBcExtPict && c2Bc == ugr::kBcExtend) {}
    else if (sBc == ugr::kBcRegionalIndicator && c2Bc == ugr::kBcRegionalIndicator) { state = ugr::kBcOther + (sIcb << 8); return false; }
    else {
        if (c1Bc == ugr::kBcCr && c2Bc == ugr::kBcLf) gb = false;
        else if (c1Bc == ugr::kBcControl || c1Bc == ugr::kBcCr || c1Bc == ugr::kBcLf ||
                 c2Bc == ugr::kBcControl || c2Bc == ugr::kBcCr || c2Bc == ugr::kBcLf) gb = true;
        else if ((c1Bc == ugr::kBcL && (c2Bc == ugr::kBcL || c2Bc == ugr::kBcV || c2Bc == ugr::kBcLv || c2Bc == ugr::kBcLvt)) ||
                 ((c1Bc == ugr::kBcLv || c1Bc == ugr::kBcV) && (c2Bc == ugr::kBcV || c2Bc == ugr::kBcT)) ||
                 ((c1Bc == ugr::kBcLvt || c1Bc == ugr::kBcT) && c2Bc == ugr::kBcT)) gb = false;
        else if (c2Bc == ugr::kBcExtend || c2Bc == ugr::kBcZwj || c2Bc == ugr::kBcSpacingMark || c1Bc == ugr::kBcPrepend) gb = false;
        else if (sBc == ugr::kBcEZwg && c2Bc == ugr::kBcExtPict) gb = false;
        else gb = true;
        sBc = gb ? ugr::kBcStart : int32_t(c2Bc);
        if (gb) sIcb = 0;
    }
    state = sBc + (sIcb << 8);
    return gb;
}

inline uint32_t nextGraphemeCluster(const uint8_t *p, uint32_t len, uint32_t start) {
    if (start >= len) return len;
    uint32_t cp = 0u, sz = 1u;
    const bool ok0 = decodeUtf8Strict(p, start, len, cp, sz);
    uint32_t pos = start + sz;
    if (!ok0) return pos;
    int32_t prev = int32_t(cp), state = 0;
    while (pos < len) {
        uint32_t ncp = 0u, nsz = 1u;
        if (!decodeUtf8Strict(p, pos, len, ncp, nsz) || graphemeBreakStateful(prev, int32_t(ncp), state)) break;
        pos += nsz; prev = int32_t(ncp);
    }
    return pos;
}

inline int64_t countGraphemes(const uint8_t *p, uint32_t len) {
    if (len == 0u) return 0ll;
    if (isAllAscii(p, len)) return int64_t(len);
    int64_t c = 0ll; uint32_t pos = 0u;
    while (pos < len) { pos = nextGraphemeCluster(p, len, pos); ++c; }
    return c;
}

inline int64_t findNeedle(const uint8_t *h, uint32_t hl, const uint8_t *n, uint32_t nl) {
    if (nl == 0u) return 0ll;
    if (nl > hl) return -1ll;
    for (uint32_t i = 0u; i + nl <= hl; ++i) {
        if (h[i] == n[0] && (nl == 1u || std::memcmp(h + i + 1u, n + 1u, nl - 1u) == 0)) return int64_t(i);
    }
    return -1ll;
}

// ---------------------------------------------------------------------------
// LIKE / ILIKE & GLOB Matchers
// ---------------------------------------------------------------------------

inline int matchSqlLike(const uint8_t *s, uint32_t slen, const uint8_t *p, uint32_t plen,
                        bool hasEsc, uint8_t esc, bool ci) {
    if (ci && ((hasEsc && esc >= 0x80u) || !isAllAscii(s, slen) || !isAllAscii(p, plen))) return -2;
    uint32_t si = 0u, pi = 0u, starP = 0xFFFFFFFFu, starS = 0u;
    while (si < slen) {
        if (pi < plen) {
            const uint8_t pc = ci ? asciiLower(p[pi]) : p[pi];
            if (hasEsc && pc == esc) {
                if (++pi == plen) return -1;
                if ((ci ? asciiLower(s[si]) : s[si]) == (ci ? asciiLower(p[pi]) : p[pi])) { ++pi; ++si; continue; }
            } else if (pc == '%') {
                while (pi < plen && p[pi] == '%') ++pi;
                if (pi == plen) return 1;
                starP = pi; starS = si; continue;
            } else if (pc == '_') {
                ++pi; ++si; if (!ci) while (si < slen && !isUtf8Lead(s[si])) ++si; continue;
            } else if ((ci ? asciiLower(s[si]) : s[si]) == pc) { ++pi; ++si; continue; }
        }
        if (starP != 0xFFFFFFFFu) {
            ++starS;
            if (!ci) while (starS < slen && !isUtf8Lead(s[starS])) ++starS;
            si = starS; pi = starP; continue;
        }
        return 0;
    }
    while (pi < plen && p[pi] == '%') ++pi;
    return (pi == plen) ? 1 : 0;
}

inline bool matchGlob(const uint8_t *str, uint32_t slen, const uint8_t *pat, uint32_t plen) {
    uint32_t sidx = 0u, pidx = 0u, starP = 0xFFFFFFFFu, starS = 0u;
    for (;;) {
        if (pidx < plen && pat[pidx] == '*') {
            while (pidx < plen && pat[pidx] == '*') ++pidx;
            if (pidx == plen) return true;
            starP = pidx; starS = sidx; continue;
        }
        bool matched = false; uint32_t nextP = pidx;
        if (sidx < slen && pidx < plen) {
            const uint8_t s = str[sidx], p = pat[pidx];
            if (p == '?') { matched = true; nextP = pidx + 1u; }
            else if (p == '\\') { if (pidx + 1u < plen && s == pat[pidx + 1u]) { matched = true; nextP = pidx + 2u; } }
            else if (p == '[') {
                uint32_t q = pidx + 1u;
                if (q < plen) {
                    const bool inv = (pat[q] == '!'); if (inv) ++q;
                    bool found = inv, closed = false; const uint32_t st = q;
                    while (q < plen) {
                        const uint8_t c = pat[q];
                        if (c == ']' && q > st) { closed = true; ++q; break; }
                        if (q + 1u == plen) break;
                        bool hit = false;
                        if (pat[q + 1u] == '-') {
                            if (q + 2u == plen) break;
                            hit = (static_cast<signed char>(s) >= static_cast<signed char>(c) &&
                                   static_cast<signed char>(s) <= static_cast<signed char>(pat[q + 2u]));
                            q += 3u;
                        } else { hit = (c == s); ++q; }
                        if (found == inv && hit) found = !inv;
                    }
                    if (closed && found) { matched = true; nextP = q; }
                }
            } else if (s == p) { matched = true; nextP = pidx + 1u; }
        }
        if (matched) { ++sidx; pidx = nextP; continue; }
        if (sidx == slen && pidx == plen) return true;
        if (starP != 0xFFFFFFFFu && starS < slen) { sidx = ++starS; pidx = starP; continue; }
        while (pidx < plen && pat[pidx] == '*') ++pidx;
        return (sidx == slen && pidx == plen);
    }
}

// ---------------------------------------------------------------------------
// Crypto Digests: RFC 1321 MD5, FIPS 180-4 SHA-256, FIPS 180-4 SHA-1
// ---------------------------------------------------------------------------

inline void writeBeWordsHex(const uint32_t *words, uint32_t nw, uint8_t *out) {
    static constexpr char kHex[17] = "0123456789abcdef";
    for (uint32_t w = 0u; w < nw; ++w)
        for (uint32_t i = 0u; i < 8u; ++i)
            out[(w << 3u) + i] = uint8_t(kHex[(words[w] >> ((7u - i) << 2u)) & 0xFu]);
}

struct Md5Ctx {
    uint32_t st[4] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u};
    uint8_t blk[64]{}; uint32_t filled = 0u; uint64_t total = 0ull;
    static uint32_t rotL(uint32_t x, uint32_t s) { return (x << s) | (x >> (32u - s)); }
    void transform(const uint8_t *b) {
        static constexpr uint32_t kK[64] = {
            0xd76aa478u,0xe8c7b756u,0x242070dbu,0xc1bdceeeu,0xf57c0fafu,0x4787c62au,0xa8304613u,0xfd469501u,
            0x698098d8u,0x8b44f7afu,0xffff5bb1u,0x895cd7beu,0x6b901122u,0xfd987193u,0xa679438eu,0x49b40821u,
            0xf61e2562u,0xc040b340u,0x265e5a51u,0xe9b6c7aau,0xd62f105du,0x02441453u,0xd8a1e681u,0xe7d3fbc8u,
            0x21e1cde6u,0xc33707d6u,0xf4d50d87u,0x455a14edu,0xa9e3e905u,0xfcefa3f8u,0x676f02d9u,0x8d2a4c8au,
            0xfffa3942u,0x8771f681u,0x6d9d6122u,0xfde5380cu,0xa4beea44u,0x4bdecfa9u,0xf6bb4b60u,0xbebfbc70u,
            0x289b7ec6u,0xeaa127fau,0xd4ef3085u,0x04881d05u,0xd9d4d039u,0xe6db99e5u,0x1fa27cf8u,0xc4ac5665u,
            0xf4292244u,0x432aff97u,0xab9423a7u,0xfc93a039u,0x655b59c3u,0x8f0ccc92u,0xffeff47du,0x85845dd1u,
            0x6fa87e4fu,0xfe2ce6e0u,0xa3014314u,0x4e0811a1u,0xf7537e82u,0xbd3af235u,0x2ad7d2bbu,0xeb86d391u
        };
        static constexpr uint8_t kS[16] = {7,12,17,22, 5,9,14,20, 4,11,16,23, 6,10,15,21};
        uint32_t m[16]; for (uint32_t i = 0u; i < 16u; ++i) m[i] = chash::ReadU32Le(b + (i << 2u));
        uint32_t a = st[0], bv = st[1], c = st[2], d = st[3];
        for (uint32_t i = 0u; i < 64u; ++i) {
            uint32_t f, g;
            if (i < 16u) { f = d ^ (bv & (c ^ d)); g = i; }
            else if (i < 32u) { f = c ^ (d & (bv ^ c)); g = (5u * i + 1u) & 15u; }
            else if (i < 48u) { f = bv ^ c ^ d; g = (3u * i + 5u) & 15u; }
            else { f = c ^ (bv | ~d); g = (7u * i) & 15u; }
            const uint32_t nxt = bv + rotL(a + f + kK[i] + m[g], kS[((i >> 4u) << 2u) | (i & 3u)]);
            a = d; d = c; c = bv; bv = nxt;
        }
        st[0] += a; st[1] += bv; st[2] += c; st[3] += d;
    }
    void finishWords(const uint8_t *p, uint32_t len, uint64_t &loLe, uint64_t &hiLe) {
        for (uint32_t i = 0u; i < len; ++i) { blk[filled++] = p[i]; ++total; if (filled == 64u) { transform(blk); filled = 0u; } }
        const uint64_t bits = total << 3u;
        blk[filled++] = 0x80u;
        if (filled > 56u) { while (filled < 64u) blk[filled++] = 0u; transform(blk); filled = 0u; }
        while (filled < 56u) blk[filled++] = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) blk[56u + i] = uint8_t((bits >> (i << 3u)) & 0xFFu);
        transform(blk);
        loLe = uint64_t(st[0]) | (uint64_t(st[1]) << 32u);
        hiLe = uint64_t(st[2]) | (uint64_t(st[3]) << 32u);
    }
    void finishHex32(const uint8_t *p, uint32_t len, uint8_t out[32]) {
        uint64_t lo = 0ull, hi = 0ull; finishWords(p, len, lo, hi);
        static constexpr char kHex[17] = "0123456789abcdef";
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint8_t b0 = uint8_t((lo >> (i << 3u)) & 0xFFu), b1 = uint8_t((hi >> (i << 3u)) & 0xFFu);
            out[i * 2u] = uint8_t(kHex[b0 >> 4u]); out[i * 2u + 1u] = uint8_t(kHex[b0 & 15u]);
            out[16u + i * 2u] = uint8_t(kHex[b1 >> 4u]); out[16u + i * 2u + 1u] = uint8_t(kHex[b1 & 15u]);
        }
    }
};

struct Sha256Ctx {
    uint32_t st[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    uint8_t blk[64]{}; uint32_t filled = 0u; uint64_t total = 0ull;
    static uint32_t rotR(uint32_t x, uint32_t s) { return (x >> s) | (x << (32u - s)); }
    void transform(const uint8_t *b) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t o = i << 2u;
            w[i] = (uint32_t(b[o]) << 24u) | (uint32_t(b[o + 1u]) << 16u) | (uint32_t(b[o + 2u]) << 8u) | uint32_t(b[o + 3u]);
        }
        for (uint32_t i = 16u; i < 64u; ++i)
            w[i] = w[i - 16u] + (rotR(w[i - 15u], 7u) ^ rotR(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u))
                 + w[i - 7u] + (rotR(w[i - 2u], 17u) ^ rotR(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u));
        uint32_t a = st[0], bv = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
        for (uint32_t i = 0u; i < 64u; ++i) {
            const uint32_t t1 = h + (rotR(e, 6u) ^ rotR(e, 11u) ^ rotR(e, 25u)) + ((e & f) ^ ((~e) & g)) + kK[i] + w[i];
            const uint32_t t2 = (rotR(a, 2u) ^ rotR(a, 13u) ^ rotR(a, 22u)) + ((a & bv) ^ (a & c) ^ (bv & c));
            h = g; g = f; f = e; e = d + t1; d = c; c = bv; bv = a; a = t1 + t2;
        }
        st[0] += a; st[1] += bv; st[2] += c; st[3] += d; st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }
    void finishHex64(const uint8_t *p, uint32_t len, uint8_t out[64]) {
        for (uint32_t i = 0u; i < len; ++i) { blk[filled++] = p[i]; ++total; if (filled == 64u) { transform(blk); filled = 0u; } }
        const uint64_t bits = total << 3u; blk[filled++] = 0x80u;
        if (filled > 56u) { while (filled < 64u) blk[filled++] = 0u; transform(blk); filled = 0u; }
        while (filled < 56u) blk[filled++] = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) blk[56u + i] = uint8_t((bits >> ((7u - i) << 3u)) & 0xFFu);
        transform(blk); writeBeWordsHex(st, 8u, out);
    }
};

struct Sha1Ctx {
    uint32_t h[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
    uint8_t buf[64]{}; uint32_t blen = 0u; uint64_t total = 0ull;
    static uint32_t rotL(uint32_t x, uint32_t n) { return (x << n) | (x >> (32u - n)); }
    void compress(const uint8_t b[64]) {
        uint32_t w[80];
        for (uint32_t i = 0u; i < 16u; ++i)
            w[i] = (uint32_t(b[i * 4u]) << 24u) | (uint32_t(b[i * 4u + 1u]) << 16u) | (uint32_t(b[i * 4u + 2u]) << 8u) | uint32_t(b[i * 4u + 3u]);
        for (uint32_t i = 16u; i < 80u; ++i) w[i] = rotL(w[i - 3u] ^ w[i - 8u] ^ w[i - 14u] ^ w[i - 16u], 1u);
        uint32_t a = h[0], bv = h[1], c = h[2], d = h[3], e = h[4];
        for (uint32_t i = 0u; i < 80u; ++i) {
            const uint32_t f = (i < 20u) ? ((bv & c) | ((~bv) & d)) : ((i < 40u || i >= 60u) ? (bv ^ c ^ d) : ((bv & c) | (bv & d) | (c & d)));
            const uint32_t k = (i < 20u) ? 0x5A827999u : ((i < 40u) ? 0x6ED9EBA1u : ((i < 60u) ? 0x8F1BBCDCu : 0xCA62C1D6u));
            const uint32_t tmp = rotL(a, 5u) + f + e + k + w[i];
            e = d; d = c; c = rotL(bv, 30u); bv = a; a = tmp;
        }
        h[0] += a; h[1] += bv; h[2] += c; h[3] += d; h[4] += e;
    }
    void push(uint8_t b) { buf[blen++] = b; ++total; if (blen == 64u) { compress(buf); blen = 0u; } }
    void finishHex40(const uint8_t *p, uint32_t len, uint8_t out[40]) {
        for (uint32_t i = 0u; i < len; ++i) push(p[i]);
        const uint64_t bits = total * 8ull; push(0x80u);
        while (blen != 56u) push(0x00u);
        for (int i = 7; i >= 0; --i) buf[blen++] = uint8_t((bits >> (uint32_t(i) * 8u)) & 0xFFu);
        compress(buf); writeBeWordsHex(h, 5u, out);
    }
};

// ---------------------------------------------------------------------------
// Unicode PikeVM Regex Engine (Mode 72)
// ---------------------------------------------------------------------------

namespace uni_re {
constexpr uint32_t kMaxInst = 128u, kMaxClasses = 16u, kMaxRanges = 32u;
constexpr uint32_t kMaxCaps = 10u, kMaxThreads = kMaxInst, kMaxRewrite = 256u;
enum OpMode : uint8_t { kMatches = 0u, kFullMatch = 1u, kExtract = 2u, kReplace = 3u, kExtractAllLen = 4u, kExtractAllExtract = 5u, kSplitLen = 6u, kSplitExtract = 7u };
enum InstOp : uint8_t { kMatch = 0u, kChar = 1u, kAny = 2u, kClass = 3u, kSplit = 4u, kJmp = 5u, kSave = 6u, kBol = 7u, kEol = 8u, kBot = 9u, kEot = 10u, kWordB = 11u, kNotWordB = 12u, kByte = 13u };
struct CpRange { uint32_t lo, hi; };
struct CharClass { uint8_t neg, numRanges, asciiFlags, pad; CpRange ranges[kMaxRanges]; };
struct Inst { uint8_t op, out1, out2, arg; uint32_t cp; };
struct Prog {
    uint16_t numInst = 0u, rewriteLen = 0u;
    uint8_t numClasses = 0u, numGroups = 1u, opMode = 0u, subOp = 0u;
    uint8_t globalRep = 0u, ci = 0u, dotNl = 0u, multiline = 0u, emptyPat = 0u, groupIdx = 0u;
    bool hasNotWordBoundary = false, hasByte = false;
    Inst inst[kMaxInst]{}; CharClass classes[kMaxClasses]{}; uint8_t rewrite[kMaxRewrite]{};
};

inline bool matchClass(const CharClass &cls, uint32_t cp, uint8_t ci) {
    bool hit = false;
    if (cls.asciiFlags) {
        const bool d = (cp >= '0' && cp <= '9'), w = tenzza::common::text::RegexWord(cp, ci != 0u),
                   s = tenzza::common::text::RegexSpace(cp);
        hit = ((cls.asciiFlags & 1u) && d) || ((cls.asciiFlags & 2u) && w) || ((cls.asciiFlags & 4u) && s) ||
              ((cls.asciiFlags & 8u) && !d) || ((cls.asciiFlags & 16u) && !w) || ((cls.asciiFlags & 32u) && !s);
    }
    for (uint8_t i = 0u; !hit && i < cls.numRanges; ++i) {
        const uint32_t lo = cls.ranges[i].lo, hi = cls.ranges[i].hi;
        hit = ci ? ucase::Re2CaseFoldMatchesRange(cp, lo, hi) : (cp >= lo && cp <= hi);
    }
    return cls.neg ? !hit : hit;
}

struct Compiler {
    const uint8_t *pat; uint32_t len, pos = 0u;
    Prog &prog; bool ok = true, litMode; uint8_t nextGroup = 1u;
    Compiler(const uint8_t *p, uint32_t l, Prog &pr, bool lm) : pat(p), len(l), prog(pr), litMode(lm) {}
    using Frag = tenzza::common::text::RegexFragment;
    bool quoted = false;

    uint8_t emit(uint8_t op, uint8_t o1 = 255u, uint8_t o2 = 255u, uint8_t arg = 0u, uint32_t cp = 0u) {
        if (!ok || prog.numInst >= kMaxInst) { ok = false; return 0u; }
        const uint8_t idx = uint8_t(prog.numInst++); prog.inst[idx] = Inst{op, o1, o2, arg, cp}; return idx;
    }
    void patch(const Frag &f, uint8_t target) { f.Patch(prog.inst, target); }

    Frag single(uint8_t pc) {
        const uint8_t op = prog.inst[pc].op;
        return Frag::Single(pc, op != kChar && op != kAny && op != kClass && op != kByte);
    }

    Frag concat(const Frag &a, const Frag &b) { return a.Concat(prog.inst, b); }

    Frag quantify(const Frag &f, uint8_t op, bool lazy) {
        return f.Quantify(prog.inst, op, lazy, [&](uint8_t a, uint8_t b) {
            return emit(kSplit, a, b);
        }, ok);
    }

    int addClass(const CharClass &cls) {
        if (prog.numClasses >= kMaxClasses) { ok = false; return 0; }
        const int idx = prog.numClasses++; prog.classes[idx] = cls; return idx;
    }
    uint32_t parseEsc(bool &is_class, uint8_t &mask, bool &is_op, uint8_t &op) {
        using E = tenzza::common::text::RegexEscape;
        const auto esc = tenzza::common::text::ReadRegexEscape(pat, len, pos);
        if (esc.kind == E::Invalid) ok = false;
        is_class = esc.kind == E::PerlClass;
        mask = is_class ? static_cast<uint8_t>(esc.value) : 0u;
        is_op = true;
        switch (esc.kind) {
        case E::BeginText: op = kBot; break;
        case E::EndText: op = kEot; break;
        case E::WordBoundary: op = kWordB; break;
        case E::NotWordBoundary: op = kNotWordB; break;
        case E::AnyByte: op = kByte; break;
        default: is_op = false; break;
        }
        return esc.value;
    }

    Frag parseClass() {
        CharClass cls{};
        if (pos < len && pat[pos] == '^') { cls.neg = 1u; ++pos; }
        bool first = true;
        auto pushR = [&](uint32_t lo, uint32_t hi) {
            if (lo > hi || cls.numRanges >= kMaxRanges) { ok = false; return; }
            cls.ranges[cls.numRanges++] = CpRange{lo, hi};
        };
        while (ok && pos < len) {
            if (pat[pos] == ']' && !first) { ++pos; return single(emit(kClass, 255u, 255u, uint8_t(addClass(cls)))); }
            first = false;
            if (pat[pos] == '[' && pos + 1u < len && pat[pos + 1u] == ':') {
                uint32_t ep = pos + 2u;
                while (ep + 1u < len && !(pat[ep] == ':' && pat[ep + 1u] == ']')) ++ep;
                if (ep + 1u >= len) { ok = false; break; }
                const uint32_t nl = ep - (pos + 2u); const char *nm = reinterpret_cast<const char *>(pat + pos + 2u);
                auto eq = [&](const char *s, uint32_t sl) { return nl == sl && std::memcmp(nm, s, sl) == 0; };
                if (eq("digit", 5u)) cls.asciiFlags |= 1u;
                else if (eq("space", 5u)) { cls.asciiFlags |= 4u; pushR('\v', '\v'); }
                else if (eq("word", 4u)) cls.asciiFlags |= 2u;
                else if (eq("lower", 5u)) pushR('a', 'z');
                else if (eq("upper", 5u)) pushR('A', 'Z');
                else if (eq("alpha", 5u)) { pushR('A', 'Z'); pushR('a', 'z'); }
                else if (eq("alnum", 5u)) { pushR('0', '9'); pushR('A', 'Z'); pushR('a', 'z'); }
                else if (eq("xdigit", 6u)) { pushR('0', '9'); pushR('A', 'F'); pushR('a', 'f'); }
                else { ok = false; break; }
                pos = ep + 2u; continue;
            }
            bool ic = false, ia = false; uint8_t cf = 0u, ao = 0u; uint32_t cp1 = 0u;
            if (pat[pos] == '\\') { ++pos; cp1 = parseEsc(ic, cf, ia, ao); if (!ok || ia) { ok = false; break; } if (ic) { cls.asciiFlags |= cf; continue; } }
            else { uint32_t st = 1u; cp1 = decodeUtf8Loose(pat, pos, len, st); pos += st; }
            if (pos + 1u < len && pat[pos] == '-' && pat[pos + 1u] != ']') {
                ++pos; bool ic2 = false, ia2 = false; uint8_t cf2 = 0u, ao2 = 0u; uint32_t cp2 = 0u;
                if (pat[pos] == '\\') { ++pos; cp2 = parseEsc(ic2, cf2, ia2, ao2); if (!ok || ic2 || ia2) { ok = false; break; } }
                else { uint32_t st = 1u; cp2 = decodeUtf8Loose(pat, pos, len, st); pos += st; }
                pushR(cp1, cp2);
            } else pushR(cp1, cp1);
        }
        ok = false; return Frag{};
    }
    Frag cloneFrag(uint8_t s0, uint8_t e0, const Frag &orig) {
        const uint8_t cnt = uint8_t(e0 - s0);
        if (!ok || prog.numInst + cnt > kMaxInst) { ok = false; return Frag{}; }
        const int32_t delta = int32_t(prog.numInst) - int32_t(s0);
        for (uint8_t i = 0u; i < cnt; ++i) {
            Inst ins = prog.inst[s0 + i];
            if (ins.out1 != 255u && ins.out1 >= s0 && ins.out1 < e0) ins.out1 = uint8_t(int32_t(ins.out1) + delta);
            if (ins.out2 != 255u && ins.out2 >= s0 && ins.out2 < e0) ins.out2 = uint8_t(int32_t(ins.out2) + delta);
            prog.inst[prog.numInst++] = ins;
        }
        Frag nf = orig; nf.start = uint8_t(int32_t(orig.start) + delta);
        for (uint8_t i = 0u; i < orig.num_out; ++i) { nf.out_patch[i] = uint8_t(int32_t(orig.out_patch[i]) + delta); }
        return nf;
    }
    Frag parseAtom() {
        if (!ok || pos >= len) return Frag{};
        if (quoted) {
            uint32_t step = 1u;
            const uint32_t cp = decodeUtf8Loose(pat, pos, len, step);
            pos += step;
            return single(emit(kChar, 255u, 255u, 0u, prog.ci ? ucase::Re2CaseFoldCanon(cp) : cp));
        }
        const uint8_t c = pat[pos];
        if (c == '(') {
            ++pos; bool cap = true;
            if (pos < len && pat[pos] == '?') { if (pos + 1u < len && pat[pos + 1u] == ':') { cap = false; pos += 2u; } else { ok = false; return Frag{}; } }
            uint8_t gid = 0u;
            if (cap) { if (nextGroup >= kMaxCaps) { ok = false; return Frag{}; } gid = nextGroup++; }
            Frag inner = parseAlt();
            if (!ok || pos >= len || pat[pos] != ')') { ok = false; return Frag{}; }
            ++pos;
            if (!cap) return inner;
            const uint8_t so = emit(kSave, 255u, 255u, uint8_t(gid * 2u)), sc = emit(kSave, 255u, 255u, uint8_t(gid * 2u + 1u));
            if (!ok) return Frag{};
            if (inner.num_out == 0u) prog.inst[so].out1 = sc; else { prog.inst[so].out1 = inner.start; patch(inner, sc); }
            Frag r = Frag::Single(sc, inner.nullable); r.start = so; return r;
        }
        if (c == '[') { ++pos; return parseClass(); }
        if (c == '.') { ++pos; return single(emit(kAny)); }
        if (c == '^') { ++pos; return single(emit(kBol)); }
        if (c == '$') { ++pos; return single(emit(kEol)); }
        if (c == '\\') {
            ++pos; bool ic = false, ia = false; uint8_t cf = 0u, ao = 0u;
            const uint32_t cp = parseEsc(ic, cf, ia, ao);
            if (!ok) return Frag{};
            if (ia) return single(emit(ao));
            if (ic) { CharClass cls{}; cls.asciiFlags = cf; return single(emit(kClass, 255u, 255u, uint8_t(addClass(cls)))); }
            return single(emit(kChar, 255u, 255u, 0u, prog.ci ? ucase::Re2CaseFoldCanon(cp) : cp));
        }
        uint32_t st = 1u; const uint32_t cp = decodeUtf8Loose(pat, pos, len, st); pos += st;
        return single(emit(kChar, 255u, 255u, 0u, prog.ci ? ucase::Re2CaseFoldCanon(cp) : cp));
    }
    Frag parseQuant() {
        const uint8_t b0 = uint8_t(prog.numInst); Frag f = parseAtom();
        if (!ok) return f;
        const uint8_t a0 = uint8_t(prog.numInst);
        tenzza::common::text::SkipRegexQuotes(pat, len, pos, quoted);
        if (quoted || pos >= len) return f;
        const uint8_t q = pat[pos];
        if (q == '*' || q == '+' || q == '?') {
            ++pos; const bool lazy = (pos < len && pat[pos] == '?'); if (lazy) ++pos;
            return quantify(f, q, lazy);
        }
        if (q == '{') {
            const uint32_t saveP = pos++; uint32_t mn = 0u, mx = 0u; bool hMin = false, hCom = false, hMax = false;
            while (pos < len && pat[pos] >= '0' && pat[pos] <= '9') { mn = mn * 10u + uint32_t(pat[pos++] - '0'); hMin = true; if (mn > 16u) { ok = false; return Frag{}; } }
            if (pos < len && pat[pos] == ',') { hCom = true; ++pos; while (pos < len && pat[pos] >= '0' && pat[pos] <= '9') { mx = mx * 10u + uint32_t(pat[pos++] - '0'); hMax = true; if (mx > 16u) { ok = false; return Frag{}; } } }
            if (!hMin || pos >= len || pat[pos] != '}') { pos = saveP; return f; }
            ++pos; const bool lazy = (pos < len && pat[pos] == '?'); if (lazy) ++pos;
            if (!hCom) { hMax = true; mx = mn; }
            if (hMax && mx < mn) { ok = false; return Frag{}; }
            if (mn == 0u && hMax && mx == 0u) { prog.numInst = b0; return Frag{}; }
            // X{m,} ends in X+ for m > 0. A separate X* could overwrite
            // the final mandatory capture with an empty match.
            const uint32_t prefix = (!hMax && mn) ? mn - 1u : mn;
            Frag res{};
            auto copy = [&](uint32_t i) { return i ? cloneFrag(b0, a0, f) : f; };
            for (uint32_t i = 0; ok && i < prefix; ++i) res = concat(res, copy(i));
            if (!hMax) return concat(res, quantify(copy(prefix), mn ? '+' : '*', lazy));
            for (uint32_t i = mn; ok && i < mx; ++i) res = concat(res, quantify(copy(i), '?', lazy));
            return res;
        }
        return f;
    }
    Frag parseSeq() {
        Frag acc{};
        while (ok && pos < len) {
            tenzza::common::text::SkipRegexQuotes(pat, len, pos, quoted);
            if (pos == len || (!quoted && (pat[pos] == '|' || pat[pos] == ')'))) break;
            Frag item = parseQuant();
            if (!ok) return Frag{};
            if (item.num_out != 0u) acc = concat(acc, item);
        }
        return acc;
    }
    Frag parseAlt() {
        Frag left = parseSeq();
        while (ok && pos < len && pat[pos] == '|') {
            ++pos; Frag right = parseSeq();
            if (!ok) return Frag{};
            if (left.num_out == 0u) left = single(emit(kJmp, 255u));
            if (right.num_out == 0u) right = single(emit(kJmp, 255u));
            const uint8_t sp = emit(kSplit, left.start, right.start);
            left.AppendOut(right, ok); left.start = sp;
        }
        return left;
    }
    bool compile() {
        const uint8_t s0 = emit(kSave, 255u, 255u, 0u);
        if (litMode) {
            Frag acc = single(s0);
            for (uint32_t p = 0u; ok && p < len; ) {
                uint32_t st = 1u; const uint32_t cp = decodeUtf8Loose(pat, p, len, st); p += st;
                acc = concat(acc, single(emit(kChar, 255u, 255u, 0u, prog.ci ? ucase::Re2CaseFoldCanon(cp) : cp)));
            }
            const uint8_t s1 = emit(kSave, 255u, 255u, 1u), m = emit(kMatch);
            prog.inst[s1].out1 = m; patch(acc, s1); prog.numGroups = 1u; return ok;
        }
        Frag body = parseAlt();
        if (!ok || pos != len) return false;
        const uint8_t s1 = emit(kSave, 255u, 255u, 1u), m = emit(kMatch);
        prog.inst[s1].out1 = m;
        if (body.num_out == 0u) prog.inst[s0].out1 = s1; else { prog.inst[s0].out1 = body.start; patch(body, s1); }
        prog.numGroups = nextGroup; return ok;
    }
};

inline bool compileProg(const char *pat, uint32_t patLen, const char *opts, uint32_t optsLen,
                        const char *rew, uint32_t rewLen, uint8_t opMode, uint8_t subOp, uint8_t grpIdx, Prog &out) {
    out = Prog{}; out.opMode = opMode; out.subOp = subOp; out.groupIdx = grpIdx; out.emptyPat = (patLen == 0u) ? 1u : 0u;
    bool lit = false;
    for (uint32_t i = 0u; i < optsLen; ++i) {
        switch (opts[i]) {
        case 'i': out.ci = 1u; break; case 'c': out.ci = 0u; break; case 's': out.dotNl = 1u; break;
        case 'p': out.dotNl = 0u; break; case 'm': out.multiline = 1u; break; case 'g': out.globalRep = 1u; break;
        case 'l': lit = true; break; default: return false;
        }
    }
    if (rewLen > kMaxRewrite || grpIdx >= kMaxCaps) return false;
    out.rewriteLen = uint16_t(rewLen);
    if (rewLen > 0u && rew) std::memcpy(out.rewrite, rew, rewLen);
    if (!Compiler(reinterpret_cast<const uint8_t *>(pat), patLen, out, lit).compile()) return false;
    for (uint32_t i = 0; i < out.numInst; ++i) {
        if (out.inst[i].op == kNotWordB) out.hasNotWordBoundary = true;
        if (out.inst[i].op == kByte) out.hasByte = true;
    }
    if (opMode == kReplace) {
        tenzza::common::text::PrepareRegexRewrite(out.rewrite, out.rewriteLen, out.numGroups, out.globalRep != 0u);
    }
    return true;
}

struct Thread { uint8_t pc, remaining; int32_t slots[kMaxCaps * 2u]; };

inline bool evalAssert(uint8_t op, const uint8_t *s, uint32_t pos, uint32_t len, uint8_t ml) {
    if (op == kBot) return pos == 0u;
    if (op == kEot) return pos == len;
    if (op == kBol) return pos == 0u || (ml && s[pos - 1u] == '\n');
    if (op == kEol) return pos == len || (ml && s[pos] == '\n');
    const bool pw = (pos > 0u) && tenzza::common::text::RegexWord(s[pos - 1u]), nw = (pos < len) && tenzza::common::text::RegexWord(s[pos]);
    return (op == kWordB) ? (pw != nw) : (pw == nw);
}

inline void addThread(const Prog &prog, const uint8_t *s, uint32_t pos, uint32_t len, uint8_t startPc,
                      const int32_t *baseSlots, uint32_t nslots, Thread *list, uint32_t &cnt, uint64_t vis[2], bool &ovf) {
    constexpr uint32_t kDfsCap = 2u * kMaxInst;
    uint8_t stkPc[kDfsCap]; int8_t stkSl[kDfsCap]; int32_t stkOld[kDfsCap]; uint32_t sp = 0u;
    int32_t curS[kMaxCaps * 2u]; std::memcpy(curS, baseSlots, nslots * sizeof(int32_t));
    auto push = [&](uint8_t pc, int8_t sl, int32_t oldV) { stkPc[sp] = pc; stkSl[sp] = sl; stkOld[sp] = oldV; ++sp; };
    push(startPc, -1, -1);
    while (sp > 0u) {
        --sp;
        if (stkSl[sp] >= 0) { curS[stkSl[sp]] = stkOld[sp]; continue; }
        const uint8_t pc = stkPc[sp];
        if (pc >= prog.numInst) continue;
        const uint64_t bit = 1ull << (pc & 63u);
        if (vis[pc >> 6u] & bit) continue;
        vis[pc >> 6u] |= bit;
        const Inst ins = prog.inst[pc];
        if (ins.op == kJmp) { if (sp < kDfsCap) push(ins.out1, -1, -1); else ovf = true; }
        else if (ins.op == kSplit) { if (sp + 2u <= kDfsCap) { push(ins.out2, -1, -1); push(ins.out1, -1, -1); } else ovf = true; }
        else if (ins.op == kSave) {
            if (sp + 2u <= kDfsCap) {
                if (ins.arg < nslots) { push(0u, int8_t(ins.arg), curS[ins.arg]); curS[ins.arg] = int32_t(pos); }
                push(ins.out1, -1, -1);
            } else ovf = true;
        } else if (ins.op >= kBol && ins.op <= kNotWordB) {
            if (evalAssert(ins.op, s, pos, len, prog.multiline)) { if (sp < kDfsCap) push(ins.out1, -1, -1); else ovf = true; }
        } else if (ins.op != kByte && ins.op != kMatch && pos < len && !isUtf8Lead(s[pos])) {
            continue;
        } else if (cnt < kMaxThreads) { list[cnt].pc = pc; list[cnt].remaining = 0; std::memcpy(list[cnt].slots, curS, nslots * sizeof(int32_t)); ++cnt; }
        else ovf = true;
    }
}

inline bool findMatch(const Prog &prog, const uint8_t *s, uint32_t len, uint32_t searchFrom,
                      bool fullMatch, int32_t *outSlots, uint32_t nslots, bool &ovf) {
    Thread cur[kMaxThreads], nxt[kMaxThreads]; uint32_t curN = 0u; int32_t initS[kMaxCaps * 2u];
    for (uint32_t i = 0u; i < nslots; ++i) initS[i] = -1;
    bool found = false; uint32_t pos = searchFrom; uint64_t vis[2]{};
    addThread(prog, s, pos, len, 0u, initS, nslots, cur, curN, vis, ovf);
    for (;;) {
        uint32_t width = 0u;
        const bool atEnd = pos >= len;
        const uint32_t cp = atEnd ? 0u : tenzza::common::text::DecodeRegexRune(s, pos, len, width);
        const uint32_t step = prog.hasByte ? 1u : width;
        uint32_t nxtN = 0u; uint64_t nvis[2]{};
        for (uint32_t t = 0u; t < curN; ++t) {
            const Inst ins = prog.inst[cur[t].pc];
            if (ins.op == kMatch) {
                if (!fullMatch || atEnd) { std::memcpy(outSlots, cur[t].slots, nslots * sizeof(int32_t)); found = true; break; }
                continue;
            }
            if (atEnd) continue;
            bool ok = cur[t].remaining || ins.op == kByte;
            if (!ok && cp != tenzza::common::text::kInvalidRegexRune) {
                if (ins.op == kChar) ok = (prog.ci ? ucase::Re2CaseFoldCanon(cp) : cp) == ins.cp;
                else if (ins.op == kAny) ok = prog.dotNl || cp != '\n';
                else if (ins.op == kClass) ok = matchClass(prog.classes[ins.arg], cp, prog.ci);
            }
            if (!ok) continue;
            if (prog.hasByte && ins.op != kByte &&
                tenzza::common::text::HoldRegexRune(cur[t], width, nxt, nxtN, ovf)) continue;
            addThread(prog, s, pos + step, len, ins.out1, cur[t].slots, nslots, nxt, nxtN, nvis, ovf);
        }
        if (atEnd) break;
        // A byte-based \B can match inside the codepoint after a word.
        // Preserve the higher priority threads already stored in nxt.
        if (!fullMatch && !found && prog.hasNotWordBoundary && step > 1u &&
            pos && tenzza::common::text::RegexWord(s[pos - 1u])) {
            vis[0] = vis[1] = 0;
            curN = 0;
            addThread(prog, s, pos + 1u, len, 0u, initS, nslots, cur, curN, vis, ovf);
            for (uint32_t t = 0; t < curN; ++t) {
                if (prog.inst[cur[t].pc].op != kMatch) continue;
                std::memcpy(outSlots, cur[t].slots, nslots * sizeof(int32_t));
                found = true;
                break;
            }
        }
        if (!fullMatch && !found) addThread(prog, s, pos + step, len, 0u, initS, nslots, nxt, nxtN, nvis, ovf);
        pos += step; curN = nxtN;
        // Unanchored assertions may become true at any later boundary.
        if (!curN && (found || fullMatch)) break;
        std::memcpy(cur, nxt, curN * sizeof(Thread));
    }
    return found;
}

inline uint64_t evalReplace(const Prog &prog, const uint8_t *s, uint32_t len, uint8_t *dst, bool &ovf) {
    const uint32_t nslots = uint32_t(prog.numGroups) * 2u; int32_t slots[kMaxCaps * 2u];
    tenzza::common::text::RegexReplaceWriter writer{s, len, dst};
    while (findMatch(prog, s, len, writer.pos, false, slots, nslots, ovf) && !ovf) {
        if (!writer.Consume(slots, prog.rewrite, prog.rewriteLen, prog.globalRep != 0u)) break;
    }
    return writer.Finish();
}

inline bool nextSplitPiece(const Prog &prog, const uint8_t *s, uint32_t len, uint32_t cur,
                           uint32_t &tokLen, uint32_t &delimLen, bool &ovf) {
    int32_t slots[kMaxCaps * 2u];
    if (!findMatch(prog, s + cur, len - cur, 0u, false, slots, uint32_t(prog.numGroups) * 2u, ovf) || ovf) return false;
    tokLen = uint32_t(slots[0]); delimLen = uint32_t(slots[1] - slots[0]);
    if (delimLen == 0u && tokLen == 0u) {
        uint32_t st = 1u; while (st < len - cur && !isUtf8Lead(s[cur + st])) ++st;
        tokLen = st; if (tokLen >= len - cur) return false;
    }
    return true;
}

inline int64_t countItems(const Prog &prog, const uint8_t *s, uint32_t len, bool isSplit, bool &ovf) {
    if (isSplit && prog.emptyPat) {
        if (len == 0u) return 1ll;
        int64_t c = 0ll;
        for (uint32_t p = 0u; p < len; ) { uint32_t st = 1u; while (p + st < len && !isUtf8Lead(s[p + st])) ++st; p += st; ++c; }
        return c;
    }
    int64_t cnt = 0ll;
    if (isSplit) {
        for (uint32_t cur = 0u, tl = 0u, dl = 0u; cur < len && nextSplitPiece(prog, s, len, cur, tl, dl, ovf); cur += tl + dl) ++cnt;
        return cnt + 1ll;
    }
    const uint32_t nslots = uint32_t(prog.numGroups) * 2u; int32_t slots[kMaxCaps * 2u];
    for (uint32_t sp = 0u; sp <= len; ) {
        if (!findMatch(prog, s, len, sp, false, slots, nslots, ovf) || ovf) break;
        const uint32_t me = uint32_t(slots[1]);
        const uint32_t g = 2u * prog.groupIdx;
        if (prog.subOp != 3u || (g + 1u < nslots && slots[g] >= 0 && slots[g + 1u] >= slots[g])) ++cnt;
        if (!tenzza::common::text::AdvanceExtractAll(s, len, me, sp)) break;
    }
    return cnt;
}

inline bool extractItem(const Prog &prog, const uint8_t *s, uint32_t len, bool isSplit,
                        int64_t idx1, uint32_t &relOff, uint32_t &outLen, bool &ovf) {
    relOff = 0u; outLen = 0u;
    if (idx1 == 0ll) return false;
    int64_t tgt = idx1 - 1ll;
    if (idx1 < 0ll) {
        const int64_t tot = countItems(prog, s, len, isSplit, ovf);
        if (ovf || idx1 < -tot) return false;
        tgt = tot + idx1; if (tgt < 0ll || tgt >= tot) return false;
    }
    if (isSplit && prog.emptyPat) {
        if (len == 0u) return tgt == 0ll;
        int64_t c = 0ll;
        for (uint32_t p = 0u; p < len; ) {
            uint32_t st = 1u; while (p + st < len && !isUtf8Lead(s[p + st])) ++st;
            if (c == tgt) { relOff = p; outLen = st; return true; }
            p += st; ++c;
        }
        return false;
    }
    int64_t curIdx = 0ll;
    if (isSplit) {
        uint32_t cur = 0u, tl = 0u, dl = 0u;
        while (cur < len && nextSplitPiece(prog, s, len, cur, tl, dl, ovf)) {
            if (curIdx == tgt) { relOff = cur; outLen = tl; return true; }
            ++curIdx; cur += tl + dl;
        }
        if (curIdx == tgt) { relOff = cur; outLen = len - cur; return true; }
        return false;
    }
    const uint32_t nslots = uint32_t(prog.numGroups) * 2u; int32_t slots[kMaxCaps * 2u];
    for (uint32_t sp = 0u; sp <= len; ) {
        if (!findMatch(prog, s, len, sp, false, slots, nslots, ovf) || ovf) break;
        const uint32_t me = uint32_t(slots[1]);
        if (curIdx == tgt || prog.subOp == 3u) {
            const uint32_t g = prog.groupIdx;
            if (g * 2u + 1u < nslots && slots[g * 2u] >= 0 && slots[g * 2u + 1u] >= slots[g * 2u]) {
                relOff = uint32_t(slots[g * 2u]); outLen = uint32_t(slots[g * 2u + 1u] - slots[g * 2u]); return true;
            }
            if (prog.subOp != 3u) return false;
        }
        ++curIdx;
        if (!tenzza::common::text::AdvanceExtractAll(s, len, me, sp)) break;
    }
    return false;
}
} // namespace uni_re

// ---------------------------------------------------------------------------
// Split / Path / Encode / Pad / Translate / Similarity Helpers
// ---------------------------------------------------------------------------

inline int64_t countSplitTokens(const uint8_t *s, uint32_t slen, bool dNull, const uint8_t *d, uint32_t dlen) {
    if (dNull || slen == 0u) return 1ll;
    if (dlen == 0u) {
        int64_t cnt = 0ll; for (uint32_t i = 0u; i < slen; ++i) if (isUtf8Lead(s[i])) ++cnt;
        return cnt > 0ll ? cnt : 1ll;
    }
    int64_t cnt = 1ll;
    for (uint32_t pos = 0u; pos + dlen <= slen; ) {
        const int64_t hit = findNeedle(s + pos, slen - pos, d, dlen);
        if (hit < 0ll) break;
        ++cnt; pos += uint32_t(hit) + dlen;
    }
    return cnt;
}

inline int64_t findSplitTokenPos(const uint8_t *s, uint32_t slen, bool dNull, const uint8_t *d, uint32_t dlen,
                                 const uint8_t *ndl, uint32_t nlen) {
    if (dNull) return (slen == nlen && (slen == 0u || std::memcmp(s, ndl, slen) == 0)) ? 1ll : 0ll;
    if (dlen == 0u) {
        if (slen == 0u) return (nlen == 0u) ? 1ll : 0ll;
        int64_t idx = 1ll;
        for (uint32_t pos = 0u; pos < slen; ++idx) {
            uint32_t nx = pos + 1u; while (nx < slen && !isUtf8Lead(s[nx])) ++nx;
            if (nx - pos == nlen && std::memcmp(s + pos, ndl, nlen) == 0) return idx;
            pos = nx;
        }
        return 0ll;
    }
    int64_t idx = 1ll; uint32_t pos = 0u;
    for (;; ++idx) {
        const int64_t h = (pos + dlen <= slen) ? findNeedle(s + pos, slen - pos, d, dlen) : -1ll;
        const uint32_t tl = (h < 0ll) ? (slen - pos) : uint32_t(h);
        if (tl == nlen && (tl == 0u || std::memcmp(s + pos, ndl, tl) == 0)) return idx;
        if (h < 0ll) return 0ll;
        pos += tl + dlen;
    }
}

inline bool extractSplitToken(const uint8_t *s, uint32_t slen, bool dNull, const uint8_t *d, uint32_t dlen,
                              int64_t idx, bool uHi, uint32_t &relOff, uint32_t &outLen) {
    relOff = 0u; outLen = 0u;
    if (uHi || idx == 0ll || idx == kDynI64Min) return false;
    int64_t tgt = idx;
    if (tgt < 0ll) {
        const int64_t tot = countSplitTokens(s, slen, dNull, d, dlen);
        tgt = tot + tgt + 1ll; if (tgt < 1ll || tgt > tot) return false;
    }
    if (dNull || slen == 0u) { if (tgt != 1ll) return false; outLen = slen; return true; }
    if (dlen == 0u) {
        int64_t cur = 1ll;
        for (uint32_t pos = 0u; pos < slen; ++cur) {
            uint32_t nx = pos + 1u; while (nx < slen && !isUtf8Lead(s[nx])) ++nx;
            if (cur == tgt) { relOff = pos; outLen = nx - pos; return true; }
            pos = nx;
        }
        return false;
    }
    int64_t cur = 1ll; uint32_t pos = 0u;
    for (;; ++cur) {
        const int64_t hit = (pos + dlen <= slen) ? findNeedle(s + pos, slen - pos, d, dlen) : -1ll;
        const uint32_t tl = (hit < 0ll) ? (slen - pos) : uint32_t(hit);
        if (cur == tgt) { relOff = pos; outLen = tl; return true; }
        if (hit < 0ll) return false;
        pos += tl + dlen;
    }
}

inline bool isPathSep(uint8_t c, uint32_t sk) { return (sk == 1u) ? (c == '/') : ((sk == 2u) ? (c == '\\') : (c == '/' || c == '\\')); }

inline uint32_t countPathParts(const uint8_t *p, uint32_t len, uint32_t sk) {
    if (len == 0u) return 0u;
    uint32_t cnt = 0u, i = 0u;
    if (isPathSep(p[0], sk)) { cnt = 1u; while (i < len && isPathSep(p[i], sk)) ++i; }
    while (i < len) { ++cnt; while (i < len && !isPathSep(p[i], sk)) ++i; while (i < len && isPathSep(p[i], sk)) ++i; }
    return cnt;
}

inline bool extractPathPart(const uint8_t *p, uint32_t len, uint32_t sk, int64_t idx1, uint32_t &relOff, uint32_t &outLen) {
    relOff = 0u; outLen = 0u;
    if (len == 0u || idx1 == 0ll) return false;
    const int64_t N = int64_t(countPathParts(p, len, sk));
    if (N == 0ll) return false;
    const int64_t tgt = (idx1 > 0ll) ? (idx1 <= N ? idx1 - 1ll : -1ll) : (idx1 >= -N ? N + idx1 : -1ll);
    if (tgt < 0ll || tgt >= N) return false;
    uint32_t cur = 0u, i = 0u;
    if (isPathSep(p[0], sk)) {
        if (cur == uint32_t(tgt)) { relOff = 0u; outLen = 1u; return true; }
        ++cur; while (i < len && isPathSep(p[i], sk)) ++i;
    }
    while (i < len) {
        const uint32_t st = i; while (i < len && !isPathSep(p[i], sk)) ++i;
        if (cur == uint32_t(tgt)) { relOff = st; outLen = i - st; return true; }
        ++cur; while (i < len && isPathSep(p[i], sk)) ++i;
    }
    return false;
}

inline int32_t hexNib(uint8_t c) {
    return (c >= '0' && c <= '9') ? (c - '0') : ((c >= 'a' && c <= 'f') ? (c - 'a' + 10) : ((c >= 'A' && c <= 'F') ? (c - 'A' + 10) : -1));
}
inline int32_t b64Val(uint8_t c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    return (c == '+') ? 62 : ((c == '/') ? 63 : -1);
}
inline bool isUrlUnreserved(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~';
}
inline bool feedUtf8Byte(uint8_t b, uint32_t &need, uint8_t &lead) {
    if (need == 0u) {
        if (b < 0x80u) return true;
        if (b >= 0xC2u && b <= 0xDFu) { need = 1u; lead = b; return true; }
        if (b >= 0xE0u && b <= 0xEFu) { need = 2u; lead = b; return true; }
        if (b >= 0xF0u && b <= 0xF4u) { need = 3u; lead = b; return true; }
        return false;
    }
    if ((b & 0xC0u) != 0x80u) return false;
    if (lead != 0u) {
        if ((lead == 0xE0u && b < 0xA0u) || (lead == 0xEDu && b >= 0xA0u) ||
            (lead == 0xF0u && b < 0x90u) || (lead == 0xF4u && b > 0x8Fu)) return false;
        lead = 0u;
    }
    --need; return true;
}
inline bool isValidUtf8(const uint8_t *p, uint32_t len) {
    uint32_t need = 0u; uint8_t lead = 0u;
    for (uint32_t i = 0u; i < len; ++i) if (!feedUtf8Byte(p[i], need, lead)) return false;
    return need == 0u;
}
inline bool needsQuoteMeta(uint8_t c) {
    return c < 0x80u && !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_');
}
inline void padCountUtf8(uint64_t targetCps, const uint8_t *p, uint32_t len, uint32_t &bytesOut, uint64_t &cpsOut) {
    uint32_t nb = 0u; uint64_t nc = 0ull;
    while (nc < targetCps && nb < len) { uint32_t st = 1u; (void)decodeUtf8Loose(p, nb, len, st); nb += st; ++nc; }
    bytesOut = nb; cpsOut = nc;
}
inline uint8_t translateLookup(uint32_t cp, const uint8_t *fp, uint32_t fl, const uint8_t *tp, uint32_t tl,
                               const uint8_t *&repPtr, uint32_t &repLen) {
    for (uint32_t fi = 0u, ti = 0u; fi < fl; ) {
        uint32_t fs = 1u, ts = 0u; const uint32_t fcp = decodeUtf8Loose(fp, fi, fl, fs);
        if (ti < tl) (void)decodeUtf8Loose(tp, ti, tl, ts);
        if (fcp == cp) { if (ts > 0u) { repPtr = tp + ti; repLen = ts; return 1u; } return 2u; }
        fi += fs; ti += ts;
    }
    return 0u;
}

inline void sliceGraphemeRange(const uint8_t *p, uint32_t slen, int64_t sg, int64_t eg, uint32_t &relOff, uint32_t &outLen) {
    uint32_t pos = 0u, bs = 0xFFFFFFFFu, be = slen; int64_t cur = 0ll;
    while (pos < slen) {
        if (cur == sg) bs = pos;
        else if (cur == eg) { be = pos; break; }
        pos = nextGraphemeCluster(p, slen, pos); ++cur;
    }
    if (bs != 0xFFFFFFFFu && bs < be) { relOff = bs; outLen = be - bs; }
}

inline void computeGraphemeSubstr(const uint8_t *p, uint32_t slen, int64_t off, int64_t length, bool hasLen,
                                  uint32_t &relOff, uint32_t &outLen, bool &rErr) {
    relOff = 0u; outLen = 0u; rErr = false;
    const int64_t effLen = hasLen ? length : kSubstrMaxBound;
    if (off < kSubstrMinBound || off > kSubstrMaxBound || effLen < kSubstrMinBound || effLen > kSubstrMaxBound) { rErr = true; return; }
    if (slen == 0u || effLen == 0ll) return;
    auto startEnd = [](int64_t sz, int64_t o, int64_t l, int64_t &s, int64_t &e) {
        if (l == 0ll) return false;
        if (o > 0ll) s = std::min<int64_t>(o - 1ll, sz);
        else if (o < 0ll) s = std::max<int64_t>(0ll, sz + o);
        else { s = 0ll; if (--l <= 0ll) return false; }
        if (l > 0ll) e = std::min<int64_t>(s + l, sz);
        else { e = s; s = std::max<int64_t>(0ll, s + l); }
        return s < e;
    };
    int64_t sg = 0ll, eg = 0ll;
    if (!startEnd(int64_t(slen), off, effLen, sg, eg)) return;
    if (isAllAscii(p, uint32_t(std::min<int64_t>(eg + 1ll, int64_t(slen))))) { relOff = uint32_t(sg); outLen = uint32_t(eg - sg); return; }
    if (off < 0ll && !startEnd(countGraphemes(p, slen), off, effLen, sg, eg)) return;
    sliceGraphemeRange(p, slen, sg, eg, relOff, outLen);
}

inline void computeGraphemeLeftRight(const uint8_t *p, uint32_t slen, int64_t n, bool uHi, bool isRight,
                                     uint32_t &relOff, uint32_t &outLen) {
    relOff = 0u; outLen = 0u;
    if (slen == 0u) return;
    const int64_t tot = countGraphemes(p, slen);
    int64_t take = uHi ? tot : ((n >= 0ll) ? std::min(n, tot) : ((n == kDynI64Min) ? 0ll : (isRight ? (tot - std::min(-n, tot)) : std::max<int64_t>(0ll, tot + n))));
    if (take <= 0ll) return;
    const int64_t sg = isRight ? (tot - take) : 0ll, eg = sg + take;
    if (isAllAscii(p, slen)) { relOff = uint32_t(sg); outLen = uint32_t(take); return; }
    sliceGraphemeRange(p, slen, sg, eg, relOff, outLen);
}

inline uint32_t formatIntBase(uint64_t lo, uint64_t hi, bool is128, uint32_t shift, uint8_t *dst) {
    static constexpr char kHex[17] = "0123456789ABCDEF";
    const uint32_t mask = (1u << shift) - 1u;
    if (lo == 0ull && (!is128 || hi == 0ull)) { if (dst) dst[0] = '0'; return 1u; }
    uint8_t tmp[128]; uint32_t n = 0u;
    if (!is128 || hi == 0ull) { for (uint64_t x = lo; x; x >>= shift) tmp[n++] = uint8_t(kHex[x & mask]); }
    else {
        uint64_t x = lo; for (uint32_t i = 0u; i < 64u / shift; ++i) { tmp[n++] = uint8_t(kHex[x & mask]); x >>= shift; }
        for (uint64_t y = hi; y; y >>= shift) tmp[n++] = uint8_t(kHex[y & mask]);
    }
    if (dst) for (uint32_t i = 0u; i < n; ++i) dst[i] = tmp[n - 1u - i];
    return n;
}

inline double evalJaroCore(const uint8_t *s1, uint32_t l1, const uint8_t *s2, uint32_t l2,
                           bool winkler, double cutoff, bool &unsup) {
    if (l1 == 0u || l2 == 0u) return 0.0;
    if (l1 > 512u || l2 > 512u) { unsup = true; return 0.0; }
    if (l1 == l2 && std::memcmp(s1, s2, l1) == 0) return (1.0 >= cutoff) ? 1.0 : 0.0;
    const uint32_t maxL = std::max(l1, l2), bound = (maxL >= 2u) ? (maxL / 2u - 1u) : 0u;
    uint64_t f1[8]{}, f2[8]{}; uint32_t matches = 0u;
    for (uint32_t i = 0u; i < l1; ++i) {
        const uint32_t lo = (i > bound) ? (i - bound) : 0u, hi = std::min(i + bound + 1u, l2);
        for (uint32_t j = lo; j < hi; ++j) {
            if (!((f2[j >> 6u] >> (j & 63u)) & 1ull) && s2[j] == s1[i]) {
                f1[i >> 6u] |= (1ull << (i & 63u)); f2[j >> 6u] |= (1ull << (j & 63u)); ++matches; break;
            }
        }
    }
    if (matches == 0u) return 0.0;
    uint32_t halfTr = 0u, k = 0u;
    for (uint32_t i = 0u; i < l1; ++i) {
        if (!((f1[i >> 6u] >> (i & 63u)) & 1ull)) continue;
        while (!((f2[k >> 6u] >> (k & 63u)) & 1ull)) ++k;
        if (s1[i] != s2[k]) ++halfTr;
        ++k;
    }
    const double dm = double(matches);
    double sim = ((dm / double(l1)) + (dm / double(l2)) + ((dm - double(halfTr / 2u)) / dm)) / 3.0;
    if (winkler && sim > 0.7) {
        uint32_t pfx = 0u; const uint32_t maxP = std::min<uint32_t>(4u, std::min(l1, l2));
        while (pfx < maxP && s1[pfx] == s2[pfx]) ++pfx;
        sim += double(pfx) * 0.1 * (1.0 - sim);
    }
    return (sim >= cutoff) ? sim : 0.0;
}

template <typename MeasureFn, typename WriteFn>
int32_t runVarcharOp(uint64_t rows, TenzzaColumnView *dstOut, MeasureFn &&measureRow, WriteFn &&writeRow) {
    resetOut(dstOut, TENZZA_DTYPE_VARCHAR);
    if (rows == 0ull) return finalizeEmptyVarchar(dstOut);
    const size_t mw = size_t((rows + 63ull) / 64ull);
    DevBuf offsBuf, lensBuf, validBuf;
    if (!offsBuf.alloc((size_t(rows) + 1u) * 4u) || !lensBuf.alloc(size_t(rows) * 4u) ||
        !validBuf.alloc(mw * 8u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    std::memset(validBuf.ptr, 0, mw * 8u);
    auto *offs = static_cast<uint32_t *>(offsBuf.ptr);
    auto *lens = static_cast<uint32_t *>(lensBuf.ptr);
    auto *vbits = static_cast<uint64_t *>(validBuf.ptr);
    bool anyNull = false; uint64_t totalBytes = 0ull; offs[0] = 0u;
    for (uint64_t r = 0ull; r < rows; ++r) {
        uint32_t outLen = 0u; bool valid = false;
        const int32_t rc = measureRow(r, outLen, valid);
        if (rc != TENZZA_STRING_OK) return rc;
        if (!valid) { anyNull = true; outLen = 0u; } else vbits[r >> 6u] |= (1ull << (r & 63u));
        if (totalBytes + uint64_t(outLen) > kMaxOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        lens[r] = outLen; totalBytes += uint64_t(outLen); offs[r + 1u] = uint32_t(totalBytes);
    }
    DevBuf dataBuf;
    if (totalBytes > 0ull) {
        if (!dataBuf.alloc(size_t(totalBytes))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        auto *dstChars = static_cast<uint8_t *>(dataBuf.ptr);
        for (uint64_t r = 0ull; r < rows; ++r) if (lens[r] > 0u) writeRow(r, dstChars + offs[r], lens[r]);
    }
    dstOut->d_data = totalBytes > 0ull ? dataBuf.release() : nullptr;
    dstOut->d_offs = static_cast<uint32_t *>(offsBuf.release());
    dstOut->d_lens = static_cast<uint32_t *>(lensBuf.release());
    if (anyNull) { dstOut->d_valid_bits = static_cast<uint64_t *>(validBuf.release()); dstOut->has_nulls = 1u; }
    dstOut->row_count = rows; dstOut->byte_count = totalBytes;
    return TENZZA_STRING_OK;
}

// ---------------------------------------------------------------------------
// Sub-Dispatchers for HASH_MULTI(49), REGEXP_UNICODE(72), SIMILARITY(76)
// ---------------------------------------------------------------------------

int32_t evalHashMulti(const TenzzaColumnView *inputs, uint32_t opIn, const char *tags,
                      uint32_t tagLen, const uint64_t *fb, uint64_t fr, TenzzaColumnView *dstOut) {
    resetOut(dstOut, TENZZA_DTYPE_U64);
    if (opIn == 0u || opIn > chash::kTupleHashInputs) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (tags && tagLen < opIn) return TENZZA_STRING_ERR_INVALID_ARG;
    bool anyPending = fb && ::m8::isPtrPending(fb);
    std::vector<uint8_t> tagVec(opIn); std::vector<StrReader> strR(opIn); std::vector<FlatReader> flatR(opIn);
    std::vector<chash::SequenceHashes> sequences(opIn);
    uint64_t rows = fr; bool anyZero = false;
    for (uint32_t i = 0u; i < opIn; ++i) {
        tagVec[i] = tags ? uint8_t(tags[i]) : (inputs[i].dtype == TENZZA_DTYPE_VARCHAR ? 1u : 0u);
        if (inputs[i].row_count == 0ull) anyZero = true;
        rows = std::max(rows, inputs[i].row_count);
        if (tagVec[i] == chash::kTupleHashPrefix && (i || inputs[i].dtype != TENZZA_DTYPE_U64))
            return TENZZA_STRING_ERR_INVALID_ARG;
        if (tagVec[i] == chash::kTupleHashSequence) {
            if (!sequences[i].Bind(inputs[i])) return TENZZA_STRING_ERR_INVALID_ARG;
            anyPending = true;
            continue;
        }
        if (tagVec[i] == 4u) continue;
        if (tagVec[i] == 1u) { if (!strR[i].init(inputs[i], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG; }
        else if (!flatR[i].init(inputs[i], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (anyZero || rows == 0ull) return TENZZA_STRING_OK;
    if (fb && fr != rows) return TENZZA_STRING_ERR_INVALID_ARG;
    for (uint32_t i = 0u; i < opIn; ++i) {
        if (badBroadcast(inputs[i].row_count, rows)) return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    DevBuf data;
    if (!data.alloc(size_t(rows) * sizeof(uint64_t))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    auto *out = static_cast<uint64_t *>(data.ptr);

    auto hashOne = [&](uint32_t k, uint64_t r) -> uint64_t {
        const uint8_t tg = tagVec[k];
        if (tg == 4u) return chash::kDuckDbNullHash;
        if (tg == 1u) {
            const uint8_t *sp = nullptr; uint32_t sl = 0u;
            return strR[k].read(r, sp, sl) ? chash::DuckDbHashBytes64(sp, sl) : chash::kDuckDbNullHash;
        }
        uint64_t idx = 0ull;
        if (!flatR[k].resolveRow(r, idx)) return chash::kDuckDbNullHash;
        const void *dp = flatR[k].view.d_data;
        if (tg == chash::kTupleHashPrefix) return static_cast<const uint64_t *>(dp)[idx];
        if (tg == 5u) return chash::MurmurHash64(uint64_t(uint32_t(int16_t(static_cast<const int64_t *>(dp)[idx]))));
        if (tg == 6u) return chash::MurmurHash64(uint64_t(uint32_t(int32_t(static_cast<const int64_t *>(dp)[idx]))));
        if (tg == 2u) { const TenzzaI128 v = static_cast<const TenzzaI128 *>(dp)[idx]; return chash::MurmurHash64(v.lo) ^ chash::MurmurHash64(uint64_t(v.hi) ^ (1ull << 63u)); }
        if (tg == 3u) {
            const TenzzaI128 b = static_cast<const TenzzaI128 *>(dp)[idx];
            const int64_t up = int64_t(uint64_t(b.hi) >> 32u);
            int64_t mo = (b.hi < 0) ? (up - 4294967296ll) : up, da = int64_t(uint32_t(b.hi)) - 2147483648ll;
            int64_t mi = int64_t(b.lo ^ (1ull << 63u));
            const int64_t exD = mi / 86400000000ll; mi -= exD * 86400000000ll; da += exD;
            const int64_t exM = da / 30ll; da -= exM * 30ll; mo += exM;
            return chash::MurmurHash64(uint64_t(da)) ^ chash::MurmurHash64(uint64_t(mo)) ^ chash::MurmurHash64(uint64_t(mi));
        }
        switch (flatR[k].view.dtype) {
        case TENZZA_DTYPE_BOOL:
        case TENZZA_DTYPE_I8: return chash::MurmurHash64(uint64_t(uint32_t(static_cast<const int8_t *>(dp)[idx])));
        case TENZZA_DTYPE_I16: return chash::MurmurHash64(uint64_t(uint32_t(static_cast<const int16_t *>(dp)[idx])));
        case TENZZA_DTYPE_I32: return chash::MurmurHash64(uint64_t(uint32_t(static_cast<const int32_t *>(dp)[idx])));
        case TENZZA_DTYPE_I64: return chash::MurmurHash64(uint64_t(static_cast<const int64_t *>(dp)[idx]));
        case TENZZA_DTYPE_U8: return chash::MurmurHash64(uint64_t(static_cast<const uint8_t *>(dp)[idx]));
        case TENZZA_DTYPE_U16: return chash::MurmurHash64(uint64_t(static_cast<const uint16_t *>(dp)[idx]));
        case TENZZA_DTYPE_U32: return chash::MurmurHash64(uint64_t(static_cast<const uint32_t *>(dp)[idx]));
        case TENZZA_DTYPE_U64: return chash::MurmurHash64(static_cast<const uint64_t *>(dp)[idx]);
        case TENZZA_DTYPE_F32: return chash::MurmurHash64(uint64_t(sem::FloatToBits(sem::CanonicalizeF32(static_cast<const float *>(dp)[idx]))));
        case TENZZA_DTYPE_F64: return chash::MurmurHash64(sem::DoubleToBits(sem::CanonicalizeF64(static_cast<const double *>(dp)[idx])));
        case TENZZA_DTYPE_I128: { const TenzzaI128 v = static_cast<const TenzzaI128 *>(dp)[idx]; return chash::MurmurHash64(v.lo) ^ chash::MurmurHash64(uint64_t(v.hi)); }
        default: return chash::kDuckDbNullHash;
        }
    };
    for (uint64_t r = 0ull; r < rows; ++r) {
        if (!bitValid(fb, r)) { out[r] = 0ull; continue; }
        uint64_t h = 0;
        for (uint32_t k = 0; k < opIn; ++k) {
            if (tagVec[k] == chash::kTupleHashSequence) {
                if (!sequences[k].Fold(inputs[k].row_count == 1u ? 0u : r, !k, h, ::m8::cancelled)) {
                    if (::m8::cancelled()) return TENZZA_ERR_CANCELLED;
                    return TENZZA_STRING_ERR_INVALID_ARG;
                }
            } else {
                const uint64_t value = hashOne(k, r);
                h = k ? chash::DuckDbCombineHash64(h, value) : value;
            }
        }
        out[r] = h;
    }
    dstOut->d_data = data.release(); dstOut->row_count = rows;
    return TENZZA_STRING_OK;
}

int32_t evalRegexUnicode(const TenzzaColumnView *inputs, uint32_t opIn, const char *payload, uint32_t payloadLen,
                         const uint64_t *fb, uint64_t fr, TenzzaColumnView *dstOut) {
    if (!payload || payloadLen < 8u) return TENZZA_STRING_ERR_INVALID_ARG;
    const auto *hb = reinterpret_cast<const uint8_t *>(payload);
    const uint8_t opMode = hb[0], subOp = hb[1], grpIdx = hb[2];
    const uint32_t optsLen = hb[3], patLen = uint32_t(hb[4]) | (uint32_t(hb[5]) << 8u), rewLen = uint32_t(hb[6]) | (uint32_t(hb[7]) << 8u);
    if (8u + patLen + optsLen + rewLen > payloadLen) return TENZZA_STRING_ERR_INVALID_ARG;
    uni_re::Prog prog{};
    if (!uni_re::compileProg(payload + 8u, patLen, payload + 8u + patLen, optsLen,
                             payload + 8u + patLen + optsLen, rewLen, opMode, subOp, grpIdx, prog)) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    bool anyPending = fb && ::m8::isPtrPending(fb);
    StrReader src;
    if (!src.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
    uint64_t rows = std::max(src.rowCount, fr);

    if (opMode == uni_re::kMatches || opMode == uni_re::kFullMatch ||
        opMode == uni_re::kExtractAllLen || opMode == uni_re::kSplitLen) {
        const int32_t outDt = (opMode <= uni_re::kFullMatch) ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_I64;
        resetOut(dstOut, outDt);
        if (opIn != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        if (src.rowCount == 0ull || rows == 0ull) return TENZZA_STRING_OK;
        if (badBroadcast(src.rowCount, rows) || (fb && fr != rows)) return TENZZA_STRING_ERR_INVALID_ARG;
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        FixedOut fo;
        if (!fo.init(rows, outDt == TENZZA_DTYPE_I64 ? 8u : 1u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        for (uint64_t r = 0ull; r < rows; ++r) {
            const uint8_t *sp = nullptr; uint32_t sl = 0u;
            if (!bitValid(fb, r) || !src.read(r, sp, sl)) { fo.anyNull = true; continue; }
            bool ovf = false;
            if (opMode <= uni_re::kFullMatch) {
                int32_t slots[uni_re::kMaxCaps * 2u];
                const bool m = uni_re::findMatch(prog, sp, sl, 0u, opMode == uni_re::kFullMatch, slots, 2u, ovf);
                if (ovf) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                fo.as<uint8_t>()[r] = m ? 1u : 0u;
            } else {
                const int64_t c = uni_re::countItems(prog, sp, sl, opMode == uni_re::kSplitLen, ovf);
                if (ovf) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                fo.as<int64_t>()[r] = c;
            }
            fo.setValid(r);
        }
        return fo.finish(dstOut, rows);
    }

    const bool needIdx = ((opMode == uni_re::kExtractAllExtract || opMode == uni_re::kSplitExtract) && subOp == 0u);
    FlatReader idxR;
    if (needIdx) {
        if (opIn != 2u || !idxR.init(inputs[1], anyPending) || !isIntDtype(idxR.view.dtype)) return TENZZA_STRING_ERR_INVALID_ARG;
        if (idxR.rowCount == 0ull) return finalizeEmptyVarchar(dstOut);
        rows = std::max(rows, idxR.rowCount);
    } else if (opIn != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
    if (src.rowCount == 0ull || rows == 0ull) return finalizeEmptyVarchar(dstOut);
    if (badBroadcast(src.rowCount, rows) || (needIdx && badBroadcast(idxR.rowCount, rows)) || (fb && fr != rows)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    std::vector<uint32_t> rels(opMode == uni_re::kReplace ? 0u : size_t(rows), 0u);
    return runVarcharOp(rows, dstOut,
        [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
            const uint8_t *sp = nullptr; uint32_t sl = 0u;
            int64_t iv = (subOp == 1u || subOp == 3u) ? 1ll : ((subOp == 2u) ? -1ll : 0ll); bool hi = false;
            if (!bitValid(fb, r) || (needIdx && (!idxR.readInt(r, iv, hi) || hi)) || !src.read(r, sp, sl)) {
                valid = false; return TENZZA_STRING_OK;
            }
            bool ovf = false;
            if (opMode == uni_re::kExtract) {
                valid = true;
                const uint32_t ns = uint32_t(prog.numGroups) * 2u; int32_t slots[uni_re::kMaxCaps * 2u];
                if (uni_re::findMatch(prog, sp, sl, 0u, false, slots, ns, ovf)) {
                    const uint32_t g = prog.groupIdx;
                    if (g * 2u + 1u < ns && slots[g * 2u] >= 0 && slots[g * 2u + 1u] >= slots[g * 2u]) {
                        rels[size_t(r)] = uint32_t(slots[g * 2u]); outLen = uint32_t(slots[g * 2u + 1u] - slots[g * 2u]);
                    }
                }
            } else if (opMode == uni_re::kReplace) {
                valid = true;
                const uint64_t repLen = uni_re::evalReplace(prog, sp, sl, nullptr, ovf);
                if (!ovf && repLen > kMaxOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
                outLen = uint32_t(repLen);
            } else {
                valid = uni_re::extractItem(prog, sp, sl, opMode == uni_re::kSplitExtract, iv, rels[size_t(r)], outLen, ovf);
            }
            return ovf ? TENZZA_STRING_ERR_UNSUPPORTED_OP : TENZZA_STRING_OK;
        },
        [&](uint64_t r, uint8_t *dp, uint32_t len) {
            const uint8_t *sp = nullptr; uint32_t sl = 0u; (void)src.read(r, sp, sl);
            if (opMode == uni_re::kReplace) { bool ovf = false; (void)uni_re::evalReplace(prog, sp, sl, dp, ovf); }
            else std::memcpy(dp, sp + rels[size_t(r)], len);
        });
}

struct StrTextColDesc { uint64_t data, offs, lens, valid, codes, dictValid, indexedIds; uint32_t isDict, dictCard, isScalar, isConstNull, hasIndexed, pad; };
struct StrTextNumDesc { uint64_t data, valid, indexedIds; uint32_t dtype, isScalar, isConstNull, hasIndexed; };
struct StrTextFixedCfg { uint32_t rows, op, subArg, hasFilter, hasS1, hasS2, hasNum, pad; StrTextColDesc s0, s1, s2; StrTextNumDesc n0; };
struct StrTextSliceCfg { uint32_t rows, op, subArg, hasFilter, hasS1, hasI1, hasI2, pad; StrTextColDesc s0, s1; StrTextNumDesc i1, i2; };
struct StrTextGenCfg { uint32_t rows, op, subArg, hasFilter, hasS1, hasS2, hasN0, hasN1, hasN2, pad; StrTextColDesc s0, s1, s2; StrTextNumDesc n0, n1, n2; };
static_assert(sizeof(StrTextColDesc) == 80u && sizeof(StrTextNumDesc) == 40u &&
              sizeof(StrTextFixedCfg) == 312u && sizeof(StrTextSliceCfg) == 272u && sizeof(StrTextGenCfg) == 400u);

inline bool resSpan(const void *p, uint64_t &a) { return !p || ::m8::resolveSpan(p, 1u, a); }

bool fillStrCol(const StrReader &sr, StrTextColDesc &o) {
    o = {}; o.isDict = sr.isDict ? 1u : 0u; o.dictCard = sr.view.dict_cardinality;
    o.isScalar = (sr.rowCount == 1ull) ? 1u : 0u; o.isConstNull = sr.isConstNull ? 1u : 0u;
    o.hasIndexed = sr.view.d_indexed_row_ids ? 1u : 0u;
    if (sr.isConstNull) return true;
    return resSpan(sr.view.d_data, o.data) && resSpan(sr.view.d_offs, o.offs) && resSpan(sr.view.d_lens, o.lens) &&
           resSpan(sr.view.d_valid_bits, o.valid) && (!sr.isDict || resSpan(sr.view.d_dict_codes, o.codes)) &&
           (!sr.isDict || resSpan(sr.view.d_dict_valid_bits, o.dictValid)) && resSpan(sr.view.d_indexed_row_ids, o.indexedIds);
}

bool fillNumCol(const FlatReader &fr, StrTextNumDesc &o) {
    o = {}; o.dtype = uint32_t(fr.view.dtype); o.isScalar = (fr.rowCount == 1ull) ? 1u : 0u;
    o.isConstNull = fr.isConstNull ? 1u : 0u; o.hasIndexed = fr.view.d_indexed_row_ids ? 1u : 0u;
    return fr.isConstNull || (resSpan(fr.view.d_data, o.data) && resSpan(fr.view.d_valid_bits, o.valid) && resSpan(fr.view.d_indexed_row_ids, o.indexedIds));
}

template <typename TrackFn>
int32_t tryGpuTextFixed(uint64_t rows, size_t esz, const uint64_t *fb, const StrTextFixedCfg &cfg,
                        TenzzaColumnView *dstOut, TrackFn &&retrack) {
    uint64_t fbA = 0ull;
    if (rows == 0ull || rows >= uint64_t(INT32_MAX) || !resSpan(fb, fbA)) return 1;
    const size_t mw = size_t((rows + 63ull) / 64ull);
    DevBuf data, valid, anyNull, errBuf;
    if (!data.alloc(size_t(rows) * esz) || !valid.alloc(mw * 8u) || !anyNull.alloc(4u) || !errBuf.alloc(4u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    bool ok = false;
    {
        ::m8::BatchScope batch;
        ok = ::m8::fillZero(data.ptr, size_t(rows) * esz) && ::m8::fillZero(anyNull.ptr, 4u) && ::m8::fillZero(errBuf.ptr, 4u) &&
             retrack() &&
             ::m8::dispatch("str_text_fixed_eval", mw * 64u, {fb, data.ptr, valid.ptr, anyNull.ptr, errBuf.ptr}, &cfg, sizeof(cfg));
    }
    if (!ok || (::m8::hasPendingWork() && !::m8::flush())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    const uint32_t err = *static_cast<const uint32_t *>(errBuf.ptr);
    if (err & 2u) { dstOut->has_nulls = 4u; return TENZZA_STRING_ERR_INVALID_ARG; }
    if (err & 1u) { dstOut->has_nulls = 3u; return TENZZA_STRING_ERR_INVALID_ARG; }
    if (err & 4u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    dstOut->d_data = data.release(); dstOut->row_count = rows; dstOut->byte_count = rows * esz;
    if (*static_cast<const uint32_t *>(anyNull.ptr) != 0u) { dstOut->d_valid_bits = static_cast<uint64_t *>(valid.release()); dstOut->has_nulls = 1u; }
    return TENZZA_STRING_OK;
}

template <typename TrackFn>
int32_t tryGpuTextVarchar2Pass(uint64_t rows, const uint64_t *fb, bool isSlice, const void *cfg, size_t cfgSz,
                               TenzzaColumnView *dstOut, TrackFn &&retrack) {
    uint64_t fbA = 0ull;
    if (rows == 0ull || rows >= uint64_t(INT32_MAX) || !resSpan(fb, fbA)) return 1;
    resetOut(dstOut, TENZZA_DTYPE_VARCHAR);
    const size_t mw = size_t((rows + 63ull) / 64ull), entries = size_t(rows) + 1u;
    DevBuf sizesBuf, startsBuf, offsBuf, lensBuf, validBuf, anyNull, auxBuf;
    if (!sizesBuf.alloc(entries * 8u) || !startsBuf.alloc(entries * 8u) || !offsBuf.alloc(entries * 4u) ||
        !lensBuf.alloc(size_t(rows) * 4u) || !validBuf.alloc(mw * 8u) || !anyNull.alloc(4u) ||
        !auxBuf.alloc(isSlice ? (size_t(rows) * 4u) : 4u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    bool ok = false;
    {
        ::m8::BatchScope batch;
        ok = ::m8::fillZero(anyNull.ptr, 4u) && (isSlice || ::m8::fillZero(auxBuf.ptr, 4u)) && retrack();
        if (ok) {
            ok = isSlice
                ? ::m8::dispatch("str_text_slice_pass1", mw * 64u, {fb, sizesBuf.ptr, auxBuf.ptr, validBuf.ptr, anyNull.ptr}, cfg, cfgSz)
                : ::m8::dispatch("str_text_gen_pass1", mw * 64u, {fb, sizesBuf.ptr, validBuf.ptr, anyNull.ptr, auxBuf.ptr}, cfg, cfgSz);
        }
        if (ok) {
            TenzzaColumnView inS{}; inS.dtype = TENZZA_DTYPE_U64; inS.row_count = entries; inS.byte_count = entries * 8u; inS.d_data = sizesBuf.ptr;
            TenzzaColumnView outS = inS; outS.d_data = startsBuf.ptr;
            ok = (tenzza_prim_prefix_sum(&inS, nullptr, 1, &outS, 0) == 0);
        }
    }
    if (!ok || (::m8::hasPendingWork() && !::m8::flush())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    if (!isSlice) {
        const uint32_t err = *static_cast<const uint32_t *>(auxBuf.ptr);
        if (err == 200u) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        if (err != 0u) { dstOut->has_nulls = uint8_t(err); return TENZZA_STRING_ERR_INVALID_ARG; }
    }
    const uint64_t totalBytes = static_cast<const uint64_t *>(startsBuf.ptr)[rows];
    if (totalBytes > kMaxOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    DevBuf dataBuf;
    if (totalBytes > 0ull && !dataBuf.alloc(size_t(totalBytes))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    const uint32_t rows32 = uint32_t(rows);
    {
        ::m8::BatchScope batch;
        ok = ::m8::dispatch("str_offsets", entries, {sizesBuf.ptr, startsBuf.ptr, offsBuf.ptr, lensBuf.ptr}, &rows32, sizeof(rows32));
        if (ok && totalBytes > 0ull) {
            ok = retrack() && (isSlice
                ? ::m8::dispatch("str_text_slice_pass2", size_t(rows), {startsBuf.ptr, lensBuf.ptr, auxBuf.ptr, dataBuf.ptr}, cfg, cfgSz)
                : ::m8::dispatch("str_text_gen_pass2", size_t(rows), {startsBuf.ptr, lensBuf.ptr, dataBuf.ptr}, cfg, cfgSz));
        }
    }
    if (!ok || (::m8::hasPendingWork() && !::m8::flush())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    dstOut->d_data = totalBytes > 0ull ? dataBuf.release() : nullptr;
    dstOut->d_offs = static_cast<uint32_t *>(offsBuf.release());
    dstOut->d_lens = static_cast<uint32_t *>(lensBuf.release());
    if (*static_cast<const uint32_t *>(anyNull.ptr) != 0u) { dstOut->d_valid_bits = static_cast<uint64_t *>(validBuf.release()); dstOut->has_nulls = 1u; }
    dstOut->row_count = rows; dstOut->byte_count = totalBytes;
    return TENZZA_STRING_OK;
}

int32_t tryGpuGen(uint64_t rows, uint32_t op, uint32_t sub, const uint64_t *fb,
                  const StrReader *s0, const StrReader *s1, const StrReader *s2,
                  const FlatReader *n0, const FlatReader *n1, const FlatReader *n2, TenzzaColumnView *dstOut) {
    StrTextGenCfg c{}; c.rows = uint32_t(rows); c.op = op; c.subArg = sub; c.hasFilter = fb ? 1u : 0u;
    c.hasS1 = s1 ? 1u : 0u; c.hasS2 = s2 ? 1u : 0u; c.hasN0 = n0 ? 1u : 0u; c.hasN1 = n1 ? 1u : 0u; c.hasN2 = n2 ? 1u : 0u;
    auto retrack = [&]() {
        return (!s0 || fillStrCol(*s0, c.s0)) && (!s1 || fillStrCol(*s1, c.s1)) && (!s2 || fillStrCol(*s2, c.s2)) &&
               (!n0 || fillNumCol(*n0, c.n0)) && (!n1 || fillNumCol(*n1, c.n1)) && (!n2 || fillNumCol(*n2, c.n2));
    };
    if (!retrack()) return 1;
    return tryGpuTextVarchar2Pass(rows, fb, false, &c, sizeof(c), dstOut, retrack);
}

int32_t evalSimilarity(const TenzzaColumnView *inputs, uint32_t opIn, uint32_t simOp,
                       const uint64_t *fb, uint64_t fr, TenzzaColumnView *dstOut) {
    // Levenshtein and unknown similarity ops MUST return TENZZA_STRING_ERR_UNSUPPORTED_OP!
    if (simOp > 3u) { resetOut(dstOut, TENZZA_DTYPE_I64); return TENZZA_STRING_ERR_UNSUPPORTED_OP; }
    if (opIn != 2u && !(opIn == 3u && (simOp == 2u || simOp == 3u))) return TENZZA_STRING_ERR_INVALID_ARG;
    resetOut(dstOut, (simOp == 0u) ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_F64);
    bool anyPending = fb && ::m8::isPtrPending(fb);
    StrReader s0, s1; FlatReader cutR;
    if (!s0.init(inputs[0], anyPending) || !s1.init(inputs[1], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
    if (opIn == 3u && (!cutR.init(inputs[2], anyPending) || cutR.view.dtype != TENZZA_DTYPE_F64)) return TENZZA_STRING_ERR_INVALID_ARG;
    uint64_t rows = std::max({s0.rowCount, s1.rowCount, fr});
    if (opIn == 3u) rows = std::max(rows, cutR.rowCount);
    if (s0.rowCount == 0ull || s1.rowCount == 0ull || (opIn == 3u && cutR.rowCount == 0ull) || rows == 0ull) return TENZZA_STRING_OK;
    if (badBroadcast(s0.rowCount, rows) || badBroadcast(s1.rowCount, rows) ||
        (opIn == 3u && badBroadcast(cutR.rowCount, rows)) || (fb && fr != rows)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    {
        StrTextFixedCfg gcfg{};
        gcfg.rows = uint32_t(rows); gcfg.op = 12u + simOp; gcfg.hasFilter = fb ? 1u : 0u;
        gcfg.hasS1 = 1u; gcfg.hasNum = (opIn == 3u) ? 1u : 0u;
        auto retrack = [&]() { return fillStrCol(s0, gcfg.s0) && fillStrCol(s1, gcfg.s1) && (opIn != 3u || fillNumCol(cutR, gcfg.n0)); };
        if (retrack()) {
            const int32_t grc = tryGpuTextFixed(rows, 8u, fb, gcfg, dstOut, retrack);
            if (grc <= 0) return grc;
        }
    }
    if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    FixedOut fo;
    if (!fo.init(rows, 8u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    for (uint64_t r = 0ull; r < rows; ++r) {
        const uint8_t *p0 = nullptr, *p1 = nullptr; uint32_t l0 = 0u, l1 = 0u; uint64_t cr = 0ull;
        if (!bitValid(fb, r) || !s0.read(r, p0, l0) || !s1.read(r, p1, l1) || (opIn == 3u && !cutR.resolveRow(r, cr))) {
            fo.anyNull = true; continue;
        }
        fo.setValid(r);
        if (simOp == 0u) {
            if (l0 == 0u || l0 != l1) { dstOut->has_nulls = 3u; return TENZZA_STRING_ERR_INVALID_ARG; }
            int64_t diff = 0ll; for (uint32_t i = 0u; i < l0; ++i) if (p0[i] != p1[i]) ++diff;
            fo.as<int64_t>()[r] = diff;
        } else if (simOp == 1u) {
            if (l0 == 0u || l1 == 0u) { dstOut->has_nulls = 3u; return TENZZA_STRING_ERR_INVALID_ARG; }
            uint64_t ma[4]{}, mb[4]{};
            for (uint32_t i = 0u; i < l0; ++i) ma[p0[i] >> 6u] |= (1ull << (p0[i] & 63u));
            for (uint32_t i = 0u; i < l1; ++i) mb[p1[i] >> 6u] |= (1ull << (p1[i] & 63u));
            uint32_t inter = 0u, uni = 0u;
            for (uint32_t w = 0u; w < 4u; ++w) { inter += uint32_t(__builtin_popcountll(ma[w] & mb[w])); uni += uint32_t(__builtin_popcountll(ma[w] | mb[w])); }
            fo.as<double>()[r] = uni ? (double(inter) / double(uni)) : 0.0;
        } else {
            const double cut = (opIn == 3u) ? static_cast<const double *>(cutR.view.d_data)[cr] : 0.0;
            bool unsup = false;
            const double sim = evalJaroCore(p0, l0, p1, l1, simOp == 3u, cut, unsup);
            if (unsup) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
            fo.as<double>()[r] = sim;
        }
    }
    return fo.finish(dstOut, rows);
}

} // namespace

int32_t evalDynamicStringTextOp(const TenzzaColumnView *inputs, uint32_t numInputs, uint8_t mode,
                                const char *sep, uint32_t sepLen, uint8_t sepIsNull,
                                TenzzaColumnView *dstOut, int32_t device) {
    if (device != 0 || !dstOut || !inputs || numInputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool hasFv = (sepIsNull != 0u);
    if (hasFv && numInputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t opIn = hasFv ? (numInputs - 1u) : numInputs;
    const uint64_t *fb = hasFv ? inputs[numInputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = hasFv ? inputs[numInputs - 1u].row_count : 0ull;
    bool anyPending = fb && ::m8::isPtrPending(fb);

    // 1. Mode 19: REVERSE_UNSUP_MASK -> all-false BOOL on Apple UMA (supports arbitrary UTF-8)
    if (mode == TENZZA_STR_DYN_REVERSE_UNSUP_MASK) {
        resetOut(dstOut, TENZZA_DTYPE_BOOL);
        if (opIn != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        StrReader src;
        if (!src.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
        const uint64_t rows = std::max(src.rowCount, fr);
        if (src.rowCount == 0ull || rows == 0ull) return TENZZA_STRING_OK;
        if (badBroadcast(src.rowCount, rows) || (fb && fr != rows)) return TENZZA_STRING_ERR_INVALID_ARG;
        DevBuf data;
        if (!data.alloc(size_t(rows))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        std::memset(data.ptr, 0, size_t(rows));
        dstOut->d_data = data.release(); dstOut->row_count = rows;
        return TENZZA_STRING_OK;
    }

    // 2. Specialized dispatchers (HASH_MULTI=49, REGEXP_UNICODE=72, SIMILARITY=76)
    if (mode == TENZZA_STR_DYN_HASH_MULTI) return evalHashMulti(inputs, opIn, sep, sepLen, fb, fr, dstOut);
    if (mode == TENZZA_STR_DYN_REGEXP_UNICODE) return evalRegexUnicode(inputs, opIn, sep, sepLen, fb, fr, dstOut);
    if (mode == TENZZA_STR_DYN_SIMILARITY) return evalSimilarity(inputs, opIn, sepLen, fb, fr, dstOut);

    // 3. Multi-column variadic string ops: CONCAT_WS_DYN(64) & GREATEST_LEAST_STR(66)
    if (mode == TENZZA_STR_DYN_CONCAT_WS_DYN || mode == TENZZA_STR_DYN_GREATEST_LEAST_STR) {
        if (opIn == 0u || opIn > 256u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        std::vector<StrReader> cols(opIn); uint64_t rows = fr; bool anyZero = false;
        for (uint32_t i = 0u; i < opIn; ++i) {
            if (!cols[i].init(inputs[i], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
            if (cols[i].rowCount == 0ull) anyZero = true;
            rows = std::max(rows, cols[i].rowCount);
        }
        if (anyZero || rows == 0ull) return finalizeEmptyVarchar(dstOut);
        if (fb && fr != rows) return TENZZA_STRING_ERR_INVALID_ARG;
        for (uint32_t i = 0u; i < opIn; ++i) {
            if (badBroadcast(cols[i].rowCount, rows)) return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        if (mode == TENZZA_STR_DYN_GREATEST_LEAST_STR) {
            const bool isLeast = (sepLen != 0u);
            std::vector<uint16_t> win(size_t(rows), 0u);
            return runVarcharOp(rows, dstOut,
                [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
                    if (!bitValid(fb, r)) { valid = false; return TENZZA_STRING_OK; }
                    const uint8_t *bp = nullptr; uint32_t bl = 0u; bool hasW = false; uint16_t wi = 0u;
                    for (uint32_t c = 0u; c < opIn; ++c) {
                        const uint8_t *cp = nullptr; uint32_t cl = 0u;
                        if (!cols[c].read(r, cp, cl)) continue;
                        if (!hasW) { bp = cp; bl = cl; wi = uint16_t(c); hasW = true; }
                        else {
                            const uint32_t m = std::min(bl, cl);
                            int cmp = m ? std::memcmp(cp, bp, m) : 0;
                            if (cmp == 0) cmp = (cl > bl) ? 1 : ((cl < bl) ? -1 : 0);
                            if (isLeast ? (cmp < 0) : (cmp > 0)) { bp = cp; bl = cl; wi = uint16_t(c); }
                        }
                    }
                    valid = hasW; outLen = hasW ? bl : 0u; win[size_t(r)] = wi; return TENZZA_STRING_OK;
                },
                [&](uint64_t r, uint8_t *dp, uint32_t len) {
                    const uint8_t *cp = nullptr; uint32_t cl = 0u; (void)cols[win[size_t(r)]].read(r, cp, cl);
                    std::memcpy(dp, cp, len);
                });
        }
        return runVarcharOp(rows, dstOut,
            [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
                const uint8_t *sepP = nullptr; uint32_t sepL = 0u;
                if (!bitValid(fb, r) || !cols[0].read(r, sepP, sepL)) { valid = false; return TENZZA_STRING_OK; }
                valid = true; uint64_t acc = 0ull; bool seen = false;
                for (uint32_t c = 1u; c < opIn; ++c) {
                    const uint8_t *cp = nullptr; uint32_t cl = 0u;
                    if (!cols[c].read(r, cp, cl)) continue;
                    if (seen) acc += sepL;
                    acc += cl; seen = true;
                    if (acc > kMaxOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
                }
                outLen = uint32_t(acc); return TENZZA_STRING_OK;
            },
            [&](uint64_t r, uint8_t *dp, uint32_t /*len*/) {
                const uint8_t *sepP = nullptr; uint32_t sepL = 0u; (void)cols[0].read(r, sepP, sepL);
                bool seen = false;
                for (uint32_t c = 1u; c < opIn; ++c) {
                    const uint8_t *cp = nullptr; uint32_t cl = 0u;
                    if (!cols[c].read(r, cp, cl)) continue;
                    if (seen && sepL) { std::memcpy(dp, sepP, sepL); dp += sepL; }
                    if (cl) { std::memcpy(dp, cp, cl); dp += cl; }
                    seen = true;
                }
            });
    }

    // 4. Non-string-input ops: CHR(34), DECOMPRESS_STRING(45), HEX(int:52), BIN(56), TO_BASE(73), MD5_NUMBER(I128:51)
    if (mode == TENZZA_STR_DYN_CHR) {
        if (opIn != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        FlatReader cpR;
        if (!cpR.init(inputs[0], anyPending) || !isIntDtype(cpR.view.dtype)) return TENZZA_STRING_ERR_INVALID_ARG;
        const uint64_t rows = std::max(cpR.rowCount, fr);
        if (cpR.rowCount == 0ull || rows == 0ull) return finalizeEmptyVarchar(dstOut);
        if (badBroadcast(cpR.rowCount, rows) || (fb && fr != rows)) return TENZZA_STRING_ERR_INVALID_ARG;
        if (const int32_t grc = tryGpuGen(rows, 13u, 0u, fb, nullptr, nullptr, nullptr, &cpR, nullptr, nullptr, dstOut); grc <= 0) return grc;
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        return runVarcharOp(rows, dstOut,
            [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
                int64_t cp = 0ll; bool hi = false;
                if (!bitValid(fb, r) || !cpR.readInt(r, cp, hi)) { valid = false; return TENZZA_STRING_OK; }
                uint8_t tmp[4];
                if (hi || !encodeUtf8Cp(cp, tmp, outLen)) { dstOut->has_nulls = 3u; return TENZZA_STRING_ERR_INVALID_ARG; }
                valid = true; return TENZZA_STRING_OK;
            },
            [&](uint64_t r, uint8_t *dp, uint32_t /*len*/) {
                int64_t cp = 0ll; bool hi = false; (void)cpR.readInt(r, cp, hi);
                uint8_t tmp[4]; uint32_t n = 0u; (void)encodeUtf8Cp(cp, tmp, n); std::memcpy(dp, tmp, n);
            });
    }

    if (mode == TENZZA_STR_DYN_DECOMPRESS_STRING) {
        if (opIn != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        FlatReader in0;
        if (!in0.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
        const int32_t dt = in0.view.dtype;
        if (dt != TENZZA_DTYPE_U8 && dt != TENZZA_DTYPE_U16 && dt != TENZZA_DTYPE_U32 &&
            dt != TENZZA_DTYPE_U64 && dt != TENZZA_DTYPE_I128) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        const uint64_t rows = std::max(in0.rowCount, fr);
        if (in0.rowCount == 0ull || rows == 0ull) return finalizeEmptyVarchar(dstOut);
        if (badBroadcast(in0.rowCount, rows) || (fb && fr != rows)) return TENZZA_STRING_ERR_INVALID_ARG;
        if (const int32_t grc = tryGpuGen(rows, 17u, sepLen, fb, nullptr, nullptr, nullptr, &in0, nullptr, nullptr, dstOut); grc <= 0) return grc;
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        const bool biased = (sepLen != 0u);
        auto decomp = [&](uint64_t idx, uint8_t *dst) -> uint32_t {
            const void *dp = in0.view.d_data;
            if (dt == TENZZA_DTYPE_U8) { const uint8_t v = static_cast<const uint8_t *>(dp)[idx]; if (v == 0u) return 0u; if (dst) dst[0] = uint8_t(v - 1u); return 1u; }
            uint8_t raw[16]{}; uint32_t w = 0u;
            if (dt == TENZZA_DTYPE_U16) { std::memcpy(raw, static_cast<const uint16_t *>(dp) + idx, 2u); w = 2u; }
            else if (dt == TENZZA_DTYPE_U32) { std::memcpy(raw, static_cast<const uint32_t *>(dp) + idx, 4u); w = 4u; }
            else if (dt == TENZZA_DTYPE_U64) { std::memcpy(raw, static_cast<const uint64_t *>(dp) + idx, 8u); w = 8u; }
            else {
                const TenzzaI128 v = static_cast<const TenzzaI128 *>(dp)[idx];
                const uint64_t hi = uint64_t(v.hi) ^ (biased ? (1ull << 63u) : 0ull);
                std::memcpy(raw, &v.lo, 8u); std::memcpy(raw + 8u, &hi, 8u); w = 16u;
            }
            const uint32_t len = (raw[0] < w) ? uint32_t(raw[0]) : (w - 1u);
            if (dst) for (uint32_t i = 0u; i < len; ++i) dst[i] = raw[w - 1u - i];
            return len;
        };
        return runVarcharOp(rows, dstOut,
            [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
                uint64_t idx = 0ull;
                if (!bitValid(fb, r) || !in0.resolveRow(r, idx)) { valid = false; return TENZZA_STRING_OK; }
                valid = true; outLen = decomp(idx, nullptr); return TENZZA_STRING_OK;
            },
            [&](uint64_t r, uint8_t *dp, uint32_t /*len*/) { uint64_t idx = 0ull; (void)in0.resolveRow(r, idx); (void)decomp(idx, dp); });
    }

    if ((mode == TENZZA_STR_DYN_HEX && sepLen >= 1u) || mode == TENZZA_STR_DYN_BIN) {
        if (opIn != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        FlatReader in0;
        if (!in0.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
        const uint64_t rows = std::max(in0.rowCount, fr);
        if (in0.rowCount == 0ull || rows == 0ull) return finalizeEmptyVarchar(dstOut);
        if (badBroadcast(in0.rowCount, rows) || (fb && fr != rows)) return TENZZA_STRING_ERR_INVALID_ARG;
        const uint32_t shift = (mode == TENZZA_STR_DYN_BIN) ? 1u : 4u; const bool biased = (sepLen == 2u);
        if (const int32_t grc = tryGpuGen(rows, 15u, shift | (biased ? 256u : 0u), fb, nullptr, nullptr, nullptr, &in0, nullptr, nullptr, dstOut); grc <= 0) return grc;
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        auto readBits = [&](uint64_t idx, uint64_t &lo, uint64_t &hi, bool &is128) {
            hi = 0ull; is128 = false; const void *dp = in0.view.d_data;
            switch (in0.view.dtype) {
            case TENZZA_DTYPE_I8: lo = uint64_t(int64_t(static_cast<const int8_t *>(dp)[idx])); break;
            case TENZZA_DTYPE_I16: lo = uint64_t(int64_t(static_cast<const int16_t *>(dp)[idx])); break;
            case TENZZA_DTYPE_I32: lo = uint64_t(int64_t(static_cast<const int32_t *>(dp)[idx])); break;
            case TENZZA_DTYPE_I64: lo = uint64_t(static_cast<const int64_t *>(dp)[idx]); break;
            case TENZZA_DTYPE_U8: lo = static_cast<const uint8_t *>(dp)[idx]; break;
            case TENZZA_DTYPE_U16: lo = static_cast<const uint16_t *>(dp)[idx]; break;
            case TENZZA_DTYPE_U32: lo = static_cast<const uint32_t *>(dp)[idx]; break;
            case TENZZA_DTYPE_U64: lo = static_cast<const uint64_t *>(dp)[idx]; break;
            case TENZZA_DTYPE_I128: { const TenzzaI128 v = static_cast<const TenzzaI128 *>(dp)[idx]; lo = v.lo; hi = uint64_t(v.hi) ^ (biased ? (1ull << 63u) : 0ull); is128 = true; break; }
            default: lo = 0ull; break;
            }
        };
        return runVarcharOp(rows, dstOut,
            [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
                uint64_t idx = 0ull;
                if (!bitValid(fb, r) || !in0.resolveRow(r, idx)) { valid = false; return TENZZA_STRING_OK; }
                uint64_t lo = 0ull, hi = 0ull; bool is128 = false; readBits(idx, lo, hi, is128);
                valid = true; outLen = formatIntBase(lo, hi, is128, shift, nullptr); return TENZZA_STRING_OK;
            },
            [&](uint64_t r, uint8_t *dp, uint32_t /*len*/) {
                uint64_t idx = 0ull; (void)in0.resolveRow(r, idx);
                uint64_t lo = 0ull, hi = 0ull; bool is128 = false; readBits(idx, lo, hi, is128);
                (void)formatIntBase(lo, hi, is128, shift, dp);
            });
    }

    if (mode == TENZZA_STR_DYN_MD5_NUMBER && inputs[0].dtype == TENZZA_DTYPE_I128 && (sepLen == 1u || sepLen == 2u)) {
        resetOut(dstOut, TENZZA_DTYPE_U64);
        if (opIn != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        FlatReader in0;
        if (!in0.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
        const uint64_t rows = std::max(in0.rowCount, fr);
        if (in0.rowCount == 0ull || rows == 0ull) return TENZZA_STRING_OK;
        if (badBroadcast(in0.rowCount, rows) || (fb && fr != rows)) return TENZZA_STRING_ERR_INVALID_ARG;
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        FixedOut fo;
        if (!fo.init(rows, 8u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        for (uint64_t r = 0ull; r < rows; ++r) {
            uint64_t idx = 0ull;
            if (!bitValid(fb, r) || !in0.resolveRow(r, idx)) { fo.anyNull = true; continue; }
            fo.setValid(r);
            const TenzzaI128 v = static_cast<const TenzzaI128 *>(in0.view.d_data)[idx];
            fo.as<uint64_t>()[r] = (sepLen == 1u) ? (uint64_t(v.hi) ^ (1ull << 63u)) : v.lo;
        }
        return fo.finish(dstOut, rows);
    }

    if (mode == TENZZA_STR_DYN_TO_BASE) {
        if (opIn != 2u && opIn != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
        FlatReader numR, radR, mlR;
        if (!numR.init(inputs[0], anyPending) || !radR.init(inputs[1], anyPending) ||
            !isIntDtype(numR.view.dtype) || !isIntDtype(radR.view.dtype)) return TENZZA_STRING_ERR_INVALID_ARG;
        const bool hasMl = (opIn == 3u);
        if (hasMl && (!mlR.init(inputs[2], anyPending) || !isIntDtype(mlR.view.dtype))) return TENZZA_STRING_ERR_INVALID_ARG;
        uint64_t rows = std::max({numR.rowCount, radR.rowCount, fr});
        if (hasMl) rows = std::max(rows, mlR.rowCount);
        if (numR.rowCount == 0ull || radR.rowCount == 0ull || (hasMl && mlR.rowCount == 0ull) || rows == 0ull) return finalizeEmptyVarchar(dstOut);
        if (badBroadcast(numR.rowCount, rows) || badBroadcast(radR.rowCount, rows) ||
            (hasMl && badBroadcast(mlR.rowCount, rows)) || (fb && fr != rows)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (const int32_t grc = tryGpuGen(rows, 16u, 0u, fb, nullptr, nullptr, nullptr, &numR, &radR, hasMl ? &mlR : nullptr, dstOut); grc <= 0) return grc;
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        auto fmtBase = [](int64_t num, int64_t rad, int64_t ml, uint8_t *dst, bool &bad) -> uint32_t {
            if (num < 0ll || rad < 2ll || rad > 36ll || ml < 0ll || ml > 64ll) { bad = true; return 0u; }
            static constexpr char kD[37] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
            uint8_t rev[68]; uint32_t nd = 0u; uint64_t v = uint64_t(num), rr = uint64_t(rad);
            do { rev[nd++] = uint8_t(kD[v % rr]); v /= rr; } while (v > 0ull);
            const uint32_t tgt = std::max<uint32_t>(uint32_t(ml), nd);
            if (dst) {
                const uint32_t pad = tgt - nd;
                for (uint32_t i = 0u; i < pad; ++i) dst[i] = '0';
                for (uint32_t i = 0u; i < nd; ++i) dst[pad + i] = rev[nd - 1u - i];
            }
            return tgt;
        };
        return runVarcharOp(rows, dstOut,
            [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
                int64_t n = 0ll, rad = 10ll, ml = 0ll; bool nh = false, rh = false, mh = false;
                if (!bitValid(fb, r) || !numR.readInt(r, n, nh) || !radR.readInt(r, rad, rh) || (hasMl && !mlR.readInt(r, ml, mh))) {
                    valid = false; return TENZZA_STRING_OK;
                }
                bool bad = nh || rh || mh;
                if (!bad) outLen = fmtBase(n, rad, ml, nullptr, bad);
                if (bad) { dstOut->has_nulls = 3u; return TENZZA_STRING_ERR_INVALID_ARG; }
                valid = true; return TENZZA_STRING_OK;
            },
            [&](uint64_t r, uint8_t *dp, uint32_t /*len*/) {
                int64_t n = 0ll, rad = 10ll, ml = 0ll; bool nh = false, rh = false, mh = false;
                (void)numR.readInt(r, n, nh); (void)radR.readInt(r, rad, rh); if (hasMl) (void)mlR.readInt(r, ml, mh);
                bool bad = false; (void)fmtBase(n, rad, ml, dp, bad);
            });
    }

    // 5. All remaining modes take inputs[0] as VARCHAR/BLOB
    StrReader src;
    if (!src.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;

    // 5a. Fixed-width output string ops
    const bool isLike = (mode >= TENZZA_STR_DYN_LIKE_2COL && mode <= TENZZA_STR_DYN_NOT_ILIKE_2COL);
    const bool isPathLen = (mode == TENZZA_STR_DYN_PARSE_PATH_LIST_OP && (sepLen & 3u) == 0u);
    if (isLike || mode == TENZZA_STR_DYN_ASCII || mode == TENZZA_STR_DYN_UNICODE ||
        mode == TENZZA_STR_DYN_HASH_STR || mode == TENZZA_STR_DYN_LENGTH_GRAPHEME ||
        mode == TENZZA_STR_DYN_SPLIT_LENGTH || mode == TENZZA_STR_DYN_SPLIT_CONTAINS ||
        mode == TENZZA_STR_DYN_MD5_NUMBER || mode == TENZZA_STR_DYN_GLOB ||
        mode == TENZZA_STR_DYN_SPLIT_POSITION || isPathLen) {
        int32_t outDt = TENZZA_DTYPE_I64; size_t esz = 8u;
        if (isLike || mode == TENZZA_STR_DYN_GLOB || mode == TENZZA_STR_DYN_SPLIT_CONTAINS) { outDt = TENZZA_DTYPE_BOOL; esz = 1u; }
        else if (mode == TENZZA_STR_DYN_ASCII || mode == TENZZA_STR_DYN_UNICODE) { outDt = TENZZA_DTYPE_I32; esz = 4u; }
        else if (mode == TENZZA_STR_DYN_HASH_STR) { outDt = TENZZA_DTYPE_U64; esz = 8u; }
        else if (mode == TENZZA_STR_DYN_MD5_NUMBER) { outDt = (sepLen == 0u) ? TENZZA_DTYPE_I128 : TENZZA_DTYPE_U64; esz = (sepLen == 0u) ? 16u : 8u; }
        resetOut(dstOut, outDt);

        StrReader s1, s2; bool hasS1 = false, hasS2 = false;
        if (isLike) {
            if (opIn != 2u && opIn != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
            hasS1 = true; hasS2 = (opIn == 3u);
        } else if (mode == TENZZA_STR_DYN_GLOB || mode == TENZZA_STR_DYN_SPLIT_LENGTH) {
            if (opIn != 2u) return TENZZA_STRING_ERR_INVALID_ARG;
            hasS1 = true;
        } else if (mode == TENZZA_STR_DYN_SPLIT_CONTAINS || mode == TENZZA_STR_DYN_SPLIT_POSITION) {
            if (opIn != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
            hasS1 = true; hasS2 = true;
        } else if (opIn != 1u) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if ((hasS1 && !s1.init(inputs[1], anyPending)) || (hasS2 && !s2.init(inputs[2], anyPending))) return TENZZA_STRING_ERR_INVALID_ARG;
        uint64_t rows = std::max(src.rowCount, fr);
        if (hasS1) rows = std::max(rows, s1.rowCount);
        if (hasS2) rows = std::max(rows, s2.rowCount);
        if (src.rowCount == 0ull || (hasS1 && s1.rowCount == 0ull) || (hasS2 && s2.rowCount == 0ull) || rows == 0ull) return TENZZA_STRING_OK;
        if (badBroadcast(src.rowCount, rows) || (hasS1 && badBroadcast(s1.rowCount, rows)) ||
            (hasS2 && badBroadcast(s2.rowCount, rows)) || (fb && fr != rows)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (mode != TENZZA_STR_DYN_LENGTH_GRAPHEME) {
            StrTextFixedCfg gcfg{};
            gcfg.rows = uint32_t(rows); gcfg.subArg = sepLen; gcfg.hasFilter = fb ? 1u : 0u;
            gcfg.hasS1 = hasS1 ? 1u : 0u; gcfg.hasS2 = hasS2 ? 1u : 0u;
            gcfg.op = isLike ? uint32_t(mode - TENZZA_STR_DYN_LIKE_2COL)
                    : (mode == TENZZA_STR_DYN_GLOB) ? 4u : (mode == TENZZA_STR_DYN_ASCII) ? 5u
                    : (mode == TENZZA_STR_DYN_UNICODE) ? 6u : (mode == TENZZA_STR_DYN_HASH_STR) ? 7u
                    : (mode == TENZZA_STR_DYN_SPLIT_LENGTH) ? 8u : (mode == TENZZA_STR_DYN_SPLIT_CONTAINS) ? 9u
                    : (mode == TENZZA_STR_DYN_SPLIT_POSITION) ? 10u : isPathLen ? 11u : 16u;
            auto retrack = [&]() { return fillStrCol(src, gcfg.s0) && (!hasS1 || fillStrCol(s1, gcfg.s1)) && (!hasS2 || fillStrCol(s2, gcfg.s2)); };
            if (retrack()) {
                const int32_t grc = tryGpuTextFixed(rows, esz, fb, gcfg, dstOut, retrack);
                if (grc <= 0) return grc;
            }
        }
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        FixedOut fo;
        if (!fo.init(rows, esz)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        for (uint64_t r = 0ull; r < rows; ++r) {
            const uint8_t *p0 = nullptr, *p1 = nullptr, *p2 = nullptr; uint32_t l0 = 0u, l1 = 0u, l2 = 0u;
            const bool ok0 = bitValid(fb, r) && src.read(r, p0, l0);
            if (mode == TENZZA_STR_DYN_SPLIT_LENGTH) {
                if (!ok0) { fo.anyNull = true; continue; }
                const bool dOk = s1.read(r, p1, l1);
                fo.setValid(r); fo.as<int64_t>()[r] = countSplitTokens(p0, l0, !dOk, p1, l1); continue;
            }
            if (mode == TENZZA_STR_DYN_SPLIT_CONTAINS || mode == TENZZA_STR_DYN_SPLIT_POSITION) {
                if (!ok0 || !s2.read(r, p2, l2)) { fo.anyNull = true; continue; }
                const bool dOk = s1.read(r, p1, l1);
                const int64_t found = findSplitTokenPos(p0, l0, !dOk, p1, l1, p2, l2);
                if (mode == TENZZA_STR_DYN_SPLIT_CONTAINS) fo.as<uint8_t>()[r] = found > 0ll ? 1u : 0u;
                else if (found > 0ll) fo.as<int64_t>()[r] = found;
                else { fo.anyNull = true; continue; }
                fo.setValid(r);
                continue;
            }
            if (!ok0 || (hasS1 && !s1.read(r, p1, l1)) || (hasS2 && !s2.read(r, p2, l2))) { fo.anyNull = true; continue; }
            if (isLike) {
                if (hasS2 && l2 > 1u) { dstOut->has_nulls = 4u; return TENZZA_STRING_ERR_INVALID_ARG; }
                const bool ci = (mode == TENZZA_STR_DYN_ILIKE_2COL || mode == TENZZA_STR_DYN_NOT_ILIKE_2COL);
                const bool neg = (mode == TENZZA_STR_DYN_NOT_LIKE_2COL || mode == TENZZA_STR_DYN_NOT_ILIKE_2COL);
                const int mr = matchSqlLike(p0, l0, p1, l1, hasS2, (hasS2 && l2 == 1u) ? p2[0] : 0u, ci);
                if (mr == -1) { dstOut->has_nulls = 4u; return TENZZA_STRING_ERR_INVALID_ARG; }
                if (mr == -2) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                fo.as<uint8_t>()[r] = neg ? uint8_t(1 - mr) : uint8_t(mr);
            } else if (mode == TENZZA_STR_DYN_GLOB) {
                const bool m = matchGlob(p0, l0, p1, l1); fo.as<uint8_t>()[r] = (sepLen ? !m : m) ? 1u : 0u;
            } else if (mode == TENZZA_STR_DYN_ASCII || mode == TENZZA_STR_DYN_UNICODE) {
                int32_t v = (mode == TENZZA_STR_DYN_UNICODE) ? -1 : 0;
                if (l0 > 0u) { uint32_t cp = 0u, sz = 1u; v = (p0[0] < 0x80u) ? int32_t(p0[0]) : (decodeUtf8Strict(p0, 0u, l0, cp, sz) ? int32_t(cp) : -1); }
                fo.as<int32_t>()[r] = v;
            } else if (mode == TENZZA_STR_DYN_HASH_STR) {
                fo.as<uint64_t>()[r] = chash::DuckDbHashBytes64(p0, l0);
            } else if (mode == TENZZA_STR_DYN_LENGTH_GRAPHEME) {
                fo.as<int64_t>()[r] = countGraphemes(p0, l0);
            } else if (mode == TENZZA_STR_DYN_MD5_NUMBER) {
                Md5Ctx ctx{}; uint64_t lo = 0ull, hi = 0ull; ctx.finishWords(p0, l0, lo, hi);
                if (sepLen == 0u) fo.as<TenzzaI128>()[r] = TenzzaI128{lo, int64_t(hi ^ (1ull << 63u))};
                else fo.as<uint64_t>()[r] = (sepLen == 1u) ? hi : lo;
            } else if (isPathLen) {
                fo.as<int64_t>()[r] = int64_t(countPathParts(p0, l0, (sepLen >> 2u) & 3u));
            }
            fo.setValid(r);
        }
        return fo.finish(dstOut, rows);
    }

    // 5b. Slice-copy VARCHAR ops
    const bool isTrim = (mode >= TENZZA_STR_DYN_TRIM && mode <= TENZZA_STR_DYN_RTRIM);
    const bool isGrSlice = (mode >= TENZZA_STR_DYN_LEFT_GRAPHEME && mode <= TENZZA_STR_DYN_SUBSTRING_GRAPHEME);
    if (mode == TENZZA_STR_DYN_SPLIT_PART || isTrim || isGrSlice ||
        mode == TENZZA_STR_DYN_SPLIT_EXTRACT || mode == TENZZA_STR_DYN_PARSE_PATH ||
        mode == TENZZA_STR_DYN_ARRAY_SLICE_STR || mode == TENZZA_STR_DYN_ARRAY_EXTRACT_STR ||
        mode == TENZZA_STR_DYN_PARSE_PATH_LIST_OP) {
        StrReader str1; FlatReader int1, int2; bool hasS1 = false, hasI1 = false, hasI2 = false;
        if (mode == TENZZA_STR_DYN_SPLIT_PART || mode == TENZZA_STR_DYN_SPLIT_EXTRACT) {
            if (opIn != 3u || !str1.init(inputs[1], anyPending) || !int1.init(inputs[2], anyPending) || !isIntDtype(int1.view.dtype)) return TENZZA_STRING_ERR_INVALID_ARG;
            hasS1 = true; hasI1 = true;
        } else if (isTrim) {
            if (opIn != 1u && opIn != 2u) return TENZZA_STRING_ERR_INVALID_ARG;
            if (opIn == 2u) { if (!str1.init(inputs[1], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG; hasS1 = true; }
        } else if (isGrSlice) {
            const bool isSub = (mode == TENZZA_STR_DYN_SUBSTRING_GRAPHEME);
            if ((!isSub && opIn != 2u) || (isSub && opIn != 2u && opIn != 3u) || !int1.init(inputs[1], anyPending) || !isIntDtype(int1.view.dtype)) return TENZZA_STRING_ERR_INVALID_ARG;
            hasI1 = true;
            if (opIn == 3u) { if (!int2.init(inputs[2], anyPending) || !isIntDtype(int2.view.dtype)) return TENZZA_STRING_ERR_INVALID_ARG; hasI2 = true; }
        } else if (mode == TENZZA_STR_DYN_ARRAY_SLICE_STR) {
            if (opIn != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
            if ((sepLen & 1u) == 0u) { if (!int1.init(inputs[1], anyPending) || !isIntDtype(int1.view.dtype)) return TENZZA_STRING_ERR_INVALID_ARG; hasI1 = true; }
            if ((sepLen & 2u) == 0u) { if (!int2.init(inputs[2], anyPending) || !isIntDtype(int2.view.dtype)) return TENZZA_STRING_ERR_INVALID_ARG; hasI2 = true; }
        } else if (mode == TENZZA_STR_DYN_ARRAY_EXTRACT_STR || (mode == TENZZA_STR_DYN_PARSE_PATH_LIST_OP && (sepLen & 3u) == 1u)) {
            if (opIn != 2u || !int1.init(inputs[1], anyPending) || !isIntDtype(int1.view.dtype)) return TENZZA_STRING_ERR_INVALID_ARG;
            hasI1 = true;
        } else if (opIn != 1u) return TENZZA_STRING_ERR_INVALID_ARG;

        uint64_t rows = std::max(src.rowCount, fr);
        if (hasS1) rows = std::max(rows, str1.rowCount);
        if (hasI1) rows = std::max(rows, int1.rowCount);
        if (hasI2) rows = std::max(rows, int2.rowCount);
        if (src.rowCount == 0ull || (hasS1 && str1.rowCount == 0ull) || (hasI1 && int1.rowCount == 0ull) || (hasI2 && int2.rowCount == 0ull) || rows == 0ull) {
            return finalizeEmptyVarchar(dstOut);
        }
        if (badBroadcast(src.rowCount, rows) || (hasS1 && badBroadcast(str1.rowCount, rows)) ||
            (hasI1 && badBroadcast(int1.rowCount, rows)) || (hasI2 && badBroadcast(int2.rowCount, rows)) ||
            (fb && fr != rows)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (!isGrSlice) {
            StrTextSliceCfg gcfg{};
            gcfg.rows = uint32_t(rows); gcfg.subArg = sepLen; gcfg.hasFilter = fb ? 1u : 0u;
            gcfg.hasS1 = hasS1 ? 1u : 0u; gcfg.hasI1 = hasI1 ? 1u : 0u; gcfg.hasI2 = hasI2 ? 1u : 0u;
            gcfg.op = isTrim ? uint32_t(mode - TENZZA_STR_DYN_TRIM)
                    : (mode == TENZZA_STR_DYN_SPLIT_PART) ? 3u : (mode == TENZZA_STR_DYN_SPLIT_EXTRACT) ? 4u
                    : (mode == TENZZA_STR_DYN_PARSE_PATH) ? 5u : (mode == TENZZA_STR_DYN_PARSE_PATH_LIST_OP) ? 6u
                    : (mode == TENZZA_STR_DYN_ARRAY_SLICE_STR) ? 7u : 8u;
            auto retrack = [&]() {
                return fillStrCol(src, gcfg.s0) && (!hasS1 || fillStrCol(str1, gcfg.s1)) &&
                       (!hasI1 || fillNumCol(int1, gcfg.i1)) && (!hasI2 || fillNumCol(int2, gcfg.i2));
            };
            if (retrack()) {
                if (const int32_t grc = tryGpuTextVarchar2Pass(rows, fb, true, &gcfg, sizeof(gcfg), dstOut, retrack); grc <= 0) return grc;
            }
        }
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        std::vector<uint32_t> rels(size_t(rows), 0u);
        return runVarcharOp(rows, dstOut,
            [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
                const uint8_t *sp = nullptr, *s1p = nullptr; uint32_t sl = 0u, s1l = 0u;
                int64_t v1 = 0ll, v2 = 0ll; bool h1 = false, h2 = false;
                const bool act = bitValid(fb, r), sOk = act && src.read(r, sp, sl);
                if (mode == TENZZA_STR_DYN_SPLIT_PART) {
                    const bool dOk = str1.read(r, s1p, s1l), iOk = int1.readInt(r, v1, h1);
                    if (!act || (!sepLen && (!sOk || !dOk || !iOk))) { valid = false; return TENZZA_STRING_OK; }
                    valid = true;
                    if (sOk && iOk) {
                        if (!dOk) { if (!h1 && (v1 == 1ll || v1 == -1ll)) { rels[size_t(r)] = 0u; outLen = sl; } }
                        else (void)extractSplitToken(sp, sl, false, s1p, s1l, v1, h1, rels[size_t(r)], outLen);
                    }
                    return TENZZA_STRING_OK;
                }
                if (mode == TENZZA_STR_DYN_SPLIT_EXTRACT) {
                    if (!sOk || !int1.readInt(r, v1, h1)) { valid = false; return TENZZA_STRING_OK; }
                    const bool dOk = str1.read(r, s1p, s1l);
                    valid = extractSplitToken(sp, sl, !dOk, s1p, s1l, v1, h1, rels[size_t(r)], outLen); return TENZZA_STRING_OK;
                }
                if (!sOk || (hasS1 && !str1.read(r, s1p, s1l)) || (hasI1 && !int1.readInt(r, v1, h1)) || (hasI2 && !int2.readInt(r, v2, h2))) {
                    valid = false; return TENZZA_STRING_OK;
                }
                if (isTrim) {
                    const bool doL = (mode != TENZZA_STR_DYN_RTRIM), doR = (mode != TENZZA_STR_DYN_LTRIM);
                    if (!hasS1) ucase::ComputeTrimWsSpan(sp, sl, doL, doR, rels[size_t(r)], outLen);
                    else if (s1l == 0u || sl == 0u) { rels[size_t(r)] = 0u; outLen = sl; }
                    else {
                        auto inSet = [&](uint32_t cp) {
                            for (uint32_t i = 0u; i < s1l; ) { uint32_t st = 1u; if (decodeUtf8Loose(s1p, i, s1l, st) == cp) return true; i += st; }
                            return false;
                        };
                        uint32_t b = 0u, e = sl;
                        if (doL) while (b < e) { uint32_t st = 1u; if (!inSet(decodeUtf8Loose(sp, b, e, st))) break; b += st; }
                        if (doR) { uint32_t lk = b, p = b; while (p < e) { uint32_t st = 1u; const bool m = inSet(decodeUtf8Loose(sp, p, e, st)); p += st; if (!m) lk = p; } e = lk; }
                        rels[size_t(r)] = b; outLen = e - b;
                    }
                    valid = true; return TENZZA_STRING_OK;
                }
                if (isGrSlice) {
                    if (mode == TENZZA_STR_DYN_SUBSTRING_GRAPHEME) {
                        bool rErr = h1 || (hasI2 && h2);
                        if (!rErr) computeGraphemeSubstr(sp, sl, v1, v2, hasI2, rels[size_t(r)], outLen, rErr);
                        if (rErr) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                    } else computeGraphemeLeftRight(sp, sl, v1, h1, mode == TENZZA_STR_DYN_RIGHT_GRAPHEME, rels[size_t(r)], outLen);
                    valid = true; return TENZZA_STRING_OK;
                }
                if (mode == TENZZA_STR_DYN_PARSE_PATH) {
                    const uint32_t op = sepLen & 3u, sk = (sepLen >> 2u) & 3u;
                    valid = true; if (sl == 0u) return TENZZA_STRING_OK;
                    if (op == 0u) {
                        if (isPathSep(sp[0], sk)) { outLen = 1u; return TENZZA_STRING_OK; }
                        for (uint32_t i = 0u; i < sl; ++i) if (isPathSep(sp[i], sk)) { outLen = i; return TENZZA_STRING_OK; }
                        return TENZZA_STRING_OK;
                    }
                    uint32_t lastS = 0xFFFFFFFFu;
                    for (uint32_t i = sl; i > 0u; --i) if (isPathSep(sp[i - 1u], sk)) { lastS = i - 1u; break; }
                    if (op == 1u) { if (lastS != 0xFFFFFFFFu) outLen = (lastS == 0u && sl == 1u) ? 1u : lastS; return TENZZA_STRING_OK; }
                    const uint32_t fs = (lastS == 0xFFFFFFFFu) ? 0u : (lastS + 1u); uint32_t fl = sl - fs;
                    if (op == 3u) for (uint32_t i = fl; i > 0u; --i) if (sp[fs + i - 1u] == '.') { fl = i - 1u; break; }
                    rels[size_t(r)] = fs; outLen = fl; return TENZZA_STRING_OK;
                }
                if (mode == TENZZA_STR_DYN_PARSE_PATH_LIST_OP) {
                    const uint32_t opK = sepLen & 3u, sk = (sepLen >> 2u) & 3u;
                    if (opK == 1u && h1) { valid = false; return TENZZA_STRING_OK; }
                    valid = extractPathPart(sp, sl, sk, (opK == 2u) ? 1ll : ((opK == 3u) ? -1ll : v1), rels[size_t(r)], outLen);
                    return TENZZA_STRING_OK;
                }
                // ARRAY_SLICE_STR(67) / ARRAY_EXTRACT_STR(68)
                valid = true; if (sl == 0u) return TENZZA_STRING_OK;
                uint32_t ncp = 0u; for (uint32_t i = 0u; i < sl; ++i) if (isUtf8Lead(sp[i])) ++ncp;
                const int64_t L = int64_t(ncp);
                if (mode == TENZZA_STR_DYN_ARRAY_EXTRACT_STR) {
                    if (h1 || v1 == 0ll) return TENZZA_STRING_OK;
                    const int64_t tgt = (v1 > 0ll) ? (v1 <= L ? v1 - 1ll : -1ll) : (v1 >= -L ? L + v1 : -1ll);
                    if (tgt < 0ll || tgt >= L) return TENZZA_STRING_OK;
                    for (uint32_t i = 0u, cur = 0u; i < sl; ++i) if (isUtf8Lead(sp[i])) {
                        if (cur++ == uint32_t(tgt)) { uint32_t e = i + 1u; while (e < sl && !isUtf8Lead(sp[e])) ++e; rels[size_t(r)] = i; outLen = e - i; break; }
                    }
                    return TENZZA_STRING_OK;
                }
                const int64_t bv = h1 ? kDynI64Max : v1, ev = h2 ? kDynI64Max : v2;
                const int64_t b = (sepLen & 1u) ? 1ll : ((bv < -L || bv == 0ll) ? 1ll : ((bv < 0ll) ? (L + bv + 1ll) : bv));
                const int64_t e = (sepLen & 2u) ? L : ((ev < -L) ? 0ll : ((ev < 0ll) ? (L + ev + 1ll) : std::min(ev, L)));
                if (b > e || b > L || e < 1ll) return TENZZA_STRING_OK;
                uint32_t sb = sl, eb = sl;
                for (uint32_t i = 0u, cur = 0u; i < sl; ++i) if (isUtf8Lead(sp[i])) {
                    if (cur == uint32_t(b - 1ll)) sb = i;
                    if (cur == uint32_t(e)) { eb = i; break; }
                    ++cur;
                }
                if (sb < eb) { rels[size_t(r)] = sb; outLen = eb - sb; }
                return TENZZA_STRING_OK;
            },
            [&](uint64_t r, uint8_t *dp, uint32_t len) { const uint8_t *sp = nullptr; uint32_t sl = 0u; (void)src.read(r, sp, sl); std::memcpy(dp, sp + rels[size_t(r)], len); });
    }

    // 5c. Multi-input generative VARCHAR ops: REPLACE(25), TRANSLATE(31), LPAD(29), RPAD(30)
    if (mode == TENZZA_STR_DYN_REPLACE || mode == TENZZA_STR_DYN_TRANSLATE) {
        if (opIn != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
        StrReader s1, s2;
        if (!s1.init(inputs[1], anyPending) || !s2.init(inputs[2], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
        const uint64_t rows = std::max({src.rowCount, s1.rowCount, s2.rowCount, fr});
        if (src.rowCount == 0ull || s1.rowCount == 0ull || s2.rowCount == 0ull || rows == 0ull) return finalizeEmptyVarchar(dstOut);
        if (badBroadcast(src.rowCount, rows) || badBroadcast(s1.rowCount, rows) || badBroadcast(s2.rowCount, rows) || (fb && fr != rows)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (const int32_t grc = tryGpuGen(rows, (mode == TENZZA_STR_DYN_REPLACE) ? 0u : 1u, 0u, fb, &src, &s1, &s2, nullptr, nullptr, nullptr, dstOut); grc <= 0) return grc;
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        return runVarcharOp(rows, dstOut,
            [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
                const uint8_t *sp = nullptr, *fp = nullptr, *tp = nullptr; uint32_t sl = 0u, fl = 0u, tl = 0u;
                if (!bitValid(fb, r) || !src.read(r, sp, sl) || !s1.read(r, fp, fl) || !s2.read(r, tp, tl)) { valid = false; return TENZZA_STRING_OK; }
                valid = true; if (sl == 0u || fl == 0u) { outLen = sl; return TENZZA_STRING_OK; }
                uint64_t acc = 0ull;
                if (mode == TENZZA_STR_DYN_REPLACE) {
                    uint32_t pos = 0u;
                    while (pos + fl <= sl) { const int64_t h = findNeedle(sp + pos, sl - pos, fp, fl); if (h < 0ll) break; acc += uint64_t(h) + tl; pos += uint32_t(h) + fl; }
                    acc += (sl - pos);
                } else {
                    for (uint32_t i = 0u; i < sl; ) {
                        uint32_t st = 1u, rl = 0u; const uint8_t *rp = nullptr;
                        const uint8_t act = translateLookup(decodeUtf8Loose(sp, i, sl, st), fp, fl, tp, tl, rp, rl);
                        acc += (act == 0u) ? st : ((act == 1u) ? rl : 0u); i += st;
                    }
                }
                if (acc > kMaxOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
                outLen = uint32_t(acc); return TENZZA_STRING_OK;
            },
            [&](uint64_t r, uint8_t *dp, uint32_t /*len*/) {
                const uint8_t *sp = nullptr, *fp = nullptr, *tp = nullptr; uint32_t sl = 0u, fl = 0u, tl = 0u;
                (void)src.read(r, sp, sl); (void)s1.read(r, fp, fl); (void)s2.read(r, tp, tl);
                if (fl == 0u) { std::memcpy(dp, sp, sl); return; }
                if (mode == TENZZA_STR_DYN_REPLACE) {
                    uint32_t pos = 0u;
                    while (pos + fl <= sl) {
                        const int64_t h = findNeedle(sp + pos, sl - pos, fp, fl); if (h < 0ll) break;
                        if (h > 0ll) { std::memcpy(dp, sp + pos, size_t(h)); dp += h; }
                        if (tl) { std::memcpy(dp, tp, tl); dp += tl; }
                        pos += uint32_t(h) + fl;
                    }
                    if (pos < sl) std::memcpy(dp, sp + pos, sl - pos);
                } else {
                    for (uint32_t i = 0u; i < sl; ) {
                        uint32_t st = 1u, rl = 0u; const uint8_t *rp = nullptr;
                        const uint8_t act = translateLookup(decodeUtf8Loose(sp, i, sl, st), fp, fl, tp, tl, rp, rl);
                        if (act == 0u) { std::memcpy(dp, sp + i, st); dp += st; }
                        else if (act == 1u) { std::memcpy(dp, rp, rl); dp += rl; }
                        i += st;
                    }
                }
            });
    }

    if (mode == TENZZA_STR_DYN_LPAD || mode == TENZZA_STR_DYN_RPAD) {
        if (opIn != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
        FlatReader lenR; StrReader padR;
        if (!lenR.init(inputs[1], anyPending) || !isIntDtype(lenR.view.dtype) || !padR.init(inputs[2], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
        const uint64_t rows = std::max({src.rowCount, lenR.rowCount, padR.rowCount, fr});
        if (src.rowCount == 0ull || lenR.rowCount == 0ull || padR.rowCount == 0ull || rows == 0ull) return finalizeEmptyVarchar(dstOut);
        if (badBroadcast(src.rowCount, rows) || badBroadcast(lenR.rowCount, rows) || badBroadcast(padR.rowCount, rows) || (fb && fr != rows)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (const int32_t grc = tryGpuGen(rows, (mode == TENZZA_STR_DYN_RPAD) ? 3u : 2u, 0u, fb, &src, &padR, nullptr, &lenR, nullptr, nullptr, dstOut); grc <= 0) return grc;
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        const bool isRpad = (mode == TENZZA_STR_DYN_RPAD);
        return runVarcharOp(rows, dstOut,
            [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
                const uint8_t *sp = nullptr, *pp = nullptr; uint32_t sl = 0u, pl = 0u; int64_t req = 0ll; bool hi = false;
                if (!bitValid(fb, r) || !src.read(r, sp, sl) || !lenR.readInt(r, req, hi) || !padR.read(r, pp, pl)) { valid = false; return TENZZA_STRING_OK; }
                valid = true; if (!hi && req <= 0ll) { outLen = 0u; return TENZZA_STRING_OK; }
                const uint64_t tgt = hi ? uint64_t(kDynI64Max) : uint64_t(req);
                uint32_t sBytes = 0u; uint64_t sCps = 0ull; padCountUtf8(tgt, sp, sl, sBytes, sCps);
                const uint64_t need = tgt - sCps;
                if (need == 0ull) { outLen = sBytes; return TENZZA_STRING_OK; }
                if (pl == 0u) { dstOut->has_nulls = 3u; return TENZZA_STRING_ERR_INVALID_ARG; }
                uint64_t pCps = 0ull; for (uint32_t i = 0u; i < pl; ) { uint32_t st = 1u; (void)decodeUtf8Loose(pp, i, pl, st); i += st; ++pCps; }
                const uint64_t reps = need / pCps; uint32_t remB = 0u; uint64_t ign = 0ull; padCountUtf8(need % pCps, pp, pl, remB, ign);
                if (reps > kMaxOutBytes / pl || reps * pl + remB > kMaxOutBytes - sBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
                outLen = sBytes + uint32_t(reps * pl + remB); return TENZZA_STRING_OK;
            },
            [&](uint64_t r, uint8_t *dp, uint32_t /*len*/) {
                const uint8_t *sp = nullptr, *pp = nullptr; uint32_t sl = 0u, pl = 0u; int64_t req = 0ll; bool hi = false;
                (void)src.read(r, sp, sl); (void)lenR.readInt(r, req, hi); (void)padR.read(r, pp, pl);
                const uint64_t tgt = hi ? uint64_t(kDynI64Max) : uint64_t(req);
                uint32_t sBytes = 0u; uint64_t sCps = 0ull; padCountUtf8(tgt, sp, sl, sBytes, sCps);
                const uint64_t need = tgt - sCps;
                auto wPad = [&]() {
                    if (need == 0ull || pl == 0u) return;
                    uint64_t pCps = 0ull; for (uint32_t i = 0u; i < pl; ) { uint32_t st = 1u; (void)decodeUtf8Loose(pp, i, pl, st); i += st; ++pCps; }
                    const uint64_t reps = need / pCps; uint32_t remB = 0u; uint64_t ign = 0ull; padCountUtf8(need % pCps, pp, pl, remB, ign);
                    for (uint64_t k = 0ull; k < reps; ++k) { std::memcpy(dp, pp, pl); dp += pl; }
                    if (remB) { std::memcpy(dp, pp, remB); dp += remB; }
                };
                if (isRpad) { if (sBytes) { std::memcpy(dp, sp, sBytes); dp += sBytes; } wPad(); }
                else { wPad(); if (sBytes) std::memcpy(dp, sp, sBytes); }
            });
    }

    // 5d. Single-input string -> VARCHAR transforms: MD5, SHA256, SHA1, HEX, UNHEX, BASE64, URL, UTF8, STRIP_ACCENTS, REGEXP_ESCAPE, UNBIN
    if (opIn != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint64_t rows = std::max(src.rowCount, fr);
    if (src.rowCount == 0ull || rows == 0ull) return finalizeEmptyVarchar(dstOut);
    if (badBroadcast(src.rowCount, rows) || (fb && fr != rows)) return TENZZA_STRING_ERR_INVALID_ARG;
    {
        const uint32_t gop = (mode == TENZZA_STR_DYN_HEX) ? 4u : (mode == TENZZA_STR_DYN_UNHEX) ? 5u
            : (mode == TENZZA_STR_DYN_BASE64_ENC) ? 6u : (mode == TENZZA_STR_DYN_BASE64_DEC) ? 7u
            : (mode == TENZZA_STR_DYN_URL_ENCODE) ? 8u : (mode == TENZZA_STR_DYN_URL_DECODE) ? 9u
            : (mode == TENZZA_STR_DYN_DECODE_UTF8) ? 10u : (mode == TENZZA_STR_DYN_REGEXP_ESCAPE) ? 11u
            : (mode == TENZZA_STR_DYN_UNBIN) ? 12u : (mode == TENZZA_STR_DYN_MD5) ? 14u : 0xFFFFFFFFu;
        if (gop != 0xFFFFFFFFu) {
            if (const int32_t grc = tryGpuGen(rows, gop, 0u, fb, &src, nullptr, nullptr, nullptr, nullptr, nullptr, dstOut); grc <= 0) return grc;
        }
    }
    if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    return runVarcharOp(rows, dstOut,
        [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
            const uint8_t *sp = nullptr; uint32_t sl = 0u;
            if (!bitValid(fb, r) || !src.read(r, sp, sl)) { valid = false; return TENZZA_STRING_OK; }
            valid = true;
            switch (mode) {
            case TENZZA_STR_DYN_MD5: outLen = 32u; return TENZZA_STRING_OK;
            case TENZZA_STR_DYN_SHA256: outLen = 64u; return TENZZA_STRING_OK;
            case TENZZA_STR_DYN_SHA1: outLen = 40u; return TENZZA_STRING_OK;
            case TENZZA_STR_DYN_HEX: if (sl > (kMaxOutBytes >> 1u)) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL; outLen = sl << 1u; return TENZZA_STRING_OK;
            case TENZZA_STR_DYN_UNHEX:
                for (uint32_t i = 0u; i < sl; ++i) if (hexNib(sp[i]) < 0) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                outLen = (sl + 1u) >> 1u; return TENZZA_STRING_OK;
            case TENZZA_STR_DYN_BASE64_ENC:
                if (sl == 0u) return TENZZA_STRING_OK;
                if (((uint64_t(sl) + 2ull) / 3ull) * 4ull > kMaxOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
                outLen = uint32_t(((uint64_t(sl) + 2ull) / 3ull) * 4ull); return TENZZA_STRING_OK;
            case TENZZA_STR_DYN_BASE64_DEC: {
                if (sl == 0u) return TENZZA_STRING_OK;
                if ((sl & 3u) != 0u) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                uint32_t pad = (sp[sl - 1u] == '=') ? 1u : 0u;
                if (sl >= 2u && sp[sl - 2u] == '=') ++pad;
                for (uint32_t i = 0u; i < sl - pad; ++i) if (b64Val(sp[i]) < 0) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                outLen = (sl >> 2u) * 3u - pad; return TENZZA_STRING_OK;
            }
            case TENZZA_STR_DYN_URL_ENCODE: {
                uint64_t n = 0ull; for (uint32_t i = 0u; i < sl; ++i) n += isUrlUnreserved(sp[i]) ? 1ull : 3ull;
                if (n > kMaxOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
                outLen = uint32_t(n); return TENZZA_STRING_OK;
            }
            case TENZZA_STR_DYN_URL_DECODE: {
                uint32_t n = 0u, need = 0u; uint8_t lead = 0u;
                for (uint32_t i = 0u; i < sl; ++i) {
                    uint8_t db = sp[i];
                    if (db == '%' && i + 2u < sl) {
                        const int32_t h = hexNib(sp[i + 1u]), l = hexNib(sp[i + 2u]);
                        if (h >= 0 && l >= 0) { db = uint8_t((h << 4) | l); i += 2u; }
                    }
                    if (!feedUtf8Byte(db, need, lead)) { dstOut->has_nulls = 5u; return TENZZA_STRING_ERR_INVALID_ARG; }
                    ++n;
                }
                if (need != 0u) { dstOut->has_nulls = 5u; return TENZZA_STRING_ERR_INVALID_ARG; }
                outLen = n; return TENZZA_STRING_OK;
            }
            case TENZZA_STR_DYN_DECODE_UTF8:
                if (!isValidUtf8(sp, sl)) { dstOut->has_nulls = 6u; return TENZZA_STRING_ERR_INVALID_ARG; }
                outLen = sl; return TENZZA_STRING_OK;
            case TENZZA_STR_DYN_STRIP_ACCENTS: {
                if (isAllAscii(sp, sl)) { outLen = sl; return TENZZA_STRING_OK; }
                sacc::Writer writer{nullptr, UINT32_MAX};
                if (!writeAccents(sp, sl, writer)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                outLen = writer.Finish();
                return TENZZA_STRING_OK;
            }
            case TENZZA_STR_DYN_REGEXP_ESCAPE: {
                uint64_t n = 0ull; for (uint32_t i = 0u; i < sl; ++i) n += needsQuoteMeta(sp[i]) ? 2ull : 1ull;
                if (n > kMaxOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
                outLen = uint32_t(n); return TENZZA_STRING_OK;
            }
            case TENZZA_STR_DYN_UNBIN:
                for (uint32_t i = 0u; i < sl; ++i) if (sp[i] != '0' && sp[i] != '1') { dstOut->has_nulls = 3u; return TENZZA_STRING_ERR_INVALID_ARG; }
                outLen = (sl + 7u) >> 3u; return TENZZA_STRING_OK;
            default: return TENZZA_STRING_ERR_UNSUPPORTED_OP;
            }
        },
        [&](uint64_t r, uint8_t *dp, uint32_t len) {
            static constexpr char kHexUp[17] = "0123456789ABCDEF";
            static constexpr char kB64[65] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            const uint8_t *sp = nullptr; uint32_t sl = 0u; (void)src.read(r, sp, sl);
            switch (mode) {
            case TENZZA_STR_DYN_MD5: { Md5Ctx ctx{}; ctx.finishHex32(sp, sl, dp); break; }
            case TENZZA_STR_DYN_SHA256: { Sha256Ctx ctx{}; ctx.finishHex64(sp, sl, dp); break; }
            case TENZZA_STR_DYN_SHA1: { Sha1Ctx ctx{}; ctx.finishHex40(sp, sl, dp); break; }
            case TENZZA_STR_DYN_HEX:
                for (uint32_t i = 0u; i < sl; ++i) { dp[i << 1u] = uint8_t(kHexUp[sp[i] >> 4u]); dp[(i << 1u) | 1u] = uint8_t(kHexUp[sp[i] & 15u]); }
                break;
            case TENZZA_STR_DYN_UNHEX: {
                uint32_t pos = 0u, o = 0u;
                if (sl & 1u) { dp[o++] = uint8_t(hexNib(sp[0])); pos = 1u; }
                for (; pos < sl; pos += 2u) dp[o++] = uint8_t((hexNib(sp[pos]) << 4) | hexNib(sp[pos + 1u]));
                break;
            }
            case TENZZA_STR_DYN_BASE64_ENC: {
                uint32_t i = 0u, o = 0u;
                for (; i + 3u <= sl; i += 3u) {
                    const uint32_t v = (uint32_t(sp[i]) << 16u) | (uint32_t(sp[i + 1u]) << 8u) | uint32_t(sp[i + 2u]);
                    dp[o++] = uint8_t(kB64[(v >> 18u) & 63u]); dp[o++] = uint8_t(kB64[(v >> 12u) & 63u]);
                    dp[o++] = uint8_t(kB64[(v >> 6u) & 63u]);  dp[o++] = uint8_t(kB64[v & 63u]);
                }
                const uint32_t rem = sl - i;
                if (rem) {
                    const uint32_t v = (uint32_t(sp[i]) << 16u) | (rem == 2u ? (uint32_t(sp[i + 1u]) << 8u) : 0u);
                    dp[o++] = uint8_t(kB64[(v >> 18u) & 63u]); dp[o++] = uint8_t(kB64[(v >> 12u) & 63u]);
                    dp[o++] = (rem == 2u) ? uint8_t(kB64[(v >> 6u) & 63u]) : '='; dp[o++] = '=';
                }
                break;
            }
            case TENZZA_STR_DYN_BASE64_DEC: {
                for (uint32_t i = 0u, o = 0u; i < sl; i += 4u) {
                    const uint32_t a = uint32_t(b64Val(sp[i])), b = uint32_t(b64Val(sp[i + 1u]));
                    dp[o++] = uint8_t((a << 2u) | (b >> 4u));
                    if (sp[i + 2u] != '=') {
                        const uint32_t c = uint32_t(b64Val(sp[i + 2u]));
                        dp[o++] = uint8_t(((b & 15u) << 4u) | (c >> 2u));
                        if (sp[i + 3u] != '=') dp[o++] = uint8_t(((c & 3u) << 6u) | uint32_t(b64Val(sp[i + 3u])));
                    }
                }
                break;
            }
            case TENZZA_STR_DYN_URL_ENCODE: {
                for (uint32_t i = 0u, o = 0u; i < sl; ++i) {
                    if (isUrlUnreserved(sp[i])) dp[o++] = sp[i];
                    else { dp[o++] = '%'; dp[o++] = uint8_t(kHexUp[sp[i] >> 4u]); dp[o++] = uint8_t(kHexUp[sp[i] & 15u]); }
                }
                break;
            }
            case TENZZA_STR_DYN_URL_DECODE: {
                for (uint32_t i = 0u, o = 0u; i < sl; ++i) {
                    if (sp[i] == '%' && i + 2u < sl) {
                        const int32_t h = hexNib(sp[i + 1u]), l = hexNib(sp[i + 2u]);
                        if (h >= 0 && l >= 0) { dp[o++] = uint8_t((h << 4) | l); i += 2u; continue; }
                    }
                    dp[o++] = sp[i];
                }
                break;
            }
            case TENZZA_STR_DYN_DECODE_UTF8: std::memcpy(dp, sp, sl); break;
            case TENZZA_STR_DYN_STRIP_ACCENTS: {
                if (isAllAscii(sp, sl)) { std::memcpy(dp, sp, sl); break; }
                sacc::Writer writer{dp, len};
                (void)writeAccents(sp, sl, writer);
                writer.Flush();
                break;
            }
            case TENZZA_STR_DYN_REGEXP_ESCAPE:
                for (uint32_t i = 0u, o = 0u; i < sl; ++i) { if (needsQuoteMeta(sp[i])) dp[o++] = '\\'; dp[o++] = sp[i]; }
                break;
            case TENZZA_STR_DYN_UNBIN: {
                uint32_t o = 0u, i = 0u; const uint32_t rem = sl & 7u;
                if (rem) { uint8_t b = 0u; for (uint32_t k = 0u; k < rem; ++k) b = uint8_t((b << 1u) | (sp[i++] == '1')); dp[o++] = b; }
                while (i + 8u <= sl) { uint8_t b = 0u; for (uint32_t k = 0u; k < 8u; ++k) b = uint8_t((b << 1u) | (sp[i++] == '1')); dp[o++] = b; }
                break;
            }
            default: break;
            }
        });
}

} // namespace tenzza::m8
