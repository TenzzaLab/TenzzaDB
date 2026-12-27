// SPDX-License-Identifier: Apache-2.0
// Native Metal UMA dynamic multi-column string ops (TenzzaStringDynamicMode 10..18)
// and UTF-8 aware REVERSE (TENZZA_STR_OP_REVERSE = 33) with DuckDB 1.3.0 parity.
#include "metal_context.hpp"
#include "common/text_and_format/substring.hpp"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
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
int32_t evalDynamicStringTextOp(const TenzzaColumnView *inputs, uint32_t numInputs, uint8_t mode,
                                const char *sep, uint32_t sepLen, uint8_t sepIsNull,
                                TenzzaColumnView *dstOut, int32_t device);
int32_t evalDynamicStringFmtTempOp(const TenzzaColumnView *inputs, uint32_t numInputs, uint8_t mode,
                                   const char *sep, uint32_t sepLen, uint8_t sepIsNull,
                                   TenzzaColumnView *dstOut, int32_t device);
} // namespace tenzza::m8

namespace m8 {
namespace {
constexpr int64_t kSubstrMaxBound = 4294967295LL;
constexpr int64_t kSubstrMinBound = -4294967296LL;
constexpr int64_t kDynI64Min = std::numeric_limits<int64_t>::min();
constexpr uint64_t kMaxOutBytes = 0xFFFFFFFEULL;

inline bool bitValid(const uint64_t *bits, uint64_t row) {
    return !bits || (((bits[row >> 6u] >> (row & 63u)) & 1ull) != 0ull);
}

struct StrReader {
    TenzzaColumnView view{};
    std::shared_ptr<const void> pin;
    bool isConstNull = false;
    bool isDict = false;
    uint64_t rowCount = 0;

    bool init(const TenzzaColumnView &src, bool &anyPending) {
        if (src.dtype != TENZZA_DTYPE_VARCHAR) return false;
        rowCount = src.row_count;
        if (src.storage_kind == TENZZA_STORAGE_FLAT && src.row_count == 1ull &&
            src.has_nulls && !src.d_offs && !src.d_data && !src.d_valid_bits) {
            isConstNull = true;
            return true;
        }
        view = src;
        if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            src.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            auto vp = m8::pinVarchar(src);
            if (!vp) return false;
            m8::fillVarcharView(*vp, view);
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
        } else {
            return false;
        }
        if (m8::isPtrPending(view.d_data) || m8::isPtrPending(view.d_offs) ||
            m8::isPtrPending(view.d_lens) || m8::isPtrPending(view.d_valid_bits) ||
            m8::isPtrPending(view.d_dict_codes) || m8::isPtrPending(view.d_dict_valid_bits) ||
            m8::isPtrPending(view.d_indexed_row_ids)) {
            anyPending = true;
        }
        return true;
    }

    bool read(uint64_t row, const uint8_t *&ptrOut, uint32_t &lenOut) const {
        if (isConstNull) return false;
        uint64_t r = (rowCount == 1ull) ? 0ull : row;
        if (view.d_indexed_row_ids) {
            int32_t mapped = view.d_indexed_row_ids[r];
            if (mapped < 0) return false;
            r = uint64_t(mapped);
        }
        if (!bitValid(view.d_valid_bits, r)) return false;
        uint64_t entry = r;
        if (isDict) {
            uint32_t code = view.d_dict_codes[r];
            if (code == UINT32_MAX || code >= view.dict_cardinality) return false;
            if (!bitValid(view.d_dict_valid_bits, code)) return false;
            entry = code;
        }
        uint32_t off = view.d_offs[entry];
        uint32_t len = view.d_lens ? view.d_lens[entry] : (view.d_offs[entry + 1u] - off);
        ptrOut = (len > 0u && view.d_data) ? (static_cast<const uint8_t *>(view.d_data) + off) : nullptr;
        lenOut = len;
        return true;
    }
};

struct IntReader {
    TenzzaColumnView view{};
    std::shared_ptr<void> pin;
    bool isConstNull = false;
    uint64_t rowCount = 0;

    bool init(const TenzzaColumnView &src, bool &anyPending) {
        const int dt = src.dtype;
        if (dt != TENZZA_DTYPE_I8 && dt != TENZZA_DTYPE_I16 && dt != TENZZA_DTYPE_I32 &&
            dt != TENZZA_DTYPE_I64 && dt != TENZZA_DTYPE_U8 && dt != TENZZA_DTYPE_U16 &&
            dt != TENZZA_DTYPE_U32 && dt != TENZZA_DTYPE_U64) {
            return false;
        }
        rowCount = src.row_count;
        view = src;
        if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            pin = m8::pinFixed(view);
            if (!pin) return false;
            view.d_indexed_row_ids = src.d_indexed_row_ids;
            view.indexed_allow_null_sentinel = src.indexed_allow_null_sentinel;
            if (src.d_indexed_row_ids) view.row_count = src.row_count;
        }
        if (view.storage_kind != TENZZA_STORAGE_FLAT) return false;
        if (view.row_count == 1ull && view.has_nulls && !view.d_data && !view.d_valid_bits) {
            isConstNull = true;
            return true;
        }
        if (view.row_count > 0ull && !view.d_data) return false;
        if (m8::isPtrPending(view.d_data) || m8::isPtrPending(view.d_valid_bits) ||
            m8::isPtrPending(view.d_indexed_row_ids)) {
            anyPending = true;
        }
        return true;
    }

    bool read(uint64_t row, int64_t &valOut, bool &u64HiOut) const {
        u64HiOut = false;
        if (isConstNull) return false;
        uint64_t r = (rowCount == 1ull) ? 0ull : row;
        if (view.d_indexed_row_ids) {
            int32_t mapped = view.d_indexed_row_ids[r];
            if (mapped < 0) return false;
            r = uint64_t(mapped);
        }
        if (!bitValid(view.d_valid_bits, r)) return false;
        const auto *p = static_cast<const uint8_t *>(view.d_data);
        switch (view.dtype) {
            case TENZZA_DTYPE_I8: valOut = reinterpret_cast<const int8_t *>(p)[r]; return true;
            case TENZZA_DTYPE_I16: { int16_t v; std::memcpy(&v, p + r * 2u, 2u); valOut = v; return true; }
            case TENZZA_DTYPE_I32: { int32_t v; std::memcpy(&v, p + r * 4u, 4u); valOut = v; return true; }
            case TENZZA_DTYPE_I64: { int64_t v; std::memcpy(&v, p + r * 8u, 8u); valOut = v; return true; }
            case TENZZA_DTYPE_U8: valOut = int64_t(p[r]); return true;
            case TENZZA_DTYPE_U16: { uint16_t v; std::memcpy(&v, p + r * 2u, 2u); valOut = int64_t(v); return true; }
            case TENZZA_DTYPE_U32: { uint32_t v; std::memcpy(&v, p + r * 4u, 4u); valOut = int64_t(v); return true; }
            case TENZZA_DTYPE_U64: {
                uint64_t v; std::memcpy(&v, p + r * 8u, 8u);
                if (v > uint64_t(std::numeric_limits<int64_t>::max())) {
                    u64HiOut = true;
                    valOut = std::numeric_limits<int64_t>::max();
                } else {
                    valOut = int64_t(v);
                }
                return true;
            }
            default: return false;
        }
    }
};

inline int64_t findNeedle(const uint8_t *h, uint32_t hlen, const uint8_t *n, uint32_t nlen) {
    if (nlen == 0u) return 0ll;
    if (nlen > hlen) return -1ll;
    if (nlen == 1u) {
        const void *p = std::memchr(h, n[0], hlen);
        return p ? int64_t(static_cast<const uint8_t *>(p) - h) : -1ll;
    }
    const uint32_t lim = hlen - nlen;
    const uint8_t n0 = n[0], nl = n[nlen - 1u];
    const uint32_t mid = nlen - 2u;
    for (uint32_t i = 0u; i <= lim; ++i) {
        if (h[i] == n0 && h[i + nlen - 1u] == nl &&
            (mid == 0u || std::memcmp(h + i + 1u, n + 1u, mid) == 0)) {
            return int64_t(i);
        }
    }
    return -1ll;
}

inline int64_t countUtf8Cp(const uint8_t *p, uint32_t len) {
    int64_t cp = 0;
    for (uint32_t i = 0u; i < len; ++i) {
        if ((p[i] & 0xC0u) != 0x80u) ++cp;
    }
    return cp;
}

inline void computeSubstringSpan(const uint8_t *p, uint32_t len, int64_t offset, int64_t reqLen,
                                 bool hasLen, uint32_t &relOff, uint32_t &outLen, bool &rangeErr) {
    relOff = 0u;
    outLen = 0u;
    const int64_t effLen = hasLen ? reqLen : kSubstrMaxBound;
    if (offset < kSubstrMinBound || offset > kSubstrMaxBound ||
        effLen < kSubstrMinBound || effLen > kSubstrMaxBound) {
        rangeErr = true;
        return;
    }
    if (effLen == 0ll || len == 0u) return;
    if (offset < 0ll) {
        uint32_t startPos = 0u, endPos = 0xFFFFFFFFu;
        const int64_t offM1 = offset - 1ll;
        int64_t startCp = (effLen < 0ll) ? (-offM1 - effLen) : (-offM1);
        int64_t endCp = (effLen < 0ll) ? (-offM1) : (-offM1 - effLen);
        if (endCp <= 0ll) endPos = len;
        int64_t curCp = 0ll;
        for (uint32_t i = len; i > 0u; --i) {
            if ((p[i - 1u] & 0xC0u) != 0x80u) {
                ++curCp;
                if (curCp == startCp) { startPos = i; break; }
                else if (curCp == endCp) { endPos = i; }
            }
        }
        while (startPos < len && (p[startPos] & 0xC0u) == 0x80u) ++startPos;
        if (endPos == 0xFFFFFFFFu) return;
        while (endPos < len && (p[endPos] & 0xC0u) == 0x80u) ++endPos;
        if (endPos <= startPos) return;
        relOff = startPos;
        outLen = endPos - startPos;
        return;
    }
    uint32_t startPos = 0xFFFFFFFFu, endPos = len;
    const int64_t offM1 = offset - 1ll;
    int64_t startCp = 0ll, endCp = 0ll;
    if (effLen < 0ll) {
        int64_t s = offM1 + effLen;
        startCp = s > 0ll ? s : 0ll;
        endCp = offM1;
    } else {
        startCp = offM1 > 0ll ? offM1 : 0ll;
        endCp = offM1 + effLen;
    }
    if (endCp <= 0ll || endCp <= startCp) return;
    int64_t curCp = 0ll;
    for (uint32_t i = 0u; i < len; ++i) {
        if ((p[i] & 0xC0u) != 0x80u) {
            if (curCp == startCp) startPos = i;
            else if (curCp == endCp) { endPos = i; break; }
            ++curCp;
        }
    }
    if (startPos == 0xFFFFFFFFu || endPos <= startPos) return;
    relOff = startPos;
    outLen = endPos - startPos;
}

inline void computeLeftRightSpan(const uint8_t *p, uint32_t len, int64_t pos, bool u64Hi,
                                 bool isRight, uint32_t &relOff, uint32_t &outLen, bool &rangeErr) {
    relOff = 0u;
    outLen = 0u;
    if (!isRight) {
        if (u64Hi) { rangeErr = true; return; }
        if (pos >= 0ll) {
            computeSubstringSpan(p, len, 1ll, pos, true, relOff, outLen, rangeErr);
            return;
        }
        int64_t ncp = countUtf8Cp(p, len);
        int64_t eff = ncp + pos;
        if (eff <= 0ll) return;
        computeSubstringSpan(p, len, 1ll, eff, true, relOff, outLen, rangeErr);
        return;
    }
    int64_t ncp = countUtf8Cp(p, len);
    int64_t take = 0ll;
    if (u64Hi || pos >= 0ll) {
        take = (u64Hi || pos >= ncp) ? ncp : pos;
    } else if (pos != kDynI64Min) {
        int64_t neg = -pos;
        int64_t drop = neg < ncp ? neg : ncp;
        take = ncp - drop;
    }
    if (take <= 0ll) return;
    computeSubstringSpan(p, len, ncp - take + 1ll, take, true, relOff, outLen, rangeErr);
}

inline int32_t decodeUtf8GraphemeCp(const uint8_t *p, uint32_t pos, uint32_t len, uint32_t &szOut) {
    const uint8_t u0 = p[pos];
    if (u0 <= 0x7Fu) { szOut = 1u; return int32_t(u0); }
    if (u0 >= 0xC2u && u0 <= 0xDFu) {
        if (pos + 2u <= len && (p[pos + 1u] & 0xC0u) == 0x80u) {
            szOut = 2u;
            return (int32_t(u0 - 0xC0u) << 6) | int32_t(p[pos + 1u] - 0x80u);
        }
        szOut = 1u; return -1;
    }
    if (u0 >= 0xE0u && u0 <= 0xEFu) {
        if (pos + 3u <= len) {
            const uint8_t u1 = p[pos + 1u], u2 = p[pos + 2u];
            if ((u1 & 0xC0u) == 0x80u && (u2 & 0xC0u) == 0x80u &&
                !(u0 == 0xE0u && u1 < 0xA0u) && !(u0 == 0xEDu && (u1 & 0xA0u) == 0xA0u)) {
                szOut = 3u;
                return (int32_t(u0 - 0xE0u) << 12) | (int32_t(u1 - 0x80u) << 6) | int32_t(u2 - 0x80u);
            }
        }
        szOut = 1u; return -1;
    }
    if (u0 >= 0xF0u && u0 <= 0xF4u) {
        if (pos + 4u <= len) {
            const uint8_t u1 = p[pos + 1u], u2 = p[pos + 2u], u3 = p[pos + 3u];
            if ((u1 & 0xC0u) == 0x80u && (u2 & 0xC0u) == 0x80u && (u3 & 0xC0u) == 0x80u &&
                !(u0 == 0xF0u && u1 < 0x90u) && !(u0 == 0xF4u && u1 > 0x8Fu)) {
                szOut = 4u;
                return (int32_t(u0 - 0xF0u) << 18) | (int32_t(u1 - 0x80u) << 12) |
                       (int32_t(u2 - 0x80u) << 6) | int32_t(u3 - 0x80u);
            }
        }
        szOut = 1u; return -1;
    }
    szOut = 1u; return -1;
}

inline bool graphemeBreakStateful(int32_t c1, int32_t c2, int32_t &state) {
    using namespace tenzza::common::text::grapheme;
    const uint8_t p1 = LookupGraphemeProps(c1);
    const uint8_t p2 = LookupGraphemeProps(c2);
    const uint8_t c1Bc = p1 & 0x1Fu, c2Bc = p2 & 0x1Fu;
    const uint8_t c1Icb = (p1 >> 5u) & 0x3u, c2Icb = (p2 >> 5u) & 0x3u;
    int32_t stateBc = state & 0xFF;
    int32_t stateIcb = state >> 8;
    if (stateIcb == 0) {
        if (c1Icb == kIcbConsonant) {
            if (c2Icb == kIcbLinker) stateIcb = 2;
            else if (c2Icb == kIcbExtend) stateIcb = 1;
        }
    } else if (stateIcb == 1) {
        if (c2Icb == kIcbLinker) stateIcb = 2;
        else if (c2Icb != kIcbExtend) stateIcb = 0;
    } else if (stateIcb == 2) {
        if (c2Icb == kIcbConsonant) {
            stateIcb = 0;
            stateBc = kBcStart;
            state = stateBc + (stateIcb << 8);
            return false;
        } else if (c2Icb != kIcbExtend && c2Icb != kIcbLinker) {
            stateIcb = 0;
        }
    }
    if (stateBc == kBcStart) stateBc = int32_t(c1Bc);
    bool gbreak = false;
    if (stateBc == kBcExtPict && c2Bc == kBcZwj) {
        stateBc = kBcEZwg;
    } else if (stateBc == kBcExtPict && c2Bc == kBcExtend) {
        // stay in ExtPict across Extend
    } else if (stateBc == kBcRegionalIndicator && c2Bc == kBcRegionalIndicator) {
        stateBc = kBcOther;
        state = stateBc + (stateIcb << 8);
        return false;
    } else {
        if (c1Bc == kBcCr && c2Bc == kBcLf) gbreak = false;
        else if (c1Bc == kBcControl || c1Bc == kBcCr || c1Bc == kBcLf ||
                 c2Bc == kBcControl || c2Bc == kBcCr || c2Bc == kBcLf) gbreak = true;
        else if ((c1Bc == kBcL && (c2Bc == kBcL || c2Bc == kBcV || c2Bc == kBcLv || c2Bc == kBcLvt)) ||
                 ((c1Bc == kBcLv || c1Bc == kBcV) && (c2Bc == kBcV || c2Bc == kBcT)) ||
                 ((c1Bc == kBcLvt || c1Bc == kBcT) && c2Bc == kBcT)) gbreak = false;
        else if (c2Bc == kBcExtend || c2Bc == kBcZwj || c2Bc == kBcSpacingMark || c1Bc == kBcPrepend) gbreak = false;
        else if (stateBc == kBcEZwg && c2Bc == kBcExtPict) gbreak = false;
        else gbreak = true;
        stateBc = gbreak ? kBcStart : int32_t(c2Bc);
        if (gbreak) stateIcb = 0;
    }
    state = stateBc + (stateIcb << 8);
    return gbreak;
}

inline uint32_t nextGraphemeCluster(const uint8_t *p, uint32_t len, uint32_t start) {
    if (start >= len) return len;
    uint32_t sz = 0u;
    int32_t prev = decodeUtf8GraphemeCp(p, start, len, sz);
    uint32_t pos = start + sz;
    if (prev < 0) return pos;
    int32_t state = 0;
    while (pos < len) {
        uint32_t nsz = 0u;
        const int32_t next = decodeUtf8GraphemeCp(p, pos, len, nsz);
        if (next < 0) break;
        if (graphemeBreakStateful(prev, next, state)) break;
        pos += nsz;
        prev = next;
    }
    return pos;
}

inline void reverseUtf8(const uint8_t *src, uint32_t len, uint8_t *dst) {
    if (len == 0u) return;
    bool isAscii = true;
    for (uint32_t i = 0u; i < len; ++i) {
        if ((src[i] & 0x80u) != 0u) { isAscii = false; break; }
    }
    if (isAscii) {
        for (uint32_t i = 0u; i < len; ++i) dst[i] = src[len - 1u - i];
        return;
    }
    uint32_t pos = 0u;
    uint32_t writeEnd = len;
    while (pos < len) {
        const uint32_t nextPos = nextGraphemeCluster(src, len, pos);
        const uint32_t clen = nextPos - pos;
        writeEnd -= clen;
        std::memcpy(dst + writeEnd, src + pos, clen);
        pos = nextPos;
    }
}

struct DevBuf {
    void *ptr = nullptr;
    ~DevBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t bytes) {
        return !tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) && ptr != nullptr;
    }
    void *release() { void *p = ptr; ptr = nullptr; return p; }
};

void resetOut(TenzzaColumnView *dst, int32_t dt) {
    std::memset(dst, 0, sizeof(*dst));
    dst->dtype = dt;
    dst->storage_kind = TENZZA_STORAGE_FLAT;
}
} // namespace

int32_t evalDynamicStringOp(const TenzzaColumnView *inputs, uint32_t numInputs, uint8_t mode,
                            const char *sep, uint32_t sepLen, uint8_t sepIsNull,
                            TenzzaColumnView *dstOut, int32_t device) {
    if (device || !dstOut) return TENZZA_STRING_ERR_INVALID_ARG;
    if ((mode >= TENZZA_STR_DYN_MATH_UNARY_F64 && mode <= TENZZA_STR_DYN_TS_DIFF_INTERVAL) ||
        mode == TENZZA_STR_DYN_STRPTIME || mode == TENZZA_STR_DYN_MATH_EXT ||
        (mode >= TENZZA_STR_DYN_PRINTF_FMT && mode <= TENZZA_STR_DYN_CAST_EXT)) {
        return tenzza::m8::evalDynamicStringFmtTempOp(
            inputs, numInputs, mode, sep, sepLen, sepIsNull, dstOut, device);
    }
    if (mode >= TENZZA_STR_DYN_REVERSE_UNSUP_MASK && mode <= TENZZA_STR_DYN_SIMILARITY) {
        return tenzza::m8::evalDynamicStringTextOp(
            inputs, numInputs, mode, sep, sepLen, sepIsNull, dstOut, device);
    }
    int32_t outDt = TENZZA_DTYPE_VARCHAR;
    if (mode == TENZZA_STR_DYN_CONTAINS_2COL || mode == TENZZA_STR_DYN_PREFIX_2COL ||
        mode == TENZZA_STR_DYN_SUFFIX_2COL) {
        outDt = TENZZA_DTYPE_BOOL;
    } else if (mode == TENZZA_STR_DYN_STRPOS_2COL) {
        outDt = TENZZA_DTYPE_I64;
    } else if (mode >= TENZZA_STR_DYN_SUBSTRING_UTF8 && mode <= TENZZA_STR_DYN_REPEAT) {
        outDt = TENZZA_DTYPE_VARCHAR;
    } else {
        resetOut(dstOut, TENZZA_DTYPE_VARCHAR);
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    resetOut(dstOut, outDt);
    if (!inputs || numInputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool hasFilter = (sepIsNull != 0u);
    if (hasFilter && numInputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t opInputs = hasFilter ? (numInputs - 1u) : numInputs;
    const uint64_t *filterBits = hasFilter ? inputs[numInputs - 1u].d_valid_bits : nullptr;
    const uint64_t filterRows = hasFilter ? inputs[numInputs - 1u].row_count : 0ull;

    bool anyPending = filterBits && m8::isPtrPending(filterBits);
    uint64_t rows = filterRows;
    for (uint32_t i = 0u; i < opInputs; ++i) {
        if (inputs[i].row_count > rows) rows = inputs[i].row_count;
    }
    if (rows == 0ull) {
        dstOut->row_count = 0ull;
        if (outDt == TENZZA_DTYPE_VARCHAR) {
            DevBuf offs;
            if (!offs.alloc(4u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
            static_cast<uint32_t *>(offs.ptr)[0] = 0u;
            dstOut->d_offs = static_cast<uint32_t *>(offs.release());
        }
        return TENZZA_STRING_OK;
    }
    if (rows >= uint64_t(INT32_MAX)) return TENZZA_STRING_ERR_INVALID_ARG;
    const size_t maskWords = size_t((rows + 63ull) / 64ull);

    if (mode >= TENZZA_STR_DYN_CONTAINS_2COL && mode <= TENZZA_STR_DYN_SUFFIX_2COL) {
        if (opInputs != 2u) return TENZZA_STRING_ERR_INVALID_ARG;
        StrReader hay, ndl;
        if (!hay.init(inputs[0], anyPending) || !ndl.init(inputs[1], anyPending)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if ((hay.rowCount != rows && hay.rowCount != 1ull) ||
            (ndl.rowCount != rows && ndl.rowCount != 1ull)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        DevBuf data, valid;
        const size_t elemSz = (outDt == TENZZA_DTYPE_BOOL) ? 1u : 8u;
        if (!data.alloc(size_t(rows) * elemSz) || !valid.alloc(maskWords * 8u)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        // Metal 4 GPU fast path for large 2-col dynamic string predicates/strpos
        if (rows >= 2048ull && !hay.isConstNull && !ndl.isConstNull &&
            !hay.view.d_indexed_row_ids && !ndl.view.d_indexed_row_ids) {
            struct StrDynCol {
                uint64_t data, offs, lens, valid, codes, dictValid;
                uint32_t isDict, dictCard, isScalar, pad;
            };
            struct StrDynCmpCfg {
                uint32_t rows, mode, hasFilter, pad;
                StrDynCol hay, ndl;
            };
            auto fillCol = [&](const StrReader &sr, StrDynCol &dc) -> bool {
                dc = {};
                dc.isDict = sr.isDict ? 1u : 0u;
                dc.dictCard = sr.view.dict_cardinality;
                dc.isScalar = (sr.rowCount == 1ull) ? 1u : 0u;
                const uint64_t nElem = sr.isDict ? uint64_t(sr.view.dict_cardinality) : sr.rowCount;
                if (sr.view.d_data && sr.view.byte_count && !m8::resolveSpan(sr.view.d_data, sr.view.byte_count, dc.data)) return false;
                if (nElem && !m8::resolveSpan(sr.view.d_offs, (nElem + (sr.view.d_lens ? 0ull : 1ull)) * 4ull, dc.offs)) return false;
                if (sr.view.d_lens && nElem && !m8::resolveSpan(sr.view.d_lens, nElem * 4ull, dc.lens)) return false;
                if (sr.view.d_valid_bits && sr.rowCount && !m8::resolveSpan(sr.view.d_valid_bits, ((sr.rowCount + 63ull) / 64ull) * 8ull, dc.valid)) return false;
                if (sr.isDict && sr.rowCount && !m8::resolveSpan(sr.view.d_dict_codes, sr.rowCount * 4ull, dc.codes)) return false;
                if (sr.isDict && sr.view.d_dict_valid_bits && nElem && !m8::resolveSpan(sr.view.d_dict_valid_bits, ((nElem + 63ull) / 64ull) * 8ull, dc.dictValid)) return false;
                return true;
            };
            StrDynCmpCfg gcfg{};
            gcfg.rows = uint32_t(rows);
            gcfg.mode = (mode == TENZZA_STR_DYN_CONTAINS_2COL) ? 0u
                      : (mode == TENZZA_STR_DYN_STRPOS_2COL) ? 1u
                      : (mode == TENZZA_STR_DYN_PREFIX_2COL) ? 2u : 3u;
            gcfg.hasFilter = filterBits ? 1u : 0u;
            DevBuf anyNullBuf;
            if (fillCol(hay, gcfg.hay) && fillCol(ndl, gcfg.ndl) && anyNullBuf.alloc(4u)) {
                bool okGpu = false;
                {
                    m8::BatchScope batch;
                    if (m8::fillZero(anyNullBuf.ptr, 4u) &&
                        m8::dispatch("str_dyn_cmp2col", maskWords * 64u,
                                     {filterBits, data.ptr, valid.ptr, anyNullBuf.ptr},
                                     &gcfg, sizeof(gcfg))) {
                        okGpu = true;
                    }
                }
                if (okGpu) {
                    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                    bool anyNullGpu = (*static_cast<const uint32_t *>(anyNullBuf.ptr) != 0u);
                    dstOut->row_count = rows;
                    dstOut->byte_count = rows * elemSz;
                    dstOut->d_data = data.release();
                    if (anyNullGpu) {
                        dstOut->d_valid_bits = static_cast<uint64_t *>(valid.release());
                        dstOut->has_nulls = 1u;
                    } else {
                        dstOut->d_valid_bits = nullptr;
                        dstOut->has_nulls = 0u;
                    }
                    return TENZZA_STRING_OK;
                }
            }
        }
        if (anyPending && !m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        std::memset(valid.ptr, 0, maskWords * 8u);
        auto *vbits = static_cast<uint64_t *>(valid.ptr);
        auto *bOut = (outDt == TENZZA_DTYPE_BOOL) ? static_cast<uint8_t *>(data.ptr) : nullptr;
        auto *iOut = (outDt == TENZZA_DTYPE_I64) ? static_cast<int64_t *>(data.ptr) : nullptr;
        bool anyNull = false;
        for (uint64_t r = 0ull; r < rows; ++r) {
            const uint8_t *hp = nullptr, *np = nullptr;
            uint32_t hlen = 0u, nlen = 0u;
            if (!bitValid(filterBits, r) || !hay.read(r, hp, hlen) || !ndl.read(r, np, nlen)) {
                anyNull = true;
                if (bOut) bOut[r] = 0u;
                if (iOut) iOut[r] = 0ll;
                continue;
            }
            vbits[r >> 6u] |= (1ull << (r & 63u));
            if (nlen == 0u) {
                if (bOut) bOut[r] = 1u;
                if (iOut) iOut[r] = 1ll;
            } else if (mode == TENZZA_STR_DYN_PREFIX_2COL) {
                bOut[r] = (nlen <= hlen && std::memcmp(hp, np, nlen) == 0) ? 1u : 0u;
            } else if (mode == TENZZA_STR_DYN_SUFFIX_2COL) {
                bOut[r] = (nlen <= hlen && std::memcmp(hp + (hlen - nlen), np, nlen) == 0) ? 1u : 0u;
            } else if (mode == TENZZA_STR_DYN_CONTAINS_2COL) {
                bOut[r] = (findNeedle(hp, hlen, np, nlen) >= 0ll) ? 1u : 0u;
            } else {
                int64_t mp = findNeedle(hp, hlen, np, nlen);
                iOut[r] = (mp < 0ll) ? 0ll : (countUtf8Cp(hp, uint32_t(mp)) + 1ll);
            }
        }
        dstOut->row_count = rows;
        dstOut->d_data = data.release();
        if (anyNull) {
            dstOut->d_valid_bits = static_cast<uint64_t *>(valid.release());
            dstOut->has_nulls = 1u;
        }
        return TENZZA_STRING_OK;
    }

    StrReader src;
    IntReader arg1, arg2;
    bool hasArg1 = false, hasArg2 = false;
    if (mode == TENZZA_STR_DYN_REVERSE) {
        if (opInputs != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
    } else if (mode == TENZZA_STR_DYN_SUBSTRING_UTF8) {
        if (opInputs != 2u && opInputs != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
        hasArg1 = true;
        hasArg2 = (opInputs == 3u);
    } else {
        if (opInputs != 2u) return TENZZA_STRING_ERR_INVALID_ARG;
        hasArg1 = true;
    }
    if (!src.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
    if (src.rowCount != rows && src.rowCount != 1ull) return TENZZA_STRING_ERR_INVALID_ARG;
    if (hasArg1 && (!arg1.init(inputs[1], anyPending) || (arg1.rowCount != rows && arg1.rowCount != 1ull))) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (hasArg2 && (!arg2.init(inputs[2], anyPending) || (arg2.rowCount != rows && arg2.rowCount != 1ull))) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (anyPending && !m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    DevBuf offsBuf, lensBuf, validBuf;
    if (!offsBuf.alloc((size_t(rows) + 1u) * 4u) || !lensBuf.alloc(size_t(rows) * 4u) ||
        !validBuf.alloc(maskWords * 8u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    std::memset(validBuf.ptr, 0, maskWords * 8u);
    auto *offs = static_cast<uint32_t *>(offsBuf.ptr);
    auto *lens = static_cast<uint32_t *>(lensBuf.ptr);
    auto *vbits = static_cast<uint64_t *>(validBuf.ptr);
    std::vector<uint32_t> sliceRelOffs;
    if (mode >= TENZZA_STR_DYN_SUBSTRING_UTF8 && mode <= TENZZA_STR_DYN_RIGHT_UTF8) {
        sliceRelOffs.resize(size_t(rows), 0u);
    }
    bool anyNull = false;
    uint64_t totalBytes = 0ull;
    offs[0] = 0u;
    for (uint64_t r = 0ull; r < rows; ++r) {
        const uint8_t *sp = nullptr;
        uint32_t slen = 0u;
        int64_t v1 = 0ll, v2 = 0ll;
        bool u1Hi = false, u2Hi = false;
        bool ok = bitValid(filterBits, r) && src.read(r, sp, slen) &&
                  (!hasArg1 || arg1.read(r, v1, u1Hi)) &&
                  (!hasArg2 || arg2.read(r, v2, u2Hi));
        if (!ok) {
            anyNull = true;
            lens[r] = 0u;
            offs[r + 1u] = uint32_t(totalBytes);
            continue;
        }
        uint32_t outLen = 0u;
        if (mode == TENZZA_STR_DYN_REVERSE) {
            outLen = slen;
        } else if (mode == TENZZA_STR_DYN_REPEAT) {
            if (slen == 0u || (!u1Hi && v1 <= 0ll)) {
                outLen = 0u;
            } else if (u1Hi || uint64_t(v1) > kMaxOutBytes || uint64_t(slen) > kMaxOutBytes / uint64_t(v1)) {
                return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
            } else {
                outLen = uint32_t(uint64_t(slen) * uint64_t(v1));
            }
        } else {
            uint32_t rel = 0u;
            bool rangeErr = false;
            if (mode == TENZZA_STR_DYN_SUBSTRING_UTF8) {
                if (u1Hi || (hasArg2 && u2Hi)) rangeErr = true;
                else {
                    if (sepLen == 1u && sep && sep[0]) {
                        v1 = tenzza::common::text::ClampAsciiCursor(slen, v1, v2);
                    }
                    computeSubstringSpan(sp, slen, v1, v2, hasArg2, rel, outLen, rangeErr);
                }
            } else {
                computeLeftRightSpan(sp, slen, v1, u1Hi, mode == TENZZA_STR_DYN_RIGHT_UTF8, rel, outLen, rangeErr);
            }
            if (rangeErr) {
                dstOut->has_nulls = 2u;
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            sliceRelOffs[size_t(r)] = rel;
        }
        vbits[r >> 6u] |= (1ull << (r & 63u));
        lens[r] = outLen;
        if (totalBytes + uint64_t(outLen) > kMaxOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        totalBytes += uint64_t(outLen);
        offs[r + 1u] = uint32_t(totalBytes);
    }

    DevBuf dataBuf;
    if (totalBytes > 0ull && !dataBuf.alloc(size_t(totalBytes))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    auto *outChars = static_cast<uint8_t *>(dataBuf.ptr);
    if (totalBytes > 0ull) {
        for (uint64_t r = 0ull; r < rows; ++r) {
            const uint32_t outLen = lens[r];
            if (outLen == 0u) continue;
            const uint8_t *sp = nullptr;
            uint32_t slen = 0u;
            (void)src.read(r, sp, slen);
            uint8_t *dp = outChars + offs[r];
            if (mode == TENZZA_STR_DYN_REVERSE) {
                reverseUtf8(sp, slen, dp);
            } else if (mode == TENZZA_STR_DYN_REPEAT) {
                std::memcpy(dp, sp, slen);
                for (uint32_t off = slen; off < outLen; off += slen) {
                    uint32_t chunk = std::min<uint32_t>(outLen - off, slen);
                    std::memcpy(dp + off, dp, chunk);
                }
            } else {
                std::memcpy(dp, sp + sliceRelOffs[size_t(r)], outLen);
            }
        }
    }
    dstOut->row_count = rows;
    dstOut->byte_count = totalBytes;
    dstOut->d_data = totalBytes > 0ull ? dataBuf.release() : nullptr;
    dstOut->d_offs = static_cast<uint32_t *>(offsBuf.release());
    dstOut->d_lens = static_cast<uint32_t *>(lensBuf.release());
    if (anyNull) {
        dstOut->d_valid_bits = static_cast<uint64_t *>(validBuf.release());
        dstOut->has_nulls = 1u;
    }
    return TENZZA_STRING_OK;
}

int32_t evalReverseFlatOp(const TenzzaColumnView *src, TenzzaColumnView *dst, int32_t device) {
    if (device || !src || !dst) return TENZZA_STRING_ERR_INVALID_ARG;
    TenzzaColumnView owned{};
    int32_t rc = evalDynamicStringOp(src, 1u, TENZZA_STR_DYN_REVERSE, nullptr, 0u, 0u, &owned, device);
    if (rc != TENZZA_STRING_OK) return rc;
    const bool callerPreAlloc = (dst->d_offs != nullptr);
    if (!callerPreAlloc) {
        *dst = owned;
        return TENZZA_STRING_OK;
    }
    if (owned.byte_count > dst->byte_count) {
        dst->byte_count = owned.byte_count;
        if (owned.d_data) tenzza_device_free(owned.d_data, device);
        if (owned.d_offs) tenzza_device_free(owned.d_offs, device);
        if (owned.d_lens) tenzza_device_free(owned.d_lens, device);
        if (owned.d_valid_bits) tenzza_device_free(owned.d_valid_bits, device);
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    if (owned.byte_count && dst->d_data && owned.d_data) {
        std::memcpy(dst->d_data, owned.d_data, size_t(owned.byte_count));
    }
    if (owned.d_offs && dst->d_offs) {
        std::memcpy(dst->d_offs, owned.d_offs, (size_t(owned.row_count) + 1u) * 4u);
    }
    if (owned.d_lens && dst->d_lens && owned.row_count) {
        std::memcpy(dst->d_lens, owned.d_lens, size_t(owned.row_count) * 4u);
    }
    if (dst->d_valid_bits && owned.row_count) {
        size_t mb = ((size_t(owned.row_count) + 63u) / 64u) * 8u;
        if (owned.d_valid_bits) std::memcpy(dst->d_valid_bits, owned.d_valid_bits, mb);
        else std::memset(dst->d_valid_bits, 0xFF, mb);
    }
    dst->row_count = owned.row_count;
    dst->byte_count = owned.byte_count;
    dst->has_nulls = owned.has_nulls;
    if (owned.d_data) tenzza_device_free(owned.d_data, device);
    if (owned.d_offs) tenzza_device_free(owned.d_offs, device);
    if (owned.d_lens) tenzza_device_free(owned.d_lens, device);
    if (owned.d_valid_bits) tenzza_device_free(owned.d_valid_bits, device);
    return TENZZA_STRING_OK;
}
} // namespace m8
