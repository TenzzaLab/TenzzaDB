// SPDX-License-Identifier: Apache-2.0
// Native Metal UMA Dynamic Math, Interval, Strptime, Printf/Format, Temporal-Ext,
// and Cast-Ext Operators (TenzzaStringDynamicMode 37..40, 63, 65, 77..79).
// Backed by single-source engine/common/ semantics, calendar, float, and printf/cast headers.
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include "common/semantics/datetime_calendar.hpp"
#include "common/semantics/duckdb_semantics.hpp"
#include "common/semantics/soft_f64_i128.hpp"
#include "common/text_and_format/float_format.hpp"
#include "common/text_and_format/printf_and_cast_rules.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_string_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::m8 {
namespace {

using namespace tenzza::common::calendar;
namespace sem = tenzza::common::semantics;
namespace pf = tenzza::common::text::printf_cast;

constexpr double kDuckDbPi = 3.14159265358979323846;
constexpr uint64_t kMaxOutBytes = 0xFFFFFFFEULL;

inline bool bitValid(const uint64_t *bits, uint64_t row) {
    return !bits || (((bits[row >> 6u] >> (row & 63u)) & 1ull) != 0ull);
}

inline bool checkedAddI64(int64_t a, int64_t b, int64_t &out) {
    const __int128 s = static_cast<__int128>(a) + static_cast<__int128>(b);
    if (s > static_cast<__int128>(INT64_MAX) || s < static_cast<__int128>(INT64_MIN)) return false;
    out = static_cast<int64_t>(s);
    return true;
}

inline bool checkedMulI64(int64_t a, int64_t b, int64_t &out) {
    const __int128 p = static_cast<__int128>(a) * static_cast<__int128>(b);
    if (p > static_cast<__int128>(INT64_MAX) || p < static_cast<__int128>(INT64_MIN)) return false;
    out = static_cast<int64_t>(p);
    return true;
}

inline size_t dtypeWidth(int32_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_BOOL: case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: return 1u;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
    case TENZZA_DTYPE_I128: return 16u;
    default: return 8u;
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
    bool init(uint64_t rows, int32_t dt) {
        const size_t mw = size_t((rows + 63ull) / 64ull);
        const size_t db = size_t(rows) * dtypeWidth(dt);
        if (!data.alloc(db) || !valid.alloc(mw * 8u)) return false;
        std::memset(data.ptr, 0, db);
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
        if (!valid) { anyNull = true; outLen = 0u; }
        else vbits[r >> 6u] |= (1ull << (r & 63u));
        if (totalBytes + uint64_t(outLen) > kMaxOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        lens[r] = outLen; totalBytes += uint64_t(outLen); offs[r + 1u] = uint32_t(totalBytes);
    }
    DevBuf dataBuf;
    if (totalBytes > 0ull) {
        if (!dataBuf.alloc(size_t(totalBytes))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        auto *dstChars = static_cast<uint8_t *>(dataBuf.ptr);
        for (uint64_t r = 0ull; r < rows; ++r) {
            if (lens[r] == 0u) continue;
            writeRow(r, dstChars + offs[r], lens[r]);
        }
    }
    dstOut->d_data = totalBytes > 0ull ? dataBuf.release() : nullptr;
    dstOut->d_offs = static_cast<uint32_t *>(offsBuf.release());
    dstOut->d_lens = static_cast<uint32_t *>(lensBuf.release());
    if (anyNull) { dstOut->d_valid_bits = static_cast<uint64_t *>(validBuf.release()); dstOut->has_nulls = 1u; }
    dstOut->row_count = rows; dstOut->byte_count = totalBytes;
    return TENZZA_STRING_OK;
}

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
            const int32_t mapped = view.d_indexed_row_ids[r];
            if (mapped < 0) return false;
            r = uint64_t(mapped);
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

    template <typename T> T at(uint64_t idx) const { return static_cast<const T *>(view.d_data)[idx]; }

    int64_t readI64(uint64_t idx) const {
        switch (view.dtype) {
        case TENZZA_DTYPE_I8: return int64_t(at<int8_t>(idx));
        case TENZZA_DTYPE_I16: return int64_t(at<int16_t>(idx));
        case TENZZA_DTYPE_I32: return int64_t(at<int32_t>(idx));
        case TENZZA_DTYPE_I64: return at<int64_t>(idx);
        case TENZZA_DTYPE_U8: return int64_t(at<uint8_t>(idx));
        case TENZZA_DTYPE_U16: return int64_t(at<uint16_t>(idx));
        case TENZZA_DTYPE_U32: return int64_t(at<uint32_t>(idx));
        default: return int64_t(at<uint64_t>(idx));
        }
    }

    __int128 readI128(uint64_t idx) const {
        if (view.dtype == TENZZA_DTYPE_I128) {
            const TenzzaI128 w = at<TenzzaI128>(idx);
            return (static_cast<__int128>(w.hi) << 64u) | static_cast<unsigned __int128>(w.lo);
        }
        if (view.dtype == TENZZA_DTYPE_U64) return static_cast<__int128>(at<uint64_t>(idx));
        return static_cast<__int128>(readI64(idx));
    }
};

inline TenzzaI128 packInterval(int32_t months, int32_t days, int64_t micros) {
    TenzzaI128 out{}; PackIntervalToWords(months, days, micros, out.lo, out.hi); return out;
}
inline void unpackInterval(const TenzzaI128 &iv, int64_t &mo, int64_t &da, int64_t &mi) {
    UnpackIntervalFromWords(iv.lo, iv.hi, mo, da, mi);
}
template <typename T> inline T pow10T(uint32_t p) { T v = 1; for (uint32_t i = 0u; i < p; ++i) v *= 10; return v; }

template <typename T>
inline T evalDecimalRound(T x, uint32_t sc, int32_t p1, uint32_t subop, int32_t maxDec) {
    if (subop == 20u && sc > 0u) { const T p10 = pow10T<T>(sc); return (x < 0) ? (((x + 1) / p10) - 1) : (x / p10); }
    if (subop == 21u && sc > 0u) { const T p10 = pow10T<T>(sc); return (x <= 0) ? (x / p10) : (((x - 1) / p10) + 1); }
    if (subop == 22u && sc > 0u) return x / pow10T<T>(sc);
    if (subop == 23u) {
        if (p1 < 0) {
            const int32_t sd = -p1 + int32_t(sc);
            if (sd > maxDec) return 0;
            const T dp = pow10T<T>(uint32_t(sd)), mp = pow10T<T>(uint32_t(-p1)), add = dp / 2;
            return (((x < 0) ? (x - add) : (x + add)) / dp) * mp;
        }
        if (p1 < int32_t(sc)) {
            const T p10 = pow10T<T>(sc - uint32_t(p1)), add = p10 / 2;
            return ((x < 0) ? (x - add) : (x + add)) / p10;
        }
    }
    return x;
}

inline int64_t gcdI64(int64_t a, int64_t b, bool &ovf) {
    if ((a == INT64_MIN && b == -1ll) || (a == -1ll && b == INT64_MIN)) return 1ll;
    while (true) {
        if (a == 0ll) { if (b == INT64_MIN) { ovf = true; return 0ll; } return b < 0ll ? -b : b; }
        b %= a;
        if (b == 0ll) { if (a == INT64_MIN) { ovf = true; return 0ll; } return a < 0ll ? -a : a; }
        a %= b;
    }
}

inline bool isSpaceByte(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }
inline uint8_t toLowerByte(uint8_t c) { return (c >= 'A' && c <= 'Z') ? uint8_t(c + 32u) : c; }
inline int32_t hexVal(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// ---------------------------------------------------------------------------
// STRPTIME Compiler & Evaluator (Mode 63)
// ---------------------------------------------------------------------------

enum StrpTokKind : uint8_t {
    kSpLit = 0u, kSpYear4 = 1u, kSpYear2 = 2u, kSpMonth = 3u, kSpDay = 4u,
    kSpHour24 = 5u, kSpHour12 = 6u, kSpMin = 7u, kSpSec = 8u,
    kSpMicros = 9u, kSpMillis = 10u, kSpNanos = 11u, kSpAmPm = 12u,
    kSpMonthAbbr = 13u, kSpMonthFull = 14u, kSpDoy = 15u, kSpUtcOff = 16u,
    kSpWdayAbbr = 17u, kSpWdayFull = 18u, kSpWday06 = 19u, kSpWday17 = 20u
};
struct StrpTok { uint8_t kind, litOff, litLen, maxW; };
struct StrpProg {
    uint8_t numToks = 0u, hasTz = 0u, tryMode = 0u, nsMode = 0u;
    uint8_t lits[128]{};
    StrpTok toks[48]{};
};

inline bool compileStrptimeFmt(const char *fmt, uint32_t fmtLen, uint8_t tryMode,
                               uint8_t nsMode, StrpProg &out) {
    out = StrpProg{}; out.tryMode = tryMode; out.nsMode = nsMode;
    if (!fmt || fmtLen == 0u || fmtLen > 128u) return false;
    uint8_t litUsed = 0u, ntoks = 0u, cs = 0u, cl = 0u;
    auto pushLitByte = [&](uint8_t b) {
        if (litUsed >= 128u) return false;
        if (cl == 0u) cs = litUsed;
        out.lits[litUsed++] = b; ++cl; return true;
    };
    auto flushLit = [&]() {
        if (cl == 0u) return true;
        if (ntoks >= 48u) return false;
        out.toks[ntoks++] = StrpTok{kSpLit, cs, cl, 0u}; cl = 0u; return true;
    };
    auto pushTok = [&](uint8_t k, uint8_t mw) {
        if (ntoks >= 48u) return false;
        out.toks[ntoks++] = StrpTok{k, 0u, 0u, mw}; return true;
    };
    auto pushCh = [&](uint8_t ch) {
        if (litUsed >= 128u || ntoks >= 48u) return false;
        out.lits[litUsed] = ch; out.toks[ntoks++] = StrpTok{kSpLit, litUsed++, 1u, 0u}; return true;
    };
    for (uint32_t i = 0u; i < fmtLen; ++i) {
        if (fmt[i] != '%') { if (!pushLitByte(uint8_t(fmt[i]))) return false; continue; }
        if (i + 1u >= fmtLen) return false;
        char c = fmt[++i];
        if (c == '%') { if (!pushLitByte('%')) return false; continue; }
        if (!flushLit()) return false;
        if (c == '-') { if (i + 1u >= fmtLen) return false; c = fmt[++i]; }
        if (c == 'T' || c == 'X') {
            if (!pushTok(kSpHour24, 2u) || !pushCh(':') || !pushTok(kSpMin, 2u) ||
                !pushCh(':') || !pushTok(kSpSec, 2u)) return false;
            continue;
        }
        if (c == 'x' || c == 'c') {
            if (!pushTok(kSpYear4, 4u) || !pushCh('-') || !pushTok(kSpMonth, 2u) ||
                !pushCh('-') || !pushTok(kSpDay, 2u)) return false;
            if (c == 'c' && (!pushCh(' ') || !pushTok(kSpHour24, 2u) || !pushCh(':') ||
                             !pushTok(kSpMin, 2u) || !pushCh(':') || !pushTok(kSpSec, 2u))) return false;
            continue;
        }
        uint8_t kind = 0u, mw = 0u;
        switch (c) {
        case 'Y': kind = kSpYear4; mw = 4u; break;     case 'y': kind = kSpYear2; mw = 2u; break;
        case 'm': kind = kSpMonth; mw = 2u; break;     case 'd': kind = kSpDay; mw = 2u; break;
        case 'H': kind = kSpHour24; mw = 2u; break;    case 'I': kind = kSpHour12; mw = 2u; break;
        case 'M': kind = kSpMin; mw = 2u; break;       case 'S': kind = kSpSec; mw = 2u; break;
        case 'f': kind = kSpMicros; mw = 6u; break;    case 'g': kind = kSpMillis; mw = 3u; break;
        case 'n': kind = kSpNanos; mw = 9u; break;     case 'p': kind = kSpAmPm; mw = 2u; break;
        case 'b': case 'h': kind = kSpMonthAbbr; mw = 3u; break;
        case 'B': kind = kSpMonthFull; mw = 9u; break; case 'j': kind = kSpDoy; mw = 3u; break;
        case 'z': kind = kSpUtcOff; mw = 9u; out.hasTz = 1u; break;
        case 'a': kind = kSpWdayAbbr; mw = 3u; break;  case 'A': kind = kSpWdayFull; mw = 9u; break;
        case 'w': kind = kSpWday06; mw = 1u; break;    case 'u': kind = kSpWday17; mw = 1u; break;
        default: return false;
        }
        if (!pushTok(kind, mw)) return false;
    }
    if (!flushLit()) return false;
    out.numToks = ntoks;
    return true;
}

inline int32_t matchCiList(const uint8_t *p, uint32_t &pos, uint32_t len,
                           const char *const *names, const uint8_t *lens, int32_t count) {
    for (int32_t i = 0; i < count; ++i) {
        const uint32_t nl = lens ? uint32_t(lens[i]) : 3u;
        if (pos + nl > len) continue;
        bool eq = true;
        for (uint32_t k = 0u; k < nl; ++k) {
            if (toLowerByte(p[pos + k]) != uint8_t(names[i][k])) { eq = false; break; }
        }
        if (eq) { pos += nl; return i; }
    }
    return -1;
}

inline bool matchCiWordTail(const uint8_t *p, uint32_t pos, uint32_t len, const char *w, uint32_t wl) {
    if (pos + wl > len) return false;
    for (uint32_t i = 0u; i < wl; ++i) if (toLowerByte(p[pos + i]) != uint8_t(w[i])) return false;
    uint32_t tail = pos + wl;
    while (tail < len && isSpaceByte(p[tail])) ++tail;
    return tail == len;
}

inline bool parseStrptimeRow(const StrpProg &prog, const uint8_t *p, uint32_t len, int64_t &tsOut) {
    int32_t year = 1900, month = 1, day = 1, hour = 0, minute = 0, sec = 0, subNs = 0;
    int32_t ampm = 0, doyVal = 0, tzOffSec = 0;
    bool hasMd = false; uint32_t pos = 0u;
    {
        uint32_t sp = 0u; while (sp < len && isSpaceByte(p[sp])) ++sp;
        int32_t spec = matchCiWordTail(p, sp, len, "infinity", 8u) ? 1
                     : (matchCiWordTail(p, sp, len, "-infinity", 9u) ? 2
                     : (matchCiWordTail(p, sp, len, "epoch", 5u) ? 3 : 0));
        if (spec != 0) {
            if (prog.tryMode != 0u) {
                const int64_t d1900 = DaysFromCivil(1900, 1, 1);
                tsOut = prog.nsMode ? (d1900 * 86400000000000ll) : (d1900 * 86400000000ll);
                return true;
            }
            tsOut = (spec == 1) ? INT64_MAX : ((spec == 2) ? -INT64_MAX : 0ll);
            return true;
        }
    }
    static constexpr const char *kMonA[12] = {"jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"};
    static constexpr const char *kMonF[12] = {"january","february","march","april","may","june","july","august","september","october","november","december"};
    static constexpr uint8_t kMonFL[12] = {7,8,5,5,3,4,4,6,9,7,8,8};
    static constexpr const char *kDayA[7] = {"sun","mon","tue","wed","thu","fri","sat"};
    static constexpr const char *kDayF[7] = {"sunday","monday","tuesday","wednesday","thursday","friday","saturday"};
    static constexpr uint8_t kDayFL[7] = {6,6,7,9,8,6,8};

    for (uint8_t t = 0u; t < prog.numToks; ++t) {
        const StrpTok tok = prog.toks[t];
        if (tok.kind == kSpLit) {
            for (uint8_t l = 0u; l < tok.litLen; ) {
                const uint8_t lc = prog.lits[tok.litOff + l];
                if (isSpaceByte(lc)) {
                    if (pos >= len || !isSpaceByte(p[pos])) return false;
                    while (pos < len && isSpaceByte(p[pos])) ++pos;
                    while (l < tok.litLen && isSpaceByte(prog.lits[tok.litOff + l])) ++l;
                } else {
                    if (pos >= len || p[pos] != lc) return false;
                    ++pos; ++l;
                }
            }
            continue;
        }
        if (tok.kind == kSpAmPm) {
            if (pos + 2u > len) return false;
            const uint8_t c0 = toLowerByte(p[pos]), c1 = toLowerByte(p[pos + 1u]);
            if (c1 != 'm' || (c0 != 'a' && c0 != 'p')) return false;
            ampm = (c0 == 'p') ? 2 : 1; pos += 2u; continue;
        }
        if (tok.kind == kSpMonthAbbr || tok.kind == kSpMonthFull) {
            const int32_t m = (tok.kind == kSpMonthAbbr)
                ? matchCiList(p, pos, len, kMonA, nullptr, 12) : matchCiList(p, pos, len, kMonF, kMonFL, 12);
            if (m < 0) return false;
            month = m + 1; hasMd = true; continue;
        }
        if (tok.kind == kSpWdayAbbr || tok.kind == kSpWdayFull) {
            const int32_t w = (tok.kind == kSpWdayAbbr)
                ? matchCiList(p, pos, len, kDayA, nullptr, 7) : matchCiList(p, pos, len, kDayF, kDayFL, 7);
            if (w < 0) return false;
            continue;
        }
        if (tok.kind == kSpUtcOff) {
            if (pos >= len) return false;
            if (p[pos] == 'Z' || p[pos] == 'z') { tzOffSec = 0; ++pos; continue; }
            int32_t sgn = (p[pos] == '+') ? 1 : ((p[pos] == '-') ? -1 : 0);
            if (sgn == 0) return false;
            ++pos;
            auto d2 = [&](int32_t &v) {
                if (pos + 2u > len || p[pos] < '0' || p[pos] > '9' || p[pos + 1u] < '0' || p[pos + 1u] > '9') return false;
                v = (p[pos] - '0') * 10 + (p[pos + 1u] - '0'); pos += 2u; return true;
            };
            int32_t hh = 0, mm = 0, ss = 0;
            if (!d2(hh)) return false;
            if (pos < len && p[pos] == ':') ++pos;
            if (d2(mm)) { if (pos < len && p[pos] == ':') ++pos; (void)d2(ss); }
            if (hh > 23 || mm > 59 || ss > 59) return false;
            tzOffSec = sgn * (hh * 3600 + mm * 60 + ss); continue;
        }
        uint64_t val = 0ull; uint32_t digs = 0u;
        while (pos < len && digs < tok.maxW && p[pos] >= '0' && p[pos] <= '9') {
            val = val * 10ull + uint64_t(p[pos++] - '0'); ++digs;
        }
        if (digs == 0u) return false;
        switch (tok.kind) {
        case kSpYear4: year = int32_t(val); break;
        case kSpYear2: if (val >= 100ull) return false; year = (val >= 69ull) ? (1900 + int32_t(val)) : (2000 + int32_t(val)); break;
        case kSpMonth: if (val < 1ull || val > 12ull) return false; month = int32_t(val); hasMd = true; break;
        case kSpDay: if (val < 1ull || val > 31ull) return false; day = int32_t(val); hasMd = true; break;
        case kSpHour24: if (val >= 24ull) return false; hour = int32_t(val); break;
        case kSpHour12: if (val < 1ull || val > 12ull) return false; hour = int32_t(val); break;
        case kSpMin: if (val >= 60ull) return false; minute = int32_t(val); break;
        case kSpSec: if (val >= 60ull) return false; sec = int32_t(val); break;
        case kSpMicros: for (; digs < 6u; ++digs) val *= 10ull; subNs = int32_t(val * 1000ull); break;
        case kSpMillis: for (; digs < 3u; ++digs) val *= 10ull; subNs = int32_t(val * 1000000ull); break;
        case kSpNanos: for (; digs < 9u; ++digs) val *= 10ull; subNs = int32_t(val); break;
        case kSpDoy: if (val < 1ull || val > 366ull) return false; doyVal = int32_t(val); break;
        case kSpWday06: if (val > 6ull) return false; break;
        case kSpWday17: if (val < 1ull || val > 7ull) return false; break;
        default: return false;
        }
    }
    while (pos < len && isSpaceByte(p[pos])) ++pos;
    if (pos != len) return false;
    if (ampm != 0) {
        if (hour < 0 || hour > 12) return false;
        if (ampm == 1) { if (hour == 12) hour = 0; }
        else if (hour != 12) hour += 12;
    }
    int64_t days = 0ll;
    if (!hasMd && doyVal > 0) {
        if (doyVal > DaysInYearGregorian(year)) return false;
        days = DaysFromCivil(year, 1, 1) + int64_t(doyVal - 1);
    } else {
        if (day > DaysInMonthGregorian(year, month)) return false;
        days = DaysFromCivil(year, month, day);
    }
    if (prog.nsMode != 0u) {
        const __int128 totalS = static_cast<__int128>(days) * 86400 + static_cast<__int128>(hour) * 3600 +
                                static_cast<__int128>(minute) * 60 + static_cast<__int128>(sec) - static_cast<__int128>(tzOffSec);
        const __int128 totalNs = totalS * 1000000000 + static_cast<__int128>(subNs);
        if (totalNs >= static_cast<__int128>(INT64_MAX) || totalNs <= static_cast<__int128>(-INT64_MAX)) return false;
        tsOut = static_cast<int64_t>(totalNs);
    } else {
        tsOut = days * kMicrosPerDay + int64_t(hour) * kMicrosPerHour + int64_t(minute) * kMicrosPerMin +
                int64_t(sec) * kMicrosPerSec + int64_t(subNs / 1000) - int64_t(tzOffSec) * kMicrosPerSec;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Temporal & Cast-Ext Pure Helpers (Modes 78 & 79)
// ---------------------------------------------------------------------------

inline int64_t convertTsResToUs(int64_t raw, uint8_t resKind) {
    if (!IsTimestampFinite(raw)) return raw;
    if (resKind == 1u) return raw * 1000000ll;
    if (resKind == 2u) return raw * 1000ll;
    if (resKind == 3u) return FloorDivI64(raw, 1000ll);
    return raw;
}

inline bool evalExtractTsRes(int64_t raw, uint8_t resKind, uint8_t unit, int64_t &i64Out, double &f64Out) {
    i64Out = 0ll; f64Out = 0.0;
    if (!IsTimestampFinite(raw)) return false;
    if (unit == 18u) {
        if (resKind == 1u) f64Out = double(raw);
        else if (resKind == 2u) f64Out = double(raw) / 1000.0;
        else if (resKind == 3u) f64Out = double(FloorDivI64(raw, 1000ll)) / 1000000.0;
        else f64Out = double(raw) / 1000000.0;
        return true;
    }
    const int64_t tsUs = convertTsResToUs(raw, resKind);
    if (unit == 19u) { i64Out = FloorDivI64(tsUs, 1000ll); return true; }
    if (unit == 20u) { i64Out = tsUs; return true; }
    if (unit == 21u) { i64Out = (resKind == 3u) ? raw : (tsUs * 1000ll); return true; }
    const TimestampComponents c = TimestampToComponents(tsUs);
    const int64_t days = FloorDivI64(tsUs, kMicrosPerDay);
    switch (unit) {
    case 1u: i64Out = c.year; break;            case 2u: i64Out = c.month; break;
    case 3u: i64Out = c.day; break;             case 4u: i64Out = DecadeOfYear(c.year); break;
    case 5u: i64Out = CenturyOfYear(c.year); break; case 6u: i64Out = MillenniumOfYear(c.year); break;
    case 7u: i64Out = QuarterOfMonth(c.month); break; case 8u: i64Out = DayOfWeekSun0(days); break;
    case 9u: i64Out = IsoDayOfWeekMon1(days); break;  case 10u: i64Out = DayOfYear(days); break;
    case 11u: i64Out = IsoWeekNumber(days); break;    case 12u: i64Out = IsoWeekYear(days); break;
    case 13u: i64Out = c.hour; break;           case 14u: i64Out = c.minute; break;
    case 15u: i64Out = c.second; break;
    case 16u: i64Out = int64_t(c.second) * 1000ll + int64_t(c.microsecond / 1000); break;
    case 17u: i64Out = int64_t(c.second) * 1000000ll + int64_t(c.microsecond); break;
    default: break;
    }
    return true;
}

inline int64_t evalDateDiffTsUs(int64_t ts1Us, int64_t ts2Us, uint8_t unit, uint8_t isSub) {
    if (unit >= 5u && unit <= 10u) {
        static constexpr int64_t kDiv[6] = {kMicrosPerDay, kMicrosPerHour, kMicrosPerMin, kMicrosPerSec, 1000ll, 1ll};
        const int64_t div = kDiv[unit - 5u];
        return (isSub != 0u) ? ((ts2Us - ts1Us) / div) : (FloorDivI64(ts2Us, div) - FloorDivI64(ts1Us, div));
    }
    if (unit == 4u) {
        return (isSub != 0u) ? ((ts2Us - ts1Us) / (7ll * kMicrosPerDay))
                             : ((FloorDivI64(ts2Us, kMicrosPerDay) - FloorDivI64(ts1Us, kMicrosPerDay)) / 7ll);
    }
    if (isSub == 0u) {
        const TimestampComponents c1 = TimestampToComponents(ts1Us), c2 = TimestampToComponents(ts2Us);
        if (unit == 1u) return c2.year - c1.year;
        if (unit == 2u) return (c2.year - c1.year) * 12ll + int64_t(c2.month - c1.month);
        if (unit == 3u) return (c2.year - c1.year) * 4ll + int64_t((c2.month - 1) / 3 - (c1.month - 1) / 3);
        return 0ll;
    }
    bool swapped = false;
    if (ts1Us > ts2Us) { std::swap(ts1Us, ts2Us); swapped = true; }
    const TimestampComponents c2 = TimestampToComponents(ts2Us);
    const int32_t endDays = DaysInMonthGregorian(c2.year, c2.month);
    if (endDays == c2.day) {
        const TimestampComponents c1 = TimestampToComponents(ts1Us);
        const int64_t sT = int64_t(c1.hour) * kMicrosPerHour + int64_t(c1.minute) * kMicrosPerMin +
                           int64_t(c1.second) * kMicrosPerSec + int64_t(c1.microsecond);
        const int64_t eT = int64_t(c2.hour) * kMicrosPerHour + int64_t(c2.minute) * kMicrosPerMin +
                           int64_t(c2.second) * kMicrosPerSec + int64_t(c2.microsecond);
        if (c1.day > endDays || (c1.day == endDays && sT < eT)) {
            ts1Us = DaysFromCivil(c1.year, c1.month, endDays) * kMicrosPerDay + sT;
        }
    }
    IntervalFields age{};
    const int64_t am = ComputeAgeInterval(ts2Us, ts1Us, age) ? (swapped ? -int64_t(age.months) : int64_t(age.months)) : 0ll;
    return (unit == 1u) ? (am / 12ll) : ((unit == 2u) ? am : ((unit == 3u) ? (am / 3ll) : 0ll));
}

inline void appendI64Dec(int64_t v, uint8_t *buf, uint32_t &len) {
    uint64_t u = uint64_t(v);
    if (v < 0ll) { buf[len++] = '-'; u = uint64_t(-(v + 1ll)) + 1ull; }
    uint8_t rev[24]; uint32_t nd = 0u;
    do { rev[nd++] = uint8_t('0' + (u % 10ull)); u /= 10ull; } while (u > 0ull);
    for (uint32_t i = 0u; i < nd; ++i) buf[len++] = rev[nd - 1u - i];
}

inline void appendIvUnit(int32_t val, const char *word, uint32_t wlen, uint8_t *buf, uint32_t &len) {
    if (val == 0) return;
    if (len != 0u) buf[len++] = ' ';
    appendI64Dec(int64_t(val), buf, len);
    std::memcpy(buf + len, word, wlen); len += wlen;
    if (val != 1 && val != -1) buf[len++] = 's';
}

inline uint32_t formatIntervalBuf(const TenzzaI128 &packed, uint8_t buf[96]) {
    int64_t mo64 = 0ll, da64 = 0ll, micros = 0ll;
    unpackInterval(packed, mo64, da64, micros);
    const int32_t moTot = int32_t(mo64), days = int32_t(da64);
    uint32_t len = 0u;
    if (moTot != 0) {
        const int32_t yrs = moTot / 12, mos = moTot - yrs * 12;
        appendIvUnit(yrs, " year", 5u, buf, len);
        appendIvUnit(mos, " month", 6u, buf, len);
    }
    if (days != 0) appendIvUnit(days, " day", 4u, buf, len);
    if (micros != 0ll) {
        if (len != 0u) buf[len++] = ' ';
        int64_t m = micros;
        if (m < 0ll) buf[len++] = '-'; else m = -m;
        const int64_t hr = -(m / 3600000000ll); m += hr * 3600000000ll;
        const int64_t mn = -(m / 60000000ll);   m += mn * 60000000ll;
        const int64_t sc = -(m / 1000000ll);    m += sc * 1000000ll;
        const int64_t us = -m;
        if (hr < 10ll) buf[len++] = '0';
        appendI64Dec(hr, buf, len);
        buf[len++] = ':'; buf[len++] = uint8_t('0' + (mn / 10ll)); buf[len++] = uint8_t('0' + (mn % 10ll));
        buf[len++] = ':'; buf[len++] = uint8_t('0' + (sc / 10ll)); buf[len++] = uint8_t('0' + (sc % 10ll));
        if (us != 0ll) {
            buf[len++] = '.';
            uint8_t frac[6]; int64_t u = us;
            for (int k = 5; k >= 0; --k) { frac[k] = uint8_t('0' + (u % 10ll)); u /= 10ll; }
            uint32_t flen = 6u; while (flen > 0u && frac[flen - 1u] == '0') --flen;
            std::memcpy(buf + len, frac, flen); len += flen;
        }
    } else if (len == 0u) { std::memcpy(buf, "00:00:00", 8u); len = 8u; }
    return len;
}

inline bool parseTimeStr(const uint8_t *p, uint32_t len, int64_t &usOut) {
    uint32_t i = 0u;
    while (i < len && isSpaceByte(p[i])) ++i;
    while (len > i && isSpaceByte(p[len - 1u])) --len;
    if (i >= len) return false;
    auto parseU = [&](uint32_t maxD, uint32_t &outV) {
        uint32_t d = 0u, v = 0u;
        while (i < len && d < maxD && p[i] >= '0' && p[i] <= '9') { v = v * 10u + uint32_t(p[i++] - '0'); ++d; }
        outV = v; return d > 0u;
    };
    uint32_t hh = 0u, mm = 0u, ss = 0u, us = 0u;
    if (!parseU(2u, hh) || i >= len || p[i++] != ':' || !parseU(2u, mm)) return false;
    if (i < len && p[i] == ':') {
        ++i; if (!parseU(2u, ss)) return false;
        if (i < len && p[i] == '.') {
            ++i; uint32_t fd = 0u;
            while (i < len && p[i] >= '0' && p[i] <= '9') { if (fd < 6u) us = us * 10u + uint32_t(p[i] - '0'); ++fd; ++i; }
            if (fd == 0u) return false;
            while (fd < 6u) { us *= 10u; ++fd; }
        }
    }
    if (i != len || hh > 24u || mm >= 60u || ss >= 60u) return false;
    if (hh == 24u && (mm != 0u || ss != 0u || us != 0u)) return false;
    usOut = int64_t(hh) * kMicrosPerHour + int64_t(mm) * kMicrosPerMin + int64_t(ss) * kMicrosPerSec + int64_t(us);
    return true;
}

inline bool parseUuidStr(const uint8_t *p, uint32_t len, TenzzaI128 &out) {
    if (len == 0u) return false;
    uint32_t start = 0u, end = len;
    if (p[0] == '{') { if (p[len - 1u] != '}') return false; start = 1u; end = len - 1u; }
    uint64_t up = 0ull, lo = 0ull; uint32_t cnt = 0u;
    for (uint32_t i = start; i < end; ++i) {
        if (p[i] == '-') continue;
        const int32_t hv = hexVal(p[i]);
        if (cnt >= 32u || hv < 0) return false;
        if (cnt < 16u) up = (up << 4u) | uint64_t(hv); else lo = (lo << 4u) | uint64_t(hv);
        ++cnt;
    }
    if (cnt != 32u) return false;
    out.lo = lo; out.hi = int64_t(up ^ (1ull << 63u)); return true;
}

inline bool parseUhugeintStr(const uint8_t *p, uint32_t len, TenzzaI128 &out) {
    uint32_t i = 0u;
    while (i < len && isSpaceByte(p[i])) ++i;
    while (len > i && isSpaceByte(p[len - 1u])) --len;
    if (i >= len) return false;
    if (p[i] == '-') {
        if (++i >= len) return false;
        for (; i < len; ++i) if (p[i] != '0') return false;
        out.lo = 0ull; out.hi = int64_t(1ull << 63u); return true;
    }
    if (p[i] == '+') ++i;
    if (i >= len) return false;
    unsigned __int128 acc = 0;
    constexpr unsigned __int128 kMaxDiv10 = (~static_cast<unsigned __int128>(0)) / 10u;
    constexpr uint32_t kMaxMod10 = uint32_t((~static_cast<unsigned __int128>(0)) % 10u);
    bool anyD = false;
    while (i < len) {
        if (p[i] < '0' || p[i] > '9') return false;
        anyD = true;
        const uint32_t d = uint32_t(p[i++] - '0');
        if (acc > kMaxDiv10 || (acc == kMaxDiv10 && d > kMaxMod10)) return false;
        acc = acc * 10u + d;
        if (i < len && p[i] == '_') { ++i; if (i >= len || p[i] < '0' || p[i] > '9') return false; }
    }
    if (!anyD) return false;
    out.lo = uint64_t(acc); out.hi = int64_t(uint64_t(acc >> 64u) ^ (1ull << 63u)); return true;
}

inline bool parseTsResStr(const uint8_t *p, uint32_t len, uint8_t resKind, int64_t &outVal) {
    uint32_t i = 0u;
    while (i < len && isSpaceByte(p[i])) ++i;
    while (len > i && isSpaceByte(p[len - 1u])) --len;
    if (i >= len) return false;
    const uint32_t sl = len - i;
    auto eqCi = [&](const char *w, uint32_t wl) {
        if (sl != wl) return false;
        for (uint32_t k = 0u; k < wl; ++k) if (toLowerByte(p[i + k]) != uint8_t(w[k])) return false;
        return true;
    };
    if (eqCi("infinity", 8u)) { outVal = INT64_MAX; return true; }
    if (eqCi("-infinity", 9u)) { outVal = -INT64_MAX; return true; }
    if (eqCi("epoch", 5u)) { outVal = 0ll; return true; }
    bool negY = false;
    if (p[i] == '-') { negY = true; ++i; }
    auto parseU = [&](uint32_t maxD, uint32_t &v) {
        uint32_t d = 0u; v = 0u;
        while (i < len && d < maxD && p[i] >= '0' && p[i] <= '9') { v = v * 10u + uint32_t(p[i++] - '0'); ++d; }
        return d > 0u;
    };
    uint32_t yy = 0u, mo = 0u, dd = 0u;
    if (!parseU(6u, yy) || i >= len || (p[i] != '-' && p[i] != '/')) return false;
    const uint8_t sep = p[i++];
    if (!parseU(2u, mo) || i >= len || p[i++] != sep || !parseU(2u, dd)) return false;
    const int32_t year = negY ? -int32_t(yy) : int32_t(yy);
    if (mo < 1u || mo > 12u || dd < 1u || dd > uint32_t(DaysInMonthGregorian(year, int32_t(mo)))) return false;
    uint32_t hh = 0u, mi = 0u, ss = 0u, ns = 0u;
    if (i < len) {
        if (p[i] != ' ' && p[i] != 'T' && p[i] != 't') return false;
        ++i; while (i < len && p[i] == ' ') ++i;
        if (!parseU(2u, hh) || i >= len || p[i++] != ':' || !parseU(2u, mi)) return false;
        if (i < len && p[i] == ':') {
            ++i; if (!parseU(2u, ss)) return false;
            if (i < len && p[i] == '.') {
                ++i; uint32_t fd = 0u;
                while (i < len && p[i] >= '0' && p[i] <= '9') { if (fd < 9u) ns = ns * 10u + uint32_t(p[i] - '0'); ++fd; ++i; }
                if (fd == 0u) return false;
                while (fd < 9u) { ns *= 10u; ++fd; }
            }
        }
    }
    if (i != len || hh > 24u || mi >= 60u || ss >= 60u) return false;
    if (hh == 24u && (mi != 0u || ss != 0u || ns != 0u)) return false;
    const __int128 totalS = static_cast<__int128>(DaysFromCivil(year, int32_t(mo), int32_t(dd))) * 86400 +
                            static_cast<__int128>(hh) * 3600 + static_cast<__int128>(mi) * 60 + static_cast<__int128>(ss);
    if (resKind == 1u || resKind == 2u) {
        const __int128 us128 = totalS * 1000000 + static_cast<__int128>(ns / 1000u);
        if (us128 >= static_cast<__int128>(INT64_MAX) || us128 <= static_cast<__int128>(-INT64_MAX)) return false;
        int64_t uv = static_cast<int64_t>(us128) / ((resKind == 1u) ? 500000ll : 500ll);
        outVal = ((uv < 0ll) ? (uv - 1ll) : (uv + 1ll)) / 2ll;
        return true;
    }
    const __int128 scaled = totalS * 1000000000 + static_cast<__int128>(ns);
    if (scaled >= static_cast<__int128>(INT64_MAX) || scaled <= static_cast<__int128>(-INT64_MAX)) return false;
    outVal = static_cast<int64_t>(scaled);
    return true;
}

inline bool measureBlobParse(const uint8_t *p, uint32_t len, uint32_t &outLen) {
    outLen = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        if (p[i] == '\\') {
            if (i + 3u >= len || p[i + 1u] != 'x' || hexVal(p[i + 2u]) < 0 || hexVal(p[i + 3u]) < 0) return false;
            ++outLen; i += 3u;
        } else if (p[i] <= 127u) ++outLen;
        else return false;
    }
    return true;
}

inline void writeBlobParse(const uint8_t *p, uint32_t len, uint8_t *dst) {
    uint32_t o = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        if (p[i] == '\\') { dst[o++] = uint8_t((hexVal(p[i + 2u]) << 4) | hexVal(p[i + 3u])); i += 3u; }
        else dst[o++] = p[i];
    }
}

// ---------------------------------------------------------------------------
// Mode 37 & 38: IEEE-754 DOUBLE Math Unary / Binary
// ---------------------------------------------------------------------------

int32_t evalMathF64(const TenzzaColumnView *inputs, uint32_t opIn, bool isBin,
                    uint32_t mathOp, const uint64_t *fb, uint64_t fr, TenzzaColumnView *dstOut) {
    resetOut(dstOut, TENZZA_DTYPE_F64);
    if (opIn != (isBin ? 2u : 1u)) return TENZZA_STRING_ERR_INVALID_ARG;
    bool anyPending = fb && ::m8::isPtrPending(fb);
    FlatReader in0, in1;
    if (!in0.init(inputs[0], anyPending) || in0.view.dtype != TENZZA_DTYPE_F64) return TENZZA_STRING_ERR_INVALID_ARG;
    if (isBin && (!in1.init(inputs[1], anyPending) || in1.view.dtype != TENZZA_DTYPE_F64)) return TENZZA_STRING_ERR_INVALID_ARG;
    uint64_t rows = std::max(in0.rowCount, fr);
    if (isBin) rows = std::max(rows, in1.rowCount);
    if (in0.rowCount == 0ull || (isBin && in1.rowCount == 0ull) || rows == 0ull) return TENZZA_STRING_OK;
    if ((in0.rowCount != rows && in0.rowCount != 1ull) ||
        (isBin && in1.rowCount != rows && in1.rowCount != 1ull) || (fb && fr != rows)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    FixedOut fo;
    if (!fo.init(rows, TENZZA_DTYPE_F64)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    auto *out = fo.as<double>();
    for (uint64_t r = 0ull; r < rows; ++r) {
        uint64_t s0 = 0ull, s1 = 0ull;
        if (!bitValid(fb, r) || !in0.resolveRow(r, s0) || (isBin && !in1.resolveRow(r, s1))) { fo.anyNull = true; continue; }
        fo.setValid(r);
        if (!isBin) {
            const double x = in0.at<double>(s0);
            const bool isNan = sem::IsNaNF64(x);
            const bool isFin = ((sem::DoubleToBits(x) & 0x7FF0000000000000ull) != 0x7FF0000000000000ull);
            double res = 0.0;
            switch (mathOp) {
            case 1u: if (!isNan && x <= 0.0) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; } res = std::log2(x); break;
            case 2u: res = std::cbrt(x); break;
            case 3u: if (isNan) res = x; else if (!isFin) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; } else res = std::sin(x); break;
            case 4u: if (isNan) res = x; else if (!isFin) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; } else res = std::cos(x); break;
            case 5u: if (isNan) res = x; else if (!isFin) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; } else res = std::tan(x); break;
            case 6u: if (isNan) res = x; else if (!isFin) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; } else if (x < -1.0 || x > 1.0) { dstOut->has_nulls = 3u; return TENZZA_STRING_ERR_INVALID_ARG; } else res = std::asin(x); break;
            case 7u: if (isNan) res = x; else if (!isFin) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; } else if (x < -1.0 || x > 1.0) { dstOut->has_nulls = 3u; return TENZZA_STRING_ERR_INVALID_ARG; } else res = std::acos(x); break;
            case 8u: res = std::atan(x); break;
            case 9u: res = x * (180.0 / kDuckDbPi); break;
            case 10u: res = x * (kDuckDbPi / 180.0); break;
            default: return TENZZA_STRING_ERR_UNSUPPORTED_OP;
            }
            out[r] = res;
        } else {
            const double a = in0.at<double>(s0), b = in1.at<double>(s1);
            if (mathOp == 1u) out[r] = std::atan2(a, b);
            else if (mathOp == 2u) {
                const bool aNan = sem::IsNaNF64(a), bNan = sem::IsNaNF64(b);
                if ((!aNan && a <= 0.0) || (!bNan && b <= 0.0)) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                const double div = std::log10(a);
                if (!aNan && div == 0.0) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                out[r] = std::log10(b) / div;
            } else return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        }
    }
    return fo.finish(dstOut, rows);
}

// ---------------------------------------------------------------------------
// Modes 39 & 40: INTERVAL_EPOCH and TS_DIFF_INTERVAL
// ---------------------------------------------------------------------------

int32_t evalIntervalEpochOrDiff(const TenzzaColumnView *inputs, uint32_t opIn, uint8_t mode,
                                uint32_t sepLen, const uint64_t *fb, uint64_t fr, TenzzaColumnView *dstOut) {
    const bool isDiff = (mode == TENZZA_STR_DYN_TS_DIFF_INTERVAL);
    const int32_t outDt = isDiff ? TENZZA_DTYPE_I128 : ((sepLen == 1u) ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I64);
    resetOut(dstOut, outDt);
    if (opIn != 1u || (!isDiff && (sepLen < 1u || sepLen > 4u))) return TENZZA_STRING_ERR_INVALID_ARG;
    bool anyPending = fb && ::m8::isPtrPending(fb);
    FlatReader in0;
    if (!in0.init(inputs[0], anyPending) || in0.view.dtype != (isDiff ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_I128)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    const uint64_t rows = std::max(in0.rowCount, fr);
    if (in0.rowCount == 0ull || rows == 0ull) return TENZZA_STRING_OK;
    if ((in0.rowCount != rows && in0.rowCount != 1ull) || (fb && fr != rows)) return TENZZA_STRING_ERR_INVALID_ARG;
    if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    FixedOut fo;
    if (!fo.init(rows, outDt)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    for (uint64_t r = 0ull; r < rows; ++r) {
        uint64_t s0 = 0ull;
        if (!bitValid(fb, r) || !in0.resolveRow(r, s0)) { fo.anyNull = true; continue; }
        fo.setValid(r);
        if (isDiff) {
            const int64_t deltaUs = in0.at<int64_t>(s0);
            fo.as<TenzzaI128>()[r] = TenzzaI128{uint64_t(deltaUs % kMicrosPerDay) ^ (1ull << 63u),
                                                (deltaUs / kMicrosPerDay) + 2147483648ll};
        } else {
            int64_t months = 0ll, days = 0ll, micros = 0ll;
            unpackInterval(in0.at<TenzzaI128>(s0), months, days, micros);
            if (sepLen == 1u) {
                const int64_t yrs = months / 12ll;
                const int64_t sec = (365ll * yrs + 30ll * (months % 12ll) + days) * 86400ll + yrs * 21600ll;
                fo.as<double>()[r] = double(sec) + double(micros) / 1000000.0;
            } else if (sepLen == 2u) {
                int64_t mm = 0ll, md = 0ll, tot = micros / 1000ll;
                if (!checkedMulI64(months, 2592000000ll, mm) || !checkedMulI64(days, 86400000ll, md) ||
                    !checkedAddI64(tot, mm, tot) || !checkedAddI64(tot, md, tot)) {
                    dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG;
                }
                fo.as<int64_t>()[r] = tot;
            } else {
                int64_t um = 0ll, ud = 0ll, tot = micros;
                if (!checkedMulI64(months, 2592000000000ll, um) || !checkedMulI64(days, 86400000000ll, ud) ||
                    !checkedAddI64(tot, um, tot) || !checkedAddI64(tot, ud, tot)) {
                    dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG;
                }
                if (sepLen == 4u && !checkedMulI64(tot, 1000ll, tot)) {
                    dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG;
                }
                fo.as<int64_t>()[r] = tot;
            }
        }
    }
    return fo.finish(dstOut, rows);
}

// ---------------------------------------------------------------------------
// Mode 63: STRPTIME / TRY_STRPTIME
// ---------------------------------------------------------------------------

int32_t evalStrptime(const TenzzaColumnView *inputs, uint32_t opIn, const char *fmt, uint32_t fmtLen,
                     const uint64_t *fb, uint64_t fr, TenzzaColumnView *dstOut) {
    const uint8_t tryMode = ((dstOut->_reserved_m2 & 1ull) != 0ull) ? 1u : 0u;
    const uint8_t nsMode = ((dstOut->_reserved_m2 & 2ull) != 0ull) ? 1u : 0u;
    resetOut(dstOut, TENZZA_DTYPE_I64);
    if (opIn != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
    StrpProg prog{};
    if (!compileStrptimeFmt(fmt, fmtLen, tryMode, nsMode, prog)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    bool anyPending = fb && ::m8::isPtrPending(fb);
    StrReader src;
    if (!src.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint64_t rows = std::max(src.rowCount, fr);
    if (src.rowCount == 0ull || rows == 0ull) return TENZZA_STRING_OK;
    if ((src.rowCount != rows && src.rowCount != 1ull) || (fb && fr != rows)) return TENZZA_STRING_ERR_INVALID_ARG;
    if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    FixedOut fo;
    if (!fo.init(rows, TENZZA_DTYPE_I64)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    for (uint64_t r = 0ull; r < rows; ++r) {
        const uint8_t *sp = nullptr; uint32_t slen = 0u;
        if (!bitValid(fb, r) || !src.read(r, sp, slen)) { fo.anyNull = true; continue; }
        int64_t tsV = 0ll;
        if (parseStrptimeRow(prog, sp, slen, tsV)) { fo.setValid(r); fo.as<int64_t>()[r] = tsV; }
        else if (prog.tryMode != 0u) fo.anyNull = true;
        else { dstOut->has_nulls = 3u; return TENZZA_STRING_ERR_INVALID_ARG; }
    }
    return fo.finish(dstOut, rows);
}

// ---------------------------------------------------------------------------
// Mode 65: Extended Math, Decimal/Int Rounding, Temporal Classify, Interval Extract, TS+DynInterval
// ---------------------------------------------------------------------------

int32_t evalMathExt(const TenzzaColumnView *inputs, uint32_t opIn, const char *params,
                    uint32_t subop, const uint64_t *fb, uint64_t fr, TenzzaColumnView *dstOut) {
    const bool isBin = (subop == 12u || subop == 13u || subop == 14u || subop == 16u ||
                        subop == 17u || subop == 18u || subop == 27u);
    if ((isBin && opIn != 2u) || (!isBin && opIn != 1u)) return TENZZA_STRING_ERR_INVALID_ARG;
    if (subop < 1u || subop > 27u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    bool anyPending = fb && ::m8::isPtrPending(fb);
    FlatReader in0, in1;
    if (!in0.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
    if (isBin && !in1.init(inputs[1], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
    const int32_t p0 = params ? int32_t(static_cast<unsigned char>(params[0])) : 0;
    const int32_t p1 = params ? ((subop == 23u) ? int32_t(static_cast<signed char>(params[1]))
                                                : int32_t(static_cast<unsigned char>(params[1]))) : 0;
    const int32_t p2 = params ? int32_t(static_cast<unsigned char>(params[2])) : 0;
    int32_t outDt = TENZZA_DTYPE_F64;
    if (subop == 11u || subop == 24u || subop == 25u) outDt = TENZZA_DTYPE_BOOL;
    else if (subop == 19u) outDt = TENZZA_DTYPE_I8;
    else if (subop == 15u) outDt = TENZZA_DTYPE_I128;
    else if (subop == 16u || subop == 17u || subop == 27u) outDt = TENZZA_DTYPE_I64;
    else if (subop == 26u) outDt = (p0 == 14) ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I64;
    else if (subop == 12u || subop == 14u || subop == 18u || (subop >= 20u && subop <= 23u)) outDt = in0.view.dtype;
    resetOut(dstOut, outDt);
    uint64_t rows = std::max(in0.rowCount, fr);
    if (isBin) rows = std::max(rows, in1.rowCount);
    if (in0.rowCount == 0ull || (isBin && in1.rowCount == 0ull) || rows == 0ull) return TENZZA_STRING_OK;
    if (badBroadcast(in0.rowCount, rows) || (isBin && badBroadcast(in1.rowCount, rows)) || (fb && fr != rows)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    FixedOut fo;
    if (!fo.init(rows, outDt)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    const int32_t dt0 = in0.view.dtype, dt1 = isBin ? in1.view.dtype : 0;
    for (uint64_t r = 0ull; r < rows; ++r) {
        uint64_t s0 = 0ull, s1 = 0ull;
        if (!bitValid(fb, r) || !in0.resolveRow(r, s0) || (isBin && !in1.resolveRow(r, s1))) { fo.anyNull = true; continue; }
        fo.setValid(r);
        if (!isBin) {
            if (subop <= 10u) {
                const double x = in0.at<double>(s0); double res = 0.0;
                switch (subop) {
                case 1u: res = std::sinh(x); break; case 2u: res = std::cosh(x); break;
                case 3u: res = std::tanh(x); break; case 4u: res = std::asinh(x); break;
                case 5u: res = std::acosh(x); break;
                case 6u:
                    if (x < -1.0 || x > 1.0) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                    res = (x == -1.0 || x == 1.0) ? std::numeric_limits<double>::infinity() : std::atanh(x);
                    break;
                case 7u:
                    if (std::isnan(x)) res = x;
                    else if (!std::isfinite(x) || x == 0.0) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                    else res = 1.0 / std::tan(x);
                    break;
                case 8u: {
                    double v = (x >= 0.0) ? std::ceil(x) : -std::ceil(-x);
                    if (std::floor(v / 2.0) * 2.0 != v) v += (x >= 0.0) ? 1.0 : -1.0;
                    res = v;
                    break;
                }
                case 9u: if (x == 0.0) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; } res = std::tgamma(x); break;
                case 10u: if (x == 0.0) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; } res = std::lgamma(x); break;
                default: break;
                }
                fo.as<double>()[r] = res;
            } else if (subop == 11u) {
                const bool sb = (dt0 == TENZZA_DTYPE_F32) ? std::signbit(in0.at<float>(s0)) : std::signbit(in0.at<double>(s0));
                fo.as<uint8_t>()[r] = sb ? 1u : 0u;
            } else if (subop == 15u) {
                const int64_t n = (dt0 == TENZZA_DTYPE_I32) ? int64_t(in0.at<int32_t>(s0)) : in0.at<int64_t>(s0);
                if (n > 33ll) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                __int128 acc = 1; for (int64_t k = 2ll; k <= n; ++k) acc *= static_cast<__int128>(k);
                fo.as<TenzzaI128>()[r] = TenzzaI128{uint64_t(acc), int64_t(acc >> 64u)};
            } else if (subop == 19u) {
                int8_t sgn = 0;
                if (dt0 == TENZZA_DTYPE_F32) { const float v = in0.at<float>(s0); sgn = (v == 0.0f || std::isnan(v)) ? 0 : ((v > 0.0f) ? 1 : -1); }
                else if (dt0 == TENZZA_DTYPE_F64) { const double v = in0.at<double>(s0); sgn = (v == 0.0 || std::isnan(v)) ? 0 : ((v > 0.0) ? 1 : -1); }
                else if (dt0 == TENZZA_DTYPE_I128) {
                    const TenzzaI128 v = in0.at<TenzzaI128>(s0);
                    sgn = (p0 != 0) ? (((uint64_t(v.hi) ^ (1ull << 63u)) != 0ull || v.lo != 0ull) ? 1 : 0)
                                    : ((v.hi < 0) ? -1 : ((v.hi > 0 || v.lo != 0ull) ? 1 : 0));
                } else if (dt0 >= TENZZA_DTYPE_U8 && dt0 <= TENZZA_DTYPE_U64) {
                    sgn = (uint64_t(in0.readI64(s0)) > 0ull) ? 1 : 0;
                } else {
                    const int64_t v = in0.readI64(s0); sgn = int8_t((v > 0ll) - (v < 0ll));
                }
                fo.as<int8_t>()[r] = sgn;
            } else if (subop >= 20u && subop <= 23u) {
                if (dt0 == TENZZA_DTYPE_I64) fo.as<int64_t>()[r] = evalDecimalRound<int64_t>(in0.at<int64_t>(s0), uint32_t(p0), p1, subop, 18);
                else {
                    const __int128 res = evalDecimalRound<__int128>(in0.readI128(s0), uint32_t(p0), p1, subop, 38);
                    fo.as<TenzzaI128>()[r] = TenzzaI128{uint64_t(res), int64_t(res >> 64u)};
                }
            } else if (subop == 24u || subop == 25u) {
                const bool isInf = (dt0 == TENZZA_DTYPE_I32) ? !IsDateFinite(in0.at<int32_t>(s0))
                                                             : !IsTimestampFinite(in0.at<int64_t>(s0));
                fo.as<uint8_t>()[r] = ((subop == 25u) ? isInf : !isInf) ? 1u : 0u;
            } else if (subop == 26u) {
                int64_t mo = 0ll, da = 0ll, mi = 0ll;
                unpackInterval(in0.at<TenzzaI128>(s0), mo, da, mi);
                if (p0 == 14) {
                    const int64_t iy = mo / 12ll, ie = (365ll * iy + 30ll * (mo % 12ll) + da) * 86400ll + iy * 21600ll;
                    fo.as<double>()[r] = double(ie) + double(mi) / 1000000.0;
                } else {
                    int64_t out = 0ll;
                    switch (p0) {
                    case 1: out = mo / 12ll; break;   case 2: out = mo % 12ll; break;
                    case 3: out = (mo % 12ll) / 3ll + 1ll; break; case 4: out = mo / 120ll; break;
                    case 5: out = mo / 1200ll; break; case 6: out = mo / 12000ll; break;
                    case 7: out = da; break;          case 8: out = mi / kMicrosPerHour; break;
                    case 9: out = (mi % kMicrosPerHour) / kMicrosPerMin; break;
                    case 10: out = (mi % kMicrosPerMin) / kMicrosPerSec; break;
                    case 11: out = (mi % kMicrosPerMin) / 1000ll; break;
                    case 12: out = mi % kMicrosPerMin; break;
                    case 13: out = (mi % kMicrosPerMin) * 1000ll; break;
                    case 15: {
                        const __int128 tot = static_cast<__int128>(mo) * 2592000000ll +
                                             static_cast<__int128>(da) * 86400000ll +
                                             static_cast<__int128>(mi / 1000ll);
                        if (tot > static_cast<__int128>(INT64_MAX) || tot < static_cast<__int128>(INT64_MIN)) {
                            dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG;
                        }
                        out = int64_t(tot); break;
                    }
                    case 16: {
                        const __int128 tot = static_cast<__int128>(mo) * 2592000000000ll +
                                             static_cast<__int128>(da) * kMicrosPerDay +
                                             static_cast<__int128>(mi);
                        if (tot > static_cast<__int128>(INT64_MAX) || tot < static_cast<__int128>(INT64_MIN)) {
                            dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG;
                        }
                        out = int64_t(tot); break;
                    }
                    case 17: {
                        const __int128 totUs = static_cast<__int128>(mo) * 2592000000000ll +
                                               static_cast<__int128>(da) * kMicrosPerDay +
                                               static_cast<__int128>(mi);
                        if (totUs > static_cast<__int128>(INT64_MAX / 1000ll) ||
                            totUs < static_cast<__int128>(INT64_MIN / 1000ll)) {
                            dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG;
                        }
                        out = int64_t(totUs) * 1000ll; break;
                    }
                    default: break;
                    }
                    fo.as<int64_t>()[r] = out;
                }
            }
        } else if (subop == 12u) {
            if (dt0 == TENZZA_DTYPE_F32) fo.as<float>()[r] = std::nextafter(in0.at<float>(s0), in1.at<float>(s1));
            else fo.as<double>()[r] = std::nextafter(in0.at<double>(s0), in1.at<double>(s1));
        } else if (subop == 13u) {
            fo.as<double>()[r] = std::floor(in0.at<double>(s0) / in1.at<double>(s1));
        } else if (subop == 14u) {
            const int32_t prec = in1.at<int32_t>(s1);
            const double x = (dt0 == TENZZA_DTYPE_F32) ? double(in0.at<float>(s0)) : in0.at<double>(s0);
            const double mod = std::pow(10.0, double(prec < 0 ? -prec : prec));
            double rv = (prec < 0) ? (std::round(x / mod) * mod) : (std::round(x * mod) / mod);
            if (!std::isfinite(rv)) rv = (prec < 0) ? 0.0 : x;
            if (dt0 == TENZZA_DTYPE_F32) fo.as<float>()[r] = float(rv); else fo.as<double>()[r] = rv;
        } else if (subop == 16u || subop == 17u) {
            const int64_t a = in0.at<int64_t>(s0), b = in1.at<int64_t>(s1); bool ovf = false;
            if (subop == 16u) fo.as<int64_t>()[r] = gcdI64(a, b, ovf);
            else if (a == 0ll || b == 0ll) fo.as<int64_t>()[r] = 0ll;
            else {
                const int64_t g = gcdI64(a, b, ovf);
                if (ovf || g == 0ll) {
                    ovf = true;
                } else {
                    const __int128 prod = static_cast<__int128>(a) * static_cast<__int128>(b / g);
                    const __int128 ap = (prod < 0) ? -prod : prod;
                    if (ap > static_cast<__int128>(INT64_MAX)) ovf = true;
                    else fo.as<int64_t>()[r] = int64_t(ap);
                }
            }
            if (ovf) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
        } else if (subop == 18u) {
            const int32_t prec = in1.at<int32_t>(s1);
            const int64_t x = in0.readI64(s0); int64_t out = x;
            if (prec < 0) {
                if (prec <= -19) out = 0ll;
                else { const int64_t p10 = pow10T<int64_t>(uint32_t(-prec)); out = ((x + ((x < 0ll) ? -(p10 / 2ll) : (p10 / 2ll))) / p10) * p10; }
            }
            if (dt0 == TENZZA_DTYPE_I8) fo.as<int8_t>()[r] = int8_t(out);
            else if (dt0 == TENZZA_DTYPE_I16) fo.as<int16_t>()[r] = int16_t(out);
            else if (dt0 == TENZZA_DTYPE_I32) fo.as<int32_t>()[r] = int32_t(out);
            else fo.as<int64_t>()[r] = out;
        } else if (subop == 27u) {
            int64_t tsUs = 0ll;
            if (p2 != 0) {
                const int32_t d = in0.at<int32_t>(s0);
                tsUs = (d == INT32_MAX) ? INT64_MAX : ((d == -INT32_MAX || d == INT32_MIN) ? -INT64_MAX : int64_t(d) * kMicrosPerDay);
            } else tsUs = in0.at<int64_t>(s0);
            const int64_t sgn = (p1 != 0) ? -1ll : 1ll; int64_t outUs = tsUs;
            if (IsTimestampFinite(tsUs)) {
                if (p0 >= 1 && p0 <= 3) {
                    const int64_t n = (dt1 == TENZZA_DTYPE_I32) ? int64_t(in1.at<int32_t>(s1)) : in1.at<int64_t>(s1);
                    const int64_t mult = (p0 == 1) ? 12ll : ((p0 == 3) ? 3ll : 1ll);
                    const __int128 totMo = static_cast<__int128>(sgn) * static_cast<__int128>(n) * static_cast<__int128>(mult);
                    if (totMo > static_cast<__int128>(INT64_MAX) || totMo < static_cast<__int128>(INT64_MIN) ||
                        !AddMonthsClampTimestamp(tsUs, int64_t(totMo), outUs)) {
                        dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG;
                    }
                } else {
                    int64_t deltaUs = 0ll;
                    if (dt1 == TENZZA_DTYPE_F64) {
                        const double dv = in1.at<double>(s1);
                        const double u = dv * ((p0 == 8) ? 1000000.0 : ((p0 == 9) ? 1000.0 : 1.0));
                        if (!std::isfinite(dv) || u > 9e18 || u < -9e18) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                        deltaUs = int64_t(std::llrint(u));
                    } else {
                        const int64_t n = (dt1 == TENZZA_DTYPE_I32) ? int64_t(in1.at<int32_t>(s1)) : in1.at<int64_t>(s1);
                        static constexpr int64_t kMul[7] = {7ll*kMicrosPerDay, kMicrosPerDay, kMicrosPerHour, kMicrosPerMin, kMicrosPerSec, 1000ll, 1ll};
                        const int64_t mult = (p0 >= 4 && p0 <= 10) ? kMul[p0 - 4] : 1ll;
                        if (!checkedMulI64(n, mult, deltaUs)) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                    }
                    const __int128 sum = static_cast<__int128>(tsUs) + static_cast<__int128>(sgn) * static_cast<__int128>(deltaUs);
                    if (sum >= static_cast<__int128>(INT64_MAX) || sum <= static_cast<__int128>(-INT64_MAX)) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                    outUs = int64_t(sum);
                }
            }
            fo.as<int64_t>()[r] = outUs;
        }
    }
    return fo.finish(dstOut, rows);
}

// ---------------------------------------------------------------------------
// Mode 77: PRINTF / FORMAT Single-Arg Formatter
// ---------------------------------------------------------------------------

int32_t evalPrintfFmt(const TenzzaColumnView *inputs, uint32_t opIn, const char *hDesc, uint32_t descLen,
                      const uint64_t *fb, uint64_t fr, TenzzaColumnView *dstOut) {
    resetOut(dstOut, TENZZA_DTYPE_VARCHAR);
    if (opIn != 1u || !hDesc || descLen < sizeof(pf::FmtSpecDesc)) return TENZZA_STRING_ERR_INVALID_ARG;
    pf::FmtSpecDesc spDesc{}; std::memcpy(&spDesc, hDesc, sizeof(spDesc));
    bool anyPending = fb && ::m8::isPtrPending(fb);
    const bool isStr = (inputs[0].dtype == TENZZA_DTYPE_VARCHAR);
    StrReader strIn; FlatReader numIn; uint64_t srcRows = 0ull;
    if (isStr) { if (!strIn.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG; srcRows = strIn.rowCount; }
    else { if (!numIn.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG; srcRows = numIn.rowCount; }
    const uint64_t rows = std::max(srcRows, fr);
    if (srcRows == 0ull || rows == 0ull) return finalizeEmptyVarchar(dstOut);
    if (badBroadcast(srcRows, rows) || (fb && fr != rows)) return TENZZA_STRING_ERR_INVALID_ARG;
    if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    auto readNum = [&](uint64_t idx, bool &isS, bool &isF, double &fv) -> uint64_t {
        isS = false; isF = false; fv = 0.0;
        const int32_t dt = numIn.view.dtype;
        if (dt == TENZZA_DTYPE_F32) { isF = true; fv = double(numIn.at<float>(idx)); return 0ull; }
        if (dt == TENZZA_DTYPE_F64) { isF = true; fv = numIn.at<double>(idx); return 0ull; }
        isS = (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64);
        return (dt == TENZZA_DTYPE_U64) ? numIn.at<uint64_t>(idx) : uint64_t(numIn.readI64(idx));
    };
    return runVarcharOp(rows, dstOut,
        [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
            bool unsup = false;
            if (!bitValid(fb, r)) { valid = false; return TENZZA_STRING_OK; }
            if (isStr) {
                const uint8_t *sp = nullptr; uint32_t sl = 0u;
                if (!strIn.read(r, sp, sl)) { valid = false; return TENZZA_STRING_OK; }
                outLen = pf::FormatStrArg(sp, sl, spDesc, nullptr, unsup);
            } else {
                uint64_t s0 = 0ull;
                if (!numIn.resolveRow(r, s0)) { valid = false; return TENZZA_STRING_OK; }
                bool isS = false, isF = false; double fv = 0.0;
                const uint64_t u = readNum(s0, isS, isF, fv);
                outLen = isF ? pf::FormatFloatArg(fv, spDesc, nullptr, unsup) : pf::FormatIntArg(u, isS, spDesc, nullptr);
            }
            if (unsup) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
            valid = true; return TENZZA_STRING_OK;
        },
        [&](uint64_t r, uint8_t *dp, uint32_t /*len*/) {
            bool unsup = false;
            if (isStr) {
                const uint8_t *sp = nullptr; uint32_t sl = 0u; (void)strIn.read(r, sp, sl);
                (void)pf::FormatStrArg(sp, sl, spDesc, dp, unsup);
            } else {
                uint64_t s0 = 0ull; (void)numIn.resolveRow(r, s0);
                bool isS = false, isF = false; double fv = 0.0;
                const uint64_t u = readNum(s0, isS, isF, fv);
                if (isF) (void)pf::FormatFloatArg(fv, spDesc, dp, unsup); else (void)pf::FormatIntArg(u, isS, spDesc, dp);
            }
        });
}

// ---------------------------------------------------------------------------
// Mode 78: Extended Temporal Ops (AGE, MAKE_TIME, TS_NS, TSTZ, TO_INTERVAL, ADD_IV, EXTRACT/DIFF)
// ---------------------------------------------------------------------------

int32_t evalTemporalExt(const TenzzaColumnView *inputs, uint32_t opIn, const char *hParams,
                        uint32_t subop, const uint64_t *fb, uint64_t fr, TenzzaColumnView *dstOut) {
    if (opIn == 0u || opIn > 6u || subop < 1u || subop > 10u) return TENZZA_STRING_ERR_INVALID_ARG;
    int32_t p0 = 0, p1 = 0, p2 = 0;
    if (hParams) {
        if (subop == 4u) std::memcpy(&p0, hParams, sizeof(int32_t));
        else { p0 = uint8_t(hParams[0]); p1 = uint8_t(hParams[1]); p2 = uint8_t(hParams[2]); }
    }
    int32_t outDt = TENZZA_DTYPE_I64;
    if (subop == 1u || subop == 5u) outDt = TENZZA_DTYPE_I128;
    else if (subop == 6u && p2 != 0) outDt = TENZZA_DTYPE_I32;
    else if ((subop == 7u && p0 == 6) || (subop == 8u && p0 == 18)) outDt = TENZZA_DTYPE_F64;
    resetOut(dstOut, outDt);

    bool anyPending = fb && ::m8::isPtrPending(fb);
    FlatReader ins[6]; uint64_t rows = fr;
    for (uint32_t i = 0u; i < opIn; ++i) {
        if (!ins[i].init(inputs[i], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
        if (ins[i].rowCount == 0ull) return TENZZA_STRING_OK;
        rows = std::max(rows, ins[i].rowCount);
    }
    if (rows == 0ull) return TENZZA_STRING_OK;
    if (fb && fr != rows) return TENZZA_STRING_ERR_INVALID_ARG;
    for (uint32_t i = 0u; i < opIn; ++i) {
        if (badBroadcast(ins[i].rowCount, rows)) return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    FixedOut fo;
    if (!fo.init(rows, outDt)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    for (uint64_t r = 0ull; r < rows; ++r) {
        const bool active = bitValid(fb, r);
        uint64_t s[6]{}; bool ok[6]{};
        for (uint32_t i = 0u; i < opIn; ++i) ok[i] = active && ins[i].resolveRow(r, s[i]);

        if (subop == 1u) {
            IntervalFields age{};
            if (opIn >= 2u && ok[0] && ok[1] && ComputeAgeInterval(ins[0].at<int64_t>(s[0]), ins[1].at<int64_t>(s[1]), age)) {
                fo.setValid(r); fo.as<TenzzaI128>()[r] = packInterval(age.months, age.days, age.micros);
            } else fo.anyNull = true;
        } else if (subop == 2u) {
            if (opIn < 3u || !ok[0] || !ok[1] || !ok[2]) { fo.anyNull = true; continue; }
            const double sv = (ins[2].view.dtype == TENZZA_DTYPE_F64) ? ins[2].at<double>(s[2]) : double(ins[2].readI64(s[2]));
            int64_t tUs = 0ll;
            if (!MakeTimeChecked(ins[0].readI64(s[0]), ins[1].readI64(s[1]), sv, tUs)) { dstOut->has_nulls = 3u; return TENZZA_STRING_ERR_INVALID_ARG; }
            fo.setValid(r); fo.as<int64_t>()[r] = tUs;
        } else if (subop == 3u) {
            if (!ok[0]) { fo.anyNull = true; continue; }
            fo.setValid(r); fo.as<int64_t>()[r] = ins[0].readI64(s[0]);
        } else if (subop == 4u) {
            if (opIn < 6u || !ok[0] || !ok[1] || !ok[2] || !ok[3] || !ok[4] || !ok[5]) { fo.anyNull = true; continue; }
            const int64_t y = ins[0].at<int64_t>(s[0]), mo = ins[1].at<int64_t>(s[1]), dd = ins[2].at<int64_t>(s[2]);
            int64_t tUs = 0ll;
            if (y < -300000ll || y > 300000ll) { dstOut->has_nulls = 7u; return TENZZA_STRING_ERR_INVALID_ARG; }
            if (mo < 1ll || mo > 12ll || dd < 1ll || dd > int64_t(DaysInMonthGregorian(y, int32_t(mo))) ||
                !MakeTimeChecked(ins[3].at<int64_t>(s[3]), ins[4].at<int64_t>(s[4]), ins[5].at<double>(s[5]), tUs)) {
                dstOut->has_nulls = 3u; return TENZZA_STRING_ERR_INVALID_ARG;
            }
            const __int128 totUs = static_cast<__int128>(DaysFromCivil(y, int32_t(mo), int32_t(dd))) * kMicrosPerDay +
                                   static_cast<__int128>(tUs) - static_cast<__int128>(p0) * kMicrosPerMin;
            if (totUs >= static_cast<__int128>(INT64_MAX) || totUs <= static_cast<__int128>(-INT64_MAX)) { dstOut->has_nulls = 7u; return TENZZA_STRING_ERR_INVALID_ARG; }
            fo.setValid(r); fo.as<int64_t>()[r] = int64_t(totUs);
        } else if (subop == 5u) {
            if (!ok[0]) { fo.anyNull = true; continue; }
            int32_t months = 0, days = 0; int64_t micros = 0ll; bool bad = false;
            if (ins[0].view.dtype == TENZZA_DTYPE_F64) {
                const double dv = ins[0].at<double>(s[0]);
                const double u = dv * ((p0 == 8) ? 1000000.0 : ((p0 == 9) ? 1000.0 : 1.0));
                if (!std::isfinite(dv) || u > 9e18 || u < -9e18) bad = true; else micros = int64_t(std::llrint(u));
            } else {
                const int64_t n = ins[0].readI64(s[0]);
                if (p0 >= 1 && p0 <= 5) {
                    static constexpr int64_t kScale[5] = {12ll, 1ll, 3ll, 7ll, 1ll};
                    const __int128 v = static_cast<__int128>(n) * kScale[p0 - 1];
                    if (v > INT32_MAX || v < INT32_MIN) bad = true;
                    else if (p0 <= 3) months = int32_t(v); else days = int32_t(v);
                } else {
                    static constexpr int64_t kMu[5] = {kMicrosPerHour, kMicrosPerMin, kMicrosPerSec, 1000ll, 1ll};
                    const int64_t mult = (p0 >= 6 && p0 <= 10) ? kMu[p0 - 6] : 1ll;
                    if (!checkedMulI64(n, mult, micros)) bad = true;
                }
            }
            if (bad) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
            fo.setValid(r); fo.as<TenzzaI128>()[r] = packInterval(months, days, micros);
        } else if (subop == 6u) {
            if (opIn < 2u || !ok[0] || !ok[1]) { fo.anyNull = true; continue; }
            const bool isSubF = (p0 & 1) != 0, onlyMd = (p0 & 2) != 0, onlyUs = (p0 & 4) != 0;
            const bool preUsNeg = (p0 & 8) != 0, postUsPos = (p0 & 16) != 0;
            int64_t mo = 0ll, da = 0ll, mi = 0ll;
            unpackInterval(ins[1].at<TenzzaI128>(s[1]), mo, da, mi);
            const int64_t sgn = isSubF ? -1ll : 1ll;
            const bool negFirst = (static_cast<__int128>(sgn) * mo < 0 || static_cast<__int128>(sgn) * da < 0 ||
                                   static_cast<__int128>(sgn) * mi < 0);
            int64_t tsUs = 0ll;
            if (p1 != 0) {
                const int32_t dv = ins[0].at<int32_t>(s[0]);
                if (dv == INT32_MAX) tsUs = INT64_MAX;
                else if (dv == -INT32_MAX || dv == INT32_MIN) tsUs = -INT64_MAX;
                else {
                    const __int128 dUs = static_cast<__int128>(dv) * kMicrosPerDay;
                    if (dUs >= static_cast<__int128>(INT64_MAX) || dUs <= static_cast<__int128>(-INT64_MAX)) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                    tsUs = int64_t(dUs);
                }
            } else tsUs = ((onlyUs || postUsPos) && mo == 0ll && da == 0ll && opIn >= 3u && ok[2]) ? ins[2].at<int64_t>(s[2]) : ins[0].at<int64_t>(s[0]);
            const int64_t effMo = (onlyUs || preUsNeg || postUsPos) ? 0ll : mo;
            const int64_t effDa = (onlyUs || preUsNeg || postUsPos) ? 0ll : da;
            const int64_t effMi = onlyMd ? 0ll : (preUsNeg ? (negFirst ? mi : 0ll) : (postUsPos ? (negFirst ? 0ll : mi) : mi));
            int64_t outUs = tsUs;
            if (IsTimestampFinite(tsUs)) {
                int64_t tmpUs = tsUs;
                if (effMo != 0ll && !AddMonthsClampTimestamp(tsUs, sgn * effMo, tmpUs)) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                const __int128 sum = static_cast<__int128>(tmpUs) + static_cast<__int128>(sgn) * (static_cast<__int128>(effDa) * kMicrosPerDay + static_cast<__int128>(effMi));
                if (sum >= static_cast<__int128>(INT64_MAX) || sum <= static_cast<__int128>(-INT64_MAX)) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
                outUs = int64_t(sum);
            }
            fo.setValid(r);
            if (p2 != 0) fo.as<int32_t>()[r] = (outUs == INT64_MAX) ? INT32_MAX : ((outUs == -INT64_MAX) ? -INT32_MAX : int32_t(FloorDivI64(outUs, kMicrosPerDay)));
            else fo.as<int64_t>()[r] = outUs;
        } else if (subop == 7u) {
            if (!ok[0]) { fo.anyNull = true; continue; }
            fo.setValid(r);
            const int64_t t = ins[0].at<int64_t>(s[0]);
            if (p0 == 6) fo.as<double>()[r] = double(t) / 1000000.0;
            else {
                const int64_t rm = t % kMicrosPerMin;
                fo.as<int64_t>()[r] = (p0 == 1) ? (t / kMicrosPerHour) : ((p0 == 2) ? ((t / kMicrosPerMin) % 60ll)
                                    : ((p0 == 3) ? (rm / kMicrosPerSec) : ((p0 == 4) ? (rm / 1000ll) : ((p0 == 5) ? rm : 0ll))));
            }
        } else if (subop == 8u) {
            int64_t iv = 0ll; double fv = 0.0;
            if (!ok[0] || !evalExtractTsRes(ins[0].at<int64_t>(s[0]), uint8_t(p1), uint8_t(p0), iv, fv)) { fo.anyNull = true; continue; }
            fo.setValid(r);
            if (p0 == 18) fo.as<double>()[r] = fv; else fo.as<int64_t>()[r] = iv;
        } else if (subop == 9u) {
            if (opIn < 2u || !ok[0] || !ok[1]) { fo.anyNull = true; continue; }
            fo.setValid(r);
            const int64_t t1 = ins[0].at<int64_t>(s[0]), t2 = ins[1].at<int64_t>(s[1]);
            static constexpr int64_t kTDiv[5] = {kMicrosPerHour, kMicrosPerMin, kMicrosPerSec, 1000ll, 1ll};
            const int64_t div = (p0 >= 1 && p0 <= 5) ? kTDiv[p0 - 1] : 1ll;
            fo.as<int64_t>()[r] = (p1 != 0) ? ((t2 - t1) / div) : ((t2 / div) - (t1 / div));
        } else if (subop == 10u) {
            if (opIn < 2u || !ok[0] || !ok[1]) { fo.anyNull = true; continue; }
            const int64_t u1 = convertTsResToUs(ins[0].at<int64_t>(s[0]), uint8_t(p2 & 3));
            const int64_t u2 = convertTsResToUs(ins[1].at<int64_t>(s[1]), uint8_t((p2 >> 2) & 3));
            if (!IsTimestampFinite(u1) || !IsTimestampFinite(u2)) { fo.anyNull = true; continue; }
            fo.setValid(r); fo.as<int64_t>()[r] = evalDateDiffTsUs(u1, u2, uint8_t(p0), uint8_t(p1));
        }
    }
    return fo.finish(dstOut, rows);
}

// ---------------------------------------------------------------------------
// Mode 79: Extended Cast, Arithmetic, and Internal Compression Ops
// ---------------------------------------------------------------------------

int32_t evalCastExt(const TenzzaColumnView *inputs, uint32_t opIn, const char *hParams,
                    uint32_t subop, const uint64_t *fb, uint64_t fr, TenzzaColumnView *dstOut) {
    if (subop < 1u || subop > 11u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint8_t p0 = hParams ? uint8_t(hParams[0]) : 0u;
    const uint8_t p1 = hParams ? uint8_t(hParams[1]) : 0u;
    const uint8_t p2 = hParams ? uint8_t(hParams[2]) : 0u;
    bool anyPending = fb && ::m8::isPtrPending(fb);

    // A. String-output ops: 1=INTERVAL->VARCHAR, 4=VARCHAR->BLOB
    if (subop == 1u || subop == 4u) {
        if (opIn != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        FlatReader ivIn; StrReader strIn; uint64_t srcRows = 0ull;
        if (subop == 4u) { if (!strIn.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG; srcRows = strIn.rowCount; }
        else { if (!ivIn.init(inputs[0], anyPending) || ivIn.view.dtype != TENZZA_DTYPE_I128) return TENZZA_STRING_ERR_INVALID_ARG; srcRows = ivIn.rowCount; }
        const uint64_t rows = std::max(srcRows, fr);
        if (srcRows == 0ull || rows == 0ull) return finalizeEmptyVarchar(dstOut);
        if (badBroadcast(srcRows, rows) || (fb && fr != rows)) return TENZZA_STRING_ERR_INVALID_ARG;
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        return runVarcharOp(rows, dstOut,
            [&](uint64_t r, uint32_t &outLen, bool &valid) -> int32_t {
                if (subop == 1u) {
                    uint64_t s0 = 0ull;
                    if (!bitValid(fb, r) || !ivIn.resolveRow(r, s0)) { valid = false; return TENZZA_STRING_OK; }
                    uint8_t tmp[96]; outLen = formatIntervalBuf(ivIn.at<TenzzaI128>(s0), tmp); valid = true; return TENZZA_STRING_OK;
                }
                const uint8_t *sp = nullptr; uint32_t sl = 0u;
                if (!bitValid(fb, r) || !strIn.read(r, sp, sl)) { valid = false; return TENZZA_STRING_OK; }
                if (measureBlobParse(sp, sl, outLen)) { valid = true; return TENZZA_STRING_OK; }
                if (p0 != 0u) { valid = false; return TENZZA_STRING_OK; }
                dstOut->has_nulls = 7u; return TENZZA_STRING_ERR_INVALID_ARG;
            },
            [&](uint64_t r, uint8_t *dp, uint32_t /*len*/) {
                if (subop == 1u) {
                    uint64_t s0 = 0ull; (void)ivIn.resolveRow(r, s0);
                    uint8_t tmp[96]; const uint32_t n = formatIntervalBuf(ivIn.at<TenzzaI128>(s0), tmp);
                    std::memcpy(dp, tmp, n);
                } else {
                    const uint8_t *sp = nullptr; uint32_t sl = 0u; (void)strIn.read(r, sp, sl);
                    writeBlobParse(sp, sl, dp);
                }
            });
    }

    // B. VARCHAR -> scalar ops: 2=TIME, 3=UUID, 5=UHUGEINT, 6=TS_RES, 10=compress_string_hugeint
    if (subop == 2u || subop == 3u || subop == 5u || subop == 6u || subop == 10u) {
        if (opIn != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        const int32_t dt = (subop == 3u || subop == 5u || subop == 10u) ? TENZZA_DTYPE_I128 : TENZZA_DTYPE_I64;
        resetOut(dstOut, dt);
        StrReader src;
        if (!src.init(inputs[0], anyPending)) return TENZZA_STRING_ERR_INVALID_ARG;
        const uint64_t rows = std::max(src.rowCount, fr);
        if (src.rowCount == 0ull || rows == 0ull) return TENZZA_STRING_OK;
        if (badBroadcast(src.rowCount, rows) || (fb && fr != rows)) return TENZZA_STRING_ERR_INVALID_ARG;
        if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        FixedOut fo;
        if (!fo.init(rows, dt)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        for (uint64_t r = 0ull; r < rows; ++r) {
            const uint8_t *sp = nullptr; uint32_t sl = 0u;
            if (!bitValid(fb, r) || !src.read(r, sp, sl)) { fo.anyNull = true; continue; }
            bool ok = false;
            if (subop == 10u) {
                uint8_t raw[16]{}; const uint32_t cl = std::min<uint32_t>(sl, 15u); raw[0] = uint8_t(cl);
                for (uint32_t k = 0u; k < cl; ++k) raw[15u - k] = sp[k];
                uint64_t lo = 0ull, hi = 0ull; std::memcpy(&lo, raw, 8u); std::memcpy(&hi, raw + 8u, 8u);
                fo.as<TenzzaI128>()[r] = TenzzaI128{lo, int64_t(hi)}; ok = true;
            } else if (subop == 2u) { int64_t v = 0ll; ok = parseTimeStr(sp, sl, v); if (ok) fo.as<int64_t>()[r] = v; }
            else if (subop == 6u) { int64_t v = 0ll; ok = parseTsResStr(sp, sl, p1, v); if (ok) fo.as<int64_t>()[r] = v; }
            else if (subop == 3u) { TenzzaI128 v{0ull, 0ll}; ok = parseUuidStr(sp, sl, v); if (ok) fo.as<TenzzaI128>()[r] = v; }
            else { TenzzaI128 v{0ull, 0ll}; ok = parseUhugeintStr(sp, sl, v); if (ok) fo.as<TenzzaI128>()[r] = v; }
            if (ok) fo.setValid(r);
            else if (p0 != 0u) fo.anyNull = true;
            else { dstOut->has_nulls = 7u; return TENZZA_STRING_ERR_INVALID_ARG; }
        }
        return fo.finish(dstOut, rows);
    }

    // C. Numeric Cast / Arith ops: 7=UHUGEINT<->scalar, 8=DECIMAL%, 9=HUGEINT // & %, 11=UHUGEINT*
    const bool isBin = (subop == 8u || subop == 9u || subop == 11u);
    if ((isBin && opIn != 2u) || (!isBin && opIn != 1u)) return TENZZA_STRING_ERR_INVALID_ARG;
    if (subop == 11u && (inputs[0].dtype != TENZZA_DTYPE_I128 ||
        inputs[1].dtype != TENZZA_DTYPE_I128 || p2 != TENZZA_DTYPE_I128)) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint8_t outDt = (subop == 9u) ? uint8_t(TENZZA_DTYPE_I128) : p2;
    resetOut(dstOut, int32_t(outDt));
    FlatReader in0, in1;
    if (!in0.init(inputs[0], anyPending) || (isBin && !in1.init(inputs[1], anyPending))) return TENZZA_STRING_ERR_INVALID_ARG;
    uint64_t rows = std::max(in0.rowCount, fr);
    if (isBin) rows = std::max(rows, in1.rowCount);
    if (in0.rowCount == 0ull || (isBin && in1.rowCount == 0ull) || rows == 0ull) return TENZZA_STRING_OK;
    if (badBroadcast(in0.rowCount, rows) || (isBin && badBroadcast(in1.rowCount, rows)) || (fb && fr != rows)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (anyPending && !::m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    FixedOut fo;
    if (!fo.init(rows, int32_t(outDt))) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    for (uint64_t r = 0ull; r < rows; ++r) {
        uint64_t s0 = 0ull, s1 = 0ull;
        if (!bitValid(fb, r) || !in0.resolveRow(r, s0) || (isBin && !in1.resolveRow(r, s1))) { fo.anyNull = true; continue; }
        if (subop == 7u) {
            bool okC = true;
            if (p1 == 0u) {
                const TenzzaI128 w = in0.at<TenzzaI128>(s0);
                const uint64_t hiU = uint64_t(w.hi) ^ (1ull << 63u);
                const double dv = double(hiU) * 18446744073709551616.0 + double(w.lo);
                switch (outDt) {
                case TENZZA_DTYPE_I64: if (hiU || w.lo > uint64_t(INT64_MAX)) okC = false; else fo.as<int64_t>()[r] = int64_t(w.lo); break;
                case TENZZA_DTYPE_U64: if (hiU) okC = false; else fo.as<uint64_t>()[r] = w.lo; break;
                case TENZZA_DTYPE_I32: if (hiU || w.lo > uint64_t(INT32_MAX)) okC = false; else fo.as<int32_t>()[r] = int32_t(w.lo); break;
                case TENZZA_DTYPE_U32: if (hiU || w.lo > 0xFFFFFFFFull) okC = false; else fo.as<uint32_t>()[r] = uint32_t(w.lo); break;
                case TENZZA_DTYPE_I16: if (hiU || w.lo > 32767ull) okC = false; else fo.as<int16_t>()[r] = int16_t(w.lo); break;
                case TENZZA_DTYPE_U16: if (hiU || w.lo > 65535ull) okC = false; else fo.as<uint16_t>()[r] = uint16_t(w.lo); break;
                case TENZZA_DTYPE_I8:  if (hiU || w.lo > 127ull) okC = false; else fo.as<int8_t>()[r] = int8_t(w.lo); break;
                case TENZZA_DTYPE_U8:  if (hiU || w.lo > 255ull) okC = false; else fo.as<uint8_t>()[r] = uint8_t(w.lo); break;
                case TENZZA_DTYPE_I128: if (hiU >> 63u) okC = false; else fo.as<TenzzaI128>()[r] = TenzzaI128{w.lo, int64_t(hiU)}; break;
                case TENZZA_DTYPE_F64: fo.as<double>()[r] = dv; break;
                case TENZZA_DTYPE_F32: fo.as<float>()[r] = float(dv); break;
                case TENZZA_DTYPE_BOOL: fo.as<uint8_t>()[r] = (hiU || w.lo) ? 1u : 0u; break;
                default: okC = false; break;
                }
            } else {
                unsigned __int128 uv = 0; const int32_t dt0 = in0.view.dtype;
                if (dt0 == TENZZA_DTYPE_BOOL) uv = in0.at<uint8_t>(s0) ? 1u : 0u;
                else if (dt0 == TENZZA_DTYPE_F32 || dt0 == TENZZA_DTYPE_F64) {
                    const double rv = std::rint((dt0 == TENZZA_DTYPE_F32) ? double(in0.at<float>(s0)) : in0.at<double>(s0));
                    if (!std::isfinite(rv) || rv < 0.0 || rv >= 340282366920938463463374607431768211456.0) okC = false;
                    else {
                        const uint64_t hiU = uint64_t(std::floor(rv * 5.42101086242752217003726400434970855712890625e-20));
                        const double loD = rv - double(hiU) * 18446744073709551616.0;
                        uv = (static_cast<unsigned __int128>(hiU) << 64u) | ((loD <= 0.0) ? 0ull : uint64_t(loD));
                    }
                } else if (dt0 == TENZZA_DTYPE_U64) uv = static_cast<unsigned __int128>(in0.at<uint64_t>(s0));
                else { const __int128 sv = in0.readI128(s0); if (sv < 0) okC = false; else uv = static_cast<unsigned __int128>(sv); }
                if (okC) fo.as<TenzzaI128>()[r] = TenzzaI128{uint64_t(uv), int64_t(uint64_t(uv >> 64u) ^ (1ull << 63u))};
            }
            if (okC) fo.setValid(r);
            else if (p0 != 0u) fo.anyNull = true;
            else { dstOut->has_nulls = 7u; return TENZZA_STRING_ERR_INVALID_ARG; }
        } else if (subop == 11u) {
            constexpr uint64_t bias = 1ull << 63u;
            const TenzzaI128 lhs = in0.at<TenzzaI128>(s0);
            const TenzzaI128 rhs = in1.at<TenzzaI128>(s1);
            bool overflow = false;
            const auto product = tenzza::common::soft::u128_mul(
                tenzza::common::soft::u128_words(lhs.lo, uint64_t(lhs.hi) ^ bias),
                tenzza::common::soft::u128_words(rhs.lo, uint64_t(rhs.hi) ^ bias), overflow);
            if (overflow) {
                dstOut->has_nulls = 2u;
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            fo.as<TenzzaI128>()[r] = TenzzaI128{product.lo, int64_t(uint64_t(product.hi) ^ bias)};
            fo.setValid(r);
        } else {
            const __int128 a = in0.readI128(s0), b = in1.readI128(s1);
            if (b == 0) { fo.anyNull = true; continue; }
            const __int128 kMin = static_cast<__int128>(static_cast<unsigned __int128>(1) << 127u);
            __int128 res = 0;
            if (subop == 9u && p0 == 0u && a == kMin && b == -1) { dstOut->has_nulls = 2u; return TENZZA_STRING_ERR_INVALID_ARG; }
            if (!(a == kMin && b == -1)) {
                const bool negA = (a < 0), negB = (b < 0);
                const unsigned __int128 ua = negA ? (static_cast<unsigned __int128>(-(a + 1)) + 1u) : static_cast<unsigned __int128>(a);
                const unsigned __int128 ub = negB ? (static_cast<unsigned __int128>(-(b + 1)) + 1u) : static_cast<unsigned __int128>(b);
                uint64_t ql = 0ull, qh = 0ull, rl = 0ull, rh = 0ull;
                sem::DivModU128(uint64_t(ua), uint64_t(ua >> 64u), uint64_t(ub), uint64_t(ub >> 64u), ql, qh, rl, rh);
                const bool isDiv = (subop == 9u && p0 == 0u);
                const unsigned __int128 mag = isDiv ? ((static_cast<unsigned __int128>(qh) << 64u) | ql)
                                                    : ((static_cast<unsigned __int128>(rh) << 64u) | rl);
                const bool negR = isDiv ? (negA != negB) : negA;
                res = negR ? static_cast<__int128>(static_cast<unsigned __int128>(0) - mag) : static_cast<__int128>(mag);
            }
            fo.setValid(r);
            if (outDt == TENZZA_DTYPE_I16) fo.as<int16_t>()[r] = int16_t(res);
            else if (outDt == TENZZA_DTYPE_I32) fo.as<int32_t>()[r] = int32_t(res);
            else if (outDt == TENZZA_DTYPE_I64) fo.as<int64_t>()[r] = int64_t(res);
            else fo.as<TenzzaI128>()[r] = TenzzaI128{uint64_t(res), int64_t(res >> 64u)};
        }
    }
    return fo.finish(dstOut, rows);
}

} // namespace

int32_t evalDynamicStringFmtTempOp(const TenzzaColumnView *inputs, uint32_t numInputs, uint8_t mode,
                                   const char *sep, uint32_t sepLen, uint8_t sepIsNull,
                                   TenzzaColumnView *dstOut, int32_t device) {
    if (device != 0 || !dstOut || !inputs || numInputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool hasFv = (sepIsNull != 0u);
    if (hasFv && numInputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t opIn = hasFv ? (numInputs - 1u) : numInputs;
    const uint64_t *fb = hasFv ? inputs[numInputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = hasFv ? inputs[numInputs - 1u].row_count : 0ull;
    switch (mode) {
    case TENZZA_STR_DYN_MATH_UNARY_F64:
        return evalMathF64(inputs, opIn, false, sepLen, fb, fr, dstOut);
    case TENZZA_STR_DYN_MATH_BINARY_F64:
        return evalMathF64(inputs, opIn, true, sepLen, fb, fr, dstOut);
    case TENZZA_STR_DYN_INTERVAL_EPOCH:
    case TENZZA_STR_DYN_TS_DIFF_INTERVAL:
        return evalIntervalEpochOrDiff(inputs, opIn, mode, sepLen, fb, fr, dstOut);
    case TENZZA_STR_DYN_STRPTIME:
        return evalStrptime(inputs, opIn, sep, sepLen, fb, fr, dstOut);
    case TENZZA_STR_DYN_MATH_EXT:
        return evalMathExt(inputs, opIn, sep, sepLen, fb, fr, dstOut);
    case TENZZA_STR_DYN_PRINTF_FMT:
        return evalPrintfFmt(inputs, opIn, sep, sepLen, fb, fr, dstOut);
    case TENZZA_STR_DYN_TEMPORAL_EXT:
        return evalTemporalExt(inputs, opIn, sep, sepLen, fb, fr, dstOut);
    case TENZZA_STR_DYN_CAST_EXT:
        return evalCastExt(inputs, opIn, sep, sepLen, fb, fr, dstOut);
    default:
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
}

} // namespace tenzza::m8
