#include "metal_context.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_setop_api.h"
#include "tenzza_string_api.h"
#include "tenzza_agg_api.h"
#include "common/semantics/duckdb_semantics.hpp"
#include "common/semantics/tzdb_zone_table.hpp"
#include "common/text_and_format/unicode_case_strip_lut.hpp"
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace m8 {
int32_t evalJson(const TenzzaColumnView *, const TenzzaJsonEvalSpec *, TenzzaColumnView *, int32_t);
int32_t vectorDistanceEval(const TenzzaColumnView *, const TenzzaColumnView *,
                           const TenzzaVectorSearchSpec *, TenzzaColumnView *, int32_t);
int32_t vectorTopkEval(const TenzzaColumnView *, const TenzzaVectorSearchSpec *,
                       uint32_t *, float *, uint64_t *, int32_t);
int32_t vectorIvfPqBuild(const TenzzaColumnView *, const TenzzaIvfPqParams *,
                         TenzzaIvfPqHandle *, int32_t);
int32_t vectorIvfPqSearch(TenzzaIvfPqHandle, const TenzzaVectorSearchSpec *, uint32_t,
                          uint32_t *, float *, uint64_t *, int32_t);
void vectorIvfPqDestroy(TenzzaIvfPqHandle);
} // namespace m8

int32_t tenzza_expr_eval_lift(
    const TenzzaExprProgramDesc *,
    const TenzzaExprLiftSpec *,
    const TenzzaColumnView *,
    uint32_t,
    TenzzaColumnView *,
    double *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
int32_t tenzza_expr_eval_aot(
    int32_t,
    const TenzzaColumnView *,
    uint32_t,
    int64_t,
    int64_t,
    TenzzaColumnView *,
    double *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
namespace {
enum StrftimeTokKind : uint8_t {
    kSfLit = 0u, kSfYear = 1u, kSfMonth = 2u, kSfDay = 3u, kSfHour = 4u, kSfMinute = 5u,
    kSfSecond = 6u, kSfDoy = 7u, kSfDowSun0 = 8u, kSfDowMon1 = 9u, kSfIsoWeek = 10u,
    kSfWdayAbbr = 11u, kSfWdayFull = 12u, kSfMonAbbr = 13u, kSfMonFull = 14u,
    kSfIsoYear = 15u, kSfMillis = 16u, kSfMicros = 17u, kSfNanos = 18u,
    kSfWeekMon = 19u, kSfWeekSun = 20u, kSfYear2 = 21u, kSfHour12 = 22u, kSfAmPm = 23u,
    kSfIsoDate = 24u, kSfIsoTime = 25u, kSfIsoDateTime = 26u,
    kSfDayUnpad = 27u, kSfMonthUnpad = 28u, kSfYear2Unpad = 29u, kSfHourUnpad = 30u,
    kSfHour12Unpad = 31u, kSfMinuteUnpad = 32u, kSfSecondUnpad = 33u, kSfDoyUnpad = 34u
};
struct SfTok { uint8_t kind; uint8_t litOff; uint8_t litLen; };
struct SfProg {
    uint16_t numTokens = 0;
    uint8_t needsHms = 0, needsIso = 0;
    uint8_t litPool[256]{};
    SfTok tokens[64]{};
};
bool compileSf(const char *fmt, uint32_t len, SfProg &out) {
    out = {};
    if (len > 256u || (len > 0u && !fmt)) return false;
    uint32_t lp = 0u, tc = 0u;
    auto pushLit = [&](uint8_t b) -> bool {
        if (tc > 0u && out.tokens[tc - 1u].kind == kSfLit && out.tokens[tc - 1u].litLen < 255u) {
            out.litPool[lp++] = b;
            out.tokens[tc - 1u].litLen += 1u;
            return true;
        }
        if (tc >= 64u) return false;
        out.tokens[tc++] = {kSfLit, uint8_t(lp), 1u};
        out.litPool[lp++] = b;
        return true;
    };
    for (uint32_t i = 0u; i < len; ++i) {
        uint8_t c = uint8_t(fmt[i]);
        if (c != '%') { if (!pushLit(c)) return false; continue; }
        if (i + 1u >= len) return false;
        char sp = fmt[++i];
        if (sp == '%') { if (!pushLit('%')) return false; continue; }
        uint8_t kind = 0u;
        if (sp == '-') {
            if (i + 1u >= len) return false;
            switch (fmt[++i]) {
                case 'd': kind = kSfDayUnpad; break;
                case 'm': kind = kSfMonthUnpad; break;
                case 'y': kind = kSfYear2Unpad; break;
                case 'H': kind = kSfHourUnpad; out.needsHms = 1u; break;
                case 'I': kind = kSfHour12Unpad; out.needsHms = 1u; break;
                case 'M': kind = kSfMinuteUnpad; out.needsHms = 1u; break;
                case 'S': kind = kSfSecondUnpad; out.needsHms = 1u; break;
                case 'j': kind = kSfDoyUnpad; break;
                default: return false;
            }
        } else {
            switch (sp) {
                case 'Y': kind = kSfYear; break;
                case 'm': kind = kSfMonth; break;
                case 'd': kind = kSfDay; break;
                case 'H': kind = kSfHour; out.needsHms = 1u; break;
                case 'M': kind = kSfMinute; out.needsHms = 1u; break;
                case 'S': kind = kSfSecond; out.needsHms = 1u; break;
                case 'j': kind = kSfDoy; break;
                case 'w': kind = kSfDowSun0; break;
                case 'u': kind = kSfDowMon1; break;
                case 'V': kind = kSfIsoWeek; out.needsIso = 1u; break;
                case 'a': kind = kSfWdayAbbr; break;
                case 'A': kind = kSfWdayFull; break;
                case 'b': case 'h': kind = kSfMonAbbr; break;
                case 'B': kind = kSfMonFull; break;
                case 'G': kind = kSfIsoYear; out.needsIso = 1u; break;
                case 'g': kind = kSfMillis; out.needsHms = 1u; break;
                case 'f': kind = kSfMicros; out.needsHms = 1u; break;
                case 'n': kind = kSfNanos; out.needsHms = 1u; break;
                case 'W': kind = kSfWeekMon; break;
                case 'U': kind = kSfWeekSun; break;
                case 'y': kind = kSfYear2; break;
                case 'I': kind = kSfHour12; out.needsHms = 1u; break;
                case 'p': kind = kSfAmPm; out.needsHms = 1u; break;
                case 'x': kind = kSfIsoDate; break;
                case 'X': case 'T': kind = kSfIsoTime; out.needsHms = 1u; break;
                case 'c': kind = kSfIsoDateTime; out.needsHms = 1u; break;
                default: return false;
            }
        }
        if (tc >= 64u) return false;
        out.tokens[tc++] = {kind, 0u, 0u};
    }
    out.numTokens = uint16_t(tc);
    return true;
}
inline void sfW2(uint8_t *d, uint32_t &p, uint32_t v) { d[p++] = uint8_t('0' + v / 10u); d[p++] = uint8_t('0' + v % 10u); }
inline void sfW3(uint8_t *d, uint32_t &p, uint32_t v) { d[p++] = uint8_t('0' + v / 100u); sfW2(d, p, v % 100u); }
inline void sfW4Mod(uint8_t *d, uint32_t &p, uint32_t v) { uint32_t m = v % 10000u; sfW2(d, p, m / 100u); sfW2(d, p, m % 100u); }
inline void sfWUnpad(uint8_t *d, uint32_t &p, uint32_t v) {
    if (v >= 100u) sfW3(d, p, v); else if (v >= 10u) sfW2(d, p, v); else d[p++] = uint8_t('0' + v);
}
inline void sfWYear(uint8_t *d, uint32_t &p, int64_t y) {
    if (y >= 0ll && y < 10000ll) { sfW4Mod(d, p, uint32_t(y)); return; }
    uint64_t mag = y < 0ll ? (uint64_t(-(y + 1ll)) + 1ull) : uint64_t(y);
    if (y < 0ll) d[p++] = '-';
    uint8_t tmp[24]; uint32_t k = 0u;
    do { tmp[k++] = uint8_t('0' + mag % 10ull); mag /= 10ull; } while (mag);
    while (k) d[p++] = tmp[--k];
}
inline uint32_t formatTemporalRow(const SfProg &prog, bool isDate, int64_t raw, uint8_t *dst) {
    int infKind = 0;
    if (isDate) {
        int32_t d = int32_t(raw);
        if (d == INT32_MAX) infKind = 1;
        else if (d == -INT32_MAX || d == INT32_MIN) infKind = -1;
    } else {
        if (raw == INT64_MAX) infKind = 1;
        else if (raw == -INT64_MAX || raw == INT64_MIN) infKind = -1;
    }
    if (infKind != 0) {
        const char *s = infKind < 0 ? "-infinity" : "infinity";
        uint32_t n = infKind < 0 ? 9u : 8u;
        std::memcpy(dst, s, n);
        return n;
    }
    using namespace tenzza::common::semantics;
    const int64_t days = isDate ? int64_t(int32_t(raw)) : FloorDivI64(raw, kMicrosPerDay);
    const CivilDateYMD c = CivilFromDays(days);
    const int32_t dowSun0 = int32_t(FloorModI64(days + 4ll, 7ll));
    const int32_t dowMon1 = (dowSun0 == 0) ? 7 : dowSun0;
    const uint32_t doy = uint32_t(days - DaysFromCivil(c.year, 1, 1) + 1ll);
    uint32_t hour = 0u, minute = 0u, second = 0u, micros = 0u;
    if (!isDate && prog.needsHms) {
        int64_t todUs = FloorModI64(raw, kMicrosPerDay);
        int64_t todSec = todUs / 1000000ll;
        micros = uint32_t(todUs % 1000000ll);
        hour = uint32_t(todSec / 3600ll);
        uint32_t rem = uint32_t(todSec % 3600ll);
        minute = rem / 60u;
        second = rem % 60u;
    }
    const uint32_t hour12 = ((hour % 12u) == 0u) ? 12u : (hour % 12u);
    const uint32_t absY2 = uint32_t((c.year < 0ll ? -c.year : c.year) % 100ll);
    const uint32_t weekMon = (doy + 7u - uint32_t(dowMon1)) / 7u;
    const uint32_t weekSun = (doy + 6u - uint32_t(dowSun0)) / 7u;
    uint32_t isoWeek = 1u;
    int64_t isoYear = c.year;
    if (prog.needsIso) {
        int64_t mon0 = FloorModI64(days + 3ll, 7ll);
        int64_t thu = days - mon0 + 3ll;
        isoYear = CivilFromDays(thu).year;
        isoWeek = uint32_t((thu - DaysFromCivil(isoYear, 1, 1)) / 7ll + 1ll);
    }
    static constexpr const char *kWAbbr[7] = {"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"};
    static constexpr const char *kWFull[7] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
    static constexpr const char *kMAbbr[12] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    static constexpr const char *kMFull[12] = {"January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"};
    uint32_t pos = 0u;
    for (uint16_t t = 0u; t < prog.numTokens; ++t) {
        const auto &tok = prog.tokens[t];
        switch (tok.kind) {
            case kSfLit: std::memcpy(dst + pos, prog.litPool + tok.litOff, tok.litLen); pos += tok.litLen; break;
            case kSfYear: sfWYear(dst, pos, c.year); break;
            case kSfMonth: sfW2(dst, pos, uint32_t(c.month)); break;
            case kSfDay: sfW2(dst, pos, uint32_t(c.day)); break;
            case kSfHour: sfW2(dst, pos, hour); break;
            case kSfMinute: sfW2(dst, pos, minute); break;
            case kSfSecond: sfW2(dst, pos, second); break;
            case kSfDoy: sfW3(dst, pos, doy); break;
            case kSfDowSun0: dst[pos++] = uint8_t('0' + dowSun0); break;
            case kSfDowMon1: dst[pos++] = uint8_t('0' + dowMon1); break;
            case kSfIsoWeek: sfW2(dst, pos, isoWeek); break;
            case kSfWdayAbbr: std::memcpy(dst + pos, kWAbbr[dowSun0], 3u); pos += 3u; break;
            case kSfWdayFull: { const char *s = kWFull[dowSun0]; size_t n = std::strlen(s); std::memcpy(dst + pos, s, n); pos += uint32_t(n); break; }
            case kSfMonAbbr: std::memcpy(dst + pos, kMAbbr[c.month - 1], 3u); pos += 3u; break;
            case kSfMonFull: { const char *s = kMFull[c.month - 1]; size_t n = std::strlen(s); std::memcpy(dst + pos, s, n); pos += uint32_t(n); break; }
            case kSfIsoYear: sfW4Mod(dst, pos, uint32_t(int32_t(isoYear))); break;
            case kSfMillis: sfW3(dst, pos, micros / 1000u); break;
            case kSfMicros: sfW3(dst, pos, micros / 1000u); sfW3(dst, pos, micros % 1000u); break;
            case kSfNanos: sfW3(dst, pos, micros / 1000u); sfW3(dst, pos, micros % 1000u); dst[pos++] = '0'; dst[pos++] = '0'; dst[pos++] = '0'; break;
            case kSfWeekMon: sfW2(dst, pos, weekMon); break;
            case kSfWeekSun: sfW2(dst, pos, weekSun); break;
            case kSfYear2: sfW2(dst, pos, absY2); break;
            case kSfHour12: sfW2(dst, pos, hour12); break;
            case kSfAmPm: std::memcpy(dst + pos, hour < 12u ? "AM" : "PM", 2u); pos += 2u; break;
            case kSfIsoDate: sfWYear(dst, pos, c.year); dst[pos++] = '-'; sfW2(dst, pos, uint32_t(c.month)); dst[pos++] = '-'; sfW2(dst, pos, uint32_t(c.day)); break;
            case kSfIsoTime: sfW2(dst, pos, hour); dst[pos++] = ':'; sfW2(dst, pos, minute); dst[pos++] = ':'; sfW2(dst, pos, second); break;
            case kSfIsoDateTime:
                sfWYear(dst, pos, c.year); dst[pos++] = '-'; sfW2(dst, pos, uint32_t(c.month)); dst[pos++] = '-'; sfW2(dst, pos, uint32_t(c.day));
                dst[pos++] = ' '; sfW2(dst, pos, hour); dst[pos++] = ':'; sfW2(dst, pos, minute); dst[pos++] = ':'; sfW2(dst, pos, second); break;
            case kSfDayUnpad: sfWUnpad(dst, pos, uint32_t(c.day)); break;
            case kSfMonthUnpad: sfWUnpad(dst, pos, uint32_t(c.month)); break;
            case kSfYear2Unpad: sfWUnpad(dst, pos, absY2); break;
            case kSfHourUnpad: sfWUnpad(dst, pos, hour); break;
            case kSfHour12Unpad: sfWUnpad(dst, pos, hour12); break;
            case kSfMinuteUnpad: sfWUnpad(dst, pos, minute); break;
            case kSfSecondUnpad: sfWUnpad(dst, pos, second); break;
            case kSfDoyUnpad: sfWUnpad(dst, pos, doy); break;
            default: break;
        }
    }
    return pos;
}
} // namespace

int32_t tenzza_expr_eval_strftime(const TenzzaColumnView *temporal_col, const char *h_fmt_utf8,
                                  uint32_t fmt_len, TenzzaColumnView *dst_out, int32_t device_id) {
    if (device_id || !temporal_col || !dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (temporal_col->dtype != TENZZA_DTYPE_I32 && temporal_col->dtype != TENZZA_DTYPE_I64) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (dst_out->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;
    SfProg prog{};
    if (!compileSf(h_fmt_utf8, fmt_len, prog)) return TENZZA_EXPR_ERR_UNSUPPORTED;
    TenzzaColumnView src = *temporal_col;
    std::shared_ptr<void> pin;
    if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        pin = m8::pinFixed(src);
        if (!pin) return TENZZA_EXPR_ERR_INVALID_ARG;
        src.d_indexed_row_ids = temporal_col->d_indexed_row_ids;
        src.indexed_allow_null_sentinel = temporal_col->indexed_allow_null_sentinel;
        if (temporal_col->d_indexed_row_ids) src.row_count = temporal_col->row_count;
    }
    if (src.storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;
    const uint64_t rows = src.row_count;
    if (dst_out->row_count != 0ull && dst_out->row_count != rows) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (rows > uint64_t(INT32_MAX)) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (rows > 0ull && (!src.d_data || !dst_out->d_offs)) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    if (rows == 0ull) {
        if (dst_out->d_offs) dst_out->d_offs[0] = 0u;
        dst_out->row_count = 0ull;
        dst_out->byte_count = 0ull;
        dst_out->has_nulls = 0u;
        return TENZZA_EXPR_OK;
    }
    const size_t maskWords = size_t((rows + 63ull) / 64ull);
    if (dst_out->d_valid_bits) std::memset(dst_out->d_valid_bits, 0, maskWords * 8u);
    const bool isDate = (src.dtype == TENZZA_DTYPE_I32);
    std::vector<uint8_t> buf;
    buf.reserve(size_t(rows) * 24u);
    uint8_t tmp[512];
    bool anyNull = false;
    dst_out->d_offs[0] = 0u;
    for (uint64_t r = 0ull; r < rows; ++r) {
        uint64_t rr = r;
        bool ok = true;
        if (src.d_indexed_row_ids) {
            int32_t m = src.d_indexed_row_ids[r];
            if (m < 0) ok = false;
            else rr = uint64_t(m);
        }
        if (ok && src.d_valid_bits && !((src.d_valid_bits[rr >> 6u] >> (rr & 63u)) & 1ull)) ok = false;
        if (!ok) {
            anyNull = true;
            if (dst_out->d_lens) dst_out->d_lens[r] = 0u;
            dst_out->d_offs[r + 1u] = uint32_t(buf.size());
            continue;
        }
        int64_t raw = 0ll;
        if (isDate) {
            int32_t v = 0;
            std::memcpy(&v, static_cast<const uint8_t *>(src.d_data) + rr * 4u, 4u);
            raw = int64_t(v);
        } else {
            std::memcpy(&raw, static_cast<const uint8_t *>(src.d_data) + rr * 8u, 8u);
        }
        uint32_t n = formatTemporalRow(prog, isDate, raw, tmp);
        if (buf.size() + n > 0xFFFFFFFEull) return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
        buf.insert(buf.end(), tmp, tmp + n);
        if (dst_out->d_lens) dst_out->d_lens[r] = n;
        dst_out->d_offs[r + 1u] = uint32_t(buf.size());
        if (dst_out->d_valid_bits) dst_out->d_valid_bits[r >> 6u] |= (1ull << (r & 63u));
    }
    dst_out->row_count = rows;
    dst_out->has_nulls = anyNull ? 1u : 0u;
    if (buf.size() > dst_out->byte_count || (!buf.empty() && !dst_out->d_data)) {
        dst_out->byte_count = buf.size();
        return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
    }
    if (!buf.empty()) std::memcpy(dst_out->d_data, buf.data(), buf.size());
    dst_out->byte_count = buf.size();
    return TENZZA_EXPR_OK;
}

namespace {
int32_t buildCanonicalDict(const std::vector<std::string> &entries, const uint64_t *dictValidIn,
                           const uint32_t *srcCodes, uint64_t rowCount, uint64_t *srcValidBits,
                           bool srcHasNulls, bool canBorrowCodes, const int32_t *indexedRowIds,
                           uint64_t baseTableRows, uint8_t allowNullSentinel, uint8_t canonicalize,
                           TenzzaColumnView *dstOut, uint8_t *ownsCodesOut, int32_t device) {
    uint32_t oldD = uint32_t(entries.size());
    std::vector<uint32_t> remap(oldD, 0xffffffffu);
    std::vector<uint8_t> outBytes;
    std::vector<uint32_t> outOffs;
    std::vector<uint32_t> outLens;
    std::vector<uint8_t> outDictValid;
    bool changedCodes = false;
    bool hasDictNulls = false;

    if (canonicalize) {
        std::unordered_map<std::string, uint32_t> dedup;
        dedup.reserve(oldD * 2u + 16u);
        outOffs.reserve(oldD + 1u);
        outLens.reserve(oldD);
        outOffs.push_back(0u);
        for (uint32_t i = 0; i < oldD; ++i) {
            bool valid = !dictValidIn || ((dictValidIn[i >> 6] >> (i & 63)) & 1ull);
            if (!valid) {
                remap[i] = 0xffffffffu;
                changedCodes = true;
                hasDictNulls = true;
                continue;
            }
            auto [it, inserted] = dedup.emplace(entries[i], uint32_t(outLens.size()));
            if (inserted) {
                outBytes.insert(outBytes.end(), entries[i].begin(), entries[i].end());
                outOffs.push_back(uint32_t(outBytes.size()));
                outLens.push_back(uint32_t(entries[i].size()));
            }
            remap[i] = it->second;
            if (remap[i] != i) changedCodes = true;
        }
    } else {
        outOffs.reserve(oldD + 1u);
        outLens.reserve(oldD);
        outOffs.push_back(0u);
        for (uint32_t i = 0; i < oldD; ++i) {
            bool valid = !dictValidIn || ((dictValidIn[i >> 6] >> (i & 63)) & 1ull);
            if (!valid) hasDictNulls = true;
            outBytes.insert(outBytes.end(), entries[i].begin(), entries[i].end());
            outOffs.push_back(uint32_t(outBytes.size()));
            outLens.push_back(uint32_t(entries[i].size()));
            remap[i] = i;
        }
    }

    uint32_t newD = uint32_t(outLens.size());
    void *dData = nullptr, *dOffs = nullptr, *dLens = nullptr, *dCodes = nullptr, *dValid = nullptr, *dDictValid = nullptr;
    auto cleanup = [&]() {
        if (dData) tenzza_device_free(dData, device);
        if (dOffs) tenzza_device_free(dOffs, device);
        if (dLens) tenzza_device_free(dLens, device);
        if (dCodes) tenzza_device_free(dCodes, device);
        if (dValid) tenzza_device_free(dValid, device);
        if (dDictValid) tenzza_device_free(dDictValid, device);
    };
    if (tenzza_device_alloc(std::max<size_t>(16u, outBytes.size()), &dData, device) ||
        tenzza_device_alloc((size_t(newD) + 1u) * 4u, &dOffs, device) ||
        tenzza_device_alloc(std::max<size_t>(1u, newD) * 4u, &dLens, device)) {
        cleanup();
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    if (!outBytes.empty()) std::memcpy(dData, outBytes.data(), outBytes.size());
    std::memcpy(dOffs, outOffs.data(), (size_t(newD) + 1u) * 4u);
    if (newD) std::memcpy(dLens, outLens.data(), size_t(newD) * 4u);

    if (!canonicalize && hasDictNulls && dictValidIn && newD) {
        size_t dw = (size_t(newD) + 63u) / 64u;
        if (tenzza_device_alloc(dw * 8u, &dDictValid, device)) { cleanup(); return TENZZA_EXPR_ERR_DEVICE_ALLOC; }
        std::memcpy(dDictValid, dictValidIn, dw * 8u);
    }

    bool needNewCodes = !canBorrowCodes || changedCodes || indexedRowIds != nullptr;
    uint8_t outHasNulls = srcHasNulls ? 1u : 0u;
    const uint32_t *finalCodes = srcCodes;
    uint64_t *finalValid = srcValidBits;

    if (needNewCodes) {
        if (tenzza_device_alloc(std::max<size_t>(1u, size_t(rowCount)) * 4u, &dCodes, device)) {
            cleanup();
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        size_t vw = (size_t(rowCount) + 63u) / 64u;
        bool allocValid = srcHasNulls || hasDictNulls || (indexedRowIds && allowNullSentinel);
        if (allocValid && rowCount) {
            if (tenzza_device_alloc(vw * 8u, &dValid, device)) { cleanup(); return TENZZA_EXPR_ERR_DEVICE_ALLOC; }
        }
        if (rowCount) {
            // Resolve row codes (optionally via indexedRowIds) then remap via GPU gather!
            if (indexedRowIds && !changedCodes) {
                // Direct zero-copy GPU gather straight into dCodes/dValid (no temp alloc, no CPU memcpy!)
                TenzzaColumnView sc{}, dc{};
                sc.dtype = dc.dtype = TENZZA_DTYPE_I32;
                sc.row_count = baseTableRows;
                sc.d_data = const_cast<uint32_t *>(srcCodes);
                sc.d_valid_bits = srcValidBits;
                dc.row_count = rowCount;
                dc.d_data = dCodes;
                dc.d_valid_bits = static_cast<uint64_t *>(dValid);
                int32_t grc = tenzza_prim_gather(&sc, indexedRowIds, rowCount, allowNullSentinel, &dc, device);
                if (grc) {
                    cleanup();
                    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
                if (dc.has_nulls) {
                    if (m8::hasPendingWork() && !m8::flush()) { cleanup(); return TENZZA_EXPR_ERR_KERNEL_LAUNCH; }
                    auto *cp = static_cast<int32_t *>(dCodes);
                    auto *vp = static_cast<const uint64_t *>(dValid);
                    if (vp) {
                        for (uint64_t r = 0; r < rowCount; ++r)
                            if (!((vp[r >> 6] >> (r & 63)) & 1ull)) cp[r] = 0;
                    }
                    outHasNulls = 1u;
                } else if (dValid && !srcValidBits && !allowNullSentinel) {
                    // prim_gather already populated dValid with all-1s via prim_pack
                }
            } else {
                void *tmpBaseCodes = nullptr;
                void *tmpBaseValid = nullptr;
                const int32_t *inCodes = reinterpret_cast<const int32_t *>(srcCodes);
                const uint64_t *inRowValid = srcValidBits;
                if (indexedRowIds) {
                    if (tenzza_device_alloc(size_t(rowCount) * 4u, &tmpBaseCodes, device) ||
                        tenzza_device_alloc(vw * 8u, &tmpBaseValid, device)) {
                        if (tmpBaseCodes) tenzza_device_free(tmpBaseCodes, device);
                        if (tmpBaseValid) tenzza_device_free(tmpBaseValid, device);
                        cleanup();
                        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
                    }
                    TenzzaColumnView sc{}, dc{};
                    sc.dtype = dc.dtype = TENZZA_DTYPE_I32;
                    sc.row_count = baseTableRows;
                    sc.d_data = const_cast<uint32_t *>(srcCodes);
                    sc.d_valid_bits = srcValidBits;
                    dc.row_count = rowCount;
                    dc.d_data = tmpBaseCodes;
                    dc.d_valid_bits = static_cast<uint64_t *>(tmpBaseValid);
                    int32_t grc = tenzza_prim_gather(&sc, indexedRowIds, rowCount, allowNullSentinel, &dc, device);
                    if (grc) {
                        tenzza_device_free(tmpBaseCodes, device);
                        tenzza_device_free(tmpBaseValid, device);
                        cleanup();
                        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                    }
                    if (dc.has_nulls) {
                        if (m8::hasPendingWork() && !m8::flush()) {
                            tenzza_device_free(tmpBaseCodes, device);
                            tenzza_device_free(tmpBaseValid, device);
                            cleanup();
                            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                        }
                        auto *cp = static_cast<int32_t *>(tmpBaseCodes);
                        auto *vp = static_cast<const uint64_t *>(tmpBaseValid);
                        for (uint64_t r = 0; r < rowCount; ++r)
                            if (!((vp[r >> 6] >> (r & 63)) & 1ull)) cp[r] = 0;
                        outHasNulls = 1u;
                    }
                    inCodes = static_cast<const int32_t *>(tmpBaseCodes);
                    inRowValid = dc.has_nulls ? static_cast<const uint64_t *>(tmpBaseValid) : nullptr;
                }
                if (changedCodes) {
                    void *dRemap = nullptr;
                    if (tenzza_device_alloc(std::max<size_t>(1u, oldD) * 4u, &dRemap, device)) {
                        if (tmpBaseCodes) tenzza_device_free(tmpBaseCodes, device);
                        if (tmpBaseValid) tenzza_device_free(tmpBaseValid, device);
                        cleanup();
                        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
                    }
                    if (oldD) std::memcpy(dRemap, remap.data(), size_t(oldD) * 4u);
                    TenzzaColumnView rc{}, oc{};
                    rc.dtype = oc.dtype = TENZZA_DTYPE_I32;
                    rc.row_count = oldD;
                    rc.d_data = dRemap;
                    oc.row_count = rowCount;
                    oc.d_data = dCodes;
                    oc.d_valid_bits = static_cast<uint64_t *>(dValid);
                    int32_t grc = tenzza_prim_gather(&rc, inCodes, rowCount, 1, &oc, device);
                    tenzza_device_free(dRemap, device);
                    if (grc) {
                        if (tmpBaseCodes) tenzza_device_free(tmpBaseCodes, device);
                        if (tmpBaseValid) tenzza_device_free(tmpBaseValid, device);
                        cleanup();
                        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                    }
                    if (dValid && inRowValid) {
                        if (m8::hasPendingWork() && !m8::flush()) {
                            if (tmpBaseCodes) tenzza_device_free(tmpBaseCodes, device);
                            if (tmpBaseValid) tenzza_device_free(tmpBaseValid, device);
                            cleanup();
                            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                        }
                        auto *dv = static_cast<uint64_t *>(dValid);
                        for (size_t w = 0; w < vw; ++w) dv[w] &= inRowValid[w];
                        outHasNulls = 1u;
                    } else if (oc.has_nulls) {
                        outHasNulls = 1u;
                    }
                } else {
                    if (!m8::flushIfAnyPending({inCodes, inRowValid})) {
                        if (tmpBaseCodes) tenzza_device_free(tmpBaseCodes, device);
                        if (tmpBaseValid) tenzza_device_free(tmpBaseValid, device);
                        cleanup();
                        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                    }
                    std::memcpy(dCodes, inCodes, size_t(rowCount) * 4u);
                    if (dValid) {
                        if (inRowValid) std::memcpy(dValid, inRowValid, vw * 8u);
                        else std::memset(dValid, 0xFF, vw * 8u);
                    }
                }
                if (tmpBaseCodes) tenzza_device_free(tmpBaseCodes, device);
                if (tmpBaseValid) tenzza_device_free(tmpBaseValid, device);
            }
        }
        finalCodes = static_cast<const uint32_t *>(dCodes);
        finalValid = static_cast<uint64_t *>(dValid);
    }

    *dstOut = {};
    dstOut->dtype = TENZZA_DTYPE_VARCHAR;
    dstOut->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    dstOut->row_count = rowCount;
    dstOut->byte_count = outBytes.size();
    dstOut->has_nulls = outHasNulls;
    dstOut->d_data = dData;
    dstOut->d_offs = static_cast<uint32_t *>(dOffs);
    dstOut->d_lens = static_cast<uint32_t *>(dLens);
    dstOut->d_dict_codes = finalCodes;
    dstOut->d_valid_bits = finalValid;
    dstOut->d_dict_valid_bits = static_cast<const uint64_t *>(dDictValid);
    dstOut->dict_cardinality = newD;
    dstOut->dict_is_canonical = canonicalize ? 1u : 0u;
    if (ownsCodesOut) *ownsCodesOut = needNewCodes ? 1u : 0u;
    return TENZZA_EXPR_OK;
}
} // namespace

int32_t tenzza_expr_eval_transient_dict_string(
    const TenzzaColumnView *srcCol,
    const TenzzaTransientDictOpDesc *ops,
    uint32_t numOps,
    uint8_t canonicalize,
    TenzzaColumnView *dstOut,
    uint8_t *ownsCodesOut,
    int32_t device) try {
    if (device || !srcCol || !ops || !numOps || numOps > 8u || !dstOut) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    if (srcCol->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_UNSUPPORTED;
    TenzzaColumnView resolved = *srcCol;
    std::shared_ptr<const m8::VarcharEntry> pin;
    uint64_t baseTableRows = srcCol->row_count;
    if ((srcCol->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || srcCol->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF)) {
        pin = m8::pinVarchar(*srcCol);
        if (!pin || !pin->isDict) return TENZZA_EXPR_ERR_UNSUPPORTED;
        m8::fillVarcharView(*pin, resolved);
        baseTableRows = pin->totalRows;
        if (srcCol->d_indexed_row_ids) resolved.row_count = srcCol->row_count;
    } else if (srcCol->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (!resolved.d_dict_codes || !resolved.d_offs) return TENZZA_EXPR_ERR_INVALID_ARG;
    uint32_t d = resolved.dict_cardinality;
    if (d > (1u << 20)) return TENZZA_EXPR_ERR_UNSUPPORTED;

    const auto *bytes = static_cast<const uint8_t *>(resolved.d_data);
    bool allAscii = true;
    for (uint64_t i = 0; i < resolved.byte_count; ++i) {
        if (bytes[i] >= 0x80u) { allAscii = false; break; }
    }
    // Check if any op requires UTF-8 non-ASCII fallback
    for (uint32_t o = 0; o < numOps; ++o) {
        if (!allAscii && (ops[o].op_kind == TENZZA_TDICT_OP_LOWER_ASCII ||
                          ops[o].op_kind == TENZZA_TDICT_OP_UPPER_ASCII)) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
    }

    std::vector<std::string> entries(d);
    for (uint32_t i = 0; i < d; ++i) {
        uint32_t s = resolved.d_offs[i];
        uint32_t len = resolved.d_lens ? resolved.d_lens[i] : (resolved.d_offs[i + 1u] - s);
        if (len) entries[i].assign(reinterpret_cast<const char *>(bytes + s), len);
    }

    for (uint32_t o = 0; o < numOps; ++o) {
        const auto &op = ops[o];
        switch (op.op_kind) {
            case TENZZA_TDICT_OP_IDENTITY:
                break;
            case TENZZA_TDICT_OP_LOWER_ASCII:
                for (auto &s : entries)
                    for (char &ch : s) if (ch >= 'A' && ch <= 'Z') ch = char(ch + 32);
                break;
            case TENZZA_TDICT_OP_UPPER_ASCII:
                for (auto &s : entries)
                    for (char &ch : s) if (ch >= 'a' && ch <= 'z') ch = char(ch - 32);
                break;
            case TENZZA_TDICT_OP_TRIM_WS:
            case TENZZA_TDICT_OP_LTRIM_WS:
            case TENZZA_TDICT_OP_RTRIM_WS: {
                const bool trimL = (op.op_kind != TENZZA_TDICT_OP_RTRIM_WS);
                const bool trimR = (op.op_kind != TENZZA_TDICT_OP_LTRIM_WS);
                for (auto &s : entries) {
                    uint32_t relOff = 0u, outLen = uint32_t(s.size());
                    tenzza::common::text::utf8_case::ComputeTrimWsSpan(
                        reinterpret_cast<const uint8_t *>(s.data()), uint32_t(s.size()),
                        trimL, trimR, relOff, outLen);
                    if (relOff != 0u || outLen != s.size()) s = s.substr(relOff, outLen);
                }
                break;
            }
            case TENZZA_TDICT_OP_SUBSTRING_UTF8:
            case TENZZA_TDICT_OP_SUBSTRING_ASCII: {
                // Delegate exact UTF-8/ASCII DuckDB substring semantics to tenzza_string_eval_flat on D entries!
                std::vector<uint8_t> tmpB;
                std::vector<uint32_t> tmpO(d + 1u, 0u), tmpL(d, 0u);
                for (uint32_t i = 0; i < d; ++i) {
                    tmpO[i] = uint32_t(tmpB.size());
                    tmpL[i] = uint32_t(entries[i].size());
                    tmpB.insert(tmpB.end(), entries[i].begin(), entries[i].end());
                }
                tmpO[d] = uint32_t(tmpB.size());
                void *inD = nullptr, *inO = nullptr, *inL = nullptr;
                void *outD = nullptr, *outO = nullptr, *outL = nullptr;
                size_t capB = std::max<size_t>(16u, tmpB.size());
                if (tenzza_device_alloc(capB, &inD, device) || tenzza_device_alloc((size_t(d) + 1u) * 4u, &inO, device) ||
                    tenzza_device_alloc(std::max<size_t>(1u, d) * 4u, &inL, device) ||
                    tenzza_device_alloc(capB, &outD, device) || tenzza_device_alloc((size_t(d) + 1u) * 4u, &outO, device) ||
                    tenzza_device_alloc(std::max<size_t>(1u, d) * 4u, &outL, device)) {
                    for (void *p : {inD, inO, inL, outD, outO, outL}) if (p) tenzza_device_free(p, device);
                    return TENZZA_EXPR_ERR_DEVICE_ALLOC;
                }
                if (!tmpB.empty()) std::memcpy(inD, tmpB.data(), tmpB.size());
                std::memcpy(inO, tmpO.data(), (size_t(d) + 1u) * 4u);
                if (d) std::memcpy(inL, tmpL.data(), size_t(d) * 4u);
                TenzzaColumnView sv{}, dv{};
                sv.dtype = dv.dtype = TENZZA_DTYPE_VARCHAR;
                sv.row_count = dv.row_count = d;
                sv.byte_count = tmpB.size();
                dv.byte_count = capB;
                sv.d_data = inD; sv.d_offs = static_cast<uint32_t *>(inO); sv.d_lens = static_cast<uint32_t *>(inL);
                dv.d_data = outD; dv.d_offs = static_cast<uint32_t *>(outO); dv.d_lens = static_cast<uint32_t *>(outL);
                TenzzaStringSliceDesc sl{};
                sl.start_pos = op.param0;
                sl.slice_len = op.param1;
                sl.is_utf8 = (op.op_kind == TENZZA_TDICT_OP_SUBSTRING_UTF8) ? 1u : 0u;
                int32_t rc = tenzza_string_eval_flat(&sv, TENZZA_STR_OP_SUBSTRING_UTF8, nullptr, &sl, &dv, device);
                if (!rc && m8::hasPendingWork() && !m8::flush()) rc = TENZZA_STRING_ERR_KERNEL_LAUNCH;
                if (!rc) {
                    const auto *ob = static_cast<const char *>(outD);
                    const auto *oo = static_cast<const uint32_t *>(outO);
                    const auto *ol = static_cast<const uint32_t *>(outL);
                    for (uint32_t i = 0; i < d; ++i) entries[i].assign(ob + oo[i], ol[i]);
                }
                for (void *p : {inD, inO, inL, outD, outO, outL}) if (p) tenzza_device_free(p, device);
                if (rc) return TENZZA_EXPR_ERR_UNSUPPORTED;
                break;
            }
            default:
                return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
    }

    const bool canBorrow = (srcCol->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                            !srcCol->d_indexed_row_ids);
    return buildCanonicalDict(entries, resolved.d_dict_valid_bits, resolved.d_dict_codes, resolved.row_count,
                              resolved.d_valid_bits, resolved.has_nulls != 0, canBorrow,
                              srcCol->d_indexed_row_ids, baseTableRows, srcCol->indexed_allow_null_sentinel,
                              canonicalize, dstOut, ownsCodesOut, device);
} catch (...) { return TENZZA_EXPR_ERR_DEVICE_ALLOC; }

int32_t tenzza_dict_canonicalize(
    const TenzzaColumnView *srcDict,
    TenzzaColumnView *dstCanonOut,
    int32_t device) {
    if (device || !srcDict || !dstCanonOut) return TENZZA_EXPR_ERR_INVALID_ARG;
    TenzzaTransientDictOpDesc idOp{TENZZA_TDICT_OP_IDENTITY, 0, 0, 0};
    uint8_t owns = 0;
    return tenzza_expr_eval_transient_dict_string(srcDict, &idOp, 1u, 1u, dstCanonOut, &owns, device);
}

int32_t tenzza_dict_materialize_flat(
    const TenzzaColumnView *srcDict,
    TenzzaColumnView *dstFlatOut,
    int32_t device) {
    if (device || !srcDict || !dstFlatOut) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (srcDict->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
        srcDict->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_REF &&
        srcDict->storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    const uint64_t rows = srcDict->row_count;
    const bool callerProvided = (dstFlatOut->d_offs != nullptr);
    if (!callerProvided) {
        *dstFlatOut = {};
        dstFlatOut->dtype = TENZZA_DTYPE_VARCHAR;
        dstFlatOut->storage_kind = TENZZA_STORAGE_FLAT;
        dstFlatOut->row_count = rows;
        if (rows == 0ull) return TENZZA_EXPR_OK;

        // Compute exact flat output byte capacity on UMA (pinned dict view)
        TenzzaColumnView resolved = *srcDict;
        std::shared_ptr<const m8::VarcharEntry> pin;
        if (srcDict->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            srcDict->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            pin = m8::pinVarchar(*srcDict);
            if (!pin) return TENZZA_EXPR_ERR_INVALID_ARG;
            m8::fillVarcharView(*pin, resolved);
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        uint64_t totalBytes = 0ull;
        const bool isDict = (resolved.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                             resolved.d_dict_codes != nullptr);
        const uint32_t *lens = resolved.d_lens;
        const uint32_t *offs = resolved.d_offs;
        const uint64_t *vbits = resolved.d_valid_bits;
        const uint64_t *dvbits = resolved.d_dict_valid_bits;
        const uint32_t card = resolved.dict_cardinality;
        for (uint64_t r = 0; r < rows; ++r) {
            uint64_t idx = srcDict->d_indexed_row_ids ? uint64_t(uint32_t(srcDict->d_indexed_row_ids[r])) : r;
            if (idx >= resolved.row_count) continue;
            if (vbits && !((vbits[idx >> 6u] >> (idx & 63u)) & 1ull)) continue;
            if (isDict) {
                uint32_t c = resolved.d_dict_codes[idx];
                if (c == 0xFFFFFFFFu || c >= card) continue;
                if (dvbits && !((dvbits[c >> 6u] >> (c & 63u)) & 1ull)) continue;
                totalBytes += lens ? lens[c] : (offs ? (offs[c + 1u] - offs[c]) : 0u);
            } else {
                totalBytes += lens ? lens[idx] : (offs ? (offs[idx + 1u] - offs[idx]) : 0u);
            }
        }
        if (totalBytes > UINT32_MAX) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        void *pData = nullptr, *pOffs = nullptr, *pLens = nullptr, *pValid = nullptr;
        const size_t validBytes = size_t((rows + 63ull) / 64ull) * 8u;
        if (tenzza_device_alloc(std::max<size_t>(16u, size_t(totalBytes)), &pData, device) ||
            tenzza_device_alloc(size_t(rows + 1ull) * 4u, &pOffs, device) ||
            tenzza_device_alloc(size_t(rows) * 4u, &pLens, device) ||
            tenzza_device_alloc(validBytes, &pValid, device)) {
            if (pData) tenzza_device_free(pData, device);
            if (pOffs) tenzza_device_free(pOffs, device);
            if (pLens) tenzza_device_free(pLens, device);
            if (pValid) tenzza_device_free(pValid, device);
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        dstFlatOut->d_data = pData;
        dstFlatOut->d_offs = static_cast<uint32_t *>(pOffs);
        dstFlatOut->d_lens = static_cast<uint32_t *>(pLens);
        dstFlatOut->d_valid_bits = static_cast<uint64_t *>(pValid);
        dstFlatOut->byte_count = std::max<size_t>(16u, size_t(totalBytes));
        int32_t rc = tenzza_prim_gather(srcDict, nullptr, rows, 0, dstFlatOut, device);
        if (rc) {
            tenzza_device_free(pData, device);
            tenzza_device_free(pOffs, device);
            tenzza_device_free(pLens, device);
            tenzza_device_free(pValid, device);
            *dstFlatOut = {};
            if (rc == TENZZA_PRIM_ERR_INVALID_ARG) return TENZZA_EXPR_ERR_INVALID_ARG;
            if (rc == TENZZA_PRIM_ERR_OVERFLOW) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
            if (rc == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        return TENZZA_EXPR_OK;
    }
    int32_t rc = tenzza_prim_gather(srcDict, nullptr, rows, 0, dstFlatOut, device);
    if (rc == TENZZA_PRIM_ERR_INVALID_ARG) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (rc == TENZZA_PRIM_ERR_OVERFLOW) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    if (rc == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
    return rc ? TENZZA_EXPR_ERR_KERNEL_LAUNCH : TENZZA_EXPR_OK;
}
int32_t tenzza_expr_eval_json(
    const TenzzaColumnView *src_json_col,
    const TenzzaJsonEvalSpec *spec,
    TenzzaColumnView *dst_out,
    int32_t device_id) {
    return m8::evalJson(src_json_col, spec, dst_out, device_id);
}
int32_t tenzza_expr_eval_tzdb_zone(
    const TenzzaColumnView *src_ts_col,
    const TenzzaTzdbEvalSpec *spec,
    TenzzaColumnView *dst_out,
    int32_t device_id) {
    if (!src_ts_col || !spec || !dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    try {
        const uint64_t rows = src_ts_col->row_count;
        const bool format = (spec->op_kind == TENZZA_TZ_STRFTIME);
        if (src_ts_col->storage_kind != TENZZA_STORAGE_FLAT ||
            dst_out->storage_kind != TENZZA_STORAGE_FLAT ||
            src_ts_col->d_indexed_row_ids != nullptr ||
            dst_out->d_indexed_row_ids != nullptr ||
            src_ts_col->dtype != TENZZA_DTYPE_I64 ||
            spec->op_kind < TENZZA_TZ_TO_LOCAL_TS ||
            spec->op_kind > TENZZA_TZ_STRFTIME) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
        if ((spec->op_kind == TENZZA_TZ_DATE_TRUNC || spec->op_kind == TENZZA_TZ_EXTRACT) &&
            (spec->date_part < TENZZA_TZ_PART_SECOND ||
             spec->date_part >
                 (spec->op_kind == TENZZA_TZ_DATE_TRUNC ? TENZZA_TZ_PART_YEAR
                                                        : TENZZA_TZ_PART_DOY))) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
        if (device_id != 0 || !spec->h_tz_name || !spec->tz_name_len ||
            (format && !spec->h_fmt_utf8) ||
            dst_out->dtype != (format ? TENZZA_DTYPE_VARCHAR : TENZZA_DTYPE_I64) ||
            (dst_out->row_count && dst_out->row_count != rows) ||
            (rows && (!src_ts_col->d_data || (format ? !dst_out->d_offs : !dst_out->d_data) ||
                      (src_ts_col->has_nulls &&
                       (!src_ts_col->d_valid_bits || !dst_out->d_valid_bits))))) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        if (format) {
            for (uint32_t i = 0u; i + 1u < spec->fmt_len; ++i) {
                if (spec->h_fmt_utf8[i] == '%' &&
                    (spec->h_fmt_utf8[i + 1u] == 'z' || spec->h_fmt_utf8[i + 1u] == 'Z')) {
                    return TENZZA_EXPR_ERR_UNSUPPORTED;
                }
            }
        }
        if (rows >= SIZE_MAX / sizeof(int64_t)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

        struct CachedHostZone {
            std::vector<tenzza::common::tzdb::Transition> owned;
            const tenzza::common::tzdb::Transition *entries = nullptr;
            uint32_t count = 0u;
            int32_t initial = 0;
            tenzza::common::tzdb::PosixTz posix{};
            uint8_t proleptic = 0u;
        };
        static std::mutex g_tz_cache_mu;
        static std::unordered_map<std::string, std::unique_ptr<CachedHostZone>> g_tz_cache;

        tenzza::common::tzdb::ZoneView view{};
        const std::string key(spec->h_tz_name, spec->tz_name_len);
        bool found = false;
        {
            std::lock_guard<std::mutex> guard(g_tz_cache_mu);
            auto it = g_tz_cache.find(key);
            if (it != g_tz_cache.end()) {
                const CachedHostZone &z = *it->second;
                view = tenzza::common::tzdb::ZoneView{
                    z.entries, z.count, z.initial, z.posix, z.proleptic};
                found = true;
            }
        }
        if (!found) {
            tenzza::common::tzdb::ParsedHostZone parsed{};
            if (!tenzza::common::tzdb::ResolveZoneHost(
                    std::string_view(spec->h_tz_name, spec->tz_name_len), parsed)) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            std::lock_guard<std::mutex> guard(g_tz_cache_mu);
            auto it = g_tz_cache.find(key);
            if (it != g_tz_cache.end()) {
                const CachedHostZone &z = *it->second;
                view = tenzza::common::tzdb::ZoneView{
                    z.entries, z.count, z.initial, z.posix, z.proleptic};
            } else {
                auto entry = std::make_unique<CachedHostZone>();
                entry->initial = parsed.initial;
                entry->posix = parsed.posix;
                entry->proleptic = parsed.proleptic ? 1u : 0u;
                if (parsed.builtin_zone != nullptr) {
                    if (parsed.builtin_zone->count > 1u) {
                        entry->entries = tenzza::common::tzdb::kTransitions +
                                         parsed.builtin_zone->begin;
                        entry->count = parsed.builtin_zone->count;
                    }
                } else if (!parsed.transitions.empty()) {
                    entry->owned = std::move(parsed.transitions);
                    entry->entries = entry->owned.data();
                    entry->count = static_cast<uint32_t>(entry->owned.size());
                }
                view = tenzza::common::tzdb::ZoneView{
                    entry->entries, entry->count, entry->initial, entry->posix, entry->proleptic};
                g_tz_cache.emplace(key, std::move(entry));
            }
        }

        if (rows == 0u) {
            if (format) {
                return tenzza_expr_eval_strftime(
                    src_ts_col, spec->h_fmt_utf8, spec->fmt_len, dst_out, device_id);
            }
            dst_out->row_count = 0u;
            dst_out->has_nulls = 0u;
            return TENZZA_EXPR_OK;
        }

        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        struct ScopedDevMem {
            void *ptr = nullptr;
            ~ScopedDevMem() { if (ptr) tenzza_device_free(ptr, 0); }
        } scratch;
        int64_t *output = nullptr;
        if (format) {
            if (tenzza_device_alloc(rows * sizeof(int64_t), &scratch.ptr, 0) != 0 ||
                !scratch.ptr) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            output = static_cast<int64_t *>(scratch.ptr);
        } else {
            output = static_cast<int64_t *>(dst_out->d_data);
        }

        const auto *input = static_cast<const int64_t *>(src_ts_col->d_data);
        const uint64_t *valid = src_ts_col->d_valid_bits;
        for (uint64_t r = 0u; r < rows; ++r) {
            if (valid && ((valid[r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL) {
                output[r] = 0;
                continue;
            }
            int64_t result = 0;
            if (!tenzza::common::tzdb::Evaluate(view, spec->op_kind, spec->date_part, input[r], result)) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            output[r] = result;
        }

        if (format) {
            TenzzaColumnView local = *src_ts_col;
            local.d_data = output;
            return tenzza_expr_eval_strftime(
                &local, spec->h_fmt_utf8, spec->fmt_len, dst_out, device_id);
        }

        if (dst_out->d_valid_bits && dst_out->d_valid_bits != src_ts_col->d_valid_bits) {
            const size_t mask_bytes = static_cast<size_t>((rows + 63u) / 64u) * sizeof(uint64_t);
            if (src_ts_col->d_valid_bits) {
                std::memcpy(dst_out->d_valid_bits, src_ts_col->d_valid_bits, mask_bytes);
            } else {
                std::memset(dst_out->d_valid_bits, 0xff, mask_bytes);
            }
        }
        dst_out->row_count = rows;
        dst_out->has_nulls = src_ts_col->has_nulls;
        return TENZZA_EXPR_OK;
    } catch (...) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
}
int32_t tenzza_vector_distance_eval(
    const TenzzaColumnView *left,
    const TenzzaColumnView *right,
    const TenzzaVectorSearchSpec *spec,
    TenzzaColumnView *output,
    int32_t device) {
    return m8::vectorDistanceEval(left, right, spec, output, device);
}
int32_t tenzza_vector_topk_eval(
    const TenzzaColumnView *column,
    const TenzzaVectorSearchSpec *spec,
    uint32_t *ids,
    float *scores,
    uint64_t *count,
    int32_t device) {
    return m8::vectorTopkEval(column, spec, ids, scores, count, device);
}
int32_t tenzza_vector_ivfpq_build(
    const TenzzaColumnView *column,
    const TenzzaIvfPqParams *params,
    TenzzaIvfPqHandle *output,
    int32_t device) {
    return m8::vectorIvfPqBuild(column, params, output, device);
}
int32_t tenzza_vector_ivfpq_search(
    TenzzaIvfPqHandle handle,
    const TenzzaVectorSearchSpec *spec,
    uint32_t probes,
    uint32_t *ids,
    float *scores,
    uint64_t *count,
    int32_t device) {
    return m8::vectorIvfPqSearch(handle, spec, probes, ids, scores, count, device);
}
void tenzza_vector_ivfpq_destroy(
    TenzzaIvfPqHandle handle) {
    m8::vectorIvfPqDestroy(handle);
}
int32_t tenzza_agg_res_fixed_count_topn(
    uint64_t,
    uint64_t,
    uint32_t,
    int32_t,
    int64_t,
    uint32_t,
    TenzzaFixedCountRow *,
    uint32_t *) { return TENZZA_ERR_UNSUPPORTED; }
int32_t tenzza_agg_res_distinct_i64(
    uint64_t,
    uint64_t,
    uint32_t,
    uint64_t *) { return TENZZA_ERR_UNSUPPORTED; }
// Tier-1 STRING_AGG / LIST_AGG / MULTI_QUANTILE / MODE implemented in metal_agg_nested.mm
