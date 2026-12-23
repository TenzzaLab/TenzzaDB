#include "expr/tzdb_zone.hpp"
#include "runtime/device_context.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tenzza::expr::tzdb {
namespace {

inline bool IsDigit(char c) { return c >= '0' && c <= '9'; }

inline bool IsAlpha(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline char ToLowerAscii(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool EqualsIgnoreCase(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ToLowerAscii(a[i]) != ToLowerAscii(b[i])) return false;
    }
    return true;
}

inline uint32_t ReadBeU32(const uint8_t *p) {
    return (static_cast<uint32_t>(p[0]) << 24u) | (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) | static_cast<uint32_t>(p[3]);
}

inline int32_t ReadBeI32(const uint8_t *p) {
    return static_cast<int32_t>(ReadBeU32(p));
}

inline int64_t ReadBeI64(const uint8_t *p) {
    const uint64_t hi = static_cast<uint64_t>(ReadBeU32(p));
    const uint64_t lo = static_cast<uint64_t>(ReadBeU32(p + 4));
    return static_cast<int64_t>((hi << 32u) | lo);
}

bool ParseUIntRange(std::string_view s, size_t &pos, int max_digits, int32_t min_v, int32_t max_v,
                    int32_t &out) {
    const size_t start = pos;
    int32_t val = 0;
    int digits = 0;
    while (pos < s.size() && IsDigit(s[pos]) && digits < max_digits) {
        val = val * 10 + (s[pos] - '0');
        ++pos;
        ++digits;
    }
    if (pos == start || val < min_v || val > max_v) return false;
    out = val;
    return true;
}

// Parses a signed POSIX time duration `[+|-]hh[:mm[:ss]]` into signed seconds.
bool ParsePosixDuration(std::string_view s, size_t &pos, int32_t max_hours, int32_t &sec_out) {
    if (pos >= s.size()) return false;
    int32_t sign = 1;
    if (s[pos] == '+') {
        ++pos;
    } else if (s[pos] == '-') {
        sign = -1;
        ++pos;
    }
    int32_t hh = 0, mm = 0, ss = 0;
    if (!ParseUIntRange(s, pos, 3, 0, max_hours, hh)) return false;
    if (pos < s.size() && s[pos] == ':') {
        ++pos;
        if (!ParseUIntRange(s, pos, 2, 0, 59, mm)) return false;
        if (pos < s.size() && s[pos] == ':') {
            ++pos;
            if (!ParseUIntRange(s, pos, 2, 0, 59, ss)) return false;
        }
    }
    sec_out = sign * (hh * 3600 + mm * 60 + ss);
    return true;
}

bool SkipPosixTzName(std::string_view s, size_t &pos) {
    if (pos >= s.size()) return false;
    if (s[pos] == '<') {
        ++pos;
        const size_t start = pos;
        while (pos < s.size() && s[pos] != '>') ++pos;
        if (pos >= s.size() || pos == start) return false;
        ++pos; // consume '>'
        return true;
    }
    const size_t start = pos;
    while (pos < s.size() && IsAlpha(s[pos])) ++pos;
    return pos > start;
}

bool ParsePosixRule(std::string_view s, size_t &pos, PosixDateRule &rule_out) {
    rule_out = PosixDateRule{};
    if (pos >= s.size()) return false;
    if (s[pos] == 'M') {
        ++pos;
        int32_t m = 0, w = 0, d = 0;
        if (!ParseUIntRange(s, pos, 2, 1, 12, m)) return false;
        if (pos >= s.size() || s[pos] != '.') return false;
        ++pos;
        if (!ParseUIntRange(s, pos, 1, 1, 5, w)) return false;
        if (pos >= s.size() || s[pos] != '.') return false;
        ++pos;
        if (!ParseUIntRange(s, pos, 1, 0, 6, d)) return false;
        rule_out.kind = 1u;
        rule_out.month = static_cast<uint8_t>(m);
        rule_out.week = static_cast<uint8_t>(w);
        rule_out.dow = static_cast<uint8_t>(d);
    } else if (s[pos] == 'J') {
        ++pos;
        int32_t j = 0;
        if (!ParseUIntRange(s, pos, 3, 1, 365, j)) return false;
        rule_out.kind = 2u;
        rule_out.julian = static_cast<int16_t>(j);
    } else if (IsDigit(s[pos])) {
        int32_t n = 0;
        if (!ParseUIntRange(s, pos, 3, 0, 365, n)) return false;
        rule_out.kind = 3u;
        rule_out.julian = static_cast<int16_t>(n);
    } else {
        return false;
    }
    rule_out.time_sec = 7200; // default 02:00:00
    if (pos < s.size() && s[pos] == '/') {
        ++pos;
        int32_t tsec = 0;
        if (!ParsePosixDuration(s, pos, 167, tsec)) return false;
        rule_out.time_sec = tsec;
    }
    return true;
}

// Parses RFC 8536 Section 3.3.1 POSIX TZ string (e.g. "EST5EDT,M3.2.0,M11.1.0", "MST7").
bool ParsePosixTzString(std::string_view s, PosixTz &out) {
    out = PosixTz{};
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
        s.remove_suffix(1);
    }
    while (!s.empty() && (s.front() == '\n' || s.front() == '\r' || s.front() == ' ')) {
        s.remove_prefix(1);
    }
    if (s.empty()) return false;
    size_t pos = 0;
    if (!SkipPosixTzName(s, pos)) return false;
    int32_t std_west = 0;
    if (!ParsePosixDuration(s, pos, 24, std_west)) return false;
    out.std_offset = -std_west;
    out.dst_offset = out.std_offset;
    out.valid = 1u;
    if (pos == s.size()) {
        out.has_dst = 0u;
        return true;
    }
    if (!SkipPosixTzName(s, pos)) return false;
    if (pos < s.size() && s[pos] != ',') {
        int32_t dst_west = 0;
        if (!ParsePosixDuration(s, pos, 24, dst_west)) return false;
        out.dst_offset = -dst_west;
    } else {
        out.dst_offset = out.std_offset + 3600;
    }
    if (pos == s.size()) {
        // DST abbreviation with no rule dates is non-standard; keep fixed std.
        out.has_dst = 0u;
        return true;
    }
    if (s[pos] != ',') return false;
    ++pos;
    if (!ParsePosixRule(s, pos, out.start)) return false;
    if (pos >= s.size() || s[pos] != ',') return false;
    ++pos;
    if (!ParsePosixRule(s, pos, out.end)) return false;
    if (pos != s.size()) return false;
    out.has_dst = 1u;
    return true;
}

bool TryParseFixedOffsetSec(std::string_view name, int32_t &offset_sec_out) {
    if (name.size() < 2u || (name[0] != '+' && name[0] != '-')) return false;
    const int32_t sign = (name[0] == '-') ? -1 : 1;
    size_t pos = 1u;
    int32_t hh = 0, mm = 0, ss = 0;
    if (!ParseUIntRange(name, pos, 2, 0, 23, hh)) return false;
    if (pos < name.size()) {
        if (name[pos] != ':') return false;
        ++pos;
        if (pos + 2u > name.size() || !IsDigit(name[pos]) || !IsDigit(name[pos + 1u])) return false;
        mm = 10 * (name[pos] - '0') + (name[pos + 1u] - '0');
        if (mm > 59) return false;
        pos += 2u;
        if (pos < name.size()) {
            if (name[pos] != ':') return false;
            ++pos;
            if (pos + 2u > name.size() || !IsDigit(name[pos]) || !IsDigit(name[pos + 1u])) return false;
            ss = 10 * (name[pos] - '0') + (name[pos + 1u] - '0');
            if (ss > 59) return false;
            pos += 2u;
        }
    }
    if (pos != name.size()) return false;
    offset_sec_out = sign * (hh * 3600 + mm * 60 + ss);
    return true;
}

bool TryParseEtcGmtOffsetSec(std::string_view name, int32_t &offset_sec_out) {
    if (EqualsIgnoreCase(name, "UTC") || EqualsIgnoreCase(name, "Etc/UTC") ||
        EqualsIgnoreCase(name, "GMT") || EqualsIgnoreCase(name, "Etc/GMT") ||
        EqualsIgnoreCase(name, "Etc/GMT0") || EqualsIgnoreCase(name, "Etc/GMT+0") ||
        EqualsIgnoreCase(name, "Etc/GMT-0") || EqualsIgnoreCase(name, "UCT") ||
        EqualsIgnoreCase(name, "Universal") || EqualsIgnoreCase(name, "Z")) {
        offset_sec_out = 0;
        return true;
    }
    constexpr std::string_view kPrefix = "Etc/GMT";
    if (name.size() <= kPrefix.size() + 1u || name.substr(0, kPrefix.size()) != kPrefix) {
        return false;
    }
    const char sign_ch = name[kPrefix.size()];
    if (sign_ch != '+' && sign_ch != '-') return false;
    size_t pos = kPrefix.size() + 1u;
    int32_t hours = 0;
    const int32_t max_h = (sign_ch == '+') ? 12 : 14;
    if (!ParseUIntRange(name, pos, 2, 0, max_h, hours) || pos != name.size()) return false;
    // POSIX sign inversion: Etc/GMT+5 is UTC-5 (-18000s), Etc/GMT-8 is UTC+8 (+28800s).
    offset_sec_out = (sign_ch == '+' ? -hours : hours) * 3600;
    return true;
}

bool IsSafeZonePath(std::string_view name) {
    if (name.empty() || name.size() > 128u || name.front() == '/' || name.back() == '/') {
        return false;
    }
    for (size_t i = 0; i < name.size(); ++i) {
        const char c = name[i];
        const bool ok = IsAlpha(c) || IsDigit(c) || c == '_' || c == '/' || c == '+' || c == '-' ||
                        c == '.';
        if (!ok) return false;
        if (c == '.' && i + 1u < name.size() && name[i + 1u] == '.') return false;
    }
    return true;
}

struct ParsedHostZone {
    std::vector<Transition> transitions;
    int32_t initial = 0;
    PosixTz posix{};
    bool proleptic = false;
    const Zone *builtin_zone = nullptr;
};

bool ParseTzifBytes(const std::vector<uint8_t> &buf, ParsedHostZone &out) {
    out = ParsedHostZone{};
    if (buf.size() < 44u || std::memcmp(buf.data(), "TZif", 4) != 0) return false;
    const uint8_t ver = buf[4];
    const bool is_v2 = (ver == '2' || ver == '3' || ver == '4');
    size_t pos = 0;

    auto read_header = [&](size_t off, uint32_t &isut, uint32_t &isstd, uint32_t &leap,
                           uint32_t &tcnt, uint32_t &typcnt, uint32_t &ccnt) -> bool {
        if (off + 44u > buf.size() || std::memcmp(buf.data() + off, "TZif", 4) != 0) return false;
        isut = ReadBeU32(buf.data() + off + 20);
        isstd = ReadBeU32(buf.data() + off + 24);
        leap = ReadBeU32(buf.data() + off + 28);
        tcnt = ReadBeU32(buf.data() + off + 32);
        typcnt = ReadBeU32(buf.data() + off + 36);
        ccnt = ReadBeU32(buf.data() + off + 40);
        return typcnt > 0u && typcnt <= 4096u && tcnt <= 65536u && leap <= 4096u &&
               ccnt <= 65536u && isstd <= 4096u && isut <= 4096u;
    };

    uint32_t isut = 0, isstd = 0, leap = 0, tcnt = 0, typcnt = 0, ccnt = 0;
    if (!read_header(0u, isut, isstd, leap, tcnt, typcnt, ccnt)) return false;

    if (is_v2) {
        const size_t v1_bytes = 44u + static_cast<size_t>(tcnt) * 5u +
                                static_cast<size_t>(typcnt) * 6u + static_cast<size_t>(ccnt) +
                                static_cast<size_t>(leap) * 8u + static_cast<size_t>(isstd) +
                                static_cast<size_t>(isut);
        if (!read_header(v1_bytes, isut, isstd, leap, tcnt, typcnt, ccnt)) return false;
        pos = v1_bytes + 44u;
    } else {
        pos = 44u;
    }

    const size_t time_stride = is_v2 ? 8u : 4u;
    const size_t leap_stride = is_v2 ? 12u : 8u;
    const size_t data_bytes = static_cast<size_t>(tcnt) * (time_stride + 1u) +
                              static_cast<size_t>(typcnt) * 6u + static_cast<size_t>(ccnt) +
                              static_cast<size_t>(leap) * leap_stride +
                              static_cast<size_t>(isstd) + static_cast<size_t>(isut);
    if (pos + data_bytes > buf.size()) return false;

    const size_t times_off = pos;
    const size_t idxs_off = times_off + static_cast<size_t>(tcnt) * time_stride;
    const size_t types_off = idxs_off + static_cast<size_t>(tcnt);
    const size_t footer_off = pos + data_bytes;

    std::vector<int32_t> utoffs(typcnt);
    for (uint32_t i = 0; i < typcnt; ++i) {
        utoffs[i] = ReadBeI32(buf.data() + types_off + static_cast<size_t>(i) * 6u);
    }

    out.initial = utoffs[0];
    out.transitions.reserve(tcnt);
    for (uint32_t i = 0; i < tcnt; ++i) {
        const uint8_t ti = buf[idxs_off + i];
        if (ti >= typcnt) return false;
        const int64_t utc = is_v2
                                ? ReadBeI64(buf.data() + times_off + static_cast<size_t>(i) * 8u)
                                : static_cast<int64_t>(ReadBeI32(buf.data() + times_off +
                                                                 static_cast<size_t>(i) * 4u));
        const int32_t off = utoffs[ti];
        if (utc < INT64_MIN + 86400LL) {
            out.initial = off;
            continue;
        }
        out.transitions.push_back(Transition{utc, off});
    }

    if (is_v2 && footer_off < buf.size()) {
        std::string_view footer(reinterpret_cast<const char *>(buf.data() + footer_off),
                                buf.size() - footer_off);
        PosixTz parsed_posix{};
        if (ParsePosixTzString(footer, parsed_posix)) {
            out.posix = parsed_posix;
            if (out.transitions.empty() && !out.posix.has_dst) {
                out.initial = out.posix.std_offset;
            }
        }
    }
    out.proleptic = true;
    return true;
}

bool TryLoadZoneFromTzif(std::string_view name, ParsedHostZone &out) {
    if (!IsSafeZonePath(name)) return false;
    const char *env_tzdir = std::getenv("TZDIR");
    std::string dirs[2];
    size_t num_dirs = 0;
    if (env_tzdir && env_tzdir[0] != '\0') dirs[num_dirs++] = env_tzdir;
    dirs[num_dirs++] = "/usr/share/zoneinfo";

    for (size_t d = 0; d < num_dirs; ++d) {
        std::string path = dirs[d];
        if (!path.empty() && path.back() != '/') path.push_back('/');
        path.append(name.data(), name.size());
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file.is_open()) continue;
        const std::streamoff sz = file.tellg();
        if (sz < 44 || sz > 4 * 1024 * 1024) continue;
        file.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        if (!file.read(reinterpret_cast<char *>(bytes.data()), sz)) continue;
        if (ParseTzifBytes(bytes, out)) return true;
    }
    return false;
}

bool ResolveZoneHost(std::string_view name, ParsedHostZone &out) {
    out = ParsedHostZone{};
    int32_t fixed_sec = 0;
    if (TryParseFixedOffsetSec(name, fixed_sec) || TryParseEtcGmtOffsetSec(name, fixed_sec)) {
        out.initial = fixed_sec;
        out.proleptic = true;
        return true;
    }
    if (TryLoadZoneFromTzif(name, out)) {
        return true;
    }
    for (const Zone &candidate : kZones) {
        if (name == candidate.name) {
            out.initial = candidate.initial;
            out.builtin_zone = &candidate;
            out.proleptic = (candidate.count <= 1u);
            return true;
        }
    }
    return false;
}

struct CachedDeviceZone {
    Transition *d_entries = nullptr;
    uint32_t count = 0;
    int32_t initial = 0;
    PosixTz posix{};
    uint8_t proleptic = 0;
};

struct DeviceZoneCache {
    std::mutex mutex;
    Transition *d_builtin_table = nullptr;
    std::unordered_map<std::string, CachedDeviceZone> zones;
};

DeviceZoneCache &CacheFor(const runtime::DeviceContext &context) {
    static std::mutex mutex;
    static std::unordered_map<const runtime::DeviceContext *, DeviceZoneCache> caches;
    std::lock_guard<std::mutex> guard(mutex);
    return caches[&context];
}

bool LookupOrUploadZone(std::string_view name, int32_t device, ZoneView &view_out) {
    DeviceZoneCache &cache = CacheFor(runtime::GetDeviceContext(device));
    const std::string key(name.data(), name.size());
    {
        std::lock_guard<std::mutex> guard(cache.mutex);
        auto it = cache.zones.find(key);
        if (it != cache.zones.end()) {
            const CachedDeviceZone &z = it->second;
            view_out = ZoneView{z.d_entries, z.count, z.initial, z.posix, z.proleptic};
            return true;
        }
    }

    ParsedHostZone parsed{};
    if (!ResolveZoneHost(name, parsed)) {
        return false;
    }

    std::lock_guard<std::mutex> guard(cache.mutex);
    auto it = cache.zones.find(key);
    if (it != cache.zones.end()) {
        const CachedDeviceZone &z = it->second;
        view_out = ZoneView{z.d_entries, z.count, z.initial, z.posix, z.proleptic};
        return true;
    }

    CachedDeviceZone entry{};
    entry.initial = parsed.initial;
    entry.posix = parsed.posix;
    entry.proleptic = parsed.proleptic ? 1u : 0u;

    if (parsed.builtin_zone != nullptr) {
        if (parsed.builtin_zone->count > 1u) {
            if (!cache.d_builtin_table) {
                Transition *data = nullptr;
                if (hipMalloc(&data, sizeof(kTransitions)) != hipSuccess) {
                    throw TENZZA_EXPR_ERR_DEVICE_ALLOC;
                }
                if (hipMemcpy(data, kTransitions, sizeof(kTransitions), hipMemcpyHostToDevice) !=
                        hipSuccess ||
                    hipStreamSynchronize(nullptr) != hipSuccess) {
                    (void)hipFree(data);
                    throw TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
                cache.d_builtin_table = data;
            }
            entry.d_entries = cache.d_builtin_table + parsed.builtin_zone->begin;
            entry.count = parsed.builtin_zone->count;
        }
    } else if (!parsed.transitions.empty()) {
        const size_t bytes = parsed.transitions.size() * sizeof(Transition);
        Transition *data = nullptr;
        if (hipMalloc(&data, bytes) != hipSuccess) {
            throw TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        if (hipMemcpy(data, parsed.transitions.data(), bytes, hipMemcpyHostToDevice) != hipSuccess ||
            hipStreamSynchronize(nullptr) != hipSuccess) {
            (void)hipFree(data);
            throw TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        entry.d_entries = data;
        entry.count = static_cast<uint32_t>(parsed.transitions.size());
    }

    cache.zones.emplace(key, entry);
    view_out = ZoneView{entry.d_entries, entry.count, entry.initial, entry.posix, entry.proleptic};
    return true;
}

__global__ void ZoneKernel(const int64_t *input, const uint64_t *valid, uint64_t rows,
                           ZoneView zone, int32_t op, int32_t part, int64_t *output,
                           uint32_t *unsupported) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < rows; row += stride) {
        if (valid && ((valid[row / 64] >> (row % 64)) & 1ULL) == 0) {
            output[row] = 0;
            continue;
        }
        int64_t result = 0;
        if (!Evaluate(zone, op, part, input[row], result)) atomicExch(unsupported, 1u);
        output[row] = result;
    }
}

struct DeviceGuard {
    int prev = -1;
    bool active = false;
    bool Set(int32_t device) {
        (void)hipGetDevice(&prev);
        if (hipSetDevice(device) != hipSuccess) return false;
        active = (prev >= 0 && prev != device);
        return true;
    }
    ~DeviceGuard() {
        if (active) (void)hipSetDevice(prev);
    }
};

struct Workspace {
    int64_t *data = nullptr;
    ~Workspace() { if (data) (void)hipFree(data); }
};

int32_t Run(const TenzzaColumnView &src, const TenzzaTzdbEvalSpec &spec,
            TenzzaColumnView &dst, int32_t device) {
    const uint64_t rows = src.row_count;
    const bool format = spec.op_kind == TENZZA_TZ_STRFTIME;
    if (src.storage_kind != TENZZA_STORAGE_FLAT || dst.storage_kind != TENZZA_STORAGE_FLAT ||
        src.d_indexed_row_ids || dst.d_indexed_row_ids || src.dtype != TENZZA_DTYPE_I64 ||
        spec.op_kind < TENZZA_TZ_TO_LOCAL_TS || spec.op_kind > TENZZA_TZ_STRFTIME) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if ((spec.op_kind == TENZZA_TZ_DATE_TRUNC || spec.op_kind == TENZZA_TZ_EXTRACT) &&
        (spec.date_part < TENZZA_TZ_PART_SECOND ||
         spec.date_part > (spec.op_kind == TENZZA_TZ_DATE_TRUNC ? TENZZA_TZ_PART_YEAR : TENZZA_TZ_PART_DOY))) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (!spec.h_tz_name || !spec.tz_name_len || (format && !spec.h_fmt_utf8) ||
        dst.dtype != (format ? TENZZA_DTYPE_VARCHAR : TENZZA_DTYPE_I64) ||
        (dst.row_count && dst.row_count != rows) || device < 0 ||
        (rows && (!src.d_data || (format ? !dst.d_offs : !dst.d_data) ||
                  (src.has_nulls && (!src.d_valid_bits || !dst.d_valid_bits))))) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (format) {
        for (uint32_t i = 0; i + 1 < spec.fmt_len; ++i) {
            if (spec.h_fmt_utf8[i] == '%' &&
                (spec.h_fmt_utf8[i + 1] == 'z' || spec.h_fmt_utf8[i + 1] == 'Z')) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
        }
    }
    if (rows >= SIZE_MAX / sizeof(int64_t)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    DeviceGuard device_guard;
    if (!device_guard.Set(device)) return TENZZA_EXPR_ERR_INVALID_ARG;

    ZoneView view{};
    if (!LookupOrUploadZone({spec.h_tz_name, spec.tz_name_len}, device, view)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (!rows) {
        if (format) return tenzza_expr_eval_strftime(&src, spec.h_fmt_utf8, spec.fmt_len, &dst, device);
        dst.row_count = 0;
        dst.has_nulls = 0;
        return TENZZA_EXPR_OK;
    }

    Workspace scratch;
    const size_t bytes = (format ? rows : 0) * sizeof(int64_t) + sizeof(uint32_t);
    if (hipMalloc(&scratch.data, bytes) != hipSuccess) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    auto *error = reinterpret_cast<uint32_t *>(scratch.data + (format ? rows : 0));
    if (hipMemset(error, 0, sizeof(uint32_t)) != hipSuccess) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    auto *output = format ? scratch.data : static_cast<int64_t *>(dst.d_data);
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(65535, (rows + 255) / 256));
    ZoneKernel<<<blocks, 256>>>(static_cast<const int64_t *>(src.d_data), src.d_valid_bits,
                                rows, view, spec.op_kind, spec.date_part, output, error);
    uint32_t unsupported = 0;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpy(&unsupported, error, sizeof(unsupported), hipMemcpyDeviceToHost) != hipSuccess) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (unsupported) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (format) {
        TenzzaColumnView local = src;
        local.d_data = output;
        return tenzza_expr_eval_strftime(&local, spec.h_fmt_utf8, spec.fmt_len, &dst, device);
    }
    if (dst.d_valid_bits && dst.d_valid_bits != src.d_valid_bits) {
        const size_t mask_bytes = ((rows + 63) / 64) * sizeof(uint64_t);
        if (src.d_valid_bits) {
            if (hipMemcpy(dst.d_valid_bits, src.d_valid_bits, mask_bytes, hipMemcpyDeviceToDevice) != hipSuccess)
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        } else if (hipMemset(dst.d_valid_bits, 0xff, mask_bytes) != hipSuccess) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if (hipStreamSynchronize(nullptr) != hipSuccess) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    dst.row_count = rows;
    dst.has_nulls = src.has_nulls;
    return TENZZA_EXPR_OK;
}

}
}

extern "C" int32_t tenzza_expr_eval_tzdb_zone(const TenzzaColumnView *src_ts_col,
                                               const TenzzaTzdbEvalSpec *spec,
                                               TenzzaColumnView *dst_out, int32_t device_id) {
    if (!src_ts_col || !spec || !dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    try {
        return tenzza::expr::tzdb::Run(*src_ts_col, *spec, *dst_out, device_id);
    } catch (decltype(TENZZA_EXPR_ERR_DEVICE_ALLOC) status) {
        return status;
    } catch (...) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
}
