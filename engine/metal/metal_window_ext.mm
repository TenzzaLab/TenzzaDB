// Indirect window changes are licensed under LicenseRef-MITNAR-1.0.
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_window_avg.hpp"
#include "metal_varchar_store.hpp"
#include "common/hash_and_keys/hash_primitives.hpp"
#include "common/semantics/duckdb_semantics.hpp"
#include "runtime/temporal_average.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_window_api.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <vector>

namespace m8 {

int orderGroups(const TenzzaTableDesc &, const TenzzaTableDesc *, uint32_t, uint32_t,
                const uint32_t *, const uint32_t *, const uint32_t *, void *, void *);

namespace {

using Table = TenzzaTableDesc;
using Spec = TenzzaWindowSpec;
using Column = TenzzaColumnView;
using Ext = TenzzaWindowExtFrameSpec;
using SemI128 = tenzza::common::semantics::SignedI128;

struct WinTemp {
    void *data = nullptr;
    explicit WinTemp(size_t bytes) {
        if (bytes && tenzza_device_alloc(bytes, &data, 0)) data = nullptr;
    }
    WinTemp(const WinTemp &) = delete;
    ~WinTemp() { if (data) tenzza_device_free(data, 0); }
};

inline bool wBit(const uint64_t *bits, uint32_t row) {
    return !bits || (((bits[row >> 6u] >> (row & 63u)) & 1ull) != 0ull);
}

inline uint32_t wWidth(int dt) {
    switch (dt) {
        case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 1u;
        case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
        case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
        case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 8u;
        case TENZZA_DTYPE_I128: return 16u;
        default: return 0u;
    }
}

inline bool wIsIntLike(int dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_I128;
}

inline bool wIsNumeric(int dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F64) || dt == TENZZA_DTYPE_I128;
}

inline bool wIsValidDType(int dt) {
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I128;
}

struct StrSlice {
    const uint8_t *ptr = nullptr;
    uint32_t len = 0u;
    bool valid = false;
};

struct ColReader {
    Column col{};
    bool valid = false;
    bool isVarchar = false;
    bool isDict = false;
    uint32_t width = 0u;
    uint64_t physRows = 0u;
    std::shared_ptr<void> pin;
    std::shared_ptr<const VarcharEntry> vpin;

    bool init(const Column &src, uint64_t rows) {
        col = src;
        if (col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            const int32_t *savedIdx = col.d_indexed_row_ids;
            const uint8_t savedAllow = col.indexed_allow_null_sentinel;
            const uint64_t savedRows = col.row_count;
            pin = pinFixed(col);
            if (!pin) return false;
            physRows = col.row_count;
            col.d_indexed_row_ids = savedIdx;
            col.indexed_allow_null_sentinel = savedAllow;
            col.row_count = savedRows;
        } else if (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            vpin = pinVarchar(col);
            if (!vpin) return false;
            Column mat{};
            fillVarcharView(*vpin, mat);
            physRows = mat.row_count;
            mat.d_indexed_row_ids = col.d_indexed_row_ids;
            mat.indexed_allow_null_sentinel = col.indexed_allow_null_sentinel;
            mat.row_count = col.row_count;
            col = mat;
        }
        isVarchar = (col.dtype == TENZZA_DTYPE_VARCHAR);
        if (isVarchar) {
            isDict = (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT);
            if (!isDict && col.storage_kind != TENZZA_STORAGE_FLAT) return false;
            if (rows > 0u) {
                if (isDict && (!col.d_dict_codes || !col.d_offs)) return false;
                if (!isDict && !col.d_offs) return false;
            }
            valid = true;
            return true;
        }
        if (col.storage_kind != TENZZA_STORAGE_FLAT) return false;
        width = wWidth(col.dtype);
        if (!width || (rows > 0u && !col.d_data) || col.row_count < rows) return false;
        valid = true;
        return true;
    }

    inline bool resolveRow(uint32_t r, uint32_t &srOut) const {
        if (col.d_indexed_row_ids) {
            if (r >= col.row_count) return false;
            int32_t idx = col.d_indexed_row_ids[r];
            if (idx < 0 || ((pin || vpin) && uint64_t(idx) >= physRows)) return false;
            srOut = uint32_t(idx);
            return true;
        }
        srOut = r;
        return true;
    }

    inline bool isNull(uint32_t r) const {
        uint32_t sr = 0u;
        if (!resolveRow(r, sr)) return true;
        if (!wBit(col.d_valid_bits, sr)) return true;
        if (isVarchar && isDict) {
            uint32_t code = col.d_dict_codes[sr];
            if (code == 0xFFFFFFFFu || !wBit(col.d_dict_valid_bits, code)) return true;
        }
        return false;
    }

    inline StrSlice readStr(uint32_t r) const {
        StrSlice s{};
        uint32_t sr = 0u;
        if (!resolveRow(r, sr)) return s;
        if (!wBit(col.d_valid_bits, sr)) return s;
        uint32_t idx = sr;
        if (isDict) {
            idx = col.d_dict_codes[sr];
            if (idx == 0xFFFFFFFFu || !wBit(col.d_dict_valid_bits, idx)) return s;
        }
        uint32_t off = col.d_offs[idx];
        uint32_t len = col.d_lens ? col.d_lens[idx] : (col.d_offs[idx + 1u] - off);
        s.ptr = len ? (static_cast<const uint8_t *>(col.d_data) + off) : nullptr;
        s.len = len;
        s.valid = true;
        return s;
    }

    inline uint64_t readU64Raw(uint32_t r) const {
        uint32_t sr = 0u;
        if (!resolveRow(r, sr)) return 0ull;
        uint64_t v = 0ull;
        std::memcpy(&v, static_cast<const uint8_t *>(col.d_data) + size_t(sr) * width, width);
        return v;
    }

    inline SemI128 readI128(uint32_t r) const {
        SemI128 v{0ull, 0ll};
        uint32_t sr = 0u;
        if (!resolveRow(r, sr)) return v;
        if (col.dtype == TENZZA_DTYPE_I128) {
            const uint8_t *p = static_cast<const uint8_t *>(col.d_data) + size_t(sr) * 16u;
            std::memcpy(&v.lo, p, 8u);
            std::memcpy(&v.hi, p + 8u, 8u);
            return v;
        }
        uint64_t raw = readU64Raw(r);
        switch (col.dtype) {
            case TENZZA_DTYPE_I8: { int64_t s = int8_t(raw); v.lo = uint64_t(s); v.hi = s < 0 ? -1ll : 0ll; break; }
            case TENZZA_DTYPE_I16: { int64_t s = int16_t(raw); v.lo = uint64_t(s); v.hi = s < 0 ? -1ll : 0ll; break; }
            case TENZZA_DTYPE_I32: { int64_t s = int32_t(raw); v.lo = uint64_t(s); v.hi = s < 0 ? -1ll : 0ll; break; }
            case TENZZA_DTYPE_I64: { int64_t s = int64_t(raw); v.lo = uint64_t(s); v.hi = s < 0 ? -1ll : 0ll; break; }
            default: v.lo = raw; v.hi = 0ll; break;
        }
        return v;
    }

    inline double readDouble(uint32_t r) const {
        if (col.dtype == TENZZA_DTYPE_I128) {
            SemI128 x = readI128(r);
            if (x.hi == -1ll) return -double(~x.lo) - 1.0;
            return double(x.lo) + double(x.hi) * 18446744073709551616.0;
        }
        uint64_t raw = readU64Raw(r);
        switch (col.dtype) {
            case TENZZA_DTYPE_I8: return double(int8_t(raw));
            case TENZZA_DTYPE_I16: return double(int16_t(raw));
            case TENZZA_DTYPE_I32: return double(int32_t(raw));
            case TENZZA_DTYPE_I64: return double(int64_t(raw));
            case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return double(uint8_t(raw));
            case TENZZA_DTYPE_U16: return double(uint16_t(raw));
            case TENZZA_DTYPE_U32: return double(uint32_t(raw));
            case TENZZA_DTYPE_U64: return double(raw);
            case TENZZA_DTYPE_F32: { float f; uint32_t u = uint32_t(raw); std::memcpy(&f, &u, 4u); return double(f); }
            case TENZZA_DTYPE_F64: { double d; std::memcpy(&d, &raw, 8u); return d; }
            default: return 0.0;
        }
    }

    inline uint64_t f64OrderKey(double d) const {
        uint64_t u;
        std::memcpy(&u, &d, 8u);
        uint64_t mag = u & 0x7fffffffffffffffull;
        if (!mag) return 0x8000000000000000ull;
        if (mag > 0x7ff0000000000000ull) return ~0ull;
        return (u & 0x8000000000000000ull) ? (0x7fffffffffffffffull - mag)
                                           : (0x8000000000000000ull + mag);
    }

    // Compare two non-null rows: <0 if a < b, 0 if a == b, >0 if a > b.
    int compareNonNull(uint32_t ra, uint32_t rb) const {
        if (isVarchar) {
            StrSlice sa = readStr(ra), sb = readStr(rb);
            uint32_t m = std::min(sa.len, sb.len);
            int c = m ? std::memcmp(sa.ptr, sb.ptr, m) : 0;
            if (c != 0) return c;
            return sa.len < sb.len ? -1 : (sa.len > sb.len ? 1 : 0);
        }
        if (col.dtype == TENZZA_DTYPE_I128) {
            return tenzza::common::semantics::CmpI128(readI128(ra), readI128(rb));
        }
        if (col.dtype == TENZZA_DTYPE_F32 || col.dtype == TENZZA_DTYPE_F64) {
            uint64_t ka = f64OrderKey(readDouble(ra));
            uint64_t kb = f64OrderKey(readDouble(rb));
            return ka < kb ? -1 : (ka > kb ? 1 : 0);
        }
        if (col.dtype <= TENZZA_DTYPE_I64) {
            int64_t a = int64_t(readI128(ra).lo);
            int64_t b = int64_t(readI128(rb).lo);
            return a < b ? -1 : (a > b ? 1 : 0);
        }
        uint64_t a = readU64Raw(ra);
        uint64_t b = readU64Raw(rb);
        return a < b ? -1 : (a > b ? 1 : 0);
    }
};

// Bit-exact DuckDB 1.3.0 VectorOperations::Hash for WindowHashGroup partition bin assignment.
inline uint64_t hashPartKeyDuckDb(const ColReader &col, uint32_t row) {
    using namespace tenzza::common::hash;
    using namespace tenzza::common::semantics;
    if (col.isNull(row)) return kDuckDbNullHash;
    if (col.isVarchar) {
        StrSlice s = col.readStr(row);
        return DuckDbHashBytes64(s.ptr, s.len);
    }
    if (col.col.dtype == TENZZA_DTYPE_I128) {
        SemI128 v = col.readI128(row);
        return MurmurHash64(v.lo) ^ MurmurHash64(uint64_t(v.hi));
    }
    uint64_t raw = col.readU64Raw(row);
    switch (col.col.dtype) {
        case TENZZA_DTYPE_BOOL: return MurmurHash64((uint8_t(raw) != 0u) ? 1ull : 0ull);
        case TENZZA_DTYPE_I8:   return MurmurHash64(uint64_t(uint32_t(int32_t(int8_t(raw)))));
        case TENZZA_DTYPE_I16:  return MurmurHash64(uint64_t(uint32_t(int32_t(int16_t(raw)))));
        case TENZZA_DTYPE_I32:  return MurmurHash64(uint64_t(uint32_t(int32_t(raw))));
        case TENZZA_DTYPE_I64:  return MurmurHash64(raw);
        case TENZZA_DTYPE_U8:   return MurmurHash64(raw & 0xFFull);
        case TENZZA_DTYPE_U16:  return MurmurHash64(raw & 0xFFFFull);
        case TENZZA_DTYPE_U32:  return MurmurHash64(raw & 0xFFFFFFFFull);
        case TENZZA_DTYPE_U64:  return MurmurHash64(raw);
        case TENZZA_DTYPE_F32:  return MurmurHash64(uint64_t(CanonicalizeFloatHashBits32(uint32_t(raw))));
        case TENZZA_DTYPE_F64:  return MurmurHash64(CanonicalizeFloatHashBits64(raw));
        default: return kDuckDbNullHash;
    }
}

inline bool isExcluded(uint32_t idx, uint32_t excludeKind, uint32_t pos, uint32_t peer, uint32_t peerEnd) {
    if (excludeKind == TENZZA_WIN_EXCLUDE_CURRENT_ROW) return idx == pos;
    if (excludeKind == TENZZA_WIN_EXCLUDE_GROUP) return idx >= peer && idx < peerEnd;
    if (excludeKind == TENZZA_WIN_EXCLUDE_TIES) return idx >= peer && idx < peerEnd && idx != pos;
    return false;
}

inline void writeFixedOut(Column &out, uint32_t row, uint64_t lo, uint64_t hi) {
    uint32_t ow = wWidth(out.dtype);
    uint8_t *dst = static_cast<uint8_t *>(out.d_data);
    if (ow <= 8u) {
        std::memcpy(dst + size_t(row) * ow, &lo, ow);
    } else {
        std::memcpy(dst + size_t(row) * 16u, &lo, 8u);
        std::memcpy(dst + size_t(row) * 16u + 8u, &hi, 8u);
    }
}

inline int packValidMask(Column &out, uint32_t count, const std::vector<uint8_t> &flags) {
    const uint32_t words = (count + 63u) / 64u;
    bool anyNull = false;
    for (uint32_t w = 0u; w < words; ++w) {
        uint64_t mask = 0ull;
        uint32_t base = w * 64u;
        uint32_t lim = std::min<uint32_t>(64u, count - base);
        for (uint32_t b = 0u; b < lim; ++b) {
            if (flags[base + b]) mask |= (1ull << b);
            else anyNull = true;
        }
        if (out.d_valid_bits) out.d_valid_bits[w] = mask;
    }
    out.row_count = count;
    out.has_nulls = anyNull ? 1u : 0u;
    return (out.has_nulls && !out.d_valid_bits) ? TENZZA_WIN_ERR_BUFFER_TOO_SMALL : TENZZA_WIN_OK;
}

inline int gatherVarcharOut(const ColReader &val, const std::vector<uint32_t> &srcRows,
                            const std::vector<uint8_t> &flags, uint32_t count, Column &out) {
    if (!out.d_offs) return TENZZA_WIN_ERR_INVALID_ARG;
    uint64_t totalBytes = 0ull;
    for (uint32_t r = 0u; r < count; ++r) {
        out.d_offs[r] = uint32_t(totalBytes);
        uint32_t len = 0u;
        if (flags[r]) {
            StrSlice s = val.readStr(srcRows[r]);
            len = s.valid ? s.len : 0u;
        }
        if (out.d_lens) out.d_lens[r] = len;
        totalBytes += len;
    }
    if (totalBytes > UINT32_MAX) {
        out.row_count = count;
        out.byte_count = totalBytes;
        return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    }
    out.d_offs[count] = uint32_t(totalBytes);
    int vrc = packValidMask(out, count, flags);
    if (vrc != TENZZA_WIN_OK) return vrc;
    if (totalBytes > out.byte_count || (totalBytes > 0ull && !out.d_data)) {
        out.row_count = count;
        out.byte_count = totalBytes;
        return TENZZA_WIN_ERR_BUFFER_TOO_SMALL;
    }
    uint8_t *dst = static_cast<uint8_t *>(out.d_data);
    for (uint32_t r = 0u; r < count; ++r) {
        if (!flags[r]) continue;
        StrSlice s = val.readStr(srcRows[r]);
        if (s.valid && s.len > 0u) std::memcpy(dst + out.d_offs[r], s.ptr, s.len);
    }
    out.row_count = count;
    out.byte_count = totalBytes;
    return TENZZA_WIN_OK;
}

// ---------------------------------------------------------------------------
// Metal Compute Shader Dispatch Descriptors & Helpers (window.metal)
// ---------------------------------------------------------------------------
struct WinExtColDesc {
    uint64_t data, offs, lens, valid, codes, dictValid, indexedIds;
    uint32_t dtype, width, isDict, isVarchar, hasIndexed, physRows;
};

struct WinExtCfg {
    uint32_t count, numParts, func, frame;
    uint32_t outDtype, outWidth, outIsVarchar, excludeKind;
    uint32_t ignoreNulls, filtered, hasDefault, integerAvg;
    uint32_t startKind, endKind, offsetIsFloat, ordDesc;
    uint32_t rangeHasOffset, hasPayloadBits;
    int64_t lagLeadOffset;
    uint64_t defaultBits, avgScaleBits;
    int64_t startOffsetI64, endOffsetI64;
    uint64_t startOffsetF64, endOffsetF64;
    WinExtColDesc valCol, ordCol;
};
static_assert(sizeof(WinExtColDesc) == 80u && sizeof(WinExtCfg) == 288u);

inline bool wextResSpan(const void *p, uint64_t &a) { return !p || resolveSpan(p, 1u, a); }

inline bool fillWinCol(const ColReader &cr, WinExtColDesc &o) {
    o = {};
    o.dtype = uint32_t(cr.col.dtype);
    o.width = cr.width;
    o.isDict = cr.isDict ? 1u : 0u;
    o.isVarchar = cr.isVarchar ? 1u : 0u;
    o.hasIndexed = cr.col.d_indexed_row_ids ? 1u : 0u;
    o.physRows = (cr.pin || cr.vpin) ? uint32_t(cr.physRows) : 0u;
    return wextResSpan(cr.col.d_data, o.data) && wextResSpan(cr.col.d_offs, o.offs) &&
           wextResSpan(cr.col.d_lens, o.lens) && wextResSpan(cr.col.d_valid_bits, o.valid) &&
           (!cr.isDict || wextResSpan(cr.col.d_dict_codes, o.codes)) &&
           (!cr.isDict || wextResSpan(cr.col.d_dict_valid_bits, o.dictValid)) &&
           wextResSpan(cr.col.d_indexed_row_ids, o.indexedIds);
}

bool tryGpuWindowExtended(uint32_t count, const Spec *spec, const Ext *ext,
                          bool needsVal, const ColReader &val, bool rangeHasOffset,
                          const ColReader &ordCol, bool ordDesc, bool ignoreNulls,
                          bool filtered, bool integerAvg, uint64_t avgScale,
                          const void *idsData, const void *headsData,
                          Column *out, int32_t &rcOut) {
    if (count >= uint32_t(INT32_MAX)) return false;
    const uint32_t func = uint32_t(spec->func_kind);
    const uint32_t frame = uint32_t(spec->frame_kind);
    const uint32_t excludeKind = ext ? uint32_t(ext->exclude_kind) : 0u;
    const bool outIsVarchar = (out->dtype == TENZZA_DTYPE_VARCHAR);
    const uint64_t *fValid = filtered ? ext->d_filter_valid_bits_or_null : nullptr;
    const uint64_t *payloadBits = (ignoreNulls && ext && !filtered) ? ext->d_filter_valid_bits_or_null : nullptr;
    const uint64_t *maskPtr = filtered ? fValid : payloadBits;

    uint64_t dA = 0ull, oA = 0ull, lA = 0ull, vA = 0ull, mA = 0ull;
    if (!wextResSpan(out->d_data, dA) || !wextResSpan(out->d_offs, oA) ||
        !wextResSpan(out->d_lens, lA) || !wextResSpan(out->d_valid_bits, vA) ||
        !wextResSpan(maskPtr, mA)) return false;

    WinExtCfg wcfg{};
    wcfg.count = count;
    wcfg.func = func;
    wcfg.frame = frame;
    wcfg.outDtype = uint32_t(out->dtype);
    wcfg.outWidth = outIsVarchar ? 0u : wWidth(out->dtype);
    wcfg.outIsVarchar = outIsVarchar ? 1u : 0u;
    wcfg.excludeKind = excludeKind;
    wcfg.ignoreNulls = ignoreNulls ? 1u : 0u;
    wcfg.filtered = filtered ? 1u : 0u;
    wcfg.hasDefault = spec->has_default_value ? 1u : 0u;
    wcfg.integerAvg = integerAvg ? 1u : 0u;
    wcfg.startKind = ext ? uint32_t(ext->start_kind) : 0u;
    wcfg.endKind = ext ? uint32_t(ext->end_kind) : 0u;
    wcfg.offsetIsFloat = (ext && ext->offset_is_float) ? 1u : 0u;
    wcfg.ordDesc = ordDesc ? 1u : 0u;
    wcfg.rangeHasOffset = rangeHasOffset ? 1u : 0u;
    wcfg.hasPayloadBits = payloadBits ? 1u : 0u;
    wcfg.lagLeadOffset = spec->lag_lead_offset;
    wcfg.defaultBits = uint64_t(spec->default_i64_or_bits);
    wcfg.avgScaleBits = avgScale;
    wcfg.startOffsetI64 = ext ? ext->start_offset_i64 : 0ll;
    wcfg.endOffsetI64 = ext ? ext->end_offset_i64 : 0ll;
    if (ext) {
        std::memcpy(&wcfg.startOffsetF64, &ext->start_offset_f64, 8u);
        std::memcpy(&wcfg.endOffsetF64, &ext->end_offset_f64, 8u);
    }
    auto retrackWinCols = [&]() {
        return (!needsVal || fillWinCol(val, wcfg.valCol)) &&
               (!rangeHasOffset || fillWinCol(ordCol, wcfg.ordCol));
    };
    if (!retrackWinCols()) {
        return false;
    }

    // Step 1: Compact partition start positions on GPU
    WinTemp partFlags{size_t(count)}, partStarts{size_t(count) * 4u};
    if (!partFlags.data || !partStarts.data) { rcOut = TENZZA_WIN_ERR_DEVICE_ALLOC; return true; }
    if (!dispatch("win_ext_part_bounds", size_t(count), {headsData, partFlags.data}, &count, sizeof(count))) {
        rcOut = TENZZA_WIN_ERR_KERNEL_LAUNCH; return true;
    }
    uint64_t numParts64 = 0ull;
    if (tenzza_prim_select_nonzero(static_cast<const uint8_t *>(partFlags.data), nullptr, count,
                                   static_cast<uint32_t *>(partStarts.data), &numParts64, 0) != 0 ||
        numParts64 == 0ull || numParts64 > uint64_t(count)) {
        rcOut = TENZZA_WIN_ERR_KERNEL_LAUNCH; return true;
    }
    wcfg.numParts = uint32_t(numParts64);

    // Step 2: Execute optimal GPU tier for this window specification
    WinTemp flagsBuf{size_t(count)}, errBuf{16u}, srcRowsBuf{outIsVarchar ? size_t(count) * 4u : 0u};
    if (!flagsBuf.data || !errBuf.data || (outIsVarchar && !srcRowsBuf.data)) {
        rcOut = TENZZA_WIN_ERR_DEVICE_ALLOC; return true;
    }
    const bool rowParallelOk =
        (func == TENZZA_WIN_ROW_NUMBER) || (func == TENZZA_WIN_NTILE) ||
        (!ignoreNulls && (func == TENZZA_WIN_LAG || func == TENZZA_WIN_LEAD ||
                          func == TENZZA_WIN_LAG_ROW_ID || func == TENZZA_WIN_LEAD_ROW_ID)) ||
        (!ignoreNulls && excludeKind == 0u &&
         (func == TENZZA_WIN_FIRST_VALUE || func == TENZZA_WIN_LAST_VALUE) &&
         (frame == TENZZA_WIN_FRAME_FULL_PARTITION ||
          frame == TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT ||
          frame == TENZZA_WIN_FRAME_ROWS_BOUNDED));
    const bool fullAggTgOk =
        !rowParallelOk && frame == TENZZA_WIN_FRAME_FULL_PARTITION && excludeKind == 0u &&
        (func == TENZZA_WIN_COUNT || func == TENZZA_WIN_COUNT_STAR ||
         func == TENZZA_WIN_MIN || func == TENZZA_WIN_MAX ||
         func == TENZZA_WIN_MIN_ROW_ID || func == TENZZA_WIN_MAX_ROW_ID ||
         func == TENZZA_WIN_FIRST_VALUE || func == TENZZA_WIN_LAST_VALUE ||
         func == TENZZA_WIN_SUM_F64 || func == TENZZA_WIN_AVG_TIME_TZ ||
         ((func == TENZZA_WIN_SUM_I128 || func == TENZZA_WIN_AVG) && val.col.dtype != TENZZA_DTYPE_I128));

    bool ok = false;
    {
        BatchScope batch;
        ok = fillZero(errBuf.data, 4u) && retrackWinCols();
        if (ok) {
            if (rowParallelOk) {
                ok = dispatch("win_ext_row_parallel", size_t(count),
                              {idsData, partStarts.data, out->d_data, srcRowsBuf.data, flagsBuf.data, errBuf.data},
                              &wcfg, sizeof(wcfg));
            } else if (fullAggTgOk) {
                ok = dispatchGroups("win_ext_full_agg_tg", wcfg.numParts, 128u,
                                    {idsData, partStarts.data, maskPtr, out->d_data, srcRowsBuf.data, flagsBuf.data, errBuf.data},
                                    &wcfg, sizeof(wcfg));
            } else {
                ok = dispatch("win_ext_eval_parts", wcfg.numParts,
                              {idsData, headsData, partStarts.data, maskPtr, out->d_data, srcRowsBuf.data, flagsBuf.data, errBuf.data},
                              &wcfg, sizeof(wcfg));
            }
        }
    }
    if (!ok || (hasPendingWork() && !flush())) { rcOut = TENZZA_WIN_ERR_KERNEL_LAUNCH; return true; }
    const uint32_t err = *static_cast<const uint32_t *>(errBuf.data);
    if (err != 0u) {
        if (err == 8u) rcOut = TENZZA_WIN_ERR_OVERFLOW;
        else if (err == 9u) rcOut = TENZZA_WIN_ERR_OFFSET_OVERFLOW;
        else if (err == 10u) rcOut = TENZZA_WIN_ERR_INTERVAL_OVERFLOW;
        else if (err == 11u) rcOut = TENZZA_WIN_ERR_BUCKET_COUNT;
        else rcOut = TENZZA_WIN_ERR_KERNEL_LAUNCH;
        return true;
    }

    // Step 3: Pack validity bitmask (& 2-pass VARCHAR gather if outIsVarchar) on GPU
    const size_t validWords = (size_t(count) + 63u) / 64u;
    WinTemp missingBuf(16u);
    if (!missingBuf.data) { rcOut = TENZZA_WIN_ERR_DEVICE_ALLOC; return true; }
    if (!outIsVarchar) {
        {
            BatchScope batch;
            ok = fillZero(missingBuf.data, 4u) &&
                 dispatch("win_valid", validWords, {flagsBuf.data, out->d_valid_bits, missingBuf.data}, &count, sizeof(count));
        }
        if (!ok || (hasPendingWork() && !flush())) { rcOut = TENZZA_WIN_ERR_KERNEL_LAUNCH; return true; }
        out->row_count = count;
        out->has_nulls = (*static_cast<const uint32_t *>(missingBuf.data) != 0u) ? 1u : 0u;
        rcOut = (out->has_nulls && !out->d_valid_bits) ? TENZZA_WIN_ERR_BUFFER_TOO_SMALL : TENZZA_WIN_OK;
        return true;
    }

    const size_t entries = size_t(count) + 1u;
    WinTemp sizesBuf(entries * 8u), startsBuf(entries * 8u), tmpLensBuf(out->d_lens ? 0u : size_t(count) * 4u);
    if (!sizesBuf.data || !startsBuf.data || (!out->d_lens && !tmpLensBuf.data)) {
        rcOut = TENZZA_WIN_ERR_DEVICE_ALLOC; return true;
    }
    void *lensPtr = out->d_lens ? static_cast<void *>(out->d_lens) : tmpLensBuf.data;
    {
        BatchScope batch;
        ok = fillZero(missingBuf.data, 4u) && retrackWinCols() &&
             dispatch("win_ext_varchar_gather_len", size_t(count), {srcRowsBuf.data, flagsBuf.data, sizesBuf.data}, &wcfg, sizeof(wcfg));
        if (ok) {
            TenzzaColumnView inS{}; inS.dtype = TENZZA_DTYPE_U64; inS.row_count = entries; inS.byte_count = entries * 8u; inS.d_data = sizesBuf.data;
            TenzzaColumnView outS = inS; outS.d_data = startsBuf.data;
            ok = (tenzza_prim_prefix_sum(&inS, nullptr, 1, &outS, 0) == 0);
        }
        if (ok) {
            ok = dispatch("win_valid", validWords, {flagsBuf.data, out->d_valid_bits, missingBuf.data}, &count, sizeof(count));
        }
    }
    if (!ok || (hasPendingWork() && !flush())) { rcOut = TENZZA_WIN_ERR_KERNEL_LAUNCH; return true; }
    const uint64_t totalBytes = static_cast<const uint64_t *>(startsBuf.data)[count];
    if (totalBytes > UINT32_MAX) {
        out->row_count = count; out->byte_count = totalBytes;
        rcOut = TENZZA_WIN_ERR_UNSUPPORTED_OP; return true;
    }
    if (!dispatch("str_offsets", entries, {sizesBuf.data, startsBuf.data, out->d_offs, lensPtr}, &count, sizeof(count)) || !flush()) {
        rcOut = TENZZA_WIN_ERR_KERNEL_LAUNCH; return true;
    }
    out->row_count = count;
    out->has_nulls = (*static_cast<const uint32_t *>(missingBuf.data) != 0u) ? 1u : 0u;
    if (out->has_nulls && !out->d_valid_bits) { rcOut = TENZZA_WIN_ERR_BUFFER_TOO_SMALL; return true; }
    if (totalBytes > out->byte_count || (totalBytes > 0ull && !out->d_data)) {
        out->byte_count = totalBytes; rcOut = TENZZA_WIN_ERR_BUFFER_TOO_SMALL; return true;
    }
    if (totalBytes > 0ull) {
        bool okCopy = false;
        {
            BatchScope batch;
            okCopy = retrackWinCols() &&
                     dispatch("win_ext_varchar_gather_copy", size_t(count),
                              {srcRowsBuf.data, flagsBuf.data, startsBuf.data, lensPtr, out->d_data},
                              &wcfg, sizeof(wcfg));
        }
        if (!okCopy || (hasPendingWork() && !flush())) {
            rcOut = TENZZA_WIN_ERR_KERNEL_LAUNCH; return true;
        }
    }
    out->byte_count = totalBytes;
    rcOut = TENZZA_WIN_OK;
    return true;
}

} // namespace

int32_t evalWindowExtended(const Table *table, const Spec *spec, const Ext *ext,
                           Column *out, int32_t device) {
    if (device || !table || !spec || !out || (table->num_cols && !table->cols) ||
        spec->num_partition_keys > 16u || spec->num_order_keys > 16u) {
        return TENZZA_WIN_ERR_INVALID_ARG;
    }
    if (spec->collation_is_non_binary) return TENZZA_WIN_ERR_NON_BINARY_COLLATION;
    const uint32_t func = uint32_t(spec->func_kind);
    const uint32_t frame = uint32_t(spec->frame_kind);
    if (func > TENZZA_WIN_NTH_ROW_ID) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    if (frame == 3u || frame > 6u || (spec->has_exclude_clause && (!ext || !ext->exclude_kind)) ||
        (ext && uint32_t(ext->exclude_kind) > 3u)) {
        return TENZZA_WIN_ERR_UNSUPPORTED_FRAME;
    }
    if (out->storage_kind != TENZZA_STORAGE_FLAT || !wIsValidDType(out->dtype)) {
        return TENZZA_WIN_ERR_INVALID_ARG;
    }
    if (table->row_count > UINT32_MAX) return TENZZA_WIN_ERR_INVALID_ARG;

    const bool ignoreNulls = (spec->ignore_nulls != 0u) || (ext && ext->ignore_nulls != 0u);
    const bool filtered = (ext && ext->has_filter != 0u);
    const bool aggFunc = (func >= TENZZA_WIN_SUM_I128 && func <= TENZZA_WIN_COUNT_STAR) ||
                         func == TENZZA_WIN_MIN_ROW_ID || func == TENZZA_WIN_MAX_ROW_ID ||
                         func == TENZZA_WIN_AVG_TIME_TZ || func == TENZZA_WIN_AVG_INTERVAL;
    if ((spec->has_filter_clause && !filtered) ||
        (filtered && (!ext->d_filter_valid_bits_or_null || !aggFunc))) {
        return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    }
    const bool needsVal = (func == TENZZA_WIN_LAG || func == TENZZA_WIN_LEAD ||
                           (func >= TENZZA_WIN_SUM_I128 && func <= TENZZA_WIN_COUNT) ||
                           func == TENZZA_WIN_FIRST_VALUE || func == TENZZA_WIN_LAST_VALUE ||
                           func == TENZZA_WIN_LAG_ROW_ID || func == TENZZA_WIN_LEAD_ROW_ID ||
                           func == TENZZA_WIN_MIN_ROW_ID || func == TENZZA_WIN_MAX_ROW_ID ||
                           func == TENZZA_WIN_AVG_TIME_TZ || func == TENZZA_WIN_AVG_INTERVAL ||
                           func == TENZZA_WIN_NTILE || func == TENZZA_WIN_NTH_ROW_ID);

    const uint32_t count = uint32_t(table->row_count);
    ColReader val{};
    if (needsVal) {
        if (spec->value_col_idx >= table->num_cols) return TENZZA_WIN_ERR_INVALID_ARG;
        if (!val.init(table->cols[spec->value_col_idx], count)) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    }

    const bool integerAvg = func == TENZZA_WIN_AVG && out->dtype == TENZZA_DTYPE_F64 &&
                            wIsIntLike(val.col.dtype);
    const uint64_t avgScale = integerAvg ? table->cols[spec->value_col_idx]._reserved_m2 : 0ull;
    // Validate output dtype contract.
    const bool outIsVarchar = (out->dtype == TENZZA_DTYPE_VARCHAR);
    if (func == TENZZA_WIN_MIN_ROW_ID || func == TENZZA_WIN_MAX_ROW_ID ||
        func == TENZZA_WIN_LAG_ROW_ID || func == TENZZA_WIN_LEAD_ROW_ID ||
        func == TENZZA_WIN_NTH_ROW_ID) {
        if (out->dtype != TENZZA_DTYPE_I32) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    } else if (func == TENZZA_WIN_NTILE) {
        if (val.col.dtype != TENZZA_DTYPE_I64 || out->dtype != TENZZA_DTYPE_I64)
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    } else if (func == TENZZA_WIN_AVG_TIME_TZ) {
        if (val.col.dtype != TENZZA_DTYPE_I64 || out->dtype != TENZZA_DTYPE_I64)
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    } else if (func == TENZZA_WIN_AVG_INTERVAL) {
        if (val.col.dtype != TENZZA_DTYPE_I128 || out->dtype != TENZZA_DTYPE_I128)
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    } else if (func == TENZZA_WIN_MIN || func == TENZZA_WIN_MAX ||
               func == TENZZA_WIN_FIRST_VALUE || func == TENZZA_WIN_LAST_VALUE ||
               func == TENZZA_WIN_LAG || func == TENZZA_WIN_LEAD) {
        if (out->dtype != val.col.dtype) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    } else if (func == TENZZA_WIN_SUM_I128) {
        if (!wIsIntLike(val.col.dtype) || out->dtype != TENZZA_DTYPE_I128)
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    } else if (func == TENZZA_WIN_SUM_F64 || func == TENZZA_WIN_AVG) {
        const bool discreteAvg = (func == TENZZA_WIN_AVG && val.col.dtype == TENZZA_DTYPE_I64 &&
                                  out->dtype == TENZZA_DTYPE_I64);
        if (!discreteAvg && (!wIsNumeric(val.col.dtype) ||
                             (out->dtype != TENZZA_DTYPE_F64 && out->dtype != TENZZA_DTYPE_F32))) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
    }

    if (out->row_count && out->row_count < count) return TENZZA_WIN_ERR_BUFFER_TOO_SMALL;
    if (count == 0u) {
        if (outIsVarchar) {
            if (out->d_offs) out->d_offs[0] = 0u;
            out->byte_count = 0ull;
        }
        out->row_count = 0ull;
        out->has_nulls = 0u;
        return TENZZA_WIN_OK;
    }
    if (outIsVarchar ? !out->d_offs : !out->d_data) return TENZZA_WIN_ERR_INVALID_ARG;
    if (func == TENZZA_WIN_LAG && spec->lag_lead_offset == std::numeric_limits<int64_t>::min()) {
        return TENZZA_WIN_ERR_OFFSET_OVERFLOW;
    }

    // Validate bounded frame spec and prepare order column reader for RANGE_BOUNDED.
    ColReader ordCol{};
    bool ordDesc = false;
    bool rangeHasOffset = false;
    if (frame >= TENZZA_WIN_FRAME_ROWS_BOUNDED) {
        if (!ext || uint32_t(ext->start_kind) > 3u || ext->end_kind < 1 || ext->end_kind > 4) {
            return TENZZA_WIN_ERR_UNSUPPORTED_FRAME;
        }
        if (ext->offset_is_float) {
            if (frame != TENZZA_WIN_FRAME_RANGE_BOUNDED ||
                !std::isfinite(ext->start_offset_f64) || !std::isfinite(ext->end_offset_f64) ||
                ext->start_offset_f64 < 0.0 || ext->end_offset_f64 < 0.0) {
                return TENZZA_WIN_ERR_UNSUPPORTED_FRAME;
            }
        } else if (ext->start_offset_i64 < 0 || ext->end_offset_i64 < 0) {
            return TENZZA_WIN_ERR_UNSUPPORTED_FRAME;
        }
        rangeHasOffset = (frame == TENZZA_WIN_FRAME_RANGE_BOUNDED) &&
                         ((ext->start_kind == TENZZA_WIN_BOUND_PRECEDING ||
                           ext->start_kind == TENZZA_WIN_BOUND_FOLLOWING) ||
                          (ext->end_kind == TENZZA_WIN_BOUND_PRECEDING ||
                           ext->end_kind == TENZZA_WIN_BOUND_FOLLOWING));
        if (rangeHasOffset) {
            if (spec->num_order_keys != 1u || spec->order_col_idxs[0] >= table->num_cols) {
                return TENZZA_WIN_ERR_UNSUPPORTED_FRAME;
            }
            if (!ordCol.init(table->cols[spec->order_col_idxs[0]], count) || !wIsNumeric(ordCol.col.dtype)) {
                return TENZZA_WIN_ERR_UNSUPPORTED_FRAME;
            }
            ordDesc = (spec->order_flags[0] & TENZZA_ORDER_DESC) != 0u;
        }
    }

    WinTemp ids(size_t(count) * 4u), heads(count);
    if (!ids.data || !heads.data) return TENZZA_WIN_ERR_DEVICE_ALLOC;
    Table sortTable = *table;
    std::vector<Column> sortCols;
    std::vector<std::unique_ptr<WinTemp>> sortTemps;
    {
        bool needMat = false;
        const uint32_t totalKeys = spec->num_partition_keys + spec->num_order_keys;
        for (uint32_t k = 0u; k < totalKeys; ++k) {
            uint32_t ci = (k < spec->num_partition_keys)
                              ? spec->partition_col_idxs[k]
                              : spec->order_col_idxs[k - spec->num_partition_keys];
            if (ci >= table->num_cols) return TENZZA_WIN_ERR_INVALID_ARG;
            const Column &kc = table->cols[ci];
            if (kc.storage_kind != TENZZA_STORAGE_FLAT || kc.d_indexed_row_ids != nullptr) {
                needMat = true;
                break;
            }
        }
        if (needMat) {
            if (hasPendingWork() && !flush()) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            sortCols.assign(table->cols, table->cols + table->num_cols);
            std::vector<uint8_t> doneCol(table->num_cols, 0u);
            for (uint32_t k = 0u; k < totalKeys; ++k) {
                uint32_t ci = (k < spec->num_partition_keys)
                                  ? spec->partition_col_idxs[k]
                                  : spec->order_col_idxs[k - spec->num_partition_keys];
                if (doneCol[ci]) continue;
                const Column &kc = table->cols[ci];
                if (kc.storage_kind == TENZZA_STORAGE_FLAT && kc.d_indexed_row_ids == nullptr) {
                    continue;
                }
                doneCol[ci] = 1u;
                ColReader kr{};
                if (!kr.init(kc, count)) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
                if (hasPendingWork() && !flush()) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
                Column flat{};
                flat.dtype = kr.col.dtype;
                flat.storage_kind = TENZZA_STORAGE_FLAT;
                flat.row_count = count;
                const uint32_t words = (count + 63u) / 64u;
                auto vbBuf = std::make_unique<WinTemp>(size_t(words) * 8u);
                if (!vbBuf->data) return TENZZA_WIN_ERR_DEVICE_ALLOC;
                flat.d_valid_bits = static_cast<uint64_t *>(vbBuf->data);
                sortTemps.push_back(std::move(vbBuf));
                std::vector<uint8_t> kflags(count, 0u);
                if (kr.isVarchar) {
                    auto offBuf = std::make_unique<WinTemp>((size_t(count) + 1u) * 4u);
                    auto lenBuf = std::make_unique<WinTemp>(size_t(count) * 4u);
                    if (!offBuf->data || !lenBuf->data) return TENZZA_WIN_ERR_DEVICE_ALLOC;
                    flat.d_offs = static_cast<uint32_t *>(offBuf->data);
                    flat.d_lens = static_cast<uint32_t *>(lenBuf->data);
                    sortTemps.push_back(std::move(offBuf));
                    sortTemps.push_back(std::move(lenBuf));
                    uint64_t totalBytes = 0ull;
                    for (uint32_t r = 0u; r < count; ++r) {
                        flat.d_offs[r] = uint32_t(totalBytes);
                        StrSlice s = kr.readStr(r);
                        kflags[r] = s.valid ? 1u : 0u;
                        uint32_t ln = s.valid ? s.len : 0u;
                        flat.d_lens[r] = ln;
                        totalBytes += ln;
                    }
                    if (totalBytes > UINT32_MAX) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
                    flat.d_offs[count] = uint32_t(totalBytes);
                    flat.byte_count = totalBytes;
                    if (totalBytes > 0ull) {
                        auto datBuf = std::make_unique<WinTemp>(size_t(totalBytes));
                        if (!datBuf->data) return TENZZA_WIN_ERR_DEVICE_ALLOC;
                        uint8_t *dst = static_cast<uint8_t *>(datBuf->data);
                        for (uint32_t r = 0u; r < count; ++r) {
                            if (!kflags[r]) continue;
                            StrSlice s = kr.readStr(r);
                            if (s.valid && s.len > 0u) std::memcpy(dst + flat.d_offs[r], s.ptr, s.len);
                        }
                        flat.d_data = datBuf->data;
                        sortTemps.push_back(std::move(datBuf));
                    }
                } else {
                    auto datBuf = std::make_unique<WinTemp>(size_t(count) * kr.width);
                    if (!datBuf->data) return TENZZA_WIN_ERR_DEVICE_ALLOC;
                    flat.d_data = datBuf->data;
                    flat.byte_count = uint64_t(count) * kr.width;
                    sortTemps.push_back(std::move(datBuf));
                    for (uint32_t r = 0u; r < count; ++r) {
                        if (kr.isNull(r)) {
                            writeFixedOut(flat, r, 0ull, 0ull);
                        } else {
                            kflags[r] = 1u;
                            if (flat.dtype == TENZZA_DTYPE_I128) {
                                SemI128 x = kr.readI128(r);
                                writeFixedOut(flat, r, x.lo, uint64_t(x.hi));
                            } else {
                                writeFixedOut(flat, r, kr.readU64Raw(r), 0ull);
                            }
                        }
                    }
                }
                int vrc = packValidMask(flat, count, kflags);
                if (vrc != TENZZA_WIN_OK) return vrc;
                if (!flat.has_nulls) flat.d_valid_bits = nullptr;
                sortCols[ci] = flat;
            }
            sortTable.cols = sortCols.data();
        }
    }
    {
        BatchScope batch;
        int rc = orderGroups(sortTable, nullptr, spec->num_partition_keys, spec->num_order_keys,
                             spec->partition_col_idxs, spec->order_col_idxs, spec->order_flags,
                             ids.data, heads.data);
        if (rc) return rc;
    }
    if (hasPendingWork() && !flush()) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

    const uint32_t *idPtr = static_cast<const uint32_t *>(ids.data);
    const uint8_t *hdPtr = static_cast<const uint8_t *>(heads.data);
    const uint64_t *fValid = filtered ? ext->d_filter_valid_bits_or_null : nullptr;
    const uint32_t excludeKind = ext ? uint32_t(ext->exclude_kind) : 0u;
    const bool isFloatMinMax = (func == TENZZA_WIN_MIN || func == TENZZA_WIN_MAX) &&
                               (val.col.dtype == TENZZA_DTYPE_F32 || val.col.dtype == TENZZA_DTYPE_F64);

    // Metal 4 GPU parallel full-partition fast path for large tables (MIN/MAX/MIN_ROW_ID/MAX_ROW_ID/COUNT*/COUNT)
    if (count >= 4096u && !outIsVarchar && !isFloatMinMax && frame == TENZZA_WIN_FRAME_FULL_PARTITION &&
        excludeKind == 0u &&
        (func == TENZZA_WIN_MIN || func == TENZZA_WIN_MAX ||
         func == TENZZA_WIN_MIN_ROW_ID || func == TENZZA_WIN_MAX_ROW_ID ||
         func == TENZZA_WIN_COUNT_STAR || func == TENZZA_WIN_COUNT) &&
        out->dtype != TENZZA_DTYPE_I128 &&
        (!needsVal || (!val.isDict && val.col.storage_kind == TENZZA_STORAGE_FLAT &&
                       !val.col.d_indexed_row_ids && val.col.dtype >= TENZZA_DTYPE_I8 &&
                       val.col.dtype <= TENZZA_DTYPE_BOOL))) {
        std::vector<uint32_t> pStarts, pEnds;
        for (uint32_t b = 0u; b < count; ) {
            uint32_t s = b + 1u;
            while (s < count && !(hdPtr[s] & 2u)) ++s;
            pStarts.push_back(b);
            pEnds.push_back(s);
            b = s;
        }
        const uint32_t numParts = uint32_t(pStarts.size());
        WinTemp psBuf(size_t(numParts) * 4u), peBuf(size_t(numParts) * 4u), flagsBuf((size_t(count)));
        if (psBuf.data && peBuf.data && flagsBuf.data) {
            std::memcpy(psBuf.data, pStarts.data(), size_t(numParts) * 4u);
            std::memcpy(peBuf.data, pEnds.data(), size_t(numParts) * 4u);
            struct WinExtFullCfg {
                uint32_t numParts, funcKind, valDtype, outDtype;
                uint32_t hasValValid, hasFilter, pad0, pad1;
            };
            uint32_t fk = (func == TENZZA_WIN_MIN) ? 0u
                        : (func == TENZZA_WIN_MAX) ? 1u
                        : (func == TENZZA_WIN_MIN_ROW_ID) ? 2u
                        : (func == TENZZA_WIN_MAX_ROW_ID) ? 3u
                        : (func == TENZZA_WIN_COUNT_STAR) ? 4u : 5u;
            WinExtFullCfg wcfg{numParts, fk, needsVal ? uint32_t(val.col.dtype) : 0u, uint32_t(out->dtype),
                               (needsVal && val.col.d_valid_bits != nullptr) ? 1u : 0u,
                               filtered ? 1u : 0u, 0u, 0u};
            if (dispatchGroupsRW("win_ext_full_part", numParts, 128u,
                                 {ids.data, psBuf.data, peBuf.data,
                                  needsVal ? val.col.d_data : nullptr,
                                  needsVal ? val.col.d_valid_bits : nullptr,
                                  fValid, out->d_data, flagsBuf.data},
                                 (1u << 6) | (1u << 7), &wcfg, sizeof(wcfg)) &&
                flush()) {
                const auto *fp = static_cast<const uint8_t *>(flagsBuf.data);
                std::vector<uint8_t> gpuFlags(fp, fp + count);
                return packValidMask(*out, count, gpuFlags);
            }
        }
    }

    // Metal GPU compute path for all general SQL window specs (non-float-minmax)
    if (!isFloatMinMax) {
        int32_t gpuRc = TENZZA_WIN_OK;
        if (tryGpuWindowExtended(count, spec, ext, needsVal, val, rangeHasOffset, ordCol, ordDesc,
                                 ignoreNulls, filtered, integerAvg, avgScale,
                                 ids.data, heads.data, out, gpuRc)) {
            return gpuRc;
        }
    }

    std::vector<uint8_t> flags(count, 0u);
    std::vector<uint32_t> outSrcRows(outIsVarchar ? count : 0u, 0u);

    auto rangeInBound = [&](uint32_t curRow, uint32_t candRow, int32_t boundKind, bool isEnd) -> bool {
        if (ordCol.isNull(curRow)) return ordCol.isNull(candRow);
        if (ordCol.isNull(candRow)) return false;
        double curV = ordCol.readDouble(curRow);
        double candV = ordCol.readDouble(candRow);
        double off = (ext->offset_is_float)
                         ? (isEnd ? ext->end_offset_f64 : ext->start_offset_f64)
                         : double(isEnd ? ext->end_offset_i64 : ext->start_offset_i64);
        double delta = ordDesc ? (curV - candV) : (candV - curV);
        if (boundKind == TENZZA_WIN_BOUND_PRECEDING) return isEnd ? (delta <= -off) : (delta >= -off);
        if (boundKind == TENZZA_WIN_BOUND_FOLLOWING) return isEnd ? (delta <= off) : (delta >= off);
        return true;
    };

    // Precompute DuckDB 1.3.0 WindowHashGroup per-partition base offsets for 16-ary segment-tree
    // signed-zero tie-break parity on F32/F64 MIN/MAX frames.
    std::vector<uint32_t> partTreeOff;
    if (isFloatMinMax && spec->num_partition_keys > 0u) {
        std::vector<uint32_t> pStarts, pEnds;
        for (uint32_t b = 0u; b < count; ) {
            uint32_t s = b + 1u;
            while (s < count && !(hdPtr[s] & 2u)) ++s;
            pStarts.push_back(b);
            pEnds.push_back(s);
            b = s;
        }
        const uint32_t numParts = uint32_t(pStarts.size());
        partTreeOff.assign(numParts, 0u);
        if (numParts > 1u) {
            ColReader partCols[16];
            bool allPartOk = true;
            for (uint32_t k = 0u; k < spec->num_partition_keys; ++k) {
                uint32_t ci = spec->partition_col_idxs[k];
                if (ci >= table->num_cols || !partCols[k].init(table->cols[ci], count)) {
                    allPartOk = false;
                    break;
                }
            }
            if (allPartOk) {
                uint32_t radixBits = 4u;
                while (radixBits < 10u && (uint64_t(count) / (1ull << radixBits)) > 122880ull) {
                    ++radixBits;
                }
                const uint32_t numBins = 1u << radixBits;
                const uint32_t shift = 48u - radixBits;
                const uint32_t mask = numBins - 1u;
                std::vector<uint32_t> binCursor(numBins, 0u);
                for (uint32_t p = 0u; p < numParts; ++p) {
                    const uint32_t repRow = idPtr[pStarts[p]];
                    uint64_t h = hashPartKeyDuckDb(partCols[0], repRow);
                    for (uint32_t k = 1u; k < spec->num_partition_keys; ++k) {
                        h = tenzza::common::hash::DuckDbCombineHash64(
                            h, hashPartKeyDuckDb(partCols[k], repRow));
                    }
                    const uint32_t bin = uint32_t((h >> shift) & uint64_t(mask));
                    partTreeOff[p] = binCursor[bin];
                    binCursor[bin] += (pEnds[p] - pStarts[p]);
                }
            }
        }
    }

    uint32_t partIdx = 0u;
    for (uint32_t begin = 0u; begin < count; ++partIdx) {
        uint32_t stop = begin + 1u;
        while (stop < count && !(hdPtr[stop] & 2u)) ++stop;
        const uint32_t partSize = stop - begin;

        // Precompute peer-group spans for this partition.
        std::vector<uint32_t> peerStarts;
        std::vector<uint32_t> peerEnds;
        std::vector<uint32_t> posToPeer(partSize, 0u);
        for (uint32_t p = begin; p < stop; ) {
            uint32_t pe = p + 1u;
            while (pe < stop && !hdPtr[pe]) ++pe;
            uint32_t gIdx = uint32_t(peerStarts.size());
            peerStarts.push_back(p);
            peerEnds.push_back(pe);
            for (uint32_t k = p; k < pe; ++k) posToPeer[k - begin] = gIdx;
            p = pe;
        }

        // O(P) fast path for FULL_PARTITION with no EXCLUDE on MIN/MAX/MIN_ROW_ID/MAX_ROW_ID/COUNT/SUM/AVG!
        const bool fullNoExcl = (frame == TENZZA_WIN_FRAME_FULL_PARTITION && excludeKind == 0u);
        if (fullNoExcl &&
            (func == TENZZA_WIN_MIN || func == TENZZA_WIN_MAX ||
             func == TENZZA_WIN_MIN_ROW_ID || func == TENZZA_WIN_MAX_ROW_ID)) {
            const bool isMax = (func == TENZZA_WIN_MAX || func == TENZZA_WIN_MAX_ROW_ID);
            bool hasBest = false;
            uint32_t bestRow = 0u;
            for (uint32_t p = begin; p < stop; ++p) {
                uint32_t sr = idPtr[p];
                if (filtered && !wBit(fValid, sr)) continue;
                if (val.isNull(sr)) continue;
                if (!hasBest) {
                    hasBest = true;
                    bestRow = sr;
                } else {
                    int c = val.compareNonNull(sr, bestRow);
                    if (isMax ? (c > 0) : (c < 0)) bestRow = sr;
                }
            }
            for (uint32_t p = begin; p < stop; ++p) {
                uint32_t row = idPtr[p];
                flags[row] = hasBest ? 1u : 0u;
                if (!hasBest) {
                    if (!outIsVarchar) writeFixedOut(*out, row, 0ull, 0ull);
                    continue;
                }
                if (func == TENZZA_WIN_MIN_ROW_ID || func == TENZZA_WIN_MAX_ROW_ID) {
                    writeFixedOut(*out, row, uint64_t(int64_t(int32_t(bestRow))), 0ull);
                } else if (outIsVarchar) {
                    outSrcRows[row] = bestRow;
                } else if (out->dtype == TENZZA_DTYPE_I128) {
                    SemI128 x = val.readI128(bestRow);
                    writeFixedOut(*out, row, x.lo, uint64_t(x.hi));
                } else {
                    writeFixedOut(*out, row, val.readU64Raw(bestRow), 0ull);
                }
            }
            begin = stop;
            continue;
        }

        // For indirect windows val holds the offset or ordinal. The separate
        // mask describes payload validity in input order, even without FILTER.
        const uint64_t *payloadBits = ignoreNulls && ext ? ext->d_filter_valid_bits_or_null : nullptr;
        const bool offsetRows = func == TENZZA_WIN_LAG_ROW_ID || func == TENZZA_WIN_LEAD_ROW_ID;
        std::vector<uint32_t> nnPositions, nnBefore;
        if (offsetRows && payloadBits) {
            nnBefore.reserve(size_t(partSize) + 1u);
            for (uint32_t p = begin; p < stop; ++p) {
                nnBefore.push_back(uint32_t(nnPositions.size()));
                if (wBit(payloadBits, idPtr[p])) nnPositions.push_back(p);
            }
            nnBefore.push_back(uint32_t(nnPositions.size()));
        }

        // O(P) partition precomputations & monotonic accumulators when excludeKind == 0.
        std::vector<uint32_t> nextNonNull, prevNonNull;
        if (excludeKind == 0u && ignoreNulls &&
            (func == TENZZA_WIN_FIRST_VALUE || func == TENZZA_WIN_LAST_VALUE)) {
            nextNonNull.assign(partSize, stop);
            prevNonNull.assign(partSize, UINT32_MAX);
            uint32_t lastNn = UINT32_MAX;
            for (uint32_t i = 0u; i < partSize; ++i) {
                if (!val.isNull(idPtr[begin + i])) lastNn = begin + i;
                prevNonNull[i] = lastNn;
            }
            uint32_t nextNn = stop;
            for (uint32_t i = partSize; i > 0u; --i) {
                if (!val.isNull(idPtr[begin + i - 1u])) nextNn = begin + i - 1u;
                nextNonNull[i - 1u] = nextNn;
            }
        }
        std::vector<uint64_t> prefCnt;
        if (excludeKind == 0u && (func == TENZZA_WIN_COUNT || func == TENZZA_WIN_COUNT_STAR)) {
            prefCnt.assign(size_t(partSize) + 1u, 0ull);
            for (uint32_t i = 0u; i < partSize; ++i) {
                uint32_t src = idPtr[begin + i];
                bool inc = (!filtered || wBit(fValid, src)) &&
                           (func == TENZZA_WIN_COUNT_STAR || !val.isNull(src));
                prefCnt[i + 1u] = prefCnt[i] + (inc ? 1ull : 0ull);
            }
        }
        // 16-ary DuckDB 1.3.0 WindowSegmentTree traversal for F32/F64 MIN/MAX on non-full frames.
        const bool isMaxFloat = (func == TENZZA_WIN_MAX);
        const uint64_t partBaseOff =
            (isFloatMinMax && partIdx < partTreeOff.size()) ? uint64_t(partTreeOff[partIdx]) : 0ull;
        size_t segSz = 0u;
        std::vector<uint32_t> segTree;
        auto combineFloatSeg = [&](uint32_t a, uint32_t b) -> uint32_t {
            if (a == UINT32_MAX) return b;
            if (b == UINT32_MAX) return a;
            int c = val.compareNonNull(b, a);
            return (isMaxFloat ? (c > 0) : (c < 0)) ? b : a;
        };
        if (isFloatMinMax) {
            segSz = std::bit_ceil(std::max<size_t>(1u, size_t(partSize)));
            segTree.assign(2u * segSz, UINT32_MAX);
            for (uint32_t i = 0u; i < partSize; ++i) {
                uint32_t sr = idPtr[begin + i];
                if ((!filtered || wBit(fValid, sr)) && !val.isNull(sr)) {
                    segTree[segSz + i] = sr;
                }
            }
            for (size_t i = segSz - 1u; i > 0u; --i) {
                segTree[i] = combineFloatSeg(segTree[2u * i], segTree[2u * i + 1u]);
            }
        }
        auto queryFloatRange = [&](uint64_t a, uint64_t b) -> uint32_t {
            if (a >= b) return UINT32_MAX;
            size_t l = segSz + size_t(a - begin);
            size_t r = segSz + size_t(b - begin);
            uint32_t lBest = UINT32_MAX;
            uint32_t rBest = UINT32_MAX;
            while (l < r) {
                if (l & 1u) lBest = combineFloatSeg(lBest, segTree[l++]);
                if (r & 1u) rBest = combineFloatSeg(segTree[--r], rBest);
                l >>= 1u;
                r >>= 1u;
            }
            return combineFloatSeg(lBest, rBest);
        };
        auto selectFloatFrameExtremum = [&](uint64_t fBegin, uint64_t fEnd,
                                            bool injectCur, uint64_t curPos) -> uint32_t {
            constexpr uint64_t kFanout = 16ull;
            uint32_t winner = UINT32_MAX;
            if (fBegin >= fEnd) {
                if (injectCur) winner = combineFloatSeg(winner, queryFloatRange(curPos, curPos + 1ull));
                return winner;
            }
            auto visit = [&](uint64_t a, uint64_t b) {
                if (a < b) {
                    winner = combineFloatSeg(
                        winner,
                        queryFloatRange(uint64_t(begin) + (a - partBaseOff),
                                        uint64_t(begin) + (b - partBaseOff)));
                }
            };
            const uint64_t b0 = partBaseOff + (fBegin - uint64_t(begin));
            const uint64_t e0 = partBaseOff + (fEnd - uint64_t(begin));
            const uint64_t left = ((b0 + kFanout - 1ull) / kFanout) * kFanout;
            const uint64_t right = (e0 / kFanout) * kFanout;
            if (left >= right) {
                if (injectCur) winner = combineFloatSeg(winner, queryFloatRange(curPos, curPos + 1ull));
                visit(b0, e0);
                return winner;
            }
            uint64_t a = left, b = right;
            for (uint64_t span = kFanout * kFanout; a < b; span *= kFanout) {
                if (a / span == b / span) { visit(a, b); break; }
                const uint64_t l = ((a + span - 1ull) / span) * span;
                const uint64_t r = (b / span) * span;
                visit(a, l);
                visit(r, b);
                a = l;
                b = r;
            }
            if (injectCur) winner = combineFloatSeg(winner, queryFloatRange(curPos, curPos + 1ull));
            visit(b0, left);
            visit(right, e0);
            return winner;
        };

        std::deque<uint32_t> mmDq;
        uint32_t mmLo = begin, mmHi = begin;
        uint32_t runHi = begin;
        SemI128 runI128{0ull, 0ll};
        double runF64 = 0.0;
        uint64_t runCnt = 0ull;

        for (uint32_t pos = begin; pos < stop; ++pos) {
            const uint32_t gIdx = posToPeer[pos - begin];
            const uint32_t peer = peerStarts[gIdx];
            const uint32_t peerEnd = peerEnds[gIdx];
            const uint32_t row = idPtr[pos];

            uint32_t lower = begin, limit = stop;
            if (frame == TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT) {
                lower = begin; limit = pos + 1u;
            } else if (frame == TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT) {
                lower = begin; limit = peerEnd;
            } else if (frame == TENZZA_WIN_FRAME_ROWS_BOUNDED) {
                auto calcBound = [&](int32_t kind, int64_t off, bool isEnd) -> uint32_t {
                    if (kind == TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING) return begin;
                    if (kind == TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING) return stop;
                    int64_t t = int64_t(pos);
                    if (kind == TENZZA_WIN_BOUND_PRECEDING) t -= off;
                    else if (kind == TENZZA_WIN_BOUND_FOLLOWING) t += off;
                    if (isEnd) t += 1;
                    if (t < int64_t(begin)) return begin;
                    if (t > int64_t(stop)) return stop;
                    return uint32_t(t);
                };
                lower = calcBound(ext->start_kind, ext->start_offset_i64, false);
                limit = calcBound(ext->end_kind, ext->end_offset_i64, true);
            } else if (frame == TENZZA_WIN_FRAME_GROUPS_BOUNDED) {
                auto calcGrp = [&](int32_t kind, int64_t off, bool isEnd) -> uint32_t {
                    if (kind == TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING) return begin;
                    if (kind == TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING) return stop;
                    int64_t g = int64_t(gIdx);
                    if (kind == TENZZA_WIN_BOUND_PRECEDING) g -= off;
                    else if (kind == TENZZA_WIN_BOUND_FOLLOWING) g += off;
                    if (g < 0) return begin;
                    if (g >= int64_t(peerStarts.size())) return stop;
                    return isEnd ? peerEnds[size_t(g)] : peerStarts[size_t(g)];
                };
                lower = calcGrp(ext->start_kind, ext->start_offset_i64, false);
                limit = calcGrp(ext->end_kind, ext->end_offset_i64, true);
            } else if (frame == TENZZA_WIN_FRAME_RANGE_BOUNDED) {
                if (ext->start_kind == TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING) lower = begin;
                else if (ext->start_kind == TENZZA_WIN_BOUND_CURRENT_ROW) lower = peer;
                else {
                    lower = begin;
                    while (lower < stop && !rangeInBound(row, idPtr[lower], ext->start_kind, false)) ++lower;
                }
                if (ext->end_kind == TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING) limit = stop;
                else if (ext->end_kind == TENZZA_WIN_BOUND_CURRENT_ROW) limit = peerEnd;
                else {
                    limit = stop;
                    while (limit > begin && !rangeInBound(row, idPtr[limit - 1u], ext->end_kind, true)) --limit;
                }
            }
            if (lower > limit) lower = limit;

            bool present = false;
            uint64_t outLo = 0ull, outHi = 0ull;
            uint32_t chosenRow = 0u;

            if (func == TENZZA_WIN_ROW_NUMBER) {
                present = true; outLo = uint64_t(pos - begin + 1u);
            } else if (func == TENZZA_WIN_RANK) {
                present = true; outLo = uint64_t(peer - begin + 1u);
            } else if (func == TENZZA_WIN_DENSE_RANK) {
                present = true; outLo = uint64_t(gIdx + 1u);
            } else if (func == TENZZA_WIN_PERCENT_RANK || func == TENZZA_WIN_CUME_DIST) {
                present = true;
                uint32_t num = (func == TENZZA_WIN_PERCENT_RANK ? peer : peerEnd) - begin;
                uint32_t den = partSize - uint32_t(func == TENZZA_WIN_PERCENT_RANK);
                double d = den ? double(num) / double(den) : 0.0;
                std::memcpy(&outLo, &d, 8u);
            } else if (func == TENZZA_WIN_NTILE) {
                if (!val.isNull(row)) {
                    int64_t b = int64_t(val.readU64Raw(row));
                    if (b <= 0) return TENZZA_WIN_ERR_BUCKET_COUNT;
                    uint64_t idx = uint64_t(pos - begin);
                    uint64_t B = uint64_t(b);
                    uint64_t bucket = 0ull;
                    if (B >= uint64_t(partSize)) {
                        bucket = idx + 1ull;
                    } else {
                        uint64_t q = uint64_t(partSize) / B;
                        uint64_t r = uint64_t(partSize) % B;
                        uint64_t thresh = r * (q + 1ull);
                        bucket = (idx < thresh) ? (idx / (q + 1ull) + 1ull)
                                                : (r + (idx - thresh) / q + 1ull);
                    }
                    present = true;
                    outLo = bucket;
                }
            } else if (func == TENZZA_WIN_LAG || func == TENZZA_WIN_LEAD ||
                       func == TENZZA_WIN_LAG_ROW_ID || func == TENZZA_WIN_LEAD_ROW_ID) {
                const bool isLead = (func == TENZZA_WIN_LEAD || func == TENZZA_WIN_LEAD_ROW_ID);
                if (offsetRows && val.isNull(row)) {
                    // Only -1 selects the default. -2 preserves a NULL offset.
                    present = true;
                    outLo = uint64_t(int64_t(-2));
                } else {
                    const int64_t shift = offsetRows ? int64_t(val.readU64Raw(row)) : spec->lag_lead_offset;
                    int64_t targetPos = -1;
                    if (offsetRows) {
                        const int64_t local = pos - begin;
                        int64_t target = 0;
                        const bool ok = isLead
                            ? tenzza::common::semantics::CheckedAddI64(local, shift, target)
                            : tenzza::common::semantics::CheckedSubI64(local, shift, target);
                        if (!ok) return TENZZA_WIN_ERR_OFFSET_OVERFLOW;
                        if (!payloadBits || shift == 0) {
                            if (target >= 0 && target < int64_t(partSize)) targetPos = int64_t(begin) + target;
                        } else {
                            const bool forward = (shift > 0) == isLead;
                            const uint64_t steps = shift > 0 ? uint64_t(shift) : 0ull - uint64_t(shift);
                            const uint64_t cursor = nnBefore[size_t(local) + uint32_t(forward)];
                            if (forward && steps <= nnPositions.size() - cursor)
                                targetPos = nnPositions[cursor + steps - 1u];
                            if (!forward && steps <= cursor)
                                targetPos = nnPositions[cursor - steps];
                        }
                    } else if (ignoreNulls) {
                        const int64_t signedStep = isLead ? shift : -shift;
                        if (signedStep == 0) {
                            targetPos = int64_t(pos);
                        } else if (signedStep > 0) {
                            int64_t rem = signedStep;
                            for (uint32_t k = pos + 1u; k < stop; ++k) {
                                if (!val.isNull(idPtr[k]) && --rem == 0) { targetPos = int64_t(k); break; }
                            }
                        } else {
                            int64_t rem = -signedStep;
                            for (int64_t k = int64_t(pos) - 1; k >= int64_t(begin); --k) {
                                if (!val.isNull(idPtr[uint32_t(k)]) && --rem == 0) { targetPos = k; break; }
                            }
                        }
                    } else {
                        int64_t tp = int64_t(pos) + (isLead ? shift : -shift);
                        if (tp >= int64_t(begin) && tp < int64_t(stop)) targetPos = tp;
                    }
                    if (targetPos < 0) {
                        if (offsetRows) {
                            present = true;
                            outLo = uint64_t(int64_t(-1));
                        } else if (spec->has_default_value && !outIsVarchar) {
                            present = true;
                            outLo = uint64_t(spec->default_i64_or_bits);
                        }
                    } else {
                        uint32_t src = idPtr[uint32_t(targetPos)];
                        if (offsetRows) {
                            present = true;
                            outLo = uint64_t(int64_t(int32_t(src)));
                        } else if (!val.isNull(src)) {
                            present = true;
                            chosenRow = src;
                            if (!outIsVarchar) {
                                if (out->dtype == TENZZA_DTYPE_I128) {
                                    SemI128 x = val.readI128(src);
                                    outLo = x.lo; outHi = uint64_t(x.hi);
                                } else {
                                    outLo = val.readU64Raw(src);
                                }
                            }
                        }
                    }
                }
            } else if (func == TENZZA_WIN_FIRST_VALUE || func == TENZZA_WIN_LAST_VALUE) {
                const bool isFirst = (func == TENZZA_WIN_FIRST_VALUE);
                if (excludeKind == 0u) {
                    if (lower < limit) {
                        uint32_t hit = stop;
                        if (isFirst) {
                            hit = ignoreNulls ? nextNonNull[lower - begin] : lower;
                            if (hit >= limit) hit = stop;
                        } else {
                            uint32_t cand = ignoreNulls ? prevNonNull[limit - 1u - begin] : (limit - 1u);
                            if (cand != UINT32_MAX && cand >= lower) hit = cand;
                        }
                        if (hit < stop) {
                            uint32_t src = idPtr[hit];
                            if (!val.isNull(src)) {
                                present = true;
                                chosenRow = src;
                                if (!outIsVarchar) {
                                    if (out->dtype == TENZZA_DTYPE_I128) {
                                        SemI128 x = val.readI128(src);
                                        outLo = x.lo; outHi = uint64_t(x.hi);
                                    } else outLo = val.readU64Raw(src);
                                }
                            }
                        }
                    }
                } else if (isFirst) {
                    for (uint32_t k = lower; k < limit; ++k) {
                        if (isExcluded(k, excludeKind, pos, peer, peerEnd)) continue;
                        uint32_t src = idPtr[k];
                        if (ignoreNulls && val.isNull(src)) continue;
                        if (!val.isNull(src)) {
                            present = true;
                            chosenRow = src;
                            if (!outIsVarchar) {
                                if (out->dtype == TENZZA_DTYPE_I128) {
                                    SemI128 x = val.readI128(src);
                                    outLo = x.lo; outHi = uint64_t(x.hi);
                                } else outLo = val.readU64Raw(src);
                            }
                        }
                        break;
                    }
                } else {
                    for (uint32_t k = limit; k > lower; --k) {
                        uint32_t idx = k - 1u;
                        if (isExcluded(idx, excludeKind, pos, peer, peerEnd)) continue;
                        uint32_t src = idPtr[idx];
                        if (ignoreNulls && val.isNull(src)) continue;
                        if (!val.isNull(src)) {
                            present = true;
                            chosenRow = src;
                            if (!outIsVarchar) {
                                if (out->dtype == TENZZA_DTYPE_I128) {
                                    SemI128 x = val.readI128(src);
                                    outLo = x.lo; outHi = uint64_t(x.hi);
                                } else outLo = val.readU64Raw(src);
                            }
                        }
                        break;
                    }
                }
            } else if (func == TENZZA_WIN_NTH_ROW_ID) {
                present = true;
                outLo = uint64_t(int64_t(-1));
                if (!val.isNull(row)) {
                    int64_t nth = int64_t(val.readU64Raw(row));
                    if (nth > 0) {
                        int64_t seen = 0;
                        for (uint32_t k = lower; k < limit; ++k) {
                            if (isExcluded(k, excludeKind, pos, peer, peerEnd)) continue;
                            if (!wBit(payloadBits, idPtr[k])) continue;
                            if (++seen == nth) {
                                outLo = uint64_t(int64_t(int32_t(idPtr[k])));
                                break;
                            }
                        }
                    }
                }
            } else if (func == TENZZA_WIN_MIN || func == TENZZA_WIN_MAX ||
                       func == TENZZA_WIN_MIN_ROW_ID || func == TENZZA_WIN_MAX_ROW_ID) {
                const bool isMax = (func == TENZZA_WIN_MAX || func == TENZZA_WIN_MAX_ROW_ID);
                uint32_t bestRow = 0u;
                if (isFloatMinMax) {
                    const bool isConstFullFrame =
                        (frame == TENZZA_WIN_FRAME_FULL_PARTITION) ||
                        ((frame == TENZZA_WIN_FRAME_ROWS_BOUNDED ||
                          frame == TENZZA_WIN_FRAME_RANGE_BOUNDED ||
                          frame == TENZZA_WIN_FRAME_GROUPS_BOUNDED) &&
                         ext != nullptr &&
                         ext->start_kind == TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING &&
                         ext->end_kind == TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING) ||
                        (frame == TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT &&
                         spec->num_order_keys == 0u);
                    uint32_t hit = UINT32_MAX;
                    if (lower < limit) {
                        if (excludeKind == 0u) {
                            hit = isConstFullFrame
                                      ? queryFloatRange(lower, limit)
                                      : selectFloatFrameExtremum(lower, limit, false, 0ull);
                        } else if (excludeKind == TENZZA_WIN_EXCLUDE_CURRENT_ROW) {
                            const uint64_t lHi = std::min<uint64_t>(limit, pos);
                            const uint64_t rLo = std::max<uint64_t>(lower, uint64_t(pos) + 1ull);
                            hit = combineFloatSeg(
                                selectFloatFrameExtremum(lower, lHi, false, 0ull),
                                selectFloatFrameExtremum(rLo, limit, false, 0ull));
                        } else {
                            const uint64_t lHi = std::min<uint64_t>(limit, peer);
                            const uint64_t rLo = std::max<uint64_t>(lower, peerEnd);
                            const bool injectCur =
                                (excludeKind == TENZZA_WIN_EXCLUDE_TIES) && (lower <= pos && pos < limit);
                            hit = combineFloatSeg(
                                selectFloatFrameExtremum(lower, lHi, false, 0ull),
                                selectFloatFrameExtremum(rLo, limit, injectCur, pos));
                        }
                    }
                    if (hit != UINT32_MAX) {
                        present = true;
                        bestRow = hit;
                    }
                } else if (excludeKind == 0u) {
                    if (lower < mmLo || limit < mmHi) {
                        mmDq.clear();
                        mmLo = lower;
                        mmHi = lower;
                    }
                    if (mmHi < lower) {
                        mmDq.clear();
                        mmHi = lower;
                    }
                    while (mmHi < limit) {
                        uint32_t k = mmHi++;
                        uint32_t src = idPtr[k];
                        if (filtered && !wBit(fValid, src)) continue;
                        if (val.isNull(src)) continue;
                        while (!mmDq.empty()) {
                            int c = val.compareNonNull(src, idPtr[mmDq.back()]);
                            if (isMax ? (c > 0) : (c < 0)) mmDq.pop_back();
                            else break;
                        }
                        mmDq.push_back(k);
                    }
                    mmLo = lower;
                    while (!mmDq.empty() && mmDq.front() < lower) mmDq.pop_front();
                    if (!mmDq.empty()) {
                        present = true;
                        bestRow = idPtr[mmDq.front()];
                    }
                } else {
                    for (uint32_t k = lower; k < limit; ++k) {
                        if (isExcluded(k, excludeKind, pos, peer, peerEnd)) continue;
                        uint32_t src = idPtr[k];
                        if (filtered && !wBit(fValid, src)) continue;
                        if (val.isNull(src)) continue;
                        if (!present) { present = true; bestRow = src; }
                        else {
                            int c = val.compareNonNull(src, bestRow);
                            if (isMax ? (c > 0) : (c < 0)) bestRow = src;
                        }
                    }
                }
                if (present) {
                    if (func == TENZZA_WIN_MIN_ROW_ID || func == TENZZA_WIN_MAX_ROW_ID) {
                        outLo = uint64_t(int64_t(int32_t(bestRow)));
                    } else if (outIsVarchar) {
                        chosenRow = bestRow;
                    } else if (out->dtype == TENZZA_DTYPE_I128) {
                        SemI128 x = val.readI128(bestRow);
                        outLo = x.lo; outHi = uint64_t(x.hi);
                    } else {
                        outLo = val.readU64Raw(bestRow);
                    }
                }
            } else if (func == TENZZA_WIN_COUNT || func == TENZZA_WIN_COUNT_STAR) {
                uint64_t cnt = 0ull;
                if (excludeKind == 0u) {
                    cnt = prefCnt[limit - begin] - prefCnt[lower - begin];
                } else {
                    for (uint32_t k = lower; k < limit; ++k) {
                        if (isExcluded(k, excludeKind, pos, peer, peerEnd)) continue;
                        uint32_t src = idPtr[k];
                        if (filtered && !wBit(fValid, src)) continue;
                        if (func == TENZZA_WIN_COUNT && val.isNull(src)) continue;
                        ++cnt;
                    }
                }
                present = true;
                outLo = cnt;
            } else if (func == TENZZA_WIN_SUM_I128 || integerAvg) {
                auto emitSum = [&](SemI128 sum, uint64_t cnt) {
                    if (!cnt) return;
                    present = true;
                    if (integerAvg) {
                        outLo = std::bit_cast<uint64_t>(windowIntegerAverage(sum.lo, sum.hi, cnt, avgScale));
                    } else {
                        outLo = sum.lo;
                        outHi = uint64_t(sum.hi);
                    }
                };
                if (excludeKind == 0u && lower == begin) {
                    if (limit < runHi) { runHi = begin; runI128 = {0ull, 0ll}; runCnt = 0ull; }
                    while (runHi < limit) {
                        uint32_t src = idPtr[runHi++];
                        if (filtered && !wBit(fValid, src)) continue;
                        if (val.isNull(src)) continue;
                        SemI128 next{};
                        if (!tenzza::common::semantics::CheckedAddI128(runI128, val.readI128(src), next)) {
                            return TENZZA_WIN_ERR_OVERFLOW;
                        }
                        runI128 = next;
                        ++runCnt;
                    }
                    emitSum(runI128, runCnt);
                } else {
                    SemI128 sum{0ull, 0ll};
                    uint64_t cnt = 0ull;
                    for (uint32_t k = lower; k < limit; ++k) {
                        if (isExcluded(k, excludeKind, pos, peer, peerEnd)) continue;
                        uint32_t src = idPtr[k];
                        if (filtered && !wBit(fValid, src)) continue;
                        if (val.isNull(src)) continue;
                        SemI128 next{};
                        if (!tenzza::common::semantics::CheckedAddI128(sum, val.readI128(src), next)) {
                            return TENZZA_WIN_ERR_OVERFLOW;
                        }
                        sum = next;
                        ++cnt;
                    }
                    emitSum(sum, cnt);
                }
            } else if (func == TENZZA_WIN_SUM_F64 || func == TENZZA_WIN_AVG) {
                const bool discreteAvg = (func == TENZZA_WIN_AVG && out->dtype == TENZZA_DTYPE_I64);
                if (discreteAvg) {
                    SemI128 sum{0ull, 0ll};
                    uint64_t cnt = 0ull;
                    for (uint32_t k = lower; k < limit; ++k) {
                        if (isExcluded(k, excludeKind, pos, peer, peerEnd)) continue;
                        uint32_t src = idPtr[k];
                        if (filtered && !wBit(fValid, src)) continue;
                        if (val.isNull(src)) continue;
                        SemI128 next{};
                        if (!tenzza::common::semantics::CheckedAddI128(sum, val.readI128(src), next)) {
                            return TENZZA_WIN_ERR_OVERFLOW;
                        }
                        sum = next;
                        ++cnt;
                    }
                    if (cnt > 0ull) {
                        present = true;
                        int64_t avg = tenzza::runtime::temporal::AverageTicks(sum.lo, uint64_t(sum.hi), cnt);
                        outLo = uint64_t(avg);
                    }
                } else {
                    double sum = 0.0;
                    uint64_t cnt = 0ull;
                    if (excludeKind == 0u && lower == begin) {
                        if (limit < runHi) { runHi = begin; runF64 = 0.0; runCnt = 0ull; }
                        while (runHi < limit) {
                            uint32_t src = idPtr[runHi++];
                            if (filtered && !wBit(fValid, src)) continue;
                            if (val.isNull(src)) continue;
                            runF64 += val.readDouble(src);
                            ++runCnt;
                        }
                        sum = runF64;
                        cnt = runCnt;
                    } else {
                        for (uint32_t k = lower; k < limit; ++k) {
                            if (isExcluded(k, excludeKind, pos, peer, peerEnd)) continue;
                            uint32_t src = idPtr[k];
                            if (filtered && !wBit(fValid, src)) continue;
                            if (val.isNull(src)) continue;
                            sum += val.readDouble(src);
                            ++cnt;
                        }
                    }
                    if (cnt > 0ull) {
                        present = true;
                        double res = (func == TENZZA_WIN_AVG) ? (sum / double(cnt)) : sum;
                        if (out->dtype == TENZZA_DTYPE_F32) {
                            float f = float(res);
                            uint32_t u = 0u;
                            std::memcpy(&u, &f, 4u);
                            outLo = u;
                        } else {
                            std::memcpy(&outLo, &res, 8u);
                        }
                    }
                }
            } else if (func == TENZZA_WIN_AVG_TIME_TZ) {
                SemI128 sum{0ull, 0ll};
                uint64_t cnt = 0ull;
                for (uint32_t k = lower; k < limit; ++k) {
                    if (isExcluded(k, excludeKind, pos, peer, peerEnd)) continue;
                    uint32_t src = idPtr[k];
                    if (filtered && !wBit(fValid, src)) continue;
                    if (val.isNull(src)) continue;
                    int64_t utc = tenzza::runtime::temporal::NormalizeTimeTz(val.readU64Raw(src));
                    SemI128 next{};
                    SemI128 add{uint64_t(utc), utc < 0 ? -1ll : 0ll};
                    if (!tenzza::common::semantics::CheckedAddI128(sum, add, next)) {
                        return TENZZA_WIN_ERR_OVERFLOW;
                    }
                    sum = next;
                    ++cnt;
                }
                if (cnt > 0ull) {
                    present = true;
                    int64_t ticks = tenzza::runtime::temporal::AverageTicks(sum.lo, uint64_t(sum.hi), cnt);
                    outLo = tenzza::runtime::temporal::EncodeTimeTzUtc(ticks);
                }
            } else if (func == TENZZA_WIN_AVG_INTERVAL) {
                tenzza::runtime::temporal::IntervalSum isum{0, 0, 0};
                uint64_t cnt = 0ull;
                for (uint32_t k = lower; k < limit; ++k) {
                    if (isExcluded(k, excludeKind, pos, peer, peerEnd)) continue;
                    uint32_t src = idPtr[k];
                    if (filtered && !wBit(fValid, src)) continue;
                    if (val.isNull(src)) continue;
                    if (!tenzza::runtime::temporal::AddInterval(isum, val.readI128(src))) {
                        return TENZZA_WIN_ERR_INTERVAL_OVERFLOW;
                    }
                    ++cnt;
                }
                if (cnt > 0ull) {
                    SemI128 avg{};
                    if (!tenzza::runtime::temporal::AverageInterval(isum, cnt, avg)) {
                        return TENZZA_WIN_ERR_INTERVAL_OVERFLOW;
                    }
                    present = true;
                    outLo = avg.lo;
                    outHi = uint64_t(avg.hi);
                }
            }

            flags[row] = present ? 1u : 0u;
            if (outIsVarchar) {
                outSrcRows[row] = chosenRow;
            } else {
                writeFixedOut(*out, row, outLo, outHi);
            }
        }
        begin = stop;
    }

    if (outIsVarchar) {
        return gatherVarcharOut(val, outSrcRows, flags, count, *out);
    }
    return packValidMask(*out, count, flags);
}

} // namespace m8
