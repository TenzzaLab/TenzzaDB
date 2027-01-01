// SPDX-License-Identifier: Apache-2.0
// The quantile and ordered reduction changes are licensed under LicenseRef-MITNAR-1.0.
// Native Apple Silicon UMA implementation of tenzza_agg_eval_ext covering all 47
// TenzzaAggOpKind operations (including bit-exact DuckDB 1.3.0 HLL++ APPROX_COUNT_DISTINCT,
// PRODUCT, ENTROPY, Welford VAR/STDDEV/CORR/COVAR, Kahan FSUM/FAVG, QUANTILE_CONT/DISC,
// ARG_MIN/MAX[_NULL], SUM/AVG_DISTINCT, AVG_DISCRETE, AVG_TIMETZ, AVG_INTERVAL).
#include "common/semantics/ordered_float.hpp"
#include "common/semantics/quantile_wide.hpp"
#include "common/semantics/quantile_date.hpp"
#include "common/semantics/quantile_selection.hpp"
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include "common/hash_and_keys/hash_primitives.hpp"
#include "common/semantics/duckdb_semantics.hpp"
#include "runtime/temporal_average.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace m8 {
namespace {

namespace ordered_float = tenzza::common::ordered_float;
using SemI128 = tenzza::common::semantics::SignedI128;

inline bool bitValid(const uint64_t *bits, uint64_t r) {
    return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
}

inline size_t dtypeWidth(int32_t dt) {
    switch (dt) {
        case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 1u;
        case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
        case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
        case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 8u;
        case TENZZA_DTYPE_I128: return 16u;
        default: return 0u;
    }
}

inline bool isFloatDType(int32_t dt) {
    return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}

inline uint64_t splitMix64(uint64_t x) {
    return tenzza::common::hash::SplitMix64(x);
}

// ---------------------------------------------------------------------------
// Bit-exact DuckDB 1.3.0 HLL++ (p=6, m=64) hashing & Ertl cardinality estimator
// ---------------------------------------------------------------------------
constexpr uint32_t kHllP = 6u;
constexpr uint32_t kHllQ = 64u - kHllP; // 58
constexpr uint32_t kHllM = 1u << kHllP; // 64
constexpr double kHllAlpha = 0.721347520444481703680; // 1 / (2 log(2))

inline uint64_t duckDbMurmurHash64(uint64_t x) {
    return tenzza::common::hash::MurmurHash64(x);
}

inline uint64_t duckDbHashBytes(const uint8_t *ptr, uint32_t len) {
    return tenzza::common::hash::DuckDbHashBytes64(ptr, len);
}

inline double duckDbHllSigma(double x) {
    if (x == 1.0) return std::numeric_limits<double>::infinity();
    double zPrime = 0.0, y = 1.0, z = x;
    do {
        x *= x;
        zPrime = z;
        volatile double prod = x * y;
        z += prod;
        y += y;
    } while (zPrime != z);
    return z;
}

inline double duckDbHllTau(double x) {
    if (x == 0.0 || x == 1.0) return 0.0;
    double zPrime = 0.0, y = 1.0, z = 1.0 - x;
    do {
        x = std::sqrt(x);
        zPrime = z;
        y *= 0.5;
        double d = 1.0 - x;
        volatile double dsq = d * d;
        volatile double prod = dsq * y;
        z -= prod;
    } while (zPrime != z);
    return z / 3.0;
}

inline int64_t duckDbHllEstimate(const uint8_t regs[kHllM]) {
    uint32_t c[kHllQ + 2u]{};
    for (uint32_t i = 0u; i < kHllM; ++i) {
        if (regs[i] <= kHllQ + 1u) ++c[regs[i]];
    }
    const double dm = double(kHllM);
    double z = dm * duckDbHllTau((dm - double(c[kHllQ])) / dm);
    for (uint32_t k = kHllQ; k >= 1u; --k) {
        z += double(c[k]);
        z *= 0.5;
    }
    z += dm * duckDbHllSigma(double(c[0]) / dm);
    if (z <= 0.0 || !std::isfinite(z)) return 0ll;
    return int64_t(std::llround(kHllAlpha * dm * dm / z));
}

struct DevBuf {
    void *ptr = nullptr;
    ~DevBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t bytes) {
        if (ptr) { tenzza_device_free(ptr, 0); ptr = nullptr; }
        return !tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) && ptr != nullptr;
    }
};

struct ExtCol {
    TenzzaColumnView view{};
    std::shared_ptr<const void> pin;
    std::unique_ptr<DevBuf> exprData, exprValid;
    uint8_t valTransform = TENZZA_AGG_VAL_IDENTITY;
    bool isDict = false;
    bool isConstNull = false;

    int32_t initView(const TenzzaColumnView &src, uint8_t xform) {
        view = src;
        valTransform = xform;
        if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            auto p = m8::pinFixed(view);
            if (!p) return TENZZA_AGG_ERR_INVALID_ARG;
            view.d_indexed_row_ids = src.d_indexed_row_ids;
            view.indexed_allow_null_sentinel = src.indexed_allow_null_sentinel;
            if (src.d_indexed_row_ids) view.row_count = src.row_count;
            pin = std::move(p);
        } else if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                   src.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            auto vp = m8::pinVarchar(src);
            if (!vp) return TENZZA_AGG_ERR_INVALID_ARG;
            m8::fillVarcharView(*vp, view);
            view.d_indexed_row_ids = src.d_indexed_row_ids;
            view.indexed_allow_null_sentinel = src.indexed_allow_null_sentinel;
            if (src.d_indexed_row_ids) view.row_count = src.row_count;
            pin = std::move(vp);
        }
        isDict = (view.dtype == TENZZA_DTYPE_VARCHAR &&
                  view.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT);
        isConstNull = (view.storage_kind == TENZZA_STORAGE_FLAT && view.row_count == 1ull &&
                       view.has_nulls && !view.d_data && !view.d_offs && !view.d_valid_bits);
        if (view.storage_kind != TENZZA_STORAGE_FLAT && !isDict) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if (valTransform != TENZZA_AGG_VAL_IDENTITY && view.dtype != TENZZA_DTYPE_VARCHAR) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        return TENZZA_AGG_OK;
    }

    int32_t initExpr(const TenzzaExprProgramDesc *prog, const TenzzaTableDesc *tbl, uint8_t xform) {
        if (!prog || !tbl) return TENZZA_AGG_ERR_INVALID_ARG;
        if (prog->collation_is_non_binary) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (prog->output_dtype == TENZZA_DTYPE_VARCHAR || prog->output_dtype >= TENZZA_DTYPE_LIST) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        const uint64_t n = tbl->row_count;
        const size_t w = dtypeWidth(prog->output_dtype);
        if (!w) return TENZZA_AGG_ERR_UNSUPPORTED;
        exprData = std::make_unique<DevBuf>();
        exprValid = std::make_unique<DevBuf>();
        const size_t mw = (size_t(n) + 63u) / 64u;
        if (!exprData->alloc(std::max<size_t>(1u, size_t(n)) * w) ||
            !exprValid->alloc(std::max<size_t>(1u, mw) * 8u)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        TenzzaColumnView dst{};
        dst.dtype = prog->output_dtype;
        dst.storage_kind = TENZZA_STORAGE_FLAT;
        dst.row_count = n;
        dst.d_data = exprData->ptr;
        dst.d_valid_bits = static_cast<uint64_t *>(exprValid->ptr);
        if (n > 0ull) {
            int32_t rc = tenzza_expr_eval_vm(prog, tbl->cols, tbl->num_cols, nullptr, 0u, &dst, 0);
            if (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) return TENZZA_AGG_ERR_OVERFLOW;
            if (rc == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
            if (rc != TENZZA_EXPR_OK) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        return initView(dst, xform);
    }

    inline int32_t effDType() const {
        return (valTransform != TENZZA_AGG_VAL_IDENTITY) ? TENZZA_DTYPE_I64 : view.dtype;
    }

    inline bool resolveRow(uint64_t r, uint64_t &entryOut) const {
        if (isConstNull) return false;
        uint64_t rr = r;
        if (view.d_indexed_row_ids) {
            int32_t m = view.d_indexed_row_ids[r];
            if (m < 0) return false;
            rr = uint64_t(m);
        }
        if (!bitValid(view.d_valid_bits, rr)) return false;
        if (isDict) {
            uint32_t code = view.d_dict_codes[rr];
            if (code == UINT32_MAX || code >= view.dict_cardinality ||
                !bitValid(view.d_dict_valid_bits, code)) return false;
            entryOut = code;
        } else {
            entryOut = rr;
        }
        return true;
    }

    inline bool isValid(uint64_t r) const {
        uint64_t e = 0;
        return resolveRow(r, e);
    }

    inline bool readStr(uint64_t r, std::string_view &sv) const {
        uint64_t e = 0;
        if (!resolveRow(r, e)) return false;
        uint32_t o = view.d_offs[e];
        uint32_t l = view.d_lens ? view.d_lens[e] : (view.d_offs[e + 1u] - o);
        sv = std::string_view(l ? (static_cast<const char *>(view.d_data) + o) : "", l);
        return true;
    }

    inline bool readI128(uint64_t r, __int128 &outVal) const {
        if (valTransform != TENZZA_AGG_VAL_IDENTITY) {
            std::string_view sv;
            if (!readStr(r, sv)) return false;
            if (valTransform == TENZZA_AGG_VAL_VARCHAR_OCTET_LEN) {
                outVal = __int128(sv.size());
            } else {
                uint64_t cp = 0;
                for (unsigned char c : sv) if ((c & 0xC0u) != 0x80u) ++cp;
                outVal = __int128(cp);
            }
            return true;
        }
        uint64_t e = 0;
        if (!resolveRow(r, e)) return false;
        const auto *p = static_cast<const uint8_t *>(view.d_data);
        switch (view.dtype) {
            case TENZZA_DTYPE_BOOL: outVal = p[e] ? 1 : 0; return true;
            case TENZZA_DTYPE_I8: outVal = static_cast<const int8_t *>(view.d_data)[e]; return true;
            case TENZZA_DTYPE_I16: { int16_t v; std::memcpy(&v, p + e * 2u, 2u); outVal = v; return true; }
            case TENZZA_DTYPE_I32: { int32_t v; std::memcpy(&v, p + e * 4u, 4u); outVal = v; return true; }
            case TENZZA_DTYPE_I64: { int64_t v; std::memcpy(&v, p + e * 8u, 8u); outVal = v; return true; }
            case TENZZA_DTYPE_U8: outVal = p[e]; return true;
            case TENZZA_DTYPE_U16: { uint16_t v; std::memcpy(&v, p + e * 2u, 2u); outVal = v; return true; }
            case TENZZA_DTYPE_U32: { uint32_t v; std::memcpy(&v, p + e * 4u, 4u); outVal = v; return true; }
            case TENZZA_DTYPE_U64: { uint64_t v; std::memcpy(&v, p + e * 8u, 8u); outVal = __int128(v); return true; }
            case TENZZA_DTYPE_I128: {
                TenzzaI128 raw{};
                std::memcpy(&raw, p + e * 16u, 16u);
                outVal = (static_cast<__int128>(raw.hi) << 64u) | static_cast<unsigned __int128>(raw.lo);
                return true;
            }
            default: return false;
        }
    }

    inline bool readF64(uint64_t r, double &outVal) const {
        if (valTransform != TENZZA_AGG_VAL_IDENTITY) {
            __int128 iv = 0;
            if (!readI128(r, iv)) return false;
            outVal = double(iv);
            return true;
        }
        uint64_t e = 0;
        if (!resolveRow(r, e)) return false;
        const auto *p = static_cast<const uint8_t *>(view.d_data);
        switch (view.dtype) {
            case TENZZA_DTYPE_F32: { float v; std::memcpy(&v, p + e * 4u, 4u); outVal = double(v); return true; }
            case TENZZA_DTYPE_F64: { double v; std::memcpy(&v, p + e * 8u, 8u); outVal = v; return true; }
            case TENZZA_DTYPE_U64: { uint64_t v; std::memcpy(&v, p + e * 8u, 8u); outVal = double(v); return true; }
            default: {
                __int128 iv = 0;
                if (!readI128(r, iv)) return false;
                outVal = double(iv);
                return true;
            }
        }
    }

    inline bool readRaw16(uint64_t r, uint64_t &lo, int64_t &hi) const {
        uint64_t e = 0;
        if (!resolveRow(r, e)) return false;
        TenzzaI128 raw{};
        std::memcpy(&raw, static_cast<const uint8_t *>(view.d_data) + e * 16u, 16u);
        lo = raw.lo;
        hi = raw.hi;
        return true;
    }

    inline bool duckDbHashRow(uint64_t r, uint64_t &hOut) const {
        if (view.dtype == TENZZA_DTYPE_VARCHAR && valTransform == TENZZA_AGG_VAL_IDENTITY) {
            std::string_view sv;
            if (!readStr(r, sv)) return false;
            hOut = duckDbHashBytes(reinterpret_cast<const uint8_t *>(sv.data()), uint32_t(sv.size()));
            return true;
        }
        uint64_t e = 0;
        if (!resolveRow(r, e)) return false;
        const auto *p = static_cast<const uint8_t *>(view.d_data);
        switch (view.dtype) {
            case TENZZA_DTYPE_BOOL: {
                int8_t b = p[e] ? 1 : 0;
                hOut = duckDbMurmurHash64(uint64_t(uint32_t(int32_t(b))));
                return true;
            }
            case TENZZA_DTYPE_I8: {
                int8_t v = static_cast<const int8_t *>(view.d_data)[e];
                hOut = duckDbMurmurHash64(uint64_t(uint32_t(int32_t(v))));
                return true;
            }
            case TENZZA_DTYPE_I16: {
                int16_t v; std::memcpy(&v, p + e * 2u, 2u);
                hOut = duckDbMurmurHash64(uint64_t(uint32_t(int32_t(v))));
                return true;
            }
            case TENZZA_DTYPE_I32: {
                int32_t v; std::memcpy(&v, p + e * 4u, 4u);
                hOut = duckDbMurmurHash64(uint64_t(uint32_t(v)));
                return true;
            }
            case TENZZA_DTYPE_I64: {
                int64_t v; std::memcpy(&v, p + e * 8u, 8u);
                hOut = duckDbMurmurHash64(uint64_t(v));
                return true;
            }
            case TENZZA_DTYPE_U8: hOut = duckDbMurmurHash64(uint64_t(p[e])); return true;
            case TENZZA_DTYPE_U16: { uint16_t v; std::memcpy(&v, p + e * 2u, 2u); hOut = duckDbMurmurHash64(v); return true; }
            case TENZZA_DTYPE_U32: { uint32_t v; std::memcpy(&v, p + e * 4u, 4u); hOut = duckDbMurmurHash64(v); return true; }
            case TENZZA_DTYPE_U64: { uint64_t v; std::memcpy(&v, p + e * 8u, 8u); hOut = duckDbMurmurHash64(v); return true; }
            case TENZZA_DTYPE_I128: {
                TenzzaI128 v{}; std::memcpy(&v, p + e * 16u, 16u);
                hOut = duckDbMurmurHash64(v.lo) ^ duckDbMurmurHash64(uint64_t(v.hi));
                return true;
            }
            case TENZZA_DTYPE_F32: {
                float v; std::memcpy(&v, p + e * 4u, 4u);
                uint32_t bits = 0u;
                if (v == 0.0f) bits = 0u;
                else if (std::isnan(v)) bits = 0x7FC00000u;
                else std::memcpy(&bits, &v, 4u);
                hOut = duckDbMurmurHash64(uint64_t(bits));
                return true;
            }
            case TENZZA_DTYPE_F64: {
                double v; std::memcpy(&v, p + e * 8u, 8u);
                uint64_t bits = 0ull;
                if (v == 0.0) bits = 0ull;
                else if (std::isnan(v)) bits = 0x7FF8000000000000ull;
                else std::memcpy(&bits, &v, 8u);
                hOut = duckDbMurmurHash64(bits);
                return true;
            }
            default: return false;
        }
    }
};

// Canonical total order matching DuckDB 1.3.0 (non-null rows; NaN > +Inf, -0.0 == +0.0)
inline int cmpRowsNonNull(const ExtCol &col, uint64_t r0, uint64_t r1) {
    const int32_t dt = col.effDType();
    if (dt == TENZZA_DTYPE_VARCHAR) {
        std::string_view a, b;
        col.readStr(r0, a);
        col.readStr(r1, b);
        const size_t n = std::min(a.size(), b.size());
        if (n > 0u) {
            int c = std::memcmp(a.data(), b.data(), n);
            if (c != 0) return c < 0 ? -1 : 1;
        }
        return (a.size() > b.size()) - (a.size() < b.size());
    }
    if (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64) {
        double a = 0.0, b = 0.0;
        col.readF64(r0, a);
        col.readF64(r1, b);
        const bool na = std::isnan(a), nb = std::isnan(b);
        if (na || nb) return int(na) - int(nb);
        if (a == 0.0) a = 0.0;
        if (b == 0.0) b = 0.0;
        return (a > b) - (a < b);
    }
    if (dt == TENZZA_DTYPE_U64) {
        uint64_t e0 = 0, e1 = 0;
        col.resolveRow(r0, e0);
        col.resolveRow(r1, e1);
        uint64_t a = 0, b = 0;
        std::memcpy(&a, static_cast<const uint8_t *>(col.view.d_data) + e0 * 8u, 8u);
        std::memcpy(&b, static_cast<const uint8_t *>(col.view.d_data) + e1 * 8u, 8u);
        return (a > b) - (a < b);
    }
    __int128 a = 0, b = 0;
    col.readI128(r0, a);
    col.readI128(r1, b);
    return (a > b) - (a < b);
}

inline uint64_t canonicalRowHash(const ExtCol &col, uint64_t r) {
    uint64_t h = 0ull;
    if (!col.duckDbHashRow(r, h)) return 0x517cc1b727220a95ull;
    return splitMix64(h ^ 0x9e3779b97f4a7c15ull);
}

inline bool canonicalRowEq(const ExtCol &col, uint64_t r0, uint64_t r1) {
    const bool v0 = col.isValid(r0), v1 = col.isValid(r1);
    if (v0 != v1) return false;
    if (!v0) return true;
    return cmpRowsNonNull(col, r0, r1) == 0;
}

// Output writer helpers for caller-allocated TenzzaColumnView
inline void setOutBit(uint64_t *bits, uint64_t g) {
    if (bits) bits[g >> 6u] |= (1ull << (g & 63u));
}

inline void zeroOutSlot(void *data, int32_t dt, uint64_t g) {
    const size_t w = dtypeWidth(dt);
    if (data && w) std::memset(static_cast<uint8_t *>(data) + g * w, 0, w);
}

inline void writeIntOut(void *data, int32_t dt, uint64_t g, __int128 v) {
    auto *p = static_cast<uint8_t *>(data);
    switch (dt) {
        case TENZZA_DTYPE_BOOL: p[g] = (v != 0) ? 1u : 0u; break;
        case TENZZA_DTYPE_I8: { int8_t x = int8_t(v); std::memcpy(p + g, &x, 1u); break; }
        case TENZZA_DTYPE_U8: { uint8_t x = uint8_t(v); std::memcpy(p + g, &x, 1u); break; }
        case TENZZA_DTYPE_I16: { int16_t x = int16_t(v); std::memcpy(p + g * 2u, &x, 2u); break; }
        case TENZZA_DTYPE_U16: { uint16_t x = uint16_t(v); std::memcpy(p + g * 2u, &x, 2u); break; }
        case TENZZA_DTYPE_I32: { int32_t x = int32_t(v); std::memcpy(p + g * 4u, &x, 4u); break; }
        case TENZZA_DTYPE_U32: { uint32_t x = uint32_t(v); std::memcpy(p + g * 4u, &x, 4u); break; }
        case TENZZA_DTYPE_I64: { int64_t x = int64_t(v); std::memcpy(p + g * 8u, &x, 8u); break; }
        case TENZZA_DTYPE_U64: { uint64_t x = uint64_t(v); std::memcpy(p + g * 8u, &x, 8u); break; }
        case TENZZA_DTYPE_I128: {
            TenzzaI128 raw{uint64_t(static_cast<unsigned __int128>(v)),
                           int64_t(static_cast<unsigned __int128>(v) >> 64u)};
            std::memcpy(p + g * 16u, &raw, 16u);
            break;
        }
        case TENZZA_DTYPE_F32: { float x = float(double(v)); std::memcpy(p + g * 4u, &x, 4u); break; }
        case TENZZA_DTYPE_F64: { double x = double(v); std::memcpy(p + g * 8u, &x, 8u); break; }
        default: break;
    }
}

inline void writeF64Out(void *data, int32_t dt, uint64_t g, double v) {
    auto *p = static_cast<uint8_t *>(data);
    if (dt == TENZZA_DTYPE_F32) {
        float f = float(v);
        std::memcpy(p + g * 4u, &f, 4u);
    } else if (dt == TENZZA_DTYPE_F64) {
        std::memcpy(p + g * 8u, &v, 8u);
    } else {
        writeIntOut(data, dt, g, __int128(std::llround(v)));
    }
}

inline int32_t copyRowValuesToOut(const ExtCol &src, const std::vector<int32_t> &winRows,
                                  TenzzaColumnView &dst) {
    const uint64_t G = winRows.size();
    const size_t maskWords = (size_t(G) + 63u) / 64u;
    if (dst.d_valid_bits && maskWords) std::memset(dst.d_valid_bits, 0, maskWords * 8u);
    bool anyNull = false;

    if (dst.dtype == TENZZA_DTYPE_VARCHAR) {
        if (!dst.d_offs) return TENZZA_AGG_ERR_INVALID_ARG;
        const uint64_t capBytes = dst.byte_count;
        uint64_t totalBytes = 0ull;
        for (uint64_t g = 0; g < G; ++g) {
            std::string_view sv;
            if (winRows[g] >= 0 && src.readStr(uint64_t(winRows[g]), sv)) {
                totalBytes += sv.size();
            }
        }
        if (totalBytes > capBytes || totalBytes > 0xFFFFFFFEull) {
            return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        }
        auto *dp = static_cast<uint8_t *>(dst.d_data);
        uint32_t cur = 0u;
        for (uint64_t g = 0; g < G; ++g) {
            dst.d_offs[g] = cur;
            std::string_view sv;
            if (winRows[g] >= 0 && src.readStr(uint64_t(winRows[g]), sv)) {
                setOutBit(dst.d_valid_bits, g);
                if (dst.d_lens) dst.d_lens[g] = uint32_t(sv.size());
                if (!sv.empty()) {
                    if (!dp) return TENZZA_AGG_ERR_INVALID_ARG;
                    std::memcpy(dp + cur, sv.data(), sv.size());
                    cur += uint32_t(sv.size());
                }
            } else {
                anyNull = true;
                if (dst.d_lens) dst.d_lens[g] = 0u;
            }
        }
        dst.d_offs[G] = cur;
        dst.byte_count = totalBytes;
        dst.row_count = G;
        dst.has_nulls = anyNull ? 1u : 0u;
        return TENZZA_AGG_OK;
    }

    if (G > 0 && !dst.d_data) return TENZZA_AGG_ERR_INVALID_ARG;
    const size_t w = dtypeWidth(dst.dtype);
    if (!w) return TENZZA_AGG_ERR_UNSUPPORTED;
    for (uint64_t g = 0; g < G; ++g) {
        if (winRows[g] < 0) {
            anyNull = true;
            zeroOutSlot(dst.d_data, dst.dtype, g);
            continue;
        }
        const uint64_t r = uint64_t(winRows[g]);
        if (src.effDType() == dst.dtype && src.valTransform == TENZZA_AGG_VAL_IDENTITY) {
            uint64_t e = 0;
            if (!src.resolveRow(r, e)) {
                anyNull = true;
                zeroOutSlot(dst.d_data, dst.dtype, g);
            } else {
                setOutBit(dst.d_valid_bits, g);
                std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * w,
                            static_cast<const uint8_t *>(src.view.d_data) + e * w, w);
            }
        } else if (isFloatDType(dst.dtype)) {
            double v = 0.0;
            if (!src.readF64(r, v)) {
                anyNull = true;
                zeroOutSlot(dst.d_data, dst.dtype, g);
            } else {
                setOutBit(dst.d_valid_bits, g);
                writeF64Out(dst.d_data, dst.dtype, g, v);
            }
        } else {
            __int128 v = 0;
            if (!src.readI128(r, v)) {
                anyNull = true;
                zeroOutSlot(dst.d_data, dst.dtype, g);
            } else {
                setOutBit(dst.d_valid_bits, g);
                writeIntOut(dst.d_data, dst.dtype, g, v);
            }
        }
    }
    dst.row_count = G;
    dst.has_nulls = anyNull ? 1u : 0u;
    return TENZZA_AGG_OK;
}


inline bool checkedAddI128(__int128 a, __int128 b, __int128 &out) {
    return !__builtin_add_overflow(a, b, &out);
}

// ---------------------------------------------------------------------------
// Metal Compute Shader CSR Dispatch Descriptors & Helpers (agg.metal)
// ---------------------------------------------------------------------------
struct AggExtColDesc {
    uint64_t data, offs, lens, valid, codes, dictValid, indexedIds;
    uint32_t dtype, isDict, dictCard, isConstNull, valTransform, hasIndexed;
};

struct AggExtCsrCfg {
    uint32_t groups, workers, op, outDtype;
    uint32_t hasAggMask, hasOrd, allowNullVal, hasValidOut;
    AggExtColDesc valCol, ordCol;
};
static_assert(sizeof(AggExtColDesc) == 80u && sizeof(AggExtCsrCfg) == 192u);

inline bool aextResSpan(const void *p, uint64_t &a) { return !p || m8::resolveSpan(p, 1u, a); }

inline bool fillAggCol(const ExtCol &col, AggExtColDesc &o) {
    o = {};
    o.dtype = uint32_t(col.view.dtype);
    o.isDict = col.isDict ? 1u : 0u;
    o.dictCard = col.view.dict_cardinality;
    o.isConstNull = col.isConstNull ? 1u : 0u;
    o.valTransform = uint32_t(col.valTransform);
    o.hasIndexed = col.view.d_indexed_row_ids ? 1u : 0u;
    if (col.isConstNull) return true;
    return aextResSpan(col.view.d_data, o.data) && aextResSpan(col.view.d_offs, o.offs) &&
           aextResSpan(col.view.d_lens, o.lens) && aextResSpan(col.view.d_valid_bits, o.valid) &&
           (!col.isDict || aextResSpan(col.view.d_dict_codes, o.codes)) &&
           (!col.isDict || aextResSpan(col.view.d_dict_valid_bits, o.dictValid)) &&
           aextResSpan(col.view.d_indexed_row_ids, o.indexedIds);
}

inline uint32_t chooseCsrWorkers(uint64_t G, uint64_t totalRows) {
    if (G == 1ull && totalRows >= 256ull) return 256u;
    if (G <= 32ull && totalRows >= 256ull) return 32u;
    if (G <= 512ull && totalRows >= 512ull) return 4u;
    return 1u;
}

template <typename TrackFn>
bool tryGpuAggCsr(bool isWelford, uint64_t G, uint32_t workers, uint64_t maskWords,
                  const void *dGrpOffsets, const void *dGrpRows, const uint64_t *aggMask,
                  const AggExtCsrCfg &cfg, TenzzaColumnView &dst, int32_t &rcOut, TrackFn &&retrack) {
    uint64_t aA = 0ull, dA = 0ull, vA = 0ull;
    if (!aextResSpan(aggMask, aA) || !aextResSpan(dst.d_data, dA) || !aextResSpan(dst.d_valid_bits, vA)) return false;
    DevBuf anyNull, errBuf;
    if (!anyNull.alloc(4u) || !errBuf.alloc(4u)) { rcOut = TENZZA_AGG_ERR_DEVICE_ALLOC; return true; }
    const uint64_t nBlocks = (G * uint64_t(workers) + 255ull) / 256ull;
    bool ok = false;
    {
        m8::BatchScope batch;
        ok = (!dst.d_valid_bits || !maskWords || m8::fillZero(dst.d_valid_bits, size_t(maskWords) * 8u)) &&
             m8::fillZero(anyNull.ptr, 4u) && m8::fillZero(errBuf.ptr, 4u) && retrack();
        if (ok) {
            ok = isWelford
                ? m8::dispatchGroups("agg_ext_group_welford", nBlocks, 256u,
                                     {dGrpOffsets, dGrpRows, aggMask, dst.d_data, dst.d_valid_bits, anyNull.ptr, errBuf.ptr},
                                     &cfg, sizeof(cfg))
                : m8::dispatchGroups("agg_ext_group_basic", nBlocks, 256u,
                                     {dGrpOffsets, dGrpRows, aggMask, dst.d_data, dst.d_valid_bits, anyNull.ptr, errBuf.ptr},
                                     &cfg, sizeof(cfg));
        }
    }
    if (!ok || (m8::hasPendingWork() && !m8::flush())) { rcOut = TENZZA_AGG_ERR_KERNEL_LAUNCH; return true; }
    if (*static_cast<const uint32_t *>(errBuf.ptr) != 0u) { rcOut = TENZZA_AGG_ERR_OVERFLOW; return true; }
    dst.row_count = G;
    dst.has_nulls = (*static_cast<const uint32_t *>(anyNull.ptr) != 0u) ? 1u : 0u;
    rcOut = TENZZA_AGG_OK;
    return true;
}

} // namespace

int32_t evalAggExt(const TenzzaTableDesc *input, const TenzzaAggPlanDesc *plan,
                   const TenzzaAggExtSpec *extSpecs, TenzzaAggResultDesc *out, int32_t device) try {
    if (device || !input || !plan || !out) return TENZZA_AGG_ERR_INVALID_ARG;
    if (plan->num_keys > TENZZA_AGG_MAX_KEYS || plan->num_aggs == 0u ||
        plan->num_aggs > TENZZA_AGG_MAX_AGGS || (plan->num_keys && !plan->keys) ||
        !plan->aggs || !out->out_agg_cols || (input->num_cols && !input->cols)) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (input->row_count >= uint64_t(UINT32_MAX)) return TENZZA_AGG_ERR_OVERFLOW;

    // Validate keys & aggs fail-closed
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const auto &ks = plan->keys[k];
        if (ks.collation_is_non_binary) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (!ks.is_expr && ks.col_idx >= input->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
        if (ks.is_expr && !ks.expr_program_or_null) return TENZZA_AGG_ERR_INVALID_ARG;
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const auto &as = plan->aggs[a];
        const int32_t op = as.agg_op;
        if ((op < TENZZA_AGG_OP_COUNT_STAR || op > TENZZA_AGG_OP_AVG_INTERVAL) &&
            (op < TENZZA_AGG_OP_APPROX_COUNT_DISTINCT || op > TENZZA_AGG_OP_ENTROPY) &&
            !ordered_float::Supported(op)) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        if (as.collation_is_non_binary) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (as.val_transform > TENZZA_AGG_VAL_VARCHAR_OCTET_LEN) return TENZZA_AGG_ERR_INVALID_ARG;
        if (op != TENZZA_AGG_OP_COUNT_STAR) {
            if (as.has_expr_input) {
                if (!as.expr_input_or_null) return TENZZA_AGG_ERR_INVALID_ARG;
            } else if (as.value_col_idx >= input->num_cols) {
                return TENZZA_AGG_ERR_INVALID_ARG;
            }
        }
        if (op == TENZZA_AGG_OP_ARG_MIN || op == TENZZA_AGG_OP_ARG_MAX ||
            op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL ||
            op == TENZZA_AGG_OP_CORR || op == TENZZA_AGG_OP_COVAR_POP ||
            op == TENZZA_AGG_OP_COVAR_SAMP || ordered_float::Paired(op)) {
            if (!extSpecs) return TENZZA_AGG_ERR_INVALID_ARG;
            if (extSpecs[a].order_col_is_non_binary_collation) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
            if (extSpecs[a].order_col_idx >= input->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
        } else if (op == TENZZA_AGG_OP_QUANTILE_CONT || op == TENZZA_AGG_OP_QUANTILE_DISC) {
            if (!extSpecs) return TENZZA_AGG_ERR_INVALID_ARG;
            if (extSpecs[a].order_col_is_non_binary_collation) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
            const double q = extSpecs[a].quantile_q;
            if (std::isnan(q) || q < 0.0 || q > 1.0) return TENZZA_AGG_ERR_INVALID_ARG;
        }
    }

    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    // Resolve key columns
    std::vector<ExtCol> keyCols(plan->num_keys);
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const auto &ks = plan->keys[k];
        int32_t rc = ks.is_expr ? keyCols[k].initExpr(ks.expr_program_or_null, input, TENZZA_AGG_VAL_IDENTITY)
                                : keyCols[k].initView(input->cols[ks.col_idx], TENZZA_AGG_VAL_IDENTITY);
        if (rc != TENZZA_AGG_OK) return rc;
    }

    // Resolve agg value & order/x columns
    std::vector<ExtCol> valCols(plan->num_aggs);
    std::vector<ExtCol> ordCols(plan->num_aggs);
    std::vector<bool> hasOrdCol(plan->num_aggs, false);
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const auto &as = plan->aggs[a];
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            int32_t rc = as.has_expr_input
                             ? valCols[a].initExpr(as.expr_input_or_null, input, as.val_transform)
                             : valCols[a].initView(input->cols[as.value_col_idx], as.val_transform);
            if (rc != TENZZA_AGG_OK) return rc;
        }
        const int32_t op = as.agg_op;
        if (op == TENZZA_AGG_OP_ARG_MIN || op == TENZZA_AGG_OP_ARG_MAX ||
            op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL ||
            op == TENZZA_AGG_OP_CORR || op == TENZZA_AGG_OP_COVAR_POP ||
            op == TENZZA_AGG_OP_COVAR_SAMP || ordered_float::Paired(op)) {
            int32_t rc = ordCols[a].initView(input->cols[extSpecs[a].order_col_idx], TENZZA_AGG_VAL_IDENTITY);
            if (rc != TENZZA_AGG_OK) return rc;
            hasOrdCol[a] = true;
        }
    }

    const uint64_t N = input->row_count;
    const uint64_t *globalMask = plan->d_global_filter_bitmask_or_null;

    // Build groups
    uint64_t G = 0ull;
    std::vector<int32_t> repRows;
    std::vector<uint32_t> grpOffsets;
    std::vector<uint32_t> grpRows;
    int32_t execVariant = TENZZA_AGG_VARIANT_A0_TREE_RLE;

    if (plan->num_keys == 0u) {
        G = 1ull;
        if (out->capacity_groups < 1ull) {
            out->out_num_groups = 1ull;
            return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        }
        execVariant = TENZZA_AGG_VARIANT_A0_TREE_RLE;
        if (out->d_rep_row_ids_out) out->d_rep_row_ids_out[0] = UINT32_MAX;
        grpOffsets.assign(2u, 0u);
        grpRows.reserve(size_t(N));
        for (uint64_t r = 0u; r < N; ++r) {
            if (bitValid(globalMask, r)) grpRows.push_back(uint32_t(r));
        }
        grpOffsets[1] = uint32_t(grpRows.size());
    } else {
        execVariant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        const uint32_t nk = plan->num_keys;
        std::vector<uint32_t> rowGid(size_t(N), UINT32_MAX);
        // Open-addressing hash table mapping representative row -> gid
        size_t htCap = 64u;
        if (plan->ndv_hint > 16ull) {
            size_t want = size_t(std::min<uint64_t>(plan->ndv_hint * 2ull, std::max<uint64_t>(N * 2ull, 64ull)));
            while (htCap < want && htCap < (1u << 26)) htCap <<= 1u;
        }
        std::vector<uint32_t> htSlots(htCap, UINT32_MAX);
        std::vector<uint64_t> grpHashes;
        std::vector<uint32_t> grpCounts;

        auto rowKeyHash = [&](uint64_t r) -> uint64_t {
            uint64_t h = 0x9e3779b97f4a7c15ull;
            for (uint32_t k = 0u; k < nk; ++k) {
                h = splitMix64(h ^ canonicalRowHash(keyCols[k], r));
            }
            return h;
        };
        auto rowKeyEq = [&](uint64_t r0, uint64_t r1) -> bool {
            for (uint32_t k = 0u; k < nk; ++k) {
                if (!canonicalRowEq(keyCols[k], r0, r1)) return false;
            }
            return true;
        };
        auto rehash = [&]() {
            htCap <<= 1u;
            htSlots.assign(htCap, UINT32_MAX);
            const size_t mask = htCap - 1u;
            for (uint32_t g = 0u; g < repRows.size(); ++g) {
                size_t sl = size_t(grpHashes[g]) & mask;
                while (htSlots[sl] != UINT32_MAX) sl = (sl + 1u) & mask;
                htSlots[sl] = g;
            }
        };

        for (uint64_t r = 0u; r < N; ++r) {
            if (!bitValid(globalMask, r)) continue;
            const uint64_t h = rowKeyHash(r);
            if ((repRows.size() + 1u) * 2u >= htCap) rehash();
            const size_t mask = htCap - 1u;
            size_t sl = size_t(h) & mask;
            uint32_t found = UINT32_MAX;
            while (htSlots[sl] != UINT32_MAX) {
                const uint32_t g = htSlots[sl];
                if (grpHashes[g] == h && rowKeyEq(uint64_t(repRows[g]), r)) {
                    found = g;
                    break;
                }
                sl = (sl + 1u) & mask;
            }
            if (found == UINT32_MAX) {
                found = uint32_t(repRows.size());
                repRows.push_back(int32_t(r));
                grpHashes.push_back(h);
                grpCounts.push_back(0u);
                htSlots[sl] = found;
            }
            rowGid[r] = found;
            ++grpCounts[found];
        }

        G = repRows.size();
        if (G > out->capacity_groups) {
            out->out_num_groups = G;
            return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        }
        if (out->d_rep_row_ids_out) {
            for (uint64_t g = 0; g < G; ++g) out->d_rep_row_ids_out[g] = uint32_t(repRows[g]);
        }
        if (out->out_key_cols) {
            for (uint32_t k = 0u; k < nk; ++k) {
                int32_t krc = copyRowValuesToOut(keyCols[k], repRows, out->out_key_cols[k]);
                if (krc != TENZZA_AGG_OK) {
                    out->out_num_groups = G;
                    return krc;
                }
            }
        }
        // Build CSR of rows per group in original input row order
        grpOffsets.assign(size_t(G) + 1u, 0u);
        uint32_t cur = 0u;
        for (uint64_t g = 0; g < G; ++g) {
            grpOffsets[g] = cur;
            cur += grpCounts[g];
        }
        grpOffsets[G] = cur;
        grpRows.resize(cur);
        std::vector<uint32_t> cursor(grpOffsets.begin(), grpOffsets.begin() + size_t(G));
        for (uint64_t r = 0u; r < N; ++r) {
            const uint32_t g = rowGid[r];
            if (g != UINT32_MAX) grpRows[cursor[g]++] = uint32_t(r);
        }
    }

    out->out_num_groups = G;
    out->executed_variant = execVariant;
    out->spill_triggered = 0u;
    out->partitions_processed = 0u;

    const size_t maskWords = (size_t(G) + 63u) / 64u;

    // Upload group CSR once for GPU compute dispatch across all plan->num_aggs
    DevBuf dGrpOffsets, dGrpRows;
    bool hasGpuCsr = false;
    if (G > 0ull && G <= uint64_t(UINT32_MAX) &&
        dGrpOffsets.alloc((size_t(G) + 1u) * sizeof(uint32_t)) &&
        dGrpRows.alloc(std::max<size_t>(1u, grpRows.size()) * sizeof(uint32_t))) {
        std::memcpy(dGrpOffsets.ptr, grpOffsets.data(), (size_t(G) + 1u) * sizeof(uint32_t));
        if (!grpRows.empty()) std::memcpy(dGrpRows.ptr, grpRows.data(), grpRows.size() * sizeof(uint32_t));
        hasGpuCsr = true;
    }

    // Evaluate each aggregate column
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const auto &as = plan->aggs[a];
        const int32_t op = as.agg_op;
        const uint64_t *aggMask = as.has_filter_mask ? as.d_filter_bitmask_or_null : nullptr;
        TenzzaColumnView &dst = out->out_agg_cols[a];
        const ExtCol &vc = valCols[a];

        auto rowActive = [&](uint32_t r) -> bool {
            return bitValid(aggMask, r);
        };

        // Metal 4 GPU parallel block reduction fast-path for ungrouped (G == 1, N >= 4096)
        if (plan->num_keys == 0u && G == 1ull && N >= 4096ull && !as.has_expr_input &&
            as.val_transform == TENZZA_AGG_VAL_IDENTITY &&
            (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT ||
             op == TENZZA_AGG_OP_BIT_AND || op == TENZZA_AGG_OP_BIT_OR || op == TENZZA_AGG_OP_BIT_XOR ||
             op == TENZZA_AGG_OP_BOOL_AND || op == TENZZA_AGG_OP_BOOL_OR ||
             op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX ||
             op == TENZZA_AGG_OP_ARG_MIN || op == TENZZA_AGG_OP_ARG_MAX ||
             op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL)) {
            auto isGpuScal = [](int32_t dt) -> bool {
                return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL);
            };
            const bool isArgOp = (op == TENZZA_AGG_OP_ARG_MIN || op == TENZZA_AGG_OP_ARG_MAX ||
                                  op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL);
            const bool isMinMax = (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX);
            const bool valOkGpu = (op == TENZZA_AGG_OP_COUNT_STAR) ||
                                  (!vc.isDict && !vc.isConstNull && vc.view.storage_kind == TENZZA_STORAGE_FLAT &&
                                   !vc.view.d_indexed_row_ids && (isArgOp || op == TENZZA_AGG_OP_COUNT || isGpuScal(vc.view.dtype)));
            const bool ordOkGpu = !isArgOp ||
                                  (!ordCols[a].isDict && !ordCols[a].isConstNull &&
                                   ordCols[a].view.storage_kind == TENZZA_STORAGE_FLAT &&
                                   !ordCols[a].view.d_indexed_row_ids && isGpuScal(ordCols[a].view.dtype));
            if (valOkGpu && ordOkGpu) {
                struct ExtAggPart { uint64_t acc, cnt; uint32_t bestRow, pad; };
                struct ExtAggGpuCfg {
                    uint32_t rows, op, valDtype, ordDtype;
                    uint32_t hasValValid, hasOrdValid, hasGlobalMask, hasAggMask;
                    uint32_t isArg, allowNullVal, pad0, pad1;
                };
                uint32_t gop = 0u;
                if (op == TENZZA_AGG_OP_COUNT_STAR) gop = 0u;
                else if (op == TENZZA_AGG_OP_COUNT) gop = 1u;
                else if (op == TENZZA_AGG_OP_BIT_AND) gop = 2u;
                else if (op == TENZZA_AGG_OP_BIT_OR) gop = 3u;
                else if (op == TENZZA_AGG_OP_BIT_XOR) gop = 4u;
                else if (op == TENZZA_AGG_OP_BOOL_AND) gop = 5u;
                else if (op == TENZZA_AGG_OP_BOOL_OR) gop = 6u;
                else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_ARG_MIN || op == TENZZA_AGG_OP_ARG_MIN_NULL) gop = 7u;
                else gop = 8u;
                const uint32_t nBlocks = uint32_t(std::min<uint64_t>(256ull, (N + 255ull) / 256ull));
                DevBuf partBuf;
                if (partBuf.alloc(size_t(nBlocks) * sizeof(ExtAggPart))) {
                    ExtAggGpuCfg gcfg{};
                    gcfg.rows = uint32_t(N);
                    gcfg.op = gop;
                    gcfg.valDtype = (op == TENZZA_AGG_OP_COUNT_STAR) ? 0u : uint32_t(vc.view.dtype);
                    gcfg.ordDtype = isArgOp ? uint32_t(ordCols[a].view.dtype) : 0u;
                    gcfg.hasValValid = (op != TENZZA_AGG_OP_COUNT_STAR && vc.view.d_valid_bits != nullptr) ? 1u : 0u;
                    gcfg.hasOrdValid = (isArgOp && ordCols[a].view.d_valid_bits != nullptr) ? 1u : 0u;
                    gcfg.hasGlobalMask = (globalMask != nullptr) ? 1u : 0u;
                    gcfg.hasAggMask = (aggMask != nullptr) ? 1u : 0u;
                    gcfg.isArg = isArgOp ? 1u : 0u;
                    gcfg.allowNullVal = (op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL) ? 1u : 0u;
                    const void *vDataPtr = (op == TENZZA_AGG_OP_COUNT_STAR) ? nullptr : vc.view.d_data;
                    const void *vValPtr = (op == TENZZA_AGG_OP_COUNT_STAR) ? nullptr : vc.view.d_valid_bits;
                    const void *oDataPtr = isArgOp ? ordCols[a].view.d_data : nullptr;
                    const void *oValPtr = isArgOp ? ordCols[a].view.d_valid_bits : nullptr;
                    if (m8::dispatchGroupsRW("ext_agg_reduce_part", nBlocks, 256u,
                                             {vDataPtr, vValPtr, oDataPtr, oValPtr, globalMask, aggMask, partBuf.ptr},
                                             (1u << 6), &gcfg, sizeof(gcfg)) &&
                        m8::flush()) {
                        const auto *parts = static_cast<const ExtAggPart *>(partBuf.ptr);
                        uint64_t totCnt = 0ull, acc = (gop == 2u) ? ~0ull : ((gop == 5u) ? 1ull : ((gop == 7u) ? ~0ull : 0ull));
                        uint32_t bestRow = UINT32_MAX;
                        for (uint32_t b = 0u; b < nBlocks; ++b) {
                            if (parts[b].cnt == 0ull) continue;
                            if (totCnt == 0ull) {
                                acc = parts[b].acc;
                                bestRow = parts[b].bestRow;
                            } else if (gop == 2u) acc &= parts[b].acc;
                            else if (gop == 3u) acc |= parts[b].acc;
                            else if (gop == 4u) acc ^= parts[b].acc;
                            else if (gop == 5u) acc = (acc != 0ull && parts[b].acc != 0ull) ? 1ull : 0ull;
                            else if (gop == 6u) acc = (acc != 0ull || parts[b].acc != 0ull) ? 1ull : 0ull;
                            else if (gop == 7u || gop == 8u) {
                                bool take = (gop == 7u)
                                    ? (parts[b].acc < acc || (parts[b].acc == acc && parts[b].bestRow < bestRow))
                                    : (parts[b].acc > acc || (parts[b].acc == acc && parts[b].bestRow < bestRow));
                                if (take) { acc = parts[b].acc; bestRow = parts[b].bestRow; }
                            }
                            totCnt += parts[b].cnt;
                        }
                        if (gop == 0u || gop == 1u) {
                            writeIntOut(dst.d_data, dst.dtype, 0u, static_cast<__int128>(totCnt));
                            setOutBit(dst.d_valid_bits, 0u);
                            dst.row_count = 1ull;
                            dst.has_nulls = 0u;
                            continue;
                        }
                        if (gop >= 2u && gop <= 6u) {
                            if (totCnt > 0ull) {
                                const bool signedIn = (vc.view.dtype >= TENZZA_DTYPE_I8 && vc.view.dtype <= TENZZA_DTYPE_I64);
                                const __int128 outV = (gop >= 5u) ? static_cast<__int128>(acc ? 1 : 0)
                                                                  : (signedIn ? static_cast<__int128>(static_cast<int64_t>(acc))
                                                                              : static_cast<__int128>(static_cast<unsigned __int128>(acc)));
                                writeIntOut(dst.d_data, dst.dtype, 0u, outV);
                                setOutBit(dst.d_valid_bits, 0u);
                                dst.has_nulls = 0u;
                            } else {
                                zeroOutSlot(dst.d_data, dst.dtype, 0u);
                                dst.has_nulls = 1u;
                            }
                            dst.row_count = 1ull;
                            continue;
                        }
                        if (isMinMax || isArgOp) {
                            std::vector<int32_t> winners(1u, totCnt > 0ull ? int32_t(bestRow) : -1);
                            int32_t mrc = copyRowValuesToOut(vc, winners, dst);
                            if (mrc != TENZZA_AGG_OK) return mrc;
                            continue;
                        }
                    }
                }
            }
        }

        // Winner-row aggregates (FIRST, LAST, ANY_VALUE, ARG_MIN*, ARG_MAX*, MIN, MAX, QUANTILE_DISC)
        if (op == TENZZA_AGG_OP_FIRST || op == TENZZA_AGG_OP_LAST || op == TENZZA_AGG_OP_ANY_VALUE ||
            op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX ||
            op == TENZZA_AGG_OP_ARG_MIN || op == TENZZA_AGG_OP_ARG_MAX ||
            op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL) {
            std::vector<int32_t> winners(size_t(G), -1);
            const bool isArg = (op == TENZZA_AGG_OP_ARG_MIN || op == TENZZA_AGG_OP_ARG_MAX ||
                                op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL);
            const bool allowNullVal = (op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL);
            const bool isMax = (op == TENZZA_AGG_OP_MAX || op == TENZZA_AGG_OP_ARG_MAX ||
                                op == TENZZA_AGG_OP_ARG_MAX_NULL);
            const ExtCol &cmpCol = isArg ? ordCols[a] : vc;

            if (hasGpuCsr) {
                uint64_t aA = 0ull;
                AggExtCsrCfg gcfg{};
                gcfg.groups = uint32_t(G);
                gcfg.workers = chooseCsrWorkers(G, grpRows.size());
                gcfg.op = (op == TENZZA_AGG_OP_FIRST) ? 0u : ((op == TENZZA_AGG_OP_LAST) ? 1u
                        : ((op == TENZZA_AGG_OP_ANY_VALUE) ? 2u : ((op == TENZZA_AGG_OP_MIN) ? 3u
                        : ((op == TENZZA_AGG_OP_MAX) ? 4u : ((op == TENZZA_AGG_OP_ARG_MIN) ? 5u
                        : ((op == TENZZA_AGG_OP_ARG_MAX) ? 6u : ((op == TENZZA_AGG_OP_ARG_MIN_NULL) ? 7u : 8u)))))));
                gcfg.hasAggMask = aggMask ? 1u : 0u;
                gcfg.hasOrd = isArg ? 1u : 0u;
                gcfg.allowNullVal = allowNullVal ? 1u : 0u;
                DevBuf winBuf;
                auto retrack = [&]() { return fillAggCol(vc, gcfg.valCol) && (!isArg || fillAggCol(ordCols[a], gcfg.ordCol)); };
                if (aextResSpan(aggMask, aA) && retrack() && winBuf.alloc(size_t(G) * sizeof(int32_t))) {
                    const uint64_t nBlocks = (G * uint64_t(gcfg.workers) + 255ull) / 256ull;
                    bool okWin = false;
                    {
                        m8::BatchScope batch;
                        okWin = retrack() && m8::dispatchGroups("agg_ext_group_winners", nBlocks, 256u,
                                                                {dGrpOffsets.ptr, dGrpRows.ptr, aggMask, winBuf.ptr},
                                                                &gcfg, sizeof(gcfg));
                    }
                    if (okWin && m8::flush()) {
                        std::memcpy(winners.data(), winBuf.ptr, size_t(G) * sizeof(int32_t));
                        int32_t wrc = copyRowValuesToOut(vc, winners, dst);
                        if (wrc != TENZZA_AGG_OK) return wrc;
                        continue;
                    }
                }
            }

            for (uint64_t g = 0; g < G; ++g) {
                const uint32_t st = grpOffsets[g], en = grpOffsets[g + 1u];
                int32_t best = -1;
                for (uint32_t i = st; i < en; ++i) {
                    const uint32_t r = grpRows[i];
                    if (!rowActive(r)) continue;
                    if (op == TENZZA_AGG_OP_FIRST) {
                        best = int32_t(r);
                        break;
                    } else if (op == TENZZA_AGG_OP_LAST) {
                        best = int32_t(r);
                    } else if (op == TENZZA_AGG_OP_ANY_VALUE) {
                        if (vc.isValid(r)) { best = int32_t(r); break; }
                    } else {
                        if (!cmpCol.isValid(r)) continue;
                        if (isArg && !allowNullVal && !vc.isValid(r)) continue;
                        if (best < 0) {
                            best = int32_t(r);
                        } else {
                            int c = cmpRowsNonNull(cmpCol, r, uint64_t(best));
                            if (isMax ? (c > 0) : (c < 0)) best = int32_t(r);
                        }
                    }
                }
                winners[g] = best;
            }
            int32_t wrc = copyRowValuesToOut(vc, winners, dst);
            if (wrc != TENZZA_AGG_OK) return wrc;
            continue;
        }

        // Independent scalar quantiles start in original row order.
        auto orderQuantile = [&](std::vector<uint32_t> &vals) {
            const bool desc = extSpecs[a].quantile_desc != 0u;
            if (!isFloatDType(vc.effDType()) || tenzza::common::quantile::IsWindowFrame(extSpecs[a])) {
                std::sort(vals.begin(), vals.end(), [&](uint32_t r0, uint32_t r1) {
                    int c = cmpRowsNonNull(vc, r0, r1);
                    if (desc) c = -c;
                    return c != 0 ? (c < 0) : (r0 < r1);
                });
                return;
            }
            auto less = [&](uint32_t r0, uint32_t r1) {
                double l = 0.0, r = 0.0;
                vc.readF64(r0, l);
                vc.readF64(r1, r);
                return desc ? r < l : l < r;
            };
            const bool continuous = op == TENZZA_AGG_OP_QUANTILE_CONT;
            const auto rank = tenzza::common::quantile::Ranks(uint32_t(vals.size()), continuous, extSpecs[a]);
            tenzza::common::quantile::SelectHost(vals, 0u, rank, less);
        };

        if (op == TENZZA_AGG_OP_QUANTILE_DISC) {
            std::vector<int32_t> winners(size_t(G), -1);
            std::vector<uint32_t> vals;
            for (uint64_t g = 0; g < G; ++g) {
                vals.clear();
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    const uint32_t r = grpRows[i];
                    if (rowActive(r) && vc.isValid(r)) vals.push_back(r);
                }
                if (vals.empty()) continue;
                orderQuantile(vals);
                if (vals.size() >= tenzza::common::quantile::FirstOverflowCount(extSpecs[a])) return TENZZA_AGG_ERR_OVERFLOW;
                const uint32_t idx = tenzza::common::quantile::Index(uint32_t(vals.size()), extSpecs[a], true);
                winners[g] = int32_t(vals[idx]);
            }
            int32_t wrc = copyRowValuesToOut(vc, winners, dst);
            if (wrc != TENZZA_AGG_OK) return wrc;
            continue;
        }

        // Fixed-width scalar output aggregates
        if (G > 0 && !dst.d_data) return TENZZA_AGG_ERR_INVALID_ARG;

        // Metal GPU compute dispatch for grouped & ungrouped CSR aggregates
        if (hasGpuCsr && !ordered_float::Supported(op)) {
            if (op == TENZZA_AGG_OP_APPROX_COUNT_DISTINCT && as.val_transform == TENZZA_AGG_VAL_IDENTITY) {
                uint64_t aA = 0ull;
                AggExtCsrCfg gcfg{};
                gcfg.groups = uint32_t(G); gcfg.workers = 64u; gcfg.hasAggMask = aggMask ? 1u : 0u;
                DevBuf regsBuf;
                auto retrack = [&]() { return fillAggCol(vc, gcfg.valCol); };
                if (aextResSpan(aggMask, aA) && retrack() && regsBuf.alloc(size_t(G) * kHllM)) {
                    bool okHll = false;
                    {
                        m8::BatchScope batch;
                        okHll = retrack() && m8::dispatchGroups("agg_ext_group_hll", G, 64u,
                                                                {dGrpOffsets.ptr, dGrpRows.ptr, aggMask, regsBuf.ptr},
                                                                &gcfg, sizeof(gcfg));
                    }
                    if (okHll && m8::flush()) {
                        if (dst.d_valid_bits && maskWords) std::memset(dst.d_valid_bits, 0, maskWords * 8u);
                        const auto *allRegs = static_cast<const uint8_t *>(regsBuf.ptr);
                        for (uint64_t g = 0; g < G; ++g) {
                            writeIntOut(dst.d_data, dst.dtype, g, __int128(duckDbHllEstimate(allRegs + g * kHllM)));
                            setOutBit(dst.d_valid_bits, g);
                        }
                        dst.row_count = G; dst.has_nulls = 0u;
                        continue;
                    }
                }
            } else {
                uint32_t gOp = 0xFFFFFFFFu;
                bool isWelford = false, needFloatOut = false, seqOnly = false, needOrd = false;
                if (op == TENZZA_AGG_OP_COUNT_STAR) gOp = 0u;
                else if (op == TENZZA_AGG_OP_COUNT) gOp = 1u;
                else if (op == TENZZA_AGG_OP_SUM_I128) gOp = 2u;
                else if (op == TENZZA_AGG_OP_SUM_CHECKED_I128) { gOp = 3u; seqOnly = true; }
                else if (op == TENZZA_AGG_OP_AVG) { gOp = isFloatDType(vc.effDType()) ? 8u : 4u; needFloatOut = true; }
                else if (op == TENZZA_AGG_OP_AVG_CHECKED_I128) { gOp = 5u; needFloatOut = true; seqOnly = true; }
                else if (op == TENZZA_AGG_OP_AVG_DISCRETE) gOp = 6u;
                else if (op == TENZZA_AGG_OP_SUM_F64) { gOp = 7u; needFloatOut = true; }
                else if (op == TENZZA_AGG_OP_PRODUCT) { gOp = 9u; needFloatOut = true; }
                else if (op == TENZZA_AGG_OP_BIT_AND) gOp = 10u;
                else if (op == TENZZA_AGG_OP_BIT_OR) gOp = 11u;
                else if (op == TENZZA_AGG_OP_BIT_XOR) gOp = 12u;
                else if (op == TENZZA_AGG_OP_BOOL_AND) gOp = 13u;
                else if (op == TENZZA_AGG_OP_BOOL_OR) gOp = 14u;
                else if (op == TENZZA_AGG_OP_AVG_TIMETZ) gOp = 15u;
                else if (op == TENZZA_AGG_OP_AVG_INTERVAL) { gOp = 16u; seqOnly = true; }
                else if (op == TENZZA_AGG_OP_FSUM) { gOp = 17u; needFloatOut = true; seqOnly = true; }
                else if (op == TENZZA_AGG_OP_FAVG) { gOp = 18u; needFloatOut = true; seqOnly = true; }
                else if (op == TENZZA_AGG_OP_VAR_SAMP) { gOp = 0u; isWelford = true; needFloatOut = true; }
                else if (op == TENZZA_AGG_OP_VAR_POP) { gOp = 1u; isWelford = true; needFloatOut = true; }
                else if (op == TENZZA_AGG_OP_STDDEV_SAMP) { gOp = 2u; isWelford = true; needFloatOut = true; }
                else if (op == TENZZA_AGG_OP_STDDEV_POP) { gOp = 3u; isWelford = true; needFloatOut = true; }
                else if (op == TENZZA_AGG_OP_CORR) { gOp = 4u; isWelford = true; needFloatOut = true; needOrd = true; }
                else if (op == TENZZA_AGG_OP_COVAR_POP) { gOp = 5u; isWelford = true; needFloatOut = true; needOrd = true; }
                else if (op == TENZZA_AGG_OP_COVAR_SAMP) { gOp = 6u; isWelford = true; needFloatOut = true; needOrd = true; }

                if (gOp != 0xFFFFFFFFu && (!needFloatOut || isFloatDType(dst.dtype))) {
                    AggExtCsrCfg gcfg{};
                    gcfg.groups = uint32_t(G);
                    gcfg.workers = seqOnly ? 1u : chooseCsrWorkers(G, grpRows.size());
                    gcfg.op = gOp;
                    gcfg.outDtype = uint32_t(dst.dtype);
                    gcfg.hasAggMask = aggMask ? 1u : 0u;
                    gcfg.hasOrd = needOrd ? 1u : 0u;
                    gcfg.hasValidOut = dst.d_valid_bits ? 1u : 0u;
                    auto retrack = [&]() {
                        return (op == TENZZA_AGG_OP_COUNT_STAR || fillAggCol(vc, gcfg.valCol)) &&
                               (!needOrd || fillAggCol(ordCols[a], gcfg.ordCol));
                    };
                    if (retrack()) {
                        int32_t grc = TENZZA_AGG_OK;
                        if (tryGpuAggCsr(isWelford, G, gcfg.workers, maskWords, dGrpOffsets.ptr, dGrpRows.ptr, aggMask, gcfg, dst, grc, retrack)) {
                            if (grc != TENZZA_AGG_OK) return grc;
                            continue;
                        }
                    }
                }
            }
        }

        if (dst.d_valid_bits && maskWords) std::memset(dst.d_valid_bits, 0, maskWords * 8u);
        bool anyNull = false;

        if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
            for (uint64_t g = 0; g < G; ++g) {
                uint64_t cnt = 0ull;
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    const uint32_t r = grpRows[i];
                    if (!rowActive(r)) continue;
                    if (op == TENZZA_AGG_OP_COUNT && !vc.isValid(r)) continue;
                    ++cnt;
                }
                writeIntOut(dst.d_data, dst.dtype, g, __int128(cnt));
                setOutBit(dst.d_valid_bits, g);
            }
        } else if (op == TENZZA_AGG_OP_COUNT_DISTINCT || op == TENZZA_AGG_OP_ENTROPY ||
                   op == TENZZA_AGG_OP_SUM_DISTINCT || op == TENZZA_AGG_OP_AVG_DISTINCT ||
                   op == TENZZA_AGG_OP_AVG_DISTINCT_DISCRETE) {
            std::vector<uint32_t> vals;
            for (uint64_t g = 0; g < G; ++g) {
                vals.clear();
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    const uint32_t r = grpRows[i];
                    if (rowActive(r) && vc.isValid(r)) vals.push_back(r);
                }
                if (vals.empty()) {
                    if (op == TENZZA_AGG_OP_COUNT_DISTINCT) {
                        writeIntOut(dst.d_data, dst.dtype, g, 0);
                        setOutBit(dst.d_valid_bits, g);
                    } else if (op == TENZZA_AGG_OP_ENTROPY) {
                        writeF64Out(dst.d_data, dst.dtype, g, 0.0);
                        setOutBit(dst.d_valid_bits, g);
                    } else {
                        anyNull = true;
                        zeroOutSlot(dst.d_data, dst.dtype, g);
                    }
                    continue;
                }
                std::sort(vals.begin(), vals.end(), [&](uint32_t r0, uint32_t r1) {
                    return cmpRowsNonNull(vc, r0, r1) < 0;
                });
                if (op == TENZZA_AGG_OP_ENTROPY) {
                    const double nD = double(vals.size());
                    double ent = 0.0;
                    size_t i = 0u;
                    while (i < vals.size()) {
                        size_t j = i + 1u;
                        while (j < vals.size() && cmpRowsNonNull(vc, vals[i], vals[j]) == 0) ++j;
                        const double cD = double(j - i);
                        ent += (cD / nD) * std::log2(nD / cD);
                        i = j;
                    }
                    writeF64Out(dst.d_data, dst.dtype, g, ent);
                    setOutBit(dst.d_valid_bits, g);
                } else {
                    // Deduplicate
                    std::vector<uint32_t> uniq;
                    uniq.reserve(vals.size());
                    for (size_t i = 0u; i < vals.size(); ++i) {
                        if (i == 0u || cmpRowsNonNull(vc, vals[i - 1u], vals[i]) != 0) {
                            uniq.push_back(vals[i]);
                        }
                    }
                    if (op == TENZZA_AGG_OP_COUNT_DISTINCT) {
                        writeIntOut(dst.d_data, dst.dtype, g, __int128(uniq.size()));
                    } else if (op == TENZZA_AGG_OP_AVG_DISTINCT_DISCRETE) {
                        __int128 sum = 0;
                        for (uint32_t r : uniq) { __int128 v = 0; vc.readI128(r, v); sum += v; }
                        int64_t avg = tenzza::runtime::temporal::AverageTicks(
                            uint64_t(static_cast<unsigned __int128>(sum)),
                            uint64_t(static_cast<unsigned __int128>(sum) >> 64u),
                            uint64_t(uniq.size()));
                        writeIntOut(dst.d_data, dst.dtype, g, __int128(avg));
                    } else if (isFloatDType(vc.effDType())) {
                        double sum = 0.0;
                        for (uint32_t r : uniq) { double v = 0.0; vc.readF64(r, v); sum += v; }
                        writeF64Out(dst.d_data, dst.dtype, g,
                                    (op == TENZZA_AGG_OP_AVG_DISTINCT) ? (sum / double(uniq.size())) : sum);
                    } else {
                        __int128 sum = 0;
                        for (uint32_t r : uniq) { __int128 v = 0; vc.readI128(r, v); sum += v; }
                        if (op == TENZZA_AGG_OP_AVG_DISTINCT) {
                            writeF64Out(dst.d_data, dst.dtype, g, double(sum) / double(uniq.size()));
                        } else {
                            writeIntOut(dst.d_data, dst.dtype, g, sum);
                        }
                    }
                    setOutBit(dst.d_valid_bits, g);
                }
            }
        } else if (op == TENZZA_AGG_OP_APPROX_COUNT_DISTINCT) {
            for (uint64_t g = 0; g < G; ++g) {
                uint8_t regs[kHllM]{};
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    const uint32_t r = grpRows[i];
                    if (!rowActive(r)) continue;
                    uint64_t h = 0ull;
                    if (!vc.duckDbHashRow(r, h)) continue;
                    const uint32_t regIdx = uint32_t(h & (kHllM - 1u));
                    const uint64_t shifted = (h >> kHllP) | (1ull << kHllQ);
                    const uint8_t z = uint8_t(__builtin_ctzll(shifted) + 1);
                    if (z > regs[regIdx]) regs[regIdx] = z;
                }
                const int64_t est = duckDbHllEstimate(regs);
                writeIntOut(dst.d_data, dst.dtype, g, __int128(est));
                setOutBit(dst.d_valid_bits, g);
            }
        } else if (op == TENZZA_AGG_OP_PRODUCT) {
            for (uint64_t g = 0; g < G; ++g) {
                double prod = 1.0;
                uint64_t cnt = 0ull;
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    const uint32_t r = grpRows[i];
                    if (!rowActive(r)) continue;
                    double v = 0.0;
                    if (!vc.readF64(r, v)) continue;
                    prod *= v;
                    ++cnt;
                }
                if (cnt == 0ull) { anyNull = true; zeroOutSlot(dst.d_data, dst.dtype, g); }
                else { writeF64Out(dst.d_data, dst.dtype, g, prod); setOutBit(dst.d_valid_bits, g); }
            }
        } else if (op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                   op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG ||
                   op == TENZZA_AGG_OP_AVG_CHECKED_I128 || op == TENZZA_AGG_OP_AVG_DISCRETE) {
            const bool checked = (op == TENZZA_AGG_OP_SUM_CHECKED_I128 || op == TENZZA_AGG_OP_AVG_CHECKED_I128);
            const bool isFloat = (op == TENZZA_AGG_OP_SUM_F64) ||
                                 (op == TENZZA_AGG_OP_AVG && isFloatDType(vc.effDType()));
            for (uint64_t g = 0; g < G; ++g) {
                uint64_t cnt = 0ull;
                if (isFloat) {
                    double sum = 0.0;
                    for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                        const uint32_t r = grpRows[i];
                        double v = 0.0;
                        if (rowActive(r) && vc.readF64(r, v)) { sum += v; ++cnt; }
                    }
                    if (!cnt) { anyNull = true; zeroOutSlot(dst.d_data, dst.dtype, g); }
                    else {
                        writeF64Out(dst.d_data, dst.dtype, g, (op == TENZZA_AGG_OP_AVG) ? (sum / double(cnt)) : sum);
                        setOutBit(dst.d_valid_bits, g);
                    }
                } else {
                    __int128 sum = 0;
                    for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                        const uint32_t r = grpRows[i];
                        __int128 v = 0;
                        if (rowActive(r) && vc.readI128(r, v)) {
                            if (checked) {
                                if (!checkedAddI128(sum, v, sum)) return TENZZA_AGG_ERR_OVERFLOW;
                            } else {
                                sum += v;
                            }
                            ++cnt;
                        }
                    }
                    if (!cnt) { anyNull = true; zeroOutSlot(dst.d_data, dst.dtype, g); }
                    else {
                        if (op == TENZZA_AGG_OP_AVG_DISCRETE) {
                            int64_t avg = tenzza::runtime::temporal::AverageTicks(
                                uint64_t(static_cast<unsigned __int128>(sum)),
                                uint64_t(static_cast<unsigned __int128>(sum) >> 64u), cnt);
                            writeIntOut(dst.d_data, dst.dtype, g, __int128(avg));
                        } else if (op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
                            writeF64Out(dst.d_data, dst.dtype, g, double(sum) / double(cnt));
                        } else {
                            writeIntOut(dst.d_data, dst.dtype, g, sum);
                        }
                        setOutBit(dst.d_valid_bits, g);
                    }
                }
            }
        } else if (ordered_float::Supported(op) || op == TENZZA_AGG_OP_FSUM || op == TENZZA_AGG_OP_FAVG) {
            const bool direct = ordered_float::Supported(op), stats = ordered_float::Statistical(op);
            const bool paired = ordered_float::Paired(op);
            if (direct && (vc.effDType() != TENZZA_DTYPE_F64 || dst.dtype != TENZZA_DTYPE_F64 ||
                           (paired && ordCols[a].effDType() != TENZZA_DTYPE_F64) ||
                           as.val_transform != TENZZA_AGG_VAL_IDENTITY)) return TENZZA_AGG_ERR_UNSUPPORTED;
            for (uint64_t g = 0; g < G; ++g) {
                ordered_float::State fp{op == ordered_float::Product ? 1.0 : 0.0, 0.0};
                ordered_float::Statistics moments{};
                uint64_t cnt = 0ull;
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    if (!(i & 1023u) && m8::cancelled()) return TENZZA_ERR_CANCELLED;
                    const uint32_t r = grpRows[i];
                    double y = 0.0, x = 0.0;
                    if (!rowActive(r) || !vc.readF64(r, y) || (paired && !ordCols[a].readF64(r, x))) continue;
                    ++cnt;
                    if (stats) moments.Update(op, double(cnt), y, x);
                    else fp.Update(op, y);
                }
                if (stats) {
                    const auto result = moments.Finalize(op, double(cnt));
                    if (result.overflow) return TENZZA_AGG_ERR_OVERFLOW;
                    if (result.valid) setOutBit(dst.d_valid_bits, g);
                    else anyNull = true;
                    writeF64Out(dst.d_data, dst.dtype, g, result.value);
                } else if (!cnt) { anyNull = true; zeroOutSlot(dst.d_data, dst.dtype, g); }
                else {
                    const double res = direct ? fp.FinalizeOrdered(op, double(cnt))
                                              : fp.Finalize(op == TENZZA_AGG_OP_FAVG, double(cnt));
                    writeF64Out(dst.d_data, dst.dtype, g, direct ? res : tenzza::common::semantics::CanonicalizeF64(res));
                    setOutBit(dst.d_valid_bits, g);
                }
            }
        } else if (op == TENZZA_AGG_OP_AVG_TIMETZ) {
            for (uint64_t g = 0; g < G; ++g) {
                __int128 sum = 0;
                uint64_t cnt = 0ull;
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    const uint32_t r = grpRows[i];
                    __int128 raw = 0;
                    if (!rowActive(r) || !vc.readI128(r, raw)) continue;
                    sum += tenzza::runtime::temporal::NormalizeTimeTz(uint64_t(raw));
                    ++cnt;
                }
                if (!cnt) { anyNull = true; zeroOutSlot(dst.d_data, dst.dtype, g); }
                else {
                    int64_t ticks = tenzza::runtime::temporal::AverageTicks(
                        uint64_t(static_cast<unsigned __int128>(sum)),
                        uint64_t(static_cast<unsigned __int128>(sum) >> 64u), cnt);
                    uint64_t enc = tenzza::runtime::temporal::EncodeTimeTzUtc(ticks);
                    writeIntOut(dst.d_data, dst.dtype, g, __int128(int64_t(enc)));
                    setOutBit(dst.d_valid_bits, g);
                }
            }
        } else if (op == TENZZA_AGG_OP_AVG_INTERVAL) {
            for (uint64_t g = 0; g < G; ++g) {
                tenzza::runtime::temporal::IntervalSum sum{};
                uint64_t cnt = 0ull;
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    const uint32_t r = grpRows[i];
                    uint64_t lo = 0; int64_t hi = 0;
                    if (!rowActive(r) || !vc.readRaw16(r, lo, hi)) continue;
                    if (!tenzza::runtime::temporal::AddInterval(sum, SemI128{lo, hi})) {
                        return TENZZA_AGG_ERR_OVERFLOW;
                    }
                    ++cnt;
                }
                if (!cnt) { anyNull = true; zeroOutSlot(dst.d_data, dst.dtype, g); }
                else {
                    SemI128 outIv{};
                    if (!tenzza::runtime::temporal::AverageInterval(sum, cnt, outIv)) {
                        return TENZZA_AGG_ERR_OVERFLOW;
                    }
                    TenzzaI128 packed{outIv.lo, outIv.hi};
                    std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * 16u, &packed, 16u);
                    setOutBit(dst.d_valid_bits, g);
                }
            }
        } else if (op == TENZZA_AGG_OP_BOOL_AND || op == TENZZA_AGG_OP_BOOL_OR) {
            const bool isAnd = (op == TENZZA_AGG_OP_BOOL_AND);
            for (uint64_t g = 0; g < G; ++g) {
                uint64_t cnt = 0ull;
                bool acc = isAnd;
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    const uint32_t r = grpRows[i];
                    __int128 v = 0;
                    if (!rowActive(r) || !vc.readI128(r, v)) continue;
                    const bool b = (v != 0);
                    acc = isAnd ? (acc && b) : (acc || b);
                    ++cnt;
                }
                if (!cnt) { anyNull = true; zeroOutSlot(dst.d_data, dst.dtype, g); }
                else { writeIntOut(dst.d_data, dst.dtype, g, acc ? 1 : 0); setOutBit(dst.d_valid_bits, g); }
            }
        } else if (op == TENZZA_AGG_OP_BIT_AND || op == TENZZA_AGG_OP_BIT_OR || op == TENZZA_AGG_OP_BIT_XOR) {
            for (uint64_t g = 0; g < G; ++g) {
                uint64_t cnt = 0ull;
                unsigned __int128 acc = (op == TENZZA_AGG_OP_BIT_AND) ? ~static_cast<unsigned __int128>(0) : 0;
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    const uint32_t r = grpRows[i];
                    __int128 v = 0;
                    if (!rowActive(r) || !vc.readI128(r, v)) continue;
                    const unsigned __int128 uv = static_cast<unsigned __int128>(v);
                    if (op == TENZZA_AGG_OP_BIT_AND) acc &= uv;
                    else if (op == TENZZA_AGG_OP_BIT_OR) acc |= uv;
                    else acc ^= uv;
                    ++cnt;
                }
                if (!cnt) { anyNull = true; zeroOutSlot(dst.d_data, dst.dtype, g); }
                else { writeIntOut(dst.d_data, dst.dtype, g, static_cast<__int128>(acc)); setOutBit(dst.d_valid_bits, g); }
            }
        } else if (op == TENZZA_AGG_OP_VAR_SAMP || op == TENZZA_AGG_OP_VAR_POP ||
                   op == TENZZA_AGG_OP_STDDEV_SAMP || op == TENZZA_AGG_OP_STDDEV_POP) {
            const bool isSamp = (op == TENZZA_AGG_OP_VAR_SAMP || op == TENZZA_AGG_OP_STDDEV_SAMP);
            const bool isStd = (op == TENZZA_AGG_OP_STDDEV_SAMP || op == TENZZA_AGG_OP_STDDEV_POP);
            for (uint64_t g = 0; g < G; ++g) {
                uint64_t cnt = 0ull;
                double mean = 0.0, m2 = 0.0;
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    const uint32_t r = grpRows[i];
                    double x = 0.0;
                    if (!rowActive(r) || !vc.readF64(r, x)) continue;
                    ++cnt;
                    double d = x - mean;
                    mean += d / double(cnt);
                    m2 += d * (x - mean);
                }
                if (cnt == 0ull || (isSamp && cnt < 2ull)) {
                    anyNull = true;
                    zeroOutSlot(dst.d_data, dst.dtype, g);
                } else if (cnt == 1ull) {
                    double v = std::isfinite(mean) ? 0.0 : std::numeric_limits<double>::quiet_NaN();
                    writeF64Out(dst.d_data, dst.dtype, g, v);
                    setOutBit(dst.d_valid_bits, g);
                } else {
                    double v = m2 / double(isSamp ? (cnt - 1ull) : cnt);
                    if (v < 0.0 && v > -1e-12) v = 0.0;
                    writeF64Out(dst.d_data, dst.dtype, g, isStd ? std::sqrt(v) : v);
                    setOutBit(dst.d_valid_bits, g);
                }
            }
        } else if (op == TENZZA_AGG_OP_CORR || op == TENZZA_AGG_OP_COVAR_POP || op == TENZZA_AGG_OP_COVAR_SAMP) {
            const ExtCol &xc = ordCols[a];
            for (uint64_t g = 0; g < G; ++g) {
                uint64_t cnt = 0ull;
                double mx = 0.0, my = 0.0, m2x = 0.0, m2y = 0.0, cxy = 0.0;
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    const uint32_t r = grpRows[i];
                    double y = 0.0, x = 0.0;
                    if (!rowActive(r) || !vc.readF64(r, y) || !xc.readF64(r, x)) continue;
                    ++cnt;
                    double dx = x - mx, dy = y - my;
                    mx += dx / double(cnt);
                    my += dy / double(cnt);
                    double dx2 = x - mx, dy2 = y - my;
                    m2x += dx * dx2;
                    m2y += dy * dy2;
                    cxy += dx * dy2;
                }
                if (cnt == 0ull || (op == TENZZA_AGG_OP_COVAR_SAMP && cnt < 2ull)) {
                    anyNull = true;
                    zeroOutSlot(dst.d_data, dst.dtype, g);
                } else if (cnt == 1ull) {
                    double v = (op == TENZZA_AGG_OP_CORR || !std::isfinite(mx) || !std::isfinite(my))
                                   ? std::numeric_limits<double>::quiet_NaN() : 0.0;
                    writeF64Out(dst.d_data, dst.dtype, g, v);
                    setOutBit(dst.d_valid_bits, g);
                } else if (op == TENZZA_AGG_OP_CORR) {
                    if (!std::isfinite(m2x) || !std::isfinite(m2y) || !std::isfinite(cxy)) {
                        return TENZZA_AGG_ERR_OVERFLOW;
                    }
                    double denom = std::sqrt(m2x * m2y);
                    double r = (denom == 0.0 || !std::isfinite(denom))
                                   ? std::numeric_limits<double>::quiet_NaN()
                                   : (cxy / denom);
                    writeF64Out(dst.d_data, dst.dtype, g, r);
                    setOutBit(dst.d_valid_bits, g);
                } else {
                    double denom = double(op == TENZZA_AGG_OP_COVAR_SAMP ? (cnt - 1ull) : cnt);
                    writeF64Out(dst.d_data, dst.dtype, g, cxy / denom);
                    setOutBit(dst.d_valid_bits, g);
                }
            }
        } else if (op == TENZZA_AGG_OP_QUANTILE_CONT) {
            const double q = extSpecs[a].quantile_q;
            std::vector<uint32_t> vals;
            for (uint64_t g = 0; g < G; ++g) {
                vals.clear();
                for (uint32_t i = grpOffsets[g]; i < grpOffsets[g + 1u]; ++i) {
                    const uint32_t r = grpRows[i];
                    if (rowActive(r) && vc.isValid(r)) vals.push_back(r);
                }
                if (vals.empty()) {
                    anyNull = true;
                    zeroOutSlot(dst.d_data, dst.dtype, g);
                    continue;
                }
                orderQuantile(vals);
                const uint32_t n = uint32_t(vals.size());
                const double maxPos = double(n - 1u);
                const double rn = maxPos * q;
                const double frnD = std::floor(rn), crnD = std::ceil(rn);
                const uint32_t loOff = (frnD <= 0.0) ? 0u : ((frnD >= maxPos) ? (n - 1u) : uint32_t(frnD));
                const uint32_t hiOff = (crnD <= 0.0) ? 0u : ((crnD >= maxPos) ? (n - 1u) : uint32_t(crnD));
                const double frac = rn - double(loOff);
                if (tenzza::common::quantile::IsDate(extSpecs[a])) {
                    __int128 lo = 0, hi = 0;
                    int64_t micros = 0;
                    if (!vc.readI128(vals[loOff], lo) || !vc.readI128(vals[hiOff], hi) ||
                        !tenzza::common::quantile::InterpolateDate(static_cast<int32_t>(lo),
                                                                   static_cast<int32_t>(hi), frac, micros))
                        return TENZZA_AGG_ERR_INVALID_ARG;
                    writeIntOut(dst.d_data, dst.dtype, g, micros);
                } else if (vc.view.dtype == TENZZA_DTYPE_I128 &&
                           (dst.dtype == TENZZA_DTYPE_I128 || isFloatDType(dst.dtype))) {
                    SemI128 lo{}, hi{};
                    if (!vc.readRaw16(vals[loOff], lo.lo, lo.hi) ||
                        !vc.readRaw16(vals[hiOff], hi.lo, hi.hi)) return TENZZA_AGG_ERR_INVALID_ARG;
                    if (dst.dtype == TENZZA_DTYPE_I128) {
                        SemI128 result{};
                        if (!tenzza::common::quantile::InterpolateWideDecimal(lo, hi, frac, result))
                            return TENZZA_AGG_ERR_OVERFLOW;
                        const TenzzaI128 raw{result.lo, result.hi};
                        std::memcpy(static_cast<uint8_t *>(dst.d_data) + g * sizeof(raw), &raw, sizeof(raw));
                    } else {
                        writeF64Out(dst.d_data, dst.dtype, g, tenzza::common::quantile::InterpolateWide(lo, hi, frac));
                    }
                } else if (isFloatDType(dst.dtype)) {
                    double loV = 0.0, hiV = 0.0;
                    vc.readF64(vals[loOff], loV);
                    loV = (vc.view.dtype == TENZZA_DTYPE_F32)
                              ? double(tenzza::common::semantics::CanonicalizeNaNF32(float(loV)))
                              : tenzza::common::semantics::CanonicalizeNaNF64(loV);
                    if (loOff == hiOff || frac <= 0.0) {
                        writeF64Out(dst.d_data, dst.dtype, g, loV);
                    } else {
                        vc.readF64(vals[hiOff], hiV);
                        hiV = (vc.view.dtype == TENZZA_DTYPE_F32)
                                  ? double(tenzza::common::semantics::CanonicalizeNaNF32(float(hiV)))
                                  : tenzza::common::semantics::CanonicalizeNaNF64(hiV);
                        const double result = tenzza::common::quantile::InterpolateFloating(
                            loV, hiV, frac, dst.dtype == TENZZA_DTYPE_F32);
                        writeF64Out(dst.d_data, dst.dtype, g, result);
                    }
                } else {
                    __int128 loV = 0, hiV = 0;
                    vc.readI128(vals[loOff], loV);
                    if (loOff == hiOff || frac <= 0.0) {
                        writeIntOut(dst.d_data, dst.dtype, g, loV);
                    } else if (frac >= 1.0) {
                        vc.readI128(vals[hiOff], hiV);
                        writeIntOut(dst.d_data, dst.dtype, g, hiV);
                    } else {
                        vc.readI128(vals[hiOff], hiV);
                        if (tenzza::common::quantile::IsNarrowDecimal(extSpecs[a])) {
                            const auto v = tenzza::common::quantile::InterpolateDecimal(
                                static_cast<int64_t>(loV), static_cast<int64_t>(hiV), frac);
                            writeIntOut(dst.d_data, dst.dtype, g, v);
                        } else if (vc.view.dtype == TENZZA_DTYPE_I64 && dst.dtype == TENZZA_DTYPE_I64) {
                            const auto v = tenzza::common::quantile::InterpolateTimestamp(
                                static_cast<int64_t>(loV), static_cast<int64_t>(hiV), frac);
                            writeIntOut(dst.d_data, dst.dtype, g, v);
                        } else if (vc.view.dtype == TENZZA_DTYPE_U64 && dst.dtype == TENZZA_DTYPE_U64) {
                            const auto v = tenzza::common::quantile::InterpolateDistance(
                                static_cast<uint64_t>(loV), static_cast<uint64_t>(hiV), frac);
                            writeIntOut(dst.d_data, dst.dtype, g, v);
                        } else {
                            double interp = double(loV) + frac * double(hiV - loV);
                            writeIntOut(dst.d_data, dst.dtype, g, __int128(std::llround(interp)));
                        }
                    }
                }
                setOutBit(dst.d_valid_bits, g);
            }
        } else {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        dst.row_count = G;
        dst.has_nulls = anyNull ? 1u : 0u;
    }

    return TENZZA_AGG_OK;
} catch (...) {
    return TENZZA_AGG_ERR_DEVICE_ALLOC;
}

} // namespace m8
