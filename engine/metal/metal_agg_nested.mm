// SPDX-License-Identifier: Apache-2.0
// The quantile ranking changes are licensed under LicenseRef-MITNAR-1.0.
// Native Apple Silicon UMA implementation of:
//   - Nested column primitives: tenzza_prim_free_nested_column, tenzza_prim_gather_nested_column,
//     tenzza_prim_nested_encode_sort_key, tenzza_prim_hash_nested_column
//   - Tier-1 extended aggregates: tenzza_agg_free_nested_output, tenzza_agg_string_list_eval,
//     tenzza_agg_multi_quantile_mode_eval
#include "common/semantics/quantile_selection.hpp"
#include "common/semantics/quantile_list.hpp"
#include "common/semantics/duckdb_semantics.hpp"
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

inline bool bitValid(const uint64_t *bits, uint64_t r) {
    return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
}

inline size_t fixedWidth(int32_t dt) {
    switch (dt) {
        case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 1u;
        case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
        case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
        case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 8u;
        case TENZZA_DTYPE_I128: return 16u;
        default: return 0u;
    }
}

inline bool isNestedStorage(int32_t sk) {
    return sk == TENZZA_STORAGE_NESTED_LIST || sk == TENZZA_STORAGE_NESTED_STRUCT ||
           sk == TENZZA_STORAGE_NESTED_MAP || sk == TENZZA_STORAGE_FIXED_VECTOR;
}

inline void *devAlloc(size_t bytes) {
    void *ptr = nullptr;
    if (tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) != 0) return nullptr;
    return ptr;
}

inline uint64_t splitMix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31u);
}

// ---------------------------------------------------------------------------
// Recursive Nested Column View Resolution, Gather, Sort-Key Encode, and Hash
// ---------------------------------------------------------------------------

struct ResolvedScalar {
    TenzzaColumnView view{};
    std::shared_ptr<const void> pin;
    bool isDict = false;
    bool isConstNull = false;

    bool init(const TenzzaColumnView &src) {
        view = src;
        if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            auto p = m8::pinFixed(view);
            if (!p) return false;
            view.d_indexed_row_ids = src.d_indexed_row_ids;
            view.indexed_allow_null_sentinel = src.indexed_allow_null_sentinel;
            if (src.d_indexed_row_ids) view.row_count = src.row_count;
            pin = std::move(p);
        } else if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                   src.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            auto vp = m8::pinVarchar(src);
            if (!vp) return false;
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
        return (view.storage_kind == TENZZA_STORAGE_FLAT || isDict);
    }

    inline bool resolveRow(uint64_t r, uint64_t &eOut) const {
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
            eOut = code;
        } else {
            eOut = rr;
        }
        return true;
    }

    inline bool readStr(uint64_t r, std::string_view &sv) const {
        uint64_t e = 0;
        if (!resolveRow(r, e)) return false;
        uint32_t o = view.d_offs[e];
        uint32_t l = view.d_lens ? view.d_lens[e] : (view.d_offs[e + 1u] - o);
        sv = std::string_view(l ? (static_cast<const char *>(view.d_data) + o) : "", l);
        return true;
    }

    inline bool readF64(uint64_t r, double &outVal) const {
        uint64_t e = 0;
        if (!resolveRow(r, e)) return false;
        const auto *p = static_cast<const uint8_t *>(view.d_data);
        switch (view.dtype) {
            case TENZZA_DTYPE_BOOL: outVal = p[e] ? 1.0 : 0.0; return true;
            case TENZZA_DTYPE_I8: outVal = double(static_cast<const int8_t *>(view.d_data)[e]); return true;
            case TENZZA_DTYPE_I16: { int16_t v; std::memcpy(&v, p + e * 2u, 2u); outVal = double(v); return true; }
            case TENZZA_DTYPE_I32: { int32_t v; std::memcpy(&v, p + e * 4u, 4u); outVal = double(v); return true; }
            case TENZZA_DTYPE_I64: { int64_t v; std::memcpy(&v, p + e * 8u, 8u); outVal = double(v); return true; }
            case TENZZA_DTYPE_U8: outVal = double(p[e]); return true;
            case TENZZA_DTYPE_U16: { uint16_t v; std::memcpy(&v, p + e * 2u, 2u); outVal = double(v); return true; }
            case TENZZA_DTYPE_U32: { uint32_t v; std::memcpy(&v, p + e * 4u, 4u); outVal = double(v); return true; }
            case TENZZA_DTYPE_U64: { uint64_t v; std::memcpy(&v, p + e * 8u, 8u); outVal = double(v); return true; }
            case TENZZA_DTYPE_F32: { float v; std::memcpy(&v, p + e * 4u, 4u); outVal = double(v); return true; }
            case TENZZA_DTYPE_F64: { double v; std::memcpy(&v, p + e * 8u, 8u); outVal = v; return true; }
            case TENZZA_DTYPE_I128: {
                TenzzaI128 raw{}; std::memcpy(&raw, p + e * 16u, 16u);
                __int128 v = (static_cast<__int128>(raw.hi) << 64u) | static_cast<unsigned __int128>(raw.lo);
                outVal = double(v);
                return true;
            }
            default: return false;
        }
    }
};

inline int cmpScalarNonNull(const ResolvedScalar &col, uint64_t r0, uint64_t r1) {
    if (col.view.dtype == TENZZA_DTYPE_VARCHAR) {
        std::string_view a, b;
        col.readStr(r0, a);
        col.readStr(r1, b);
        const size_t n = std::min(a.size(), b.size());
        if (n) {
            int c = std::memcmp(a.data(), b.data(), n);
            if (c) return c < 0 ? -1 : 1;
        }
        return (a.size() > b.size()) - (a.size() < b.size());
    }
    if (col.view.dtype == TENZZA_DTYPE_F32 || col.view.dtype == TENZZA_DTYPE_F64) {
        double a = 0.0, b = 0.0;
        col.readF64(r0, a);
        col.readF64(r1, b);
        const bool na = std::isnan(a), nb = std::isnan(b);
        if (na || nb) return int(na) - int(nb);
        if (a == 0.0) a = 0.0;
        if (b == 0.0) b = 0.0;
        return (a > b) - (a < b);
    }
    uint64_t e0 = 0, e1 = 0;
    col.resolveRow(r0, e0);
    col.resolveRow(r1, e1);
    const auto *p = static_cast<const uint8_t *>(col.view.d_data);
    switch (col.view.dtype) {
        case TENZZA_DTYPE_BOOL:
        case TENZZA_DTYPE_U8: return (p[e0] > p[e1]) - (p[e0] < p[e1]);
        case TENZZA_DTYPE_I8: {
            int8_t a = int8_t(p[e0]), b = int8_t(p[e1]);
            return (a > b) - (a < b);
        }
        case TENZZA_DTYPE_I16: { int16_t a, b; std::memcpy(&a, p + e0 * 2u, 2u); std::memcpy(&b, p + e1 * 2u, 2u); return (a > b) - (a < b); }
        case TENZZA_DTYPE_U16: { uint16_t a, b; std::memcpy(&a, p + e0 * 2u, 2u); std::memcpy(&b, p + e1 * 2u, 2u); return (a > b) - (a < b); }
        case TENZZA_DTYPE_I32: { int32_t a, b; std::memcpy(&a, p + e0 * 4u, 4u); std::memcpy(&b, p + e1 * 4u, 4u); return (a > b) - (a < b); }
        case TENZZA_DTYPE_U32: { uint32_t a, b; std::memcpy(&a, p + e0 * 4u, 4u); std::memcpy(&b, p + e1 * 4u, 4u); return (a > b) - (a < b); }
        case TENZZA_DTYPE_I64: { int64_t a, b; std::memcpy(&a, p + e0 * 8u, 8u); std::memcpy(&b, p + e1 * 8u, 8u); return (a > b) - (a < b); }
        case TENZZA_DTYPE_U64: { uint64_t a, b; std::memcpy(&a, p + e0 * 8u, 8u); std::memcpy(&b, p + e1 * 8u, 8u); return (a > b) - (a < b); }
        case TENZZA_DTYPE_I128: {
            TenzzaI128 ra{}, rb{};
            std::memcpy(&ra, p + e0 * 16u, 16u);
            std::memcpy(&rb, p + e1 * 16u, 16u);
            if (ra.hi != rb.hi) return (ra.hi > rb.hi) ? 1 : -1;
            return (ra.lo > rb.lo) - (ra.lo < rb.lo);
        }
        default: return 0;
    }
}

void appendBeU64(std::vector<uint8_t> &buf, uint64_t v) {
    for (int s = 56; s >= 0; s -= 8) buf.push_back(uint8_t((v >> s) & 0xFFu));
}

void appendBeU32(std::vector<uint8_t> &buf, uint32_t v) {
    for (int s = 24; s >= 0; s -= 8) buf.push_back(uint8_t((v >> s) & 0xFFu));
}

int32_t encodeRowSortKeyRec(const TenzzaColumnView &col, uint64_t r, std::vector<uint8_t> &out, uint32_t depth);

int32_t encodeScalarSortKey(const ResolvedScalar &sc, uint64_t r, std::vector<uint8_t> &out) {
    uint64_t e = 0;
    if (!sc.resolveRow(r, e)) {
        out.push_back(0x02u); // NULL sorts LAST inside nested tuples/lists (matching DuckDB)
        return TENZZA_PRIM_OK;
    }
    out.push_back(0x01u);
    if (sc.view.dtype == TENZZA_DTYPE_VARCHAR) {
        std::string_view sv;
        sc.readStr(r, sv);
        for (unsigned char ch : sv) {
            if (ch == 0x00u) { out.push_back(0x00u); out.push_back(0xFFu); }
            else out.push_back(ch);
        }
        out.push_back(0x00u);
        out.push_back(0x00u);
        return TENZZA_PRIM_OK;
    }
    const auto *p = static_cast<const uint8_t *>(sc.view.d_data);
    switch (sc.view.dtype) {
        case TENZZA_DTYPE_BOOL: out.push_back(p[e] ? 1u : 0u); break;
        case TENZZA_DTYPE_U8: out.push_back(p[e]); break;
        case TENZZA_DTYPE_I8: out.push_back(uint8_t(p[e] ^ 0x80u)); break;
        case TENZZA_DTYPE_I16: {
            int16_t v; std::memcpy(&v, p + e * 2u, 2u);
            uint16_t u = uint16_t(v) ^ 0x8000u;
            out.push_back(uint8_t(u >> 8u)); out.push_back(uint8_t(u & 0xFFu));
            break;
        }
        case TENZZA_DTYPE_U16: {
            uint16_t u; std::memcpy(&u, p + e * 2u, 2u);
            out.push_back(uint8_t(u >> 8u)); out.push_back(uint8_t(u & 0xFFu));
            break;
        }
        case TENZZA_DTYPE_I32: {
            int32_t v; std::memcpy(&v, p + e * 4u, 4u);
            appendBeU32(out, uint32_t(v) ^ 0x80000000u);
            break;
        }
        case TENZZA_DTYPE_U32: {
            uint32_t u; std::memcpy(&u, p + e * 4u, 4u);
            appendBeU32(out, u);
            break;
        }
        case TENZZA_DTYPE_I64: {
            int64_t v; std::memcpy(&v, p + e * 8u, 8u);
            appendBeU64(out, uint64_t(v) ^ 0x8000000000000000ull);
            break;
        }
        case TENZZA_DTYPE_U64: {
            uint64_t u; std::memcpy(&u, p + e * 8u, 8u);
            appendBeU64(out, u);
            break;
        }
        case TENZZA_DTYPE_F32: {
            float f; std::memcpy(&f, p + e * 4u, 4u);
            uint32_t u = 0;
            if (std::isnan(f)) u = 0xFFFFFFFFu;
            else if (f == 0.0f) u = 0x80000000u;
            else {
                std::memcpy(&u, &f, 4u);
                u = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
            }
            appendBeU32(out, u);
            break;
        }
        case TENZZA_DTYPE_F64: {
            double d; std::memcpy(&d, p + e * 8u, 8u);
            uint64_t u = 0;
            if (std::isnan(d)) u = ~0ull;
            else if (d == 0.0) u = 0x8000000000000000ull;
            else {
                std::memcpy(&u, &d, 8u);
                u = (u & 0x8000000000000000ull) ? ~u : (u ^ 0x8000000000000000ull);
            }
            appendBeU64(out, u);
            break;
        }
        case TENZZA_DTYPE_I128: {
            TenzzaI128 raw{}; std::memcpy(&raw, p + e * 16u, 16u);
            appendBeU64(out, uint64_t(raw.hi) ^ 0x8000000000000000ull);
            appendBeU64(out, raw.lo);
            break;
        }
        default: return TENZZA_ERR_UNSUPPORTED;
    }
    return TENZZA_PRIM_OK;
}

int32_t encodeRowSortKeyRec(const TenzzaColumnView &col, uint64_t r, std::vector<uint8_t> &out, uint32_t depth) {
    if (depth > 32u) return TENZZA_ERR_UNSUPPORTED;
    if (!isNestedStorage(col.storage_kind)) {
        ResolvedScalar sc;
        if (!sc.init(col)) return TENZZA_ERR_UNSUPPORTED;
        return encodeScalarSortKey(sc, r, out);
    }
    if (!bitValid(col.d_valid_bits, r)) {
        out.push_back(0x02u);
        return TENZZA_PRIM_OK;
    }
    out.push_back(0x01u);
    if (col.storage_kind == TENZZA_STORAGE_NESTED_LIST || col.storage_kind == TENZZA_STORAGE_NESTED_MAP) {
        if (!col.d_offs || col.nested_num_children < 1u || !col.nested_children) return TENZZA_PRIM_ERR_INVALID_ARG;
        const uint32_t st = col.d_offs[r], en = col.d_offs[r + 1u];
        for (uint32_t i = st; i < en; ++i) {
            out.push_back(0x01u); // element present
            for (uint16_t c = 0u; c < col.nested_num_children; ++c) {
                int32_t rc = encodeRowSortKeyRec(col.nested_children[c], i, out, depth + 1u);
                if (rc != TENZZA_PRIM_OK) return rc;
            }
        }
        out.push_back(0x00u); // list terminator (shorter prefix sorts before longer)
        return TENZZA_PRIM_OK;
    }
    if (col.storage_kind == TENZZA_STORAGE_NESTED_STRUCT) {
        for (uint16_t c = 0u; c < col.nested_num_children; ++c) {
            int32_t rc = encodeRowSortKeyRec(col.nested_children[c], r, out, depth + 1u);
            if (rc != TENZZA_PRIM_OK) return rc;
        }
        return TENZZA_PRIM_OK;
    }
    if (col.storage_kind == TENZZA_STORAGE_FIXED_VECTOR) {
        const uint32_t dim = col.fixed_vec_dim;
        TenzzaColumnView elem{};
        elem.dtype = col.fixed_vec_elem_dtype;
        elem.storage_kind = TENZZA_STORAGE_FLAT;
        elem.d_data = col.d_data;
        elem.row_count = col.row_count * dim;
        ResolvedScalar sc;
        if (!sc.init(elem)) return TENZZA_ERR_UNSUPPORTED;
        for (uint32_t d = 0u; d < dim; ++d) {
            int32_t rc = encodeScalarSortKey(sc, r * dim + d, out);
            if (rc != TENZZA_PRIM_OK) return rc;
        }
        return TENZZA_PRIM_OK;
    }
    return TENZZA_ERR_UNSUPPORTED;
}

int32_t gatherNestedRec(const TenzzaColumnView &src, const int32_t *rowIds, uint64_t outRows,
                        uint8_t allowNullSentinel, TenzzaColumnView &dst, uint32_t depth) {
    if (depth > 32u) return TENZZA_ERR_UNSUPPORTED;
    dst = {};
    dst.dtype = src.dtype;
    dst.storage_kind = src.storage_kind;
    dst.row_count = outRows;
    dst.nested_schema_hash = src.nested_schema_hash;
    dst.fixed_vec_dim = src.fixed_vec_dim;
    dst.fixed_vec_elem_dtype = src.fixed_vec_elem_dtype;

    const size_t maskWords = (size_t(outRows) + 63u) / 64u;
    uint64_t *vbits = maskWords ? static_cast<uint64_t *>(devAlloc(maskWords * 8u)) : nullptr;
    if (maskWords && !vbits) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (vbits) std::memset(vbits, 0, maskWords * 8u);
    bool anyNull = false;

    if (!isNestedStorage(src.storage_kind)) {
        ResolvedScalar sc;
        if (!sc.init(src)) { if (vbits) tenzza_device_free(vbits, 0); return TENZZA_ERR_UNSUPPORTED; }
        dst.storage_kind = TENZZA_STORAGE_FLAT;
        if (sc.view.dtype == TENZZA_DTYPE_VARCHAR) {
            auto *offs = static_cast<uint32_t *>(devAlloc((size_t(outRows) + 1u) * 4u));
            auto *lens = static_cast<uint32_t *>(devAlloc(std::max<size_t>(1u, size_t(outRows)) * 4u));
            if (!offs || !lens) {
                if (vbits) tenzza_device_free(vbits, 0);
                if (offs) tenzza_device_free(offs, 0);
                if (lens) tenzza_device_free(lens, 0);
                return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            }
            uint64_t total = 0ull;
            std::vector<std::string_view> svs(static_cast<size_t>(outRows));
            for (uint64_t i = 0; i < outRows; ++i) {
                int32_t rid = rowIds ? rowIds[i] : int32_t(i);
                if (rid < 0) {
                    if (!allowNullSentinel) {
                        if (vbits) tenzza_device_free(vbits, 0);
                        tenzza_device_free(offs, 0); tenzza_device_free(lens, 0);
                        return TENZZA_PRIM_ERR_INVALID_ARG;
                    }
                    anyNull = true; lens[i] = 0u;
                } else if (uint64_t(rid) >= src.row_count) {
                    if (vbits) tenzza_device_free(vbits, 0);
                    tenzza_device_free(offs, 0); tenzza_device_free(lens, 0);
                    return TENZZA_PRIM_ERR_INVALID_ARG;
                } else if (sc.readStr(uint64_t(rid), svs[i])) {
                    vbits[i >> 6u] |= (1ull << (i & 63u));
                    lens[i] = uint32_t(svs[i].size());
                    total += svs[i].size();
                } else {
                    anyNull = true; lens[i] = 0u;
                }
            }
            if (total > 0xFFFFFFFEull) {
                if (vbits) tenzza_device_free(vbits, 0);
                tenzza_device_free(offs, 0); tenzza_device_free(lens, 0);
                return TENZZA_PRIM_ERR_OVERFLOW;
            }
            uint8_t *dp = total ? static_cast<uint8_t *>(devAlloc(size_t(total))) : nullptr;
            if (total && !dp) {
                if (vbits) tenzza_device_free(vbits, 0);
                tenzza_device_free(offs, 0); tenzza_device_free(lens, 0);
                return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            }
            uint32_t cur = 0u;
            for (uint64_t i = 0; i < outRows; ++i) {
                offs[i] = cur;
                if (lens[i]) {
                    std::memcpy(dp + cur, svs[i].data(), lens[i]);
                    cur += lens[i];
                }
            }
            offs[outRows] = cur;
            dst.d_data = dp;
            dst.d_offs = offs;
            dst.d_lens = lens;
            dst.byte_count = total;
            if (anyNull) { dst.d_valid_bits = vbits; dst.has_nulls = 1u; }
            else { if (vbits) tenzza_device_free(vbits, 0); dst.has_nulls = 0u; }
            return TENZZA_PRIM_OK;
        }
        const size_t w = fixedWidth(sc.view.dtype);
        if (!w) { if (vbits) tenzza_device_free(vbits, 0); return TENZZA_ERR_UNSUPPORTED; }
        auto *dp = outRows ? static_cast<uint8_t *>(devAlloc(size_t(outRows) * w)) : nullptr;
        if (outRows && !dp) { if (vbits) tenzza_device_free(vbits, 0); return TENZZA_PRIM_ERR_DEVICE_ALLOC; }
        if (outRows >= 4096ull && !sc.view.d_indexed_row_ids && sc.view.storage_kind == TENZZA_STORAGE_FLAT) {
            dst.d_data = dp;
            dst.d_valid_bits = vbits;
            dst.byte_count = outRows * w;
            int32_t grc = tenzza_prim_gather(&sc.view, rowIds, outRows, allowNullSentinel ? 1u : 0u, &dst, 0);
            if (grc == 0) {
                if (m8::hasPendingWork() && !m8::flush()) {
                    tenzza_device_free(dp, 0);
                    if (vbits) tenzza_device_free(vbits, 0);
                    dst.d_data = nullptr;
                    dst.d_valid_bits = nullptr;
                    return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                }
                if (!dst.has_nulls && vbits) {
                    tenzza_device_free(vbits, 0);
                    dst.d_valid_bits = nullptr;
                }
                return TENZZA_PRIM_OK;
            }
            dst.d_data = nullptr;
            dst.d_valid_bits = nullptr;
            if (grc == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) {
                tenzza_device_free(dp, 0);
                if (vbits) tenzza_device_free(vbits, 0);
                return TENZZA_PRIM_ERR_INVALID_ARG;
            }
        }
        const auto *sp = static_cast<const uint8_t *>(sc.view.d_data);
        for (uint64_t i = 0; i < outRows; ++i) {
            int32_t rid = rowIds ? rowIds[i] : int32_t(i);
            uint64_t e = 0;
            if (rid < 0) {
                if (!allowNullSentinel) {
                    if (vbits) tenzza_device_free(vbits, 0);
                    if (dp) tenzza_device_free(dp, 0);
                    return TENZZA_PRIM_ERR_INVALID_ARG;
                }
                anyNull = true; std::memset(dp + i * w, 0, w);
            } else if (uint64_t(rid) >= src.row_count) {
                if (vbits) tenzza_device_free(vbits, 0);
                if (dp) tenzza_device_free(dp, 0);
                return TENZZA_PRIM_ERR_INVALID_ARG;
            } else if (!sc.resolveRow(uint64_t(rid), e)) {
                anyNull = true; std::memset(dp + i * w, 0, w);
            } else {
                vbits[i >> 6u] |= (1ull << (i & 63u));
                std::memcpy(dp + i * w, sp + e * w, w);
            }
        }
        dst.d_data = dp;
        if (anyNull) { dst.d_valid_bits = vbits; dst.has_nulls = 1u; }
        else { if (vbits) tenzza_device_free(vbits, 0); dst.has_nulls = 0u; }
        return TENZZA_PRIM_OK;
    }

    if (src.storage_kind == TENZZA_STORAGE_NESTED_LIST || src.storage_kind == TENZZA_STORAGE_NESTED_MAP) {
        if (!src.d_offs && src.row_count > 0u) { if (vbits) tenzza_device_free(vbits, 0); return TENZZA_PRIM_ERR_INVALID_ARG; }
        auto *offs = static_cast<uint32_t *>(devAlloc((size_t(outRows) + 1u) * 4u));
        if (!offs) { if (vbits) tenzza_device_free(vbits, 0); return TENZZA_PRIM_ERR_DEVICE_ALLOC; }
        std::vector<int32_t> childIds;
        uint32_t cur = 0u;
        for (uint64_t i = 0; i < outRows; ++i) {
            offs[i] = cur;
            int32_t rid = rowIds ? rowIds[i] : int32_t(i);
            if (rid < 0) {
                if (!allowNullSentinel) {
                    if (vbits) tenzza_device_free(vbits, 0);
                    tenzza_device_free(offs, 0);
                    return TENZZA_PRIM_ERR_INVALID_ARG;
                }
                anyNull = true;
            } else if (uint64_t(rid) >= src.row_count) {
                if (vbits) tenzza_device_free(vbits, 0);
                tenzza_device_free(offs, 0);
                return TENZZA_PRIM_ERR_INVALID_ARG;
            } else if (!bitValid(src.d_valid_bits, uint64_t(rid))) {
                anyNull = true;
            } else {
                vbits[i >> 6u] |= (1ull << (i & 63u));
                const uint32_t s = src.d_offs[rid], e = src.d_offs[rid + 1u];
                for (uint32_t k = s; k < e; ++k) childIds.push_back(int32_t(k));
                cur += (e - s);
            }
        }
        offs[outRows] = cur;
        auto *children = new TenzzaColumnView[src.nested_num_children]{};
        dst.d_offs = offs;
        if (anyNull) { dst.d_valid_bits = vbits; dst.has_nulls = 1u; }
        else { if (vbits) tenzza_device_free(vbits, 0); dst.has_nulls = 0u; }
        dst.nested_num_children = src.nested_num_children;
        dst.nested_children = children;
        for (uint16_t c = 0u; c < src.nested_num_children; ++c) {
            int32_t crc = gatherNestedRec(src.nested_children[c],
                                          childIds.empty() ? nullptr : childIds.data(),
                                          childIds.size(), 0u, children[c], depth + 1u);
            if (crc != TENZZA_PRIM_OK) return crc;
        }
        return TENZZA_PRIM_OK;
    }

    if (src.storage_kind == TENZZA_STORAGE_NESTED_STRUCT) {
        std::vector<int32_t> childIds(size_t(outRows), -1);
        for (uint64_t i = 0; i < outRows; ++i) {
            int32_t rid = rowIds ? rowIds[i] : int32_t(i);
            if (rid < 0) {
                if (!allowNullSentinel) { if (vbits) tenzza_device_free(vbits, 0); return TENZZA_PRIM_ERR_INVALID_ARG; }
                anyNull = true;
                childIds[i] = -1;
            } else if (uint64_t(rid) >= src.row_count) {
                if (vbits) tenzza_device_free(vbits, 0);
                return TENZZA_PRIM_ERR_INVALID_ARG;
            } else if (!bitValid(src.d_valid_bits, uint64_t(rid))) {
                anyNull = true;
                childIds[i] = rid;
            } else {
                vbits[i >> 6u] |= (1ull << (i & 63u));
                childIds[i] = rid;
            }
        }
        auto *children = new TenzzaColumnView[src.nested_num_children]{};
        if (anyNull) { dst.d_valid_bits = vbits; dst.has_nulls = 1u; }
        else { if (vbits) tenzza_device_free(vbits, 0); dst.has_nulls = 0u; }
        dst.nested_num_children = src.nested_num_children;
        dst.nested_children = children;
        for (uint16_t c = 0u; c < src.nested_num_children; ++c) {
            int32_t crc = gatherNestedRec(src.nested_children[c],
                                          childIds.empty() ? nullptr : childIds.data(),
                                          outRows, allowNullSentinel, children[c], depth + 1u);
            if (crc != TENZZA_PRIM_OK) return crc;
        }
        return TENZZA_PRIM_OK;
    }

    if (src.storage_kind == TENZZA_STORAGE_FIXED_VECTOR) {
        const size_t ew = fixedWidth(src.fixed_vec_elem_dtype);
        const size_t stride = ew * size_t(src.fixed_vec_dim);
        if (!stride) { if (vbits) tenzza_device_free(vbits, 0); return TENZZA_ERR_UNSUPPORTED; }
        auto *dp = outRows ? static_cast<uint8_t *>(devAlloc(size_t(outRows) * stride)) : nullptr;
        if (outRows && !dp) { if (vbits) tenzza_device_free(vbits, 0); return TENZZA_PRIM_ERR_DEVICE_ALLOC; }
        const auto *sp = static_cast<const uint8_t *>(src.d_data);
        for (uint64_t i = 0; i < outRows; ++i) {
            int32_t rid = rowIds ? rowIds[i] : int32_t(i);
            if (rid < 0 || uint64_t(rid) >= src.row_count || !bitValid(src.d_valid_bits, uint64_t(rid))) {
                anyNull = true; std::memset(dp + i * stride, 0, stride);
            } else {
                vbits[i >> 6u] |= (1ull << (i & 63u));
                std::memcpy(dp + i * stride, sp + uint64_t(rid) * stride, stride);
            }
        }
        dst.d_data = dp;
        if (anyNull) { dst.d_valid_bits = vbits; dst.has_nulls = 1u; }
        else { if (vbits) tenzza_device_free(vbits, 0); dst.has_nulls = 0u; }
        return TENZZA_PRIM_OK;
    }

    if (vbits) tenzza_device_free(vbits, 0);
    return TENZZA_ERR_UNSUPPORTED;
}


int32_t emitEmptyVarchar(uint64_t numGroups, TenzzaColumnView *dst) {
    *dst = {};
    dst->dtype = TENZZA_DTYPE_VARCHAR;
    dst->storage_kind = TENZZA_STORAGE_FLAT;
    dst->row_count = numGroups;
    auto *offs = static_cast<uint32_t *>(devAlloc((size_t(numGroups) + 1u) * 4u));
    auto *lens = numGroups ? static_cast<uint32_t *>(devAlloc(size_t(numGroups) * 4u)) : nullptr;
    if (!offs || (numGroups && !lens)) {
        if (offs) tenzza_device_free(offs, 0);
        if (lens) tenzza_device_free(lens, 0);
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    std::memset(offs, 0, (size_t(numGroups) + 1u) * 4u);
    if (lens) std::memset(lens, 0, size_t(numGroups) * 4u);
    dst->d_offs = offs;
    dst->d_lens = lens;
    if (numGroups > 0ull) {
        const size_t mw = (size_t(numGroups) + 63u) / 64u;
        auto *vb = static_cast<uint64_t *>(devAlloc(mw * 8u));
        if (!vb) { tenzza_prim_free_nested_column(dst, 0); return TENZZA_AGG_ERR_DEVICE_ALLOC; }
        std::memset(vb, 0, mw * 8u);
        dst->d_valid_bits = vb;
        dst->has_nulls = 1u;
    }
    return TENZZA_AGG_OK;
}

int32_t emitEmptyList(const TenzzaColumnView &elemProto, uint64_t numGroups, TenzzaColumnView *dst) {
    *dst = {};
    dst->dtype = TENZZA_DTYPE_LIST;
    dst->storage_kind = TENZZA_STORAGE_NESTED_LIST;
    dst->row_count = numGroups;
    auto *offs = static_cast<uint32_t *>(devAlloc((size_t(numGroups) + 1u) * 4u));
    if (!offs) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    std::memset(offs, 0, (size_t(numGroups) + 1u) * 4u);
    dst->d_offs = offs;
    if (numGroups > 0ull) {
        const size_t mw = (size_t(numGroups) + 63u) / 64u;
        auto *vb = static_cast<uint64_t *>(devAlloc(mw * 8u));
        if (!vb) { tenzza_prim_free_nested_column(dst, 0); return TENZZA_AGG_ERR_DEVICE_ALLOC; }
        std::memset(vb, 0, mw * 8u);
        dst->d_valid_bits = vb;
        dst->has_nulls = 1u;
    }
    auto children = std::make_unique<TenzzaColumnView[]>(1u);
    int32_t crc = gatherNestedRec(elemProto, nullptr, 0ull, 0u, children[0], 0u);
    if (crc != TENZZA_PRIM_OK) {
        tenzza_prim_free_nested_column(dst, 0);
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    dst->nested_num_children = 1u;
    dst->nested_children = children.release();
    return TENZZA_AGG_OK;
}

} // namespace

// ---------------------------------------------------------------------------
// Exported Nested Column Primitives
// ---------------------------------------------------------------------------

extern "C" void tenzza_prim_free_nested_column(TenzzaColumnView *view, int32_t dev) {
    if (!view) return;
    if (view->nested_children) {
        auto *ch = const_cast<TenzzaColumnView *>(view->nested_children);
        for (uint16_t c = 0u; c < view->nested_num_children; ++c) {
            tenzza_prim_free_nested_column(&ch[c], dev);
        }
        delete[] ch;
    }
    if (view->d_data) tenzza_device_free(view->d_data, dev);
    if (view->d_offs) tenzza_device_free(view->d_offs, dev);
    if (view->d_lens) tenzza_device_free(view->d_lens, dev);
    if (view->d_valid_bits) tenzza_device_free(view->d_valid_bits, dev);
    if (view->d_dict_codes) tenzza_device_free(const_cast<uint32_t *>(view->d_dict_codes), dev);
    if (view->d_dict_valid_bits) tenzza_device_free(const_cast<uint64_t *>(view->d_dict_valid_bits), dev);
    *view = TenzzaColumnView{};
}

extern "C" int32_t tenzza_prim_gather_nested_column(const TenzzaColumnView *src, const int32_t *rowIds,
                                                    uint64_t outRows, uint8_t allowNullSentinel,
                                                    TenzzaColumnView *dstOut, int32_t dev) try {
    if (dev || !src || !dstOut) return TENZZA_PRIM_ERR_INVALID_ARG;
    *dstOut = TenzzaColumnView{};
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    int32_t rc = gatherNestedRec(*src, rowIds, outRows, allowNullSentinel, *dstOut, 0u);
    if (rc != TENZZA_PRIM_OK) tenzza_prim_free_nested_column(dstOut, dev);
    return rc;
} catch (...) {
    if (dstOut) tenzza_prim_free_nested_column(dstOut, dev);
    return TENZZA_PRIM_ERR_DEVICE_ALLOC;
}

extern "C" int32_t tenzza_prim_nested_encode_sort_key(const TenzzaColumnView *src,
                                                      TenzzaColumnView *dstOut, int32_t dev) try {
    if (dev || !src || !dstOut) return TENZZA_PRIM_ERR_INVALID_ARG;
    *dstOut = TenzzaColumnView{};
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    const uint64_t n = src->row_count;
    std::vector<uint8_t> bytes;
    std::vector<uint32_t> offs(size_t(n) + 1u, 0u);
    std::vector<uint32_t> lens(size_t(n), 0u);
    std::vector<uint8_t> tmp;
    const size_t mw = (size_t(n) + 63u) / 64u;
    std::vector<uint64_t> vbits(mw, 0ull);
    bool anyNull = false;

    for (uint64_t r = 0; r < n; ++r) {
        offs[r] = uint32_t(bytes.size());
        if (!bitValid(src->d_valid_bits, r)) {
            anyNull = true;
            lens[r] = 0u;
            continue;
        }
        vbits[r >> 6u] |= (1ull << (r & 63u));
        tmp.clear();
        int32_t rc = encodeRowSortKeyRec(*src, r, tmp, 0u);
        if (rc != TENZZA_PRIM_OK) return rc;
        if (bytes.size() + tmp.size() > 0xFFFFFFFEull) return TENZZA_PRIM_ERR_OVERFLOW;
        lens[r] = uint32_t(tmp.size());
        bytes.insert(bytes.end(), tmp.begin(), tmp.end());
    }
    offs[n] = uint32_t(bytes.size());

    dstOut->dtype = TENZZA_DTYPE_VARCHAR;
    dstOut->storage_kind = TENZZA_STORAGE_FLAT;
    dstOut->row_count = n;
    dstOut->byte_count = bytes.size();
    dstOut->d_offs = static_cast<uint32_t *>(devAlloc((size_t(n) + 1u) * 4u));
    dstOut->d_lens = n ? static_cast<uint32_t *>(devAlloc(size_t(n) * 4u)) : nullptr;
    dstOut->d_data = bytes.empty() ? nullptr : devAlloc(bytes.size());
    if (!dstOut->d_offs || (n && !dstOut->d_lens) || (!bytes.empty() && !dstOut->d_data)) {
        tenzza_prim_free_nested_column(dstOut, dev);
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }
    std::memcpy(dstOut->d_offs, offs.data(), (size_t(n) + 1u) * 4u);
    if (n) std::memcpy(dstOut->d_lens, lens.data(), size_t(n) * 4u);
    if (!bytes.empty()) std::memcpy(dstOut->d_data, bytes.data(), bytes.size());
    if (anyNull) {
        dstOut->d_valid_bits = static_cast<uint64_t *>(devAlloc(mw * 8u));
        if (!dstOut->d_valid_bits) { tenzza_prim_free_nested_column(dstOut, dev); return TENZZA_PRIM_ERR_DEVICE_ALLOC; }
        std::memcpy(dstOut->d_valid_bits, vbits.data(), mw * 8u);
        dstOut->has_nulls = 1u;
    }
    return TENZZA_PRIM_OK;
} catch (...) {
    if (dstOut) tenzza_prim_free_nested_column(dstOut, dev);
    return TENZZA_PRIM_ERR_DEVICE_ALLOC;
}

extern "C" int32_t tenzza_prim_hash_nested_column(const TenzzaColumnView *src, uint64_t *hashesOut,
                                                  int32_t dev) try {
    if (dev || !src) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (src->row_count > 0ull && !hashesOut) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (src->row_count == 0ull) return TENZZA_PRIM_OK;
    if (src->row_count >= 4096ull && src->row_count <= UINT32_MAX &&
        src->storage_kind == TENZZA_STORAGE_NESTED_STRUCT &&
        src->nested_num_children >= 1u && src->nested_num_children <= 8u && src->nested_children) {
        struct NestedFieldDesc { uint64_t data, valid; uint32_t dtype, pad; };
        struct NestedStructHashCfg { uint64_t parentValid; uint32_t rows, numFields; NestedFieldDesc fields[8]; };
        NestedStructHashCfg hcfg{};
        hcfg.rows = uint32_t(src->row_count);
        hcfg.numFields = src->nested_num_children;
        bool okStruct = true;
        if (src->d_valid_bits &&
            !m8::resolveSpan(src->d_valid_bits, ((src->row_count + 63ull) / 64ull) * 8ull, hcfg.parentValid)) {
            okStruct = false;
        }
        std::vector<ResolvedScalar> fPins(src->nested_num_children);
        for (uint16_t c = 0u; okStruct && c < src->nested_num_children; ++c) {
            const auto &ch = src->nested_children[c];
            if (isNestedStorage(ch.storage_kind) || ch.dtype == TENZZA_DTYPE_VARCHAR ||
                ch.d_indexed_row_ids || !fPins[c].init(ch) || fPins[c].isConstNull) {
                okStruct = false;
                break;
            }
            const size_t fw = fixedWidth(fPins[c].view.dtype);
            if (!fw || fPins[c].view.storage_kind != TENZZA_STORAGE_FLAT) { okStruct = false; break; }
            hcfg.fields[c].dtype = uint32_t(fPins[c].view.dtype);
            if (!m8::resolveSpan(fPins[c].view.d_data, size_t(hcfg.rows) * fw, hcfg.fields[c].data)) {
                okStruct = false;
                break;
            }
            if (fPins[c].view.d_valid_bits &&
                !m8::resolveSpan(fPins[c].view.d_valid_bits, ((size_t(hcfg.rows) + 63u) / 64u) * 8u, hcfg.fields[c].valid)) {
                okStruct = false;
                break;
            }
        }
        if (okStruct && m8::dispatch("nested_struct_hash", hcfg.rows, {hashesOut}, &hcfg, sizeof(hcfg)) &&
            m8::flush()) {
            return TENZZA_PRIM_OK;
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    std::vector<uint8_t> tmp;
    for (uint64_t r = 0; r < src->row_count; ++r) {
        tmp.clear();
        int32_t rc = encodeRowSortKeyRec(*src, r, tmp, 0u);
        if (rc != TENZZA_PRIM_OK) return rc;
        uint64_t h = 14695981039346656037ull;
        for (uint8_t b : tmp) h = (h ^ b) * 1099511628211ull;
        hashesOut[r] = splitMix64(h);
    }
    return TENZZA_PRIM_OK;
} catch (...) {
    return TENZZA_PRIM_ERR_DEVICE_ALLOC;
}

// ---------------------------------------------------------------------------
// Exported Tier-1 Extended Aggregates: STRING_AGG / LIST_AGG / MULTI_QUANTILE / MODE
// ---------------------------------------------------------------------------

extern "C" void tenzza_agg_free_nested_output(TenzzaColumnView *colView, int32_t dev) {
    tenzza_prim_free_nested_column(colView, dev);
}

extern "C" int32_t tenzza_agg_string_list_eval(const TenzzaStringListAggSpec *spec,
                                               TenzzaColumnView *dstOut, int32_t dev) try {
    if (dev || !spec || !dstOut || !spec->value_col) return TENZZA_AGG_ERR_INVALID_ARG;
    *dstOut = TenzzaColumnView{};
    if (spec->num_order_cols > TENZZA_AGG_MAX_ORDER_KEYS ||
        (spec->num_order_cols > 0u && !spec->order_cols)) return TENZZA_AGG_ERR_INVALID_ARG;
    if (spec->num_groups > 1ull && spec->row_count > 0ull && !spec->d_group_ids_or_null) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    const bool isList = (spec->is_list_output != 0u);
    if (!isList) {
        if (spec->value_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_AGG_ERR_INVALID_ARG;
        if (!spec->sep_is_null && spec->sep_len > 0u && !spec->h_sep_or_null) return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const uint64_t N = spec->row_count;
    const uint64_t G = spec->num_groups;
    if (G == 0ull || N == 0ull || (!isList && spec->sep_is_null)) {
        return isList ? emitEmptyList(*spec->value_col, G, dstOut) : emitEmptyVarchar(G, dstOut);
    }

    const bool valIsNested = isNestedStorage(spec->value_col->storage_kind);
    ResolvedScalar valScalar;
    TenzzaColumnView valEncoded{};
    bool hasValEncoded = false;
    auto cleanupValEnc = [&]() { if (hasValEncoded) tenzza_prim_free_nested_column(&valEncoded, 0); };
    if (valIsNested) {
        if (!isList) return TENZZA_AGG_ERR_INVALID_ARG;
        if (spec->is_distinct) {
            if (tenzza_prim_nested_encode_sort_key(spec->value_col, &valEncoded, 0) != TENZZA_PRIM_OK) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
            hasValEncoded = true;
            valScalar.init(valEncoded);
        }
    } else {
        if (!valScalar.init(*spec->value_col)) return TENZZA_AGG_ERR_UNSUPPORTED;
    }

    // Resolve optional order columns (encoding nested order cols if any)
    std::vector<ResolvedScalar> ordCols(spec->num_order_cols);
    std::vector<TenzzaColumnView> ordEncoded(spec->num_order_cols);
    std::vector<bool> hasOrdEnc(spec->num_order_cols, false);
    auto cleanupAll = [&]() {
        cleanupValEnc();
        for (uint32_t k = 0u; k < spec->num_order_cols; ++k) {
            if (hasOrdEnc[k]) tenzza_prim_free_nested_column(&ordEncoded[k], 0);
        }
    };
    for (uint32_t k = 0u; k < spec->num_order_cols; ++k) {
        if (isNestedStorage(spec->order_cols[k].storage_kind)) {
            if (tenzza_prim_nested_encode_sort_key(&spec->order_cols[k], &ordEncoded[k], 0) != TENZZA_PRIM_OK) {
                cleanupAll(); return TENZZA_AGG_ERR_UNSUPPORTED;
            }
            hasOrdEnc[k] = true;
            ordCols[k].init(ordEncoded[k]);
        } else if (!ordCols[k].init(spec->order_cols[k])) {
            cleanupAll(); return TENZZA_AGG_ERR_UNSUPPORTED;
        }
    }

    // Collect active rows per group
    const bool keepNulls = isList && (spec->preserve_null_elements != 0u);
    std::vector<std::vector<uint32_t>> grpRows(static_cast<size_t>(G));
    for (uint64_t r = 0; r < N; ++r) {
        if (!bitValid(spec->d_filter_bits_or_null, r)) continue;
        const uint32_t gid = spec->d_group_ids_or_null ? spec->d_group_ids_or_null[r] : 0u;
        if (gid >= G) {
            if (gid == UINT32_MAX) continue;
            cleanupAll(); return TENZZA_AGG_ERR_INVALID_ARG;
        }
        bool valOk = true;
        if (!keepNulls) {
            uint64_t tmpE = 0;
            valOk = valIsNested ? bitValid(spec->value_col->d_valid_bits, r) : valScalar.resolveRow(r, tmpE);
        }
        if (valOk) grpRows[gid].push_back(uint32_t(r));
    }

    auto cmpOrder = [&](uint32_t r0, uint32_t r1) -> bool {
        for (uint32_t k = 0u; k < spec->num_order_cols; ++k) {
            const uint32_t flags = spec->order_flags[k];
            const bool desc = (flags & TENZZA_ORDER_DESC) != 0u;
            const bool nullsLast = (flags & TENZZA_ORDER_NULLS_LAST) != 0u;
            uint64_t e0 = 0, e1 = 0;
            const bool v0 = ordCols[k].resolveRow(r0, e0);
            const bool v1 = ordCols[k].resolveRow(r1, e1);
            if (!v0 || !v1) {
                if (v0 != v1) return nullsLast ? v0 : v1;
                continue;
            }
            int c = cmpScalarNonNull(ordCols[k], r0, r1);
            if (c != 0) return desc ? (c > 0) : (c < 0);
        }
        return r0 < r1;
    };

    auto cmpValAsc = [&](uint32_t r0, uint32_t r1) -> int {
        uint64_t e0 = 0, e1 = 0;
        const bool v0 = valScalar.resolveRow(r0, e0);
        const bool v1 = valScalar.resolveRow(r1, e1);
        if (!v0 || !v1) return int(!v0) - int(!v1); // NULLS LAST
        return cmpScalarNonNull(valScalar, r0, r1);
    };

    for (uint64_t g = 0; g < G; ++g) {
        auto &rows = grpRows[g];
        if (rows.empty()) continue;
        if (spec->num_order_cols > 0u) {
            std::stable_sort(rows.begin(), rows.end(), cmpOrder);
        }
        if (spec->is_distinct) {
            if (spec->num_order_cols == 0u) {
                std::stable_sort(rows.begin(), rows.end(), [&](uint32_t a, uint32_t b) {
                    int c = cmpValAsc(a, b);
                    return c != 0 ? (c < 0) : (a < b);
                });
                std::vector<uint32_t> dedup;
                dedup.reserve(rows.size());
                for (size_t i = 0u; i < rows.size(); ++i) {
                    if (i == 0u || cmpValAsc(rows[i - 1u], rows[i]) != 0) dedup.push_back(rows[i]);
                }
                rows.swap(dedup);
            } else {
                // Keep earliest occurrence in sorted order!
                std::vector<uint32_t> idx(rows.size());
                for (size_t i = 0u; i < rows.size(); ++i) idx[i] = uint32_t(i);
                std::sort(idx.begin(), idx.end(), [&](uint32_t i0, uint32_t i1) {
                    int c = cmpValAsc(rows[i0], rows[i1]);
                    return c != 0 ? (c < 0) : (i0 < i1);
                });
                std::vector<uint8_t> keep(rows.size(), 0u);
                for (size_t k = 0u; k < idx.size(); ++k) {
                    if (k == 0u || cmpValAsc(rows[idx[k - 1u]], rows[idx[k]]) != 0) keep[idx[k]] = 1u;
                }
                std::vector<uint32_t> dedup;
                dedup.reserve(rows.size());
                for (size_t i = 0u; i < rows.size(); ++i) if (keep[i]) dedup.push_back(rows[i]);
                rows.swap(dedup);
            }
        }
    }

    if (!isList) {
        // STRING_AGG -> flat VARCHAR
        const std::string_view sep(spec->sep_len ? spec->h_sep_or_null : "", spec->sep_len);
        std::vector<uint8_t> bytes;
        auto *offs = static_cast<uint32_t *>(devAlloc((size_t(G) + 1u) * 4u));
        auto *lens = static_cast<uint32_t *>(devAlloc(size_t(G) * 4u));
        const size_t mw = (size_t(G) + 63u) / 64u;
        auto *vb = static_cast<uint64_t *>(devAlloc(mw * 8u));
        if (!offs || !lens || !vb) {
            if (offs) tenzza_device_free(offs, 0);
            if (lens) tenzza_device_free(lens, 0);
            if (vb) tenzza_device_free(vb, 0);
            cleanupAll(); return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        std::memset(vb, 0, mw * 8u);
        bool anyNull = false;
        for (uint64_t g = 0; g < G; ++g) {
            offs[g] = uint32_t(bytes.size());
            const auto &rows = grpRows[g];
            if (rows.empty()) {
                anyNull = true;
                lens[g] = 0u;
                continue;
            }
            vb[g >> 6u] |= (1ull << (g & 63u));
            const size_t startB = bytes.size();
            for (size_t i = 0u; i < rows.size(); ++i) {
                if (i > 0u && !sep.empty()) bytes.insert(bytes.end(), sep.begin(), sep.end());
                std::string_view sv;
                if (valScalar.readStr(rows[i], sv) && !sv.empty()) {
                    bytes.insert(bytes.end(), sv.begin(), sv.end());
                }
            }
            if (bytes.size() > 0xFFFFFFFEull) {
                tenzza_device_free(offs, 0); tenzza_device_free(lens, 0); tenzza_device_free(vb, 0);
                cleanupAll(); return TENZZA_AGG_ERR_OVERFLOW;
            }
            lens[g] = uint32_t(bytes.size() - startB);
        }
        offs[G] = uint32_t(bytes.size());
        void *dp = bytes.empty() ? nullptr : devAlloc(bytes.size());
        if (!bytes.empty() && !dp) {
            tenzza_device_free(offs, 0); tenzza_device_free(lens, 0); tenzza_device_free(vb, 0);
            cleanupAll(); return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (!bytes.empty()) std::memcpy(dp, bytes.data(), bytes.size());
        dstOut->dtype = TENZZA_DTYPE_VARCHAR;
        dstOut->storage_kind = TENZZA_STORAGE_FLAT;
        dstOut->row_count = G;
        dstOut->byte_count = bytes.size();
        dstOut->d_data = dp;
        dstOut->d_offs = offs;
        dstOut->d_lens = lens;
        if (anyNull) { dstOut->d_valid_bits = vb; dstOut->has_nulls = 1u; }
        else { tenzza_device_free(vb, 0); dstOut->has_nulls = 0u; }
        cleanupAll();
        return TENZZA_AGG_OK;
    }

    // LIST_AGG / ARRAY_AGG -> TENZZA_STORAGE_NESTED_LIST
    std::vector<int32_t> flatIds;
    auto *offs = static_cast<uint32_t *>(devAlloc((size_t(G) + 1u) * 4u));
    const size_t mw = (size_t(G) + 63u) / 64u;
    auto *vb = static_cast<uint64_t *>(devAlloc(mw * 8u));
    if (!offs || !vb) {
        if (offs) tenzza_device_free(offs, 0);
        if (vb) tenzza_device_free(vb, 0);
        cleanupAll(); return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    std::memset(vb, 0, mw * 8u);
    bool anyNull = false;
    for (uint64_t g = 0; g < G; ++g) {
        offs[g] = uint32_t(flatIds.size());
        const auto &rows = grpRows[g];
        if (rows.empty()) {
            anyNull = true;
            continue;
        }
        vb[g >> 6u] |= (1ull << (g & 63u));
        for (uint32_t r : rows) flatIds.push_back(int32_t(r));
    }
    offs[G] = uint32_t(flatIds.size());
    auto *children = new TenzzaColumnView[1]{};
    int32_t grc = gatherNestedRec(*spec->value_col, flatIds.empty() ? nullptr : flatIds.data(),
                                  flatIds.size(), 0u, children[0], 0u);
    cleanupAll();
    if (grc != TENZZA_PRIM_OK) {
        delete[] children;
        tenzza_device_free(offs, 0);
        tenzza_device_free(vb, 0);
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    dstOut->dtype = TENZZA_DTYPE_LIST;
    dstOut->storage_kind = TENZZA_STORAGE_NESTED_LIST;
    dstOut->row_count = G;
    dstOut->d_offs = offs;
    if (anyNull) { dstOut->d_valid_bits = vb; dstOut->has_nulls = 1u; }
    else { tenzza_device_free(vb, 0); dstOut->has_nulls = 0u; }
    dstOut->nested_num_children = 1u;
    dstOut->nested_children = children;
    return TENZZA_AGG_OK;
} catch (...) {
    if (dstOut) tenzza_prim_free_nested_column(dstOut, dev);
    return TENZZA_AGG_ERR_DEVICE_ALLOC;
}

namespace {

int32_t runningQuantile(const TenzzaMultiQuantileModeSpec &spec, const ResolvedScalar &col,
                        const tenzza::common::quantile::ListPlan &plan, TenzzaColumnView &dst) {
    namespace q = tenzza::common::quantile;
    if (spec.row_count > INT32_MAX || spec.value_col->row_count != spec.row_count)
        return TENZZA_AGG_ERR_INVALID_ARG;
    if (m8::cancelled()) return TENZZA_ERR_CANCELLED;
    const auto n = uint32_t(spec.row_count);
    auto value = [&](uint32_t row) {
        double result = 0;
        col.readF64(row, result);
        return result;
    };
    auto less = [&](uint32_t a, uint32_t b) {
        return plan.descending ? value(a) > value(b) : value(a) < value(b);
    };
    auto active = [&](uint32_t row) {
        uint64_t physical = 0;
        return bitValid(spec.d_filter_bits_or_null, row) && col.resolveRow(row, physical);
    };
    std::vector<uint32_t> rows;
    uint32_t flags = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (!(i & 1023u) && m8::cancelled()) return TENZZA_ERR_CANCELLED;
        if (!active(i)) continue;
        rows.push_back(i);
        flags |= q::SelectionFlags(value(i));
    }
    const uint32_t first = rows.empty() ? n : rows.front();
    const uint64_t total = plan.scalar ? n : uint64_t(n - first) * plan.count;
    if (rows.size() >= plan.overflow || total > UINT32_MAX) return TENZZA_AGG_ERR_OVERFLOW;
    const bool mutate = q::NeedsSelection(flags);
    std::vector<uint32_t> positions, counts;
    if (mutate) {
        rows.clear();
    } else {
        // Maintain active counts over the value order in a Fenwick tree.
        if (m8::cancelled()) return TENZZA_ERR_CANCELLED;
        std::sort(rows.begin(), rows.end(), less);
        if (m8::cancelled()) return TENZZA_ERR_CANCELLED;
        counts.resize(rows.size() + 1u);
        positions.resize(n);
        for (uint32_t k = 0; k < rows.size(); ++k) {
            if (!(k & 1023u) && m8::cancelled()) return TENZZA_ERR_CANCELLED;
            positions[rows[k]] = k + 1u;
        }
    }
    auto select = [&](uint32_t rank) {
        if (mutate) return rows[rank];
        uint32_t k = 0u;
        for (uint32_t step = 1u << 30u; step; step >>= 1u) {
            if (k + step < counts.size() && counts[k + step] <= rank) {
                k += step;
                rank -= counts[k];
            }
        }
        return rows[k];
    };
    const auto freeDevice = [](void *ptr) { tenzza_device_free(ptr, 0); };
    using Buffer = std::unique_ptr<void, decltype(freeDevice)>;
    auto children = std::make_unique<TenzzaColumnView[]>(plan.scalar ? 0u : 1u);
    const size_t width = fixedWidth(plan.child);
    Buffer data(total ? devAlloc(total * width) : nullptr, freeDevice);
    Buffer offsets(plan.scalar ? nullptr : devAlloc((size_t(n) + 1u) * 4u), freeDevice);
    Buffer mask(first ? devAlloc(((size_t(n) + 63u) / 64u) * 8u) : nullptr, freeDevice);
    if ((total && !data) || (!plan.scalar && !offsets) || (first && !mask))
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    if (mask) std::memset(mask.get(), 0, ((size_t(n) + 63u) / 64u) * 8u);
    if (first && plan.scalar) std::memset(data.get(), 0, first * width);
    auto *offs = static_cast<uint32_t *>(offsets.get());
    if (offs) std::fill_n(offs, first + 1u, 0u);
    uint32_t size = 0;
    for (uint32_t i = first; i < n; ++i) {
        if (m8::cancelled()) return TENZZA_ERR_CANCELLED;
        if (active(i)) {
            ++size;
            if (mutate) rows.push_back(i);
            else for (uint32_t k = positions[i]; k < counts.size(); k += k & -k) ++counts[k];
        }
        if (mask) static_cast<uint64_t *>(mask.get())[i / 64u] |= uint64_t(1) << (i % 64u);
        if (offs) offs[i + 1u] = (i + 1u - first) * plan.count;
        uint32_t begin = 0u;
        for (uint32_t j = 0; j < plan.count; ++j) {
            if (j && (mutate || !(j & 255u)) && m8::cancelled()) return TENZZA_ERR_CANCELLED;
            const auto point = plan.order[j];
            const auto rank = q::Ranks(size, plan.continuous, plan.ranks[point]);
            if (mutate) q::SelectHost(rows, begin <= rank.lo ? begin : 0u, rank, less);
            const double result = q::InterpolateFloating(value(select(rank.lo)), value(select(rank.hi)),
                                                         rank.fraction, plan.child == TENZZA_DTYPE_F32);
            const uint32_t index = plan.scalar ? i : offs[i] + point;
            if (plan.child == TENZZA_DTYPE_F32) static_cast<float *>(data.get())[index] = float(result);
            else static_cast<double *>(data.get())[index] = result;
            begin = rank.lo;
        }
    }
    if (m8::cancelled()) return TENZZA_ERR_CANCELLED;
    auto &payload = plan.scalar ? dst : children[0];
    payload.dtype = plan.child;
    payload.storage_kind = TENZZA_STORAGE_FLAT;
    payload.row_count = total;
    payload.d_data = data.release();
    if (!plan.scalar) {
        dst.dtype = TENZZA_DTYPE_LIST;
        dst.storage_kind = TENZZA_STORAGE_NESTED_LIST;
        dst.row_count = n;
        dst.d_offs = static_cast<uint32_t *>(offsets.release());
        dst.nested_num_children = 1u;
        dst.nested_children = children.release();
    }
    dst.d_valid_bits = static_cast<uint64_t *>(mask.release());
    dst.has_nulls = first != 0;
    return TENZZA_AGG_OK;
}

} // namespace

extern "C" int32_t tenzza_agg_multi_quantile_mode_eval(const TenzzaMultiQuantileModeSpec *spec,
                                                       TenzzaColumnView *dstOut, int32_t dev) try {
    if (dev || !spec || !dstOut || !spec->value_col) return TENZZA_AGG_ERR_INVALID_ARG;
    *dstOut = TenzzaColumnView{};
    if (spec->num_groups > 1ull && spec->row_count > 0ull && !spec->d_group_ids_or_null) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    const bool isMode = (spec->mode_kind == TENZZA_MQM_MODE);
    tenzza::common::quantile::ListPlan plan;
    if (!isMode && !plan.Decode(*spec)) return TENZZA_AGG_ERR_INVALID_ARG;
    const bool isQCont = plan.continuous;
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    ResolvedScalar vc;
    if (!vc.init(*spec->value_col)) return TENZZA_AGG_ERR_UNSUPPORTED;
    if (plan.streaming) return runningQuantile(*spec, vc, plan, *dstOut);
    const uint64_t N = spec->row_count;
    const uint64_t G = spec->num_groups;

    if (G == 0ull || N == 0ull) {
        if (isMode) {
            std::vector<int32_t> nulls(size_t(G), -1);
            int32_t grc = gatherNestedRec(*spec->value_col, nulls.empty() ? nullptr : nulls.data(),
                                          G, 1u, *dstOut, 0u);
            return grc == TENZZA_PRIM_OK ? TENZZA_AGG_OK : TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        TenzzaColumnView proto{};
        proto.dtype = plan.child;
        proto.storage_kind = TENZZA_STORAGE_FLAT;
        return emitEmptyList(proto, G, dstOut);
    }

    std::vector<std::vector<uint32_t>> grpRows(static_cast<size_t>(G));
    for (uint64_t r = 0; r < N; ++r) {
        if (!bitValid(spec->d_filter_bits_or_null, r)) continue;
        const uint32_t gid = spec->d_group_ids_or_null ? spec->d_group_ids_or_null[r] : 0u;
        if (gid >= G) {
            if (gid == UINT32_MAX) continue;
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        uint64_t e = 0;
        if (vc.resolveRow(r, e)) grpRows[gid].push_back(uint32_t(r));
    }

    if (isMode) {
        std::vector<int32_t> winRows(size_t(G), -1);
        for (uint64_t g = 0; g < G; ++g) {
            auto &rows = grpRows[g];
            if (rows.empty()) continue;
            std::sort(rows.begin(), rows.end(), [&](uint32_t r0, uint32_t r1) {
                int c = cmpScalarNonNull(vc, r0, r1);
                return c != 0 ? (c < 0) : (r0 < r1);
            });
            uint32_t bestLen = 0u, bestFirst = UINT32_MAX;
            size_t i = 0u;
            while (i < rows.size()) {
                size_t j = i + 1u;
                while (j < rows.size() && cmpScalarNonNull(vc, rows[i], rows[j]) == 0) ++j;
                const uint32_t len = uint32_t(j - i);
                const uint32_t firstRow = rows[i];
                if (len > bestLen || (len == bestLen && firstRow < bestFirst)) {
                    bestLen = len;
                    bestFirst = firstRow;
                }
                i = j;
            }
            winRows[g] = int32_t(bestFirst);
        }
        int32_t grc = gatherNestedRec(*spec->value_col, winRows.data(), G, 1u, *dstOut, 0u);
        return grc == TENZZA_PRIM_OK ? TENZZA_AGG_OK : TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    // Multi-point QUANTILE_CONT_LIST or QUANTILE_DISC_LIST -> NESTED_LIST
    const uint32_t Q = plan.count;
    uint64_t required = 0;
    for (const auto &rows : grpRows) {
        if (rows.empty()) continue;
        if (rows.size() >= plan.overflow || required > UINT32_MAX - Q)
            return TENZZA_AGG_ERR_OVERFLOW;
        required += Q;
    }
    auto children = std::make_unique<TenzzaColumnView[]>(1u);
    auto &child = children[0];
    const auto freeDevice = [](void *ptr) { tenzza_device_free(ptr, 0); };
    using Buffer = std::unique_ptr<void, decltype(freeDevice)>;
    Buffer offsets(devAlloc((size_t(G) + 1u) * 4u), freeDevice);
    const size_t mw = (size_t(G) + 63u) / 64u;
    Buffer validity(devAlloc(mw * 8u), freeDevice);
    if (!offsets || !validity) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    auto *offs = static_cast<uint32_t *>(offsets.get());
    auto *vb = static_cast<uint64_t *>(validity.get());
    std::memset(vb, 0, mw * 8u);
    bool anyNull = false;
    uint64_t totalChild = 0ull;
    for (uint64_t g = 0; g < G; ++g) {
        offs[g] = uint32_t(totalChild);
        if (grpRows[g].empty()) {
            anyNull = true;
        } else {
            vb[g >> 6u] |= (1ull << (g & 63u));
            totalChild += Q;
        }
    }
    offs[G] = uint32_t(totalChild);

    const bool select = !plan.window &&
        (vc.view.dtype == TENZZA_DTYPE_F32 || vc.view.dtype == TENZZA_DTYPE_F64);
    auto selectList = [&](std::vector<uint32_t> &rows, auto emit) {
        if (!select) {
            std::sort(rows.begin(), rows.end(), [&](uint32_t r0, uint32_t r1) {
                int c = cmpScalarNonNull(vc, r0, r1);
                if (plan.descending) c = -c;
                return c != 0 ? (c < 0) : (r0 < r1);
            });
        }
        uint32_t begin = 0u;
        for (const uint32_t q : plan.order) {
            const auto rank = tenzza::common::quantile::Ranks(uint32_t(rows.size()), isQCont, plan.ranks[q]);
            if (select) {
                tenzza::common::quantile::SelectHost(rows, begin <= rank.lo ? begin : 0u, rank, [&](uint32_t r0, uint32_t r1) {
                    double l = 0.0, r = 0.0;
                    vc.readF64(r0, l);
                    vc.readF64(r1, r);
                    return plan.descending ? r < l : l < r;
                });
            }
            emit(q, rank);
            begin = rank.lo;
        }
    };

    if (isQCont) {
        const bool single = plan.child == TENZZA_DTYPE_F32;
        Buffer values(totalChild ? devAlloc(size_t(totalChild) * (single ? 4u : 8u)) : nullptr, freeDevice);
        if (totalChild && !values) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        for (uint64_t g = 0; g < G; ++g) {
            auto &rows = grpRows[g];
            if (rows.empty()) continue;
            selectList(rows, [&](uint32_t q, tenzza::common::quantile::SelectionRanks rank) {
                double lo = 0.0, hi = 0.0;
                vc.readF64(rows[rank.lo], lo);
                vc.readF64(rows[rank.hi], hi);
                const auto result = tenzza::common::quantile::InterpolateFloating(
                    lo, hi, rank.fraction, vc.view.dtype == TENZZA_DTYPE_F32);
                if (single) static_cast<float *>(values.get())[offs[g] + q] = float(result);
                else static_cast<double *>(values.get())[offs[g] + q] = tenzza::common::semantics::CanonicalizeNaNF64(result);
            });
        }
        child.dtype = plan.child;
        child.storage_kind = TENZZA_STORAGE_FLAT;
        child.row_count = totalChild;
        child.d_data = values.release();
    } else {
        std::vector<int32_t> pickRows(static_cast<size_t>(totalChild));
        for (uint64_t g = 0; g < G; ++g) {
            auto &rows = grpRows[g];
            if (rows.empty()) continue;
            selectList(rows, [&](uint32_t q, tenzza::common::quantile::SelectionRanks rank) {
                pickRows[offs[g] + q] = int32_t(rows[rank.lo]);
            });
        }
        int32_t grc = gatherNestedRec(*spec->value_col, pickRows.empty() ? nullptr : pickRows.data(),
                                      totalChild, 0u, child, 0u);
        if (grc != TENZZA_PRIM_OK) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    dstOut->dtype = TENZZA_DTYPE_LIST;
    dstOut->storage_kind = TENZZA_STORAGE_NESTED_LIST;
    dstOut->row_count = G;
    dstOut->d_offs = static_cast<uint32_t *>(offsets.release());
    if (anyNull) {
        dstOut->d_valid_bits = static_cast<uint64_t *>(validity.release());
        dstOut->has_nulls = 1u;
    }
    dstOut->nested_num_children = 1u;
    dstOut->nested_children = children.release();
    return TENZZA_AGG_OK;
} catch (...) {
    if (dstOut) tenzza_prim_free_nested_column(dstOut, dev);
    return TENZZA_AGG_ERR_DEVICE_ALLOC;
}
