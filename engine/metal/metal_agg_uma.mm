// SPDX-License-Identifier: Apache-2.0
// Zero-flush UMA small-table aggregation path for Apple Silicon unified memory.
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
using Column = TenzzaColumnView;
using U32 = uint32_t;
constexpr int invalid = TENZZA_AGG_ERR_INVALID_ARG;
constexpr int allocation = TENZZA_AGG_ERR_DEVICE_ALLOC;
constexpr int launch = TENZZA_AGG_ERR_KERNEL_LAUNCH;
constexpr int capacity = TENZZA_AGG_ERR_BUFFER_TOO_SMALL;

int primitiveStatus(int status) {
    if (status == TENZZA_PRIM_ERR_DEVICE_ALLOC) return allocation;
    if (status == TENZZA_PRIM_ERR_INVALID_ARG || status == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return invalid;
    return status == TENZZA_PRIM_ERR_OVERFLOW ? TENZZA_AGG_ERR_OVERFLOW : launch;
}

struct Buffer {
    void *ptr = nullptr;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    Buffer(Buffer &&o) noexcept : ptr(std::exchange(o.ptr, nullptr)) {}
    ~Buffer() { if (ptr) tenzza_device_free(ptr, 0); }
    bool allocate(uint64_t bytes, uint64_t &peak) {
        if (ptr) { tenzza_device_free(ptr, 0); ptr = nullptr; }
        uint64_t sz = std::max<uint64_t>(16ull, bytes);
        if (tenzza_device_alloc(sz, &ptr, 0) || !ptr) return false;
        peak = std::max(peak, sz);
        return true;
    }
    U32 *words() const { return static_cast<U32 *>(ptr); }
};
} // namespace

namespace m8 {
inline bool aggHostBit(const uint64_t *bits, U32 row) {
    return !bits || (((bits[row >> 6u] >> (row & 63u)) & 1ull) != 0ull);
}

int tryUmaSmallAggWithLimit(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                            TenzzaAggResultDesc &out, uint32_t maxGroupedRows) {
    if (m8::shaderValidationEnabled()) return 1;
    U32 rows = U32(input.row_count);
    const U32 maxRows = (plan.num_keys == 0u) ? 16384u : maxGroupedRows;
    if (rows > maxRows || plan.has_limit) return 1;
    if (plan.variant_hint != TENZZA_AGG_VARIANT_AUTO &&
        plan.variant_hint != TENZZA_AGG_VARIANT_A0_TREE_RLE &&
        plan.variant_hint != TENZZA_AGG_VARIANT_A1_SMEM_DIRECT &&
        plan.variant_hint != TENZZA_AGG_VARIANT_A4_GLOBAL_HASH &&
        plan.variant_hint != TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED) return 1;
    for (U32 k = 0; k < plan.num_keys; ++k) {
        const auto &kc = input.cols[plan.keys[k].col_idx];
        if (kc.dtype == TENZZA_DTYPE_I128 ||
            (kc.storage_kind != TENZZA_STORAGE_FLAT && kc.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT)) return 1;
    }
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const auto &sp = plan.aggs[a];
        if (sp.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            const auto &c = input.cols[sp.value_col_idx];
            if (c.storage_kind != TENZZA_STORAGE_FLAT && c.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) return 1;
            if (c.dtype == TENZZA_DTYPE_I128 &&
                (rows > 4096u ||
                 (sp.agg_op != TENZZA_AGG_OP_SUM_I128 && sp.agg_op != TENZZA_AGG_OP_SUM_CHECKED_I128 &&
                  sp.agg_op != TENZZA_AGG_OP_AVG && sp.agg_op != TENZZA_AGG_OP_AVG_CHECKED_I128 &&
                  sp.agg_op != TENZZA_AGG_OP_COUNT))) return 1;
        }
        if (sp.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 || sp.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            // Checked I128 overflow is impossible on <= 8192 rows of <= 64-bit integers!
        } else if (sp.agg_op != TENZZA_AGG_OP_COUNT_STAR && sp.agg_op != TENZZA_AGG_OP_COUNT &&
                   sp.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT && sp.agg_op != TENZZA_AGG_OP_SUM_I128 &&
                   sp.agg_op != TENZZA_AGG_OP_SUM_F64 && sp.agg_op != TENZZA_AGG_OP_AVG &&
                   sp.agg_op != TENZZA_AGG_OP_MIN && sp.agg_op != TENZZA_AGG_OP_MAX &&
                   sp.agg_op != TENZZA_AGG_OP_FIRST && sp.agg_op != TENZZA_AGG_OP_LAST &&
                   sp.agg_op != TENZZA_AGG_OP_ANY_VALUE && sp.agg_op != TENZZA_AGG_OP_BOOL_AND &&
                   sp.agg_op != TENZZA_AGG_OP_BOOL_OR && sp.agg_op != TENZZA_AGG_OP_BIT_AND &&
                   sp.agg_op != TENZZA_AGG_OP_BIT_OR && sp.agg_op != TENZZA_AGG_OP_BIT_XOR) {
            return 1;
        }
    }
    bool aggInputPending = plan.d_global_filter_bitmask_or_null && m8::isPtrPending(plan.d_global_filter_bitmask_or_null);
    for (U32 k = 0; k < plan.num_keys && !aggInputPending; ++k) {
        const auto &kc = input.cols[plan.keys[k].col_idx];
        if (m8::isPtrPending(kc.d_data) || m8::isPtrPending(kc.d_valid_bits) ||
            m8::isPtrPending(kc.d_offs) || m8::isPtrPending(kc.d_lens) ||
            m8::isPtrPending(kc.d_dict_codes) || m8::isPtrPending(kc.d_dict_valid_bits) ||
            m8::isPtrPending(kc.d_indexed_row_ids)) aggInputPending = true;
    }
    for (U32 a = 0; a < plan.num_aggs && !aggInputPending; ++a) {
        const auto &sp = plan.aggs[a];
        if (sp.has_filter_mask && m8::isPtrPending(sp.d_filter_bitmask_or_null)) { aggInputPending = true; break; }
        if (sp.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            const auto &vc = input.cols[sp.value_col_idx];
            if (m8::isPtrPending(vc.d_data) || m8::isPtrPending(vc.d_valid_bits) ||
                m8::isPtrPending(vc.d_offs) || m8::isPtrPending(vc.d_lens) ||
                m8::isPtrPending(vc.d_dict_codes) || m8::isPtrPending(vc.d_dict_valid_bits) ||
                m8::isPtrPending(vc.d_indexed_row_ids)) aggInputPending = true;
        }
    }
    if (aggInputPending && !m8::flush()) return launch;
    auto resolveColRow = [](const Column &c, U32 r, U32 &phy) -> bool {
        if (c.d_indexed_row_ids) {
            int32_t idx = c.d_indexed_row_ids[r];
            if (idx < 0) return false;
            phy = U32(idx);
        } else {
            phy = r;
        }
        return aggHostBit(c.d_valid_bits, phy);
    };
    auto loadNum64Phy = [](const Column &c, U32 r) -> uint64_t {
        const auto *p = static_cast<const uint8_t *>(c.d_data);
        switch (c.dtype) {
            case TENZZA_DTYPE_I8: return uint64_t(int64_t(reinterpret_cast<const int8_t *>(p)[r]));
            case TENZZA_DTYPE_I16: { int16_t v; std::memcpy(&v, p + size_t(r)*2, 2); return uint64_t(int64_t(v)); }
            case TENZZA_DTYPE_I32: { int32_t v; std::memcpy(&v, p + size_t(r)*4, 4); return uint64_t(int64_t(v)); }
            case TENZZA_DTYPE_I64: { int64_t v; std::memcpy(&v, p + size_t(r)*8, 8); return uint64_t(v); }
            case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return p[r];
            case TENZZA_DTYPE_U16: { uint16_t v; std::memcpy(&v, p + size_t(r)*2, 2); return v; }
            case TENZZA_DTYPE_U32: { uint32_t v; std::memcpy(&v, p + size_t(r)*4, 4); return v; }
            case TENZZA_DTYPE_U64: { uint64_t v; std::memcpy(&v, p + size_t(r)*8, 8); return v; }
            case TENZZA_DTYPE_F32: { float v; std::memcpy(&v, p + size_t(r)*4, 4); double dv = double(v); uint64_t u; std::memcpy(&u, &dv, 8); return u; }
            case TENZZA_DTYPE_F64: { uint64_t u; std::memcpy(&u, p + size_t(r)*8, 8); return u; }
            default: return 0ull;
        }
    };
    auto f64Ord = [](uint64_t bits) -> uint64_t {
        uint64_t mag = bits & 0x7fffffffffffffffull;
        if (!mag) return 0x8000000000000000ull;
        if (mag > 0x7ff0000000000000ull) return ~0ull;
        return (bits & 0x8000000000000000ull) ? (0x7fffffffffffffffull - mag) : (0x8000000000000000ull + mag);
    };
    auto loadStr = [&](const Column &c, U32 r, bool &valid) -> std::string_view {
        U32 phy = 0u;
        valid = resolveColRow(c, r, phy);
        if (!valid) return {};
        U32 idx = phy;
        if (c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            idx = c.d_dict_codes[phy];
            if (idx == 0xffffffffu || !aggHostBit(c.d_dict_valid_bits, idx)) { valid = false; return {}; }
        }
        U32 beg = c.d_offs[idx];
        U32 len = c.d_lens ? c.d_lens[idx] : (c.d_offs[idx + 1] - beg);
        return std::string_view(len ? (static_cast<const char *>(c.d_data) + beg) : "", len);
    };

    // Group rows on UMA
    std::vector<U32> repRows;
    std::vector<U32> rowGroup(rows, 0xffffffffu);
    if (!plan.num_keys) {
        out.executed_variant = (plan.variant_hint != TENZZA_AGG_VARIANT_AUTO)
                                   ? plan.variant_hint
                                   : TENZZA_AGG_VARIANT_A0_TREE_RLE;
        if (!out.capacity_groups) { out.out_num_groups = 1; return capacity; }
        repRows.push_back(0u);
        for (U32 r = 0; r < rows; ++r) {
            if (aggHostBit(plan.d_global_filter_bitmask_or_null, r)) rowGroup[r] = 0u;
        }
    } else {
        int type0 = input.cols[plan.keys[0].col_idx].dtype;
        bool direct = plan.num_keys == 1 && (type0 == TENZZA_DTYPE_I8 || type0 == TENZZA_DTYPE_U8 || type0 == TENZZA_DTYPE_BOOL);
        out.executed_variant = (plan.variant_hint != TENZZA_AGG_VARIANT_AUTO)
                                   ? plan.variant_hint
                                   : (direct ? TENZZA_AGG_VARIANT_A1_SMEM_DIRECT : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH);
        U32 cap = U32(std::bit_ceil(std::max<size_t>(32u, size_t(rows) * 2u)));
        U32 mask = cap - 1u;
        std::vector<U32> ht(cap, 0xffffffffu);
        for (U32 r = 0; r < rows; ++r) {
            if (!aggHostBit(plan.d_global_filter_bitmask_or_null, r)) continue;
            uint64_t h = 14695981039346656037ull;
            for (U32 k = 0; k < plan.num_keys; ++k) {
                const auto &kc = input.cols[plan.keys[k].col_idx];
                if (kc.dtype == TENZZA_DTYPE_VARCHAR) {
                    bool v = false;
                    auto sv = loadStr(kc, r, v);
                    if (!v) { h = (h ^ 0x9e3779b97f4a7c15ull) * 1099511628211ull; continue; }
                    for (unsigned char ch : sv) h = (h ^ ch) * 1099511628211ull;
                    h = (h ^ sv.size()) * 1099511628211ull;
                } else {
                    U32 phy = 0u;
                    if (!resolveColRow(kc, r, phy)) { h = (h ^ 0x9e3779b97f4a7c15ull) * 1099511628211ull; continue; }
                    uint64_t kv = loadNum64Phy(kc, phy);
                    if (kc.dtype == TENZZA_DTYPE_F32 || kc.dtype == TENZZA_DTYPE_F64) kv = f64Ord(kv);
                    h = (h ^ (kv + 0x9e3779b97f4a7c15ull)) * 1099511628211ull;
                }
            }
            U32 slot = U32(h ^ (h >> 33u)) & mask;
            while (true) {
                U32 g = ht[slot];
                if (g == 0xffffffffu) {
                    g = U32(repRows.size());
                    ht[slot] = g;
                    repRows.push_back(r);
                    rowGroup[r] = g;
                    break;
                }
                U32 o = repRows[g];
                bool eq = true;
                for (U32 k = 0; k < plan.num_keys && eq; ++k) {
                    const auto &kc = input.cols[plan.keys[k].col_idx];
                    if (kc.dtype == TENZZA_DTYPE_VARCHAR) {
                        bool va = false, vb = false;
                        auto sa = loadStr(kc, r, va), sb = loadStr(kc, o, vb);
                        if (va != vb || (va && sa != sb)) eq = false;
                    } else {
                        U32 phyA = 0u, phyB = 0u;
                        bool va = resolveColRow(kc, r, phyA), vb = resolveColRow(kc, o, phyB);
                        if (va != vb) { eq = false; break; }
                        if (!va) continue;
                        uint64_t ka = loadNum64Phy(kc, phyA), kb = loadNum64Phy(kc, phyB);
                        if (kc.dtype == TENZZA_DTYPE_F32 || kc.dtype == TENZZA_DTYPE_F64) { ka = f64Ord(ka); kb = f64Ord(kb); }
                        if (ka != kb) eq = false;
                    }
                }
                if (eq) { rowGroup[r] = g; break; }
                slot = (slot + 1u) & mask;
            }
        }
    }
    U32 gCount = U32(repRows.size());
    out.out_num_groups = gCount;
    if (gCount > out.capacity_groups) return capacity;
    if (!gCount) {
        for (U32 k = 0; out.out_key_cols && k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0;
        for (U32 a = 0; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0;
        return 0;
    }
    if (out.d_rep_row_ids_out) std::memcpy(out.d_rep_row_ids_out, repRows.data(), size_t(gCount) * 4u);
    Buffer repDevBuf;
    const int32_t *repPtrForPrim = reinterpret_cast<const int32_t *>(repRows.data());
    for (U32 k = 0; out.out_key_cols && k < plan.num_keys; ++k) {
        const Column &kc = input.cols[plan.keys[k].col_idx];
        Column &okc = out.out_key_cols[k];
        if (kc.storage_kind == TENZZA_STORAGE_FLAT && kc.dtype != TENZZA_DTYPE_VARCHAR &&
            okc.storage_kind == TENZZA_STORAGE_FLAT && okc.d_data) {
            const size_t w = (kc.dtype <= 7) ? (size_t(1) << (kc.dtype & 3)) : (kc.dtype == 8 ? 4u : (kc.dtype == 9 ? 8u : 1u));
            const auto *sp = static_cast<const uint8_t *>(kc.d_data);
            auto *dp = static_cast<uint8_t *>(okc.d_data);
            if (okc.d_valid_bits) std::memset(okc.d_valid_bits, 0, ((gCount + 63ull) / 64ull) * 8ull);
            bool anyN = false;
            for (U32 g = 0; g < gCount; ++g) {
                U32 phy = 0u;
                if (resolveColRow(kc, repRows[g], phy)) {
                    std::memcpy(dp + size_t(g) * w, sp + size_t(phy) * w, w);
                    if (okc.d_valid_bits) okc.d_valid_bits[g >> 6u] |= (1ull << (g & 63u));
                } else {
                    std::memset(dp + size_t(g) * w, 0, w);
                    anyN = true;
                }
            }
            okc.row_count = gCount;
            okc.has_nulls = anyN ? 1u : 0u;
            continue;
        }
        if (!repDevBuf.ptr) {
            if (!repDevBuf.allocate(size_t(gCount) * 4u, out.peak_scratch_bytes)) return allocation;
            std::memcpy(repDevBuf.ptr, repRows.data(), size_t(gCount) * 4u);
            repPtrForPrim = static_cast<const int32_t *>(repDevBuf.ptr);
        }
        int gr = tenzza_prim_gather(&kc, repPtrForPrim, gCount, 0, &okc, 0);
        if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return capacity;
        if (gr) return primitiveStatus(gr);
    }

    std::vector<U32> gOff(size_t(gCount) + 1u, 0u), gCur(gCount, 0u);
    for (U32 r = 0; r < rows; ++r) {
        if (rowGroup[r] < gCount) ++gOff[rowGroup[r] + 1u];
    }
    for (U32 g = 0; g < gCount; ++g) { gOff[g + 1u] += gOff[g]; gCur[g] = gOff[g]; }
    std::vector<U32> gIdx(gOff[gCount]);
    for (U32 r = 0; r < rows; ++r) {
        U32 g = rowGroup[r];
        if (g < gCount) gIdx[gCur[g]++] = r;
    }

    size_t validBytes = ((gCount + 63ull) / 64ull) * 8ull;
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const auto &spec = plan.aggs[a];
        Column &dst = out.out_agg_cols[a];
        if (dst.storage_kind) return invalid;
        if (dst.d_valid_bits) std::memset(dst.d_valid_bits, 0, validBytes);
        const Column empty{};
        const Column &src = spec.agg_op == TENZZA_AGG_OP_COUNT_STAR ? empty : input.cols[spec.value_col_idx];
        const bool isText = (spec.agg_op != TENZZA_AGG_OP_COUNT_STAR && src.dtype == TENZZA_DTYPE_VARCHAR);

        if (isText && (spec.agg_op == TENZZA_AGG_OP_MIN || spec.agg_op == TENZZA_AGG_OP_MAX ||
                       spec.agg_op == TENZZA_AGG_OP_FIRST || spec.agg_op == TENZZA_AGG_OP_LAST ||
                       spec.agg_op == TENZZA_AGG_OP_ANY_VALUE)) {
            std::vector<int32_t> winners(gCount, -1);
            for (U32 g = 0; g < gCount; ++g) {
                int32_t best = -1;
                std::string_view bestSv;
                for (U32 idx = gOff[g]; idx < gOff[g + 1u]; ++idx) {
                    U32 r = gIdx[idx];
                    if (spec.has_filter_mask && !aggHostBit(spec.d_filter_bitmask_or_null, r)) continue;
                    bool v = false;
                    auto sv = loadStr(src, r, v);
                    if (!v) continue;
                    if (best < 0) { best = int32_t(r); bestSv = sv; }
                    else if (spec.agg_op == TENZZA_AGG_OP_MIN) { if (sv < bestSv) { best = int32_t(r); bestSv = sv; } }
                    else if (spec.agg_op == TENZZA_AGG_OP_MAX) { if (sv > bestSv) { best = int32_t(r); bestSv = sv; } }
                    else if (spec.agg_op == TENZZA_AGG_OP_LAST) { best = int32_t(r); bestSv = sv; }
                }
                if (best < 0 && !dst.d_valid_bits) return invalid;
                winners[g] = best;
            }
            Buffer winDevBuf;
            const int32_t *winPtr = winners.data();
            if (gCount > 8192u) {
                if (!winDevBuf.allocate(size_t(gCount) * 4u, out.peak_scratch_bytes)) return allocation;
                std::memcpy(winDevBuf.ptr, winners.data(), size_t(gCount) * 4u);
                winPtr = static_cast<const int32_t *>(winDevBuf.ptr);
            }
            int gr = tenzza_prim_gather(&src, winPtr, gCount, 1, &dst, 0);
            if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return capacity;
            if (gr) return primitiveStatus(gr);
            continue;
        }
        if (!dst.d_data) return invalid;
        Buffer avgSlot;
        if (spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            if (!avgSlot.allocate(16ull * gCount, out.peak_scratch_bytes)) return allocation;
        }
        const bool fp = (src.dtype == TENZZA_DTYPE_F32 || src.dtype == TENZZA_DTYPE_F64);
        const bool isSigned = (src.dtype >= TENZZA_DTYPE_I8 && src.dtype <= TENZZA_DTYPE_I64);
        bool anyNull = false;
        for (U32 g = 0; g < gCount; ++g) {
            uint64_t cnt = 0;
            __int128 isum = 0;
            double dsum = 0.0;
            uint64_t extU = 0;
            int64_t extI = 0;
            uint64_t extOrd = 0;
            uint64_t bitAcc = (spec.agg_op == TENZZA_AGG_OP_BIT_AND) ? ~0ull : (spec.agg_op == TENZZA_AGG_OP_BOOL_AND ? 1ull : 0ull);
            if (spec.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
                if (isText) {
                    if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && src.dict_is_canonical) {
                        std::unordered_set<U32> seen;
                        for (U32 idx = gOff[g]; idx < gOff[g + 1u]; ++idx) {
                            U32 r = gIdx[idx];
                            if (spec.has_filter_mask && !aggHostBit(spec.d_filter_bitmask_or_null, r)) continue;
                            U32 phy = 0u;
                            if (!resolveColRow(src, r, phy)) continue;
                            U32 c = src.d_dict_codes[phy];
                            if (c != 0xffffffffu && aggHostBit(src.d_dict_valid_bits, c)) seen.insert(c);
                        }
                        cnt = seen.size();
                    } else {
                        std::unordered_set<std::string_view> seen;
                        for (U32 idx = gOff[g]; idx < gOff[g + 1u]; ++idx) {
                            U32 r = gIdx[idx];
                            if (spec.has_filter_mask && !aggHostBit(spec.d_filter_bitmask_or_null, r)) continue;
                            bool v = false;
                            auto sv = loadStr(src, r, v);
                            if (v) seen.insert(sv);
                        }
                        cnt = seen.size();
                    }
                } else {
                    std::unordered_set<uint64_t> seen;
                    for (U32 idx = gOff[g]; idx < gOff[g + 1u]; ++idx) {
                        U32 r = gIdx[idx];
                        if (spec.has_filter_mask && !aggHostBit(spec.d_filter_bitmask_or_null, r)) continue;
                        U32 phy = 0u;
                        if (!resolveColRow(src, r, phy)) continue;
                        uint64_t kv = loadNum64Phy(src, phy);
                        if (fp) kv = f64Ord(kv);
                        seen.insert(kv);
                    }
                    cnt = seen.size();
                }
                std::memcpy(static_cast<uint8_t *>(dst.d_data) + size_t(g) * 8u, &cnt, 8u);
                if (dst.d_valid_bits) dst.d_valid_bits[g >> 6u] |= (1ull << (g & 63u));
                continue;
            }
            const bool isI128In = (src.dtype == TENZZA_DTYPE_I128);
            const bool isChecked = (spec.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128);
            for (U32 idx = gOff[g]; idx < gOff[g + 1u]; ++idx) {
                U32 r = gIdx[idx];
                if (spec.has_filter_mask && !aggHostBit(spec.d_filter_bitmask_or_null, r)) continue;
                if (spec.agg_op == TENZZA_AGG_OP_COUNT_STAR) { ++cnt; continue; }
                U32 phy = 0u;
                if (!resolveColRow(src, r, phy)) continue;
                if (isText && src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
                    U32 dc = src.d_dict_codes[phy];
                    if (dc == 0xffffffffu || !aggHostBit(src.d_dict_valid_bits, dc)) continue;
                }
                if (spec.agg_op == TENZZA_AGG_OP_COUNT) { ++cnt; continue; }
                if (isI128In) {
                    TenzzaI128 iv{};
                    std::memcpy(&iv, static_cast<const uint8_t *>(src.d_data) + size_t(phy) * 16u, 16u);
                    __int128 s128 = (static_cast<__int128>(iv.hi) << 64) | static_cast<unsigned __int128>(iv.lo);
                    if (isChecked) {
                        if (__builtin_add_overflow(isum, s128, &isum)) return TENZZA_AGG_ERR_OVERFLOW;
                    } else {
                        isum += s128;
                    }
                    ++cnt;
                    continue;
                }
                uint64_t v = loadNum64Phy(src, phy);
                if (spec.agg_op == TENZZA_AGG_OP_SUM_I128 || spec.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                    spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128 ||
                    spec.agg_op == TENZZA_AGG_OP_SUM_F64) {
                    if (fp) { double dv; std::memcpy(&dv, &v, 8); dsum += dv; }
                    else if (isSigned) isum += static_cast<__int128>(int64_t(v));
                    else isum += static_cast<__int128>(v);
                } else if (spec.agg_op == TENZZA_AGG_OP_MIN || spec.agg_op == TENZZA_AGG_OP_MAX) {
                    if (fp) {
                        uint64_t o = f64Ord(v);
                        if (!cnt || (spec.agg_op == TENZZA_AGG_OP_MIN ? o < extOrd : o > extOrd)) { extOrd = o; extU = v; }
                    } else if (isSigned) {
                        int64_t iv = int64_t(v);
                        if (!cnt || (spec.agg_op == TENZZA_AGG_OP_MIN ? iv < extI : iv > extI)) { extI = iv; extU = v; }
                    } else {
                        if (!cnt || (spec.agg_op == TENZZA_AGG_OP_MIN ? v < extU : v > extU)) extU = v;
                    }
                } else if (spec.agg_op == TENZZA_AGG_OP_FIRST || spec.agg_op == TENZZA_AGG_OP_ANY_VALUE) {
                    if (!cnt) extU = v;
                } else if (spec.agg_op == TENZZA_AGG_OP_LAST) {
                    extU = v;
                } else if (spec.agg_op == TENZZA_AGG_OP_BOOL_AND) {
                    bitAcc = bitAcc && (v != 0);
                } else if (spec.agg_op == TENZZA_AGG_OP_BOOL_OR) {
                    bitAcc = bitAcc || (v != 0);
                } else if (spec.agg_op == TENZZA_AGG_OP_BIT_AND) {
                    bitAcc &= v;
                } else if (spec.agg_op == TENZZA_AGG_OP_BIT_OR) {
                    bitAcc |= v;
                } else if (spec.agg_op == TENZZA_AGG_OP_BIT_XOR) {
                    bitAcc ^= v;
                }
                ++cnt;
            }
            bool ok = (cnt > 0) || spec.agg_op <= TENZZA_AGG_OP_COUNT;
            auto *dp = static_cast<uint8_t *>(dst.d_data);
            if (!ok) {
                anyNull = true;
                if (!dst.d_valid_bits) return invalid;
            } else {
                if (dst.d_valid_bits) dst.d_valid_bits[g >> 6u] |= (1ull << (g & 63u));
            }
            if (spec.agg_op <= TENZZA_AGG_OP_COUNT) {
                std::memcpy(dp + size_t(g) * 8u, &cnt, 8u);
            } else if (spec.agg_op == TENZZA_AGG_OP_SUM_I128 || spec.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128) {
                TenzzaI128 out128{uint64_t(static_cast<unsigned __int128>(isum)), int64_t(isum >> 64)};
                std::memcpy(dp + size_t(g) * 16u, &out128, 16u);
            } else if (spec.agg_op == TENZZA_AGG_OP_SUM_F64) {
                std::memcpy(dp + size_t(g) * 8u, &dsum, 8u);
            } else if (spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
                double sVal = fp ? dsum : static_cast<double>(isum);
                double avg = cnt ? (sVal / double(cnt)) : 0.0;
                std::memcpy(dp + size_t(g) * 8u, &avg, 8u);
                if (avgSlot.ptr) {
                    auto *st16 = static_cast<uint64_t *>(avgSlot.ptr) + size_t(g) * 2u;
                    std::memcpy(&st16[0], &sVal, 8u);
                    st16[1] = cnt;
                }
            } else {
                uint64_t wv = (spec.agg_op >= TENZZA_AGG_OP_BOOL_AND && spec.agg_op <= TENZZA_AGG_OP_BIT_XOR) ? bitAcc : extU;
                switch (dst.dtype) {
                    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: dp[g] = uint8_t(wv); break;
                    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: { uint16_t t = uint16_t(wv); std::memcpy(dp + size_t(g)*2, &t, 2); break; }
                    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: { uint32_t t = uint32_t(wv); std::memcpy(dp + size_t(g)*4, &t, 4); break; }
                    case TENZZA_DTYPE_F32: { double dv; std::memcpy(&dv, &wv, 8); float fv = float(dv); std::memcpy(dp + size_t(g)*4, &fv, 4); break; }
                    default: std::memcpy(dp + size_t(g)*8, &wv, 8); break;
                }
            }
        }
        if (avgSlot.ptr) avgSlot.ptr = m8::exchangeAverage(dst.d_data, avgSlot.ptr);
        dst.row_count = gCount;
        dst.has_nulls = anyNull ? 1u : 0u;
    }
    return 0;
}

int tryUmaSmallAgg(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan, TenzzaAggResultDesc &out) {
    return tryUmaSmallAggWithLimit(input, plan, out, 4096u);
}

} // namespace m8
