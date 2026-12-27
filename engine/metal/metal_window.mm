// Dynamic window dispatch and ordered ARG_MIN/MAX changes are licensed under LicenseRef-MITNAR-1.0.
#include "metal_context.hpp"
#include "../common/semantics/ordered_arg_topk.hpp"
#include "metal_memory.hpp"
#include "metal_window_avg.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_window_api.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace m8 {
int orderGroups(const TenzzaTableDesc &, const TenzzaTableDesc *, uint32_t, uint32_t,
                const uint32_t *, const uint32_t *, const uint32_t *, void *, void *);
int32_t evalWindowExtended(const TenzzaTableDesc *, const TenzzaWindowSpec *,
                           const TenzzaWindowExtFrameSpec *, TenzzaColumnView *, int32_t);
}

namespace {
using Table = TenzzaTableDesc;
using Spec = TenzzaWindowSpec;
using Column = TenzzaColumnView;
using Bounds = TenzzaWindowBoundedFrameSpec;
using Ext = TenzzaWindowExtFrameSpec;

struct Temp {
    void *data = nullptr;
    explicit Temp(size_t bytes) {
        if (bytes && tenzza_device_alloc(bytes, &data, 0)) data = nullptr;
    }
    Temp(const Temp &) = delete;
    ~Temp() { if (data) tenzza_device_free(data, 0); }
};

uint32_t width(int type) {
    if (type >= 0 && type < 8) return 1u << (type & 3);
    return type == 8 ? 4 : type == 9 ? 8 : type == 10 ? 1 : type == 12 ? 16 : 0;
}

bool integer(int type) { return type == 2 || type == 3 || type == 6 || type == 7; }


struct WinPartCfg {
    uint64_t pData, pValid, oData, oValid;
    uint32_t rows, pDtype, oDtype, hasOrder, orderFlags, winFunc;
    uint32_t numParts, numHistBlocks, htCap, numWorkers, pad0, pad1;
};
static_assert(sizeof(WinPartCfg) == 80);

static bool isWinPartScalar(int dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F64) || dt == TENZZA_DTYPE_BOOL;
}

static size_t winElemWidth(int dt) {
    switch (dt) {
        case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 1u;
        case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
        case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
        case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 8u;
        default: return 0u;
    }
}

static int tryHashPartitionedWindowRank(const Table &table, const Spec &spec, Column &out) {
    if (m8::specializationsDisabled()) return 1;
    const uint64_t rows = table.row_count;
    if (rows < 65536ull || rows > UINT32_MAX) return 1;
    if (spec.num_partition_keys != 1u || spec.num_order_keys > 1u) return 1;
    if (spec.func_kind != TENZZA_WIN_ROW_NUMBER && spec.func_kind != TENZZA_WIN_RANK) return 1;
    if (spec.has_filter_clause || spec.has_exclude_clause || spec.ignore_nulls) return 1;
    if (out.dtype != TENZZA_DTYPE_I64 && out.dtype != TENZZA_DTYPE_U64) return 1;
    if (out.storage_kind != TENZZA_STORAGE_FLAT || !out.d_data) return 1;

    const Column &pCol = table.cols[spec.partition_col_idxs[0]];
    if (pCol.storage_kind != TENZZA_STORAGE_FLAT || pCol.d_indexed_row_ids ||
        !isWinPartScalar(pCol.dtype) || pCol.dtype == TENZZA_DTYPE_F32 || pCol.dtype == TENZZA_DTYPE_F64) {
        return 1;
    }
    WinPartCfg cfg{};
    cfg.rows = uint32_t(rows);
    cfg.pDtype = uint32_t(pCol.dtype);
    cfg.hasOrder = (spec.num_order_keys == 1u) ? 1u : 0u;
    cfg.orderFlags = cfg.hasOrder ? spec.order_flags[0] : 0u;
    cfg.winFunc = uint32_t(spec.func_kind);
    cfg.numParts = 256u;
    cfg.numHistBlocks = std::min<uint32_t>(256u, uint32_t((rows + 255ull) / 256ull));
    cfg.htCap = 16384u;
    cfg.numWorkers = 20u;

    if (!m8::resolveSpan(pCol.d_data, rows * winElemWidth(pCol.dtype), cfg.pData)) return 1;
    if (pCol.d_valid_bits && !m8::resolveSpan(pCol.d_valid_bits, ((rows + 63ull) / 64ull) * 8ull, cfg.pValid)) return 1;
    if (cfg.hasOrder) {
        const Column &oCol = table.cols[spec.order_col_idxs[0]];
        if (oCol.storage_kind != TENZZA_STORAGE_FLAT || oCol.d_indexed_row_ids ||
            !isWinPartScalar(oCol.dtype)) return 1;
        cfg.oDtype = uint32_t(oCol.dtype);
        if (!m8::resolveSpan(oCol.d_data, rows * winElemWidth(oCol.dtype), cfg.oData)) return 1;
        if (oCol.d_valid_bits && !m8::resolveSpan(oCol.d_valid_bits, ((rows + 63ull) / 64ull) * 8ull, cfg.oValid)) return 1;
    }

    const size_t histBytes = size_t(cfg.numHistBlocks) * 256u * 4u;
    Temp blockHist(histBytes), blockOff(histBytes), partOff(257u * 4u);
    Temp tuples(size_t(rows) * 24u), heads(size_t(cfg.numWorkers) * size_t(cfg.htCap) * 4u);
    Temp links(size_t(rows) * 4u), nextPart(4u), ovf(4u);
    if (!blockHist.data || !blockOff.data || !partOff.data || !tuples.data ||
        !heads.data || !links.data || !nextPart.data || !ovf.data) return -5;

    {
        m8::BatchScope batch;
        if (!m8::fillZero(nextPart.data, 4u) || !m8::fillZero(ovf.data, 4u)) return -6;
        if (!m8::dispatchGroups("win_part_hist", cfg.numHistBlocks, 256u, {blockHist.data}, &cfg, sizeof(cfg)) ||
            !m8::dispatchGroups("win_part_prefix", 1u, 256u, {blockHist.data, blockOff.data, partOff.data}, &cfg, sizeof(cfg)) ||
            !m8::dispatchGroups("win_part_scatter", cfg.numHistBlocks, 256u, {blockOff.data, tuples.data}, &cfg, sizeof(cfg)) ||
            !m8::dispatchGroups("win_part_rank", cfg.numWorkers, 256u,
                                {partOff.data, tuples.data, heads.data, links.data, nextPart.data, ovf.data, out.d_data},
                                &cfg, sizeof(cfg))) {
            return -6;
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return -6;
    if (*static_cast<const uint32_t *>(ovf.data) != 0u) return 1; // skewed partition -> clean orderGroups fallback!

    if (out.d_valid_bits) {
        const size_t words = (size_t(rows) + 63u) / 64u;
        std::memset(out.d_valid_bits, 0xFF, words * 8u);
        if (rows & 63ull) out.d_valid_bits[words - 1u] = (1ull << (rows & 63ull)) - 1ull;
    }
    out.row_count = rows;
    out.has_nulls = 0u;
    return 0;
}

int finish(Column &out, uint32_t count, const void *flags) {
    if (count <= 8192u) {
        if (m8::hasPendingWork() && !m8::flush()) return -6;
        const auto *f = static_cast<const uint8_t *>(flags);
        uint32_t words = (count + 63u) / 64u;
        bool anyNull = false;
        for (uint32_t w = 0; w < words; ++w) {
            uint64_t mask = 0ull;
            uint32_t base = w * 64u;
            uint32_t lim = std::min<uint32_t>(64u, count - base);
            for (uint32_t b = 0; b < lim; ++b) {
                if (!f || f[base + b]) mask |= (1ull << b);
                else anyNull = true;
            }
            if (out.d_valid_bits) out.d_valid_bits[w] = mask;
        }
        out.row_count = count;
        out.has_nulls = anyNull ? 1u : 0u;
        return out.has_nulls && !out.d_valid_bits ? -7 : 0;
    }
    Temp missing(4);
    if (!missing.data) return -5;
    auto flag = static_cast<uint32_t *>(missing.data);
    *flag = 0;
    if (count && !m8::dispatch("win_valid", (count + 63) / 64, {flags, out.d_valid_bits, flag},
                                &count, sizeof(count))) return -6;
    if (!m8::flush()) return -6;
    out.row_count = count;
    out.has_nulls = *flag != 0;
    return out.has_nulls && !out.d_valid_bits ? -7 : 0;
}

int evaluate(const Table *table, const Spec *spec, const Ext *ext, Column *out, int device) {
    if (device || !table || !spec || !out || (table->num_cols && !table->cols) ||
        spec->num_partition_keys > 16 || spec->num_order_keys > 16) return -1;
    if (spec->collation_is_non_binary) return -4;
    const auto frame = uint32_t(spec->frame_kind);
    const uint32_t earlyFunc = uint32_t(spec->func_kind);
    const bool earlyHasVal = (earlyFunc == 3u || earlyFunc == 4u || (earlyFunc >= 5u && earlyFunc <= 10u) ||
                              earlyFunc == 12u || earlyFunc == 13u || earlyFunc == 16u || earlyFunc == 17u ||
                              earlyFunc == 18u || earlyFunc == 19u || earlyFunc == 22u || earlyFunc == 23u);
    const int earlyValDt = (earlyHasVal && spec->value_col_idx < table->num_cols)
                               ? table->cols[spec->value_col_idx].dtype : -1;
    const int earlyValSk = (earlyHasVal && spec->value_col_idx < table->num_cols)
                               ? table->cols[spec->value_col_idx].storage_kind : 0;
    const bool earlyIgnoreNulls = (spec->ignore_nulls != 0u) || (ext && ext->ignore_nulls != 0u);
    const bool earlyDiscreteAvg = (earlyFunc == TENZZA_WIN_AVG && out->dtype == TENZZA_DTYPE_I64);
    bool nonFlatOrIndexedKeyOrVal =
        (earlyHasVal && spec->value_col_idx < table->num_cols &&
         table->cols[spec->value_col_idx].d_indexed_row_ids != nullptr);
    const uint32_t totalEarlyKeys = spec->num_partition_keys + spec->num_order_keys;
    for (uint32_t k = 0u; !nonFlatOrIndexedKeyOrVal && k < totalEarlyKeys; ++k) {
        const uint32_t ci = (k < spec->num_partition_keys)
                                ? spec->partition_col_idxs[k]
                                : spec->order_col_idxs[k - spec->num_partition_keys];
        if (ci < table->num_cols) {
            const Column &kc = table->cols[ci];
            if (kc.storage_kind != TENZZA_STORAGE_FLAT || kc.d_indexed_row_ids != nullptr) {
                nonFlatOrIndexedKeyOrVal = true;
            }
        }
    }
    const bool needsExt =
        earlyIgnoreNulls || earlyDiscreteAvg || nonFlatOrIndexedKeyOrVal ||
        // Row-ID variants read a per-row offset, not the constant shader shift.
        earlyFunc == TENZZA_WIN_LAG_ROW_ID || earlyFunc == TENZZA_WIN_LEAD_ROW_ID ||
        ((earlyFunc == TENZZA_WIN_MIN || earlyFunc == TENZZA_WIN_MAX) &&
         (earlyValDt == TENZZA_DTYPE_F32 || earlyValDt == TENZZA_DTYPE_F64)) ||
        earlyFunc == TENZZA_WIN_MIN_ROW_ID || earlyFunc == TENZZA_WIN_MAX_ROW_ID ||
        earlyFunc == TENZZA_WIN_AVG_TIME_TZ || earlyFunc == TENZZA_WIN_AVG_INTERVAL ||
        earlyFunc == TENZZA_WIN_NTILE || earlyFunc == TENZZA_WIN_NTH_ROW_ID ||
        earlyValDt == TENZZA_DTYPE_VARCHAR || earlyValDt == TENZZA_DTYPE_I128 ||
        out->dtype == TENZZA_DTYPE_VARCHAR ||
        (out->dtype == TENZZA_DTYPE_I128 && earlyFunc != TENZZA_WIN_SUM_I128) ||
        (earlyValSk != TENZZA_STORAGE_FLAT && earlyValSk != TENZZA_STORAGE_FIXED_COMP_REF);
    if (needsExt) {
        return m8::evalWindowExtended(table, spec, ext, out, device);
    }
    if (frame == 3 || frame > 6 ||
        (spec->has_exclude_clause && (!ext || !ext->exclude_kind)) ||
        (ext && uint32_t(ext->exclude_kind) > 3)) return -3;
    std::vector<std::shared_ptr<void>> pins;
    Column order{};
    uint64_t start = 0, end = 0;
    if (frame >= 4) {
        if (!ext || uint32_t(ext->start_kind) > 3 || ext->end_kind < 1 || ext->end_kind > 4) return -3;
        if (frame == 5 && (ext->start_kind % 2 || ext->end_kind % 2)) {
            if (spec->num_order_keys != 1 || spec->order_col_idxs[0] >= table->num_cols) return -3;
            order = table->cols[spec->order_col_idxs[0]];
            if (order.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && !order.d_indexed_row_ids) {
                auto p = m8::pinFixed(order);
                if (!p) return -3;
                pins.push_back(std::move(p));
            }
            if (order.storage_kind || uint32_t(order.dtype) > 9 || order.row_count < table->row_count ||
                (table->row_count && !order.d_data)) return -3;
        }
        if (ext->offset_is_float) {
            if (frame != 5 || order.dtype < 8 || !std::isfinite(ext->start_offset_f64) ||
                !std::isfinite(ext->end_offset_f64) || ext->start_offset_f64 < 0 || ext->end_offset_f64 < 0) return -3;
            start = std::bit_cast<uint64_t>(ext->start_offset_f64);
            end = std::bit_cast<uint64_t>(ext->end_offset_f64);
        } else {
            if (ext->start_offset_i64 < 0 || ext->end_offset_i64 < 0) return -3;
            start = ext->start_offset_i64;
            end = ext->end_offset_i64;
        }
    }
    if (table->row_count > INT32_MAX || out->storage_kind) return -2;
    const uint32_t count = table->row_count, func = spec->func_kind;
    if (func > 15 && func != 20 && func != 21) return -2;
    if (out->row_count && out->row_count < count) return -7;
    if (!count) { out->row_count = 0; out->has_nulls = 0; return 0; }
    if (!out->d_data) return -1;
    Column value{};
    const bool copying = func == 3 || func == 4 || func == 8 || func == 9 || func == 12 || func == 13;
    if (copying || (func >= 5 && func <= 10)) {
        if (spec->value_col_idx >= table->num_cols) return -1;
        value = table->cols[spec->value_col_idx];
        if (value.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && !value.d_indexed_row_ids) {
            auto p = m8::pinFixed(value);
            if (!p) return -2;
            pins.push_back(std::move(p));
        }
        if (!value.d_data || value.row_count < count) return -1;
        if (value.storage_kind || !width(value.dtype) || width(value.dtype) > 8) return -2;
    }
    if (copying ? out->dtype != value.dtype : func == 5 ? (out->dtype != 12 || value.dtype > 7) :
        (func == 6 || func == 7 || func >= 20) ? out->dtype != 9 : !integer(out->dtype)) return -2;
    const bool integerAvg = func == TENZZA_WIN_AVG && value.dtype <= TENZZA_DTYPE_U64;
    const uint64_t avgScale = integerAvg ? table->cols[spec->value_col_idx]._reserved_m2 : 0ull;
    const bool filtered = ext && ext->has_filter;
    if ((spec->has_filter_clause && !filtered) || (filtered && (!ext->d_filter_valid_bits_or_null ||
        func < 5 || func > 11))) return -2;
    if ((func == 3 || func == 4 || func == 14 || func == 15) &&
        (spec->lag_lead_offset > INT32_MAX || spec->lag_lead_offset < -INT32_MAX)) return -9;
    if (!filtered && (!ext || ext->exclude_kind == 0u)) {
        int hpRc = tryHashPartitionedWindowRank(*table, *spec, *out);
        if (hpRc <= 0) return hpRc;
    }
    Temp ids(size_t(count)*4), heads(count), flags(count);
    if (!ids.data || !heads.data || !flags.data) return -5;
    m8::BatchScope batch;
    int status = m8::orderGroups(*table, nullptr, spec->num_partition_keys, spec->num_order_keys,
        spec->partition_col_idxs, spec->order_col_idxs, spec->order_flags, ids.data, heads.data);
    if (status) return status;
    if (count <= 8192u && !m8::shaderValidationEnabled() && !m8::hasPendingWork() &&
        frame <= 2u && (!ext || ext->exclude_kind == 0u)) {
        const auto *idPtr = static_cast<const uint32_t *>(ids.data);
        const auto *hdPtr = static_cast<const uint8_t *>(heads.data);
        const auto *vData = static_cast<const uint8_t *>(value.d_data);
        const auto *vValid = value.d_valid_bits;
        const auto *fValid = filtered ? ext->d_filter_valid_bits_or_null : nullptr;
        auto *dstPtr = static_cast<uint8_t *>(out->d_data);
        const uint32_t vw = width(value.dtype);
        const uint32_t ow = width(out->dtype);
        const uint32_t vt = uint32_t(value.dtype);
        auto hostBit = [](const uint64_t *bits, uint32_t r) -> bool {
            return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
        };
        auto readRaw = [](const uint8_t *p, uint32_t r, uint32_t w) -> uint64_t {
            uint64_t v = 0;
            std::memcpy(&v, p + size_t(r) * w, w);
            return v;
        };
        auto writeRaw = [](uint8_t *p, uint32_t r, uint32_t w, uint64_t lo, uint64_t hi) {
            if (w <= 8u) {
                std::memcpy(p + size_t(r) * w, &lo, w);
            } else {
                std::memcpy(p + size_t(r) * 16u, &lo, 8u);
                std::memcpy(p + size_t(r) * 16u + 8u, &hi, 8u);
            }
        };
        auto f64Ord = [](uint64_t raw, uint32_t dt) -> uint64_t {
            double d = 0.0;
            if (dt == 8u) { float f; uint32_t u = uint32_t(raw); std::memcpy(&f, &u, 4); d = double(f); }
            else std::memcpy(&d, &raw, 8);
            uint64_t u; std::memcpy(&u, &d, 8);
            uint64_t mag = u & 0x7fffffffffffffffull;
            if (!mag) return 0x8000000000000000ull;
            if (mag > 0x7ff0000000000000ull) return ~0ull;
            return (u & 0x8000000000000000ull) ? (0x7fffffffffffffffull - mag) : (0x8000000000000000ull + mag);
        };
        const size_t nW64 = (size_t(count) + 63u) / 64u;
        if (out->d_valid_bits) std::memset(out->d_valid_bits, 0, nW64 * 8u);
        bool anyNull = false;
        for (uint32_t begin = 0; begin < count; ) {
            uint32_t stop = begin + 1u;
            while (stop < count && !(hdPtr[stop] & 2u)) ++stop;
            uint32_t dense = 0, peer = begin, peerEnd = begin, cursor = begin, seen = 0;
            __int128 total = 0;
            double dsum = 0.0;
            uint64_t extreme = 0, extOrd = 0;
            int64_t extI = 0;
            for (uint32_t pos = begin; pos < stop; ++pos) {
                if (pos == peerEnd) {
                    peer = pos;
                    ++dense;
                    ++peerEnd;
                    while (peerEnd < stop && !hdPtr[peerEnd]) ++peerEnd;
                }
                const uint32_t row = idPtr[pos];
                const uint32_t lower = begin;
                const uint32_t limit = !frame ? stop : (frame == 1u ? pos + 1u : peerEnd);
                bool present = true;
                uint64_t lo = 0, hi = 0;
                if (func <= 2u) {
                    lo = (func == 0u) ? (pos - begin + 1u) : (func == 1u ? (peer - begin + 1u) : dense);
                } else if (func == 20u || func == 21u) {
                    uint32_t num = (func == 20u ? peer : peerEnd) - begin;
                    uint32_t den = stop - begin - uint32_t(func == 20u);
                    double rv = den ? (double(num) / double(den)) : 0.0;
                    std::memcpy(&lo, &rv, 8u);
                } else if (func == 12u || func == 13u) {
                    present = lower < limit;
                    if (present) {
                        uint32_t srcRow = idPtr[func == 12u ? lower : (limit - 1u)];
                        present = hostBit(vValid, srcRow);
                        if (present) lo = readRaw(vData, srcRow, vw);
                    }
                } else if (func == 3u || func == 4u || func == 14u || func == 15u) {
                    int64_t target = int64_t(pos) + ((func == 3u || func == 14u) ? -spec->lag_lead_offset : spec->lag_lead_offset);
                    if (target < int64_t(begin) || target >= int64_t(stop)) {
                        present = spec->has_default_value != 0u;
                        lo = spec->default_i64_or_bits;
                    } else {
                        uint32_t srcRow = idPtr[target];
                        present = (func >= 14u) || hostBit(vValid, srcRow);
                        if (present) lo = (func >= 14u) ? srcRow : readRaw(vData, srcRow, vw);
                    }
                } else {
                    while (cursor < limit) {
                        uint32_t srcRow = idPtr[cursor++];
                        if (filtered && !hostBit(fValid, srcRow)) continue;
                        if (func != 11u && !hostBit(vValid, srcRow)) continue;
                        ++seen;
                        if (func == 10u || func == 11u) continue;
                        uint64_t raw = readRaw(vData, srcRow, vw);
                        uint32_t shift = 64u - 8u * vw;
                        int64_t snum = int64_t(raw << shift) >> shift;
                        if (func == 8u || func == 9u) {
                            if (vt == 8u || vt == 9u) {
                                uint64_t o = f64Ord(raw, vt);
                                if (seen == 1u || (func == 8u ? o < extOrd : o > extOrd)) { extOrd = o; extreme = raw; }
                            } else if (vt < 4u) {
                                if (seen == 1u || (func == 8u ? snum < extI : snum > extI)) { extI = snum; extreme = raw; }
                            } else {
                                if (seen == 1u || (func == 8u ? raw < extreme : raw > extreme)) extreme = raw;
                            }
                        } else if (func == 5u || integerAvg) {
                            total += (vt < 4u) ? static_cast<__int128>(snum) : static_cast<__int128>(raw);
                        } else {
                            double dv = 0.0;
                            if (vt == 9u) std::memcpy(&dv, &raw, 8u);
                            else if (vt == 8u) { float fv; uint32_t u = uint32_t(raw); std::memcpy(&fv, &u, 4u); dv = double(fv); }
                            else dv = (vt < 4u) ? double(snum) : double(raw);
                            dsum += dv;
                        }
                    }
                    present = (seen > 0u) || func == 10u || func == 11u;
                    if (func == 5u) { lo = uint64_t(static_cast<unsigned __int128>(total)); hi = uint64_t(total >> 64); }
                    else if (integerAvg && seen) {
                        lo = std::bit_cast<uint64_t>(m8::windowIntegerAverage(
                            uint64_t(total), int64_t(total >> 64), seen, avgScale));
                    } else if (func == 6u || func == 7u) {
                        double rv = (func == 7u && seen) ? (dsum / double(seen)) : dsum;
                        std::memcpy(&lo, &rv, 8u);
                    } else if (func == 8u || func == 9u) {
                        lo = extreme;
                    } else {
                        lo = seen;
                    }
                }
                if (present) {
                    if (out->d_valid_bits) out->d_valid_bits[row >> 6u] |= (1ull << (row & 63u));
                } else {
                    anyNull = true;
                }
                writeRaw(dstPtr, row, ow, lo, hi);
            }
            begin = stop;
        }
        out->row_count = count;
        out->has_nulls = anyNull ? 1u : 0u;
        return (out->has_nulls && !out->d_valid_bits) ? -7 : 0;
    }
    struct Args {
        uint32_t count, func, frame, width, outputWidth, type, hasDefault, filterEnabled;
        int64_t shift, fallback;
        uint32_t startKind, endKind, excludeKind, floatOffset, orderType, orderWidth, orderFlags, reserved;
        uint64_t startOffset, endOffset, avgScaleBits;
    } args{count, func, uint32_t(spec->frame_kind), width(value.dtype), width(out->dtype),
           uint32_t(value.dtype), spec->has_default_value, filtered, spec->lag_lead_offset, spec->default_i64_or_bits,
           frame >= 4 ? uint32_t(ext->start_kind) : 0u, frame >= 4 ? uint32_t(ext->end_kind) : 0u,
           ext ? uint32_t(ext->exclude_kind) : 0u, frame >= 4 && ext->offset_is_float,
           uint32_t(order.dtype), width(order.dtype), frame == 5 ? spec->order_flags[0] : 0u, 0, start, end, avgScale};
    static_assert(sizeof(Args) == 104);
    if (!m8::dispatch("win_eval", count, {ids.data, heads.data, value.d_data, value.d_valid_bits,
        filtered ? ext->d_filter_valid_bits_or_null : nullptr, out->d_data, flags.data,
        order.d_data, order.d_valid_bits}, &args, sizeof(args))) return -6;
    return finish(*out, count, flags.data);
}
}

extern "C" uint32_t tenzza_window_abi_version() { return TENZZA_WINDOW_ABI_VERSION; }

extern "C" int32_t tenzza_window_eval(const Table *table, const Spec *spec, Column *out, int32_t device) {
    return evaluate(table, spec, nullptr, out, device);
}

extern "C" int32_t tenzza_window_eval_general(const Table *table, const Spec *spec, const Ext *ext,
                                              Column *out, int32_t device) {
    return evaluate(table, spec, ext, out, device);
}

extern "C" int32_t tenzza_window_eval_bounded(const Table *table, const Spec *spec, const Bounds *bounds,
                                              Column *out, int32_t device) {
    if (!bounds || !spec || spec->frame_kind < 4) return evaluate(table, spec, nullptr, out, device);
    Ext ext{};
    ext.start_kind = bounds->start_kind;
    ext.end_kind = bounds->end_kind;
    ext.start_offset_i64 = bounds->start_offset;
    ext.end_offset_i64 = bounds->end_offset;
    return evaluate(table, spec, &ext, out, device);
}

extern "C" int32_t tenzza_window_eval_frames(const Table *table, const Spec *specs, const Bounds *bounds,
                                             uint32_t count, Column *out, int32_t device) {
    if (!count || !specs || !out) return -1;
    for (uint32_t index = 0; index < count; ++index) {
        int status = tenzza_window_eval_bounded(table, specs + index, bounds ? bounds + index : nullptr,
                                                out + index, device);
        if (status) return status;
    }
    return 0;
}

extern "C" int32_t tenzza_window_eval_batch(const Table *table, const Spec *specs, uint32_t count,
                                            Column *out, int32_t device) {
    return tenzza_window_eval_frames(table, specs, nullptr, count, out, device);
}

static int32_t orderedArgTopK(const Table &table, const Spec &spec, uint32_t k,
                              uint32_t *ids, uint64_t *count) {
    const uint32_t n = static_cast<uint32_t>(table.row_count);
    *count = 0;
    if (!n) return TENZZA_WIN_OK;
    Temp order(size_t(n) * sizeof(uint32_t)), heads(n);
    if (!order.data || !heads.data) return TENZZA_WIN_ERR_DEVICE_ALLOC;
    int rc = m8::orderGroups(table, nullptr, spec.num_partition_keys, spec.num_order_keys,
                              spec.partition_col_idxs, spec.order_col_idxs, spec.order_flags,
                              order.data, heads.data);
    if (rc) return rc;
    if (!m8::flush()) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    auto *rows = static_cast<uint32_t *>(order.data);
    const auto *flags = static_cast<const uint8_t *>(heads.data);
    const auto *rank = static_cast<const int64_t *>(table.cols[spec.value_col_idx].d_data);
    uint32_t start = 0;
    while (start < n) {
        uint32_t end = start + 1u;
        while (end < n && !(flags[end] & 2u)) {
            if (!(end & 255u) && m8::cancelled()) return TENZZA_ERR_CANCELLED;
            ++end;
        }
        const tenzza::common::arg_topk::Heap heap{rows + start, rank};
        if (m8::cancelled() || !heap.Select(end - start, k, m8::cancelled)) return TENZZA_ERR_CANCELLED;
        const uint32_t kept = std::min(k, end - start);
        std::memcpy(ids + *count, rows + start, kept * sizeof(uint32_t));
        *count += kept;
        start = end;
    }
    return TENZZA_WIN_OK;
}

extern "C" int32_t tenzza_window_qualify_topk(const Table *table, const Spec *spec, int64_t limit,
                                              uint8_t strict, uint32_t *ids, uint64_t *count,
                                              Column *out, int32_t device) {
    if (!table || !spec || !count || device || (table->row_count && !ids)) return -1;
    if (spec->func_kind == tenzza::common::arg_topk::OrderedHeapRank) {
        if (!tenzza::common::arg_topk::Valid(*table, *spec, limit, strict, out))
            return TENZZA_WIN_ERR_INVALID_ARG;
        return orderedArgTopK(*table, *spec, static_cast<uint32_t>(limit), ids, count);
    }
    if (uint32_t(spec->func_kind) > 2 || table->row_count > INT32_MAX ||
        (out && (out->storage_kind || !integer(out->dtype)))) return -2;
    *count = 0;
    if (!table->row_count || limit <= strict) {
        if (out) { out->row_count = 0; out->has_nulls = 0; }
        return 0;
    }
    limit -= strict != 0;
    Temp ranks(table->row_count * 8), keep(table->row_count);
    if (!ranks.data || !keep.data) return -5;
    Column column{};
    column.dtype = TENZZA_DTYPE_I64;
    column.d_data = ranks.data;
    int status = evaluate(table, spec, nullptr, &column, device);
    if (status) return status;
    if (table->row_count <= 8192ull && !m8::shaderValidationEnabled() && !m8::hasPendingWork()) {
        const auto *rPtr = static_cast<const int64_t *>(ranks.data);
        uint64_t nOut = 0;
        for (uint32_t r = 0; r < uint32_t(table->row_count); ++r) {
            if (rPtr[r] <= limit) ids[nOut++] = r;
        }
        *count = nOut;
        if (!out) return 0;
        if (out->row_count && out->row_count < nOut) return -7;
        auto bytes = width(out->dtype);
        if (nOut && !out->d_data) return -1;
        auto *dst = static_cast<uint8_t *>(out->d_data);
        for (uint64_t i = 0; i < nOut; ++i) {
            uint64_t rv = uint64_t(rPtr[ids[i]]);
            std::memcpy(dst + size_t(i) * bytes, &rv, bytes);
        }
        if (out->d_valid_bits) {
            const size_t nW64 = (size_t(nOut) + 63u) / 64u;
            for (size_t w = 0; w < nW64; ++w) {
                uint64_t rem = std::min<uint64_t>(64ull, nOut - w * 64ull);
                out->d_valid_bits[w] = (rem == 64ull) ? ~0ull : ((1ull << rem) - 1ull);
            }
        }
        out->row_count = nOut;
        out->has_nulls = 0u;
        return 0;
    }
    if (!m8::dispatch("win_keep", table->row_count, {ranks.data, keep.data}, &limit, sizeof(limit)) ||
        tenzza_prim_select_nonzero(static_cast<uint8_t *>(keep.data), nullptr, table->row_count, ids, count, 0)) return -6;
    if (!out) return 0;
    if (out->row_count && out->row_count < *count) return -7;
    auto bytes = width(out->dtype);
    if (*count && !out->d_data) return -1;
    if (*count && !m8::dispatch("win_compact", *count, {ranks.data, ids, out->d_data}, &bytes, sizeof(bytes))) return -6;
    return finish(*out, *count, nullptr);
}
