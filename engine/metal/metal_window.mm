#include "metal_context.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_window_api.h"
#include <algorithm>
#include <bit>
#include <cmath>

namespace m8 {
int orderGroups(const TenzzaTableDesc &, const TenzzaTableDesc *, uint32_t, uint32_t,
                const uint32_t *, const uint32_t *, const uint32_t *, void *, void *);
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
                if (f[base + b]) mask |= (1ull << b);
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
    if (frame == 3 || frame > 6 || spec->ignore_nulls || (ext && ext->ignore_nulls) ||
        (spec->has_exclude_clause && (!ext || !ext->exclude_kind)) ||
        (ext && uint32_t(ext->exclude_kind) > 3)) return -3;
    Column order{};
    uint64_t start = 0, end = 0;
    if (frame >= 4) {
        if (!ext || uint32_t(ext->start_kind) > 3 || ext->end_kind < 1 || ext->end_kind > 4) return -3;
        if (frame == 5 && (ext->start_kind % 2 || ext->end_kind % 2)) {
            if (spec->num_order_keys != 1 || spec->order_col_idxs[0] >= table->num_cols) return -3;
            order = table->cols[spec->order_col_idxs[0]];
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
        if (!value.d_data || value.row_count < count) return -1;
        if (value.storage_kind || !width(value.dtype) || width(value.dtype) > 8) return -2;
    }
    if (copying ? out->dtype != value.dtype : func == 5 ? (out->dtype != 12 || value.dtype > 7) :
        (func == 6 || func == 7 || func >= 20) ? out->dtype != 9 : !integer(out->dtype)) return -2;
    const bool filtered = ext && ext->has_filter;
    if ((spec->has_filter_clause && !filtered) || (filtered && (!ext->d_filter_valid_bits_or_null ||
        func < 5 || func > 11))) return -2;
    if ((func == 3 || func == 4 || func == 14 || func == 15) &&
        (spec->lag_lead_offset > INT32_MAX || spec->lag_lead_offset < -INT32_MAX)) return -9;
    Temp ids(size_t(count)*4), heads(count), flags(count);
    if (!ids.data || !heads.data || !flags.data) return -5;
    m8::BatchScope batch;
    int status = m8::orderGroups(*table, nullptr, spec->num_partition_keys, spec->num_order_keys,
        spec->partition_col_idxs, spec->order_col_idxs, spec->order_flags, ids.data, heads.data);
    if (status) return status;
    struct Args {
        uint32_t count, func, frame, width, outputWidth, type, hasDefault, filterEnabled;
        int64_t shift, fallback;
        uint32_t startKind, endKind, excludeKind, floatOffset, orderType, orderWidth, orderFlags, reserved;
        uint64_t startOffset, endOffset;
    } args{count, func, uint32_t(spec->frame_kind), width(value.dtype), width(out->dtype),
           uint32_t(value.dtype), spec->has_default_value, filtered, spec->lag_lead_offset, spec->default_i64_or_bits,
           frame >= 4 ? uint32_t(ext->start_kind) : 0u, frame >= 4 ? uint32_t(ext->end_kind) : 0u,
           ext ? uint32_t(ext->exclude_kind) : 0u, frame >= 4 && ext->offset_is_float,
           uint32_t(order.dtype), width(order.dtype), frame == 5 ? spec->order_flags[0] : 0u, 0, start, end};
    static_assert(sizeof(Args) == 96);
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

extern "C" int32_t tenzza_window_qualify_topk(const Table *table, const Spec *spec, int64_t limit,
                                              uint8_t strict, uint32_t *ids, uint64_t *count,
                                              Column *out, int32_t device) {
    if (!table || !spec || !count || device || (table->row_count && !ids)) return -1;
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
    if (!m8::dispatch("win_keep", table->row_count, {ranks.data, keep.data}, &limit, sizeof(limit)) ||
        tenzza_prim_select_nonzero(static_cast<uint8_t *>(keep.data), nullptr, table->row_count, ids, count, 0)) return -6;
    if (!out) return 0;
    if (out->row_count && out->row_count < *count) return -7;
    auto bytes = width(out->dtype);
    if (*count && !out->d_data) return -1;
    if (*count && !m8::dispatch("win_compact", *count, {ranks.data, ids, out->d_data}, &bytes, sizeof(bytes))) return -6;
    return finish(*out, *count, nullptr);
}
