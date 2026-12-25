// SPDX-License-Identifier: Apache-2.0
#include "expr/tzdb_zone.hpp"
#include "common/semantics/tzdb_zone_table.hpp"
#include "runtime/device_context.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <algorithm>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace tenzza::expr::tzdb {
namespace {

using CommonPosixTz = tenzza::common::tzdb::PosixTz;
using CommonZoneView = tenzza::common::tzdb::ZoneView;

struct CachedDeviceZone {
    Transition *d_entries = nullptr;
    uint32_t count = 0;
    int32_t initial = 0;
    CommonPosixTz posix{};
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

bool LookupOrUploadZone(std::string_view name, int32_t device, CommonZoneView &view_out) {
    DeviceZoneCache &cache = CacheFor(runtime::GetDeviceContext(device));
    const std::string key(name.data(), name.size());
    {
        std::lock_guard<std::mutex> guard(cache.mutex);
        auto it = cache.zones.find(key);
        if (it != cache.zones.end()) {
            const CachedDeviceZone &z = it->second;
            view_out = CommonZoneView{z.d_entries, z.count, z.initial, z.posix, z.proleptic};
            return true;
        }
    }

    tenzza::common::tzdb::ParsedHostZone parsed{};
    if (!tenzza::common::tzdb::ResolveZoneHost(name, parsed)) {
        return false;
    }

    std::lock_guard<std::mutex> guard(cache.mutex);
    auto it = cache.zones.find(key);
    if (it != cache.zones.end()) {
        const CachedDeviceZone &z = it->second;
        view_out = CommonZoneView{z.d_entries, z.count, z.initial, z.posix, z.proleptic};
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
    view_out =
        CommonZoneView{entry.d_entries, entry.count, entry.initial, entry.posix, entry.proleptic};
    return true;
}

__global__ void ZoneKernel(const int64_t *input, const uint64_t *valid, uint64_t rows,
                           CommonZoneView zone, int32_t op, int32_t part, int64_t *output,
                           uint32_t *unsupported) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < rows; row += stride) {
        if (valid && ((valid[row / 64] >> (row % 64)) & 1ULL) == 0) {
            output[row] = 0;
            continue;
        }
        int64_t result = 0;
        if (!tenzza::common::tzdb::Evaluate(zone, op, part, input[row], result)) {
            atomicExch(unsupported, 1u);
        }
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
         spec.date_part >
             (spec.op_kind == TENZZA_TZ_DATE_TRUNC ? TENZZA_TZ_PART_YEAR : TENZZA_TZ_PART_DOY))) {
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

    CommonZoneView view{};
    if (!LookupOrUploadZone({spec.h_tz_name, spec.tz_name_len}, device, view)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (!rows) {
        if (format) {
            return tenzza_expr_eval_strftime(&src, spec.h_fmt_utf8, spec.fmt_len, &dst, device);
        }
        dst.row_count = 0;
        dst.has_nulls = 0;
        return TENZZA_EXPR_OK;
    }

    tenzza::runtime::StreamScopedDeviceBuf scratch(device, nullptr);
    const uint64_t scratch_elems = (format ? rows : 0ULL) + 1ULL;
    if (!scratch.AllocElems<int64_t>(scratch_elems)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    int64_t *scratch_data = scratch.As<int64_t>();
    auto *error = reinterpret_cast<uint32_t *>(scratch_data + (format ? rows : 0ULL));
    if (hipMemset(error, 0, sizeof(uint32_t)) != hipSuccess) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    auto *output = format ? scratch_data : static_cast<int64_t *>(dst.d_data);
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
            if (hipMemcpy(dst.d_valid_bits, src.d_valid_bits, mask_bytes,
                          hipMemcpyDeviceToDevice) != hipSuccess) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
        } else if (hipMemset(dst.d_valid_bits, 0xff, mask_bytes) != hipSuccess) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if (hipStreamSynchronize(nullptr) != hipSuccess) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    dst.row_count = rows;
    dst.has_nulls = src.has_nulls;
    return TENZZA_EXPR_OK;
}

} // namespace
} // namespace tenzza::expr::tzdb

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
