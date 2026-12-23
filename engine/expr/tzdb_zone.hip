#include "expr/tzdb_zone.hpp"
#include "runtime/device_context.hpp"

#include <algorithm>
#include <mutex>
#include <string_view>
#include <unordered_map>

namespace tenzza::expr::tzdb {
namespace {

bool ResolveZone(std::string_view name, Zone &zone) {
    if (name.size() == 6 && (name.front() == '+' || name.front() == '-') && name[3] == ':') {
        const auto digit = [](char value) { return value >= '0' && value <= '9'; };
        if (!digit(name[1]) || !digit(name[2]) || !digit(name[4]) || !digit(name[5])) return false;
        const int hours = 10 * (name[1] - '0') + (name[2] - '0');
        const int minutes = 10 * (name[4] - '0') + (name[5] - '0');
        if (hours > 23 || minutes > 59) return false;
        zone = {nullptr, 0, 0, (hours * 60 + minutes) * (name.front() == '-' ? -60 : 60)};
        return true;
    }
    for (const Zone &candidate : kZones) {
        if (name == candidate.name) {
            zone = candidate;
            return true;
        }
    }
    return false;
}

struct DeviceTable {
    std::once_flag once;
    Transition *data = nullptr;
};

DeviceTable &TableFor(const runtime::DeviceContext &context) {
    static std::mutex mutex;
    static std::unordered_map<const runtime::DeviceContext *, DeviceTable> tables;
    std::lock_guard<std::mutex> guard(mutex);
    return tables[&context];
}

ZoneView Upload(const Zone &zone, int32_t device) {
    if (zone.count <= 1) return {nullptr, 0, zone.initial};
    DeviceTable &table = TableFor(runtime::GetDeviceContext(device));
    std::call_once(table.once, [&table]() {
        Transition *data = nullptr;
        if (hipMalloc(&data, sizeof(kTransitions)) != hipSuccess) {
            throw TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        if (hipMemcpy(data, kTransitions, sizeof(kTransitions), hipMemcpyHostToDevice) != hipSuccess ||
            hipStreamSynchronize(nullptr) != hipSuccess) {
            hipFree(data);
            throw TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        table.data = data;
    });
    return {table.data + zone.begin, zone.count, zone.initial};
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
    ~Workspace() { if (data) hipFree(data); }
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
    Zone zone{};
    if (!ResolveZone({spec.h_tz_name, spec.tz_name_len}, zone)) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (rows >= SIZE_MAX / sizeof(int64_t)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    DeviceGuard device_guard;
    if (!device_guard.Set(device)) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (!rows) {
        if (format) return tenzza_expr_eval_strftime(&src, spec.h_fmt_utf8, spec.fmt_len, &dst, device);
        dst.row_count = 0;
        dst.has_nulls = 0;
        return TENZZA_EXPR_OK;
    }

    const ZoneView view = Upload(zone, device);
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
