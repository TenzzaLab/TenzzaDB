#include "tenzza_setop_api.h"
#include "tenzza_primitives_api.h"

namespace {
int32_t primitiveStatus(int32_t status) {
    switch (status) {
    case TENZZA_PRIM_OK: return TENZZA_SETOP_OK;
    case TENZZA_PRIM_ERR_INVALID_ARG: return TENZZA_SETOP_ERR_INVALID_ARG;
    case TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE: return TENZZA_SETOP_ERR_UNSUPPORTED_OP;
    case TENZZA_PRIM_ERR_DEVICE_ALLOC: return TENZZA_SETOP_ERR_DEVICE_ALLOC;
    default: return TENZZA_SETOP_ERR_KERNEL_LAUNCH;
    }
}

int32_t expressionStatus(int32_t status) {
    switch (status) {
    case TENZZA_EXPR_ERR_INVALID_ARG: return TENZZA_SETOP_ERR_INVALID_ARG;
    case TENZZA_EXPR_ERR_UNSUPPORTED:
    case TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE: return TENZZA_SETOP_ERR_UNSUPPORTED_OP;
    case TENZZA_EXPR_ERR_NON_BINARY_COLLATION: return TENZZA_SETOP_ERR_NON_BINARY_COLLATION;
    case TENZZA_EXPR_ERR_DEVICE_ALLOC: return TENZZA_SETOP_ERR_DEVICE_ALLOC;
    default: return TENZZA_SETOP_ERR_KERNEL_LAUNCH;
    }
}

struct PredicateBuffer {
    void *data = nullptr;
    ~PredicateBuffer() { if (data) tenzza_device_free(data, 0); }
};
}

extern "C" int32_t tenzza_ra_filter_project(const TenzzaTableDesc *input,
        const TenzzaExprProgramDesc *predicate, const uint32_t *projection, uint32_t numProjected,
        uint32_t *rowIds, uint64_t *outCount, int32_t device) {
    if (!input || !outCount || (input->num_cols && !input->cols) || (numProjected && !projection))
        return TENZZA_SETOP_ERR_INVALID_ARG;
    if (predicate && predicate->collation_is_non_binary) return TENZZA_SETOP_ERR_NON_BINARY_COLLATION;
    if (predicate && predicate->output_dtype != TENZZA_DTYPE_BOOL) return TENZZA_SETOP_ERR_UNSUPPORTED_OP;

    const uint64_t rows = input->row_count;
    for (uint32_t slot = 0; slot < numProjected; ++slot) {
        if (projection[slot] >= input->num_cols) return TENZZA_SETOP_ERR_INVALID_ARG;
        const auto &column = input->cols[projection[slot]];
        if (column.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT ||
            column.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            column.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            if (column.row_count != rows) return TENZZA_SETOP_ERR_INVALID_ARG;
            continue;
        }
        if (column.storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_SETOP_ERR_UNSUPPORTED_OP;
        if (column.row_count != rows || column.dtype < TENZZA_DTYPE_I8 || column.dtype > TENZZA_DTYPE_I128)
            return TENZZA_SETOP_ERR_INVALID_ARG;
        if (!rows) continue;
        if (column.dtype == TENZZA_DTYPE_VARCHAR) {
            if (!column.d_offs || (column.byte_count && !column.d_data)) return TENZZA_SETOP_ERR_INVALID_ARG;
        } else if (!column.d_data) return TENZZA_SETOP_ERR_INVALID_ARG;
    }
    if (device || rows > UINT32_MAX || (rows && !rowIds)) return TENZZA_SETOP_ERR_INVALID_ARG;
    if (!rows) {
        *outCount = 0;
        return TENZZA_SETOP_OK;
    }

    TenzzaColumnView output{};
    output.row_count = rows;
    output.storage_kind = TENZZA_STORAGE_FLAT;
    if (!predicate) {
        output.dtype = TENZZA_DTYPE_U32;
        output.d_data = rowIds;
        const auto status = tenzza_prim_elementwise_where(TENZZA_EW_ARANGE, nullptr, nullptr, nullptr,
                                                          0, 1, &output, device);
        if (status == TENZZA_PRIM_OK) *outCount = rows;
        return primitiveStatus(status);
    }

    if (rows > INT32_MAX) return TENZZA_SETOP_ERR_UNSUPPORTED_OP;
    const uint64_t flagBytes = (rows + 255) & ~uint64_t{255};
    const uint64_t maskBytes = ((rows + 63) / 64) * sizeof(uint64_t);
    PredicateBuffer buffer;
    if (tenzza_device_alloc(flagBytes + maskBytes, &buffer.data, device) || !buffer.data)
        return TENZZA_SETOP_ERR_DEVICE_ALLOC;
    auto *flags = static_cast<uint8_t *>(buffer.data);
    output.dtype = TENZZA_DTYPE_BOOL;
    output.d_data = flags;
    output.d_valid_bits = reinterpret_cast<uint64_t *>(flags + flagBytes);
    auto status = tenzza_expr_eval_vm(predicate, input->cols, input->num_cols, nullptr, 0, &output, device);
    if (status == TENZZA_EXPR_ERR_UNSUPPORTED || status == TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE)
        status = tenzza_expr_eval_microtile(predicate, input->cols, input->num_cols, nullptr, 0, &output, device);
    if (status != TENZZA_EXPR_OK) return expressionStatus(status);
    return primitiveStatus(tenzza_prim_select_nonzero(flags, output.d_valid_bits, rows, rowIds, outCount, device));
}
