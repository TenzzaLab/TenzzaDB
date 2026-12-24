// SPDX-License-Identifier: Apache-2.0
// Lean C ABI forwarding wrapper for bounded Top-N with optional inline sort-key expressions.
// Exports: tenzza_sort_tiny_alu_topn
// Delegates Top-N execution directly to tenzza_sort_multi_key_expr_filtered /
// tenzza_sort_multi_key_filtered (sort_topk_fast + gpu_multi_key_sort), with fallback
// key-expression materialization via tenzza_expr_eval_tiny_alu -> tenzza_expr_jit_eval ->
// tenzza_expr_eval_vm. Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "tenzza_expr_api.h"
#include "tenzza_sort_api.h"
#include "runtime/cancellation.hpp"
#include "runtime/runtime_policy.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace tenzza::sort::tiny_topn {
namespace {

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_SORT_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_SORT_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TENZZA_SORT_ERR_INVALID_ARG;
    return TENZZA_SORT_OK;
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline size_t FixedWidthForSortDType(int32_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL:
        return 1u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:
        return 2u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
        return 4u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:
        return 8u;
    default:
        return 0u;
    }
}

inline int32_t MapExprStatusToSortStatus(int32_t erc) {
    switch (erc) {
    case TENZZA_EXPR_OK:
        return TENZZA_SORT_OK;
    case TENZZA_EXPR_ERR_NON_BINARY_COLLATION:
        return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
    case TENZZA_EXPR_ERR_DEVICE_ALLOC:
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    case TENZZA_EXPR_ERR_INVALID_ARG:
        return TENZZA_SORT_ERR_INVALID_ARG;
    case TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE:
    case TENZZA_EXPR_ERR_UNSUPPORTED:
        return TENZZA_SORT_ERR_UNSUPPORTED;
    default:
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
}

inline int32_t EvalSortKeyExprToFlatView(const TenzzaExprProgramDesc *prog,
                                         const TenzzaTableDesc *input_table,
                                         const uint64_t *d_filter_bitmask_or_null,
                                         int32_t device_id,
                                         std::vector<tenzza::runtime::StreamScopedDeviceBuf> &temp_bufs,
                                         TenzzaColumnView &view_out) {
    const uint64_t n = input_table->row_count;
    const int32_t out_dt = static_cast<int32_t>(prog->output_dtype);
    const size_t elem_w = FixedWidthForSortDType(out_dt);
    if (elem_w == 0u) return TENZZA_SORT_ERR_UNSUPPORTED;

    view_out = TenzzaColumnView{};
    view_out.row_count = n;
    view_out.dtype = out_dt;
    view_out.storage_kind = TENZZA_STORAGE_FLAT;
    view_out.has_nulls = 1u;

    size_t data_bytes = 0u;
    if (MulOverflow(static_cast<size_t>(n), elem_w, &data_bytes)) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }
    const size_t valid_words = static_cast<size_t>((n + 63ULL) >> 6u);
    size_t valid_bytes = 0u;
    if (MulOverflow(valid_words, sizeof(uint64_t), &valid_bytes)) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }
    tenzza::runtime::StreamScopedDeviceBuf data_buf(device_id, nullptr);
    tenzza::runtime::StreamScopedDeviceBuf valid_buf(device_id, nullptr);
    if (!data_buf.Alloc(static_cast<uint64_t>(data_bytes == 0u ? 16u : data_bytes)) ||
        !valid_buf.Alloc(static_cast<uint64_t>(valid_bytes == 0u ? 16u : valid_bytes))) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }

    view_out.d_data = data_buf.ptr;
    view_out.d_valid_bits = valid_buf.As<uint64_t>();
    temp_bufs.push_back(std::move(data_buf));
    temp_bufs.push_back(std::move(valid_buf));

    const uint32_t eff_num_inputs =
        (prog->num_inputs > 0u) ? static_cast<uint32_t>(prog->num_inputs) : input_table->num_cols;
    const TenzzaColumnView *eff_inputs = (eff_num_inputs > 0u) ? input_table->cols : nullptr;

    int32_t erc = TENZZA_EXPR_ERR_UNSUPPORTED;
    if (!tenzza::runtime::IsSpecializationsDisabledEffective(prog)) {
        erc = tenzza_expr_eval_tiny_alu(prog, eff_inputs, eff_num_inputs,
                                        d_filter_bitmask_or_null, &view_out, device_id);
        if (erc == TENZZA_EXPR_ERR_UNSUPPORTED) {
            const int32_t jrc = tenzza_expr_jit_eval(prog, eff_inputs, eff_num_inputs, nullptr, 0u,
                                                     /*block_for_compile=*/0u, &view_out, device_id);
            if (jrc == TENZZA_EXPR_JIT_HIT_EXECUTED) {
                erc = TENZZA_EXPR_OK;
            } else if (jrc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE ||
                       jrc == TENZZA_EXPR_ERR_NON_BINARY_COLLATION ||
                       jrc == TENZZA_EXPR_ERR_DEVICE_ALLOC ||
                       jrc == TENZZA_EXPR_ERR_INVALID_ARG) {
                erc = jrc;
            }
        }
    }
    if (erc == TENZZA_EXPR_ERR_UNSUPPORTED) {
        erc = tenzza_expr_eval_vm(prog, eff_inputs, eff_num_inputs, nullptr, 0u, &view_out,
                                  device_id);
    }
    return MapExprStatusToSortStatus(erc);
}

} // namespace
} // namespace tenzza::sort::tiny_topn

extern "C" int32_t tenzza_sort_tiny_alu_topn(
    const TenzzaTableDesc *input_table, const TenzzaSortPlanDesc *plan,
    const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
    const uint64_t *d_filter_bitmask_or_null, uint32_t *d_out_row_ids, uint64_t *h_out_count,
    int32_t device_id) {
    using namespace tenzza::sort::tiny_topn;

    if (!input_table || !plan || !h_out_count) return TENZZA_SORT_ERR_INVALID_ARG;
    *h_out_count = 0ULL;

    if (plan->num_keys == 0u || plan->num_keys > TENZZA_SORT_MAX_KEYS || !plan->keys) {
        return TENZZA_SORT_ERR_INVALID_ARG;
    }
    if (input_table->num_cols > 0u && !input_table->cols) return TENZZA_SORT_ERR_INVALID_ARG;
    if (plan->has_limit == 0u || plan->limit_k == 0ULL) return TENZZA_SORT_ERR_UNSUPPORTED;

    const uint64_t n = input_table->row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    if (tenzza::runtime::IsSpecializationsDisabledEffective(nullptr)) {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }
    if (key_expr_progs_or_null != nullptr) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (key_expr_progs_or_null[k] != nullptr &&
                (key_expr_progs_or_null[k]->flags & TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS) !=
                    0u) {
                return TENZZA_SORT_ERR_UNSUPPORTED;
            }
        }
    }

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_SORT_OK) return drc;

    bool any_expr = false;
    if (key_expr_progs_or_null != nullptr) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (key_expr_progs_or_null[k] != nullptr) {
                any_expr = true;
                break;
            }
        }
    }

    if (!any_expr) {
        return tenzza_sort_multi_key_filtered(input_table, plan, d_filter_bitmask_or_null,
                                              d_out_row_ids, h_out_count, device_id);
    }

    // Primary zero-materialization Top-K + multi-key cascade path.
    const int32_t direct_rc = tenzza_sort_multi_key_expr_filtered(
        input_table, plan, key_expr_progs_or_null, d_filter_bitmask_or_null, d_out_row_ids,
        h_out_count, device_id);
    if (direct_rc != TENZZA_SORT_ERR_UNSUPPORTED) {
        return direct_rc;
    }

    // Fallback: evaluate key expressions via TinyAlu / E5 JIT / E3 VM (supports FIXED_COMP inputs
    // and extended opcodes outside inline E3) and delegate Top-N to tenzza_sort_multi_key_filtered.
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaSortKeySpec &ks = plan->keys[k];
        const TenzzaExprProgramDesc *prog = key_expr_progs_or_null[k];
        if (prog != nullptr) {
            if (ks.collation_is_non_binary != 0u || prog->collation_is_non_binary != 0u) {
                return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
            }
            if (ks.use_exact_lex_dict != 0u) return TENZZA_SORT_ERR_UNSUPPORTED;
            if (prog->num_instructions == 0u ||
                prog->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
                prog->num_inputs > input_table->num_cols) {
                return TENZZA_SORT_ERR_INVALID_ARG;
            }
            if (FixedWidthForSortDType(static_cast<int32_t>(prog->output_dtype)) == 0u) {
                return TENZZA_SORT_ERR_UNSUPPORTED;
            }
        } else {
            if (ks.col_idx >= input_table->num_cols) return TENZZA_SORT_ERR_INVALID_ARG;
            const TenzzaColumnView &cv = input_table->cols[ks.col_idx];
            if (cv.row_count != n) return TENZZA_SORT_ERR_INVALID_ARG;
            if (cv.dtype == TENZZA_DTYPE_VARCHAR && ks.collation_is_non_binary != 0u) {
                return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
            }
        }
    }

    if (n == 0ULL) {
        *h_out_count = 0ULL;
        return TENZZA_SORT_OK;
    }

    std::vector<tenzza::runtime::StreamScopedDeviceBuf> temp_bufs;
    std::vector<TenzzaColumnView> eff_cols;
    eff_cols.reserve(static_cast<size_t>(input_table->num_cols) + plan->num_keys);
    for (uint32_t c = 0u; c < input_table->num_cols; ++c) {
        eff_cols.push_back(input_table->cols[c]);
    }

    TenzzaSortKeySpec eff_keys[TENZZA_SORT_MAX_KEYS]{};
    std::memcpy(eff_keys, plan->keys, plan->num_keys * sizeof(TenzzaSortKeySpec));
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaExprProgramDesc *prog = key_expr_progs_or_null[k];
        if (prog == nullptr) continue;
        TenzzaColumnView key_view{};
        const int32_t erc = EvalSortKeyExprToFlatView(prog, input_table, d_filter_bitmask_or_null,
                                                      device_id, temp_bufs, key_view);
        if (erc != TENZZA_SORT_OK) return erc;
        eff_keys[k].col_idx = static_cast<uint32_t>(eff_cols.size());
        eff_keys[k].use_exact_lex_dict = 0u;
        eff_cols.push_back(key_view);
    }

    TenzzaTableDesc eff_table = *input_table;
    eff_table.cols = eff_cols.data();
    eff_table.num_cols = static_cast<uint32_t>(eff_cols.size());

    TenzzaSortPlanDesc eff_plan = *plan;
    eff_plan.keys = eff_keys;

    return tenzza_sort_multi_key_filtered(&eff_table, &eff_plan, d_filter_bitmask_or_null,
                                          d_out_row_ids, h_out_count, device_id);
}
