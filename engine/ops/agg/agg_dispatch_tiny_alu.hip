// SPDX-License-Identifier: Apache-2.0
// F1/F2 inline E3 fused kernels, Tiny ALU host compiler, and public grouped_agg_v2 C ABI entrypoints.

#include "ops/agg/grouped_agg_internal.hpp"
#include "ops/agg/agg_tiny_alu_device.hpp"
#include "expr/jit_codegen/stage_ir.hpp"
#include "expr/jit_codegen/stage_launch_gpu.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/runtime_policy.hpp"
#include "tenzza_join_api.h"

namespace tenzza::agg {
namespace {

inline bool IsAggSpecializationsDisabled(const TenzzaAggPlanDesc *plan,
                                         const TenzzaAggFusedExprInput *fused) {
    if (tenzza::runtime::IsSpecializationsDisabledEffective(nullptr)) return true;
    if (fused != nullptr) {
        if (tenzza::runtime::IsSpecializationsDisabledEffective(fused->filter_prog_or_null)) {
            return true;
        }
        if (plan != nullptr) {
            if (fused->key_progs_or_null != nullptr && plan->num_keys <= TENZZA_AGG_MAX_KEYS) {
                for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                    if (tenzza::runtime::IsSpecializationsDisabledEffective(
                            fused->key_progs_or_null[k])) {
                        return true;
                    }
                }
            }
            if (fused->agg_progs_or_null != nullptr && plan->num_aggs <= TENZZA_AGG_MAX_AGGS) {
                for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
                    if (tenzza::runtime::IsSpecializationsDisabledEffective(
                            fused->agg_progs_or_null[a])) {
                        return true;
                    }
                }
            }
        }
    }
    if (plan != nullptr) {
        if (plan->keys != nullptr && plan->num_keys <= TENZZA_AGG_MAX_KEYS) {
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                if (plan->keys[k].is_expr != 0u &&
                    tenzza::runtime::IsSpecializationsDisabledEffective(
                        plan->keys[k].expr_program_or_null)) {
                    return true;
                }
            }
        }
        if (plan->aggs != nullptr && plan->num_aggs <= TENZZA_AGG_MAX_AGGS) {
            for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
                if (plan->aggs[a].has_expr_input != 0u &&
                    tenzza::runtime::IsSpecializationsDisabledEffective(
                        plan->aggs[a].expr_input_or_null)) {
                    return true;
                }
            }
        }
    }
    return false;
}

__global__ void GatherInlineKeyExprByRowIdsKernel(
    tenzza::expr::inlined::ExprInlineProgramRef kref, const uint32_t *row_ids, uint64_t out_count,
    void *dst_data, uint64_t *dst_valid, uint32_t *d_any_null, uint32_t *d_overflow) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ FilterProgSmemFast s_kp;
    tenzza::expr::inlined::LoadInlineProgramToShared(kref, s_kp.prog, s_kp.meta, s_kp.inputs);

    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint8_t dt = kref.output_dtype;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_count) {
            const uint32_t r = row_ids[i];
            if (r == kEmptyRowId) {
                tenzza::expr::StoreScalar64ToCol(dst_data, dt, i, 0ULL);
            } else {
                const auto res =
                    tenzza::expr::inlined::EvalFixedExprRow64Call(&s_kp.prog, &s_kp.meta, s_kp.inputs, r);
                if (res.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    tenzza::expr::StoreScalar64ToCol(dst_data, dt, i, 0ULL);
                } else if (res.valid == 0u) {
                    tenzza::expr::StoreScalar64ToCol(dst_data, dt, i, 0ULL);
                } else {
                    if (dt == TENZZA_DTYPE_F32) {
                        static_cast<float *>(dst_data)[i] = tenzza::runtime::semantics::CanonicalizeNaNF32(
                            tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(res.val)));
                    } else if (dt == TENZZA_DTYPE_F64) {
                        static_cast<double *>(dst_data)[i] = tenzza::runtime::semantics::CanonicalizeNaNF64(
                            tenzza::runtime::semantics::BitsToDouble(res.val));
                    } else {
                        tenzza::expr::StoreScalar64ToCol(dst_data, dt, i, res.val);
                    }
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_count, dst_valid, d_any_null);
    }
}

__launch_bounds__(256, 2)
__global__ void EvalInlineFilterToBitmaskKernel(
    tenzza::expr::inlined::ExprInlineProgramRef fref, const uint64_t *existing_filter_or_null,
    uint64_t num_rows, uint64_t *dst_bitmask, uint64_t *d_pass_cnt, uint32_t *d_overflow) {
    __shared__ uint8_t s_pass[kBlockThreads];
    __shared__ uint8_t s_bytes[32u];
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ FilterProgSmemFast s_fp;
    tenzza::expr::inlined::LoadInlineProgramToShared(fref, s_fp.prog, s_fp.meta, s_fp.inputs);

    const uint32_t tid = threadIdx.x;
    const uint64_t num_words = NumBitmaskWords(num_rows);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_pass = 0ULL;
    bool local_ovf = false;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < num_rows; block_row += block_stride) {
        const uint64_t r = block_row + tid;
        uint8_t p = 0u;
        if (r < num_rows && !local_ovf) {
            if (existing_filter_or_null == nullptr || RowIsValid(existing_filter_or_null, r)) {
                const auto res =
                    tenzza::expr::inlined::EvalFixedExprRow64Call(&s_fp.prog, &s_fp.meta, s_fp.inputs, r);
                if (res.overflow != 0u) {
                    local_ovf = true;
                } else if (res.valid != 0u && res.val != 0ULL) {
                    p = 1u;
                    ++local_pass;
                }
            }
        }
        s_pass[tid] = p;
        __syncthreads();
        if (tid < 32u) {
            const uint32_t base = tid << 3u;
            uint32_t bval = 0u;
            bval |= static_cast<uint32_t>(s_pass[base + 0u]);
            bval |= static_cast<uint32_t>(s_pass[base + 1u]) << 1u;
            bval |= static_cast<uint32_t>(s_pass[base + 2u]) << 2u;
            bval |= static_cast<uint32_t>(s_pass[base + 3u]) << 3u;
            bval |= static_cast<uint32_t>(s_pass[base + 4u]) << 4u;
            bval |= static_cast<uint32_t>(s_pass[base + 5u]) << 5u;
            bval |= static_cast<uint32_t>(s_pass[base + 6u]) << 6u;
            bval |= static_cast<uint32_t>(s_pass[base + 7u]) << 7u;
            s_bytes[tid] = static_cast<uint8_t>(bval);
        }
        __syncthreads();
        if (tid < 4u) {
            const uint64_t w = (block_row >> 6u) + tid;
            if (w < num_words) {
                const uint32_t b0 = tid << 3u;
                const uint64_t word =
                    static_cast<uint64_t>(s_bytes[b0 + 0u]) |
                    (static_cast<uint64_t>(s_bytes[b0 + 1u]) << 8u) |
                    (static_cast<uint64_t>(s_bytes[b0 + 2u]) << 16u) |
                    (static_cast<uint64_t>(s_bytes[b0 + 3u]) << 24u) |
                    (static_cast<uint64_t>(s_bytes[b0 + 4u]) << 32u) |
                    (static_cast<uint64_t>(s_bytes[b0 + 5u]) << 40u) |
                    (static_cast<uint64_t>(s_bytes[b0 + 6u]) << 48u) |
                    (static_cast<uint64_t>(s_bytes[b0 + 7u]) << 56u);
                dst_bitmask[w] = word;
            }
        }
    }

    if (local_ovf) atomicOr(d_overflow, 1u);
    s_cnt[tid] = local_pass;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(d_pass_cnt, s_cnt[0]);
}

__global__ void BoolColToBitmaskKernel(const uint8_t *src_bool, const uint64_t *src_valid,
                                       const uint64_t *existing_filter_or_null, uint64_t num_rows,
                                       uint64_t *dst_bitmask, uint64_t *d_pass_cnt) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t num_words = NumBitmaskWords(num_rows);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint64_t local_pass = 0ULL;

    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; w < num_words;
         w += stride) {
        const uint64_t base = w << 6u;
        const uint64_t remain = num_rows - base;
        const uint32_t lim = (remain < 64ULL) ? static_cast<uint32_t>(remain) : 64u;
        const uint64_t ext_w = existing_filter_or_null ? existing_filter_or_null[w] : ~0ULL;
        const uint64_t val_w = src_valid ? src_valid[w] : ~0ULL;
        uint64_t out_w = 0ULL;
        for (uint32_t b = 0u; b < lim; ++b) {
            if (((ext_w >> b) & 1ULL) != 0ULL && ((val_w >> b) & 1ULL) != 0ULL &&
                src_bool[base + b] != 0u) {
                out_w |= (1ULL << b);
            }
        }
        dst_bitmask[w] = out_w;
        local_pass += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(out_w)));
    }
    s_cnt[tid] = local_pass;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(d_pass_cnt, s_cnt[0]);
}

int32_t MapExprStatus(int32_t erc) {
    switch (erc) {
    case TENZZA_EXPR_OK: return TENZZA_AGG_OK;
    case TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE: return TENZZA_AGG_ERR_OVERFLOW;
    case TENZZA_EXPR_ERR_NON_BINARY_COLLATION: return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
    case TENZZA_EXPR_ERR_DEVICE_ALLOC: return TENZZA_AGG_ERR_DEVICE_ALLOC;
    case TENZZA_EXPR_ERR_INVALID_ARG: return TENZZA_AGG_ERR_INVALID_ARG;
    case TENZZA_EXPR_ERR_UNSUPPORTED: return TENZZA_AGG_ERR_UNSUPPORTED;
    default: return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
}

int32_t EvalExprColsToTempView(const TenzzaExprProgramDesc *prog, const TenzzaColumnView *cols,
                               uint32_t num_cols, uint64_t rows, int32_t device_id,
                               GaggResolvedContext &ctx, ScratchBudgetTracker &tracker,
                               TenzzaColumnView &view_out) {
    if (!prog) return TENZZA_AGG_ERR_INVALID_ARG;
    if (prog->collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
    const int32_t out_dt = static_cast<int32_t>(prog->output_dtype);

    view_out = TenzzaColumnView{};
    view_out.row_count = rows;
    view_out.dtype = out_dt;
    view_out.storage_kind = TENZZA_STORAGE_FLAT;

    DeviceBuf data_buf;
    DeviceBuf valid_buf;
    DeviceBuf off_buf;
    DeviceBuf len_buf;
    if (rows > 0ULL) {
        const size_t valid_bytes = static_cast<size_t>(NumBitmaskWords(rows)) * sizeof(uint64_t);
        if (!valid_buf.Alloc(valid_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        view_out.d_valid_bits = valid_buf.As<uint64_t>();
        if (out_dt == TENZZA_DTYPE_VARCHAR) {
            if (!off_buf.Alloc(static_cast<size_t>(rows + 1ULL) * sizeof(uint32_t), &tracker) ||
                !len_buf.Alloc(static_cast<size_t>(rows) * sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            uint64_t est_bytes = rows * 32ULL;
            for (uint32_t c = 0u; c < num_cols; ++c) {
                if (cols[c].dtype == TENZZA_DTYPE_VARCHAR && cols[c].byte_count > est_bytes) {
                    est_bytes = cols[c].byte_count;
                }
            }
            if (!data_buf.Alloc(static_cast<size_t>(est_bytes), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            view_out.d_data = data_buf.ptr;
            view_out.d_offs = off_buf.As<uint32_t>();
            view_out.d_lens = len_buf.As<uint32_t>();
            view_out.byte_count = est_bytes;
        } else {
            const size_t w = tenzza::runtime::table::DTypeByteWidth(static_cast<TenzzaDType>(out_dt));
            if (w == 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (!data_buf.Alloc(static_cast<size_t>(rows) * w, &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            view_out.d_data = data_buf.ptr;
        }
    }

    const bool need_microtile =
        (prog->max_live_regs > TENZZA_EXPR_MAX_REGISTERS) ||
        ((prog->flags & TENZZA_EXPR_FLAG_USES_INT128) != 0u) ||
        (out_dt == TENZZA_DTYPE_I128);
    int32_t erc = TENZZA_EXPR_ERR_UNSUPPORTED;
    if (!need_microtile && out_dt <= TENZZA_DTYPE_BOOL &&
        !tenzza::runtime::IsSpecializationsDisabledEffective(prog)) {
        erc = tenzza_expr_eval_tiny_alu(prog, cols, num_cols, nullptr, &view_out, device_id);
    }
    if (erc == TENZZA_EXPR_ERR_UNSUPPORTED) {
        erc = need_microtile
                  ? tenzza_expr_eval_microtile(prog, cols, num_cols, nullptr, 0u, &view_out,
                                               device_id)
                  : tenzza_expr_eval_vm(prog, cols, num_cols, nullptr, 0u, &view_out, device_id);
    }
    if (erc != TENZZA_EXPR_OK) return MapExprStatus(erc);

    if (data_buf.ptr) ctx.owned_expr_bufs.push_back(std::move(data_buf));
    if (valid_buf.ptr) ctx.owned_expr_bufs.push_back(std::move(valid_buf));
    if (off_buf.ptr) ctx.owned_expr_bufs.push_back(std::move(off_buf));
    if (len_buf.ptr) ctx.owned_expr_bufs.push_back(std::move(len_buf));
    return TENZZA_AGG_OK;
}


struct InlineStageItem {
    const TenzzaExprProgramDesc *prog = nullptr;
    tenzza::expr::ExprProgramMeta meta{};
    std::vector<tenzza::expr::ExprDeviceCol> inputs;
    tenzza::expr::inlined::ExprInlineProgramRef *dst_ref = nullptr;
};

int32_t PrepareInlineStageItem(const TenzzaExprProgramDesc *prog, const TenzzaColumnView *cols,
                               uint32_t num_cols, uint64_t row_count, int32_t device_id,
                               GaggResolvedContext &ctx, tenzza::expr::inlined::ExprInlineProgramRef *dst,
                               std::vector<InlineStageItem> &items) {
    InlineStageItem item{};
    item.prog = prog;
    item.dst_ref = dst;
    if (!tenzza::expr::inlined::CanInlineEvalFixedProgram(prog, cols, num_cols, row_count, item.meta)) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }
    item.inputs.resize(num_cols);
    for (uint32_t i = 0u; i < num_cols; ++i) {
        const int32_t rc =
            tenzza::expr::ResolveDeviceCol(cols[i], row_count, device_id, ctx.pinned_store_refs,
                                        item.inputs[i]);
        if (rc != TENZZA_EXPR_OK) return MapExprStatus(rc);
    }
    items.push_back(std::move(item));
    return TENZZA_AGG_OK;
}

int32_t CommitInlineStageItems(const std::vector<InlineStageItem> &items, GaggResolvedContext &ctx,
                               ScratchBudgetTracker &tracker) {
    if (items.empty()) return TENZZA_AGG_OK;
    const size_t prog_sz = AlignUp(sizeof(TenzzaExprProgramDesc), 64u);
    const size_t meta_sz = AlignUp(sizeof(tenzza::expr::ExprProgramMeta), 64u);
    size_t total_bytes = 0u;
    std::vector<size_t> item_offs(items.size(), 0u);
    for (size_t i = 0u; i < items.size(); ++i) {
        item_offs[i] = total_bytes;
        const size_t in_sz = AlignUp(
            std::max<size_t>(1u, items[i].inputs.size()) * sizeof(tenzza::expr::ExprDeviceCol), 64u);
        total_bytes += prog_sz + meta_sz + in_sz;
    }
    const size_t set_sz = AlignUp(sizeof(GaggInlineAggExprSet), 64u);
    const size_t set_off = total_bytes;
    total_bytes += set_sz;
    std::vector<uint8_t> h_blob(total_bytes, 0u);
    for (size_t i = 0u; i < items.size(); ++i) {
        uint8_t *dst = h_blob.data() + item_offs[i];
        std::memcpy(dst, items[i].prog, sizeof(TenzzaExprProgramDesc));
        std::memcpy(dst + prog_sz, &items[i].meta, sizeof(tenzza::expr::ExprProgramMeta));
        if (!items[i].inputs.empty()) {
            std::memcpy(dst + prog_sz + meta_sz, items[i].inputs.data(),
                        items[i].inputs.size() * sizeof(tenzza::expr::ExprDeviceCol));
        }
    }
    DeviceBuf stage_buf;
    if (!stage_buf.Alloc(total_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    auto *d_base = stage_buf.As<uint8_t>();
    for (size_t i = 0u; i < items.size(); ++i) {
        const uint8_t *p = d_base + item_offs[i];
        auto *ref = items[i].dst_ref;
        ref->d_prog = reinterpret_cast<const TenzzaExprProgramDesc *>(p);
        ref->d_meta = reinterpret_cast<const tenzza::expr::ExprProgramMeta *>(p + prog_sz);
        ref->d_inputs = items[i].inputs.empty()
                            ? nullptr
                            : reinterpret_cast<const tenzza::expr::ExprDeviceCol *>(p + prog_sz + meta_sz);
        ref->num_inputs = static_cast<uint32_t>(items[i].inputs.size());
        ref->active = 1u;
        ref->output_dtype = items[i].prog->output_dtype;
    }
    std::memcpy(h_blob.data() + set_off, &ctx.inline_exprs, sizeof(GaggInlineAggExprSet));
    if (!StageH2DAsync(stage_buf.ptr, h_blob.data(), total_bytes, nullptr)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    ctx.pending_default_stream_work = true;
    ctx.d_inline_exprs = reinterpret_cast<const GaggInlineAggExprSet *>(d_base + set_off);
    ctx.owned_expr_bufs.push_back(std::move(stage_buf));
    return TENZZA_AGG_OK;
}

struct TinyFilterDevPlan {
    TinyAluProg prog{};
    tenzza::expr::CompressedFixedColDev comp_cols[kTinyMaxCompCols]{};
    uint16_t delta_for_col_mask = 0u;
    uint8_t num_comp_cols = 0u;
    uint8_t has_compressed = 0u;
    uint8_t _pad[4]{};
};

template <bool kHasComp>
__launch_bounds__(256, 3)
__global__ void EvalTinyAluFilterToBitmaskKernel(
    const TinyFilterDevPlan *__restrict__ d_plan,
    const uint64_t *__restrict__ existing_filter_or_null, uint64_t num_rows,
    uint64_t *__restrict__ dst_bitmask, uint64_t *__restrict__ d_pass_cnt,
    uint32_t *__restrict__ d_overflow, uint32_t *__restrict__ d_need_fb) {
    __shared__ uint32_t s_warp_masks[2u][8u];
    __shared__ uint64_t s_cnt[8u];
    __shared__ TinyAluProg s_filt;
    __shared__ std::conditional_t<kHasComp, TinyBlockCompCache, TinyEmptyCompCache> s_comp_cache;
    __shared__ std::conditional_t<kHasComp, TinyCompColsSmem, TinyEmptyCompCache> s_comp_cols;

    const uint32_t tid = threadIdx.x;
    const uint32_t num_comp = d_plan->num_comp_cols;
    const uint16_t df_mask = d_plan->delta_for_col_mask;
    CopyTinyProgToShared(&d_plan->prog, s_filt);
    if constexpr (kHasComp) {
        InitTinyBlockCompCache(s_comp_cache);
        CopyTinyCompColsToShared(d_plan->comp_cols, num_comp, s_comp_cols);
    }
    __syncthreads();

    const uint64_t num_words = NumBitmaskWords(num_rows);
    const uint64_t total_tiles = (num_rows + kBlockThreads - 1ULL) / kBlockThreads;
    const uint64_t tiles_per_blk = (total_tiles + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t tile_begin = static_cast<uint64_t>(blockIdx.x) * tiles_per_blk;
    const uint64_t tile_end = (tile_begin + tiles_per_blk < total_tiles)
                                  ? (tile_begin + tiles_per_blk)
                                  : total_tiles;
    uint64_t local_pass = 0ULL;
    uint64_t cached_fast_end = 0ULL;
    uint32_t pack_phase = 0u;
    bool local_ovf = false;
    bool local_fb = false;

    for (uint64_t t = tile_begin; t < tile_end; ++t) {
        const uint64_t block_row = t * kBlockThreads;
        const uint64_t block_end =
            (block_row + kBlockThreads < num_rows) ? (block_row + kBlockThreads) : num_rows;
        if (existing_filter_or_null != nullptr) {
            const uint64_t w0 = block_row >> 6u;
            const uint64_t w_end = (block_end + 63ULL) >> 6u;
            uint64_t any_bits = 0ULL;
            for (uint64_t w = w0; w < w_end; ++w) any_bits |= existing_filter_or_null[w];
            if (any_bits == 0ULL) {
                if (tid < 4u) {
                    const uint64_t w = w0 + tid;
                    if (w < num_words) dst_bitmask[w] = 0ULL;
                }
                continue;
            }
        }
        const TinyBlockCompCache *cache_ptr = nullptr;
        const tenzza::expr::CompressedFixedColDev *comp_ptr = nullptr;
        if constexpr (kHasComp) {
            comp_ptr = s_comp_cols.cols;
            if (block_end > cached_fast_end) {
                cached_fast_end = RefreshTinyBlockCompCache(
                    comp_ptr, num_comp, block_row, block_end - 1ULL, s_comp_cache, df_mask);
            }
            cache_ptr = &s_comp_cache;
        }
        const uint64_t r = block_row + tid;
        int pred = 0;
        if (r < num_rows && !local_ovf && !local_fb) {
            if (existing_filter_or_null == nullptr || RowIsValid(existing_filter_or_null, r)) {
                const auto res = EvalTinyAluProg<kHasComp>(
                    s_filt, r, comp_ptr, cache_ptr, &local_fb);
                if (!local_fb) {
                    if (res.overflow != 0u) {
                        local_ovf = true;
                    } else if (res.valid != 0u && res.val != 0ULL) {
                        pred = 1;
                    }
                }
            }
        }
#if defined(__HIP_PLATFORM_AMD__)
        if (warpSize == 64) {
            const uint64_t word = static_cast<uint64_t>(__ballot(pred));
            if ((tid & 63u) == 0u) {
                const uint64_t w = (block_row >> 6u) + static_cast<uint64_t>(tid >> 6u);
                if (w < num_words) dst_bitmask[w] = word;
                local_pass += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(word)));
            }
        } else {
            uint32_t *wm = s_warp_masks[pack_phase];
            pack_phase ^= 1u;
            const uint32_t m = static_cast<uint32_t>(__ballot(pred));
            if ((tid & 31u) == 0u) {
                wm[tid >> 5u] = m;
                local_pass += static_cast<uint64_t>(__popc(m));
            }
            __syncthreads();
            if (tid < 4u) {
                const uint64_t w = (block_row >> 6u) + tid;
                if (w < num_words) {
                    dst_bitmask[w] = static_cast<uint64_t>(wm[tid * 2u]) |
                                     (static_cast<uint64_t>(wm[tid * 2u + 1u]) << 32u);
                }
            }
        }
#else
        {
            uint32_t *wm = s_warp_masks[pack_phase];
            pack_phase ^= 1u;
            const uint32_t m = __ballot_sync(0xFFFFFFFFu, pred);
            if ((tid & 31u) == 0u) {
                wm[tid >> 5u] = m;
                local_pass += static_cast<uint64_t>(__popc(m));
            }
            __syncthreads();
            if (tid < 4u) {
                const uint64_t w = (block_row >> 6u) + tid;
                if (w < num_words) {
                    dst_bitmask[w] = static_cast<uint64_t>(wm[tid * 2u]) |
                                     (static_cast<uint64_t>(wm[tid * 2u + 1u]) << 32u);
                }
            }
        }
#endif
    }

    if (local_ovf) atomicOr(d_overflow, 1u);
    if (local_fb && d_need_fb != nullptr) atomicOr(d_need_fb, 1u);
    if (tid < 8u) s_cnt[tid] = 0ULL;
    __syncthreads();
#if defined(__HIP_PLATFORM_AMD__)
    if (warpSize == 64) {
        if ((tid & 63u) == 0u) s_cnt[tid >> 6u] = local_pass;
    } else {
        if ((tid & 31u) == 0u) s_cnt[tid >> 5u] = local_pass;
    }
#else
    if ((tid & 31u) == 0u) s_cnt[tid >> 5u] = local_pass;
#endif
    __syncthreads();
    if (tid == 0u) {
        uint64_t tot = 0ULL;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_cnt[w];
        if (tot != 0ULL) AtomicAddU64(d_pass_cnt, tot);
    }
}

bool TryCompileTinyAluProg(const TinyAluSourceProg &src, TinyAluProg &out) {
    out = TinyAluProg{};
    if (!src.prog || !src.meta) return false;
    const TenzzaExprProgramDesc &p = *src.prog;
    if (p.num_instructions == 0u || p.num_instructions > kTinyMaxInstrs || p.max_live_regs > 8u ||
        p.output_reg >= 8u || p.output_dtype > TENZZA_DTYPE_BOOL ||
        src.num_inputs > kTinyMaxInputs) {
        return false;
    }
    for (uint32_t c = 0u; c < kTinyMaxInputs; ++c) out.col_comp_idx[c] = 0xFFu;
    for (uint32_t c = 0u; c < src.num_inputs; ++c) {
        const auto &in = src.inputs[c];
        const void *vp = (in.has_nulls == 0u)
                             ? nullptr
                             : (in.valid_is_u8 != 0u ? static_cast<const void *>(in.valid_u8)
                                                     : static_cast<const void *>(in.valid_bits));
        const uint8_t tag =
            TinyResolveColTag(in.dtype, in.fixed_width, in.has_nulls, in.valid_is_u8, vp);
        if (tag == 0xFFu) return false;
        out.cols[c] = TinyColPtr{in.data, vp};
        out.col_tag[c] = tag;
    }
    return LowerTinyAluInstructions(p, *src.meta, src.num_inputs, out);
}

bool TryCompileTinyAluProgFromViews(const TenzzaExprProgramDesc *src_prog,
                                    const TenzzaColumnView *cols, uint32_t num_cols, uint64_t rows,
                                    int32_t device_id, std::vector<std::shared_ptr<void>> &pins,
                                    TinyCompColTable &comp_tbl, TinyAluProg &out) {
    out = TinyAluProg{};
    if (!src_prog || src_prog->num_instructions == 0u ||
        src_prog->num_instructions > kTinyMaxInstrs || src_prog->max_live_regs > 8u ||
        src_prog->output_reg >= 8u || src_prog->output_dtype > TENZZA_DTYPE_BOOL) {
        return false;
    }
    if (num_cols > 0u && !cols) return false;

    // Densely remap referenced TENZZA_EOP_COLUMN indices into 0..num_used-1 (<= kTinyMaxInputs).
    TenzzaExprProgramDesc remapped = *src_prog;
    uint32_t used_orig[kTinyMaxInputs]{};
    TenzzaColumnView used_views[kTinyMaxInputs]{};
    uint32_t num_used = 0u;
    const uint32_t max_col =
        (src_prog->num_inputs > 0u) ? static_cast<uint32_t>(src_prog->num_inputs) : num_cols;
    for (uint16_t pc = 0u; pc < remapped.num_instructions; ++pc) {
        TenzzaExprInstr &ins = remapped.instructions[pc];
        if (ins.opcode != TENZZA_EOP_COLUMN) continue;
        const uint32_t orig_c = ins.src0_reg;
        if (orig_c >= max_col || orig_c >= num_cols) return false;
        uint32_t dense = num_used;
        for (uint32_t s = 0u; s < num_used; ++s) {
            if (used_orig[s] == orig_c) {
                dense = s;
                break;
            }
        }
        if (dense == num_used) {
            if (num_used >= kTinyMaxInputs) return false;
            used_orig[num_used] = orig_c;
            used_views[num_used] = cols[orig_c];
            ++num_used;
        }
        ins.src0_reg = static_cast<uint8_t>(dense);
    }
    remapped.num_inputs = static_cast<uint8_t>(num_used);

    tenzza::expr::ExprProgramMeta meta{};
    if (!tenzza::expr::inlined::CanInlineEvalFixedProgram(
            &remapped, (num_used > 0u) ? used_views : nullptr, num_used, rows, meta)) {
        return false;
    }

    for (uint32_t c = 0u; c < kTinyMaxInputs; ++c) out.col_comp_idx[c] = 0xFFu;
    for (uint32_t c = 0u; c < num_used; ++c) {
        bool hn = false;
        if (!ResolveViewForTiny(used_views[c], rows, device_id, pins, comp_tbl, out.cols[c],
                                out.col_tag[c], out.col_comp_idx[c], hn)) {
            return false;
        }
    }
    return LowerTinyAluInstructions(remapped, meta, num_used, out);
}

bool TinyPopulateAggMeta(const GaggAggDesc &ad, bool is_inline, TinyAggColMeta &m) {
    m = TinyAggColMeta{};
    if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY || ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT ||
        IsVarOrStdOp(ad.agg_op)) {
        return false;
    }
    m.agg_op = static_cast<uint8_t>(ad.agg_op);
    m.is_int_avg = ad.is_int_avg;
    m.is_inline_expr = is_inline ? 1u : 0u;
    m.has_filter = ad.has_filter;
    m.filter_bits = ad.filter_bits;
    m.col_tag = 0xFFu;
    m.comp_idx = 0xFFu;
    m.row_cache_idx = 0xFFu;
    if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) return true;
    m.dtype = static_cast<uint8_t>(ad.val_col.dtype);
    if (is_inline) return m.dtype <= TENZZA_DTYPE_BOOL;
    if (ad.val_col.is_flex_varchar != 0u ||
        (IsMinMaxOp(ad.agg_op) && IsRowIdMinMaxCol(ad.val_col))) {
        return false;
    }
    const void *vp = (ad.val_col.has_nulls == 0u)
                         ? nullptr
                         : (ad.val_col.valid_is_u8 != 0u
                                ? static_cast<const void *>(ad.val_col.valid_u8)
                                : static_cast<const void *>(ad.val_col.valid_bits));
    m.col_tag = TinyResolveColTag(m.dtype, ad.val_col.fixed_width, ad.val_col.has_nulls,
                                  ad.val_col.valid_is_u8, vp);
    if (m.col_tag == 0xFFu) return false;
    m.data = ad.val_col.data;
    m.valid = vp;
    return true;
}

bool TryBuildTinyAluA0PlanDirect(
    const TenzzaTableDesc *input_table, const TenzzaAggPlanDesc *plan,
    const TenzzaExprProgramDesc *fprog, const TenzzaColumnView *fcols, uint32_t fnum_cols,
    const TenzzaExprProgramDesc *const aprogs[TENZZA_AGG_MAX_AGGS],
    const TenzzaColumnView *const acols[TENZZA_AGG_MAX_AGGS],
    const uint32_t anum_cols[TENZZA_AGG_MAX_AGGS], int32_t device_id, GaggResolvedContext &ctx,
    TinyAluA0Plan &plan_out, uint32_t agg_begin = 0u, uint32_t agg_count = 0u) {
    plan_out = TinyAluA0Plan{};
    const uint32_t cnt = (agg_count == 0u) ? (plan->num_aggs - agg_begin) : agg_count;
    if (cnt == 0u || cnt > kTinyMaxAggs || agg_begin + cnt > plan->num_aggs) return false;
    const uint64_t rows = input_table->row_count;
    TinyCompColTable comp_tbl{};
    std::vector<std::shared_ptr<void>> local_pins;

    if (fprog != nullptr) {
        if (!TryCompileTinyAluProgFromViews(fprog, fcols, fnum_cols, rows, device_id, local_pins,
                                            comp_tbl, plan_out.filter_prog)) {
            return false;
        }
        plan_out.has_filter = 1u;
    }

    for (uint32_t la = 0u; la < cnt; ++la) {
        const uint32_t ga = agg_begin + la;
        const TenzzaAggSpec &as = plan->aggs[ga];
        if (as.val_transform != TENZZA_AGG_VAL_IDENTITY ||
            as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT || IsVarOrStdOp(as.agg_op)) {
            return false;
        }
        GaggAggDesc &ad = ctx.aggs.aggs[ga];
        ad = GaggAggDesc{};
        ad.agg_op = as.agg_op;
        ad.distinct_tier_hint = as.distinct_tier_hint;
        ad.has_filter =
            (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) ? 1u : 0u;
        ad.filter_bits = ad.has_filter ? as.d_filter_bitmask_or_null : nullptr;

        TinyAggColMeta &m = plan_out.aggs[la];
        m = TinyAggColMeta{};
        m.agg_op = static_cast<uint8_t>(as.agg_op);
        m.has_filter = ad.has_filter;
        m.filter_bits = ad.filter_bits;
        m.col_tag = 0xFFu;
        m.comp_idx = 0xFFu;
        m.row_cache_idx = 0xFFu;

        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;

        if (aprogs[ga] != nullptr) {
            if (!TryCompileTinyAluProgFromViews(aprogs[ga], acols[ga], anum_cols[ga], rows,
                                                device_id, local_pins, comp_tbl,
                                                plan_out.agg_progs[la])) {
                return false;
            }
            const int32_t out_dt = static_cast<int32_t>(aprogs[ga]->output_dtype);
            ad.val_col.dtype = out_dt;
            m.dtype = static_cast<uint8_t>(out_dt);
            m.is_inline_expr = 1u;
            plan_out.inline_agg_mask |= (1u << la);
        } else {
            if (as.value_col_idx >= input_table->num_cols) return false;
            const TenzzaColumnView &cv = input_table->cols[as.value_col_idx];
            if (cv.dtype > TENZZA_DTYPE_BOOL) return false;
            TinyColPtr ptr{};
            bool hn = false;
            if (!ResolveViewForTiny(cv, rows, device_id, local_pins, comp_tbl, ptr, m.col_tag,
                                    m.comp_idx, hn)) {
                return false;
            }
            ad.val_col.dtype = cv.dtype;
            m.dtype = static_cast<uint8_t>(cv.dtype);
            m.data = ptr.data;
            m.valid = ptr.valid;
        }
        if (as.agg_op == TENZZA_AGG_OP_AVG &&
            (IsIntegerDType(ad.val_col.dtype) || ad.val_col.dtype == TENZZA_DTYPE_BOOL)) {
            ad.is_int_avg = 1u;
            m.is_int_avg = 1u;
        }
    }

    plan_out.num_aggs = cnt;
    plan_out.num_comp_cols = comp_tbl.num_cols;
    plan_out.has_compressed = comp_tbl.has_comp ? 1u : 0u;
    plan_out.delta_for_col_mask = comp_tbl.delta_for_mask;
    for (uint8_t c = 0u; c < comp_tbl.num_cols; ++c) plan_out.comp_cols[c] = comp_tbl.cols[c];
    if (agg_begin == 0u && cnt == plan->num_aggs && plan_out.has_filter == 0u &&
        plan_out.inline_agg_mask == 0u) {
        return false;
    }

    for (auto &p_ref : local_pins) ctx.pinned_store_refs.push_back(std::move(p_ref));
    if (plan_out.has_filter != 0u) ctx.has_inline_filter = true;
    if (plan_out.inline_agg_mask != 0u) ctx.has_inline_agg_expr = true;
    for (uint32_t la = 0u; la < cnt; ++la) {
        if ((plan_out.inline_agg_mask & (1u << la)) != 0u) {
            ctx.inline_exprs.inline_agg_mask |= (1u << (agg_begin + la));
        }
    }
    return true;
}

bool TryBuildTinyAluA4PlanDirect(
    const TenzzaTableDesc *input_table, const TenzzaAggPlanDesc *plan,
    const TenzzaExprProgramDesc *fprog, const TenzzaColumnView *fcols, uint32_t fnum_cols,
    const TenzzaExprProgramDesc *const kprogs[TENZZA_AGG_MAX_KEYS],
    const TenzzaColumnView *const kcols[TENZZA_AGG_MAX_KEYS],
    const uint32_t knum_cols[TENZZA_AGG_MAX_KEYS],
    const TenzzaExprProgramDesc *const aprogs[TENZZA_AGG_MAX_AGGS],
    const TenzzaColumnView *const acols[TENZZA_AGG_MAX_AGGS],
    const uint32_t anum_cols[TENZZA_AGG_MAX_AGGS], int32_t device_id, GaggResolvedContext &ctx,
    TinyAluA4Plan &h_plan) {
    h_plan = TinyAluA4Plan{};
    h_plan.coal_agg_idx = -1;
    h_plan.key0_comp_idx = 0xFFu;
    h_plan.key1_comp_idx = 0xFFu;
    h_plan.key0_row_cache_idx = 0xFFu;
    h_plan.key1_row_cache_idx = 0xFFu;
    if (plan->num_keys == 0u || plan->num_keys > 2u || plan->num_aggs == 0u ||
        plan->num_aggs > kTinyMaxAggs) {
        return false;
    }
    const uint64_t rows = input_table->row_count;
    TinyCompColTable comp_tbl{};
    std::vector<std::shared_ptr<void>> local_pins;

    if (fprog != nullptr) {
        if (!TryCompileTinyAluProgFromViews(fprog, fcols, fnum_cols, rows, device_id, local_pins,
                                            comp_tbl, h_plan.filter_prog)) {
            return false;
        }
        h_plan.has_filter = 1u;
    }

    bool allow_null_key = false;
    if (plan->num_keys == 1u) {
        if (kprogs[0] != nullptr) {
            if (!TryCompileTinyAluProgFromViews(kprogs[0], kcols[0], knum_cols[0], rows, device_id,
                                                local_pins, comp_tbl, h_plan.key_prog) ||
                !IsFixed64EncodableDType(static_cast<int32_t>(h_plan.key_prog.output_dtype)) ||
                h_plan.key_prog.output_dtype == TENZZA_DTYPE_F32 ||
                h_plan.key_prog.output_dtype == TENZZA_DTYPE_F64) {
                return false;
            }
            h_plan.has_key_expr = 1u;
            allow_null_key = true;
            ctx.keys.cols[0].dtype = static_cast<int32_t>(h_plan.key_prog.output_dtype);
        } else {
            if (plan->keys[0].col_idx >= input_table->num_cols) return false;
            const TenzzaColumnView &cv0 = input_table->cols[plan->keys[0].col_idx];
            if (!IsFixed64EncodableDType(cv0.dtype) ||
                cv0.dtype == TENZZA_DTYPE_F32 || cv0.dtype == TENZZA_DTYPE_F64) return false;
            bool hn0 = false;
            if (!ResolveViewForTiny(cv0, rows, device_id, local_pins, comp_tbl, h_plan.key0_ptr,
                                    h_plan.key0_tag, h_plan.key0_comp_idx, hn0)) {
                return false;
            }
            h_plan.key0_dtype = static_cast<uint8_t>(cv0.dtype);
            allow_null_key = hn0;
            ctx.keys.cols[0].dtype = cv0.dtype;
        }
    } else {
        if (kprogs[1] != nullptr) {
            if (!TryCompileTinyAluProgFromViews(kprogs[1], kcols[1], knum_cols[1], rows, device_id,
                                                local_pins, comp_tbl, h_plan.key_prog1) ||
                (!tenzza::expr::IsIntegerDType(h_plan.key_prog1.output_dtype) &&
                 h_plan.key_prog1.output_dtype != TENZZA_DTYPE_BOOL)) {
                return false;
            }
            h_plan.has_key1_expr = 1u;
            h_plan.key1_dtype = h_plan.key_prog1.output_dtype;
            ctx.keys.cols[1].dtype = static_cast<int32_t>(h_plan.key_prog1.output_dtype);
        } else {
            if (plan->keys[1].col_idx >= input_table->num_cols) return false;
            const TenzzaColumnView &cv1 = input_table->cols[plan->keys[1].col_idx];
            if (!tenzza::expr::IsIntegerDType(static_cast<uint8_t>(cv1.dtype)) &&
                cv1.dtype != TENZZA_DTYPE_BOOL) {
                return false;
            }
            bool hn1 = false;
            if (!ResolveViewForTiny(cv1, rows, device_id, local_pins, comp_tbl, h_plan.key1_ptr,
                                    h_plan.key1_tag, h_plan.key1_comp_idx, hn1)) {
                return false;
            }
            (void)hn1;
            h_plan.key1_dtype = static_cast<uint8_t>(cv1.dtype);
            ctx.keys.cols[1].dtype = cv1.dtype;
        }
        if (kprogs[0] != nullptr) {
            if (!TryCompileTinyAluProgFromViews(kprogs[0], kcols[0], knum_cols[0], rows, device_id,
                                                local_pins, comp_tbl, h_plan.key_prog) ||
                (!tenzza::expr::IsIntegerDType(h_plan.key_prog.output_dtype) &&
                 h_plan.key_prog.output_dtype != TENZZA_DTYPE_BOOL)) {
                return false;
            }
            h_plan.has_key_expr = 1u;
            h_plan.key0_dtype = h_plan.key_prog.output_dtype;
            ctx.keys.cols[0].dtype = static_cast<int32_t>(h_plan.key_prog.output_dtype);
        } else {
            if (plan->keys[0].col_idx >= input_table->num_cols) return false;
            const TenzzaColumnView &cv0 = input_table->cols[plan->keys[0].col_idx];
            if (!tenzza::expr::IsIntegerDType(static_cast<uint8_t>(cv0.dtype)) &&
                cv0.dtype != TENZZA_DTYPE_BOOL) {
                return false;
            }
            bool hn0 = false;
            if (!ResolveViewForTiny(cv0, rows, device_id, local_pins, comp_tbl, h_plan.key0_ptr,
                                    h_plan.key0_tag, h_plan.key0_comp_idx, hn0)) {
                return false;
            }
            (void)hn0;
            h_plan.key0_dtype = static_cast<uint8_t>(cv0.dtype);
            ctx.keys.cols[0].dtype = cv0.dtype;
        }
        h_plan.is_pair32 = 1u;
    }
    h_plan.allow_null_key = allow_null_key ? 1u : 0u;

    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        if (as.val_transform != TENZZA_AGG_VAL_IDENTITY ||
            as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT || IsVarOrStdOp(as.agg_op)) {
            return false;
        }
        GaggAggDesc &ad = ctx.aggs.aggs[a];
        ad = GaggAggDesc{};
        ad.agg_op = as.agg_op;
        ad.distinct_tier_hint = as.distinct_tier_hint;
        ad.has_filter =
            (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) ? 1u : 0u;
        ad.filter_bits = ad.has_filter ? as.d_filter_bitmask_or_null : nullptr;

        TinyAggColMeta &m = h_plan.aggs[a];
        m = TinyAggColMeta{};
        m.agg_op = static_cast<uint8_t>(as.agg_op);
        m.has_filter = ad.has_filter;
        m.filter_bits = ad.filter_bits;
        m.col_tag = 0xFFu;
        m.comp_idx = 0xFFu;
        m.row_cache_idx = 0xFFu;

        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
            if (ad.has_filter == 0u) h_plan.cstar_mask |= static_cast<uint8_t>(1u << a);
            continue;
        }
        if (aprogs[a] != nullptr) {
            if (!TryCompileTinyAluProgFromViews(aprogs[a], acols[a], anum_cols[a], rows, device_id,
                                                local_pins, comp_tbl, h_plan.agg_progs[a])) {
                return false;
            }
            const int32_t out_dt = static_cast<int32_t>(aprogs[a]->output_dtype);
            ad.val_col.dtype = out_dt;
            m.dtype = static_cast<uint8_t>(out_dt);
            m.is_inline_expr = 1u;
            h_plan.inline_agg_mask |= (1u << a);
        } else {
            if (as.value_col_idx >= input_table->num_cols) return false;
            const TenzzaColumnView &cv = input_table->cols[as.value_col_idx];
            if (cv.dtype > TENZZA_DTYPE_BOOL) return false;
            TinyColPtr ptr{};
            bool hn = false;
            if (!ResolveViewForTiny(cv, rows, device_id, local_pins, comp_tbl, ptr, m.col_tag,
                                    m.comp_idx, hn)) {
                return false;
            }
            ad.val_col.dtype = cv.dtype;
            m.dtype = static_cast<uint8_t>(cv.dtype);
            m.data = ptr.data;
            m.valid = ptr.valid;
        }
        if (as.agg_op == TENZZA_AGG_OP_AVG &&
            (IsIntegerDType(ad.val_col.dtype) || ad.val_col.dtype == TENZZA_DTYPE_BOOL)) {
            ad.is_int_avg = 1u;
            m.is_int_avg = 1u;
        }
        if (ad.has_filter == 0u && h_plan.coal_agg_idx < 0 &&
            (as.agg_op == TENZZA_AGG_OP_COUNT || as.agg_op == TENZZA_AGG_OP_SUM_I128 ||
             as.agg_op == TENZZA_AGG_OP_SUM_F64 || as.agg_op == TENZZA_AGG_OP_AVG)) {
            h_plan.coal_agg_idx = static_cast<int8_t>(a);
        }
    }

    h_plan.num_aggs = plan->num_aggs;
    h_plan.num_comp_cols = comp_tbl.num_cols;
    h_plan.has_compressed = comp_tbl.has_comp ? 1u : 0u;
    h_plan.delta_for_col_mask = comp_tbl.delta_for_mask;
    for (uint8_t c = 0u; c < comp_tbl.num_cols; ++c) h_plan.comp_cols[c] = comp_tbl.cols[c];
    if (h_plan.has_filter == 0u && h_plan.has_key_expr == 0u && h_plan.has_key1_expr == 0u &&
        h_plan.inline_agg_mask == 0u) {
        return false;
    }

    for (auto &p_ref : local_pins) ctx.pinned_store_refs.push_back(std::move(p_ref));
    ctx.has_inline_filter = (h_plan.has_filter != 0u);
    ctx.has_inline_key_expr = (h_plan.has_key_expr != 0u || h_plan.has_key1_expr != 0u);
    ctx.has_inline_agg_expr = (h_plan.inline_agg_mask != 0u);
    ctx.inline_exprs.inline_key_mask =
        (h_plan.has_key_expr != 0u ? 1u : 0u) | (h_plan.has_key1_expr != 0u ? 2u : 0u);
    ctx.inline_exprs.inline_agg_mask = h_plan.inline_agg_mask;
    return true;
}

bool TryBuildTinyAluA0Plan(const GaggResolvedContext &ctx, const std::vector<InlineStageItem> &items,
                           TinyAluA0Plan &plan_out) {
    plan_out = TinyAluA0Plan{};
    if (ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > kTinyMaxAggs) return false;
    auto find_src = [&](const tenzza::expr::inlined::ExprInlineProgramRef *ref, TinyAluSourceProg &sp) -> bool {
        for (const auto &it : items) {
            if (it.dst_ref == ref) {
                sp = TinyAluSourceProg{it.prog, &it.meta, it.inputs.empty() ? nullptr : it.inputs.data(),
                                       static_cast<uint32_t>(it.inputs.size())};
                return true;
            }
        }
        return false;
    };
    if (ctx.has_inline_filter) {
        TinyAluSourceProg sp{};
        if (!find_src(&ctx.inline_exprs.filter_prog, sp) || !TryCompileTinyAluProg(sp, plan_out.filter_prog)) return false;
        plan_out.has_filter = 1u;
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const bool is_ia = ((ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u);
        if (!TinyPopulateAggMeta(ctx.aggs.aggs[a], is_ia, plan_out.aggs[a])) return false;
        if (is_ia) {
            TinyAluSourceProg sp{};
            if (!find_src(&ctx.inline_exprs.agg_progs[a], sp) || !TryCompileTinyAluProg(sp, plan_out.agg_progs[a])) return false;
            plan_out.inline_agg_mask |= (1u << a);
        }
    }
    plan_out.num_aggs = ctx.aggs.num_aggs;
    if (plan_out.has_filter == 0u && plan_out.inline_agg_mask == 0u) return false;
    return true;
}

bool TryBuildTinyAluA4Plan(const GaggResolvedContext &ctx, const std::vector<InlineStageItem> &items,
                           TinyAluA4Plan &h_plan) {
    h_plan = TinyAluA4Plan{};
    h_plan.key0_comp_idx = 0xFFu;
    h_plan.key1_comp_idx = 0xFFu;
    h_plan.key0_row_cache_idx = 0xFFu;
    h_plan.key1_row_cache_idx = 0xFFu;
    if (ctx.has_any_distinct || ctx.has_any_var || ctx.keys.num_keys == 0u ||
        ctx.keys.num_keys > 2u || ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > kTinyMaxAggs) return false;
    auto find_src = [&](const tenzza::expr::inlined::ExprInlineProgramRef *ref, TinyAluSourceProg &sp) -> bool {
        for (const auto &it : items) {
            if (it.dst_ref == ref) {
                sp = TinyAluSourceProg{it.prog, &it.meta, it.inputs.empty() ? nullptr : it.inputs.data(),
                                       static_cast<uint32_t>(it.inputs.size())};
                return true;
            }
        }
        return false;
    };
    h_plan.num_aggs = ctx.aggs.num_aggs; h_plan.coal_agg_idx = -1;
    if (ctx.has_inline_filter) {
        TinyAluSourceProg sp{};
        if (!find_src(&ctx.inline_exprs.filter_prog, sp) || !TryCompileTinyAluProg(sp, h_plan.filter_prog)) return false;
        h_plan.has_filter = 1u;
    }
    bool inline_pair32 = false, allow_null_key = false;
    if (ctx.keys.num_keys == 1u) {
        if ((ctx.inline_exprs.inline_key_mask & 1u) != 0u) {
            TinyAluSourceProg sp{};
            if (!find_src(&ctx.inline_exprs.key_progs[0], sp) || !TryCompileTinyAluProg(sp, h_plan.key_prog) ||
                !IsFixed64EncodableDType(static_cast<int32_t>(h_plan.key_prog.output_dtype)) ||
                h_plan.key_prog.output_dtype == TENZZA_DTYPE_F32 ||
                h_plan.key_prog.output_dtype == TENZZA_DTYPE_F64) return false;
            h_plan.has_key_expr = 1u; allow_null_key = true;
        } else {
            const GaggDeviceCol &c0 = ctx.keys.cols[0];
            if (c0.is_flex_varchar != 0u || !IsFixed64EncodableDType(c0.dtype) ||
                c0.dtype == TENZZA_DTYPE_F32 || c0.dtype == TENZZA_DTYPE_F64) return false;
            const void *vp = (c0.has_nulls == 0u) ? nullptr
                             : (c0.valid_is_u8 != 0u ? static_cast<const void *>(c0.valid_u8)
                                                     : static_cast<const void *>(c0.valid_bits));
            h_plan.key0_tag = TinyResolveColTag(static_cast<uint8_t>(c0.dtype), c0.fixed_width, c0.has_nulls, c0.valid_is_u8, vp);
            if (h_plan.key0_tag == 0xFFu) return false;
            h_plan.key0_ptr = TinyColPtr{c0.data, vp}; h_plan.key0_dtype = static_cast<uint8_t>(c0.dtype);
            allow_null_key = (c0.has_nulls != 0u);
        }
    } else if (ctx.inline_exprs.inline_key_mask == 0u &&
               CanUseSimpleFixedInline64Key(ctx.keys, inline_pair32) && inline_pair32) {
        const GaggDeviceCol &c0 = ctx.keys.cols[0], &c1 = ctx.keys.cols[1];
        h_plan.key0_tag = TinyResolveColTag(static_cast<uint8_t>(c0.dtype), c0.fixed_width, 0u, 0u, nullptr);
        h_plan.key1_tag = TinyResolveColTag(static_cast<uint8_t>(c1.dtype), c1.fixed_width, 0u, 0u, nullptr);
        if (h_plan.key0_tag == 0xFFu || h_plan.key1_tag == 0xFFu) return false;
        h_plan.key0_ptr = TinyColPtr{c0.data, nullptr}; h_plan.key1_ptr = TinyColPtr{c1.data, nullptr};
        h_plan.key0_dtype = static_cast<uint8_t>(c0.dtype); h_plan.key1_dtype = static_cast<uint8_t>(c1.dtype);
        h_plan.is_pair32 = 1u;
    } else return false;
    h_plan.allow_null_key = allow_null_key ? 1u : 0u;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (ad.has_filter != 0u) return false;
        const bool is_ia = ((ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u);
        if (!TinyPopulateAggMeta(ad, is_ia, h_plan.aggs[a])) return false;
        if (is_ia) {
            TinyAluSourceProg sp{};
            if (!find_src(&ctx.inline_exprs.agg_progs[a], sp) || !TryCompileTinyAluProg(sp, h_plan.agg_progs[a])) return false;
            h_plan.inline_agg_mask |= (1u << a);
        }
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) h_plan.cstar_mask |= static_cast<uint8_t>(1u << a);
        else if (h_plan.coal_agg_idx < 0 &&
                 (ad.agg_op == TENZZA_AGG_OP_COUNT || ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                  ad.agg_op == TENZZA_AGG_OP_SUM_F64 || ad.agg_op == TENZZA_AGG_OP_AVG)) {
            h_plan.coal_agg_idx = static_cast<int8_t>(a);
        }
    }
    if (h_plan.has_filter == 0u && h_plan.has_key_expr == 0u && h_plan.has_key1_expr == 0u &&
        h_plan.inline_agg_mask == 0u) {
        return false;
    }
    return true;
}


} // namespace

int32_t EvalExprToTempView(const TenzzaExprProgramDesc *prog, const TenzzaTableDesc *table,
                           int32_t device_id, GaggResolvedContext &ctx, ScratchBudgetTracker &tracker,
                           TenzzaColumnView &view_out) {
    return EvalExprColsToTempView(prog, table->cols, table->num_cols, table->row_count, device_id,
                                  ctx, tracker, view_out);
}

int32_t EvalExtExprToTempView(const TenzzaExprProgramDesc *prog, const TenzzaTableDesc *table,
                              int32_t device_id, GaggResolvedContext &ctx,
                              ScratchBudgetTracker &tracker, TenzzaColumnView &view_out) {
    return EvalExprToTempView(prog, table, device_id, ctx, tracker, view_out);
}

bool LaunchGatherInlineKeyExprByRowIds(hipStream_t stream, uint32_t grid,
                                       const tenzza::expr::inlined::ExprInlineProgramRef &kref,
                                       const uint32_t *row_ids, uint64_t out_count, void *dst_data,
                                       uint64_t *dst_valid, uint32_t *d_any_null,
                                       uint32_t *d_overflow) {
    GatherInlineKeyExprByRowIdsKernel<<<grid, kBlockThreads, 0, stream>>>(
        kref, row_ids, out_count, dst_data, dst_valid, d_any_null, d_overflow);
    return !HipFail(hipGetLastError());
}

} // namespace tenzza::agg

// ---------------------------------------------------------------------------
// Public C ABI Entrypoints
// ---------------------------------------------------------------------------

extern "C" uint32_t tenzza_agg_abi_version(void) {
    return TENZZA_AGG_ABI_VERSION;
}

extern "C" int32_t tenzza_agg_eval(const TenzzaTableDesc *input_table,
                                               const TenzzaAggPlanDesc *plan,
                                               TenzzaAggResultDesc *result_inout,
                                               int32_t device_id) {
    using namespace tenzza::agg;
    if (!input_table || !plan || !result_inout) return TENZZA_AGG_ERR_INVALID_ARG;

    result_inout->out_num_groups = 0ULL;
    result_inout->executed_variant = TENZZA_AGG_VARIANT_AUTO;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = 0u;
    result_inout->peak_scratch_bytes = 0ULL;

    if (!IsAggSpecializationsDisabled(plan, nullptr) &&
        input_table->row_count >= 2000000ULL && plan->has_limit == 0u &&
        plan->num_keys > 0u && plan->num_keys <= tenzza::jit::kStageMaxKeys &&
        plan->num_aggs > 0u && plan->variant_hint == TENZZA_AGG_VARIANT_AUTO) {
        tenzza::jit::StageAggPlanDesc stage_plan{};
        stage_plan.input_table = input_table;
        stage_plan.plan = plan;
        bool e5_handled = false;
        const TenzzaAggStatus e5_st = tenzza::jit::TryRunStageAggFused(
            &stage_plan, result_inout, device_id, &e5_handled);
        if (e5_handled) return static_cast<int32_t>(e5_st);
    }

    ScratchBudgetTracker tracker{};
    tracker.budget_bytes = plan->vram_budget_bytes;

    GaggResolvedContext ctx{};
    const int32_t vrc = ValidateAndResolvePlan(input_table, plan, result_inout, device_id, ctx,
                                               tracker);
    if (vrc != TENZZA_AGG_OK) return vrc;
    return DispatchResolvedVariant(ctx, plan, result_inout, device_id, tracker);
}

extern "C" int32_t tenzza_agg_eval_fused(
    const TenzzaTableDesc *input_table, const TenzzaAggPlanDesc *plan,
    const TenzzaAggFusedExprInput *fused_expr_or_null, TenzzaAggResultDesc *result_inout,
    int32_t device_id) {
    using namespace tenzza::agg;
    if (!input_table || !plan || !result_inout) return TENZZA_AGG_ERR_INVALID_ARG;
    if (fused_expr_or_null != nullptr && fused_expr_or_null->flags != 0u) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (plan->num_keys > TENZZA_AGG_MAX_KEYS || plan->num_aggs == 0u ||
        plan->num_aggs > TENZZA_AGG_MAX_AGGS) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (plan->num_keys > 0u && !plan->keys) return TENZZA_AGG_ERR_INVALID_ARG;
    if (!plan->aggs || !result_inout->out_agg_cols) return TENZZA_AGG_ERR_INVALID_ARG;
    if (input_table->num_cols > 0u && !input_table->cols) return TENZZA_AGG_ERR_INVALID_ARG;
    if (input_table->row_count >= static_cast<uint64_t>(kEmptyRowId)) return TENZZA_AGG_ERR_OVERFLOW;
    if (plan->variant_hint < TENZZA_AGG_VARIANT_AUTO ||
        plan->variant_hint > TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }

    bool any_plan_expr_or_checked = false;
    for (uint32_t k = 0u; k < plan->num_keys && !any_plan_expr_or_checked; ++k) {
        if (plan->keys[k].is_expr != 0u) any_plan_expr_or_checked = true;
    }
    for (uint32_t a = 0u; a < plan->num_aggs && !any_plan_expr_or_checked; ++a) {
        const int32_t op = plan->aggs[a].agg_op;
        if (plan->aggs[a].has_expr_input != 0u ||
            op == TENZZA_AGG_OP_SUM_CHECKED_I128 || op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            any_plan_expr_or_checked = true;
        }
    }
    const bool disable_spec = IsAggSpecializationsDisabled(plan, fused_expr_or_null);
    if (!disable_spec && (fused_expr_or_null != nullptr || any_plan_expr_or_checked)) {
        tenzza::jit::StageAggPlanDesc stage_plan{};
        stage_plan.input_table = input_table;
        stage_plan.plan = plan;
        stage_plan.fused_expr_or_null = fused_expr_or_null;
        bool e5_handled = false;
        const TenzzaAggStatus e5_st = tenzza::jit::TryRunStageAggFused(
            &stage_plan, result_inout, device_id, &e5_handled);
        if (e5_handled) return static_cast<int32_t>(e5_st);
    }

    // Collect effective filter / key / agg expression programs & custom column arrays.
    const TenzzaExprProgramDesc *fprog =
        fused_expr_or_null ? fused_expr_or_null->filter_prog_or_null : nullptr;
    const TenzzaColumnView *fcols =
        (fused_expr_or_null && fused_expr_or_null->filter_cols_or_null)
            ? fused_expr_or_null->filter_cols_or_null
            : input_table->cols;
    const uint32_t fnum_cols =
        (fused_expr_or_null && fused_expr_or_null->filter_cols_or_null)
            ? fused_expr_or_null->num_filter_cols
            : input_table->num_cols;

    const TenzzaExprProgramDesc *kprogs[TENZZA_AGG_MAX_KEYS]{};
    const TenzzaColumnView *kcols[TENZZA_AGG_MAX_KEYS]{};
    uint32_t knum_cols[TENZZA_AGG_MAX_KEYS]{};
    bool any_key_expr = false;
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (fused_expr_or_null && fused_expr_or_null->key_progs_or_null &&
            fused_expr_or_null->key_progs_or_null[k] != nullptr) {
            kprogs[k] = fused_expr_or_null->key_progs_or_null[k];
            const bool custom = fused_expr_or_null->key_prog_cols_or_null &&
                                fused_expr_or_null->key_prog_cols_or_null[k] != nullptr;
            kcols[k] = custom ? fused_expr_or_null->key_prog_cols_or_null[k] : input_table->cols;
            knum_cols[k] = (custom && fused_expr_or_null->key_prog_num_cols_or_null)
                               ? fused_expr_or_null->key_prog_num_cols_or_null[k]
                               : input_table->num_cols;
            any_key_expr = true;
        } else if (plan->keys[k].is_expr != 0u) {
            kprogs[k] = plan->keys[k].expr_program_or_null;
            kcols[k] = input_table->cols;
            knum_cols[k] = input_table->num_cols;
            any_key_expr = true;
        }
        if (kprogs[k] != nullptr && kprogs[k]->collation_is_non_binary != 0u) {
            return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        }
    }

    const TenzzaExprProgramDesc *aprogs[TENZZA_AGG_MAX_AGGS]{};
    const TenzzaColumnView *acols[TENZZA_AGG_MAX_AGGS]{};
    uint32_t anum_cols[TENZZA_AGG_MAX_AGGS]{};
    bool any_agg_expr = false;
    bool any_var = false;
    bool any_distinct = false;
    bool any_agg_filter = false;
    bool any_val_transform = false;
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        if (as.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
            as.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if (as.agg_op < TENZZA_AGG_OP_COUNT_STAR || as.agg_op > TENZZA_AGG_OP_STDDEV_POP) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        if (as.val_transform > TENZZA_AGG_VAL_VARCHAR_OCTET_LEN) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR && as.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        if (as.val_transform != TENZZA_AGG_VAL_IDENTITY) any_val_transform = true;
        if (as.collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (IsVarOrStdOp(as.agg_op)) any_var = true;
        if (as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) any_distinct = true;
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null == nullptr &&
            input_table->row_count > 0ULL) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) {
            any_agg_filter = true;
        }
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (fused_expr_or_null && fused_expr_or_null->agg_progs_or_null &&
                fused_expr_or_null->agg_progs_or_null[a] != nullptr) {
                aprogs[a] = fused_expr_or_null->agg_progs_or_null[a];
                const bool custom = fused_expr_or_null->agg_prog_cols_or_null &&
                                    fused_expr_or_null->agg_prog_cols_or_null[a] != nullptr;
                acols[a] =
                    custom ? fused_expr_or_null->agg_prog_cols_or_null[a] : input_table->cols;
                anum_cols[a] = (custom && fused_expr_or_null->agg_prog_num_cols_or_null)
                                   ? fused_expr_or_null->agg_prog_num_cols_or_null[a]
                                   : input_table->num_cols;
                any_agg_expr = true;
            } else if (as.has_expr_input != 0u) {
                aprogs[a] = as.expr_input_or_null;
                acols[a] = input_table->cols;
                anum_cols[a] = input_table->num_cols;
                any_agg_expr = true;
            }
            if (aprogs[a] != nullptr && aprogs[a]->collation_is_non_binary != 0u) {
                return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
            }
        }
    }
    if (fprog != nullptr) {
        if (fprog->collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (fprog->output_dtype != TENZZA_DTYPE_BOOL) return TENZZA_AGG_ERR_INVALID_ARG;
    }

    // Fast pass-through when there are no inline expressions at all.
    if (fprog == nullptr && !any_key_expr && !any_agg_expr &&
        (fused_expr_or_null == nullptr ||
         (fused_expr_or_null->d_overflow_flag_or_null == nullptr &&
          fused_expr_or_null->stream_or_null == nullptr))) {
        return tenzza_agg_eval(input_table, plan, result_inout, device_id);
    }

    if (const int32_t drc = ValidateDevice(device_id); drc != TENZZA_AGG_OK) return drc;

    result_inout->out_num_groups = 0ULL;
    result_inout->executed_variant = TENZZA_AGG_VARIANT_AUTO;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = 0u;
    result_inout->peak_scratch_bytes = 0ULL;

    ScratchBudgetTracker tracker{};
    tracker.budget_bytes = plan->vram_budget_bytes;

    const uint64_t rows = input_table->row_count;
    tenzza::expr::ExprProgramMeta dummy_meta{};
    const bool fprog_inline =
        (fprog != nullptr) &&
        tenzza::expr::inlined::CanInlineEvalFixedProgram(fprog, fcols, fnum_cols, rows, dummy_meta);

    bool kprog_inline[TENZZA_AGG_MAX_KEYS]{};
    bool all_keys_f2_ok = (plan->num_keys >= 1u && plan->num_keys <= 2u);
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (kprogs[k] != nullptr) {
            kprog_inline[k] = tenzza::expr::inlined::CanInlineEvalFixedProgram(
                kprogs[k], kcols[k], knum_cols[k], rows, dummy_meta);
            if (!kprog_inline[k] ||
                !IsFixed64EncodableDType(static_cast<int32_t>(kprogs[k]->output_dtype))) {
                all_keys_f2_ok = false;
            }
        } else {
            if (plan->keys[k].col_idx >= input_table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
            const TenzzaColumnView &cv = input_table->cols[plan->keys[k].col_idx];
            if ((cv.storage_kind != TENZZA_STORAGE_FLAT &&
                 cv.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) ||
                !IsFixed64EncodableDType(cv.dtype)) {
                all_keys_f2_ok = false;
            }
        }
    }

    bool aprog_inline[TENZZA_AGG_MAX_AGGS]{};
    bool any_varchar_mm_agg = false;
    bool any_rowid_mm_agg = false;
    bool any_flex_count_agg = false;
    bool any_inline_distinct = false;
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
        if (aprogs[a] != nullptr) {
            aprog_inline[a] = tenzza::expr::inlined::CanInlineEvalFixedProgram(
                aprogs[a], acols[a], anum_cols[a], rows, dummy_meta);
            if (as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) any_inline_distinct = true;
        } else {
            if (as.value_col_idx >= input_table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
            const TenzzaColumnView &cv = input_table->cols[as.value_col_idx];
            if (IsMinMaxOp(as.agg_op)) {
                if (cv.dtype == TENZZA_DTYPE_VARCHAR && as.val_transform == TENZZA_AGG_VAL_IDENTITY) {
                    any_varchar_mm_agg = true;
                } else if (cv.dtype == TENZZA_DTYPE_I128) {
                    any_rowid_mm_agg = true;
                }
            } else if (as.agg_op == TENZZA_AGG_OP_COUNT &&
                       (cv.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                        cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                        cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT)) {
                any_flex_count_agg = true;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Path F1: Ungrouped A0 Single-Pass Register-Fused E3 Evaluation
    // -----------------------------------------------------------------------
    if (plan->num_keys == 0u) {
        if (plan->variant_hint != TENZZA_AGG_VARIANT_AUTO &&
            plan->variant_hint != TENZZA_AGG_VARIANT_A0_TREE_RLE) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        // Fast Zero-Unpack Direct TinyAlu A0 path (handles wide tables, >8 agg batching & direct FIXED_COMP).
        if (!disable_spec && !any_distinct && !any_varchar_mm_agg && !any_val_transform && !any_var &&
            plan->num_aggs <= TENZZA_AGG_MAX_AGGS && (fprog != nullptr || any_agg_expr)) {
            GaggResolvedContext direct_ctx{};
            direct_ctx.row_count = rows;
            direct_ctx.active_row_count = rows;
            direct_ctx.keys.num_keys = 0u;
            direct_ctx.aggs.num_aggs = plan->num_aggs;
            direct_ctx.aggs.global_filter = plan->d_global_filter_bitmask_or_null;
            direct_ctx.d_external_overflow_flag =
                fused_expr_or_null ? fused_expr_or_null->d_overflow_flag_or_null : nullptr;
            direct_ctx.caller_stream =
                fused_expr_or_null ? static_cast<hipStream_t>(fused_expr_or_null->stream_or_null)
                                   : nullptr;
            std::vector<TinyAluA0Plan> direct_batches;
            bool all_ok = true;
            for (uint32_t base = 0u; base < plan->num_aggs; base += kTinyMaxAggs) {
                const uint32_t bcnt = std::min<uint32_t>(kTinyMaxAggs, plan->num_aggs - base);
                direct_batches.emplace_back();
                if (!TryBuildTinyAluA0PlanDirect(input_table, plan, fprog, fcols, fnum_cols, aprogs,
                                                 acols, anum_cols, device_id, direct_ctx,
                                                 direct_batches.back(), base, bcnt)) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok && !direct_batches.empty()) {
                const int32_t drc = RunA0UngroupedFused(
                    direct_ctx, result_inout, device_id, tracker, 0u, direct_batches.data(),
                    static_cast<uint32_t>(direct_batches.size()));
                if (drc != TENZZA_AGG_ERR_UNSUPPORTED) {
                    result_inout->peak_scratch_bytes = tracker.peak_bytes;
                    return drc;
                }
            }
        }
        const bool can_f1 = !any_distinct && !any_varchar_mm_agg && !any_val_transform &&
                            (fprog == nullptr || fprog_inline) &&
                            (fprog_inline || any_agg_expr);
        if (can_f1) {
            GaggResolvedContext f1_ctx{};
            f1_ctx.row_count = rows;
            f1_ctx.active_row_count = rows;
            f1_ctx.keys.num_keys = 0u;
            f1_ctx.aggs.num_aggs = plan->num_aggs;
            f1_ctx.aggs.global_filter = plan->d_global_filter_bitmask_or_null;
            f1_ctx.d_external_overflow_flag =
                fused_expr_or_null ? fused_expr_or_null->d_overflow_flag_or_null : nullptr;
            f1_ctx.caller_stream =
                fused_expr_or_null ? static_cast<hipStream_t>(fused_expr_or_null->stream_or_null)
                                   : nullptr;

            std::vector<InlineStageItem> stage_items;
            bool stage_ok = true;
            if (fprog != nullptr) {
                if (PrepareInlineStageItem(fprog, fcols, fnum_cols, rows, device_id, f1_ctx,
                                           &f1_ctx.inline_exprs.filter_prog, stage_items) ==
                    TENZZA_AGG_OK) {
                    f1_ctx.has_inline_filter = true;
                } else {
                    stage_ok = false;
                }
            }
            std::vector<GaggFlexVarcharRef> h_flex;
            std::vector<const tenzza::storage::internal::GpuVarcharNativeCompCol *> h_vn;
            std::vector<uint8_t> h_need_eh;
            for (uint32_t a = 0u; a < plan->num_aggs && stage_ok; ++a) {
                const TenzzaAggSpec &as = plan->aggs[a];
                GaggAggDesc &ad = f1_ctx.aggs.aggs[a];
                ad = GaggAggDesc{};
                ad.agg_op = as.agg_op;
                ad.distinct_tier_hint = as.distinct_tier_hint;
                ad.has_filter =
                    (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) ? 1u : 0u;
                ad.filter_bits = ad.has_filter ? as.d_filter_bitmask_or_null : nullptr;
                if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;

                if (aprogs[a] != nullptr) {
                    if (aprog_inline[a] &&
                        PrepareInlineStageItem(aprogs[a], acols[a], anum_cols[a], rows, device_id,
                                               f1_ctx, &f1_ctx.inline_exprs.agg_progs[a],
                                               stage_items) == TENZZA_AGG_OK) {
                        f1_ctx.inline_exprs.inline_agg_mask |= (1u << a);
                        f1_ctx.has_inline_agg_expr = true;
                        ad.val_col.dtype = static_cast<int32_t>(aprogs[a]->output_dtype);
                    } else {
                        const int32_t erc = EvalExprColsToTempView(
                            aprogs[a], acols[a], anum_cols[a], rows, device_id, f1_ctx, tracker,
                            f1_ctx.agg_views[a]);
                        if (erc != TENZZA_AGG_OK) {
                            if (erc == TENZZA_AGG_ERR_OVERFLOW) {
                                PropagateExternalOverflow(nullptr, f1_ctx);
                            }
                            return erc;
                        }
                        ad.val_col = MakeDeviceCol(f1_ctx.agg_views[a]);
                    }
                } else {
                    const TenzzaColumnView &cv = input_table->cols[as.value_col_idx];
                    f1_ctx.agg_views[a] = cv;
                    int32_t fidx = -1;
                    const int32_t rrc = ResolveInputColumn(
                        cv, rows, device_id, f1_ctx, h_flex, h_vn, h_need_eh, false, fidx,
                        ad.val_col);
                    if (rrc != TENZZA_AGG_OK) return rrc;
                    if (fidx >= 0) {
                        stage_ok = false;
                        break;
                    }
                }
                if (as.agg_op == TENZZA_AGG_OP_SUM_I128 || as.agg_op == TENZZA_AGG_OP_SUM_F64 ||
                    as.agg_op == TENZZA_AGG_OP_AVG || IsVarOrStdOp(as.agg_op)) {
                    if (ad.val_col.dtype == TENZZA_DTYPE_VARCHAR) return TENZZA_AGG_ERR_UNSUPPORTED;
                }
                if (as.agg_op == TENZZA_AGG_OP_AVG &&
                    (IsIntegerDType(ad.val_col.dtype) || ad.val_col.dtype == TENZZA_DTYPE_I128 ||
                     ad.val_col.dtype == TENZZA_DTYPE_BOOL)) {
                    ad.is_int_avg = 1u;
                }
                if (IsVarOrStdOp(as.agg_op)) f1_ctx.has_any_var = true;
            }
            if (stage_ok && (f1_ctx.has_inline_filter || f1_ctx.has_inline_agg_expr)) {
                const int32_t crc = CommitInlineStageItems(stage_items, f1_ctx, tracker);
                if (crc != TENZZA_AGG_OK) return crc;
                TinyAluA0Plan tiny_a0{};
                const bool has_tiny_a0 =
                    !disable_spec && TryBuildTinyAluA0Plan(f1_ctx, stage_items, tiny_a0);
                const int32_t a0rc = RunA0UngroupedFused(
                    f1_ctx, result_inout, device_id, tracker, /*max_fast_mode=*/0u,
                    has_tiny_a0 ? &tiny_a0 : nullptr);
                if (a0rc != TENZZA_AGG_ERR_UNSUPPORTED) {
                    result_inout->peak_scratch_bytes = tracker.peak_bytes;
                    return a0rc;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Path F2: Grouped Single-Pass Register-Fused E3 Evaluation (A1/A2/A4)
    // -----------------------------------------------------------------------
    const bool variant_f2_ok =
        (plan->num_keys > 0u) &&
        ((plan->variant_hint == TENZZA_AGG_VARIANT_AUTO && plan->has_limit == 0u) ||
         plan->variant_hint == TENZZA_AGG_VARIANT_A1_SMEM_DIRECT ||
         plan->variant_hint == TENZZA_AGG_VARIANT_A2_SMEM_SPILL ||
         plan->variant_hint == TENZZA_AGG_VARIANT_A4_GLOBAL_HASH);
    // Fast Zero-Unpack Direct TinyAlu A4 path (supports FIXED_COMP direct reads, 4-step SMEM
    // combiner, computed keys like EXTRACT/DATE_TRUNC, and per-agg FILTER bitmasks).
    const bool can_f2_direct =
        !disable_spec && variant_f2_ok && plan->num_keys >= 1u && plan->num_keys <= 2u &&
        plan->num_aggs <= kTinyMaxAggs && !any_var && !any_distinct && !any_varchar_mm_agg &&
        !any_rowid_mm_agg && !any_flex_count_agg && !any_val_transform &&
        (fprog != nullptr || any_key_expr || any_agg_expr);
    if (can_f2_direct) {
        GaggResolvedContext direct_ctx{};
        direct_ctx.row_count = rows;
        direct_ctx.active_row_count = rows;
        direct_ctx.keys.num_keys = plan->num_keys;
        direct_ctx.aggs.num_aggs = plan->num_aggs;
        direct_ctx.aggs.global_filter = plan->d_global_filter_bitmask_or_null;
        direct_ctx.d_external_overflow_flag =
            fused_expr_or_null ? fused_expr_or_null->d_overflow_flag_or_null : nullptr;
        direct_ctx.caller_stream =
            fused_expr_or_null ? static_cast<hipStream_t>(fused_expr_or_null->stream_or_null)
                               : nullptr;
        TinyAluA4Plan direct_a4{};
        if (TryBuildTinyAluA4PlanDirect(input_table, plan, fprog, fcols, fnum_cols, kprogs, kcols,
                                        knum_cols, aprogs, acols, anum_cols, device_id, direct_ctx,
                                        direct_a4)) {
            const int32_t drc = RunA4TinyAluInline64Direct(direct_ctx, plan, direct_a4,
                                                           result_inout, device_id, tracker);
            if (drc != TENZZA_AGG_ERR_UNSUPPORTED) {
                result_inout->peak_scratch_bytes = tracker.peak_bytes;
                return drc;
            }
        }
    }

    const bool can_f2 =
        (variant_f2_ok ||
         (plan->num_keys > 0u && plan->variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)) &&
        all_keys_f2_ok && plan->num_aggs <= kFusedMultiAggMaxAggrs && !any_var && !any_agg_filter &&
        !any_varchar_mm_agg && !any_rowid_mm_agg && !any_flex_count_agg && !any_inline_distinct &&
        !any_val_transform && (fprog == nullptr || fprog_inline) &&
        (fprog_inline || any_key_expr || any_agg_expr);

    if (can_f2) {
        GaggResolvedContext f2_ctx{};
        f2_ctx.row_count = rows;
        f2_ctx.active_row_count = rows;
        f2_ctx.keys.num_keys = plan->num_keys;
        f2_ctx.aggs.num_aggs = plan->num_aggs;
        f2_ctx.aggs.global_filter = plan->d_global_filter_bitmask_or_null;
        f2_ctx.has_any_distinct = any_distinct;
        f2_ctx.d_external_overflow_flag =
            fused_expr_or_null ? fused_expr_or_null->d_overflow_flag_or_null : nullptr;
        f2_ctx.caller_stream =
            fused_expr_or_null ? static_cast<hipStream_t>(fused_expr_or_null->stream_or_null)
                               : nullptr;

        std::vector<InlineStageItem> stage_items;
        bool stage_ok = true;
        if (fprog != nullptr) {
            if (PrepareInlineStageItem(fprog, fcols, fnum_cols, rows, device_id, f2_ctx,
                                       &f2_ctx.inline_exprs.filter_prog, stage_items) ==
                TENZZA_AGG_OK) {
                f2_ctx.has_inline_filter = true;
            } else {
                stage_ok = false;
            }
        }
        std::vector<GaggFlexVarcharRef> h_flex;
        std::vector<const tenzza::storage::internal::GpuVarcharNativeCompCol *> h_vn;
        std::vector<uint8_t> h_need_eh;
        for (uint32_t k = 0u; k < plan->num_keys && stage_ok; ++k) {
            if (kprogs[k] != nullptr) {
                if (kprog_inline[k] &&
                    PrepareInlineStageItem(kprogs[k], kcols[k], knum_cols[k], rows, device_id,
                                           f2_ctx, &f2_ctx.inline_exprs.key_progs[k],
                                           stage_items) == TENZZA_AGG_OK) {
                    f2_ctx.inline_exprs.inline_key_mask |= (1u << k);
                    f2_ctx.has_inline_key_expr = true;
                    f2_ctx.keys.cols[k].dtype = static_cast<int32_t>(kprogs[k]->output_dtype);
                } else {
                    stage_ok = false;
                }
            } else {
                const TenzzaColumnView &cv = input_table->cols[plan->keys[k].col_idx];
                f2_ctx.key_views[k] = cv;
                int32_t fidx = -1;
                if (ResolveInputColumn(cv, rows, device_id, f2_ctx, h_flex, h_vn, h_need_eh, false,
                                       fidx, f2_ctx.keys.cols[k]) != TENZZA_AGG_OK ||
                    fidx >= 0) {
                    stage_ok = false;
                }
            }
        }
        for (uint32_t a = 0u; a < plan->num_aggs && stage_ok; ++a) {
            const TenzzaAggSpec &as = plan->aggs[a];
            GaggAggDesc &ad = f2_ctx.aggs.aggs[a];
            ad = GaggAggDesc{};
            ad.agg_op = as.agg_op;
            ad.distinct_tier_hint = as.distinct_tier_hint;
            if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
            if (aprogs[a] != nullptr) {
                if (aprog_inline[a] &&
                    PrepareInlineStageItem(aprogs[a], acols[a], anum_cols[a], rows, device_id,
                                           f2_ctx, &f2_ctx.inline_exprs.agg_progs[a],
                                           stage_items) == TENZZA_AGG_OK) {
                    f2_ctx.inline_exprs.inline_agg_mask |= (1u << a);
                    f2_ctx.has_inline_agg_expr = true;
                    ad.val_col.dtype = static_cast<int32_t>(aprogs[a]->output_dtype);
                } else {
                    stage_ok = false;
                    break;
                }
            } else {
                const TenzzaColumnView &cv = input_table->cols[as.value_col_idx];
                f2_ctx.agg_views[a] = cv;
                int32_t fidx = -1;
                if (ResolveInputColumn(cv, rows, device_id, f2_ctx, h_flex, h_vn, h_need_eh, false,
                                       fidx, ad.val_col) != TENZZA_AGG_OK ||
                    fidx >= 0) {
                    stage_ok = false;
                    break;
                }
            }
            if (as.agg_op == TENZZA_AGG_OP_SUM_I128 || as.agg_op == TENZZA_AGG_OP_SUM_F64 ||
                as.agg_op == TENZZA_AGG_OP_AVG) {
                if (ad.val_col.dtype == TENZZA_DTYPE_VARCHAR) return TENZZA_AGG_ERR_UNSUPPORTED;
            }
            if (as.agg_op == TENZZA_AGG_OP_AVG &&
                (IsIntegerDType(ad.val_col.dtype) || ad.val_col.dtype == TENZZA_DTYPE_I128 ||
                 ad.val_col.dtype == TENZZA_DTYPE_BOOL)) {
                ad.is_int_avg = 1u;
            }
        }
        if (stage_ok &&
            (f2_ctx.has_inline_filter || f2_ctx.has_inline_key_expr || f2_ctx.has_inline_agg_expr)) {
            const int32_t crc = CommitInlineStageItems(stage_items, f2_ctx, tracker);
            if (crc != TENZZA_AGG_OK) return crc;
            TinyAluA4Plan tiny_a4{};
            const bool has_tiny_a4 =
                !disable_spec && TryBuildTinyAluA4Plan(f2_ctx, stage_items, tiny_a4);
            if (plan->variant_hint != TENZZA_AGG_VARIANT_L2_RADIX && has_tiny_a4) {
                const int32_t tiny_rc = RunA4TinyAluInline64Direct(
                    f2_ctx, plan, tiny_a4, result_inout, device_id, tracker);
                if (tiny_rc != TENZZA_AGG_ERR_UNSUPPORTED) {
                    result_inout->peak_scratch_bytes = tracker.peak_bytes;
                    return tiny_rc;
                }
            }
            if (f2_ctx.has_inline_key_expr && !f2_ctx.has_inline_agg_expr &&
                !f2_ctx.has_any_distinct && result_inout->capacity_groups > 0ULL &&
                (plan->variant_hint == TENZZA_AGG_VARIANT_AUTO ||
                 plan->variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)) {
                bool l2_handled = false;
                const int32_t l2_rc = RunL2RadixGroupBy(f2_ctx, plan, result_inout, device_id,
                                                        tracker, 0ULL, l2_handled);
                if (l2_rc != TENZZA_AGG_OK || l2_handled) {
                    result_inout->peak_scratch_bytes = tracker.peak_bytes;
                    return l2_rc;
                }
            }
            const int32_t f2rc =
                RunA4GlobalHashFused(f2_ctx, plan, result_inout, device_id, tracker);
            if (f2rc != TENZZA_AGG_ERR_UNSUPPORTED) {
                result_inout->peak_scratch_bytes = tracker.peak_bytes;
                return f2rc;
            }
        }
    }

    // -----------------------------------------------------------------------
    // General Fallback: 1-Pass Compact Bitmask Filter + Full E3/E4 Materialization
    // -----------------------------------------------------------------------
    GaggResolvedContext fb_ctx{};
    fb_ctx.d_external_overflow_flag =
        fused_expr_or_null ? fused_expr_or_null->d_overflow_flag_or_null : nullptr;
    fb_ctx.caller_stream =
        fused_expr_or_null ? static_cast<hipStream_t>(fused_expr_or_null->stream_or_null) : nullptr;

    TenzzaAggPlanDesc eff_plan = *plan;
    TenzzaAggKeySpec eff_keys[TENZZA_AGG_MAX_KEYS]{};
    TenzzaAggSpec eff_aggs[TENZZA_AGG_MAX_AGGS]{};
    if (plan->num_keys > 0u) {
        std::memcpy(eff_keys, plan->keys, plan->num_keys * sizeof(TenzzaAggKeySpec));
        eff_plan.keys = eff_keys;
    }
    std::memcpy(eff_aggs, plan->aggs, plan->num_aggs * sizeof(TenzzaAggSpec));
    eff_plan.aggs = eff_aggs;

    std::vector<TenzzaColumnView> eff_cols;
    eff_cols.reserve(static_cast<size_t>(input_table->num_cols) + plan->num_keys + plan->num_aggs);
    for (uint32_t c = 0u; c < input_table->num_cols; ++c) {
        eff_cols.push_back(input_table->cols[c]);
    }

    DeviceBuf d_filt_bitmask;
    if (fprog != nullptr && rows > 0ULL) {
        const auto &hw_prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
        const uint32_t max_grid = std::max<uint32_t>(256u, hw_prof.multiprocessor_count * 8u);
        const uint64_t nwords = NumBitmaskWords(rows);
        if (!d_filt_bitmask.Alloc(static_cast<size_t>(nwords) * sizeof(uint64_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        auto compact_selective_on_stream = [&](hipStream_t stream, uint32_t *d_cur,
                                               uint64_t h_pass) -> bool {
            fb_ctx.has_precomputed_filter_popcnt = true;
            fb_ctx.precomputed_filter_popcnt = h_pass;
            if (h_pass == 0ULL) {
                fb_ctx.global_filter_all_false = true;
                fb_ctx.active_row_count = 0ULL;
                eff_plan.d_global_filter_bitmask_or_null = nullptr;
                return true;
            }
            if (rows >= 262144ULL && h_pass * 4ULL < rows) {
                const size_t act_bytes = static_cast<size_t>(h_pass) * sizeof(uint32_t);
                if (tracker.CanReserve(static_cast<uint64_t>(AlignUp(act_bytes)) + 4096ULL)) {
                    DeviceBuf d_act;
                    if (d_act.Alloc(act_bytes, &tracker) &&
                        !HipFail(hipMemsetAsync(d_cur, 0, sizeof(uint32_t), stream))) {
                        const uint32_t cgrid = std::min<uint32_t>(
                            max_grid, std::max<uint32_t>(1u, GridBlocksFor(nwords)));
                        if (LaunchCompactBitmaskRows(stream, cgrid,
                                                     d_filt_bitmask.As<uint64_t>(), nwords, rows,
                                                     d_act.As<uint32_t>(), d_cur)) {
                            fb_ctx.d_active_rows = d_act.As<uint32_t>();
                            fb_ctx.active_row_count = h_pass;
                            fb_ctx.owned_expr_bufs.push_back(std::move(d_act));
                            eff_plan.d_global_filter_bitmask_or_null = nullptr;
                            return true;
                        }
                    }
                }
            }
            eff_plan.d_global_filter_bitmask_or_null = d_filt_bitmask.As<uint64_t>();
            return true;
        };

        bool filter_done = false;
        // Fast E5 JIT compiled direct-to-bitmask filter path (FLAT + FIXED_COMP).
        if (!disable_spec) {
            bool e5_fhandled = false;
            uint64_t e5_pass = 0ULL;
            const TenzzaExprStatus e5_fst = tenzza::jit::TryRunStageFilterBitmask(
                fprog, fcols, fnum_cols, rows, plan->d_global_filter_bitmask_or_null,
                d_filt_bitmask.As<uint64_t>(), device_id, &e5_pass, &e5_fhandled);
            if (e5_fhandled) {
                if (e5_fst == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) {
                    PropagateExternalOverflow(fb_ctx.caller_stream, fb_ctx);
                    return TENZZA_AGG_ERR_OVERFLOW;
                }
                if (e5_fst != TENZZA_EXPR_OK) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                auto sc_c = tenzza::runtime::arena_pool::ArenaPool().Acquire(
                    tenzza::runtime::arena_pool::ExecLane::FAST, 4096u, device_id);
                if (sc_c && sc_c.Ensure(4096u, 256u, device_id)) {
                    DefaultStreamFence cfence;
                    if (cfence.Wait(sc_c.stream(), fb_ctx.caller_stream)) {
                        BumpAlloc cba(sc_c.d_base(), sc_c.d_cap());
                        auto *d_ccur = cba.Alloc<uint32_t>(1u);
                        if (d_ccur) {
                            (void)compact_selective_on_stream(sc_c.stream(), d_ccur, e5_pass);
                        }
                    }
                }
                filter_done = true;
            }
        }
        // Fast Zero-Unpack TinyAlu filter-to-bitmask path (reads FIXED_COMP directly).
        if (!filter_done && !disable_spec) {
            TinyCompColTable fcomp_tbl{};
            TinyFilterDevPlan h_fplan{};
            std::vector<std::shared_ptr<void>> fpins;
            if (TryCompileTinyAluProgFromViews(fprog, fcols, fnum_cols, rows, device_id, fpins,
                                               fcomp_tbl, h_fplan.prog)) {
                h_fplan.num_comp_cols = fcomp_tbl.num_cols;
                h_fplan.has_compressed = fcomp_tbl.has_comp ? 1u : 0u;
                h_fplan.delta_for_col_mask = fcomp_tbl.delta_for_mask;
                for (uint8_t c = 0u; c < fcomp_tbl.num_cols; ++c) {
                    h_fplan.comp_cols[c] = fcomp_tbl.cols[c];
                }
                struct TinyFiltMeta {
                    uint64_t pass;
                    uint32_t ovf;
                    uint32_t fb;
                };
                static_assert(sizeof(TinyFiltMeta) == 16u, "TinyFiltMeta layout");
                const size_t fstage = AlignUp(sizeof(TinyFilterDevPlan)) + 256u;
                DefaultStreamFence fence;
                auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
                    tenzza::runtime::arena_pool::ExecLane::FAST, std::max<size_t>(4096u, fstage),
                    device_id);
                if (!sc || !sc.Ensure(std::max<size_t>(4096u, fstage), 256u, device_id)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
                hipStream_t stream = sc.stream();
                if (!fence.Wait(stream, fb_ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                BumpAlloc ba(sc.d_base(), sc.d_cap());
                auto *d_fplan = ba.Alloc<TinyFilterDevPlan>(1u);
                auto *d_fmeta = ba.Alloc<TinyFiltMeta>(1u);
                auto *d_cur = ba.Alloc<uint32_t>(1u);
                if (!d_fplan || !d_fmeta || !d_cur) return TENZZA_AGG_ERR_DEVICE_ALLOC;
                if (!StageH2DAsync(d_fplan, &h_fplan, sizeof(TinyFilterDevPlan), stream) ||
                    HipFail(hipMemsetAsync(d_fmeta, 0, sizeof(TinyFiltMeta), stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                const uint32_t fgrid =
                    std::min<uint32_t>(max_grid, std::max<uint32_t>(1u, GridBlocksFor(rows)));
                if (h_fplan.has_compressed != 0u) {
                    EvalTinyAluFilterToBitmaskKernel<true><<<fgrid, kBlockThreads, 0, stream>>>(
                        d_fplan, plan->d_global_filter_bitmask_or_null, rows,
                        d_filt_bitmask.As<uint64_t>(), &d_fmeta->pass, &d_fmeta->ovf, &d_fmeta->fb);
                } else {
                    EvalTinyAluFilterToBitmaskKernel<false><<<fgrid, kBlockThreads, 0, stream>>>(
                        d_fplan, plan->d_global_filter_bitmask_or_null, rows,
                        d_filt_bitmask.As<uint64_t>(), &d_fmeta->pass, &d_fmeta->ovf, &d_fmeta->fb);
                }
                TinyFiltMeta h_fmeta{};
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(sc.h_meta(), d_fmeta, sizeof(TinyFiltMeta),
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                std::memcpy(&h_fmeta, sc.h_meta(), sizeof(TinyFiltMeta));
                if (h_fmeta.fb == 0u) {
                    if (h_fmeta.ovf != 0u) {
                        PropagateExternalOverflow(stream, fb_ctx);
                        return TENZZA_AGG_ERR_OVERFLOW;
                    }
                    (void)compact_selective_on_stream(stream, d_cur, h_fmeta.pass);
                    filter_done = true;
                }
            }
        }
        if (!filter_done && fprog_inline) {
            std::vector<InlineStageItem> fitems;
            tenzza::expr::inlined::ExprInlineProgramRef fref{};
            if (PrepareInlineStageItem(fprog, fcols, fnum_cols, rows, device_id, fb_ctx, &fref,
                                       fitems) == TENZZA_AGG_OK &&
                CommitInlineStageItems(fitems, fb_ctx, tracker) == TENZZA_AGG_OK) {
                struct InlineFiltMeta {
                    uint64_t pass;
                    uint32_t ovf;
                    uint32_t _pad;
                };
                static_assert(sizeof(InlineFiltMeta) == 16u, "InlineFiltMeta layout");
                DefaultStreamFence fence;
                auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                               4096u, device_id);
                if (!sc || !sc.Ensure(4096u, 256u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
                hipStream_t stream = sc.stream();
                if (!fence.Wait(stream, fb_ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                BumpAlloc ba(sc.d_base(), sc.d_cap());
                auto *d_fmeta = ba.Alloc<InlineFiltMeta>(1u);
                auto *d_cur = ba.Alloc<uint32_t>(1u);
                if (!d_fmeta || !d_cur) return TENZZA_AGG_ERR_DEVICE_ALLOC;
                if (HipFail(hipMemsetAsync(d_fmeta, 0, sizeof(InlineFiltMeta), stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                const uint32_t fgrid =
                    std::min<uint32_t>(max_grid, std::max<uint32_t>(1u, GridBlocksFor(rows)));
                EvalInlineFilterToBitmaskKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                    fref, plan->d_global_filter_bitmask_or_null, rows,
                    d_filt_bitmask.As<uint64_t>(), &d_fmeta->pass, &d_fmeta->ovf);
                InlineFiltMeta h_fmeta{};
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(sc.h_meta(), d_fmeta, sizeof(InlineFiltMeta),
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                std::memcpy(&h_fmeta, sc.h_meta(), sizeof(InlineFiltMeta));
                if (h_fmeta.ovf != 0u) {
                    PropagateExternalOverflow(stream, fb_ctx);
                    return TENZZA_AGG_ERR_OVERFLOW;
                }
                (void)compact_selective_on_stream(stream, d_cur, h_fmeta.pass);
                filter_done = true;
            }
        }
        if (!filter_done) {
            TenzzaColumnView bview{};
            const int32_t brc = EvalExprColsToTempView(fprog, fcols, fnum_cols, rows, device_id,
                                                       fb_ctx, tracker, bview);
            if (brc != TENZZA_AGG_OK) {
                if (brc == TENZZA_AGG_ERR_OVERFLOW) PropagateExternalOverflow(nullptr, fb_ctx);
                return brc;
            }
            DefaultStreamFence fence;
            auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                           device_id);
            if (!sc || !sc.Ensure(4096u, 256u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            hipStream_t stream = sc.stream();
            if (!fence.Wait(stream, fb_ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            BumpAlloc ba(sc.d_base(), sc.d_cap());
            auto *d_pass = ba.Alloc<uint64_t>(1u);
            auto *d_cur = ba.Alloc<uint32_t>(1u);
            if (!d_pass || !d_cur) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            if (HipFail(hipMemsetAsync(d_pass, 0, sizeof(uint64_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t wgrid =
                std::min<uint32_t>(max_grid, std::max<uint32_t>(1u, GridBlocksFor(nwords)));
            BoolColToBitmaskKernel<<<wgrid, kBlockThreads, 0, stream>>>(
                static_cast<const uint8_t *>(bview.d_data), bview.d_valid_bits,
                plan->d_global_filter_bitmask_or_null, rows, d_filt_bitmask.As<uint64_t>(), d_pass);
            uint64_t h_pass = 0ULL;
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(sc.h_meta(), d_pass, sizeof(uint64_t), hipMemcpyDeviceToHost,
                                       stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&h_pass, sc.h_meta(), sizeof(uint64_t));
            (void)compact_selective_on_stream(stream, d_cur, h_pass);
        }
        // Release d_filt_bitmask strictly after ExecSlotLease teardown synced CompactBitmaskRowsKernel.
        if (fb_ctx.d_active_rows != nullptr || fb_ctx.global_filter_all_false) {
            d_filt_bitmask.Reset();
        }
    }

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (kprogs[k] != nullptr) {
            TenzzaColumnView kv{};
            const int32_t krc = EvalExprColsToTempView(kprogs[k], kcols[k], knum_cols[k], rows,
                                                       device_id, fb_ctx, tracker, kv);
            if (krc != TENZZA_AGG_OK) {
                if (krc == TENZZA_AGG_ERR_OVERFLOW) PropagateExternalOverflow(nullptr, fb_ctx);
                return krc;
            }
            eff_keys[k].is_expr = 0u;
            eff_keys[k].expr_program_or_null = nullptr;
            eff_keys[k].col_idx = static_cast<uint32_t>(eff_cols.size());
            eff_cols.push_back(kv);
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (plan->aggs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR && aprogs[a] != nullptr) {
            TenzzaColumnView av{};
            const int32_t arc = EvalExprColsToTempView(aprogs[a], acols[a], anum_cols[a], rows,
                                                       device_id, fb_ctx, tracker, av);
            if (arc != TENZZA_AGG_OK) {
                if (arc == TENZZA_AGG_ERR_OVERFLOW) PropagateExternalOverflow(nullptr, fb_ctx);
                return arc;
            }
            eff_aggs[a].has_expr_input = 0u;
            eff_aggs[a].expr_input_or_null = nullptr;
            eff_aggs[a].value_col_idx = static_cast<uint32_t>(eff_cols.size());
            eff_cols.push_back(av);
        }
    }

    TenzzaTableDesc eff_table = *input_table;
    eff_table.cols = eff_cols.empty() ? nullptr : eff_cols.data();
    eff_table.num_cols = static_cast<uint32_t>(eff_cols.size());

    const int32_t vrc =
        ValidateAndResolvePlan(&eff_table, &eff_plan, result_inout, device_id, fb_ctx, tracker);
    if (vrc != TENZZA_AGG_OK) return vrc;
    return DispatchResolvedVariant(fb_ctx, &eff_plan, result_inout, device_id, tracker);
}

// Whole-stage E5 fused aggregation with optional live Join SIP 512-bit Blocked Bloom + ZoneMap.
// Contract:
// - When sip_bloom_or_null == nullptr, delegates directly to tenzza_agg_eval_fused.
// - When sip_bloom_or_null != nullptr, attempts fused E5 execution via TryRunE5FusedAgg.
// - If E5 declines (*out_handled == false, e.g., VARCHAR/Dict SIP key, unsupported op,
//   rows < E5 threshold, high NDV, or checked-I128 safe-bound fallback), returns
//   TENZZA_AGG_ERR_UNSUPPORTED without ever silently dropping the bloom filter so the caller
//   falls back cleanly to tenzza_join_bloom_probe_bitmask + tenzza_agg_eval_fused.
extern "C" int32_t tenzza_agg_eval_fused_sip(
    const TenzzaTableDesc *table, const TenzzaAggPlanDesc *plan,
    const TenzzaAggFusedExprInput *fused_expr_or_null,
    const struct TenzzaJoinBloomFilterHandle *sip_bloom_or_null, uint32_t sip_key_col_idx,
    TenzzaAggResultDesc *result_inout, int32_t device_id) {
    using namespace tenzza::agg;
    if (sip_bloom_or_null == nullptr) {
        return tenzza_agg_eval_fused(table, plan, fused_expr_or_null, result_inout, device_id);
    }
    if (!table || !plan || !result_inout) return TENZZA_AGG_ERR_INVALID_ARG;
    if (fused_expr_or_null != nullptr && fused_expr_or_null->flags != 0u) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (plan->num_keys > TENZZA_AGG_MAX_KEYS || plan->num_aggs == 0u ||
        plan->num_aggs > TENZZA_AGG_MAX_AGGS) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (plan->num_keys > 0u && !plan->keys) return TENZZA_AGG_ERR_INVALID_ARG;
    if (!plan->aggs || !result_inout->out_agg_cols) return TENZZA_AGG_ERR_INVALID_ARG;
    if (table->num_cols > 0u && !table->cols) return TENZZA_AGG_ERR_INVALID_ARG;
    if (sip_key_col_idx >= table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
    if (table->row_count >= static_cast<uint64_t>(kEmptyRowId)) return TENZZA_AGG_ERR_OVERFLOW;
    if (plan->variant_hint < TENZZA_AGG_VARIANT_AUTO ||
        plan->variant_hint > TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }

    // Fail-closed non-binary collation checks must never be masked by ERR_UNSUPPORTED.
    if (fused_expr_or_null != nullptr && fused_expr_or_null->filter_prog_or_null != nullptr &&
        fused_expr_or_null->filter_prog_or_null->collation_is_non_binary != 0u) {
        return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
    }
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        const TenzzaExprProgramDesc *kp =
            (fused_expr_or_null && fused_expr_or_null->key_progs_or_null &&
             fused_expr_or_null->key_progs_or_null[k] != nullptr)
                ? fused_expr_or_null->key_progs_or_null[k]
                : (plan->keys[k].is_expr != 0u ? plan->keys[k].expr_program_or_null : nullptr);
        if (kp != nullptr && kp->collation_is_non_binary != 0u) {
            return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (plan->aggs[a].collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (plan->aggs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            const TenzzaExprProgramDesc *ap =
                (fused_expr_or_null && fused_expr_or_null->agg_progs_or_null &&
                 fused_expr_or_null->agg_progs_or_null[a] != nullptr)
                    ? fused_expr_or_null->agg_progs_or_null[a]
                    : (plan->aggs[a].has_expr_input != 0u ? plan->aggs[a].expr_input_or_null
                                                          : nullptr);
            if (ap != nullptr && ap->collation_is_non_binary != 0u) {
                return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
            }
        }
    }

    if (sip_bloom_or_null->d_bloom_words == nullptr || sip_bloom_or_null->num_blocks == 0ULL) {
        return (sip_bloom_or_null->build_row_count == 0ULL) ? TENZZA_AGG_ERR_UNSUPPORTED
                                                            : TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (table->row_count > 0ULL && sip_bloom_or_null->device_id != device_id) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }
    if (IsAggSpecializationsDisabled(plan, fused_expr_or_null)) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }

    tenzza::jit::StageAggPlanDesc fplan{};
    fplan.input_table = table;
    fplan.plan = plan;
    fplan.fused_expr_or_null = fused_expr_or_null;
    fplan.d_sip_bloom_words_or_null =
        static_cast<const uint32_t *>(sip_bloom_or_null->d_bloom_words);
    fplan.sip_bloom_num_blocks = sip_bloom_or_null->num_blocks;
    fplan.sip_min_i64 = sip_bloom_or_null->min_i64;
    fplan.sip_max_i64 = sip_bloom_or_null->max_i64;
    fplan.sip_key_col_idx = sip_key_col_idx;
    fplan.sip_has_zonemap = sip_bloom_or_null->has_i64_zonemap;

    bool e5_handled = false;
    const TenzzaAggStatus e5_st =
        tenzza::jit::TryRunStageAggFused(&fplan, result_inout, device_id, &e5_handled);
    if (e5_handled) return static_cast<int32_t>(e5_st);
    return TENZZA_AGG_ERR_UNSUPPORTED;
}
