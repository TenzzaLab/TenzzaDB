// SPDX-License-Identifier: Apache-2.0
// F1/F2 inline E3 fused kernels, Tiny ALU host compiler, and public grouped_agg_v2 C ABI entrypoints.

#include "ops/agg/grouped_agg_internal.hpp"
#include "ops/agg/agg_fast16_eval.hpp"
#include "ops/agg/agg_tiny_alu_device.hpp"

namespace tenzza::agg {
namespace {

__global__ void GatherInlineKeyExprByRowIdsKernel(
    tenzza::expr::inlined::ExprInlineProgramRef kref, const uint32_t *row_ids, uint64_t out_count,
    void *dst_data, uint64_t *dst_valid, uint32_t *d_any_null, uint32_t *d_overflow) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ FilterProgSmemFast s_kp;
    tenzza::expr::inlined::LoadInlineProgramToShared(kref, s_kp.prog, s_kp.meta, s_kp.inputs);

    const uint32_t tid = threadIdx.x;
    const uint8_t fast_mode = ClassifyFastInlineProgram(s_kp.prog);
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
                    EvalInlineProgFastDispatch(fast_mode, s_kp.prog, s_kp.meta, s_kp.inputs, r);
                if (res.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    tenzza::expr::StoreScalar64ToCol(dst_data, dt, i, 0ULL);
                } else if (res.valid == 0u) {
                    tenzza::expr::StoreScalar64ToCol(dst_data, dt, i, 0ULL);
                } else {
                    if (dt == TENZZA_DTYPE_F32) {
                        static_cast<float *>(dst_data)[i] = tenzza::runtime::semantics::CanonicalizeF32(
                            tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(res.val)));
                    } else if (dt == TENZZA_DTYPE_F64) {
                        static_cast<double *>(dst_data)[i] = tenzza::runtime::semantics::CanonicalizeF64(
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
    const uint8_t fast_mode = ClassifyFastInlineProgram(s_fp.prog);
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
                    EvalInlineProgFastDispatch(fast_mode, s_fp.prog, s_fp.meta, s_fp.inputs, r);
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
        (prog->max_live_regs > TENZZA_EXPR_MAX_REGISTERS) || ((prog->flags & 1u) != 0u) ||
        (out_dt == TENZZA_DTYPE_I128);
    int32_t erc = TENZZA_EXPR_ERR_UNSUPPORTED;
    if (!need_microtile && out_dt <= TENZZA_DTYPE_BOOL) {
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

struct TinyFlatCacheEntry {
    TenzzaColKey key{};
    uint8_t dtype = 0u;
    TinyColPtr ptr{};
    uint8_t tag = 0xFFu;
    bool has_nulls = false;
};

struct TinyCompColTable {
    tenzza::expr::CompressedFixedColDev cols[kTinyMaxCompCols]{};
    TenzzaColKey keys[kTinyMaxCompCols]{};
    uint8_t num_cols = 0u;
    bool has_comp = false;
    TinyFlatCacheEntry flat_cache[16]{};
    uint8_t num_flat_cache = 0u;
};

struct TinyFilterDevPlan {
    TinyAluProg prog{};
    tenzza::expr::CompressedFixedColDev comp_cols[kTinyMaxCompCols]{};
    uint8_t num_comp_cols = 0u;
    uint8_t has_compressed = 0u;
    uint8_t _pad[6]{};
};

template <bool kHasComp>
__launch_bounds__(256, 3)
__global__ void EvalTinyAluFilterToBitmaskKernel(
    const TinyFilterDevPlan *__restrict__ d_plan,
    const uint64_t *__restrict__ existing_filter_or_null, uint64_t num_rows,
    uint64_t *__restrict__ dst_bitmask, uint64_t *__restrict__ d_pass_cnt,
    uint32_t *__restrict__ d_overflow, uint32_t *__restrict__ d_need_fb) {
    __shared__ uint8_t s_pass[kBlockThreads];
    __shared__ uint8_t s_bytes[32u];
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ TinyAluProg s_filt;
    __shared__ std::conditional_t<kHasComp, TinyBlockCompCache, TinyEmptyCompCache> s_comp_cache;

    const uint32_t tid = threadIdx.x;
    const uint32_t num_comp = d_plan->num_comp_cols;
    CopyTinyProgToShared(&d_plan->prog, s_filt);
    if constexpr (kHasComp) InitTinyBlockCompCache(s_comp_cache);
    __syncthreads();

    const uint64_t num_words = NumBitmaskWords(num_rows);
    const uint64_t total_tiles = (num_rows + kBlockThreads - 1ULL) / kBlockThreads;
    const uint64_t tiles_per_blk = (total_tiles + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t tile_begin = static_cast<uint64_t>(blockIdx.x) * tiles_per_blk;
    const uint64_t tile_end = (tile_begin + tiles_per_blk < total_tiles)
                                  ? (tile_begin + tiles_per_blk)
                                  : total_tiles;
    uint64_t local_pass = 0ULL;
    bool local_ovf = false;
    bool local_fb = false;

    for (uint64_t t = tile_begin; t < tile_end; ++t) {
        const uint64_t block_row = t * kBlockThreads;
        const TinyBlockCompCache *cache_ptr = nullptr;
        if constexpr (kHasComp) {
            const uint64_t block_end =
                (block_row + kBlockThreads < num_rows) ? (block_row + kBlockThreads) : num_rows;
            RefreshTinyBlockCompCache(d_plan->comp_cols, num_comp, block_row, block_end - 1ULL,
                                      s_comp_cache);
            cache_ptr = &s_comp_cache;
        }
        const uint64_t r = block_row + tid;
        uint8_t p = 0u;
        if (r < num_rows && !local_ovf && !local_fb) {
            if (existing_filter_or_null == nullptr || RowIsValid(existing_filter_or_null, r)) {
                const auto res = EvalTinyAluProg<kHasComp>(
                    s_filt, r, kHasComp ? d_plan->comp_cols : nullptr, cache_ptr, &local_fb);
                if (!local_fb) {
                    if (res.overflow != 0u) {
                        local_ovf = true;
                    } else if (res.valid != 0u && res.val != 0ULL) {
                        p = 1u;
                        ++local_pass;
                    }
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
        __syncthreads();
    }

    if (local_ovf) atomicOr(d_overflow, 1u);
    if (local_fb && d_need_fb != nullptr) atomicOr(d_need_fb, 1u);
    s_cnt[tid] = local_pass;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(d_pass_cnt, s_cnt[0]);
}

TinyMagicDiv64 TinyMakeMagicSigned64(int64_t d) {
    TinyMagicDiv64 m{};
    const bool neg = (d < 0LL);
    const uint64_t ad = neg ? static_cast<uint64_t>(-d) : static_cast<uint64_t>(d);
    m.d = ad;
    if (ad == 1ULL) {
        m.flags = static_cast<uint8_t>(4u | (neg ? 8u : 0u));
        return m;
    }
    if ((ad & (ad - 1ULL)) == 0ULL) {
        for (uint64_t t = ad; t > 1ULL; t >>= 1u) ++m.shift;
        m.flags = static_cast<uint8_t>(2u | (neg ? 8u : 0u));
        return m;
    }
    constexpr uint64_t kT = 1ULL << 63u;
    const uint64_t anc = kT - 1ULL - (kT % ad);
    uint32_t p = 63u;
    uint64_t q1 = kT / anc, r1 = kT - q1 * anc, q2 = kT / ad, r2 = kT - q2 * ad, delta = 0ULL;
    do {
        ++p; q1 <<= 1u; r1 <<= 1u; if (r1 >= anc) { ++q1; r1 -= anc; }
        q2 <<= 1u; r2 <<= 1u; if (r2 >= ad) { ++q2; r2 -= ad; }
        delta = ad - r2;
    } while (q1 < delta || (q1 == delta && r1 == 0ULL));
    const int64_t M = static_cast<int64_t>(q2 + 1ULL);
    m.magic = static_cast<uint64_t>(M); m.shift = static_cast<uint8_t>(p - 64u);
    m.flags = static_cast<uint8_t>((M < 0LL ? 1u : 0u) | (neg ? 8u : 0u));
    return m;
}

uint8_t TinyResolveColTag(uint8_t dt, uint8_t fw, uint8_t has_nulls, uint8_t is_u8, const void *vp) {
    if (dt > TENZZA_DTYPE_BOOL) return 0xFFu;
    uint8_t eff = dt;
    if (fw != 0u && dt != TENZZA_DTYPE_F32 && dt != TENZZA_DTYPE_F64) {
        if (tenzza::expr::IsSignedIntDType(dt)) {
            eff = (fw == 1u) ? static_cast<uint8_t>(TENZZA_DTYPE_I8)
                  : ((fw == 2u) ? static_cast<uint8_t>(TENZZA_DTYPE_I16)
                  : ((fw == 4u) ? static_cast<uint8_t>(TENZZA_DTYPE_I32)
                  : ((fw == 8u) ? static_cast<uint8_t>(TENZZA_DTYPE_I64) : static_cast<uint8_t>(0xFFu))));
            if (eff == 0xFFu) return 0xFFu;
        } else if (dt == TENZZA_DTYPE_BOOL) {
            if (fw != 1u) return 0xFFu;
        } else {
            const uint8_t nw = (dt == TENZZA_DTYPE_U8) ? 1u : ((dt == TENZZA_DTYPE_U16) ? 2u : ((dt == TENZZA_DTYPE_U32) ? 4u : 8u));
            if (fw != nw) return 0xFFu;
        }
    }
    return (has_nulls == 0u || vp == nullptr) ? eff : static_cast<uint8_t>((is_u8 != 0u ? 32u : 16u) + eff);
}

bool TinyIsLosslessIntWiden(uint8_t s, uint8_t d) {
    if (s == d) return true;
    if (tenzza::expr::IsSignedIntDType(s) && tenzza::expr::IsSignedIntDType(d)) return d > s;
    if (tenzza::expr::IsUnsignedIntDType(s) && tenzza::expr::IsUnsignedIntDType(d)) return d > s;
    return (s == TENZZA_DTYPE_U8 && (d == TENZZA_DTYPE_I16 || d == TENZZA_DTYPE_I32 || d == TENZZA_DTYPE_I64)) ||
           (s == TENZZA_DTYPE_U16 && (d == TENZZA_DTYPE_I32 || d == TENZZA_DTYPE_I64)) || (s == TENZZA_DTYPE_U32 && d == TENZZA_DTYPE_I64);
}

bool TinyIsExactF64DivConst(double b) {
    if (!std::isfinite(b)) return false;
    const double ab = std::fabs(b);
    if (ab < 1e-100 || ab > 1e100) return false;
    const uint64_t bits = tenzza::runtime::semantics::DoubleToBits(ab);
    uint64_t mant = (bits & ((1ULL << 52u) - 1ULL)) | (1ULL << 52u);
    while ((mant & 1ULL) == 0ULL) mant >>= 1u;
    return mant < (1ULL << 49u);
}

bool ResolveViewForTiny(const TenzzaColumnView &v, uint64_t rows, int32_t device_id,
                        std::vector<std::shared_ptr<void>> &pins, TinyCompColTable &comp_tbl,
                        TinyColPtr &ptr_out, uint8_t &tag_out, uint8_t &comp_idx_out,
                        bool &has_nulls_out) {
    ptr_out = TinyColPtr{nullptr, nullptr};
    tag_out = 0xFFu;
    comp_idx_out = 0xFFu;
    has_nulls_out = false;
    if (v.d_indexed_row_ids != nullptr || v.dtype > TENZZA_DTYPE_BOOL) return false;
    if (v.storage_kind != TENZZA_STORAGE_FLAT && v.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) {
        return false;
    }
    if (rows == 0ULL) {
        tag_out = static_cast<uint8_t>(v.dtype);
        has_nulls_out = (v.has_nulls != 0u);
        return true;
    }
    const bool is_store_ref = (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF);
    const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : rows;
    const TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
    if (is_store_ref) {
        for (uint8_t i = 0u; i < comp_tbl.num_flat_cache; ++i) {
            const auto &fe = comp_tbl.flat_cache[i];
            if (fe.key.table_hash == ck.table_hash && fe.key.row_count == ck.row_count &&
                fe.key.col_idx == ck.col_idx && fe.dtype == static_cast<uint8_t>(v.dtype)) {
                ptr_out = fe.ptr;
                tag_out = fe.tag;
                has_nulls_out = fe.has_nulls;
                return true;
            }
        }
        for (uint8_t i = 0u; i < comp_tbl.num_cols; ++i) {
            if (comp_tbl.keys[i].table_hash == ck.table_hash &&
                comp_tbl.keys[i].row_count == ck.row_count &&
                comp_tbl.keys[i].col_idx == ck.col_idx &&
                comp_tbl.cols[i].dtype == static_cast<uint8_t>(v.dtype)) {
                comp_idx_out = i;
                tag_out = comp_tbl.cols[i].dtype;
                has_nulls_out = (comp_tbl.cols[i].has_nulls != 0u);
                return true;
            }
        }
    }
    tenzza::expr::CompressedFixedColDev cc{};
    bool is_comp = false;
    if (tenzza::expr::ResolveCompressedOrFlatCol(v, rows, device_id, pins, cc, is_comp) !=
        TENZZA_EXPR_OK) {
        return false;
    }
    has_nulls_out = (cc.has_nulls != 0u);
    if (is_comp) {
        uint8_t slot = comp_tbl.num_cols;
        for (uint8_t i = 0u; i < comp_tbl.num_cols; ++i) {
            if (comp_tbl.keys[i].table_hash == ck.table_hash &&
                comp_tbl.keys[i].row_count == ck.row_count &&
                comp_tbl.keys[i].col_idx == ck.col_idx &&
                comp_tbl.cols[i].dtype == cc.dtype) {
                slot = i;
                break;
            }
        }
        if (slot == comp_tbl.num_cols) {
            if (comp_tbl.num_cols >= kTinyMaxCompCols) return false;
            comp_tbl.cols[slot] = cc;
            comp_tbl.keys[slot] = ck;
            ++comp_tbl.num_cols;
        }
        comp_tbl.has_comp = true;
        comp_idx_out = slot;
        tag_out = cc.dtype;
        return true;
    }
    const void *vp = (cc.has_nulls == 0u)
                         ? nullptr
                         : (cc.valid_is_u8 != 0u ? static_cast<const void *>(cc.valid_u8)
                                                 : static_cast<const void *>(cc.valid_bits));
    tag_out = TinyResolveColTag(cc.dtype, cc.fixed_width, cc.has_nulls, cc.valid_is_u8, vp);
    if (tag_out == 0xFFu) return false;
    ptr_out = TinyColPtr{cc.data, vp};
    if (is_store_ref && comp_tbl.num_flat_cache < 16u) {
        auto &fe = comp_tbl.flat_cache[comp_tbl.num_flat_cache++];
        fe.key = ck;
        fe.dtype = static_cast<uint8_t>(v.dtype);
        fe.ptr = ptr_out;
        fe.tag = tag_out;
        fe.has_nulls = has_nulls_out;
    }
    return true;
}

bool LowerTinyAluInstructions(const TenzzaExprProgramDesc &p,
                              const tenzza::expr::ExprProgramMeta &meta, uint32_t num_inputs,
                              TinyAluProg &out) {
    uint8_t num_divs = 0u;
    auto add_div = [&](const TinyMagicDiv64 &md, uint8_t &idx_out) -> bool {
        for (uint8_t i = 0u; i < num_divs; ++i) {
            if (out.divs[i].d == md.d && out.divs[i].magic == md.magic &&
                out.divs[i].shift == md.shift && out.divs[i].flags == md.flags) {
                idx_out = i;
                return true;
            }
        }
        if (num_divs >= kTinyMaxDivs) return false;
        idx_out = num_divs;
        out.divs[num_divs++] = md;
        return true;
    };

    bool r_const[8]{}, r_cvalid[8]{};
    uint64_t r_cval[8]{};
    uint8_t r_sf64[8]{};
    int8_t r_col[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    for (uint16_t pc = 0u; pc < p.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = p.instructions[pc];
        if (ins.dst_reg >= 8u || ins.result_type > TENZZA_DTYPE_BOOL) return false;
        const uint8_t dst = ins.dst_reg, s0 = ins.src0_reg, s1 = ins.src1_reg, s2 = ins.src2_reg;
        const uint8_t s0_dt = meta.src0_dtype[pc], s1_dt = meta.src1_dtype[pc], dt = ins.result_type;
        TinyAluInstr ti{};
        ti.dst = dst;
        ti.s0 = s0;
        ti.s1 = s1;
        ti.s2 = s2;
        bool dst_const = false, dst_cvalid = false;
        uint64_t dst_cval = 0ULL;
        uint8_t dst_sf64 = 0u;
        int8_t dst_col = -1;

        switch (ins.opcode) {
        case TENZZA_EOP_COLUMN: {
            if (s0 >= num_inputs) return false;
            uint8_t hit_r = 8u;
            for (uint8_t rr = 0u; rr < 8u; ++rr) {
                if (r_col[rr] == static_cast<int8_t>(s0)) {
                    hit_r = rr;
                    break;
                }
            }
            if (hit_r < 8u) {
                ti.op = TINY_MOV;
                ti.s0 = hit_r;
                ti.s1 = 0u;
                ti.use_mask = 1u;
            } else {
                ti.op = TINY_COL;
                ti.s1 = out.col_tag[s0];
            }
            dst_col = static_cast<int8_t>(s0);
            break;
        }
        case TENZZA_EOP_CONSTANT:
            tenzza::expr::EvalConstScalar64(ins, dst_cval, dst_cvalid);
            ti.op = TINY_CONST;
            ti.imm = dst_cval;
            ti.aux = dst_cvalid ? 1u : 0u;
            dst_const = true;
            if (dt == TENZZA_DTYPE_F64 && dst_cvalid) {
                const double dv = tenzza::runtime::semantics::BitsToDouble(dst_cval);
                if (dv == 0.0 || (std::fabs(dv) >= 1e-100 && std::fabs(dv) <= 1e100)) dst_sf64 = 1u;
            }
            break;
        case TENZZA_EOP_REFERENCE:
            if (s0 >= 8u) return false;
            ti.op = TINY_MOV;
            ti.use_mask = 1u;
            dst_const = r_const[s0];
            dst_cval = r_cval[s0];
            dst_cvalid = r_cvalid[s0];
            dst_sf64 = r_sf64[s0];
            dst_col = r_col[s0];
            break;
        case TENZZA_EOP_ADD:
        case TENZZA_EOP_SUBTRACT:
        case TENZZA_EOP_MULTIPLY:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.use_mask = 3u;
            if (tenzza::expr::IsSignedIntDType(dt)) {
                ti.op = (ins.opcode == TENZZA_EOP_ADD)
                            ? TINY_ADD_S
                            : ((ins.opcode == TENZZA_EOP_SUBTRACT) ? TINY_SUB_S : TINY_MUL_S);
                ti.aux = (dt == TENZZA_DTYPE_I64)
                             ? 0u
                             : ((dt == TENZZA_DTYPE_I32) ? 1u
                                                         : ((dt == TENZZA_DTYPE_I16) ? 2u : 3u));
            } else if (tenzza::expr::IsUnsignedIntDType(dt)) {
                ti.op = (ins.opcode == TENZZA_EOP_ADD)
                            ? TINY_ADD_U
                            : ((ins.opcode == TENZZA_EOP_SUBTRACT) ? TINY_SUB_U : TINY_MUL_U);
                ti.aux = (dt == TENZZA_DTYPE_U64)
                             ? 0u
                             : ((dt == TENZZA_DTYPE_U32) ? 1u
                                                         : ((dt == TENZZA_DTYPE_U16) ? 2u : 3u));
            } else if (dt == TENZZA_DTYPE_F64) {
                ti.op = TINY_F64_ARITH;
                ti.aux = (ins.opcode == TENZZA_EOP_ADD)
                             ? 0u
                             : ((ins.opcode == TENZZA_EOP_SUBTRACT) ? 1u : 2u);
                if (r_sf64[s0] == 1u && r_sf64[s1] == 1u) dst_sf64 = 2u;
            } else {
                return false;
            }
            break;
        case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY: {
            if (s0 >= 8u || s1 >= 8u) return false;
            const uint32_t w = tenzza::expr::ResolveDecimalWidth(
                ins.aux_u8, ins.imm_i64, (dt == TENZZA_DTYPE_I32) ? 9u : 18u);
            if (w == 0u || w > 18u) return false;
            uint64_t ma = tenzza::runtime::semantics::Pow10U64(w) - 1ULL;
            if (dt == TENZZA_DTYPE_I32 && ma > static_cast<uint64_t>(INT32_MAX)) {
                ma = static_cast<uint64_t>(INT32_MAX);
            }
            ti.op = (ins.opcode == TENZZA_EOP_DECIMAL_ADD)
                        ? TINY_ADD_S
                        : ((ins.opcode == TENZZA_EOP_DECIMAL_SUBTRACT) ? TINY_SUB_S : TINY_MUL_S);
            ti.aux = 4u;
            ti.imm = ma;
            ti.use_mask = 3u;
            break;
        }
        case TENZZA_EOP_DECIMAL_DIV: {
            if (s0 >= 8u || s1 >= 8u || !r_const[s1] || !r_cvalid[s1]) return false;
            if (dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_I64) return false;
            if (ins.imm_i64 < 0LL || ins.imm_i64 > 18LL) return false;
            const int64_t d = static_cast<int64_t>(r_cval[s1]);
            if (d == 0LL || d == INT64_MIN) return false;
            const uint32_t def_w = (dt == TENZZA_DTYPE_I32) ? 9u : 18u;
            const uint32_t w = (ins.aux_u8 != 0u && ins.aux_u8 <= def_w)
                                   ? static_cast<uint32_t>(ins.aux_u8)
                                   : def_w;
            uint64_t ma = tenzza::runtime::semantics::Pow10U64(w) - 1ULL;
            if (dt == TENZZA_DTYPE_I32 && ma > static_cast<uint64_t>(INT32_MAX)) {
                ma = static_cast<uint64_t>(INT32_MAX);
            }
            uint8_t didx = 0u;
            if (!add_div(TinyMakeMagicSigned64(d), didx)) return false;
            ti.op = TINY_DEC64_DIV_K;
            ti.aux = static_cast<uint8_t>(ins.imm_i64);
            ti.s1 = didx;
            ti.imm = ma;
            ti.use_mask = 1u;
            break;
        }
        case TENZZA_EOP_DIVIDE: {
            if (s0 >= 8u || s1 >= 8u || dt != TENZZA_DTYPE_F64 || s0_dt != TENZZA_DTYPE_F64 ||
                s1_dt != TENZZA_DTYPE_F64) {
                return false;
            }
            if (r_const[s1] && r_cvalid[s1] && r_sf64[s0] != 0u) {
                const double b = tenzza::runtime::semantics::BitsToDouble(r_cval[s1]);
                if (TinyIsExactF64DivConst(b)) {
                    if (r_const[s0] && r_cvalid[s0]) {
                        const double q = tenzza::runtime::semantics::CanonicalizeF64(
                            tenzza::runtime::semantics::BitsToDouble(r_cval[s0]) / b);
                        dst_const = true;
                        dst_cvalid = true;
                        dst_cval = tenzza::runtime::semantics::DoubleToBits(q);
                        ti.op = TINY_CONST;
                        ti.imm = dst_cval;
                        ti.aux = 1u;
                        ti.use_mask = 0u;
                        break;
                    }
                    TinyMagicDiv64 fd{};
                    fd.d = r_cval[s1];
                    uint8_t didx = 0u;
                    if (add_div(fd, didx)) {
                        ti.op = TINY_F64_DIV_K;
                        ti.aux = didx;
                        ti.imm = tenzza::runtime::semantics::DoubleToBits(1.0 / b);
                        ti.use_mask = 3u;
                        break;
                    }
                }
            }
            ti.op = TINY_F64_ARITH;
            ti.aux = 3u;
            ti.use_mask = 3u;
            break;
        }
        case TENZZA_EOP_INT_DIV:
        case TENZZA_EOP_MOD: {
            if (s0 >= 8u || s1 >= 8u || !r_const[s1] || !r_cvalid[s1]) return false;
            const bool ok_u =
                (dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32);
            if (!tenzza::expr::IsSignedIntDType(dt) && !ok_u) return false;
            const int64_t d = static_cast<int64_t>(r_cval[s1]);
            if (d == 0LL || d == INT64_MIN) return false;
            if (ok_u && d < 0LL) return false;
            uint8_t didx = 0u;
            if (!add_div(TinyMakeMagicSigned64(d), didx)) return false;
            ti.op = (ins.opcode == TENZZA_EOP_INT_DIV) ? TINY_SDIV_K : TINY_SMOD_K;
            ti.aux = didx;
            ti.imm = tenzza::expr::IsSignedIntDType(dt)
                         ? static_cast<uint64_t>(tenzza::expr::SignedMinFor(dt))
                         : 0ULL;
            ti.use_mask = 3u;
            break;
        }
        case TENZZA_EOP_EQUAL:
        case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL:
        case TENZZA_EOP_GREATER_THAN:
        case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = tenzza::expr::IsSignedIntDType(s0_dt)
                        ? static_cast<uint8_t>(TINY_CMP_S)
                        : ((tenzza::expr::IsUnsignedIntDType(s0_dt) || s0_dt == TENZZA_DTYPE_BOOL)
                               ? static_cast<uint8_t>(TINY_CMP_U)
                               : ((s0_dt == TENZZA_DTYPE_F32)
                                      ? static_cast<uint8_t>(TINY_CMP_F32)
                                      : ((s0_dt == TENZZA_DTYPE_F64)
                                             ? static_cast<uint8_t>(TINY_CMP_F64)
                                             : static_cast<uint8_t>(0xFFu))));
            if (ti.op == 0xFFu) return false;
            ti.aux = static_cast<uint8_t>(ins.opcode - TENZZA_EOP_EQUAL);
            ti.use_mask = 3u;
            break;
        case TENZZA_EOP_IS_DISTINCT_FROM:
        case TENZZA_EOP_IS_NOT_DISTINCT_FROM: {
            if (s0 >= 8u || s1 >= 8u || s0_dt > TENZZA_DTYPE_BOOL) return false;
            const uint8_t cls = (s0_dt == TENZZA_DTYPE_F64)
                                    ? 2u
                                    : ((s0_dt == TENZZA_DTYPE_F32) ? 1u : 0u);
            const uint8_t neg = (ins.opcode == TENZZA_EOP_IS_NOT_DISTINCT_FROM) ? 1u : 0u;
            ti.op = TINY_IS_DISTINCT;
            ti.aux = static_cast<uint8_t>((cls << 1u) | neg);
            ti.use_mask = 3u;
            break;
        }
        case TENZZA_EOP_AND:
        case TENZZA_EOP_OR:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = (ins.opcode == TENZZA_EOP_AND) ? TINY_AND : TINY_OR;
            ti.use_mask = 3u;
            break;
        case TENZZA_EOP_NOT:
            if (s0 >= 8u) return false;
            ti.op = TINY_NOT;
            ti.use_mask = 1u;
            break;
        case TENZZA_EOP_IS_NULL:
        case TENZZA_EOP_IS_NOT_NULL:
        case TENZZA_EOP_IS_TRUE:
        case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE:
        case TENZZA_EOP_IS_NOT_FALSE:
            if (s0 >= 8u) return false;
            ti.op = TINY_NULL_TEST;
            ti.use_mask = 1u;
            ti.aux = (ins.opcode == TENZZA_EOP_IS_NULL)
                         ? 0u
                         : ((ins.opcode == TENZZA_EOP_IS_NOT_NULL)
                                ? 1u
                                : static_cast<uint8_t>(2u + (ins.opcode - TENZZA_EOP_IS_TRUE)));
            break;
        case TENZZA_EOP_CASE_WHEN:
            if (s0 >= 8u || s1 >= 8u || s2 >= 8u) return false;
            ti.op = TINY_CASE;
            ti.use_mask = 0x80u;
            if (r_sf64[s1] != 0u && r_sf64[s2] != 0u) dst_sf64 = std::max(r_sf64[s1], r_sf64[s2]);
            break;
        case TENZZA_EOP_COALESCE:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = TINY_COALESCE;
            ti.use_mask = 0x80u;
            if (r_sf64[s0] != 0u && r_sf64[s1] != 0u) dst_sf64 = std::max(r_sf64[s0], r_sf64[s1]);
            break;
        case TENZZA_EOP_NULLIF:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = TINY_NULLIF;
            ti.aux = (dt == TENZZA_DTYPE_F64) ? 2u : ((dt == TENZZA_DTYPE_F32) ? 1u : 0u);
            ti.use_mask = 3u;
            dst_sf64 = r_sf64[s0];
            break;
        case TENZZA_EOP_GREATEST:
        case TENZZA_EOP_LEAST: {
            if (s0 >= 8u || s1 >= 8u) return false;
            const uint8_t cls = tenzza::expr::IsSignedIntDType(dt)
                                    ? 0u
                                    : ((tenzza::expr::IsUnsignedIntDType(dt) ||
                                        dt == TENZZA_DTYPE_BOOL)
                                           ? 1u
                                           : ((dt == TENZZA_DTYPE_F64) ? 2u : 3u));
            const uint8_t is_l = (ins.opcode == TENZZA_EOP_LEAST) ? 1u : 0u;
            ti.op = TINY_MINMAX;
            ti.aux = static_cast<uint8_t>((cls << 1u) | is_l);
            ti.use_mask = 3u;
            if (r_sf64[s0] != 0u && r_sf64[s1] != 0u) dst_sf64 = std::max(r_sf64[s0], r_sf64[s1]);
            break;
        }
        case TENZZA_EOP_BIT_AND:
        case TENZZA_EOP_BIT_OR:
        case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_SHL:
        case TENZZA_EOP_BIT_SHR:
            if (s0 >= 8u || s1 >= 8u || !tenzza::expr::IsIntegerDType(dt)) return false;
            ti.op = TINY_BITWISE;
            ti.aux = ins.opcode;
            ti.s2 = dt;
            ti.use_mask = 3u;
            break;
        case TENZZA_EOP_BIT_NOT:
            if (s0 >= 8u || !tenzza::expr::IsIntegerDType(dt)) return false;
            ti.op = TINY_BITWISE;
            ti.aux = TENZZA_EOP_BIT_NOT;
            ti.s2 = dt;
            ti.use_mask = 1u;
            break;
        case TENZZA_EOP_FLOOR:
        case TENZZA_EOP_CEIL:
        case TENZZA_EOP_TRUNC:
            if (s0 >= 8u || dt != TENZZA_DTYPE_F64) return false;
            ti.op = TINY_F64_ROUND;
            ti.aux = (ins.opcode == TENZZA_EOP_FLOOR)
                         ? 0u
                         : ((ins.opcode == TENZZA_EOP_CEIL) ? 1u : 2u);
            ti.use_mask = 1u;
            dst_sf64 = r_sf64[s0];
            break;
        case TENZZA_EOP_ROUND:
            if (s0 >= 8u || dt != TENZZA_DTYPE_F64 ||
                ins.src1_reg != tenzza::expr::kExprUnusedReg || ins.imm_i64 != 0LL) {
                return false;
            }
            ti.op = TINY_F64_ROUND;
            ti.aux = 3u;
            ti.use_mask = 1u;
            dst_sf64 = r_sf64[s0];
            break;
        case TENZZA_EOP_SIGN:
            if (s0 >= 8u) return false;
            ti.op = TINY_UNARY_S;
            ti.use_mask = 1u;
            if (tenzza::expr::IsSignedIntDType(s0_dt)) ti.aux = 4u;
            else if (s0_dt == TENZZA_DTYPE_F64) ti.aux = 5u;
            else return false;
            break;
        case TENZZA_EOP_EPOCH_MS:
            if (s0 >= 8u || dt != TENZZA_DTYPE_I64 ||
                (s0_dt != TENZZA_DTYPE_I32 && s0_dt != TENZZA_DTYPE_I64)) {
                return false;
            }
            ti.op = TINY_EPOCH_MS;
            ti.s1 = s0_dt;
            ti.use_mask = 1u;
            break;
        case TENZZA_EOP_NEG:
        case TENZZA_EOP_ABS:
            if (s0 >= 8u) return false;
            ti.op = TINY_UNARY_S;
            ti.use_mask = 1u;
            if (tenzza::expr::IsSignedIntDType(dt)) {
                ti.aux = (ins.opcode == TENZZA_EOP_NEG) ? 0u : 1u;
                ti.imm = static_cast<uint64_t>(tenzza::expr::SignedMinFor(dt));
            } else if (dt == TENZZA_DTYPE_F64) {
                ti.aux = (ins.opcode == TENZZA_EOP_NEG) ? 2u : 3u;
                dst_sf64 = r_sf64[s0];
            } else {
                return false;
            }
            break;
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST: {
            if (s0 >= 8u) return false;
            const bool is_try = (ins.opcode == TENZZA_EOP_TRY_CAST);
            if (is_try && ins.aux_u8 != 0u) return false;
            ti.use_mask = 1u;
            if ((ins.flags & tenzza::expr::cast::kLogicalCast) != 0u) {
                const auto sp = tenzza::expr::cast::Decode(ins.imm_u64);
                if (sp.src >= tenzza::expr::cast::DATE || sp.dst >= tenzza::expr::cast::DATE) {
                    return false;
                }
                if (sp.src == tenzza::expr::cast::DECIMAL && dt == TENZZA_DTYPE_F64 &&
                    sp.src_scale <= 18u) {
                    const int64_t div_i =
                        static_cast<int64_t>(tenzza::runtime::semantics::Pow10U64(sp.src_scale));
                    dst_sf64 = 1u;
                    if (r_const[s0] && r_cvalid[s0]) {
                        const int64_t v = static_cast<int64_t>(r_cval[s0]);
                        const double dv =
                            (sp.src_scale == 0u)
                                ? static_cast<double>(v)
                                : (static_cast<double>(v / div_i) +
                                   static_cast<double>(v % div_i) / static_cast<double>(div_i));
                        dst_const = true;
                        dst_cvalid = true;
                        dst_cval = tenzza::runtime::semantics::DoubleToBits(dv);
                        ti.op = TINY_CONST;
                        ti.imm = dst_cval;
                        ti.aux = 1u;
                        ti.use_mask = 0u;
                    } else {
                        uint8_t didx = 0u;
                        if (sp.src_scale > 0u && !add_div(TinyMakeMagicSigned64(div_i), didx)) {
                            return false;
                        }
                        ti.op = TINY_CAST_DEC_F64;
                        ti.s1 = sp.src_scale > 0u ? 1u : 0u;
                        ti.aux = didx;
                        ti.imm = tenzza::runtime::semantics::DoubleToBits(
                            1.0 / static_cast<double>(div_i));
                    }
                } else if (sp.dst == tenzza::expr::cast::DECIMAL &&
                           !tenzza::expr::IsFloatDType(s0_dt) && s0_dt != TENZZA_DTYPE_BOOL &&
                           sp.src_scale <= sp.dst_scale && sp.dst_width >= 1u &&
                           sp.dst_width <= 18u) {
                    const uint32_t diff = static_cast<uint32_t>(sp.dst_scale - sp.src_scale);
                    const uint64_t scale_m =
                        (diff > 18u) ? 0ULL : tenzza::runtime::semantics::Pow10U64(diff);
                    const int64_t lim_i =
                        static_cast<int64_t>(tenzza::runtime::semantics::Pow10U64(sp.dst_width));
                    bool folded = false;
                    if (r_const[s0] && r_cvalid[s0]) {
                        const bool is_u = tenzza::expr::IsUnsignedIntDType(s0_dt);
                        bool ok = (!is_u || r_cval[s0] <= static_cast<uint64_t>(INT64_MAX));
                        int64_t sc = static_cast<int64_t>(r_cval[s0]);
                        if (ok && scale_m != 1ULL) {
                            if (scale_m == 0ULL) {
                                ok = (sc == 0LL);
                                sc = 0LL;
                            } else {
                                ok = tenzza::runtime::semantics::CheckedMulI64(
                                    sc, static_cast<int64_t>(scale_m), sc);
                            }
                        }
                        if (ok && sc > -lim_i && sc < lim_i) {
                            dst_const = true;
                            dst_cvalid = true;
                            dst_cval = static_cast<uint64_t>(sc);
                            ti.op = TINY_CONST;
                            ti.imm = dst_cval;
                            ti.aux = 1u;
                            ti.use_mask = 0u;
                            folded = true;
                        }
                    }
                    if (!folded) {
                        TinyMagicDiv64 lim{};
                        lim.d = static_cast<uint64_t>(lim_i);
                        uint8_t didx = 0u;
                        if (!add_div(lim, didx)) return false;
                        ti.op = TINY_CAST_INT_DEC;
                        ti.s1 = tenzza::expr::IsUnsignedIntDType(s0_dt) ? 1u : 0u;
                        ti.s2 = is_try ? 1u : 0u;
                        ti.aux = didx;
                        ti.imm = scale_m;
                    }
                } else if (sp.src == tenzza::expr::cast::DECIMAL &&
                           sp.dst == tenzza::expr::cast::NUMBER && dt == TENZZA_DTYPE_I64 &&
                           sp.src_scale == 0u) {
                    ti.op = TINY_MOV;
                    dst_const = r_const[s0];
                    dst_cval = r_cval[s0];
                    dst_cvalid = r_cvalid[s0];
                } else {
                    return false;
                }
            } else {
                if (TinyIsLosslessIntWiden(s0_dt, dt)) {
                    ti.op = TINY_MOV;
                    dst_const = r_const[s0];
                    dst_cval = r_cval[s0];
                    dst_cvalid = r_cvalid[s0];
                } else if (!is_try && dt == TENZZA_DTYPE_F64 && s0_dt <= TENZZA_DTYPE_BOOL) {
                    dst_sf64 = (s0_dt != TENZZA_DTYPE_F64) ? 1u : r_sf64[s0];
                    ti.op = TINY_CAST_TO_F64;
                    ti.aux = tenzza::expr::IsSignedIntDType(s0_dt)
                                 ? 0u
                                 : ((s0_dt == TENZZA_DTYPE_F32)
                                        ? 2u
                                        : ((s0_dt == TENZZA_DTYPE_F64) ? 3u : 1u));
                    if (r_const[s0] && r_cvalid[s0]) {
                        const uint64_t raw = r_cval[s0];
                        const double dv =
                            (ti.aux == 0u)
                                ? static_cast<double>(static_cast<int64_t>(raw))
                                : ((ti.aux == 2u)
                                       ? static_cast<double>(
                                             tenzza::runtime::semantics::BitsToFloat(
                                                 static_cast<uint32_t>(raw)))
                                       : ((ti.aux == 3u)
                                              ? tenzza::runtime::semantics::BitsToDouble(raw)
                                              : static_cast<double>(raw)));
                        dst_const = true;
                        dst_cvalid = true;
                        dst_cval = tenzza::runtime::semantics::DoubleToBits(dv);
                        ti.op = TINY_CONST;
                        ti.imm = dst_cval;
                        ti.aux = 1u;
                        ti.use_mask = 0u;
                    }
                } else if (tenzza::expr::IsIntegerDType(s0_dt) &&
                           tenzza::expr::IsIntegerDType(dt)) {
                    ti.op = TINY_CAST_INT_CHK;
                    ti.s1 = tenzza::expr::IsSignedIntDType(s0_dt) ? 1u : 0u;
                    ti.s2 = is_try ? 1u : 0u;
                    ti.aux = dt;
                } else if (s0_dt == TENZZA_DTYPE_F64 && tenzza::expr::IsSignedIntDType(dt)) {
                    ti.op = TINY_CAST_INT_CHK;
                    ti.s1 = 0u;
                    ti.s2 = is_try ? 1u : 0u;
                    ti.aux = static_cast<uint8_t>(16u + dt);
                } else {
                    return false;
                }
            }
            break;
        }
        default:
            if (tenzza::expr::IsTemporalOpcode(ins.opcode)) {
                if (s0 >= 8u) return false;
                ti.op = TINY_TEMPORAL;
                ti.aux = ins.opcode;
                ti.s1 = s0_dt;
                ti.s2 = dt;
                ti.use_mask = 1u;
                break;
            }
            return false;
        }
        out.instrs[pc] = ti;
        r_const[dst] = dst_const;
        r_cval[dst] = dst_cval;
        r_cvalid[dst] = dst_cvalid;
        r_sf64[dst] = dst_sf64;
        r_col[dst] = dst_col;
    }
    out.num_instrs = p.num_instructions;
    out.output_reg = p.output_reg;
    out.output_dtype = p.output_dtype;
    out.active = 1u;
    return true;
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
    TinyAluA0Plan &plan_out) {
    plan_out = TinyAluA0Plan{};
    if (plan->num_aggs == 0u || plan->num_aggs > kTinyMaxAggs) return false;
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

        TinyAggColMeta &m = plan_out.aggs[a];
        m = TinyAggColMeta{};
        m.agg_op = static_cast<uint8_t>(as.agg_op);
        m.has_filter = ad.has_filter;
        m.filter_bits = ad.filter_bits;
        m.col_tag = 0xFFu;
        m.comp_idx = 0xFFu;

        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;

        if (aprogs[a] != nullptr) {
            if (!TryCompileTinyAluProgFromViews(aprogs[a], acols[a], anum_cols[a], rows, device_id,
                                                local_pins, comp_tbl, plan_out.agg_progs[a])) {
                return false;
            }
            const int32_t out_dt = static_cast<int32_t>(aprogs[a]->output_dtype);
            ad.val_col.dtype = out_dt;
            m.dtype = static_cast<uint8_t>(out_dt);
            m.is_inline_expr = 1u;
            plan_out.inline_agg_mask |= (1u << a);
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

    plan_out.num_aggs = plan->num_aggs;
    plan_out.num_comp_cols = comp_tbl.num_cols;
    plan_out.has_compressed = comp_tbl.has_comp ? 1u : 0u;
    for (uint8_t c = 0u; c < comp_tbl.num_cols; ++c) plan_out.comp_cols[c] = comp_tbl.cols[c];
    if (plan_out.has_filter == 0u && plan_out.inline_agg_mask == 0u) return false;

    for (auto &p_ref : local_pins) ctx.pinned_store_refs.push_back(std::move(p_ref));
    ctx.has_inline_filter = (plan_out.has_filter != 0u);
    ctx.has_inline_agg_expr = (plan_out.inline_agg_mask != 0u);
    ctx.inline_exprs.inline_agg_mask = plan_out.inline_agg_mask;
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
                !IsFixed64EncodableDType(static_cast<int32_t>(h_plan.key_prog.output_dtype))) {
                return false;
            }
            h_plan.has_key_expr = 1u;
            allow_null_key = true;
            ctx.keys.cols[0].dtype = static_cast<int32_t>(h_plan.key_prog.output_dtype);
        } else {
            if (plan->keys[0].col_idx >= input_table->num_cols) return false;
            const TenzzaColumnView &cv0 = input_table->cols[plan->keys[0].col_idx];
            if (!IsFixed64EncodableDType(cv0.dtype)) return false;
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
        if (kprogs[1] != nullptr) return false;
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
        if (kprogs[0] != nullptr) {
            if (!TryCompileTinyAluProgFromViews(kprogs[0], kcols[0], knum_cols[0], rows, device_id,
                                                local_pins, comp_tbl, h_plan.key_prog) ||
                !tenzza::expr::IsIntegerDType(h_plan.key_prog.output_dtype)) {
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
        h_plan.key1_dtype = static_cast<uint8_t>(cv1.dtype);
        h_plan.is_pair32 = 1u;
        ctx.keys.cols[1].dtype = cv1.dtype;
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
    for (uint8_t c = 0u; c < comp_tbl.num_cols; ++c) h_plan.comp_cols[c] = comp_tbl.cols[c];
    if (h_plan.has_filter == 0u && h_plan.has_key_expr == 0u && h_plan.inline_agg_mask == 0u) {
        return false;
    }

    for (auto &p_ref : local_pins) ctx.pinned_store_refs.push_back(std::move(p_ref));
    ctx.has_inline_filter = (h_plan.has_filter != 0u);
    ctx.has_inline_key_expr = (h_plan.has_key_expr != 0u);
    ctx.has_inline_agg_expr = (h_plan.inline_agg_mask != 0u);
    if (h_plan.has_key_expr != 0u) ctx.inline_exprs.inline_key_mask = 1u;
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
    return (plan_out.has_filter != 0u) || (plan_out.inline_agg_mask != 0u);
}

bool TryBuildTinyAluA4Plan(const GaggResolvedContext &ctx, const std::vector<InlineStageItem> &items,
                           TinyAluA4Plan &h_plan) {
    h_plan = TinyAluA4Plan{};
    h_plan.key0_comp_idx = 0xFFu;
    h_plan.key1_comp_idx = 0xFFu;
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
                !IsFixed64EncodableDType(static_cast<int32_t>(h_plan.key_prog.output_dtype))) return false;
            h_plan.has_key_expr = 1u; allow_null_key = true;
        } else {
            const GaggDeviceCol &c0 = ctx.keys.cols[0];
            if (c0.is_flex_varchar != 0u || !IsFixed64EncodableDType(c0.dtype)) return false;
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
    return (h_plan.has_filter != 0u) || (h_plan.has_key_expr != 0u) || (h_plan.inline_agg_mask != 0u);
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
        // Fast Zero-Unpack Direct TinyAlu A0 path (handles wide tables & direct FIXED_COMP).
        if (!any_distinct && !any_varchar_mm_agg && !any_val_transform && !any_var &&
            plan->num_aggs <= kTinyMaxAggs && (fprog != nullptr || any_agg_expr)) {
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
            TinyAluA0Plan direct_tiny{};
            if (TryBuildTinyAluA0PlanDirect(input_table, plan, fprog, fcols, fnum_cols, aprogs,
                                            acols, anum_cols, device_id, direct_ctx, direct_tiny)) {
                const int32_t drc = RunA0UngroupedFused(direct_ctx, result_inout, device_id,
                                                        tracker, 0u, &direct_tiny);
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
                uint8_t max_fast_mode = 1u;
                if (f1_ctx.has_inline_filter) {
                    const uint8_t fm = fprog ? ClassifyFastInlineProgram(*fprog) : 0u;
                    if (fm == 0u) max_fast_mode = 0u;
                    else if (fm > max_fast_mode) max_fast_mode = fm;
                }
                for (uint32_t a = 0u; a < plan->num_aggs && max_fast_mode != 0u; ++a) {
                    if ((f1_ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u) {
                        const uint8_t am = aprogs[a] ? ClassifyFastInlineProgram(*aprogs[a]) : 0u;
                        if (am == 0u) max_fast_mode = 0u;
                        else if (am > max_fast_mode) max_fast_mode = am;
                    }
                }
                TinyAluA0Plan tiny_a0{};
                const bool has_tiny_a0 = TryBuildTinyAluA0Plan(f1_ctx, stage_items, tiny_a0);
                const int32_t a0rc = RunA0UngroupedFused(
                    f1_ctx, result_inout, device_id, tracker, max_fast_mode,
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
        variant_f2_ok && plan->num_keys >= 1u && plan->num_keys <= 2u &&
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

    const bool can_f2 = variant_f2_ok && all_keys_f2_ok &&
                        plan->num_aggs <= kFusedMultiAggMaxAggrs && !any_var && !any_agg_filter &&
                        !any_varchar_mm_agg && !any_rowid_mm_agg && !any_flex_count_agg &&
                        !any_inline_distinct && !any_val_transform &&
                        (fprog == nullptr || fprog_inline) &&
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
            uint8_t max_fast_mode = 1u;
            if (f2_ctx.has_inline_filter) {
                const uint8_t fm = fprog ? ClassifyFastInlineProgram(*fprog) : 0u;
                if (fm == 0u) max_fast_mode = 0u;
                else if (fm > max_fast_mode) max_fast_mode = fm;
            }
            for (uint32_t k = 0u; k < plan->num_keys && max_fast_mode != 0u; ++k) {
                if ((f2_ctx.inline_exprs.inline_key_mask & (1u << k)) != 0u) {
                    const uint8_t km = kprogs[k] ? ClassifyFastInlineProgram(*kprogs[k]) : 0u;
                    if (km == 0u) max_fast_mode = 0u;
                    else if (km > max_fast_mode) max_fast_mode = km;
                }
            }
            for (uint32_t a = 0u; a < plan->num_aggs && max_fast_mode != 0u; ++a) {
                if ((f2_ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u) {
                    const uint8_t am = aprogs[a] ? ClassifyFastInlineProgram(*aprogs[a]) : 0u;
                    if (am == 0u) max_fast_mode = 0u;
                    else if (am > max_fast_mode) max_fast_mode = am;
                }
            }
            TinyAluA4Plan tiny_a4{};
            const bool has_tiny_a4 = TryBuildTinyAluA4Plan(f2_ctx, stage_items, tiny_a4);
            if (has_tiny_a4 || max_fast_mode != 0u) {
                const int32_t fast16_rc = TryRunA4Inline64MultiAggFusedFast16(
                    f2_ctx, plan, result_inout, device_id, tracker, max_fast_mode,
                    has_tiny_a4 ? &tiny_a4 : nullptr);
                if (fast16_rc != TENZZA_AGG_ERR_UNSUPPORTED) {
                    result_inout->peak_scratch_bytes = tracker.peak_bytes;
                    return fast16_rc;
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
                            1024u, std::max<uint32_t>(1u, GridBlocksFor(nwords)));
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
        // Fast Zero-Unpack TinyAlu filter-to-bitmask path (reads FIXED_COMP directly).
        {
            TinyCompColTable fcomp_tbl{};
            TinyFilterDevPlan h_fplan{};
            std::vector<std::shared_ptr<void>> fpins;
            if (TryCompileTinyAluProgFromViews(fprog, fcols, fnum_cols, rows, device_id, fpins,
                                               fcomp_tbl, h_fplan.prog)) {
                h_fplan.num_comp_cols = fcomp_tbl.num_cols;
                h_fplan.has_compressed = fcomp_tbl.has_comp ? 1u : 0u;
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
                    std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(rows)));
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
                    std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(rows)));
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
                std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(nwords)));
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
