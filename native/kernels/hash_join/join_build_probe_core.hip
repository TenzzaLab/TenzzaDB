// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch Core GPU Hash Join Engine (J1 SMEM Broadcast, J2 Lock-Free Chained Probe,
// J3 Streaming Radix-Partitioned) and Multi-Way Chained Star/Snowflake Pipeline (1..8 builds)
// with optional zero-materialization Probe->Expr->Agg sink.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "kernels/hash_join/join_core_common.hpp"

namespace tqex_hash_join_core {
namespace {

// ---------------------------------------------------------------------------
// 2. Heterogeneous Storage Resolution & Computed Key Evaluation
// ---------------------------------------------------------------------------

template <typename T, T kNullSentinel>
__global__ void PackValidNotEqKernel(const T *src, uint64_t rows, uint64_t *vb) {
    TQEX_HJ_GSTRIDE(w, BitWords(rows)) {
        uint64_t m = 0ULL;
        const uint64_t b = w << 6u, lim = (b + 64ULL < rows) ? (b + 64ULL) : rows;
        for (uint64_t r = b; r < lim; ++r) if (src[r] != kNullSentinel) m |= (1ULL << (r - b));
        vb[w] = m;
    }
}
__global__ void MaterializeFlexStrPass1Kernel(tqex_gpu_store_internal::FlexStrColDev flex,
                                              uint64_t rows, uint32_t *lens, uint64_t *vb, U64 *tot) {
    TQEX_HJ_GSTRIDE(w, BitWords(rows)) {
        uint64_t m = 0ULL; U64 wb = 0ULL;
        const uint64_t b = w << 6u, lim = (b + 64ULL < rows) ? (b + 64ULL) : rows;
        for (uint64_t r = b; r < lim; ++r) {
            const uint64_t *sym = nullptr; const uint8_t *sl = nullptr;
            const auto sp = tqex_gpu_store_internal::ReadFlexStrRowDev(flex, r, sym, sl);
            if (!sp.is_null) {
                m |= (1ULL << (r - b));
                const uint32_t dl = tqex_gpu_store_internal::VNativeRowDecodedLenDev(sp, sl);
                lens[r] = dl; wb += dl;
            } else { lens[r] = 0u; }
        }
        vb[w] = m;
        if (wb > 0ULL) atomicAdd(tot, wb);
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) lens[rows] = 0u;
}
__global__ void MaterializeFlexStrPass2Kernel(tqex_gpu_store_internal::FlexStrColDev flex,
                                              uint64_t rows, const uint32_t *offs, uint8_t *chars) {
    TQEX_HJ_GSTRIDE(r, rows) {
        const uint64_t *sym = nullptr; const uint8_t *sl = nullptr;
        const auto sp = tqex_gpu_store_internal::ReadFlexStrRowDev(flex, r, sym, sl);
        if (!sp.is_null && sp.len > 0u) {
            (void)tqex_gpu_store_internal::VNativeRowCopyBytesDev(sp, sym, sl, chars, offs[r]);
        }
    }
}

__global__ void ConvertFixedCompWidthKernel(const void *src, uint8_t src_width, int32_t dst_dtype,
                                            uint64_t rows, void *dst) {
    TQEX_HJ_GSTRIDE(r, rows) {
        int64_t sv = 0LL;
        if (src_width == 1u) sv = static_cast<int64_t>(static_cast<const int8_t *>(src)[r]);
        else if (src_width == 2u) sv = static_cast<int64_t>(static_cast<const int16_t *>(src)[r]);
        else if (src_width == 4u) sv = static_cast<int64_t>(static_cast<const int32_t *>(src)[r]);
        else sv = static_cast<const int64_t *>(src)[r];

        switch (dst_dtype) {
        case TQEX_TCR_BOOL: static_cast<uint8_t *>(dst)[r] = (sv != 0LL) ? 1u : 0u; break;
        case TQEX_TCR_I8:   static_cast<int8_t *>(dst)[r] = static_cast<int8_t>(sv); break;
        case TQEX_TCR_I16:  static_cast<int16_t *>(dst)[r] = static_cast<int16_t>(sv); break;
        case TQEX_TCR_I32:  static_cast<int32_t *>(dst)[r] = static_cast<int32_t>(sv); break;
        case TQEX_TCR_I64:  static_cast<int64_t *>(dst)[r] = sv; break;
        case TQEX_TCR_U8:   static_cast<uint8_t *>(dst)[r] = static_cast<uint8_t>(static_cast<uint64_t>(sv)); break;
        case TQEX_TCR_U16:  static_cast<uint16_t *>(dst)[r] = static_cast<uint16_t>(static_cast<uint64_t>(sv)); break;
        case TQEX_TCR_U32:  static_cast<uint32_t *>(dst)[r] = static_cast<uint32_t>(static_cast<uint64_t>(sv)); break;
        case TQEX_TCR_U64:  static_cast<uint64_t *>(dst)[r] = static_cast<uint64_t>(sv); break;
        default: break;
        }
    }
}

int32_t MaterializeColToFlat(const TqexTcrColumnView &src, uint64_t rows, OwnedTempPool &pool,
                             TqexTcrColumnView &out) {
    out = src;
    if (src.storage_kind == TQEX_TCR_STORAGE_FLAT) return TQEX_JOIN_OK;
    tqex_gpu_store::ColKey ck{src.ref_table_hash, src.ref_table_rows ? src.ref_table_rows : rows,
                              src.ref_col_idx, 0u};
    auto entry = tqex_gpu_store_internal::Store().Find(ck);
    TQEX_HJ_CHK(!entry, TQEX_JOIN_ERR_INVALID_ARG);
    pool.pins.push_back(entry);

    if (src.storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF) {
        TQEX_HJ_CHK(src.indexed_row_ids != nullptr, TQEX_JOIN_ERR_UNSUPPORTED);
        const size_t expected_w = FixedWidth(src.dtype);
        TQEX_HJ_CHK(expected_w == 0u || expected_w > 8u, TQEX_JOIN_ERR_UNSUPPORTED);
        auto ff = tqex_gpu_store_internal::ResolveFixedColView(ck, entry, nullptr);
        TQEX_HJ_CHK(!ff || ff->rows != rows, TQEX_JOIN_ERR_INVALID_ARG);
        TQEX_HJ_CHK(ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u,
                    TQEX_JOIN_ERR_INVALID_ARG);
        if (src.dtype == TQEX_TCR_F32 || src.dtype == TQEX_TCR_F64) {
            TQEX_HJ_CHK(static_cast<size_t>(ff->width) != expected_w, TQEX_JOIN_ERR_INVALID_ARG);
        }
        pool.pins.push_back(ff);
        out.storage_kind = TQEX_TCR_STORAGE_FLAT;
        out.row_count = rows;
        out.has_nulls = (ff->has_null || ff->d_valid != nullptr) ? 1u : 0u;
        out.valid_bits = nullptr;

        if (rows == 0ULL) {
            out.data = nullptr;
        } else if (static_cast<size_t>(ff->width) == expected_w) {
            TQEX_HJ_CHK(!ff->d_data, TQEX_JOIN_ERR_INVALID_ARG);
            out.data = ff->d_data;
        } else {
            TQEX_HJ_CHK(!ff->d_data, TQEX_JOIN_ERR_INVALID_ARG);
            size_t wide_bytes = 0u;
            TQEX_HJ_CHK(MulOvf(static_cast<size_t>(rows), expected_w, &wide_bytes),
                        TQEX_JOIN_ERR_INVALID_ARG);
            void *d_wide = pool.AllocBytes(wide_bytes);
            TQEX_HJ_CHK(!d_wide, TQEX_JOIN_ERR_DEVICE_ALLOC);
            pool.preparing = true;
            ConvertFixedCompWidthKernel<<<GridFor(rows), kBlockThreads>>>(
                ff->d_data, ff->width, src.dtype, rows, d_wide);
            TQEX_HJ_CHK(HipFail(hipGetLastError()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            out.data = d_wide;
        }

        if (ff->d_valid != nullptr && rows > 0ULL) {
            auto *vb = pool.Alloc<uint64_t>(BitWords(rows));
            TQEX_HJ_CHK(!vb, TQEX_JOIN_ERR_DEVICE_ALLOC);
            pool.preparing = true;
            PackValidNotEqKernel<uint8_t, 0u><<<GridFor(BitWords(rows)), kBlockThreads>>>(
                ff->d_valid, rows, vb);
            TQEX_HJ_CHK(HipFail(hipGetLastError()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            out.valid_bits = vb;
        }
        return TQEX_JOIN_OK;
    }
    TQEX_HJ_CHK(src.dtype != TQEX_TCR_VARCHAR, TQEX_JOIN_ERR_INVALID_ARG);
    const auto flex = tqex_gpu_store_internal::MakeFlexStrColDev(entry.get(), &src);
    TQEX_HJ_CHK(flex.kind == 0, TQEX_JOIN_ERR_UNSUPPORTED);
    if (rows == 0ULL) {
        out = {}; out.dtype = TQEX_TCR_VARCHAR; out.storage_kind = TQEX_TCR_STORAGE_FLAT;
        return TQEX_JOIN_OK;
    }
    auto *d_len = pool.Alloc<uint32_t>(rows + 1ULL), *d_off = pool.Alloc<uint32_t>(rows + 1ULL);
    auto *d_vb = pool.Alloc<uint64_t>(BitWords(rows));
    auto *d_tot = pool.Alloc<U64>(1u);
    TQEX_HJ_CHK(!d_len || !d_off || !d_vb || !d_tot, TQEX_JOIN_ERR_DEVICE_ALLOC);
    pool.preparing = true;
    TQEX_HJ_CHK(HipFail(hipMemsetAsync(d_tot, 0, sizeof(U64), nullptr)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    MaterializeFlexStrPass1Kernel<<<GridFor(BitWords(rows)), kBlockThreads>>>(flex, rows, d_len, d_vb, d_tot);
    U64 h_tot = 0ULL; size_t tb = 0u;
    TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpy(&h_tot, d_tot, sizeof(h_tot), hipMemcpyDeviceToHost)) ||
                HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, tb, d_len, d_off, static_cast<size_t>(rows) + 1u, nullptr)),
                TQEX_JOIN_ERR_KERNEL_LAUNCH);
    void *d_tmp = pool.AllocBytes(tb);
    uint8_t *d_ch = h_tot ? pool.Alloc<uint8_t>(h_tot) : nullptr;
    TQEX_HJ_CHK(!d_tmp || (h_tot && !d_ch), TQEX_JOIN_ERR_DEVICE_ALLOC);
    TQEX_HJ_CHK(HipFail(tqex_tcr_prim::ExclusiveSum(d_tmp, tb, d_len, d_off, static_cast<size_t>(rows) + 1u, nullptr)),
                TQEX_JOIN_ERR_KERNEL_LAUNCH);
    if (h_tot) MaterializeFlexStrPass2Kernel<<<GridFor(rows), kBlockThreads>>>(flex, rows, d_off, d_ch);
    TQEX_HJ_CHK(HipFail(hipGetLastError()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    out.storage_kind = TQEX_TCR_STORAGE_FLAT;
    out.data = d_ch; out.offsets = d_off; out.lengths = d_len; out.valid_bits = d_vb;
    out.row_count = rows; out.byte_count = h_tot; out.has_nulls = 1u;
    return TQEX_JOIN_OK;
}

int32_t BuildJoinKeyColumnDev(const TqexTcrColumnView &col, uint64_t rows, uint8_t is_ndf,
                              OwnedTempPool &pool, JoinKeyColumnDevice &out) {
    std::memset(&out, 0, sizeof(out));
    out.row_count = rows; out.dtype = col.dtype; out.is_not_distinct_from = is_ndf ? 1u : 0u;
    TQEX_HJ_CHK(col.dtype < TQEX_TCR_I8 || col.dtype > TQEX_TCR_I128 ||
                (rows > 0ULL && col.row_count != 0ULL && col.row_count != rows), TQEX_JOIN_ERR_INVALID_ARG);

    if (col.storage_kind == TQEX_TCR_STORAGE_FLAT) {
        if (rows > 0ULL) {
            TQEX_HJ_CHK((col.dtype == TQEX_TCR_VARCHAR && (!col.offsets || (col.byte_count > 0ULL && !col.data))) ||
                        (col.dtype != TQEX_TCR_VARCHAR && !col.data), TQEX_JOIN_ERR_INVALID_ARG);
        }
        out.data = col.data; out.valid_bits = col.valid_bits; out.has_nulls = col.valid_bits ? 1u : 0u;
        if (col.dtype == TQEX_TCR_VARCHAR) {
            out.str = {static_cast<const uint8_t *>(col.data), col.offsets, col.lengths, nullptr, nullptr, nullptr, 0u, {}};
        }
        return TQEX_JOIN_OK;
    }

    tqex_gpu_store::ColKey ck{col.ref_table_hash, col.ref_table_rows ? col.ref_table_rows : rows,
                              col.ref_col_idx, 0u};
    auto entry = tqex_gpu_store_internal::Store().Find(ck);
    TQEX_HJ_CHK(!entry, TQEX_JOIN_ERR_INVALID_ARG);
    pool.pins.push_back(entry);

    if (col.storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF &&
        col.dtype != TQEX_TCR_VARCHAR && col.dtype != TQEX_TCR_I128) {
        TQEX_HJ_CHK(col.indexed_row_ids != nullptr, TQEX_JOIN_ERR_UNSUPPORTED);
        const size_t expected_w = FixedWidth(col.dtype);
        TQEX_HJ_CHK(expected_w == 0u || expected_w > 8u, TQEX_JOIN_ERR_UNSUPPORTED);
        auto ff = tqex_gpu_store_internal::ResolveFixedColView(ck, entry, nullptr);
        TQEX_HJ_CHK(!ff || ff->rows != rows, TQEX_JOIN_ERR_INVALID_ARG);
        TQEX_HJ_CHK(ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u,
                    TQEX_JOIN_ERR_INVALID_ARG);
        if (col.dtype == TQEX_TCR_F32 || col.dtype == TQEX_TCR_F64) {
            TQEX_HJ_CHK(static_cast<size_t>(ff->width) != expected_w, TQEX_JOIN_ERR_INVALID_ARG);
        }
        TQEX_HJ_CHK(rows > 0ULL && !ff->d_data, TQEX_JOIN_ERR_INVALID_ARG);
        pool.pins.push_back(ff);
        out.data = ff->d_data;
        out.valid_u8 = (rows > 0ULL && ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        out.has_nulls = (out.valid_u8 != nullptr) ? 1u : 0u;
        out.valid_is_u8 = out.has_nulls;
        out.fixed_width = ff->width;
        return TQEX_JOIN_OK;
    }

    if (col.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF && col.dtype == TQEX_TCR_VARCHAR &&
        entry->layout == tqex_gpu_store::COL_VARCHAR_DICT && entry->vdict) {
        const auto &vd = *entry->vdict;
        TQEX_HJ_CHK(col.indexed_row_ids == nullptr && vd.total_rows != rows, TQEX_JOIN_ERR_INVALID_ARG);
        if (col.indexed_row_ids != nullptr || (rows > 0ULL && vd.null_rows > 0ULL)) {
            out.str.encoding_kind = 4u;
            out.str.flex = tqex_gpu_store_internal::MakeFlexStrColDev(entry.get(), &col);
            out.has_nulls = (vd.null_rows > 0ULL || col.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
        } else {
            out.str = {vd.d_dict_bytes, vd.d_dict_off, vd.d_dict_len, vd.d_row_codes, nullptr, nullptr, 1u, {}};
        }
        return TQEX_JOIN_OK;
    }

    if (col.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF && col.dtype == TQEX_TCR_VARCHAR &&
        entry->layout == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP && entry->vnative) {
        const auto &vn = *entry->vnative;
        TQEX_HJ_CHK(col.indexed_row_ids == nullptr && vn.total_rows != rows, TQEX_JOIN_ERR_INVALID_ARG);
        if (rows == 0ULL) {
            out.str.encoding_kind = 0u;
            return TQEX_JOIN_OK;
        }
        if (col.indexed_row_ids == nullptr && vn.num_segs == 1u) {
            const auto &seg = vn.h_segs[0];
            if (seg.encoding == tqex_gpu_store::TQEX_VNATIVE_SEG_FSST && seg.has_symtable &&
                seg.valid_kind != tqex_gpu_store::TQEX_VALID_ALL_NULL) {
                const size_t fb = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                out.str = {vn.d_bytes + seg.bytes_off, vn.d_fsst_coffs + seg.fsst_row_off,
                           vn.d_fsst_clens + seg.fsst_row_off, nullptr, vn.d_fsst_syms + fb,
                           vn.d_fsst_slens + fb, 2u, {}};
                if (seg.valid_kind == tqex_gpu_store::TQEX_VALID_BITMASK && vn.d_valid_bits) {
                    out.valid_bits = vn.d_valid_bits + (seg.valid_off >> 3u); out.has_nulls = 1u;
                }
                return TQEX_JOIN_OK;
            }
        }
        const auto flex = tqex_gpu_store_internal::MakeFlexStrColDev(entry.get(), &col);
        if (flex.kind != 0) {
            bool any_null = (vn.has_null != 0u || vn.null_rows > 0ULL || col.indexed_allow_null_sentinel != 0u);
            for (uint32_t s = 0u; !any_null && s < vn.num_segs; ++s) {
                if (vn.h_segs[s].valid_kind != tqex_gpu_store::TQEX_VALID_ALL_VALID) any_null = true;
            }
            out.str.encoding_kind = 4u;
            out.str.flex = flex;
            out.has_nulls = any_null ? 1u : 0u;
            return TQEX_JOIN_OK;
        }
    }

    TqexTcrColumnView flat{};
    const int32_t mrc = MaterializeColToFlat(col, rows, pool, flat);
    return (mrc != TQEX_JOIN_OK) ? mrc : BuildJoinKeyColumnDev(flat, rows, is_ndf, pool, out);
}

int32_t EvalComputedKeyExpr(const TqexTcrTableDesc &tbl, const TqexExprProgramDesc *prog,
                            int32_t dev, OwnedTempPool &pool, TqexTcrColumnView &out) {
    TQEX_HJ_CHK(!prog, TQEX_JOIN_ERR_INVALID_ARG);
    TQEX_HJ_CHK(prog->collation_is_non_binary != 0u, TQEX_JOIN_ERR_NON_BINARY_COLLATION);
    const uint64_t rows = tbl.row_count;
    std::memset(&out, 0, sizeof(out));
    out.dtype = static_cast<int32_t>(prog->output_dtype); out.storage_kind = TQEX_TCR_STORAGE_FLAT; out.row_count = rows;
    std::vector<TqexTcrColumnView> flat_in(tbl.num_cols);
    for (uint32_t i = 0u; i < tbl.num_cols; ++i) {
        const int32_t rc = MaterializeColToFlat(tbl.cols[i], rows, pool, flat_in[i]);
        if (rc != TQEX_JOIN_OK) return rc;
    }
    if (rows > 0ULL) {
        out.valid_bits = pool.Alloc<uint64_t>(BitWords(rows));
        if (prog->output_dtype == TQEX_TCR_VARCHAR) {
            size_t cap = static_cast<size_t>(prog->string_pool_bytes) * static_cast<size_t>(rows) + 4096u;
            for (const auto &c : flat_in) if (c.dtype == TQEX_TCR_VARCHAR) cap += c.byte_count;
            out.byte_count = std::min<size_t>(cap, 256ULL << 20);
            out.data = pool.AllocBytes(out.byte_count);
            out.offsets = pool.Alloc<uint32_t>(rows + 1ULL);
            out.lengths = pool.Alloc<uint32_t>(rows);
            TQEX_HJ_CHK(!out.data || !out.offsets || !out.lengths || !out.valid_bits, TQEX_JOIN_ERR_DEVICE_ALLOC);
        } else {
            const size_t w = FixedWidth(out.dtype);
            TQEX_HJ_CHK(w == 0u, TQEX_JOIN_ERR_UNSUPPORTED);
            out.data = pool.AllocBytes(static_cast<size_t>(rows) * w);
            TQEX_HJ_CHK(!out.data || !out.valid_bits, TQEX_JOIN_ERR_DEVICE_ALLOC);
        }
    }
    const bool micro = ((prog->flags & tqex_expr::kProgFlagUsesInt128) != 0u) ||
                       prog->output_dtype == TQEX_TCR_I128 || prog->max_live_regs > tqex_expr::kExprE3MaxRegs;
    const int32_t rc = micro ? tqex_expr_eval_microtile_v1(prog, flat_in.data(), tbl.num_cols, nullptr, 0u, &out, dev)
                             : tqex_expr_eval_vm_v1(prog, flat_in.data(), tbl.num_cols, nullptr, 0u, &out, dev);
    return (rc == TQEX_EXPR_OK) ? TQEX_JOIN_OK
         : (rc == TQEX_EXPR_OVERFLOW_OUT_OF_RANGE) ? TQEX_JOIN_ERR_EXPR_OVERFLOW
         : (rc == TQEX_EXPR_ERR_NON_BINARY_COLLATION) ? TQEX_JOIN_ERR_NON_BINARY_COLLATION
         : (rc == TQEX_EXPR_ERR_DEVICE_ALLOC) ? TQEX_JOIN_ERR_DEVICE_ALLOC
         : (rc == TQEX_EXPR_ERR_UNSUPPORTED) ? TQEX_JOIN_ERR_UNSUPPORTED : TQEX_JOIN_ERR_INVALID_ARG;
}

// ---------------------------------------------------------------------------
// 3. Multi-Table Inline Expression Evaluator (Residual & Zero-Mat Agg Exprs)
// ---------------------------------------------------------------------------

struct InlineExprBundle { TqexExprProgramDesc prog; tqex_expr::ExprProgramMeta meta; };

int32_t ValidateMultiTableExpr(const TqexExprProgramDesc *prog,
                               const std::vector<TqexTcrColumnView> &cols, int32_t exp_dt,
                               tqex_expr::ExprProgramMeta &meta) {
    TQEX_HJ_CHK(!prog, TQEX_JOIN_ERR_INVALID_ARG);
    TQEX_HJ_CHK(prog->collation_is_non_binary != 0u, TQEX_JOIN_ERR_NON_BINARY_COLLATION);
    TQEX_HJ_CHK(exp_dt >= 0 && static_cast<int32_t>(prog->output_dtype) != exp_dt, TQEX_JOIN_ERR_INVALID_ARG);
    if (prog->num_instructions == 0u || prog->num_instructions > TQEX_EXPR_MAX_INSTRUCTIONS) {
        return TQEX_JOIN_ERR_INVALID_ARG;
    }
    if ((prog->flags & tqex_expr::kProgFlagUsesInt128) != 0u ||
        prog->output_dtype == TQEX_TCR_I128 ||
        prog->max_live_regs > tqex_expr::kExprE3MaxRegs) {
        return TQEX_JOIN_ERR_UNSUPPORTED;
    }
    for (uint16_t pc = 0u; pc < prog->num_instructions; ++pc) {
        const uint8_t op = prog->instructions[pc].opcode;
        if (!IsSupportedMultiTableOpcode(op)) {
            return TQEX_JOIN_ERR_UNSUPPORTED;
        }
        if (prog->instructions[pc].result_type == TQEX_TCR_I128) {
            return TQEX_JOIN_ERR_UNSUPPORTED;
        }
    }
    // Validation metadata is indexed by instruction. The device program
    // retains the original indices into the multi-table column descriptor.
    TqexExprProgramDesc checked{};
    uint8_t original[TQEX_EXPR_MAX_INSTRUCTIONS];
    TQEX_HJ_CHK(!CompactJoinProgramInputs(*prog, cols.size(), checked, original), TQEX_JOIN_ERR_INVALID_ARG);
    std::vector<TqexTcrColumnView> din(checked.num_inputs);
    for (size_t i = 0u; i < din.size(); ++i) {
        din[i] = cols[original[i]]; din[i].row_count = 0ULL; din[i].storage_kind = TQEX_TCR_STORAGE_FLAT;
    }
    TqexTcrColumnView ddst{};
    ddst.dtype = static_cast<int32_t>(prog->output_dtype); ddst.storage_kind = TQEX_TCR_STORAGE_FLAT;
    uint64_t drows = 0ULL;
    const int32_t rc = tqex_expr::ValidateAndAnalyzeProgram(
        &checked, din.data(), static_cast<uint32_t>(din.size()), nullptr, 0u, &ddst,
        tqex_expr::kExprE3MaxRegs, false, meta, drows);
    if (rc == TQEX_EXPR_OK && meta.uses_string_preds != 0u) return TQEX_JOIN_ERR_UNSUPPORTED;
    return (rc == TQEX_EXPR_OK) ? TQEX_JOIN_OK
         : (rc == TQEX_EXPR_ERR_NON_BINARY_COLLATION) ? TQEX_JOIN_ERR_NON_BINARY_COLLATION
         : (rc == TQEX_EXPR_ERR_UNSUPPORTED || rc == TQEX_EXPR_ERR_PROGRAM_TOO_LARGE)
               ? TQEX_JOIN_ERR_UNSUPPORTED : TQEX_JOIN_ERR_INVALID_ARG;
}

__device__ inline void EvalExprBundle(const InlineExprBundle &eb, const MultiTableColDev *cols,
                                      const int32_t *rids, uint64_t &v, tqex_expr::ExprStrSlice &s,
                                      bool &ok, uint32_t *d_ovf) {
    bool ovf = false;
    EvalJoinExpr(eb.prog, eb.meta, cols, rids, v, s, ok, ovf);
    if (ovf) RecordDevOverflow(d_ovf);
}
__device__ inline int EvalResidual3Valued(const InlineExprBundle *re, const MultiTableColDev *cols,
                                          const int32_t *rids, uint32_t *d_ovf) {
    if (!re) return 1;
    uint64_t v = 0ULL; tqex_expr::ExprStrSlice s{}; bool ok = false;
    EvalExprBundle(*re, cols, rids, v, s, ok, d_ovf);
    return !ok ? -1 : (v != 0ULL ? 1 : 0);
}

// ---------------------------------------------------------------------------
// 4. Lock-Free JoinHashSlot16 Build, Finalize, & Bloom/ZoneMap Pre-Filter
// ---------------------------------------------------------------------------

struct JoinBloomDev {
    const uint32_t *d_words;
    uint64_t num_blocks, build_row_count;
    int64_t min_i64, max_i64;
    uint8_t enabled, has_zonemap, _pad[6];
};
inline JoinBloomDev MakeBloomDev(const TqexJoinBloomFilterHandle *bh) {
    JoinBloomDev b{};
    if (!bh) return b;
    b.d_words = static_cast<const uint32_t *>(bh->d_bloom_words);
    b.num_blocks = bh->num_blocks; b.build_row_count = bh->build_row_count;
    b.min_i64 = bh->min_i64; b.max_i64 = bh->max_i64;
    b.has_zonemap = bh->has_i64_zonemap ? 1u : 0u;
    b.enabled = ((b.d_words && b.num_blocks > 0ULL) || b.has_zonemap) ? 1u : 0u;
    return b;
}
__device__ inline bool BloomPass(const JoinBloomDev &bl, const JoinKeyColumnDevice *pkeys,
                                 uint32_t nk, uint64_t prow, uint64_t h) {
    if (!bl.enabled) return true;
    if (bl.has_zonemap && nk == 1u) {
        if (bl.build_row_count == 0ULL) return false;
        const auto &k0 = pkeys[0];
        if (KeyRowIsValid(k0, prow)) {
            const bool si = (k0.dtype == TQEX_TCR_I8 || k0.dtype == TQEX_TCR_I16 ||
                             k0.dtype == TQEX_TCR_I32 || k0.dtype == TQEX_TCR_I64);
            if (si) {
                const int64_t iv = LoadSignedI64(k0, prow);
                if (iv < bl.min_i64 || iv > bl.max_i64) return false;
            }
        }
    }
    return (!bl.d_words || bl.num_blocks == 0ULL) || BloomBlockTest(bl.d_words, bl.num_blocks, h);
}

__global__ void InitHashSlotsKernel(JoinHashSlot16 *sl, uint64_t cap) {
    TQEX_HJ_GSTRIDE(i, cap) { sl[i] = {0ULL, kEmptyRowId, 0u}; }
}
template <bool kDirect>
__global__ void BuildHTKernel(const JoinKeyColumnDevice *bkeys, uint32_t nk, uint32_t ndfm,
                              uint64_t brows, JoinHashSlot16 *sl, uint64_t mask,
                              uint32_t *dup_next, uint64_t *bhashes, uint32_t *b_has_null) {
    TQEX_HJ_GSTRIDE(b, brows) {
        bool nr = false;
        const uint64_t h = HashMultiKeyRow(bkeys, nk, ndfm, b, nr);
        if constexpr (kDirect) bhashes[b] = h;
        if (nr) { if (b_has_null) atomicOr(b_has_null, 1u); dup_next[b] = kNoNextDup; continue; }
        uint64_t pos = h & mask;
        if constexpr (kDirect) {
            dup_next[b] = atomicExch(&sl[pos].build_row_id, static_cast<uint32_t>(b));
            atomicAdd(&sl[pos].next_dup, 1u);
        } else {
            for (;;) {
                const U64 oh = atomicCAS(reinterpret_cast<U64 *>(&sl[pos].hash64), 0ULL, static_cast<U64>(h));
                if (oh == 0ULL || oh == static_cast<U64>(h)) {
                    dup_next[b] = atomicExch(&sl[pos].build_row_id, static_cast<uint32_t>(b));
                    atomicAdd(&sl[pos].next_dup, 1u);
                    break;
                }
                pos = (pos + 1ULL) & mask;
            }
        }
    }
}
__global__ void FinalizeHTSlotsKernel(JoinHashSlot16 *sl, uint64_t cap, const uint32_t *dup_next,
                                      const uint64_t *dir_hashes, uint32_t *max_chain) {
    TQEX_HJ_GSTRIDE(i, cap) {
        const uint32_t hd = sl[i].build_row_id;
        if (hd != kEmptyRowId) {
            if (max_chain && sl[i].next_dup > 0u) atomicMax(max_chain, sl[i].next_dup);
            if (dir_hashes) sl[i].hash64 = dir_hashes[hd];
            sl[i].next_dup = dup_next[hd];
        } else { sl[i].next_dup = kNoNextDup; }
    }
}

// Lock-free build-side key deduplication for pure-equi SEMI/ANTI/MARK joins.
// Publishes (h_hi << 32) | (b + 1) in a single atomicCAS so duplicate keys skip
// atomics after checking exact key equality against the first representative.
__global__ void BuildHTDedupKernel(const JoinKeyColumnDevice *bkeys, uint32_t nk, uint32_t ndfm,
                                   uint64_t brows, JoinHashSlot16 *sl, uint64_t mask,
                                   uint32_t *b_has_null) {
    TQEX_HJ_GSTRIDE(b, brows) {
        bool nr = false;
        const uint64_t h = HashMultiKeyRow(bkeys, nk, ndfm, b, nr);
        if (nr) { if (b_has_null) atomicOr(b_has_null, 1u); continue; }
        const uint32_t h_hi = static_cast<uint32_t>(h >> 32u);
        const uint32_t h_lo = static_cast<uint32_t>(h);
        const U64 claim =
            (static_cast<U64>(h_hi) << 32u) | static_cast<U64>(static_cast<uint32_t>(b) + 1u);
        uint64_t pos = h & mask;
        for (;;) {
            U64 old = __hip_atomic_load(reinterpret_cast<const U64 *>(&sl[pos].hash64),
                                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (old == 0ULL) {
                old = atomicCAS(reinterpret_cast<U64 *>(&sl[pos].hash64), 0ULL, claim);
                if (old == 0ULL) {
                    sl[pos].next_dup = h_lo;
                    break;
                }
            }
            if (static_cast<uint32_t>(old >> 32u) == h_hi) {
                const uint32_t rep = static_cast<uint32_t>(old) - 1u;
                if (VerifyJoinRowPairExact(bkeys, rep, bkeys, b, nk, ndfm)) break;
            }
            pos = (pos + 1ULL) & mask;
        }
    }
}
__global__ void FinalizeHTDedupKernel(JoinHashSlot16 *sl, uint64_t cap, uint32_t *max_chain) {
    TQEX_HJ_GSTRIDE(i, cap) {
        const uint64_t packed = sl[i].hash64;
        if (packed != 0ULL) {
            const uint32_t rep = static_cast<uint32_t>(packed) - 1u;
            sl[i].hash64 = (packed & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(sl[i].next_dup);
            sl[i].build_row_id = rep;
            sl[i].next_dup = kNoNextDup;
            if (max_chain) atomicMax(max_chain, 1u);
        } else {
            sl[i].build_row_id = kEmptyRowId;
            sl[i].next_dup = kNoNextDup;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Zero-Materialization Probe -> Expr -> Agg Sink (Extracted Header)
// ---------------------------------------------------------------------------
#include "kernels/hash_join/join_zeromat_agg.hpp"

// ---------------------------------------------------------------------------
// 6. Unified Probe Kernels (J1 SMEM Broadcast, J2 Global Chained, Unmatched)
// ---------------------------------------------------------------------------

struct CoreProbeParams {
    const JoinKeyColumnDevice *bkeys, *pkeys;
    uint32_t nk, ndf_mask;
    int32_t join_kind;
    uint64_t build_rows, probe_rows, cap_mask, max_out_cap;
    const JoinHashSlot16 *slots;
    const uint32_t *dup_next;
    const uint64_t *dir_hashes;
    uint32_t *bmatched_bits;
    const uint32_t *b_has_null;
    JoinBloomDev bloom;
    const InlineExprBundle *res_expr;
    const MultiTableColDev *cols;
    const uint32_t *prow_map, *brow_map;
    int32_t *p_out, *b_out;
    uint8_t *mark_vals, *mark_vb;
    U64 *write_pos, *bloom_pruned;
    uint32_t *single_err, *ovf_flag;
    ZeroMatAggCtxDev agg;
    const uint8_t *tail_ops;
    uint32_t tail_count;
    const uint64_t *probe_fmask;
    uint64_t *bitmask_out;
};

__device__ inline uint32_t LookupOpenAddr(const JoinHashSlot16 *sl, uint64_t mask, uint64_t h,
                                          uint32_t &snext) {
    for (uint64_t pos = h & mask;; pos = (pos + 1ULL) & mask) {
        const JoinHashSlot16 s = sl[pos];
        if (s.hash64 == 0ULL) { snext = kNoNextDup; return kEmptyRowId; }
        if (s.hash64 == h) { snext = s.next_dup; return s.build_row_id; }
    }
}
// Only equality keys participate in the hash. Test every other comparison
// before publishing a match, marking an outer row, or stopping a SEMI probe.
__device__ __noinline__ bool MatchJoinKeyTail(const CoreProbeParams &pm, uint64_t brow, uint64_t prow) {
    for (uint32_t i = 0u; i < pm.tail_count; ++i) {
        const auto &b = pm.bkeys[pm.nk + i];
        const auto &p = pm.pkeys[pm.nk + i];
        if (CompareKeyPair3Val(b, brow, p, prow, pm.tail_ops[i], b.is_not_distinct_from != 0u) != 1) return false;
    }
    return true;
}

template <bool kDirBkt>
__device__ inline int CheckCandidate(const CoreProbeParams &pm, uint32_t cur, uint64_t ph,
                                     uint64_t prow, bool single_fixed,
                                     const JoinFixedKeyView &bkey0, uint64_t probe_k0,
                                     uint64_t &bo) {
    if constexpr (kDirBkt) if (pm.dir_hashes[cur] != ph) return 0;
    bo = pm.brow_map ? static_cast<uint64_t>(pm.brow_map[cur]) : static_cast<uint64_t>(cur);
    if (single_fixed) {
        if (LoadCanonicalFixedKey64Fast(bkey0, bo) != probe_k0) return 0;
    } else if (!VerifyJoinRowPairExactCold(pm.bkeys, bo, pm.pkeys, prow, pm.nk, pm.ndf_mask)) {
        return 0;
    }
    if (pm.tail_count && !MatchJoinKeyTail(pm, bo, prow)) return 0;
    const int32_t rids[2] = {static_cast<int32_t>(bo), static_cast<int32_t>(prow)};
    return EvalResidual3Valued(pm.res_expr, pm.cols, rids, pm.ovf_flag);
}

template <bool kSmem, bool kDirBkt, bool kDedup, bool kBitmaskOut, bool kZeroMat>
__global__ void CoreProbeKernel(CoreProbeParams pm) {
    extern __shared__ uint4 s_dyn_raw[];
    __shared__ uint32_t s_scan[(!kZeroMat && !kBitmaskOut) ? kBlockScanSmemLen : 1u];
    __shared__ uint8_t s_pass[kBitmaskOut ? kBlockThreads : 1u];
    __shared__ uint8_t s_packed[kBitmaskOut ? 32u : 1u];
    __shared__ uint64_t s_pruned[kBlockThreads];
    __shared__ uint64_t s_base;
    JoinHashSlot16 *s_slots = kSmem ? reinterpret_cast<JoinHashSlot16 *>(s_dyn_raw) : nullptr;
    if constexpr (kSmem) {
        const uint32_t cap = static_cast<uint32_t>(pm.cap_mask + 1ULL);
        for (uint32_t i = threadIdx.x; i < cap; i += kBlockThreads) s_slots[i] = pm.slots[i];
        __syncthreads();
    }
    ZeroMatBlockPreAgg zm_pre{};
    if constexpr (kZeroMat) {
        uint8_t *s_zm_raw =
            reinterpret_cast<uint8_t *>(s_dyn_raw) +
            (kSmem ? static_cast<size_t>(pm.cap_mask + 1ULL) * sizeof(JoinHashSlot16) : 0u);
        zm_pre.Init(pm.agg, s_zm_raw, kSmem ? kZeroMatSmemCacheBytesJ1 : kZeroMatSmemCacheBytesJ2);
    }
    const bool single_fixed =
        (pm.nk == 1u && IsFixed64JoinKeyDType(pm.pkeys[0].dtype) && pm.ndf_mask == 0u &&
         pm.pkeys[0].is_not_distinct_from == 0u && pm.bkeys[0].is_not_distinct_from == 0u);
    const JoinFixedKeyView pkey0 =
        single_fixed ? MakeJoinFixedKeyView(pm.pkeys[0]) : JoinFixedKeyView{};
    const JoinFixedKeyView bkey0 =
        single_fixed ? MakeJoinFixedKeyView(pm.bkeys[0]) : JoinFixedKeyView{};
    const bool bloom_zm_signed =
        pm.bloom.enabled && pm.bloom.has_zonemap && single_fixed &&
        (pkey0.dtype == TQEX_TCR_I8 || pkey0.dtype == TQEX_TCR_I16 ||
         pkey0.dtype == TQEX_TCR_I32 || pkey0.dtype == TQEX_TCR_I64);
    const JoinHashSlot16 *ht = kSmem ? s_slots : pm.slots;
    const bool b_null = pm.b_has_null && (*pm.b_has_null != 0u);
    const uint64_t *eff_fmask = kZeroMat ? pm.agg.global_fmask : pm.probe_fmask;
    const uint64_t alim = ((pm.probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    uint64_t my_out_cnt = 0ULL;
    uint64_t my_pruned_cnt = 0ULL;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t idx = bb + threadIdx.x;
        const bool act = (idx < pm.probe_rows);
        const uint64_t prow = act ? (pm.prow_map ? static_cast<uint64_t>(pm.prow_map[idx]) : idx) : 0ULL;
        const bool row_alive = act && (eff_fmask == nullptr || RowIsValid(eff_fmask, prow));
        uint32_t emit = 0u, head = kEmptyRowId, snext = kNoNextDup;
        int32_t first_b = -1; uint64_t ph = 0ULL, probe_k0 = 0ULL;
        bool keep = false;

        if (row_alive) {
            bool nr = false, saw_rnull = false; uint32_t mcnt = 0u;
            bool skip = (pm.build_rows == 0ULL);
            if (!skip) {
                if (single_fixed) {
                    probe_k0 = ReadCanonicalFixedKey64Fast(pkey0, prow, nr);
                    if (nr) skip = true;
                    else ph = HashSingleFixedKey(probe_k0);
                } else {
                    ph = HashMultiKeyRowCold(pm.pkeys, pm.nk, pm.ndf_mask, prow, nr);
                    if (nr) skip = true;
                }
            }
            if (!skip && pm.bloom.enabled) {
                bool bpass = true;
                if (single_fixed) {
                    if (pm.bloom.has_zonemap && pm.bloom.build_row_count == 0ULL) {
                        bpass = false;
                    } else if (bloom_zm_signed &&
                               (static_cast<int64_t>(probe_k0) < pm.bloom.min_i64 ||
                                static_cast<int64_t>(probe_k0) > pm.bloom.max_i64)) {
                        bpass = false;
                    } else if (pm.bloom.d_words && pm.bloom.num_blocks > 0ULL &&
                               !BloomBlockTest(pm.bloom.d_words, pm.bloom.num_blocks, ph)) {
                        bpass = false;
                    }
                } else {
                    bpass = BloomPass(pm.bloom, pm.pkeys, pm.nk, prow, ph);
                }
                if (!bpass) { skip = true; ++my_pruned_cnt; }
            }
            if (!skip) {
                if constexpr (kDedup) {
                    for (uint64_t pos = ph & pm.cap_mask;; pos = (pos + 1ULL) & pm.cap_mask) {
                        const JoinHashSlot16 sl = ht[pos];
                        if (sl.hash64 == 0ULL) break;
                        if (sl.hash64 == ph) {
                            const uint64_t bo = static_cast<uint64_t>(sl.build_row_id);
                            const bool eq = single_fixed
                                ? (LoadCanonicalFixedKey64Fast(bkey0, bo) == probe_k0)
                                : VerifyJoinRowPairExactCold(pm.bkeys, bo, pm.pkeys, prow, pm.nk, pm.ndf_mask);
                            if (eq) {
                                first_b = static_cast<int32_t>(bo);
                                mcnt = 1u;
                                if constexpr (kZeroMat) {
                                    if (pm.join_kind != TQEX_JOIN_ANTI && pm.join_kind != TQEX_JOIN_MARK &&
                                        pm.join_kind != TQEX_JOIN_SINGLE) {
                                        const int32_t rids[2] = {first_b, static_cast<int32_t>(prow)};
                                        AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                                        ++my_out_cnt;
                                    }
                                }
                                break;
                            }
                        }
                    }
                } else {
                    if constexpr (kDirBkt) {
                        const JoinHashSlot16 sl = ht[ph & pm.cap_mask];
                        head = sl.build_row_id; snext = sl.next_dup;
                        if (head != kEmptyRowId && snext == kNoNextDup && sl.hash64 != ph) head = kEmptyRowId;
                    } else head = LookupOpenAddr(ht, pm.cap_mask, ph, snext);
                    for (uint32_t cur = head; cur != kEmptyRowId; cur = (cur == head) ? snext : pm.dup_next[cur]) {
                        uint64_t bo = 0ULL;
                        const int rv = CheckCandidate<kDirBkt>(pm, cur, ph, prow, single_fixed, bkey0, probe_k0, bo);
                        if (rv == 1) {
                            if (mcnt == 0u) first_b = static_cast<int32_t>(bo);
                            ++mcnt;
                            if (pm.bmatched_bits && (pm.join_kind == TQEX_JOIN_RIGHT || pm.join_kind == TQEX_JOIN_FULL)) {
                                atomicOr(&pm.bmatched_bits[bo >> 5u], 1u << (bo & 31u));
                            }
                            if constexpr (kZeroMat) {
                                if (pm.join_kind != TQEX_JOIN_ANTI && pm.join_kind != TQEX_JOIN_MARK && pm.join_kind != TQEX_JOIN_SINGLE) {
                                    const int32_t rids[2] = {static_cast<int32_t>(bo), static_cast<int32_t>(prow)};
                                    AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                                    ++my_out_cnt;
                                }
                            }
                            if (pm.join_kind == TQEX_JOIN_SEMI || pm.join_kind == TQEX_JOIN_ANTI || pm.join_kind == TQEX_JOIN_MARK) break;
                            if (pm.join_kind == TQEX_JOIN_SINGLE && mcnt > 1u) { atomicOr(pm.single_err, 1u); break; }
                        } else if (rv < 0) saw_rnull = true;
                    }
                }
            }
            if (pm.join_kind == TQEX_JOIN_MARK) {
                pm.mark_vals[prow] = (pm.build_rows > 0ULL && mcnt > 0u) ? 1u : 0u;
                if (pm.mark_vb) pm.mark_vb[prow] = (pm.build_rows == 0ULL || mcnt > 0u || !(nr || b_null || saw_rnull)) ? 1u : 0u;
            } else if constexpr (kZeroMat) {
                if ((pm.join_kind == TQEX_JOIN_SINGLE && mcnt == 1u) ||
                    (mcnt == 0u && (pm.join_kind == TQEX_JOIN_LEFT || pm.join_kind == TQEX_JOIN_FULL ||
                                    pm.join_kind == TQEX_JOIN_ANTI || pm.join_kind == TQEX_JOIN_SINGLE))) {
                    const int32_t rids[2] = {(mcnt == 1u) ? first_b : -1, static_cast<int32_t>(prow)};
                    AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                    ++my_out_cnt;
                }
            } else if constexpr (kBitmaskOut) {
                keep = (pm.join_kind == TQEX_JOIN_SEMI) ? (mcnt > 0u) : (mcnt == 0u);
            } else {
                emit = (pm.join_kind == TQEX_JOIN_INNER || pm.join_kind == TQEX_JOIN_RIGHT) ? mcnt
                     : (pm.join_kind == TQEX_JOIN_LEFT || pm.join_kind == TQEX_JOIN_FULL)   ? (mcnt ? mcnt : 1u)
                     : (pm.join_kind == TQEX_JOIN_SEMI)                                     ? (mcnt ? 1u : 0u)
                     : (pm.join_kind == TQEX_JOIN_ANTI)                                     ? (mcnt ? 0u : 1u)
                                                                                            : ((mcnt <= 1u) ? 1u : 0u);
            }
        }
        if constexpr (kBitmaskOut) {
            s_pass[threadIdx.x] = keep ? 1u : 0u;
            __syncthreads();
            if (threadIdx.x < 32u) {
                const uint32_t base_t = threadIdx.x << 3u;
                uint32_t b = 0u;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    b |= static_cast<uint32_t>(s_pass[base_t + k]) << k;
                }
                s_packed[threadIdx.x] = static_cast<uint8_t>(b);
            }
            __syncthreads();
            if (threadIdx.x < 4u) {
                const uint64_t w_idx = (bb >> 6u) + static_cast<uint64_t>(threadIdx.x);
                if (w_idx < BitWords(pm.probe_rows)) {
                    const uint32_t base_b = threadIdx.x << 3u;
                    uint64_t word = 0ULL;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        word |= static_cast<uint64_t>(s_packed[base_b + k]) << (k << 3u);
                    }
                    pm.bitmask_out[w_idx] = word;
                    my_out_cnt += static_cast<uint64_t>(__popcll(static_cast<U64>(word)));
                }
            }
            __syncthreads();
        } else if constexpr (!kZeroMat) if (pm.join_kind != TQEX_JOIN_MARK) {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(emit, s_scan, bt);
            if (threadIdx.x == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(pm.write_pos, bt)) : 0ULL;
            __syncthreads();
            if (emit == 1u && s_base + mo < pm.max_out_cap) {
                pm.p_out[s_base + mo] = static_cast<int32_t>(prow);
                if (pm.b_out) pm.b_out[s_base + mo] = (pm.join_kind == TQEX_JOIN_ANTI) ? -1 : first_b;
            } else if constexpr (!kDedup) {
                if (emit > 1u) {
                    uint64_t d = s_base + mo;
                    for (uint32_t cur = head; cur != kEmptyRowId; cur = (cur == head) ? snext : pm.dup_next[cur]) {
                        uint64_t bo = 0ULL;
                        if (CheckCandidate<kDirBkt>(pm, cur, ph, prow, single_fixed, bkey0, probe_k0, bo) == 1) {
                            if (d < pm.max_out_cap) {
                                pm.p_out[d] = static_cast<int32_t>(prow);
                                if (pm.b_out) pm.b_out[d] = static_cast<int32_t>(bo);
                            }
                            ++d;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    if constexpr (kZeroMat) {
        zm_pre.Flush(pm.agg);
    }
    if constexpr (kZeroMat || kBitmaskOut) {
        const uint64_t bm = BlockReduceSum256U64(my_out_cnt, s_pruned);
        if (threadIdx.x == 0u && bm > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(bm));
    }
    if (pm.bloom.enabled && pm.bloom_pruned) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned_cnt, s_pruned);
        if (threadIdx.x == 0u && bp > 0ULL) atomicAdd(pm.bloom_pruned, static_cast<U64>(bp));
    }
}

// Low-register persistent super-tiled probe kernel for single fixed-width equi-join pair output
// (INNER/LEFT, no residual/tail): 8x fewer global atomics + zero-scan coalesced 1:1 fast path.
template <bool kDirBkt>
__device__ __forceinline__ uint32_t FastPairsLookup(const JoinHashSlot16 *ht, uint64_t mask,
                                                    uint64_t ph, uint32_t &snext) {
    if constexpr (kDirBkt) {
        const JoinHashSlot16 sl = ht[ph & mask];
        snext = sl.next_dup;
        return (sl.build_row_id != kEmptyRowId && snext == kNoNextDup && sl.hash64 != ph)
                   ? kEmptyRowId : sl.build_row_id;
    }
    return LookupOpenAddr(ht, mask, ph, snext);
}

template <bool kSmem, bool kDirBkt>
__global__ void CoreProbeFastPairsKernel(CoreProbeParams pm, JoinFixedKeyView bkey0,
                                         JoinFixedKeyView pkey0) {
    extern __shared__ uint4 s_dyn_raw[];
    __shared__ uint32_t s_scan[kBlockScanSmemLen];
    __shared__ uint64_t s_pruned[kBlockThreads];
    __shared__ uint64_t s_base;
    __shared__ uint32_t s_multi;
    constexpr uint32_t kSuper = 8u;
    const uint32_t tid = threadIdx.x;
    JoinHashSlot16 *s_slots = kSmem ? reinterpret_cast<JoinHashSlot16 *>(s_dyn_raw) : nullptr;
    if constexpr (kSmem) {
        const uint32_t cap = static_cast<uint32_t>(pm.cap_mask + 1ULL);
        for (uint32_t i = tid; i < cap; i += kBlockThreads) s_slots[i] = pm.slots[i];
    }
    if (tid == 0u) s_multi = 0u;
    __syncthreads();

    const JoinHashSlot16 *ht = kSmem ? s_slots : pm.slots;
    const bool is_left = (pm.join_kind == TQEX_JOIN_LEFT);
    const bool bloom_zm_signed =
        pm.bloom.enabled && pm.bloom.has_zonemap &&
        (pkey0.dtype == TQEX_TCR_I8 || pkey0.dtype == TQEX_TCR_I16 ||
         pkey0.dtype == TQEX_TCR_I32 || pkey0.dtype == TQEX_TCR_I64);
    const uint64_t rows_per_blk = (pm.probe_rows + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * rows_per_blk;
    const uint64_t r_end = (r_beg + rows_per_blk < pm.probe_rows) ? (r_beg + rows_per_blk) : pm.probe_rows;
    uint64_t my_pruned = 0ULL;

    for (uint64_t sb = r_beg; sb < r_end; sb += static_cast<uint64_t>(kSuper) * kBlockThreads) {
        int32_t r_b[kSuper];
        uint32_t mask_one = 0u, mask_multi = 0u, my_sum = 0u;
        #pragma unroll
        for (uint32_t u = 0u; u < kSuper; ++u) {
            r_b[u] = -1;
            const uint64_t prow = sb + static_cast<uint64_t>(u) * kBlockThreads + tid;
            if (prow >= r_end || (pm.probe_fmask != nullptr && !RowIsValid(pm.probe_fmask, prow))) continue;
            uint32_t mcnt = 0u;
            int32_t first_b = -1;
            bool nr = false, skip = (pm.build_rows == 0ULL);
            uint64_t pk0 = 0ULL, ph = 0ULL;
            if (!skip) {
                pk0 = ReadCanonicalFixedKey64Fast(pkey0, prow, nr);
                if (nr) skip = true; else ph = HashSingleFixedKey(pk0);
            }
            if (!skip && pm.bloom.enabled) {
                const bool fail = (pm.bloom.has_zonemap && pm.bloom.build_row_count == 0ULL) ||
                                  (bloom_zm_signed && (static_cast<int64_t>(pk0) < pm.bloom.min_i64 ||
                                                       static_cast<int64_t>(pk0) > pm.bloom.max_i64)) ||
                                  (pm.bloom.d_words && pm.bloom.num_blocks > 0ULL &&
                                   !BloomBlockTest(pm.bloom.d_words, pm.bloom.num_blocks, ph));
                if (fail) { skip = true; ++my_pruned; }
            }
            if (!skip) {
                uint32_t snext = kNoNextDup;
                const uint32_t head = FastPairsLookup<kDirBkt>(ht, pm.cap_mask, ph, snext);
                for (uint32_t cur = head; cur != kEmptyRowId; cur = (cur == head) ? snext : pm.dup_next[cur]) {
                    if constexpr (kDirBkt) if (pm.dir_hashes[cur] != ph) continue;
                    if (LoadCanonicalFixedKey64Fast(bkey0, cur) == pk0) {
                        if (mcnt == 0u) first_b = static_cast<int32_t>(cur);
                        ++mcnt;
                    }
                }
            }
            const uint32_t em = is_left ? (mcnt ? mcnt : 1u) : mcnt;
            r_b[u] = first_b;
            if (em == 1u) mask_one |= (1u << u); else if (em > 1u) mask_multi |= (1u << u);
            my_sum += em;
        }
        if (mask_multi != 0u) s_multi = 1u;
        uint32_t bt = 0u;
        const uint32_t mo = BlockExclScan256(my_sum, s_scan, bt);
        if (bt != 0u) {
            if (tid == 0u) s_base = static_cast<uint64_t>(atomicAdd(pm.write_pos, static_cast<U64>(bt)));
            __syncthreads();
            const uint64_t st_rows =
                (sb + static_cast<uint64_t>(kSuper) * kBlockThreads <= r_end)
                    ? (static_cast<uint64_t>(kSuper) * kBlockThreads) : (r_end - sb);
            if (s_multi == 0u && static_cast<uint64_t>(bt) == st_rows) {
                #pragma unroll
                for (uint32_t u = 0u; u < kSuper; ++u) {
                    const uint64_t off = static_cast<uint64_t>(u) * kBlockThreads + tid;
                    if (off < st_rows && s_base + off < pm.max_out_cap) {
                        pm.p_out[s_base + off] = static_cast<int32_t>(sb + off);
                        if (pm.b_out) pm.b_out[s_base + off] = r_b[u];
                    }
                }
            } else {
                uint64_t d = s_base + mo;
                for (uint32_t u = 0u; u < kSuper; ++u) {
                    const uint64_t prow = sb + static_cast<uint64_t>(u) * kBlockThreads + tid;
                    if ((mask_one >> u) & 1u) {
                        if (d < pm.max_out_cap) { pm.p_out[d] = static_cast<int32_t>(prow); if (pm.b_out) pm.b_out[d] = r_b[u]; }
                        ++d;
                    } else if ((mask_multi >> u) & 1u) {
                        bool nr = false;
                        const uint64_t pk0 = ReadCanonicalFixedKey64Fast(pkey0, prow, nr), ph = HashSingleFixedKey(pk0);
                        uint32_t snext = kNoNextDup;
                        const uint32_t head = FastPairsLookup<kDirBkt>(ht, pm.cap_mask, ph, snext);
                        for (uint32_t cur = head; cur != kEmptyRowId; cur = (cur == head) ? snext : pm.dup_next[cur]) {
                            if constexpr (kDirBkt) if (pm.dir_hashes[cur] != ph) continue;
                            if (LoadCanonicalFixedKey64Fast(bkey0, cur) == pk0) {
                                if (d < pm.max_out_cap) { pm.p_out[d] = static_cast<int32_t>(prow); if (pm.b_out) pm.b_out[d] = static_cast<int32_t>(cur); }
                                ++d;
                            }
                        }
                    }
                }
            }
        }
        if (tid == 0u) s_multi = 0u;
        __syncthreads();
    }
    if (pm.bloom.enabled && pm.bloom_pruned) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned, s_pruned);
        if (tid == 0u && bp > 0ULL) atomicAdd(pm.bloom_pruned, static_cast<U64>(bp));
    }
}

__host__ __device__ __forceinline__ uint32_t Align16U32(uint32_t n) { return (n + 15u) & ~15u; }

__host__ __device__ __forceinline__ uint32_t ZeroMatFastSmemBytes(uint32_t slots, uint32_t na) {
    if (slots == 0u) return 0u;
    const uint32_t total = slots + 2u;
    uint32_t off = Align16U32(slots * static_cast<uint32_t>(sizeof(uint64_t)));
    off += Align16U32(total * static_cast<uint32_t>(sizeof(int32_t)));
    off += Align16U32(total * static_cast<uint32_t>(sizeof(int32_t)));
    off += 16u;
    off += Align16U32(total * na * static_cast<uint32_t>(sizeof(ZeroMatAggSlot)));
    return off;
}

// Low-register specialized probe + zero-mat agg kernel for single fixed-width equi-join keys
// (INNER/SEMI/ANTI/LEFT, ungrouped or single fixed group key, 1..4 fixed/fast-expr aggs).
// Uses dynamic SMEM sized to actual HT capacity + wait-free SMEM key-indexed group table +
// true register accumulators + contiguous per-block tiles (wave32/wave64 safe).
template <bool kSmem, bool kDirBkt, bool kDedup, bool kGrouped, uint32_t kMaxAggs>
__global__ void CoreProbeFastZeroMatKernel(CoreProbeParams pm, JoinFixedKeyView bkey0,
                                           JoinFixedKeyView pkey0, JoinFixedKeyView gkey0,
                                           uint8_t gkey0_tbl, uint8_t gkey0_same_as_probe,
                                           uint32_t zm_smem_slots, uint32_t zm_smem_off) {
    extern __shared__ uint4 s_dyn_raw[];
    constexpr uint64_t kSmemEmptyKey = 0xFFFFFFFFFFFFFFFFULL;
    const uint32_t tid = threadIdx.x;
    const uint32_t na = pm.agg.num_aggs;

    JoinHashSlot16 *s_ht = kSmem ? reinterpret_cast<JoinHashSlot16 *>(s_dyn_raw) : nullptr;
    if constexpr (kSmem) {
        const uint32_t cap = static_cast<uint32_t>(pm.cap_mask + 1ULL);
        for (uint32_t i = tid; i < cap; i += kBlockThreads) s_ht[i] = pm.slots[i];
    }

    ZeroMatAggSpecDev agg_spec[kMaxAggs];
    MultiTableColDev agg_col[kMaxAggs];
    ZeroMatAggSlot reg_acc[kMaxAggs];
    #pragma unroll
    for (uint32_t a = 0u; a < kMaxAggs; ++a) {
        if (a < na) {
            agg_spec[a] = pm.agg.aggs[a];
            if (agg_spec[a].agg_op != TQEX_GAGG_OP_COUNT_STAR &&
                agg_spec[a].fast_expr_kind != kZmFastExprConst) {
                agg_col[a] = pm.agg.cols[agg_spec[a].col_idx];
            } else {
                agg_col[a] = MultiTableColDev{};
            }
            reg_acc[a] = {
                (agg_spec[a].agg_op == TQEX_GAGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
        } else {
            agg_spec[a] = ZeroMatAggSpecDev{};
            agg_col[a] = MultiTableColDev{};
            reg_acc[a] = {0ULL, 0LL, 0ULL};
        }
    }

    uint64_t *s_keys = nullptr;
    int32_t *s_rep0 = nullptr;
    int32_t *s_rep1 = nullptr;
    uint32_t *s_spec_claim = nullptr;
    ZeroMatAggSlot *s_agg = nullptr;
    if constexpr (kGrouped) {
        if (zm_smem_slots > 0u) {
            const uint32_t total = zm_smem_slots + 2u;
            uint8_t *p = reinterpret_cast<uint8_t *>(s_dyn_raw) + zm_smem_off;
            s_keys = reinterpret_cast<uint64_t *>(p);
            p += Align16U32(zm_smem_slots * static_cast<uint32_t>(sizeof(uint64_t)));
            s_rep0 = reinterpret_cast<int32_t *>(p);
            p += Align16U32(total * static_cast<uint32_t>(sizeof(int32_t)));
            s_rep1 = reinterpret_cast<int32_t *>(p);
            p += Align16U32(total * static_cast<uint32_t>(sizeof(int32_t)));
            s_spec_claim = reinterpret_cast<uint32_t *>(p);
            p += 16u;
            s_agg = reinterpret_cast<ZeroMatAggSlot *>(p);
            for (uint32_t i = tid; i < zm_smem_slots; i += kBlockThreads) s_keys[i] = kSmemEmptyKey;
            if (tid < 2u) s_spec_claim[tid] = 0u;
            const uint32_t tot_a = total * na;
            for (uint32_t i = tid; i < tot_a; i += kBlockThreads) {
                const uint32_t a = i % na;
                s_agg[i] = {
                    (pm.agg.aggs[a].agg_op == TQEX_GAGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL,
                    0LL, 0ULL};
            }
        }
    }
    if constexpr (kSmem || kGrouped) {
        __syncthreads();
    }

    const JoinHashSlot16 *ht = kSmem ? s_ht : pm.slots;
    const uint64_t *eff_fmask = pm.agg.global_fmask;
    const bool bloom_zm_signed =
        pm.bloom.enabled && pm.bloom.has_zonemap &&
        (pkey0.dtype == TQEX_TCR_I8 || pkey0.dtype == TQEX_TCR_I16 ||
         pkey0.dtype == TQEX_TCR_I32 || pkey0.dtype == TQEX_TCR_I64);

    uint8_t has_last = 0u;
    uint8_t last_null = 0u;
    uint8_t last_is_smem = 0u;
    uint32_t last_slot = 0u;
    uint64_t last_key = 0ULL;

    auto flush_reg_group = [&]() {
        if constexpr (kGrouped) {
            if (has_last == 0u) return;
            has_last = 0u;
            ZeroMatAggSlot *dst =
                (last_is_smem != 0u)
                    ? (s_agg + static_cast<size_t>(last_slot) * na)
                    : (pm.agg.states + static_cast<size_t>(last_slot) * na);
            #pragma unroll
            for (uint32_t a = 0u; a < kMaxAggs; ++a) {
                if (a < na) {
                    MergeOneZeroMatSlotToGlobal(agg_spec[a], reg_acc[a], dst[a]);
                    reg_acc[a] = {
                        (agg_spec[a].agg_op == TQEX_GAGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL,
                        0LL, 0ULL};
                }
            }
        }
    };

    auto emit_row = [&](int32_t bo, int32_t po, uint64_t probe_k0, bool probe_is_null) {
        const int32_t rids[2] = {bo, po};
        if constexpr (!kGrouped) {
            #pragma unroll
            for (uint32_t a = 0u; a < kMaxAggs; ++a) {
                if (a < na) AccumZeroMatFastOne(agg_spec[a], agg_col[a], rids, reg_acc[a]);
            }
            return;
        } else {
            bool k0_is_null = false;
            uint64_t k0_raw = 0ULL;
            if (gkey0_same_as_probe != 0u) {
                k0_is_null = probe_is_null;
                k0_raw = probe_k0;
            } else {
                const int32_t r0 = (gkey0_tbl == 0u) ? bo : po;
                if (r0 < 0) k0_is_null = true;
                else k0_raw = ReadCanonicalFixedKey64Fast(gkey0, static_cast<uint64_t>(r0), k0_is_null);
            }
            const uint8_t knull = k0_is_null ? 1u : 0u;
            if (has_last != 0u && last_null == knull && (k0_is_null || last_key == k0_raw)) {
                #pragma unroll
                for (uint32_t a = 0u; a < kMaxAggs; ++a) {
                    if (a < na) AccumZeroMatFastOne(agg_spec[a], agg_col[a], rids, reg_acc[a]);
                }
                return;
            }
            flush_reg_group();

            uint32_t smem_slot = 0xFFFFFFFFu;
            if (zm_smem_slots > 0u) {
                if (k0_is_null) {
                    smem_slot = zm_smem_slots + 1u;
                    if (AtomicLoadRelWgU32(&s_spec_claim[1]) == 0u &&
                        atomicCAS(&s_spec_claim[1], 0u, 1u) == 0u) {
                        s_rep0[smem_slot] = bo;
                        s_rep1[smem_slot] = po;
                    }
                } else if (k0_raw == kSmemEmptyKey) {
                    smem_slot = zm_smem_slots;
                    if (AtomicLoadRelWgU32(&s_spec_claim[0]) == 0u &&
                        atomicCAS(&s_spec_claim[0], 0u, 1u) == 0u) {
                        s_rep0[smem_slot] = bo;
                        s_rep1[smem_slot] = po;
                    }
                } else {
                    const uint32_t smask = zm_smem_slots - 1u;
                    uint32_t pos = static_cast<uint32_t>(SplitMix64(k0_raw)) & smask;
                    #pragma unroll
                    for (uint32_t step = 0u; step < 4u; ++step) {
                        const uint64_t cur = AtomicLoadRelWgU64(&s_keys[pos]);
                        if (cur == k0_raw) {
                            smem_slot = pos;
                            break;
                        }
                        if (cur == kSmemEmptyKey) {
                            const U64 prev = atomicCAS(reinterpret_cast<U64 *>(&s_keys[pos]),
                                                       static_cast<U64>(kSmemEmptyKey),
                                                       static_cast<U64>(k0_raw));
                            if (prev == static_cast<U64>(kSmemEmptyKey)) {
                                s_rep0[pos] = bo;
                                s_rep1[pos] = po;
                                smem_slot = pos;
                                break;
                            }
                            if (prev == static_cast<U64>(k0_raw)) {
                                smem_slot = pos;
                                break;
                            }
                        }
                        pos = (pos + 1u) & smask;
                    }
                }
            }

            if (smem_slot != 0xFFFFFFFFu) {
                last_is_smem = 1u;
                last_slot = smem_slot;
            } else {
                uint32_t gid = 0u;
                if (!LookupOrInsertZeroMatInlineKey0(pm.agg, k0_raw, k0_is_null, rids, gid)) {
                    return;
                }
                last_is_smem = 0u;
                last_slot = gid;
            }
            has_last = 1u;
            last_null = knull;
            last_key = k0_raw;
            #pragma unroll
            for (uint32_t a = 0u; a < kMaxAggs; ++a) {
                if (a < na) AccumZeroMatFastOne(agg_spec[a], agg_col[a], rids, reg_acc[a]);
            }
        }
    };

    const uint64_t total_tiles = (pm.probe_rows + kBlockThreads - 1ULL) / kBlockThreads;
    const uint64_t tiles_per_blk = (total_tiles + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t t_beg = static_cast<uint64_t>(blockIdx.x) * tiles_per_blk;
    const uint64_t t_end =
        (t_beg + tiles_per_blk < total_tiles) ? (t_beg + tiles_per_blk) : total_tiles;

    uint64_t my_out_cnt = 0ULL;
    uint64_t my_pruned_cnt = 0ULL;

    for (uint64_t ti = t_beg; ti < t_end; ++ti) {
        const uint64_t idx = ti * kBlockThreads + tid;
        if (idx >= pm.probe_rows) break;
        const uint64_t prow = pm.prow_map ? static_cast<uint64_t>(pm.prow_map[idx]) : idx;
        if (eff_fmask != nullptr && !RowIsValid(eff_fmask, prow)) continue;

        bool p_null = false;
        const uint64_t probe_k0 = ReadCanonicalFixedKey64Fast(pkey0, prow, p_null);
        uint32_t mcnt = 0u;
        bool skip = p_null;
        uint64_t ph = 0ULL;
        if (!skip) {
            ph = HashSingleFixedKey(probe_k0);
            if (pm.bloom.enabled) {
                if ((pm.bloom.has_zonemap && pm.bloom.build_row_count == 0ULL) ||
                    (bloom_zm_signed && (static_cast<int64_t>(probe_k0) < pm.bloom.min_i64 ||
                                         static_cast<int64_t>(probe_k0) > pm.bloom.max_i64)) ||
                    (pm.bloom.d_words && pm.bloom.num_blocks > 0ULL &&
                     !BloomBlockTest(pm.bloom.d_words, pm.bloom.num_blocks, ph))) {
                    skip = true;
                    ++my_pruned_cnt;
                }
            }
        }
        if (!skip) {
            if constexpr (kDedup) {
                for (uint64_t pos = ph & pm.cap_mask;; pos = (pos + 1ULL) & pm.cap_mask) {
                    const JoinHashSlot16 sl = ht[pos];
                    if (sl.hash64 == 0ULL) break;
                    if (sl.hash64 == ph) {
                        const uint64_t bo = static_cast<uint64_t>(sl.build_row_id);
                        if (LoadCanonicalFixedKey64Fast(bkey0, bo) == probe_k0) {
                            mcnt = 1u;
                            if (pm.join_kind != TQEX_JOIN_ANTI) {
                                emit_row(static_cast<int32_t>(bo), static_cast<int32_t>(prow),
                                         probe_k0, false);
                                ++my_out_cnt;
                            }
                            break;
                        }
                    }
                }
            } else {
                uint32_t head = kEmptyRowId, snext = kNoNextDup;
                if constexpr (kDirBkt) {
                    const JoinHashSlot16 sl = ht[ph & pm.cap_mask];
                    head = sl.build_row_id;
                    snext = sl.next_dup;
                    if (head != kEmptyRowId && snext == kNoNextDup && sl.hash64 != ph) {
                        head = kEmptyRowId;
                    }
                } else {
                    head = LookupOpenAddr(ht, pm.cap_mask, ph, snext);
                }
                for (uint32_t cur = head; cur != kEmptyRowId;
                     cur = (cur == head) ? snext : pm.dup_next[cur]) {
                    if constexpr (kDirBkt) {
                        if (pm.dir_hashes[cur] != ph) continue;
                    }
                    const uint64_t bo = pm.brow_map ? static_cast<uint64_t>(pm.brow_map[cur])
                                                    : static_cast<uint64_t>(cur);
                    if (LoadCanonicalFixedKey64Fast(bkey0, bo) != probe_k0) continue;
                    ++mcnt;
                    if (pm.join_kind != TQEX_JOIN_ANTI) {
                        emit_row(static_cast<int32_t>(bo), static_cast<int32_t>(prow),
                                 probe_k0, false);
                        ++my_out_cnt;
                    }
                    if (pm.join_kind == TQEX_JOIN_SEMI || pm.join_kind == TQEX_JOIN_ANTI) break;
                }
            }
        }
        if (mcnt == 0u && (pm.join_kind == TQEX_JOIN_LEFT || pm.join_kind == TQEX_JOIN_ANTI)) {
            emit_row(-1, static_cast<int32_t>(prow), probe_k0, p_null);
            ++my_out_cnt;
        }
    }

    if constexpr (!kGrouped) {
        (void)gkey0; (void)gkey0_tbl; (void)gkey0_same_as_probe;
        (void)zm_smem_slots; (void)zm_smem_off;
        (void)s_keys; (void)s_rep0; (void)s_rep1; (void)s_spec_claim; (void)s_agg;
        (void)has_last; (void)last_null; (void)last_is_smem; (void)last_slot; (void)last_key;
        (void)flush_reg_group;
        __syncthreads();
        auto *s_red_lo = reinterpret_cast<uint64_t *>(s_dyn_raw);
        auto *s_red_hi = reinterpret_cast<int64_t *>(s_red_lo + kBlockThreads);
        #pragma unroll
        for (uint32_t a = 0u; a < kMaxAggs; ++a) {
            if (a >= na) break;
            const auto &as = agg_spec[a];
            s_red_lo[tid] = reg_acc[a].count;
            __syncthreads();
            for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                if (tid < st) s_red_lo[tid] += s_red_lo[tid + st];
                __syncthreads();
            }
            const uint64_t tot_cnt = s_red_lo[0];
            __syncthreads();
            if (tot_cnt == 0ULL) continue;
            if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR || as.agg_op == TQEX_GAGG_OP_COUNT) {
                if (tid == 0u) {
                    atomicAdd(reinterpret_cast<U64 *>(&pm.agg.states[a].count),
                              static_cast<U64>(tot_cnt));
                }
                continue;
            }
            if (as.agg_op == TQEX_GAGG_OP_SUM_I128) {
                s_red_lo[tid] = reg_acc[a].val_lo;
                s_red_hi[tid] = reg_acc[a].val_hi;
                __syncthreads();
                for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                    if (tid < st) {
                        const uint64_t nlo = s_red_lo[tid] + s_red_lo[tid + st];
                        s_red_hi[tid] += s_red_hi[tid + st] + ((nlo < s_red_lo[tid]) ? 1LL : 0LL);
                        s_red_lo[tid] = nlo;
                    }
                    __syncthreads();
                }
                if (tid == 0u) {
                    ZeroMatAggSlot merged{s_red_lo[0], s_red_hi[0], tot_cnt};
                    MergeOneZeroMatSlotToGlobal(as, merged, pm.agg.states[a]);
                }
                __syncthreads();
            } else if (as.agg_op == TQEX_GAGG_OP_SUM_F64 || as.agg_op == TQEX_GAGG_OP_AVG) {
                s_red_lo[tid] = reg_acc[a].val_lo;
                s_red_hi[tid] = (reg_acc[a].count > 0ULL) ? 1LL : 0LL;
                __syncthreads();
                for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                    if (tid < st && s_red_hi[tid + st] != 0LL) {
                        if (s_red_hi[tid] == 0LL) {
                            s_red_lo[tid] = s_red_lo[tid + st];
                            s_red_hi[tid] = 1LL;
                        } else {
                            const double d = tqex_semantics::CanonicalizeF64(
                                tqex_semantics::BitsToDouble(s_red_lo[tid]) +
                                tqex_semantics::BitsToDouble(s_red_lo[tid + st]));
                            s_red_lo[tid] = tqex_semantics::DoubleToBits(d);
                        }
                    }
                    __syncthreads();
                }
                if (tid == 0u && s_red_hi[0] != 0LL) {
                    ZeroMatAggSlot merged{s_red_lo[0], 0LL, tot_cnt};
                    MergeOneZeroMatSlotToGlobal(as, merged, pm.agg.states[a]);
                }
                __syncthreads();
            } else {
                const bool is_min = (as.agg_op == TQEX_GAGG_OP_MIN);
                s_red_lo[tid] = reg_acc[a].val_lo;
                s_red_hi[tid] = (reg_acc[a].count > 0ULL) ? 1LL : 0LL;
                __syncthreads();
                for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                    if (tid < st && s_red_hi[tid + st] != 0LL) {
                        if (s_red_hi[tid] == 0LL ||
                            (is_min ? (s_red_lo[tid + st] < s_red_lo[tid])
                                    : (s_red_lo[tid + st] > s_red_lo[tid]))) {
                            s_red_lo[tid] = s_red_lo[tid + st];
                            s_red_hi[tid] = 1LL;
                        }
                    }
                    __syncthreads();
                }
                if (tid == 0u && s_red_hi[0] != 0LL) {
                    ZeroMatAggSlot merged{s_red_lo[0], 0LL, tot_cnt};
                    MergeOneZeroMatSlotToGlobal(as, merged, pm.agg.states[a]);
                }
                __syncthreads();
            }
        }
    } else {
        flush_reg_group();
        __syncthreads();
        if (zm_smem_slots > 0u) {
            const uint32_t total = zm_smem_slots + 2u;
            for (uint32_t slot = tid; slot < total; slot += kBlockThreads) {
                bool occ = false;
                bool is_null = false;
                uint64_t k0 = 0ULL;
                if (slot < zm_smem_slots) {
                    k0 = s_keys[slot];
                    occ = (k0 != kSmemEmptyKey);
                } else if (slot == zm_smem_slots) {
                    occ = (s_spec_claim[0] != 0u);
                    k0 = kSmemEmptyKey;
                } else {
                    occ = (s_spec_claim[1] != 0u);
                    is_null = true;
                }
                if (!occ) continue;
                const int32_t rids[2] = {s_rep0[slot], s_rep1[slot]};
                uint32_t gid = 0u;
                if (!LookupOrInsertZeroMatInlineKey0(pm.agg, k0, is_null, rids, gid)) continue;
                ZeroMatAggSlot *dst = pm.agg.states + static_cast<size_t>(gid) * na;
                const ZeroMatAggSlot *src = s_agg + static_cast<size_t>(slot) * na;
                #pragma unroll
                for (uint32_t a = 0u; a < kMaxAggs; ++a) {
                    if (a < na) MergeOneZeroMatSlotToGlobal(agg_spec[a], src[a], dst[a]);
                }
            }
        }
        __syncthreads();
    }

    auto *s_red = reinterpret_cast<uint64_t *>(s_dyn_raw);
    const uint64_t bm = BlockReduceSum256U64(my_out_cnt, s_red);
    if (tid == 0u && bm > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(bm));
    if (pm.bloom.enabled && pm.bloom_pruned) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned_cnt, s_red);
        if (tid == 0u && bp > 0ULL) atomicAdd(pm.bloom_pruned, static_cast<U64>(bp));
    }
}

template <bool kSmem, bool kDirBkt, bool kDedup, bool kGrouped>
inline void LaunchCoreProbeFastZeroMatByAggs(
    uint32_t pg, size_t dyn_smem, hipStream_t st, const CoreProbeParams &pm,
    const JoinFixedKeyView &bkey0, const JoinFixedKeyView &pkey0,
    const JoinFixedKeyView &gkey0, uint8_t gkey0_tbl, uint8_t gkey0_same_as_probe,
    uint32_t zm_smem_slots, uint32_t zm_smem_off) {
    if (pm.agg.num_aggs <= 1u) {
        CoreProbeFastZeroMatKernel<kSmem, kDirBkt, kDedup, kGrouped, 1u>
            <<<pg, kBlockThreads, dyn_smem, st>>>(pm, bkey0, pkey0, gkey0, gkey0_tbl,
                                                  gkey0_same_as_probe, zm_smem_slots, zm_smem_off);
    } else if (pm.agg.num_aggs <= 2u) {
        CoreProbeFastZeroMatKernel<kSmem, kDirBkt, kDedup, kGrouped, 2u>
            <<<pg, kBlockThreads, dyn_smem, st>>>(pm, bkey0, pkey0, gkey0, gkey0_tbl,
                                                  gkey0_same_as_probe, zm_smem_slots, zm_smem_off);
    } else {
        CoreProbeFastZeroMatKernel<kSmem, kDirBkt, kDedup, kGrouped, 4u>
            <<<pg, kBlockThreads, dyn_smem, st>>>(pm, bkey0, pkey0, gkey0, gkey0_tbl,
                                                  gkey0_same_as_probe, zm_smem_slots, zm_smem_off);
    }
}

template <bool kZeroMat>
__global__ void UnmatchedBuildKernel(const uint32_t *bm, uint64_t brows, uint64_t cap,
                                     int32_t *po, int32_t *bo, U64 *wp, ZeroMatAggCtxDev agg) {
    __shared__ uint32_t s_scan[kZeroMat ? 1u : kBlockScanSmemLen]; __shared__ uint64_t s_base;
    __shared__ uint64_t s_red[kZeroMat ? kBlockThreads : 1u];
    __shared__ alignas(16) uint8_t s_zm_raw[kZeroMat ? kZeroMatSmemCacheBytesJ2 : 16u];
    ZeroMatBlockPreAgg zm_pre{};
    if constexpr (kZeroMat) zm_pre.Init(agg, s_zm_raw, kZeroMatSmemCacheBytesJ2);
    uint64_t my_cnt = 0ULL;
    const uint64_t alim = ((brows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t b = bb + threadIdx.x;
        const bool um = (b < brows) && (((bm[b >> 5u] >> (b & 31u)) & 1u) == 0u);
        if constexpr (kZeroMat) {
            if (um) { const int32_t rids[2] = {static_cast<int32_t>(b), -1}; AccumulateZeroMatRow(agg, rids, &zm_pre); ++my_cnt; }
        } else {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(um ? 1u : 0u, s_scan, bt);
            if (threadIdx.x == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(wp, bt)) : 0ULL;
            __syncthreads();
            if (um && s_base + mo < cap) { po[s_base + mo] = -1; bo[s_base + mo] = static_cast<int32_t>(b); }
            __syncthreads();
        }
    }
    if constexpr (kZeroMat) {
        zm_pre.Flush(agg);
        const uint64_t bm_tot = BlockReduceSum256U64(my_cnt, s_red);
        if (threadIdx.x == 0u && bm_tot > 0ULL) atomicAdd(wp, static_cast<U64>(bm_tot));
    }
}
template <bool kZeroMat>
__global__ void AllUnmatchedSideKernel(uint64_t n, bool is_probe, const uint64_t *fmask,
                                       uint64_t max_cap, int32_t *po, int32_t *bo, U64 *wp,
                                       ZeroMatAggCtxDev agg) {
    __shared__ uint32_t s_scan[kZeroMat ? 1u : kBlockScanSmemLen];
    __shared__ uint64_t s_red[kZeroMat ? kBlockThreads : 1u];
    __shared__ uint64_t s_base;
    __shared__ alignas(16) uint8_t s_zm_raw[kZeroMat ? kZeroMatSmemCacheBytesJ2 : 16u];
    ZeroMatBlockPreAgg zm_pre{};
    if constexpr (kZeroMat) zm_pre.Init(agg, s_zm_raw, kZeroMatSmemCacheBytesJ2);
    const uint64_t *eff_mask = kZeroMat ? (is_probe ? agg.global_fmask : nullptr) : fmask;
    uint64_t my_cnt = 0ULL;
    const uint64_t alim = ((n + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t i = bb + threadIdx.x;
        const bool alive = (i < n) && (eff_mask == nullptr || RowIsValid(eff_mask, i));
        const int32_t bi = is_probe ? -1 : static_cast<int32_t>(i);
        const int32_t pi = is_probe ? static_cast<int32_t>(i) : -1;
        if constexpr (kZeroMat) {
            if (alive) {
                const int32_t rids[2] = {bi, pi};
                AccumulateZeroMatRow(agg, rids, &zm_pre);
                ++my_cnt;
            }
        } else if (eff_mask == nullptr) {
            if (alive && i < max_cap) {
                po[i] = pi;
                if (bo) bo[i] = bi;
            }
        } else {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(alive ? 1u : 0u, s_scan, bt);
            if (threadIdx.x == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(wp, bt)) : 0ULL;
            __syncthreads();
            if (alive && s_base + mo < max_cap) {
                po[s_base + mo] = pi;
                if (bo) bo[s_base + mo] = bi;
            }
            __syncthreads();
        }
    }
    if constexpr (kZeroMat) {
        zm_pre.Flush(agg);
        const uint64_t tot = BlockReduceSum256U64(my_cnt, s_red);
        if (threadIdx.x == 0u && tot > 0ULL) atomicAdd(wp, static_cast<U64>(tot));
    }
}
__global__ void PopcountBitmaskKernel(const uint64_t *bits, uint64_t rows, U64 *out_cnt) {
    __shared__ uint64_t s_red[kBlockThreads];
    const uint64_t nw = BitWords(rows);
    uint64_t local = 0ULL;
    TQEX_HJ_GSTRIDE(w, nw) {
        uint64_t word = bits[w];
        const uint64_t rem = rows - (w << 6u);
        if (rem < 64ULL) word &= ((1ULL << rem) - 1ULL);
        local += static_cast<uint64_t>(__popcll(static_cast<U64>(word)));
    }
    const uint64_t tot = BlockReduceSum256U64(local, s_red);
    if (threadIdx.x == 0u && tot > 0ULL) atomicAdd(out_cnt, static_cast<U64>(tot));
}
__global__ void FillAllValidBitsKernel(uint64_t rows, uint64_t *vb) {
    TQEX_HJ_GSTRIDE(w, BitWords(rows)) {
        const uint64_t rem = rows - (w << 6u);
        vb[w] = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
    }
}

// ---------------------------------------------------------------------------
// 7. Hardware-Adaptive L2-Batched J3 Radix-Partitioned Hash Join (Extracted)
// ---------------------------------------------------------------------------
#include "kernels/hash_join/join_partitioned_j3.hpp"

// ---------------------------------------------------------------------------
// 8. Multi-Way Chained Star/Snowflake Pipeline (1..8 Builds, Iterative DFS)
// ---------------------------------------------------------------------------

struct ChainedStageDev {
    const JoinKeyColumnDevice *bkeys, *pkeys;
    const uint8_t *ptbl_idx;
    const JoinHashSlot16 *slots;
    const uint32_t *dup_next;
    uint64_t cap_mask, build_rows;
    uint32_t nk, ndf_mask;
    int32_t join_kind;
    JoinBloomDev bloom;
    const InlineExprBundle *res_expr;
};
__device__ inline uint64_t HashChainedStage(const ChainedStageDev &st, const int32_t *rids, bool &nr) {
    uint64_t h = 0x243F6A8885A308D3ULL; nr = false;
    for (uint32_t k = 0u; k < st.nk; ++k) {
        const auto &kc = st.pkeys[k]; const int32_t r = rids[st.ptbl_idx[k]];
        const bool ok = (r >= 0) && KeyRowIsValid(kc, static_cast<uint64_t>(r));
        if (!ok) {
            if (!(kc.is_not_distinct_from || IsNotDistinctFromBit(st.ndf_mask, k))) { nr = true; return 0ULL; }
            h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ k);
        } else h = CombineHash64(h, HashSingleKeyValue(kc, static_cast<uint64_t>(r)));
    }
    return (h == 0ULL) ? 1ULL : h;
}
__device__ inline bool VerifyChainedStage(const ChainedStageDev &st, uint64_t brow, const int32_t *rids) {
    for (uint32_t k = 0u; k < st.nk; ++k) {
        const auto &bc = st.bkeys[k], &pc = st.pkeys[k]; const int32_t pr = rids[st.ptbl_idx[k]];
        const bool bv = KeyRowIsValid(bc, brow);
        const bool pv = (pr >= 0) && KeyRowIsValid(pc, static_cast<uint64_t>(pr));
        if (!bv || !pv) {
            if ((bc.is_not_distinct_from || pc.is_not_distinct_from || IsNotDistinctFromBit(st.ndf_mask, k)) && !bv && !pv) continue;
            return false;
        }
        if (bc.dtype == TQEX_TCR_VARCHAR
                ? !StringsEqualExact(bc.str, brow, pc.str, static_cast<uint64_t>(pr))
                : !FixedKeyValuesEqual(bc, brow, pc, static_cast<uint64_t>(pr))) return false;
    }
    return true;
}

template <bool kZeroMat>
__global__ void ChainedStarProbeKernel(const ChainedStageDev *stages, uint32_t nstages,
                                       uint64_t probe_rows, const MultiTableColDev *cols,
                                       uint64_t max_cap, int32_t *po, int32_t *bo, U64 *wp,
                                       U64 *bpruned, uint32_t *serr, uint32_t *ovf, ZeroMatAggCtxDev agg) {
    __shared__ uint64_t s_p[kBlockThreads];
    __shared__ alignas(16) uint8_t s_zm_raw[kZeroMat ? kZeroMatSmemCacheBytesJ2 : 16u];
    ZeroMatBlockPreAgg zm_pre{};
    if constexpr (kZeroMat) {
        zm_pre.Init(agg, s_zm_raw, kZeroMatSmemCacheBytesJ2);
    }
    const uint64_t alim = ((probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    uint64_t my_zm_matches = 0ULL;
    uint64_t my_pruned_cnt = 0ULL;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t prow = bb + threadIdx.x;
        bool row_active = (prow < probe_rows);
        if constexpr (kZeroMat) {
            if (row_active && agg.global_fmask != nullptr && !RowIsValid(agg.global_fmask, prow)) {
                row_active = false;
            }
        }
        if (row_active) {
            int32_t rids[kMaxTablesInChain];
            for (uint32_t i = 0u; i < kMaxTablesInChain; ++i) rids[i] = -1;
            rids[nstages] = static_cast<int32_t>(prow);
            uint32_t hd[kMaxChainStages], sn[kMaxChainStages], cu[kMaxChainStages], mc[kMaxChainStages];
            uint8_t ent[kMaxChainStages]{};
            auto emit_leaf = [&]() {
                if constexpr (kZeroMat) {
                    AccumulateZeroMatRow(agg, rids, &zm_pre);
                    ++my_zm_matches;
                } else {
                    const uint64_t d = static_cast<uint64_t>(atomicAdd(wp, 1ULL));
                    if (d < max_cap) { po[d] = static_cast<int32_t>(prow); bo[d] = rids[nstages - 1u]; }
                }
            };
            int32_t s = 0;
            while (s >= 0) {
                const auto &st = stages[s];
                if (!ent[s]) {
                    ent[s] = 1u; mc[s] = 0u; hd[s] = kEmptyRowId; sn[s] = kNoNextDup;
                    bool nr = false;
                    const uint64_t h = HashChainedStage(st, rids, nr);
                    if (!nr && st.build_rows > 0ULL) {
                        const int32_t pr0 = rids[st.ptbl_idx[0]];
                        if (st.bloom.enabled && pr0 >= 0 && !BloomPass(st.bloom, st.pkeys, st.nk, static_cast<uint64_t>(pr0), h)) ++my_pruned_cnt;
                        else hd[s] = LookupOpenAddr(st.slots, st.cap_mask, h, sn[s]);
                    }
                    cu[s] = hd[s];
                }
                bool desc = false, anti_kill = false;
                while (cu[s] != kEmptyRowId) {
                    const uint32_t b = cu[s];
                    cu[s] = (b == hd[s]) ? sn[s] : st.dup_next[b];
                    if (!VerifyChainedStage(st, b, rids)) continue;
                    rids[s] = static_cast<int32_t>(b);
                    if (st.res_expr && EvalResidual3Valued(st.res_expr, cols, rids, ovf) != 1) continue;
                    ++mc[s];
                    if (st.join_kind == TQEX_JOIN_ANTI) { anti_kill = true; break; }
                    if (st.join_kind == TQEX_JOIN_SINGLE && mc[s] > 1u) { atomicOr(serr, 1u); s = -1; desc = true; break; }
                    if (st.join_kind == TQEX_JOIN_SEMI) cu[s] = kEmptyRowId;
                    if (static_cast<uint32_t>(s + 1) < nstages) { ++s; ent[s] = 0u; desc = true; break; }
                    emit_leaf();
                }
                if (s < 0) break;
                if (desc) continue;
                if (!anti_kill && mc[s] == 0u &&
                    (st.join_kind == TQEX_JOIN_LEFT || st.join_kind == TQEX_JOIN_ANTI || st.join_kind == TQEX_JOIN_SINGLE)) {
                    mc[s] = 1u; rids[s] = -1;
                    if (static_cast<uint32_t>(s + 1) < nstages) { ++s; ent[s] = 0u; continue; }
                    emit_leaf();
                }
                rids[s] = -1; ent[s] = 0u; --s;
            }
        }
    }
    if constexpr (kZeroMat) {
        zm_pre.Flush(agg);
        const uint64_t bm = BlockReduceSum256U64(my_zm_matches, s_p);
        if (threadIdx.x == 0u && bm > 0ULL) atomicAdd(wp, static_cast<U64>(bm));
    }
    if (bpruned) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned_cnt, s_p);
        if (threadIdx.x == 0u && bp > 0ULL) atomicAdd(bpruned, static_cast<U64>(bp));
    }
}

// ---------------------------------------------------------------------------
// 9. Host Orchestration Helpers (Key Prep, Core & Chained Runs)
// ---------------------------------------------------------------------------

// These arrays are allocated separately and independently aligned. Avoid
// doubling a caller-supplied uint32 count before checking its byte extent.
inline bool AddCoreKeyRegions(size_t &need, size_t count) {
    return AddAligned(need, count, sizeof(JoinKeyColumnDevice)) &&
           AddAligned(need, count, sizeof(JoinKeyColumnDevice));
}

int32_t PrepareStageKeysHost(const TqexTcrTableDesc *btbls, uint32_t sidx, uint32_t nbuilds,
                             const std::vector<uint32_t> &bbase, const TqexTcrTableDesc &ptbl,
                             const TqexJoinPlanDesc &plan, int32_t dev, OwnedTempPool &pool,
                             std::vector<JoinKeyColumnDevice> &bkeys,
                             std::vector<JoinKeyColumnDevice> &pkeys, std::vector<uint8_t> &ptids,
                             std::vector<uint8_t> *tail_ops = nullptr) {
    TQEX_HJ_CHK(plan.num_keys == 0u, TQEX_JOIN_ERR_UNSUPPORTED);
    TQEX_HJ_CHK(!plan.keys, TQEX_JOIN_ERR_INVALID_ARG);
    uint32_t equi_count = plan.num_keys;
    if (plan.num_keys > TQEX_HASH_JOIN_MAX_KEYS) {
        TQEX_HJ_CHK(plan.residual_expr_or_null || plan.bloom_pushdown_or_null, TQEX_JOIN_ERR_UNSUPPORTED);
        size_t bytes = 0u;
        TQEX_HJ_CHK(plan.num_keys > bkeys.max_size() || plan.num_keys > pkeys.max_size() ||
                    plan.num_keys > ptids.max_size() || !AddCoreKeyRegions(bytes, plan.num_keys) ||
                    (nbuilds > 1u && !AddAligned(bytes, plan.num_keys, sizeof(uint8_t))) ||
                    (plan.vram_budget_bytes && bytes > plan.vram_budget_bytes), TQEX_JOIN_ERR_DEVICE_ALLOC);
        if (bytes > tqex_arena_pool::kFastSlotMaxResidentBytes) {
            size_t available = 0u, total = 0u;
            TQEX_HJ_CHK(HipFail(hipMemGetInfo(&available, &total)) || bytes > available,
                        TQEX_JOIN_ERR_DEVICE_ALLOC);
        }
        for (uint32_t k = 0; k < plan.num_keys; ++k) {
            const auto op = plan.keys[k].cmp_op;
            TQEX_HJ_CHK(op > TQEX_JOIN_CMP_NEQ, TQEX_JOIN_ERR_INVALID_ARG);
            TQEX_HJ_CHK(plan.join_kind == TQEX_JOIN_MARK &&
                        (op != TQEX_JOIN_CMP_EQ || plan.keys[k].is_not_distinct_from ||
                         IsNotDistinctFromBit(plan.is_not_distinct_from_mask, k)), TQEX_JOIN_ERR_UNSUPPORTED);
            if (op != TQEX_JOIN_CMP_EQ) --equi_count;
        }
        if (equi_count != plan.num_keys) {
            TQEX_HJ_CHK(!tail_ops || !equi_count || plan.enable_zero_mat_agg_sink, TQEX_JOIN_ERR_UNSUPPORTED);
            tail_ops->resize(plan.num_keys - equi_count);
        }
    }
    const auto &btbl = btbls[sidx];
    bkeys.resize(plan.num_keys); pkeys.resize(plan.num_keys);
    ptids.assign(plan.num_keys, static_cast<uint8_t>(nbuilds));

    uint32_t eq = 0u, next_tail = equi_count;
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        const auto &ks = plan.keys[k];
        TQEX_HJ_CHK(ks.collation_is_non_binary != 0u, TQEX_JOIN_ERR_NON_BINARY_COLLATION);
        const bool is_equi = ks.cmp_op == TQEX_JOIN_CMP_EQ;
        TQEX_HJ_CHK(!is_equi && (!tail_ops || next_tail >= plan.num_keys), TQEX_JOIN_ERR_UNSUPPORTED);
        const uint32_t dst = is_equi ? eq++ : next_tail++;
        if (!is_equi) (*tail_ops)[dst - equi_count] = ks.cmp_op;
        // Resolve the original position before stable partitioning. No bit
        // from the old mask can be applied to a different key after this point.
        const uint8_t ndf = (ks.is_not_distinct_from || IsNotDistinctFromBit(plan.is_not_distinct_from_mask, k)) ? 1u : 0u;
        TqexTcrColumnView bv{}, pv{}; uint8_t tid = static_cast<uint8_t>(nbuilds); uint64_t prows = ptbl.row_count;
        if (ks.has_expr_key) {
            TQEX_HJ_CHK(!ks.build_expr_or_null && !ks.probe_expr_or_null, TQEX_JOIN_ERR_INVALID_ARG);
            if (ks.build_expr_or_null) { const int32_t rc = EvalComputedKeyExpr(btbl, ks.build_expr_or_null, dev, pool, bv); if (rc != TQEX_JOIN_OK) return rc; }
            else { TQEX_HJ_CHK(ks.build_col_idx >= btbl.num_cols || !btbl.cols, TQEX_JOIN_ERR_INVALID_ARG); bv = btbl.cols[ks.build_col_idx]; }
            if (ks.probe_expr_or_null) { const int32_t rc = EvalComputedKeyExpr(ptbl, ks.probe_expr_or_null, dev, pool, pv); if (rc != TQEX_JOIN_OK) return rc; }
            else { TQEX_HJ_CHK(ks.probe_col_idx >= ptbl.num_cols || !ptbl.cols, TQEX_JOIN_ERR_INVALID_ARG); pv = ptbl.cols[ks.probe_col_idx]; }
        } else {
            TQEX_HJ_CHK(ks.build_col_idx >= btbl.num_cols || !btbl.cols, TQEX_JOIN_ERR_INVALID_ARG);
            bv = btbl.cols[ks.build_col_idx];
            if (ks.probe_col_idx < ptbl.num_cols && ptbl.cols) pv = ptbl.cols[ks.probe_col_idx];
            else if (sidx > 0u && ks.probe_col_idx >= ptbl.num_cols) {
                const uint32_t si = ks.probe_col_idx - ptbl.num_cols;
                TQEX_HJ_CHK(si >= bbase[sidx], TQEX_JOIN_ERR_INVALID_ARG);
                uint32_t ow = 0u; while (ow + 1u < sidx && bbase[ow + 1u] <= si) ++ow;
                pv = btbls[ow].cols[si - bbase[ow]]; tid = static_cast<uint8_t>(ow); prows = btbls[ow].row_count;
            } else return TQEX_JOIN_ERR_INVALID_ARG;
        }
        TQEX_HJ_CHK(bv.dtype != pv.dtype, TQEX_JOIN_ERR_INVALID_ARG);
        int32_t rc = BuildJoinKeyColumnDev(bv, btbl.row_count, ndf, pool, bkeys[dst]);
        if (rc != TQEX_JOIN_OK) return rc;
        rc = BuildJoinKeyColumnDev(pv, prows, ndf, pool, pkeys[dst]);
        if (rc != TQEX_JOIN_OK) return rc;
        ptids[dst] = tid;
    }
    return TQEX_JOIN_OK;
}

enum CombinedColumnUse : uint8_t { kNeedsFlat = 1u, kAggPayload = 2u, kRawGroupKey = 4u };

inline void MarkExprReferencedCols(const TqexExprProgramDesc *prog, std::vector<uint8_t> &used,
                                   uint8_t role = kNeedsFlat) {
    if (!prog) return;
    const uint16_t nins = std::min<uint16_t>(prog->num_instructions, TQEX_EXPR_MAX_INSTRUCTIONS);
    for (uint16_t pc = 0u; pc < nins; ++pc) {
        const TqexExprInstr &ins = prog->instructions[pc];
        if (ins.opcode == TQEX_EOP_COLUMN && ins.src0_reg < used.size()) {
            used[ins.src0_reg] |= role;
        }
    }
}

inline void MarkAggReferencedCols(const TqexGroupAggPlanDesc *ap, std::vector<uint8_t> &used) {
    if (!ap) return;
    if (ap->keys != nullptr) {
        const uint32_t nk = std::min<uint32_t>(ap->num_keys, TQEX_GROUPED_AGG_MAX_KEYS);
        for (uint32_t k = 0u; k < nk; ++k) {
            if (ap->keys[k].is_expr != 0u) {
                MarkExprReferencedCols(ap->keys[k].expr_program_or_null, used);
            } else if (ap->keys[k].col_idx < used.size()) {
                used[ap->keys[k].col_idx] |= kRawGroupKey;
            }
        }
    }
    if (ap->aggs != nullptr) {
        const uint32_t na = std::min<uint32_t>(ap->num_aggs, TQEX_GROUPED_AGG_MAX_AGGS);
        for (uint32_t a = 0u; a < na; ++a) {
            if (ap->aggs[a].agg_op == TQEX_GAGG_OP_COUNT_STAR) continue;
            if (ap->aggs[a].has_expr_input != 0u) {
                MarkExprReferencedCols(ap->aggs[a].expr_input_or_null, used, kAggPayload);
            } else if (ap->aggs[a].value_col_idx < used.size()) {
                used[ap->aggs[a].value_col_idx] |= kAggPayload;
            }
        }
    }
}

int32_t BuildCombinedCols(const TqexTcrTableDesc *btbls, uint32_t nbuilds, const TqexTcrTableDesc &ptbl,
                          const std::vector<uint8_t> *mat_mask_or_null, OwnedTempPool &pool,
                          std::vector<TqexTcrColumnView> &fviews, std::vector<uint8_t> &tidxs,
                          std::vector<MultiTableColDev> &dcols) {
    fviews.clear(); tidxs.clear(); dcols.clear();
    size_t flat_idx = 0u;
    auto push = [&](const TqexTcrTableDesc &t, uint8_t tid) -> int32_t {
        TQEX_HJ_CHK(t.num_cols > 0u && !t.cols, TQEX_JOIN_ERR_INVALID_ARG);
        for (uint32_t c = 0u; c < t.num_cols; ++c, ++flat_idx) {
            TqexTcrColumnView fv = t.cols[c];
            if (fv.row_count == 0ULL) fv.row_count = t.row_count;
            const auto role = mat_mask_or_null && flat_idx < mat_mask_or_null->size() ?
                              (*mat_mask_or_null)[flat_idx] : 0u;
            // Raw grouping keys read zero-copy via BuildJoinKeyColumnDev (FlexStr / narrow fixed).
            if (role == kRawGroupKey && fv.storage_kind != TQEX_TCR_STORAGE_FLAT &&
                fv.dtype != TQEX_TCR_I128) {
                fviews.push_back(fv); tidxs.push_back(tid);
                dcols.push_back({tqex_expr::MakeDeviceCol(fv), tid, {}});
                continue;
            }
            // Keep the physical width and byte validity for scalar aggregate inputs.
            if ((role & kNeedsFlat) == 0u && (role & kAggPayload) != 0u &&
                fv.storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF &&
                (!fv.ref_table_rows || fv.ref_table_rows == t.row_count)) {
                tqex_expr::ExprDeviceCol col{};
                if (tqex_expr::ResolveDeviceCol(fv, t.row_count, pool.device, pool.fixed_pins, col) == TQEX_EXPR_OK) {
                    fviews.push_back(fv); tidxs.push_back(tid);
                    dcols.push_back({col, tid, {}});
                    continue;
                }
            }
            if ((role & (kNeedsFlat | kAggPayload)) != 0u && fv.storage_kind != TQEX_TCR_STORAGE_FLAT) {
                const int32_t rc = MaterializeColToFlat(t.cols[c], t.row_count, pool, fv);
                if (rc != TQEX_JOIN_OK) return rc;
            } else if (role == kRawGroupKey && fv.storage_kind != TQEX_TCR_STORAGE_FLAT &&
                       fv.dtype == TQEX_TCR_I128) {
                const int32_t rc = MaterializeColToFlat(t.cols[c], t.row_count, pool, fv);
                if (rc != TQEX_JOIN_OK) return rc;
            }
            fviews.push_back(fv); tidxs.push_back(tid);
            dcols.push_back({tqex_expr::MakeDeviceCol(fv), tid, {}});
        }
        return TQEX_JOIN_OK;
    };
    for (uint32_t s = 0u; s < nbuilds; ++s) { const int32_t rc = push(btbls[s], static_cast<uint8_t>(s)); if (rc != TQEX_JOIN_OK) return rc; }
    return push(ptbl, static_cast<uint8_t>(nbuilds));
}

inline int32_t SelectCoreVariant(const TqexJoinPlanDesc *p, uint64_t brows, bool dedup_build,
                                 int32_t dev) {
    const auto &limits = JoinLimitsForDevice(dev);
    const auto &prof = tqex_hw::GetGpuDeviceProfile(dev);
    if (limits.block_threads && limits.block_threads < kBlockThreads) return TQEX_JOIN_ERR_UNSUPPORTED;
    const uint64_t j1_cap =
        (brows > kJ1OpenAddrMaxRows) ? static_cast<uint64_t>(kJ1SmemSlots) : NextPow2(brows * 2ULL);
    const size_t shared = AlignUp(
        static_cast<size_t>(j1_cap) * sizeof(JoinHashSlot16) +
        kBlockScanSmemLen * sizeof(uint32_t) + kBlockThreads * sizeof(uint64_t) + 64u +
        (p->enable_zero_mat_agg_sink ? kZeroMatSmemCacheBytesJ1 : 16u),
        alignof(JoinHashSlot16));
    const bool broadcast = brows <= kJ1MaxBuildRows && shared <= limits.shared_per_block;
    switch (p->variant_hint) {
    case TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST:
        return broadcast ? TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST : TQEX_JOIN_VARIANT_J2_CHAINED_PROBE;
    case TQEX_JOIN_VARIANT_J2_CHAINED_PROBE:
        return TQEX_JOIN_VARIANT_J2_CHAINED_PROBE;
    case TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED:
        return TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED;
    case TQEX_JOIN_VARIANT_AUTO: {
        if (broadcast) return TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST;
        const uint64_t est = NextPow2(brows * 2ULL) * sizeof(JoinHashSlot16) +
                             (dedup_build ? 0ULL : brows * 4ULL);
        const uint64_t l2_j2_cap = std::max<uint64_t>(prof.l2_cache_bytes * 2ULL, 4ULL << 20);
        const bool exceeds_budget = (p->vram_budget_bytes > 0ULL && est * 2ULL > p->vram_budget_bytes);
        const bool exceeds_l2 = (est > l2_j2_cap && brows >= 2000000ULL);
        return (exceeds_budget || exceeds_l2) ? TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED
                                              : TQEX_JOIN_VARIANT_J2_CHAINED_PROBE;
    }
    default: return TQEX_JOIN_ERR_UNSUPPORTED;
    }
}

int32_t FinishCorePostProbe(const TqexJoinPlanDesc *plan, uint64_t brows, uint64_t prows, uint64_t max_cap,
                            bool track_b, bool need_mvb, const uint32_t *d_bm, const uint8_t *d_mvb,
                            uint32_t *d_u32, U64 *d_u64, const PreparedZeroMatHost &za,
                            const ZeroMatAggCtxDev &agg, TqexJoinResultDesc *res, BumpAlloc &ba, hipStream_t st) {
    if (track_b) {
        if (za.enabled) UnmatchedBuildKernel<true><<<GridFor(brows), kBlockThreads, 0, st>>>(d_bm, brows, max_cap, nullptr, nullptr, d_u64, agg);
        else UnmatchedBuildKernel<false><<<GridFor(brows), kBlockThreads, 0, st>>>(d_bm, brows, max_cap, res->d_probe_row_ids_out, res->d_build_row_ids_out, d_u64, agg);
    }
    if (need_mvb) PackValidNotEqKernel<uint8_t, 0u><<<GridFor(BitWords(prows)), kBlockThreads, 0, st>>>(d_mvb, prows, res->d_mark_valid_bits_out);
    uint32_t hf[4]{}; U64 hc[2]{};
    TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(hf, d_u32, sizeof(hf), hipMemcpyDeviceToHost, st)) ||
                HipFail(hipMemcpyAsync(hc, d_u64, sizeof(hc), hipMemcpyDeviceToHost, st)) || HipFail(hipStreamSynchronize(st)),
                TQEX_JOIN_ERR_KERNEL_LAUNCH);
    const bool bitmask_out = (plan->plan_flags & TQEX_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    res->max_chain_len_observed = hf[1];
    res->bloom_pruned_rows = static_cast<uint64_t>(hc[1]);
    res->out_match_count = (plan->join_kind == TQEX_JOIN_MARK) ? prows : static_cast<uint64_t>(hc[0]);
    TQEX_HJ_CHK(hf[3] != 0u, TQEX_JOIN_ERR_EXPR_OVERFLOW);
    TQEX_HJ_CHK(hf[2] != 0u, TQEX_JOIN_SINGLE_MULTI_MATCH);
    TQEX_HJ_CHK(!za.enabled && !bitmask_out && plan->join_kind != TQEX_JOIN_MARK && res->out_match_count > max_cap,
                TQEX_JOIN_ERR_BUFFER_TOO_SMALL);
    return za.enabled ? FinalizeZeroMatHost(za, agg, res->chained_agg_result_or_null, ba, st) : TQEX_JOIN_OK;
}

int32_t RunEmptyCoreJoin(int32_t variant, const TqexJoinPlanDesc *plan, uint64_t brows, uint64_t prows,
                         uint64_t max_cap, const std::vector<MultiTableColDev> &hcols,
                         PreparedZeroMatHost &za, TqexJoinResultDesc *res, int32_t dev) {
    res->executed_variant = variant;
    const int32_t jk = plan->join_kind;
    const bool bitmask_out = (plan->plan_flags & TQEX_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    const bool has_probe_fmask = (plan->plan_flags & TQEX_JOIN_PLAN_FLAG_PROBE_FILTER_MASK) != 0u;
    const uint64_t *probe_fmask = has_probe_fmask ? res->d_mark_valid_bits_out : nullptr;
    uint64_t *out_bitmask = bitmask_out ? res->d_mark_valid_bits_out : nullptr;
    size_t need = kScratchAlign * 5u;
    TQEX_HJ_CHK(!AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) || !AddZeroMatScratch(za, need), TQEX_JOIN_ERR_DEVICE_ALLOC);
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneFor(need), need, dev);
    TQEX_HJ_CHK(!sc || !sc.Ensure(need, kScratchAlign, dev), TQEX_JOIN_ERR_DEVICE_ALLOC);
    hipStream_t st = sc.stream(); StreamSyncGuard guard(st);
    TQEX_HJ_CHK(!fence.Wait(st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    guard.dirty = true;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_cols = hcols.empty() ? nullptr : ba.Alloc<MultiTableColDev>(hcols.size());
    auto *d_ovf = ba.Alloc<uint32_t>(1u);
    auto *d_cnt = ba.Alloc<U64>(1u);
    TQEX_HJ_CHK((!hcols.empty() && !d_cols) || !d_ovf || !d_cnt, TQEX_JOIN_ERR_DEVICE_ALLOC);
    TQEX_HJ_CHK(!H2DAsync(d_cols, hcols.data(), hcols.size(), st) || !ZeroAsync(d_ovf, 1u, st) ||
                !ZeroAsync(d_cnt, 1u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    ZeroMatAggCtxDev agg{};
    const int32_t zrc = SetupZeroMatDevice(za, d_cols, d_ovf, ba, st, agg);
    if (zrc != TQEX_JOIN_OK) return zrc;

    bool read_d_cnt = false;
    auto emit_side = [&](uint64_t cnt, bool is_probe) -> int32_t {
        if (za.enabled) {
            AllUnmatchedSideKernel<true><<<GridFor(cnt), kBlockThreads, 0, st>>>(
                cnt, is_probe, nullptr, 0ULL, nullptr, nullptr, d_cnt, agg);
            read_d_cnt = true;
        } else {
            const uint64_t *fm = is_probe ? probe_fmask : nullptr;
            const bool need_b = (jk != TQEX_JOIN_SEMI && jk != TQEX_JOIN_ANTI);
            if (fm == nullptr) {
                res->out_match_count = cnt;
                TQEX_HJ_CHK(cnt > max_cap, TQEX_JOIN_ERR_BUFFER_TOO_SMALL);
                TQEX_HJ_CHK(!res->d_probe_row_ids_out || (need_b && !res->d_build_row_ids_out), TQEX_JOIN_ERR_INVALID_ARG);
            } else {
                TQEX_HJ_CHK(max_cap > 0ULL && (!res->d_probe_row_ids_out || (need_b && !res->d_build_row_ids_out)),
                            TQEX_JOIN_ERR_INVALID_ARG);
                read_d_cnt = true;
            }
            AllUnmatchedSideKernel<false><<<GridFor(cnt), kBlockThreads, 0, st>>>(
                cnt, is_probe, fm, max_cap, res->d_probe_row_ids_out, res->d_build_row_ids_out, d_cnt, agg);
        }
        return TQEX_JOIN_OK;
    };
    if (brows == 0ULL && prows > 0ULL) {
        if (jk == TQEX_JOIN_MARK) {
            TQEX_HJ_CHK(!res->d_mark_values_out, TQEX_JOIN_ERR_INVALID_ARG);
            TQEX_HJ_CHK(!ZeroAsync(res->d_mark_values_out, prows, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            if (res->d_mark_valid_bits_out) FillAllValidBitsKernel<<<GridFor(BitWords(prows)), kBlockThreads, 0, st>>>(prows, res->d_mark_valid_bits_out);
            res->out_match_count = prows;
        } else if (bitmask_out) {
            if (jk == TQEX_JOIN_SEMI) {
                TQEX_HJ_CHK(!ZeroAsync(out_bitmask, BitWords(prows), st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
                res->out_match_count = 0ULL;
            } else if (probe_fmask != nullptr) {
                PopcountBitmaskKernel<<<GridFor(BitWords(prows)), kBlockThreads, 0, st>>>(out_bitmask, prows, d_cnt);
                read_d_cnt = true;
            } else {
                FillAllValidBitsKernel<<<GridFor(BitWords(prows)), kBlockThreads, 0, st>>>(prows, out_bitmask);
                res->out_match_count = prows;
            }
        } else if (jk == TQEX_JOIN_LEFT || jk == TQEX_JOIN_FULL || jk == TQEX_JOIN_ANTI || jk == TQEX_JOIN_SINGLE) {
            const int32_t rc = emit_side(prows, true); if (rc != TQEX_JOIN_OK) return rc;
        }
    } else if (prows == 0ULL && brows > 0ULL && (jk == TQEX_JOIN_RIGHT || jk == TQEX_JOIN_FULL)) {
        const int32_t rc = emit_side(brows, false); if (rc != TQEX_JOIN_OK) return rc;
    }
    uint32_t hovf = 0u;
    U64 hcnt = 0ULL;
    TQEX_HJ_CHK(HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(&hovf, d_ovf, sizeof(uint32_t), hipMemcpyDeviceToHost, st)) ||
                (read_d_cnt && HipFail(hipMemcpyAsync(&hcnt, d_cnt, sizeof(U64), hipMemcpyDeviceToHost, st))) ||
                HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    if (read_d_cnt) res->out_match_count = static_cast<uint64_t>(hcnt);
    TQEX_HJ_CHK(hovf != 0u, TQEX_JOIN_ERR_EXPR_OVERFLOW);
    TQEX_HJ_CHK(!za.enabled && !bitmask_out && jk != TQEX_JOIN_MARK && res->out_match_count > max_cap,
                TQEX_JOIN_ERR_BUFFER_TOO_SMALL);
    const int32_t frc = za.enabled ? FinalizeZeroMatHost(za, agg, res->chained_agg_result_or_null, ba, st) : TQEX_JOIN_OK;
    guard.dirty = frc != TQEX_JOIN_OK;
    return frc;
}

#include "kernels/hash_join/join_probe_reduce.hpp"

int32_t ExecuteCoreJ1J2J3(int32_t variant, const TqexJoinPlanDesc *plan, uint64_t brows, uint64_t prows,
                          uint64_t max_cap, const std::vector<JoinKeyColumnDevice> &hb,
                          const std::vector<JoinKeyColumnDevice> &hp, const std::vector<uint8_t> &tail_ops,
                          const InlineExprBundle *hres,
                          const std::vector<MultiTableColDev> &hcols, PreparedZeroMatHost &za,
                          TqexJoinResultDesc *res, int32_t dev) {
    res->executed_variant = variant;
    TQEX_HJ_CHK(tail_ops.size() >= plan->num_keys, TQEX_JOIN_ERR_INVALID_ARG);
    const uint32_t tail_count = static_cast<uint32_t>(tail_ops.size());
    const bool is_j3 = (variant == TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED);
    const bool use_smem = (variant == TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST);
    const bool dir_bkt = use_smem && (brows > kJ1OpenAddrMaxRows);
    const bool can_dedup_kind =
        (plan->join_kind == TQEX_JOIN_SEMI || plan->join_kind == TQEX_JOIN_ANTI ||
         plan->join_kind == TQEX_JOIN_MARK);
    const bool dedup_build = can_dedup_kind && !hres && tail_count == 0u && !dir_bkt;
    const bool bitmask_out = (plan->plan_flags & TQEX_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    const bool has_probe_fmask = (plan->plan_flags & TQEX_JOIN_PLAN_FLAG_PROBE_FILTER_MASK) != 0u;
    const uint64_t *probe_fmask = has_probe_fmask ? res->d_mark_valid_bits_out : nullptr;
    uint64_t *out_bitmask = bitmask_out ? res->d_mark_valid_bits_out : nullptr;
    const bool track_b = (plan->join_kind == TQEX_JOIN_RIGHT || plan->join_kind == TQEX_JOIN_FULL);
    const size_t bbw = track_b ? static_cast<size_t>((brows + 31ULL) >> 5u) : 0u;
    const bool need_mvb = (plan->join_kind == TQEX_JOIN_MARK && res->d_mark_valid_bits_out != nullptr);
    const uint32_t pbits = is_j3 ? ChooseJ3PartBits(plan, brows, dedup_build, dev) : 0u;
    const uint32_t nparts = is_j3 ? (1u << pbits) : 0u;
    const uint32_t b_hist_blks = is_j3 ? ChooseJ3HistBlocks(brows, dev) : 0u;
    const uint32_t p_hist_blks = is_j3 ? ChooseJ3HistBlocks(prows, dev) : 0u;
    const uint32_t equi_nk = plan->num_keys - tail_count;
    const size_t b_hist_n = is_j3 ? (static_cast<size_t>(nparts) * b_hist_blks + 1u) : 0u;
    const size_t p_hist_n = is_j3 ? (static_cast<size_t>(nparts) * p_hist_blks + 1u) : 0u;
    const size_t max_hist_n = std::max(b_hist_n, p_hist_n);
    const bool j3_need_inactive = is_j3 && J3ProbeCanHaveInactive(plan, hp, equi_nk, tail_count);
    const bool j3_cache_hashes = is_j3 && J3ShouldCacheHashes(plan, hb, hp, equi_nk, brows, prows);
    const uint64_t ht_cap = is_j3 ? 0ULL : (dir_bkt ? static_cast<uint64_t>(kJ1SmemSlots) : NextPow2(brows * 2ULL));
    size_t scan_tb = 0u;
    if (is_j3) {
        size_t scan_tb_b = 0u, scan_tb_p = 0u;
        TQEX_HJ_CHK(HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_tb_b, static_cast<const uint32_t *>(nullptr),
                                                        static_cast<uint32_t *>(nullptr), b_hist_n, nullptr)) ||
                    HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_tb_p, static_cast<const uint32_t *>(nullptr),
                                                        static_cast<uint32_t *>(nullptr), p_hist_n, nullptr)),
                    TQEX_JOIN_ERR_KERNEL_LAUNCH);
        scan_tb = std::max<size_t>(256u, std::max(scan_tb_b, scan_tb_p));
    }
    size_t need = kScratchAlign * 16u;
    TQEX_HJ_CHK(!AddCoreKeyRegions(need, plan->num_keys) ||
                (tail_count && !AddAligned(need, tail_count, sizeof(uint8_t))) ||
                (track_b && !AddAligned(need, bbw, sizeof(uint32_t))) ||
                (hres && !AddAligned(need, 1u, sizeof(InlineExprBundle))) ||
                !AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) ||
                (need_mvb && !AddAligned(need, prows, 1u)) || !AddZeroMatScratch(za, need),
                TQEX_JOIN_ERR_DEVICE_ALLOC);
    if (!is_j3) {
        TQEX_HJ_CHK(!AddAligned(need, ht_cap, sizeof(JoinHashSlot16)) ||
                    (!dedup_build && !AddAligned(need, brows, sizeof(uint32_t))) ||
                    (dir_bkt && !AddAligned(need, brows, sizeof(uint64_t))),
                    TQEX_JOIN_ERR_DEVICE_ALLOC);
    } else {
        const auto &prof = tqex_hw::GetGpuDeviceProfile(dev);
        const uint64_t avg_part_slots = J3PartSlotsFor((brows + nparts - 1ULL) / nparts);
        const size_t wave_hint = static_cast<size_t>(std::min<uint64_t>(
            std::max<uint64_t>(avg_part_slots * sizeof(J3ChainSlot8) * 4ULL, prof.L2PartitionTargetBytes()),
            static_cast<uint64_t>(brows) * 16ULL + (16ULL << 20)));
        size_t phase1_tmp = 0u;
        TQEX_HJ_CHK(!AddAligned(phase1_tmp, max_hist_n, sizeof(uint32_t)) ||
                    !AddAligned(phase1_tmp, max_hist_n, sizeof(uint32_t)) ||
                    !AddAligned(phase1_tmp, nparts + 1u, sizeof(uint32_t)) ||
                    !AddAligned(phase1_tmp, nparts + 1u, sizeof(uint32_t)) ||
                    !AddAligned(phase1_tmp, scan_tb, 1u) ||
                    (j3_cache_hashes &&
                     !AddAligned(phase1_tmp, static_cast<size_t>(std::max(brows, prows)), sizeof(uint64_t))),
                    TQEX_JOIN_ERR_DEVICE_ALLOC);
        TQEX_HJ_CHK(!AddAligned(need, brows, sizeof(J3PartEntry)) ||
                    !AddAligned(need, prows, sizeof(J3PartEntry)) ||
                    (j3_need_inactive && !AddAligned(need, prows, 1u)) ||
                    !AddAligned(need, nparts, sizeof(J3WavePartDesc)) ||
                    (j3_need_inactive && !AddAligned(need, 1u, sizeof(uint32_t))) ||
                    !AddAligned(need, std::max(phase1_tmp, wave_hint), 1u),
                    TQEX_JOIN_ERR_DEVICE_ALLOC);
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneFor(need), need, dev);
    TQEX_HJ_CHK(!sc, TQEX_JOIN_ERR_DEVICE_ALLOC);
    const size_t base_need = need;
    auto reduction = (tail_count || is_j3 || bitmask_out || has_probe_fmask || dedup_build) ? ProbeReduction{} :
        PlanProbeReduction(variant, *plan, *res, za, hcols, hb, brows, prows, ht_cap,
                           JoinLimitsForDevice(dev), sc.d_cap(), need);
    // Optional growth may race another user of the device. Re-establish the
    // original workspace and run ordinary exact probing if it is unavailable.
    if (need > sc.d_cap() && !sc.Ensure(need, kScratchAlign, dev)) {
        reduction = {};
        need = base_need;
    }
    TQEX_HJ_CHK(!sc.Ensure(need, kScratchAlign, dev), TQEX_JOIN_ERR_DEVICE_ALLOC);
    OwnedTempPool fb(dev); // Outlive the consuming stream guard even on error.
    hipStream_t st = sc.stream(); StreamSyncGuard guard(st);
    TQEX_HJ_CHK(!fence.Wait(st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_bk = ba.Alloc<JoinKeyColumnDevice>(plan->num_keys), *d_pk = ba.Alloc<JoinKeyColumnDevice>(plan->num_keys);
    auto *d_tail_ops = tail_count ? ba.Alloc<uint8_t>(tail_count) : nullptr;
    TQEX_HJ_CHK(tail_count && !d_tail_ops, TQEX_JOIN_ERR_DEVICE_ALLOC);
    auto *d_bm = track_b ? ba.Alloc<uint32_t>(bbw) : nullptr;
    auto *d_re = hres ? ba.Alloc<InlineExprBundle>(1u) : nullptr;
    auto *d_cols = hcols.empty() ? nullptr : ba.Alloc<MultiTableColDev>(hcols.size());
    auto *d_mvb = need_mvb ? ba.Alloc<uint8_t>(prows) : nullptr;
    auto *d_u32 = ba.Alloc<uint32_t>(4u); auto *d_u64 = ba.Alloc<U64>(2u);
    TQEX_HJ_CHK(!d_bk || !d_pk || !d_u32 || !d_u64 || (track_b && !d_bm) || (hres && !d_re) ||
                (!hcols.empty() && !d_cols) || (need_mvb && !d_mvb), TQEX_JOIN_ERR_DEVICE_ALLOC);
    TQEX_HJ_CHK(!H2DAsync(d_bk, hb.data(), plan->num_keys, st) || !H2DAsync(d_pk, hp.data(), plan->num_keys, st) ||
                !H2DAsync(d_tail_ops, tail_ops.data(), tail_count, st) ||
                (hres && !H2DAsync(d_re, hres, 1u, st)) || !H2DAsync(d_cols, hcols.data(), hcols.size(), st) ||
                !ZeroAsync(d_u32, 4u, st) || !ZeroAsync(d_u64, 2u, st) || (track_b && !ZeroAsync(d_bm, bbw, st)),
                TQEX_JOIN_ERR_KERNEL_LAUNCH);
    ZeroMatAggCtxDev agg{};
    const int32_t zrc = SetupZeroMatDevice(za, d_cols, d_u32 + 3u, ba, st, agg);
    if (zrc != TQEX_JOIN_OK) return zrc;

    CoreProbeParams pm{d_bk, d_pk, plan->num_keys - tail_count, tail_count ? 0u : plan->is_not_distinct_from_mask, plan->join_kind,
                       brows, prows, 0ULL, max_cap, nullptr, nullptr, nullptr, d_bm, d_u32,
                       MakeBloomDev(plan->bloom_pushdown_or_null), d_re, d_cols, nullptr, nullptr,
                       res->d_probe_row_ids_out, res->d_build_row_ids_out, res->d_mark_values_out,
                       d_mvb, d_u64, d_u64 + 1u, d_u32 + 2u, d_u32 + 3u, agg, d_tail_ops, tail_count,
                       probe_fmask, out_bitmask};
    if (!is_j3) {
        auto *d_sl = ba.Alloc<JoinHashSlot16>(ht_cap);
        auto *d_dn = dedup_build ? nullptr : ba.Alloc<uint32_t>(brows);
        auto *d_dh = dir_bkt ? ba.Alloc<uint64_t>(brows) : nullptr;
        TQEX_HJ_CHK(!d_sl || (!dedup_build && !d_dn) || (dir_bkt && !d_dh), TQEX_JOIN_ERR_DEVICE_ALLOC);
        if (dedup_build) {
            TQEX_HJ_CHK(!ZeroAsync(d_sl, ht_cap, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            BuildHTDedupKernel<<<GridFor(brows), kBlockThreads, 0, st>>>(d_bk, pm.nk, pm.ndf_mask, brows, d_sl, ht_cap - 1ULL, d_u32);
            FinalizeHTDedupKernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(d_sl, ht_cap, d_u32 + 1u);
        } else {
            InitHashSlotsKernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(d_sl, ht_cap);
            if (dir_bkt) BuildHTKernel<true><<<GridFor(brows), kBlockThreads, 0, st>>>(d_bk, pm.nk, pm.ndf_mask, brows, d_sl, ht_cap - 1ULL, d_dn, d_dh, d_u32);
            else BuildHTKernel<false><<<GridFor(brows), kBlockThreads, 0, st>>>(d_bk, pm.nk, pm.ndf_mask, brows, d_sl, ht_cap - 1ULL, d_dn, nullptr, d_u32);
            FinalizeHTSlotsKernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(d_sl, ht_cap, d_dn, d_dh, d_u32 + 1u);
        }
        pm.slots = d_sl; pm.cap_mask = ht_cap - 1ULL; pm.dup_next = d_dn; pm.dir_hashes = d_dh;
        const auto &core_prof = tqex_hw::GetGpuDeviceProfile(dev);
        const auto &core_lim = JoinLimitsForDevice(dev);
        const uint32_t persist_grid = std::max<uint32_t>(1u, core_prof.multiprocessor_count * 4u);
        const uint32_t pg = za.enabled ? std::min<uint32_t>(GridFor(prows), persist_grid) : GridFor(prows);
        const size_t ht_smem_bytes = use_smem ? static_cast<size_t>(ht_cap) * sizeof(JoinHashSlot16) : 0u;
        const size_t core_dyn_smem =
            ht_smem_bytes + (za.enabled ? static_cast<size_t>(use_smem ? kZeroMatSmemCacheBytesJ1 : kZeroMatSmemCacheBytesJ2) : 0u);

        bool can_fast_zm = false;
        if (!reduction.stripes && za.enabled && pm.nk == 1u && tail_count == 0u && !hres &&
            pm.ndf_mask == 0u && hb[0].is_not_distinct_from == 0u && hp[0].is_not_distinct_from == 0u &&
            IsFixed64JoinKeyDType(hb[0].dtype) && IsFixed64JoinKeyDType(hp[0].dtype) &&
            (plan->join_kind == TQEX_JOIN_INNER || plan->join_kind == TQEX_JOIN_SEMI ||
             plan->join_kind == TQEX_JOIN_ANTI || plan->join_kind == TQEX_JOIN_LEFT) &&
            za.nk <= 1u && za.na >= 1u && za.na <= 4u &&
            (za.nk == 0u || (za.keys[0].is_expr == 0u && IsFixed64JoinKeyDType(za.rkcols[0].dtype)))) {
            can_fast_zm = true;
            for (uint32_t a = 0u; a < za.na; ++a) {
                const auto &as = za.aggs[a];
                if (as.has_fmask != 0u) { can_fast_zm = false; break; }
                if (as.agg_op != TQEX_GAGG_OP_COUNT_STAR) {
                    if (as.in_dt == TQEX_TCR_I128 || as.in_dt == TQEX_TCR_VARCHAR) {
                        can_fast_zm = false; break;
                    }
                    if (as.has_expr != 0u && as.fast_expr_kind == kZmFastExprNone) {
                        can_fast_zm = false; break;
                    }
                }
            }
        }

        if (reduction.stripes) {
            const int32_t rc = RunProbeReduction(pm, reduction, use_smem, ba, st);
            if (rc != TQEX_JOIN_OK) return rc;
        } else if (can_fast_zm) {
            const JoinFixedKeyView bkey0 = MakeJoinFixedKeyView(hb[0]);
            const JoinFixedKeyView pkey0 = MakeJoinFixedKeyView(hp[0]);
            const JoinFixedKeyView gkey0 =
                (za.nk == 1u) ? MakeJoinFixedKeyView(za.rkcols[0]) : JoinFixedKeyView{};
            const uint8_t gkey0_tbl = (za.nk == 1u) ? za.rktbl[0] : 0u;
            const uint8_t gkey0_same_as_probe =
                (za.nk == 1u && gkey0_tbl == 1u &&
                 za.rkcols[0].data == hp[0].data && za.rkcols[0].dtype == hp[0].dtype &&
                 za.rkcols[0].fixed_width == hp[0].fixed_width &&
                 za.rkcols[0].valid_bits == hp[0].valid_bits &&
                 za.rkcols[0].valid_u8 == hp[0].valid_u8 &&
                 za.rkcols[0].valid_is_u8 == hp[0].valid_is_u8) ? 1u : 0u;
            const uint32_t smem_cap = core_lim.shared_per_block ? core_lim.shared_per_block : 49152u;
            const uint32_t zm_off = Align16U32(static_cast<uint32_t>(ht_smem_bytes));
            uint32_t zm_slots = 0u;
            size_t fast_dyn_smem = 0u;
            if (za.nk == 1u) {
                const uint32_t max_avail = (smem_cap > zm_off + 256u) ? (smem_cap - zm_off - 256u) : 0u;
                const uint32_t pref_cap = use_smem ? 8192u : 12288u;
                const uint32_t budget = std::min(max_avail, pref_cap);
                for (uint32_t s = 128u; s >= 16u; s >>= 1u) {
                    if (ZeroMatFastSmemBytes(s, za.na) <= budget) { zm_slots = s; break; }
                }
                fast_dyn_smem = std::max<size_t>(
                    static_cast<size_t>(zm_off) + ZeroMatFastSmemBytes(zm_slots, za.na),
                    kBlockThreads * sizeof(uint64_t));
            } else {
                fast_dyn_smem = std::max<size_t>(ht_smem_bytes, kBlockThreads * 2u * sizeof(uint64_t));
            }
            const uint32_t fast_grid =
                std::min<uint32_t>(GridFor(prows), std::max<uint32_t>(1u, core_prof.multiprocessor_count * 8u));
            if (za.nk == 1u) {
                if (dedup_build) {
                    if (use_smem) LaunchCoreProbeFastZeroMatByAggs<true, false, true, true>(fast_grid, fast_dyn_smem, st, pm, bkey0, pkey0, gkey0, gkey0_tbl, gkey0_same_as_probe, zm_slots, zm_off);
                    else LaunchCoreProbeFastZeroMatByAggs<false, false, true, true>(fast_grid, fast_dyn_smem, st, pm, bkey0, pkey0, gkey0, gkey0_tbl, gkey0_same_as_probe, zm_slots, zm_off);
                } else if (use_smem && dir_bkt) {
                    LaunchCoreProbeFastZeroMatByAggs<true, true, false, true>(fast_grid, fast_dyn_smem, st, pm, bkey0, pkey0, gkey0, gkey0_tbl, gkey0_same_as_probe, zm_slots, zm_off);
                } else if (use_smem) {
                    LaunchCoreProbeFastZeroMatByAggs<true, false, false, true>(fast_grid, fast_dyn_smem, st, pm, bkey0, pkey0, gkey0, gkey0_tbl, gkey0_same_as_probe, zm_slots, zm_off);
                } else {
                    LaunchCoreProbeFastZeroMatByAggs<false, false, false, true>(fast_grid, fast_dyn_smem, st, pm, bkey0, pkey0, gkey0, gkey0_tbl, gkey0_same_as_probe, zm_slots, zm_off);
                }
            } else {
                if (dedup_build) {
                    if (use_smem) LaunchCoreProbeFastZeroMatByAggs<true, false, true, false>(fast_grid, fast_dyn_smem, st, pm, bkey0, pkey0, gkey0, 0u, 0u, 0u, zm_off);
                    else LaunchCoreProbeFastZeroMatByAggs<false, false, true, false>(fast_grid, fast_dyn_smem, st, pm, bkey0, pkey0, gkey0, 0u, 0u, 0u, zm_off);
                } else if (use_smem && dir_bkt) {
                    LaunchCoreProbeFastZeroMatByAggs<true, true, false, false>(fast_grid, fast_dyn_smem, st, pm, bkey0, pkey0, gkey0, 0u, 0u, 0u, zm_off);
                } else if (use_smem) {
                    LaunchCoreProbeFastZeroMatByAggs<true, false, false, false>(fast_grid, fast_dyn_smem, st, pm, bkey0, pkey0, gkey0, 0u, 0u, 0u, zm_off);
                } else {
                    LaunchCoreProbeFastZeroMatByAggs<false, false, false, false>(fast_grid, fast_dyn_smem, st, pm, bkey0, pkey0, gkey0, 0u, 0u, 0u, zm_off);
                }
            }
        } else if (prows > 0ULL && !za.enabled && !bitmask_out && !dedup_build && !hres && tail_count == 0u &&
                   pm.nk == 1u && pm.ndf_mask == 0u && !pm.prow_map && !pm.brow_map &&
                   hb[0].is_not_distinct_from == 0u && hp[0].is_not_distinct_from == 0u &&
                   IsFixed64JoinKeyDType(hb[0].dtype) && hb[0].dtype == hp[0].dtype &&
                   (plan->join_kind == TQEX_JOIN_INNER || plan->join_kind == TQEX_JOIN_LEFT)) {
            const JoinFixedKeyView bkey0 = MakeJoinFixedKeyView(hb[0]), pkey0 = MakeJoinFixedKeyView(hp[0]);
            const uint32_t fast_pgrid = std::min<uint32_t>(GridFor(prows), std::max<uint32_t>(1u, core_prof.multiprocessor_count * 8u));
            if (use_smem && dir_bkt) CoreProbeFastPairsKernel<true, true><<<fast_pgrid, kBlockThreads, ht_smem_bytes, st>>>(pm, bkey0, pkey0);
            else if (use_smem) CoreProbeFastPairsKernel<true, false><<<fast_pgrid, kBlockThreads, ht_smem_bytes, st>>>(pm, bkey0, pkey0);
            else CoreProbeFastPairsKernel<false, false><<<fast_pgrid, kBlockThreads, 0, st>>>(pm, bkey0, pkey0);
        } else if (dedup_build) {
            if (use_smem) {
                if (za.enabled) CoreProbeKernel<true, false, true, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
                else if (bitmask_out) CoreProbeKernel<true, false, true, true, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
                else CoreProbeKernel<true, false, true, false, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
            } else {
                if (za.enabled) CoreProbeKernel<false, false, true, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
                else if (bitmask_out) CoreProbeKernel<false, false, true, true, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
                else CoreProbeKernel<false, false, true, false, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
            }
        } else if (use_smem && dir_bkt) {
            if (za.enabled) CoreProbeKernel<true, true, false, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
            else if (bitmask_out) CoreProbeKernel<true, true, false, true, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
            else CoreProbeKernel<true, true, false, false, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
        } else if (use_smem) {
            if (za.enabled) CoreProbeKernel<true, false, false, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
            else if (bitmask_out) CoreProbeKernel<true, false, false, true, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
            else CoreProbeKernel<true, false, false, false, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
        } else {
            if (za.enabled) CoreProbeKernel<false, false, false, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
            else if (bitmask_out) CoreProbeKernel<false, false, false, true, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
            else CoreProbeKernel<false, false, false, false, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm);
        }
    } else {
        const int32_t j3rc = ExecuteCoreJ3Partitioned(
            plan, brows, prows, dedup_build, bitmask_out, za.enabled, j3_need_inactive,
            j3_cache_hashes, pbits, b_hist_blks, p_hist_blks, scan_tb, za, pm, d_u32, d_u64,
            ba, fb, st, dev);
        if (j3rc != TQEX_JOIN_OK) return j3rc;
    }
    const int32_t frc = FinishCorePostProbe(plan, brows, prows, max_cap, track_b, need_mvb, d_bm, d_mvb, d_u32, d_u64, za, agg, res, ba, st);
    guard.dirty = frc != TQEX_JOIN_OK;
    return frc;
}

} // namespace
} // namespace tqex_hash_join_core

// ===========================================================================
// Exported Pure-C ABI Entry Points (abi_version, core_eval, chained_probe)
// ===========================================================================

extern "C" {

uint32_t tqex_hash_join_v2_abi_version_v1(void) { return TQEX_HASH_JOIN_V2_ABI_VERSION; }

int32_t tqex_hash_join_v2_core_eval_v1(const TqexTcrTableDesc *build_table,
                                       const TqexTcrTableDesc *probe_table,
                                       const TqexJoinPlanDesc *plan,
                                       TqexJoinResultDesc *result_inout, int32_t device_id) {
    using namespace tqex_hash_join_core;
    TQEX_HJ_CHK(!build_table || !probe_table || !plan || !result_inout ||
                plan->join_kind < TQEX_JOIN_INNER || plan->join_kind > TQEX_JOIN_SINGLE, TQEX_JOIN_ERR_INVALID_ARG);
    const uint8_t known_flags = TQEX_JOIN_PLAN_FLAG_BITMASK_OUT |
                                TQEX_JOIN_PLAN_FLAG_PROBE_FILTER_MASK |
                                TQEX_JOIN_PLAN_FLAG_BUILD_DEDUP;
    TQEX_HJ_CHK((plan->plan_flags & ~known_flags) != 0u, TQEX_JOIN_ERR_UNSUPPORTED);
    const bool bitmask_out = (plan->plan_flags & TQEX_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    const bool has_probe_fmask = (plan->plan_flags & TQEX_JOIN_PLAN_FLAG_PROBE_FILTER_MASK) != 0u;
    TQEX_HJ_CHK(bitmask_out && (plan->enable_zero_mat_agg_sink != 0u ||
                (plan->join_kind != TQEX_JOIN_SEMI && plan->join_kind != TQEX_JOIN_ANTI)),
                TQEX_JOIN_ERR_UNSUPPORTED);
    TQEX_HJ_CHK(has_probe_fmask && (plan->join_kind == TQEX_JOIN_MARK || plan->enable_zero_mat_agg_sink != 0u),
                TQEX_JOIN_ERR_UNSUPPORTED);
    TQEX_HJ_CHK((bitmask_out || has_probe_fmask) && probe_table->row_count > 0ULL &&
                !result_inout->d_mark_valid_bits_out, TQEX_JOIN_ERR_INVALID_ARG);
    TQEX_HJ_CHK(plan->enable_zero_mat_agg_sink != 0u &&
                plan->join_kind != TQEX_JOIN_INNER && plan->join_kind != TQEX_JOIN_SEMI &&
                plan->join_kind != TQEX_JOIN_ANTI && plan->join_kind != TQEX_JOIN_LEFT,
                TQEX_JOIN_ERR_UNSUPPORTED);
    TQEX_HJ_CHK(build_table->row_count > static_cast<uint64_t>(INT32_MAX) ||
                probe_table->row_count > static_cast<uint64_t>(INT32_MAX), TQEX_JOIN_ERR_UNSUPPORTED);
    result_inout->out_match_count = 0ULL; result_inout->max_chain_len_observed = 0u; result_inout->bloom_pruned_rows = 0ULL;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_JOIN_OK) return drc;

    OwnedTempPool temp_pool(device_id);
    std::vector<JoinKeyColumnDevice> hb, hp; std::vector<uint8_t> ptbl, tail_ops;
    const int32_t krc = PrepareStageKeysHost(build_table, 0u, 1u, {0u, build_table->num_cols},
                                             *probe_table, *plan, device_id, temp_pool, hb, hp, ptbl, &tail_ops);
    if (krc != TQEX_JOIN_OK) return krc;
    const bool can_dedup =
        (plan->join_kind == TQEX_JOIN_SEMI || plan->join_kind == TQEX_JOIN_ANTI ||
         plan->join_kind == TQEX_JOIN_MARK) &&
        !plan->residual_expr_or_null && tail_ops.empty();
    const int32_t variant = SelectCoreVariant(plan, build_table->row_count, can_dedup, device_id);
    if (variant < 0) return variant;

    std::vector<TqexTcrColumnView> cflat; std::vector<uint8_t> ctbl; std::vector<MultiTableColDev> hcols;
    if (plan->residual_expr_or_null || plan->enable_zero_mat_agg_sink) {
        TQEX_HJ_CHK(build_table->num_cols > UINT32_MAX - probe_table->num_cols,
                    TQEX_JOIN_ERR_UNSUPPORTED);
        std::vector<uint8_t> ref_mask(
            static_cast<size_t>(build_table->num_cols) + static_cast<size_t>(probe_table->num_cols), 0u);
        MarkExprReferencedCols(plan->residual_expr_or_null, ref_mask);
        if (plan->enable_zero_mat_agg_sink != 0u) {
            MarkAggReferencedCols(plan->chained_agg_plan_or_null, ref_mask);
        }
        const int32_t crc = BuildCombinedCols(build_table, 1u, *probe_table, &ref_mask, temp_pool, cflat, ctbl, hcols);
        if (crc != TQEX_JOIN_OK) return crc;
    }
    InlineExprBundle hres{}; const InlineExprBundle *hres_p = nullptr;
    if (plan->residual_expr_or_null) {
        hres.prog = *plan->residual_expr_or_null;
        const int32_t rrc = ValidateMultiTableExpr(plan->residual_expr_or_null, cflat, TQEX_TCR_BOOL, hres.meta);
        if (rrc != TQEX_JOIN_OK) return rrc;
        hres_p = &hres;
    }
    PreparedZeroMatHost za;
    const int32_t zrc = PrepareZeroMatHost(plan, result_inout, cflat, ctbl, 2u, temp_pool, za);
    if (zrc != TQEX_JOIN_OK) return zrc;

    const uint64_t max_cap = plan->max_output_pairs ? std::min(plan->max_output_pairs, result_inout->capacity_pairs) : result_inout->capacity_pairs;
    if (!za.enabled && !bitmask_out) {
        TQEX_HJ_CHK(plan->join_kind == TQEX_JOIN_MARK && probe_table->row_count > 0ULL && !result_inout->d_mark_values_out, TQEX_JOIN_ERR_INVALID_ARG);
        const bool need_b_out = (plan->join_kind != TQEX_JOIN_SEMI && plan->join_kind != TQEX_JOIN_ANTI);
        TQEX_HJ_CHK(plan->join_kind != TQEX_JOIN_MARK && max_cap > 0ULL &&
                    (!result_inout->d_probe_row_ids_out || (need_b_out && !result_inout->d_build_row_ids_out)),
                    TQEX_JOIN_ERR_INVALID_ARG);
    }
    const int32_t rc = (build_table->row_count == 0ULL || probe_table->row_count == 0ULL)
               ? RunEmptyCoreJoin(variant, plan, build_table->row_count, probe_table->row_count, max_cap, hcols, za, result_inout, device_id)
               : ExecuteCoreJ1J2J3(variant, plan, build_table->row_count, probe_table->row_count, max_cap,
                                   hb, hp, tail_ops, hres_p, hcols, za, result_inout, device_id);
    if (rc == TQEX_JOIN_OK) temp_pool.preparing = false;
    return rc;
}

int32_t tqex_hash_join_v2_chained_probe_v1(const TqexTcrTableDesc *build_tables,
                                           uint32_t num_build_tables,
                                           const TqexTcrTableDesc *probe_table,
                                           const TqexJoinPlanDesc *stage_plans,
                                           TqexJoinResultDesc *result_inout, int32_t device_id) {
    using namespace tqex_hash_join_core;
    TQEX_HJ_CHK(!build_tables || !probe_table || !stage_plans || !result_inout ||
                num_build_tables == 0u || num_build_tables > kMaxChainStages, TQEX_JOIN_ERR_INVALID_ARG);
    if (num_build_tables == 1u) {
        return tqex_hash_join_v2_core_eval_v1(&build_tables[0], probe_table, &stage_plans[0], result_inout, device_id);
    }
    TQEX_HJ_CHK(probe_table->row_count > static_cast<uint64_t>(INT32_MAX), TQEX_JOIN_ERR_UNSUPPORTED);
    result_inout->out_match_count = 0ULL; result_inout->max_chain_len_observed = 0u;
    result_inout->bloom_pruned_rows = 0ULL; result_inout->executed_variant = TQEX_JOIN_VARIANT_J2_CHAINED_PROBE;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_JOIN_OK) return drc;

    const TqexJoinPlanDesc *agg_sp = &stage_plans[num_build_tables - 1u];
    if (!agg_sp->enable_zero_mat_agg_sink) {
        for (uint32_t s = 0u; s < num_build_tables; ++s) if (stage_plans[s].enable_zero_mat_agg_sink) { agg_sp = &stage_plans[s]; break; }
    }
    if (agg_sp->enable_zero_mat_agg_sink != 0u) {
        for (uint32_t s = 0u; s < num_build_tables; ++s) {
            const int32_t sjk = stage_plans[s].join_kind;
            TQEX_HJ_CHK(sjk != TQEX_JOIN_INNER && sjk != TQEX_JOIN_SEMI &&
                        sjk != TQEX_JOIN_ANTI && sjk != TQEX_JOIN_LEFT,
                        TQEX_JOIN_ERR_UNSUPPORTED);
        }
    }
    OwnedTempPool temp_pool(device_id);
    std::vector<uint32_t> bbase(num_build_tables + 1u, 0u);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        TQEX_HJ_CHK(build_tables[s].num_cols > UINT32_MAX - bbase[s], TQEX_JOIN_ERR_UNSUPPORTED);
        bbase[s + 1u] = bbase[s] + build_tables[s].num_cols;
    }
    TQEX_HJ_CHK(probe_table->num_cols > UINT32_MAX - bbase[num_build_tables], TQEX_JOIN_ERR_UNSUPPORTED);
    std::vector<uint8_t> ref_mask(
        static_cast<size_t>(bbase[num_build_tables]) + static_cast<size_t>(probe_table->num_cols), 0u);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        MarkExprReferencedCols(stage_plans[s].residual_expr_or_null, ref_mask);
    }
    if (agg_sp->enable_zero_mat_agg_sink != 0u) {
        MarkAggReferencedCols(agg_sp->chained_agg_plan_or_null, ref_mask);
    }
    std::vector<TqexTcrColumnView> cflat; std::vector<uint8_t> ctbl; std::vector<MultiTableColDev> hcols;
    const int32_t crc = BuildCombinedCols(build_tables, num_build_tables, *probe_table, &ref_mask, temp_pool, cflat, ctbl, hcols);
    if (crc != TQEX_JOIN_OK) return crc;

    std::vector<std::vector<JoinKeyColumnDevice>> sbk(num_build_tables), spk(num_build_tables);
    std::vector<std::vector<uint8_t>> spt(num_build_tables);
    std::vector<InlineExprBundle> sres; std::vector<int32_t> sres_idx(num_build_tables, -1);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        const auto &sp = stage_plans[s];
        TQEX_HJ_CHK((sp.join_kind != TQEX_JOIN_INNER && sp.join_kind != TQEX_JOIN_LEFT && sp.join_kind != TQEX_JOIN_SEMI &&
                     sp.join_kind != TQEX_JOIN_ANTI && sp.join_kind != TQEX_JOIN_SINGLE) ||
                    build_tables[s].row_count > static_cast<uint64_t>(INT32_MAX), TQEX_JOIN_ERR_UNSUPPORTED);
        const int32_t krc = PrepareStageKeysHost(build_tables, s, num_build_tables, bbase, *probe_table, sp, device_id, temp_pool, sbk[s], spk[s], spt[s]);
        if (krc != TQEX_JOIN_OK) return krc;
        if (sp.residual_expr_or_null) {
            InlineExprBundle b{}; b.prog = *sp.residual_expr_or_null;
            const int32_t rrc = ValidateMultiTableExpr(sp.residual_expr_or_null, cflat, TQEX_TCR_BOOL, b.meta);
            if (rrc != TQEX_JOIN_OK) return rrc;
            sres_idx[s] = static_cast<int32_t>(sres.size()); sres.push_back(b);
        }
    }
    PreparedZeroMatHost za;
    const int32_t zrc = PrepareZeroMatHost(agg_sp, result_inout, cflat, ctbl, num_build_tables + 1u, temp_pool, za);
    if (zrc != TQEX_JOIN_OK) return zrc;
    const uint64_t max_cap = agg_sp->max_output_pairs ? std::min(agg_sp->max_output_pairs, result_inout->capacity_pairs) : result_inout->capacity_pairs;
    TQEX_HJ_CHK(!za.enabled && max_cap > 0ULL && (!result_inout->d_probe_row_ids_out || !result_inout->d_build_row_ids_out), TQEX_JOIN_ERR_INVALID_ARG);

    bool any_empty_inner = (probe_table->row_count == 0ULL);
    if (za.enabled && !any_empty_inner) {
        for (uint32_t s = 0u; s < num_build_tables; ++s) {
            const int32_t sjk = stage_plans[s].join_kind;
            if (build_tables[s].row_count == 0ULL &&
                (sjk == TQEX_JOIN_INNER || sjk == TQEX_JOIN_SEMI)) {
                any_empty_inner = true;
                break;
            }
        }
    }
    if (za.enabled && any_empty_inner) {
        size_t need_empty = kScratchAlign * 4u;
        TQEX_HJ_CHK(!AddAligned(need_empty, hcols.size(), sizeof(MultiTableColDev)) ||
                    !AddZeroMatScratch(za, need_empty), TQEX_JOIN_ERR_DEVICE_ALLOC);
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneFor(need_empty), need_empty, device_id);
        TQEX_HJ_CHK(!sc || !sc.Ensure(need_empty, kScratchAlign, device_id), TQEX_JOIN_ERR_DEVICE_ALLOC);
        hipStream_t st = sc.stream(); StreamSyncGuard guard(st);
        TQEX_HJ_CHK(!fence.Wait(st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
        guard.dirty = true;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_cols = hcols.empty() ? nullptr : ba.Alloc<MultiTableColDev>(hcols.size());
        auto *d_ovf = ba.Alloc<uint32_t>(1u);
        TQEX_HJ_CHK((!hcols.empty() && !d_cols) || !d_ovf, TQEX_JOIN_ERR_DEVICE_ALLOC);
        TQEX_HJ_CHK(!H2DAsync(d_cols, hcols.data(), hcols.size(), st) || !ZeroAsync(d_ovf, 1u, st),
                    TQEX_JOIN_ERR_KERNEL_LAUNCH);
        ZeroMatAggCtxDev agg{};
        const int32_t szrc = SetupZeroMatDevice(za, d_cols, d_ovf, ba, st, agg);
        if (szrc != TQEX_JOIN_OK) return szrc;
        const int32_t frc = FinalizeZeroMatHost(za, agg, result_inout->chained_agg_result_or_null, ba, st);
        guard.dirty = frc != TQEX_JOIN_OK;
        if (!guard.dirty) temp_pool.preparing = false;
        return frc;
    }

    std::vector<uint64_t> hcaps(num_build_tables, 64ULL);
    size_t need = kScratchAlign * 12u;
    TQEX_HJ_CHK(!AddAligned(need, num_build_tables, sizeof(ChainedStageDev)) || !AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) ||
                !AddAligned(need, sres.size(), sizeof(InlineExprBundle)) || !AddZeroMatScratch(za, need), TQEX_JOIN_ERR_DEVICE_ALLOC);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        const uint64_t br = build_tables[s].row_count; hcaps[s] = br ? NextPow2(br * 2ULL) : 64ULL;
        TQEX_HJ_CHK(!AddCoreKeyRegions(need, sbk[s].size()) || !AddAligned(need, spt[s].size(), 1u) ||
                    !AddAligned(need, hcaps[s], sizeof(JoinHashSlot16)) || !AddAligned(need, std::max<uint64_t>(1ULL, br), sizeof(uint32_t)),
                    TQEX_JOIN_ERR_DEVICE_ALLOC);
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneFor(need), need, device_id);
    TQEX_HJ_CHK(!sc || !sc.Ensure(need, kScratchAlign, device_id), TQEX_JOIN_ERR_DEVICE_ALLOC);
    hipStream_t st = sc.stream(); StreamSyncGuard guard(st);
    TQEX_HJ_CHK(!fence.Wait(st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_st = ba.Alloc<ChainedStageDev>(num_build_tables);
    auto *d_cols = hcols.empty() ? nullptr : ba.Alloc<MultiTableColDev>(hcols.size());
    auto *d_res = sres.empty() ? nullptr : ba.Alloc<InlineExprBundle>(sres.size());
    auto *d_u32 = ba.Alloc<uint32_t>(4u); auto *d_u64 = ba.Alloc<U64>(2u);
    TQEX_HJ_CHK(!d_st || !d_u32 || !d_u64 || (!hcols.empty() && !d_cols) || (!sres.empty() && !d_res), TQEX_JOIN_ERR_DEVICE_ALLOC);
    TQEX_HJ_CHK(!H2DAsync(d_cols, hcols.data(), hcols.size(), st) || !H2DAsync(d_res, sres.data(), sres.size(), st) ||
                !ZeroAsync(d_u32, 4u, st) || !ZeroAsync(d_u64, 2u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    ZeroMatAggCtxDev agg{};
    const int32_t szrc = SetupZeroMatDevice(za, d_cols, d_u32 + 3u, ba, st, agg);
    if (szrc != TQEX_JOIN_OK) return szrc;

    std::vector<ChainedStageDev> hst(num_build_tables);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        const uint64_t br = build_tables[s].row_count; const uint32_t nk = stage_plans[s].num_keys;
        auto *dbk = ba.Alloc<JoinKeyColumnDevice>(nk), *dpk = ba.Alloc<JoinKeyColumnDevice>(nk);
        auto *dpt = ba.Alloc<uint8_t>(nk); auto *dsl = ba.Alloc<JoinHashSlot16>(hcaps[s]);
        auto *ddn = ba.Alloc<uint32_t>(std::max<uint64_t>(1ULL, br));
        TQEX_HJ_CHK(!dbk || !dpk || !dpt || !dsl || !ddn, TQEX_JOIN_ERR_DEVICE_ALLOC);
        TQEX_HJ_CHK(!H2DAsync(dbk, sbk[s].data(), nk, st) || !H2DAsync(dpk, spk[s].data(), nk, st) ||
                    !H2DAsync(dpt, spt[s].data(), nk, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
        InitHashSlotsKernel<<<GridFor(hcaps[s]), kBlockThreads, 0, st>>>(dsl, hcaps[s]);
        if (br > 0ULL) {
            BuildHTKernel<false><<<GridFor(br), kBlockThreads, 0, st>>>(dbk, nk, stage_plans[s].is_not_distinct_from_mask, br, dsl, hcaps[s] - 1ULL, ddn, nullptr, nullptr);
            FinalizeHTSlotsKernel<<<GridFor(hcaps[s]), kBlockThreads, 0, st>>>(dsl, hcaps[s], ddn, nullptr, d_u32 + 1u);
        }
        hst[s] = {dbk, dpk, dpt, dsl, ddn, hcaps[s] - 1ULL, br, nk, stage_plans[s].is_not_distinct_from_mask,
                  stage_plans[s].join_kind, MakeBloomDev(stage_plans[s].bloom_pushdown_or_null),
                  (sres_idx[s] >= 0) ? (d_res + sres_idx[s]) : nullptr};
    }
    TQEX_HJ_CHK(!H2DAsync(d_st, hst.data(), num_build_tables, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    if (probe_table->row_count > 0ULL) {
        const auto &chain_prof = tqex_hw::GetGpuDeviceProfile(device_id);
        const uint32_t persist_grid = std::max<uint32_t>(1u, chain_prof.multiprocessor_count * 4u);
        const uint32_t pg = za.enabled
                                ? std::min<uint32_t>(GridFor(probe_table->row_count), persist_grid)
                                : GridFor(probe_table->row_count);
        if (za.enabled) {
            ChainedStarProbeKernel<true><<<pg, kBlockThreads, 0, st>>>(
                d_st, num_build_tables, probe_table->row_count, d_cols, max_cap, nullptr, nullptr, d_u64, d_u64 + 1u, d_u32 + 2u, d_u32 + 3u, agg);
        } else {
            ChainedStarProbeKernel<false><<<pg, kBlockThreads, 0, st>>>(
                d_st, num_build_tables, probe_table->row_count, d_cols, max_cap, result_inout->d_probe_row_ids_out, result_inout->d_build_row_ids_out, d_u64, d_u64 + 1u, d_u32 + 2u, d_u32 + 3u, agg);
        }
    }
    const int32_t frc = FinishCorePostProbe(agg_sp, 0ULL, probe_table->row_count, max_cap, false, false,
                                            nullptr, nullptr, d_u32, d_u64, za, agg, result_inout, ba, st);
    guard.dirty = frc != TQEX_JOIN_OK;
    if (!guard.dirty) temp_pool.preparing = false;
    return frc;
}

} // extern "C"
