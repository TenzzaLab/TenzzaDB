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
__global__ void UnpackLocalDictEntriesKernel(const uint32_t *idx, uint32_t ne, uint32_t ec,
                                             uint32_t blen, uint32_t *off_o, uint32_t *len_o) {
    TQEX_HJ_GSTRIDE(e, ne) {
        if (e == 0u || e == ec) { off_o[e] = 0u; len_o[e] = 0u; continue; }
        const uint32_t eo = idx[e], po = idx[e - 1u], l = (eo >= po) ? (eo - po) : 0u;
        off_o[e] = (l > 0u && eo <= blen) ? (blen - eo) : 0u;
        len_o[e] = (eo <= blen) ? l : 0u;
    }
}
__global__ void UnpackLocalDictRowsKernel(const uint8_t *pk, uint8_t bw, uint32_t ne, uint8_t vk,
                                          const uint64_t *sv, uint64_t rows, uint32_t *codes,
                                          uint64_t *vb) {
    TQEX_HJ_GSTRIDE(w, BitWords(rows)) {
        uint64_t m = 0ULL;
        const uint64_t b = w << 6u, lim = (b + 64ULL < rows) ? (b + 64ULL) : rows;
        for (uint64_t r = b; r < lim; ++r) {
            const uint32_t r32 = static_cast<uint32_t>(r);
            bool ok = tqex_tl::ValidityBitIsValid(vk, sv, r32);
            uint32_t c = ok ? tqex_tl::UnpackBitpackedU32(pk, r32, bw) : 0u;
            if (!ok || c == 0u || c >= ne) { ok = false; c = 0u; }
            codes[r] = c;
            if (ok) m |= (1ULL << (r - b));
        }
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

        bool need_sync = false;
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
            ConvertFixedCompWidthKernel<<<GridFor(rows), kBlockThreads>>>(
                ff->d_data, ff->width, src.dtype, rows, d_wide);
            TQEX_HJ_CHK(HipFail(hipGetLastError()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            out.data = d_wide;
            need_sync = true;
        }

        if (ff->d_valid != nullptr && rows > 0ULL) {
            auto *vb = pool.Alloc<uint64_t>(BitWords(rows));
            TQEX_HJ_CHK(!vb, TQEX_JOIN_ERR_DEVICE_ALLOC);
            PackValidNotEqKernel<uint8_t, 0u><<<GridFor(BitWords(rows)), kBlockThreads>>>(
                ff->d_valid, rows, vb);
            TQEX_HJ_CHK(HipFail(hipGetLastError()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            out.valid_bits = vb;
            need_sync = true;
        }
        if (need_sync) {
            TQEX_HJ_CHK(HipFail(hipDeviceSynchronize()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
        }
        return TQEX_JOIN_OK;
    }
    TQEX_HJ_CHK(src.dtype != TQEX_TCR_VARCHAR, TQEX_JOIN_ERR_INVALID_ARG);
    const auto flex = tqex_gpu_store_internal::MakeFlexStrColDev(entry.get());
    TQEX_HJ_CHK(flex.kind == 0, TQEX_JOIN_ERR_UNSUPPORTED);
    if (rows == 0ULL) {
        out = {}; out.dtype = TQEX_TCR_VARCHAR; out.storage_kind = TQEX_TCR_STORAGE_FLAT;
        return TQEX_JOIN_OK;
    }
    auto *d_len = pool.Alloc<uint32_t>(rows + 1ULL), *d_off = pool.Alloc<uint32_t>(rows + 1ULL);
    auto *d_vb = pool.Alloc<uint64_t>(BitWords(rows));
    auto *d_tot = pool.Alloc<U64>(1u);
    TQEX_HJ_CHK(!d_len || !d_off || !d_vb || !d_tot, TQEX_JOIN_ERR_DEVICE_ALLOC);
    TQEX_HJ_CHK(HipFail(hipMemset(d_tot, 0, sizeof(U64))), TQEX_JOIN_ERR_KERNEL_LAUNCH);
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
    TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipDeviceSynchronize()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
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

    if (col.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF && col.dtype == TQEX_TCR_VARCHAR &&
        entry->layout == tqex_gpu_store::COL_VARCHAR_DICT && entry->vdict) {
        const auto &vd = *entry->vdict;
        TQEX_HJ_CHK(vd.total_rows != rows, TQEX_JOIN_ERR_INVALID_ARG);
        out.str = {vd.d_dict_bytes, vd.d_dict_off, vd.d_dict_len, vd.d_row_codes, nullptr, nullptr, 1u, {}};
        if (rows > 0ULL && vd.null_rows > 0ULL) {
            auto *vb = pool.Alloc<uint64_t>(BitWords(rows));
            TQEX_HJ_CHK(!vb, TQEX_JOIN_ERR_DEVICE_ALLOC);
            PackValidNotEqKernel<uint32_t, 0xFFFFFFFFu><<<GridFor(BitWords(rows)), kBlockThreads>>>(vd.d_row_codes, rows, vb);
            TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipDeviceSynchronize()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            out.valid_bits = vb; out.has_nulls = 1u;
        }
        return TQEX_JOIN_OK;
    }

    if (col.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF && col.dtype == TQEX_TCR_VARCHAR &&
        entry->layout == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP && entry->vnative) {
        const auto &vn = *entry->vnative;
        TQEX_HJ_CHK(vn.total_rows != rows, TQEX_JOIN_ERR_INVALID_ARG);
        if (rows > 0ULL && vn.num_segs == 1u) {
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
            if (seg.encoding == tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT &&
                seg.valid_kind != tqex_gpu_store::TQEX_VALID_ALL_NULL && seg.num_entries > 0u) {
                auto *eo = pool.Alloc<uint32_t>(seg.num_entries), *el = pool.Alloc<uint32_t>(seg.num_entries);
                auto *cd = pool.Alloc<uint32_t>(rows); auto *vb = pool.Alloc<uint64_t>(BitWords(rows));
                TQEX_HJ_CHK(!eo || !el || !cd || !vb, TQEX_JOIN_ERR_DEVICE_ALLOC);
                UnpackLocalDictEntriesKernel<<<GridFor(seg.num_entries), kBlockThreads>>>(
                    vn.d_idx + seg.idx_off, seg.num_entries, seg.empty_code, seg.bytes_len, eo, el);
                const uint64_t *sv = (seg.valid_kind == tqex_gpu_store::TQEX_VALID_BITMASK && vn.d_valid_bits)
                                         ? (vn.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
                UnpackLocalDictRowsKernel<<<GridFor(BitWords(rows)), kBlockThreads>>>(
                    vn.d_packed + seg.packed_off, seg.bit_width, seg.num_entries, seg.valid_kind, sv, rows, cd, vb);
                TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipDeviceSynchronize()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
                out.str = {vn.d_bytes + seg.bytes_off, eo, el, cd, nullptr, nullptr, 1u, {}};
                out.valid_bits = vb; out.has_nulls = 1u;
                return TQEX_JOIN_OK;
            }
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

struct MultiTableColDev { tqex_expr::ExprDeviceCol col; uint8_t table_idx, _pad[7]; };
struct InlineExprBundle { TqexExprProgramDesc prog; tqex_expr::ExprProgramMeta meta; };

inline bool IsSupportedMultiTableOpcode(uint8_t op) {
    switch (op) {
    case TQEX_EOP_COLUMN:
    case TQEX_EOP_CONSTANT:
    case TQEX_EOP_ADD:
    case TQEX_EOP_SUBTRACT:
    case TQEX_EOP_MULTIPLY:
    case TQEX_EOP_DIVIDE:
    case TQEX_EOP_EQUAL:
    case TQEX_EOP_NOT_EQUAL:
    case TQEX_EOP_LESS_THAN:
    case TQEX_EOP_LESS_THAN_OR_EQUAL:
    case TQEX_EOP_GREATER_THAN:
    case TQEX_EOP_GREATER_THAN_OR_EQUAL:
    case TQEX_EOP_AND:
    case TQEX_EOP_OR:
    case TQEX_EOP_NOT:
    case TQEX_EOP_CAST:
    case TQEX_EOP_CASE_WHEN:
    case TQEX_EOP_EXTRACT_YEAR:
    case TQEX_EOP_DATE_TRUNC_MINUTE:
    case TQEX_EOP_EXTRACT_MINUTE:
    case TQEX_EOP_DECIMAL_ADD:
    case TQEX_EOP_DECIMAL_SUBTRACT:
    case TQEX_EOP_DECIMAL_MULTIPLY:
    case TQEX_EOP_REFERENCE:
    case TQEX_EOP_COALESCE:
    case TQEX_EOP_NULLIF:
    case TQEX_EOP_INT_DIV:
    case TQEX_EOP_MOD:
    case TQEX_EOP_STRING_SLICE_LIT:
    case TQEX_EOP_STRING_SUBSTR:
    case TQEX_EOP_IS_NULL:
    case TQEX_EOP_IS_NOT_NULL:
    case TQEX_EOP_NEG:
    case TQEX_EOP_ABS:
    case TQEX_EOP_DATE_TRUNC_SECOND:
    case TQEX_EOP_DATE_TRUNC_HOUR:
    case TQEX_EOP_DATE_TRUNC_DAY:
    case TQEX_EOP_DATE_TRUNC_WEEK:
    case TQEX_EOP_DATE_TRUNC_MONTH:
    case TQEX_EOP_DATE_TRUNC_QUARTER:
    case TQEX_EOP_DATE_TRUNC_YEAR:
    case TQEX_EOP_EXTRACT_SECOND:
    case TQEX_EOP_EXTRACT_HOUR:
    case TQEX_EOP_EXTRACT_DAY:
    case TQEX_EOP_EXTRACT_MONTH:
    case TQEX_EOP_EXTRACT_QUARTER:
    case TQEX_EOP_EXTRACT_DOW:
    case TQEX_EOP_EXTRACT_DOY:
    case TQEX_EOP_EXTRACT_WEEK:
    case TQEX_EOP_EXTRACT_EPOCH:
    case TQEX_EOP_TIMESTAMP_TO_DATE:
    case TQEX_EOP_FLOOR:
    case TQEX_EOP_CEIL:
    case TQEX_EOP_TRUNC:
    case TQEX_EOP_ROUND:
    case TQEX_EOP_SIGN:
    case TQEX_EOP_SQRT:
    case TQEX_EOP_POW:
    case TQEX_EOP_LN:
    case TQEX_EOP_LOG10:
    case TQEX_EOP_EXP:
    case TQEX_EOP_GREATEST:
    case TQEX_EOP_LEAST:
    case TQEX_EOP_BIT_AND:
    case TQEX_EOP_BIT_OR:
    case TQEX_EOP_BIT_XOR:
    case TQEX_EOP_BIT_SHL:
    case TQEX_EOP_BIT_SHR:
    case TQEX_EOP_BIT_NOT:
    case TQEX_EOP_IS_DISTINCT_FROM:
    case TQEX_EOP_IS_NOT_DISTINCT_FROM:
    case TQEX_EOP_TRY_CAST:
    case TQEX_EOP_IS_TRUE:
    case TQEX_EOP_IS_FALSE:
    case TQEX_EOP_IS_NOT_TRUE:
    case TQEX_EOP_IS_NOT_FALSE:
    case TQEX_EOP_EPOCH_MS:
    case TQEX_EOP_MAKE_DATE:
    case TQEX_EOP_ADD_MONTHS_INTERVAL:
    case TQEX_EOP_DECIMAL_ROUND:
    case TQEX_EOP_DECIMAL_TRUNC:
        return true;
    default:
        return false;
    }
}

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
    std::vector<TqexTcrColumnView> din(cols.size());
    for (size_t i = 0u; i < cols.size(); ++i) {
        din[i] = cols[i]; din[i].row_count = 0ULL; din[i].storage_kind = TQEX_TCR_STORAGE_FLAT;
    }
    TqexTcrColumnView ddst{};
    ddst.dtype = static_cast<int32_t>(prog->output_dtype); ddst.storage_kind = TQEX_TCR_STORAGE_FLAT;
    uint64_t drows = 0ULL;
    const int32_t rc = tqex_expr::ValidateAndAnalyzeProgram(
        prog, din.data(), static_cast<uint32_t>(din.size()), nullptr, 0u, &ddst,
        tqex_expr::kExprE3MaxRegs, false, meta, drows);
    if (rc == TQEX_EXPR_OK && meta.uses_string_preds != 0u) return TQEX_JOIN_ERR_UNSUPPORTED;
    return (rc == TQEX_EXPR_OK) ? TQEX_JOIN_OK
         : (rc == TQEX_EXPR_ERR_NON_BINARY_COLLATION) ? TQEX_JOIN_ERR_NON_BINARY_COLLATION
         : (rc == TQEX_EXPR_ERR_UNSUPPORTED || rc == TQEX_EXPR_ERR_PROGRAM_TOO_LARGE)
               ? TQEX_JOIN_ERR_UNSUPPORTED : TQEX_JOIN_ERR_INVALID_ARG;
}

template <bool kHasStr>
__device__ inline void EvalMultiTableExpr(const TqexExprProgramDesc &prog,
                                          const tqex_expr::ExprProgramMeta &meta,
                                          const MultiTableColDev *cols, const int32_t *rids,
                                          uint64_t &out_s, tqex_expr::ExprStrSlice &out_str,
                                          bool &out_v, bool &ovf) {
    tqex_expr::ExprVmState64 vm{};
    tqex_expr::ExprStrSlice sr[kHasStr ? TQEX_EXPR_MAX_REGISTERS : 1u];
    auto gv = [&](uint8_t r) { return ((vm.valid_mask >> r) & 1u) != 0u; };
    auto sv = [&](uint8_t r, bool v) { if (v) vm.valid_mask |= (1u << r); else vm.valid_mask &= ~(1u << r); };

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TqexExprInstr &ins = prog.instructions[pc];
        const uint8_t op = ins.opcode, d = ins.dst_reg, s0 = ins.src0_reg, s1 = ins.src1_reg,
                      s2 = ins.src2_reg, dt0 = meta.src0_dtype[pc], dt1 = meta.src1_dtype[pc],
                      dt2 = meta.src2_dtype[pc];
        switch (op) {
        case TQEX_EOP_COLUMN: {
            const int32_t r = rids[cols[s0].table_idx]; bool v = false;
            if constexpr (kHasStr) if (ins.result_type == TQEX_TCR_VARCHAR) {
                tqex_expr::ExprStrSlice sl{};
                if (r >= 0) tqex_expr::LoadStrSliceFromCol(cols[s0].col, static_cast<uint64_t>(r), sl, v);
                sr[d] = sl; sv(d, v); break;
            }
            uint64_t x = 0ULL;
            if (r >= 0) tqex_expr::LoadScalar64FromCol(cols[s0].col, static_cast<uint64_t>(r), x, v);
            vm.reg[d] = x; sv(d, v); break;
        }
        case TQEX_EOP_CONSTANT: case TQEX_EOP_STRING_SLICE_LIT: {
            if constexpr (kHasStr) if (ins.result_type == TQEX_TCR_VARCHAR) {
                if (ins.flags & tqex_expr::kInstrFlagConstNull) { sr[d] = {}; sv(d, false); }
                else { const auto &l = prog.string_lits[s0]; sr[d] = {prog.string_pool + l.offset, l.length, s0}; sv(d, true); }
                break;
            }
            uint64_t x = 0ULL; bool v = false;
            tqex_expr::EvalConstScalar64(ins, x, v); vm.reg[d] = x; sv(d, v); break;
        }
        case TQEX_EOP_REFERENCE:
            if constexpr (kHasStr) if (ins.result_type == TQEX_TCR_VARCHAR) { sr[d] = sr[s0]; sv(d, gv(s0)); break; }
            vm.reg[d] = vm.reg[s0]; sv(d, gv(s0)); break;
        case TQEX_EOP_ADD: case TQEX_EOP_SUBTRACT: case TQEX_EOP_MULTIPLY: case TQEX_EOP_DIVIDE:
        case TQEX_EOP_INT_DIV: case TQEX_EOP_MOD: case TQEX_EOP_DECIMAL_ADD:
        case TQEX_EOP_DECIMAL_SUBTRACT: case TQEX_EOP_DECIMAL_MULTIPLY:
            if (!gv(s0) || !gv(s1)) { vm.reg[d] = 0ULL; sv(d, false); }
            else { uint64_t res = 0ULL; bool rv = true; tqex_expr::EvalArith64(op, ins.result_type, dt0, dt1, ins.aux_u8, ins.imm_i64, vm.reg[s0], vm.reg[s1], res, rv, ovf); vm.reg[d] = res; sv(d, rv); }
            break;
        case TQEX_EOP_NEG: case TQEX_EOP_ABS:
            if (!gv(s0)) { vm.reg[d] = 0ULL; sv(d, false); }
            else { uint64_t r = 0ULL; tqex_expr::EvalUnary64(op, ins.result_type, vm.reg[s0], r, ovf); vm.reg[d] = r; sv(d, true); }
            break;
        case TQEX_EOP_EQUAL: case TQEX_EOP_NOT_EQUAL: case TQEX_EOP_LESS_THAN:
        case TQEX_EOP_LESS_THAN_OR_EQUAL: case TQEX_EOP_GREATER_THAN: case TQEX_EOP_GREATER_THAN_OR_EQUAL:
            if (!gv(s0) || !gv(s1)) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                bool r = false;
                if constexpr (kHasStr) r = (dt0 == TQEX_TCR_VARCHAR) ? tqex_expr::EvalCompareStr(op, sr[s0], sr[s1]) : tqex_expr::EvalCompare64(op, dt0, vm.reg[s0], vm.reg[s1]);
                else r = tqex_expr::EvalCompare64(op, dt0, vm.reg[s0], vm.reg[s1]);
                vm.reg[d] = r ? 1ULL : 0ULL; sv(d, true);
            }
            break;
        case TQEX_EOP_IS_DISTINCT_FROM: case TQEX_EOP_IS_NOT_DISTINCT_FROM: {
            const bool v0 = gv(s0), v1 = gv(s1);
            bool eq = false;
            if (!v0 && !v1) eq = true;
            else if (v0 && v1) {
                if constexpr (kHasStr) eq = (dt0 == TQEX_TCR_VARCHAR) ? tqex_expr::EvalCompareStr(TQEX_EOP_EQUAL, sr[s0], sr[s1]) : tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, dt0, vm.reg[s0], vm.reg[s1]);
                else eq = tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, dt0, vm.reg[s0], vm.reg[s1]);
            }
            vm.reg[d] = ((op == TQEX_EOP_IS_DISTINCT_FROM) ? !eq : eq) ? 1ULL : 0ULL;
            sv(d, true);
            break;
        }
        case TQEX_EOP_AND: case TQEX_EOP_OR: {
            bool ov = false, oval = false;
            if (op == TQEX_EOP_AND) tqex_semantics::SqlAnd(vm.reg[s0] != 0ULL, gv(s0), vm.reg[s1] != 0ULL, gv(s1), ov, oval);
            else tqex_semantics::SqlOr(vm.reg[s0] != 0ULL, gv(s0), vm.reg[s1] != 0ULL, gv(s1), ov, oval);
            vm.reg[d] = ov ? 1ULL : 0ULL; sv(d, oval); break;
        }
        case TQEX_EOP_NOT: vm.reg[d] = (gv(s0) && vm.reg[s0] == 0ULL) ? 1ULL : 0ULL; sv(d, gv(s0)); break;
        case TQEX_EOP_IS_TRUE: case TQEX_EOP_IS_FALSE:
        case TQEX_EOP_IS_NOT_TRUE: case TQEX_EOP_IS_NOT_FALSE:
            vm.reg[d] = tqex_expr::EvalIsBoolTest(op, vm.reg[s0], gv(s0)); sv(d, true); break;
        case TQEX_EOP_IS_NULL: vm.reg[d] = gv(s0) ? 0ULL : 1ULL; sv(d, true); break;
        case TQEX_EOP_IS_NOT_NULL: vm.reg[d] = gv(s0) ? 1ULL : 0ULL; sv(d, true); break;
        case TQEX_EOP_CAST:
            if (!gv(s0)) { vm.reg[d] = 0ULL; sv(d, false); }
            else { uint64_t r = 0ULL; tqex_expr::EvalCast64(dt0, ins.result_type, vm.reg[s0], r, ovf); vm.reg[d] = r; sv(d, true); }
            break;
        case TQEX_EOP_TRY_CAST:
            if (!gv(s0)) { vm.reg[d] = 0ULL; sv(d, false); }
            else { uint64_t r = 0ULL; bool tv = false; tqex_expr::EvalTryCast64(dt0, ins.result_type, ins.aux_u8, vm.reg[s0], r, tv); vm.reg[d] = r; sv(d, tv); }
            break;
        case TQEX_EOP_CASE_WHEN: case TQEX_EOP_COALESCE: {
            const uint8_t ch = (op == TQEX_EOP_CASE_WHEN) ? ((gv(s0) && vm.reg[s0] != 0ULL) ? s1 : s2) : (gv(s0) ? s0 : s1);
            if constexpr (kHasStr) if (ins.result_type == TQEX_TCR_VARCHAR) { sr[d] = sr[ch]; sv(d, gv(ch)); break; }
            vm.reg[d] = vm.reg[ch]; sv(d, gv(ch)); break;
        }
        case TQEX_EOP_NULLIF: {
            bool nul = !gv(s0);
            if (!nul && gv(s1)) {
                if constexpr (kHasStr) nul = (ins.result_type == TQEX_TCR_VARCHAR) ? tqex_expr::EvalCompareStr(TQEX_EOP_EQUAL, sr[s0], sr[s1]) : tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, ins.result_type, vm.reg[s0], vm.reg[s1]);
                else nul = tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, ins.result_type, vm.reg[s0], vm.reg[s1]);
            }
            if constexpr (kHasStr) if (ins.result_type == TQEX_TCR_VARCHAR) { sr[d] = nul ? tqex_expr::ExprStrSlice{} : sr[s0]; sv(d, !nul); break; }
            vm.reg[d] = nul ? 0ULL : vm.reg[s0]; sv(d, !nul); break;
        }
        case TQEX_EOP_GREATEST: case TQEX_EOP_LEAST: {
            const bool v0 = gv(s0), v1 = gv(s1);
            const uint8_t cmp_op = (op == TQEX_EOP_GREATEST) ? TQEX_EOP_GREATER_THAN : TQEX_EOP_LESS_THAN;
            if (!v0 && !v1) {
                if constexpr (kHasStr) if (ins.result_type == TQEX_TCR_VARCHAR) { sr[d] = {}; sv(d, false); break; }
                vm.reg[d] = 0ULL; sv(d, false);
            } else if (v0 && !v1) {
                if constexpr (kHasStr) if (ins.result_type == TQEX_TCR_VARCHAR) { sr[d] = sr[s0]; sv(d, true); break; }
                vm.reg[d] = vm.reg[s0]; sv(d, true);
            } else if (!v0 && v1) {
                if constexpr (kHasStr) if (ins.result_type == TQEX_TCR_VARCHAR) { sr[d] = sr[s1]; sv(d, true); break; }
                vm.reg[d] = vm.reg[s1]; sv(d, true);
            } else {
                if constexpr (kHasStr) if (ins.result_type == TQEX_TCR_VARCHAR) {
                    const bool t1 = tqex_expr::EvalCompareStr(cmp_op, sr[s1], sr[s0]);
                    sr[d] = t1 ? sr[s1] : sr[s0]; sv(d, true); break;
                }
                const bool t1 = tqex_expr::EvalCompare64(cmp_op, ins.result_type, vm.reg[s1], vm.reg[s0]);
                vm.reg[d] = t1 ? vm.reg[s1] : vm.reg[s0]; sv(d, true);
            }
            break;
        }
        case TQEX_EOP_FLOOR: case TQEX_EOP_CEIL: case TQEX_EOP_TRUNC: case TQEX_EOP_ROUND:
        case TQEX_EOP_SIGN: case TQEX_EOP_SQRT: case TQEX_EOP_POW: case TQEX_EOP_LN:
        case TQEX_EOP_LOG10: case TQEX_EOP_EXP: {
            const bool has_b = (op == TQEX_EOP_POW) || (op == TQEX_EOP_ROUND && s1 != tqex_expr::kExprUnusedReg);
            if (!gv(s0) || (has_b && !gv(s1))) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool lov = false;
                tqex_expr::EvalMathOp64Common(op, ins.result_type, dt0, dt1, vm.reg[s0],
                                              has_b ? vm.reg[s1] : 0ULL, ins.imm_i64, has_b, r, lov);
                if (lov) ovf = true;
                vm.reg[d] = r; sv(d, !lov);
            }
            break;
        }
        case TQEX_EOP_BIT_AND: case TQEX_EOP_BIT_OR: case TQEX_EOP_BIT_XOR:
        case TQEX_EOP_BIT_SHL: case TQEX_EOP_BIT_SHR:
            if (!gv(s0) || !gv(s1)) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool lov = false;
                tqex_expr::EvalBitwiseOp64(op, ins.result_type, vm.reg[s0], vm.reg[s1], r, lov);
                if (lov) ovf = true;
                vm.reg[d] = r; sv(d, !lov);
            }
            break;
        case TQEX_EOP_BIT_NOT:
            if (!gv(s0)) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool lov = false;
                tqex_expr::EvalBitwiseOp64(op, ins.result_type, vm.reg[s0], 0ULL, r, lov);
                vm.reg[d] = r; sv(d, true);
            }
            break;
        case TQEX_EOP_EPOCH_MS:
            if (!gv(s0)) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool lov = false;
                tqex_expr::EvalEpochMs64(dt0, vm.reg[s0], r, lov);
                if (lov) ovf = true;
                vm.reg[d] = r; sv(d, !lov);
            }
            break;
        case TQEX_EOP_MAKE_DATE:
            if (!gv(s0) || !gv(s1) || !gv(s2)) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool lov = false;
                tqex_expr::EvalMakeDate64(dt0, dt1, dt2, ins.result_type, vm.reg[s0], vm.reg[s1], vm.reg[s2], r, lov);
                if (lov) ovf = true;
                vm.reg[d] = r; sv(d, !lov);
            }
            break;
        case TQEX_EOP_ADD_MONTHS_INTERVAL:
        case TQEX_EOP_DECIMAL_ROUND: case TQEX_EOP_DECIMAL_TRUNC: {
            const bool has_b = (s1 != tqex_expr::kExprUnusedReg);
            if (!gv(s0) || (has_b && !gv(s1))) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool lov = false;
                if (op == TQEX_EOP_ADD_MONTHS_INTERVAL) {
                    tqex_expr::EvalAddMonths64(dt0, dt1, ins.result_type, vm.reg[s0], has_b ? vm.reg[s1] : 0ULL, ins.imm_i64, has_b, r, lov);
                } else {
                    tqex_expr::EvalDecimalRoundTrunc64(op, ins.result_type, dt1, ins.aux_u8, ins.imm_i64, ins.imm_u64, vm.reg[s0], has_b ? vm.reg[s1] : 0ULL, has_b, r, lov);
                }
                if (lov) ovf = true;
                vm.reg[d] = r; sv(d, !lov);
            }
            break;
        }
        case TQEX_EOP_EXTRACT_YEAR: case TQEX_EOP_DATE_TRUNC_SECOND: case TQEX_EOP_DATE_TRUNC_MINUTE:
        case TQEX_EOP_DATE_TRUNC_HOUR: case TQEX_EOP_DATE_TRUNC_DAY: case TQEX_EOP_EXTRACT_MINUTE:
        case TQEX_EOP_DATE_TRUNC_WEEK: case TQEX_EOP_DATE_TRUNC_MONTH:
        case TQEX_EOP_DATE_TRUNC_QUARTER: case TQEX_EOP_DATE_TRUNC_YEAR:
        case TQEX_EOP_EXTRACT_SECOND: case TQEX_EOP_EXTRACT_HOUR: case TQEX_EOP_EXTRACT_DAY:
        case TQEX_EOP_EXTRACT_MONTH: case TQEX_EOP_EXTRACT_QUARTER: case TQEX_EOP_EXTRACT_DOW:
        case TQEX_EOP_EXTRACT_DOY: case TQEX_EOP_EXTRACT_WEEK: case TQEX_EOP_EXTRACT_EPOCH:
        case TQEX_EOP_TIMESTAMP_TO_DATE:
            if (!gv(s0)) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool tv = true;
                tqex_expr::EvalTemporal64(op, dt0, ins.result_type, vm.reg[s0], r, &tv);
                vm.reg[d] = r; sv(d, tv);
            }
            break;
        case TQEX_EOP_STRING_SUBSTR:
            if constexpr (kHasStr) {
                const uint8_t md = meta.substr_mode[pc];
                const bool urs = (md & tqex_expr::kSubstrModeRegStart) != 0u, url = (md & tqex_expr::kSubstrModeRegLen) != 0u;
                if (!gv(s0) || (urs && !gv(s1)) || (url && !gv(s2))) { sr[d] = {}; sv(d, false); }
                else {
                    const int64_t st = urs ? static_cast<int64_t>(vm.reg[s1]) : ins.imm_i64;
                    const bool toe = !url && (ins.imm_u64 == UINT64_MAX);
                    const int64_t ln = url ? static_cast<int64_t>(vm.reg[s2]) : (toe ? 0LL : static_cast<int64_t>(ins.imm_u64));
                    sr[d] = tqex_expr::EvalSubstringSlice(sr[s0], st, ln, toe, (ins.flags & tqex_expr::kInstrFlagUtf8) != 0u);
                    sv(d, true);
                }
            }
            break;
        default: vm.reg[d] = 0ULL; sv(d, false); break;
        }
    }
    const uint8_t o = prog.output_reg;
    out_v = gv(o); out_s = out_v ? vm.reg[o] : 0ULL;
    if constexpr (kHasStr) out_str = (out_v && prog.output_dtype == TQEX_TCR_VARCHAR) ? sr[o] : tqex_expr::ExprStrSlice{};
    else out_str = {};
}

__device__ inline void EvalExprBundle(const InlineExprBundle &eb, const MultiTableColDev *cols,
                                      const int32_t *rids, uint64_t &v, tqex_expr::ExprStrSlice &s,
                                      bool &ok, uint32_t *d_ovf) {
    bool ovf = false;
    if (eb.meta.uses_varchar) EvalMultiTableExpr<true>(eb.prog, eb.meta, cols, rids, v, s, ok, ovf);
    else EvalMultiTableExpr<false>(eb.prog, eb.meta, cols, rids, v, s, ok, ovf);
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
        if (!k0.has_nulls || RowIsValid(k0.valid_bits, prow)) {
            int64_t iv = 0LL; bool si = true;
            if (k0.dtype == TQEX_TCR_I8) iv = static_cast<const int8_t *>(k0.data)[prow];
            else if (k0.dtype == TQEX_TCR_I16) iv = static_cast<const int16_t *>(k0.data)[prow];
            else if (k0.dtype == TQEX_TCR_I32) iv = static_cast<const int32_t *>(k0.data)[prow];
            else if (k0.dtype == TQEX_TCR_I64) iv = static_cast<const int64_t *>(k0.data)[prow];
            else si = false;
            if (si && (iv < bl.min_i64 || iv > bl.max_i64)) return false;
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

// ---------------------------------------------------------------------------
// 5. Zero-Materialization Probe -> Expr -> Agg Sink (Ungrouped & Grouped)
// ---------------------------------------------------------------------------

struct ZeroMatAggSlot { uint64_t val_lo; int64_t val_hi; uint64_t count; };
struct ZeroMatGroupSlot { uint64_t hash64; uint32_t state, group_id; int32_t rep_rows[kMaxTablesInChain]; };
struct ZeroMatKeySpecDev { uint32_t col_idx; uint8_t is_expr, dtype, _pad[2]; const InlineExprBundle *expr; };
struct ZeroMatAggSpecDev {
    int32_t agg_op; uint32_t col_idx; uint8_t in_dt, out_dt, has_expr, has_fmask;
    const uint64_t *fmask; const InlineExprBundle *expr;
};
struct ZeroMatAggCtxDev {
    uint32_t num_tables, num_keys, num_aggs;
    uint64_t group_cap, ht_mask;
    const MultiTableColDev *cols;
    const JoinKeyColumnDevice *raw_kcols;
    const uint8_t *raw_ktbl;
    const ZeroMatKeySpecDev *keys;
    const ZeroMatAggSpecDev *aggs;
    const uint64_t *global_fmask;
    ZeroMatGroupSlot *gslots;
    int32_t *greps;
    ZeroMatAggSlot *states;
    uint32_t *num_groups, *cap_err, *ovf_flag;
};

__device__ inline uint64_t ScalarToOrderKey(uint8_t dt, uint64_t r) {
    if (tqex_expr::IsSignedIntDType(dt)) return r ^ 0x8000000000000000ULL;
    if (dt == TQEX_TCR_F32) return tqex_semantics::FloatTotalOrderKey(tqex_semantics::BitsToFloat(static_cast<uint32_t>(r)));
    if (dt == TQEX_TCR_F64) return tqex_semantics::DoubleTotalOrderKey(tqex_semantics::BitsToDouble(r));
    return r;
}
__device__ inline uint64_t OrderKeyToScalar(uint8_t dt, uint64_t k) {
    if (tqex_expr::IsSignedIntDType(dt)) return k ^ 0x8000000000000000ULL;
    if (dt == TQEX_TCR_F32) return tqex_semantics::FloatToBits(tqex_tcr_prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(k)));
    if (dt == TQEX_TCR_F64) return tqex_semantics::DoubleToBits(tqex_tcr_prim::CanonicalOrderKeyToDouble(k));
    return k;
}
__device__ inline uint64_t HashStrSlice(const tqex_expr::ExprStrSlice &sl) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0u; i < sl.len; ++i) { h ^= sl.ptr[i]; h *= 0x100000001B3ULL; }
    return SplitMix64(h ^ (static_cast<uint64_t>(sl.len) << 32u));
}

__device__ inline uint64_t HashZeroMatRow(const ZeroMatAggCtxDev &c, const int32_t *rids) {
    uint64_t h = 0x517CC1B727220A95ULL;
    for (uint32_t k = 0u; k < c.num_keys; ++k) {
        const auto &ks = c.keys[k];
        if (ks.is_expr) {
            uint64_t v = 0ULL; tqex_expr::ExprStrSlice sl{}; bool ok = false;
            EvalExprBundle(*ks.expr, c.cols, rids, v, sl, ok, c.ovf_flag);
            h = CombineHash64(h, !ok ? (0xD1B54A32D192ED03ULL ^ k)
                                     : (ks.dtype == TQEX_TCR_VARCHAR ? HashStrSlice(sl)
                                                                     : SplitMix64(ScalarToOrderKey(ks.dtype, v))));
        } else {
            const auto &kc = c.raw_kcols[k];
            const int32_t r = rids[c.raw_ktbl[k]];
            const bool ok = (r >= 0) && (!kc.has_nulls || RowIsValid(kc.valid_bits, static_cast<uint64_t>(r)));
            h = CombineHash64(h, !ok ? (0xD1B54A32D192ED03ULL ^ k) : HashSingleKeyValue(kc, static_cast<uint64_t>(r)));
        }
    }
    return (h == 0ULL) ? 1ULL : h;
}
__device__ inline bool ZeroMatRowsEq(const ZeroMatAggCtxDev &c, const int32_t *ra, const int32_t *rb) {
    for (uint32_t k = 0u; k < c.num_keys; ++k) {
        const auto &ks = c.keys[k];
        if (ks.is_expr) {
            uint64_t va = 0ULL, vb = 0ULL; tqex_expr::ExprStrSlice sa{}, sb{}; bool oka = false, okb = false;
            EvalExprBundle(*ks.expr, c.cols, ra, va, sa, oka, nullptr);
            EvalExprBundle(*ks.expr, c.cols, rb, vb, sb, okb, nullptr);
            if (oka != okb) return false;
            if (!oka) continue;
            if (ks.dtype == TQEX_TCR_VARCHAR ? !tqex_expr::EvalCompareStr(TQEX_EOP_EQUAL, sa, sb)
                                             : !tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, ks.dtype, va, vb)) return false;
        } else {
            const auto &kc = c.raw_kcols[k];
            const int32_t ia = ra[c.raw_ktbl[k]], ib = rb[c.raw_ktbl[k]];
            const bool oka = (ia >= 0) && (!kc.has_nulls || RowIsValid(kc.valid_bits, static_cast<uint64_t>(ia)));
            const bool okb = (ib >= 0) && (!kc.has_nulls || RowIsValid(kc.valid_bits, static_cast<uint64_t>(ib)));
            if (oka != okb) return false;
            if (!oka) continue;
            if (kc.dtype == TQEX_TCR_VARCHAR
                    ? !StringsEqualExact(kc.str, static_cast<uint64_t>(ia), kc.str, static_cast<uint64_t>(ib))
                    : !FixedKeyValuesEqual(kc, static_cast<uint64_t>(ia), kc, static_cast<uint64_t>(ib))) return false;
        }
    }
    return true;
}

__device__ inline void AccumulateZeroMatRowToSlot(const ZeroMatAggCtxDev &c, const int32_t *rids,
                                                  ZeroMatAggSlot *ga) {
    const int32_t prow = rids[c.num_tables - 1u];
    for (uint32_t a = 0u; a < c.num_aggs; ++a) {
        const auto &as = c.aggs[a];
        if (as.has_fmask && as.fmask && prow >= 0 && !RowIsValid(as.fmask, static_cast<uint64_t>(prow))) continue;
        if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR) { atomicAdd(reinterpret_cast<U64 *>(&ga[a].count), 1ULL); continue; }
        uint64_t sv = 0ULL; TqexTcrI128 v128{0ULL, 0LL}; bool ok = false;
        if (as.has_expr && as.expr) {
            tqex_expr::ExprStrSlice sl{};
            EvalExprBundle(*as.expr, c.cols, rids, sv, sl, ok, c.ovf_flag);
        } else {
            const auto &mc = c.cols[as.col_idx]; const int32_t r = rids[mc.table_idx];
            if (r >= 0) {
                const uint64_t ur = static_cast<uint64_t>(r);
                ok = tqex_expr::BitmaskValid(mc.col.valid_bits, ur);
                if (ok && mc.col.dtype == TQEX_TCR_I128) v128 = static_cast<const TqexTcrI128 *>(mc.col.data)[ur];
                else if (ok && mc.col.dtype != TQEX_TCR_VARCHAR) tqex_expr::LoadScalar64FromCol(mc.col, ur, sv, ok);
            }
        }
        if (!ok) continue;
        atomicAdd(reinterpret_cast<U64 *>(&ga[a].count), 1ULL);
        if (as.agg_op == TQEX_GAGG_OP_SUM_I128) {
            if (as.in_dt == TQEX_TCR_I128) AtomicAddSignedI128(&ga[a].val_lo, &ga[a].val_hi, v128.lo, v128.hi);
            else AtomicAddSignedI128(&ga[a].val_lo, &ga[a].val_hi, sv,
                                     (tqex_expr::IsSignedIntDType(as.in_dt) && static_cast<int64_t>(sv) < 0LL) ? -1LL : 0LL);
        } else if (as.agg_op == TQEX_GAGG_OP_SUM_F64 || as.agg_op == TQEX_GAGG_OP_AVG) {
            AtomicAddF64(&ga[a].val_lo, tqex_expr::Scalar64ToDouble(as.in_dt, sv));
        } else if (as.agg_op == TQEX_GAGG_OP_MIN) AtomicExtremumU64<true>(&ga[a].val_lo, ScalarToOrderKey(as.in_dt, sv));
        else if (as.agg_op == TQEX_GAGG_OP_MAX) AtomicExtremumU64<false>(&ga[a].val_lo, ScalarToOrderKey(as.in_dt, sv));
    }
}

__device__ inline void AccumulateZeroMatRow(const ZeroMatAggCtxDev &c, const int32_t *rids,
                                            ZeroMatAggSlot *ungrp_override = nullptr) {
    const int32_t prow = rids[c.num_tables - 1u];
    if (c.global_fmask && prow >= 0 && !RowIsValid(c.global_fmask, static_cast<uint64_t>(prow))) return;
    if (c.num_keys == 0u) {
        AccumulateZeroMatRowToSlot(c, rids, ungrp_override ? ungrp_override : c.states);
        return;
    }
    uint32_t gid = 0u;
    const uint64_t h = HashZeroMatRow(c, rids);
    uint64_t pos = h & c.ht_mask, probes = 0ULL; bool found = false;
    while (!found && probes <= c.ht_mask) {
        const uint32_t st = AtomicLoadAcqU32(&c.gslots[pos].state);
        if (st == 0u) {
            if (AtomicCasAcqRelU32(&c.gslots[pos].state, 0u, 1u)) {
                const uint32_t ng = atomicAdd(c.num_groups, 1u);
                c.gslots[pos].hash64 = h; c.gslots[pos].group_id = ng;
                for (uint32_t t = 0u; t < c.num_tables; ++t) c.gslots[pos].rep_rows[t] = rids[t];
                if (ng < c.group_cap) {
                    int32_t *dst = c.greps + static_cast<size_t>(ng) * kMaxTablesInChain;
                    for (uint32_t t = 0u; t < c.num_tables; ++t) dst[t] = rids[t];
                } else { atomicOr(c.cap_err, 1u); }
                (void)AtomicCasAcqRelU32(&c.gslots[pos].state, 1u, 2u);
                gid = ng; found = true; break;
            }
            continue;
        }
        if (st == 1u) continue;
        if (c.gslots[pos].hash64 == h && ZeroMatRowsEq(c, rids, c.gslots[pos].rep_rows)) {
            gid = c.gslots[pos].group_id; found = true; break;
        }
        pos = (pos + 1ULL) & c.ht_mask; ++probes;
    }
    if (!found || gid >= c.group_cap) { atomicOr(c.cap_err, 1u); return; }
    AccumulateZeroMatRowToSlot(c, rids, c.states + static_cast<size_t>(gid) * c.num_aggs);
}

__device__ inline void MergeSharedUngrpToGlobal(const ZeroMatAggCtxDev &c,
                                                const ZeroMatAggSlot *s_ungrp) {
    const uint32_t tid = threadIdx.x;
    if (tid < c.num_aggs) {
        const auto &s = s_ungrp[tid];
        if (s.count > 0ULL) {
            const auto &as = c.aggs[tid];
            auto &g = c.states[tid];
            atomicAdd(reinterpret_cast<U64 *>(&g.count), static_cast<U64>(s.count));
            if (as.agg_op == TQEX_GAGG_OP_SUM_I128) {
                AtomicAddSignedI128(&g.val_lo, &g.val_hi, s.val_lo, s.val_hi);
            } else if (as.agg_op == TQEX_GAGG_OP_SUM_F64 || as.agg_op == TQEX_GAGG_OP_AVG) {
                AtomicAddF64(&g.val_lo, tqex_semantics::BitsToDouble(s.val_lo));
            } else if (as.agg_op == TQEX_GAGG_OP_MIN) {
                AtomicExtremumU64<true>(&g.val_lo, s.val_lo);
            } else if (as.agg_op == TQEX_GAGG_OP_MAX) {
                AtomicExtremumU64<false>(&g.val_lo, s.val_lo);
            }
        }
    }
}

__global__ void FinalizeZeroMatRepRowsKernel(const int32_t *greps, uint32_t num_tables,
                                             uint64_t ng, uint32_t *rep_o) {
    TQEX_HJ_GSTRIDE(g, ng) {
        const int32_t *rids = greps + static_cast<size_t>(g) * kMaxTablesInChain;
        rep_o[g] = static_cast<uint32_t>(rids[num_tables - 1u]);
    }
}

__global__ void InitZeroMatStatesKernel(ZeroMatAggSlot *st, uint64_t cap,
                                        const ZeroMatAggSpecDev *aggs, uint32_t na) {
    TQEX_HJ_GSTRIDE(i, cap * na) {
        st[i] = {(aggs[i % na].agg_op == TQEX_GAGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
    }
}
__global__ void FinalizeZeroMatAggColKernel(const ZeroMatAggSlot *st, uint64_t ng, uint32_t na,
                                            uint32_t ai, int32_t op, uint8_t idt, uint8_t odt,
                                            void *dst, uint64_t *vb, uint32_t *any_n) {
    TQEX_HJ_GSTRIDE(w, BitWords(ng)) {
        uint64_t m = 0ULL; bool hn = false;
        const uint64_t b = w << 6u, lim = (b + 64ULL < ng) ? (b + 64ULL) : ng;
        for (uint64_t g = b; g < lim; ++g) {
            const auto &s = st[g * na + ai]; bool ok = true;
            if (op == TQEX_GAGG_OP_COUNT_STAR || op == TQEX_GAGG_OP_COUNT) tqex_expr::StoreScalar64ToCol(dst, odt, g, s.count);
            else if (s.count == 0ULL) {
                ok = false; hn = true;
                if (odt == TQEX_TCR_I128) static_cast<TqexTcrI128 *>(dst)[g] = {0ULL, 0LL};
                else tqex_expr::StoreScalar64ToCol(dst, odt, g, 0ULL);
            } else if (op == TQEX_GAGG_OP_SUM_I128) {
                if (odt == TQEX_TCR_I128) static_cast<TqexTcrI128 *>(dst)[g] = {s.val_lo, s.val_hi};
                else tqex_expr::StoreScalar64ToCol(dst, odt, g, s.val_lo);
            } else if (op == TQEX_GAGG_OP_SUM_F64 || op == TQEX_GAGG_OP_AVG) {
                const double dv = tqex_semantics::BitsToDouble(s.val_lo) / (op == TQEX_GAGG_OP_AVG ? static_cast<double>(s.count) : 1.0);
                if (odt == TQEX_TCR_F32) static_cast<float *>(dst)[g] = static_cast<float>(dv); else static_cast<double *>(dst)[g] = dv;
            } else tqex_expr::StoreScalar64ToCol(dst, odt, g, OrderKeyToScalar(idt, s.val_lo));
            if (ok) m |= (1ULL << (g - b));
        }
        if (vb) vb[w] = m;
        if (hn && any_n) atomicOr(any_n, 1u);
    }
}
__global__ void FinalizeZeroMatFixedKeyKernel(ZeroMatAggCtxDev c, uint64_t ng, uint32_t ki,
                                              void *dst, uint64_t *vb, uint32_t *any_n, uint32_t *rep_o) {
    const auto &ks = c.keys[ki];
    TQEX_HJ_GSTRIDE(w, BitWords(ng)) {
        uint64_t m = 0ULL; bool hn = false;
        const uint64_t b = w << 6u, lim = (b + 64ULL < ng) ? (b + 64ULL) : ng;
        for (uint64_t g = b; g < lim; ++g) {
            const int32_t *rids = c.greps + static_cast<size_t>(g) * kMaxTablesInChain;
            if (rep_o && ki == 0u) rep_o[g] = static_cast<uint32_t>(rids[c.num_tables - 1u]);
            bool ok = false;
            if (ks.is_expr) {
                uint64_t v = 0ULL; tqex_expr::ExprStrSlice sl{};
                EvalExprBundle(*ks.expr, c.cols, rids, v, sl, ok, nullptr);
                tqex_expr::StoreScalar64ToCol(dst, ks.dtype, g, ok ? v : 0ULL);
            } else {
                const auto &kc = c.raw_kcols[ki]; const int32_t r = rids[c.raw_ktbl[ki]];
                ok = (r >= 0) && (!kc.has_nulls || RowIsValid(kc.valid_bits, static_cast<uint64_t>(r)));
                if (kc.dtype == TQEX_TCR_I128) static_cast<TqexTcrI128 *>(dst)[g] = ok ? static_cast<const TqexTcrI128 *>(kc.data)[r] : TqexTcrI128{0ULL, 0LL};
                else {
                    uint64_t v = 0ULL;
                    if (ok) tqex_expr::LoadScalar64FromCol(c.cols[ks.col_idx].col, static_cast<uint64_t>(r), v, ok);
                    tqex_expr::StoreScalar64ToCol(dst, ks.dtype, g, ok ? v : 0ULL);
                }
            }
            if (ok) m |= (1ULL << (g - b)); else hn = true;
        }
        if (vb) vb[w] = m;
        if (hn && any_n) atomicOr(any_n, 1u);
    }
}
__global__ void FinalizeZeroMatStrKeyPass1Kernel(ZeroMatAggCtxDev c, uint64_t ng, uint32_t ki,
                                                 uint32_t *lens, uint64_t *vb, uint32_t *any_n,
                                                 U64 *tot_b, uint32_t *rep_o) {
    const auto &ks = c.keys[ki];
    TQEX_HJ_GSTRIDE(w, BitWords(ng)) {
        uint64_t m = 0ULL; U64 wb = 0ULL; bool hn = false;
        const uint64_t b = w << 6u, lim = (b + 64ULL < ng) ? (b + 64ULL) : ng;
        for (uint64_t g = b; g < lim; ++g) {
            const int32_t *rids = c.greps + static_cast<size_t>(g) * kMaxTablesInChain;
            if (rep_o && ki == 0u) rep_o[g] = static_cast<uint32_t>(rids[c.num_tables - 1u]);
            bool ok = false; uint32_t len = 0u;
            if (ks.is_expr) {
                uint64_t v = 0ULL; tqex_expr::ExprStrSlice sl{};
                EvalExprBundle(*ks.expr, c.cols, rids, v, sl, ok, nullptr);
                if (ok) len = sl.len;
            } else {
                const auto &kc = c.raw_kcols[ki]; const int32_t r = rids[c.raw_ktbl[ki]];
                ok = (r >= 0) && (!kc.has_nulls || RowIsValid(kc.valid_bits, static_cast<uint64_t>(r)));
                if (ok) { uint64_t pf = 0ULL; (void)HashAndPrefixString(kc.str, static_cast<uint64_t>(r), len, pf); }
            }
            lens[g] = len; wb += len;
            if (ok) m |= (1ULL << (g - b)); else hn = true;
        }
        if (vb) vb[w] = m;
        if (hn && any_n) atomicOr(any_n, 1u);
        if (wb > 0ULL) atomicAdd(tot_b, wb);
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) lens[ng] = 0u;
}
__global__ void FinalizeZeroMatStrKeyPass2Kernel(ZeroMatAggCtxDev c, uint64_t ng, uint32_t ki,
                                                 const uint32_t *offs, uint8_t *chars) {
    const auto &ks = c.keys[ki];
    TQEX_HJ_GSTRIDE(g, ng) {
        const int32_t *rids = c.greps + static_cast<size_t>(g) * kMaxTablesInChain;
        uint8_t *dst = chars + offs[g];
        if (ks.is_expr) {
            uint64_t v = 0ULL; tqex_expr::ExprStrSlice sl{}; bool ok = false;
            EvalExprBundle(*ks.expr, c.cols, rids, v, sl, ok, nullptr);
            if (ok && sl.ptr) for (uint32_t i = 0u; i < sl.len; ++i) dst[i] = sl.ptr[i];
        } else {
            const auto &kc = c.raw_kcols[ki]; const int32_t r = rids[c.raw_ktbl[ki]];
            if (r >= 0 && (!kc.has_nulls || RowIsValid(kc.valid_bits, static_cast<uint64_t>(r)))) {
                JoinStringByteCursor cur; cur.Init(kc.str, static_cast<uint64_t>(r));
                uint32_t p = 0u; uint8_t b = 0u;
                while (cur.NextByte(b)) dst[p++] = b;
            }
        }
    }
}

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
};

__device__ inline uint32_t LookupOpenAddr(const JoinHashSlot16 *sl, uint64_t mask, uint64_t h,
                                          uint32_t &snext) {
    for (uint64_t pos = h & mask;; pos = (pos + 1ULL) & mask) {
        const JoinHashSlot16 s = sl[pos];
        if (s.hash64 == 0ULL) { snext = kNoNextDup; return kEmptyRowId; }
        if (s.hash64 == h) { snext = s.next_dup; return s.build_row_id; }
    }
}
template <bool kDirBkt>
__device__ inline int CheckCandidate(const CoreProbeParams &pm, uint32_t cur, uint64_t ph,
                                     uint64_t prow, uint64_t &bo) {
    if constexpr (kDirBkt) if (pm.dir_hashes[cur] != ph) return 0;
    bo = pm.brow_map ? static_cast<uint64_t>(pm.brow_map[cur]) : static_cast<uint64_t>(cur);
    if (!VerifyJoinRowPairExact(pm.bkeys, bo, pm.pkeys, prow, pm.nk, pm.ndf_mask)) return 0;
    const int32_t rids[2] = {static_cast<int32_t>(bo), static_cast<int32_t>(prow)};
    return EvalResidual3Valued(pm.res_expr, pm.cols, rids, pm.ovf_flag);
}

template <bool kSmem, bool kDirBkt, bool kZeroMat>
__global__ void CoreProbeKernel(CoreProbeParams pm) {
    __shared__ JoinHashSlot16 s_slots[kSmem ? kJ1SmemSlots : 1u];
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint64_t s_pruned[kBlockThreads];
    __shared__ uint64_t s_base;
    __shared__ ZeroMatAggSlot s_ungrp[kZeroMat ? TQEX_GROUPED_AGG_MAX_AGGS : 1u];
    if constexpr (kSmem) {
        const uint32_t cap = static_cast<uint32_t>(pm.cap_mask + 1ULL);
        for (uint32_t i = threadIdx.x; i < cap; i += kBlockThreads) s_slots[i] = pm.slots[i];
        __syncthreads();
    }
    const bool ungrp_smem = kZeroMat && (pm.agg.num_keys == 0u);
    if constexpr (kZeroMat) {
        if (ungrp_smem) {
            if (threadIdx.x < pm.agg.num_aggs) {
                s_ungrp[threadIdx.x] = {
                    (pm.agg.aggs[threadIdx.x].agg_op == TQEX_GAGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL,
                    0LL, 0ULL};
            }
            __syncthreads();
        }
    }
    const JoinHashSlot16 *ht = kSmem ? s_slots : pm.slots;
    const bool b_null = pm.b_has_null && (*pm.b_has_null != 0u);
    const uint64_t alim = ((pm.probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    uint64_t my_zm_matches = 0ULL;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t idx = bb + threadIdx.x;
        const bool act = (idx < pm.probe_rows);
        const uint64_t prow = act ? (pm.prow_map ? static_cast<uint64_t>(pm.prow_map[idx]) : idx) : 0ULL;
        uint32_t emit = 0u, head = kEmptyRowId, snext = kNoNextDup;
        int32_t first_b = -1; uint64_t ph = 0ULL, my_p = 0ULL;

        if (act) {
            bool nr = false, saw_rnull = false; uint32_t mcnt = 0u;
            bool skip = (pm.build_rows == 0ULL);
            if constexpr (kZeroMat) {
                if (!skip && pm.agg.global_fmask != nullptr && !RowIsValid(pm.agg.global_fmask, prow)) {
                    skip = true;
                }
            }
            if (!skip) {
                ph = HashMultiKeyRow(pm.pkeys, pm.nk, pm.ndf_mask, prow, nr);
                if (nr) skip = true;
            }
            if (!skip && !BloomPass(pm.bloom, pm.pkeys, pm.nk, prow, ph)) { skip = true; my_p = 1ULL; }
            if (!skip) {
                if constexpr (kDirBkt) {
                    const JoinHashSlot16 sl = ht[ph & pm.cap_mask];
                    head = sl.build_row_id; snext = sl.next_dup;
                    if (head != kEmptyRowId && snext == kNoNextDup && sl.hash64 != ph) head = kEmptyRowId;
                } else head = LookupOpenAddr(ht, pm.cap_mask, ph, snext);
                for (uint32_t cur = head; cur != kEmptyRowId; cur = (cur == head) ? snext : pm.dup_next[cur]) {
                    uint64_t bo = 0ULL;
                    const int rv = CheckCandidate<kDirBkt>(pm, cur, ph, prow, bo);
                    if (rv == 1) {
                        if (mcnt == 0u) first_b = static_cast<int32_t>(bo);
                        ++mcnt;
                        if (pm.bmatched_bits && (pm.join_kind == TQEX_JOIN_RIGHT || pm.join_kind == TQEX_JOIN_FULL)) {
                            atomicOr(&pm.bmatched_bits[bo >> 5u], 1u << (bo & 31u));
                        }
                        if constexpr (kZeroMat) {
                            if (pm.join_kind != TQEX_JOIN_ANTI && pm.join_kind != TQEX_JOIN_MARK && pm.join_kind != TQEX_JOIN_SINGLE) {
                                const int32_t rids[2] = {static_cast<int32_t>(bo), static_cast<int32_t>(prow)};
                                AccumulateZeroMatRow(pm.agg, rids, ungrp_smem ? s_ungrp : nullptr);
                                ++my_zm_matches;
                            }
                        }
                        if (pm.join_kind == TQEX_JOIN_SEMI || pm.join_kind == TQEX_JOIN_ANTI || pm.join_kind == TQEX_JOIN_MARK) break;
                        if (pm.join_kind == TQEX_JOIN_SINGLE && mcnt > 1u) { atomicOr(pm.single_err, 1u); break; }
                    } else if (rv < 0) saw_rnull = true;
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
                    AccumulateZeroMatRow(pm.agg, rids, ungrp_smem ? s_ungrp : nullptr);
                    ++my_zm_matches;
                }
            } else {
                emit = (pm.join_kind == TQEX_JOIN_INNER || pm.join_kind == TQEX_JOIN_RIGHT) ? mcnt
                     : (pm.join_kind == TQEX_JOIN_LEFT || pm.join_kind == TQEX_JOIN_FULL)   ? (mcnt ? mcnt : 1u)
                     : (pm.join_kind == TQEX_JOIN_SEMI)                                     ? (mcnt ? 1u : 0u)
                     : (pm.join_kind == TQEX_JOIN_ANTI)                                     ? (mcnt ? 0u : 1u)
                                                                                            : ((mcnt <= 1u) ? 1u : 0u);
            }
        }
        if (pm.bloom.enabled && pm.bloom_pruned) {
            const uint64_t bp = BlockReduceSum256U64(my_p, s_pruned);
            if (threadIdx.x == 0u && bp > 0ULL) atomicAdd(pm.bloom_pruned, bp);
        }
        if constexpr (!kZeroMat) if (pm.join_kind != TQEX_JOIN_MARK) {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(emit, s_scan, bt);
            if (threadIdx.x == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(pm.write_pos, bt)) : 0ULL;
            __syncthreads();
            if (emit == 1u && s_base + mo < pm.max_out_cap) {
                pm.p_out[s_base + mo] = static_cast<int32_t>(prow);
                pm.b_out[s_base + mo] = (pm.join_kind == TQEX_JOIN_ANTI) ? -1 : first_b;
            } else if (emit > 1u) {
                uint64_t d = s_base + mo;
                for (uint32_t cur = head; cur != kEmptyRowId; cur = (cur == head) ? snext : pm.dup_next[cur]) {
                    uint64_t bo = 0ULL;
                    if (CheckCandidate<kDirBkt>(pm, cur, ph, prow, bo) == 1) {
                        if (d < pm.max_out_cap) { pm.p_out[d] = static_cast<int32_t>(prow); pm.b_out[d] = static_cast<int32_t>(bo); }
                        ++d;
                    }
                }
            }
            __syncthreads();
        }
    }
    if constexpr (kZeroMat) {
        if (ungrp_smem) {
            __syncthreads();
            MergeSharedUngrpToGlobal(pm.agg, s_ungrp);
        }
        const uint64_t bm = BlockReduceSum256U64(my_zm_matches, s_pruned);
        if (threadIdx.x == 0u && bm > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(bm));
    }
}

template <bool kZeroMat>
__global__ void UnmatchedBuildKernel(const uint32_t *bm, uint64_t brows, uint64_t cap,
                                     int32_t *po, int32_t *bo, U64 *wp, ZeroMatAggCtxDev agg) {
    __shared__ uint32_t s_scan[kBlockThreads]; __shared__ uint64_t s_base;
    const uint64_t alim = ((brows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t b = bb + threadIdx.x;
        const bool um = (b < brows) && (((bm[b >> 5u] >> (b & 31u)) & 1u) == 0u);
        if constexpr (kZeroMat) {
            if (um) { const int32_t rids[2] = {static_cast<int32_t>(b), -1}; AccumulateZeroMatRow(agg, rids); atomicAdd(wp, 1ULL); }
        } else {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(um ? 1u : 0u, s_scan, bt);
            if (threadIdx.x == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(wp, bt)) : 0ULL;
            __syncthreads();
            if (um && s_base + mo < cap) { po[s_base + mo] = -1; bo[s_base + mo] = static_cast<int32_t>(b); }
            __syncthreads();
        }
    }
}
template <bool kZeroMat>
__global__ void AllUnmatchedSideKernel(uint64_t n, bool is_probe, int32_t *po, int32_t *bo, ZeroMatAggCtxDev agg) {
    TQEX_HJ_GSTRIDE(i, n) {
        const int32_t bi = is_probe ? -1 : static_cast<int32_t>(i), pi = is_probe ? static_cast<int32_t>(i) : -1;
        if constexpr (kZeroMat) { const int32_t rids[2] = {bi, pi}; AccumulateZeroMatRow(agg, rids); }
        else { po[i] = pi; bo[i] = bi; }
    }
}
__global__ void FillAllValidBitsKernel(uint64_t rows, uint64_t *vb) {
    TQEX_HJ_GSTRIDE(w, BitWords(rows)) {
        const uint64_t rem = rows - (w << 6u);
        vb[w] = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
    }
}

// ---------------------------------------------------------------------------
// 7. J3 Streaming Radix-Partitioned Hash Join Kernels
// ---------------------------------------------------------------------------

__global__ void J3HashHistKernel(const JoinKeyColumnDevice *keys, uint32_t nk, uint32_t ndfm,
                                 uint64_t rows, uint32_t pbits, JoinBloomDev bl, bool is_build,
                                 uint64_t *hashes, uint8_t *st, uint32_t *hist, uint32_t *has_nr, U64 *pruned) {
    __shared__ uint64_t s_p[kBlockThreads];
    const uint32_t sh = 64u - pbits, pm = (1u << pbits) - 1u;
    const uint64_t alim = ((rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t r = bb + threadIdx.x; uint64_t mp = 0ULL;
        if (r < rows) {
            bool nr = false;
            const uint64_t h = HashMultiKeyRow(keys, nk, ndfm, r, nr);
            hashes[r] = h;
            if (nr) { st[r] = 1u; if (is_build && has_nr) atomicOr(has_nr, 1u); }
            else if (!is_build && !BloomPass(bl, keys, nk, r, h)) { st[r] = 2u; mp = 1ULL; }
            else { st[r] = 0u; atomicAdd(&hist[(h >> sh) & pm], 1u); }
        }
        if (!is_build && bl.enabled && pruned) {
            const uint64_t bp = BlockReduceSum256U64(mp, s_p);
            if (threadIdx.x == 0u && bp > 0ULL) atomicAdd(pruned, bp);
        }
    }
}
__global__ void J3ScatterKernel(const uint64_t *h, const uint8_t *st, uint64_t rows, uint32_t pbits,
                                uint32_t *cur, uint32_t *prows, uint64_t *phashes) {
    const uint32_t sh = 64u - pbits, pm = (1u << pbits) - 1u;
    TQEX_HJ_GSTRIDE(r, rows) {
        if (st[r] == 0u) {
            const uint32_t d = atomicAdd(&cur[(h[r] >> sh) & pm], 1u);
            prows[d] = static_cast<uint32_t>(r); phashes[d] = h[r];
        }
    }
}
__global__ void J3BuildPartHTKernel(const uint64_t *ph, uint32_t cnt, JoinHashSlot16 *sl,
                                    uint64_t mask, uint32_t *dup_next) {
    TQEX_HJ_GSTRIDE(i, cnt) {
        const uint64_t h = ph[i];
        for (uint64_t pos = h & mask;; pos = (pos + 1ULL) & mask) {
            const U64 oh = atomicCAS(reinterpret_cast<U64 *>(&sl[pos].hash64), 0ULL, static_cast<U64>(h));
            if (oh == 0ULL || oh == static_cast<U64>(h)) {
                dup_next[i] = atomicExch(&sl[pos].build_row_id, static_cast<uint32_t>(i));
                atomicAdd(&sl[pos].next_dup, 1u);
                break;
            }
        }
    }
}
template <bool kZeroMat>
__global__ void J3InactiveProbesKernel(const uint8_t *pst, CoreProbeParams pm) {
    __shared__ uint32_t s_scan[kBlockThreads]; __shared__ uint64_t s_base;
    const bool bn = pm.b_has_null && (*pm.b_has_null != 0u);
    const bool emits = (pm.join_kind == TQEX_JOIN_LEFT || pm.join_kind == TQEX_JOIN_FULL ||
                        pm.join_kind == TQEX_JOIN_ANTI || pm.join_kind == TQEX_JOIN_SINGLE);
    const uint64_t alim = ((pm.probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t p = bb + threadIdx.x;
        const uint8_t st = (p < pm.probe_rows) ? pst[p] : 0u;
        const bool inact = (p < pm.probe_rows) && (st != 0u);
        if (inact && pm.join_kind == TQEX_JOIN_MARK) {
            pm.mark_vals[p] = 0u;
            if (pm.mark_vb) pm.mark_vb[p] = (pm.build_rows == 0ULL || (st != 1u && !bn)) ? 1u : 0u;
        }
        if constexpr (kZeroMat) {
            if (inact && emits) { const int32_t rids[2] = {-1, static_cast<int32_t>(p)}; AccumulateZeroMatRow(pm.agg, rids); atomicAdd(pm.write_pos, 1ULL); }
        } else if (pm.join_kind != TQEX_JOIN_MARK && emits) {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(inact ? 1u : 0u, s_scan, bt);
            if (threadIdx.x == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(pm.write_pos, bt)) : 0ULL;
            __syncthreads();
            if (inact && s_base + mo < pm.max_out_cap) { pm.p_out[s_base + mo] = static_cast<int32_t>(p); pm.b_out[s_base + mo] = -1; }
            __syncthreads();
        }
    }
}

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
        const bool ok = (r >= 0) && (!kc.has_nulls || RowIsValid(kc.valid_bits, static_cast<uint64_t>(r)));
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
        const bool bv = !bc.has_nulls || RowIsValid(bc.valid_bits, brow);
        const bool pv = (pr >= 0) && (!pc.has_nulls || RowIsValid(pc.valid_bits, static_cast<uint64_t>(pr)));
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
    __shared__ ZeroMatAggSlot s_ungrp[kZeroMat ? TQEX_GROUPED_AGG_MAX_AGGS : 1u];
    const bool ungrp_smem = kZeroMat && (agg.num_keys == 0u);
    if constexpr (kZeroMat) {
        if (ungrp_smem) {
            if (threadIdx.x < agg.num_aggs) {
                s_ungrp[threadIdx.x] = {
                    (agg.aggs[threadIdx.x].agg_op == TQEX_GAGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL,
                    0LL, 0ULL};
            }
            __syncthreads();
        }
    }
    const uint64_t alim = ((probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    uint64_t my_zm_matches = 0ULL;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t prow = bb + threadIdx.x; uint64_t mp = 0ULL;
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
                    AccumulateZeroMatRow(agg, rids, ungrp_smem ? s_ungrp : nullptr);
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
                        if (st.bloom.enabled && pr0 >= 0 && !BloomPass(st.bloom, st.pkeys, st.nk, static_cast<uint64_t>(pr0), h)) ++mp;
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
        if (bpruned) {
            const uint64_t bp = BlockReduceSum256U64(mp, s_p);
            if (threadIdx.x == 0u && bp > 0ULL) atomicAdd(bpruned, bp);
        }
    }
    if constexpr (kZeroMat) {
        if (ungrp_smem) {
            __syncthreads();
            MergeSharedUngrpToGlobal(agg, s_ungrp);
        }
        const uint64_t bm = BlockReduceSum256U64(my_zm_matches, s_p);
        if (threadIdx.x == 0u && bm > 0ULL) atomicAdd(wp, static_cast<U64>(bm));
    }
}

// ---------------------------------------------------------------------------
// 9. Host Orchestration Helpers (Zero-Mat Agg, Key Prep, Core & Chained Runs)
// ---------------------------------------------------------------------------

struct PreparedZeroMatHost {
    bool enabled = false;
    uint32_t num_tables = 2u, nk = 0u, na = 0u;
    uint64_t gcap = 1ULL, ht_cap = 1ULL;
    std::vector<ZeroMatKeySpecDev> keys;
    std::vector<JoinKeyColumnDevice> rkcols;
    std::vector<uint8_t> rktbl;
    std::vector<InlineExprBundle> kexprs, aexprs;
    std::vector<int32_t> kexpr_idx, aexpr_idx;
    std::vector<ZeroMatAggSpecDev> aggs;
    const uint64_t *gfmask = nullptr;
};

int32_t PrepareZeroMatHost(const TqexJoinPlanDesc *plan, TqexJoinResultDesc *res,
                           const std::vector<TqexTcrColumnView> &cflat,
                           const std::vector<uint8_t> &ctbl, uint32_t ntables, OwnedTempPool &pool,
                           PreparedZeroMatHost &o) {
    o = {};
    if (!plan->enable_zero_mat_agg_sink) return TQEX_JOIN_OK;
    const auto *ap = plan->chained_agg_plan_or_null; auto *ar = res->chained_agg_result_or_null;
    TQEX_HJ_CHK(!ap || !ar || ap->num_keys > TQEX_GROUPED_AGG_MAX_KEYS || ap->num_aggs == 0u ||
                ap->num_aggs > TQEX_GROUPED_AGG_MAX_AGGS || !ap->aggs || !ar->out_agg_cols ||
                (ap->num_keys > 0u && !ap->keys), TQEX_JOIN_ERR_INVALID_ARG);
    TQEX_HJ_CHK(ap->num_keys > 0u && ar->capacity_groups == 0ULL, TQEX_JOIN_ERR_BUFFER_TOO_SMALL);
    o.enabled = true; o.num_tables = ntables; o.nk = ap->num_keys; o.na = ap->num_aggs;
    o.gfmask = ap->d_global_filter_bitmask_or_null;
    o.gcap = o.nk ? std::max<uint64_t>(1ULL, ar->capacity_groups) : 1ULL;
    o.ht_cap = o.nk ? NextPow2(std::max<uint64_t>(128ULL, std::max(o.gcap, ap->ndv_hint) * 2ULL)) : 1ULL;
    o.keys.resize(o.nk); o.rkcols.resize(o.nk); o.rktbl.assign(o.nk, 0u); o.kexpr_idx.assign(o.nk, -1);

    for (uint32_t k = 0u; k < o.nk; ++k) {
        const auto &ks = ap->keys[k];
        TQEX_HJ_CHK(ks.collation_is_non_binary != 0u, TQEX_JOIN_ERR_NON_BINARY_COLLATION);
        o.keys[k] = {};
        if (ks.is_expr) {
            TQEX_HJ_CHK(!ks.expr_program_or_null, TQEX_JOIN_ERR_INVALID_ARG);
            InlineExprBundle b{}; b.prog = *ks.expr_program_or_null;
            const int32_t rc = ValidateMultiTableExpr(ks.expr_program_or_null, cflat, -1, b.meta);
            if (rc != TQEX_JOIN_OK) return rc;
            o.keys[k].is_expr = 1u; o.keys[k].dtype = b.prog.output_dtype;
            o.kexpr_idx[k] = static_cast<int32_t>(o.kexprs.size()); o.kexprs.push_back(b);
        } else {
            TQEX_HJ_CHK(ks.col_idx >= cflat.size(), TQEX_JOIN_ERR_INVALID_ARG);
            const int32_t rc = BuildJoinKeyColumnDev(cflat[ks.col_idx], cflat[ks.col_idx].row_count, 1u, pool, o.rkcols[k]);
            if (rc != TQEX_JOIN_OK) return rc;
            o.rktbl[k] = ctbl[ks.col_idx]; o.keys[k].col_idx = ks.col_idx;
            o.keys[k].dtype = static_cast<uint8_t>(cflat[ks.col_idx].dtype);
        }
        TQEX_HJ_CHK(ar->out_key_cols && ar->out_key_cols[k].dtype != static_cast<int32_t>(o.keys[k].dtype), TQEX_JOIN_ERR_INVALID_ARG);
    }
    o.aggs.resize(o.na); o.aexpr_idx.assign(o.na, -1);
    for (uint32_t a = 0u; a < o.na; ++a) {
        const auto &as = ap->aggs[a];
        TQEX_HJ_CHK(as.collation_is_non_binary != 0u, TQEX_JOIN_ERR_NON_BINARY_COLLATION);
        TQEX_HJ_CHK(as.val_transform != TQEX_GAGG_VAL_IDENTITY, TQEX_JOIN_ERR_UNSUPPORTED);
        TQEX_HJ_CHK(as.agg_op < TQEX_GAGG_OP_COUNT_STAR || as.agg_op > TQEX_GAGG_OP_MAX, TQEX_JOIN_ERR_UNSUPPORTED);
        const int32_t out_dt = ar->out_agg_cols[a].dtype;
        ZeroMatAggSpecDev d{as.agg_op, 0u, 0u, static_cast<uint8_t>(out_dt), 0u,
                            as.has_filter_mask ? uint8_t(1u) : uint8_t(0u), as.d_filter_bitmask_or_null, nullptr};
        if (as.agg_op != TQEX_GAGG_OP_COUNT_STAR) {
            if (as.has_expr_input) {
                TQEX_HJ_CHK(!as.expr_input_or_null, TQEX_JOIN_ERR_INVALID_ARG);
                InlineExprBundle b{}; b.prog = *as.expr_input_or_null;
                const int32_t rc = ValidateMultiTableExpr(as.expr_input_or_null, cflat, -1, b.meta);
                if (rc != TQEX_JOIN_OK) return rc;
                d.has_expr = 1u; d.in_dt = b.prog.output_dtype;
                o.aexpr_idx[a] = static_cast<int32_t>(o.aexprs.size()); o.aexprs.push_back(b);
            } else {
                TQEX_HJ_CHK(as.value_col_idx >= cflat.size(), TQEX_JOIN_ERR_INVALID_ARG);
                d.col_idx = as.value_col_idx; d.in_dt = static_cast<uint8_t>(cflat[as.value_col_idx].dtype);
            }
            TQEX_HJ_CHK(((as.agg_op >= TQEX_GAGG_OP_SUM_F64) && (d.in_dt == TQEX_TCR_VARCHAR || d.in_dt == TQEX_TCR_I128)) ||
                        (as.agg_op == TQEX_GAGG_OP_SUM_I128 && (d.in_dt == TQEX_TCR_VARCHAR || d.in_dt == TQEX_TCR_F32 || d.in_dt == TQEX_TCR_F64)),
                        TQEX_JOIN_ERR_UNSUPPORTED);
        }
        if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR || as.agg_op == TQEX_GAGG_OP_COUNT) {
            TQEX_HJ_CHK(out_dt != TQEX_TCR_I64 && out_dt != TQEX_TCR_U64, TQEX_JOIN_ERR_INVALID_ARG);
        } else if (as.agg_op == TQEX_GAGG_OP_SUM_I128) {
            TQEX_HJ_CHK(out_dt != TQEX_TCR_I128 && out_dt != TQEX_TCR_I64, TQEX_JOIN_ERR_UNSUPPORTED);
        } else if (as.agg_op == TQEX_GAGG_OP_SUM_F64 || as.agg_op == TQEX_GAGG_OP_AVG) {
            TQEX_HJ_CHK(out_dt != TQEX_TCR_F64 && out_dt != TQEX_TCR_F32, TQEX_JOIN_ERR_UNSUPPORTED);
        } else {
            TQEX_HJ_CHK(out_dt != static_cast<int32_t>(d.in_dt), TQEX_JOIN_ERR_INVALID_ARG);
        }
        o.aggs[a] = d;
    }
    return TQEX_JOIN_OK;
}

size_t ZeroMatFinalizeReserveBytes(const PreparedZeroMatHost &z) {
    if (!z.enabled) return 0u;
    size_t sb = 0u;
    (void)tqex_tcr_prim::ExclusiveSum(nullptr, sb, static_cast<const uint32_t *>(nullptr),
                                      static_cast<uint32_t *>(nullptr), static_cast<size_t>(z.gcap) + 1u, nullptr);
    size_t res = 0u;
    (void)AddAligned(res, 1u, sizeof(U64));
    (void)AddAligned(res, z.gcap + 1ULL, sizeof(uint32_t));
    (void)AddAligned(res, std::max<size_t>(4096u, sb), 1u);
    return res;
}

bool AddZeroMatScratch(const PreparedZeroMatHost &z, size_t &need) {
    if (!z.enabled) return true;
    size_t sb = 0u;
    (void)tqex_tcr_prim::ExclusiveSum(nullptr, sb, static_cast<const uint32_t *>(nullptr),
                                      static_cast<uint32_t *>(nullptr), static_cast<size_t>(z.gcap) + 1u, nullptr);
    return AddAligned(need, z.nk, sizeof(ZeroMatKeySpecDev)) && AddAligned(need, z.nk, sizeof(JoinKeyColumnDevice)) &&
           AddAligned(need, z.nk, 1u) && AddAligned(need, z.kexprs.size(), sizeof(InlineExprBundle)) &&
           AddAligned(need, z.na, sizeof(ZeroMatAggSpecDev)) && AddAligned(need, z.aexprs.size(), sizeof(InlineExprBundle)) &&
           AddAligned(need, z.ht_cap, sizeof(ZeroMatGroupSlot)) && AddAligned(need, z.gcap * kMaxTablesInChain, sizeof(int32_t)) &&
           AddAligned(need, z.gcap * z.na, sizeof(ZeroMatAggSlot)) && AddAligned(need, 4u, sizeof(uint32_t)) &&
           AddAligned(need, z.gcap + 1ULL, sizeof(uint32_t)) && AddAligned(need, std::max<size_t>(4096u, sb), 1u);
}

int32_t SetupZeroMatDevice(PreparedZeroMatHost &z, const MultiTableColDev *d_cols, uint32_t *d_ovf,
                           BumpAlloc &ba, hipStream_t st, ZeroMatAggCtxDev &c) {
    std::memset(&c, 0, sizeof(c));
    if (!z.enabled) return TQEX_JOIN_OK;
    auto *dk = z.kexprs.empty() ? nullptr : ba.Alloc<InlineExprBundle>(z.kexprs.size());
    auto *da = z.aexprs.empty() ? nullptr : ba.Alloc<InlineExprBundle>(z.aexprs.size());
    auto *dkeys = z.nk ? ba.Alloc<ZeroMatKeySpecDev>(z.nk) : nullptr;
    auto *drk = z.nk ? ba.Alloc<JoinKeyColumnDevice>(z.nk) : nullptr;
    auto *drt = z.nk ? ba.Alloc<uint8_t>(z.nk) : nullptr;
    auto *daggs = ba.Alloc<ZeroMatAggSpecDev>(z.na);
    auto *dgsl = z.nk ? ba.Alloc<ZeroMatGroupSlot>(z.ht_cap) : nullptr;
    auto *dgrp = z.nk ? ba.Alloc<int32_t>(z.gcap * kMaxTablesInChain) : nullptr;
    auto *dst = ba.Alloc<ZeroMatAggSlot>(z.gcap * z.na);
    auto *dctrl = ba.Alloc<uint32_t>(4u);
    TQEX_HJ_CHK(!daggs || !dst || !dctrl || (!z.kexprs.empty() && !dk) || (!z.aexprs.empty() && !da) ||
                (z.nk && (!dkeys || !drk || !drt || !dgsl || !dgrp)), TQEX_JOIN_ERR_DEVICE_ALLOC);
    for (uint32_t k = 0u; k < z.nk; ++k) if (z.kexpr_idx[k] >= 0) z.keys[k].expr = dk + z.kexpr_idx[k];
    for (uint32_t a = 0u; a < z.na; ++a) if (z.aexpr_idx[a] >= 0) z.aggs[a].expr = da + z.aexpr_idx[a];
    TQEX_HJ_CHK(!H2DAsync(dk, z.kexprs.data(), z.kexprs.size(), st) || !H2DAsync(da, z.aexprs.data(), z.aexprs.size(), st) ||
                !H2DAsync(dkeys, z.keys.data(), z.nk, st) || !H2DAsync(drk, z.rkcols.data(), z.nk, st) ||
                !H2DAsync(drt, z.rktbl.data(), z.nk, st) || (z.nk && !ZeroAsync(dgsl, z.ht_cap, st)) ||
                !H2DAsync(daggs, z.aggs.data(), z.na, st) || !ZeroAsync(dctrl, 4u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    InitZeroMatStatesKernel<<<GridFor(z.gcap * z.na), kBlockThreads, 0, st>>>(dst, z.gcap, daggs, z.na);
    TQEX_HJ_CHK(HipFail(hipGetLastError()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    c = {z.num_tables, z.nk, z.na, z.gcap, z.ht_cap - 1ULL, d_cols, drk, drt, dkeys, daggs,
         z.gfmask, dgsl, dgrp, dst, dctrl, dctrl + 1u, d_ovf};
    return TQEX_JOIN_OK;
}

int32_t FinalizeZeroMatHost(const PreparedZeroMatHost &z, const ZeroMatAggCtxDev &c,
                            TqexGroupAggResultDesc *ar, BumpAlloc &ba, hipStream_t st) {
    if (!z.enabled) return TQEX_JOIN_OK;
    uint32_t hc[2]{0u, 0u};
    TQEX_HJ_CHK(HipFail(hipMemcpyAsync(hc, c.num_groups, sizeof(hc), hipMemcpyDeviceToHost, st)) ||
                HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    if (hc[1] != 0u || (z.nk > 0u && hc[0] > z.gcap)) { ar->out_num_groups = hc[0]; return TQEX_JOIN_ERR_BUFFER_TOO_SMALL; }
    const uint64_t ng = z.nk ? static_cast<uint64_t>(hc[0]) : 1ULL;
    ar->out_num_groups = ng;
    ar->executed_variant = z.nk ? TQEX_GAGG_VARIANT_A4_GLOBAL_HASH : TQEX_GAGG_VARIANT_A0_TREE_RLE;
    ar->spill_triggered = 0u; ar->partitions_processed = 1u;
    if (ng == 0ULL) {
        if (ar->out_key_cols) {
            bool need_sync = false;
            for (uint32_t k = 0u; k < z.nk; ++k) {
                auto &okc = ar->out_key_cols[k];
                okc.row_count = 0ULL;
                okc.has_nulls = 0u;
                if (okc.dtype == TQEX_TCR_VARCHAR) {
                    okc.byte_count = 0ULL;
                    if (okc.offsets != nullptr) {
                        TQEX_HJ_CHK(!ZeroAsync(okc.offsets, 1u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
                        need_sync = true;
                    }
                }
            }
            if (need_sync) {
                TQEX_HJ_CHK(HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            }
        }
        for (uint32_t a = 0u; a < z.na; ++a) { ar->out_agg_cols[a].row_count = 0ULL; ar->out_agg_cols[a].has_nulls = 0u; }
        return TQEX_JOIN_OK;
    }

    uint32_t *d_any = c.num_groups + 2u;
    auto *d_stot = ba.Alloc<U64>(1u); auto *d_slen = ba.Alloc<uint32_t>(ng + 1ULL);
    size_t scan_tb = 0u;
    (void)tqex_tcr_prim::ExclusiveSum(nullptr, scan_tb, d_slen, d_slen, static_cast<size_t>(ng) + 1u, st);
    void *d_stmp = ba.AllocBytes(std::max<size_t>(256u, scan_tb));
    TQEX_HJ_CHK(!d_stot || !d_slen || !d_stmp, TQEX_JOIN_ERR_DEVICE_ALLOC);

    if (ar->out_key_cols) {
        for (uint32_t k = 0u; k < z.nk; ++k) {
            auto &okc = ar->out_key_cols[k]; uint32_t hn = 0u;
            TQEX_HJ_CHK(!ZeroAsync(d_any, 1u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            if (okc.dtype == TQEX_TCR_VARCHAR) {
                TQEX_HJ_CHK(!okc.offsets, TQEX_JOIN_ERR_INVALID_ARG);
                TQEX_HJ_CHK(!ZeroAsync(d_stot, 1u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
                FinalizeZeroMatStrKeyPass1Kernel<<<GridFor(BitWords(ng)), kBlockThreads, 0, st>>>(
                    c, ng, k, d_slen, okc.valid_bits, d_any, d_stot, ar->d_rep_row_ids_out);
                U64 htot = 0ULL;
                TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(&htot, d_stot, sizeof(htot), hipMemcpyDeviceToHost, st)) ||
                            HipFail(hipMemcpyAsync(&hn, d_any, sizeof(hn), hipMemcpyDeviceToHost, st)) || HipFail(hipStreamSynchronize(st)),
                            TQEX_JOIN_ERR_KERNEL_LAUNCH);
                if (htot > 0ULL && ((okc.byte_count > 0ULL && htot > okc.byte_count) ||
                                    (okc.byte_count == 0ULL && !okc.data))) {
                    okc.byte_count = htot;
                    return TQEX_JOIN_ERR_BUFFER_TOO_SMALL;
                }
                TQEX_HJ_CHK(htot > 0ULL && !okc.data, TQEX_JOIN_ERR_INVALID_ARG);
                size_t tb = scan_tb;
                TQEX_HJ_CHK(HipFail(tqex_tcr_prim::ExclusiveSum(d_stmp, tb, d_slen, okc.offsets, static_cast<size_t>(ng) + 1u, st)) ||
                            (okc.lengths && HipFail(hipMemcpyAsync(okc.lengths, d_slen, ng * sizeof(uint32_t), hipMemcpyDeviceToDevice, st))),
                            TQEX_JOIN_ERR_KERNEL_LAUNCH);
                if (htot) FinalizeZeroMatStrKeyPass2Kernel<<<GridFor(ng), kBlockThreads, 0, st>>>(c, ng, k, okc.offsets, static_cast<uint8_t *>(okc.data));
                TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
                okc.byte_count = htot;
            } else {
                TQEX_HJ_CHK(!okc.data, TQEX_JOIN_ERR_INVALID_ARG);
                FinalizeZeroMatFixedKeyKernel<<<GridFor(BitWords(ng)), kBlockThreads, 0, st>>>(
                    c, ng, k, okc.data, okc.valid_bits, d_any, ar->d_rep_row_ids_out);
                TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(&hn, d_any, sizeof(hn), hipMemcpyDeviceToHost, st)) ||
                            HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            }
            okc.row_count = ng; okc.has_nulls = hn ? 1u : 0u;
        }
    } else if (ar->d_rep_row_ids_out != nullptr && z.nk > 0u) {
        FinalizeZeroMatRepRowsKernel<<<GridFor(ng), kBlockThreads, 0, st>>>(
            c.greps, c.num_tables, ng, ar->d_rep_row_ids_out);
        TQEX_HJ_CHK(HipFail(hipGetLastError()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    }
    for (uint32_t a = 0u; a < z.na; ++a) {
        auto &oac = ar->out_agg_cols[a]; uint32_t hn = 0u;
        TQEX_HJ_CHK(!oac.data, TQEX_JOIN_ERR_INVALID_ARG);
        TQEX_HJ_CHK(!ZeroAsync(d_any, 1u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
        FinalizeZeroMatAggColKernel<<<GridFor(BitWords(ng)), kBlockThreads, 0, st>>>(
            c.states, ng, z.na, a, z.aggs[a].agg_op, z.aggs[a].in_dt, z.aggs[a].out_dt, oac.data, oac.valid_bits, d_any);
        TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(&hn, d_any, sizeof(hn), hipMemcpyDeviceToHost, st)) ||
                    HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
        oac.row_count = ng; oac.has_nulls = hn ? 1u : 0u;
    }
    return TQEX_JOIN_OK;
}

int32_t PrepareStageKeysHost(const TqexTcrTableDesc *btbls, uint32_t sidx, uint32_t nbuilds,
                             const std::vector<uint32_t> &bbase, const TqexTcrTableDesc &ptbl,
                             const TqexJoinPlanDesc &plan, int32_t dev, OwnedTempPool &pool,
                             std::vector<JoinKeyColumnDevice> &bkeys,
                             std::vector<JoinKeyColumnDevice> &pkeys, std::vector<uint8_t> &ptids) {
    TQEX_HJ_CHK(plan.num_keys == 0u, TQEX_JOIN_ERR_UNSUPPORTED);
    TQEX_HJ_CHK(plan.num_keys > TQEX_HASH_JOIN_MAX_KEYS || !plan.keys, TQEX_JOIN_ERR_INVALID_ARG);
    const auto &btbl = btbls[sidx];
    bkeys.resize(plan.num_keys); pkeys.resize(plan.num_keys);
    ptids.assign(plan.num_keys, static_cast<uint8_t>(nbuilds));

    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        const auto &ks = plan.keys[k];
        TQEX_HJ_CHK(ks.collation_is_non_binary != 0u, TQEX_JOIN_ERR_NON_BINARY_COLLATION);
        TQEX_HJ_CHK(ks.cmp_op != TQEX_JOIN_CMP_EQ, TQEX_JOIN_ERR_UNSUPPORTED);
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
        int32_t rc = BuildJoinKeyColumnDev(bv, btbl.row_count, ndf, pool, bkeys[k]);
        if (rc != TQEX_JOIN_OK) return rc;
        rc = BuildJoinKeyColumnDev(pv, prows, ndf, pool, pkeys[k]);
        if (rc != TQEX_JOIN_OK) return rc;
        ptids[k] = tid;
    }
    return TQEX_JOIN_OK;
}

inline void MarkExprReferencedCols(const TqexExprProgramDesc *prog, std::vector<uint8_t> &used) {
    if (!prog) return;
    const uint16_t nins = std::min<uint16_t>(prog->num_instructions, TQEX_EXPR_MAX_INSTRUCTIONS);
    for (uint16_t pc = 0u; pc < nins; ++pc) {
        const TqexExprInstr &ins = prog->instructions[pc];
        if (ins.opcode == TQEX_EOP_COLUMN && ins.src0_reg < used.size()) {
            used[ins.src0_reg] = 1u;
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
                used[ap->keys[k].col_idx] = 1u;
            }
        }
    }
    if (ap->aggs != nullptr) {
        const uint32_t na = std::min<uint32_t>(ap->num_aggs, TQEX_GROUPED_AGG_MAX_AGGS);
        for (uint32_t a = 0u; a < na; ++a) {
            if (ap->aggs[a].agg_op == TQEX_GAGG_OP_COUNT_STAR) continue;
            if (ap->aggs[a].has_expr_input != 0u) {
                MarkExprReferencedCols(ap->aggs[a].expr_input_or_null, used);
            } else if (ap->aggs[a].value_col_idx < used.size()) {
                used[ap->aggs[a].value_col_idx] = 1u;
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
            const bool should_mat =
                (mat_mask_or_null != nullptr && flat_idx < mat_mask_or_null->size() &&
                 (*mat_mask_or_null)[flat_idx] != 0u);
            if (should_mat && fv.storage_kind != TQEX_TCR_STORAGE_FLAT) {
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

inline int32_t SelectCoreVariant(const TqexJoinPlanDesc *p, uint64_t brows) {
    switch (p->variant_hint) {
    case TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST: return (brows <= kJ1MaxBuildRows) ? TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST : TQEX_JOIN_VARIANT_J2_CHAINED_PROBE;
    case TQEX_JOIN_VARIANT_J2_CHAINED_PROBE: return TQEX_JOIN_VARIANT_J2_CHAINED_PROBE;
    case TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED: return TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED;
    case TQEX_JOIN_VARIANT_AUTO: {
        if (brows <= kJ1MaxBuildRows) return TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST;
        const uint64_t est = NextPow2(brows * 2ULL) * sizeof(JoinHashSlot16) + brows * 4ULL;
        return ((p->vram_budget_bytes > 0ULL && est * 2ULL > p->vram_budget_bytes) || brows > 2000000ULL)
                   ? TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED : TQEX_JOIN_VARIANT_J2_CHAINED_PROBE;
    }
    default: return TQEX_JOIN_ERR_UNSUPPORTED;
    }
}
inline uint32_t ChooseJ3PartBits(const TqexJoinPlanDesc *p, uint64_t brows) {
    if (p->partition_bits > 0u) return std::min<uint32_t>(kMaxJ3PartBits, std::max<uint32_t>(1u, p->partition_bits));
    uint32_t bits = 4u;
    while (bits < 8u && (brows >> bits) > 16384ULL) ++bits;
    if (p->vram_budget_bytes > 0ULL) {
        while (bits < kMaxJ3PartBits &&
               NextPow2(std::max<uint64_t>(64ULL, (brows >> bits) * 4ULL)) * sizeof(JoinHashSlot16) > p->vram_budget_bytes / 4ULL) ++bits;
    }
    return bits;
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
    res->max_chain_len_observed = hf[1];
    res->bloom_pruned_rows = static_cast<uint64_t>(hc[1]);
    res->out_match_count = (plan->join_kind == TQEX_JOIN_MARK) ? prows : static_cast<uint64_t>(hc[0]);
    TQEX_HJ_CHK(hf[3] != 0u, TQEX_JOIN_ERR_EXPR_OVERFLOW);
    TQEX_HJ_CHK(hf[2] != 0u, TQEX_JOIN_SINGLE_MULTI_MATCH);
    TQEX_HJ_CHK(!za.enabled && plan->join_kind != TQEX_JOIN_MARK && res->out_match_count > max_cap, TQEX_JOIN_ERR_BUFFER_TOO_SMALL);
    return za.enabled ? FinalizeZeroMatHost(za, agg, res->chained_agg_result_or_null, ba, st) : TQEX_JOIN_OK;
}

int32_t RunEmptyCoreJoin(int32_t variant, const TqexJoinPlanDesc *plan, uint64_t brows, uint64_t prows,
                         uint64_t max_cap, const std::vector<MultiTableColDev> &hcols,
                         PreparedZeroMatHost &za, TqexJoinResultDesc *res, int32_t dev) {
    res->executed_variant = variant;
    const int32_t jk = plan->join_kind;
    size_t need = kScratchAlign * 4u;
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
    TQEX_HJ_CHK((!hcols.empty() && !d_cols) || !d_ovf, TQEX_JOIN_ERR_DEVICE_ALLOC);
    TQEX_HJ_CHK(!H2DAsync(d_cols, hcols.data(), hcols.size(), st) || !ZeroAsync(d_ovf, 1u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    ZeroMatAggCtxDev agg{};
    const int32_t zrc = SetupZeroMatDevice(za, d_cols, d_ovf, ba, st, agg);
    if (zrc != TQEX_JOIN_OK) return zrc;

    auto emit_side = [&](uint64_t cnt, bool is_probe) -> int32_t {
        res->out_match_count = cnt;
        if (za.enabled) AllUnmatchedSideKernel<true><<<GridFor(cnt), kBlockThreads, 0, st>>>(cnt, is_probe, nullptr, nullptr, agg);
        else {
            TQEX_HJ_CHK(cnt > max_cap, TQEX_JOIN_ERR_BUFFER_TOO_SMALL);
            TQEX_HJ_CHK(!res->d_probe_row_ids_out || !res->d_build_row_ids_out, TQEX_JOIN_ERR_INVALID_ARG);
            AllUnmatchedSideKernel<false><<<GridFor(cnt), kBlockThreads, 0, st>>>(cnt, is_probe, res->d_probe_row_ids_out, res->d_build_row_ids_out, agg);
        }
        return TQEX_JOIN_OK;
    };
    if (brows == 0ULL && prows > 0ULL) {
        if (jk == TQEX_JOIN_MARK) {
            TQEX_HJ_CHK(!res->d_mark_values_out, TQEX_JOIN_ERR_INVALID_ARG);
            TQEX_HJ_CHK(!ZeroAsync(res->d_mark_values_out, prows, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            if (res->d_mark_valid_bits_out) FillAllValidBitsKernel<<<GridFor(BitWords(prows)), kBlockThreads, 0, st>>>(prows, res->d_mark_valid_bits_out);
            res->out_match_count = prows;
        } else if (jk == TQEX_JOIN_LEFT || jk == TQEX_JOIN_FULL || jk == TQEX_JOIN_ANTI || jk == TQEX_JOIN_SINGLE) {
            const int32_t rc = emit_side(prows, true); if (rc != TQEX_JOIN_OK) return rc;
        }
    } else if (prows == 0ULL && brows > 0ULL && (jk == TQEX_JOIN_RIGHT || jk == TQEX_JOIN_FULL)) {
        const int32_t rc = emit_side(brows, false); if (rc != TQEX_JOIN_OK) return rc;
    }
    uint32_t hovf = 0u;
    TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(&hovf, d_ovf, sizeof(uint32_t), hipMemcpyDeviceToHost, st)) ||
                HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    TQEX_HJ_CHK(hovf != 0u, TQEX_JOIN_ERR_EXPR_OVERFLOW);
    const int32_t frc = za.enabled ? FinalizeZeroMatHost(za, agg, res->chained_agg_result_or_null, ba, st) : TQEX_JOIN_OK;
    guard.dirty = false;
    return frc;
}

int32_t ExecuteCoreJ1J2J3(int32_t variant, const TqexJoinPlanDesc *plan, uint64_t brows, uint64_t prows,
                          uint64_t max_cap, const std::vector<JoinKeyColumnDevice> &hb,
                          const std::vector<JoinKeyColumnDevice> &hp, const InlineExprBundle *hres,
                          const std::vector<MultiTableColDev> &hcols, PreparedZeroMatHost &za,
                          TqexJoinResultDesc *res, int32_t dev) {
    res->executed_variant = variant;
    const bool is_j3 = (variant == TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED);
    const bool use_smem = (variant == TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST);
    const bool dir_bkt = use_smem && (brows > kJ1OpenAddrMaxRows);
    const bool track_b = (plan->join_kind == TQEX_JOIN_RIGHT || plan->join_kind == TQEX_JOIN_FULL);
    const size_t bbw = track_b ? static_cast<size_t>((brows + 31ULL) >> 5u) : 0u;
    const bool need_mvb = (plan->join_kind == TQEX_JOIN_MARK && res->d_mark_valid_bits_out != nullptr);
    const uint32_t pbits = is_j3 ? ChooseJ3PartBits(plan, brows) : 0u;
    const uint32_t nparts = is_j3 ? (1u << pbits) : 0u;
    const uint64_t ht_cap = is_j3 ? std::min<uint64_t>(NextPow2(std::max<uint64_t>(256ULL, (brows / nparts + 1ULL) * 8ULL)), NextPow2(brows * 2ULL))
                                  : (dir_bkt ? static_cast<uint64_t>(kJ1SmemSlots) : NextPow2(brows * 2ULL));
    size_t scan_tb = 0u;
    TQEX_HJ_CHK(is_j3 && HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_tb, static_cast<const uint32_t *>(nullptr),
                                                             static_cast<uint32_t *>(nullptr), nparts + 1u, nullptr)),
                TQEX_JOIN_ERR_KERNEL_LAUNCH);
    size_t need = kScratchAlign * 14u;
    TQEX_HJ_CHK(!AddAligned(need, plan->num_keys * 2u, sizeof(JoinKeyColumnDevice)) ||
                !AddAligned(need, ht_cap, sizeof(JoinHashSlot16)) || !AddAligned(need, brows, sizeof(uint32_t)) ||
                (dir_bkt && !AddAligned(need, brows, sizeof(uint64_t))) || (track_b && !AddAligned(need, bbw, sizeof(uint32_t))) ||
                (hres && !AddAligned(need, 1u, sizeof(InlineExprBundle))) || !AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) ||
                (need_mvb && !AddAligned(need, prows, 1u)) || !AddZeroMatScratch(za, need) ||
                (is_j3 && (!AddAligned(need, brows, 21u) || !AddAligned(need, prows, 21u) ||
                           !AddAligned(need, (nparts + 1u) * 6u, sizeof(uint32_t)) || !AddAligned(need, scan_tb, 1u))),
                TQEX_JOIN_ERR_DEVICE_ALLOC);

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneFor(need), need, dev);
    TQEX_HJ_CHK(!sc || !sc.Ensure(need, kScratchAlign, dev), TQEX_JOIN_ERR_DEVICE_ALLOC);
    hipStream_t st = sc.stream(); StreamSyncGuard guard(st);
    TQEX_HJ_CHK(!fence.Wait(st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_bk = ba.Alloc<JoinKeyColumnDevice>(plan->num_keys), *d_pk = ba.Alloc<JoinKeyColumnDevice>(plan->num_keys);
    auto *d_bm = track_b ? ba.Alloc<uint32_t>(bbw) : nullptr;
    auto *d_re = hres ? ba.Alloc<InlineExprBundle>(1u) : nullptr;
    auto *d_cols = hcols.empty() ? nullptr : ba.Alloc<MultiTableColDev>(hcols.size());
    auto *d_mvb = need_mvb ? ba.Alloc<uint8_t>(prows) : nullptr;
    auto *d_u32 = ba.Alloc<uint32_t>(4u); auto *d_u64 = ba.Alloc<U64>(2u);
    TQEX_HJ_CHK(!d_bk || !d_pk || !d_u32 || !d_u64 || (track_b && !d_bm) || (hres && !d_re) ||
                (!hcols.empty() && !d_cols) || (need_mvb && !d_mvb), TQEX_JOIN_ERR_DEVICE_ALLOC);
    TQEX_HJ_CHK(!H2DAsync(d_bk, hb.data(), plan->num_keys, st) || !H2DAsync(d_pk, hp.data(), plan->num_keys, st) ||
                (hres && !H2DAsync(d_re, hres, 1u, st)) || !H2DAsync(d_cols, hcols.data(), hcols.size(), st) ||
                !ZeroAsync(d_u32, 4u, st) || !ZeroAsync(d_u64, 2u, st) || (track_b && !ZeroAsync(d_bm, bbw, st)),
                TQEX_JOIN_ERR_KERNEL_LAUNCH);
    ZeroMatAggCtxDev agg{};
    const int32_t zrc = SetupZeroMatDevice(za, d_cols, d_u32 + 3u, ba, st, agg);
    if (zrc != TQEX_JOIN_OK) return zrc;

    CoreProbeParams pm{d_bk, d_pk, plan->num_keys, plan->is_not_distinct_from_mask, plan->join_kind,
                       brows, prows, 0ULL, max_cap, nullptr, nullptr, nullptr, d_bm, d_u32,
                       MakeBloomDev(plan->bloom_pushdown_or_null), d_re, d_cols, nullptr, nullptr,
                       res->d_probe_row_ids_out, res->d_build_row_ids_out, res->d_mark_values_out,
                       d_mvb, d_u64, d_u64 + 1u, d_u32 + 2u, d_u32 + 3u, agg};
    if (!is_j3) {
        auto *d_sl = ba.Alloc<JoinHashSlot16>(ht_cap); auto *d_dn = ba.Alloc<uint32_t>(brows);
        auto *d_dh = dir_bkt ? ba.Alloc<uint64_t>(brows) : nullptr;
        TQEX_HJ_CHK(!d_sl || !d_dn || (dir_bkt && !d_dh), TQEX_JOIN_ERR_DEVICE_ALLOC);
        InitHashSlotsKernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(d_sl, ht_cap);
        if (dir_bkt) BuildHTKernel<true><<<GridFor(brows), kBlockThreads, 0, st>>>(d_bk, pm.nk, pm.ndf_mask, brows, d_sl, ht_cap - 1ULL, d_dn, d_dh, d_u32);
        else BuildHTKernel<false><<<GridFor(brows), kBlockThreads, 0, st>>>(d_bk, pm.nk, pm.ndf_mask, brows, d_sl, ht_cap - 1ULL, d_dn, nullptr, d_u32);
        FinalizeHTSlotsKernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(d_sl, ht_cap, d_dn, d_dh, d_u32 + 1u);
        pm.slots = d_sl; pm.cap_mask = ht_cap - 1ULL; pm.dup_next = d_dn; pm.dir_hashes = d_dh;
        const uint32_t pg = GridFor(prows);
        if (use_smem && dir_bkt) {
            if (za.enabled) CoreProbeKernel<true, true, true><<<pg, kBlockThreads, 0, st>>>(pm);
            else CoreProbeKernel<true, true, false><<<pg, kBlockThreads, 0, st>>>(pm);
        } else if (use_smem) {
            if (za.enabled) CoreProbeKernel<true, false, true><<<pg, kBlockThreads, 0, st>>>(pm);
            else CoreProbeKernel<true, false, false><<<pg, kBlockThreads, 0, st>>>(pm);
        } else {
            if (za.enabled) CoreProbeKernel<false, false, true><<<pg, kBlockThreads, 0, st>>>(pm);
            else CoreProbeKernel<false, false, false><<<pg, kBlockThreads, 0, st>>>(pm);
        }
    } else {
        auto *d_bh = ba.Alloc<uint64_t>(brows), *d_bph = ba.Alloc<uint64_t>(brows);
        auto *d_ph = ba.Alloc<uint64_t>(prows), *d_pph = ba.Alloc<uint64_t>(prows);
        auto *d_bs = ba.Alloc<uint8_t>(brows), *d_ps = ba.Alloc<uint8_t>(prows);
        auto *d_bpr = ba.Alloc<uint32_t>(brows), *d_ppr = ba.Alloc<uint32_t>(prows);
        auto *d_bhi = ba.Alloc<uint32_t>(nparts + 1u), *d_bof = ba.Alloc<uint32_t>(nparts + 1u), *d_bcu = ba.Alloc<uint32_t>(nparts + 1u);
        auto *d_phi = ba.Alloc<uint32_t>(nparts + 1u), *d_pof = ba.Alloc<uint32_t>(nparts + 1u), *d_pcu = ba.Alloc<uint32_t>(nparts + 1u);
        void *d_st = ba.AllocBytes(scan_tb);
        TQEX_HJ_CHK(!d_bh || !d_bph || !d_ph || !d_pph || !d_bs || !d_ps || !d_bpr || !d_ppr ||
                    !d_bhi || !d_bof || !d_bcu || !d_phi || !d_pof || !d_pcu || !d_st, TQEX_JOIN_ERR_DEVICE_ALLOC);
        TQEX_HJ_CHK(!ZeroAsync(d_bhi, nparts + 1u, st) || !ZeroAsync(d_phi, nparts + 1u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
        const JoinBloomDev no_bl{};
        J3HashHistKernel<<<GridFor(brows), kBlockThreads, 0, st>>>(d_bk, pm.nk, pm.ndf_mask, brows, pbits, no_bl, true, d_bh, d_bs, d_bhi, d_u32, nullptr);
        J3HashHistKernel<<<GridFor(prows), kBlockThreads, 0, st>>>(d_pk, pm.nk, pm.ndf_mask, prows, pbits, pm.bloom, false, d_ph, d_ps, d_phi, nullptr, d_u64 + 1u);
        size_t tb = scan_tb;
        TQEX_HJ_CHK(HipFail(tqex_tcr_prim::ExclusiveSum(d_st, tb, d_bhi, d_bof, nparts + 1u, st)) ||
                    HipFail(tqex_tcr_prim::ExclusiveSum(d_st, tb, d_phi, d_pof, nparts + 1u, st)) ||
                    HipFail(hipMemcpyAsync(d_bcu, d_bof, (nparts + 1u) * sizeof(uint32_t), hipMemcpyDeviceToDevice, st)) ||
                    HipFail(hipMemcpyAsync(d_pcu, d_pof, (nparts + 1u) * sizeof(uint32_t), hipMemcpyDeviceToDevice, st)),
                    TQEX_JOIN_ERR_KERNEL_LAUNCH);
        J3ScatterKernel<<<GridFor(brows), kBlockThreads, 0, st>>>(d_bh, d_bs, brows, pbits, d_bcu, d_bpr, d_bph);
        J3ScatterKernel<<<GridFor(prows), kBlockThreads, 0, st>>>(d_ph, d_ps, prows, pbits, d_pcu, d_ppr, d_pph);
        if (za.enabled) J3InactiveProbesKernel<true><<<GridFor(prows), kBlockThreads, 0, st>>>(d_ps, pm);
        else J3InactiveProbesKernel<false><<<GridFor(prows), kBlockThreads, 0, st>>>(d_ps, pm);
        std::vector<uint32_t> hbo(nparts + 1u), hpo(nparts + 1u);
        TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(hbo.data(), d_bof, (nparts + 1u) * sizeof(uint32_t), hipMemcpyDeviceToHost, st)) ||
                    HipFail(hipMemcpyAsync(hpo.data(), d_pof, (nparts + 1u) * sizeof(uint32_t), hipMemcpyDeviceToHost, st)) ||
                    HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
        uint32_t max_pb = 0u;
        for (uint32_t k = 0u; k < nparts; ++k) max_pb = std::max(max_pb, hbo[k + 1u] - hbo[k]);
        const uint64_t p_ht_cap = NextPow2(static_cast<uint64_t>(max_pb) * 2ULL);
        const size_t fin_reserve = ZeroMatFinalizeReserveBytes(za);
        size_t j3_part_bytes = 0u;
        const bool j3_fits_ba =
            AddAligned(j3_part_bytes, p_ht_cap, sizeof(JoinHashSlot16)) &&
            (!max_pb || AddAligned(j3_part_bytes, max_pb, sizeof(uint32_t))) &&
            ba.cap >= ba.off && (ba.cap - ba.off) >= (j3_part_bytes + fin_reserve);
        OwnedTempPool fb;
        auto *d_psl = j3_fits_ba ? ba.Alloc<JoinHashSlot16>(p_ht_cap) : fb.Alloc<JoinHashSlot16>(p_ht_cap);
        auto *d_pdn = max_pb ? (j3_fits_ba ? ba.Alloc<uint32_t>(max_pb) : fb.Alloc<uint32_t>(max_pb)) : nullptr;
        TQEX_HJ_CHK(!d_psl || (max_pb && !d_pdn), TQEX_JOIN_ERR_DEVICE_ALLOC);
        pm.bloom = no_bl; pm.bloom_pruned = nullptr; pm.slots = d_psl; pm.dup_next = d_pdn;
        for (uint32_t k = 0u; k < nparts; ++k) {
            const uint32_t bs = hbo[k], bc = hbo[k + 1u] - bs, ps = hpo[k], pc = hpo[k + 1u] - ps;
            if (pc == 0u || (bc == 0u && plan->join_kind == TQEX_JOIN_INNER)) continue;
            const uint64_t ck = bc ? NextPow2(static_cast<uint64_t>(bc) * 2ULL) : 64ULL;
            InitHashSlotsKernel<<<GridFor(ck), kBlockThreads, 0, st>>>(d_psl, ck);
            if (bc > 0u) {
                J3BuildPartHTKernel<<<GridFor(bc), kBlockThreads, 0, st>>>(d_bph + bs, bc, d_psl, ck - 1ULL, d_pdn);
                FinalizeHTSlotsKernel<<<GridFor(ck), kBlockThreads, 0, st>>>(d_psl, ck, d_pdn, nullptr, d_u32 + 1u);
            }
            pm.probe_rows = pc; pm.cap_mask = ck - 1ULL; pm.prow_map = d_ppr + ps; pm.brow_map = bc ? (d_bpr + bs) : nullptr;
            if (za.enabled) CoreProbeKernel<false, false, true><<<GridFor(pc), kBlockThreads, 0, st>>>(pm);
            else CoreProbeKernel<false, false, false><<<GridFor(pc), kBlockThreads, 0, st>>>(pm);
        }
    }
    const int32_t frc = FinishCorePostProbe(plan, brows, prows, max_cap, track_b, need_mvb, d_bm, d_mvb, d_u32, d_u64, za, agg, res, ba, st);
    guard.dirty = false;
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
    TQEX_HJ_CHK(plan->enable_zero_mat_agg_sink != 0u && plan->join_kind != TQEX_JOIN_INNER,
                TQEX_JOIN_ERR_UNSUPPORTED);
    TQEX_HJ_CHK(build_table->row_count > static_cast<uint64_t>(INT32_MAX) ||
                probe_table->row_count > static_cast<uint64_t>(INT32_MAX), TQEX_JOIN_ERR_UNSUPPORTED);
    result_inout->out_match_count = 0ULL; result_inout->max_chain_len_observed = 0u; result_inout->bloom_pruned_rows = 0ULL;
    const int32_t variant = SelectCoreVariant(plan, build_table->row_count);
    if (variant < 0) return variant;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_JOIN_OK) return drc;

    OwnedTempPool temp_pool;
    std::vector<JoinKeyColumnDevice> hb, hp; std::vector<uint8_t> ptbl;
    const int32_t krc = PrepareStageKeysHost(build_table, 0u, 1u, {0u, build_table->num_cols},
                                             *probe_table, *plan, device_id, temp_pool, hb, hp, ptbl);
    if (krc != TQEX_JOIN_OK) return krc;

    std::vector<TqexTcrColumnView> cflat; std::vector<uint8_t> ctbl; std::vector<MultiTableColDev> hcols;
    if (plan->residual_expr_or_null || plan->enable_zero_mat_agg_sink) {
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
    if (!za.enabled) {
        TQEX_HJ_CHK(plan->join_kind == TQEX_JOIN_MARK && probe_table->row_count > 0ULL && !result_inout->d_mark_values_out, TQEX_JOIN_ERR_INVALID_ARG);
        TQEX_HJ_CHK(plan->join_kind != TQEX_JOIN_MARK && max_cap > 0ULL && (!result_inout->d_probe_row_ids_out || !result_inout->d_build_row_ids_out), TQEX_JOIN_ERR_INVALID_ARG);
    }
    return (build_table->row_count == 0ULL || probe_table->row_count == 0ULL)
               ? RunEmptyCoreJoin(variant, plan, build_table->row_count, probe_table->row_count, max_cap, hcols, za, result_inout, device_id)
               : ExecuteCoreJ1J2J3(variant, plan, build_table->row_count, probe_table->row_count, max_cap, hb, hp, hres_p, hcols, za, result_inout, device_id);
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
            TQEX_HJ_CHK(stage_plans[s].join_kind != TQEX_JOIN_INNER, TQEX_JOIN_ERR_UNSUPPORTED);
        }
    }
    OwnedTempPool temp_pool;
    std::vector<uint32_t> bbase(num_build_tables + 1u, 0u);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        bbase[s + 1u] = bbase[s] + build_tables[s].num_cols;
    }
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
            if (build_tables[s].row_count == 0ULL) {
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
        guard.dirty = false;
        return frc;
    }

    std::vector<uint64_t> hcaps(num_build_tables, 64ULL);
    size_t need = kScratchAlign * 12u;
    TQEX_HJ_CHK(!AddAligned(need, num_build_tables, sizeof(ChainedStageDev)) || !AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) ||
                !AddAligned(need, sres.size(), sizeof(InlineExprBundle)) || !AddZeroMatScratch(za, need), TQEX_JOIN_ERR_DEVICE_ALLOC);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        const uint64_t br = build_tables[s].row_count; hcaps[s] = br ? NextPow2(br * 2ULL) : 64ULL;
        TQEX_HJ_CHK(!AddAligned(need, sbk[s].size() * 2u, sizeof(JoinKeyColumnDevice)) || !AddAligned(need, spt[s].size(), 1u) ||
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
        const uint32_t pg = GridFor(probe_table->row_count);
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
    guard.dirty = false;
    return frc;
}

} // extern "C"
