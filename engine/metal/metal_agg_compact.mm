// General sparse-filtered compaction & exact Partition-0 unordered LIMIT aggregation for Metal 4.
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

namespace m8 {
namespace {
using Column = TenzzaColumnView;
using U32 = uint32_t;
using U64 = uint64_t;

struct CmpBuf {
    void *ptr = nullptr;
    CmpBuf() = default;
    CmpBuf(const CmpBuf &) = delete;
    CmpBuf &operator=(const CmpBuf &) = delete;
    CmpBuf(CmpBuf &&o) noexcept : ptr(std::exchange(o.ptr, nullptr)) {}
    CmpBuf &operator=(CmpBuf &&o) noexcept {
        if (this != &o) {
            if (ptr) tenzza_device_free(ptr, 0);
            ptr = std::exchange(o.ptr, nullptr);
        }
        return *this;
    }
    ~CmpBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t bytes) {
        if (ptr) { tenzza_device_free(ptr, 0); ptr = nullptr; }
        return tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) == 0 && ptr != nullptr;
    }
    U32 *u32() const { return static_cast<U32 *>(ptr); }
    U64 *u64() const { return static_cast<U64 *>(ptr); }
};

inline size_t scalarWidth(int dt) {
    switch (dt) {
        case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 1u;
        case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
        case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
        case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 8u;
        case TENZZA_DTYPE_I128: return 16u;
        default: return 0u;
    }
}

struct CompactStorage {
    std::vector<Column> cols;
    std::vector<CmpBuf> owned;
};

bool collectReferencedCols(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                           const TenzzaAggFusedExprInput *fusion, std::vector<uint8_t> &used) {
    used.assign(input.num_cols, 0u);
    auto markProg = [&](const TenzzaExprProgramDesc *prog) -> bool {
        if (!prog) return true;
        for (U32 pc = 0u; pc < prog->num_instructions; ++pc) {
            const auto &ins = prog->instructions[pc];
            if (ins.opcode == TENZZA_EOP_COLUMN) {
                if (ins.src0_reg >= input.num_cols) return false;
                used[ins.src0_reg] = 1u;
            }
        }
        return true;
    };
    for (U32 k = 0u; k < plan.num_keys; ++k) {
        const auto *kp = (fusion && fusion->key_progs_or_null) ? fusion->key_progs_or_null[k] : nullptr;
        if (kp) {
            if (fusion->key_prog_cols_or_null && fusion->key_prog_cols_or_null[k]) return false;
            if (!markProg(kp)) return false;
        } else if (plan.keys[k].is_expr) {
            if (!markProg(plan.keys[k].expr_program_or_null)) return false;
        } else {
            if (plan.keys[k].col_idx >= input.num_cols) return false;
            used[plan.keys[k].col_idx] = 1u;
        }
    }
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        const auto &sp = plan.aggs[a];
        if (sp.has_filter_mask && sp.d_filter_bitmask_or_null) return false;
        const auto *ap = (fusion && fusion->agg_progs_or_null) ? fusion->agg_progs_or_null[a] : nullptr;
        if (ap) {
            if (fusion->agg_prog_cols_or_null && fusion->agg_prog_cols_or_null[a]) return false;
            if (!markProg(ap)) return false;
        } else if (sp.has_expr_input) {
            if (!markProg(sp.expr_input_or_null)) return false;
        } else if (sp.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (sp.value_col_idx >= input.num_cols) return false;
            used[sp.value_col_idx] = 1u;
        }
    }
    return true;
}

bool gatherCompactTable(const TenzzaTableDesc &input, const std::vector<uint8_t> &used,
                        const U32 *rowIdsDev, U32 count, CompactStorage &st) {
    st.cols.assign(input.cols, input.cols + input.num_cols);
    const size_t maskBytes = ((size_t(count) + 63u) / 64u) * 8u;
    bool rowIdsSynced = false;
    auto ensureSynced = [&]() -> bool {
        if (rowIdsSynced) return true;
        if (m8::isPtrPending(rowIdsDev) && !m8::flush()) return false;
        rowIdsSynced = true;
        return true;
    };
    for (U32 c = 0u; c < input.num_cols; ++c) {
        if (!used[c]) continue;
        const Column &src = input.cols[c];
        if (src.d_indexed_row_ids) return false;
        Column dst{};
        dst.dtype = src.dtype;
        dst.row_count = count;
        if (src.dtype == TENZZA_DTYPE_VARCHAR) {
            if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && src.d_dict_codes) {
                // Gather only U32 codes (+ optional row validity) 鈥?ZERO string byte copy!
                CmpBuf codesBuf, validBuf;
                if (!codesBuf.alloc(std::max<size_t>(16u, size_t(count) * 4u))) return false;
                if (src.d_valid_bits && !validBuf.alloc(std::max<size_t>(8u, maskBytes))) return false;
                Column cSrc{};
                cSrc.dtype = TENZZA_DTYPE_U32;
                cSrc.storage_kind = TENZZA_STORAGE_FLAT;
                cSrc.row_count = src.row_count;
                cSrc.d_data = const_cast<U32 *>(src.d_dict_codes);
                cSrc.d_valid_bits = src.d_valid_bits;
                cSrc.has_nulls = src.has_nulls;
                Column cDst{};
                cDst.dtype = TENZZA_DTYPE_U32;
                cDst.storage_kind = TENZZA_STORAGE_FLAT;
                cDst.row_count = count;
                cDst.d_data = codesBuf.ptr;
                cDst.d_valid_bits = validBuf.u64();
                if (tenzza_prim_gather(&cSrc, reinterpret_cast<const int32_t *>(rowIdsDev), count, 0, &cDst, 0) != 0) {
                    return false;
                }
                dst = src;
                dst.row_count = count;
                dst.d_dict_codes = codesBuf.u32();
                dst.d_valid_bits = validBuf.u64();
                st.owned.push_back(std::move(codesBuf));
                if (validBuf.ptr) st.owned.push_back(std::move(validBuf));
                st.cols[c] = dst;
                continue;
            }
            if (src.storage_kind != TENZZA_STORAGE_FLAT || !src.d_offs) return false;
            if (!ensureSynced()) return false;
            if ((m8::isPtrPending(src.d_offs) || m8::isPtrPending(src.d_lens)) && !m8::flush()) return false;
            size_t totalBytes = 0u;
            const U32 *offs = src.d_offs;
            const U32 *lens = src.d_lens;
            const U64 *vb = src.d_valid_bits;
            for (U32 i = 0u; i < count; ++i) {
                U32 r = rowIdsDev[i];
                if (vb && (((vb[r >> 6u] >> (r & 63u)) & 1ull) == 0ull)) continue;
                U32 len = lens ? lens[r] : (offs[r + 1u] - offs[r]);
                totalBytes += len;
            }
            if (totalBytes > (256ull << 20)) return false;
            CmpBuf dataBuf, offsBuf, lensBuf, validBuf;
            if (!dataBuf.alloc(std::max<size_t>(16u, totalBytes)) ||
                !offsBuf.alloc(size_t(count + 1u) * 4u) ||
                !lensBuf.alloc(std::max<size_t>(16u, size_t(count) * 4u))) {
                return false;
            }
            if (src.d_valid_bits && !validBuf.alloc(std::max<size_t>(8u, maskBytes))) return false;
            dst.storage_kind = TENZZA_STORAGE_FLAT;
            dst.byte_count = totalBytes;
            dst.d_data = dataBuf.ptr;
            dst.d_offs = offsBuf.u32();
            dst.d_lens = lensBuf.u32();
            dst.d_valid_bits = validBuf.u64();
            if (tenzza_prim_gather(&src, reinterpret_cast<const int32_t *>(rowIdsDev), count, 0, &dst, 0) != 0) {
                return false;
            }
            st.owned.push_back(std::move(dataBuf));
            st.owned.push_back(std::move(offsBuf));
            st.owned.push_back(std::move(lensBuf));
            if (validBuf.ptr) st.owned.push_back(std::move(validBuf));
            st.cols[c] = dst;
            continue;
        }
        size_t w = scalarWidth(src.dtype);
        if (!w || src.storage_kind != TENZZA_STORAGE_FLAT || !src.d_data) return false;
        CmpBuf dataBuf, validBuf;
        if (!dataBuf.alloc(std::max<size_t>(16u, size_t(count) * w))) return false;
        if (src.d_valid_bits && !validBuf.alloc(std::max<size_t>(8u, maskBytes))) return false;
        dst.storage_kind = TENZZA_STORAGE_FLAT;
        dst.byte_count = size_t(count) * w;
        dst.d_data = dataBuf.ptr;
        dst.d_valid_bits = validBuf.u64();
        if (tenzza_prim_gather(&src, reinterpret_cast<const int32_t *>(rowIdsDev), count, 0, &dst, 0) != 0) {
            return false;
        }
        st.owned.push_back(std::move(dataBuf));
        if (validBuf.ptr) st.owned.push_back(std::move(validBuf));
        st.cols[c] = dst;
    }
    return true;
}

struct Part0KeyDesc {
    U64 data, valid, offs, lens, codes, dictValid;
    U32 dtype, encKind, byteCount, pad;
};
struct Part0Cfg {
    U32 rows, numKeys, partMask, maxOut;
    U64 globalMask;
    Part0KeyDesc keys[3];
};

bool fillPart0Key(const Column &c, U64 rows, Part0KeyDesc &kd) {
    kd = {};
    if (c.d_indexed_row_ids) return false;
    kd.dtype = U32(c.dtype);
    if (c.dtype == TENZZA_DTYPE_VARCHAR) {
        if (c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && c.d_dict_codes) {
            kd.encKind = c.dict_is_canonical ? 1u : 2u;
            kd.byteCount = U32(c.byte_count);
            if (rows && !m8::resolveSpan(c.d_dict_codes, size_t(rows) * 4u, kd.codes)) return false;
            if (c.d_dict_valid_bits && c.dict_cardinality &&
                !m8::resolveSpan(c.d_dict_valid_bits, ((size_t(c.dict_cardinality) + 63u) / 64u) * 8u, kd.dictValid)) {
                return false;
            }
            if (kd.encKind == 2u) {
                if (c.byte_count && !m8::resolveSpan(c.d_data, size_t(c.byte_count), kd.data)) return false;
                if (c.dict_cardinality && !m8::resolveSpan(c.d_offs, (size_t(c.dict_cardinality) + 1u) * 4u, kd.offs)) return false;
                if (c.d_lens && c.dict_cardinality && !m8::resolveSpan(c.d_lens, size_t(c.dict_cardinality) * 4u, kd.lens)) return false;
            }
        } else if (c.storage_kind == TENZZA_STORAGE_FLAT && c.d_offs) {
            kd.encKind = 0u;
            kd.byteCount = U32(c.byte_count);
            if (c.byte_count && !m8::resolveSpan(c.d_data, size_t(c.byte_count), kd.data)) return false;
            if (rows && !m8::resolveSpan(c.d_offs, (size_t(rows) + 1u) * 4u, kd.offs)) return false;
            if (c.d_lens && rows && !m8::resolveSpan(c.d_lens, size_t(rows) * 4u, kd.lens)) return false;
        } else {
            return false;
        }
    } else {
        size_t w = scalarWidth(c.dtype);
        if (!w || w > 8u || c.storage_kind != TENZZA_STORAGE_FLAT || !c.d_data) return false;
        kd.encKind = 0u;
        if (rows && !m8::resolveSpan(c.d_data, size_t(rows) * w, kd.data)) return false;
    }
    if (c.d_valid_bits && rows && !m8::resolveSpan(c.d_valid_bits, ((size_t(rows) + 63u) / 64u) * 8u, kd.valid)) {
        return false;
    }
    return true;
}
} // namespace

int tryUnorderedLimitPart0(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan, TenzzaAggResultDesc &out) {
    if (m8::specializationsDisabled()) return 1;
    if (!plan.has_limit || plan.order_by_agg_idx != UINT32_MAX) return 1;
    const U64 rows = input.row_count;
    const U64 targetK = plan.offset_m + plan.limit_k;
    if (rows < 262144ull || rows > UINT32_MAX || targetK == 0ull || targetK > 1024ull) return 1;
    if (plan.num_keys == 0u || plan.num_keys > 3u) return 1;
    if (plan.ndv_hint > 0ull && plan.ndv_hint < targetK * 64ull) return 1;
    if (plan.variant_hint != TENZZA_AGG_VARIANT_AUTO &&
        plan.variant_hint != TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED &&
        plan.variant_hint != TENZZA_AGG_VARIANT_A4_GLOBAL_HASH) return 1;
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        if (plan.aggs[a].has_filter_mask || plan.aggs[a].has_expr_input) return 1;
    }

    Part0Cfg cfg{};
    cfg.rows = U32(rows);
    cfg.numKeys = plan.num_keys;
    const U32 partDiv = (rows >= 2000000ull) ? 256u : 64u;
    cfg.partMask = partDiv - 1u;
    cfg.maxOut = U32(std::min<U64>(rows, std::max<U64>(65536ull, (rows / partDiv) * 4ull)));
    if (plan.d_global_filter_bitmask_or_null) {
        if (!m8::resolveSpan(plan.d_global_filter_bitmask_or_null, ((rows + 63ull) / 64ull) * 8ull, cfg.globalMask)) {
            return 1;
        }
    }
    for (U32 k = 0u; k < plan.num_keys; ++k) {
        if (plan.keys[k].is_expr || plan.keys[k].col_idx >= input.num_cols) return 1;
        if (!fillPart0Key(input.cols[plan.keys[k].col_idx], rows, cfg.keys[k])) return 1;
    }

    CmpBuf rowIdsBuf, cntBuf;
    if (!rowIdsBuf.alloc(size_t(cfg.maxOut) * 4u) || !cntBuf.alloc(8u)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    {
        m8::BatchScope batch;
        if (!m8::fillZero(cntBuf.ptr, 8u)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        const size_t simdRows = ((size_t(rows) + 31u) / 32u) * 32u;
        if (!m8::dispatch("agg_part0_select", simdRows, {rowIdsBuf.ptr, cntBuf.ptr}, &cfg, sizeof(cfg))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    const U32 p0Count = cntBuf.u32()[0];
    const U32 ovf = cntBuf.u32()[1];
    if (ovf != 0u || p0Count < targetK || p0Count > cfg.maxOut) return 1;

    std::vector<uint8_t> used;
    if (!collectReferencedCols(input, plan, nullptr, used)) return 1;
    CompactStorage st;
    if (!gatherCompactTable(input, used, rowIdsBuf.u32(), p0Count, st)) return 1;

    TenzzaTableDesc cTable = input;
    cTable.row_count = p0Count;
    cTable.cols = st.cols.data();

    // Run full aggregation on Partition 0 only (all groups produced are 100% exact!)
    TenzzaAggPlanDesc cPlan = plan;
    cPlan.has_limit = 0u;
    cPlan.d_global_filter_bitmask_or_null = nullptr;

    // Allocate temporary output buffers sized to p0Count (only ~39K rows!)
    CmpBuf p0Reps, p0AggData[TENZZA_AGG_MAX_AGGS], p0AggValid[TENZZA_AGG_MAX_AGGS];
    Column p0AggCols[TENZZA_AGG_MAX_AGGS]{};
    const size_t p0MaskBytes = ((size_t(p0Count) + 63u) / 64u) * 8u;
    if (!p0Reps.alloc(size_t(p0Count) * 4u)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        if (out.out_agg_cols[a].dtype == TENZZA_DTYPE_VARCHAR) return 1;
        size_t w = scalarWidth(out.out_agg_cols[a].dtype);
        if (!w) return 1;
        if (!p0AggData[a].alloc(std::max<size_t>(16u, size_t(p0Count) * 16u)) ||
            !p0AggValid[a].alloc(std::max<size_t>(8u, p0MaskBytes))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        p0AggCols[a].dtype = out.out_agg_cols[a].dtype;
        p0AggCols[a].storage_kind = TENZZA_STORAGE_FLAT;
        p0AggCols[a].d_data = p0AggData[a].ptr;
        p0AggCols[a].d_valid_bits = p0AggValid[a].u64();
    }

    TenzzaAggResultDesc p0Res{};
    p0Res.capacity_groups = p0Count;
    p0Res.out_agg_cols = p0AggCols;
    p0Res.d_rep_row_ids_out = p0Reps.u32();

    int rc = tenzza_agg_eval(&cTable, &cPlan, &p0Res, 0);
    if (rc != 0) return rc;
    if (p0Res.out_num_groups < targetK) return 1; // Too few groups in Partition 0 -> exact full-table fallback!

    const U32 sliceN = U32(plan.limit_k);
    if (sliceN > out.capacity_groups) return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;

    CmpBuf sliceIdxBuf, origRepBuf;
    if (!sliceIdxBuf.alloc(std::max<size_t>(16u, size_t(sliceN) * 4u)) ||
        !origRepBuf.alloc(std::max<size_t>(16u, size_t(sliceN) * 4u))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if ((m8::isPtrPending(p0Reps.ptr) || m8::isPtrPending(rowIdsBuf.ptr)) && !m8::flush()) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    for (U32 i = 0u; i < sliceN; ++i) {
        U32 gi = U32(plan.offset_m) + i;
        sliceIdxBuf.u32()[i] = gi;
        origRepBuf.u32()[i] = rowIdsBuf.u32()[p0Reps.u32()[gi]];
    }
    if (out.d_rep_row_ids_out) {
        std::memcpy(out.d_rep_row_ids_out, origRepBuf.ptr, size_t(sliceN) * 4u);
    }
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        if (tenzza_prim_gather(&p0AggCols[a], reinterpret_cast<const int32_t *>(sliceIdxBuf.ptr),
                               sliceN, 0, &out.out_agg_cols[a], 0) != 0) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }
    for (U32 k = 0u; out.out_key_cols && k < plan.num_keys; ++k) {
        int gr = tenzza_prim_gather(&input.cols[plan.keys[k].col_idx],
                                    reinterpret_cast<const int32_t *>(origRepBuf.ptr),
                                    sliceN, 0, &out.out_key_cols[k], 0);
        if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        if (gr != 0) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    out.out_num_groups = sliceN;
    out.executed_variant = p0Res.executed_variant;
    out.peak_scratch_bytes = p0Res.peak_scratch_bytes + size_t(cfg.maxOut) * 4u;
    out.spill_triggered = 0u;
    out.partitions_processed = 1u;
    return 0;
}

} // namespace m8
