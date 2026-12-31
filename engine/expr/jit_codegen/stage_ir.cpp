// SPDX-License-Identifier: Apache-2.0
// StageIR validation, ColLoadTable deduplication, literal extraction,
// canonicalization, and 128-bit FNV-1a structural hashing.

#include "stage_ir.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

namespace tenzza::jit {
namespace {

class Fnv128Hasher {
    using Word = unsigned __int128;
    Word state_ = (Word{0x6c62272e07bb0142ULL} << 64) | Word{0x62b821756295c58dULL};

public:
    void U8(uint8_t value) noexcept {
        state_ = (state_ ^ static_cast<Word>(value)) * ((Word{1} << 88) | Word{0x13bu});
    }

    void U16(uint16_t value) noexcept {
        U8(static_cast<uint8_t>(value & 0xFFu));
        U8(static_cast<uint8_t>((value >> 8u) & 0xFFu));
    }

    void U32(uint32_t value) noexcept {
        for (unsigned shift = 0u; shift < 32u; shift += 8u) {
            U8(static_cast<uint8_t>((value >> shift) & 0xFFu));
        }
    }

    void I32(int32_t value) noexcept { U32(static_cast<uint32_t>(value)); }

    void U64(uint64_t value) noexcept {
        for (unsigned shift = 0u; shift < 64u; shift += 8u) {
            U8(static_cast<uint8_t>((value >> shift) & 0xFFu));
        }
    }

    void I64(int64_t value) noexcept { U64(static_cast<uint64_t>(value)); }

    StageSignature Finish() const noexcept {
        return {static_cast<uint64_t>(state_), static_cast<uint64_t>(state_ >> 64)};
    }
};

constexpr bool IsValidStageKind(StageKind kind) noexcept {
    return static_cast<uint8_t>(kind) <= static_cast<uint8_t>(StageKind::MULTI_SINK);
}

constexpr bool IsValidSourceKind(StageSourceKind kind) noexcept {
    return static_cast<uint8_t>(kind) <= static_cast<uint8_t>(StageSourceKind::VARCHAR_SHORT_STR128);
}

constexpr bool IsValidProbeKind(StageProbeKind kind) noexcept {
    return static_cast<uint8_t>(kind) <= static_cast<uint8_t>(StageProbeKind::MARK);
}

constexpr bool IsValidAggMode(StageAggMode mode) noexcept {
    return static_cast<uint8_t>(mode) <= static_cast<uint8_t>(StageAggMode::DIRECT_ARRAY);
}

constexpr bool IsScalarDType(int32_t dtype) noexcept {
    return (dtype >= TENZZA_DTYPE_I8 && dtype <= TENZZA_DTYPE_BOOL) ||
           dtype == TENZZA_DTYPE_I128;
}

constexpr bool IsSignedIntDType(int32_t dtype) noexcept {
    return dtype >= TENZZA_DTYPE_I8 && dtype <= TENZZA_DTYPE_I64;
}

constexpr bool IsUnsignedIntDType(int32_t dtype) noexcept {
    return dtype >= TENZZA_DTYPE_U8 && dtype <= TENZZA_DTYPE_U64;
}

constexpr bool IsInt64OrNarrowerDType(int32_t dtype) noexcept {
    return IsSignedIntDType(dtype) || IsUnsignedIntDType(dtype);
}

constexpr bool IsFloatDType(int32_t dtype) noexcept {
    return dtype == TENZZA_DTYPE_F32 || dtype == TENZZA_DTYPE_F64;
}

constexpr bool IsColumnDTypeAllowed(int32_t dtype, StageSourceKind source_kind) noexcept {
    if (source_kind == StageSourceKind::VARCHAR_SHORT_STR128) {
        return dtype == TENZZA_DTYPE_VARCHAR;
    }
    if (source_kind == StageSourceKind::VARCHAR_DICT_REF ||
        source_kind == StageSourceKind::VARCHAR_DICT_TRANSIENT) {
        return dtype == TENZZA_DTYPE_VARCHAR || dtype == TENZZA_DTYPE_U32;
    }
    if (source_kind == StageSourceKind::ROW_ID_ARANGE) {
        return dtype == TENZZA_DTYPE_I32 || dtype == TENZZA_DTYPE_U32 ||
               dtype == TENZZA_DTYPE_I64 || dtype == TENZZA_DTYPE_U64;
    }
    if (source_kind == StageSourceKind::FIXED_COMP_REF) {
        return dtype >= TENZZA_DTYPE_I8 && dtype <= TENZZA_DTYPE_BOOL;
    }
    return IsScalarDType(dtype);
}

constexpr uint8_t ExactBitWidth(uint8_t dtype) noexcept {
    switch (dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL:
        return 8u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:
        return 16u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
        return 32u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:
        return 64u;
    case TENZZA_DTYPE_I128:
        return 128u;
    default:
        return 0u;
    }
}

constexpr bool IsWidthPreservingNormOp(uint8_t opcode) noexcept {
    switch (opcode) {
    case TENZZA_EOP_COLUMN:
    case TENZZA_EOP_CONSTANT:
    case TENZZA_EOP_REFERENCE:
    case TENZZA_EOP_CASE_WHEN:
    case TENZZA_EOP_COALESCE:
    case TENZZA_EOP_NULLIF:
    case TENZZA_EOP_GREATEST:
    case TENZZA_EOP_LEAST:
    case TENZZA_EOP_BIT_AND:
    case TENZZA_EOP_BIT_OR:
    case TENZZA_EOP_BIT_XOR:
    case TENZZA_EOP_EQUAL:
    case TENZZA_EOP_NOT_EQUAL:
    case TENZZA_EOP_LESS_THAN:
    case TENZZA_EOP_LESS_THAN_OR_EQUAL:
    case TENZZA_EOP_GREATER_THAN:
    case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
    case TENZZA_EOP_IS_DISTINCT_FROM:
    case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
        return true;
    default:
        return false;
    }
}

uint8_t ComputeNormComputeWidth(const StageExprInstr &ins) noexcept {
    if ((ins.flags & kStageInstrFlagChecked) != 0u || !IsWidthPreservingNormOp(ins.opcode)) {
        return ExactBitWidth(ins.result_dtype);
    }
    switch (ins.result_dtype) {
    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_I16: case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U8: case TENZZA_DTYPE_U16: case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
        return 32u;
    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64:
        return 64u;
    case TENZZA_DTYPE_I128:
        return 128u;
    case TENZZA_DTYPE_BOOL:
        return 8u;
    default:
        return 0u;
    }
}

bool HasSingleImmediateConst(const StageExprInstr &ins) noexcept {
    return (ins.opcode == TENZZA_EOP_ROUND || ins.opcode == TENZZA_EOP_ADD_MONTHS_INTERVAL ||
            ins.opcode == TENZZA_EOP_DECIMAL_ROUND || ins.opcode == TENZZA_EOP_DECIMAL_TRUNC) &&
           ins.src1_reg == kStageNoReg;
}

bool PreservesImmU64Metadata(uint8_t opcode) noexcept {
    return opcode == TENZZA_EOP_CAST || opcode == TENZZA_EOP_TRY_CAST ||
           opcode == TENZZA_EOP_DECIMAL_ROUND || opcode == TENZZA_EOP_DECIMAL_TRUNC ||
           opcode == TENZZA_EOP_DECIMAL128_DIV;
}

bool PreservesImmI64Metadata(uint8_t opcode) noexcept {
    return opcode == TENZZA_EOP_DECIMAL_ADD || opcode == TENZZA_EOP_DECIMAL_SUBTRACT ||
           opcode == TENZZA_EOP_DECIMAL_MULTIPLY || opcode == TENZZA_EOP_DECIMAL_DIV ||
           opcode == TENZZA_EOP_DECIMAL128_ADD || opcode == TENZZA_EOP_DECIMAL128_SUB ||
           opcode == TENZZA_EOP_DECIMAL128_MUL || opcode == TENZZA_EOP_DECIMAL128_DIV;
}

StageColumnInput ColumnViewToStageInput(const StageColLoadEntry &e) noexcept {
    StageColumnInput c{};
    c.dtype = e.dtype;
    c.source_kind = e.source_kind;
    c.has_nulls = e.has_nulls;
    c.source_table_id = e.source_table_id;
    c.orig_col_idx = e.orig_col_idx;
    c.canonical_slot = e.load_id;
    c.index_reg = e.index_reg;
    c.comp_enc_mask = e.comp_enc_mask;
    c.proven_non_null = e.proven_non_null;
    c.gather_target_kind = e.gather_target_kind;
    return c;
}

std::size_t ActiveColTableSize(const StageIR &ir) noexcept {
    return !ir.col_loads.entries.empty() ? ir.col_loads.entries.size() : ir.columns.size();
}

StageColumnInput GetActiveColInput(const StageIR &ir, uint16_t idx) noexcept {
    if (!ir.col_loads.entries.empty()) {
        return ColumnViewToStageInput(ir.col_loads.entries[idx]);
    }
    return ir.columns[idx];
}

int64_t SignExtendSignedValue(int32_t dtype, uint64_t raw) noexcept {
    switch (dtype) {
    case TENZZA_DTYPE_I8:
        return static_cast<int64_t>(static_cast<int8_t>(raw & 0xFFULL));
    case TENZZA_DTYPE_I16:
        return static_cast<int64_t>(static_cast<int16_t>(raw & 0xFFFFULL));
    case TENZZA_DTYPE_I32:
        return static_cast<int64_t>(static_cast<int32_t>(raw & 0xFFFFFFFFULL));
    default:
        return static_cast<int64_t>(raw);
    }
}

uint64_t MaskUnsignedValue(int32_t dtype, uint64_t raw) noexcept {
    switch (dtype) {
    case TENZZA_DTYPE_U8:
        return raw & 0xFFULL;
    case TENZZA_DTYPE_U16:
        return raw & 0xFFFFULL;
    case TENZZA_DTYPE_U32:
        return raw & 0xFFFFFFFFULL;
    default:
        return raw;
    }
}

template <class Fn>
void WalkSsaBackwardCone(const std::vector<StageExprInstr> &instrs,
                         uint16_t root_reg,
                         Fn &&fn,
                         const StageColLoadTable *col_loads = nullptr) noexcept {
    if (root_reg >= kStageMaxRegs) return;
    std::array<bool, kStageMaxRegs> live{};
    live[root_reg] = true;
    for (std::size_t idx = instrs.size(); idx > 0u; --idx) {
        const auto &ins = instrs[idx - 1u];
        if (ins.dst_reg >= kStageMaxRegs || !live[ins.dst_reg]) continue;
        fn(ins);
        const uint8_t mask = StageInstrRegOperandMask(ins.opcode, ins.src1_reg, ins.aux_u8);
        if ((mask & 1u) != 0u && ins.src0_reg < kStageMaxRegs) live[ins.src0_reg] = true;
        if ((mask & 2u) != 0u && ins.src1_reg < kStageMaxRegs) live[ins.src1_reg] = true;
        if ((mask & 4u) != 0u && ins.src2_reg < kStageMaxRegs) live[ins.src2_reg] = true;
        if (col_loads != nullptr && ins.opcode == TENZZA_EOP_COLUMN && ins.load_id < col_loads->Size()) {
            const auto &ce = col_loads->entries[ins.load_id];
            if (ce.source_kind == StageSourceKind::INDEXED_GATHER && ce.index_reg < kStageMaxRegs)
                live[ce.index_reg] = true;
        }
    }
}

uint32_t ColumnEncodingCost(const StageColLoadEntry &e) noexcept {
    if (e.source_kind == StageSourceKind::ROW_ID_ARANGE) return 1u;
    if (e.source_kind == StageSourceKind::FIXED_COMP_REF) {
        const uint8_t m = e.comp_enc_mask;
        if (m == 0u) return 5u;
        if ((m & kStageCompEncDeltaFor) != 0u) return 12u;
        if ((m & kStageCompEncByteSplit) != 0u) return 10u;
        if ((m & (kStageCompEncBp | kStageCompEncUncomp)) != 0u) return 4u;
        return ((m & kStageCompEncRle) != 0u) ? 2u : 1u;
    }
    if (e.source_kind == StageSourceKind::INDEXED_GATHER) {
        StageColLoadEntry tmp = e; tmp.source_kind = static_cast<StageSourceKind>(e.gather_target_kind);
        return 24u + (tmp.source_kind == StageSourceKind::FIXED_COMP_REF ? ColumnEncodingCost(tmp) : 0u);
    }
    return 3u;
}

uint32_t ComputeFilterClauseCost(const StageIR &ir, const StageFilterClause &f) noexcept {
    auto col_cost = [&](uint16_t lid) { return (lid < ir.col_loads.Size()) ? ColumnEncodingCost(ir.col_loads.entries[lid]) : 3u; };
    auto cone_cost = [&](uint16_t root_reg, uint32_t base_cost) {
        std::array<bool, kStageMaxActiveCols> seen_col{};
        uint32_t cost = base_cost;
        WalkSsaBackwardCone(ir.instrs, root_reg, [&](const StageExprInstr &ins) {
            const uint8_t op = ins.opcode;
            if (op == TENZZA_EOP_COLUMN) {
                if (ins.load_id < ir.col_loads.Size() && !seen_col[ins.load_id]) { seen_col[ins.load_id] = true; cost += col_cost(ins.load_id); }
            } else if (op == TENZZA_EOP_STRING_PRED_REF) { cost += 8u; }
            else if (op != TENZZA_EOP_CONSTANT && op != TENZZA_EOP_REFERENCE) {
                const bool heavy = (op == TENZZA_EOP_DIVIDE || op == TENZZA_EOP_INT_DIV || op == TENZZA_EOP_MOD ||
                                    op >= TENZZA_EOP_DECIMAL_ADD || (op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_TIMESTAMP_TO_DATE) ||
                                    (op >= TENZZA_EOP_SQRT && op <= TENZZA_EOP_EXP));
                const bool med = (op == TENZZA_EOP_MULTIPLY || op == TENZZA_EOP_CAST || op == TENZZA_EOP_TRY_CAST ||
                                  op == TENZZA_EOP_CASE_WHEN || op == TENZZA_EOP_COALESCE);
                const bool add = (op == TENZZA_EOP_ADD || op == TENZZA_EOP_SUBTRACT || op == TENZZA_EOP_NEG || op == TENZZA_EOP_ABS);
                cost += heavy ? 12u : med ? 5u : add ? 3u : 2u;
            }
        }, &ir.col_loads);
        return cost;
    };
    auto load_with_idx_cost = [&](uint16_t lid) {
        uint32_t c = col_cost(lid);
        if (lid < ir.col_loads.Size() && ir.col_loads.entries[lid].source_kind == StageSourceKind::INDEXED_GATHER)
            c += cone_cost(ir.col_loads.entries[lid].index_reg, 0u);
        return c;
    };
    if (f.kind == static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED)) {
        if (f.in_list_idx >= ir.inline_str_preds.size()) return 100u;
        const auto &sp = ir.inline_str_preds[f.in_list_idx];
        return (sp.kind == StageInlineStrPredKind::FLAT_SHORT_STR) ? 10u : std::max<uint32_t>(3u, load_with_idx_cost(sp.col_load_id));
    }
    if (f.kind == static_cast<uint8_t>(StageFilterKind::SIP_BLOOM)) {
        return 2u + (ir.sip_bloom.enabled != 0u ? load_with_idx_cost(ir.sip_bloom.key_load_id) : 3u);
    }
    if (f.kind == static_cast<uint8_t>(StageFilterKind::IN_LIST)) {
        if (f.in_list_idx >= ir.in_lists.size()) return 100u;
        const auto &il = ir.in_lists[f.in_list_idx];
        return (il.use_bitset != 0u ? 6u : (8u + std::min<uint32_t>(il.num_values, 16u))) + load_with_idx_cost(il.load_id);
    }
    return cone_cost(f.pred_reg, 10u);
}

bool Fail(std::string &error_out, const char *msg) {
    error_out = msg;
    return false;
}

bool ValidateColumnDescriptor(const StageColumnInput &col, std::string &error_out) {
    if (!IsValidSourceKind(col.source_kind)) {
        return Fail(error_out, "invalid StageSourceKind");
    }
    if (col.source_kind == StageSourceKind::INDEXED_GATHER) {
        const auto tgt = static_cast<StageSourceKind>(col.gather_target_kind);
        if (tgt != StageSourceKind::FLAT && tgt != StageSourceKind::FIXED_COMP_REF &&
            tgt != StageSourceKind::VARCHAR_DICT_REF &&
            tgt != StageSourceKind::VARCHAR_DICT_TRANSIENT) {
            return Fail(error_out, "INDEXED_GATHER invalid gather_target_kind");
        }
        if (!IsColumnDTypeAllowed(col.dtype, tgt)) {
            return Fail(error_out, "unsupported column dtype for INDEXED_GATHER target kind");
        }
        if (col.index_reg >= kStageMaxRegs) {
            return Fail(error_out, "INDEXED_GATHER column missing valid index_reg");
        }
    } else {
        if (col.gather_target_kind != 0u) {
            return Fail(error_out, "non-INDEXED_GATHER column must have gather_target_kind == 0");
        }
        if (!IsColumnDTypeAllowed(col.dtype, col.source_kind) && !(col.source_kind == StageSourceKind::FLAT && col.dtype == TENZZA_DTYPE_VARCHAR))
            return Fail(error_out, "unsupported column dtype for StageSourceKind");
        if (col.index_reg != kStageNoReg) {
            return Fail(error_out, "non-INDEXED_GATHER column must have index_reg == kStageNoReg");
        }
    }
    if (col.source_table_id > kStageMaxProbes) {
        return Fail(error_out, "column source_table_id exceeds kStageMaxProbes");
    }
    return true;
}

bool SegmentDependsOnExprPredReg(const StageIR &ir,
                                 std::size_t seg_begin,
                                 std::size_t seg_end) noexcept {
    std::array<bool, kStageMaxRegs> pred_defined{};
    for (std::size_t i = seg_begin; i < seg_end; ++i) {
        const auto &f = ir.filters[i];
        if (f.kind != static_cast<uint8_t>(StageFilterKind::EXPR_PRED)) continue;
        if (f.instr_begin < f.instr_end) {
            for (uint16_t pc = f.instr_begin; pc < f.instr_end; ++pc) {
                const uint8_t dst = ir.instrs[pc].dst_reg;
                if (dst < kStageMaxRegs) pred_defined[dst] = true;
            }
        } else if (f.pred_reg < kStageMaxRegs) {
            WalkSsaBackwardCone(ir.instrs, f.pred_reg, [&](const StageExprInstr &ins) { pred_defined[ins.dst_reg] = true; });
        }
    }
    // Fixed-point propagation through probes (and downstream instructions) so an IN_LIST or
    // SIP_BLOOM reading an INDEXED_GATHER build_rid derived from an EXPR_PRED reg never reorders.
    bool changed = true;
    while (changed) {
        changed = false;
        for (const auto &p : ir.probes) {
            bool any_k = false;
            for (uint8_t k = 0u; k < p.num_keys; ++k)
                if (p.key_regs[k] < kStageMaxRegs && pred_defined[p.key_regs[k]]) { any_k = true; break; }
            if (!any_k) continue;
            if (p.out_build_rid_reg < kStageMaxRegs && !pred_defined[p.out_build_rid_reg]) { pred_defined[p.out_build_rid_reg] = true; changed = true; }
            if (p.cand_rid_reg < kStageMaxRegs && !pred_defined[p.cand_rid_reg]) { pred_defined[p.cand_rid_reg] = true; changed = true; }
        }
        for (const auto &ins : ir.instrs) {
            if (ins.dst_reg >= kStageMaxRegs || pred_defined[ins.dst_reg]) continue;
            bool dep = false;
            if (ins.opcode == TENZZA_EOP_COLUMN && ins.load_id < ir.col_loads.Size()) {
                const auto &entry = ir.col_loads.entries[ins.load_id];
                dep = (entry.source_kind == StageSourceKind::INDEXED_GATHER &&
                       entry.index_reg < kStageMaxRegs && pred_defined[entry.index_reg]);
            } else {
                const uint8_t mask = StageInstrRegOperandMask(ins.opcode, ins.src1_reg, ins.aux_u8);
                dep = ((mask & 1u) != 0u && ins.src0_reg < kStageMaxRegs && pred_defined[ins.src0_reg]) ||
                      ((mask & 2u) != 0u && ins.src1_reg < kStageMaxRegs && pred_defined[ins.src1_reg]) ||
                      ((mask & 4u) != 0u && ins.src2_reg < kStageMaxRegs && pred_defined[ins.src2_reg]);
            }
            if (dep) {
                pred_defined[ins.dst_reg] = true;
                changed = true;
            }
        }
    }
    auto load_uses_pred_reg = [&](uint16_t load_id) -> bool {
        if (load_id >= ir.col_loads.Size()) return false;
        const auto &entry = ir.col_loads.entries[load_id];
        return entry.source_kind == StageSourceKind::INDEXED_GATHER &&
               entry.index_reg < kStageMaxRegs && pred_defined[entry.index_reg];
    };
    for (std::size_t i = seg_begin; i < seg_end; ++i) {
        const auto &f = ir.filters[i];
        if (f.kind == static_cast<uint8_t>(StageFilterKind::IN_LIST)) {
            if (f.in_list_idx < ir.in_lists.size() &&
                load_uses_pred_reg(ir.in_lists[f.in_list_idx].load_id)) {
                return true;
            }
        } else if (f.kind == static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED)) {
            if (f.in_list_idx < ir.inline_str_preds.size() && load_uses_pred_reg(ir.inline_str_preds[f.in_list_idx].col_load_id)) return true;
        } else if (f.kind == static_cast<uint8_t>(StageFilterKind::SIP_BLOOM)) {
            if (ir.sip_bloom.enabled != 0u && load_uses_pred_reg(ir.sip_bloom.key_load_id)) {
                return true;
            }
        } else if (f.kind == static_cast<uint8_t>(StageFilterKind::EXPR_PRED) &&
                   f.pred_reg < kStageMaxRegs) {
            bool uses = false;
            WalkSsaBackwardCone(ir.instrs, f.pred_reg, [&](const StageExprInstr &ins) {
                if (ins.opcode == TENZZA_EOP_COLUMN && load_uses_pred_reg(ins.load_id)) uses = true;
            });
            if (uses) return true;
        }
    }
    return false;
}

StageSignature ComputeCanonicalSignature(const StageIR &ir) noexcept {
    Fnv128Hasher h;
    for (uint8_t b : {'T', 'Z', 'S', 'T', 'G', '1'}) h.U8(b);
    h.U8(static_cast<uint8_t>(ir.kind));
    h.U32(ir.target_cap_flags);
    const uint8_t has_in_filt =
        (ir.has_input_filter_bitmask != 0u ||
         ((ir.kind == StageKind::AGG_UNGROUPED || ir.kind == StageKind::AGG_GROUPED ||
           ir.kind == StageKind::TOPN_BLOCK || ir.kind == StageKind::RADIX_SCATTER ||
           ir.kind == StageKind::POST_AGG_FINALIZE || ir.kind == StageKind::MULTI_SINK) &&
          ir.sink.has_global_filter_bitmask != 0u))
            ? 1u
            : 0u;
    h.U8(has_in_filt);
    h.U8(ir.num_string_preds != 0u ? 1u : 0u);

    // Canonical deduplicated column loads (orig_col_idx intentionally excluded so
    // structurally identical queries over different column positions share kernels).
    h.U32(static_cast<uint32_t>(ir.col_loads.entries.size()));
    for (const auto &e : ir.col_loads.entries) {
        h.U16(e.load_id); h.I32(e.dtype); h.U8(static_cast<uint8_t>(e.source_kind));
        h.U8(e.has_nulls != 0u ? 1u : 0u); h.U8(e.source_table_id); h.U8(e.index_reg);
        if (e.source_kind == StageSourceKind::FIXED_COMP_REF) {
            h.U8(e.comp_enc_mask);
        } else if (e.source_kind == StageSourceKind::INDEXED_GATHER) {
            h.U8(e.gather_target_kind);
            if (static_cast<StageSourceKind>(e.gather_target_kind) == StageSourceKind::FIXED_COMP_REF) {
                h.U8(e.comp_enc_mask);
            }
        }
        if (e.proven_non_null != 0u) h.U8(1u);
    }

    h.U8(ir.sip_bloom.enabled != 0u ? 1u : 0u);
    h.U8(ir.sip_bloom.has_zonemap != 0u ? 1u : 0u);
    h.U16(ir.sip_bloom.enabled != 0u ? ir.sip_bloom.key_load_id : kStageInvalidLoadId);

    h.U32(static_cast<uint32_t>(ir.in_lists.size()));
    for (const auto &in_list : ir.in_lists) {
        h.U16(in_list.load_id); h.I32(in_list.dtype);
        h.U8(in_list.negated != 0u ? 1u : 0u); h.U8(in_list.has_null_entry != 0u ? 1u : 0u);
        h.U8(in_list.use_bitset != 0u ? 1u : 0u);
        h.U16(in_list.const_base_slot); h.U16(in_list.num_values);
    }

    if (!ir.inline_str_preds.empty()) {
        h.U8(0xD7u); h.U32(static_cast<uint32_t>(ir.inline_str_preds.size()));
        for (const auto &sp : ir.inline_str_preds) { h.U8(static_cast<uint8_t>(sp.kind)); h.U16(sp.col_load_id); h.U8(sp.op); h.U8(sp.invert != 0u ? 1u : 0u); }
    }
    // Strip non-structural f.instr_begin / f.instr_end (never read by emitters; may_throw is materialized).
    h.U32(static_cast<uint32_t>(ir.filters.size()));
    for (const auto &f : ir.filters) {
        h.U8(f.kind); h.U8(f.may_throw != 0u ? 1u : 0u);
        h.U16(f.pred_reg); h.U16(f.in_list_idx);
    }

    h.U32(static_cast<uint32_t>(ir.probes.size()));
    if (!ir.probes.empty()) {
        h.U8(0xD6u);
        for (const auto &p : ir.probes) {
            h.U8(static_cast<uint8_t>(p.kind)); h.U8(p.build_table_id);
            h.U8(p.num_keys); h.U8(p.null_eq_mask); h.U8(p.out_build_rid_reg);
            h.U8(p.is_build_key_unique != 0u ? 1u : 0u); h.U8(p.is_dict_preprobe != 0u ? 1u : 0u);
            h.U8(p.is_signed_key != 0u ? 1u : 0u); h.U8(p.residual_pred_reg);
            h.U8(p.cand_rid_reg); h.U8(p.max_chain_inline); h.U8(p.null_aware_anti != 0u ? 1u : 0u);
            for (uint8_t k = 0u; k < p.num_keys; ++k) { h.U8(p.key_regs[k]); h.I32(p.key_dtypes[k]); }
        }
    }

    h.U32(static_cast<uint32_t>(ir.instrs.size()));
    for (const auto &ins : ir.instrs) {
        h.U8(ins.opcode); h.U8(ins.dst_reg);
        h.U8(ins.src0_reg); h.U8(ins.src1_reg); h.U8(ins.src2_reg);
        h.U8(ins.result_dtype); h.U8(ins.flags); h.U8(ins.aux_u8);
        h.U16(ins.load_id); h.U16(ins.const_slot_idx);
        h.I64(ins.imm_i64); h.U64(ins.imm_u64); h.U8(ins.norm_compute_width);
    }

    const auto &s = ir.sink;
    auto hash_agg_keys_items = [&]() {
        for (uint8_t k = 0u; k < s.num_keys; ++k) {
            h.U8(s.key_regs[k]); h.I32(s.key_dtypes[k]); h.U8(s.key_is_dict_u32[k] != 0u ? 1u : 0u);
            if (s.key_is_short_str128[k] != 0u) h.U8(2u);
        }
        for (uint8_t a = 0u; a < s.num_aggs; ++a) {
            const auto &it = s.aggs[a];
            h.I32(it.agg_op); h.I32(it.has_val != 0u ? it.val_dtype : TENZZA_DTYPE_I64); h.I32(it.out_dtype);
            h.U8(it.val_reg); h.U8(it.has_val != 0u ? 1u : 0u); h.U8(it.has_filter_mask != 0u ? 1u : 0u);
            h.U8(it.filter_mask_idx); h.U8(it.checked_i128 != 0u ? 1u : 0u); h.U8(it.val_transform);
        }
    };
    auto hash_order_keys = [&]() {
        h.U8(s.num_order_keys); h.U8(s.stable_tiebreak != 0u ? 1u : 0u);
        for (uint8_t k = 0u; k < s.num_order_keys; ++k) {
            h.U8(s.order_keys[k].key_reg); h.I32(s.order_keys[k].dtype);
            h.U8(s.order_keys[k].desc != 0u ? 1u : 0u); h.U8(s.order_keys[k].nulls_first != 0u ? 1u : 0u);
        }
    };
    h.U8(static_cast<uint8_t>(s.kind));
    switch (s.kind) {
    case StageKind::EXPR_PROJECT:
        h.U8(s.num_project_cols); h.U8(s.dual_scalar_sum != 0u ? 1u : 0u);
        for (uint8_t i = 0u; i < s.num_project_cols; ++i) { h.U8(s.project_regs[i]); h.I32(s.project_dtypes[i]); }
        break;
    case StageKind::FILTER_BITMASK:
        break;
    case StageKind::AGG_UNGROUPED:
    case StageKind::AGG_GROUPED:
        if (s.kind == StageKind::AGG_GROUPED) h.U8(0xD2u);
        h.U8(s.num_keys); h.U8(s.num_aggs); h.U8(static_cast<uint8_t>(s.agg_mode));
        hash_agg_keys_items();
        break;
    case StageKind::TOPN_BLOCK:
        h.U8(0xD3u); hash_order_keys(); // P1-3b: runtime limit_k/offset_m excluded from signature.
        break;
    case StageKind::RADIX_SCATTER:
        h.U8(s.num_hash_keys); h.U8(s.num_radix_bits);
        for (uint8_t k = 0u; k < s.num_hash_keys; ++k) h.U8(s.hash_key_regs[k]);
        break;
    case StageKind::POST_AGG_FINALIZE:
        h.U8(0xD4u); h.U8(s.post_agg_topk != 0u ? 1u : 0u);
        if (s.post_agg_topk != 0u) hash_order_keys();
        else { h.U8(s.num_project_cols); for (uint8_t i = 0u; i < s.num_project_cols; ++i) { h.U8(s.project_regs[i]); h.I32(s.project_dtypes[i]); } }
        break;
    case StageKind::MULTI_SINK:
        h.U8(0xD5u); h.U8(s.num_keys); h.U8(s.num_aggs); h.U8(s.num_sub_sinks);
        hash_agg_keys_items();
        for (uint8_t i = 0u; i < s.num_sub_sinks; ++i) { h.U8(static_cast<uint8_t>(s.sub_sinks[i].agg_mode)); h.U8(s.sub_sinks[i].key_mask); }
        break;
    }
    return h.Finish();
}

} // namespace

const char *StageCachePrefix(StageKind kind) noexcept {
    switch (kind) {
    case StageKind::EXPR_PROJECT:      return "e5expr_";
    case StageKind::FILTER_BITMASK:    return "e5filt_";
    case StageKind::AGG_UNGROUPED:
    case StageKind::AGG_GROUPED:       return "e5agg_";
    case StageKind::TOPN_BLOCK:        return "e5topn_";
    case StageKind::RADIX_SCATTER:     return "e5scat_";
    case StageKind::POST_AGG_FINALIZE: return "e5post_";
    case StageKind::MULTI_SINK:        return "e5msink_";
    }
    return "e5stage_";
}

int32_t StageColLoadTable::Find(uint8_t source_table_id,
                                uint16_t orig_col_idx,
                                StageSourceKind source_kind,
                                uint8_t index_reg) const noexcept {
    for (std::size_t i = 0u; i < entries.size(); ++i) {
        const auto &e = entries[i];
        if (e.source_table_id == source_table_id && e.orig_col_idx == orig_col_idx &&
            e.source_kind == source_kind && e.index_reg == index_reg) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

uint16_t StageColLoadTable::Intern(const StageColumnInput &col, bool *conflict_out) {
    if (conflict_out) *conflict_out = false;
    const int32_t existing = Find(col.source_table_id, col.orig_col_idx, col.source_kind, col.index_reg);
    if (existing >= 0) {
        auto &e = entries[static_cast<std::size_t>(existing)];
        if (e.dtype != col.dtype || e.gather_target_kind != col.gather_target_kind) {
            if (conflict_out) *conflict_out = true;
            return kStageInvalidLoadId;
        }
        if (col.has_nulls != 0u) e.has_nulls = 1u;
        e.comp_enc_mask =
            (e.comp_enc_mask == 0u || col.comp_enc_mask == 0u)
                ? 0u
                : static_cast<uint8_t>(e.comp_enc_mask | col.comp_enc_mask);
        e.proven_non_null =
            (e.has_nulls == 0u && e.proven_non_null != 0u && col.proven_non_null != 0u) ? 1u : 0u;
        return e.load_id;
    }
    if (entries.size() >= kStageMaxActiveCols) {
        return kStageInvalidLoadId;
    }
    const uint16_t id = static_cast<uint16_t>(entries.size());
    StageColLoadEntry entry{};
    entry.load_id = id;
    entry.orig_col_idx = col.orig_col_idx;
    entry.dtype = col.dtype;
    entry.source_kind = col.source_kind;
    entry.has_nulls = (col.has_nulls != 0u) ? 1u : 0u;
    entry.source_table_id = col.source_table_id;
    entry.index_reg = col.index_reg;
    entry.comp_enc_mask = static_cast<uint8_t>(col.comp_enc_mask & kStageCompEncAll);
    entry.proven_non_null = (entry.has_nulls == 0u && col.proven_non_null != 0u) ? 1u : 0u;
    entry.gather_target_kind = col.gather_target_kind;
    entries.push_back(entry);
    return id;
}

uint8_t StageInstrRegOperandMask(uint8_t opcode, uint8_t src1_reg, uint8_t aux_u8) noexcept {
    switch (opcode) {
    case TENZZA_EOP_COLUMN:
    case TENZZA_EOP_CONSTANT:
    case TENZZA_EOP_STRING_PRED_REF:
    case TENZZA_EOP_STRING_SLICE_LIT:
        return 0u;
    case TENZZA_EOP_ROUND:
    case TENZZA_EOP_ADD_MONTHS_INTERVAL:
    case TENZZA_EOP_DECIMAL_ROUND:
    case TENZZA_EOP_DECIMAL_TRUNC:
        return (src1_reg == kStageNoReg) ? 1u : 3u;
    case TENZZA_EOP_CASE_WHEN:
    case TENZZA_EOP_MAKE_DATE:
        return 7u;
    case TENZZA_EOP_STRING_SUBSTR:
        return static_cast<uint8_t>(1u | ((aux_u8 & 0x01u) ? 2u : 0u) |
                                    ((aux_u8 & 0x02u) ? 4u : 0u));
    case TENZZA_EOP_REFERENCE: case TENZZA_EOP_NEG: case TENZZA_EOP_ABS:
    case TENZZA_EOP_NOT: case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL:
    case TENZZA_EOP_CAST: case TENZZA_EOP_TRY_CAST:
    case TENZZA_EOP_IS_TRUE: case TENZZA_EOP_IS_FALSE:
    case TENZZA_EOP_IS_NOT_TRUE: case TENZZA_EOP_IS_NOT_FALSE:
    case TENZZA_EOP_EPOCH_MS: case TENZZA_EOP_FLOOR: case TENZZA_EOP_CEIL:
    case TENZZA_EOP_TRUNC: case TENZZA_EOP_SIGN: case TENZZA_EOP_SQRT:
    case TENZZA_EOP_LN: case TENZZA_EOP_LOG10: case TENZZA_EOP_EXP:
    case TENZZA_EOP_BIT_NOT:
        return 1u;
    default:
        if ((opcode >= TENZZA_EOP_EXTRACT_YEAR && opcode <= TENZZA_EOP_EXTRACT_MINUTE) ||
            (opcode >= TENZZA_EOP_DATE_TRUNC_SECOND && opcode <= TENZZA_EOP_TIMESTAMP_TO_DATE)) {
            return 1u;
        }
        return 3u;
    }
}

bool StageInstrMayThrow(const StageExprInstr &ins) noexcept {
    if ((ins.flags & kStageInstrFlagChecked) != 0u) return true;
    switch (ins.opcode) {
    case TENZZA_EOP_CAST:
    case TENZZA_EOP_INT_DIV:
    case TENZZA_EOP_DECIMAL_ADD: case TENZZA_EOP_DECIMAL_SUBTRACT:
    case TENZZA_EOP_DECIMAL_MULTIPLY: case TENZZA_EOP_DECIMAL_DIV:
    case TENZZA_EOP_DECIMAL128_ADD: case TENZZA_EOP_DECIMAL128_SUB:
    case TENZZA_EOP_DECIMAL128_MUL: case TENZZA_EOP_DECIMAL128_DIV:
    case TENZZA_EOP_DECIMAL_ROUND: case TENZZA_EOP_DECIMAL_TRUNC:
    case TENZZA_EOP_MAKE_DATE: case TENZZA_EOP_EPOCH_MS:
    case TENZZA_EOP_SQRT: case TENZZA_EOP_LN: case TENZZA_EOP_LOG10:
    case TENZZA_EOP_BIT_SHL: case TENZZA_EOP_ADD_MONTHS_INTERVAL:
        return true;
    case TENZZA_EOP_TRY_CAST:
        return (ins.flags & kStageInstrFlagLogicalCast) != 0u;
    case TENZZA_EOP_ADD: case TENZZA_EOP_SUBTRACT: case TENZZA_EOP_MULTIPLY:
    case TENZZA_EOP_DIVIDE: case TENZZA_EOP_NEG: case TENZZA_EOP_ABS:
        return !IsFloatDType(ins.result_dtype);
    default:
        return false;
    }
}

bool CanUseInListBitset(int32_t dtype, const std::vector<uint64_t> &values) noexcept {
    if (values.empty() || values.size() > kStageMaxInListValues || !IsInt64OrNarrowerDType(dtype)) {
        return false;
    }
    if (IsSignedIntDType(dtype)) {
        int64_t lo = SignExtendSignedValue(dtype, values[0]);
        int64_t hi = lo;
        for (std::size_t i = 1u; i < values.size(); ++i) {
            const int64_t v = SignExtendSignedValue(dtype, values[i]);
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        const uint64_t span = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
        return span < 64ULL;
    }
    uint64_t lo = MaskUnsignedValue(dtype, values[0]);
    uint64_t hi = lo;
    for (std::size_t i = 1u; i < values.size(); ++i) {
        const uint64_t v = MaskUnsignedValue(dtype, values[i]);
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    return (hi - lo) < 64ULL;
}

bool ExprPredMayThrow(const std::vector<StageExprInstr> &instrs,
                      uint16_t pred_reg,
                      uint16_t instr_begin,
                      uint16_t instr_end,
                      const StageColLoadTable *col_loads = nullptr) noexcept {
    for (uint16_t pc = instr_begin; pc < instr_end; ++pc) {
        if (StageInstrMayThrow(instrs[pc])) return true;
    }
    bool throws = false;
    WalkSsaBackwardCone(instrs, pred_reg, [&](const StageExprInstr &ins) {
        if (StageInstrMayThrow(ins)) throws = true;
    }, col_loads);
    return throws;
}

StageSignature ComputeStageIRSignature(const StageIR &canonical_ir) noexcept {
    return ComputeCanonicalSignature(canonical_ir);
}

bool ValidateStageIR(const StageIR &ir, std::string &error_out) {
    error_out.clear();
    if (!IsValidStageKind(ir.kind)) return Fail(error_out, "invalid StageKind");
    if (ir.sink.kind != ir.kind) return Fail(error_out, "StageIR.kind does not match StageSinkSpec.kind");
    if (ir.instrs.size() > kStageMaxInstrs) return Fail(error_out, "instruction count exceeds kStageMaxInstrs");
    if (ir.filters.size() > kStageMaxFilters) return Fail(error_out, "filter clause count exceeds kStageMaxFilters");
    if (ir.in_lists.size() > kStageMaxFilters) return Fail(error_out, "in_list count exceeds kStageMaxFilters");
    if (ir.inline_str_preds.size() > kStageMaxInlineStrPreds) return Fail(error_out, "inline_str_preds exceeds kStageMaxInlineStrPreds");
    if (ir.probes.size() > kStageMaxProbes) return Fail(error_out, "probe count exceeds kStageMaxProbes");

    const std::size_t col_count = ActiveColTableSize(ir);
    if (!ir.col_loads.entries.empty()) {
        if (ir.col_loads.entries.size() > kStageMaxActiveCols)
            return Fail(error_out, "col_loads count exceeds kStageMaxActiveCols");
        for (std::size_t i = 0u; i < ir.col_loads.entries.size(); ++i) {
            const auto &e = ir.col_loads.entries[i];
            if (e.load_id != static_cast<uint16_t>(i))
                return Fail(error_out, "col_loads entry load_id is non-sequential");
            if (!ValidateColumnDescriptor(ColumnViewToStageInput(e), error_out)) return false;
        }
    } else {
        StageColLoadTable probe_dedup;
        for (const auto &c : ir.columns) {
            if (!ValidateColumnDescriptor(c, error_out)) return false;
            bool conflict = false;
            const uint16_t id = probe_dedup.Intern(c, &conflict);
            if (conflict) return Fail(error_out, "conflicting dtypes for deduplicated column input");
            if (id == kStageInvalidLoadId)
                return Fail(error_out, "unique active column count exceeds kStageMaxActiveCols");
        }
    }

    if (ir.sip_bloom.enabled != 0u && ir.sip_bloom.key_load_id >= col_count) {
        return Fail(error_out, "sip_bloom.key_load_id out of range");
    }

    for (const auto &in_list : ir.in_lists) {
        if (in_list.load_id >= col_count) return Fail(error_out, "in_list.load_id out of range");
        const StageColumnInput col = GetActiveColInput(ir, in_list.load_id);
        const StageSourceKind eff_kind =
            (col.source_kind == StageSourceKind::INDEXED_GATHER)
                ? static_cast<StageSourceKind>(col.gather_target_kind)
                : col.source_kind;
        const bool dict_code_match =
            (eff_kind == StageSourceKind::VARCHAR_DICT_REF ||
             eff_kind == StageSourceKind::VARCHAR_DICT_TRANSIENT) &&
            in_list.dtype == TENZZA_DTYPE_U32;
        if (in_list.dtype != col.dtype && !dict_code_match)
            return Fail(error_out, "in_list.dtype does not match column dtype");
        const std::size_t count =
            in_list.raw_values.empty() ? static_cast<std::size_t>(in_list.num_values)
                                       : in_list.raw_values.size();
        if (count == 0u || count > kStageMaxInListValues)
            return Fail(error_out, "in_list value count must be in 1..64");
        if (!in_list.raw_values.empty() && in_list.num_values != 0u &&
            in_list.num_values != in_list.raw_values.size()) {
            return Fail(error_out, "in_list.num_values mismatches raw_values size");
        }
        if (in_list.use_bitset != 0u) {
            if (!IsInt64OrNarrowerDType(in_list.dtype))
                return Fail(error_out, "in_list.use_bitset requires integer dtype");
            if (!in_list.raw_values.empty() &&
                !CanUseInListBitset(in_list.dtype, in_list.raw_values)) {
                return Fail(error_out, "in_list values exceed 64-value bitset span");
            }
        }
    }

    // Validate probe static metadata before SSA dependency walk.
    if (!ir.probes.empty() && (ir.kind == StageKind::TOPN_BLOCK || ir.kind == StageKind::RADIX_SCATTER ||
                               ir.kind == StageKind::POST_AGG_FINALIZE))
        return Fail(error_out, "ProbeBrick unsupported on TOPN_BLOCK/RADIX_SCATTER/POST_AGG_FINALIZE");
    for (const auto &p : ir.probes) {
        if (!IsValidProbeKind(p.kind) || p.build_table_id == 0u || p.build_table_id > kStageMaxProbes ||
            p.num_keys == 0u || p.num_keys > kStageMaxKeys ||
            (p.num_keys < 8u && (static_cast<unsigned>(p.null_eq_mask) >> p.num_keys) != 0u))
            return Fail(error_out, "invalid StageProbeStep metadata");
        for (uint8_t k = 0u; k < p.num_keys; ++k)
            if (p.key_regs[k] >= kStageMaxRegs || !IsScalarDType(p.key_dtypes[k]))
                return Fail(error_out, "probe key_reg/key_dtype invalid");
        if (p.is_dict_preprobe != 0u && (p.num_keys != 1u || p.key_dtypes[0] != TENZZA_DTYPE_U32))
            return Fail(error_out, "probe is_dict_preprobe requires 1 U32 key");
        if ((p.is_build_key_unique == 0u || p.residual_pred_reg != kStageNoReg) &&
            (p.max_chain_inline == 0u || p.max_chain_inline > 64u))
            return Fail(error_out, "probe max_chain_inline must be in 1..64");
        if (p.residual_pred_reg != kStageNoReg && p.residual_pred_reg >= kStageMaxRegs)
            return Fail(error_out, "probe residual_pred_reg out of range");
        const bool is_rid = p.kind == StageProbeKind::UNIQUE_INNER || p.kind == StageProbeKind::UNIQUE_LEFT;
        const bool is_mark = p.kind == StageProbeKind::MARK;
        if ((is_rid || is_mark) && p.out_build_rid_reg >= kStageMaxRegs)
            return Fail(error_out, "INNER/LEFT/MARK probe missing valid out_build_rid_reg");
        if (!is_rid && !is_mark && p.out_build_rid_reg != kStageNoReg)
            return Fail(error_out, "SEMI/ANTI probe must set out_build_rid_reg == kStageNoReg");
        if (p.cand_rid_reg != kStageNoReg &&
            (is_rid || p.residual_pred_reg == kStageNoReg || p.cand_rid_reg >= kStageMaxRegs ||
             p.cand_rid_reg == p.out_build_rid_reg))
            return Fail(error_out, "invalid probe cand_rid_reg");
    }

    std::array<bool, kStageMaxRegs> reg_defined{}, reg_is_short_str{};
    std::array<int32_t, kStageMaxRegs> reg_dtype{};
    std::array<uint8_t, kStageMaxRegs> reg_probe_table{};
    std::array<int8_t, kStageMaxRegs> reg_probe_dep{}, reg_cand_owner{};
    reg_dtype.fill(-1); reg_probe_dep.fill(-1); reg_cand_owner.fill(-1);
    std::size_t next_probe_pi = 0u;
    auto fire_ready_probes = [&]() -> bool {
        while (next_probe_pi < ir.probes.size()) {
            const auto &p = ir.probes[next_probe_pi];
            bool ready = true;
            for (uint8_t k = 0u; k < p.num_keys; ++k) if (!reg_defined[p.key_regs[k]]) { ready = false; break; }
            if (!ready) break;
            for (uint8_t k = 0u; k < p.num_keys; ++k) {
                if (reg_dtype[p.key_regs[k]] != p.key_dtypes[k]) return Fail(error_out, "probe key dtype mismatch");
                if (reg_cand_owner[p.key_regs[k]] >= 0) return Fail(error_out, "probe key cannot reference cand_rid_reg");
            }
            if (p.out_build_rid_reg != kStageNoReg) {
                if (reg_defined[p.out_build_rid_reg]) return Fail(error_out, "duplicate SSA def for probe out_build_rid_reg");
                reg_defined[p.out_build_rid_reg] = true;
                reg_dtype[p.out_build_rid_reg] = (p.kind == StageProbeKind::MARK) ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_I32;
                reg_probe_dep[p.out_build_rid_reg] = static_cast<int8_t>(next_probe_pi);
                if (p.kind != StageProbeKind::MARK) reg_probe_table[p.out_build_rid_reg] = p.build_table_id;
            }
            if (p.cand_rid_reg != kStageNoReg) {
                if (reg_defined[p.cand_rid_reg]) return Fail(error_out, "duplicate SSA def for probe cand_rid_reg");
                reg_defined[p.cand_rid_reg] = true; reg_dtype[p.cand_rid_reg] = TENZZA_DTYPE_I32;
                reg_probe_dep[p.cand_rid_reg] = static_cast<int8_t>(next_probe_pi);
                reg_cand_owner[p.cand_rid_reg] = static_cast<int8_t>(next_probe_pi);
                reg_probe_table[p.cand_rid_reg] = p.build_table_id;
            }
            ++next_probe_pi;
        }
        return true;
    };

    for (std::size_t pc = 0u; pc < ir.instrs.size(); ++pc) {
        if (!fire_ready_probes()) return false;
        const auto &ins = ir.instrs[pc];
        if (ins.opcode == 0u || ins.opcode > TENZZA_EOP_DECIMAL128_DIV ||
            ins.opcode == TENZZA_EOP_STRING_SLICE_LIT || ins.opcode == TENZZA_EOP_STRING_SUBSTR) {
            return Fail(error_out, "unsupported StageExprInstr opcode");
        }
        if (ins.dst_reg >= kStageMaxRegs) {
            return Fail(error_out, "instruction dst_reg out of range");
        }
        if (reg_defined[ins.dst_reg]) {
            return Fail(error_out, "SSA violation: register defined more than once");
        }
        if (!IsScalarDType(ins.result_dtype) &&
            !((ins.opcode == TENZZA_EOP_COLUMN || ins.opcode == TENZZA_EOP_REFERENCE) &&
              ins.result_dtype == TENZZA_DTYPE_VARCHAR)) {
            return Fail(error_out, "unsupported instruction result_dtype");
        }

        int8_t dst_dep = -1, dst_cand = -1;
        auto merge_dep = [&](uint8_t r) -> bool {
            if (reg_probe_dep[r] > dst_dep) dst_dep = reg_probe_dep[r];
            if (reg_cand_owner[r] >= 0) {
                if (dst_cand >= 0 && dst_cand != reg_cand_owner[r])
                    return Fail(error_out, "expression mixes cand_rid_reg from distinct probes");
                dst_cand = reg_cand_owner[r];
            }
            return true;
        };
        if (ins.opcode == TENZZA_EOP_COLUMN) {
            if (ins.load_id >= col_count) return Fail(error_out, "COLUMN instruction load_id out of range");
            const StageColumnInput col = GetActiveColInput(ir, ins.load_id);
            if (col.source_kind == StageSourceKind::FLAT && col.dtype == TENZZA_DTYPE_VARCHAR)
                return Fail(error_out, "FLAT VARCHAR column only supported by FLAT_SHORT_STR inline pred");
            const StageSourceKind eff_kind =
                (col.source_kind == StageSourceKind::INDEXED_GATHER)
                    ? static_cast<StageSourceKind>(col.gather_target_kind)
                    : col.source_kind;
            const bool dict_as_u32 =
                (eff_kind == StageSourceKind::VARCHAR_DICT_REF ||
                 eff_kind == StageSourceKind::VARCHAR_DICT_TRANSIENT) &&
                ins.result_dtype == TENZZA_DTYPE_U32;
            if (col.dtype != static_cast<int32_t>(ins.result_dtype) && !dict_as_u32)
                return Fail(error_out, "COLUMN instruction result_dtype mismatches column dtype");
            if (col.source_kind == StageSourceKind::INDEXED_GATHER) {
                if (col.index_reg >= kStageMaxRegs || !reg_defined[col.index_reg] ||
                    !IsInt64OrNarrowerDType(reg_dtype[col.index_reg]))
                    return Fail(error_out, "INDEXED_GATHER index_reg undefined or non-integer");
                if (reg_probe_table[col.index_reg] != 0u && col.source_table_id != reg_probe_table[col.index_reg])
                    return Fail(error_out, "INDEXED_GATHER source_table_id mismatches probe build_table_id");
                if (!merge_dep(col.index_reg)) return false;
            }
        } else if (ins.opcode == TENZZA_EOP_STRING_PRED_REF) {
            if (ir.num_string_preds == 0u || ins.src0_reg >= ir.num_string_preds)
                return Fail(error_out, "STRING_PRED_REF index exceeds num_string_preds");
        }

        const uint8_t mask = StageInstrRegOperandMask(ins.opcode, ins.src1_reg, ins.aux_u8);
        const uint8_t srcs[3] = {ins.src0_reg, ins.src1_reg, ins.src2_reg};
        const bool allows_varchar_operand =
            ins.opcode == TENZZA_EOP_IS_NULL || ins.opcode == TENZZA_EOP_IS_NOT_NULL ||
            ins.opcode == TENZZA_EOP_REFERENCE;
        for (unsigned pos = 0u; pos < 3u; ++pos) {
            if ((mask & (1u << pos)) == 0u) continue;
            if (srcs[pos] >= kStageMaxRegs || !reg_defined[srcs[pos]])
                return Fail(error_out, "SSA violation: operand register used before definition");
            if (reg_dtype[srcs[pos]] == TENZZA_DTYPE_VARCHAR && !allows_varchar_operand)
                return Fail(error_out, "VARCHAR register operand unsupported by scalar opcode");
            if (!merge_dep(srcs[pos])) return false;
        }
        if (ins.opcode == TENZZA_EOP_REFERENCE &&
            reg_dtype[ins.src0_reg] != static_cast<int32_t>(ins.result_dtype)) {
            return Fail(error_out, "REFERENCE instruction result_dtype mismatches src0_reg");
        }

        reg_defined[ins.dst_reg] = true;
        reg_dtype[ins.dst_reg] = static_cast<int32_t>(ins.result_dtype);
        reg_probe_dep[ins.dst_reg] = dst_dep;
        reg_cand_owner[ins.dst_reg] = dst_cand;
        if (ins.opcode == TENZZA_EOP_COLUMN) {
            reg_is_short_str[ins.dst_reg] =
                (GetActiveColInput(ir, ins.load_id).source_kind == StageSourceKind::VARCHAR_SHORT_STR128);
        } else if (ins.opcode == TENZZA_EOP_REFERENCE) {
            reg_is_short_str[ins.dst_reg] = reg_is_short_str[ins.src0_reg];
        }
    }

    if (!fire_ready_probes()) return false;
    if (next_probe_pi != ir.probes.size())
        return Fail(error_out, "probe step has undefined, cyclic, or out-of-order key dependency");
    for (std::size_t pi = 0u; pi < ir.probes.size(); ++pi) {
        const auto &p = ir.probes[pi];
        if (p.residual_pred_reg == kStageNoReg) continue;
        if (!reg_defined[p.residual_pred_reg] || reg_dtype[p.residual_pred_reg] != TENZZA_DTYPE_BOOL)
            return Fail(error_out, "probe residual_pred_reg undefined or non-BOOL");
        if (reg_probe_dep[p.residual_pred_reg] > static_cast<int8_t>(pi))
            return Fail(error_out, "probe residual_pred_reg depends on a later probe");
        if (reg_cand_owner[p.residual_pred_reg] >= 0 && reg_cand_owner[p.residual_pred_reg] != static_cast<int8_t>(pi))
            return Fail(error_out, "probe residual_pred_reg uses another probe's cand_rid_reg");
    }

    // Validate INDEXED_GATHER index_reg definitions & integer dtypes for sip_bloom and in_lists.
    auto check_gather_col = [&](const StageColumnInput &gc, const char *msg) -> bool {
        if (gc.source_kind != StageSourceKind::INDEXED_GATHER) return true;
        if (gc.index_reg >= kStageMaxRegs || !reg_defined[gc.index_reg] ||
            !IsInt64OrNarrowerDType(reg_dtype[gc.index_reg]))
            return Fail(error_out, msg);
        if (reg_probe_table[gc.index_reg] != 0u && gc.source_table_id != reg_probe_table[gc.index_reg])
            return Fail(error_out, "INDEXED_GATHER source_table_id mismatches probe build_table_id");
        if (reg_cand_owner[gc.index_reg] >= 0) return Fail(error_out, "cand_rid_reg cannot escape probe residual");
        return true;
    };
    if (ir.sip_bloom.enabled != 0u &&
        !check_gather_col(GetActiveColInput(ir, ir.sip_bloom.key_load_id),
                          "sip_bloom INDEXED_GATHER index_reg undefined or non-integer"))
        return false;
    for (const auto &in_list : ir.in_lists) {
        if (!check_gather_col(GetActiveColInput(ir, in_list.load_id),
                              "in_list INDEXED_GATHER index_reg undefined or non-integer"))
            return false;
    }
    if (!ir.inline_str_preds.empty() &&
        (ir.kind == StageKind::TOPN_BLOCK || ir.kind == StageKind::RADIX_SCATTER ||
         ir.kind == StageKind::POST_AGG_FINALIZE || ir.kind == StageKind::MULTI_SINK))
        return Fail(error_out, "inline_str_preds unsupported on TOPN_BLOCK/RADIX_SCATTER/POST_AGG_FINALIZE/MULTI_SINK");
    for (const auto &sp : ir.inline_str_preds) {
        if (sp.col_load_id >= col_count || sp.op > static_cast<uint8_t>(StageFlatShortStrOp::LIKE_PREFIX) || sp.pat_len > 16u)
            return Fail(error_out, "invalid inline_str_pred col_load_id/op/pat_len");
        const StageColumnInput col = GetActiveColInput(ir, sp.col_load_id);
        if (sp.kind == StageInlineStrPredKind::DICT_BITMAP) {
            if (sp.op != 0u || sp.pat_len != 0u) return Fail(error_out, "DICT_BITMAP requires op==0 and pat_len==0");
            const auto eff = (col.source_kind == StageSourceKind::INDEXED_GATHER) ? static_cast<StageSourceKind>(col.gather_target_kind) : col.source_kind;
            if (eff != StageSourceKind::VARCHAR_DICT_REF && eff != StageSourceKind::VARCHAR_DICT_TRANSIENT) return Fail(error_out, "DICT_BITMAP requires dict column");
            if (!check_gather_col(col, "inline_str_pred gather index invalid")) return false;
            if (!ir.probes.empty() && col.source_kind == StageSourceKind::INDEXED_GATHER && reg_probe_dep[col.index_reg] >= 0) return Fail(error_out, "inline_str_pred gather unsupported with probes");
        } else if (sp.kind == StageInlineStrPredKind::FLAT_SHORT_STR) {
            if (col.source_kind != StageSourceKind::FLAT || col.dtype != TENZZA_DTYPE_VARCHAR) return Fail(error_out, "FLAT_SHORT_STR requires FLAT VARCHAR column");
        } else return Fail(error_out, "invalid StageInlineStrPredKind");
    }

    // Validate filter clauses.
    for (const auto &f : ir.filters) {
        switch (static_cast<StageFilterKind>(f.kind)) {
        case StageFilterKind::EXPR_PRED:
            if (f.pred_reg >= kStageMaxRegs || !reg_defined[f.pred_reg]) {
                return Fail(error_out, "filter EXPR_PRED pred_reg undefined");
            }
            if (reg_dtype[f.pred_reg] != TENZZA_DTYPE_BOOL) {
                return Fail(error_out, "filter EXPR_PRED pred_reg must have BOOL dtype");
            }
            if (reg_cand_owner[f.pred_reg] >= 0) {
                return Fail(error_out, "filter EXPR_PRED cannot reference cand_rid_reg");
            }
            if (f.instr_begin > f.instr_end || f.instr_end > ir.instrs.size()) {
                return Fail(error_out, "filter EXPR_PRED instruction span out of range");
            }
            break;
        case StageFilterKind::IN_LIST:
            if (f.in_list_idx >= ir.in_lists.size()) {
                return Fail(error_out, "filter IN_LIST index out of range");
            }
            break;
        case StageFilterKind::SIP_BLOOM:
            if (ir.sip_bloom.enabled == 0u) {
                return Fail(error_out, "filter SIP_BLOOM clause requires sip_bloom.enabled");
            }
            break;
        case StageFilterKind::INLINE_STR_PRED:
            if (f.in_list_idx >= ir.inline_str_preds.size()) return Fail(error_out, "filter INLINE_STR_PRED index out of range");
            break;
        default:
            return Fail(error_out, "invalid StageFilterClause kind");
        }
    }

    // Validate sink spec.
    const auto &s = ir.sink;
    auto validate_project_cols = [&]() -> bool {
        if (s.num_project_cols == 0u || s.num_project_cols > kStageMaxProjectCols)
            return Fail(error_out, "project num_project_cols must be in 1..16");
        for (uint8_t i = 0u; i < s.num_project_cols; ++i) {
            if (s.project_regs[i] >= kStageMaxRegs || !reg_defined[s.project_regs[i]])
                return Fail(error_out, "project output register undefined");
            if (!IsScalarDType(s.project_dtypes[i]) || reg_dtype[s.project_regs[i]] != s.project_dtypes[i])
                return Fail(error_out, "project output dtype mismatch");
        }
        return true;
    };
    auto validate_order_keys = [&]() -> bool {
        if (s.limit_k == 0u && s.offset_m != 0u)
            return Fail(error_out, "TOPN offset_m requires limit_k >= 1");
        if (static_cast<uint64_t>(s.limit_k) + static_cast<uint64_t>(s.offset_m) > kStageMaxTopKBound)
            return Fail(error_out, "TOPN limit_k + offset_m exceeds kStageMaxTopKBound");
        if (s.num_order_keys == 0u || s.num_order_keys > kStageMaxTopKKeys)
            return Fail(error_out, "TOPN num_order_keys must be in 1..4");
        for (uint8_t k = 0u; k < s.num_order_keys; ++k) {
            const auto &ok = s.order_keys[k];
            if (ok.key_reg >= kStageMaxRegs || !reg_defined[ok.key_reg])
                return Fail(error_out, "TOPN order key register undefined");
            if (!IsScalarDType(ok.dtype) || reg_dtype[ok.key_reg] != ok.dtype)
                return Fail(error_out, "TOPN order key dtype must match scalar register");
        }
        return true;
    };
    auto validate_agg_keys = [&]() -> bool {
        for (uint8_t k = 0u; k < s.num_keys; ++k) {
            if (s.key_regs[k] >= kStageMaxRegs || !reg_defined[s.key_regs[k]])
                return Fail(error_out, "AGG key register undefined");
            if (s.key_is_short_str128[k] != 0u && s.key_is_dict_u32[k] != 0u)
                return Fail(error_out, "AGG key cannot be both short_str128 and dict_u32");
            if (s.key_is_short_str128[k] != 0u && s.key_dtypes[k] != TENZZA_DTYPE_VARCHAR)
                return Fail(error_out, "AGG short_str128 key requires VARCHAR dtype");
            const bool short_str = (s.key_is_short_str128[k] != 0u && s.key_dtypes[k] == TENZZA_DTYPE_VARCHAR);
            if (!IsScalarDType(s.key_dtypes[k]) && !short_str)
                return Fail(error_out, "AGG key dtype must be scalar");
            if (reg_dtype[s.key_regs[k]] != s.key_dtypes[k] &&
                !(s.key_is_dict_u32[k] != 0u && reg_dtype[s.key_regs[k]] == TENZZA_DTYPE_U32))
                return Fail(error_out, "AGG key register dtype mismatch");
        }
        return true;
    };
    auto validate_agg_items = [&]() -> bool {
        for (uint8_t a = 0u; a < s.num_aggs; ++a) {
            const auto &item = s.aggs[a];
            if (!IsScalarDType(item.out_dtype)) return Fail(error_out, "aggregate out_dtype must be scalar");
            if (item.has_val != 0u) {
                if (item.val_reg >= kStageMaxRegs || !reg_defined[item.val_reg])
                    return Fail(error_out, "aggregate val_reg undefined");
                if (reg_is_short_str[item.val_reg])
                    return Fail(error_out, "aggregate val_reg unsupported on VARCHAR_SHORT_STR128");
                if (!IsScalarDType(item.val_dtype) && item.val_dtype != TENZZA_DTYPE_VARCHAR)
                    return Fail(error_out, "aggregate val_dtype unsupported");
                const int32_t actual_dt = reg_dtype[item.val_reg];
                if (actual_dt != item.val_dtype &&
                    !(item.val_dtype == TENZZA_DTYPE_VARCHAR && actual_dt == TENZZA_DTYPE_U32))
                    return Fail(error_out, "aggregate val_reg dtype mismatch");
            }
        }
        return true;
    };
    switch (s.kind) {
    case StageKind::EXPR_PROJECT:
        if (!validate_project_cols()) return false;
        break;
    case StageKind::FILTER_BITMASK:
        if (ir.filters.empty() && ir.probes.empty() && ir.sip_bloom.enabled == 0u && ir.has_input_filter_bitmask == 0u)
            return Fail(error_out, "FILTER_BITMASK stage requires at least one filter source");
        break;
    case StageKind::AGG_UNGROUPED:
    case StageKind::AGG_GROUPED:
        if (!IsValidAggMode(s.agg_mode)) return Fail(error_out, "invalid StageAggMode");
        if (s.kind == StageKind::AGG_UNGROUPED) {
            if (s.num_keys != 0u || s.agg_mode != StageAggMode::UNGROUPED_A0)
                return Fail(error_out, "AGG_UNGROUPED requires 0 keys and UNGROUPED_A0 mode");
            if (s.num_aggs == 0u || s.num_aggs > kStageMaxAggs)
                return Fail(error_out, "AGG_UNGROUPED num_aggs must be in 1..16");
        } else {
            if (s.num_keys == 0u || s.num_keys > kStageMaxKeys)
                return Fail(error_out, "AGG_GROUPED num_keys must be in 1..8");
            if (s.agg_mode == StageAggMode::UNGROUPED_A0)
                return Fail(error_out, "AGG_GROUPED cannot use UNGROUPED_A0 mode");
            if (s.num_aggs > kStageMaxAggs) return Fail(error_out, "AGG_GROUPED num_aggs exceeds kStageMaxAggs");
            if (!validate_agg_keys()) return false;
        }
        if (!validate_agg_items()) return false;
        break;
    case StageKind::TOPN_BLOCK:
        if (!validate_order_keys()) return false;
        break;
    case StageKind::RADIX_SCATTER:
        if (s.num_hash_keys == 0u || s.num_hash_keys > kStageMaxKeys)
            return Fail(error_out, "RADIX_SCATTER num_hash_keys must be in 1..8");
        if (s.num_radix_bits == 0u || s.num_radix_bits > 16u)
            return Fail(error_out, "RADIX_SCATTER num_radix_bits must be in 1..16");
        for (uint8_t k = 0u; k < s.num_hash_keys; ++k) {
            if (s.hash_key_regs[k] >= kStageMaxRegs || !reg_defined[s.hash_key_regs[k]])
                return Fail(error_out, "RADIX_SCATTER hash_key_reg undefined");
        }
        break;
    case StageKind::POST_AGG_FINALIZE:
        if (s.post_agg_topk != 0u) {
            if (s.num_project_cols != 0u)
                return Fail(error_out, "POST_AGG_FINALIZE TopK mode requires num_project_cols == 0");
            if (!validate_order_keys()) return false;
        } else {
            if (s.num_order_keys != 0u)
                return Fail(error_out, "POST_AGG_FINALIZE scatter mode requires num_order_keys == 0");
            if (!validate_project_cols()) return false;
        }
        break;
    case StageKind::MULTI_SINK:
        if (s.num_sub_sinks < 2u || s.num_sub_sinks > kStageMaxMultiSinks)
            return Fail(error_out, "MULTI_SINK num_sub_sinks must be in 2..8");
        if (s.num_keys > kStageMaxKeys) return Fail(error_out, "MULTI_SINK num_keys exceeds kStageMaxKeys");
        if (s.num_aggs == 0u || s.num_aggs > kStageMaxAggs)
            return Fail(error_out, "MULTI_SINK num_aggs must be in 1..16");
        if (!validate_agg_keys() || !validate_agg_items()) return false;
        for (uint8_t i = 0u; i < s.num_sub_sinks; ++i) {
            const auto &sub = s.sub_sinks[i];
            if (!IsValidAggMode(sub.agg_mode)) return Fail(error_out, "MULTI_SINK invalid sub_sink agg_mode");
            if (sub.agg_mode == StageAggMode::SMEM_HASH)
                return Fail(error_out, "MULTI_SINK SMEM_HASH sub_sink unsupported");
            if (s.num_keys < 8u && (static_cast<unsigned>(sub.key_mask) >> s.num_keys) != 0u)
                return Fail(error_out, "MULTI_SINK sub_sink key_mask has bits beyond num_keys");
            if (sub.key_mask == 0u && sub.agg_mode != StageAggMode::UNGROUPED_A0)
                return Fail(error_out, "MULTI_SINK ungrouped sub_sink requires UNGROUPED_A0 mode");
            if (sub.key_mask != 0u && sub.agg_mode == StageAggMode::UNGROUPED_A0)
                return Fail(error_out, "MULTI_SINK grouped sub_sink cannot use UNGROUPED_A0 mode");
        }
        break;
    }
    if (!ir.probes.empty()) {
        auto reject_cand = [&](uint8_t r) { return r < kStageMaxRegs && reg_cand_owner[r] >= 0; };
        for (uint8_t i = 0u; i < s.num_project_cols; ++i) if (reject_cand(s.project_regs[i])) return Fail(error_out, "sink project_reg cannot reference cand_rid_reg");
        for (uint8_t k = 0u; k < s.num_keys; ++k) if (reject_cand(s.key_regs[k])) return Fail(error_out, "sink key_reg cannot reference cand_rid_reg");
        for (uint8_t a = 0u; a < s.num_aggs; ++a) if (s.aggs[a].has_val != 0u && reject_cand(s.aggs[a].val_reg)) return Fail(error_out, "sink agg val_reg cannot reference cand_rid_reg");
    }

    return true;
}

bool CanonicalizeStageIR(const StageIR &raw,
                         StageIR &canonical_out,
                         StageLiteralBindings &bindings_out,
                         StageSignature &sig_out,
                         std::string &error_out) {
    return CanonicalizeStageIR(raw, nullptr, canonical_out, bindings_out, sig_out, error_out);
}

bool CanonicalizeStageIR(const StageIR &raw,
                         const StageLiteralBindings *raw_literals_in,
                         StageIR &canonical_out,
                         StageLiteralBindings &bindings_out,
                         StageSignature &sig_out,
                         std::string &error_out) {
    canonical_out = StageIR{};
    bindings_out.Clear();
    sig_out = StageSignature{};
    error_out.clear();

    if (!ValidateStageIR(raw, error_out)) {
        return false;
    }

    StageIR canon{};
    canon.kind = raw.kind;
    canon.target_cap_flags = raw.target_cap_flags;
    canon.has_input_filter_bitmask = (raw.has_input_filter_bitmask != 0u) ? 1u : 0u;
    canon.num_string_preds = raw.num_string_preds;

    std::array<uint8_t, kStageMaxRegs> reg_map{};
    reg_map.fill(kStageNoReg);
    uint8_t next_reg = 0u;

    auto intern_col = [&](uint16_t raw_col_idx, uint16_t &load_id_out) -> bool {
        StageColumnInput col = GetActiveColInput(raw, raw_col_idx);
        if (col.source_kind == StageSourceKind::INDEXED_GATHER) {
            if (col.index_reg >= kStageMaxRegs || reg_map[col.index_reg] == kStageNoReg) {
                return Fail(error_out, "INDEXED_GATHER index_reg missing canonical mapping");
            }
            col.index_reg = reg_map[col.index_reg];
        }
        bool conflict = false;
        const uint16_t id = canon.col_loads.Intern(col, &conflict);
        if (conflict || id == kStageInvalidLoadId) {
            return Fail(error_out, "failed to intern column into StageColLoadTable");
        }
        load_id_out = id;
        return true;
    };

    std::size_t next_pi = 0u;
    auto emit_ready_probes = [&]() -> bool {
        while (next_pi < raw.probes.size()) {
            const auto &rp = raw.probes[next_pi];
            bool ready = true;
            for (uint8_t k = 0u; k < rp.num_keys; ++k) if (reg_map[rp.key_regs[k]] == kStageNoReg) { ready = false; break; }
            if (!ready) break;
            StageProbeStep cp{};
            cp.kind = rp.kind; cp.build_table_id = rp.build_table_id; cp.num_keys = rp.num_keys; cp.null_eq_mask = rp.null_eq_mask;
            cp.is_build_key_unique = (rp.is_build_key_unique != 0u) ? 1u : 0u;
            cp.is_dict_preprobe = (rp.is_dict_preprobe != 0u) ? 1u : 0u;
            cp.is_signed_key = (rp.key_dtypes[0] >= TENZZA_DTYPE_I8 && rp.key_dtypes[0] <= TENZZA_DTYPE_I64) ? 1u : 0u;
            cp.max_chain_inline = (cp.is_build_key_unique != 0u && rp.residual_pred_reg == kStageNoReg) ? 0u : rp.max_chain_inline;
            cp.null_aware_anti = (rp.null_aware_anti != 0u) ? 1u : 0u;
            for (uint8_t k = 0u; k < rp.num_keys; ++k) { cp.key_regs[k] = reg_map[rp.key_regs[k]]; cp.key_dtypes[k] = rp.key_dtypes[k]; }
            if (rp.out_build_rid_reg != kStageNoReg) {
                if (next_reg >= kStageMaxRegs) return Fail(error_out, "canonical register budget exhausted");
                cp.out_build_rid_reg = next_reg++; reg_map[rp.out_build_rid_reg] = cp.out_build_rid_reg;
            }
            if (rp.cand_rid_reg != kStageNoReg) {
                if (next_reg >= kStageMaxRegs) return Fail(error_out, "canonical register budget exhausted");
                cp.cand_rid_reg = next_reg++; reg_map[rp.cand_rid_reg] = cp.cand_rid_reg;
            }
            canon.probes.push_back(cp);
            ++next_pi;
        }
        return true;
    };

    canon.instrs.reserve(raw.instrs.size());
    for (std::size_t pc = 0u; pc < raw.instrs.size(); ++pc) {
        if (!emit_ready_probes()) return false;
        const auto &ri = raw.instrs[pc];
        StageExprInstr ci{};
        ci.opcode = ri.opcode;
        ci.result_dtype = ri.result_dtype;
        ci.flags = ri.flags;
        ci.aux_u8 = ri.aux_u8;

        if (ri.opcode == TENZZA_EOP_COLUMN) {
            uint16_t lid = kStageInvalidLoadId;
            if (!intern_col(ri.load_id, lid)) return false;
            ci.load_id = lid;
        } else if (ri.opcode == TENZZA_EOP_STRING_PRED_REF) {
            ci.src0_reg = ri.src0_reg;
        } else {
            const uint8_t mask = StageInstrRegOperandMask(ri.opcode, ri.src1_reg, ri.aux_u8);
            if ((mask & 1u) != 0u) ci.src0_reg = reg_map[ri.src0_reg];
            if ((mask & 2u) != 0u) ci.src1_reg = reg_map[ri.src1_reg];
            if ((mask & 4u) != 0u) ci.src2_reg = reg_map[ri.src2_reg];
        }

        // Literal extraction: move all scalar immediates into bindings_out and zero them in IR.
        if (ri.opcode == TENZZA_EOP_CONSTANT) {
            if ((ri.flags & kStageInstrFlagConstNull) == 0u) {
                if (ri.result_dtype == TENZZA_DTYPE_I128) {
                    uint64_t lo = static_cast<uint64_t>(ri.imm_i64);
                    uint64_t hi = ri.imm_u64;
                    if (ri.const_slot_idx != kStageNoSlot && raw_literals_in != nullptr) {
                        if (static_cast<std::size_t>(ri.const_slot_idx) + 1u >=
                            raw_literals_in->words.size()) {
                            return Fail(error_out, "pre-bound I128 literal slot out of range");
                        }
                        lo = raw_literals_in->words[ri.const_slot_idx];
                        hi = raw_literals_in->words[ri.const_slot_idx + 1u];
                    }
                    ci.const_slot_idx = bindings_out.AppendI128(lo, hi);
                } else {
                    uint64_t word = static_cast<uint64_t>(ri.imm_i64);
                    if (ri.const_slot_idx != kStageNoSlot && raw_literals_in != nullptr) {
                        if (ri.const_slot_idx >= raw_literals_in->words.size()) {
                            return Fail(error_out, "pre-bound scalar literal slot out of range");
                        }
                        word = raw_literals_in->words[ri.const_slot_idx];
                    }
                    ci.const_slot_idx = bindings_out.AppendU64(word);
                }
            }
        } else if (HasSingleImmediateConst(ri)) {
            uint64_t word = static_cast<uint64_t>(ri.imm_i64);
            if (ri.const_slot_idx != kStageNoSlot && raw_literals_in != nullptr) {
                if (ri.const_slot_idx >= raw_literals_in->words.size()) {
                    return Fail(error_out, "pre-bound immediate literal slot out of range");
                }
                word = raw_literals_in->words[ri.const_slot_idx];
            }
            ci.const_slot_idx = bindings_out.AppendU64(word);
            if (PreservesImmU64Metadata(ri.opcode)) {
                ci.imm_u64 = ri.imm_u64;
            }
        } else {
            if (PreservesImmI64Metadata(ri.opcode)) ci.imm_i64 = ri.imm_i64;
            if (PreservesImmU64Metadata(ri.opcode)) ci.imm_u64 = ri.imm_u64;
        }

        if (next_reg >= kStageMaxRegs) {
            return Fail(error_out, "canonical register budget exhausted");
        }
        ci.dst_reg = next_reg++;
        reg_map[ri.dst_reg] = ci.dst_reg;
        ci.norm_compute_width = ComputeNormComputeWidth(ci);
        canon.instrs.push_back(ci);
    }
    if (!emit_ready_probes()) return false;
    if (next_pi != raw.probes.size()) return Fail(error_out, "probe dependency order invalid");
    for (std::size_t ci = 0u; ci < canon.probes.size(); ++ci)
        if (raw.probes[ci].residual_pred_reg != kStageNoReg) canon.probes[ci].residual_pred_reg = reg_map[raw.probes[ci].residual_pred_reg];

    // Canonicalize SIP bloom.
    if (raw.sip_bloom.enabled != 0u) {
        uint16_t lid = kStageInvalidLoadId;
        if (!intern_col(raw.sip_bloom.key_load_id, lid)) return false;
        canon.sip_bloom.enabled = 1u;
        canon.sip_bloom.has_zonemap = (raw.sip_bloom.has_zonemap != 0u) ? 1u : 0u;
        canon.sip_bloom.key_load_id = lid;
    }

    // Canonicalize IN-lists & extract their values into bindings_out.
    canon.in_lists.reserve(raw.in_lists.size());
    for (const auto &ril : raw.in_lists) {
        StageInListSpec cil{};
        uint16_t lid = kStageInvalidLoadId;
        if (!intern_col(ril.load_id, lid)) return false;
        cil.load_id = lid;
        cil.dtype = ril.dtype;
        cil.negated = (ril.negated != 0u) ? 1u : 0u;
        cil.has_null_entry = (ril.has_null_entry != 0u) ? 1u : 0u;
        cil.use_bitset = (ril.use_bitset != 0u) ? 1u : 0u;
        cil.const_base_slot = static_cast<uint16_t>(bindings_out.words.size());
        if (!ril.raw_values.empty()) {
            cil.num_values = static_cast<uint16_t>(ril.raw_values.size());
            for (uint64_t v : ril.raw_values) {
                bindings_out.words.push_back(v);
            }
        } else {
            cil.num_values = ril.num_values;
            for (uint16_t j = 0u; j < ril.num_values; ++j) {
                uint64_t v = 0ULL;
                if (ril.const_base_slot != kStageNoSlot && raw_literals_in != nullptr) {
                    const std::size_t src_idx =
                        static_cast<std::size_t>(ril.const_base_slot) + j;
                    if (src_idx >= raw_literals_in->words.size()) {
                        return Fail(error_out, "pre-bound in_list literal slot out of range");
                    }
                    v = raw_literals_in->words[src_idx];
                }
                bindings_out.words.push_back(v);
            }
        }
        canon.in_lists.push_back(std::move(cil));
    }
    canon.inline_str_preds.reserve(raw.inline_str_preds.size());
    for (const auto &rsp : raw.inline_str_preds) {
        uint16_t lid = kStageInvalidLoadId;
        if (!intern_col(rsp.col_load_id, lid)) return false;
        canon.inline_str_preds.push_back({rsp.kind, rsp.op, static_cast<uint8_t>(rsp.invert != 0u ? 1u : 0u), 0u, lid, 0u});
    }

    // Canonicalize filter clauses while strictly respecting may_throw reordering barriers.
    auto gather_load_may_throw = [&](uint16_t lid) noexcept {
        if (lid >= canon.col_loads.Size()) return false;
        const auto &ce = canon.col_loads.entries[lid];
        return ce.source_kind == StageSourceKind::INDEXED_GATHER && ce.index_reg < kStageMaxRegs &&
               ExprPredMayThrow(canon.instrs, ce.index_reg, 0u, 0u, &canon.col_loads);
    };
    canon.filters.reserve(raw.filters.size());
    for (const auto &rf : raw.filters) {
        StageFilterClause cf{};
        cf.kind = rf.kind;
        cf.may_throw = (rf.may_throw != 0u) ? 1u : 0u;
        if (rf.kind == static_cast<uint8_t>(StageFilterKind::EXPR_PRED)) {
            cf.pred_reg = reg_map[rf.pred_reg];
            cf.in_list_idx = kStageNoSlot;
            cf.instr_begin = rf.instr_begin;
            cf.instr_end = rf.instr_end;
            if (cf.may_throw == 0u &&
                ExprPredMayThrow(canon.instrs, cf.pred_reg, cf.instr_begin, cf.instr_end, &canon.col_loads)) {
                cf.may_throw = 1u;
            }
        } else if (rf.kind == static_cast<uint8_t>(StageFilterKind::IN_LIST)) {
            cf.pred_reg = kStageNoReg;
            cf.in_list_idx = rf.in_list_idx;
            if (cf.may_throw == 0u && cf.in_list_idx < canon.in_lists.size() &&
                gather_load_may_throw(canon.in_lists[cf.in_list_idx].load_id)) {
                cf.may_throw = 1u;
            }
        } else if (rf.kind == static_cast<uint8_t>(StageFilterKind::INLINE_STR_PRED)) {
            cf.pred_reg = kStageNoReg; cf.in_list_idx = rf.in_list_idx;
            if (cf.may_throw == 0u && cf.in_list_idx < canon.inline_str_preds.size() && gather_load_may_throw(canon.inline_str_preds[cf.in_list_idx].col_load_id)) cf.may_throw = 1u;
        } else {
            cf.pred_reg = kStageNoReg;
            cf.in_list_idx = kStageNoSlot;
            if (cf.may_throw == 0u && canon.sip_bloom.enabled != 0u &&
                gather_load_may_throw(canon.sip_bloom.key_load_id)) {
                cf.may_throw = 1u;
            }
        }
        canon.filters.push_back(cf);
    }

    // Reorder pure no-throw clauses only within contiguous non-throwing segments
    // separated by may_throw barriers (never crossing a barrier).
    std::size_t seg = 0u;
    while (seg < canon.filters.size()) {
        if (canon.filters[seg].may_throw != 0u) {
            ++seg;
            continue;
        }
        std::size_t end = seg + 1u;
        while (end < canon.filters.size() && canon.filters[end].may_throw == 0u) {
            ++end;
        }
        if (end - seg > 1u && !SegmentDependsOnExprPredReg(canon, seg, end)) {
            std::stable_sort(
                canon.filters.begin() + static_cast<std::ptrdiff_t>(seg),
                canon.filters.begin() + static_cast<std::ptrdiff_t>(end),
                [&canon](const StageFilterClause &a, const StageFilterClause &b) {
                    return ComputeFilterClauseCost(canon, a) < ComputeFilterClauseCost(canon, b);
                });
        }
        seg = end;
    }

    // Canonicalize sink specification (remapping SSA registers & zeroing unused tail slots).
    canon.sink = StageSinkSpec{};
    canon.sink.kind = raw.sink.kind;
    auto canon_proj = [&]() {
        canon.sink.num_project_cols = raw.sink.num_project_cols;
        for (uint8_t i = 0u; i < raw.sink.num_project_cols; ++i) {
            canon.sink.project_regs[i] = reg_map[raw.sink.project_regs[i]];
            canon.sink.project_dtypes[i] = raw.sink.project_dtypes[i];
        }
    };
    auto canon_order = [&]() {
        canon.sink.limit_k = 0u; canon.sink.offset_m = 0u;
        canon.sink.num_order_keys = raw.sink.num_order_keys;
        canon.sink.stable_tiebreak = (raw.sink.stable_tiebreak != 0u) ? 1u : 0u;
        for (uint8_t k = 0u; k < raw.sink.num_order_keys; ++k) {
            StageOrderKeySpec ok = raw.sink.order_keys[k];
            ok.key_reg = reg_map[ok.key_reg]; ok.desc = (ok.desc != 0u) ? 1u : 0u; ok.nulls_first = (ok.nulls_first != 0u) ? 1u : 0u;
            canon.sink.order_keys[k] = ok;
        }
    };
    auto canon_agg = [&]() {
        canon.sink.num_keys = raw.sink.num_keys; canon.sink.num_aggs = raw.sink.num_aggs;
        canon.sink.has_global_filter_bitmask = (raw.sink.has_global_filter_bitmask != 0u) ? 1u : 0u;
        canon.sink.track_overflow_flag = (raw.sink.track_overflow_flag != 0u) ? 1u : 0u;
        for (uint8_t k = 0u; k < raw.sink.num_keys; ++k) {
            canon.sink.key_regs[k] = reg_map[raw.sink.key_regs[k]]; canon.sink.key_dtypes[k] = raw.sink.key_dtypes[k];
            canon.sink.key_is_dict_u32[k] = (raw.sink.key_is_dict_u32[k] != 0u) ? 1u : 0u;
            canon.sink.key_is_short_str128[k] = (raw.sink.key_is_short_str128[k] != 0u) ? 1u : 0u;
        }
        for (uint8_t a = 0u; a < raw.sink.num_aggs; ++a) {
            StageAggItemSpec item = raw.sink.aggs[a];
            item.has_val = (item.has_val != 0u) ? 1u : 0u; item.has_filter_mask = (item.has_filter_mask != 0u) ? 1u : 0u;
            if (item.has_filter_mask == 0u) item.filter_mask_idx = 0u;
            item.checked_i128 = (item.checked_i128 != 0u) ? 1u : 0u;
            if (item.has_val == 0u) item.val_dtype = TENZZA_DTYPE_I64;
            item.val_reg = (item.has_val != 0u) ? reg_map[item.val_reg] : kStageNoReg;
            canon.sink.aggs[a] = item;
        }
    };
    switch (raw.sink.kind) {
    case StageKind::EXPR_PROJECT:
        canon.sink.dual_scalar_sum = (raw.sink.dual_scalar_sum != 0u) ? 1u : 0u; canon_proj();
        break;
    case StageKind::FILTER_BITMASK:
        break;
    case StageKind::AGG_UNGROUPED:
    case StageKind::AGG_GROUPED:
        canon.sink.agg_mode = raw.sink.agg_mode; canon_agg();
        break;
    case StageKind::TOPN_BLOCK:
        canon.sink.has_global_filter_bitmask = (raw.sink.has_global_filter_bitmask != 0u) ? 1u : 0u; canon_order();
        break;
    case StageKind::RADIX_SCATTER:
        canon.sink.has_global_filter_bitmask = (raw.sink.has_global_filter_bitmask != 0u) ? 1u : 0u;
        canon.sink.num_hash_keys = raw.sink.num_hash_keys; canon.sink.num_radix_bits = raw.sink.num_radix_bits;
        for (uint8_t k = 0u; k < raw.sink.num_hash_keys; ++k) canon.sink.hash_key_regs[k] = reg_map[raw.sink.hash_key_regs[k]];
        break;
    case StageKind::POST_AGG_FINALIZE:
        canon.sink.has_global_filter_bitmask = (raw.sink.has_global_filter_bitmask != 0u) ? 1u : 0u;
        canon.sink.post_agg_topk = (raw.sink.post_agg_topk != 0u) ? 1u : 0u;
        if (canon.sink.post_agg_topk != 0u) canon_order(); else canon_proj();
        break;
    case StageKind::MULTI_SINK:
        canon.sink.num_sub_sinks = raw.sink.num_sub_sinks; canon_agg();
        for (uint8_t i = 0u; i < raw.sink.num_sub_sinks; ++i)
            canon.sink.sub_sinks[i] = {raw.sink.sub_sinks[i].agg_mode, raw.sink.sub_sinks[i].key_mask, {0u, 0u}};
        break;
    }

    // Mirror canonical col_loads into canon.columns with canonical_slot populated.
    canon.columns.reserve(canon.col_loads.entries.size());
    for (const auto &e : canon.col_loads.entries) {
        canon.columns.push_back(ColumnViewToStageInput(e));
    }

    sig_out = ComputeCanonicalSignature(canon);
    canonical_out = std::move(canon);
    return true;
}

bool LowerExprProgramToStageIR(const TenzzaExprProgramDesc &program,
                               const TenzzaColumnView *inputs,
                               uint32_t count,
                               int32_t output_dtype,
                               StageIR &raw_out,
                               StageLiteralBindings &raw_literals_out,
                               std::string &error_out) {
    raw_out = StageIR{};
    raw_literals_out.Clear();
    error_out.clear();

    if (count > 256u || (count > 0u && !inputs) || program.num_inputs > count) {
        return Fail(error_out, "invalid inputs pointer or count");
    }
    if (program.num_instructions == 0u || program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) {
        return Fail(error_out, "program.num_instructions out of range");
    }
    if (program.output_reg >= 64u || program.max_live_regs > 64u) {
        return Fail(error_out, "program register bounds exceed 64");
    }
    if (program.collation_is_non_binary != 0u) {
        return Fail(error_out, "non-binary collation unsupported in StageIR");
    }
    if (!IsScalarDType(output_dtype) || output_dtype != static_cast<int32_t>(program.output_dtype)) {
        return Fail(error_out, "output_dtype unsupported or mismatches program.output_dtype");
    }

    StageIR stage{};
    stage.kind = StageKind::EXPR_PROJECT;

    // Map each referenced input column (preserving raw input index as orig_col_idx).
    std::vector<uint16_t> input_to_col_idx(count, kStageInvalidLoadId);
    auto ensure_input_col = [&](uint32_t idx, uint16_t &col_idx_out) -> bool {
        if (idx >= count) {
            return Fail(error_out, "COLUMN input index out of range");
        }
        if (input_to_col_idx[idx] != kStageInvalidLoadId) {
            col_idx_out = input_to_col_idx[idx];
            return true;
        }
        const auto &v = inputs[idx];
        if (v.d_indexed_row_ids != nullptr) {
            return Fail(error_out, "deferred d_indexed_row_ids unsupported in expression lowering");
        }
        StageSourceKind sk = StageSourceKind::FLAT;
        switch (v.storage_kind) {
        case TENZZA_STORAGE_FLAT:
            sk = StageSourceKind::FLAT;
            break;
        case TENZZA_STORAGE_FIXED_COMP_REF:
            sk = StageSourceKind::FIXED_COMP_REF;
            break;
        case TENZZA_STORAGE_VARCHAR_DICT_REF:
            sk = StageSourceKind::VARCHAR_DICT_REF;
            break;
        case TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT:
            sk = StageSourceKind::VARCHAR_DICT_TRANSIENT;
            break;
        default:
            return Fail(error_out, "unsupported TenzzaColumnStorageKind for StageIR");
        }
        StageColumnInput col{};
        col.dtype = v.dtype;
        col.source_kind = sk;
        col.has_nulls = (v.has_nulls != 0u) ? 1u : 0u;
        col.source_table_id = 0u;
        col.orig_col_idx = static_cast<uint16_t>(idx);
        col.canonical_slot = 0u;
        col.index_reg = kStageNoReg;
        if (!ValidateColumnDescriptor(col, error_out)) return false;
        if (stage.columns.size() >= kStageMaxActiveCols) {
            return Fail(error_out, "active column count exceeds kStageMaxActiveCols");
        }
        const uint16_t slot = static_cast<uint16_t>(stage.columns.size());
        stage.columns.push_back(col);
        input_to_col_idx[idx] = slot;
        col_idx_out = slot;
        return true;
    };

    // Convert virtual register bytecode into pure SSA StageExprInstrs.
    std::array<uint8_t, 64u> vreg_to_ssa{};
    vreg_to_ssa.fill(kStageNoReg);
    std::array<int32_t, 64u> vreg_dtype{};
    vreg_dtype.fill(-1);
    uint8_t next_ssa_reg = 0u;
    uint8_t max_string_pred_plus1 = 0u;

    stage.instrs.reserve(program.num_instructions);
    for (uint16_t pc = 0u; pc < program.num_instructions; ++pc) {
        const auto &op = program.instructions[pc];
        if (op.dst_reg >= 64u || op.opcode == 0u || op.opcode > TENZZA_EOP_DECIMAL128_DIV ||
            op.opcode == TENZZA_EOP_STRING_SLICE_LIT || op.opcode == TENZZA_EOP_STRING_SUBSTR) {
            return Fail(error_out, "unsupported bytecode instruction for StageIR lowering");
        }
        if ((op.opcode == TENZZA_EOP_ADD || op.opcode == TENZZA_EOP_SUBTRACT) && op.aux_u8 != 0u) {
            return Fail(error_out, "unsupported temporal aux_u8 on ADD/SUBTRACT");
        }
        if (op.opcode == TENZZA_EOP_DECIMAL128_DIV && op.result_type == TENZZA_DTYPE_F64) {
            return Fail(error_out, "DECIMAL128_DIV F64 mode unsupported in StageIR lowering");
        }

        StageExprInstr ins{};
        ins.opcode = op.opcode;
        ins.result_dtype = op.result_type;
        ins.flags = op.flags;
        ins.aux_u8 = op.aux_u8;
        ins.imm_i64 = op.imm_i64;
        ins.imm_u64 = op.imm_u64;

        if (op.opcode == TENZZA_EOP_COLUMN) {
            uint16_t col_idx = kStageInvalidLoadId;
            if (!ensure_input_col(op.src0_reg, col_idx)) return false;
            ins.load_id = col_idx;
        } else if (op.opcode == TENZZA_EOP_STRING_PRED_REF) {
            if (op.src0_reg >= 255u) {
                return Fail(error_out, "STRING_PRED_REF index exceeds max (254)");
            }
            ins.src0_reg = op.src0_reg;
            if (static_cast<unsigned>(op.src0_reg) + 1u > max_string_pred_plus1) {
                max_string_pred_plus1 = static_cast<uint8_t>(op.src0_reg + 1u);
            }
        } else {
            const uint8_t mask = StageInstrRegOperandMask(op.opcode, op.src1_reg, op.aux_u8);
            if ((mask & 1u) != 0u) {
                if (op.src0_reg >= 64u || vreg_to_ssa[op.src0_reg] == kStageNoReg) {
                    return Fail(error_out, "bytecode src0_reg undefined");
                }
                ins.src0_reg = vreg_to_ssa[op.src0_reg];
            }
            if ((mask & 2u) != 0u) {
                if (op.src1_reg >= 64u || vreg_to_ssa[op.src1_reg] == kStageNoReg) {
                    return Fail(error_out, "bytecode src1_reg undefined");
                }
                ins.src1_reg = vreg_to_ssa[op.src1_reg];
            }
            if ((mask & 4u) != 0u) {
                if (op.src2_reg >= 64u || vreg_to_ssa[op.src2_reg] == kStageNoReg) {
                    return Fail(error_out, "bytecode src2_reg undefined");
                }
                ins.src2_reg = vreg_to_ssa[op.src2_reg];
            }
        }

        // Record extracted literals in raw_literals_out and assign const_slot_idx while
        // retaining raw immediates so both 5-arg and 6-arg CanonicalizeStageIR() agree identically.
        if (op.opcode == TENZZA_EOP_CONSTANT && (op.flags & kStageInstrFlagConstNull) == 0u) {
            if (op.result_type == TENZZA_DTYPE_I128) {
                ins.const_slot_idx =
                    raw_literals_out.AppendI128(static_cast<uint64_t>(op.imm_i64), op.imm_u64);
            } else {
                ins.const_slot_idx =
                    raw_literals_out.AppendU64(static_cast<uint64_t>(op.imm_i64));
            }
        } else if (HasSingleImmediateConst(ins)) {
            ins.const_slot_idx = raw_literals_out.AppendU64(static_cast<uint64_t>(op.imm_i64));
        }

        if (next_ssa_reg >= kStageMaxRegs) {
            return Fail(error_out, "SSA register limit exceeded during lowering");
        }
        ins.dst_reg = next_ssa_reg++;
        vreg_to_ssa[op.dst_reg] = ins.dst_reg;
        vreg_dtype[op.dst_reg] = static_cast<int32_t>(op.result_type);
        stage.instrs.push_back(ins);
    }

    if (vreg_to_ssa[program.output_reg] == kStageNoReg ||
        vreg_dtype[program.output_reg] != output_dtype) {
        return Fail(error_out, "program.output_reg undefined or dtype mismatch");
    }

    stage.num_string_preds = max_string_pred_plus1;
    stage.sink.kind = StageKind::EXPR_PROJECT;
    stage.sink.num_project_cols = 1u;
    stage.sink.project_regs[0] = vreg_to_ssa[program.output_reg];
    stage.sink.project_dtypes[0] = output_dtype;

    if (!ValidateStageIR(stage, error_out)) {
        return false;
    }

    raw_out = std::move(stage);
    return true;
}

} // namespace tenzza::jit
