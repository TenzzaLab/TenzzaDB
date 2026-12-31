// SPDX-License-Identifier: Apache-2.0
// Hardware-agnostic Linear Pipeline Stage IR, ColLoadTable deduplication,
// SSA validation, literal extraction, and 128-bit structural signature hashing.
// Pure host-safe C++20/C++23: zero CUDA/HIP/Metal runtime headers.
#pragma once

#include "common/runtime_utils/jit_cache_key.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_types.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {

inline constexpr uint8_t kStageNoReg = 0xFFu;
inline constexpr uint16_t kStageNoSlot = 0xFFFFu;
inline constexpr uint16_t kStageInvalidLoadId = 0xFFFFu;
inline constexpr uint32_t kStageMaxRegs = 192u;
inline constexpr uint32_t kStageMaxInListValues = 64u;
inline constexpr uint32_t kStageMaxProjectCols = 16u;
inline constexpr uint32_t kStageMaxInlineStrPreds = 4u;

inline constexpr uint8_t kStageInstrFlagConstNull = 0x01u;
inline constexpr uint8_t kStageInstrFlagChecked = 0x02u;
inline constexpr uint8_t kStageInstrFlagUtf8 = 0x04u;
inline constexpr uint8_t kStageInstrFlagLogicalCast = 0x08u;

// Bitmask of active encodings for FIXED_COMP_REF columns (0 = unknown/all).
inline constexpr uint8_t kStageCompEncConst     = 0x01u;
inline constexpr uint8_t kStageCompEncRle       = 0x02u;
inline constexpr uint8_t kStageCompEncBp        = 0x04u;
inline constexpr uint8_t kStageCompEncUncomp    = 0x08u;
inline constexpr uint8_t kStageCompEncByteSplit = 0x10u;
inline constexpr uint8_t kStageCompEncDeltaFor  = 0x20u;
inline constexpr uint8_t kStageCompEncAll       = 0x3Fu;

inline constexpr uint32_t kStageTargetCapNone = 0u;
inline constexpr uint32_t kStageTargetCapWarp64 = (1u << 0);
inline constexpr uint32_t kStageTargetCapInt128Native = (1u << 1);
inline constexpr uint32_t kStageTargetCapMetalUma = (1u << 2);

struct StageComplexityBudget {
    static constexpr uint32_t kStageMaxActiveCols = 24u;
    static constexpr uint32_t kStageMaxInstrs = 128u;
    static constexpr uint32_t kStageMaxFilters = 16u;
    static constexpr uint32_t kStageMaxProbes = 6u;
    static constexpr uint32_t kStageMaxKeys = 8u;
    static constexpr uint32_t kStageMaxAggs = 16u;
    static constexpr uint32_t kStageMaxTopKBound = 512u;
    static constexpr uint32_t kStageMaxTopKKeys = 4u;
    static constexpr uint32_t kStageMaxMultiSinks = 8u;
};

inline constexpr uint32_t kStageMaxActiveCols = StageComplexityBudget::kStageMaxActiveCols;
inline constexpr uint32_t kStageMaxInstrs = StageComplexityBudget::kStageMaxInstrs;
inline constexpr uint32_t kStageMaxFilters = StageComplexityBudget::kStageMaxFilters;
inline constexpr uint32_t kStageMaxProbes = StageComplexityBudget::kStageMaxProbes;
inline constexpr uint32_t kStageMaxKeys = StageComplexityBudget::kStageMaxKeys;
inline constexpr uint32_t kStageMaxAggs = StageComplexityBudget::kStageMaxAggs;
inline constexpr uint32_t kStageMaxGroupedAggs = StageComplexityBudget::kStageMaxAggs;
inline constexpr uint32_t kStageMaxTopKBound = StageComplexityBudget::kStageMaxTopKBound;
inline constexpr uint32_t kStageMaxTopKKeys = StageComplexityBudget::kStageMaxTopKKeys;
inline constexpr uint32_t kStageMaxMultiSinks = StageComplexityBudget::kStageMaxMultiSinks;

enum class StageKind : uint8_t {
    EXPR_PROJECT = 0u,
    FILTER_BITMASK = 1u,
    AGG_UNGROUPED = 2u,
    AGG_GROUPED = 3u,
    TOPN_BLOCK = 4u,
    RADIX_SCATTER = 5u,
    POST_AGG_FINALIZE = 6u,
    MULTI_SINK = 7u
};

enum class StageSourceKind : uint8_t {
    FLAT = 0u,
    FIXED_COMP_REF = 1u,
    VARCHAR_DICT_REF = 2u,
    VARCHAR_DICT_TRANSIENT = 3u,
    ROW_ID_ARANGE = 4u,
    INDEXED_GATHER = 5u,
    VARCHAR_SHORT_STR128 = 6u
};

enum class StageFilterKind : uint8_t { EXPR_PRED = 0u, IN_LIST = 1u, SIP_BLOOM = 2u, INLINE_STR_PRED = 3u };
using StageFilterClauseKind = StageFilterKind;
enum class StageInlineStrPredKind : uint8_t { DICT_BITMAP = 0u, FLAT_SHORT_STR = 1u };
enum class StageFlatShortStrOp : uint8_t { EQ = 0u, NEQ = 1u, LIKE_PREFIX = 2u };

enum class StageProbeKind : uint8_t {
    SEMI = 0u,
    ANTI = 1u,
    UNIQUE_INNER = 2u,
    UNIQUE_LEFT = 3u,
    MARK = 4u,
    INNER = 2u,
    LEFT = 3u
};

enum class StageAggMode : uint8_t {
    UNGROUPED_A0 = 0u,
    SMEM_HASH = 1u,
    GLOBAL_HASH = 2u,
    DIRECT_ARRAY = 3u
};

// Preserves exact e5expr_ / e5filt_ / e5agg_ cache filename prefixes required by existing tests.
const char *StageCachePrefix(StageKind kind) noexcept;

struct StageColumnInput {
    int32_t dtype = TENZZA_DTYPE_I64;
    StageSourceKind source_kind = StageSourceKind::FLAT;
    uint8_t has_nulls = 0u;
    uint8_t source_table_id = 0u; // 0 = primary scan, 1..6 = read-only build table
    uint16_t orig_col_idx = 0u;
    uint16_t canonical_slot = 0u;
    uint8_t index_reg = kStageNoReg; // for INDEXED_GATHER: SSA register holding build_rid
    uint8_t comp_enc_mask = 0u;      // FIXED_COMP_REF active encoding mask (0 = unknown/all)
    uint8_t proven_non_null = 0u;    // 1 = statically proven non-null (elides runtime .valid branches)
    uint8_t gather_target_kind = 0u; // For INDEXED_GATHER: StageSourceKind of target table col

    bool operator==(const StageColumnInput &) const = default;
};

struct StageColLoadEntry {
    uint16_t load_id = 0u;
    uint16_t orig_col_idx = 0u;
    int32_t dtype = TENZZA_DTYPE_I64;
    StageSourceKind source_kind = StageSourceKind::FLAT;
    uint8_t has_nulls = 0u;
    uint8_t source_table_id = 0u;
    uint8_t index_reg = kStageNoReg;
    uint8_t comp_enc_mask = 0u;
    uint8_t proven_non_null = 0u;
    uint8_t gather_target_kind = 0u;

    bool operator==(const StageColLoadEntry &) const = default;
};

struct StageColLoadTable {
    std::vector<StageColLoadEntry> entries;

    // Deduplicates by (source_table_id, orig_col_idx, source_kind, index_reg).
    // Returns canonical load_id, or kStageInvalidLoadId on dtype conflict or capacity overflow.
    uint16_t Intern(const StageColumnInput &col, bool *conflict_out = nullptr);

    int32_t Find(uint8_t source_table_id,
                 uint16_t orig_col_idx,
                 StageSourceKind source_kind,
                 uint8_t index_reg) const noexcept;

    void Clear() noexcept { entries.clear(); }
    std::size_t Size() const noexcept { return entries.size(); }

    bool operator==(const StageColLoadTable &) const = default;
};

struct StageExprInstr {
    uint8_t opcode = 0u;
    uint8_t dst_reg = kStageNoReg;
    uint8_t src0_reg = kStageNoReg;
    uint8_t src1_reg = kStageNoReg;
    uint8_t src2_reg = kStageNoReg;
    uint8_t result_dtype = 0u;
    uint8_t flags = 0u;
    uint8_t aux_u8 = 0u;
    uint16_t load_id = kStageInvalidLoadId;
    uint16_t const_slot_idx = kStageNoSlot;
    int64_t imm_i64 = 0LL;
    uint64_t imm_u64 = 0ULL;
    uint8_t norm_compute_width = 0u; // Canonical narrow-int compute width (32b for I8/I16/I32 ops)
    uint8_t _pad[3] = {0u, 0u, 0u};

    bool operator==(const StageExprInstr &) const = default;
};

struct StageInListSpec {
    uint16_t load_id = kStageInvalidLoadId;
    int32_t dtype = TENZZA_DTYPE_I64;
    uint8_t negated = 0u;
    uint8_t has_null_entry = 0u;
    uint8_t use_bitset = 0u; // Compact integer range <= 64 span
    uint8_t _pad = 0u;
    uint16_t const_base_slot = kStageNoSlot;
    uint16_t num_values = 0u; // <= 64
    // Populated in raw IR before canonicalization; stripped in canonical IR after literal binding.
    std::vector<uint64_t> raw_values;

    bool operator==(const StageInListSpec &) const = default;
};

struct StageSipBloomSpec {
    uint8_t enabled = 0u;
    uint8_t has_zonemap = 0u;
    uint16_t key_load_id = kStageInvalidLoadId;

    bool operator==(const StageSipBloomSpec &) const = default;
};

struct StageInlineStrPred {
    StageInlineStrPredKind kind = StageInlineStrPredKind::DICT_BITMAP;
    uint8_t op = 0u, invert = 0u, pat_len = 0u; // pat_len <= 16; zeroed on canon for PTX reuse
    uint16_t col_load_id = kStageInvalidLoadId, _pad = 0u;
    bool operator==(const StageInlineStrPred &) const = default;
};

struct StageFilterClause {
    uint8_t kind = static_cast<uint8_t>(StageFilterKind::EXPR_PRED);
    uint8_t may_throw = 0u; // Strict reordering barrier: no clause may cross a throwing clause.
    uint16_t pred_reg = kStageNoReg;
    uint16_t in_list_idx = kStageNoSlot;
    uint16_t instr_begin = 0u;
    uint16_t instr_end = 0u;

    bool operator==(const StageFilterClause &) const = default;
};

struct StageProbeStep {
    StageProbeKind kind = StageProbeKind::SEMI;
    uint8_t build_table_id = 1u;             // 1..kStageMaxProbes (build table ID for INDEXED_GATHER)
    uint8_t num_keys = 0u;                   // 1..kStageMaxKeys (1 for OP3 inline-key / dict LUT)
    uint8_t null_eq_mask = 0u;               // Bit i = 1 iff key i uses IS NOT DISTINCT FROM
    uint8_t out_build_rid_reg = kStageNoReg; // I32 for INNER/LEFT; BOOL for MARK; kStageNoReg for SEMI/ANTI
    uint8_t is_build_key_unique = 1u;        // 1 = 0-loop O(1) unique probe; 0 = bounded 1:N micro-chain
    uint8_t is_dict_preprobe = 0u;           // 1 = O(1) VarcharDictPreprobeDesc LUT (d_dict_remap[code])
    uint8_t is_signed_key = 0u;              // 1 = signed key canonicalization / direct-bucket compare
    uint8_t residual_pred_reg = kStageNoReg; // Optional per-candidate BOOL SSA predicate
    uint8_t cand_rid_reg = kStageNoReg;      // Optional I32 candidate build_rid for SEMI/ANTI/MARK residual
    uint8_t max_chain_inline = 16u;          // Bounded 1:N chain cap (1..64; overflow -> d_flags[1] |= 2u)
    uint8_t null_aware_anti = 0u;            // 1 = SQL NOT IN null-aware ANTI
    uint8_t key_regs[kStageMaxKeys] = {
        kStageNoReg, kStageNoReg, kStageNoReg, kStageNoReg,
        kStageNoReg, kStageNoReg, kStageNoReg, kStageNoReg};
    int32_t key_dtypes[kStageMaxKeys] = {};

    bool operator==(const StageProbeStep &) const = default;
};
using StageProbeSpec = StageProbeStep;

struct StageAggItemSpec {
    int32_t agg_op = TENZZA_AGG_OP_COUNT_STAR;
    int32_t val_dtype = TENZZA_DTYPE_I64;
    int32_t out_dtype = TENZZA_DTYPE_I64;
    uint8_t val_reg = kStageNoReg;
    uint8_t has_val = 0u;
    uint8_t has_filter_mask = 0u;
    uint8_t filter_mask_idx = 0u;
    uint8_t checked_i128 = 0u;
    uint8_t val_transform = TENZZA_AGG_VAL_IDENTITY;
    uint8_t _pad[2] = {0u, 0u};

    bool operator==(const StageAggItemSpec &) const = default;
};

struct StageOrderKeySpec {
    uint8_t key_reg = kStageNoReg;
    uint8_t desc = 0u;
    uint8_t nulls_first = 0u;
    uint8_t _pad = 0u;
    int32_t dtype = TENZZA_DTYPE_I64;

    bool operator==(const StageOrderKeySpec &) const = default;
};

struct StageMultiSubSinkSpec {
    StageAggMode agg_mode = StageAggMode::UNGROUPED_A0;
    uint8_t key_mask = 0u; // Bitmask over sink.key_regs[0..num_keys-1] (0 => UNGROUPED_A0)
    uint8_t _pad[2] = {0u, 0u};

    bool operator==(const StageMultiSubSinkSpec &) const = default;
};

struct StageSinkSpec {
    StageKind kind = StageKind::EXPR_PROJECT;

    // Project outputs (EXPR_PROJECT)
    uint8_t num_project_cols = 0u;
    uint8_t dual_scalar_sum = 0u;
    uint8_t _pad0[2] = {0u, 0u};
    uint8_t project_regs[kStageMaxProjectCols] = {
        kStageNoReg, kStageNoReg, kStageNoReg, kStageNoReg,
        kStageNoReg, kStageNoReg, kStageNoReg, kStageNoReg,
        kStageNoReg, kStageNoReg, kStageNoReg, kStageNoReg,
        kStageNoReg, kStageNoReg, kStageNoReg, kStageNoReg};
    int32_t project_dtypes[kStageMaxProjectCols] = {};

    // Aggregation (AGG_UNGROUPED / AGG_GROUPED)
    uint8_t num_keys = 0u;
    uint8_t num_aggs = 0u;
    StageAggMode agg_mode = StageAggMode::UNGROUPED_A0;
    uint8_t has_global_filter_bitmask = 0u;
    uint8_t track_overflow_flag = 0u;
    uint8_t _pad1[3] = {0u, 0u, 0u};
    uint8_t key_regs[kStageMaxKeys] = {
        kStageNoReg, kStageNoReg, kStageNoReg, kStageNoReg,
        kStageNoReg, kStageNoReg, kStageNoReg, kStageNoReg};
    int32_t key_dtypes[kStageMaxKeys] = {};
    uint8_t key_is_dict_u32[kStageMaxKeys] = {};
    uint8_t key_is_short_str128[kStageMaxKeys] = {};
    StageAggItemSpec aggs[kStageMaxAggs] = {};

    // TopK (TOPN_BLOCK)
    uint32_t limit_k = 0u;
    uint32_t offset_m = 0u;
    uint8_t num_order_keys = 0u;
    uint8_t stable_tiebreak = 0u;
    uint8_t _pad2[2] = {0u, 0u};
    StageOrderKeySpec order_keys[kStageMaxTopKKeys] = {};

    // RadixScatter (RADIX_SCATTER)
    uint8_t num_hash_keys = 0u;
    uint8_t num_radix_bits = 0u;
    uint8_t _pad3[2] = {0u, 0u};
    uint8_t hash_key_regs[kStageMaxKeys] = {
        kStageNoReg, kStageNoReg, kStageNoReg, kStageNoReg,
        kStageNoReg, kStageNoReg, kStageNoReg, kStageNoReg};

    // PostAggFinalize (POST_AGG_FINALIZE: 0=HAVING scatter, 1=HAVING+inline BlockTopK)
    // & MultiSink (MULTI_SINK: ROLLUP / CUBE / GROUPING SETS, 2..8 sub-sinks).
    uint8_t post_agg_topk = 0u;
    uint8_t num_sub_sinks = 0u;
    uint8_t _pad4[2] = {0u, 0u};
    StageMultiSubSinkSpec sub_sinks[kStageMaxMultiSinks] = {};

    bool operator==(const StageSinkSpec &) const = default;
};

struct StageIR {
    StageKind kind = StageKind::EXPR_PROJECT;
    uint32_t target_cap_flags = kStageTargetCapNone;
    uint8_t has_input_filter_bitmask = 0u;
    uint8_t num_string_preds = 0u;
    uint8_t _pad[2] = {0u, 0u};

    std::vector<StageColumnInput> columns;
    StageColLoadTable col_loads;
    StageSipBloomSpec sip_bloom;
    std::vector<StageInListSpec> in_lists;
    std::vector<StageInlineStrPred> inline_str_preds;
    std::vector<StageFilterClause> filters;
    std::vector<StageProbeStep> probes;
    std::vector<StageExprInstr> instrs;
    StageSinkSpec sink;

    bool operator==(const StageIR &) const = default;
};

struct StageLiteralBindings {
    std::vector<uint64_t> words;
    bool has_wide = false;

    void Clear() noexcept {
        words.clear();
        has_wide = false;
    }

    uint16_t AppendU64(uint64_t value) {
        const uint16_t idx = static_cast<uint16_t>(words.size());
        words.push_back(value);
        return idx;
    }

    uint16_t AppendI128(uint64_t lo, uint64_t hi) {
        const uint16_t idx = static_cast<uint16_t>(words.size());
        words.push_back(lo);
        words.push_back(hi);
        has_wide = true;
        return idx;
    }

    bool operator==(const StageLiteralBindings &) const = default;
};

struct StageSignature {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;

    bool operator==(const StageSignature &) const = default;

    std::string FormatHex() const {
        return tenzza::common::runtime_utils::FormatSignatureHex(hi, lo);
    }
};

// Returns register-operand bitmask (bit 0 = src0, bit 1 = src1, bit 2 = src2).
uint8_t StageInstrRegOperandMask(uint8_t opcode, uint8_t src1_reg, uint8_t aux_u8) noexcept;

// Returns true if an instruction may raise a runtime error (checked overflow, cast, div, decimal).
bool StageInstrMayThrow(const StageExprInstr &ins) noexcept;

// Returns true if an integer IN-list fits within a <=64-value contiguous bitset span.
bool CanUseInListBitset(int32_t dtype, const std::vector<uint64_t> &values) noexcept;

// Fail-closed validation of complexity budgets, SSA def-use ordering, probes, filters, and sinks.
bool ValidateStageIR(const StageIR &ir, std::string &error_out);

// Computes the canonical 128-bit FNV-1a StageSignature of an already-canonical StageIR.
StageSignature ComputeStageIRSignature(const StageIR &canonical_ir) noexcept;

// Deduplicates ColLoadTable, extracts scalar & IN-list literals into bindings_out,
// canonicalizes SSA registers & narrow-int compute width, preserves may_throw filter barriers,
// and computes the literal-free 128-bit FNV-1a StageSignature.
bool CanonicalizeStageIR(const StageIR &raw,
                         StageIR &canonical_out,
                         StageLiteralBindings &bindings_out,
                         StageSignature &sig_out,
                         std::string &error_out);

// Overload accepting optional pre-bound raw literals for re-canonicalization.
bool CanonicalizeStageIR(const StageIR &raw,
                         const StageLiteralBindings *raw_literals_in,
                         StageIR &canonical_out,
                         StageLiteralBindings &bindings_out,
                         StageSignature &sig_out,
                         std::string &error_out);

// Lowers a TenzzaExprProgramDesc + TenzzaColumnView array into a raw SSA StageIR
// with extracted raw_literals_out ready for CanonicalizeStageIR().
bool LowerExprProgramToStageIR(const TenzzaExprProgramDesc &program,
                               const TenzzaColumnView *inputs,
                               uint32_t count,
                               int32_t output_dtype,
                               StageIR &raw_out,
                               StageLiteralBindings &raw_literals_out,
                               std::string &error_out);

} // namespace tenzza::jit
