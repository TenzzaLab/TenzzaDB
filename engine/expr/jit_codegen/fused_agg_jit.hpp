// SPDX-License-Identifier: Apache-2.0
// Whole-stage E5 JIT fused scan + compressed-read + filter + multi-expr + A0/A4 aggregation.
// Pure host-safe C++20 header (zero vendor GPU runtime headers).
#pragma once

#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tenzza::jit {

class CompiledJitModule;

// Attempts whole-stage E5 JIT execution for fused scan + compressed read + filter +
// multi-expr + ungrouped (A0) or low/medium-cardinality grouped (A4) aggregation.
// - Sets *out_handled = false and returns TENZZA_AGG_OK if ineligible, disabled, or unsupported
//   (caller falls through cleanly to TinyAlu/E3/A4 interpreter).
// - Sets *out_handled = true and populates *result_inout on success.
// - Sets *out_handled = true and returns TENZZA_AGG_ERR_OVERFLOW (or error status) on checked
//   arithmetic overflow or hard runtime failure.
TenzzaAggStatus TryRunE5FusedAgg(
    const TenzzaTableDesc *input_table,
    const TenzzaAggPlanDesc *plan,
    const TenzzaAggFusedExprInput *fused_expr_or_null,
    TenzzaAggResultDesc *result_inout,
    int32_t device_id,
    bool *out_handled);

// Clears the process-lifetime E5 fused-agg JIT module cache (diagnostics/tests).
void ClearFusedAggJitCache();

// Attempts E5 JIT direct-to-bitmask filter evaluation over FLAT and/or FIXED_COMP_REF cols.
// Writes 64-bit packed predicate bitmask into dst_bits (1 bit per row, tail bits 0).
// Optional in_filter_bits_or_null (if non-null, ANDs predicate with it and skips all-zero words).
// Sets *out_handled=true on completion (or error), *out_handled=false to fall through cleanly.
TenzzaExprStatus TryRunE5BitmaskFilter(
    const TenzzaExprProgramDesc *prog,
    const TenzzaColumnView *cols,
    uint32_t num_cols,
    uint64_t row_count,
    const uint64_t *in_filter_bits_or_null,
    uint64_t *dst_bits,
    int32_t device_id,
    uint64_t *out_popcount_or_null,
    bool *out_handled);

// ---------------------------------------------------------------------------
// Internal Host/Device ABI & Structural IR (shared by fused_agg_jit.cpp & fused_agg_api.hip)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kFusedMaxCols = 32u;
inline constexpr uint32_t kFusedMaxCompCols = 12u;
inline constexpr uint32_t kFusedMaxDeltaForSlots = 4u;
inline constexpr uint32_t kFusedMaxGroupedAggs = 8u;
inline constexpr uint32_t kFusedMaxUngroupedAggs = TENZZA_AGG_MAX_AGGS;
inline constexpr uint32_t kFusedMaxGroupedKeys = 2u;
inline constexpr uint32_t kFusedMaxExprRegs = 64u;
inline constexpr uint32_t kFusedBlockThreads = 256u;

enum class FusedAggMode : uint8_t {
    UngroupedA0 = 0,
    GroupedB1SmemRep = 1,
    GroupedB2SmemBlock = 2,
    GroupedB3Coalesced = 3,
    BitmaskFilterF0 = 4
};

inline constexpr uint8_t kFusedCompEncConst  = 1u << 0u;
inline constexpr uint8_t kFusedCompEncRle    = 1u << 1u;
inline constexpr uint8_t kFusedCompEncBp     = 1u << 2u;
inline constexpr uint8_t kFusedCompEncUncomp = 1u << 3u;
inline constexpr uint8_t kFusedCompEncAll    = 0x0Fu;

enum class FusedColStorageKind : uint8_t {
    FlatBitmask = 0,
    FlatByteValid = 1,
    CompressedFixed = 2
};

// Runtime device argument structs (exact layout mirrored in emitted JIT CUDA/HIP source).
struct FusedFlatColArg {
    const void *data;
    const void *valid; // uint64_t* for FlatBitmask, uint8_t* for FlatByteValid, else nullptr
};

struct FusedCompColArg {
    const void *d_segs; // const tenzza::storage::internal::FixedCompSegDesc*
    const uint8_t *d_payload;
    const uint64_t *d_valid;
    const uint32_t *d_rle_prefix;
    uint32_t num_segs;
    uint32_t _pad;
};

struct FusedKernelCols {
    FusedFlatColArg flat[kFusedMaxCols];
    FusedCompColArg comp[kFusedMaxCompCols];
    const uint64_t *agg_filter[kFusedMaxUngroupedAggs];
};

// Per-block partial aggregate state for Mode A0 (32 bytes, 8B aligned).
struct FusedA0Partial {
    uint64_t u0; // count, or i128.lo, or f64 bits, or min/max total-order key
    uint64_t u1; // i128.hi
    uint64_t u2; // i128.ext (differs from sign(hi) on signed 128-bit overflow)
    uint64_t u3; // non-null count (0 => SQL NULL for SUM/AVG/MIN/MAX)
};

// Per-aggregate global hash-table SoA pointers for Mode B1/B2/B3.
struct FusedAggSoaSlotPtrs {
    uint64_t *u64_a; // count, or i128.lo, or min/max total-order key
    uint64_t *u64_b; // i128.hi, or f64/min/max count
    uint64_t *u64_c; // i128.ext
    uint64_t *u64_d; // i128 non-null count
    double *f64_a;   // f64 sum / avg numerator
};

struct FusedAggSoaDev {
    FusedAggSoaSlotPtrs ptrs[kFusedMaxGroupedAggs];
};

// Purely structural column descriptor (zero pointers, zero table/row hashes).
struct FusedColDesc {
    FusedColStorageKind storage_kind = FusedColStorageKind::FlatBitmask;
    uint8_t dtype = TENZZA_DTYPE_I64;
    uint8_t has_nulls = 0u;
    uint8_t fixed_width = 0u;    // 0 = native dtype width, else narrowed signed width (1/2/4/8)
    uint8_t has_delta_for = 0u;  // 1 iff compressed col contains DELTA_FOR segments
    uint8_t comp_slot = 0xFFu;   // 0..kFusedMaxCompCols-1 if CompressedFixed
    uint8_t comp_enc_mask = 0u;  // bitmask of kFusedCompEnc* (0 = all encodings)
    uint8_t is_filter_col = 0u;  // 1 iff referenced by filter_expr
    uint8_t is_payload_col = 0u; // 1 iff referenced by key or aggregate
};

// Purely structural expression instruction (literal values extracted into FusedAggLiteralPack).
struct FusedExprInstrIR {
    uint8_t opcode = 0u;
    uint8_t dst_reg = 0u;
    uint8_t src0_reg = 0u;
    uint8_t src1_reg = 0u;
    uint8_t src2_reg = 0u;
    uint8_t result_type = 0u;
    uint8_t flags = 0u;
    uint8_t aux_u8 = 0u;
    uint16_t const_slot = 0xFFFFu;
    uint8_t unified_col_idx = 0xFFu;
    uint8_t _pad = 0u;
    int64_t meta_i64 = 0LL;   // structural metadata only (e.g., decimal shift/width)
    uint64_t meta_u64 = 0ULL; // structural metadata only (e.g., logical cast spec / decimal scales)
};

struct FusedExprIR {
    bool active = false;
    uint8_t output_reg = 0u;
    uint8_t output_dtype = 0u;
    uint8_t _pad = 0u;
    std::vector<FusedExprInstrIR> instructions;
};

struct FusedAggKeyIR {
    uint8_t is_expr = 0u;
    uint8_t dtype = 0u;
    uint8_t nullable = 0u;
    uint8_t unified_col_idx = 0xFFu;
    FusedExprIR expr;
};

struct FusedAggItemIR {
    uint8_t agg_op = 0u;
    uint8_t input_dtype = 0u;
    uint8_t is_int_avg = 0u;
    uint8_t is_expr = 0u;
    uint8_t has_agg_filter = 0u;
    uint8_t input_nullable = 0u;
    uint8_t unified_col_idx = 0xFFu;
    uint8_t smem_mode = 0u; // 0=full, 1=narrow64+cnt, 2=narrow64_share_cstar, 3=f64_share_cstar
    uint16_t smem_word_off = 0u;
    uint16_t _pad = 0u;
    FusedExprIR expr;
};

// Literal-free structural IR: two queries differing only in literal constants hash identically.
struct FusedAggStructuralIR {
    uint64_t sig_lo = 0ULL;
    uint64_t sig_hi = 0ULL;
    FusedAggMode mode = FusedAggMode::UngroupedA0;
    uint8_t has_global_filter_bits = 0u;
    uint8_t has_filter_prog = 0u;
    uint8_t num_keys = 0u;
    uint8_t key_is_128 = 0u;
    uint8_t key_has_nulls = 0u;
    uint8_t num_aggs = 0u;
    uint8_t num_cols = 0u;
    uint8_t num_comp_cols = 0u;
    uint8_t num_dfor_slots = 0u;
    uint8_t smem_reps = 0u;
    int8_t first_unfiltered_cstar = -1;
    uint16_t smem_cap = 0u;
    uint16_t smem_wps = 0u;
    uint16_t num_const_slots = 0u;
    std::vector<FusedColDesc> cols;
    FusedExprIR filter_expr;
    FusedAggKeyIR keys[kFusedMaxGroupedKeys];
    FusedAggItemIR aggs[kFusedMaxUngroupedAggs];
};

struct FusedAggLiteralPack {
    std::vector<uint64_t> words;
};

// Host-side column min/max bounds (optional, used strictly for Mode B NDV submode routing).
struct FusedColBounds {
    bool has_bounds = false;
    int64_t min_val = 0LL;
    int64_t max_val = 0LL;
};

// Host codegen / cache helpers implemented in fused_agg_jit.cpp.
bool IsFusedAggJitDisabledByEnv();
uint64_t FusedAggMinRowsThreshold();

using FusedColResolveFn = bool (*)(void *ctx, uint32_t orig_col_idx, uint8_t want_dtype,
                                   uint8_t &unified_col_out);

bool LowerExprToFusedIR(const TenzzaExprProgramDesc &prog, uint32_t num_input_cols,
                        bool is_filter_stage, FusedColResolveFn resolve_fn, void *resolve_ctx,
                        FusedAggLiteralPack &literals, FusedExprIR &expr_out);

uint64_t EstimateExprStaticDomainBound(const FusedExprIR &expr,
                                       const std::vector<FusedColDesc> &cols,
                                       const std::vector<FusedColBounds> &bounds);

bool PlanFusedGroupedLayout(FusedAggStructuralIR &ir, uint64_t est_ndv);

void FinalizeFusedAggIRSignature(FusedAggStructuralIR &ir);

bool EmitFusedAggKernelSource(const FusedAggStructuralIR &ir, std::string &source_out,
                              std::string &entry_out, std::string &error_out);

std::shared_ptr<CompiledJitModule> AcquireFusedAggModuleSync(const FusedAggStructuralIR &ir,
                                                             int device,
                                                             const std::string &arch);

} // namespace tenzza::jit
