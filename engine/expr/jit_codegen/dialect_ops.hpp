// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 backend dialect abstraction for modular StageIR JIT codegen.
// Designed so both CUDA/ROCm HIP (CudaHipDialect) and Apple Metal (MetalDialect)
// plug cleanly behind one hardware-agnostic interface.
// Zero CUDA/HIP/Metal runtime headers.
#pragma once

#include "tenzza_types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {

enum class DialectKind : uint8_t {
    CUDA_HIP = 0u,
    METAL = 1u
};

// Fine-grained encoding configuration for FIXED_COMP_REF compressed-column readers.
struct StageCompEmitConfig {
    uint32_t num_comp = 0u;        // Total FIXED_COMP_REF inputs in StageColLoadTable
    uint32_t smem_comp = 0u;       // Min(num_comp, 12u) cached in block shared memory
    uint32_t num_dfor = 0u;        // Optional SMEM DELTA_FOR slots (<= 4u)
    uint32_t dfor_mask = 0u;       // Bitmask over 0..smem_comp-1 for SMEM DELTA_FOR
    bool need_const = true;        // TENZZA_FIXED_SEG_CONST_VAL / CONST_ALL_NULL
    bool need_rle = true;          // TENZZA_FIXED_SEG_RLE (with bracketed prefix cache)
    bool need_bp = true;           // TENZZA_FIXED_SEG_BITPACKING (CONST/CONST_DELTA/FOR/DELTA_FOR)
    bool need_dfor_slow = true;    // Direct DELTA_FOR fallback decoder (including col >= 12)
    bool need_byte_split = true;   // Transposed BYTE_SPLIT segment decoder (FOR + zigzag-delta)
    bool need_uncomp = true;       // TENZZA_FIXED_SEG_UNCOMPRESSED
    bool need_null = true;         // Per-segment validity bitmask checks
    bool emit_const_tile = false;  // Uniform tile fast-path when all segments are const/single-run
};

// Gated device runtime prelude flags so simple kernels compile with minimal source size.
struct StagePreludeFlags {
    bool wide = false;               // 128-bit integer load/store/conversion helpers
    bool cell = true;                // Cell<T>, good(), missing<T>(), depend(), predicate()
    bool float_bits = false;         // Bit-exact float/double conversion & -0.0 canonicalization
    bool compare = false;            // Total-order scalar compare (NaN == NaN, NaN > +Inf)
    bool canonical_nan = false;      // Quiet-NaN canonicalization preserving signed zero
    bool limits = false;             // Exact per-width upper<T>() / lower<T>()
    bool magnitude = false;          // Overflow-safe abs magnitude(Int) -> Word
    bool power10 = false;            // Integer power10(n)
    bool bit_valid = false;          // LSB-first 64-bit bitmask validity reader
    bool byte_valid = false;         // Byte-per-row validity reader
    bool int_arith = false;          // Checked exact-width integer arithmetic & div/mod
    bool casts = false;              // Checked/try scalar CAST / TRY_CAST
    bool logical_casts = false;      // Logical decimal/temporal CAST / TRY_CAST
    bool rounding = false;           // SQL ROUND for float/double/int
    bool decimal = false;            // 128-bit checked DECIMAL(38,s) & INT128 div/mod/quantize
    bool calendar = false;           // Civil calendar, MAKE_DATE, EXTRACT, DATE_TRUNC, ADD_MONTHS
    bool order_key_f32 = false;      // Total-order f32 key (-0.0 == +0.0, NaN > +Inf)
    bool order_key_f64 = false;      // Total-order f64 key (-0.0 == +0.0, NaN > +Inf)
    bool hash64 = false;             // SplitMix64 & CombineHash64
    bool sip_bloom = false;          // 512-bit cache-line blocked Bloom test
    bool atomic_u64 = false;         // atomicAddU64, atomicCasU64, atomicOrU64
    bool atomic_f64 = false;         // atomicAddF64
    bool atomic_minmax = false;      // atomicMinU64, atomicMaxU64
    bool atomic_i192 = false;        // 192-bit checked SUM accumulator atomic
    bool atomic_acqrel = false;      // Wait-free acquire/release loads & stores (0 __threadfence)
    bool short_str128 = false;       // 15-byte inline ShortStrKey128 flat VARCHAR key codec
    bool warp_match = false;         // Portable __match_any_sync / wave64 warp-dedup helpers
    bool block_chunk = false;        // Tile-aligned contiguous per-block row partitioning
    bool pack_bits_256 = false;      // Portable wave32/wave64 256-row bitmask packer
    bool in_bitset = false;          // InBitset64 O(1) register bitset + wide-span fallback
    bool fast_div = false;           // Granlund-Montgomery constant 64b integer div/mod
    bool fast_div128 = false;        // Granlund-Montgomery constant 128b integer & decimal div/mod
    bool lane_refill = false;        // Portable wave32/wave64 SMEM active-lane compaction
    bool project_out_struct = false; // ProjectOutArg output descriptor struct
    bool inline_str_pred_struct = false; // StageInlineStrPredDev ABI struct
    bool inline_dict_str_pred = false; // DictBitmapPredBrick device helper
    bool inline_flat_str_pred = false; // FlatShortStrPredBrick device helper
    bool comp_cache = false;         // FIXED_COMP_REF SMEM segment cache & decoders
    StageCompEmitConfig comp_cfg{};
};

// Abstract backend dialect interface implemented by CudaHipDialect (and future MetalDialect).
class DialectOps {
public:
    virtual ~DialectOps() = default;

    virtual DialectKind Kind() const noexcept = 0;

    // Scalar and 128-bit device type names (empty string if unsupported).
    virtual std::string ScalarTypeName(int32_t dtype) const = 0;
    virtual std::string WideTypeName() const = 0;

    // Address-space and shared-memory declaration helpers.
    virtual std::string GlobalPtr(const std::string &type,
                                  bool is_const = false,
                                  bool restrict_qual = true) const = 0;
    virtual std::string ConstPtr(const std::string &type,
                                 bool restrict_qual = true) const = 0;
    virtual std::string SharedDecl(const std::string &type,
                                   const std::string &name,
                                   const std::string &array_suffix = {}) const = 0;

    // Kernel attributes, entry header, and thread/block coordinates.
    virtual std::string KernelAttr(uint32_t block_threads,
                                   uint32_t min_blocks = 2u) const = 0;
    virtual std::string KernelEntryHeader(const std::string &entry_name,
                                          uint32_t block_threads,
                                          uint32_t min_blocks,
                                          const std::vector<std::string> &params) const = 0;
    virtual std::string ThreadIdxX() const = 0;
    virtual std::string BlockIdxX() const = 0;
    virtual std::string BlockDimX() const = 0;
    virtual std::string GridDimX() const = 0;

    // Uniform block barrier, portable warp/wave ballot, and atomic helpers.
    virtual std::string BlockBarrier() const = 0;
    virtual void EmitWaveBallot64(const std::string &pred_expr,
                                  const std::string &dst_word_var,
                                  const std::string &s_wmask_expr,
                                  const std::string &tid_expr,
                                  const std::string &indent,
                                  std::string &out) const = 0;
    virtual void EmitFilterSubTileZeroSkip(const std::string &u_expr,
                                           const std::string &sw0_expr,
                                           const std::string &swe_expr,
                                           const std::string &tid_expr,
                                           const std::string &indent,
                                           std::string &out) const = 0;
    virtual void EmitFilterSubTileBallot(const std::string &pred_expr,
                                         const std::string &u_expr,
                                         const std::string &sub_row_expr,
                                         const std::string &tid_expr,
                                         const std::string &indent,
                                         std::string &out) const = 0;
    virtual void EmitFilterTileFlushWmask(const std::string &w0_expr,
                                          const std::string &we_expr,
                                          const std::string &tid_expr,
                                          const std::string &indent,
                                          std::string &out) const = 0;
    virtual std::string AtomicAddU64(const std::string &ptr_expr,
                                     const std::string &val_expr) const = 0;
    virtual std::string AtomicOrU32(const std::string &ptr_expr,
                                    const std::string &val_expr) const = 0;
    virtual std::string AtomicAddF64(const std::string &ptr_expr,
                                     const std::string &val_expr) const = 0;

    // Bit-exact float/double conversion & canonicalization expressions.
    virtual std::string BitsToFloatExpr(const std::string &bits_expr) const = 0;
    virtual std::string BitsToDoubleExpr(const std::string &bits_expr) const = 0;
    virtual std::string CanonicalizeNegZeroExpr(int32_t dtype,
                                                const std::string &val_expr) const = 0;
    virtual std::string CanonicalizeNaNExpr(int32_t dtype,
                                            const std::string &val_expr) const = 0;

    // Emits minimal, self-contained device runtime prelude and closing epilogue.
    virtual void EmitPrelude(const StagePreludeFlags &flags, std::string &out) const = 0;
    virtual void EmitEpilogue(std::string &out) const = 0;
};

} // namespace tenzza::jit
