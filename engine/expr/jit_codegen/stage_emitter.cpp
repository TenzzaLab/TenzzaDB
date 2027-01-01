// SPDX-License-Identifier: Apache-2.0
// Structured kernel assembler for StageIR (EXPR_PROJECT, FILTER_BITMASK, and pluggable
// StageSinkEmitterFn sinks for Slice J3). Guarantees 100% block-uniform barriers and
// portable wave32/wave64 bitmask packing.

#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/metal_dialect.hpp"
#include "expr/jit_codegen/stage_bricks_probe.hpp"
#include "expr/jit_codegen/stage_bricks_string_pred.hpp"
#include "expr/jit_codegen/stage_bricks_topk_scatter_sink.hpp"

#include <string>
#include <vector>

namespace tenzza::jit {
namespace {

using std::string;
using std::to_string;

uint32_t ComputeMinBlocks(const StageIR &ir, uint32_t num_comp) noexcept {
    bool has_wide = false;
    for (const auto &e : ir.col_loads.entries) if (e.dtype == TENZZA_DTYPE_I128) { has_wide = true; break; }
    return (ir.col_loads.Size() > 8u || num_comp > 4u || has_wide) ? 2u : 4u;
}

bool HasExplicitSipClause(const StageIR &ir) noexcept {
    for (const auto &f : ir.filters) if (static_cast<StageFilterKind>(f.kind) == StageFilterKind::SIP_BLOOM) return true;
    return false;
}

void EmitTypedValueStore(const DialectOps &dialect, int32_t dtype, const string &out_idx,
                         const string &row_expr, const string &val_expr, const string &indent, string &out) {
    if (dtype == TENZZA_DTYPE_I128) {
        out += indent + "storeWideRaw(d_outs[" + out_idx + "u].data, " + row_expr + ", " + val_expr + ");\n";
    } else {
        const string type = dialect.ScalarTypeName(dtype);
        const string ptr_t = (dialect.Kind() == DialectKind::METAL) ? ("device " + type + "*") : (type + "*");
        out += indent + "static_cast<" + ptr_t + ">(d_outs[" + out_idx + "u].data)[" + row_expr + "] = " + val_expr + ";\n";
    }
}

void EmitTypedZeroStore(const DialectOps &dialect, int32_t dtype, const string &out_idx,
                        const string &row_expr, const string &indent, string &out) {
    const string zero = (dtype == TENZZA_DTYPE_I128) ? "Wide(0)" : ("static_cast<" + dialect.ScalarTypeName(dtype) + ">(0)");
    EmitTypedValueStore(dialect, dtype, out_idx, row_expr, zero, indent, out);
}

void EmitAbortTileCheck(const DialectOps &dialect, string &tile_setup) {
    const bool is_metal = (dialect.Kind() == DialectKind::METAL);
    auto vload = [&](const char *p) { return is_metal ? (string("volatileLoadU32(") + p + ")") : (string("*reinterpret_cast<const volatile uint32_t*>(") + p + ")"); };
    tile_setup += "        if ((tile_iter & 15u) == 0u) {\n            " + dialect.BlockBarrier() +
                  "\n            if (tid == 0u) {\n                uint32_t ab = (d_abort_flag && " + vload("d_abort_flag") +
                  ") ? 1u : 0u;\n                if (d_flags) ab |= " + vload("&d_flags[0]") + " | " + vload("&d_flags[1]") +
                  ";\n                if (ab != 0u) s_stop = 1u;\n            }\n            " + dialect.BlockBarrier() +
                  "\n            if (s_stop != 0u) { local_aborted = true; break; }\n        }\n";
}

} // namespace

StageEmitter::StageEmitter(const DialectOps &dialect) : dialect_(dialect) {
    if (dialect_.Kind() == DialectKind::CUDA_HIP) {
        RegisterAllStageSinkEmitters(*this);
    } else if (dynamic_cast<const MetalDialect *>(&dialect_) != nullptr) {
        RegisterMetalStageSinkEmitters(*this);
    }
}

void StageEmitter::RegisterSinkEmitter(StageKind kind, StageSinkEmitterFn fn) {
    const std::size_t idx = static_cast<std::size_t>(kind);
    if (idx < sink_emitters_.size()) {
        sink_emitters_[idx] = std::move(fn);
    }
}

bool StageEmitter::EmitExprProject(BrickEmitContext &ctx,
                                   uint32_t block_threads,
                                   const std::string &entry_name,
                                   std::string &kernel_body_out,
                                   uint32_t &approx_smem_bytes_out,
                                   std::string &error_out) const {
    const StageIR &ir = ctx.ir;
    const auto &sink = ir.sink;
    if (sink.num_project_cols == 0u || sink.num_project_cols > kStageMaxProjectCols) {
        error_out = "StageEmitter: EXPR_PROJECT num_project_cols out of range";
        return false;
    }

    ctx.flags.project_out_struct = true;
    ctx.flags.block_chunk = true;
    ctx.flags.pack_bits_256 = true;
    if (ir.has_input_filter_bitmask != 0u) ctx.flags.bit_valid = true;
    if (sink.dual_scalar_sum != 0u) {
        ctx.flags.atomic_f64 = true;
        if (sink.project_dtypes[0] == TENZZA_DTYPE_I128) ctx.flags.wide = true;
    }
    for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
        if (sink.project_dtypes[p] == TENZZA_DTYPE_I128) ctx.flags.wide = true;
    }

    uint32_t smem_bytes = 0u;
    string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &smem_bytes)) {
        error_out = ctx.error;
        return false;
    }

    // Structured declarations
    auto &sec = ctx.sections;
    const bool has_comp_smem = ctx.use_comp_cache;
    const bool dual_sum = (sink.dual_scalar_sum != 0u);
    if (has_comp_smem && dual_sum) {
        sec.decls += "    union SharedArena { CompCache comp; double dsum[256]; };\n";
        sec.decls += "    " + dialect_.SharedDecl("SharedArena", "s_arena") + "\n";
        const string tq = (dialect_.Kind() == DialectKind::METAL) ? "threadgroup " : "";
        sec.decls += "    " + tq + "CompCache& s_comp = s_arena.comp;\n";
        sec.decls += "    " + tq + "double* s_dsum = s_arena.dsum;\n";
        const uint32_t comp_b = EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg);
        smem_bytes += (comp_b > 2048u) ? comp_b : 2048u;
    } else if (has_comp_smem) {
        sec.decls += "    " + dialect_.SharedDecl("CompCache", "s_comp") + "\n";
        smem_bytes += EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg);
    } else if (dual_sum) {
        sec.decls += "    " + dialect_.SharedDecl("double", "s_dsum", "[256]") + "\n";
        smem_bytes += 2048u;
    }
    sec.decls += "    " + dialect_.SharedDecl("uint32_t", "s_wmask", "[2][8]") + "\n    " +
                 dialect_.SharedDecl("uint32_t", "s_stop") + "\n" + in_decls;
    smem_bytes += 68u;

    sec.block_setup += "    const uint32_t tid = " + dialect_.ThreadIdxX() + ";\n" +
                       string(has_comp_smem ? "    initCompCache(s_comp);\n" : "") +
                       "    if (tid == 0u) s_stop = 0u;\n" + in_setup + "    " + dialect_.BlockBarrier() + "\n" +
                       in_reg_loads + "    bool local_ovf = false, local_fb = false, local_any_null = false, local_aborted = false;\n" +
                       string(dual_sum ? "    double local_dsum = 0.0;\n" : "") +
                       "    Word row_begin = 0ULL, row_end = 0ULL;\n    computeBlockChunk(num_rows, 256ULL, row_begin, row_end);\n" +
                       string(has_comp_smem ? "    Word cached_fast_end = 0ULL;\n" : "") + "    uint32_t pack_phase = 0u;\n";

    const bool is_metal = (dialect_.Kind() == DialectKind::METAL);
    EmitAbortTileCheck(dialect_, sec.tile_setup);
    if (ir.has_input_filter_bitmask != 0u || has_comp_smem)
        sec.tile_setup += "        const Word block_end = (block_row + 256ULL < row_end) ? (block_row + 256ULL) : row_end;\n";
    if (ir.has_input_filter_bitmask != 0u) {
        sec.tile_setup += "        {\n            const Word w0 = block_row >> 6u, we = (block_end + 63ULL) >> 6u;\n"
                          "            Word any_b = 0ULL;\n            #pragma unroll 1\n            for (Word w = w0; w < we; ++w) any_b |= d_in_filter[w];\n"
                          "            if (any_b == 0ULL) {\n                const Word r_skip = block_row + tid;\n";
        for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
            const string ps = to_string(p);
            const bool is_bool = (sink.project_dtypes[p] == TENZZA_DTYPE_BOOL);
            sec.tile_setup += "                if (r_skip < block_end) {\n";
            EmitTypedZeroStore(dialect_, sink.project_dtypes[p], ps, "r_skip", "                    ", sec.tile_setup);
            sec.tile_setup += "                    if (d_outs[" + ps + "u].valid_u8) d_outs[" + ps + "u].valid_u8[r_skip] = Byte(" + (is_bool ? "1" : "0") + ");\n                }\n"
                              "                if (d_outs[" + ps + "u].valid_bits && tid < uint32_t(we - w0)) {\n" +
                              (is_bool ? ("                    const Word wi = w0 + tid, rem = num_rows - (wi << 6u);\n                    d_outs[" + ps + "u].valid_bits[wi] = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);\n")
                                       : ("                    d_outs[" + ps + "u].valid_bits[w0 + tid] = 0ULL;\n")) +
                              "                }\n" + (is_bool ? "" : "                if (r_skip < block_end) local_any_null = true;\n");
        }
        sec.tile_setup += "                continue;\n            }\n        }\n";
    }
    if (has_comp_smem) sec.tile_setup += "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp);\n";

    // Structured per-row body inside flat do { ... } while (false); scope (zero inner barriers!)
    ctx.row_var = "r";
    ctx.in_row_do_loop = true;
    sec.row_body += "        const Word r = block_row + tid;\n";
    sec.row_body += "        bool active = (r < row_end) && !local_aborted;\n";
    for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
        sec.row_body += "        int out" + to_string(p) + "_valid = 0;\n";
    }
    sec.row_body += "        do {\n";
    sec.row_body += "            if (!active) break;\n";
    if (!ProbeBrick::EmitFiltersAndProbes(ctx, ir.has_input_filter_bitmask != 0u, false, "active", "            ", sec.row_body, error_out,
            [&](BrickEmitContext &bctx, const string &, const string &ind, string &rb, string &err) -> bool {
        for (uint8_t p = 0u; p < sink.num_project_cols; ++p)
            if (!ComputeBrick::EmitExprCone(bctx, sink.project_regs[p], ind, rb)) { err = bctx.error; return false; }
        for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
            const uint8_t pr = sink.project_regs[p];
            if (bctx.reg_can_fail[pr]) rb += ind + "if (r" + to_string(pr) + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
        }
        for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
            const string ps = to_string(p), rname = "r" + to_string(sink.project_regs[p]);
            const uint8_t pr = sink.project_regs[p];
            const int32_t pdt = sink.project_dtypes[p];
            if (bctx.reg_non_null[pr]) {
                EmitTypedValueStore(dialect_, pdt, ps, "r", rname + ".value", ind, rb);
                rb += ind + "out" + ps + "_valid = 1;\n";
            } else {
                const string zero_v = (pdt == TENZZA_DTYPE_I128) ? "Wide(0)" : ("static_cast<" + dialect_.ScalarTypeName(pdt) + ">(0)");
                EmitTypedValueStore(dialect_, pdt, ps, "r", "(" + rname + ".valid ? " + rname + ".value : " + zero_v + ")", ind, rb);
                rb += ind + "out" + ps + "_valid = " + rname + ".valid ? 1 : 0;\n" + ind + "if (!" + rname + ".valid) local_any_null = true;\n";
            }
        }
        if (dual_sum) {
            const string r0 = "r" + to_string(sink.project_regs[0]);
            const string dval = (sink.project_dtypes[0] == TENZZA_DTYPE_I128) ? ("wideToDouble(" + r0 + ".value)") : ("double(" + r0 + ".value)");
            rb += ind + "if (" + r0 + ".valid) local_dsum += " + dval + ";\n";
        }
        return true;
    })) return false;
    sec.row_body += "        } while (false);\n";
    ctx.in_row_do_loop = false;

    // Inactive / aborted rows within [block_row, row_end)
    sec.row_body += "        if (r < row_end && !active) {\n";
    for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
        const string ps = to_string(p);
        EmitTypedZeroStore(dialect_, sink.project_dtypes[p], ps, "r", "            ", sec.row_body);
        if (sink.project_dtypes[p] == TENZZA_DTYPE_BOOL) {
            sec.row_body += "            if (!local_aborted) { out" + ps + "_valid = 1; } else { out" + ps + "_valid = 0; local_any_null = true; }\n";
        } else {
            sec.row_body += "            out" + ps + "_valid = 0; local_any_null = true;\n";
        }
    }
    sec.row_body += "        }\n";
    sec.row_body += "        if (r < row_end) {\n";
    for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
        const string ps = to_string(p);
        sec.row_body += "            if (d_outs[" + ps + "u].valid_u8) d_outs[" + ps + "u].valid_u8[r] = Byte(out" + ps + "_valid);\n";
    }
    sec.row_body += "        }\n";
    // Block-uniform wave-ballot packing for every output column's optional valid_bits.
    for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
        const string ps = to_string(p);
        sec.row_body += "        if (d_outs[" + ps + "u].valid_bits) {\n";
        sec.row_body += "            packBlockBits256(s_wmask[pack_phase & 1u], out" + ps +
                        "_valid, block_row, num_rows, d_outs[" + ps + "u].valid_bits);\n";
        sec.row_body += "            ++pack_phase;\n";
        sec.row_body += "        }\n";
    }

    sec.block_finalize += "    if (d_flags) {\n        if (local_ovf) " + dialect_.AtomicOrU32("&d_flags[0]", "1u") +
                          ";\n        if (local_fb) " + dialect_.AtomicOrU32("&d_flags[1]", "1u") +
                          ";\n        if (local_any_null) " + dialect_.AtomicOrU32("&d_flags[2]", "1u") + ";\n    }\n";
    if (dual_sum) {
        sec.block_finalize += "    " + dialect_.BlockBarrier() + "\n    s_dsum[tid] = local_dsum;\n    " + dialect_.BlockBarrier() +
                              "\n    #pragma unroll 1\n    for (uint32_t _s = 128u; _s > 0u; _s >>= 1u) { if (tid < _s) s_dsum[tid] += s_dsum[tid + _s]; " +
                              dialect_.BlockBarrier() + " }\n    if (tid == 0u && d_dual_sum) " + dialect_.AtomicAddF64("d_dual_sum", "s_dsum[0]") + ";\n";
    }

    std::vector<string> params = {
        dialect_.ConstPtr("StageKernelCols") + " d_cols", dialect_.ConstPtr("Word") + " d_consts",
        (is_metal ? dialect_.GlobalPtr("Word", true) : dialect_.ConstPtr("Word")) + " d_in_filter", "Word num_rows",
        dialect_.ConstPtr("ProjectOutArg") + " d_outs", dialect_.GlobalPtr(is_metal ? "Word" : "double") + " d_dual_sum",
        dialect_.GlobalPtr("uint32_t") + " d_flags",
        (is_metal ? dialect_.GlobalPtr("uint32_t", true) : dialect_.ConstPtr("uint32_t")) + " d_abort_flag",
        (is_metal ? dialect_.GlobalPtr("Byte", true) : dialect_.ConstPtr("Byte")) + " d_string_preds"
    };
    ProbeBrick::AppendKernelParamIfNeeded(ctx, params);
    AppendInlineStrPredParamIfNeeded(ctx, params);
    string probe_helpers;
    ProbeBrick::EmitHelpersIfNeeded(ctx, probe_helpers);
    kernel_body_out = probe_helpers + dialect_.KernelEntryHeader(entry_name, block_threads, ComputeMinBlocks(ir, ctx.num_comp_cols), params);
    if (ir.col_loads.Size() == 0u) kernel_body_out += "    (void)d_cols;\n";
    if (ir.has_input_filter_bitmask == 0u) kernel_body_out += "    (void)d_in_filter;\n";
    if (!dual_sum) kernel_body_out += "    (void)d_dual_sum;\n";
    if (ir.num_string_preds == 0u) kernel_body_out += "    (void)d_string_preds;\n";
    if (!ir.inline_str_preds.empty()) kernel_body_out += "    (void)d_inline_spreds;\n";
    kernel_body_out += sec.decls + sec.block_setup + "    uint32_t tile_iter = 0u;\n"
                       "    for (Word block_row = row_begin; block_row < row_end; block_row += 256ULL, ++tile_iter) {\n" +
                       sec.tile_setup + sec.row_body + "    }\n" + sec.block_finalize + "}\n";
    approx_smem_bytes_out = smem_bytes;
    return true;
}

bool StageEmitter::EmitFilterBitmask(BrickEmitContext &ctx,
                                     uint32_t block_threads,
                                     const std::string &entry_name,
                                     std::string &kernel_body_out,
                                     uint32_t &approx_smem_bytes_out,
                                     std::string &error_out) const {
    const StageIR &ir = ctx.ir;
    ctx.flags.block_chunk = true;
    ctx.flags.atomic_u64 = true;
    if (ir.has_input_filter_bitmask != 0u) ctx.flags.bit_valid = true;

    const bool has_comp_smem = ctx.use_comp_cache;
    const bool sub_tile_comp_refresh = has_comp_smem && (ctx.flags.comp_cfg.num_dfor > 0u);
    const uint32_t kSubTiles = 4u;
    const uint64_t kTileRows = 1024ULL;
    bool can_const_tile = has_comp_smem && !sub_tile_comp_refresh &&
                          (ctx.num_comp_cols == ctx.smem_comp_cols) &&
                          (ir.num_string_preds == 0u) && ir.inline_str_preds.empty() && ir.probes.empty() && !ir.col_loads.entries.empty();
    for (const auto &e : ir.col_loads.entries) {
        if (e.source_kind != StageSourceKind::FIXED_COMP_REF) { can_const_tile = false; break; }
    }
    if (can_const_tile) ctx.flags.comp_cfg.emit_const_tile = true;

    uint32_t smem_bytes = 0u;
    string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &smem_bytes)) {
        error_out = ctx.error;
        return false;
    }

    auto &sec = ctx.sections;
    if (has_comp_smem) {
        sec.decls += "    union SharedArena { CompCache comp; Word pop[256]; };\n";
        sec.decls += "    " + dialect_.SharedDecl("SharedArena", "s_arena") + "\n";
        const string tq = (dialect_.Kind() == DialectKind::METAL) ? "threadgroup " : "";
        sec.decls += "    " + tq + "CompCache& s_comp = s_arena.comp;\n";
        sec.decls += "    " + tq + "Word* s_pop = s_arena.pop;\n";
        const uint32_t comp_b = EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg);
        smem_bytes += (comp_b > 2048u) ? comp_b : 2048u;
    } else {
        sec.decls += "    " + dialect_.SharedDecl("Word", "s_pop", "[256]") + "\n";
        smem_bytes += 2048u;
    }
    sec.decls += "    " + dialect_.SharedDecl("uint32_t", "s_wmask", "[4][8]") + "\n    " +
                 dialect_.SharedDecl("uint32_t", "s_stop") + "\n" + in_decls;
    smem_bytes += 132u;

    sec.block_setup += "    const uint32_t tid = " + dialect_.ThreadIdxX() + ";\n" +
                       string(has_comp_smem ? "    initCompCache(s_comp);\n" : "") +
                       "    if (tid == 0u) s_stop = 0u;\n" + in_setup + "    " + dialect_.BlockBarrier() + "\n" +
                       in_reg_loads + "    bool local_ovf = false, local_fb = false, local_aborted = false;\n    Word local_pop = 0ULL;\n"
                       "    Word row_begin = 0ULL, row_end = 0ULL;\n    computeBlockChunk(num_rows, " + to_string(kTileRows) + "ULL, row_begin, row_end);\n" +
                       string(has_comp_smem ? "    Word cached_fast_end = 0ULL;\n" : "") +
                       string((has_comp_smem && can_const_tile) ? "    bool cached_all_const = false;\n" : "");

    const bool is_metal = (dialect_.Kind() == DialectKind::METAL);
    EmitAbortTileCheck(dialect_, sec.tile_setup);
    sec.tile_setup += "        const Word block_end = (block_row + " + to_string(kTileRows) + "ULL < row_end) ? (block_row + " + to_string(kTileRows) + "ULL) : row_end;\n"
                      "        const Word w0 = block_row >> 6u, we = (block_end + 63ULL) >> 6u;\n";
    if (ir.has_input_filter_bitmask != 0u) {
        sec.tile_setup += "        {\n            Word any_b = 0ULL;\n            #pragma unroll 1\n            for (Word w = w0; w < we; ++w) {\n"
                          "                const Word rem = block_end - (w << 6u);\n                const Word tm = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);\n"
                          "                any_b |= (d_in_filter[w] & tm);\n            }\n"
                          "            if (any_b == 0ULL) { if (tid < uint32_t(we - w0)) d_dst_bits[w0 + tid] = 0ULL; continue; }\n        }\n";
    }
    if (has_comp_smem && !sub_tile_comp_refresh) {
        if (can_const_tile) {
            sec.tile_setup += "        if (block_end > cached_fast_end) { const Word _cr = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp); cached_all_const = ((_cr & 0x8000000000000000ULL) != 0ULL); cached_fast_end = _cr & 0x7FFFFFFFFFFFFFFFULL; }\n";
            BrickEmitContext cctx(ir, dialect_);
            cctx.flags = ctx.flags; cctx.use_comp_cache = ctx.use_comp_cache; cctx.smem_comp_cols = ctx.smem_comp_cols;
            cctx.in_list_bitset_ready = ctx.in_list_bitset_ready; cctx.ssa_bitset_hoisted = ctx.ssa_bitset_hoisted; cctx.const_div_hoisted = ctx.const_div_hoisted;
            cctx.force_const_tile = true; cctx.in_row_do_loop = true; cctx.row_var = "block_row";
            string cbody;
            if (ir.sip_bloom.enabled != 0u && !HasExplicitSipClause(ir) && !FilterBrick::EmitSipBloom(cctx, "active", "                ", cbody)) { error_out = cctx.error; return false; }
            for (std::size_t fi = 0u; fi < ir.filters.size(); ++fi) if (!FilterBrick::EmitFilterClause(cctx, fi, "active", "                ", cbody)) { error_out = cctx.error; return false; }
            sec.tile_setup += "        if (cached_all_const) {\n            bool active = !local_aborted;\n            do {\n                if (!active) break;\n" + cbody + "            } while (false);\n"
                              "            if (tid < uint32_t(we - w0)) {\n                const Word wi = w0 + tid, rem = block_end - (wi << 6u), tm = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);\n"
                              "                const Word mw = " + string(ir.has_input_filter_bitmask != 0u ? "active ? (d_in_filter[wi] & tm) : 0ULL" : "active ? tm : 0ULL") + ";\n"
                              "                d_dst_bits[wi] = mw; if (mw != 0ULL) local_pop += Word(" + string(dialect_.Kind() == DialectKind::METAL ? "popcount(mw)" : "__popcll(mw)") + ");\n            }\n            continue;\n        }\n";
        } else {
            sec.tile_setup += "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp);\n";
        }
    }

    // 4 x 256-row sub-tiles with zero inner barriers (or per-256-row DELTA_FOR SMEM refresh) and wave32/wave64 ballot packing
    ctx.row_var = "r";
    ctx.in_row_do_loop = true;
    sec.row_body += "        #pragma unroll 1\n";
    sec.row_body += "        for (uint32_t u = 0u; u < " + to_string(kSubTiles) + "u; ++u) {\n";
    sec.row_body += "            const Word sub_row = block_row + Word(u) * 256ULL;\n";
    sec.row_body += "            if (sub_row >= row_end) break;\n";
    if (ir.has_input_filter_bitmask != 0u || sub_tile_comp_refresh) {
        sec.row_body += "            const Word sub_end = (sub_row + 256ULL < row_end) ? (sub_row + 256ULL) : row_end;\n";
    }
    if (ir.has_input_filter_bitmask != 0u) {
        sec.row_body += "            const Word sw0 = sub_row >> 6u, swe = (sub_end + 63ULL) >> 6u;\n";
        sec.row_body += "            Word s_any = 0ULL;\n";
        sec.row_body += "            for (Word w = sw0; w < swe; ++w) s_any |= d_in_filter[w];\n";
        sec.row_body += "            if (s_any == 0ULL) {\n";
        dialect_.EmitFilterSubTileZeroSkip("u", "sw0", "swe", "tid", "                ", sec.row_body);
        sec.row_body += "                continue;\n";
        sec.row_body += "            }\n";
    }
    if (sub_tile_comp_refresh) {
        sec.row_body += "            if (sub_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->d_comp, sub_row, sub_end - 1ULL, s_comp);\n";
    }
    sec.row_body += "            const Word r = sub_row + tid;\n";
    sec.row_body += "            bool active = (r < row_end) && !local_aborted;\n";
    sec.row_body += "            int pred = 0;\n";
            sec.row_body += "            do {\n";
            sec.row_body += "                if (!active) break;\n";
            if (!ProbeBrick::EmitFiltersAndProbes(ctx, ir.has_input_filter_bitmask != 0u, false, "active", "                ", sec.row_body, error_out,
                    [&](BrickEmitContext &, const string &act_v, const string &ind, string &rb, string &) -> bool {
                rb += ind + "if (" + act_v + ") pred = 1;\n";
                return true;
            })) return false;
            sec.row_body += "            } while (false);\n";
    ctx.in_row_do_loop = false;

    // Portable wave32/wave64 ballot packing via DialectOps (zero backend leakage in StageEmitter).
    dialect_.EmitFilterSubTileBallot("pred", "u", "sub_row", "tid", "            ", sec.row_body);
    sec.row_body += "        }\n";
    dialect_.EmitFilterTileFlushWmask("w0", "we", "tid", "        ", sec.row_body);

    sec.block_finalize += "    if (d_flags) {\n        if (local_ovf) " + dialect_.AtomicOrU32("&d_flags[0]", "1u") +
                          ";\n        if (local_fb) " + dialect_.AtomicOrU32("&d_flags[1]", "1u") + ";\n    }\n    " +
                          dialect_.BlockBarrier() + "\n    s_pop[tid] = local_pop;\n    " + dialect_.BlockBarrier() +
                          "\n    #pragma unroll 1\n    for (uint32_t _s = 128u; _s > 0u; _s >>= 1u) { if (tid < _s) s_pop[tid] += s_pop[tid + _s]; " +
                          dialect_.BlockBarrier() + " }\n    if (tid == 0u && d_popcount && s_pop[0] != 0ULL) " + dialect_.AtomicAddU64("d_popcount", "s_pop[0]") + ";\n";

    std::vector<string> params = {
        dialect_.ConstPtr("StageKernelCols") + " d_cols", dialect_.ConstPtr("Word") + " d_consts",
        (is_metal ? dialect_.GlobalPtr("Word", true) : dialect_.ConstPtr("Word")) + " d_in_filter", "Word num_rows",
        dialect_.GlobalPtr("Word") + " d_dst_bits", dialect_.GlobalPtr("Word") + " d_popcount",
        dialect_.GlobalPtr("uint32_t") + " d_flags",
        (is_metal ? dialect_.GlobalPtr("uint32_t", true) : dialect_.ConstPtr("uint32_t")) + " d_abort_flag",
        (is_metal ? dialect_.GlobalPtr("Byte", true) : dialect_.ConstPtr("Byte")) + " d_string_preds"
    };
    ProbeBrick::AppendKernelParamIfNeeded(ctx, params);
    AppendInlineStrPredParamIfNeeded(ctx, params);
    string probe_helpers;
    ProbeBrick::EmitHelpersIfNeeded(ctx, probe_helpers);
    kernel_body_out = probe_helpers + dialect_.KernelEntryHeader(entry_name, block_threads, ComputeMinBlocks(ir, ctx.num_comp_cols), params);
    if (ir.col_loads.Size() == 0u) kernel_body_out += "    (void)d_cols;\n";
    if (ir.has_input_filter_bitmask == 0u) kernel_body_out += "    (void)d_in_filter;\n";
    if (ir.num_string_preds == 0u) kernel_body_out += "    (void)d_string_preds;\n";
    if (!ir.inline_str_preds.empty()) kernel_body_out += "    (void)d_inline_spreds;\n";
    kernel_body_out += sec.decls + sec.block_setup + "    uint32_t tile_iter = 0u;\n"
                       "    for (Word block_row = row_begin; block_row < row_end; block_row += " + to_string(kTileRows) + "ULL, ++tile_iter) {\n" +
                       sec.tile_setup + sec.row_body + "    }\n" + sec.block_finalize + "}\n";
    approx_smem_bytes_out = smem_bytes;
    return true;
}

StageEmitResult StageEmitter::Emit(const StageIR &canonical_ir,
                                   const StageSignature &sig,
                                   const StageEmitOptions &opts) const {
    StageEmitResult res{};
    if (!ValidateStageIR(canonical_ir, res.error)) {
        return res;
    }
    if (canonical_ir.col_loads.entries.empty() && !canonical_ir.columns.empty()) {
        res.error = "StageEmitter: StageIR must be canonicalized (col_loads is empty)";
        return res;
    }
    if (dynamic_cast<const MetalDialect *>(&dialect_) != nullptr &&
        !ValidateMetalStageSupport(canonical_ir, res.error)) {
        return res;
    }
    const uint32_t block_threads = (opts.block_threads != 0u) ? opts.block_threads : 256u;
    if (block_threads != 256u) {
        res.error = "StageEmitter: block_threads must be 256";
        return res;
    }
    if (opts.emit_persistent_wave_loop && dialect_.Kind() != DialectKind::CUDA_HIP) {
        res.error = "StageEmitter::EmitWaveKernel: persistent wave loop requires CUDA_HIP dialect";
        return res;
    }

    res.entry_name = "tenzza_stage_k_" + sig.FormatHex();
    BrickEmitContext ctx(canonical_ir, dialect_);
    ctx.entry_name = res.entry_name;
    ctx.block_threads = block_threads;
    if (opts.use_comp_cfg_override) {
        if (opts.comp_cfg_override.smem_comp > kStageSmemCompCap) {
            res.error = "StageEmitter: comp_cfg_override.smem_comp exceeds kStageSmemCompCap";
            return res;
        }
        StageCompEmitConfig cfg = opts.comp_cfg_override;
        cfg.num_comp = ctx.num_comp_cols;
        const uint32_t max_smem =
            (ctx.num_comp_cols < kStageSmemCompCap) ? ctx.num_comp_cols : kStageSmemCompCap;
        if (cfg.smem_comp > max_smem) cfg.smem_comp = max_smem;
        ctx.flags.comp_cfg = cfg;
        ctx.flags.comp_cache = (ctx.num_comp_cols > 0u);
        ctx.smem_comp_cols = cfg.smem_comp;
        ctx.use_comp_cache = (ctx.smem_comp_cols > 0u);
    }

    const std::size_t kind_idx = static_cast<std::size_t>(canonical_ir.kind);
    if (!canonical_ir.probes.empty() &&
        (canonical_ir.kind == StageKind::TOPN_BLOCK || canonical_ir.kind == StageKind::RADIX_SCATTER ||
         canonical_ir.kind == StageKind::POST_AGG_FINALIZE)) {
        res.error = "StageEmitter: ProbeBrick unsupported on TOPN_BLOCK/RADIX_SCATTER/POST_AGG_FINALIZE";
        return res;
    }
    if (!canonical_ir.inline_str_preds.empty() &&
        (canonical_ir.kind == StageKind::TOPN_BLOCK || canonical_ir.kind == StageKind::RADIX_SCATTER ||
         canonical_ir.kind == StageKind::POST_AGG_FINALIZE || canonical_ir.kind == StageKind::MULTI_SINK)) {
        res.error = "StageEmitter: inline_str_preds unsupported on TOPN_BLOCK/RADIX_SCATTER/POST_AGG_FINALIZE/MULTI_SINK";
        return res;
    }
    const StageSinkEmitterFn *hook = nullptr;
    if (opts.custom_sink_emitter) {
        hook = &opts.custom_sink_emitter;
    } else if (kind_idx < sink_emitters_.size() && sink_emitters_[kind_idx]) {
        hook = &sink_emitters_[kind_idx];
    }

    string kernel_body;
    if (hook != nullptr) {
        if (!(*hook)(ctx, res.approx_smem_bytes, res.error)) {
            if (res.error.empty()) res.error = ctx.error.empty() ? "StageEmitter: sink emitter failed" : ctx.error;
            return res;
        }
        const auto &sec = ctx.sections;
        if (!sec.custom_kernel_body.empty()) {
            kernel_body = sec.custom_kernel_body;
        } else {
            std::vector<string> params = {
                dialect_.ConstPtr("StageKernelCols") + " d_cols",
                dialect_.ConstPtr("Word") + " d_consts",
                dialect_.ConstPtr("Word") + " d_in_filter",
                "Word num_rows"
            };
            if (!sec.extra_params.empty()) params.push_back(sec.extra_params);
            params.push_back(dialect_.GlobalPtr("uint32_t") + " d_flags");
            params.push_back(dialect_.ConstPtr("uint32_t") + " d_abort_flag");
            params.push_back(dialect_.ConstPtr("Byte") + " d_string_preds");
            AppendInlineStrPredParamIfNeeded(ctx, params);

            const uint32_t min_blocks = ComputeMinBlocks(canonical_ir, ctx.num_comp_cols);
            kernel_body = dialect_.KernelEntryHeader(res.entry_name, block_threads, min_blocks, params);
            kernel_body += sec.decls;
            if (!canonical_ir.inline_str_preds.empty()) kernel_body += "    (void)d_inline_spreds;\n";
            kernel_body += sec.block_setup;
            kernel_body += "    uint32_t tile_iter = 0u;\n";
            kernel_body += "    for (Word block_row = row_begin; block_row < row_end; block_row += 256ULL, ++tile_iter) {\n";
            kernel_body += sec.tile_setup;
            kernel_body += sec.row_body;
            kernel_body += "    }\n";
            kernel_body += sec.block_finalize;
            kernel_body += "}\n";
        }
    } else if (canonical_ir.kind == StageKind::EXPR_PROJECT) {
        if (!EmitExprProject(ctx, block_threads, res.entry_name, kernel_body, res.approx_smem_bytes, res.error)) {
            return res;
        }
    } else if (canonical_ir.kind == StageKind::FILTER_BITMASK) {
        if (!EmitFilterBitmask(ctx, block_threads, res.entry_name, kernel_body, res.approx_smem_bytes, res.error)) {
            return res;
        }
    } else {
        res.error = "StageEmitter: no sink emitter registered for StageKind " + to_string(kind_idx);
        return res;
    }

    if (opts.emit_persistent_wave_loop) {
        if (dialect_.Kind() != DialectKind::CUDA_HIP) { res.error = "StageEmitter::EmitWaveKernel: requires CUDA_HIP dialect"; return res; }
        const string wave_entry = "tenzza_stage_wave_k_" + sig.FormatHex();
        const std::size_t epos = kernel_body.find(" void " + res.entry_name + "(\n");
        const std::size_t bpos = (epos != string::npos) ? kernel_body.find(") {\n", epos) : string::npos;
        const std::size_t tpos = (bpos != string::npos) ? kernel_body.find("uint32_t tile_iter = 0u;\n", bpos) : string::npos;
        if (epos == string::npos || bpos == string::npos || tpos == string::npos) {
            res.error = "StageEmitter::EmitWaveKernel: unsupported kernel loop layout";
            return res;
        }
        std::size_t fpos = kernel_body.find('{', kernel_body.find("for (Word block_row = row_begin;", tpos));
        std::size_t fend = string::npos;
        for (int depth = 0; fpos != string::npos && fpos < kernel_body.size(); ++fpos) {
            if (kernel_body[fpos] == '{') ++depth;
            else if (kernel_body[fpos] == '}' && --depth == 0) { fend = fpos + 1u; break; }
        }
        if (fend == string::npos) { res.error = "StageEmitter::EmitWaveKernel: unmatched tile loop brace"; return res; }
        string hdr = kernel_body.substr(0u, bpos + 4u);
        auto rep_one = [](string &s, const string &from, const string &to) {
            const std::size_t p = s.find(from); if (p != string::npos) s.replace(p, from.size(), to);
        };
        rep_one(hdr, " void " + res.entry_name + "(\n", " void " + wave_entry + "(\n"
            "    DeviceMorselSlot* d_morsels,\n"
            "    ReadyMorselQueue* __restrict__ ready_morsel_q,\n"
            "    uint32_t* __restrict__ d_morsels_completed,\n"
            "    Word* __restrict__ d_rows_processed,\n");
        rep_one(hdr, " d_cols,", " _w_cols,");
        rep_one(hdr, " d_in_filter,", " _w_in_filter,");
        rep_one(hdr, "Word num_rows,", "Word _w_num_rows,");
        string pre = kernel_body.substr(bpos + 4u, tpos - (bpos + 4u));
        const std::size_t cp = pre.find("computeBlockChunk(");
        if (cp != string::npos) {
            const std::size_t ce = pre.find(");", cp);
            if (ce != string::npos) pre.replace(cp, ce - cp + 2u, "(void)row_begin; (void)row_end;");
        }
        const bool has_comp_end = (pre.find("cached_fast_end") != string::npos);
        const bool has_stop = (pre.find("s_stop") != string::npos);
        const string wave_structs = R"rtc(struct alignas(16) DeviceMorselSlot {
    uint32_t morsel_kind, rg_index, subpage_index, state;
    Word row_offset; uint32_t row_count, num_cols, pool_slot_idx, pin_refcnt, cols_pending, task_kind;
    Word col_ptrs[16], col_valid_ptrs[16], col_offs_ptrs[16], col_lens_ptrs[16];
    Byte col_storage_kinds[16], col_dtypes[16]; Word active_mask_ptr, _pad_tail;
};
struct alignas(8) ReadyMorselQueue { uint32_t* items; uint32_t head, tail, cap_mask, wave_stop_flag; };
)rtc";
        const string wave_prol =
            "    __shared__ uint32_t _ws_slot; __shared__ FlatColArg _ws_flat[16]; __shared__ StageKernelCols _ws_kcols;\n"
            "    const StageKernelCols* d_cols = _w_cols; const Word* d_in_filter = _w_in_filter; Word num_rows = _w_num_rows;\n";
        const string wave_loop_head =
            "    while (true) {\n        if (threadIdx.x == 0u) {\n            uint32_t _pop = 0xFFFFFFFEu;\n"
            "            while (true) {\n                if (atomicAdd(&ready_morsel_q->wave_stop_flag, 0u) != 0u) { _pop = 0xFFFFFFFEu; break; }\n"
            "                const uint32_t _h = atomicAdd(&ready_morsel_q->head, 0u), _t = atomicAdd(&ready_morsel_q->tail, 0u);\n"
            "                if (_h == _t) { _pop = 0xFFFFFFFEu; break; }\n"
            "                if (atomicCAS(&ready_morsel_q->head, _h, _h + 1u) == _h) {\n"
            "                    uint32_t _v = 0xFFFFFFFFu;\n"
            "                    while ((_v = atomicAdd(&ready_morsel_q->items[_h & ready_morsel_q->cap_mask], 0u)) == 0xFFFFFFFFu) {\n"
            "                        if (atomicAdd(&ready_morsel_q->wave_stop_flag, 0u) != 0u) { _v = 0xFFFFFFFEu; break; }\n"
            "                    }\n                    atomicExch(&ready_morsel_q->items[_h & ready_morsel_q->cap_mask], 0xFFFFFFFFu);\n"
            "                    _pop = _v; break;\n                }\n            }\n            _ws_slot = _pop;\n        }\n"
            "        __syncthreads(); const uint32_t _slot_idx = _ws_slot;\n"
            "        if (_slot_idx == 0xFFFFFFFEu || _slot_idx == 0xFFFFFFFFu) break;\n        __threadfence();\n"
            "        const DeviceMorselSlot& _ms = d_morsels[_slot_idx];\n"
            "        const bool _warm_comp = (_ms.morsel_kind == 2u && _w_cols && _w_cols->num_comp > 0u);\n"
            "        if (!_warm_comp) {\n            if (threadIdx.x == 0u) {\n"
            "                _ws_kcols = _w_cols ? *_w_cols : StageKernelCols{};\n"
            "                const uint32_t _nc = (_ms.num_cols < 16u) ? _ms.num_cols : 16u;\n"
            "                for (uint32_t _c = 0u; _c < _nc; ++_c) { _ws_flat[_c].data = reinterpret_cast<const void*>(_ms.col_ptrs[_c]); _ws_flat[_c].valid = reinterpret_cast<const void*>(_ms.col_valid_ptrs[_c]); }\n"
            "                if (_nc > 0u) { _ws_kcols.d_flat = _ws_flat; _ws_kcols.num_flat = _nc; }\n"
            "            }\n            __syncthreads(); d_cols = &_ws_kcols;\n"
            "        } else { d_cols = _w_cols; }\n"
            "        if (_ms.morsel_kind == 2u) { row_begin = _ms.row_offset; row_end = _ms.row_offset + Word(_ms.row_count); num_rows = (_w_num_rows > row_end) ? _w_num_rows : row_end; }\n"
            "        else { row_begin = 0ULL; row_end = Word(_ms.row_count); num_rows = Word(_ms.row_count); }\n"
            "        d_in_filter = _ms.active_mask_ptr ? reinterpret_cast<const Word*>(_ms.active_mask_ptr) : _w_in_filter;\n" +
            string(has_comp_end ? "        cached_fast_end = 0ULL;\n" : "");
        const string wave_loop_tail =
            "\n        __syncthreads();\n        if (threadIdx.x == 0u) {\n"
            "            if (d_morsels_completed) atomicAdd(d_morsels_completed, 1u);\n"
            "            if (d_rows_processed && _ms.row_count > 0u) atomicAdd(d_rows_processed, Word(_ms.row_count));\n"
            "        }\n        __syncthreads();\n" + string(has_stop ? "        if (s_stop != 0u) break;\n" : "") + "    }\n";
        kernel_body = wave_structs + hdr + wave_prol + pre + wave_loop_head +
                      kernel_body.substr(tpos, fend - tpos) + wave_loop_tail + kernel_body.substr(fend);
        res.approx_smem_bytes += 336u;
        res.entry_name = wave_entry;
    }

    string full_src;
    full_src.reserve(kernel_body.size() + 4096u);
    dialect_.EmitPrelude(ctx.flags, full_src);
    full_src += "\n";
    full_src += kernel_body;
    dialect_.EmitEpilogue(full_src);
    if (dialect_.Kind() == DialectKind::METAL) NormalizeMslIntSuffixes(full_src);

    res.source = std::move(full_src);
    res.ok = true;
    return res;
}

StageEmitResult StageEmitter::EmitWaveKernel(const StageIR &canonical_ir,
                                             const StageSignature &sig,
                                             bool emit_persistent_wave_loop,
                                             const StageEmitOptions &opts) const {
    StageEmitOptions wopts = opts;
    wopts.emit_persistent_wave_loop = emit_persistent_wave_loop;
    return Emit(canonical_ir, sig, wopts);
}

bool StageEmitter::EmitWaveKernel(const StageIR &ir,
                                  const DialectOps &dialect,
                                  StageEmitResult &out,
                                  bool emit_persistent_wave_loop) {
    StageIR canon{};
    StageLiteralBindings lits{};
    StageSignature sig{};
    const StageIR *use_ir = &ir;
    if (ir.col_loads.entries.empty() && !ir.columns.empty()) {
        if (!CanonicalizeStageIR(ir, canon, lits, sig, out.error)) { out.ok = false; return false; }
        use_ir = &canon;
    } else {
        sig = ComputeStageIRSignature(ir);
    }
    StageEmitter emitter(dialect);
    out = emitter.EmitWaveKernel(*use_ir, sig, emit_persistent_wave_loop);
    return out.ok;
}

} // namespace tenzza::jit
