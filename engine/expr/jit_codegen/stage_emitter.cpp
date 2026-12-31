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

uint32_t EstimateCompCacheSmemBytes(const StageCompEmitConfig &cfg) noexcept {
    return EstimateStageCompCacheSmemBytes(cfg);
}

uint32_t ComputeMinBlocks(const StageIR &ir, uint32_t num_comp) noexcept {
    bool has_wide = false;
    for (const auto &e : ir.col_loads.entries) {
        if (e.dtype == TENZZA_DTYPE_I128) {
            has_wide = true;
            break;
        }
    }
    return (ir.col_loads.Size() > 8u || num_comp > 4u || has_wide) ? 2u : 4u;
}

bool HasExplicitSipClause(const StageIR &ir) noexcept {
    for (const auto &f : ir.filters) {
        if (static_cast<StageFilterKind>(f.kind) == StageFilterKind::SIP_BLOOM) {
            return true;
        }
    }
    return false;
}

void EmitTypedZeroStore(const DialectOps &dialect,
                        int32_t dtype,
                        const string &out_idx,
                        const string &row_expr,
                        const string &indent,
                        string &out) {
    if (dtype == TENZZA_DTYPE_I128) {
        out += indent + "storeWideRaw(d_outs[" + out_idx + "u].data, " + row_expr + ", Wide(0));\n";
    } else {
        const string type = dialect.ScalarTypeName(dtype);
        const string ptr_t = (dialect.Kind() == DialectKind::METAL) ? ("device " + type + "*") : (type + "*");
        out += indent + "static_cast<" + ptr_t + ">(d_outs[" + out_idx + "u].data)[" + row_expr +
               "] = static_cast<" + type + ">(0);\n";
    }
}

void EmitTypedValueStore(const DialectOps &dialect,
                         int32_t dtype,
                         const string &out_idx,
                         const string &row_expr,
                         const string &val_expr,
                         const string &indent,
                         string &out) {
    if (dtype == TENZZA_DTYPE_I128) {
        out += indent + "storeWideRaw(d_outs[" + out_idx + "u].data, " + row_expr + ", " +
               val_expr + ");\n";
    } else {
        const string type = dialect.ScalarTypeName(dtype);
        const string ptr_t = (dialect.Kind() == DialectKind::METAL) ? ("device " + type + "*") : (type + "*");
        out += indent + "static_cast<" + ptr_t + ">(d_outs[" + out_idx + "u].data)[" + row_expr +
               "] = " + val_expr + ";\n";
    }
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
        const uint32_t comp_b = EstimateCompCacheSmemBytes(ctx.flags.comp_cfg);
        smem_bytes += (comp_b > 2048u) ? comp_b : 2048u;
    } else if (has_comp_smem) {
        sec.decls += "    " + dialect_.SharedDecl("CompCache", "s_comp") + "\n";
        smem_bytes += EstimateCompCacheSmemBytes(ctx.flags.comp_cfg);
    } else if (dual_sum) {
        sec.decls += "    " + dialect_.SharedDecl("double", "s_dsum", "[256]") + "\n";
        smem_bytes += 2048u;
    }
    sec.decls += "    " + dialect_.SharedDecl("uint32_t", "s_wmask", "[2][8]") + "\n";
    sec.decls += "    " + dialect_.SharedDecl("uint32_t", "s_stop") + "\n";
    sec.decls += in_decls;
    smem_bytes += 68u;

    // Structured once-per-CTA block setup
    sec.block_setup += "    const uint32_t tid = " + dialect_.ThreadIdxX() + ";\n";
    if (has_comp_smem) sec.block_setup += "    initCompCache(s_comp);\n";
    sec.block_setup += "    if (tid == 0u) s_stop = 0u;\n";
    sec.block_setup += in_setup;
    sec.block_setup += "    " + dialect_.BlockBarrier() + "\n";
    sec.block_setup += in_reg_loads;
    sec.block_setup += "    bool local_ovf = false, local_fb = false, local_any_null = false, local_aborted = false;\n";
    if (dual_sum) sec.block_setup += "    double local_dsum = 0.0;\n";
    sec.block_setup += "    Word row_begin = 0ULL, row_end = 0ULL;\n";
    sec.block_setup += "    computeBlockChunk(num_rows, 256ULL, row_begin, row_end);\n";
    if (has_comp_smem) sec.block_setup += "    Word cached_fast_end = 0ULL;\n";
    sec.block_setup += "    uint32_t pack_phase = 0u;\n";

    // Structured per-tile setup (block-uniform!)
    const bool is_metal = (dialect_.Kind() == DialectKind::METAL);
    auto vload = [&](const char *p) { return is_metal ? (string("volatileLoadU32(") + p + ")") : (string("*reinterpret_cast<const volatile uint32_t*>(") + p + ")"); };
    sec.tile_setup += "        if ((tile_iter & 15u) == 0u) {\n            " + dialect_.BlockBarrier() + "\n            if (tid == 0u) {\n                uint32_t ab = (d_abort_flag && " + vload("d_abort_flag") + ") ? 1u : 0u;\n                if (d_flags) ab |= " + vload("&d_flags[0]") + " | " + vload("&d_flags[1]") + ";\n";
    sec.tile_setup += "                if (ab != 0u) s_stop = 1u;\n";
    sec.tile_setup += "            }\n";
    sec.tile_setup += "            " + dialect_.BlockBarrier() + "\n";
    sec.tile_setup += "            if (s_stop != 0u) { local_aborted = true; break; }\n";
    sec.tile_setup += "        }\n";
    if (ir.has_input_filter_bitmask != 0u || has_comp_smem)
        sec.tile_setup += "        const Word block_end = (block_row + 256ULL < row_end) ? (block_row + 256ULL) : row_end;\n";
    if (ir.has_input_filter_bitmask != 0u) {
        sec.tile_setup += "        {\n";
        sec.tile_setup += "            const Word w0 = block_row >> 6u, we = (block_end + 63ULL) >> 6u;\n";
        sec.tile_setup += "            Word any_b = 0ULL;\n";
        sec.tile_setup += "            #pragma unroll 1\n";
        sec.tile_setup += "            for (Word w = w0; w < we; ++w) any_b |= d_in_filter[w];\n";
        sec.tile_setup += "            if (any_b == 0ULL) {\n";
        sec.tile_setup += "                const Word r_skip = block_row + tid;\n";
        for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
            const string ps = to_string(p);
            const bool is_bool = (sink.project_dtypes[p] == TENZZA_DTYPE_BOOL);
            sec.tile_setup += "                if (r_skip < block_end) {\n";
            EmitTypedZeroStore(dialect_, sink.project_dtypes[p], ps, "r_skip", "                    ", sec.tile_setup);
            sec.tile_setup += "                    if (d_outs[" + ps + "u].valid_u8) d_outs[" + ps + "u].valid_u8[r_skip] = Byte(" + (is_bool ? "1" : "0") + ");\n";
            sec.tile_setup += "                }\n";
            sec.tile_setup += "                if (d_outs[" + ps + "u].valid_bits && tid < uint32_t(we - w0)) {\n";
            if (is_bool) {
                sec.tile_setup += "                    const Word wi = w0 + tid, rem = num_rows - (wi << 6u);\n";
                sec.tile_setup += "                    d_outs[" + ps + "u].valid_bits[wi] = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);\n";
            } else {
                sec.tile_setup += "                    d_outs[" + ps + "u].valid_bits[w0 + tid] = 0ULL;\n";
            }
            sec.tile_setup += "                }\n";
            if (!is_bool) {
                sec.tile_setup += "                if (r_skip < block_end) local_any_null = true;\n";
            }
        }
        sec.tile_setup += "                continue;\n";
        sec.tile_setup += "            }\n";
        sec.tile_setup += "        }\n";
    }
    if (has_comp_smem) {
        sec.tile_setup += "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp);\n";
    }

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

    // Structured epilogue
    sec.block_finalize += "    if (d_flags) {\n";
    sec.block_finalize += "        if (local_ovf) " + dialect_.AtomicOrU32("&d_flags[0]", "1u") + ";\n";
    sec.block_finalize += "        if (local_fb) " + dialect_.AtomicOrU32("&d_flags[1]", "1u") + ";\n";
    sec.block_finalize += "        if (local_any_null) " + dialect_.AtomicOrU32("&d_flags[2]", "1u") + ";\n";
    sec.block_finalize += "    }\n";
    if (dual_sum) {
        sec.block_finalize += "    " + dialect_.BlockBarrier() + "\n";
        sec.block_finalize += "    s_dsum[tid] = local_dsum;\n";
        sec.block_finalize += "    " + dialect_.BlockBarrier() + "\n";
        sec.block_finalize += "    #pragma unroll 1\n";
        sec.block_finalize += "    for (uint32_t _s = 128u; _s > 0u; _s >>= 1u) { if (tid < _s) s_dsum[tid] += s_dsum[tid + _s]; " + dialect_.BlockBarrier() + " }\n";
        sec.block_finalize += "    if (tid == 0u && d_dual_sum) " + dialect_.AtomicAddF64("d_dual_sum", "s_dsum[0]") + ";\n";
    }

    std::vector<string> params = {
        dialect_.ConstPtr("StageKernelCols") + " d_cols",
        dialect_.ConstPtr("Word") + " d_consts",
        (is_metal ? dialect_.GlobalPtr("Word", true) : dialect_.ConstPtr("Word")) + " d_in_filter",
        "Word num_rows",
        dialect_.ConstPtr("ProjectOutArg") + " d_outs",
        dialect_.GlobalPtr(is_metal ? "Word" : "double") + " d_dual_sum",
        dialect_.GlobalPtr("uint32_t") + " d_flags",
        (is_metal ? dialect_.GlobalPtr("uint32_t", true) : dialect_.ConstPtr("uint32_t")) + " d_abort_flag",
        (is_metal ? dialect_.GlobalPtr("Byte", true) : dialect_.ConstPtr("Byte")) + " d_string_preds"
    };

    ProbeBrick::AppendKernelParamIfNeeded(ctx, params);
    AppendInlineStrPredParamIfNeeded(ctx, params);
    string probe_helpers;
    ProbeBrick::EmitHelpersIfNeeded(ctx, probe_helpers);
    const uint32_t min_blocks = ComputeMinBlocks(ir, ctx.num_comp_cols);
    kernel_body_out = probe_helpers + dialect_.KernelEntryHeader(entry_name, block_threads, min_blocks, params);
    if (ir.col_loads.Size() == 0u) kernel_body_out += "    (void)d_cols;\n";
    if (ir.has_input_filter_bitmask == 0u) kernel_body_out += "    (void)d_in_filter;\n";
    if (!dual_sum) kernel_body_out += "    (void)d_dual_sum;\n";
    if (ir.num_string_preds == 0u) kernel_body_out += "    (void)d_string_preds;\n";
    if (!ir.inline_str_preds.empty()) kernel_body_out += "    (void)d_inline_spreds;\n";
    kernel_body_out += sec.decls;
    kernel_body_out += sec.block_setup;
    kernel_body_out += "    uint32_t tile_iter = 0u;\n";
    kernel_body_out += "    for (Word block_row = row_begin; block_row < row_end; block_row += 256ULL, ++tile_iter) {\n";
    kernel_body_out += sec.tile_setup;
    kernel_body_out += sec.row_body;
    kernel_body_out += "    }\n";
    kernel_body_out += sec.block_finalize;
    kernel_body_out += "}\n";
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
        const uint32_t comp_b = EstimateCompCacheSmemBytes(ctx.flags.comp_cfg);
        smem_bytes += (comp_b > 2048u) ? comp_b : 2048u;
    } else {
        sec.decls += "    " + dialect_.SharedDecl("Word", "s_pop", "[256]") + "\n";
        smem_bytes += 2048u;
    }
    sec.decls += "    " + dialect_.SharedDecl("uint32_t", "s_wmask", "[4][8]") + "\n";
    sec.decls += "    " + dialect_.SharedDecl("uint32_t", "s_stop") + "\n";
    sec.decls += in_decls;
    smem_bytes += 132u;

    sec.block_setup += "    const uint32_t tid = " + dialect_.ThreadIdxX() + ";\n";
    if (has_comp_smem) sec.block_setup += "    initCompCache(s_comp);\n";
    sec.block_setup += "    if (tid == 0u) s_stop = 0u;\n";
    sec.block_setup += in_setup;
    sec.block_setup += "    " + dialect_.BlockBarrier() + "\n";
    sec.block_setup += in_reg_loads;
    sec.block_setup += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n";
    sec.block_setup += "    Word local_pop = 0ULL;\n";
    sec.block_setup += "    Word row_begin = 0ULL, row_end = 0ULL;\n";
    sec.block_setup += "    computeBlockChunk(num_rows, " + to_string(kTileRows) + "ULL, row_begin, row_end);\n";
    if (has_comp_smem) {
        sec.block_setup += "    Word cached_fast_end = 0ULL;\n";
        if (can_const_tile) sec.block_setup += "    bool cached_all_const = false;\n";
    }

    // Block-uniform tile setup (1024-row when num_dfor == 0, 256-row when num_dfor > 0)
    const bool is_metal = (dialect_.Kind() == DialectKind::METAL);
    auto vload = [&](const char *p) { return is_metal ? (string("volatileLoadU32(") + p + ")") : (string("*reinterpret_cast<const volatile uint32_t*>(") + p + ")"); };
    sec.tile_setup += "        if ((tile_iter & 15u) == 0u) {\n            " + dialect_.BlockBarrier() + "\n            if (tid == 0u) {\n                uint32_t ab = (d_abort_flag && " + vload("d_abort_flag") + ") ? 1u : 0u;\n                if (d_flags) ab |= " + vload("&d_flags[0]") + " | " + vload("&d_flags[1]") + ";\n";
    sec.tile_setup += "                if (ab != 0u) s_stop = 1u;\n";
    sec.tile_setup += "            }\n";
    sec.tile_setup += "            " + dialect_.BlockBarrier() + "\n";
    sec.tile_setup += "            if (s_stop != 0u) { local_aborted = true; break; }\n";
    sec.tile_setup += "        }\n";
    sec.tile_setup += "        const Word block_end = (block_row + " + to_string(kTileRows) + "ULL < row_end) ? (block_row + " + to_string(kTileRows) + "ULL) : row_end;\n";
    sec.tile_setup += "        const Word w0 = block_row >> 6u, we = (block_end + 63ULL) >> 6u;\n";
    if (ir.has_input_filter_bitmask != 0u) {
        sec.tile_setup += "        {\n";
        sec.tile_setup += "            Word any_b = 0ULL;\n";
        sec.tile_setup += "            #pragma unroll 1\n";
        sec.tile_setup += "            for (Word w = w0; w < we; ++w) {\n";
        sec.tile_setup += "                const Word rem = block_end - (w << 6u);\n";
        sec.tile_setup += "                const Word tm = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);\n";
        sec.tile_setup += "                any_b |= (d_in_filter[w] & tm);\n";
        sec.tile_setup += "            }\n";
        sec.tile_setup += "            if (any_b == 0ULL) { if (tid < uint32_t(we - w0)) d_dst_bits[w0 + tid] = 0ULL; continue; }\n";
        sec.tile_setup += "        }\n";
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

    // Epilogue: flags + block-uniform popcount tree reduction
    sec.block_finalize += "    if (d_flags) {\n";
    sec.block_finalize += "        if (local_ovf) " + dialect_.AtomicOrU32("&d_flags[0]", "1u") + ";\n";
    sec.block_finalize += "        if (local_fb) " + dialect_.AtomicOrU32("&d_flags[1]", "1u") + ";\n";
    sec.block_finalize += "    }\n";
    sec.block_finalize += "    " + dialect_.BlockBarrier() + "\n";
    sec.block_finalize += "    s_pop[tid] = local_pop;\n";
    sec.block_finalize += "    " + dialect_.BlockBarrier() + "\n";
    sec.block_finalize += "    #pragma unroll 1\n";
    sec.block_finalize += "    for (uint32_t _s = 128u; _s > 0u; _s >>= 1u) { if (tid < _s) s_pop[tid] += s_pop[tid + _s]; " + dialect_.BlockBarrier() + " }\n";
    sec.block_finalize += "    if (tid == 0u && d_popcount && s_pop[0] != 0ULL) " + dialect_.AtomicAddU64("d_popcount", "s_pop[0]") + ";\n";

    std::vector<string> params = {
        dialect_.ConstPtr("StageKernelCols") + " d_cols",
        dialect_.ConstPtr("Word") + " d_consts",
        (is_metal ? dialect_.GlobalPtr("Word", true) : dialect_.ConstPtr("Word")) + " d_in_filter",
        "Word num_rows",
        dialect_.GlobalPtr("Word") + " d_dst_bits",
        dialect_.GlobalPtr("Word") + " d_popcount",
        dialect_.GlobalPtr("uint32_t") + " d_flags",
        (is_metal ? dialect_.GlobalPtr("uint32_t", true) : dialect_.ConstPtr("uint32_t")) + " d_abort_flag",
        (is_metal ? dialect_.GlobalPtr("Byte", true) : dialect_.ConstPtr("Byte")) + " d_string_preds"
    };

    ProbeBrick::AppendKernelParamIfNeeded(ctx, params);
    AppendInlineStrPredParamIfNeeded(ctx, params);
    string probe_helpers;
    ProbeBrick::EmitHelpersIfNeeded(ctx, probe_helpers);
    const uint32_t min_blocks = ComputeMinBlocks(ir, ctx.num_comp_cols);
    kernel_body_out = probe_helpers + dialect_.KernelEntryHeader(entry_name, block_threads, min_blocks, params);
    if (ir.col_loads.Size() == 0u) kernel_body_out += "    (void)d_cols;\n";
    if (ir.has_input_filter_bitmask == 0u) kernel_body_out += "    (void)d_in_filter;\n";
    if (ir.num_string_preds == 0u) kernel_body_out += "    (void)d_string_preds;\n";
    if (!ir.inline_str_preds.empty()) kernel_body_out += "    (void)d_inline_spreds;\n";
    kernel_body_out += sec.decls;
    kernel_body_out += sec.block_setup;
    kernel_body_out += "    uint32_t tile_iter = 0u;\n";
    kernel_body_out += "    for (Word block_row = row_begin; block_row < row_end; block_row += " + to_string(kTileRows) + "ULL, ++tile_iter) {\n";
    kernel_body_out += sec.tile_setup;
    kernel_body_out += sec.row_body;
    kernel_body_out += "    }\n";
    kernel_body_out += sec.block_finalize;
    kernel_body_out += "}\n";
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

} // namespace tenzza::jit
