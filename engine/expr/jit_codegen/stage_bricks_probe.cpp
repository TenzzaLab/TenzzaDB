// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 ProbeBrick codegen for StageIR pipelines: chained 1..6 dim probes,
// SEMI/ANTI/MARK/INNER/LEFT, bounded 1:N micro-chains, VarcharDictPreprobeDesc LUT, residuals.

#include "expr/jit_codegen/stage_bricks_probe.hpp"
#include "expr/jit_codegen/metal_dialect.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {
namespace {

using std::string;
using std::to_string;

bool HasExplicitSipClause(const StageIR &ir) noexcept {
    for (const auto &f : ir.filters)
        if (static_cast<StageFilterKind>(f.kind) == StageFilterKind::SIP_BLOOM) return true;
    return false;
}

bool EmitCanonicalKey64Expr(BrickEmitContext &ctx, int32_t dt, const string &v, string &out, string &err) {
    if (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64) { out = "Word(Int(" + v + "))"; return true; }
    if (dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U64) { out = "Word(" + v + ")"; return true; }
    if (dt == TENZZA_DTYPE_BOOL) { out = "(" + v + " != 0u) ? 1ULL : 0ULL"; return true; }
    if (dt == TENZZA_DTYPE_F32) { ctx.flags.order_key_f32 = true; out = "Word(floatOrderKey(" + v + "))"; return true; }
    if (dt == TENZZA_DTYPE_F64) { ctx.flags.order_key_f64 = true; out = "doubleOrderKey(" + v + ")"; return true; }
    err = "ProbeBrick: unsupported probe key dtype " + to_string(dt);
    return false;
}

void ComputeFilterProbeDeps(const StageIR &ir, std::vector<int8_t> &fdep, int8_t &sdep) {
    const int8_t np = static_cast<int8_t>(ir.probes.size());
    std::array<int8_t, kStageMaxRegs> rdep{};
    rdep.fill(-1);
    for (int pass = 0; pass <= np; ++pass) {
        for (int8_t pi = 0; pi < np; ++pi) {
            const auto &p = ir.probes[static_cast<std::size_t>(pi)];
            if (p.out_build_rid_reg < kStageMaxRegs) rdep[p.out_build_rid_reg] = std::max(rdep[p.out_build_rid_reg], pi);
            if (p.cand_rid_reg < kStageMaxRegs) rdep[p.cand_rid_reg] = std::max(rdep[p.cand_rid_reg], pi);
        }
        for (const auto &ins : ir.instrs) {
            if (ins.dst_reg >= kStageMaxRegs) continue;
            int8_t d = rdep[ins.dst_reg];
            if (ins.opcode == TENZZA_EOP_COLUMN && ins.load_id < ir.col_loads.Size()) {
                const auto &ce = ir.col_loads.entries[ins.load_id];
                if (ce.source_kind == StageSourceKind::INDEXED_GATHER && ce.index_reg < kStageMaxRegs)
                    d = std::max(d, rdep[ce.index_reg]);
            } else {
                const uint8_t m = StageInstrRegOperandMask(ins.opcode, ins.src1_reg, ins.aux_u8);
                if ((m & 1u) && ins.src0_reg < kStageMaxRegs) d = std::max(d, rdep[ins.src0_reg]);
                if ((m & 2u) && ins.src1_reg < kStageMaxRegs) d = std::max(d, rdep[ins.src1_reg]);
                if ((m & 4u) && ins.src2_reg < kStageMaxRegs) d = std::max(d, rdep[ins.src2_reg]);
            }
            rdep[ins.dst_reg] = d;
        }
    }
    auto ldep = [&](uint16_t lid) -> int8_t {
        if (lid >= ir.col_loads.Size()) return -1;
        const auto &ce = ir.col_loads.entries[lid];
        return (ce.source_kind == StageSourceKind::INDEXED_GATHER && ce.index_reg < kStageMaxRegs) ? rdep[ce.index_reg] : int8_t{-1};
    };
    sdep = (ir.sip_bloom.enabled != 0u) ? ldep(ir.sip_bloom.key_load_id) : int8_t{-1};
    fdep.assign(ir.filters.size(), -1);
    const int8_t np_last = static_cast<int8_t>(np - 1);
    int8_t bar = -1, max_seen = -1;
    for (std::size_t fi = 0u; fi < ir.filters.size(); ++fi) {
        const auto &f = ir.filters[fi];
        const auto fk = static_cast<StageFilterKind>(f.kind);
        int8_t d = (fk == StageFilterKind::EXPR_PRED && f.pred_reg < kStageMaxRegs) ? rdep[f.pred_reg]
                 : (fk == StageFilterKind::IN_LIST && f.in_list_idx < ir.in_lists.size()) ? ldep(ir.in_lists[f.in_list_idx].load_id)
                 : (fk == StageFilterKind::SIP_BLOOM ? sdep : int8_t{-1});
        if (f.may_throw != 0u) { fdep[fi] = std::max({d, bar, max_seen, np_last}); bar = fdep[fi]; }
        else fdep[fi] = std::max(d, bar);
        max_seen = std::max(max_seen, fdep[fi]);
    }
}

bool EmitFiltersAt(BrickEmitContext &ctx, int8_t dep, bool imp_sip, int8_t sdep,
                   const std::vector<int8_t> &fdep, const string &act, const string &ind,
                   string &out, string &err) {
    if (imp_sip && sdep == dep && !FilterBrick::EmitSipBloom(ctx, act, ind, out)) { err = ctx.error; return false; }
    for (std::size_t fi = 0u; fi < ctx.ir.filters.size(); ++fi)
        if (fdep[fi] == dep && !FilterBrick::EmitFilterClause(ctx, fi, act, ind, out)) { err = ctx.error; return false; }
    return true;
}

bool EmitResCheck(BrickEmitContext &ctx, uint8_t reg, const string &ind, const string &on_fail,
                  const string &on_null, string &out, string &err) {
    if (!ComputeBrick::EmitExprCone(ctx, reg, ind, out)) { err = ctx.error; return false; }
    const string rn = "r" + to_string(reg);
    if (ctx.reg_can_fail[reg])
        out += ind + "if (" + rn + ".failed) { local_ovf = true; local_aborted = true; " + on_fail + " }\n";
    out += on_null.empty()
        ? (ind + "if (!" + rn + ".valid || " + rn + ".value == 0u) { " + on_fail + " }\n")
        : (ind + "if (!" + rn + ".valid) { " + on_null + " } else if (" + rn + ".value != 0u) {\n");
    return true;
}

bool EmitProbeRec(BrickEmitContext &ctx, std::size_t pi, bool allow_multi, bool imp_sip, int8_t sdep,
                  const std::vector<int8_t> &fdep, const string &act, const string &ind,
                  string &out, string &err, const StageProbeBodyFn &sink_fn) {
    if (pi >= ctx.ir.probes.size()) return sink_fn(ctx, act, ind, out, err);
    const auto &p = ctx.ir.probes[pi];
    if (p.num_keys != 1u || p.null_eq_mask != 0u) { err = "ProbeBrick: requires 1 equi-join key"; return false; }
    const string ps = "p" + to_string(pi), hte = "d_probes[" + to_string(pi) + "u]";
    const uint8_t kreg = p.key_regs[0];
    if (!ComputeBrick::EmitExprCone(ctx, kreg, ind, out)) { err = ctx.error; return false; }
    const string kr = "r" + to_string(kreg);
    if (ctx.reg_can_fail[kreg])
        out += ind + "if (" + kr + ".failed) { local_ovf = true; local_aborted = true; " + act + " = false; break; }\n";
    string k64;
    if (!EmitCanonicalKey64Expr(ctx, p.key_dtypes[0], kr + ".value", k64, err)) return false;

    const bool is_dict = (p.is_dict_preprobe != 0u), has_res = (p.residual_pred_reg != kStageNoReg);
    const string lkup = is_dict ? ("stageProbeDictLut(" + hte + ", uint32_t(" + ps + "_k), " + ps + "_sn)")
                                : ("stageProbeLookup(" + hte + ", " + ps + "_k, " + ps + "_sn)");
    const string uniq = is_dict ? ("stageProbeDictLutUnique(" + hte + ", uint32_t(" + ps + "_k))")
                                : ("stageProbeLookupUnique(" + hte + ", " + ps + "_k)");
    const string cap = "(" + hte + ".max_chain_inline ? " + hte + ".max_chain_inline : " + to_string(p.max_chain_inline ? p.max_chain_inline : 16u) + "u)";
    const string nxt = "(" + ps + "_cur == " + ps + "_hd) ? " + ps + "_sn : (" + hte + ".d_dup_next ? " + hte + ".d_dup_next[" + ps + "_cur] : 0xFFFFFFFFu)";
    const string fb = "if (d_flags) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "2u") + "; local_fb = true; local_aborted = true; break;";
    out += ind + "const bool " + ps + "_kn = !" + kr + ".valid; const Word " + ps + "_k = " + ps + "_kn ? 0ULL : " + k64 + ";\n";

    // 1. SEMI / ANTI / MARK
    if (p.kind == StageProbeKind::SEMI || p.kind == StageProbeKind::ANTI || p.kind == StageProbeKind::MARK) {
        const bool need_rn = has_res && (p.kind == StageProbeKind::MARK || (p.kind == StageProbeKind::ANTI && p.null_aware_anti != 0u));
        out += ind + "bool " + ps + "_hit = false" + (need_rn ? (", " + ps + "_rn = false;\n") : string(";\n")) +
               ind + "if (!" + ps + "_kn && " + hte + ".build_rows > 0ULL) {\n";
        if (!has_res) {
            out += ind + "    " + ps + "_hit = (" + uniq + " != 0xFFFFFFFFu);\n";
        } else {
            out += ind + "    uint32_t " + ps + "_sn = 0xFFFFFFFFu, " + ps + "_st = 0u;\n" +
                   ind + "    const uint32_t " + ps + "_hd = " + lkup + ", " + ps + "_cap = " + cap + ";\n" +
                   ind + "    #pragma unroll 1\n" +
                   ind + "    for (uint32_t " + ps + "_cur = " + ps + "_hd; " + ps + "_cur != 0xFFFFFFFFu; " + ps + "_cur = " + nxt + ") {\n" +
                   ind + "        if (++" + ps + "_st > " + ps + "_cap) { " + fb + " }\n" +
                   (is_dict ? string() : (ind + "        if (!stageProbeCandMatch(" + hte + ", " + ps + "_cur, " + ps + "_k)) continue;\n"));
            auto sc = ctx.col_loaded, sr = ctx.reg_emitted;
            if (p.cand_rid_reg != kStageNoReg) {
                out += ind + "        const Cell<int32_t> r" + to_string(p.cand_rid_reg) + " = good<int32_t>(static_cast<int32_t>(" + ps + "_cur));\n";
                ctx.reg_emitted[p.cand_rid_reg] = true;
            }
            if (!EmitResCheck(ctx, p.residual_pred_reg, ind + "        ", "break;", need_rn ? (ps + "_rn = true;") : string("continue;"), out, err)) return false;
            out += ind + "            " + ps + "_hit = true; break;\n" + ind + "        }\n" + ind + "    }\n";
            ctx.col_loaded = std::move(sc); ctx.reg_emitted = std::move(sr);
        }
        out += ind + "}\n" + (has_res ? (ind + "if (local_aborted) { " + act + " = false; break; }\n") : string());
        const string rn_term = need_rn ? (" || " + ps + "_rn") : string();
        if (p.kind == StageProbeKind::SEMI) out += ind + "if (!" + ps + "_hit) { " + act + " = false; break; }\n";
        else if (p.kind == StageProbeKind::ANTI)
            out += ind + (p.null_aware_anti ? ("if (" + hte + ".build_rows > 0ULL && (" + ps + "_kn || " + ps + "_hit" + rn_term + " || stageProbeBuildHasNull(" + hte + ")))") : ("if (" + ps + "_hit)")) + " { " + act + " = false; break; }\n";
        else {
            out += ind + "const bool " + ps + "_mv = (" + hte + ".build_rows == 0ULL) || " + ps + "_hit || !(" + ps + "_kn" + rn_term + " || stageProbeBuildHasNull(" + hte + "));\n" +
                   ind + "const Cell<Byte> r" + to_string(p.out_build_rid_reg) + " = " + ps + "_mv ? good<Byte>(Byte(" + ps + "_hit ? 1u : 0u)) : missing<Byte>();\n";
            ctx.reg_emitted[p.out_build_rid_reg] = true;
        }
        return EmitFiltersAt(ctx, static_cast<int8_t>(pi), imp_sip, sdep, fdep, act, ind, out, err) &&
               EmitProbeRec(ctx, pi + 1u, allow_multi, imp_sip, sdep, fdep, act, ind, out, err, sink_fn);
    }

    // 2. UNIQUE_INNER / UNIQUE_LEFT (0-loop O(1))
    const string rr = "r" + to_string(p.out_build_rid_reg);
    if (p.is_build_key_unique != 0u) {
        out += ind + "uint32_t " + ps + "_rid = " + ps + "_kn ? 0xFFFFFFFFu : " + uniq + ";\n";
        if (p.kind == StageProbeKind::UNIQUE_INNER) {
            out += ind + "if (" + ps + "_rid == 0xFFFFFFFFu) { " + act + " = false; break; }\n" +
                   ind + "const Cell<int32_t> " + rr + " = good<int32_t>(static_cast<int32_t>(" + ps + "_rid));\n";
            ctx.reg_emitted[p.out_build_rid_reg] = true;
            if (has_res && !EmitResCheck(ctx, p.residual_pred_reg, ind, act + " = false; break;", "", out, err)) return false;
        } else {
            if (has_res) {
                out += ind + "if (" + ps + "_rid != 0xFFFFFFFFu) {\n";
                auto sc = ctx.col_loaded, sr = ctx.reg_emitted;
                out += ind + "    const Cell<int32_t> " + rr + " = good<int32_t>(static_cast<int32_t>(" + ps + "_rid));\n";
                ctx.reg_emitted[p.out_build_rid_reg] = true;
                if (!EmitResCheck(ctx, p.residual_pred_reg, ind + "    ", ps + "_rid = 0xFFFFFFFFu;", "", out, err)) return false;
                ctx.col_loaded = std::move(sc); ctx.reg_emitted = std::move(sr);
                out += ind + "}\n" + ind + "if (local_aborted) { " + act + " = false; break; }\n";
            }
            out += ind + "const Cell<int32_t> " + rr + " = (" + ps + "_rid != 0xFFFFFFFFu) ? good<int32_t>(static_cast<int32_t>(" + ps + "_rid)) : missing<int32_t>();\n";
            ctx.reg_emitted[p.out_build_rid_reg] = true;
        }
        return EmitFiltersAt(ctx, static_cast<int8_t>(pi), imp_sip, sdep, fdep, act, ind, out, err) &&
               EmitProbeRec(ctx, pi + 1u, allow_multi, imp_sip, sdep, fdep, act, ind, out, err, sink_fn);
    }

    // 3. Bounded 1:N micro-chain (INNER / LEFT, single-body unified loop -> O(P) code size)
    if (!allow_multi) { err = "ProbeBrick: bounded 1:N probe requires aggregating sink"; return false; }
    const bool is_left = (p.kind == StageProbeKind::UNIQUE_LEFT);
    out += ind + "uint32_t " + ps + "_sn = 0xFFFFFFFFu, " + ps + "_st = 0u;\n" +
           ind + "const uint32_t " + ps + "_hd = " + ps + "_kn ? 0xFFFFFFFFu : " + lkup + ", " + ps + "_cap = " + cap + ";\n";
    if (!is_left) out += ind + "if (" + ps + "_hd == 0xFFFFFFFFu) { " + act + " = false; break; }\n";
    const string act_in = ps + "_act";
    auto sc = ctx.col_loaded, sr = ctx.reg_emitted;
    if (!is_left) {
        out += ind + "#pragma unroll 1\n" +
               ind + "for (uint32_t " + ps + "_cur = " + ps + "_hd; " + ps + "_cur != 0xFFFFFFFFu; " + ps + "_cur = " + nxt + ") {\n" +
               ind + "    if (++" + ps + "_st > " + ps + "_cap) { " + fb + " }\n" +
               (is_dict ? string() : (ind + "    if (!stageProbeCandMatch(" + hte + ", " + ps + "_cur, " + ps + "_k)) continue;\n")) +
               ind + "    const Cell<int32_t> " + rr + " = good<int32_t>(static_cast<int32_t>(" + ps + "_cur));\n" +
               ind + "    bool " + act_in + " = true;\n" + ind + "    do {\n";
        ctx.reg_emitted[p.out_build_rid_reg] = true;
        if (has_res && !EmitResCheck(ctx, p.residual_pred_reg, ind + "        ", act_in + " = false; break;", "", out, err)) return false;
    } else {
        out += ind + "bool " + ps + "_done = false, " + ps + "_m = false; uint32_t " + ps + "_cur = " + ps + "_hd;\n" +
               ind + "#pragma unroll 1\n" + ind + "while (!" + ps + "_done) {\n" +
               ind + "    bool " + ps + "_unm = false; int32_t " + ps + "_rid = -1;\n" +
               ind + "    if (" + ps + "_cur != 0xFFFFFFFFu) {\n" +
               ind + "        if (++" + ps + "_st > " + ps + "_cap) { " + fb + " }\n" +
               ind + "        const uint32_t " + ps + "_t = " + ps + "_cur; " + ps + "_cur = " + nxt + ";\n" +
               (is_dict ? string() : (ind + "        if (!stageProbeCandMatch(" + hte + ", " + ps + "_t, " + ps + "_k)) continue;\n")) +
               ind + "        " + ps + "_rid = static_cast<int32_t>(" + ps + "_t);\n" +
               ind + "    } else { " + ps + "_done = true; if (" + ps + "_m) break; " + ps + "_unm = true; }\n" +
               ind + "    const Cell<int32_t> " + rr + " = " + ps + "_unm ? missing<int32_t>() : good<int32_t>(" + ps + "_rid);\n" +
               ind + "    bool " + act_in + " = true;\n" + ind + "    do {\n";
        ctx.reg_emitted[p.out_build_rid_reg] = true;
        if (has_res) {
            out += ind + "        if (!" + ps + "_unm) {\n";
            auto rsc = ctx.col_loaded, rsr = ctx.reg_emitted;
            if (!EmitResCheck(ctx, p.residual_pred_reg, ind + "            ", act_in + " = false; break;", "", out, err)) return false;
            ctx.col_loaded = std::move(rsc); ctx.reg_emitted = std::move(rsr);
            out += ind + "            " + ps + "_m = true;\n" + ind + "        }\n";
        } else {
            out += ind + "        if (!" + ps + "_unm) " + ps + "_m = true;\n";
        }
    }
    if (!EmitFiltersAt(ctx, static_cast<int8_t>(pi), imp_sip, sdep, fdep, act_in, ind + "        ", out, err)) return false;
    if (!EmitProbeRec(ctx, pi + 1u, allow_multi, imp_sip, sdep, fdep, act_in, ind + "        ", out, err, sink_fn)) return false;
    ctx.col_loaded = std::move(sc); ctx.reg_emitted = std::move(sr);
    out += ind + "    } while (false);\n" + ind + "    if (local_aborted) break;\n" + ind + "    if (!" + act_in + ") continue;\n" + ind + "}\n" +
           ind + "if (local_aborted) { " + act + " = false; break; }\n";
    return true;
}

} // namespace

void ProbeBrick::EmitHelpersIfNeeded(BrickEmitContext &ctx, std::string &helpers_out) {
    if (ctx.ir.probes.empty()) return;
    ctx.flags.hash64 = true;
    if (ctx.dialect.Kind() == DialectKind::METAL) EmitMetalProbeDeviceHelpers(helpers_out);
    else EmitCudaHipProbeDeviceHelpers(helpers_out);
}

void ProbeBrick::AppendKernelParamIfNeeded(const BrickEmitContext &ctx, std::vector<std::string> &params_out) {
    if (!ctx.ir.probes.empty()) params_out.push_back(ctx.dialect.ConstPtr("StageProbeHT") + " d_probes");
}

bool ProbeBrick::EmitFiltersAndProbes(BrickEmitContext &ctx, bool has_in_filt, bool allow_multi_match,
                                      const std::string &active_var, const std::string &indent,
                                      std::string &out, std::string &error_out,
                                      const StageProbeBodyFn &emit_sink_body) {
    if (has_in_filt) out += indent + "if (d_in_filter && !bitValid(d_in_filter, r)) { " + active_var + " = false; break; }\n";
    const bool imp_sip = (ctx.ir.sip_bloom.enabled != 0u && !HasExplicitSipClause(ctx.ir));
    if (ctx.ir.probes.empty()) {
        if (imp_sip && !FilterBrick::EmitSipBloom(ctx, active_var, indent, out)) { error_out = ctx.error; return false; }
        for (std::size_t fi = 0u; fi < ctx.ir.filters.size(); ++fi)
            if (!FilterBrick::EmitFilterClause(ctx, fi, active_var, indent, out)) { error_out = ctx.error; return false; }
        return emit_sink_body(ctx, active_var, indent, out, error_out);
    }
    std::vector<int8_t> fdep;
    int8_t sdep = -1;
    ComputeFilterProbeDeps(ctx.ir, fdep, sdep);
    return EmitFiltersAt(ctx, -1, imp_sip, sdep, fdep, active_var, indent, out, error_out) &&
           EmitProbeRec(ctx, 0u, allow_multi_match, imp_sip, sdep, fdep, active_var, indent, out, error_out, emit_sink_body);
}

} // namespace tenzza::jit
