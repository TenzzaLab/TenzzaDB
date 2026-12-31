// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 BlockTopKSink, PostAggFinalizeSink, and RadixScatterSink Bricks for
// Modular StageIR JIT, plus RegisterAllStageSinkEmitters(). Zero CUDA/HIP/Metal runtime headers.

#include "expr/jit_codegen/stage_bricks_topk_scatter_sink.hpp"
#include "expr/jit_codegen/stage_bricks_agg_sink.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {
namespace {

using std::string;
using std::to_string;

constexpr bool IsSignedIntDType(int32_t dt) noexcept { return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64; }
constexpr bool IsUnsignedIntDType(int32_t dt) noexcept { return dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U64; }
constexpr bool IsFloatDType(int32_t dt) noexcept { return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64; }
constexpr bool IsTopKSupportedDType(int32_t dt) noexcept { return IsSignedIntDType(dt) || IsUnsignedIntDType(dt) || IsFloatDType(dt) || dt == TENZZA_DTYPE_BOOL; }
constexpr bool IsScatterSupportedDType(int32_t dt) noexcept { return IsTopKSupportedDType(dt) || dt == TENZZA_DTYPE_I128; }

uint32_t NextPow2U32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    --v; v |= v >> 1u; v |= v >> 2u; v |= v >> 4u; v |= v >> 8u; v |= v >> 16u;
    return v + 1u;
}

bool HasExplicitSipClause(const StageIR &ir) noexcept {
    for (const auto &f : ir.filters) if (static_cast<StageFilterKind>(f.kind) == StageFilterKind::SIP_BLOOM) return true;
    return false;
}

void EmitTopKOrderHelper(bool need_f32, bool need_f64, string &out) {
    out += "template<class T> __device__ __forceinline__ Word encodeTopKOrder64(T v, int dt) {\n";
    if (need_f32) out += "    if (dt == 8) return Word(floatOrderKey(float(v)));\n";
    if (need_f64) out += "    if (dt == 9) return doubleOrderKey(double(v));\n";
    out += "    if (dt == 10) return (v != 0) ? 1ULL : 0ULL;\n"
           "    if (dt == 0) return Word(Byte(int8_t(v)) ^ 0x80u);\n"
           "    if (dt == 1) return Word(uint16_t(int16_t(v)) ^ 0x8000u);\n"
           "    if (dt == 2) return Word(uint32_t(int32_t(v)) ^ 0x80000000u);\n"
           "    if (dt == 3) return Word(Int(v)) ^ 0x8000000000000000ULL;\n"
           "    return Word(v);\n}\n";
}

void EmitTopKCandHelpers(uint32_t num_keys, string &out) {
    out += "struct StageTopKBlockCand {\n"
           "    Word row_id;\n"
           "    Word keys[4];\n"
           "    Byte nulls[4];\n"
           "    Byte valid;\n"
           "    Byte _pad[3];\n"
           "};\n";
    out += "struct TopKSoaView {\n"
           "    Word* rid;\n"
           "    Word* k[" + to_string(num_keys) + "];\n"
           "    Byte* meta;\n"
           "};\n";
    out += "__device__ __forceinline__ bool topkLess(const TopKSoaView& a, uint32_t ia, const TopKSoaView& b, uint32_t ib) {\n"
           "    const Byte ma = a.meta[ia], mb = b.meta[ib];\n"
           "    const bool ea = (ma & 0x80u) != 0u, eb = (mb & 0x80u) != 0u;\n"
           "    if (ea != eb) return !ea;\n"
           "    if (ea) return false;\n";
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const string ks = to_string(k);
        out += "    { const uint32_t na = (ma >> " + ks + "u) & 1u, nb = (mb >> " + ks + "u) & 1u;\n"
               "      if (na != nb) return na < nb;\n"
               "      const Word ka = a.k[" + ks + "u][ia], kb = b.k[" + ks + "u][ib];\n"
               "      if (ka != kb) return ka < kb; }\n";
    }
    out += "    return a.rid[ia] < b.rid[ib];\n"
           "}\n";
    out += "__device__ __forceinline__ void topkCopy(const TopKSoaView& dst, uint32_t di, const TopKSoaView& src, uint32_t si) {\n"
           "    dst.rid[di] = src.rid[si];\n"
           "    dst.meta[di] = src.meta[si];\n";
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const string ks = to_string(k);
        out += "    dst.k[" + ks + "u][di] = src.k[" + ks + "u][si];\n";
    }
    out += "}\n";
    out += "__device__ __forceinline__ void topkSwap(const TopKSoaView& v, uint32_t i, uint32_t j) {\n"
           "    const Word tr = v.rid[i]; v.rid[i] = v.rid[j]; v.rid[j] = tr;\n"
           "    const Byte tm = v.meta[i]; v.meta[i] = v.meta[j]; v.meta[j] = tm;\n";
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const string ks = to_string(k);
        out += "    { const Word tk = v.k[" + ks + "u][i]; v.k[" + ks + "u][i] = v.k[" + ks + "u][j]; v.k[" + ks + "u][j] = tk; }\n";
    }
    out += "}\n";
    out += "__device__ __noinline__ void topkBitonicSortAsc(const TopKSoaView& v, uint32_t len, uint32_t tid) {\n"
           "    #pragma unroll 1\n"
           "    for (uint32_t k = 2u; k <= len; k <<= 1u) {\n"
           "        #pragma unroll 1\n"
           "        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {\n"
           "            if (tid < len) {\n"
           "                const uint32_t ixj = tid ^ j;\n"
           "                if (ixj > tid) {\n"
           "                    const bool asc = ((tid & k) == 0u);\n"
           "                    if (asc ? topkLess(v, ixj, v, tid) : topkLess(v, tid, v, ixj)) topkSwap(v, tid, ixj);\n"
           "                }\n"
           "            }\n"
           "            __syncthreads();\n"
           "        }\n"
           "    }\n"
           "}\n";
    out += "__device__ __noinline__ void topkBitonicMerge(const TopKSoaView& v, uint32_t base, uint32_t len, bool dir_asc, uint32_t tid) {\n"
           "    #pragma unroll 1\n"
           "    for (uint32_t j = len >> 1u; j > 0u; j >>= 1u) {\n"
           "        #pragma unroll 1\n"
           "        for (uint32_t i = tid; i < len; i += 256u) {\n"
           "            const uint32_t ixj = i ^ j;\n"
           "            if (ixj > i) {\n"
           "                const uint32_t p0 = base + i, p1 = base + ixj;\n"
           "                if (dir_asc ? topkLess(v, p1, v, p0) : topkLess(v, p0, v, p1)) topkSwap(v, p0, p1);\n"
           "            }\n"
           "        }\n"
           "        __syncthreads();\n"
           "    }\n"
           "}\n";
}

void EmitCommonTopKTilePrologue(const BrickEmitContext &ctx, bool has_in_filt, uint64_t tile_rows, string &out) {
    const string bar = ctx.dialect.BlockBarrier(), ts = to_string(tile_rows) + "ULL", am = (tile_rows >= 1024ULL) ? "15u" : "63u";
    out += "        if ((tile_iter & " + am + ") == 0u) {\n            " + bar + "\n            if (tid == 0u) {\n"
           "                uint32_t ab = (d_abort_flag && *reinterpret_cast<const volatile uint32_t*>(d_abort_flag)) ? 1u : 0u;\n"
           "                if (d_flags) ab |= *reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1]);\n"
           "                if (ab != 0u) s_stop = 1u;\n            }\n            " + bar + "\n            if (s_stop != 0u) { local_aborted = true; break; }\n        }\n";
    if (has_in_filt || ctx.use_comp_cache) out += "        const Word block_end = (block_row + " + ts + " < row_end) ? (block_row + " + ts + ") : row_end;\n";
    if (has_in_filt) out += "        if (d_in_filter) { const Word w0 = block_row >> 6u, we = (block_end + 63ULL) >> 6u; Word any_b = 0ULL;\n            #pragma unroll 1\n            for (Word w = w0; w < we; ++w) any_b |= d_in_filter[w]; if (any_b == 0ULL) continue; }\n";
    if (ctx.use_comp_cache) out += "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp);\n";
}

string AssembleTopKScatterKernel(const BrickEmitContext &ctx, const string &helpers, uint32_t min_blocks,
                                 const std::vector<string> &params, bool has_in_filt, uint64_t tile_rows,
                                 const string &decls, const string &block_setup,
                                 const string &tile_setup, const string &row_body, const string &block_finalize) {
    string k = helpers + ctx.dialect.KernelEntryHeader(ctx.entry_name, ctx.block_threads, min_blocks, params);
    if (ctx.ir.col_loads.Size() == 0u) k += "    (void)d_cols;\n";
    k += "    (void)d_consts;\n";
    if (!has_in_filt) k += "    (void)d_in_filter;\n";
    if (ctx.ir.num_string_preds == 0u) k += "    (void)d_string_preds;\n";
    k += decls + block_setup + "    uint32_t tile_iter = 0u;\n"
         "    for (Word block_row = row_begin; block_row < row_end; block_row += " + to_string(tile_rows) + "ULL, ++tile_iter) {\n"
         + tile_setup + row_body + "    }\n" + block_finalize + "}\n";
    return k;
}

bool EmitRowFiltersCommon(BrickEmitContext &ctx, bool has_in_filt, const string &indent, string &out, string &error_out) {
    if (has_in_filt) out += indent + "if (d_in_filter && !bitValid(d_in_filter, r)) { active = false; break; }\n";
    if (ctx.ir.sip_bloom.enabled != 0u && !HasExplicitSipClause(ctx.ir))
        if (!FilterBrick::EmitSipBloom(ctx, "active", indent, out)) { error_out = ctx.error; return false; }
    for (std::size_t fi = 0u; fi < ctx.ir.filters.size(); ++fi)
        if (!FilterBrick::EmitFilterClause(ctx, fi, "active", indent, out)) { error_out = ctx.error; return false; }
    return true;
}

bool EmitBlockTopKCore(BrickEmitContext &ctx, uint32_t &approx_smem_bytes_out, std::string &error_out) {
    if (ctx.dialect.Kind() != DialectKind::CUDA_HIP) { error_out = "BlockTopKSink: requires DialectKind::CUDA_HIP"; return false; }
    const StageIR &ir = ctx.ir; const auto &sink = ir.sink;
    if (sink.kind != StageKind::TOPN_BLOCK && !(sink.kind == StageKind::POST_AGG_FINALIZE && sink.post_agg_topk != 0u)) {
        error_out = "BlockTopKSink: requires TOPN_BLOCK or POST_AGG_FINALIZE(topk)"; return false;
    }
    const uint64_t k_eff64 = static_cast<uint64_t>(sink.limit_k) + static_cast<uint64_t>(sink.offset_m);
    if (k_eff64 > kStageMaxTopKBound) { error_out = "BlockTopKSink: limit_k + offset_m exceeds kStageMaxTopKBound (512)"; return false; }
    if (sink.num_order_keys == 0u || sink.num_order_keys > kStageMaxTopKKeys) { error_out = "BlockTopKSink: num_order_keys must be in 1..4"; return false; }

    bool need_f32 = false, need_f64 = false;
    for (uint32_t k = 0u; k < sink.num_order_keys; ++k) {
        const auto &ok = sink.order_keys[k];
        if (!IsTopKSupportedDType(ok.dtype)) { error_out = "BlockTopKSink: unsupported order key dtype " + to_string(ok.dtype) + " at key #" + to_string(k); return false; }
        if (ok.dtype == TENZZA_DTYPE_F32) { ctx.flags.order_key_f32 = true; need_f32 = true; }
        if (ok.dtype == TENZZA_DTYPE_F64) { ctx.flags.order_key_f64 = true; need_f64 = true; }
    }

    const uint32_t num_keys = sink.num_order_keys;
    const bool has_in_filt = (ir.has_input_filter_bitmask != 0u || sink.has_global_filter_bitmask != 0u);
    const bool use_1024 = (ctx.flags.comp_cfg.num_dfor == 0u);
    const uint64_t tile_rows = use_1024 ? 1024ULL : 256ULL;
    ctx.flags.block_chunk = true;
    if (has_in_filt) ctx.flags.bit_valid = true;

    uint32_t fixed_smem = 12u; string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &fixed_smem)) { error_out = ctx.error; return false; }
    if (ctx.use_comp_cache) fixed_smem += EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg);
    const uint32_t dyn_smem_est = PlanStageTopKSmem(num_keys, (k_eff64 > 0ULL) ? static_cast<uint32_t>(k_eff64) : kStageMaxTopKBound).dyn_smem_bytes;

    string helpers; EmitTopKOrderHelper(need_f32, need_f64, helpers); EmitTopKCandHelpers(num_keys, helpers);

    const string bar = ctx.dialect.BlockBarrier();
    string decls, block_setup, tile_setup, row_body, block_finalize;
    if (ctx.use_comp_cache) decls += "    " + ctx.dialect.SharedDecl("CompCache", "s_comp") + "\n";
    decls += "    extern __shared__ Word s_topk_dyn[];\n    " + ctx.dialect.SharedDecl("uint32_t", "s_stop") + "\n    " + ctx.dialect.SharedDecl("uint32_t", "s_tile_any", "[2]") + "\n" + in_decls;

    block_setup += "    const uint32_t tid = " + ctx.dialect.ThreadIdxX() + ";\n    const Word k_eff64 = Word(limit_k) + Word(offset_m);\n"
                   "    if (limit_k == 0u || k_eff64 == 0ULL || k_eff64 > 512ULL) {\n"
                   "        if (tid == 0u && d_block_counts) d_block_counts[" + ctx.dialect.BlockIdxX() + "] = 0u;\n"
                   "        if (tid == 0u && k_eff64 > 512ULL && d_flags) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + ";\n        return;\n    }\n"
                   "    const uint32_t k_eff = uint32_t(k_eff64);\n    uint32_t cap_m = 16u; while (cap_m < k_eff) cap_m <<= 1u;\n"
                   "    const uint32_t batch_b = (cap_m <= 256u) ? 256u : 128u, n_batches = " + string(use_1024 ? "4u" : "1u") + " * ((cap_m <= 256u) ? 1u : 2u);\n"
                   "    Word* s_best_rid = s_topk_dyn; Word* s_best_k_base = s_best_rid + cap_m; Word* s_tile_rid = s_best_k_base + " + to_string(num_keys) + "u * cap_m;\n"
                   "    Word* s_tile_k_base = s_tile_rid + batch_b; Byte* s_best_meta = reinterpret_cast<Byte*>(s_tile_k_base + " + to_string(num_keys) + "u * batch_b); Byte* s_tile_meta = s_best_meta + cap_m;\n"
                   "    TopKSoaView v_best{s_best_rid, {";
    for (uint32_t k = 0u; k < num_keys; ++k) block_setup += (k ? ", " : "") + string("s_best_k_base + ") + to_string(k) + "u * cap_m";
    block_setup += "}, s_best_meta};\n    TopKSoaView v_tile{s_tile_rid, {";
    for (uint32_t k = 0u; k < num_keys; ++k) block_setup += (k ? ", " : "") + string("s_tile_k_base + ") + to_string(k) + "u * batch_b";
    block_setup += "}, s_tile_meta};\n" + string(ctx.use_comp_cache ? "    initCompCache(s_comp);\n" : "") +
                   "    if (tid == 0u) { s_stop = 0u; s_tile_any[0] = 0u; s_tile_any[1] = 0u; }\n"
                   "    for (uint32_t i = tid; i < cap_m; i += 256u) { s_best_rid[i] = ~0ULL; s_best_meta[i] = Byte(0x80u);";
    for (uint32_t k = 0u; k < num_keys; ++k) block_setup += " v_best.k[" + to_string(k) + "u][i] = 0ULL;";
    block_setup += " }\n" + in_setup + "    " + bar + "\n" + in_reg_loads +
                   "    bool local_ovf = false, local_fb = false, local_aborted = false, thr_full = false;\n"
                   "    uint32_t any_phase = 0u; Byte thr_meta = Byte(0x80u); Word thr_rid = ~0ULL;\n";
    for (uint32_t k = 0u; k < num_keys; ++k) block_setup += "    Word thr_k" + to_string(k) + " = 0ULL;\n";
    block_setup += "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, " + to_string(tile_rows) + "ULL, row_begin, row_end);\n" +
                   string(ctx.use_comp_cache ? "    Word cached_fast_end = 0ULL;\n" : "");

    EmitCommonTopKTilePrologue(ctx, has_in_filt, tile_rows, tile_setup);

    string eval_params = "Word r, Byte& cand_meta", eval_args = "r, cand_meta";
    for (uint32_t k = 0u; k < num_keys; ++k) {
        eval_params += ", Word& cand_k" + to_string(k);
        eval_args += ", cand_k" + to_string(k);
    }
    string eval_body;
    ctx.row_var = "r"; ctx.in_row_do_loop = true;
    eval_body += "        bool active = (r < row_end) && !local_aborted; cand_meta = Byte(0x80u);\n        do {\n            if (!active) break;\n";
    if (!EmitRowFiltersCommon(ctx, has_in_filt, "            ", eval_body, error_out)) return false;
    bool later_can_fail[kStageMaxTopKKeys]{};
    for (uint32_t k = num_keys; k > 0u; --k)
        later_can_fail[k - 1u] = (k < num_keys) && (later_can_fail[k] || ctx.reg_can_fail[sink.order_keys[k].key_reg]);
    eval_body += "            cand_meta = Byte(0u);\n";
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const auto &ok = sink.order_keys[k]; const string ks = to_string(k), rn = "r" + to_string(ok.key_reg), bit_m = to_string(1u << k) + "u";
        if (!ComputeBrick::EmitExprCone(ctx, ok.key_reg, "            ", eval_body)) { error_out = ctx.error; return false; }
        if (ctx.reg_can_fail[ok.key_reg])
            eval_body += "            if (" + rn + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
        const string raw_ord = "encodeTopKOrder64(" + rn + ".value, " + to_string(ok.dtype) + ")", dir_ord = (ok.desc != 0u) ? ("(~(" + raw_ord + "))") : raw_ord;
        if (ok.nulls_first != 0u) eval_body += "            if (" + rn + ".valid) { cand_meta |= Byte(" + bit_m + "); cand_k" + ks + " = " + dir_ord + "; }\n";
        else eval_body += "            if (" + rn + ".valid) { cand_k" + ks + " = " + dir_ord + "; } else { cand_meta |= Byte(" + bit_m + "); }\n";
        if (k == 0u && num_keys > 1u && !later_can_fail[0])
            eval_body += "            if (thr_full) { const uint32_t _n0 = cand_meta & 1u, _t0 = thr_meta & 1u; if (_n0 > _t0 || (_n0 == _t0 && cand_k0 > thr_k0)) { active = false; break; } }\n";
    }
    eval_body += "            if (thr_full) {\n";
    if (num_keys == 1u) {
        eval_body += "                const uint32_t _na = cand_meta & 1u, _nb = thr_meta & 1u;\n"
                     "                if (!((_na != _nb) ? (_na < _nb) : ((cand_k0 != thr_k0) ? (cand_k0 < thr_k0) : (r < thr_rid)))) { active = false; break; }\n";
    } else {
        eval_body += "                bool _bt = false; do {\n";
        for (uint32_t k = 0u; k < num_keys; ++k) {
            const string ks = to_string(k);
            eval_body += "                    { const uint32_t _na = (cand_meta >> " + ks + "u) & 1u, _nb = (thr_meta >> " + ks + "u) & 1u; if (_na != _nb) { _bt = (_na < _nb); break; } if (cand_k" + ks + " != thr_k" + ks + ") { _bt = (cand_k" + ks + " < thr_k" + ks + "); break; } }\n";
        }
        eval_body += "                    _bt = (r < thr_rid); } while (false);\n                if (!_bt) { active = false; break; }\n";
    }
    eval_body += "            }\n        } while (false);\n        return active;\n";
    ctx.in_row_do_loop = false;
    block_setup += "    auto eval_row = [&](" + eval_params + ") -> bool {\n" + eval_body + "    };\n";

    const string sub_ind = "            ";
    if (use_1024) {
        row_body += "        uint32_t sb_mask = 0xFFu; bool pre_checked = false;\n"
                    "        if (thr_full && batch_b == 256u) {\n"
                    "            uint32_t _hm = 0u;\n            #pragma unroll\n"
                    "            for (uint32_t _u = 0u; _u < 4u; ++_u) {\n"
                    "                const Word _r = block_row + Word(_u) * 256ULL + Word(tid); Byte _cm = Byte(0x80u);";
        for (uint32_t k = 0u; k < num_keys; ++k) row_body += " Word _ck" + to_string(k) + " = 0ULL;";
        string pargs = "_r, _cm";
        for (uint32_t k = 0u; k < num_keys; ++k) pargs += ", _ck" + to_string(k);
        row_body += "\n                if (eval_row(" + pargs + ")) _hm |= (1u << _u);\n            }\n"
                    "            const uint32_t _ap = any_phase; any_phase ^= 1u;\n"
                    "            if (_hm != 0u) atomicOr(&s_tile_any[_ap], _hm);\n            " + bar + "\n"
                    "            sb_mask = s_tile_any[_ap];\n"
                    "            if (sb_mask == 0u) continue;\n"
                    "            " + bar + "\n            if (tid == 0u) s_tile_any[_ap] = 0u;\n            pre_checked = true;\n        }\n";
    }
    row_body += "        #pragma unroll 1\n        for (uint32_t sb = 0u; sb < n_batches; ++sb) {\n" +
                string(use_1024 ? "            if ((sb_mask & (1u << sb)) == 0u) continue;\n" : "") +
                "            const Word sub_base = block_row + Word(sb) * Word(batch_b); if (sub_base >= row_end) break;\n"
                "            const Word r = sub_base + Word(tid); const bool in_batch = (tid < batch_b); Byte cand_meta = Byte(0x80u);";
    for (uint32_t k = 0u; k < num_keys; ++k) row_body += " Word cand_k" + to_string(k) + " = 0ULL;";
    row_body += "\n" + sub_ind + "const bool active = in_batch && eval_row(" + eval_args + ");\n";
    if (use_1024) {
        row_body += sub_ind + "bool do_sort = pre_checked;\n" + sub_ind + "if (!pre_checked) {\n"
                    + sub_ind + "    const uint32_t _ap = any_phase; any_phase ^= 1u;\n"
                    + sub_ind + "    if (active) atomicOr(&s_tile_any[_ap], 1u);\n" + sub_ind + "    " + bar + "\n"
                    + sub_ind + "    do_sort = (s_tile_any[_ap] != 0u);\n"
                    + sub_ind + "    if (do_sort) { " + bar + " if (tid == 0u) s_tile_any[_ap] = 0u; }\n"
                    + sub_ind + "}\n" + sub_ind + "if (do_sort) {\n";
    } else {
        row_body += sub_ind + "const uint32_t _ap = any_phase; any_phase ^= 1u;\n"
                    + sub_ind + "if (active) atomicOr(&s_tile_any[_ap], 1u);\n" + sub_ind + bar + "\n"
                    + sub_ind + "if (s_tile_any[_ap] != 0u) {\n"
                    + sub_ind + "    " + bar + " if (tid == 0u) s_tile_any[_ap] = 0u;\n";
    }
    row_body += sub_ind + "    if (in_batch) { s_tile_rid[tid] = active ? r : ~0ULL; s_tile_meta[tid] = active ? cand_meta : Byte(0x80u);";
    for (uint32_t k = 0u; k < num_keys; ++k) row_body += " v_tile.k[" + to_string(k) + "u][tid] = active ? cand_k" + to_string(k) + " : 0ULL;";
    row_body += " }\n" + sub_ind + "    " + bar + "\n"
                + sub_ind + "    topkBitonicSortAsc(v_tile, batch_b, tid);\n"
                + sub_ind + "    if (cap_m <= 256u) {\n"
                + sub_ind + "        if (tid < cap_m) { const uint32_t bi = (cap_m - 1u) - tid; if (topkLess(v_tile, bi, v_best, tid)) topkCopy(v_best, tid, v_tile, bi); }\n"
                + sub_ind + "        " + bar + "\n" + sub_ind + "        topkBitonicMerge(v_best, 0u, cap_m, true, tid);\n"
                + sub_ind + "    } else {\n"
                + sub_ind + "        if (tid < 128u) { const uint32_t ai = 384u + tid, bi = 127u - tid; if (topkLess(v_tile, bi, v_best, ai)) topkCopy(v_best, ai, v_tile, bi); }\n"
                + sub_ind + "        " + bar + "\n" + sub_ind + "        topkBitonicMerge(v_best, 384u, 128u, false, tid);\n"
                + sub_ind + "        topkBitonicMerge(v_best, 256u, 256u, false, tid);\n"
                + sub_ind + "        topkBitonicMerge(v_best, 0u, 512u, true, tid);\n"
                + sub_ind + "    }\n"
                + sub_ind + "    thr_meta = s_best_meta[k_eff - 1u]; thr_full = ((thr_meta & 0x80u) == 0u);\n"
                + sub_ind + "    if (thr_full) { thr_rid = s_best_rid[k_eff - 1u];";
    for (uint32_t k = 0u; k < num_keys; ++k) row_body += " thr_k" + to_string(k) + " = v_best.k[" + to_string(k) + "u][k_eff - 1u];";
    row_body += " }\n" + sub_ind + "}\n        }\n";

    block_finalize += "    if (d_flags) { if (local_ovf) " + ctx.dialect.AtomicOrU32("&d_flags[0]", "1u") + "; if (local_fb) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + "; }\n    " + bar + "\n"
                      "    const Word out_base = Word(" + ctx.dialect.BlockIdxX() + ") * Word(k_eff);\n"
                      "    if (d_block_cands) {\n        for (uint32_t i = tid; i < k_eff; i += 256u) {\n"
                      "            StageTopKBlockCand c{}; const Byte m = s_best_meta[i];\n"
                      "            c.valid = ((m & 0x80u) == 0u) ? Byte(1u) : Byte(0u); c.row_id = c.valid ? s_best_rid[i] : 0ULL;\n";
    for (uint32_t k = 0u; k < 4u; ++k) {
        const string ks = to_string(k);
        if (k < num_keys) block_finalize += "            c.keys[" + ks + "u] = c.valid ? v_best.k[" + ks + "u][i] : 0ULL; c.nulls[" + ks + "u] = c.valid ? Byte((m >> " + ks + "u) & 1u) : Byte(0u);\n";
        else block_finalize += "            c.keys[" + ks + "u] = 0ULL; c.nulls[" + ks + "u] = Byte(0u);\n";
    }
    block_finalize += "            c._pad[0] = 0u; c._pad[1] = 0u; c._pad[2] = 0u; d_block_cands[out_base + Word(i)] = c;\n        }\n    }\n"
                      "    if (tid == 0u && d_block_counts) {\n        uint32_t cnt = 0u;\n        #pragma unroll 1\n"
                      "        for (uint32_t i = 0u; i < k_eff; ++i) { if ((s_best_meta[i] & 0x80u) != 0u) break; ++cnt; }\n"
                      "        d_block_counts[" + ctx.dialect.BlockIdxX() + "] = cnt;\n    }\n";

    std::vector<string> params = {
        ctx.dialect.ConstPtr("StageKernelCols") + " d_cols", ctx.dialect.ConstPtr("Word") + " d_consts",
        ctx.dialect.ConstPtr("Word") + " d_in_filter", "Word num_rows",
        ctx.dialect.GlobalPtr("StageTopKBlockCand") + " d_block_cands", ctx.dialect.GlobalPtr("uint32_t") + " d_block_counts",
        ctx.dialect.GlobalPtr("uint32_t") + " d_flags", ctx.dialect.ConstPtr("uint32_t") + " d_abort_flag",
        ctx.dialect.ConstPtr("Byte") + " d_string_preds", "uint32_t limit_k", "uint32_t offset_m"
    };
    const uint32_t min_blks = (num_keys <= 2u && !ctx.use_comp_cache && (fixed_smem + dyn_smem_est) <= 24576u) ? 4u
                            : (((fixed_smem + dyn_smem_est) <= 32768u) ? 2u : 1u);
    ctx.sections.custom_kernel_body = AssembleTopKScatterKernel(ctx, helpers, min_blks, params, has_in_filt, tile_rows, decls, block_setup, tile_setup, row_body, block_finalize);
    approx_smem_bytes_out = fixed_smem + dyn_smem_est;
    return true;
}

} // namespace

StageTopKSmemPlan PlanStageTopKSmem(uint32_t num_keys, uint32_t k_eff) noexcept {
    if (num_keys == 0u || num_keys > kStageMaxTopKKeys || k_eff == 0u || k_eff > kStageMaxTopKBound) return {};
    const uint32_t cap_m = NextPow2U32(k_eff < 16u ? 16u : k_eff), batch_b = (cap_m <= 256u) ? 256u : 128u;
    const uint32_t slots = cap_m + batch_b, words = slots * (1u + num_keys) + ((slots + 7u) >> 3u);
    return {k_eff, cap_m, batch_b, ((words * 8u) + 15u) & ~15u};
}

bool EmitBlockTopKSink(BrickEmitContext &ctx, uint32_t &approx_smem_bytes_out, std::string &error_out) {
    if (ctx.ir.sink.kind != StageKind::TOPN_BLOCK) { error_out = "BlockTopKSink: requires StageKind::TOPN_BLOCK"; return false; }
    return EmitBlockTopKCore(ctx, approx_smem_bytes_out, error_out);
}

bool EmitPostAggFinalizeSink(BrickEmitContext &ctx, uint32_t &approx_smem_bytes_out, std::string &error_out) {
    if (ctx.dialect.Kind() != DialectKind::CUDA_HIP) { error_out = "PostAggFinalizeSink: requires DialectKind::CUDA_HIP"; return false; }
    const StageIR &ir = ctx.ir; const auto &sink = ir.sink;
    if (sink.kind != StageKind::POST_AGG_FINALIZE) { error_out = "PostAggFinalizeSink: requires StageKind::POST_AGG_FINALIZE"; return false; }
    if (sink.post_agg_topk != 0u) return EmitBlockTopKCore(ctx, approx_smem_bytes_out, error_out);
    if (sink.num_project_cols == 0u || sink.num_project_cols > kStageMaxProjectCols) { error_out = "PostAggFinalizeSink: num_project_cols must be in 1..16"; return false; }

    const bool has_in_filt = (ir.has_input_filter_bitmask != 0u || sink.has_global_filter_bitmask != 0u);
    ctx.flags.project_out_struct = ctx.flags.block_chunk = ctx.flags.atomic_u64 = true;
    if (has_in_filt) ctx.flags.bit_valid = true;
    for (uint8_t p = 0u; p < sink.num_project_cols; ++p) if (sink.project_dtypes[p] == TENZZA_DTYPE_I128) ctx.flags.wide = true;

    uint32_t smem_bytes = 40u; string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &smem_bytes)) { error_out = ctx.error; return false; }
    if (ctx.use_comp_cache) smem_bytes += EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg);

    const string bar = ctx.dialect.BlockBarrier();
    string helpers = R"rtc(__device__ __forceinline__ uint32_t blockCompactSlot(uint32_t* s_wcnt, uint32_t* s_base, bool active, uint32_t tid, uint32_t* d_out_count) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)
    const uint32_t ws = uint32_t(warpSize), lane = tid & (ws - 1u), wid = tid / ws, nwarps = 256u / ws;
    const unsigned long long wm = __ballot(active ? 1 : 0), lmask = (lane == 0u) ? 0ULL : ((1ULL << lane) - 1ULL);
    const uint32_t loff = uint32_t(__popcll(wm & lmask)); if (lane == 0u) s_wcnt[wid] = uint32_t(__popcll(wm));
#else
    const uint32_t lane = tid & 31u, wid = tid >> 5u, nwarps = 8u;
    const uint32_t wm = __ballot_sync(~0u, active ? 1 : 0), loff = uint32_t(__popc(wm & ((1u << lane) - 1u)));
    if (lane == 0u) s_wcnt[wid] = uint32_t(__popc(wm));
#endif
    __syncthreads();
    if (tid == 0u) { uint32_t tot = 0u; for (uint32_t w = 0u; w < nwarps; ++w) { const uint32_t c = s_wcnt[w]; s_wcnt[w] = tot; tot += c; } *s_base = (tot > 0u && d_out_count) ? atomicAdd(d_out_count, tot) : 0u; }
    __syncthreads(); const uint32_t pos = *s_base + s_wcnt[wid] + loff; __syncthreads(); return pos;
}
)rtc";

    string decls, block_setup, tile_setup, row_body, block_finalize;
    if (ctx.use_comp_cache) decls += "    " + ctx.dialect.SharedDecl("CompCache", "s_comp") + "\n";
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_wcnt", "[8]") + "\n    " + ctx.dialect.SharedDecl("uint32_t", "s_base_slot") + "\n    " + ctx.dialect.SharedDecl("uint32_t", "s_stop") + "\n" + in_decls;

    block_setup += "    const uint32_t tid = " + ctx.dialect.ThreadIdxX() + ";\n    if (!d_out_count) { if (tid == 0u && d_flags) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + "; return; }\n" +
                   string(ctx.use_comp_cache ? "    initCompCache(s_comp);\n" : "") + "    if (tid == 0u) { s_stop = 0u; s_base_slot = 0u; }\n" + in_setup + "    " + bar + "\n" + in_reg_loads +
                   "    bool local_ovf = false, local_fb = false, local_any_null = false, local_aborted = false;\n    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, 256ULL, row_begin, row_end);\n" +
                   string(ctx.use_comp_cache ? "    Word cached_fast_end = 0ULL;\n" : "");
    EmitCommonTopKTilePrologue(ctx, has_in_filt, 256ULL, tile_setup);

    ctx.row_var = "r"; ctx.in_row_do_loop = true;
    row_body += "        const Word r = block_row + Word(tid); bool active = (r < row_end) && !local_aborted;\n";
    for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
        const int32_t pdt = sink.project_dtypes[p]; const string ps = to_string(p), ty = (pdt == TENZZA_DTYPE_I128) ? "Wide" : ctx.dialect.ScalarTypeName(pdt);
        row_body += "        " + ty + " out" + ps + "_v = " + (pdt == TENZZA_DTYPE_I128 ? "Wide(0)" : ("static_cast<" + ty + ">(0)")) + "; Byte out" + ps + "_ok = Byte(0);\n";
    }
    row_body += "        do {\n            if (!active) break;\n";
    if (!EmitRowFiltersCommon(ctx, has_in_filt, "            ", row_body, error_out)) return false;
    for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
        if (!ComputeBrick::EmitExprCone(ctx, sink.project_regs[p], "            ", row_body)) { error_out = ctx.error; return false; }
        const uint8_t pr = sink.project_regs[p];
        if (ctx.reg_can_fail[pr]) row_body += "            if (r" + to_string(pr) + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
    }
    for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
        const string ps = to_string(p), rn = "r" + to_string(sink.project_regs[p]);
        row_body += "            out" + ps + "_ok = " + rn + ".valid ? Byte(1) : Byte(0); if (" + rn + ".valid) out" + ps + "_v = " + rn + ".value;\n";
    }
    row_body += "        } while (false);\n"; ctx.in_row_do_loop = false;

    row_body += "        const uint32_t pos = blockCompactSlot(s_wcnt, &s_base_slot, active, tid, d_out_count);\n"
                "        if (active) {\n            if (Word(pos) >= out_cap) { local_fb = true; local_aborted = true; } else {\n                if (d_out_rids) d_out_rids[pos] = r;\n                if (d_outs) {\n";
    for (uint8_t p = 0u; p < sink.num_project_cols; ++p) {
        const string ps = to_string(p); const int32_t pdt = sink.project_dtypes[p];
        row_body += (pdt == TENZZA_DTYPE_I128) ? ("                    storeWideRaw(d_outs[" + ps + "u].data, Word(pos), out" + ps + "_v);\n")
                                               : ("                    static_cast<" + ctx.dialect.ScalarTypeName(pdt) + "*>(d_outs[" + ps + "u].data)[pos] = out" + ps + "_v;\n");
        row_body += "                    if (d_outs[" + ps + "u].valid_u8) d_outs[" + ps + "u].valid_u8[pos] = out" + ps + "_ok;\n"
                    "                    if (d_outs[" + ps + "u].valid_bits && out" + ps + "_ok) atomicOrU64(&d_outs[" + ps + "u].valid_bits[Word(pos) >> 6u], 1ULL << (Word(pos) & 63u));\n"
                    "                    if (!out" + ps + "_ok) local_any_null = true;\n";
    }
    row_body += "                }\n            }\n        }\n";
    block_finalize += "    if (d_flags) { if (local_ovf) " + ctx.dialect.AtomicOrU32("&d_flags[0]", "1u") + "; if (local_fb) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + "; if (local_any_null) " + ctx.dialect.AtomicOrU32("&d_flags[2]", "1u") + "; }\n";

    std::vector<string> params = {
        ctx.dialect.ConstPtr("StageKernelCols") + " d_cols", ctx.dialect.ConstPtr("Word") + " d_consts",
        ctx.dialect.ConstPtr("Word") + " d_in_filter", "Word num_rows", ctx.dialect.ConstPtr("ProjectOutArg") + " d_outs",
        ctx.dialect.GlobalPtr("Word") + " d_out_rids", ctx.dialect.GlobalPtr("uint32_t") + " d_out_count", "Word out_cap",
        ctx.dialect.GlobalPtr("uint32_t") + " d_flags", ctx.dialect.ConstPtr("uint32_t") + " d_abort_flag", ctx.dialect.ConstPtr("Byte") + " d_string_preds"
    };
    ctx.sections.custom_kernel_body = AssembleTopKScatterKernel(ctx, helpers, (ctx.num_comp_cols > 4u) ? 2u : 4u, params, has_in_filt, 256ULL, decls, block_setup, tile_setup, row_body, block_finalize);
    approx_smem_bytes_out = smem_bytes;
    return true;
}

bool EmitRadixScatterSink(BrickEmitContext &ctx, uint32_t &approx_smem_bytes_out, std::string &error_out) {
    if (ctx.dialect.Kind() != DialectKind::CUDA_HIP) { error_out = "RadixScatterSink: requires DialectKind::CUDA_HIP"; return false; }
    const StageIR &ir = ctx.ir; const auto &sink = ir.sink;
    if (sink.kind != StageKind::RADIX_SCATTER) { error_out = "RadixScatterSink: requires StageKind::RADIX_SCATTER"; return false; }
    if (sink.num_hash_keys == 0u || sink.num_hash_keys > kStageMaxKeys) { error_out = "RadixScatterSink: num_hash_keys must be in 1..8"; return false; }
    if (sink.num_radix_bits == 0u || sink.num_radix_bits > kStageMaxRadixBits) { error_out = "RadixScatterSink: num_radix_bits must be in 1..10"; return false; }

    const uint32_t num_buckets = 1u << sink.num_radix_bits, bucket_mask = num_buckets - 1u;
    const bool has_in_filt = (ir.has_input_filter_bitmask != 0u || sink.has_global_filter_bitmask != 0u);
    ctx.flags.block_chunk = ctx.flags.hash64 = true;
    if (has_in_filt) ctx.flags.bit_valid = true;

    for (uint32_t k = 0u; k < sink.num_hash_keys; ++k) {
        const uint8_t reg = sink.hash_key_regs[k];
        if (reg >= kStageMaxRegs || ctx.reg_dtype[reg] < 0) { error_out = "RadixScatterSink: undefined hash_key_reg #" + to_string(k); return false; }
        const int32_t dt = ctx.reg_dtype[reg];
        if (!IsScatterSupportedDType(dt)) { error_out = "RadixScatterSink: unsupported hash key dtype " + to_string(dt) + " at key #" + to_string(k); return false; }
        if (dt == TENZZA_DTYPE_F32) ctx.flags.order_key_f32 = true;
        if (dt == TENZZA_DTYPE_F64) ctx.flags.order_key_f64 = true;
        if (dt == TENZZA_DTYPE_I128) ctx.flags.wide = true;
    }

    uint32_t smem_bytes = num_buckets * 4u + 4u; string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &smem_bytes)) { error_out = ctx.error; return false; }
    if (ctx.use_comp_cache) smem_bytes += EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg);

    const string bar = ctx.dialect.BlockBarrier();
    string decls, block_setup, tile_setup, row_body, block_finalize;
    if (ctx.use_comp_cache) decls += "    " + ctx.dialect.SharedDecl("CompCache", "s_comp") + "\n";
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_buck", "[" + to_string(num_buckets) + "]") + "\n    " + ctx.dialect.SharedDecl("uint32_t", "s_stop") + "\n" + in_decls;

    block_setup += "    const uint32_t tid = " + ctx.dialect.ThreadIdxX() + ";\n"
                   "    if (pass_mode > 1u || num_rows > 0xFFFFFFFFULL || (pass_mode == 0u && !d_block_hist) || (pass_mode == 1u && !d_block_offsets)) {\n"
                   "        if (tid == 0u && d_flags) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + ";\n        return;\n    }\n" +
                   string(ctx.use_comp_cache ? "    initCompCache(s_comp);\n" : "") + "    if (tid == 0u) s_stop = 0u;\n"
                   "    const Word bbase = Word(" + ctx.dialect.BlockIdxX() + ") * " + to_string(num_buckets) + "ULL;\n"
                   "    if (pass_mode == 0u) { for (uint32_t b = tid; b < " + to_string(num_buckets) + "u; b += 256u) s_buck[b] = 0u; }\n"
                   "    else { for (uint32_t b = tid; b < " + to_string(num_buckets) + "u; b += 256u) s_buck[b] = d_block_offsets[bbase + Word(b)]; }\n" +
                   in_setup + "    " + bar + "\n" + in_reg_loads +
                   "    bool local_ovf = false, local_fb = false, local_aborted = false;\n    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, 256ULL, row_begin, row_end);\n" +
                   string(ctx.use_comp_cache ? "    Word cached_fast_end = 0ULL;\n" : "");
    EmitCommonTopKTilePrologue(ctx, has_in_filt, 256ULL, tile_setup);

    ctx.row_var = "r"; ctx.in_row_do_loop = true;
    row_body += "        const Word r = block_row + tid; bool active = (r < row_end) && !local_aborted;\n        do {\n            if (!active) break;\n";
    if (!EmitRowFiltersCommon(ctx, has_in_filt, "            ", row_body, error_out)) return false;

    row_body += "            Word h = 0x243F6A8885A308D3ULL;\n";
    for (uint32_t k = 0u; k < sink.num_hash_keys; ++k) {
        const uint8_t reg = sink.hash_key_regs[k]; const int32_t dt = ctx.reg_dtype[reg];
        if (!ComputeBrick::EmitExprCone(ctx, reg, "            ", row_body)) { error_out = ctx.error; return false; }
        const string rn = "r" + to_string(reg);
        row_body += "            if (" + rn + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
        const string kh_val = IsSignedIntDType(dt) ? ("splitMix64(Word(Int(" + rn + ".value)))")
            : (IsUnsignedIntDType(dt) ? ("splitMix64(Word(" + rn + ".value))")
            : (dt == TENZZA_DTYPE_BOOL ? ("splitMix64((" + rn + ".value != 0u) ? 1ULL : 0ULL)")
            : (dt == TENZZA_DTYPE_F32 ? ("splitMix64(Word(floatOrderKey(" + rn + ".value)))")
            : (dt == TENZZA_DTYPE_F64 ? ("splitMix64(doubleOrderKey(" + rn + ".value))")
            : ("combineHash64(splitMix64(Word(Bits(" + rn + ".value))), splitMix64(Word(Bits(" + rn + ".value) >> 64u)))")))));
        row_body += "            h = combineHash64(h, " + rn + ".valid ? (" + kh_val + ") : (0xD1B54A32D192ED03ULL ^ " + to_string(k) + "ULL));\n";
    }
    row_body += "            const uint32_t bucket = uint32_t(h & " + to_string(bucket_mask) + "ULL);\n"
                "            if (pass_mode == 0u) { atomicAdd(&s_buck[bucket], 1u); } else { const uint32_t pos = atomicAdd(&s_buck[bucket], 1u); if (d_out_rids) d_out_rids[pos] = r; if (d_out_hashes) d_out_hashes[pos] = h; }\n"
                "        } while (false);\n";
    ctx.in_row_do_loop = false;

    block_finalize += "    if (d_flags) { if (local_ovf) " + ctx.dialect.AtomicOrU32("&d_flags[0]", "1u") + "; if (local_fb) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + "; }\n    " + bar + "\n"
                      "    if (pass_mode == 0u && d_block_hist) { for (uint32_t b = tid; b < " + to_string(num_buckets) + "u; b += 256u) d_block_hist[bbase + Word(b)] = s_buck[b]; }\n";

    std::vector<string> params = {
        ctx.dialect.ConstPtr("StageKernelCols") + " d_cols", ctx.dialect.ConstPtr("Word") + " d_consts", ctx.dialect.ConstPtr("Word") + " d_in_filter",
        "Word num_rows", "uint32_t pass_mode", ctx.dialect.GlobalPtr("uint32_t") + " d_block_hist", ctx.dialect.ConstPtr("uint32_t") + " d_block_offsets",
        ctx.dialect.GlobalPtr("Word") + " d_out_rids", ctx.dialect.GlobalPtr("Word") + " d_out_hashes", ctx.dialect.GlobalPtr("uint32_t") + " d_flags",
        ctx.dialect.ConstPtr("uint32_t") + " d_abort_flag", ctx.dialect.ConstPtr("Byte") + " d_string_preds"
    };
    ctx.sections.custom_kernel_body = AssembleTopKScatterKernel(ctx, "", (ctx.num_comp_cols > 4u) ? 2u : 4u, params, has_in_filt, 256ULL, decls, block_setup, tile_setup, row_body, block_finalize);
    approx_smem_bytes_out = smem_bytes;
    return true;
}

void RegisterAllStageSinkEmitters(StageEmitter &emitter) {
    RegisterAggStageSinkEmitters(emitter);
    emitter.RegisterSinkEmitter(StageKind::TOPN_BLOCK, EmitBlockTopKSink);
    emitter.RegisterSinkEmitter(StageKind::RADIX_SCATTER, EmitRadixScatterSink);
    emitter.RegisterSinkEmitter(StageKind::POST_AGG_FINALIZE, EmitPostAggFinalizeSink);
}

} // namespace tenzza::jit
