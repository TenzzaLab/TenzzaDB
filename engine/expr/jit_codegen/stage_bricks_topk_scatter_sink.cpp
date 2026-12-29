// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 BlockTopKSink and RadixScatterSink Bricks for Modular StageIR JIT,
// plus RegisterAllStageSinkEmitters(). Zero CUDA/HIP/Metal runtime headers.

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

constexpr bool IsSignedIntDType(int32_t dt) noexcept {
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64;
}

constexpr bool IsUnsignedIntDType(int32_t dt) noexcept {
    return dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U64;
}

constexpr bool IsFloatDType(int32_t dt) noexcept {
    return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}

constexpr bool IsTopKSupportedDType(int32_t dt) noexcept {
    return IsSignedIntDType(dt) || IsUnsignedIntDType(dt) || IsFloatDType(dt) ||
           dt == TENZZA_DTYPE_BOOL;
}

constexpr bool IsScatterSupportedDType(int32_t dt) noexcept {
    return IsTopKSupportedDType(dt) || dt == TENZZA_DTYPE_I128;
}

uint32_t NextPow2U32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    --v;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    return v + 1u;
}

uint32_t EstimateCompCacheSmemBytes(const StageCompEmitConfig &cfg) noexcept {
    if (cfg.smem_comp == 0u) return 0u;
    uint32_t bytes = cfg.smem_comp * 96u + 32u;
    if (cfg.need_rle) {
        const uint32_t slots = (cfg.smem_comp < 3u) ? cfg.smem_comp : 3u;
        bytes += slots * 512u * 10u + cfg.smem_comp * 24u + 32u;
    }
    return bytes;
}

bool HasExplicitSipClause(const StageIR &ir) noexcept {
    for (const auto &f : ir.filters) {
        if (static_cast<StageFilterKind>(f.kind) == StageFilterKind::SIP_BLOOM) return true;
    }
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

bool EmitRowFiltersCommon(BrickEmitContext &ctx,
                          bool has_in_filt,
                          const string &indent,
                          string &out,
                          string &error_out) {
    if (has_in_filt) {
        out += indent + "if (d_in_filter && !bitValid(d_in_filter, r)) { active = false; break; }\n";
    }
    if (ctx.ir.sip_bloom.enabled != 0u && !HasExplicitSipClause(ctx.ir)) {
        if (!FilterBrick::EmitSipBloom(ctx, "active", indent, out)) {
            error_out = ctx.error;
            return false;
        }
    }
    for (std::size_t fi = 0u; fi < ctx.ir.filters.size(); ++fi) {
        if (!FilterBrick::EmitFilterClause(ctx, fi, "active", indent, out)) {
            error_out = ctx.error;
            return false;
        }
    }
    return true;
}

} // namespace

bool EmitBlockTopKSink(BrickEmitContext &ctx,
                       uint32_t &approx_smem_bytes_out,
                       std::string &error_out) {
    if (ctx.dialect.Kind() != DialectKind::CUDA_HIP) {
        error_out = "BlockTopKSink: requires DialectKind::CUDA_HIP";
        return false;
    }
    const StageIR &ir = ctx.ir;
    const auto &sink = ir.sink;
    if (sink.kind != StageKind::TOPN_BLOCK) {
        error_out = "BlockTopKSink: requires StageKind::TOPN_BLOCK";
        return false;
    }
    const uint64_t k_eff64 = static_cast<uint64_t>(sink.limit_k) + static_cast<uint64_t>(sink.offset_m);
    if (k_eff64 > kStageMaxTopKBound) {
        error_out = "BlockTopKSink: limit_k + offset_m exceeds kStageMaxTopKBound (512)";
        return false;
    }
    if (sink.num_order_keys == 0u || sink.num_order_keys > kStageMaxTopKKeys) {
        error_out = "BlockTopKSink: num_order_keys must be in 1..4";
        return false;
    }

    bool need_f32 = false, need_f64 = false;
    for (uint32_t k = 0u; k < sink.num_order_keys; ++k) {
        const auto &ok = sink.order_keys[k];
        if (!IsTopKSupportedDType(ok.dtype)) {
            error_out = "BlockTopKSink: unsupported order key dtype " + to_string(ok.dtype) +
                        " at key #" + to_string(k);
            return false;
        }
        if (ok.dtype == TENZZA_DTYPE_F32) { ctx.flags.order_key_f32 = true; need_f32 = true; }
        if (ok.dtype == TENZZA_DTYPE_F64) { ctx.flags.order_key_f64 = true; need_f64 = true; }
    }

    const uint32_t k_eff = static_cast<uint32_t>(k_eff64);
    const uint32_t num_keys = sink.num_order_keys;
    const bool has_in_filt = (ir.has_input_filter_bitmask != 0u || sink.has_global_filter_bitmask != 0u);
    ctx.flags.block_chunk = true;
    if (has_in_filt) ctx.flags.bit_valid = true;

    std::vector<string> params = {
        ctx.dialect.ConstPtr("StageKernelCols") + " d_cols",
        ctx.dialect.ConstPtr("Word") + " d_consts",
        ctx.dialect.ConstPtr("Word") + " d_in_filter",
        "Word num_rows",
        ctx.dialect.GlobalPtr("StageTopKBlockCand") + " d_block_cands",
        ctx.dialect.GlobalPtr("uint32_t") + " d_block_counts",
        ctx.dialect.GlobalPtr("uint32_t") + " d_flags",
        ctx.dialect.ConstPtr("uint32_t") + " d_abort_flag",
        ctx.dialect.ConstPtr("Byte") + " d_string_preds"
    };

    if (k_eff == 0u) {
        string helpers;
        EmitTopKCandHelpers(num_keys, helpers);
        string kbody = helpers + ctx.dialect.KernelEntryHeader(ctx.entry_name, ctx.block_threads, 2u, params);
        kbody += "    (void)d_cols; (void)d_consts; (void)d_in_filter; (void)num_rows;\n"
                 "    (void)d_block_cands; (void)d_flags; (void)d_abort_flag; (void)d_string_preds;\n"
                 "    if (" + ctx.dialect.ThreadIdxX() + " == 0u && d_block_counts) d_block_counts[" +
                 ctx.dialect.BlockIdxX() + "] = 0u;\n}\n";
        ctx.sections.custom_kernel_body = std::move(kbody);
        approx_smem_bytes_out = 0u;
        return true;
    }

    const uint32_t cap_m = NextPow2U32(k_eff < 16u ? 16u : k_eff); // 16..512
    const uint32_t batch_b = (cap_m <= 256u) ? 256u : 128u;        // 256 or 128 (so cap_m + batch_b <= 640)
    const uint32_t sub_batches = 256u / batch_b;                   // 1 or 2

    uint32_t smem_bytes = 8u;
    string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &smem_bytes)) {
        error_out = ctx.error;
        return false;
    }
    if (ctx.use_comp_cache) {
        smem_bytes += EstimateCompCacheSmemBytes(ctx.flags.comp_cfg);
    }
    const uint32_t per_slot_b = 8u + 8u * num_keys + 1u;
    smem_bytes += (cap_m + batch_b) * per_slot_b + 32u;

    string helpers;
    EmitTopKOrderHelper(need_f32, need_f64, helpers);
    EmitTopKCandHelpers(num_keys, helpers);

    const string bar = ctx.dialect.BlockBarrier();
    string decls, block_setup, tile_setup, row_body, block_finalize;
    if (ctx.use_comp_cache) {
        decls += "    " + ctx.dialect.SharedDecl("CompCache", "s_comp") + "\n";
    }
    decls += "    " + ctx.dialect.SharedDecl("Word", "s_best_rid", "[" + to_string(cap_m) + "]") + "\n";
    decls += "    " + ctx.dialect.SharedDecl("Word", "s_best_k", "[" + to_string(num_keys) + "][" + to_string(cap_m) + "]") + "\n";
    decls += "    " + ctx.dialect.SharedDecl("Byte", "s_best_meta", "[" + to_string(cap_m) + "]") + "\n";
    decls += "    " + ctx.dialect.SharedDecl("Word", "s_tile_rid", "[" + to_string(batch_b) + "]") + "\n";
    decls += "    " + ctx.dialect.SharedDecl("Word", "s_tile_k", "[" + to_string(num_keys) + "][" + to_string(batch_b) + "]") + "\n";
    decls += "    " + ctx.dialect.SharedDecl("Byte", "s_tile_meta", "[" + to_string(batch_b) + "]") + "\n";
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_stop") + "\n";
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_tile_any") + "\n";
    decls += in_decls;

    block_setup += "    const uint32_t tid = " + ctx.dialect.ThreadIdxX() + ";\n";
    if (ctx.use_comp_cache) block_setup += "    initCompCache(s_comp);\n";
    block_setup += "    if (tid == 0u) { s_stop = 0u; s_tile_any = 0u; }\n";
    block_setup += "    for (uint32_t i = tid; i < " + to_string(cap_m) + "u; i += 256u) { s_best_rid[i] = ~0ULL; s_best_meta[i] = Byte(0x80u);";
    for (uint32_t k = 0u; k < num_keys; ++k) {
        block_setup += " s_best_k[" + to_string(k) + "u][i] = 0ULL;";
    }
    block_setup += " }\n";
    block_setup += in_setup;
    block_setup += "    " + bar + "\n";
    block_setup += in_reg_loads;
    block_setup += "    TopKSoaView v_best{s_best_rid, {";
    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (k > 0u) block_setup += ", ";
        block_setup += "s_best_k[" + to_string(k) + "u]";
    }
    block_setup += "}, s_best_meta};\n";
    block_setup += "    TopKSoaView v_tile{s_tile_rid, {";
    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (k > 0u) block_setup += ", ";
        block_setup += "s_tile_k[" + to_string(k) + "u]";
    }
    block_setup += "}, s_tile_meta};\n";
    block_setup += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n";
    block_setup += "    Word row_begin = 0ULL, row_end = 0ULL;\n";
    block_setup += "    computeBlockChunk(num_rows, 256ULL, row_begin, row_end);\n";
    if (ctx.use_comp_cache) block_setup += "    Word cached_fast_end = 0ULL;\n";

    // Block-uniform tile prologue
    tile_setup += "        if ((tile_iter & 15u) == 0u) {\n";
    tile_setup += "            " + bar + "\n";
    tile_setup += "            if (tid == 0u) {\n";
    tile_setup += "                uint32_t ab = (d_abort_flag && *reinterpret_cast<const volatile uint32_t*>(d_abort_flag)) ? 1u : 0u;\n";
    tile_setup += "                if (d_flags) ab |= *reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1]);\n";
    tile_setup += "                if (ab != 0u) s_stop = 1u;\n";
    tile_setup += "            }\n";
    tile_setup += "            " + bar + "\n";
    tile_setup += "            if (s_stop != 0u) { local_aborted = true; break; }\n";
    tile_setup += "        }\n";
    tile_setup += "        const Word block_end = (block_row + 256ULL < row_end) ? (block_row + 256ULL) : row_end;\n";
    if (has_in_filt) {
        tile_setup += "        if (d_in_filter) {\n";
        tile_setup += "            const Word w0 = block_row >> 6u, we = (block_end + 63ULL) >> 6u;\n";
        tile_setup += "            Word any_b = 0ULL;\n";
        tile_setup += "            #pragma unroll 1\n";
        tile_setup += "            for (Word w = w0; w < we; ++w) any_b |= d_in_filter[w];\n";
        tile_setup += "            if (any_b == 0ULL) continue;\n";
        tile_setup += "        }\n";
    }
    if (ctx.use_comp_cache) {
        tile_setup += "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp);\n";
    }

    // Per-sub-batch evaluation + block-uniform bitonic sort & Top-K merge
    const string sub_ind = (sub_batches > 1u) ? "            " : "        ";
    if (sub_batches > 1u) {
        row_body += "        #pragma unroll 1\n";
        row_body += "        for (uint32_t sb = 0u; sb < " + to_string(sub_batches) + "u; ++sb) {\n";
        row_body += "            const Word r = block_row + Word(sb) * " + to_string(batch_b) + "ULL + Word(tid);\n";
        row_body += "            const bool in_batch = (tid < " + to_string(batch_b) + "u);\n";
    } else {
        row_body += "        const Word r = block_row + Word(tid);\n";
        row_body += "        const bool in_batch = true;\n";
    }
    row_body += sub_ind + "if (tid == 0u) s_tile_any = 0u;\n";
    row_body += sub_ind + bar + "\n";
    row_body += sub_ind + "bool active = in_batch && (r < row_end) && !local_aborted;\n";
    row_body += sub_ind + "Byte cand_meta = Byte(0x80u);\n";
    for (uint32_t k = 0u; k < num_keys; ++k) {
        row_body += sub_ind + "Word cand_k" + to_string(k) + " = 0ULL;\n";
    }

    ctx.row_var = "r";
    ctx.in_row_do_loop = true;
    row_body += sub_ind + "do {\n";
    row_body += sub_ind + "    if (!active) break;\n";
    if (!EmitRowFiltersCommon(ctx, has_in_filt, sub_ind + "    ", row_body, error_out)) return false;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const auto &ok = sink.order_keys[k];
        if (!ComputeBrick::EmitExprCone(ctx, ok.key_reg, sub_ind + "    ", row_body)) {
            error_out = ctx.error;
            return false;
        }
        const string rn = "r" + to_string(ok.key_reg);
        row_body += sub_ind + "    if (" + rn + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
    }
    row_body += sub_ind + "    cand_meta = Byte(0u);\n";
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const auto &ok = sink.order_keys[k];
        const string ks = to_string(k);
        const string rn = "r" + to_string(ok.key_reg);
        const string bit_m = to_string(1u << k) + "u";
        const string raw_ord = "encodeTopKOrder64(" + rn + ".value, " + to_string(ok.dtype) + ")";
        const string dir_ord = (ok.desc != 0u) ? ("(~(" + raw_ord + "))") : raw_ord;
        if (ok.nulls_first != 0u) {
            row_body += sub_ind + "    if (" + rn + ".valid) { cand_meta |= Byte(" + bit_m + "); cand_k" + ks + " = " + dir_ord + "; }\n";
        } else {
            row_body += sub_ind + "    if (" + rn + ".valid) { cand_k" + ks + " = " + dir_ord + "; } else { cand_meta |= Byte(" + bit_m + "); }\n";
        }
    }
    row_body += sub_ind + "} while (false);\n";
    ctx.in_row_do_loop = false;

    row_body += sub_ind + "if (in_batch) {\n";
    row_body += sub_ind + "    s_tile_rid[tid] = active ? r : ~0ULL;\n";
    row_body += sub_ind + "    s_tile_meta[tid] = active ? cand_meta : Byte(0x80u);\n";
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const string ks = to_string(k);
        row_body += sub_ind + "    s_tile_k[" + ks + "u][tid] = active ? cand_k" + ks + " : 0ULL;\n";
    }
    row_body += sub_ind + "    if (active) atomicOr(&s_tile_any, 1u);\n";
    row_body += sub_ind + "}\n";
    row_body += sub_ind + bar + "\n";

    // Block-uniform bitonic sort of tile batch + Batcher Top-K merge into s_best[0..cap_m-1]
    row_body += sub_ind + "if (s_tile_any != 0u) {\n";
    row_body += sub_ind + "    topkBitonicSortAsc(v_tile, " + to_string(batch_b) + "u, tid);\n";
    if (cap_m <= 256u) {
        row_body += sub_ind + "    if (tid < " + to_string(cap_m) + "u) {\n";
        row_body += sub_ind + "        const uint32_t bi = " + to_string(cap_m - 1u) + "u - tid;\n";
        row_body += sub_ind + "        if (topkLess(v_tile, bi, v_best, tid)) topkCopy(v_best, tid, v_tile, bi);\n";
        row_body += sub_ind + "    }\n";
        row_body += sub_ind + "    " + bar + "\n";
        row_body += sub_ind + "    topkBitonicMerge(v_best, 0u, " + to_string(cap_m) + "u, true, tid);\n";
    } else {
        // cap_m == 512, batch_b == 128
        row_body += sub_ind + "    if (tid < 128u) {\n";
        row_body += sub_ind + "        const uint32_t ai = 384u + tid, bi = 127u - tid;\n";
        row_body += sub_ind + "        if (topkLess(v_tile, bi, v_best, ai)) topkCopy(v_best, ai, v_tile, bi);\n";
        row_body += sub_ind + "    }\n";
        row_body += sub_ind + "    " + bar + "\n";
        row_body += sub_ind + "    topkBitonicMerge(v_best, 384u, 128u, false, tid);\n";
        row_body += sub_ind + "    topkBitonicMerge(v_best, 256u, 256u, false, tid);\n";
        row_body += sub_ind + "    topkBitonicMerge(v_best, 0u, 512u, true, tid);\n";
    }
    row_body += sub_ind + "}\n";
    if (sub_batches > 1u) {
        row_body += "        }\n";
    }

    // Block-uniform finalize: emit per-CTA best K_eff candidates and valid count.
    block_finalize += "    if (d_flags) {\n";
    block_finalize += "        if (local_ovf) " + ctx.dialect.AtomicOrU32("&d_flags[0]", "1u") + ";\n";
    block_finalize += "        if (local_fb) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + ";\n";
    block_finalize += "    }\n";
    block_finalize += "    " + bar + "\n";
    block_finalize += "    const Word out_base = Word(" + ctx.dialect.BlockIdxX() + ") * " + to_string(k_eff) + "ULL;\n";
    block_finalize += "    if (d_block_cands) {\n";
    block_finalize += "        for (uint32_t i = tid; i < " + to_string(k_eff) + "u; i += 256u) {\n";
    block_finalize += "            StageTopKBlockCand c{};\n";
    block_finalize += "            const Byte m = s_best_meta[i];\n";
    block_finalize += "            c.valid = ((m & 0x80u) == 0u) ? Byte(1u) : Byte(0u);\n";
    block_finalize += "            c.row_id = c.valid ? s_best_rid[i] : 0ULL;\n";
    for (uint32_t k = 0u; k < 4u; ++k) {
        const string ks = to_string(k);
        if (k < num_keys) {
            block_finalize += "            c.keys[" + ks + "u] = c.valid ? s_best_k[" + ks + "u][i] : 0ULL;\n";
            block_finalize += "            c.nulls[" + ks + "u] = c.valid ? Byte((m >> " + ks + "u) & 1u) : Byte(0u);\n";
        } else {
            block_finalize += "            c.keys[" + ks + "u] = 0ULL; c.nulls[" + ks + "u] = Byte(0u);\n";
        }
    }
    block_finalize += "            c._pad[0] = 0u; c._pad[1] = 0u; c._pad[2] = 0u;\n";
    block_finalize += "            d_block_cands[out_base + Word(i)] = c;\n";
    block_finalize += "        }\n";
    block_finalize += "    }\n";
    block_finalize += "    if (tid == 0u && d_block_counts) {\n";
    block_finalize += "        uint32_t cnt = 0u;\n";
    block_finalize += "        #pragma unroll 1\n";
    block_finalize += "        for (uint32_t i = 0u; i < " + to_string(k_eff) + "u; ++i) {\n";
    block_finalize += "            if ((s_best_meta[i] & 0x80u) != 0u) break;\n";
    block_finalize += "            ++cnt;\n";
    block_finalize += "        }\n";
    block_finalize += "        d_block_counts[" + ctx.dialect.BlockIdxX() + "] = cnt;\n";
    block_finalize += "    }\n";

    const uint32_t min_blocks = (smem_bytes > 24576u || ctx.num_comp_cols > 4u) ? 1u : 2u;
    string kbody = helpers + ctx.dialect.KernelEntryHeader(ctx.entry_name, ctx.block_threads, min_blocks, params);
    if (ir.col_loads.Size() == 0u) kbody += "    (void)d_cols;\n";
    kbody += "    (void)d_consts;\n";
    if (!has_in_filt) kbody += "    (void)d_in_filter;\n";
    if (ir.num_string_preds == 0u) kbody += "    (void)d_string_preds;\n";
    kbody += decls + block_setup;
    kbody += "    uint32_t tile_iter = 0u;\n";
    kbody += "    for (Word block_row = row_begin; block_row < row_end; block_row += 256ULL, ++tile_iter) {\n";
    kbody += tile_setup + row_body + "    }\n";
    kbody += block_finalize + "}\n";

    ctx.sections.custom_kernel_body = std::move(kbody);
    approx_smem_bytes_out = smem_bytes;
    return true;
}

bool EmitRadixScatterSink(BrickEmitContext &ctx,
                          uint32_t &approx_smem_bytes_out,
                          std::string &error_out) {
    if (ctx.dialect.Kind() != DialectKind::CUDA_HIP) {
        error_out = "RadixScatterSink: requires DialectKind::CUDA_HIP";
        return false;
    }
    const StageIR &ir = ctx.ir;
    const auto &sink = ir.sink;
    if (sink.kind != StageKind::RADIX_SCATTER) {
        error_out = "RadixScatterSink: requires StageKind::RADIX_SCATTER";
        return false;
    }
    if (sink.num_hash_keys == 0u || sink.num_hash_keys > kStageMaxKeys) {
        error_out = "RadixScatterSink: num_hash_keys must be in 1..8";
        return false;
    }
    if (sink.num_radix_bits == 0u || sink.num_radix_bits > kStageMaxRadixBits) {
        error_out = "RadixScatterSink: num_radix_bits must be in 1..10";
        return false;
    }

    const uint32_t num_buckets = 1u << sink.num_radix_bits;
    const uint32_t bucket_mask = num_buckets - 1u;
    const bool has_in_filt = (ir.has_input_filter_bitmask != 0u || sink.has_global_filter_bitmask != 0u);

    ctx.flags.block_chunk = true;
    ctx.flags.hash64 = true;
    if (has_in_filt) ctx.flags.bit_valid = true;

    for (uint32_t k = 0u; k < sink.num_hash_keys; ++k) {
        const uint8_t reg = sink.hash_key_regs[k];
        if (reg >= kStageMaxRegs || ctx.reg_dtype[reg] < 0) {
            error_out = "RadixScatterSink: undefined hash_key_reg #" + to_string(k);
            return false;
        }
        const int32_t dt = ctx.reg_dtype[reg];
        if (!IsScatterSupportedDType(dt)) {
            error_out = "RadixScatterSink: unsupported hash key dtype " + to_string(dt) +
                        " at key #" + to_string(k);
            return false;
        }
        if (dt == TENZZA_DTYPE_F32) ctx.flags.order_key_f32 = true;
        if (dt == TENZZA_DTYPE_F64) ctx.flags.order_key_f64 = true;
        if (dt == TENZZA_DTYPE_I128) ctx.flags.wide = true;
    }

    uint32_t smem_bytes = num_buckets * 4u + 4u;
    string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &smem_bytes)) {
        error_out = ctx.error;
        return false;
    }
    if (ctx.use_comp_cache) {
        smem_bytes += EstimateCompCacheSmemBytes(ctx.flags.comp_cfg);
    }

    const string bar = ctx.dialect.BlockBarrier();
    string decls, block_setup, tile_setup, row_body, block_finalize;
    if (ctx.use_comp_cache) {
        decls += "    " + ctx.dialect.SharedDecl("CompCache", "s_comp") + "\n";
    }
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_buck", "[" + to_string(num_buckets) + "]") + "\n";
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_stop") + "\n";
    decls += in_decls;

    block_setup += "    const uint32_t tid = " + ctx.dialect.ThreadIdxX() + ";\n";
    block_setup += "    if (pass_mode > 1u || num_rows > 0xFFFFFFFFULL || (pass_mode == 0u && !d_block_hist) || (pass_mode == 1u && !d_block_offsets)) {\n"
                   "        if (tid == 0u && d_flags) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + ";\n"
                   "        return;\n"
                   "    }\n";
    if (ctx.use_comp_cache) block_setup += "    initCompCache(s_comp);\n";
    block_setup += "    if (tid == 0u) s_stop = 0u;\n";
    block_setup += "    const Word bbase = Word(" + ctx.dialect.BlockIdxX() + ") * " + to_string(num_buckets) + "ULL;\n";
    block_setup += "    if (pass_mode == 0u) {\n";
    block_setup += "        for (uint32_t b = tid; b < " + to_string(num_buckets) + "u; b += 256u) s_buck[b] = 0u;\n";
    block_setup += "    } else {\n";
    block_setup += "        for (uint32_t b = tid; b < " + to_string(num_buckets) + "u; b += 256u) s_buck[b] = d_block_offsets[bbase + Word(b)];\n";
    block_setup += "    }\n";
    block_setup += in_setup;
    block_setup += "    " + bar + "\n";
    block_setup += in_reg_loads;
    block_setup += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n";
    block_setup += "    Word row_begin = 0ULL, row_end = 0ULL;\n";
    block_setup += "    computeBlockChunk(num_rows, 256ULL, row_begin, row_end);\n";
    if (ctx.use_comp_cache) block_setup += "    Word cached_fast_end = 0ULL;\n";

    tile_setup += "        if ((tile_iter & 15u) == 0u) {\n";
    tile_setup += "            " + bar + "\n";
    tile_setup += "            if (tid == 0u) {\n";
    tile_setup += "                uint32_t ab = (d_abort_flag && *reinterpret_cast<const volatile uint32_t*>(d_abort_flag)) ? 1u : 0u;\n";
    tile_setup += "                if (d_flags) ab |= *reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1]);\n";
    tile_setup += "                if (ab != 0u) s_stop = 1u;\n";
    tile_setup += "            }\n";
    tile_setup += "            " + bar + "\n";
    tile_setup += "            if (s_stop != 0u) { local_aborted = true; break; }\n";
    tile_setup += "        }\n";
    tile_setup += "        const Word block_end = (block_row + 256ULL < row_end) ? (block_row + 256ULL) : row_end;\n";
    if (has_in_filt) {
        tile_setup += "        if (d_in_filter) {\n";
        tile_setup += "            const Word w0 = block_row >> 6u, we = (block_end + 63ULL) >> 6u;\n";
        tile_setup += "            Word any_b = 0ULL;\n";
        tile_setup += "            #pragma unroll 1\n";
        tile_setup += "            for (Word w = w0; w < we; ++w) any_b |= d_in_filter[w];\n";
        tile_setup += "            if (any_b == 0ULL) continue;\n";
        tile_setup += "        }\n";
    }
    if (ctx.use_comp_cache) {
        tile_setup += "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp);\n";
    }

    ctx.row_var = "r";
    ctx.in_row_do_loop = true;
    row_body += "        const Word r = block_row + tid;\n";
    row_body += "        bool active = (r < row_end) && !local_aborted;\n";
    row_body += "        do {\n";
    row_body += "            if (!active) break;\n";
    if (!EmitRowFiltersCommon(ctx, has_in_filt, "            ", row_body, error_out)) return false;

    row_body += "            Word h = 0x243F6A8885A308D3ULL;\n";
    for (uint32_t k = 0u; k < sink.num_hash_keys; ++k) {
        const uint8_t reg = sink.hash_key_regs[k];
        const int32_t dt = ctx.reg_dtype[reg];
        if (!ComputeBrick::EmitExprCone(ctx, reg, "            ", row_body)) {
            error_out = ctx.error;
            return false;
        }
        const string rn = "r" + to_string(reg);
        row_body += "            if (" + rn + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
        string kh_val;
        if (IsSignedIntDType(dt)) {
            kh_val = "splitMix64(Word(Int(" + rn + ".value)))";
        } else if (IsUnsignedIntDType(dt)) {
            kh_val = "splitMix64(Word(" + rn + ".value))";
        } else if (dt == TENZZA_DTYPE_BOOL) {
            kh_val = "splitMix64((" + rn + ".value != 0u) ? 1ULL : 0ULL)";
        } else if (dt == TENZZA_DTYPE_F32) {
            kh_val = "splitMix64(Word(floatOrderKey(" + rn + ".value)))";
        } else if (dt == TENZZA_DTYPE_F64) {
            kh_val = "splitMix64(doubleOrderKey(" + rn + ".value))";
        } else {
            kh_val = "combineHash64(splitMix64(Word(Bits(" + rn + ".value))), splitMix64(Word(Bits(" + rn + ".value) >> 64u)))";
        }
        const string null_sent = "(0xD1B54A32D192ED03ULL ^ " + to_string(k) + "ULL)";
        row_body += "            h = combineHash64(h, " + rn + ".valid ? (" + kh_val + ") : " + null_sent + ");\n";
    }
    row_body += "            const uint32_t bucket = uint32_t(h & " + to_string(bucket_mask) + "ULL);\n";
    row_body += "            if (pass_mode == 0u) {\n";
    row_body += "                atomicAdd(&s_buck[bucket], 1u);\n";
    row_body += "            } else {\n";
    row_body += "                const uint32_t pos = atomicAdd(&s_buck[bucket], 1u);\n";
    row_body += "                if (d_out_rids) d_out_rids[pos] = r;\n";
    row_body += "                if (d_out_hashes) d_out_hashes[pos] = h;\n";
    row_body += "            }\n";
    row_body += "        } while (false);\n";
    ctx.in_row_do_loop = false;

    block_finalize += "    if (d_flags) {\n";
    block_finalize += "        if (local_ovf) " + ctx.dialect.AtomicOrU32("&d_flags[0]", "1u") + ";\n";
    block_finalize += "        if (local_fb) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + ";\n";
    block_finalize += "    }\n";
    block_finalize += "    " + bar + "\n";
    block_finalize += "    if (pass_mode == 0u && d_block_hist) {\n";
    block_finalize += "        for (uint32_t b = tid; b < " + to_string(num_buckets) + "u; b += 256u) d_block_hist[bbase + Word(b)] = s_buck[b];\n";
    block_finalize += "    }\n";

    std::vector<string> params = {
        ctx.dialect.ConstPtr("StageKernelCols") + " d_cols",
        ctx.dialect.ConstPtr("Word") + " d_consts",
        ctx.dialect.ConstPtr("Word") + " d_in_filter",
        "Word num_rows",
        "uint32_t pass_mode",
        ctx.dialect.GlobalPtr("uint32_t") + " d_block_hist",
        ctx.dialect.ConstPtr("uint32_t") + " d_block_offsets",
        ctx.dialect.GlobalPtr("Word") + " d_out_rids",
        ctx.dialect.GlobalPtr("Word") + " d_out_hashes",
        ctx.dialect.GlobalPtr("uint32_t") + " d_flags",
        ctx.dialect.ConstPtr("uint32_t") + " d_abort_flag",
        ctx.dialect.ConstPtr("Byte") + " d_string_preds"
    };
    const uint32_t min_blocks = (ctx.num_comp_cols > 4u) ? 2u : 4u;
    string kbody = ctx.dialect.KernelEntryHeader(ctx.entry_name, ctx.block_threads, min_blocks, params);
    if (ir.col_loads.Size() == 0u) kbody += "    (void)d_cols;\n";
    kbody += "    (void)d_consts;\n";
    if (!has_in_filt) kbody += "    (void)d_in_filter;\n";
    if (ir.num_string_preds == 0u) kbody += "    (void)d_string_preds;\n";
    kbody += decls + block_setup;
    kbody += "    uint32_t tile_iter = 0u;\n";
    kbody += "    for (Word block_row = row_begin; block_row < row_end; block_row += 256ULL, ++tile_iter) {\n";
    kbody += tile_setup + row_body + "    }\n";
    kbody += block_finalize + "}\n";

    ctx.sections.custom_kernel_body = std::move(kbody);
    approx_smem_bytes_out = smem_bytes;
    return true;
}

void RegisterAllStageSinkEmitters(StageEmitter &emitter) {
    RegisterAggStageSinkEmitters(emitter);
    emitter.RegisterSinkEmitter(StageKind::TOPN_BLOCK, EmitBlockTopKSink);
    emitter.RegisterSinkEmitter(StageKind::RADIX_SCATTER, EmitRadixScatterSink);
}

} // namespace tenzza::jit
