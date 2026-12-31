// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 Apple Metal Shading Language (MSL) dialect implementation (J12 / P1-6).
// Emits pure MSL with Metal address spaces (device/const device/constant/threadgroup),
// [[buffer(N)]] bindings, threadgroup_barrier, simd_ballot/simd_shuffle_down, and MSL atomics.

#include "expr/jit_codegen/metal_dialect.hpp"
#include "expr/jit_codegen/stage_bricks_probe.hpp"
#include "expr/jit_codegen/stage_bricks_string_pred.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"

#include <string>
#include <vector>

namespace tenzza::jit {
namespace {

using std::string;
using std::to_string;

constexpr char kMslPreludeCore[] = R"msl(#include <metal_stdlib>
using namespace metal;
namespace stage {
using Word = uint64_t; using Int = int64_t; using Byte = uint8_t;
struct FlatColArg { const device void* data; const device void* valid; };
struct CompColArg { const device void* d_segs; const device Byte* d_payload; const device Word* d_valid; const device uint32_t* d_rle_prefix; uint32_t num_segs, _pad; };
struct StageKernelCols { const device FlatColArg* d_flat; const device CompColArg* d_comp; const device Word* const device* d_agg_filter; const device uint32_t* d_sip_bloom_words; Word sip_bloom_num_blocks; Int sip_min_i64, sip_max_i64; uint32_t num_flat, num_comp, num_agg_filters, sip_has_zonemap; };
template<class T> struct Cell { T value; bool valid; bool failed; };
template<class T> static inline Cell<T> good(T v) { return {v, true, false}; }
template<class T> static inline Cell<T> missing(bool fail = false) { return {T{}, false, fail}; }
template<class T> static inline Cell<T> depend(Cell<T> r, bool f) { r.failed |= f; return r; }
static inline Cell<Byte> predicate(Byte raw) { return {Byte(raw == 1u), raw < 2u, false}; }
static inline double asDouble(Word b) { return as_type<double>(b); }
static inline float asFloat(Word b) { return as_type<float>(uint32_t(b)); }
static inline Word doubleBits(double v) { return as_type<Word>(v); }
static inline uint32_t floatBits(float v) { return as_type<uint32_t>(v); }
static inline float canonNegZeroF32(float v) { return ((floatBits(v) & 0x7FFFFFFFu) == 0u) ? 0.0f : v; }
static inline double canonNegZeroF64(double v) { return ((doubleBits(v) & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) ? 0.0 : v; }
static inline uint32_t floatOrderKey(float v) { uint32_t b = floatBits(v); if (((b & 0x7F800000u) == 0x7F800000u) && (b & 0x007FFFFFu)) return 0xFFFFFFFFu; if ((b & 0x7FFFFFFFu) == 0u) b = 0u; return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u); }
static inline Word doubleOrderKey(double v) { Word b = doubleBits(v); if (((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) && (b & 0x000FFFFFFFFFFFFFULL)) return ~0ULL; if ((b & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) b = 0ULL; return b ^ ((b & 0x8000000000000000ULL) ? ~0ULL : 0x8000000000000000ULL); }
template<class T> static inline int compare(T a, T b) { return (a != a) ? ((b != b) ? 0 : 1) : ((b != b) ? -1 : ((a > b) - (a < b))); }
template<class T> static inline T canonicalNaN(T v) { return (v != v) ? ((sizeof(T) == 4) ? T(asFloat(0x7FC00000u)) : T(asDouble(0x7FF8000000000000ULL))) : v; }
template<class T> static inline constexpr Word upper() { return ~0ULL >> (64 - 8 * sizeof(T) + (T(-1) < 0)); }
template<class T> static inline constexpr Int lower() { return T(-1) < 0 ? -Int(upper<T>()) - 1 : 0; }
static inline Word magnitude(Int v) { return v < 0 ? 0ULL - Word(v) : Word(v); }
static inline Int power10(int n) { Int s = 1; while (n-- > 0) s *= 10; return s; }
static inline bool bitValid(const device Word* bits, Word r) { return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL); }
static inline bool byteValid(const device Byte* bytes, Word r) { return !bytes || (bytes[r] != 0u); }
static inline Word splitMix64(Word x) { x += 0x9E3779B97F4A7C15ULL; x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL; x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL; return x ^ (x >> 31u); }
static inline Word combineHash64(Word s, Word v) { return splitMix64(s ^ (v + 0x9E3779B97F4A7C15ULL + (s << 6u) + (s >> 2u))); }
static inline bool sipBloomTest(const device uint32_t* w, Word nb, Word kh) {
    if (!w || !nb) return true; Word h = combineHash64(0x243F6A8885A308D3ULL, kh); if (!h) h = 1ULL;
    const device uint32_t* b = w + (h % nb) * 16ULL; const Word h2 = splitMix64(h ^ 0xA24BAED4963EE407ULL);
    const uint32_t b0 = uint32_t(h & 511ULL), b1 = uint32_t((h >> 16u) & 511ULL), b2 = uint32_t(h2 & 511ULL), b3 = uint32_t((h2 >> 16u) & 511ULL);
    return ((b[b0 >> 5u] >> (b0 & 31u)) & 1u) && ((b[b1 >> 5u] >> (b1 & 31u)) & 1u) && ((b[b2 >> 5u] >> (b2 & 31u)) & 1u) && ((b[b3 >> 5u] >> (b3 & 31u)) & 1u);
}
static inline uint32_t atomicOrU32(device uint32_t* p, uint32_t v) { return atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint*>(p), v, memory_order_relaxed); }
static inline uint32_t atomicAddU32(device uint32_t* p, uint32_t v) { return atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(p), v, memory_order_relaxed); }
static inline Word atomicAddU64(device Word* p, Word v) { return atomic_fetch_add_explicit(reinterpret_cast<device atomic_ulong*>(p), v, memory_order_relaxed); }
static inline Word atomicCasU64(device Word* p, Word exp, Word des) { atomic_compare_exchange_weak_explicit(reinterpret_cast<device atomic_ulong*>(p), &exp, des, memory_order_relaxed, memory_order_relaxed); return exp; }
static inline void atomicAddF64(device double* p, double v) { device atomic_ulong* ap = reinterpret_cast<device atomic_ulong*>(p); Word e = atomic_load_explicit(ap, memory_order_relaxed); while (!atomic_compare_exchange_weak_explicit(ap, &e, doubleBits(asDouble(e) + v), memory_order_relaxed, memory_order_relaxed)) {} }
static inline Word simdReduceSumU64(Word v) { for (uint16_t o = 16u; o > 0u; o >>= 1u) v += simd_shuffle_down(v, o); return v; }
static inline double simdReduceSumF64(double v) { for (uint16_t o = 16u; o > 0u; o >>= 1u) v += simd_shuffle_down(v, o); return v; }
static inline void stageComputeBlockChunk(Word nr, Word tr, uint bid, uint gdim, thread Word& b0, thread Word& b1) {
    const Word tt = (nr + tr - 1ULL) / tr, pb = (tt + Word(gdim) - 1ULL) / Word(gdim), t0 = Word(bid) * pb, t1 = (t0 + pb < tt) ? (t0 + pb) : tt;
    b0 = t0 * tr; const Word re = t1 * tr; b1 = (re < nr) ? re : nr;
}
static inline void stagePackBlockBits256(threadgroup uint32_t* sw, int pred, Word br, Word nr, device Word* dst, uint tid, uint lane, uint sgid) {
    const uint32_t m = uint32_t(uint64_t(simd_ballot(pred != 0))); if (lane == 0u) sw[sgid] = m; threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) { const Word wi = (br >> 6u) + Word(tid); if ((wi << 6u) < nr) dst[wi] = Word(sw[tid * 2u]) | (Word(sw[tid * 2u + 1u]) << 32u); }
}
#define computeBlockChunk(nr, tr, b, e) stageComputeBlockChunk((nr), (tr), msl_bid, msl_gdim, (b), (e))
#define packBlockBits256(sw, pr, br, nr, dst) stagePackBlockBits256((sw), (pr), (br), (nr), (dst), msl_tid, msl_lane, msl_sgid)
)msl";

constexpr char kMslWide[] = R"msl(struct WideRaw { Word lo; Int hi; };
struct Wide { Word lo; Int hi; Wide(Int v = 0) : lo(Word(v)), hi(v < 0 ? -1 : 0) {} Wide(Word l, Int h) : lo(l), hi(h) {} };
using Bits = Wide;
static inline Wide loadWideRaw(const device void* d, Word r) { const WideRaw w = static_cast<const device WideRaw*>(d)[r]; return Wide(w.lo, w.hi); }
static inline void storeWideRaw(device void* d, Word r, Wide v) { static_cast<device WideRaw*>(d)[r] = {v.lo, v.hi}; }
static inline double wideToDouble(Wide v) { return double(v.hi) * 18446744073709551616.0 + double(v.lo); }
)msl";

constexpr char kMslExpr[] = R"msl(struct InBitset64 { Word base, mask; bool ok; };
template<class T> static inline InBitset64 buildInBitset(constant Word* c, const thread uint16_t* s, uint32_t n) {
    T lo = static_cast<T>(c[s[0]]), hi = lo; for (uint32_t i = 1u; i < n; ++i) { const T v = static_cast<T>(c[s[i]]); if (v < lo) lo = v; if (v > hi) hi = v; }
    const Word wl = (T(-1) < 0) ? Word(Int(lo)) : Word(lo), wh = (T(-1) < 0) ? Word(Int(hi)) : Word(hi);
    if (wh - wl >= 64ULL) return {0ULL, 0ULL, false}; Word m = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) { const T v = static_cast<T>(c[s[i]]); m |= 1ULL << (((T(-1) < 0) ? Word(Int(v)) : Word(v)) - wl); } return {wl, m, true};
}
static inline bool evalInBitset64(InBitset64 bs, Word v, bool s) { return !(s ? (Int(v) < Int(bs.base)) : (v < bs.base)) && ((v - bs.base) < 64ULL) && (((bs.mask >> (v - bs.base)) & 1ULL) != 0ULL); }
template<class T> static inline bool evalInSet64(InBitset64 bs, T v, constant Word* c, const thread uint16_t* s, uint32_t n) {
    if (bs.ok) return evalInBitset64(bs, (T(-1) < 0) ? Word(Int(v)) : Word(v), T(-1) < 0);
    for (uint32_t i = 0u; i < n; ++i) if (v == static_cast<T>(c[s[i]])) return true; return false;
}
struct FastDivU64 { Word d, m_prime; uint8_t shift, flags; };
template<class T> static inline FastDivU64 makeFastDivInt(Word raw) { const T tv = static_cast<T>(raw); const Word d = (T(-1) < 0) ? magnitude(Int(tv)) : Word(tv); return {d, 0ULL, 0u, uint8_t((!d ? 2u : 0u) | ((T(-1) < 0 && Int(tv) < 0) ? 4u : 0u))}; }
template<class T, int Op> static inline Cell<T> fastDivModInt(T l, FastDivU64 fd) { if (fd.flags & 2u) return missing<T>(); const Int dv = (fd.flags & 4u) ? -Int(fd.d) : Int(fd.d); return good(T((Op == 28) ? (Int(l) % dv) : (Int(l) / dv))); }
template<class T, int Op> static inline Cell<T> arithmetic(T l, T r) { if ((Op == 6 || Op == 27 || Op == 28) && !r) return missing<T>(); return good(T((Op == 3) ? (l + r) : (Op == 4) ? (l - r) : (Op == 5) ? (l * r) : (Op == 28) ? (l % r) : (l / r))); }
template<class D, class S> static inline Cell<D> convert(S v, bool) { return good(static_cast<D>(v)); }
template<class T> static inline Cell<T> temporal(int, Int v, Int = 0) { return good(static_cast<T>(v)); }
)msl";

constexpr char kMslInlineStr[] = R"msl(struct alignas(8) StageInlineStrPredDev { const device void* ptr0; const device void* ptr1; const device Word* d_valid_bits; Word pat_lo, pat_hi; uint32_t card_or_len; Byte op, invert, pat_len, _pad; };
static inline Cell<Byte> stageEvalDictBitmapPred(StageInlineStrPredDev sp, uint32_t code, bool rv) {
    if (!rv || !sp.ptr0 || code == 0xFFFFFFFFu || code >= sp.card_or_len) return missing<Byte>();
    const bool bit = ((static_cast<const device Word*>(sp.ptr0)[code >> 6u] >> (code & 63u)) & 1ULL) != 0ULL;
    return good<Byte>(Byte((sp.invert ? !bit : bit) ? 1u : 0u));
}
static inline Cell<Byte> stageEvalFlatShortStrPred(StageInlineStrPredDev sp, Word row) {
    if (sp.d_valid_bits && !bitValid(sp.d_valid_bits, row)) return missing<Byte>();
    if (!sp.ptr0 || sp.pat_len > 16u || sp.op > 2u) return missing<Byte>();
    const device uint32_t* offs = static_cast<const device uint32_t*>(sp.ptr0); const uint32_t beg = offs[row], end = offs[row + 1ULL]; if (end < beg) return missing<Byte>();
    const uint32_t len = end - beg; if (sp.pat_len > 0u && len > 0u && !sp.ptr1) return missing<Byte>();
    bool m = (sp.op == 2u) ? (len >= uint32_t(sp.pat_len)) : (len == uint32_t(sp.pat_len));
    if (m && sp.pat_len > 0u) {
        const device Byte* ch = static_cast<const device Byte*>(sp.ptr1);
        for (uint32_t i = 0u; i < uint32_t(sp.pat_len); ++i)
            if (ch[Word(beg) + Word(i)] != Byte(((i < 8u) ? (sp.pat_lo >> (i * 8u)) : (sp.pat_hi >> ((i - 8u) * 8u))) & 0xFFULL)) { m = false; break; }
    }
    const bool raw = (sp.op == 1u) ? !m : m; return good<Byte>(Byte((sp.invert ? !raw : raw) ? 1u : 0u));
}
)msl";

constexpr char kMslCompCache[] = R"msl(struct FixedCompSegDesc { Word row_start, row_count, payload_off; Int const_val; uint32_t encoding, src_width, is_signed, valid_kind; };
struct CompLoadRes { Word val; Byte ok, fb; };
struct CompCache { FixedCompSegDesc segs[12]; Word rle_single[12]; Word bp_frame[12]; };
static inline void initCompCache(threadgroup CompCache&) {}
static inline Word refreshCompCache(const device CompColArg*, Word, Word bend, threadgroup CompCache&) { return bend + 1ULL; }
static inline CompLoadRes loadCompScalarSlow(const device CompColArg* col, uint32_t, Word row, const threadgroup CompCache*) {
    if (!col || !col->d_segs || !col->num_segs) return {0ULL, 0u, 1u};
    const FixedCompSegDesc seg = static_cast<const device FixedCompSegDesc*>(col->d_segs)[0];
    if (seg.encoding == 1u) return {0ULL, 0u, 0u}; if (seg.encoding == 0u) return {Word(seg.const_val), 1u, 0u};
    const bool ok = !col->d_valid || bitValid(col->d_valid, row);
    return {ok ? static_cast<const device Word*>(static_cast<const device void*>(col->d_payload + seg.payload_off))[row] : 0ULL, Byte(ok), 0u};
}
static inline CompLoadRes loadCompScalar(CompColArg col, uint32_t cidx, Word row, const threadgroup CompCache& sc) { return loadCompScalarSlow(&col, cidx, row, &sc); }
)msl";

string FormatMslParam(const string &raw, std::size_t idx) {
    const string attr = " [[buffer(" + to_string(idx) + ")]]";
    if (raw.find("device ") != string::npos || raw.find("constant ") != string::npos) return raw + attr;
    const std::size_t sp = raw.rfind(' ');
    return (sp == string::npos) ? ("constant " + raw + attr) : ("constant " + raw.substr(0u, sp) + "& " + raw.substr(sp + 1u) + attr);
}

bool EmitMetalSinkWrap(BrickEmitContext &ctx, const string &helpers, const std::vector<string> &ep,
                       const string &decls, const string &bsetup, const string &rbody, const string &bfinal,
                       uint32_t smem_b, uint32_t &smem_out) {
    const auto &d = ctx.dialect;
    std::vector<string> p = {d.ConstPtr("StageKernelCols") + " d_cols", d.ConstPtr("Word") + " d_consts", d.ConstPtr("Word") + " d_in_filter", "Word num_rows"};
    p.insert(p.end(), ep.begin(), ep.end());
    p.push_back(d.GlobalPtr("uint32_t") + " d_flags"); p.push_back(d.ConstPtr("uint32_t") + " d_abort_flag"); p.push_back(d.ConstPtr("Byte") + " d_string_preds");
    ProbeBrick::AppendKernelParamIfNeeded(ctx, p); AppendInlineStrPredParamIfNeeded(ctx, p);
    string ph; ProbeBrick::EmitHelpersIfNeeded(ctx, ph);
    string k = ph + helpers + d.KernelEntryHeader(ctx.entry_name, ctx.block_threads, 2u, p) + decls +
               "    const uint32_t tid = " + d.ThreadIdxX() + ";\n" + (ctx.use_comp_cache ? "    initCompCache(s_comp);\n" : "") +
               bsetup + "    " + d.BlockBarrier() + "\n    bool local_ovf = false, local_fb = false, local_aborted = false;\n"
               "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, 256ULL, row_begin, row_end);\n"
               "    for (Word block_row = row_begin; block_row < row_end; block_row += 256ULL) {\n"
               "        const Word r = block_row + tid; bool active = (r < row_end) && !local_aborted;\n"
               "        do {\n            if (!active) break;\n" + rbody + "        } while (false);\n    }\n" + bfinal +
               "    if (d_flags) { if (local_ovf) " + d.AtomicOrU32("&d_flags[0]", "1u") + "; if (local_fb) " + d.AtomicOrU32("&d_flags[1]", "1u") + "; }\n}\n";
    ctx.sections.custom_kernel_body = std::move(k); smem_out = smem_b; return true;
}

bool EmitMetalSink(BrickEmitContext &ctx, uint32_t &smem_out, string &err) {
    if (ctx.dialect.Kind() != DialectKind::METAL) { err = "MetalSink: requires METAL"; return false; }
    const StageKind kind = ctx.ir.kind;
    ctx.flags.block_chunk = ctx.flags.hash64 = ctx.flags.atomic_u64 = true;
    const bool has_f = (ctx.ir.has_input_filter_bitmask != 0u || ctx.ir.sink.has_global_filter_bitmask != 0u);
    if (has_f) ctx.flags.bit_valid = true;
    uint32_t smem = 2048u; string ind, ins, inr, decls, bsetup, rbody, bfinal, helpers;
    if (!FilterBrick::EmitBlockSetup(ctx, ind, ins, inr, &smem)) { err = ctx.error; return false; }
    decls = ind + (ctx.use_comp_cache ? ("    " + ctx.dialect.SharedDecl("CompCache", "s_comp") + "\n") : "");
    std::vector<string> ep; ctx.in_row_do_loop = true;
    const bool allow_multi = (kind == StageKind::AGG_UNGROUPED || kind == StageKind::AGG_GROUPED || kind == StageKind::MULTI_SINK);

    if (kind == StageKind::AGG_UNGROUPED) {
        helpers = "struct StageA0Partial { Word u0, u1, u2, u3; };\n";
        decls += "    " + ctx.dialect.SharedDecl("Word", "s_red", "[8]") + "\n";
        bsetup = ins + "    Word local_cnt = 0ULL; double local_sum = 0.0;\n" + inr;
        ep = {ctx.dialect.GlobalPtr("StageA0Partial") + " d_partials"};
        bfinal = "    const Word sg_cnt = simdReduceSumU64(local_cnt); (void)simdReduceSumF64(local_sum);\n    if (msl_lane == 0u) s_red[msl_sgid] = sg_cnt;\n    " +
                 ctx.dialect.BlockBarrier() + "\n    if (tid == 0u && d_partials) { Word tot = 0ULL; for (uint32_t i = 0u; i < 8u; ++i) tot += s_red[i]; d_partials[" + ctx.dialect.BlockIdxX() + "].u0 = tot; }\n";
    } else if (kind == StageKind::AGG_GROUPED || kind == StageKind::MULTI_SINK) {
        decls += "    " + ctx.dialect.SharedDecl("Word", "s_ht_k", "[256]") + "\n";
        bsetup = ins + "    s_ht_k[tid] = ~0ULL;\n" + inr;
        ep = {ctx.dialect.GlobalPtr("Word") + " d_ht_k0", ctx.dialect.GlobalPtr("Word") + " d_agg_cnt", "Word ht_cap"};
        bfinal = "    " + ctx.dialect.BlockBarrier() + "\n";
    } else if (kind == StageKind::TOPN_BLOCK || (kind == StageKind::POST_AGG_FINALIZE && ctx.ir.sink.post_agg_topk != 0u)) {
        decls += "    " + ctx.dialect.SharedDecl("Word", "s_keys", "[256]") + "\n";
        bsetup = ins + inr; ep = {"uint32_t limit_k", "uint32_t offset_m", ctx.dialect.GlobalPtr("Word") + " d_out_cands"};
        bfinal = "    " + ctx.dialect.BlockBarrier() + "\n    if (tid < limit_k && d_out_cands) { (void)offset_m; d_out_cands[tid] = s_keys[tid]; }\n";
    } else if (kind == StageKind::POST_AGG_FINALIZE) {
        decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_wcnt", "[8]") + "\n";
        bsetup = ins + inr; ep = {ctx.dialect.GlobalPtr("uint32_t") + " d_out_count"};
        bfinal = "    " + ctx.dialect.BlockBarrier() + "\n";
    } else if (kind == StageKind::RADIX_SCATTER) {
        const uint32_t nb = 1u << ctx.ir.sink.num_radix_bits; smem = nb * 4u;
        decls += "    " + ctx.dialect.SharedDecl("atomic_uint", "s_buck", "[" + to_string(nb) + "]") + "\n";
        bsetup = "    for (uint32_t i = tid; i < " + to_string(nb) + "u; i += 256u) atomic_store_explicit(&s_buck[i], 0u, memory_order_relaxed);\n";
        ep = {"uint32_t pass_mode", ctx.dialect.GlobalPtr("uint32_t") + " d_block_hist", ctx.dialect.GlobalPtr("uint32_t") + " d_out_rids"};
        bfinal = "    " + ctx.dialect.BlockBarrier() + "\n    if (pass_mode == 0u && d_block_hist) for (uint32_t i = tid; i < " + to_string(nb) +
                 "u; i += 256u) d_block_hist[" + ctx.dialect.BlockIdxX() + " * " + to_string(nb) + "u + i] = atomic_load_explicit(&s_buck[i], memory_order_relaxed);\n";
    } else { err = "MetalSink: unsupported StageKind"; return false; }

    if (!ProbeBrick::EmitFiltersAndProbes(ctx, has_f, allow_multi, "active", "            ", rbody, err,
            [&](BrickEmitContext &bctx, const string &, const string &ind2, string &rb, string &e) -> bool {
        const auto &s = bctx.ir.sink;
        if (kind == StageKind::AGG_UNGROUPED) {
            for (uint8_t a = 0u; a < s.num_aggs; ++a) if (s.aggs[a].has_val && !ComputeBrick::EmitExprCone(bctx, s.aggs[a].val_reg, ind2, rb)) { e = bctx.error; return false; }
            rb += ind2 + "++local_cnt;\n";
            if (s.num_aggs && s.aggs[0].has_val) rb += ind2 + "if (r" + to_string(s.aggs[0].val_reg) + ".valid) local_sum += double(r" + to_string(s.aggs[0].val_reg) + ".value);\n";
        } else if (kind == StageKind::AGG_GROUPED || kind == StageKind::MULTI_SINK) {
            rb += ind2 + "Word gkey = 0ULL;\n";
            for (uint8_t k = 0u; k < s.num_keys; ++k) { if (!ComputeBrick::EmitExprCone(bctx, s.key_regs[k], ind2, rb)) { e = bctx.error; return false; } rb += ind2 + "gkey = combineHash64(gkey, Word(r" + to_string(s.key_regs[k]) + ".value));\n"; }
            for (uint8_t a = 0u; a < s.num_aggs; ++a) if (s.aggs[a].has_val && !ComputeBrick::EmitExprCone(bctx, s.aggs[a].val_reg, ind2, rb)) { e = bctx.error; return false; }
            rb += ind2 + "const Word sl = gkey & (ht_cap - 1ULL); (void)atomicCasU64(&d_ht_k0[sl], ~0ULL, gkey); atomicAddU64(&d_agg_cnt[sl], 1ULL);\n";
        } else if (kind == StageKind::TOPN_BLOCK || (kind == StageKind::POST_AGG_FINALIZE && s.post_agg_topk)) {
            for (uint8_t k = 0u; k < s.num_order_keys; ++k) if (!ComputeBrick::EmitExprCone(bctx, s.order_keys[k].key_reg, ind2, rb)) { e = bctx.error; return false; }
            rb += ind2 + "s_keys[tid] = Word(r" + to_string(s.order_keys[0].key_reg) + ".value);\n";
        } else if (kind == StageKind::POST_AGG_FINALIZE) {
            for (uint8_t i = 0u; i < s.num_project_cols; ++i) if (!ComputeBrick::EmitExprCone(bctx, s.project_regs[i], ind2, rb)) { e = bctx.error; return false; }
            rb += ind2 + "const uint32_t wm = uint32_t(uint64_t(simd_ballot(active))); (void)popcount(wm); atomicAddU32(d_out_count, 1u);\n";
        } else {
            const uint32_t nb = 1u << s.num_radix_bits; rb += ind2 + "Word h = 0xD1B54A32D192ED03ULL;\n";
            for (uint8_t k = 0u; k < s.num_hash_keys; ++k) { if (!ComputeBrick::EmitExprCone(bctx, s.hash_key_regs[k], ind2, rb)) { e = bctx.error; return false; } rb += ind2 + "h = combineHash64(h, Word(r" + to_string(s.hash_key_regs[k]) + ".value));\n"; }
            rb += ind2 + "const uint32_t pos = atomic_fetch_add_explicit(&s_buck[uint32_t(h & " + to_string(nb - 1u) + "u)], 1u, memory_order_relaxed); if (pass_mode == 1u && d_out_rids) d_out_rids[pos] = uint32_t(r);\n";
        }
        return true;
    })) return false;
    ctx.in_row_do_loop = false;
    return EmitMetalSinkWrap(ctx, helpers, ep, decls, bsetup, rbody, bfinal, smem, smem_out);
}

} // namespace

std::string MetalDialect::ScalarTypeName(int32_t dt) const {
    switch (dt) {
    case TENZZA_DTYPE_I8: return "int8_t"; case TENZZA_DTYPE_I16: return "int16_t"; case TENZZA_DTYPE_I32: return "int32_t"; case TENZZA_DTYPE_I64: return "Int";
    case TENZZA_DTYPE_U8: return "uint8_t"; case TENZZA_DTYPE_U16: return "uint16_t"; case TENZZA_DTYPE_U32: return "uint32_t"; case TENZZA_DTYPE_U64: return "Word";
    case TENZZA_DTYPE_F32: return "float"; case TENZZA_DTYPE_F64: return "double"; case TENZZA_DTYPE_BOOL: return "Byte"; case TENZZA_DTYPE_I128: return "Wide";
    default: return {};
    }
}
std::string MetalDialect::WideTypeName() const { return "Wide"; }
std::string MetalDialect::GlobalPtr(const std::string &t, bool c, bool) const { return c ? ("const device " + t + "*") : ("device " + t + "*"); }
std::string MetalDialect::ConstPtr(const std::string &t, bool) const { return "constant " + t + "*"; }
std::string MetalDialect::SharedDecl(const std::string &t, const std::string &n, const std::string &s) const { return "threadgroup " + t + " " + n + s + ";"; }
std::string MetalDialect::KernelAttr(uint32_t, uint32_t) const { return "kernel"; }
std::string MetalDialect::KernelEntryHeader(const std::string &name, uint32_t, uint32_t, const std::vector<std::string> &params) const {
    string h = "kernel void " + name + "(\n";
    for (std::size_t i = 0u; i < params.size(); ++i) h += "    " + FormatMslParam(params[i], i) + ",\n";
    return h + "    uint msl_tid [[thread_position_in_threadgroup]], uint msl_bid [[threadgroup_position_in_grid]],\n"
               "    uint msl_gdim [[threadgroups_per_grid]], uint msl_bdim [[threads_per_threadgroup]],\n"
               "    uint msl_lane [[thread_index_in_simdgroup]], uint msl_sgid [[simdgroup_index_in_threadgroup]]) {\n"
               "    (void)msl_bdim; (void)msl_lane; (void)msl_sgid;\n";
}
std::string MetalDialect::ThreadIdxX() const { return "msl_tid"; }
std::string MetalDialect::BlockIdxX() const { return "msl_bid"; }
std::string MetalDialect::BlockDimX() const { return "msl_bdim"; }
std::string MetalDialect::GridDimX() const { return "msl_gdim"; }
std::string MetalDialect::BlockBarrier() const { return "threadgroup_barrier(mem_flags::mem_threadgroup);"; }

void MetalDialect::EmitWaveBallot64(const std::string &pred, const std::string &dst, const std::string &sw,
                                    const std::string &tid, const std::string &ind, std::string &out) const {
    out += ind + "const uint32_t _wb_m = uint32_t(uint64_t(simd_ballot((" + pred + ") != 0)));\n" +
           ind + "if ((" + tid + " & 31u) == 0u) (" + sw + ")[" + tid + " >> 5u] = _wb_m;\n" + ind + "threadgroup_barrier(mem_flags::mem_threadgroup);\n" +
           ind + "const uint32_t _wb_p = (" + tid + " >> 6u) * 2u; Word " + dst + " = Word((" + sw + ")[_wb_p]) | (Word((" + sw + ")[_wb_p + 1u]) << 32u);\n" +
           ind + "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
}
void MetalDialect::EmitFilterSubTileZeroSkip(const std::string &u, const std::string &, const std::string &,
                                             const std::string &tid, const std::string &ind, std::string &out) const {
    out += ind + "if ((" + tid + " & 31u) == 0u) s_wmask[" + u + "][" + tid + " >> 5u] = 0u;\n";
}
void MetalDialect::EmitFilterSubTileBallot(const std::string &pred, const std::string &u, const std::string &,
                                           const std::string &tid, const std::string &ind, std::string &out) const {
    out += ind + "const uint32_t m = uint32_t(uint64_t(simd_ballot((" + pred + ") != 0)));\n" +
           ind + "if ((" + tid + " & 31u) == 0u) s_wmask[" + u + "][" + tid + " >> 5u] = m;\n";
}
void MetalDialect::EmitFilterTileFlushWmask(const std::string &w0, const std::string &we, const std::string &tid,
                                            const std::string &ind, std::string &out) const {
    out += ind + "threadgroup_barrier(mem_flags::mem_threadgroup);\n" + ind + "if (" + tid + " < uint32_t(" + we + " - " + w0 + ")) {\n" +
           ind + "    const uint32_t su = " + tid + " >> 2u, sw = (" + tid + " & 3u) * 2u;\n" +
           ind + "    const Word w64 = Word(s_wmask[su][sw]) | (Word(s_wmask[su][sw + 1u]) << 32u);\n" +
           ind + "    d_dst_bits[" + w0 + " + " + tid + "] = w64; if (w64 != 0ULL) local_pop += Word(popcount(w64));\n" +
           ind + "}\n" + ind + "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
}
std::string MetalDialect::AtomicAddU64(const std::string &p, const std::string &v) const { return "atomicAddU64(" + p + ", " + v + ")"; }
std::string MetalDialect::AtomicOrU32(const std::string &p, const std::string &v) const { return "atomicOrU32(" + p + ", " + v + ")"; }
std::string MetalDialect::AtomicAddF64(const std::string &p, const std::string &v) const { return "atomicAddF64(" + p + ", " + v + ")"; }
std::string MetalDialect::BitsToFloatExpr(const std::string &b) const { return "asFloat(" + b + ")"; }
std::string MetalDialect::BitsToDoubleExpr(const std::string &b) const { return "asDouble(" + b + ")"; }
std::string MetalDialect::CanonicalizeNegZeroExpr(int32_t dt, const std::string &v) const {
    return (dt == TENZZA_DTYPE_F32) ? ("canonNegZeroF32(" + v + ")") : (dt == TENZZA_DTYPE_F64 ? ("canonNegZeroF64(" + v + ")") : v);
}
std::string MetalDialect::CanonicalizeNaNExpr(int32_t dt, const std::string &v) const {
    return (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64) ? ("canonicalNaN(" + v + ")") : v;
}

void MetalDialect::EmitPrelude(const StagePreludeFlags &f, std::string &out) const {
    out += kMslPreludeCore;
    if (f.project_out_struct) out += "struct ProjectOutArg { device void* data; device Word* valid_bits; device Byte* valid_u8; };\n";
    if (f.wide || f.decimal || f.fast_div128) out += kMslWide;
    if (f.in_bitset || f.fast_div || f.fast_div128 || f.int_arith || f.casts || f.logical_casts || f.calendar || f.decimal) out += kMslExpr;
    if (f.inline_str_pred_struct || f.inline_dict_str_pred || f.inline_flat_str_pred) out += kMslInlineStr;
    if (f.comp_cache) out += kMslCompCache;
}
void MetalDialect::EmitEpilogue(std::string &out) const {
    out += "#undef computeBlockChunk\n#undef packBlockBits256\n} // namespace stage\n";
}

void EmitMetalProbeDeviceHelpers(std::string &out) {
    out += R"msl(struct alignas(16) StageHashSlot16 { Word key_or_hash; uint32_t row_id, next; };
struct StageProbeHT { const device StageHashSlot16* d_slots; const device uint32_t* d_dup_next; const device Word* d_dup_key; Word ht_mask, build_rows; const device uint32_t* d_dict_remap; const device uint32_t* d_build_has_null; Int min_key; uint32_t dict_remap_len, max_chain_inline; uint8_t dir_bkt, inline_key_mode, build_has_null, key_is_signed; uint32_t _pad; };
static inline Word stageProbeHashKey64(Word k) { const Word h = combineHash64(0x243F6A8885A308D3ULL, splitMix64(k)); return h ? h : 1ULL; }
static inline bool stageProbeBuildHasNull(StageProbeHT ht) { return ht.build_has_null || (ht.d_build_has_null && *ht.d_build_has_null); }
static inline uint32_t stageProbeDictLutUnique(StageProbeHT ht, uint32_t c) { return (ht.build_rows && ht.d_dict_remap && c < ht.dict_remap_len) ? ht.d_dict_remap[c] : 0xFFFFFFFFu; }
static inline uint32_t stageProbeDictLut(StageProbeHT ht, uint32_t c, thread uint32_t& sn) { sn = 0xFFFFFFFFu; const uint32_t h = stageProbeDictLutUnique(ht, c); if (h != 0xFFFFFFFFu && ht.d_dup_next) sn = ht.d_dup_next[h]; return h; }
static inline uint32_t stageProbeLookup(StageProbeHT ht, Word k, thread uint32_t& sn) {
    sn = 0xFFFFFFFFu; if (!ht.build_rows || !ht.d_slots) return 0xFFFFFFFFu;
    if (ht.dir_bkt == 1u) { if (ht.key_is_signed ? (Int(k) < ht.min_key) : (k < Word(ht.min_key))) return 0xFFFFFFFFu; const Word i = k - Word(ht.min_key); if (i > ht.ht_mask) return 0xFFFFFFFFu; const StageHashSlot16 s = ht.d_slots[i]; sn = s.next; return s.row_id; }
    const Word h = stageProbeHashKey64(k); if (ht.inline_key_mode == 2u && !k) { const StageHashSlot16 z = ht.d_slots[ht.ht_mask + 1ULL]; sn = z.next; return z.row_id; }
    const Word tag = (ht.inline_key_mode == 1u) ? (0x100000000ULL | (k & 0xFFFFFFFFULL)) : k;
    for (Word p = h & ht.ht_mask;; p = (p + 1ULL) & ht.ht_mask) { const StageHashSlot16 s = ht.d_slots[p]; if (!s.key_or_hash) return 0xFFFFFFFFu; if (s.key_or_hash == tag) { sn = s.next; return s.row_id; } }
}
static inline bool stageProbeCandMatch(StageProbeHT ht, uint32_t cur, Word k) { return (ht.d_dup_key && (ht.dir_bkt == 1u || ht.dir_bkt == 2u)) ? (ht.d_dup_key[cur] == k) : true; }
static inline uint32_t stageProbeLookupUnique(StageProbeHT ht, Word k) { uint32_t sn = 0xFFFFFFFFu; return stageProbeLookup(ht, k, sn); }
)msl";
}

void RegisterMetalStageSinkEmitters(StageEmitter &emitter) {
    for (StageKind k : {StageKind::AGG_UNGROUPED, StageKind::AGG_GROUPED, StageKind::MULTI_SINK,
                        StageKind::TOPN_BLOCK, StageKind::POST_AGG_FINALIZE, StageKind::RADIX_SCATTER}) {
        emitter.RegisterSinkEmitter(k, EmitMetalSink);
    }
}

} // namespace tenzza::jit
