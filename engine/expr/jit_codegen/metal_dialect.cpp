// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 Apple Metal Shading Language (MSL 3.x) dialect (J12 / P1-6).
// Emits pure MSL with explicit address spaces, [[buffer(N)]] bindings, 32-bit carry atomics,
// uint2-split 64-bit simd_shuffle_down, and simd_vote::vote_t ballots; fails closed on Phase-4
// types/sinks (F64, I128, FIXED_COMP_REF, TOPN_BLOCK, RADIX_SCATTER, POST_AGG_FINALIZE, MULTI_SINK, SMEM_HASH).

#include "expr/jit_codegen/metal_dialect.hpp"
#include "expr/jit_codegen/stage_bricks_probe.hpp"
#include "expr/jit_codegen/stage_bricks_string_pred.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"

#include <cctype>
#include <string>
#include <vector>

namespace tenzza::jit {
namespace {

using std::string;
using std::to_string;

constexpr bool IsMslScalar(int32_t dt) noexcept { return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F32) || dt == TENZZA_DTYPE_BOOL; }
constexpr bool IsMslSigned(int32_t dt) noexcept { return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64; }
constexpr bool IsMslKey32(int32_t dt) noexcept { return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I32) || (dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U32) || dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_BOOL; }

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
static inline float asFloat(Word b) { return as_type<float>(uint32_t(b)); }
static inline uint32_t floatBits(float v) { return as_type<uint32_t>(v); }
static inline float canonNegZeroF32(float v) { return ((floatBits(v) & 0x7FFFFFFFu) == 0u) ? 0.0f : v; }
static inline float canonicalNaN(float v) { return (v != v) ? asFloat(0x7FC00000ul) : v; }
static inline uint32_t floatOrderKey(float v) { uint32_t b = floatBits(v); if (((b & 0x7F800000u) == 0x7F800000u) && (b & 0x007FFFFFu)) return 0xFFFFFFFFu; if ((b & 0x7FFFFFFFu) == 0u) b = 0u; return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u); }
static inline uint32_t i32OrderKey(int32_t v) { return uint32_t(v) ^ 0x80000000u; }
template<class T> static inline int compare(T a, T b) { return (a != a) ? ((b != b) ? 0 : 1) : ((b != b) ? -1 : ((a > b) - (a < b))); }
template<class T> static inline constexpr Word upper() { return ~0ul >> (64 - 8 * sizeof(T) + (T(-1) < 0)); }
template<class T> static inline constexpr Int lower() { return T(-1) < 0 ? -Int(upper<T>()) - 1 : 0; }
static inline Word magnitude(Int v) { return v < 0 ? 0ul - Word(v) : Word(v); }
static inline bool bitValid(const device Word* bits, Word r) { return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ul) != 0ul); }
static inline uint32_t volatileLoadU32(const device uint32_t* p) { return *(const device volatile uint32_t*)(p); }
static inline Word splitMix64(Word x) { x += 0x9E3779B97F4A7C15ul; x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ul; x = (x ^ (x >> 27u)) * 0x94D049BB133111EBul; return x ^ (x >> 31u); }
static inline Word combineHash64(Word s, Word v) { return splitMix64(s ^ (v + 0x9E3779B97F4A7C15ul + (s << 6u) + (s >> 2u))); }
static inline bool sipBloomTest(const device uint32_t* w, Word nb, Word kh) { if (!w || !nb) return true; Word h = combineHash64(0x243F6A8885A308D3ul, kh); if (!h) h = 1ul; const device uint32_t* b = w + (h % nb) * 16ul; const Word h2 = splitMix64(h ^ 0xA24BAED4963EE407ul); const uint32_t b0 = uint32_t(h & 511ul), b1 = uint32_t((h >> 16u) & 511ul), b2 = uint32_t(h2 & 511ul), b3 = uint32_t((h2 >> 16u) & 511ul); return ((b[b0 >> 5u] >> (b0 & 31u)) & 1u) && ((b[b1 >> 5u] >> (b1 & 31u)) & 1u) && ((b[b2 >> 5u] >> (b2 & 31u)) & 1u) && ((b[b3 >> 5u] >> (b3 & 31u)) & 1u); }
static inline uint32_t atomicOrU32(device uint32_t* p, uint32_t v) { return atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint*>(p), v, memory_order_relaxed); }
static inline uint32_t atomicMinU32(device uint32_t* p, uint32_t v) { return atomic_fetch_min_explicit(reinterpret_cast<device atomic_uint*>(p), v, memory_order_relaxed); }
static inline uint32_t atomicMaxU32(device uint32_t* p, uint32_t v) { return atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(p), v, memory_order_relaxed); }
static inline void atomicAddU64(device Word* p, Word v) { device atomic_uint* a = reinterpret_cast<device atomic_uint*>(p); const uint lo = uint(v), hi = uint(v >> 32u), o = atomic_fetch_add_explicit(a, lo, memory_order_relaxed), c = (o + lo < o) ? 1u : 0u; if (hi + c != 0u) atomic_fetch_add_explicit(a + 1u, hi + c, memory_order_relaxed); }
static inline void atomicAddI128(device uint32_t* p, Int v) { device atomic_uint* a = reinterpret_cast<device atomic_uint*>(p); const Word l = Word(v), h = (v < 0l) ? ~0ul : 0ul; uint w[4] = {uint(l), uint(l >> 32u), uint(h), uint(h >> 32u)}, c = 0u; for (uint i = 0u; i < 4u; ++i) { const uint d = w[i] + c, c1 = (d < w[i]) ? 1u : 0u; uint c2 = 0u; if (d) { const uint o = atomic_fetch_add_explicit(a + i, d, memory_order_relaxed); c2 = (o + d < o) ? 1u : 0u; } c = c1 + c2; } }
static inline Word simdShuffleDownU64(Word v, uint16_t d) { return as_type<Word>(simd_shuffle_down(as_type<uint2>(v), d)); }
static inline Word simdReduceSumU64(Word v) { for (uint16_t o = 16u; o > 0u; o >>= 1u) v += simdShuffleDownU64(v, o); return v; }
static inline Int simdReduceMinI64(Int v) { for (uint16_t o = 16u; o > 0u; o >>= 1u) { const Int x = Int(simdShuffleDownU64(Word(v), o)); if (x < v) v = x; } return v; }
static inline Int simdReduceMaxI64(Int v) { for (uint16_t o = 16u; o > 0u; o >>= 1u) { const Int x = Int(simdShuffleDownU64(Word(v), o)); if (x > v) v = x; } return v; }
static inline void stageComputeBlockChunk(Word nr, Word tr, uint bid, uint gdim, thread Word& b0, thread Word& b1) { const Word tt = (nr + tr - 1ul) / tr, pb = (tt + Word(gdim) - 1ul) / Word(gdim), t0 = Word(bid) * pb, t1 = (t0 + pb < tt) ? (t0 + pb) : tt; b0 = t0 * tr; const Word re = t1 * tr; b1 = (re < nr) ? re : nr; }
static inline void stagePackBlockBits256(threadgroup uint32_t* sw, int pred, Word br, Word nr, device Word* dst, uint tid, uint lane, uint sgid) { const uint32_t m = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(pred != 0))); if (lane == 0u) sw[sgid] = m; threadgroup_barrier(mem_flags::mem_threadgroup); if (tid < 4u) { const Word wi = (br >> 6u) + Word(tid); if ((wi << 6u) < nr) dst[wi] = Word(sw[tid * 2u]) | (Word(sw[tid * 2u + 1u]) << 32u); } }
#define computeBlockChunk(nr, tr, b, e) stageComputeBlockChunk((nr), (tr), msl_bid, msl_gdim, (b), (e))
#define packBlockBits256(sw, pr, br, nr, dst) stagePackBlockBits256((sw), (pr), (br), (nr), (dst), msl_tid, msl_lane, msl_sgid)
)msl";

constexpr char kMslExpr[] = R"msl(struct InBitset64 { Word base, mask; bool ok; };
template<class T> static inline InBitset64 buildInBitset(constant Word* c, const thread uint16_t* s, uint32_t n) { T lo = static_cast<T>(c[s[0]]), hi = lo; for (uint32_t i = 1u; i < n; ++i) { const T v = static_cast<T>(c[s[i]]); if (v < lo) lo = v; if (v > hi) hi = v; } const Word wl = (T(-1) < 0) ? Word(Int(lo)) : Word(lo), wh = (T(-1) < 0) ? Word(Int(hi)) : Word(hi); if (wh - wl >= 64ul) return {0ul, 0ul, false}; Word m = 0ul; for (uint32_t i = 0u; i < n; ++i) { const T v = static_cast<T>(c[s[i]]); m |= 1ul << (((T(-1) < 0) ? Word(Int(v)) : Word(v)) - wl); } return {wl, m, true}; }
static inline bool evalInBitset64(InBitset64 bs, Word v, bool s) { return !(s ? (Int(v) < Int(bs.base)) : (v < bs.base)) && ((v - bs.base) < 64ul) && (((bs.mask >> (v - bs.base)) & 1ul) != 0ul); }
template<class T> static inline bool evalInSet64(InBitset64 bs, T v, constant Word* c, const thread uint16_t* s, uint32_t n) { if (bs.ok) return evalInBitset64(bs, (T(-1) < 0) ? Word(Int(v)) : Word(v), T(-1) < 0); for (uint32_t i = 0u; i < n; ++i) if (v == static_cast<T>(c[s[i]])) return true; return false; }
struct FastDivU64 { Word d, m_prime; uint8_t shift, flags; };
template<class T> static inline FastDivU64 makeFastDivInt(Word raw) { const T tv = static_cast<T>(raw); const Word d = (T(-1) < 0) ? magnitude(Int(tv)) : Word(tv); return {d, 0ul, 0u, uint8_t((!d ? 2u : 0u) | ((T(-1) < 0 && Int(tv) < 0) ? 4u : 0u))}; }
template<class T, int Op> static inline Cell<T> fastDivModInt(T l, FastDivU64 fd) { if (fd.flags & 2u) return missing<T>(); const Int dv = (fd.flags & 4u) ? -Int(fd.d) : Int(fd.d); return good(T((Op == 28) ? (Int(l) % dv) : (Int(l) / dv))); }
template<class T, int Op> static inline Cell<T> arithmetic(T l, T r) { if ((Op == 6 || Op == 27 || Op == 28) && !r) return missing<T>(); return good(T((Op == 3) ? (l + r) : (Op == 4) ? (l - r) : (Op == 5) ? (l * r) : (Op == 28) ? (l % r) : (l / r))); }
template<class D, class S> static inline Cell<D> convert(S v, bool) { return good(static_cast<D>(v)); }
template<class T> static inline Cell<T> temporal(int, Int v, Int = 0) { return good(static_cast<T>(v)); }
)msl";

constexpr char kMslInlineStr[] = R"msl(struct alignas(8) StageInlineStrPredDev { const device void* ptr0; const device void* ptr1; const device Word* d_valid_bits; Word pat_lo, pat_hi; uint32_t card_or_len; Byte op, invert, pat_len, _pad; };
static inline Cell<Byte> stageEvalDictBitmapPred(StageInlineStrPredDev sp, uint32_t code, bool rv) { if (!rv || !sp.ptr0 || code == 0xFFFFFFFFu || code >= sp.card_or_len) return missing<Byte>(); const bool bit = ((static_cast<const device Word*>(sp.ptr0)[code >> 6u] >> (code & 63u)) & 1ul) != 0ul; return good<Byte>(Byte((sp.invert ? !bit : bit) ? 1u : 0u)); }
static inline Cell<Byte> stageEvalFlatShortStrPred(StageInlineStrPredDev sp, Word row) {
    if (sp.d_valid_bits && !bitValid(sp.d_valid_bits, row)) return missing<Byte>();
    if (!sp.ptr0 || sp.pat_len > 16u || sp.op > 2u) return missing<Byte>();
    const device uint32_t* offs = static_cast<const device uint32_t*>(sp.ptr0); const uint32_t beg = offs[row], end = offs[row + 1ul]; if (end < beg) return missing<Byte>();
    const uint32_t len = end - beg; if (sp.pat_len > 0u && len > 0u && !sp.ptr1) return missing<Byte>();
    bool m = (sp.op == 2u) ? (len >= uint32_t(sp.pat_len)) : (len == uint32_t(sp.pat_len));
    if (m && sp.pat_len > 0u) { const device Byte* ch = static_cast<const device Byte*>(sp.ptr1); for (uint32_t i = 0u; i < uint32_t(sp.pat_len); ++i) if (ch[Word(beg) + Word(i)] != Byte(((i < 8u) ? (sp.pat_lo >> (i * 8u)) : (sp.pat_hi >> ((i - 8u) * 8u))) & 0xFFul)) { m = false; break; } }
    const bool raw = (sp.op == 1u) ? !m : m; return good<Byte>(Byte((sp.invert ? !raw : raw) ? 1u : 0u));
}
)msl";

constexpr char kMslGlobalHashHelper[] = R"msl(struct StageMetalAggSlot { device uint32_t* u32; device Word* u64; device Word* cnt; };
static inline uint32_t stageInsertGlobalKey32(uint32_t pk, bool is_null, uint32_t ht_cap, device uint32_t* d_ht_keys, device uint32_t* d_sent_used) {
    if (is_null) { atomicOrU32(&d_sent_used[1], 1u); return ht_cap + 1u; }
    if (pk == 0xFFFFFFFFu) { atomicOrU32(&d_sent_used[0], 1u); return ht_cap; }
    device atomic_uint* ak = reinterpret_cast<device atomic_uint*>(d_ht_keys);
    const uint32_t mask = ht_cap - 1u, lim = (ht_cap < 256u) ? ht_cap : 256u;
    for (uint32_t pr = 0u, sl = uint32_t(splitMix64(Word(pk))) & mask; pr < lim; ++pr, sl = (sl + 1u) & mask) {
        uint32_t cur = atomic_load_explicit(&ak[sl], memory_order_relaxed);
        while (cur == 0xFFFFFFFFu) { uint32_t exp = 0xFFFFFFFFu; if (atomic_compare_exchange_weak_explicit(&ak[sl], &exp, pk, memory_order_relaxed, memory_order_relaxed)) return sl; cur = exp; }
        if (cur == pk) return sl;
    }
    return 0xFFFFFFFFu;
}
)msl";

string FormatMslParam(const string &raw, std::size_t idx) {
    const string attr = " [[buffer(" + to_string(idx) + ")]]";
    if (raw.find("device ") != string::npos || raw.find("constant ") != string::npos) return raw + attr;
    const std::size_t sp = raw.rfind(' ');
    return (sp == string::npos) ? ("constant " + raw + attr) : ("constant " + raw.substr(0u, sp) + "& " + raw.substr(sp + 1u) + attr);
}

string MslOrd32(int32_t dt, const string &v) {
    return (dt == TENZZA_DTYPE_F32) ? ("floatOrderKey(" + v + ")") : (IsMslSigned(dt) ? ("i32OrderKey(int32_t(" + v + "))") : ("uint32_t(" + v + ")"));
}

bool EmitMetalAggSink(BrickEmitContext &ctx, uint32_t &smem_out, string &err) {
    if (ctx.dialect.Kind() != DialectKind::METAL) { err = "MetalAggSink: requires METAL"; return false; }
    const auto &s = ctx.ir.sink; const auto &d = ctx.dialect;
    ctx.flags.block_chunk = ctx.flags.hash64 = ctx.flags.atomic_u64 = true;
    const bool has_f = (ctx.ir.has_input_filter_bitmask != 0u || s.has_global_filter_bitmask != 0u);
    if (has_f) ctx.flags.bit_valid = true;
    uint32_t smem = 256u; string ind, ins, inr, decls, linit, rbody, bfinal, helpers;
    if (!FilterBrick::EmitBlockSetup(ctx, ind, ins, inr, &smem)) { err = ctx.error; return false; }
    decls = ind; std::vector<string> ep; ctx.in_row_do_loop = true;
    if (ctx.ir.kind == StageKind::AGG_UNGROUPED) {
        helpers = "struct StageMetalA0Partial { Word lo, hi, cnt; };\n";
        decls += "    " + d.SharedDecl("Word", "s_red", "[8]") + "\n    " + d.SharedDecl("Word", "s_red2", "[8]") + "\n";
        ep = {d.GlobalPtr("StageMetalA0Partial") + " d_partials"};
        for (uint8_t a = 0u; a < s.num_aggs; ++a) {
            const string as = to_string(a); const int32_t op = s.aggs[a].agg_op; const bool mm = (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX);
            linit += (op == TENZZA_AGG_OP_MIN) ? ("    Int loc_v" + as + " = 0x7FFFFFFFFFFFFFFFl; Word loc_c" + as + " = 0ul;\n")
                   : (op == TENZZA_AGG_OP_MAX) ? ("    Int loc_v" + as + " = -0x7FFFFFFFFFFFFFFFl - 1l; Word loc_c" + as + " = 0ul;\n") : ("    Word loc_v" + as + " = 0ul, loc_c" + as + " = 0ul;\n");
            const string rv = (op == TENZZA_AGG_OP_MIN) ? ("Word(simdReduceMinI64(loc_v" + as + "))") : (op == TENZZA_AGG_OP_MAX) ? ("Word(simdReduceMaxI64(loc_v" + as + "))") : ("simdReduceSumU64(loc_v" + as + ")");
            bfinal += "    { const Word sv = " + rv + ", sc = simdReduceSumU64(loc_c" + as + "); if (msl_lane == 0u) { s_red[msl_sgid] = sv; s_red2[msl_sgid] = sc; }\n      " + d.BlockBarrier() +
                      "\n      if (tid == 0u && d_partials) { Word tv = s_red[0], tc = 0ul; for (uint32_t i = 0u; i < 8u; ++i) { tc += s_red2[i]; if (i > 0u) " +
                      (mm ? (string(op == TENZZA_AGG_OP_MIN ? "if (Int(s_red[i]) < Int(tv)) tv = s_red[i];" : "if (Int(s_red[i]) > Int(tv)) tv = s_red[i];")) : string("tv += s_red[i];")) +
                      " } d_partials[" + d.BlockIdxX() + " * " + to_string(s.num_aggs) + "u + " + as + "u] = {tv, 0ul, tc}; }\n      " + d.BlockBarrier() + "\n    }\n";
        }
    } else if (s.agg_mode == StageAggMode::DIRECT_ARRAY) {
        helpers = "struct StageMetalAggSlot { device uint32_t* u32; device Word* u64; device Word* cnt; };\n";
        ep = {"Word direct_min_key", "Word direct_range", d.GlobalPtr("uint32_t") + " d_occ", d.ConstPtr("StageMetalAggSlot") + " d_aggs"};
    } else {
        helpers = kMslGlobalHashHelper;
        ep = {"uint32_t ht_cap", d.GlobalPtr("uint32_t") + " d_ht_keys", d.GlobalPtr("uint32_t") + " d_sent_used", d.ConstPtr("StageMetalAggSlot") + " d_aggs"};
    }
    if (!ProbeBrick::EmitFiltersAndProbes(ctx, has_f, true, "active", "            ", rbody, err,
            [&](BrickEmitContext &bctx, const string &, const string &ind2, string &rb, string &e) -> bool {
        if (bctx.ir.kind == StageKind::AGG_GROUPED) {
            const uint8_t kr = s.key_regs[0]; if (!ComputeBrick::EmitExprCone(bctx, kr, ind2, rb)) { e = bctx.error; return false; }
            const string kn = "r" + to_string(kr);
            if (s.agg_mode == StageAggMode::DIRECT_ARRAY) {
                rb += ind2 + "Word sl = direct_range; if (" + kn + ".valid) { sl = " + (IsMslSigned(s.key_dtypes[0]) ? ("Word(Int(" + kn + ".value))") : ("Word(" + kn + ".value)")) +
                      " - direct_min_key; if (sl >= direct_range) { local_fb = true; local_aborted = true; active = false; break; } }\n" +
                      ind2 + "if (d_occ) atomicOrU32(&d_occ[sl >> 5u], 1u << uint32_t(sl & 31ul));\n";
            } else {
                rb += ind2 + "const uint32_t sl32 = stageInsertGlobalKey32(" + kn + ".valid ? " + MslOrd32(s.key_dtypes[0], kn + ".value") + " : 0u, !" + kn + ".valid, ht_cap, d_ht_keys, d_sent_used);\n" +
                      ind2 + "if (sl32 == 0xFFFFFFFFu) { local_fb = true; local_aborted = true; active = false; break; }\n" + ind2 + "const Word sl = Word(sl32);\n";
            }
        }
        for (uint8_t a = 0u; a < s.num_aggs; ++a) {
            const auto &ag = s.aggs[a]; const string as = to_string(a);
            if (ag.has_val && !ComputeBrick::EmitExprCone(bctx, ag.val_reg, ind2, rb)) { e = bctx.error; return false; }
            const string fc = ag.has_filter_mask ? ("(!d_cols->d_agg_filter[" + to_string(ag.filter_mask_idx) + "u] || bitValid(d_cols->d_agg_filter[" + to_string(ag.filter_mask_idx) + "u], r))") : "true";
            const string rn = ag.has_val ? ("r" + to_string(ag.val_reg)) : string();
            if (bctx.ir.kind == StageKind::AGG_UNGROUPED) {
                if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR) rb += ind2 + "if (" + fc + ") { ++loc_v" + as + "; ++loc_c" + as + "; }\n";
                else if (ag.agg_op == TENZZA_AGG_OP_COUNT) rb += ind2 + "if (" + fc + " && " + rn + ".valid) { ++loc_v" + as + "; ++loc_c" + as + "; }\n";
                else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128) rb += ind2 + "if (" + fc + " && " + rn + ".valid) { loc_v" + as + " += Word(Int(" + rn + ".value)); ++loc_c" + as + "; }\n";
                else if (ag.agg_op == TENZZA_AGG_OP_MIN) rb += ind2 + "if (" + fc + " && " + rn + ".valid) { const Int _v = Int(" + rn + ".value); if (_v < loc_v" + as + ") loc_v" + as + " = _v; ++loc_c" + as + "; }\n";
                else if (ag.agg_op == TENZZA_AGG_OP_MAX) rb += ind2 + "if (" + fc + " && " + rn + ".valid) { const Int _v = Int(" + rn + ".value); if (_v > loc_v" + as + ") loc_v" + as + " = _v; ++loc_c" + as + "; }\n";
            } else {
                if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR) rb += ind2 + "if (" + fc + ") atomicAddU64(&d_aggs[" + as + "u].u64[sl], 1ul);\n";
                else if (ag.agg_op == TENZZA_AGG_OP_COUNT) rb += ind2 + "if (" + fc + " && " + rn + ".valid) atomicAddU64(&d_aggs[" + as + "u].u64[sl], 1ul);\n";
                else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128) rb += ind2 + "if (" + fc + " && " + rn + ".valid) { atomicAddI128(&d_aggs[" + as + "u].u32[sl * 4ul], Int(" + rn + ".value)); atomicAddU64(&d_aggs[" + as + "u].cnt[sl], 1ul); }\n";
                else if (ag.agg_op == TENZZA_AGG_OP_MIN) rb += ind2 + "if (" + fc + " && " + rn + ".valid) { atomicMinU32(&d_aggs[" + as + "u].u32[sl], " + MslOrd32(ag.val_dtype, rn + ".value") + "); atomicAddU64(&d_aggs[" + as + "u].cnt[sl], 1ul); }\n";
                else if (ag.agg_op == TENZZA_AGG_OP_MAX) rb += ind2 + "if (" + fc + " && " + rn + ".valid) { atomicMaxU32(&d_aggs[" + as + "u].u32[sl], " + MslOrd32(ag.val_dtype, rn + ".value") + "); atomicAddU64(&d_aggs[" + as + "u].cnt[sl], 1ul); }\n";
            }
        }
        return true;
    })) return false;
    ctx.in_row_do_loop = false;
    std::vector<string> p = {d.ConstPtr("StageKernelCols") + " d_cols", d.ConstPtr("Word") + " d_consts", d.GlobalPtr("Word", true) + " d_in_filter", "Word num_rows"};
    p.insert(p.end(), ep.begin(), ep.end());
    p.push_back(d.GlobalPtr("uint32_t") + " d_flags"); p.push_back(d.GlobalPtr("uint32_t", true) + " d_abort_flag"); p.push_back(d.GlobalPtr("Byte", true) + " d_string_preds");
    ProbeBrick::AppendKernelParamIfNeeded(ctx, p); AppendInlineStrPredParamIfNeeded(ctx, p);
    string ph; ProbeBrick::EmitHelpersIfNeeded(ctx, ph);
    ctx.sections.custom_kernel_body = ph + helpers + d.KernelEntryHeader(ctx.entry_name, ctx.block_threads, 2u, p) + decls +
        "    (void)d_cols; (void)d_consts; (void)d_in_filter; (void)d_abort_flag; (void)d_string_preds; const uint32_t tid = " + d.ThreadIdxX() + ";\n" + ins + "    " + d.BlockBarrier() + "\n" + inr + linit +
        "    bool local_ovf = false, local_fb = false, local_aborted = false;\n    Word row_begin = 0ul, row_end = 0ul; computeBlockChunk(num_rows, 256ul, row_begin, row_end);\n"
        "    for (Word block_row = row_begin; block_row < row_end; block_row += 256ul) {\n        const Word r = block_row + tid; bool active = (r < row_end) && !local_aborted;\n        do {\n            if (!active) break;\n" + rbody + "        } while (false);\n    }\n" + bfinal +
        "    if (d_flags) { if (local_ovf) " + d.AtomicOrU32("&d_flags[0]", "1u") + "; if (local_fb) " + d.AtomicOrU32("&d_flags[1]", "1u") + "; }\n}\n";
    smem_out = smem; return true;
}

} // namespace

bool ValidateMetalStageSupport(const StageIR &ir, std::string &err) {
    if (ir.kind != StageKind::EXPR_PROJECT && ir.kind != StageKind::FILTER_BITMASK && ir.kind != StageKind::AGG_UNGROUPED && ir.kind != StageKind::AGG_GROUPED) { err = "MetalDialect: StageKind unsupported on Metal (Phase 4 P4-8)"; return false; }
    if (ir.kind == StageKind::EXPR_PROJECT && ir.sink.dual_scalar_sum != 0u) { err = "MetalDialect: dual_scalar_sum (F64) unsupported on Metal"; return false; }
    for (const auto &c : ir.col_loads.entries) {
        if (c.source_kind == StageSourceKind::FIXED_COMP_REF || c.source_kind == StageSourceKind::VARCHAR_SHORT_STR128 || (c.source_kind == StageSourceKind::INDEXED_GATHER && static_cast<StageSourceKind>(c.gather_target_kind) == StageSourceKind::FIXED_COMP_REF)) { err = "MetalDialect: FIXED_COMP_REF/VARCHAR_SHORT_STR128 unsupported on Metal"; return false; }
        if (c.source_kind != StageSourceKind::VARCHAR_DICT_REF && c.source_kind != StageSourceKind::VARCHAR_DICT_TRANSIENT && c.dtype != TENZZA_DTYPE_VARCHAR && !IsMslScalar(c.dtype)) { err = "MetalDialect: F64/I128 column unsupported on Metal"; return false; }
    }
    for (const auto &ins : ir.instrs) if (ins.result_dtype != TENZZA_DTYPE_VARCHAR && !IsMslScalar(static_cast<int32_t>(ins.result_dtype))) { err = "MetalDialect: F64/I128 expr unsupported on Metal"; return false; }
    for (const auto &il : ir.in_lists) if (!IsMslScalar(il.dtype)) { err = "MetalDialect: F64/I128 IN_LIST unsupported on Metal"; return false; }
    for (const auto &pr : ir.probes) for (uint8_t k = 0u; k < pr.num_keys; ++k) if (!IsMslScalar(pr.key_dtypes[k])) { err = "MetalDialect: F64/I128 ProbeBrick key unsupported on Metal"; return false; }
    if (ir.kind == StageKind::EXPR_PROJECT) { for (uint8_t p = 0u; p < ir.sink.num_project_cols; ++p) if (!IsMslScalar(ir.sink.project_dtypes[p])) { err = "MetalDialect: F64/I128 project output unsupported on Metal"; return false; } }
    else if (ir.kind == StageKind::AGG_UNGROUPED || ir.kind == StageKind::AGG_GROUPED) {
        if (ir.kind == StageKind::AGG_GROUPED) {
            if (ir.sink.agg_mode == StageAggMode::SMEM_HASH) { err = "MetalDialect: SMEM_HASH unsupported on Metal (Phase 4 P4-8)"; return false; }
            if (ir.sink.num_keys != 1u || !IsMslScalar(ir.sink.key_dtypes[0])) { err = "MetalDialect: AGG_GROUPED requires 1 supported key on Metal"; return false; }
            if (ir.sink.agg_mode == StageAggMode::GLOBAL_HASH && !IsMslKey32(ir.sink.key_dtypes[0])) { err = "MetalDialect: GLOBAL_HASH 64-bit key unsupported on Metal"; return false; }
        }
        for (uint8_t a = 0u; a < ir.sink.num_aggs; ++a) {
            const auto &ag = ir.sink.aggs[a];
            if (ag.checked_i128 || (ag.agg_op != TENZZA_AGG_OP_COUNT_STAR && ag.agg_op != TENZZA_AGG_OP_COUNT && ag.agg_op != TENZZA_AGG_OP_SUM_I128 && ag.agg_op != TENZZA_AGG_OP_MIN && ag.agg_op != TENZZA_AGG_OP_MAX)) { err = "MetalDialect: agg_op unsupported on Metal"; return false; }
            if (ag.has_val && !IsMslScalar(ag.val_dtype)) { err = "MetalDialect: F64/I128 agg value unsupported on Metal"; return false; }
            if (ir.kind == StageKind::AGG_GROUPED && (ag.agg_op == TENZZA_AGG_OP_MIN || ag.agg_op == TENZZA_AGG_OP_MAX) && !IsMslKey32(ag.val_dtype)) { err = "MetalDialect: 64-bit grouped MIN/MAX unsupported on Metal"; return false; }
        }
    }
    return true;
}

void NormalizeMslIntSuffixes(std::string &src) {
    string out; out.reserve(src.size()); const std::size_t n = src.size();
    auto is_id = [&](std::size_t k) { return k < n && (std::isalnum(static_cast<unsigned char>(src[k])) || src[k] == '_'); };
    for (std::size_t i = 0u; i < n;) {
        if (i + 1u < n && src[i] == '/' && src[i + 1u] == '*') { const std::size_t e = src.find("*/", i + 2u), nx = (e == string::npos) ? n : e + 2u; out.append(src, i, nx - i); i = nx; continue; }
        if ((i == 0u || !is_id(i - 1u)) && std::isdigit(static_cast<unsigned char>(src[i]))) {
            std::size_t j = i;
            if (src[j] == '0' && j + 1u < n && (src[j + 1u] == 'x' || src[j + 1u] == 'X')) { j += 2u; while (j < n && std::isxdigit(static_cast<unsigned char>(src[j]))) ++j; }
            else while (j < n && std::isdigit(static_cast<unsigned char>(src[j]))) ++j;
            if (j + 3u <= n && src.compare(j, 3u, "ULL") == 0 && !is_id(j + 3u)) { out.append(src, i, j - i); out += "ul"; i = j + 3u; continue; }
            if (j + 2u <= n && src.compare(j, 2u, "LL") == 0 && !is_id(j + 2u)) { out.append(src, i, j - i); out += "l"; i = j + 2u; continue; }
            out.append(src, i, j - i); i = j; continue;
        }
        out.push_back(src[i++]);
    }
    src = std::move(out);
}

std::string MetalDialect::ScalarTypeName(int32_t dt) const {
    switch (dt) {
    case TENZZA_DTYPE_I8: return "int8_t"; case TENZZA_DTYPE_I16: return "int16_t"; case TENZZA_DTYPE_I32: return "int32_t"; case TENZZA_DTYPE_I64: return "Int";
    case TENZZA_DTYPE_U8: return "uint8_t"; case TENZZA_DTYPE_U16: return "uint16_t"; case TENZZA_DTYPE_U32: return "uint32_t"; case TENZZA_DTYPE_U64: return "Word";
    case TENZZA_DTYPE_F32: return "float"; case TENZZA_DTYPE_BOOL: return "Byte"; default: return {};
    }
}
std::string MetalDialect::KernelEntryHeader(const std::string &name, uint32_t, uint32_t, const std::vector<std::string> &params) const {
    string h = "kernel void " + name + "(\n";
    for (std::size_t i = 0u; i < params.size(); ++i) h += "    " + FormatMslParam(params[i], i) + ",\n";
    return h + "    uint msl_tid [[thread_position_in_threadgroup]], uint msl_bid [[threadgroup_position_in_grid]],\n"
               "    uint msl_gdim [[threadgroups_per_grid]], uint msl_bdim [[threads_per_threadgroup]],\n"
               "    uint msl_lane [[thread_index_in_simdgroup]], uint msl_sgid [[simdgroup_index_in_threadgroup]]) {\n    (void)msl_bdim; (void)msl_lane; (void)msl_sgid;\n";
}
void MetalDialect::EmitWaveBallot64(const std::string &pred, const std::string &dst, const std::string &sw, const std::string &tid, const std::string &ind, std::string &out) const {
    out += ind + "const uint32_t _wb_m = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot((" + pred + ") != 0)));\n" +
           ind + "if ((" + tid + " & 31u) == 0u) (" + sw + ")[" + tid + " >> 5u] = _wb_m;\n" + ind + "threadgroup_barrier(mem_flags::mem_threadgroup);\n" +
           ind + "const uint32_t _wb_p = (" + tid + " >> 6u) * 2u; Word " + dst + " = Word((" + sw + ")[_wb_p]) | (Word((" + sw + ")[_wb_p + 1u]) << 32u);\n" + ind + "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
}
void MetalDialect::EmitFilterSubTileZeroSkip(const std::string &u, const std::string &, const std::string &, const std::string &tid, const std::string &ind, std::string &out) const {
    out += ind + "if ((" + tid + " & 31u) == 0u) s_wmask[" + u + "][" + tid + " >> 5u] = 0u;\n";
}
void MetalDialect::EmitFilterSubTileBallot(const std::string &pred, const std::string &u, const std::string &, const std::string &tid, const std::string &ind, std::string &out) const {
    out += ind + "const uint32_t m = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot((" + pred + ") != 0)));\n" + ind + "if ((" + tid + " & 31u) == 0u) s_wmask[" + u + "][" + tid + " >> 5u] = m;\n";
}
void MetalDialect::EmitFilterTileFlushWmask(const std::string &w0, const std::string &we, const std::string &tid, const std::string &ind, std::string &out) const {
    out += ind + "threadgroup_barrier(mem_flags::mem_threadgroup);\n" + ind + "if (" + tid + " < uint32_t(" + we + " - " + w0 + ")) {\n" +
           ind + "    const uint32_t su = " + tid + " >> 2u, sw = (" + tid + " & 3u) * 2u; const Word w64 = Word(s_wmask[su][sw]) | (Word(s_wmask[su][sw + 1u]) << 32u);\n" +
           ind + "    d_dst_bits[" + w0 + " + " + tid + "] = w64; if (w64 != 0ul) local_pop += Word(popcount(w64));\n" + ind + "}\n" + ind + "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
}
void MetalDialect::EmitPrelude(const StagePreludeFlags &f, std::string &out) const {
    out += kMslPreludeCore;
    if (f.project_out_struct) out += "struct ProjectOutArg { device void* data; device Word* valid_bits; device Byte* valid_u8; };\n";
    if (f.in_bitset || f.fast_div || f.int_arith || f.casts || f.logical_casts || f.calendar) out += kMslExpr;
    if (f.inline_str_pred_struct || f.inline_dict_str_pred || f.inline_flat_str_pred) out += kMslInlineStr;
    out += "} // namespace stage\nusing namespace stage;\n";
}
void EmitMetalProbeDeviceHelpers(std::string &out) {
    out += R"msl(struct alignas(16) StageHashSlot16 { Word key_or_hash; uint32_t row_id, next; };
struct StageProbeHT { const device StageHashSlot16* d_slots; const device uint32_t* d_dup_next; const device Word* d_dup_key; Word ht_mask, build_rows; const device uint32_t* d_dict_remap; const device uint32_t* d_build_has_null; Int min_key; uint32_t dict_remap_len, max_chain_inline; uint8_t dir_bkt, inline_key_mode, build_has_null, key_is_signed; uint32_t _pad; };
static inline Word stageProbeHashKey64(Word k) { const Word h = combineHash64(0x243F6A8885A308D3ul, splitMix64(k)); return h ? h : 1ul; }
static inline bool stageProbeBuildHasNull(StageProbeHT ht) { return ht.build_has_null || (ht.d_build_has_null && *ht.d_build_has_null); }
static inline uint32_t stageProbeDictLutUnique(StageProbeHT ht, uint32_t c) { return (ht.build_rows && ht.d_dict_remap && c < ht.dict_remap_len) ? ht.d_dict_remap[c] : 0xFFFFFFFFu; }
static inline uint32_t stageProbeDictLut(StageProbeHT ht, uint32_t c, thread uint32_t& sn) { sn = 0xFFFFFFFFu; const uint32_t h = stageProbeDictLutUnique(ht, c); if (h != 0xFFFFFFFFu && ht.d_dup_next) sn = ht.d_dup_next[h]; return h; }
static inline uint32_t stageProbeLookup(StageProbeHT ht, Word k, thread uint32_t& sn) {
    sn = 0xFFFFFFFFu; if (!ht.build_rows || !ht.d_slots) return 0xFFFFFFFFu;
    if (ht.dir_bkt == 1u) { if (ht.key_is_signed ? (Int(k) < ht.min_key) : (k < Word(ht.min_key))) return 0xFFFFFFFFu; const Word i = k - Word(ht.min_key); if (i > ht.ht_mask) return 0xFFFFFFFFu; const StageHashSlot16 s = ht.d_slots[i]; sn = s.next; return s.row_id; }
    const Word h = stageProbeHashKey64(k); if (ht.inline_key_mode == 2u && !k) { const StageHashSlot16 z = ht.d_slots[ht.ht_mask + 1ul]; sn = z.next; return z.row_id; }
    const Word tag = (ht.inline_key_mode == 1u) ? (0x100000000ul | (k & 0xFFFFFFFFul)) : k;
    for (Word p = h & ht.ht_mask;; p = (p + 1ul) & ht.ht_mask) { const StageHashSlot16 s = ht.d_slots[p]; if (!s.key_or_hash) return 0xFFFFFFFFu; if (s.key_or_hash == tag) { sn = s.next; return s.row_id; } }
}
static inline bool stageProbeCandMatch(StageProbeHT ht, uint32_t cur, Word k) { return (ht.d_dup_key && (ht.dir_bkt == 1u || ht.dir_bkt == 2u)) ? (ht.d_dup_key[cur] == k) : true; }
static inline uint32_t stageProbeLookupUnique(StageProbeHT ht, Word k) { uint32_t sn = 0xFFFFFFFFu; return stageProbeLookup(ht, k, sn); }
)msl";
}
void RegisterMetalStageSinkEmitters(StageEmitter &emitter) {
    emitter.RegisterSinkEmitter(StageKind::AGG_UNGROUPED, EmitMetalAggSink);
    emitter.RegisterSinkEmitter(StageKind::AGG_GROUPED, EmitMetalAggSink);
}

} // namespace tenzza::jit
