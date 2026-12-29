// SPDX-License-Identifier: Apache-2.0
// Whole-stage E5 JIT IR lowering, Mode A0/B1-B3/F0 kernel assembly, and permanent
// non-blocking async module cache backed by persistent on-disk cubin/ptx/hsaco caching.

#include "fused_agg_jit.hpp"
#include "fused_agg_nkey.hpp"
#include "fused_agg_snippets.hpp"
#include "fused_filter_jit.hpp"
#include "jit_cache.hpp"
#include "jit_disk_cache.hpp"
#include "jit_lane_refill.hpp"
#include "rtc_loader.hpp"

#include "expr/expr_cast_spec.hpp"
#include "expr/expr_row_errors.hpp"
#include "runtime/runtime_policy.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace tenzza::jit {
namespace detail {
bool EmitLazyAndFilter(const FusedAggStructuralIR &ir, const std::string &prefix,
                       const std::string &indent, ExprEmitFlags &flags,
                       std::vector<bool> &col_loaded, std::string &body,
                       bool set_pred_on_pass);
} // namespace detail
namespace {

using std::string;
using std::to_string;
using detail::CompEmitConfig;
using detail::EmitColumnLoad;
using detail::EmitCompCacheSupport;
using detail::EmitExprCode;
using detail::EmitFusedNKeyPack;
using detail::EmitGlobalHtProbeHelpers;
using detail::EmitLazyAndFilter;
using detail::EmitSipBloomCheck;
using detail::EmitSmemHtHelpers;
using detail::ExprEmitFlags;

class Fnv128 {
    using Word128 = unsigned __int128;
    Word128 state_ = (Word128{0x6c62272e07bb0142ULL} << 64u) | 0x62b821756295c58dULL;
public:
    void Byte(uint8_t b) { state_ = (state_ ^ b) * ((Word128{1} << 88u) | 0x13bu); }
    void U16(uint16_t v) { Byte(uint8_t(v & 0xFFu)); Byte(uint8_t(v >> 8u)); }
    void U64(uint64_t v) { for (unsigned s = 0u; s < 64u; s += 8u) Byte(uint8_t(v >> s)); }
    void Finish(uint64_t &lo, uint64_t &hi) const { lo = uint64_t(state_); hi = uint64_t(state_ >> 64u); }
};

constexpr const char *kScalarCTypes[13] = {
    "signed char", "short", "int", "Int", "Byte", "unsigned short",
    "unsigned int", "Word", "float", "double", "Byte", nullptr, "Wide"
};

bool IsScalarJitDType(uint8_t dt) { return dt <= TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_I128; }
bool IsNarrowIntDType(uint8_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 ||
           dt == TENZZA_DTYPE_BOOL;
}
uint64_t NextPow2U64(uint64_t v) {
    if (v <= 1ULL) return 1ULL;
    --v; v |= v >> 1u; v |= v >> 2u; v |= v >> 4u; v |= v >> 8u; v |= v >> 16u; v |= v >> 32u;
    return v + 1ULL;
}

void EmitFlatPointerHoists(const FusedAggStructuralIR &ir, string &body) {
    for (uint32_t a = 0u; a < ir.num_aggs; ++a)
        if (ir.aggs[a].has_agg_filter != 0u)
            body += "    const Word *__restrict__ af" + to_string(a) + "_bits = d_cols->d_agg_filter[" + to_string(a) + "];\n";
}

void EmitLaneRefillDispatch(string &body, const string &indent, const string &consume_call_prefix) {
    body += indent + "uint32_t wid = 0u, lane = 0u, in_off = 0u, wcnt = 0u, nw = 8u;\n" +
            indent + "laneRefillBallot(passed ? 1 : 0, tid, wid, lane, in_off, wcnt, nw);\n" +
            indent + "if (lane == 0u) s_refill.wave_counts[wid] = wcnt;\n" +
            indent + "__syncthreads();\n" +
            indent + "uint32_t wbase = 0u, tsurv = 0u;\n" +
            indent + "for (uint32_t w = 0u; w < nw; ++w) { const uint32_t c = s_refill.wave_counts[w]; if (w < wid) wbase += c; tsurv += c; }\n" +
            indent + "__syncthreads();\n" +
            indent + "bool run_now = false; Word run_r = r;\n" +
            indent + "if (tsurv >= 192u) {\n" +
            indent + "    run_now = passed;\n" +
            indent + "} else if (tsurv > 0u) {\n" +
            indent + "    const uint32_t pcnt = s_refill.count;\n" +
            indent + "    if (passed) s_refill.rows[pcnt + wbase + in_off] = uint32_t(r);\n" +
            indent + "    const uint32_t ncnt = pcnt + tsurv;\n" +
            indent + "    __syncthreads();\n" +
            indent + "    if (ncnt >= 256u) {\n" +
            indent + "        const uint32_t dbase = ncnt - 256u;\n" +
            indent + "        run_r = Word(s_refill.rows[dbase + tid]); run_now = true;\n" +
            indent + "        if (tid == 0u) s_refill.count = dbase;\n" +
            indent + "    } else {\n" +
            indent + "        if (tid == 0u) s_refill.count = ncnt;\n" +
            indent + "    }\n" +
            indent + "    __syncthreads();\n" +
            indent + "}\n" +
            indent + "if (run_now && !local_aborted) " + consume_call_prefix + "(run_r);\n";
}

// ---------------------------------------------------------------------------
// Mode A0 Kernel Generator (Ungrouped 1..16 Aggs, INT128/DECIMAL(38,s), Lane Refill)
// ---------------------------------------------------------------------------

bool EmitModeA0Kernel(const FusedAggStructuralIR &ir, const string &entry, ExprEmitFlags &flags, string &ksrc) {
    bool share_pass_cnt[kFusedMaxUngroupedAggs]{}, use_has_bit[kFusedMaxUngroupedAggs]{};
    bool need_pass_cnt = false, need_has_mask = false;
    bool need_red_cnt = false, need_red_i128 = false, need_red_f64 = false, need_red_mm = false, need_red_mm128 = false;
    bool any_checked_i128 = false, any_wide_col = false;
    for (uint32_t c = 0u; c < ir.num_cols; ++c) {
        if (ir.cols[c].dtype == TENZZA_DTYPE_I128) any_wide_col = true;
    }
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a];
        if (ag.checked_i128 != 0u) any_checked_i128 = true;
        if (ag.input_dtype == TENZZA_DTYPE_I128) any_wide_col = true;
        if (ag.has_agg_filter == 0u && (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.input_nullable == 0u)) {
            share_pass_cnt[a] = true; need_pass_cnt = true;
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || ag.agg_op == TENZZA_AGG_OP_SUM_F64 ||
                   ag.agg_op == TENZZA_AGG_OP_MIN || ag.agg_op == TENZZA_AGG_OP_MAX) {
            use_has_bit[a] = true; need_has_mask = true;
        }
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) need_red_cnt = true;
        else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) need_red_i128 = true;
        else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) need_red_f64 = true;
        else if (ag.input_dtype == TENZZA_DTYPE_I128) need_red_mm128 = true;
        else need_red_mm = true;
    }

    string helpers;
    if (need_red_cnt) {
        helpers += R"rtc(
__device__ __noinline__ void reduceA0Count(A0Partial* sp, Word v, A0Partial* out) {
    const uint32_t tid = threadIdx.x;
    sp[tid] = {v, 0ULL, 0ULL, 0ULL}; __syncthreads();
    #pragma unroll 1
    for (uint32_t s = 128u; s > 0u; s >>= 1u) { if (tid < s) sp[tid].u0 += sp[tid + s].u0; __syncthreads(); }
    if (tid == 0u) *out = sp[0];
    __syncthreads();
}
)rtc";
    }
    if (need_red_i128) {
        helpers += R"rtc(
__device__ __noinline__ void reduceA0I128(A0Partial* sp, Word u0, Word u1, Word u2, Word u3, A0Partial* out) {
    const uint32_t tid = threadIdx.x;
    sp[tid] = {u0, u1, u2, u3}; __syncthreads();
    #pragma unroll 1
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            A0Partial& d = sp[tid]; const A0Partial& o = sp[tid + s];
            if (o.u3 != 0ULL) { Word nl = d.u0 + o.u0, c0 = nl < d.u0, nh0 = d.u1 + o.u1, c1a = nh0 < d.u1, nh = nh0 + c0, c1b = nh < nh0;
                d.u0 = nl; d.u1 = nh; d.u2 = d.u2 + o.u2 + c1a + c1b; d.u3 += o.u3; }
        }
        __syncthreads();
    }
    if (tid == 0u) *out = sp[0];
    __syncthreads();
}
)rtc";
    }
    if (need_red_f64) {
        helpers += R"rtc(
__device__ __noinline__ void reduceA0F64(A0Partial* sp, Word u0, Word u3, A0Partial* out) {
    const uint32_t tid = threadIdx.x;
    sp[tid] = {u0, 0ULL, 0ULL, u3}; __syncthreads();
    #pragma unroll 1
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            A0Partial& d = sp[tid]; const A0Partial& o = sp[tid + s];
            if (o.u3 != 0ULL) { d.u0 = (d.u3 == 0ULL) ? o.u0 : doubleBits(asDouble(d.u0) + asDouble(o.u0)); d.u3 += o.u3; }
        }
        __syncthreads();
    }
    if (tid == 0u) *out = sp[0];
    __syncthreads();
}
)rtc";
    }
    if (need_red_mm) {
        helpers += R"rtc(
__device__ __noinline__ void reduceA0MinMax(A0Partial* sp, Word u0, Word u3, bool is_min, A0Partial* out) {
    const uint32_t tid = threadIdx.x;
    sp[tid] = {u0, 0ULL, 0ULL, u3}; __syncthreads();
    #pragma unroll 1
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            A0Partial& d = sp[tid]; const A0Partial& o = sp[tid + s];
            if (o.u3 != 0ULL) { if (d.u3 == 0ULL || (is_min ? (o.u0 < d.u0) : (o.u0 > d.u0))) d.u0 = o.u0; d.u3 += o.u3; }
        }
        __syncthreads();
    }
    if (tid == 0u) *out = sp[0];
    __syncthreads();
}
)rtc";
    }
    if (need_red_mm128) {
        helpers += R"rtc(
__device__ __noinline__ void reduceA0MinMaxI128(A0Partial* sp, Word lo, Word hi, Word u3, bool is_min, A0Partial* out) {
    const uint32_t tid = threadIdx.x;
    sp[tid] = {lo, hi, 0ULL, u3}; __syncthreads();
    #pragma unroll 1
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            A0Partial& d = sp[tid]; const A0Partial& o = sp[tid + s];
            if (o.u3 != 0ULL) {
                const bool bet = (d.u3 == 0ULL) || (is_min ? (Int(o.u1) < Int(d.u1) || (o.u1 == d.u1 && o.u0 < d.u0))
                                                           : (Int(o.u1) > Int(d.u1) || (o.u1 == d.u1 && o.u0 > d.u0)));
                if (bet) { d.u0 = o.u0; d.u1 = o.u1; }
                d.u3 += o.u3;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) *out = sp[0];
    __syncthreads();
}
)rtc";
    }

    const bool use_1024 = (ir.num_dfor_slots == 0u);
    const bool use_refill = (ir.use_lane_refill != 0u);
    const string tile_rows = use_1024 ? "1024ULL" : "256ULL";
    const string abort_mask = use_1024 ? "15u" : "63u";

    string body;
    if (ir.num_comp_cols > 0u && use_refill) {
        body += "    struct ScanSmem { CompCache comp; LaneRefillSmem refill; };\n"
                "    union SharedArena { ScanSmem scan; A0Partial part[256]; };\n"
                "    __shared__ SharedArena s_arena; CompCache& s_comp = s_arena.scan.comp;\n"
                "    LaneRefillSmem& s_refill = s_arena.scan.refill; A0Partial* s_part = s_arena.part;\n";
    } else if (ir.num_comp_cols > 0u) {
        body += "    union SharedArena { CompCache comp; A0Partial part[256]; };\n"
                "    __shared__ SharedArena s_arena; CompCache& s_comp = s_arena.comp; A0Partial* s_part = s_arena.part;\n";
    } else if (use_refill) {
        body += "    union SharedArena { LaneRefillSmem refill; A0Partial part[256]; };\n"
                "    __shared__ SharedArena s_arena; LaneRefillSmem& s_refill = s_arena.refill; A0Partial* s_part = s_arena.part;\n";
    } else {
        body += "    __shared__ A0Partial s_part[256];\n";
    }
    body += "    __shared__ uint32_t s_stop; const uint32_t tid = threadIdx.x;\n";
    if (ir.num_comp_cols > 0u) body += "    initCompCache(s_comp);\n";
    if (use_refill) body += "    initLaneRefill(s_refill);\n";
    body += "    if (tid == 0u) s_stop = 0u; __syncthreads();\n";
    EmitFlatPointerHoists(ir, body);

    if (need_pass_cnt) body += "    uint32_t pass_cnt = 0u;\n";
    if (need_has_mask) body += "    uint32_t has_mask = 0u;\n";
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a]; const string id = to_string(a);
        const bool need_cnt = !share_pass_cnt[a] && !use_has_bit[a];
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
            if (need_cnt) body += "    uint32_t a" + id + "_cnt = 0u;\n";
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
            if (ag.input_dtype == TENZZA_DTYPE_I128) {
                body += "    Word a" + id + "_lo = 0ULL, a" + id + "_hi = 0ULL, a" + id + "_ext = 0ULL;\n";
            } else if (IsNarrowIntDType(ag.input_dtype)) {
                const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
                body += string("    ") + (u ? "Word" : "Int") + " a" + id + "_s = 0;\n";
            } else {
                body += "    Word a" + id + "_lo = 0ULL, a" + id + "_hi = 0ULL;\n";
            }
            if (need_cnt) body += "    uint32_t a" + id + "_cnt = 0u;\n";
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
            body += "    double a" + id + "_d = 0.0;\n";
            if (need_cnt) body += "    uint32_t a" + id + "_cnt = 0u;\n";
        } else {
            const bool is_min = (ag.agg_op == TENZZA_AGG_OP_MIN);
            if (ag.input_dtype == TENZZA_DTYPE_I128) {
                body += "    Wide a" + id + "_mm = " + string(is_min ? "Wide((Bits(1)<<127)-1)" : "Wide(Bits(1)<<127)") + ";\n";
            } else if (ag.input_dtype == TENZZA_DTYPE_F32 || ag.input_dtype == TENZZA_DTYPE_F64) {
                body += "    Word a" + id + "_mm = " + string(is_min ? "~0ULL" : "0ULL") + ";\n";
            } else {
                const string t = kScalarCTypes[ag.input_dtype];
                body += "    " + t + " a" + id + "_mm = static_cast<" + t + ">(" + (is_min ? "upper<" : "lower<") + t + ">());\n";
            }
            if (need_cnt) body += "    uint32_t a" + id + "_cnt = 0u;\n";
        }
    }
    body += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n";
    if (any_checked_i128) {
        body += "    const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;\n";
    }

    auto emit_payload_stage = [&](const string &base_ind, std::vector<bool> &loaded,
                                  const string &abort_stmt, string &dst) -> bool {
        if (need_pass_cnt) dst += base_ind + "++pass_cnt;\n";
        auto ensure_loaded = [&](uint32_t c, const string &ind_s) {
            if (c < ir.num_cols && !loaded[c]) {
                EmitColumnLoad(ir.cols[c], c, ind_s, dst);
                if (ir.cols[c].storage_kind == FusedColStorageKind::CompressedFixed) {
                    dst += ind_s + "if (local_aborted) " + abort_stmt + "\n";
                }
                loaded[c] = true;
            }
        };
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            const auto &ag = ir.aggs[a]; const string id = to_string(a); const bool sh = share_pass_cnt[a];
            if (ag.agg_op != TENZZA_AGG_OP_COUNT_STAR && ag.has_agg_filter != 0u) {
                if (ag.is_expr != 0u) {
                    for (const auto &ins : ag.expr.instructions)
                        if (ins.opcode == TENZZA_EOP_COLUMN) ensure_loaded(ins.unified_col_idx, base_ind);
                } else {
                    ensure_loaded(ag.unified_col_idx, base_ind);
                }
            }
            const string ind = (ag.has_agg_filter != 0u) ? (base_ind + "    ") : base_ind;
            if (ag.has_agg_filter != 0u) dst += base_ind + "if (bitValid(af" + id + "_bits, r)) {\n";
            if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR) { if (!sh) dst += ind + "++a" + id + "_cnt;\n"; }
            else {
                if (ag.has_agg_filter == 0u) {
                    if (ag.is_expr != 0u) {
                        for (const auto &ins : ag.expr.instructions)
                            if (ins.opcode == TENZZA_EOP_COLUMN) ensure_loaded(ins.unified_col_idx, ind);
                    } else {
                        ensure_loaded(ag.unified_col_idx, ind);
                    }
                }
                string vexpr, okexpr;
                if (ag.is_expr != 0u) {
                    string ares; if (!EmitExprCode(ag.expr, "ag" + id, ind, flags, dst, ares)) return false;
                    dst += ind + "if (" + ares + ".failed) { local_ovf = true; local_aborted = true; " + abort_stmt + " }\n";
                    vexpr = ares + ".value"; okexpr = ares + ".valid";
                } else { vexpr = "c" + to_string(ag.unified_col_idx) + "_v"; okexpr = "c" + to_string(ag.unified_col_idx) + "_ok"; }
                const bool need_ok = (ag.input_nullable != 0u);
                const string ind2 = need_ok ? (ind + "    ") : ind;
                if (need_ok) dst += ind + "if (" + okexpr + ") {\n";
                const string bit_m = to_string(1u << a) + "u";
                const string first_cond = sh ? "(pass_cnt == 1u)" : (use_has_bit[a] ? ("((has_mask & " + bit_m + ") == 0u)") : ("(a" + id + "_cnt == 0u)"));
                const string mark_seen = sh ? string() : (use_has_bit[a] ? (ind2 + "has_mask |= " + bit_m + ";\n") : (ind2 + "++a" + id + "_cnt;\n"));
                if (ag.agg_op == TENZZA_AGG_OP_COUNT) { if (!sh) dst += ind2 + "++a" + id + "_cnt;\n"; }
                else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
                    if (ag.input_dtype == TENZZA_DTYPE_I128) {
                        dst += ind2 + "{ const Bits vb = Bits(" + vexpr + "); const Word vlo = Word(vb), vhi = Word(vb >> 64u), vext = (Int(vhi)<0)?~0ULL:0ULL;\n";
                        if (ag.checked_i128 != 0u) {
                            dst += ind2 + "  if ((Int(vhi) < 0 ? ~vhi : vhi) >= safe_i128_hi) { local_fb = true; local_aborted = true; " + abort_stmt + " }\n";
                        }
                        dst += ind2 + "  const Word nl = a" + id + "_lo + vlo, c0 = (nl < a" + id + "_lo) ? 1ULL : 0ULL;\n" +
                               ind2 + "  const Word nh0 = a" + id + "_hi + vhi, c1a = (nh0 < a" + id + "_hi) ? 1ULL : 0ULL;\n" +
                               ind2 + "  const Word nh = nh0 + c0, c1b = (nh < nh0) ? 1ULL : 0ULL;\n" +
                               ind2 + "  a" + id + "_lo = nl; a" + id + "_hi = nh; a" + id + "_ext += vext + c1a + c1b; }\n";
                    } else if (IsNarrowIntDType(ag.input_dtype)) {
                        const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
                        dst += ind2 + "a" + id + "_s += static_cast<" + string(u ? "Word" : "Int") + ">(" + vexpr + ");\n";
                    } else {
                        const bool u = expr::IsUnsignedIntDType(ag.input_dtype);
                        dst += ind2 + "{ const Word uv = static_cast<Word>(" + vexpr + "), pl = a" + id + "_lo; a" + id + "_lo = pl + uv;\n" +
                               ind2 + "  a" + id + "_hi += " + string(u ? "0ULL" : "((static_cast<Int>(uv)<0)?~0ULL:0ULL)") + " + ((a" + id + "_lo < pl)?1ULL:0ULL); }\n";
                    }
                    dst += mark_seen;
                } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
                    const string dv = (ag.input_dtype == TENZZA_DTYPE_I128)
                                          ? ("wideToDouble(" + vexpr + ")")
                                          : ("static_cast<double>(" + vexpr + ")");
                    dst += ind2 + "{ const double dv = " + dv + "; a" + id + "_d = " + first_cond + " ? dv : (a" + id + "_d + dv); }\n";
                    dst += mark_seen;
                } else {
                    const bool is_min = (ag.agg_op == TENZZA_AGG_OP_MIN);
                    if (ag.input_dtype == TENZZA_DTYPE_F32 || ag.input_dtype == TENZZA_DTYPE_F64) {
                        dst += ind2 + "{ const Word ok = encodeMinMaxOrder64(" + vexpr + "," + to_string(ag.input_dtype) + "); "
                               "if (" + first_cond + " || (ok " + string(is_min ? "<" : ">") + " a" + id + "_mm)) a" + id + "_mm = ok; }\n";
                    } else {
                        dst += ind2 + "if (" + first_cond + " || (" + vexpr + string(is_min ? " < " : " > ") + "a" + id + "_mm)) a" + id + "_mm = " + vexpr + ";\n";
                    }
                    dst += mark_seen;
                }
                if (need_ok) dst += ind + "}\n";
            }
            if (ag.has_agg_filter != 0u) dst += base_ind + "}\n";
        }
        return true;
    };

    if (use_refill) {
        body += "    auto consume_row = [&](Word r) {\n";
        std::vector<bool> loaded(ir.num_cols, false);
        if (!emit_payload_stage("        ", loaded, "return;", body)) return false;
        body += "    };\n"
                "    auto flush_refill = [&]() {\n"
                "        const uint32_t cnt = s_refill.count; if (cnt == 0u) return;\n"
                "        const uint32_t dr = (tid < cnt) ? s_refill.rows[tid] : 0u; __syncthreads();\n"
                "        if (tid == 0u) s_refill.count = 0u; __syncthreads();\n"
                "        if (tid < cnt && !local_aborted) consume_row(Word(dr));\n"
                "    };\n";
    }

    body += "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, row_begin, row_end);\n";
    if (ir.num_comp_cols > 0u) body += "    Word cached_fast_end = 0ULL;\n";
    body += "    uint32_t tile_iter = 0u;\n"
            "    for (Word block_row = row_begin; block_row < row_end; block_row += " + tile_rows + ", ++tile_iter) {\n"
            "        if ((tile_iter & " + abort_mask + ") == 0u) {\n"
            "            __syncthreads();\n"
            "            if (tid == 0u) { uint32_t ab = (d_abort_flag && *reinterpret_cast<const volatile uint32_t*>(d_abort_flag)) ? 1u : 0u;\n"
            "                if (ab | *reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1])) s_stop = 1u; }\n"
            "            __syncthreads(); if (s_stop != 0u) { local_aborted = true; break; }\n        }\n";
    if (ir.has_global_filter_bits != 0u || ir.num_comp_cols > 0u)
        body += "        const Word block_end = (block_row + " + tile_rows + " < row_end) ? (block_row + " + tile_rows + ") : row_end;\n";
    if (ir.has_global_filter_bits != 0u) {
        body += "        if ((block_row & 63ULL) == 0ULL) { Word any_b = 0ULL;\n"
                "            for (Word w = block_row >> 6u, we = (block_end + 63ULL) >> 6u; w < we; ++w) any_b |= d_global_filter[w];\n"
                "            if (any_b == 0ULL) continue; }\n";
    }
    if (ir.num_comp_cols > 0u) {
        if (use_refill) {
            body += "        if (block_end > cached_fast_end) { flush_refill(); cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp); }\n";
        } else {
            body += "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp);\n";
        }
    }
    if (use_1024) {
        body += "        #pragma unroll 1\n"
                "        for (uint32_t u = 0u; u < 4u; ++u) {\n"
                "        const Word r = block_row + Word(u) * 256ULL + tid;\n";
    } else {
        body += "        const Word r = block_row + tid;\n";
    }
    if (use_refill) body += "        bool passed = false;\n";
    body += "        do {\n            if (r >= row_end || local_aborted) break;\n";
    if (ir.has_global_filter_bits != 0u) body += "            if (!bitValid(d_global_filter, r)) break;\n";

    std::vector<bool> col_loaded(ir.num_cols, false);
    if (ir.has_sip_bloom != 0u && ir.sip_unified_col_idx < ir.num_cols &&
        IsSipBloomColEligible(ir.cols[ir.sip_unified_col_idx])) {
        const uint32_t sc = ir.sip_unified_col_idx;
        EmitColumnLoad(ir.cols[sc], sc, "            ", body);
        if (ir.cols[sc].storage_kind == FusedColStorageKind::CompressedFixed) {
            body += "            if (local_aborted) break;\n";
        }
        col_loaded[sc] = true;
        EmitSipBloomCheck(ir, "            ", "break;", body);
    }
    if (ir.has_filter_prog != 0u) {
        if (!EmitLazyAndFilter(ir, "f", "            ", flags, col_loaded, body,
                               /*set_pred_on_pass=*/false)) {
            return false;
        }
    } else {
        for (uint32_t c = 0u; c < ir.num_cols; ++c) {
            if (ir.cols[c].is_filter_col != 0u && !col_loaded[c]) {
                EmitColumnLoad(ir.cols[c], c, "            ", body);
                if (ir.cols[c].storage_kind == FusedColStorageKind::CompressedFixed) {
                    body += "            if (local_aborted) break;\n";
                }
                col_loaded[c] = true;
            }
        }
    }
    if (use_refill) {
        body += "            passed = true;\n        } while (false);\n";
        EmitLaneRefillDispatch(body, "        ", "consume_row");
        body += use_1024 ? "        }\n    }\n" : "    }\n";
        body += "    if (s_stop == 0u) flush_refill();\n";
    } else {
        if (!emit_payload_stage("            ", col_loaded, "break;", body)) return false;
        body += use_1024 ? "        } while (false);\n        }\n    }\n" : "        } while (false);\n    }\n";
    }
    body += "    if (local_ovf) atomicOr(&d_flags[0], 1u);\n    if (local_fb) atomicOr(&d_flags[1], 1u);\n    __syncthreads();\n";

    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a]; const string id = to_string(a);
        const string out_p = "&d_partials[" + id + "ULL * Word(gridDim.x) + Word(blockIdx.x)]";
        const string cnt_v = share_pass_cnt[a]
                                 ? "Word(pass_cnt)"
                                 : (use_has_bit[a] ? ("((has_mask & " + to_string(1u << a) + "u) ? 1ULL : 0ULL)")
                                                   : ("Word(a" + id + "_cnt)"));
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
            body += "    reduceA0Count(s_part, " + cnt_v + ", " + out_p + ");\n";
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
            if (ag.input_dtype == TENZZA_DTYPE_I128) {
                body += "    reduceA0I128(s_part, a" + id + "_lo, a" + id + "_hi, a" + id + "_ext, " + cnt_v + ", " + out_p + ");\n";
            } else if (IsNarrowIntDType(ag.input_dtype)) {
                const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
                body += "    { const Word u0 = static_cast<Word>(a" + id + "_s), u1 = " +
                        string(u ? "0ULL" : ("(a" + id + "_s < 0) ? ~0ULL : 0ULL")) +
                        "; reduceA0I128(s_part, u0, u1, (static_cast<Int>(u1) < 0) ? ~0ULL : 0ULL, " + cnt_v + ", " + out_p + "); }\n";
            } else {
                body += "    reduceA0I128(s_part, a" + id + "_lo, a" + id + "_hi, (static_cast<Int>(a" + id + "_hi) < 0) ? ~0ULL : 0ULL, " + cnt_v + ", " + out_p + ");\n";
            }
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
            body += "    reduceA0F64(s_part, doubleBits(a" + id + "_d), " + cnt_v + ", " + out_p + ");\n";
        } else if (ag.input_dtype == TENZZA_DTYPE_I128) {
            body += "    { const Bits b = Bits(a" + id + "_mm); reduceA0MinMaxI128(s_part, Word(b), Word(b >> 64u), " +
                    cnt_v + ", " + string(ag.agg_op == TENZZA_AGG_OP_MIN ? "true" : "false") + ", " + out_p + "); }\n";
        } else {
            const string mm_v = (ag.input_dtype == TENZZA_DTYPE_F32 || ag.input_dtype == TENZZA_DTYPE_F64)
                                    ? ("a" + id + "_mm")
                                    : ("((" + cnt_v + " != 0ULL) ? encodeMinMaxOrder64(a" + id + "_mm," + to_string(ag.input_dtype) + ") : 0ULL)");
            body += "    reduceA0MinMax(s_part, " + mm_v + ", " + cnt_v + ", " +
                    string(ag.agg_op == TENZZA_AGG_OP_MIN ? "true" : "false") + ", " + out_p + ");\n";
        }
    }
    body += "}\n";
    const bool has_wide = flags.wide || any_wide_col;
    const int min_blocks = ((ir.num_aggs > 8u && (ir.num_dfor_slots > 0u || flags.decimal || flags.logical_casts || has_wide)) ||
                            ir.num_comp_cols > 8u || ir.num_cols > 12u || (has_wide && ir.has_sip_bloom != 0u))
                               ? 2
                               : ((ir.num_aggs > 8u || (ir.num_comp_cols > 0u && ir.num_aggs >= 5u) || has_wide ||
                                   ir.has_sip_bloom != 0u)
                                      ? 3
                                      : 4);
    ksrc = helpers +
           "extern \"C\" __global__ __launch_bounds__(256, " + to_string(min_blocks) + ") void " + entry + "(\n"
           "    const KernelCols *__restrict__ d_cols, const Word *__restrict__ d_consts,\n"
           "    const Word *__restrict__ d_global_filter, Word num_rows,\n"
           "    A0Partial *__restrict__ d_partials, uint32_t *__restrict__ d_flags,\n"
           "    const uint32_t *__restrict__ d_abort_flag) {\n" +
           body;
    return true;
}

// ---------------------------------------------------------------------------
// Mode B1/B2/B3 Grouped Kernel Generator (Universal 1..8 Keys, 1..8 Aggs/Chunk)
// ---------------------------------------------------------------------------

void EmitAccumGlobalOne(const FusedAggItemIR &ag, uint32_t a, const string &sl, const string &ve, const string &ind, string &b) {
    const string ptr = "d_soa->ptrs[" + to_string(a) + "]";
    if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
        b += ind + "atomicAddU64(&" + ptr + ".u64_a[" + sl + "], 1ULL);\n";
    } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
        if (ag.input_dtype == TENZZA_DTYPE_I128) {
            b += ind + "{ const Bits vb = Bits(" + ve + "); const Word lo = Word(vb); const Int hi = Int(Word(vb >> 64u)); "
                 "atomicAddI192(&" + ptr + ".u64_a[" + sl + "],&" + ptr + ".u64_b[" + sl + "],&" + ptr + ".u64_c[" + sl + "],lo,hi,hi<0?~0ULL:0ULL);\n" + ind +
                 (ag.agg_op == TENZZA_AGG_OP_AVG
                      ? ("  atomicAddU64(&" + ptr + ".u64_d[" + sl + "], 1ULL); }\n")
                      : ("  if (*reinterpret_cast<const volatile Word*>(&" + ptr + ".u64_d[" + sl + "]) == 0ULL) atomicAddU64(&" + ptr + ".u64_d[" + sl + "], 1ULL); }\n"));
        } else {
            const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
            b += ind + "{ const Word lo = " + (u ? ("Word(" + ve + ")") : ("Word(Int(" + ve + "))")) + "; const Int hi = " +
                 string(u ? "0LL" : "(Int(lo)<0?-1LL:0LL)") + "; atomicAddI192(&" + ptr + ".u64_a[" + sl + "],&" + ptr + ".u64_b[" +
                 sl + "],&" + ptr + ".u64_c[" + sl + "],lo,hi,hi<0?~0ULL:0ULL);\n" + ind +
                 (ag.agg_op == TENZZA_AGG_OP_AVG
                      ? ("  atomicAddU64(&" + ptr + ".u64_d[" + sl + "], 1ULL); }\n")
                      : ("  if (*reinterpret_cast<const volatile Word*>(&" + ptr + ".u64_d[" + sl + "]) == 0ULL) atomicAddU64(&" + ptr + ".u64_d[" + sl + "], 1ULL); }\n"));
        }
    } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
        const string dv = (ag.input_dtype == TENZZA_DTYPE_I128) ? ("wideToDouble(" + ve + ")") : ("double(" + ve + ")");
        b += ind + "atomicAddF64(&" + ptr + ".f64_a[" + sl + "], " + dv + ");\n" + ind +
             (ag.agg_op == TENZZA_AGG_OP_AVG
                  ? ("atomicAddU64(&" + ptr + ".u64_b[" + sl + "], 1ULL);\n")
                  : ("if (*reinterpret_cast<const volatile Word*>(&" + ptr + ".u64_b[" + sl + "]) == 0ULL) atomicAddU64(&" + ptr + ".u64_b[" + sl + "], 1ULL);\n"));
    } else if (ag.input_dtype == TENZZA_DTYPE_I128) {
        b += ind + "{ const Bits vb = Bits(" + ve + "); atomicMinMaxI128(&" + ptr + ".u64_a[" + sl + "],&" + ptr + ".u64_b[" + sl +
             "],&" + ptr + ".u64_c[" + sl + "],&" + ptr + ".u64_d[" + sl + "],Word(vb),Int(Word(vb >> 64u))," +
             string(ag.agg_op == TENZZA_AGG_OP_MIN ? "true" : "false") + "); }\n";
    } else {
        b += ind + "{ " + string(ag.agg_op == TENZZA_AGG_OP_MIN ? "atomicMinU64" : "atomicMaxU64") + "(&" + ptr + ".u64_a[" + sl +
             "], encodeMinMaxOrder64(" + ve + "," + to_string(ag.input_dtype) + "));\n" + ind +
             "  if (*reinterpret_cast<const volatile Word*>(&" + ptr + ".u64_b[" + sl + "]) == 0ULL) atomicAddU64(&" + ptr + ".u64_b[" + sl + "], 1ULL); }\n";
    }
}

void EmitAccumSmemOne(const FusedAggItemIR &ag, uint32_t total_slots, const string &idx, const string &ve, const string &ind, string &b) {
    const string base = to_string(uint32_t(ag.smem_word_off) * total_slots) + "u", ts = to_string(total_slots) + "u";
    if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
        b += ind + "atomicAddU64(&s_pool[" + base + "+" + idx + "], 1ULL);\n";
    } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
        if (ag.input_dtype == TENZZA_DTYPE_I128) {
            b += ind + "{ const Bits vb = Bits(" + ve + "); Word lo = Word(vb); Int hi = Int(Word(vb >> 64u)); "
                 "atomicAddI192(&s_pool[" + base + "+" + idx + "],&s_pool[" + base + "+" + ts + "+" + idx + "],&s_pool[" +
                 base + "+2u*" + ts + "+" + idx + "],lo,hi,hi<0?~0ULL:0ULL); " +
                 (ag.agg_op == TENZZA_AGG_OP_AVG
                      ? ("atomicAddU64(&s_pool[" + base + "+3u*" + ts + "+" + idx + "], 1ULL); }\n")
                      : ("if (*reinterpret_cast<const volatile Word*>(&s_pool[" + base + "+3u*" + ts + "+" + idx + "])==0ULL) atomicAddU64(&s_pool[" + base + "+3u*" + ts + "+" + idx + "], 1ULL); }\n"));
        } else if (ag.smem_mode == 1u || ag.smem_mode == 2u) {
            const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
            b += ind + "{ Word sv = " + (u ? ("Word(" + ve + ")") : ("Word(Int(" + ve + "))")) +
                 "; if (sv != 0ULL) atomicAddU64(&s_pool[" + base + "+" + idx + "], sv);";
            if (ag.smem_mode == 1u) {
                b += (ag.agg_op == TENZZA_AGG_OP_AVG)
                         ? (" atomicAddU64(&s_pool[" + base + "+" + ts + "+" + idx + "], 1ULL);")
                         : (" if (*reinterpret_cast<const volatile Word*>(&s_pool[" + base + "+" + ts + "+" + idx + "])==0ULL) atomicAddU64(&s_pool[" + base + "+" + ts + "+" + idx + "], 1ULL);");
            }
            b += " }\n";
        } else {
            const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
            b += ind + "{ Word lo = " + (u ? ("Word(" + ve + ")") : ("Word(Int(" + ve + "))")) + "; Int hi = " +
                 string(u ? "0LL" : "(Int(lo)<0?-1LL:0LL)") + "; atomicAddI192(&s_pool[" + base + "+" + idx + "],&s_pool[" +
                 base + "+" + ts + "+" + idx + "],&s_pool[" + base + "+2u*" + ts + "+" + idx + "],lo,hi,hi<0?~0ULL:0ULL); " +
                 (ag.agg_op == TENZZA_AGG_OP_AVG
                      ? ("atomicAddU64(&s_pool[" + base + "+3u*" + ts + "+" + idx + "], 1ULL); }\n")
                      : ("if (*reinterpret_cast<const volatile Word*>(&s_pool[" + base + "+3u*" + ts + "+" + idx + "])==0ULL) atomicAddU64(&s_pool[" + base + "+3u*" + ts + "+" + idx + "], 1ULL); }\n"));
        }
    } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
        const string dv = (ag.input_dtype == TENZZA_DTYPE_I128) ? ("wideToDouble(" + ve + ")") : ("double(" + ve + ")");
        b += ind + "atomicAddF64(reinterpret_cast<double*>(&s_pool[" + base + "+" + idx + "]), " + dv + ");\n";
        if (ag.smem_mode != 3u) {
            b += ind + (ag.agg_op == TENZZA_AGG_OP_AVG
                            ? ("atomicAddU64(&s_pool[" + base + "+" + ts + "+" + idx + "], 1ULL);\n")
                            : ("if (*reinterpret_cast<const volatile Word*>(&s_pool[" + base + "+" + ts + "+" + idx + "])==0ULL) atomicAddU64(&s_pool[" + base + "+" + ts + "+" + idx + "], 1ULL);\n"));
        }
    } else if (ag.input_dtype == TENZZA_DTYPE_I128) {
        b += ind + "{ const Bits vb = Bits(" + ve + "); atomicMinMaxI128(&s_pool[" + base + "+" + idx + "],&s_pool[" +
             base + "+" + ts + "+" + idx + "],&s_pool[" + base + "+2u*" + ts + "+" + idx + "],&s_pool[" +
             base + "+3u*" + ts + "+" + idx + "],Word(vb),Int(Word(vb >> 64u))," +
             string(ag.agg_op == TENZZA_AGG_OP_MIN ? "true" : "false") + "); }\n";
    } else {
        b += ind + "{ " + string(ag.agg_op == TENZZA_AGG_OP_MIN ? "atomicMinU64" : "atomicMaxU64") + "(&s_pool[" + base + "+" + idx +
             "], encodeMinMaxOrder64(" + ve + "," + to_string(ag.input_dtype) + ")); if (*reinterpret_cast<const volatile Word*>(&s_pool[" +
             base + "+" + ts + "+" + idx + "])==0ULL) atomicAddU64(&s_pool[" + base + "+" + ts + "+" + idx + "], 1ULL); }\n";
    }
}

bool EmitModeBKernel(const FusedAggStructuralIR &ir, const string &entry, ExprEmitFlags &flags, string &ksrc) {
    const bool use_smem = (ir.mode == FusedAggMode::GroupedB1SmemRep || ir.mode == FusedAggMode::GroupedB2SmemBlock);
    const bool is_b1 = (ir.mode == FusedAggMode::GroupedB1SmemRep), is_128 = (ir.key_is_128 != 0u);
    const bool need_null_sent = (ir.key_pack.single_direct != 0u && ir.key_has_nulls != 0u);
    const uint32_t reps = use_smem ? uint32_t(ir.smem_reps) : 0u, scap = use_smem ? uint32_t(ir.smem_cap) : 0u;
    const uint32_t extra = (!is_128 && use_smem) ? (need_null_sent ? 2u : 1u) : 0u;
    const uint32_t stride_slots = scap + extra, total_slots = reps * stride_slots;
    const uint32_t pool_words = total_slots * uint32_t(ir.smem_wps);
    const bool use_1024 = (ir.num_dfor_slots == 0u);
    const bool use_refill = (ir.use_lane_refill != 0u);
    const string tile_rows = use_1024 ? "1024ULL" : "256ULL";
    const string abort_mask = use_1024 ? "7u" : "31u";

    uint32_t cstar_mask = 0u; int coal_a = -1;
    bool b1_coal[kFusedMaxGroupedAggs]{};
    bool b1_has_mm = false;
    if (!use_smem || !is_b1) {
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            if (ir.aggs[a].has_agg_filter != 0u) continue;
            if (ir.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_STAR) cstar_mask |= (1u << a);
            else if (coal_a < 0 && ir.aggs[a].input_dtype != TENZZA_DTYPE_I128 &&
                     (ir.aggs[a].agg_op == TENZZA_AGG_OP_COUNT || ir.aggs[a].agg_op == TENZZA_AGG_OP_SUM_I128 ||
                      ir.aggs[a].agg_op == TENZZA_AGG_OP_SUM_F64 || ir.aggs[a].agg_op == TENZZA_AGG_OP_AVG))
                coal_a = int(a);
        }
    } else if (is_b1) {
        uint32_t reg_used = 0u;
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            if (ir.aggs[a].has_agg_filter == 0u && ir.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                if (cstar_mask == 0u) reg_used += 1u;
                cstar_mask |= (1u << a);
                b1_coal[a] = true;
            }
        }
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            if (b1_coal[a]) continue;
            const auto &ag = ir.aggs[a];
            if (ag.input_dtype == TENZZA_DTYPE_I128) continue; // direct SMEM/global keeps reg count low
            uint32_t cost = 1u;
            if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
                cost = IsNarrowIntDType(ag.input_dtype) ? (ag.smem_mode == 2u ? 2u : 3u) : 5u;
            } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
                cost = (ag.smem_mode == 3u) ? 2u : 3u;
            } else if (ag.agg_op == TENZZA_AGG_OP_MIN || ag.agg_op == TENZZA_AGG_OP_MAX) {
                cost = 2u + (b1_has_mm ? 0u : 1u);
            }
            if (reg_used + cost <= 18u) {
                reg_used += cost;
                b1_coal[a] = true;
                if (ag.agg_op == TENZZA_AGG_OP_MIN || ag.agg_op == TENZZA_AGG_OP_MAX) b1_has_mm = true;
            }
        }
    }

    string helpers, body;
    EmitGlobalHtProbeHelpers(is_128, true, helpers);
    if (use_smem) EmitSmemHtHelpers(ir, helpers);
    bool any_checked_i128 = false, any_wide_col = false;
    for (uint32_t c = 0u; c < ir.num_cols; ++c) {
        if (ir.cols[c].dtype == TENZZA_DTYPE_I128) any_wide_col = true;
    }
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        if (ir.aggs[a].checked_i128 != 0u) any_checked_i128 = true;
        if (ir.aggs[a].input_dtype == TENZZA_DTYPE_I128) any_wide_col = true;
    }
    auto finish_b = [&]() {
        const bool has_wide = flags.wide || any_wide_col;
        const int min_blocks =
            (ir.num_comp_cols > 6u || ir.num_cols > 12u || (has_wide && (ir.num_aggs > 4u || ir.has_sip_bloom != 0u)))
                ? 2
                : ((ir.num_aggs > 6u || has_wide || ir.has_sip_bloom != 0u) ? 3 : 4);
        ksrc = helpers +
               "extern \"C\" __global__ __launch_bounds__(256, " + to_string(min_blocks) + ") void " + entry + "(\n"
               "    const KernelCols *__restrict__ d_cols, const Word *__restrict__ d_consts,\n"
               "    const Word *__restrict__ d_global_filter, Word num_rows,\n"
               "    Word *__restrict__ d_ht_k0, Word *__restrict__ d_ht_k1, Word *__restrict__ d_ht_k2,\n"
               "    uint32_t *__restrict__ d_ht_rep, const AggSoaDev *__restrict__ d_soa,\n"
               "    Word ht_cap, uint32_t *__restrict__ d_flags, const uint32_t *__restrict__ d_abort_flag) {\n" +
               body;
    };
    if (!is_128) body += "    (void)d_ht_k1; (void)d_ht_k2;\n"; else body += "    (void)d_ht_rep;\n";
    if (ir.num_comp_cols > 0u) body += "    __shared__ CompCache s_comp;\n";
    if (use_refill) body += "    __shared__ LaneRefillSmem s_refill;\n";
    if (use_smem) {
        if (!is_128) body += "    __shared__ Word s_keys[" + to_string(reps * scap) + "]; __shared__ uint32_t s_rep[" + to_string(total_slots) + "];\n";
        else body += "    __shared__ Word s_ent[" + to_string(total_slots) + "], s_k0[" + to_string(total_slots) + "], s_k1[" + to_string(total_slots) + "];\n";
        body += "    __shared__ Word s_pool[" + to_string(pool_words) + "];\n";
    }
    body += "    __shared__ uint32_t s_stop; const uint32_t tid = threadIdx.x;\n";
    if (ir.num_comp_cols > 0u) body += "    initCompCache(s_comp);\n";
    if (use_refill) body += "    initLaneRefill(s_refill);\n";
    body += "    if (tid == 0u) s_stop = 0u;\n";
    if (use_smem) {
        if (!is_128) {
            body += "    for (uint32_t i = tid; i < " + to_string(reps * scap) + "u; i += 256u) s_keys[i] = ~0ULL;\n"
                    "    for (uint32_t i = tid; i < " + to_string(total_slots) + "u; i += 256u) s_rep[i] = 0xFFFFFFFFu;\n";
        } else {
            body += "    for (uint32_t i = tid; i < " + to_string(total_slots) + "u; i += 256u) s_ent[i] = ~0ULL;\n";
        }
        body += "    for (uint32_t i = tid; i < " + to_string(pool_words) + "u; i += 256u) s_pool[i] = 0ULL;\n";
        bool any_min_smem_init = false;
        for (uint32_t a = 0u; a < ir.num_aggs; ++a)
            if (ir.aggs[a].agg_op == TENZZA_AGG_OP_MIN && ir.aggs[a].input_dtype != TENZZA_DTYPE_I128)
                any_min_smem_init = true;
        if (any_min_smem_init) {
            body += "    __syncthreads();\n";
            for (uint32_t a = 0u; a < ir.num_aggs; ++a)
                if (ir.aggs[a].agg_op == TENZZA_AGG_OP_MIN && ir.aggs[a].input_dtype != TENZZA_DTYPE_I128)
                    body += "    for (uint32_t i = tid; i < " + to_string(total_slots) + "u; i += 256u) s_pool[" +
                            to_string(uint32_t(ir.aggs[a].smem_word_off) * total_slots) + "u + i] = ~0ULL;\n";
        }
    }
    body += "    __syncthreads();\n";
    EmitFlatPointerHoists(ir, body);

    if (is_b1) {
        const uint32_t rep_shift = (reps == 8u) ? 5u : 6u;
        body += "    const uint32_t my_rep = tid >> " + to_string(rep_shift) + "u;\n";
        if (!is_128) body += "    Word* my_skeys = &s_keys[my_rep*" + to_string(scap) + "u]; uint32_t* my_srep = &s_rep[my_rep*" + to_string(stride_slots) + "u];\n";
        else body += "    Word *my_sent = &s_ent[my_rep*" + to_string(scap) + "u], *my_sk0 = &s_k0[my_rep*" + to_string(scap) + "u], *my_sk1 = &s_k1[my_rep*" + to_string(scap) + "u];\n";

        body += "    bool has_prev = false, prev_in_smem = true; uint32_t prev_slot = 0xFFFFFFFFu;\n";
        body += !is_128 ? "    Word prev_k0 = 0ULL; bool prev_null = false;\n" : "    Word prev_k0 = 0ULL, prev_k1 = 0ULL; uint32_t prev_nm = 0u;\n";
        if (cstar_mask != 0u) body += "    uint32_t r_cstar = 0u;\n";
        if (b1_has_mm) body += "    uint32_t r_has_mask = 0u;\n";
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            if (!b1_coal[a] || (cstar_mask & (1u << a)) != 0u) continue;
            const auto &ag = ir.aggs[a]; const string id = to_string(a);
            if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
                body += "    uint32_t rb" + id + "_cnt = 0u;\n";
            } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
                if (IsNarrowIntDType(ag.input_dtype)) {
                    const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
                    body += string("    ") + (u ? "Word" : "Int") + " rb" + id + "_s = 0;\n";
                    if (ag.smem_mode != 2u) body += "    uint32_t rb" + id + "_cnt = 0u;\n";
                } else {
                    body += "    Word rb" + id + "_lo = 0ULL; Int rb" + id + "_hi = 0LL; uint32_t rb" + id + "_cnt = 0u;\n";
                }
            } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
                body += "    double rb" + id + "_d = 0.0;\n";
                if (ag.smem_mode != 3u) body += "    uint32_t rb" + id + "_cnt = 0u;\n";
            } else {
                body += "    Word rb" + id + "_mm = " + string(ag.agg_op == TENZZA_AGG_OP_MIN ? "~0ULL" : "0ULL") + ";\n";
            }
        }
        body += "    auto flush_b1 = [&]() {\n        if (prev_in_smem) {\n";
        const string ts = to_string(total_slots) + "u";
        if (cstar_mask != 0u) {
            body += "            if (r_cstar != 0u) {\n";
            for (uint32_t a = 0u; a < ir.num_aggs; ++a)
                if ((cstar_mask & (1u << a)) != 0u)
                    body += "                atomicAddU64(&s_pool[" + to_string(uint32_t(ir.aggs[a].smem_word_off) * total_slots) + "u + prev_slot], Word(r_cstar));\n";
            body += "            }\n";
        }
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            if (!b1_coal[a] || (cstar_mask & (1u << a)) != 0u) continue;
            const auto &ag = ir.aggs[a]; const string id = to_string(a);
            const string base = to_string(uint32_t(ag.smem_word_off) * total_slots) + "u";
            if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
                body += "            if (rb" + id + "_cnt != 0u) atomicAddU64(&s_pool[" + base + "+prev_slot], Word(rb" + id + "_cnt));\n";
            } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
                if (IsNarrowIntDType(ag.input_dtype)) {
                    const string cexpr = (ag.smem_mode == 2u) ? "r_cstar" : ("rb" + id + "_cnt");
                    body += "            if (" + cexpr + " != 0u) { if (rb" + id + "_s != 0) atomicAddU64(&s_pool[" + base + "+prev_slot], Word(rb" + id + "_s));";
                    if (ag.smem_mode == 1u) {
                        body += (ag.agg_op == TENZZA_AGG_OP_AVG)
                                    ? (" atomicAddU64(&s_pool[" + base + "+" + ts + "+prev_slot], Word(rb" + id + "_cnt));")
                                    : (" if (*reinterpret_cast<const volatile Word*>(&s_pool[" + base + "+" + ts + "+prev_slot])==0ULL) atomicAddU64(&s_pool[" + base + "+" + ts + "+prev_slot], 1ULL);");
                    }
                    body += " }\n";
                } else {
                    body += "            if (rb" + id + "_cnt != 0u) { atomicAddI192(&s_pool[" + base + "+prev_slot],&s_pool[" + base + "+" + ts + "+prev_slot],&s_pool[" + base + "+2u*" + ts + "+prev_slot],rb" + id + "_lo,rb" + id + "_hi,rb" + id + "_hi<0?~0ULL:0ULL); atomicAddU64(&s_pool[" + base + "+3u*" + ts + "+prev_slot], Word(rb" + id + "_cnt)); }\n";
                }
            } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
                const string cexpr = (ag.smem_mode == 3u) ? "r_cstar" : ("rb" + id + "_cnt");
                body += "            if (" + cexpr + " != 0u) { atomicAddF64(reinterpret_cast<double*>(&s_pool[" + base + "+prev_slot]), rb" + id + "_d);";
                if (ag.smem_mode != 3u) body += " atomicAddU64(&s_pool[" + base + "+" + ts + "+prev_slot], Word(rb" + id + "_cnt));";
                body += " }\n";
            } else {
                body += "            if ((r_has_mask & " + to_string(1u << a) + "u) != 0u) { " + string(ag.agg_op == TENZZA_AGG_OP_MIN ? "atomicMinU64" : "atomicMaxU64") +
                        "(&s_pool[" + base + "+prev_slot], rb" + id + "_mm); if (*reinterpret_cast<const volatile Word*>(&s_pool[" + base + "+" + ts + "+prev_slot])==0ULL) atomicAddU64(&s_pool[" + base + "+" + ts + "+prev_slot], 1ULL); }\n";
            }
        }
        body += "        } else {\n";
        if (cstar_mask != 0u) {
            body += "            if (r_cstar != 0u) {\n";
            for (uint32_t a = 0u; a < ir.num_aggs; ++a)
                if ((cstar_mask & (1u << a)) != 0u)
                    body += "                atomicAddU64(&d_soa->ptrs[" + to_string(a) + "].u64_a[prev_slot], Word(r_cstar));\n";
            body += "            }\n";
        }
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            if (!b1_coal[a] || (cstar_mask & (1u << a)) != 0u) continue;
            const auto &ag = ir.aggs[a]; const string id = to_string(a), ptr = "d_soa->ptrs[" + id + "]";
            if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
                body += "            if (rb" + id + "_cnt != 0u) atomicAddU64(&" + ptr + ".u64_a[prev_slot], Word(rb" + id + "_cnt));\n";
            } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
                if (IsNarrowIntDType(ag.input_dtype)) {
                    const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
                    const string cexpr = (ag.smem_mode == 2u) ? "r_cstar" : ("rb" + id + "_cnt");
                    body += "            if (" + cexpr + " != 0u) { Word lo = Word(rb" + id + "_s); Int hi = " + string(u ? "0LL" : "(Int(lo)<0?-1LL:0LL)") +
                            "; atomicAddI192(&" + ptr + ".u64_a[prev_slot],&" + ptr + ".u64_b[prev_slot],&" + ptr + ".u64_c[prev_slot],lo,hi,hi<0?~0ULL:0ULL); atomicAddU64(&" + ptr + ".u64_d[prev_slot], Word(" + cexpr + ")); }\n";
                } else {
                    body += "            if (rb" + id + "_cnt != 0u) { atomicAddI192(&" + ptr + ".u64_a[prev_slot],&" + ptr + ".u64_b[prev_slot],&" + ptr + ".u64_c[prev_slot],rb" + id + "_lo,rb" + id + "_hi,rb" + id + "_hi<0?~0ULL:0ULL); atomicAddU64(&" + ptr + ".u64_d[prev_slot], Word(rb" + id + "_cnt)); }\n";
                }
            } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
                const string cexpr = (ag.smem_mode == 3u) ? "r_cstar" : ("rb" + id + "_cnt");
                body += "            if (" + cexpr + " != 0u) { atomicAddF64(&" + ptr + ".f64_a[prev_slot], rb" + id + "_d); atomicAddU64(&" + ptr + ".u64_b[prev_slot], Word(" + cexpr + ")); }\n";
            } else {
                body += "            if ((r_has_mask & " + to_string(1u << a) + "u) != 0u) { " + string(ag.agg_op == TENZZA_AGG_OP_MIN ? "atomicMinU64" : "atomicMaxU64") +
                        "(&" + ptr + ".u64_a[prev_slot], rb" + id + "_mm); if (*reinterpret_cast<const volatile Word*>(&" + ptr + ".u64_b[prev_slot])==0ULL) atomicAddU64(&" + ptr + ".u64_b[prev_slot], 1ULL); }\n";
            }
        }
        body += "        }\n";
        if (cstar_mask != 0u) body += "        r_cstar = 0u;\n";
        if (b1_has_mm) body += "        r_has_mask = 0u;\n";
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            if (!b1_coal[a] || (cstar_mask & (1u << a)) != 0u) continue;
            const auto &ag = ir.aggs[a]; const string id = to_string(a);
            if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) body += "        rb" + id + "_cnt = 0u;\n";
            else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
                if (IsNarrowIntDType(ag.input_dtype)) { body += "        rb" + id + "_s = 0;"; if (ag.smem_mode != 2u) body += " rb" + id + "_cnt = 0u;"; body += "\n"; }
                else body += "        rb" + id + "_lo = 0ULL; rb" + id + "_hi = 0LL; rb" + id + "_cnt = 0u;\n";
            } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
                body += "        rb" + id + "_d = 0.0;"; if (ag.smem_mode != 3u) body += " rb" + id + "_cnt = 0u;"; body += "\n";
            } else body += "        rb" + id + "_mm = " + string(ag.agg_op == TENZZA_AGG_OP_MIN ? "~0ULL" : "0ULL") + ";\n";
        }
        body += "    };\n";
    } else if (use_smem) {
        body += "    bool has_prev = false, prev_in_smem = true; uint32_t prev_slot = 0xFFFFFFFFu;\n";
        body += !is_128 ? "    Word prev_k0 = 0ULL; bool prev_null = false;\n" : "    Word prev_k0 = 0ULL, prev_k1 = 0ULL; uint32_t prev_nm = 0u;\n";
        if (cstar_mask != 0u) body += "    uint32_t r_cstar = 0u;\n";
        if (coal_a >= 0) {
            const auto &cag = ir.aggs[coal_a];
            if (cag.agg_op == TENZZA_AGG_OP_COUNT) {
                body += "    uint32_t r_cnt = 0u;\n";
            } else if (cag.agg_op == TENZZA_AGG_OP_SUM_I128 || (cag.agg_op == TENZZA_AGG_OP_AVG && cag.is_int_avg != 0u)) {
                if (IsNarrowIntDType(cag.input_dtype)) {
                    const bool u = expr::IsUnsignedIntDType(cag.input_dtype) || cag.input_dtype == TENZZA_DTYPE_BOOL;
                    body += string("    ") + (u ? "Word" : "Int") + " r_s = 0;\n";
                    if (cag.smem_mode != 2u) body += "    uint32_t r_cnt = 0u;\n";
                } else {
                    body += "    Word r_lo = 0ULL; Int r_hi = 0LL; uint32_t r_cnt = 0u;\n";
                }
            } else {
                body += "    double r_d = 0.0;\n";
                if (cag.smem_mode != 3u) body += "    uint32_t r_cnt = 0u;\n";
            }
        }
        body += "    auto flush_b2 = [&]() {\n";
        if (cstar_mask != 0u || coal_a >= 0) {
            const string ts = to_string(total_slots) + "u";
            body += "        if (prev_in_smem) {\n";
            if (cstar_mask != 0u) {
                body += "            if (r_cstar != 0u) {\n";
                for (uint32_t a = 0u; a < ir.num_aggs; ++a)
                    if ((cstar_mask & (1u << a)) != 0u)
                        body += "                atomicAddU64(&s_pool[" + to_string(uint32_t(ir.aggs[a].smem_word_off) * total_slots) + "u + prev_slot], Word(r_cstar));\n";
                body += "            }\n";
            }
            if (coal_a >= 0) {
                const auto &cag = ir.aggs[coal_a];
                const string base = to_string(uint32_t(cag.smem_word_off) * total_slots) + "u";
                if (cag.agg_op == TENZZA_AGG_OP_COUNT) {
                    body += "            if (r_cnt != 0u) atomicAddU64(&s_pool[" + base + "+prev_slot], Word(r_cnt));\n";
                } else if (cag.agg_op == TENZZA_AGG_OP_SUM_I128 || (cag.agg_op == TENZZA_AGG_OP_AVG && cag.is_int_avg != 0u)) {
                    if (IsNarrowIntDType(cag.input_dtype)) {
                        const string cexpr = (cag.smem_mode == 2u) ? "r_cstar" : "r_cnt";
                        body += "            if (" + cexpr + " != 0u) { if (r_s != 0) atomicAddU64(&s_pool[" + base + "+prev_slot], Word(r_s));";
                        if (cag.smem_mode == 1u) {
                            body += (cag.agg_op == TENZZA_AGG_OP_AVG)
                                        ? (" atomicAddU64(&s_pool[" + base + "+" + ts + "+prev_slot], Word(r_cnt));")
                                        : (" if (*reinterpret_cast<const volatile Word*>(&s_pool[" + base + "+" + ts + "+prev_slot])==0ULL) atomicAddU64(&s_pool[" + base + "+" + ts + "+prev_slot], 1ULL);");
                        }
                        body += " }\n";
                    } else {
                        body += "            if (r_cnt != 0u) { atomicAddI192(&s_pool[" + base + "+prev_slot],&s_pool[" + base + "+" + ts + "+prev_slot],&s_pool[" + base + "+2u*" + ts + "+prev_slot],r_lo,r_hi,r_hi<0?~0ULL:0ULL); atomicAddU64(&s_pool[" + base + "+3u*" + ts + "+prev_slot], Word(r_cnt)); }\n";
                    }
                } else {
                    const string cexpr = (cag.smem_mode == 3u) ? "r_cstar" : "r_cnt";
                    body += "            if (" + cexpr + " != 0u) { atomicAddF64(reinterpret_cast<double*>(&s_pool[" + base + "+prev_slot]), r_d);";
                    if (cag.smem_mode != 3u) body += " atomicAddU64(&s_pool[" + base + "+" + ts + "+prev_slot], Word(r_cnt));";
                    body += " }\n";
                }
            }
            body += "        } else {\n";
            if (cstar_mask != 0u) {
                body += "            if (r_cstar != 0u) {\n";
                for (uint32_t a = 0u; a < ir.num_aggs; ++a)
                    if ((cstar_mask & (1u << a)) != 0u)
                        body += "                atomicAddU64(&d_soa->ptrs[" + to_string(a) + "].u64_a[prev_slot], Word(r_cstar));\n";
                body += "            }\n";
            }
            if (coal_a >= 0) {
                const auto &cag = ir.aggs[coal_a];
                const string ptr = "d_soa->ptrs[" + to_string(coal_a) + "]";
                if (cag.agg_op == TENZZA_AGG_OP_COUNT) {
                    body += "            if (r_cnt != 0u) atomicAddU64(&" + ptr + ".u64_a[prev_slot], Word(r_cnt));\n";
                } else if (cag.agg_op == TENZZA_AGG_OP_SUM_I128 || (cag.agg_op == TENZZA_AGG_OP_AVG && cag.is_int_avg != 0u)) {
                    if (IsNarrowIntDType(cag.input_dtype)) {
                        const bool u = expr::IsUnsignedIntDType(cag.input_dtype) || cag.input_dtype == TENZZA_DTYPE_BOOL;
                        const string cexpr = (cag.smem_mode == 2u) ? "r_cstar" : "r_cnt";
                        body += "            if (" + cexpr + " != 0u) { Word lo = Word(r_s); Int hi = " + string(u ? "0LL" : "(Int(lo)<0?-1LL:0LL)") +
                                "; atomicAddI192(&" + ptr + ".u64_a[prev_slot],&" + ptr + ".u64_b[prev_slot],&" + ptr + ".u64_c[prev_slot],lo,hi,hi<0?~0ULL:0ULL); atomicAddU64(&" + ptr + ".u64_d[prev_slot], Word(" + cexpr + ")); }\n";
                    } else {
                        body += "            if (r_cnt != 0u) { atomicAddI192(&" + ptr + ".u64_a[prev_slot],&" + ptr + ".u64_b[prev_slot],&" + ptr + ".u64_c[prev_slot],r_lo,r_hi,r_hi<0?~0ULL:0ULL); atomicAddU64(&" + ptr + ".u64_d[prev_slot], Word(r_cnt)); }\n";
                    }
                } else {
                    const string cexpr = (cag.smem_mode == 3u) ? "r_cstar" : "r_cnt";
                    body += "            if (" + cexpr + " != 0u) { atomicAddF64(&" + ptr + ".f64_a[prev_slot], r_d); atomicAddU64(&" + ptr + ".u64_b[prev_slot], Word(" + cexpr + ")); }\n";
                }
            }
            body += "        }\n";
            if (cstar_mask != 0u) body += "        r_cstar = 0u;\n";
            if (coal_a >= 0) {
                const auto &cag = ir.aggs[coal_a];
                if (cag.agg_op == TENZZA_AGG_OP_COUNT) body += "        r_cnt = 0u;\n";
                else if (cag.agg_op == TENZZA_AGG_OP_SUM_I128 || (cag.agg_op == TENZZA_AGG_OP_AVG && cag.is_int_avg != 0u)) {
                    if (IsNarrowIntDType(cag.input_dtype)) { body += "        r_s = 0;"; if (cag.smem_mode != 2u) body += " r_cnt = 0u;"; body += "\n"; }
                    else body += "        r_lo = 0ULL; r_hi = 0LL; r_cnt = 0u;\n";
                } else {
                    body += "        r_d = 0.0;"; if (cag.smem_mode != 3u) body += " r_cnt = 0u;"; body += "\n";
                }
            }
        }
        body += "    };\n";
    }
    if (!use_smem) {
        body += "    bool has_prev = false; uint32_t prev_slot = 0xFFFFFFFFu;\n";
        body += !is_128 ? "    Word prev_k0 = 0ULL; bool prev_null = false;\n" : "    Word prev_k0 = 0ULL, prev_k1 = 0ULL; uint32_t prev_nm = 0u;\n";
        if (cstar_mask != 0u) body += "    Word r_cstar = 0ULL;\n";
        if (coal_a >= 0) {
            const auto &cag = ir.aggs[coal_a]; body += "    Word r_cnt = 0ULL;\n";
            if (cag.agg_op == TENZZA_AGG_OP_SUM_I128 || (cag.agg_op == TENZZA_AGG_OP_AVG && cag.is_int_avg != 0u)) body += "    Word r_lo = 0ULL; Int r_hi = 0LL;\n";
            else if (cag.agg_op == TENZZA_AGG_OP_SUM_F64 || cag.agg_op == TENZZA_AGG_OP_AVG) body += "    double r_d = 0.0;\n";
        }
        body += "    auto flush_run = [&]() {\n";
        if (cstar_mask != 0u) {
            body += "        if (r_cstar != 0ULL) {\n";
            for (uint32_t a = 0u; a < ir.num_aggs; ++a)
                if ((cstar_mask & (1u << a)) != 0u) body += "            atomicAddU64(&d_soa->ptrs[" + to_string(a) + "].u64_a[prev_slot], r_cstar);\n";
            body += "            r_cstar = 0ULL; }\n";
        }
        if (coal_a >= 0) {
            const auto &cag = ir.aggs[coal_a]; const string cid = to_string(coal_a);
            body += "        if (r_cnt != 0ULL) {\n";
            if (cag.agg_op == TENZZA_AGG_OP_COUNT) body += "            atomicAddU64(&d_soa->ptrs[" + cid + "].u64_a[prev_slot], r_cnt);\n";
            else if (cag.agg_op == TENZZA_AGG_OP_SUM_I128 || (cag.agg_op == TENZZA_AGG_OP_AVG && cag.is_int_avg != 0u))
                body += "            atomicAddI192(&d_soa->ptrs[" + cid + "].u64_a[prev_slot],&d_soa->ptrs[" + cid + "].u64_b[prev_slot],&d_soa->ptrs[" + cid + "].u64_c[prev_slot],r_lo,r_hi,r_hi<0?~0ULL:0ULL);\n"
                        "            atomicAddU64(&d_soa->ptrs[" + cid + "].u64_d[prev_slot], r_cnt); r_lo = 0ULL; r_hi = 0LL;\n";
            else body += "            atomicAddF64(&d_soa->ptrs[" + cid + "].f64_a[prev_slot], r_d); atomicAddU64(&d_soa->ptrs[" + cid + "].u64_b[prev_slot], r_cnt); r_d = 0.0;\n";
            body += "            r_cnt = 0ULL; }\n";
        }
        body += "    };\n";
    }
    body += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n";
    if (any_checked_i128) {
        body += "    const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;\n";
    }

    auto emit_grouped_consumer = [&](const string &ind_b, const std::vector<bool> &already_loaded,
                                     const string &abort_stmt, string &dst) -> bool {
        for (uint32_t c = 0u; c < ir.num_cols; ++c) {
            if (ir.cols[c].is_payload_col != 0u && (c >= already_loaded.size() || !already_loaded[c])) {
                EmitColumnLoad(ir.cols[c], c, ind_b, dst);
                if (ir.cols[c].storage_kind == FusedColStorageKind::CompressedFixed) {
                    dst += ind_b + "if (local_aborted) " + abort_stmt + "\n";
                }
            }
        }
        string kv[kFusedMaxGroupedKeys], kok[kFusedMaxGroupedKeys];
        for (uint32_t k = 0u; k < ir.num_keys; ++k) {
            if (ir.keys[k].is_expr != 0u) {
                string kres; if (!EmitExprCode(ir.keys[k].expr, "k" + to_string(k), ind_b, flags, dst, kres)) return false;
                dst += ind_b + "if (" + kres + ".failed) { local_ovf = true; local_aborted = true; " + abort_stmt + " }\n";
                kv[k] = kres + ".value"; kok[k] = kres + ".valid";
            } else { kv[k] = "c" + to_string(ir.keys[k].unified_col_idx) + "_v"; kok[k] = "c" + to_string(ir.keys[k].unified_col_idx) + "_ok"; }
        }
        EmitFusedNKeyPack(ir, kv, kok, ind_b, dst);

        if (is_b1) {
            if (!is_128) {
                dst += ind_b + "if (!(has_prev && prev_null == key_null && (key_null || prev_k0 == key64))) {\n" +
                       ind_b + "    if (has_prev) flush_b1();\n" +
                       ind_b + "    const uint32_t ls = lookupSmem64(my_skeys,my_srep," + to_string(scap) + "u,key64,key_null,uint32_t(r));\n" +
                       ind_b + "    if (ls != 0xFFFFFFFFu) { prev_in_smem = true; prev_slot = my_rep*" + to_string(stride_slots) + "u + ls; }\n" +
                       ind_b + "    else { prev_in_smem = false; prev_slot = probeGlobal64(d_ht_k0,d_ht_rep,ht_cap,key64,key_null,uint32_t(r),&d_flags[0]);\n" +
                       ind_b + "        if (prev_slot == 0xFFFFFFFFu) { has_prev = false; local_aborted = true; " + abort_stmt + " } }\n" +
                       ind_b + "    has_prev = true; prev_null = key_null; prev_k0 = key64;\n" + ind_b + "}\n";
            } else {
                dst += ind_b + "if (!(has_prev && prev_nm == nmask && prev_k0 == k0_enc && prev_k1 == k1_enc)) {\n" +
                       ind_b + "    if (has_prev) flush_b1();\n" +
                       ind_b + "    const uint32_t ls = lookupSmem128(my_sent,my_sk0,my_sk1," + to_string(scap) + "u,k0_enc,k1_enc,nmask,uint32_t(r));\n" +
                       ind_b + "    if (ls != 0xFFFFFFFFu) { prev_in_smem = true; prev_slot = my_rep*" + to_string(scap) + "u + ls; }\n" +
                       ind_b + "    else { prev_in_smem = false; prev_slot = probeGlobal128(d_ht_k0,d_ht_k1,d_ht_k2,ht_cap,k0_enc,k1_enc,nmask,uint32_t(r),&d_flags[0]);\n" +
                       ind_b + "        if (prev_slot == 0xFFFFFFFFu) { has_prev = false; local_aborted = true; " + abort_stmt + " } }\n" +
                       ind_b + "    has_prev = true; prev_nm = nmask; prev_k0 = k0_enc; prev_k1 = k1_enc;\n" + ind_b + "}\n";
            }
            if (cstar_mask != 0u) dst += ind_b + "++r_cstar;\n";
            for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
                const auto &ag = ir.aggs[a];
                if ((cstar_mask & (1u << a)) != 0u) continue;
                const string id = to_string(a), ind = ag.has_agg_filter ? (ind_b + "    ") : ind_b;
                if (ag.has_agg_filter) dst += ind_b + "if (bitValid(af" + id + "_bits, r)) {\n";
                if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                    if (b1_coal[a]) dst += ind + "++rb" + id + "_cnt;\n";
                    else {
                        dst += ind + "if (prev_in_smem) {\n"; EmitAccumSmemOne(ag, total_slots, "prev_slot", "1ULL", ind + "    ", dst);
                        dst += ind + "} else {\n"; EmitAccumGlobalOne(ag, a, "prev_slot", "1ULL", ind + "    ", dst); dst += ind + "}\n";
                    }
                } else {
                    string ve, ok;
                    if (ag.is_expr) {
                        string ares; if (!EmitExprCode(ag.expr, "ag" + id, ind, flags, dst, ares)) return false;
                        dst += ind + "if (" + ares + ".failed) { local_ovf = true; local_aborted = true; " + abort_stmt + " }\n";
                        ve = ares + ".value"; ok = ares + ".valid";
                    } else { ve = "c" + to_string(ag.unified_col_idx) + "_v"; ok = "c" + to_string(ag.unified_col_idx) + "_ok"; }
                    const string ind2 = ag.input_nullable ? (ind + "    ") : ind;
                    if (ag.input_nullable) dst += ind + "if (" + ok + ") {\n";
                    if (b1_coal[a]) {
                        if (ag.agg_op == TENZZA_AGG_OP_COUNT) dst += ind2 + "++rb" + id + "_cnt;\n";
                        else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
                            const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
                            if (IsNarrowIntDType(ag.input_dtype)) {
                                dst += ind2 + "rb" + id + "_s += static_cast<" + string(u ? "Word" : "Int") + ">(" + ve + ");";
                                if (ag.smem_mode != 2u) dst += " ++rb" + id + "_cnt;";
                                dst += "\n";
                            } else {
                                const string base = to_string(uint32_t(ag.smem_word_off) * total_slots) + "u";
                                const string ts = to_string(total_slots) + "u", ptr = "d_soa->ptrs[" + id + "]";
                                dst += ind2 + "{ Word vlo = " + (u ? ("Word(" + ve + ")") : ("Word(Int(" + ve + "))")) + "; Int vhi = " + string(u ? "0LL" : "(Int(vlo)<0?-1LL:0LL)") + ";\n" +
                                       ind2 + "  Word nlo = rb" + id + "_lo + vlo, c0 = nlo < rb" + id + "_lo; Int nhi = Int(Word(rb" + id + "_hi) + Word(vhi) + c0);\n" +
                                       ind2 + "  if (((rb" + id + "_hi<0)==(vhi<0)) && ((nhi<0)!=(rb" + id + "_hi<0))) {\n" +
                                       ind2 + "    if (prev_in_smem) { atomicAddI192(&s_pool[" + base + "+prev_slot],&s_pool[" + base + "+" + ts + "+prev_slot],&s_pool[" + base + "+2u*" + ts + "+prev_slot],rb" + id + "_lo,rb" + id + "_hi,rb" + id + "_hi<0?~0ULL:0ULL); atomicAddU64(&s_pool[" + base + "+3u*" + ts + "+prev_slot], Word(rb" + id + "_cnt)); }\n" +
                                       ind2 + "    else { atomicAddI192(&" + ptr + ".u64_a[prev_slot],&" + ptr + ".u64_b[prev_slot],&" + ptr + ".u64_c[prev_slot],rb" + id + "_lo,rb" + id + "_hi,rb" + id + "_hi<0?~0ULL:0ULL); atomicAddU64(&" + ptr + ".u64_d[prev_slot], Word(rb" + id + "_cnt)); }\n" +
                                       ind2 + "    rb" + id + "_lo = vlo; rb" + id + "_hi = vhi; rb" + id + "_cnt = 1u; }\n" +
                                       ind2 + "  else { rb" + id + "_lo = nlo; rb" + id + "_hi = nhi; ++rb" + id + "_cnt; } }\n";
                            }
                        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
                            const string cexpr = (ag.smem_mode == 3u) ? "(r_cstar == 1u)" : ("(rb" + id + "_cnt == 0u)");
                            dst += ind2 + "{ double dv = double(" + ve + "); rb" + id + "_d = " + cexpr + " ? dv : (rb" + id + "_d + dv);";
                            if (ag.smem_mode != 3u) dst += " ++rb" + id + "_cnt;";
                            dst += " }\n";
                        } else {
                            const string bit_m = to_string(1u << a) + "u";
                            dst += ind2 + "{ Word okv = encodeMinMaxOrder64(" + ve + "," + to_string(ag.input_dtype) + "); if ((r_has_mask & " + bit_m + ") == 0u || (okv " +
                                   string(ag.agg_op == TENZZA_AGG_OP_MIN ? "<" : ">") + " rb" + id + "_mm)) { rb" + id + "_mm = okv; r_has_mask |= " + bit_m + "; } }\n";
                        }
                    } else {
                        if (ag.checked_i128 != 0u) {
                            dst += ind2 + "{ const Word chi = Word(Bits(" + ve + ") >> 64u); if ((Int(chi) < 0 ? ~chi : chi) >= safe_i128_hi) { local_fb = true; local_aborted = true; " + abort_stmt + " } }\n";
                        }
                        dst += ind2 + "if (prev_in_smem) {\n"; EmitAccumSmemOne(ag, total_slots, "prev_slot", ve, ind2 + "    ", dst);
                        dst += ind2 + "} else {\n"; EmitAccumGlobalOne(ag, a, "prev_slot", ve, ind2 + "    ", dst); dst += ind2 + "}\n";
                    }
                    if (ag.input_nullable) dst += ind + "}\n";
                }
                if (ag.has_agg_filter) dst += ind_b + "}\n";
            }
        } else if (use_smem) {
            if (!is_128) {
                dst += ind_b + "if (!(has_prev && prev_null == key_null && (key_null || prev_k0 == key64))) {\n" +
                       ind_b + "    if (has_prev) flush_b2();\n" +
                       ind_b + "    const uint32_t ls = lookupSmem64(s_keys,s_rep," + to_string(scap) + "u,key64,key_null,uint32_t(r));\n" +
                       ind_b + "    if (ls != 0xFFFFFFFFu) { prev_in_smem = true; prev_slot = ls; }\n" +
                       ind_b + "    else { prev_in_smem = false; prev_slot = probeGlobal64(d_ht_k0,d_ht_rep,ht_cap,key64,key_null,uint32_t(r),&d_flags[0]);\n" +
                       ind_b + "        if (prev_slot == 0xFFFFFFFFu) { has_prev = false; local_aborted = true; " + abort_stmt + " } }\n" +
                       ind_b + "    has_prev = true; prev_null = key_null; prev_k0 = key64;\n" + ind_b + "}\n";
            } else {
                dst += ind_b + "if (!(has_prev && prev_nm == nmask && prev_k0 == k0_enc && prev_k1 == k1_enc)) {\n" +
                       ind_b + "    if (has_prev) flush_b2();\n" +
                       ind_b + "    const uint32_t ls = lookupSmem128(s_ent,s_k0,s_k1," + to_string(scap) + "u,k0_enc,k1_enc,nmask,uint32_t(r));\n" +
                       ind_b + "    if (ls != 0xFFFFFFFFu) { prev_in_smem = true; prev_slot = ls; }\n" +
                       ind_b + "    else { prev_in_smem = false; prev_slot = probeGlobal128(d_ht_k0,d_ht_k1,d_ht_k2,ht_cap,k0_enc,k1_enc,nmask,uint32_t(r),&d_flags[0]);\n" +
                       ind_b + "        if (prev_slot == 0xFFFFFFFFu) { has_prev = false; local_aborted = true; " + abort_stmt + " } }\n" +
                       ind_b + "    has_prev = true; prev_nm = nmask; prev_k0 = k0_enc; prev_k1 = k1_enc;\n" + ind_b + "}\n";
            }
            if (cstar_mask != 0u) dst += ind_b + "++r_cstar;\n";
            for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
                const auto &ag = ir.aggs[a];
                if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR && ((cstar_mask & (1u << a)) != 0u)) continue;
                const string id = to_string(a), ind = ag.has_agg_filter ? (ind_b + "    ") : ind_b;
                if (ag.has_agg_filter) dst += ind_b + "if (bitValid(af" + id + "_bits, r)) {\n";
                if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                    dst += ind + "if (prev_in_smem) {\n"; EmitAccumSmemOne(ag, total_slots, "prev_slot", "1ULL", ind + "    ", dst);
                    dst += ind + "} else {\n"; EmitAccumGlobalOne(ag, a, "prev_slot", "1ULL", ind + "    ", dst); dst += ind + "}\n";
                } else {
                    string ve, ok;
                    if (ag.is_expr) {
                        string ares; if (!EmitExprCode(ag.expr, "ag" + id, ind, flags, dst, ares)) return false;
                        dst += ind + "if (" + ares + ".failed) { local_ovf = true; local_aborted = true; " + abort_stmt + " }\n";
                        ve = ares + ".value"; ok = ares + ".valid";
                    } else { ve = "c" + to_string(ag.unified_col_idx) + "_v"; ok = "c" + to_string(ag.unified_col_idx) + "_ok"; }
                    const string ind2 = ag.input_nullable ? (ind + "    ") : ind;
                    if (ag.input_nullable) dst += ind + "if (" + ok + ") {\n";
                    if (int(a) == coal_a) {
                        if (ag.agg_op == TENZZA_AGG_OP_COUNT) dst += ind2 + "++r_cnt;\n";
                        else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
                            const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
                            if (IsNarrowIntDType(ag.input_dtype)) {
                                dst += ind2 + "r_s += static_cast<" + string(u ? "Word" : "Int") + ">(" + ve + ");";
                                if (ag.smem_mode != 2u) dst += " ++r_cnt;";
                                dst += "\n";
                            } else {
                                const string base = to_string(uint32_t(ag.smem_word_off) * total_slots) + "u";
                                const string ts = to_string(total_slots) + "u", ptr = "d_soa->ptrs[" + id + "]";
                                dst += ind2 + "{ Word vlo = " + (u ? ("Word(" + ve + ")") : ("Word(Int(" + ve + "))")) + "; Int vhi = " + string(u ? "0LL" : "(Int(vlo)<0?-1LL:0LL)") + ";\n" +
                                       ind2 + "  Word nlo = r_lo + vlo, c0 = nlo < r_lo; Int nhi = Int(Word(r_hi) + Word(vhi) + c0);\n" +
                                       ind2 + "  if (((r_hi<0)==(vhi<0)) && ((nhi<0)!=(r_hi<0))) {\n" +
                                       ind2 + "    if (prev_in_smem) { atomicAddI192(&s_pool[" + base + "+prev_slot],&s_pool[" + base + "+" + ts + "+prev_slot],&s_pool[" + base + "+2u*" + ts + "+prev_slot],r_lo,r_hi,r_hi<0?~0ULL:0ULL); atomicAddU64(&s_pool[" + base + "+3u*" + ts + "+prev_slot], Word(r_cnt)); }\n" +
                                       ind2 + "    else { atomicAddI192(&" + ptr + ".u64_a[prev_slot],&" + ptr + ".u64_b[prev_slot],&" + ptr + ".u64_c[prev_slot],r_lo,r_hi,r_hi<0?~0ULL:0ULL); atomicAddU64(&" + ptr + ".u64_d[prev_slot], Word(r_cnt)); }\n" +
                                       ind2 + "    r_lo = vlo; r_hi = vhi; r_cnt = 1u; }\n" +
                                       ind2 + "  else { r_lo = nlo; r_hi = nhi; ++r_cnt; } }\n";
                            }
                        } else {
                            const string cexpr = (ag.smem_mode == 3u) ? "(r_cstar == 1u)" : "(r_cnt == 0u)";
                            dst += ind2 + "{ double dv = double(" + ve + "); r_d = " + cexpr + " ? dv : (r_d + dv);";
                            if (ag.smem_mode != 3u) dst += " ++r_cnt;";
                            dst += " }\n";
                        }
                    } else {
                        if (ag.checked_i128 != 0u) {
                            dst += ind2 + "{ const Word chi = Word(Bits(" + ve + ") >> 64u); if ((Int(chi) < 0 ? ~chi : chi) >= safe_i128_hi) { local_fb = true; local_aborted = true; " + abort_stmt + " } }\n";
                        }
                        dst += ind2 + "if (prev_in_smem) {\n"; EmitAccumSmemOne(ag, total_slots, "prev_slot", ve, ind2 + "    ", dst);
                        dst += ind2 + "} else {\n"; EmitAccumGlobalOne(ag, a, "prev_slot", ve, ind2 + "    ", dst); dst += ind2 + "}\n";
                    }
                    if (ag.input_nullable) dst += ind + "}\n";
                }
                if (ag.has_agg_filter) dst += ind_b + "}\n";
            }
        } else {
            if (!is_128) {
                dst += ind_b + "uint32_t gslot = 0xFFFFFFFFu;\n" +
                       ind_b + "if (has_prev && prev_null == key_null && (key_null || prev_k0 == key64)) gslot = prev_slot;\n" +
                       ind_b + "else { if (has_prev) flush_run(); gslot = probeGlobal64(d_ht_k0,d_ht_rep,ht_cap,key64,key_null,uint32_t(r),&d_flags[0]);\n" +
                       ind_b + "    if (gslot == 0xFFFFFFFFu) { has_prev = false; local_aborted = true; " + abort_stmt + " } has_prev = true; prev_null = key_null; prev_k0 = key64; prev_slot = gslot; }\n";
            } else {
                dst += ind_b + "uint32_t gslot = 0xFFFFFFFFu;\n" +
                       ind_b + "if (has_prev && prev_nm == nmask && prev_k0 == k0_enc && prev_k1 == k1_enc) gslot = prev_slot;\n" +
                       ind_b + "else { if (has_prev) flush_run(); gslot = probeGlobal128(d_ht_k0,d_ht_k1,d_ht_k2,ht_cap,k0_enc,k1_enc,nmask,uint32_t(r),&d_flags[0]);\n" +
                       ind_b + "    if (gslot == 0xFFFFFFFFu) { has_prev = false; local_aborted = true; " + abort_stmt + " } has_prev = true; prev_nm = nmask; prev_k0 = k0_enc; prev_k1 = k1_enc; prev_slot = gslot; }\n";
            }
            if (cstar_mask != 0u) dst += ind_b + "++r_cstar;\n";
            for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
                const auto &ag = ir.aggs[a];
                if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR && ((cstar_mask & (1u << a)) != 0u)) continue;
                const string id = to_string(a), ind = ag.has_agg_filter ? (ind_b + "    ") : ind_b;
                if (ag.has_agg_filter) dst += ind_b + "if (bitValid(af" + id + "_bits, r)) {\n";
                if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR) { EmitAccumGlobalOne(ag, a, "gslot", "1ULL", ind, dst); }
                else {
                    string ve, ok;
                    if (ag.is_expr) {
                        string ares; if (!EmitExprCode(ag.expr, "ag" + id, ind, flags, dst, ares)) return false;
                        dst += ind + "if (" + ares + ".failed) { local_ovf = true; local_aborted = true; " + abort_stmt + " }\n";
                        ve = ares + ".value"; ok = ares + ".valid";
                    } else { ve = "c" + to_string(ag.unified_col_idx) + "_v"; ok = "c" + to_string(ag.unified_col_idx) + "_ok"; }
                    const string ind2 = ag.input_nullable ? (ind + "    ") : ind;
                    if (ag.input_nullable) dst += ind + "if (" + ok + ") {\n";
                    if (int(a) == coal_a) {
                        if (ag.agg_op == TENZZA_AGG_OP_COUNT) dst += ind2 + "++r_cnt;\n";
                        else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
                            const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
                            dst += ind2 + "{ Word vlo = " + (u ? ("Word(" + ve + ")") : ("Word(Int(" + ve + "))")) + "; Int vhi = " + string(u ? "0LL" : "(Int(vlo)<0?-1LL:0LL)") + ";\n" +
                                   ind2 + "  Word nlo = r_lo + vlo, c0 = nlo < r_lo; Int nhi = Int(Word(r_hi) + Word(vhi) + c0);\n" +
                                   ind2 + "  if (((r_hi<0)==(vhi<0)) && ((nhi<0)!=(r_hi<0))) { atomicAddI192(&d_soa->ptrs[" + id + "].u64_a[gslot],&d_soa->ptrs[" + id +
                                   "].u64_b[gslot],&d_soa->ptrs[" + id + "].u64_c[gslot],vlo,vhi,vhi<0?~0ULL:0ULL); atomicAddU64(&d_soa->ptrs[" + id + "].u64_d[gslot],1ULL); }\n" +
                                   ind2 + "  else { r_lo = nlo; r_hi = nhi; ++r_cnt; } }\n";
                        } else { dst += ind2 + "double dv = double(" + ve + "); r_d = (r_cnt == 0ULL) ? dv : (r_d + dv); ++r_cnt;\n"; }
                    } else {
                        if (ag.checked_i128 != 0u) {
                            dst += ind2 + "{ const Word chi = Word(Bits(" + ve + ") >> 64u); if ((Int(chi) < 0 ? ~chi : chi) >= safe_i128_hi) { local_fb = true; local_aborted = true; " + abort_stmt + " } }\n";
                        }
                        EmitAccumGlobalOne(ag, a, "gslot", ve, ind2, dst);
                    }
                    if (ag.input_nullable) dst += ind + "}\n";
                }
                if (ag.has_agg_filter) dst += ind_b + "}\n";
            }
        }
        return true;
    };

    if (use_refill) {
        body += "    auto consume_row = [&](Word r) {\n";
        std::vector<bool> none_loaded(ir.num_cols, false);
        if (!emit_grouped_consumer("        ", none_loaded, "return;", body)) return false;
        body += "    };\n"
                "    auto flush_refill = [&]() {\n"
                "        const uint32_t cnt = s_refill.count; if (cnt == 0u) return;\n"
                "        const uint32_t dr = (tid < cnt) ? s_refill.rows[tid] : 0u; __syncthreads();\n"
                "        if (tid == 0u) s_refill.count = 0u; __syncthreads();\n"
                "        if (tid < cnt && !local_aborted) consume_row(Word(dr));\n"
                "    };\n";
    }

    body += "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, row_begin, row_end);\n";
    if (ir.num_comp_cols > 0u) body += "    Word cached_fast_end = 0ULL;\n";
    body += "    uint32_t tile_iter = 0u;\n"
            "    for (Word block_row = row_begin; block_row < row_end; block_row += " + tile_rows + ", ++tile_iter) {\n"
            "        if ((tile_iter & " + abort_mask + ") == 0u) {\n"
            "            __syncthreads();\n"
            "            if (tid == 0u) { uint32_t ab = (d_abort_flag && *reinterpret_cast<const volatile uint32_t*>(d_abort_flag)) ? 1u : 0u;\n"
            "                if (ab | *reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[2])) s_stop = 1u; }\n"
            "            __syncthreads(); if (s_stop != 0u) { local_aborted = true; break; }\n        }\n";
    if (ir.has_global_filter_bits != 0u || ir.num_comp_cols > 0u)
        body += "        const Word block_end = (block_row + " + tile_rows + " < row_end) ? (block_row + " + tile_rows + ") : row_end;\n";
    if (ir.has_global_filter_bits != 0u) {
        body += "        if ((block_row & 63ULL) == 0ULL) { Word any_b = 0ULL;\n"
                "            for (Word w = block_row >> 6u, we = (block_end + 63ULL) >> 6u; w < we; ++w) any_b |= d_global_filter[w];\n"
                "            if (any_b == 0ULL) continue; }\n";
    }
    if (ir.num_comp_cols > 0u) {
        if (use_refill) {
            body += "        if (block_end > cached_fast_end) { flush_refill(); cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp); }\n";
        } else {
            body += "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp);\n";
        }
    }
    if (use_1024) {
        body += "        #pragma unroll 1\n"
                "        for (uint32_t u = 0u; u < 4u; ++u) {\n"
                "        const Word r = block_row + Word(u) * 256ULL + tid;\n";
    } else {
        body += "        const Word r = block_row + tid;\n";
    }
    if (use_refill) body += "        bool passed = false;\n";
    body += "        do {\n            if (r >= row_end || local_aborted) break;\n";
    if (ir.has_global_filter_bits != 0u) body += "            if (!bitValid(d_global_filter, r)) break;\n";
    std::vector<bool> col_loaded(ir.num_cols, false);
    const uint32_t sip_c =
        (ir.has_sip_bloom != 0u && ir.sip_unified_col_idx < ir.num_cols &&
         IsSipBloomColEligible(ir.cols[ir.sip_unified_col_idx]))
            ? uint32_t(ir.sip_unified_col_idx)
            : uint32_t(kFusedInvalidColIdx);
    if (sip_c < ir.num_cols) {
        EmitColumnLoad(ir.cols[sip_c], sip_c, "            ", body);
        if (ir.cols[sip_c].storage_kind == FusedColStorageKind::CompressedFixed) {
            body += "            if (local_aborted) break;\n";
        }
        col_loaded[sip_c] = true;
        EmitSipBloomCheck(ir, "            ", "break;", body);
    }
    if (ir.has_filter_prog != 0u) {
        if (!EmitLazyAndFilter(ir, "f", "            ", flags, col_loaded, body,
                               /*set_pred_on_pass=*/false)) {
            return false;
        }
    } else {
        for (uint32_t c = 0u; c < ir.num_cols; ++c) {
            if (ir.cols[c].is_filter_col != 0u && !col_loaded[c]) {
                EmitColumnLoad(ir.cols[c], c, "            ", body);
                if (ir.cols[c].storage_kind == FusedColStorageKind::CompressedFixed) {
                    body += "            if (local_aborted) break;\n";
                }
                col_loaded[c] = true;
            }
        }
    }
    if (use_refill) {
        body += "            passed = true;\n        } while (false);\n";
        EmitLaneRefillDispatch(body, "        ", "consume_row");
        body += use_1024 ? "        }\n    }\n" : "    }\n";
        body += "    if (s_stop == 0u) flush_refill();\n";
    } else {
        if (!emit_grouped_consumer("            ", col_loaded, "break;", body)) return false;
        body += use_1024 ? "        } while (false);\n        }\n    }\n" : "        } while (false);\n    }\n";
    }

    body += "    if (local_ovf) atomicOr(&d_flags[1], 1u);\n    if (local_fb) atomicOr(&d_flags[2], 1u);\n";
    if (!use_smem) { body += "    if (!local_aborted && has_prev) flush_run();\n}\n"; finish_b(); return true; }
    if (is_b1) body += "    if (!local_aborted && has_prev) flush_b1();\n";
    else body += "    if (!local_aborted && has_prev) flush_b2();\n";

    body += "    __syncthreads();\n"
            "    if ((*reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[2])) != 0u) return;\n"
            "    for (uint32_t idx = tid; idx < " + to_string(total_slots) + "u; idx += 256u) {\n";
    if (!is_128) {
        body += "        const uint32_t rep = idx / " + to_string(stride_slots) + "u, ls = idx - rep * " + to_string(stride_slots) + "u;\n"
                "        Word key = 0ULL; bool is_null = false; uint32_t rrow = s_rep[idx];\n"
                "        if (ls < " + to_string(scap) + "u) { key = s_keys[rep * " + to_string(scap) + "u + ls]; if (key == ~0ULL) continue; }\n"
                "        else { if (rrow == 0xFFFFFFFFu) continue; if (ls == " + to_string(scap) + "u) key = ~0ULL; else is_null = true; }\n"
                "        const uint32_t gslot = probeGlobal64(d_ht_k0, d_ht_rep, ht_cap, key, is_null, rrow, &d_flags[0]);\n";
    } else {
        body += "        const Word ent = s_ent[idx]; if (ent == ~0ULL) continue;\n"
                "        const uint32_t gslot = probeGlobal128(d_ht_k0, d_ht_k1, d_ht_k2, ht_cap, s_k0[idx], s_k1[idx], uint32_t((ent >> 33u) & 0xFFULL), uint32_t(ent & 0xFFFFFFFFULL), &d_flags[0]);\n";
    }
    body += "        if (gslot == 0xFFFFFFFFu) continue;\n";
    bool need_cstar_cnt = false;
    if (ir.first_unfiltered_cstar >= 0) {
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            if (ir.aggs[a].smem_mode == 2u || ir.aggs[a].smem_mode == 3u) { need_cstar_cnt = true; break; }
        }
    }
    if (need_cstar_cnt)
        body += "        const Word cstar_cnt = s_pool[" + to_string(uint32_t(ir.aggs[ir.first_unfiltered_cstar].smem_word_off) * total_slots) + "u + idx];\n";
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a];
        const string base = to_string(uint32_t(ag.smem_word_off) * total_slots) + "u", ts = to_string(total_slots) + "u", ptr = "d_soa->ptrs[" + to_string(a) + "]";
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
            body += "        { Word c = s_pool[" + base + "+idx]; if (c) atomicAddU64(&" + ptr + ".u64_a[gslot], c); }\n";
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
            const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
            if (ag.smem_mode == 1u || ag.smem_mode == 2u) {
                const string cs = (ag.smem_mode == 2u) ? "cstar_cnt" : ("s_pool[" + base + "+" + ts + "+idx]");
                body += "        { Word c = " + cs + "; if (c) { Word lo = s_pool[" + base + "+idx]; Int hi = " +
                        string(u ? "0LL" : "(Int(lo)<0?-1LL:0LL)") + "; atomicAddI192(&" + ptr + ".u64_a[gslot],&" + ptr +
                        ".u64_b[gslot],&" + ptr + ".u64_c[gslot],lo,hi,hi<0?~0ULL:0ULL); atomicAddU64(&" + ptr + ".u64_d[gslot], c); } }\n";
            } else {
                body += "        { Word c = s_pool[" + base + "+3u*" + ts + "+idx]; if (c) { atomicAddI192(&" + ptr + ".u64_a[gslot],&" + ptr +
                        ".u64_b[gslot],&" + ptr + ".u64_c[gslot],s_pool[" + base + "+idx],Int(s_pool[" + base + "+" + ts + "+idx]),s_pool[" +
                        base + "+2u*" + ts + "+idx]); atomicAddU64(&" + ptr + ".u64_d[gslot], c); } }\n";
            }
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
            const string cs = (ag.smem_mode == 3u) ? "cstar_cnt" : ("s_pool[" + base + "+" + ts + "+idx]");
            body += "        { Word c = " + cs + "; if (c) { atomicAddF64(&" + ptr + ".f64_a[gslot], *reinterpret_cast<const double*>(&s_pool[" +
                    base + "+idx])); atomicAddU64(&" + ptr + ".u64_b[gslot], c); } }\n";
        } else if (ag.input_dtype == TENZZA_DTYPE_I128) {
            body += "        { if (s_pool[" + base + "+3u*" + ts + "+idx]) { atomicMinMaxI128(&" + ptr + ".u64_a[gslot],&" + ptr +
                    ".u64_b[gslot],&" + ptr + ".u64_c[gslot],&" + ptr + ".u64_d[gslot],s_pool[" + base + "+" + ts + "+idx]," +
                    "Int(s_pool[" + base + "+idx] ^ 0x8000000000000000ULL)," +
                    string(ag.agg_op == TENZZA_AGG_OP_MIN ? "true" : "false") + "); } }\n";
        } else {
            body += "        { if (s_pool[" + base + "+" + ts + "+idx]) { " + string(ag.agg_op == TENZZA_AGG_OP_MIN ? "atomicMinU64" : "atomicMaxU64") +
                    "(&" + ptr + ".u64_a[gslot], s_pool[" + base + "+idx]); if (*reinterpret_cast<const volatile Word*>(&" + ptr +
                    ".u64_b[gslot])==0ULL) atomicAddU64(&" + ptr + ".u64_b[gslot], 1ULL); } }\n";
        }
    }
    body += "    }\n}\n";
    finish_b();
    return true;
}

// ---------------------------------------------------------------------------
// Permanent Process-Lifetime Immortal Async Module Cache + Persistent Disk Cache
// ---------------------------------------------------------------------------

using CacheKey = tenzza::common::runtime_utils::JitCacheKey;

string LowerTrimEnv(const char *raw) {
    if (!raw || !*raw) return {};
    string out;
    for (const char *p = raw; *p && out.size() < 64u; ++p) {
        const unsigned char ch = static_cast<unsigned char>(*p);
        if (!std::isspace(ch)) out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

bool IsTruthyEnv(const char *name) {
    const string low = LowerTrimEnv(std::getenv(name));
    return low == "1" || low == "true" || low == "yes" || low == "on";
}

std::shared_ptr<CompiledJitModule> TryLoadFusedAggFromDisk(const CacheKey &key,
                                                           const FusedAggStructuralIR &ir,
                                                           const std::atomic<bool> &stopping) {
    if (stopping.load(std::memory_order_acquire) || !IsJitDiskCacheEnabled()) return {};
    const string arch_tag = RtcTargetArchTag(key.device, key.arch);
    if (arch_tag.empty()) return {};
    const string sfx = tenzza::common::runtime_utils::FormatSignatureHex(key.hi, key.lo);
    const bool is_f0 = (ir.mode == FusedAggMode::BitmaskFilterF0);
    const string expected_entry = string(is_f0 ? "tenzza_e5_filt_" : "tenzza_e5_agg_") + sfx;
    const string disk_hash = string(is_f0 ? "e5filt_" : "e5agg_") + sfx;
    std::vector<uint8_t> binary;
    if (!LoadJitBinaryFromDisk(arch_tag, kJitDiskCacheAbiVer, disk_hash, expected_entry, binary)) {
        return {};
    }
    if (stopping.load(std::memory_order_acquire)) return {};
    return LoadFromBinaryBytes(binary, expected_entry, key.device);
}

std::shared_ptr<CompiledJitModule> CompileFusedAggModule(const CacheKey &key,
                                                         const FusedAggStructuralIR &ir,
                                                         const std::atomic<bool> &stopping) {
    if (stopping.load(std::memory_order_acquire)) return {};
    if (auto disk_hit = TryLoadFusedAggFromDisk(key, ir, stopping)) return disk_hit;
    if (stopping.load(std::memory_order_acquire)) return {};

    const string sfx = tenzza::common::runtime_utils::FormatSignatureHex(key.hi, key.lo);
    const bool is_f0 = (ir.mode == FusedAggMode::BitmaskFilterF0);
    const string disk_hash = string(is_f0 ? "e5filt_" : "e5agg_") + sfx;
    const string arch_tag = RtcTargetArchTag(key.device, key.arch);

    string source, func_name, err;
    if (!EmitFusedAggKernelSource(ir, source, func_name, err)) return {};
    if (stopping.load(std::memory_order_acquire)) return {};

    std::vector<uint8_t> binary;
    if (!CompileToBinaryBytes(key.device, key.arch, source, binary)) return {};
    if (stopping.load(std::memory_order_acquire)) return {};

    auto compiled = LoadFromBinaryBytes(binary, func_name, key.device);
    if (!compiled) return {};
    if (!arch_tag.empty() && !stopping.load(std::memory_order_acquire)) {
        (void)StoreJitBinaryToDisk(arch_tag, kJitDiskCacheAbiVer, disk_hash, func_name, binary);
    }
    return compiled;
}

class FusedAggModuleCache {
public:
    static constexpr size_t kCapacity = 128u;
    static constexpr size_t kMaxPending = 8u;

    FusedAggModuleCache()
        : cache_(kCapacity, kMaxPending, &TryLoadFusedAggFromDisk, &CompileFusedAggModule) {}

    std::shared_ptr<CompiledJitModule> Acquire(const FusedAggStructuralIR &ir, int device,
                                               const string &arch, bool block) {
        CacheKey key{ir.sig_lo, ir.sig_hi, device, arch};
        return cache_.Acquire(key, ir, block);
    }

    void Clear() { cache_.Clear(); }
    void StopWorkerForExit(bool bounded_for_process_exit = false) {
        cache_.StopWorkerForExit(bounded_for_process_exit);
    }

private:
    detail::AsyncFusedModuleCache<CacheKey, FusedAggStructuralIR, CompiledJitModule> cache_;
};

std::atomic<bool> g_fused_cache_started{false};
std::atomic<FusedAggModuleCache *> g_fused_cache_ptr{nullptr};

void StopFusedAggCacheWorkerAtExit() {
    if (auto *inst = g_fused_cache_ptr.load(std::memory_order_acquire)) {
        inst->StopWorkerForExit(/*bounded_for_process_exit=*/true);
    }
}

FusedAggModuleCache &GlobalFusedAggCache() {
    // Immortal process-lifetime singleton: registers a LIFO `std::atexit` handler
    // strictly after `RtcAvailable()` has `dlopen`ed `libnvrtc.so`/`libhiprtc.so`
    // so the background worker is joined cleanly BEFORE `_dl_fini()` tears down
    // LLVM/NVVM static globals, while skipping `cuModuleUnload` during `__cxa_finalize`.
    static FusedAggModuleCache *const inst = [] {
        auto *cache = new FusedAggModuleCache();
        g_fused_cache_ptr.store(cache, std::memory_order_release);
        g_fused_cache_started.store(true, std::memory_order_release);
        (void)std::atexit(&StopFusedAggCacheWorkerAtExit);
        return cache;
    }();
    return *inst;
}

} // namespace

// ---------------------------------------------------------------------------
// Public Internal Host Entrypoints
// ---------------------------------------------------------------------------

uint64_t FusedAggMinRowsThreshold() {
    const char *v = std::getenv("TENZZA_E5_FUSED_AGG_MIN_ROWS");
    if (!v || !*v) return 500000ULL;
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    return (end == v || *end != '\0') ? 500000ULL : uint64_t(parsed);
}

bool ShouldBlockFusedAggCompile() {
    if (IsTruthyEnv("TENZZA_JIT_SYNC_COMPILE") || IsTruthyEnv("TENZZA_E5_SYNC_COMPILE") ||
        IsTruthyEnv("TENZZA_JIT_SYNC")) {
        return true;
    }
    const string forced = LowerTrimEnv(std::getenv("TENZZA_FORCE_VARIANT"));
    return forced == "expr.e5_jit" || forced == "agg.e5_jit" || forced == "e5_jit";
}

bool LowerExprToFusedIR(const TenzzaExprProgramDesc &prog, uint32_t num_input_cols,
                        bool is_filter_stage, FusedColResolveFn resolve_fn, void *resolve_ctx,
                        FusedAggLiteralPack &literals, FusedExprIR &expr_out) {
    (void)is_filter_stage;
    expr_out = FusedExprIR{};
    if (tenzza::runtime::IsSpecializationsDisabledEffective(&prog)) return false;
    // Bit 1 = produces VARCHAR (unsupported here); bit 0 = uses INT128/DECIMAL(38,s) (supported!).
    if (prog.collation_is_non_binary != 0u || prog.num_instructions == 0u ||
        prog.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS || prog.output_reg >= kFusedMaxExprRegs ||
        prog.max_live_regs > kFusedMaxExprRegs || !IsScalarJitDType(prog.output_dtype) || (prog.flags & 2u) != 0u) {
        return false;
    }
    const uint32_t eff_inputs = (prog.num_inputs > 0u) ? uint32_t(prog.num_inputs) : num_input_cols;
    int reg_dt[kFusedMaxExprRegs];
    for (int &d : reg_dt) d = -1;
    expr_out.instructions.reserve(prog.num_instructions);

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &in = prog.instructions[pc];
        const uint8_t op = in.opcode, dt = in.result_type;
        if (in.dst_reg >= kFusedMaxExprRegs || !IsScalarJitDType(dt) || op == 0u || op > TENZZA_EOP_DECIMAL128_DIV ||
            op == TENZZA_EOP_STRING_SLICE_LIT || op == TENZZA_EOP_STRING_PRED_REF || op == TENZZA_EOP_STRING_SUBSTR) {
            return false;
        }
        const uint8_t use = expr::RegisterOperands(op, in.src1_reg, in.aux_u8);
        const uint8_t ops[3] = {in.src0_reg, in.src1_reg, in.src2_reg};
        for (unsigned p = 0u; p < 3u; ++p)
            if ((use & (1u << p)) != 0u && (ops[p] >= kFusedMaxExprRegs || reg_dt[ops[p]] < 0)) return false;

        FusedExprInstrIR ir{};
        ir.opcode = op; ir.dst_reg = in.dst_reg; ir.src0_reg = in.src0_reg; ir.src1_reg = in.src1_reg;
        ir.src2_reg = in.src2_reg; ir.result_type = dt; ir.flags = in.flags; ir.aux_u8 = in.aux_u8;

        auto push_const = [&]() -> bool {
            if (literals.words.size() >= 65534u) return false;
            ir.const_slot = uint16_t(literals.words.size());
            literals.words.push_back(static_cast<uint64_t>(in.imm_i64));
            return true;
        };
        auto push_const_i128 = [&]() -> bool {
            if (literals.words.size() + 2u >= 65534u) return false;
            ir.const_slot = uint16_t(literals.words.size());
            literals.words.push_back(static_cast<uint64_t>(in.imm_i64));
            literals.words.push_back(in.imm_u64);
            return true;
        };

        switch (op) {
        case TENZZA_EOP_COLUMN: {
            if (in.src0_reg >= eff_inputs || in.src0_reg >= num_input_cols || !resolve_fn) return false;
            uint16_t ucol = kFusedInvalidColIdx;
            if (!resolve_fn(resolve_ctx, in.src0_reg, dt, ucol)) return false;
            ir.unified_col_idx = ucol;
            break;
        }
        case TENZZA_EOP_CONSTANT:
            if ((in.flags & 1u) == 0u) {
                if (dt == TENZZA_DTYPE_I128) { if (!push_const_i128()) return false; }
                else { if (!push_const()) return false; }
            }
            break;
        case TENZZA_EOP_REFERENCE:
            if (reg_dt[in.src0_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_ADD: case TENZZA_EOP_SUBTRACT: case TENZZA_EOP_MULTIPLY:
            if (in.aux_u8 != 0u || (!expr::IsNumeric64DType(dt) && dt != TENZZA_DTYPE_I128) ||
                reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_DIVIDE:
            if (dt == TENZZA_DTYPE_I128) {
                if (reg_dt[in.src0_reg] != TENZZA_DTYPE_I128 || reg_dt[in.src1_reg] != TENZZA_DTYPE_I128) return false;
            } else if (!expr::IsNumeric64DType(dt) || !expr::IsNumeric64DType(uint8_t(reg_dt[in.src0_reg])) ||
                       !expr::IsNumeric64DType(uint8_t(reg_dt[in.src1_reg])) ||
                       (!expr::IsFloatDType(dt) && (reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt)))) {
                return false;
            }
            break;
        case TENZZA_EOP_INT_DIV: case TENZZA_EOP_MOD:
            if (reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt) ||
                (!expr::IsIntegerDType(dt) && dt != TENZZA_DTYPE_I128 &&
                 !(op == TENZZA_EOP_MOD && expr::IsFloatDType(dt)))) return false;
            break;
        case TENZZA_EOP_DECIMAL_ADD: case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY: case TENZZA_EOP_DECIMAL_DIV:
            if (reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt) ||
                !((dt == TENZZA_DTYPE_I32 && in.aux_u8 <= 9u) || (dt == TENZZA_DTYPE_I64 && in.aux_u8 <= 18u))) return false;
            ir.meta_i64 = in.imm_i64;
            break;
        case TENZZA_EOP_DECIMAL128_ADD: case TENZZA_EOP_DECIMAL128_SUB:
        case TENZZA_EOP_DECIMAL128_MUL: case TENZZA_EOP_DECIMAL128_DIV:
            if (dt != TENZZA_DTYPE_I128 ||
                (reg_dt[in.src0_reg] != TENZZA_DTYPE_I128 && reg_dt[in.src0_reg] != TENZZA_DTYPE_I64) ||
                (reg_dt[in.src1_reg] != TENZZA_DTYPE_I128 && reg_dt[in.src1_reg] != TENZZA_DTYPE_I64) ||
                in.aux_u8 > 38u) return false;
            ir.meta_i64 = in.imm_i64;
            break;
        case TENZZA_EOP_DECIMAL_ROUND: case TENZZA_EOP_DECIMAL_TRUNC: {
            if (reg_dt[in.src0_reg] != int(dt) ||
                !((dt == TENZZA_DTYPE_I16 && in.aux_u8 <= 4u) || (dt == TENZZA_DTYPE_I32 && in.aux_u8 <= 9u) ||
                  (dt == TENZZA_DTYPE_I64 && in.aux_u8 <= 18u) || (dt == TENZZA_DTYPE_I128 && in.aux_u8 <= 38u))) return false;
            const uint32_t max_sc = (dt == TENZZA_DTYPE_I128) ? 38u : 18u;
            const uint32_t in_s = uint32_t(in.imm_u64 & 0xFFFFFFFFULL), out_sp1 = uint32_t(in.imm_u64 >> 32u);
            if (in_s > max_sc || (out_sp1 > 0u && (out_sp1 - 1u) > max_sc)) return false;
            ir.meta_u64 = in.imm_u64;
            if (use == 1u) { if (!push_const()) return false; }
            else if (!expr::IsIntegerDType(uint8_t(reg_dt[in.src1_reg]))) return false;
            break;
        }
        case TENZZA_EOP_CAST: case TENZZA_EOP_TRY_CAST:
            if (op == TENZZA_EOP_TRY_CAST && in.aux_u8 != 0u) return false;
            if ((in.flags & expr::cast::kLogicalCast) != 0u) {
                if (dt == TENZZA_DTYPE_I128 || reg_dt[in.src0_reg] == TENZZA_DTYPE_I128) return false;
                if (!expr::cast::ValidSpec(in.imm_u64, uint8_t(reg_dt[in.src0_reg]), dt)) return false;
                const auto sp = expr::cast::Decode(in.imm_u64);
                if (sp.src == expr::cast::INTERVAL_KEY || sp.dst == expr::cast::INTERVAL_KEY) return false;
                ir.meta_u64 = in.imm_u64;
            } else if (dt == TENZZA_DTYPE_I128 && expr::IsFloatDType(uint8_t(reg_dt[in.src0_reg]))) {
                return false;
            }
            break;
        case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL: case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL: case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
        case TENZZA_EOP_IS_DISTINCT_FROM: case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
            if (dt != TENZZA_DTYPE_BOOL || reg_dt[in.src0_reg] != reg_dt[in.src1_reg]) return false;
            break;
        case TENZZA_EOP_AND: case TENZZA_EOP_OR:
            if (dt != TENZZA_DTYPE_BOOL || reg_dt[in.src0_reg] != TENZZA_DTYPE_BOOL || reg_dt[in.src1_reg] != TENZZA_DTYPE_BOOL) return false;
            break;
        case TENZZA_EOP_NOT: case TENZZA_EOP_IS_TRUE: case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE: case TENZZA_EOP_IS_NOT_FALSE:
            if (dt != TENZZA_DTYPE_BOOL || reg_dt[in.src0_reg] != TENZZA_DTYPE_BOOL) return false;
            break;
        case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL:
            if (dt != TENZZA_DTYPE_BOOL) return false;
            break;
        case TENZZA_EOP_CASE_WHEN:
            if (reg_dt[in.src0_reg] != TENZZA_DTYPE_BOOL || reg_dt[in.src1_reg] != int(dt) || reg_dt[in.src2_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_COALESCE: case TENZZA_EOP_NULLIF: case TENZZA_EOP_GREATEST: case TENZZA_EOP_LEAST:
            if (reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_NEG: case TENZZA_EOP_ABS:
            if ((!expr::IsNumeric64DType(dt) && dt != TENZZA_DTYPE_I128) || reg_dt[in.src0_reg] != int(dt) ||
                (op == TENZZA_EOP_NEG && expr::IsUnsignedIntDType(dt))) return false;
            break;
        case TENZZA_EOP_FLOOR: case TENZZA_EOP_CEIL: case TENZZA_EOP_TRUNC:
            if (!expr::IsNumeric64DType(dt) || reg_dt[in.src0_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_ROUND:
            if (!expr::IsNumeric64DType(dt) || reg_dt[in.src0_reg] != int(dt)) return false;
            if (use == 1u) { if (!push_const()) return false; }
            else if (!expr::IsIntegerDType(uint8_t(reg_dt[in.src1_reg]))) return false;
            break;
        case TENZZA_EOP_SIGN:
            if ((!expr::IsNumeric64DType(uint8_t(reg_dt[in.src0_reg])) && reg_dt[in.src0_reg] != TENZZA_DTYPE_I128) ||
                (dt != TENZZA_DTYPE_I8 && dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_I64)) return false;
            break;
        case TENZZA_EOP_SQRT: case TENZZA_EOP_LN: case TENZZA_EOP_LOG10: case TENZZA_EOP_EXP:
            if (!expr::IsFloatDType(dt) || reg_dt[in.src0_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_POW:
            if (!expr::IsFloatDType(dt) || reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_BIT_AND: case TENZZA_EOP_BIT_OR: case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_SHL: case TENZZA_EOP_BIT_SHR:
            if (!expr::IsIntegerDType(dt) || reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_BIT_NOT:
            if (!expr::IsIntegerDType(dt) || reg_dt[in.src0_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_EPOCH_MS:
            if (!expr::IsIntegerDType(uint8_t(reg_dt[in.src0_reg])) || dt != TENZZA_DTYPE_I64) return false;
            break;
        case TENZZA_EOP_MAKE_DATE:
            if (!expr::IsIntegerDType(uint8_t(reg_dt[in.src0_reg])) || !expr::IsIntegerDType(uint8_t(reg_dt[in.src1_reg])) ||
                !expr::IsIntegerDType(uint8_t(reg_dt[in.src2_reg])) || (dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_I64)) return false;
            break;
        case TENZZA_EOP_ADD_MONTHS_INTERVAL:
            if ((reg_dt[in.src0_reg] != TENZZA_DTYPE_I32 && reg_dt[in.src0_reg] != TENZZA_DTYPE_I64) ||
                (dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_I64)) return false;
            if (use == 1u) { if (!push_const()) return false; }
            else if (!expr::IsIntegerDType(uint8_t(reg_dt[in.src1_reg]))) return false;
            break;
        default:
            if ((!(op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_EXTRACT_MINUTE) &&
                 !(op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_TIMESTAMP_TO_DATE)) ||
                (reg_dt[in.src0_reg] != TENZZA_DTYPE_I32 && reg_dt[in.src0_reg] != TENZZA_DTYPE_I64)) return false;
            break;
        }
        reg_dt[in.dst_reg] = int(dt);
        expr_out.instructions.push_back(ir);
    }
    if (reg_dt[prog.output_reg] != int(prog.output_dtype)) return false;
    expr_out.active = true; expr_out.output_reg = prog.output_reg; expr_out.output_dtype = prog.output_dtype;
    return true;
}

uint64_t EstimateExprStaticDomainBoundWithLiterals(const FusedExprIR &expr,
                                                   const std::vector<FusedColDesc> &cols,
                                                   const std::vector<FusedColBounds> &bounds,
                                                   const FusedAggLiteralPack *literals) {
    if (!expr.active) return 0ULL;
    if (expr.output_dtype == TENZZA_DTYPE_BOOL) return 2ULL;
    constexpr uint64_t kMaxStaticBound = 262144ULL;
    uint64_t reg_bnd[kFusedMaxExprRegs]{};
    int reg_col[kFusedMaxExprRegs], reg_dt[kFusedMaxExprRegs];
    bool reg_is_const[kFusedMaxExprRegs]{};
    uint64_t reg_const_u64[kFusedMaxExprRegs]{};
    for (uint32_t i = 0u; i < kFusedMaxExprRegs; ++i) { reg_col[i] = -1; reg_dt[i] = -1; }
    auto bspan = [&](int cid, int64_t div_u) -> uint64_t {
        if (cid < 0 || size_t(cid) >= bounds.size() || !bounds[cid].has_bounds) return 0ULL;
        const int64_t lo = bounds[cid].min_val, hi = bounds[cid].max_val;
        if (hi < lo || lo == std::numeric_limits<int64_t>::min() || hi == std::numeric_limits<int64_t>::max()) return 0ULL;
        const uint64_t d = uint64_t(hi) - uint64_t(lo), s = (div_u <= 1LL) ? (d + 1ULL) : (d / uint64_t(div_u) + 2ULL);
        return s <= kMaxStaticBound ? s : 0ULL;
    };
    auto const_abs_u64 = [](uint8_t dt, uint64_t w, uint64_t &mag_out) -> bool {
        if (expr::IsSignedIntDType(dt)) {
            int64_t sv = 0LL;
            switch (dt) {
            case TENZZA_DTYPE_I8:  sv = static_cast<int8_t>(w); break;
            case TENZZA_DTYPE_I16: sv = static_cast<int16_t>(w); break;
            case TENZZA_DTYPE_I32: sv = static_cast<int32_t>(w); break;
            case TENZZA_DTYPE_I64: sv = static_cast<int64_t>(w); break;
            default: return false;
            }
            if (sv == 0LL || sv == std::numeric_limits<int64_t>::min()) return false;
            mag_out = static_cast<uint64_t>(sv < 0LL ? -sv : sv);
            return true;
        }
        if (expr::IsUnsignedIntDType(dt)) {
            uint64_t uv = 0ULL;
            switch (dt) {
            case TENZZA_DTYPE_U8:  uv = static_cast<uint8_t>(w); break;
            case TENZZA_DTYPE_U16: uv = static_cast<uint16_t>(w); break;
            case TENZZA_DTYPE_U32: uv = static_cast<uint32_t>(w); break;
            case TENZZA_DTYPE_U64: uv = w; break;
            default: return false;
            }
            if (uv == 0ULL) return false;
            mag_out = uv;
            return true;
        }
        return false;
    };
    auto dtype_mask_u64 = [](uint8_t dt, uint64_t w) -> uint64_t {
        switch (dt) {
        case TENZZA_DTYPE_BOOL: return w & 1ULL;
        case TENZZA_DTYPE_I8:
        case TENZZA_DTYPE_U8:   return w & 0xFFULL;
        case TENZZA_DTYPE_I16:
        case TENZZA_DTYPE_U16:  return w & 0xFFFFULL;
        case TENZZA_DTYPE_I32:
        case TENZZA_DTYPE_U32:  return w & 0xFFFFFFFFULL;
        default:                return w;
        }
    };
    auto popcount_u64 = [](uint64_t v) -> uint32_t {
        uint32_t c = 0u;
        while (v != 0ULL) { v &= (v - 1ULL); ++c; }
        return c;
    };
    for (const auto &ins : expr.instructions) {
        uint64_t b = 0ULL; int cs = -1; bool is_c = false; uint64_t c_u64 = 0ULL;
        switch (ins.opcode) {
        case TENZZA_EOP_COLUMN:
            cs = int(ins.unified_col_idx); b = bspan(cs, 1LL);
            if (b == 0ULL && ins.unified_col_idx < cols.size()) {
                if (cols[ins.unified_col_idx].dtype == TENZZA_DTYPE_BOOL) b = 2ULL;
                else if (cols[ins.unified_col_idx].dtype == TENZZA_DTYPE_I8 || cols[ins.unified_col_idx].dtype == TENZZA_DTYPE_U8) b = 256ULL;
            }
            break;
        case TENZZA_EOP_CONSTANT:
            b = 1ULL;
            if ((ins.flags & 1u) == 0u && literals != nullptr && ins.const_slot < literals->words.size()) {
                is_c = true;
                c_u64 = literals->words[ins.const_slot];
            }
            break;
        case TENZZA_EOP_REFERENCE:
            b = reg_bnd[ins.src0_reg]; cs = reg_col[ins.src0_reg];
            is_c = reg_is_const[ins.src0_reg]; c_u64 = reg_const_u64[ins.src0_reg];
            break;
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST: {
            // Any deterministic unary cast preserves NDV <= input NDV (including DATE -> TIMESTAMP!).
            b = reg_bnd[ins.src0_reg];
            const int sdt = reg_dt[ins.src0_reg];
            // Only propagate underlying source column id when numeric units are unchanged.
            if ((ins.flags & expr::cast::kLogicalCast) == 0u && sdt >= 0 &&
                expr::IsIntegerDType(static_cast<uint8_t>(sdt)) && expr::IsIntegerDType(ins.result_type)) {
                cs = reg_col[ins.src0_reg];
            }
            if (ins.result_type == TENZZA_DTYPE_BOOL) {
                b = (b > 0ULL) ? std::min<uint64_t>(b, 2ULL) : 2ULL;
            } else if (ins.result_type == TENZZA_DTYPE_I8 || ins.result_type == TENZZA_DTYPE_U8) {
                b = (b > 0ULL) ? std::min<uint64_t>(b, 256ULL) : 256ULL;
            }
            break;
        }
        case TENZZA_EOP_CASE_WHEN:
            if (reg_bnd[ins.src1_reg] && reg_bnd[ins.src2_reg]) {
                const uint64_t sum = reg_bnd[ins.src1_reg] + reg_bnd[ins.src2_reg];
                if (sum <= kMaxStaticBound) b = sum;
            }
            break;
        case TENZZA_EOP_COALESCE:
            if (reg_bnd[ins.src0_reg] && reg_bnd[ins.src1_reg]) {
                const uint64_t sum = reg_bnd[ins.src0_reg] + reg_bnd[ins.src1_reg];
                if (sum <= kMaxStaticBound) b = sum;
            }
            break;
        case TENZZA_EOP_EXTRACT_QUARTER: b = 4ULL; break;
        case TENZZA_EOP_EXTRACT_DOW:     b = 7ULL; break;
        case TENZZA_EOP_EXTRACT_MONTH:   b = 12ULL; break;
        case TENZZA_EOP_EXTRACT_HOUR:    b = 24ULL; break;
        case TENZZA_EOP_EXTRACT_DAY:     b = 31ULL; break;
        case TENZZA_EOP_EXTRACT_WEEK:    b = 53ULL; break;
        case TENZZA_EOP_EXTRACT_MINUTE: case TENZZA_EOP_EXTRACT_SECOND: b = 60ULL; break;
        case TENZZA_EOP_EXTRACT_DOY:     b = 366ULL; break;
        case TENZZA_EOP_SIGN:            b = 3ULL; break;
        case TENZZA_EOP_DATE_TRUNC_SECOND:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 1LL : 1000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_DAY: case TENZZA_EOP_TIMESTAMP_TO_DATE:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 1LL : 86400000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_HOUR:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 1LL : 3600000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_MINUTE:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 1LL : 60000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_WEEK:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 7LL : 7LL * 86400000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_MONTH:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 28LL : 28LL * 86400000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_QUARTER:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 90LL : 90LL * 86400000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_YEAR: case TENZZA_EOP_EXTRACT_YEAR:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 365LL : 365LL * 86400000000LL); break;
        case TENZZA_EOP_INT_DIV: {
            uint64_t div_u = 0ULL;
            if (expr::IsIntegerDType(ins.result_type) && reg_is_const[ins.src1_reg] &&
                const_abs_u64(ins.result_type, reg_const_u64[ins.src1_reg], div_u) &&
                div_u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                b = bspan(reg_col[ins.src0_reg], static_cast<int64_t>(div_u));
                if (reg_bnd[ins.src0_reg] > 0ULL && (b == 0ULL || reg_bnd[ins.src0_reg] < b)) {
                    b = reg_bnd[ins.src0_reg];
                }
            }
            break;
        }
        case TENZZA_EOP_MOD: {
            uint64_t m = 0ULL;
            if (expr::IsIntegerDType(ins.result_type) && reg_is_const[ins.src1_reg] &&
                const_abs_u64(ins.result_type, reg_const_u64[ins.src1_reg], m)) {
                const int sc = reg_col[ins.src0_reg];
                const bool non_neg = expr::IsUnsignedIntDType(ins.result_type) ||
                                     (sc >= 0 && size_t(sc) < bounds.size() && bounds[sc].has_bounds &&
                                      bounds[sc].min_val >= 0LL);
                const uint64_t card = non_neg ? m : (m <= (kMaxStaticBound / 2ULL + 1ULL) ? (2ULL * m - 1ULL) : 0ULL);
                if (card > 0ULL && card <= kMaxStaticBound) b = card;
                if (reg_bnd[ins.src0_reg] > 0ULL && (b == 0ULL || reg_bnd[ins.src0_reg] < b)) {
                    b = reg_bnd[ins.src0_reg];
                }
            }
            break;
        }
        case TENZZA_EOP_BIT_AND: {
            if (expr::IsIntegerDType(ins.result_type)) {
                const bool c0 = reg_is_const[ins.src0_reg];
                const bool c1 = reg_is_const[ins.src1_reg];
                if (c0 && c1) {
                    b = 1ULL;
                    is_c = true;
                    c_u64 = dtype_mask_u64(ins.result_type, reg_const_u64[ins.src0_reg] & reg_const_u64[ins.src1_reg]);
                } else if (c0 || c1) {
                    const uint64_t mask = dtype_mask_u64(ins.result_type, c0 ? reg_const_u64[ins.src0_reg] : reg_const_u64[ins.src1_reg]);
                    const uint32_t pc = popcount_u64(mask);
                    if (pc <= 18u) b = 1ULL << pc;
                    const uint64_t other_b = c0 ? reg_bnd[ins.src1_reg] : reg_bnd[ins.src0_reg];
                    if (other_b > 0ULL && (b == 0ULL || other_b < b)) b = other_b;
                }
            }
            break;
        }
        default:
            if (ins.result_type == TENZZA_DTYPE_BOOL) b = 2ULL;
            else if (ins.result_type == TENZZA_DTYPE_I8 || ins.result_type == TENZZA_DTYPE_U8) b = 256ULL;
            break;
        }
        reg_bnd[ins.dst_reg] = b; reg_col[ins.dst_reg] = cs; reg_dt[ins.dst_reg] = int(ins.result_type);
        reg_is_const[ins.dst_reg] = is_c; reg_const_u64[ins.dst_reg] = c_u64;
    }
    uint64_t out = reg_bnd[expr.output_reg];
    if (out == 0ULL && (expr.output_dtype == TENZZA_DTYPE_I8 || expr.output_dtype == TENZZA_DTYPE_U8)) out = 256ULL;
    return out;
}

bool PlanFusedGroupedLayout(FusedAggStructuralIR &ir, uint64_t est_ndv,
                            uint32_t max_smem_per_block, uint32_t warp_size) {
    if (ir.num_keys == 0u || ir.num_keys > kFusedMaxGroupedKeys || ir.num_aggs == 0u || ir.num_aggs > kFusedMaxGroupedAggs) return false;
    ir.first_unfiltered_cstar = -1;
    for (uint32_t a = 0u; a < ir.num_aggs; ++a)
        if (ir.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_STAR && ir.aggs[a].has_agg_filter == 0u) { ir.first_unfiltered_cstar = int8_t(a); break; }

    uint32_t wps = 0u;
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        auto &ag = ir.aggs[a]; ag.smem_word_off = uint16_t(wps); ag.smem_mode = 0u; uint32_t w = 1u;
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) w = 1u;
        else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
            if (IsNarrowIntDType(ag.input_dtype)) {
                if (ag.input_nullable == 0u && ag.has_agg_filter == 0u && ir.first_unfiltered_cstar >= 0) { ag.smem_mode = 2u; w = 1u; }
                else { ag.smem_mode = 1u; w = 2u; }
            } else w = 4u;
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
            if (ag.input_nullable == 0u && ag.has_agg_filter == 0u && ir.first_unfiltered_cstar >= 0) { ag.smem_mode = 3u; w = 1u; }
            else w = 2u;
        } else if (ag.input_dtype == TENZZA_DTYPE_I128) {
            w = 4u; // I128 MIN/MAX: ord_hi, lo, lock, cnt
        } else w = 2u;
        wps += w;
    }
    ir.smem_wps = uint16_t(wps);

    // Strictly respect hardware max_shared_mem_per_block (capped at 48 KiB for portability).
    const uint32_t hw_smem = std::min<uint32_t>(49152u, (max_smem_per_block > 0u) ? max_smem_per_block : 49152u);
    const uint32_t safe_hw_cap = (hw_smem > 1024u) ? (hw_smem - 1024u) : hw_smem;
    const uint32_t smem_comp = std::min<uint32_t>(ir.num_comp_cols, kFusedSmemCompCap);
    bool has_rle_comp = false;
    for (const auto &c : ir.cols) {
        if (c.storage_kind == FusedColStorageKind::CompressedFixed) {
            const uint8_t em = (c.comp_enc_mask == 0u) ? kFusedCompEncAll : c.comp_enc_mask;
            if ((em & kFusedCompEncRle) != 0u) { has_rle_comp = true; break; }
        }
    }
    const uint32_t rle_tile_cap = (has_rle_comp && smem_comp > 0u) ? ((ir.num_dfor_slots > 0u) ? 256u : 512u) : 0u;
    const uint32_t rle_smem_slots = (has_rle_comp && smem_comp > 0u) ? std::min<uint32_t>(smem_comp, (ir.num_dfor_slots >= 3u) ? 2u : 3u) : 0u;
    const uint32_t rle_smem_b = rle_smem_slots * rle_tile_cap * 10u + (rle_smem_slots > 0u ? 64u : 0u);
    const uint32_t comp_b = (smem_comp == 0u) ? 0u : (smem_comp * 160u + rle_smem_b + (ir.num_dfor_slots ? (uint32_t(ir.num_dfor_slots) + 1u) * 2048u : 0u) + 256u);
    const uint32_t refill_b = (ir.use_lane_refill != 0u) ? 2112u : 0u;
    const uint32_t base_limit =
        (ir.num_dfor_slots > 0u || has_rle_comp || (est_ndv > 0ULL && est_ndv <= 16ULL)) ? 40960u : 32768u;
    const uint32_t limit = std::min<uint32_t>(safe_hw_cap, base_limit);
    const uint32_t fixed_b = comp_b + refill_b;
    const uint32_t avail = (fixed_b < limit) ? (limit - fixed_b) : 0u;

    const bool is_128 = (ir.key_is_128 != 0u);
    const bool need_null_sent = (ir.key_pack.single_direct != 0u && ir.key_has_nulls != 0u);
    const uint32_t extra = is_128 ? 0u : (need_null_sent ? 2u : 1u);
    auto ht_b = [&](uint32_t reps, uint32_t cap) -> uint32_t {
        const uint32_t total = reps * (cap + extra);
        const uint64_t mb = is_128 ? (uint64_t(total) * 24ULL) : (uint64_t(reps * cap) * 8ULL + uint64_t(total) * 4ULL);
        const uint64_t pb = uint64_t(total) * uint64_t(wps) * 8ULL;
        return (mb + pb > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : uint32_t(mb + pb);
    };
    ir.smem_bounded_probe = 0u;
    if (est_ndv > 0ULL && est_ndv <= 32ULL) {
        if (warp_size != 64u && est_ndv <= 16ULL) {
            for (uint32_t cap : {32u, 16u}) {
                if (cap < est_ndv * 2ULL) continue;
                if (ht_b(8u, cap) <= avail) {
                    ir.mode = FusedAggMode::GroupedB1SmemRep;
                    ir.smem_reps = 8u;
                    ir.smem_cap = uint16_t(cap);
                    return true;
                }
            }
        }
        for (uint32_t cap : {64u, 32u, 16u}) {
            if (cap < est_ndv * 2ULL && cap < 64u) continue;
            if (ht_b(4u, cap) <= avail) {
                ir.mode = FusedAggMode::GroupedB1SmemRep;
                ir.smem_reps = 4u;
                ir.smem_cap = uint16_t(cap);
                return true;
            }
        }
    }
    if (est_ndv == 0ULL || est_ndv <= 65536ULL) {
        const uint32_t want = (est_ndv == 0ULL) ? 512u : uint32_t(std::min<uint64_t>(1024ULL, NextPow2U64(std::max<uint64_t>(64ULL, est_ndv * 2ULL))));
        for (uint32_t cap = want; cap >= 64u; cap >>= 1u) {
            if (ht_b(1u, cap) <= avail) {
                ir.mode = FusedAggMode::GroupedB2SmemBlock;
                ir.smem_reps = 1u;
                ir.smem_cap = uint16_t(cap);
                ir.smem_bounded_probe = (est_ndv == 0ULL || est_ndv > uint64_t(cap >> 1u)) ? 1u : 0u;
                return true;
            }
        }
    }
    ir.mode = FusedAggMode::GroupedB3Coalesced; ir.smem_reps = 0u; ir.smem_cap = 0u;
    return true;
}

void FinalizeFusedAggIRSignature(FusedAggStructuralIR &ir) {
    Fnv128 h;
    h.Byte(2u); // Codegen revision salt (cooperative SMEM RLE + lazy AND short-circuit).
    auto hexpr = [&](const FusedExprIR &e) {
        h.Byte(e.active ? 1u : 0u);
        if (!e.active) return;
        h.Byte(e.output_reg); h.Byte(e.output_dtype); h.U16(uint16_t(e.instructions.size()));
        for (const auto &i : e.instructions) {
            h.Byte(i.opcode); h.Byte(i.dst_reg); h.Byte(i.src0_reg); h.Byte(i.src1_reg); h.Byte(i.src2_reg);
            h.Byte(i.result_type); h.Byte(i.flags); h.Byte(i.aux_u8); h.U16(i.const_slot); h.U16(i.unified_col_idx);
            h.U64(uint64_t(i.meta_i64)); h.U64(i.meta_u64);
        }
    };
    h.Byte(uint8_t(ir.mode)); h.Byte(ir.has_global_filter_bits); h.Byte(ir.has_filter_prog);
    h.Byte(ir.has_sip_bloom); h.U16(ir.sip_unified_col_idx); h.Byte(ir.use_lane_refill);
    h.Byte(ir.num_keys); h.Byte(ir.key_is_128); h.Byte(ir.key_has_nulls); h.Byte(ir.num_aggs);
    h.U16(ir.num_cols); h.U16(ir.num_comp_cols); h.Byte(ir.num_dfor_slots); h.Byte(ir.smem_reps);
    h.Byte(ir.smem_bounded_probe);
    h.Byte(uint8_t(ir.first_unfiltered_cstar)); h.U16(ir.smem_cap); h.U16(ir.smem_wps);
    h.Byte(ir.key_pack.single_direct); h.Byte(ir.key_pack.total_bits);
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        const auto &f = ir.key_pack.fields[k];
        h.Byte(f.val_bits); h.Byte(f.bit_offset); h.Byte(f.has_null_bit); h.Byte(f.null_bit_pos);
        h.Byte(f.has_bias); h.Byte(f.is_dict_code); h.U16(f.bias_const_slot);
    }
    for (const auto &c : ir.cols) {
        h.Byte(uint8_t(c.storage_kind)); h.Byte(c.dtype); h.Byte(c.has_nulls); h.Byte(c.fixed_width);
        h.Byte(c.has_delta_for); h.U16(c.comp_slot); h.Byte(c.comp_enc_mask);
        h.Byte(c.is_filter_col); h.Byte(c.is_payload_col);
    }
    hexpr(ir.filter_expr);
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        h.Byte(ir.keys[k].is_expr); h.Byte(ir.keys[k].is_dict_code); h.Byte(ir.keys[k].dtype);
        h.Byte(ir.keys[k].nullable); h.U16(ir.keys[k].unified_col_idx); hexpr(ir.keys[k].expr);
    }
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a];
        h.Byte(ag.agg_op); h.Byte(ag.input_dtype); h.Byte(ag.is_int_avg); h.Byte(ag.is_expr);
        h.Byte(ag.has_agg_filter); h.Byte(ag.input_nullable); h.U16(ag.unified_col_idx);
        h.Byte(ag.smem_mode); h.Byte(ag.checked_i128); h.U16(ag.smem_word_off); hexpr(ag.expr);
    }
    h.Finish(ir.sig_lo, ir.sig_hi);
}

bool EmitFusedAggKernelSource(const FusedAggStructuralIR &ir, string &source_out, string &entry_out, string &error_out) {
    source_out.clear(); entry_out.clear(); error_out.clear();
    const string sfx = tenzza::common::runtime_utils::FormatSignatureHex(ir.sig_hi, ir.sig_lo);
    const bool is_f0 = (ir.mode == FusedAggMode::BitmaskFilterF0);
    const bool is_a0 = (ir.mode == FusedAggMode::UngroupedA0);
    const bool is_b  = !is_a0 && !is_f0;
    entry_out = string(is_f0 ? "tenzza_e5_filt_" : "tenzza_e5_agg_") + sfx;

    ExprEmitFlags flags{}; string kbody;
    bool ok = false;
    if (is_f0) ok = detail::EmitModeF0FilterKernel(ir, entry_out, flags, kbody);
    else if (is_a0) ok = EmitModeA0Kernel(ir, entry_out, flags, kbody);
    else ok = EmitModeBKernel(ir, entry_out, flags, kbody);
    if (!ok) { error_out = "Unsupported fused-agg JIT IR shape"; return false; }

    bool need_cell = (ir.has_filter_prog != 0u);
    bool need_float_bits = flags.float_bits || flags.canonical;
    bool need_narrow_read = false, need_bit_valid = (ir.has_global_filter_bits != 0u), need_byte_valid = false;
    bool need_order_key = is_b, need_order_f32 = false, need_order_f64 = false;
    bool need_limits = flags.limits || flags.int_arith || flags.casts || flags.logical_casts || flags.decimal;
    bool need_wide = flags.wide || flags.decimal;
    const bool sip_active = (kbody.find("sipBloomTest(") != string::npos);
    bool need_hash = is_b || sip_active;
    bool need_atomic_mm = false, need_atomic_mm128 = false, need_atomic_f64 = false, need_atomic_i192 = false;
    CompEmitConfig ccfg{};
    ccfg.num_comp = ir.num_comp_cols;
    ccfg.smem_comp = std::min<uint32_t>(ir.num_comp_cols, kFusedSmemCompCap);
    ccfg.num_dfor = ir.num_dfor_slots;
    ccfg.emit_const_tile = (is_f0 && ir.num_comp_cols > 0u && ir.num_comp_cols == ir.num_cols &&
                            ir.num_comp_cols <= kFusedSmemCompCap && ir.has_sip_bloom == 0u);

    for (const auto &c : ir.cols) {
        if (c.dtype == TENZZA_DTYPE_I128) need_wide = true;
        if (c.dtype == TENZZA_DTYPE_F32 || c.dtype == TENZZA_DTYPE_F64) need_float_bits = true;
        if (c.storage_kind == FusedColStorageKind::CompressedFixed) {
            const uint8_t em = (c.comp_enc_mask == 0u) ? kFusedCompEncAll : c.comp_enc_mask;
            if ((em & kFusedCompEncConst) != 0u) ccfg.need_const = true;
            if ((em & kFusedCompEncRle) != 0u) ccfg.need_rle = true;
            if ((em & kFusedCompEncBp) != 0u || c.has_delta_for != 0u) ccfg.need_bp = true;
            if ((em & kFusedCompEncUncomp) != 0u) ccfg.need_uncomp = true;
            if ((em & (kFusedCompEncConst | kFusedCompEncRle)) == 0u) ccfg.emit_const_tile = false;
            if (c.has_nulls != 0u) ccfg.need_null = true;
            if (c.has_delta_for != 0u) {
                ccfg.need_dfor_slow = true;
                if (c.comp_slot < kFusedSmemCompCap) ccfg.dfor_mask |= (1u << c.comp_slot);
            }
        } else {
            if (c.fixed_width != 0u && c.dtype != TENZZA_DTYPE_F32 && c.dtype != TENZZA_DTYPE_F64 &&
                c.dtype != TENZZA_DTYPE_I128) need_narrow_read = true;
            if (c.has_nulls != 0u) {
                if (c.storage_kind == FusedColStorageKind::FlatByteValid) need_byte_valid = true;
                else need_bit_valid = true;
            }
        }
    }
    if (sip_active && ir.sip_unified_col_idx < ir.cols.size()) {
        const auto dt = ir.cols[ir.sip_unified_col_idx].dtype;
        if (dt == TENZZA_DTYPE_F32) { need_order_f32 = true; need_float_bits = true; }
        if (dt == TENZZA_DTYPE_F64) { need_order_f64 = true; need_float_bits = true; }
    }
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        if (ir.keys[k].is_expr != 0u) need_cell = true;
        if (ir.keys[k].dtype == TENZZA_DTYPE_F32) { need_order_f32 = true; need_float_bits = true; }
        if (ir.keys[k].dtype == TENZZA_DTYPE_F64) { need_order_f64 = true; need_float_bits = true; }
    }
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a];
        if (ag.is_expr != 0u) need_cell = true;
        if (ag.has_agg_filter != 0u) need_bit_valid = true;
        if (ag.input_dtype == TENZZA_DTYPE_I128) need_wide = true;
        if (ag.agg_op == TENZZA_AGG_OP_MIN || ag.agg_op == TENZZA_AGG_OP_MAX) {
            if (ag.input_dtype == TENZZA_DTYPE_I128) {
                if (is_b) need_atomic_mm128 = true;
            } else {
                need_order_key = true;
                if (ag.input_dtype == TENZZA_DTYPE_F32) { need_order_f32 = true; need_float_bits = true; }
                else if (ag.input_dtype == TENZZA_DTYPE_F64) { need_order_f64 = true; need_float_bits = true; }
                else if (is_a0) need_limits = true;
                if (is_b) need_atomic_mm = true;
            }
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg == 0u)) {
            need_float_bits = true;
            if (is_b) need_atomic_f64 = true;
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
            if (is_b) need_atomic_i192 = true;
        }
    }

    source_out.reserve(kbody.size() + 8192u);
    source_out += detail::kDevTypesBase;
    if (need_wide) source_out += detail::kDevWideBase;
    if (is_a0) source_out += detail::kDevA0Struct;
    if (is_b) source_out += detail::kDevBStructs;
    if (need_cell) source_out += detail::kDevCellBase;
    if (need_float_bits) source_out += detail::kDevFloatBits;
    if (flags.compare) source_out += detail::kDevCompare;
    if (flags.canonical) source_out += detail::kDevCanonical;
    if (need_limits) source_out += detail::kDevLimits;
    if (flags.magnitude || flags.logical_casts || flags.decimal || flags.calendar) source_out += detail::kDevMagnitude;
    if (flags.logical_casts || flags.rounding || flags.decimal) source_out += detail::kDevPower10;
    if (need_narrow_read) source_out += detail::kDevNarrowRead;
    if (need_bit_valid) source_out += detail::kDevBitValid;
    if (need_byte_valid) source_out += detail::kDevByteValid;
    if (need_order_f32) source_out += detail::kDevOrderKeyF32;
    if (need_order_f64) source_out += detail::kDevOrderKeyF64;
    if (need_order_key) {
        source_out += "template<class T> __device__ __forceinline__ Word encodeOrder64(T v, int dt) {\n";
        if (need_order_f32) source_out += "    if (dt == 8) return Word(floatOrderKey(float(v)));\n";
        if (need_order_f64) source_out += "    if (dt == 9) return doubleOrderKey(double(v));\n";
        source_out += "    if (dt == 10) return (v != 0) ? 1ULL : 0ULL;\n"
                      "    if (dt == 0) return Word(Byte(int8_t(v)) ^ 0x80u);\n"
                      "    if (dt == 1) return Word(uint16_t(int16_t(v)) ^ 0x8000u);\n"
                      "    if (dt == 2) return Word(uint32_t(int32_t(v)) ^ 0x80000000u);\n"
                      "    if (dt == 3) return Word(Int(v)) ^ 0x8000000000000000ULL;\n"
                      "    return Word(v);\n}\n";
        source_out += "template<class T> __device__ __forceinline__ Word encodeMinMaxOrder64(T v, int dt) {\n";
        if (need_order_f32) source_out += "    if (dt == 8) return Word(floatMinMaxOrderKey(float(v)));\n";
        if (need_order_f64) source_out += "    if (dt == 9) return doubleMinMaxOrderKey(double(v));\n";
        source_out += "    return encodeOrder64(v, dt);\n}\n";
    }
    const bool use_1024 = (ir.num_dfor_slots == 0u);
    source_out += string("__device__ __forceinline__ void computeBlockChunk(Word n, Word& beg, Word& end) {\n"
                         "    const Word tiles = (n + ") + (use_1024 ? "1023ULL) >> 10u" : "255ULL) >> 8u") +
                  ", per = (tiles + gridDim.x - 1ULL) / gridDim.x;\n"
                  "    beg = (Word(blockIdx.x) * per) << " + (use_1024 ? "10u" : "8u") + "; if (beg > n) beg = n;\n"
                  "    end = beg + (per << " + (use_1024 ? "10u" : "8u") + "); if (end > n) end = n;\n}\n";

    if (need_hash) source_out += detail::kDevHash;
    if (sip_active) source_out += detail::kDevSipBloom;
    if (ir.use_lane_refill != 0u) source_out += JitLaneRefillDeviceSource();
    if (is_b) {
        source_out += detail::kDevAtomicAddU64;
        source_out += detail::kDevAtomicCasOr;
        if (need_atomic_mm) source_out += detail::kDevAtomicMinMax;
        if (need_atomic_mm128) source_out += detail::kDevAtomicMinMaxI128;
        if (need_atomic_f64) source_out += detail::kDevAtomicF64;
        if (need_atomic_i192) source_out += detail::kDevAtomicI192;
    } else if (is_f0) {
        source_out += detail::kDevAtomicAddU64;
    }
    if (flags.int_arith) source_out += detail::kDevIntArith;
    if (flags.casts) source_out += detail::kDevCasts;
    if (flags.logical_casts) source_out += detail::kDevLogicalCasts;
    if (flags.rounding) source_out += detail::kDevRounding;
    if (flags.decimal) source_out += detail::kDevDecimal;
    if (flags.calendar) source_out += detail::kDevCalendar;
    if (ir.num_comp_cols > 0u) EmitCompCacheSupport(source_out, ccfg);
    source_out += kbody;
    source_out += "} // namespace stage\n";
    return true;
}

std::shared_ptr<CompiledJitModule> AcquireFusedAggModule(const FusedAggStructuralIR &ir,
                                                         int device, const string &arch,
                                                         bool block) {
    try {
        return RtcAvailable() ? GlobalFusedAggCache().Acquire(ir, device, arch, block) : nullptr;
    } catch (...) {
        return nullptr;
    }
}

std::shared_ptr<CompiledJitModule> AcquireFusedAggModuleSync(const FusedAggStructuralIR &ir, int device, const string &arch) {
    return AcquireFusedAggModule(ir, device, arch, true);
}

void ClearFusedAggJitCache() {
    try {
        if (g_fused_cache_started.load(std::memory_order_acquire) && RtcAvailable()) {
            GlobalFusedAggCache().Clear();
        }
    } catch (...) {
        return;
    }
}

} // namespace tenzza::jit
