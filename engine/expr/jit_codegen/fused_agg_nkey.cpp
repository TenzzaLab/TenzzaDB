// SPDX-License-Identifier: Apache-2.0
// Universal N-Key (1..8 keys) bit-width planner, JIT pack/HT emitter, and Lane-Refill selector.

#include "fused_agg_nkey.hpp"

#include "expr/expr_bytecode_vm.hpp"

#include <algorithm>
#include <limits>
#include <string>

namespace tenzza::jit {
namespace {

using std::string;
using std::to_string;

uint8_t BitsNeededForSpan(uint64_t max_offset) {
    if (max_offset == 0ULL) return 1u;
    uint8_t bits = 0u;
    uint64_t v = max_offset;
    while (v != 0ULL) {
        ++bits;
        v >>= 1u;
    }
    return bits;
}

uint8_t NativeKeyDTypeBits(uint8_t dt, uint8_t is_dict_code) {
    if (is_dict_code != 0u) return 32u;
    switch (dt) {
    case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:   return 8u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:  return 16u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:  return 32u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:  return 64u;
    default:                return 0u;
    }
}

bool ExprHasHeavyOp(const FusedExprIR &expr) {
    if (!expr.active) return false;
    for (const auto &ins : expr.instructions) {
        switch (ins.opcode) {
        case TENZZA_EOP_CASE_WHEN:
        case TENZZA_EOP_DIVIDE:
        case TENZZA_EOP_INT_DIV:
        case TENZZA_EOP_MOD:
        case TENZZA_EOP_DECIMAL_DIV:
        case TENZZA_EOP_DECIMAL128_DIV:
        case TENZZA_EOP_DECIMAL128_MUL:
        case TENZZA_EOP_POW:
        case TENZZA_EOP_LN:
        case TENZZA_EOP_LOG10:
        case TENZZA_EOP_EXP:
        case TENZZA_EOP_SQRT:
            return true;
        default:
            break;
        }
    }
    return false;
}

} // namespace

bool PlanFusedKeyPacking(FusedAggStructuralIR &ir,
                         const std::vector<FusedColBounds> &bounds,
                         FusedAggLiteralPack &literals,
                         uint64_t key_bias_u64_out[kFusedMaxGroupedKeys]) {
    ir.key_pack = FusedKeyPackPlan{};
    for (uint32_t k = 0u; k < kFusedMaxGroupedKeys; ++k) key_bias_u64_out[k] = 0ULL;
    if (ir.num_keys == 0u || ir.num_keys > kFusedMaxGroupedKeys) return false;

    uint8_t any_null = 0u;
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        if (ir.keys[k].nullable != 0u) any_null = 1u;
    }
    ir.key_pack.key_has_nulls = any_null;
    ir.key_has_nulls = any_null;

    // Fast path: single scalar or dict-code key -> direct 64-bit HT (uses ht_cap+1 null slot).
    if (ir.num_keys == 1u) {
        const uint8_t native_b = NativeKeyDTypeBits(ir.keys[0].dtype, ir.keys[0].is_dict_code);
        if (native_b == 0u) return false;
        ir.key_is_128 = 0u;
        ir.key_pack.key_is_128 = 0u;
        ir.key_pack.single_direct = 1u;
        ir.key_pack.total_bits = 64u;
        auto &f = ir.key_pack.fields[0];
        f.val_bits = 64u;
        f.bit_offset = 0u;
        f.is_dict_code = ir.keys[0].is_dict_code;
        return true;
    }

    // Multi-key (2..8 keys): determine tightest provably exact bit-width per key.
    uint8_t vbits[kFusedMaxGroupedKeys]{};
    uint8_t has_bias[kFusedMaxGroupedKeys]{};
    uint64_t bias_val[kFusedMaxGroupedKeys]{};
    uint32_t sum_val_bits = 0u;
    uint32_t sum_with_null = 0u;

    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        const auto &ki = ir.keys[k];
        uint8_t nb = NativeKeyDTypeBits(ki.dtype, ki.is_dict_code);
        if (nb == 0u) return false;

        uint8_t chosen_bits = nb;
        bool use_bias = false;
        uint64_t b_u64 = 0ULL;

        if (ki.is_expr == 0u && ki.unified_col_idx < ir.cols.size()) {
            const auto &cd = ir.cols[ki.unified_col_idx];
            const auto &bnd = bounds[ki.unified_col_idx];
            if (ki.is_dict_code != 0u) {
                if (bnd.is_dict_card && bnd.dict_max_code < 0xFFFFFFFFu) {
                    const uint8_t tb = BitsNeededForSpan(static_cast<uint64_t>(bnd.dict_max_code));
                    if (tb < chosen_bits) chosen_bits = tb;
                }
            } else if (expr::IsSignedIntDType(ki.dtype)) {
                if (bnd.has_bounds && bnd.min_val <= bnd.max_val &&
                    bnd.min_val > std::numeric_limits<int64_t>::min()) {
                    const uint64_t span =
                        static_cast<uint64_t>(bnd.max_val) - static_cast<uint64_t>(bnd.min_val);
                    const uint8_t tb = BitsNeededForSpan(span);
                    if (tb < chosen_bits) {
                        chosen_bits = tb;
                        use_bias = true;
                        b_u64 = static_cast<uint64_t>(bnd.min_val);
                    }
                } else if (ki.dtype == TENZZA_DTYPE_I64 &&
                           (cd.fixed_width == 1u || cd.fixed_width == 2u || cd.fixed_width == 4u)) {
                    chosen_bits = static_cast<uint8_t>(cd.fixed_width * 8u);
                    use_bias = true;
                    b_u64 = static_cast<uint64_t>(-(1LL << (chosen_bits - 1u)));
                }
            } else if (expr::IsUnsignedIntDType(ki.dtype)) {
                if (bnd.has_bounds && bnd.min_val >= 0LL && bnd.max_val >= bnd.min_val &&
                    ki.dtype != TENZZA_DTYPE_U64) {
                    const uint64_t span =
                        static_cast<uint64_t>(bnd.max_val) - static_cast<uint64_t>(bnd.min_val);
                    const uint8_t tb = BitsNeededForSpan(span);
                    if (tb < chosen_bits) {
                        chosen_bits = tb;
                        use_bias = true;
                        b_u64 = static_cast<uint64_t>(bnd.min_val);
                    }
                }
            }
        }

        vbits[k] = chosen_bits;
        has_bias[k] = use_bias ? 1u : 0u;
        bias_val[k] = b_u64;
        sum_val_bits += chosen_bits;
        sum_with_null += chosen_bits + (ki.nullable != 0u ? 1u : 0u);
    }

    if (sum_val_bits > 128u) return false;

    auto register_bias = [&](uint32_t k) -> bool {
        if (has_bias[k] == 0u) return true;
        if (literals.words.size() >= 65534u) return false;
        ir.key_pack.fields[k].has_bias = 1u;
        ir.key_pack.fields[k].bias_const_slot = static_cast<uint16_t>(literals.words.size());
        literals.words.push_back(bias_val[k]);
        key_bias_u64_out[k] = bias_val[k];
        return true;
    };

    // Pack into single uint64_t when total value + validity bits <= 64.
    if (sum_with_null <= 64u) {
        ir.key_is_128 = 0u;
        ir.key_pack.key_is_128 = 0u;
        ir.key_pack.single_direct = 0u;
        ir.key_pack.total_bits = static_cast<uint8_t>(sum_with_null);
        uint8_t bit = 0u;
        for (uint32_t k = 0u; k < ir.num_keys; ++k) {
            auto &f = ir.key_pack.fields[k];
            f.val_bits = vbits[k];
            f.bit_offset = bit;
            f.is_dict_code = ir.keys[k].is_dict_code;
            bit = static_cast<uint8_t>(bit + vbits[k]);
            if (ir.keys[k].nullable != 0u) {
                f.has_null_bit = 1u;
                f.null_bit_pos = bit;
                ++bit;
            }
            if (!register_bias(k)) return false;
        }
        return true;
    }

    // Pack into 128-bit (k0, k1) with 8-bit nmask stored in d_ent[40:33].
    // Try First-Fit Decreasing into the two 64-bit words first (zero cross-word straddling),
    // falling back to sequential 128-bit packing if needed (always succeeds when sum_val_bits<=128).
    ir.key_is_128 = 1u;
    ir.key_pack.key_is_128 = 1u;
    ir.key_pack.single_direct = 0u;
    ir.key_pack.total_bits = static_cast<uint8_t>(sum_val_bits);

    uint32_t order[kFusedMaxGroupedKeys];
    for (uint32_t k = 0u; k < ir.num_keys; ++k) order[k] = k;
    std::stable_sort(order, order + ir.num_keys,
                     [&](uint32_t a, uint32_t b) { return vbits[a] > vbits[b]; });

    uint32_t used[2] = {0u, 0u};
    uint8_t placed_off[kFusedMaxGroupedKeys]{};
    bool ffd_ok = true;
    for (uint32_t idx = 0u; idx < ir.num_keys; ++idx) {
        const uint32_t k = order[idx];
        const uint32_t sz = vbits[k];
        if (used[0] + sz <= 64u) {
            placed_off[k] = static_cast<uint8_t>(used[0]);
            used[0] += sz;
        } else if (used[1] + sz <= 64u) {
            placed_off[k] = static_cast<uint8_t>(64u + used[1]);
            used[1] += sz;
        } else {
            ffd_ok = false;
            break;
        }
    }

    if (!ffd_ok) {
        uint8_t bit = 0u;
        for (uint32_t k = 0u; k < ir.num_keys; ++k) {
            placed_off[k] = bit;
            bit = static_cast<uint8_t>(bit + vbits[k]);
        }
    }

    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        auto &f = ir.key_pack.fields[k];
        f.val_bits = vbits[k];
        f.bit_offset = placed_off[k];
        f.has_null_bit = 0u; // Null mask is stored in d_ent[40:33] for 128-bit keys.
        f.is_dict_code = ir.keys[k].is_dict_code;
        if (!register_bias(k)) return false;
    }
    return true;
}

bool ShouldEnableLaneRefill(const FusedAggStructuralIR &ir) {
    if (ir.mode == FusedAggMode::BitmaskFilterF0) return false;
    if (ir.num_dfor_slots > 0u) return false;
    const bool has_filter =
        (ir.has_filter_prog != 0u) || (ir.has_global_filter_bits != 0u) || (ir.has_sip_bloom != 0u);
    if (!has_filter) return false;

    if (ir.num_aggs >= 3u) return true;
    if (ir.mode == FusedAggMode::GroupedB3Coalesced) return true;
    if (ir.num_keys > 0u && ir.key_is_128 != 0u) return true;
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        if (ir.keys[k].is_expr != 0u && ExprHasHeavyOp(ir.keys[k].expr)) return true;
    }
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        if (ir.aggs[a].is_expr != 0u && ExprHasHeavyOp(ir.aggs[a].expr)) return true;
        if (ir.aggs[a].input_dtype == TENZZA_DTYPE_I128) return true;
    }
    return false;
}

namespace detail {

void EmitFusedNKeyPack(const FusedAggStructuralIR &ir,
                       const string kv[kFusedMaxGroupedKeys],
                       const string kok[kFusedMaxGroupedKeys],
                       const string &indent,
                       string &body) {
    const auto &kp = ir.key_pack;
    auto field_raw_expr = [&](uint32_t k) -> string {
        const auto &ki = ir.keys[k];
        const auto &f = kp.fields[k];
        string raw;
        if (f.is_dict_code != 0u) {
            raw = "Word(" + kv[k] + ")";
        } else if (f.has_bias != 0u) {
            const bool is_sgn = expr::IsSignedIntDType(ki.dtype);
            const string cast_v = is_sgn ? ("Word(Int(" + kv[k] + "))") : ("Word(" + kv[k] + ")");
            raw = "(" + cast_v + " - d_consts[" + to_string(f.bias_const_slot) + "])";
        } else {
            raw = "encodeOrder64(" + kv[k] + "," + to_string(ki.dtype) + ")";
        }
        if (f.val_bits < 64u) {
            const uint64_t mask = (1ULL << f.val_bits) - 1ULL;
            raw = "(" + raw + " & " + to_string(mask) + "ULL)";
        }
        return raw;
    };

    if (kp.key_is_128 == 0u) {
        if (kp.single_direct != 0u) {
            const auto &f0 = kp.fields[0];
            const string val_e = (f0.is_dict_code != 0u)
                                     ? ("Word(" + kv[0] + ")")
                                     : ("encodeOrder64(" + kv[0] + "," + to_string(ir.keys[0].dtype) + ")");
            if (ir.keys[0].nullable != 0u) {
                body += indent + "const bool key_null = !" + kok[0] + "; const Word key64 = key_null ? 0ULL : " + val_e + ";\n";
            } else {
                body += indent + "const bool key_null = false; const Word key64 = " + val_e + ";\n";
            }
            return;
        }
        body += indent + "const bool key_null = false; Word key64 = 0ULL;\n";
        for (uint32_t k = 0u; k < ir.num_keys; ++k) {
            const auto &f = kp.fields[k];
            const string fv = field_raw_expr(k);
            const string shifted = (f.bit_offset == 0u) ? fv : ("(" + fv + " << " + to_string(f.bit_offset) + "u)");
            if (f.has_null_bit != 0u) {
                body += indent + "if (" + kok[k] + ") key64 |= " + shifted + " | (1ULL << " +
                        to_string(f.null_bit_pos) + "u);\n";
            } else {
                body += indent + "key64 |= " + shifted + ";\n";
            }
        }
        return;
    }

    body += indent + "uint32_t nmask = 0u; Word k0_enc = 0ULL, k1_enc = 0ULL;\n";
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        const auto &f = kp.fields[k];
        const string fv = field_raw_expr(k);
        auto emit_place = [&](const string &ind) {
            const uint32_t off = f.bit_offset;
            const uint32_t bits = f.val_bits;
            if (off + bits <= 64u) {
                body += ind + "k0_enc |= " + (off == 0u ? fv : ("(" + fv + " << " + to_string(off) + "u)")) + ";\n";
            } else if (off >= 64u) {
                const uint32_t sh = off - 64u;
                body += ind + "k1_enc |= " + (sh == 0u ? fv : ("(" + fv + " << " + to_string(sh) + "u)")) + ";\n";
            } else {
                body += ind + "{ const Word fv = " + fv + "; k0_enc |= (fv << " + to_string(off) +
                        "u); k1_enc |= (fv >> " + to_string(64u - off) + "u); }\n";
            }
        };
        if (ir.keys[k].nullable != 0u) {
            body += indent + "if (" + kok[k] + ") {\n";
            emit_place(indent + "    ");
            body += indent + "} else { nmask |= " + to_string(1u << k) + "u; }\n";
        } else {
            emit_place(indent);
        }
    }
}

void EmitGlobalHtProbeHelpers(bool key_is_128, bool noinline_probe, string &src) {
    const string q = noinline_probe ? "__noinline__" : "__forceinline__";
    if (!key_is_128) {
        src += "\n__device__ " + q + " uint32_t probeGlobal64(Word* d_keys, uint32_t* d_rep, Word ht_cap, Word key, bool is_null, uint32_t rrow, uint32_t* d_grow) {";
        src += R"rtc(
    if (is_null) { const uint32_t ns = uint32_t(ht_cap + 1ULL); if (*reinterpret_cast<const volatile uint32_t*>(&d_rep[ns]) == 0xFFFFFFFFu) atomicCAS(&d_rep[ns], 0xFFFFFFFFu, rrow); return ns; }
    if (key == ~0ULL) { const uint32_t ss = uint32_t(ht_cap); if (*reinterpret_cast<const volatile uint32_t*>(&d_rep[ss]) == 0xFFFFFFFFu) atomicCAS(&d_rep[ss], 0xFFFFFFFFu, rrow); return ss; }
    const Word mask = ht_cap - 1ULL, max_p = ht_cap < 256ULL ? ht_cap : 256ULL;
    Word sl = splitMix64(key) & mask;
    for (Word st = 0ULL; st < max_p; ++st) {
        const Word cur = *reinterpret_cast<const volatile Word*>(&d_keys[sl]);
        if (cur == key) return uint32_t(sl);
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&d_keys[sl], ~0ULL, key);
            if (prev == ~0ULL) { d_rep[sl] = rrow; return uint32_t(sl); }
            if (prev == key) return uint32_t(sl);
        }
        sl = (sl + 1ULL) & mask;
    }
    atomicOr(d_grow, 1u); return 0xFFFFFFFFu;
}
)rtc";
    } else {
        // 128-bit entry layout (64 bits): bit[63]=0 (guarantees != ~0ULL), bits[62:41]=22b hash tag,
        // bits[40:33]=8b key null mask (up to 8 keys), bit[32]=published, bits[31:0]=rep row_id.
        src += R"rtc(
__device__ __forceinline__ Word hashKey128(Word k0, Word k1, uint32_t nm) {
    Word h = combineHash64(combineHash64(0x243F6A8885A308D3ULL ^ Word(nm), splitMix64(k0)), splitMix64(k1));
    return h ? h : 1ULL;
}
)rtc";
        src += "__device__ " + string(noinline_probe ? "__noinline__ " : "") +
               "uint32_t probeGlobal128(Word* d_ent, Word* d_k0, Word* d_k1, Word ht_cap, Word k0, Word k1, uint32_t nm, uint32_t rrow, uint32_t* d_grow) {\n";
        src += R"rtc(
    const Word h = hashKey128(k0, k1, nm), tag_nm = (((h >> 42u) & 0x3FFFFFULL) << 8u) | Word(nm & 0xFFu), des_pend = (tag_nm << 33u) | Word(rrow);
    const Word mask = ht_cap - 1ULL, max_p = ht_cap < 256ULL ? ht_cap : 256ULL;
    Word sl = h & mask; uint32_t matched = 0xFFFFFFFFu, retries = 0u; bool done = false;
    for (Word st = 0ULL; st < max_p && !done; ) {
        Word cur = *reinterpret_cast<const volatile Word*>(&d_ent[sl]);
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&d_ent[sl], ~0ULL, des_pend);
            if (prev == ~0ULL) { d_k0[sl] = k0; d_k1[sl] = k1; __threadfence(); atomicOrU64(&d_ent[sl], 1ULL << 32u); matched = uint32_t(sl); done = true; }
            else cur = prev;
        }
        if (!done) {
            if ((cur >> 33u) == tag_nm && ((cur & (1ULL << 32u)) == 0ULL)) cur = atomicAddU64(&d_ent[sl], 0ULL);
            if ((cur & (1ULL << 32u)) != 0ULL) {
                if ((cur >> 33u) == tag_nm) {
                    __threadfence();
                    if (*reinterpret_cast<const volatile Word*>(&d_k0[sl]) == k0 && *reinterpret_cast<const volatile Word*>(&d_k1[sl]) == k1) { matched = uint32_t(sl); done = true; }
                }
                if (!done) { sl = (sl + 1ULL) & mask; ++st; retries = 0u; }
            } else if ((cur >> 33u) != tag_nm) { sl = (sl + 1ULL) & mask; ++st; retries = 0u; }
            else if (++retries > 65536u) { atomicOr(d_grow, 1u); return 0xFFFFFFFFu; }
        }
    }
    if (!done) atomicOr(d_grow, 1u);
    return matched;
}
)rtc";
    }
}

void EmitSmemHtHelpers(const FusedAggStructuralIR &ir, string &src) {
    if (ir.smem_cap == 0u) return;
    // Strictly cap probe length at 8 when acting as a hot-key cache (est_ndv > smem_cap/2)
    // so cold tail keys miss SMEM in <= 8 probes and spill cleanly to global HT.
    const uint32_t max_probe =
        (ir.smem_bounded_probe != 0u)
            ? std::min<uint32_t>(ir.smem_cap, 8u)
            : ((ir.mode == FusedAggMode::GroupedB2SmemBlock && ir.smem_cap >= 128u)
                   ? 16u
                   : std::min<uint32_t>(ir.smem_cap, 8u));
    const string mp = to_string(max_probe) + "u";
    if (ir.key_is_128 == 0u) {
        src += R"rtc(
__device__ __forceinline__ uint32_t lookupSmem64(Word* rk, uint32_t* rr, uint32_t scap, Word key, bool is_null, uint32_t row) {
    if (is_null) { const uint32_t ls = scap + 1u; if (*reinterpret_cast<const volatile uint32_t*>(&rr[ls]) == 0xFFFFFFFFu) atomicCAS(&rr[ls], 0xFFFFFFFFu, row); return ls; }
    if (key == ~0ULL) { const uint32_t ls = scap; if (*reinterpret_cast<const volatile uint32_t*>(&rr[ls]) == 0xFFFFFFFFu) atomicCAS(&rr[ls], 0xFFFFFFFFu, row); return ls; }
    const uint32_t mask = scap - 1u; uint32_t s = uint32_t(splitMix64(key)) & mask;
    #pragma unroll 1
    for (uint32_t st = 0u; st < )rtc" + mp + R"rtc(; ++st) {
        const Word cur = *reinterpret_cast<const volatile Word*>(&rk[s]);
        if (cur == key) return s;
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&rk[s], ~0ULL, key);
            if (prev == ~0ULL) { rr[s] = row; return s; }
            if (prev == key) return s;
        }
        s = (s + 1u) & mask;
    }
    return 0xFFFFFFFFu;
}
)rtc";
    } else {
        src += R"rtc(
__device__ __forceinline__ uint32_t lookupSmem128(Word* re, Word* rk0, Word* rk1, uint32_t scap, Word k0, Word k1, uint32_t nm, uint32_t row) {
    const Word h = hashKey128(k0, k1, nm), tag_nm = (((h >> 42u) & 0x3FFFFFULL) << 8u) | Word(nm & 0xFFu), des_pend = (tag_nm << 33u) | Word(row);
    const uint32_t mask = scap - 1u; uint32_t s = uint32_t(h) & mask;
    #pragma unroll 1
    for (uint32_t st = 0u; st < )rtc" + mp + R"rtc(; ++st) {
        Word cur = *reinterpret_cast<const volatile Word*>(&re[s]); bool claimed = false;
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&re[s], ~0ULL, des_pend);
            if (prev == ~0ULL) { rk0[s] = k0; rk1[s] = k1; __threadfence_block(); atomicOrU64(&re[s], 1ULL << 32u); claimed = true; }
            else cur = prev;
        }
        if (claimed) return s;
        if ((cur >> 33u) == tag_nm) {
            if ((cur & (1ULL << 32u)) == 0ULL) cur = *reinterpret_cast<const volatile Word*>(&re[s]);
            if ((cur & (1ULL << 32u)) != 0ULL) {
                __threadfence_block();
                if (*reinterpret_cast<const volatile Word*>(&rk0[s]) == k0 && *reinterpret_cast<const volatile Word*>(&rk1[s]) == k1) return s;
            } else return 0xFFFFFFFFu;
        }
        s = (s + 1u) & mask;
    }
    return 0xFFFFFFFFu;
}
)rtc";
    }
}

void EmitSipBloomCheck(const FusedAggStructuralIR &ir, const string &indent,
                       const string &reject_stmt, string &body) {
    if (ir.has_sip_bloom == 0u || ir.sip_unified_col_idx >= ir.cols.size()) return;
    const uint32_t sc = ir.sip_unified_col_idx;
    const auto &cd = ir.cols[sc];
    // Never accept DictCodeU32 / VARCHAR or non-scalar dtypes for SIP Bloom.
    if (!IsSipBloomColEligible(cd)) return;
    const string id = to_string(sc);
    string kh_expr;
    switch (cd.dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        kh_expr = "splitMix64(Word(Int(c" + id + "_v)))";
        break;
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
        kh_expr = "splitMix64(Word(c" + id + "_v))";
        break;
    case TENZZA_DTYPE_BOOL:
        kh_expr = "splitMix64((c" + id + "_v != 0) ? 1ULL : 0ULL)";
        break;
    case TENZZA_DTYPE_F32:
        kh_expr = "splitMix64(Word(floatOrderKey(c" + id + "_v)))";
        break;
    case TENZZA_DTYPE_F64:
        kh_expr = "splitMix64(doubleOrderKey(c" + id + "_v))";
        break;
    case TENZZA_DTYPE_I128:
        kh_expr = "combineHash64(splitMix64(Word(Bits(c" + id + "_v))), splitMix64(Word(Bits(c" + id + "_v) >> 64u)))";
        break;
    default:
        return; // Fail open on non-scalar dtypes
    }
    body += indent + "if (!c" + id + "_ok) " + reject_stmt + "\n";
    if (expr::IsSignedIntDType(cd.dtype)) {
        body += indent + "if (d_cols->sip_has_zonemap != 0u && (Int(c" + id +
                "_v) < d_cols->sip_min_i64 || Int(c" + id + "_v) > d_cols->sip_max_i64)) " +
                reject_stmt + "\n";
    }
    body += indent + "if (!sipBloomTest(d_cols->d_sip_bloom_words, d_cols->sip_bloom_num_blocks, " +
            kh_expr + ")) " + reject_stmt + "\n";
}

} // namespace detail
} // namespace tenzza::jit
