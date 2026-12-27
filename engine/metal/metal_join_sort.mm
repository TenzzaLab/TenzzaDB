#include "metal_context.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_join_api.h"
namespace m8 {
int tryFastDirectJoin(const TenzzaColumnView *cols, uint32_t stride, uint32_t builds, uint32_t probes,
                      uint32_t kind, uint32_t nullSafe, uint32_t defaultVariant,
                      const void *probeMaskPtr, const TenzzaJoinPlanDesc *plan,
                      TenzzaJoinResultDesc *out);
int tryDirectBloomBuild(const TenzzaTableDesc &table, const TenzzaJoinKeySpec *spec,
                        uint32_t count, TenzzaJoinBloomFilterHandle &out);
int tryDirectBloomProbeMask(const TenzzaJoinBloomFilterHandle &handle, const TenzzaTableDesc &table,
                            const TenzzaJoinKeySpec *spec, uint32_t count,
                            const uint64_t *filter, uint64_t *mask, uint64_t *total);
int evalZeroMatJoinAgg(const TenzzaTableDesc *builds, uint32_t numStages,
                       const TenzzaTableDesc *probe, const TenzzaJoinPlanDesc *stagePlans,
                       TenzzaJoinResultDesc *joinOut, const TenzzaAggPlanDesc *aggPlan,
                       TenzzaAggResultDesc *aggOut);
int32_t evalJoinWithResidual(const TenzzaTableDesc *build, const TenzzaTableDesc *probe,
                             const TenzzaJoinPlanDesc *plan, TenzzaJoinResultDesc *out, int32_t dev);
int32_t tryFastEquiPlusNonEquiResidualJoin(const TenzzaTableDesc *build,
                                           const TenzzaTableDesc *probe,
                                           const TenzzaJoinPlanDesc *plan,
                                           TenzzaJoinResultDesc *out, int32_t dev);
}
#include "tenzza_primitives_api.h"
#include "tenzza_sort_api.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <string_view>
#include <deque>
#include <vector>

namespace {
using Col = TenzzaColumnView;
using Table = TenzzaTableDesc;
using Plan = TenzzaJoinPlanDesc;
using Result = TenzzaJoinResultDesc;
using Word = uint32_t;
using Wide = uint64_t;
using m8::dispatch;

struct Buf {
    void *ptr = nullptr;
    Buf() = default;
    Buf(const Buf &) = delete;
    Buf &operator=(const Buf &) = delete;
    ~Buf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(Wide bytes) { return !bytes || !tenzza_device_alloc(bytes, &ptr, 0); }
    Word *words() const { return static_cast<Word *>(ptr); }
    Wide *wide() const { return static_cast<Wide *>(ptr); }
};

struct Pack { Wide base; Word stride, slot, type, lengths, offset, dict; };
struct Order { Word count, stride, slot, flags, width, part; };
struct Params { Word builds, probes, stride, kind, variant, equal, emit, nullSafe, op[16], radixBits, bucketMask; };
static_assert(sizeof(Pack) == 32 && sizeof(Order) == 24 && sizeof(Params) == 104);

Col wideCol(void *data, Wide rows) {
    Col col{};
    col.dtype = TENZZA_DTYPE_U64;
    col.d_data = data;
    col.row_count = rows;
    return col;
}

bool scan(void *counts, void *offsets, Wide rows) {
    auto src = wideCol(counts, rows), dst = wideCol(offsets, rows);
    return !tenzza_prim_prefix_sum(&src, nullptr, 1, &dst, 0);
}

struct Keys {
    Col cols[32]{};
    std::shared_ptr<const void> pins[32];
    std::deque<Buf> matBufs;
    Buf values[32], validity[32], packed, chars;
    Wide bytes = 0;
    Word stride;
    explicit Keys(Word count) : stride(count) {}

    int add(Word slot, const Table &table, Word index, const TenzzaExprProgramDesc *expr,
            bool nonBinary, bool dictCodes = false) {
        auto &col = cols[slot];
        if (expr) {
            if (expr->output_dtype >= TENZZA_DTYPE_LIST || expr->output_dtype == TENZZA_DTYPE_VARCHAR) return -2;
            if (!values[slot].alloc(table.row_count * 16) ||
                !validity[slot].alloc((table.row_count + 63) / 64 * 8)) return -4;
            col.dtype = expr->output_dtype;
            col.row_count = table.row_count;
            col.d_data = values[slot].ptr;
            col.d_valid_bits = validity[slot].wide();
            if (table.row_count && tenzza_expr_eval_vm(expr, table.cols, table.num_cols, nullptr, 0, &col, 0)) return -2;
        } else {
            if (!table.cols || index >= table.num_cols) return -1;
            col = table.cols[index];
            if (col.d_indexed_row_ids) {
                Wide n = col.row_count;
                Col flatCol{};
                flatCol.dtype = col.dtype;
                flatCol.storage_kind = TENZZA_STORAGE_FLAT;
                flatCol.row_count = n;
                const int32_t *gatherIds = nullptr;
                uint8_t gatherAllowNull = 0;
                Col gatherSrc = col;
                if (col.storage_kind == TENZZA_STORAGE_FLAT) {
                    gatherIds = col.d_indexed_row_ids;
                    gatherAllowNull = col.indexed_allow_null_sentinel;
                    gatherSrc.d_indexed_row_ids = nullptr;
                }
                if (col.dtype == TENZZA_DTYPE_VARCHAR) {
                    matBufs.emplace_back(); auto &bOffs = matBufs.back();
                    matBufs.emplace_back(); auto &bLens = matBufs.back();
                    matBufs.emplace_back(); auto &bValid = matBufs.back();
                    if (!bOffs.alloc((n + 1) * 4ull) || !bLens.alloc(std::max<Wide>(1, n) * 4ull) ||
                        !bValid.alloc(((n + 63) / 64) * 8ull)) return -4;
                    flatCol.d_offs = static_cast<Word *>(bOffs.ptr);
                    flatCol.d_lens = static_cast<Word *>(bLens.ptr);
                    flatCol.d_valid_bits = static_cast<Wide *>(bValid.ptr);
                    if (tenzza_prim_gather(&gatherSrc, gatherIds, n, gatherAllowNull, &flatCol, 0)) return -1;
                    if (flatCol.byte_count) {
                        matBufs.emplace_back(); auto &bData = matBufs.back();
                        if (!bData.alloc(flatCol.byte_count)) return -4;
                        flatCol.d_data = bData.ptr;
                        if (tenzza_prim_gather(&gatherSrc, gatherIds, n, gatherAllowNull, &flatCol, 0)) return -1;
                    }
                } else {
                    static constexpr Word kElemW[] = {1,2,4,8,1,2,4,8,4,8,1,0,16};
                    Word elemW = (col.dtype >= 0 && col.dtype <= TENZZA_DTYPE_I128) ? kElemW[col.dtype] : 0;
                    if (!elemW) return -2;
                    matBufs.emplace_back(); auto &bData = matBufs.back();
                    matBufs.emplace_back(); auto &bValid = matBufs.back();
                    if (!bData.alloc(std::max<Wide>(1, n) * elemW) ||
                        !bValid.alloc(((n + 63) / 64) * 8ull)) return -4;
                    flatCol.d_data = bData.ptr;
                    flatCol.d_valid_bits = static_cast<Wide *>(bValid.ptr);
                    if (tenzza_prim_gather(&gatherSrc, gatherIds, n, gatherAllowNull, &flatCol, 0)) return -1;
                }
                col = flatCol;
            } else if (col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
                pins[slot] = m8::pinFixed(col);
                if (!pins[slot]) return -1;
            } else if (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
                auto vc = m8::pinVarchar(col);
                if (!vc) return -1;
                m8::fillVarcharView(*vc, col);
                pins[slot] = std::move(vc);
            }
        }
        if (col.row_count < table.row_count) return -1;
        if (col.dtype < 0 || col.dtype > TENZZA_DTYPE_I128 || col.d_indexed_row_ids) return -2;
        if (col.dtype == TENZZA_DTYPE_VARCHAR && nonBinary) return -3;
        if (col.storage_kind != TENZZA_STORAGE_FLAT &&
            !(col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && col.dtype == TENZZA_DTYPE_VARCHAR && col.d_dict_codes)) return -2;
        if (dictCodes && col.storage_kind == TENZZA_STORAGE_FLAT) col.dtype = TENZZA_DTYPE_U32;
        if (table.row_count && col.dtype == TENZZA_DTYPE_VARCHAR) {
            if (!col.d_offs || (col.byte_count && !col.d_data) || col.byte_count > UINT32_MAX) return -1;
            bytes += col.byte_count;
        } else if (table.row_count && !col.d_data) return -1;
        return 0;
    }

    int encode(Word builds, Word probes, int failure) {
        if (!packed.alloc(24ull * stride * (Wide(builds) + probes)) || !chars.alloc(bytes)) return -4;
        Wide base = 0;
        for (Word idx = 0; idx < stride * (probes ? 2 : 1); ++idx) {
            Word rows = idx < stride ? builds : probes;
            if (!rows) continue;
            auto &col = cols[idx];
            Pack cfg{base, stride, idx % stride, Word(col.dtype), Word(col.d_lens != nullptr),
                     idx < stride ? 0u : builds, Word(col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT)};
            if (col.dtype == TENZZA_DTYPE_VARCHAR && col.byte_count) {
                if (!m8::flushIfPending(col.d_data)) return failure;
                std::memcpy(static_cast<char *>(chars.ptr) + base, col.d_data, col.byte_count);
                base += col.byte_count;
            }
            if (!dispatch("js_pack", rows, {col.d_data, col.d_offs, col.d_lens, col.d_valid_bits,
                          col.d_dict_codes, col.d_dict_valid_bits, packed.ptr}, &cfg, sizeof(cfg))) return failure;
        }
        return 0;
    }

    int sort(Buf &ids, Word count, Word slots, const TenzzaSortKeySpec *spec, int failure) {
        if (count < 2) return 0;
        if (count <= 2048u && slots <= 16u) {
            struct SmallCfg { Word count, stride, numKeys, pad; Word flags[16]; } sc{count, stride, slots, 0, {}};
            for (Word s = 0; s < slots; ++s) sc.flags[s] = spec ? spec[s].order_flags : 0u;
            return m8::dispatchGroups("js_sort_small", 1, 256, {packed.ptr, chars.ptr, ids.ptr},
                                      &sc, sizeof(sc)) ? 0 : failure;
        }
        Buf temp, digits, sorted;
        if (!temp.alloc(count * 4ull) || !digits.alloc(count * 8ull) || !sorted.alloc(count * 8ull)) return -4;
        m8::BatchScope batch;
        while (slots) {
            Word slot = --slots;
            const auto &col = cols[slot];
            Order cfg{count, stride, slot, spec ? spec[slot].order_flags : 0u, 1, 0};
            if (col.dtype == TENZZA_DTYPE_VARCHAR) {
                for (; cfg.width < count; cfg.width *= 2) {
                    if (!dispatch("js_merge", count, {packed.ptr, chars.ptr, ids.ptr, temp.ptr}, &cfg, sizeof(cfg))) return failure;
                    std::swap(ids.ptr, temp.ptr);
                }
            } else {
                const bool smallKey = (col.dtype != TENZZA_DTYPE_I64 && col.dtype != TENZZA_DTYPE_U64 &&
                                       col.dtype != TENZZA_DTYPE_F64 && col.dtype != TENZZA_DTYPE_I128);
                for (; cfg.part < 3; ++cfg.part) {
                    if (cfg.part == 1 && col.dtype != TENZZA_DTYPE_I128) continue;
                    if (cfg.part == 2 && !col.d_valid_bits) continue;
                    const bool useU32 = (cfg.part == 2) || (cfg.part == 0 && smallKey);
                    Col src = wideCol(digits.ptr, count), dst = wideCol(sorted.ptr, count);
                    if (useU32) src.dtype = dst.dtype = TENZZA_DTYPE_U32;
                    if (!dispatch(useU32 ? "js_digit_u32" : "js_digit", count,
                                  {packed.ptr, ids.ptr, digits.ptr}, &cfg, sizeof(cfg)) ||
                        tenzza_prim_radix_sort(&src, ids.words(), cfg.part == 2 ? 0 : cfg.flags & 1,
                                               &dst, temp.words(), 0)) return failure;
                    std::swap(ids.ptr, temp.ptr);
                }
            }
        }
        return 0;
    }
};

inline bool jsHostBit(const Wide *bits, Word row) {
    return !bits || (((bits[row >> 6u] >> (row & 63u)) & 1ull) != 0ull);
}

int runCrossProduct(Word builds, Word probes, const Plan *plan, Result *out) {
    const Word kind = Word(plan->join_kind);
    const bool left = kind == TENZZA_JOIN_LEFT || kind == TENZZA_JOIN_FULL;
    const bool right = kind == TENZZA_JOIN_RIGHT || kind == TENZZA_JOIN_FULL;
    const bool semi = kind == TENZZA_JOIN_SEMI;
    const bool anti = kind == TENZZA_JOIN_ANTI;
    const bool mark = kind == TENZZA_JOIN_MARK;
    const bool single = kind == TENZZA_JOIN_SINGLE;
    const bool maskOut = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    const bool filtered = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK) != 0u;
    const Wide *probeMask = filtered
        ? (mark ? reinterpret_cast<const Wide *>(out->d_probe_row_ids_out) : out->d_mark_valid_bits_out)
        : nullptr;
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    out->executed_variant = TENZZA_JOIN_VARIANT_J5_RANGE_NLJ;
    out->max_chain_len_observed = builds;
    out->bloom_pruned_rows = 0;
    if (mark) {
        out->out_match_count = probes;
        if (!probes) return 0;
        Wide words = (Wide(probes) + 63ull) / 64ull;
        if (out->d_mark_valid_bits_out) std::memset(out->d_mark_valid_bits_out, 0, size_t(words) * 8u);
        for (Word p = 0; p < probes; ++p) {
            bool act = jsHostBit(probeMask, p);
            out->d_mark_values_out[p] = (act && builds > 0u) ? 1u : 0u;
            if (act && out->d_mark_valid_bits_out) out->d_mark_valid_bits_out[p >> 6u] |= (1ull << (p & 63u));
        }
        return 0;
    }
    if (single && builds > 1u) {
        for (Word p = 0; p < probes; ++p) {
            if (jsHostBit(probeMask, p)) return TENZZA_JOIN_SINGLE_MULTI_MATCH;
        }
    }
    if (maskOut) {
        Wide matches = 0;
        if (out->d_mark_valid_bits_out && probes) {
            const bool keep = semi ? (builds > 0u) : (builds == 0u);
            for (Word p = 0; p < probes; ++p) {
                bool ok = jsHostBit(probeMask, p) && keep;
                if (ok) {
                    ++matches;
                    out->d_mark_valid_bits_out[p >> 6u] |= (1ull << (p & 63u));
                } else {
                    out->d_mark_valid_bits_out[p >> 6u] &= ~(1ull << (p & 63u));
                }
            }
        }
        out->out_match_count = matches;
        return 0;
    }
    Wide activeProbes = 0;
    if (filtered) {
        for (Word p = 0; p < probes; ++p) if (jsHostBit(probeMask, p)) ++activeProbes;
    } else {
        activeProbes = probes;
    }
    Wide total = 0;
    if (semi) total = builds > 0u ? activeProbes : 0ull;
    else if (anti) total = builds == 0u ? activeProbes : 0ull;
    else if (single) total = activeProbes;
    else {
        total = activeProbes * Wide(builds);
        if (left && builds == 0u) total += activeProbes;
        if (right && activeProbes == 0ull) total += Wide(builds);
    }
    out->out_match_count = total;
    if (!total) return 0;
    if (total > out->capacity_pairs || (plan->max_output_pairs && total > plan->max_output_pairs)) {
        return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    }
    if (!out->d_probe_row_ids_out || (!semi && !anti && !out->d_build_row_ids_out)) return -1;
    Wide pos = 0;
    for (Word p = 0; p < probes; ++p) {
        if (!jsHostBit(probeMask, p)) continue;
        if (semi) {
            if (builds > 0u) {
                out->d_probe_row_ids_out[pos] = int32_t(p);
                if (out->d_build_row_ids_out) out->d_build_row_ids_out[pos] = 0;
                ++pos;
            }
        } else if (anti) {
            if (builds == 0u) {
                out->d_probe_row_ids_out[pos] = int32_t(p);
                if (out->d_build_row_ids_out) out->d_build_row_ids_out[pos] = -1;
                ++pos;
            }
        } else if (single) {
            out->d_probe_row_ids_out[pos] = int32_t(p);
            out->d_build_row_ids_out[pos] = builds ? 0 : -1;
            ++pos;
        } else if (builds > 0u) {
            for (Word b = 0; b < builds; ++b) {
                out->d_probe_row_ids_out[pos] = int32_t(p);
                out->d_build_row_ids_out[pos] = int32_t(b);
                ++pos;
            }
        } else if (left) {
            out->d_probe_row_ids_out[pos] = int32_t(p);
            out->d_build_row_ids_out[pos] = -1;
            ++pos;
        }
    }
    if (right && activeProbes == 0ull) {
        for (Word b = 0; b < builds; ++b) {
            out->d_probe_row_ids_out[pos] = -1;
            out->d_build_row_ids_out[pos] = int32_t(b);
            ++pos;
        }
    }
    return 0;
}

int join(const Table *build, const Table *probe, const Plan *plan, Result *out, int dev, bool asof,
         Wide *multiplicity = nullptr, bool finalStage = true) {
    if (dev || !build || !probe || !plan || !out || (plan->num_keys && !plan->keys) ||
        plan->num_keys > 16 || Word(plan->join_kind) > 7 || build->row_count > INT32_MAX || probe->row_count > INT32_MAX) return -1;
    if (plan->enable_zero_mat_agg_sink) {
        if (asof || multiplicity || !plan->chained_agg_plan_or_null || !out->chained_agg_result_or_null) return -1;
        return m8::evalZeroMatJoinAgg(build, 1u, probe, plan, out,
                                      plan->chained_agg_plan_or_null, out->chained_agg_result_or_null);
    }
    if (plan->residual_expr_or_null) {
        if (asof || multiplicity) return -2;
        return m8::evalJoinWithResidual(build, probe, plan, out, dev);
    }
    if (plan->plan_flags & ~7u) return -2;
    Params cfg{};
    cfg.builds = Word(build->row_count);
    cfg.probes = Word(probe->row_count);
    cfg.stride = plan->num_keys;
    cfg.kind = plan->join_kind;
    const bool outer = cfg.kind == 2 || cfg.kind == 3;
    const bool semi = cfg.kind == 4 || cfg.kind == 5;
    const bool mark = cfg.kind == 6;
    const bool mask = plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT;
    const bool filtered = plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK;
    if ((mask && !semi) || (cfg.probes && ((mark && !out->d_mark_values_out) ||
        (mask && !out->d_mark_valid_bits_out) ||
        (filtered && (mark ? !out->d_probe_row_ids_out : !out->d_mark_valid_bits_out))))) return -1;
    if ((plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BUILD_DEDUP) && !semi && !mark) return -2;
    if (plan->num_keys == 0u) {
        if (asof || multiplicity) return -2;
        return runCrossProduct(cfg.builds, cfg.probes, plan, out);
    }
    if (!asof && !multiplicity && plan->num_keys >= 2u && plan->num_keys <= 5u &&
        plan->join_kind != TENZZA_JOIN_MARK) {
        const int32_t resRc = m8::tryFastEquiPlusNonEquiResidualJoin(build, probe, plan, out, dev);
        if (resRc <= 0) return resRc;
    }
    const void *probeMaskPtr = filtered
        ? (mark ? static_cast<const void *>(out->d_probe_row_ids_out)
                : static_cast<const void *>(out->d_mark_valid_bits_out))
        : nullptr;
    if (!asof && !multiplicity && cfg.stride >= 1u && cfg.stride <= 4u && cfg.builds > 0u && cfg.probes > 0u) {
        bool anyIndexed = false, allDirectOk = true;
        Word directNullSafe = 0u;
        Col rawCols[8]{};
        for (Word idx = 0u; idx < cfg.stride; ++idx) {
            const auto &key = plan->keys[idx];
            if (key.cmp_op != 0u || key.build_expr_or_null || key.probe_expr_or_null ||
                key.collation_is_non_binary || key.build_col_idx >= build->num_cols ||
                key.probe_col_idx >= probe->num_cols) {
                allDirectOk = false;
                break;
            }
            if (key.is_not_distinct_from || (plan->is_not_distinct_from_mask & (1u << idx))) {
                directNullSafe |= (1u << idx);
            }
            rawCols[idx] = build->cols[key.build_col_idx];
            rawCols[idx + cfg.stride] = probe->cols[key.probe_col_idx];
            if (rawCols[idx].dtype != rawCols[idx + cfg.stride].dtype) { allDirectOk = false; break; }
            if (rawCols[idx].d_indexed_row_ids || rawCols[idx + cfg.stride].d_indexed_row_ids) anyIndexed = true;
        }
        const bool bigInnerSwap = (cfg.kind == TENZZA_JOIN_INNER && !mask && !filtered &&
                                   cfg.builds >= 65536u && uint64_t(cfg.builds) > uint64_t(cfg.probes) * 2ull);
        if (allDirectOk && (anyIndexed || cfg.probes >= 16384u || bigInnerSwap)) {
            const bool tightVram = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO &&
                                    plan->vram_budget_bytes > 0ull &&
                                    Wide(cfg.builds) * 64ull > plan->vram_budget_bytes);
            Word defVar = (plan->variant_hint != TENZZA_JOIN_VARIANT_AUTO)
                              ? Word(plan->variant_hint)
                              : (tightVram ? TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED
                                           : (cfg.builds <= 4096u ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                                                  : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE));
            int jfRc = m8::tryFastDirectJoin(rawCols, cfg.stride, cfg.builds, cfg.probes,
                                             cfg.kind, directNullSafe, defVar,
                                             probeMaskPtr, plan, out);
            if (jfRc <= 0) return jfRc;
        }
    }
    Keys keys(cfg.stride);
    Word slot = 0;
    for (Word pass = 0; pass < 2; ++pass) {
        for (Word idx = 0; idx < cfg.stride; ++idx) {
            const auto &key = plan->keys[idx];
            if (Word(key.cmp_op != 0) != pass) continue;
            if (key.cmp_op > 5) return -1;
            if (key.is_not_distinct_from || (plan->is_not_distinct_from_mask & (1u << idx))) {
                if (pass) return -2;
                cfg.nullSafe |= 1u << slot;
            }
            cfg.op[slot] = key.cmp_op;
            int rc = keys.add(slot, *build, key.build_col_idx, key.build_expr_or_null, key.collation_is_non_binary);
            if (rc) return rc;
            rc = keys.add(slot + cfg.stride, *probe, key.probe_col_idx, key.probe_expr_or_null, key.collation_is_non_binary);
            if (rc) return rc;
            if (keys.cols[slot].dtype != keys.cols[slot + cfg.stride].dtype) return -2;
            ++slot;
        }
        if (!pass) cfg.equal = slot;
    }
    const bool tightVramAuto = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO &&
                                plan->vram_budget_bytes > 0ull &&
                                Wide(cfg.builds) * 64ull > plan->vram_budget_bytes);
    if (asof) cfg.variant = 8;
    else if (cfg.equal == cfg.stride &&
             (plan->variant_hint == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED || tightVramAuto)) {
        cfg.variant = TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED;
        cfg.radixBits = plan->partition_bits ? plan->partition_bits : 8u;
        if (cfg.radixBits > 32) return -1;
    } else if (cfg.equal == cfg.stride && plan->variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM) {
        cfg.variant = TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM;
    } else if (cfg.equal == cfg.stride && plan->variant_hint == TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST) {
        cfg.variant = TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST;
    } else if (cfg.equal == cfg.stride && plan->variant_hint == TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE) {
        cfg.variant = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
    } else if (mark) {
        cfg.variant = (cfg.builds <= 4096u) ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST : 5u;
    } else if (cfg.equal < cfg.stride) {
        cfg.variant = 7;
    } else {
        cfg.variant = (cfg.builds <= 4096u) ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                            : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
    }
    const Word reportedVariant = cfg.variant;
    if (cfg.variant == TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST && Wide(cfg.builds) * cfg.stride > 256ull) {
        const Word allSafeMask = (cfg.stride >= 32u) ? ~0u : ((1u << cfg.stride) - 1u);
        if (cfg.equal == cfg.stride && (!mark || (cfg.nullSafe & allSafeMask) == allSafeMask)) {
            cfg.variant = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
        } else {
            cfg.variant = TENZZA_JOIN_VARIANT_J5_RANGE_NLJ;
        }
    }
    out->executed_variant = int32_t(reportedVariant);
    out->max_chain_len_observed = 0;
    out->bloom_pruned_rows = out->out_match_count = 0;
    Wide rows = Wide(cfg.probes) + (outer ? cfg.builds : 0);
    if (!rows) return 0;
    if (rows > INT32_MAX) return -2;
    constexpr int failure = TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    const bool allowFastVariant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO ||
                                   plan->variant_hint == TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST ||
                                   plan->variant_hint == TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE ||
                                   plan->variant_hint == TENZZA_JOIN_VARIANT_J6_SKEW_COOP);
    const bool canUmaSmall = !asof && !multiplicity && cfg.equal == cfg.stride && allowFastVariant &&
                             !m8::shaderValidationEnabled() &&
                             ((cfg.builds <= 8192u && cfg.probes <= 16384u && (cfg.builds + cfg.probes) <= 20480u) ||
                              (cfg.builds <= 1024u && cfg.probes <= 65536u));
    if (canUmaSmall) {
        bool allSimple = true;
        for (Word s = 0; s < cfg.stride; ++s) {
            const auto &bc = keys.cols[s];
            const auto &pc = keys.cols[s + cfg.stride];
            if (bc.dtype == TENZZA_DTYPE_I128 || pc.dtype == TENZZA_DTYPE_I128) { allSimple = false; break; }
            if ((bc.storage_kind != TENZZA_STORAGE_FLAT && bc.dtype != TENZZA_DTYPE_VARCHAR) ||
                (pc.storage_kind != TENZZA_STORAGE_FLAT && pc.dtype != TENZZA_DTYPE_VARCHAR)) {
                allSimple = false; break;
            }
        }
        bool inputPending = probeMaskPtr && m8::isPtrPending(probeMaskPtr);
        for (Word s = 0; s < cfg.stride && !inputPending; ++s) {
            const auto &bc = keys.cols[s];
            const auto &pc = keys.cols[s + cfg.stride];
            if (m8::isPtrPending(bc.d_data) || m8::isPtrPending(bc.d_valid_bits) || m8::isPtrPending(bc.d_offs) ||
                m8::isPtrPending(bc.d_dict_codes) || m8::isPtrPending(pc.d_data) || m8::isPtrPending(pc.d_valid_bits) ||
                m8::isPtrPending(pc.d_offs) || m8::isPtrPending(pc.d_dict_codes)) {
                inputPending = true;
            }
        }
        if (allSimple) {
            if (inputPending && !m8::flush()) return failure;
            struct KeyRead {
                static Wide loadInt(const Col &c, Word r, bool &valid) {
                    valid = jsHostBit(c.d_valid_bits, r);
                    if (!valid) return 0ull;
                    const auto *p = static_cast<const uint8_t *>(c.d_data);
                    switch (c.dtype) {
                        case TENZZA_DTYPE_I8: return Wide(int64_t(reinterpret_cast<const int8_t *>(p)[r]));
                        case TENZZA_DTYPE_I16: { int16_t v; std::memcpy(&v, p + Wide(r)*2, 2); return Wide(int64_t(v)); }
                        case TENZZA_DTYPE_I32: { int32_t v; std::memcpy(&v, p + Wide(r)*4, 4); return Wide(int64_t(v)); }
                        case TENZZA_DTYPE_I64: { int64_t v; std::memcpy(&v, p + Wide(r)*8, 8); return Wide(v); }
                        case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return p[r];
                        case TENZZA_DTYPE_U16: { uint16_t v; std::memcpy(&v, p + Wide(r)*2, 2); return v; }
                        case TENZZA_DTYPE_U32: { uint32_t v; std::memcpy(&v, p + Wide(r)*4, 4); return v; }
                        case TENZZA_DTYPE_U64: { uint64_t v; std::memcpy(&v, p + Wide(r)*8, 8); return v; }
                        case TENZZA_DTYPE_F32: {
                            uint32_t u; std::memcpy(&u, p + Wide(r)*4, 4);
                            uint32_t mag = u & 0x7fffffffu;
                            if (!mag) return 0x80000000ull;
                            if (mag > 0x7f800000u) return 0xffffffffull;
                            return (u & 0x80000000u) ? (0x7fffffffu - mag) : (0x80000000u + mag);
                        }
                        case TENZZA_DTYPE_F64: {
                            uint64_t u; std::memcpy(&u, p + Wide(r)*8, 8);
                            uint64_t mag = u & 0x7fffffffffffffffull;
                            if (!mag) return 0x8000000000000000ull;
                            if (mag > 0x7ff0000000000000ull) return ~0ull;
                            return (u & 0x8000000000000000ull) ? (0x7fffffffffffffffull - mag) : (0x8000000000000000ull + mag);
                        }
                        default: return 0ull;
                    }
                }
                static std::string_view loadStr(const Col &c, Word r, bool &valid) {
                    valid = jsHostBit(c.d_valid_bits, r);
                    if (!valid) return {};
                    Word idx = r;
                    if (c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
                        idx = c.d_dict_codes[r];
                        if (idx == 0xffffffffu || !jsHostBit(c.d_dict_valid_bits, idx)) { valid = false; return {}; }
                    }
                    Word beg = c.d_offs[idx];
                    Word len = c.d_lens ? c.d_lens[idx] : (c.d_offs[idx + 1] - beg);
                    return std::string_view(len ? (static_cast<const char *>(c.d_data) + beg) : "", len);
                }
                static Wide hashRow(const Col *cols, Word stride, Word row, Word nullSafe, bool &hasUnknown) {
                    Wide h = 14695981039346656037ull;
                    hasUnknown = false;
                    for (Word s = 0; s < stride; ++s) {
                        bool v = false;
                        if (cols[s].dtype == TENZZA_DTYPE_VARCHAR) {
                            auto sv = loadStr(cols[s], row, v);
                            if (!v) { if (!(nullSafe & (1u << s))) hasUnknown = true; h = (h ^ 0x9e3779b97f4a7c15ull) * 1099511628211ull; continue; }
                            for (unsigned char ch : sv) h = (h ^ ch) * 1099511628211ull;
                            h = (h ^ sv.size()) * 1099511628211ull;
                        } else {
                            Wide kv = loadInt(cols[s], row, v);
                            if (!v) { if (!(nullSafe & (1u << s))) hasUnknown = true; h = (h ^ 0x9e3779b97f4a7c15ull) * 1099511628211ull; continue; }
                            h = (h ^ (kv + 0x9e3779b97f4a7c15ull)) * 1099511628211ull;
                        }
                    }
                    return h ^ (h >> 33u);
                }
                static bool eqRow(const Col *bCols, Word bRow, const Col *pCols, Word pRow, Word stride, Word nullSafe) {
                    for (Word s = 0; s < stride; ++s) {
                        bool bv = false, pv = false;
                        if (bCols[s].dtype == TENZZA_DTYPE_VARCHAR) {
                            auto bs = loadStr(bCols[s], bRow, bv);
                            auto ps = loadStr(pCols[s], pRow, pv);
                            if (!bv || !pv) {
                                if (!(nullSafe & (1u << s))) return false;
                                if (bv != pv) return false;
                                continue;
                            }
                            if (bs != ps) return false;
                        } else {
                            Wide bk = loadInt(bCols[s], bRow, bv);
                            Wide pk = loadInt(pCols[s], pRow, pv);
                            if (!bv || !pv) {
                                if (!(nullSafe & (1u << s))) return false;
                                if (bv != pv) return false;
                                continue;
                            }
                            if (bk != pk) return false;
                        }
                    }
                    return true;
                }
            };
            const Word numBuckets = Word(std::bit_ceil(std::max<Wide>(16ull, Wide(cfg.builds) * 2ull)));
            const Word bMask = numBuckets - 1u;
            std::vector<Word> bHeads(numBuckets, 0u);
            std::vector<Word> bLinks(cfg.builds, 0u);
            bool buildHasNull = false;
            const bool dedupSmall = (semi || (mark && cfg.stride == 1u));
            for (Word b = 0; b < cfg.builds; ++b) {
                bool unk = false;
                Wide h = KeyRead::hashRow(keys.cols, cfg.stride, b, cfg.nullSafe, unk);
                if (unk) {
                    buildHasNull = true;
                    continue;
                }
                Word bucket = Word(h) & bMask;
                if (dedupSmall) {
                    bool dup = false;
                    for (Word cur = bHeads[bucket]; cur; cur = bLinks[cur - 1u]) {
                        if (KeyRead::eqRow(keys.cols, cur - 1u, keys.cols, b, cfg.stride, cfg.nullSafe)) { dup = true; break; }
                    }
                    if (dup) continue;
                }
                bLinks[b] = bHeads[bucket];
                bHeads[bucket] = b + 1u;
            }
            std::vector<uint8_t> bMatched(outer ? cfg.builds : 0u, 0u);
            std::vector<Wide> savedProbeMask;
            const Wide *pMask = static_cast<const Wide *>(probeMaskPtr);
            if (pMask && cfg.probes && (mark || mask) && pMask == out->d_mark_valid_bits_out) {
                const size_t mw = (size_t(cfg.probes) + 63u) / 64u;
                savedProbeMask.assign(pMask, pMask + mw);
                pMask = savedProbeMask.data();
            }
            std::vector<int32_t> outP, outB;
            if (!mark && !mask) {
                outP.reserve(std::min<size_t>(size_t(cfg.probes) * 2u + cfg.builds, 65536u));
                if (!semi) outB.reserve(outP.capacity());
            }
            if ((mark || mask) && cfg.probes && out->d_mark_valid_bits_out) {
                std::memset(out->d_mark_valid_bits_out, 0, ((Wide(cfg.probes) + 63ull) / 64ull) * 8ull);
            }
            Wide matchTotal = 0;
            Word maxChain = 0;
            for (Word p = 0; p < cfg.probes; ++p) {
                if (!jsHostBit(pMask, p)) {
                    if (mark) out->d_mark_values_out[p] = 0u;
                    continue;
                }
                bool pUnk = false;
                Wide h = KeyRead::hashRow(keys.cols + cfg.stride, cfg.stride, p, cfg.nullSafe, pUnk);
                Word hits = 0;
                int32_t firstB = -1;
                if (!pUnk && cfg.builds) {
                    Word bucket = Word(h) & bMask;
                    Word chain = 0;
                    for (Word cur = bHeads[bucket]; cur; cur = bLinks[cur - 1u]) {
                        ++chain;
                        Word b = cur - 1u;
                        if (KeyRead::eqRow(keys.cols, b, keys.cols + cfg.stride, p, cfg.stride, cfg.nullSafe)) {
                            if (outer) bMatched[b] = 1u;
                            if (!hits) firstB = int32_t(b);
                            ++hits;
                            if (cfg.kind == TENZZA_JOIN_SINGLE && hits > 1u) return TENZZA_JOIN_SINGLE_MULTI_MATCH;
                            if (semi || mark) break;
                            outP.push_back(int32_t(p));
                            outB.push_back(int32_t(b));
                        }
                    }
                    if (chain > maxChain) maxChain = chain;
                }
                if (mark) {
                    bool unknown = false;
                    if (!hits) {
                        if (cfg.stride == 1u) {
                            unknown = (cfg.builds > 0u) && (pUnk || buildHasNull);
                        } else if (pUnk || buildHasNull) {
                            for (Word b = 0; b < cfg.builds; ++b) {
                                bool possible = true, anyMiss = false;
                                for (Word s = 0; s < cfg.stride && possible; ++s) {
                                    bool bv = false, pv = false;
                                    if (keys.cols[s].dtype == TENZZA_DTYPE_VARCHAR) {
                                        auto bs = KeyRead::loadStr(keys.cols[s], b, bv);
                                        auto ps = KeyRead::loadStr(keys.cols[s + cfg.stride], p, pv);
                                        if (!bv || !pv) {
                                            if (cfg.nullSafe & (1u << s)) { if (bv != pv) possible = false; }
                                            else anyMiss = true;
                                        } else if (bs != ps) possible = false;
                                    } else {
                                        Wide bk = KeyRead::loadInt(keys.cols[s], b, bv);
                                        Wide pk = KeyRead::loadInt(keys.cols[s + cfg.stride], p, pv);
                                        if (!bv || !pv) {
                                            if (cfg.nullSafe & (1u << s)) { if (bv != pv) possible = false; }
                                            else anyMiss = true;
                                        } else if (bk != pk) possible = false;
                                    }
                                }
                                if (possible && anyMiss) { unknown = true; break; }
                            }
                        }
                    }
                    out->d_mark_values_out[p] = hits ? 1u : 0u;
                    if ((hits || !unknown) && out->d_mark_valid_bits_out) {
                        out->d_mark_valid_bits_out[p >> 6u] |= (1ull << (p & 63u));
                    }
                } else if (cfg.kind == TENZZA_JOIN_SEMI) {
                    if (hits) {
                        ++matchTotal;
                        if (mask) out->d_mark_valid_bits_out[p >> 6u] |= (1ull << (p & 63u));
                        else { outP.push_back(int32_t(p)); if (out->d_build_row_ids_out) outB.push_back(firstB); }
                    }
                } else if (cfg.kind == TENZZA_JOIN_ANTI) {
                    if (!hits) {
                        ++matchTotal;
                        if (mask) out->d_mark_valid_bits_out[p >> 6u] |= (1ull << (p & 63u));
                        else { outP.push_back(int32_t(p)); if (out->d_build_row_ids_out) outB.push_back(-1); }
                    }
                } else if (!hits && (cfg.kind == TENZZA_JOIN_LEFT || cfg.kind == TENZZA_JOIN_FULL || cfg.kind == TENZZA_JOIN_SINGLE)) {
                    outP.push_back(int32_t(p));
                    outB.push_back(-1);
                }
            }
            if (outer) {
                for (Word b = 0; b < cfg.builds; ++b) {
                    if (!bMatched[b]) { outP.push_back(-1); outB.push_back(int32_t(b)); }
                }
            }
            out->max_chain_len_observed = maxChain;
            if (mark) { out->out_match_count = cfg.probes; return 0; }
            if (mask) { out->out_match_count = matchTotal; return 0; }
            Wide total = outP.size();
            out->out_match_count = total;
            if (!total) return 0;
            if (total > out->capacity_pairs || (plan->max_output_pairs && total > plan->max_output_pairs)) {
                return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
            }
            if (!out->d_probe_row_ids_out || (!semi && !out->d_build_row_ids_out)) return -1;
            std::memcpy(out->d_probe_row_ids_out, outP.data(), size_t(total) * 4u);
            if (!outB.empty() && out->d_build_row_ids_out) {
                std::memcpy(out->d_build_row_ids_out, outB.data(), size_t(total) * 4u);
            }
            return 0;
        }
    }
    Buf heads, links, ids, counts, offsets, matched, status;
    Wide size = Wide(cfg.builds) * 4;
    if (!counts.alloc(rows * 8) || !offsets.alloc(rows * 8) || !status.alloc(16)) return -4;
    if (outer && size && !matched.alloc(size)) return -4;
    const bool useHash = (cfg.variant == 2 || cfg.variant == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM) && size;
    Wide hashSlots = useHash ? std::bit_ceil(std::max<Wide>(16ull, Wide(cfg.builds) * 2ull)) : 0ull;
    cfg.bucketMask = useHash ? Word(hashSlots - 1ull) : 0u;
    if (useHash) {
        if (cfg.variant == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM && !ids.alloc(((cfg.builds + 31) / 32) * 64ull)) return -4;
        if (!heads.alloc(hashSlots * 4ull) || !links.alloc(size)) return -4;
    } else if (cfg.variant >= 7 && size) {
        if (!ids.alloc(size)) return -4;
    }

    // Zero-copy direct 1-key numeric hash join (no Keys::encode / 24B-per-row packing!)
    const bool canFastInt = !asof && !multiplicity && !outer && cfg.equal == 1u && cfg.stride == 1u &&
                            allowFastVariant && cfg.builds > 0u && cfg.probes > 0u &&
                            ((keys.cols[0].dtype <= TENZZA_DTYPE_I64 && keys.cols[1].dtype <= TENZZA_DTYPE_I64) ||
                             (keys.cols[0].dtype >= TENZZA_DTYPE_U8 && keys.cols[0].dtype <= TENZZA_DTYPE_U64 &&
                              keys.cols[1].dtype >= TENZZA_DTYPE_U8 && keys.cols[1].dtype <= TENZZA_DTYPE_U64) ||
                             (keys.cols[0].dtype == TENZZA_DTYPE_BOOL && keys.cols[1].dtype == TENZZA_DTYPE_BOOL)) &&
                            keys.cols[0].storage_kind == TENZZA_STORAGE_FLAT &&
                            keys.cols[1].storage_kind == TENZZA_STORAGE_FLAT;
    if (canFastInt) {
        struct FastIntJoinCfg { Word builds, probes, bType, pType, kind, bucketMask, emit, flags; };
        const bool useDedup = (semi || mark) && (cfg.builds <= (1u << 23));
        const Wide slots = std::bit_ceil(std::max<Wide>(16ull, Wide(cfg.builds) * (useDedup ? 4ull : 2ull)));
        Buf fHeads, fLinks;
        if (fHeads.alloc(slots * 4ull) && (useDedup || fLinks.alloc(Wide(cfg.builds) * 4ull))) {
            FastIntJoinCfg fc{cfg.builds, cfg.probes, Word(keys.cols[0].dtype), Word(keys.cols[1].dtype),
                              cfg.kind, Word(slots - 1u), 0u,
                              (cfg.nullSafe & 1u) | (filtered ? 2u : 0u) | (mask ? 4u : 0u) | (useDedup ? 8u : 0u)};
            {
                m8::BatchScope batch;
                if (!m8::fillZero(status.ptr, 16) || !m8::fillZero(fHeads.ptr, slots * 4ull)) return failure;
                if (!dispatch("js_fast_int_build", cfg.builds,
                        {keys.cols[0].d_data, keys.cols[0].d_valid_bits, fHeads.ptr, fLinks.ptr, status.ptr},
                        &fc, sizeof(fc))) return failure;
                if (!dispatch("js_fast_int_probe", cfg.probes,
                        {keys.cols[0].d_data, keys.cols[0].d_valid_bits, keys.cols[1].d_data, keys.cols[1].d_valid_bits,
                         fHeads.ptr, fLinks.ptr, probeMaskPtr, counts.ptr, offsets.ptr, nullptr, nullptr,
                         mark ? out->d_mark_values_out : nullptr, status.ptr}, &fc, sizeof(fc))) return failure;
                if (mark) {
                    if (out->d_mark_valid_bits_out &&
                        !dispatch("js_mask", (cfg.probes + 63) / 64, {counts.ptr, out->d_mark_valid_bits_out},
                                  &cfg.probes, sizeof(Word))) return failure;
                } else {
                    if (mask && out->d_mark_valid_bits_out &&
                        !dispatch("js_mask", (cfg.probes + 63) / 64, {counts.ptr, out->d_mark_valid_bits_out},
                                  &cfg.probes, sizeof(Word))) return failure;
                    if (!scan(counts.ptr, offsets.ptr, rows)) return failure;
                    const bool canInd = !mask && cfg.probes > 0u && out->d_probe_row_ids_out != nullptr &&
                                        (semi || out->d_build_row_ids_out != nullptr);
                    if (canInd) {
                        Buf indProbe;
                        if (!indProbe.alloc(16u)) return -4;
                        const Wide capLim = plan->max_output_pairs
                                                ? std::min<Wide>(out->capacity_pairs, plan->max_output_pairs)
                                                : out->capacity_pairs;
                        struct { Word lastIdx, probeGroups, outerGroups, checkDedup; Wide capLimit; } indCfg{
                            cfg.probes - 1u, Word((size_t(cfg.probes) + 255u) / 256u), 0u,
                            useDedup ? 1u : 0u, capLim};
                        if (!dispatch("prim_make_indirect_join_emit", 1u,
                                      {offsets.ptr, counts.ptr, status.ptr, indProbe.ptr, nullptr},
                                      &indCfg, sizeof(indCfg))) return failure;
                        FastIntJoinCfg fcEmit = fc;
                        fcEmit.emit = 1u;
                        if (!m8::dispatchIndirect("js_fast_int_probe", indProbe.ptr, 256u,
                                {keys.cols[0].d_data, keys.cols[0].d_valid_bits, keys.cols[1].d_data, keys.cols[1].d_valid_bits,
                                 fHeads.ptr, fLinks.ptr, probeMaskPtr, counts.ptr, offsets.ptr,
                                 out->d_probe_row_ids_out, out->d_build_row_ids_out,
                                 nullptr, status.ptr}, &fcEmit, sizeof(fcEmit))) return failure;
                    }
                }
            }
            if (m8::hasPendingWork() && !m8::flush()) return failure;
            if (!useDedup || status.words()[2] == 0u) {
                if (status.words()[0]) return TENZZA_JOIN_SINGLE_MULTI_MATCH;
                out->executed_variant = int32_t(reportedVariant);
                out->bloom_pruned_rows = 0;
                Word fastMaxChain = 1u;
                if (!useDedup && cfg.builds <= 4096u) {
                    const Word *fh = fHeads.words();
                    const Word *fl = fLinks.words();
                    for (Wide b = 0; b < slots; ++b) {
                        Word len = 0u;
                        for (Word cur = fh[b]; cur; cur = fl[cur - 1u]) ++len;
                        if (len > fastMaxChain) fastMaxChain = len;
                    }
                }
                out->max_chain_len_observed = fastMaxChain;
                if (mark) {
                    out->out_match_count = cfg.probes;
                    return 0;
                }
                out->out_match_count = cfg.probes ? (offsets.wide()[cfg.probes - 1] + counts.wide()[cfg.probes - 1]) : 0ull;
                if (mask || !out->out_match_count) return 0;
                if (out->out_match_count > out->capacity_pairs || (plan->max_output_pairs &&
                    out->out_match_count > plan->max_output_pairs)) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
                if (!out->d_probe_row_ids_out || (!semi && !out->d_build_row_ids_out)) return -1;
                if (out->d_probe_row_ids_out) m8::markValidRowIds(out->d_probe_row_ids_out, out->out_match_count, cfg.probes);
                if (!semi && out->d_build_row_ids_out && cfg.kind == TENZZA_JOIN_INNER)
                    m8::markValidRowIds(out->d_build_row_ids_out, out->out_match_count, cfg.builds);
                return 0;
            }
        }
    }

    // Zero-encode direct 1..4-key GPU hash join (multi-key numeric, J3, RIGHT/FULL outer, VARCHAR/mixed!)
    if (!asof && !multiplicity && cfg.equal == cfg.stride && cfg.stride >= 1u && cfg.stride <= 4u &&
        !(cfg.stride == 1u && keys.cols[0].dtype == TENZZA_DTYPE_VARCHAR && cfg.builds <= 4096u && !outer)) {
        int jfRc = m8::tryFastDirectJoin(keys.cols, cfg.stride, cfg.builds, cfg.probes,
                                         cfg.kind, cfg.nullSafe, cfg.variant,
                                         probeMaskPtr, plan, out);
        if (jfRc <= 0) return jfRc;
    }

    // Zero-copy small-build 1-key VARCHAR hash join (ZERO probe chars memcpy + 64-bit length mask!)
    const bool canFastStr = !asof && !multiplicity && !outer && cfg.kind != TENZZA_JOIN_SINGLE && cfg.equal == 1u && cfg.stride == 1u &&
                            allowFastVariant && cfg.builds > 0u && cfg.builds <= 4096u && cfg.probes > 0u &&
                            keys.cols[0].dtype == TENZZA_DTYPE_VARCHAR && keys.cols[1].dtype == TENZZA_DTYPE_VARCHAR;
    if (canFastStr) {
        if (m8::hasPendingWork() && !m8::flush()) return failure;
        const auto &bCol = keys.cols[0];
        const auto &pCol = keys.cols[1];
        const Word htSize = Word(std::bit_ceil(std::max<Wide>(32ull, Wide(cfg.builds) * 4ull)));
        const Word htMask = htSize - 1u;
        Buf bFlatBytes, bOffsBuf, bLensBuf, bHashesBuf, fHeads, fLinks, stBuf;
        // Gather build strings into compact contiguous buffer (builds <= 4096 -> tiny!)
        std::vector<uint8_t> hBytes;
        std::vector<Word> hOffs(cfg.builds, 0u), hLens(cfg.builds, 0u), hHashes(cfg.builds, 0u);
        std::vector<Word> hHeads(htSize, 0u), hLinks(cfg.builds, 0u);
        Wide lenMask = 0ull;
        Word bHasNull = 0u;
        const bool bIsDict = (bCol.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT);
        const bool nullSafe = (cfg.nullSafe & 1u) != 0u;
        for (Word b = 0; b < cfg.builds; ++b) {
            bool bv = jsHostBit(bCol.d_valid_bits, b);
            Word idx = b;
            if (bv && bIsDict) {
                idx = bCol.d_dict_codes[b];
                if (idx == 0xffffffffu || !jsHostBit(bCol.d_dict_valid_bits, idx)) bv = false;
            }
            if (!bv) {
                bHasNull = 1u;
                if (!nullSafe) continue;
                hOffs[b] = 0u;
                hLens[b] = 0xffffffffu;
                hHashes[b] = 0xffffffffu;
                Word bucket = 0x9e3779b9u & htMask;
                if (semi || mark) {
                    bool dup = false;
                    for (Word c = hHeads[bucket]; c; c = hLinks[c - 1u])
                        if (hLens[c - 1u] == 0xffffffffu) { dup = true; break; }
                    if (dup) continue;
                }
                hLinks[b] = hHeads[bucket];
                hHeads[bucket] = b + 1u;
                continue;
            }
            Word beg = bCol.d_offs[idx];
            Word len = bCol.d_lens ? bCol.d_lens[idx] : (bCol.d_offs[idx + 1u] - beg);
            const auto *sp = static_cast<const uint8_t *>(bCol.d_data) + beg;
            Word h = 2166136261u;
            for (Word i = 0; i < len; ++i) h = (h ^ Word(sp[i])) * 16777619u;
            h ^= (h >> 16);
            Word bucket = h & htMask;
            if (semi || mark) {
                bool dup = false;
                for (Word c = hHeads[bucket]; c; c = hLinks[c - 1u]) {
                    Word o = c - 1u;
                    if (hHashes[o] == h && hLens[o] == len && (!len || std::memcmp(hBytes.data() + hOffs[o], sp, len) == 0)) {
                        dup = true; break;
                    }
                }
                if (dup) continue;
            }
            hOffs[b] = Word(hBytes.size());
            hLens[b] = len;
            hHashes[b] = h;
            if (len) hBytes.insert(hBytes.end(), sp, sp + len);
            lenMask |= (1ull << std::min<Word>(len, 63u));
            hLinks[b] = hHeads[bucket];
            hHeads[bucket] = b + 1u;
        }
        if (bFlatBytes.alloc(std::max<size_t>(16u, hBytes.size())) &&
            bOffsBuf.alloc(Wide(cfg.builds) * 4ull) && bLensBuf.alloc(Wide(cfg.builds) * 4ull) &&
            bHashesBuf.alloc(Wide(cfg.builds) * 4ull) && fHeads.alloc(Wide(htSize) * 4ull) &&
            fLinks.alloc(Wide(cfg.builds) * 4ull) && stBuf.alloc(16u)) {
            if (!hBytes.empty()) std::memcpy(bFlatBytes.ptr, hBytes.data(), hBytes.size());
            std::memcpy(bOffsBuf.ptr, hOffs.data(), size_t(cfg.builds) * 4u);
            std::memcpy(bLensBuf.ptr, hLens.data(), size_t(cfg.builds) * 4u);
            std::memcpy(bHashesBuf.ptr, hHashes.data(), size_t(cfg.builds) * 4u);
            std::memcpy(fHeads.ptr, hHeads.data(), size_t(htSize) * 4u);
            std::memcpy(fLinks.ptr, hLinks.data(), size_t(cfg.builds) * 4u);
            stBuf.words()[0] = bHasNull;
            struct FastStrProbeCfg { Wide lenMask; Word probes, htMask, kind, emit, isDict, nullSafe, filtered, maskOut; };
            FastStrProbeCfg sc{lenMask, cfg.probes, htMask, cfg.kind, 0u,
                               Word(pCol.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT),
                               Word(nullSafe), Word(filtered), Word(mask)};
            {
                m8::BatchScope batch;
                if (!dispatch("js_fast_str_probe", cfg.probes,
                        {bFlatBytes.ptr, bOffsBuf.ptr, bLensBuf.ptr, bHashesBuf.ptr, fHeads.ptr, fLinks.ptr,
                         pCol.d_data ? pCol.d_data : pCol.d_offs, pCol.d_offs, pCol.d_lens, pCol.d_valid_bits,
                         pCol.d_dict_codes, pCol.d_dict_valid_bits, probeMaskPtr, counts.ptr, offsets.ptr,
                         nullptr, nullptr, mark ? out->d_mark_values_out : nullptr, stBuf.ptr},
                        &sc, sizeof(sc))) return failure;
                if (mark) {
                    if (out->d_mark_valid_bits_out &&
                        !dispatch("js_mask", (cfg.probes + 63) / 64, {counts.ptr, out->d_mark_valid_bits_out},
                                  &cfg.probes, sizeof(Word))) return failure;
                } else {
                    if (mask && out->d_mark_valid_bits_out &&
                        !dispatch("js_mask", (cfg.probes + 63) / 64, {counts.ptr, out->d_mark_valid_bits_out},
                                  &cfg.probes, sizeof(Word))) return failure;
                    if (!scan(counts.ptr, offsets.ptr, rows)) return failure;
                }
            }
            if (m8::hasPendingWork() && !m8::flush()) return failure;
            out->executed_variant = int32_t(reportedVariant);
            out->bloom_pruned_rows = 0;
            out->max_chain_len_observed = 1;
            if (mark) {
                out->out_match_count = cfg.probes;
                return 0;
            }
            out->out_match_count = cfg.probes ? (offsets.wide()[cfg.probes - 1] + counts.wide()[cfg.probes - 1]) : 0ull;
            if (mask || !out->out_match_count) return 0;
            if (out->out_match_count > out->capacity_pairs || (plan->max_output_pairs &&
                out->out_match_count > plan->max_output_pairs)) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
            if (!out->d_probe_row_ids_out || (!semi && !out->d_build_row_ids_out)) return -1;
            sc.emit = 1u;
            {
                m8::BatchScope batch;
                if (!dispatch("js_fast_str_probe", cfg.probes,
                        {bFlatBytes.ptr, bOffsBuf.ptr, bLensBuf.ptr, bHashesBuf.ptr, fHeads.ptr, fLinks.ptr,
                         pCol.d_data ? pCol.d_data : pCol.d_offs, pCol.d_offs, pCol.d_lens, pCol.d_valid_bits,
                         pCol.d_dict_codes, pCol.d_dict_valid_bits, probeMaskPtr, counts.ptr, offsets.ptr,
                         out->d_probe_row_ids_out, semi ? nullptr : out->d_build_row_ids_out, nullptr, stBuf.ptr},
                        &sc, sizeof(sc))) return failure;
            }
            return 0;
        }
    }

    const bool tryDedupSet = !asof && !multiplicity && cfg.equal == cfg.stride && cfg.builds > 32u &&
                             (semi || (mark && cfg.stride == 1u)) &&
                             (allowFastVariant ||
                              (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BUILD_DEDUP));
    if (tryDedupSet) {
        Wide cap = std::bit_ceil(std::min<Wide>(Wide(cfg.builds) * 2ull, 1ull << 24));
        cap = std::max<Wide>(cap, 1024ull);
        for (int attempt = 0; attempt < 2; ++attempt) {
            Buf ht;
            if (!ht.alloc(cap * 4ull)) break;
            cfg.bucketMask = Word(cap - 1ull);
            {
                m8::BatchScope batch;
                if (attempt == 0) {
                    int rc = keys.encode(cfg.builds, cfg.probes, failure);
                    if (rc) return rc;
                }
                if (!m8::fillZero(ht.ptr, cap * 4ull) || !m8::fillZero(status.ptr, 16)) return failure;
                if (!dispatch("js_build_dedup", cfg.builds, {keys.packed.ptr, keys.chars.ptr, ht.ptr, status.ptr},
                              &cfg, sizeof(cfg))) return failure;
            }
            if (m8::hasPendingWork() && !m8::flush()) return failure;
            if (status.words()[2] != 0u) {
                Wide nextCap = std::bit_ceil(Wide(cfg.builds) * 2ull);
                if (attempt == 0 && nextCap > cap && nextCap <= (1ull << 26)) { cap = nextCap; continue; }
                break;
            }
            cfg.emit = 0;
            {
                m8::BatchScope batch;
                if (cfg.probes && !dispatch("js_probe_dedup", cfg.probes,
                    {keys.packed.ptr, keys.chars.ptr, ht.ptr, probeMaskPtr, counts.ptr, offsets.ptr,
                     nullptr, nullptr, mark ? out->d_mark_values_out : nullptr, status.ptr},
                    &cfg, sizeof(cfg))) return failure;
                if (mark) {
                    if (out->d_mark_valid_bits_out && !dispatch("js_mask", (cfg.probes + 63) / 64,
                        {counts.ptr, out->d_mark_valid_bits_out}, &cfg.probes, sizeof(Word))) return failure;
                } else {
                    if (mask && out->d_mark_valid_bits_out && !dispatch("js_mask", (cfg.probes + 63) / 64,
                        {counts.ptr, out->d_mark_valid_bits_out}, &cfg.probes, sizeof(Word))) return failure;
                    if (cfg.probes && !scan(counts.ptr, offsets.ptr, cfg.probes)) return failure;
                }
            }
            if (m8::hasPendingWork() && !m8::flush()) return failure;
            if (mark) { out->out_match_count = cfg.probes; return 0; }
            out->out_match_count = cfg.probes ? (offsets.wide()[cfg.probes - 1] + counts.wide()[cfg.probes - 1]) : 0ull;
            if (mask || !out->out_match_count) return 0;
            if (out->out_match_count > out->capacity_pairs || (plan->max_output_pairs &&
                out->out_match_count > plan->max_output_pairs)) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
            if (!out->d_probe_row_ids_out) return -1;
            cfg.emit = 1;
            {
                m8::BatchScope batch;
                if (!dispatch("js_probe_dedup", cfg.probes,
                    {keys.packed.ptr, keys.chars.ptr, ht.ptr, probeMaskPtr, counts.ptr, offsets.ptr,
                     out->d_probe_row_ids_out, out->d_build_row_ids_out, nullptr, status.ptr},
                    &cfg, sizeof(cfg))) return failure;
            }
            return 0;
        }
    }

    auto run = [&]() {
        if (cfg.probes && !dispatch("js_probe", cfg.probes, {keys.packed.ptr, keys.chars.ptr, heads.ptr, links.ptr,
            ids.ptr, probeMaskPtr, counts.ptr, offsets.ptr, matched.ptr,
            cfg.emit ? out->d_probe_row_ids_out : nullptr, cfg.emit ? out->d_build_row_ids_out : nullptr,
            mark ? out->d_mark_values_out : nullptr, status.ptr, multiplicity}, &cfg, sizeof(cfg))) return false;
        return !outer || !size || dispatch("js_outer", cfg.builds, {matched.ptr, counts.ptr, offsets.ptr,
            out->d_probe_row_ids_out, out->d_build_row_ids_out}, &cfg, sizeof(cfg));
    };
    {
        m8::BatchScope batch;
        int rc = keys.encode(cfg.builds, cfg.probes, failure);
        if (rc) return rc;
        if (!m8::fillZero(status.ptr, 16)) return failure;
        if (outer && size && !m8::fillZero(matched.ptr, size)) return failure;
        if (cfg.variant == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED && size) {
            auto partition = [&](Word count, Word start, Buf &hashes, Buf &order) -> int {
                if (!count) return 0;
                const Wide bytes = Wide(count) * 4;
                Buf digits, sequence;
                if (!digits.alloc(bytes) || !sequence.alloc(bytes) || !hashes.alloc(bytes) || !order.alloc(bytes)) return -4;
                Word args[] = {start, cfg.stride, cfg.radixBits};
                if (!dispatch("js_partition", count, {keys.packed.ptr, keys.chars.ptr, digits.ptr, sequence.ptr},
                              args, sizeof(args))) return failure;
                auto src = wideCol(digits.ptr, count), dst = wideCol(hashes.ptr, count);
                src.dtype = dst.dtype = TENZZA_DTYPE_U32;
                return tenzza_prim_radix_sort(&src, sequence.words(), 0, &dst, order.words(), 0) ? failure : 0;
            };
            Buf probeHashes;
            rc = partition(cfg.builds, 0, heads, ids);
            if (!rc) rc = partition(cfg.probes, cfg.builds, probeHashes, links);
            if (rc) return rc;
        } else if (useHash) {
            if (cfg.variant == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM &&
                !m8::fillZero(ids.ptr, ((cfg.builds + 31) / 32) * 64ull)) return failure;
            if (!m8::fillZero(heads.ptr, hashSlots * 4ull)) return failure;
            if (!dispatch("js_build", cfg.builds, {keys.packed.ptr, keys.chars.ptr, heads.ptr, links.ptr,
                          ids.ptr, status.ptr}, &cfg, sizeof(cfg))) return failure;
        } else if (cfg.variant >= 7 && size) {
            if (!dispatch("js_sequence", cfg.builds, {ids.ptr})) return failure;
            rc = keys.sort(ids, cfg.builds, cfg.equal + 1, nullptr, failure);
            if (rc) return rc;
        }
        if (!run()) return failure;
        if (!multiplicity && !mark) {
            if (mask && out->d_mark_valid_bits_out && !dispatch("js_mask", (cfg.probes + 63) / 64,
                {counts.ptr, out->d_mark_valid_bits_out}, &cfg.probes, sizeof(Word))) return failure;
            if (!scan(counts.ptr, offsets.ptr, rows)) return failure;
        } else if (mark && out->d_mark_valid_bits_out) {
            if (!dispatch("js_mask", (cfg.probes + 63) / 64,
                {counts.ptr, out->d_mark_valid_bits_out}, &cfg.probes, sizeof(Word))) return failure;
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return failure;
    if (status.words()[0]) return TENZZA_JOIN_SINGLE_MULTI_MATCH;
    out->bloom_pruned_rows = status.words()[2];
    out->max_chain_len_observed = status.words()[1];
    if (cfg.variant == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED && cfg.builds > 0u &&
        cfg.builds <= 65536u && heads.ptr) {
        const Word *bh = heads.words();
        Word run = 1u, bestRun = 1u;
        for (Word i = 1u; i < cfg.builds; ++i) {
            if (bh[i] == bh[i - 1u]) { if (++run > bestRun) bestRun = run; }
            else run = 1u;
        }
        if (bestRun > out->max_chain_len_observed) out->max_chain_len_observed = bestRun;
    }
    if (multiplicity) {
        for (Word row = 0; row < cfg.probes; ++row) {
            Wide &hits = counts.wide()[row];
            if (hits && multiplicity[row] > Wide(INT32_MAX) / hits) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
            hits *= multiplicity[row];
            if (!finalStage) multiplicity[row] = hits;
        }
        if (!finalStage) return 0;
        if (!scan(counts.ptr, offsets.ptr, rows)) return failure;
        if (m8::hasPendingWork() && !m8::flush()) return failure;
    }
    if (mark) { out->out_match_count = cfg.probes; return 0; }
    out->out_match_count = offsets.wide()[rows - 1] + counts.wide()[rows - 1];
    if (mask || !out->out_match_count) return 0;
    if (out->out_match_count > out->capacity_pairs || (plan->max_output_pairs &&
        out->out_match_count > plan->max_output_pairs)) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    if (!out->d_probe_row_ids_out || (!semi && !out->d_build_row_ids_out)) return -1;
    cfg.emit = 1;
    {
        m8::BatchScope batch;
        if (!run()) return failure;
    }
    if (out->d_probe_row_ids_out && !outer) m8::markValidRowIds(out->d_probe_row_ids_out, out->out_match_count, cfg.probes);
    if (!semi && out->d_build_row_ids_out && cfg.kind == TENZZA_JOIN_INNER)
        m8::markValidRowIds(out->d_build_row_ids_out, out->out_match_count, cfg.builds);
    return 0;
}
}

extern "C" Word tenzza_join_abi_version() { return TENZZA_JOIN_ABI_VERSION; }
extern "C" Word tenzza_sort_abi_version() { return TENZZA_SORT_ABI_VERSION; }

extern "C" int32_t tenzza_join_chained_probe(const Table *builds, Word stages, const Table *probe,
        const Plan *plans, Result *out, int32_t dev) {
    if (dev || !builds || !stages || stages > 8 || !probe || !plans || !out || probe->row_count > INT32_MAX) return -1;
    if (plans[stages - 1u].enable_zero_mat_agg_sink) {
        if (!plans[stages - 1u].chained_agg_plan_or_null || !out->chained_agg_result_or_null) return -1;
        return m8::evalZeroMatJoinAgg(builds, stages, probe, plans, out,
                                      plans[stages - 1u].chained_agg_plan_or_null,
                                      out->chained_agg_result_or_null);
    }
    if (stages == 1) return join(builds, probe, plans, out, dev, false);
    bool isSnowflake = false;
    for (Word idx = 0; idx < stages; ++idx) {
        const auto &plan = plans[idx];
        if (plan.join_kind == TENZZA_JOIN_RIGHT || plan.join_kind == TENZZA_JOIN_FULL ||
            plan.join_kind == TENZZA_JOIN_MARK || (plan.plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT)) return -2;
        if (!plan.keys || plan.num_keys > 16) return -1;
        for (Word slot = 0; slot < plan.num_keys; ++slot)
            if (plan.keys[slot].probe_col_idx >= probe->num_cols) isSnowflake = true;
    }
    if (!isSnowflake) {
        Buf multiplicity;
        if (!multiplicity.alloc(probe->row_count * 8)) return -4;
        if (probe->row_count) std::fill_n(multiplicity.wide(), probe->row_count, Wide(1));
        for (Word idx = 0; idx < stages; ++idx) {
            int rc = join(builds + idx, probe, &plans[idx], out, dev, false, multiplicity.wide(), idx + 1 == stages);
            if (rc) return rc;
        }
        return 0;
    }
    // Snowflake multi-stage chaining: stage s probes against concatenated [probe, build_0, ..., build_{s-1}].
    std::vector<TenzzaColumnView> curCols(probe->cols, probe->cols + probe->num_cols);
    uint64_t curRows = probe->row_count;
    std::vector<std::unique_ptr<Buf>> ownedBufs;
    Buf curOrigProbeIds;
    if (curRows) {
        if (!curOrigProbeIds.alloc(curRows * 4)) return -4;
        for (uint64_t r = 0; r < curRows; ++r) static_cast<int32_t *>(curOrigProbeIds.ptr)[r] = int32_t(r);
    }
    auto gatherFlatCol = [&](const TenzzaColumnView &src, const int32_t *rids, uint64_t n, uint8_t allowNull, TenzzaColumnView &dst) -> int {
        dst = {};
        dst.dtype = src.dtype;
        dst.storage_kind = TENZZA_STORAGE_FLAT;
        dst.row_count = n;
        if (!n) return 0;
        if (src.dtype == TENZZA_DTYPE_VARCHAR) {
            auto bOffs = std::make_unique<Buf>(), bLens = std::make_unique<Buf>(), bVal = std::make_unique<Buf>();
            if (!bOffs->alloc((n + 1) * 4) || !bLens->alloc(n * 4) || !bVal->alloc(((n + 63) / 64) * 8)) return -4;
            dst.d_offs = bOffs->words();
            dst.d_lens = bLens->words();
            dst.d_valid_bits = bVal->wide();
            int gr = tenzza_prim_gather(&src, rids, n, allowNull, &dst, dev);
            if (gr) return -3;
            if (dst.byte_count) {
                auto bData = std::make_unique<Buf>();
                if (!bData->alloc(dst.byte_count)) return -4;
                dst.d_data = bData->ptr;
                gr = tenzza_prim_gather(&src, rids, n, allowNull, &dst, dev);
                if (gr) return -3;
                ownedBufs.push_back(std::move(bData));
            }
            ownedBufs.push_back(std::move(bOffs));
            ownedBufs.push_back(std::move(bLens));
            ownedBufs.push_back(std::move(bVal));
            return 0;
        }
        static constexpr size_t kW[] = {1,2,4,8,1,2,4,8,4,8,1,0,16};
        size_t w = (src.dtype <= TENZZA_DTYPE_I128) ? kW[src.dtype] : 0;
        if (!w) return -2;
        auto bData = std::make_unique<Buf>(), bVal = std::make_unique<Buf>();
        if (!bData->alloc(n * w) || !bVal->alloc(((n + 63) / 64) * 8)) return -4;
        dst.d_data = bData->ptr;
        dst.d_valid_bits = bVal->wide();
        int gr = tenzza_prim_gather(&src, rids, n, allowNull, &dst, dev);
        if (gr) return -3;
        ownedBufs.push_back(std::move(bData));
        ownedBufs.push_back(std::move(bVal));
        return 0;
    };
    for (Word idx = 0; idx < stages; ++idx) {
        Table curTbl{};
        curTbl.num_cols = Word(curCols.size());
        curTbl.row_count = curRows;
        curTbl.cols = curCols.data();
        const auto &plan = plans[idx];
        for (Word slot = 0; slot < plan.num_keys; ++slot)
            if (plan.keys[slot].probe_col_idx >= curTbl.num_cols) return -2;
        if (idx + 1 == stages) {
            Buf tmpP, tmpB;
            uint64_t cap = std::max<uint64_t>(out->capacity_pairs, std::max<uint64_t>(curRows, 64));
            Result sr = *out;
            if (!tmpP.alloc(cap * 4) || !tmpB.alloc(cap * 4)) return -4;
            sr.capacity_pairs = cap;
            sr.d_probe_row_ids_out = static_cast<int32_t *>(tmpP.ptr);
            sr.d_build_row_ids_out = static_cast<int32_t *>(tmpB.ptr);
            int rc = join(builds + idx, &curTbl, &plan, &sr, dev, false);
            if (rc) return rc;
            if (m8::hasPendingWork() && !m8::flush()) return -3;
            out->executed_variant = sr.executed_variant;
            out->max_chain_len_observed = sr.max_chain_len_observed;
            out->bloom_pruned_rows = sr.bloom_pruned_rows;
            out->out_match_count = sr.out_match_count;
            if (sr.out_match_count > out->capacity_pairs) return -3;
            const auto *sp = static_cast<const int32_t *>(tmpP.ptr);
            const auto *sb = static_cast<const int32_t *>(tmpB.ptr);
            const auto *op = static_cast<const int32_t *>(curOrigProbeIds.ptr);
            for (uint64_t m = 0; m < sr.out_match_count; ++m) {
                if (out->d_probe_row_ids_out) out->d_probe_row_ids_out[m] = (sp[m] >= 0 && op) ? op[sp[m]] : -1;
                if (out->d_build_row_ids_out) out->d_build_row_ids_out[m] = sb[m];
            }
            return 0;
        }
        uint64_t cap = std::max<uint64_t>(curRows * 2, 1024);
        Buf mp, mb;
        Result sr{};
        int rc = 0;
        for (;;) {
            if (!mp.alloc(cap * 4) || !mb.alloc(cap * 4)) return -4;
            sr = {};
            sr.capacity_pairs = cap;
            sr.d_probe_row_ids_out = static_cast<int32_t *>(mp.ptr);
            sr.d_build_row_ids_out = static_cast<int32_t *>(mb.ptr);
            rc = join(builds + idx, &curTbl, &plan, &sr, dev, false);
            if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL && sr.out_match_count > cap) {
                cap = sr.out_match_count;
                continue;
            }
            break;
        }
        if (rc) return rc;
        if (m8::hasPendingWork() && !m8::flush()) return -3;
        const uint64_t nextRows = sr.out_match_count;
        const auto *sp = static_cast<const int32_t *>(mp.ptr);
        const auto *sb = static_cast<const int32_t *>(mb.ptr);
        Buf nextOrig;
        if (nextRows) {
            if (!nextOrig.alloc(nextRows * 4)) return -4;
            const auto *op = static_cast<const int32_t *>(curOrigProbeIds.ptr);
            auto *np = static_cast<int32_t *>(nextOrig.ptr);
            for (uint64_t m = 0; m < nextRows; ++m) np[m] = (sp[m] >= 0 && op) ? op[sp[m]] : -1;
        }
        std::vector<TenzzaColumnView> nextCols;
        nextCols.reserve(curCols.size() + builds[idx].num_cols);
        for (const auto &cc : curCols) {
            TenzzaColumnView gc{};
            int gr = gatherFlatCol(cc, sp, nextRows, 1, gc);
            if (gr) return gr;
            nextCols.push_back(gc);
        }
        for (Word bc = 0; bc < builds[idx].num_cols; ++bc) {
            TenzzaColumnView gc{};
            int gr = gatherFlatCol(builds[idx].cols[bc], sb, nextRows, 1, gc);
            if (gr) return gr;
            nextCols.push_back(gc);
        }
        curCols = std::move(nextCols);
        curRows = nextRows;
        std::swap(curOrigProbeIds.ptr, nextOrig.ptr);
    }
    return 0;
}

using Bloom = TenzzaJoinBloomFilterHandle;
static int bloomKeys(Keys &keys, const Table &table, const TenzzaJoinKeySpec *spec, bool insert, Word &safe) {
    for (Word idx = 0; idx < keys.stride; ++idx) {
        const auto &key = spec[idx];
        if (key.cmp_op) return -2;
        if (key.is_not_distinct_from) safe |= 1u << idx;
        int rc = keys.add(idx, table, insert ? key.build_col_idx : key.probe_col_idx,
            insert ? key.build_expr_or_null : key.probe_expr_or_null, key.collation_is_non_binary);
        if (rc) return rc;
    }
    return keys.encode(Word(table.row_count), 0, TENZZA_JOIN_ERR_KERNEL_LAUNCH);
}

extern "C" int32_t tenzza_join_bloom_build(const Table *table, const TenzzaJoinKeySpec *spec,
        Word count, Bloom *out, int32_t dev) {
    if (dev || !table || !spec || !out || !count || count > 16 || table->row_count > INT32_MAX) return -1;
    if (count <= 4u) {
        int drc = m8::tryDirectBloomBuild(*table, spec, count, *out);
        if (drc <= 0) return drc;
    }
    Keys keys(count);
    Word blocks = std::max(1u, (Word(table->row_count) + 31) / 32);
    Word cfg[] = {count, blocks, 1, 0};
    int rc = bloomKeys(keys, *table, spec, true, cfg[3]);
    if (rc) return rc;
    Buf words;
    if (!words.alloc(blocks * 64ull)) return -4;
    std::memset(words.ptr, 0, blocks * 64ull);
    if (table->row_count && !dispatch("js_bloom", table->row_count, {keys.packed.ptr, keys.chars.ptr,
        words.ptr, nullptr, nullptr, nullptr}, cfg, sizeof(cfg))) return -6;
    *out = {};
    out->num_blocks = blocks;
    out->build_row_count = table->row_count;
    if (count == 1 && table->row_count && keys.cols[0].dtype <= TENZZA_DTYPE_I64) {
        const auto &c0 = keys.cols[0];
        if (table->row_count <= 65536ull && c0.storage_kind == TENZZA_STORAGE_FLAT && c0.d_data &&
            !m8::isPtrPending(c0.d_data) && !m8::isPtrPending(c0.d_valid_bits)) {
            int64_t mn = INT64_MAX, mx = INT64_MIN;
            const auto *p = static_cast<const uint8_t *>(c0.d_data);
            const Word n = Word(table->row_count);
            for (Word r = 0u; r < n; ++r) {
                if (!jsHostBit(c0.d_valid_bits, r)) continue;
                int64_t v = 0;
                switch (c0.dtype) {
                    case TENZZA_DTYPE_I8: v = reinterpret_cast<const int8_t *>(p)[r]; break;
                    case TENZZA_DTYPE_I16: { int16_t t; std::memcpy(&t, p + size_t(r) * 2u, 2u); v = t; break; }
                    case TENZZA_DTYPE_I32: { int32_t t; std::memcpy(&t, p + size_t(r) * 4u, 4u); v = t; break; }
                    case TENZZA_DTYPE_I64: { std::memcpy(&v, p + size_t(r) * 8u, 8u); break; }
                    default: break;
                }
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            out->min_i64 = mn;
            out->max_i64 = mx;
            out->has_i64_zonemap = mn <= mx;
        } else {
            Buf bounds;
            Word lanes = std::min(4096u, Word(table->row_count));
            Word params[] = {Word(table->row_count), lanes, 8u << Word(keys.cols[0].dtype)};
            if (!bounds.alloc(16ull * lanes)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            if (!dispatch("js_signed_bounds", lanes, {keys.packed.ptr, bounds.ptr}, params, sizeof(params)))
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            const auto *pairs = static_cast<const int64_t *>(bounds.ptr);
            out->min_i64 = INT64_MAX;
            out->max_i64 = INT64_MIN;
            for (Word lane = 0; lane < lanes; ++lane) {
                out->min_i64 = std::min(out->min_i64, pairs[2 * lane]);
                out->max_i64 = std::max(out->max_i64, pairs[2 * lane + 1]);
            }
            out->has_i64_zonemap = out->min_i64 <= out->max_i64;
        }
    }
    std::swap(out->d_bloom_words, words.ptr);
    return 0;
}

extern "C" int32_t tenzza_join_bloom_destroy(Bloom *handle) {
    if (!handle) return -1;
    if (handle->d_bloom_words && tenzza_device_free(handle->d_bloom_words, handle->device_id)) return -1;
    *handle = {};
    return 0;
}

extern "C" int32_t tenzza_join_bloom_probe_bitmask(const Bloom *handle, const Table *table,
        const TenzzaJoinKeySpec *spec, Word count, const Wide *filter, Wide *mask, Wide *total, int32_t dev) {
    if (total) *total = 0;
    if (dev || !handle || !table || !spec || !count || count > 16 || table->row_count > INT32_MAX ||
        (table->row_count && !mask)) return -1;
    for (Word k = 0; k < count; ++k) {
        if (spec[k].collation_is_non_binary) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
        if (spec[k].cmp_op) return -2;
        if (spec[k].probe_col_idx >= table->num_cols) return -1;
    }
    Word rows = Word(table->row_count);
    if (!rows) return 0;
    if (handle->build_row_count == 0ull) {
        return m8::fillZero(mask, ((rows + 63ull) / 64ull) * 8ull) ? 0 : -6;
    }
    if (!handle->d_bloom_words || !handle->num_blocks || handle->num_blocks > UINT32_MAX / 16) return -1;
    if (count <= 4u) {
        int drc = m8::tryDirectBloomProbeMask(*handle, *table, spec, count, filter, mask, total);
        if (drc <= 0) return drc;
    }
    Keys keys(count);
    Word cfg[] = {count, Word(handle->num_blocks), 0, 0};
    int rc = bloomKeys(keys, *table, spec, false, cfg[3]);
    if (rc) return rc;
    Buf alive, survivors;
    if (!alive.alloc(rows * 8ull) || !survivors.alloc(4)) return -4;
    {
        m8::BatchScope batch;
        if (!m8::fillZero(survivors.ptr, 4) ||
            !dispatch("js_bloom", rows, {keys.packed.ptr, keys.chars.ptr, handle->d_bloom_words,
                filter, alive.ptr, survivors.ptr}, cfg, sizeof(cfg)) ||
            !dispatch("js_mask", (rows + 63) / 64, {alive.ptr, mask}, &rows, sizeof(rows))) return -6;
    }
    if (total) {
        if (m8::hasPendingWork() && !m8::flush()) return -6;
        *total = *survivors.words();
    }
    return 0;
}

extern "C" int32_t tenzza_join_core_eval(const Table *build, const Table *probe, const Plan *plan, Result *out, int32_t dev) {
    if (plan) {
        if (plan->residual_expr_or_null && plan->residual_expr_or_null->collation_is_non_binary) {
            return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
        }
        if (plan->num_keys > 0u && plan->keys) {
            for (Word k = 0u; k < plan->num_keys; ++k) {
                if (plan->keys[k].collation_is_non_binary) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
                if (plan->keys[k].cmp_op != TENZZA_JOIN_CMP_EQ) return TENZZA_JOIN_ERR_UNSUPPORTED;
            }
        }
    }
    return join(build, probe, plan, out, dev, false);
}
extern "C" int32_t tenzza_join_spec_eval(const Table *build, const Table *probe, const Plan *plan, Result *out, int32_t dev) {
    return join(build, probe, plan, out, dev, false);
}
extern "C" int32_t tenzza_join_range_sort_merge(const Table *build, const Table *probe, const Plan *plan, Result *out, int32_t dev) {
    return join(build, probe, plan, out, dev, false);
}
extern "C" int32_t tenzza_join_asof_eval(const Table *build, const Table *probe, const TenzzaAsofJoinPlanDesc *spec,
                                         Result *out, int32_t dev) {
    if (!spec || spec->num_equi_keys > 15 || (spec->num_equi_keys && !spec->equi_keys_or_null) ||
        !spec->asof_cmp_op || spec->asof_cmp_op > 4 || spec->join_kind == TENZZA_JOIN_MARK) return -1;
    TenzzaJoinKeySpec keys[16]{};
    for (Word idx = 0; idx < spec->num_equi_keys; ++idx) {
        keys[idx] = spec->equi_keys_or_null[idx];
        if (keys[idx].cmp_op) return -1;
    }
    auto &range = keys[spec->num_equi_keys];
    range.build_col_idx = spec->build_asof_col_idx;
    range.probe_col_idx = spec->probe_asof_col_idx;
    range.cmp_op = spec->asof_cmp_op;
    range.collation_is_non_binary = spec->collation_is_non_binary;
    Plan plan{};
    plan.num_keys = spec->num_equi_keys + 1;
    plan.keys = keys;
    plan.join_kind = spec->join_kind;
    return join(build, probe, &plan, out, dev, true);
}

extern "C" int32_t tenzza_join_skew_expand_eval(const Word *counts, const Wide *offsets, const int32_t *slots,
        const Word *starts, Wide rows, Wide total, int32_t *probe, int32_t *build, int32_t dev) {
    if (dev || rows > INT32_MAX || total > UINT32_MAX) return -1;
    if (!total) return 0;
    if (!rows || !probe || !build || (!offsets && !counts)) return -1;
    Buf expanded, prefix;
    if (!offsets) {
        if (!expanded.alloc(rows * 8) || !prefix.alloc(rows * 8)) return -4;
        if (!dispatch("js_widen", rows, {counts, expanded.ptr}) || !scan(expanded.ptr, prefix.ptr, rows)) return -6;
        offsets = prefix.wide();
    }
    Word count = Word(rows);
    return dispatch("js_expand", total, {offsets, slots, starts, probe, build}, &count, sizeof(count)) ? 0 : -6;
}

namespace {
struct TopNState {
    Wide prefix;
    Word kRem, nullTarget, doneNull, numBetter, numTies, pad;
};
struct TopNPassCfg {
    Word count, dtype, flags, shift, bits, hasIds, modeRowId, passIdx;
};
static_assert(sizeof(TopNState) == 32 && sizeof(TopNPassCfg) == 32);

bool topNPruneStep(const Col *col, Word flags, bool modeRowId, Word inCount, const void *inIds,
                   Word kRem, Buf &hist, Buf &stBuf, Buf &cntBuf, void *betterOut, void *tieOut,
                   Word &outBetter, Word &outTies) {
    auto *st = static_cast<TopNState *>(stBuf.ptr);
    *st = TopNState{0ull, kRem, 0u, 0u, 0u, 0u, 0u};
    Word numBlocks = std::min<Word>(256u, std::max<Word>(1u, (inCount + 1023u) / 1024u));
    const bool hasNull = !modeRowId && col && col->d_valid_bits != nullptr;
    const int dtype = modeRowId ? TENZZA_DTYPE_U32 : col->dtype;
    const bool is64 = !modeRowId && (dtype == TENZZA_DTYPE_I64 || dtype == TENZZA_DTYPE_U64 || dtype == TENZZA_DTYPE_F64);
    const void *dataPtr = modeRowId ? nullptr : col->d_data;
    const void *validPtr = hasNull ? col->d_valid_bits : nullptr;
    {
        m8::BatchScope batch;
        if (!m8::fillZero(cntBuf.ptr, 8)) return false;
        if (hasNull) {
            TopNPassCfg nc{inCount, Word(dtype), flags, 0, 1, inIds != nullptr, 0, 0};
            if (!m8::dispatchGroups("topn_hist_null", numBlocks, 256, {validPtr, inIds, hist.ptr}, &nc, sizeof(nc)) ||
                !m8::dispatchGroups("topn_pick_null", 1, 256, {hist.ptr, stBuf.ptr})) return false;
        }
        const Word totalBits = is64 ? 64u : 32u;
        Word remBits = totalBits;
        Word passIdx = 0;
        while (remBits > 0) {
            Word b = std::min<Word>(11u, remBits);
            remBits -= b;
            TopNPassCfg pc{inCount, Word(dtype), flags, remBits, b, inIds != nullptr, Word(modeRowId), passIdx++};
            if (!m8::dispatchGroups("topn_hist_11", numBlocks, 256,
                    {dataPtr, validPtr, inIds, hist.ptr, stBuf.ptr}, &pc, sizeof(pc)) ||
                !m8::dispatchGroups("topn_pick_11", 1, 256, {hist.ptr, stBuf.ptr}, &pc, sizeof(pc))) return false;
        }
        TopNPassCfg sc{inCount, Word(dtype), flags, 0, 0, inIds != nullptr, Word(modeRowId), 0};
        if (!m8::dispatchGroups("topn_split", numBlocks, 256,
                {dataPtr, validPtr, inIds, betterOut, tieOut, cntBuf.ptr, stBuf.ptr}, &sc, sizeof(sc))) return false;
    }
    if (m8::hasPendingWork() && !m8::flush()) return false;
    outBetter = cntBuf.words()[0];
    outTies = cntBuf.words()[1];
    return true;
}

bool topNPruneStrStep(const Col *col, Word flags, Word inCount, const void *inIds,
                      Word kRem, Buf &hist, Buf &stBuf, Buf &cntBuf, void *betterOut, void *tieOut,
                      Word &outBetter, Word &outTies) {
    struct TopNStrCfg { Word count, flags, shift, bits, hasIds, isDict, passIdx, pad; };
    auto *st = static_cast<TopNState *>(stBuf.ptr);
    *st = TopNState{0ull, kRem, 0u, 0u, 0u, 0u, 0u};
    Word numBlocks = std::min<Word>(256u, std::max<Word>(1u, (inCount + 1023u) / 1024u));
    const bool isDict = (col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT);
    const bool hasNull = (col->d_valid_bits != nullptr) || isDict;
    const void *dataPtr = col->d_data ? col->d_data : col->d_offs;
    {
        m8::BatchScope batch;
        if (!m8::fillZero(cntBuf.ptr, 8)) return false;
        if (hasNull) {
            TopNStrCfg nc{inCount, flags, 0, 1, inIds != nullptr, Word(isDict), 0, 0};
            if (!m8::dispatchGroups("topn_hist_str_null", numBlocks, 256,
                    {col->d_valid_bits, col->d_dict_codes, col->d_dict_valid_bits, inIds, hist.ptr},
                    &nc, sizeof(nc)) ||
                !m8::dispatchGroups("topn_pick_null", 1, 256, {hist.ptr, stBuf.ptr})) return false;
        }
        Word remBits = 64u, passIdx = 0u;
        while (remBits > 0) {
            Word b = std::min<Word>(11u, remBits);
            remBits -= b;
            TopNStrCfg pc{inCount, flags, remBits, b, inIds != nullptr, Word(isDict), passIdx++, 0};
            TopNPassCfg pickCfg{inCount, TENZZA_DTYPE_U64, flags, remBits, b, inIds != nullptr, 0, pc.passIdx};
            if (!m8::dispatchGroups("topn_hist_str_11", numBlocks, 256,
                    {dataPtr, col->d_offs, col->d_lens, col->d_valid_bits, col->d_dict_codes,
                     col->d_dict_valid_bits, inIds, hist.ptr, stBuf.ptr}, &pc, sizeof(pc)) ||
                !m8::dispatchGroups("topn_pick_11", 1, 256, {hist.ptr, stBuf.ptr}, &pickCfg, sizeof(pickCfg)))
                return false;
        }
        TopNStrCfg sc{inCount, flags, 0, 0, inIds != nullptr, Word(isDict), 0, 0};
        if (!m8::dispatchGroups("topn_split_str", numBlocks, 256,
                {dataPtr, col->d_offs, col->d_lens, col->d_valid_bits, col->d_dict_codes,
                 col->d_dict_valid_bits, inIds, betterOut, tieOut, cntBuf.ptr, stBuf.ptr}, &sc, sizeof(sc)))
            return false;
    }
    if (m8::hasPendingWork() && !m8::flush()) return false;
    outBetter = cntBuf.words()[0];
    outTies = cntBuf.words()[1];
    return true;
}
}

extern "C" int32_t tenzza_sort_multi_key_expr_filtered(const Table *table, const TenzzaSortPlanDesc *plan,
        const TenzzaExprProgramDesc *const *expr, const Wide *filter, Word *output, Wide *count, int32_t dev) {
    if (dev || !table || !plan || !count || !plan->keys || !plan->num_keys || plan->num_keys > 16 ||
        table->row_count > INT32_MAX) return -1;
    *count = 0;
    Wide rows = table->row_count;
    Wide skip = plan->has_limit ? plan->offset_m : 0;
    if (rows <= skip || (plan->has_limit && !plan->limit_k)) return 0;
    Buf ids;
    if (filter) {
        if (!ids.alloc(rows * 4)) return -4;
        if (tenzza_prim_select_nonzero(nullptr, filter, rows, ids.words(), &rows, dev)) return -5;
        if (rows <= skip) return 0;
    }
    if (!output) return -1;
    Keys keys(plan->num_keys);
    for (Word idx = 0; idx < plan->num_keys; ++idx) {
        const auto &key = plan->keys[idx];
        if (key.order_flags > 3) return -1;
        int rc = keys.add(idx, *table, key.col_idx, expr ? expr[idx] : nullptr,
                          key.collation_is_non_binary, key.use_exact_lex_dict);
        if (rc) return rc;
    }
    const Wide kTotal = plan->has_limit ? std::min(rows, skip + plan->limit_k) : rows;
    auto umaSortRows = [&](std::vector<Word> &rowList, Wide outLimit) -> bool {
        bool anyPend = filter && m8::isPtrPending(ids.ptr);
        for (Word s = 0; s < plan->num_keys; ++s) {
            const auto &c = keys.cols[s];
            if (c.dtype == TENZZA_DTYPE_I128) return false;
            if (!anyPend && (m8::isPtrPending(c.d_data) || m8::isPtrPending(c.d_valid_bits) ||
                             m8::isPtrPending(c.d_offs) || m8::isPtrPending(c.d_lens) ||
                             m8::isPtrPending(c.d_dict_codes) || m8::isPtrPending(c.d_dict_valid_bits))) {
                anyPend = true;
            }
        }
        if (anyPend && !m8::flush()) return false;
        auto loadOrd = [](const Col &col, Word r) -> Wide {
            const auto *p = static_cast<const uint8_t *>(col.d_data);
            switch (col.dtype) {
                case TENZZA_DTYPE_I8: return Wide(uint8_t(p[r] ^ 0x80u));
                case TENZZA_DTYPE_I16: { uint16_t v; std::memcpy(&v, p + Wide(r)*2, 2); return Wide(v ^ 0x8000u); }
                case TENZZA_DTYPE_I32: { uint32_t v; std::memcpy(&v, p + Wide(r)*4, 4); return Wide(v ^ 0x80000000u); }
                case TENZZA_DTYPE_I64: { uint64_t v; std::memcpy(&v, p + Wide(r)*8, 8); return v ^ 0x8000000000000000ull; }
                case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return p[r];
                case TENZZA_DTYPE_U16: { uint16_t v; std::memcpy(&v, p + Wide(r)*2, 2); return v; }
                case TENZZA_DTYPE_U32: { uint32_t v; std::memcpy(&v, p + Wide(r)*4, 4); return v; }
                case TENZZA_DTYPE_U64: { uint64_t v; std::memcpy(&v, p + Wide(r)*8, 8); return v; }
                case TENZZA_DTYPE_F32: {
                    uint32_t u; std::memcpy(&u, p + Wide(r)*4, 4);
                    uint32_t mag = u & 0x7fffffffu;
                    if (!mag) return 0x80000000ull;
                    if (mag > 0x7f800000u) return 0xffffffffull;
                    return (u & 0x80000000u) ? (0x7fffffffu - mag) : (0x80000000u + mag);
                }
                case TENZZA_DTYPE_F64: {
                    uint64_t u; std::memcpy(&u, p + Wide(r)*8, 8);
                    uint64_t mag = u & 0x7fffffffffffffffull;
                    if (!mag) return 0x8000000000000000ull;
                    if (mag > 0x7ff0000000000000ull) return ~0ull;
                    return (u & 0x8000000000000000ull) ? (0x7fffffffffffffffull - mag) : (0x8000000000000000ull + mag);
                }
                default: return 0ull;
            }
        };
        auto cmpRowsFrom = [&](Word a, Word b, Word startKey) -> bool {
            for (Word s = startKey; s < plan->num_keys; ++s) {
                const auto &c = keys.cols[s];
                const Word fl = plan->keys[s].order_flags;
                const bool desc = (fl & 1u) != 0u;
                const bool nullsLast = (fl & 2u) != 0u;
                bool va = jsHostBit(c.d_valid_bits, a);
                bool vb = jsHostBit(c.d_valid_bits, b);
                Word ia = a, ib = b;
                if (c.dtype == TENZZA_DTYPE_VARCHAR && c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
                    if (va) { ia = c.d_dict_codes[a]; if (ia == 0xffffffffu || !jsHostBit(c.d_dict_valid_bits, ia)) va = false; }
                    if (vb) { ib = c.d_dict_codes[b]; if (ib == 0xffffffffu || !jsHostBit(c.d_dict_valid_bits, ib)) vb = false; }
                }
                if (va != vb) return nullsLast ? (va && !vb) : (!va && vb);
                if (!va) continue;
                int diff = 0;
                if (c.dtype == TENZZA_DTYPE_VARCHAR) {
                    Word ba = c.d_offs[ia], bb = c.d_offs[ib];
                    Word la = c.d_lens ? c.d_lens[ia] : (c.d_offs[ia + 1] - ba);
                    Word lb = c.d_lens ? c.d_lens[ib] : (c.d_offs[ib + 1] - bb);
                    Word mn = std::min(la, lb);
                    if (mn) diff = std::memcmp(static_cast<const char *>(c.d_data) + ba,
                                               static_cast<const char *>(c.d_data) + bb, mn);
                    if (!diff) diff = (la < lb) ? -1 : (la > lb ? 1 : 0);
                } else {
                    Wide oa = loadOrd(c, ia), ob = loadOrd(c, ib);
                    diff = (oa < ob) ? -1 : (oa > ob ? 1 : 0);
                }
                if (diff != 0) return desc ? (diff > 0) : (diff < 0);
            }
            return a < b;
        };
        if (rowList.size() >= 256u) {
            struct KeyItem { Wide k0, k1; Word r; uint8_t fl; };
            std::vector<KeyItem> items(rowList.size());
            const bool hasK1 = plan->num_keys >= 2u;
            auto extractKey = [&](Word s, Word r, Wide &kv, uint8_t &validBit, uint8_t &exactBit) {
                const auto &c = keys.cols[s];
                bool v = jsHostBit(c.d_valid_bits, r);
                Word idx = r;
                if (c.dtype == TENZZA_DTYPE_VARCHAR && c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && v) {
                    idx = c.d_dict_codes[r];
                    if (idx == 0xffffffffu || !jsHostBit(c.d_dict_valid_bits, idx)) v = false;
                }
                validBit = v ? 1u : 0u;
                exactBit = 0u;
                kv = 0ull;
                if (!v) return;
                if (c.dtype == TENZZA_DTYPE_VARCHAR) {
                    Word b = c.d_offs[idx];
                    Word l = c.d_lens ? c.d_lens[idx] : (c.d_offs[idx + 1] - b);
                    if (l >= 8u) {
                        uint64_t raw = 0;
                        std::memcpy(&raw, static_cast<const char *>(c.d_data) + b, 8u);
                        kv = __builtin_bswap64(raw);
                        exactBit = 1u;
                    }
                } else {
                    kv = loadOrd(c, idx);
                    exactBit = 1u;
                }
            };
            for (size_t i = 0; i < rowList.size(); ++i) {
                Word r = rowList[i];
                uint8_t v0 = 0, e0 = 0, v1 = 0, e1 = 0;
                Wide k0 = 0, k1 = 0;
                extractKey(0u, r, k0, v0, e0);
                if (hasK1) extractKey(1u, r, k1, v1, e1);
                items[i] = {k0, k1, r, uint8_t(v0 | (e0 << 1u) | (v1 << 2u) | (e1 << 3u))};
            }
            const bool d0 = (plan->keys[0].order_flags & 1u) != 0u;
            const bool nl0 = (plan->keys[0].order_flags & 2u) != 0u;
            const bool str0 = keys.cols[0].dtype == TENZZA_DTYPE_VARCHAR;
            const bool d1 = hasK1 && ((plan->keys[1].order_flags & 1u) != 0u);
            const bool nl1 = hasK1 && ((plan->keys[1].order_flags & 2u) != 0u);
            const bool str1 = hasK1 && (keys.cols[1].dtype == TENZZA_DTYPE_VARCHAR);
            auto cmpItem = [&](const KeyItem &a, const KeyItem &b) -> bool {
                uint8_t va = a.fl & 1u, vb = b.fl & 1u;
                if (va != vb) return nl0 ? (va && !vb) : (!va && vb);
                if (va) {
                    if ((a.fl & 2u) && (b.fl & 2u)) {
                        if (a.k0 != b.k0) return d0 ? (a.k0 > b.k0) : (a.k0 < b.k0);
                        if (str0) return cmpRowsFrom(a.r, b.r, 0u);
                    } else {
                        return cmpRowsFrom(a.r, b.r, 0u);
                    }
                }
                if (!hasK1) return a.r < b.r;
                uint8_t va1 = (a.fl >> 2u) & 1u, vb1 = (b.fl >> 2u) & 1u;
                if (va1 != vb1) return nl1 ? (va1 && !vb1) : (!va1 && vb1);
                if (va1) {
                    if ((a.fl & 8u) && (b.fl & 8u)) {
                        if (a.k1 != b.k1) return d1 ? (a.k1 > b.k1) : (a.k1 < b.k1);
                        if (str1) return cmpRowsFrom(a.r, b.r, 1u);
                    } else {
                        return cmpRowsFrom(a.r, b.r, 1u);
                    }
                }
                return plan->num_keys > 2u ? cmpRowsFrom(a.r, b.r, 2u) : (a.r < b.r);
            };
            if (outLimit < items.size()) {
                std::partial_sort(items.begin(), items.begin() + size_t(outLimit), items.end(), cmpItem);
            } else {
                std::sort(items.begin(), items.end(), cmpItem);
            }
            for (size_t i = 0; i < outLimit; ++i) rowList[i] = items[i].r;
        } else {
            auto cmpRows = [&](Word a, Word b) -> bool { return cmpRowsFrom(a, b, 0u); };
            if (outLimit < rowList.size()) {
                std::partial_sort(rowList.begin(), rowList.begin() + size_t(outLimit), rowList.end(), cmpRows);
            } else {
                std::sort(rowList.begin(), rowList.end(), cmpRows);
            }
        }
        return true;
    };
    if (rows <= 32768ull) {
        std::vector<Word> rowList(static_cast<size_t>(rows));
        if (filter) std::memcpy(rowList.data(), ids.words(), size_t(rows) * 4u);
        else for (Word i = 0; i < Word(rows); ++i) rowList[i] = i;
        Wide outN = plan->has_limit ? std::min(plan->limit_k, rows - skip) : rows;
        if (umaSortRows(rowList, plan->has_limit ? (skip + outN) : rows)) {
            *count = outN;
            if (outN) std::memcpy(output, rowList.data() + skip, size_t(outN) * 4u);
            return 0;
        }
    }
    const bool firstKeyPrunable = (keys.cols[0].dtype <= TENZZA_DTYPE_F64 || keys.cols[0].dtype == TENZZA_DTYPE_VARCHAR);
    const bool canTopN = plan->has_limit && kTotal <= 4096ull && rows >= 16384ull && firstKeyPrunable;
    if (canTopN) {
        Buf hist, stBuf, cntBuf, accepted, tieA, tieB;
        if (!hist.alloc(2048 * 4) || !stBuf.alloc(sizeof(TopNState)) || !cntBuf.alloc(8) ||
            !accepted.alloc(kTotal * 4) || !tieA.alloc(rows * 4) || !tieB.alloc(rows * 4)) return -4;
        std::memset(hist.ptr, 0, 2048 * 4);
        Word accCount = 0;
        Word kRem = Word(kTotal);
        Word tieCount = Word(rows);
        void *curTie = filter ? ids.ptr : nullptr;
        void *altTie = tieA.ptr;
        bool ok = true;
        bool exactNumericExhausted = true;
        for (Word slot = 0; slot < plan->num_keys && tieCount > kRem && tieCount > 2048u; ++slot) {
            const int dt = keys.cols[slot].dtype;
            Word nBetter = 0, nTies = 0;
            if (dt <= TENZZA_DTYPE_F64) {
                if (!topNPruneStep(&keys.cols[slot], plan->keys[slot].order_flags, false, tieCount, curTie,
                                   kRem, hist, stBuf, cntBuf, accepted.words() + accCount, altTie,
                                   nBetter, nTies)) { ok = false; break; }
            } else if (dt == TENZZA_DTYPE_VARCHAR) {
                exactNumericExhausted = false;
                if (!topNPruneStrStep(&keys.cols[slot], plan->keys[slot].order_flags, tieCount, curTie,
                                      kRem, hist, stBuf, cntBuf, accepted.words() + accCount, altTie,
                                      nBetter, nTies)) { ok = false; break; }
                // Prefix-64 can tie on strings > 8 bytes; stop pruning further keys and let exact UMA sort finish!
                accCount += nBetter;
                kRem = kRem > nBetter ? (kRem - nBetter) : 0u;
                tieCount = nTies;
                curTie = altTie;
                altTie = (altTie == tieA.ptr) ? tieB.ptr : tieA.ptr;
                break;
            } else {
                exactNumericExhausted = false;
                break;
            }
            accCount += nBetter;
            kRem = kRem > nBetter ? (kRem - nBetter) : 0u;
            tieCount = nTies;
            curTie = altTie;
            altTie = (altTie == tieA.ptr) ? tieB.ptr : tieA.ptr;
            if (!kRem || !tieCount) break;
        }
        if (ok && exactNumericExhausted && kRem > 0 && tieCount > kRem && tieCount > 2048u) {
            bool allNumeric = true;
            for (Word s = 0; s < plan->num_keys; ++s) if (keys.cols[s].dtype > TENZZA_DTYPE_F64) allNumeric = false;
            if (allNumeric) {
                Word nBetter = 0, nTies = 0;
                if (topNPruneStep(nullptr, 0u, true, tieCount, curTie, kRem, hist, stBuf, cntBuf,
                                  accepted.words() + accCount, altTie, nBetter, nTies)) {
                    accCount += nBetter;
                    kRem = kRem > nBetter ? (kRem - nBetter) : 0u;
                    tieCount = nTies;
                    curTie = altTie;
                } else {
                    ok = false;
                }
            }
        }
        if (ok && Wide(accCount) + tieCount <= 32768ull) {
            Word candCount = accCount + tieCount;
            std::vector<Word> rowList(candCount);
            if (accCount) std::memcpy(rowList.data(), accepted.words(), accCount * 4ull);
            if (tieCount && curTie) std::memcpy(rowList.data() + accCount, curTie, tieCount * 4ull);
            Wide outN = std::min(plan->limit_k, Wide(candCount) - skip);
            if (umaSortRows(rowList, skip + outN)) {
                *count = outN;
                if (outN) std::memcpy(output, rowList.data() + skip, size_t(outN) * 4u);
                return 0;
            }
        }
        if (false && ok && Wide(accCount) + tieCount <= 4096ull) {
            Word candCount = accCount + tieCount;
            Buf candIds;
            if (!candIds.alloc(std::max<Word>(1u, candCount) * 4ull)) return -4;
            if (accCount) std::memcpy(candIds.words(), accepted.words(), accCount * 4ull);
            if (tieCount && curTie) std::memcpy(candIds.words() + accCount, curTie, tieCount * 4ull);
            std::sort(candIds.words(), candIds.words() + candCount);
            // Gather ONLY the tiny candidate subset and sort them!
            Table subTable = *table;
            subTable.row_count = candCount;
            Col subCols[16]{};
            Buf subData[16], subValid[16], subOffs[16], subLens[16];
            bool gatheredOk = true;
            {
                m8::BatchScope batch;
                for (Word s = 0; s < plan->num_keys; ++s) {
                    const auto &srcCol = keys.cols[s];
                    subCols[s] = {};
                    subCols[s].dtype = srcCol.dtype;
                    subCols[s].row_count = candCount;
                    if (srcCol.dtype == TENZZA_DTYPE_VARCHAR) {
                        gatheredOk = false;
                        break;
                    }
                    Wide w = srcCol.dtype == TENZZA_DTYPE_I128 ? 16ull :
                             srcCol.dtype == TENZZA_DTYPE_F32 ? 4ull :
                             srcCol.dtype == TENZZA_DTYPE_F64 ? 8ull :
                             srcCol.dtype == TENZZA_DTYPE_BOOL ? 1ull : (1ull << (srcCol.dtype & 3));
                    if (!subData[s].alloc(std::max<Wide>(1ull, candCount * w))) return -4;
                    subCols[s].d_data = subData[s].ptr;
                    if (srcCol.d_valid_bits) {
                        if (!subValid[s].alloc(((candCount + 63ull) / 64) * 8)) return -4;
                        subCols[s].d_valid_bits = subValid[s].wide();
                    }
                    if (tenzza_prim_gather(&srcCol, reinterpret_cast<const int32_t *>(candIds.words()),
                                           candCount, 0, &subCols[s], 0)) { gatheredOk = false; break; }
                }
            }
            if (gatheredOk) {
                Keys subKeys(plan->num_keys);
                subTable.cols = subCols;
                subTable.num_cols = plan->num_keys;
                for (Word s = 0; s < plan->num_keys; ++s) {
                    int rc = subKeys.add(s, subTable, s, nullptr, false, false);
                    if (rc) return rc;
                }
                Buf subOrder;
                if (!subOrder.alloc(std::max<Word>(1u, candCount) * 4ull)) return -4;
                for (Word i = 0; i < candCount; ++i) subOrder.words()[i] = i;
                {
                    m8::BatchScope batch;
                    int rc = subKeys.encode(candCount, 0, TENZZA_SORT_ERR_KERNEL_LAUNCH);
                    if (rc) return rc;
                    rc = subKeys.sort(subOrder, candCount, plan->num_keys, plan->keys, TENZZA_SORT_ERR_KERNEL_LAUNCH);
                    if (rc) return rc;
                }
                if (m8::hasPendingWork() && !m8::flush()) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                // Map subOrder back to original row IDs, preserving stable tiebreak on original row ID!
                // Wait: subKeys.sort broke ties by subOrder index [0..candCount-1], so pre-sorting candIds ascending
                // ensures subOrder tiebreak == original row_id tiebreak!
                // Wait: let's guarantee exact stable tiebreak by sorting candIds ascending BEFORE gather!
                *count = std::min(plan->limit_k, Wide(candCount) - skip);
                for (Wide i = 0; i < *count; ++i) output[i] = candIds.words()[subOrder.words()[skip + i]];
                return 0;
            }
        }
    }
    if (!filter) {
        if (!ids.alloc(rows * 4)) return -4;
        if (!dispatch("js_sequence", rows, {ids.ptr})) return -5;
    }
    {
        m8::BatchScope batch;
        int rc = keys.encode(Word(table->row_count), 0, TENZZA_SORT_ERR_KERNEL_LAUNCH);
        if (rc) return rc;
        rc = keys.sort(ids, Word(rows), plan->num_keys, plan->keys, TENZZA_SORT_ERR_KERNEL_LAUNCH);
        if (rc) return rc;
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    *count = plan->has_limit ? std::min(plan->limit_k, rows - skip) : rows;
    std::memcpy(output, ids.words() + skip, *count * 4);
    return 0;
}
extern "C" int32_t tenzza_sort_multi_key_filtered(const Table *table, const TenzzaSortPlanDesc *plan,
        const Wide *filter, Word *output, Wide *count, int32_t dev) {
    return tenzza_sort_multi_key_expr_filtered(table, plan, nullptr, filter, output, count, dev);
}
extern "C" int32_t tenzza_sort_multi_key(const Table *table, const TenzzaSortPlanDesc *plan,
        Word *output, Wide *count, int32_t dev) {
    return tenzza_sort_multi_key_filtered(table, plan, nullptr, output, count, dev);
}

extern "C" int32_t tenzza_sort_tiny_alu_topn(const Table *input_table,
                                             const TenzzaSortPlanDesc *plan,
                                             const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
                                             const Wide *d_filter_bitmask_or_null,
                                             Word *d_out_row_ids,
                                             Wide *h_out_count,
                                             int32_t device_id) {
    return tenzza_sort_multi_key_expr_filtered(input_table, plan, key_expr_progs_or_null,
                                               d_filter_bitmask_or_null, d_out_row_ids,
                                               h_out_count, device_id);
}


