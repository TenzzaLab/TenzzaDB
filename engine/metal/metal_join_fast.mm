#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_join_api.h"
#include <memory>
#include <vector>
#include "tenzza_primitives_api.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>

namespace {
using Column = TenzzaColumnView;
using U32 = uint32_t;
using U64 = uint64_t;

struct JfBuf {
    void *ptr = nullptr;
    JfBuf() = default;
    JfBuf(const JfBuf &) = delete;
    JfBuf &operator=(const JfBuf &) = delete;
    ~JfBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t bytes) {
        if (ptr) { tenzza_device_free(ptr, 0); ptr = nullptr; }
        return !tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) && ptr != nullptr;
    }
    U32 *u32() const { return static_cast<U32 *>(ptr); }
    U64 *u64() const { return static_cast<U64 *>(ptr); }
};

struct JfKeyDesc {
    U64 data, valid, offs, lens, codes, dictValid, indexedIds;
    U32 dtype, isDict, byteCount, baseRows, allowNullId, pad;
};
struct JfCfg {
    U32 builds, probes, stride, kind, bucketMask, emit, nullSafe, flags;
    U32 bloomMask, capOut;
    JfKeyDesc bKeys[4], pKeys[4];
};
static_assert(sizeof(JfKeyDesc) == 80);

inline bool isSupportedScalar(int dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F64) || dt == TENZZA_DTYPE_BOOL;
}
inline size_t scalarWidth(int dt) {
    switch (dt) {
        case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 1u;
        case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
        case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
        case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 8u;
        default: return 0u;
    }
}

bool fillJfKey(const Column &orig, U64 rows, JfKeyDesc &out,
               std::vector<std::shared_ptr<const void>> &pins) {
    out = {};
    const int32_t *savedIdx = orig.d_indexed_row_ids;
    const uint8_t savedAllow = orig.indexed_allow_null_sentinel;
    Column c = orig;
    if (c.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        auto p = m8::pinFixed(c);
        if (!p) return false;
        pins.push_back(std::move(p));
    } else if (c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
               c.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
        auto vp = m8::pinVarchar(c);
        if (!vp) return false;
        m8::fillVarcharView(*vp, c);
        pins.push_back(std::move(vp));
    }
    U64 baseRows = c.row_count;
    if (savedIdx && c.storage_kind == TENZZA_STORAGE_FLAT && c.store_table_rows > baseRows) {
        baseRows = c.store_table_rows;
    }
    if (baseRows > UINT32_MAX) return false;
    out.dtype = U32(c.dtype);
    out.baseRows = U32(baseRows);
    out.allowNullId = savedAllow;
    if (savedIdx && rows) {
        if (!m8::resolveSpan(savedIdx, size_t(rows) * 4u, out.indexedIds)) return false;
    }
    if (c.dtype == TENZZA_DTYPE_VARCHAR) {
        const bool isDict = (c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && c.d_dict_codes != nullptr);
        if (c.storage_kind != TENZZA_STORAGE_FLAT && !isDict) return false;
        if (c.byte_count > UINT32_MAX || !c.d_offs) return false;
        out.isDict = isDict ? 1u : 0u;
        out.byteCount = U32(c.byte_count);
        const U64 elemN = isDict ? U64(c.dict_cardinality) : baseRows;
        if (c.byte_count && !m8::resolveSpan(c.d_data, c.byte_count, out.data)) return false;
        if (elemN && !m8::resolveSpan(c.d_offs, (elemN + (c.d_lens ? 0ull : 1ull)) * 4ull, out.offs)) return false;
        if (c.d_lens && elemN && !m8::resolveSpan(c.d_lens, elemN * 4ull, out.lens)) return false;
        if (isDict && baseRows && !m8::resolveSpan(c.d_dict_codes, baseRows * 4ull, out.codes)) return false;
        if (isDict && c.d_dict_valid_bits && elemN &&
            !m8::resolveSpan(c.d_dict_valid_bits, ((elemN + 63ull) / 64ull) * 8ull, out.dictValid)) return false;
    } else if (isSupportedScalar(c.dtype)) {
        if (c.storage_kind != TENZZA_STORAGE_FLAT) return false;
        size_t w = scalarWidth(c.dtype);
        if (baseRows && !m8::resolveSpan(c.d_data, baseRows * w, out.data)) return false;
    } else {
        return false;
    }
    if (c.d_valid_bits && baseRows &&
        !m8::resolveSpan(c.d_valid_bits, ((baseRows + 63ull) / 64ull) * 8ull, out.valid)) return false;
    return true;
}

bool prefixScanU64(void *src, void *dst, U64 n) {
    if (!n) return true;
    Column in{}, out{};
    in.dtype = out.dtype = TENZZA_DTYPE_U64;
    in.row_count = out.row_count = n;
    in.byte_count = out.byte_count = n * 8ull;
    in.d_data = src;
    out.d_data = dst;
    return tenzza_prim_prefix_sum(&in, nullptr, 1, &out, 0) == 0;
}
} // namespace

namespace m8 {
// Direct zero-encode 1..4-key GPU hash join (numeric + VARCHAR, INNER/LEFT/RIGHT/FULL/SEMI/ANTI/MARK/SINGLE).
// Returns 0 on success, <0 on error, >0 to delegate to fallback path in metal_join_sort.mm.
int tryFastDirectJoin(const TenzzaColumnView *cols, uint32_t stride, uint32_t builds, uint32_t probes,
                      uint32_t kind, uint32_t nullSafe, uint32_t defaultVariant,
                      const void *probeMaskPtr, const TenzzaJoinPlanDesc *plan,
                      TenzzaJoinResultDesc *out) {
    if (stride == 0u || stride > 4u || builds == 0u || probes == 0u) return 1;
    const bool outer = (kind == TENZZA_JOIN_RIGHT || kind == TENZZA_JOIN_FULL);
    const bool semi = (kind == TENZZA_JOIN_SEMI || kind == TENZZA_JOIN_ANTI);
    const bool mark = (kind == TENZZA_JOIN_MARK);
    const bool mask = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    const bool filtered = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK) != 0u;
    if (mark && stride > 1u) return 1; // multi-key MARK 3-valued NULL semantics handled by fallback

    const bool allowHint = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO ||
                            plan->variant_hint == TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST ||
                            plan->variant_hint == TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE ||
                            plan->variant_hint == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED);
    if (!allowHint) return 1;

    // Auto-swap INNER, or LEFT <-> RIGHT when build table is >2x larger than probe table!
    // Never build a giant HT on 1.5M-9M rows just to probe 150K rows!
    const bool canAutoSwap = (kind == TENZZA_JOIN_INNER || kind == TENZZA_JOIN_LEFT || kind == TENZZA_JOIN_RIGHT) &&
                             !mask && !filtered && !mark &&
                             (out->d_probe_row_ids_out != nullptr) && (out->d_build_row_ids_out != nullptr) &&
                             (builds >= 65536u) && (U64(builds) > U64(probes) * 2ull);
    const U32 origBuilds = builds;
    const U32 origProbes = probes;
    const U32 origKind = kind;
    if (canAutoSwap) {
        std::swap(builds, probes);
        if (kind == TENZZA_JOIN_LEFT) kind = TENZZA_JOIN_RIGHT;
        else if (kind == TENZZA_JOIN_RIGHT) kind = TENZZA_JOIN_LEFT;
    }
    const bool effOuter = (kind == TENZZA_JOIN_RIGHT || kind == TENZZA_JOIN_FULL);

    JfCfg cfg{};
    cfg.builds = builds;
    cfg.probes = probes;
    cfg.stride = stride;
    cfg.kind = kind;
    cfg.nullSafe = nullSafe;
    std::vector<std::shared_ptr<const void>> pins;
    pins.reserve(size_t(stride) * 2u);
    for (U32 s = 0u; s < stride; ++s) {
        const auto &bCol = canAutoSwap ? cols[s + stride] : cols[s];
        const auto &pCol = canAutoSwap ? cols[s] : cols[s + stride];
        if (!fillJfKey(bCol, builds, cfg.bKeys[s], pins)) return 1;
        if (!fillJfKey(pCol, probes, cfg.pKeys[s], pins)) return 1;
    }

    const U64 rows = U64(probes) + (effOuter ? U64(builds) : 0ull);
    if (rows > INT32_MAX) return 1;

    // Reverse-Probe SEMI/ANTI with 512 KB L2 Bloom Filter when build cardinality greatly exceeds active filtered probes.
    const bool revSemiMask = semi && mask && !mark && !effOuter && (out->d_mark_valid_bits_out != nullptr);
    const bool revSemiIds = semi && !mask && !mark && !effOuter && (out->d_probe_row_ids_out != nullptr) &&
                            (out->d_build_row_ids_out == nullptr);
    if ((revSemiMask || revSemiIds) && probes > 0u && filtered && probeMaskPtr != nullptr) {
        if (m8::isPtrPending(probeMaskPtr) && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const size_t mWords = (size_t(probes) + 63u) / 64u;
        const auto *pm = static_cast<const U64 *>(probeMaskPtr);
        U64 effProbes = 0ull;
        const size_t fullW = size_t(probes >> 6u);
        for (size_t w = 0u; w < fullW; ++w) effProbes += U64(__builtin_popcountll(pm[w]));
        if (probes & 63u) effProbes += U64(__builtin_popcountll(pm[fullW] & ((1ull << (probes & 63u)) - 1ull)));
        if (effProbes == 0ull) {
            if (revSemiMask && !m8::fillZero(out->d_mark_valid_bits_out, mWords * 8u)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                        ? TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
                                        : int32_t(defaultVariant);
            out->bloom_pruned_rows = 0ull;
            out->max_chain_len_observed = 0u;
            out->out_match_count = 0ull;
            return 0;
        }
        if (U64(builds) > effProbes * 2ull && effProbes <= (1ull << 22) && effProbes * 4ull < U64(probes)) {
            const U32 effN = U32(effProbes);
            const U64 pSlots = std::bit_ceil(std::max<U64>(16ull, effProbes * 2ull));
            constexpr size_t kBloomBytes = 512u * 1024u;
            JfBuf activeRowsBuf, pHeads, pLinks, pBloom, idxMatched, outCntBuf, dummyOut;
            if (!activeRowsBuf.alloc(size_t(effN) * 4u) || !pHeads.alloc(size_t(pSlots) * 4u) ||
                !pLinks.alloc(size_t(effN) * 4u) || !pBloom.alloc(kBloomBytes) ||
                !idxMatched.alloc(size_t(effN) * 4u) || !outCntBuf.alloc(16u) || !dummyOut.alloc(16u)) {
                return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            }
            auto *ar = activeRowsBuf.u32();
            U32 cur = 0u;
            for (size_t w = 0u; w < mWords; ++w) {
                U64 bits = pm[w];
                if (w == fullW && (probes & 63u)) bits &= ((1ull << (probes & 63u)) - 1ull);
                const U32 baseR = U32(w << 6u);
                while (bits) {
                    ar[cur++] = baseR + U32(__builtin_ctzll(bits));
                    bits &= (bits - 1ull);
                }
            }
            JfCfg rcfg = cfg;
            rcfg.probes = effN;
            rcfg.bucketMask = U32(pSlots - 1ull);
            rcfg.capOut = U32(std::min<U64>(out->capacity_pairs, UINT32_MAX));
            rcfg.flags = mask ? 2u : 0u;
            {
                m8::BatchScope batch;
                if (!m8::fillZero(pHeads.ptr, size_t(pSlots) * 4u) ||
                    !m8::fillZero(pBloom.ptr, kBloomBytes) ||
                    !m8::fillZero(idxMatched.ptr, size_t(effN) * 4u) ||
                    !m8::fillZero(outCntBuf.ptr, 16u)) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
                if (revSemiMask && !m8::fillZero(out->d_mark_valid_bits_out, mWords * 8u)) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
                const size_t emitGrid = ((size_t(effN) + 31u) / 32u) * 32u;
                void *dstProbe = revSemiIds ? static_cast<void *>(out->d_probe_row_ids_out) : dummyOut.ptr;
                void *dstMask = revSemiMask ? static_cast<void *>(out->d_mark_valid_bits_out) : dummyOut.ptr;
                if (!m8::dispatch("jf_rev_build_compact_ht", effN,
                                  {activeRowsBuf.ptr, pHeads.ptr, pLinks.ptr, pBloom.ptr}, &rcfg, sizeof(rcfg)) ||
                    !m8::dispatch("jf_rev_scan_compact_semi_anti", builds,
                                  {activeRowsBuf.ptr, pHeads.ptr, pLinks.ptr, pBloom.ptr, idxMatched.ptr},
                                  &rcfg, sizeof(rcfg)) ||
                    !m8::dispatch("jf_rev_emit_compact_semi_anti", emitGrid,
                                  {activeRowsBuf.ptr, idxMatched.ptr, outCntBuf.ptr, dstProbe, dstMask},
                                  &rcfg, sizeof(rcfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
            if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                        ? TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
                                        : int32_t(defaultVariant);
            out->bloom_pruned_rows = 0ull;
            out->max_chain_len_observed = 1u;
            out->out_match_count = *outCntBuf.u32();
            if (revSemiIds && (out->out_match_count > out->capacity_pairs ||
                (plan->max_output_pairs && out->out_match_count > plan->max_output_pairs))) {
                return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
            }
            if (revSemiIds && out->out_match_count > 0ull) {
                m8::markValidRowIds(out->d_probe_row_ids_out, out->out_match_count, probes);
            }
            return 0;
        }
    }
    if ((revSemiMask || revSemiIds) && probes > 0u && U64(builds) > U64(probes) * 2ull && probes <= (1u << 22)) {
        const U64 pSlots = std::bit_ceil(std::max<U64>(16ull, U64(probes) * 2ull));
        constexpr size_t kBloomBytes = 512u * 1024u;
        JfBuf pHeads, pLinks, pBloom, pMatched, outCntBuf, inMaskCopy, dummyOut;
        const size_t mWords = (size_t(probes) + 63u) / 64u;
        if (!pHeads.alloc(size_t(pSlots) * 4u) || !pLinks.alloc(size_t(probes) * 4u) ||
            !pBloom.alloc(kBloomBytes) || !pMatched.alloc(size_t(probes) * 4u) ||
            !outCntBuf.alloc(16u) || !dummyOut.alloc(16u) ||
            (filtered && mask && !inMaskCopy.alloc(mWords * 8u))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        cfg.bucketMask = U32(pSlots - 1ull);
        cfg.capOut = U32(std::min<U64>(out->capacity_pairs, UINT32_MAX));
        cfg.flags = (filtered ? 1u : 0u) | (mask ? 2u : 0u);
        const void *effInMask = filtered ? (mask ? inMaskCopy.ptr : probeMaskPtr) : pHeads.ptr;
        if (filtered && mask) {
            if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            std::memcpy(inMaskCopy.ptr, probeMaskPtr, mWords * 8u);
        }
        {
            m8::BatchScope batch;
            if (!m8::fillZero(pHeads.ptr, size_t(pSlots) * 4u) ||
                !m8::fillZero(pBloom.ptr, kBloomBytes) ||
                !m8::fillZero(pMatched.ptr, size_t(probes) * 4u) ||
                !m8::fillZero(outCntBuf.ptr, 16u)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            const size_t emitGrid = mask ? (mWords * 64u) : (((size_t(probes) + 31u) / 32u) * 32u);
            void *dstProbe = revSemiIds ? static_cast<void *>(out->d_probe_row_ids_out) : dummyOut.ptr;
            void *dstMask = revSemiMask ? static_cast<void *>(out->d_mark_valid_bits_out) : dummyOut.ptr;
            if (!m8::dispatch("jf_rev_build_probe_ht", probes,
                              {pHeads.ptr, pLinks.ptr, pBloom.ptr, effInMask}, &cfg, sizeof(cfg)) ||
                !m8::dispatch("jf_rev_scan_build_semi_anti", builds,
                              {pHeads.ptr, pLinks.ptr, pBloom.ptr, pMatched.ptr}, &cfg, sizeof(cfg)) ||
                !m8::dispatch("jf_rev_emit_semi_anti", emitGrid,
                              {pMatched.ptr, effInMask, outCntBuf.ptr, dstProbe, dstMask}, &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                    ? TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
                                    : int32_t(defaultVariant);
        out->bloom_pruned_rows = 0ull;
        out->max_chain_len_observed = 1u;
        out->out_match_count = *outCntBuf.u32();
        if (revSemiIds && (out->out_match_count > out->capacity_pairs ||
            (plan->max_output_pairs && out->out_match_count > plan->max_output_pairs))) {
            return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        }
        if (revSemiIds && out->out_match_count > 0ull) {
            m8::markValidRowIds(out->d_probe_row_ids_out, out->out_match_count, probes);
        }
        return 0;
    }

    const bool useDedup = (semi || mark) && (builds <= (1u << 23));
    const U64 slots = std::bit_ceil(std::max<U64>(16ull, U64(builds) * (useDedup ? 4ull : 2ull)));
    if (slots > (1ull << 25)) return 1;

    const bool semiDirect = semi && !mask && !mark && !effOuter && (out->d_probe_row_ids_out != nullptr) && (out->d_build_row_ids_out == nullptr);
    const bool maskDirect = mask && !mark && !effOuter && (semi || kind == TENZZA_JOIN_INNER) &&
                            (out->d_mark_valid_bits_out != nullptr);
    const bool pairDirect = (kind == TENZZA_JOIN_INNER || kind == TENZZA_JOIN_LEFT || kind == TENZZA_JOIN_RIGHT) &&
                            !mask && !mark &&
                            (out->d_probe_row_ids_out != nullptr) && (out->d_build_row_ids_out != nullptr) &&
                            (probes >= 16384u);
    const bool markDirect = mark && !mask && !effOuter && (out->d_mark_values_out != nullptr);
    const bool directMode = semiDirect || pairDirect || maskDirect || markDirect;
    const bool useBloom = (builds > 0u && builds <= 4194304u && probes >= 32768u);
    const U32 bloomBits = useBloom
                              ? (builds <= 4096u ? 32768u
                                 : (builds <= 262144u ? 2097152u
                                    : (builds <= 1048576u ? 8388608u : 33554432u)))
                              : 0u;
    const size_t bloomBytes = useBloom ? size_t(bloomBits >> 3u) : 0u;
    const bool useLenMask = directMode && (stride == 1u) && (cfg.bKeys[0].dtype == TENZZA_DTYPE_VARCHAR) &&
                            (cfg.nullSafe == 0u) && (builds > 0u);

    if (pairDirect && kind == TENZZA_JOIN_INNER && builds == 0u) {
        out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                    ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST : int32_t(defaultVariant);
        out->bloom_pruned_rows = 0ull;
        out->max_chain_len_observed = 0u;
        out->out_match_count = 0ull;
        return 0;
    }

    const size_t bMatchedBytes = (pairDirect && kind == TENZZA_JOIN_RIGHT)
                                     ? (((size_t(builds) + 31u) / 32u) * 4u)
                                     : (effOuter ? size_t(builds) * 4u : 0u);

    // Fast 8-Byte Inline Unique-Key HT for 1-key scalar pairDirect joins (e.g. customer 1.5M -> 16MB 100% L2-resident!).
    // Runs BEFORE allocating heads/links/bTag/bloomBuf (saving 32+ MB of dead allocations!).
    if (pairDirect && stride == 1u && nullSafe == 0u && builds >= 16384u && builds <= 2097152u &&
        U64(probes) >= U64(builds) * 3ull) {
        const U32 kdt0 = cfg.bKeys[0].dtype;
        const bool isScalar32Pk = (kdt0 == TENZZA_DTYPE_I8 || kdt0 == TENZZA_DTYPE_I16 || kdt0 == TENZZA_DTYPE_I32 ||
                                   kdt0 == TENZZA_DTYPE_I64 || kdt0 == TENZZA_DTYPE_U8 || kdt0 == TENZZA_DTYPE_U16 ||
                                   kdt0 == TENZZA_DTYPE_U32 || kdt0 == TENZZA_DTYPE_U64 || kdt0 == TENZZA_DTYPE_BOOL);
        if (isScalar32Pk) {
            const bool isRight = (kind == TENZZA_JOIN_RIGHT);
            // 1.25x sizing keeps 1.5M builds in 2M slots (16 MB = fits 100% in Apple M5 16 MB L2!)
            const U32 pkCap = U32(std::bit_ceil(std::max<U64>(64ull, (U64(builds) * 5ull) / 4ull)));
            JfBuf pkHt, pkStatus, pkOutCnt, pkBMatched;
            if (pkHt.alloc(size_t(pkCap) * 8u) && pkStatus.alloc(24u) && pkOutCnt.alloc(8u) &&
                (!isRight || !bMatchedBytes || pkBMatched.alloc(bMatchedBytes))) {
                void *dstProbeIds = canAutoSwap ? static_cast<void *>(out->d_build_row_ids_out)
                                                : static_cast<void *>(out->d_probe_row_ids_out);
                void *dstBuildIds = canAutoSwap ? static_cast<void *>(out->d_probe_row_ids_out)
                                                : static_cast<void *>(out->d_build_row_ids_out);
                JfCfg pcfg = cfg;
                pcfg.bucketMask = pkCap - 1u;
                pcfg.capOut = U32(std::min<U64>(out->capacity_pairs, UINT32_MAX));
                pcfg.flags = (filtered ? 1u : 0u);
                const size_t tgProbes = (size_t(probes) + 255u) / 256u;
                {
                    m8::BatchScope batch;
                    if (!m8::fillZero(pkStatus.ptr, 24u) || !m8::fillZero(pkOutCnt.ptr, 8u) ||
                        (isRight && bMatchedBytes && !m8::fillZero(pkBMatched.ptr, bMatchedBytes)) ||
                        !m8::dispatchRW("jf_init_pk32", pkCap, {pkHt.ptr}, (1u << 0), &pkCap, sizeof(pkCap)) ||
                        !m8::dispatch("jf_build_pk32", builds, {pkHt.ptr, pkStatus.ptr}, &pcfg, sizeof(pcfg)) ||
                        !m8::dispatchGroups("jf_probe_pk32_direct", tgProbes, 256u,
                                            {pkHt.ptr, probeMaskPtr ? probeMaskPtr : pkHt.ptr, pkStatus.ptr,
                                             pkOutCnt.ptr, dstProbeIds, dstBuildIds,
                                             isRight ? pkBMatched.ptr : pkStatus.ptr},
                                            &pcfg, sizeof(pcfg))) {
                        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                    }
                    if (isRight) {
                        const size_t simdBuilds = ((size_t(builds) + 31u) / 32u) * 32u;
                        if (!m8::dispatch("jf_emit_right_unmatched_direct", simdBuilds,
                                          {pkBMatched.ptr, pkOutCnt.ptr, dstProbeIds, dstBuildIds},
                                          &pcfg, sizeof(pcfg))) {
                            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                        }
                    }
                }
                if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                if (pkStatus.u32()[2] == 0u) {
                    out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                                ? TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
                                                : int32_t(defaultVariant);
                    out->bloom_pruned_rows = 0ull;
                    out->max_chain_len_observed = 1u;
                    out->out_match_count = *pkOutCnt.u64();
                    if (out->out_match_count > out->capacity_pairs ||
                        (plan->max_output_pairs && out->out_match_count > plan->max_output_pairs)) {
                        return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
                    }
                    if (out->out_match_count > 0ull) {
                        if (origKind != TENZZA_JOIN_RIGHT) {
                            m8::markValidRowIds(out->d_probe_row_ids_out, out->out_match_count, origProbes);
                        }
                        if (origKind != TENZZA_JOIN_LEFT) {
                            m8::markValidRowIds(out->d_build_row_ids_out, out->out_match_count, origBuilds);
                        }
                    }
                    return 0;
                }
            }
        }
    }
    JfBuf heads, links, bTag, counts, offsets, bMatched, status, bloomBuf, semiOutCnt;
    if (!heads.alloc(size_t(slots) * 4u) ||
        (!useDedup && !links.alloc(size_t(builds) * 4u)) ||
        !bTag.alloc(size_t(useDedup ? slots : builds) * 4u) ||
        (!directMode && (!counts.alloc(size_t(rows) * 8u) || !offsets.alloc(size_t(rows) * 8u))) ||
        (bMatchedBytes && !bMatched.alloc(bMatchedBytes)) ||
        (useBloom && !bloomBuf.alloc(bloomBytes)) ||
        (directMode && !semiOutCnt.alloc(8u)) ||
        !status.alloc(24u)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }

    cfg.bucketMask = U32(slots - 1ull);
    cfg.emit = 0u;
    cfg.bloomMask = useBloom ? (bloomBits - 1u) : 0u;
    cfg.capOut = U32(std::min<U64>(out->capacity_pairs, UINT32_MAX));
    cfg.flags = (filtered ? 1u : 0u) | (mask ? 2u : 0u) | (useDedup ? 4u : 0u) | (effOuter ? 8u : 0u) |
                (useBloom ? 16u : 0u) | (useLenMask ? 32u : 0u);

    if (markDirect) {
        const U32 kdt0 = cfg.bKeys[0].dtype;
        const bool isScalarKey = (stride == 1u) && (nullSafe == 0u) && (cfg.bKeys[0].dtype == cfg.pKeys[0].dtype) &&
                                 (kdt0 == TENZZA_DTYPE_I8 || kdt0 == TENZZA_DTYPE_I16 || kdt0 == TENZZA_DTYPE_I32 ||
                                  kdt0 == TENZZA_DTYPE_I64 || kdt0 == TENZZA_DTYPE_U8 || kdt0 == TENZZA_DTYPE_U16 ||
                                  kdt0 == TENZZA_DTYPE_U32 || kdt0 == TENZZA_DTYPE_U64 || kdt0 == TENZZA_DTYPE_BOOL);
        const auto &bCol0 = cols[0];
        if (isScalarKey && builds > 0u && builds <= 16384u && probes >= 16384u && bCol0.storage_kind == TENZZA_STORAGE_FLAT &&
            !bCol0.d_indexed_row_ids) {
            if ((m8::isPtrPending(bCol0.d_data) || m8::isPtrPending(bCol0.d_valid_bits)) && !m8::flush()) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            const U32 htCap = U32(std::bit_ceil(std::max<U32>(32u, builds * 4u)));
            const U32 htMask = htCap - 1u;
            constexpr U64 kEmpty64 = 0x9e3779b97f4a7c15ull;
            JfBuf inHt64;
            if (inHt64.alloc(size_t(htCap) * 8u)) {
                auto *ht = inHt64.u64();
                for (U32 i = 0u; i < htCap; ++i) ht[i] = kEmpty64;
                U32 hasBuildNull = 0u, hasEmptyKey = 0u;
                auto loadB64 = [&](U32 b) -> U64 {
                    const auto *p = static_cast<const uint8_t *>(bCol0.d_data);
                    switch (kdt0) {
                        case TENZZA_DTYPE_I8: return U64(int64_t(reinterpret_cast<const int8_t *>(p)[b]));
                        case TENZZA_DTYPE_I16: { int16_t v; std::memcpy(&v, p + size_t(b)*2, 2); return U64(int64_t(v)); }
                        case TENZZA_DTYPE_I32: { int32_t v; std::memcpy(&v, p + size_t(b)*4, 4); return U64(int64_t(v)); }
                        case TENZZA_DTYPE_I64: { int64_t v; std::memcpy(&v, p + size_t(b)*8, 8); return U64(v); }
                        case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return p[b];
                        case TENZZA_DTYPE_U16: { uint16_t v; std::memcpy(&v, p + size_t(b)*2, 2); return v; }
                        case TENZZA_DTYPE_U32: { uint32_t v; std::memcpy(&v, p + size_t(b)*4, 4); return v; }
                        case TENZZA_DTYPE_U64: { uint64_t v; std::memcpy(&v, p + size_t(b)*8, 8); return v; }
                        default: return 0ull;
                    }
                };
                for (U32 b = 0u; b < builds; ++b) {
                    if (bCol0.d_valid_bits && (((bCol0.d_valid_bits[b >> 6u] >> (b & 63u)) & 1ull) == 0ull)) {
                        hasBuildNull = 1u;
                        continue;
                    }
                    U64 kv = loadB64(b);
                    if (kv == kEmpty64) { hasEmptyKey = 1u; continue; }
                    U64 h = kv + 0x9e3779b97f4a7c15ull;
                    h = (h ^ (h >> 30u)) * 0xbf58476d1ce4e5b9ull;
                    h = (h ^ (h >> 27u)) * 0x94d049bb133111ebull;
                    h ^= (h >> 31u);
                    U32 sl = U32(h) & htMask;
                    while (ht[sl] != kEmpty64 && ht[sl] != kv) sl = (sl + 1u) & htMask;
                    ht[sl] = kv;
                }
                JfCfg mcfg = cfg;
                mcfg.bucketMask = htMask;
                mcfg.flags = (filtered ? 1u : 0u) | (hasBuildNull ? 64u : 0u) | (hasEmptyKey ? 128u : 0u) |
                             (out->d_mark_valid_bits_out ? 256u : 0u);
                const size_t markThreads = ((size_t(probes) + 63u) / 64u) * 64u;
                if (markThreads > 0u && !m8::dispatch("jf_probe_mark_inline64", markThreads,
                                                      {inHt64.ptr, probeMaskPtr, out->d_mark_values_out,
                                                       out->d_mark_valid_bits_out},
                                                      &mcfg, sizeof(mcfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
                if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                            ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                            : int32_t(defaultVariant);
                out->bloom_pruned_rows = 0ull;
                out->max_chain_len_observed = 1u;
                out->out_match_count = probes;
                return 0;
            }
        }
        {
            m8::BatchScope batch;
            if (!m8::fillZero(status.ptr, 24u) ||
                !m8::fillZero(heads.ptr, size_t(slots) * 4u) ||
                !m8::fillZero(bTag.ptr, size_t(useDedup ? slots : builds) * 4u)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (useBloom && !m8::fillZero(bloomBuf.ptr, bloomBytes)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            if (builds > 0u && !m8::dispatch("jf_build", builds,
                              {heads.ptr, useDedup ? heads.ptr : links.ptr, bTag.ptr, status.ptr,
                               useBloom ? bloomBuf.ptr : nullptr},
                              &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            const size_t markThreads = ((size_t(probes) + 63u) / 64u) * 64u;
            if (markThreads > 0u && !m8::dispatch("jf_probe_mark_direct", markThreads,
                              {heads.ptr, useDedup ? heads.ptr : links.ptr, bTag.ptr, probeMaskPtr,
                               useBloom ? bloomBuf.ptr : nullptr, status.ptr,
                               out->d_mark_values_out, out->d_mark_valid_bits_out},
                              &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        if (useDedup && status.u32()[2] != 0u) return 1;
        out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                    ? (builds <= 4096u ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                                       : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE)
                                    : int32_t(defaultVariant);
        out->bloom_pruned_rows = 0ull;
        out->max_chain_len_observed = 1u;
        out->out_match_count = probes;
        return 0;
    }

    if (maskDirect) {
        const U32 kdt0 = cfg.bKeys[0].dtype;
        const bool isScalar32 = (stride == 1u) && (nullSafe == 0u) &&
                                (kdt0 == TENZZA_DTYPE_I8 || kdt0 == TENZZA_DTYPE_I16 || kdt0 == TENZZA_DTYPE_I32 ||
                                 kdt0 == TENZZA_DTYPE_I64 || kdt0 == TENZZA_DTYPE_U8 || kdt0 == TENZZA_DTYPE_U16 ||
                                 kdt0 == TENZZA_DTYPE_U32 || kdt0 == TENZZA_DTYPE_U64 ||
                                 kdt0 == TENZZA_DTYPE_F32 || kdt0 == TENZZA_DTYPE_BOOL);
        if (useDedup && isScalar32 && builds >= 16384u && probes >= 262144u) {
            constexpr U32 kInlineCap = 65536u;
            JfBuf inHt;
            if (inHt.alloc(size_t(kInlineCap) * 4u)) {
                JfCfg icfg = cfg;
                icfg.bucketMask = kInlineCap - 1u;
                {
                    m8::BatchScope batch;
                    U32 capArg = kInlineCap;
                    if (!m8::fillZero(status.ptr, 24u) || !m8::fillZero(semiOutCnt.ptr, 4u) ||
                        !m8::dispatchRW("jf_init_inline32", kInlineCap, {inHt.ptr}, (1u << 0), &capArg, sizeof(capArg)) ||
                        !m8::dispatch("jf_build_inline32", builds, {inHt.ptr, status.ptr}, &icfg, sizeof(icfg))) {
                        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                    }
                    const size_t maskThreads = ((size_t(probes) + 63u) / 64u) * 64u;
                    if (maskThreads > 0u && !m8::dispatch("jf_probe_mask_inline32", maskThreads,
                                                          {inHt.ptr, probeMaskPtr, status.ptr, semiOutCnt.ptr,
                                                           out->d_mark_valid_bits_out},
                                                          &icfg, sizeof(icfg))) {
                        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                    }
                }
                if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                if (status.u32()[2] == 0u) {
                    out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                                ? TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
                                                : int32_t(defaultVariant);
                    out->bloom_pruned_rows = 0ull;
                    out->max_chain_len_observed = 1u;
                    out->out_match_count = *semiOutCnt.u32();
                    return 0;
                }
            }
        }
        {
            m8::BatchScope batch;
            if (!m8::fillZero(status.ptr, 24u) || !m8::fillZero(semiOutCnt.ptr, 8u) ||
                !m8::fillZero(heads.ptr, size_t(slots) * 4u) ||
                !m8::fillZero(bTag.ptr, size_t(useDedup ? slots : builds) * 4u)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (useBloom && !m8::fillZero(bloomBuf.ptr, bloomBytes)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            if (builds > 0u && !m8::dispatch("jf_build", builds,
                              {heads.ptr, useDedup ? heads.ptr : links.ptr, bTag.ptr, status.ptr,
                               useBloom ? bloomBuf.ptr : nullptr},
                              &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            const size_t maskThreads = ((size_t(probes) + 63u) / 64u) * 64u;
            if (maskThreads > 0u && !m8::dispatch("jf_probe_mask_direct", maskThreads,
                              {heads.ptr, useDedup ? heads.ptr : links.ptr, bTag.ptr, probeMaskPtr,
                               useBloom ? bloomBuf.ptr : nullptr, status.ptr, semiOutCnt.ptr,
                               out->d_mark_valid_bits_out},
                              &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        if (useDedup && status.u32()[2] != 0u) return 1;
        out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                    ? (builds <= 4096u ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                                       : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE)
                                    : int32_t(defaultVariant);
        out->bloom_pruned_rows = 0ull;
        out->max_chain_len_observed = 1u;
        out->out_match_count = *semiOutCnt.u32();
        return 0;
    }

    auto computeMaxChain = [&]() -> U32 {
        if (useDedup || builds == 0u || builds > 4096u || !heads.ptr || !links.ptr) return 1u;
        const U32 *hp = heads.u32();
        const U32 *lp = links.u32();
        U32 best = 1u;
        for (U32 s = 0u; s < slots; ++s) {
            U32 len = 0u;
            for (U32 c = hp[s]; c != 0u; c = lp[c - 1u]) ++len;
            if (len > best) best = len;
        }
        return best;
    };

    if (pairDirect) {
        const bool isRight = (kind == TENZZA_JOIN_RIGHT);
        void *dstProbeIds = canAutoSwap ? static_cast<void *>(out->d_build_row_ids_out)
                                        : static_cast<void *>(out->d_probe_row_ids_out);
        void *dstBuildIds = canAutoSwap ? static_cast<void *>(out->d_probe_row_ids_out)
                                        : static_cast<void *>(out->d_build_row_ids_out);

        auto isIntKey64 = [](U32 dt) {
            return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64 ||
                   dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 ||
                   dt == TENZZA_DTYPE_BOOL;
        };
        auto isIntKey32 = [](U32 dt) {
            return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
                   dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 ||
                   dt == TENZZA_DTYPE_BOOL;
        };
        const bool key64Single = (stride == 1u) && (nullSafe == 0u) &&
                                 isIntKey64(cfg.bKeys[0].dtype) && (cfg.bKeys[0].dtype == cfg.pKeys[0].dtype);
        const bool key64Pair32 = (stride == 2u) && (nullSafe == 0u) &&
                                 isIntKey32(cfg.bKeys[0].dtype) && (cfg.bKeys[0].dtype == cfg.pKeys[0].dtype) &&
                                 isIntKey32(cfg.bKeys[1].dtype) && (cfg.bKeys[1].dtype == cfg.pKeys[1].dtype);
        JfBuf bKey64;
        const bool useKey64 = (builds >= 4096u) && (key64Single || key64Pair32) &&
                              bKey64.alloc(size_t(builds) * 8u);

        {
            m8::BatchScope batch;
            if (!m8::fillZero(status.ptr, 24u) || !m8::fillZero(semiOutCnt.ptr, 8u) ||
                !m8::fillZero(heads.ptr, size_t(slots) * 4u) ||
                (!useKey64 && !m8::fillZero(bTag.ptr, size_t(builds) * 4u))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (isRight && bMatchedBytes && !m8::fillZero(bMatched.ptr, bMatchedBytes)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (useBloom && !m8::fillZero(bloomBuf.ptr, bloomBytes)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            if (useKey64) {
                if (builds > 0u && !m8::dispatch("jf_build_key64", builds,
                                  {heads.ptr, links.ptr, bKey64.ptr,
                                   useBloom ? bloomBuf.ptr : status.ptr},
                                  &cfg, sizeof(cfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
                const size_t simdProbes = ((size_t(probes) + 31u) / 32u) * 32u;
                if (simdProbes > 0u && !m8::dispatch("jf_probe_inner_key64", simdProbes,
                                  {heads.ptr, links.ptr, bKey64.ptr, probeMaskPtr,
                                   useBloom ? bloomBuf.ptr : status.ptr, semiOutCnt.ptr,
                                   dstProbeIds, dstBuildIds, isRight ? bMatched.ptr : status.ptr},
                                  &cfg, sizeof(cfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            } else {
                if (builds > 0u && !m8::dispatch("jf_build", builds,
                                  {heads.ptr, links.ptr, bTag.ptr, status.ptr,
                                   useBloom ? bloomBuf.ptr : nullptr},
                                  &cfg, sizeof(cfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
                const size_t simdProbes = ((size_t(probes) + 31u) / 32u) * 32u;

                if (simdProbes > 0u && !m8::dispatch("jf_probe_inner_direct", simdProbes,
                                  {heads.ptr, links.ptr, bTag.ptr, probeMaskPtr,
                                   useBloom ? bloomBuf.ptr : nullptr, status.ptr, semiOutCnt.ptr,
                                   dstProbeIds, dstBuildIds, isRight ? bMatched.ptr : nullptr},
                                  &cfg, sizeof(cfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
            if (isRight && builds > 0u) {
                const size_t simdBuilds = ((size_t(builds) + 31u) / 32u) * 32u;
                if (!m8::dispatch("jf_emit_right_unmatched_direct", simdBuilds,
                                  {bMatched.ptr, semiOutCnt.ptr, dstProbeIds, dstBuildIds},
                                  &cfg, sizeof(cfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                    ? (builds <= 4096u ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                                       : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE)
                                    : int32_t(defaultVariant);
        out->bloom_pruned_rows = 0ull;
        out->max_chain_len_observed = computeMaxChain();
        out->out_match_count = *semiOutCnt.u64();
        if (out->out_match_count > out->capacity_pairs ||
            (plan->max_output_pairs && out->out_match_count > plan->max_output_pairs)) {
            return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        }
        if (out->out_match_count > 0ull) {
            if (origKind != TENZZA_JOIN_RIGHT) {
                m8::markValidRowIds(out->d_probe_row_ids_out, out->out_match_count, origProbes);
            }
            if (origKind != TENZZA_JOIN_LEFT) {
                m8::markValidRowIds(out->d_build_row_ids_out, out->out_match_count, origBuilds);
            }
        }
        return 0;
    }

    if (semiDirect) {
        // Fast path: L2-resident 64K inline-32-bit-key dedup HT (256 KB total, ZERO build-table derefs!)
        const U32 kdt0 = cfg.bKeys[0].dtype;
        const bool isScalar32 = (stride == 1u) && (nullSafe == 0u) &&
                                (kdt0 == TENZZA_DTYPE_I8 || kdt0 == TENZZA_DTYPE_I16 || kdt0 == TENZZA_DTYPE_I32 ||
                                 kdt0 == TENZZA_DTYPE_I64 || kdt0 == TENZZA_DTYPE_U8 || kdt0 == TENZZA_DTYPE_U16 ||
                                 kdt0 == TENZZA_DTYPE_U32 || kdt0 == TENZZA_DTYPE_U64 ||
                                 kdt0 == TENZZA_DTYPE_F32 || kdt0 == TENZZA_DTYPE_BOOL);
        if (useDedup && isScalar32 && builds >= 16384u && probes >= 262144u) {
            constexpr U32 kInlineCap = 65536u;
            JfBuf inHt;
            if (inHt.alloc(size_t(kInlineCap) * 4u)) {
                JfCfg icfg = cfg;
                icfg.bucketMask = kInlineCap - 1u;
                {
                    m8::BatchScope batch;
                    U32 capArg = kInlineCap;
                    if (!m8::fillZero(status.ptr, 24u) || !m8::fillZero(semiOutCnt.ptr, 4u) ||
                        !m8::dispatchRW("jf_init_inline32", kInlineCap, {inHt.ptr}, (1u << 0), &capArg, sizeof(capArg)) ||
                        !m8::dispatch("jf_build_inline32", builds, {inHt.ptr, status.ptr}, &icfg, sizeof(icfg))) {
                        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                    }
                    const size_t simdProbes = ((size_t(probes) + 31u) / 32u) * 32u;
                    if (!m8::dispatch("jf_probe_semi_inline32", simdProbes,
                                      {inHt.ptr, probeMaskPtr, status.ptr, semiOutCnt.ptr,
                                       out->d_probe_row_ids_out},
                                      &icfg, sizeof(icfg))) {
                        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                    }
                }
                if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                if (status.u32()[2] == 0u) {
                    out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                                ? TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
                                                : int32_t(defaultVariant);
                    out->bloom_pruned_rows = 0ull;
                    out->max_chain_len_observed = 1u;
                    out->out_match_count = *semiOutCnt.u32();
                    if (out->out_match_count > out->capacity_pairs ||
                        (plan->max_output_pairs && out->out_match_count > plan->max_output_pairs)) {
                        return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
                    }
                    if (out->out_match_count > 0ull) {
                        m8::markValidRowIds(out->d_probe_row_ids_out, out->out_match_count, probes);
                    }
                    return 0;
                }
            }
        }
        {
            m8::BatchScope batch;
            if (!m8::fillZero(status.ptr, 24u) || !m8::fillZero(semiOutCnt.ptr, 4u) ||
                !m8::fillZero(heads.ptr, size_t(slots) * 4u) ||
                !m8::fillZero(bTag.ptr, size_t(useDedup ? slots : builds) * 4u)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (useBloom && !m8::fillZero(bloomBuf.ptr, bloomBytes)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            if (builds > 0u && !m8::dispatch("jf_build", builds,
                              {heads.ptr, useDedup ? heads.ptr : links.ptr, bTag.ptr, status.ptr,
                               useBloom ? bloomBuf.ptr : nullptr},
                              &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            const size_t simdProbes = ((size_t(probes) + 31u) / 32u) * 32u;
            if (simdProbes > 0u && !m8::dispatch("jf_probe_semi_direct", simdProbes,
                              {heads.ptr, useDedup ? heads.ptr : links.ptr, bTag.ptr, probeMaskPtr,
                               useBloom ? bloomBuf.ptr : nullptr, status.ptr, semiOutCnt.ptr,
                               out->d_probe_row_ids_out},
                              &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        if (useDedup && status.u32()[2] != 0u) return 1;
        out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                    ? (builds <= 4096u ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                                       : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE)
                                    : int32_t(defaultVariant);
        out->bloom_pruned_rows = 0ull;
        out->max_chain_len_observed = 1u;
        out->out_match_count = *semiOutCnt.u32();
        if (out->out_match_count > out->capacity_pairs ||
            (plan->max_output_pairs && out->out_match_count > plan->max_output_pairs)) {
            return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        }
        if (out->out_match_count > 0ull) {
            m8::markValidRowIds(out->d_probe_row_ids_out, out->out_match_count, probes);
        }
        return 0;
    }

    {
        m8::BatchScope batch;
        if (!m8::fillZero(status.ptr, 24u) || !m8::fillZero(heads.ptr, size_t(slots) * 4u) ||
            !m8::fillZero(bTag.ptr, size_t(useDedup ? slots : builds) * 4u)) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (useBloom && !m8::fillZero(bloomBuf.ptr, bloomBytes)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        if (outer && !m8::fillZero(bMatched.ptr, size_t(builds) * 4u)) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (builds > 0u && !m8::dispatch("jf_build", builds,
                          {heads.ptr, useDedup ? heads.ptr : links.ptr, bTag.ptr, status.ptr,
                           useBloom ? bloomBuf.ptr : nullptr},
                          &cfg, sizeof(cfg))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    }
    {
        m8::BatchScope batch;
        if (!m8::dispatch("jf_probe", probes,
                          {heads.ptr, useDedup ? heads.ptr : links.ptr, bTag.ptr, probeMaskPtr,
                           counts.ptr, offsets.ptr, nullptr, nullptr,
                           mark ? out->d_mark_values_out : nullptr,
                           outer ? bMatched.ptr : nullptr, status.ptr,
                           useBloom ? bloomBuf.ptr : nullptr},
                          &cfg, sizeof(cfg))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (outer) {
            U32 dims[2] = {builds, probes};
            if (!m8::dispatch("jf_outer_counts", builds, {bMatched.ptr, counts.ptr}, dims, sizeof(dims))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        if (mark) {
            if (out->d_mark_valid_bits_out &&
                !m8::dispatch("js_mask", (probes + 63u) / 64u, {counts.ptr, out->d_mark_valid_bits_out},
                              &probes, sizeof(U32))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        } else {
            if (mask && out->d_mark_valid_bits_out &&
                !m8::dispatch("js_mask", (probes + 63u) / 64u, {counts.ptr, out->d_mark_valid_bits_out},
                              &probes, sizeof(U32))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (!prefixScanU64(counts.ptr, offsets.ptr, rows)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            const bool canIndirectEmit = !mask && out->d_probe_row_ids_out != nullptr &&
                                         (semi || out->d_build_row_ids_out != nullptr);
            if (canIndirectEmit) {
                JfBuf indProbe, indOuter;
                if (!indProbe.alloc(16u) || (outer && !indOuter.alloc(16u))) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
                const U64 capLim = plan->max_output_pairs
                                       ? std::min<U64>(out->capacity_pairs, plan->max_output_pairs)
                                       : out->capacity_pairs;
                struct { U32 lastIdx, probeGroups, outerGroups, checkDedup; U64 capLimit; } indCfg{
                    U32(rows - 1ull),
                    U32((size_t(probes) + 255u) / 256u),
                    outer ? U32((size_t(builds) + 255u) / 256u) : 0u,
                    useDedup ? 1u : 0u,
                    capLim};
                if (!m8::dispatch("prim_make_indirect_join_emit", 1u,
                                  {offsets.ptr, counts.ptr, status.ptr, indProbe.ptr,
                                   outer ? indOuter.ptr : nullptr},
                                  &indCfg, sizeof(indCfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
                JfCfg cfgEmit = cfg;
                cfgEmit.emit = 1u;
                if (!m8::dispatchIndirect("jf_probe", indProbe.ptr, 256u,
                                          {heads.ptr, useDedup ? heads.ptr : links.ptr, bTag.ptr, probeMaskPtr,
                                           counts.ptr, offsets.ptr, out->d_probe_row_ids_out,
                                           out->d_build_row_ids_out,
                                           nullptr, outer ? bMatched.ptr : nullptr, status.ptr,
                                           useBloom ? bloomBuf.ptr : nullptr},
                                          &cfgEmit, sizeof(cfgEmit))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
                if (outer) {
                    U32 dims[2] = {builds, probes};
                    if (!m8::dispatchIndirect("jf_outer_emit", indOuter.ptr, 256u,
                                              {bMatched.ptr, offsets.ptr, out->d_probe_row_ids_out,
                                               out->d_build_row_ids_out},
                                              dims, sizeof(dims))) {
                        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                    }
                }
            }
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    if (useDedup && status.u32()[2] != 0u) return 1; // dedup table overflow -> fallback
    if (status.u32()[0] != 0u) return TENZZA_JOIN_SINGLE_MULTI_MATCH;

    out->executed_variant = (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO)
                                ? (builds <= 4096u ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                                   : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE)
                                : int32_t(defaultVariant);
    out->bloom_pruned_rows = 0ull;
    out->max_chain_len_observed = computeMaxChain();

    if (mark) {
        out->out_match_count = probes;
        return 0;
    }
    out->out_match_count = offsets.u64()[rows - 1ull] + counts.u64()[rows - 1ull];
    if (mask || out->out_match_count == 0ull) return 0;
    if (out->out_match_count > out->capacity_pairs ||
        (plan->max_output_pairs && out->out_match_count > plan->max_output_pairs)) {
        return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    }
    if (!out->d_probe_row_ids_out || (!semi && !out->d_build_row_ids_out)) return TENZZA_JOIN_ERR_INVALID_ARG;
    if (out->d_probe_row_ids_out && !outer) {
        m8::markValidRowIds(out->d_probe_row_ids_out, out->out_match_count, probes);
    }
    if (!semi && out->d_build_row_ids_out && kind == TENZZA_JOIN_INNER) {
        m8::markValidRowIds(out->d_build_row_ids_out, out->out_match_count, builds);
    }
    return 0;
}

struct JfDirectBloomCfg {
    U32 rows, stride, blocks, nullSafe, hasFilter, pad0, pad1, pad2;
    JfKeyDesc keys[4];
};
static_assert(sizeof(JfDirectBloomCfg) == 32 + 4 * sizeof(JfKeyDesc));

static bool isDirectBloomScalar(int dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F64) || dt == TENZZA_DTYPE_BOOL;
}

// Returns 0 on success, >0 to fallback to JsKey encode path, <0 on error.
int tryDirectBloomBuild(const TenzzaTableDesc &table, const TenzzaJoinKeySpec *spec,
                        U32 count, TenzzaJoinBloomFilterHandle &out) {
    if (count == 0u || count > 4u || table.row_count > UINT32_MAX) return 1;
    JfDirectBloomCfg cfg{};
    cfg.rows = U32(table.row_count);
    cfg.stride = count;
    cfg.blocks = std::max<U32>(1u, (cfg.rows + 31u) / 32u);
    const bool needSignedZm = (count == 1u && cfg.rows > 0u && spec[0].build_col_idx < table.num_cols &&
                               table.cols[spec[0].build_col_idx].dtype <= TENZZA_DTYPE_I64);
    // Check host readiness BEFORE fillJfKey (which calls resolveSpan -> marks buffer pending!)
    bool hostZmReady = false;
    if (needSignedZm && cfg.rows <= 65536u) {
        const auto &c0 = table.cols[spec[0].build_col_idx];
        if (c0.storage_kind == TENZZA_STORAGE_FLAT && !c0.d_indexed_row_ids && c0.d_data &&
            !m8::isPtrPending(c0.d_data) && !m8::isPtrPending(c0.d_valid_bits)) {
            hostZmReady = true;
        }
    }
    const bool gpuZm = needSignedZm && !hostZmReady;
    cfg.hasFilter = gpuZm ? 1u : 0u;

    std::vector<std::shared_ptr<const void>> pins;
    pins.reserve(count);
    for (U32 k = 0u; k < count; ++k) {
        if (spec[k].cmp_op != 0u || spec[k].build_expr_or_null || spec[k].collation_is_non_binary ||
            spec[k].build_col_idx >= table.num_cols) return 1;
        const auto &c = table.cols[spec[k].build_col_idx];
        if (!isDirectBloomScalar(c.dtype) || (c.storage_kind != TENZZA_STORAGE_FLAT && c.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF)) return 1;
        if (spec[k].is_not_distinct_from) cfg.nullSafe |= (1u << k);
        if (!fillJfKey(c, cfg.rows, cfg.keys[k], pins)) return 1;
    }
    // Zero-flush UMA bloom build for small non-pending build tables (eliminates small-table GPU flush cascade!)
    if (!m8::shaderValidationEnabled() && cfg.rows <= 16384u && count == 1u) {
        const auto &c0Orig = table.cols[spec[0].build_col_idx];
        TenzzaColumnView c0 = c0Orig;
        std::shared_ptr<const void> pin0;
        bool canUmaBloom = (c0.storage_kind == TENZZA_STORAGE_FLAT || c0.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) &&
                           !c0.d_indexed_row_ids;
        if (canUmaBloom && c0.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            pin0 = m8::pinFixed(c0);
            if (!pin0) canUmaBloom = false;
        }
        if (canUmaBloom && !m8::isPtrPending(c0.d_data) && !m8::isPtrPending(c0.d_valid_bits) &&
            (c0.dtype <= TENZZA_DTYPE_U64 || c0.dtype == TENZZA_DTYPE_BOOL)) {
            JfBuf words;
            if (!words.alloc(size_t(cfg.blocks) * 64u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            auto *wp = static_cast<U32 *>(words.ptr);
            std::memset(wp, 0, size_t(cfg.blocks) * 64u);
            const auto *p = static_cast<const uint8_t *>(c0.d_data);
            const U64 *vb = c0.d_valid_bits;
            const bool nSafe = (cfg.nullSafe & 1u) != 0u;
            int64_t mn = INT64_MAX, mx = INT64_MIN;
            for (U32 r = 0u; r < cfg.rows; ++r) {
                const bool valid = !vb || (((vb[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
                if (!valid && !nSafe) continue;
                U64 low = 0ull;
                int64_t sv = 0;
                if (valid) {
                    switch (c0.dtype) {
                        case TENZZA_DTYPE_I8: { int8_t t = reinterpret_cast<const int8_t *>(p)[r]; sv = t; low = U64(p[r]) ^ 0x80ull; break; }
                        case TENZZA_DTYPE_I16: { int16_t t; std::memcpy(&t, p + size_t(r) * 2u, 2u); sv = t; uint16_t u; std::memcpy(&u, &t, 2u); low = U64(u) ^ 0x8000ull; break; }
                        case TENZZA_DTYPE_I32: { int32_t t; std::memcpy(&t, p + size_t(r) * 4u, 4u); sv = t; uint32_t u; std::memcpy(&u, &t, 4u); low = U64(u) ^ 0x80000000ull; break; }
                        case TENZZA_DTYPE_I64: { std::memcpy(&sv, p + size_t(r) * 8u, 8u); uint64_t u; std::memcpy(&u, &sv, 8u); low = u ^ (1ull << 63u); break; }
                        case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: low = p[r]; break;
                        case TENZZA_DTYPE_U16: { uint16_t u; std::memcpy(&u, p + size_t(r) * 2u, 2u); low = u; break; }
                        case TENZZA_DTYPE_U32: { uint32_t u; std::memcpy(&u, p + size_t(r) * 4u, 4u); low = u; break; }
                        case TENZZA_DTYPE_U64: { std::memcpy(&low, p + size_t(r) * 8u, 8u); break; }
                        default: break;
                    }
                    if (needSignedZm) {
                        if (sv < mn) mn = sv;
                        if (sv > mx) mx = sv;
                    }
                }
                U32 h = 2166136261u;
                h = (h ^ U32(low)) * 16777619u;
                h = (h ^ U32(low >> 32u)) * 16777619u;
                h ^= (h >> 16u);
                const U32 blk = (h % cfg.blocks) * 16u;
                for (U32 i = 0u; i < 4u; ++i) {
                    h = h * 1664525u + 1013904223u;
                    wp[blk + ((h >> 23u) & 15u)] |= (1u << (h >> 27u));
                }
            }
            out = {};
            out.num_blocks = cfg.blocks;
            out.build_row_count = table.row_count;
            if (needSignedZm) {
                out.min_i64 = mn;
                out.max_i64 = mx;
                out.has_i64_zonemap = (mn <= mx) ? 1u : 0u;
            }
            out.d_bloom_words = std::exchange(words.ptr, nullptr);
            return 0;
        }
    }
    const U32 numGroups = std::min<U32>(256u, std::max<U32>(1u, (cfg.rows + 255u) / 256u));
    JfBuf words, zmPairs;
    if (!words.alloc(size_t(cfg.blocks) * 64u) ||
        (gpuZm && !zmPairs.alloc(size_t(numGroups) * 16u))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    {
        m8::BatchScope batch;
        if (!m8::fillZero(words.ptr, size_t(cfg.blocks) * 64u)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        if (cfg.rows > 0u && !m8::dispatchGroups("jf_bloom_build_direct", numGroups, 256u,
                                                 {words.ptr, gpuZm ? zmPairs.ptr : nullptr},
                                                 &cfg, sizeof(cfg))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    }
    out = {};
    out.num_blocks = cfg.blocks;
    out.build_row_count = table.row_count;
    if (hostZmReady) {
        const auto &c0 = table.cols[spec[0].build_col_idx];
        int64_t mn = INT64_MAX, mx = INT64_MIN;
        const auto *p = static_cast<const uint8_t *>(c0.d_data);
        for (U32 r = 0u; r < cfg.rows; ++r) {
            if (c0.d_valid_bits && (((c0.d_valid_bits[r >> 6u] >> (r & 63u)) & 1ull) == 0ull)) continue;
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
        out.min_i64 = mn;
        out.max_i64 = mx;
        out.has_i64_zonemap = (mn <= mx) ? 1u : 0u;
    } else if (gpuZm) {
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const auto *pairs = static_cast<const int64_t *>(zmPairs.ptr);
        int64_t mn = INT64_MAX, mx = INT64_MIN;
        for (U32 g = 0u; g < numGroups; ++g) {
            if (pairs[g * 2u] < mn) mn = pairs[g * 2u];
            if (pairs[g * 2u + 1u] > mx) mx = pairs[g * 2u + 1u];
        }
        out.min_i64 = mn;
        out.max_i64 = mx;
        out.has_i64_zonemap = (mn <= mx) ? 1u : 0u;
    }
    out.d_bloom_words = std::exchange(words.ptr, nullptr);
    return 0;
}

int tryDirectBloomProbeMask(const TenzzaJoinBloomFilterHandle &handle, const TenzzaTableDesc &table,
                            const TenzzaJoinKeySpec *spec, U32 count,
                            const U64 *filter, U64 *mask, U64 *total) {
    if (count == 0u || count > 4u || table.row_count > UINT32_MAX) return 1;
    JfDirectBloomCfg cfg{};
    cfg.rows = U32(table.row_count);
    cfg.stride = count;
    cfg.blocks = U32(handle.num_blocks);
    cfg.hasFilter = (filter != nullptr) ? 1u : 0u;
    std::vector<std::shared_ptr<const void>> pins;
    pins.reserve(count);
    for (U32 k = 0u; k < count; ++k) {
        if (spec[k].cmp_op != 0u || spec[k].probe_expr_or_null || spec[k].collation_is_non_binary ||
            spec[k].probe_col_idx >= table.num_cols) return 1;
        const auto &c = table.cols[spec[k].probe_col_idx];
        if (!isDirectBloomScalar(c.dtype) || (c.storage_kind != TENZZA_STORAGE_FLAT && c.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF)) return 1;
        if (spec[k].is_not_distinct_from) cfg.nullSafe |= (1u << k);
        if (!fillJfKey(c, cfg.rows, cfg.keys[k], pins)) return 1;
    }
    JfBuf survivors;
    if (!survivors.alloc(4u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    const size_t maskThreads = ((size_t(cfg.rows) + 63u) / 64u) * 64u;
    {
        m8::BatchScope batch;
        if (!m8::fillZero(survivors.ptr, 4u)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        if (maskThreads > 0u && !m8::dispatch("jf_bloom_probe_mask_direct", maskThreads,
                                              {handle.d_bloom_words, filter, mask, survivors.ptr},
                                              &cfg, sizeof(cfg))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    }
    if (total) {
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        *total = *survivors.u32();
    }
    return 0;
}

} // namespace m8
