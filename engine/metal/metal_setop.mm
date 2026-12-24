#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_setop_api.h"
#include <algorithm>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace {
struct Temp {
    void *data = nullptr;
    explicit Temp(size_t bytes) {
        if (bytes && tenzza_device_alloc(bytes, &data, 0)) data = nullptr;
    }
    Temp(const Temp &) = delete;
    ~Temp() { if (data) tenzza_device_free(data, 0); }
};

struct SetColDesc {
    uint64_t lData, rData, lValid, rValid, lOffs, rOffs, lLens, rLens;
    uint32_t dtype, pad;
};
struct SetUnionParams {
    uint32_t leftRows, totalRows, numCols, pad;
    SetColDesc cols[4];
};
static_assert(sizeof(SetColDesc) == 72 && sizeof(SetUnionParams) == 304);

bool resolveCol(const TenzzaColumnView &col, uint64_t rows, uint64_t &data, uint64_t &valid,
                uint64_t &offs, uint64_t &lens) {
    if (col.storage_kind != TENZZA_STORAGE_FLAT || col.dtype < 0 || col.dtype > 12 || col.row_count < rows) return false;
    const bool text = col.dtype == TENZZA_DTYPE_VARCHAR;
    size_t bytes = text ? col.byte_count :
                   rows * (col.dtype == TENZZA_DTYPE_I128 ? 16ull :
                           col.dtype == TENZZA_DTYPE_BOOL ? 1ull :
                           col.dtype == TENZZA_DTYPE_F32 ? 4ull :
                           col.dtype == TENZZA_DTYPE_F64 ? 8ull : (1ull << (col.dtype & 3)));
    if (!m8::resolveSpan(col.d_data, bytes, data)) return false;
    if (col.d_valid_bits && !m8::resolveSpan(col.d_valid_bits, ((rows + 63ull) / 64) * 8, valid)) return false;
    if (text && rows) {
        if (!m8::resolveSpan(col.d_offs, (rows + !col.d_lens) * 4ull, offs)) return false;
        if (col.d_lens && !m8::resolveSpan(col.d_lens, rows * 4ull, lens)) return false;
    }
    return true;
}

int tryFastUnion(const TenzzaTableDesc &lhs, const TenzzaTableDesc &rhs, TenzzaSetOpResult &result) {
    uint32_t count = uint32_t(lhs.row_count + rhs.row_count);
    if (count < 2048u || lhs.num_cols < 1 || lhs.num_cols > 4) return 1;
    SetUnionParams cfg{};
    cfg.leftRows = uint32_t(lhs.row_count);
    cfg.totalRows = count;
    cfg.numCols = lhs.num_cols;
    for (uint32_t c = 0; c < lhs.num_cols; ++c) {
        if (lhs.cols[c].dtype != rhs.cols[c].dtype) return -1;
        cfg.cols[c].dtype = uint32_t(lhs.cols[c].dtype);
        if (!resolveCol(lhs.cols[c], lhs.row_count, cfg.cols[c].lData, cfg.cols[c].lValid,
                        cfg.cols[c].lOffs, cfg.cols[c].lLens) ||
            !resolveCol(rhs.cols[c], rhs.row_count, cfg.cols[c].rData, cfg.cols[c].rValid,
                        cfg.cols[c].rOffs, cfg.cols[c].rLens)) return 1;
    }
    Temp htRep(4096u * 4u), ovf(4u), sel(4096u * 4u), outCnt(4u);
    if (!htRep.data || !ovf.data || !sel.data || !outCnt.data) return -5;
    uint32_t numBlocks = std::min<uint32_t>(256u, std::max<uint32_t>(1u, (count + 4095u) / 4096u));
    {
        m8::BatchScope batch;
        if (!m8::fillZero(htRep.data, 4096u * 4u) || !m8::fillZero(ovf.data, 4u) ||
            !m8::fillZero(outCnt.data, 4u)) return -6;
        if (!m8::dispatchGroups("set_union_fast", numBlocks, 256, {htRep.data, ovf.data}, &cfg, sizeof(cfg)) ||
            !m8::dispatch("set_union_compact", 4096u, {htRep.data, ovf.data, sel.data, outCnt.data})) return -6;
    }
    if (m8::hasPendingWork() && !m8::flush()) return -6;
    if (*static_cast<uint32_t *>(ovf.data)) return 1;
    uint32_t n = *static_cast<uint32_t *>(outCnt.data);
    result.out_row_count = n;
    if (!n) return 0;
    if (result.capacity_rows < n) return -7;
    if (!result.d_out_side || !result.d_out_row_ids) return -1;
    uint32_t emitCfg[] = {count, uint32_t(lhs.row_count), 0u};
    return m8::dispatch("set_emit", n, {sel.data, result.d_out_side, result.d_out_row_ids},
                        emitCfg, sizeof(emitCfg)) ? 0 : -6;
}
}


struct SetHashCfg {
    SetUnionParams base;
    uint32_t htMask;
    uint32_t mode;
    uint32_t buildOff;
    uint32_t buildCnt;
    uint32_t probeOff;
    uint32_t probeCnt;
};

int tryFastHashSetOp(const TenzzaTableDesc &lhs, const TenzzaTableDesc &rhs,
                     int32_t setopKind, TenzzaSetOpResult &result) {
    if (setopKind != TENZZA_SETOP_INTERSECT && setopKind != TENZZA_SETOP_EXCEPT &&
        setopKind != TENZZA_SETOP_UNION) return 1;
    if (lhs.num_cols < 1u || lhs.num_cols > 4u) return 1;
    const uint64_t total64 = lhs.row_count + rhs.row_count;
    if (total64 == 0ull || total64 > (1ull << 22)) return 1;
    if (setopKind == TENZZA_SETOP_INTERSECT && (lhs.row_count == 0ull || rhs.row_count == 0ull)) {
        result.out_row_count = 0ull;
        return 0;
    }
    if (setopKind == TENZZA_SETOP_EXCEPT && lhs.row_count == 0ull) {
        result.out_row_count = 0ull;
        return 0;
    }
    SetHashCfg cfg{};
    cfg.base.leftRows = uint32_t(lhs.row_count);
    cfg.base.totalRows = uint32_t(total64);
    cfg.base.numCols = lhs.num_cols;
    for (uint32_t c = 0u; c < lhs.num_cols; ++c) {
        if (lhs.cols[c].dtype != rhs.cols[c].dtype) return -1;
        cfg.base.cols[c].dtype = uint32_t(lhs.cols[c].dtype);
        if (!resolveCol(lhs.cols[c], lhs.row_count, cfg.base.cols[c].lData, cfg.base.cols[c].lValid,
                        cfg.base.cols[c].lOffs, cfg.base.cols[c].lLens) ||
            !resolveCol(rhs.cols[c], rhs.row_count, cfg.base.cols[c].rData, cfg.base.cols[c].rValid,
                        cfg.base.cols[c].rOffs, cfg.base.cols[c].rLens)) return 1;
    }
    if (setopKind == TENZZA_SETOP_INTERSECT) {
        cfg.mode = 1u;
        if (lhs.row_count <= rhs.row_count) {
            cfg.buildOff = 0u; cfg.buildCnt = uint32_t(lhs.row_count);
            cfg.probeOff = uint32_t(lhs.row_count); cfg.probeCnt = uint32_t(rhs.row_count);
        } else {
            cfg.buildOff = uint32_t(lhs.row_count); cfg.buildCnt = uint32_t(rhs.row_count);
            cfg.probeOff = 0u; cfg.probeCnt = uint32_t(lhs.row_count);
        }
    } else if (setopKind == TENZZA_SETOP_EXCEPT) {
        cfg.mode = 2u;
        cfg.buildOff = 0u; cfg.buildCnt = uint32_t(lhs.row_count);
        cfg.probeOff = uint32_t(lhs.row_count); cfg.probeCnt = uint32_t(rhs.row_count);
    } else {
        cfg.mode = 0u;
        cfg.buildOff = 0u; cfg.buildCnt = uint32_t(total64);
        cfg.probeOff = 0u; cfg.probeCnt = 0u;
    }
    uint64_t htCap = std::clamp<uint64_t>(std::bit_ceil(std::max<uint64_t>(16ull, uint64_t(cfg.buildCnt) * 2ull)),
                                          64ull, 1ull << 24);
    cfg.htMask = uint32_t(htCap - 1ull);
    Temp htRep(size_t(htCap) * 4u), htTag(size_t(htCap) * 4u),
         htHit(cfg.mode != 0u ? size_t(htCap) * 4u : 4u),
         ovf(4u), sel(size_t(cfg.buildCnt) * 4u), outCnt(4u);
    if (!htRep.data || !htTag.data || !htHit.data || !ovf.data || !sel.data || !outCnt.data) return -5;
    {
        m8::BatchScope batch;
        if (!m8::fillZero(htRep.data, size_t(htCap) * 4u) ||
            !m8::fillZero(htTag.data, size_t(htCap) * 4u) ||
            (cfg.mode != 0u && !m8::fillZero(htHit.data, size_t(htCap) * 4u)) ||
            !m8::fillZero(ovf.data, 4u) || !m8::fillZero(outCnt.data, 4u)) return -6;
        if (!m8::dispatch("set_hash_build", cfg.buildCnt, {htRep.data, htTag.data, ovf.data},
                          &cfg, sizeof(cfg))) return -6;
        if (cfg.probeCnt > 0u &&
            !m8::dispatch("set_hash_probe", cfg.probeCnt, {htRep.data, htTag.data, htHit.data, ovf.data},
                          &cfg, sizeof(cfg))) return -6;
        if (!m8::dispatch("set_hash_compact", htCap, {htRep.data, htHit.data, ovf.data, sel.data, outCnt.data},
                          &cfg, sizeof(cfg))) return -6;
    }
    if (m8::hasPendingWork() && !m8::flush()) return -6;
    if (*static_cast<uint32_t *>(ovf.data)) return 1;
    uint32_t n = *static_cast<uint32_t *>(outCnt.data);
    result.out_row_count = n;
    if (!n) return 0;
    if (result.capacity_rows < n) return -7;
    if (!result.d_out_side || !result.d_out_row_ids) return -1;
    uint32_t emitCfg[] = {uint32_t(total64), uint32_t(lhs.row_count), 0u};
    return m8::dispatch("set_emit", n, {sel.data, result.d_out_side, result.d_out_row_ids},
                        emitCfg, sizeof(emitCfg)) ? 0 : -6;
}

namespace m8 {
int orderGroups(const TenzzaTableDesc &leftIn, const TenzzaTableDesc *rightIn,
                uint32_t partitions, uint32_t orders, const uint32_t *partitionCols,
                const uint32_t *orderCols, const uint32_t *flags, void *ids, void *heads) {
    std::vector<std::shared_ptr<void>> pins;
    std::vector<TenzzaColumnView> leftCols, rightCols;
    TenzzaTableDesc left = leftIn;
    TenzzaTableDesc rightCopy{};
    const TenzzaTableDesc *right = rightIn;
    const auto slots = partitions + orders;
    auto pinTableCols = [&](const TenzzaTableDesc &src, std::vector<TenzzaColumnView> &dstVec,
                            TenzzaTableDesc &dstTbl) -> int {
        dstVec.assign(src.cols, src.cols + src.num_cols);
        for (uint32_t s = 0; s < slots; ++s) {
            uint32_t idx = s < partitions ? partitionCols[s] : orderCols[s - partitions];
            if (idx >= src.num_cols) return -1;
            auto &c = dstVec[idx];
            if (c.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && !c.d_indexed_row_ids) {
                auto p = m8::pinFixed(c);
                if (!p) return -2;
                pins.push_back(std::move(p));
            }
        }
        dstTbl.cols = dstVec.empty() ? nullptr : dstVec.data();
        return 0;
    };
    if (slots) {
        if (leftIn.num_cols && leftIn.cols) {
            int prc = pinTableCols(leftIn, leftCols, left);
            if (prc) return prc;
        }
        if (rightIn && rightIn->num_cols && rightIn->cols) {
            rightCopy = *rightIn;
            int prc = pinTableCols(*rightIn, rightCols, rightCopy);
            if (prc) return prc;
            right = &rightCopy;
        }
    }
    const uint32_t count = left.row_count + (right ? right->row_count : 0);
    if (!slots && count <= 8192u && !m8::shaderValidationEnabled()) {
        if (!m8::flushIfAnyPending({ids, heads})) return -6;
        auto *idOut = static_cast<uint32_t *>(ids);
        for (uint32_t i = 0; i < count; ++i) idOut[i] = i;
        std::memset(heads, 0, count);
        if (count) static_cast<uint8_t *>(heads)[0] = 3;
        return 0;
    }
    if (!right && count <= 8192u && slots) {
        bool allFlatSmall = true;
        for (uint32_t s = 0; s < slots; ++s) {
            uint32_t idx = s < partitions ? partitionCols[s] : orderCols[s - partitions];
            if (idx >= left.num_cols) return -1;
            const auto &c = left.cols[idx];
            if (c.storage_kind != TENZZA_STORAGE_FLAT || c.dtype == TENZZA_DTYPE_I128 || c.dtype > TENZZA_DTYPE_VARCHAR) {
                allFlatSmall = false;
                break;
            }
        }
        if (allFlatSmall && !m8::shaderValidationEnabled()) {
            bool anyPend = m8::isPtrPending(ids) || m8::isPtrPending(heads);
            for (uint32_t s = 0; s < slots && !anyPend; ++s) {
                uint32_t idx = s < partitions ? partitionCols[s] : orderCols[s - partitions];
                const auto &c = left.cols[idx];
                if (m8::isPtrPending(c.d_data) || m8::isPtrPending(c.d_valid_bits) ||
                    m8::isPtrPending(c.d_offs) || m8::isPtrPending(c.d_lens)) anyPend = true;
            }
            if (anyPend && !m8::flush()) return -6;
            auto *idOut = static_cast<uint32_t *>(ids);
            for (uint32_t i = 0; i < count; ++i) idOut[i] = i;
            auto hostBit = [](const uint64_t *bits, uint32_t r) -> bool {
                return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
            };
            auto cmpSlot = [&](uint32_t s, uint32_t a, uint32_t b) -> int {
                const bool part = s < partitions;
                const uint32_t idx = part ? partitionCols[s] : orderCols[s - partitions];
                const uint32_t fl = part ? 0u : flags[s - partitions];
                const bool desc = (fl & 1u) != 0u;
                const bool nullsLast = (fl & 2u) != 0u;
                const auto &c = left.cols[idx];
                bool va = hostBit(c.d_valid_bits, a);
                bool vb = hostBit(c.d_valid_bits, b);
                if (va != vb) return (nullsLast ? (va ? -1 : 1) : (va ? 1 : -1));
                if (!va) return 0;
                int diff = 0;
                if (c.dtype == TENZZA_DTYPE_VARCHAR) {
                    uint32_t ba = c.d_offs[a], bb = c.d_offs[b];
                    uint32_t la = c.d_lens ? c.d_lens[a] : (c.d_offs[a + 1] - ba);
                    uint32_t lb = c.d_lens ? c.d_lens[b] : (c.d_offs[b + 1] - bb);
                    uint32_t mn = std::min(la, lb);
                    if (mn) diff = std::memcmp(static_cast<const char *>(c.d_data) + ba,
                                               static_cast<const char *>(c.d_data) + bb, mn);
                    if (!diff) diff = (la < lb) ? -1 : (la > lb ? 1 : 0);
                } else {
                    auto loadOrd = [](const TenzzaColumnView &col, uint32_t r) -> uint64_t {
                        const auto *p = static_cast<const uint8_t *>(col.d_data);
                        switch (col.dtype) {
                            case TENZZA_DTYPE_I8: return uint64_t(uint8_t(p[r] ^ 0x80u));
                            case TENZZA_DTYPE_I16: { uint16_t v; std::memcpy(&v, p + size_t(r)*2, 2); return uint64_t(v ^ 0x8000u); }
                            case TENZZA_DTYPE_I32: { uint32_t v; std::memcpy(&v, p + size_t(r)*4, 4); return uint64_t(v ^ 0x80000000u); }
                            case TENZZA_DTYPE_I64: { uint64_t v; std::memcpy(&v, p + size_t(r)*8, 8); return v ^ 0x8000000000000000ull; }
                            case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return p[r];
                            case TENZZA_DTYPE_U16: { uint16_t v; std::memcpy(&v, p + size_t(r)*2, 2); return v; }
                            case TENZZA_DTYPE_U32: { uint32_t v; std::memcpy(&v, p + size_t(r)*4, 4); return v; }
                            case TENZZA_DTYPE_U64: { uint64_t v; std::memcpy(&v, p + size_t(r)*8, 8); return v; }
                            case TENZZA_DTYPE_F32: {
                                uint32_t u; std::memcpy(&u, p + size_t(r)*4, 4);
                                uint32_t mag = u & 0x7fffffffu;
                                if (!mag) return 0x80000000ull;
                                if (mag > 0x7f800000u) return 0xffffffffull;
                                return (u & 0x80000000u) ? (0x7fffffffu - mag) : (0x80000000u + mag);
                            }
                            case TENZZA_DTYPE_F64: {
                                uint64_t u; std::memcpy(&u, p + size_t(r)*8, 8);
                                uint64_t mag = u & 0x7fffffffffffffffull;
                                if (!mag) return 0x8000000000000000ull;
                                if (mag > 0x7ff0000000000000ull) return ~0ull;
                                return (u & 0x8000000000000000ull) ? (0x7fffffffffffffffull - mag) : (0x8000000000000000ull + mag);
                            }
                            default: return 0ull;
                        }
                    };
                    uint64_t oa = loadOrd(c, a), ob = loadOrd(c, b);
                    diff = (oa < ob) ? -1 : (oa > ob ? 1 : 0);
                }
                return desc ? -diff : diff;
            };
            std::stable_sort(idOut, idOut + count, [&](uint32_t a, uint32_t b) {
                for (uint32_t s = 0; s < slots; ++s) {
                    int d = cmpSlot(s, a, b);
                    if (d != 0) return d < 0;
                }
                return a < b;
            });
            auto *hOut = static_cast<uint8_t *>(heads);
            for (uint32_t i = 0; i < count; ++i) {
                if (i == 0) { hOut[0] = 3u; continue; }
                bool diffPart = false, diffOrd = false;
                for (uint32_t s = 0; s < partitions; ++s) {
                    if (cmpSlot(s, idOut[i - 1], idOut[i]) != 0) { diffPart = true; break; }
                }
                if (!diffPart) {
                    for (uint32_t s = partitions; s < slots; ++s) {
                        if (cmpSlot(s, idOut[i - 1], idOut[i]) != 0) { diffOrd = true; break; }
                    }
                }
                hOut[i] = diffPart ? 3u : (diffOrd ? 1u : 0u);
            }
            return 0;
        }
    }
    Temp scratch(size_t(count) * 4), keys(size_t(count) * 24);
    Temp digits(size_t(count) * 8), sorted(size_t(count) * 8);
    if (!scratch.data || !keys.data || !digits.data || !sorted.data) return -5;
    m8::BatchScope batch;
    if (!dispatch("js_sequence", count, {ids}) || !dispatch("set_init", count, {heads})) return -6;
    void *current = ids, *next = scratch.data;
    for (uint32_t pass = 0; pass < slots * 2; ++pass) {
        const auto slot = slots - 1 - pass % slots;
        const bool partition = slot < partitions;
        const auto index = partition ? partitionCols[slot] : orderCols[slot - partitions];
        const uint32_t direction = partition ? 0 : flags[slot - partitions];
        if (index >= left.num_cols || (right && index >= right->num_cols) || direction > 3) return -1;
        const auto &first = left.cols[index];
        const bool text = first.dtype == TENZZA_DTYPE_VARCHAR;
        const auto extra = right ? right->cols[index].byte_count : 0;
        if (text && extra > SIZE_MAX - first.byte_count) return -5;
        Temp chars(text ? first.byte_count + extra : 0);
        if (text && (first.byte_count || extra) && !chars.data) return -5;
        bool hasValid = false;
        for (const TenzzaTableDesc *table : {static_cast<const TenzzaTableDesc *>(&left), right}) {
            if (!table || !table->row_count) continue;
            const auto &col = table->cols[index];
            if (col.dtype != first.dtype || col.row_count < table->row_count) return -1;
            if (col.storage_kind != TENZZA_STORAGE_FLAT || col.dtype < 0 || col.dtype > 12) return -2;
            if ((!col.d_data && (!text || col.byte_count)) || (text && !col.d_offs)) return -1;
            if (col.d_valid_bits) hasValid = true;
            struct Pack { uint64_t base; uint32_t stride, slot, type, lengths, offset, dict; };
            Pack pack{table == right ? first.byte_count : 0, 1, 0, uint32_t(col.dtype),
                      col.d_lens != nullptr, table == right ? uint32_t(left.row_count) : 0, 0};
            if (text && col.byte_count && !dispatch("set_chars", col.byte_count,
                {col.d_data, chars.data}, &pack.base, sizeof(pack.base))) return -6;
            if (!dispatch("js_pack", table->row_count, {col.d_data, col.d_offs, col.d_lens,
                col.d_valid_bits, nullptr, nullptr, keys.data}, &pack, sizeof(pack))) return -6;
        }
        if (pass >= slots) {
            uint32_t mask = partition ? 3 : 1;
            if (!dispatch("set_heads", count, {keys.data, chars.data, ids, heads}, &mask, sizeof(mask))) return -6;
            continue;
        }
        if (text) {
            for (uint32_t width = 1; width < count; width *= 2) {
                uint32_t config[] = {count, 1, 0, direction, width, 0};
                if (!dispatch("js_merge", count, {keys.data, chars.data, current, next}, config, sizeof(config))) return -6;
                std::swap(current, next);
            }
        } else {
            const bool smallKey = (first.dtype != TENZZA_DTYPE_I64 && first.dtype != TENZZA_DTYPE_U64 &&
                                   first.dtype != TENZZA_DTYPE_F64 && first.dtype != TENZZA_DTYPE_I128);
            for (uint32_t part = 0; part < 3; ++part) {
                if (part == 1 && first.dtype != TENZZA_DTYPE_I128) continue;
                if (part == 2 && !hasValid) continue;
                uint32_t cfg[] = {count, 1, 0, direction, 1, part};
                const bool useU32 = (part == 2) || (part == 0 && smallKey);
                TenzzaColumnView src{}, dst{};
                src.dtype = dst.dtype = useU32 ? TENZZA_DTYPE_U32 : TENZZA_DTYPE_U64;
                src.row_count = dst.row_count = count;
                src.d_data = digits.data;
                dst.d_data = nullptr;
                if (!dispatch(useU32 ? "js_digit_u32" : "js_digit", count, {keys.data, current, digits.data},
                              cfg, sizeof(cfg)) ||
                    tenzza_prim_radix_sort(&src, static_cast<const uint32_t *>(current),
                                           part == 2 ? 0 : (direction & 1), &dst,
                                           static_cast<uint32_t *>(next), 0)) return -6;
                std::swap(current, next);
            }
        }
        if (current != ids) {
            if (!dispatch("set_copy", count, {current, ids})) return -6;
            std::swap(current, next);
        }
    }
    return 0;
}
}

extern "C" uint32_t tenzza_setop_abi_version() { return TENZZA_SETOP_ABI_VERSION; }

extern "C" int32_t tenzza_setop_eval(const TenzzaTableDesc *lhs, const TenzzaTableDesc *rhs,
                                     const TenzzaSetOpSpec *spec, TenzzaSetOpResult *result, int32_t device) {
    if (device || !lhs || !rhs || !spec || !result || !spec->num_cols || spec->num_cols > 16 ||
        !lhs->cols || !rhs->cols || lhs->num_cols != spec->num_cols || rhs->num_cols != spec->num_cols) return -1;
    if (spec->collation_is_non_binary) return TENZZA_SETOP_ERR_NON_BINARY_COLLATION;
    if (spec->setop_kind < 0 || spec->setop_kind > 5 || lhs->row_count > INT32_MAX ||
        rhs->row_count > INT32_MAX - lhs->row_count) return -2;
    const uint32_t count = lhs->row_count + rhs->row_count;
    result->out_row_count = count;
    if (!count) return 0;
    if (spec->setop_kind == TENZZA_SETOP_UNION) {
        int fastRc = tryFastUnion(*lhs, *rhs, *result);
        if (fastRc <= 0) return fastRc;
    }
    if (spec->setop_kind == TENZZA_SETOP_INTERSECT || spec->setop_kind == TENZZA_SETOP_EXCEPT ||
        spec->setop_kind == TENZZA_SETOP_UNION) {
        int fastRc = tryFastHashSetOp(*lhs, *rhs, spec->setop_kind, *result);
        if (fastRc <= 0) return fastRc;
    }
    const bool concat = spec->setop_kind == TENZZA_SETOP_UNION_ALL;
    if (concat && count <= 32768u && !m8::shaderValidationEnabled()) {
        if (result->capacity_rows < count) return -7;
        if (!result->d_out_side || !result->d_out_row_ids) return -1;
        if (!m8::flushIfAnyPending({result->d_out_side, result->d_out_row_ids})) return -6;
        const uint32_t lN = uint32_t(lhs->row_count);
        for (uint32_t i = 0; i < lN; ++i) {
            result->d_out_side[i] = 0u;
            result->d_out_row_ids[i] = i;
        }
        for (uint32_t i = lN; i < count; ++i) {
            result->d_out_side[i] = 1u;
            result->d_out_row_ids[i] = i - lN;
        }
        return 0;
    }
    Temp selected(concat ? 0 : size_t(count) * 4);
    uint32_t config[] = {count, uint32_t(lhs->row_count), uint32_t(spec->setop_kind)};
    if (!concat) {
        Temp ids(size_t(count) * 4), heads(count), keep(count);
        if (!ids.data || !heads.data || !keep.data || !selected.data) return -5;
        uint32_t columns[16];
        for (uint32_t index = 0; index < spec->num_cols; ++index) columns[index] = index;
        m8::BatchScope batch;
        int status = m8::orderGroups(*lhs, rhs, spec->num_cols, 0, columns, nullptr, nullptr, ids.data, heads.data);
        if (status) return status;
        if (!m8::dispatch("set_keep", count, {ids.data, heads.data, keep.data}, config, sizeof(config))) return -6;
        if (tenzza_prim_select_nonzero(static_cast<uint8_t *>(keep.data), nullptr, count,
            static_cast<uint32_t *>(selected.data), &result->out_row_count, 0)) return -6;
    }
    if (!concat && m8::hasPendingWork() && !m8::flush()) return -6;
    if (!result->out_row_count) return 0;
    if (result->capacity_rows < result->out_row_count) return -7;
    if (!result->d_out_side || !result->d_out_row_ids) return -1;
    if (concat && count <= 16384u && !m8::shaderValidationEnabled() &&
        !m8::isPtrPending(result->d_out_side) && !m8::isPtrPending(result->d_out_row_ids)) {
        const uint32_t lRows = uint32_t(lhs->row_count);
        for (uint32_t i = 0u; i < lRows; ++i) {
            result->d_out_side[i] = 0u;
            result->d_out_row_ids[i] = i;
        }
        for (uint32_t i = lRows; i < count; ++i) {
            result->d_out_side[i] = 1u;
            result->d_out_row_ids[i] = i - lRows;
        }
        return 0;
    }
    return m8::dispatch("set_emit", result->out_row_count, {selected.data, result->d_out_side,
                        result->d_out_row_ids}, config, sizeof(config)) ? 0 : -6;
}
