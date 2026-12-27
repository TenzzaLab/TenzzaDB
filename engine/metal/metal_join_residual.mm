// SPDX-License-Identifier: Apache-2.0
// Native Metal join residual-expression evaluator supporting all 8 SQL join kinds
// (INNER, LEFT, RIGHT, FULL, SEMI, ANTI, MARK 3VL, SINGLE), BITMASK_OUT, and PROBE_FILTER_MASK.
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_join_api.h"
#include "tenzza_primitives_api.h"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace m8 {
namespace {
constexpr size_t kChunkPairs = 524288u;

inline bool bitValid(const uint64_t *bits, uint64_t r) {
    return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
}

inline size_t fixedWidth(int32_t dt) {
    switch (dt) {
        case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 1u;
        case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
        case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
        case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 8u;
        case TENZZA_DTYPE_I128: return 16u;
        default: return 0u;
    }
}

struct DevBuf {
    void *ptr = nullptr;
    ~DevBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t bytes) {
        if (ptr) { tenzza_device_free(ptr, 0); ptr = nullptr; }
        return !tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) && ptr != nullptr;
    }
};

struct ResolvedCol {
    TenzzaColumnView view{};
    std::shared_ptr<const void> pin;
    uint64_t baseRows = 0ull;
    bool isDict = false;
    bool isConstNull = false;
    bool flatIndexedExternal = false;

    bool init(const TenzzaColumnView &src) {
        view = src;
        baseRows = src.row_count;
        flatIndexedExternal = false;
        if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            auto p = m8::pinFixed(view);
            if (!p) return false;
            baseRows = view.row_count;
            view.d_indexed_row_ids = src.d_indexed_row_ids;
            view.indexed_allow_null_sentinel = src.indexed_allow_null_sentinel;
            if (src.d_indexed_row_ids) view.row_count = src.row_count;
            pin = std::move(p);
        } else if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                   src.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            auto vp = m8::pinVarchar(src);
            if (!vp) return false;
            m8::fillVarcharView(*vp, view);
            baseRows = view.row_count;
            view.d_indexed_row_ids = src.d_indexed_row_ids;
            view.indexed_allow_null_sentinel = src.indexed_allow_null_sentinel;
            if (src.d_indexed_row_ids) view.row_count = src.row_count;
            pin = std::move(vp);
        } else if (src.storage_kind == TENZZA_STORAGE_FLAT && src.d_indexed_row_ids != nullptr) {
            flatIndexedExternal = true;
            baseRows = UINT32_MAX;
        }
        isDict = (view.dtype == TENZZA_DTYPE_VARCHAR &&
                  view.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT);
        isConstNull = (view.storage_kind == TENZZA_STORAGE_FLAT && view.row_count == 1ull &&
                       view.has_nulls && !view.d_data && !view.d_offs && !view.d_valid_bits);
        return (view.storage_kind == TENZZA_STORAGE_FLAT || isDict);
    }

    bool gatherChunk(const int32_t *rowIds, size_t n, TenzzaColumnView &outView,
                     std::vector<std::unique_ptr<DevBuf>> &tmpBufs) const {
        outView = {};
        outView.dtype = view.dtype;
        outView.storage_kind = TENZZA_STORAGE_FLAT;
        outView.row_count = n;
        const size_t maskWords = (n + 63u) / 64u;
        auto vBuf = std::make_unique<DevBuf>();
        if (!vBuf->alloc(maskWords * 8u)) return false;
        std::memset(vBuf->ptr, 0, maskWords * 8u);
        auto *vbits = static_cast<uint64_t *>(vBuf->ptr);
        bool anyNull = false;

        if (view.dtype == TENZZA_DTYPE_VARCHAR) {
            auto oBuf = std::make_unique<DevBuf>(), lBuf = std::make_unique<DevBuf>();
            if (!oBuf->alloc((n + 1u) * 4u) || !lBuf->alloc(std::max<size_t>(1u, n) * 4u)) return false;
            auto *offs = static_cast<uint32_t *>(oBuf->ptr);
            auto *lens = static_cast<uint32_t *>(lBuf->ptr);
            offs[0] = 0u;
            uint64_t total = 0ull;
            std::vector<uint32_t> srcOffs(n, 0u);
            for (size_t i = 0u; i < n; ++i) {
                int32_t rid = rowIds[i];
                bool ok = !isConstNull && rid >= 0;
                uint64_t rr = ok ? uint64_t(rid) : 0ull;
                if (ok && view.d_indexed_row_ids) {
                    int32_t m = view.d_indexed_row_ids[rr];
                    if (m < 0) ok = false;
                    else rr = uint64_t(m);
                }
                if (ok && !bitValid(view.d_valid_bits, rr)) ok = false;
                uint64_t entry = rr;
                if (ok && isDict) {
                    uint32_t code = view.d_dict_codes[rr];
                    if (code == UINT32_MAX || code >= view.dict_cardinality ||
                        !bitValid(view.d_dict_valid_bits, code)) {
                        ok = false;
                    } else {
                        entry = code;
                    }
                }
                if (!ok) {
                    anyNull = true;
                    lens[i] = 0u;
                    offs[i + 1u] = uint32_t(total);
                } else {
                    vbits[i >> 6u] |= (1ull << (i & 63u));
                    uint32_t so = view.d_offs[entry];
                    uint32_t sl = view.d_lens ? view.d_lens[entry] : (view.d_offs[entry + 1u] - so);
                    srcOffs[i] = so;
                    lens[i] = sl;
                    total += sl;
                    if (total > 0xFFFFFFFEull) return false;
                    offs[i + 1u] = uint32_t(total);
                }
            }
            auto dBuf = std::make_unique<DevBuf>();
            if (total > 0ull && !dBuf->alloc(size_t(total))) return false;
            if (total > 0ull) {
                auto *dp = static_cast<uint8_t *>(dBuf->ptr);
                const auto *sp = static_cast<const uint8_t *>(view.d_data);
                for (size_t i = 0u; i < n; ++i) {
                    if (lens[i]) std::memcpy(dp + offs[i], sp + srcOffs[i], lens[i]);
                }
            }
            outView.byte_count = total;
            outView.d_data = total ? dBuf->ptr : nullptr;
            outView.d_offs = offs;
            outView.d_lens = lens;
            outView.d_valid_bits = anyNull ? vbits : nullptr;
            outView.has_nulls = anyNull ? 1u : 0u;
            tmpBufs.push_back(std::move(dBuf));
            tmpBufs.push_back(std::move(oBuf));
            tmpBufs.push_back(std::move(lBuf));
            tmpBufs.push_back(std::move(vBuf));
            return true;
        }

        const size_t w = fixedWidth(view.dtype);
        if (!w) return false;
        auto dBuf = std::make_unique<DevBuf>();
        if (!dBuf->alloc(std::max<size_t>(1u, n) * w)) return false;
        auto *dp = static_cast<uint8_t *>(dBuf->ptr);
        const auto *sp = static_cast<const uint8_t *>(view.d_data);
        for (size_t i = 0u; i < n; ++i) {
            int32_t rid = rowIds[i];
            bool ok = !isConstNull && rid >= 0;
            uint64_t rr = ok ? uint64_t(rid) : 0ull;
            if (ok && view.d_indexed_row_ids) {
                int32_t m = view.d_indexed_row_ids[rr];
                if (m < 0) ok = false;
                else rr = uint64_t(m);
            }
            if (ok && !bitValid(view.d_valid_bits, rr)) ok = false;
            if (!ok) {
                anyNull = true;
                std::memset(dp + i * w, 0, w);
            } else {
                vbits[i >> 6u] |= (1ull << (i & 63u));
                std::memcpy(dp + i * w, sp + rr * w, w);
            }
        }
        outView.d_data = dBuf->ptr;
        outView.d_valid_bits = anyNull ? vbits : nullptr;
        outView.has_nulls = anyNull ? 1u : 0u;
        tmpBufs.push_back(std::move(dBuf));
        tmpBufs.push_back(std::move(vBuf));
        return true;
    }
};

int32_t mapExprRc(int32_t rc) {
    if (rc == TENZZA_EXPR_OK) return TENZZA_JOIN_OK;
    if (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) return TENZZA_JOIN_ERR_EXPR_OVERFLOW;
    if (rc == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
    if (rc == TENZZA_EXPR_ERR_DEVICE_ALLOC) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    if (rc == TENZZA_EXPR_ERR_INVALID_ARG) return TENZZA_JOIN_ERR_INVALID_ARG;
    if (rc == TENZZA_EXPR_ERR_KERNEL_LAUNCH) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    return TENZZA_JOIN_ERR_UNSUPPORTED;
}

int32_t evalResidualChunk(const TenzzaExprProgramDesc &prog, const std::vector<ResolvedCol> &allCols,
                          const std::vector<bool> &usedCols, uint32_t bNumCols,
                          const int32_t *bIds, const int32_t *pIds, size_t n,
                          std::vector<int8_t> &triOut, int32_t device) {
    triOut.assign(n, 0);
    if (n == 0u) return TENZZA_JOIN_OK;
    const size_t totalCols = allCols.size();
    std::vector<TenzzaColumnView> chunkViews(totalCols);
    std::vector<std::unique_ptr<DevBuf>> tmpBufs;
    for (size_t c = 0u; c < totalCols; ++c) {
        if (!usedCols[c]) {
            chunkViews[c] = {};
            chunkViews[c].dtype = allCols[c].view.dtype;
            chunkViews[c].storage_kind = TENZZA_STORAGE_FLAT;
            chunkViews[c].row_count = n;
            continue;
        }
        const int32_t *ids = (c < bNumCols) ? bIds : pIds;
        if (!allCols[c].gatherChunk(ids, n, chunkViews[c], tmpBufs)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
    }
    DevBuf outData, outValid;
    const size_t maskWords = (n + 63u) / 64u;
    if (!outData.alloc(n) || !outValid.alloc(maskWords * 8u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    TenzzaColumnView dst{};
    dst.dtype = TENZZA_DTYPE_BOOL;
    dst.storage_kind = TENZZA_STORAGE_FLAT;
    dst.row_count = n;
    dst.d_data = outData.ptr;
    dst.d_valid_bits = static_cast<uint64_t *>(outValid.ptr);
    int32_t rc = tenzza_expr_eval_vm(&prog, chunkViews.data(), uint32_t(totalCols), nullptr, 0u, &dst, device);
    if (rc != TENZZA_EXPR_OK) return mapExprRc(rc);
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    const auto *bvals = static_cast<const uint8_t *>(outData.ptr);
    const auto *vbits = static_cast<const uint64_t *>(outValid.ptr);
    for (size_t i = 0u; i < n; ++i) {
        if (!bitValid(vbits, i)) triOut[i] = -1;
        else triOut[i] = (bvals[i] != 0u) ? 1 : 0;
    }
    return TENZZA_JOIN_OK;
}
struct JrColDesc {
    uint64_t data;
    uint64_t valid;
    uint64_t indexedIds;
    uint32_t dtype;
    uint32_t baseRows;
};

struct JrPred {
    uint32_t op;
    uint32_t cmpClass;
    uint32_t lhsKind;
    uint32_t rhsKind;
    uint32_t lhsCol;
    uint32_t rhsCol;
    uint64_t lhsConstLo;
    int64_t lhsConstHi;
    uint64_t rhsConstLo;
    int64_t rhsConstHi;
};

struct JrBoolOp {
    uint32_t kind;
    uint32_t a;
    uint32_t b;
    uint32_t dst;
};

struct JrCfg {
    uint32_t builds;
    uint32_t probes;
    uint32_t htMask;
    uint32_t joinKind;
    uint32_t numPreds;
    uint32_t hasInMask;
    uint32_t numBoolOps;
    uint32_t outBoolReg;
    uint32_t useBloom;
    uint32_t pad0;
    uint64_t capPairs;
    JrColDesc buildKey;
    JrColDesc probeKey;
    JrColDesc cols[8];
    JrPred preds[4];
    JrBoolOp boolOps[12];
};

struct JrIndCfg {
    uint32_t probeGroups;
    uint32_t rightGroups;
    uint32_t checkErr;
    uint32_t totalIdx;
    uint64_t capPairs;
};

static_assert(sizeof(JrColDesc) == 32u);
static_assert(sizeof(JrPred) == 56u);
static_assert(sizeof(JrBoolOp) == 16u);
static_assert(sizeof(JrCfg) == 784u);
static_assert(sizeof(JrIndCfg) == 24u);

inline int jrCmpClass(int32_t dt) {
    switch (dt) {
        case TENZZA_DTYPE_I8: case TENZZA_DTYPE_I16: case TENZZA_DTYPE_I32:
        case TENZZA_DTYPE_I64: case TENZZA_DTYPE_BOOL: return 0;
        case TENZZA_DTYPE_U8: case TENZZA_DTYPE_U16: case TENZZA_DTYPE_U32:
        case TENZZA_DTYPE_U64: return 1;
        case TENZZA_DTYPE_I128: return 2;
        case TENZZA_DTYPE_F32: return 3;
        case TENZZA_DTYPE_F64: return 4;
        default: return -1;
    }
}

inline uint32_t jrF32ToOrdHost(uint32_t bits) {
    uint32_t mag = bits & 0x7FFFFFFFu;
    if (mag == 0u) bits = 0u;
    if (mag > 0x7F800000u) bits = 0x7FC00000u;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

inline uint64_t jrF64ToOrdHost(uint64_t bits) {
    uint64_t mag = bits & 0x7FFFFFFFFFFFFFFFull;
    if (mag == 0ull) bits = 0ull;
    if (mag > 0x7FF0000000000000ull) bits = 0x7FF8000000000000ull;
    return (bits & 0x8000000000000000ull) ? ~bits : (bits ^ 0x8000000000000000ull);
}

inline bool isJrKeyDtype(int32_t dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL;
}

inline bool resolveJrCol(const ResolvedCol &rc, uint32_t logicalRows, JrColDesc &out) {
    out = {};
    if (rc.isDict || rc.isConstNull || rc.view.storage_kind != TENZZA_STORAGE_FLAT) return false;
    const size_t w = fixedWidth(rc.view.dtype);
    if (!w) return false;
    out.dtype = uint32_t(rc.view.dtype);
    out.baseRows = uint32_t(std::min<uint64_t>(rc.baseRows, UINT32_MAX));
    if (rc.view.d_indexed_row_ids) {
        if (!m8::resolveSpan(rc.view.d_indexed_row_ids, size_t(logicalRows) * 4u, out.indexedIds)) return false;
    }
    const size_t dataBytes = rc.flatIndexedExternal ? 1u : (size_t(rc.baseRows) * w);
    if (dataBytes && !m8::resolveSpan(rc.view.d_data, dataBytes, out.data)) return false;
    if (rc.view.d_valid_bits) {
        const size_t vBytes = rc.flatIndexedExternal ? 1u : (((size_t(rc.baseRows) + 63u) / 64u) * 8u);
        if (!m8::resolveSpan(rc.view.d_valid_bits, vBytes, out.valid)) return false;
    }
    return true;
}

struct JrParsedNode {
    enum Kind : uint8_t { Empty, Col, Const, BoolReg } kind = Empty;
    uint32_t side = 0u;
    uint32_t colIdx = 0u;
    int32_t dtype = 0;
    int cmpClass = -1;
    uint64_t cLo = 0ull;
    int64_t cHi = 0ll;
    uint32_t boolReg = 0u;
};

bool parseResidualPreds(const TenzzaExprProgramDesc &prog,
                        const TenzzaTableDesc *build,
                        const TenzzaTableDesc *probe,
                        const std::vector<ResolvedCol> &allCols,
                        uint32_t builds,
                        uint32_t probes,
                        JrCfg &cfg) {
    if (!prog.num_instructions || prog.num_instructions > 64u || prog.output_reg >= 64u) return false;
    JrParsedNode regs[64]{};
    uint32_t colSlotMap[128];
    std::fill_n(colSlotMap, 128, UINT32_MAX);
    uint32_t numSlots = 0u;
    uint32_t numPreds = 0u;
    uint32_t numBoolOps = 0u;

    auto ensureSlot = [&](uint32_t side, uint32_t localCol, uint32_t &slotOut) -> bool {
        const uint32_t globalCol = (side == 0u) ? localCol : (build->num_cols + localCol);
        if (globalCol >= 128u || globalCol >= allCols.size()) return false;
        if (colSlotMap[globalCol] != UINT32_MAX) {
            slotOut = colSlotMap[globalCol];
            return true;
        }
        if (numSlots >= 8u) return false;
        JrColDesc desc{};
        if (!resolveJrCol(allCols[globalCol], (side == 0u) ? builds : probes, desc)) return false;
        cfg.cols[numSlots] = desc;
        colSlotMap[globalCol] = numSlots;
        slotOut = numSlots++;
        return true;
    };

    auto pushBoolOp = [&](uint32_t kind, uint32_t a, uint32_t b, uint32_t &dstOut) -> bool {
        if (numBoolOps >= 12u) return false;
        dstOut = numBoolOps;
        cfg.boolOps[numBoolOps++] = JrBoolOp{kind, a, b, dstOut};
        return true;
    };

    auto coerceBoolReg = [&](const JrParsedNode &n, uint32_t &bregOut) -> bool {
        if (n.kind == JrParsedNode::BoolReg) { bregOut = n.boolReg; return true; }
        if (n.kind == JrParsedNode::Col && n.dtype == TENZZA_DTYPE_BOOL) {
            if (numPreds >= 4u) return false;
            JrPred pr{};
            pr.op = TENZZA_EOP_NOT_EQUAL;
            pr.cmpClass = 0u;
            pr.lhsKind = n.side;
            if (!ensureSlot(n.side, n.colIdx, pr.lhsCol)) return false;
            pr.rhsKind = 2u;
            pr.rhsConstLo = 0ull;
            pr.rhsConstHi = 0ll;
            uint32_t pidx = numPreds++;
            cfg.preds[pidx] = pr;
            return pushBoolOp(0u, pidx, 0u, bregOut);
        }
        return false;
    };

    for (uint32_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const auto &ins = prog.instructions[pc];
        if (ins.dst_reg >= 64u) return false;
        JrParsedNode node{};
        switch (ins.opcode) {
            case TENZZA_EOP_COLUMN: {
                const uint32_t gc = ins.src0_reg;
                if (gc >= build->num_cols + probe->num_cols) return false;
                const bool isB = (gc < build->num_cols);
                const int32_t dt = allCols[gc].view.dtype;
                const int cc = jrCmpClass(dt);
                if (cc < 0) return false;
                node.kind = JrParsedNode::Col;
                node.side = isB ? 0u : 1u;
                node.colIdx = isB ? gc : (gc - build->num_cols);
                node.dtype = dt;
                node.cmpClass = cc;
                break;
            }
            case TENZZA_EOP_CONSTANT: {
                if (ins.flags & 1u) return false;
                const int32_t dt = int32_t(ins.result_type);
                const int cc = jrCmpClass(dt);
                if (cc < 0) return false;
                node.kind = JrParsedNode::Const;
                node.dtype = dt;
                node.cmpClass = cc;
                if (cc == 0) {
                    node.cLo = uint64_t(ins.imm_i64);
                    node.cHi = (ins.imm_i64 < 0ll) ? -1ll : 0ll;
                } else if (cc == 1) {
                    node.cLo = uint64_t(ins.imm_i64);
                    node.cHi = 0ll;
                } else if (cc == 2) {
                    node.cLo = uint64_t(ins.imm_i64);
                    node.cHi = static_cast<int64_t>(ins.imm_u64);
                } else if (cc == 3) {
                    double dv = 0.0;
                    std::memcpy(&dv, &ins.imm_i64, 8u);
                    float fv = static_cast<float>(dv);
                    uint32_t fbits = 0u;
                    std::memcpy(&fbits, &fv, 4u);
                    node.cLo = uint64_t(jrF32ToOrdHost(fbits));
                    node.cHi = 0ll;
                } else {
                    node.cLo = jrF64ToOrdHost(uint64_t(ins.imm_i64));
                    node.cHi = 0ll;
                }
                break;
            }
            case TENZZA_EOP_REFERENCE: {
                if (ins.src0_reg >= 64u || regs[ins.src0_reg].kind == JrParsedNode::Empty) return false;
                node = regs[ins.src0_reg];
                break;
            }
            case TENZZA_EOP_CAST: {
                if (ins.src0_reg >= 64u) return false;
                const auto &src = regs[ins.src0_reg];
                if (src.kind != JrParsedNode::Col && src.kind != JrParsedNode::Const) return false;
                const int32_t dstDt = int32_t(ins.result_type);
                const int dstCc = jrCmpClass(dstDt);
                if (dstCc < 0 || dstCc != src.cmpClass) return false;
                if (fixedWidth(dstDt) < fixedWidth(src.dtype)) return false;
                node = src;
                node.dtype = dstDt;
                break;
            }
            case TENZZA_EOP_EQUAL:
            case TENZZA_EOP_NOT_EQUAL:
            case TENZZA_EOP_LESS_THAN:
            case TENZZA_EOP_LESS_THAN_OR_EQUAL:
            case TENZZA_EOP_GREATER_THAN:
            case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
            case TENZZA_EOP_IS_DISTINCT_FROM:
            case TENZZA_EOP_IS_NOT_DISTINCT_FROM: {
                if (ins.src0_reg >= 64u || ins.src1_reg >= 64u || numPreds >= 4u) return false;
                const auto &lhs = regs[ins.src0_reg];
                const auto &rhs = regs[ins.src1_reg];
                if ((lhs.kind != JrParsedNode::Col && lhs.kind != JrParsedNode::Const) ||
                    (rhs.kind != JrParsedNode::Col && rhs.kind != JrParsedNode::Const)) return false;
                if (lhs.cmpClass < 0 || lhs.cmpClass != rhs.cmpClass) return false;
                JrPred pr{};
                pr.op = uint32_t(ins.opcode);
                pr.cmpClass = uint32_t(lhs.cmpClass);
                if (lhs.kind == JrParsedNode::Col) {
                    pr.lhsKind = lhs.side;
                    if (!ensureSlot(lhs.side, lhs.colIdx, pr.lhsCol)) return false;
                } else {
                    pr.lhsKind = 2u;
                    pr.lhsConstLo = lhs.cLo;
                    pr.lhsConstHi = lhs.cHi;
                }
                if (rhs.kind == JrParsedNode::Col) {
                    pr.rhsKind = rhs.side;
                    if (!ensureSlot(rhs.side, rhs.colIdx, pr.rhsCol)) return false;
                } else {
                    pr.rhsKind = 2u;
                    pr.rhsConstLo = rhs.cLo;
                    pr.rhsConstHi = rhs.cHi;
                }
                uint32_t pidx = numPreds++;
                cfg.preds[pidx] = pr;
                node.kind = JrParsedNode::BoolReg;
                if (!pushBoolOp(0u, pidx, 0u, node.boolReg)) return false;
                break;
            }
            case TENZZA_EOP_AND:
            case TENZZA_EOP_OR: {
                if (ins.src0_reg >= 64u || ins.src1_reg >= 64u) return false;
                uint32_t br0 = 0u, br1 = 0u;
                if (!coerceBoolReg(regs[ins.src0_reg], br0) || !coerceBoolReg(regs[ins.src1_reg], br1)) return false;
                node.kind = JrParsedNode::BoolReg;
                if (!pushBoolOp(ins.opcode == TENZZA_EOP_AND ? 1u : 2u, br0, br1, node.boolReg)) return false;
                break;
            }
            case TENZZA_EOP_NOT:
            case TENZZA_EOP_IS_TRUE:
            case TENZZA_EOP_IS_FALSE:
            case TENZZA_EOP_IS_NOT_TRUE:
            case TENZZA_EOP_IS_NOT_FALSE: {
                if (ins.src0_reg >= 64u) return false;
                uint32_t br0 = 0u;
                if (!coerceBoolReg(regs[ins.src0_reg], br0)) return false;
                uint32_t bk = (ins.opcode == TENZZA_EOP_NOT) ? 3u
                            : (ins.opcode == TENZZA_EOP_IS_TRUE) ? 4u
                            : (ins.opcode == TENZZA_EOP_IS_FALSE) ? 5u
                            : (ins.opcode == TENZZA_EOP_IS_NOT_TRUE) ? 6u : 7u;
                node.kind = JrParsedNode::BoolReg;
                if (!pushBoolOp(bk, br0, 0u, node.boolReg)) return false;
                break;
            }
            case TENZZA_EOP_IS_NULL:
            case TENZZA_EOP_IS_NOT_NULL: {
                if (ins.src0_reg >= 64u || regs[ins.src0_reg].kind != JrParsedNode::Col) return false;
                uint32_t cslot = 0u;
                if (!ensureSlot(regs[ins.src0_reg].side, regs[ins.src0_reg].colIdx, cslot)) return false;
                node.kind = JrParsedNode::BoolReg;
                if (!pushBoolOp(ins.opcode == TENZZA_EOP_IS_NULL ? 8u : 9u, cslot, regs[ins.src0_reg].side, node.boolReg)) {
                    return false;
                }
                break;
            }
            default:
                return false;
        }
        regs[ins.dst_reg] = node;
    }

    uint32_t outBr = 0u;
    if (!coerceBoolReg(regs[prog.output_reg], outBr) || numBoolOps == 0u) return false;
    cfg.numPreds = numPreds;
    cfg.numBoolOps = numBoolOps;
    cfg.outBoolReg = outBr;
    return true;
}

// Returns TENZZA_JOIN_OK (0) or negative fatal error on handled, or +1 to fall back to Part 2.
int32_t tryFusedGpuResidualJoin(const TenzzaTableDesc *build,
                                const TenzzaTableDesc *probe,
                                const TenzzaJoinPlanDesc *plan,
                                const TenzzaExprProgramDesc &prog,
                                const std::vector<ResolvedCol> &allCols,
                                TenzzaJoinResultDesc *out,
                                int32_t execVariant) {
    const uint32_t builds = uint32_t(build->row_count);
    const uint32_t probes = uint32_t(probe->row_count);
    const uint32_t kind = uint32_t(plan->join_kind);
    if (!builds || !probes || plan->num_keys != 1u || kind == TENZZA_JOIN_MARK) return 1;
    const auto &ks = plan->keys[0];
    if (ks.is_not_distinct_from || (plan->is_not_distinct_from_mask & 1u) != 0u) return 1;
    if (ks.build_col_idx >= build->num_cols || ks.probe_col_idx >= probe->num_cols) return 1;

    ResolvedCol bkCol, pkCol;
    if (!bkCol.init(build->cols[ks.build_col_idx]) || !pkCol.init(probe->cols[ks.probe_col_idx])) return 1;
    if (!isJrKeyDtype(bkCol.view.dtype) || !isJrKeyDtype(pkCol.view.dtype)) return 1;
    if (jrCmpClass(bkCol.view.dtype) != jrCmpClass(pkCol.view.dtype)) return 1;

    JrCfg cfg{};
    cfg.builds = builds;
    cfg.probes = probes;
    cfg.joinKind = kind;
    if (!resolveJrCol(bkCol, builds, cfg.buildKey) || !resolveJrCol(pkCol, probes, cfg.probeKey)) return 1;
    if (!parseResidualPreds(prog, build, probe, allCols, builds, probes, cfg)) return 1;

    const bool isLeft = (kind == TENZZA_JOIN_LEFT || kind == TENZZA_JOIN_FULL);
    const bool isRight = (kind == TENZZA_JOIN_RIGHT || kind == TENZZA_JOIN_FULL);
    const bool isSemi = (kind == TENZZA_JOIN_SEMI);
    const bool isAnti = (kind == TENZZA_JOIN_ANTI);
    const bool isSingle = (kind == TENZZA_JOIN_SINGLE);
    const bool maskOut = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    const bool filtered = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK) != 0u;
    cfg.hasInMask = filtered ? 1u : 0u;

    const uint64_t *inMaskPtrEarly = filtered ? out->d_mark_valid_bits_out : nullptr;
    const uint32_t maskWordsEarly = uint32_t((uint64_t(probes) + 63ull) / 64ull);

    // Reverse-Probe SEMI/ANTI with L2 Bloom Filter when build cardinality greatly exceeds probes.
    // Builds a tiny L2-resident HT + 512 KB Bloom on `probes` instead of a 1.2 GB HT on `builds`!
    if ((isSemi || isAnti) && probes > 0u && uint64_t(builds) > uint64_t(probes) * 4ull && probes <= (1u << 22)) {
        const uint64_t pHtCap = std::bit_ceil(std::max<uint64_t>(16ull, uint64_t(probes) * 2ull));
        cfg.htMask = uint32_t(pHtCap - 1ull);
        constexpr size_t kBloomBytes = 2u * 1024u * 1024u; // 4M bits -> 100% L2-resident!
        DevBuf pHead, pNext, bloomBuf, probeMatched, statsBuf, inMaskCopy;
        if (!pHead.alloc(size_t(pHtCap) * 4u) || !pNext.alloc(size_t(probes) * 4u) ||
            !bloomBuf.alloc(kBloomBytes) || !probeMatched.alloc(size_t(probes) * 4u) ||
            !statsBuf.alloc(16u)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        if (filtered && maskOut && !inMaskCopy.alloc(size_t(maskWordsEarly) * 8u)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        const void *effInMask = filtered ? (maskOut ? inMaskCopy.ptr : static_cast<const void *>(inMaskPtrEarly))
                                         : pHead.ptr;
        if (maskOut) {
            {
                m8::BatchScope batch;
                if (filtered && !m8::dispatchRW("jr_copy_u64", maskWordsEarly,
                                                {inMaskPtrEarly, inMaskCopy.ptr}, (1u << 1),
                                                &maskWordsEarly, sizeof(maskWordsEarly))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
                if (!m8::fillByte(pHead.ptr, 0xFFu, size_t(pHtCap) * 4u) ||
                    !m8::fillZero(bloomBuf.ptr, kBloomBytes) ||
                    !m8::fillZero(probeMatched.ptr, size_t(probes) * 4u) ||
                    !m8::fillZero(statsBuf.ptr, 16u)) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
                if (!m8::dispatch("jr_rev_build_probe_ht", probes,
                                  {pHead.ptr, pNext.ptr, bloomBuf.ptr, effInMask}, &cfg, sizeof(cfg)) ||
                    !m8::dispatch("jr_rev_scan_build_semi_anti", builds,
                                  {pHead.ptr, pNext.ptr, bloomBuf.ptr, probeMatched.ptr}, &cfg, sizeof(cfg)) ||
                    !m8::dispatch("jr_rev_finalize_mask", size_t(maskWordsEarly) * 64u,
                                  {probeMatched.ptr, effInMask, out->d_mark_valid_bits_out, statsBuf.ptr},
                                  &cfg, sizeof(cfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
            if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            const auto *st = static_cast<const uint32_t *>(statsBuf.ptr);
            out->executed_variant = execVariant;
            out->max_chain_len_observed = 1u;
            out->bloom_pruned_rows = 0ull;
            out->out_match_count = uint64_t(st[0]);
            return TENZZA_JOIN_OK;
        }
        uint64_t effCapR = out->capacity_pairs;
        if (plan->max_output_pairs && plan->max_output_pairs < effCapR) effCapR = plan->max_output_pairs;
        const bool outReadyR = (out->d_probe_row_ids_out != nullptr);
        const uint64_t emitCapR = outReadyR ? effCapR : 0ull;
        DevBuf keepFlag, dummyBuild, offs, indBuf;
        if (!keepFlag.alloc(size_t(probes) * 4u) || !dummyBuild.alloc(16u) ||
            !offs.alloc(size_t(probes) * 4u) || !indBuf.alloc(16u)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        {
            m8::BatchScope batch;
            if (!m8::fillByte(pHead.ptr, 0xFFu, size_t(pHtCap) * 4u) ||
                !m8::fillZero(bloomBuf.ptr, kBloomBytes) ||
                !m8::fillZero(probeMatched.ptr, size_t(probes) * 4u) ||
                !m8::fillZero(statsBuf.ptr, 16u)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            const size_t simdProbes = ((size_t(probes) + 31u) / 32u) * 32u;
            if (!m8::dispatch("jr_rev_build_probe_ht", probes,
                              {pHead.ptr, pNext.ptr, bloomBuf.ptr, effInMask}, &cfg, sizeof(cfg)) ||
                !m8::dispatch("jr_rev_scan_build_semi_anti", builds,
                              {pHead.ptr, pNext.ptr, bloomBuf.ptr, probeMatched.ptr}, &cfg, sizeof(cfg)) ||
                !m8::dispatch("jr_rev_finalize_ids", simdProbes,
                              {probeMatched.ptr, effInMask, keepFlag.ptr, statsBuf.ptr}, &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            TenzzaColumnView inCol{}, outCol{};
            inCol.dtype = outCol.dtype = TENZZA_DTYPE_U32;
            inCol.row_count = outCol.row_count = probes;
            inCol.byte_count = outCol.byte_count = uint64_t(probes) * 4ull;
            inCol.d_data = keepFlag.ptr;
            outCol.d_data = offs.ptr;
            if (tenzza_prim_prefix_sum(&inCol, nullptr, 1u, &outCol, 0) != 0) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            JrIndCfg icfg{uint32_t((probes + 255u) / 256u), 0u, 0u, 0u, emitCapR};
            if (!m8::dispatch("jr_make_indirect_semi", 1u, {statsBuf.ptr, indBuf.ptr}, &icfg, sizeof(icfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            void *dstProbe = out->d_probe_row_ids_out ? static_cast<void *>(out->d_probe_row_ids_out) : dummyBuild.ptr;
            if (out->d_build_row_ids_out) {
                if (!m8::dispatchIndirect("jr_rev_emit_ids_pb", indBuf.ptr, 256u,
                                          {keepFlag.ptr, probeMatched.ptr, offs.ptr, dstProbe, out->d_build_row_ids_out},
                                          &cfg, sizeof(cfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            } else {
                if (!m8::dispatchIndirect("jr_rev_emit_ids_p", indBuf.ptr, 256u,
                                          {keepFlag.ptr, offs.ptr, dstProbe},
                                          &cfg, sizeof(cfg))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const auto *st = static_cast<const uint32_t *>(statsBuf.ptr);
        out->executed_variant = execVariant;
        out->max_chain_len_observed = 1u;
        out->bloom_pruned_rows = 0ull;
        out->out_match_count = uint64_t(st[0]);
        if (plan->max_output_pairs && out->out_match_count > plan->max_output_pairs) {
            return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        }
        if (out->out_match_count > out->capacity_pairs) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        if (out->out_match_count > 0ull && out->d_probe_row_ids_out) {
            m8::markValidRowIds(out->d_probe_row_ids_out, out->out_match_count, probes);
        }
        return TENZZA_JOIN_OK;
    }

    const uint64_t htCap = std::clamp<uint64_t>(std::bit_ceil(uint64_t(builds) * 2ull), 1024ull, 1ull << 24);
    cfg.htMask = uint32_t(htCap - 1ull);
    const bool useBloom = (builds <= 4194304u && probes >= 65536u);
    const bool useInlineKey = (!isLeft && !isRight && !isSemi && !isAnti && !isSingle &&
                               !maskOut && builds <= 4194304u && probes >= 65536u);
    cfg.useBloom = (useBloom ? 1u : 0u) | (useInlineKey ? 2u : 0u);
    constexpr size_t kBloomBytes = 2u * 1024u * 1024u; // 16M-bit single-word blocked 2-hash L2 Bloom

    DevBuf htHead, htNext, bloomBuf, htKeyBuf, statsBuf, inMaskCopy;
    if (!htHead.alloc(size_t(htCap) * 4u) || !htNext.alloc(size_t(builds) * 4u) ||
        (useBloom && !bloomBuf.alloc(kBloomBytes)) ||
        (useInlineKey && !htKeyBuf.alloc(size_t(builds) * 8u)) ||
        !statsBuf.alloc(16u)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    void *bloomPtr = useBloom ? bloomBuf.ptr : htHead.ptr;
    void *htKeyPtr = useInlineKey ? htKeyBuf.ptr : htHead.ptr;

    const uint64_t *inMaskPtr = filtered ? out->d_mark_valid_bits_out : nullptr;
    const uint32_t maskWords = uint32_t((uint64_t(probes) + 63ull) / 64ull);
    if (filtered && maskOut) {
        if (!inMaskCopy.alloc(size_t(maskWords) * 8u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }

    if (maskOut) {
        {
            m8::BatchScope batch;
            if (filtered) {
                if (!m8::dispatchRW("jr_copy_u64", maskWords,
                                    {inMaskPtr, inMaskCopy.ptr}, (1u << 1),
                                    &maskWords, sizeof(maskWords))) {
                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                }
            }
            if (!m8::fillByte(htHead.ptr, 0xFFu, size_t(htCap) * 4u) ||
                (useBloom && !m8::fillZero(bloomBuf.ptr, kBloomBytes)) ||
                !m8::fillZero(statsBuf.ptr, 16u)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (!m8::dispatch("jr_hash_build", builds, {htHead.ptr, htNext.ptr, bloomPtr, htKeyPtr}, &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            const size_t maskGrid = size_t(maskWords) * 64u;
            if (!m8::dispatch("jr_probe_semi_anti_mask", maskGrid,
                              {htHead.ptr, htNext.ptr, bloomPtr, filtered ? inMaskCopy.ptr : nullptr,
                               out->d_mark_valid_bits_out, statsBuf.ptr},
                              &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const auto *st = static_cast<const uint32_t *>(statsBuf.ptr);
        out->executed_variant = execVariant;
        out->max_chain_len_observed = st[1];
        out->bloom_pruned_rows = 0ull;
        out->out_match_count = uint64_t(st[0]);
        return TENZZA_JOIN_OK;
    }

    uint64_t effCap = out->capacity_pairs;
    if (plan->max_output_pairs && plan->max_output_pairs < effCap) effCap = plan->max_output_pairs;
    const bool outPtrsReady = (out->d_probe_row_ids_out != nullptr) &&
                              (isSemi || isAnti || out->d_build_row_ids_out != nullptr);
    const uint64_t emitCap = outPtrsReady ? effCap : 0ull;

    if (isSemi || isAnti || isSingle) {
        DevBuf keepFlag, firstBuild, offs, indBuf;
        if (!keepFlag.alloc(size_t(probes) * 4u) || !firstBuild.alloc(size_t(probes) * 4u) ||
            !offs.alloc(size_t(probes) * 4u) || !indBuf.alloc(16u)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        {
            m8::BatchScope batch;
            if (!m8::fillByte(htHead.ptr, 0xFFu, size_t(htCap) * 4u) ||
                (useBloom && !m8::fillZero(bloomBuf.ptr, kBloomBytes)) ||
                !m8::fillZero(statsBuf.ptr, 16u)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (!m8::dispatch("jr_hash_build", builds, {htHead.ptr, htNext.ptr, bloomPtr, htKeyPtr}, &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            const size_t simdProbes = ((size_t(probes) + 31u) / 32u) * 32u;
            if (!m8::dispatch("jr_probe_semi_anti_single_ids", simdProbes,
                              {htHead.ptr, htNext.ptr, bloomPtr, inMaskPtr, keepFlag.ptr, firstBuild.ptr, statsBuf.ptr},
                              &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            TenzzaColumnView inCol{}, outCol{};
            inCol.dtype = outCol.dtype = TENZZA_DTYPE_U32;
            inCol.row_count = outCol.row_count = probes;
            inCol.byte_count = outCol.byte_count = uint64_t(probes) * 4ull;
            inCol.d_data = keepFlag.ptr;
            outCol.d_data = offs.ptr;
            if (tenzza_prim_prefix_sum(&inCol, nullptr, 1u, &outCol, 0) != 0) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            JrIndCfg icfg{uint32_t((probes + 255u) / 256u), 0u, isSingle ? 1u : 0u, 0u, emitCap};
            if (!m8::dispatch("jr_make_indirect_semi", 1u, {statsBuf.ptr, indBuf.ptr}, &icfg, sizeof(icfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (!m8::dispatchIndirect("jr_emit_semi_anti_ids", indBuf.ptr, 256u,
                                      {keepFlag.ptr, firstBuild.ptr, offs.ptr,
                                       out->d_probe_row_ids_out, out->d_build_row_ids_out},
                                      &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const auto *st = static_cast<const uint32_t *>(statsBuf.ptr);
        if (isSingle && st[2] != 0u) return TENZZA_JOIN_SINGLE_MULTI_MATCH;
        const uint64_t total = uint64_t(st[0]);
        out->executed_variant = execVariant;
        out->max_chain_len_observed = st[1];
        out->bloom_pruned_rows = 0ull;
        out->out_match_count = total;
        if (!total) return TENZZA_JOIN_OK;
        if (total > out->capacity_pairs || (plan->max_output_pairs && total > plan->max_output_pairs)) {
            return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        }
        if (!outPtrsReady) return TENZZA_JOIN_ERR_INVALID_ARG;
        m8::markValidRowIds(out->d_probe_row_ids_out, total, probes);
        return TENZZA_JOIN_OK;
    }

    // INNER: 1-pass L2-Bloom + SIMD-coalesced direct atomic-append (0 counts/offs scratch, 0 prefix sum!)
    if (!isLeft && !isRight && emitCap <= 0xFFFFFFFFull && builds <= (1u << 26)) {
        DevBuf outCount64;
        if (!outCount64.alloc(8u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        cfg.capPairs = emitCap;
        void *dstP = outPtrsReady ? static_cast<void *>(out->d_probe_row_ids_out) : statsBuf.ptr;
        void *dstB = outPtrsReady ? static_cast<void *>(out->d_build_row_ids_out) : statsBuf.ptr;
        {
            m8::BatchScope batch;
            if (!m8::fillByte(htHead.ptr, 0xFFu, size_t(htCap) * 4u) ||
                (useBloom && !m8::fillZero(bloomBuf.ptr, kBloomBytes)) ||
                !m8::fillZero(statsBuf.ptr, 16u) ||
                !m8::fillZero(outCount64.ptr, 8u)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (!m8::dispatch("jr_hash_build", builds, {htHead.ptr, htNext.ptr, bloomPtr, htKeyPtr}, &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            const size_t simdProbes = ((size_t(probes) + 31u) / 32u) * 32u;
            if (!m8::dispatch("jr_probe_inner_append", simdProbes,
                              {htHead.ptr, htNext.ptr, bloomPtr, htKeyPtr, inMaskPtr,
                               outCount64.ptr, dstP, dstB, statsBuf.ptr},
                              &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const uint64_t total = static_cast<const uint64_t *>(outCount64.ptr)[0];
        const auto *st = static_cast<const uint32_t *>(statsBuf.ptr);
        out->executed_variant = execVariant;
        out->max_chain_len_observed = st[1];
        out->bloom_pruned_rows = 0ull;
        out->out_match_count = total;
        if (!total) return TENZZA_JOIN_OK;
        if (total > out->capacity_pairs || (plan->max_output_pairs && total > plan->max_output_pairs)) {
            return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        }
        if (!outPtrsReady) return TENZZA_JOIN_ERR_INVALID_ARG;
        m8::markValidRowIds(out->d_probe_row_ids_out, total, probes);
        m8::markValidRowIds(out->d_build_row_ids_out, total, builds);
        return TENZZA_JOIN_OK;
    }

    // LEFT / RIGHT / FULL
    const uint64_t countN = uint64_t(probes) + (isRight ? uint64_t(builds) : 0ull);
    DevBuf buildMatched, countsBuf, offsBuf, indProbe, indRight;
    if ((isRight && !buildMatched.alloc(size_t(builds) * 4u)) ||
        !countsBuf.alloc(size_t(countN + 1ull) * 8u) ||
        !offsBuf.alloc(size_t(countN + 1ull) * 8u) ||
        !indProbe.alloc(16u) ||
        (isRight && !indRight.alloc(16u))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    {
        m8::BatchScope batch;
        if (!m8::fillByte(htHead.ptr, 0xFFu, size_t(htCap) * 4u) ||
            (useBloom && !m8::fillZero(bloomBuf.ptr, kBloomBytes)) ||
            !m8::fillZero(statsBuf.ptr, 16u) ||
            !m8::fillZero(countsBuf.ptr, size_t(countN + 1ull) * 8u) ||
            (isRight && !m8::fillZero(buildMatched.ptr, size_t(builds) * 4u))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (!m8::dispatch("jr_hash_build", builds, {htHead.ptr, htNext.ptr, bloomPtr, htKeyPtr}, &cfg, sizeof(cfg))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        const size_t simdProbes = ((size_t(probes) + 31u) / 32u) * 32u;
        if (!m8::dispatch("jr_probe_pairs_count", simdProbes,
                          {htHead.ptr, htNext.ptr, bloomPtr, inMaskPtr, buildMatched.ptr, countsBuf.ptr, statsBuf.ptr},
                          &cfg, sizeof(cfg))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (isRight) {
            if (!m8::dispatch("jr_right_unmatched_count", builds,
                              {buildMatched.ptr, countsBuf.ptr}, &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        TenzzaColumnView inCol{}, outCol{};
        inCol.dtype = outCol.dtype = TENZZA_DTYPE_U64;
        inCol.row_count = outCol.row_count = countN + 1ull;
        inCol.byte_count = outCol.byte_count = (countN + 1ull) * 8ull;
        inCol.d_data = countsBuf.ptr;
        outCol.d_data = offsBuf.ptr;
        if (tenzza_prim_prefix_sum(&inCol, nullptr, 1u, &outCol, 0) != 0) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        JrIndCfg icfg{uint32_t((probes + 255u) / 256u),
                      isRight ? uint32_t((builds + 255u) / 256u) : 0u,
                      0u, uint32_t(countN), emitCap};
        if (!m8::dispatch("jr_make_indirect_pairs", 1u,
                          {offsBuf.ptr, indProbe.ptr, isRight ? indRight.ptr : nullptr},
                          &icfg, sizeof(icfg))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (!m8::dispatchIndirect("jr_probe_pairs_emit", indProbe.ptr, 256u,
                                  {htHead.ptr, htNext.ptr, inMaskPtr, offsBuf.ptr,
                                   out->d_probe_row_ids_out, out->d_build_row_ids_out},
                                  &cfg, sizeof(cfg))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (isRight) {
            if (!m8::dispatchIndirect("jr_right_unmatched_emit", indRight.ptr, 256u,
                                      {buildMatched.ptr, offsBuf.ptr,
                                       out->d_probe_row_ids_out, out->d_build_row_ids_out},
                                      &cfg, sizeof(cfg))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    const uint64_t total = static_cast<const uint64_t *>(offsBuf.ptr)[countN];
    const auto *st = static_cast<const uint32_t *>(statsBuf.ptr);
    out->executed_variant = execVariant;
    out->max_chain_len_observed = st[1];
    out->bloom_pruned_rows = 0ull;
    out->out_match_count = total;
    if (!total) return TENZZA_JOIN_OK;
    if (total > out->capacity_pairs || (plan->max_output_pairs && total > plan->max_output_pairs)) {
        return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    }
    if (!outPtrsReady) return TENZZA_JOIN_ERR_INVALID_ARG;
    if (!isRight) m8::markValidRowIds(out->d_probe_row_ids_out, total, probes);
    if (!isLeft && out->d_build_row_ids_out) m8::markValidRowIds(out->d_build_row_ids_out, total, builds);
    return TENZZA_JOIN_OK;
}
} // namespace

int32_t tryFastEquiPlusNonEquiResidualJoin(const TenzzaTableDesc *build,
                                           const TenzzaTableDesc *probe,
                                           const TenzzaJoinPlanDesc *plan,
                                           TenzzaJoinResultDesc *out,
                                           int32_t dev) try {
    if (dev != 0 || !build || !probe || !plan || !out || !build->cols || !probe->cols) return 1;
    if (build->row_count == 0ull || probe->row_count == 0ull ||
        build->row_count > uint64_t(INT32_MAX) || probe->row_count > uint64_t(INT32_MAX)) {
        return 1;
    }
    if ((plan->plan_flags & ~7u) != 0u || plan->bloom_pushdown_or_null != nullptr) return 1;
    const uint32_t kind = uint32_t(plan->join_kind);
    if (kind > 7u || kind == TENZZA_JOIN_MARK) return 1;
    const bool isSemi = (kind == TENZZA_JOIN_SEMI);
    const bool isAnti = (kind == TENZZA_JOIN_ANTI);
    if ((plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BUILD_DEDUP) && !isSemi && !isAnti) return 1;
    const bool maskOut = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    const bool filtered = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK) != 0u;
    if ((maskOut && !(isSemi || isAnti)) || (maskOut && !out->d_mark_valid_bits_out) ||
        (filtered && !out->d_mark_valid_bits_out)) {
        return 1;
    }
    if (plan->num_keys < 2u || plan->num_keys > 5u || !plan->keys) return 1;
    if (build->num_cols > 128u || probe->num_cols > 128u ||
        build->num_cols + probe->num_cols > 128u) {
        return 1;
    }
    if (plan->variant_hint == TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE ||
        plan->variant_hint == TENZZA_JOIN_VARIANT_J5_RANGE_NLJ) {
        return 1;
    }

    uint32_t eqIdx = UINT32_MAX;
    uint32_t nonEqIdx[4]{};
    uint32_t numNonEq = 0u;
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const auto &ks = plan->keys[k];
        if (ks.collation_is_non_binary || ks.has_expr_key ||
            ks.build_expr_or_null || ks.probe_expr_or_null) {
            return 1;
        }
        if (ks.is_not_distinct_from || (plan->is_not_distinct_from_mask & (1u << k)) != 0u) {
            return 1;
        }
        if (ks.build_col_idx >= build->num_cols || ks.probe_col_idx >= probe->num_cols) return 1;
        const int32_t bDt = build->cols[ks.build_col_idx].dtype;
        const int32_t pDt = probe->cols[ks.probe_col_idx].dtype;
        if (bDt != pDt) return 1;
        if (ks.cmp_op == TENZZA_JOIN_CMP_EQ) {
            if (eqIdx != UINT32_MAX || !isJrKeyDtype(bDt)) return 1;
            eqIdx = k;
        } else if (ks.cmp_op >= TENZZA_JOIN_CMP_LT && ks.cmp_op <= TENZZA_JOIN_CMP_NEQ) {
            if (numNonEq >= 4u || jrCmpClass(bDt) < 0) return 1;
            nonEqIdx[numNonEq++] = k;
        } else {
            return 1;
        }
    }
    if (eqIdx == UINT32_MAX || numNonEq == 0u) return 1;

    const uint32_t totalCols = build->num_cols + probe->num_cols;
    std::vector<ResolvedCol> allCols(totalCols);
    bool colInit[128]{};
    for (uint32_t i = 0u; i < numNonEq; ++i) {
        const auto &ks = plan->keys[nonEqIdx[i]];
        const uint32_t bc = ks.build_col_idx;
        const uint32_t pcIdx = build->num_cols + ks.probe_col_idx;
        if (!colInit[bc]) {
            if (!allCols[bc].init(build->cols[bc])) return 1;
            colInit[bc] = true;
        }
        if (!colInit[pcIdx]) {
            if (!allCols[pcIdx].init(probe->cols[ks.probe_col_idx])) return 1;
            colInit[pcIdx] = true;
        }
    }

    TenzzaExprProgramDesc prog{};
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = uint8_t(totalCols);
    uint16_t pc = 0u;
    uint8_t nextReg = 0u;
    uint8_t accReg = 0u;
    for (uint32_t i = 0u; i < numNonEq; ++i) {
        const auto &ks = plan->keys[nonEqIdx[i]];
        uint8_t cmpOp = 0u;
        switch (ks.cmp_op) {
            case TENZZA_JOIN_CMP_LT:  cmpOp = TENZZA_EOP_LESS_THAN; break;
            case TENZZA_JOIN_CMP_LE:  cmpOp = TENZZA_EOP_LESS_THAN_OR_EQUAL; break;
            case TENZZA_JOIN_CMP_GT:  cmpOp = TENZZA_EOP_GREATER_THAN; break;
            case TENZZA_JOIN_CMP_GE:  cmpOp = TENZZA_EOP_GREATER_THAN_OR_EQUAL; break;
            case TENZZA_JOIN_CMP_NEQ: cmpOp = TENZZA_EOP_NOT_EQUAL; break;
            default: return 1;
        }
        const uint8_t pReg = nextReg++;
        auto &insP = prog.instructions[pc++];
        insP.opcode = TENZZA_EOP_COLUMN;
        insP.dst_reg = pReg;
        insP.src0_reg = uint8_t(build->num_cols + ks.probe_col_idx);
        insP.result_type = uint8_t(probe->cols[ks.probe_col_idx].dtype);

        const uint8_t bReg = nextReg++;
        auto &insB = prog.instructions[pc++];
        insB.opcode = TENZZA_EOP_COLUMN;
        insB.dst_reg = bReg;
        insB.src0_reg = uint8_t(ks.build_col_idx);
        insB.result_type = uint8_t(build->cols[ks.build_col_idx].dtype);

        const uint8_t cmpReg = nextReg++;
        auto &insC = prog.instructions[pc++];
        insC.opcode = cmpOp;
        insC.dst_reg = cmpReg;
        insC.src0_reg = pReg; // PROBE <cmp_op> BUILD
        insC.src1_reg = bReg;
        insC.result_type = TENZZA_DTYPE_BOOL;

        if (i == 0u) {
            accReg = cmpReg;
        } else {
            const uint8_t andReg = nextReg++;
            auto &insA = prog.instructions[pc++];
            insA.opcode = TENZZA_EOP_AND;
            insA.dst_reg = andReg;
            insA.src0_reg = accReg;
            insA.src1_reg = cmpReg;
            insA.result_type = TENZZA_DTYPE_BOOL;
            accReg = andReg;
        }
    }
    prog.num_instructions = pc;
    prog.output_reg = accReg;
    prog.max_live_regs = nextReg;

    TenzzaJoinKeySpec eqKey = plan->keys[eqIdx];
    TenzzaJoinPlanDesc subPlan = *plan;
    subPlan.num_keys = 1u;
    subPlan.keys = &eqKey;
    subPlan.is_not_distinct_from_mask = 0u;
    subPlan.residual_expr_or_null = &prog;

    const int32_t execVariant =
        (plan->variant_hint != TENZZA_JOIN_VARIANT_AUTO)
            ? plan->variant_hint
            : ((isSemi || isAnti) ? TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM
                                  : (build->row_count <= 4096ull
                                         ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                         : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE));
    const int32_t gpuRc =
        tryFusedGpuResidualJoin(build, probe, &subPlan, prog, allCols, out, execVariant);
    return (gpuRc <= 0) ? gpuRc : 1;
} catch (...) {
    return 1;
}

int32_t evalJoinWithResidual(const TenzzaTableDesc *build, const TenzzaTableDesc *probe,
                             const TenzzaJoinPlanDesc *plan, TenzzaJoinResultDesc *out, int32_t dev) try {
    if (dev || !build || !probe || !plan || !out || !plan->residual_expr_or_null) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    const TenzzaExprProgramDesc &prog = *plan->residual_expr_or_null;
    if (prog.collation_is_non_binary) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].collation_is_non_binary) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
    }
    if (plan->plan_flags & ~7u) return TENZZA_JOIN_ERR_UNSUPPORTED;
    if (plan->num_keys > 16u || uint32_t(plan->join_kind) > 7u ||
        build->row_count > INT32_MAX || probe->row_count > INT32_MAX) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    const uint32_t builds = uint32_t(build->row_count);
    const uint32_t probes = uint32_t(probe->row_count);
    const uint32_t kind = uint32_t(plan->join_kind);
    const bool isLeft = (kind == TENZZA_JOIN_LEFT || kind == TENZZA_JOIN_FULL);
    const bool isRight = (kind == TENZZA_JOIN_RIGHT || kind == TENZZA_JOIN_FULL);
    const bool isSemi = (kind == TENZZA_JOIN_SEMI);
    const bool isAnti = (kind == TENZZA_JOIN_ANTI);
    const bool isMark = (kind == TENZZA_JOIN_MARK);
    const bool isSingle = (kind == TENZZA_JOIN_SINGLE);
    const bool maskOut = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    const bool filtered = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK) != 0u;
    if ((maskOut && !(isSemi || isAnti)) ||
        (probes && ((isMark && !out->d_mark_values_out) ||
                    (maskOut && !out->d_mark_valid_bits_out) ||
                    (filtered && (isMark ? !out->d_probe_row_ids_out : !out->d_mark_valid_bits_out))))) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if ((plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BUILD_DEDUP) && !isSemi && !isAnti && !isMark) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    if (prog.output_dtype != TENZZA_DTYPE_BOOL) return TENZZA_JOIN_ERR_INVALID_ARG;

    const uint32_t totalCols = build->num_cols + probe->num_cols;
    std::vector<bool> usedCols(totalCols, false);
    for (uint32_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const auto &ins = prog.instructions[pc];
        if (ins.opcode == TENZZA_EOP_COLUMN) {
            if (ins.src0_reg >= totalCols) return TENZZA_JOIN_ERR_INVALID_ARG;
            usedCols[ins.src0_reg] = true;
        }
    }
    std::vector<ResolvedCol> allCols(totalCols);
    for (uint32_t c = 0u; c < totalCols; ++c) {
        const TenzzaColumnView &src = (c < build->num_cols) ? build->cols[c] : probe->cols[c - build->num_cols];
        if (usedCols[c]) {
            if (!allCols[c].init(src)) return TENZZA_JOIN_ERR_UNSUPPORTED;
        } else {
            allCols[c].view.dtype = src.dtype;
        }
    }

    int32_t execVariant = (plan->variant_hint != TENZZA_JOIN_VARIANT_AUTO)
                              ? plan->variant_hint
                              : (plan->num_keys == 0u ? TENZZA_JOIN_VARIANT_J5_RANGE_NLJ
                                                      : (builds <= 4096u ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST
                                                                         : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE));
    uint64_t bloomPrunedRows = 0ull;
    DevBuf bloomOutMask;
    if (plan->bloom_pushdown_or_null != nullptr && plan->num_keys > 0u && probes > 0u) {
        bool allEqKeys = true;
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (plan->keys[k].cmp_op != 0) { allEqKeys = false; break; }
        }
        if (allEqKeys) {
            const uint32_t mWords = uint32_t((uint64_t(probes) + 63ull) / 64ull);
            const uint64_t *inMaskB = filtered
                ? (isMark ? reinterpret_cast<const uint64_t *>(out->d_probe_row_ids_out)
                          : out->d_mark_valid_bits_out)
                : nullptr;
            if (!bloomOutMask.alloc(size_t(mWords) * 8u)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            uint64_t surviving = 0ull;
            int32_t brc = tenzza_join_bloom_probe_bitmask(
                plan->bloom_pushdown_or_null, probe, plan->keys, plan->num_keys, inMaskB,
                static_cast<uint64_t *>(bloomOutMask.ptr), &surviving, dev);
            if (brc == TENZZA_JOIN_OK) {
                uint64_t activeBefore = probes;
                if (inMaskB) {
                    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                    activeBefore = 0ull;
                    for (uint32_t w = 0u; w < mWords; ++w) {
                        uint64_t v = inMaskB[w];
                        if (w + 1u == mWords && (probes & 63u)) v &= ((1ull << (probes & 63u)) - 1ull);
                        activeBefore += uint64_t(__builtin_popcountll(v));
                    }
                }
                if (activeBefore >= surviving) bloomPrunedRows = activeBefore - surviving;
            }
        }
    }

    if (builds > 0u && probes > 0u && plan->num_keys == 1u && !isMark) {
        int32_t gpuRc = tryFusedGpuResidualJoin(build, probe, plan, prog, allCols, out, execVariant);
        if (gpuRc <= 0) {
            if (gpuRc == TENZZA_JOIN_OK) out->bloom_pruned_rows = bloomPrunedRows;
            return gpuRc;
        }
    }

    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

    const uint64_t *probeMaskPtr = filtered
        ? (isMark ? reinterpret_cast<const uint64_t *>(out->d_probe_row_ids_out)
                  : out->d_mark_valid_bits_out)
        : nullptr;
    // Copy probe filter mask up front so in-place BITMASK_OUT never clobbers it while reading!
    std::vector<uint64_t> savedProbeMask;
    if (filtered && probes > 0u) {
        size_t mw = (size_t(probes) + 63u) / 64u;
        savedProbeMask.assign(probeMaskPtr, probeMaskPtr + mw);
    }
    const uint64_t *effProbeMask = savedProbeMask.empty() ? nullptr : savedProbeMask.data();

    // Track per-row match state
    std::vector<uint8_t> probeMatched(probes, 0u);
    std::vector<int32_t> probeFirstBuild(isSemi || isSingle ? probes : 0u, -1);
    std::vector<uint8_t> buildMatched(isRight ? builds : 0u, 0u);
    std::vector<uint8_t> markNull(isMark ? probes : 0u, 0u);
    std::vector<int32_t> keptP, keptB;

    auto processCandidates = [&](const int32_t *pIds, const int32_t *bIds, size_t count,
                                 bool forceUnknown = false) -> int32_t {
        std::vector<int8_t> tri;
        for (size_t off = 0u; off < count; off += kChunkPairs) {
            const size_t chunk = std::min<size_t>(kChunkPairs, count - off);
            int32_t rc = evalResidualChunk(prog, allCols, usedCols, build->num_cols,
                                           bIds + off, pIds + off, chunk, tri, dev);
            if (rc != TENZZA_JOIN_OK) return rc;
            for (size_t i = 0u; i < chunk; ++i) {
                const int32_t p = pIds[off + i];
                const int32_t b = bIds[off + i];
                const int8_t tv = tri[i];
                if (forceUnknown) {
                    // Equi-key was NULL (UNKNOWN); UNKNOWN AND FALSE = FALSE, UNKNOWN AND TRUE/UNKNOWN = UNKNOWN
                    if (isMark && tv != 0) markNull[uint32_t(p)] = 1u;
                    continue;
                }
                if (tv == 1) {
                    if (isSingle) {
                        if (probeMatched[uint32_t(p)]) return TENZZA_JOIN_SINGLE_MULTI_MATCH;
                        probeMatched[uint32_t(p)] = 1u;
                        probeFirstBuild[uint32_t(p)] = b;
                    } else if (isSemi || isAnti) {
                        if (!probeMatched[uint32_t(p)]) {
                            probeMatched[uint32_t(p)] = 1u;
                            if (isSemi) probeFirstBuild[uint32_t(p)] = b;
                        }
                    } else if (isMark) {
                        probeMatched[uint32_t(p)] = 1u;
                    } else {
                        probeMatched[uint32_t(p)] = 1u;
                        if (isRight) buildMatched[uint32_t(b)] = 1u;
                        keptP.push_back(p);
                        keptB.push_back(b);
                    }
                } else if (tv < 0 && isMark) {
                    markNull[uint32_t(p)] = 1u;
                }
            }
        }
        return TENZZA_JOIN_OK;
    };

    uint32_t maxChain = 0u;

    if (builds > 0u && probes > 0u) {
        if (plan->num_keys > 0u) {
            TenzzaJoinPlanDesc subPlan = *plan;
            subPlan.residual_expr_or_null = nullptr;
            subPlan.join_kind = TENZZA_JOIN_INNER;
            subPlan.enable_zero_mat_agg_sink = 0u;
            subPlan.chained_agg_plan_or_null = nullptr;
            subPlan.plan_flags = uint8_t(plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK);
            subPlan.max_output_pairs = 0ull;

            DevBuf subMaskBuf;
            if (filtered) {
                size_t mb = savedProbeMask.size() * 8u;
                if (!subMaskBuf.alloc(mb)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
                std::memcpy(subMaskBuf.ptr, savedProbeMask.data(), mb);
            }
            uint64_t cap = std::max<uint64_t>(4096ull, uint64_t(probes) * 2ull);
            DevBuf candP, candB;
            TenzzaJoinResultDesc subOut{};
            int32_t subRc = TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
            for (int attempt = 0; attempt < 20; ++attempt) {
                if (!candP.alloc(size_t(cap) * 4u) || !candB.alloc(size_t(cap) * 4u)) {
                    return TENZZA_JOIN_ERR_DEVICE_ALLOC;
                }
                subOut = {};
                subOut.capacity_pairs = cap;
                subOut.d_probe_row_ids_out = static_cast<int32_t *>(candP.ptr);
                subOut.d_build_row_ids_out = static_cast<int32_t *>(candB.ptr);
                subOut.d_mark_valid_bits_out = filtered ? static_cast<uint64_t *>(subMaskBuf.ptr) : nullptr;
                subRc = tenzza_join_spec_eval(build, probe, &subPlan, &subOut, dev);
                if (subRc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) {
                    cap = std::max<uint64_t>(cap * 2ull, subOut.out_match_count + 1024ull);
                    continue;
                }
                break;
            }
            if (subRc != TENZZA_JOIN_OK) return subRc;
            if (m8::hasPendingWork() && !m8::flush()) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            if (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO) execVariant = subOut.executed_variant;
            maxChain = subOut.max_chain_len_observed;
            if (subOut.out_match_count > 0ull) {
                int32_t prc = processCandidates(static_cast<const int32_t *>(candP.ptr),
                                                static_cast<const int32_t *>(candB.ptr),
                                                size_t(subOut.out_match_count), false);
                if (prc != TENZZA_JOIN_OK) return prc;
            }
            // For MARK joins with equi-keys + residual, also propagate 3VL NULLs from NULL equi-keys!
            if (isMark) {
                std::vector<uint8_t> bKeyNull(builds, 0u), pKeyNull(probes, 0u);
                bool anyBNull = false, anyPNull = false;
                for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                    const auto &ks = plan->keys[k];
                    if (ks.is_not_distinct_from || (plan->is_not_distinct_from_mask & (1u << k))) continue;
                    ResolvedCol bk, pk;
                    if (!bk.init(build->cols[ks.build_col_idx]) || !pk.init(probe->cols[ks.probe_col_idx])) continue;
                    for (uint32_t b = 0u; b < builds; ++b) {
                        uint64_t rb = bk.view.d_indexed_row_ids ? uint64_t(bk.view.d_indexed_row_ids[b]) : b;
                        bool ok = !bk.isConstNull && (!bk.view.d_indexed_row_ids || bk.view.d_indexed_row_ids[b] >= 0) &&
                                  bitValid(bk.view.d_valid_bits, rb);
                        if (ok && bk.isDict) {
                            uint32_t cd = bk.view.d_dict_codes[rb];
                            ok = (cd != UINT32_MAX && cd < bk.view.dict_cardinality && bitValid(bk.view.d_dict_valid_bits, cd));
                        }
                        if (!ok) { bKeyNull[b] = 1u; anyBNull = true; }
                    }
                    for (uint32_t p = 0u; p < probes; ++p) {
                        if (probeMatched[p] || !bitValid(effProbeMask, p)) continue;
                        uint64_t rp = pk.view.d_indexed_row_ids ? uint64_t(pk.view.d_indexed_row_ids[p]) : p;
                        bool ok = !pk.isConstNull && (!pk.view.d_indexed_row_ids || pk.view.d_indexed_row_ids[p] >= 0) &&
                                  bitValid(pk.view.d_valid_bits, rp);
                        if (ok && pk.isDict) {
                            uint32_t cd = pk.view.d_dict_codes[rp];
                            ok = (cd != UINT32_MAX && cd < pk.view.dict_cardinality && bitValid(pk.view.d_dict_valid_bits, cd));
                        }
                        if (!ok) { pKeyNull[p] = 1u; anyPNull = true; }
                    }
                }
                if (anyBNull || anyPNull) {
                    std::vector<int32_t> np, nb;
                    np.reserve(kChunkPairs);
                    nb.reserve(kChunkPairs);
                    auto flushNullPairs = [&]() -> int32_t {
                        if (np.empty()) return TENZZA_JOIN_OK;
                        int32_t rc = processCandidates(np.data(), nb.data(), np.size(), true);
                        np.clear(); nb.clear();
                        return rc;
                    };
                    for (uint32_t p = 0u; p < probes; ++p) {
                        if (probeMatched[p] || markNull[p] || !bitValid(effProbeMask, p)) continue;
                        for (uint32_t b = 0u; b < builds; ++b) {
                            if (!pKeyNull[p] && !bKeyNull[b]) continue;
                            np.push_back(int32_t(p));
                            nb.push_back(int32_t(b));
                            if (np.size() >= kChunkPairs) {
                                int32_t rc = flushNullPairs();
                                if (rc != TENZZA_JOIN_OK) return rc;
                            }
                        }
                    }
                    int32_t rc = flushNullPairs();
                    if (rc != TENZZA_JOIN_OK) return rc;
                }
            }
        } else {
            // Cross-product + residual (num_keys == 0)
            maxChain = builds;
            std::vector<int32_t> cp, cb;
            cp.reserve(kChunkPairs);
            cb.reserve(kChunkPairs);
            auto flushChunk = [&]() -> int32_t {
                if (cp.empty()) return TENZZA_JOIN_OK;
                int32_t rc = processCandidates(cp.data(), cb.data(), cp.size(), false);
                cp.clear(); cb.clear();
                return rc;
            };
            for (uint32_t p = 0u; p < probes; ++p) {
                if (!bitValid(effProbeMask, p)) continue;
                for (uint32_t b = 0u; b < builds; ++b) {
                    cp.push_back(int32_t(p));
                    cb.push_back(int32_t(b));
                    if (cp.size() >= kChunkPairs) {
                        int32_t rc = flushChunk();
                        if (rc != TENZZA_JOIN_OK) return rc;
                    }
                }
            }
            int32_t rc = flushChunk();
            if (rc != TENZZA_JOIN_OK) return rc;
        }
    }

    out->executed_variant = execVariant;
    out->max_chain_len_observed = maxChain;
    out->bloom_pruned_rows = bloomPrunedRows;

    if (isMark) {
        out->out_match_count = probes;
        if (!probes) return TENZZA_JOIN_OK;
        size_t mw = (size_t(probes) + 63u) / 64u;
        if (out->d_mark_valid_bits_out) std::memset(out->d_mark_valid_bits_out, 0, mw * 8u);
        for (uint32_t p = 0u; p < probes; ++p) {
            if (!bitValid(effProbeMask, p)) {
                out->d_mark_values_out[p] = 0u;
                continue;
            }
            if (probeMatched[p]) {
                out->d_mark_values_out[p] = 1u;
                if (out->d_mark_valid_bits_out) out->d_mark_valid_bits_out[p >> 6u] |= (1ull << (p & 63u));
            } else if (markNull[p]) {
                out->d_mark_values_out[p] = 0u;
            } else {
                out->d_mark_values_out[p] = 0u;
                if (out->d_mark_valid_bits_out) out->d_mark_valid_bits_out[p >> 6u] |= (1ull << (p & 63u));
            }
        }
        return TENZZA_JOIN_OK;
    }

    if (maskOut) {
        uint64_t matches = 0ull;
        if (out->d_mark_valid_bits_out && probes) {
            size_t mw = (size_t(probes) + 63u) / 64u;
            std::memset(out->d_mark_valid_bits_out, 0, mw * 8u);
            for (uint32_t p = 0u; p < probes; ++p) {
                bool ok = bitValid(effProbeMask, p) && (isSemi ? (probeMatched[p] != 0u) : (probeMatched[p] == 0u));
                if (ok) {
                    ++matches;
                    out->d_mark_valid_bits_out[p >> 6u] |= (1ull << (p & 63u));
                }
            }
        }
        out->out_match_count = matches;
        return TENZZA_JOIN_OK;
    }

    // Build final output pairs vector for SEMI / ANTI / SINGLE / LEFT / RIGHT / FULL / INNER
    if (isSemi || isAnti || isSingle) {
        keptP.clear();
        keptB.clear();
        for (uint32_t p = 0u; p < probes; ++p) {
            if (!bitValid(effProbeMask, p)) continue;
            if (isSemi && probeMatched[p]) {
                keptP.push_back(int32_t(p));
                keptB.push_back(probeFirstBuild[p]);
            } else if (isAnti && !probeMatched[p]) {
                keptP.push_back(int32_t(p));
                keptB.push_back(-1);
            } else if (isSingle) {
                keptP.push_back(int32_t(p));
                keptB.push_back(probeMatched[p] ? probeFirstBuild[p] : -1);
            }
        }
    } else {
        if (isLeft) {
            for (uint32_t p = 0u; p < probes; ++p) {
                if (bitValid(effProbeMask, p) && !probeMatched[p]) {
                    keptP.push_back(int32_t(p));
                    keptB.push_back(-1);
                }
            }
        }
        if (isRight) {
            for (uint32_t b = 0u; b < builds; ++b) {
                if (!buildMatched[b]) {
                    keptP.push_back(-1);
                    keptB.push_back(int32_t(b));
                }
            }
        }
    }

    const uint64_t total = keptP.size();
    out->out_match_count = total;
    if (!total) return TENZZA_JOIN_OK;
    if (total > out->capacity_pairs || (plan->max_output_pairs && total > plan->max_output_pairs)) {
        return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    }
    if (!out->d_probe_row_ids_out || (!isSemi && !isAnti && !out->d_build_row_ids_out)) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    std::memcpy(out->d_probe_row_ids_out, keptP.data(), size_t(total) * 4u);
    if (out->d_build_row_ids_out) {
        std::memcpy(out->d_build_row_ids_out, keptB.data(), size_t(total) * 4u);
    }
    if (!isRight) m8::markValidRowIds(out->d_probe_row_ids_out, total, probes);
    if (!isLeft && !isSemi && !isAnti && !isSingle && out->d_build_row_ids_out) {
        m8::markValidRowIds(out->d_build_row_ids_out, total, builds);
    }
    return TENZZA_JOIN_OK;
} catch (...) {
    return TENZZA_JOIN_ERR_DEVICE_ALLOC;
}
} // namespace m8
