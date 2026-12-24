// SPDX-License-Identifier: Apache-2.0
// Zero-flush UMA small-batch expression VM & bitmask evaluator for Apple Silicon unified memory.
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_join_api.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace m8 {
namespace {
constexpr uint64_t kUmaExprRowLimit = 4096ull;

struct HostVal {
    __int128 bits = 0;
    double fval = 0.0;
    uint8_t type = 0;
    bool valid = false;
    bool error = false;
};

inline bool isFloatDt(int dt) { return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64; }
inline bool isSignedIntDt(int dt) { return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64; }
inline bool isUnsignedIntDt(int dt) {
    return (dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL;
}
inline bool isScalarDt(int dt) {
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
inline bool hostBit(const uint64_t *bits, uint32_t r) {
    return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
}
inline bool valTruth(const HostVal &v) {
    if (isFloatDt(v.type)) return v.fval != 0.0;
    return v.bits != 0;
}
inline double valAsDouble(const HostVal &v) {
    if (isFloatDt(v.type)) return v.fval;
    if (isUnsignedIntDt(v.type)) return static_cast<double>(static_cast<unsigned __int128>(v.bits));
    return static_cast<double>(v.bits);
}
inline __int128 pow10I128(uint32_t w) {
    __int128 p = 1;
    for (uint32_t i = 0; i < w; ++i) p *= 10;
    return p;
}
inline bool valFits(const HostVal &v, int dt) {
    if (isFloatDt(dt)) return true;
    switch (dt) {
        case TENZZA_DTYPE_I8: return v.bits >= INT8_MIN && v.bits <= INT8_MAX;
        case TENZZA_DTYPE_I16: return v.bits >= INT16_MIN && v.bits <= INT16_MAX;
        case TENZZA_DTYPE_I32: return v.bits >= INT32_MIN && v.bits <= INT32_MAX;
        case TENZZA_DTYPE_I64: return v.bits >= INT64_MIN && v.bits <= INT64_MAX;
        case TENZZA_DTYPE_U8: return v.bits >= 0 && v.bits <= UINT8_MAX;
        case TENZZA_DTYPE_U16: return v.bits >= 0 && v.bits <= UINT16_MAX;
        case TENZZA_DTYPE_U32: return v.bits >= 0 && v.bits <= UINT32_MAX;
        case TENZZA_DTYPE_U64: return v.bits >= 0 && static_cast<unsigned __int128>(v.bits) <= UINT64_MAX;
        case TENZZA_DTYPE_BOOL: return v.bits == 0 || v.bits == 1;
        default: return false;
    }
}
inline HostVal hostCast(const HostVal &src, int dstDt) {
    if (!src.valid || src.error) return src;
    HostVal out{};
    out.type = uint8_t(dstDt);
    out.valid = true;
    if (dstDt == TENZZA_DTYPE_BOOL) {
        out.bits = valTruth(src) ? 1 : 0;
        return out;
    }
    if (isFloatDt(dstDt)) {
        double d = valAsDouble(src);
        out.fval = (dstDt == TENZZA_DTYPE_F32) ? double(float(d)) : d;
        return out;
    }
    if (isFloatDt(src.type)) {
        double d = src.fval;
        if (std::isnan(d) || std::isinf(d)) { out.error = true; return out; }
        if (isSignedIntDt(dstDt)) {
            const int64_t mn = (dstDt == TENZZA_DTYPE_I8) ? -128LL :
                               (dstDt == TENZZA_DTYPE_I16) ? -32768LL :
                               (dstDt == TENZZA_DTYPE_I32) ? -2147483648LL : INT64_MIN;
            const double lo = double(mn);
            if (!(d >= lo && d < -lo)) { out.error = true; return out; }
            const double r = std::nearbyint(d);
            out.bits = static_cast<__int128>(r == -lo ? mn : static_cast<int64_t>(r));
            return out;
        }
        const double hi = (dstDt == TENZZA_DTYPE_U8) ? 256.0 :
                          (dstDt == TENZZA_DTYPE_U16) ? 65536.0 :
                          (dstDt == TENZZA_DTYPE_U32) ? 4294967296.0 : 18446744073709551616.0;
        if (!(d >= 0.0 && d < hi)) { out.error = true; return out; }
        const double r = std::nearbyint(d);
        if (r >= hi) { out.error = true; return out; }
        out.bits = static_cast<__int128>(static_cast<uint64_t>(r));
        return out;
    }
    out.bits = src.bits;
    if (!valFits(out, dstDt)) out.error = true;
    return out;
}
inline int hostCmp(const HostVal &a, const HostVal &b) {
    if (isFloatDt(a.type) || isFloatDt(b.type)) {
        double da = valAsDouble(a), db = valAsDouble(b);
        bool na = std::isnan(da), nb = std::isnan(db);
        if (na || nb) return na == nb ? 0 : (na ? 1 : -1);
        return (da > db) - (da < db);
    }
    return (a.bits > b.bits) - (a.bits < b.bits);
}
inline HostVal loadColVal(const TenzzaColumnView &c, uint32_t r) {
    HostVal v{};
    v.type = uint8_t(c.dtype);
    if (!hostBit(c.d_valid_bits, r)) { v.valid = false; return v; }
    v.valid = true;
    const auto *p = static_cast<const uint8_t *>(c.d_data);
    switch (c.dtype) {
        case TENZZA_DTYPE_I8: v.bits = reinterpret_cast<const int8_t *>(p)[r]; break;
        case TENZZA_DTYPE_I16: { int16_t x; std::memcpy(&x, p + size_t(r)*2u, 2u); v.bits = x; break; }
        case TENZZA_DTYPE_I32: { int32_t x; std::memcpy(&x, p + size_t(r)*4u, 4u); v.bits = x; break; }
        case TENZZA_DTYPE_I64: { int64_t x; std::memcpy(&x, p + size_t(r)*8u, 8u); v.bits = x; break; }
        case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: v.bits = p[r]; break;
        case TENZZA_DTYPE_U16: { uint16_t x; std::memcpy(&x, p + size_t(r)*2u, 2u); v.bits = x; break; }
        case TENZZA_DTYPE_U32: { uint32_t x; std::memcpy(&x, p + size_t(r)*4u, 4u); v.bits = x; break; }
        case TENZZA_DTYPE_U64: { uint64_t x; std::memcpy(&x, p + size_t(r)*8u, 8u); v.bits = static_cast<__int128>(x); break; }
        case TENZZA_DTYPE_F32: { float x; std::memcpy(&x, p + size_t(r)*4u, 4u); v.fval = double(x); break; }
        case TENZZA_DTYPE_F64: { double x; std::memcpy(&x, p + size_t(r)*8u, 8u); v.fval = x; break; }
        default: v.valid = false; break;
    }
    return v;
}
inline void storeColVal(const TenzzaColumnView &dst, uint32_t r, const HostVal &v) {
    auto *p = static_cast<uint8_t *>(dst.d_data);
    switch (dst.dtype) {
        case TENZZA_DTYPE_I8: { int8_t x = v.valid ? int8_t(v.bits) : 0; p[r] = uint8_t(x); break; }
        case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: p[r] = v.valid ? uint8_t(v.bits) : 0u; break;
        case TENZZA_DTYPE_I16: { int16_t x = v.valid ? int16_t(v.bits) : 0; std::memcpy(p + size_t(r)*2u, &x, 2u); break; }
        case TENZZA_DTYPE_U16: { uint16_t x = v.valid ? uint16_t(v.bits) : 0u; std::memcpy(p + size_t(r)*2u, &x, 2u); break; }
        case TENZZA_DTYPE_I32: { int32_t x = v.valid ? int32_t(v.bits) : 0; std::memcpy(p + size_t(r)*4u, &x, 4u); break; }
        case TENZZA_DTYPE_U32: { uint32_t x = v.valid ? uint32_t(v.bits) : 0u; std::memcpy(p + size_t(r)*4u, &x, 4u); break; }
        case TENZZA_DTYPE_I64: { int64_t x = v.valid ? int64_t(v.bits) : 0; std::memcpy(p + size_t(r)*8u, &x, 8u); break; }
        case TENZZA_DTYPE_U64: { uint64_t x = v.valid ? uint64_t(static_cast<unsigned __int128>(v.bits)) : 0ull; std::memcpy(p + size_t(r)*8u, &x, 8u); break; }
        case TENZZA_DTYPE_F32: { float x = v.valid ? float(v.fval) : 0.0f; std::memcpy(p + size_t(r)*4u, &x, 4u); break; }
        case TENZZA_DTYPE_F64: { double x = v.valid ? v.fval : 0.0; std::memcpy(p + size_t(r)*8u, &x, 8u); break; }
        default: break;
    }
}
inline bool isSupportedUmaOp(const TenzzaExprInstr &ins) {
    const uint8_t op = ins.opcode;
    if (!isScalarDt(ins.result_type)) return false;
    if (op == TENZZA_EOP_CAST || op == TENZZA_EOP_TRY_CAST) {
        return (ins.flags & 8u) == 0u && !(op == TENZZA_EOP_TRY_CAST && ins.aux_u8 != 0u);
    }
    if (op == TENZZA_EOP_COLUMN || op == TENZZA_EOP_CONSTANT || op == TENZZA_EOP_REFERENCE) return true;
    if (op >= TENZZA_EOP_ADD && op <= TENZZA_EOP_CASE_WHEN) return true;
    if (op >= TENZZA_EOP_DECIMAL_ADD && op <= TENZZA_EOP_DECIMAL_MULTIPLY) return true;
    if (op == TENZZA_EOP_COALESCE || op == TENZZA_EOP_NULLIF || op == TENZZA_EOP_INT_DIV || op == TENZZA_EOP_MOD) return true;
    if (op == TENZZA_EOP_IS_NULL || op == TENZZA_EOP_IS_NOT_NULL || op == TENZZA_EOP_NEG || op == TENZZA_EOP_ABS) return true;
    if (op == TENZZA_EOP_GREATEST || op == TENZZA_EOP_LEAST) return true;
    if (op >= TENZZA_EOP_BIT_AND && op <= TENZZA_EOP_IS_NOT_DISTINCT_FROM) return true;
    if (op >= TENZZA_EOP_IS_TRUE && op <= TENZZA_EOP_IS_NOT_FALSE) return true;
    return false;
}
bool prepareUmaInputs(const TenzzaExprProgramDesc &prog, const TenzzaColumnView *inputs, uint32_t count,
                      uint64_t rows, std::vector<TenzzaColumnView> &resolved,
                      std::vector<std::shared_ptr<void>> &pins, bool &anyPending) {
    if (prog.collation_is_non_binary || !prog.num_instructions || prog.num_instructions > 64u ||
        prog.max_live_regs > 64u || prog.output_reg >= 64u) return false;
    if (!isScalarDt(prog.output_dtype)) return false;
    bool used[256]{};
    for (uint32_t pc = 0; pc < prog.num_instructions; ++pc) {
        const auto &ins = prog.instructions[pc];
        if (!isSupportedUmaOp(ins)) return false;
        if (ins.dst_reg >= 64u) return false;
        if (ins.opcode == TENZZA_EOP_COLUMN) {
            if (ins.src0_reg >= count) return false;
            used[ins.src0_reg] = true;
        }
    }
    resolved.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (!used[i]) continue;
        TenzzaColumnView c = inputs[i];
        if (c.d_indexed_row_ids || c.row_count < rows) return false;
        if (c.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            auto p = m8::pinFixed(c);
            if (!p) return false;
            pins.push_back(std::move(p));
        }
        if (c.storage_kind != TENZZA_STORAGE_FLAT || !isScalarDt(c.dtype) || (rows && !c.d_data)) return false;
        if (m8::isPtrPending(c.d_data) || m8::isPtrPending(c.d_valid_bits)) anyPending = true;
        resolved[i] = c;
    }
    return true;
}
inline HostVal evalRow(const TenzzaExprProgramDesc &prog, const TenzzaColumnView *cols, uint32_t row) {
    HostVal regs[64]{};
    for (uint32_t pc = 0; pc < prog.num_instructions; ++pc) {
        const auto &ins = prog.instructions[pc];
        const uint8_t op = ins.opcode;
        HostVal v{};
        if (op == TENZZA_EOP_COLUMN) {
            v = loadColVal(cols[ins.src0_reg], row);
        } else if (op == TENZZA_EOP_CONSTANT) {
            if (!(ins.flags & 1u)) {
                v.valid = true;
                v.type = ins.result_type;
                if (ins.result_type == TENZZA_DTYPE_F32) {
                    uint32_t u = uint32_t(uint64_t(ins.imm_i64));
                    float f = 0.0f;
                    std::memcpy(&f, &u, 4u);
                    v.fval = double(f);
                } else if (ins.result_type == TENZZA_DTYPE_F64) {
                    uint64_t u = uint64_t(ins.imm_i64);
                    std::memcpy(&v.fval, &u, 8u);
                } else if (ins.result_type == TENZZA_DTYPE_U64) {
                    v.bits = static_cast<__int128>(static_cast<uint64_t>(ins.imm_i64));
                } else {
                    v.bits = static_cast<__int128>(ins.imm_i64);
                }
            }
        } else if (op == TENZZA_EOP_REFERENCE) {
            v = regs[ins.src0_reg];
        } else if (op == TENZZA_EOP_CASE_WHEN) {
            const HostVal &cond = regs[ins.src0_reg];
            v = cond.error ? cond : (cond.valid && valTruth(cond) ? regs[ins.src1_reg] : regs[ins.src2_reg]);
        } else if (op == TENZZA_EOP_COALESCE) {
            const HostVal &lhs = regs[ins.src0_reg];
            v = (lhs.valid || lhs.error) ? lhs : regs[ins.src1_reg];
        } else {
            const HostVal &lhs = regs[ins.src0_reg];
            const bool isBin = (op >= TENZZA_EOP_ADD && op <= TENZZA_EOP_OR) ||
                               (op >= TENZZA_EOP_DECIMAL_ADD && op <= TENZZA_EOP_DECIMAL_MULTIPLY) ||
                               op == TENZZA_EOP_NULLIF || op == TENZZA_EOP_INT_DIV || op == TENZZA_EOP_MOD ||
                               op == TENZZA_EOP_GREATEST || op == TENZZA_EOP_LEAST ||
                               (op >= TENZZA_EOP_BIT_AND && op <= TENZZA_EOP_IS_NOT_DISTINCT_FROM && op != TENZZA_EOP_BIT_NOT);
            const HostVal &rhs = isBin ? regs[ins.src1_reg] : HostVal{};
            if (lhs.error || rhs.error) {
                v.error = true;
            } else if (op == TENZZA_EOP_IS_NULL || op == TENZZA_EOP_IS_NOT_NULL) {
                v.valid = true; v.type = TENZZA_DTYPE_BOOL;
                v.bits = (lhs.valid == (op == TENZZA_EOP_IS_NOT_NULL)) ? 1 : 0;
            } else if (op >= TENZZA_EOP_IS_TRUE && op <= TENZZA_EOP_IS_NOT_FALSE) {
                v.valid = true; v.type = TENZZA_DTYPE_BOOL;
                bool match = lhs.valid && (valTruth(lhs) == bool(op & 1u));
                v.bits = (match != (op >= TENZZA_EOP_IS_NOT_TRUE)) ? 1 : 0;
            } else if (op == TENZZA_EOP_AND || op == TENZZA_EOP_OR) {
                bool dec = (op == TENZZA_EOP_OR);
                v.type = TENZZA_DTYPE_BOOL;
                if ((lhs.valid && valTruth(lhs) == dec) || (rhs.valid && valTruth(rhs) == dec)) {
                    v.valid = true; v.bits = dec ? 1 : 0;
                } else if (lhs.valid && rhs.valid) {
                    v.valid = true; v.bits = dec ? 0 : 1;
                }
            } else if (op == TENZZA_EOP_IS_DISTINCT_FROM || op == TENZZA_EOP_IS_NOT_DISTINCT_FROM) {
                bool eq = (lhs.valid == rhs.valid) && (!lhs.valid || hostCmp(lhs, rhs) == 0);
                v.valid = true; v.type = TENZZA_DTYPE_BOOL;
                v.bits = (eq == (op == TENZZA_EOP_IS_NOT_DISTINCT_FROM)) ? 1 : 0;
            } else if (op == TENZZA_EOP_GREATEST || op == TENZZA_EOP_LEAST) {
                if (!lhs.valid) v = rhs;
                else if (!rhs.valid) v = lhs;
                else v = ((hostCmp(lhs, rhs) > 0) == (op == TENZZA_EOP_GREATEST)) ? lhs : rhs;
            } else if (!lhs.valid) {
                v.valid = false;
            } else if (op == TENZZA_EOP_NULLIF) {
                v = (rhs.valid && hostCmp(lhs, rhs) == 0) ? HostVal{} : lhs;
            } else if (op == TENZZA_EOP_NOT) {
                v.valid = true; v.type = TENZZA_DTYPE_BOOL; v.bits = valTruth(lhs) ? 0 : 1;
            } else if (op == TENZZA_EOP_CAST || op == TENZZA_EOP_TRY_CAST) {
                v = hostCast(lhs, ins.result_type);
                if (op == TENZZA_EOP_TRY_CAST && v.error) v = HostVal{};
            } else if (op == TENZZA_EOP_NEG || op == TENZZA_EOP_ABS) {
                v = lhs;
                if (isFloatDt(lhs.type)) {
                    v.fval = (op == TENZZA_EOP_NEG) ? -lhs.fval : std::fabs(lhs.fval);
                } else if (op == TENZZA_EOP_NEG || lhs.bits < 0) {
                    v.bits = -lhs.bits;
                }
            } else if (op == TENZZA_EOP_BIT_NOT) {
                uint64_t b = ~static_cast<uint64_t>(static_cast<unsigned __int128>(lhs.bits));
                uint32_t sh = 64u - uint32_t(scalarWidth(ins.result_type) * 8u);
                v.valid = true; v.type = ins.result_type;
                v.bits = isSignedIntDt(ins.result_type) ? __int128(int64_t(b << sh) >> sh) : __int128(b & (~0ull >> sh));
            } else if (!rhs.valid) {
                v.valid = false;
            } else if (op >= TENZZA_EOP_EQUAL && op <= TENZZA_EOP_GREATER_THAN_OR_EQUAL) {
                int o = hostCmp(lhs, rhs);
                bool res = (op == TENZZA_EOP_EQUAL) ? (o == 0) :
                           (op == TENZZA_EOP_NOT_EQUAL) ? (o != 0) :
                           (op == TENZZA_EOP_LESS_THAN) ? (o < 0) :
                           (op == TENZZA_EOP_LESS_THAN_OR_EQUAL) ? (o <= 0) :
                           (op == TENZZA_EOP_GREATER_THAN) ? (o > 0) : (o >= 0);
                v.valid = true; v.type = TENZZA_DTYPE_BOOL; v.bits = res ? 1 : 0;
            } else if (op >= TENZZA_EOP_BIT_AND && op <= TENZZA_EOP_BIT_SHR) {
                uint64_t lb = static_cast<uint64_t>(static_cast<unsigned __int128>(lhs.bits));
                uint64_t rb = static_cast<uint64_t>(static_cast<unsigned __int128>(rhs.bits));
                uint64_t b = (op == TENZZA_EOP_BIT_AND) ? (lb & rb) :
                             (op == TENZZA_EOP_BIT_OR) ? (lb | rb) :
                             (op == TENZZA_EOP_BIT_XOR) ? (lb ^ rb) :
                             (rb >= 64u) ? 0ull :
                             (op == TENZZA_EOP_BIT_SHL) ? (lb << rb) :
                             (isSignedIntDt(lhs.type) ? uint64_t(int64_t(lb) >> rb) : (lb >> rb));
                uint32_t sh = 64u - uint32_t(scalarWidth(ins.result_type) * 8u);
                v.valid = true; v.type = ins.result_type;
                v.bits = isSignedIntDt(ins.result_type) ? __int128(int64_t(b << sh) >> sh) : __int128(b & (~0ull >> sh));
            } else if (isFloatDt(ins.result_type)) {
                double da = valAsDouble(lhs), db = valAsDouble(rhs);
                double res = (op == TENZZA_EOP_ADD) ? (da + db) :
                             (op == TENZZA_EOP_SUBTRACT) ? (da - db) :
                             (op == TENZZA_EOP_MULTIPLY) ? (da * db) : (da / db);
                v.valid = true; v.type = ins.result_type;
                v.fval = (ins.result_type == TENZZA_DTYPE_F32) ? double(float(res)) : res;
            } else {
                v.valid = true; v.type = ins.result_type;
                if (op == TENZZA_EOP_ADD || op == TENZZA_EOP_DECIMAL_ADD) {
                    v.bits = lhs.bits + rhs.bits;
                } else if (op == TENZZA_EOP_SUBTRACT || op == TENZZA_EOP_DECIMAL_SUBTRACT) {
                    v.bits = lhs.bits - rhs.bits;
                } else if (op == TENZZA_EOP_MULTIPLY || op == TENZZA_EOP_DECIMAL_MULTIPLY) {
                    __int128 prod = 0;
                    if (__builtin_mul_overflow(lhs.bits, rhs.bits, &prod)) v.error = true;
                    v.bits = prod;
                } else {
                    if (rhs.bits == 0) {
                        v.valid = false;
                    } else if (op == TENZZA_EOP_MOD) {
                        v.bits = lhs.bits % rhs.bits;
                    } else {
                        v.bits = lhs.bits / rhs.bits;
                    }
                }
                if (v.valid && !v.error && (op >= TENZZA_EOP_DECIMAL_ADD && op <= TENZZA_EOP_DECIMAL_MULTIPLY)) {
                    uint32_t defW = (ins.result_type == TENZZA_DTYPE_I32 ? 9u : 18u);
                    uint32_t hiW = uint32_t(uint64_t(ins.imm_i64) >> 32u);
                    uint32_t w = ins.aux_u8 ? uint32_t(ins.aux_u8) : ((hiW > 0u && hiW <= defW) ? hiW : defW);
                    __int128 lim = pow10I128(w);
                    if (v.bits >= lim || v.bits <= -lim) v.error = true;
                }
            }
            if (v.valid && !v.error && v.type != ins.result_type) v = hostCast(v, ins.result_type);
            if (v.valid && !v.error && !valFits(v, ins.result_type)) v.error = true;
        }
        v.type = ins.result_type;
        regs[ins.dst_reg] = v;
    }
    return regs[prog.output_reg];
}
} // namespace

int tryUmaSmallExpr(const TenzzaExprProgramDesc *prog, const TenzzaColumnView *inputs, uint32_t count,
                    const uint64_t *dFilterBits, TenzzaColumnView *out) {
    if (!prog || !out || m8::shaderValidationEnabled() || m8::specializationsDisabled(prog)) return 1;
    const uint64_t rows = count ? inputs[0].row_count : out->row_count;
    if (!rows || rows > kUmaExprRowLimit) return 1;
    if (out->storage_kind != TENZZA_STORAGE_FLAT || !out->d_data) return 1;
    std::vector<TenzzaColumnView> cols;
    std::vector<std::shared_ptr<void>> pins;
    bool anyPending = (dFilterBits && m8::isPtrPending(dFilterBits)) ||
                      m8::isPtrPending(out->d_data) || m8::isPtrPending(out->d_valid_bits);
    if (!prepareUmaInputs(*prog, inputs, count, rows, cols, pins, anyPending)) return 1;
    if (anyPending && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    const size_t maskWords = size_t((rows + 63ull) / 64ull);
    if (out->d_valid_bits) std::memset(out->d_valid_bits, 0, maskWords * 8u);
    bool anyNull = false;
    for (uint32_t r = 0; r < uint32_t(rows); ++r) {
        if (dFilterBits && !hostBit(dFilterBits, r)) {
            HostVal zero{};
            storeColVal(*out, r, zero);
            anyNull = true;
            continue;
        }
        HostVal res = evalRow(*prog, cols.data(), r);
        if (res.error) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        if (res.valid) {
            if (out->d_valid_bits) out->d_valid_bits[r >> 6u] |= (1ull << (r & 63u));
        } else {
            anyNull = true;
        }
        storeColVal(*out, r, res);
    }
    out->row_count = rows;
    out->has_nulls = anyNull ? 1u : 0u;
    return TENZZA_EXPR_OK;
}

int tryUmaSmallBitmask(const TenzzaExprProgramDesc *prog, const TenzzaColumnView *inputs, uint32_t count,
                       uint64_t rows, const uint64_t *inMask, const TenzzaJoinBloomFilterHandle *sipBloom,
                       uint32_t sipKeyColIdx, uint64_t *dstBits, uint64_t *popOut) {
    if (!prog || !dstBits || m8::shaderValidationEnabled() || m8::specializationsDisabled(prog)) {
        return 1;
    }
    if (!rows || rows > 16384ull || prog->output_dtype != TENZZA_DTYPE_BOOL) return 1;
    if (sipBloom != nullptr) {
        if (!sipBloom->d_bloom_words || sipBloom->num_blocks == 0u || sipKeyColIdx >= count) return 1;
    }
    std::vector<TenzzaColumnView> cols;
    std::vector<std::shared_ptr<void>> pins;
    bool anyPending = (inMask && m8::isPtrPending(inMask)) || m8::isPtrPending(dstBits) ||
                      (sipBloom != nullptr && m8::isPtrPending(sipBloom->d_bloom_words));
    if (!prepareUmaInputs(*prog, inputs, count, rows, cols, pins, anyPending)) return 1;
    TenzzaColumnView sipCol{};
    std::shared_ptr<void> sipPin;
    if (sipBloom != nullptr) {
        sipCol = inputs[sipKeyColIdx];
        if (sipCol.d_indexed_row_ids) return 1;
        if (sipCol.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            sipPin = m8::pinFixed(sipCol);
            if (!sipPin) return 1;
        } else if (sipCol.storage_kind != TENZZA_STORAGE_FLAT) {
            return 1;
        }
        if (sipCol.dtype > TENZZA_DTYPE_U64 && sipCol.dtype != TENZZA_DTYPE_BOOL) return 1;
        if (m8::isPtrPending(sipCol.d_data) || m8::isPtrPending(sipCol.d_valid_bits)) anyPending = true;
    }
    if (anyPending) {
        if (rows > kUmaExprRowLimit) return 1;
        if (!m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const uint32_t n = uint32_t(rows);
    const uint32_t nWords = (n + 63u) / 64u;
    const uint32_t *bloomWords = sipBloom ? static_cast<const uint32_t *>(sipBloom->d_bloom_words) : nullptr;
    const uint32_t bloomBlocks = sipBloom ? uint32_t(sipBloom->num_blocks) : 0u;
    const uint8_t *sipData = sipBloom ? static_cast<const uint8_t *>(sipCol.d_data) : nullptr;
    const uint64_t *sipValid = sipBloom ? sipCol.d_valid_bits : nullptr;
    auto probeSipRow = [&](uint32_t r) -> bool {
        if (sipValid && (((sipValid[r >> 6u] >> (r & 63u)) & 1ull) == 0ull)) return false;
        uint64_t low = 0ull;
        switch (sipCol.dtype) {
            case TENZZA_DTYPE_I8: low = uint64_t(sipData[r]) ^ 0x80ull; break;
            case TENZZA_DTYPE_I16: { uint16_t u; std::memcpy(&u, sipData + size_t(r) * 2u, 2u); low = uint64_t(u) ^ 0x8000ull; break; }
            case TENZZA_DTYPE_I32: { uint32_t u; std::memcpy(&u, sipData + size_t(r) * 4u, 4u); low = uint64_t(u) ^ 0x80000000ull; break; }
            case TENZZA_DTYPE_I64: { std::memcpy(&low, sipData + size_t(r) * 8u, 8u); low ^= (1ull << 63u); break; }
            case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: low = sipData[r]; break;
            case TENZZA_DTYPE_U16: { uint16_t u; std::memcpy(&u, sipData + size_t(r) * 2u, 2u); low = u; break; }
            case TENZZA_DTYPE_U32: { uint32_t u; std::memcpy(&u, sipData + size_t(r) * 4u, 4u); low = u; break; }
            case TENZZA_DTYPE_U64: { std::memcpy(&low, sipData + size_t(r) * 8u, 8u); break; }
            default: return true;
        }
        uint32_t h = 2166136261u;
        h = (h ^ uint32_t(low)) * 16777619u;
        h = (h ^ uint32_t(low >> 32u)) * 16777619u;
        h ^= (h >> 16u);
        const uint32_t blk = (h % bloomBlocks) * 16u;
        for (uint32_t i = 0u; i < 4u; ++i) {
            h = h * 1664525u + 1013904223u;
            if ((bloomWords[blk + ((h >> 23u) & 15u)] & (1u << (h >> 27u))) == 0u) return false;
        }
        return true;
    };

    uint64_t pop = 0ull;
    for (uint32_t w = 0; w < nWords; ++w) {
        const uint32_t base = w << 6u;
        const uint32_t rem = std::min<uint32_t>(64u, n - base);
        uint64_t inW = inMask ? inMask[w] : ((rem == 64u) ? ~0ull : ((1ull << rem) - 1ull));
        if (rem < 64u) inW &= ((1ull << rem) - 1ull);
        uint64_t outW = 0ull;
        while (inW) {
            uint32_t b = uint32_t(__builtin_ctzll(inW));
            inW &= (inW - 1ull);
            const uint32_t rowIdx = base + b;
            if (bloomWords && !probeSipRow(rowIdx)) continue;
            HostVal res = evalRow(*prog, cols.data(), rowIdx);
            if (res.error) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
            if (res.valid && valTruth(res)) outW |= (1ull << b);
        }
        dstBits[w] = outW;
        if (popOut) pop += uint64_t(__builtin_popcountll(outW));
    }
    if (popOut) *popOut = pop;
    return TENZZA_EXPR_OK;
}
} // namespace m8
