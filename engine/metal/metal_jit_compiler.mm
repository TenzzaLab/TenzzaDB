// SPDX-License-Identifier: Apache-2.0
// Universal Metal 4 Runtime MSL JIT Compiler (Source x Unified JIT x Sink).
// Compiles arbitrary expression DAGs + fused filter/SIP/agg pipelines directly into
// native Apple Silicon Metal 4 shader registers via MTL4Compiler with structural caching
// (zero literal baking) and optional persistent MTLBinaryArchive disk cache.

#include "metal_jit_internal.hpp"

#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_set>

namespace {
struct JitStatsCounters {
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};
    std::atomic<uint64_t> asyncEnqueued{0};
    std::atomic<uint64_t> compiled{0};
    std::atomic<uint64_t> failed{0};
    std::atomic<uint64_t> totalUs{0};
    std::mutex pendingMu;
    std::unordered_set<std::string> pendingKeys;
};

JitStatsCounters &jitStats() {
    static JitStatsCounters s;
    return s;
}
} // namespace

namespace m8::jit {

void hashProgramStructure(Hash128 &h, const TenzzaExprProgramDesc &prog,
                          const int *colTypes, U32 numCols, const ColSlot *cols) {
    h.mix(prog.num_instructions);
    h.mix(prog.output_reg);
    h.mix(static_cast<U64>(prog.output_dtype));
    h.mix(prog.max_live_regs);
    h.mix(prog.num_string_lits);
    h.mix(numCols);
    for (U32 c = 0; c < numCols; ++c) {
        h.mix(static_cast<U64>(colTypes[c]));
        if (cols) h.mix(colSlotCompMode(cols[c]));
    }
    for (U32 pc = 0; pc < prog.num_instructions; ++pc) {
        const auto &ins = prog.instructions[pc];
        h.mix(ins.opcode);
        h.mix(ins.dst_reg);
        h.mix(ins.src0_reg);
        h.mix(ins.src1_reg);
        h.mix(ins.src2_reg);
        h.mix(ins.result_type);
        h.mix(ins.flags);
        h.mix(ins.aux_u8);
        // Deliberately exclude ins.imm_i64 so literals never trigger recompilation!
        if (ins.opcode == TENZZA_EOP_CAST || ins.opcode == TENZZA_EOP_TRY_CAST) {
            h.mix(ins.imm_u64);
        }
    }
}

uint8_t constEntropyBucket(const TenzzaExprInstr &ins) {
    if (ins.opcode != TENZZA_EOP_CONSTANT || (ins.flags & 1u)) return 3u;
    if (ins.result_type == TENZZA_DTYPE_F32 || ins.result_type == TENZZA_DTYPE_F64) return 2u;
    const I64 v = ins.imm_i64;
    if (v >= 65536ll || v <= -65536ll) return 0u;
    if (v != 0ll && v != 1ll) return 1u;
    return 2u;
}

void hashFilterConstClasses(Hash128 &h, const TenzzaExprProgramDesc &prog) {
    for (U32 pc = 0; pc < prog.num_instructions; ++pc) {
        if (prog.instructions[pc].opcode == TENZZA_EOP_CONSTANT) {
            h.mix(static_cast<U64>(constEntropyBucket(prog.instructions[pc])));
        }
    }
}



bool resolveNumericCol(const TenzzaColumnView &orig, ColSlot &slot,
                       std::vector<std::shared_ptr<void>> &pins) {
    TenzzaColumnView c = orig;
    const int32_t *savedIdx = orig.d_indexed_row_ids;
    const uint8_t savedAllow = orig.indexed_allow_null_sentinel;
    const U64 logicalRows = orig.row_count;
    U64 idxAddr = 0ull;
    if (savedIdx && logicalRows > 0ull) {
        if (!m8::resolveSpan(savedIdx, size_t(logicalRows) * 4u, idxAddr)) return false;
    }
    const U32 idxFlags = savedIdx ? (0x20000u | (savedAllow ? 0x40000u : 0u)) : 0u;
    if (c.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && isJitIntOrBool(c.dtype)) {
        m8::FixedCompView fcv{};
        auto fcPin = m8::pinFixedComp(c, fcv);
        if (fcPin && fcv.bitWidth <= 63u) {
            slot = {};
            slot.dtype = static_cast<U32>(c.dtype);
            slot.compBase = fcv.baseVal;
            slot.indexedIds = idxAddr;
            slot.compBw = fcv.bitWidth;
            slot.compFlags = 0x10000u | idxFlags | U32(fcv.srcWidth) | (fcv.isSigned ? 0x100u : 0u);
            const U64 packedWords = ((fcv.rowCount + 31ull) / 32ull) * U64(fcv.bitWidth);
            if (packedWords > 0ull && !m8::resolveSpan(fcv.packed, size_t(packedWords) * 4u, slot.data)) {
                return false;
            }
            if (fcv.validBits) {
                if (!m8::resolveSpan(fcv.validBits, ((size_t(fcv.rowCount) + 63u) / 64u) * 8u, slot.valid)) {
                    return false;
                }
                slot.hasValid = 1u;
            }
            pins.push_back(std::move(fcPin));
            return true;
        }
        auto p = m8::pinFixed(c);
        if (!p) return false;
        pins.push_back(std::move(p));
    }
    if (c.storage_kind != TENZZA_STORAGE_FLAT || !isJitNumericType(c.dtype)) return false;
    slot = {};
    slot.dtype = static_cast<U32>(c.dtype);
    slot.indexedIds = idxAddr;
    slot.compFlags = idxFlags;
    if (savedIdx) {
        if (logicalRows && !m8::resolveSpan(c.d_data, 1u, slot.data)) return false;
        if (c.d_valid_bits) {
            if (!m8::resolveSpan(c.d_valid_bits, 1u, slot.valid)) return false;
            slot.hasValid = 1u;
        }
    } else {
        const size_t rows = c.row_count;
        const size_t bytes = rows * kTypeWidths[c.dtype];
        if (rows && !m8::resolveSpan(c.d_data, bytes, slot.data)) return false;
        if (c.d_valid_bits) {
            if (!m8::resolveSpan(c.d_valid_bits, ((rows + 63ull) / 64ull) * 8ull, slot.valid)) return false;
            slot.hasValid = 1u;
        }
    }
    return true;
}

bool canJitProgram(const TenzzaExprProgramDesc &prog, const int *colTypes, U32 numCols,
                   U32 numPreds, bool &needsSoftF64, bool &needsSoftI128) {
    (void)needsSoftI128;
    if (!prog.num_instructions || prog.num_instructions > 64u || prog.max_live_regs > 64u ||
        prog.output_reg >= 64u || !isJitNumericType(prog.output_dtype)) {
        return false;
    }
    if (prog.collation_is_non_binary) return false;
    int regTypes[64];
    for (int &t : regTypes) t = -1;

    for (U32 pc = 0; pc < prog.num_instructions; ++pc) {
        const auto &ins = prog.instructions[pc];
        if (ins.dst_reg >= 64u || !isJitNumericType(ins.result_type)) return false;
        if (ins.result_type == TENZZA_DTYPE_F64) needsSoftF64 = true;
        const U32 op = ins.opcode;
        switch (op) {
        case TENZZA_EOP_COLUMN:
            if (ins.src0_reg >= numCols || !isJitNumericType(colTypes[ins.src0_reg])) return false;
            if (colTypes[ins.src0_reg] == TENZZA_DTYPE_F64) needsSoftF64 = true;
            if (colTypes[ins.src0_reg] != ins.result_type) return false;
            break;
        case TENZZA_EOP_CONSTANT:
            if (ins.result_type == TENZZA_DTYPE_F64) needsSoftF64 = true;
            break;
        case TENZZA_EOP_STRING_PRED_REF:
            if (ins.src0_reg >= numPreds) return false;
            break;
        case TENZZA_EOP_REFERENCE:
        case TENZZA_EOP_NOT:
        case TENZZA_EOP_IS_NULL:
        case TENZZA_EOP_IS_NOT_NULL:
        case TENZZA_EOP_IS_TRUE:
        case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE:
        case TENZZA_EOP_IS_NOT_FALSE:
        case TENZZA_EOP_NEG:
        case TENZZA_EOP_ABS:
        case TENZZA_EOP_BIT_NOT:
        case TENZZA_EOP_SIGN:
        case TENZZA_EOP_TIMESTAMP_TO_DATE:
        case TENZZA_EOP_FLOOR:
        case TENZZA_EOP_CEIL:
        case TENZZA_EOP_TRUNC:
        case TENZZA_EOP_ROUND:
            if (op == TENZZA_EOP_ROUND && (ins.imm_i64 != 0 || ins.src1_reg != 0xFFu)) return false;
            if (ins.src0_reg >= 64u || regTypes[ins.src0_reg] < 0) return false;
            if (regTypes[ins.src0_reg] == TENZZA_DTYPE_F64 || regTypes[ins.src0_reg] == TENZZA_DTYPE_F32) {
                needsSoftF64 = true;
            }
            break;
        case TENZZA_EOP_DATE_TRUNC_SECOND:
        case TENZZA_EOP_DATE_TRUNC_MINUTE:
        case TENZZA_EOP_DATE_TRUNC_HOUR:
        case TENZZA_EOP_DATE_TRUNC_DAY:
        case TENZZA_EOP_DATE_TRUNC_WEEK:
        case TENZZA_EOP_DATE_TRUNC_MONTH:
        case TENZZA_EOP_DATE_TRUNC_QUARTER:
        case TENZZA_EOP_DATE_TRUNC_YEAR:
        case TENZZA_EOP_EXTRACT_SECOND:
        case TENZZA_EOP_EXTRACT_MINUTE:
        case TENZZA_EOP_EXTRACT_HOUR:
        case TENZZA_EOP_EXTRACT_YEAR:
        case TENZZA_EOP_EXTRACT_MONTH:
        case TENZZA_EOP_EXTRACT_DAY:
        case TENZZA_EOP_EXTRACT_QUARTER:
        case TENZZA_EOP_EXTRACT_DOW:
        case TENZZA_EOP_EXTRACT_DOY:
            if (ins.src0_reg >= 64u || regTypes[ins.src0_reg] < 0) return false;
            break;
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST:
            if (ins.src0_reg >= 64u || regTypes[ins.src0_reg] < 0) return false;
            if (ins.flags & 8u) return false;
            if (op == TENZZA_EOP_TRY_CAST) return false;
            if (regTypes[ins.src0_reg] == TENZZA_DTYPE_F64 || ins.result_type == TENZZA_DTYPE_F64) {
                needsSoftF64 = true;
            }
            break;
        case TENZZA_EOP_ADD:
        case TENZZA_EOP_SUBTRACT:
        case TENZZA_EOP_MULTIPLY:
        case TENZZA_EOP_DIVIDE:
        case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY:
        case TENZZA_EOP_INT_DIV:
        case TENZZA_EOP_MOD:
        case TENZZA_EOP_EQUAL:
        case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL:
        case TENZZA_EOP_GREATER_THAN:
        case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
        case TENZZA_EOP_AND:
        case TENZZA_EOP_OR:
        case TENZZA_EOP_COALESCE:
        case TENZZA_EOP_NULLIF:
        case TENZZA_EOP_GREATEST:
        case TENZZA_EOP_LEAST:
        case TENZZA_EOP_BIT_AND:
        case TENZZA_EOP_BIT_OR:
        case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_SHL:
        case TENZZA_EOP_BIT_SHR:
        case TENZZA_EOP_IS_DISTINCT_FROM:
        case TENZZA_EOP_IS_NOT_DISTINCT_FROM: {
            if (ins.src0_reg >= 64u || ins.src1_reg >= 64u ||
                regTypes[ins.src0_reg] < 0 || regTypes[ins.src1_reg] < 0) return false;
            const int t0 = regTypes[ins.src0_reg];
            const int t1 = regTypes[ins.src1_reg];
            if (t0 == TENZZA_DTYPE_F64 || t1 == TENZZA_DTYPE_F64 ||
                t0 == TENZZA_DTYPE_F32 || t1 == TENZZA_DTYPE_F32) needsSoftF64 = true;
            // Native 64-bit mul + mulhi handles exact overflow checking for MULTIPLY & DECIMAL_MULTIPLY without soft_i128.
            if ((op == TENZZA_EOP_DECIMAL_ADD || op == TENZZA_EOP_DECIMAL_SUBTRACT ||
                 op == TENZZA_EOP_DECIMAL_MULTIPLY) && ins.aux_u8 > 18u) {
                return false;
            }
            break;
        }
        case TENZZA_EOP_CASE_WHEN:
            if (ins.src0_reg >= 64u || ins.src1_reg >= 64u || ins.src2_reg >= 64u ||
                regTypes[ins.src0_reg] < 0 || regTypes[ins.src1_reg] < 0 ||
                regTypes[ins.src2_reg] < 0) return false;
            if (regTypes[ins.src1_reg] != ins.result_type || regTypes[ins.src2_reg] != ins.result_type) {
                return false;
            }
            break;
        default:
            return false;
        }
        regTypes[ins.dst_reg] = ins.result_type;
    }
    return regTypes[prog.output_reg] == prog.output_dtype;
}

const char *kCommonJitHelpers = R"MSL(
struct JitColSlot {
    ulong data;
    ulong valid;
    ulong compBase;
    ulong indexedIds;
    uint dtype;
    uint hasValid;
    uint compBw;
    uint compFlags;
};

inline bool jitBit(device const ulong *bits, uint row) {
    return !bits || ((bits[row >> 6u] >> (row & 63u)) & 1ul) != 0ul;
}

inline ulong jitLoadFixedComp(JitColSlot col, uint row) {
    const uint bw = col.compBw;
    ulong delta = 0ul;
    if (bw > 0u) {
        uint blk = row >> 5u;
        uint lane = row & 31u;
        device const uint *w = reinterpret_cast<device const uint *>(col.data) + ulong(blk) * ulong(bw);
        uint bitPos = lane * bw;
        uint widx = bitPos >> 5u;
        uint sh = bitPos & 31u;
        delta = ulong(w[widx]) >> sh;
        if (sh + bw > 32u) delta |= ulong(w[widx + 1u]) << (32u - sh);
        if (sh + bw > 64u) delta |= ulong(w[widx + 2u]) << (64u - sh);
        if (bw < 64u) delta &= ((1ul << bw) - 1ul);
    }
    ulong val = col.compBase + delta;
    uint sw = col.compFlags & 0xFFu;
    bool sgn = (col.compFlags & 0x100u) != 0u;
    if (sw == 1u) return sgn ? ulong(long(char(val))) : ulong(uchar(val));
    if (sw == 2u) return sgn ? ulong(long(short(val))) : ulong(ushort(val));
    if (sw == 4u) return sgn ? ulong(long(int(val))) : ulong(uint(val));
    return val;
}

inline ulong jitLoadCol(JitColSlot col, uint row, thread bool &isValid) {
    if ((col.compFlags & 0x20000u) != 0u) {
        int ri = (reinterpret_cast<device const int *>(col.indexedIds))[row];
        if ((col.compFlags & 0x40000u) != 0u && ri < 0) { isValid = false; return 0ul; }
        row = uint(ri);
    }
    isValid = !col.hasValid || (((reinterpret_cast<device const ulong *>(col.valid))[row >> 6u] >> (row & 63u)) & 1ul) != 0ul;
    if (!isValid) return 0ul;
    if ((col.compFlags & 0x10000u) != 0u) return jitLoadFixedComp(col, row);
    switch (col.dtype) {
        case 0u: return ulong(long((reinterpret_cast<device const char *>(col.data))[row]));
        case 1u: return ulong(long((reinterpret_cast<device const short *>(col.data))[row]));
        case 2u: return ulong(long((reinterpret_cast<device const int *>(col.data))[row]));
        case 3u: return ulong((reinterpret_cast<device const long *>(col.data))[row]);
        case 4u:
        case 10u: return ulong((reinterpret_cast<device const uchar *>(col.data))[row]);
        case 5u: return ulong((reinterpret_cast<device const ushort *>(col.data))[row]);
        case 6u: return ulong((reinterpret_cast<device const uint *>(col.data))[row]);
        case 7u: return (reinterpret_cast<device const ulong *>(col.data))[row];
        case 8u: return ulong((reinterpret_cast<device const uint *>(col.data))[row]);
        case 9u: return (reinterpret_cast<device const ulong *>(col.data))[row];
        default: return 0ul;
    }
}

inline void jitStoreCol(device uchar *dst, uint dtype, uint row, ulong val) {
    switch (dtype) {
        case 0u: (reinterpret_cast<device char *>(dst))[row] = char(long(val)); break;
        case 1u: (reinterpret_cast<device short *>(dst))[row] = short(long(val)); break;
        case 2u: (reinterpret_cast<device int *>(dst))[row] = int(long(val)); break;
        case 3u: (reinterpret_cast<device long *>(dst))[row] = long(val); break;
        case 4u: (reinterpret_cast<device uchar *>(dst))[row] = uchar(val); break;
        case 5u: (reinterpret_cast<device ushort *>(dst))[row] = ushort(val); break;
        case 6u: (reinterpret_cast<device uint *>(dst))[row] = uint(val); break;
        case 7u: (reinterpret_cast<device ulong *>(dst))[row] = val; break;
        case 8u: (reinterpret_cast<device uint *>(dst))[row] = uint(val); break;
        case 9u: (reinterpret_cast<device ulong *>(dst))[row] = val; break;
        case 10u: dst[row] = uchar(val != 0ul); break;
        default: break;
    }
}

inline long jitFloorDiv(long a, long b) {
    long q = a / b;
    long r = a % b;
    return (r != 0 && ((r < 0) != (b < 0))) ? (q - 1) : q;
}

inline int3 jitCivilFromDays(long days) {
    if (days >= -100000000l && days <= 100000000l) {
        int z = int(days) + 719468;
        int era = (z >= 0 ? z : z - 146096) / 146097;
        uint doe = uint(z - era * 146097);
        uint yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
        int y = int(yoe) + era * 400;
        uint doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);
        uint mp = (5u * doy + 2u) / 153u;
        uint d = doy - (153u * mp + 2u) / 5u + 1u;
        uint m = mp + (mp < 10u ? 3u : uint(-9));
        return int3(y + int(m <= 2u), int(m), int(d));
    }
    long z = days + 719468l;
    long era = (z >= 0 ? z : z - 146096l) / 146097l;
    long doe = z - era * 146097l;
    long yoe = (doe - doe / 1460l + doe / 36524l - doe / 146096l) / 365l;
    long y = yoe + era * 400l;
    long doy = doe - (365l * yoe + yoe / 4l - yoe / 100l);
    long mp = (5l * doy + 2l) / 153l;
    long d = doy - (153l * mp + 2l) / 5l + 1l;
    long m = mp + (mp < 10l ? 3l : -9l);
    return int3(int(y + (m <= 2l)), int(m), int(d));
}

inline long jitDaysFromCivil(int y, int m, int d) {
    long yr = long(y) - (m <= 2 ? 1l : 0l);
    long era = (yr >= 0 ? yr : yr - 399l) / 400l;
    long yoe = yr - era * 400l;
    long doy = (153l * (long(m) + (m > 2 ? -3l : 9l)) + 2l) / 5l + long(d) - 1l;
    long doe = yoe * 365l + yoe / 4l - yoe / 100l + doy;
    return era * 146097l + doe - 719468l;
}

inline ulong jitPow10(uint w) {
    ulong p = 1ul;
    for (uint i = 0u; i < w; ++i) p *= 10ul;
    return p;
}

inline bool jitSipProbe(JitColSlot col, uint row, device const uint *bloomWords, uint bloomBlocks) {
    bool ok = true;
    ulong raw = jitLoadCol(col, row, ok);
    if (!ok) return false;
    ulong low = 0ul;
    switch (col.dtype) {
        case 0u: low = (raw & 0xFFul) ^ 0x80ul; break;
        case 1u: low = (raw & 0xFFFFul) ^ 0x8000ul; break;
        case 2u: low = (raw & 0xFFFFFFFFul) ^ 0x80000000ul; break;
        case 3u: low = raw ^ (1ul << 63u); break;
        case 4u: case 10u: low = raw & 0xFFul; break;
        case 5u: low = raw & 0xFFFFul; break;
        case 6u: low = raw & 0xFFFFFFFFul; break;
        case 7u: low = raw; break;
        default: return true;
    }
    uint h = 2166136261u;
    h = (h ^ uint(low)) * 16777619u;
    h = (h ^ uint(low >> 32u)) * 16777619u;
    h = h ^ (h >> 16u);
    uint blk = (h % bloomBlocks) * 16u;
    for (uint i = 0u; i < 4u; ++i) {
        h = h * 1664525u + 1013904223u;
        if (!(bloomWords[blk + ((h >> 23u) & 15u)] & (1u << (h >> 27u)))) return false;
    }
    return true;
}

inline ulong jitSimdShuffleDownU64(ulong v, ushort delta) {
    return as_type<ulong>(simd_shuffle_down(as_type<uint2>(v), delta));
}
inline ulong jitFloatRoundOp(ulong bits, uint op) {
    int exponent = int((bits >> 52u) & 2047u) - 1023;
    if (exponent >= 52 || (bits & 0x7FFFFFFFFFFFFFFFul) == 0ul) return bits;
    bool negative = (bits >> 63u) != 0ul;
    ulong unit = 1ul << uint(52 - max(exponent, 0));
    bool increment = (op == 56u && negative) || (op == 57u && !negative);
    if (exponent < 0) {
        bits &= (1ul << 63u);
        if (increment || (op == 59u && exponent == -1)) bits |= 0x3FF0000000000000ul;
    } else {
        ulong fraction = bits & (unit - 1ul);
        bits -= fraction;
        if ((increment && fraction) || (op == 59u && fraction >= (unit >> 1u))) bits += unit;
    }
    return bits;
}
)MSL";
const char *commonJitHelpersSource() { return kCommonJitHelpers; }

void emitTypedColLoad(std::ostringstream &os, const std::string &colsExpr, U32 colIdx, int dtype,
                      const std::string &rowExpr, const std::string &valVar, const std::string &validVar,
                      bool decl, U32 compMode) {
    const U32 cm = compMode & 3u;
    const U32 im = (compMode >> 2u) & 3u;
    if (decl) os << "  bool " << validVar << " = false; ulong " << valVar << " = 0ul;\n";
    os << "  {\n";
    std::string rRef = rowExpr;
    if (im == 1u) {
        os << "    uint _lr = uint((reinterpret_cast<device const int *>(" << colsExpr << "[" << colIdx
           << "].indexedIds))[" << rowExpr << "]);\n";
        rRef = "_lr";
        os << "    " << validVar << " = (!" << colsExpr << "[" << colIdx << "].hasValid || (((reinterpret_cast<device const ulong *>("
           << colsExpr << "[" << colIdx << "].valid))[_lr >> 6u] >> (_lr & 63u)) & 1ul) != 0ul);\n";
    } else if (im == 2u) {
        os << "    int _lri = (reinterpret_cast<device const int *>(" << colsExpr << "[" << colIdx
           << "].indexedIds))[" << rowExpr << "];\n"
           << "    uint _lr = (_lri >= 0) ? uint(_lri) : 0u;\n";
        rRef = "_lr";
        os << "    " << validVar << " = (_lri >= 0) && (!" << colsExpr << "[" << colIdx
           << "].hasValid || (((reinterpret_cast<device const ulong *>(" << colsExpr << "[" << colIdx
           << "].valid))[_lr >> 6u] >> (_lr & 63u)) & 1ul) != 0ul);\n";
    } else {
        os << "    " << validVar << " = (!" << colsExpr << "[" << colIdx << "].hasValid || (((reinterpret_cast<device const ulong *>("
           << colsExpr << "[" << colIdx << "].valid))[" << rowExpr << " >> 6u] >> (" << rowExpr << " & 63u)) & 1ul) != 0ul);\n";
    }
    os << "    if (" << validVar << ") {\n";
    if (cm == 1u) {
        os << "      " << valVar << " = " << colsExpr << "[" << colIdx << "].compBase;\n";
    } else if (cm == 2u) {
        os << "      { uint _bw = " << colsExpr << "[" << colIdx << "].compBw; uint _bp = (" << rRef << " & 31u) * _bw; "
           << "device const uint *_pw = reinterpret_cast<device const uint *>(" << colsExpr << "[" << colIdx
           << "].data) + ulong(" << rRef << " >> 5u) * ulong(_bw) + (_bp >> 5u); "
           << "uint _dl = uint((ulong(_pw[0]) | (ulong(_pw[1]) << 32u)) >> (_bp & 31u)) & ((1u << _bw) - 1u); "
           << valVar << " = " << colsExpr << "[" << colIdx << "].compBase + ulong(_dl); }\n";
    } else if (cm == 3u) {
        os << "      " << valVar << " = jitLoadFixedComp(" << colsExpr << "[" << colIdx << "], " << rRef << ");\n";
    } else {
        switch (dtype) {
            case TENZZA_DTYPE_I8:
                os << "      " << valVar << " = ulong(long((reinterpret_cast<device const char *>(" << colsExpr << "[" << colIdx << "].data))[" << rRef << "]));\n";
                break;
            case TENZZA_DTYPE_I16:
                os << "      " << valVar << " = ulong(long((reinterpret_cast<device const short *>(" << colsExpr << "[" << colIdx << "].data))[" << rRef << "]));\n";
                break;
            case TENZZA_DTYPE_I32:
                os << "      " << valVar << " = ulong(long((reinterpret_cast<device const int *>(" << colsExpr << "[" << colIdx << "].data))[" << rRef << "]));\n";
                break;
            case TENZZA_DTYPE_I64:
                os << "      " << valVar << " = ulong((reinterpret_cast<device const long *>(" << colsExpr << "[" << colIdx << "].data))[" << rRef << "]);\n";
                break;
            case TENZZA_DTYPE_U8:
            case TENZZA_DTYPE_BOOL:
                os << "      " << valVar << " = ulong((reinterpret_cast<device const uchar *>(" << colsExpr << "[" << colIdx << "].data))[" << rRef << "]);\n";
                break;
            case TENZZA_DTYPE_U16:
                os << "      " << valVar << " = ulong((reinterpret_cast<device const ushort *>(" << colsExpr << "[" << colIdx << "].data))[" << rRef << "]);\n";
                break;
            case TENZZA_DTYPE_U32:
                os << "      " << valVar << " = ulong((reinterpret_cast<device const uint *>(" << colsExpr << "[" << colIdx << "].data))[" << rRef << "]);\n";
                break;
            case TENZZA_DTYPE_U64:
            case TENZZA_DTYPE_F64:
                os << "      " << valVar << " = (reinterpret_cast<device const ulong *>(" << colsExpr << "[" << colIdx << "].data))[" << rRef << "];\n";
                break;
            case TENZZA_DTYPE_F32:
                os << "      " << valVar << " = ulong(as_type<uint>((reinterpret_cast<device const float *>(" << colsExpr << "[" << colIdx << "].data))[" << rRef << "]));\n";
                break;
            default:
                os << "      " << valVar << " = jitLoadCol(" << colsExpr << "[" << colIdx << "], " << rowExpr << ", " << validVar << ");\n";
                break;
        }
    }
    os << "    } else { " << valVar << " = 0ul; }\n  }\n";
}

void emitProgramMslImpl(std::ostringstream &os,
                        const TenzzaExprProgramDesc &prog,
                        const int *colTypes,
                        const std::string &prefix,
                        const std::string &colsExpr,
                        const std::string &predsExpr,
                        const std::string &immExpr,
                        U32 immBase,
                        const std::string &rowExpr,
                        const std::string &errFlagExpr,
                        bool shortCircuitAnd,
                        std::string &outValVar,
                        std::string &outValidVar,
                        const ColSlot *cols,
                        const PreloadedColMap *preloaded = nullptr) {
    U32 maxReg = prog.output_reg;
    for (U32 pc = 0; pc < prog.num_instructions; ++pc) {
        maxReg = std::max<U32>(maxReg, prog.instructions[pc].dst_reg);
    }
    for (U32 r = 0; r <= maxReg; ++r) {
        os << "  ulong " << prefix << "r" << r << " = 0ul; bool " << prefix << "v" << r << " = false;\n";
    }

    int regTypes[64];
    for (int &t : regTypes) t = -1;

    auto R = [&](U32 r) { return prefix + "r" + std::to_string(r); };
    auto V = [&](U32 r) { return prefix + "v" + std::to_string(r); };

    auto toF64 = [&](U32 r, int dt) -> std::string {
        if (dt == TENZZA_DTYPE_F64) return "SoftF64{" + R(r) + "}";
        if (dt == TENZZA_DTYPE_F32) return "f64_from_f32(as_type<float>(uint(" + R(r) + ")))";
        if (dt == TENZZA_DTYPE_U64) return "f64_from_u64(" + R(r) + ")";
        return "f64_from_i64(long(" + R(r) + "))";
    };

    auto toF32 = [&](U32 r, int dt) -> std::string {
        if (dt == TENZZA_DTYPE_F32) return "as_type<float>(uint(" + R(r) + "))";
        if (dt == TENZZA_DTYPE_F64) return "f64_to_f32(SoftF64{" + R(r) + "})";
        if (dt == TENZZA_DTYPE_U64) return "float(" + R(r) + ")";
        return "float(long(" + R(r) + "))";
    };

    auto emitOneInst = [&](U32 pc) {
        const auto &ins = prog.instructions[pc];
        const U32 d = ins.dst_reg;
        const U32 s0 = ins.src0_reg;
        const U32 s1 = ins.src1_reg;
        const U32 s2 = ins.src2_reg;
        const int rt = ins.result_type;
        const U32 op = ins.opcode;
        const std::string dr = R(d), dv = V(d);

        if (op == TENZZA_EOP_COLUMN) {
            if (preloaded) {
                auto plIt = preloaded->find(s0);
                if (plIt != preloaded->end()) {
                    os << "  " << dr << " = " << plIt->second.first << "; " << dv << " = " << plIt->second.second << ";\n";
                } else {
                    emitTypedColLoad(os, colsExpr, s0, colTypes[s0], rowExpr, dr, dv, false, cols ? colSlotCompMode(cols[s0]) : 0u);
                }
            } else {
                emitTypedColLoad(os, colsExpr, s0, colTypes[s0], rowExpr, dr, dv, false, cols ? colSlotCompMode(cols[s0]) : 0u);
            }
        } else if (op == TENZZA_EOP_CONSTANT) {
            if (ins.flags & 1u) {
                os << "  " << dr << " = 0ul; " << dv << " = false;\n";
            } else {
                os << "  " << dr << " = ulong(" << immExpr << "[" << (immBase + pc) << "]); "
                   << dv << " = true;\n";
            }
        } else if (op == TENZZA_EOP_STRING_PRED_REF) {
            os << "  { uchar _pb = " << predsExpr << "[" << rowExpr << " * numPreds + " << s0 << "u]; "
               << dv << " = (_pb != 2u); " << dr << " = ulong(_pb == 1u); }\n";
        } else if (op == TENZZA_EOP_REFERENCE) {
            os << "  " << dr << " = " << R(s0) << "; " << dv << " = " << V(s0) << ";\n";
        } else if (op == TENZZA_EOP_IS_NULL) {
            os << "  " << dr << " = ulong(!" << V(s0) << "); " << dv << " = true;\n";
        } else if (op == TENZZA_EOP_IS_NOT_NULL) {
            os << "  " << dr << " = ulong(" << V(s0) << "); " << dv << " = true;\n";
        } else if (op == TENZZA_EOP_IS_TRUE) {
            os << "  " << dr << " = ulong(" << V(s0) << " && (" << R(s0) << " != 0ul)); " << dv << " = true;\n";
        } else if (op == TENZZA_EOP_IS_FALSE) {
            os << "  " << dr << " = ulong(" << V(s0) << " && (" << R(s0) << " == 0ul)); " << dv << " = true;\n";
        } else if (op == TENZZA_EOP_IS_NOT_TRUE) {
            os << "  " << dr << " = ulong(!(" << V(s0) << " && (" << R(s0) << " != 0ul))); " << dv << " = true;\n";
        } else if (op == TENZZA_EOP_IS_NOT_FALSE) {
            os << "  " << dr << " = ulong(!(" << V(s0) << " && (" << R(s0) << " == 0ul))); " << dv << " = true;\n";
        } else if (op == TENZZA_EOP_NOT) {
            os << "  " << dv << " = " << V(s0) << "; " << dr << " = " << dv << " ? ulong(" << R(s0) << " == 0ul) : 0ul;\n";
        } else if (op == TENZZA_EOP_AND) {
            os << "  { bool _f0 = " << V(s0) << " && (" << R(s0) << " == 0ul); "
               << "bool _f1 = " << V(s1) << " && (" << R(s1) << " == 0ul); "
               << "if (_f0 || _f1) { " << dv << " = true; " << dr << " = 0ul; } "
               << "else if (" << V(s0) << " && " << V(s1) << ") { " << dv << " = true; " << dr << " = 1ul; } "
               << "else { " << dv << " = false; " << dr << " = 0ul; } }\n";
        } else if (op == TENZZA_EOP_OR) {
            os << "  { bool _t0 = " << V(s0) << " && (" << R(s0) << " != 0ul); "
               << "bool _t1 = " << V(s1) << " && (" << R(s1) << " != 0ul); "
               << "if (_t0 || _t1) { " << dv << " = true; " << dr << " = 1ul; } "
               << "else if (" << V(s0) << " && " << V(s1) << ") { " << dv << " = true; " << dr << " = 0ul; } "
               << "else { " << dv << " = false; " << dr << " = 0ul; } }\n";
        } else if (op == TENZZA_EOP_COALESCE) {
            os << "  if (" << V(s0) << ") { " << dr << " = " << R(s0) << "; " << dv << " = true; } "
               << "else { " << dr << " = " << R(s1) << "; " << dv << " = " << V(s1) << "; }\n";
        } else if (op == TENZZA_EOP_CASE_WHEN) {
            os << "  if (" << V(s0) << " && (" << R(s0) << " != 0ul)) { "
               << dr << " = " << R(s1) << "; " << dv << " = " << V(s1) << "; } else { "
               << dr << " = " << R(s2) << "; " << dv << " = " << V(s2) << "; }\n";
        } else if (op == TENZZA_EOP_CAST || op == TENZZA_EOP_TRY_CAST) {
            const int st = regTypes[s0];
            os << "  if (!" << V(s0) << ") { " << dv << " = false; " << dr << " = 0ul; } else { "
               << dv << " = true; ";
            if (rt == st) {
                os << dr << " = " << R(s0) << ";";
            } else if (rt == TENZZA_DTYPE_F64) {
                os << dr << " = (" << toF64(s0, st) << ").bits;";
            } else if (rt == TENZZA_DTYPE_F32) {
                os << dr << " = ulong(as_type<uint>(" << toF32(s0, st) << "));";
            } else if (rt == TENZZA_DTYPE_BOOL) {
                if (st == TENZZA_DTYPE_F32) os << dr << " = ulong(as_type<float>(uint(" << R(s0) << ")) != 0.0f);";
                else if (st == TENZZA_DTYPE_F64) os << dr << " = ulong((" << R(s0) << " & ~(1ul << 63u)) != 0ul);";
                else os << dr << " = ulong(" << R(s0) << " != 0ul);";
            } else if (st == TENZZA_DTYPE_F64) {
                os << "bool _ov = false; long _iv = f64_to_i64(SoftF64{" << R(s0) << "}, _ov); ";
                if (op == TENZZA_EOP_TRY_CAST) os << "if (_ov) { " << dv << " = false; " << dr << " = 0ul; } else ";
                else os << "if (_ov) " << errFlagExpr << " = true; ";
                os << dr << " = ulong(_iv);";
            } else if (st == TENZZA_DTYPE_F32) {
                os << "float _fv = as_type<float>(uint(" << R(s0) << ")); "
                   << dr << " = ulong(long(rint(_fv)));";
            } else if (isSignedType(rt)) {
                const U32 bits = kTypeWidths[rt] * 8u;
                if (bits < 64u) {
                    const U32 sh = 64u - bits;
                    os << dr << " = ulong(long(" << R(s0) << " << " << sh << "u) >> " << sh << "u);";
                } else {
                    os << dr << " = " << R(s0) << ";";
                }
            } else {
                const U32 bits = kTypeWidths[rt] * 8u;
                if (bits < 64u) {
                    const U64 mask = (1ULL << bits) - 1ULL;
                    os << dr << " = " << R(s0) << " & " << mask << "ul;";
                } else {
                    os << dr << " = " << R(s0) << ";";
                }
            }
            os << " }\n";
        } else if (op == TENZZA_EOP_NEG || op == TENZZA_EOP_ABS) {
            const int st = regTypes[s0];
            os << "  if (!" << V(s0) << ") { " << dv << " = false; " << dr << " = 0ul; } else { "
               << dv << " = true; ";
            if (st == TENZZA_DTYPE_F64) {
                os << dr << " = " << (op == TENZZA_EOP_NEG ? "(" + R(s0) + " ^ (1ul << 63u))" : "(" + R(s0) + " & ~(1ul << 63u))") << ";";
            } else if (st == TENZZA_DTYPE_F32) {
                os << dr << " = " << (op == TENZZA_EOP_NEG ? "(" + R(s0) + " ^ 0x80000000ul)" : "(" + R(s0) + " & 0x7FFFFFFFul)") << ";";
            } else if (op == TENZZA_EOP_NEG) {
                os << "long _x = long(" << R(s0) << "); " << dr << " = ulong(-_x);";
            } else {
                os << "long _x = long(" << R(s0) << "); " << dr << " = ulong(_x < 0l ? -_x : _x);";
            }
            os << " }\n";
        } else if (op == TENZZA_EOP_BIT_NOT) {
            os << "  " << dv << " = " << V(s0) << "; " << dr << " = " << dv << " ? ~" << R(s0) << " : 0ul;\n";
        } else if (op == TENZZA_EOP_SIGN) {
            const int st = regTypes[s0];
            os << "  if (!" << V(s0) << ") { " << dv << " = false; " << dr << " = 0ul; } else { " << dv << " = true; ";
            if (st == TENZZA_DTYPE_F64) {
                os << "ulong _sb = " << R(s0)
                   << "; if ((_sb & 0x7FFFFFFFFFFFFFFFul) > 0x7FF0000000000000ul) { " << dr
                   << " = 0ul; } else { int _c = f64_cmp_total_order(SoftF64{_sb}, SoftF64{0ul}); "
                   << dr << " = ulong(long((_c > 0) - (_c < 0))); }";
            } else if (st == TENZZA_DTYPE_F32) {
                os << "float _f = as_type<float>(uint(" << R(s0) << ")); "
                   << dr << " = ulong(long((_f > 0.0f) - (_f < 0.0f)));";
            } else if (st == TENZZA_DTYPE_U64) {
                os << dr << " = ulong(" << R(s0) << " != 0ul);";
            } else {
                os << "long _x = long(" << R(s0) << "); " << dr << " = ulong(long((_x > 0l) - (_x < 0l)));";
            }
            os << " }\n";
        } else if (op >= TENZZA_EOP_FLOOR && op <= TENZZA_EOP_ROUND) {
            const int st = regTypes[s0];
            os << "  if (!" << V(s0) << ") { " << dv << " = false; " << dr << " = 0ul; } else { " << dv << " = true; ";
            if (st == TENZZA_DTYPE_F64) {
                os << dr << " = jitFloatRoundOp(" << R(s0) << ", " << op << "u);";
            } else if (st == TENZZA_DTYPE_F32) {
                os << "ulong _rb = jitFloatRoundOp(f64_from_f32(as_type<float>(uint(" << R(s0) << "))).bits, " << op << "u); "
                   << dr << " = " << (rt == TENZZA_DTYPE_F32 ? "ulong(as_type<uint>(f64_to_f32(SoftF64{_rb})))" : "_rb") << ";";
            } else {
                os << dr << " = " << R(s0) << ";";
            }
            os << " }\n";
        } else if ((op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_EXTRACT_MINUTE) ||
                   (op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_TIMESTAMP_TO_DATE) ||
                   op == TENZZA_EOP_EPOCH_MS) {
            const int st = regTypes[s0];
            const bool isTrunc = (op == TENZZA_EOP_DATE_TRUNC_MINUTE ||
                                  (op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_DATE_TRUNC_YEAR) ||
                                  op == TENZZA_EOP_TIMESTAMP_TO_DATE);
            os << "  if (!" << V(s0) << ") { " << dv << " = false; " << dr << " = 0ul; } else { " << dv << " = true; ";
            if (st == TENZZA_DTYPE_I32) {
                os << "int _r32 = int(long(" << R(s0) << ")); int _ik = (_r32 == 2147483647) ? 1 : (_r32 == -2147483647 ? -1 : (_r32 == (-2147483647 - 1) ? -2 : 0)); ";
            } else {
                os << "long _r64 = long(" << R(s0) << "); int _ik = (_r64 == 9223372036854775807l) ? 1 : (_r64 == -9223372036854775807l ? -1 : (_r64 == (-9223372036854775807l - 1l) ? -2 : 0)); ";
            }
            if (isTrunc) {
                if (rt == TENZZA_DTYPE_I32) {
                    os << "if (_ik != 0) { " << dr << " = ulong(long(_ik == 1 ? 2147483647 : (_ik == -1 ? -2147483647 : (-2147483647 - 1)))); } else { ";
                } else {
                    os << "if (_ik != 0) { " << dr << " = ulong(_ik == 1 ? 9223372036854775807l : (_ik == -1 ? -9223372036854775807l : (-9223372036854775807l - 1l))); } else { ";
                }
            } else {
                os << "if (_ik != 0) { " << dv << " = false; " << dr << " = 0ul; } else { ";
            }
            if (st == TENZZA_DTYPE_I32) {
                os << "long _days = long(_r32); long _us = _days * 86400000000l; ";
            } else {
                os << "long _us = _r64; long _days = jitFloorDiv(_us, 86400000000l); ";
            }
            os << "long _secs = (_us - _days * 86400000000l) / 1000000l; ";
            switch (op) {
            case TENZZA_EOP_TIMESTAMP_TO_DATE: os << dr << " = ulong(_days);"; break;
            case TENZZA_EOP_DATE_TRUNC_SECOND: os << dr << " = ulong(jitFloorDiv(_us, 1000000l) * 1000000l);"; break;
            case TENZZA_EOP_DATE_TRUNC_MINUTE: os << dr << " = ulong(jitFloorDiv(_us, 60000000l) * 60000000l);"; break;
            case TENZZA_EOP_DATE_TRUNC_WEEK:   os << "long _wd = ((_days + 3l) % 7l + 7l) % 7l; long _td = _days - _wd; " << dr << " = ulong(" << (rt == TENZZA_DTYPE_I32 ? "_td" : "_td * 86400000000l") << ");"; break;
            case TENZZA_EOP_DATE_TRUNC_MONTH:  os << "int3 _c = jitCivilFromDays(_days); long _td = jitDaysFromCivil(_c.x, _c.y, 1); " << dr << " = ulong(" << (rt == TENZZA_DTYPE_I32 ? "_td" : "_td * 86400000000l") << ");"; break;
            case TENZZA_EOP_DATE_TRUNC_QUARTER: os << "int3 _c = jitCivilFromDays(_days); long _td = jitDaysFromCivil(_c.x, ((_c.y - 1) / 3) * 3 + 1, 1); " << dr << " = ulong(" << (rt == TENZZA_DTYPE_I32 ? "_td" : "_td * 86400000000l") << ");"; break;
            case TENZZA_EOP_DATE_TRUNC_YEAR:   os << "int3 _c = jitCivilFromDays(_days); long _td = jitDaysFromCivil(_c.x, 1, 1); " << dr << " = ulong(" << (rt == TENZZA_DTYPE_I32 ? "_td" : "_td * 86400000000l") << ");"; break;
            case TENZZA_EOP_DATE_TRUNC_HOUR:   os << dr << " = ulong(jitFloorDiv(_us, 3600000000l) * 3600000000l);"; break;
            case TENZZA_EOP_DATE_TRUNC_DAY:    os << dr << " = ulong(_days);"; break;
            case TENZZA_EOP_EXTRACT_SECOND:    os << dr << " = ulong(_secs % 60l);"; break;
            case TENZZA_EOP_EXTRACT_MINUTE:    os << dr << " = ulong((_secs / 60l) % 60l);"; break;
            case TENZZA_EOP_EXTRACT_HOUR:      os << dr << " = ulong(_secs / 3600l);"; break;
            case TENZZA_EOP_EXTRACT_YEAR:      os << "int3 _c = jitCivilFromDays(_days); " << dr << " = ulong(long(_c.x));"; break;
            case TENZZA_EOP_EXTRACT_MONTH:     os << "int3 _c = jitCivilFromDays(_days); " << dr << " = ulong(long(_c.y));"; break;
            case TENZZA_EOP_EXTRACT_DAY:       os << "int3 _c = jitCivilFromDays(_days); " << dr << " = ulong(long(_c.z));"; break;
            case TENZZA_EOP_EXTRACT_QUARTER:   os << "int3 _c = jitCivilFromDays(_days); " << dr << " = ulong(long((_c.y - 1) / 3 + 1));"; break;
            case TENZZA_EOP_EXTRACT_DOW:       os << dr << " = ulong(((_days + 4l) % 7l + 7l) % 7l);"; break;
            case TENZZA_EOP_EXTRACT_DOY:       os << "int3 _c = jitCivilFromDays(_days); " << dr << " = ulong(_days - jitDaysFromCivil(_c.x, 1, 1) + 1l);"; break;
            case TENZZA_EOP_EPOCH_MS:          os << dr << " = ulong(_us / 1000l);"; break;
            default: os << dr << " = ulong(_days);"; break;
            }
            os << " } }\n";
        } else if ((op >= TENZZA_EOP_EQUAL && op <= TENZZA_EOP_GREATER_THAN_OR_EQUAL) ||
                   op == TENZZA_EOP_IS_DISTINCT_FROM || op == TENZZA_EOP_IS_NOT_DISTINCT_FROM ||
                   op == TENZZA_EOP_NULLIF || op == TENZZA_EOP_GREATEST || op == TENZZA_EOP_LEAST) {
            const int t0 = regTypes[s0], t1 = regTypes[s1];
            const bool cmpF64 = (t0 == TENZZA_DTYPE_F64 || t1 == TENZZA_DTYPE_F64);
            const bool cmpF32 = (!cmpF64 && (t0 == TENZZA_DTYPE_F32 || t1 == TENZZA_DTYPE_F32));
            const bool cmpU64 = (!cmpF64 && !cmpF32 && (t0 == TENZZA_DTYPE_U64 || t1 == TENZZA_DTYPE_U64));
            auto emitCmpExpr = [&]() -> std::string {
                if (cmpF64) return "f64_cmp_total_order(" + toF64(s0, t0) + ", " + toF64(s1, t1) + ")";
                if (cmpF32) return "f64_cmp_total_order(f64_from_f32(" + toF32(s0, t0) + "), f64_from_f32(" + toF32(s1, t1) + "))";
                if (cmpU64) return "((" + R(s0) + " > " + R(s1) + ") - (" + R(s0) + " < " + R(s1) + "))";
                return "((long(" + R(s0) + ") > long(" + R(s1) + ")) - (long(" + R(s0) + ") < long(" + R(s1) + ")))";
            };
            if (op == TENZZA_EOP_IS_DISTINCT_FROM || op == TENZZA_EOP_IS_NOT_DISTINCT_FROM) {
                os << "  { bool _eq = (" << V(s0) << " == " << V(s1) << ") && (!" << V(s0)
                   << " || (" << emitCmpExpr() << " == 0)); "
                   << dv << " = true; " << dr << " = ulong("
                   << (op == TENZZA_EOP_IS_NOT_DISTINCT_FROM ? "_eq" : "!_eq") << "); }\n";
            } else if (op == TENZZA_EOP_NULLIF) {
                os << "  if (!" << V(s0) << ") { " << dv << " = false; " << dr << " = 0ul; } "
                   << "else if (" << V(s1) << " && (" << emitCmpExpr() << " == 0)) { "
                   << dv << " = false; " << dr << " = 0ul; } else { "
                   << dv << " = true; " << dr << " = " << R(s0) << "; }\n";
            } else if (op == TENZZA_EOP_GREATEST || op == TENZZA_EOP_LEAST) {
                os << "  if (!" << V(s0) << ") { " << dv << " = " << V(s1) << "; " << dr << " = " << R(s1) << "; } "
                   << "else if (!" << V(s1) << ") { " << dv << " = true; " << dr << " = " << R(s0) << "; } "
                   << "else { " << dv << " = true; " << dr << " = ((" << emitCmpExpr()
                   << (op == TENZZA_EOP_GREATEST ? " > 0" : " < 0") << ") ? " << R(s0) << " : " << R(s1) << "); }\n";
            } else {
                const char *cmpOp = (op == TENZZA_EOP_EQUAL) ? "== 0" :
                                    (op == TENZZA_EOP_NOT_EQUAL) ? "!= 0" :
                                    (op == TENZZA_EOP_LESS_THAN) ? "< 0" :
                                    (op == TENZZA_EOP_LESS_THAN_OR_EQUAL) ? "<= 0" :
                                    (op == TENZZA_EOP_GREATER_THAN) ? "> 0" : ">= 0";
                os << "  " << dv << " = " << V(s0) << " && " << V(s1) << "; "
                   << dr << " = " << dv << " ? ulong(" << emitCmpExpr() << " " << cmpOp << ") : 0ul;\n";
            }
        } else if (op >= TENZZA_EOP_BIT_AND && op <= TENZZA_EOP_BIT_SHR) {
            const U32 bits = kTypeWidths[rt] * 8u;
            const U32 sh = 64u - bits;
            os << "  " << dv << " = " << V(s0) << " && " << V(s1) << "; if (" << dv << ") { ulong _b = ";
            if (op == TENZZA_EOP_BIT_AND) os << "(" << R(s0) << " & " << R(s1) << ")";
            else if (op == TENZZA_EOP_BIT_OR) os << "(" << R(s0) << " | " << R(s1) << ")";
            else if (op == TENZZA_EOP_BIT_XOR) os << "(" << R(s0) << " ^ " << R(s1) << ")";
            else if (op == TENZZA_EOP_BIT_SHL) os << "(" << R(s1) << " >= 64ul ? 0ul : (" << R(s0) << " << " << R(s1) << "))";
            else os << "(" << R(s1) << " >= 64ul ? 0ul : " << (isSignedType(regTypes[s0]) ? "ulong(long(" + R(s0) + ") >> " + R(s1) + ")" : "(" + R(s0) + " >> " + R(s1) + ")") << ")";
            if (isSignedType(rt)) os << "; " << dr << " = ulong(long(_b << " << sh << "u) >> " << sh << "u); } else { " << dr << " = 0ul; }\n";
            else os << "; " << dr << " = _b & (~0ul >> " << sh << "u); } else { " << dr << " = 0ul; }\n";
        } else {
            const int t0 = regTypes[s0], t1 = regTypes[s1];
            os << "  if (!" << V(s0) << " || !" << V(s1) << ") { " << dv << " = false; " << dr << " = 0ul; } else { " << dv << " = true; ";
            if (rt == TENZZA_DTYPE_F64) {
                const char *fn = (op == TENZZA_EOP_ADD) ? "f64_add" :
                                 (op == TENZZA_EOP_SUBTRACT) ? "f64_sub" :
                                 (op == TENZZA_EOP_MULTIPLY) ? "f64_mul" : "f64_div";
                os << dr << " = " << fn << "(" << toF64(s0, t0) << ", " << toF64(s1, t1) << ").bits;";
            } else if (rt == TENZZA_DTYPE_F32) {
                const char *aop = (op == TENZZA_EOP_ADD) ? "+" :
                                  (op == TENZZA_EOP_SUBTRACT) ? "-" :
                                  (op == TENZZA_EOP_MULTIPLY) ? "*" : "/";
                os << "float _rf = " << toF32(s0, t0) << " " << aop << " " << toF32(s1, t1) << "; "
                   << dr << " = ulong(as_type<uint>(_rf));";
            } else if (op == TENZZA_EOP_DIVIDE || op == TENZZA_EOP_INT_DIV || op == TENZZA_EOP_MOD) {
                if (rt == TENZZA_DTYPE_U64) {
                    os << "ulong _ua = " << R(s0) << ", _ub = " << R(s1) << "; "
                       << "if (_ub == 0ul) { " << dv << " = false; " << dr << " = 0ul; } "
                       << "else if ((_ub & (_ub - 1ul)) == 0ul) { "
                       << dr << (op == TENZZA_EOP_MOD ? " = _ua & (_ub - 1ul); } " : " = _ua >> ctz(_ub); } ")
                       << "else { " << dr << " = _ua " << (op == TENZZA_EOP_MOD ? "% " : "/ ") << "_ub; }";
                } else {
                    os << "long _a = long(" << R(s0) << "), _b = long(" << R(s1) << "); "
                       << "if (_b == 0l) { " << dv << " = false; " << dr << " = 0ul; } "
                       << "else if (_a == (-9223372036854775807l - 1l) && _b == -1l) { " << errFlagExpr << " = true; " << dr << " = 0ul; } "
                       << "else { " << dr << " = ulong(_a " << (op == TENZZA_EOP_MOD ? "% " : "/ ") << "_b); }";
                }
            } else if (op == TENZZA_EOP_MULTIPLY || op == TENZZA_EOP_DECIMAL_MULTIPLY) {
                if (rt == TENZZA_DTYPE_U64 && op == TENZZA_EOP_MULTIPLY) {
                    os << "ulong _ua = " << R(s0) << ", _ub = " << R(s1) << "; ulong _ulo = _ua * _ub; "
                       << "if (mulhi(_ua, _ub) != 0ul) " << errFlagExpr << " = true; "
                       << dr << " = _ulo;";
                } else {
                    os << "long _a = long(" << R(s0) << "), _b = long(" << R(s1) << "); "
                       << "long _lo = long(ulong(_a) * ulong(_b)); long _hi = mulhi(_a, _b); "
                       << "if (_hi != (_lo >> 63)) " << errFlagExpr << " = true; "
                       << dr << " = ulong(_lo);";
                }
                if (op == TENZZA_EOP_DECIMAL_MULTIPLY) {
                    const U32 w = ins.aux_u8 ? U32(ins.aux_u8) : (rt == TENZZA_DTYPE_I32 ? 9u : 18u);
                    U64 lim = 1ULL;
                    for (U32 pi = 0u; pi < std::min<U32>(w, 19u); ++pi) lim *= 10ULL;
                    os << " { ulong _mag = (_lo < 0l) ? (0ul - ulong(_lo)) : ulong(_lo); if (_mag >= " << lim << "ul) " << errFlagExpr << " = true; }";
                } else if (rt == TENZZA_DTYPE_I8) os << " if (_lo < -128l || _lo > 127l) " << errFlagExpr << " = true;";
                else if (rt == TENZZA_DTYPE_I16) os << " if (_lo < -32768l || _lo > 32767l) " << errFlagExpr << " = true;";
                else if (rt == TENZZA_DTYPE_I32) os << " if (_lo < -2147483648l || _lo > 2147483647l) " << errFlagExpr << " = true;";
                else if (rt == TENZZA_DTYPE_U8) os << " if (_lo < 0l || _lo > 255l) " << errFlagExpr << " = true;";
                else if (rt == TENZZA_DTYPE_U16) os << " if (_lo < 0l || _lo > 65535l) " << errFlagExpr << " = true;";
                else if (rt == TENZZA_DTYPE_U32) os << " if (_lo < 0l || _lo > 4294967295l) " << errFlagExpr << " = true;";
            } else {
                const bool isAdd = (op == TENZZA_EOP_ADD || op == TENZZA_EOP_DECIMAL_ADD);
                if (rt == TENZZA_DTYPE_U64) {
                    os << "ulong _a = " << R(s0) << ", _b = " << R(s1) << "; "
                       << "ulong _c = _a " << (isAdd ? "+" : "-") << " _b; "
                       << "if (" << (isAdd ? "_c < _a" : "_a < _b") << ") " << errFlagExpr << " = true; "
                       << dr << " = _c;";
                } else {
                    os << "long _a = long(" << R(s0) << "), _b = long(" << R(s1) << "); "
                       << "long _c = long(ulong(_a) " << (isAdd ? "+" : "-") << " ulong(_b)); "
                       << "if (" << (isAdd ? "((_a ^ _c) & (_b ^ _c)) < 0l" : "((_a ^ _b) & (_a ^ _c)) < 0l")
                       << ") " << errFlagExpr << " = true; " << dr << " = ulong(_c);";
                    if (op == TENZZA_EOP_DECIMAL_ADD || op == TENZZA_EOP_DECIMAL_SUBTRACT) {
                        const U32 w = ins.aux_u8 ? U32(ins.aux_u8) : (rt == TENZZA_DTYPE_I32 ? 9u : 18u);
                        U64 lim = 1ULL;
                        for (U32 pi = 0u; pi < std::min<U32>(w, 19u); ++pi) lim *= 10ULL;
                        os << " { ulong _mag = (_c < 0l) ? ulong(-_c) : ulong(_c); if (_mag >= " << lim << "ul) " << errFlagExpr << " = true; }";
                    } else if (rt == TENZZA_DTYPE_I8) os << " if (_c < -128l || _c > 127l) " << errFlagExpr << " = true;";
                    else if (rt == TENZZA_DTYPE_I16) os << " if (_c < -32768l || _c > 32767l) " << errFlagExpr << " = true;";
                    else if (rt == TENZZA_DTYPE_I32) os << " if (_c < -2147483648l || _c > 2147483647l) " << errFlagExpr << " = true;";
                    else if (rt == TENZZA_DTYPE_U8) os << " if (_c < 0l || _c > 255l) " << errFlagExpr << " = true;";
                    else if (rt == TENZZA_DTYPE_U16) os << " if (_c < 0l || _c > 65535l) " << errFlagExpr << " = true;";
                    else if (rt == TENZZA_DTYPE_U32) os << " if (_c < 0l || _c > 4294967295l) " << errFlagExpr << " = true;";
                }
            }
            os << " }\n";
        }
        regTypes[d] = rt;
    };

    if (shortCircuitAnd && prog.output_dtype == TENZZA_DTYPE_BOOL &&
        prog.num_instructions >= 5u && prog.num_instructions <= 64u && maxReg < 64u) {
        int defPc[64];
        int defCnt[64]{};
        for (int &x : defPc) x = -1;
        bool safeSsa = true;
        for (U32 pc = 0u; pc < prog.num_instructions; ++pc) {
            const auto &ins = prog.instructions[pc];
            const U32 op = ins.opcode;
            if (ins.dst_reg >= 64u) { safeSsa = false; break; }
            defPc[ins.dst_reg] = int(pc);
            if (++defCnt[ins.dst_reg] > 1) { safeSsa = false; break; }
            bool opOk = (op == TENZZA_EOP_COLUMN || op == TENZZA_EOP_CONSTANT ||
                         op == TENZZA_EOP_STRING_PRED_REF || op == TENZZA_EOP_REFERENCE ||
                         op == TENZZA_EOP_IS_NULL || op == TENZZA_EOP_IS_NOT_NULL ||
                         op == TENZZA_EOP_IS_TRUE || op == TENZZA_EOP_IS_FALSE ||
                         op == TENZZA_EOP_IS_NOT_TRUE || op == TENZZA_EOP_IS_NOT_FALSE ||
                         op == TENZZA_EOP_NOT || op == TENZZA_EOP_AND || op == TENZZA_EOP_OR ||
                         op == TENZZA_EOP_COALESCE ||
                         (op >= TENZZA_EOP_EQUAL && op <= TENZZA_EOP_GREATER_THAN_OR_EQUAL));
            if (op == TENZZA_EOP_CAST || op == TENZZA_EOP_TRY_CAST) {
                int sPc = (ins.src0_reg < 64u) ? defPc[ins.src0_reg] : -1;
                if (sPc >= 0) {
                    int st = prog.instructions[sPc].result_type;
                    if (st != TENZZA_DTYPE_F64 && st != TENZZA_DTYPE_F32) opOk = true;
                }
            }
            if (!opOk) { safeSsa = false; break; }
        }
        if (safeSsa && defPc[prog.output_reg] >= 0 &&
            prog.instructions[defPc[prog.output_reg]].opcode == TENZZA_EOP_AND) {
            std::vector<U32> roots;
            std::vector<U32> stk{prog.output_reg};
            while (!stk.empty()) {
                U32 r = stk.back();
                stk.pop_back();
                int p = defPc[r];
                if (p >= 0 && prog.instructions[p].opcode == TENZZA_EOP_AND) {
                    stk.push_back(prog.instructions[p].src1_reg);
                    stk.push_back(prog.instructions[p].src0_reg);
                } else {
                    roots.push_back(r);
                }
            }
            if (roots.size() >= 2u) {
                auto collectDeps = [&](U32 rootReg) -> U64 {
                    U64 m = 0ull;
                    std::vector<U32> w{rootReg};
                    while (!w.empty()) {
                        U32 r = w.back(); w.pop_back();
                        if (r >= 64u || defPc[r] < 0) continue;
                        U32 pc = U32(defPc[r]);
                        if ((m >> pc) & 1ull) continue;
                        m |= (1ull << pc);
                        const auto &ins = prog.instructions[pc];
                        U32 op = ins.opcode;
                        if (op == TENZZA_EOP_COLUMN || op == TENZZA_EOP_CONSTANT || op == TENZZA_EOP_STRING_PRED_REF) {
                            continue;
                        }
                        w.push_back(ins.src0_reg);
                        if (op == TENZZA_EOP_AND || op == TENZZA_EOP_OR || op == TENZZA_EOP_COALESCE ||
                            (op >= TENZZA_EOP_EQUAL && op <= TENZZA_EOP_GREATER_THAN_OR_EQUAL)) {
                            w.push_back(ins.src1_reg);
                        }
                    }
                    return m;
                };
                struct Conj { U32 root; U64 mask; U32 score; U32 origIdx; };
                std::vector<Conj> conjs;
                conjs.reserve(roots.size());
                for (U32 i = 0u; i < roots.size(); ++i) {
                    U64 dm = collectDeps(roots[i]);
                    U32 colBytes = 0u;
                    for (U32 pc = 0u; pc < prog.num_instructions; ++pc) {
                        if (((dm >> pc) & 1ull) && prog.instructions[pc].opcode == TENZZA_EOP_COLUMN) {
                            int ct = colTypes[prog.instructions[pc].src0_reg];
                            colBytes += (ct >= 0 && ct <= TENZZA_DTYPE_I128) ? kTypeWidths[ct] : 8u;
                        }
                    }
                    int rpc = defPc[roots[i]];
                    U32 rootOp = (rpc >= 0) ? prog.instructions[rpc].opcode : 0u;
                    uint8_t cBucket = 3u;
                    bool isZeroConst = false;
                    if (rpc >= 0 && (rootOp == TENZZA_EOP_EQUAL || rootOp == TENZZA_EOP_NOT_EQUAL)) {
                        const auto &rins = prog.instructions[rpc];
                        U32 srcs[2] = {rins.src0_reg, rins.src1_reg};
                        for (U32 si = 0u; si < 2u; ++si) {
                            int spc = (srcs[si] < 64u) ? defPc[srcs[si]] : -1;
                            if (spc >= 0 && prog.instructions[spc].opcode == TENZZA_EOP_CONSTANT) {
                                cBucket = constEntropyBucket(prog.instructions[spc]);
                                isZeroConst = !(prog.instructions[spc].flags & 1u) &&
                                              prog.instructions[spc].imm_i64 == 0ll &&
                                              prog.instructions[spc].result_type != TENZZA_DTYPE_F32 &&
                                              prog.instructions[spc].result_type != TENZZA_DTYPE_F64;
                                break;
                            }
                        }
                    }
                    U32 tier = 5u;
                    if (rootOp == TENZZA_EOP_EQUAL) {
                        tier = (cBucket == 0u) ? 0u : (cBucket == 1u ? 1u : 3u);
                    } else if (rootOp == TENZZA_EOP_NOT_EQUAL) {
                        tier = isZeroConst ? 2u : 4u;
                    } else if (rootOp >= TENZZA_EOP_LESS_THAN && rootOp <= TENZZA_EOP_GREATER_THAN_OR_EQUAL) {
                        tier = 4u;
                    }
                    conjs.push_back({roots[i], dm, tier * 64u + colBytes, i});
                }
                bool anyEq = false;
                for (const auto &c : conjs) if (c.score < 256u) anyEq = true;
                if (!anyEq && conjs.size() < 5u) {
                    for (U32 pc = 0; pc < prog.num_instructions; ++pc) emitOneInst(pc);
                    outValVar = R(prog.output_reg);
                    outValidVar = V(prog.output_reg);
                    return;
                }
                std::stable_sort(conjs.begin(), conjs.end(), [](const Conj &a, const Conj &b) {
                    return a.score != b.score ? a.score < b.score : a.origIdx < b.origIdx;
                });
                const std::string okVar = prefix + "sc_ok";
                os << "  bool " << okVar << " = true;\n";
                U64 emitted = 0ull;
                for (const auto &c : conjs) {
                    U64 todo = c.mask & ~emitted;
                    os << "  if (" << okVar << ") {\n";
                    for (U32 pc = 0u; pc < prog.num_instructions; ++pc) {
                        if ((todo >> pc) & 1ull) {
                            emitOneInst(pc);
                            emitted |= (1ull << pc);
                        }
                    }
                    os << "    if (!" << V(c.root) << " || " << R(c.root) << " == 0ul) " << okVar << " = false;\n"
                       << "  }\n";
                }
                outValVar = "ulong(" + okVar + ")";
                outValidVar = "true";
                return;
            }
        }
    }

    for (U32 pc = 0; pc < prog.num_instructions; ++pc) emitOneInst(pc);
    outValVar = R(prog.output_reg);
    outValidVar = V(prog.output_reg);
}

void emitProgramMsl(std::ostringstream &os,
                    const TenzzaExprProgramDesc &prog,
                    const int *colTypes,
                    const std::string &prefix,
                    const std::string &colsExpr,
                    const std::string &predsExpr,
                    const std::string &immExpr,
                    U32 immBase,
                    const std::string &rowExpr,
                    const std::string &errFlagExpr,
                    std::string &outValVar,
                    std::string &outValidVar,
                    const ColSlot *cols,
                    const PreloadedColMap *preloaded) {
    emitProgramMslImpl(os, prog, colTypes, prefix, colsExpr, predsExpr, immExpr, immBase,
                       rowExpr, errFlagExpr, false, outValVar, outValidVar, cols, preloaded);
}

id<MTLComputePipelineState> getOrCompileJitPipeline(const std::string &cacheKey,
                                                    const std::string &mslSource,
                                                    const char *fnName) {
    auto t0 = std::chrono::steady_clock::now();
    bool hit = false;
    id<MTLComputePipelineState> st = m8::compileKernel(cacheKey, mslSource.c_str(), fnName, &hit);
    auto &stats = jitStats();
    if (hit) {
        stats.hits.fetch_add(1, std::memory_order_relaxed);
    } else {
        stats.misses.fetch_add(1, std::memory_order_relaxed);
        const auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        stats.totalUs.fetch_add(static_cast<U64>(std::max<int64_t>(0, dt)), std::memory_order_relaxed);
        if (st) stats.compiled.fetch_add(1, std::memory_order_relaxed);
        else stats.failed.fetch_add(1, std::memory_order_relaxed);
    }
    return st;
}

} // namespace m8::jit

namespace m8 {
using namespace m8::jit;

bool m8::jit::aggSpecializationsDisabled(const TenzzaAggPlanDesc &plan,
                                         const TenzzaAggFusedExprInput *fusion) {
    if (specializationsDisabled()) return true;
    if (fusion) {
        if (specializationsDisabled(fusion->filter_prog_or_null)) return true;
        if (fusion->key_progs_or_null && plan.num_keys <= TENZZA_AGG_MAX_KEYS) {
            for (U32 k = 0; k < plan.num_keys; ++k) {
                if (specializationsDisabled(fusion->key_progs_or_null[k])) return true;
            }
        }
        if (fusion->agg_progs_or_null && plan.num_aggs <= TENZZA_AGG_MAX_AGGS) {
            for (U32 a = 0; a < plan.num_aggs; ++a) {
                if (specializationsDisabled(fusion->agg_progs_or_null[a])) return true;
            }
        }
    }
    if (plan.keys && plan.num_keys <= TENZZA_AGG_MAX_KEYS) {
        for (U32 k = 0; k < plan.num_keys; ++k) {
            if (plan.keys[k].is_expr && specializationsDisabled(plan.keys[k].expr_program_or_null)) {
                return true;
            }
        }
    }
    if (plan.aggs && plan.num_aggs <= TENZZA_AGG_MAX_AGGS) {
        for (U32 a = 0; a < plan.num_aggs; ++a) {
            if (plan.aggs[a].has_expr_input &&
                specializationsDisabled(plan.aggs[a].expr_input_or_null)) {
                return true;
            }
        }
    }
    return false;
}

int jitEvalExpr(const TenzzaExprProgramDesc *prog,
                const TenzzaColumnView *inputs,
                uint32_t count,
                const uint8_t *predicates,
                uint32_t numPreds,
                const uint64_t *filterBitsOrNull,
                TenzzaColumnView *out) {
    if (specializationsDisabled(prog) || !prog || !out || count > 32u || !isJitNumericType(out->dtype)) {
        return 1;
    }
    if (out->storage_kind != TENZZA_STORAGE_FLAT || prog->output_dtype != out->dtype) return 1;
    const U64 rows = count ? inputs[0].row_count : out->row_count;
    if (!rows || rows > UINT32_MAX) return 1;
    if (out->dtype == TENZZA_DTYPE_BOOL && !out->d_data && out->d_valid_bits) {
        if (predicates || numPreds) return 1;
        int brc = jitEvalBitmask(prog, inputs, count, rows, filterBitsOrNull, nullptr, 0u,
                                 out->d_valid_bits, nullptr);
        if (brc == TENZZA_EXPR_OK) {
            out->row_count = rows;
            out->has_nulls = 0u;
        }
        return brc;
    }
    if (!out->d_data) return 1;

    ColSlot cols[32]{};
    int colTypes[32]{};
    std::vector<std::shared_ptr<void>> pins;
    for (U32 i = 0; i < count; ++i) {
        if (inputs[i].row_count != rows) return 1;
        if (!resolveNumericCol(inputs[i], cols[i], pins)) return 1;
        colTypes[i] = inputs[i].dtype;
    }
    bool needF64 = false, needI128 = false;
    if (!canJitProgram(*prog, colTypes, count, numPreds, needF64, needI128)) return 1;

    Hash128 sig;
    sig.mix(0x4558505231ULL);
    sig.mix(filterBitsOrNull != nullptr);
    sig.mix(out->d_valid_bits != nullptr);
    hashProgramStructure(sig, *prog, colTypes, count, cols);
    const std::string key = "expr_" + sig.hex();

    std::ostringstream src;
    src << softMathSource() << "\n" << kCommonJitHelpers << "\n";
    src << "struct ExprJitCfg {\n"
        << "  uint rows, numPreds, outDtype, hasValidOut;\n"
        << "  JitColSlot cols[32];\n"
        << "  long imm[64];\n"
        << "};\n"
        << "kernel void jit_expr(constant ExprJitCfg &cfg [[buffer(0)]],\n"
        << "                     device const uchar *preds [[buffer(1)]],\n"
        << "                     device const ulong *inMask [[buffer(2)]],\n"
        << "                     device uchar *outData [[buffer(3)]],\n"
        << "                     device uint *outValid [[buffer(4)]],\n"
        << "                     device atomic_uint *flags [[buffer(5)]],\n"
        << "                     uint row [[thread_position_in_grid]],\n"
        << "                     uint lane [[thread_index_in_simdgroup]]) {\n"
        << "  const uint rows = cfg.rows;\n"
        << "  const uint numPreds = cfg.numPreds;\n"
        << "  bool active = (row < rows) && (!inMask || jitBit(inMask, row));\n"
        << "  bool rowErr = false;\n"
        << "  bool outV = false;\n"
        << "  ulong outVal = 0ul;\n"
        << "  if (active) {\n";
    std::string valVar, validVar;
    emitProgramMsl(src, *prog, colTypes, "e_", "cfg.cols", "preds", "cfg.imm", 0u,
                   "row", "rowErr", valVar, validVar, cols);
    src << "    outVal = " << valVar << "; outV = " << validVar << ";\n"
        << "    jitStoreCol(outData, cfg.outDtype, row, outV ? outVal : 0ul);\n"
        << "  } else if (row < rows) {\n"
        << "    jitStoreCol(outData, cfg.outDtype, row, 0ul);\n"
        << "  }\n"
        << "  uint ballot = uint(simd_vote::vote_t(simd_ballot(row < rows && outV)));\n"
        << "  uint word32 = row >> 5u;\n"
        << "  uint numWords32 = ((rows + 63u) >> 6u) * 2u;\n"
        << "  if (cfg.hasValidOut && lane == 0u && word32 < numWords32) {\n"
        << "    outValid[word32] = ballot;\n"
        << "  }\n"
        << "  bool anyErr = simd_any(rowErr);\n"
        << "  bool anyNull = simd_any(row < rows && !outV);\n"
        << "  if (lane == 0u) {\n"
        << "    uint fl = (anyErr ? 1u : 0u) | (anyNull ? 2u : 0u);\n"
        << "    if (fl) atomic_fetch_or_explicit(flags, fl, memory_order_relaxed);\n"
        << "  }\n"
        << "}\n";

    id<MTLComputePipelineState> st = getOrCompileJitPipeline(key, src.str(), "jit_expr");
    if (!st) return 1;

    struct ExprJitCfg {
        U32 rows, numPreds, outDtype, hasValidOut;
        ColSlot cols[32];
        I64 imm[64];
    };
    JitScratch cfgBuf, flagsBuf;
    if (!cfgBuf.alloc(sizeof(ExprJitCfg)) || !flagsBuf.alloc(4)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    auto *cfg = static_cast<ExprJitCfg *>(cfgBuf.ptr);
    std::memset(cfg, 0, sizeof(ExprJitCfg));
    cfg->rows = U32(rows);
    cfg->numPreds = numPreds;
    cfg->outDtype = U32(out->dtype);
    cfg->hasValidOut = out->d_valid_bits != nullptr ? 1u : 0u;
    for (U32 i = 0; i < count; ++i) cfg->cols[i] = cols[i];
    for (U32 pc = 0; pc < prog->num_instructions; ++pc) cfg->imm[pc] = prog->instructions[pc].imm_i64;
    auto *status = static_cast<U32 *>(flagsBuf.ptr);
    *status = 0u;

    // Determine if expression is provably overflow/error-free (skips synchronous CPU<->GPU flush!)
    bool overflowFree = true;
    bool anyInputNullable = (filterBitsOrNull != nullptr);
    for (U32 i = 0; i < count; ++i) {
        if (inputs[i].d_valid_bits != nullptr) anyInputNullable = true;
    }
    int regType[64];
    U64 regMaxU64[64];
    bool regNonZeroConst[64]{};
    std::fill_n(regType, 64, -1);
    std::fill_n(regMaxU64, 64, UINT64_MAX);
    for (U32 pc = 0; pc < prog->num_instructions; ++pc) {
        const auto &ins = prog->instructions[pc];
        const int op = ins.opcode;
        const int dt = ins.result_type;
        const bool isFp = (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64);
        const int s0t = (ins.src0_reg < 64u) ? regType[ins.src0_reg] : -1;
        const U64 s0Max = (ins.src0_reg < 64u) ? regMaxU64[ins.src0_reg] : UINT64_MAX;
        const U64 s1Max = (ins.src1_reg < 64u) ? regMaxU64[ins.src1_reg] : UINT64_MAX;
        const bool s1Nz = (ins.src1_reg < 64u) ? regNonZeroConst[ins.src1_reg] : false;
        const bool safeU64DivMod = (dt == TENZZA_DTYPE_U64 && s1Nz &&
                                    (op == TENZZA_EOP_MOD || op == TENZZA_EOP_DIVIDE || op == TENZZA_EOP_INT_DIV));
        const bool safeBoundedCast = (op == TENZZA_EOP_CAST && (ins.flags & 8u) == 0u &&
                                      s0t == TENZZA_DTYPE_U64 &&
                                      ((dt == TENZZA_DTYPE_U8 && s0Max <= 255ull) ||
                                       (dt == TENZZA_DTYPE_U16 && s0Max <= 65535ull) ||
                                       (dt == TENZZA_DTYPE_U32 && s0Max <= 4294967295ull)));
        if (ins.dst_reg < 64u) {
            regType[ins.dst_reg] = dt;
            regMaxU64[ins.dst_reg] = UINT64_MAX;
            regNonZeroConst[ins.dst_reg] = false;
            if (op == TENZZA_EOP_CONSTANT && !(ins.flags & 1u) && dt == TENZZA_DTYPE_U64) {
                const U64 cv = static_cast<U64>(ins.imm_i64);
                regMaxU64[ins.dst_reg] = cv;
                regNonZeroConst[ins.dst_reg] = (cv != 0ull);
            } else if (op == TENZZA_EOP_MOD && dt == TENZZA_DTYPE_U64 && s1Nz && s1Max > 0ull) {
                regMaxU64[ins.dst_reg] = s1Max - 1ull;
            }
        }
        const bool safeCast = safeBoundedCast || (op == TENZZA_EOP_CAST && (ins.flags & 8u) == 0u && s0t >= 0 &&
            (isFp || (s0t <= TENZZA_DTYPE_I32 && dt == TENZZA_DTYPE_I64) ||
             (s0t >= TENZZA_DTYPE_U8 && s0t <= TENZZA_DTYPE_U32 && (dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U64)) ||
             (s0t == TENZZA_DTYPE_BOOL && dt <= TENZZA_DTYPE_U64)));
        if (op == TENZZA_EOP_COLUMN || op == TENZZA_EOP_CONSTANT || op == TENZZA_EOP_REFERENCE ||
            (op >= TENZZA_EOP_EQUAL && op <= TENZZA_EOP_NOT) ||
            op == TENZZA_EOP_CASE_WHEN || op == TENZZA_EOP_COALESCE || op == TENZZA_EOP_NULLIF ||
            op == TENZZA_EOP_IS_NULL || op == TENZZA_EOP_IS_NOT_NULL ||
            op == TENZZA_EOP_IS_DISTINCT_FROM || op == TENZZA_EOP_IS_NOT_DISTINCT_FROM ||
            (op >= TENZZA_EOP_IS_TRUE && op <= TENZZA_EOP_IS_NOT_FALSE) ||
            op == TENZZA_EOP_GREATEST || op == TENZZA_EOP_LEAST ||
            (op >= TENZZA_EOP_FLOOR && op <= TENZZA_EOP_SIGN) ||
            (op >= TENZZA_EOP_BIT_AND && op <= TENZZA_EOP_BIT_NOT) ||
            (op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_EXTRACT_MINUTE) ||
            (op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_TIMESTAMP_TO_DATE) ||
            op == TENZZA_EOP_TRY_CAST || safeCast || safeU64DivMod ||
            (isFp && op == TENZZA_EOP_DIVIDE) ||
            ((isFp || (ins.flags & 2u) == 0u) && (op == TENZZA_EOP_ADD || op == TENZZA_EOP_SUBTRACT || op == TENZZA_EOP_MULTIPLY || op == TENZZA_EOP_NEG || op == TENZZA_EOP_ABS))) {
            continue;
        }
        overflowFree = false;
        break;
    }
    const bool isScaledAvgDiv = (rows && count == 1u && prog->num_instructions == 3u &&
                                 prog->instructions[0].opcode == TENZZA_EOP_COLUMN &&
                                 prog->instructions[1].opcode == TENZZA_EOP_CONSTANT &&
                                 prog->instructions[2].opcode == TENZZA_EOP_DIVIDE &&
                                 out->dtype == TENZZA_DTYPE_F64);
    const size_t grid = ((size_t(rows) + 255u) / 256u) * 256u;
    if (!dispatchPipeline(st, grid, 256u, false,
                          {cfgBuf.ptr, predicates, filterBitsOrNull, out->d_data,
                           out->d_valid_bits, flagsBuf.ptr})) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (overflowFree) {
        if (isScaledAvgDiv) {
            JitScratch average;
            average.ptr = m8::exchangeAverage(inputs[0].d_data, nullptr);
            if (average.ptr) {
                if (!m8::dispatchRW("agg_scaled_average", rows, {average.ptr, out->d_data},
                                    (1u << 1), &prog->instructions[1].imm_i64, sizeof(uint64_t))) {
                    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
            }
        }
        out->row_count = rows;
        out->has_nulls = (out->d_valid_bits != nullptr && anyInputNullable) ? 1u : 0u;
        return TENZZA_EXPR_OK;
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    if (*status & 1u) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    if (rows && count == 1u && prog->num_instructions == 3u &&
        prog->instructions[0].opcode == TENZZA_EOP_COLUMN &&
        prog->instructions[1].opcode == TENZZA_EOP_CONSTANT &&
        prog->instructions[2].opcode == TENZZA_EOP_DIVIDE && out->dtype == TENZZA_DTYPE_F64) {
        JitScratch average;
        average.ptr = m8::exchangeAverage(inputs[0].d_data, nullptr);
        if (average.ptr) {
            if (!m8::dispatchRW("agg_scaled_average", rows, {average.ptr, out->d_data},
                                (1u << 1), &prog->instructions[1].imm_i64, sizeof(uint64_t))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
        }
    }
    out->row_count = rows;
    out->has_nulls = (*status & 2u) != 0u;
    return TENZZA_EXPR_OK;
}

int jitEvalBitmask(const TenzzaExprProgramDesc *prog,
                   const TenzzaColumnView *inputs,
                   uint32_t count,
                   uint64_t rows,
                   const uint64_t *inFilterBitsOrNull,
                   const TenzzaJoinBloomFilterHandle *sipBloomOrNull,
                   uint32_t sipKeyColIdx,
                   uint64_t *dstBits,
                   uint64_t *popcountOutOrNull) {
    if (specializationsDisabled(prog) || !prog || !dstBits || count > 32u || !rows || rows > UINT32_MAX ||
        prog->output_dtype != TENZZA_DTYPE_BOOL) {
        return 1;
    }
    const bool hasSip = sipBloomOrNull && sipBloomOrNull->d_bloom_words && sipBloomOrNull->num_blocks > 0u;
    if (hasSip && (sipKeyColIdx >= count || !isJitIntOrBool(inputs[sipKeyColIdx].dtype))) return 1;

    ColSlot cols[32]{};
    int colTypes[32]{};
    std::vector<std::shared_ptr<void>> pins;
    for (U32 i = 0; i < count; ++i) {
        if (inputs[i].row_count != rows) return 1;
        if (!resolveNumericCol(inputs[i], cols[i], pins)) return 1;
        colTypes[i] = inputs[i].dtype;
    }
    bool needF64 = false, needI128 = false;
    if (!canJitProgram(*prog, colTypes, count, 0u, needF64, needI128)) return 1;

    const bool needPop = (popcountOutOrNull != nullptr);
    Hash128 sig;
    sig.mix(0x4249544D32ULL);
    sig.mix(inFilterBitsOrNull != nullptr);
    sig.mix(hasSip ? (1ULL + sipKeyColIdx) : 0ULL);
    sig.mix(needPop);
    hashProgramStructure(sig, *prog, colTypes, count, cols);
    hashFilterConstClasses(sig, *prog);
    const std::string key = "bmask_" + sig.hex();

    std::ostringstream src;
    src << softMathSource() << "\n" << kCommonJitHelpers << "\n";
    src << "struct BitmaskJitCfg {\n"
        << "  uint rows, bloomBlocks, sipKeyCol, hasSip;\n"
        << "  JitColSlot cols[32];\n"
        << "  long imm[64];\n"
        << "};\n"
        << "kernel void jit_bitmask(constant BitmaskJitCfg &cfg [[buffer(0)]],\n"
        << "                        device const ulong *inMask [[buffer(1)]],\n"
        << "                        device const uint *bloomWords [[buffer(2)]],\n"
        << "                        device uint *dstWords [[buffer(3)]],\n"
        << "                        device atomic_uint *popOut [[buffer(4)]],\n"
        << "                        uint row [[thread_position_in_grid]],\n"
        << "                        uint lane [[thread_index_in_simdgroup]],\n"
        << "                        uint simdId [[simdgroup_index_in_threadgroup]]) {\n"
        << "  threadgroup uint sPop[8];\n"
        << "  const uint rows = cfg.rows;\n"
        << "  const uint numPreds = 0u;\n"
        << "  device const uchar *preds = nullptr;\n"
        << "  bool keep = (row < rows) && (!inMask || jitBit(inMask, row));\n"
        << "  if (keep && cfg.hasSip) {\n"
        << "    keep = jitSipProbe(cfg.cols[cfg.sipKeyCol], row, bloomWords, cfg.bloomBlocks);\n"
        << "  }\n"
        << "  bool rowErr = false;\n"
        << "  if (keep) {\n";
    std::string valVar, validVar;
    emitProgramMslImpl(src, *prog, colTypes, "f_", "cfg.cols", "preds", "cfg.imm", 0u,
                       "row", "rowErr", true, valVar, validVar, cols);
    src << "    keep = " << validVar << " && (" << valVar << " != 0ul);\n"
        << "  }\n"
        << "  uint ballot = uint(simd_vote::vote_t(simd_ballot(keep)));\n";
    src << "  uint word32 = row >> 5u;\n"
        << "  uint numWords32 = ((rows + 63u) >> 6u) * 2u;\n";
    if (needPop) {
        src << "  if (lane == 0u && word32 < numWords32) {\n"
            << "    dstWords[word32] = ballot;\n"
            << "    sPop[simdId] = popcount(ballot);\n"
            << "  } else if (lane == 0u) {\n"
            << "    sPop[simdId] = 0u;\n"
            << "  }\n"
            << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            << "  if (simdId == 0u && lane == 0u) {\n"
            << "    uint total = sPop[0] + sPop[1] + sPop[2] + sPop[3] + sPop[4] + sPop[5] + sPop[6] + sPop[7];\n"
            << "    if (total) atomic_fetch_add_explicit(popOut, total, memory_order_relaxed);\n"
            << "  }\n"
            << "}\n";
    } else {
        src << "  (void)sPop; (void)simdId; (void)popOut;\n"
            << "  if (lane == 0u && word32 < numWords32) dstWords[word32] = ballot;\n"
            << "}\n";
    }

    id<MTLComputePipelineState> st = getOrCompileJitPipeline(key, src.str(), "jit_bitmask");
    if (!st) return 1;

    struct BitmaskJitCfg {
        U32 rows, bloomBlocks, sipKeyCol, hasSip;
        ColSlot cols[32];
        I64 imm[64];
    };
    JitScratch cfgBuf, popBuf;
    if (!cfgBuf.alloc(sizeof(BitmaskJitCfg)) || !popBuf.alloc(4)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    auto *cfg = static_cast<BitmaskJitCfg *>(cfgBuf.ptr);
    std::memset(cfg, 0, sizeof(BitmaskJitCfg));
    cfg->rows = U32(rows);
    cfg->bloomBlocks = hasSip ? U32(sipBloomOrNull->num_blocks) : 0u;
    cfg->sipKeyCol = hasSip ? sipKeyColIdx : 0u;
    cfg->hasSip = hasSip ? 1u : 0u;
    for (U32 i = 0; i < count; ++i) cfg->cols[i] = cols[i];
    for (U32 pc = 0; pc < prog->num_instructions; ++pc) cfg->imm[pc] = prog->instructions[pc].imm_i64;
    *static_cast<U32 *>(popBuf.ptr) = 0u;

    const U64 words64 = (rows + 63ull) / 64ull;
    if (words64) {
        if (!m8::fillZero(dstBits + (words64 - 1u), 8u)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const size_t grid = ((size_t(rows) + 255u) / 256u) * 256u;
    if (!dispatchPipeline(st, grid, 256u, false,
                          {cfgBuf.ptr, inFilterBitsOrNull,
                           hasSip ? sipBloomOrNull->d_bloom_words : nullptr,
                           dstBits, popBuf.ptr})) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (popcountOutOrNull) {
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        *popcountOutOrNull = *static_cast<U32 *>(popBuf.ptr);
    }
    return TENZZA_EXPR_OK;
}

int jitEvalFusedAggUngrouped(const TenzzaTableDesc &table,
                             const TenzzaAggPlanDesc &plan,
                             const TenzzaAggFusedExprInput *fusion,
                             const TenzzaJoinBloomFilterHandle *sipBloomOrNull,
                             uint32_t sipKeyColIdx,
                             TenzzaAggResultDesc &out) {
    if (aggSpecializationsDisabled(plan, fusion) || plan.num_keys || plan.has_limit || !plan.num_aggs ||
        plan.num_aggs > 8u || table.row_count < 1024ull || table.row_count > UINT32_MAX ||
        !out.out_agg_cols || !out.capacity_groups) {
        return 1;
    }
    const bool hasSip = sipBloomOrNull && sipBloomOrNull->d_bloom_words && sipBloomOrNull->num_blocks > 0u;
    if (hasSip && (sipKeyColIdx >= table.num_cols || !isJitIntOrBool(table.cols[sipKeyColIdx].dtype))) {
        return 1;
    }

    ColSlot cols[32]{};
    int colTypes[32]{};
    U32 numCols = 0u;
    std::vector<std::shared_ptr<void>> pins;
    auto addCol = [&](const TenzzaColumnView &orig, U32 &mappedIdx) -> bool {
        ColSlot sl{};
        if (!resolveNumericCol(orig, sl, pins)) return false;
        for (U32 i = 0; i < numCols; ++i) {
            if (cols[i].data == sl.data && cols[i].valid == sl.valid && cols[i].dtype == sl.dtype && cols[i].compFlags == sl.compFlags && cols[i].compBw == sl.compBw && cols[i].compBase == sl.compBase) {
                mappedIdx = i;
                return true;
            }
        }
        if (numCols >= 32u) return false;
        mappedIdx = numCols;
        cols[numCols] = sl;
        colTypes[numCols] = orig.dtype;
        ++numCols;
        return true;
    };

    U32 mappedSipCol = 0u;
    if (hasSip && !addCol(table.cols[sipKeyColIdx], mappedSipCol)) return 1;

    auto remapProg = [&](const TenzzaExprProgramDesc &src, const TenzzaColumnView *srcCols, U32 nSrc,
                         TenzzaExprProgramDesc &dst) -> bool {
        dst = src;
        if (!srcCols) {
            srcCols = table.cols;
            nSrc = table.num_cols;
        }
        for (U32 pc = 0; pc < dst.num_instructions; ++pc) {
            if (dst.instructions[pc].opcode == TENZZA_EOP_COLUMN) {
                const U32 ci = dst.instructions[pc].src0_reg;
                if (ci >= nSrc) return false;
                U32 mapped = 0u;
                if (!addCol(srcCols[ci], mapped)) return false;
                dst.instructions[pc].src0_reg = static_cast<uint8_t>(mapped);
            }
        }
        return true;
    };

    bool hasFilter = false;
    TenzzaExprProgramDesc filtProg{};
    if (fusion && fusion->filter_prog_or_null) {
        if (fusion->filter_prog_or_null->output_dtype != TENZZA_DTYPE_BOOL) return 1;
        if (!remapProg(*fusion->filter_prog_or_null, fusion->filter_cols_or_null,
                       fusion->num_filter_cols, filtProg)) return 1;
        hasFilter = true;
    }

    TenzzaExprProgramDesc aggProgs[8]{};
    bool aggHasProg[8]{};
    U32 aggColIdx[8]{};
    int aggInputType[8]{};
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const auto &sp = plan.aggs[a];
        if (sp.has_filter_mask || sp.val_transform != 0u || sp.collation_is_non_binary) return 1;
        const int op = sp.agg_op;
        if (op != TENZZA_AGG_OP_COUNT_STAR && op != TENZZA_AGG_OP_COUNT &&
            op != TENZZA_AGG_OP_SUM_I128 && op != TENZZA_AGG_OP_SUM_F64 && op != TENZZA_AGG_OP_SUM_CHECKED_I128 &&
            op != TENZZA_AGG_OP_AVG && op != TENZZA_AGG_OP_AVG_CHECKED_I128 &&
            op != TENZZA_AGG_OP_MIN && op != TENZZA_AGG_OP_MAX) {
            return 1;
        }
        const int outDt = out.out_agg_cols[a].dtype;
        if (out.out_agg_cols[a].storage_kind != TENZZA_STORAGE_FLAT || !out.out_agg_cols[a].d_data) return 1;
        if (outDt == TENZZA_DTYPE_VARCHAR) return 1;

        const TenzzaExprProgramDesc *ap =
            (fusion && fusion->agg_progs_or_null) ? fusion->agg_progs_or_null[a] : nullptr;
        if (ap) {
            const TenzzaColumnView *ac =
                (fusion->agg_prog_cols_or_null) ? fusion->agg_prog_cols_or_null[a] : nullptr;
            const U32 nac = (fusion->agg_prog_num_cols_or_null) ? fusion->agg_prog_num_cols_or_null[a] : 0u;
            if (!remapProg(*ap, ac, nac, aggProgs[a])) return 1;
            aggHasProg[a] = true;
            aggInputType[a] = aggProgs[a].output_dtype;
        } else if (op != TENZZA_AGG_OP_COUNT_STAR) {
            if (sp.has_expr_input || sp.value_col_idx >= table.num_cols) return 1;
            if (!addCol(table.cols[sp.value_col_idx], aggColIdx[a])) return 1;
            aggInputType[a] = table.cols[sp.value_col_idx].dtype;
        } else {
            aggInputType[a] = TENZZA_DTYPE_I64;
        }
        if ((op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) &&
            (aggInputType[a] == TENZZA_DTYPE_F32 || aggInputType[a] == TENZZA_DTYPE_F64)) {
            return 1;
        }
    }

    bool needF64 = false, needI128 = true;
    U32 totalImms = 0u;
    U32 filtImmBase = 0u;
    if (hasFilter) {
        if (!canJitProgram(filtProg, colTypes, numCols, 0u, needF64, needI128)) return 1;
        totalImms += filtProg.num_instructions;
    }
    U32 aggImmBase[8]{};
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        aggImmBase[a] = totalImms;
        if (aggHasProg[a]) {
            if (!canJitProgram(aggProgs[a], colTypes, numCols, 0u, needF64, needI128)) return 1;
            totalImms += aggProgs[a].num_instructions;
        }
    }
    if (totalImms > 128u) return 1;

    Hash128 sig;
    for (U32 c = 0; c < numCols; ++c) sig.mix(colSlotCompMode(cols[c]));
    sig.mix(0x4147475532ULL);
    sig.mix(plan.d_global_filter_bitmask_or_null != nullptr);
    sig.mix(hasSip ? (1ULL + mappedSipCol) : 0ULL);
    sig.mix(hasFilter);
    sig.mix(plan.num_aggs);
    if (hasFilter) {
        hashProgramStructure(sig, filtProg, colTypes, numCols, cols);
        hashFilterConstClasses(sig, filtProg);
    }
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        sig.mix(static_cast<U64>(plan.aggs[a].agg_op));
        sig.mix(aggHasProg[a]);
        sig.mix(aggColIdx[a]);
        sig.mix(static_cast<U64>(aggInputType[a]));
        sig.mix(static_cast<U64>(out.out_agg_cols[a].dtype));
        if (aggHasProg[a]) hashProgramStructure(sig, aggProgs[a], colTypes, numCols, cols);
    }
    const std::string key = "aggu_" + sig.hex();

    std::ostringstream src;
    src << softMathSource() << "\n" << kCommonJitHelpers << "\n";
    src << "struct AggUState { ulong lo; long hi; ulong cnt; ulong aux; };\n"
        << "struct AggUJitCfg {\n"
        << "  uint rows, numBlocks, bloomBlocks, sipKeyCol, hasSip, hasGlobalMask;\n"
        << "  JitColSlot cols[32];\n"
        << "  long imm[128];\n"
        << "};\n"
        << "inline void aggUAddI128(thread ulong &lo, thread long &hi, long v) {\n"
        << "  ulong uv = ulong(v); ulong nlo = lo + uv;\n"
        << "  hi += (v < 0l ? -1l : 0l) + (nlo < lo ? 1l : 0l); lo = nlo;\n"
        << "}\n"
        << "inline void aggUAddU128(thread ulong &lo, thread long &hi, ulong uv) {\n"
        << "  ulong nlo = lo + uv; hi += (nlo < lo ? 1l : 0l); lo = nlo;\n"
        << "}\n"
        << "inline void aggUCombineI128(thread ulong &lo, thread long &hi, ulong olo, long ohi) {\n"
        << "  ulong nlo = lo + olo; hi += ohi + (nlo < lo ? 1l : 0l); lo = nlo;\n"
        << "}\n"
        << "kernel void jit_agg_u(constant AggUJitCfg &cfg [[buffer(0)]],\n"
        << "                      device const ulong *globalMask [[buffer(1)]],\n"
        << "                      device const uint *bloomWords [[buffer(2)]],\n"
        << "                      device AggUState *partials [[buffer(3)]],\n"
        << "                      device atomic_uint *errFlags [[buffer(4)]],\n"
        << "                      uint bid [[threadgroup_position_in_grid]],\n"
        << "                      uint tid [[thread_index_in_threadgroup]],\n"
        << "                      uint lane [[thread_index_in_simdgroup]],\n"
        << "                      uint simdId [[simdgroup_index_in_threadgroup]]) {\n"
        << "  threadgroup AggUState sBuf[8 * " << plan.num_aggs << "];\n"
        << "  const uint numPreds = 0u;\n"
        << "  device const uchar *preds = nullptr;\n"
        << "  const uint rows = cfg.rows;\n"
        << "  const uint stride = cfg.numBlocks * 256u;\n"
        << "  bool anyErr = false;\n";

    auto isNarrowInt = [](int dt) {
        return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
               dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 ||
               dt == TENZZA_DTYPE_BOOL;
    };
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        src << "  ulong alo" << a << " = 0ul; long ahi" << a << " = 0l; uint acnt" << a << " = 0u;\n";
    }

    src << "  for (uint row = bid * 256u + tid; row < rows; row += stride) {\n"
        << "    if (cfg.hasGlobalMask && !jitBit(globalMask, row)) continue;\n"
        << "    if (cfg.hasSip && !jitSipProbe(cfg.cols[cfg.sipKeyCol], row, bloomWords, cfg.bloomBlocks)) continue;\n";

    if (hasFilter) {
        std::string fVal, fValid;
        emitProgramMslImpl(src, filtProg, colTypes, "f_", "cfg.cols", "preds", "cfg.imm", filtImmBase,
                           "row", "anyErr", true, fVal, fValid, cols);
        src << "    if (!" << fValid << " || " << fVal << " == 0ul) continue;\n";
    }

    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const int op = plan.aggs[a].agg_op;
        const int inDt = aggInputType[a];
        if (op == TENZZA_AGG_OP_COUNT_STAR) {
            src << "    acnt" << a << " += 1u;\n";
            continue;
        }
        std::string valV, validV;
        src << "    {\n";
        if (aggHasProg[a]) {
            emitProgramMsl(src, aggProgs[a], colTypes, "a" + std::to_string(a) + "_",
                           "cfg.cols", "preds", "cfg.imm", aggImmBase[a], "row", "anyErr", valV, validV, cols);
        } else {
            valV = "av";
            validV = "avk";
            emitTypedColLoad(src, "cfg.cols", aggColIdx[a], aggInputType[a], "row", "av", "avk", true, colSlotCompMode(cols[aggColIdx[a]]));
        }
        src << "      if (" << validV << ") {\n";
        if (op == TENZZA_AGG_OP_COUNT) {
            src << "        acnt" << a << " += 1u;\n";
        } else if (op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                   op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            src << "        acnt" << a << " += 1u;\n";
            if (inDt == TENZZA_DTYPE_F64) {
                src << "        alo" << a << " = f64_add(SoftF64{alo" << a << "}, SoftF64{" << valV << "}).bits;\n";
            } else if (inDt == TENZZA_DTYPE_F32) {
                src << "        alo" << a << " = f64_add(SoftF64{alo" << a << "}, f64_from_f32(as_type<float>(uint(" << valV << ")))).bits;\n";
            } else if (isNarrowInt(inDt)) {
                src << "        alo" << a << " += " << valV << ";\n";
            } else if (inDt == TENZZA_DTYPE_U64) {
                src << "        aggUAddU128(alo" << a << ", ahi" << a << ", " << valV << ");\n";
            } else {
                src << "        aggUAddI128(alo" << a << ", ahi" << a << ", long(" << valV << "));\n";
            }
        } else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
            const bool isMin = (op == TENZZA_AGG_OP_MIN);
            src << "        if (acnt" << a << " == 0u) { alo" << a << " = " << valV << "; acnt" << a << " = 1u; } else {\n";
            if (inDt == TENZZA_DTYPE_F64) {
                src << "          if (f64_cmp_total_order(SoftF64{" << valV << "}, SoftF64{alo" << a << "}) "
                    << (isMin ? "< 0" : "> 0") << ") alo" << a << " = " << valV << ";\n";
            } else if (inDt == TENZZA_DTYPE_F32) {
                src << "          float _nv = as_type<float>(uint(" << valV << ")), _cv = as_type<float>(uint(alo" << a << "));\n"
                    << "          if (_nv " << (isMin ? "<" : ">") << " _cv) alo" << a << " = " << valV << ";\n";
            } else if (inDt == TENZZA_DTYPE_U64) {
                src << "          if (" << valV << (isMin ? " < " : " > ") << "alo" << a << ") alo" << a << " = " << valV << ";\n";
            } else {
                src << "          if (long(" << valV << ")" << (isMin ? " < " : " > ") << "long(alo" << a << ")) alo" << a << " = " << valV << ";\n";
            }
            src << "        }\n";
        }
        src << "      }\n    }\n";
    }
    src << "  }\n"
        << "  if (simd_any(anyErr) && lane == 0u) atomic_fetch_or_explicit(errFlags, 1u, memory_order_relaxed);\n";
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const int op = plan.aggs[a].agg_op;
        const int inDt = aggInputType[a];
        const bool isSumAvg = (op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                               op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128);
        src << "  ulong acnt64_" << a << " = ulong(acnt" << a << ");\n";
        if (isSumAvg && isNarrowInt(inDt) && isSignedType(inDt)) {
            src << "  ahi" << a << " = (long(alo" << a << ") < 0l) ? -1l : 0l;\n";
        }
    }

    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const int op = plan.aggs[a].agg_op;
        const int inDt = aggInputType[a];
        const bool isMinMax = (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX);
        const bool isSumAvg = (op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                               op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128);
        src << "  for (ushort d = 16u; d > 0u; d >>= 1u) {\n"
            << "    ulong olo = jitSimdShuffleDownU64(alo" << a << ", d);\n"
            << "    long ohi = long(jitSimdShuffleDownU64(ulong(ahi" << a << "), d));\n"
            << "    ulong ocnt = jitSimdShuffleDownU64(acnt64_" << a << ", d);\n";
        if (isMinMax) {
            const bool isMin = (op == TENZZA_AGG_OP_MIN);
            src << "    if (ocnt != 0ul) {\n"
                << "      if (acnt64_" << a << " == 0ul) { alo" << a << " = olo; acnt64_" << a << " = 1ul; } else {\n";
            if (inDt == TENZZA_DTYPE_F64) {
                src << "        if (f64_cmp_total_order(SoftF64{olo}, SoftF64{alo" << a << "}) " << (isMin ? "< 0" : "> 0") << ") alo" << a << " = olo;\n";
            } else if (inDt == TENZZA_DTYPE_F32) {
                src << "        if (as_type<float>(uint(olo)) " << (isMin ? "<" : ">") << " as_type<float>(uint(alo" << a << "))) alo" << a << " = olo;\n";
            } else if (inDt == TENZZA_DTYPE_U64) {
                src << "        if (olo " << (isMin ? "<" : ">") << " alo" << a << ") alo" << a << " = olo;\n";
            } else {
                src << "        if (long(olo) " << (isMin ? "<" : ">") << " long(alo" << a << ")) alo" << a << " = olo;\n";
            }
            src << "      }\n    }\n";
        } else if (isSumAvg && isFloatType(inDt)) {
            src << "    alo" << a << " = f64_add(SoftF64{alo" << a << "}, SoftF64{olo}).bits; acnt64_" << a << " += ocnt;\n";
        } else if (isSumAvg) {
            src << "    aggUCombineI128(alo" << a << ", ahi" << a << ", olo, ohi); acnt64_" << a << " += ocnt;\n";
        } else {
            src << "    acnt64_" << a << " += ocnt;\n";
        }
        src << "  }\n"
            << "  if (lane == 0u) sBuf[simdId * " << plan.num_aggs << "u + " << a << "u] = {alo" << a << ", ahi" << a << ", acnt64_" << a << ", 0ul};\n";
    }

    src << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "  if (tid < " << plan.num_aggs << "u) {\n"
        << "    AggUState acc = sBuf[tid];\n"
        << "    for (uint s = 1u; s < 8u; ++s) {\n"
        << "      AggUState rhs = sBuf[s * " << plan.num_aggs << "u + tid];\n"
        << "      switch (tid) {\n";
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const int op = plan.aggs[a].agg_op;
        const int inDt = aggInputType[a];
        src << "        case " << a << "u: {\n";
        if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
            const bool isMin = (op == TENZZA_AGG_OP_MIN);
            src << "          if (rhs.cnt != 0ul) {\n"
                << "            if (acc.cnt == 0ul) { acc.lo = rhs.lo; acc.cnt = 1ul; } else {\n";
            if (inDt == TENZZA_DTYPE_F64) {
                src << "              if (f64_cmp_total_order(SoftF64{rhs.lo}, SoftF64{acc.lo}) " << (isMin ? "< 0" : "> 0") << ") acc.lo = rhs.lo;\n";
            } else if (inDt == TENZZA_DTYPE_F32) {
                src << "              if (as_type<float>(uint(rhs.lo)) " << (isMin ? "<" : ">") << " as_type<float>(uint(acc.lo))) acc.lo = rhs.lo;\n";
            } else if (inDt == TENZZA_DTYPE_U64) {
                src << "              if (rhs.lo " << (isMin ? "<" : ">") << " acc.lo) acc.lo = rhs.lo;\n";
            } else {
                src << "              if (long(rhs.lo) " << (isMin ? "<" : ">") << " long(acc.lo)) acc.lo = rhs.lo;\n";
            }
            src << "            }\n          } break;\n";
        } else if ((op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                    op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128) && isFloatType(inDt)) {
            src << "          acc.lo = f64_add(SoftF64{acc.lo}, SoftF64{rhs.lo}).bits; acc.cnt += rhs.cnt; break;\n";
        } else if (op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                   op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            src << "          aggUCombineI128(acc.lo, acc.hi, rhs.lo, rhs.hi); acc.cnt += rhs.cnt; break;\n";
        } else {
            src << "          acc.cnt += rhs.cnt; break;\n";
        }
        src << "        }\n";
    }
    src << "      }\n    }\n"
        << "    partials[bid * " << plan.num_aggs << "u + tid] = acc;\n"
        << "  }\n}\n";

    id<MTLComputePipelineState> st = getOrCompileJitPipeline(key, src.str(), "jit_agg_u");
    if (!st) return 1;

    struct AggUState { U64 lo; I64 hi; U64 cnt; U64 aux; };
    struct AggUJitCfg {
        U32 rows, numBlocks, bloomBlocks, sipKeyCol, hasSip, hasGlobalMask;
        ColSlot cols[32];
        I64 imm[128];
    };
    const U32 numBlocks = std::min<U32>(512u, std::max<U32>(1u, U32((table.row_count + 4095ull) / 4096ull)));
    JitScratch cfgBuf, partBuf, errBuf;
    const size_t partBytes = size_t(numBlocks) * plan.num_aggs * sizeof(AggUState);
    if (!cfgBuf.alloc(sizeof(AggUJitCfg)) || !partBuf.alloc(partBytes) || !errBuf.alloc(4)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    auto *cfg = static_cast<AggUJitCfg *>(cfgBuf.ptr);
    std::memset(cfg, 0, sizeof(AggUJitCfg));
    cfg->rows = U32(table.row_count);
    cfg->numBlocks = numBlocks;
    cfg->bloomBlocks = hasSip ? U32(sipBloomOrNull->num_blocks) : 0u;
    cfg->sipKeyCol = mappedSipCol;
    cfg->hasSip = hasSip ? 1u : 0u;
    cfg->hasGlobalMask = plan.d_global_filter_bitmask_or_null != nullptr ? 1u : 0u;
    for (U32 c = 0; c < numCols; ++c) cfg->cols[c] = cols[c];
    if (hasFilter) {
        for (U32 pc = 0; pc < filtProg.num_instructions; ++pc) {
            cfg->imm[filtImmBase + pc] = filtProg.instructions[pc].imm_i64;
        }
    }
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        if (aggHasProg[a]) {
            for (U32 pc = 0; pc < aggProgs[a].num_instructions; ++pc) {
                cfg->imm[aggImmBase[a] + pc] = aggProgs[a].instructions[pc].imm_i64;
            }
        }
    }
    *static_cast<U32 *>(errBuf.ptr) = 0u;

    if (!dispatchPipeline(st, numBlocks, 256u, true,
                          {cfgBuf.ptr, plan.d_global_filter_bitmask_or_null,
                           hasSip ? sipBloomOrNull->d_bloom_words : nullptr,
                           partBuf.ptr, errBuf.ptr})) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    if (*static_cast<U32 *>(errBuf.ptr) & 1u) return TENZZA_AGG_ERR_OVERFLOW;

    const auto *parts = static_cast<const AggUState *>(partBuf.ptr);
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const int op = plan.aggs[a].agg_op;
        const int inDt = aggInputType[a];
        auto &dst = out.out_agg_cols[a];
        __int128 sumI128 = 0;
        double sumF64 = 0.0;
        U64 cnt = 0ull;
        U64 mmBits = 0ull;

        for (U32 b = 0; b < numBlocks; ++b) {
            const auto &ps = parts[b * plan.num_aggs + a];
            if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
                if (!ps.cnt) continue;
                if (!cnt) {
                    mmBits = ps.lo;
                    cnt = 1ull;
                } else {
                    const bool isMin = (op == TENZZA_AGG_OP_MIN);
                    if (inDt == TENZZA_DTYPE_F64) {
                        double nv = 0.0, cv = 0.0;
                        std::memcpy(&nv, &ps.lo, 8);
                        std::memcpy(&cv, &mmBits, 8);
                        if (isMin ? (nv < cv) : (nv > cv)) mmBits = ps.lo;
                    } else if (inDt == TENZZA_DTYPE_F32) {
                        float nv = 0.0f, cv = 0.0f;
                        U32 nb = U32(ps.lo), cb = U32(mmBits);
                        std::memcpy(&nv, &nb, 4);
                        std::memcpy(&cv, &cb, 4);
                        if (isMin ? (nv < cv) : (nv > cv)) mmBits = ps.lo;
                    } else if (inDt == TENZZA_DTYPE_U64) {
                        if (isMin ? (ps.lo < mmBits) : (ps.lo > mmBits)) mmBits = ps.lo;
                    } else {
                        if (isMin ? (I64(ps.lo) < I64(mmBits)) : (I64(ps.lo) > I64(mmBits))) mmBits = ps.lo;
                    }
                }
            } else if ((op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                        op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128) && isFloatType(inDt)) {
                double pv = 0.0;
                std::memcpy(&pv, &ps.lo, 8);
                sumF64 += pv;
                cnt += ps.cnt;
            } else if (op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                       op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
                __int128 pv = (static_cast<__int128>(ps.hi) << 64) | static_cast<unsigned __int128>(ps.lo);
                sumI128 += pv;
                cnt += ps.cnt;
            } else {
                cnt += ps.cnt;
            }
        }

        bool valid = true;
        if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
            std::memcpy(dst.d_data, &cnt, kTypeWidths[dst.dtype]);
        } else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
            valid = (cnt != 0ull);
            std::memset(dst.d_data, 0, kTypeWidths[dst.dtype]);
            if (valid) std::memcpy(dst.d_data, &mmBits, kTypeWidths[dst.dtype]);
        } else if (op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_SUM_CHECKED_I128) {
            valid = (cnt != 0ull);
            if (!valid) {
                std::memset(dst.d_data, 0, kTypeWidths[dst.dtype]);
            } else if (dst.dtype == TENZZA_DTYPE_I128) {
                if (isFloatType(inDt)) {
                    __int128 v = static_cast<__int128>(sumF64);
                    std::memcpy(dst.d_data, &v, 16);
                } else {
                    std::memcpy(dst.d_data, &sumI128, 16);
                }
            } else if (dst.dtype == TENZZA_DTYPE_F64) {
                double v = isFloatType(inDt) ? sumF64 : static_cast<double>(sumI128);
                std::memcpy(dst.d_data, &v, 8);
            } else if (dst.dtype == TENZZA_DTYPE_F32) {
                float v = isFloatType(inDt) ? float(sumF64) : float(sumI128);
                std::memcpy(dst.d_data, &v, 4);
            } else {
                I64 v = static_cast<I64>(sumI128);
                std::memcpy(dst.d_data, &v, kTypeWidths[dst.dtype]);
            }
        } else if (op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            valid = (cnt != 0ull);
            if (!valid) {
                std::memset(dst.d_data, 0, kTypeWidths[dst.dtype]);
            } else {
                double avg = (isFloatType(inDt) ? sumF64 : static_cast<double>(sumI128)) / double(cnt);
                if (dst.dtype == TENZZA_DTYPE_F64) {
                    std::memcpy(dst.d_data, &avg, 8);
                    if (!isFloatType(inDt)) {
                        const I64 s64 = static_cast<I64>(sumI128);
                        if (static_cast<__int128>(s64) == sumI128) {
                            void *avgPtr = nullptr;
                            if (!tenzza_device_alloc(16, &avgPtr, 0) && avgPtr) {
                                auto *st16 = static_cast<U64 *>(avgPtr);
                                double dsum = static_cast<double>(sumI128);
                                std::memcpy(&st16[0], &dsum, 8);
                                st16[1] = cnt;
                                void *old = m8::exchangeAverage(dst.d_data, avgPtr);
                                if (old) tenzza_device_free(old, 0);
                            }
                        }
                    }
                } else if (dst.dtype == TENZZA_DTYPE_F32) {
                    float favg = float(avg);
                    std::memcpy(dst.d_data, &favg, 4);
                } else {
                    I64 iavg = static_cast<I64>(avg);
                    std::memcpy(dst.d_data, &iavg, kTypeWidths[dst.dtype]);
                }
            }
        }
        if (dst.d_valid_bits) dst.d_valid_bits[0] = valid ? 1ull : 0ull;
        dst.row_count = 1ull;
        dst.has_nulls = valid ? 0u : 1u;
    }

    out.out_num_groups = 1ull;
    out.executed_variant = TENZZA_AGG_VARIANT_A0_TREE_RLE;
    out.peak_scratch_bytes = sizeof(AggUJitCfg) + partBytes + 4u;
    out.spill_triggered = 0u;
    out.partitions_processed = 1u;
    return TENZZA_AGG_OK;
}

} // namespace m8

using namespace m8::jit;

// ============================================================================
// Exported C ABI: Metal 4 Runtime JIT Expression Functions
// ============================================================================

extern "C" int32_t tenzza_expr_jit_compute_signature(const TenzzaExprProgramDesc *program,
                                                     const TenzzaColumnView *inputs,
                                                     uint32_t num_inputs,
                                                     int32_t out_dtype,
                                                     uint64_t *sig_lo_out,
                                                     uint64_t *sig_hi_out) {
    if (!program || !sig_lo_out || !sig_hi_out || (num_inputs && !inputs) || num_inputs > 256u) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    int colTypes[256]{};
    Hash128 h;
    h.mix(0x4D544C344A4954ULL);
    h.mix(static_cast<U64>(out_dtype));
    for (U32 i = 0; i < num_inputs; ++i) {
        colTypes[i] = inputs[i].dtype;
        h.mix(static_cast<U64>(inputs[i].has_nulls != 0u ? 1u : 0u) |
              (static_cast<U64>(inputs[i].storage_kind) << 1u));
    }
    hashProgramStructure(h, *program, colTypes, num_inputs, nullptr);
    *sig_lo_out = h.lo;
    *sig_hi_out = h.hi;
    return TENZZA_EXPR_OK;
}

extern "C" int32_t tenzza_expr_jit_eval(const TenzzaExprProgramDesc *program,
                                        const TenzzaColumnView *inputs,
                                        uint32_t num_inputs,
                                        const uint8_t *d_string_preds_or_null,
                                        uint32_t num_string_preds,
                                        uint8_t blocking,
                                        TenzzaColumnView *dst_out,
                                        int32_t device_id) {
    if (device_id || !program || !dst_out || (num_inputs && !inputs)) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (m8::specializationsDisabled(program)) return TENZZA_EXPR_JIT_UNAVAILABLE;
    if (num_inputs > 32u || !isJitNumericType(dst_out->dtype) ||
        dst_out->storage_kind != TENZZA_STORAGE_FLAT || program->output_dtype != dst_out->dtype) {
        return TENZZA_EXPR_JIT_UNAVAILABLE;
    }
    const U64 rows = num_inputs ? inputs[0].row_count : dst_out->row_count;
    if (!rows || rows > UINT32_MAX) return TENZZA_EXPR_JIT_UNAVAILABLE;
    if (!dst_out->d_data && !(dst_out->dtype == TENZZA_DTYPE_BOOL && dst_out->d_valid_bits)) {
        return TENZZA_EXPR_JIT_UNAVAILABLE;
    }
    int colTypes[32]{};
    for (U32 i = 0; i < num_inputs; ++i) {
        if (inputs[i].row_count != rows || !isJitNumericType(inputs[i].dtype)) {
            return TENZZA_EXPR_JIT_UNAVAILABLE;
        }
        colTypes[i] = inputs[i].dtype;
    }
    bool needF64 = false, needI128 = false;
    if (!canJitProgram(*program, colTypes, num_inputs, num_string_preds, needF64, needI128)) {
        return TENZZA_EXPR_JIT_UNAVAILABLE;
    }
    if (!blocking) {
        std::array<ColSlot, 32> colsCopy{};
        std::vector<std::shared_ptr<void>> tmpPins;
        for (U32 i = 0; i < num_inputs; ++i) {
            if (!resolveNumericCol(inputs[i], colsCopy[i], tmpPins)) {
                return TENZZA_EXPR_JIT_UNAVAILABLE;
            }
        }
        Hash128 sig;
        sig.mix(0x4558505231ULL);
        sig.mix(false);
        sig.mix(dst_out->d_valid_bits != nullptr);
        hashProgramStructure(sig, *program, colTypes, num_inputs, colsCopy.data());
        const std::string key = "expr_" + sig.hex();
        if (!m8::findCompiledKernel(key)) {
            auto &s = jitStats();
            bool shouldSpawn = false;
            {
                std::lock_guard lk(s.pendingMu);
                if (s.pendingKeys.find(key) == s.pendingKeys.end()) {
                    s.pendingKeys.insert(key);
                    shouldSpawn = true;
                }
            }
            if (shouldSpawn) {
                s.misses.fetch_add(1, std::memory_order_relaxed);
                s.asyncEnqueued.fetch_add(1, std::memory_order_relaxed);
                TenzzaExprProgramDesc progCopy = *program;
                std::vector<int> ctCopy(colTypes, colTypes + num_inputs);
                std::thread([key, progCopy, ctCopy, colsCopy]() {
                    std::ostringstream msl;
                    msl << m8::softMathSource() << "\n" << commonJitHelpersSource() << "\n"
                        << "struct ExprJitCfg {\n"
                        << "  uint rows, numPreds, outDtype, hasValidOut;\n"
                        << "  JitColSlot cols[32];\n"
                        << "  long imm[64];\n"
                        << "};\n"
                        << "kernel void jit_expr(constant ExprJitCfg &cfg [[buffer(0)]],\n"
                        << "                     device const uchar *preds [[buffer(1)]],\n"
                        << "                     device const ulong *inMask [[buffer(2)]],\n"
                        << "                     device uchar *outData [[buffer(3)]],\n"
                        << "                     device uint *outValid [[buffer(4)]],\n"
                        << "                     device atomic_uint *flags [[buffer(5)]],\n"
                        << "                     uint row [[thread_position_in_grid]],\n"
                        << "                     uint lane [[thread_index_in_simdgroup]]) {\n"
                        << "  const uint rows = cfg.rows;\n"
                        << "  const uint numPreds = cfg.numPreds;\n"
                        << "  bool active = (row < rows) && (!inMask || jitBit(inMask, row));\n"
                        << "  bool rowErr = false;\n"
                        << "  bool outV = false;\n"
                        << "  ulong outVal = 0ul;\n"
                        << "  if (active) {\n";
                    std::string valVar, validVar;
                    emitProgramMsl(msl, progCopy, ctCopy.data(), "e_", "cfg.cols", "preds", "cfg.imm", 0u,
                                   "row", "rowErr", valVar, validVar, colsCopy.data());
                    msl << "    outVal = " << valVar << "; outV = " << validVar << ";\n"
                        << "    jitStoreCol(outData, cfg.outDtype, row, outV ? outVal : 0ul);\n"
                        << "  } else if (row < rows) {\n"
                        << "    jitStoreCol(outData, cfg.outDtype, row, 0ul);\n"
                        << "  }\n"
                        << "  uint ballot = uint(simd_vote::vote_t(simd_ballot(row < rows && outV)));\n"
                        << "  uint word32 = row >> 5u;\n"
                        << "  uint numWords32 = ((rows + 63u) >> 6u) * 2u;\n"
                        << "  if (cfg.hasValidOut && lane == 0u && word32 < numWords32) {\n"
                        << "    outValid[word32] = ballot;\n"
                        << "  }\n"
                        << "  bool anyErr = simd_any(rowErr);\n"
                        << "  bool anyNull = simd_any(row < rows && !outV);\n"
                        << "  if (lane == 0u) {\n"
                        << "    uint fl = (anyErr ? 1u : 0u) | (anyNull ? 2u : 0u);\n"
                        << "    if (fl) atomic_fetch_or_explicit(flags, fl, memory_order_relaxed);\n"
                        << "  }\n"
                        << "}\n";
                    auto t0 = std::chrono::steady_clock::now();
                    bool hit = false;
                    id<MTLComputePipelineState> st = m8::compileKernel(key, msl.str().c_str(), "jit_expr", &hit);
                    auto &stCounters = jitStats();
                    if (!hit) {
                        const auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - t0).count();
                        stCounters.totalUs.fetch_add(static_cast<U64>(std::max<int64_t>(0, dt)),
                                                     std::memory_order_relaxed);
                        if (st) stCounters.compiled.fetch_add(1, std::memory_order_relaxed);
                        else stCounters.failed.fetch_add(1, std::memory_order_relaxed);
                    }
                    std::lock_guard lk(stCounters.pendingMu);
                    stCounters.pendingKeys.erase(key);
                }).detach();
            }
            return TENZZA_EXPR_JIT_MISS_ENQUEUED;
        }
    }
    int rc = m8::jitEvalExpr(program, inputs, num_inputs, d_string_preds_or_null,
                             num_string_preds, nullptr, dst_out);
    if (rc == 0) return TENZZA_EXPR_JIT_HIT_EXECUTED;
    if (rc < 0) return rc;
    return TENZZA_EXPR_JIT_UNAVAILABLE;
}

extern "C" int32_t tenzza_expr_jit_stats(TenzzaExprJitStats *stats_out) {
    if (!stats_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    std::memset(stats_out, 0, sizeof(*stats_out));
    auto &s = jitStats();
    stats_out->cache_hits = s.hits.load(std::memory_order_relaxed);
    stats_out->cache_misses = s.misses.load(std::memory_order_relaxed);
    stats_out->async_enqueued = s.asyncEnqueued.load(std::memory_order_relaxed);
    stats_out->compile_succeeded = s.compiled.load(std::memory_order_relaxed);
    stats_out->compile_failed = s.failed.load(std::memory_order_relaxed);
    stats_out->resident_modules = static_cast<uint32_t>(m8::compiledKernelCount());
    stats_out->rtc_available = (!m8::specializationsDisabled() && m8::device() != nil) ? 1u : 0u;
    stats_out->total_compile_us = s.totalUs.load(std::memory_order_relaxed);
    return TENZZA_EXPR_OK;
}

extern "C" void tenzza_expr_jit_clear_cache(void) {
    m8::clearCompiledKernelCache();
}
