// SPDX-License-Identifier: Apache-2.0
// Pure backend-agnostic Expression Bytecode VM ISA constants, ABI static_assert checks,
// core register/column descriptors, and portable host/device scalar/comparison/bitwise/
// temporal/substring/decimal evaluation helpers.
// Excludes storage internals, GPU storage resolvers, and transient dict wrappers.
// Portable across pure C++20/C++23 host, NVIDIA CUDA, AMD ROCm HIP, and Apple Metal host code.
#pragma once

#include "tenzza_expr_api.h"
#include "common/port/gpu_qualifiers.hpp"
#include "common/semantics/datetime_calendar.hpp"
#include "common/semantics/duckdb_semantics.hpp"

#include <cmath>
#include <cstdint>

namespace tenzza::common::vm {

using tenzza::common::calendar::CivilDate;
using tenzza::common::calendar::CivilFromDays;
using tenzza::common::calendar::DaysFromCivil;
using tenzza::common::calendar::FloorDivI64;
using tenzza::common::calendar::FloorModI64;

// ============================================================================
// 1. ISA Constants, ABI Layout Checks & Core Descriptors
// ============================================================================

inline constexpr uint32_t kExprE3MaxRegs = TENZZA_EXPR_MAX_REGISTERS; // 16
inline constexpr uint32_t kExprE4MaxRegs = 64u;
inline constexpr uint32_t kExprMaxInputsInline = 32u;
inline constexpr uint8_t kExprUnusedReg = 0xFFu;

inline constexpr uint8_t kInstrFlagConstNull = 0x01u;
inline constexpr uint8_t kInstrFlagChecked = 0x02u;
inline constexpr uint8_t kInstrFlagUtf8 = 0x04u;
inline constexpr uint32_t kProgFlagUsesInt128 = 0x01u;
inline constexpr uint32_t kProgFlagProducesVarchar = 0x02u;
inline constexpr uint8_t kSubstrModeRegStart = 0x01u;
inline constexpr uint8_t kSubstrModeRegLen = 0x02u;

static_assert(sizeof(TenzzaExprInstr) == 24u, "TenzzaExprInstr must remain 24 bytes");
static_assert(sizeof(TenzzaExprStringLit) == 4u, "TenzzaExprStringLit must remain 4 bytes");
static_assert(sizeof(TenzzaExprProgramDesc) == 1872u, "TenzzaExprProgramDesc layout check");
static_assert(sizeof(TenzzaI128) == sizeof(tenzza::common::semantics::SignedI128),
              "I128 layout check");

// Compact VARCHAR slice descriptor for constant-literal CASE strings & SUBSTRING.
struct ExprStrSlice {
    const uint8_t *ptr;
    uint32_t len;
    uint32_t dict_code;
};
static_assert(sizeof(ExprStrSlice) == 16u, "ExprStrSlice must be 16 bytes");

struct ExprDeviceCol {
    const void *data;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    uint64_t row_count;
    uint64_t byte_count;
    uint8_t dtype;
    uint8_t has_nulls;
    uint8_t fixed_width;
    uint8_t valid_is_u8;
    uint8_t _pad[4];
};

struct ExprProgramMeta {
    uint8_t src0_dtype[TENZZA_EXPR_MAX_INSTRUCTIONS];
    uint8_t src1_dtype[TENZZA_EXPR_MAX_INSTRUCTIONS];
    uint8_t src2_dtype[TENZZA_EXPR_MAX_INSTRUCTIONS];
    uint8_t substr_mode[TENZZA_EXPR_MAX_INSTRUCTIONS];
    uint8_t max_reg_used;
    uint8_t uses_int128;
    uint8_t uses_varchar;
    uint8_t produces_varchar;
    uint8_t uses_string_preds;
    uint8_t _pad[3];
};

// Compact 64-bit register file + 3-valued SQL NULL bitmask for E3 VM.
struct ExprVmState64 {
    uint64_t reg[TENZZA_EXPR_MAX_REGISTERS];
    uint32_t valid_mask;
};

inline ExprDeviceCol MakeDeviceCol(const TenzzaColumnView &v) {
    ExprDeviceCol c{};
    c.data = v.d_data;
    c.offsets = v.d_offs;
    c.lengths = v.d_lens;
    c.valid_bits = v.d_valid_bits;
    c.valid_u8 = nullptr;
    c.row_count = v.row_count;
    c.byte_count = v.byte_count;
    c.dtype = static_cast<uint8_t>(v.dtype);
    c.has_nulls = v.has_nulls;
    c.fixed_width = 0u;
    c.valid_is_u8 = 0u;
    return c;
}

// ============================================================================
// 2. DType Classification & Math Portability Helpers
// ============================================================================

TENZZA_SEM_HD inline bool IsValidDType(uint8_t dt) {
    return dt <= static_cast<uint8_t>(TENZZA_DTYPE_I128);
}

TENZZA_SEM_HD inline bool IsSignedIntDType(uint8_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_I64;
}

TENZZA_SEM_HD inline bool IsUnsignedIntDType(uint8_t dt) {
    return dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 ||
           dt == TENZZA_DTYPE_U64;
}

TENZZA_SEM_HD inline bool IsIntegerDType(uint8_t dt) {
    return IsSignedIntDType(dt) || IsUnsignedIntDType(dt);
}

TENZZA_SEM_HD inline bool IsFloatDType(uint8_t dt) {
    return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}

TENZZA_SEM_HD inline bool IsNumeric64DType(uint8_t dt) {
    return IsIntegerDType(dt) || IsFloatDType(dt);
}

TENZZA_SEM_HD inline bool IsWide16DType(uint8_t dt) {
    return dt == TENZZA_DTYPE_I128 || dt == TENZZA_DTYPE_VARCHAR;
}

TENZZA_SEM_HD inline bool BitmaskValid(const uint64_t *valid_bits, uint64_t row) {
    return (!valid_bits) || (((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL);
}

TENZZA_SEM_HD inline bool ColRowValid(const ExprDeviceCol &col, uint64_t row) {
    if (col.valid_is_u8 != 0u) {
        return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    }
    return BitmaskValid(col.valid_bits, row);
}

TENZZA_SEM_HD inline bool IsFiniteF64(double x) {
    return (tenzza::common::semantics::DoubleToBits(x) & 0x7FF0000000000000ULL) !=
           0x7FF0000000000000ULL;
}

TENZZA_SEM_HD inline double RoundHalfAwayF64(double x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return round(x);
#else
    return std::round(x);
#endif
}

TENZZA_SEM_HD inline double RoundHalfEvenF64(double x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return rint(x);
#else
    return std::nearbyint(x);
#endif
}

TENZZA_SEM_HD inline double FloorF64(double x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return floor(x);
#else
    return std::floor(x);
#endif
}

TENZZA_SEM_HD inline double FmodF64(double a, double b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return fmod(a, b);
#else
    return std::fmod(a, b);
#endif
}

TENZZA_SEM_HD inline float FmodF32(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return fmodf(a, b);
#else
    return std::fmod(a, b);
#endif
}

TENZZA_SEM_HD inline int64_t SignedMinFor(uint8_t dt) {
    if (dt == TENZZA_DTYPE_I8) return INT8_MIN;
    if (dt == TENZZA_DTYPE_I16) return INT16_MIN;
    if (dt == TENZZA_DTYPE_I32) return INT32_MIN;
    return INT64_MIN;
}

TENZZA_SEM_HD inline int64_t SignedMaxFor(uint8_t dt) {
    if (dt == TENZZA_DTYPE_I8) return INT8_MAX;
    if (dt == TENZZA_DTYPE_I16) return INT16_MAX;
    if (dt == TENZZA_DTYPE_I32) return INT32_MAX;
    return INT64_MAX;
}

TENZZA_SEM_HD inline uint64_t UnsignedMaxFor(uint8_t dt) {
    if (dt == TENZZA_DTYPE_U8) return UINT8_MAX;
    if (dt == TENZZA_DTYPE_U16) return UINT16_MAX;
    if (dt == TENZZA_DTYPE_U32) return UINT32_MAX;
    return UINT64_MAX;
}

TENZZA_SEM_HD inline uint32_t IntBitWidth(uint8_t dt) {
    if (dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_U8) return 8u;
    if (dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_U16) return 16u;
    if (dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32) return 32u;
    return 64u;
}

TENZZA_SEM_HD inline uint64_t MaskAndExtendInt64(uint8_t dt, uint64_t raw) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(raw)));
    case TENZZA_DTYPE_I16:
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(raw)));
    case TENZZA_DTYPE_I32:
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(raw)));
    case TENZZA_DTYPE_U8:
        return raw & 0xFFULL;
    case TENZZA_DTYPE_U16:
        return raw & 0xFFFFULL;
    case TENZZA_DTYPE_U32:
        return raw & 0xFFFFFFFFULL;
    default:
        return raw;
    }
}

// ============================================================================
// 3. Pure Scalar Load / Store, Constant, Comparison, Cast & Bitwise Primitives
// ============================================================================

TENZZA_SEM_HD inline void LoadScalar64FromCol(const ExprDeviceCol &col, uint64_t row,
                                              uint64_t &val_out, bool &valid_out) {
    valid_out = ColRowValid(col, row);
    if (!valid_out) {
        val_out = 0ULL;
        return;
    }
    if (col.fixed_width != 0u) {
        if (col.dtype == TENZZA_DTYPE_F32) {
            val_out = tenzza::common::semantics::FloatToBits(
                static_cast<const float *>(col.data)[row]);
            return;
        }
        if (col.dtype == TENZZA_DTYPE_F64) {
            val_out = tenzza::common::semantics::DoubleToBits(
                static_cast<const double *>(col.data)[row]);
            return;
        }
        int64_t sv = 0LL;
        if (col.fixed_width == 1u) sv = static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
        else if (col.fixed_width == 2u) sv = static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
        else if (col.fixed_width == 4u) sv = static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
        else sv = static_cast<const int64_t *>(col.data)[row];
        if (col.dtype == TENZZA_DTYPE_BOOL) {
            val_out = (sv != 0LL) ? 1ULL : 0ULL;
        } else if (IsUnsignedIntDType(col.dtype)) {
            val_out = static_cast<uint64_t>(sv) & UnsignedMaxFor(col.dtype);
        } else {
            val_out = static_cast<uint64_t>(sv);
        }
        return;
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_BOOL:
        val_out = (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
        return;
    case TENZZA_DTYPE_I8:
        val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]));
        return;
    case TENZZA_DTYPE_I16:
        val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]));
        return;
    case TENZZA_DTYPE_I32:
        val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]));
        return;
    case TENZZA_DTYPE_I64:
        val_out = static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]);
        return;
    case TENZZA_DTYPE_U8:
        val_out = static_cast<const uint8_t *>(col.data)[row];
        return;
    case TENZZA_DTYPE_U16:
        val_out = static_cast<const uint16_t *>(col.data)[row];
        return;
    case TENZZA_DTYPE_U32:
        val_out = static_cast<const uint32_t *>(col.data)[row];
        return;
    case TENZZA_DTYPE_U64:
        val_out = static_cast<const uint64_t *>(col.data)[row];
        return;
    case TENZZA_DTYPE_F32:
        val_out = tenzza::common::semantics::FloatToBits(static_cast<const float *>(col.data)[row]);
        return;
    case TENZZA_DTYPE_F64:
        val_out = tenzza::common::semantics::DoubleToBits(static_cast<const double *>(col.data)[row]);
        return;
    default:
        val_out = 0ULL;
        valid_out = false;
        return;
    }
}

TENZZA_SEM_HD inline void LoadStrSliceFromCol(const ExprDeviceCol &col, uint64_t row,
                                              ExprStrSlice &slice_out, bool &valid_out) {
    valid_out = ColRowValid(col, row);
    if (!valid_out) {
        slice_out = ExprStrSlice{nullptr, 0u, 0u};
        return;
    }
    const uint32_t off = col.offsets[row];
    const uint32_t len = (col.lengths != nullptr)
                             ? col.lengths[row]
                             : ((col.offsets[row + 1u] >= off) ? (col.offsets[row + 1u] - off) : 0u);
    const auto *base = static_cast<const uint8_t *>(col.data);
    slice_out = (len == 0u || base == nullptr) ? ExprStrSlice{base, 0u, 0u}
                                               : ExprStrSlice{base + off, len, 0u};
}

TENZZA_SEM_HD inline void StoreScalar64ToCol(void *dst_data, uint8_t dtype, uint64_t row,
                                             uint64_t val) {
    switch (dtype) {
    case TENZZA_DTYPE_BOOL:
        static_cast<uint8_t *>(dst_data)[row] = (val != 0ULL) ? 1u : 0u;
        return;
    case TENZZA_DTYPE_I8:
        static_cast<int8_t *>(dst_data)[row] = static_cast<int8_t>(static_cast<int64_t>(val));
        return;
    case TENZZA_DTYPE_I16:
        static_cast<int16_t *>(dst_data)[row] = static_cast<int16_t>(static_cast<int64_t>(val));
        return;
    case TENZZA_DTYPE_I32:
        static_cast<int32_t *>(dst_data)[row] = static_cast<int32_t>(static_cast<int64_t>(val));
        return;
    case TENZZA_DTYPE_I64:
        static_cast<int64_t *>(dst_data)[row] = static_cast<int64_t>(val);
        return;
    case TENZZA_DTYPE_U8:
        static_cast<uint8_t *>(dst_data)[row] = static_cast<uint8_t>(val);
        return;
    case TENZZA_DTYPE_U16:
        static_cast<uint16_t *>(dst_data)[row] = static_cast<uint16_t>(val);
        return;
    case TENZZA_DTYPE_U32:
        static_cast<uint32_t *>(dst_data)[row] = static_cast<uint32_t>(val);
        return;
    case TENZZA_DTYPE_U64:
        static_cast<uint64_t *>(dst_data)[row] = val;
        return;
    case TENZZA_DTYPE_F32:
        static_cast<float *>(dst_data)[row] =
            tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(val));
        return;
    case TENZZA_DTYPE_F64:
        static_cast<double *>(dst_data)[row] = tenzza::common::semantics::BitsToDouble(val);
        return;
    default:
        return;
    }
}

TENZZA_SEM_HD inline void EvalConstScalar64(const TenzzaExprInstr &ins, uint64_t &val_out,
                                            bool &valid_out) {
    if ((ins.flags & kInstrFlagConstNull) != 0u) {
        val_out = 0ULL;
        valid_out = false;
        return;
    }
    valid_out = true;
    const uint64_t raw = static_cast<uint64_t>(ins.imm_i64);
    switch (ins.result_type) {
    case TENZZA_DTYPE_BOOL:
        val_out = (ins.imm_i64 != 0LL) ? 1ULL : 0ULL;
        return;
    case TENZZA_DTYPE_I8:
        val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(ins.imm_i64)));
        return;
    case TENZZA_DTYPE_I16:
        val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(ins.imm_i64)));
        return;
    case TENZZA_DTYPE_I32:
        val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(ins.imm_i64)));
        return;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:
        val_out = raw;
        return;
    case TENZZA_DTYPE_U8:
        val_out = raw & 0xFFULL;
        return;
    case TENZZA_DTYPE_U16:
        val_out = raw & 0xFFFFULL;
        return;
    case TENZZA_DTYPE_U32:
        val_out = raw & 0xFFFFFFFFULL;
        return;
    case TENZZA_DTYPE_F32:
        if (raw == 0ULL) {
            val_out = 0ULL;
        } else if ((raw >> 32u) == 0ULL) {
            val_out = raw & 0xFFFFFFFFULL;
        } else {
            val_out = tenzza::common::semantics::FloatToBits(
                static_cast<float>(tenzza::common::semantics::BitsToDouble(raw)));
        }
        return;
    default:
        val_out = 0ULL;
        valid_out = false;
        return;
    }
}

TENZZA_SEM_HD inline double Scalar64ToDouble(uint8_t dt, uint64_t v) {
    if (dt == TENZZA_DTYPE_F64) return tenzza::common::semantics::BitsToDouble(v);
    if (dt == TENZZA_DTYPE_F32) {
        return static_cast<double>(tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(v)));
    }
    if (IsSignedIntDType(dt)) return static_cast<double>(static_cast<int64_t>(v));
    return static_cast<double>(v);
}

TENZZA_SEM_HD inline bool Decimal64FitsWidth(int64_t v, uint32_t width) {
    if (width == 0u || width > 18u) return false;
    const uint64_t lim = tenzza::common::semantics::Pow10U64(width);
    const uint64_t mag = (v < 0LL) ? (static_cast<uint64_t>(-(v + 1LL)) + 1ULL)
                                   : static_cast<uint64_t>(v);
    return mag < lim;
}

TENZZA_SEM_HD inline uint32_t ResolveDecimalWidth(uint8_t aux_u8, int64_t imm_i64,
                                                  uint32_t default_w) {
    if (aux_u8 != 0u) return static_cast<uint32_t>(aux_u8);
    const uint32_t hi = static_cast<uint32_t>(static_cast<uint64_t>(imm_i64) >> 32u);
    return (hi > 0u && hi <= default_w) ? hi : default_w;
}

TENZZA_SEM_HD inline void EvalUnary64(uint8_t opcode, uint8_t dt, uint64_t a, uint64_t &out,
                                      bool &overflow) {
    if (opcode == TENZZA_EOP_ABS) {
        if (dt == TENZZA_DTYPE_F64) { out = a & 0x7FFFFFFFFFFFFFFFULL; return; }
        if (dt == TENZZA_DTYPE_F32) { out = a & 0x7FFFFFFFULL; return; }
        if (IsUnsignedIntDType(dt) || static_cast<int64_t>(a) >= 0LL) { out = a; return; }
    } else {
        if (dt == TENZZA_DTYPE_F64) { out = a ^ 0x8000000000000000ULL; return; }
        if (dt == TENZZA_DTYPE_F32) { out = static_cast<uint32_t>(a) ^ 0x80000000u; return; }
    }
    const int64_t sa = static_cast<int64_t>(a);
    int64_t sr = 0LL;
    if (sa == SignedMinFor(dt) || !tenzza::common::semantics::CheckedNegI64(sa, sr)) {
        overflow = true;
        out = 0ULL;
        return;
    }
    out = static_cast<uint64_t>(sr);
}

TENZZA_SEM_HD inline bool ApplyCmpResult(uint8_t opcode, int cmp) {
    switch (opcode) {
    case TENZZA_EOP_EQUAL: return cmp == 0;
    case TENZZA_EOP_NOT_EQUAL: return cmp != 0;
    case TENZZA_EOP_LESS_THAN: return cmp < 0;
    case TENZZA_EOP_LESS_THAN_OR_EQUAL: return cmp <= 0;
    case TENZZA_EOP_GREATER_THAN: return cmp > 0;
    case TENZZA_EOP_GREATER_THAN_OR_EQUAL: return cmp >= 0;
    default: return false;
    }
}

TENZZA_SEM_HD inline bool EvalCompare64(uint8_t opcode, uint8_t dt, uint64_t a, uint64_t b) {
    int cmp = 0;
    if (dt == TENZZA_DTYPE_F64) {
        const uint64_t ka = tenzza::common::semantics::DoubleTotalOrderKey(
            tenzza::common::semantics::BitsToDouble(a));
        const uint64_t kb = tenzza::common::semantics::DoubleTotalOrderKey(
            tenzza::common::semantics::BitsToDouble(b));
        cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
    } else if (dt == TENZZA_DTYPE_F32) {
        const uint32_t ka = tenzza::common::semantics::FloatTotalOrderKey(
            tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(a)));
        const uint32_t kb = tenzza::common::semantics::FloatTotalOrderKey(
            tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(b)));
        cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
    } else if (IsSignedIntDType(dt)) {
        const int64_t sa = static_cast<int64_t>(a);
        const int64_t sb = static_cast<int64_t>(b);
        cmp = (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
    } else {
        cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
    }
    return ApplyCmpResult(opcode, cmp);
}

TENZZA_SEM_HD inline bool EvalCompareStr(uint8_t opcode, const ExprStrSlice &a,
                                         const ExprStrSlice &b) {
    const uint32_t n = (a.len < b.len) ? a.len : b.len;
    for (uint32_t i = 0u; i < n; ++i) {
        if (a.ptr[i] != b.ptr[i]) return ApplyCmpResult(opcode, (a.ptr[i] < b.ptr[i]) ? -1 : 1);
    }
    return ApplyCmpResult(opcode, (a.len < b.len) ? -1 : ((a.len > b.len) ? 1 : 0));
}

TENZZA_SEM_HD inline void EvalCast64(uint8_t src_dt, uint8_t dst_dt, uint64_t src_val,
                                     uint64_t &dst_val, bool &overflow) {
    if (src_dt == dst_dt) {
        dst_val = src_val;
        return;
    }
    if (dst_dt == TENZZA_DTYPE_BOOL) {
        if (src_dt == TENZZA_DTYPE_F64) {
            dst_val = (tenzza::common::semantics::BitsToDouble(src_val) != 0.0) ? 1ULL : 0ULL;
        } else if (src_dt == TENZZA_DTYPE_F32) {
            dst_val = (tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(src_val)) != 0.0f)
                          ? 1ULL
                          : 0ULL;
        } else {
            dst_val = (src_val != 0ULL) ? 1ULL : 0ULL;
        }
        return;
    }
    if (dst_dt == TENZZA_DTYPE_F64) {
        dst_val = tenzza::common::semantics::DoubleToBits(Scalar64ToDouble(src_dt, src_val));
        return;
    }
    if (dst_dt == TENZZA_DTYPE_F32) {
        const double d = Scalar64ToDouble(src_dt, src_val);
        const float f = IsSignedIntDType(src_dt)
                            ? static_cast<float>(static_cast<int64_t>(src_val))
                            : (IsUnsignedIntDType(src_dt) ? static_cast<float>(src_val)
                                                          : static_cast<float>(d));
        if (IsFiniteF64(d) && !IsFiniteF64(static_cast<double>(f))) {
            overflow = true;
            dst_val = 0ULL;
            return;
        }
        dst_val = tenzza::common::semantics::FloatToBits(f);
        return;
    }
    if (IsFloatDType(src_dt)) {
        const double d = Scalar64ToDouble(src_dt, src_val);
        if (IsSignedIntDType(dst_dt)) {
            const double lo = static_cast<double>(SignedMinFor(dst_dt));
            if (!(d >= lo && d < -lo)) {
                overflow = true;
                dst_val = 0ULL;
                return;
            }
            const double r = RoundHalfEvenF64(d);
            dst_val = static_cast<uint64_t>(r == -lo ? SignedMinFor(dst_dt)
                                                     : static_cast<int64_t>(r));
            return;
        }
        const double hi = static_cast<double>(UnsignedMaxFor(dst_dt)) + 1.0;
        if (!(d >= 0.0 && d < hi)) {
            overflow = true;
            dst_val = 0ULL;
            return;
        }
        const double r = RoundHalfEvenF64(d);
        dst_val = (r == hi) ? 0ULL : static_cast<uint64_t>(r);
        return;
    }
    const bool src_signed = IsSignedIntDType(src_dt);
    if (IsSignedIntDType(dst_dt)) {
        const int64_t lo = SignedMinFor(dst_dt);
        const int64_t hi = SignedMaxFor(dst_dt);
        if (src_signed) {
            const int64_t sv = static_cast<int64_t>(src_val);
            if (sv < lo || sv > hi) {
                overflow = true;
                dst_val = 0ULL;
                return;
            }
            dst_val = static_cast<uint64_t>(sv);
            return;
        }
        if (src_val > static_cast<uint64_t>(hi)) {
            overflow = true;
            dst_val = 0ULL;
            return;
        }
        dst_val = src_val;
        return;
    }
    if ((src_signed && static_cast<int64_t>(src_val) < 0LL) || src_val > UnsignedMaxFor(dst_dt)) {
        overflow = true;
        dst_val = 0ULL;
        return;
    }
    dst_val = src_val;
}

TENZZA_SEM_HD inline uint64_t EvalIsBoolTest(uint8_t op, uint64_t val, bool valid) {
    const bool b = (val != 0ULL);
    switch (op) {
    case TENZZA_EOP_IS_TRUE: return (valid && b) ? 1ULL : 0ULL;
    case TENZZA_EOP_IS_NOT_TRUE: return (!valid || !b) ? 1ULL : 0ULL;
    case TENZZA_EOP_IS_FALSE: return (valid && !b) ? 1ULL : 0ULL;
    case TENZZA_EOP_IS_NOT_FALSE: return (!valid || b) ? 1ULL : 0ULL;
    default: return 0ULL;
    }
}

TENZZA_SEM_HD inline void EvalBitwiseOp64(uint8_t op, uint8_t dt, uint64_t a, uint64_t b,
                                          uint64_t &out, bool &overflow) {
    switch (op) {
    case TENZZA_EOP_BIT_AND:
        out = MaskAndExtendInt64(dt, a & b);
        return;
    case TENZZA_EOP_BIT_OR:
        out = MaskAndExtendInt64(dt, a | b);
        return;
    case TENZZA_EOP_BIT_XOR:
        out = MaskAndExtendInt64(dt, a ^ b);
        return;
    case TENZZA_EOP_BIT_NOT:
        out = MaskAndExtendInt64(dt, ~a);
        return;
    case TENZZA_EOP_BIT_SHL: {
        const uint32_t w = IntBitWidth(dt);
        if (IsSignedIntDType(dt)) {
            const int64_t sa = static_cast<int64_t>(a);
            const int64_t sb = static_cast<int64_t>(b);
            if (sa < 0LL || sb < 0LL) {
                overflow = true;
                out = 0ULL;
                return;
            }
            if (sb >= static_cast<int64_t>(w)) {
                if (sa == 0LL) {
                    out = 0ULL;
                    return;
                }
                overflow = true;
                out = 0ULL;
                return;
            }
            if (sb == 0LL) {
                out = a;
                return;
            }
            const uint64_t max_val = 1ULL << (w - 1u - static_cast<uint32_t>(sb));
            if (static_cast<uint64_t>(sa) >= max_val) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = MaskAndExtendInt64(dt, static_cast<uint64_t>(sa) << static_cast<uint32_t>(sb));
        } else {
            if (b >= static_cast<uint64_t>(w)) {
                if (a == 0ULL) {
                    out = 0ULL;
                    return;
                }
                overflow = true;
                out = 0ULL;
                return;
            }
            if (b == 0ULL) {
                out = a;
                return;
            }
            const uint64_t max_val = 1ULL << (w - static_cast<uint32_t>(b));
            if (a >= max_val) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = MaskAndExtendInt64(dt, a << static_cast<uint32_t>(b));
        }
        return;
    }
    case TENZZA_EOP_BIT_SHR: {
        const uint32_t w = IntBitWidth(dt);
        if (IsSignedIntDType(dt)) {
            const int64_t sa = static_cast<int64_t>(a);
            const int64_t sb = static_cast<int64_t>(b);
            out = (sb < 0LL || sb >= static_cast<int64_t>(w))
                      ? 0ULL
                      : static_cast<uint64_t>(sa >> static_cast<uint32_t>(sb));
        } else {
            out = (b >= static_cast<uint64_t>(w)) ? 0ULL : (a >> static_cast<uint32_t>(b));
        }
        return;
    }
    default:
        out = 0ULL;
        return;
    }
}

TENZZA_SEM_HD inline void MulU64WideI128(uint64_t a, uint64_t b, uint64_t &lo_out,
                                         uint64_t &hi_out) {
    const uint64_t a0 = a & 0xFFFFFFFFULL;
    const uint64_t a1 = a >> 32u;
    const uint64_t b0 = b & 0xFFFFFFFFULL;
    const uint64_t b1 = b >> 32u;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    lo_out = (p00 & 0xFFFFFFFFULL) | (mid << 32u);
    hi_out = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
}

// Exact DuckDB 1.3.0 HUGEINT (signed 128-bit) bitwise & shift semantics.
TENZZA_SEM_HD inline void EvalBitwiseOpI128(uint8_t op, tenzza::common::semantics::SignedI128 a,
                                            tenzza::common::semantics::SignedI128 b,
                                            tenzza::common::semantics::SignedI128 &out,
                                            bool &overflow) {
    using tenzza::common::semantics::SignedI128;
    const uint64_t a_hi = static_cast<uint64_t>(a.hi);
    const uint64_t b_hi = static_cast<uint64_t>(b.hi);
    switch (op) {
    case TENZZA_EOP_BIT_AND:
        out = SignedI128{a.lo & b.lo, static_cast<int64_t>(a_hi & b_hi)};
        return;
    case TENZZA_EOP_BIT_OR:
        out = SignedI128{a.lo | b.lo, static_cast<int64_t>(a_hi | b_hi)};
        return;
    case TENZZA_EOP_BIT_XOR:
        out = SignedI128{a.lo ^ b.lo, static_cast<int64_t>(a_hi ^ b_hi)};
        return;
    case TENZZA_EOP_BIT_NOT:
        out = SignedI128{~a.lo, static_cast<int64_t>(~a_hi)};
        return;
    case TENZZA_EOP_BIT_SHL: {
        if (a.hi < 0LL || b.hi < 0LL) {
            overflow = true;
            out = SignedI128{0ULL, 0LL};
            return;
        }
        if (b.hi > 0LL || b.lo >= 128ULL) {
            if (a.lo == 0ULL && a.hi == 0LL) {
                out = SignedI128{0ULL, 0LL};
                return;
            }
            overflow = true;
            out = SignedI128{0ULL, 0LL};
            return;
        }
        const uint32_t s = static_cast<uint32_t>(b.lo);
        if (s == 0u) {
            out = a;
            return;
        }
        const uint32_t k = 127u - s; // 0 .. 126; max_value = 1 << (127 - s)
        const uint64_t mv_hi = (k >= 64u) ? (1ULL << (k - 64u)) : 0ULL;
        const uint64_t mv_lo = (k >= 64u) ? 0ULL : (1ULL << k);
        if (a_hi > mv_hi || (a_hi == mv_hi && a.lo >= mv_lo)) {
            overflow = true;
            out = SignedI128{0ULL, 0LL};
            return;
        }
        if (s >= 64u) {
            out = SignedI128{0ULL, static_cast<int64_t>(a.lo << (s - 64u))};
        } else {
            out = SignedI128{a.lo << s,
                             static_cast<int64_t>((a_hi << s) | (a.lo >> (64u - s)))};
        }
        return;
    }
    case TENZZA_EOP_BIT_SHR: {
        if (b.hi != 0LL || b.lo >= 128ULL) {
            out = SignedI128{0ULL, 0LL};
            return;
        }
        const uint32_t s = static_cast<uint32_t>(b.lo);
        if (s == 0u) {
            out = a;
            return;
        }
        const uint64_t sign_fill = (a.hi < 0LL) ? ~0ULL : 0ULL;
        if (s >= 64u) {
            const uint32_t s64 = s - 64u;
            const uint64_t lo_res =
                (s64 == 0u) ? a_hi : ((a_hi >> s64) | (sign_fill << (64u - s64)));
            out = SignedI128{lo_res, static_cast<int64_t>(sign_fill)};
        } else {
            const uint64_t lo_res = (a.lo >> s) | (a_hi << (64u - s));
            const uint64_t hi_res = (a_hi >> s) | (sign_fill << (64u - s));
            out = SignedI128{lo_res, static_cast<int64_t>(hi_res)};
        }
        return;
    }
    default:
        out = SignedI128{0ULL, 0LL};
        return;
    }
}

TENZZA_SEM_HD inline int64_t ResolveRoundDigitsI128(
    uint8_t src1_dt, tenzza::common::semantics::SignedI128 reg_b_128, uint64_t reg_b_64,
    int64_t imm_i64, bool has_reg_b) {
    if (!has_reg_b) return imm_i64;
    if (src1_dt == TENZZA_DTYPE_I128) {
        if (reg_b_128.hi >= 0LL) return 0LL;
        if (reg_b_128.hi < -1LL || reg_b_128.lo <= static_cast<uint64_t>(-39LL)) return -39LL;
        return static_cast<int64_t>(reg_b_128.lo);
    }
    if (IsUnsignedIntDType(src1_dt)) return 0LL;
    return static_cast<int64_t>(reg_b_64);
}

// Exact DuckDB 1.3.0 RoundIntegerOperator for HUGEINT (signed 128-bit):
//   digits >= 0   -> identity
//   digits <= -39 -> 0 (beyond Hugeint::CACHED_POWERS_OF_TEN == 39)
//   -38..-1 -> wrapping two's-complement (val +/- 10^(-digits)/2) / 10^(-digits) * 10^(-digits).
TENZZA_SEM_HD inline tenzza::common::semantics::SignedI128 EvalRoundI128(
    tenzza::common::semantics::SignedI128 val, int64_t digits) {
    using tenzza::common::semantics::SignedI128;
    if (digits >= 0LL) return val;
    if (digits <= -39LL) return SignedI128{0ULL, 0LL};
    const uint32_t exp_u = static_cast<uint32_t>(-digits);
    uint64_t p_lo = 0ULL;
    uint64_t p_hi = 0ULL;
    tenzza::common::semantics::Pow10U128(exp_u, p_lo, p_hi);
    const uint64_t half_lo = (p_lo >> 1u) | (p_hi << 63u);
    const uint64_t half_hi = p_hi >> 1u;
    uint64_t adj_lo = half_lo;
    uint64_t adj_hi = half_hi;
    if (val.hi < 0LL) {
        adj_lo = 0ULL - half_lo;
        adj_hi = ~half_hi + ((adj_lo == 0ULL) ? 1ULL : 0ULL);
    }
    const uint64_t sum_lo = val.lo + adj_lo;
    const uint64_t sum_carry = (sum_lo < val.lo) ? 1ULL : 0ULL;
    const uint64_t sum_hi_u = static_cast<uint64_t>(val.hi) + adj_hi + sum_carry;
    const bool sum_neg = (static_cast<int64_t>(sum_hi_u) < 0LL);
    uint64_t mag_lo = sum_lo;
    uint64_t mag_hi = sum_hi_u;
    if (sum_neg) {
        mag_lo = 0ULL - mag_lo;
        mag_hi = ~mag_hi + ((mag_lo == 0ULL) ? 1ULL : 0ULL);
    }
    uint64_t q_lo = 0ULL, q_hi = 0ULL, r_lo = 0ULL, r_hi = 0ULL;
    tenzza::common::semantics::DivModU128(mag_lo, mag_hi, p_lo, p_hi, q_lo, q_hi, r_lo, r_hi);
    if (q_lo == 0ULL && q_hi == 0ULL) return SignedI128{0ULL, 0LL};
    uint64_t prod_lo = 0ULL;
    uint64_t prod_hi = 0ULL;
    MulU64WideI128(q_lo, p_lo, prod_lo, prod_hi);
    prod_hi += q_lo * p_hi + q_hi * p_lo;
    if (sum_neg) {
        prod_lo = 0ULL - prod_lo;
        prod_hi = ~prod_hi + ((prod_lo == 0ULL) ? 1ULL : 0ULL);
    }
    return SignedI128{prod_lo, static_cast<int64_t>(prod_hi)};
}

TENZZA_SEM_HD inline ExprStrSlice EvalSubstringSlice(const ExprStrSlice &src, int64_t start_1idx,
                                                     int64_t req_len, bool to_end, bool is_utf8) {
    if (src.ptr == nullptr || src.len == 0u || (!to_end && req_len <= 0LL)) {
        return ExprStrSlice{src.ptr, 0u, 0u};
    }
    constexpr int64_t kI64Max = INT64_MAX;
    auto safe_add = [](int64_t a, int64_t b, int64_t cap) -> int64_t {
        return (a > 0LL && b > INT64_MAX - a) ? cap : (a + b);
    };
    if (!is_utf8) {
        const int64_t n = static_cast<int64_t>(src.len);
        const int64_t rb = (start_1idx < 0LL) ? (n + start_1idx) : (start_1idx - 1LL);
        const int64_t re = to_end ? n : safe_add(rb, req_len, n);
        const int64_t b = (rb < 0LL) ? 0LL : (rb > n ? n : rb);
        const int64_t e = (re < b) ? b : (re > n ? n : re);
        return ExprStrSlice{src.ptr + b, static_cast<uint32_t>(e - b), 0u};
    }
    int64_t cp_begin = 0LL;
    int64_t cp_end = 0LL;
    if (start_1idx < 0LL) {
        int64_t total_cps = 0LL;
        for (uint32_t i = 0u; i < src.len; ++i) {
            total_cps += ((src.ptr[i] & 0xC0u) != 0x80u) ? 1LL : 0LL;
        }
        const int64_t rb = total_cps + start_1idx;
        const int64_t re = to_end ? total_cps : safe_add(rb, req_len, total_cps);
        cp_begin = (rb < 0LL) ? 0LL : (rb > total_cps ? total_cps : rb);
        cp_end = (re < cp_begin) ? cp_begin : (re > total_cps ? total_cps : re);
        if (cp_end <= cp_begin) return ExprStrSlice{src.ptr, 0u, 0u};
    } else {
        const int64_t rb = start_1idx - 1LL;
        const int64_t re = to_end ? kI64Max : safe_add(rb, req_len, kI64Max);
        cp_begin = (rb < 0LL) ? 0LL : rb;
        cp_end = (re < cp_begin) ? cp_begin : re;
        if (!to_end && cp_end <= cp_begin) return ExprStrSlice{src.ptr, 0u, 0u};
    }
    int64_t cp = 0LL;
    uint32_t byte_begin = src.len;
    uint32_t byte_end = src.len;
    bool found = false;
    for (uint32_t i = 0u; i < src.len; ++i) {
        if ((src.ptr[i] & 0xC0u) != 0x80u) {
            if (!found && cp == cp_begin) {
                byte_begin = i;
                found = true;
            }
            if (!to_end && cp == cp_end) {
                byte_end = i;
                break;
            }
            ++cp;
        }
    }
    return (!found || byte_end <= byte_begin)
               ? ExprStrSlice{src.ptr, 0u, 0u}
               : ExprStrSlice{src.ptr + byte_begin, byte_end - byte_begin, 0u};
}

} // namespace tenzza::common::vm
