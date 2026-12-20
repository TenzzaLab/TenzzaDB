// SPDX-License-Identifier: Apache-2.0
// Shared register dependencies for the expression interpreters and tile allocator.
#pragma once

#include "expr/expr_bytecode_vm.hpp"

namespace tenzza::expr {

// Bits 0, 1 and 2 identify register operands. Literal indices, column slots and
// immediates must never be interpreted as indices into the row's register file.
TENZZA_SEM_HD inline uint8_t RegisterOperands(uint8_t op, uint8_t s1, uint8_t substr_mode) {
    switch (op) {
    case TENZZA_EOP_COLUMN:
    case TENZZA_EOP_CONSTANT:
    case TENZZA_EOP_STRING_PRED_REF:
    case TENZZA_EOP_STRING_SLICE_LIT:
        return 0u;
    case TENZZA_EOP_REFERENCE:
    case TENZZA_EOP_NEG:
    case TENZZA_EOP_ABS:
    case TENZZA_EOP_NOT:
    case TENZZA_EOP_IS_NULL:
    case TENZZA_EOP_IS_NOT_NULL:
    case TENZZA_EOP_CAST:
    case TENZZA_EOP_TRY_CAST:
    case TENZZA_EOP_IS_TRUE:
    case TENZZA_EOP_IS_FALSE:
    case TENZZA_EOP_IS_NOT_TRUE:
    case TENZZA_EOP_IS_NOT_FALSE:
    case TENZZA_EOP_EPOCH_MS:
    case TENZZA_EOP_FLOOR:
    case TENZZA_EOP_CEIL:
    case TENZZA_EOP_TRUNC:
    case TENZZA_EOP_SIGN:
    case TENZZA_EOP_SQRT:
    case TENZZA_EOP_LN:
    case TENZZA_EOP_LOG10:
    case TENZZA_EOP_EXP:
    case TENZZA_EOP_BIT_NOT:
    case TENZZA_EOP_EXTRACT_YEAR:
    case TENZZA_EOP_DATE_TRUNC_SECOND:
    case TENZZA_EOP_DATE_TRUNC_MINUTE:
    case TENZZA_EOP_DATE_TRUNC_HOUR:
    case TENZZA_EOP_DATE_TRUNC_DAY:
    case TENZZA_EOP_DATE_TRUNC_WEEK:
    case TENZZA_EOP_DATE_TRUNC_MONTH:
    case TENZZA_EOP_DATE_TRUNC_QUARTER:
    case TENZZA_EOP_DATE_TRUNC_YEAR:
    case TENZZA_EOP_EXTRACT_MINUTE:
    case TENZZA_EOP_EXTRACT_SECOND:
    case TENZZA_EOP_EXTRACT_HOUR:
    case TENZZA_EOP_EXTRACT_DAY:
    case TENZZA_EOP_EXTRACT_MONTH:
    case TENZZA_EOP_EXTRACT_QUARTER:
    case TENZZA_EOP_EXTRACT_DOW:
    case TENZZA_EOP_EXTRACT_DOY:
    case TENZZA_EOP_EXTRACT_WEEK:
    case TENZZA_EOP_EXTRACT_EPOCH:
    case TENZZA_EOP_TIMESTAMP_TO_DATE:
        return 1u;
    case TENZZA_EOP_ROUND:
    case TENZZA_EOP_ADD_MONTHS_INTERVAL:
    case TENZZA_EOP_DECIMAL_ROUND:
    case TENZZA_EOP_DECIMAL_TRUNC:
        return s1 == kExprUnusedReg ? 1u : 3u;
    case TENZZA_EOP_CASE_WHEN:
    case TENZZA_EOP_MAKE_DATE:
        return 7u;
    case TENZZA_EOP_STRING_SUBSTR:
        return 1u | ((substr_mode & kSubstrModeRegStart) ? 2u : 0u) |
               ((substr_mode & kSubstrModeRegLen) ? 4u : 0u);
    default:
        return 3u;
    }
}

// A checked failure belongs to its value, independently of SQL validity.
// Only a failing row needs dependency tracking. Overwriting a register must
// also replace its old failure bit, even when the new value is NULL.
template <typename Mask>
TENZZA_SEM_HD inline Mask PropagateRowError(Mask pending, bool failed, uint8_t op, uint8_t dst,
                                         uint8_t s0, uint8_t s1, uint8_t s2,
                                         uint8_t chosen, uint8_t substr_mode = 0u) {
    const Mask bit = Mask(1) << dst;
    if (failed) return pending | bit;
    auto has = [&](uint8_t r) { return ((pending >> r) & Mask(1)) != 0u; };
    bool inherited;
    if (op == TENZZA_EOP_CASE_WHEN || op == TENZZA_EOP_COALESCE) {
        // CASE always evaluates its condition. COALESCE always reads its first
        // argument. Neither reads the value of the unselected operand.
        inherited = has(s0) || has(chosen);
    } else {
        const uint8_t use = RegisterOperands(op, s1, substr_mode);
        inherited = ((use & 1u) && has(s0)) || ((use & 2u) && has(s1)) ||
                    ((use & 4u) && has(s2));
    }
    return inherited ? (pending | bit) : (pending & ~bit);
}

} // namespace tenzza::expr
