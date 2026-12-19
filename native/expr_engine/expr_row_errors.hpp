// SPDX-License-Identifier: Apache-2.0
// Shared register dependencies for the expression interpreters and tile allocator.
#pragma once

#include "expr_engine/expr_bytecode_vm.hpp"

namespace tqex_expr {

// Bits 0, 1 and 2 identify register operands. Literal indices, column slots and
// immediates must never be interpreted as indices into the row's register file.
TQEX_SEM_HD inline uint8_t RegisterOperands(uint8_t op, uint8_t s1, uint8_t substr_mode) {
    switch (op) {
    case TQEX_EOP_COLUMN:
    case TQEX_EOP_CONSTANT:
    case TQEX_EOP_STRING_PRED_REF:
    case TQEX_EOP_STRING_SLICE_LIT:
        return 0u;
    case TQEX_EOP_REFERENCE:
    case TQEX_EOP_NEG:
    case TQEX_EOP_ABS:
    case TQEX_EOP_NOT:
    case TQEX_EOP_IS_NULL:
    case TQEX_EOP_IS_NOT_NULL:
    case TQEX_EOP_CAST:
    case TQEX_EOP_TRY_CAST:
    case TQEX_EOP_IS_TRUE:
    case TQEX_EOP_IS_FALSE:
    case TQEX_EOP_IS_NOT_TRUE:
    case TQEX_EOP_IS_NOT_FALSE:
    case TQEX_EOP_EPOCH_MS:
    case TQEX_EOP_FLOOR:
    case TQEX_EOP_CEIL:
    case TQEX_EOP_TRUNC:
    case TQEX_EOP_SIGN:
    case TQEX_EOP_SQRT:
    case TQEX_EOP_LN:
    case TQEX_EOP_LOG10:
    case TQEX_EOP_EXP:
    case TQEX_EOP_BIT_NOT:
    case TQEX_EOP_EXTRACT_YEAR:
    case TQEX_EOP_DATE_TRUNC_SECOND:
    case TQEX_EOP_DATE_TRUNC_MINUTE:
    case TQEX_EOP_DATE_TRUNC_HOUR:
    case TQEX_EOP_DATE_TRUNC_DAY:
    case TQEX_EOP_DATE_TRUNC_WEEK:
    case TQEX_EOP_DATE_TRUNC_MONTH:
    case TQEX_EOP_DATE_TRUNC_QUARTER:
    case TQEX_EOP_DATE_TRUNC_YEAR:
    case TQEX_EOP_EXTRACT_MINUTE:
    case TQEX_EOP_EXTRACT_SECOND:
    case TQEX_EOP_EXTRACT_HOUR:
    case TQEX_EOP_EXTRACT_DAY:
    case TQEX_EOP_EXTRACT_MONTH:
    case TQEX_EOP_EXTRACT_QUARTER:
    case TQEX_EOP_EXTRACT_DOW:
    case TQEX_EOP_EXTRACT_DOY:
    case TQEX_EOP_EXTRACT_WEEK:
    case TQEX_EOP_EXTRACT_EPOCH:
    case TQEX_EOP_TIMESTAMP_TO_DATE:
        return 1u;
    case TQEX_EOP_ROUND:
    case TQEX_EOP_ADD_MONTHS_INTERVAL:
    case TQEX_EOP_DECIMAL_ROUND:
    case TQEX_EOP_DECIMAL_TRUNC:
        return s1 == kExprUnusedReg ? 1u : 3u;
    case TQEX_EOP_CASE_WHEN:
    case TQEX_EOP_MAKE_DATE:
        return 7u;
    case TQEX_EOP_STRING_SUBSTR:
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
TQEX_SEM_HD inline Mask PropagateRowError(Mask pending, bool failed, uint8_t op, uint8_t dst,
                                         uint8_t s0, uint8_t s1, uint8_t s2,
                                         uint8_t chosen, uint8_t substr_mode = 0u) {
    const Mask bit = Mask(1) << dst;
    if (failed) return pending | bit;
    auto has = [&](uint8_t r) { return ((pending >> r) & Mask(1)) != 0u; };
    bool inherited;
    if (op == TQEX_EOP_CASE_WHEN || op == TQEX_EOP_COALESCE) {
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

} // namespace tqex_expr
