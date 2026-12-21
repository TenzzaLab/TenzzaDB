#pragma once

#include "tenzza_expr_api.h"
#include <cstdint>
#include <string>

namespace tenzza::jit {

inline constexpr unsigned kMaxInputs = 64;
inline constexpr unsigned kSlots = TENZZA_EXPR_MAX_INSTRUCTIONS;

struct Signature {
    uint64_t lo, hi;
    bool operator==(const Signature &) const = default;
};

struct StructuralInput {
    int32_t dtype, storage_kind;
    uint8_t has_nulls;
};

struct StructuralInstruction {
    uint8_t opcode, dst_reg, src0_reg, src1_reg, src2_reg, result_type, flags, aux_u8;
    uint8_t const_slot_idx;
    int64_t imm_i64;
    uint64_t imm_u64;
};

struct StructuralJitProgram {
    Signature signature;
    uint16_t num_instructions;
    uint8_t output_reg, output_dtype, num_inputs;
    StructuralInput inputs[kMaxInputs];
    StructuralInstruction instructions[kSlots];
};

struct LiteralBindings {
    uint64_t words[2 * kSlots];
    unsigned count;
    bool wide;
};

bool Lower(const TenzzaExprProgramDesc &program, const TenzzaColumnView *inputs,
           uint32_t count, int32_t output, StructuralJitProgram &shape, LiteralBindings &bindings);

class JitSourceEmitter {
public:
    virtual ~JitSourceEmitter() = default;
    virtual bool Emit(const StructuralJitProgram &, std::string &source, std::string &entry,
                      std::string &error) const = 0;
};

}
