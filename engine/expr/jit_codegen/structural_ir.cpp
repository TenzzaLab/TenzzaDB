#include "structural_ir.hpp"

namespace tenzza::jit {
namespace {
class Fnv128 {
    using Word = unsigned __int128;
    Word state = (Word{0x6c62272e07bb0142ULL} << 64) | 0x62b821756295c58dULL;
public:
    void Byte(uint8_t byte) {
        state = (state ^ byte) * ((Word{1} << 88) | 0x13bu);
    }
    void Metadata(uint64_t value) {
        for (unsigned shift = 0; shift < 64; shift += 8) Byte(value >> shift);
    }
    Signature Finish() const {
        return {static_cast<uint64_t>(state), static_cast<uint64_t>(state >> 64)};
    }
};

bool Scalar(int32_t type) {
    return (type >= TENZZA_DTYPE_I8 && type <= TENZZA_DTYPE_BOOL) || type == TENZZA_DTYPE_I128;
}
}

bool Lower(const TenzzaExprProgramDesc &program, const TenzzaColumnView *inputs,
           uint32_t count, int32_t output, StructuralJitProgram &shape, LiteralBindings &bindings) {
    if (count > kMaxInputs || (count && !inputs) || program.num_inputs > count ||
        !program.num_instructions || program.num_instructions > kSlots ||
        program.output_reg >= 64 || program.max_live_regs > 64 || program.collation_is_non_binary ||
        !Scalar(output) || output != program.output_dtype) return false;
    shape = {};
    bindings = {};
    shape.num_inputs = count;
    shape.num_instructions = program.num_instructions;
    shape.output_reg = program.output_reg;
    shape.output_dtype = output;
    Fnv128 hash;
    hash.Byte(shape.num_inputs);
    hash.Byte(shape.num_instructions);
    hash.Byte(shape.output_reg);
    hash.Byte(shape.output_dtype);
    for (unsigned index = 0; index < count; ++index) {
        const auto &view = inputs[index];
        if (!Scalar(view.dtype) || view.storage_kind != TENZZA_STORAGE_FLAT || view.d_indexed_row_ids != nullptr) return false;
        shape.inputs[index] = {view.dtype, view.storage_kind, uint8_t(view.has_nulls != 0)};
        hash.Byte(view.dtype);
        hash.Byte(view.storage_kind);
        hash.Byte(shape.inputs[index].has_nulls);
    }
    int result = -1;
    for (unsigned pc = 0; pc < program.num_instructions; ++pc) {
        const auto &op = program.instructions[pc];
        if (op.dst_reg >= 64 || !Scalar(op.result_type) || !op.opcode ||
            op.opcode > TENZZA_EOP_DECIMAL128_DIV || op.opcode == TENZZA_EOP_STRING_SUBSTR ||
            op.opcode == TENZZA_EOP_STRING_SLICE_LIT ||
            (op.opcode == TENZZA_EOP_DECIMAL128_DIV && op.result_type == TENZZA_DTYPE_F64) ||
            ((op.opcode == TENZZA_EOP_ADD || op.opcode == TENZZA_EOP_SUBTRACT) && op.aux_u8 != 0u)) {
            return false;
        }
        if (op.opcode == TENZZA_EOP_COLUMN && (op.src0_reg >= count ||
            inputs[op.src0_reg].dtype != op.result_type)) return false;
        if (op.dst_reg == program.output_reg) result = op.result_type;
        auto &ins = shape.instructions[pc];
        ins = {op.opcode, op.dst_reg, op.src0_reg, op.src1_reg, op.src2_reg,
               op.result_type, op.flags, op.aux_u8, UINT8_MAX, 0, 0};
        hash.Byte(ins.opcode);
        hash.Byte(ins.dst_reg);
        hash.Byte(ins.src0_reg);
        hash.Byte(ins.src1_reg);
        hash.Byte(ins.src2_reg);
        hash.Byte(ins.result_type);
        hash.Byte(ins.flags);
        hash.Byte(ins.aux_u8);
        switch (op.opcode) {
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST:
            ins.imm_u64 = op.imm_u64;
            hash.Metadata(ins.imm_u64);
            break;
        case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY:
        case TENZZA_EOP_DECIMAL128_ADD:
        case TENZZA_EOP_DECIMAL128_SUB:
        case TENZZA_EOP_DECIMAL128_MUL:
        case TENZZA_EOP_DECIMAL_DIV:
        case TENZZA_EOP_DECIMAL128_DIV:
            ins.imm_i64 = op.imm_i64;
            hash.Metadata(ins.imm_i64);
            break;
        case TENZZA_EOP_DECIMAL_ROUND:
        case TENZZA_EOP_DECIMAL_TRUNC:
            ins.imm_u64 = op.imm_u64;
            hash.Metadata(ins.imm_u64);
            [[fallthrough]];
        case TENZZA_EOP_ROUND:
        case TENZZA_EOP_ADD_MONTHS_INTERVAL:
        case TENZZA_EOP_CONSTANT:
            ins.const_slot_idx = bindings.count++;
            hash.Byte(ins.const_slot_idx);
            bindings.words[ins.const_slot_idx] = static_cast<uint64_t>(op.imm_i64);
            if (op.opcode == TENZZA_EOP_CONSTANT && op.result_type == TENZZA_DTYPE_I128) {
                bindings.wide = true;
                bindings.words[kSlots + ins.const_slot_idx] = op.imm_u64;
            }
            break;
        default: break;
        }
    }
    shape.signature = hash.Finish();
    return result == output;
}
}
