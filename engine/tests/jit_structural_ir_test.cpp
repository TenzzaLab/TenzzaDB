#include "expr/jit_codegen/cuda_hip_emitter.hpp"
#include "expr/jit_codegen/jit_cache.hpp"

#include "tenzza_expr_api.h"

#include <cassert>
#include <cstddef>
#include <iostream>

static_assert(TENZZA_EXPR_FLAG_USES_INT128 == (1u << 0));
static_assert(TENZZA_EXPR_FLAG_PRODUCES_VARCHAR == (1u << 1));
static_assert(TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS == (1u << 2));
static_assert((TENZZA_EXPR_FLAG_USES_INT128 & TENZZA_EXPR_FLAG_PRODUCES_VARCHAR) == 0u);
static_assert((TENZZA_EXPR_FLAG_USES_INT128 & TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS) == 0u);
static_assert((TENZZA_EXPR_FLAG_PRODUCES_VARCHAR & TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS) == 0u);
static_assert(sizeof(TenzzaExprProgramDesc) <= TENZZA_EXPR_MAX_PROGRAM_BYTES);
static_assert(offsetof(TenzzaExprProgramDesc, instructions) == 336u);

namespace {
using namespace tenzza::jit;

TenzzaExprProgramDesc Example() {
    TenzzaExprProgramDesc desc{};
    desc.num_inputs = 1;
    desc.num_instructions = 3;
    desc.max_live_regs = 3;
    desc.output_reg = 2;
    desc.output_dtype = TENZZA_DTYPE_I64;
    desc.instructions[0] = {TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64, 0, 0, 0, 0};
    desc.instructions[1] = {TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0, 0, 987654321, 0};
    desc.instructions[2] = {TENZZA_EOP_ADD, 2, 0, 1, 0, TENZZA_DTYPE_I64, 2, 0, 0, 0};
    return desc;
}

void CheckShape() {
    auto desc = Example();
    TenzzaColumnView column{};
    column.dtype = desc.output_dtype;
    StructuralJitProgram shape{};
    LiteralBindings slots{};
    auto lower = [&] { return Lower(desc, &column, 1, desc.output_dtype, shape, slots); };
    assert(lower());
    const Signature original = shape.signature;
    assert(slots.count == 1 && slots.words[0] == 987654321);
    assert(shape.instructions[1].const_slot_idx == 0 && !shape.instructions[1].imm_i64);
    CudaHipEmitter backend;
    const JitSourceEmitter &emitter = backend;
    std::string source, entry, error;
    assert(emitter.Emit(shape, source, entry, error));
    assert(entry.starts_with("tenzza_jit_k_") && source.find(entry) != std::string::npos);
    for (auto token : {"extern \"C\"", "__global__", "d_const_slots", "d_abort_flag", "atomic"})
        assert(source.find(token) != std::string::npos);
    for (auto token : {"987654321", "#include", "store_table_hash", "store_col_idx", "SELECT ", "WHERE "})
        assert(source.find(token) == std::string::npos);
    desc.instructions[1].imm_i64 = -91;
    desc.instructions[1].imm_u64 = 42;
    column.store_table_hash = 101;
    column.store_col_idx = 4;
    column.row_count = 900;
    assert(lower() && shape.signature == original && slots.words[0] == uint64_t(-91));
    std::string next_source, next_entry;
    assert(emitter.Emit(shape, next_source, next_entry, error));
    assert(source == next_source && entry == next_entry);
    column.has_nulls = 1;
    assert(lower() && shape.signature != original);
    column.has_nulls = 0;
    desc.instructions[2].opcode = TENZZA_EOP_MULTIPLY;
    assert(lower() && shape.signature != original);
    column.storage_kind = TENZZA_STORAGE_FIXED_COMP_REF;
    assert(!lower());
    column.storage_kind = TENZZA_STORAGE_FLAT;
    desc.instructions[1].result_type = TENZZA_DTYPE_VARCHAR;
    assert(!lower());
    desc.num_instructions = kSlots + 1;
    assert(!lower());
}

void CheckBindings() {
    auto desc = Example();
    desc.num_inputs = 0;
    desc.num_instructions = 2;
    desc.output_reg = 1;
    desc.output_dtype = TENZZA_DTYPE_I128;
    desc.instructions[0] = desc.instructions[1];
    desc.instructions[0].dst_reg = 0;
    desc.instructions[1].result_type = TENZZA_DTYPE_I128;
    StructuralJitProgram shape{};
    LiteralBindings slots{};
    auto lower = [&] { return Lower(desc, nullptr, 0, desc.output_dtype, shape, slots); };
    assert(lower());
    const auto original = shape.signature;
    desc.instructions[1].imm_u64 = UINT64_MAX;
    desc.instructions[1].imm_i64 = 18;
    assert(lower() && shape.signature == original && slots.count == 2 && slots.wide);
    assert(slots.words[1] == 18 && slots.words[kSlots + 1] == UINT64_MAX);
    assert(!shape.instructions[1].imm_u64 && !shape.instructions[1].imm_i64);
    desc.output_dtype = desc.instructions[1].result_type = TENZZA_DTYPE_I64;
    desc.instructions[1].opcode = TENZZA_EOP_ROUND;
    assert(lower());
    const auto rounded = shape.signature;
    desc.instructions[1].imm_i64 = -2;
    assert(lower() && shape.signature == rounded && slots.words[1] == uint64_t(-2));
}

void CheckLifetime() {
    LruCache<int, int> cache(2);
    cache.Put(1, std::make_shared<int>(11));
    cache.Put(2, std::make_shared<int>(22));
    auto active = cache.Get(1);
    std::weak_ptr<int> observed = active;
    auto retired = cache.Put(3, std::make_shared<int>(33));
    assert(*retired == 22 && cache.Size() == 2 && !cache.Get(2));
    cache.Put(4, std::make_shared<int>(44));
    assert(!cache.Get(1) && !observed.expired());
    cache.Clear();
    assert(!cache.Size() && *active == 11);
    active.reset();
    assert(observed.expired());
}
}

int main() {
    CheckShape();
    CheckBindings();
    CheckLifetime();
    std::cout << "PASS: structural signatures, literal bindings, kernel source and LRU lifetime\n";
}
