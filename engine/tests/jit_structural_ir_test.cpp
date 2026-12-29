#include "expr/jit_codegen/cuda_hip_emitter.hpp"
#include "expr/jit_codegen/jit_cache.hpp"
#include "runtime/workspace_policy.hpp"

#include "tenzza_expr_api.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>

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

void CheckDynamicPoolLimits() {
    using tenzza::runtime::workspace::ComputeDynamicPoolLimits;
    using tenzza::runtime::workspace::MiB;
    constexpr uint64_t GiB = 1024ULL * MiB;

    // 1. Backwards-compatible 6-arg call on 24 GiB dedicated GPU.
    {
        const auto lim = ComputeDynamicPoolLimits(24ULL * GiB, 0ULL, 5ULL * GiB, 0ULL, 0ULL, 0ULL);
        assert(lim.max_cache_bytes == 4ULL * GiB);
        assert(lim.max_cache_bytes >= lim.warm_floor_bytes);
        assert(lim.max_block_bytes <= lim.max_cache_bytes);
    }

    // 2. 24 GiB WDDM/WSL2 host with 5.5 GiB external VRAM: keep cache ~3.0-3.5 GiB and total
    //    store (5 GiB) + cache + external (5.5 GiB) comfortably below 16 GiB WDDM wall.
    {
        const uint64_t ext = (55ULL * GiB) / 10ULL;
        const uint64_t store = 5ULL * GiB;
        const auto lim = ComputeDynamicPoolLimits(24ULL * GiB, 0ULL, store, 0ULL, 0ULL, 0ULL, ext);
        assert(lim.max_cache_bytes >= 3ULL * GiB);
        assert(lim.max_cache_bytes <= (36ULL * GiB) / 10ULL);
        assert(store + lim.max_cache_bytes + ext < 15ULL * GiB);
        assert(lim.soft_vram_ceiling < 14ULL * GiB);
        assert(lim.phys_vram_ceiling <= (145ULL * GiB) / 10ULL);
        assert(lim.max_cache_bytes >= lim.warm_floor_bytes);
        assert(lim.max_block_bytes <= lim.max_cache_bytes);
    }

    // 3. 24 GiB dedicated Linux host with 0.5 GiB external VRAM stays at 4.0 GiB.
    {
        const auto lim =
            ComputeDynamicPoolLimits(24ULL * GiB, 0ULL, 5ULL * GiB, 0ULL, 0ULL, 0ULL, 512ULL * MiB);
        assert(lim.max_cache_bytes == 4ULL * GiB);
    }

    // 4. 80 GiB GPU stays capped <= 4.0 GiB unless TENZZA_POOL_MAX_MB overrides it.
    {
        const auto lim =
            ComputeDynamicPoolLimits(80ULL * GiB, 0ULL, 10ULL * GiB, 0ULL, 0ULL, 0ULL, 512ULL * MiB);
        assert(lim.max_cache_bytes == 4ULL * GiB);
        const auto ovr =
            ComputeDynamicPoolLimits(80ULL * GiB, 0ULL, 10ULL * GiB, 0ULL, 8ULL * GiB, 0ULL, 512ULL * MiB);
        assert(ovr.max_cache_bytes == 8ULL * GiB);
    }

    // 5. Small GPUs, explicit budgets, and extreme external pressure never underflow.
    for (uint64_t cap : {1ULL * GiB, 2ULL * GiB, 4ULL * GiB}) {
        const auto lim = ComputeDynamicPoolLimits(cap, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL);
        assert(lim.max_cache_bytes >= lim.warm_floor_bytes);
        assert(lim.max_block_bytes <= lim.max_cache_bytes);
        const auto exp = ComputeDynamicPoolLimits(24ULL * GiB, cap, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL);
        assert(exp.soft_vram_ceiling <= cap);
        assert(exp.max_cache_bytes <= std::max<uint64_t>(exp.warm_floor_bytes, cap / 2ULL));
    }
    {
        const auto extreme =
            ComputeDynamicPoolLimits(24ULL * GiB, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 24ULL * GiB);
        assert(extreme.soft_vram_ceiling == 0ULL);
        assert(extreme.warm_floor_bytes == 0ULL);
        assert(extreme.max_cache_bytes == 0ULL);
        assert(extreme.max_block_bytes == 0ULL);
    }
}
}

int main() {
    CheckShape();
    CheckBindings();
    CheckLifetime();
    CheckDynamicPoolLimits();
    std::cout << "PASS: structural signatures, literal bindings, kernel source, LRU & pool limits\n";
}
