#include "runtime/gpu_compat.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "expr/expr_bytecode_vm.hpp"
#include "cuda_hip_emitter.hpp"
#include "jit_cache.hpp"
#include "rtc_loader.hpp"
#include "structural_ir.hpp"

#include <algorithm>
#include <cstring>

namespace tenzza::jit {

bool BindDevice(int device) {
    return hipSetDevice(device) == hipSuccess && hipFree(nullptr) == hipSuccess;
}

namespace {
struct KernelInputs {
    const void *data[kMaxInputs];
    const uint64_t *valid[kMaxInputs];
};

bool FenceInputs(hipStream_t stream) {
    hipEvent_t event = nullptr;
    if (hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess) return false;
    const bool ordered = hipEventRecord(event, nullptr) == hipSuccess &&
                         hipStreamWaitEvent(stream, event, 0u) == hipSuccess;
    return hipEventDestroy(event) == hipSuccess && ordered;
}

int Execute(const CompiledJitModule &module, KernelInputs &columns, const LiteralBindings &bindings,
            uint64_t rows, TenzzaColumnView &output, const uint8_t *predicates, int device) {
    if (runtime::IsActiveThreadCancelled()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    if (!rows) {
        output.row_count = 0;
        output.has_nulls = 0;
        return TENZZA_EXPR_OK;
    }
    if (hipSetDevice(device) != hipSuccess) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    const size_t slot_bytes = (bindings.count + (bindings.wide ? kSlots : 0)) * sizeof(uint64_t);
    int flags[2]{};
    const size_t bytes = slot_bytes + sizeof(flags);
    auto lease = runtime::arena_pool::ArenaPool().Acquire(runtime::arena_pool::ExecLane::FAST, bytes, device);
    if (!lease || !lease.Ensure(bytes, bytes, device)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    auto stream = lease.stream();
    if (!FenceInputs(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    auto host = lease.h_meta();
    auto slots = lease.d_base();
    auto errors = slots + slot_bytes;
    std::memcpy(host, bindings.words, slot_bytes);
    std::memcpy(host + slot_bytes, flags, sizeof(flags));
    auto abort_flag = runtime::GetActiveThreadCancelFlag();
    void *args[] = {&columns, &slots, &rows, &output.d_data, &output.d_valid_bits,
                    &errors, &abort_flag, &predicates};
    constexpr unsigned block = 256;
    const auto grid = static_cast<unsigned>(std::min<uint64_t>((rows - 1) / block + 1, 65535));
    const auto mask_bytes = ((rows - 1) / 64 + 1) * sizeof(uint64_t);
    const bool submitted = hipMemcpyAsync(slots, host, bytes, hipMemcpyHostToDevice, stream) == hipSuccess &&
        (!output.d_valid_bits || hipMemsetAsync(output.d_valid_bits, 0, mask_bytes, stream) == hipSuccess) &&
        module.Launch(grid, block, stream, args) &&
        hipMemcpyAsync(host + slot_bytes, errors, sizeof(flags), hipMemcpyDeviceToHost, stream) == hipSuccess;
    if (hipStreamSynchronize(stream) != hipSuccess || !submitted || runtime::IsActiveThreadCancelled())
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    std::memcpy(flags, host + slot_bytes, sizeof(flags));
    if (flags[0]) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    output.row_count = rows;
    output.has_nulls = flags[1] != 0;
    return TENZZA_EXPR_OK;
}
}
}

extern "C" int32_t tenzza_expr_jit_compute_signature(const TenzzaExprProgramDesc *program,
    const TenzzaColumnView *inputs, uint32_t count, int32_t dtype, uint64_t *lo, uint64_t *hi) {
    if (!program || !lo || !hi || (count && !inputs)) return TENZZA_EXPR_ERR_INVALID_ARG;
    tenzza::jit::StructuralJitProgram shape;
    tenzza::jit::LiteralBindings bindings;
    if (!tenzza::jit::Lower(*program, inputs, count, dtype, shape, bindings)) return TENZZA_EXPR_JIT_UNAVAILABLE;
    *lo = shape.signature.lo;
    *hi = shape.signature.hi;
    return TENZZA_EXPR_OK;
}

extern "C" int32_t tenzza_expr_jit_eval(const TenzzaExprProgramDesc *program,
    const TenzzaColumnView *inputs, uint32_t count, const uint8_t *predicates, uint32_t num_preds,
    uint8_t block, TenzzaColumnView *output, int32_t device) try {
    using namespace tenzza;
    if (!program || !output || (count && !inputs) || device < 0) return TENZZA_EXPR_ERR_INVALID_ARG;
    jit::StructuralJitProgram shape;
    jit::LiteralBindings bindings;
    if (!jit::Lower(*program, inputs, count, output->dtype, shape, bindings)) return TENZZA_EXPR_JIT_UNAVAILABLE;
    expr::ExprProgramMeta meta{};
    uint64_t rows = 0;
    const int status = expr::ValidateAndAnalyzeProgram(program, inputs, count, predicates, num_preds,
        output, expr::kExprE4MaxRegs, true, meta, rows);
    if (status == TENZZA_EXPR_ERR_UNSUPPORTED) return TENZZA_EXPR_JIT_UNAVAILABLE;
    if (status) return status;
    if ((rows && !output->d_data) || !jit::CudaHipEmitter{}.Eligible(shape))
        return TENZZA_EXPR_JIT_UNAVAILABLE;
    jit::KernelInputs columns{};
    for (unsigned index = 0; index < count; ++index) {
        if (output->d_valid_bits && output->d_valid_bits == inputs[index].d_valid_bits)
            return TENZZA_EXPR_JIT_UNAVAILABLE;
        columns.data[index] = inputs[index].d_data;
        columns.valid[index] = inputs[index].d_valid_bits;
    }
    std::string arch;
#ifdef TENZZA_GPU_BACKEND_ROCM
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, device) != hipSuccess) return TENZZA_EXPR_JIT_UNAVAILABLE;
    arch = properties.gcnArchName;
#endif
    jit::JitModuleHandle module;
    const int acquired = jit::Acquire(shape, device, arch, block != 0, module);
    if (acquired) return acquired;
    return jit::Execute(*module, columns, bindings, rows, *output, predicates, device);
} catch (...) {
    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
}

extern "C" int32_t tenzza_expr_jit_stats(TenzzaExprJitStats *stats) {
    if (!stats) return TENZZA_EXPR_ERR_INVALID_ARG;
    tenzza::jit::CacheStats(*stats);
    return TENZZA_EXPR_OK;
}

extern "C" void tenzza_expr_jit_clear_cache() {
    tenzza::jit::ClearCache();
}
