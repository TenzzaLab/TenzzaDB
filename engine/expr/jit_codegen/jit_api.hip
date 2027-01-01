// SPDX-License-Identifier: Apache-2.0
// Public C ABI entrypoints for StageIR Expression JIT + EXPR_PROJECT GPU executor.
// Exports: tenzza_expr_jit_compute_signature, tenzza_expr_jit_eval,
//          tenzza_expr_jit_stats, tenzza_expr_jit_clear_cache,
//          tenzza_stage_exec_{post_agg_topk,hash_build,multi_sink}.
// Detached from legacy structural_ir / jit_cache / cuda_hip_emitter / fused_agg_jit.

#include "expr/expr_bytecode_vm.hpp"
#include "expr/jit_codegen/jit_disk_cache.hpp"
#include "expr/jit_codegen/rtc_loader.hpp"
#include "expr/jit_codegen/stage_ir.hpp"
#include "expr/jit_codegen/stage_launch_gpu.hpp"
#include "expr/jit_codegen/stage_runtime.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/runtime_policy.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace tenzza::jit {

bool BindDevice(int device) {
    return hipSetDevice(device) == hipSuccess && hipFree(nullptr) == hipSuccess;
}

namespace {

constexpr uint32_t kExprBlockThreads = 256u;
constexpr size_t kExprAlign = 256u;

inline size_t AlignUp(size_t n) noexcept { return (n + kExprAlign - 1u) & ~(kExprAlign - 1u); }

inline bool HipFail(hipError_t e) noexcept {
    if (e == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline bool IsScalarExprDType(int32_t dt) noexcept {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL) || dt == TENZZA_DTYPE_I128;
}

struct RestoreDev {
    int prev = -1;
    bool restore = false;
    ~RestoreDev() {
        if (restore) (void)hipSetDevice(prev);
    }
};

} // namespace

int32_t TryRunStageExprProject(const TenzzaExprProgramDesc *program,
                               const TenzzaColumnView *inputs,
                               uint32_t num_inputs,
                               const uint64_t *d_in_filter_bits_or_null,
                               const uint8_t *d_string_preds_or_null,
                               uint32_t num_string_preds,
                               bool block_for_compile,
                               TenzzaColumnView *dst_out,
                               int32_t device_id,
                               bool enforce_row_floors) {
    if (!program || !dst_out || (num_inputs > 0u && !inputs) || device_id < 0) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    int dev_count = 0;
    if (HipFail(hipGetDeviceCount(&dev_count)) || device_id >= dev_count) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (tenzza::runtime::IsSpecializationsDisabledEffective(program) || !RtcAvailable()) {
        return TENZZA_EXPR_JIT_UNAVAILABLE;
    }
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT || dst_out->d_indexed_row_ids != nullptr ||
        !IsScalarExprDType(dst_out->dtype) ||
        !IsScalarExprDType(static_cast<int32_t>(program->output_dtype)) ||
        program->collation_is_non_binary != 0u) {
        return TENZZA_EXPR_JIT_UNAVAILABLE;
    }

    expr::ExprProgramMeta meta{};
    uint64_t rows = 0ULL;
    const int32_t status = expr::ValidateAndAnalyzeProgram(
        program, inputs, num_inputs, d_string_preds_or_null, num_string_preds, dst_out,
        expr::kExprE4MaxRegs, /*allow_int128=*/true, meta, rows);
    if (status == TENZZA_EXPR_ERR_UNSUPPORTED) return TENZZA_EXPR_JIT_UNAVAILABLE;
    if (status != TENZZA_EXPR_OK) return status;
    if (rows > 0ULL && !dst_out->d_data) return TENZZA_EXPR_JIT_UNAVAILABLE;
    const bool effective_block = block_for_compile || ShouldBlockStageCompile();
    if (enforce_row_floors && !effective_block && rows < StageMinRowsThreshold()) {
        return TENZZA_EXPR_JIT_UNAVAILABLE;
    }

    for (uint32_t i = 0u; i < num_inputs; ++i) {
        if (dst_out->d_valid_bits != nullptr && dst_out->d_valid_bits == inputs[i].d_valid_bits) {
            return TENZZA_EXPR_JIT_UNAVAILABLE;
        }
    }

    StageGpuColTable col_tbl{};
    col_tbl.row_count = rows;
    col_tbl.device_id = device_id;
    std::vector<uint32_t> col_map;
    if (!col_tbl.ResolveProgramInputs(*program, inputs, num_inputs, col_map)) {
        return TENZZA_EXPR_JIT_UNAVAILABLE;
    }

    StageBuiltPlan built{};
    std::string err;
    if (!BuildExprProjectStage(*program, col_tbl.host_inputs, col_map, dst_out->dtype,
                               d_in_filter_bits_or_null != nullptr, built, err)) {
        return TENZZA_EXPR_JIT_UNAVAILABLE;
    }

    std::string arch;
#ifdef TENZZA_GPU_BACKEND_ROCM
    hipDeviceProp_t prop{};
    if (HipFail(hipGetDeviceProperties(&prop, device_id))) return TENZZA_EXPR_JIT_UNAVAILABLE;
    arch = prop.gcnArchName;
#endif

    std::shared_ptr<CompiledJitModule> module;
    const bool allow_enqueue =
        !enforce_row_floors || effective_block || (rows >= StageColdCompileMinRowsThreshold());
    const StageCacheStatus cst = AcquireStageModule(
        built.canonical_ir, built.signature, device_id, arch, effective_block, module,
        true, allow_enqueue);
    if (cst == StageCacheStatus::MISS_ENQUEUED) return TENZZA_EXPR_JIT_MISS_ENQUEUED;
    if (cst == StageCacheStatus::COMPILE_FAILED) return TENZZA_EXPR_JIT_COMPILE_FAILED;
    if (!StageCacheStatusHasModule(cst) || !module) return TENZZA_EXPR_JIT_UNAVAILABLE;

    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    if (rows == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        return TENZZA_EXPR_JIT_HIT_EXECUTED;
    }

    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (HipFail(hipSetDevice(device_id))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    RestoreDev restore_dev{prev_dev, prev_dev >= 0 && prev_dev != device_id};

    StageKernelColsHost h_kcols{};
    col_tbl.PopulateKernelColsHost(built, h_kcols);

    const size_t kcols_bytes = StageKernelColsStageBytes(h_kcols);
    const size_t const_bytes = std::max<size_t>(1u, built.bindings.words.size()) * sizeof(uint64_t);
    const size_t stage_bytes = kcols_bytes + AlignUp(const_bytes) +
                               AlignUp(sizeof(StageProjectOutArg)) + kExprAlign;
    const size_t host_bytes = std::max<size_t>(4096u, stage_bytes + kExprAlign);

    tenzza::runtime::DefaultStreamFence fence;
    auto lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, stage_bytes, device_id);
    if (!lease || !lease.Ensure(stage_bytes, host_bytes, device_id)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = lease.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    uint8_t *d_base = lease.d_base();
    const size_t d_cap = lease.d_cap();
    size_t d_off = 0u;
    uint8_t *h_stage = lease.h_meta();
    size_t h_off = 0u;
    StageKernelCols *d_kcols = nullptr;
    if (!StageKernelColsUploadAsync(h_kcols, d_base, d_cap, d_off, h_stage, h_off,
                                    static_cast<void *>(stream), d_kcols)) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    auto alloc_dev = [&](size_t bytes) -> uint8_t * {
        const size_t need = AlignUp(bytes);
        if (need > d_cap - d_off) return nullptr;
        uint8_t *p = d_base + d_off;
        d_off += need;
        return p;
    };
    auto *d_consts = reinterpret_cast<uint64_t *>(alloc_dev(const_bytes));
    auto *d_outs = reinterpret_cast<StageProjectOutArg *>(alloc_dev(sizeof(StageProjectOutArg)));
    auto *d_flags = reinterpret_cast<uint32_t *>(alloc_dev(sizeof(uint32_t) * 4u));
    if (!d_consts || !d_outs || !d_flags) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

    const size_t off_consts = h_off;
    const size_t off_outs = off_consts + AlignUp(const_bytes);
    const size_t off_flags = off_outs + AlignUp(sizeof(StageProjectOutArg));
    if (!built.bindings.words.empty()) {
        std::memcpy(h_stage + off_consts, built.bindings.words.data(),
                    built.bindings.words.size() * sizeof(uint64_t));
    } else {
        std::memset(h_stage + off_consts, 0, sizeof(uint64_t));
    }
    StageProjectOutArg h_out{dst_out->d_data, dst_out->d_valid_bits, nullptr};
    std::memcpy(h_stage + off_outs, &h_out, sizeof(StageProjectOutArg));

    if (HipFail(hipMemcpyAsync(d_consts, h_stage + off_consts, const_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_outs, h_stage + off_outs, sizeof(StageProjectOutArg), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint32_t hw_cap = std::max<uint32_t>(256u, prof.multiprocessor_count * 8u);
    const uint64_t blocks = (rows + kExprBlockThreads - 1ULL) / kExprBlockThreads;
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>(hw_cap, std::max<uint64_t>(1ULL, blocks)));
    const uint64_t *d_in_filt = d_in_filter_bits_or_null;
    uint64_t num_rows_arg = rows;
    double *d_dual_sum = nullptr;
    const uint32_t *d_abort_flag =
        const_cast<const uint32_t *>(tenzza::runtime::GetActiveThreadCancelFlag());
    const uint8_t *d_spreds = d_string_preds_or_null;
    void *kargs[] = {&d_kcols, &d_consts, &d_in_filt, &num_rows_arg, &d_outs,
                     &d_dual_sum, &d_flags, &d_abort_flag, &d_spreds};

    uint32_t h_flags[3]{};
    const bool launched = module->Launch(grid, kExprBlockThreads, stream, kargs);
    const bool copied = launched &&
                        !HipFail(hipMemcpyAsync(h_stage + off_flags, d_flags, sizeof(h_flags),
                                                hipMemcpyDeviceToHost, stream));
    const hipError_t sync_err = hipStreamSynchronize(stream);
    if (!copied || sync_err != hipSuccess || tenzza::runtime::IsActiveThreadCancelled()) {
        (void)hipGetLastError();
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(h_flags, h_stage + off_flags, sizeof(h_flags));
    if (h_flags[1] != 0u) return TENZZA_EXPR_JIT_UNAVAILABLE;
    if (h_flags[0] != 0u) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    dst_out->row_count = rows;
    dst_out->has_nulls = (h_flags[2] != 0u) ? 1u : 0u;
    return TENZZA_EXPR_JIT_HIT_EXECUTED;
}

} // namespace tenzza::jit

extern "C" int32_t tenzza_expr_jit_compute_signature(const TenzzaExprProgramDesc *program,
                                                     const TenzzaColumnView *inputs,
                                                     uint32_t count,
                                                     int32_t dtype,
                                                     uint64_t *lo,
                                                     uint64_t *hi) try {
    if (!program || !lo || !hi || (count > 0u && !inputs)) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (program->collation_is_non_binary != 0u || !tenzza::jit::IsScalarExprDType(dtype) ||
        dtype != static_cast<int32_t>(program->output_dtype) || program->num_inputs > count ||
        program->num_instructions == 0u ||
        program->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) {
        return TENZZA_EXPR_JIT_UNAVAILABLE;
    }
    std::vector<uint8_t> referenced(count, 0u);
    for (uint16_t pc = 0u; pc < program->num_instructions; ++pc) {
        const auto &ins = program->instructions[pc];
        if (ins.opcode != TENZZA_EOP_COLUMN) continue;
        if (ins.src0_reg >= count) return TENZZA_EXPR_JIT_UNAVAILABLE;
        referenced[ins.src0_reg] = 1u;
    }
    std::vector<tenzza::jit::StageResolvedInput> resolved;
    resolved.reserve(std::min<uint32_t>(count, tenzza::jit::kStageMaxActiveCols));
    std::vector<uint32_t> col_map(count, UINT32_MAX);
    for (uint32_t i = 0u; i < count; ++i) {
        if (referenced[i] == 0u) continue;
        if (resolved.size() >= tenzza::jit::kStageMaxActiveCols) {
            return TENZZA_EXPR_JIT_UNAVAILABLE;
        }
        const auto &v = inputs[i];
        if (!tenzza::jit::IsScalarExprDType(v.dtype) || v.d_indexed_row_ids != nullptr) {
            return TENZZA_EXPR_JIT_UNAVAILABLE;
        }
        if (v.storage_kind != TENZZA_STORAGE_FLAT &&
            v.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) {
            return TENZZA_EXPR_JIT_UNAVAILABLE;
        }
        if (v.dtype == TENZZA_DTYPE_I128 && v.storage_kind != TENZZA_STORAGE_FLAT) {
            return TENZZA_EXPR_JIT_UNAVAILABLE;
        }
        tenzza::jit::StageResolvedInput ri{};
        ri.col.dtype = v.dtype;
        ri.col.source_kind =
            (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF)
                ? tenzza::jit::StageSourceKind::FIXED_COMP_REF
                : tenzza::jit::StageSourceKind::FLAT;
        ri.col.has_nulls = (v.has_nulls != 0u) ? 1u : 0u;
        col_map[i] = static_cast<uint32_t>(resolved.size());
        resolved.push_back(ri);
    }
    tenzza::jit::StageBuiltPlan built{};
    std::string err;
    if (!tenzza::jit::BuildExprProjectStage(*program, resolved, col_map, dtype, false, built, err)) {
        return TENZZA_EXPR_JIT_UNAVAILABLE;
    }
    *lo = built.signature.lo;
    *hi = built.signature.hi;
    return TENZZA_EXPR_OK;
} catch (...) {
    return TENZZA_EXPR_JIT_UNAVAILABLE;
}

extern "C" int32_t tenzza_expr_jit_eval(const TenzzaExprProgramDesc *program,
                                        const TenzzaColumnView *inputs,
                                        uint32_t count,
                                        const uint8_t *predicates,
                                        uint32_t num_preds,
                                        uint8_t block,
                                        TenzzaColumnView *output,
                                        int32_t device) try {
    // Explicit C ABI E5 entrypoint preserves frozen contract (block=0 -> MISS_ENQUEUED at
    // any row count; automatic SQL fast-path callers in tiny_alu.hip use default
    // enforce_row_floors=true for the 4K hit / 64K cold async-compile floor).
    return tenzza::jit::TryRunStageExprProject(program, inputs, count, nullptr, predicates,
                                               num_preds, block != 0u, output, device,
                                               /*enforce_row_floors=*/false);
} catch (...) {
    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
}

extern "C" int32_t tenzza_expr_jit_stats(TenzzaExprJitStats *stats) {
    if (!stats) return TENZZA_EXPR_ERR_INVALID_ARG;
    tenzza::jit::GetStageJitStats(*stats);
    return TENZZA_EXPR_OK;
}

extern "C" void tenzza_expr_jit_clear_cache() {
    tenzza::jit::ClearStageRuntimeCache(tenzza::jit::ShouldClearJitDiskCacheOnClearCall());
}

#ifndef TENZZA_INTERNAL_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define TENZZA_INTERNAL_EXPORT __attribute__((visibility("default")))
#else
#define TENZZA_INTERNAL_EXPORT
#endif
#endif

namespace {
template <typename ResultT>
inline int32_t FailClosedStageExec(const void *desc, ResultT *result_out) {
    if (result_out != nullptr) {
        std::memset(result_out, 0, sizeof(*result_out));
        result_out->struct_size = static_cast<uint32_t>(sizeof(*result_out));
    }
    if (desc == nullptr || result_out == nullptr) {
        if (result_out != nullptr) result_out->status = TENZZA_EXPR_ERR_INVALID_ARG;
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    result_out->status = TENZZA_EXPR_ERR_UNSUPPORTED;
    return TENZZA_EXPR_ERR_UNSUPPORTED;
}
} // namespace

extern "C" {

TENZZA_INTERNAL_EXPORT int32_t tenzza_stage_exec_post_agg_topk(
    const TenzzaStagePostAggTopkDesc *desc,
    TenzzaStagePostAggTopkResult *result_out) {
    return FailClosedStageExec(desc, result_out);
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_stage_exec_hash_build(
    const TenzzaStageHashBuildDesc *desc,
    TenzzaStageHashBuildResult *result_out) {
    return FailClosedStageExec(desc, result_out);
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_stage_exec_multi_sink(
    const TenzzaStageMultiSinkDesc *desc,
    TenzzaStageMultiSinkResult *result_out) {
    return FailClosedStageExec(desc, result_out);
}

} // extern "C"
