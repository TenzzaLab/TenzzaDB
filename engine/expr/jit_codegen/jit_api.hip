// SPDX-License-Identifier: Apache-2.0
// Public C ABI entrypoints for StageIR Expression JIT + EXPR_PROJECT GPU executor
// + Additive StageIR SQL Fusion (PostAggTopK, HashBuild, MultiSink).
#include "common/semantics/duckdb_semantics.hpp"
#include "expr/expr_bytecode_vm.hpp"
#include "expr/jit_codegen/fused_agg_finalize.hpp"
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
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_sort_api.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace tenzza::jit {

bool BindDevice(int device) { return hipSetDevice(device) == hipSuccess && hipFree(nullptr) == hipSuccess; }

namespace {
constexpr uint32_t kExprBlockThreads = 256u;
constexpr size_t kExprAlign = 256u;
inline size_t AlignUp(size_t n) noexcept { return (n + kExprAlign - 1u) & ~(kExprAlign - 1u); }
inline bool HipFail(hipError_t e) noexcept { if (e == hipSuccess) return false; (void)hipGetLastError(); return true; }
inline bool IsScalarExprDType(int32_t dt) noexcept { return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL) || dt == TENZZA_DTYPE_I128; }
struct RestoreDev { int prev = -1; bool restore = false; ~RestoreDev() { if (restore) (void)hipSetDevice(prev); } };
} // namespace

int32_t TryRunStageExprProject(const TenzzaExprProgramDesc *program, const TenzzaColumnView *inputs, uint32_t num_inputs,
                               const uint64_t *d_in_filter_bits_or_null, const uint8_t *d_string_preds_or_null, uint32_t num_string_preds,
                               bool block_for_compile, TenzzaColumnView *dst_out, int32_t device_id, bool enforce_row_floors) {
    if (!program || !dst_out || (num_inputs > 0u && !inputs) || device_id < 0) return TENZZA_EXPR_ERR_INVALID_ARG;
    int dev_count = 0; if (HipFail(hipGetDeviceCount(&dev_count)) || device_id >= dev_count) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (tenzza::runtime::IsSpecializationsDisabledEffective(program) || !RtcAvailable()) return TENZZA_EXPR_JIT_UNAVAILABLE;
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT || dst_out->d_indexed_row_ids || !IsScalarExprDType(dst_out->dtype) ||
        !IsScalarExprDType(static_cast<int32_t>(program->output_dtype)) || program->collation_is_non_binary) return TENZZA_EXPR_JIT_UNAVAILABLE;
    expr::ExprProgramMeta meta{}; uint64_t rows = 0ULL;
    const int32_t status = expr::ValidateAndAnalyzeProgram(program, inputs, num_inputs, d_string_preds_or_null, num_string_preds, dst_out, expr::kExprE4MaxRegs, true, meta, rows);
    if (status == TENZZA_EXPR_ERR_UNSUPPORTED) return TENZZA_EXPR_JIT_UNAVAILABLE;
    if (status != TENZZA_EXPR_OK) return status;
    if (rows && !dst_out->d_data) return TENZZA_EXPR_JIT_UNAVAILABLE;
    const bool effective_block = block_for_compile || ShouldBlockStageCompile();
    if (enforce_row_floors && !effective_block && rows < StageMinRowsThreshold()) return TENZZA_EXPR_JIT_UNAVAILABLE;
    for (uint32_t i = 0u; i < num_inputs; ++i)
        if (dst_out->d_valid_bits && dst_out->d_valid_bits == inputs[i].d_valid_bits) return TENZZA_EXPR_JIT_UNAVAILABLE;
    StageGpuColTable col_tbl{}; col_tbl.row_count = rows; col_tbl.device_id = device_id; std::vector<uint32_t> col_map;
    if (!col_tbl.ResolveProgramInputs(*program, inputs, num_inputs, col_map)) return TENZZA_EXPR_JIT_UNAVAILABLE;
    StageBuiltPlan built{}; std::string err;
    if (!BuildExprProjectStage(*program, col_tbl.host_inputs, col_map, dst_out->dtype, d_in_filter_bits_or_null != nullptr, built, err)) return TENZZA_EXPR_JIT_UNAVAILABLE;
    std::string arch;
#ifdef TENZZA_GPU_BACKEND_ROCM
    hipDeviceProp_t prop{}; if (HipFail(hipGetDeviceProperties(&prop, device_id))) return TENZZA_EXPR_JIT_UNAVAILABLE; arch = prop.gcnArchName;
#endif
    std::shared_ptr<CompiledJitModule> module;
    const bool allow_enqueue = !enforce_row_floors || effective_block || (rows >= StageColdCompileMinRowsThreshold());
    const StageCacheStatus cst = AcquireStageModule(built.canonical_ir, built.signature, device_id, arch, effective_block, module, true, allow_enqueue);
    if (cst == StageCacheStatus::MISS_ENQUEUED) return TENZZA_EXPR_JIT_MISS_ENQUEUED;
    if (cst == StageCacheStatus::COMPILE_FAILED) return TENZZA_EXPR_JIT_COMPILE_FAILED;
    if (!StageCacheStatusHasModule(cst) || !module) return TENZZA_EXPR_JIT_UNAVAILABLE;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    if (!rows) { dst_out->row_count = 0ULL; dst_out->has_nulls = 0u; return TENZZA_EXPR_JIT_HIT_EXECUTED; }
    int prev_dev = -1; (void)hipGetDevice(&prev_dev);
    if (HipFail(hipSetDevice(device_id))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    RestoreDev restore_dev{prev_dev, prev_dev >= 0 && prev_dev != device_id};
    StageKernelColsHost h_kcols{}; col_tbl.PopulateKernelColsHost(built, h_kcols);
    const size_t kc_b = StageKernelColsStageBytes(h_kcols), c_b = std::max<size_t>(1u, built.bindings.words.size()) * 8u;
    const size_t st_b = kc_b + AlignUp(c_b) + AlignUp(sizeof(StageProjectOutArg)) + kExprAlign;
    tenzza::runtime::DefaultStreamFence fence;
    auto lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, st_b, device_id);
    if (!lease || !lease.Ensure(st_b, std::max<size_t>(4096u, st_b + kExprAlign), device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = lease.stream(); if (!fence.Wait(stream, device_id)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    uint8_t *d_base = lease.d_base(), *h_stage = lease.h_meta(); const size_t d_cap = lease.d_cap(); size_t d_off = 0u, h_off = 0u;
    StageKernelCols *d_kcols = nullptr;
    if (!StageKernelColsUploadAsync(h_kcols, d_base, d_cap, d_off, h_stage, h_off, static_cast<void *>(stream), d_kcols)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    auto alloc_d = [&](size_t nb) -> uint8_t * { const size_t nd = AlignUp(nb); if (nd > d_cap - d_off) return nullptr; uint8_t *p = d_base + d_off; d_off += nd; return p; };
    auto *d_consts = reinterpret_cast<uint64_t *>(alloc_d(c_b)); auto *d_outs = reinterpret_cast<StageProjectOutArg *>(alloc_d(sizeof(StageProjectOutArg)));
    auto *d_flags = reinterpret_cast<uint32_t *>(alloc_d(16u)); if (!d_consts || !d_outs || !d_flags) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    const size_t off_c = h_off, off_o = off_c + AlignUp(c_b), off_f = off_o + AlignUp(sizeof(StageProjectOutArg));
    if (!built.bindings.words.empty()) std::memcpy(h_stage + off_c, built.bindings.words.data(), built.bindings.words.size() * 8u); else std::memset(h_stage + off_c, 0, 8u);
    StageProjectOutArg h_out{dst_out->d_data, dst_out->d_valid_bits, nullptr}; std::memcpy(h_stage + off_o, &h_out, sizeof(h_out));
    if (HipFail(hipMemcpyAsync(d_consts, h_stage + off_c, c_b, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_outs, h_stage + off_o, sizeof(h_out), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(d_flags, 0, 12u, stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>(std::max<uint32_t>(256u, tenzza::runtime::hw::GetGpuDeviceProfile(device_id).multiprocessor_count * 8u), std::max<uint64_t>(1ULL, (rows + 255ULL) / 256ULL)));
    const uint64_t *d_in_filt = d_in_filter_bits_or_null; uint64_t num_rows_arg = rows; double *d_dual_sum = nullptr;
    const uint32_t *d_abort = const_cast<const uint32_t *>(tenzza::runtime::GetActiveThreadCancelFlag()); const uint8_t *d_sp = d_string_preds_or_null;
    void *kargs[] = {&d_kcols, &d_consts, &d_in_filt, &num_rows_arg, &d_outs, &d_dual_sum, &d_flags, &d_abort, &d_sp};
    uint32_t hf[3]{};
    const bool ok = module->Launch(grid, kExprBlockThreads, stream, kargs) && !HipFail(hipMemcpyAsync(h_stage + off_f, d_flags, sizeof(hf), hipMemcpyDeviceToHost, stream));
    if (!ok || hipStreamSynchronize(stream) != hipSuccess || tenzza::runtime::IsActiveThreadCancelled()) { (void)hipGetLastError(); return TENZZA_EXPR_ERR_KERNEL_LAUNCH; }
    std::memcpy(hf, h_stage + off_f, sizeof(hf));
    if (hf[1]) return TENZZA_EXPR_JIT_UNAVAILABLE; if (hf[0]) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    dst_out->row_count = rows; dst_out->has_nulls = hf[2] ? 1u : 0u; return TENZZA_EXPR_JIT_HIT_EXECUTED;
}

} // namespace tenzza::jit

extern "C" int32_t tenzza_expr_jit_compute_signature(const TenzzaExprProgramDesc *program, const TenzzaColumnView *inputs, uint32_t count, int32_t dtype, uint64_t *lo, uint64_t *hi) try {
    if (!program || !lo || !hi || (count && !inputs)) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (program->collation_is_non_binary || !tenzza::jit::IsScalarExprDType(dtype) || dtype != static_cast<int32_t>(program->output_dtype) ||
        program->num_inputs > count || !program->num_instructions || program->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) return TENZZA_EXPR_JIT_UNAVAILABLE;
    std::vector<uint8_t> ref(count, 0u);
    for (uint16_t pc = 0u; pc < program->num_instructions; ++pc) if (program->instructions[pc].opcode == TENZZA_EOP_COLUMN) {
        if (program->instructions[pc].src0_reg >= count) return TENZZA_EXPR_JIT_UNAVAILABLE; ref[program->instructions[pc].src0_reg] = 1u;
    }
    std::vector<tenzza::jit::StageResolvedInput> res; std::vector<uint32_t> cmap(count, UINT32_MAX);
    for (uint32_t i = 0u; i < count; ++i) if (ref[i]) {
        const auto &v = inputs[i];
        if (res.size() >= tenzza::jit::kStageMaxActiveCols || !tenzza::jit::IsScalarExprDType(v.dtype) || v.d_indexed_row_ids ||
            (v.storage_kind != TENZZA_STORAGE_FLAT && v.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) || (v.dtype == TENZZA_DTYPE_I128 && v.storage_kind != TENZZA_STORAGE_FLAT)) return TENZZA_EXPR_JIT_UNAVAILABLE;
        tenzza::jit::StageResolvedInput ri{}; ri.col.dtype = v.dtype; ri.col.has_nulls = v.has_nulls ? 1u : 0u;
        ri.col.source_kind = (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) ? tenzza::jit::StageSourceKind::FIXED_COMP_REF : tenzza::jit::StageSourceKind::FLAT;
        cmap[i] = static_cast<uint32_t>(res.size()); res.push_back(ri);
    }
    tenzza::jit::StageBuiltPlan built{}; std::string err;
    if (!tenzza::jit::BuildExprProjectStage(*program, res, cmap, dtype, false, built, err)) return TENZZA_EXPR_JIT_UNAVAILABLE;
    *lo = built.signature.lo; *hi = built.signature.hi; return TENZZA_EXPR_OK;
} catch (...) { return TENZZA_EXPR_JIT_UNAVAILABLE; }

extern "C" int32_t tenzza_expr_jit_eval(const TenzzaExprProgramDesc *p, const TenzzaColumnView *in, uint32_t n, const uint8_t *sp, uint32_t nsp, uint8_t blk, TenzzaColumnView *out, int32_t dev) try {
    return tenzza::jit::TryRunStageExprProject(p, in, n, nullptr, sp, nsp, blk != 0u, out, dev, false);
} catch (...) { return TENZZA_EXPR_ERR_KERNEL_LAUNCH; }
extern "C" int32_t tenzza_expr_jit_stats(TenzzaExprJitStats *s) { if (!s) return TENZZA_EXPR_ERR_INVALID_ARG; tenzza::jit::GetStageJitStats(*s); return TENZZA_EXPR_OK; }
extern "C" void tenzza_expr_jit_clear_cache() { tenzza::jit::ClearStageRuntimeCache(tenzza::jit::ShouldClearJitDiskCacheOnClearCall()); }

#ifndef TENZZA_INTERNAL_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define TENZZA_INTERNAL_EXPORT __attribute__((visibility("default")))
#else
#define TENZZA_INTERNAL_EXPORT
#endif
#endif

namespace {
using tenzza::jit::AlignUp; using tenzza::jit::HipFail; using tenzza::jit::IsScalarExprDType;
using tenzza::jit::kExprAlign; using tenzza::jit::kExprBlockThreads; using tenzza::jit::RestoreDev;
using tenzza::runtime::StreamScopedDeviceBuf; using tenzza::runtime::StreamSyncGuard;

inline uint64_t BitmaskWords(uint64_t n) noexcept { return (n + 63ULL) >> 6u; }
inline uint32_t GridForN(uint64_t n) noexcept { return static_cast<uint32_t>(std::min<uint64_t>(65535ULL, std::max<uint64_t>(1ULL, (n + 255ULL) / 256ULL))); }
inline uint64_t NextPow2(uint64_t v) noexcept { uint64_t p = 1ULL; while (p < v && p < (1ULL << 62u)) p <<= 1u; return p; }
inline size_t ElemBytes(int32_t dt) noexcept {
    return (dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_BOOL) ? 1u
         : (dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_U16) ? 2u
         : (dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_F32) ? 4u
         : (dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_F64) ? 8u : (dt == TENZZA_DTYPE_I128 ? 16u : 0u);
}
inline bool ValidDevice(int32_t d) noexcept { int c = 0; return d >= 0 && !HipFail(hipGetDeviceCount(&c)) && d < c; }
template <typename R> inline int32_t SetRc(R *r, int32_t rc) noexcept { if (r) r->status = rc; return rc; }
inline int32_t MapPrimRc(int32_t rc) noexcept {
    return rc == TENZZA_PRIM_OK ? TENZZA_EXPR_OK : rc == TENZZA_PRIM_ERR_INVALID_ARG ? TENZZA_EXPR_ERR_INVALID_ARG
         : (rc == TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE || rc == TENZZA_PRIM_ERR_UNSUPPORTED) ? TENZZA_EXPR_ERR_UNSUPPORTED
         : rc == TENZZA_PRIM_ERR_DEVICE_ALLOC ? TENZZA_EXPR_ERR_DEVICE_ALLOC : rc == TENZZA_PRIM_ERR_OVERFLOW ? TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE : TENZZA_EXPR_ERR_KERNEL_LAUNCH;
}
inline int32_t MapSortRc(int32_t rc) noexcept {
    return rc == TENZZA_SORT_OK ? TENZZA_EXPR_OK : rc == TENZZA_SORT_ERR_INVALID_ARG ? TENZZA_EXPR_ERR_INVALID_ARG
         : rc == TENZZA_SORT_ERR_UNSUPPORTED ? TENZZA_EXPR_ERR_UNSUPPORTED : rc == TENZZA_SORT_ERR_NON_BINARY_COLLATION ? TENZZA_EXPR_ERR_NON_BINARY_COLLATION
         : rc == TENZZA_SORT_ERR_DEVICE_ALLOC ? TENZZA_EXPR_ERR_DEVICE_ALLOC : rc == TENZZA_SORT_ERR_BUFFER_TOO_SMALL ? TENZZA_EXPR_ERR_BUFFER_TOO_SMALL : TENZZA_EXPR_ERR_KERNEL_LAUNCH;
}
inline int32_t MapAggRc(int32_t rc) noexcept {
    return rc == TENZZA_AGG_OK ? TENZZA_EXPR_OK : rc == TENZZA_AGG_ERR_INVALID_ARG ? TENZZA_EXPR_ERR_INVALID_ARG
         : rc == TENZZA_AGG_ERR_UNSUPPORTED ? TENZZA_EXPR_ERR_UNSUPPORTED : rc == TENZZA_AGG_ERR_NON_BINARY_COLLATION ? TENZZA_EXPR_ERR_NON_BINARY_COLLATION
         : rc == TENZZA_AGG_ERR_DEVICE_ALLOC ? TENZZA_EXPR_ERR_DEVICE_ALLOC : rc == TENZZA_AGG_ERR_OVERFLOW ? TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE
         : rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL ? TENZZA_EXPR_ERR_BUFFER_TOO_SMALL : TENZZA_EXPR_ERR_KERNEL_LAUNCH;
}

__global__ void StagePopcountKernel(const uint64_t *__restrict__ bits, uint64_t nrows, unsigned long long *__restrict__ out_sum) {
    __shared__ unsigned long long s_sum[kExprBlockThreads]; const uint32_t tid = threadIdx.x;
    const uint64_t words = (nrows + 63ULL) >> 6u, rem = nrows & 63ULL, tm = rem ? ((1ULL << rem) - 1ULL) : ~0ULL;
    unsigned long long acc = 0ULL;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kExprBlockThreads + tid; w < words; w += static_cast<uint64_t>(gridDim.x) * kExprBlockThreads)
        acc += static_cast<unsigned long long>(__popcll(bits[w] & ((w + 1ULL == words) ? tm : ~0ULL)));
    s_sum[tid] = acc; __syncthreads();
    for (uint32_t s = kExprBlockThreads >> 1u; s > 0u; s >>= 1u) { if (tid < s) s_sum[tid] += s_sum[tid + s]; __syncthreads(); }
    if (!tid && s_sum[0]) atomicAdd(out_sum, s_sum[0]);
}

int32_t CountActiveBits(const uint64_t *d_bits, uint64_t nrows, hipStream_t stream, int32_t dev, uint64_t &out) {
    out = 0ULL; if (!nrows) return TENZZA_EXPR_OK; if (!d_bits) { out = nrows; return TENZZA_EXPR_OK; }
    StreamScopedDeviceBuf ds(dev, stream);
    if (!ds.Alloc(sizeof(unsigned long long), dev, stream)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(ds.ptr, 0, sizeof(unsigned long long), stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    StagePopcountKernel<<<std::min<uint32_t>(256u, GridForN(BitmaskWords(nrows))), kExprBlockThreads, 0, stream>>>(d_bits, nrows, ds.As<unsigned long long>());
    unsigned long long h = 0ULL;
    if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(&h, ds.ptr, sizeof(h), hipMemcpyDeviceToHost, stream)) || HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    ds.synced = true; out = static_cast<uint64_t>(h); return TENZZA_EXPR_OK;
}

int32_t UnpackTransientView(const TenzzaColumnView &src, int32_t dev, hipStream_t stream, std::vector<StreamScopedDeviceBuf> &owned, TenzzaColumnView &out) {
    out = src;
    if (src.storage_kind != TENZZA_STORAGE_FIXED_DICT_TRANSIENT && src.storage_kind != TENZZA_STORAGE_TRANSIENT_RLE) return TENZZA_EXPR_OK;
    const size_t eb = ElemBytes(src.dtype); if (!eb) return TENZZA_EXPR_ERR_UNSUPPORTED;
    const uint64_t n = src.row_count; out = TenzzaColumnView{}; out.row_count = n; out.dtype = src.dtype; out.storage_kind = TENZZA_STORAGE_FLAT;
    if (!n) return TENZZA_EXPR_OK;
    if (!src.d_data || !src.dict_cardinality) return TENZZA_EXPR_ERR_INVALID_ARG;
    const bool nv = (src.has_nulls || src.d_valid_bits || src.d_dict_valid_bits);
    StreamScopedDeviceBuf dd(dev, stream), dv(dev, stream);
    if (!dd.Alloc(n * eb, dev, stream) || (nv && !dv.Alloc(BitmaskWords(n) * 8ULL, dev, stream))) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    out.d_data = dd.ptr; out.d_valid_bits = nv ? dv.As<uint64_t>() : nullptr;
    TenzzaColumnView dict_v{}; dict_v.d_data = src.d_data; dict_v.d_valid_bits = const_cast<uint64_t *>(src.d_dict_valid_bits);
    dict_v.row_count = src.dict_cardinality; dict_v.dtype = src.dtype; dict_v.storage_kind = TENZZA_STORAGE_FLAT; dict_v.has_nulls = src.d_dict_valid_bits ? 1u : 0u;
    int32_t prc = TENZZA_PRIM_OK;
    if (src.storage_kind == TENZZA_STORAGE_FIXED_DICT_TRANSIENT) {
        if (!src.d_dict_codes) return TENZZA_EXPR_ERR_INVALID_ARG;
        prc = tenzza_prim_gather(&dict_v, reinterpret_cast<const int32_t *>(src.d_dict_codes), n, nv ? 1u : 0u, &out, dev);
    } else if (src.d_lens) { prc = tenzza_prim_repeat_interleave(&dict_v, src.d_lens, n, &out, dev); }
    else if (src.d_offs) {
        StreamScopedDeviceBuf dar(dev, stream), dr(dev, stream); if (!dar.Alloc(n * 4ULL, dev, stream) || !dr.Alloc(n * 4ULL, dev, stream)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        TenzzaColumnView av{}; av.d_data = dar.ptr; av.row_count = n; av.dtype = TENZZA_DTYPE_U32; av.storage_kind = TENZZA_STORAGE_FLAT;
        TenzzaColumnView ov{}; ov.d_data = src.d_offs; ov.row_count = src.dict_cardinality; ov.dtype = TENZZA_DTYPE_U32; ov.storage_kind = TENZZA_STORAGE_FLAT;
        prc = tenzza_prim_elementwise_where(TENZZA_EW_ARANGE, nullptr, nullptr, nullptr, 0LL, 1LL, &av, dev);
        if (prc == TENZZA_PRIM_OK) prc = tenzza_prim_binary_search(&ov, &av, TENZZA_BSEARCH_UPPER_BOUND, dr.As<uint32_t>(), dev);
        if (prc == TENZZA_PRIM_OK) prc = tenzza_prim_gather(&dict_v, dr.As<int32_t>(), n, 0u, &out, dev);
    } else return TENZZA_EXPR_ERR_INVALID_ARG;
    if (prc != TENZZA_PRIM_OK) return MapPrimRc(prc);
    if (src.d_valid_bits && out.d_valid_bits) {
        if (out.has_nulls) {
            TenzzaColumnView va{}; va.d_valid_bits = out.d_valid_bits; va.row_count = n; va.dtype = TENZZA_DTYPE_U8; va.storage_kind = TENZZA_STORAGE_FLAT; va.has_nulls = 1u;
            TenzzaColumnView vb = va, vd = va; vb.d_valid_bits = src.d_valid_bits;
            if ((prc = tenzza_prim_elementwise_where(TENZZA_EW_VALIDITY_AND, nullptr, &va, &vb, 0LL, 0LL, &vd, dev)) != TENZZA_PRIM_OK) return MapPrimRc(prc);
        } else if (HipFail(hipMemcpyAsync(out.d_valid_bits, src.d_valid_bits, BitmaskWords(n) * 8ULL, hipMemcpyDeviceToDevice, stream)) || HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        out.has_nulls = 1u;
    }
    owned.push_back(std::move(dd)); if (nv) owned.push_back(std::move(dv)); return TENZZA_EXPR_OK;
}

int32_t EvalFilterMask(const TenzzaExprProgramDesc *prog, const TenzzaColumnView *cols, uint32_t ncols, uint64_t nrows,
                       const uint64_t *d_in_mask, int32_t dev, hipStream_t stream, StreamScopedDeviceBuf &out_buf, uint64_t &surv, bool &stage_used) {
    stage_used = false; surv = nrows; if (!prog) return CountActiveBits(d_in_mask, nrows, stream, dev, surv);
    if (prog->output_dtype != TENZZA_DTYPE_BOOL) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (!out_buf.Alloc(BitmaskWords(nrows) * 8ULL, dev, stream)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    bool handled = false;
    const TenzzaExprStatus src = tenzza::jit::TryRunStageFilterBitmask(prog, cols, ncols, nrows, d_in_mask, out_buf.As<uint64_t>(), dev, &surv, &handled, nullptr, true, static_cast<void *>(stream));
    if (handled) { stage_used = true; return static_cast<int32_t>(src); }
    StreamScopedDeviceBuf db(dev, stream), dv(dev, stream);
    if (!db.Alloc(nrows, dev, stream) || !dv.Alloc(BitmaskWords(nrows) * 8ULL, dev, stream)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    TenzzaColumnView bv{}; bv.d_data = db.ptr; bv.d_valid_bits = dv.As<uint64_t>(); bv.row_count = nrows; bv.dtype = TENZZA_DTYPE_BOOL; bv.storage_kind = TENZZA_STORAGE_FLAT; bv.has_nulls = 1u;
    if (const int32_t vrc = tenzza_expr_eval_vm(prog, cols, ncols, nullptr, 0u, &bv, dev); vrc != TENZZA_EXPR_OK) return vrc;
    if (const int32_t prc = tenzza_prim_pack_bool_to_bitmask(db.As<uint8_t>(), bv.has_nulls ? dv.As<uint64_t>() : nullptr, d_in_mask, nrows, out_buf.As<uint64_t>(), 0u, dev); prc != TENZZA_PRIM_OK) return MapPrimRc(prc);
    return CountActiveBits(out_buf.As<uint64_t>(), nrows, stream, dev, surv);
}

int32_t EvalExprFlat(const TenzzaExprProgramDesc *prog, const TenzzaColumnView *cols, uint32_t ncols, uint64_t nrows,
                     const uint64_t *d_mask, int32_t dev, hipStream_t stream, std::vector<StreamScopedDeviceBuf> &owned, TenzzaColumnView &out) {
    const int32_t dt = static_cast<int32_t>(prog->output_dtype); const size_t eb = ElemBytes(dt); if (!eb) return TENZZA_EXPR_ERR_UNSUPPORTED;
    out = TenzzaColumnView{}; out.row_count = nrows; out.dtype = dt; out.storage_kind = TENZZA_STORAGE_FLAT; if (!nrows) return TENZZA_EXPR_OK;
    StreamScopedDeviceBuf dd(dev, stream), dv(dev, stream);
    if (!dd.Alloc(nrows * eb, dev, stream) || !dv.Alloc(BitmaskWords(nrows) * 8ULL, dev, stream)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    out.d_data = dd.ptr; out.d_valid_bits = dv.As<uint64_t>(); out.has_nulls = 1u;
    int32_t rc = tenzza::jit::TryRunStageExprProject(prog, cols, ncols, d_mask, nullptr, 0u, false, &out, dev, true);
    if (rc != TENZZA_EXPR_JIT_HIT_EXECUTED) {
        if (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE || rc == TENZZA_EXPR_ERR_INVALID_ARG) return rc;
        if ((rc = tenzza_expr_eval_vm(prog, cols, ncols, nullptr, 0u, &out, dev)) != TENZZA_EXPR_OK) return rc;
    }
    owned.push_back(std::move(dd)); owned.push_back(std::move(dv)); return TENZZA_EXPR_OK;
}

struct StageHbKeyArg { const void *data; const uint64_t *valid; int32_t dtype; uint8_t has_nulls; uint8_t _p[3]; };
struct StageHbKeysParam { StageHbKeyArg keys[tenzza::jit::kStageMaxKeys]; uint32_t num_keys; };
__device__ __forceinline__ bool HbBitValid(const uint64_t *b, uint64_t r) { return !b || ((b[r >> 6u] >> (r & 63ULL)) & 1ULL) != 0ULL; }
__device__ __forceinline__ uint64_t HbMix64(uint64_t x) { x ^= x >> 30u; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 27u; x *= 0x94D049BB133111EBULL; return x ^ (x >> 31u); }
__device__ __forceinline__ void HbReadKey(const StageHbKeyArg &k, uint64_t r, uint64_t &lo, uint64_t &hi) {
    hi = 0ULL;
    switch (k.dtype) {
    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: lo = static_cast<const uint8_t *>(k.data)[r]; break;
    case TENZZA_DTYPE_BOOL: lo = static_cast<const uint8_t *>(k.data)[r] ? 1ULL : 0ULL; break;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: lo = static_cast<const uint16_t *>(k.data)[r]; break;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: lo = static_cast<const uint32_t *>(k.data)[r]; break;
    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: lo = static_cast<const uint64_t *>(k.data)[r]; break;
    case TENZZA_DTYPE_F32: lo = tenzza::common::semantics::CanonicalizeFloatHashBits32(static_cast<const uint32_t *>(k.data)[r]); break;
    case TENZZA_DTYPE_F64: lo = tenzza::common::semantics::CanonicalizeFloatHashBits64(static_cast<const uint64_t *>(k.data)[r]); break;
    case TENZZA_DTYPE_I128: { const TenzzaI128 v = static_cast<const TenzzaI128 *>(k.data)[r]; lo = v.lo; hi = static_cast<uint64_t>(v.hi); break; }
    default: lo = 0ULL; break;
    }
}
__global__ void StageHashBuildKernel(StageHbKeysParam kp, const uint64_t *__restrict__ d_filt, uint64_t nrows, uint64_t cap,
                                     uint8_t dedup, uint32_t *__restrict__ d_rep, uint64_t *__restrict__ d_keys,
                                     uint32_t *__restrict__ d_head, uint32_t *__restrict__ d_next, uint32_t *__restrict__ d_cnt,
                                     uint32_t *__restrict__ d_bloom, uint64_t bbits, unsigned long long *__restrict__ d_c64, uint32_t *__restrict__ d_s32) {
    const bool pow2 = (cap & (cap - 1ULL)) == 0ULL; const uint64_t mask = cap - 1ULL;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * kExprBlockThreads + threadIdx.x; r < nrows; r += static_cast<uint64_t>(gridDim.x) * kExprBlockThreads) {
        if (!HbBitValid(d_filt, r)) continue;
        uint64_t h = 0x9E3779B97F4A7C15ULL, k0 = 0ULL; bool bad = false;
        for (uint32_t k = 0u; k < kp.num_keys; ++k) {
            if (kp.keys[k].has_nulls && !HbBitValid(kp.keys[k].valid, r)) { bad = true; break; }
            uint64_t lo = 0ULL, hi = 0ULL; HbReadKey(kp.keys[k], r, lo, hi); if (!k) k0 = lo;
            h = HbMix64(h ^ HbMix64(lo + 0x9E3779B97F4A7C15ULL * (k + 1ULL)));
            if (kp.keys[k].dtype == TENZZA_DTYPE_I128) h = HbMix64(h ^ HbMix64(hi));
        }
        if (bad) continue;
        if (d_bloom && bbits) {
            const uint64_t b0 = h % bbits, b1 = (((h << 27u) | (h >> 37u)) ^ 0x9E3779B97F4A7C15ULL) % bbits;
            atomicOr(&d_bloom[b0 >> 5u], 1u << (b0 & 31u)); atomicOr(&d_bloom[b1 >> 5u], 1u << (b1 & 31u));
        }
        uint64_t slot = pow2 ? (h & mask) : (h % cap); bool placed = false;
        for (uint64_t step = 0ULL; step < cap; ++step) {
            const uint32_t prev = atomicCAS(&d_rep[slot], 0xFFFFFFFFu, static_cast<uint32_t>(r));
            bool eq = (prev == 0xFFFFFFFFu);
            if (!eq) { eq = true; for (uint32_t k = 0u; k < kp.num_keys && eq; ++k) { uint64_t a0, a1, b0, b1; HbReadKey(kp.keys[k], r, a0, a1); HbReadKey(kp.keys[k], prev, b0, b1); if (a0 != b0 || a1 != b1) eq = false; } }
            if (eq) {
                const bool is_new = (prev == 0xFFFFFFFFu);
                if (is_new) { if (d_keys) d_keys[slot] = (kp.num_keys == 1u) ? k0 : h; atomicAdd(&d_c64[1], 1ULL); }
                if (is_new || !dedup) {
                    atomicAdd(&d_c64[0], 1ULL);
                    const uint32_t cl = atomicAdd(&d_cnt[slot], 1u) + 1u, pl = static_cast<uint32_t>(step + 1ULL);
                    atomicMax(&d_s32[0], cl > pl ? cl : pl);
                    if (d_head && d_next) { const uint32_t oh = atomicExch(&d_head[slot], static_cast<uint32_t>(r)); d_next[r] = oh; }
                }
                placed = true; break;
            }
            slot = pow2 ? ((slot + 1ULL) & mask) : ((slot + 1ULL == cap) ? 0ULL : (slot + 1ULL));
        }
        if (!placed) atomicOr(&d_s32[1], 1u);
    }
}

inline int32_t NormAggOp(int32_t op) noexcept { return op == TENZZA_AGG_OP_SUM_CHECKED_I128 ? TENZZA_AGG_OP_SUM_I128 : (op == TENZZA_AGG_OP_AVG_CHECKED_I128 ? TENZZA_AGG_OP_AVG : op); }
inline bool IsIntLike(int32_t dt) noexcept { return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL; }
inline bool IsIntAvgAgg(const tenzza::jit::StageAggItemSpec &ag) noexcept { return NormAggOp(ag.agg_op) == TENZZA_AGG_OP_AVG && (IsIntLike(ag.val_dtype) || ag.val_dtype == TENZZA_DTYPE_I128); }
inline bool ValidMsOutDt(int32_t op, int32_t in_dt, int32_t dst_dt) noexcept {
    const int32_t nop = NormAggOp(op);
    return (nop == TENZZA_AGG_OP_COUNT_STAR || nop == TENZZA_AGG_OP_COUNT) ? IsIntLike(dst_dt)
         : (nop == TENZZA_AGG_OP_SUM_I128) ? (dst_dt == TENZZA_DTYPE_I128 || dst_dt == TENZZA_DTYPE_I64 || dst_dt == TENZZA_DTYPE_F64)
         : (nop == TENZZA_AGG_OP_SUM_F64 || nop == TENZZA_AGG_OP_AVG) ? (dst_dt == TENZZA_DTYPE_F64 || dst_dt == TENZZA_DTYPE_F32)
         : ((nop == TENZZA_AGG_OP_MIN || nop == TENZZA_AGG_OP_MAX) && dst_dt == in_dt && IsScalarExprDType(dst_dt));
}

bool TryRunStageMultiSinkFast(const TenzzaStageMultiSinkDesc &desc, const std::vector<TenzzaColumnView> &work_cols,
                              hipStream_t stream, TenzzaStageMultiSinkResult &res_out, int32_t &rc_out) {
    using namespace tenzza::jit;
    const uint32_t ns = desc.num_sinks; const uint64_t n = desc.row_count; const int32_t dev = desc.device_id;
    if (ns < 2u || ns > kStageMaxMultiSinks || !n || n >= static_cast<uint64_t>(kStageClaimingRow) || !RtcAvailable()) return false;
    const auto *p0 = static_cast<const TenzzaAggPlanDesc *>(desc.sinks[0].sink_plan_desc);
    const auto *r0 = static_cast<const TenzzaAggResultDesc *>(desc.sinks[0].sink_out_buf);
    if (!p0 || !r0 || !p0->num_aggs || p0->num_aggs > kStageMaxGroupedAggs) return false;
    const uint32_t na = p0->num_aggs;
    for (uint32_t si = 0u; si < ns; ++si) {
        const auto *pi = static_cast<const TenzzaAggPlanDesc *>(desc.sinks[si].sink_plan_desc);
        const auto *ri = static_cast<const TenzzaAggResultDesc *>(desc.sinks[si].sink_out_buf);
        if (!pi || !ri || pi->has_limit || pi->num_aggs != na || pi->num_keys > kStageMaxKeys ||
            (pi->d_global_filter_bitmask_or_null && pi->d_global_filter_bitmask_or_null != desc.d_in_filter_bits_or_null)) return false;
        for (uint32_t k = 0u; k < pi->num_keys; ++k) {
            if (pi->keys[k].is_expr || pi->keys[k].collation_is_non_binary || pi->keys[k].col_idx >= work_cols.size()) return false;
            const auto &kv = work_cols[pi->keys[k].col_idx];
            if (!IsScalarExprDType(kv.dtype) || ((kv.dtype == TENZZA_DTYPE_F32 || kv.dtype == TENZZA_DTYPE_F64) && kv.storage_kind != TENZZA_STORAGE_FLAT) || (ri->out_key_cols && ri->out_key_cols[k].dtype != kv.dtype)) return false;
        }
        for (uint32_t a = 0u; a < na; ++a) {
            const auto &a0 = p0->aggs[a], &ai = pi->aggs[a];
            if (ai.agg_op != a0.agg_op || ai.value_col_idx != a0.value_col_idx || ai.has_filter_mask != a0.has_filter_mask ||
                ai.d_filter_bitmask_or_null != a0.d_filter_bitmask_or_null || ai.has_expr_input || ai.collation_is_non_binary ||
                ai.val_transform != TENZZA_AGG_VAL_IDENTITY || ri->out_agg_cols[a].dtype != r0->out_agg_cols[a].dtype ||
                ai.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT || (ai.agg_op != TENZZA_AGG_OP_COUNT_STAR && ai.value_col_idx >= work_cols.size())) return false;
            if (!ValidMsOutDt(ai.agg_op, ai.agg_op == TENZZA_AGG_OP_COUNT_STAR ? TENZZA_DTYPE_I64 : work_cols[ai.value_col_idx].dtype, ri->out_agg_cols[a].dtype)) return false;
        }
    }
    StageGpuColTable col_tbl{}; col_tbl.row_count = n; col_tbl.device_id = dev;
    StageMultiSinkBuildInput bspec{}; bspec.has_global_filter_bitmask = (desc.d_in_filter_bits_or_null != nullptr); bspec.num_aggs = na; bspec.num_sub_sinks = ns;
    if (desc.filter_expr_or_null) {
        if (desc.filter_expr_or_null->collation_is_non_binary || desc.filter_expr_or_null->output_dtype != TENZZA_DTYPE_BOOL ||
            !col_tbl.ResolveProgramInputs(*desc.filter_expr_or_null, work_cols.data(), static_cast<uint32_t>(work_cols.size()), bspec.filter_col_map)) return false;
        bspec.filter_prog = desc.filter_expr_or_null;
    }
    uint32_t u_cidx[kStageMaxKeys]{}, uk = 0u; std::array<std::array<uint8_t, kStageMaxKeys>, kStageMaxMultiSinks> sub_uord{};
    for (uint32_t si = 0u; si < ns; ++si) {
        const auto *pi = static_cast<const TenzzaAggPlanDesc *>(desc.sinks[si].sink_plan_desc); uint8_t km = 0u;
        for (uint32_t k = 0u; k < pi->num_keys; ++k) {
            const uint32_t ci = pi->keys[k].col_idx; uint32_t pos = uk;
            for (uint32_t j = 0u; j < uk; ++j) if (u_cidx[j] == ci) { pos = j; break; }
            if (pos == uk) { uint32_t ridx = 0u; if (uk >= kStageMaxKeys || !col_tbl.ResolveScalarView(work_cols[ci], work_cols[ci].dtype, ridx)) return false; u_cidx[uk] = ci; bspec.key_resolved_idx[uk] = ridx; bspec.key_dtypes[uk] = work_cols[ci].dtype; ++uk; }
            if (km & static_cast<uint8_t>(1u << pos)) { return false; } km |= static_cast<uint8_t>(1u << pos); sub_uord[si][k] = static_cast<uint8_t>(pos);
        }
        bspec.sub_sinks[si] = {km ? StageAggMode::GLOBAL_HASH : StageAggMode::UNGROUPED_A0, km, {0u, 0u}};
    }
    bspec.num_keys = uk;
    for (uint32_t a = 0u; a < na; ++a) {
        const auto &as = p0->aggs[a]; bspec.agg_ops[a] = as.agg_op; bspec.agg_out_dtypes[a] = r0->out_agg_cols[a].dtype; bspec.agg_has_filter[a] = as.has_filter_mask;
        bspec.agg_checked_i128[a] = (as.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 || as.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) ? 1u : 0u;
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) { uint32_t ridx = 0u; if (!col_tbl.ResolveScalarView(work_cols[as.value_col_idx], work_cols[as.value_col_idx].dtype, ridx)) return false; bspec.agg_resolved_idx[a] = ridx; bspec.agg_val_dtypes[a] = work_cols[as.value_col_idx].dtype; }
        else bspec.agg_val_dtypes[a] = TENZZA_DTYPE_I64;
    }
    StageBuiltPlan built{}; std::string err; if (!BuildMultiSinkStage(bspec, col_tbl.host_inputs, built, err)) return false;
    std::array<StageKeyPackPlan, kStageMaxMultiSinks> sub_kps{};
    for (uint32_t si = 0u; si < ns; ++si) if (const uint8_t km = built.canonical_ir.sink.sub_sinks[si].key_mask) {
        StageSinkSpec ss{}; ss.kind = StageKind::AGG_GROUPED; ss.agg_mode = StageAggMode::GLOBAL_HASH;
        for (uint8_t k = 0u; k < built.canonical_ir.sink.num_keys; ++k) if (km & (1u << k)) { const uint8_t dk = ss.num_keys++; ss.key_regs[dk] = built.canonical_ir.sink.key_regs[k]; ss.key_dtypes[dk] = built.canonical_ir.sink.key_dtypes[k]; }
        if (!ComputeStageKeyPackPlan(ss, sub_kps[si], err)) return false;
    }
    std::string arch;
#ifdef TENZZA_GPU_BACKEND_ROCM
    hipDeviceProp_t prop{}; if (HipFail(hipGetDeviceProperties(&prop, dev))) return false; arch = prop.gcnArchName;
#endif
    std::shared_ptr<CompiledJitModule> mod;
    if (!StageCacheStatusHasModule(AcquireStageModule(built.canonical_ir, built.signature, dev, arch, true, mod, true, true)) || !mod) return false;
    const uint32_t grid = std::min<uint32_t>(std::max<uint32_t>(256u, tenzza::runtime::hw::GetGpuDeviceProfile(dev).multiprocessor_count * 8u), GridForN(n));
    StageKernelColsHost h_kcols{}; col_tbl.PopulateKernelColsHost(built, h_kcols); h_kcols.agg_filter.resize(na, nullptr);
    for (uint32_t a = 0u; a < na; ++a) if (p0->aggs[a].has_filter_mask) h_kcols.agg_filter[a] = p0->aggs[a].d_filter_bitmask_or_null;

    const size_t kc_b = StageKernelColsStageBytes(h_kcols), c_b = std::max<size_t>(1u, built.bindings.words.size()) * 8u;
    const size_t meta_b = kc_b + AlignUp(c_b) + AlignUp(sizeof(StageMultiSinkDev)) + ns * (AlignUp(sizeof(StageAggSoaDev)) + AlignUp(sizeof(detail::FusedBFinalPlan)) + AlignUp(sizeof(detail::FusedA0FinalPlan))) + kExprAlign * 4u;
    std::vector<uint8_t> h_meta(meta_b, 0u); StageMultiSinkDev h_msink{};
    std::array<StageAggSoaDev, kStageMaxMultiSinks> h_soas{}; std::array<detail::FusedA0FinalPlan, kStageMaxMultiSinks> h_afp{}; std::array<detail::FusedBFinalPlan, kStageMaxMultiSinks> h_bfp{};
    std::vector<StreamScopedDeviceBuf> sbufs; StreamScopedDeviceBuf d_meta(dev, stream); StreamSyncGuard sg(stream, dev, true);
    if (!d_meta.Alloc(meta_b, dev, stream)) return false;
    size_t d_off = 0u, h_off = 0u; auto alloc_d = [&](size_t nb) -> uint8_t * { const size_t nd = AlignUp(nb); if (nd > meta_b - d_off) return nullptr; uint8_t *p = d_meta.As<uint8_t>() + d_off; d_off += nd; return p; };
    StageKernelCols *d_kcols = nullptr;
    if (!StageKernelColsUploadAsync(h_kcols, d_meta.As<uint8_t>(), meta_b, d_off, h_meta.data(), h_off, static_cast<void *>(stream), d_kcols)) return false;
    auto *d_consts = reinterpret_cast<uint64_t *>(alloc_d(c_b)); auto *d_msink = reinterpret_cast<StageMultiSinkDev *>(alloc_d(sizeof(StageMultiSinkDev)));
    auto *d_soas = reinterpret_cast<StageAggSoaDev *>(alloc_d(ns * sizeof(StageAggSoaDev))); auto *d_bfp = reinterpret_cast<detail::FusedBFinalPlan *>(alloc_d(ns * sizeof(detail::FusedBFinalPlan)));
    auto *d_afp = reinterpret_cast<detail::FusedA0FinalPlan *>(alloc_d(ns * sizeof(detail::FusedA0FinalPlan))); auto *d_flags = reinterpret_cast<uint32_t *>(alloc_d((ns * 32u + 16u) * 4u));
    if (!d_consts || !d_msink || !d_soas || !d_bfp || !d_afp || !d_flags) return false;
    if (!built.bindings.words.empty()) std::memcpy(h_meta.data() + h_off, built.bindings.words.data(), built.bindings.words.size() * 8u);
    if (HipFail(hipMemcpyAsync(d_consts, h_meta.data() + h_off, c_b, hipMemcpyHostToDevice, stream))) return false;

    const auto &sink_ir = built.canonical_ir.sink;
    for (uint32_t si = 0u; si < ns; ++si) {
        auto &ms = h_msink.sinks[si];
        if (!sink_ir.sub_sinks[si].key_mask) {
            StreamScopedDeviceBuf pb(dev, stream); if (!pb.Alloc(static_cast<uint64_t>(grid) * na * sizeof(StageA0Partial), dev, stream)) return false;
            ms.d_partials = pb.As<StageA0Partial>(); sbufs.push_back(std::move(pb)); continue;
        }
        const auto *pi = static_cast<const TenzzaAggPlanDesc *>(desc.sinks[si].sink_plan_desc); const auto &kp = sub_kps[si];
        const uint64_t hcap = std::clamp<uint64_t>(NextPow2(std::max<uint64_t>(256ULL, (pi->ndv_hint ? pi->ndv_hint : std::min<uint64_t>(n, 16384ULL)) * 4ULL)), 256ULL, 262144ULL);
        const uint32_t ex = static_cast<uint32_t>(kp.extra_slots); const uint64_t tslots = hcap + ex;
        ms.ht_cap = hcap; ms.extra_slots = ex; ms.d_soa = &d_soas[si];
        const size_t kb = (kp.key_words == 1u) ? (AlignUp(hcap * 8u) + AlignUp(tslots * 4u)) : (3u * AlignUp(hcap * 8u) + (kp.key_words == 3u ? AlignUp(hcap * 4u) : 0u));
        StreamScopedDeviceBuf kbuf(dev, stream); if (!kbuf.Alloc(kb + kExprAlign, dev, stream)) return false;
        size_t ko = 0u; auto ka = [&](size_t nb) { uint8_t *p = kbuf.As<uint8_t>() + ko; ko += AlignUp(nb); return p; };
        ms.d_ht_k0 = reinterpret_cast<uint64_t *>(ka(hcap * 8u));
        ms.d_ht_k1 = (kp.key_words >= 2u) ? reinterpret_cast<uint64_t *>(ka(hcap * 8u)) : nullptr;
        ms.d_ht_k2 = (kp.key_words >= 2u) ? reinterpret_cast<uint64_t *>(ka(hcap * 8u)) : nullptr;
        ms.d_ht_rep = (kp.key_words == 1u) ? reinterpret_cast<uint32_t *>(ka(tslots * 4u)) : (kp.key_words == 3u ? reinterpret_cast<uint32_t *>(ka(hcap * 4u)) : nullptr);
        if ((kp.key_words <= 2u && HipFail(hipMemsetAsync(ms.d_ht_k0, 0xFF, hcap * 8u, stream))) || (kp.key_words == 1u && HipFail(hipMemsetAsync(ms.d_ht_rep, 0xFF, tslots * 4u, stream))) || (kp.key_words == 3u && HipFail(hipMemsetAsync(ms.d_ht_rep, 0xFF, hcap * 4u, stream)))) return false;
        sbufs.push_back(std::move(kbuf));
        size_t sb_need = kExprAlign;
        for (uint32_t a = 0u; a < na; ++a) { const int32_t op = NormAggOp(sink_ir.aggs[a].agg_op); sb_need += ((op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) ? 1u : (op == TENZZA_AGG_OP_SUM_I128 || IsIntAvgAgg(sink_ir.aggs[a]) || ((op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) && sink_ir.aggs[a].val_dtype == TENZZA_DTYPE_I128)) ? 4u : 2u) * AlignUp(tslots * 8u); }
        StreamScopedDeviceBuf sbuf(dev, stream); if (!sbuf.Alloc(sb_need, dev, stream)) return false;
        size_t so = 0u; auto sa = [&]() { uint64_t *p = reinterpret_cast<uint64_t *>(sbuf.As<uint8_t>() + so); so += AlignUp(tslots * 8u); return p; };
        for (uint32_t a = 0u; a < na; ++a) {
            const int32_t op = NormAggOp(sink_ir.aggs[a].agg_op); auto &p = h_soas[si].ptrs[a];
            if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) p.u64_a = sa();
            else if (op == TENZZA_AGG_OP_SUM_I128 || IsIntAvgAgg(sink_ir.aggs[a]) || ((op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) && sink_ir.aggs[a].val_dtype == TENZZA_DTYPE_I128)) { p.u64_a = sa(); p.u64_b = sa(); p.u64_c = sa(); p.u64_d = sa(); }
            else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) { p.f64_a = reinterpret_cast<double *>(sa()); p.u64_b = sa(); }
            else { if (op == TENZZA_AGG_OP_MAX) p.u64_a = sa(); p.u64_b = sa(); }
        }
        if (so > 0u && HipFail(hipMemsetAsync(sbuf.ptr, 0x00, so, stream))) return false;
        const size_t ffo = so;
        for (uint32_t a = 0u; a < na; ++a) if (NormAggOp(sink_ir.aggs[a].agg_op) == TENZZA_AGG_OP_MIN && sink_ir.aggs[a].val_dtype != TENZZA_DTYPE_I128) h_soas[si].ptrs[a].u64_a = sa();
        if (so > ffo && HipFail(hipMemsetAsync(sbuf.As<uint8_t>() + ffo, 0xFF, so - ffo, stream))) return false;
        sbufs.push_back(std::move(sbuf));
    }
    if (HipFail(hipMemcpyAsync(d_soas, h_soas.data(), ns * sizeof(StageAggSoaDev), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_msink, &h_msink, sizeof(StageMultiSinkDev), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(d_flags, 0, (ns * 32u + 16u) * 4u, stream))) return false;
    const uint64_t *d_in_filt = desc.d_in_filter_bits_or_null; uint64_t nrows_arg = n;
    const uint32_t *d_abort = const_cast<const uint32_t *>(tenzza::runtime::GetActiveThreadCancelFlag()); const uint8_t *d_spreds = nullptr;
    void *kargs[] = {&d_kcols, &d_consts, &d_in_filt, &nrows_arg, &d_msink, &d_flags, &d_abort, &d_spreds};
    if (!mod->Launch(grid, kExprBlockThreads, stream, kargs)) return false;
    for (uint32_t si = 0u; si < ns; ++si) if (sink_ir.sub_sinks[si].key_mask) {
        const auto &ms = h_msink.sinks[si];
        detail::LaunchFusedBCountOccupied(stream, GridForN(ms.ht_cap + ms.extra_slots), ms.d_ht_k0, ms.d_ht_rep, ms.ht_cap, ms.extra_slots, sub_kps[si].key_words, &d_flags[2u + si]);
    }
    uint32_t h_cnt[16]{};
    if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(h_cnt, d_flags, 64u, hipMemcpyDeviceToHost, stream)) || HipFail(hipStreamSynchronize(stream))) return false;
    if (h_cnt[0]) { sg.Disarm(); rc_out = TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE; return true; }
    if (h_cnt[1]) return false;

    bool any_small = false; std::array<uint64_t, kStageMaxMultiSinks> out_gs{};
    for (uint32_t si = 0u; si < ns; ++si) { auto *ri = static_cast<TenzzaAggResultDesc *>(desc.sinks[si].sink_out_buf); out_gs[si] = sink_ir.sub_sinks[si].key_mask ? static_cast<uint64_t>(h_cnt[2u + si]) : 1ULL; ri->out_num_groups = out_gs[si]; if (out_gs[si] > ri->capacity_groups) any_small = true; }
    if (any_small) { sg.Disarm(); rc_out = TENZZA_EXPR_ERR_BUFFER_TOO_SMALL; return true; }
    if (HipFail(hipMemsetAsync(d_flags, 0, (ns * 32u + 16u) * 4u, stream))) return false;
    for (uint32_t si = 0u; si < ns; ++si) {
        const auto *pi = static_cast<const TenzzaAggPlanDesc *>(desc.sinks[si].sink_plan_desc); auto *ri = static_cast<TenzzaAggResultDesc *>(desc.sinks[si].sink_out_buf); uint32_t *sflg = &d_flags[16u + si * 32u];
        auto fill_aggs = [&](detail::FusedFinalAggDesc *dst) { for (uint32_t a = 0u; a < na; ++a) dst[a] = {static_cast<uint8_t>(NormAggOp(sink_ir.aggs[a].agg_op)), static_cast<uint8_t>(sink_ir.aggs[a].val_dtype), static_cast<uint8_t>(ri->out_agg_cols[a].dtype), static_cast<uint8_t>(IsIntAvgAgg(sink_ir.aggs[a]) ? 1u : 0u), ri->out_agg_cols[a].d_data, ri->out_agg_cols[a].d_valid_bits}; };
        if (!sink_ir.sub_sinks[si].key_mask) {
            h_afp[si].num_aggs = na; fill_aggs(h_afp[si].aggs);
            if (HipFail(hipMemcpyAsync(&d_afp[si], &h_afp[si], sizeof(detail::FusedA0FinalPlan), hipMemcpyHostToDevice, stream))) return false;
            detail::LaunchFusedA0Finalize(stream, &d_afp[si], h_msink.sinks[si].d_partials, grid, &sflg[12], &d_flags[0]); continue;
        }
        if (!out_gs[si]) continue;
        StreamScopedDeviceBuf occ(dev, stream); if (!occ.Alloc(out_gs[si] * 4ULL, dev, stream)) return false;
        const auto &ms = h_msink.sinks[si]; const auto &kp = sub_kps[si]; auto &bf = h_bfp[si];
        bf.soa = h_soas[si]; bf.num_keys = pi->num_keys; bf.num_aggs = na; bf.has_out_keys = ri->out_key_cols ? 1u : 0u; bf.key_words = kp.key_words;
        if (bf.has_out_keys) {
            uint8_t u2f[kStageMaxKeys]{}, fi = 0u;
            for (uint8_t u = 0u; u < sink_ir.num_keys; ++u) if (sink_ir.sub_sinks[si].key_mask & (1u << u)) u2f[u] = fi++;
            for (uint32_t k = 0u; k < pi->num_keys; ++k) { const uint8_t fidx = u2f[sub_uord[si][k]]; const auto &fp = kp.fields[fidx]; bf.keys[fidx] = {static_cast<uint8_t>(fp.dtype), fp.val_bits, fp.bit_offset, fp.has_null_bit, fp.null_bit_pos, fp.has_bias, fp.is_dict_code, kp.single_direct, fp.requires_rep_gather, {}, fp.bias_u64, work_cols[pi->keys[k].col_idx].d_data, ri->out_key_cols[k].d_data, ri->out_key_cols[k].d_valid_bits}; }
        }
        fill_aggs(bf.aggs);
        if (HipFail(hipMemcpyAsync(&d_bfp[si], &bf, sizeof(bf), hipMemcpyHostToDevice, stream))) return false;
        detail::LaunchFusedBCompactSlots(stream, GridForN(ms.ht_cap + ms.extra_slots), ms.d_ht_k0, ms.d_ht_rep, ms.ht_cap, ms.extra_slots, kp.key_words, occ.As<uint32_t>(), &sflg[0]);
        detail::LaunchFusedBFinalizeFromSlots(stream, GridForN(out_gs[si]), &d_bfp[si], occ.As<uint32_t>(), ms.d_ht_k0, ms.d_ht_k1, ms.d_ht_k2, ms.d_ht_rep, ms.ht_cap, out_gs[si], ri->d_rep_row_ids_out, &sflg[4], &sflg[12], &d_flags[0]);
        sbufs.push_back(std::move(occ));
    }
    std::vector<uint32_t> h_fin(ns * 32u + 16u, 0u);
    if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(h_fin.data(), d_flags, h_fin.size() * 4u, hipMemcpyDeviceToHost, stream)) || HipFail(hipStreamSynchronize(stream))) return false;
    sg.Disarm(); if (h_fin[0]) { rc_out = TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE; return true; }
    uint64_t tot = 0ULL;
    for (uint32_t si = 0u; si < ns; ++si) {
        const auto *pi = static_cast<const TenzzaAggPlanDesc *>(desc.sinks[si].sink_plan_desc); auto *ri = static_cast<TenzzaAggResultDesc *>(desc.sinks[si].sink_out_buf);
        const uint32_t *sflg = &h_fin[16u + si * 32u]; const uint64_t og = out_gs[si];
        ri->out_num_groups = og; ri->executed_variant = sink_ir.sub_sinks[si].key_mask ? TENZZA_AGG_VARIANT_A4_GLOBAL_HASH : TENZZA_AGG_VARIANT_A0_TREE_RLE;
        if (ri->out_key_cols) {
            uint8_t u2f[kStageMaxKeys]{}, fi = 0u; for (uint8_t u = 0u; u < sink_ir.num_keys; ++u) if (sink_ir.sub_sinks[si].key_mask & (1u << u)) u2f[u] = fi++;
            for (uint32_t k = 0u; k < pi->num_keys; ++k) { ri->out_key_cols[k].row_count = og; ri->out_key_cols[k].has_nulls = (og && sflg[4u + u2f[sub_uord[si][k]]]) ? 1u : 0u; }
        }
        for (uint32_t a = 0u; a < na; ++a) { ri->out_agg_cols[a].row_count = og; ri->out_agg_cols[a].has_nulls = (og && sflg[12u + a]) ? 1u : 0u; }
        if (res_out.per_sink_groups_out_or_null) res_out.per_sink_groups_out_or_null[si] = og; tot += og;
    }
    res_out.rows_processed = n; res_out.total_groups_out = tot; res_out.completed_sinks = ns; res_out.flags_out = 1u; rc_out = TENZZA_EXPR_OK; return true;
}
} // namespace

extern "C" {

TENZZA_INTERNAL_EXPORT int32_t tenzza_stage_exec_post_agg_topk(const TenzzaStagePostAggTopkDesc *desc, TenzzaStagePostAggTopkResult *res) try {
    if (res) { std::memset(res, 0, sizeof(*res)); res->struct_size = sizeof(*res); }
    if (!desc || !res || desc->struct_size != sizeof(*desc) || !ValidDevice(desc->device_id)) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
    if ((desc->flags & TENZZA_STAGE_POST_AGG_FLAG_DISABLE_SPECIALIZATIONS) || tenzza::runtime::IsSpecializationsDisabledEffective()) return SetRc(res, TENZZA_EXPR_ERR_UNSUPPORTED);
    if (tenzza::runtime::IsActiveThreadCancelled()) return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH);
    if ((desc->num_input_cols && !desc->input_cols) || desc->num_order_keys > TENZZA_SORT_MAX_KEYS ||
        (desc->num_order_keys && (!desc->order_key_flags || (!desc->order_key_col_indices && !desc->order_key_exprs_or_null))) ||
        (desc->num_out_cols && (!desc->out_cols || desc->num_out_cols > desc->num_input_cols))) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
    for (uint32_t k = 0u; k < desc->num_order_keys; ++k)
        if (!(desc->order_key_exprs_or_null && desc->order_key_exprs_or_null[k]) && (!desc->order_key_col_indices || desc->order_key_col_indices[k] >= desc->num_input_cols)) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
    res->d_out_row_ids = desc->d_out_row_ids; res->out_cols = desc->out_cols; res->num_out_cols = desc->num_out_cols;
    auto finish_empty = [&](uint64_t sv) {
        res->rows_after_having = sv; res->out_row_count = 0ULL;
        for (uint32_t c = 0u; c < desc->num_out_cols; ++c) { desc->out_cols[c].row_count = 0ULL; desc->out_cols[c].has_nulls = 0u; desc->out_cols[c].byte_count = 0ULL; }
        return SetRc(res, TENZZA_EXPR_OK);
    };
    const uint64_t n = desc->input_group_count; if (!n) return finish_empty(0ULL);
    int prev_dev = -1; (void)hipGetDevice(&prev_dev); if (HipFail(hipSetDevice(desc->device_id))) return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH);
    RestoreDev rdev{prev_dev, prev_dev >= 0 && prev_dev != desc->device_id}; hipStream_t stream = static_cast<hipStream_t>(desc->stream);
    std::vector<StreamScopedDeviceBuf> owned; std::vector<TenzzaColumnView> work(desc->num_input_cols);
    for (uint32_t c = 0u; c < desc->num_input_cols; ++c) if (const int32_t mrc = UnpackTransientView(desc->input_cols[c], desc->device_id, stream, owned, work[c]); mrc != TENZZA_EXPR_OK) return SetRc(res, mrc);
    StreamScopedDeviceBuf hbits(desc->device_id, stream); uint64_t surv = n; bool hstage = false;
    if (const int32_t hrc = EvalFilterMask(desc->having_expr_or_null, work.data(), desc->num_input_cols, n, desc->d_in_valid_bits_or_null, desc->device_id, stream, hbits, surv, hstage); hrc != TENZZA_EXPR_OK) return SetRc(res, hrc);
    const uint64_t *d_act = desc->having_expr_or_null ? hbits.As<uint64_t>() : desc->d_in_valid_bits_or_null;
    const bool hlim = (desc->flags & TENZZA_STAGE_POST_AGG_FLAG_HAS_LIMIT) != 0u;
    const uint64_t off_m = desc->offset_m;
    if (!surv || off_m >= surv || (hlim && !desc->limit_k)) return finish_empty(surv);
    const uint64_t exp_n = hlim ? std::min<uint64_t>(desc->limit_k, surv - off_m) : (surv - off_m);
    StreamScopedDeviceBuf ibuf(desc->device_id, stream); uint32_t *d_ids = desc->d_out_row_ids;
    if (!d_ids) { if (!ibuf.Alloc(exp_n * 4ULL, desc->device_id, stream)) return SetRc(res, TENZZA_EXPR_ERR_DEVICE_ALLOC); d_ids = ibuf.As<uint32_t>(); }
    uint64_t out_n = 0ULL; bool tstage = false;
    if (!desc->num_order_keys) {
        if (d_act) {
            StreamScopedDeviceBuf asv(desc->device_id, stream); if (!asv.Alloc(surv * 4ULL, desc->device_id, stream)) return SetRc(res, TENZZA_EXPR_ERR_DEVICE_ALLOC);
            uint64_t sn = 0ULL; if (const int32_t prc = tenzza_prim_select_nonzero(nullptr, d_act, n, asv.As<uint32_t>(), &sn, desc->device_id); prc != TENZZA_PRIM_OK) return SetRc(res, MapPrimRc(prc));
            out_n = (off_m >= sn) ? 0ULL : std::min<uint64_t>(exp_n, sn - off_m);
            if (out_n && (HipFail(hipMemcpyAsync(d_ids, asv.As<uint32_t>() + off_m, out_n * 4ULL, hipMemcpyDeviceToDevice, stream)) || HipFail(hipStreamSynchronize(stream)))) return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH);
        } else {
            TenzzaColumnView iv{}; iv.d_data = d_ids; iv.row_count = exp_n; iv.dtype = TENZZA_DTYPE_U32; iv.storage_kind = TENZZA_STORAGE_FLAT;
            if (const int32_t prc = tenzza_prim_elementwise_where(TENZZA_EW_ARANGE, nullptr, nullptr, nullptr, static_cast<int64_t>(off_m), 1LL, &iv, desc->device_id); prc != TENZZA_PRIM_OK) return SetRc(res, MapPrimRc(prc));
            out_n = exp_n;
        }
    } else {
        TenzzaTableDesc td{desc->num_input_cols, 0u, n, work.data()}; TenzzaSortKeySpec sk[TENZZA_SORT_MAX_KEYS]{};
        for (uint32_t k = 0u; k < desc->num_order_keys; ++k) { sk[k].col_idx = desc->order_key_col_indices ? desc->order_key_col_indices[k] : 0u; sk[k].order_flags = desc->order_key_flags[k]; }
        const bool lim_or_off = hlim || (off_m > 0ULL);
        TenzzaSortPlanDesc sp{desc->num_order_keys, static_cast<uint8_t>((desc->flags & TENZZA_STAGE_POST_AGG_FLAG_STABLE_TIEBREAK) ? 1u : 0u), static_cast<uint8_t>(lim_or_off ? 1u : 0u), {0u, 0u}, hlim ? desc->limit_k : exp_n, off_m, sk};
        int32_t src = TENZZA_SORT_OK;
        if (lim_or_off && desc->num_order_keys <= tenzza::jit::kStageMaxTopKKeys && sp.limit_k <= tenzza::jit::kStageMaxTopKBound && off_m <= tenzza::jit::kStageMaxTopKBound - sp.limit_k)
            src = tenzza::jit::TryRunStageBlockTopK(&td, &sp, desc->order_key_exprs_or_null, d_act, d_ids, &out_n, desc->device_id, &tstage);
        if (!tstage) src = tenzza_sort_multi_key_expr_filtered(&td, &sp, desc->order_key_exprs_or_null, d_act, d_ids, &out_n, desc->device_id);
        if (src != TENZZA_SORT_OK) return SetRc(res, MapSortRc(src));
    }
    for (uint32_t c = 0u; c < desc->num_out_cols; ++c)
        if (const int32_t grc = tenzza_prim_gather(&work[c], reinterpret_cast<const int32_t *>(d_ids), out_n, 0u, &desc->out_cols[c], desc->device_id); grc != TENZZA_PRIM_OK) return SetRc(res, MapPrimRc(grc));
    res->rows_after_having = surv; res->out_row_count = out_n; res->flags_out = (tstage ? 1u : 0u) | (hstage ? 2u : 0u);
    return SetRc(res, TENZZA_EXPR_OK);
} catch (...) { return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH); }

TENZZA_INTERNAL_EXPORT int32_t tenzza_stage_exec_hash_build(const TenzzaStageHashBuildDesc *desc, TenzzaStageHashBuildResult *res) try {
    if (res) { std::memset(res, 0, sizeof(*res)); res->struct_size = sizeof(*res); }
    if (!desc || !res || desc->struct_size != sizeof(*desc) || !ValidDevice(desc->device_id)) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
    if ((desc->flags & TENZZA_STAGE_HASH_BUILD_FLAG_DISABLE_SPECIALIZATIONS) || tenzza::runtime::IsSpecializationsDisabledEffective()) return SetRc(res, TENZZA_EXPR_ERR_UNSUPPORTED);
    if (tenzza::runtime::IsActiveThreadCancelled()) return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH);
    if (!desc->num_key_cols || desc->num_key_cols > tenzza::jit::kStageMaxKeys || (desc->num_input_cols && !desc->input_cols) ||
        (!desc->key_col_indices && !desc->key_exprs_or_null) || (desc->num_payload_cols && !desc->payload_col_indices) ||
        ((desc->d_ht_keys_buf || desc->d_ht_vals_buf) && !desc->ht_capacity) ||
        desc->row_count >= 0xFFFFFFFFULL || (desc->bloom_num_bits && (!desc->d_bloom_bits_out || (desc->bloom_num_bits & 31ULL)))) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
    for (uint32_t k = 0u; k < desc->num_key_cols; ++k) if (!(desc->key_exprs_or_null && desc->key_exprs_or_null[k]) && (!desc->key_col_indices || desc->key_col_indices[k] >= desc->num_input_cols)) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
    for (uint32_t p = 0u; p < desc->num_payload_cols; ++p) if (desc->payload_col_indices[p] >= desc->num_input_cols) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
    int prev_dev = -1; (void)hipGetDevice(&prev_dev); if (HipFail(hipSetDevice(desc->device_id))) return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH);
    RestoreDev rdev{prev_dev, prev_dev >= 0 && prev_dev != desc->device_id}; hipStream_t stream = static_cast<hipStream_t>(desc->stream);
    const uint64_t n = desc->row_count; const bool bbloom = ((desc->flags & TENZZA_STAGE_HASH_BUILD_FLAG_BUILD_BLOOM) != 0u) && desc->d_bloom_bits_out && desc->bloom_num_bits;
    auto finish_empty = [&](uint64_t cap) {
        if ((bbloom && HipFail(hipMemsetAsync(desc->d_bloom_bits_out, 0, desc->bloom_num_bits / 8ULL, stream))) || (desc->d_ht_vals_buf && cap && HipFail(hipMemsetAsync(desc->d_ht_vals_buf, 0xFF, cap * 4ULL, stream))) ||
            (desc->d_ht_keys_buf && cap && HipFail(hipMemsetAsync(desc->d_ht_keys_buf, 0xFF, cap * 8ULL, stream))) || HipFail(hipStreamSynchronize(stream))) return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH);
        res->ht_handle_out = desc->ht_handle_in; res->ht_capacity_out = cap; return SetRc(res, TENZZA_EXPR_OK);
    };
    if (!n) return finish_empty(desc->ht_capacity ? desc->ht_capacity : 64ULL);
    std::vector<StreamScopedDeviceBuf> owned; std::vector<TenzzaColumnView> work(desc->num_input_cols);
    for (uint32_t c = 0u; c < desc->num_input_cols; ++c) if (const int32_t mrc = UnpackTransientView(desc->input_cols[c], desc->device_id, stream, owned, work[c]); mrc != TENZZA_EXPR_OK) return SetRc(res, mrc);
    StreamScopedDeviceBuf fbuf(desc->device_id, stream); uint64_t surv = n; bool fstage = false;
    if (const int32_t frc = EvalFilterMask(desc->filter_expr_or_null, work.data(), desc->num_input_cols, n, desc->d_in_filter_bits_or_null, desc->device_id, stream, fbuf, surv, fstage); frc != TENZZA_EXPR_OK) return SetRc(res, frc);
    const uint64_t *d_act = desc->filter_expr_or_null ? fbuf.As<uint64_t>() : desc->d_in_filter_bits_or_null;
    const uint64_t cap = desc->ht_capacity ? desc->ht_capacity : NextPow2(std::max<uint64_t>(64ULL, surv * 2ULL));
    if (!surv) return finish_empty(cap);
    StageHbKeysParam kp{}; kp.num_keys = desc->num_key_cols;
    for (uint32_t k = 0u; k < desc->num_key_cols; ++k) {
        TenzzaColumnView kv{};
        if (desc->key_exprs_or_null && desc->key_exprs_or_null[k]) {
            if (const int32_t erc = EvalExprFlat(desc->key_exprs_or_null[k], work.data(), desc->num_input_cols, n, d_act, desc->device_id, stream, owned, kv); erc != TENZZA_EXPR_OK) return SetRc(res, erc);
        } else {
            kv = work[desc->key_col_indices[k]];
            if (kv.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
                const size_t eb = ElemBytes(kv.dtype); if (!eb) return SetRc(res, TENZZA_EXPR_ERR_UNSUPPORTED);
                StreamScopedDeviceBuf fd(desc->device_id, stream), fv(desc->device_id, stream);
                const bool nv = (kv.has_nulls != 0u) || (kv.d_indexed_row_ids != nullptr && kv.indexed_allow_null_sentinel != 0u);
                if (!fd.Alloc(n * eb, desc->device_id, stream) || (nv && !fv.Alloc(BitmaskWords(n) * 8ULL, desc->device_id, stream))) return SetRc(res, TENZZA_EXPR_ERR_DEVICE_ALLOC);
                TenzzaColumnView dst{}; dst.d_data = fd.ptr; dst.d_valid_bits = nv ? fv.As<uint64_t>() : nullptr; dst.row_count = n; dst.dtype = kv.dtype; dst.storage_kind = TENZZA_STORAGE_FLAT; dst.has_nulls = nv ? 1u : 0u;
                if (const int32_t grc = tenzza_prim_gather(&kv, kv.d_indexed_row_ids, n, kv.indexed_allow_null_sentinel, &dst, desc->device_id); grc != TENZZA_PRIM_OK) return SetRc(res, MapPrimRc(grc));
                owned.push_back(std::move(fd)); if (nv) owned.push_back(std::move(fv)); kv = dst;
            }
        }
        if (kv.storage_kind != TENZZA_STORAGE_FLAT || !IsScalarExprDType(kv.dtype) || !kv.d_data) return SetRc(res, TENZZA_EXPR_ERR_UNSUPPORTED);
        kp.keys[k] = {kv.d_data, kv.d_valid_bits, kv.dtype, static_cast<uint8_t>((kv.has_nulls && kv.d_valid_bits) ? 1u : 0u), {0u, 0u, 0u}};
    }
    const bool use_ch = (desc->d_ht_vals_buf && desc->d_ht_next_buf);
    StreamScopedDeviceBuf rbuf(desc->device_id, stream), cbuf(desc->device_id, stream), sbuf(desc->device_id, stream);
    uint32_t *d_rep = (desc->d_ht_vals_buf && !use_ch) ? static_cast<uint32_t *>(desc->d_ht_vals_buf) : nullptr;
    if (!d_rep) { if (!rbuf.Alloc(cap * 4ULL, desc->device_id, stream)) return SetRc(res, TENZZA_EXPR_ERR_DEVICE_ALLOC); d_rep = rbuf.As<uint32_t>(); }
    if (!cbuf.Alloc(cap * 4ULL, desc->device_id, stream) || !sbuf.Alloc(64ULL, desc->device_id, stream)) return SetRc(res, TENZZA_EXPR_ERR_DEVICE_ALLOC);
    if (HipFail(hipMemsetAsync(d_rep, 0xFF, cap * 4ULL, stream)) || HipFail(hipMemsetAsync(cbuf.ptr, 0, cap * 4ULL, stream)) || HipFail(hipMemsetAsync(sbuf.ptr, 0, 64ULL, stream)) ||
        (desc->d_ht_keys_buf && HipFail(hipMemsetAsync(desc->d_ht_keys_buf, 0xFF, cap * 8ULL, stream))) ||
        (use_ch && (HipFail(hipMemsetAsync(desc->d_ht_vals_buf, 0xFF, cap * 4ULL, stream)) || HipFail(hipMemsetAsync(desc->d_ht_next_buf, 0xFF, n * 4ULL, stream)))) ||
        (bbloom && HipFail(hipMemsetAsync(desc->d_bloom_bits_out, 0, desc->bloom_num_bits / 8ULL, stream)))) return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH);
    StageHashBuildKernel<<<GridForN(n), kExprBlockThreads, 0, stream>>>(
        kp, d_act, n, cap, static_cast<uint8_t>((desc->flags & TENZZA_STAGE_HASH_BUILD_FLAG_DEDUP_KEYS) ? 1u : 0u), d_rep, static_cast<uint64_t *>(desc->d_ht_keys_buf),
        use_ch ? static_cast<uint32_t *>(desc->d_ht_vals_buf) : nullptr, use_ch ? static_cast<uint32_t *>(desc->d_ht_next_buf) : nullptr, cbuf.As<uint32_t>(),
        bbloom ? static_cast<uint32_t *>(desc->d_bloom_bits_out) : nullptr, bbloom ? desc->bloom_num_bits : 0ULL, sbuf.As<unsigned long long>(), reinterpret_cast<uint32_t *>(sbuf.As<uint8_t>() + 16u));
    uint8_t h_st[32]{};
    if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(h_st, sbuf.ptr, sizeof(h_st), hipMemcpyDeviceToHost, stream)) || HipFail(hipStreamSynchronize(stream))) return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH);
    unsigned long long c64[2]{}; uint32_t s32[2]{}; std::memcpy(c64, h_st, 16u); std::memcpy(s32, h_st + 16u, 8u);
    if (s32[1]) return SetRc(res, TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE);
    res->ht_handle_out = desc->ht_handle_in; res->inserted_rows_out = c64[0]; res->unique_keys_out = c64[1];
    res->ht_capacity_out = cap; res->max_chain_out = s32[0]; res->flags_out = (fstage ? 1u : 0u) | (bbloom ? 2u : 0u);
    return SetRc(res, TENZZA_EXPR_OK);
} catch (...) { return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH); }

TENZZA_INTERNAL_EXPORT int32_t tenzza_stage_exec_multi_sink(const TenzzaStageMultiSinkDesc *desc, TenzzaStageMultiSinkResult *res) try {
    if (res) { uint64_t *ps = res->per_sink_groups_out_or_null; std::memset(res, 0, sizeof(*res)); res->struct_size = sizeof(*res); res->per_sink_groups_out_or_null = ps; }
    if (!desc || !res || desc->struct_size != sizeof(*desc) || !ValidDevice(desc->device_id)) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
    if ((desc->flags & TENZZA_STAGE_MULTI_SINK_FLAG_DISABLE_SPECIALIZATIONS) || tenzza::runtime::IsSpecializationsDisabledEffective()) return SetRc(res, TENZZA_EXPR_ERR_UNSUPPORTED);
    if (tenzza::runtime::IsActiveThreadCancelled()) return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH);
    if (!desc->num_sinks || !desc->sinks || (desc->num_input_cols && !desc->input_cols) || (desc->num_shared_exprs && !desc->shared_exprs_or_null)) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
    for (uint32_t si = 0u; si < desc->num_sinks; ++si) {
        const auto &it = desc->sinks[si];
        if (it.struct_size != sizeof(TenzzaStageMultiSinkItem) || !it.sink_plan_desc || it.sink_plan_bytes < sizeof(TenzzaAggPlanDesc) || !it.sink_out_buf || it.sink_out_cap_bytes < sizeof(TenzzaAggResultDesc)) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
        const auto *pi = static_cast<const TenzzaAggPlanDesc *>(it.sink_plan_desc); const auto *ri = static_cast<const TenzzaAggResultDesc *>(it.sink_out_buf);
        if (!pi->num_aggs || !pi->aggs || !ri->out_agg_cols || (pi->num_keys && !pi->keys)) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
        for (uint32_t a = 0u; a < pi->num_aggs; ++a)
            if (ri->out_agg_cols[a].storage_kind != TENZZA_STORAGE_FLAT || (ri->capacity_groups && !ri->out_agg_cols[a].d_data)) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
        if (ri->out_key_cols) for (uint32_t k = 0u; k < pi->num_keys; ++k)
            if (ri->out_key_cols[k].storage_kind != TENZZA_STORAGE_FLAT || (ri->capacity_groups && !ri->out_key_cols[k].d_data)) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG);
    }
    int prev_dev = -1; (void)hipGetDevice(&prev_dev); if (HipFail(hipSetDevice(desc->device_id))) return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH);
    RestoreDev rdev{prev_dev, prev_dev >= 0 && prev_dev != desc->device_id}; hipStream_t stream = static_cast<hipStream_t>(desc->stream);
    std::vector<StreamScopedDeviceBuf> owned; std::vector<TenzzaColumnView> work(desc->num_input_cols);
    for (uint32_t c = 0u; c < desc->num_input_cols; ++c) if (const int32_t mrc = UnpackTransientView(desc->input_cols[c], desc->device_id, stream, owned, work[c]); mrc != TENZZA_EXPR_OK) return SetRc(res, mrc);
    for (uint32_t e = 0u; e < desc->num_shared_exprs; ++e) {
        if (!desc->shared_exprs_or_null[e]) return SetRc(res, TENZZA_EXPR_ERR_INVALID_ARG); TenzzaColumnView ev{};
        if (const int32_t erc = EvalExprFlat(desc->shared_exprs_or_null[e], work.data(), desc->num_input_cols, desc->row_count, desc->d_in_filter_bits_or_null, desc->device_id, stream, owned, ev); erc != TENZZA_EXPR_OK) return SetRc(res, erc);
        work.push_back(ev);
    }
    int32_t fast_rc = TENZZA_EXPR_OK;
    if (TryRunStageMultiSinkFast(*desc, work, stream, *res, fast_rc)) return SetRc(res, fast_rc);
    StreamScopedDeviceBuf fbuf(desc->device_id, stream); uint64_t surv = desc->row_count; bool fstage = false;
    if (desc->row_count && desc->filter_expr_or_null)
        if (const int32_t frc = EvalFilterMask(desc->filter_expr_or_null, work.data(), static_cast<uint32_t>(work.size()), desc->row_count, desc->d_in_filter_bits_or_null, desc->device_id, stream, fbuf, surv, fstage); frc != TENZZA_EXPR_OK) return SetRc(res, frc);
    const uint64_t *d_smask = (desc->row_count && desc->filter_expr_or_null) ? fbuf.As<uint64_t>() : desc->d_in_filter_bits_or_null;
    TenzzaTableDesc td{static_cast<uint32_t>(work.size()), 0u, desc->row_count, work.empty() ? nullptr : work.data()};
    uint64_t tot = 0ULL; uint32_t done = 0u; bool any_small = false;
    for (uint32_t si = 0u; si < desc->num_sinks; ++si) {
        TenzzaAggPlanDesc lp = *static_cast<const TenzzaAggPlanDesc *>(desc->sinks[si].sink_plan_desc);
        auto *ri = static_cast<TenzzaAggResultDesc *>(desc->sinks[si].sink_out_buf);
        if (desc->filter_expr_or_null || !lp.d_global_filter_bitmask_or_null) lp.d_global_filter_bitmask_or_null = d_smask;
        const int32_t arc = tenzza_agg_eval(&td, &lp, ri, desc->device_id);
        if (arc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) { any_small = true; continue; }
        if (arc != TENZZA_AGG_OK) return SetRc(res, MapAggRc(arc));
        if (res->per_sink_groups_out_or_null) res->per_sink_groups_out_or_null[si] = ri->out_num_groups;
        tot += ri->out_num_groups; ++done;
    }
    if (any_small) return SetRc(res, TENZZA_EXPR_ERR_BUFFER_TOO_SMALL);
    res->rows_processed = desc->row_count; res->total_groups_out = tot; res->completed_sinks = done; res->flags_out = fstage ? 2u : 0u;
    return SetRc(res, TENZZA_EXPR_OK);
} catch (...) { return SetRc(res, TENZZA_EXPR_ERR_KERNEL_LAUNCH); }

} // extern "C"
