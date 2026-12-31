// SPDX-License-Identifier: Apache-2.0
// Bounded Top-N C ABI entrypoint + StageIR BlockTopKSink GPU executor & 2nd-pass merge.
// Exports: tenzza_sort_tiny_alu_topn
// Primary path: StageIR BlockTopKSink (K+M <= 512, 1..4 fixed numeric keys, optional inline
// key expressions & filter bitmask) with GPU Batcher bitonic 2nd-pass merge.
// Clean fallback: tenzza_sort_multi_key_expr_filtered / tenzza_sort_multi_key_filtered.
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "tenzza_expr_api.h"
#include "tenzza_sort_api.h"
#include "expr/jit_codegen/rtc_loader.hpp"
#include "expr/jit_codegen/stage_bricks_topk_scatter_sink.hpp"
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
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tenzza::jit {
namespace {

constexpr uint32_t kTopKBlockThreads = 256u;
constexpr size_t kTopKAlign = 256u;

inline size_t AlignUpTopK(size_t n) noexcept { return (n + kTopKAlign - 1u) & ~(kTopKAlign - 1u); }

inline bool HipFailTopK(hipError_t e) noexcept {
    if (e == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline bool IsFixed64SortDType(int32_t dt) noexcept {
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL;
}

struct RestoreTopKDevice {
    int prev = -1;
    bool restore = false;
    ~RestoreTopKDevice() {
        if (restore) (void)hipSetDevice(prev);
    }
};

struct MergeTopKSoaView {
    uint64_t *rid;
    uint64_t *k[kStageMaxTopKKeys];
    uint8_t *meta;
};

__device__ __forceinline__ bool MergeTopKLess(const MergeTopKSoaView &a, uint32_t ia,
                                              const MergeTopKSoaView &b, uint32_t ib,
                                              uint32_t num_keys) {
    const uint8_t ma = a.meta[ia], mb = b.meta[ib];
    const bool ea = (ma & 0x80u) != 0u, eb = (mb & 0x80u) != 0u;
    if (ea != eb) return !ea;
    if (ea) return false;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const uint32_t na = (ma >> k) & 1u, nb = (mb >> k) & 1u;
        if (na != nb) return na < nb;
        const uint64_t ka = a.k[k][ia], kb = b.k[k][ib];
        if (ka != kb) return ka < kb;
    }
    return a.rid[ia] < b.rid[ib];
}

__device__ __forceinline__ void MergeTopKCopy(const MergeTopKSoaView &dst, uint32_t di,
                                              const MergeTopKSoaView &src, uint32_t si,
                                              uint32_t num_keys) {
    dst.rid[di] = src.rid[si];
    dst.meta[di] = src.meta[si];
    for (uint32_t k = 0u; k < num_keys; ++k) dst.k[k][di] = src.k[k][si];
}

__device__ __forceinline__ void MergeTopKSwap(const MergeTopKSoaView &v, uint32_t i, uint32_t j,
                                              uint32_t num_keys) {
    const uint64_t tr = v.rid[i]; v.rid[i] = v.rid[j]; v.rid[j] = tr;
    const uint8_t tm = v.meta[i]; v.meta[i] = v.meta[j]; v.meta[j] = tm;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const uint64_t tk = v.k[k][i]; v.k[k][i] = v.k[k][j]; v.k[k][j] = tk;
    }
}

__device__ __noinline__ void MergeTopKBitonicSortAsc(const MergeTopKSoaView &v, uint32_t len,
                                                     uint32_t num_keys, uint32_t tid) {
    for (uint32_t k = 2u; k <= len; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < len) {
                const uint32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const bool asc = ((tid & k) == 0u);
                    if (asc ? MergeTopKLess(v, ixj, v, tid, num_keys)
                            : MergeTopKLess(v, tid, v, ixj, num_keys)) {
                        MergeTopKSwap(v, tid, ixj, num_keys);
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __noinline__ void MergeTopKBitonicMerge(const MergeTopKSoaView &v, uint32_t base,
                                                   uint32_t len, bool dir_asc,
                                                   uint32_t num_keys, uint32_t tid) {
    for (uint32_t j = len >> 1u; j > 0u; j >>= 1u) {
        for (uint32_t i = tid; i < len; i += kTopKBlockThreads) {
            const uint32_t ixj = i ^ j;
            if (ixj > i) {
                const uint32_t p0 = base + i, p1 = base + ixj;
                if (dir_asc ? MergeTopKLess(v, p1, v, p0, num_keys)
                            : MergeTopKLess(v, p0, v, p1, num_keys)) {
                    MergeTopKSwap(v, p0, p1, num_keys);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void StageTopKGlobalMergeKernel(const StageTopKBlockCand *__restrict__ d_cands,
                                           uint32_t total_cands,
                                           uint32_t cap_m,
                                           uint32_t k_eff,
                                           uint32_t offset_m,
                                           uint32_t limit_k,
                                           uint32_t num_keys,
                                           const uint32_t *__restrict__ d_flags,
                                           uint32_t *__restrict__ d_out_row_ids,
                                           uint32_t *__restrict__ d_out_count) {
    __shared__ uint64_t s_best_rid[kStageMaxTopKBound];
    __shared__ uint64_t s_best_k[kStageMaxTopKKeys][kStageMaxTopKBound];
    __shared__ uint8_t s_best_meta[kStageMaxTopKBound];
    __shared__ uint64_t s_tile_rid[kTopKBlockThreads];
    __shared__ uint64_t s_tile_k[kStageMaxTopKKeys][kTopKBlockThreads];
    __shared__ uint8_t s_tile_meta[kTopKBlockThreads];
    __shared__ uint32_t s_any;

    const uint32_t tid = threadIdx.x;
    if (d_flags != nullptr && (d_flags[0] != 0u || d_flags[1] != 0u)) {
        if (tid == 0u && d_out_count != nullptr) *d_out_count = 0u;
        return;
    }

    for (uint32_t i = tid; i < cap_m; i += kTopKBlockThreads) {
        s_best_rid[i] = ~0ULL;
        s_best_meta[i] = 0x80u;
        for (uint32_t k = 0u; k < kStageMaxTopKKeys; ++k) s_best_k[k][i] = 0ULL;
    }
    __syncthreads();

    MergeTopKSoaView v_best{s_best_rid, {s_best_k[0], s_best_k[1], s_best_k[2], s_best_k[3]}, s_best_meta};
    MergeTopKSoaView v_tile{s_tile_rid, {s_tile_k[0], s_tile_k[1], s_tile_k[2], s_tile_k[3]}, s_tile_meta};
    const uint32_t batch_b = (cap_m <= 256u) ? 256u : 128u;

    for (uint32_t base = 0u; base < total_cands; base += batch_b) {
        if (tid == 0u) s_any = 0u;
        __syncthreads();
        if (tid < batch_b) {
            const uint32_t idx = base + tid;
            if (idx < total_cands && d_cands[idx].valid != 0u) {
                const StageTopKBlockCand c = d_cands[idx];
                uint8_t m = 0u;
                for (uint32_t k = 0u; k < num_keys; ++k) {
                    if (c.nulls[k] != 0u) m |= static_cast<uint8_t>(1u << k);
                    s_tile_k[k][tid] = c.keys[k];
                }
                s_tile_rid[tid] = c.row_id;
                s_tile_meta[tid] = m;
                atomicOr(&s_any, 1u);
            } else {
                s_tile_rid[tid] = ~0ULL;
                s_tile_meta[tid] = 0x80u;
                for (uint32_t k = 0u; k < num_keys; ++k) s_tile_k[k][tid] = 0ULL;
            }
        }
        __syncthreads();

        if (s_any != 0u) {
            MergeTopKBitonicSortAsc(v_tile, batch_b, num_keys, tid);
            if (cap_m <= 256u) {
                if (tid < cap_m) {
                    const uint32_t bi = (cap_m - 1u) - tid;
                    if (MergeTopKLess(v_tile, bi, v_best, tid, num_keys)) {
                        MergeTopKCopy(v_best, tid, v_tile, bi, num_keys);
                    }
                }
                __syncthreads();
                MergeTopKBitonicMerge(v_best, 0u, cap_m, true, num_keys, tid);
            } else {
                if (tid < 128u) {
                    const uint32_t ai = 384u + tid, bi = 127u - tid;
                    if (MergeTopKLess(v_tile, bi, v_best, ai, num_keys)) {
                        MergeTopKCopy(v_best, ai, v_tile, bi, num_keys);
                    }
                }
                __syncthreads();
                MergeTopKBitonicMerge(v_best, 384u, 128u, false, num_keys, tid);
                MergeTopKBitonicMerge(v_best, 256u, 256u, false, num_keys, tid);
                MergeTopKBitonicMerge(v_best, 0u, 512u, true, num_keys, tid);
            }
        } else {
            __syncthreads();
        }
    }

    uint32_t valid_cnt = 0u;
    for (uint32_t i = 0u; i < k_eff; ++i) {
        if ((s_best_meta[i] & 0x80u) != 0u) break;
        ++valid_cnt;
    }
    const uint32_t emit =
        (valid_cnt > offset_m) ? ((valid_cnt - offset_m < limit_k) ? (valid_cnt - offset_m) : limit_k) : 0u;
    if (d_out_row_ids != nullptr) {
        for (uint32_t i = tid; i < emit; i += kTopKBlockThreads) {
            d_out_row_ids[i] = static_cast<uint32_t>(s_best_rid[offset_m + i]);
        }
    }
    if (tid == 0u && d_out_count != nullptr) {
        *d_out_count = emit;
    }
}

int32_t TryRunStageBlockTopKWithFilter(const TenzzaTableDesc *input_table,
                                       const TenzzaSortPlanDesc *plan,
                                       const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
                                       const TenzzaExprProgramDesc *filter_prog_or_null,
                                       const uint64_t *d_filter_bitmask_or_null,
                                       uint32_t *d_out_row_ids,
                                       uint64_t *h_out_count,
                                       int32_t device_id,
                                       bool *out_handled) {
    if (!out_handled) return TENZZA_SORT_ERR_INVALID_ARG;
    *out_handled = false;

    if (!input_table || !plan || !h_out_count || !plan->keys || !RtcAvailable()) {
        return TENZZA_SORT_OK;
    }
    if (input_table->num_cols > 0u && !input_table->cols) {
        return TENZZA_SORT_OK;
    }
    if (plan->has_limit == 0u || plan->limit_k == 0ULL ||
        plan->num_keys == 0u || plan->num_keys > kStageMaxTopKKeys) {
        return TENZZA_SORT_OK;
    }
    if (plan->limit_k > kStageMaxTopKBound || plan->offset_m > kStageMaxTopKBound ||
        plan->limit_k + plan->offset_m > kStageMaxTopKBound) {
        return TENZZA_SORT_OK;
    }

    const uint64_t rows = input_table->row_count;
    if (rows > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_SORT_OK;
    }
    if (tenzza::runtime::IsSpecializationsDisabledEffective(nullptr)) return TENZZA_SORT_OK;
    if (filter_prog_or_null != nullptr) {
        if (filter_prog_or_null->collation_is_non_binary != 0u) {
            *out_handled = true;
            return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
        }
        if (tenzza::runtime::IsSpecializationsDisabledEffective(filter_prog_or_null)) {
            return TENZZA_SORT_OK;
        }
        if (filter_prog_or_null->num_instructions == 0u ||
            filter_prog_or_null->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
            filter_prog_or_null->num_inputs > input_table->num_cols ||
            filter_prog_or_null->output_dtype != TENZZA_DTYPE_BOOL) {
            return TENZZA_SORT_OK;
        }
    }

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaSortKeySpec &ks = plan->keys[k];
        const TenzzaExprProgramDesc *kp =
            (key_expr_progs_or_null != nullptr) ? key_expr_progs_or_null[k] : nullptr;
        if (ks.collation_is_non_binary != 0u || (kp != nullptr && kp->collation_is_non_binary != 0u)) {
            *out_handled = true;
            return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
        }
        if (ks.use_exact_lex_dict != 0u) return TENZZA_SORT_OK;
        if (kp != nullptr) {
            if (tenzza::runtime::IsSpecializationsDisabledEffective(kp)) return TENZZA_SORT_OK;
            if (kp->num_instructions == 0u ||
                kp->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
                kp->num_inputs > input_table->num_cols) {
                *out_handled = true;
                return TENZZA_SORT_ERR_INVALID_ARG;
            }
            if (!IsFixed64SortDType(static_cast<int32_t>(kp->output_dtype))) return TENZZA_SORT_OK;
        } else {
            if (ks.col_idx >= input_table->num_cols ||
                input_table->cols[ks.col_idx].row_count != rows) {
                *out_handled = true;
                return TENZZA_SORT_ERR_INVALID_ARG;
            }
            if (!IsFixed64SortDType(input_table->cols[ks.col_idx].dtype)) return TENZZA_SORT_OK;
        }
    }

    if (rows == 0ULL) {
        *h_out_count = 0ULL;
        *out_handled = true;
        return TENZZA_SORT_OK;
    }

    const bool block = ShouldBlockStageCompile() || IsStageTopNForced();
    if (!block && rows < StageMinRowsThreshold()) return TENZZA_SORT_OK;

    StageGpuColTable col_tbl{};
    col_tbl.row_count = rows;
    col_tbl.device_id = device_id;

    StageTopKBuildInput tspec{};
    tspec.has_input_filter_bitmask = (d_filter_bitmask_or_null != nullptr);
    tspec.limit_k = static_cast<uint32_t>(plan->limit_k);
    tspec.offset_m = static_cast<uint32_t>(plan->offset_m);
    tspec.stable_tiebreak = (plan->stable_tiebreak != 0u) ? 1u : 0u;
    tspec.num_keys = plan->num_keys;
    if (filter_prog_or_null != nullptr) {
        const uint32_t eff_in = (filter_prog_or_null->num_inputs > 0u)
                                    ? static_cast<uint32_t>(filter_prog_or_null->num_inputs)
                                    : input_table->num_cols;
        if (eff_in > input_table->num_cols ||
            !col_tbl.ResolveProgramInputs(*filter_prog_or_null, input_table->cols, eff_in,
                                          tspec.filter_col_map)) {
            return TENZZA_SORT_OK;
        }
        tspec.filter_prog = filter_prog_or_null;
    }

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaSortKeySpec &ks = plan->keys[k];
        const TenzzaExprProgramDesc *kp =
            (key_expr_progs_or_null != nullptr) ? key_expr_progs_or_null[k] : nullptr;
        tspec.key_desc[k] = ((ks.order_flags & TENZZA_ORDER_DESC) != 0u) ? 1u : 0u;
        tspec.key_nulls_first[k] = ((ks.order_flags & TENZZA_ORDER_NULLS_LAST) == 0u) ? 1u : 0u;
        if (kp != nullptr) {
            const int32_t kdt = static_cast<int32_t>(kp->output_dtype);
            if (!IsFixed64SortDType(kdt)) return TENZZA_SORT_OK;
            const uint32_t eff_in = (kp->num_inputs > 0u) ? static_cast<uint32_t>(kp->num_inputs)
                                                          : input_table->num_cols;
            if (eff_in > input_table->num_cols) return TENZZA_SORT_OK;
            if (!col_tbl.ResolveProgramInputs(*kp, input_table->cols, eff_in, tspec.key_col_maps[k])) {
                return TENZZA_SORT_OK;
            }
            tspec.key_progs[k] = kp;
            tspec.key_dtypes[k] = kdt;
        } else {
            if (ks.col_idx >= input_table->num_cols) return TENZZA_SORT_OK;
            const TenzzaColumnView &cv = input_table->cols[ks.col_idx];
            if (!IsFixed64SortDType(cv.dtype)) return TENZZA_SORT_OK;
            uint32_t ridx = 0u;
            if (!col_tbl.ResolveScalarView(cv, cv.dtype, ridx)) return TENZZA_SORT_OK;
            tspec.key_resolved_idx[k] = ridx;
            tspec.key_dtypes[k] = cv.dtype;
        }
    }

    StageBuiltPlan built{};
    std::string err;
    if (!BuildTopKStage(tspec, col_tbl.host_inputs, built, err)) return TENZZA_SORT_OK;
    if (built.canonical_ir.num_string_preds != 0u) return TENZZA_SORT_OK;

    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (HipFailTopK(hipSetDevice(device_id))) return TENZZA_SORT_OK;
    RestoreTopKDevice restore_dev{prev_dev, prev_dev >= 0 && prev_dev != device_id};

    std::string arch;
#ifdef TENZZA_GPU_BACKEND_ROCM
    hipDeviceProp_t prop{};
    if (HipFailTopK(hipGetDeviceProperties(&prop, device_id))) return TENZZA_SORT_OK;
    arch = prop.gcnArchName;
#endif

    const bool allow_enqueue = block || (rows >= StageColdCompileMinRowsThreshold());
    std::shared_ptr<CompiledJitModule> module;
    const StageCacheStatus cst = AcquireStageModule(
        built.canonical_ir, built.signature, device_id, arch, block, module, true, allow_enqueue);
    if (!StageCacheStatusHasModule(cst) || !module) return TENZZA_SORT_OK;

    StageKernelColsHost h_kcols{};
    col_tbl.PopulateKernelColsHost(built, h_kcols);

    const uint32_t k_eff = tspec.limit_k + tspec.offset_m;
    const StageTopKSmemPlan smem_plan = PlanStageTopKSmem(tspec.num_keys, k_eff);
    if (smem_plan.dyn_smem_bytes == 0u ||
        smem_plan.dyn_smem_bytes > module->MaxDynamicSharedMemoryBytes() ||
        !module->SetMaxDynamicSharedMemoryBytes(smem_plan.dyn_smem_bytes)) {
        return TENZZA_SORT_OK;
    }
    const uint32_t cap_m = smem_plan.cap_m;
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint32_t hw_cap = std::max<uint32_t>(256u, prof.multiprocessor_count * 8u);
    const uint32_t grid_cap = std::min<uint32_t>(hw_cap, (k_eff > 128u) ? 128u : 256u);
    const uint64_t row_blocks = (rows + kTopKBlockThreads - 1ULL) / kTopKBlockThreads;
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>(grid_cap, std::max<uint64_t>(1ULL, row_blocks)));
    const uint32_t total_cands = grid * k_eff;

    const size_t kcols_bytes = StageKernelColsStageBytes(h_kcols);
    const size_t const_bytes = std::max<size_t>(1u, built.bindings.words.size()) * sizeof(uint64_t);
    const size_t meta_bytes = kcols_bytes + AlignUpTopK(const_bytes) +
                              AlignUpTopK(static_cast<size_t>(grid) * sizeof(uint32_t)) + kTopKAlign;
    const size_t host_bytes = std::max<size_t>(4096u, meta_bytes + kTopKAlign);

    tenzza::runtime::DefaultStreamFence fence;
    auto lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, meta_bytes, device_id);
    if (!lease || !lease.Ensure(meta_bytes, host_bytes, device_id)) return TENZZA_SORT_OK;
    hipStream_t stream = lease.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_SORT_OK;

    tenzza::runtime::StreamScopedDeviceBuf cands_buf(device_id, stream);
    const size_t cands_req = AlignUpTopK(static_cast<size_t>(total_cands) * sizeof(StageTopKBlockCand));
    if (!cands_buf.Alloc(static_cast<uint64_t>(cands_req), device_id, stream)) {
        return TENZZA_SORT_OK;
    }

    uint8_t *d_base = lease.d_base();
    const size_t d_cap = lease.d_cap();
    size_t d_off = 0u;
    uint8_t *h_stage = lease.h_meta();
    size_t h_off = 0u;
    StageKernelCols *d_kcols = nullptr;
    if (!StageKernelColsUploadAsync(h_kcols, d_base, d_cap, d_off, h_stage, h_off,
                                    static_cast<void *>(stream), d_kcols)) {
        return TENZZA_SORT_OK;
    }

    auto alloc_dev = [&](size_t bytes) -> uint8_t * {
        const size_t need = AlignUpTopK(bytes);
        if (need > d_cap - d_off) return nullptr;
        uint8_t *p = d_base + d_off;
        d_off += need;
        return p;
    };
    auto *d_consts = reinterpret_cast<uint64_t *>(alloc_dev(const_bytes));
    auto *d_block_counts = reinterpret_cast<uint32_t *>(alloc_dev(static_cast<size_t>(grid) * sizeof(uint32_t)));
    auto *d_flags = reinterpret_cast<uint32_t *>(alloc_dev(sizeof(uint32_t) * 4u));
    if (!d_consts || !d_block_counts || !d_flags) return TENZZA_SORT_OK;

    const size_t off_consts = h_off;
    const size_t off_flags_out = off_consts + AlignUpTopK(const_bytes);
    if (!built.bindings.words.empty()) {
        std::memcpy(h_stage + off_consts, built.bindings.words.data(),
                    built.bindings.words.size() * sizeof(uint64_t));
    } else {
        std::memset(h_stage + off_consts, 0, sizeof(uint64_t));
    }

    tenzza::runtime::StreamSyncGuard sync_guard;
    sync_guard.Arm(stream);
    if (HipFailTopK(hipMemcpyAsync(d_consts, h_stage + off_consts, const_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFailTopK(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream))) {
        return TENZZA_SORT_OK;
    }

    const uint64_t *d_in_filt = d_filter_bitmask_or_null;
    uint64_t num_rows_arg = rows;
    auto *d_cands = cands_buf.As<StageTopKBlockCand>();
    const uint32_t *d_abort_flag =
        const_cast<const uint32_t *>(tenzza::runtime::GetActiveThreadCancelFlag());
    const uint8_t *d_string_preds = nullptr;
    uint32_t limit_k_arg = tspec.limit_k;
    uint32_t offset_m_arg = tspec.offset_m;
    void *kargs[] = {&d_kcols, &d_consts, &d_in_filt, &num_rows_arg, &d_cands,
                     &d_block_counts, &d_flags, &d_abort_flag, &d_string_preds,
                     &limit_k_arg, &offset_m_arg};
    if (!module->Launch(grid, kTopKBlockThreads, stream, kargs, smem_plan.dyn_smem_bytes)) {
        return TENZZA_SORT_OK;
    }

    StageTopKGlobalMergeKernel<<<1u, kTopKBlockThreads, 0, stream>>>(
        d_cands, total_cands, cap_m, k_eff, tspec.offset_m, tspec.limit_k, tspec.num_keys,
        d_flags, d_out_row_ids, &d_flags[2]);

    uint32_t h_res[3]{};
    if (HipFailTopK(hipGetLastError()) ||
        HipFailTopK(hipMemcpyAsync(h_stage + off_flags_out, d_flags, sizeof(h_res),
                                   hipMemcpyDeviceToHost, stream)) ||
        HipFailTopK(hipStreamSynchronize(stream))) {
        return TENZZA_SORT_OK;
    }
    sync_guard.Disarm();
    std::memcpy(h_res, h_stage + off_flags_out, sizeof(h_res));
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *out_handled = true;
        return TENZZA_ERR_CANCELLED;
    }
    if (h_res[0] != 0u || h_res[1] != 0u) return TENZZA_SORT_OK;

    *h_out_count = static_cast<uint64_t>(h_res[2]);
    *out_handled = true;
    return TENZZA_SORT_OK;
}

} // namespace

int32_t TryRunStageBlockTopK(const TenzzaTableDesc *input_table,
                             const TenzzaSortPlanDesc *plan,
                             const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
                             const uint64_t *d_filter_bitmask_or_null,
                             uint32_t *d_out_row_ids,
                             uint64_t *h_out_count,
                             int32_t device_id,
                             bool *out_handled) {
    return TryRunStageBlockTopKWithFilter(input_table, plan, key_expr_progs_or_null, nullptr,
                                          d_filter_bitmask_or_null, d_out_row_ids, h_out_count,
                                          device_id, out_handled);
}

} // namespace tenzza::jit

namespace tenzza::sort::tiny_topn {
namespace {

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_SORT_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_SORT_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TENZZA_SORT_ERR_INVALID_ARG;
    return TENZZA_SORT_OK;
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline size_t FixedWidthForSortDType(int32_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL:
        return 1u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:
        return 2u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
        return 4u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:
        return 8u;
    default:
        return 0u;
    }
}

inline int32_t MapExprStatusToSortStatus(int32_t erc) {
    switch (erc) {
    case TENZZA_EXPR_OK:
        return TENZZA_SORT_OK;
    case TENZZA_EXPR_ERR_NON_BINARY_COLLATION:
        return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
    case TENZZA_EXPR_ERR_DEVICE_ALLOC:
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    case TENZZA_EXPR_ERR_INVALID_ARG:
        return TENZZA_SORT_ERR_INVALID_ARG;
    case TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE:
    case TENZZA_EXPR_ERR_UNSUPPORTED:
        return TENZZA_SORT_ERR_UNSUPPORTED;
    default:
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
}

inline int32_t EvalSortKeyExprToFlatView(const TenzzaExprProgramDesc *prog,
                                         const TenzzaTableDesc *input_table,
                                         const uint64_t *d_filter_bitmask_or_null,
                                         int32_t device_id,
                                         std::vector<tenzza::runtime::StreamScopedDeviceBuf> &temp_bufs,
                                         TenzzaColumnView &view_out) {
    const uint64_t n = input_table->row_count;
    const int32_t out_dt = static_cast<int32_t>(prog->output_dtype);
    const size_t elem_w = FixedWidthForSortDType(out_dt);
    if (elem_w == 0u) return TENZZA_SORT_ERR_UNSUPPORTED;

    view_out = TenzzaColumnView{};
    view_out.row_count = n;
    view_out.dtype = out_dt;
    view_out.storage_kind = TENZZA_STORAGE_FLAT;
    view_out.has_nulls = 1u;

    size_t data_bytes = 0u;
    if (MulOverflow(static_cast<size_t>(n), elem_w, &data_bytes)) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }
    const size_t valid_words = static_cast<size_t>((n + 63ULL) >> 6u);
    size_t valid_bytes = 0u;
    if (MulOverflow(valid_words, sizeof(uint64_t), &valid_bytes)) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }
    tenzza::runtime::StreamScopedDeviceBuf data_buf(device_id, nullptr);
    tenzza::runtime::StreamScopedDeviceBuf valid_buf(device_id, nullptr);
    if (!data_buf.Alloc(static_cast<uint64_t>(data_bytes == 0u ? 16u : data_bytes)) ||
        !valid_buf.Alloc(static_cast<uint64_t>(valid_bytes == 0u ? 16u : valid_bytes))) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }

    view_out.d_data = data_buf.ptr;
    view_out.d_valid_bits = valid_buf.As<uint64_t>();
    temp_bufs.push_back(std::move(data_buf));
    temp_bufs.push_back(std::move(valid_buf));

    const uint32_t eff_num_inputs =
        (prog->num_inputs > 0u) ? static_cast<uint32_t>(prog->num_inputs) : input_table->num_cols;
    const TenzzaColumnView *eff_inputs = (eff_num_inputs > 0u) ? input_table->cols : nullptr;

    int32_t erc = TENZZA_EXPR_ERR_UNSUPPORTED;
    if (!tenzza::runtime::IsSpecializationsDisabledEffective(prog)) {
        erc = tenzza_expr_eval_tiny_alu(prog, eff_inputs, eff_num_inputs,
                                        d_filter_bitmask_or_null, &view_out, device_id);
        if (erc == TENZZA_EXPR_ERR_UNSUPPORTED) {
            const int32_t jrc = tenzza_expr_jit_eval(prog, eff_inputs, eff_num_inputs, nullptr, 0u,
                                                     /*block_for_compile=*/0u, &view_out, device_id);
            if (jrc == TENZZA_EXPR_JIT_HIT_EXECUTED) {
                erc = TENZZA_EXPR_OK;
            } else if (jrc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE ||
                       jrc == TENZZA_EXPR_ERR_NON_BINARY_COLLATION ||
                       jrc == TENZZA_EXPR_ERR_DEVICE_ALLOC ||
                       jrc == TENZZA_EXPR_ERR_INVALID_ARG) {
                erc = jrc;
            }
        }
    }
    if (erc == TENZZA_EXPR_ERR_UNSUPPORTED) {
        erc = tenzza_expr_eval_vm(prog, eff_inputs, eff_num_inputs, nullptr, 0u, &view_out,
                                  device_id);
    }
    return MapExprStatusToSortStatus(erc);
}

} // namespace
} // namespace tenzza::sort::tiny_topn

extern "C" int32_t tenzza_sort_tiny_alu_topn(
    const TenzzaTableDesc *input_table, const TenzzaSortPlanDesc *plan,
    const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
    const uint64_t *d_filter_bitmask_or_null, uint32_t *d_out_row_ids, uint64_t *h_out_count,
    int32_t device_id) {
    using namespace tenzza::sort::tiny_topn;

    if (!input_table || !plan || !h_out_count) return TENZZA_SORT_ERR_INVALID_ARG;
    *h_out_count = 0ULL;

    if (plan->num_keys == 0u || plan->num_keys > TENZZA_SORT_MAX_KEYS || !plan->keys) {
        return TENZZA_SORT_ERR_INVALID_ARG;
    }
    if (input_table->num_cols > 0u && !input_table->cols) return TENZZA_SORT_ERR_INVALID_ARG;
    if (plan->has_limit == 0u || plan->limit_k == 0ULL) return TENZZA_SORT_ERR_UNSUPPORTED;

    const uint64_t n = input_table->row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    if (tenzza::runtime::IsSpecializationsDisabledEffective(nullptr)) {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }
    if (key_expr_progs_or_null != nullptr) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (key_expr_progs_or_null[k] != nullptr &&
                (key_expr_progs_or_null[k]->flags & TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS) !=
                    0u) {
                return TENZZA_SORT_ERR_UNSUPPORTED;
            }
        }
    }

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_SORT_OK) return drc;

    // Primary StageIR BlockTopKSink path (K+M <= 512, 1..4 fixed numeric keys, optional exprs/filter).
    bool stage_handled = false;
    const int32_t stage_rc = tenzza::jit::TryRunStageBlockTopK(
        input_table, plan, key_expr_progs_or_null, d_filter_bitmask_or_null, d_out_row_ids,
        h_out_count, device_id, &stage_handled);
    if (stage_handled) {
        return stage_rc;
    }

    bool any_expr = false;
    if (key_expr_progs_or_null != nullptr) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (key_expr_progs_or_null[k] != nullptr) {
                any_expr = true;
                break;
            }
        }
    }

    if (!any_expr) {
        return tenzza_sort_multi_key_filtered(input_table, plan, d_filter_bitmask_or_null,
                                              d_out_row_ids, h_out_count, device_id);
    }

    const int32_t direct_rc = tenzza_sort_multi_key_expr_filtered(
        input_table, plan, key_expr_progs_or_null, d_filter_bitmask_or_null, d_out_row_ids,
        h_out_count, device_id);
    if (direct_rc != TENZZA_SORT_ERR_UNSUPPORTED) {
        return direct_rc;
    }

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaSortKeySpec &ks = plan->keys[k];
        const TenzzaExprProgramDesc *prog = key_expr_progs_or_null[k];
        if (prog != nullptr) {
            if (ks.collation_is_non_binary != 0u || prog->collation_is_non_binary != 0u) {
                return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
            }
            if (ks.use_exact_lex_dict != 0u) return TENZZA_SORT_ERR_UNSUPPORTED;
            if (prog->num_instructions == 0u ||
                prog->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
                prog->num_inputs > input_table->num_cols) {
                return TENZZA_SORT_ERR_INVALID_ARG;
            }
            if (FixedWidthForSortDType(static_cast<int32_t>(prog->output_dtype)) == 0u) {
                return TENZZA_SORT_ERR_UNSUPPORTED;
            }
        } else {
            if (ks.col_idx >= input_table->num_cols) return TENZZA_SORT_ERR_INVALID_ARG;
            const TenzzaColumnView &cv = input_table->cols[ks.col_idx];
            if (cv.row_count != n) return TENZZA_SORT_ERR_INVALID_ARG;
            if (cv.dtype == TENZZA_DTYPE_VARCHAR && ks.collation_is_non_binary != 0u) {
                return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
            }
        }
    }

    if (n == 0ULL) {
        *h_out_count = 0ULL;
        return TENZZA_SORT_OK;
    }

    std::vector<tenzza::runtime::StreamScopedDeviceBuf> temp_bufs;
    std::vector<TenzzaColumnView> eff_cols;
    eff_cols.reserve(static_cast<size_t>(input_table->num_cols) + plan->num_keys);
    for (uint32_t c = 0u; c < input_table->num_cols; ++c) {
        eff_cols.push_back(input_table->cols[c]);
    }

    TenzzaSortKeySpec eff_keys[TENZZA_SORT_MAX_KEYS]{};
    std::memcpy(eff_keys, plan->keys, plan->num_keys * sizeof(TenzzaSortKeySpec));
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaExprProgramDesc *prog = key_expr_progs_or_null[k];
        if (prog == nullptr) continue;
        TenzzaColumnView key_view{};
        const int32_t erc = EvalSortKeyExprToFlatView(prog, input_table, d_filter_bitmask_or_null,
                                                      device_id, temp_bufs, key_view);
        if (erc != TENZZA_SORT_OK) return erc;
        eff_keys[k].col_idx = static_cast<uint32_t>(eff_cols.size());
        eff_keys[k].use_exact_lex_dict = 0u;
        eff_cols.push_back(key_view);
    }

    TenzzaTableDesc eff_table = *input_table;
    eff_table.cols = eff_cols.data();
    eff_table.num_cols = static_cast<uint32_t>(eff_cols.size());

    TenzzaSortPlanDesc eff_plan = *plan;
    eff_plan.keys = eff_keys;

    return tenzza_sort_multi_key_filtered(&eff_table, &eff_plan, d_filter_bitmask_or_null,
                                          d_out_row_ids, h_out_count, device_id);
}
