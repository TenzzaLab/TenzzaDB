// SPDX-License-Identifier: Apache-2.0
// Thin C ABI forwarding wrapper for frozen tenzza_expr_eval_tiny_alu and
// tenzza_expr_eval_bitmask_sip entrypoints: routes to unified StageIR JIT
// with exact E3 VM fallback (including short-circuiting filter-bitmask mode).
// Portable across NVIDIA CUDA & AMD ROCm HIP (wave32/wave64 safe).

#include "tenzza_expr_api.h"
#include "tenzza_join_api.h"
#include "expr/expr_vm_device_eval.hpp"
#include "expr/jit_codegen/stage_launch_gpu.hpp"
#include "expr/jit_codegen/stage_runtime.hpp"
#include "runtime/runtime_policy.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace tenzza::expr::tiny_eval {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 1024u;
constexpr size_t kScratchAlign = 256u;

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline int CachedDeviceCount() {
    static std::atomic<int> cached{0};
    int c = cached.load(std::memory_order_relaxed);
    if (c <= 0) {
        int n = 0;
        if (!HipFail(hipGetDeviceCount(&n)) && n > 0) {
            cached.store(n, std::memory_order_relaxed);
            c = n;
        }
    }
    return c;
}

inline int32_t ValidateDevice(int32_t device_id) {
    if (device_id < 0) return TENZZA_EXPR_ERR_INVALID_ARG;
    const int count = CachedDeviceCount();
    if (count <= 0 || device_id >= count) return TENZZA_EXPR_ERR_INVALID_ARG;
    int cur = -1;
    if (hipGetDevice(&cur) != hipSuccess || cur != device_id) {
        if (HipFail(hipSetDevice(device_id))) return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    return TENZZA_EXPR_OK;
}

using tenzza::runtime::DefaultStreamFence;
using tenzza::runtime::StreamSyncGuard;

struct FilteredVmProgSmem {
    TenzzaExprProgramDesc prog;
    tenzza::expr::ExprProgramMeta meta;
    tenzza::expr::ExprDeviceCol inputs[tenzza::expr::inlined::kInlineMaxInputs];
};

// Portable wave-ballot LSB-first validity/bool bitmask packer (256 rows -> 4 uint64_t words).
__device__ __forceinline__ void PackBlockBits256(uint32_t *s_warp_masks, uint8_t bit_flag,
                                                 uint64_t block_row, uint64_t total_rows,
                                                 uint64_t *dst_bits) {
    if (dst_bits == nullptr) return;
    const uint32_t tid = threadIdx.x;
    const int pred = (bit_flag != 0u) ? 1 : 0;
#if defined(__HIP_PLATFORM_AMD__)
    if (warpSize == 64) {
        const uint64_t word = static_cast<uint64_t>(__ballot(pred));
        if ((tid & 63u) == 0u) {
            const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid >> 6u);
            if ((word_idx << 6u) < total_rows) {
                dst_bits[word_idx] = word;
            }
        }
    } else {
        const uint32_t m = static_cast<uint32_t>(__ballot(pred));
        if ((tid & 31u) == 0u) s_warp_masks[tid >> 5u] = m;
        __syncthreads();
        if (tid < 4u) {
            const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid);
            if ((word_idx << 6u) < total_rows) {
                const uint64_t lo = static_cast<uint64_t>(s_warp_masks[tid * 2u]);
                const uint64_t hi = static_cast<uint64_t>(s_warp_masks[tid * 2u + 1u]);
                dst_bits[word_idx] = lo | (hi << 32u);
            }
        }
    }
#else
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, pred);
    if ((tid & 31u) == 0u) s_warp_masks[tid >> 5u] = m;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid);
        if ((word_idx << 6u) < total_rows) {
            const uint64_t lo = static_cast<uint64_t>(s_warp_masks[tid * 2u]);
            const uint64_t hi = static_cast<uint64_t>(s_warp_masks[tid * 2u + 1u]);
            dst_bits[word_idx] = lo | (hi << 32u);
        }
    }
#endif
}

// Short-circuiting filtered E3 VM fallback for d_filter_bits_or_null != nullptr:
// evaluates only active rows via canonical EvalFixedExprRow64Call so masked-out rows
// never trigger spurious overflow and emit exact inactive-row NULL / BOOL-False semantics.
template <bool kBitmaskOut>
__launch_bounds__(256, 2)
__global__ void EvalFilteredVmFallbackKernel(
    tenzza::expr::inlined::ExprInlineProgramRef pref,
    const uint64_t *__restrict__ d_filter_bits, uint64_t row_count,
    void *__restrict__ dst_data, uint64_t *__restrict__ dst_valid,
    uint32_t *__restrict__ d_flags) {
    __shared__ FilteredVmProgSmem s_vm;
    __shared__ uint32_t s_warp_masks[2][8];
    tenzza::expr::inlined::LoadInlineProgramToShared(pref, s_vm.prog, s_vm.meta, s_vm.inputs);

    const uint32_t tid = threadIdx.x;
    const uint64_t total_blocks = (row_count + kBlockThreads - 1ULL) / kBlockThreads;
    const uint64_t chunk_blocks = (total_blocks + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk_blocks;
    const uint64_t blk_end =
        (blk_start + chunk_blocks < total_blocks) ? (blk_start + chunk_blocks) : total_blocks;
    const uint8_t out_dt = s_vm.prog.output_dtype;
    uint32_t local_ovf = 0u;
    uint32_t local_null = 0u;
    uint32_t pack_phase = 0u;

    for (uint64_t blk = blk_start; blk < blk_end; ++blk) {
        const uint64_t block_row = blk * kBlockThreads;
        const uint64_t block_end =
            (block_row + kBlockThreads < row_count) ? (block_row + kBlockThreads) : row_count;
        if constexpr (kBitmaskOut) {
            if (d_filter_bits != nullptr) {
                const uint64_t w0 = block_row >> 6u;
                const uint64_t w_end = (block_end + 63ULL) >> 6u;
                uint64_t any_bits = 0ULL;
                for (uint64_t w = w0; w < w_end; ++w) any_bits |= d_filter_bits[w];
                if (any_bits == 0ULL) {
                    if (dst_valid != nullptr && tid < 4u) {
                        const uint64_t wi = w0 + tid;
                        if (wi < w_end) dst_valid[wi] = 0ULL;
                    }
                    continue;
                }
            }
        }

        const uint64_t row = block_row + tid;
        uint8_t bit_flag = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) || tenzza::expr::BitmaskValid(d_filter_bits, row);
            if (!active) {
                if constexpr (kBitmaskOut) {
                    bit_flag = 0u;
                } else if (out_dt == TENZZA_DTYPE_BOOL) {
                    tenzza::expr::StoreScalar64ToCol(dst_data, out_dt, row, 0ULL);
                    bit_flag = 1u;
                } else {
                    tenzza::expr::StoreScalar64ToCol(dst_data, out_dt, row, 0ULL);
                    bit_flag = 0u;
                    local_null = 1u;
                }
            } else {
                const auto res = tenzza::expr::inlined::EvalFixedExprRow64Call(
                    &s_vm.prog, &s_vm.meta, s_vm.inputs, row);
                if (res.overflow != 0u) {
                    local_ovf = 1u;
                    if constexpr (!kBitmaskOut) {
                        tenzza::expr::StoreScalar64ToCol(dst_data, out_dt, row, 0ULL);
                    }
                    bit_flag = 0u;
                } else if constexpr (kBitmaskOut) {
                    bit_flag = (res.valid != 0u && res.val != 0ULL) ? 1u : 0u;
                } else if (res.valid != 0u) {
                    tenzza::expr::StoreScalar64ToCol(dst_data, out_dt, row, res.val);
                    bit_flag = 1u;
                } else {
                    tenzza::expr::StoreScalar64ToCol(dst_data, out_dt, row, 0ULL);
                    bit_flag = 0u;
                    local_null = 1u;
                }
            }
        }
        PackBlockBits256(s_warp_masks[pack_phase & 1u], bit_flag, block_row, row_count, dst_valid);
        pack_phase ^= 1u;
    }

    if (local_ovf != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

// Densely remaps referenced TENZZA_EOP_COLUMN indices into 0..num_used-1 (<= kInlineMaxInputs)
// so wide tables (>32 columns or unreferenced VARCHAR columns) stay cleanly VM-evaluable.
inline int32_t RemapReferencedScalarInputs(
    const TenzzaExprProgramDesc &src, const TenzzaColumnView *inputs, uint32_t num_inputs,
    TenzzaExprProgramDesc &remapped, TenzzaColumnView used_views[tenzza::expr::inlined::kInlineMaxInputs],
    uint32_t &num_used) {
    remapped = src;
    num_used = 0u;
    uint32_t used_orig[tenzza::expr::inlined::kInlineMaxInputs]{};
    const uint32_t max_col =
        (src.num_inputs > 0u) ? static_cast<uint32_t>(src.num_inputs) : num_inputs;
    for (uint16_t pc = 0u; pc < remapped.num_instructions; ++pc) {
        TenzzaExprInstr &ins = remapped.instructions[pc];
        if (!tenzza::expr::IsValidDType(ins.result_type) || ins.result_type > TENZZA_DTYPE_BOOL) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
        if (ins.opcode == TENZZA_EOP_STRING_SLICE_LIT ||
            ins.opcode == TENZZA_EOP_STRING_PRED_REF ||
            ins.opcode == TENZZA_EOP_STRING_SUBSTR ||
            ins.opcode == TENZZA_EOP_DECIMAL128_ADD ||
            ins.opcode == TENZZA_EOP_DECIMAL128_SUB ||
            ins.opcode == TENZZA_EOP_DECIMAL128_MUL ||
            ins.opcode == TENZZA_EOP_DECIMAL128_DIV) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
        if (ins.opcode != TENZZA_EOP_COLUMN) continue;
        const uint32_t orig_c = ins.src0_reg;
        if (orig_c >= max_col || orig_c >= num_inputs) return TENZZA_EXPR_ERR_INVALID_ARG;
        uint32_t dense = num_used;
        for (uint32_t s = 0u; s < num_used; ++s) {
            if (used_orig[s] == orig_c) {
                dense = s;
                break;
            }
        }
        if (dense == num_used) {
            if (num_used >= tenzza::expr::inlined::kInlineMaxInputs) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            if (inputs[orig_c].dtype < TENZZA_DTYPE_I8 ||
                inputs[orig_c].dtype > TENZZA_DTYPE_BOOL ||
                inputs[orig_c].d_indexed_row_ids != nullptr) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            used_orig[num_used] = orig_c;
            used_views[num_used] = inputs[orig_c];
            ++num_used;
        }
        ins.src0_reg = static_cast<uint8_t>(dense);
    }
    remapped.num_inputs = static_cast<uint8_t>(num_used);
    return TENZZA_EXPR_OK;
}

inline int32_t RunFilteredVmFallback(const TenzzaExprProgramDesc &remapped,
                                     const TenzzaColumnView *used_views, uint32_t num_used,
                                     const uint64_t *d_filter_bits, uint64_t row_count,
                                     bool bitmask_out, TenzzaColumnView *dst_out,
                                     int32_t device_id) {
    tenzza::expr::ExprProgramMeta meta{};
    if (!tenzza::expr::inlined::CanInlineEvalFixedProgram(
            &remapped, (num_used > 0u) ? used_views : nullptr, num_used, row_count, meta)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    std::vector<std::shared_ptr<void>> pins;
    std::vector<tenzza::expr::ExprDeviceCol> dev_cols(num_used);
    for (uint32_t c = 0u; c < num_used; ++c) {
        const int32_t rrc = tenzza::expr::ResolveDeviceCol(
            used_views[c], row_count, device_id, pins, dev_cols[c]);
        if (rrc != TENZZA_EXPR_OK) return rrc;
    }

    const size_t prog_sz = AlignUp(sizeof(TenzzaExprProgramDesc), 64u);
    const size_t meta_sz = AlignUp(sizeof(tenzza::expr::ExprProgramMeta), 64u);
    const size_t in_sz = AlignUp(
        std::max<size_t>(1u, static_cast<size_t>(num_used)) * sizeof(tenzza::expr::ExprDeviceCol),
        64u);
    const size_t blob_bytes = prog_sz + meta_sz + in_sz;
    const size_t need_dev = AlignUp(blob_bytes) + kScratchAlign;
    const size_t flag_host_off = AlignUp(blob_bytes, 64u);
    const size_t need_host = flag_host_off + 64u;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    StreamSyncGuard sync_guard(stream);
    if (!fence.Wait(stream, device_id)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    sync_guard.dirty = true;

    uint8_t *h_blob = sc.h_meta();
    std::memset(h_blob, 0, blob_bytes);
    std::memcpy(h_blob, &remapped, sizeof(TenzzaExprProgramDesc));
    std::memcpy(h_blob + prog_sz, &meta, sizeof(tenzza::expr::ExprProgramMeta));
    if (num_used > 0u) {
        std::memcpy(h_blob + prog_sz + meta_sz, dev_cols.data(),
                    static_cast<size_t>(num_used) * sizeof(tenzza::expr::ExprDeviceCol));
    }

    uint8_t *d_blob = sc.d_base();
    auto *d_flags = reinterpret_cast<uint32_t *>(d_blob + AlignUp(blob_bytes));
    if (HipFail(hipMemcpyAsync(d_blob, h_blob, blob_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    tenzza::expr::inlined::ExprInlineProgramRef pref{};
    pref.d_prog = reinterpret_cast<const TenzzaExprProgramDesc *>(d_blob);
    pref.d_meta = reinterpret_cast<const tenzza::expr::ExprProgramMeta *>(d_blob + prog_sz);
    pref.d_inputs = (num_used > 0u)
                        ? reinterpret_cast<const tenzza::expr::ExprDeviceCol *>(d_blob + prog_sz + meta_sz)
                        : nullptr;
    pref.num_inputs = num_used;
    pref.active = 1u;
    pref.output_dtype = remapped.output_dtype;

    const uint32_t grid = GridBlocksFor(row_count);
    if (bitmask_out) {
        EvalFilteredVmFallbackKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            pref, d_filter_bits, row_count, dst_out->d_data, dst_out->d_valid_bits, d_flags);
    } else {
        EvalFilteredVmFallbackKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            pref, d_filter_bits, row_count, dst_out->d_data, dst_out->d_valid_bits, d_flags);
    }
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta() + flag_host_off);
    if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    sync_guard.dirty = false;

    if (h_flags[0] != 0u) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    dst_out->row_count = row_count;
    dst_out->has_nulls = (!bitmask_out && h_flags[1] != 0u) ? 1u : 0u;
    return TENZZA_EXPR_OK;
}

} // namespace
} // namespace tenzza::expr::tiny_eval

extern "C" int32_t tenzza_expr_eval_tiny_alu(const TenzzaExprProgramDesc *program,
                                             const TenzzaColumnView *inputs,
                                             uint32_t num_inputs,
                                             const uint64_t *d_filter_bits_or_null,
                                             TenzzaColumnView *dst_out,
                                             int32_t device_id) {
    using namespace tenzza::expr::tiny_eval;
    if (!program || !dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (num_inputs > 0u && !inputs) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (program->collation_is_non_binary != 0u) return TENZZA_EXPR_ERR_NON_BINARY_COLLATION;
    if (program->num_instructions == 0u || program->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
        program->num_inputs > num_inputs) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (!tenzza::expr::IsValidDType(program->output_dtype) ||
        dst_out->dtype != static_cast<int32_t>(program->output_dtype)) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (program->output_dtype > TENZZA_DTYPE_BOOL ||
        (program->flags &
         (TENZZA_EXPR_FLAG_USES_INT128 | TENZZA_EXPR_FLAG_PRODUCES_VARCHAR)) != 0u) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (tenzza::runtime::IsSpecializationsDisabledEffective(program)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }

    uint64_t row_count = 0ULL;
    if (num_inputs > 0u) {
        row_count = inputs[0].row_count;
        for (uint32_t i = 0u; i < num_inputs; ++i) {
            if (inputs[i].row_count != row_count) return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        if (dst_out->row_count != 0ULL && dst_out->row_count != row_count) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
    } else {
        row_count = dst_out->row_count;
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_EXPR_OK) return dev_rc;

    if (row_count == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        return TENZZA_EXPR_OK;
    }

    const bool bitmask_out =
        (dst_out->d_data == nullptr && program->output_dtype == TENZZA_DTYPE_BOOL &&
         dst_out->d_valid_bits != nullptr);
    if (!bitmask_out && dst_out->d_data == nullptr) return TENZZA_EXPR_ERR_INVALID_ARG;

    if (bitmask_out) {
        bool e5_handled = false;
        const TenzzaExprStatus e5_st = tenzza::jit::TryRunStageFilterBitmask(
            program, inputs, num_inputs, row_count, d_filter_bits_or_null,
            dst_out->d_valid_bits, device_id, nullptr, &e5_handled, nullptr,
            /*ignore_min_rows=*/tenzza::jit::IsStageExprTinyAluForced());
        if (e5_handled) {
            if (e5_st == TENZZA_EXPR_OK) {
                dst_out->row_count = row_count;
                dst_out->has_nulls = 0u;
            }
            return static_cast<int32_t>(e5_st);
        }
    } else {
        const bool force_stage =
            tenzza::jit::ShouldBlockStageCompile() || tenzza::jit::IsStageExprTinyAluForced();
        if (force_stage || row_count >= tenzza::jit::StageMinRowsThreshold()) {
            const int32_t jrc = tenzza::jit::TryRunStageExprProject(
                program, inputs, num_inputs, d_filter_bits_or_null, nullptr, 0u, force_stage,
                dst_out, device_id);
            if (jrc == TENZZA_EXPR_JIT_HIT_EXECUTED) {
                return TENZZA_EXPR_OK;
            }
            if (jrc < 0 && jrc != TENZZA_EXPR_JIT_COMPILE_FAILED) {
                return jrc;
            }
        }
    }

    TenzzaExprProgramDesc remapped{};
    TenzzaColumnView used_views[tenzza::expr::inlined::kInlineMaxInputs]{};
    uint32_t num_used = 0u;
    const int32_t rrc = RemapReferencedScalarInputs(
        *program, inputs, num_inputs, remapped, used_views, num_used);
    if (rrc != TENZZA_EXPR_OK) return rrc;

    if (d_filter_bits_or_null != nullptr) {
        return RunFilteredVmFallback(remapped, used_views, num_used, d_filter_bits_or_null,
                                     row_count, bitmask_out, dst_out, device_id);
    }

    if (remapped.max_live_regs > tenzza::expr::kExprE3MaxRegs) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    TenzzaColumnView vm_dst = *dst_out;
    vm_dst.row_count = row_count;
    const int32_t vrc = tenzza_expr_eval_vm(&remapped, (num_used > 0u) ? used_views : nullptr,
                                            num_used, nullptr, 0u, &vm_dst, device_id);
    if (vrc == TENZZA_EXPR_OK) *dst_out = vm_dst;
    return vrc;
}

// Evaluates a BOOL filter program into a packed 64-bit LSB bitmask with optional live Join SIP
// 512-bit Blocked Bloom + signed-I64 ZoneMap pushdown fused into a single StageIR kernel.
extern "C" int32_t tenzza_expr_eval_bitmask_sip(
    const TenzzaExprProgramDesc *program, const TenzzaColumnView *inputs, uint32_t num_inputs,
    uint64_t row_count, const uint64_t *d_in_filter_bits_or_null,
    const struct TenzzaJoinBloomFilterHandle *sip_bloom_or_null, uint32_t sip_key_col_idx,
    uint64_t *d_dst_bits, uint64_t *h_popcount_out_or_null, int32_t device_id) {
    using namespace tenzza::expr::tiny_eval;
    if (h_popcount_out_or_null != nullptr) *h_popcount_out_or_null = 0ULL;
    if (!program) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (row_count > 0ULL && !d_dst_bits) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (num_inputs > 0u && !inputs) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (program->collation_is_non_binary != 0u) return TENZZA_EXPR_ERR_NON_BINARY_COLLATION;
    if (program->num_instructions == 0u || program->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
        program->num_inputs > num_inputs || program->output_dtype != TENZZA_DTYPE_BOOL) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < num_inputs; ++i) {
        if (inputs[i].row_count != row_count) return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (sip_bloom_or_null != nullptr) {
        if (sip_key_col_idx >= num_inputs) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (sip_bloom_or_null->d_bloom_words == nullptr || sip_bloom_or_null->num_blocks == 0ULL) {
            return (sip_bloom_or_null->build_row_count == 0ULL) ? TENZZA_EXPR_ERR_UNSUPPORTED
                                                                : TENZZA_EXPR_ERR_INVALID_ARG;
        }
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_EXPR_OK) return dev_rc;
    if (tenzza::runtime::IsSpecializationsDisabledEffective(program)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (row_count == 0ULL) return TENZZA_EXPR_OK;

    if (sip_bloom_or_null != nullptr && sip_bloom_or_null->device_id != device_id) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }

    tenzza::jit::StageSipBloomDesc sip_desc{};
    const tenzza::jit::StageSipBloomDesc *sip_ptr = nullptr;
    if (sip_bloom_or_null != nullptr) {
        sip_desc.d_bloom_words = static_cast<const uint32_t *>(sip_bloom_or_null->d_bloom_words);
        sip_desc.num_blocks = sip_bloom_or_null->num_blocks;
        sip_desc.min_i64 = sip_bloom_or_null->min_i64;
        sip_desc.max_i64 = sip_bloom_or_null->max_i64;
        sip_desc.key_col_idx = sip_key_col_idx;
        sip_desc.has_zonemap = sip_bloom_or_null->has_i64_zonemap;
        sip_ptr = &sip_desc;
    }

    bool e5_handled = false;
    const TenzzaExprStatus e5_st = tenzza::jit::TryRunStageFilterBitmask(
        program, inputs, num_inputs, row_count, d_in_filter_bits_or_null, d_dst_bits, device_id,
        h_popcount_out_or_null, &e5_handled, sip_ptr);
    if (e5_handled) return static_cast<int32_t>(e5_st);
    if (sip_bloom_or_null != nullptr) return TENZZA_EXPR_ERR_UNSUPPORTED;

    if (h_popcount_out_or_null == nullptr) {
        TenzzaColumnView dst_view{};
        dst_view.dtype = TENZZA_DTYPE_BOOL;
        dst_view.storage_kind = TENZZA_STORAGE_FLAT;
        dst_view.row_count = row_count;
        dst_view.d_valid_bits = d_dst_bits;
        return tenzza_expr_eval_tiny_alu(program, inputs, num_inputs, d_in_filter_bits_or_null,
                                         &dst_view, device_id);
    }
    return TENZZA_EXPR_ERR_UNSUPPORTED;
}
