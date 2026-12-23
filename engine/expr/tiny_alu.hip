// SPDX-License-Identifier: Apache-2.0
// Standalone Zero-CALL <=80-register Universal TinyAlu V2 GPU Expression Evaluator.
// Reads FLAT and TENZZA_COL_FIXED_COMP columns directly via BlockFixedSegCache
// without unpack materialization, supports optional d_filter_bits short-circuiting,
// and supports direct-to-bitmask BOOL predicate emission.
// Portable across NVIDIA CUDA & AMD ROCm HIP (wave32/wave64 safe, zero <cub>/<rocprim>).

#include "tenzza_expr_api.h"
#include "tenzza_join_api.h"
#include "expr/tiny_alu_device.hpp"
#include "expr/jit_codegen/fused_agg_jit.hpp"
#include "runtime/runtime_policy.hpp"
#include "runtime/scratch_arena_pool.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace tenzza::expr::tiny_eval {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 1024u;
constexpr size_t kScratchAlign = 256u;

static_assert((sizeof(tenzza::expr::tiny::TinyAluProgV2) % sizeof(uint4)) == 0u,
              "TinyAluProgV2 must remain 16-byte aligned for vectorized SMEM copy");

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

struct TinyFenceEventPool {
    static constexpr size_t kMaxCachedEvents = 64u;
    std::mutex mu;
    std::vector<hipEvent_t> free_events;
};

inline TinyFenceEventPool &FenceEventPool() {
    static auto *pool = new TinyFenceEventPool();
    return *pool;
}

inline hipEvent_t AcquireFenceEvent(int32_t device_id) {
    if (device_id == 0) {
        auto &pool = FenceEventPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (!pool.free_events.empty()) {
            hipEvent_t ev = pool.free_events.back();
            pool.free_events.pop_back();
            return ev;
        }
    }
    hipEvent_t ev = nullptr;
    if (HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming))) return nullptr;
    return ev;
}

inline void ReleaseFenceEvent(hipEvent_t ev, int32_t device_id) {
    if (ev == nullptr) return;
    if (device_id == 0 && hipEventQuery(ev) == hipSuccess) {
        auto &pool = FenceEventPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (pool.free_events.size() < TinyFenceEventPool::kMaxCachedEvents) {
            pool.free_events.push_back(ev);
            return;
        }
    } else {
        (void)hipGetLastError();
    }
    (void)hipEventDestroy(ev);
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    int32_t dev_id = -1;
    bool Wait(hipStream_t stream, int32_t device_id) {
        dev_id = device_id;
        ev = AcquireFenceEvent(dev_id);
        if (ev == nullptr) return false;
        return !HipFail(hipEventRecord(ev, nullptr)) &&
               !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev != nullptr) {
            ReleaseFenceEvent(ev, dev_id);
            ev = nullptr;
        }
    }
};

struct StreamSyncGuard {
    hipStream_t stream = nullptr;
    bool dirty = false;
    explicit StreamSyncGuard(hipStream_t st) : stream(st) {}
    ~StreamSyncGuard() {
        if (dirty && stream != nullptr) (void)hipStreamSynchronize(stream);
    }
};

struct EmptySegCache {
    uint32_t unused;
};

__device__ __forceinline__ void CopyTinyProgV2ToShared(
    const tenzza::expr::tiny::TinyAluProgV2 *__restrict__ src,
    tenzza::expr::tiny::TinyAluProgV2 &dst) {
    const auto *s4 = reinterpret_cast<const uint4 *>(src);
    auto *d4 = reinterpret_cast<uint4 *>(&dst);
    constexpr uint32_t kWords4 =
        static_cast<uint32_t>(sizeof(tenzza::expr::tiny::TinyAluProgV2) / sizeof(uint4));
    for (uint32_t i = threadIdx.x; i < kWords4; i += kBlockThreads) {
        d4[i] = s4[i];
    }
    __syncthreads();
}

// Portable wave-ballot LSB-first validity/bool bitmask packer (256 rows -> 4 uint64_t words).
// Caller provides a double-buffered `s_warp_masks` (8 x uint32_t per phase) and
// passes bit_flag = 0 for out-of-range rows so all threads execute unconditionally.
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
        if ((tid & 31u) == 0u) {
            s_warp_masks[tid >> 5u] = m;
        }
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
    if ((tid & 31u) == 0u) {
        s_warp_masks[tid >> 5u] = m;
    }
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

template <bool kHasCompressed, bool kBitmaskOut>
__launch_bounds__(256, 2)
__global__ void EvalTinyAluV2Kernel(
    const tenzza::expr::tiny::TinyAluProgV2 *__restrict__ d_prog,
    const uint64_t *__restrict__ d_filter_bits, uint64_t row_count,
    void *__restrict__ dst_data, uint64_t *__restrict__ dst_valid,
    uint32_t *__restrict__ d_flags) {
    __shared__ tenzza::expr::tiny::TinyAluProgV2 s_prog;
    __shared__ std::conditional_t<kHasCompressed, tenzza::expr::BlockFixedSegCache, EmptySegCache>
        s_cache;
    __shared__ uint32_t s_warp_masks[2][8];

    if constexpr (kHasCompressed) {
        tenzza::expr::InitBlockFixedSegCache(s_cache);
    }
    CopyTinyProgV2ToShared(d_prog, s_prog);

    const uint32_t tid = threadIdx.x;
    const uint64_t total_blocks = (row_count + kBlockThreads - 1ULL) / kBlockThreads;
    const uint64_t chunk_blocks = (total_blocks + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk_blocks;
    const uint64_t blk_end =
        (blk_start + chunk_blocks < total_blocks) ? (blk_start + chunk_blocks) : total_blocks;
    const uint8_t out_dt = s_prog.output_dtype;
    const uint32_t num_inputs = s_prog.num_inputs;
    uint32_t local_ovf = 0u;
    uint32_t local_null = 0u;
    uint32_t local_fb = 0u;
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
        const tenzza::expr::BlockFixedSegCache *cache_ptr = nullptr;
        if constexpr (kHasCompressed) {
            tenzza::expr::LoadBlockFixedSegCache(s_prog.cols, num_inputs, block_row,
                                                 block_end - 1ULL, s_cache, /*allow_reuse=*/true);
            cache_ptr = &s_cache;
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
                uint64_t val = 0ULL;
                bool valid = false;
                bool ovf = false;
                bool fb = false;
                (void)tenzza::expr::tiny::EvalTinyAluProgV2Dev(
                    s_prog, row, cache_ptr, val, valid, ovf, fb);
                if (fb) {
                    local_fb = 1u;
                    if constexpr (!kBitmaskOut) {
                        tenzza::expr::StoreScalar64ToCol(dst_data, out_dt, row, 0ULL);
                    }
                    bit_flag = 0u;
                } else if (ovf) {
                    local_ovf = 1u;
                    if constexpr (!kBitmaskOut) {
                        tenzza::expr::StoreScalar64ToCol(dst_data, out_dt, row, 0ULL);
                    }
                    bit_flag = 0u;
                } else if constexpr (kBitmaskOut) {
                    bit_flag = (valid && val != 0ULL) ? 1u : 0u;
                } else if (valid) {
                    if (out_dt == TENZZA_DTYPE_F32) {
                        const float f = tenzza::runtime::semantics::CanonicalizeNaNF32(
                            tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(val)));
                        val = static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(f));
                    } else if (out_dt == TENZZA_DTYPE_F64) {
                        const double d = tenzza::runtime::semantics::CanonicalizeNaNF64(
                            tenzza::runtime::semantics::BitsToDouble(val));
                        val = tenzza::runtime::semantics::DoubleToBits(d);
                    }
                    tenzza::expr::StoreScalar64ToCol(dst_data, out_dt, row, val);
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
    if (local_fb != 0u) atomicOr(&d_flags[2], 1u);
}

// Normalizes TENZZA_EOP_DECIMAL_DIV metadata if compiled through TryCompileTinyAluProgV2,
// matching expr_bytecode_vm.hpp (aux_u8 = decimal width, imm_i64 = scale shift >= 0).
inline bool NormalizeCompiledDecDiv(const TenzzaExprProgramDesc &src,
                                    tenzza::expr::tiny::TinyAluProgV2 &compiled) {
    for (uint16_t pc = 0u; pc < src.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = src.instructions[pc];
        if (ins.opcode != TENZZA_EOP_DECIMAL_DIV) continue;
        if (ins.imm_i64 < 0LL || ins.imm_i64 > 18LL) return false;
        const uint8_t dt = ins.result_type;
        const uint32_t def_w = (dt == TENZZA_DTYPE_I32) ? 9u : 18u;
        const uint32_t w = (ins.aux_u8 != 0u && ins.aux_u8 <= def_w)
                               ? static_cast<uint32_t>(ins.aux_u8)
                               : def_w;
        uint64_t ma = tenzza::runtime::semantics::Pow10U64(w) - 1ULL;
        if (dt == TENZZA_DTYPE_I32 && ma > static_cast<uint64_t>(INT32_MAX)) {
            ma = static_cast<uint64_t>(INT32_MAX);
        }
        if (pc < compiled.num_instrs &&
            compiled.instrs[pc].op == tenzza::expr::tiny::TINY2_DEC64_DIV_K) {
            compiled.instrs[pc].aux = static_cast<uint8_t>(ins.imm_i64);
            compiled.instrs[pc].imm = ma;
        }
    }
    return true;
}

// Rejects opcodes with known semantic divergence in shared TryCompileTinyAluProgV2
// (e.g., EPOCH_MS and DATE<->TIMESTAMP TRY_CAST) so caller cleanly falls back to E3 VM.
inline bool HasUnsupportedV2Opcode(const TenzzaExprProgramDesc &src) {
    for (uint16_t pc = 0u; pc < src.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = src.instructions[pc];
        if (ins.opcode == TENZZA_EOP_EPOCH_MS) return true;
        if (ins.opcode == TENZZA_EOP_TRY_CAST && ins.aux_u8 != 0u) return true;
    }
    return false;
}

// Calls shared TryCompileTinyAluProgV2 and handles the row_count > 0 validation path cleanly.
inline bool CompileTinyAluV2Compat(const TenzzaExprProgramDesc &prog,
                                   const TenzzaColumnView *inputs, uint32_t num_inputs,
                                   uint64_t row_count, int32_t device_id,
                                   std::vector<std::shared_ptr<void>> &pins,
                                   tenzza::expr::tiny::TinyAluProgV2 &out,
                                   bool &used_comp_out) {
    if (HasUnsupportedV2Opcode(prog)) return false;
    if (tenzza::expr::tiny::TryCompileTinyAluProgV2(prog, inputs, num_inputs, row_count, device_id,
                                                    pins, out, used_comp_out)) {
        return NormalizeCompiledDecDiv(prog, out);
    }
    if (row_count == 0ULL || num_inputs > tenzza::expr::tiny::kTinyV2MaxInputs) {
        return false;
    }
    TenzzaColumnView zero_inputs[tenzza::expr::tiny::kTinyV2MaxInputs]{};
    for (uint32_t c = 0u; c < num_inputs; ++c) {
        if (inputs[c].row_count != row_count) return false;
        if (inputs[c].dtype > TENZZA_DTYPE_BOOL) return false;
        if (inputs[c].storage_kind == TENZZA_STORAGE_FLAT && inputs[c].d_data == nullptr) {
            return false;
        }
        zero_inputs[c] = inputs[c];
        zero_inputs[c].row_count = 0ULL;
    }
    std::vector<std::shared_ptr<void>> dummy_pins;
    bool dummy_comp = false;
    if (!tenzza::expr::tiny::TryCompileTinyAluProgV2(prog, zero_inputs, num_inputs, 0ULL, device_id,
                                                     dummy_pins, out, dummy_comp)) {
        return false;
    }
    std::vector<std::shared_ptr<void>> local_pins;
    local_pins.reserve(num_inputs);
    bool any_comp = false;
    for (uint32_t c = 0u; c < num_inputs; ++c) {
        bool col_comp = false;
        if (tenzza::expr::ResolveCompressedOrFlatCol(inputs[c], row_count, device_id, local_pins,
                                                     out.cols[c], col_comp) != TENZZA_EXPR_OK) {
            return false;
        }
        if (col_comp) any_comp = true;
    }
    out.has_compressed = any_comp ? 1u : 0u;
    used_comp_out = any_comp;
    if (!NormalizeCompiledDecDiv(prog, out)) return false;
    for (auto &p_ref : local_pins) pins.push_back(std::move(p_ref));
    return true;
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
    if (program->num_instructions == 0u || program->num_inputs > num_inputs) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (!tenzza::expr::IsValidDType(program->output_dtype) ||
        dst_out->dtype != static_cast<int32_t>(program->output_dtype)) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;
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
        const TenzzaExprStatus e5_st = tenzza::jit::TryRunE5BitmaskFilter(
            program, inputs, num_inputs, row_count, d_filter_bits_or_null,
            dst_out->d_valid_bits, device_id, nullptr, &e5_handled);
        if (e5_handled) {
            if (e5_st == TENZZA_EXPR_OK) {
                dst_out->row_count = row_count;
                dst_out->has_nulls = 0u;
            }
            return static_cast<int32_t>(e5_st);
        }
    }

    // Densely remap referenced TENZZA_EOP_COLUMN indices into 0..num_used-1 (<= 8 inputs)
    // so wide tables with >8 columns still run on TinyAlu V2 whenever <=8 columns are read.
    if (program->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    TenzzaExprProgramDesc remapped = *program;
    uint32_t used_orig[tenzza::expr::tiny::kTinyV2MaxInputs]{};
    TenzzaColumnView used_views[tenzza::expr::tiny::kTinyV2MaxInputs]{};
    uint32_t num_used = 0u;
    const uint32_t max_col =
        (program->num_inputs > 0u) ? static_cast<uint32_t>(program->num_inputs) : num_inputs;
    for (uint16_t pc = 0u; pc < remapped.num_instructions; ++pc) {
        TenzzaExprInstr &ins = remapped.instructions[pc];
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
            if (num_used >= tenzza::expr::tiny::kTinyV2MaxInputs) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            if (inputs[orig_c].d_indexed_row_ids != nullptr) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            used_orig[num_used] = orig_c;
            used_views[num_used] = inputs[orig_c];
            ++num_used;
        }
        ins.src0_reg = static_cast<uint8_t>(dense);
    }
    remapped.num_inputs = static_cast<uint8_t>(num_used);

    std::vector<std::shared_ptr<void>> pins;
    tenzza::expr::tiny::TinyAluProgV2 h_prog{};
    bool used_comp = false;
    if (!CompileTinyAluV2Compat(remapped, (num_used > 0u) ? used_views : nullptr, num_used,
                                row_count, device_id, pins, h_prog, used_comp)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }

    const size_t prog_bytes = AlignUp(sizeof(tenzza::expr::tiny::TinyAluProgV2));
    const size_t need_dev = prog_bytes + kScratchAlign;
    const size_t need_host = AlignUp(sizeof(tenzza::expr::tiny::TinyAluProgV2), 64u) + 64u;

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

    auto *d_prog = reinterpret_cast<tenzza::expr::tiny::TinyAluProgV2 *>(sc.d_base());
    auto *d_flags = reinterpret_cast<uint32_t *>(sc.d_base() + prog_bytes);

    std::memcpy(sc.h_meta(), &h_prog, sizeof(tenzza::expr::tiny::TinyAluProgV2));
    if (HipFail(hipMemcpyAsync(d_prog, sc.h_meta(), sizeof(tenzza::expr::tiny::TinyAluProgV2),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(row_count);
    if (used_comp && !bitmask_out) {
        EvalTinyAluV2Kernel<true, false><<<grid, kBlockThreads, 0, stream>>>(
            d_prog, d_filter_bits_or_null, row_count, dst_out->d_data, dst_out->d_valid_bits,
            d_flags);
    } else if (used_comp && bitmask_out) {
        EvalTinyAluV2Kernel<true, true><<<grid, kBlockThreads, 0, stream>>>(
            d_prog, d_filter_bits_or_null, row_count, dst_out->d_data, dst_out->d_valid_bits,
            d_flags);
    } else if (!used_comp && !bitmask_out) {
        EvalTinyAluV2Kernel<false, false><<<grid, kBlockThreads, 0, stream>>>(
            d_prog, d_filter_bits_or_null, row_count, dst_out->d_data, dst_out->d_valid_bits,
            d_flags);
    } else {
        EvalTinyAluV2Kernel<false, true><<<grid, kBlockThreads, 0, stream>>>(
            d_prog, d_filter_bits_or_null, row_count, dst_out->d_data, dst_out->d_valid_bits,
            d_flags);
    }
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    const size_t flag_host_off = AlignUp(sizeof(tenzza::expr::tiny::TinyAluProgV2), 64u);
    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta() + flag_host_off);
    if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    sync_guard.dirty = false;

    if (h_flags[2] != 0u) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (h_flags[0] != 0u) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    dst_out->row_count = row_count;
    dst_out->has_nulls = (!bitmask_out && h_flags[1] != 0u) ? 1u : 0u;
    return TENZZA_EXPR_OK;
}

// Evaluates a BOOL filter program into a packed 64-bit LSB bitmask with optional live Join SIP
// 512-bit Blocked Bloom + signed-I64 ZoneMap pushdown fused into a single Mode F0 E5 kernel.
// Contract:
// - When sip_bloom_or_null != nullptr and Mode F0 E5 cannot handle the plan (e.g., VARCHAR/Dict
//   SIP key, unsupported opcode, rows < E5 threshold), returns TENZZA_EXPR_ERR_UNSUPPORTED
//   without ever silently dropping the bloom filter so the caller falls back cleanly to
//   tenzza_join_bloom_probe_bitmask + standard filter evaluation.
// - When sip_bloom_or_null == nullptr and Mode F0 E5 declines, falls back to
//   tenzza_expr_eval_tiny_alu bitmask mode when h_popcount_out_or_null == nullptr, else returns
//   TENZZA_EXPR_ERR_UNSUPPORTED.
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

    tenzza::jit::FusedSipBloomDesc sip_desc{};
    const tenzza::jit::FusedSipBloomDesc *sip_ptr = nullptr;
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
    const TenzzaExprStatus e5_st = tenzza::jit::TryRunE5BitmaskFilter(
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
