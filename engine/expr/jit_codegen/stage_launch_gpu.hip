// SPDX-License-Identifier: Apache-2.0
// Unified GPU runtime orchestration & kernel launchers for Modular StageIR JIT:
//   - Shared column resolver (StageGpuColTable) & StageKernelCols device staging
//   - FILTER_BITMASK (conjunctive AND + IN_LIST bitset/scan + optional SIP Bloom + ZoneMap)
//   - AGG_UNGROUPED & AGG_GROUPED (A0, DIRECT_ARRAY, SMEM_HASH, GLOBAL_HASH, 8-agg batching,
//     8K NDV sampling, DictCodeU32 materialization, -0.0-exact float rep-row gather, 192b/I128)
// Portable across NVIDIA CUDA & AMD ROCm HIP (wave32/wave64 safe, zero SC-02/SC-04/SC-18c violations).

#include "expr/jit_codegen/stage_launch_gpu.hpp"

#include "expr/expr_compressed_reader.hpp"
#include "expr/jit_codegen/fused_agg_finalize.hpp"
#include "expr/jit_codegen/rtc_loader.hpp"
#include "expr/jit_codegen/stage_bricks_agg_sink.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/runtime_policy.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tenzza::jit {
namespace {

using tenzza::runtime::DefaultStreamFence;
using tenzza::runtime::StreamScopedDeviceBuf;
using tenzza::runtime::StreamSyncGuard;

constexpr uint32_t kStageBlockThreads = 256u;
constexpr size_t kAlign = 256u;
constexpr int32_t kFixedSegByteSplit = 5;

inline size_t AlignUp(size_t n, size_t a = kAlign) noexcept { return (n + a - 1u) & ~(a - 1u); }
inline bool HipFail(hipError_t e) noexcept { if (e == hipSuccess) return false; (void)hipGetLastError(); return true; }
inline uint64_t NextPow2U64(uint64_t v) noexcept {
    if (v <= 1ULL) return 1ULL;
    --v; v |= v >> 1u; v |= v >> 2u; v |= v >> 4u; v |= v >> 8u; v |= v >> 16u; v |= v >> 32u; return v + 1ULL;
}
inline uint64_t PrevPow2U64(uint64_t v) noexcept { if (v <= 1ULL) return 1ULL; const uint64_t np = NextPow2U64(v); return (np == v) ? v : (np >> 1u); }
inline uint32_t GridFor(uint64_t n, uint32_t max_blocks = 65535u) noexcept {
    if (!n) return 1u;
    const uint64_t b = (n + kStageBlockThreads - 1ULL) / kStageBlockThreads; return static_cast<uint32_t>(b > max_blocks ? max_blocks : b);
}
inline uint32_t HardwareGridCap(const tenzza::runtime::hw::GpuDeviceProfile &prof) noexcept { return std::max<uint32_t>(256u, prof.multiprocessor_count * 8u); }
inline bool IsScalarColDType(int32_t dt) noexcept { return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL) || dt == TENZZA_DTYPE_I128; }
inline bool IsFixed64ColDType(int32_t dt) noexcept { return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL; }
inline bool IsSignedIntDType(int32_t dt) noexcept { return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64; }
inline bool IsIntLikeDType(int32_t dt) noexcept { return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL; }
inline bool ProgHasMissingStringPred(const TenzzaExprProgramDesc *prog, const uint8_t *d_string_preds, uint32_t num_spreds) noexcept {
    if (!prog) return false;
    const uint16_t n = std::min<uint16_t>(prog->num_instructions, TENZZA_EXPR_MAX_INSTRUCTIONS);
    for (uint16_t i = 0u; i < n; ++i)
        if (prog->instructions[i].opcode == TENZZA_EOP_STRING_PRED_REF && (!d_string_preds || prog->instructions[i].src0_reg >= num_spreds)) return true;
    return false;
}

__global__ void RadixTransposeHistKernel(const uint32_t *d_blk_hist, uint32_t grid, uint32_t nb, uint32_t *d_col_hist) {
    const uint32_t total = grid * nb;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x)
        d_col_hist[(i % nb) * grid + (i / nb)] = d_blk_hist[i];
    if (blockIdx.x == 0u && threadIdx.x == 0u) d_col_hist[total] = 0u;
}
__global__ void RadixUntransposeOffsKernel(const uint32_t *d_col_off, uint32_t grid, uint32_t nb, uint32_t *d_blk_off, uint32_t *d_part_off) {
    const uint32_t total = grid * nb;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x)
        d_blk_off[(i % grid) * nb + (i / grid)] = d_col_off[i];
    for (uint32_t b = blockIdx.x * blockDim.x + threadIdx.x; b <= nb; b += gridDim.x * blockDim.x)
        d_part_off[b] = d_col_off[b * grid];
}
__global__ void RadixNarrowRidsKernel(const uint64_t *d_src, uint32_t n, uint32_t *d_dst) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        d_dst[i] = static_cast<uint32_t>(d_src[i]);
}

struct RestoreActiveDevice { int prev = -1; bool restore = false; ~RestoreActiveDevice() { if (restore) (void)hipSetDevice(prev); } };
inline bool ResolveArchHint(int32_t device_id, std::string &arch_out) {
    arch_out.clear();
#ifdef TENZZA_GPU_BACKEND_ROCM
    hipDeviceProp_t prop{}; if (HipFail(hipGetDeviceProperties(&prop, device_id))) return false;
    arch_out = prop.gcnArchName;
#else
    (void)device_id;
#endif
    return true;
}
inline bool AllocAlignedDeviceBuf(StreamScopedDeviceBuf &buf, size_t &bytes_out, size_t nbytes, int32_t device_id, hipStream_t stream, bool bind_stream = true) {
    bytes_out = 0u; const size_t req = nbytes ? AlignUp(nbytes) : kAlign;
    if (!(bind_stream ? buf.Alloc(static_cast<uint64_t>(req), device_id, stream) : buf.Alloc(static_cast<uint64_t>(req), device_id))) return false;
    bytes_out = req; return true;
}
struct BumpAlloc {
    uint8_t *base = nullptr; size_t cap = 0u, off = 0u;
    BumpAlloc(uint8_t *b, size_t c) : base(b), cap(c), off(0u) {}
    void *AllocBytes(size_t nbytes) { const size_t need = AlignUp(nbytes); if (need > cap - off) return nullptr; void *p = base + off; off += need; return p; }
    template <typename T> T *Alloc(size_t count) { return reinterpret_cast<T *>(AllocBytes(count * sizeof(T))); }
};
struct StageFilterStatusDev { uint64_t popcount; uint32_t flags[2]; };
struct StageVarcharFlatDescDev { const uint8_t *d_bytes; const uint32_t *d_offs; const uint32_t *d_lens; uint64_t byte_count; };

__global__ void ShortStr128LensKernel(const uint64_t *__restrict__ d_k128, uint64_t n,
                                      uint32_t *__restrict__ d_lens_scan,
                                      uint32_t *__restrict__ d_out_lens,
                                      detail::FusedDictKeyStatusDev *__restrict__ d_st) {
    __shared__ uint64_t s_b[kStageBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint64_t lb = 0ULL;
    uint32_t ln = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i <= n; i += stride) {
        if (i == n) { d_lens_scan[i] = 0u; continue; }
        const uint32_t tag = static_cast<uint32_t>(d_k128[i * 2ULL + 1ULL] & 0xFFULL);
        const uint32_t len = (tag == 0xFFu) ? 0u : ((tag <= 15u) ? tag : 0u);
        if (tag == 0xFFu) ln = 1u;
        d_lens_scan[i] = len;
        if (d_out_lens) d_out_lens[i] = len;
        lb += len;
    }
    if (ln) atomicOr(&d_st->any_null, 1u);
    s_b[tid] = lb;
    __syncthreads();
    for (uint32_t s = kStageBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_b[tid] += s_b[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_b[0] != 0ULL) atomicAdd(&d_st->total_bytes, static_cast<unsigned long long>(s_b[0]));
}

__global__ void ShortStr128CopyKernel(const uint64_t *__restrict__ d_k128, uint64_t n,
                                      const uint32_t *__restrict__ d_lens,
                                      const uint32_t *__restrict__ d_offs,
                                      uint8_t *__restrict__ d_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t len = d_lens[i];
        if (len == 0u) continue;
        const uint64_t hi = d_k128[i * 2ULL], lo = d_k128[i * 2ULL + 1ULL];
        uint8_t *dst = d_out + d_offs[i];
        const uint32_t nhi = (len < 8u) ? len : 8u;
        for (uint32_t b = 0u; b < nhi; ++b) dst[b] = static_cast<uint8_t>((hi >> (56u - b * 8u)) & 0xFFULL);
        for (uint32_t b = 8u; b < len; ++b) dst[b] = static_cast<uint8_t>((lo >> (56u - (b - 8u) * 8u)) & 0xFFULL);
    }
}

bool ResolveShortStr128VarcharCol(StageGpuColTable &tbl, const TenzzaColumnView &v,
                                  uint32_t &idx_out, StageVarcharFlatDescDev &desc_out) {
    if (v.storage_kind != TENZZA_STORAGE_FLAT || v.dtype != TENZZA_DTYPE_VARCHAR ||
        v.d_indexed_row_ids != nullptr || v.row_count != tbl.row_count) {
        return false;
    }
    if (tbl.row_count > 0ULL && (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))) return false;
    if (tbl.row_count > 0ULL && v.byte_count > tbl.row_count * 15ULL) return false;
    StageResolvedInput ri{};
    ri.col.dtype = TENZZA_DTYPE_VARCHAR;
    ri.col.source_kind = StageSourceKind::VARCHAR_SHORT_STR128;
    ri.col.has_nulls = (v.has_nulls != 0u && v.d_valid_bits != nullptr) ? 1u : 0u;
    desc_out = {static_cast<const uint8_t *>(v.d_data), v.d_offs, v.d_lens, v.byte_count};
    StageFlatColArg flat_arg{nullptr, (ri.col.has_nulls != 0u) ? static_cast<const void *>(v.d_valid_bits) : nullptr};
    ri.dedup_a = reinterpret_cast<uint64_t>(v.d_offs);
    ri.dedup_b = reinterpret_cast<uint64_t>(v.d_data);
    ri.dedup_c = reinterpret_cast<uint64_t>(v.d_lens);
    ri.dedup_d = reinterpret_cast<uint64_t>(flat_arg.valid);
    return tbl.RegisterResolved(ri, flat_arg, StageCompColArg{}, idx_out);
}

inline bool StageKernelColsIntoBump(const StageKernelColsHost &h, BumpAlloc &ba, uint8_t *h_stage,
                                    size_t &h_off, hipStream_t stream, StageKernelCols *&d_out) {
    return StageKernelColsUploadAsync(h, ba.base, ba.cap, ba.off, h_stage, h_off,
                                      static_cast<void *>(stream), d_out);
}

bool ResolveDictVarcharCol(StageGpuColTable &tbl, const TenzzaColumnView &v, uint32_t &idx_out,
                           detail::FusedDictKeyMeta &dmeta_out) {
    dmeta_out = detail::FusedDictKeyMeta{};
    if (v.d_indexed_row_ids != nullptr || v.row_count != tbl.row_count ||
        v.dtype != TENZZA_DTYPE_VARCHAR) {
        return false;
    }
    StageResolvedInput ri{};
    ri.col.dtype = TENZZA_DTYPE_VARCHAR;
    StageFlatColArg flat_arg{nullptr, nullptr};
    StageCompColArg comp_arg{};

    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        if (tbl.row_count > 0ULL && tbl.device_id != 0) return false;
        ri.col.source_kind = StageSourceKind::VARCHAR_DICT_REF;
        if (tbl.row_count > 0ULL) {
            const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : tbl.row_count;
            TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
            auto entry = tenzza::storage::internal::Store().Find(ck);
            if (!entry || entry->layout != TENZZA_COL_VARCHAR_DICT || !entry->vdict ||
                entry->vdict->total_rows < tbl.row_count || !entry->vdict->d_row_codes) {
                return false;
            }
            const auto &vd = *entry->vdict;
            ri.col.has_nulls = (vd.null_rows > 0ULL || v.has_nulls != 0u) ? 1u : 0u;
            flat_arg.data = vd.d_row_codes;
            ri.is_dict_card = true;
            ri.dict_max_code = vd.num_unique;
            dmeta_out = {vd.d_dict_bytes, vd.d_dict_off, vd.d_dict_len, vd.num_unique, 1u, 1u};
            tbl.pins.push_back(std::move(entry));
        }
    } else if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (v.dict_is_canonical == 0u || v.d_dict_valid_bits != nullptr) return false;
        if (tbl.row_count > 0ULL && !v.d_dict_codes) return false;
        ri.col.source_kind = StageSourceKind::VARCHAR_DICT_TRANSIENT;
        ri.col.has_nulls = (v.has_nulls != 0u || v.d_valid_bits != nullptr) ? 1u : 0u;
        flat_arg.data = v.d_dict_codes;
        flat_arg.valid = v.d_valid_bits;
        ri.is_dict_card = (v.dict_cardinality > 0u);
        ri.dict_max_code = (v.dict_cardinality > 0u) ? (v.dict_cardinality - 1u) : 0u;
        dmeta_out = {static_cast<const uint8_t *>(v.d_data), v.d_offs, v.d_lens,
                     v.dict_cardinality, 0u, 1u};
    } else {
        return false;
    }
    ri.dedup_a = reinterpret_cast<uint64_t>(flat_arg.data);
    ri.dedup_b = reinterpret_cast<uint64_t>(flat_arg.valid);
    return tbl.RegisterResolved(ri, flat_arg, comp_arg, idx_out);
}

int32_t NormalizeAggOpHost(int32_t op) noexcept {
    if (op == TENZZA_AGG_OP_SUM_CHECKED_I128) return TENZZA_AGG_OP_SUM_I128;
    if (op == TENZZA_AGG_OP_AVG_CHECKED_I128) return TENZZA_AGG_OP_AVG;
    return op;
}

bool ValidateAggOutputDType(int32_t agg_op, int32_t input_dtype, int32_t dst_dtype) noexcept {
    switch (agg_op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT:
    case TENZZA_AGG_OP_COUNT_DISTINCT:
        return tenzza::expr::IsIntegerDType(static_cast<uint8_t>(dst_dtype));
    case TENZZA_AGG_OP_SUM_I128:
    case TENZZA_AGG_OP_SUM_CHECKED_I128:
        return dst_dtype == TENZZA_DTYPE_I128 || dst_dtype == TENZZA_DTYPE_I64 ||
               dst_dtype == TENZZA_DTYPE_F64;
    case TENZZA_AGG_OP_SUM_F64:
    case TENZZA_AGG_OP_AVG:
    case TENZZA_AGG_OP_AVG_CHECKED_I128:
        return dst_dtype == TENZZA_DTYPE_F64 || dst_dtype == TENZZA_DTYPE_F32;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX:
        return dst_dtype == input_dtype && IsScalarColDType(dst_dtype);
    default:
        return false;
    }
}

void PropagateExternalOverflow(hipStream_t stream, uint32_t *d_ext_ovf) {
    if (!d_ext_ovf) return;
    const uint32_t one = 1u;
    (void)hipMemcpyAsync(d_ext_ovf, &one, sizeof(uint32_t), hipMemcpyHostToDevice, stream);
    (void)hipStreamSynchronize(stream);
}

bool IsIntAvgItem(const StageAggItemSpec &ag) noexcept {
    return NormalizeAggOpHost(ag.agg_op) == TENZZA_AGG_OP_AVG &&
           (IsIntLikeDType(ag.val_dtype) || ag.val_dtype == TENZZA_DTYPE_I128);
}

uint64_t EstimateSoaBytesPerSlot(const StageSinkSpec &sink) noexcept {
    uint64_t bps = 0ULL;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        const int32_t op = NormalizeAggOpHost(ag.agg_op);
        if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) bps += 8ULL;
        else if (op == TENZZA_AGG_OP_SUM_I128 || IsIntAvgItem(ag) ||
                 ((op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) && ag.val_dtype == TENZZA_DTYPE_I128))
            bps += 32ULL;
        else bps += 16ULL;
    }
    return bps;
}

size_t EstimateSoaBytes(const StageSinkSpec &sink, uint64_t total_slots, uint64_t distinct_cap = 0ULL) noexcept {
    const size_t s = static_cast<size_t>(total_slots);
    const size_t dc = static_cast<size_t>(distinct_cap);
    size_t tot = 0u;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        const int32_t op = NormalizeAggOpHost(ag.agg_op);
        if (op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            tot += AlignUp(s * sizeof(uint64_t)) + 2u * AlignUp(dc * sizeof(uint64_t)) + kAlign;
        } else if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
            tot += AlignUp(s * sizeof(uint64_t));
        } else if (op == TENZZA_AGG_OP_SUM_I128 || IsIntAvgItem(ag) ||
                   ((op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) && ag.val_dtype == TENZZA_DTYPE_I128)) {
            tot += 4u * AlignUp(s * sizeof(uint64_t));
        } else {
            tot += 2u * AlignUp(s * sizeof(uint64_t));
        }
    }
    return tot + kAlign;
}

bool AllocInitSoa(const StageSinkSpec &sink, uint64_t total_slots, uint64_t distinct_cap,
                  uint8_t *h_dcap_slot, BumpAlloc &ba, hipStream_t stream, StageAggSoaDev &soa_out) {
    soa_out = StageAggSoaDev{};
    const size_t s = static_cast<size_t>(total_slots);
    const size_t dc = static_cast<size_t>(distinct_cap);
    const size_t z_start = ba.off;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        const int32_t op = NormalizeAggOpHost(ag.agg_op);
        auto &p = soa_out.ptrs[a];
        if (op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            if (!(p.u64_a = ba.Alloc<uint64_t>(s)) || !(p.u64_c = ba.Alloc<uint64_t>(dc)) ||
                !(p.u64_d = ba.Alloc<uint64_t>(1u))) return false;
        } else if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
            if (!(p.u64_a = ba.Alloc<uint64_t>(s))) return false;
        } else if (op == TENZZA_AGG_OP_SUM_I128 || IsIntAvgItem(ag) ||
                   ((op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) && ag.val_dtype == TENZZA_DTYPE_I128)) {
            if (!(p.u64_a = ba.Alloc<uint64_t>(s)) || !(p.u64_b = ba.Alloc<uint64_t>(s)) ||
                !(p.u64_c = ba.Alloc<uint64_t>(s)) || !(p.u64_d = ba.Alloc<uint64_t>(s))) return false;
        } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
            if (!(p.f64_a = ba.Alloc<double>(s)) || !(p.u64_b = ba.Alloc<uint64_t>(s))) return false;
        } else {
            if (op == TENZZA_AGG_OP_MAX && !(p.u64_a = ba.Alloc<uint64_t>(s))) return false;
            if (!(p.u64_b = ba.Alloc<uint64_t>(s))) return false;
        }
    }
    const size_t z_end = ba.off;
    if (z_end > z_start && HipFail(hipMemsetAsync(ba.base + z_start, 0x00, z_end - z_start, stream))) return false;
    const size_t ff_start = ba.off;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const int32_t op = NormalizeAggOpHost(sink.aggs[a].agg_op);
        if (op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            if (!(soa_out.ptrs[a].u64_b = ba.Alloc<uint64_t>(dc))) return false;
        } else if (op == TENZZA_AGG_OP_MIN && sink.aggs[a].val_dtype != TENZZA_DTYPE_I128) {
            if (!(soa_out.ptrs[a].u64_a = ba.Alloc<uint64_t>(s))) return false;
        }
    }
    const size_t ff_end = ba.off;
    if (ff_end > ff_start && HipFail(hipMemsetAsync(ba.base + ff_start, 0xFF, ff_end - ff_start, stream))) return false;
    if (distinct_cap > 0ULL && h_dcap_slot) {
        std::memcpy(h_dcap_slot, &distinct_cap, sizeof(uint64_t));
        for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
            if (sink.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT &&
                HipFail(hipMemcpyAsync(soa_out.ptrs[a].u64_d, h_dcap_slot, sizeof(uint64_t), hipMemcpyHostToDevice, stream))) {
                return false;
            }
        }
    }
    return true;
}

detail::FusedSampleNdvOutcome SamplePlainKeysNdv(const StageGpuColTable &col_tbl,
                                                 const uint32_t *key_ridxs,
                                                 const uint8_t *key_is_dict,
                                                 uint32_t num_keys,
                                                 const uint64_t *d_global_filter,
                                                 uint64_t rows,
                                                 uint64_t max_b3_ndv,
                                                 hipStream_t caller_stream,
                                                 int32_t device_id) {
    detail::FusedSampleNdvOutcome out{};
    detail::FusedSamplePlan h_plan{};
    h_plan.num_keys = num_keys;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const uint32_t ridx = key_ridxs[k];
        if (ridx >= col_tbl.host_inputs.size()) return out;
        const auto &ci = col_tbl.host_inputs[ridx].col;
        auto &ka = h_plan.keys[k];
        ka.has_nulls = ci.has_nulls;
        if (key_is_dict[k] != 0u) {
            ka.storage_kind = detail::FusedSampleColKind::DictCodeU32;
            ka.dtype = TENZZA_DTYPE_U32;
            ka.flat = col_tbl.flat_args[ridx];
        } else if (ci.source_kind == StageSourceKind::FIXED_COMP_REF) {
            ka.storage_kind = detail::FusedSampleColKind::CompressedFixed;
            ka.dtype = static_cast<uint8_t>(ci.dtype);
            ka.comp = col_tbl.comp_args[ridx];
        } else {
            ka.storage_kind = detail::FusedSampleColKind::FlatBitmask;
            ka.dtype = static_cast<uint8_t>(ci.dtype);
            ka.flat = col_tbl.flat_args[ridx];
        }
    }

    constexpr size_t kScratchU32 = static_cast<size_t>(detail::kFusedSampleHtSlots) + 64u;
    const size_t stage_bytes = AlignUp(sizeof(detail::FusedSamplePlan)) +
                               AlignUp(kScratchU32 * sizeof(uint32_t)) + kAlign;
    const size_t host_bytes = std::max<size_t>(4096u, AlignUp(sizeof(detail::FusedSamplePlan)) + kAlign);
    DefaultStreamFence fence;
    auto lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, stage_bytes, device_id);
    if (!lease || !lease.Ensure(stage_bytes, host_bytes, device_id)) return out;
    hipStream_t stream = lease.stream();
    if (!fence.Wait(stream, caller_stream, device_id)) return out;

    BumpAlloc ba(lease.d_base(), lease.d_cap());
    auto *d_plan = ba.Alloc<detail::FusedSamplePlan>(1u);
    auto *d_scratch = ba.Alloc<uint32_t>(kScratchU32);
    if (!d_plan || !d_scratch) return out;
    uint8_t *h_stage = lease.h_meta();
    const size_t off_out = AlignUp(sizeof(detail::FusedSamplePlan));
    std::memcpy(h_stage, &h_plan, sizeof(detail::FusedSamplePlan));
    if (HipFail(hipMemcpyAsync(d_plan, h_stage, sizeof(detail::FusedSamplePlan), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(d_scratch, 0, (detail::kFusedSampleHtSlots + 6u) * sizeof(uint32_t), stream))) {
        return out;
    }
    detail::LaunchFusedSampleKeysNdv(stream, d_plan, d_global_filter, rows,
                                     d_scratch, d_scratch + detail::kFusedSampleHtSlots);
    uint32_t h_res[6]{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_stage + off_out, d_scratch + detail::kFusedSampleHtSlots,
                               sizeof(h_res), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return out;
    }
    std::memcpy(h_res, h_stage + off_out, sizeof(h_res));
    return detail::EvaluateSampleNdvCounters(h_res, max_b3_ndv);
}

template <class LaunchLensFn, class LaunchCopyFn>
TenzzaAggStatus MaterializeVarcharKeyCommon(hipStream_t stream, uint8_t *h_stage, uint64_t out_groups,
                                            TenzzaColumnView &dst, int32_t device_id,
                                            uint64_t vram_budget, size_t &peak_bytes,
                                            LaunchLensFn &&launch_lens, LaunchCopyFn &&launch_copy) {
    if (!dst.d_offs) return TENZZA_AGG_ERR_INVALID_ARG;
    const size_t scan_count = static_cast<size_t>(out_groups) + 1u;
    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, temp_bytes, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), scan_count, nullptr))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    const size_t need = AlignUp(sizeof(detail::FusedDictKeyStatusDev)) +
                        AlignUp(scan_count * sizeof(uint32_t)) +
                        AlignUp(temp_bytes == 0u ? kAlign : temp_bytes) + kAlign;
    if (vram_budget > 0ULL && static_cast<uint64_t>(need) > vram_budget) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    StreamScopedDeviceBuf scratch(device_id, stream);
    size_t scratch_bytes = 0u;
    if (!AllocAlignedDeviceBuf(scratch, scratch_bytes, need, device_id, stream)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    peak_bytes += scratch_bytes;
    BumpAlloc ba(scratch.As<uint8_t>(), scratch_bytes);
    auto *d_st = ba.Alloc<detail::FusedDictKeyStatusDev>(1u);
    auto *d_lens = ba.Alloc<uint32_t>(scan_count);
    void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kAlign : temp_bytes);
    if (!d_st || !d_lens || !d_temp) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    StreamSyncGuard sg;
    sg.Arm(stream);
    if (HipFail(hipMemsetAsync(d_st, 0, sizeof(detail::FusedDictKeyStatusDev), stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    launch_lens(d_lens, d_st);
    size_t exec_temp = temp_bytes;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_lens, dst.d_offs, scan_count, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    detail::FusedDictKeyStatusDev h_st{};
    if (HipFail(hipMemcpyAsync(h_stage, d_st, sizeof(h_st), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    sg.Disarm();
    std::memcpy(&h_st, h_stage, sizeof(h_st));
    const uint64_t total_bytes = static_cast<uint64_t>(h_st.total_bytes);
    if (dst.byte_count > 0ULL && total_bytes > dst.byte_count) return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    if (total_bytes > 0ULL) {
        if (!dst.d_data) return TENZZA_AGG_ERR_INVALID_ARG;
        sg.Arm(stream);
        launch_copy(d_lens);
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        sg.Disarm();
    }
    dst.row_count = out_groups;
    dst.byte_count = total_bytes;
    dst.has_nulls = (h_st.any_null != 0u) ? 1u : 0u;
    return TENZZA_AGG_OK;
}

TenzzaAggStatus MaterializeDictKeyVarchar(hipStream_t stream, uint8_t *h_stage,
                                          const uint32_t *d_codes, uint64_t out_groups,
                                          const detail::FusedDictKeyMeta &dm,
                                          TenzzaColumnView &dst, int32_t device_id,
                                          uint64_t vram_budget, size_t &peak_bytes) {
    return MaterializeVarcharKeyCommon(
        stream, h_stage, out_groups, dst, device_id, vram_budget, peak_bytes,
        [&](uint32_t *d_lens, detail::FusedDictKeyStatusDev *d_st) {
            detail::LaunchFusedDictKeyLens(stream, GridFor(out_groups + 1ULL), d_codes, out_groups,
                                           dm.d_dict_off, dm.d_dict_len, dm.dict_cardinality,
                                           dm.code_zero_is_empty, d_lens, dst.d_lens, d_st);
        },
        [&](const uint32_t *d_lens) {
            detail::LaunchFusedDictKeyCopy(stream, GridFor(out_groups), d_codes, out_groups,
                                           dm.d_dict_bytes, dm.d_dict_off, d_lens, dst.d_offs,
                                           dm.dict_cardinality, dm.code_zero_is_empty,
                                           static_cast<uint8_t *>(dst.d_data));
        });
}

TenzzaAggStatus MaterializeShortStr128Varchar(hipStream_t stream, uint8_t *h_stage,
                                              const uint64_t *d_k128, uint64_t out_groups,
                                              TenzzaColumnView &dst, int32_t device_id,
                                              uint64_t vram_budget, size_t &peak_bytes) {
    return MaterializeVarcharKeyCommon(
        stream, h_stage, out_groups, dst, device_id, vram_budget, peak_bytes,
        [&](uint32_t *d_lens, detail::FusedDictKeyStatusDev *d_st) {
            ShortStr128LensKernel<<<GridFor(out_groups + 1ULL), kStageBlockThreads, 0, stream>>>(
                d_k128, out_groups, d_lens, dst.d_lens, d_st);
        },
        [&](const uint32_t *d_lens) {
            ShortStr128CopyKernel<<<GridFor(out_groups), kStageBlockThreads, 0, stream>>>(
                d_k128, out_groups, d_lens, dst.d_offs, static_cast<uint8_t *>(dst.d_data));
        });
}

struct SharedGroupedHtState {
    bool initialized = false;
    StageAggMode agg_mode = StageAggMode::GLOBAL_HASH;
    uint8_t key_words = 1u;
    uint32_t extra_slots = 0u;
    uint64_t ht_cap = 0ULL;
    uint64_t direct_min_key = 0ULL;
    uint64_t direct_range = 0ULL;
    uint32_t out_groups = 0u;
    StreamScopedDeviceBuf key_ht_buf;
    size_t key_ht_bytes = 0u;
    StreamScopedDeviceBuf occ_buf;
    size_t occ_bytes = 0u;
    uint64_t *d_ht_k0 = nullptr;
    uint64_t *d_ht_k1 = nullptr;
    uint64_t *d_ht_k2 = nullptr;
    uint32_t *d_ht_rep = nullptr;
};

} // namespace

// ---------------------------------------------------------------------------
// Shared Column Table & StageKernelCols Staging Implementation
// ---------------------------------------------------------------------------

bool StageGpuColTable::RegisterResolved(const StageResolvedInput &ri,
                                        const StageFlatColArg &flat_arg,
                                        const StageCompColArg &comp_arg,
                                        uint32_t &idx_out) {
    StageResolvedInput eff = ri;
    if (active_source_table_id != 0u) {
        eff.col.gather_target_kind = static_cast<uint8_t>(eff.col.source_kind);
        eff.col.source_kind = StageSourceKind::INDEXED_GATHER;
        eff.col.source_table_id = active_source_table_id;
    }
    for (std::size_t i = 0u; i < host_inputs.size(); ++i) {
        const auto &ex = host_inputs[i];
        if (ex.col.source_kind == eff.col.source_kind && ex.col.dtype == eff.col.dtype &&
            ex.col.has_nulls == eff.col.has_nulls && ex.col.source_table_id == eff.col.source_table_id &&
            ex.col.comp_enc_mask == eff.col.comp_enc_mask &&
            ex.col.proven_non_null == eff.col.proven_non_null &&
            ex.col.gather_target_kind == eff.col.gather_target_kind && ex.dedup_a == eff.dedup_a &&
            ex.dedup_b == eff.dedup_b && ex.dedup_c == eff.dedup_c && ex.dedup_d == eff.dedup_d) {
            idx_out = static_cast<uint32_t>(i);
            return true;
        }
    }
    if (host_inputs.size() >= kStageMaxActiveCols) return false;
    idx_out = static_cast<uint32_t>(host_inputs.size());
    host_inputs.push_back(eff);
    flat_args.push_back(flat_arg);
    comp_args.push_back(comp_arg);
    return true;
}

bool StageGpuColTable::ResolveScalarView(const TenzzaColumnView &v, int32_t want_dtype,
                                         uint32_t &idx_out) {
    if (v.d_indexed_row_ids != nullptr || v.row_count != row_count ||
        v.dtype != want_dtype || !IsScalarColDType(v.dtype)) {
        return false;
    }
    if (v.storage_kind != TENZZA_STORAGE_FLAT &&
        v.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) {
        return false;
    }
    if (v.dtype == TENZZA_DTYPE_I128 && v.storage_kind != TENZZA_STORAGE_FLAT) return false;

    StageResolvedInput ri{};
    ri.col.dtype = want_dtype;
    StageFlatColArg flat_arg{nullptr, nullptr};
    StageCompColArg comp_arg{nullptr, nullptr, nullptr, nullptr, 0u, 0u};

    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        if (row_count > 0ULL && v.d_data == nullptr) return false;
        ri.col.source_kind = StageSourceKind::FLAT;
        ri.col.has_nulls = (v.has_nulls != 0u && v.d_valid_bits != nullptr) ? 1u : 0u;
        flat_arg.data = v.d_data;
        flat_arg.valid = (ri.col.has_nulls != 0u) ? static_cast<const void *>(v.d_valid_bits) : nullptr;
        ri.dedup_a = reinterpret_cast<uint64_t>(flat_arg.data);
        ri.dedup_b = reinterpret_cast<uint64_t>(flat_arg.valid);
    } else {
        if (row_count > 0ULL && device_id != 0) return false;
        if (row_count == 0ULL) {
            ri.col.source_kind = StageSourceKind::FLAT;
            ri.col.has_nulls = (v.has_nulls != 0u) ? 1u : 0u;
        } else {
            const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : row_count;
            TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
            auto entry = tenzza::storage::internal::Store().Find(ck);
            if (!entry) return false;
            const uint8_t want_w = tenzza::expr::FixedDTypeByteWidth(static_cast<uint8_t>(want_dtype));
            auto lazy_flat = (entry->layout == TENZZA_COL_FIXED_COMP)
                                 ? tenzza::storage::internal::Store().GetLazyFlat(entry)
                                 : nullptr;
            if (lazy_flat && lazy_flat->d_data && lazy_flat->rows >= row_count &&
                (!lazy_flat->has_null || lazy_flat->d_valid == nullptr) &&
                lazy_flat->width == want_w) {
                ri.col.source_kind = StageSourceKind::FLAT;
                flat_arg.data = lazy_flat->d_data;
                ri.dedup_a = reinterpret_cast<uint64_t>(flat_arg.data);
                if (lazy_flat->num_blocks > 0u && lazy_flat->min_val <= lazy_flat->max_val) {
                    ri.has_bounds = true; ri.min_val = lazy_flat->min_val; ri.max_val = lazy_flat->max_val;
                }
                pins.push_back(std::move(entry));
                pins.push_back(std::move(lazy_flat));
            } else if (entry->layout == TENZZA_COL_FIXED && entry->fixed) {
                auto ff = entry->fixed;
                if (!ff->d_data || ff->rows < row_count ||
                    (ff->has_null && ff->d_valid != nullptr) || ff->width != want_w) {
                    return false;
                }
                ri.col.source_kind = StageSourceKind::FLAT;
                flat_arg.data = ff->d_data;
                ri.dedup_a = reinterpret_cast<uint64_t>(flat_arg.data);
                if (ff->num_blocks > 0u && ff->min_val <= ff->max_val) {
                    ri.has_bounds = true; ri.min_val = ff->min_val; ri.max_val = ff->max_val;
                }
                pins.push_back(std::move(entry));
                pins.push_back(std::move(ff));
            } else if (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp) {
                const auto &fc = *entry->fixed_comp;
                const bool want_sgn = tenzza::expr::IsSignedIntDType(static_cast<uint8_t>(want_dtype));
                const bool is_flt = (want_dtype == TENZZA_DTYPE_F32 || want_dtype == TENZZA_DTYPE_F64);
                const bool fc_w_ok =
                    (want_dtype == TENZZA_DTYPE_BOOL)
                        ? (fc.src_width == 1u)
                        : (is_flt ? (fc.src_width == want_w)
                                  : (fc.src_width > 0u && fc.src_width <= want_w &&
                                     (fc.is_signed == want_sgn ||
                                      (!fc.is_signed && want_sgn && fc.src_width < want_w))));
                if (fc.total_rows < row_count || fc.num_segs == 0u || !fc.d_segs ||
                    !fc_w_ok || fc.h_segs.size() != fc.num_segs) {
                    return false;
                }
                bool any_seg_null = false;
                uint8_t enc_mask = 0u;
                for (uint32_t s = 0u; s < fc.num_segs; ++s) {
                    const auto &hs = fc.h_segs[s];
                    const int32_t enc = hs.encoding;
                    if (enc == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
                        hs.valid_kind != TENZZA_VALID_ALL_VALID) {
                        any_seg_null = true;
                    }
                    if (enc == TENZZA_FIXED_SEG_RLE && !fc.d_rle_prefix) return false;
                    if (enc == TENZZA_FIXED_SEG_CONST_VAL || enc == TENZZA_FIXED_SEG_CONST_ALL_NULL) {
                        enc_mask |= kStageCompEncConst;
                    } else if (enc == TENZZA_FIXED_SEG_RLE) {
                        enc_mask |= kStageCompEncRle;
                    } else if (enc == TENZZA_FIXED_SEG_BITPACKING) {
                        enc_mask |= kStageCompEncBp;
                    } else if (enc == TENZZA_FIXED_SEG_UNCOMPRESSED) {
                        enc_mask |= kStageCompEncUncomp;
                    } else if (enc == kFixedSegByteSplit) {
                        enc_mask |= kStageCompEncByteSplit;
                    } else {
                        return false;
                    }
                    if (is_flt && (enc == TENZZA_FIXED_SEG_BITPACKING || enc == kFixedSegByteSplit)) return false;
                    const bool sw_ok =
                        (enc == TENZZA_FIXED_SEG_CONST_ALL_NULL) ||
                        (want_dtype == TENZZA_DTYPE_BOOL
                             ? (hs.src_width == 1u || enc == TENZZA_FIXED_SEG_CONST_VAL)
                             : (is_flt ? (hs.src_width == want_w)
                                       : (hs.src_width > 0u && hs.src_width <= want_w &&
                                          ((hs.is_signed != 0u) == want_sgn ||
                                           (hs.is_signed == 0u && want_sgn && hs.src_width < want_w)))));
                    if (!sw_ok) return false;
                }
                if (fc.has_delta_for && (enc_mask & kStageCompEncBp) != 0u) enc_mask |= kStageCompEncDeltaFor;
                ri.col.source_kind = StageSourceKind::FIXED_COMP_REF;
                ri.col.has_nulls = (fc.has_null || any_seg_null) ? 1u : 0u;
                ri.col.comp_enc_mask = enc_mask;
                comp_arg = {fc.d_segs, fc.d_payload, fc.d_valid_bits, fc.d_rle_prefix, fc.num_segs, 0u};
                ri.dedup_a = reinterpret_cast<uint64_t>(comp_arg.d_segs);
                ri.dedup_b = reinterpret_cast<uint64_t>(comp_arg.d_payload);
                ri.dedup_c = reinterpret_cast<uint64_t>(comp_arg.d_valid);
                ri.dedup_d = static_cast<uint64_t>(comp_arg.num_segs);
                if (!is_flt && fc.has_minmax) {
                    ri.has_bounds = true; ri.min_val = fc.min_val; ri.max_val = fc.max_val;
                }
                pins.push_back(std::move(entry));
            } else {
                return false;
            }
        }
    }
    return RegisterResolved(ri, flat_arg, comp_arg, idx_out);
}

bool StageGpuColTable::ResolveProgramInputs(const TenzzaExprProgramDesc &prog,
                                            const TenzzaColumnView *views, uint32_t num_views,
                                            std::vector<uint32_t> &col_map_out) {
    col_map_out.assign(num_views, UINT32_MAX);
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const auto &ins = prog.instructions[pc];
        if (ins.opcode != TENZZA_EOP_COLUMN) continue;
        const uint32_t ci = ins.src0_reg;
        if (ci >= num_views || views == nullptr) return false;
        if (col_map_out[ci] != UINT32_MAX) continue;
        uint32_t ridx = 0u;
        if (!ResolveScalarView(views[ci], static_cast<int32_t>(ins.result_type), ridx)) return false;
        col_map_out[ci] = ridx;
    }
    return true;
}

void StageGpuColTable::PopulateKernelColsHost(const StageBuiltPlan &plan,
                                              StageKernelColsHost &out) const {
    const auto &loads = plan.canonical_ir.col_loads.entries;
    out.flat.resize(loads.size());
    out.comp.clear();
    for (std::size_t lid = 0u; lid < loads.size(); ++lid) {
        const uint32_t ridx = plan.load_to_resolved_idx[lid];
        out.flat[lid] = flat_args[ridx];
        if (loads[lid].source_kind == StageSourceKind::FIXED_COMP_REF) {
            out.comp.push_back(comp_args[ridx]);
        }
    }
    for (std::size_t lid = 0u; lid < loads.size(); ++lid) {
        if (loads[lid].source_kind == StageSourceKind::INDEXED_GATHER &&
            static_cast<StageSourceKind>(loads[lid].gather_target_kind) == StageSourceKind::FIXED_COMP_REF) {
            out.comp.push_back(comp_args[plan.load_to_resolved_idx[lid]]);
        }
    }
}

size_t StageKernelColsStageBytes(const StageKernelColsHost &h) noexcept {
    const size_t flat_n = std::max<size_t>(1u, h.flat.size());
    const size_t comp_n = std::max<size_t>(1u, h.comp.size());
    const size_t af_n = std::max<size_t>(1u, h.agg_filter.size());
    return AlignUp(sizeof(StageKernelCols)) + AlignUp(flat_n * sizeof(StageFlatColArg)) +
           AlignUp(comp_n * sizeof(StageCompColArg)) + AlignUp(af_n * sizeof(const uint64_t *));
}

bool StageKernelColsUploadAsync(const StageKernelColsHost &h,
                                uint8_t *d_base, size_t d_cap, size_t &d_off,
                                uint8_t *h_stage, size_t &h_off,
                                void *stream_handle,
                                StageKernelCols *&d_kcols_out) {
    auto alloc_d = [&](size_t nbytes) -> uint8_t * {
        const size_t need = AlignUp(nbytes);
        if (need > d_cap - d_off) return nullptr;
        uint8_t *p = d_base + d_off;
        d_off += need;
        return p;
    };
    const size_t flat_n = std::max<size_t>(1u, h.flat.size());
    const size_t comp_n = std::max<size_t>(1u, h.comp.size());
    const size_t af_n = std::max<size_t>(1u, h.agg_filter.size());
    const size_t flat_bytes = flat_n * sizeof(StageFlatColArg);
    const size_t comp_bytes = comp_n * sizeof(StageCompColArg);
    const size_t af_bytes = af_n * sizeof(const uint64_t *);

    auto *d_flat = reinterpret_cast<StageFlatColArg *>(alloc_d(flat_bytes));
    auto *d_comp = reinterpret_cast<StageCompColArg *>(alloc_d(comp_bytes));
    auto *d_af = reinterpret_cast<const uint64_t **>(alloc_d(af_bytes));
    auto *d_hdr = reinterpret_cast<StageKernelCols *>(alloc_d(sizeof(StageKernelCols)));
    if (!d_flat || !d_comp || !d_af || !d_hdr) return false;

    const size_t off_flat = h_off;
    const size_t off_comp = off_flat + AlignUp(flat_bytes);
    const size_t off_af = off_comp + AlignUp(comp_bytes);
    const size_t off_hdr = off_af + AlignUp(af_bytes);
    h_off = off_hdr + AlignUp(sizeof(StageKernelCols));

    if (!h.flat.empty()) std::memcpy(h_stage + off_flat, h.flat.data(), h.flat.size() * sizeof(StageFlatColArg));
    else std::memset(h_stage + off_flat, 0, sizeof(StageFlatColArg));
    if (!h.comp.empty()) std::memcpy(h_stage + off_comp, h.comp.data(), h.comp.size() * sizeof(StageCompColArg));
    else std::memset(h_stage + off_comp, 0, sizeof(StageCompColArg));
    if (!h.agg_filter.empty()) std::memcpy(h_stage + off_af, h.agg_filter.data(), h.agg_filter.size() * sizeof(const uint64_t *));
    else std::memset(h_stage + off_af, 0, sizeof(const uint64_t *));

    StageKernelCols hdr{d_flat, d_comp, d_af, h.d_sip_bloom_words, h.sip_bloom_num_blocks,
                        h.sip_min_i64, h.sip_max_i64, static_cast<uint32_t>(h.flat.size()),
                        static_cast<uint32_t>(h.comp.size()), static_cast<uint32_t>(h.agg_filter.size()),
                        h.sip_has_zonemap};
    std::memcpy(h_stage + off_hdr, &hdr, sizeof(StageKernelCols));
    hipStream_t stream = static_cast<hipStream_t>(stream_handle);
    if (HipFail(hipMemcpyAsync(d_flat, h_stage + off_flat, flat_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_comp, h_stage + off_comp, comp_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_af, h_stage + off_af, af_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_hdr, h_stage + off_hdr, sizeof(StageKernelCols), hipMemcpyHostToDevice, stream))) return false;
    d_kcols_out = d_hdr;
    return true;
}

namespace {

struct StageCompiledAggRun {
    const StageIR &ir; const StageLiteralBindings &bindings; StageKernelColsHost &h_kcols;
    const StageKeyPackPlan &kp; const std::shared_ptr<CompiledJitModule> &module;
    uint64_t rows = 0ULL, vram_budget_bytes = 0ULL, est_ndv = 0ULL, max_ht_cap = 65536ULL, direct_min_key = 0ULL, direct_range = 0ULL;
    const uint64_t *d_global_filter = nullptr; uint32_t hw_max_grid = 256u, num_probes = 0u, num_inline_spreds = 0u;
    hipStream_t caller_stream = nullptr; uint32_t *d_ext_ovf = nullptr;
    bool any_distinct = false, any_checked_i128 = false, emit_keys_and_rep = true, short_str_key_out_varchar = false;
    const StageDeviceHashTableView *h_probes = nullptr; const StageInlineStrPredDev *h_inline_spreds = nullptr;
    SharedGroupedHtState *shared_ht = nullptr; const detail::FusedDictKeyMeta *dict_key_meta = nullptr;
    const bool *dict_key_out_varchar = nullptr; const StageVarcharFlatDescDev *h_sstr_desc = nullptr;
    const void *const *key_src_rep_data = nullptr;
};

template <typename T>
inline bool StageArrayIntoBump(const T *src, uint32_t count, BumpAlloc &ba, uint8_t *hs, size_t &ho, hipStream_t st, T *&dst) {
    if (!count) return true;
    if (!src) return false;
    dst = ba.Alloc<T>(count);
    if (!dst) return false;
    const size_t nb = static_cast<size_t>(count) * sizeof(T);
    std::memcpy(hs + ho, src, nb);
    if (HipFail(hipMemcpyAsync(dst, hs + ho, nb, hipMemcpyHostToDevice, st))) return false;
    ho += AlignUp(nb);
    return true;
}

struct StageScratchCtx {
    DefaultStreamFence fence;
    tenzza::runtime::arena_pool::ExecSlotLease lease;
    std::vector<uint8_t> h_vec;
    StreamScopedDeviceBuf dev_buf;
    StreamSyncGuard sg;
    hipStream_t stream = nullptr;
    uint8_t *d_base = nullptr, *h_stage = nullptr;
    size_t d_cap = 0u;
    bool Acquire(size_t stage_b, size_t host_b, hipStream_t caller_st, int32_t dev_id) {
        if (caller_st != nullptr || tenzza::runtime::lock_order::CurrentThreadLockState().exec_slot_depth > 0u) {
            stream = caller_st; size_t sd_b = 0u;
            if (!AllocAlignedDeviceBuf(dev_buf, sd_b, stage_b, dev_id, stream)) return false;
            h_vec.assign(host_b, 0u);
            d_base = dev_buf.As<uint8_t>(); d_cap = sd_b; h_stage = h_vec.data();
            sg.Arm(stream, dev_id, true); return true;
        }
        lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, stage_b, dev_id);
        if (!lease || !lease.Ensure(stage_b, host_b, dev_id) || !fence.Wait(lease.stream(), caller_st, dev_id)) return false;
        stream = lease.stream(); d_base = lease.d_base(); d_cap = lease.d_cap(); h_stage = lease.h_meta();
        sg.Arm(stream, dev_id, true); return true;
    }
};

inline void FillFinalAggDescs(const StageSinkSpec &sink, const TenzzaAggResultDesc *res, detail::FusedFinalAggDesc *dst) {
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        dst[a] = {static_cast<uint8_t>(NormalizeAggOpHost(ag.agg_op)), static_cast<uint8_t>(ag.val_dtype),
                  static_cast<uint8_t>(res->out_agg_cols[a].dtype), static_cast<uint8_t>(IsIntAvgItem(ag) ? 1u : 0u),
                  res->out_agg_cols[a].d_data, res->out_agg_cols[a].d_valid_bits};
    }
}

TenzzaAggStatus RunCompiledStageAgg(const StageCompiledAggRun &c, TenzzaAggResultDesc *result_inout,
                                    int32_t device_id, bool *out_handled) {
    const uint64_t rows = c.rows;
    const uint32_t num_probes = c.num_probes, num_spreds = c.num_inline_spreds, hw_max_grid = c.hw_max_grid;
    const bool any_distinct = c.any_distinct, any_checked_i128 = c.any_checked_i128, emit_keys_and_rep = c.emit_keys_and_rep;
    const bool reuse_shared_ht = (c.shared_ht && c.shared_ht->initialized);
    const auto &module = c.module; const auto &kp = c.kp; const auto &sink = c.ir.sink;
    const uint32_t *d_abort_flag = const_cast<const uint32_t *>(tenzza::runtime::GetActiveThreadCancelFlag());
    const uint8_t *d_string_preds = nullptr;
    const size_t const_bytes = std::max<size_t>(1u, c.bindings.words.size()) * sizeof(uint64_t);
    const size_t kcols_bytes = StageKernelColsStageBytes(c.h_kcols);
    const size_t probe_bytes = num_probes ? AlignUp(static_cast<size_t>(num_probes) * sizeof(StageDeviceHashTableView)) : 0u;
    const size_t spred_bytes = num_spreds ? AlignUp(static_cast<size_t>(num_spreds) * sizeof(StageInlineStrPredDev)) : 0u;

    // Mode 1: Ungrouped A0 (1..16 Aggs per batch)
    if (c.ir.kind == StageKind::AGG_UNGROUPED) {
        const uint32_t nblocks = rows ? std::min<uint32_t>(hw_max_grid, GridFor(rows)) : 0u;
        const size_t part_bytes = nblocks ? AlignUp(static_cast<size_t>(nblocks) * sink.num_aggs * sizeof(StageA0Partial)) : kAlign;
        const size_t stage_bytes = kcols_bytes + probe_bytes + spred_bytes + AlignUp(const_bytes) + AlignUp(sizeof(detail::FusedA0FinalPlan)) +
                                   (any_distinct ? AlignUp(sizeof(StageAggSoaDev)) : 0u) + part_bytes + kAlign * 3u;
        if (c.vram_budget_bytes && static_cast<uint64_t>(stage_bytes) > c.vram_budget_bytes) return TENZZA_AGG_OK;
        const size_t host_bytes = std::max<size_t>(4096u, kcols_bytes + probe_bytes + spred_bytes + AlignUp(const_bytes) +
            AlignUp(sizeof(detail::FusedA0FinalPlan)) + (any_distinct ? AlignUp(sizeof(StageAggSoaDev)) : 0u) + kAlign * 2u);
        StageScratchCtx sc;
        if (!sc.Acquire(stage_bytes, host_bytes, c.caller_stream, device_id)) return TENZZA_AGG_OK;
        hipStream_t stream = sc.stream;
        BumpAlloc ba(sc.d_base, sc.d_cap); uint8_t *h_stage = sc.h_stage; size_t h_off = 0u;
        StageKernelCols *d_kcols = nullptr; StageDeviceHashTableView *d_probes = nullptr; StageInlineStrPredDev *d_spreds = nullptr;
        if (!StageKernelColsIntoBump(c.h_kcols, ba, h_stage, h_off, stream, d_kcols) ||
            !StageArrayIntoBump(c.h_probes, num_probes, ba, h_stage, h_off, stream, d_probes) ||
            !StageArrayIntoBump(c.h_inline_spreds, num_spreds, ba, h_stage, h_off, stream, d_spreds)) return TENZZA_AGG_OK;
        auto *d_consts = ba.Alloc<uint64_t>(std::max<size_t>(1u, c.bindings.words.size()));
        auto *d_fplan = ba.Alloc<detail::FusedA0FinalPlan>(1u);
        auto *d_partials = ba.Alloc<StageA0Partial>(std::max<size_t>(1u, static_cast<size_t>(nblocks) * sink.num_aggs));
        auto *d_flags = ba.Alloc<uint32_t>(kStageMaxAggs + 4u);
        StageAggSoaDev *d_dsoa = any_distinct ? ba.Alloc<StageAggSoaDev>(1u) : nullptr;
        if (!d_consts || !d_fplan || !d_partials || !d_flags || (any_distinct && !d_dsoa)) return TENZZA_AGG_OK;

        StreamScopedDeviceBuf dist_buf(device_id, stream); size_t dist_bytes = 0u;
        const size_t off_consts = h_off, off_fplan = off_consts + AlignUp(const_bytes);
        const size_t off_dsoa = off_fplan + AlignUp(sizeof(detail::FusedA0FinalPlan));
        const size_t off_flags = off_dsoa + (any_distinct ? AlignUp(sizeof(StageAggSoaDev)) : 0u);
        StreamSyncGuard dist_sg;
        if (any_distinct && nblocks > 0u) {
            const uint64_t dcap = std::clamp<uint64_t>(NextPow2U64(std::max<uint64_t>(1024ULL, std::min<uint64_t>(rows, 524288ULL) * 2ULL)), 1024ULL, 1048576ULL);
            uint32_t nd = 0u; for (uint32_t a = 0u; a < sink.num_aggs; ++a) if (sink.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) ++nd;
            const size_t dneed = static_cast<size_t>(nd) * (2u * AlignUp(static_cast<size_t>(dcap) * sizeof(uint64_t)) + kAlign) + kAlign;
            if ((c.vram_budget_bytes && static_cast<uint64_t>(stage_bytes + dneed) > c.vram_budget_bytes) ||
                !AllocAlignedDeviceBuf(dist_buf, dist_bytes, dneed, device_id, stream)) return TENZZA_AGG_OK;
            BumpAlloc dba(dist_buf.As<uint8_t>(), dist_bytes); StageAggSoaDev h_dsoa{};
            dist_sg.Arm(stream, device_id, true); std::memcpy(h_stage + off_flags, &dcap, sizeof(uint64_t));
            for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
                if (sink.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
                auto &p = h_dsoa.ptrs[a];
                if (!(p.u64_b = dba.Alloc<uint64_t>(static_cast<size_t>(dcap))) || !(p.u64_c = dba.Alloc<uint64_t>(static_cast<size_t>(dcap))) ||
                    !(p.u64_d = dba.Alloc<uint64_t>(1u)) || HipFail(hipMemsetAsync(p.u64_b, 0xFF, static_cast<size_t>(dcap) * sizeof(uint64_t), stream)) ||
                    HipFail(hipMemcpyAsync(p.u64_d, h_stage + off_flags, sizeof(uint64_t), hipMemcpyHostToDevice, stream))) return TENZZA_AGG_OK;
            }
            std::memcpy(h_stage + off_dsoa, &h_dsoa, sizeof(StageAggSoaDev));
            if (HipFail(hipMemcpyAsync(d_dsoa, h_stage + off_dsoa, sizeof(StageAggSoaDev), hipMemcpyHostToDevice, stream))) return TENZZA_AGG_OK;
        }
        detail::FusedA0FinalPlan h_fplan{}; h_fplan.num_aggs = sink.num_aggs; FillFinalAggDescs(sink, result_inout, h_fplan.aggs);
        if (!c.bindings.words.empty()) std::memcpy(h_stage + off_consts, c.bindings.words.data(), c.bindings.words.size() * sizeof(uint64_t));
        else std::memset(h_stage + off_consts, 0, sizeof(uint64_t));
        std::memcpy(h_stage + off_fplan, &h_fplan, sizeof(detail::FusedA0FinalPlan));
        if (HipFail(hipMemcpyAsync(d_consts, h_stage + off_consts, const_bytes, hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_fplan, h_stage + off_fplan, sizeof(detail::FusedA0FinalPlan), hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemsetAsync(d_flags, 0, (kStageMaxAggs + 4u) * sizeof(uint32_t), stream))) return TENZZA_AGG_OK;
        if (nblocks > 0u) {
            const uint64_t *d_gfilt = c.d_global_filter; uint64_t num_rows_arg = rows;
            void *kargs[12]{}; int nk = 0;
            kargs[nk++] = &d_kcols; kargs[nk++] = &d_consts; kargs[nk++] = &d_gfilt; kargs[nk++] = &num_rows_arg;
            kargs[nk++] = &d_partials; kargs[nk++] = &d_flags; kargs[nk++] = &d_abort_flag; kargs[nk++] = &d_string_preds;
            if (any_distinct) kargs[nk++] = &d_dsoa;
            if (num_probes > 0u) kargs[nk++] = &d_probes;
            if (num_spreds > 0u) kargs[nk++] = &d_spreds;
            if (!module->Launch(nblocks, kStageBlockThreads, stream, kargs)) { (void)hipStreamSynchronize(stream); return TENZZA_AGG_OK; }
            if (num_probes > 0u) {
                uint32_t h_pre[2]{};
                if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(h_stage + off_flags, d_flags, sizeof(h_pre), hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_OK;
                std::memcpy(h_pre, h_stage + off_flags, sizeof(h_pre));
                if (h_pre[1]) { dist_sg.Disarm(); sc.sg.Disarm(); return TENZZA_AGG_OK; }
                if (h_pre[0]) { dist_sg.Disarm(); sc.sg.Disarm(); PropagateExternalOverflow(stream, c.d_ext_ovf); *out_handled = true; return TENZZA_AGG_ERR_OVERFLOW; }
            }
        }
        detail::LaunchFusedA0Finalize(stream, d_fplan, d_partials, nblocks, &d_flags[2], &d_flags[0]);
        uint32_t h_flags[kStageMaxAggs + 4u]{};
        if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(h_stage + off_flags, d_flags, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_OK;
        dist_sg.Disarm(); sc.sg.Disarm(); std::memcpy(h_flags, h_stage + off_flags, sizeof(h_flags));
        if (h_flags[1]) return TENZZA_AGG_OK;
        if (tenzza::runtime::IsActiveThreadCancelled()) { *out_handled = true; return TENZZA_AGG_ERR_KERNEL_LAUNCH; }
        if (h_flags[0]) { PropagateExternalOverflow(stream, c.d_ext_ovf); *out_handled = true; return TENZZA_AGG_ERR_OVERFLOW; }
        result_inout->out_num_groups = 1ULL; result_inout->executed_variant = TENZZA_AGG_VARIANT_A0_TREE_RLE;
        result_inout->spill_triggered = 0u; result_inout->partitions_processed = 0u;
        result_inout->peak_scratch_bytes = std::max<uint64_t>(result_inout->peak_scratch_bytes, stage_bytes + dist_bytes);
        for (uint32_t a = 0u; a < sink.num_aggs; ++a) { result_inout->out_agg_cols[a].row_count = 1ULL; result_inout->out_agg_cols[a].has_nulls = (h_flags[2u + a] != 0u) ? 1u : 0u; }
        *out_handled = true; return TENZZA_AGG_OK;
    }

    // Mode 2: Grouped (DIRECT_ARRAY / SMEM_HASH / GLOBAL_HASH)
    auto set_empty_grouped = [&](uint64_t peak_b) {
        result_inout->out_num_groups = 0ULL; result_inout->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        result_inout->spill_triggered = 0u; result_inout->partitions_processed = 0u;
        result_inout->peak_scratch_bytes = std::max<uint64_t>(result_inout->peak_scratch_bytes, peak_b);
        if (emit_keys_and_rep && result_inout->out_key_cols)
            for (uint32_t k = 0u; k < sink.num_keys; ++k) { result_inout->out_key_cols[k].row_count = 0ULL; result_inout->out_key_cols[k].has_nulls = 0u; }
        for (uint32_t a = 0u; a < sink.num_aggs; ++a) { result_inout->out_agg_cols[a].row_count = 0ULL; result_inout->out_agg_cols[a].has_nulls = 0u; }
        *out_handled = true; return TENZZA_AGG_OK;
    };
    if (rows == 0ULL) return set_empty_grouped(0ULL);
    const size_t meta_bytes = kcols_bytes + probe_bytes + spred_bytes + AlignUp(const_bytes) + AlignUp(sizeof(StageAggSoaDev)) +
                              AlignUp(sizeof(detail::FusedBFinalPlan)) + kAlign * 4u;
    StageScratchCtx sc;
    if (!sc.Acquire(meta_bytes, std::max<size_t>(4096u, meta_bytes), c.caller_stream, device_id)) return TENZZA_AGG_OK;
    hipStream_t stream = sc.stream;
    BumpAlloc mba(sc.d_base, sc.d_cap); uint8_t *h_stage = sc.h_stage; size_t h_off = 0u;
    if (c.h_sstr_desc && sink.key_is_short_str128[0] != 0u) {
        StageVarcharFlatDescDev *d_sstr_desc = nullptr;
        if (!StageArrayIntoBump(c.h_sstr_desc, 1u, mba, h_stage, h_off, stream, d_sstr_desc)) return TENZZA_AGG_OK;
        for (std::size_t lid = 0u; lid < c.ir.col_loads.Size(); ++lid)
            if (c.ir.col_loads.entries[lid].source_kind == StageSourceKind::VARCHAR_SHORT_STR128) c.h_kcols.flat[lid].data = d_sstr_desc;
    }
    StageKernelCols *d_kcols = nullptr; StageDeviceHashTableView *d_probes = nullptr; StageInlineStrPredDev *d_spreds = nullptr;
    if (!StageKernelColsIntoBump(c.h_kcols, mba, h_stage, h_off, stream, d_kcols) ||
        !StageArrayIntoBump(c.h_probes, num_probes, mba, h_stage, h_off, stream, d_probes) ||
        !StageArrayIntoBump(c.h_inline_spreds, num_spreds, mba, h_stage, h_off, stream, d_spreds)) return TENZZA_AGG_OK;
    constexpr uint32_t kModeBFlagsCount = 32u;
    auto *d_consts = mba.Alloc<uint64_t>(std::max<size_t>(1u, c.bindings.words.size()));
    auto *d_soa_dev = mba.Alloc<StageAggSoaDev>(1u); auto *d_fplan = mba.Alloc<detail::FusedBFinalPlan>(1u);
    auto *d_flags = mba.Alloc<uint32_t>(kModeBFlagsCount);
    if (!d_consts || !d_soa_dev || !d_fplan || !d_flags) return TENZZA_AGG_OK;

    const size_t off_consts = h_off, off_soa = off_consts + AlignUp(const_bytes);
    const size_t off_fplan = off_soa + AlignUp(sizeof(StageAggSoaDev)), off_flags = off_fplan + AlignUp(sizeof(detail::FusedBFinalPlan));
    const size_t off_dcap = off_flags + AlignUp(kModeBFlagsCount * sizeof(uint32_t));
    if (!c.bindings.words.empty()) std::memcpy(h_stage + off_consts, c.bindings.words.data(), c.bindings.words.size() * sizeof(uint64_t));
    else std::memset(h_stage + off_consts, 0, sizeof(uint64_t));
    if (HipFail(hipMemcpyAsync(d_consts, h_stage + off_consts, const_bytes, hipMemcpyHostToDevice, stream))) return TENZZA_AGG_OK;

    const bool is_direct = (sink.agg_mode == StageAggMode::DIRECT_ARRAY), is_smem_hash = (sink.agg_mode == StageAggMode::SMEM_HASH);
    const uint8_t key_words = kp.key_words; const uint32_t extra_slots = is_direct ? 2u : static_cast<uint32_t>(kp.extra_slots);
    const uint64_t distinct_cap = any_distinct ? std::clamp<uint64_t>(NextPow2U64(std::max<uint64_t>(2048ULL, std::min<uint64_t>(rows, 524288ULL) * 2ULL)), 2048ULL, 1048576ULL) : 0ULL;
    const uint32_t raw_dyn_smem = module->MaxDynamicSharedMemoryBytes(), avail_dyn_smem = (raw_dyn_smem > 256u) ? (raw_dyn_smem - 256u) : 0u;
    uint64_t ht_cap = reuse_shared_ht ? c.shared_ht->ht_cap : 32768ULL;
    if (!reuse_shared_ht) {
        if (is_direct) ht_cap = std::max<uint64_t>(1ULL, c.direct_range);
        else {
            const uint64_t min_cap = (c.est_ndv >= 512ULL && rows >= 524288ULL) ? 131072ULL : (is_smem_hash ? 32768ULL : 65536ULL);
            ht_cap = c.est_ndv ? std::max<uint64_t>(min_cap, NextPow2U64(c.est_ndv * 4ULL)) : 65536ULL;
            if (any_checked_i128 && ht_cap < c.max_ht_cap) ht_cap = std::min<uint64_t>(c.max_ht_cap, ht_cap * 2ULL);
            if (ht_cap > c.max_ht_cap) ht_cap = c.max_ht_cap;
        }
    }

    StreamScopedDeviceBuf local_key_buf(device_id, stream), d_soa_buf(device_id, stream), local_occ_buf(device_id, stream);
    size_t local_key_bytes = 0u, d_soa_bytes = 0u, local_occ_bytes = 0u, peak_bytes = meta_bytes;
    StreamSyncGuard sync_guard;
    uint64_t *d_ht_k0 = nullptr, *d_ht_k1 = nullptr, *d_ht_k2 = nullptr; uint32_t *d_ht_rep = nullptr;
    StageAggSoaDev h_soa{}; uint32_t out_groups = reuse_shared_ht ? c.shared_ht->out_groups : 0u;
    for (int attempt = 0; attempt < ((reuse_shared_ht || is_direct || any_checked_i128) ? 1 : 2); ++attempt) {
        const uint64_t total_slots = ht_cap + static_cast<uint64_t>(extra_slots);
        const size_t key_bytes = (key_words == 1u) ? (AlignUp(static_cast<size_t>(ht_cap) * 8u) + AlignUp(static_cast<size_t>(total_slots) * 4u))
            : (key_words == 2u ? (3u * AlignUp(static_cast<size_t>(ht_cap) * 8u)) : (3u * AlignUp(static_cast<size_t>(ht_cap) * 8u) + AlignUp(static_cast<size_t>(ht_cap) * 4u)));
        const size_t soa_bytes = EstimateSoaBytes(sink, total_slots, distinct_cap);
        const size_t need_total = (reuse_shared_ht ? c.shared_ht->key_ht_bytes : key_bytes) + soa_bytes + kAlign * 2u;
        if (c.vram_budget_bytes && static_cast<uint64_t>(need_total) > c.vram_budget_bytes) return TENZZA_AGG_OK;
        if (reuse_shared_ht) { d_ht_k0 = c.shared_ht->d_ht_k0; d_ht_k1 = c.shared_ht->d_ht_k1; d_ht_k2 = c.shared_ht->d_ht_k2; d_ht_rep = c.shared_ht->d_ht_rep; }
        else {
            StreamScopedDeviceBuf &kbuf = c.shared_ht ? c.shared_ht->key_ht_buf : local_key_buf;
            size_t &kbuf_bytes = c.shared_ht ? c.shared_ht->key_ht_bytes : local_key_bytes;
            if (!AllocAlignedDeviceBuf(kbuf, kbuf_bytes, key_bytes + kAlign, device_id, stream, !c.shared_ht)) return TENZZA_AGG_OK;
            BumpAlloc kba(kbuf.As<uint8_t>(), kbuf_bytes);
            d_ht_k0 = kba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
            d_ht_k1 = (key_words >= 2u) ? kba.Alloc<uint64_t>(static_cast<size_t>(ht_cap)) : nullptr;
            d_ht_k2 = (key_words >= 2u) ? kba.Alloc<uint64_t>(static_cast<size_t>(ht_cap)) : nullptr;
            d_ht_rep = (key_words == 1u) ? kba.Alloc<uint32_t>(static_cast<size_t>(total_slots)) : (key_words == 3u ? kba.Alloc<uint32_t>(static_cast<size_t>(ht_cap)) : nullptr);
            if (!d_ht_k0 || (key_words >= 2u && (!d_ht_k1 || !d_ht_k2)) || (key_words != 2u && !d_ht_rep)) return TENZZA_AGG_OK;
        }
        if (!AllocAlignedDeviceBuf(d_soa_buf, d_soa_bytes, soa_bytes + kAlign, device_id, stream)) return TENZZA_AGG_OK;
        peak_bytes = std::max(peak_bytes, meta_bytes + need_total);
        BumpAlloc sba(d_soa_buf.As<uint8_t>(), d_soa_bytes); sc.sg.Arm(stream, device_id, true); sync_guard.Arm(stream, device_id, true);
        if (!AllocInitSoa(sink, total_slots, distinct_cap, h_stage + off_dcap, sba, stream, h_soa)) return TENZZA_AGG_OK;
        if (!reuse_shared_ht) {
            if (key_words == 1u && (HipFail(hipMemsetAsync(d_ht_k0, 0xFF, static_cast<size_t>(ht_cap) * 8u, stream)) || HipFail(hipMemsetAsync(d_ht_rep, 0xFF, static_cast<size_t>(total_slots) * 4u, stream)))) return TENZZA_AGG_OK;
            if (key_words == 2u && HipFail(hipMemsetAsync(d_ht_k0, 0xFF, static_cast<size_t>(ht_cap) * 8u, stream))) return TENZZA_AGG_OK;
            if (key_words == 3u && HipFail(hipMemsetAsync(d_ht_rep, 0xFF, static_cast<size_t>(ht_cap) * 4u, stream))) return TENZZA_AGG_OK;
        }
        std::memcpy(h_stage + off_soa, &h_soa, sizeof(StageAggSoaDev));
        if (HipFail(hipMemsetAsync(d_flags, 0, kModeBFlagsCount * sizeof(uint32_t), stream)) ||
            HipFail(hipMemcpyAsync(d_soa_dev, h_stage + off_soa, sizeof(StageAggSoaDev), hipMemcpyHostToDevice, stream))) return TENZZA_AGG_OK;

        const uint32_t grid = std::min<uint32_t>(hw_max_grid, GridFor(rows));
        const uint64_t *d_gfilt = c.d_global_filter; uint64_t num_rows_arg = rows, ht_cap_arg = ht_cap; uint32_t extra_arg = extra_slots;
        bool launched = false; void *kargs[18]{}; int nk = 0;
        kargs[nk++] = &d_kcols; kargs[nk++] = &d_consts; kargs[nk++] = &d_gfilt; kargs[nk++] = &num_rows_arg;
        if (is_direct) {
            const StageDirectSmemPlan dsp = PlanStageDirectSmem(sink, c.direct_range, extra_slots, avail_dyn_smem);
            uint64_t dmin_arg = c.direct_min_key, drng_arg = c.direct_range; uint32_t smem_reps_arg = dsp.replicas;
            kargs[nk++] = &d_ht_k0; kargs[nk++] = &d_ht_rep; kargs[nk++] = &d_soa_dev; kargs[nk++] = &ht_cap_arg; kargs[nk++] = &extra_arg;
            kargs[nk++] = &dmin_arg; kargs[nk++] = &drng_arg; kargs[nk++] = &d_flags; kargs[nk++] = &d_abort_flag; kargs[nk++] = &d_string_preds; kargs[nk++] = &smem_reps_arg;
            if (num_probes) kargs[nk++] = &d_probes;
            if (num_spreds) kargs[nk++] = &d_spreds;
            const bool optin_ok = (dsp.dyn_smem_bytes <= 49152u) || module->SetMaxDynamicSharedMemoryBytes(dsp.dyn_smem_bytes);
            if (optin_ok) launched = module->Launch(grid, kStageBlockThreads, stream, kargs, dsp.dyn_smem_bytes);
            if (!launched && smem_reps_arg) { smem_reps_arg = 0u; launched = module->Launch(grid, kStageBlockThreads, stream, kargs, 0u); }
        } else {
            kargs[nk++] = &d_ht_k0; kargs[nk++] = &d_ht_k1; kargs[nk++] = &d_ht_k2; kargs[nk++] = &d_ht_rep; kargs[nk++] = &d_soa_dev;
            kargs[nk++] = &ht_cap_arg; kargs[nk++] = &extra_arg; kargs[nk++] = &d_flags; kargs[nk++] = &d_abort_flag; kargs[nk++] = &d_string_preds;
            if (is_smem_hash) {
                const StageSmemHashPlan shp = PlanStageSmemHash(sink, kp, c.est_ndv, avail_dyn_smem);
                uint32_t smem_reps_arg = shp.replicas, smem_cap_arg = shp.smem_cap;
                kargs[nk++] = &smem_reps_arg; kargs[nk++] = &smem_cap_arg;
                if (num_probes) kargs[nk++] = &d_probes;
                if (num_spreds) kargs[nk++] = &d_spreds;
                const bool optin_ok = (shp.dyn_smem_bytes <= 49152u) || module->SetMaxDynamicSharedMemoryBytes(shp.dyn_smem_bytes);
                if (optin_ok) launched = module->Launch(grid, kStageBlockThreads, stream, kargs, shp.dyn_smem_bytes);
                if (!launched && smem_reps_arg) { smem_reps_arg = smem_cap_arg = 0u; launched = module->Launch(grid, kStageBlockThreads, stream, kargs, 0u); }
            } else {
                if (num_probes) kargs[nk++] = &d_probes;
                if (num_spreds) kargs[nk++] = &d_spreds;
                launched = module->Launch(grid, kStageBlockThreads, stream, kargs);
            }
        }
        if (!launched) return TENZZA_AGG_OK;
        if (!reuse_shared_ht) detail::LaunchFusedBCountOccupied(stream, GridFor(total_slots), d_ht_k0, d_ht_rep, ht_cap, extra_slots, key_words, &d_flags[2]);
        uint32_t h_f[3]{};
        if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(h_stage + off_flags, d_flags, sizeof(h_f), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_OK;
        sync_guard.Disarm(); sc.sg.Disarm(); std::memcpy(h_f, h_stage + off_flags, sizeof(h_f));
        if (tenzza::runtime::IsActiveThreadCancelled()) { *out_handled = true; return TENZZA_AGG_ERR_KERNEL_LAUNCH; }
        if (h_f[0]) { PropagateExternalOverflow(stream, c.d_ext_ovf); *out_handled = true; return TENZZA_AGG_ERR_OVERFLOW; }
        if (h_f[1]) { if (!reuse_shared_ht && !is_direct && !any_checked_i128 && h_f[1] == 1u && ht_cap < c.max_ht_cap) { ht_cap = c.max_ht_cap; continue; } return TENZZA_AGG_OK; }
        if (!reuse_shared_ht) out_groups = h_f[2];
        break;
    }
    if (out_groups == 0u) return set_empty_grouped(peak_bytes);
    if (static_cast<uint64_t>(out_groups) > result_inout->capacity_groups) {
        result_inout->out_num_groups = out_groups; result_inout->executed_variant = (is_direct && c.direct_range <= 32ULL) ? TENZZA_AGG_VARIANT_A1_SMEM_DIRECT : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        result_inout->spill_triggered = 0u; result_inout->partitions_processed = 0u;
        result_inout->peak_scratch_bytes = std::max<uint64_t>(result_inout->peak_scratch_bytes, peak_bytes);
        *out_handled = true; return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }
    StreamScopedDeviceBuf &occ_buf = c.shared_ht ? c.shared_ht->occ_buf : local_occ_buf;
    size_t &occ_bytes = c.shared_ht ? c.shared_ht->occ_bytes : local_occ_bytes;
    if (!reuse_shared_ht) { if (!AllocAlignedDeviceBuf(occ_buf, occ_bytes, static_cast<size_t>(out_groups) * 4u, device_id, stream, !c.shared_ht)) return TENZZA_AGG_OK; peak_bytes += occ_bytes; }
    StreamScopedDeviceBuf dict_codes_buf[kStageMaxKeys], sstr_keys_buf(device_id, stream);
    size_t dict_codes_bytes[kStageMaxKeys]{}, sstr_keys_bytes = 0u;
    if (emit_keys_and_rep && result_inout->out_key_cols) {
        for (uint32_t k = 0u; k < sink.num_keys; ++k) if (c.dict_key_out_varchar && c.dict_key_out_varchar[k]) {
            if (!AllocAlignedDeviceBuf(dict_codes_buf[k], dict_codes_bytes[k], static_cast<size_t>(out_groups) * 4u, device_id, stream)) return TENZZA_AGG_OK;
            peak_bytes += dict_codes_bytes[k];
        }
        if (c.short_str_key_out_varchar) { if (!AllocAlignedDeviceBuf(sstr_keys_buf, sstr_keys_bytes, static_cast<size_t>(out_groups) * 16u, device_id, stream)) return TENZZA_AGG_OK; peak_bytes += sstr_keys_bytes; }
    }
    detail::FusedBFinalPlan h_fplan{}; h_fplan.soa = h_soa; h_fplan.num_keys = sink.num_keys; h_fplan.num_aggs = sink.num_aggs;
    h_fplan.has_out_keys = (emit_keys_and_rep && result_inout->out_key_cols) ? 1u : 0u; h_fplan.key_words = key_words;
    if (h_fplan.has_out_keys) {
        for (uint32_t k = 0u; k < sink.num_keys; ++k) {
            const auto &fp = kp.fields[k]; const bool is_dv = (c.dict_key_out_varchar && c.dict_key_out_varchar[k]);
            h_fplan.keys[k] = {static_cast<uint8_t>(fp.dtype), fp.val_bits, fp.bit_offset, fp.has_null_bit, fp.null_bit_pos,
                               fp.has_bias, fp.is_dict_code, kp.single_direct, fp.requires_rep_gather, {0u, 0u, 0u}, fp.bias_u64,
                               c.key_src_rep_data ? c.key_src_rep_data[k] : nullptr,
                               is_dv ? dict_codes_buf[k].ptr : ((k == 0u && c.short_str_key_out_varchar) ? sstr_keys_buf.ptr : result_inout->out_key_cols[k].d_data),
                               result_inout->out_key_cols[k].d_valid_bits};
        }
    }
    FillFinalAggDescs(sink, result_inout, h_fplan.aggs);
    std::memcpy(h_stage + off_fplan, &h_fplan, sizeof(detail::FusedBFinalPlan)); sc.sg.Arm(stream, device_id, true); sync_guard.Arm(stream, device_id, true);
    if (HipFail(hipMemcpyAsync(d_fplan, h_stage + off_fplan, sizeof(detail::FusedBFinalPlan), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(&d_flags[3], 0, (kModeBFlagsCount - 3u) * sizeof(uint32_t), stream))) return TENZZA_AGG_OK;
    if (!reuse_shared_ht) detail::LaunchFusedBCompactSlots(stream, GridFor(ht_cap + extra_slots), d_ht_k0, d_ht_rep, ht_cap, extra_slots, key_words, occ_buf.As<uint32_t>(), &d_flags[3]);
    detail::LaunchFusedBFinalizeFromSlots(stream, GridFor(out_groups), d_fplan, occ_buf.As<uint32_t>(), d_ht_k0, d_ht_k1, d_ht_k2, d_ht_rep, ht_cap, out_groups,
                                          emit_keys_and_rep ? result_inout->d_rep_row_ids_out : nullptr, &d_flags[4], &d_flags[12], &d_flags[0]);
    uint32_t h_fin[kModeBFlagsCount]{};
    if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(h_stage + off_flags, d_flags, sizeof(h_fin), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_OK;
    sync_guard.Disarm(); sc.sg.Disarm(); std::memcpy(h_fin, h_stage + off_flags, sizeof(h_fin));
    if (h_fin[0]) { PropagateExternalOverflow(stream, c.d_ext_ovf); *out_handled = true; return TENZZA_AGG_ERR_OVERFLOW; }
    if (h_fplan.has_out_keys) {
        for (uint32_t k = 0u; k < sink.num_keys; ++k) {
            if (c.dict_key_out_varchar && c.dict_key_out_varchar[k]) {
                const TenzzaAggStatus rc = MaterializeDictKeyVarchar(stream, h_stage, dict_codes_buf[k].As<uint32_t>(), out_groups, c.dict_key_meta[k], result_inout->out_key_cols[k], device_id, c.vram_budget_bytes, peak_bytes);
                if (rc != TENZZA_AGG_OK) { if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) { result_inout->out_num_groups = out_groups; *out_handled = true; return rc; } return TENZZA_AGG_OK; }
            } else if (k == 0u && c.short_str_key_out_varchar) {
                const TenzzaAggStatus rc = MaterializeShortStr128Varchar(stream, h_stage, sstr_keys_buf.As<uint64_t>(), out_groups, result_inout->out_key_cols[k], device_id, c.vram_budget_bytes, peak_bytes);
                if (rc != TENZZA_AGG_OK) { if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) { result_inout->out_num_groups = out_groups; *out_handled = true; return rc; } return TENZZA_AGG_OK; }
            } else { result_inout->out_key_cols[k].row_count = out_groups; result_inout->out_key_cols[k].has_nulls = (h_fin[4u + k] != 0u) ? 1u : 0u; }
        }
    }
    if (c.shared_ht && !reuse_shared_ht) {
        c.shared_ht->initialized = true; c.shared_ht->agg_mode = sink.agg_mode; c.shared_ht->key_words = key_words; c.shared_ht->extra_slots = extra_slots;
        c.shared_ht->ht_cap = ht_cap; c.shared_ht->direct_min_key = c.direct_min_key; c.shared_ht->direct_range = c.direct_range;
        c.shared_ht->out_groups = out_groups; c.shared_ht->d_ht_k0 = d_ht_k0; c.shared_ht->d_ht_k1 = d_ht_k1; c.shared_ht->d_ht_k2 = d_ht_k2; c.shared_ht->d_ht_rep = d_ht_rep;
    }
    result_inout->out_num_groups = out_groups; result_inout->executed_variant = (is_direct && c.direct_range <= 32ULL) ? TENZZA_AGG_VARIANT_A1_SMEM_DIRECT : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    result_inout->spill_triggered = 0u; result_inout->partitions_processed = 0u;
    result_inout->peak_scratch_bytes = std::max<uint64_t>(result_inout->peak_scratch_bytes, peak_bytes);
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) { result_inout->out_agg_cols[a].row_count = out_groups; result_inout->out_agg_cols[a].has_nulls = (h_fin[12u + a] != 0u) ? 1u : 0u; }
    *out_handled = true; return TENZZA_AGG_OK;
}

TenzzaExprStatus RunCompiledStageFilterBitmask(const StageLiteralBindings &bindings, const StageKernelColsHost &h_kcols,
                                               const std::shared_ptr<CompiledJitModule> &module, uint64_t row_count,
                                               const uint64_t *in_filter_bits_or_null, uint64_t *dst_bits, int32_t device_id,
                                               uint64_t *out_popcount_or_null, void *caller_stream_or_null,
                                               const uint8_t *d_string_preds_or_null, const StageInlineStrPredDev *h_spreds,
                                               uint32_t num_spreds, bool *out_handled) {
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const size_t kcols_bytes = StageKernelColsStageBytes(h_kcols), const_bytes = std::max<size_t>(1u, bindings.words.size()) * 8u;
    const size_t stage_bytes = kcols_bytes + (num_spreds ? AlignUp(num_spreds * sizeof(StageInlineStrPredDev)) : 0u) + AlignUp(const_bytes) + kAlign;
    StageScratchCtx sc;
    if (!sc.Acquire(stage_bytes, std::max<size_t>(4096u, stage_bytes + kAlign), static_cast<hipStream_t>(caller_stream_or_null), device_id)) return TENZZA_EXPR_OK;
    hipStream_t stream = sc.stream; BumpAlloc ba(sc.d_base, sc.d_cap); uint8_t *h_stage = sc.h_stage; size_t h_off = 0u;
    StageKernelCols *d_kcols = nullptr; StageInlineStrPredDev *d_spreds = nullptr;
    if (!StageKernelColsIntoBump(h_kcols, ba, h_stage, h_off, stream, d_kcols) ||
        !StageArrayIntoBump(h_spreds, num_spreds, ba, h_stage, h_off, stream, d_spreds)) return TENZZA_EXPR_OK;
    auto *d_consts = ba.Alloc<uint64_t>(std::max<size_t>(1u, bindings.words.size())); auto *d_status = ba.Alloc<StageFilterStatusDev>(1u);
    if (!d_consts || !d_status) return TENZZA_EXPR_OK;
    const size_t off_consts = h_off, off_status = off_consts + AlignUp(const_bytes);
    if (!bindings.words.empty()) std::memcpy(h_stage + off_consts, bindings.words.data(), bindings.words.size() * 8u); else std::memset(h_stage + off_consts, 0, 8u);
    if (HipFail(hipMemcpyAsync(d_consts, h_stage + off_consts, const_bytes, hipMemcpyHostToDevice, stream)) || HipFail(hipMemsetAsync(d_status, 0, sizeof(StageFilterStatusDev), stream))) return TENZZA_EXPR_OK;
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>(HardwareGridCap(prof), std::max<uint64_t>(1ULL, (row_count + 1023ULL) / 1024ULL)));
    const uint64_t *d_in_filt = in_filter_bits_or_null; uint64_t num_rows_arg = row_count, *d_dst_arg = dst_bits, *d_pop_ptr = &d_status->popcount;
    uint32_t *d_flags_ptr = d_status->flags; const uint32_t *d_abort_flag = const_cast<const uint32_t *>(tenzza::runtime::GetActiveThreadCancelFlag());
    const uint8_t *d_string_preds = d_string_preds_or_null;
    void *kargs[] = {&d_kcols, &d_consts, &d_in_filt, &num_rows_arg, &d_dst_arg, &d_pop_ptr, &d_flags_ptr, &d_abort_flag, &d_string_preds, &d_spreds};
    if (!module->Launch(grid, kStageBlockThreads, stream, kargs)) return TENZZA_EXPR_OK;
    StageFilterStatusDev h_status{};
    if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(h_stage + off_status, d_status, sizeof(StageFilterStatusDev), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_OK;
    sc.sg.Disarm(); std::memcpy(&h_status, h_stage + off_status, sizeof(StageFilterStatusDev));
    if (h_status.flags[1]) return TENZZA_EXPR_OK;
    if (tenzza::runtime::IsActiveThreadCancelled()) { *out_handled = true; return TENZZA_EXPR_ERR_KERNEL_LAUNCH; }
    if (h_status.flags[0]) { *out_handled = true; return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE; }
    if (out_popcount_or_null) *out_popcount_or_null = h_status.popcount;
    *out_handled = true; return TENZZA_EXPR_OK;
}

// Executes one single-kernel StageIR aggregation batch (<=16 ungrouped or <=8 grouped aggs),
// with optional 1..6 chained ProbeBrick HT probes (probe_desc_or_null).
TenzzaAggStatus RunSingleBatchStageAgg(const StageAggPlanDesc &ap,
                                       TenzzaAggResultDesc *result_inout,
                                       int32_t device_id,
                                       SharedGroupedHtState *shared_ht_or_null,
                                       bool emit_keys_and_rep,
                                       bool *out_handled,
                                       const StageProbeAggPlanDesc *probe_desc_or_null = nullptr) {
    *out_handled = false;
    const uint32_t num_probes = probe_desc_or_null ? probe_desc_or_null->num_probes : 0u;
    if (probe_desc_or_null && (!probe_desc_or_null->tables || !probe_desc_or_null->probes ||
                               num_probes == 0u || num_probes > kStageMaxProbes)) {
        return TENZZA_AGG_OK;
    }
    const TenzzaTableDesc *input_table = probe_desc_or_null ? &probe_desc_or_null->tables[0] : ap.input_table;
    const TenzzaAggPlanDesc *plan = probe_desc_or_null ? probe_desc_or_null->agg_plan : ap.plan;
    const TenzzaAggFusedExprInput *fe = probe_desc_or_null ? probe_desc_or_null->fused_expr_or_null : ap.fused_expr_or_null;

    if (!input_table || !plan || !result_inout || !plan->aggs || !result_inout->out_agg_cols) return TENZZA_AGG_OK;
    if ((fe && fe->flags != 0u) || plan->has_limit != 0u || plan->num_keys > kStageMaxKeys || plan->num_aggs == 0u) {
        return TENZZA_AGG_OK;
    }
    if (plan->num_keys == 0u) {
        if (plan->num_aggs > kStageMaxAggs || result_inout->capacity_groups < 1ULL ||
            (plan->variant_hint != TENZZA_AGG_VARIANT_AUTO && plan->variant_hint != TENZZA_AGG_VARIANT_A0_TREE_RLE)) {
            return TENZZA_AGG_OK;
        }
    } else {
        if (plan->num_aggs > kStageMaxGroupedAggs || !plan->keys ||
            plan->variant_hint != TENZZA_AGG_VARIANT_AUTO ||
            (emit_keys_and_rep && result_inout->d_rep_row_ids_out && !result_inout->out_key_cols)) {
            return TENZZA_AGG_OK;
        }
    }

    const uint64_t rows = input_table->row_count;
    const bool ignore_min = probe_desc_or_null && probe_desc_or_null->ignore_min_rows;
    if ((!ignore_min && rows < StageMinRowsThreshold()) || rows >= static_cast<uint64_t>(kStageClaimingRow) ||
        (input_table->num_cols > 0u && !input_table->cols)) {
        return TENZZA_AGG_OK;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) { *out_handled = true; return TENZZA_AGG_ERR_KERNEL_LAUNCH; }

    const TenzzaExprProgramDesc *fprog = fe ? fe->filter_prog_or_null : nullptr;
    const TenzzaColumnView *fcols = (fe && fe->filter_cols_or_null) ? fe->filter_cols_or_null : input_table->cols;
    const uint32_t fnum_cols = (fe && fe->filter_cols_or_null) ? fe->num_filter_cols : input_table->num_cols;
    if (fprog && (fprog->collation_is_non_binary != 0u || fprog->output_dtype != TENZZA_DTYPE_BOOL)) return TENZZA_AGG_OK;

    const TenzzaExprProgramDesc *kprogs[kStageMaxKeys]{};
    const TenzzaColumnView *kcols_v[kStageMaxKeys]{};
    uint32_t knum_cols[kStageMaxKeys]{};
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].collation_is_non_binary != 0u) return TENZZA_AGG_OK;
        if (fe && fe->key_progs_or_null && fe->key_progs_or_null[k]) {
            kprogs[k] = fe->key_progs_or_null[k];
            const bool cust = fe->key_prog_cols_or_null && fe->key_prog_cols_or_null[k];
            kcols_v[k] = cust ? fe->key_prog_cols_or_null[k] : input_table->cols;
            knum_cols[k] = (cust && fe->key_prog_num_cols_or_null) ? fe->key_prog_num_cols_or_null[k] : input_table->num_cols;
        } else if (plan->keys[k].is_expr != 0u) {
            kprogs[k] = plan->keys[k].expr_program_or_null;
            kcols_v[k] = input_table->cols; knum_cols[k] = input_table->num_cols;
        }
        if (kprogs[k] && kprogs[k]->collation_is_non_binary != 0u) return TENZZA_AGG_OK;
    }

    const TenzzaExprProgramDesc *aprogs[kStageMaxAggs]{};
    const TenzzaColumnView *acols_v[kStageMaxAggs]{};
    uint32_t anum_cols[kStageMaxAggs]{};
    bool any_checked_i128 = false, any_distinct = false;
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        if (as.collation_is_non_binary != 0u || as.val_transform != TENZZA_AGG_VAL_IDENTITY) return TENZZA_AGG_OK;
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR && as.agg_op != TENZZA_AGG_OP_COUNT &&
            as.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT &&
            as.agg_op != TENZZA_AGG_OP_SUM_I128 && as.agg_op != TENZZA_AGG_OP_SUM_F64 &&
            as.agg_op != TENZZA_AGG_OP_AVG && as.agg_op != TENZZA_AGG_OP_MIN &&
            as.agg_op != TENZZA_AGG_OP_MAX && as.agg_op != TENZZA_AGG_OP_SUM_CHECKED_I128 &&
            as.agg_op != TENZZA_AGG_OP_AVG_CHECKED_I128) {
            return TENZZA_AGG_OK;
        }
        if (as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) any_distinct = true;
        if (as.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 || as.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            any_checked_i128 = true;
        }
        if (as.has_filter_mask != 0u && !as.d_filter_bitmask_or_null && rows > 0ULL) return TENZZA_AGG_OK;
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (fe && fe->agg_progs_or_null && fe->agg_progs_or_null[a]) {
                aprogs[a] = fe->agg_progs_or_null[a];
                const bool cust = fe->agg_prog_cols_or_null && fe->agg_prog_cols_or_null[a];
                acols_v[a] = cust ? fe->agg_prog_cols_or_null[a] : input_table->cols;
                anum_cols[a] = (cust && fe->agg_prog_num_cols_or_null) ? fe->agg_prog_num_cols_or_null[a] : input_table->num_cols;
            } else if (as.has_expr_input != 0u) {
                aprogs[a] = as.expr_input_or_null;
                acols_v[a] = input_table->cols; anum_cols[a] = input_table->num_cols;
            }
            if (aprogs[a] && aprogs[a]->collation_is_non_binary != 0u) return TENZZA_AGG_OK;
        }
    }

    StageGpuColTable col_tbl{};
    col_tbl.row_count = rows;
    col_tbl.device_id = device_id;

    uint32_t tbl_col_base[kStageMaxProbes + 2u]{};
    tbl_col_base[0] = 0u;
    for (uint32_t t = 0u; t <= num_probes; ++t) {
        const TenzzaTableDesc &td = probe_desc_or_null ? probe_desc_or_null->tables[t] : *input_table;
        if ((td.num_cols > 0u && !td.cols) || td.num_cols > UINT32_MAX - tbl_col_base[t] - kStageMaxProbes) return TENZZA_AGG_OK;
        tbl_col_base[t + 1u] = tbl_col_base[t] + td.num_cols;
    }
    const uint32_t total_comb_cols = tbl_col_base[num_probes + 1u];

    StageProbeBuildInput pbuild{};
    StageAggBuildInput &bspec = pbuild.agg;
    bspec.kind = (plan->num_keys == 0u) ? StageKind::AGG_UNGROUPED : StageKind::AGG_GROUPED;
    bspec.agg_mode = StageAggMode::UNGROUPED_A0;
    bspec.has_global_filter_bitmask = (plan->d_global_filter_bitmask_or_null != nullptr);
    bspec.num_keys = plan->num_keys;
    bspec.num_aggs = plan->num_aggs;

    auto lookup_comb = [&](uint32_t ci, uint8_t &tid, uint32_t &lci, bool &is_mk, uint32_t &mpi) -> bool {
        is_mk = false; mpi = UINT32_MAX;
        if (probe_desc_or_null && ci >= total_comb_cols) {
            const uint32_t pi = ci - total_comb_cols;
            if (pi < num_probes && probe_desc_or_null->probes[pi].kind == StageProbeKind::MARK) { is_mk = true; mpi = pi; tid = 0u; lci = 0u; return true; }
            return false;
        }
        for (uint32_t t = 0u; t <= num_probes; ++t) if (ci < tbl_col_base[t + 1u]) { tid = static_cast<uint8_t>(t); lci = ci - tbl_col_base[t]; return true; }
        return false;
    };
    auto resolve_comb_col = [&](uint32_t ci, int32_t want_dt, bool allow_dict, uint32_t &ridx_out, detail::FusedDictKeyMeta *dm) -> bool {
        uint8_t tid = 0u; uint32_t lci = 0u, mpi = UINT32_MAX; bool is_mk = false;
        if (!lookup_comb(ci, tid, lci, is_mk, mpi)) return false;
        if (is_mk) {
            if (want_dt >= 0 && want_dt != TENZZA_DTYPE_BOOL) return false;
            if (pbuild.mark_col_resolved_idx[mpi] != UINT32_MAX) { ridx_out = pbuild.mark_col_resolved_idx[mpi]; return true; }
            StageResolvedInput mri{}; mri.col.dtype = TENZZA_DTYPE_BOOL; mri.col.has_nulls = 1u; mri.dedup_a = 0x4D41524BULL; mri.dedup_b = mpi;
            if (!col_tbl.RegisterResolved(mri, StageFlatColArg{}, StageCompColArg{}, ridx_out)) return false;
            pbuild.mark_col_resolved_idx[mpi] = ridx_out; return true;
        }
        const TenzzaTableDesc &td = probe_desc_or_null ? probe_desc_or_null->tables[tid] : *input_table;
        const TenzzaColumnView &cv = td.cols[lci];
        const uint64_t sr = col_tbl.row_count; const uint8_t st = col_tbl.active_source_table_id;
        col_tbl.row_count = td.row_count; col_tbl.active_source_table_id = tid;
        detail::FusedDictKeyMeta tmp_dm{};
        const bool ok = (allow_dict && (cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT))
                            ? ResolveDictVarcharCol(col_tbl, cv, ridx_out, dm ? *dm : tmp_dm)
                            : col_tbl.ResolveScalarView(cv, (want_dt >= 0) ? want_dt : cv.dtype, ridx_out);
        col_tbl.row_count = sr; col_tbl.active_source_table_id = st;
        return ok;
    };
    auto resolve_prog = [&](const TenzzaExprProgramDesc &prog, const TenzzaColumnView *views, uint32_t nv, std::vector<uint32_t> &cmap) -> bool {
        if (prog.num_instructions == 0u || prog.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
            prog.collation_is_non_binary != 0u) return false;
        if (!probe_desc_or_null) return col_tbl.ResolveProgramInputs(prog, views, nv, cmap);
        uint32_t max_ci = 0u;
        for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc)
            if (prog.instructions[pc].opcode == TENZZA_EOP_COLUMN && prog.instructions[pc].src0_reg >= max_ci) max_ci = static_cast<uint32_t>(prog.instructions[pc].src0_reg) + 1u;
        cmap.assign(max_ci, UINT32_MAX);
        for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
            const auto &ins = prog.instructions[pc];
            if (ins.opcode != TENZZA_EOP_COLUMN || cmap[ins.src0_reg] != UINT32_MAX) continue;
            uint32_t ridx = 0u;
            if (!resolve_comb_col(ins.src0_reg, static_cast<int32_t>(ins.result_type), ins.result_type == TENZZA_DTYPE_U32, ridx, nullptr)) return false;
            cmap[ins.src0_reg] = ridx;
        }
        return true;
    };
    StageDeviceHashTableView h_probes[kStageMaxProbes]{};
    if (probe_desc_or_null) {
        pbuild.probes.resize(num_probes);
        for (uint32_t pi = 0u; pi < num_probes; ++pi) {
            const auto &pin = probe_desc_or_null->probes[pi]; auto &po = pbuild.probes[pi];
            if (pin.ht.dir_bkt > 2u || pin.max_chain_inline > 64u || pin.ht.max_chain_inline > 64u) return TENZZA_AGG_OK;
            po.kind = pin.kind; po.build_table_id = static_cast<uint8_t>(pi + 1u);
            po.is_build_key_unique = pin.is_build_key_unique; po.is_dict_preprobe = pin.is_dict_preprobe;
            po.max_chain_inline = pin.max_chain_inline ? pin.max_chain_inline : static_cast<uint8_t>(pin.ht.max_chain_inline);
            po.null_aware_anti = pin.null_aware_anti;
            h_probes[pi] = pin.ht;
            if (pin.max_chain_inline > 0u) h_probes[pi].max_chain_inline = pin.max_chain_inline;
            if (pin.probe_key_expr_or_null) {
                if (!resolve_prog(*pin.probe_key_expr_or_null, nullptr, 0u, po.key_col_map)) return TENZZA_AGG_OK;
                po.key_prog = pin.probe_key_expr_or_null; po.key_dtype = static_cast<int32_t>(pin.probe_key_expr_or_null->output_dtype);
            } else {
                if (pin.probe_key_table_id > pi || pin.probe_key_col_idx >= probe_desc_or_null->tables[pin.probe_key_table_id].num_cols) return TENZZA_AGG_OK;
                const uint32_t comb_k = tbl_col_base[pin.probe_key_table_id] + pin.probe_key_col_idx;
                if (!resolve_comb_col(comb_k, pin.is_dict_preprobe ? TENZZA_DTYPE_U32 : -1, pin.is_dict_preprobe != 0u, po.key_resolved_idx, nullptr))
                    return TENZZA_AGG_OK;
                po.key_dtype = pin.is_dict_preprobe ? TENZZA_DTYPE_U32 : col_tbl.host_inputs[po.key_resolved_idx].col.dtype;
            }
            const uint8_t eff_sgn = IsSignedIntDType(po.key_dtype) ? 1u : 0u;
            if (pin.ht.dir_bkt == 1u && pin.is_signed_key != eff_sgn) return TENZZA_AGG_OK;
            po.is_signed_key = eff_sgn; h_probes[pi].key_is_signed = eff_sgn;
            if (pin.is_dict_preprobe != 0u) {
                if (pin.ht.dir_bkt != 0u || pin.ht.d_dup_key != nullptr || (pin.ht.build_rows > 0ULL && !pin.ht.d_dict_remap)) return TENZZA_AGG_OK;
            } else if (pin.ht.build_rows > 0ULL) {
                if (!pin.ht.d_slots) return TENZZA_AGG_OK;
                if (pin.ht.dir_bkt == 0u || pin.ht.dir_bkt == 2u) {
                    const uint8_t kw = tenzza::expr::FixedDTypeByteWidth(static_cast<uint8_t>(po.key_dtype));
                    const bool inl_ok = (pin.ht.inline_key_mode == 2u) || (pin.ht.inline_key_mode == 1u && kw > 0u && kw <= 4u);
                    if (pin.ht.ht_mask == ~0ULL || ((pin.ht.ht_mask + 1ULL) & pin.ht.ht_mask) != 0ULL || !inl_ok ||
                        (pin.ht.dir_bkt == 2u && !pin.ht.d_dup_key)) return TENZZA_AGG_OK;
                }
            }
            if (pin.residual_expr_or_null) {
                if (!resolve_prog(*pin.residual_expr_or_null, nullptr, 0u, po.residual_col_map)) return TENZZA_AGG_OK;
                po.residual_prog = pin.residual_expr_or_null;
            }
        }
    }

    StageKernelColsHost h_kcols{};
    h_kcols.agg_filter.assign(plan->num_aggs, nullptr);

    if (ap.d_sip_bloom_words_or_null && ap.sip_bloom_num_blocks > 0ULL) {
        if (ap.sip_key_col_idx >= input_table->num_cols) return TENZZA_AGG_OK;
        const TenzzaColumnView &sv = input_table->cols[ap.sip_key_col_idx];
        uint32_t sip_ridx = 0u;
        if (!IsScalarColDType(sv.dtype) || !col_tbl.ResolveScalarView(sv, sv.dtype, sip_ridx)) return TENZZA_AGG_OK;
        bspec.has_sip_bloom = true;
        bspec.sip_resolved_idx = sip_ridx;
        bspec.sip_has_zonemap = (ap.sip_has_zonemap != 0u && IsSignedIntDType(sv.dtype));
        h_kcols.d_sip_bloom_words = ap.d_sip_bloom_words_or_null;
        h_kcols.sip_bloom_num_blocks = ap.sip_bloom_num_blocks;
        h_kcols.sip_has_zonemap = bspec.sip_has_zonemap ? 1u : 0u;
        h_kcols.sip_min_i64 = ap.sip_min_i64;
        h_kcols.sip_max_i64 = ap.sip_max_i64;
    }

    if (fprog) {
        if (!resolve_prog(*fprog, fcols, fnum_cols, bspec.filter_col_map)) return TENZZA_AGG_OK;
        bspec.filter_prog = fprog;
    }

    uint64_t key_static_ndv[kStageMaxKeys]{};
    detail::FusedDictKeyMeta dict_key_meta[kStageMaxKeys]{};
    bool dict_key_out_varchar[kStageMaxKeys]{};
    bool short_str_key_out_varchar = false;
    StageVarcharFlatDescDev h_sstr_desc{};
    const void *key_src_rep_data[kStageMaxKeys]{};
    bool all_plain_keys = true;

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (kprogs[k]) {
            all_plain_keys = false;
            const int32_t kdt = static_cast<int32_t>(kprogs[k]->output_dtype);
            if ((!IsFixed64ColDType(kdt) && !(plan->num_keys == 1u && kdt == TENZZA_DTYPE_I128)) ||
                kdt == TENZZA_DTYPE_F32 || kdt == TENZZA_DTYPE_F64 ||
                !resolve_prog(*kprogs[k], kcols_v[k], knum_cols[k], bspec.key_col_maps[k])) return TENZZA_AGG_OK;
            bspec.key_progs[k] = kprogs[k]; bspec.key_dtypes[k] = kdt;
            key_static_ndv[k] = (kdt == TENZZA_DTYPE_BOOL) ? 2ULL : ((kdt == TENZZA_DTYPE_I8 || kdt == TENZZA_DTYPE_U8) ? 256ULL : 0ULL);
        } else {
            uint8_t ktid = 0u; uint32_t klci = 0u, kmpi = UINT32_MAX; bool kis_mk = false;
            if (!lookup_comb(plan->keys[k].col_idx, ktid, klci, kis_mk, kmpi)) return TENZZA_AGG_OK;
            if (ktid != 0u || kis_mk) all_plain_keys = false;
            uint32_t ridx = 0u;
            if (kis_mk) {
                if (!resolve_comb_col(plan->keys[k].col_idx, TENZZA_DTYPE_BOOL, false, ridx, nullptr)) return TENZZA_AGG_OK;
                bspec.key_resolved_idx[k] = ridx; bspec.key_dtypes[k] = TENZZA_DTYPE_BOOL; key_static_ndv[k] = 2ULL;
            } else {
                const TenzzaColumnView &cv = (probe_desc_or_null ? probe_desc_or_null->tables[ktid] : *input_table).cols[klci];
                if (cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
                    if (!resolve_comb_col(plan->keys[k].col_idx, TENZZA_DTYPE_U32, true, ridx, &dict_key_meta[k])) return TENZZA_AGG_OK;
                    bspec.key_resolved_idx[k] = ridx; bspec.key_dtypes[k] = TENZZA_DTYPE_U32; bspec.key_is_dict_u32[k] = 1u;
                    const auto &ri = col_tbl.host_inputs[ridx];
                    if (ri.is_dict_card && static_cast<uint64_t>(ri.dict_max_code) + 2ULL <= 1048576ULL) key_static_ndv[k] = static_cast<uint64_t>(ri.dict_max_code) + 2ULL;
                } else if (ktid == 0u && plan->num_keys == 1u && cv.storage_kind == TENZZA_STORAGE_FLAT && cv.dtype == TENZZA_DTYPE_VARCHAR) {
                    if (!ResolveShortStr128VarcharCol(col_tbl, cv, ridx, h_sstr_desc)) return TENZZA_AGG_OK;
                    bspec.key_resolved_idx[k] = ridx; bspec.key_dtypes[k] = TENZZA_DTYPE_VARCHAR; bspec.key_is_short_str128[k] = 1u; all_plain_keys = false;
                } else {
                    if ((!IsFixed64ColDType(cv.dtype) && !(plan->num_keys == 1u && cv.dtype == TENZZA_DTYPE_I128)) ||
                        ((cv.dtype == TENZZA_DTYPE_F32 || cv.dtype == TENZZA_DTYPE_F64) && ktid != 0u) ||
                        !resolve_comb_col(plan->keys[k].col_idx, cv.dtype, false, ridx, nullptr)) return TENZZA_AGG_OK;
                    bspec.key_resolved_idx[k] = ridx; bspec.key_dtypes[k] = cv.dtype;
                    if (cv.dtype == TENZZA_DTYPE_F32 || cv.dtype == TENZZA_DTYPE_F64) {
                        if (col_tbl.host_inputs[ridx].col.source_kind != StageSourceKind::FLAT) return TENZZA_AGG_OK;
                        key_src_rep_data[k] = col_tbl.flat_args[ridx].data;
                    }
                    const auto &ri = col_tbl.host_inputs[ridx];
                    if (ri.has_bounds && ri.max_val >= ri.min_val) {
                        const uint64_t sp = static_cast<uint64_t>(ri.max_val) - static_cast<uint64_t>(ri.min_val) + 1ULL;
                        if (sp <= 1048576ULL) key_static_ndv[k] = sp;
                    } else if (cv.dtype == TENZZA_DTYPE_BOOL) key_static_ndv[k] = 2ULL;
                    else if (cv.dtype == TENZZA_DTYPE_I8 || cv.dtype == TENZZA_DTYPE_U8) key_static_ndv[k] = 256ULL;
                }
            }
        }
        if (emit_keys_and_rep && result_inout->out_key_cols) {
            const TenzzaColumnView &okv = result_inout->out_key_cols[k];
            if (okv.storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_AGG_OK;
            if (bspec.key_is_dict_u32[k]) {
                if (okv.dtype == TENZZA_DTYPE_VARCHAR) { if (result_inout->capacity_groups > 0ULL && !okv.d_offs) return TENZZA_AGG_OK; dict_key_out_varchar[k] = true; }
                else if (okv.dtype != TENZZA_DTYPE_U32 || (result_inout->capacity_groups > 0ULL && !okv.d_data)) return TENZZA_AGG_OK;
            } else if (bspec.key_is_short_str128[k]) {
                if (okv.dtype != TENZZA_DTYPE_VARCHAR || (result_inout->capacity_groups > 0ULL && !okv.d_offs)) return TENZZA_AGG_OK;
                short_str_key_out_varchar = true;
            } else if (okv.dtype != bspec.key_dtypes[k] || (result_inout->capacity_groups > 0ULL && !okv.d_data)) return TENZZA_AGG_OK;
        }
    }

    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        bspec.agg_ops[a] = as.agg_op; bspec.agg_out_dtypes[a] = result_inout->out_agg_cols[a].dtype;
        bspec.agg_checked_i128[a] = (as.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 || as.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) ? 1u : 0u;
        if (as.has_filter_mask && as.d_filter_bitmask_or_null) { bspec.agg_has_filter[a] = 1u; h_kcols.agg_filter[a] = as.d_filter_bitmask_or_null; }
        int32_t in_dt = TENZZA_DTYPE_I64;
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (aprogs[a]) {
                if (!resolve_prog(*aprogs[a], acols_v[a], anum_cols[a], bspec.agg_col_maps[a])) return TENZZA_AGG_OK;
                bspec.agg_progs[a] = aprogs[a]; in_dt = static_cast<int32_t>(aprogs[a]->output_dtype);
            } else {
                uint8_t atid = 0u; uint32_t alci = 0u, ampi = UINT32_MAX, ridx = 0u; bool ais_mk = false;
                if (!lookup_comb(as.value_col_idx, atid, alci, ais_mk, ampi)) return TENZZA_AGG_OK;
                if (ais_mk) {
                    if (!resolve_comb_col(as.value_col_idx, TENZZA_DTYPE_BOOL, false, ridx, nullptr)) return TENZZA_AGG_OK;
                    in_dt = TENZZA_DTYPE_BOOL;
                } else {
                    const TenzzaColumnView &cv = (probe_desc_or_null ? probe_desc_or_null->tables[atid] : *input_table).cols[alci];
                    const bool dict_ok = (as.agg_op == TENZZA_AGG_OP_COUNT || as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) &&
                                         (cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT);
                    if (dict_ok) {
                        if (!resolve_comb_col(as.value_col_idx, TENZZA_DTYPE_U32, true, ridx, nullptr)) return TENZZA_AGG_OK;
                        in_dt = TENZZA_DTYPE_U32;
                    } else if (!IsScalarColDType(cv.dtype) || (as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT && cv.dtype == TENZZA_DTYPE_I128) ||
                               !resolve_comb_col(as.value_col_idx, cv.dtype, false, ridx, nullptr)) return TENZZA_AGG_OK;
                    else in_dt = cv.dtype;
                }
                bspec.agg_resolved_idx[a] = ridx;
            }
            if ((as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT && in_dt == TENZZA_DTYPE_I128) ||
                (bspec.agg_checked_i128[a] && in_dt != TENZZA_DTYPE_I128)) return TENZZA_AGG_OK;
            bspec.agg_val_dtypes[a] = in_dt;
        }
        const TenzzaColumnView &oav = result_inout->out_agg_cols[a];
        if (oav.storage_kind != TENZZA_STORAGE_FLAT || !ValidateAggOutputDType(as.agg_op, in_dt, oav.dtype) ||
            (result_inout->capacity_groups > 0ULL && !oav.d_data)) return TENZZA_AGG_OK;
    }

    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint32_t hw_max_grid = HardwareGridCap(prof);
    hipStream_t caller_stream = fe ? static_cast<hipStream_t>(fe->stream_or_null) : nullptr;
    uint32_t *d_ext_ovf = fe ? fe->d_overflow_flag_or_null : nullptr;

    StageBuiltPlan built{};
    StageKeyPackPlan kp{};
    uint64_t est_ndv = 0ULL, max_ht_cap = 65536ULL, direct_min_key = 0ULL, direct_range = 0ULL;
    const bool reuse_shared_ht = (shared_ht_or_null && shared_ht_or_null->initialized);
    std::string build_err;

    auto build_stage_fn = [&]() -> bool {
        return probe_desc_or_null ? BuildProbeAggStage(pbuild, col_tbl.host_inputs, built, build_err)
                                  : BuildAggStage(bspec, col_tbl.host_inputs, built, build_err);
    };
    if (plan->num_keys == 0u) {
        bspec.agg_mode = StageAggMode::UNGROUPED_A0;
        if (!build_stage_fn()) return TENZZA_AGG_OK;
    } else {
        StageSinkSpec probe_sink{};
        probe_sink.kind = StageKind::AGG_GROUPED;
        probe_sink.num_keys = static_cast<uint8_t>(plan->num_keys);
        probe_sink.num_aggs = static_cast<uint8_t>(plan->num_aggs);
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            probe_sink.key_dtypes[k] = bspec.key_dtypes[k];
            probe_sink.key_is_dict_u32[k] = bspec.key_is_dict_u32[k];
            probe_sink.key_is_short_str128[k] = bspec.key_is_short_str128[k];
        }
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            probe_sink.aggs[a].agg_op = bspec.agg_ops[a];
            probe_sink.aggs[a].val_dtype = bspec.agg_val_dtypes[a];
        }
        if (!ComputeStageKeyPackPlan(probe_sink, kp, build_err)) return TENZZA_AGG_OK;

        const uint64_t key_bps = (kp.key_words == 1u) ? 12ULL : (kp.key_words == 2u ? 24ULL : 28ULL);
        const uint64_t bps = key_bps + EstimateSoaBytesPerSlot(probe_sink);
        max_ht_cap = std::clamp<uint64_t>(
            PrevPow2U64(std::max<uint64_t>(65536ULL, ((prof.l2_cache_bytes * 3ULL) / 4ULL) / std::max<uint64_t>(16ULL, bps))),
            65536ULL, 2097152ULL);
        if (plan->vram_budget_bytes > 0ULL) {
            const uint64_t bs = plan->vram_budget_bytes / std::max<uint64_t>(16ULL, bps);
            if (bs < max_ht_cap) max_ht_cap = (bs >= 65536ULL) ? PrevPow2U64(bs) : 65536ULL;
        }
        const uint64_t max_b3_ndv = std::max<uint64_t>(65536ULL, max_ht_cap / 2ULL);

        if (reuse_shared_ht) {
            bspec.agg_mode = shared_ht_or_null->agg_mode;
            direct_min_key = shared_ht_or_null->direct_min_key;
            direct_range = shared_ht_or_null->direct_range;
            est_ndv = std::max<uint64_t>(1ULL, static_cast<uint64_t>(shared_ht_or_null->out_groups));
        } else {
            bool use_direct = false;
            if (plan->num_keys == 1u && (bspec.key_is_dict_u32[0] != 0u || IsIntLikeDType(bspec.key_dtypes[0]))) {
                if (bspec.key_is_dict_u32[0] != 0u && !bspec.key_progs[0]) {
                    const auto &ri = col_tbl.host_inputs[bspec.key_resolved_idx[0]];
                    const uint64_t rng = static_cast<uint64_t>(ri.dict_max_code) + 1ULL;
                    if (ri.is_dict_card && rng >= 1ULL && rng <= 65536ULL && rng <= max_ht_cap) {
                        use_direct = true; direct_min_key = 0ULL; direct_range = rng;
                    }
                } else if (!bspec.key_progs[0] && col_tbl.host_inputs[bspec.key_resolved_idx[0]].has_bounds) {
                    const auto &ri = col_tbl.host_inputs[bspec.key_resolved_idx[0]];
                    if (ri.max_val >= ri.min_val && (IsSignedIntDType(bspec.key_dtypes[0]) || ri.min_val >= 0LL)) {
                        const uint64_t rng = static_cast<uint64_t>(ri.max_val) - static_cast<uint64_t>(ri.min_val) + 1ULL;
                        if (rng >= 1ULL && rng <= 65536ULL && rng <= max_ht_cap) {
                            use_direct = true; direct_min_key = static_cast<uint64_t>(ri.min_val); direct_range = rng;
                        }
                    }
                }
                if (!use_direct) {
                    if (bspec.key_dtypes[0] == TENZZA_DTYPE_BOOL) { use_direct = true; direct_min_key = 0ULL; direct_range = 2ULL; }
                    else if (bspec.key_dtypes[0] == TENZZA_DTYPE_U8) { use_direct = true; direct_min_key = 0ULL; direct_range = 256ULL; }
                    else if (bspec.key_dtypes[0] == TENZZA_DTYPE_I8) { use_direct = true; direct_min_key = static_cast<uint64_t>(int64_t{-128}); direct_range = 256ULL; }
                }
            }

            if (use_direct) {
                bspec.agg_mode = StageAggMode::DIRECT_ARRAY;
                est_ndv = direct_range;
            } else {
                uint64_t static_ndv = 1ULL;
                for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                    if (key_static_ndv[k] == 0ULL || key_static_ndv[k] > max_b3_ndv ||
                        static_ndv > max_b3_ndv / key_static_ndv[k]) { static_ndv = 0ULL; break; }
                    static_ndv *= key_static_ndv[k];
                }
                if (static_ndv > 0ULL && static_ndv <= max_b3_ndv) {
                    est_ndv = (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(static_ndv, plan->ndv_hint) : static_ndv;
                    est_ndv = std::min<uint64_t>(est_ndv, std::max<uint64_t>(1ULL, rows));
                } else if (plan->ndv_hint > 0ULL && plan->ndv_hint <= max_b3_ndv) {
                    est_ndv = std::min<uint64_t>(plan->ndv_hint, std::max<uint64_t>(1ULL, rows));
                } else if (all_plain_keys && rows > 0ULL) {
                    const auto samp = SamplePlainKeysNdv(col_tbl, bspec.key_resolved_idx, bspec.key_is_dict_u32,
                                                         plan->num_keys, plan->d_global_filter_bitmask_or_null,
                                                         rows, max_b3_ndv, caller_stream, device_id);
                    if (!samp.ok || samp.high_card) return TENZZA_AGG_OK;
                    est_ndv = std::min<uint64_t>(samp.est_ndv, std::max<uint64_t>(1ULL, rows));
                } else if (!all_plain_keys) {
                    if (plan->ndv_hint > std::max<uint64_t>(524288ULL, max_b3_ndv)) return TENZZA_AGG_OK;
                    est_ndv = (plan->ndv_hint > max_b3_ndv) ? max_b3_ndv : 0ULL;
                } else {
                    est_ndv = 1ULL;
                }
                if (est_ndv > max_b3_ndv) return TENZZA_AGG_OK;
                bool any_mm128 = false;
                for (uint32_t a = 0u; a < plan->num_aggs; ++a)
                    if ((bspec.agg_ops[a] == TENZZA_AGG_OP_MIN || bspec.agg_ops[a] == TENZZA_AGG_OP_MAX) && bspec.agg_val_dtypes[a] == TENZZA_DTYPE_I128) any_mm128 = true;
                bspec.agg_mode = (!any_distinct && !any_mm128 && est_ndv <= 1024ULL) ? StageAggMode::SMEM_HASH : StageAggMode::GLOBAL_HASH;
            }
        }

        if (!build_stage_fn()) {
            if (bspec.agg_mode == StageAggMode::SMEM_HASH) {
                bspec.agg_mode = StageAggMode::GLOBAL_HASH;
                if (!build_stage_fn()) return TENZZA_AGG_OK;
            } else return TENZZA_AGG_OK;
        }
        if (bspec.agg_mode != StageAggMode::DIRECT_ARRAY) {
            if (!ComputeStageKeyPackPlan(built.canonical_ir.sink, kp, build_err)) return TENZZA_AGG_OK;
        } else {
            kp = StageKeyPackPlan{};
            kp.num_keys = 1u; kp.key_words = 1u; kp.key_has_nulls = 1u;
            kp.single_direct = 1u; kp.extra_slots = 2u;
            kp.fields[0].dtype = built.canonical_ir.sink.key_dtypes[0];
            kp.fields[0].val_bits = 64u;
            kp.fields[0].is_dict_code = built.canonical_ir.sink.key_is_dict_u32[0];
            kp.fields[0].single_direct = 1u;
        }
    }

    col_tbl.PopulateKernelColsHost(built, h_kcols);
    if (built.canonical_ir.num_string_preds != 0u) return TENZZA_AGG_OK;
    std::string arch;
    if (!ResolveArchHint(device_id, arch)) return TENZZA_AGG_OK;
    const bool force_sync = ShouldBlockStageCompile();
    const bool allow_enqueue = force_sync || ignore_min || (rows >= StageColdCompileMinRowsThreshold());
    std::shared_ptr<CompiledJitModule> module;
    const StageCacheStatus cst = AcquireStageModule(
        built.canonical_ir, built.signature, device_id, arch, force_sync, module, true, allow_enqueue);
    if (!StageCacheStatusHasModule(cst) || !module) return TENZZA_AGG_OK;

    StageCompiledAggRun run{
        built.canonical_ir, built.bindings, h_kcols, kp, module, rows, plan->vram_budget_bytes,
        est_ndv, max_ht_cap, direct_min_key, direct_range, plan->d_global_filter_bitmask_or_null,
        hw_max_grid, num_probes, 0u, caller_stream, d_ext_ovf, any_distinct, any_checked_i128,
        emit_keys_and_rep, short_str_key_out_varchar, h_probes, nullptr, shared_ht_or_null,
        dict_key_meta, dict_key_out_varchar, &h_sstr_desc, key_src_rep_data};
    return RunCompiledStageAgg(run, result_inout, device_id, out_handled);
}

} // namespace

// ---------------------------------------------------------------------------
// Public StageIR GPU Runners: FILTER_BITMASK & AGG (with 8-Agg Batching)
// ---------------------------------------------------------------------------

TenzzaExprStatus TryRunStageFilterBitmask(const TenzzaExprProgramDesc *prog, const TenzzaColumnView *cols, uint32_t num_cols,
                                          uint64_t row_count, const uint64_t *in_filter_bits_or_null, uint64_t *dst_bits,
                                          int32_t device_id, uint64_t *out_popcount_or_null, bool *out_handled,
                                          const StageSipBloomDesc *sip_bloom_or_null, bool ignore_min_rows,
                                          void *caller_stream_or_null, const uint8_t *d_string_preds_or_null, uint32_t num_string_preds) {
    if (!out_handled) return TENZZA_EXPR_ERR_INVALID_ARG;
    *out_handled = false;
    if (tenzza::runtime::IsSpecializationsDisabledEffective(prog) || !RtcAvailable() || !prog || !dst_bits || (num_cols && !cols) ||
        prog->collation_is_non_binary != 0u || prog->output_dtype != TENZZA_DTYPE_BOOL ||
        ProgHasMissingStringPred(prog, d_string_preds_or_null, num_string_preds)) return TENZZA_EXPR_OK;
    const bool force_sync = ShouldBlockStageCompile();
    if ((!ignore_min_rows && !force_sync && row_count < StageMinRowsThreshold()) || row_count >= static_cast<uint64_t>(kStageClaimingRow)) return TENZZA_EXPR_OK;
    int dev_count = 0, prev_dev = -1;
    if (HipFail(hipGetDeviceCount(&dev_count)) || device_id < 0 || device_id >= dev_count) return TENZZA_EXPR_OK;
    if (tenzza::runtime::IsActiveThreadCancelled()) { *out_handled = true; return TENZZA_EXPR_ERR_KERNEL_LAUNCH; }
    if (row_count == 0ULL) { if (out_popcount_or_null) *out_popcount_or_null = 0ULL; *out_handled = true; return TENZZA_EXPR_OK; }
    StageGpuColTable col_tbl{}; col_tbl.row_count = row_count; col_tbl.device_id = device_id;
    bool has_sip = false, sip_has_zm = false; uint32_t sip_ridx = 0u; StageKernelColsHost h_kcols{};
    if (sip_bloom_or_null && sip_bloom_or_null->d_bloom_words && sip_bloom_or_null->num_blocks > 0ULL) {
        if (sip_bloom_or_null->key_col_idx >= num_cols) return TENZZA_EXPR_OK;
        const TenzzaColumnView &sv = cols[sip_bloom_or_null->key_col_idx];
        if (!IsScalarColDType(sv.dtype) || !col_tbl.ResolveScalarView(sv, sv.dtype, sip_ridx)) return TENZZA_EXPR_OK;
        has_sip = true; sip_has_zm = (sip_bloom_or_null->has_zonemap != 0u && IsSignedIntDType(sv.dtype));
        h_kcols.d_sip_bloom_words = sip_bloom_or_null->d_bloom_words; h_kcols.sip_bloom_num_blocks = sip_bloom_or_null->num_blocks;
        h_kcols.sip_has_zonemap = sip_has_zm ? 1u : 0u; h_kcols.sip_min_i64 = sip_bloom_or_null->min_i64; h_kcols.sip_max_i64 = sip_bloom_or_null->max_i64;
    }
    std::vector<uint32_t> col_map; StageBuiltPlan built{}; std::string err, arch;
    if (!col_tbl.ResolveProgramInputs(*prog, cols, num_cols, col_map) ||
        !BuildFilterBitmaskStage(*prog, col_tbl.host_inputs, col_map, in_filter_bits_or_null != nullptr, has_sip, sip_ridx, sip_has_zm, built, err)) return TENZZA_EXPR_OK;
    (void)hipGetDevice(&prev_dev); if (HipFail(hipSetDevice(device_id))) return TENZZA_EXPR_OK;
    RestoreActiveDevice restore_dev{prev_dev, prev_dev >= 0 && prev_dev != device_id};
    if (!ResolveArchHint(device_id, arch)) return TENZZA_EXPR_OK;
    const bool allow_enqueue = force_sync || ignore_min_rows || (row_count >= StageColdCompileMinRowsThreshold());
    std::shared_ptr<CompiledJitModule> module;
    if (!StageCacheStatusHasModule(AcquireStageModule(built.canonical_ir, built.signature, device_id, arch, force_sync, module, true, allow_enqueue)) || !module) return TENZZA_EXPR_OK;
    col_tbl.PopulateKernelColsHost(built, h_kcols);
    return RunCompiledStageFilterBitmask(built.bindings, h_kcols, module, row_count, in_filter_bits_or_null, dst_bits,
                                         device_id, out_popcount_or_null, caller_stream_or_null, d_string_preds_or_null, nullptr, 0u, out_handled);
}

TenzzaAggStatus TryRunStageAggFused(const StageAggPlanDesc *agg_plan, TenzzaAggResultDesc *result_inout, int32_t device_id, bool *out_handled) {
    if (!out_handled) return TENZZA_AGG_ERR_INVALID_ARG;
    *out_handled = false;
    if (!agg_plan || tenzza::runtime::IsSpecializationsDisabledEffective(nullptr) || !RtcAvailable()) return TENZZA_AGG_OK;
    const TenzzaTableDesc *input_table = agg_plan->input_table; const TenzzaAggPlanDesc *plan = agg_plan->plan; const TenzzaAggFusedExprInput *fe = agg_plan->fused_expr_or_null;
    if (!input_table || !plan || !result_inout || !plan->aggs || !result_inout->out_agg_cols || plan->has_limit || plan->num_keys > kStageMaxKeys ||
        !plan->num_aggs || (plan->num_keys && !plan->keys) || (fe && fe->flags) ||
        (fe && fe->filter_prog_or_null && tenzza::runtime::IsSpecializationsDisabledEffective(fe->filter_prog_or_null))) return TENZZA_AGG_OK;
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaExprProgramDesc *kp = (fe && fe->key_progs_or_null && fe->key_progs_or_null[k]) ? fe->key_progs_or_null[k] : (plan->keys[k].is_expr ? plan->keys[k].expr_program_or_null : nullptr);
        if (kp && tenzza::runtime::IsSpecializationsDisabledEffective(kp)) return TENZZA_AGG_OK;
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaExprProgramDesc *ap = (fe && fe->agg_progs_or_null && fe->agg_progs_or_null[a]) ? fe->agg_progs_or_null[a] : (plan->aggs[a].has_expr_input ? plan->aggs[a].expr_input_or_null : nullptr);
        if (ap && tenzza::runtime::IsSpecializationsDisabledEffective(ap)) return TENZZA_AGG_OK;
    }
    const uint64_t rows = input_table->row_count;
    if (rows < StageMinRowsThreshold() || rows >= static_cast<uint64_t>(kStageClaimingRow)) return TENZZA_AGG_OK;
    int dev_count = 0, prev_dev = -1;
    if (HipFail(hipGetDeviceCount(&dev_count)) || device_id < 0 || device_id >= dev_count) return TENZZA_AGG_OK;
    if (tenzza::runtime::IsActiveThreadCancelled()) { *out_handled = true; return TENZZA_AGG_ERR_KERNEL_LAUNCH; }
    (void)hipGetDevice(&prev_dev); if (HipFail(hipSetDevice(device_id))) return TENZZA_AGG_OK;
    RestoreActiveDevice restore_dev{prev_dev, prev_dev >= 0 && prev_dev != device_id};
    if (plan->num_aggs <= ((plan->num_keys == 0u) ? kStageMaxAggs : kStageMaxGroupedAggs))
        return RunSingleBatchStageAgg(*agg_plan, result_inout, device_id, nullptr, true, out_handled);
    StreamScopedDeviceBuf shared_filt_buf(device_id); size_t shared_filt_bytes = 0u;
    const uint64_t *shared_gfilt = plan->d_global_filter_bitmask_or_null; bool filt_pre_mat = false;
    if (fe && fe->filter_prog_or_null && !agg_plan->d_sip_bloom_words_or_null && rows > 0ULL) {
        const size_t filt_bytes = static_cast<size_t>((rows + 63ULL) >> 6u) * sizeof(uint64_t);
        if ((!plan->vram_budget_bytes || static_cast<uint64_t>(filt_bytes) <= plan->vram_budget_bytes) &&
            AllocAlignedDeviceBuf(shared_filt_buf, shared_filt_bytes, filt_bytes, device_id, nullptr, false)) {
            const TenzzaColumnView *fcols = fe->filter_cols_or_null ? fe->filter_cols_or_null : input_table->cols;
            const uint32_t fnum = fe->filter_cols_or_null ? fe->num_filter_cols : input_table->num_cols;
            bool fhandled = false;
            const TenzzaExprStatus fst = TryRunStageFilterBitmask(
                fe->filter_prog_or_null, fcols, fnum, rows, shared_gfilt, shared_filt_buf.As<uint64_t>(), device_id, nullptr, &fhandled, nullptr, false, fe->stream_or_null);
            if (fhandled) {
                if (fst == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) {
                    if (fe->d_overflow_flag_or_null) {
                        if (fe->stream_or_null) PropagateExternalOverflow(static_cast<hipStream_t>(fe->stream_or_null), fe->d_overflow_flag_or_null);
                        else if (auto ovf_lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 256u, device_id))
                            PropagateExternalOverflow(ovf_lease.stream(), fe->d_overflow_flag_or_null);
                    }
                    *out_handled = true;
                    return TENZZA_AGG_ERR_OVERFLOW;
                }
                if (fst != TENZZA_EXPR_OK) { *out_handled = true; return TENZZA_AGG_ERR_KERNEL_LAUNCH; }
                shared_gfilt = shared_filt_buf.As<uint64_t>();
                filt_pre_mat = true;
            } else {
                shared_filt_buf.Reset(); shared_filt_bytes = 0u;
            }
        }
    }

    // Snapshot result_inout and column view metadata so any later chunk decline restores cleanly.
    const TenzzaAggResultDesc saved_result = *result_inout;
    std::vector<TenzzaColumnView> saved_key_cols;
    if (plan->num_keys > 0u && result_inout->out_key_cols) saved_key_cols.assign(result_inout->out_key_cols, result_inout->out_key_cols + plan->num_keys);
    std::vector<TenzzaColumnView> saved_agg_cols(result_inout->out_agg_cols, result_inout->out_agg_cols + plan->num_aggs);
    auto restore_result_on_decline = [&]() {
        *result_inout = saved_result;
        if (!saved_key_cols.empty() && result_inout->out_key_cols) std::memcpy(result_inout->out_key_cols, saved_key_cols.data(), saved_key_cols.size() * sizeof(TenzzaColumnView));
        if (result_inout->out_agg_cols) std::memcpy(result_inout->out_agg_cols, saved_agg_cols.data(), saved_agg_cols.size() * sizeof(TenzzaColumnView));
    };
    SharedGroupedHtState shared_ht{}; uint64_t max_peak = shared_filt_bytes;
    for (uint32_t base = 0u; base < plan->num_aggs; base += kStageMaxGroupedAggs) {
        const uint32_t chunk = std::min<uint32_t>(kStageMaxGroupedAggs, plan->num_aggs - base);
        const bool is_first = (base == 0u);
        TenzzaAggPlanDesc sub_plan = *plan; sub_plan.num_aggs = chunk; sub_plan.aggs = plan->aggs + base; sub_plan.d_global_filter_bitmask_or_null = shared_gfilt;
        TenzzaAggFusedExprInput sub_fe{}; const TenzzaAggFusedExprInput *sub_fe_ptr = nullptr;
        if (fe) {
            sub_fe = *fe;
            if (filt_pre_mat) { sub_fe.filter_prog_or_null = nullptr; sub_fe.filter_cols_or_null = nullptr; sub_fe.num_filter_cols = 0u; }
            if (fe->agg_progs_or_null) sub_fe.agg_progs_or_null = fe->agg_progs_or_null + base;
            if (fe->agg_prog_cols_or_null) sub_fe.agg_prog_cols_or_null = fe->agg_prog_cols_or_null + base;
            if (fe->agg_prog_num_cols_or_null) sub_fe.agg_prog_num_cols_or_null = fe->agg_prog_num_cols_or_null + base;
            sub_fe_ptr = &sub_fe;
        }
        StageAggPlanDesc sub_ap = *agg_plan; sub_ap.plan = &sub_plan; sub_ap.fused_expr_or_null = sub_fe_ptr;
        TenzzaAggResultDesc sub_res = *result_inout; sub_res.out_agg_cols = result_inout->out_agg_cols + base; sub_res.peak_scratch_bytes = 0ULL;
        if (!is_first) { sub_res.out_key_cols = nullptr; sub_res.d_rep_row_ids_out = nullptr; }
        bool chunk_handled = false;
        const TenzzaAggStatus st = RunSingleBatchStageAgg(sub_ap, &sub_res, device_id, (plan->num_keys > 0u) ? &shared_ht : nullptr, is_first, &chunk_handled);
        if (!chunk_handled) { restore_result_on_decline(); *out_handled = false; return TENZZA_AGG_OK; }
        max_peak = std::max<uint64_t>(max_peak, shared_filt_bytes + sub_res.peak_scratch_bytes);
        if (st != TENZZA_AGG_OK) { result_inout->out_num_groups = sub_res.out_num_groups; result_inout->executed_variant = sub_res.executed_variant; result_inout->peak_scratch_bytes = max_peak; *out_handled = true; return st; }
        if (is_first) {
            result_inout->out_num_groups = sub_res.out_num_groups; result_inout->executed_variant = sub_res.executed_variant;
            result_inout->spill_triggered = sub_res.spill_triggered; result_inout->partitions_processed = sub_res.partitions_processed;
            if (plan->num_keys > 0u && sub_res.out_num_groups == 0ULL) {
                for (uint32_t rem = chunk; rem < plan->num_aggs; ++rem) { result_inout->out_agg_cols[rem].row_count = 0ULL; result_inout->out_agg_cols[rem].has_nulls = 0u; }
                break;
            }
        }
    }
    result_inout->peak_scratch_bytes = max_peak; *out_handled = true; return TENZZA_AGG_OK;
}

TenzzaAggStatus TryRunStageProbeAgg(const StageProbeAggPlanDesc *p, TenzzaAggResultDesc *res, int32_t device_id, bool *out_handled) {
    if (!out_handled) return TENZZA_AGG_ERR_INVALID_ARG;
    *out_handled = false;
    if (!p || !p->tables || !p->probes || !p->agg_plan || !res || p->num_probes == 0u || p->num_probes > kStageMaxProbes ||
        tenzza::runtime::IsSpecializationsDisabledEffective(nullptr) || !RtcAvailable()) return TENZZA_AGG_OK;
    int dev_count = 0, prev_dev = -1;
    if (HipFail(hipGetDeviceCount(&dev_count)) || device_id < 0 || device_id >= dev_count) return TENZZA_AGG_OK;
    if (tenzza::runtime::IsActiveThreadCancelled()) { *out_handled = true; return TENZZA_AGG_ERR_KERNEL_LAUNCH; }
    (void)hipGetDevice(&prev_dev); if (HipFail(hipSetDevice(device_id))) return TENZZA_AGG_OK;
    RestoreActiveDevice restore_dev{prev_dev, prev_dev >= 0 && prev_dev != device_id};
    StageAggPlanDesc ap{&p->tables[0], p->agg_plan, p->fused_expr_or_null, nullptr, 0ULL, 0LL, 0LL, TENZZA_NO_COL, 0u};
    return RunSingleBatchStageAgg(ap, res, device_id, nullptr, true, out_handled, p);
}

bool TryRunStageRadixScatter(const StageRadixScatterPlanDesc &desc, int32_t device_id, uint32_t *d_out_rids_u32,
                             uint64_t *d_out_hashes_u64_or_null, std::vector<uint32_t> &h_part_offsets_out,
                             bool *out_handled, bool *out_cancelled) {
    if (out_handled) *out_handled = false;
    if (out_cancelled) *out_cancelled = false;
    if (!out_handled || !desc.key_cols || !desc.num_keys || desc.num_keys > kStageMaxKeys || !desc.num_radix_bits ||
        desc.num_radix_bits > 8u || desc.row_count > 0xFFFFFFFFULL || (desc.row_count && !d_out_rids_u32) ||
        tenzza::runtime::IsSpecializationsDisabledEffective(nullptr) || !RtcAvailable()) return true;
    const bool force_sync = ShouldBlockStageCompile();
    if (!desc.ignore_min_rows && !force_sync && desc.row_count < StageMinRowsThreshold()) return true;
    if (tenzza::runtime::IsActiveThreadCancelled()) { if (out_cancelled) *out_cancelled = true; return false; }
    const uint32_t nb = 1u << desc.num_radix_bits;
    if (!desc.row_count) { h_part_offsets_out.assign(nb + 1u, 0u); *out_handled = true; return true; }
    int dev_count = 0, prev_dev = -1;
    if (HipFail(hipGetDeviceCount(&dev_count)) || device_id < 0 || device_id >= dev_count) return true;
    StageGpuColTable col_tbl{}; col_tbl.row_count = desc.row_count; col_tbl.device_id = device_id;
    StageRadixScatterBuildInput rspec{desc.d_in_filter_bitmask_or_null != nullptr, desc.num_radix_bits, desc.num_keys, {}, {}};
    for (uint32_t k = 0u; k < desc.num_keys; ++k) {
        const TenzzaColumnView &cv = desc.key_cols[k]; uint32_t ridx = 0u; detail::FusedDictKeyMeta dm{};
        if (cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || (cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && cv.dict_is_canonical)) {
            if (!ResolveDictVarcharCol(col_tbl, cv, ridx, dm)) return true;
            rspec.key_resolved_idx[k] = ridx; rspec.key_dtypes[k] = TENZZA_DTYPE_U32;
        } else if (IsScalarColDType(cv.dtype) && col_tbl.ResolveScalarView(cv, cv.dtype, ridx)) {
            rspec.key_resolved_idx[k] = ridx; rspec.key_dtypes[k] = cv.dtype;
        } else return true;
    }
    StageBuiltPlan built{}; std::string err, arch;
    if (!BuildRadixScatterStage(rspec, col_tbl.host_inputs, built, err)) return true;
    (void)hipGetDevice(&prev_dev); if (HipFail(hipSetDevice(device_id))) return true;
    RestoreActiveDevice restore_dev{prev_dev, prev_dev >= 0 && prev_dev != device_id};
    if (!ResolveArchHint(device_id, arch)) return true;
    const bool allow_enq = force_sync || desc.ignore_min_rows || (desc.row_count >= StageColdCompileMinRowsThreshold());
    std::shared_ptr<CompiledJitModule> module;
    if (!StageCacheStatusHasModule(AcquireStageModule(built.canonical_ir, built.signature, device_id, arch, force_sync, module, true, allow_enq)) || !module) return true;
    StageKernelColsHost h_kcols{}; col_tbl.PopulateKernelColsHost(built, h_kcols);
    const uint32_t grid = std::min<uint32_t>(std::min<uint32_t>(HardwareGridCap(tenzza::runtime::hw::GetGpuDeviceProfile(device_id)), 256u), GridFor(desc.row_count));
    const size_t hist_n = static_cast<size_t>(grid) * nb; size_t scan_tb = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_tb, static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), hist_n + 1u, nullptr))) return true;
    scan_tb = std::max<size_t>(256u, scan_tb);
    const size_t kcols_b = StageKernelColsStageBytes(h_kcols), const_b = std::max<size_t>(1u, built.bindings.words.size()) * sizeof(uint64_t);
    const size_t stage_b = kcols_b + AlignUp(const_b) + 3u * AlignUp((hist_n + 1u) * sizeof(uint32_t)) + AlignUp((nb + 1u) * sizeof(uint32_t)) + AlignUp(scan_tb) + kAlign * 2u;
    const size_t host_b = std::max<size_t>(4096u, kcols_b + AlignUp(const_b) + AlignUp((nb + 1u) * sizeof(uint32_t)) + kAlign);
    StageScratchCtx sc;
    if (!sc.Acquire(stage_b, host_b, static_cast<hipStream_t>(desc.caller_stream_or_null), device_id)) return true;
    hipStream_t stream = sc.stream;
    StreamScopedDeviceBuf rids64_buf(device_id, stream);
    StreamSyncGuard sg(stream, device_id, true);
    BumpAlloc ba(sc.d_base, sc.d_cap); uint8_t *h_stage = sc.h_stage; size_t h_off = 0u; StageKernelCols *d_kcols = nullptr;
    if (!StageKernelColsIntoBump(h_kcols, ba, h_stage, h_off, stream, d_kcols)) return true;
    auto *d_consts = ba.Alloc<uint64_t>(std::max<size_t>(1u, built.bindings.words.size()));
    auto *d_bhist = ba.Alloc<uint32_t>(hist_n + 1u), *d_chist = ba.Alloc<uint32_t>(hist_n + 1u), *d_boff = ba.Alloc<uint32_t>(hist_n + 1u), *d_poff = ba.Alloc<uint32_t>(nb + 1u), *d_flags = ba.Alloc<uint32_t>(4u);
    void *d_stmp = ba.AllocBytes(scan_tb);
    if (!d_consts || !d_bhist || !d_chist || !d_boff || !d_poff || !d_flags || !d_stmp) return true;
    if (!built.bindings.words.empty()) std::memcpy(h_stage + h_off, built.bindings.words.data(), built.bindings.words.size() * sizeof(uint64_t));
    else std::memset(h_stage + h_off, 0, sizeof(uint64_t));
    if (HipFail(hipMemcpyAsync(d_consts, h_stage + h_off, const_b, hipMemcpyHostToDevice, stream)) || HipFail(hipMemsetAsync(d_flags, 0, 4u * sizeof(uint32_t), stream))) return true;
    const size_t off_poff = h_off + AlignUp(const_b), off_flags = off_poff + AlignUp((nb + 1u) * sizeof(uint32_t));
    const uint64_t *d_in_filt = desc.d_in_filter_bitmask_or_null; uint64_t nrows = desc.row_count, *d_rids64 = nullptr, *d_hashes64 = d_out_hashes_u64_or_null;
    uint32_t pmode = 0u, hf[2]{}; const uint32_t *d_boff_c = d_boff, *d_abort = const_cast<const uint32_t *>(tenzza::runtime::GetActiveThreadCancelFlag()); const uint8_t *d_sp = nullptr;
    void *kargs[] = {&d_kcols, &d_consts, &d_in_filt, &nrows, &pmode, &d_bhist, &d_boff_c, &d_rids64, &d_hashes64, &d_flags, &d_abort, &d_sp};
    if (!module->Launch(grid, kStageBlockThreads, stream, kargs)) return true;
    RadixTransposeHistKernel<<<GridFor(hist_n), kStageBlockThreads, 0, stream>>>(d_bhist, grid, nb, d_chist);
    if (HipFail(hipGetLastError()) || HipFail(tenzza::runtime::prim::ExclusiveSum(d_stmp, scan_tb, d_chist, d_bhist, hist_n + 1u, stream))) return true;
    RadixUntransposeOffsKernel<<<GridFor(hist_n + nb + 1u), kStageBlockThreads, 0, stream>>>(d_bhist, grid, nb, d_boff, d_poff);
    if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(h_stage + off_poff, d_poff, (nb + 1u) * sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(h_stage + off_flags, d_flags, sizeof(hf), hipMemcpyDeviceToHost, stream)) || HipFail(hipStreamSynchronize(stream))) return true;
    sg.Disarm(); sc.sg.Disarm(); std::memcpy(hf, h_stage + off_flags, sizeof(hf));
    if (tenzza::runtime::IsActiveThreadCancelled()) { if (out_cancelled) *out_cancelled = true; return false; }
    if (hf[0] || hf[1]) return true;
    h_part_offsets_out.resize(nb + 1u); std::memcpy(h_part_offsets_out.data(), h_stage + off_poff, (nb + 1u) * sizeof(uint32_t));
    const uint32_t total_pass = h_part_offsets_out[nb];
    if (!total_pass) { *out_handled = true; return true; }
    size_t r64_b = 0u;
    if (!AllocAlignedDeviceBuf(rids64_buf, r64_b, static_cast<size_t>(total_pass) * sizeof(uint64_t), device_id, stream)) return true;
    sc.sg.Arm(stream, device_id, true); sg.Arm(stream, device_id, true); d_rids64 = rids64_buf.As<uint64_t>(); pmode = 1u;
    if (!module->Launch(grid, kStageBlockThreads, stream, kargs)) return true;
    RadixNarrowRidsKernel<<<GridFor(total_pass), kStageBlockThreads, 0, stream>>>(d_rids64, total_pass, d_out_rids_u32);
    if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(h_stage + off_flags, d_flags, sizeof(hf), hipMemcpyDeviceToHost, stream)) || HipFail(hipStreamSynchronize(stream))) return true;
    sg.Disarm(); sc.sg.Disarm(); std::memcpy(hf, h_stage + off_flags, sizeof(hf));
    if (tenzza::runtime::IsActiveThreadCancelled()) { if (out_cancelled) *out_cancelled = true; return false; }
    if (hf[0] || hf[1]) return true;
    *out_handled = true; return true;
}

bool TryRunStageInlineStrPredFilterAgg(const StageInlineStrPredRunDesc &desc, int32_t device_id,
                                       bool *out_handled, int32_t *out_status) {
    if (out_handled) *out_handled = false;
    if (out_status) *out_status = 0;
    if (!out_handled || tenzza::runtime::IsSpecializationsDisabledEffective(nullptr) ||
        !desc.canonical_ir || !desc.input_table || !RtcAvailable()) return true;
    const StageIR &ir = *desc.canonical_ir;
    const uint32_t n_sp = static_cast<uint32_t>(ir.inline_str_preds.size());
    std::string err, arch;
    if ((n_sp > 0u && !desc.inline_spreds) || !ir.probes.empty() || ir.num_string_preds != 0u || ir.sip_bloom.enabled != 0u ||
        (ir.kind != StageKind::FILTER_BITMASK && ir.kind != StageKind::AGG_UNGROUPED && ir.kind != StageKind::AGG_GROUPED) ||
        !ValidateStageIR(ir, err) || (ir.col_loads.entries.empty() && !ir.columns.empty())) return true;
    const StageSignature expected_sig = ComputeStageIRSignature(ir);
    if (desc.signature.lo != expected_sig.lo || desc.signature.hi != expected_sig.hi) return true;
    uint32_t need_c = 0u;
    for (const auto &ins : ir.instrs) if (ins.const_slot_idx != kStageNoSlot) need_c = std::max<uint32_t>(need_c, static_cast<uint32_t>(ins.const_slot_idx) + ((ins.result_dtype == TENZZA_DTYPE_I128) ? 2u : 1u));
    for (const auto &il : ir.in_lists) need_c = std::max<uint32_t>(need_c, static_cast<uint32_t>(il.const_base_slot) + il.num_values);
    if (need_c > 0u && (!desc.bindings || desc.bindings->words.size() < need_c)) return true;
    const uint64_t rows = desc.input_table->row_count;
    if (rows >= static_cast<uint64_t>(kStageClaimingRow) || (desc.input_table->num_cols && !desc.input_table->cols) ||
        ((ir.has_input_filter_bitmask != 0u || ir.sink.has_global_filter_bitmask != 0u) && rows > 0ULL && !desc.d_in_filter_bits_or_null)) return true;
    for (uint32_t i = 0u; i < n_sp; ++i) {
        const auto &ir_sp = ir.inline_str_preds[i]; const auto &sp = desc.inline_spreds[i];
        if (ir_sp.kind == StageInlineStrPredKind::FLAT_SHORT_STR) {
            if (sp.pat_len > 16u || sp.op > 2u || sp.op != ir_sp.op || (sp.invert != 0u) != (ir_sp.invert != 0u) || (rows > 0ULL && !sp.ptr0)) return true;
        } else if (sp.op != 0u || (sp.invert != 0u) != (ir_sp.invert != 0u) || (rows > 0ULL && sp.card_or_len > 0u && !sp.ptr0)) return true;
    }
    StageKeyPackPlan kp{};
    if (ir.kind == StageKind::FILTER_BITMASK) {
        if (rows > 0ULL && !desc.d_dst_bits_or_null) return true;
    } else {
        const TenzzaAggResultDesc *ar = desc.agg_result_or_null;
        if (!ar || !ar->out_agg_cols || (ir.kind == StageKind::AGG_UNGROUPED && ar->capacity_groups < 1ULL)) return true;
        for (uint32_t a = 0u; a < ir.sink.num_aggs; ++a) {
            const auto &ag = ir.sink.aggs[a]; const auto &oav = ar->out_agg_cols[a];
            if (ag.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT || ag.checked_i128 != 0u || ag.has_filter_mask != 0u ||
                ag.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 || ag.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128 ||
                oav.storage_kind != TENZZA_STORAGE_FLAT || !ValidateAggOutputDType(ag.agg_op, ag.val_dtype, oav.dtype) ||
                (ar->capacity_groups > 0ULL && !oav.d_data)) return true;
        }
        if (ir.kind == StageKind::AGG_GROUPED) {
            if (!ar->out_key_cols || ir.sink.agg_mode == StageAggMode::DIRECT_ARRAY || !ComputeStageKeyPackPlan(ir.sink, kp, err)) return true;
            for (uint32_t k = 0u; k < ir.sink.num_keys; ++k) {
                const auto &okv = ar->out_key_cols[k];
                const int32_t exp_dt = (ir.sink.key_is_dict_u32[k] != 0u) ? TENZZA_DTYPE_U32 : ir.sink.key_dtypes[k];
                if (kp.fields[k].requires_rep_gather != 0u || ir.sink.key_is_short_str128[k] != 0u ||
                    (ir.sink.key_is_dict_u32[k] != 0u && okv.dtype == TENZZA_DTYPE_VARCHAR) ||
                    okv.storage_kind != TENZZA_STORAGE_FLAT || okv.dtype != exp_dt ||
                    (ar->capacity_groups > 0ULL && !okv.d_data)) return true;
            }
        }
    }
    int dev_count = 0, prev_dev = -1;
    if (HipFail(hipGetDeviceCount(&dev_count)) || device_id < 0 || device_id >= dev_count) return true;
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *out_handled = true;
        if (out_status) *out_status = (ir.kind == StageKind::FILTER_BITMASK) ? static_cast<int32_t>(TENZZA_EXPR_ERR_KERNEL_LAUNCH) : static_cast<int32_t>(TENZZA_AGG_ERR_KERNEL_LAUNCH);
        return false;
    }
    StageGpuColTable col_tbl{}; col_tbl.row_count = rows; col_tbl.device_id = device_id;
    StageKernelColsHost h_kcols{}; h_kcols.flat.resize(ir.col_loads.Size());
    for (std::size_t lid = 0u; lid < ir.col_loads.Size(); ++lid) {
        const auto &e = ir.col_loads.entries[lid];
        if (e.orig_col_idx >= desc.input_table->num_cols) return true;
        const TenzzaColumnView &cv = desc.input_table->cols[e.orig_col_idx];
        if (cv.row_count != rows || cv.d_indexed_row_ids != nullptr) return true;
        const uint8_t cv_nulls = (cv.has_nulls != 0u || cv.d_valid_bits != nullptr) ? 1u : 0u;
        uint32_t ridx = 0u; detail::FusedDictKeyMeta dm{};
        if (e.source_kind == StageSourceKind::FLAT && e.dtype == TENZZA_DTYPE_VARCHAR) {
            if (cv.storage_kind != TENZZA_STORAGE_FLAT || cv.dtype != TENZZA_DTYPE_VARCHAR || (e.has_nulls == 0u && cv_nulls != 0u)) return true;
        } else if (e.source_kind == StageSourceKind::VARCHAR_DICT_TRANSIENT) {
            if (cv.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT || cv.dtype != TENZZA_DTYPE_VARCHAR ||
                cv.dict_is_canonical == 0u || cv.d_dict_valid_bits != nullptr || (rows > 0ULL && !cv.d_dict_codes) ||
                (e.has_nulls == 0u && cv_nulls != 0u)) return true;
            h_kcols.flat[lid] = {cv.d_dict_codes, (e.has_nulls != 0u) ? static_cast<const void *>(cv.d_valid_bits) : nullptr};
        } else if (e.source_kind == StageSourceKind::VARCHAR_DICT_REF) {
            if (cv.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_REF || !ResolveDictVarcharCol(col_tbl, cv, ridx, dm) ||
                (e.has_nulls == 0u && col_tbl.host_inputs[ridx].col.has_nulls != 0u)) return true;
            h_kcols.flat[lid] = col_tbl.flat_args[ridx];
        } else if (e.source_kind == StageSourceKind::FLAT || e.source_kind == StageSourceKind::FIXED_COMP_REF) {
            const int32_t want_sk = (e.source_kind == StageSourceKind::FLAT) ? TENZZA_STORAGE_FLAT : TENZZA_STORAGE_FIXED_COMP_REF;
            if (cv.storage_kind != want_sk || !col_tbl.ResolveScalarView(cv, e.dtype, ridx)) return true;
            const auto &rc = col_tbl.host_inputs[ridx].col;
            if (rc.source_kind != e.source_kind || (e.has_nulls == 0u && (rc.has_nulls != 0u || (e.source_kind == StageSourceKind::FLAT && cv_nulls != 0u))) ||
                (e.source_kind == StageSourceKind::FIXED_COMP_REF && e.comp_enc_mask != 0u && (rc.comp_enc_mask & ~e.comp_enc_mask) != 0u)) return true;
            h_kcols.flat[lid] = col_tbl.flat_args[ridx];
            if (e.source_kind == StageSourceKind::FIXED_COMP_REF) h_kcols.comp.push_back(col_tbl.comp_args[ridx]);
        } else return true;
    }
    if (ir.kind == StageKind::FILTER_BITMASK && rows == 0ULL) { if (desc.out_popcount_or_null) *desc.out_popcount_or_null = 0ULL; *out_handled = true; return true; }
    (void)hipGetDevice(&prev_dev); if (HipFail(hipSetDevice(device_id))) return true;
    RestoreActiveDevice restore_dev{prev_dev, prev_dev >= 0 && prev_dev != device_id};
    if (!ResolveArchHint(device_id, arch)) return true;
    std::shared_ptr<CompiledJitModule> module;
    if (!StageCacheStatusHasModule(AcquireStageModule(ir, expected_sig, device_id, arch, desc.force_sync_compile || ShouldBlockStageCompile(), module, true, true)) || !module) return true;
    const StageLiteralBindings empty_b{};
    const StageLiteralBindings &bind = desc.bindings ? *desc.bindings : empty_b;
    if (ir.kind == StageKind::FILTER_BITMASK) {
        const TenzzaExprStatus st = RunCompiledStageFilterBitmask(
            bind, h_kcols, module, rows, desc.d_in_filter_bits_or_null, desc.d_dst_bits_or_null, device_id,
            desc.out_popcount_or_null, desc.caller_stream_or_null, nullptr, desc.inline_spreds, n_sp, out_handled);
        if (out_status) *out_status = static_cast<int32_t>(st);
        return st == TENZZA_EXPR_OK;
    }
    const uint32_t hw_grid = HardwareGridCap(tenzza::runtime::hw::GetGpuDeviceProfile(device_id));
    StageCompiledAggRun run{ir, bind, h_kcols, kp, module, rows, 0ULL, std::min<uint64_t>(rows, 1024ULL), 65536ULL, 0ULL, 0ULL,
                            desc.d_in_filter_bits_or_null, hw_grid, 0u, n_sp, static_cast<hipStream_t>(desc.caller_stream_or_null),
                            nullptr, false, false, true, false, nullptr, desc.inline_spreds, nullptr, nullptr, nullptr, nullptr, nullptr};
    const TenzzaAggStatus st = RunCompiledStageAgg(run, desc.agg_result_or_null, device_id, out_handled);
    if (out_status) *out_status = static_cast<int32_t>(st);
    return st == TENZZA_AGG_OK;
}

} // namespace tenzza::jit
