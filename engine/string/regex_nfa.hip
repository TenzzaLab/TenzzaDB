// SPDX-License-Identifier: Apache-2.0
// Unified Tier-1 General GPU NFA Regex Operator (MATCHES, FULL_MATCH, EXTRACT, REPLACE).
// Combines host-compiled <=256-state NFA bytecode, automatic SWAR literal prefiltering,
// 256-bit register-only Thompson NFA (for bool predicates), and leftmost-first bounded-state
// PikeVM with Save capture slots (\0..\9) and 2-pass GPU materialization for EXTRACT/REPLACE.
// Consumes FLAT, VARCHAR_NATIVE_REF (incl. FSST), VARCHAR_DICT_REF, and VARCHAR_DICT_TRANSIENT
// directly on GPU with cooperative cancellation checkpoints.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "string/regex_nfa.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/prim_compat.hpp"
#include "string/string_extended_ops_common.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::string::nfa {
namespace {

using namespace tenzza::string::ext;

constexpr uint32_t kNfaFsstStackBytes = 4096u;
constexpr uint32_t kNfaFlagOvf = 1u;
constexpr uint32_t kNfaFlagUnsup = 2u;
constexpr uint32_t kNfaFlagCancel = 4u;
constexpr uint32_t kNfaFlagLargeFsst = 8u;

static_assert((sizeof(NfaProgramDev) % sizeof(uint32_t)) == 0u,
              "NfaProgramDev must be 4-byte aligned in size");
static_assert((sizeof(NfaRewriteDev) % sizeof(uint32_t)) == 0u,
              "NfaRewriteDev must be 4-byte aligned in size");

struct NfaMeasureMeta {
    uint32_t flags[2]; // flags[0]: any_null; flags[1]: kNfaFlag*
    unsigned long long total_bytes;
};
static_assert(sizeof(NfaMeasureMeta) == 16u, "unexpected NfaMeasureMeta layout");

__device__ __forceinline__ void LoadNfaProgShared(const NfaProgramDev *__restrict__ d_prog,
                                                  NfaProgramDev &s_prog) {
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t kWords = static_cast<uint32_t>(sizeof(NfaProgramDev) / sizeof(uint32_t));
    auto *dst = reinterpret_cast<uint32_t *>(&s_prog);
    const auto *src = reinterpret_cast<const uint32_t *>(d_prog);
    for (uint32_t i = tid; i < kWords; i += kBlockThreads) dst[i] = src[i];
    __syncthreads();
}

__device__ __forceinline__ void LoadNfaProgAndRewShared(const NfaProgramDev *__restrict__ d_prog,
                                                        const NfaRewriteDev *__restrict__ d_rew,
                                                        NfaProgramDev &s_prog,
                                                        NfaRewriteDev &s_rew) {
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t kPW = static_cast<uint32_t>(sizeof(NfaProgramDev) / sizeof(uint32_t));
    constexpr uint32_t kRW = static_cast<uint32_t>(sizeof(NfaRewriteDev) / sizeof(uint32_t));
    auto *dp = reinterpret_cast<uint32_t *>(&s_prog);
    const auto *sp = reinterpret_cast<const uint32_t *>(d_prog);
    for (uint32_t i = tid; i < kPW; i += kBlockThreads) dp[i] = sp[i];
    auto *dr = reinterpret_cast<uint32_t *>(&s_rew);
    const auto *sr = reinterpret_cast<const uint32_t *>(d_rew);
    for (uint32_t i = tid; i < kRW; i += kBlockThreads) dr[i] = sr[i];
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Zero-Host-Roundtrip GPU FSST-to-FLAT Fallback for >4 KB FSST Rows
// ---------------------------------------------------------------------------

__global__ void NfaFsstFlatMeasureKernel(ExtStrInputDev src, uint64_t row_count,
                                         uint32_t *__restrict__ d_row_len,
                                         uint32_t *__restrict__ d_offsets,
                                         uint64_t *__restrict__ d_valid,
                                         uint32_t *__restrict__ d_flags,
                                         unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_seg;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_offsets[0] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_ovf = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                const uint64_t l64 =
                    (sp.is_fsst != 0u) ? ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens)
                                       : static_cast<uint64_t>(sp.len);
                if (l64 > kMaxU32) {
                    l_ovf = 1u;
                } else {
                    out_len = static_cast<uint32_t>(l64);
                    tbytes += l64;
                }
            }
            d_row_len[row] = out_len;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, d_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_ovf != 0u) atomicOr(&d_flags[1], kNfaFlagOvf);
}

__global__ void NfaFsstFlatWriteKernel(ExtStrInputDev src, uint64_t row_count,
                                       const uint32_t *__restrict__ d_offsets,
                                       const uint32_t *__restrict__ d_row_len,
                                       uint8_t *__restrict__ d_data) {
    __shared__ BlockVNativeSegCache s_seg;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        if (row < row_count && d_row_len[row] > 0u) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp) && sp.len > 0u) {
                (void)CopyExtStrRowSpanDev(sp, d_data + d_offsets[row]);
            }
        }
    }
}

struct OwnedFlatStr {
    ScopedDeviceBuf b_data;
    ScopedDeviceBuf b_offs;
    ScopedDeviceBuf b_lens;
    ScopedDeviceBuf b_valid;
    ExtStrInputDev dev{};
    explicit OwnedFlatStr(int32_t d) : b_data(d), b_offs(d), b_lens(d), b_valid(d) {}
};

int32_t MaterializeFsstInputFlatGpu(const ExtStrInputDev &src_fsst, uint64_t rows,
                                    OwnedFlatStr &flat_out, int32_t device_id) {
    const uint64_t valid_words = NumBitmaskWords(rows);
    if (!flat_out.b_offs.Alloc((rows + 1ULL) * sizeof(uint32_t)) ||
        !flat_out.b_lens.Alloc(rows * sizeof(uint32_t)) ||
        !flat_out.b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    const size_t scan_count = static_cast<size_t>(rows);
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_temp,
                                                    static_cast<const uint32_t *>(nullptr),
                                                    static_cast<uint32_t *>(nullptr), scan_count,
                                                    nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, scan_temp, 1u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<NfaMeasureMeta>(1u);
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    auto *d_offs = flat_out.b_offs.As<uint32_t>();
    auto *d_lens = flat_out.b_lens.As<uint32_t>();
    auto *d_valid = flat_out.b_valid.As<uint64_t>();
    const uint32_t grid = GridBlocksFor(rows);

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    NfaFsstFlatMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
        src_fsst, rows, d_lens, d_offs, d_valid, d_meta->flags, &d_meta->total_bytes);
    size_t exec_temp = temp_alloc;
    auto *hm = reinterpret_cast<NfaMeasureMeta *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(d_temp, exec_temp, d_lens, d_offs + 1,
                                                    scan_count, stream)) ||
        HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    const uint8_t any_null = (hm->flags[0] != 0u) ? 1u : 0u;
    if ((hm->flags[1] & kNfaFlagOvf) != 0u || total_bytes > kMaxExtOutBytes) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    if (total_bytes > 0ULL) {
        if (!flat_out.b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        NfaFsstFlatWriteKernel<<<grid, kBlockThreads, 0, stream>>>(
            src_fsst, rows, d_offs, d_lens, flat_out.b_data.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }

    flat_out.dev = ExtStrInputDev{};
    flat_out.dev.kind = kInFlat;
    flat_out.dev.row_count = rows;
    flat_out.dev.byte_count = total_bytes;
    flat_out.dev.d_bytes = flat_out.b_data.As<uint8_t>();
    flat_out.dev.d_offsets = d_offs;
    flat_out.dev.d_lengths = d_lens;
    flat_out.dev.d_valid_bits = (any_null != 0u) ? d_valid : nullptr;
    flat_out.dev.row_offset = 0ULL;
    return TENZZA_STRING_OK;
}

// ---------------------------------------------------------------------------
// 1. Mode 0 / 1: REGEXP_MATCHES & REGEXP_FULL_MATCH Kernels (FLAT BOOL)
// ---------------------------------------------------------------------------

__global__ void NfaBoolGlobalDictEntryKernel(const uint8_t *__restrict__ d_dict_bytes,
                                             const uint32_t *__restrict__ d_dict_off,
                                             const uint32_t *__restrict__ d_dict_len,
                                             uint32_t num_unique,
                                             const NfaProgramDev *__restrict__ d_prog,
                                             const volatile uint32_t *__restrict__ d_abort_flag,
                                             uint8_t *__restrict__ d_epred,
                                             uint32_t *__restrict__ d_cancel_flag) {
    __shared__ NfaProgramDev s_prog;
    __shared__ uint32_t s_cancel;
    LoadNfaProgShared(d_prog, s_prog);

    const uint32_t tid = threadIdx.x;
    const uint64_t total_entries = static_cast<uint64_t>(num_unique) + 1ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t iter = 0u;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < total_entries;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            if (tid == 0u) atomicOr(d_cancel_flag, kNfaFlagCancel);
            break;
        }
        const uint64_t code = br + tid;
        if (code < total_entries) {
            const uint8_t *p = (code == 0ULL) ? nullptr : (d_dict_bytes + d_dict_off[code]);
            const uint32_t len = (code == 0ULL) ? 0u : d_dict_len[code];
            d_epred[code] = EvalNfaBoolDev(s_prog, p, len) ? 1u : 0u;
        }
    }
}

__global__ void NfaBoolGlobalDictBroadcastKernel(const uint32_t *__restrict__ d_row_codes,
                                                 uint64_t row_offset, uint64_t row_count,
                                                 uint32_t num_unique,
                                                 const uint8_t *__restrict__ d_epred,
                                                 uint8_t *__restrict__ dst_bool,
                                                 uint64_t *__restrict__ dst_valid,
                                                 uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint32_t code = d_row_codes[row_offset + row];
            if (code == 0xFFFFFFFFu) {
                l_null = 1u;
                dst_bool[row] = 0u;
            } else {
                vf = 1u;
                dst_bool[row] = (code <= num_unique) ? d_epred[code] : d_epred[0];
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
}

template <bool HasFsst>
__global__ void NfaBoolRowKernel(ExtStrInputDev src, const NfaProgramDev *__restrict__ d_prog,
                                 const volatile uint32_t *__restrict__ d_abort_flag,
                                 uint64_t row_count, uint8_t *__restrict__ dst_bool,
                                 uint64_t *__restrict__ dst_valid,
                                 uint32_t *__restrict__ d_flags) {
    __shared__ NfaProgramDev s_prog;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;
    LoadNfaProgShared(d_prog, s_prog);

    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            l_err |= kNfaFlagCancel;
            break;
        }

        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                l_null = 1u;
                dst_bool[row] = 0u;
            } else {
                vf = 1u;
                if constexpr (HasFsst) {
                    if (sp.is_fsst != 0u) {
                        const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                        if (dlen > kNfaFsstStackBytes) {
                            l_err |= kNfaFlagLargeFsst;
                            dst_bool[row] = 0u;
                        } else {
                            uint8_t dec_buf[kNfaFsstStackBytes];
                            const uint32_t dec_n = tenzza::tl::FsstDecompressTo(
                                sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                            dst_bool[row] = EvalNfaBoolDev(s_prog, dec_buf, dec_n) ? 1u : 0u;
                        }
                    } else {
                        dst_bool[row] = EvalNfaBoolDev(s_prog, sp.ptr, sp.len) ? 1u : 0u;
                    }
                } else {
                    dst_bool[row] = EvalNfaBoolDev(s_prog, sp.ptr, sp.len) ? 1u : 0u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }

    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
}

// ---------------------------------------------------------------------------
// 2. Mode 2: REGEXP_EXTRACT 2-Pass Kernels (FLAT VARCHAR)
// ---------------------------------------------------------------------------

template <bool HasFsst>
__global__ void NfaExtractPass1Kernel(ExtStrInputDev src, const NfaProgramDev *__restrict__ d_prog,
                                      uint8_t empty_group_fast,
                                      const volatile uint32_t *__restrict__ d_abort_flag,
                                      uint64_t row_count, uint32_t *__restrict__ d_rel_off,
                                      uint32_t *__restrict__ d_row_len,
                                      uint32_t *__restrict__ dst_offsets,
                                      uint64_t *__restrict__ dst_valid,
                                      uint32_t *__restrict__ d_flags,
                                      unsigned long long *__restrict__ d_total_bytes) {
    __shared__ NfaProgramDev s_prog;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;
    if (empty_group_fast == 0u) LoadNfaProgShared(d_prog, s_prog);

    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t tbytes = 0ULL;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint32_t cap_base =
        (empty_group_fast == 0u) ? (static_cast<uint32_t>(s_prog.extract_slot_pair) * 2u) : 0u;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            l_err |= kNfaFlagCancel;
            break;
        }

        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel_off = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                if (empty_group_fast == 0u) {
                    int32_t cap[4];
                    bool ovf = false;
                    bool found = false;
                    if constexpr (HasFsst) {
                        if (sp.is_fsst != 0u) {
                            const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                            if (dlen > kNfaFsstStackBytes) {
                                l_err |= kNfaFlagLargeFsst;
                            } else {
                                uint8_t dec_buf[kNfaFsstStackBytes];
                                const uint32_t dec_n = tenzza::tl::FsstDecompressTo(
                                    sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                                found = EvalNfaPikeFindDev<4u, 128u>(s_prog, dec_buf, dec_n, 0u,
                                                                     cap, ovf);
                            }
                        } else {
                            found = EvalNfaPikeFindDev<4u, 128u>(s_prog, sp.ptr, sp.len, 0u, cap,
                                                                 ovf);
                        }
                    } else {
                        found = EvalNfaPikeFindDev<4u, 128u>(s_prog, sp.ptr, sp.len, 0u, cap, ovf);
                    }
                    if (ovf) {
                        l_err |= kNfaFlagUnsup;
                    } else if (found && cap[cap_base] >= 0 && cap[cap_base + 1u] >= cap[cap_base]) {
                        rel_off = static_cast<uint32_t>(cap[cap_base]);
                        out_len = static_cast<uint32_t>(cap[cap_base + 1u] - cap[cap_base]);
                        tbytes += static_cast<uint64_t>(out_len);
                    }
                }
            }
            d_rel_off[row] = rel_off;
            d_row_len[row] = out_len;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }

    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
}

__global__ void NfaExtractPass2Kernel(ExtStrInputDev src,
                                      const uint32_t *__restrict__ d_rel_off,
                                      const uint32_t *__restrict__ d_offsets,
                                      const uint32_t *__restrict__ d_row_len,
                                      const volatile uint32_t *__restrict__ d_abort_flag,
                                      uint64_t row_count, uint8_t *__restrict__ dst_data,
                                      uint32_t *__restrict__ d_cancel_flag) {
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;
    const uint32_t tid = threadIdx.x;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            if (tid == 0u) atomicOr(d_cancel_flag, kNfaFlagCancel);
            break;
        }
        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        if (row < row_count) {
            const uint32_t slen = d_row_len[row];
            if (slen > 0u) {
                ExtStrRowRawOrFsst sp{};
                if (ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                    uint8_t *dp = dst_data + d_offsets[row];
                    const uint32_t rel_off = d_rel_off[row];
                    if (sp.is_fsst != 0u) {
                        ExtFsstDecodeSliceTo(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, rel_off,
                                             slen, dp);
                    } else if (sp.ptr != nullptr) {
                        CopyBytesSimple(dp, sp.ptr + rel_off, slen);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Mode 3: REGEXP_REPLACE 2-Pass Kernels (FLAT VARCHAR) & Fused Length Mode
// ---------------------------------------------------------------------------

template <bool HasFsst, uint32_t MaxSlots, uint32_t MaxThreads>
__global__ void NfaReplacePass1Kernel(ExtStrInputDev src, const NfaProgramDev *__restrict__ d_prog,
                                      const NfaRewriteDev *__restrict__ d_rew,
                                      const volatile uint32_t *__restrict__ d_abort_flag,
                                      uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                      uint32_t *__restrict__ dst_offsets,
                                      uint64_t *__restrict__ dst_valid,
                                      uint32_t *__restrict__ d_flags,
                                      unsigned long long *__restrict__ d_total_bytes) {
    __shared__ NfaProgramDev s_prog;
    __shared__ NfaRewriteDev s_rew;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;
    LoadNfaProgAndRewShared(d_prog, d_rew, s_prog, s_rew);

    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t tbytes = 0ULL;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            l_err |= kNfaFlagCancel;
            break;
        }

        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                uint64_t len64 = 0ULL;
                bool unsup = false;
                bool ok = true;
                if constexpr (HasFsst) {
                    if (sp.is_fsst != 0u) {
                        const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                        if (dlen > kNfaFsstStackBytes) {
                            l_err |= kNfaFlagLargeFsst;
                            ok = false;
                        } else {
                            uint8_t dec_buf[kNfaFsstStackBytes];
                            const uint32_t dec_n = tenzza::tl::FsstDecompressTo(
                                sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                            ok = EvalNfaReplaceCoreDev<false, false, MaxSlots, MaxThreads>(
                                s_prog, s_rew, dec_buf, dec_n, nullptr, len64, unsup);
                        }
                    } else {
                        ok = EvalNfaReplaceCoreDev<false, false, MaxSlots, MaxThreads>(
                            s_prog, s_rew, sp.ptr, sp.len, nullptr, len64, unsup);
                    }
                } else {
                    ok = EvalNfaReplaceCoreDev<false, false, MaxSlots, MaxThreads>(
                        s_prog, s_rew, sp.ptr, sp.len, nullptr, len64, unsup);
                }
                if (unsup) {
                    l_err |= kNfaFlagUnsup;
                } else if (ok) {
                    if (len64 > kMaxU32) {
                        l_err |= kNfaFlagOvf;
                    } else {
                        out_len = static_cast<uint32_t>(len64);
                        tbytes += len64;
                    }
                }
            }
            d_row_len[row] = out_len;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }

    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
}

template <bool HasFsst, uint32_t MaxSlots, uint32_t MaxThreads>
__global__ void NfaReplacePass2Kernel(ExtStrInputDev src, const NfaProgramDev *__restrict__ d_prog,
                                      const NfaRewriteDev *__restrict__ d_rew,
                                      const volatile uint32_t *__restrict__ d_abort_flag,
                                      const uint32_t *__restrict__ d_offsets,
                                      const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                      uint8_t *__restrict__ dst_data,
                                      uint32_t *__restrict__ d_cancel_flag) {
    __shared__ NfaProgramDev s_prog;
    __shared__ NfaRewriteDev s_rew;
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;
    LoadNfaProgAndRewShared(d_prog, d_rew, s_prog, s_rew);

    const uint32_t tid = threadIdx.x;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            if (tid == 0u) atomicOr(d_cancel_flag, kNfaFlagCancel);
            break;
        }

        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        if (row < row_count && d_row_len[row] > 0u) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                uint8_t *dp = dst_data + d_offsets[row];
                uint64_t written = 0ULL;
                bool unsup = false;
                if constexpr (HasFsst) {
                    if (sp.is_fsst != 0u) {
                        uint8_t dec_buf[kNfaFsstStackBytes];
                        const uint32_t dec_n = tenzza::tl::FsstDecompressTo(
                            sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                        (void)EvalNfaReplaceCoreDev<true, false, MaxSlots, MaxThreads>(
                            s_prog, s_rew, dec_buf, dec_n, dp, written, unsup);
                    } else {
                        (void)EvalNfaReplaceCoreDev<true, false, MaxSlots, MaxThreads>(
                            s_prog, s_rew, sp.ptr, sp.len, dp, written, unsup);
                    }
                } else {
                    (void)EvalNfaReplaceCoreDev<true, false, MaxSlots, MaxThreads>(
                        s_prog, s_rew, sp.ptr, sp.len, dp, written, unsup);
                }
            }
        }
    }
}

template <bool HasFsst, bool CountUtf8, uint32_t MaxSlots, uint32_t MaxThreads>
__global__ void NfaReplaceLenKernel(ExtStrInputDev src, const NfaProgramDev *__restrict__ d_prog,
                                    const NfaRewriteDev *__restrict__ d_rew,
                                    const volatile uint32_t *__restrict__ d_abort_flag,
                                    uint64_t row_count, int64_t *__restrict__ dst_i64,
                                    uint64_t *__restrict__ dst_valid,
                                    uint32_t *__restrict__ d_flags) {
    __shared__ NfaProgramDev s_prog;
    __shared__ NfaRewriteDev s_rew;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;
    LoadNfaProgAndRewShared(d_prog, d_rew, s_prog, s_rew);

    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            l_err |= kNfaFlagCancel;
            break;
        }
        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                l_null = 1u;
                dst_i64[row] = 0LL;
            } else {
                vf = 1u;
                uint64_t val64 = 0ULL;
                bool unsup = false;
                bool ok = true;
                if constexpr (HasFsst) {
                    if (sp.is_fsst != 0u) {
                        const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                        if (dlen > kNfaFsstStackBytes) {
                            l_err |= kNfaFlagLargeFsst;
                            ok = false;
                        } else {
                            uint8_t dec_buf[kNfaFsstStackBytes];
                            const uint32_t dec_n = tenzza::tl::FsstDecompressTo(
                                sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                            ok = EvalNfaReplaceCoreDev<false, CountUtf8, MaxSlots, MaxThreads>(
                                s_prog, s_rew, dec_buf, dec_n, nullptr, val64, unsup);
                        }
                    } else {
                        ok = EvalNfaReplaceCoreDev<false, CountUtf8, MaxSlots, MaxThreads>(
                            s_prog, s_rew, sp.ptr, sp.len, nullptr, val64, unsup);
                    }
                } else {
                    ok = EvalNfaReplaceCoreDev<false, CountUtf8, MaxSlots, MaxThreads>(
                        s_prog, s_rew, sp.ptr, sp.len, nullptr, val64, unsup);
                }
                if (unsup) {
                    l_err |= kNfaFlagUnsup;
                    dst_i64[row] = 0LL;
                } else {
                    dst_i64[row] = ok ? static_cast<int64_t>(val64) : 0LL;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
}

// ---------------------------------------------------------------------------
// Host Dispatch Helpers
// ---------------------------------------------------------------------------

int32_t DispatchNfaBool(const ExtStrInputDev &src_dev,
                        const std::shared_ptr<GpuVarcharDictCol> &vdict_opt,
                        const NfaProgramDev &h_prog, uint64_t rows, TenzzaColumnView *dst_out,
                        int32_t device_id, bool &need_flat_fsst_out) {
    need_flat_fsst_out = false;
    const uint64_t valid_words = NumBitmaskWords(rows);
    ScopedDeviceBuf b_data(device_id);
    ScopedDeviceBuf b_valid(device_id);
    if (!b_data.Alloc(rows * sizeof(uint8_t)) || !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    const bool use_global_dict = (vdict_opt != nullptr && src_dev.kind == kInGlobalDict);
    const size_t dict_entries =
        use_global_dict ? (static_cast<size_t>(vdict_opt->num_unique) + 1u) : 0u;

    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, 1u, sizeof(NfaProgramDev)) ||
        (use_global_dict && !AddAligned(need, dict_entries, sizeof(uint8_t)))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    NfaProgramDev *d_prog = ba.Alloc<NfaProgramDev>(1u);
    uint8_t *d_epred = use_global_dict ? ba.Alloc<uint8_t>(dict_entries) : nullptr;
    if (!d_flags || !d_prog || (use_global_dict && !d_epred)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();
    const uint32_t grid = GridBlocksFor(rows);
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice,
                               stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    if (use_global_dict) {
        NfaBoolGlobalDictEntryKernel<<<GridBlocksFor(dict_entries), kBlockThreads, 0, stream>>>(
            vdict_opt->d_dict_bytes, vdict_opt->d_dict_off, vdict_opt->d_dict_len,
            vdict_opt->num_unique, d_prog, d_abort, d_epred, &d_flags[1]);
        NfaBoolGlobalDictBroadcastKernel<<<grid, kBlockThreads, 0, stream>>>(
            vdict_opt->d_row_codes, src_dev.row_offset, rows, vdict_opt->num_unique, d_epred,
            b_data.As<uint8_t>(), b_valid.As<uint64_t>(), d_flags);
    } else if (src_dev.kind == kInVNativeFsst) {
        NfaBoolRowKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, d_abort, rows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(), d_flags);
    } else {
        NfaBoolRowKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, d_abort, rows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(), d_flags);
    }

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    if ((h_flags[1] & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
        return TENZZA_ERR_CANCELLED;
    }
    if ((h_flags[1] & kNfaFlagLargeFsst) != 0u) {
        need_flat_fsst_out = true;
        return TENZZA_STRING_OK;
    }
    if ((h_flags[1] & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    dst_out->d_data = b_data.Release();
    if (h_flags[0] != 0u) {
        dst_out->d_valid_bits = b_valid.As<uint64_t>();
        (void)b_valid.Release();
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = rows;
    dst_out->byte_count = rows;
    return TENZZA_STRING_OK;
}

int32_t DispatchNfaExtract(const ExtStrInputDev &src_dev, const NfaProgramDev &h_prog,
                           uint8_t empty_group_fast, uint64_t rows, TenzzaColumnView *dst_out,
                           int32_t device_id, bool &need_flat_fsst_out) {
    need_flat_fsst_out = false;
    const uint64_t valid_words = NumBitmaskWords(rows);
    ScopedDeviceBuf b_offsets(device_id);
    ScopedDeviceBuf b_lengths(device_id);
    ScopedDeviceBuf b_valid(device_id);
    ScopedDeviceBuf b_data(device_id);
    if (!b_offsets.Alloc((rows + 1ULL) * sizeof(uint32_t)) ||
        !b_lengths.Alloc(rows * sizeof(uint32_t)) ||
        !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    const size_t scan_count = static_cast<size_t>(rows);
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_temp,
                                                    static_cast<const uint32_t *>(nullptr),
                                                    static_cast<uint32_t *>(nullptr), scan_count,
                                                    nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, 1u, sizeof(NfaProgramDev)) ||
        !AddAligned(need, static_cast<size_t>(rows), sizeof(uint32_t)) ||
        !AddAligned(need, scan_temp, 1u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<NfaMeasureMeta>(1u);
    uint32_t *d_cancel = ba.Alloc<uint32_t>(1u);
    NfaProgramDev *d_prog = ba.Alloc<NfaProgramDev>(1u);
    uint32_t *d_rel_off = ba.Alloc<uint32_t>(static_cast<size_t>(rows));
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || !d_cancel || !d_prog || !d_rel_off || !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    auto *d_row_len = b_lengths.As<uint32_t>();
    auto *d_offsets = b_offsets.As<uint32_t>();
    auto *d_valid = b_valid.As<uint64_t>();
    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();
    const uint32_t grid = GridBlocksFor(rows);

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
        HipFail(hipMemsetAsync(d_cancel, 0, sizeof(uint32_t), stream)) ||
        (empty_group_fast == 0u &&
         HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice,
                                stream)))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    if (src_dev.kind == kInVNativeFsst) {
        NfaExtractPass1Kernel<true><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, empty_group_fast, d_abort, rows, d_rel_off, d_row_len, d_offsets,
            d_valid, d_meta->flags, &d_meta->total_bytes);
    } else {
        NfaExtractPass1Kernel<false><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, empty_group_fast, d_abort, rows, d_rel_off, d_row_len, d_offsets,
            d_valid, d_meta->flags, &d_meta->total_bytes);
    }

    size_t exec_temp = temp_alloc;
    auto *hm = reinterpret_cast<NfaMeasureMeta *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(d_temp, exec_temp, d_row_len, d_offsets + 1,
                                                    scan_count, stream)) ||
        HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    const uint8_t any_null = (hm->flags[0] != 0u) ? 1u : 0u;
    const uint32_t err_flags = hm->flags[1];
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);

    if ((err_flags & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
        return TENZZA_ERR_CANCELLED;
    }
    if ((err_flags & kNfaFlagLargeFsst) != 0u) {
        need_flat_fsst_out = true;
        return TENZZA_STRING_OK;
    }
    if ((err_flags & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if ((err_flags & kNfaFlagOvf) != 0u || total_bytes > kMaxExtOutBytes) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        NfaExtractPass2Kernel<<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_rel_off, d_offsets, d_row_len, d_abort, rows, b_data.As<uint8_t>(),
            d_cancel);
        auto *h_cancel = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_cancel, d_cancel, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if (*h_cancel != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
            return TENZZA_ERR_CANCELLED;
        }
    }

    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_lengths.Release());
    if (any_null != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = rows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

template <uint32_t MaxSlots, uint32_t MaxThreads>
int32_t DispatchNfaReplaceTyped(const ExtStrInputDev &src_dev, const NfaProgramDev &h_prog,
                                const NfaRewriteDev &h_rew, uint32_t replace_out_mode,
                                uint64_t rows, TenzzaColumnView *dst_out, int32_t device_id,
                                bool &need_flat_fsst_out) {
    need_flat_fsst_out = false;
    const uint64_t valid_words = NumBitmaskWords(rows);
    const uint32_t grid = GridBlocksFor(rows);
    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();
    const bool has_fsst = (src_dev.kind == kInVNativeFsst);

    if (replace_out_mode == TENZZA_RXREP_OUT_LENGTH_UTF8 ||
        replace_out_mode == TENZZA_RXREP_OUT_LENGTH_BYTES) {
        ScopedDeviceBuf b_i64(device_id);
        ScopedDeviceBuf b_valid(device_id);
        if (!b_i64.Alloc(rows * sizeof(int64_t)) ||
            !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        size_t need = kScratchAlign * 2u;
        if (!AddAligned(need, 1u, sizeof(NfaProgramDev)) ||
            !AddAligned(need, 1u, sizeof(NfaRewriteDev))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        DefaultStreamFence fence;
        auto sc =
            tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
        NfaProgramDev *d_prog = ba.Alloc<NfaProgramDev>(1u);
        NfaRewriteDev *d_rew = ba.Alloc<NfaRewriteDev>(1u);
        if (!d_flags || !d_prog || !d_rew) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
            HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice,
                                   stream)) ||
            HipFail(hipMemcpyAsync(d_rew, &h_rew, sizeof(NfaRewriteDev), hipMemcpyHostToDevice,
                                   stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const bool count_utf8 = (replace_out_mode == TENZZA_RXREP_OUT_LENGTH_UTF8);
        if (has_fsst && count_utf8) {
            NfaReplaceLenKernel<true, true, MaxSlots, MaxThreads>
                <<<grid, kBlockThreads, 0, stream>>>(src_dev, d_prog, d_rew, d_abort, rows,
                                                     b_i64.As<int64_t>(), b_valid.As<uint64_t>(),
                                                     d_flags);
        } else if (has_fsst) {
            NfaReplaceLenKernel<true, false, MaxSlots, MaxThreads>
                <<<grid, kBlockThreads, 0, stream>>>(src_dev, d_prog, d_rew, d_abort, rows,
                                                     b_i64.As<int64_t>(), b_valid.As<uint64_t>(),
                                                     d_flags);
        } else if (count_utf8) {
            NfaReplaceLenKernel<false, true, MaxSlots, MaxThreads>
                <<<grid, kBlockThreads, 0, stream>>>(src_dev, d_prog, d_rew, d_abort, rows,
                                                     b_i64.As<int64_t>(), b_valid.As<uint64_t>(),
                                                     d_flags);
        } else {
            NfaReplaceLenKernel<false, false, MaxSlots, MaxThreads>
                <<<grid, kBlockThreads, 0, stream>>>(src_dev, d_prog, d_rew, d_abort, rows,
                                                     b_i64.As<int64_t>(), b_valid.As<uint64_t>(),
                                                     d_flags);
        }

        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if ((h_flags[1] & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
            return TENZZA_ERR_CANCELLED;
        }
        if ((h_flags[1] & kNfaFlagLargeFsst) != 0u) {
            need_flat_fsst_out = true;
            return TENZZA_STRING_OK;
        }
        if ((h_flags[1] & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

        dst_out->d_data = b_i64.Release();
        if (h_flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        } else {
            dst_out->d_valid_bits = nullptr;
            dst_out->has_nulls = 0u;
        }
        dst_out->row_count = rows;
        dst_out->byte_count = rows * sizeof(int64_t);
        return TENZZA_STRING_OK;
    }

    // Standard FLAT VARCHAR 2-pass REPLACE.
    ScopedDeviceBuf b_offsets(device_id);
    ScopedDeviceBuf b_lengths(device_id);
    ScopedDeviceBuf b_valid(device_id);
    ScopedDeviceBuf b_data(device_id);
    if (!b_offsets.Alloc((rows + 1ULL) * sizeof(uint32_t)) ||
        !b_lengths.Alloc(rows * sizeof(uint32_t)) ||
        !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    const size_t scan_count = static_cast<size_t>(rows);
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_temp,
                                                    static_cast<const uint32_t *>(nullptr),
                                                    static_cast<uint32_t *>(nullptr), scan_count,
                                                    nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, 1u, sizeof(NfaProgramDev)) ||
        !AddAligned(need, 1u, sizeof(NfaRewriteDev)) || !AddAligned(need, scan_temp, 1u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<NfaMeasureMeta>(1u);
    uint32_t *d_cancel = ba.Alloc<uint32_t>(1u);
    NfaProgramDev *d_prog = ba.Alloc<NfaProgramDev>(1u);
    NfaRewriteDev *d_rew = ba.Alloc<NfaRewriteDev>(1u);
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || !d_cancel || !d_prog || !d_rew || !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    auto *d_row_len = b_lengths.As<uint32_t>();
    auto *d_offsets = b_offsets.As<uint32_t>();
    auto *d_valid = b_valid.As<uint64_t>();

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
        HipFail(hipMemsetAsync(d_cancel, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice,
                               stream)) ||
        HipFail(hipMemcpyAsync(d_rew, &h_rew, sizeof(NfaRewriteDev), hipMemcpyHostToDevice,
                               stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    if (has_fsst) {
        NfaReplacePass1Kernel<true, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, d_rew, d_abort, rows, d_row_len, d_offsets, d_valid, d_meta->flags,
            &d_meta->total_bytes);
    } else {
        NfaReplacePass1Kernel<false, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, d_rew, d_abort, rows, d_row_len, d_offsets, d_valid, d_meta->flags,
            &d_meta->total_bytes);
    }

    size_t exec_temp = temp_alloc;
    auto *hm = reinterpret_cast<NfaMeasureMeta *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(d_temp, exec_temp, d_row_len, d_offsets + 1,
                                                    scan_count, stream)) ||
        HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    const uint8_t any_null = (hm->flags[0] != 0u) ? 1u : 0u;
    const uint32_t err_flags = hm->flags[1];
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);

    if ((err_flags & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
        return TENZZA_ERR_CANCELLED;
    }
    if ((err_flags & kNfaFlagLargeFsst) != 0u) {
        need_flat_fsst_out = true;
        return TENZZA_STRING_OK;
    }
    if ((err_flags & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if ((err_flags & kNfaFlagOvf) != 0u || total_bytes > kMaxExtOutBytes) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (has_fsst) {
            NfaReplacePass2Kernel<true, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, d_rew, d_abort, d_offsets, d_row_len, rows, b_data.As<uint8_t>(),
                d_cancel);
        } else {
            NfaReplacePass2Kernel<false, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, d_rew, d_abort, d_offsets, d_row_len, rows, b_data.As<uint8_t>(),
                d_cancel);
        }
        auto *h_cancel = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_cancel, d_cancel, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if (*h_cancel != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
            return TENZZA_ERR_CANCELLED;
        }
    }

    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_lengths.Release());
    if (any_null != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = rows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

int32_t DispatchNfaReplace(const ExtStrInputDev &src_dev, const NfaProgramDev &h_prog,
                           const NfaRewriteDev &h_rew, uint32_t replace_out_mode, uint64_t rows,
                           TenzzaColumnView *dst_out, int32_t device_id,
                           bool &need_flat_fsst_out) {
    if (h_rew.num_cap_pairs <= 1u) {
        return DispatchNfaReplaceTyped<2u, 128u>(src_dev, h_prog, h_rew, replace_out_mode, rows,
                                                 dst_out, device_id, need_flat_fsst_out);
    }
    if (h_rew.num_cap_pairs <= 4u) {
        return DispatchNfaReplaceTyped<8u, 128u>(src_dev, h_prog, h_rew, replace_out_mode, rows,
                                                 dst_out, device_id, need_flat_fsst_out);
    }
    return DispatchNfaReplaceTyped<20u, 96u>(src_dev, h_prog, h_rew, replace_out_mode, rows,
                                             dst_out, device_id, need_flat_fsst_out);
}

} // namespace

int32_t EvalRegexNfaInternal(const TenzzaColumnView *src_col, const TenzzaRegexNfaSpec *spec,
                             uint64_t slice_row_offset, uint64_t slice_row_count,
                             uint32_t replace_out_mode, TenzzaColumnView *dst_out,
                             int32_t device_id) {
    if (!dst_out) return TENZZA_STRING_ERR_INVALID_ARG;
    if (!src_col || !spec) {
        ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    int32_t out_dtype = TENZZA_DTYPE_BOOL;
    if (spec->op_mode == TENZZA_REGEX_NFA_EXTRACT) {
        out_dtype = TENZZA_DTYPE_VARCHAR;
    } else if (spec->op_mode == TENZZA_REGEX_NFA_REPLACE) {
        out_dtype = (replace_out_mode == TENZZA_RXREP_OUT_VARCHAR) ? TENZZA_DTYPE_VARCHAR
                                                                   : TENZZA_DTYPE_I64;
    }
    ResetOutView(dst_out, out_dtype);

    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

    NfaProgramDev h_prog{};
    NfaRewriteDev h_rew{};
    const int32_t crc = CompileNfaSpecHost(*spec, h_prog, h_rew);
    if (crc != TENZZA_STRING_OK) return crc;

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative_opt;
    std::shared_ptr<GpuVarcharDictCol> vdict_opt;
    ExtStrInputDev src_dev{};
    const int32_t rrc = ResolveStringInput(*src_col, src_dev, pinned, &vnative_opt, &vdict_opt);
    if (rrc != TENZZA_STRING_OK) return rrc;

    uint64_t rows = 0ULL;
    const int32_t sl_rc =
        ApplySliceToExtStrInput(src_dev, slice_row_offset, slice_row_count, rows);
    if (sl_rc != TENZZA_STRING_OK) return sl_rc;

    if (rows == 0ULL) return TENZZA_STRING_OK;
    if (rows >= std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    const uint8_t empty_group_fast =
        (spec->op_mode == TENZZA_REGEX_NFA_EXTRACT &&
         static_cast<uint32_t>(spec->extract_group_idx) > h_prog.num_groups)
            ? 1u
            : 0u;

    auto run_once = [&](const ExtStrInputDev &cur_src,
                        const std::shared_ptr<GpuVarcharDictCol> &cur_dict,
                        bool &need_flat) -> int32_t {
        if (spec->op_mode == TENZZA_REGEX_NFA_MATCHES ||
            spec->op_mode == TENZZA_REGEX_NFA_FULL_MATCH) {
            return DispatchNfaBool(cur_src, cur_dict, h_prog, rows, dst_out, device_id, need_flat);
        }
        if (spec->op_mode == TENZZA_REGEX_NFA_EXTRACT) {
            return DispatchNfaExtract(cur_src, h_prog, empty_group_fast, rows, dst_out, device_id,
                                      need_flat);
        }
        return DispatchNfaReplace(cur_src, h_prog, h_rew, replace_out_mode, rows, dst_out,
                                  device_id, need_flat);
    };

    bool need_flat_fsst = false;
    int32_t rc = run_once(src_dev, vdict_opt, need_flat_fsst);
    if (rc == TENZZA_STRING_OK && need_flat_fsst) {
        OwnedFlatStr flat_tmp(device_id);
        const int32_t mrc = MaterializeFsstInputFlatGpu(src_dev, rows, flat_tmp, device_id);
        if (mrc != TENZZA_STRING_OK) return mrc;
        bool ignored = false;
        std::shared_ptr<GpuVarcharDictCol> no_dict;
        rc = run_once(flat_tmp.dev, no_dict, ignored);
    }
    return rc;
}

} // namespace tenzza::string::nfa

extern "C" {

int32_t tenzza_string_regex_nfa_validate(const char *h_pattern, uint32_t pattern_len,
                                         const char *h_rewrite_or_null, uint32_t rewrite_len,
                                         const char *h_options_or_null, uint32_t options_len,
                                         uint8_t op_mode, int32_t group_idx) {
    TenzzaRegexNfaSpec spec{};
    spec.op_mode = op_mode;
    spec.extract_group_idx = group_idx;
    spec.pattern_len = pattern_len;
    spec.h_pattern = h_pattern;
    spec.h_rewrite_or_null = h_rewrite_or_null;
    spec.rewrite_len = rewrite_len;
    spec.options_len = options_len;
    spec.h_options_or_null = h_options_or_null;

    tenzza::string::nfa::NfaProgramDev prog{};
    tenzza::string::nfa::NfaRewriteDev rew{};
    return tenzza::string::nfa::CompileNfaSpecHost(spec, prog, rew);
}

int32_t tenzza_string_regex_nfa_eval(const TenzzaColumnView *src_col,
                                     const TenzzaRegexNfaSpec *spec, TenzzaColumnView *dst_out,
                                     int32_t device_id) {
    return tenzza::string::nfa::EvalRegexNfaInternal(src_col, spec, 0ULL, 0ULL,
                                                     TENZZA_RXREP_OUT_VARCHAR, dst_out, device_id);
}

} // extern "C"
