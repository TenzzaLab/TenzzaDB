// SPDX-License-Identifier: Apache-2.0
// Unified Tier-1 General GPU NFA Regex Operator (MATCHES, FULL_MATCH, EXTRACT, REPLACE).
// Combines host-compiled <=256-state NFA bytecode, automatic SWAR literal prefiltering,
// 256-bit register-only Thompson NFA (for bool predicates), and leftmost-first bounded-state
// PikeVM with Save capture slots (\0..\9) and 2-pass GPU materialization for EXTRACT/REPLACE.
// Consumes FLAT, VARCHAR_NATIVE_REF (incl. FSST), VARCHAR_DICT_REF, and VARCHAR_DICT_TRANSIENT
// directly on GPU with cooperative cancellation checkpoints.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "string/regex_nfa.hpp"
#include "string/regex_nfa_kernels.hpp"
#include "runtime/prim_compat.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::string::nfa {
namespace {

using namespace tenzza::string::ext;
using namespace tenzza::string::nfa::detail;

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

inline int32_t RunNfaBoolDictOvfSpillover(const DictPushdownDev &dp,
                                          const NfaProgramDev *d_prog,
                                          const volatile uint32_t *d_abort, uint32_t ovf_n,
                                          uint8_t *d_evals, uint8_t *d_estate, int32_t device_id,
                                          hipStream_t stream) {
    ScopedDeviceBuf b_eids(device_id), b_lens(device_id), b_pos(device_id), b_offs(device_id),
        b_buf(device_id);
    StreamSyncGuard guard(stream);
    if (!b_eids.Alloc(static_cast<uint64_t>(ovf_n) * sizeof(uint32_t)) ||
        !b_lens.Alloc(static_cast<uint64_t>(ovf_n) * sizeof(uint32_t)) ||
        !b_pos.Alloc(sizeof(uint32_t))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(b_pos.ptr, 0, sizeof(uint32_t), stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    DictCollectOvfEidsKernel<0><<<GridBlocksFor(dp.total_entries), kBlockThreads, 0, stream>>>(
        dp, d_estate, b_eids.As<uint32_t>(), b_lens.As<uint32_t>(), b_pos.As<uint32_t>(), ovf_n);
    std::vector<uint32_t> h_lens(ovf_n, 0u);
    uint32_t h_got = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_lens.data(), b_lens.ptr, static_cast<size_t>(ovf_n) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(&h_got, b_pos.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    guard.dirty = false;
    const uint32_t eff_n = (h_got < ovf_n) ? h_got : ovf_n;
    struct OvfBatch { uint32_t lo, cnt; uint64_t bytes; };
    std::vector<OvfBatch> batches;
    uint64_t max_b = 0ULL;
    uint32_t max_c = 0u;
    for (uint32_t i = 0u; i < eff_n;) {
        uint32_t j = i;
        uint64_t acc = 0ULL;
        while (j < eff_n) {
            const uint32_t L = (h_lens[j] == 0xFFFFFFFFu) ? 0u : h_lens[j];
            if (j > i && acc + L > kDictOvfBatchMaxBytes) break;
            acc += L; ++j;
        }
        const uint32_t cnt = j - i;
        batches.push_back(OvfBatch{i, cnt, acc});
        if (acc > max_b) max_b = acc;
        if (cnt > max_c) max_c = cnt;
        i = j;
    }
    if (max_c == 0u) return TENZZA_STRING_OK;
    if (!b_offs.Alloc(static_cast<uint64_t>(max_c) * sizeof(uint64_t)) ||
        (max_b > 0ULL && !b_buf.Alloc(max_b))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    std::vector<uint64_t> h_offs(max_c, 0ULL);
    NfaBoolDictOp op{d_prog, d_abort};
    for (const auto &bt : batches) {
        uint64_t off = 0ULL;
        for (uint32_t k = 0u; k < bt.cnt; ++k) {
            h_offs[k] = off;
            if (h_lens[bt.lo + k] != 0xFFFFFFFFu) off += h_lens[bt.lo + k];
        }
        guard.dirty = true;
        if (HipFail(hipMemcpyAsync(b_offs.ptr, h_offs.data(),
                                   static_cast<size_t>(bt.cnt) * sizeof(uint64_t),
                                   hipMemcpyHostToDevice, stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        DictEvalOvfBatchKernel<uint8_t, NfaBoolDictOp>
            <<<GridBlocksFor(bt.cnt), kBlockThreads, 0, stream>>>(
                dp, op, b_eids.As<uint32_t>() + bt.lo, b_offs.As<uint64_t>(),
                b_lens.As<uint32_t>() + bt.lo, bt.cnt, b_buf.As<uint8_t>(), d_evals, d_estate);
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    return TENZZA_STRING_OK;
}

// ---------------------------------------------------------------------------
// Host Dispatch Helpers
// ---------------------------------------------------------------------------

int32_t DispatchNfaBool(const ExtStrInputDev &src_dev,
                        const std::shared_ptr<GpuVarcharNativeCompCol> &vnative_opt,
                        const std::shared_ptr<GpuVarcharDictCol> &vdict_opt,
                        const NfaProgramDev &h_prog, uint64_t rows, TenzzaColumnView *dst_out,
                        int32_t device_id, bool &need_flat_fsst_out) {
    need_flat_fsst_out = false;
    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();

    // Unified O(|dict|) pushdown (SymNFA compressed-FSST multi-wave + SMEM s_prog exact + spillover).
    {
        const size_t pneed = AlignUp(sizeof(NfaProgramDev)) + AlignUp(sizeof(RegexMultiReqLit)) + 64u;
        DefaultStreamFence fence_d;
        auto sc_d = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(pneed), pneed,
                                                                     device_id);
        if (sc_d && sc_d.Ensure(pneed, kScratchAlign, device_id) && fence_d.Wait(sc_d.stream())) {
            hipStream_t st_d = sc_d.stream();
            DictPushdownHost dph(device_id);
            ScopedDeviceBuf b_evals(device_id), b_estate(device_id), b_data_d(device_id),
                b_valid_d(device_id);
            StreamSyncGuard guard_d(st_d);
            if (PrepareDictPushdownHost(src_dev, vnative_opt, vdict_opt, rows, false, device_id,
                                        st_d, dph, true)) {
                const uint32_t n_ent = dph.dev.total_entries;
                const uint64_t dict_bytes = static_cast<uint64_t>(n_ent) * 2ULL;
                BumpAlloc ba_d(sc_d.d_base(), sc_d.d_cap());
                auto *d_meta_d = ba_d.Alloc<uint32_t>(4u);
                auto *d_prog_d = ba_d.Alloc<NfaProgramDev>(1u);
                auto *d_mreq_d = ba_d.Alloc<RegexMultiReqLit>(1u);
                if (dict_bytes <= MaxDictMaterializeBytes(device_id) && d_meta_d && d_prog_d &&
                    d_mreq_d && b_evals.Alloc(n_ent) && b_estate.Alloc(n_ent) &&
                    b_data_d.Alloc(rows) &&
                    b_valid_d.Alloc(NumBitmaskWords(rows) * sizeof(uint64_t))) {
                    RegexMultiReqLit h_mreq{};
                    const bool use_sym = ExtractNfaMultiReqLitHost(h_prog, h_mreq);
                    guard_d.dirty = true;
                    if (HipFail(hipMemsetAsync(d_meta_d, 0, sizeof(uint32_t) * 4u, st_d)) ||
                        HipFail(hipMemcpyAsync(d_prog_d, &h_prog, sizeof(NfaProgramDev),
                                               hipMemcpyHostToDevice, st_d)) ||
                        (use_sym && HipFail(hipMemcpyAsync(d_mreq_d, &h_mreq,
                                                           sizeof(RegexMultiReqLit),
                                                           hipMemcpyHostToDevice, st_d)))) {
                        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                    }
                    const uint32_t egrid = GridBlocksFor(n_ent);
                    if (use_sym) {
                        for (uint32_t wb = 0u; wb < static_cast<uint32_t>(h_mreq.count);
                             wb += kHybridFsstSymNfaWave) {
                            const uint32_t wc = std::min<uint32_t>(
                                kHybridFsstSymNfaWave, static_cast<uint32_t>(h_mreq.count) - wb);
                            DictNfaBoolSymNfaWaveKernel<<<egrid, kBlockThreads, 0, st_d>>>(
                                dph.dev, d_prog_d, d_mreq_d, wb, wc, d_abort,
                                b_evals.As<uint8_t>(), b_estate.As<uint8_t>(), d_meta_d + 2,
                                d_meta_d + 3);
                        }
                    } else {
                        DictNfaBoolExactKernel<<<egrid, kBlockThreads, 0, st_d>>>(
                            dph.dev, d_prog_d, d_abort, b_evals.As<uint8_t>(),
                            b_estate.As<uint8_t>(), d_meta_d + 2, d_meta_d + 3);
                    }
                    uint32_t h_oc[2] = {0u, 0u};
                    if (HipFail(hipGetLastError()) ||
                        HipFail(hipMemcpyAsync(h_oc, d_meta_d + 2, sizeof(h_oc),
                                               hipMemcpyDeviceToHost, st_d)) ||
                        HipFail(hipStreamSynchronize(st_d))) {
                        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                    }
                    guard_d.dirty = false;
                    if ((h_oc[1] & kNfaFlagCancel) != 0u ||
                        tenzza::runtime::IsActiveThreadCancelled()) {
                        return TENZZA_ERR_CANCELLED;
                    }
                    if (h_oc[0] > 0u) {
                        const int32_t orc = RunNfaBoolDictOvfSpillover(
                            dph.dev, d_prog_d, d_abort, h_oc[0], b_evals.As<uint8_t>(),
                            b_estate.As<uint8_t>(), device_id, st_d);
                        if (orc != TENZZA_STRING_OK) return orc;
                    }
                    guard_d.dirty = true;
                    DictBroadcastUnaryFixedKernel<uint8_t><<<GridBlocksFor(rows), kBlockThreads, 0, st_d>>>(
                        dph.dev, b_evals.As<uint8_t>(), b_estate.As<uint8_t>(), nullptr, rows,
                        b_data_d.As<uint8_t>(), b_valid_d.As<uint64_t>(), d_meta_d);
                    uint32_t h_fl[2] = {0u, 0u};
                    if (HipFail(hipGetLastError()) ||
                        HipFail(hipMemcpyAsync(h_fl, d_meta_d, sizeof(h_fl), hipMemcpyDeviceToHost, st_d)) ||
                        HipFail(hipStreamSynchronize(st_d))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                    guard_d.dirty = false;
                    if ((h_fl[1] & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
                        return TENZZA_ERR_CANCELLED;
                    }
                    if ((h_fl[1] & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                    dst_out->d_data = b_data_d.Release();
                    if (h_fl[0] != 0u) {
                        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid_d.Release());
                        dst_out->has_nulls = 1u;
                    } else { dst_out->d_valid_bits = nullptr; dst_out->has_nulls = 0u; }
                    dst_out->row_count = rows; dst_out->byte_count = rows;
                    return TENZZA_STRING_OK;
                }
            }
        }
    }

    const uint64_t valid_words = NumBitmaskWords(rows);
    ScopedDeviceBuf b_data(device_id), b_valid(device_id);
    if (!b_data.Alloc(rows) || !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, 1u, sizeof(NfaProgramDev))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    NfaProgramDev *d_prog = ba.Alloc<NfaProgramDev>(1u);
    if (!d_flags || !d_prog) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    const uint32_t grid = GridBlocksFor(rows);
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (src_dev.kind == kInVNativeFsst) {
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

template <uint32_t MaxThreads>
int32_t DispatchNfaExtractTyped(const ExtStrInputDev &src_dev,
                                const std::shared_ptr<GpuVarcharNativeCompCol> &vnative_opt,
                                const std::shared_ptr<GpuVarcharDictCol> &vdict_opt,
                                const NfaProgramDev &h_prog, uint8_t empty_group_fast,
                                uint64_t rows, TenzzaColumnView *dst_out, int32_t device_id,
                                bool &need_flat_fsst_out) {
    need_flat_fsst_out = false;
    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();

    // O(|dict|) pushdown for VNative LocalDict/DICT_FSST, GlobalDict, TransientDict.
    {
        const size_t pneed = AlignUp(sizeof(NfaProgramDev));
        DefaultStreamFence fence_d;
        auto sc_d = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(pneed), pneed,
                                                                     device_id);
        if (sc_d && sc_d.Ensure(pneed, kScratchAlign, device_id) && fence_d.Wait(sc_d.stream())) {
            hipStream_t st_d = sc_d.stream();
            DictPushdownHost dph(device_id);
            ScopedDeviceBuf b_erel(device_id), b_elen(device_id), b_eerr(device_id),
                b_eoff(device_id), b_etot(device_id), b_escan(device_id), b_ebytes(device_id);
            StreamSyncGuard guard_d(st_d);
            if (PrepareDictPushdownHost(src_dev, vnative_opt, vdict_opt, rows, true, device_id,
                                        st_d, dph, true)) {
                BumpAlloc ba_d(sc_d.d_base(), sc_d.d_cap());
                NfaProgramDev *d_prog_d = ba_d.Alloc<NfaProgramDev>(1u);
                const uint32_t n_ent = dph.dev.total_entries;
                size_t escan_b = 0u;
                unsigned long long h_etot = 0ULL;
                guard_d.dirty = true;
                if (d_prog_d &&
                    (empty_group_fast != 0u ||
                     !HipFail(hipMemcpyAsync(d_prog_d, &h_prog, sizeof(NfaProgramDev),
                                             hipMemcpyHostToDevice, st_d))) &&
                    b_erel.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) &&
                    b_elen.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) &&
                    b_eerr.Alloc(static_cast<uint64_t>(n_ent)) &&
                    b_eoff.Alloc((static_cast<uint64_t>(n_ent) + 1ULL) * sizeof(uint32_t)) &&
                    b_etot.Alloc(sizeof(unsigned long long)) &&
                    !HipFail(hipMemsetAsync(b_etot.ptr, 0, sizeof(unsigned long long), st_d)) &&
                    !HipFail(tenzza::runtime::prim::InclusiveSum(
                        nullptr, escan_b, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>() + 1, n_ent,
                        st_d)) &&
                    b_escan.Alloc(escan_b)) {
                    const uint32_t egrid = GridBlocksFor(n_ent);
                    DictNfaExtractMeasureKernel<MaxThreads><<<egrid, kBlockThreads, 0, st_d>>>(
                        dph.dev, d_prog_d, empty_group_fast, d_abort, b_erel.As<uint32_t>(),
                        b_elen.As<uint32_t>(), b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(),
                        b_etot.As<unsigned long long>());
                    if (!HipFail(hipGetLastError()) &&
                        !HipFail(tenzza::runtime::prim::InclusiveSum(
                            b_escan.ptr, escan_b, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>() + 1,
                            n_ent, st_d)) &&
                        !HipFail(hipMemcpyAsync(&h_etot, b_etot.ptr, sizeof(unsigned long long),
                                                hipMemcpyDeviceToHost, st_d)) &&
                        !HipFail(hipStreamSynchronize(st_d))) {
                        guard_d.dirty = false;
                        const uint64_t db = static_cast<uint64_t>(h_etot);
                        if (db <= MaxDictMaterializeBytes(device_id) && db <= kMaxExtOutBytes) {
                            bool ok_w = true;
                            if (db > 0ULL) {
                                if (!b_ebytes.Alloc(db)) {
                                    ok_w = false;
                                } else {
                                    guard_d.dirty = true;
                                    DictNfaExtractWriteKernel<<<egrid, kBlockThreads, 0, st_d>>>(
                                        dph.dev, b_erel.As<uint32_t>(), b_elen.As<uint32_t>(),
                                        b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                        b_ebytes.As<uint8_t>());
                                    if (HipFail(hipGetLastError()) ||
                                        HipFail(hipStreamSynchronize(st_d))) {
                                        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                                    }
                                    guard_d.dirty = false;
                                }
                            }
                            if (ok_w) {
                                uint32_t derr = 0u;
                                const int32_t brc = BroadcastDictVarcharCoreOutput(
                                    dph.dev, b_ebytes.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                    b_elen.As<uint32_t>(), nullptr, rows, dst_out, device_id, st_d,
                                    b_eerr.As<uint8_t>(), &derr);
                                if (brc != TENZZA_STRING_OK) return brc;
                                if ((derr & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
                                if ((derr & kNfaFlagLargeFsst) != 0u) { need_flat_fsst_out = true; return TENZZA_STRING_OK; }
                                if ((derr & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                                if (derr == 0u) return TENZZA_STRING_OK;
                            }
                        }
                    }
                }
            }
        }
    }

    const uint64_t valid_words = NumBitmaskWords(rows);
    ScopedDeviceBuf b_offsets(device_id), b_lengths(device_id), b_valid(device_id), b_data(device_id);
    if (!b_offsets.Alloc((rows + 1ULL) * sizeof(uint32_t)) || !b_lengths.Alloc(rows * sizeof(uint32_t)) ||
        !b_valid.Alloc(valid_words * sizeof(uint64_t))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    const size_t scan_count = static_cast<size_t>(rows);
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(
            nullptr, scan_temp, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), scan_count, nullptr))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, 1u, sizeof(NfaProgramDev)) ||
        !AddAligned(need, static_cast<size_t>(rows), sizeof(uint32_t)) ||
        !AddAligned(need, scan_temp, 1u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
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
    if (!d_meta || !d_cancel || !d_prog || !d_rel_off || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    auto *d_row_len = b_lengths.As<uint32_t>();
    auto *d_offsets = b_offsets.As<uint32_t>();
    auto *d_valid = b_valid.As<uint64_t>();
    const uint32_t grid = GridBlocksFor(rows);
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
        HipFail(hipMemsetAsync(d_cancel, 0, sizeof(uint32_t), stream)) ||
        (empty_group_fast == 0u &&
         HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice, stream)))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (src_dev.kind == kInVNativeFsst) {
        NfaExtractPass1Kernel<true, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, empty_group_fast, d_abort, rows, d_rel_off, d_row_len, d_offsets,
            d_valid, d_meta->flags, &d_meta->total_bytes);
    } else {
        NfaExtractPass1Kernel<false, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, empty_group_fast, d_abort, rows, d_rel_off, d_row_len, d_offsets,
            d_valid, d_meta->flags, &d_meta->total_bytes);
    }
    size_t exec_temp = temp_alloc;
    auto *hm = reinterpret_cast<NfaMeasureMeta *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(d_temp, exec_temp, d_row_len, d_offsets + 1, scan_count, stream)) ||
        HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    guard.dirty = false;
    const uint8_t any_null = (hm->flags[0] != 0u) ? 1u : 0u;
    const uint32_t err_flags = hm->flags[1];
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if ((err_flags & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    if ((err_flags & kNfaFlagLargeFsst) != 0u) { need_flat_fsst_out = true; return TENZZA_STRING_OK; }
    if ((err_flags & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if ((err_flags & kNfaFlagOvf) != 0u || total_bytes > kMaxExtOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        NfaExtractPass2Kernel<<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_rel_off, d_offsets, d_row_len, d_abort, rows, b_data.As<uint8_t>(), d_cancel);
        auto *h_cancel = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_cancel, d_cancel, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = false;
        if (*h_cancel != 0u || tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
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

int32_t DispatchNfaExtract(const ExtStrInputDev &src_dev,
                           const std::shared_ptr<GpuVarcharNativeCompCol> &vnative_opt,
                           const std::shared_ptr<GpuVarcharDictCol> &vdict_opt,
                           const NfaProgramDev &h_prog, uint8_t empty_group_fast, uint64_t rows,
                           TenzzaColumnView *dst_out, int32_t device_id,
                           bool &need_flat_fsst_out) {
    if (CountNfaActiveStatesHost(h_prog) > 128u) {
        return DispatchNfaExtractTyped<256u>(src_dev, vnative_opt, vdict_opt, h_prog,
                                             empty_group_fast, rows, dst_out, device_id,
                                             need_flat_fsst_out);
    }
    return DispatchNfaExtractTyped<128u>(src_dev, vnative_opt, vdict_opt, h_prog, empty_group_fast,
                                         rows, dst_out, device_id, need_flat_fsst_out);
}

template <uint32_t MaxSlots, uint32_t MaxThreads>
int32_t DispatchNfaReplaceTyped(const ExtStrInputDev &src_dev,
                                const std::shared_ptr<GpuVarcharNativeCompCol> &vnative_opt,
                                const std::shared_ptr<GpuVarcharDictCol> &vdict_opt,
                                const NfaProgramDev &h_prog, const NfaRewriteDev &h_rew,
                                uint32_t replace_out_mode, uint64_t rows, TenzzaColumnView *dst_out,
                                int32_t device_id, bool &need_flat_fsst_out) {
    need_flat_fsst_out = false;
    const uint64_t valid_words = NumBitmaskWords(rows);
    const uint32_t grid = GridBlocksFor(rows);
    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();
    const bool has_fsst = (src_dev.kind == kInVNativeFsst);

    if (replace_out_mode == TENZZA_RXREP_OUT_LENGTH_UTF8 ||
        replace_out_mode == TENZZA_RXREP_OUT_LENGTH_BYTES) {
        const bool count_utf8 = (replace_out_mode == TENZZA_RXREP_OUT_LENGTH_UTF8);
        // O(|dict|) pushdown for length-mode REPLACE (supports 2-pass >512B FSST spillover).
        {
            const size_t pneed = AlignUp(sizeof(NfaProgramDev)) + AlignUp(sizeof(NfaRewriteDev));
            DefaultStreamFence fence_d;
            auto sc_d = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(pneed), pneed,
                                                                         device_id);
            if (sc_d && sc_d.Ensure(pneed, kScratchAlign, device_id) &&
                fence_d.Wait(sc_d.stream())) {
                hipStream_t st_d = sc_d.stream();
                StreamSyncGuard guard_d(st_d);
                BumpAlloc ba_d(sc_d.d_base(), sc_d.d_cap());
                auto *d_prog_d = ba_d.Alloc<NfaProgramDev>(1u);
                auto *d_rew_d = ba_d.Alloc<NfaRewriteDev>(1u);
                if (d_prog_d && d_rew_d &&
                    !HipFail(hipMemcpyAsync(d_prog_d, &h_prog, sizeof(NfaProgramDev),
                                            hipMemcpyHostToDevice, st_d)) &&
                    !HipFail(hipMemcpyAsync(d_rew_d, &h_rew, sizeof(NfaRewriteDev),
                                            hipMemcpyHostToDevice, st_d))) {
                    guard_d.dirty = true;
                    uint32_t derr = 0u;
                    const int32_t drc =
                        count_utf8
                            ? TryEvalUnaryFixedOpOnVNativeDict<int64_t>(
                                  src_dev, vnative_opt, vdict_opt, nullptr, rows,
                                  NfaReplaceLenDictOp<true, MaxSlots, MaxThreads>{
                                      d_prog_d, d_rew_d, d_abort},
                                  derr, dst_out, device_id, st_d)
                            : TryEvalUnaryFixedOpOnVNativeDict<int64_t>(
                                  src_dev, vnative_opt, vdict_opt, nullptr, rows,
                                  NfaReplaceLenDictOp<false, MaxSlots, MaxThreads>{
                                      d_prog_d, d_rew_d, d_abort},
                                  derr, dst_out, device_id, st_d);
                    guard_d.dirty = false;
                    if (drc != kDictPushdownFallback) {
                        if (drc != TENZZA_STRING_OK) return drc;
                        if ((derr & kNfaFlagCancel) != 0u ||
                            tenzza::runtime::IsActiveThreadCancelled()) {
                            return TENZZA_ERR_CANCELLED;
                        }
                        if ((derr & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                        dst_out->byte_count = rows * sizeof(int64_t);
                        return TENZZA_STRING_OK;
                    }
                }
            }
        }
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
            HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_rew, &h_rew, sizeof(NfaRewriteDev), hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (has_fsst && count_utf8) {
            NfaReplaceLenKernel<true, true, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, d_rew, d_abort, rows, b_i64.As<int64_t>(), b_valid.As<uint64_t>(), d_flags);
        } else if (has_fsst) {
            NfaReplaceLenKernel<true, false, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, d_rew, d_abort, rows, b_i64.As<int64_t>(), b_valid.As<uint64_t>(), d_flags);
        } else if (count_utf8) {
            NfaReplaceLenKernel<false, true, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, d_rew, d_abort, rows, b_i64.As<int64_t>(), b_valid.As<uint64_t>(), d_flags);
        } else {
            NfaReplaceLenKernel<false, false, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, d_rew, d_abort, rows, b_i64.As<int64_t>(), b_valid.As<uint64_t>(), d_flags);
        }
        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = false;
        if ((h_flags[1] & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        if ((h_flags[1] & kNfaFlagLargeFsst) != 0u) { need_flat_fsst_out = true; return TENZZA_STRING_OK; }
        if ((h_flags[1] & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        dst_out->d_data = b_i64.Release();
        if (h_flags[0] != 0u) { dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release()); dst_out->has_nulls = 1u; }
        else { dst_out->d_valid_bits = nullptr; dst_out->has_nulls = 0u; }
        dst_out->row_count = rows; dst_out->byte_count = rows * sizeof(int64_t);
        return TENZZA_STRING_OK;
    }

    // Standard FLAT VARCHAR 2-pass REPLACE: try O(|dict|) pushdown first.
    {
        const size_t pneed = AlignUp(sizeof(NfaProgramDev)) + AlignUp(sizeof(NfaRewriteDev));
        DefaultStreamFence fence_d;
        auto sc_d = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(pneed), pneed, device_id);
        if (sc_d && sc_d.Ensure(pneed, kScratchAlign, device_id) && fence_d.Wait(sc_d.stream())) {
            hipStream_t st_d = sc_d.stream();
            DictPushdownHost dph(device_id);
            ScopedDeviceBuf b_elen(device_id), b_eerr(device_id), b_eoff(device_id),
                b_etot(device_id), b_escan(device_id), b_ebytes(device_id);
            StreamSyncGuard guard_d(st_d);
            if (PrepareDictPushdownHost(src_dev, vnative_opt, vdict_opt, rows, true, device_id, st_d, dph, true)) {
                BumpAlloc ba_d(sc_d.d_base(), sc_d.d_cap());
                auto *d_prog_d = ba_d.Alloc<NfaProgramDev>(1u);
                auto *d_rew_d = ba_d.Alloc<NfaRewriteDev>(1u);
                const uint32_t n_ent = dph.dev.total_entries;
                size_t escan_b = 0u;
                unsigned long long h_etot = 0ULL;
                guard_d.dirty = true;
                if (d_prog_d && d_rew_d &&
                    !HipFail(hipMemcpyAsync(d_prog_d, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice, st_d)) &&
                    !HipFail(hipMemcpyAsync(d_rew_d, &h_rew, sizeof(NfaRewriteDev), hipMemcpyHostToDevice, st_d)) &&
                    b_elen.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) &&
                    b_eerr.Alloc(static_cast<uint64_t>(n_ent)) &&
                    b_eoff.Alloc((static_cast<uint64_t>(n_ent) + 1ULL) * sizeof(uint32_t)) &&
                    b_etot.Alloc(sizeof(unsigned long long)) &&
                    !HipFail(hipMemsetAsync(b_etot.ptr, 0, sizeof(unsigned long long), st_d)) &&
                    !HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, escan_b, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>() + 1, n_ent, st_d)) &&
                    b_escan.Alloc(escan_b)) {
                    const uint32_t egrid = GridBlocksFor(n_ent);
                    DictNfaReplaceMeasureKernel<MaxSlots, MaxThreads><<<egrid, kBlockThreads, 0, st_d>>>(
                        dph.dev, d_prog_d, d_rew_d, d_abort, b_elen.As<uint32_t>(), b_eerr.As<uint8_t>(),
                        b_eoff.As<uint32_t>(), b_etot.As<unsigned long long>());
                    if (!HipFail(hipGetLastError()) &&
                        !HipFail(tenzza::runtime::prim::InclusiveSum(b_escan.ptr, escan_b, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>() + 1, n_ent, st_d)) &&
                        !HipFail(hipMemcpyAsync(&h_etot, b_etot.ptr, sizeof(unsigned long long), hipMemcpyDeviceToHost, st_d)) &&
                        !HipFail(hipStreamSynchronize(st_d))) {
                        guard_d.dirty = false;
                        const uint64_t db = static_cast<uint64_t>(h_etot);
                        if (db <= MaxDictMaterializeBytes(device_id) && db <= kMaxExtOutBytes) {
                            bool ok_w = true;
                            if (db > 0ULL) {
                                if (!b_ebytes.Alloc(db)) { ok_w = false; }
                                else {
                                    guard_d.dirty = true;
                                    DictNfaReplaceWriteKernel<MaxSlots, MaxThreads><<<egrid, kBlockThreads, 0, st_d>>>(
                                        dph.dev, d_prog_d, d_rew_d, b_elen.As<uint32_t>(), b_eerr.As<uint8_t>(),
                                        b_eoff.As<uint32_t>(), b_ebytes.As<uint8_t>());
                                    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(st_d))) {
                                        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                                    }
                                    guard_d.dirty = false;
                                }
                            }
                            if (ok_w) {
                                uint32_t derr = 0u;
                                const int32_t brc = BroadcastDictVarcharCoreOutput(
                                    dph.dev, b_ebytes.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                    b_elen.As<uint32_t>(), nullptr, rows, dst_out, device_id, st_d,
                                    b_eerr.As<uint8_t>(), &derr);
                                if (brc != TENZZA_STRING_OK) return brc;
                                if ((derr & kNfaFlagCancel) != 0u ||
                                    tenzza::runtime::IsActiveThreadCancelled()) {
                                    return TENZZA_ERR_CANCELLED;
                                }
                                if ((derr & kNfaFlagLargeFsst) != 0u) {
                                    need_flat_fsst_out = true;
                                    return TENZZA_STRING_OK;
                                }
                                if ((derr & kNfaFlagUnsup) != 0u) {
                                    return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                                }
                                if ((derr & kNfaFlagOvf) != 0u) {
                                    return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
                                }
                                if (derr == 0u) return TENZZA_STRING_OK;
                            }
                        }
                    }
                }
            }
        }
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

int32_t DispatchNfaReplace(const ExtStrInputDev &src_dev,
                           const std::shared_ptr<GpuVarcharNativeCompCol> &vnative_opt,
                           const std::shared_ptr<GpuVarcharDictCol> &vdict_opt,
                           const NfaProgramDev &h_prog, const NfaRewriteDev &h_rew,
                           uint32_t replace_out_mode, uint64_t rows, TenzzaColumnView *dst_out,
                           int32_t device_id, bool &need_flat_fsst_out) {
    const uint32_t active = CountNfaActiveStatesHost(h_prog);
    if (h_rew.num_cap_pairs <= 1u) {
        return (active > 128u)
                   ? DispatchNfaReplaceTyped<2u, 256u>(src_dev, vnative_opt, vdict_opt, h_prog,
                                                       h_rew, replace_out_mode, rows, dst_out,
                                                       device_id, need_flat_fsst_out)
                   : DispatchNfaReplaceTyped<2u, 128u>(src_dev, vnative_opt, vdict_opt, h_prog,
                                                       h_rew, replace_out_mode, rows, dst_out,
                                                       device_id, need_flat_fsst_out);
    }
    if (h_rew.num_cap_pairs <= 4u) {
        return (active > 128u)
                   ? DispatchNfaReplaceTyped<8u, 256u>(src_dev, vnative_opt, vdict_opt, h_prog,
                                                       h_rew, replace_out_mode, rows, dst_out,
                                                       device_id, need_flat_fsst_out)
                   : DispatchNfaReplaceTyped<8u, 128u>(src_dev, vnative_opt, vdict_opt, h_prog,
                                                       h_rew, replace_out_mode, rows, dst_out,
                                                       device_id, need_flat_fsst_out);
    }
    return (active > 96u)
               ? DispatchNfaReplaceTyped<20u, 256u>(src_dev, vnative_opt, vdict_opt, h_prog, h_rew,
                                                    replace_out_mode, rows, dst_out, device_id,
                                                    need_flat_fsst_out)
               : DispatchNfaReplaceTyped<20u, 96u>(src_dev, vnative_opt, vdict_opt, h_prog, h_rew,
                                                   replace_out_mode, rows, dst_out, device_id,
                                                   need_flat_fsst_out);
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
    if (!PostProcessNfaProgHost(*spec, h_prog)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;
    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative_opt;
    std::shared_ptr<GpuVarcharDictCol> vdict_opt;
    ExtStrInputDev src_dev{};
    const int32_t rrc = ResolveStringInput(*src_col, src_dev, pinned, &vnative_opt, &vdict_opt);
    if (rrc != TENZZA_STRING_OK) return rrc;
    uint64_t rows = 0ULL;
    const int32_t sl_rc = ApplySliceToExtStrInput(src_dev, slice_row_offset, slice_row_count, rows);
    if (sl_rc != TENZZA_STRING_OK) return sl_rc;
    if (rows == 0ULL) return TENZZA_STRING_OK;
    if (rows >= std::numeric_limits<size_t>::max() / sizeof(uint32_t)) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    const uint8_t empty_group_fast =
        (spec->op_mode == TENZZA_REGEX_NFA_EXTRACT &&
         static_cast<uint32_t>(spec->extract_group_idx) > h_prog.num_groups) ? 1u : 0u;
    auto run_once = [&](const ExtStrInputDev &cur_src,
                        const std::shared_ptr<GpuVarcharNativeCompCol> &cur_vn,
                        const std::shared_ptr<GpuVarcharDictCol> &cur_dict, bool &need_flat) -> int32_t {
        if (spec->op_mode == TENZZA_REGEX_NFA_MATCHES || spec->op_mode == TENZZA_REGEX_NFA_FULL_MATCH) {
            return DispatchNfaBool(cur_src, cur_vn, cur_dict, h_prog, rows, dst_out, device_id, need_flat);
        }
        if (spec->op_mode == TENZZA_REGEX_NFA_EXTRACT) {
            return DispatchNfaExtract(cur_src, cur_vn, cur_dict, h_prog, empty_group_fast, rows, dst_out, device_id, need_flat);
        }
        return DispatchNfaReplace(cur_src, cur_vn, cur_dict, h_prog, h_rew, replace_out_mode, rows, dst_out, device_id, need_flat);
    };
    bool need_flat_fsst = false;
    int32_t rc = run_once(src_dev, vnative_opt, vdict_opt, need_flat_fsst);
    if (rc == TENZZA_STRING_OK && need_flat_fsst) {
        OwnedFlatStr flat_tmp(device_id);
        const int32_t mrc = MaterializeFsstInputFlatGpu(src_dev, rows, flat_tmp, device_id);
        if (mrc != TENZZA_STRING_OK) return mrc;
        bool ignored = false;
        std::shared_ptr<GpuVarcharNativeCompCol> no_vn;
        std::shared_ptr<GpuVarcharDictCol> no_dict;
        rc = run_once(flat_tmp.dev, no_vn, no_dict, ignored);
    }
    return rc;
}

int32_t ValidateRegexNfaSpecHost(const TenzzaRegexNfaSpec &spec) {
    NfaProgramDev prog{};
    NfaRewriteDev rew{};
    const int32_t rc = CompileNfaSpecHost(spec, prog, rew);
    if (rc != TENZZA_STRING_OK) return rc;
    return PostProcessNfaProgHost(spec, prog) ? TENZZA_STRING_OK : TENZZA_STRING_ERR_UNSUPPORTED_OP;
}

} // namespace tenzza::string::nfa

extern "C" {

int32_t tenzza_string_regex_nfa_validate(const char *h_pattern, uint32_t pattern_len,
                                         const char *h_rewrite_or_null, uint32_t rewrite_len,
                                         const char *h_options_or_null, uint32_t options_len,
                                         uint8_t op_mode, int32_t group_idx) {
    TenzzaRegexNfaSpec spec{};
    spec.op_mode = op_mode; spec.extract_group_idx = group_idx;
    spec.pattern_len = pattern_len; spec.h_pattern = h_pattern;
    spec.h_rewrite_or_null = h_rewrite_or_null; spec.rewrite_len = rewrite_len;
    spec.options_len = options_len; spec.h_options_or_null = h_options_or_null;
    return tenzza::string::nfa::ValidateRegexNfaSpecHost(spec);
}

int32_t tenzza_string_regex_nfa_eval(const TenzzaColumnView *src_col,
                                     const TenzzaRegexNfaSpec *spec, TenzzaColumnView *dst_out,
                                     int32_t device_id) {
    return tenzza::string::nfa::EvalRegexNfaInternal(src_col, spec, 0ULL, 0ULL,
                                                     TENZZA_RXREP_OUT_VARCHAR, dst_out, device_id);
}

} // extern "C"
