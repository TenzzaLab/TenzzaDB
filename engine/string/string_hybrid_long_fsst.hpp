// SPDX-License-Identifier: Apache-2.0
// Unbounded-length FSST overflow decompression & evaluation for Hybrid LocalDict/DICT_FSST.
// Triggered ONLY when a dictionary entry decompresses beyond kFsstStackBufBytes (4096 B),
// preserving zero overhead and full register occupancy on the 99.999% fast path.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "string/string_hybrid_seg_core.hpp"

namespace tenzza::string::ext {

template <typename SentinelT>
__global__ void HybridLdCountLongEntriesKernel(const SentinelT *__restrict__ d_arr, uint32_t n_ent,
                                               SentinelT sentinel, uint32_t *__restrict__ d_cnt) {
    const uint32_t stride = gridDim.x * kBlockThreads;
    uint32_t loc = 0u;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n_ent; eid += stride) {
        if (d_arr[eid] == sentinel) ++loc;
    }
    if (loc > 0u) atomicAdd(d_cnt, loc);
}

template <typename SentinelT>
__global__ void HybridLdCollectLongEntriesKernel(ExtStrInputDev src,
                                                 const HybridSegSlice *__restrict__ d_ld,
                                                 const uint32_t *__restrict__ d_ld_entry_base,
                                                 const uint32_t *__restrict__ d_local_weights,
                                                 uint32_t num_ld, uint32_t n_ent,
                                                 const SentinelT *__restrict__ d_arr,
                                                 SentinelT sentinel, uint32_t cap,
                                                 uint32_t *__restrict__ d_cursor,
                                                 uint32_t *__restrict__ d_long_eids,
                                                 uint64_t *__restrict__ d_long_lens) {
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n_ent; eid += stride) {
        if (d_arr[eid] != sentinel) continue;
        const uint32_t slot = atomicAdd(d_cursor, 1u);
        if (slot >= cap) continue;
        d_long_eids[slot] = eid;
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        bool is_fsst = false;
        uint32_t fsid = 0xFFFFFFFFu;
        uint64_t dlen = 0ULL;
        if (ReadHybridLdEntryExDev(src, d_ld, d_ld_entry_base, d_local_weights, num_ld, eid, ptr,
                                   len, is_fsst, fsid) &&
            is_fsst && src.d_fsst_slens != nullptr) {
            const uint8_t *slen = src.d_fsst_slens + static_cast<uint64_t>(fsid) * 256ULL;
            dlen = ExtFsstMeasureLen64(ptr, len, slen);
        }
        d_long_lens[slot] = dlen;
    }
}

__global__ void HybridLdDecompressLongEntriesKernel(ExtStrInputDev src,
                                                    const HybridSegSlice *__restrict__ d_ld,
                                                    const uint32_t *__restrict__ d_ld_entry_base,
                                                    const uint32_t *__restrict__ d_local_weights,
                                                    uint32_t num_ld, uint32_t num_long,
                                                    const uint32_t *__restrict__ d_long_eids,
                                                    const uint64_t *__restrict__ d_long_offs,
                                                    uint8_t *__restrict__ d_long_dec) {
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t i = blockIdx.x * kBlockThreads + threadIdx.x; i < num_long; i += stride) {
        const uint32_t eid = d_long_eids[i];
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        bool is_fsst = false;
        uint32_t fsid = 0xFFFFFFFFu;
        if (ReadHybridLdEntryExDev(src, d_ld, d_ld_entry_base, d_local_weights, num_ld, eid, ptr,
                                   len, is_fsst, fsid) &&
            is_fsst && src.d_fsst_syms != nullptr && src.d_fsst_slens != nullptr) {
            const uint64_t fbase = static_cast<uint64_t>(fsid) * 256ULL;
            (void)tenzza::tl::FsstDecompressTo(ptr, 0u, len, src.d_fsst_syms + fbase,
                                               src.d_fsst_slens + fbase,
                                               d_long_dec + d_long_offs[i], 0u);
        }
    }
}

template <typename EvalOp>
__global__ void HybridLdEvalLongBoolKernel(uint32_t num_long,
                                           const uint32_t *__restrict__ d_long_eids,
                                           const uint64_t *__restrict__ d_long_offs,
                                           const uint64_t *__restrict__ d_long_lens,
                                           const uint8_t *__restrict__ d_long_dec,
                                           typename EvalOp::HostArgs args, RegexMultiReqLit mreq_lit,
                                           uint8_t *__restrict__ d_entry_res) {
    __shared__ typename EvalOp::Shared s_op;
    EvalOp::LoadShared(args, s_op);
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t i = blockIdx.x * kBlockThreads + threadIdx.x; i < num_long; i += stride) {
        const uint32_t eid = d_long_eids[i];
        const uint64_t dl64 = d_long_lens[i];
        if (dl64 > kMaxExtOutBytes) {
            d_entry_res[eid] = kHybridEntryUnsupBool;
            continue;
        }
        const uint32_t dl = static_cast<uint32_t>(dl64);
        const uint8_t *dec = d_long_dec + d_long_offs[i];
        bool u = false;
        const bool hit =
            ContainsAnyReqLitDev(dec, dl, mreq_lit) && EvalOp::EvalBool(s_op, dec, dl, u);
        d_entry_res[eid] = u ? kHybridEntryUnsupBool : (hit ? 1u : 0u);
    }
}

template <typename EvalOp>
__global__ void HybridLdEvalLongI64Kernel(uint32_t num_long,
                                          const uint32_t *__restrict__ d_long_eids,
                                          const uint64_t *__restrict__ d_long_offs,
                                          const uint64_t *__restrict__ d_long_lens,
                                          const uint8_t *__restrict__ d_long_dec,
                                          typename EvalOp::HostArgs args,
                                          int64_t *__restrict__ d_entry_res) {
    __shared__ typename EvalOp::Shared s_op;
    EvalOp::LoadShared(args, s_op);
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t i = blockIdx.x * kBlockThreads + threadIdx.x; i < num_long; i += stride) {
        const uint32_t eid = d_long_eids[i];
        const uint64_t dl64 = d_long_lens[i];
        if (dl64 > kMaxExtOutBytes) {
            d_entry_res[eid] = kHybridEntryUnsupI64;
            continue;
        }
        const uint32_t dl = static_cast<uint32_t>(dl64);
        const uint8_t *dec = d_long_dec + d_long_offs[i];
        bool u = false;
        const int64_t v = EvalOp::EvalI64(s_op, dec, dl, u);
        d_entry_res[eid] = u ? kHybridEntryUnsupI64 : v;
    }
}

template <typename EvalOp>
__global__ void HybridLdMeasureLongVarcharKernel(uint32_t num_long,
                                                 const uint32_t *__restrict__ d_long_eids,
                                                 const uint64_t *__restrict__ d_long_offs,
                                                 const uint64_t *__restrict__ d_long_lens,
                                                 const uint8_t *__restrict__ d_long_dec,
                                                 typename EvalOp::HostArgs args,
                                                 uint32_t *__restrict__ d_entry_len,
                                                 uint8_t *__restrict__ d_entry_err,
                                                 unsigned long long *__restrict__ d_total_bytes) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ uint64_t s_bytes[kBlockThreads];
    EvalOp::LoadShared(args, s_op);
    uint64_t l_bytes = 0ULL;
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t i = blockIdx.x * kBlockThreads + threadIdx.x; i < num_long; i += stride) {
        const uint32_t eid = d_long_eids[i];
        const uint64_t dl64 = d_long_lens[i];
        if (dl64 > kMaxExtOutBytes) {
            d_entry_err[eid] = kHybridErrUnsup;
            d_entry_len[eid] = 0u;
            continue;
        }
        const uint32_t dl = static_cast<uint32_t>(dl64);
        const uint8_t *dec = d_long_dec + d_long_offs[i];
        uint32_t olen = 0u;
        bool u = false;
        bool ovf = false;
        EvalOp::EvalVarcharMeasure(s_op, dec, dl, olen, u, ovf);
        const uint8_t err = (u ? kHybridErrUnsup : 0u) | (ovf ? kHybridErrOvf : 0u);
        d_entry_err[eid] = err;
        d_entry_len[eid] = (err == 0u) ? olen : 0u;
        if (err == 0u) l_bytes += olen;
    }
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

template <typename EvalOp>
__global__ void HybridLdWriteLongVarcharKernel(uint32_t num_long,
                                               const uint32_t *__restrict__ d_long_eids,
                                               const uint64_t *__restrict__ d_long_offs,
                                               const uint64_t *__restrict__ d_long_lens,
                                               const uint8_t *__restrict__ d_long_dec,
                                               typename EvalOp::HostArgs args,
                                               const uint8_t *__restrict__ d_entry_err,
                                               const uint32_t *__restrict__ d_entry_off,
                                               uint8_t *__restrict__ d_entry_bytes) {
    __shared__ typename EvalOp::Shared s_op;
    EvalOp::LoadShared(args, s_op);
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t i = blockIdx.x * kBlockThreads + threadIdx.x; i < num_long; i += stride) {
        const uint32_t eid = d_long_eids[i];
        if (d_entry_err[eid] != 0u) continue;
        const uint32_t dl = static_cast<uint32_t>(d_long_lens[i]);
        const uint8_t *dec = d_long_dec + d_long_offs[i];
        EvalOp::EvalVarcharWrite(s_op, dec, dl, d_entry_bytes + d_entry_off[eid]);
    }
}

struct HybridLongFsstBatch {
    uint32_t count = 0u;
    ScopedDeviceBuf b_eids;
    ScopedDeviceBuf b_lens;
    ScopedDeviceBuf b_offs;
    ScopedDeviceBuf b_dec;
    explicit HybridLongFsstBatch(int32_t dev_id = 0, hipStream_t s = nullptr)
        : b_eids(dev_id, s), b_lens(dev_id, s), b_offs(dev_id, s), b_dec(dev_id, s) {}
};

template <typename SentinelT>
inline int32_t PrepareHybridLdLongFsstBatchHost(const ExtStrInputDev &src,
                                                const HybridSegPlanHost &plan,
                                                const SentinelT *d_arr, SentinelT sentinel,
                                                int32_t device_id, hipStream_t stream,
                                                HybridLongFsstBatch &batch_out) {
    batch_out = HybridLongFsstBatch(device_id, stream);
    if (plan.ld_total_entries == 0u || plan.h_ld.empty()) return TENZZA_STRING_OK;
    ScopedDeviceBuf b_cnt(device_id, stream), b_scan(device_id, stream);
    if (!b_cnt.Alloc(8u) || HipFail(hipMemsetAsync(b_cnt.ptr, 0, 8u, stream))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    auto *d_cnt = b_cnt.As<uint32_t>();
    HybridLdCountLongEntriesKernel<SentinelT>
        <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
            d_arr, plan.ld_total_entries, sentinel, d_cnt);
    uint32_t h_cnt = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_cnt, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (h_cnt == 0u) return TENZZA_STRING_OK;

    if (!batch_out.b_eids.Alloc(static_cast<uint64_t>(h_cnt) * sizeof(uint32_t)) ||
        !batch_out.b_lens.Alloc(static_cast<uint64_t>(h_cnt) * sizeof(uint64_t)) ||
        !batch_out.b_offs.Alloc((static_cast<uint64_t>(h_cnt) + 1ULL) * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_cnt + 1, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(batch_out.b_offs.ptr, 0, sizeof(uint64_t), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    HybridLdCollectLongEntriesKernel<SentinelT>
        <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
            src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
            static_cast<uint32_t>(plan.h_ld.size()), plan.ld_total_entries, d_arr, sentinel, h_cnt,
            d_cnt + 1, batch_out.b_eids.As<uint32_t>(), batch_out.b_lens.As<uint64_t>());
    size_t scan_bytes = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(
            nullptr, scan_bytes, batch_out.b_lens.As<uint64_t>(),
            batch_out.b_offs.As<uint64_t>() + 1, static_cast<size_t>(h_cnt), stream)) ||
        !b_scan.Alloc(scan_bytes) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(
            b_scan.ptr, scan_bytes, batch_out.b_lens.As<uint64_t>(),
            batch_out.b_offs.As<uint64_t>() + 1, static_cast<size_t>(h_cnt), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    uint64_t h_total_dec = 0ULL;
    if (HipFail(hipMemcpyAsync(&h_total_dec, batch_out.b_offs.As<uint64_t>() + h_cnt,
                               sizeof(uint64_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    b_cnt.Reset();
    b_scan.Reset();
    if (h_total_dec > (512ULL << 20)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (h_total_dec > 0ULL && !batch_out.b_dec.Alloc(h_total_dec)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    HybridLdDecompressLongEntriesKernel<<<GridBlocksFor(h_cnt), kBlockThreads, 0, stream>>>(
        src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
        static_cast<uint32_t>(plan.h_ld.size()), h_cnt, batch_out.b_eids.As<uint32_t>(),
        batch_out.b_offs.As<uint64_t>(), batch_out.b_dec.As<uint8_t>());
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    batch_out.count = h_cnt;
    return TENZZA_STRING_OK;
}

// Evaluates all long DICT_FSST entries (sentinels in `d_arr`) in bounded <= 128 MiB batches
// so high-selectivity patterns over wide URLs never exceed scratch budget or fall back.
template <typename SentinelT, typename EvalBatchFn>
inline int32_t RunHybridLdLongBatchedHost(const ExtStrInputDev &src, const HybridSegPlanHost &plan,
                                          const SentinelT *d_arr, SentinelT sentinel,
                                          int32_t device_id, hipStream_t stream,
                                          EvalBatchFn eval_batch_fn, uint32_t &total_long_out) {
    total_long_out = 0u;
    if (plan.ld_total_entries == 0u || plan.h_ld.empty()) return TENZZA_STRING_OK;
    ScopedDeviceBuf b_cnt(device_id, stream), b_eids(device_id, stream),
        b_lens(device_id, stream), b_offs(device_id, stream), b_scan(device_id, stream),
        b_dec(device_id, stream);
    if (!b_cnt.Alloc(8u) || HipFail(hipMemsetAsync(b_cnt.ptr, 0, 8u, stream))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    auto *d_cnt = b_cnt.As<uint32_t>();
    HybridLdCountLongEntriesKernel<SentinelT>
        <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
            d_arr, plan.ld_total_entries, sentinel, d_cnt);
    uint32_t h_cnt = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_cnt, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (h_cnt == 0u) return TENZZA_STRING_OK;
    total_long_out = h_cnt;

    if (!b_eids.Alloc(static_cast<uint64_t>(h_cnt) * sizeof(uint32_t)) ||
        !b_lens.Alloc(static_cast<uint64_t>(h_cnt) * sizeof(uint64_t)) ||
        !b_offs.Alloc((static_cast<uint64_t>(h_cnt) + 1ULL) * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_cnt + 1, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(b_offs.ptr, 0, sizeof(uint64_t), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    HybridLdCollectLongEntriesKernel<SentinelT>
        <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
            src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
            static_cast<uint32_t>(plan.h_ld.size()), plan.ld_total_entries, d_arr, sentinel, h_cnt,
            d_cnt + 1, b_eids.As<uint32_t>(), b_lens.As<uint64_t>());
    size_t scan_bytes = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(
            nullptr, scan_bytes, b_lens.As<uint64_t>(), b_offs.As<uint64_t>() + 1,
            static_cast<size_t>(h_cnt), stream)) ||
        !b_scan.Alloc(scan_bytes) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(
            b_scan.ptr, scan_bytes, b_lens.As<uint64_t>(), b_offs.As<uint64_t>() + 1,
            static_cast<size_t>(h_cnt), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    uint64_t h_total_dec = 0ULL;
    if (HipFail(hipMemcpyAsync(&h_total_dec, b_offs.As<uint64_t>() + h_cnt, sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    b_cnt.Reset();
    b_scan.Reset();

    constexpr uint64_t kMaxLongBatchBytes = 128ULL << 20;
    if (h_total_dec <= kMaxLongBatchBytes) {
        if (h_total_dec > 0ULL && !b_dec.Alloc(h_total_dec)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        HybridLdDecompressLongEntriesKernel<<<GridBlocksFor(h_cnt), kBlockThreads, 0, stream>>>(
            src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
            static_cast<uint32_t>(plan.h_ld.size()), h_cnt, b_eids.As<uint32_t>(),
            b_offs.As<uint64_t>(), b_dec.As<uint8_t>());
        if (HipFail(hipGetLastError())) {
            (void)hipStreamSynchronize(stream);
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const int32_t erc = eval_batch_fn(h_cnt, b_eids.As<uint32_t>(), b_offs.As<uint64_t>(),
                                          b_lens.As<uint64_t>(), b_dec.As<uint8_t>());
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        return erc;
    }

    // Large total long bytes: partition greedily into <= 128 MiB slices on host.
    std::vector<uint64_t> h_lens(h_cnt, 0ULL);
    if (HipFail(hipMemcpyAsync(h_lens.data(), b_lens.ptr,
                               static_cast<size_t>(h_cnt) * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    struct SliceSpan { uint32_t lo, hi; uint64_t bytes; };
    std::vector<SliceSpan> slices;
    uint64_t max_slice_bytes = 0ULL;
    uint32_t cur = 0u;
    while (cur < h_cnt) {
        uint32_t end = cur;
        uint64_t acc = 0ULL;
        while (end < h_cnt) {
            const uint64_t bl = h_lens[end];
            if (bl > (256ULL << 20)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
            if (end > cur && acc + bl > kMaxLongBatchBytes) break;
            acc += bl;
            ++end;
        }
        slices.push_back(SliceSpan{cur, end, acc});
        if (acc > max_slice_bytes) max_slice_bytes = acc;
        cur = end;
    }
    if (max_slice_bytes > 0ULL && !b_dec.Alloc(max_slice_bytes)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    std::vector<uint64_t> rel_offs;
    for (const SliceSpan &sl : slices) {
        const uint32_t bcnt = sl.hi - sl.lo;
        rel_offs.resize(static_cast<size_t>(bcnt) + 1u);
        uint64_t acc = 0ULL;
        for (uint32_t i = 0u; i < bcnt; ++i) {
            rel_offs[i] = acc;
            acc += h_lens[sl.lo + i];
        }
        rel_offs[bcnt] = acc;
        if (tenzza::runtime::StageH2DAsync(b_offs.ptr, rel_offs.data(),
                                           rel_offs.size() * sizeof(uint64_t), device_id,
                                           stream) != TENZZA_PRIM_OK) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint32_t *sub_eids = b_eids.As<uint32_t>() + sl.lo;
        const uint64_t *sub_lens = b_lens.As<uint64_t>() + sl.lo;
        HybridLdDecompressLongEntriesKernel<<<GridBlocksFor(bcnt), kBlockThreads, 0, stream>>>(
            src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
            static_cast<uint32_t>(plan.h_ld.size()), bcnt, sub_eids,
            b_offs.As<uint64_t>(), b_dec.As<uint8_t>());
        if (HipFail(hipGetLastError())) {
            (void)hipStreamSynchronize(stream);
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const int32_t erc = eval_batch_fn(bcnt, sub_eids, b_offs.As<uint64_t>(), sub_lens,
                                          b_dec.As<uint8_t>());
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        if (erc != TENZZA_STRING_OK) return erc;
    }
    return TENZZA_STRING_OK;
}

struct HybridLongFsstSliceSpan {
    uint32_t lo = 0u;
    uint32_t hi = 0u;
    uint64_t bytes = 0ULL;
};

struct HybridLongFsstIndex {
    uint32_t count = 0u;
    bool cached_single = false;
    ScopedDeviceBuf b_eids;
    ScopedDeviceBuf b_lens;
    ScopedDeviceBuf b_offs;
    ScopedDeviceBuf b_dec;
    std::vector<uint64_t> h_lens;
    std::vector<HybridLongFsstSliceSpan> slices;
    explicit HybridLongFsstIndex(int32_t dev_id = 0, hipStream_t s = nullptr)
        : b_eids(dev_id, s), b_lens(dev_id, s), b_offs(dev_id, s), b_dec(dev_id, s) {}
};

template <typename SentinelT>
inline int32_t CollectHybridLdLongIndexHost(const ExtStrInputDev &src,
                                            const HybridSegPlanHost &plan,
                                            const SentinelT *d_arr, SentinelT sentinel,
                                            int32_t device_id, hipStream_t stream,
                                            HybridLongFsstIndex &idx_out) {
    idx_out = HybridLongFsstIndex(device_id, stream);
    if (plan.ld_total_entries == 0u || plan.h_ld.empty()) return TENZZA_STRING_OK;
    ScopedDeviceBuf b_cnt(device_id, stream), b_scan(device_id, stream);
    if (!b_cnt.Alloc(8u) || HipFail(hipMemsetAsync(b_cnt.ptr, 0, 8u, stream))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    auto *d_cnt = b_cnt.As<uint32_t>();
    HybridLdCountLongEntriesKernel<SentinelT>
        <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
            d_arr, plan.ld_total_entries, sentinel, d_cnt);
    uint32_t h_cnt = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_cnt, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (h_cnt == 0u) return TENZZA_STRING_OK;

    if (!idx_out.b_eids.Alloc(static_cast<uint64_t>(h_cnt) * sizeof(uint32_t)) ||
        !idx_out.b_lens.Alloc(static_cast<uint64_t>(h_cnt) * sizeof(uint64_t)) ||
        !idx_out.b_offs.Alloc((static_cast<uint64_t>(h_cnt) + 1ULL) * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_cnt + 1, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(idx_out.b_offs.ptr, 0, sizeof(uint64_t), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    HybridLdCollectLongEntriesKernel<SentinelT>
        <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
            src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
            static_cast<uint32_t>(plan.h_ld.size()), plan.ld_total_entries, d_arr, sentinel, h_cnt,
            d_cnt + 1, idx_out.b_eids.As<uint32_t>(), idx_out.b_lens.As<uint64_t>());
    size_t scan_bytes = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(
            nullptr, scan_bytes, idx_out.b_lens.As<uint64_t>(), idx_out.b_offs.As<uint64_t>() + 1,
            static_cast<size_t>(h_cnt), stream)) ||
        !b_scan.Alloc(scan_bytes) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(
            b_scan.ptr, scan_bytes, idx_out.b_lens.As<uint64_t>(),
            idx_out.b_offs.As<uint64_t>() + 1, static_cast<size_t>(h_cnt), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    uint64_t h_total_dec = 0ULL;
    if (HipFail(hipMemcpyAsync(&h_total_dec, idx_out.b_offs.As<uint64_t>() + h_cnt,
                               sizeof(uint64_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    b_cnt.Reset();
    b_scan.Reset();
    idx_out.count = h_cnt;

    constexpr uint64_t kMaxLongBatchBytes = 128ULL << 20;
    if (h_total_dec <= kMaxLongBatchBytes) {
        if (h_total_dec > 0ULL && !idx_out.b_dec.Alloc(h_total_dec)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        HybridLdDecompressLongEntriesKernel<<<GridBlocksFor(h_cnt), kBlockThreads, 0, stream>>>(
            src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
            static_cast<uint32_t>(plan.h_ld.size()), h_cnt, idx_out.b_eids.As<uint32_t>(),
            idx_out.b_offs.As<uint64_t>(), idx_out.b_dec.As<uint8_t>());
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        idx_out.cached_single = true;
        return TENZZA_STRING_OK;
    }

    idx_out.h_lens.assign(h_cnt, 0ULL);
    if (HipFail(hipMemcpyAsync(idx_out.h_lens.data(), idx_out.b_lens.ptr,
                               static_cast<size_t>(h_cnt) * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    uint64_t max_slice_bytes = 0ULL;
    uint32_t cur = 0u;
    while (cur < h_cnt) {
        uint32_t end = cur;
        uint64_t acc = 0ULL;
        while (end < h_cnt) {
            const uint64_t bl = idx_out.h_lens[end];
            if (bl > (256ULL << 20)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
            if (end > cur && acc + bl > kMaxLongBatchBytes) break;
            acc += bl;
            ++end;
        }
        idx_out.slices.push_back(HybridLongFsstSliceSpan{cur, end, acc});
        if (acc > max_slice_bytes) max_slice_bytes = acc;
        cur = end;
    }
    if (max_slice_bytes > 0ULL && !idx_out.b_dec.Alloc(max_slice_bytes)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    return TENZZA_STRING_OK;
}

template <typename EvalBatchFn>
inline int32_t ForEachHybridLdLongBatchHost(const ExtStrInputDev &src,
                                            const HybridSegPlanHost &plan,
                                            HybridLongFsstIndex &idx, hipStream_t stream,
                                            EvalBatchFn eval_batch_fn) {
    if (idx.count == 0u) return TENZZA_STRING_OK;
    idx.b_eids.BindStream(stream);
    idx.b_lens.BindStream(stream);
    idx.b_offs.BindStream(stream);
    idx.b_dec.BindStream(stream);
    if (idx.cached_single) {
        return eval_batch_fn(idx.count, idx.b_eids.As<uint32_t>(), idx.b_offs.As<uint64_t>(),
                             idx.b_lens.As<uint64_t>(), idx.b_dec.As<uint8_t>());
    }
    std::vector<uint64_t> rel_offs;
    for (const HybridLongFsstSliceSpan &sl : idx.slices) {
        const uint32_t bcnt = sl.hi - sl.lo;
        rel_offs.resize(static_cast<size_t>(bcnt) + 1u);
        uint64_t acc = 0ULL;
        for (uint32_t i = 0u; i < bcnt; ++i) {
            rel_offs[i] = acc;
            acc += idx.h_lens[sl.lo + i];
        }
        rel_offs[bcnt] = acc;
        if (tenzza::runtime::StageH2DAsync(idx.b_offs.ptr, rel_offs.data(),
                                           rel_offs.size() * sizeof(uint64_t), idx.b_offs.dev,
                                           stream) != TENZZA_PRIM_OK) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint32_t *sub_eids = idx.b_eids.As<uint32_t>() + sl.lo;
        const uint64_t *sub_lens = idx.b_lens.As<uint64_t>() + sl.lo;
        HybridLdDecompressLongEntriesKernel<<<GridBlocksFor(bcnt), kBlockThreads, 0, stream>>>(
            src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
            static_cast<uint32_t>(plan.h_ld.size()), bcnt, sub_eids,
            idx.b_offs.As<uint64_t>(), idx.b_dec.As<uint8_t>());
        if (HipFail(hipGetLastError())) {
            (void)hipStreamSynchronize(stream);
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const int32_t erc = eval_batch_fn(bcnt, sub_eids, idx.b_offs.As<uint64_t>(), sub_lens,
                                          idx.b_dec.As<uint8_t>());
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        if (erc != TENZZA_STRING_OK) return erc;
    }
    return TENZZA_STRING_OK;
}

} // namespace tenzza::string::ext
