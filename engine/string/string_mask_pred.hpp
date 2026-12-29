// SPDX-License-Identifier: Apache-2.0
// Fused Multi-Predicate (1..8) Masked Direct-Bitmask String Predicate Evaluation (S1/S2/Dict).
// Included inside `namespace tenzza::string::s1 { namespace { ... } }` in `string_compressed_ops.hip`.
//
// Features:
//   1. Early input bitmask pushdown (`d_in_mask`): skips dead 64-bit words in 1 instruction and
//      skips dead rows before FSST/flat decode.
//   2. Direct bitmask output (`d_out_mask` with overwrite / in-place `&=` / in-place `|=`) via
//      portable `__syncthreads()` 64-bit word packing (zero byte-per-row BOOL/validity allocations).
//   3. Multi-predicate LocalDict & GlobalDict fusion: evaluates all 1..8 predicates in O(|dict|)
//      with short-circuit AND or disjunctive OR (plus SWAR fast path for literal CONTAINS),
//      O(|dict|) zero-match short-circuit, and ONE masked bitmask broadcast pass, with automatic
//      direct-entry bypass on ultra-sparse input masks.
// 100% NVIDIA CUDA & AMD ROCm HIP portable (wave32/wave64 safe, zero warp-mask intrinsics).
#pragma once

constexpr uint8_t kMaskFlagIntersect = 0x01u;
constexpr uint8_t kMaskFlagDisjunctive = 0x02u;
constexpr uint8_t kMaskFlagUnionOut = 0x04u;
constexpr int kMaskOutOverwrite = 0;
constexpr int kMaskOutIntersect = 1;
constexpr int kMaskOutUnion = 2;

struct MaskPredOpsDev {
    uint32_t num_ops;
    uint32_t _pad;
    int32_t op_kinds[TENZZA_STRING_MASK_PRED_MAX_OPS];
    CompiledPatternDev pats[TENZZA_STRING_MASK_PRED_MAX_OPS];
};
static_assert((sizeof(MaskPredOpsDev) % 4u) == 0u, "MaskPredOpsDev must be 4-byte aligned");

__device__ __forceinline__ void LoadMaskOpsToShared(const MaskPredOpsDev *__restrict__ d_ops,
                                                    MaskPredOpsDev &s_ops,
                                                    uint64_t *__restrict__ s_cm0,
                                                    const uint64_t *&cm0_ptr) {
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t kWords = static_cast<uint32_t>(sizeof(MaskPredOpsDev) / 4u);
    auto *dst = reinterpret_cast<uint32_t *>(&s_ops);
    const auto *src = reinterpret_cast<const uint32_t *>(d_ops);
    for (uint32_t i = tid; i < kWords; i += kBlockThreads) {
        dst[i] = src[i];
    }
    __syncthreads();
    cm0_ptr = nullptr;
    if (s_ops.num_ops > 0u && s_ops.pats[0].use_shift_and && s_ops.pats[0].d_char_mask) {
        s_cm0[tid] = s_ops.pats[0].d_char_mask[tid];
        cm0_ptr = s_cm0;
    }
    __syncthreads();
}

template <bool kDisjunctive>
__device__ __forceinline__ bool EvalFlatMultiPred(const MaskPredOpsDev &ops, uint32_t start_k,
                                                  const uint8_t *ptr, uint32_t len,
                                                  const uint64_t *cm0_ptr) {
    for (uint32_t k = start_k; k < ops.num_ops; ++k) {
        const CompiledPatternDev &cp = ops.pats[k];
        const uint64_t *cm = (k == 0u && cm0_ptr) ? cm0_ptr : cp.d_char_mask;
        const bool matched = FlatEvalPredicate(ops.op_kinds[k], ptr, len, cp, cm);
        if constexpr (kDisjunctive) {
            if (matched) return true;
        } else {
            if (!matched) return false;
        }
    }
    return !kDisjunctive;
}

template <bool kDisjunctive>
__device__ __forceinline__ bool EvalFsstMultiPred(const MaskPredOpsDev &ops,
                                                  const uint8_t *seg_bytes, uint32_t coff,
                                                  uint32_t clen, const uint64_t *s_sym,
                                                  const uint8_t *s_slen, const uint64_t *cm0_ptr) {
    for (uint32_t k = 0u; k < ops.num_ops; ++k) {
        const int32_t op = ops.op_kinds[k];
        const CompiledPatternDev &cp = ops.pats[k];
        bool matched = false;
        if (cp.total_len == 0u && op >= TENZZA_STR_OP_EQ && op <= TENZZA_STR_OP_GE) {
            matched = (op == TENZZA_STR_OP_EQ || op == TENZZA_STR_OP_LE)
                          ? (clen == 0u)
                          : ((op == TENZZA_STR_OP_NEQ || op == TENZZA_STR_OP_GT)
                                 ? (clen > 0u)
                                 : (op == TENZZA_STR_OP_GE));
        } else if (cp.has_wildcard != 0u) {
            matched = FsstEvalLikeWildcardUtf8(op, seg_bytes, coff, clen, s_sym, s_slen, cp);
        } else {
            const uint64_t *cm = (k == 0u && cm0_ptr) ? cm0_ptr : cp.d_char_mask;
            matched = FsstEvalPredicate(op, seg_bytes, coff, clen, s_sym, s_slen, cp, cm);
        }
        if constexpr (kDisjunctive) {
            if (matched) return true;
        } else {
            if (!matched) return false;
        }
    }
    return !kDisjunctive;
}

template <int kOutMode>
__device__ __forceinline__ void PackAndWriteMaskBits256(uint8_t *__restrict__ s_bits,
                                                        uint8_t match_bit, uint64_t w_base,
                                                        uint64_t n,
                                                        uint64_t *__restrict__ d_out_mask) {
    const uint32_t tid = threadIdx.x;
    s_bits[tid] = match_bit;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t w = w_base + static_cast<uint64_t>(tid);
        if ((w << 6u) < n) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            for (uint32_t b = 0u; b < 64u; ++b) {
                if (s_bits[base + b] != 0u) word |= (1ULL << b);
            }
            if constexpr (kOutMode == kMaskOutIntersect) {
                d_out_mask[w] &= word;
            } else if constexpr (kOutMode == kMaskOutUnion) {
                d_out_mask[w] |= word;
            } else {
                d_out_mask[w] = word;
            }
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(kBlockThreads) void CountMaskActiveBitsKernel(
    const uint64_t *__restrict__ d_in_mask, uint64_t n, unsigned long long *__restrict__ d_count) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t nw = (n + 63ULL) >> 6u;
    const uint64_t rem_bits = n & 63ULL;
    const uint64_t last_mask = (rem_bits == 0ULL) ? ~0ULL : ((1ULL << rem_bits) - 1ULL);
    uint64_t local_cnt = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; w < nw;
         w += stride) {
        uint64_t word = d_in_mask[w];
        if (w + 1ULL == nw) word &= last_mask;
        local_cnt += static_cast<uint64_t>(__popcll(word));
    }
    s_sum[tid] = local_cnt;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] > 0ULL) {
        atomicAdd(d_count, static_cast<unsigned long long>(s_sum[0]));
    }
}

// Multi-predicate O(|dict|) LocalDict evaluator.
// When kAndExisting is true, skips entries already zeroed (e.g. by SWAR op 0) and starts at op 1.
template <bool kAndExisting, bool kDisjunctive>
__global__ __launch_bounds__(kBlockThreads) void LocalDictEntryMultiPredKernel(
    NativeS1View v, const SegTile *__restrict__ tiles, uint32_t num_tiles,
    const MaskPredOpsDev *__restrict__ d_ops, uint8_t *__restrict__ d_epred,
    uint32_t *__restrict__ d_any_match) {
    __shared__ MaskPredOpsDev s_ops;
    __shared__ uint64_t s_cm0[256];
    __shared__ uint32_t s_blk_match;
    const uint64_t *cm0_ptr = nullptr;
    LoadMaskOpsToShared(d_ops, s_ops, s_cm0, cm0_ptr);

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_blk_match = 0u;
    __syncthreads();
    uint32_t local_match = 0u;
    const uint32_t start_k = kAndExisting ? 1u : 0u;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const auto sv =
            ::tenzza::storage::VNativeDictSegView::FromSeg(seg, nullptr, v.d_idx, v.d_bytes);
        const uint64_t w_off = seg.weights_off;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t code = tile.start + k;
            if constexpr (kAndExisting) {
                if (d_epred[w_off + code] == 0u) continue;
            }
            const auto sp = sv.ReadEntryRaw(code);
            const uint8_t ok =
                (!sp.is_null &&
                 EvalFlatMultiPred<kDisjunctive>(s_ops, start_k, sp.ptr, sp.len, cm0_ptr))
                    ? 1u
                    : 0u;
            if constexpr (kAndExisting) {
                if (ok == 0u) d_epred[w_off + code] = 0u;
                else local_match = 1u;
            } else {
                d_epred[w_off + code] = ok;
                if (ok != 0u) local_match = 1u;
            }
        }
    }
    if (local_match != 0u) atomicOr(&s_blk_match, 1u);
    __syncthreads();
    if (tid == 0u && s_blk_match != 0u && d_any_match != nullptr) atomicOr(d_any_match, 1u);
}

// Multi-predicate O(|dict|) DICT_FSST evaluator (decodes each unique FSST dict entry once).
template <bool kDisjunctive>
__global__ __launch_bounds__(kBlockThreads) void DictFsstEntryMultiPredKernel(
    NativeS1View v, const SegTile *__restrict__ tiles, uint32_t num_tiles,
    const MaskPredOpsDev *__restrict__ d_ops, uint8_t *__restrict__ d_epred,
    uint32_t *__restrict__ d_any_match) {
    __shared__ MaskPredOpsDev s_ops;
    __shared__ uint64_t s_cm0[256];
    __shared__ ::tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint32_t s_blk_match;
    const uint64_t *cm0_ptr = nullptr;
    LoadMaskOpsToShared(d_ops, s_ops, s_cm0, cm0_ptr);

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_blk_match = 0u;
    __syncthreads();
    uint32_t local_match = 0u;
    uint32_t loaded_fsst_seg = ::tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const auto sv =
            ::tenzza::storage::VNativeDictSegView::FromSeg(seg, nullptr, v.d_idx, v.d_bytes);
        if (sv.IsFsst()) {
            s_fsst.Load(v.d_fsst_syms, v.d_fsst_slens, seg.fsst_seg_id, loaded_fsst_seg);
        }
        const uint64_t w_off = seg.weights_off;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t code = tile.start + k;
            if (sv.IsNullCode(code) || !sv.idx_buf) {
                d_epred[w_off + code] = 0u;
                continue;
            }
            const auto sp = sv.ReadEntryRaw(code);
            if (sp.is_null != 0u) {
                d_epred[w_off + code] = 0u;
                continue;
            }
            const uint32_t cl = (sv.IsFsst() && sp.ptr != nullptr) ? sp.len : 0u;
            const uint32_t co = (cl > 0u) ? static_cast<uint32_t>(sp.ptr - sv.seg_bytes) : 0u;
            const uint8_t ok =
                EvalFsstMultiPred<kDisjunctive>(s_ops, sv.seg_bytes, co, cl, s_fsst.sym,
                                                s_fsst.slen, cm0_ptr)
                    ? 1u
                    : 0u;
            d_epred[w_off + code] = ok;
            if (ok != 0u) local_match = 1u;
        }
    }
    if (local_match != 0u) atomicOr(&s_blk_match, 1u);
    __syncthreads();
    if (tid == 0u && s_blk_match != 0u && d_any_match != nullptr) atomicOr(d_any_match, 1u);
}

// Unified single-pass masked bitmask kernel over TENZZA_COL_VARCHAR_NATIVE_COMP (LocalDict/FSST/Uncomp).
// Iterates block-contiguous 256-row chunks (4 aligned 64-bit words) so FSST symbol tables stay
// resident in shared memory across consecutive chunks within a segment.
template <bool kHasInMask, int kOutMode, bool kDisjunctive>
__global__ __launch_bounds__(kBlockThreads) void NativeCompMaskPredBitmaskKernel(
    NativeS1View v, uint64_t n, const MaskPredOpsDev *__restrict__ d_ops,
    const uint8_t *__restrict__ d_epred, const uint64_t *__restrict__ d_in_mask,
    uint64_t *__restrict__ d_out_mask) {
    __shared__ MaskPredOpsDev s_ops;
    __shared__ uint64_t s_cm0[256];
    __shared__ ::tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint8_t s_bits[kBlockThreads];
    __shared__ uint64_t s_in_w[4];
    if constexpr (!kHasInMask) {
        (void)s_in_w;
        (void)d_in_mask;
    }

    const uint64_t *cm0_ptr = nullptr;
    LoadMaskOpsToShared(d_ops, s_ops, s_cm0, cm0_ptr);

    const uint32_t tid = threadIdx.x;
    const uint64_t num_chunks = (n + kBlockThreads - 1ULL) / kBlockThreads;
    const uint64_t gdim = static_cast<uint64_t>(gridDim.x);
    const uint64_t bidx = static_cast<uint64_t>(blockIdx.x);
    const uint64_t q = num_chunks / gdim;
    const uint64_t rem = num_chunks % gdim;
    const uint64_t c_begin = q * bidx + (bidx < rem ? bidx : rem);
    const uint64_t c_end = c_begin + q + (bidx < rem ? 1ULL : 0ULL);

    uint32_t seg_idx = 0xFFFFFFFFu;
    VarcharNativeSegDesc seg{};
    uint64_t seg_end = 0ULL;
    uint32_t loaded_fsst_seg = ::tenzza::storage::BlockFsstSymCache::kUnloadedSeg;

    for (uint64_t c = c_begin; c < c_end; ++c) {
        const uint64_t base = c * static_cast<uint64_t>(kBlockThreads);
        const uint64_t w_base = c << 2u;
        if constexpr (kHasInMask) {
            if (tid < 4u) {
                const uint64_t w = w_base + static_cast<uint64_t>(tid);
                s_in_w[tid] = ((w << 6u) < n) ? d_in_mask[w] : 0ULL;
            }
            __syncthreads();
            if ((s_in_w[0] | s_in_w[1] | s_in_w[2] | s_in_w[3]) == 0ULL) {
                if constexpr (kOutMode != kMaskOutUnion) {
                    if (tid < 4u && d_out_mask != d_in_mask) {
                        const uint64_t w = w_base + static_cast<uint64_t>(tid);
                        if ((w << 6u) < n) d_out_mask[w] = 0ULL;
                    }
                }
                __syncthreads();
                continue;
            }
        }

        const uint64_t chunk_end =
            (n - base < static_cast<uint64_t>(kBlockThreads)) ? n : (base + kBlockThreads);
        UpdateCachedVNativeSeg(v, base, seg_idx, seg, seg_end);
        const bool whole_chunk_in_seg =
            (seg_idx < v.num_segs) && (base >= seg.row_start) && (chunk_end <= seg_end);

        if (whole_chunk_in_seg &&
            (::tenzza::storage::IsFsstFlatSeg(seg) ||
             (::tenzza::storage::IsDictFsstSeg(seg) && d_epred == nullptr)) &&
            ::tenzza::storage::HasFsstSymtable(seg)) {
            s_fsst.Load(v.d_fsst_syms, v.d_fsst_slens, seg.fsst_seg_id, loaded_fsst_seg);
        }

        const uint64_t row = base + static_cast<uint64_t>(tid);
        uint8_t match_bit = 0u;
        bool active = (row < n);
        if constexpr (kHasInMask) {
            active = active && (((s_in_w[tid >> 6u] >> (tid & 63u)) & 1ULL) != 0ULL);
        }

        if (active) {
            if (whole_chunk_in_seg) {
                if (seg.valid_kind != TENZZA_VALID_ALL_NULL) {
                    const uint32_t r = static_cast<uint32_t>(row - seg.row_start);
                    if (::tenzza::storage::IsLocalDictSeg(seg) ||
                        (::tenzza::storage::IsDictFsstSeg(seg) && d_epred != nullptr)) {
                        uint32_t code = 0u;
                        const bool has_code =
                            ::tenzza::storage::VNativeDictSegView::FromSeg(
                                seg, v.d_packed, nullptr, nullptr, nullptr, v.d_valid_bits)
                                .ReadCode(r, code);
                        if (has_code) {
                            if (d_epred != nullptr) {
                                match_bit = (d_epred[seg.weights_off + code] != 0u) ? 1u : 0u;
                            } else {
                                const auto sp = ::tenzza::storage::VNativeDictSegView::ReadEntryFromBuffers(
                                    code, seg.num_entries, seg.empty_code, seg.bytes_len,
                                    v.d_idx + seg.idx_off, v.d_bytes + seg.bytes_off);
                                match_bit =
                                    (!sp.is_null &&
                                     EvalFlatMultiPred<kDisjunctive>(s_ops, 0u, sp.ptr, sp.len,
                                                                     cm0_ptr))
                                        ? 1u
                                        : 0u;
                            }
                        }
                    } else if (::tenzza::storage::IsFsstEncodedSeg(seg)) {
                        if (ValidityBitIsValid(seg.valid_kind, SegValidPtr(v, seg), r)) {
                            bool ok_v = true;
                            uint32_t cl = 0u, co = 0u;
                            if (::tenzza::storage::IsDictFsstSeg(seg)) {
                                uint32_t code = 0u;
                                ok_v = ::tenzza::storage::VNativeDictSegView::FromSeg(
                                           seg, v.d_packed, nullptr, nullptr, nullptr,
                                           v.d_valid_bits)
                                           .ReadCode(r, code);
                                if (ok_v && ::tenzza::storage::HasDictFsstSymtable(seg)) {
                                    const uint8_t *sbytes = v.d_bytes + seg.bytes_off;
                                    const auto sp = ::tenzza::storage::VNativeDictSegView::ReadEntryFromBuffers(
                                        code, seg.num_entries, seg.empty_code, seg.bytes_len,
                                        v.d_idx + seg.idx_off, sbytes);
                                    ok_v = (sp.is_null == 0u);
                                    if (ok_v && sp.len > 0u && sp.ptr != nullptr) {
                                        co = static_cast<uint32_t>(sp.ptr - sbytes);
                                        cl = sp.len;
                                    }
                                }
                            } else {
                                cl = (seg.has_symtable && v.d_fsst_clens)
                                         ? v.d_fsst_clens[seg.fsst_row_off + r]
                                         : 0u;
                                co = (cl > 0u && v.d_fsst_coffs)
                                         ? v.d_fsst_coffs[seg.fsst_row_off + r]
                                         : 0u;
                            }
                            if (ok_v) {
                                match_bit =
                                    EvalFsstMultiPred<kDisjunctive>(s_ops, v.d_bytes + seg.bytes_off,
                                                                    co, cl, s_fsst.sym, s_fsst.slen,
                                                                    cm0_ptr)
                                        ? 1u
                                        : 0u;
                            }
                        }
                    } else {
                        const auto sp = ReadUncompRow(v, seg, r);
                        match_bit = (!sp.is_null &&
                                     EvalFlatMultiPred<kDisjunctive>(s_ops, 0u, sp.ptr, sp.len,
                                                                     cm0_ptr))
                                        ? 1u
                                        : 0u;
                    }
                }
            } else {
                const uint32_t rs_idx = FindVNativeSegIdx(v, row);
                if (rs_idx < v.num_segs) {
                    const VarcharNativeSegDesc rseg = v.d_segs[rs_idx];
                    if (rseg.valid_kind != TENZZA_VALID_ALL_NULL) {
                        const uint32_t rr = static_cast<uint32_t>(row - rseg.row_start);
                        if (::tenzza::storage::IsLocalDictSeg(rseg) ||
                            (::tenzza::storage::IsDictFsstSeg(rseg) && d_epred != nullptr)) {
                            uint32_t code = 0u;
                            const bool has_code =
                                ::tenzza::storage::VNativeDictSegView::FromSeg(
                                    rseg, v.d_packed, nullptr, nullptr, nullptr, v.d_valid_bits)
                                    .ReadCode(rr, code);
                            if (has_code) {
                                if (d_epred != nullptr) {
                                    match_bit = (d_epred[rseg.weights_off + code] != 0u) ? 1u : 0u;
                                } else {
                                    const auto sp = ::tenzza::storage::VNativeDictSegView::ReadEntryFromBuffers(
                                        code, rseg.num_entries, rseg.empty_code, rseg.bytes_len,
                                        v.d_idx + rseg.idx_off, v.d_bytes + rseg.bytes_off);
                                    match_bit =
                                        (!sp.is_null &&
                                         EvalFlatMultiPred<kDisjunctive>(s_ops, 0u, sp.ptr, sp.len,
                                                                         cm0_ptr))
                                            ? 1u
                                            : 0u;
                                }
                            }
                        } else if (::tenzza::storage::IsFsstEncodedSeg(rseg)) {
                            if (ValidityBitIsValid(rseg.valid_kind, SegValidPtr(v, rseg), rr)) {
                                bool ok_v = true;
                                uint32_t cl = 0u, co = 0u;
                                if (::tenzza::storage::IsDictFsstSeg(rseg)) {
                                    uint32_t code = 0u;
                                    ok_v = ::tenzza::storage::VNativeDictSegView::FromSeg(
                                               rseg, v.d_packed, nullptr, nullptr, nullptr,
                                               v.d_valid_bits)
                                               .ReadCode(rr, code);
                                    if (ok_v && ::tenzza::storage::HasDictFsstSymtable(rseg)) {
                                        const uint8_t *sbytes = v.d_bytes + rseg.bytes_off;
                                        const auto sp = ::tenzza::storage::VNativeDictSegView::ReadEntryFromBuffers(
                                            code, rseg.num_entries, rseg.empty_code, rseg.bytes_len,
                                            v.d_idx + rseg.idx_off, sbytes);
                                        ok_v = (sp.is_null == 0u);
                                        if (ok_v && sp.len > 0u && sp.ptr != nullptr) {
                                            co = static_cast<uint32_t>(sp.ptr - sbytes);
                                            cl = sp.len;
                                        }
                                    }
                                } else {
                                    cl = (rseg.has_symtable && v.d_fsst_clens)
                                             ? v.d_fsst_clens[rseg.fsst_row_off + rr]
                                             : 0u;
                                    co = (cl > 0u && v.d_fsst_coffs)
                                             ? v.d_fsst_coffs[rseg.fsst_row_off + rr]
                                             : 0u;
                                }
                                if (ok_v) {
                                    const size_t fbase = static_cast<size_t>(rseg.fsst_seg_id) * 256u;
                                    const uint64_t *gsym =
                                        rseg.has_symtable ? (v.d_fsst_syms + fbase) : nullptr;
                                    const uint8_t *gslen =
                                        rseg.has_symtable ? (v.d_fsst_slens + fbase) : nullptr;
                                    match_bit =
                                        EvalFsstMultiPred<kDisjunctive>(s_ops,
                                                                        v.d_bytes + rseg.bytes_off,
                                                                        co, cl, gsym, gslen, cm0_ptr)
                                            ? 1u
                                            : 0u;
                                }
                            }
                        } else {
                            const auto sp = ReadUncompRow(v, rseg, rr);
                            match_bit = (!sp.is_null &&
                                         EvalFlatMultiPred<kDisjunctive>(s_ops, 0u, sp.ptr, sp.len,
                                                                         cm0_ptr))
                                            ? 1u
                                            : 0u;
                        }
                    }
                }
            }
        }

        PackAndWriteMaskBits256<kOutMode>(s_bits, match_bit, w_base, n, d_out_mask);
    }
}

// Multi-predicate O(|dict|) GlobalDict evaluator (codes 0..num_unique).
template <bool kDisjunctive>
__global__ __launch_bounds__(kBlockThreads) void GlobalDictEntryMultiPredKernel(
    const uint8_t *__restrict__ dict_bytes, const uint32_t *__restrict__ dict_off,
    const uint32_t *__restrict__ dict_len, uint32_t num_unique,
    const MaskPredOpsDev *__restrict__ d_ops, uint8_t *__restrict__ d_epred,
    uint32_t *__restrict__ d_any_match) {
    __shared__ MaskPredOpsDev s_ops;
    __shared__ uint64_t s_cm0[256];
    __shared__ uint32_t s_blk_match;
    const uint64_t *cm0_ptr = nullptr;
    LoadMaskOpsToShared(d_ops, s_ops, s_cm0, cm0_ptr);

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_blk_match = 0u;
    __syncthreads();
    uint32_t local_match = 0u;
    const uint64_t num_entries = static_cast<uint64_t>(num_unique) + 1ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t c = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; c < num_entries;
         c += stride) {
        const uint32_t off = (c > 0ULL && dict_off) ? dict_off[c] : 0u;
        const uint32_t len = (c > 0ULL && dict_len) ? dict_len[c] : 0u;
        const uint8_t *ptr = (len > 0u && dict_bytes) ? (dict_bytes + off) : nullptr;
        const uint8_t ok = EvalFlatMultiPred<kDisjunctive>(s_ops, 0u, ptr, len, cm0_ptr) ? 1u : 0u;
        d_epred[c] = ok;
        if (ok != 0u) local_match = 1u;
    }
    if (local_match != 0u) atomicOr(&s_blk_match, 1u);
    __syncthreads();
    if (tid == 0u && s_blk_match != 0u && d_any_match != nullptr) atomicOr(d_any_match, 1u);
}

// Masked single-pass GlobalDict bitmask kernel (uses O(|dict|) LUT or direct entry eval on sparse mask).
template <bool kHasInMask, int kOutMode, bool kDisjunctive>
__global__ __launch_bounds__(kBlockThreads) void GlobalDictMaskPredBitmaskKernel(
    const uint32_t *__restrict__ d_row_codes, const uint8_t *__restrict__ dict_bytes,
    const uint32_t *__restrict__ dict_off, const uint32_t *__restrict__ dict_len, uint64_t n,
    uint32_t num_unique, const MaskPredOpsDev *__restrict__ d_ops,
    const uint8_t *__restrict__ d_epred, const uint64_t *__restrict__ d_in_mask,
    uint64_t *__restrict__ d_out_mask) {
    __shared__ MaskPredOpsDev s_ops;
    __shared__ uint64_t s_cm0[256];
    __shared__ uint8_t s_bits[kBlockThreads];
    __shared__ uint64_t s_in_w[4];
    if constexpr (!kHasInMask) {
        (void)s_in_w;
        (void)d_in_mask;
    }

    const uint64_t *cm0_ptr = nullptr;
    if (d_epred == nullptr) {
        LoadMaskOpsToShared(d_ops, s_ops, s_cm0, cm0_ptr);
    }

    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < n;
         base += block_stride) {
        const uint64_t w_base = base >> 6u;
        if constexpr (kHasInMask) {
            if (tid < 4u) {
                const uint64_t w = w_base + static_cast<uint64_t>(tid);
                s_in_w[tid] = ((w << 6u) < n) ? d_in_mask[w] : 0ULL;
            }
            __syncthreads();
            if ((s_in_w[0] | s_in_w[1] | s_in_w[2] | s_in_w[3]) == 0ULL) {
                if constexpr (kOutMode != kMaskOutUnion) {
                    if (tid < 4u && d_out_mask != d_in_mask) {
                        const uint64_t w = w_base + static_cast<uint64_t>(tid);
                        if ((w << 6u) < n) d_out_mask[w] = 0ULL;
                    }
                }
                __syncthreads();
                continue;
            }
        }

        const uint64_t row = base + static_cast<uint64_t>(tid);
        uint8_t match_bit = 0u;
        bool active = (row < n);
        if constexpr (kHasInMask) {
            active = active && (((s_in_w[tid >> 6u] >> (tid & 63u)) & 1ULL) != 0ULL);
        }
        if (active) {
            const uint32_t code = d_row_codes[row];
            if (code != 0xFFFFFFFFu) {
                const uint32_t c = (code <= num_unique) ? code : 0u;
                if (d_epred != nullptr) {
                    match_bit = (d_epred[c] != 0u) ? 1u : 0u;
                } else {
                    const uint32_t off = (c > 0u && dict_off) ? dict_off[c] : 0u;
                    const uint32_t len = (c > 0u && dict_len) ? dict_len[c] : 0u;
                    const uint8_t *ptr = (len > 0u && dict_bytes) ? (dict_bytes + off) : nullptr;
                    match_bit =
                        EvalFlatMultiPred<kDisjunctive>(s_ops, 0u, ptr, len, cm0_ptr) ? 1u : 0u;
                }
            }
        }
        PackAndWriteMaskBits256<kOutMode>(s_bits, match_bit, w_base, n, d_out_mask);
    }
}

// Masked single-pass FLAT VARCHAR bitmask kernel (skips dead 64-bit words and dead rows).
template <bool kHasInMask, int kOutMode, bool kDisjunctive>
__global__ __launch_bounds__(kBlockThreads) void FlatMaskPredBitmaskKernel(
    const uint8_t *__restrict__ chars, const uint32_t *__restrict__ offsets,
    const uint32_t *__restrict__ lengths, const uint64_t *__restrict__ valid_bits,
    uint64_t byte_count, uint64_t n, const MaskPredOpsDev *__restrict__ d_ops,
    const uint64_t *__restrict__ d_in_mask, uint64_t *__restrict__ d_out_mask,
    uint32_t *__restrict__ d_err) {
    __shared__ MaskPredOpsDev s_ops;
    __shared__ uint64_t s_cm0[256];
    __shared__ uint8_t s_bits[kBlockThreads];
    __shared__ uint64_t s_in_w[4];
    if constexpr (!kHasInMask) {
        (void)s_in_w;
        (void)d_in_mask;
    }

    const uint64_t *cm0_ptr = nullptr;
    LoadMaskOpsToShared(d_ops, s_ops, s_cm0, cm0_ptr);

    const uint32_t tid = threadIdx.x;
    uint32_t l_err = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < n;
         base += block_stride) {
        const uint64_t w_base = base >> 6u;
        if constexpr (kHasInMask) {
            if (tid < 4u) {
                const uint64_t w = w_base + static_cast<uint64_t>(tid);
                s_in_w[tid] = ((w << 6u) < n) ? d_in_mask[w] : 0ULL;
            }
            __syncthreads();
            if ((s_in_w[0] | s_in_w[1] | s_in_w[2] | s_in_w[3]) == 0ULL) {
                if constexpr (kOutMode != kMaskOutUnion) {
                    if (tid < 4u && d_out_mask != d_in_mask) {
                        const uint64_t w = w_base + static_cast<uint64_t>(tid);
                        if ((w << 6u) < n) d_out_mask[w] = 0ULL;
                    }
                }
                __syncthreads();
                continue;
            }
        }

        const uint64_t row = base + static_cast<uint64_t>(tid);
        uint8_t match_bit = 0u;
        bool active = (row < n);
        if constexpr (kHasInMask) {
            active = active && (((s_in_w[tid >> 6u] >> (tid & 63u)) & 1ULL) != 0ULL);
        }
        if (active) {
            const bool valid =
                (valid_bits == nullptr) || (((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL);
            if (valid) {
                uint32_t off = 0u, len = 0u;
                if (!ReadFlatRowSpan(offsets, lengths, byte_count, row, off, len)) {
                    l_err = 1u;
                } else {
                    const uint8_t *ptr = (len > 0u && chars) ? (chars + off) : nullptr;
                    match_bit =
                        EvalFlatMultiPred<kDisjunctive>(s_ops, 0u, ptr, len, cm0_ptr) ? 1u : 0u;
                }
            }
        }
        PackAndWriteMaskBits256<kOutMode>(s_bits, match_bit, w_base, n, d_out_mask);
    }
    if (l_err != 0u && d_err != nullptr) atomicOr(d_err, 1u);
}

template <bool kHasInMask, bool kDisjunctive>
inline void LaunchNativeCompMaskBitmask(uint32_t grid, hipStream_t stream, int out_mode,
                                        NativeS1View nv, uint64_t n, const MaskPredOpsDev *d_ops,
                                        const uint8_t *d_epred, const uint64_t *d_in_mask,
                                        uint64_t *d_out_mask) {
    if (out_mode == kMaskOutIntersect) {
        NativeCompMaskPredBitmaskKernel<kHasInMask, kMaskOutIntersect, kDisjunctive>
            <<<grid, kBlockThreads, 0, stream>>>(nv, n, d_ops, d_epred, d_in_mask, d_out_mask);
    } else if (out_mode == kMaskOutUnion) {
        NativeCompMaskPredBitmaskKernel<kHasInMask, kMaskOutUnion, kDisjunctive>
            <<<grid, kBlockThreads, 0, stream>>>(nv, n, d_ops, d_epred, d_in_mask, d_out_mask);
    } else {
        NativeCompMaskPredBitmaskKernel<kHasInMask, kMaskOutOverwrite, kDisjunctive>
            <<<grid, kBlockThreads, 0, stream>>>(nv, n, d_ops, d_epred, d_in_mask, d_out_mask);
    }
}

template <bool kHasInMask, bool kDisjunctive>
inline void LaunchGlobalDictMaskBitmask(uint32_t grid, hipStream_t stream, int out_mode,
                                        const uint32_t *d_row_codes, const uint8_t *d_dict_bytes,
                                        const uint32_t *d_dict_off, const uint32_t *d_dict_len,
                                        uint64_t n, uint32_t num_unique,
                                        const MaskPredOpsDev *d_ops, const uint8_t *d_epred,
                                        const uint64_t *d_in_mask, uint64_t *d_out_mask) {
    if (out_mode == kMaskOutIntersect) {
        GlobalDictMaskPredBitmaskKernel<kHasInMask, kMaskOutIntersect, kDisjunctive>
            <<<grid, kBlockThreads, 0, stream>>>(d_row_codes, d_dict_bytes, d_dict_off, d_dict_len,
                                                 n, num_unique, d_ops, d_epred, d_in_mask,
                                                 d_out_mask);
    } else if (out_mode == kMaskOutUnion) {
        GlobalDictMaskPredBitmaskKernel<kHasInMask, kMaskOutUnion, kDisjunctive>
            <<<grid, kBlockThreads, 0, stream>>>(d_row_codes, d_dict_bytes, d_dict_off, d_dict_len,
                                                 n, num_unique, d_ops, d_epred, d_in_mask,
                                                 d_out_mask);
    } else {
        GlobalDictMaskPredBitmaskKernel<kHasInMask, kMaskOutOverwrite, kDisjunctive>
            <<<grid, kBlockThreads, 0, stream>>>(d_row_codes, d_dict_bytes, d_dict_off, d_dict_len,
                                                 n, num_unique, d_ops, d_epred, d_in_mask,
                                                 d_out_mask);
    }
}

template <bool kHasInMask, bool kDisjunctive>
inline void LaunchFlatMaskBitmask(uint32_t grid, hipStream_t stream, int out_mode,
                                  const uint8_t *chars, const uint32_t *offsets,
                                  const uint32_t *lengths, const uint64_t *vbits,
                                  uint64_t byte_count, uint64_t n, const MaskPredOpsDev *d_ops,
                                  const uint64_t *d_in_mask, uint64_t *d_out_mask,
                                  uint32_t *d_err) {
    if (out_mode == kMaskOutIntersect) {
        FlatMaskPredBitmaskKernel<kHasInMask, kMaskOutIntersect, kDisjunctive>
            <<<grid, kBlockThreads, 0, stream>>>(chars, offsets, lengths, vbits, byte_count, n,
                                                 d_ops, d_in_mask, d_out_mask, d_err);
    } else if (out_mode == kMaskOutUnion) {
        FlatMaskPredBitmaskKernel<kHasInMask, kMaskOutUnion, kDisjunctive>
            <<<grid, kBlockThreads, 0, stream>>>(chars, offsets, lengths, vbits, byte_count, n,
                                                 d_ops, d_in_mask, d_out_mask, d_err);
    } else {
        FlatMaskPredBitmaskKernel<kHasInMask, kMaskOutOverwrite, kDisjunctive>
            <<<grid, kBlockThreads, 0, stream>>>(chars, offsets, lengths, vbits, byte_count, n,
                                                 d_ops, d_in_mask, d_out_mask, d_err);
    }
}

inline int32_t ZeroOutMaskUnconditional(uint64_t n, uint64_t *d_out_mask, hipStream_t stream) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    if (nw > 0ULL &&
        HipFail(hipMemsetAsync(d_out_mask, 0, static_cast<size_t>(nw) * sizeof(uint64_t),
                               stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    return TENZZA_STRING_OK;
}

inline int32_t ClearOutMaskIfZeroActive(uint64_t n, const uint64_t *d_in_mask,
                                        uint64_t *d_out_mask, hipStream_t stream) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    if (d_out_mask != d_in_mask) {
        if (HipFail(hipMemsetAsync(d_out_mask, 0, static_cast<size_t>(nw) * sizeof(uint64_t),
                                   stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    } else if ((n & 63ULL) != 0ULL && nw > 0ULL) {
        if (HipFail(hipMemsetAsync(d_out_mask + (nw - 1ULL), 0, sizeof(uint64_t), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    }
    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    return TENZZA_STRING_OK;
}

inline int32_t EvalPredBitmaskNativeComp(const GpuVarcharNativeCompCol &col,
                                         std::vector<HostPreparedPattern> &hps,
                                         const int32_t *op_kinds, uint32_t num_ops,
                                         const uint64_t *d_in_mask, uint64_t *d_out_mask,
                                         int out_mode, bool disjunctive, int32_t device_id) {
    const uint64_t n = col.total_rows;
    if (n == 0ULL) return TENZZA_STRING_OK;

    const size_t total_dict = static_cast<size_t>(col.total_local_entries);
    const auto elig = ::tenzza::storage::CheckVNativeDictEligibility(col, true);
    const bool has_plain_ld = elig.has_plain_local_dict;
    const bool dict_fsst_lut_ok = elig.dict_fsst_lut_ok;
    const uint64_t total_ld_bytes = elig.plain_local_dict_bytes;
    const bool op0_is_swar =
        (!disjunctive || num_ops == 1u) && (total_dict > 0u) && has_plain_ld &&
        (hps[0].dev.has_wildcard == 0u) && (hps[0].dev.num_segments == 1u) &&
        (hps[0].dev.seg_lengths[0] >= 1u) && (hps[0].dev.seg_lengths[0] <= kSwarMaxNeedle) &&
        ((op_kinds[0] == TENZZA_STR_OP_CONTAINS) ||
         (op_kinds[0] == TENZZA_STR_OP_LIKE_MULTI_PERCENT && hps[0].dev.anchored_start == 0u &&
          hps[0].dev.anchored_end == 0u));

    const uint32_t swar_tile_bytes =
        (total_ld_bytes > (256ULL << 20u)) ? (kSwarChunkBytes * 64u)
        : (total_ld_bytes > (64ULL << 20u)) ? (kSwarChunkBytes * 16u)
                                            : kSwarChunkBytes;
    const uint32_t swar_needle_len = op0_is_swar ? hps[0].dev.seg_lengths[0] : 0u;

    std::vector<SegTile> dict_et, dict_fsst_et, dict_swar_t;
    if (total_dict > 0u && dict_fsst_lut_ok) {
        for (uint32_t s = 0u; s < col.num_segs; ++s) {
            const auto &seg = col.h_segs[s];
            if (::tenzza::storage::IsLocalDictSeg(seg)) {
                if (!op0_is_swar || num_ops > 1u) {
                    for (uint32_t o = 0u; o < seg.num_entries; o += kDictEntryTile) {
                        dict_et.push_back(
                            {s, o, std::min(kDictEntryTile, seg.num_entries - o), 0u});
                    }
                }
                if (op0_is_swar && seg.num_entries > 1u && seg.bytes_len >= swar_needle_len) {
                    for (uint32_t o = 0u; o < seg.bytes_len; o += swar_tile_bytes) {
                        if (seg.bytes_len - o < swar_needle_len) break;
                        dict_swar_t.push_back(
                            {s, o, std::min(swar_tile_bytes, seg.bytes_len - o), 0u});
                    }
                }
            } else if (::tenzza::storage::IsDictFsstSeg(seg)) {
                for (uint32_t o = 0u; o < seg.num_entries; o += kDictEntryTile) {
                    dict_fsst_et.push_back(
                        {s, o, std::min(kDictEntryTile, seg.num_entries - o), 0u});
                }
            }
        }
    }

    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, 1u, sizeof(uint32_t)) || !AddAligned(need, 1u, sizeof(MaskPredOpsDev))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    for (uint32_t k = 0u; k < num_ops; ++k) {
        if (!AddPatternScratch(need, hps[k])) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    if ((total_dict > 0u && dict_fsst_lut_ok && !AddAligned(need, total_dict, 1u)) ||
        (!dict_et.empty() && !AddAligned(need, dict_et.size(), sizeof(SegTile))) ||
        (!dict_fsst_et.empty() && !AddAligned(need, dict_fsst_et.size(), sizeof(SegTile))) ||
        (!dict_swar_t.empty() && !AddAligned(need, dict_swar_t.size(), sizeof(SegTile)))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_active_cnt = ba.Alloc<unsigned long long>(1u);
    auto *d_any_match = ba.Alloc<uint32_t>(1u);
    auto *d_ops = ba.Alloc<MaskPredOpsDev>(1u);
    if (!d_active_cnt || !d_any_match || !d_ops) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    guard.dirty = true;
    // Ultra-sparse input mask bypass for high-NDV LocalDict: avoid O(|dict|) full-dictionary
    // scan when active rows << unique dictionary entries.
    bool use_dict_lut = (total_dict > 0u && dict_fsst_lut_ok &&
                         (!dict_et.empty() || !dict_fsst_et.empty() || !dict_swar_t.empty()));
    if (use_dict_lut && d_in_mask != nullptr && total_dict > 262144u) {
        if (HipFail(hipMemsetAsync(d_active_cnt, 0, sizeof(unsigned long long), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint64_t nw = (n + 63ULL) >> 6u;
        CountMaskActiveBitsKernel<<<GridBlocksFor(nw), kBlockThreads, 0, stream>>>(
            d_in_mask, n, d_active_cnt);
        auto *h_cnt = reinterpret_cast<unsigned long long *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_cnt, d_active_cnt, sizeof(unsigned long long),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (*h_cnt == 0ULL) {
            if (out_mode == kMaskOutUnion) {
                guard.dirty = false;
                return TENZZA_STRING_OK;
            }
            const int32_t zrc = ClearOutMaskIfZeroActive(n, d_in_mask, d_out_mask, stream);
            guard.dirty = false;
            return zrc;
        }
        if (static_cast<uint64_t>(*h_cnt) * 4ULL < static_cast<uint64_t>(total_dict)) {
            use_dict_lut = false;
        }
    }

    MaskPredOpsDev h_ops{};
    h_ops.num_ops = num_ops;
    for (uint32_t k = 0u; k < num_ops; ++k) {
        const int32_t prc = UploadPattern(hps[k], ba, stream);
        if (prc != TENZZA_STRING_OK) return prc;
        h_ops.op_kinds[k] = op_kinds[k];
        h_ops.pats[k] = hps[k].dev;
    }
    if (HipFail(hipMemcpyAsync(d_ops, &h_ops, sizeof(MaskPredOpsDev), hipMemcpyHostToDevice,
                               stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const NativeS1View nv = MakeNativeS1View(col);
    uint8_t *d_epred = nullptr;
    if (use_dict_lut) {
        d_epred = ba.Alloc<uint8_t>(total_dict);
        if (!d_epred) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        auto up_tiles = [&](const std::vector<SegTile> &ht, SegTile *&dt) -> bool {
            dt = nullptr;
            if (ht.empty()) return true;
            dt = ba.Alloc<SegTile>(ht.size());
            return dt && !HipFail(hipMemcpyAsync(dt, ht.data(), ht.size() * sizeof(SegTile),
                                                 hipMemcpyHostToDevice, stream));
        };
        SegTile *d_det = nullptr, *d_dfet = nullptr, *d_dswar = nullptr;
        if (!up_tiles(dict_et, d_det) || !up_tiles(dict_fsst_et, d_dfet) ||
            !up_tiles(dict_swar_t, d_dswar)) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const bool track_any_match = elig.all_segs_dict && dict_fsst_lut_ok && (col.num_segs > 0u) &&
                                     (!op0_is_swar || num_ops > 1u);
        uint32_t *d_any_ptr = track_any_match ? d_any_match : nullptr;
        if (track_any_match && HipFail(hipMemsetAsync(d_any_match, 0, sizeof(uint32_t), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (op0_is_swar) {
            const int init_byte = (hps[0].dev.negated != 0u) ? 1 : 0;
            if (HipFail(hipMemsetAsync(d_epred, init_byte, total_dict, stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            if (!dict_swar_t.empty()) {
                const uint8_t *d_needle = hps[0].dev.d_pat + hps[0].dev.seg_offsets[0];
                const uint32_t swar_grid = std::min<uint32_t>(TileGrid(dict_swar_t.size()), 2048u);
                if (hps[0].dev.case_insensitive != 0u) {
                    LocalDictSwarContainsKernel<true><<<swar_grid, kBlockThreads, 0, stream>>>(
                        nv, d_dswar, static_cast<uint32_t>(dict_swar_t.size()), d_needle,
                        swar_needle_len, hps[0].dev.negated, d_epred);
                } else {
                    LocalDictSwarContainsKernel<false><<<swar_grid, kBlockThreads, 0, stream>>>(
                        nv, d_dswar, static_cast<uint32_t>(dict_swar_t.size()), d_needle,
                        swar_needle_len, hps[0].dev.negated, d_epred);
                }
            }
            if (num_ops > 1u && !dict_et.empty()) {
                LocalDictEntryMultiPredKernel<true, false>
                    <<<TileGrid(dict_et.size()), kBlockThreads, 0, stream>>>(
                        nv, d_det, static_cast<uint32_t>(dict_et.size()), d_ops, d_epred,
                        d_any_ptr);
            }
        } else if (!dict_et.empty()) {
            if (disjunctive) {
                LocalDictEntryMultiPredKernel<false, true>
                    <<<TileGrid(dict_et.size()), kBlockThreads, 0, stream>>>(
                        nv, d_det, static_cast<uint32_t>(dict_et.size()), d_ops, d_epred,
                        d_any_ptr);
            } else {
                LocalDictEntryMultiPredKernel<false, false>
                    <<<TileGrid(dict_et.size()), kBlockThreads, 0, stream>>>(
                        nv, d_det, static_cast<uint32_t>(dict_et.size()), d_ops, d_epred,
                        d_any_ptr);
            }
        }
        if (!dict_fsst_et.empty()) {
            if (disjunctive) {
                DictFsstEntryMultiPredKernel<true>
                    <<<TileGrid(dict_fsst_et.size()), kBlockThreads, 0, stream>>>(
                        nv, d_dfet, static_cast<uint32_t>(dict_fsst_et.size()), d_ops, d_epred,
                        d_any_ptr);
            } else if (!track_any_match && num_ops == 1u && hps[0].dev.has_wildcard == 0u) {
                const SliceParamsDev empty_sp{};
                DictFsstEntryKernel<kModePred, false>
                    <<<TileGrid(dict_fsst_et.size()), kBlockThreads, 0, stream>>>(
                        nv, d_dfet, static_cast<uint32_t>(dict_fsst_et.size()), op_kinds[0],
                        hps[0].dev, empty_sp, d_epred, nullptr, nullptr, nullptr, nullptr,
                        nullptr);
            } else {
                DictFsstEntryMultiPredKernel<false>
                    <<<TileGrid(dict_fsst_et.size()), kBlockThreads, 0, stream>>>(
                        nv, d_dfet, static_cast<uint32_t>(dict_fsst_et.size()), d_ops, d_epred,
                        d_any_ptr);
            }
        }
        if (track_any_match) {
            auto *h_any = reinterpret_cast<uint32_t *>(sc.h_meta());
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_any, d_any_match, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                       stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            if (*h_any == 0u) {
                if (out_mode != kMaskOutUnion) {
                    const int32_t zrc = ZeroOutMaskUnconditional(n, d_out_mask, stream);
                    guard.dirty = false;
                    return zrc;
                }
                guard.dirty = false;
                return TENZZA_STRING_OK;
            }
        }
    }

    const uint64_t num_chunks = (n + kBlockThreads - 1ULL) / kBlockThreads;
    const uint32_t grid = static_cast<uint32_t>(
        num_chunks == 0ULL ? 1ULL : (num_chunks > 4096ULL ? 4096ULL : num_chunks));
    const bool has_in = (d_in_mask != nullptr);
    if (has_in && disjunctive) {
        LaunchNativeCompMaskBitmask<true, true>(grid, stream, out_mode, nv, n, d_ops, d_epred,
                                                d_in_mask, d_out_mask);
    } else if (has_in) {
        LaunchNativeCompMaskBitmask<true, false>(grid, stream, out_mode, nv, n, d_ops, d_epred,
                                                 d_in_mask, d_out_mask);
    } else if (disjunctive) {
        LaunchNativeCompMaskBitmask<false, true>(grid, stream, out_mode, nv, n, d_ops, d_epred,
                                                 nullptr, d_out_mask);
    } else {
        LaunchNativeCompMaskBitmask<false, false>(grid, stream, out_mode, nv, n, d_ops, d_epred,
                                                  nullptr, d_out_mask);
    }

    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    return TENZZA_STRING_OK;
}

inline int32_t EvalPredBitmaskVarcharDict(const GpuVarcharDictCol &col,
                                          std::vector<HostPreparedPattern> &hps,
                                          const int32_t *op_kinds, uint32_t num_ops,
                                          const uint64_t *d_in_mask, uint64_t *d_out_mask,
                                          int out_mode, bool disjunctive, int32_t device_id) {
    const uint64_t n = col.total_rows;
    if (n == 0ULL) return TENZZA_STRING_OK;
    if (!col.d_row_codes) return TENZZA_STRING_ERR_INVALID_ARG;

    const size_t dict_entries = static_cast<size_t>(col.num_unique) + 1u;
    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, 1u, sizeof(uint32_t)) || !AddAligned(need, 1u, sizeof(MaskPredOpsDev)) ||
        !AddAligned(need, dict_entries, 1u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    for (uint32_t k = 0u; k < num_ops; ++k) {
        if (!AddPatternScratch(need, hps[k])) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_active_cnt = ba.Alloc<unsigned long long>(1u);
    auto *d_any_match = ba.Alloc<uint32_t>(1u);
    auto *d_ops = ba.Alloc<MaskPredOpsDev>(1u);
    if (!d_active_cnt || !d_any_match || !d_ops) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    guard.dirty = true;
    bool use_dict_lut = true;
    if (d_in_mask != nullptr && dict_entries > 262144u) {
        if (HipFail(hipMemsetAsync(d_active_cnt, 0, sizeof(unsigned long long), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint64_t nw = (n + 63ULL) >> 6u;
        CountMaskActiveBitsKernel<<<GridBlocksFor(nw), kBlockThreads, 0, stream>>>(
            d_in_mask, n, d_active_cnt);
        auto *h_cnt = reinterpret_cast<unsigned long long *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_cnt, d_active_cnt, sizeof(unsigned long long),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (*h_cnt == 0ULL) {
            if (out_mode == kMaskOutUnion) {
                guard.dirty = false;
                return TENZZA_STRING_OK;
            }
            const int32_t zrc = ClearOutMaskIfZeroActive(n, d_in_mask, d_out_mask, stream);
            guard.dirty = false;
            return zrc;
        }
        if (static_cast<uint64_t>(*h_cnt) * 4ULL < static_cast<uint64_t>(dict_entries)) {
            use_dict_lut = false;
        }
    }

    MaskPredOpsDev h_ops{};
    h_ops.num_ops = num_ops;
    for (uint32_t k = 0u; k < num_ops; ++k) {
        const int32_t prc = UploadPattern(hps[k], ba, stream);
        if (prc != TENZZA_STRING_OK) return prc;
        h_ops.op_kinds[k] = op_kinds[k];
        h_ops.pats[k] = hps[k].dev;
    }
    if (HipFail(hipMemcpyAsync(d_ops, &h_ops, sizeof(MaskPredOpsDev), hipMemcpyHostToDevice,
                               stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    uint8_t *d_epred = nullptr;
    if (use_dict_lut) {
        d_epred = ba.Alloc<uint8_t>(dict_entries);
        if (!d_epred) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_any_match, 0, sizeof(uint32_t), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (disjunctive) {
            GlobalDictEntryMultiPredKernel<true>
                <<<GridBlocksFor(dict_entries), kBlockThreads, 0, stream>>>(
                    col.d_dict_bytes, col.d_dict_off, col.d_dict_len, col.num_unique, d_ops,
                    d_epred, d_any_match);
        } else {
            GlobalDictEntryMultiPredKernel<false>
                <<<GridBlocksFor(dict_entries), kBlockThreads, 0, stream>>>(
                    col.d_dict_bytes, col.d_dict_off, col.d_dict_len, col.num_unique, d_ops,
                    d_epred, d_any_match);
        }
        auto *h_any = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_any, d_any_match, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (*h_any == 0u) {
            if (out_mode != kMaskOutUnion) {
                const int32_t zrc = ZeroOutMaskUnconditional(n, d_out_mask, stream);
                guard.dirty = false;
                return zrc;
            }
            guard.dirty = false;
            return TENZZA_STRING_OK;
        }
    }

    const uint32_t row_grid = GridBlocksFor(n);
    const bool has_in = (d_in_mask != nullptr);
    if (has_in && disjunctive) {
        LaunchGlobalDictMaskBitmask<true, true>(row_grid, stream, out_mode, col.d_row_codes,
                                                col.d_dict_bytes, col.d_dict_off, col.d_dict_len, n,
                                                col.num_unique, d_ops, d_epred, d_in_mask,
                                                d_out_mask);
    } else if (has_in) {
        LaunchGlobalDictMaskBitmask<true, false>(row_grid, stream, out_mode, col.d_row_codes,
                                                 col.d_dict_bytes, col.d_dict_off, col.d_dict_len,
                                                 n, col.num_unique, d_ops, d_epred, d_in_mask,
                                                 d_out_mask);
    } else if (disjunctive) {
        LaunchGlobalDictMaskBitmask<false, true>(row_grid, stream, out_mode, col.d_row_codes,
                                                 col.d_dict_bytes, col.d_dict_off, col.d_dict_len,
                                                 n, col.num_unique, d_ops, d_epred, nullptr,
                                                 d_out_mask);
    } else {
        LaunchGlobalDictMaskBitmask<false, false>(row_grid, stream, out_mode, col.d_row_codes,
                                                  col.d_dict_bytes, col.d_dict_off, col.d_dict_len,
                                                  n, col.num_unique, d_ops, d_epred, nullptr,
                                                  d_out_mask);
    }

    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    return TENZZA_STRING_OK;
}

inline int32_t EvalPredBitmaskFlat(const TenzzaColumnView *str_col,
                                   std::vector<HostPreparedPattern> &hps, const int32_t *op_kinds,
                                   uint32_t num_ops, const uint64_t *d_in_mask,
                                   uint64_t *d_out_mask, int out_mode, bool disjunctive,
                                   int32_t device_id) {
    const uint64_t n = str_col->row_count;
    if (n == 0ULL) return TENZZA_STRING_OK;
    if (!str_col->d_offs || (str_col->byte_count > 0u && !str_col->d_data)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, 1u, sizeof(MaskPredOpsDev))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    for (uint32_t k = 0u; k < num_ops; ++k) {
        if (!AddPatternScratch(need, hps[k])) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_err = ba.Alloc<uint32_t>(1u);
    auto *d_ops = ba.Alloc<MaskPredOpsDev>(1u);
    if (!d_err || !d_ops) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_err, 0, sizeof(uint32_t), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    MaskPredOpsDev h_ops{};
    h_ops.num_ops = num_ops;
    for (uint32_t k = 0u; k < num_ops; ++k) {
        const int32_t prc = UploadPattern(hps[k], ba, stream);
        if (prc != TENZZA_STRING_OK) return prc;
        h_ops.op_kinds[k] = op_kinds[k];
        h_ops.pats[k] = hps[k].dev;
    }
    if (HipFail(hipMemcpyAsync(d_ops, &h_ops, sizeof(MaskPredOpsDev), hipMemcpyHostToDevice,
                               stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const auto *chars = static_cast<const uint8_t *>(str_col->d_data);
    const uint64_t *vbits = (str_col->has_nulls != 0u) ? str_col->d_valid_bits : nullptr;
    const uint32_t grid = GridBlocksFor(n);
    const bool has_in = (d_in_mask != nullptr);
    if (has_in && disjunctive) {
        LaunchFlatMaskBitmask<true, true>(grid, stream, out_mode, chars, str_col->d_offs,
                                          str_col->d_lens, vbits, str_col->byte_count, n, d_ops,
                                          d_in_mask, d_out_mask, d_err);
    } else if (has_in) {
        LaunchFlatMaskBitmask<true, false>(grid, stream, out_mode, chars, str_col->d_offs,
                                           str_col->d_lens, vbits, str_col->byte_count, n, d_ops,
                                           d_in_mask, d_out_mask, d_err);
    } else if (disjunctive) {
        LaunchFlatMaskBitmask<false, true>(grid, stream, out_mode, chars, str_col->d_offs,
                                           str_col->d_lens, vbits, str_col->byte_count, n, d_ops,
                                           nullptr, d_out_mask, d_err);
    } else {
        LaunchFlatMaskBitmask<false, false>(grid, stream, out_mode, chars, str_col->d_offs,
                                            str_col->d_lens, vbits, str_col->byte_count, n, d_ops,
                                            nullptr, d_out_mask, d_err);
    }

    auto *h_err = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_err, d_err, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    return (*h_err != 0u) ? TENZZA_STRING_ERR_INVALID_ARG : TENZZA_STRING_OK;
}

inline int32_t DispatchStringEvalPredBitmask(const TenzzaColumnView *str_col,
                                             const TenzzaStringOpDesc *ops, uint32_t num_ops,
                                             const uint64_t *d_in_mask_or_null,
                                             uint64_t *d_out_mask, uint8_t intersect,
                                             int32_t device_id) {
    if (!str_col || !ops || num_ops == 0u || num_ops > TENZZA_STRING_MASK_PRED_MAX_OPS) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (str_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_STRING_ERR_INVALID_ARG;
    if ((intersect & ~0x07u) != 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool inter = (intersect & kMaskFlagIntersect) != 0u;
    const bool disj = (intersect & kMaskFlagDisjunctive) != 0u;
    const bool union_out = (intersect & kMaskFlagUnionOut) != 0u;
    if (inter && union_out) return TENZZA_STRING_ERR_INVALID_ARG;
    const int out_mode = union_out ? kMaskOutUnion : (inter ? kMaskOutIntersect : kMaskOutOverwrite);

    std::vector<HostPreparedPattern> hps(num_ops);
    int32_t op_kinds[TENZZA_STRING_MASK_PRED_MAX_OPS]{};
    for (uint32_t k = 0u; k < num_ops; ++k) {
        if (!ops[k].pattern) return TENZZA_STRING_ERR_INVALID_ARG;
        if (ops[k].pattern->collation_is_non_binary != 0u) {
            return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
        }
        if (!IsPredOp(ops[k].op_kind)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        const int32_t prc = PreparePatternHost(ops[k].op_kind, ops[k].pattern, hps[k]);
        if (prc != TENZZA_STRING_OK) return prc;
        op_kinds[k] = ops[k].op_kind;
    }

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    if (str_col->row_count == 0ULL) return TENZZA_STRING_OK;
    if (!d_out_mask) return TENZZA_STRING_ERR_INVALID_ARG;

    if (str_col->storage_kind == TENZZA_STORAGE_FLAT) {
        if (str_col->d_indexed_row_ids != nullptr) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        return EvalPredBitmaskFlat(str_col, hps, op_kinds, num_ops, d_in_mask_or_null, d_out_mask,
                                   out_mode, disj, device_id);
    }
    if (str_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        ScopedMaterializedFlatS1 mat(device_id);
        const int32_t mrc = mat.Materialize(str_col);
        if (mrc != TENZZA_STRING_OK) return mrc;
        return EvalPredBitmaskFlat(&mat.view, hps, op_kinds, num_ops, d_in_mask_or_null,
                                   d_out_mask, out_mode, disj, device_id);
    }
    if (str_col->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        str_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        if (str_col->d_indexed_row_ids != nullptr) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        TenzzaColKey key{str_col->store_table_hash,
                   (str_col->store_table_rows != 0u) ? str_col->store_table_rows : str_col->row_count,
                   str_col->store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(key);
        if (!entry) return TENZZA_STRING_ERR_INVALID_ARG;
        if (entry->layout == TENZZA_COL_VARCHAR_NATIVE_COMP && entry->vnative) {
            if (str_col->row_count != 0u && str_col->row_count != entry->vnative->total_rows) {
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            return EvalPredBitmaskNativeComp(*entry->vnative, hps, op_kinds, num_ops,
                                             d_in_mask_or_null, d_out_mask, out_mode, disj,
                                             device_id);
        }
        if (entry->layout == TENZZA_COL_VARCHAR_DICT && entry->vdict) {
            if (str_col->row_count != 0u && str_col->row_count != entry->vdict->total_rows) {
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            return EvalPredBitmaskVarcharDict(*entry->vdict, hps, op_kinds, num_ops,
                                              d_in_mask_or_null, d_out_mask, out_mode, disj,
                                              device_id);
        }
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    return TENZZA_STRING_ERR_INVALID_ARG;
}
