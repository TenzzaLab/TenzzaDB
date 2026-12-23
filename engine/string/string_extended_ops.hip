// SPDX-License-Identifier: Apache-2.0
// Extended General GPU String Operators (Pure native GPU, CUDA & AMD ROCm HIP portable):
//   - tenzza_string_concat:        CONCAT, ||, CONCAT_WS (FLAT / VARCHAR_NATIVE_REF / VARCHAR_DICT_REF / scalar)
//   - tenzza_string_replace_split: REPLACE, SPLIT_PART (positive & negative indices, UTF-8 empty delim)
//   - tenzza_string_regexp:        Bounded Thompson-NFA & RE2-exact PikeVM (REGEXP_MATCHES / FULL_MATCH / EXTRACT)
//   - tenzza_string_case_when:     Generic multi-branch VARCHAR CASE WHEN (1..32+ branches, mixed encodings)

#include "string/regex_nfa.hpp"
#include "string/string_dict_ops.hpp"
#include "string/string_extended_ops_common.hpp"
#include "string/string_literal_replace.hpp"
#include "string/string_regexp_replace.hpp"

namespace tenzza::string::ext {
namespace {

// Keep the two status words and the exact 64-bit allocation size in one transfer.
struct StringMeasureMeta {
    uint32_t flags[2]; // Any NULL, then the operator's error flags.
    unsigned long long total_bytes;
};
static_assert(sizeof(StringMeasureMeta) == 16u, "unexpected string metadata layout");

// The measure kernel writes offsets[0] and each length once. The scan fills offsets[1..rows]
// directly. A wrapped prefix is never consumed: the exact total and error flags are checked
// before the copy kernel can run or the output buffers can be released to the caller.
inline bool FinishStringMeasure(hipStream_t stream, void *temp, size_t temp_bytes,
                                const uint32_t *lengths, uint32_t *offsets, size_t rows,
                                const StringMeasureMeta *device, StringMeasureMeta *host) {
    return !HipFail(hipGetLastError()) &&
           !HipFail(tenzza::runtime::prim::InclusiveSum(temp, temp_bytes, lengths, offsets + 1, rows,
                                                stream)) &&
           !HipFail(hipMemcpyAsync(host, device, sizeof(*host), hipMemcpyDeviceToHost, stream)) &&
           !HipFail(hipStreamSynchronize(stream));
}

// ---------------------------------------------------------------------------
// 1. CONCAT / || / CONCAT_WS Kernels
// ---------------------------------------------------------------------------

__global__ void ConcatMeasureKernel(const ExtStrInputDev *__restrict__ d_inputs,
                                    uint32_t num_inputs, uint8_t mode, uint32_t sep_len,
                                    uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                    uint32_t *__restrict__ dst_offsets,
                                    uint64_t *__restrict__ dst_valid,
                                    uint32_t *__restrict__ d_flags,
                                    unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_ovf = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            if (mode == 1u) {
                // a || b || ...: NULL if any input is NULL
                bool all_valid = true;
                bool row_ovf = false;
                uint64_t sum = 0ULL;
                for (uint32_t i = 0u; i < num_inputs; ++i) {
                    uint64_t l = 0ULL;
                    if (!MeasureExtStrRowLenDev(d_inputs[i], row, l)) {
                        all_valid = false;
                        break;
                    }
                    if (l > kMaxU32 || sum > kMaxU32 - l) {
                        row_ovf = true;
                    } else {
                        sum += l;
                    }
                }
                if (!all_valid) {
                    l_null = 1u;
                    vf = 0u;
                    out_len = 0u;
                } else {
                    vf = 1u;
                    if (row_ovf || sum > kMaxU32) {
                        l_ovf = 1u;
                        out_len = 0u;
                    } else {
                        out_len = static_cast<uint32_t>(sum);
                    }
                }
            } else if (mode == 0u) {
                // CONCAT: NULLs skipped, output never NULL
                vf = 1u;
                bool row_ovf = false;
                uint64_t sum = 0ULL;
                for (uint32_t i = 0u; i < num_inputs; ++i) {
                    uint64_t l = 0ULL;
                    if (MeasureExtStrRowLenDev(d_inputs[i], row, l)) {
                        if (l > kMaxU32 || sum > kMaxU32 - l) {
                            row_ovf = true;
                        } else {
                            sum += l;
                        }
                    }
                }
                if (row_ovf || sum > kMaxU32) {
                    l_ovf = 1u;
                    out_len = 0u;
                } else {
                    out_len = static_cast<uint32_t>(sum);
                }
            } else {
                // CONCAT_WS with non-NULL sep: join non-NULL args with sep; never NULL
                vf = 1u;
                bool row_ovf = false;
                uint64_t sum = 0ULL;
                uint32_t nn = 0u;
                for (uint32_t i = 0u; i < num_inputs; ++i) {
                    uint64_t l = 0ULL;
                    if (MeasureExtStrRowLenDev(d_inputs[i], row, l)) {
                        if (l > kMaxU32 || sum > kMaxU32 - l) {
                            row_ovf = true;
                        } else {
                            sum += l;
                        }
                        ++nn;
                    }
                }
                if (nn > 1u) {
                    const uint64_t sep_tot =
                        static_cast<uint64_t>(nn - 1u) * static_cast<uint64_t>(sep_len);
                    if (sep_tot > kMaxU32 || sum > kMaxU32 - sep_tot) {
                        row_ovf = true;
                    } else {
                        sum += sep_tot;
                    }
                }
                if (row_ovf || sum > kMaxU32) {
                    l_ovf = 1u;
                    out_len = 0u;
                } else {
                    out_len = static_cast<uint32_t>(sum);
                }
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_ovf) atomicOr(&d_flags[1], 1u);
}

__global__ void ConcatCopyKernel(const ExtStrInputDev *__restrict__ d_inputs, uint32_t num_inputs,
                                 uint8_t mode, const uint8_t *__restrict__ d_sep, uint32_t sep_len,
                                 const uint32_t *__restrict__ dst_offsets,
                                 const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                 uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t total = d_row_len[row];
        if (total == 0u) continue;
        uint8_t *dp = dst_chars + dst_offsets[row];
        bool written_any = false;
        for (uint32_t i = 0u; i < num_inputs; ++i) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanDev(d_inputs[i], row, sp)) continue;
            if (mode == 2u && written_any && sep_len > 0u) {
                CopyBytesSimple(dp, d_sep, sep_len);
                dp += sep_len;
            }
            dp += CopyExtStrRowSpanDev(sp, dp);
            written_any = true;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. REPLACE and SPLIT_PART Kernels (Raw + Inline Streaming FSST)
// ---------------------------------------------------------------------------

struct LiteralCursor {
    ExtStrRowRawOrFsst src;
    ExtFsstCursor pos;
    __device__ __forceinline__ bool Next(uint8_t &byte) {
        if (src.is_fsst) return pos.NextByte(src.ptr, src.len, src.fsst_syms, src.fsst_slens, byte);
        if (pos.ci >= src.len) return false;
        byte = src.ptr[pos.ci++];
        return true;
    }
};

template <bool AllowLargeBuf, bool Literal = false>
__global__ void ReplaceMeasureKernel(ExtStrInputDev src, const uint8_t *__restrict__ d_from,
                                     uint32_t from_len, uint32_t to_len, uint8_t mode, uint64_t row_count,
                                     uint32_t *__restrict__ d_row_len,
                                     uint32_t *__restrict__ dst_offsets,
                                     uint64_t *__restrict__ dst_valid,
                                     uint32_t *__restrict__ d_flags,
                                     unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u, l_ovf = 0u, l_unsup = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_cache, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                bool unsup = false;
                bool fits;
                if (!sp.is_fsst && from_len == to_len) {
                    // Equal-width substitutions preserve raw byte length in every literal mode.
                    out_len = sp.len;
                    fits = true;
                } else if constexpr (Literal) {
                    fits = ReplaceLiteral<false>(LiteralCursor{sp, {}}, mode, d_from, from_len,
                                                  nullptr, to_len, nullptr, out_len);
                } else {
                    fits = MeasureReplaceRowDev<AllowLargeBuf>(sp, d_from, from_len, to_len,
                                                              out_len, unsup);
                }
                if (!fits) {
                    l_ovf = 1u;
                    out_len = 0u;
                } else if (unsup) {
                    l_unsup = 1u;
                    out_len = 0u;
                }
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_ovf) atomicOr(&d_flags[1], kExtFlagOvf);
    if (l_unsup) atomicOr(&d_flags[1], kExtFlagUnsup);
}

template <bool AllowLargeBuf, bool Literal = false>
__global__ void ReplaceCopyKernel(ExtStrInputDev src, const uint8_t *__restrict__ d_from,
                                  uint32_t from_len, const uint8_t *__restrict__ d_to,
                                  uint32_t to_len, uint8_t mode, const uint32_t *__restrict__ dst_offsets,
                                  const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                  uint8_t *__restrict__ dst_chars) {
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        if (row >= row_count || d_row_len[row] == 0u) continue;
        ExtStrRowRawOrFsst sp{};
        if (!ReadExtStrRowSpanCachedDev(src, row, &s_cache, sp)) continue;
        if constexpr (Literal) {
            uint32_t len = 0u;
            ReplaceLiteral<true>(LiteralCursor{sp, {}}, mode, d_from, from_len, d_to, to_len,
                                 dst_chars + dst_offsets[row], len);
        } else {
            CopyReplaceRowDev<AllowLargeBuf>(dst_chars + dst_offsets[row], sp, d_from, from_len,
                                             d_to, to_len);
        }
    }
}

template <bool AllowLargeBuf>
__global__ void SplitPartMeasureKernel(ExtStrInputDev src, const uint8_t *__restrict__ d_delim,
                                       uint32_t delim_len, int64_t part_idx, uint64_t row_count,
                                       uint32_t *__restrict__ d_rel_off,
                                       uint32_t *__restrict__ d_row_len,
                                       uint32_t *__restrict__ dst_offsets,
                                       uint64_t *__restrict__ dst_valid,
                                       uint32_t *__restrict__ d_flags,
                                       unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u, l_ovf = 0u, l_unsup = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel = 0u, out_len = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_cache, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                bool unsup = false;
                bool ovf = false;
                ComputeSplitPartRowDev<AllowLargeBuf>(sp, d_delim, delim_len, part_idx, rel,
                                                      out_len, unsup, ovf);
                if (ovf) {
                    l_ovf = 1u;
                    rel = 0u;
                    out_len = 0u;
                } else if (unsup) {
                    l_unsup = 1u;
                    rel = 0u;
                    out_len = 0u;
                }
            }
            d_rel_off[row] = rel;
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_ovf) atomicOr(&d_flags[1], kExtFlagOvf);
    if (l_unsup) atomicOr(&d_flags[1], kExtFlagUnsup);
}

__global__ void SliceCopyFromInputKernel(ExtStrInputDev src,
                                         const uint32_t *__restrict__ d_rel_off,
                                         const uint32_t *__restrict__ dst_offsets,
                                         const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                         uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t len = d_row_len[row];
        if (len == 0u) continue;
        CopyExtStrRowSliceDev(src, row, d_rel_off[row], len, dst_chars + dst_offsets[row]);
    }
}

// ---------------------------------------------------------------------------
// Regex compiler & NFA/PikeVM helpers live in string_regexp_replace.hpp.

// Direct per-row Regex BOOL kernel
template <bool AllowFsst>
__global__ void RegexBoolRowKernel(ExtStrInputDev src, const RegexProgramDev *__restrict__ d_prog,
                                   uint64_t row_count, uint8_t *__restrict__ dst_bool,
                                   uint64_t *__restrict__ dst_valid,
                                   uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ RegexProgramDev s_prog;
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    LoadRegexProgToShared(d_prog, s_prog);

    uint32_t l_null = 0u, l_unsup = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_cache, sp)) {
                l_null = 1u;
                dst_bool[row] = 0u;
            } else {
                vf = 1u;
                bool unsup = false;
                bool m = false;
                if constexpr (AllowFsst) {
                    if (sp.is_fsst) {
                        const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                        if (dlen > kFsstStackBufBytes) {
                            unsup = true;
                        } else {
                            uint8_t dec_buf[kFsstStackBufBytes];
                            const uint32_t dec_len = tenzza::tl::FsstDecompressTo(
                                sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                            m = EvalRegexBoolDev(s_prog, dec_buf, dec_len, unsup);
                        }
                    } else {
                        m = EvalRegexBoolDev(s_prog, sp.ptr, sp.len, unsup);
                    }
                } else {
                    m = EvalRegexBoolDev(s_prog, sp.ptr, sp.len, unsup);
                }
                if (unsup) l_unsup = 1u;
                dst_bool[row] = m ? 1u : 0u;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_unsup) atomicOr(&d_flags[1], 1u);
}

// GlobalDict O(|dict|) Regex BOOL entry + broadcast kernels
__global__ void RegexBoolGlobalDictEntryKernel(const uint8_t *__restrict__ dict_bytes,
                                               const uint32_t *__restrict__ dict_off,
                                               const uint32_t *__restrict__ dict_len,
                                               uint32_t num_unique,
                                               const RegexProgramDev *__restrict__ d_prog,
                                               uint8_t *__restrict__ d_epred) {
    __shared__ RegexProgramDev s_prog;
    const uint32_t tid = threadIdx.x;
    for (size_t off = static_cast<size_t>(tid) * 4u; off < sizeof(RegexProgramDev);
         off += static_cast<size_t>(kBlockThreads) * 4u) {
        const size_t rem = sizeof(RegexProgramDev) - off;
        if (rem >= 4u) {
            uint32_t w = 0u;
            __builtin_memcpy(&w, reinterpret_cast<const uint8_t *>(d_prog) + off, 4u);
            __builtin_memcpy(reinterpret_cast<uint8_t *>(&s_prog) + off, &w, 4u);
        } else {
            for (size_t k = 0u; k < rem; ++k) {
                reinterpret_cast<uint8_t *>(&s_prog)[off + k] =
                    reinterpret_cast<const uint8_t *>(d_prog)[off + k];
            }
        }
    }
    __syncthreads();

    const uint64_t total = static_cast<uint64_t>(num_unique) + 1ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t c = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; c < total;
         c += stride) {
        const uint32_t len = (c > 0ULL) ? dict_len[c] : 0u;
        const uint8_t *p = (len > 0u) ? (dict_bytes + dict_off[c]) : nullptr;
        bool unsup = false;
        const bool m = EvalRegexBoolDev(s_prog, p, len, unsup);
        d_epred[c] = unsup ? 2u : (m ? 1u : 0u);
    }
}

__global__ void RegexBoolGlobalDictBroadcastKernel(const uint32_t *__restrict__ d_row_codes,
                                                   uint64_t row_count, uint32_t num_unique,
                                                   const uint8_t *__restrict__ d_epred,
                                                   uint8_t *__restrict__ dst_bool,
                                                   uint64_t *__restrict__ dst_valid,
                                                   uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_unsup = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint32_t code = d_row_codes[row];
            if (code == 0xFFFFFFFFu) {
                l_null = 1u;
                dst_bool[row] = 0u;
            } else {
                vf = 1u;
                const uint32_t c = (code <= num_unique) ? code : 0u;
                const uint8_t v = d_epred[c];
                if (v == 2u) {
                    l_unsup = 1u;
                    dst_bool[row] = 0u;
                } else {
                    dst_bool[row] = v;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_unsup) atomicOr(&d_flags[1], 1u);
}

// Direct per-row Regex EXTRACT Pass 1 kernel
template <bool AllowFsst>
__global__ void RegexExtractMeasureKernel(ExtStrInputDev src,
                                          const RegexProgramDev *__restrict__ d_prog,
                                          uint8_t empty_group_fast, uint64_t row_count,
                                          uint32_t *__restrict__ d_rel_off,
                                          uint32_t *__restrict__ d_row_len,
                                          uint32_t *__restrict__ dst_offsets,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags,
                                          unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ RegexProgramDev s_prog;
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    if (empty_group_fast == 0u) {
        LoadRegexProgToShared(d_prog, s_prog);
    } else {
        __syncthreads();
    }

    uint32_t l_null = 0u, l_unsup = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel = 0u, out_len = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_cache, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                if (empty_group_fast == 0u) {
                    bool unsup = false;
                    if constexpr (AllowFsst) {
                        if (sp.is_fsst) {
                            const uint64_t dlen =
                                ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                            if (dlen > kFsstStackBufBytes) {
                                unsup = true;
                            } else {
                                uint8_t dec_buf[kFsstStackBufBytes];
                                const uint32_t dec_len = tenzza::tl::FsstDecompressTo(
                                    sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                                EvalRegexExtractDev(s_prog, dec_buf, dec_len, rel, out_len, unsup);
                            }
                        } else {
                            EvalRegexExtractDev(s_prog, sp.ptr, sp.len, rel, out_len, unsup);
                        }
                    } else {
                        EvalRegexExtractDev(s_prog, sp.ptr, sp.len, rel, out_len, unsup);
                    }
                    if (unsup) {
                        l_unsup = 1u;
                        rel = 0u;
                        out_len = 0u;
                    }
                }
            }
            d_rel_off[row] = rel;
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_unsup) atomicOr(&d_flags[1], 1u);
}

// ---------------------------------------------------------------------------
// 4. Generic Multi-Branch VARCHAR CASE WHEN Kernels
// ---------------------------------------------------------------------------

constexpr uint16_t kCaseNoMatch = 0xFFFFu;

__global__ void CaseWhenMeasureKernel(const ExtBoolInputDev *__restrict__ d_conds,
                                      const ExtStrInputDev *__restrict__ d_vals,
                                      uint32_t num_branches, uint8_t has_else, uint64_t row_count,
                                      uint16_t *__restrict__ d_win_branch,
                                      uint32_t *__restrict__ d_row_len,
                                      uint32_t *__restrict__ dst_offsets,
                                      uint64_t *__restrict__ dst_valid,
                                      uint32_t *__restrict__ d_flags,
                                      unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u, l_ovf = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            uint16_t win = has_else ? static_cast<uint16_t>(num_branches) : kCaseNoMatch;
            for (uint32_t b = 0u; b < num_branches; ++b) {
                if (EvalBoolInputDev(d_conds[b], row)) {
                    win = static_cast<uint16_t>(b);
                    break;
                }
            }
            d_win_branch[row] = win;
            if (win == kCaseNoMatch) {
                l_null = 1u;
            } else {
                uint64_t len64 = 0ULL;
                if (!MeasureExtStrRowLenDev(d_vals[win], row, len64)) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    if (len64 > kMaxU32) {
                        l_ovf = 1u;
                        out_len = 0u;
                    } else {
                        out_len = static_cast<uint32_t>(len64);
                    }
                }
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_ovf) atomicOr(&d_flags[1], 1u);
}

__global__ void CaseWhenCopyKernel(const ExtStrInputDev *__restrict__ d_vals,
                                   const uint16_t *__restrict__ d_win_branch,
                                   const uint32_t *__restrict__ dst_offsets,
                                   const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                   uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t len = d_row_len[row];
        if (len == 0u) continue;
        const uint16_t win = d_win_branch[row];
        if (win == kCaseNoMatch) continue;
        CopyExtStrRowBytesDev(d_vals[win], row, dst_chars + dst_offsets[row]);
    }
}

} // namespace

int32_t EvalDynamicStringOpHost(const TenzzaColumnView *inputs, uint32_t num_inputs, uint8_t mode,
                                const char *h_sep_or_null, uint32_t sep_len, uint8_t sep_is_null,
                                TenzzaColumnView *dst_out, int32_t device_id);

} // namespace tenzza::string::ext

extern "C" {

int32_t tenzza_string_concat(const TenzzaColumnView *inputs, uint32_t num_inputs, uint8_t mode,
                              const char *h_sep_or_null, uint32_t sep_len, uint8_t sep_is_null,
                              TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::string::ext;
    if (!dst_out) return TENZZA_STRING_ERR_INVALID_ARG;
    if (mode >= TENZZA_STR_DYN_CONTAINS_2COL) {
        return EvalDynamicStringOpHost(inputs, num_inputs, mode, h_sep_or_null, sep_len,
                                       sep_is_null, dst_out, device_id);
    }
    ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
    if (!inputs || num_inputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    if (num_inputs > 256u || mode > 2u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (mode == 2u && sep_is_null == 0u && sep_len > 0u && !h_sep_or_null) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::vector<ExtStrInputDev> h_inputs(num_inputs);
    std::vector<std::shared_ptr<GpuVarcharNativeCompCol>> vnatives(num_inputs);
    std::vector<std::shared_ptr<GpuVarcharDictCol>> vdicts(num_inputs);
    bool any_zero = false;
    uint64_t total_rows = 0ULL;
    for (uint32_t i = 0u; i < num_inputs; ++i) {
        const int32_t rrc =
            ResolveStringInput(inputs[i], h_inputs[i], pinned, &vnatives[i], &vdicts[i]);
        if (rrc != TENZZA_STRING_OK) return rrc;
        const uint64_t r = h_inputs[i].row_count;
        if (r == 0ULL) any_zero = true;
        if (r > total_rows) total_rows = r;
    }
    if (any_zero) total_rows = 0ULL;
    if (total_rows == 0ULL) return TENZZA_STRING_OK;
    for (uint32_t i = 0u; i < num_inputs; ++i) {
        if (h_inputs[i].row_count != total_rows && h_inputs[i].row_count != 1ULL) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
    }
    if (total_rows >= std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    // O(|dict|) fast path for single-column + constant prefix/suffix concatenation (`||`).
    {
        const int32_t drc_cat = TryRunDictSingleColConcatHost(
            inputs, h_inputs, vnatives, vdicts, num_inputs, mode, total_rows, dst_out, device_id);
        if (drc_cat != kDictPushdownFallback) return drc_cat;
    }

    const uint64_t valid_words = NumBitmaskWords(total_rows);
    ScopedDeviceBuf b_offsets(device_id);
    ScopedDeviceBuf b_lengths(device_id);
    ScopedDeviceBuf b_valid(device_id);
    ScopedDeviceBuf b_data(device_id);

    if (!b_offsets.Alloc((total_rows + 1ULL) * sizeof(uint32_t)) ||
        !b_lengths.Alloc(total_rows * sizeof(uint32_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    // Fast path: CONCAT_WS with NULL separator -> all rows NULL.
    if (mode == 2u && sep_is_null != 0u) {
        if (!b_valid.Alloc(valid_words * sizeof(uint64_t))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                       kScratchAlign, device_id);
        if (!sc) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(b_offsets.ptr, 0, (total_rows + 1ULL) * sizeof(uint32_t),
                                   stream)) ||
            HipFail(hipMemsetAsync(b_lengths.ptr, 0, total_rows * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(b_valid.ptr, 0, valid_words * sizeof(uint64_t), stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        dst_out->d_offs = static_cast<uint32_t *>(b_offsets.Release());
        dst_out->d_lens = static_cast<uint32_t *>(b_lengths.Release());
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->row_count = total_rows;
        dst_out->byte_count = 0ULL;
        dst_out->has_nulls = 1u;
        return TENZZA_STRING_OK;
    }

    if (mode == 1u && !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    const size_t scan_count = static_cast<size_t>(total_rows);
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_temp,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = kScratchAlign;
    if (!AddAligned(need, num_inputs, sizeof(ExtStrInputDev)) ||
        (mode == 2u && sep_len > 0u && !AddAligned(need, sep_len, 1u)) ||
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
    auto *d_meta = ba.Alloc<StringMeasureMeta>(1u);
    ExtStrInputDev *d_inputs = ba.Alloc<ExtStrInputDev>(num_inputs);
    uint8_t *d_sep = (mode == 2u && sep_len > 0u) ? ba.Alloc<uint8_t>(sep_len) : nullptr;
    auto *d_row_len = static_cast<uint32_t *>(b_lengths.ptr);
    auto *d_offsets = static_cast<uint32_t *>(b_offsets.ptr);
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || !d_inputs || (mode == 2u && sep_len > 0u && !d_sep) ||
        !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
        HipFail(hipMemcpyAsync(d_inputs, h_inputs.data(), num_inputs * sizeof(ExtStrInputDev),
                               hipMemcpyHostToDevice, stream)) ||
        (mode == 2u && sep_len > 0u &&
         HipFail(hipMemcpyAsync(d_sep, h_sep_or_null, sep_len, hipMemcpyHostToDevice, stream)))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(total_rows);
    ConcatMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_inputs, num_inputs, mode, (mode == 2u) ? sep_len : 0u, total_rows, d_row_len,
        d_offsets, static_cast<uint64_t *>(b_valid.ptr), d_meta->flags, &d_meta->total_bytes);
    auto *hm = reinterpret_cast<StringMeasureMeta *>(sc.h_meta());
    if (!FinishStringMeasure(stream, d_temp, temp_alloc, d_row_len, d_offsets, scan_count,
                             d_meta, hm)) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if (hm->flags[1] != 0u || total_bytes > kMaxExtOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    if (total_bytes > 0ULL && !b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    if (total_bytes > 0ULL) {
        guard.dirty = true;
        ConcatCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_inputs, num_inputs, mode, d_sep, (mode == 2u) ? sep_len : 0u,
            d_offsets, d_row_len, total_rows,
            static_cast<uint8_t *>(b_data.ptr));
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }

    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_lengths.Release());
    if (mode == 1u && hm->flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = total_rows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

int32_t tenzza_string_replace_split(const TenzzaColumnView *src_col, uint8_t op_mode,
                                     const char *h_arg1, uint32_t arg1_len,
                                     const char *h_arg2_or_null, uint32_t arg2_len,
                                     int64_t split_part_index, TenzzaColumnView *dst_out,
                                     int32_t device_id) {
    using namespace tenzza::string::ext;
    if (!dst_out) return TENZZA_STRING_ERR_INVALID_ARG;
    ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
    if (!src_col) return TENZZA_STRING_ERR_INVALID_ARG;
    if (op_mode > TENZZA_REPLACE_LITERAL_WHOLE) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    const bool replace = op_mode != TENZZA_SPLIT_PART;
    if (arg1_len > 0u && !h_arg1) return TENZZA_STRING_ERR_INVALID_ARG;
    if (replace && arg2_len > 0u && !h_arg2_or_null) return TENZZA_STRING_ERR_INVALID_ARG;
    if (op_mode == 1u && split_part_index == 0) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative_opt;
    std::shared_ptr<GpuVarcharDictCol> vdict_opt;
    ExtStrInputDev src_dev{};
    const int32_t rrc =
        ResolveStringInput(*src_col, src_dev, pinned, &vnative_opt, &vdict_opt);
    if (rrc != TENZZA_STRING_OK) return rrc;

    const uint64_t rows = src_dev.row_count;
    if (rows == 0ULL) return TENZZA_STRING_OK;
    if (rows >= std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    // O(|dict|) LocalDict / GlobalDict pushdown for REPLACE & SPLIT_PART.
    {
        const int32_t drc_rs = TryRunDictReplaceSplitHost(
            src_dev, vnative_opt, vdict_opt, op_mode, h_arg1, arg1_len, h_arg2_or_null, arg2_len,
            split_part_index, rows, dst_out, device_id);
        if (drc_rs != kDictPushdownFallback) return drc_rs;
    }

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

    size_t need = kScratchAlign;
    if ((arg1_len > 0u && !AddAligned(need, arg1_len, 1u)) ||
        (replace && arg2_len > 0u && !AddAligned(need, arg2_len, 1u)) ||
        (op_mode == 1u && !AddAligned(need, static_cast<size_t>(rows), sizeof(uint32_t))) ||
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
    auto *d_meta = ba.Alloc<StringMeasureMeta>(1u);
    uint8_t *d_arg1 = (arg1_len > 0u) ? ba.Alloc<uint8_t>(arg1_len) : nullptr;
    uint8_t *d_arg2 = (replace && arg2_len > 0u) ? ba.Alloc<uint8_t>(arg2_len) : nullptr;
    uint32_t *d_rel_off = (op_mode == 1u) ? ba.Alloc<uint32_t>(static_cast<size_t>(rows)) : nullptr;
    auto *d_row_len = static_cast<uint32_t *>(b_lengths.ptr);
    auto *d_offsets = static_cast<uint32_t *>(b_offsets.ptr);
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || (arg1_len > 0u && !d_arg1) ||
        (replace && arg2_len > 0u && !d_arg2) || (op_mode == 1u && !d_rel_off) ||
        !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
        (arg1_len > 0u &&
         HipFail(hipMemcpyAsync(d_arg1, h_arg1, arg1_len, hipMemcpyHostToDevice, stream))) ||
        (replace && arg2_len > 0u &&
         HipFail(hipMemcpyAsync(d_arg2, h_arg2_or_null, arg2_len, hipMemcpyHostToDevice,
                                stream)))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(rows);
    const bool allow_large_buf = (src_dev.kind == kInVNativeFsst && arg1_len > kFsstStreamMatchMax);
    if (replace) {
        if (op_mode != TENZZA_REPLACE_ALL) {
            ReplaceMeasureKernel<false, true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_arg1, arg1_len, arg2_len, op_mode, rows, d_row_len,
                d_offsets, static_cast<uint64_t *>(b_valid.ptr), d_meta->flags, &d_meta->total_bytes);
        } else if (allow_large_buf) {
            ReplaceMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_arg1, arg1_len, arg2_len, op_mode, rows, d_row_len,
                d_offsets, static_cast<uint64_t *>(b_valid.ptr), d_meta->flags, &d_meta->total_bytes);
        } else {
            ReplaceMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_arg1, arg1_len, arg2_len, op_mode, rows, d_row_len,
                d_offsets, static_cast<uint64_t *>(b_valid.ptr), d_meta->flags, &d_meta->total_bytes);
        }
    } else {
        if (allow_large_buf) {
            SplitPartMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_arg1, arg1_len, split_part_index, rows, d_rel_off, d_row_len,
                d_offsets, static_cast<uint64_t *>(b_valid.ptr), d_meta->flags, &d_meta->total_bytes);
        } else {
            SplitPartMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_arg1, arg1_len, split_part_index, rows, d_rel_off, d_row_len,
                d_offsets, static_cast<uint64_t *>(b_valid.ptr), d_meta->flags, &d_meta->total_bytes);
        }
    }
    auto *hm = reinterpret_cast<StringMeasureMeta *>(sc.h_meta());
    if (!FinishStringMeasure(stream, d_temp, temp_alloc, d_row_len, d_offsets, scan_count,
                             d_meta, hm)) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if ((hm->flags[1] & kExtFlagOvf) != 0u || total_bytes > kMaxExtOutBytes) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    if (total_bytes > 0ULL && !b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    if (total_bytes > 0ULL) {
        guard.dirty = true;
        if (replace) {
            if (op_mode != TENZZA_REPLACE_ALL) {
                ReplaceCopyKernel<false, true><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, d_arg1, arg1_len, d_arg2, arg2_len, op_mode,
                    d_offsets, d_row_len, rows,
                    static_cast<uint8_t *>(b_data.ptr));
            } else if (allow_large_buf) {
                ReplaceCopyKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, d_arg1, arg1_len, d_arg2, arg2_len, op_mode,
                    d_offsets, d_row_len, rows,
                    static_cast<uint8_t *>(b_data.ptr));
            } else {
                ReplaceCopyKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, d_arg1, arg1_len, d_arg2, arg2_len, op_mode,
                    d_offsets, d_row_len, rows,
                    static_cast<uint8_t *>(b_data.ptr));
            }
        } else {
            SliceCopyFromInputKernel<<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_rel_off, d_offsets, d_row_len, rows,
                static_cast<uint8_t *>(b_data.ptr));
        }
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }

    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_lengths.Release());
    if (hm->flags[0] != 0u) {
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

int32_t tenzza_string_regexp(const TenzzaColumnView *src_col, uint8_t op_mode,
                              const char *h_pattern, uint32_t pattern_len,
                              const char *h_options_or_null, uint32_t options_len,
                              int32_t group_idx, TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::string::ext;
    if (!dst_out) return TENZZA_STRING_ERR_INVALID_ARG;
    const int32_t out_dtype = (op_mode == 2u) ? TENZZA_DTYPE_VARCHAR : TENZZA_DTYPE_BOOL;
    ResetOutView(dst_out, out_dtype);
    if (!src_col) return TENZZA_STRING_ERR_INVALID_ARG;
    if (op_mode > 2u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (pattern_len > 0u && !h_pattern) return TENZZA_STRING_ERR_INVALID_ARG;
    if (options_len > 0u && !h_options_or_null) return TENZZA_STRING_ERR_INVALID_ARG;
    if (op_mode == 2u && (group_idx < 0 || group_idx > static_cast<int32_t>(kRegexMaxGroups))) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }

    auto fallback_nfa = [&]() -> int32_t {
        TenzzaRegexNfaSpec spec{};
        spec.op_mode = op_mode;
        spec.extract_group_idx = group_idx;
        spec.pattern_len = pattern_len;
        spec.h_pattern = h_pattern;
        spec.options_len = options_len;
        spec.h_options_or_null = h_options_or_null;
        return tenzza_string_regex_nfa_eval(src_col, &spec, dst_out, device_id);
    };

    // Parse legacy fast-path regex options left-to-right; delegate to unified NFA on extended options.
    bool ci = false;
    bool dotall = false;
    bool legacy_ok = true;
    for (uint32_t i = 0u; i < options_len; ++i) {
        const char ch = h_options_or_null[i];
        if (ch == 'i') ci = true;
        else if (ch == 'c') ci = false;
        else if (ch == 's') dotall = true;
        else if (ch == 'p') dotall = false;
        else {
            legacy_ok = false;
            break;
        }
    }
    if (!legacy_ok) return fallback_nfa();

    // Compile pattern on host before touching GPU; delegate to unified NFA when legacy rejects.
    RegexProgramDev h_prog{};
    RegexHostCompiler compiler(reinterpret_cast<const uint8_t *>(h_pattern), pattern_len, ci,
                               dotall, op_mode == 2u, group_idx, h_prog);
    if (!compiler.Compile()) return fallback_nfa();
    h_prog.full_match = (op_mode == 1u) ? 1u : 0u;

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative_opt;
    std::shared_ptr<GpuVarcharDictCol> vdict_opt;
    ExtStrInputDev src_dev{};
    const int32_t rrc = ResolveStringInput(*src_col, src_dev, pinned, &vnative_opt, &vdict_opt);
    if (rrc != TENZZA_STRING_OK) return rrc;

    const uint64_t rows = src_dev.row_count;
    if (rows == 0ULL) return TENZZA_STRING_OK;
    if (rows >= std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    const uint64_t valid_words = NumBitmaskWords(rows);
    const uint32_t grid = GridBlocksFor(rows);

    // Mode 0/1: REGEXP_MATCHES / REGEXP_FULL_MATCH -> FLAT BOOL
    if (op_mode == 0u || op_mode == 1u) {
        const int32_t drc_b = TryRunDictRegexpBoolHost(src_dev, vnative_opt, vdict_opt, h_prog,
                                                       rows, dst_out, device_id);
        if (drc_b == TENZZA_STRING_ERR_UNSUPPORTED_OP) return fallback_nfa();
        if (drc_b != kDictPushdownFallback) return drc_b;

        const int32_t leg_rc = [&]() -> int32_t {
            ScopedDeviceBuf b_data(device_id);
            ScopedDeviceBuf b_valid(device_id);
            if (!b_data.Alloc(rows * sizeof(uint8_t)) ||
                !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }

            const bool use_global_dict = (vdict_opt != nullptr);
            const size_t dict_entries =
                use_global_dict ? (static_cast<size_t>(vdict_opt->num_unique) + 1u) : 0u;

            size_t need = kScratchAlign * 2u;
            if (!AddAligned(need, 1u, sizeof(RegexProgramDev)) ||
                (use_global_dict && !AddAligned(need, dict_entries, 1u))) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }

            DefaultStreamFence fence;
            auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need,
                                                                       device_id);
            if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }
            hipStream_t stream = sc.stream();
            StreamSyncGuard guard(stream);
            if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
            RegexProgramDev *d_prog = ba.Alloc<RegexProgramDev>(1u);
            uint8_t *d_epred = use_global_dict ? ba.Alloc<uint8_t>(dict_entries) : nullptr;
            if (!d_flags || !d_prog || (use_global_dict && !d_epred)) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }

            guard.dirty = true;
            if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
                HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(RegexProgramDev),
                                       hipMemcpyHostToDevice, stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }

            if (use_global_dict) {
                RegexBoolGlobalDictEntryKernel<<<GridBlocksFor(dict_entries), kBlockThreads, 0,
                                                 stream>>>(
                    vdict_opt->d_dict_bytes, vdict_opt->d_dict_off, vdict_opt->d_dict_len,
                    vdict_opt->num_unique, d_prog, d_epred);
                RegexBoolGlobalDictBroadcastKernel<<<grid, kBlockThreads, 0, stream>>>(
                    vdict_opt->d_row_codes, rows, vdict_opt->num_unique, d_epred,
                    static_cast<uint8_t *>(b_data.ptr), static_cast<uint64_t *>(b_valid.ptr),
                    d_flags);
            } else if (src_dev.kind == kInVNativeFsst) {
                RegexBoolRowKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, d_prog, rows, static_cast<uint8_t *>(b_data.ptr),
                    static_cast<uint64_t *>(b_valid.ptr), d_flags);
            } else {
                RegexBoolRowKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, d_prog, rows, static_cast<uint8_t *>(b_data.ptr),
                    static_cast<uint64_t *>(b_valid.ptr), d_flags);
            }
            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

            auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
            if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u,
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            guard.dirty = false;
            if (h_flags[1] != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

            dst_out->d_data = b_data.Release();
            if (h_flags[0] != 0u) {
                dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
                dst_out->has_nulls = 1u;
            } else {
                dst_out->d_valid_bits = nullptr;
                dst_out->has_nulls = 0u;
            }
            dst_out->row_count = rows;
            dst_out->byte_count = rows;
            return TENZZA_STRING_OK;
        }();
        if (leg_rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return fallback_nfa();
        return leg_rc;
    }

    // Mode 2: REGEXP_EXTRACT -> FLAT VARCHAR
    const uint8_t empty_group_fast =
        (static_cast<uint32_t>(group_idx) > h_prog.num_groups) ? 1u : 0u;
    if (empty_group_fast == 0u) {
        const int32_t drc_ex = TryRunDictRegexpExtractHost(src_dev, vnative_opt, vdict_opt, h_prog,
                                                           rows, dst_out, device_id);
        if (drc_ex == TENZZA_STRING_ERR_UNSUPPORTED_OP) return fallback_nfa();
        if (drc_ex != kDictPushdownFallback) return drc_ex;
    }

    const int32_t ext_rc = [&]() -> int32_t {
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

        size_t need = kScratchAlign;
        if (!AddAligned(need, 1u, sizeof(RegexProgramDev)) ||
            !AddAligned(need, static_cast<size_t>(rows), sizeof(uint32_t)) ||
            !AddAligned(need, scan_temp, 1u)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }

        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need,
                                                                   device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<StringMeasureMeta>(1u);
        RegexProgramDev *d_prog = ba.Alloc<RegexProgramDev>(1u);
        uint32_t *d_rel_off = ba.Alloc<uint32_t>(static_cast<size_t>(rows));
        auto *d_row_len = static_cast<uint32_t *>(b_lengths.ptr);
        auto *d_offsets = static_cast<uint32_t *>(b_offsets.ptr);
        const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
        void *d_temp = ba.AllocBytes(temp_alloc);
        if (!d_meta || !d_prog || !d_rel_off || !d_temp) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }

        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
            (empty_group_fast == 0u &&
             HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(RegexProgramDev),
                                    hipMemcpyHostToDevice, stream)))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }

        if (src_dev.kind == kInVNativeFsst) {
            RegexExtractMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, empty_group_fast, rows, d_rel_off, d_row_len,
                d_offsets, static_cast<uint64_t *>(b_valid.ptr), d_meta->flags,
                &d_meta->total_bytes);
        } else {
            RegexExtractMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, empty_group_fast, rows, d_rel_off, d_row_len,
                d_offsets, static_cast<uint64_t *>(b_valid.ptr), d_meta->flags,
                &d_meta->total_bytes);
        }
        auto *hm = reinterpret_cast<StringMeasureMeta *>(sc.h_meta());
        if (!FinishStringMeasure(stream, d_temp, temp_alloc, d_row_len, d_offsets, scan_count,
                                 d_meta, hm)) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;

        if (hm->flags[1] != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
        if (total_bytes > kMaxExtOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        if (total_bytes > 0ULL && !b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        if (total_bytes > 0ULL) {
            guard.dirty = true;
            SliceCopyFromInputKernel<<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_rel_off, d_offsets, d_row_len, rows,
                static_cast<uint8_t *>(b_data.ptr));
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            guard.dirty = false;
        }

        dst_out->d_data = b_data.Release();
        dst_out->d_offs = static_cast<uint32_t *>(b_offsets.Release());
        dst_out->d_lens = static_cast<uint32_t *>(b_lengths.Release());
        if (hm->flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        } else {
            dst_out->d_valid_bits = nullptr;
            dst_out->has_nulls = 0u;
        }
        dst_out->row_count = rows;
        dst_out->byte_count = total_bytes;
        return TENZZA_STRING_OK;
    }();
    if (ext_rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return fallback_nfa();
    return ext_rc;
}

int32_t tenzza_string_case_when(const TenzzaColumnView *conds, const TenzzaColumnView *thens,
                                 uint32_t num_branches, const TenzzaColumnView *else_col_or_null,
                                 uint64_t row_count, TenzzaColumnView *dst_out,
                                 int32_t device_id) {
    using namespace tenzza::string::ext;
    if (!dst_out) return TENZZA_STRING_ERR_INVALID_ARG;
    ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
    if (!conds || !thens || num_branches == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    if (num_branches > 256u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    if (row_count == 0ULL) return TENZZA_STRING_OK;
    if (row_count >= std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    std::vector<ExtBoolInputDev> h_conds(num_branches);
    for (uint32_t b = 0u; b < num_branches; ++b) {
        const auto &c = conds[b];
        if (c.storage_kind != TENZZA_STORAGE_FLAT ||
            (c.dtype != TENZZA_DTYPE_BOOL && c.dtype != TENZZA_DTYPE_U8)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (c.row_count != row_count && c.row_count != 1ULL) return TENZZA_STRING_ERR_INVALID_ARG;
        ExtBoolInputDev bd{};
        bd.row_count = c.row_count;
        if (c.row_count == 1ULL && c.has_nulls != 0u && !c.d_data && !c.d_valid_bits) {
            bd.const_null = 1u;
        } else {
            if (!c.d_data) return TENZZA_STRING_ERR_INVALID_ARG;
            bd.d_data = static_cast<const uint8_t *>(c.d_data);
            bd.d_valid_bits = c.d_valid_bits;
        }
        h_conds[b] = bd;
    }

    const uint8_t has_else = (else_col_or_null != nullptr) ? 1u : 0u;
    const uint32_t num_vals = num_branches + (has_else ? 1u : 0u);
    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::vector<ExtStrInputDev> h_vals(num_vals);
    for (uint32_t b = 0u; b < num_branches; ++b) {
        const int32_t rrc = ResolveStringInput(thens[b], h_vals[b], pinned);
        if (rrc != TENZZA_STRING_OK) return rrc;
        if (h_vals[b].row_count != row_count && h_vals[b].row_count != 1ULL) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
    }
    if (has_else) {
        const int32_t rrc = ResolveStringInput(*else_col_or_null, h_vals[num_branches], pinned);
        if (rrc != TENZZA_STRING_OK) return rrc;
        if (h_vals[num_branches].row_count != row_count &&
            h_vals[num_branches].row_count != 1ULL) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
    }

    const uint64_t valid_words = NumBitmaskWords(row_count);
    ScopedDeviceBuf b_offsets(device_id);
    ScopedDeviceBuf b_lengths(device_id);
    ScopedDeviceBuf b_valid(device_id);
    ScopedDeviceBuf b_data(device_id);
    if (!b_offsets.Alloc((row_count + 1ULL) * sizeof(uint32_t)) ||
        !b_lengths.Alloc(row_count * sizeof(uint32_t)) ||
        !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    const size_t scan_count = static_cast<size_t>(row_count);
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_temp,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = kScratchAlign;
    if (!AddAligned(need, num_branches, sizeof(ExtBoolInputDev)) ||
        !AddAligned(need, num_vals, sizeof(ExtStrInputDev)) ||
        !AddAligned(need, static_cast<size_t>(row_count), sizeof(uint16_t)) ||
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
    auto *d_meta = ba.Alloc<StringMeasureMeta>(1u);
    ExtBoolInputDev *d_conds = ba.Alloc<ExtBoolInputDev>(num_branches);
    ExtStrInputDev *d_vals = ba.Alloc<ExtStrInputDev>(num_vals);
    uint16_t *d_win_branch = ba.Alloc<uint16_t>(static_cast<size_t>(row_count));
    auto *d_row_len = static_cast<uint32_t *>(b_lengths.ptr);
    auto *d_offsets = static_cast<uint32_t *>(b_offsets.ptr);
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || !d_conds || !d_vals || !d_win_branch || !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
        HipFail(hipMemcpyAsync(d_conds, h_conds.data(), num_branches * sizeof(ExtBoolInputDev),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_vals, h_vals.data(), num_vals * sizeof(ExtStrInputDev),
                               hipMemcpyHostToDevice, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(row_count);
    CaseWhenMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_conds, d_vals, num_branches, has_else, row_count, d_win_branch, d_row_len,
        d_offsets, static_cast<uint64_t *>(b_valid.ptr), d_meta->flags, &d_meta->total_bytes);
    auto *hm = reinterpret_cast<StringMeasureMeta *>(sc.h_meta());
    if (!FinishStringMeasure(stream, d_temp, temp_alloc, d_row_len, d_offsets, scan_count,
                             d_meta, hm)) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if (hm->flags[1] != 0u || total_bytes > kMaxExtOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    if (total_bytes > 0ULL && !b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    if (total_bytes > 0ULL) {
        guard.dirty = true;
        CaseWhenCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_vals, d_win_branch, d_offsets, d_row_len,
            row_count, static_cast<uint8_t *>(b_data.ptr));
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }

    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_lengths.Release());
    if (hm->flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = row_count;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

int32_t tenzza_string_regexp_replace(const TenzzaColumnView *src_col, const char *h_pattern,
                                      uint32_t pattern_len, const char *h_rewrite,
                                      uint32_t rewrite_len, const char *h_options_or_null,
                                      uint32_t options_len, uint64_t slice_row_offset,
                                      uint64_t slice_row_count, TenzzaColumnView *dst_out,
                                      int32_t device_id) {
    uint32_t out_mode = TENZZA_RXREP_OUT_VARCHAR;
    if (dst_out != nullptr && dst_out->dtype == TENZZA_DTYPE_I64 &&
        dst_out->store_table_hash == TENZZA_RXREP_OUT_MODE_MAGIC &&
        (dst_out->store_col_idx == TENZZA_RXREP_OUT_LENGTH_UTF8 ||
         dst_out->store_col_idx == TENZZA_RXREP_OUT_LENGTH_BYTES)) {
        out_mode = dst_out->store_col_idx;
    }
    const int32_t rc = tenzza::string::ext::EvalRegexReplaceHost(
        src_col, h_pattern, pattern_len, h_rewrite, rewrite_len, h_options_or_null, options_len,
        slice_row_offset, slice_row_count, dst_out, device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        TenzzaRegexNfaSpec spec{};
        spec.op_mode = TENZZA_REGEX_NFA_REPLACE;
        spec.pattern_len = pattern_len;
        spec.h_pattern = h_pattern;
        spec.h_rewrite_or_null = h_rewrite;
        spec.rewrite_len = rewrite_len;
        spec.options_len = options_len;
        spec.h_options_or_null = h_options_or_null;
        if (slice_row_offset == 0ULL && slice_row_count == 0ULL &&
            out_mode == TENZZA_RXREP_OUT_VARCHAR) {
            return tenzza_string_regex_nfa_eval(src_col, &spec, dst_out, device_id);
        }
        return tenzza::string::nfa::EvalRegexNfaInternal(
            src_col, &spec, slice_row_offset, slice_row_count, out_mode, dst_out, device_id);
    }
    return rc;
}

int32_t tenzza_string_fused_chain(const TenzzaColumnView *src_col,
                                   const TenzzaFusedStringChainDesc *desc,
                                   TenzzaColumnView *dst_out, int32_t device_id) {
    return tenzza::string::ext::EvalFusedStringChainHost(src_col, desc, dst_out, device_id);
}

} // extern "C"
