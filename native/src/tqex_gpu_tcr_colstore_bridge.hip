// SPDX-License-Identifier: Apache-2.0
// General GPU Resident Column Store <-> TCR Device Column Bridge & Exact Temporal Evaluators.
//   - Compressed-in-VRAM predicate-first mask evaluation (VARCHAR LocalDict/FSST/Flat & Fixed)
//   - Full and sparse (d_row_ids) VRAM-to-VRAM materialization into TcrDeviceColumn buffers
//   - Dictionary-weighted O(num_dict_entries) grouped COUNT(*) over VRAM-resident LOCAL_DICT columns
//   - Exact finite-checked GPU to_timestamp(double) and constant-offset hour(timestamp) evaluators
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero LibTorch).
#include "tqex_gpu_column_store_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" int32_t tqex_tcr_device_alloc_v1(uint64_t bytes, void **d_ptr_out, int32_t device_id);
extern "C" int32_t tqex_tcr_device_free_v1(void *d_ptr, int32_t device_id);

namespace tqex_gpu_store_internal {

namespace {

constexpr int32_t kFiltEq = 0;
constexpr int32_t kFiltNe = 1;
constexpr int32_t kFiltLt = 2;
constexpr int32_t kFiltLe = 3;
constexpr int32_t kFiltGt = 4;
constexpr int32_t kFiltGe = 5;
constexpr int32_t kFiltIn = 6;
constexpr int32_t kFiltIsNull = 7;
constexpr int32_t kFiltIsNotNull = 8;

struct ScopedGpuBuf {
    void *ptr = nullptr;
    bool from_tcr_pool = false;
    ScopedGpuBuf() = default;
    ScopedGpuBuf(const ScopedGpuBuf &) = delete;
    ScopedGpuBuf &operator=(const ScopedGpuBuf &) = delete;
    ScopedGpuBuf(ScopedGpuBuf &&o) noexcept : ptr(o.ptr), from_tcr_pool(o.from_tcr_pool) {
        o.ptr = nullptr;
        o.from_tcr_pool = false;
    }
    ScopedGpuBuf &operator=(ScopedGpuBuf &&o) noexcept {
        if (this != &o) {
            Reset();
            ptr = o.ptr;
            from_tcr_pool = o.from_tcr_pool;
            o.ptr = nullptr;
            o.from_tcr_pool = false;
        }
        return *this;
    }
    ~ScopedGpuBuf() { Reset(); }
    void Reset() {
        if (!ptr) return;
        if (from_tcr_pool) {
            (void)tqex_tcr_device_free_v1(ptr, 0);
        } else {
            (void)hipFree(ptr);
        }
        ptr = nullptr;
        from_tcr_pool = false;
    }
    bool Alloc(size_t bytes) {
        Reset();
        const size_t req = std::max<size_t>(bytes, 16u);
        if (tqex_tcr_device_alloc_v1(static_cast<uint64_t>(req), &ptr, 0) == 0 && ptr != nullptr) {
            from_tcr_pool = true;
            return true;
        }
        ptr = nullptr;
        from_tcr_pool = false;
        return StoreAllocWithEvict(&ptr, req);
    }
    template <class T>
    T *As() const {
        return reinterpret_cast<T *>(ptr);
    }
};

__device__ __forceinline__ bool RowValidBitDev(const uint64_t *valid_bits, uint64_t idx) {
    if (!valid_bits) return true;
    return ((valid_bits[idx >> 6u] >> (idx & 63u)) & 1ULL) != 0ULL;
}

__device__ __forceinline__ uint32_t FsstDecodedByteLenDev(const uint8_t *cbytes, uint32_t clen,
                                                          const uint8_t *slen) {
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) out += 1u;
            i += 2u;
        } else {
            out += static_cast<uint32_t>(slen[c]);
            i += 1u;
        }
    }
    return out;
}

__device__ __forceinline__ void FsstDecodeWriteDev(const uint8_t *cbytes, uint32_t clen,
                                                   const uint64_t *sym, const uint8_t *slen,
                                                   uint8_t *dst) {
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) dst[pos++] = cbytes[i + 1u];
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0u; k < L; ++k) {
                dst[pos++] = static_cast<uint8_t>(w & 0xFFu);
                w >>= 8u;
            }
            i += 1u;
        }
    }
}

__device__ __forceinline__ int CompareFlatBytesDev(const uint8_t *a, uint32_t alen,
                                                   const uint8_t *b, uint32_t blen) {
    const uint32_t m = (alen < blen) ? alen : blen;
    for (uint32_t i = 0u; i < m; ++i) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    if (alen != blen) return (alen < blen) ? -1 : 1;
    return 0;
}

__device__ __forceinline__ bool EvalVarcharSpanPredDev(const VarcharNativeRowSpan &sp,
                                                       const uint64_t *sym, const uint8_t *slen,
                                                       int32_t op, const uint8_t *lit_bytes,
                                                       const uint32_t *lit_offs,
                                                       uint32_t num_lits) {
    if (op == kFiltIsNull) return sp.is_null != 0u;
    if (op == kFiltIsNotNull) return sp.is_null == 0u;
    if (sp.is_null != 0u) return false;
    if (op == kFiltIn) {
        for (uint32_t k = 0u; k < num_lits; ++k) {
            const uint32_t s = lit_offs[k];
            const uint32_t len = lit_offs[k + 1u] - s;
            const uint8_t *p = lit_bytes + s;
            bool eq = false;
            if (!sp.is_fsst) {
                eq = (sp.len == len) && (len == 0u || BytesEqUnaligned(sp.ptr, p, len));
            } else {
                eq = FsstEqualsFlat(sp.ptr, 0u, sp.len, sym, slen, p, len);
            }
            if (eq) return true;
        }
        return false;
    }
    if (num_lits == 0u) return false;
    const uint32_t s = lit_offs[0];
    const uint32_t len = lit_offs[1] - s;
    const uint8_t *p = lit_bytes + s;
    if (op == kFiltEq || op == kFiltNe) {
        bool eq = false;
        if (!sp.is_fsst) {
            eq = (sp.len == len) && (len == 0u || BytesEqUnaligned(sp.ptr, p, len));
        } else {
            eq = FsstEqualsFlat(sp.ptr, 0u, sp.len, sym, slen, p, len);
        }
        return (op == kFiltEq) ? eq : !eq;
    }
    int cmp = 0;
    if (!sp.is_fsst) {
        cmp = CompareFlatBytesDev(sp.ptr, sp.len, p, len);
    } else {
        VarcharNativeRowSpan rhs{};
        rhs.ptr = p;
        rhs.len = len;
        cmp = FsstCompareRow(sp, sym, slen, rhs, nullptr, nullptr);
    }
    if (op == kFiltLt) return cmp < 0;
    if (op == kFiltLe) return cmp <= 0;
    if (op == kFiltGt) return cmp > 0;
    if (op == kFiltGe) return cmp >= 0;
    return false;
}

// ============================================================================
// 1. Fast LocalDict Dictionary-Match + Tile Code Filter Kernel
// ============================================================================

struct DictSegTile {
    uint32_t seg_idx;
    uint32_t local_start;
    uint32_t count;
    uint32_t _pad;
};

__global__ void EvalLocalDictEntriesKernel(VNativeColView v, const uint64_t *__restrict__ d_entry_offs,
                                           uint32_t num_segs, int32_t op,
                                           const uint8_t *__restrict__ lit_bytes,
                                           const uint32_t *__restrict__ lit_offs,
                                           uint32_t num_lits,
                                           uint8_t *__restrict__ d_entry_match) {
    const uint32_t seg_idx = blockIdx.x;
    if (seg_idx >= num_segs) return;
    const VarcharNativeSegDesc seg = v.d_segs[seg_idx];
    const uint64_t base_off = d_entry_offs[seg_idx];
    const uint32_t *seg_idx_buf = v.d_idx + seg.idx_off;
    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    for (uint32_t code = threadIdx.x; code < seg.num_entries; code += blockDim.x) {
        VarcharNativeRowSpan sp =
            (seg.valid_kind == TQEX_VALID_ALL_NULL)
                ? VarcharNativeRowSpan{nullptr, 0u, 1u, 0u}
                : VarcharNativeReadLocalDictEntry(code, seg.num_entries, seg.empty_code,
                                                  seg.bytes_len, seg_idx_buf, seg_bytes);
        d_entry_match[base_off + code] =
            EvalVarcharSpanPredDev(sp, nullptr, nullptr, op, lit_bytes, lit_offs, num_lits) ? 1u
                                                                                            : 0u;
    }
}

__global__ void ApplyLocalDictFilterMaskKernel(VNativeColView v,
                                               const uint64_t *__restrict__ d_entry_offs,
                                               const uint8_t *__restrict__ d_entry_match,
                                               const DictSegTile *__restrict__ d_tiles,
                                               uint32_t num_tiles, int32_t op,
                                               uint8_t *__restrict__ d_mask_inout) {
    const uint32_t tidx = blockIdx.x;
    if (tidx >= num_tiles) return;
    const DictSegTile tile = d_tiles[tidx];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    const uint64_t base_off = d_entry_offs[tile.seg_idx];
    const uint8_t *packed = v.d_packed + seg.packed_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK && v.d_valid_bits)
            ? (v.d_valid_bits + (seg.valid_off >> 3u))
            : nullptr;
    const uint8_t null_pass = (op == kFiltIsNull) ? 1u : 0u;
    const uint8_t all_null = (seg.valid_kind == TQEX_VALID_ALL_NULL) ? 1u : 0u;
    const uint32_t bw = static_cast<uint32_t>(seg.bit_width);
    const uint32_t *codes32 = (bw == 32u) ? reinterpret_cast<const uint32_t *>(packed) : nullptr;

    for (uint32_t i = threadIdx.x; i < tile.count; i += blockDim.x) {
        const uint32_t row_in_seg = tile.local_start + i;
        const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(row_in_seg);
        if (d_mask_inout[abs_row] == 0u) continue;
        if (all_null) {
            if (!null_pass) d_mask_inout[abs_row] = 0u;
            continue;
        }
        if (vwords && (((vwords[row_in_seg >> 6u] >> (row_in_seg & 63u)) & 1ULL) == 0ULL)) {
            if (!null_pass) d_mask_inout[abs_row] = 0u;
            continue;
        }
        const uint32_t code =
            codes32 ? codes32[row_in_seg] : UnpackBitpackedU32(packed, row_in_seg, seg.bit_width);
        const uint8_t pass =
            (code < seg.num_entries) ? d_entry_match[base_off + code] : null_pass;
        if (!pass) d_mask_inout[abs_row] = 0u;
    }
}

__global__ void EvalFlexVarcharFilterMaskKernel(FlexStrColDev col, uint64_t total_rows, int32_t op,
                                                const uint8_t *__restrict__ lit_bytes,
                                                const uint32_t *__restrict__ lit_offs,
                                                uint32_t num_lits,
                                                uint8_t *__restrict__ d_mask_inout) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < total_rows; row += stride) {
        if (d_mask_inout[row] == 0u) continue;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadFlexStrRowDev(col, row, sym, slen);
        if (!EvalVarcharSpanPredDev(sp, sym, slen, op, lit_bytes, lit_offs, num_lits)) {
            d_mask_inout[row] = 0u;
        }
    }
}

// ============================================================================
// 2. Fixed-Width Filter Mask & Materialization Kernels
// ============================================================================

__device__ __forceinline__ int64_t LoadFixedAsI64Dev(const void *d_data, uint8_t width,
                                                     uint8_t is_signed, uint64_t row) {
    if (width == 1u) {
        return is_signed ? static_cast<int64_t>(reinterpret_cast<const int8_t *>(d_data)[row])
                         : static_cast<int64_t>(reinterpret_cast<const uint8_t *>(d_data)[row]);
    }
    if (width == 2u) {
        return is_signed ? static_cast<int64_t>(reinterpret_cast<const int16_t *>(d_data)[row])
                         : static_cast<int64_t>(reinterpret_cast<const uint16_t *>(d_data)[row]);
    }
    if (width == 4u) {
        return is_signed ? static_cast<int64_t>(reinterpret_cast<const int32_t *>(d_data)[row])
                         : static_cast<int64_t>(reinterpret_cast<const uint32_t *>(d_data)[row]);
    }
    return reinterpret_cast<const int64_t *>(d_data)[row];
}

__device__ __forceinline__ double LoadFixedAsF64Dev(const void *d_data, uint8_t width,
                                                    uint64_t row) {
    if (width == 4u) {
        return static_cast<double>(reinterpret_cast<const float *>(d_data)[row]);
    }
    return reinterpret_cast<const double *>(d_data)[row];
}

__global__ void EvalFixedFilterMaskKernel(const void *__restrict__ d_data,
                                          const uint8_t *__restrict__ d_valid, uint64_t total_rows,
                                          uint8_t width, uint8_t is_signed, uint8_t is_float,
                                          int32_t op, const int64_t *__restrict__ d_vals,
                                          const double *__restrict__ d_dvals, uint32_t num_vals,
                                          uint8_t *__restrict__ d_mask_inout) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < total_rows; row += stride) {
        if (d_mask_inout[row] == 0u) continue;
        const bool valid = !d_valid || (d_valid[row] != 0u);
        if (op == kFiltIsNull) {
            if (valid) d_mask_inout[row] = 0u;
            continue;
        }
        if (op == kFiltIsNotNull) {
            if (!valid) d_mask_inout[row] = 0u;
            continue;
        }
        if (!valid) {
            d_mask_inout[row] = 0u;
            continue;
        }
        bool ok = false;
        if (is_float) {
            const double v = LoadFixedAsF64Dev(d_data, width, row);
            if (op == kFiltIn) {
                for (uint32_t k = 0u; k < num_vals; ++k) {
                    if (v == d_dvals[k]) {
                        ok = true;
                        break;
                    }
                }
            } else if (num_vals > 0u) {
                const double c = d_dvals[0];
                if (op == kFiltEq) ok = (v == c);
                else if (op == kFiltNe) ok = (v != c);
                else if (op == kFiltLt) ok = (v < c);
                else if (op == kFiltLe) ok = (v <= c);
                else if (op == kFiltGt) ok = (v > c);
                else if (op == kFiltGe) ok = (v >= c);
            }
        } else if (!is_signed && width == 8u) {
            const uint64_t v = reinterpret_cast<const uint64_t *>(d_data)[row];
            if (op == kFiltIn) {
                for (uint32_t k = 0u; k < num_vals; ++k) {
                    if (v == static_cast<uint64_t>(d_vals[k])) {
                        ok = true;
                        break;
                    }
                }
            } else if (num_vals > 0u) {
                const uint64_t c = static_cast<uint64_t>(d_vals[0]);
                if (op == kFiltEq) ok = (v == c);
                else if (op == kFiltNe) ok = (v != c);
                else if (op == kFiltLt) ok = (v < c);
                else if (op == kFiltLe) ok = (v <= c);
                else if (op == kFiltGt) ok = (v > c);
                else if (op == kFiltGe) ok = (v >= c);
            }
        } else {
            const int64_t v = LoadFixedAsI64Dev(d_data, width, is_signed, row);
            if (op == kFiltIn) {
                for (uint32_t k = 0u; k < num_vals; ++k) {
                    if (v == d_vals[k]) {
                        ok = true;
                        break;
                    }
                }
            } else if (num_vals > 0u) {
                const int64_t c = d_vals[0];
                if (op == kFiltEq) ok = (v == c);
                else if (op == kFiltNe) ok = (v != c);
                else if (op == kFiltLt) ok = (v < c);
                else if (op == kFiltLe) ok = (v <= c);
                else if (op == kFiltGt) ok = (v > c);
                else if (op == kFiltGe) ok = (v >= c);
            }
        }
        if (!ok) d_mask_inout[row] = 0u;
    }
}

__global__ void MaterializeFixedValsKernel(const void *__restrict__ d_src,
                                           const uint32_t *__restrict__ d_row_ids,
                                           uint64_t out_rows, uint8_t src_width,
                                           uint8_t src_is_signed, uint8_t dst_width,
                                           uint8_t dst_is_float, void *__restrict__ d_dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < out_rows;
         i += stride) {
        const uint64_t r = d_row_ids ? static_cast<uint64_t>(d_row_ids[i]) : i;
        if (dst_is_float) {
            if (dst_width == 4u) {
                float v = (src_width == 4u) ? reinterpret_cast<const float *>(d_src)[r]
                                            : static_cast<float>(
                                                  reinterpret_cast<const double *>(d_src)[r]);
                reinterpret_cast<float *>(d_dst)[i] = v;
            } else {
                double v = LoadFixedAsF64Dev(d_src, src_width, r);
                reinterpret_cast<double *>(d_dst)[i] = v;
            }
        } else if (src_width == dst_width) {
            if (dst_width == 1u) {
                reinterpret_cast<uint8_t *>(d_dst)[i] =
                    reinterpret_cast<const uint8_t *>(d_src)[r];
            } else if (dst_width == 2u) {
                reinterpret_cast<uint16_t *>(d_dst)[i] =
                    reinterpret_cast<const uint16_t *>(d_src)[r];
            } else if (dst_width == 4u) {
                reinterpret_cast<uint32_t *>(d_dst)[i] =
                    reinterpret_cast<const uint32_t *>(d_src)[r];
            } else {
                reinterpret_cast<uint64_t *>(d_dst)[i] =
                    reinterpret_cast<const uint64_t *>(d_src)[r];
            }
        } else {
            const int64_t v = LoadFixedAsI64Dev(d_src, src_width, src_is_signed, r);
            if (dst_width == 1u) reinterpret_cast<int8_t *>(d_dst)[i] = static_cast<int8_t>(v);
            else if (dst_width == 2u)
                reinterpret_cast<int16_t *>(d_dst)[i] = static_cast<int16_t>(v);
            else if (dst_width == 4u)
                reinterpret_cast<int32_t *>(d_dst)[i] = static_cast<int32_t>(v);
            else reinterpret_cast<int64_t *>(d_dst)[i] = v;
        }
    }
}

__global__ void PackByteValidToBitmaskKernel(const uint8_t *__restrict__ d_valid,
                                             const uint32_t *__restrict__ d_row_ids,
                                             uint64_t out_rows,
                                             uint64_t *__restrict__ d_valid_bits,
                                             uint32_t *__restrict__ d_any_null) {
    const uint64_t num_words = (out_rows + 63ULL) >> 6u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < num_words;
         w += stride) {
        const uint64_t base = w << 6u;
        const uint32_t lim =
            (base + 64ULL <= out_rows) ? 64u : static_cast<uint32_t>(out_rows - base);
        uint64_t mask = 0ULL;
        bool had_null = false;
        for (uint32_t b = 0u; b < lim; ++b) {
            const uint64_t idx = base + static_cast<uint64_t>(b);
            const uint64_t r = d_row_ids ? static_cast<uint64_t>(d_row_ids[idx]) : idx;
            if (d_valid[r] != 0u) {
                mask |= (1ULL << b);
            } else {
                had_null = true;
            }
        }
        d_valid_bits[w] = mask;
        if (had_null) atomicExch(d_any_null, 1u);
    }
}

// ============================================================================
// 3. VARCHAR Measure + Arbitrary-Size 3-Level Exclusive Scan + Gather Kernels
// ============================================================================

__device__ __forceinline__ VarcharNativeRowSpan ReadFlexStrRowFastDev(
    const FlexStrColDev &col, uint64_t abs_row, uint32_t uniform_rg_stride,
    const uint64_t *&sym_out, const uint8_t *&slen_out) {
    if (col.kind == 1 && uniform_rg_stride > 0u) {
        const uint32_t seg_idx = static_cast<uint32_t>(abs_row / uniform_rg_stride);
        if (seg_idx < col.vn.num_segs) {
            const uint32_t r_in_seg =
                static_cast<uint32_t>(abs_row - static_cast<uint64_t>(seg_idx) * uniform_rg_stride);
            return ReadVNativeSegRowDev(col.vn, seg_idx, r_in_seg, sym_out, slen_out);
        }
    }
    return ReadFlexStrRowDev(col, abs_row, sym_out, slen_out);
}

__device__ __forceinline__ void CopyBytesFastDev(uint8_t *dst, const uint8_t *src, uint32_t len) {
    uint32_t b = 0u;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0u) {
        for (; b + 4u <= len; b += 4u) {
            *reinterpret_cast<uint32_t *>(dst + b) = *reinterpret_cast<const uint32_t *>(src + b);
        }
    } else {
        for (; b + 4u <= len; b += 4u) {
            dst[b] = src[b];
            dst[b + 1u] = src[b + 1u];
            dst[b + 2u] = src[b + 2u];
            dst[b + 3u] = src[b + 3u];
        }
    }
    for (; b < len; ++b) {
        dst[b] = src[b];
    }
}

__global__ void MeasureFlexVarcharKernel(FlexStrColDev col, const uint32_t *__restrict__ d_row_ids,
                                         uint64_t out_rows, uint32_t uniform_rg_stride,
                                         uint32_t *__restrict__ d_out_lengths,
                                         uint8_t *__restrict__ d_out_valid_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < out_rows;
         i += stride) {
        const uint64_t r = d_row_ids ? static_cast<uint64_t>(d_row_ids[i]) : i;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadFlexStrRowFastDev(col, r, uniform_rg_stride, sym, slen);
        if (sp.is_null) {
            d_out_lengths[i] = 0u;
            if (d_out_valid_bytes) d_out_valid_bytes[i] = 0u;
        } else {
            const uint32_t len =
                sp.is_fsst ? FsstDecodedByteLenDev(sp.ptr, sp.len, slen) : sp.len;
            d_out_lengths[i] = len;
            if (d_out_valid_bytes) d_out_valid_bytes[i] = 1u;
        }
    }
}

__global__ void GatherFlexVarcharKernel(FlexStrColDev col, const uint32_t *__restrict__ d_row_ids,
                                        uint64_t out_rows, uint32_t uniform_rg_stride,
                                        const uint32_t *__restrict__ d_out_offsets,
                                        const uint32_t *__restrict__ d_out_lengths,
                                        uint8_t *__restrict__ d_out_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < out_rows;
         i += stride) {
        const uint32_t len = d_out_lengths[i];
        if (len == 0u) continue;
        const uint64_t r = d_row_ids ? static_cast<uint64_t>(d_row_ids[i]) : i;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadFlexStrRowFastDev(col, r, uniform_rg_stride, sym, slen);
        if (sp.is_null || sp.len == 0u) continue;
        uint8_t *dst = d_out_bytes + d_out_offsets[i];
        if (!sp.is_fsst) {
            CopyBytesFastDev(dst, sp.ptr, len);
        } else {
            FsstDecodeWriteDev(sp.ptr, sp.len, sym, slen, dst);
        }
    }
}

static uint32_t ComputeUniformVNativeRgStride(const GpuColEntry *entry) {
    if (!entry || entry->layout != COL_VARCHAR_NATIVE_COMP || !entry->vnative) return 0u;
    const auto &segs = entry->vnative->h_segs;
    if (segs.empty() || segs[0].row_count == 0u || segs[0].row_start != 0ULL) return 0u;
    const uint32_t stride = segs[0].row_count;
    for (size_t s = 0u; s < segs.size(); ++s) {
        if (segs[s].row_start != static_cast<uint64_t>(s) * static_cast<uint64_t>(stride)) {
            return 0u;
        }
        if (s + 1u < segs.size() && segs[s].row_count != stride) {
            return 0u;
        }
        if (s + 1u == segs.size() && segs[s].row_count > stride) {
            return 0u;
        }
    }
    return stride;
}

// Arbitrary-size exclusive scan (u32 -> u64 block sums -> exact u32 offsets + u64 total)
__global__ void BridgeBlockScanU32ToU64Kernel(const uint32_t *__restrict__ d_in,
                                              uint32_t *__restrict__ d_local_out,
                                              uint64_t *__restrict__ d_blk_sums, uint64_t n) {
    __shared__ uint64_t s_data[256];
    const uint64_t base = static_cast<uint64_t>(blockIdx.x) * 256ULL;
    const uint32_t tx = threadIdx.x;
    const uint64_t idx = base + tx;
    const uint64_t v = (idx < n) ? static_cast<uint64_t>(d_in[idx]) : 0ULL;
    s_data[tx] = v;
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1u) {
        const uint64_t add = (tx >= off) ? s_data[tx - off] : 0ULL;
        __syncthreads();
        s_data[tx] += add;
        __syncthreads();
    }
    if (idx < n) {
        d_local_out[idx] = static_cast<uint32_t>(s_data[tx] - v);
    }
    if (tx == 255u) {
        d_blk_sums[blockIdx.x] = s_data[255];
    }
}

__global__ void BridgeBlockScanU64Kernel(const uint64_t *__restrict__ d_in,
                                         uint64_t *__restrict__ d_out,
                                         uint64_t *__restrict__ d_blk_sums, uint64_t n) {
    __shared__ uint64_t s_data[256];
    const uint64_t base = static_cast<uint64_t>(blockIdx.x) * 256ULL;
    const uint32_t tx = threadIdx.x;
    const uint64_t idx = base + tx;
    const uint64_t v = (idx < n) ? d_in[idx] : 0ULL;
    s_data[tx] = v;
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1u) {
        const uint64_t add = (tx >= off) ? s_data[tx - off] : 0ULL;
        __syncthreads();
        s_data[tx] += add;
        __syncthreads();
    }
    if (idx < n) {
        d_out[idx] = s_data[tx] - v;
    }
    if (d_blk_sums && tx == 255u) {
        d_blk_sums[blockIdx.x] = s_data[255];
    }
}

__global__ void BridgeAddU64OffsetsKernel(uint64_t *__restrict__ d_data,
                                          const uint64_t *__restrict__ d_blk_offs, uint64_t n) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < n) {
        d_data[idx] += d_blk_offs[blockIdx.x];
    }
}

__global__ void BridgeFinalizeU32OffsetsKernel(uint32_t *__restrict__ d_out,
                                               const uint64_t *__restrict__ d_blk_offs,
                                               uint64_t n, uint64_t total_bytes) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < n) {
        d_out[idx] = static_cast<uint32_t>(static_cast<uint64_t>(d_out[idx]) +
                                           d_blk_offs[blockIdx.x]);
    }
    if (idx == 0ULL) {
        d_out[n] = static_cast<uint32_t>(total_bytes);
    }
}

bool ExclusiveScanU32ToOffsets(const uint32_t *d_lens, uint32_t *d_offsets, uint64_t n,
                               uint64_t &out_total_bytes, hipStream_t stream) {
    if (n == 0ULL) {
        out_total_bytes = 0ULL;
        return hipMemsetAsync(d_offsets, 0, sizeof(uint32_t), stream) == hipSuccess;
    }
    const uint64_t b1 = (n + 255ULL) / 256ULL;
    ScopedGpuBuf s1_buf, o1_buf;
    if (!s1_buf.Alloc(b1 * sizeof(uint64_t)) || !o1_buf.Alloc(b1 * sizeof(uint64_t))) {
        return false;
    }
    BridgeBlockScanU32ToU64Kernel<<<static_cast<unsigned>(b1), 256, 0, stream>>>(
        d_lens, d_offsets, s1_buf.As<uint64_t>(), n);

    uint64_t last_s1 = 0ULL;
    uint64_t last_o1 = 0ULL;
    if (b1 == 1ULL) {
        if (hipMemsetAsync(o1_buf.As<uint64_t>(), 0, sizeof(uint64_t), stream) != hipSuccess ||
            hipMemcpyAsync(&last_s1, s1_buf.As<uint64_t>(), sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
        out_total_bytes = last_s1;
    } else if (b1 <= 256ULL) {
        ScopedGpuBuf dummy_sum;
        if (!dummy_sum.Alloc(sizeof(uint64_t))) return false;
        BridgeBlockScanU64Kernel<<<1, 256, 0, stream>>>(
            s1_buf.As<uint64_t>(), o1_buf.As<uint64_t>(), dummy_sum.As<uint64_t>(), b1);
        if (hipMemcpyAsync(&out_total_bytes, dummy_sum.As<uint64_t>(), sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
    } else {
        const uint64_t b2 = (b1 + 255ULL) / 256ULL;
        ScopedGpuBuf s2_buf, o2_buf;
        if (!s2_buf.Alloc(b2 * sizeof(uint64_t)) || !o2_buf.Alloc(b2 * sizeof(uint64_t))) {
            return false;
        }
        BridgeBlockScanU64Kernel<<<static_cast<unsigned>(b2), 256, 0, stream>>>(
            s1_buf.As<uint64_t>(), o1_buf.As<uint64_t>(), s2_buf.As<uint64_t>(), b1);
        if (b2 <= 256ULL) {
            ScopedGpuBuf tot_buf;
            if (!tot_buf.Alloc(sizeof(uint64_t))) return false;
            BridgeBlockScanU64Kernel<<<1, 256, 0, stream>>>(
                s2_buf.As<uint64_t>(), o2_buf.As<uint64_t>(), tot_buf.As<uint64_t>(), b2);
            BridgeAddU64OffsetsKernel<<<static_cast<unsigned>(b2), 256, 0, stream>>>(
                o1_buf.As<uint64_t>(), o2_buf.As<uint64_t>(), b1);
            if (hipMemcpyAsync(&out_total_bytes, tot_buf.As<uint64_t>(), sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }
        } else {
            // Host fallback scan for >16.7M rows (b2 is tiny: <= 65536 elements for 1B rows).
            std::vector<uint64_t> h_s2(b2, 0ULL);
            if (hipMemcpyAsync(h_s2.data(), s2_buf.As<uint64_t>(), b2 * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }
            std::vector<uint64_t> h_o2(b2, 0ULL);
            uint64_t acc = 0ULL;
            for (uint64_t i = 0ULL; i < b2; ++i) {
                h_o2[i] = acc;
                acc += h_s2[i];
            }
            out_total_bytes = acc;
            if (hipMemcpyAsync(o2_buf.As<uint64_t>(), h_o2.data(), b2 * sizeof(uint64_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return false;
            }
            BridgeAddU64OffsetsKernel<<<static_cast<unsigned>(b2), 256, 0, stream>>>(
                o1_buf.As<uint64_t>(), o2_buf.As<uint64_t>(), b1);
        }
    }

    (void)last_o1;
    if (out_total_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false; // Exceeds 32-bit TCR VARCHAR offset range; fail closed.
    }
    BridgeFinalizeU32OffsetsKernel<<<static_cast<unsigned>(b1), 256, 0, stream>>>(
        d_offsets, o1_buf.As<uint64_t>(), n, out_total_bytes);
    return hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess;
}

// ============================================================================
// 4. Exact GPU Temporal Evaluators & I64 MinMax
// ============================================================================

__global__ void EvalToTimestampSecKernel(const double *__restrict__ d_sec,
                                         const uint64_t *__restrict__ d_valid_bits,
                                         uint64_t row_count, int64_t *__restrict__ d_out_us,
                                         uint32_t *__restrict__ d_overflow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < row_count;
         i += stride) {
        if (!RowValidBitDev(d_valid_bits, i)) {
            d_out_us[i] = 0LL;
            continue;
        }
        const double us = d_sec[i] * 1000000.0;
        if (!isfinite(us) || us < -9.223372036854774e18 || us >= 9.223372036854774e18) {
            atomicExch(d_overflow, 1u);
            d_out_us[i] = 0LL;
            continue;
        }
        d_out_us[i] = static_cast<int64_t>(llrint(us));
    }
}

__device__ __forceinline__ bool IsTimestampFiniteDev(int64_t ts) {
    // DuckDB Timestamp::infinity() == INT64_MAX, Timestamp::ninfinity() == -INT64_MAX (INT64_MIN + 1).
    return ts > -INT64_MAX && ts < INT64_MAX;
}

__global__ void EvalExtractHourOffsetKernel(const int64_t *__restrict__ d_ts_us,
                                            const uint64_t *__restrict__ d_valid_bits,
                                            uint64_t row_count, int64_t offset_us,
                                            int64_t *__restrict__ d_out_hour,
                                            uint32_t *__restrict__ d_special) {
    constexpr int64_t kMicrosPerHour = 3600000000LL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < row_count;
         i += stride) {
        if (!RowValidBitDev(d_valid_bits, i)) {
            d_out_hour[i] = 0LL;
            continue;
        }
        const int64_t ts = d_ts_us[i];
        if (!IsTimestampFiniteDev(ts)) {
            atomicExch(d_special, 1u);
            d_out_hour[i] = 0LL;
            continue;
        }
        // Safe overflow guard around extreme int64 boundaries.
        if ((offset_us > 0LL && ts > INT64_MAX - offset_us) ||
            (offset_us < 0LL && ts < INT64_MIN - offset_us)) {
            atomicExch(d_special, 1u);
            d_out_hour[i] = 0LL;
            continue;
        }
        const int64_t adj = ts + offset_us;
        const int64_t q = adj / kMicrosPerHour;
        const int64_t r = adj % kMicrosPerHour;
        const int64_t h = (r < 0LL) ? (q - 1LL) : q;
        int64_t hr = h % 24LL;
        if (hr < 0LL) hr += 24LL;
        d_out_hour[i] = hr;
    }
}

__global__ void EvalI64MinMaxKernel(const int64_t *__restrict__ d_vals,
                                    const uint64_t *__restrict__ d_valid_bits,
                                    uint64_t row_count, int64_t *__restrict__ d_blk_min,
                                    int64_t *__restrict__ d_blk_max,
                                    uint8_t *__restrict__ d_blk_valid) {
    __shared__ int64_t s_min[256];
    __shared__ int64_t s_max[256];
    __shared__ uint8_t s_ok[256];
    const uint32_t tx = threadIdx.x;
    int64_t lmin = INT64_MAX;
    int64_t lmax = INT64_MIN;
    uint8_t lok = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx; i < row_count;
         i += stride) {
        if (!RowValidBitDev(d_valid_bits, i)) continue;
        const int64_t v = d_vals[i];
        if (!lok) {
            lmin = v;
            lmax = v;
            lok = 1u;
        } else {
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
        }
    }
    s_min[tx] = lmin;
    s_max[tx] = lmax;
    s_ok[tx] = lok;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) {
            if (s_ok[tx + off]) {
                if (!s_ok[tx]) {
                    s_min[tx] = s_min[tx + off];
                    s_max[tx] = s_max[tx + off];
                    s_ok[tx] = 1u;
                } else {
                    if (s_min[tx + off] < s_min[tx]) s_min[tx] = s_min[tx + off];
                    if (s_max[tx + off] > s_max[tx]) s_max[tx] = s_max[tx + off];
                }
            }
        }
        __syncthreads();
    }
    if (tx == 0u) {
        d_blk_min[blockIdx.x] = s_min[0];
        d_blk_max[blockIdx.x] = s_max[0];
        d_blk_valid[blockIdx.x] = s_ok[0];
    }
}

} // namespace

// ============================================================================
// Public Internal Bridge Implementations
// ============================================================================

int TcrColStoreEvalVarcharFilterMask(ColKey key, int32_t op, const uint8_t *lit_bytes,
                                     const uint32_t *lit_offs, uint32_t num_lits,
                                     uint8_t *d_mask_inout, int32_t device_id) {
    if (!d_mask_inout) return -1;
    if (device_id >= 0) (void)hipSetDevice(device_id);
    std::shared_ptr<GpuColEntry> entry = Store().Find(key);
    if (!entry) return -2;

    hipStream_t stream = nullptr;
    const uint64_t total_rows = key.row_count;
    if (total_rows == 0ULL) return 0;

    // Upload predicate literals (usually a few dozen bytes).
    ScopedGpuBuf d_lit_bytes, d_lit_offs;
    uint32_t total_lit_bytes = 0u;
    if (num_lits > 0u) {
        if (!lit_offs) return -1;
        total_lit_bytes = lit_offs[num_lits];
        if (!d_lit_offs.Alloc(static_cast<size_t>(num_lits + 1u) * sizeof(uint32_t))) return -1;
        if (hipMemcpyAsync(d_lit_offs.ptr, lit_offs,
                           static_cast<size_t>(num_lits + 1u) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        if (!d_lit_bytes.Alloc(std::max<size_t>(total_lit_bytes, 16u))) return -1;
        if (total_lit_bytes > 0u) {
            if (!lit_bytes) return -1;
            if (hipMemcpyAsync(d_lit_bytes.ptr, lit_bytes, total_lit_bytes, hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }
        }
    }

    // Fast path: COL_VARCHAR_NATIVE_COMP with all LOCAL_DICT segments (O(dict_entries) string cmp).
    if (entry->layout == COL_VARCHAR_NATIVE_COMP && entry->vnative && entry->vnative->num_segs > 0u) {
        const GpuVarcharNativeCompCol &vn = *entry->vnative;
        bool all_local_dict = true;
        uint64_t total_entries = 0ULL;
        std::vector<uint64_t> h_entry_offs(vn.num_segs, 0ULL);
        std::vector<DictSegTile> h_tiles;
        h_tiles.reserve(vn.num_segs * 32u);
        for (uint32_t s = 0u; s < vn.num_segs; ++s) {
            const VarcharNativeSegDesc &seg = vn.h_segs[s];
            if (seg.encoding != TQEX_VNATIVE_SEG_LOCAL_DICT) {
                all_local_dict = false;
                break;
            }
            h_entry_offs[s] = total_entries;
            total_entries += static_cast<uint64_t>(seg.num_entries);
            for (uint32_t off = 0u; off < seg.row_count; off += 4096u) {
                const uint32_t cnt = std::min<uint32_t>(4096u, seg.row_count - off);
                h_tiles.push_back({s, off, cnt, 0u});
            }
        }
        if (all_local_dict && total_entries > 0ULL && !h_tiles.empty()) {
            ScopedGpuBuf d_entry_offs, d_entry_match, d_tiles;
            if (!d_entry_offs.Alloc(static_cast<size_t>(vn.num_segs) * sizeof(uint64_t)) ||
                !d_entry_match.Alloc(static_cast<size_t>(total_entries)) ||
                !d_tiles.Alloc(h_tiles.size() * sizeof(DictSegTile))) {
                return -1;
            }
            if (hipMemcpyAsync(d_entry_offs.ptr, h_entry_offs.data(),
                               static_cast<size_t>(vn.num_segs) * sizeof(uint64_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(d_tiles.ptr, h_tiles.data(), h_tiles.size() * sizeof(DictSegTile),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const VNativeColView view = MakeVNativeColView(vn);
            EvalLocalDictEntriesKernel<<<vn.num_segs, 256, 0, stream>>>(
                view, d_entry_offs.As<uint64_t>(), vn.num_segs, op,
                d_lit_bytes.As<uint8_t>(), d_lit_offs.As<uint32_t>(), num_lits,
                d_entry_match.As<uint8_t>());
            ApplyLocalDictFilterMaskKernel<<<static_cast<unsigned>(h_tiles.size()), 256, 0, stream>>>(
                view, d_entry_offs.As<uint64_t>(), d_entry_match.As<uint8_t>(),
                d_tiles.As<DictSegTile>(), static_cast<uint32_t>(h_tiles.size()), op, d_mask_inout);
            if (hipGetLastError() != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            return 0;
        }
    }

    // Generic FlexStrColDev path (covers FSST, UNCOMPRESSED_INBLOCK, FALLBACK_FLAT, COL_VARCHAR_DICT).
    const FlexStrColDev flex = MakeFlexStrColDev(entry.get());
    if (flex.kind == 0) return -2;
    const unsigned grid = static_cast<unsigned>(
        std::min<uint64_t>(4096ULL, (total_rows + 255ULL) / 256ULL));
    EvalFlexVarcharFilterMaskKernel<<<grid, 256, 0, stream>>>(
        flex, total_rows, op, d_lit_bytes.As<uint8_t>(), d_lit_offs.As<uint32_t>(), num_lits,
        d_mask_inout);
    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    return 0;
}

int TcrColStoreEvalFixedFilterMask(ColKey key, int32_t op, const int64_t *vals,
                                   const double *dvals, uint32_t num_vals, uint8_t is_float,
                                   uint8_t *d_mask_inout, int32_t device_id) {
    if (!d_mask_inout) return -1;
    if (device_id >= 0) (void)hipSetDevice(device_id);
    std::shared_ptr<GpuColEntry> entry = Store().Find(key);
    if (!entry) return -2;

    hipStream_t stream = nullptr;
    std::shared_ptr<GpuFixedCol> flat = ResolveFixedColView(key, entry, stream);
    if (!flat || !flat->d_data) return -2;
    if (flat->rows == 0ULL) return 0;

    const uint8_t is_signed =
        (entry->layout == COL_FIXED_COMP && entry->fixed_comp)
            ? (entry->fixed_comp->is_signed ? 1u : 0u)
            : 1u;

    ScopedGpuBuf d_vals, d_dvals;
    if (num_vals > 0u) {
        if (is_float) {
            if (!dvals || !d_dvals.Alloc(static_cast<size_t>(num_vals) * sizeof(double))) return -1;
            if (hipMemcpyAsync(d_dvals.ptr, dvals, static_cast<size_t>(num_vals) * sizeof(double),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
        } else {
            if (!vals || !d_vals.Alloc(static_cast<size_t>(num_vals) * sizeof(int64_t))) return -1;
            if (hipMemcpyAsync(d_vals.ptr, vals, static_cast<size_t>(num_vals) * sizeof(int64_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
        }
    }

    const unsigned grid = static_cast<unsigned>(
        std::min<uint64_t>(4096ULL, (flat->rows + 255ULL) / 256ULL));
    EvalFixedFilterMaskKernel<<<grid, 256, 0, stream>>>(
        flat->d_data, flat->has_null ? flat->d_valid : nullptr, flat->rows, flat->width, is_signed,
        is_float, op, d_vals.As<int64_t>(), d_dvals.As<double>(), num_vals, d_mask_inout);
    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    return 0;
}

int TcrColStoreMaterializeFixed(ColKey key, const uint32_t *d_row_ids, uint64_t out_rows,
                                uint8_t dst_width_bytes, uint8_t dst_is_signed,
                                uint8_t dst_is_float, void *d_out_vals,
                                uint64_t *d_out_valid_bits, uint8_t *out_has_nulls,
                                int32_t device_id) {
    (void)dst_is_signed;
    if (device_id >= 0) (void)hipSetDevice(device_id);
    if (out_has_nulls) *out_has_nulls = 0u;
    if (out_rows == 0ULL) return 0;
    if (!d_out_vals || !d_out_valid_bits) return -1;

    std::shared_ptr<GpuColEntry> entry = Store().Find(key);
    if (!entry) return -2;

    hipStream_t stream = nullptr;
    std::shared_ptr<GpuFixedCol> flat = ResolveFixedColView(key, entry, stream);
    if (!flat || !flat->d_data) return -2;

    const uint8_t src_is_signed =
        (entry->layout == COL_FIXED_COMP && entry->fixed_comp)
            ? (entry->fixed_comp->is_signed ? 1u : 0u)
            : 1u;

    if (!d_row_ids && flat->width == dst_width_bytes && out_rows == flat->rows) {
        if (hipMemcpyAsync(d_out_vals, flat->d_data,
                           static_cast<size_t>(out_rows) * static_cast<size_t>(dst_width_bytes),
                           hipMemcpyDeviceToDevice, stream) != hipSuccess) {
            return -1;
        }
    } else {
        const unsigned grid = static_cast<unsigned>(
            std::min<uint64_t>(4096ULL, (out_rows + 255ULL) / 256ULL));
        MaterializeFixedValsKernel<<<grid, 256, 0, stream>>>(
            flat->d_data, d_row_ids, out_rows, flat->width, src_is_signed, dst_width_bytes,
            dst_is_float, d_out_vals);
    }

    const uint64_t num_words = (out_rows + 63ULL) >> 6u;
    if (!flat->has_null || !flat->d_valid) {
        if (hipMemsetAsync(d_out_valid_bits, 0xFF, static_cast<size_t>(num_words) * 8u, stream) !=
            hipSuccess) {
            return -1;
        }
        if (out_has_nulls) *out_has_nulls = 0u;
    } else {
        ScopedGpuBuf d_any_null;
        if (!d_any_null.Alloc(sizeof(uint32_t))) return -1;
        if (hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
        const unsigned wgrid = static_cast<unsigned>(
            std::min<uint64_t>(4096ULL, (num_words + 255ULL) / 256ULL));
        PackByteValidToBitmaskKernel<<<wgrid, 256, 0, stream>>>(
            flat->d_valid, d_row_ids, out_rows, d_out_valid_bits, d_any_null.As<uint32_t>());
        uint32_t h_any = 0u;
        if (hipMemcpyAsync(&h_any, d_any_null.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (out_has_nulls) *out_has_nulls = (h_any != 0u) ? 1u : 0u;
        return 0;
    }

    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    return 0;
}

int TcrColStoreMeasureVarchar(ColKey key, const uint32_t *d_row_ids, uint64_t out_rows,
                              uint32_t *d_out_lengths, uint32_t *d_out_offsets,
                              uint64_t *d_out_valid_bits, uint64_t *out_total_bytes,
                              uint8_t *out_has_nulls, int32_t device_id) {
    if (device_id >= 0) (void)hipSetDevice(device_id);
    if (out_total_bytes) *out_total_bytes = 0ULL;
    if (out_has_nulls) *out_has_nulls = 0u;
    if (out_rows == 0ULL) {
        if (d_out_offsets) {
            (void)hipMemsetAsync(d_out_offsets, 0, sizeof(uint32_t), nullptr);
            (void)hipStreamSynchronize(nullptr);
        }
        return 0;
    }
    if (!d_out_lengths || !d_out_offsets || !d_out_valid_bits || !out_total_bytes) return -1;

    std::shared_ptr<GpuColEntry> entry = Store().Find(key);
    if (!entry) return -2;
    const FlexStrColDev flex = MakeFlexStrColDev(entry.get());
    if (flex.kind == 0) return -2;

    hipStream_t stream = nullptr;
    const bool col_may_have_null =
        (entry->layout == COL_VARCHAR_NATIVE_COMP && entry->vnative)
            ? entry->vnative->has_null
            : ((entry->layout == COL_VARCHAR_DICT && entry->vdict) ? (entry->vdict->null_rows > 0ULL)
                                                                   : true);

    ScopedGpuBuf d_vbytes;
    if (col_may_have_null && !d_vbytes.Alloc(static_cast<size_t>(out_rows))) return -1;

    const uint32_t uniform_stride = ComputeUniformVNativeRgStride(entry.get());
    const unsigned grid = static_cast<unsigned>(
        std::min<uint64_t>(4096ULL, (out_rows + 255ULL) / 256ULL));
    MeasureFlexVarcharKernel<<<grid, 256, 0, stream>>>(
        flex, d_row_ids, out_rows, uniform_stride, d_out_lengths,
        col_may_have_null ? d_vbytes.As<uint8_t>() : nullptr);

    const uint64_t num_words = (out_rows + 63ULL) >> 6u;
    if (!col_may_have_null) {
        if (hipMemsetAsync(d_out_valid_bits, 0xFF, static_cast<size_t>(num_words) * 8u, stream) !=
            hipSuccess) {
            return -1;
        }
        if (out_has_nulls) *out_has_nulls = 0u;
    } else {
        ScopedGpuBuf d_any_null;
        if (!d_any_null.Alloc(sizeof(uint32_t))) return -1;
        if (hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
        const unsigned wgrid = static_cast<unsigned>(
            std::min<uint64_t>(4096ULL, (num_words + 255ULL) / 256ULL));
        PackByteValidToBitmaskKernel<<<wgrid, 256, 0, stream>>>(
            d_vbytes.As<uint8_t>(), nullptr, out_rows, d_out_valid_bits,
            d_any_null.As<uint32_t>());
        uint32_t h_any = 0u;
        if (hipMemcpyAsync(&h_any, d_any_null.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (out_has_nulls) *out_has_nulls = (h_any != 0u) ? 1u : 0u;
    }

    uint64_t total_bytes = 0ULL;
    if (!ExclusiveScanU32ToOffsets(d_out_lengths, d_out_offsets, out_rows, total_bytes, stream)) {
        return -2;
    }
    *out_total_bytes = total_bytes;
    return 0;
}

int TcrColStoreGatherVarchar(ColKey key, const uint32_t *d_row_ids, uint64_t out_rows,
                             const uint32_t *d_out_offsets, const uint32_t *d_out_lengths,
                             uint8_t *d_out_bytes, int32_t device_id) {
    if (device_id >= 0) (void)hipSetDevice(device_id);
    if (out_rows == 0ULL) return 0;
    if (!d_out_offsets || !d_out_lengths || !d_out_bytes) return -1;

    std::shared_ptr<GpuColEntry> entry = Store().Find(key);
    if (!entry) return -2;
    const FlexStrColDev flex = MakeFlexStrColDev(entry.get());
    if (flex.kind == 0) return -2;

    hipStream_t stream = nullptr;
    const uint32_t uniform_stride = ComputeUniformVNativeRgStride(entry.get());
    const unsigned grid = static_cast<unsigned>(
        std::min<uint64_t>(4096ULL, (out_rows + 255ULL) / 256ULL));
    GatherFlexVarcharKernel<<<grid, 256, 0, stream>>>(flex, d_row_ids, out_rows, uniform_stride,
                                                      d_out_offsets, d_out_lengths, d_out_bytes);
    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    return 0;
}

int TcrColStoreLocalDictGroupedCount(ColKey key, tqex_tcr_fused::StringCountEmitFn emit,
                                     void *user_ctx) {
    if (!emit) return -1;
    std::shared_ptr<GpuColEntry> entry = Store().Find(key);
    if (!entry || entry->layout != COL_VARCHAR_NATIVE_COMP || !entry->vnative) {
        return 1;
    }
    const GpuVarcharNativeCompCol &vn = *entry->vnative;
    if (vn.num_segs == 0u || !vn.d_local_weights || !vn.d_idx || !vn.d_bytes) {
        return 1;
    }
    if (vn.total_local_entries > (1ULL << 20u) || vn.bytes_len > (64ULL << 20)) {
        return 1; // High-cardinality dict: let general GPU hash aggregation handle it.
    }
    for (uint32_t s = 0u; s < vn.num_segs; ++s) {
        const auto &seg = vn.h_segs[s];
        if (seg.encoding != TQEX_VNATIVE_SEG_LOCAL_DICT) return 1;
        if (seg.valid_kind == TQEX_VALID_BITMASK) return 1;
    }

    hipStream_t stream = nullptr;
    std::vector<uint32_t> h_weights(vn.total_local_entries, 0u);
    std::vector<uint32_t> h_idx(vn.idx_count, 0u);
    std::vector<uint8_t> h_bytes(vn.bytes_len, 0u);

    if (vn.total_local_entries > 0ULL &&
        hipMemcpyAsync(h_weights.data(), vn.d_local_weights,
                       vn.total_local_entries * sizeof(uint32_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess) {
        return -1;
    }
    if (vn.idx_count > 0u &&
        hipMemcpyAsync(h_idx.data(), vn.d_idx, vn.idx_count * sizeof(uint32_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess) {
        return -1;
    }
    if (vn.bytes_len > 0u &&
        hipMemcpyAsync(h_bytes.data(), vn.d_bytes, vn.bytes_len, hipMemcpyDeviceToHost,
                       stream) != hipSuccess) {
        return -1;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return -1;

    std::unordered_map<std::string, uint64_t> counts;
    counts.reserve(256u);
    uint64_t null_cnt = 0ULL;
    uint64_t empty_cnt = 0ULL;
    uint64_t total_seen = 0ULL;

    for (uint32_t s = 0u; s < vn.num_segs; ++s) {
        const auto &seg = vn.h_segs[s];
        if (seg.valid_kind == TQEX_VALID_ALL_NULL) {
            null_cnt += static_cast<uint64_t>(seg.row_count);
            total_seen += static_cast<uint64_t>(seg.row_count);
            continue;
        }
        uint64_t seg_sum = 0ULL;
        for (uint32_t c = 0u; c < seg.num_entries; ++c) {
            const uint32_t w = h_weights[seg.weights_off + c];
            if (w == 0u) continue;
            seg_sum += static_cast<uint64_t>(w);
            if (c == 0u) {
                null_cnt += static_cast<uint64_t>(w);
            } else if (c == seg.empty_code) {
                empty_cnt += static_cast<uint64_t>(w);
            } else {
                const uint32_t end_off = h_idx[seg.idx_off + c];
                const uint32_t prev_off = h_idx[seg.idx_off + c - 1u];
                const uint32_t len = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
                if (len == 0u) {
                    empty_cnt += static_cast<uint64_t>(w);
                } else if (end_off <= seg.bytes_len) {
                    const char *p = reinterpret_cast<const char *>(
                        h_bytes.data() + seg.bytes_off + (seg.bytes_len - end_off));
                    counts[std::string(p, len)] += static_cast<uint64_t>(w);
                } else {
                    return 1; // Out-of-bounds guard: fail closed to full GPU scan.
                }
            }
        }
        if (seg_sum != static_cast<uint64_t>(seg.row_count)) {
            return 1; // Invariant guard: if weights don't cover every row, fail closed.
        }
        total_seen += seg_sum;
    }
    if (total_seen != vn.total_rows) {
        return 1;
    }

    for (const auto &kv : counts) {
        if (emit(user_ctx, reinterpret_cast<const uint8_t *>(kv.first.data()),
                 static_cast<uint32_t>(kv.first.size()), 0, kv.second) != 0) {
            return -1;
        }
    }
    if (empty_cnt > 0ULL) {
        if (emit(user_ctx, nullptr, 0u, 0, empty_cnt) != 0) return -1;
    }
    if (null_cnt > 0ULL) {
        if (emit(user_ctx, nullptr, 0u, 1, null_cnt) != 0) return -1;
    }
    return 0;
}

int TcrColStoreEvalToTimestampSec(const double *d_sec, const uint64_t *d_valid_bits,
                                  uint64_t row_count, int64_t *d_out_us, int32_t device_id) {
    if (device_id >= 0) (void)hipSetDevice(device_id);
    if (row_count == 0ULL) return 0;
    if (!d_sec || !d_out_us) return -1;
    hipStream_t stream = nullptr;
    ScopedGpuBuf d_overflow;
    if (!d_overflow.Alloc(sizeof(uint32_t))) return -1;
    if (hipMemsetAsync(d_overflow.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
    const unsigned grid = static_cast<unsigned>(
        std::min<uint64_t>(4096ULL, (row_count + 255ULL) / 256ULL));
    EvalToTimestampSecKernel<<<grid, 256, 0, stream>>>(d_sec, d_valid_bits, row_count, d_out_us,
                                                       d_overflow.As<uint32_t>());
    uint32_t h_ovf = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&h_ovf, d_overflow.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    return (h_ovf != 0u) ? 1 : 0;
}

int TcrColStoreEvalExtractHourOffset(const int64_t *d_ts_us, const uint64_t *d_valid_bits,
                                     uint64_t row_count, int64_t offset_us, int64_t *d_out_hour,
                                     int32_t device_id) {
    if (device_id >= 0) (void)hipSetDevice(device_id);
    if (row_count == 0ULL) return 0;
    if (!d_ts_us || !d_out_hour) return -1;
    hipStream_t stream = nullptr;
    ScopedGpuBuf d_special;
    if (!d_special.Alloc(sizeof(uint32_t))) return -1;
    if (hipMemsetAsync(d_special.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
    const unsigned grid = static_cast<unsigned>(
        std::min<uint64_t>(4096ULL, (row_count + 255ULL) / 256ULL));
    EvalExtractHourOffsetKernel<<<grid, 256, 0, stream>>>(
        d_ts_us, d_valid_bits, row_count, offset_us, d_out_hour, d_special.As<uint32_t>());
    uint32_t h_spec = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&h_spec, d_special.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    return (h_spec != 0u) ? 1 : 0;
}

int TcrColStoreEvalI64MinMax(const int64_t *d_vals, const uint64_t *d_valid_bits,
                             uint64_t row_count, int64_t *out_min, int64_t *out_max,
                             uint8_t *out_has_valid, int32_t device_id) {
    if (device_id >= 0) (void)hipSetDevice(device_id);
    if (out_has_valid) *out_has_valid = 0u;
    if (row_count == 0ULL) return 0;
    if (!d_vals || !out_min || !out_max || !out_has_valid) return -1;
    hipStream_t stream = nullptr;
    const unsigned grid = static_cast<unsigned>(
        std::min<uint64_t>(512ULL, (row_count + 255ULL) / 256ULL));
    ScopedGpuBuf d_bmin, d_bmax, d_bok;
    if (!d_bmin.Alloc(grid * sizeof(int64_t)) || !d_bmax.Alloc(grid * sizeof(int64_t)) ||
        !d_bok.Alloc(grid)) {
        return -1;
    }
    EvalI64MinMaxKernel<<<grid, 256, 0, stream>>>(d_vals, d_valid_bits, row_count,
                                                  d_bmin.As<int64_t>(), d_bmax.As<int64_t>(),
                                                  d_bok.As<uint8_t>());
    std::vector<int64_t> h_min(grid), h_max(grid);
    std::vector<uint8_t> h_ok(grid);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_min.data(), d_bmin.ptr, grid * sizeof(int64_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipMemcpyAsync(h_max.data(), d_bmax.ptr, grid * sizeof(int64_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipMemcpyAsync(h_ok.data(), d_bok.ptr, grid, hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    int64_t gmin = INT64_MAX;
    int64_t gmax = INT64_MIN;
    uint8_t gok = 0u;
    for (unsigned i = 0u; i < grid; ++i) {
        if (!h_ok[i]) continue;
        if (!gok) {
            gmin = h_min[i];
            gmax = h_max[i];
            gok = 1u;
        } else {
            if (h_min[i] < gmin) gmin = h_min[i];
            if (h_max[i] > gmax) gmax = h_max[i];
        }
    }
    *out_min = gmin;
    *out_max = gmax;
    *out_has_valid = gok;
    return 0;
}

__device__ __forceinline__ int64_t DateDiffTruncateDownDev(int64_t val, int64_t units) {
    // Exact mirror of DuckDB DateDiff::Truncate: floor-truncate down to `units` boundaries.
    const int64_t is_neg = (val < 0LL) ? 1LL : 0LL;
    return (val + is_neg) / units - is_neg;
}

__global__ void EvalDateDiffUnitsKernel(const int64_t *__restrict__ d_start_us,
                                        const uint64_t *__restrict__ d_start_valid,
                                        const int64_t *__restrict__ d_end_us,
                                        const uint64_t *__restrict__ d_end_valid,
                                        uint64_t row_count, int64_t unit_us, int64_t offset_us,
                                        int64_t *__restrict__ d_out_diff,
                                        uint64_t *__restrict__ d_out_valid_bits,
                                        uint32_t *__restrict__ d_any_null,
                                        uint32_t *__restrict__ d_overflow) {
    const uint64_t num_words = (row_count + 63ULL) >> 6u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < num_words;
         w += stride) {
        const uint64_t base = w << 6u;
        const uint32_t lim =
            (base + 64ULL <= row_count) ? 64u : static_cast<uint32_t>(row_count - base);
        uint64_t mask = 0ULL;
        bool had_null = false;
        for (uint32_t b = 0u; b < lim; ++b) {
            const uint64_t idx = base + static_cast<uint64_t>(b);
            if (!RowValidBitDev(d_start_valid, idx) || !RowValidBitDev(d_end_valid, idx)) {
                d_out_diff[idx] = 0LL;
                had_null = true;
                continue;
            }
            const int64_t s = d_start_us[idx];
            const int64_t e = d_end_us[idx];
            if (!IsTimestampFiniteDev(s) || !IsTimestampFiniteDev(e)) {
                // DuckDB DateDiff returns NULL for non-finite timestamps (+/-infinity).
                d_out_diff[idx] = 0LL;
                had_null = true;
                continue;
            }
            if (offset_us != 0LL) {
                if ((offset_us > 0LL && (s > INT64_MAX - offset_us || e > INT64_MAX - offset_us)) ||
                    (offset_us < 0LL && (s < INT64_MIN - offset_us || e < INT64_MIN - offset_us))) {
                    atomicExch(d_overflow, 1u);
                    d_out_diff[idx] = 0LL;
                    continue;
                }
            }
            const int64_t ts_s = s + offset_us;
            const int64_t ts_e = e + offset_us;
            int64_t d = 0LL;
            if (unit_us == 1LL) {
                const __int128 wide_d =
                    static_cast<__int128>(ts_e) - static_cast<__int128>(ts_s);
                if (wide_d < static_cast<__int128>(INT64_MIN) ||
                    wide_d > static_cast<__int128>(INT64_MAX)) {
                    atomicExch(d_overflow, 1u);
                    d_out_diff[idx] = 0LL;
                    continue;
                }
                d = static_cast<int64_t>(wide_d);
            } else {
                d = DateDiffTruncateDownDev(ts_e, unit_us) -
                    DateDiffTruncateDownDev(ts_s, unit_us);
            }
            d_out_diff[idx] = d;
            mask |= (1ULL << b);
        }
        d_out_valid_bits[w] = mask;
        if (had_null) atomicExch(d_any_null, 1u);
    }
}

int TcrColStoreEvalDateDiffUnits(const int64_t *d_start_us, const uint64_t *d_start_valid,
                                 const int64_t *d_end_us, const uint64_t *d_end_valid,
                                 uint64_t row_count, int64_t unit_us, int64_t offset_us,
                                 int64_t *d_out_diff, uint64_t *d_out_valid_bits,
                                 uint8_t *out_has_nulls, int32_t device_id) {
    if (device_id >= 0) (void)hipSetDevice(device_id);
    if (out_has_nulls) *out_has_nulls = 0u;
    if (row_count == 0ULL) return 0;
    if (!d_start_us || !d_end_us || !d_out_diff || !d_out_valid_bits || unit_us <= 0LL) return -1;
    hipStream_t stream = nullptr;
    ScopedGpuBuf d_flags;
    if (!d_flags.Alloc(sizeof(uint32_t) * 2u)) return -1;
    if (hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream) != hipSuccess) return -1;
    const uint64_t num_words = (row_count + 63ULL) >> 6u;
    const unsigned grid = static_cast<unsigned>(
        std::min<uint64_t>(4096ULL, (num_words + 255ULL) / 256ULL));
    EvalDateDiffUnitsKernel<<<grid, 256, 0, stream>>>(
        d_start_us, d_start_valid, d_end_us, d_end_valid, row_count, unit_us, offset_us, d_out_diff,
        d_out_valid_bits, d_flags.As<uint32_t>(), d_flags.As<uint32_t>() + 1u);
    uint32_t h_f[2] = {0u, 0u};
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_f, d_flags.ptr, sizeof(h_f), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (h_f[1] != 0u) return 1; // Overflow -> fail closed.
    if (out_has_nulls) *out_has_nulls = (h_f[0] != 0u) ? 1u : 0u;
    return 0;
}

} // namespace tqex_gpu_store_internal
