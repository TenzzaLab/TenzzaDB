// SPDX-License-Identifier: Apache-2.0
// Sparse per-RowGroup VRAM slice lookup, upload & mixed compressed GPU operators:
//   - StoreHasSparseRg
//   - StoreUploadSparseRgVarchar
//   - ResSparseSelectiveGrouped
//   - ResSparseContainsGrouped
//   - ResSparseFilteredTopN
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero spin-waits, zero LibTorch).
#include "tqex_gpu_column_store_internal.hpp"

#include <string>
#include <unordered_set>

namespace tqex_gpu_store_internal {

namespace {

constexpr uint32_t kSparseMaxProbe = 512u;

// ============================================================================
// 0. Common Sparse-or-Full Column View Descriptors & Host Helpers
// ============================================================================
struct SparseFixedDev {
    const void *d_data = nullptr;
    const uint8_t *d_valid = nullptr;
    uint8_t width = 8u;
    uint8_t _pad[7]{};
};

struct SparsePredDev {
    const void *d_data = nullptr;
    const uint8_t *d_valid = nullptr;
    uint8_t width = 8u;
    uint8_t _pad[3]{};
    int32_t op = RP_EQ;
    int32_t in_count = 1;
    int32_t _pad2 = 0;
    int64_t vals[8]{};
};

struct SparseStrDev {
    FlexStrColDev col{};
    uint64_t row_base = 0ULL; // 0 for RG-local sparse slice, rg_start for full-column fallback
};

__device__ __forceinline__ VarcharNativeRowSpan ReadSparseStrDev(
    const SparseStrDev &s, uint32_t local_row,
    const uint64_t *&sym_out, const uint8_t *&slen_out) {
    return ReadFlexStrRowDev(s.col, s.row_base + static_cast<uint64_t>(local_row), sym_out,
                             slen_out);
}

struct SparseFilterPack {
    uint32_t num_preds = 0u;
    SparsePredDev preds[8]{};
    SparseStrDev ne_col{};
    SparseStrDev like1_col{};
    const uint64_t *like1_mask = nullptr;
    int32_t like1_len = 0;
    int32_t like1_neg = 0;
    SparseStrDev like2_col{};
    const uint64_t *like2_mask = nullptr;
    int32_t like2_len = 0;
    int32_t like2_neg = 0;
};

__device__ __forceinline__ bool EvalSparseFilterDev(const SparseFilterPack &f, uint32_t lr,
                                                    const uint64_t *sm_m1, const uint64_t *sm_m2) {
    for (uint32_t p = 0u; p < f.num_preds; ++p) {
        const SparsePredDev &pr = f.preds[p];
        if (pr.d_valid && !pr.d_valid[lr]) return false;
        const int64_t v = ReadFixedValDev(pr.d_data, pr.width, static_cast<uint64_t>(lr));
        if (!EvalPredValDev(v, pr.op, pr.in_count, pr.vals)) return false;
    }
    if (f.ne_col.col.kind != 0) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadSparseStrDev(f.ne_col, lr, sym, slen);
        if (sp.is_null || sp.len == 0u) return false;
    }
    if (f.like1_col.col.kind != 0) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadSparseStrDev(f.like1_col, lr, sym, slen);
        if (!VNativeSpanContainsDev(sp, sym, slen, sm_m1, f.like1_len, f.like1_neg)) return false;
    }
    if (f.like2_col.col.kind != 0) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadSparseStrDev(f.like2_col, lr, sym, slen);
        if (!VNativeSpanContainsDev(sp, sym, slen, sm_m2, f.like2_len, f.like2_neg)) return false;
    }
    return true;
}

__global__ void SparseFilterCompactKernel(uint32_t rg_count, SparseFilterPack filt,
                                          uint32_t *__restrict__ out_rids,
                                          uint32_t *__restrict__ out_cnt) {
    __shared__ uint64_t sm1[256];
    __shared__ uint64_t sm2[256];
    __shared__ uint32_t s_rids[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_base;

    if (filt.like1_col.col.kind != 0 && filt.like1_mask) sm1[threadIdx.x] = filt.like1_mask[threadIdx.x];
    if (filt.like2_col.col.kind != 0 && filt.like2_mask) sm2[threadIdx.x] = filt.like2_mask[threadIdx.x];
    __syncthreads();

    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t base = blockIdx.x * 256u; base < rg_count; base += stride) {
        if (threadIdx.x == 0u) s_cnt = 0u;
        __syncthreads();
        const uint32_t lr = base + threadIdx.x;
        if (lr < rg_count && EvalSparseFilterDev(filt, lr, sm1, sm2)) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            s_rids[pos] = lr;
        }
        __syncthreads();
        const uint32_t n = s_cnt;
        if (n > 0u) {
            if (threadIdx.x == 0u) s_base = atomicAdd(out_cnt, n);
            __syncthreads();
            if (threadIdx.x < n) out_rids[s_base + threadIdx.x] = s_rids[threadIdx.x];
        }
        __syncthreads();
    }
}

__global__ void SparseStrMeasureKernel(SparseStrDev s, const uint32_t *__restrict__ lrs, uint32_t n,
                                       uint32_t *__restrict__ out_lens,
                                       uint8_t *__restrict__ out_nulls) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadSparseStrDev(s, lrs[i], sym, slen);
    out_nulls[i] = sp.is_null;
    out_lens[i] = VNativeRowDecodedLenDev(sp, slen);
}

__global__ void SparseStrCopyKernel(SparseStrDev s, const uint32_t *__restrict__ lrs,
                                    const uint32_t *__restrict__ offs, uint32_t n,
                                    uint8_t *__restrict__ out_bytes) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadSparseStrDev(s, lrs[i], sym, slen);
    if (!sp.is_null && sp.len > 0u) {
        (void)VNativeRowCopyBytesDev(sp, sym, slen, out_bytes, offs[i]);
    }
}

struct ScopedTempGpuBuf {
    void *ptr = nullptr;
    size_t cap = 0u;
    bool Ensure(size_t bytes) {
        if (bytes <= cap) return true;
        if (ptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
            cap = 0u;
        }
        if (hipMalloc(&ptr, bytes) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        cap = bytes;
        return true;
    }
    ~ScopedTempGpuBuf() {
        if (ptr) (void)hipFree(ptr);
    }
};

static bool FetchSparseStrings(const SparseStrDev &s, const std::vector<uint32_t> &lrs,
                               hipStream_t stream, ScopedTempGpuBuf &meta_buf,
                               ScopedTempGpuBuf &pay_buf,
                               std::vector<std::vector<uint8_t>> &out_strs,
                               std::vector<uint8_t> &out_nulls) {
    const uint32_t n = static_cast<uint32_t>(lrs.size());
    out_strs.assign(n, {});
    out_nulls.assign(n, 0u);
    if (n == 0u) return true;

    const size_t meta_sz = Align256(size_t(n) * sizeof(uint32_t)) * 3u + Align256(size_t(n));
    if (!meta_buf.Ensure(meta_sz)) return false;
    BumpAlloc ba(static_cast<uint8_t *>(meta_buf.ptr), meta_sz);
    uint32_t *d_lrs = ba.Alloc<uint32_t>(n);
    uint32_t *d_lens = ba.Alloc<uint32_t>(n);
    uint32_t *d_offs = ba.Alloc<uint32_t>(n);
    uint8_t *d_nulls = ba.Alloc<uint8_t>(n);
    if (!d_lrs || !d_lens || !d_offs || !d_nulls) return false;

    if (hipMemcpyAsync(d_lrs, lrs.data(), size_t(n) * sizeof(uint32_t), hipMemcpyHostToDevice,
                       stream) != hipSuccess) {
        return false;
    }
    const unsigned blks = (n + 255u) / 256u;
    SparseStrMeasureKernel<<<blks, 256, 0, stream>>>(s, d_lrs, n, d_lens, d_nulls);
    std::vector<uint32_t> h_lens(n, 0u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_lens.data(), d_lens, size_t(n) * sizeof(uint32_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipMemcpyAsync(out_nulls.data(), d_nulls, size_t(n), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }
    std::vector<uint32_t> h_offs(n, 0u);
    uint64_t tot = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        h_offs[i] = static_cast<uint32_t>(tot);
        if (!out_nulls[i]) tot += static_cast<uint64_t>(h_lens[i]);
    }
    if (tot > (1ULL << 30)) return false;
    if (tot == 0ULL) return true;

    if (!pay_buf.Ensure(static_cast<size_t>(tot))) return false;
    if (hipMemcpyAsync(d_offs, h_offs.data(), size_t(n) * sizeof(uint32_t), hipMemcpyHostToDevice,
                       stream) != hipSuccess) {
        return false;
    }
    SparseStrCopyKernel<<<blks, 256, 0, stream>>>(
        s, d_lrs, d_offs, n, static_cast<uint8_t *>(pay_buf.ptr));
    std::vector<uint8_t> h_flat(static_cast<size_t>(tot));
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_flat.data(), pay_buf.ptr, static_cast<size_t>(tot), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        if (!out_nulls[i] && h_lens[i] > 0u) {
            out_strs[i].assign(h_flat.begin() + h_offs[i], h_flat.begin() + h_offs[i] + h_lens[i]);
        }
    }
    return true;
}

// Resolves a fixed column for RG `rg_idx` from sparse_rgs OR full-column store,
// unpacking into a per-RG flat buffer allocated in `ba` when compressed.
struct RgFixedResolver {
    std::vector<std::shared_ptr<GpuSparseRgSlice>> pinned_slices;
    std::vector<std::shared_ptr<GpuColEntry>> pinned_entries;

    bool ResolveRgBounds(uint64_t th, uint64_t rc, uint32_t rg_idx,
                         const std::vector<uint32_t> &col_ids,
                         uint64_t &rg_start_out, uint32_t &rg_count_out) {
        for (uint32_t cid : col_ids) {
            if (cid == kNoCol) continue;
            auto sl = Store().FindSparseRg({th, rc, cid, rg_idx});
            if (sl && sl->rg_count > 0u) {
                rg_start_out = sl->rg_start;
                rg_count_out = sl->rg_count;
                pinned_slices.push_back(std::move(sl));
                return true;
            }
        }
        return false;
    }

    bool BindFixed(uint64_t th, uint64_t rc, uint32_t col_idx, uint32_t rg_idx,
                   uint64_t rg_start, uint32_t rg_count, BumpAlloc &ba, hipStream_t stream,
                   SparseFixedDev &out) {
        auto sl = Store().FindSparseRg({th, rc, col_idx, rg_idx});
        if (sl && sl->layout == COL_FIXED_COMP && sl->fixed_comp && sl->rg_count == rg_count) {
            const auto &fc = *sl->fixed_comp;
            const uint8_t dst_w = FixedCompAutoNarrowWidth(fc);
            void *d_data = ba.Alloc<uint8_t>(size_t(rg_count) * dst_w);
            uint8_t *d_valid = fc.has_null ? ba.Alloc<uint8_t>(rg_count) : nullptr;
            if (!d_data || (fc.has_null && !d_valid)) return false;
            if (UnpackFixedCompTile(fc, 0ULL, rg_count, dst_w, d_data, d_valid, stream) != 0) {
                return false;
            }
            out = {d_data, d_valid, dst_w, {}};
            pinned_slices.push_back(std::move(sl));
            return true;
        }
        auto e = Store().Find({th, rc, col_idx, 0u});
        if (!e) return false;
        if (e->layout == COL_FIXED && e->fixed && rg_start + rg_count <= e->fixed->rows) {
            const auto &fc = *e->fixed;
            out.d_data = static_cast<const uint8_t *>(fc.d_data) +
                         static_cast<size_t>(rg_start) * fc.width;
            out.d_valid = fc.has_null ? (fc.d_valid + rg_start) : nullptr;
            out.width = fc.width;
            pinned_entries.push_back(std::move(e));
            return true;
        }
        if (e->layout == COL_FIXED_COMP && e->fixed_comp &&
            rg_start + rg_count <= e->fixed_comp->total_rows) {
            const auto &fc = *e->fixed_comp;
            const uint8_t dst_w = FixedCompAutoNarrowWidth(fc);
            void *d_data = ba.Alloc<uint8_t>(size_t(rg_count) * dst_w);
            uint8_t *d_valid = fc.has_null ? ba.Alloc<uint8_t>(rg_count) : nullptr;
            if (!d_data || (fc.has_null && !d_valid)) return false;
            if (UnpackFixedCompTile(fc, rg_start, rg_count, dst_w, d_data, d_valid, stream) != 0) {
                return false;
            }
            out = {d_data, d_valid, dst_w, {}};
            pinned_entries.push_back(std::move(e));
            return true;
        }
        return false;
    }

    bool BindStr(uint64_t th, uint64_t rc, uint32_t col_idx, uint32_t rg_idx,
                 uint64_t rg_start, uint32_t rg_count, SparseStrDev &out) {
        auto sl = Store().FindSparseRg({th, rc, col_idx, rg_idx});
        if (sl && sl->layout == COL_VARCHAR_NATIVE_COMP && sl->vnative &&
            sl->rg_count == rg_count) {
            out.col = MakeFlexStrColFromVNative(sl->vnative.get());
            out.row_base = 0ULL;
            pinned_slices.push_back(std::move(sl));
            return true;
        }
        auto e = Store().Find({th, rc, col_idx, 0u});
        if (!e) return false;
        FlexStrColDev fd = MakeFlexStrColDev(e.get());
        if (fd.kind == 0) return false;
        out.col = fd;
        out.row_base = rg_start;
        pinned_entries.push_back(std::move(e));
        return true;
    }
};

// ============================================================================
// 1. Sparse Selective Grouped Kernels & Host Merge
// ============================================================================
struct SparseGroupSlot {
    uint64_t packed; // 0 = empty; else (h32 << 32) | (local_row + 1)
    uint64_t count;
};

struct SparseSelKeyPack {
    uint32_t num_int_keys = 0u;
    SparseFixedDev int_cols[3]{};
    int32_t int_tr[3]{};
    uint32_t num_str_keys = 0u;
    SparseStrDev str_cols[2]{};
    int32_t has_case_str0 = 0;
    SparseFixedDev case_c0{};
    int64_t case_val0 = 0LL;
    SparseFixedDev case_c1{};
    int64_t case_val1 = 0LL;
};

struct SparseSelRgGroup {
    int64_t ik[3];
    uint64_t count;
    uint32_t local_row;
    uint8_t ivmask;
    uint8_t case_active;
    uint8_t _pad[2];
};

__device__ __forceinline__ bool EvalSparseCaseStr0(const SparseSelKeyPack &kp, uint32_t lr) {
    if (!kp.has_case_str0) return true;
    if (kp.case_c0.d_valid && !kp.case_c0.d_valid[lr]) return false;
    if (kp.case_c1.d_valid && !kp.case_c1.d_valid[lr]) return false;
    const int64_t v0 = ReadFixedValDev(kp.case_c0.d_data, kp.case_c0.width, lr);
    const int64_t v1 = ReadFixedValDev(kp.case_c1.d_data, kp.case_c1.width, lr);
    return (v0 == kp.case_val0 && v1 == kp.case_val1);
}

__device__ __forceinline__ uint64_t HashSparseSelRow(const SparseSelKeyPack &kp, uint32_t lr,
                                                     int64_t ik_out[3], uint8_t &ivm_out,
                                                     uint8_t &cact_out) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    uint8_t ivm = 0u;
    for (uint32_t k = 0u; k < kp.num_int_keys; ++k) {
        const SparseFixedDev &c = kp.int_cols[k];
        if (!c.d_valid || c.d_valid[lr] != 0u) {
            const int64_t raw = ReadFixedValDev(c.d_data, c.width, lr);
            const int64_t tv = TransformIntDev(raw, kp.int_tr[k]);
            ik_out[k] = tv;
            ivm |= static_cast<uint8_t>(1u << k);
            h ^= static_cast<uint64_t>(tv) * 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 30u;
        } else {
            ik_out[k] = 0LL;
        }
    }
    for (uint32_t k = kp.num_int_keys; k < 3u; ++k) ik_out[k] = 0LL;
    ivm_out = ivm;
    h ^= static_cast<uint64_t>(ivm) * 0xD6E8FEB86659FD93ULL;

    const bool cact = EvalSparseCaseStr0(kp, lr);
    cact_out = cact ? 1u : 0u;
    for (uint32_t k = 0u; k < kp.num_str_keys; ++k) {
        if (k == 0u && !cact) {
            h ^= 0xBF58476D1CE4E5B9ULL;
        } else {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp = ReadSparseStrDev(kp.str_cols[k], lr, sym, slen);
            h ^= VNativeRowHash64Dev(sp, sym, slen);
        }
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31u;
    }
    return h ? h : 1ULL;
}

__device__ __forceinline__ bool SparseSelRowsEq(const SparseSelKeyPack &kp, uint32_t la,
                                                const int64_t ik_b[3], uint8_t ivm_b,
                                                uint8_t cact_b, uint32_t lb) {
    for (uint32_t k = 0u; k < kp.num_int_keys; ++k) {
        const SparseFixedDev &c = kp.int_cols[k];
        const uint8_t va = (!c.d_valid || c.d_valid[la] != 0u) ? 1u : 0u;
        if (va != ((ivm_b >> k) & 1u)) return false;
        if (va) {
            const int64_t raw = ReadFixedValDev(c.d_data, c.width, la);
            if (TransformIntDev(raw, kp.int_tr[k]) != ik_b[k]) return false;
        }
    }
    const uint8_t cact_a = EvalSparseCaseStr0(kp, la) ? 1u : 0u;
    for (uint32_t k = 0u; k < kp.num_str_keys; ++k) {
        VarcharNativeRowSpan spa{};
        const uint64_t *syma = nullptr;
        const uint8_t *slena = nullptr;
        if (!(k == 0u && !cact_a)) spa = ReadSparseStrDev(kp.str_cols[k], la, syma, slena);
        VarcharNativeRowSpan spb{};
        const uint64_t *symb = nullptr;
        const uint8_t *slenb = nullptr;
        if (!(k == 0u && !cact_b)) spb = ReadSparseStrDev(kp.str_cols[k], lb, symb, slenb);
        if (!VNativeSpansEqualDev(spa, syma, slena, spb, symb, slenb)) return false;
    }
    return true;
}

__global__ void SparseSelGroupInsertKernel(const uint32_t *__restrict__ surv_lrs, uint32_t surv_cnt,
                                           SparseSelKeyPack kp,
                                           SparseGroupSlot *__restrict__ table, uint32_t mask,
                                           uint32_t *__restrict__ retry) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < surv_cnt; i += gridDim.x * 256u) {
        const uint32_t lr = surv_lrs[i];
        int64_t ik[3];
        uint8_t ivm = 0u, cact = 1u;
        const uint64_t h = HashSparseSelRow(kp, lr, ik, ivm, cact);
        const uint32_t h32 = static_cast<uint32_t>(h ^ (h >> 32u));
        const uint64_t pk = (static_cast<uint64_t>(h32) << 32u) | static_cast<uint64_t>(lr + 1u);
        const uint32_t base = h32 & mask;
        bool ok = false;
        for (uint32_t p = 0u; p < kSparseMaxProbe; ++p) {
            const uint32_t s = (base + p) & mask;
            uint64_t cur =
                __hip_atomic_load(&table[s].packed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (cur == 0ULL) {
                const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&table[s].packed), 0ULL,
                                                static_cast<U64>(pk));
                if (prev == 0ULL) {
                    atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                    ok = true;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == h32) {
                const uint32_t olr = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                if (SparseSelRowsEq(kp, olr, ik, ivm, cact, lr)) {
                    atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                    ok = true;
                    break;
                }
            }
        }
        if (!ok) atomicExch(retry, 1u);
    }
}

__global__ void SparseSelGroupCollectKernel(const SparseGroupSlot *__restrict__ table, uint32_t cap,
                                            SparseSelKeyPack kp, SparseSelRgGroup *__restrict__ out,
                                            uint32_t max_out, uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t pk = table[i].packed;
        if (pk == 0ULL) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < max_out) {
            const uint32_t lr = static_cast<uint32_t>(pk & 0xFFFFFFFFULL) - 1u;
            SparseSelRgGroup g{};
            g.local_row = lr;
            g.count = table[i].count;
            uint8_t ivm = 0u;
            for (uint32_t k = 0u; k < kp.num_int_keys; ++k) {
                const SparseFixedDev &fc = kp.int_cols[k];
                if (!fc.d_valid || fc.d_valid[lr] != 0u) {
                    const int64_t raw = ReadFixedValDev(fc.d_data, fc.width, lr);
                    g.ik[k] = TransformIntDev(raw, kp.int_tr[k]);
                    ivm |= static_cast<uint8_t>(1u << k);
                }
            }
            g.ivmask = ivm;
            g.case_active = EvalSparseCaseStr0(kp, lr) ? 1u : 0u;
            out[pos] = g;
        }
    }
}

struct HostSelGroupKey {
    int64_t ik[3]{};
    uint8_t ivmask = 0u;
    uint8_t s0_null = 1u;
    uint8_t s1_null = 1u;
    std::string s0;
    std::string s1;

    bool operator==(const HostSelGroupKey &o) const {
        return ivmask == o.ivmask && s0_null == o.s0_null && s1_null == o.s1_null &&
               ik[0] == o.ik[0] && ik[1] == o.ik[1] && ik[2] == o.ik[2] && s0 == o.s0 &&
               s1 == o.s1;
    }
};

struct HostSelGroupKeyHash {
    size_t operator()(const HostSelGroupKey &k) const noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(k.ivmask) ^
                     (static_cast<uint64_t>(k.s0_null) << 8u) ^
                     (static_cast<uint64_t>(k.s1_null) << 16u);
        for (int i = 0; i < 3; ++i) {
            h ^= static_cast<uint64_t>(k.ik[i]) * 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 30u;
        }
        h ^= std::hash<std::string>{}(k.s0) * 0x94D049BB133111EBULL;
        h ^= std::hash<std::string>{}(k.s1) * 0xD6E8FEB86659FD93ULL;
        return static_cast<size_t>(h ^ (h >> 31u));
    }
};

// ============================================================================
// 2. Sparse Contains Grouped Kernels & Host Merge
// ============================================================================
struct SparseContainsRgGroup {
    uint32_t slot;
    uint32_t local_row;
    uint64_t count;
};

__global__ void SparseContainsGroupKernel(SparseStrDev key_col,
                                          const uint32_t *__restrict__ surv_lrs, uint32_t surv_cnt,
                                          SparseGroupSlot *__restrict__ table, uint32_t mask,
                                          uint32_t *__restrict__ surv_slot,
                                          uint32_t *__restrict__ retry) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < surv_cnt; i += gridDim.x * 256u) {
        const uint32_t lr = surv_lrs[i];
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadSparseStrDev(key_col, lr, sym, slen);
        const uint64_t h = VNativeRowHash64Dev(sp, sym, slen);
        const uint32_t h32 = static_cast<uint32_t>(h ^ (h >> 32u));
        const uint64_t pk = (static_cast<uint64_t>(h32) << 32u) | static_cast<uint64_t>(lr + 1u);
        const uint32_t base = h32 & mask;
        uint32_t found = UINT32_MAX;
        for (uint32_t p = 0u; p < kSparseMaxProbe; ++p) {
            const uint32_t s = (base + p) & mask;
            uint64_t cur =
                __hip_atomic_load(&table[s].packed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (cur == 0ULL) {
                const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&table[s].packed), 0ULL,
                                                static_cast<U64>(pk));
                if (prev == 0ULL) {
                    atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                    found = s;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == h32) {
                const uint32_t olr = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                const uint64_t *osym = nullptr;
                const uint8_t *oslen = nullptr;
                const VarcharNativeRowSpan osp = ReadSparseStrDev(key_col, olr, osym, oslen);
                if (VNativeSpansEqualDev(osp, osym, oslen, sp, sym, slen)) {
                    atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                    found = s;
                    break;
                }
            }
        }
        if (found == UINT32_MAX) atomicExch(retry, 1u);
        else surv_slot[i] = found;
    }
}

__global__ void SparseContainsCollectKernel(const SparseGroupSlot *__restrict__ table, uint32_t cap,
                                            SparseContainsRgGroup *__restrict__ out,
                                            uint32_t max_out, uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t pk = table[i].packed;
        if (pk == 0ULL) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < max_out) {
            const uint32_t lr = static_cast<uint32_t>(pk & 0xFFFFFFFFULL) - 1u;
            out[pos] = {i, lr, table[i].count};
        }
    }
}

__global__ void SparseGatherFixedDistKernel(const uint32_t *__restrict__ surv_lrs, uint32_t n,
                                            SparseFixedDev dist_col, int64_t *__restrict__ out_vals,
                                            uint8_t *__restrict__ out_valid) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t lr = surv_lrs[i];
    const uint8_t v = (!dist_col.d_valid || dist_col.d_valid[lr] != 0u) ? 1u : 0u;
    out_valid[i] = v;
    out_vals[i] = v ? ReadFixedValDev(dist_col.d_data, dist_col.width, lr) : 0LL;
}

__global__ void SparseSlotMinPfxKernel(const uint32_t *__restrict__ surv_lrs,
                                       const uint32_t *__restrict__ surv_slot, uint32_t n,
                                       SparseStrDev mcol, uint64_t *__restrict__ slot_min_pfx) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t lr = surv_lrs[i];
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadSparseStrDev(mcol, lr, sym, slen);
    if (sp.is_null) return;
    const uint64_t key = VNativePackLex7x9Dev(sp, sym, slen, 0u);
    atomicMin(reinterpret_cast<U64 *>(slot_min_pfx + surv_slot[i]), static_cast<U64>(key));
}

__global__ void SparseSlotMinGatherKernel(const uint32_t *__restrict__ surv_lrs,
                                          const uint32_t *__restrict__ surv_slot, uint32_t n,
                                          SparseStrDev mcol,
                                          const uint64_t *__restrict__ slot_min_pfx,
                                          uint32_t *__restrict__ out_lrs,
                                          uint32_t *__restrict__ out_slots, uint32_t max_out,
                                          uint32_t *__restrict__ out_cnt) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t lr = surv_lrs[i];
    const uint32_t sl = surv_slot[i];
    const uint64_t best = slot_min_pfx[sl];
    if (best == UINT64_MAX) return;
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadSparseStrDev(mcol, lr, sym, slen);
    if (sp.is_null) return;
    if (VNativePackLex7x9Dev(sp, sym, slen, 0u) == best) {
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < max_out) {
            out_lrs[pos] = lr;
            out_slots[pos] = sl;
        }
    }
}

// ============================================================================
// 3. Sparse Filtered Top-N Kernels
// ============================================================================
struct SparseTopNFixedRow {
    int64_t k0;
    int64_t k1;
    uint32_t local_row;
    uint8_t v0;
    uint8_t v1;
    uint8_t _pad[2];
};

struct SparseTopNStrRow {
    uint64_t pfx0;
    int64_t k1;
    uint32_t local_row;
    uint8_t is_null0;
    uint8_t v1;
    uint8_t _pad[2];
};

__global__ void SparseTopNGatherFixedKernel(const uint32_t *__restrict__ surv_lrs, uint32_t n,
                                            SparseFixedDev ord0, int32_t has_ord1_fixed,
                                            SparseFixedDev ord1,
                                            SparseTopNFixedRow *__restrict__ out) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t lr = surv_lrs[i];
    const uint8_t v0 = (!ord0.d_valid || ord0.d_valid[lr] != 0u) ? 1u : 0u;
    const int64_t k0 = v0 ? ReadFixedValDev(ord0.d_data, ord0.width, lr) : 0LL;
    uint8_t v1 = 0u;
    int64_t k1 = 0LL;
    if (has_ord1_fixed) {
        v1 = (!ord1.d_valid || ord1.d_valid[lr] != 0u) ? 1u : 0u;
        k1 = v1 ? ReadFixedValDev(ord1.d_data, ord1.width, lr) : 0LL;
    }
    out[i] = {k0, k1, lr, v0, v1, {0, 0}};
}

__global__ void SparseTopNGatherStrKernel(const uint32_t *__restrict__ surv_lrs, uint32_t n,
                                          SparseStrDev ord0, int32_t has_ord1_fixed,
                                          SparseFixedDev ord1,
                                          SparseTopNStrRow *__restrict__ out) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t lr = surv_lrs[i];
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadSparseStrDev(ord0, lr, sym, slen);
    const uint64_t pfx = sp.is_null ? UINT64_MAX : VNativePackLex7x9Dev(sp, sym, slen, 0u);
    uint8_t v1 = 0u;
    int64_t k1 = 0LL;
    if (has_ord1_fixed) {
        v1 = (!ord1.d_valid || ord1.d_valid[lr] != 0u) ? 1u : 0u;
        k1 = v1 ? ReadFixedValDev(ord1.d_data, ord1.width, lr) : 0LL;
    }
    out[i] = {pfx, k1, lr, sp.is_null, v1, {0, 0}};
}

} // namespace

// ============================================================================
// Public Internal Entry Points
// ============================================================================

int32_t StoreHasSparseRg(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                         uint32_t rg_idx) {
    auto slice = Store().FindSparseRg(SparseRgKey{table_hash, row_count, col_idx, rg_idx});
    return slice ? static_cast<int32_t>(slice->layout) : static_cast<int32_t>(COL_ABSENT);
}

int StoreUploadSparseRgVarchar(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                               uint32_t rg_idx, uint64_t rg_start, uint32_t rg_count,
                               const TqexVarcharNativeSegInput *segs, uint32_t num_segs,
                               int32_t has_null) {
    if (!segs || num_segs == 0u || rg_count == 0u) return -1;

    // Normalize segment row_start to 0-based RG-relative [0 .. rg_count) if caller passed absolute
    // table row offsets.
    const TqexVarcharNativeSegInput *use_segs = segs;
    std::vector<TqexVarcharNativeSegInput> norm_segs;
    if (rg_start > 0ULL && segs[0].row_start == rg_start) {
        norm_segs.assign(segs, segs + num_segs);
        for (uint32_t s = 0u; s < num_segs; ++s) {
            if (norm_segs[s].row_start < rg_start) return -1;
            norm_segs[s].row_start -= rg_start;
        }
        use_segs = norm_segs.data();
    }

    uint64_t comp_segs = 0ULL;
    auto col = BuildVarcharNativeCompCol(use_segs, num_segs, static_cast<uint64_t>(rg_count),
                                         has_null, comp_segs);
    if (!col) return -1;

    auto slice = std::make_shared<GpuSparseRgSlice>();
    slice->layout = COL_VARCHAR_NATIVE_COMP;
    slice->rg_start = rg_start;
    slice->rg_count = rg_count;
    slice->vram_bytes = col->vram_bytes;
    slice->vnative = std::move(col);
    Store().InsertSparseRg({table_hash, row_count, col_idx, rg_idx}, std::move(slice), comp_segs);
    return 0;
}

int ResSparseSelectiveGrouped(const ResSelectiveGroupSpec *spec,
                              const uint32_t *rg_ids, uint32_t num_rgs,
                              ResSelectiveGroupEmitFn emit, void *user_ctx) {
    if (!spec || !emit || !spec->row_count || spec->row_count > (1ULL << 30)) return -1;
    if (spec->num_preds > 8u || spec->num_int_keys > 3u || spec->num_str_keys > 2u ||
        (spec->num_int_keys + spec->num_str_keys) == 0u) {
        return 1;
    }
    if (spec->has_case_str0 && spec->num_str_keys == 0u) return 1;
    if (spec->order_by_key0_asc && spec->num_int_keys == 0u) return 1;
    if (spec->limit == 0u || num_rgs == 0u) return 0;
    if (!rg_ids) return -1;

    const uint64_t th = spec->table_hash;
    const uint64_t rc = spec->row_count;
    std::vector<uint32_t> probe_cols;
    for (uint32_t p = 0u; p < spec->num_preds; ++p) probe_cols.push_back(spec->preds[p].col_idx);
    if (spec->nonempty_str_col_idx != kNoCol) probe_cols.push_back(spec->nonempty_str_col_idx);
    for (uint32_t k = 0u; k < spec->num_int_keys; ++k) probe_cols.push_back(spec->int_key_col_idx[k]);
    for (uint32_t k = 0u; k < spec->num_str_keys; ++k) probe_cols.push_back(spec->str_key_col_idx[k]);
    if (spec->has_case_str0) {
        probe_cols.push_back(spec->case_col0);
        probe_cols.push_back(spec->case_col1);
    }

    auto &sc = Scratch();
    std::lock_guard<std::mutex> lk(sc.mu);
    ScopedTempGpuBuf str_meta_buf, str_pay_buf;

    std::unordered_map<HostSelGroupKey, uint64_t, HostSelGroupKeyHash> merged;
    merged.reserve(1024u);

    for (uint32_t r = 0u; r < num_rgs; ++r) {
        const uint32_t rg_idx = rg_ids[r];
        RgFixedResolver res;
        uint64_t rg_start = 0ULL;
        uint32_t rg_count = 0u;
        if (!res.ResolveRgBounds(th, rc, rg_idx, probe_cols, rg_start, rg_count)) return 1;
        if (rg_count == 0u) continue;

        const uint32_t max_fixed_cols =
            spec->num_preds + spec->num_int_keys + (spec->has_case_str0 ? 2u : 0u);
        uint32_t gcap = 4096u;
        while (gcap < uint64_t(rg_count) * 2ULL && gcap < (1u << 20)) gcap <<= 1u;
        const size_t per_fixed_bytes = Align256(size_t(rg_count) * 8u) + Align256(size_t(rg_count));
        const size_t need = size_t(max_fixed_cols) * per_fixed_bytes +
                            Align256(size_t(rg_count) * sizeof(uint32_t)) +
                            Align256(size_t(gcap) * sizeof(SparseGroupSlot)) +
                            Align256(size_t(rg_count) * sizeof(SparseSelRgGroup)) + 8192u;
        if (!sc.Ensure(need)) return 1;
        hipStream_t stream = sc.stream;
        BumpAlloc ba(sc.d_base, sc.d_cap);

        SparseFilterPack filt{};
        filt.num_preds = spec->num_preds;
        for (uint32_t p = 0u; p < spec->num_preds; ++p) {
            SparseFixedDev fv{};
            if (!res.BindFixed(th, rc, spec->preds[p].col_idx, rg_idx, rg_start, rg_count, ba,
                               stream, fv)) {
                return 1;
            }
            filt.preds[p].d_data = fv.d_data;
            filt.preds[p].d_valid = fv.d_valid;
            filt.preds[p].width = fv.width;
            filt.preds[p].op = spec->preds[p].op;
            filt.preds[p].in_count = spec->preds[p].in_count;
            for (int k = 0; k < 8; ++k) filt.preds[p].vals[k] = spec->preds[p].vals[k];
        }
        if (spec->nonempty_str_col_idx != kNoCol) {
            if (!res.BindStr(th, rc, spec->nonempty_str_col_idx, rg_idx, rg_start, rg_count,
                             filt.ne_col)) {
                return 1;
            }
        }

        uint32_t *d_surv = ba.Alloc<uint32_t>(rg_count);
        uint32_t *d_meta = ba.Alloc<uint32_t>(4u); // [0]=surv_cnt, [1]=retry, [2]=grp_cnt
        if (!d_surv || !d_meta) return 1;
        if (hipMemsetAsync(d_meta, 0, 4u * sizeof(uint32_t), stream) != hipSuccess) return -1;

        const unsigned fgrid = std::min<unsigned>(1024u, (rg_count + 255u) / 256u);
        SparseFilterCompactKernel<<<fgrid, 256, 0, stream>>>(rg_count, filt, d_surv, d_meta);
        uint32_t surv_cnt = 0u;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&surv_cnt, d_meta, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (surv_cnt == 0u) continue;

        SparseSelKeyPack kp{};
        kp.num_int_keys = spec->num_int_keys;
        for (uint32_t k = 0u; k < spec->num_int_keys; ++k) {
            if (!res.BindFixed(th, rc, spec->int_key_col_idx[k], rg_idx, rg_start, rg_count, ba,
                               stream, kp.int_cols[k])) {
                return 1;
            }
            kp.int_tr[k] = spec->int_key_transform[k];
        }
        kp.num_str_keys = spec->num_str_keys;
        for (uint32_t k = 0u; k < spec->num_str_keys; ++k) {
            if (!res.BindStr(th, rc, spec->str_key_col_idx[k], rg_idx, rg_start, rg_count,
                             kp.str_cols[k])) {
                return 1;
            }
        }
        kp.has_case_str0 = spec->has_case_str0;
        if (spec->has_case_str0) {
            if (!res.BindFixed(th, rc, spec->case_col0, rg_idx, rg_start, rg_count, ba, stream,
                               kp.case_c0) ||
                !res.BindFixed(th, rc, spec->case_col1, rg_idx, rg_start, rg_count, ba, stream,
                               kp.case_c1)) {
                return 1;
            }
            kp.case_val0 = spec->case_val0;
            kp.case_val1 = spec->case_val1;
        }

        uint32_t eff_gcap = 256u;
        while (eff_gcap < uint64_t(surv_cnt) * 2ULL && eff_gcap < gcap) eff_gcap <<= 1u;
        SparseGroupSlot *d_gt = ba.Alloc<SparseGroupSlot>(eff_gcap);
        SparseSelRgGroup *d_out = ba.Alloc<SparseSelRgGroup>(surv_cnt);
        if (!d_gt || !d_out) return 1;
        if (hipMemsetAsync(d_gt, 0, size_t(eff_gcap) * sizeof(SparseGroupSlot), stream) !=
            hipSuccess) {
            return -1;
        }

        const unsigned sgrid = std::min<unsigned>(1024u, (surv_cnt + 255u) / 256u);
        SparseSelGroupInsertKernel<<<sgrid, 256, 0, stream>>>(
            d_surv, surv_cnt, kp, d_gt, eff_gcap - 1u, d_meta + 1);
        const unsigned hgrid = std::min<unsigned>(1024u, (eff_gcap + 255u) / 256u);
        SparseSelGroupCollectKernel<<<hgrid, 256, 0, stream>>>(
            d_gt, eff_gcap, kp, d_out, surv_cnt, d_meta + 2);

        uint32_t h_m[2]{};
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_m, d_meta + 1, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (h_m[0] != 0u || h_m[1] > surv_cnt) return 1;
        const uint32_t ng = h_m[1];
        if (ng == 0u) continue;

        std::vector<SparseSelRgGroup> h_grps(ng);
        if (hipMemcpyAsync(h_grps.data(), d_out, size_t(ng) * sizeof(SparseSelRgGroup),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }

        std::vector<uint32_t> lrs(ng);
        for (uint32_t i = 0u; i < ng; ++i) lrs[i] = h_grps[i].local_row;
        std::vector<std::vector<uint8_t>> s0_b, s1_b;
        std::vector<uint8_t> s0_n, s1_n;
        if (spec->num_str_keys >= 1u) {
            if (!FetchSparseStrings(kp.str_cols[0], lrs, stream, str_meta_buf, str_pay_buf, s0_b,
                                    s0_n)) {
                return -1;
            }
            if (spec->has_case_str0) {
                for (uint32_t i = 0u; i < ng; ++i) {
                    if (!h_grps[i].case_active) {
                        s0_b[i].clear();
                        s0_n[i] = 0u;
                    }
                }
            }
        }
        if (spec->num_str_keys >= 2u) {
            if (!FetchSparseStrings(kp.str_cols[1], lrs, stream, str_meta_buf, str_pay_buf, s1_b,
                                    s1_n)) {
                return -1;
            }
        }

        for (uint32_t i = 0u; i < ng; ++i) {
            HostSelGroupKey key;
            for (int k = 0; k < 3; ++k) key.ik[k] = h_grps[i].ik[k];
            key.ivmask = h_grps[i].ivmask;
            if (spec->num_str_keys >= 1u) {
                key.s0_null = s0_n[i] ? 1u : 0u;
                if (!key.s0_null && !s0_b[i].empty()) {
                    key.s0.assign(reinterpret_cast<const char *>(s0_b[i].data()), s0_b[i].size());
                }
            }
            if (spec->num_str_keys >= 2u) {
                key.s1_null = s1_n[i] ? 1u : 0u;
                if (!key.s1_null && !s1_b[i].empty()) {
                    key.s1.assign(reinterpret_cast<const char *>(s1_b[i].data()), s1_b[i].size());
                }
            }
            merged[std::move(key)] += h_grps[i].count;
        }
    }

    if (merged.empty()) return 0;

    struct FinalRow {
        HostSelGroupKey key;
        uint64_t count;
    };
    std::vector<FinalRow> rows;
    rows.reserve(merged.size());
    for (auto &kv : merged) rows.push_back({kv.first, kv.second});

    if (spec->order_by_key0_asc) {
        std::sort(rows.begin(), rows.end(), [](const FinalRow &a, const FinalRow &b) {
            const uint8_t va = a.key.ivmask & 1u, vb = b.key.ivmask & 1u;
            if (va != vb) return va > vb; // NULLS LAST
            if (va && a.key.ik[0] != b.key.ik[0]) return a.key.ik[0] < b.key.ik[0];
            if (a.key.ivmask != b.key.ivmask) return a.key.ivmask > b.key.ivmask;
            for (int i = 1; i < 3; ++i) {
                if (a.key.ik[i] != b.key.ik[i]) return a.key.ik[i] < b.key.ik[i];
            }
            if (a.key.s0_null != b.key.s0_null) return a.key.s0_null < b.key.s0_null;
            if (!a.key.s0_null && a.key.s0 != b.key.s0) return a.key.s0 < b.key.s0;
            if (a.key.s1_null != b.key.s1_null) return a.key.s1_null < b.key.s1_null;
            return a.key.s1 < b.key.s1;
        });
    } else {
        std::sort(rows.begin(), rows.end(), [](const FinalRow &a, const FinalRow &b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.key.ivmask != b.key.ivmask) return a.key.ivmask > b.key.ivmask;
            for (int i = 0; i < 3; ++i) {
                if (a.key.ik[i] != b.key.ik[i]) return a.key.ik[i] < b.key.ik[i];
            }
            if (a.key.s0_null != b.key.s0_null) return a.key.s0_null < b.key.s0_null;
            if (!a.key.s0_null && a.key.s0 != b.key.s0) return a.key.s0 < b.key.s0;
            if (a.key.s1_null != b.key.s1_null) return a.key.s1_null < b.key.s1_null;
            return a.key.s1 < b.key.s1;
        });
    }

    const size_t begin = static_cast<size_t>(spec->offset);
    if (begin >= rows.size()) return 0;
    const size_t end = std::min<size_t>(rows.size(), begin + static_cast<size_t>(spec->limit));
    for (size_t i = begin; i < end; ++i) {
        const auto &r = rows[i];
        const uint8_t *p0 =
            (!r.key.s0_null && !r.key.s0.empty())
                ? reinterpret_cast<const uint8_t *>(r.key.s0.data())
                : nullptr;
        const uint32_t l0 = r.key.s0_null ? 0u : static_cast<uint32_t>(r.key.s0.size());
        const uint8_t *p1 =
            (!r.key.s1_null && !r.key.s1.empty())
                ? reinterpret_cast<const uint8_t *>(r.key.s1.data())
                : nullptr;
        const uint32_t l1 = r.key.s1_null ? 0u : static_cast<uint32_t>(r.key.s1.size());
        if (emit(user_ctx, r.key.ik, r.key.ivmask, p0, l0, r.key.s0_null ? 1 : 0, p1, l1,
                 r.key.s1_null ? 1 : 0, r.count) != 0) {
            return -1;
        }
    }
    return 0;
}

int ResSparseContainsGrouped(const ResContainsGroupSpec *spec,
                             const uint32_t *rg_ids, uint32_t num_rgs,
                             ResContainsGroupEmitFn emit, void *user_ctx) {
    if (!spec || !emit || !spec->window || !spec->like1_lit || spec->like1_len == 0u ||
        spec->like1_len > 64u) {
        return -1;
    }
    if (spec->like2_col_idx != kNoCol &&
        (!spec->like2_lit || spec->like2_len == 0u || spec->like2_len > 64u)) {
        return -1;
    }
    if (spec->row_count == 0ULL || num_rgs == 0u) return 0;
    if (!rg_ids) return -1;

    const uint64_t th = spec->table_hash;
    const uint64_t rc = spec->row_count;
    std::vector<uint32_t> probe_cols{spec->key_str_col_idx, spec->like1_col_idx};
    if (spec->like2_col_idx != kNoCol) probe_cols.push_back(spec->like2_col_idx);
    if (spec->min0_str_col_idx != kNoCol) probe_cols.push_back(spec->min0_str_col_idx);
    if (spec->min1_str_col_idx != kNoCol) probe_cols.push_back(spec->min1_str_col_idx);
    if (spec->distinct_col_idx != kNoCol) probe_cols.push_back(spec->distinct_col_idx);

    uint64_t h_m1[256]{}, h_m2[256]{};
    BuildShiftAndMask64(spec->like1_lit, spec->like1_len, false, h_m1);
    if (spec->like2_col_idx != kNoCol) {
        BuildShiftAndMask64(spec->like2_lit, spec->like2_len, false, h_m2);
    }

    struct HostContainsKey {
        bool is_null = false;
        std::string bytes;
        bool operator==(const HostContainsKey &o) const {
            return is_null == o.is_null && bytes == o.bytes;
        }
    };
    struct HostContainsKeyHash {
        size_t operator()(const HostContainsKey &k) const noexcept {
            return std::hash<std::string>{}(k.bytes) ^ (k.is_null ? 0x9E3779B97F4A7C15ULL : 0ULL);
        }
    };
    struct HostContainsAgg {
        uint64_t count = 0ULL;
        bool min0_null = true;
        std::string min0;
        bool min1_null = true;
        std::string min1;
        std::unordered_set<int64_t> distinct_set;
    };

    std::unordered_map<HostContainsKey, size_t, HostContainsKeyHash> key_to_gid;
    std::vector<HostContainsKey> gid_keys;
    std::vector<HostContainsAgg> gid_aggs;
    key_to_gid.reserve(1024u);

    auto &sc = Scratch();
    std::lock_guard<std::mutex> lk(sc.mu);
    ScopedTempGpuBuf str_meta_buf, str_pay_buf;

    for (uint32_t r = 0u; r < num_rgs; ++r) {
        const uint32_t rg_idx = rg_ids[r];
        RgFixedResolver res;
        uint64_t rg_start = 0ULL;
        uint32_t rg_count = 0u;
        if (!res.ResolveRgBounds(th, rc, rg_idx, probe_cols, rg_start, rg_count)) return 1;
        if (rg_count == 0u) continue;

        uint32_t gcap = 4096u;
        while (gcap < uint64_t(rg_count) * 2ULL && gcap < (1u << 20)) gcap <<= 1u;
        const size_t need =
            Align256(size_t(rg_count) * 8u) + Align256(size_t(rg_count)) + // optional dist col
            Align256(size_t(rg_count) * sizeof(uint32_t)) * 4u +           // surv, surv_slot, min_lrs, min_slots
            Align256(size_t(rg_count) * sizeof(int64_t)) +                 // gathered dist vals
            Align256(size_t(gcap) * sizeof(SparseGroupSlot)) +
            Align256(size_t(gcap) * sizeof(uint64_t)) +                    // slot_min_pfx
            Align256(size_t(rg_count) * sizeof(SparseContainsRgGroup)) + 16384u;
        if (!sc.Ensure(need)) return 1;
        hipStream_t stream = sc.stream;
        BumpAlloc ba(sc.d_base, sc.d_cap);

        uint64_t *d_m1 = ba.Alloc<uint64_t>(256u);
        uint64_t *d_m2 = ba.Alloc<uint64_t>(256u);
        uint32_t *d_surv = ba.Alloc<uint32_t>(rg_count);
        uint32_t *d_surv_slot = ba.Alloc<uint32_t>(rg_count);
        uint32_t *d_meta = ba.Alloc<uint32_t>(4u);
        if (!d_m1 || !d_m2 || !d_surv || !d_surv_slot || !d_meta) return 1;

        SparseStrDev key_dev{}, l1_dev{}, l2_dev{};
        if (!res.BindStr(th, rc, spec->key_str_col_idx, rg_idx, rg_start, rg_count, key_dev) ||
            !res.BindStr(th, rc, spec->like1_col_idx, rg_idx, rg_start, rg_count, l1_dev)) {
            return 1;
        }
        if (spec->like2_col_idx != kNoCol &&
            !res.BindStr(th, rc, spec->like2_col_idx, rg_idx, rg_start, rg_count, l2_dev)) {
            return 1;
        }

        if (hipMemcpyAsync(d_m1, h_m1, sizeof(h_m1), hipMemcpyHostToDevice, stream) != hipSuccess ||
            (spec->like2_col_idx != kNoCol &&
             hipMemcpyAsync(d_m2, h_m2, sizeof(h_m2), hipMemcpyHostToDevice, stream) !=
                 hipSuccess) ||
            hipMemsetAsync(d_meta, 0, 4u * sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }

        SparseFilterPack filt{};
        if (spec->filter_key_nonempty) filt.ne_col = key_dev;
        filt.like1_col = l1_dev;
        filt.like1_mask = d_m1;
        filt.like1_len = static_cast<int32_t>(spec->like1_len);
        filt.like1_neg = spec->like1_negate ? 1 : 0;
        if (spec->like2_col_idx != kNoCol) {
            filt.like2_col = l2_dev;
            filt.like2_mask = d_m2;
            filt.like2_len = static_cast<int32_t>(spec->like2_len);
            filt.like2_neg = spec->like2_negate ? 1 : 0;
        }

        const unsigned fgrid = std::min<unsigned>(1024u, (rg_count + 255u) / 256u);
        SparseFilterCompactKernel<<<fgrid, 256, 0, stream>>>(rg_count, filt, d_surv, d_meta);
        uint32_t surv_cnt = 0u;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&surv_cnt, d_meta, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (surv_cnt == 0u) continue;

        uint32_t eff_gcap = 256u;
        while (eff_gcap < uint64_t(surv_cnt) * 2ULL && eff_gcap < gcap) eff_gcap <<= 1u;
        SparseGroupSlot *d_gt = ba.Alloc<SparseGroupSlot>(eff_gcap);
        SparseContainsRgGroup *d_grps = ba.Alloc<SparseContainsRgGroup>(surv_cnt);
        if (!d_gt || !d_grps) return 1;
        if (hipMemsetAsync(d_gt, 0, size_t(eff_gcap) * sizeof(SparseGroupSlot), stream) !=
            hipSuccess) {
            return -1;
        }

        const unsigned sgrid = std::min<unsigned>(1024u, (surv_cnt + 255u) / 256u);
        SparseContainsGroupKernel<<<sgrid, 256, 0, stream>>>(
            key_dev, d_surv, surv_cnt, d_gt, eff_gcap - 1u, d_surv_slot, d_meta + 1);
        const unsigned hgrid = std::min<unsigned>(1024u, (eff_gcap + 255u) / 256u);
        SparseContainsCollectKernel<<<hgrid, 256, 0, stream>>>(
            d_gt, eff_gcap, d_grps, surv_cnt, d_meta + 2);

        uint32_t h_m[2]{};
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_m, d_meta + 1, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (h_m[0] != 0u || h_m[1] > surv_cnt) return 1;
        const uint32_t ng = h_m[1];
        if (ng == 0u) continue;

        std::vector<SparseContainsRgGroup> h_grps(ng);
        if (hipMemcpyAsync(h_grps.data(), d_grps, size_t(ng) * sizeof(SparseContainsRgGroup),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }

        std::vector<uint32_t> klrs(ng);
        for (uint32_t i = 0u; i < ng; ++i) klrs[i] = h_grps[i].local_row;
        std::vector<std::vector<uint8_t>> kstrs;
        std::vector<uint8_t> knulls;
        if (!FetchSparseStrings(key_dev, klrs, stream, str_meta_buf, str_pay_buf, kstrs, knulls)) {
            return -1;
        }

        std::unordered_map<uint32_t, size_t> slot_to_gid;
        slot_to_gid.reserve(ng * 2u);
        for (uint32_t i = 0u; i < ng; ++i) {
            HostContainsKey hk;
            hk.is_null = (knulls[i] != 0u);
            if (!hk.is_null && !kstrs[i].empty()) {
                hk.bytes.assign(reinterpret_cast<const char *>(kstrs[i].data()), kstrs[i].size());
            }
            auto it = key_to_gid.find(hk);
            size_t gid = 0u;
            if (it == key_to_gid.end()) {
                gid = gid_aggs.size();
                key_to_gid.emplace(hk, gid);
                gid_keys.push_back(std::move(hk));
                gid_aggs.emplace_back();
            } else {
                gid = it->second;
            }
            gid_aggs[gid].count += h_grps[i].count;
            slot_to_gid.emplace(h_grps[i].slot, gid);
        }

        // Bind & aggregate optional MIN0 / MIN1 strings for surviving rows in this RG
        auto update_min_col = [&](uint32_t m_col_idx, bool is_m1) -> bool {
            uint8_t *const saved_ba_cur = ba.cur;
            SparseStrDev mdev{};
            if (!res.BindStr(th, rc, m_col_idx, rg_idx, rg_start, rg_count, mdev)) return false;

            uint64_t *d_smp = ba.Alloc<uint64_t>(eff_gcap);
            uint32_t *d_mlrs = ba.Alloc<uint32_t>(surv_cnt);
            uint32_t *d_mslots = ba.Alloc<uint32_t>(surv_cnt);
            if (!d_smp || !d_mlrs || !d_mslots) {
                ba.cur = saved_ba_cur;
                return false;
            }
            if (hipMemsetAsync(d_smp, 0xFF, size_t(eff_gcap) * sizeof(uint64_t), stream) !=
                    hipSuccess ||
                hipMemsetAsync(d_meta + 3, 0, sizeof(uint32_t), stream) != hipSuccess) {
                ba.cur = saved_ba_cur;
                return false;
            }
            SparseSlotMinPfxKernel<<<sgrid, 256, 0, stream>>>(
                d_surv, d_surv_slot, surv_cnt, mdev, d_smp);
            SparseSlotMinGatherKernel<<<sgrid, 256, 0, stream>>>(
                d_surv, d_surv_slot, surv_cnt, mdev, d_smp, d_mlrs, d_mslots, surv_cnt, d_meta + 3);
            uint32_t mcnt = 0u;
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(&mcnt, d_meta + 3, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                ba.cur = saved_ba_cur;
                return false;
            }
            if (mcnt == 0u) {
                ba.cur = saved_ba_cur;
                return true;
            }
            std::vector<uint32_t> h_mlrs(mcnt), h_mslots(mcnt);
            if (hipMemcpyAsync(h_mlrs.data(), d_mlrs, size_t(mcnt) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_mslots.data(), d_mslots, size_t(mcnt) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                ba.cur = saved_ba_cur;
                return false;
            }
            ba.cur = saved_ba_cur;
            std::vector<std::vector<uint8_t>> mstrs;
            std::vector<uint8_t> mnulls;
            if (!FetchSparseStrings(mdev, h_mlrs, stream, str_meta_buf, str_pay_buf, mstrs,
                                    mnulls)) {
                return false;
            }
            for (uint32_t i = 0u; i < mcnt; ++i) {
                if (mnulls[i]) continue;
                auto it = slot_to_gid.find(h_mslots[i]);
                if (it == slot_to_gid.end()) continue;
                auto &agg = gid_aggs[it->second];
                std::string sv(reinterpret_cast<const char *>(mstrs[i].data()), mstrs[i].size());
                if (!is_m1) {
                    if (agg.min0_null || sv < agg.min0) {
                        agg.min0_null = false;
                        agg.min0 = std::move(sv);
                    }
                } else {
                    if (agg.min1_null || sv < agg.min1) {
                        agg.min1_null = false;
                        agg.min1 = std::move(sv);
                    }
                }
            }
            return true;
        };

        if (spec->min0_str_col_idx != kNoCol && !update_min_col(spec->min0_str_col_idx, false)) {
            return 1;
        }
        if (spec->min1_str_col_idx != kNoCol && !update_min_col(spec->min1_str_col_idx, true)) {
            return 1;
        }

        // Bind & aggregate optional COUNT(DISTINCT fixed_col)
        if (spec->distinct_col_idx != kNoCol) {
            SparseFixedDev dist_dev{};
            if (!res.BindFixed(th, rc, spec->distinct_col_idx, rg_idx, rg_start, rg_count, ba,
                               stream, dist_dev)) {
                return 1;
            }
            int64_t *d_dvals = ba.Alloc<int64_t>(surv_cnt);
            uint8_t *d_dvalid = ba.Alloc<uint8_t>(surv_cnt);
            if (!d_dvals || !d_dvalid) return 1;
            SparseGatherFixedDistKernel<<<sgrid, 256, 0, stream>>>(
                d_surv, surv_cnt, dist_dev, d_dvals, d_dvalid);
            std::vector<uint32_t> h_sslots(surv_cnt);
            std::vector<int64_t> h_dvals(surv_cnt);
            std::vector<uint8_t> h_dvalid(surv_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_sslots.data(), d_surv_slot, size_t(surv_cnt) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_dvals.data(), d_dvals, size_t(surv_cnt) * sizeof(int64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_dvalid.data(), d_dvalid, size_t(surv_cnt), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            for (uint32_t i = 0u; i < surv_cnt; ++i) {
                if (!h_dvalid[i]) continue;
                auto it = slot_to_gid.find(h_sslots[i]);
                if (it != slot_to_gid.end()) {
                    gid_aggs[it->second].distinct_set.insert(h_dvals[i]);
                }
            }
        }
    }

    if (gid_aggs.empty()) return 0;

    std::vector<size_t> order(gid_aggs.size());
    for (size_t i = 0u; i < gid_aggs.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (gid_aggs[a].count != gid_aggs[b].count) return gid_aggs[a].count > gid_aggs[b].count;
        if (gid_keys[a].is_null != gid_keys[b].is_null) return !gid_keys[a].is_null;
        return gid_keys[a].bytes < gid_keys[b].bytes;
    });

    const size_t take = std::min<size_t>(spec->window, order.size());
    for (size_t i = 0u; i < take; ++i) {
        const size_t g = order[i];
        const auto &k = gid_keys[g];
        const auto &a = gid_aggs[g];
        const uint8_t *kp =
            (!k.is_null && !k.bytes.empty())
                ? reinterpret_cast<const uint8_t *>(k.bytes.data())
                : nullptr;
        const uint32_t kl = k.is_null ? 0u : static_cast<uint32_t>(k.bytes.size());
        const uint8_t *m0p =
            (!a.min0_null && !a.min0.empty())
                ? reinterpret_cast<const uint8_t *>(a.min0.data())
                : nullptr;
        const uint32_t m0l = a.min0_null ? 0u : static_cast<uint32_t>(a.min0.size());
        const uint8_t *m1p =
            (!a.min1_null && !a.min1.empty())
                ? reinterpret_cast<const uint8_t *>(a.min1.data())
                : nullptr;
        const uint32_t m1l = a.min1_null ? 0u : static_cast<uint32_t>(a.min1.size());
        if (emit(user_ctx, kp, kl, k.is_null ? 1 : 0, m0p, m0l, a.min0_null ? 1 : 0, m1p, m1l,
                 a.min1_null ? 1 : 0, a.count,
                 static_cast<uint64_t>(a.distinct_set.size())) != 0) {
            return -1;
        }
    }
    return 0;
}

int ResSparseFilteredTopN(const ResFilteredTopNSpec *spec,
                          const uint32_t *rg_ids, uint32_t num_rgs,
                          uint32_t *out_row_ids, uint32_t *out_count,
                          uint32_t emit_str_col_idx, ResTopNStrEmitFn str_emit, void *str_ctx) {
    if (!spec || !out_count || !spec->row_count || spec->row_count > (1ULL << 30)) return -1;
    *out_count = 0u;
    if (spec->num_preds > 4u || spec->num_order_keys < 1u || spec->num_order_keys > 2u ||
        spec->window == 0u || spec->window > 1024u) {
        return 1;
    }
    if (spec->like_col_idx != kNoCol && spec->like_len > 64u) return 1;
    if (spec->like_col_idx != kNoCol && spec->like_len > 0u && !spec->like_lit) return -1;
    if (num_rgs == 0u) return 0;
    if (!rg_ids) return -1;
    if (spec->like_col_idx != kNoCol && spec->like_len == 0u && spec->like_negate) return 0;

    const uint64_t th = spec->table_hash;
    const uint64_t rc = spec->row_count;
    std::vector<uint32_t> probe_cols;
    for (uint32_t p = 0u; p < spec->num_preds; ++p) probe_cols.push_back(spec->preds[p].col_idx);
    if (spec->nonempty_str_col_idx != kNoCol) probe_cols.push_back(spec->nonempty_str_col_idx);
    if (spec->like_col_idx != kNoCol) probe_cols.push_back(spec->like_col_idx);
    for (uint32_t k = 0u; k < spec->num_order_keys; ++k) probe_cols.push_back(spec->order_col_idx[k]);
    if (emit_str_col_idx != kNoCol) probe_cols.push_back(emit_str_col_idx);

    uint64_t h_lm[256]{};
    if (spec->like_col_idx != kNoCol) {
        BuildShiftAndMask64(spec->like_lit, spec->like_len, false, h_lm);
    }

    struct GlobalWin {
        uint32_t rg_idx = 0u;
        uint32_t local_row = 0u;
        uint32_t abs_row = 0u;
        uint64_t rg_start = 0ULL;
        uint32_t rg_count = 0u;
        uint8_t v0 = 0u;
        int64_t ik0 = 0LL;
        std::string sk0;
        uint8_t v1 = 0u;
        int64_t ik1 = 0LL;
        std::string sk1;
    };

    const int32_t desc0 = spec->order_desc[0];
    const int32_t desc1 = (spec->num_order_keys == 2u) ? spec->order_desc[1] : 0;
    const bool is_str0 = (spec->order_is_str[0] != 0);
    const bool has_k1 = (spec->num_order_keys == 2u);
    const bool is_str1 = (has_k1 && spec->order_is_str[1] != 0);

    auto win_cmp = [&](const GlobalWin &a, const GlobalWin &b) {
        if (a.v0 != b.v0) return a.v0 > b.v0; // NULLS LAST
        if (a.v0) {
            if (!is_str0) {
                if (a.ik0 != b.ik0) return desc0 ? (a.ik0 > b.ik0) : (a.ik0 < b.ik0);
            } else {
                if (a.sk0 != b.sk0) return desc0 ? (a.sk0 > b.sk0) : (a.sk0 < b.sk0);
            }
        }
        if (has_k1) {
            if (a.v1 != b.v1) return a.v1 > b.v1;
            if (a.v1) {
                if (!is_str1) {
                    if (a.ik1 != b.ik1) return desc1 ? (a.ik1 > b.ik1) : (a.ik1 < b.ik1);
                } else {
                    if (a.sk1 != b.sk1) return desc1 ? (a.sk1 > b.sk1) : (a.sk1 < b.sk1);
                }
            }
        }
        return a.abs_row < b.abs_row;
    };

    std::vector<GlobalWin> winners;
    winners.reserve(spec->window * 2u);

    auto &sc = Scratch();
    std::lock_guard<std::mutex> lk(sc.mu);
    ScopedTempGpuBuf str_meta_buf, str_pay_buf;

    for (uint32_t r = 0u; r < num_rgs; ++r) {
        const uint32_t rg_idx = rg_ids[r];
        RgFixedResolver res;
        uint64_t rg_start = 0ULL;
        uint32_t rg_count = 0u;
        if (!res.ResolveRgBounds(th, rc, rg_idx, probe_cols, rg_start, rg_count)) return 1;
        if (rg_count == 0u) continue;

        const uint32_t max_fixed = spec->num_preds + spec->num_order_keys;
        const size_t per_fixed = Align256(size_t(rg_count) * 8u) + Align256(size_t(rg_count));
        const size_t need = size_t(max_fixed) * per_fixed +
                            Align256(size_t(rg_count) * sizeof(uint32_t)) +
                            Align256(size_t(rg_count) * sizeof(SparseTopNFixedRow)) +
                            Align256(size_t(rg_count) * sizeof(SparseTopNStrRow)) + 8192u;
        if (!sc.Ensure(need)) return 1;
        hipStream_t stream = sc.stream;
        BumpAlloc ba(sc.d_base, sc.d_cap);

        uint64_t *d_lm = ba.Alloc<uint64_t>(256u);
        uint32_t *d_surv = ba.Alloc<uint32_t>(rg_count);
        uint32_t *d_cnt = ba.Alloc<uint32_t>(1u);
        if (!d_lm || !d_surv || !d_cnt) return 1;

        SparseFilterPack filt{};
        filt.num_preds = spec->num_preds;
        for (uint32_t p = 0u; p < spec->num_preds; ++p) {
            SparseFixedDev fv{};
            if (!res.BindFixed(th, rc, spec->preds[p].col_idx, rg_idx, rg_start, rg_count, ba,
                               stream, fv)) {
                return 1;
            }
            filt.preds[p].d_data = fv.d_data;
            filt.preds[p].d_valid = fv.d_valid;
            filt.preds[p].width = fv.width;
            filt.preds[p].op = spec->preds[p].op;
            filt.preds[p].in_count = spec->preds[p].in_count;
            for (int k = 0; k < 8; ++k) filt.preds[p].vals[k] = spec->preds[p].vals[k];
        }
        if (spec->nonempty_str_col_idx != kNoCol &&
            !res.BindStr(th, rc, spec->nonempty_str_col_idx, rg_idx, rg_start, rg_count,
                         filt.ne_col)) {
            return 1;
        }
        if (spec->like_col_idx != kNoCol) {
            if (!res.BindStr(th, rc, spec->like_col_idx, rg_idx, rg_start, rg_count,
                             filt.like1_col)) {
                return 1;
            }
            if (hipMemcpyAsync(d_lm, h_lm, sizeof(h_lm), hipMemcpyHostToDevice, stream) !=
                hipSuccess) {
                return -1;
            }
            filt.like1_mask = d_lm;
            filt.like1_len = static_cast<int32_t>(spec->like_len);
            filt.like1_neg = spec->like_negate ? 1 : 0;
        }

        if (hipMemsetAsync(d_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
        const unsigned fgrid = std::min<unsigned>(1024u, (rg_count + 255u) / 256u);
        SparseFilterCompactKernel<<<fgrid, 256, 0, stream>>>(rg_count, filt, d_surv, d_cnt);
        uint32_t surv_cnt = 0u;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&surv_cnt, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (surv_cnt == 0u) continue;

        SparseFixedDev ord1_f{};
        SparseStrDev ord1_s{};
        if (has_k1) {
            if (!is_str1) {
                if (!res.BindFixed(th, rc, spec->order_col_idx[1], rg_idx, rg_start, rg_count, ba,
                                   stream, ord1_f)) {
                    return 1;
                }
            } else {
                if (!res.BindStr(th, rc, spec->order_col_idx[1], rg_idx, rg_start, rg_count,
                                 ord1_s)) {
                    return 1;
                }
            }
        }

        const unsigned sgrid = std::min<unsigned>(1024u, (surv_cnt + 255u) / 256u);
        if (!is_str0) {
            SparseFixedDev ord0_f{};
            if (!res.BindFixed(th, rc, spec->order_col_idx[0], rg_idx, rg_start, rg_count, ba,
                               stream, ord0_f)) {
                return 1;
            }
            SparseTopNFixedRow *d_rows = ba.Alloc<SparseTopNFixedRow>(surv_cnt);
            if (!d_rows) return 1;
            SparseTopNGatherFixedKernel<<<sgrid, 256, 0, stream>>>(
                d_surv, surv_cnt, ord0_f, (has_k1 && !is_str1) ? 1 : 0, ord1_f, d_rows);
            std::vector<SparseTopNFixedRow> h_rows(surv_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_rows.data(), d_rows, size_t(surv_cnt) * sizeof(SparseTopNFixedRow),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            auto rcmp = [&](const SparseTopNFixedRow &a, const SparseTopNFixedRow &b) {
                if (a.v0 != b.v0) return a.v0 > b.v0;
                if (a.v0 && a.k0 != b.k0) return desc0 ? (a.k0 > b.k0) : (a.k0 < b.k0);
                if (has_k1 && !is_str1) {
                    if (a.v1 != b.v1) return a.v1 > b.v1;
                    if (a.v1 && a.k1 != b.k1) return desc1 ? (a.k1 > b.k1) : (a.k1 < b.k1);
                }
                return a.local_row < b.local_row;
            };
            std::sort(h_rows.begin(), h_rows.end(), rcmp);
            uint32_t keep = std::min<uint32_t>(spec->window, surv_cnt);
            if (is_str1 && keep < surv_cnt) {
                // Keep all boundary ties on primary key before resolving string secondary key.
                const auto &kth = h_rows[keep - 1u];
                while (keep < surv_cnt && h_rows[keep].v0 == kth.v0 &&
                       (!kth.v0 || h_rows[keep].k0 == kth.k0)) {
                    ++keep;
                }
            }
            std::vector<std::vector<uint8_t>> s1_b;
            std::vector<uint8_t> s1_n;
            if (is_str1) {
                std::vector<uint32_t> lrs(keep);
                for (uint32_t i = 0u; i < keep; ++i) lrs[i] = h_rows[i].local_row;
                if (!FetchSparseStrings(ord1_s, lrs, stream, str_meta_buf, str_pay_buf, s1_b,
                                        s1_n)) {
                    return -1;
                }
            }
            for (uint32_t i = 0u; i < keep; ++i) {
                GlobalWin w;
                w.rg_idx = rg_idx;
                w.local_row = h_rows[i].local_row;
                w.abs_row = static_cast<uint32_t>(rg_start + h_rows[i].local_row);
                w.rg_start = rg_start;
                w.rg_count = rg_count;
                w.v0 = h_rows[i].v0;
                w.ik0 = h_rows[i].k0;
                if (has_k1) {
                    if (!is_str1) {
                        w.v1 = h_rows[i].v1;
                        w.ik1 = h_rows[i].k1;
                    } else {
                        w.v1 = s1_n[i] ? 0u : 1u;
                        if (w.v1 && !s1_b[i].empty()) {
                            w.sk1.assign(reinterpret_cast<const char *>(s1_b[i].data()),
                                         s1_b[i].size());
                        }
                    }
                }
                winners.push_back(std::move(w));
            }
        } else {
            SparseStrDev ord0_s{};
            if (!res.BindStr(th, rc, spec->order_col_idx[0], rg_idx, rg_start, rg_count, ord0_s)) {
                return 1;
            }
            SparseTopNStrRow *d_rows = ba.Alloc<SparseTopNStrRow>(surv_cnt);
            if (!d_rows) return 1;
            SparseTopNGatherStrKernel<<<sgrid, 256, 0, stream>>>(
                d_surv, surv_cnt, ord0_s, (has_k1 && !is_str1) ? 1 : 0, ord1_f, d_rows);
            std::vector<SparseTopNStrRow> h_rows(surv_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_rows.data(), d_rows, size_t(surv_cnt) * sizeof(SparseTopNStrRow),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            std::sort(h_rows.begin(), h_rows.end(), [&](const SparseTopNStrRow &a,
                                                        const SparseTopNStrRow &b) {
                if (a.is_null0 != b.is_null0) return a.is_null0 < b.is_null0;
                if (!a.is_null0 && a.pfx0 != b.pfx0) {
                    return desc0 ? (a.pfx0 > b.pfx0) : (a.pfx0 < b.pfx0);
                }
                return a.local_row < b.local_row;
            });
            uint32_t keep = std::min<uint32_t>(spec->window, surv_cnt);
            if (keep < surv_cnt) {
                const auto &kth = h_rows[keep - 1u];
                while (keep < surv_cnt && h_rows[keep].is_null0 == kth.is_null0 &&
                       (kth.is_null0 || h_rows[keep].pfx0 == kth.pfx0)) {
                    ++keep;
                }
            }
            std::vector<uint32_t> lrs(keep);
            for (uint32_t i = 0u; i < keep; ++i) lrs[i] = h_rows[i].local_row;
            std::vector<std::vector<uint8_t>> s0_b, s1_b;
            std::vector<uint8_t> s0_n, s1_n;
            if (!FetchSparseStrings(ord0_s, lrs, stream, str_meta_buf, str_pay_buf, s0_b, s0_n)) {
                return -1;
            }
            if (is_str1 &&
                !FetchSparseStrings(ord1_s, lrs, stream, str_meta_buf, str_pay_buf, s1_b, s1_n)) {
                return -1;
            }
            for (uint32_t i = 0u; i < keep; ++i) {
                GlobalWin w;
                w.rg_idx = rg_idx;
                w.local_row = h_rows[i].local_row;
                w.abs_row = static_cast<uint32_t>(rg_start + h_rows[i].local_row);
                w.rg_start = rg_start;
                w.rg_count = rg_count;
                w.v0 = s0_n[i] ? 0u : 1u;
                if (w.v0 && !s0_b[i].empty()) {
                    w.sk0.assign(reinterpret_cast<const char *>(s0_b[i].data()), s0_b[i].size());
                }
                if (has_k1) {
                    if (!is_str1) {
                        w.v1 = h_rows[i].v1;
                        w.ik1 = h_rows[i].k1;
                    } else {
                        w.v1 = s1_n[i] ? 0u : 1u;
                        if (w.v1 && !s1_b[i].empty()) {
                            w.sk1.assign(reinterpret_cast<const char *>(s1_b[i].data()),
                                         s1_b[i].size());
                        }
                    }
                }
                winners.push_back(std::move(w));
            }
        }

        if (winners.size() > spec->window) {
            std::partial_sort(winners.begin(), winners.begin() + spec->window, winners.end(),
                              win_cmp);
            winners.resize(spec->window);
        }
    }

    if (winners.empty()) return 0;
    std::sort(winners.begin(), winners.end(), win_cmp);
    const uint32_t take = std::min<uint32_t>(spec->window, static_cast<uint32_t>(winners.size()));
    for (uint32_t i = 0u; i < take; ++i) {
        if (out_row_ids) out_row_ids[i] = winners[i].abs_row;
    }
    *out_count = take;

    if (emit_str_col_idx != kNoCol && str_emit != nullptr) {
        hipStream_t stream = sc.stream;
        // Group winning indices by rg_idx to minimize slice lookups & kernel launches
        std::unordered_map<uint32_t, std::vector<uint32_t>> by_rg;
        for (uint32_t i = 0u; i < take; ++i) by_rg[winners[i].rg_idx].push_back(i);
        std::vector<std::vector<uint8_t>> estrs(take);
        std::vector<uint8_t> enulls(take, 1u);
        for (const auto &kv : by_rg) {
            const uint32_t rg_idx = kv.first;
            const auto &idxs = kv.second;
            const GlobalWin &rep = winners[idxs[0]];
            RgFixedResolver eres;
            SparseStrDev em_dev{};
            if (!eres.BindStr(th, rc, emit_str_col_idx, rg_idx, rep.rg_start, rep.rg_count,
                              em_dev)) {
                return 1;
            }
            std::vector<uint32_t> lrs(idxs.size());
            for (size_t j = 0u; j < idxs.size(); ++j) lrs[j] = winners[idxs[j]].local_row;
            std::vector<std::vector<uint8_t>> s_b;
            std::vector<uint8_t> s_n;
            if (!FetchSparseStrings(em_dev, lrs, stream, str_meta_buf, str_pay_buf, s_b, s_n)) {
                return -1;
            }
            for (size_t j = 0u; j < idxs.size(); ++j) {
                estrs[idxs[j]] = std::move(s_b[j]);
                enulls[idxs[j]] = s_n[j];
            }
        }
        for (uint32_t i = 0u; i < take; ++i) {
            const uint8_t *p = (!enulls[i] && !estrs[i].empty()) ? estrs[i].data() : nullptr;
            const uint32_t l = enulls[i] ? 0u : static_cast<uint32_t>(estrs[i].size());
            if (str_emit(str_ctx, winners[i].abs_row, p, l, enulls[i] ? 1 : 0) != 0) return -1;
        }
    }
    return 0;
}

} // namespace tqex_gpu_store_internal
