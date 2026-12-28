// SPDX-License-Identifier: Apache-2.0
// Interval cast diagnostics are licensed under LicenseRef-MITNAR-1.0.
// Pure native GPU Extended Expression Operators:
//   1. `tenzza_expr_eval_in_list`: Large-list `col [NOT] IN (list_col)` with exact
//      SQL 3-valued NULL & DuckDB 1.3.0 total-order float (NaN == NaN, -0.0 == +0.0)
//      semantics across fixed-width, INT128, and FLAT/compressed VARCHAR columns.
//   2. `tenzza_expr_eval_strftime`: 2-pass GPU byte-synthesizing `STRFTIME(DATE|TIMESTAMP, fmt)`
//      producing FLAT VARCHAR with fail-closed specifier validation.
//   3. `tenzza_expr_eval_try_cast_varchar`: GPU `TRY_CAST(VARCHAR AS target)` supporting
//      FLAT, VARCHAR_NATIVE_REF (LocalDict/FSST/Uncomp/Flat), and VARCHAR_DICT_REF inputs
//      across integers, floats, bool, DATE, TIMESTAMP, and DECIMAL64.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "expr/expr_in_list_kernels.hpp"
#define TENZZA_EXPR_FAST_ONLY_STRFTIME 1
#include "expr/expr_fast_kernels.hpp"
#undef TENZZA_EXPR_FAST_ONLY_STRFTIME
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::expr::ext {
namespace {

using namespace tenzza::expr::ext::in_list_detail;

constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddOverflow(size_t a, size_t b, size_t *out) {
    if (b > (std::numeric_limits<size_t>::max() - a)) return true;
    *out = a + b;
    return false;
}

inline bool AddAlignedBytes(size_t &total, size_t raw) {
    const size_t eff = (raw == 0u) ? kScratchAlign : raw;
    if (eff > std::numeric_limits<size_t>::max() - (kScratchAlign - 1u)) return false;
    return !AddOverflow(total, AlignUp(eff), &total);
}

inline bool AddAlignedCount(size_t &total, size_t count, size_t elem_size) {
    size_t raw = 0u;
    if (MulOverflow(count, elem_size, &raw)) return false;
    return AddAlignedBytes(total, raw);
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

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

using tenzza::runtime::DefaultStreamFence;

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;

    BumpAlloc(uint8_t *ptr, size_t capacity) : base(ptr), cap(capacity), off(0u) {}

    void *AllocBytes(size_t bytes) {
        const size_t aligned = AlignUp(bytes == 0u ? kScratchAlign : bytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }

    template <typename T>
    T *Alloc(size_t count) {
        size_t bytes = 0u;
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr : static_cast<T *>(AllocBytes(bytes));
    }
};

struct VarcharDictInMeta {
    bool eligible = false;
    uint8_t is_global_dict = 0u;
    uint32_t total_entries = 0u;
    std::vector<uint32_t> h_seg_entry_base;
};

inline int32_t ResolveVarcharSrc(const TenzzaColumnView &v, int32_t device_id,
                                 std::vector<std::shared_ptr<void>> &pins, VarcharSrcDev &out,
                                 VarcharDictInMeta *dict_meta = nullptr,
                                 bool allow_transient_dict = false) {
    out = VarcharSrcDev{};
    if (dict_meta != nullptr) *dict_meta = VarcharDictInMeta{};
    if (v.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        if (v.row_count > 0ULL && (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        out.is_flex = 0;
        out.flat_data = static_cast<const uint8_t *>(v.d_data);
        out.flat_offsets = v.d_offs;
        out.flat_lengths = v.d_lens;
        out.flat_valid_bits = v.d_valid_bits;
        out.flat_byte_count = v.byte_count;
        return TENZZA_EXPR_OK;
    }
    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        if (v.row_count == 0ULL) {
            out.is_flex = 0;
            return TENZZA_EXPR_OK;
        }
        if (device_id != 0) return TENZZA_EXPR_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : v.row_count;
        TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry) return TENZZA_EXPR_ERR_INVALID_ARG;
        auto flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get());
        if (flex.kind == 0) return TENZZA_EXPR_ERR_UNSUPPORTED;
        if (dict_meta != nullptr) {
            if (flex.kind == 2 && entry->vdict) {
                const uint64_t ents = static_cast<uint64_t>(entry->vdict->num_unique) + 1ULL;
                if (ents > 0ULL && ents < v.row_count && ents <= (1ULL << 25)) {
                    dict_meta->eligible = true;
                    dict_meta->is_global_dict = 1u;
                    dict_meta->total_entries = static_cast<uint32_t>(ents);
                }
            } else if (flex.kind == 1 && entry->vnative && entry->vnative->num_segs > 0u &&
                       entry->vnative->h_segs.size() == entry->vnative->num_segs) {
                uint64_t total_ents = 0ULL;
                bool all_ld = true;
                for (const auto &seg : entry->vnative->h_segs) {
                    if (!tenzza::storage::IsDecodableDictSeg(
                            seg, entry->vnative->d_fsst_syms, entry->vnative->d_fsst_slens, true)) {
                        all_ld = false;
                        break;
                    }
                    total_ents += static_cast<uint64_t>(seg.num_entries);
                    if (total_ents > (1ULL << 25)) {
                        all_ld = false;
                        break;
                    }
                }
                if (all_ld && total_ents > 0ULL && total_ents < v.row_count) {
                    dict_meta->h_seg_entry_base.resize(entry->vnative->num_segs + 1u, 0u);
                    uint32_t acc = 0u;
                    for (uint32_t i = 0u; i < entry->vnative->num_segs; ++i) {
                        dict_meta->h_seg_entry_base[i] = acc;
                        acc += entry->vnative->h_segs[i].num_entries;
                    }
                    dict_meta->h_seg_entry_base[entry->vnative->num_segs] = acc;
                    dict_meta->eligible = true;
                    dict_meta->is_global_dict = 0u;
                    dict_meta->total_entries = acc;
                }
            }
        }
        pins.push_back(std::move(entry));
        out.is_flex = 1;
        out.flex = flex;
        return TENZZA_EXPR_OK;
    }
    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (v.row_count == 0ULL) {
            out.is_flex = 0;
            return TENZZA_EXPR_OK;
        }
        if (!v.d_dict_codes) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (v.dict_cardinality > 0u &&
            (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        out.is_flex = 2;
        out.flat_data = static_cast<const uint8_t *>(v.d_data);
        out.flat_offsets = v.d_offs;
        out.flat_lengths = v.d_lens;
        out.flat_valid_bits = v.d_valid_bits;
        out.flat_byte_count = v.byte_count;
        out.tdict_codes = v.d_dict_codes;
        out.tdict_valid_bits = v.d_dict_valid_bits;
        out.tdict_indexed_row_ids = v.d_indexed_row_ids;
        out.tdict_cardinality = v.dict_cardinality;
        if (allow_transient_dict && dict_meta != nullptr && v.dict_cardinality > 0u &&
            static_cast<uint64_t>(v.dict_cardinality) < v.row_count &&
            v.dict_cardinality <= (1u << 25u)) {
            dict_meta->eligible = true;
            dict_meta->is_global_dict = 2u;
            dict_meta->total_entries = v.dict_cardinality;
        }
        return TENZZA_EXPR_OK;
    }
    return TENZZA_EXPR_ERR_UNSUPPORTED;
}


int32_t DispatchEmptyInList(uint64_t row_count, uint8_t eff_list_has_null, uint8_t is_not_in,
                            TenzzaColumnView *dst_out, int32_t device_id) {
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
    if (!sc) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    const uint8_t val = (eff_list_has_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
    const uint8_t vf = (eff_list_has_null != 0u) ? 0u : 1u;
    FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
        row_count, val, vf, static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits);
    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    dst_out->row_count = row_count;
    dst_out->has_nulls = (eff_list_has_null != 0u) ? 1u : 0u;
    return TENZZA_EXPR_OK;
}

// ===========================================================================
// 2. GPU `STRFTIME(DATE|TIMESTAMP, fmt_utf8)` (kernels in expr_fast_kernels.hpp)
// ===========================================================================
using tenzza::expr::strftime::CompileStrftimeFormat;
using tenzza::expr::strftime::StrftimeConstWidthKernel;
using tenzza::expr::strftime::StrftimePass1Kernel;
using tenzza::expr::strftime::StrftimePass2Kernel;
using tenzza::expr::strftime::StrftimeProg;

} // namespace
} // namespace tenzza::expr::ext

// ===========================================================================
// Pure-C Exported Entrypoints
// ===========================================================================

extern "C" int32_t tenzza_expr_eval_in_list(const TenzzaColumnView *col,
                                             const TenzzaColumnView *list_col,
                                             uint8_t list_has_null, uint8_t is_not_in,
                                             TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::expr::ext;
    using namespace tenzza::expr::ext::in_list_detail;

    if (!col || !dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (dst_out->dtype != TENZZA_DTYPE_BOOL) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (!tenzza::expr::IsValidDType(static_cast<uint8_t>(col->dtype))) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    const uint64_t row_count = col->row_count;
    if (dst_out->row_count != 0ULL && dst_out->row_count != row_count) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (row_count > 0ULL && !dst_out->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;

    TenzzaColumnView list_flat_storage{};
    std::shared_ptr<TenzzaColumnView> list_flat_pin;
    if (list_col != nullptr) {
        if (list_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            if (list_col->dtype != col->dtype || list_col->dtype != TENZZA_DTYPE_VARCHAR) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            if (list_col->row_count > 0ULL) {
                const int32_t drc_list = ValidateDevice(device_id);
                if (drc_list != TENZZA_EXPR_OK) return drc_list;
                const int32_t mrc =
                    tenzza_dict_materialize_flat(list_col, &list_flat_storage, device_id);
                if (mrc != TENZZA_EXPR_OK) return mrc;
                list_flat_pin.reset(
                    new TenzzaColumnView(list_flat_storage),
                    [device_id](TenzzaColumnView *p) {
                        if (!p) return;
                        if (p->d_data) (void)tenzza_device_free(p->d_data, device_id);
                        if (p->d_offs) (void)tenzza_device_free(p->d_offs, device_id);
                        if (p->d_lens) (void)tenzza_device_free(p->d_lens, device_id);
                        if (p->d_valid_bits) (void)tenzza_device_free(p->d_valid_bits, device_id);
                        delete p;
                    });
                list_col = list_flat_pin.get();
            } else {
                list_flat_storage = TenzzaColumnView{};
                list_flat_storage.dtype = TENZZA_DTYPE_VARCHAR;
                list_flat_storage.storage_kind = TENZZA_STORAGE_FLAT;
                list_col = &list_flat_storage;
            }
        }
        if (list_col->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;
        if (list_col->dtype != col->dtype) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (list_col->row_count > 0ULL) {
            if (list_col->dtype == TENZZA_DTYPE_VARCHAR) {
                if (!list_col->d_offs || (list_col->byte_count > 0ULL && !list_col->d_data)) {
                    return TENZZA_EXPR_ERR_INVALID_ARG;
                }
            } else if (!list_col->d_data) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
        }
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_EXPR_OK) return dev_rc;

    if (row_count == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        return TENZZA_EXPR_OK;
    }

    const uint64_t list_count = (list_col != nullptr) ? list_col->row_count : 0ULL;
    if (list_count == 0ULL) {
        return DispatchEmptyInList(row_count, list_has_null != 0u ? 1u : 0u, is_not_in, dst_out,
                                   device_id);
    }
    if (list_count >= kMaxU32) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;

    // --- Path C: VARCHAR IN / NOT IN ---
    if (col->dtype == TENZZA_DTYPE_VARCHAR) {
        std::vector<std::shared_ptr<void>> pins;
        VarcharSrcDev col_src{};
        VarcharDictInMeta dict_meta{};
        const int32_t rrc = ResolveVarcharSrc(*col, device_id, pins, col_src, &dict_meta, true);
        if (rrc != TENZZA_EXPR_OK) return rrc;

        size_t cap_min = 0u;
        if (MulOverflow(static_cast<size_t>(list_count), 2u, &cap_min)) {
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        const size_t cap = NextPow2(cap_min);
        size_t need = 0u;
        if (!AddAlignedCount(need, cap, sizeof(uint32_t)) ||
            !AddAlignedCount(need, cap, sizeof(uint64_t)) ||
            !AddAlignedBytes(need, sizeof(uint32_t) * 4u) ||
            (dict_meta.eligible &&
             (!AddAlignedCount(need, dict_meta.total_entries, sizeof(uint8_t)) ||
              (!dict_meta.is_global_dict &&
               !AddAlignedCount(need, dict_meta.h_seg_entry_base.size(), sizeof(uint32_t)))))) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }

        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_ht_idx = ba.Alloc<uint32_t>(cap);
        uint64_t *d_ht_hash = ba.Alloc<uint64_t>(cap);
        uint32_t *d_meta = ba.Alloc<uint32_t>(4u);
        uint8_t *d_entry_res = dict_meta.eligible ? ba.Alloc<uint8_t>(dict_meta.total_entries) : nullptr;
        uint32_t *d_seg_base = (dict_meta.eligible && !dict_meta.is_global_dict)
                                   ? ba.Alloc<uint32_t>(dict_meta.h_seg_entry_base.size())
                                   : nullptr;
        if (!d_ht_idx || !d_ht_hash || !d_meta || (dict_meta.eligible && !d_entry_res) ||
            (dict_meta.eligible && !dict_meta.is_global_dict && !d_seg_base)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }

        if (HipFail(hipMemsetAsync(d_ht_idx, 0, cap * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_meta, 0, sizeof(uint32_t) * 4u, stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }

        BuildVarcharInHashKernel<<<GridBlocksFor(list_count), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(list_col->d_data), list_col->d_offs, list_col->d_lens,
            list_col->d_valid_bits, list_count, d_ht_idx, d_ht_hash, cap - 1u, d_meta);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        auto *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        const uint8_t eff_null = (list_has_null != 0u || h_meta[0] != 0u) ? 1u : 0u;
        const uint32_t num_non_null = h_meta[1];
        if (num_non_null == 0u) {
            const uint8_t val = (eff_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
            const uint8_t vf = (eff_null != 0u) ? 0u : 1u;
            FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                row_count, val, vf, static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits);
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            dst_out->row_count = row_count;
            dst_out->has_nulls = eff_null;
            return TENZZA_EXPR_OK;
        }

        if (dict_meta.eligible) {
            if (d_seg_base != nullptr &&
                HipFail(hipMemcpyAsync(d_seg_base, dict_meta.h_seg_entry_base.data(),
                                       dict_meta.h_seg_entry_base.size() * sizeof(uint32_t),
                                       hipMemcpyHostToDevice, stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            EvalDictEntriesInListKernel<<<GridBlocksFor(dict_meta.total_entries), kBlockThreads, 0,
                                          stream>>>(
                col_src, dict_meta.is_global_dict, dict_meta.total_entries, d_seg_base,
                static_cast<const uint8_t *>(list_col->d_data), list_col->d_offs, list_col->d_lens,
                d_ht_idx, d_ht_hash, cap - 1u, d_entry_res);
            BroadcastDictInListKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                col_src, dict_meta.is_global_dict, dict_meta.total_entries, d_seg_base, d_entry_res,
                row_count, eff_null, is_not_in, static_cast<uint8_t *>(dst_out->d_data),
                dst_out->d_valid_bits, &d_meta[2]);
        } else {
            EvalVarcharInListKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                col_src, row_count, static_cast<const uint8_t *>(list_col->d_data), list_col->d_offs,
                list_col->d_lens, d_ht_idx, d_ht_hash, cap - 1u, eff_null, is_not_in,
                static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits, &d_meta[2]);
        }
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        if (HipFail(hipMemcpyAsync(&h_meta[2], &d_meta[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        dst_out->row_count = row_count;
        dst_out->has_nulls = (h_meta[2] != 0u) ? 1u : 0u;
        return TENZZA_EXPR_OK;
    }

    // --- Path B: I128 IN / NOT IN ---
    if (col->dtype == TENZZA_DTYPE_I128) {
        if (col->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;
        if (!col->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;

        size_t cap_min = 0u;
        if (MulOverflow(static_cast<size_t>(list_count), 2u, &cap_min)) {
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        const size_t cap = NextPow2(cap_min);
        size_t need = 0u;
        if (!AddAlignedCount(need, cap, sizeof(uint32_t)) ||
            !AddAlignedBytes(need, sizeof(uint32_t) * 4u)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }

        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_ht_idx = ba.Alloc<uint32_t>(cap);
        uint32_t *d_meta = ba.Alloc<uint32_t>(4u);
        if (!d_ht_idx || !d_meta) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_ht_idx, 0, cap * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_meta, 0, sizeof(uint32_t) * 4u, stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }

        BuildI128InHashKernel<<<GridBlocksFor(list_count), kBlockThreads, 0, stream>>>(
            static_cast<const TenzzaI128 *>(list_col->d_data), list_col->d_valid_bits, list_count,
            d_ht_idx, cap - 1u, d_meta);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        auto *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        const uint8_t eff_null = (list_has_null != 0u || h_meta[0] != 0u) ? 1u : 0u;
        if (h_meta[1] == 0u) {
            const uint8_t val = (eff_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
            const uint8_t vf = (eff_null != 0u) ? 0u : 1u;
            FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                row_count, val, vf, static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits);
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            dst_out->row_count = row_count;
            dst_out->has_nulls = eff_null;
            return TENZZA_EXPR_OK;
        }

        EvalI128InListKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
            static_cast<const TenzzaI128 *>(col->d_data), col->d_valid_bits, row_count,
            static_cast<const TenzzaI128 *>(list_col->d_data), d_ht_idx, cap - 1u, eff_null,
            is_not_in, static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits, &d_meta[2]);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        if (HipFail(hipMemcpyAsync(&h_meta[2], &d_meta[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        dst_out->row_count = row_count;
        dst_out->has_nulls = (h_meta[2] != 0u) ? 1u : 0u;
        return TENZZA_EXPR_OK;
    }

    // --- Path A: Fixed-width 64-bit types (BOOL, I8..I64, U8..U64, F32, F64) ---
    std::vector<std::shared_ptr<void>> pins;
    tenzza::expr::ExprDeviceCol col_dc{};
    const int32_t rrc = tenzza::expr::ResolveDeviceCol(*col, row_count, device_id, pins, col_dc);
    if (rrc != TENZZA_EXPR_OK) return rrc;
    if (col->storage_kind == TENZZA_STORAGE_FLAT && !col->d_data) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    const tenzza::expr::ExprDeviceCol list_dc = tenzza::expr::MakeDeviceCol(*list_col);

    size_t sort_temp = 0u;
    int key_sel = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer(
            nullptr, sort_temp, static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            key_sel, static_cast<size_t>(list_count), false, 0u, 64u, nullptr))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    const size_t sort_temp_alloc = AlignUp((sort_temp == 0u ? kScratchAlign : sort_temp) + 4096u);

    size_t need = 0u;
    if (!AddAlignedCount(need, static_cast<size_t>(list_count), sizeof(uint64_t)) ||
        !AddAlignedCount(need, static_cast<size_t>(list_count), sizeof(uint64_t)) ||
        !AddAlignedBytes(need, sort_temp_alloc) ||
        !AddAlignedBytes(need, sizeof(uint32_t) * 4u)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint64_t *d_raw_keys = ba.Alloc<uint64_t>(static_cast<size_t>(list_count));
    uint64_t *d_sorted_keys = ba.Alloc<uint64_t>(static_cast<size_t>(list_count));
    void *d_sort_temp = ba.AllocBytes(sort_temp_alloc);
    uint32_t *d_meta = ba.Alloc<uint32_t>(4u);
    if (!d_raw_keys || !d_sorted_keys || !d_sort_temp || !d_meta) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(uint32_t) * 4u, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    ExtractFixedListKeysKernel<<<GridBlocksFor(list_count), kBlockThreads, 0, stream>>>(
        list_dc, list_count, d_raw_keys, d_meta);
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    auto *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const uint8_t eff_null = (list_has_null != 0u || h_meta[0] != 0u) ? 1u : 0u;
    const uint32_t num_non_null = h_meta[1];
    if (num_non_null == 0u) {
        const uint8_t val = (eff_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
        const uint8_t vf = (eff_null != 0u) ? 0u : 1u;
        FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
            row_count, val, vf, static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits);
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        dst_out->row_count = row_count;
        dst_out->has_nulls = eff_null;
        return TENZZA_EXPR_OK;
    }

    size_t exec_temp = sort_temp_alloc;
    key_sel = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer(
            d_sort_temp, exec_temp, d_raw_keys, d_sorted_keys, key_sel,
            static_cast<size_t>(num_non_null), false, 0u, 64u, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    const uint64_t *d_final_keys = (key_sel == 0) ? d_raw_keys : d_sorted_keys;

    EvalFixedInListKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
        col_dc, row_count, d_final_keys, num_non_null, eff_null, is_not_in,
        static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits, &d_meta[2]);
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    if (HipFail(hipMemcpyAsync(&h_meta[2], &d_meta[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    dst_out->row_count = row_count;
    dst_out->has_nulls = (h_meta[2] != 0u) ? 1u : 0u;
    return TENZZA_EXPR_OK;
}

extern "C" int32_t tenzza_expr_eval_strftime(const TenzzaColumnView *temporal_col,
                                              const char *fmt_utf8, uint32_t fmt_len,
                                              TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::expr::ext;
    using namespace tenzza::expr::ext::in_list_detail;

    if (!temporal_col || !dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (temporal_col->dtype != TENZZA_DTYPE_I32 && temporal_col->dtype != TENZZA_DTYPE_I64) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (dst_out->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;

    StrftimeProg fmt_prog{};
    if (!CompileStrftimeFormat(fmt_utf8, fmt_len, fmt_prog)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (temporal_col->_reserved_m2 != 0ULL) {
        const uint64_t meta = temporal_col->_reserved_m2;
        fmt_prog.temporal_kind = static_cast<uint8_t>(meta & 0x0Fu);
        const bool has_tz = ((meta & 0x10ULL) != 0ULL);
        if (has_tz) {
            const uint16_t enc = static_cast<uint16_t>((meta >> 8u) & 0xFFFFu);
            const int32_t off_min = (enc == 0u) ? 0 : (static_cast<int32_t>(enc) - 1000);
            fmt_prog.tz_offset_secs = off_min * 60;
            const uint8_t tz_id = static_cast<uint8_t>((meta >> 24u) & 0xFFu);
            static const char *kTzNames[] = {
                "", "UTC", "GMT", "Etc/UTC", "Etc/GMT", "Asia/Shanghai", "Asia/Tokyo",
                "Asia/Singapore", "Asia/Kolkata", "Asia/Hong_Kong", "Asia/Seoul",
                "Asia/Taipei", "Asia/Dubai", "Asia/Bangkok"
            };
            if (tz_id < sizeof(kTzNames) / sizeof(kTzNames[0])) {
                const char *nm = kTzNames[tz_id];
                const size_t nlen = std::strlen(nm);
                if (nlen < sizeof(fmt_prog.tz_name)) {
                    std::memcpy(fmt_prog.tz_name, nm, nlen);
                    fmt_prog.tz_name_len = static_cast<uint8_t>(nlen);
                }
            }
        }
        if (fmt_prog.temporal_kind != 0u || has_tz) {
            fmt_prog.const_width = 0u;
        }
    }

    const uint64_t rows = temporal_col->row_count;
    if (dst_out->row_count != 0ULL && dst_out->row_count != rows) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (rows > 0ULL && !dst_out->d_offs) return TENZZA_EXPR_ERR_INVALID_ARG;

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_EXPR_OK) return dev_rc;

    if (rows == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->byte_count = 0ULL;
        dst_out->has_nulls = 0u;
        if (dst_out->d_offs != nullptr) {
            if (HipFail(hipMemset(dst_out->d_offs, 0, sizeof(uint32_t)))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
        }
        return TENZZA_EXPR_OK;
    }
    if (rows >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }

    std::vector<std::shared_ptr<void>> pins;
    tenzza::expr::ExprDeviceCol col_dc{};
    const int32_t rrc = tenzza::expr::ResolveDeviceCol(*temporal_col, rows, device_id, pins, col_dc);
    if (rrc != TENZZA_EXPR_OK) return rrc;
    if (temporal_col->storage_kind == TENZZA_STORAGE_FLAT && !temporal_col->d_data) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }

    const uint32_t grid = GridBlocksFor(rows);
    if (fmt_prog.const_width > 0u && dst_out->d_data != nullptr &&
        rows <= kMaxU32 / static_cast<uint64_t>(fmt_prog.const_width)) {
        const uint64_t fixed_bytes = rows * static_cast<uint64_t>(fmt_prog.const_width);
        if (fixed_bytes <= dst_out->byte_count) {
            DefaultStreamFence fence_cw;
            auto sc_cw = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                              kScratchAlign, device_id);
            if (sc_cw && sc_cw.Ensure(kScratchAlign, 64u, device_id)) {
                hipStream_t stream_cw = sc_cw.stream();
                if (fence_cw.Wait(stream_cw)) {
                    BumpAlloc ba_cw(sc_cw.d_base(), sc_cw.d_cap());
                    uint32_t *d_fb = ba_cw.Alloc<uint32_t>(2u);
                    if (d_fb && !HipFail(hipMemsetAsync(d_fb, 0, sizeof(uint32_t), stream_cw))) {
                        StrftimeConstWidthKernel<<<grid, kBlockThreads, 0, stream_cw>>>(
                            col_dc, fmt_prog, rows, dst_out->d_offs, dst_out->d_lens,
                            dst_out->d_valid_bits, static_cast<uint8_t *>(dst_out->d_data), d_fb);
                        auto *h_fb = reinterpret_cast<uint32_t *>(sc_cw.h_meta());
                        if (!HipFail(hipGetLastError()) &&
                            !HipFail(hipMemcpyAsync(h_fb, d_fb, sizeof(uint32_t),
                                                    hipMemcpyDeviceToHost, stream_cw)) &&
                            !HipFail(hipStreamSynchronize(stream_cw)) && *h_fb == 0u) {
                            dst_out->row_count = rows;
                            dst_out->byte_count = fixed_bytes;
                            dst_out->has_nulls = 0u;
                            return TENZZA_EXPR_OK;
                        }
                    }
                }
            }
        }
    }

    const size_t scan_count = static_cast<size_t>(rows) + 1u;
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_temp,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    const size_t scan_temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);

    size_t need = 0u;
    if (!AddAlignedCount(need, scan_count, sizeof(uint32_t)) ||
        !AddAlignedBytes(need, scan_temp_alloc) || !AddAlignedBytes(need, sizeof(uint32_t) * 2u) ||
        !AddAlignedBytes(need, sizeof(unsigned long long))) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_lens = ba.Alloc<uint32_t>(scan_count);
    void *d_scan_temp = ba.AllocBytes(scan_temp_alloc);
    uint32_t *d_any_null = ba.Alloc<uint32_t>(2u);
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    if (!d_lens || !d_scan_temp || !d_any_null || !d_total_bytes) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    StrftimePass1Kernel<<<grid, kBlockThreads, 0, stream>>>(
        col_dc, fmt_prog, rows, d_lens, dst_out->d_lens, dst_out->d_valid_bits, d_any_null,
        d_total_bytes);
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    struct StrftimeMetaHost {
        uint32_t any_null;
        uint32_t _pad;
        unsigned long long total_bytes;
    };
    auto *h_meta = reinterpret_cast<StrftimeMetaHost *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(&h_meta->any_null, d_any_null, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(&h_meta->total_bytes, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const uint64_t total_bytes = static_cast<uint64_t>(h_meta->total_bytes);
    if (total_bytes > kMaxU32) {
        dst_out->byte_count = total_bytes;
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }
    if (total_bytes > dst_out->byte_count || (total_bytes > 0ULL && dst_out->d_data == nullptr)) {
        dst_out->byte_count = total_bytes;
        return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
    }

    size_t exec_temp = scan_temp_alloc;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_temp, exec_temp, d_lens, dst_out->d_offs,
                                            scan_count, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (total_bytes > 0ULL) {
        StrftimePass2Kernel<<<grid, kBlockThreads, 0, stream>>>(
            col_dc, fmt_prog, rows, dst_out->d_offs, static_cast<uint8_t *>(dst_out->d_data));
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    dst_out->row_count = rows;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = (h_meta->any_null != 0u) ? 1u : 0u;
    return TENZZA_EXPR_OK;
}

extern "C" int32_t tenzza_expr_eval_try_cast_varchar(const TenzzaColumnView *str_col,
                                                      int32_t dst_dtype, int32_t decimal_width,
                                                      int32_t decimal_scale,
                                                      TenzzaColumnView *dst_out,
                                                      int32_t device_id) {
    using namespace tenzza::expr::ext;
    using namespace tenzza::expr::ext::in_list_detail;

    if (!str_col || !dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (str_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;

    const uint8_t strict_mode = ((dst_dtype & 0x100) != 0) ? 1u : 0u;
    const uint8_t is_tstz = ((dst_dtype & 0x200) != 0) ? 1u : 0u;
    const int32_t eff_kind = dst_dtype & 0xFF;
    int32_t default_tz_off_sec = 0;

    switch (eff_kind) {
    case TENZZA_TRYCAST_I8:
    case TENZZA_TRYCAST_I16:
    case TENZZA_TRYCAST_I32:
    case TENZZA_TRYCAST_I64:
    case TENZZA_TRYCAST_U8:
    case TENZZA_TRYCAST_U16:
    case TENZZA_TRYCAST_U32:
    case TENZZA_TRYCAST_U64:
    case TENZZA_TRYCAST_F32:
    case TENZZA_TRYCAST_F64:
    case TENZZA_TRYCAST_BOOL:
        if (dst_out->dtype != eff_kind) return TENZZA_EXPR_ERR_INVALID_ARG;
        break;
    case kIntervalCastKind:
        if ((dst_out->dtype != TENZZA_DTYPE_I128 && dst_out->dtype != TENZZA_DTYPE_BOOL) ||
            is_tstz || decimal_width || decimal_scale)
            return TENZZA_EXPR_ERR_INVALID_ARG;
        break;
    case 14: /* Extended TRYCAST I128 (HUGEINT / DECIMAL128; avoids collision with TIMESTAMP=12) */
        if (dst_out->dtype != TENZZA_DTYPE_I128) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (decimal_width != 0 &&
            (decimal_width < 1 || decimal_width > 38 || decimal_scale < 0 ||
             decimal_scale > decimal_width)) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        break;
    case TENZZA_TRYCAST_DATE:
        if (dst_out->dtype != TENZZA_DTYPE_I32) return TENZZA_EXPR_ERR_INVALID_ARG;
        break;
    case 15:
        if (!is_tstz) return TENZZA_EXPR_ERR_INVALID_ARG;
        [[fallthrough]];
    case TENZZA_TRYCAST_TIMESTAMP:
        if (dst_out->dtype != TENZZA_DTYPE_I64) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (is_tstz != 0u) {
            const uint16_t enc = static_cast<uint16_t>(decimal_width & 0xFF) |
                                 (static_cast<uint16_t>(decimal_scale & 0xFF) << 8u);
            const int32_t off_min = (enc == 0u) ? 0 : (static_cast<int32_t>(enc) - 1000);
            default_tz_off_sec = off_min * 60;
        }
        break;
    case TENZZA_TRYCAST_DECIMAL64:
        if (decimal_width < 1 || decimal_width > 18 || decimal_scale < 0 ||
            decimal_scale > decimal_width) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        if (!((dst_out->dtype == TENZZA_DTYPE_I16 && decimal_width <= 4) ||
              (dst_out->dtype == TENZZA_DTYPE_I32 && decimal_width <= 9) ||
              (dst_out->dtype == TENZZA_DTYPE_I64 && decimal_width <= 18))) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        break;
    default:
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }

    const uint64_t rows = str_col->row_count;
    if (dst_out->row_count != 0ULL && dst_out->row_count != rows) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (rows > 0ULL && !dst_out->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_EXPR_OK) return dev_rc;

    if (rows == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        dst_out->_reserved_m2 = 0ULL;
        return TENZZA_EXPR_OK;
    }

    std::vector<std::shared_ptr<void>> pins;
    VarcharSrcDev src_dev{};
    VarcharDictInMeta dict_meta{};
    const int32_t rrc = ResolveVarcharSrc(*str_col, device_id, pins, src_dev, &dict_meta, true);
    if (rrc != TENZZA_EXPR_OK) return rrc;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, 64u, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    // [0..1] validity and parser flags, [2..3] active-row count,
    // [4..5] reverse row index and first interval error category.
    constexpr uint32_t flag_count = 6u;
    uint32_t *d_flags = ba.Alloc<uint32_t>(flag_count);
    if (!d_flags) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * flag_count, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const auto *d_filter_bits = reinterpret_cast<const uint64_t *>(str_col->_reserved_m2);
    bool ran_dict = false;
    const bool interval_null_test = eff_kind == kIntervalCastKind && dst_out->dtype == TENZZA_DTYPE_BOOL;
    if (!interval_null_test && dict_meta.eligible && dict_meta.total_entries > 0u) {
        const size_t val_sz = (dst_out->dtype == TENZZA_DTYPE_I128) ? sizeof(TenzzaI128)
                                                                    : sizeof(uint64_t);
        const uint64_t dict_bytes =
            static_cast<uint64_t>(dict_meta.total_entries) * (val_sz + sizeof(uint8_t));
        const auto prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
        const uint64_t max_dict_b = std::min<uint64_t>(
            384ULL << 20,
            std::max<uint64_t>(16ULL << 20, (prof.total_vram_bytes > 0u)
                                                ? (prof.total_vram_bytes / 32u)
                                                : (128ULL << 20)));
        bool use_dict = (dict_bytes <= max_dict_b);
        if (use_dict && d_filter_bits != nullptr && dict_meta.total_entries > 131072u) {
            auto *d_act = reinterpret_cast<unsigned long long *>(d_flags + 2);
            const uint64_t nw = (rows + 63ULL) >> 6u;
            TryCastPopcntMaskKernel<<<GridBlocksFor(nw), kBlockThreads, 0, stream>>>(
                d_filter_bits, rows, d_act);
            unsigned long long h_act = 0ULL;
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(&h_act, d_act, sizeof(h_act), hipMemcpyDeviceToHost,
                                       stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            if (static_cast<uint64_t>(dict_meta.total_entries) >= static_cast<uint64_t>(h_act)) {
                use_dict = false;
            }
        }
        if (use_dict) {
            tenzza::runtime::StreamScopedDeviceBuf b_evals(device_id), b_estate(device_id),
                b_sbase(device_id);
            tenzza::runtime::StreamSyncGuard guard(stream);
            const bool need_sb = (dict_meta.is_global_dict == 0u);
            if (b_evals.Alloc(static_cast<uint64_t>(dict_meta.total_entries) * val_sz) &&
                b_estate.Alloc(static_cast<uint64_t>(dict_meta.total_entries)) &&
                (!need_sb ||
                 (b_sbase.Alloc(dict_meta.h_seg_entry_base.size() * sizeof(uint32_t)) &&
                  !HipFail(hipMemcpyAsync(b_sbase.ptr, dict_meta.h_seg_entry_base.data(),
                                          dict_meta.h_seg_entry_base.size() * sizeof(uint32_t),
                                          hipMemcpyHostToDevice, stream))))) {
                guard.dirty = true;
                EvalDictEntriesTryCastKernel<<<GridBlocksFor(dict_meta.total_entries),
                                               kBlockThreads, 0, stream>>>(
                    src_dev, dict_meta.is_global_dict,
                    need_sb ? b_sbase.As<uint32_t>() : nullptr, dict_meta.total_entries, eff_kind,
                    decimal_width, decimal_scale, static_cast<uint8_t>(dst_out->dtype), strict_mode,
                    is_tstz, default_tz_off_sec, b_evals.ptr, b_estate.As<uint8_t>());
                BroadcastDictTryCastKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
                    src_dev, dict_meta.is_global_dict,
                    need_sb ? b_sbase.As<uint32_t>() : nullptr, dict_meta.total_entries,
                    b_evals.ptr, b_estate.As<uint8_t>(), rows,
                    static_cast<uint8_t>(dst_out->dtype), d_filter_bits, dst_out->d_data,
                    dst_out->d_valid_bits, d_flags);
                if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
                if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * flag_count,
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
                guard.dirty = false;
                ran_dict = true;
            }
        }
    }
    if (!ran_dict) {
        EvalTryCastVarcharKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            src_dev, rows, eff_kind, decimal_width, decimal_scale,
            static_cast<uint8_t>(dst_out->dtype), strict_mode, is_tstz, default_tz_off_sec,
            d_filter_bits, dst_out->d_data, dst_out->d_valid_bits, d_flags);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * flag_count, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
    }

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());

    dst_out->row_count = rows;
    dst_out->has_nulls = (h_flags[0] != 0u) ? 1u : 0u;
    dst_out->_reserved_m2 = static_cast<uint64_t>(h_flags[1]) |
                            (static_cast<uint64_t>(h_flags[4] & 3u) << 8u);
    if ((h_flags[1] & (2u | 4u)) != 0u || (strict_mode != 0u && (h_flags[1] & 1u) != 0u)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    return TENZZA_EXPR_OK;
}
