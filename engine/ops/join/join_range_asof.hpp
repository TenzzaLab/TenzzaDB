// SPDX-License-Identifier: Apache-2.0
// Shared host/device helpers for Tier-1 Sort-Merge Range Join (J7) and ASOF Join (J8).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe; zero CUB/rocPRIM headers).
#pragma once

#include "tenzza_expr_api.h"
#include "tenzza_join_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_sort_api.h"
#include "ops/join/join_key_codec.hpp"
#include "ops/join/join_skew_expand.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::join::range_asof {

inline constexpr uint32_t kBlockThreads = 256u;
inline constexpr uint32_t kMaxGridBlocks = 65535u;
inline constexpr uint64_t kMaxCandChunkPairs = 4ULL * 1024ULL * 1024ULL;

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

__host__ __device__ __forceinline__ uint64_t NumBitmaskWords(uint64_t rows) {
    return (rows + 63ULL) >> 6u;
}

inline bool MulOverflowU64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > (std::numeric_limits<uint64_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0 || device_id < 0 || device_id >= count ||
        HipFail(hipSetDevice(device_id))) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    return TENZZA_JOIN_OK;
}

inline int32_t SyncDefaultCooperative() {
    const int32_t wrc = tenzza::runtime::WaitStreamCooperative(nullptr, 0ULL);
    if (wrc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
    if (wrc != TENZZA_PRIM_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    return TENZZA_JOIN_OK;
}

inline uint64_t ResolveEffectiveCapacity(const TenzzaJoinPlanDesc *plan,
                                         const TenzzaJoinResultDesc *res) {
    uint64_t cap = res->capacity_pairs;
    if (plan != nullptr && plan->max_output_pairs > 0ULL &&
        (cap == 0ULL || plan->max_output_pairs < cap)) {
        cap = plan->max_output_pairs;
    }
    return cap;
}

inline bool IsSupportedJoinScalarDType(int32_t dt) {
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I128;
}

inline uint32_t FixedScalarWidth(int32_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16: return 2u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32: return 4u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64: return 8u;
    case TENZZA_DTYPE_I128: return 16u;
    default: return 0u;
    }
}

using ScopedDevBuf = tenzza::runtime::StreamScopedDeviceBuf;

struct OwnedColView {
    TenzzaColumnView view{};
    int32_t device_id = 0;

    explicit OwnedColView(int32_t dev = 0) : device_id(dev) {}
    OwnedColView(const OwnedColView &) = delete;
    OwnedColView &operator=(const OwnedColView &) = delete;
    OwnedColView(OwnedColView &&o) noexcept : view(o.view), device_id(o.device_id) {
        o.view = TenzzaColumnView{};
    }
    OwnedColView &operator=(OwnedColView &&o) noexcept {
        if (this != &o) {
            Reset();
            view = o.view;
            device_id = o.device_id;
            o.view = TenzzaColumnView{};
        }
        return *this;
    }
    void Reset() {
        tenzza_prim_free_nested_column(&view, device_id);
    }
    ~OwnedColView() { Reset(); }
};

// Materializes any column (FLAT, store-ref, transient-dict, nested) gathered at d_indices[0..out_count-1].
inline int32_t GatherColumnAlloc(const TenzzaColumnView &src,
                                 const int32_t *d_indices,
                                 uint64_t out_count,
                                 uint8_t allow_null_sentinel,
                                 OwnedColView &dst,
                                 int32_t device_id) {
    dst.Reset();
    dst.device_id = device_id;
    const bool is_store_ref =
        (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF ||
         src.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
         src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    if (!is_store_ref) {
        const int32_t rc = tenzza_prim_gather_nested_column(
            &src, d_indices, out_count, allow_null_sentinel, &dst.view, device_id);
        if (rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (rc == TENZZA_PRIM_ERR_DEVICE_ALLOC) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        if (rc == TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE) return TENZZA_JOIN_ERR_UNSUPPORTED;
        return (rc == TENZZA_PRIM_OK) ? TENZZA_JOIN_OK : TENZZA_JOIN_ERR_INVALID_ARG;
    }

    TenzzaColumnView eff_src = src;
    const int32_t *eff_ids = d_indices;
    uint8_t eff_allow_null = allow_null_sentinel;
    ScopedDevBuf composed_ids(device_id);
    if (src.d_indexed_row_ids != nullptr && out_count > 0ULL) {
        uint64_t id_bytes = 0ULL;
        if (MulOverflowU64(out_count, sizeof(int32_t), &id_bytes)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        if (!composed_ids.Alloc(id_bytes)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        const int32_t crc = tenzza_prim_compose_row_ids(
            src.d_indexed_row_ids, src.row_count, d_indices, out_count, allow_null_sentinel,
            composed_ids.As<int32_t>(), device_id);
        if (crc != TENZZA_PRIM_OK) return TENZZA_JOIN_ERR_INVALID_ARG;
        eff_ids = composed_ids.As<int32_t>();
        eff_src.d_indexed_row_ids = nullptr;
        eff_src.row_count = (src.store_table_rows != 0ULL) ? src.store_table_rows : src.row_count;
        eff_allow_null = (allow_null_sentinel != 0u || src.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
    }

    dst.view.dtype = src.dtype;
    dst.view.storage_kind = TENZZA_STORAGE_FLAT;
    dst.view.row_count = out_count;

    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        uint64_t offs_bytes = 0ULL;
        if (MulOverflowU64(out_count + 1ULL, sizeof(uint32_t), &offs_bytes)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        if (tenzza_device_alloc(offs_bytes, reinterpret_cast<void **>(&dst.view.d_offs), device_id) !=
            TENZZA_PRIM_OK) {
            dst.Reset();
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        if (out_count == 0ULL) {
            if (tenzza_device_memset(dst.view.d_offs, 0, sizeof(uint32_t), device_id) != TENZZA_PRIM_OK) {
                dst.Reset();
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            return TENZZA_JOIN_OK;
        }
        const uint64_t lens_bytes = out_count * sizeof(uint32_t);
        const uint64_t valid_bytes = NumBitmaskWords(out_count) * sizeof(uint64_t);
        if (tenzza_device_alloc(lens_bytes, reinterpret_cast<void **>(&dst.view.d_lens), device_id) !=
                TENZZA_PRIM_OK ||
            tenzza_device_alloc(valid_bytes, reinterpret_cast<void **>(&dst.view.d_valid_bits),
                                device_id) != TENZZA_PRIM_OK) {
            dst.Reset();
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        // Pass 1: probe exact byte_count & offsets.
        dst.view.d_data = nullptr;
        dst.view.byte_count = 0ULL;
        int32_t grc = tenzza_prim_gather(&eff_src, eff_ids, out_count, eff_allow_null, &dst.view,
                                         device_id);
        if (grc != TENZZA_PRIM_OK) {
            dst.Reset();
            return (grc == TENZZA_PRIM_ERR_DEVICE_ALLOC) ? TENZZA_JOIN_ERR_DEVICE_ALLOC
                                                         : TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (dst.view.byte_count > 0ULL) {
            if (tenzza_device_alloc(dst.view.byte_count, &dst.view.d_data, device_id) !=
                TENZZA_PRIM_OK) {
                dst.Reset();
                return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            }
            grc = tenzza_prim_gather(&eff_src, eff_ids, out_count, eff_allow_null, &dst.view,
                                     device_id);
            if (grc != TENZZA_PRIM_OK) {
                dst.Reset();
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        if (dst.view.has_nulls == 0u && dst.view.d_valid_bits != nullptr) {
            (void)tenzza_device_free(dst.view.d_valid_bits, device_id);
            dst.view.d_valid_bits = nullptr;
        }
        return TENZZA_JOIN_OK;
    }

    const uint32_t width = FixedScalarWidth(src.dtype);
    if (width == 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
    if (out_count == 0ULL) return TENZZA_JOIN_OK;
    uint64_t data_bytes = 0ULL;
    if (MulOverflowU64(out_count, static_cast<uint64_t>(width), &data_bytes)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    const uint64_t valid_bytes = NumBitmaskWords(out_count) * sizeof(uint64_t);
    if (tenzza_device_alloc(data_bytes, &dst.view.d_data, device_id) != TENZZA_PRIM_OK ||
        tenzza_device_alloc(valid_bytes, reinterpret_cast<void **>(&dst.view.d_valid_bits),
                            device_id) != TENZZA_PRIM_OK) {
        dst.Reset();
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    const int32_t grc =
        tenzza_prim_gather(&eff_src, eff_ids, out_count, eff_allow_null, &dst.view, device_id);
    if (grc != TENZZA_PRIM_OK) {
        dst.Reset();
        return (grc == TENZZA_PRIM_ERR_DEVICE_ALLOC) ? TENZZA_JOIN_ERR_DEVICE_ALLOC
                                                     : TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (dst.view.has_nulls == 0u && dst.view.d_valid_bits != nullptr) {
        (void)tenzza_device_free(dst.view.d_valid_bits, device_id);
        dst.view.d_valid_bits = nullptr;
    }
    return TENZZA_JOIN_OK;
}

int32_t MaterializeIndexedFlatCol(const TenzzaColumnView &src,
                                  uint64_t expected_rows,
                                  OwnedColView &dst,
                                  int32_t device_id);

// Resolves a TenzzaColumnView into both a sort-compatible TenzzaColumnView and a
// device-copyable JoinKeyColumnDevice. Materializes deferred d_indexed_row_ids on
// FLAT/FIXED_COMP_REF when needed so tenzza_sort_multi_key_filtered always succeeds.
inline int32_t ResolveJoinKeyCol(const TenzzaColumnView &src,
                                 uint64_t expected_rows,
                                 uint8_t is_ndf,
                                 int32_t device_id,
                                 std::vector<std::shared_ptr<void>> &pins,
                                 std::vector<OwnedColView> &owned_mats,
                                 TenzzaColumnView &sort_view_out,
                                 tenzza::join::codec::JoinKeyColumnDevice &dev_out) {
    dev_out = tenzza::join::codec::JoinKeyColumnDevice{};
    sort_view_out = src;
    if (!IsSupportedJoinScalarDType(src.dtype)) return TENZZA_JOIN_ERR_UNSUPPORTED;
    if (expected_rows > 0ULL && src.row_count != 0ULL && src.row_count != expected_rows) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }

    const TenzzaColumnView *eff = &src;
    if (expected_rows > 0ULL && src.d_indexed_row_ids != nullptr &&
        src.storage_kind == TENZZA_STORAGE_FLAT) {
        owned_mats.emplace_back(device_id);
        const int32_t mrc =
            MaterializeIndexedFlatCol(src, expected_rows, owned_mats.back(), device_id);
        if (mrc != TENZZA_JOIN_OK) return mrc;
        eff = &owned_mats.back().view;
        sort_view_out = *eff;
    } else if (expected_rows > 0ULL && src.d_indexed_row_ids != nullptr &&
               src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        TenzzaColumnView base_view = src;
        base_view.d_indexed_row_ids = nullptr;
        base_view.row_count = (src.store_table_rows != 0ULL) ? src.store_table_rows : expected_rows;
        owned_mats.emplace_back(device_id);
        const int32_t mrc = GatherColumnAlloc(base_view, src.d_indexed_row_ids, expected_rows,
                                              src.indexed_allow_null_sentinel, owned_mats.back(),
                                              device_id);
        if (mrc != TENZZA_JOIN_OK) return mrc;
        eff = &owned_mats.back().view;
        sort_view_out = *eff;
    }

    const TenzzaColumnView &v = *eff;
    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        if (v.row_count != expected_rows) return TENZZA_JOIN_ERR_INVALID_ARG;
        if (expected_rows > 0ULL) {
            if (v.dtype == TENZZA_DTYPE_VARCHAR) {
                if (!v.d_offs || (v.byte_count > 0ULL && !v.d_data)) {
                    return TENZZA_JOIN_ERR_INVALID_ARG;
                }
            } else if (!v.d_data) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
        }
        dev_out.data = v.d_data;
        dev_out.valid_bits = v.d_valid_bits;
        dev_out.row_count = expected_rows;
        dev_out.dtype = v.dtype;
        dev_out.has_nulls = (v.d_valid_bits != nullptr) ? 1u : 0u;
        dev_out.is_not_distinct_from = is_ndf ? 1u : 0u;
        dev_out.str.char_arr =
            (v.dtype == TENZZA_DTYPE_VARCHAR) ? static_cast<const uint8_t *>(v.d_data) : nullptr;
        dev_out.str.offsets = v.d_offs;
        dev_out.str.lengths = v.d_lens;
        return TENZZA_JOIN_OK;
    }

    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (v.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_JOIN_ERR_UNSUPPORTED;
        if (expected_rows > 0ULL &&
            (!v.d_dict_codes ||
             (v.dict_cardinality > 0u && (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))))) {
            return TENZZA_JOIN_ERR_INVALID_ARG;
        }
        dev_out.row_count = expected_rows;
        dev_out.dtype = v.dtype;
        dev_out.is_not_distinct_from = is_ndf ? 1u : 0u;
        dev_out.valid_bits = v.d_valid_bits;
        dev_out.has_nulls = 1u;
        dev_out.str.char_arr = static_cast<const uint8_t *>(v.d_data);
        dev_out.str.offsets = v.d_offs;
        dev_out.str.lengths = v.d_lens;
        dev_out.str.dict_codes = v.d_dict_codes;
        dev_out.str.dict_valid_bits = v.d_dict_valid_bits;
        dev_out.str.row_valid_bits = v.d_valid_bits;
        dev_out.str.indexed_row_ids = v.d_indexed_row_ids;
        dev_out.str.dict_cardinality = v.dict_cardinality;
        dev_out.str.encoding_kind = 5u;
        return TENZZA_JOIN_OK;
    }

    dev_out.row_count = expected_rows;
    dev_out.dtype = v.dtype;
    dev_out.is_not_distinct_from = is_ndf ? 1u : 0u;
    if (expected_rows == 0ULL) return TENZZA_JOIN_OK;
    if (device_id != 0) return TENZZA_JOIN_ERR_UNSUPPORTED;

    const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : expected_rows;
    TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
    auto entry = tenzza::storage::internal::Store().Find(ck);
    if (!entry) return TENZZA_JOIN_ERR_INVALID_ARG;

    if (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && v.dtype != TENZZA_DTYPE_VARCHAR &&
        v.dtype != TENZZA_DTYPE_I128) {
        auto ff = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        if (!ff->d_data || ff->rows != expected_rows) return TENZZA_JOIN_ERR_INVALID_ARG;
        if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
            return TENZZA_JOIN_ERR_UNSUPPORTED;
        }
        if ((v.dtype == TENZZA_DTYPE_F32 && ff->width != 4u) ||
            (v.dtype == TENZZA_DTYPE_F64 && ff->width != 8u)) {
            return TENZZA_JOIN_ERR_UNSUPPORTED;
        }
        pins.push_back(std::move(entry));
        pins.push_back(ff);
        dev_out.data = ff->d_data;
        dev_out.valid_u8 = (ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        dev_out.has_nulls = (dev_out.valid_u8 != nullptr) ? 1u : 0u;
        dev_out.valid_is_u8 = dev_out.has_nulls;
        dev_out.fixed_width = ff->width;
        return TENZZA_JOIN_OK;
    }

    if ((v.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
         v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) &&
        v.dtype == TENZZA_DTYPE_VARCHAR) {
        const auto flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get(), &v);
        if (flex.kind != 1 && flex.kind != 2) return TENZZA_JOIN_ERR_UNSUPPORTED;
        bool any_null = (v.indexed_allow_null_sentinel != 0u);
        if (flex.kind == 1) {
            if (!entry->vnative ||
                (v.d_indexed_row_ids == nullptr && entry->vnative->total_rows != expected_rows)) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
            any_null = any_null || (entry->vnative->has_null || entry->vnative->null_rows > 0ULL);
            for (uint32_t s = 0u; !any_null && s < entry->vnative->num_segs; ++s) {
                if (entry->vnative->h_segs[s].valid_kind != TENZZA_VALID_ALL_VALID) {
                    any_null = true;
                }
            }
        } else {
            if (!entry->vdict ||
                (v.d_indexed_row_ids == nullptr && entry->vdict->total_rows != expected_rows)) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
            any_null = any_null || (entry->vdict->null_rows > 0ULL);
        }
        pins.push_back(std::move(entry));
        dev_out.str.encoding_kind = 4u;
        dev_out.str.flex = flex;
        dev_out.has_nulls = any_null ? 1u : 0u;
        return TENZZA_JOIN_OK;
    }

    return TENZZA_JOIN_ERR_UNSUPPORTED;
}

// ---------------------------------------------------------------------------
// Device Total-Order Comparators & Branch-Free O(log B) Binary Search Helpers
// ---------------------------------------------------------------------------

// Compares build[brow] vs probe[prow] in strict DuckDB 1.3.0 total order with NULLS LAST:
// returns < 0 if build < probe, 0 if equal, > 0 if build > probe.
__device__ __forceinline__ int CompareKeyOrderNullsLast(
    const tenzza::join::codec::JoinKeyColumnDevice &bcol, uint64_t brow,
    const tenzza::join::codec::JoinKeyColumnDevice &pcol, uint64_t prow) {
    const bool bv = tenzza::join::codec::KeyRowIsValid(bcol, brow);
    const bool pv = tenzza::join::codec::KeyRowIsValid(pcol, prow);
    if (!bv && !pv) return 0;
    if (!bv) return 1;
    if (!pv) return -1;

    if (bcol.dtype == TENZZA_DTYPE_VARCHAR) {
        tenzza::join::codec::JoinStringByteCursor bc{};
        tenzza::join::codec::JoinStringByteCursor pc{};
        bc.Init(bcol.str, brow);
        pc.Init(pcol.str, prow);
        uint8_t bb = 0u;
        uint8_t pb = 0u;
        for (;;) {
            const bool bok = bc.NextByte(bb);
            const bool pok = pc.NextByte(pb);
            if (!bok && !pok) return 0;
            if (!bok) return -1;
            if (!pok) return 1;
            if (bb != pb) return (bb < pb) ? -1 : 1;
        }
    }
    if (bcol.dtype == TENZZA_DTYPE_I128) {
        const TenzzaI128 b128 = static_cast<const TenzzaI128 *>(bcol.data)[brow];
        const TenzzaI128 p128 = static_cast<const TenzzaI128 *>(pcol.data)[prow];
        return tenzza::runtime::semantics::CmpI128(
            tenzza::runtime::semantics::SignedI128{b128.lo, b128.hi},
            tenzza::runtime::semantics::SignedI128{p128.lo, p128.hi});
    }
    const uint64_t bk = tenzza::join::codec::EncodeSortableU64(bcol, brow);
    const uint64_t pk = tenzza::join::codec::EncodeSortableU64(pcol, prow);
    return (bk < pk) ? -1 : ((bk > pk) ? 1 : 0);
}

__device__ __forceinline__ int CompareEquiTupleNullsLast(
    const tenzza::join::codec::JoinKeyColumnDevice *equi_b,
    const tenzza::join::codec::JoinKeyColumnDevice *equi_p,
    uint32_t num_equi,
    uint64_t brow,
    uint64_t prow) {
    for (uint32_t k = 0u; k < num_equi; ++k) {
        const int cmp = CompareKeyOrderNullsLast(equi_b[k], brow, equi_p[k], prow);
        if (cmp != 0) return cmp;
    }
    return 0;
}

__device__ __forceinline__ uint32_t EquiPartitionBound(
    const tenzza::join::codec::JoinKeyColumnDevice *equi_b,
    const tenzza::join::codec::JoinKeyColumnDevice *equi_p,
    uint32_t num_equi,
    const uint32_t *d_sbr,
    uint32_t n_vb,
    uint64_t prow,
    bool upper) {
    uint32_t lo = 0u;
    uint32_t hi = n_vb;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const int cmp = CompareEquiTupleNullsLast(equi_b, equi_p, num_equi, d_sbr[mid], prow);
        if (upper ? (cmp <= 0) : (cmp < 0)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ uint32_t RangeKeyBound(
    const tenzza::join::codec::JoinKeyColumnDevice &bcol,
    const tenzza::join::codec::JoinKeyColumnDevice &pcol,
    const uint32_t *d_sbr,
    uint32_t lo,
    uint32_t hi,
    uint64_t prow,
    bool upper) {
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const int cmp = CompareKeyOrderNullsLast(bcol, d_sbr[mid], pcol, prow);
        if (upper ? (cmp <= 0) : (cmp < 0)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Contiguous sorted key arrays (O(B) one-time gather) for L1/L2 binary search in J7/J8.
inline bool CanMaterializeContigU64Key(const tenzza::join::codec::JoinKeyColumnDevice &col,
                                       uint8_t is_ndf) {
    return col.dtype != TENZZA_DTYPE_VARCHAR && col.dtype != TENZZA_DTYPE_I128 &&
           (is_ndf == 0u || col.has_nulls == 0u);
}

struct SortedContigKeysDev {
    const uint64_t *equi[TENZZA_JOIN_MAX_KEYS];
    const uint64_t *range;
};

__device__ __forceinline__ uint32_t ContiguousBoundU64(const uint64_t *arr, uint32_t lo,
                                                       uint32_t hi, uint64_t target, bool upper) {
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint64_t v = arr[mid];
        if (upper ? (v <= target) : (v < target)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ int CompareEquiTupleContigNullsLast(
    const tenzza::join::codec::JoinKeyColumnDevice *equi_b,
    const tenzza::join::codec::JoinKeyColumnDevice *equi_p,
    const uint64_t *const *contig_equi,
    uint32_t num_equi,
    uint32_t mid,
    uint64_t brow,
    uint64_t prow) {
    for (uint32_t k = 0u; k < num_equi; ++k) {
        if (contig_equi[k] != nullptr) {
            const bool pv = tenzza::join::codec::KeyRowIsValid(equi_p[k], prow);
            if (!pv) return -1;
            const uint64_t bk = contig_equi[k][mid];
            const uint64_t pk = tenzza::join::codec::EncodeSortableU64(equi_p[k], prow);
            if (bk != pk) return (bk < pk) ? -1 : 1;
        } else {
            const int cmp = CompareKeyOrderNullsLast(equi_b[k], brow, equi_p[k], prow);
            if (cmp != 0) return cmp;
        }
    }
    return 0;
}

__device__ __forceinline__ uint32_t EquiPartitionBoundContig(
    const tenzza::join::codec::JoinKeyColumnDevice *equi_b,
    const tenzza::join::codec::JoinKeyColumnDevice *equi_p,
    const uint64_t *const *contig_equi,
    uint32_t num_equi,
    const uint32_t *d_sbr,
    uint32_t n_vb,
    uint64_t prow,
    bool upper) {
    if (num_equi == 1u && contig_equi[0] != nullptr) {
        if (!tenzza::join::codec::KeyRowIsValid(equi_p[0], prow)) return n_vb;
        return ContiguousBoundU64(contig_equi[0], 0u, n_vb,
                                  tenzza::join::codec::EncodeSortableU64(equi_p[0], prow), upper);
    }
    uint32_t lo = 0u;
    uint32_t hi = n_vb;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const int cmp = CompareEquiTupleContigNullsLast(equi_b, equi_p, contig_equi, num_equi, mid,
                                                        d_sbr[mid], prow);
        if (upper ? (cmp <= 0) : (cmp < 0)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ uint32_t RangeKeyBoundContig(
    const tenzza::join::codec::JoinKeyColumnDevice &bcol,
    const tenzza::join::codec::JoinKeyColumnDevice &pcol,
    const uint64_t *contig_range,
    const uint32_t *d_sbr,
    uint32_t lo,
    uint32_t hi,
    uint64_t prow,
    bool upper) {
    if (contig_range != nullptr) {
        return ContiguousBoundU64(contig_range, lo, hi,
                                  tenzza::join::codec::EncodeSortableU64(pcol, prow), upper);
    }
    return RangeKeyBound(bcol, pcol, d_sbr, lo, hi, prow, upper);
}

inline int32_t WaitStreamCooperativeOn(hipStream_t st) {
    const int32_t wrc = tenzza::runtime::WaitStreamCooperative(st, 0ULL);
    if (wrc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
    if (wrc != TENZZA_PRIM_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    return TENZZA_JOIN_OK;
}

__device__ __forceinline__ void PackBlockValidBits(uint8_t *s_valid,
                                                   uint8_t valid_flag,
                                                   uint64_t block_row,
                                                   uint64_t total_rows,
                                                   uint64_t *dst_valid) {
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
    __syncthreads();
    if (tid < 4u && dst_valid != nullptr) {
        const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid);
        const uint64_t base_row = word_idx << 6u;
        if (base_row < total_rows) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            const uint64_t rem = total_rows - base_row;
            const uint32_t lim = (rem < 64ULL) ? static_cast<uint32_t>(rem) : 64u;
            for (uint32_t b = 0u; b < lim; ++b) {
                if (s_valid[base + b] != 0u) word |= (1ULL << b);
            }
            dst_valid[word_idx] = word;
        }
    }
    __syncthreads();
}

} // namespace tenzza::join::range_asof
