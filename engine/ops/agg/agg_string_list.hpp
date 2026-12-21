// SPDX-License-Identifier: Apache-2.0
// Shared device column accessors, validity/equality helpers, and allocators for Tier-1
// STRING_AGG / LIST_AGG / ARRAY_AGG and Multi-Point QUANTILE / MODE GPU operators.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe; zero CUB/rocPRIM headers).
#pragma once

#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_sort_api.h"
#include "runtime/cancellation.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_compat.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::agg::t1 {

inline constexpr uint32_t kBlockThreads = 256u;
inline constexpr uint32_t kMaxGridBlocks = 65535u;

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

__host__ __device__ __forceinline__ bool BitmaskValid(const uint64_t *bits, uint64_t row) {
    if (bits == nullptr) return true;
    return ((bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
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
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    return TENZZA_AGG_OK;
}

inline int32_t SyncDefaultCooperative() {
    const int32_t wrc = tenzza::runtime::WaitStreamCooperative(nullptr, 0ULL);
    if (wrc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
    if (wrc != TENZZA_PRIM_OK) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    return TENZZA_AGG_OK;
}

inline bool IsScalarDType(int32_t dt) {
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I128;
}

inline bool IsNumericDType(int32_t dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F64) || dt == TENZZA_DTYPE_I128;
}

inline bool IsNestedStorageKind(int32_t sk) {
    return sk == TENZZA_STORAGE_NESTED_LIST || sk == TENZZA_STORAGE_NESTED_STRUCT ||
           sk == TENZZA_STORAGE_NESTED_MAP || sk == TENZZA_STORAGE_FIXED_VECTOR;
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

struct ScopedDevBuf {
    void *ptr = nullptr;
    int32_t device_id = 0;

    explicit ScopedDevBuf(int32_t dev = 0) : device_id(dev) {}
    ScopedDevBuf(const ScopedDevBuf &) = delete;
    ScopedDevBuf &operator=(const ScopedDevBuf &) = delete;
    ScopedDevBuf(ScopedDevBuf &&o) noexcept : ptr(o.ptr), device_id(o.device_id) {
        o.ptr = nullptr;
    }
    ScopedDevBuf &operator=(ScopedDevBuf &&o) noexcept {
        if (this != &o) {
            Reset();
            ptr = o.ptr;
            device_id = o.device_id;
            o.ptr = nullptr;
        }
        return *this;
    }
    bool Alloc(uint64_t bytes) {
        Reset();
        if (bytes == 0ULL) return true;
        return tenzza_device_alloc(bytes, &ptr, device_id) == TENZZA_PRIM_OK && ptr != nullptr;
    }
    void Reset() {
        if (ptr != nullptr) {
            (void)tenzza_device_free(ptr, device_id);
            ptr = nullptr;
        }
    }
    void *Release() {
        void *out = ptr;
        ptr = nullptr;
        return out;
    }
    template <typename T>
    T *As() const {
        return static_cast<T *>(ptr);
    }
    ~ScopedDevBuf() { Reset(); }
};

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
    TenzzaColumnView Release() {
        TenzzaColumnView out = view;
        view = TenzzaColumnView{};
        return out;
    }
    ~OwnedColView() { Reset(); }
};

// Unified device column descriptor supporting FLAT, FIXED_COMP_REF, VARCHAR_NATIVE_REF,
// VARCHAR_DICT_REF, VARCHAR_DICT_TRANSIENT, and top-level validity for NESTED_* columns.
struct AggColDev {
    const void *data = nullptr;
    const uint32_t *offs = nullptr;
    const uint32_t *lens = nullptr;
    const uint64_t *valid_bits = nullptr;
    const uint8_t *valid_u8 = nullptr;
    const uint32_t *dict_codes = nullptr;
    const uint64_t *dict_valid_bits = nullptr;
    const int32_t *indexed_row_ids = nullptr;
    uint32_t dict_cardinality = 0u;
    int32_t dtype = TENZZA_DTYPE_I64;
    // mode: 0=flat_fixed, 1=flat_varchar, 2=transient_dict_varchar, 3=flex_store_varchar, 4=nested_valid_only
    uint8_t mode = 0u;
    uint8_t fixed_width = 0u;
    uint8_t valid_is_u8 = 0u;
    uint8_t has_nulls = 0u;
    tenzza::storage::internal::FlexStrColDev flex{};
};

inline int32_t GatherColumnAllocAgg(const TenzzaColumnView &src,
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
        if (rc == TENZZA_PRIM_ERR_DEVICE_ALLOC) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (rc == TENZZA_PRIM_ERR_OVERFLOW) return TENZZA_AGG_ERR_OVERFLOW;
        if (rc == TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE) return TENZZA_AGG_ERR_UNSUPPORTED;
        return (rc == TENZZA_PRIM_OK) ? TENZZA_AGG_OK : TENZZA_AGG_ERR_INVALID_ARG;
    }

    TenzzaColumnView eff_src = src;
    const int32_t *eff_ids = d_indices;
    uint8_t eff_allow_null = allow_null_sentinel;
    ScopedDevBuf composed_ids(device_id);
    if (src.d_indexed_row_ids != nullptr && out_count > 0ULL) {
        uint64_t id_bytes = 0ULL;
        if (MulOverflowU64(out_count, sizeof(int32_t), &id_bytes)) {
            return TENZZA_AGG_ERR_OVERFLOW;
        }
        if (!composed_ids.Alloc(id_bytes)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        const int32_t crc = tenzza_prim_compose_row_ids(
            src.d_indexed_row_ids, src.row_count, d_indices, out_count, allow_null_sentinel,
            composed_ids.As<int32_t>(), device_id);
        if (crc != TENZZA_PRIM_OK) return TENZZA_AGG_ERR_INVALID_ARG;
        eff_ids = composed_ids.As<int32_t>();
        eff_src.d_indexed_row_ids = nullptr;
        eff_src.row_count = (src.store_table_rows != 0ULL) ? src.store_table_rows : src.row_count;
        eff_allow_null =
            (allow_null_sentinel != 0u || src.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
    }

    dst.view.dtype = src.dtype;
    dst.view.storage_kind = TENZZA_STORAGE_FLAT;
    dst.view.row_count = out_count;

    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        uint64_t offs_bytes = 0ULL;
        if (MulOverflowU64(out_count + 1ULL, sizeof(uint32_t), &offs_bytes)) {
            return TENZZA_AGG_ERR_OVERFLOW;
        }
        if (tenzza_device_alloc(offs_bytes, reinterpret_cast<void **>(&dst.view.d_offs),
                                device_id) != TENZZA_PRIM_OK) {
            dst.Reset();
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (out_count == 0ULL) {
            if (tenzza_device_memset(dst.view.d_offs, 0, sizeof(uint32_t), device_id) !=
                TENZZA_PRIM_OK) {
                dst.Reset();
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            return TENZZA_AGG_OK;
        }
        const uint64_t lens_bytes = out_count * sizeof(uint32_t);
        const uint64_t valid_bytes = NumBitmaskWords(out_count) * sizeof(uint64_t);
        if (tenzza_device_alloc(lens_bytes, reinterpret_cast<void **>(&dst.view.d_lens),
                                device_id) != TENZZA_PRIM_OK ||
            tenzza_device_alloc(valid_bytes, reinterpret_cast<void **>(&dst.view.d_valid_bits),
                                device_id) != TENZZA_PRIM_OK) {
            dst.Reset();
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        dst.view.d_data = nullptr;
        dst.view.byte_count = 0ULL;
        int32_t grc = tenzza_prim_gather(&eff_src, eff_ids, out_count, eff_allow_null, &dst.view,
                                         device_id);
        if (grc != TENZZA_PRIM_OK) {
            dst.Reset();
            return (grc == TENZZA_PRIM_ERR_OVERFLOW)
                       ? TENZZA_AGG_ERR_OVERFLOW
                       : ((grc == TENZZA_PRIM_ERR_DEVICE_ALLOC) ? TENZZA_AGG_ERR_DEVICE_ALLOC
                                                                : TENZZA_AGG_ERR_KERNEL_LAUNCH);
        }
        if (dst.view.byte_count > 0ULL) {
            if (tenzza_device_alloc(dst.view.byte_count, &dst.view.d_data, device_id) !=
                TENZZA_PRIM_OK) {
                dst.Reset();
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            grc = tenzza_prim_gather(&eff_src, eff_ids, out_count, eff_allow_null, &dst.view,
                                     device_id);
            if (grc != TENZZA_PRIM_OK) {
                dst.Reset();
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (dst.view.has_nulls == 0u && dst.view.d_valid_bits != nullptr) {
            (void)tenzza_device_free(dst.view.d_valid_bits, device_id);
            dst.view.d_valid_bits = nullptr;
        }
        return TENZZA_AGG_OK;
    }

    const uint32_t width = FixedScalarWidth(src.dtype);
    if (width == 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
    if (out_count == 0ULL) return TENZZA_AGG_OK;
    uint64_t data_bytes = 0ULL;
    if (MulOverflowU64(out_count, static_cast<uint64_t>(width), &data_bytes)) {
        return TENZZA_AGG_ERR_OVERFLOW;
    }
    const uint64_t valid_bytes = NumBitmaskWords(out_count) * sizeof(uint64_t);
    if (tenzza_device_alloc(data_bytes, &dst.view.d_data, device_id) != TENZZA_PRIM_OK ||
        tenzza_device_alloc(valid_bytes, reinterpret_cast<void **>(&dst.view.d_valid_bits),
                            device_id) != TENZZA_PRIM_OK) {
        dst.Reset();
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const int32_t grc =
        tenzza_prim_gather(&eff_src, eff_ids, out_count, eff_allow_null, &dst.view, device_id);
    if (grc != TENZZA_PRIM_OK) {
        dst.Reset();
        return (grc == TENZZA_PRIM_ERR_DEVICE_ALLOC) ? TENZZA_AGG_ERR_DEVICE_ALLOC
                                                     : TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (dst.view.has_nulls == 0u && dst.view.d_valid_bits != nullptr) {
        (void)tenzza_device_free(dst.view.d_valid_bits, device_id);
        dst.view.d_valid_bits = nullptr;
    }
    return TENZZA_AGG_OK;
}

int32_t MaterializeIndexedFlatColAgg(const TenzzaColumnView &src,
                                     uint64_t expected_rows,
                                     OwnedColView &dst,
                                     int32_t device_id);

// Prepares any column view for tenzza_sort_multi_key_filtered (materializing deferred
// d_indexed_row_ids on FLAT/FIXED_COMP_REF or encoding NESTED_* via canonical sort key).
inline int32_t PrepareSortCompatibleView(const TenzzaColumnView &src,
                                         uint64_t expected_rows,
                                         int32_t device_id,
                                         std::vector<OwnedColView> &owned_mats,
                                         TenzzaColumnView &sort_view_out) {
    sort_view_out = src;
    if (expected_rows == 0ULL) return TENZZA_AGG_OK;

    if (IsNestedStorageKind(src.storage_kind)) {
        owned_mats.emplace_back(device_id);
        const int32_t erc =
            tenzza_prim_nested_encode_sort_key(&src, &owned_mats.back().view, device_id);
        if (erc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (erc == TENZZA_PRIM_ERR_DEVICE_ALLOC) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (erc == TENZZA_PRIM_ERR_OVERFLOW) return TENZZA_AGG_ERR_OVERFLOW;
        if (erc != TENZZA_PRIM_OK) return TENZZA_AGG_ERR_UNSUPPORTED;
        sort_view_out = owned_mats.back().view;
        return TENZZA_AGG_OK;
    }

    if (src.d_indexed_row_ids != nullptr && src.storage_kind == TENZZA_STORAGE_FLAT) {
        owned_mats.emplace_back(device_id);
        const int32_t mrc =
            MaterializeIndexedFlatColAgg(src, expected_rows, owned_mats.back(), device_id);
        if (mrc != TENZZA_AGG_OK) return mrc;
        sort_view_out = owned_mats.back().view;
        return TENZZA_AGG_OK;
    }

    if (src.d_indexed_row_ids != nullptr && src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        TenzzaColumnView base = src;
        base.d_indexed_row_ids = nullptr;
        base.row_count = (src.store_table_rows != 0ULL) ? src.store_table_rows : expected_rows;
        owned_mats.emplace_back(device_id);
        const int32_t mrc = GatherColumnAllocAgg(base, src.d_indexed_row_ids, expected_rows,
                                                 src.indexed_allow_null_sentinel,
                                                 owned_mats.back(), device_id);
        if (mrc != TENZZA_AGG_OK) return mrc;
        sort_view_out = owned_mats.back().view;
        return TENZZA_AGG_OK;
    }
    return TENZZA_AGG_OK;
}

inline int32_t ResolveAggColDev(const TenzzaColumnView &v,
                                uint64_t expected_rows,
                                bool allow_nested,
                                int32_t device_id,
                                std::vector<std::shared_ptr<void>> &pins,
                                AggColDev &out) {
    out = AggColDev{};
    out.dtype = v.dtype;
    if (v.row_count != expected_rows) return TENZZA_AGG_ERR_INVALID_ARG;

    if (IsNestedStorageKind(v.storage_kind)) {
        if (!allow_nested) return TENZZA_AGG_ERR_UNSUPPORTED;
        out.mode = 4u;
        out.valid_bits = v.d_valid_bits;
        out.indexed_row_ids = v.d_indexed_row_ids;
        out.has_nulls = (v.d_valid_bits != nullptr || v.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
        return TENZZA_AGG_OK;
    }

    if (!IsScalarDType(v.dtype)) return TENZZA_AGG_ERR_UNSUPPORTED;

    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        if (v.dtype == TENZZA_DTYPE_VARCHAR) {
            if (expected_rows > 0ULL && (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))) {
                return TENZZA_AGG_ERR_INVALID_ARG;
            }
            out.mode = 1u;
            out.data = v.d_data;
            out.offs = v.d_offs;
            out.lens = v.d_lens;
            out.valid_bits = v.d_valid_bits;
            out.indexed_row_ids = v.d_indexed_row_ids;
            out.has_nulls =
                (v.d_valid_bits != nullptr || v.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
            return TENZZA_AGG_OK;
        }
        if (expected_rows > 0ULL && !v.d_data) return TENZZA_AGG_ERR_INVALID_ARG;
        out.mode = 0u;
        out.data = v.d_data;
        out.valid_bits = v.d_valid_bits;
        out.indexed_row_ids = v.d_indexed_row_ids;
        out.has_nulls =
            (v.d_valid_bits != nullptr || v.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
        return TENZZA_AGG_OK;
    }

    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (v.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (expected_rows > 0ULL &&
            (!v.d_dict_codes ||
             (v.dict_cardinality > 0u && (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))))) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        out.mode = 2u;
        out.data = v.d_data;
        out.offs = v.d_offs;
        out.lens = v.d_lens;
        out.valid_bits = v.d_valid_bits;
        out.dict_codes = v.d_dict_codes;
        out.dict_valid_bits = v.d_dict_valid_bits;
        out.indexed_row_ids = v.d_indexed_row_ids;
        out.dict_cardinality = v.dict_cardinality;
        out.has_nulls = 1u;
        return TENZZA_AGG_OK;
    }

    if (expected_rows == 0ULL) {
        out.mode = (v.dtype == TENZZA_DTYPE_VARCHAR) ? 3u : 0u;
        return TENZZA_AGG_OK;
    }
    if (device_id != 0) return TENZZA_AGG_ERR_UNSUPPORTED;
    const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : expected_rows;
    TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
    auto entry = tenzza::storage::internal::Store().Find(ck);
    if (!entry) return TENZZA_AGG_ERR_INVALID_ARG;

    if (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && v.dtype != TENZZA_DTYPE_VARCHAR &&
        v.dtype != TENZZA_DTYPE_I128) {
        auto ff = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff || !ff->d_data || (v.d_indexed_row_ids == nullptr && ff->rows != expected_rows)) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if ((v.dtype == TENZZA_DTYPE_F32 && ff->width != 4u) ||
            (v.dtype == TENZZA_DTYPE_F64 && ff->width != 8u)) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        pins.push_back(std::move(entry));
        pins.push_back(ff);
        out.mode = 0u;
        out.data = ff->d_data;
        out.valid_u8 = ff->d_valid;
        out.valid_is_u8 = (ff->d_valid != nullptr) ? 1u : 0u;
        out.fixed_width = ff->width;
        out.indexed_row_ids = v.d_indexed_row_ids;
        out.has_nulls =
            (ff->d_valid != nullptr || v.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
        return TENZZA_AGG_OK;
    }

    if ((v.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
         v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) &&
        v.dtype == TENZZA_DTYPE_VARCHAR) {
        const auto flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get(), &v);
        if (flex.kind != 1 && flex.kind != 2) return TENZZA_AGG_ERR_UNSUPPORTED;
        pins.push_back(std::move(entry));
        out.mode = 3u;
        out.flex = flex;
        out.has_nulls = 1u;
        return TENZZA_AGG_OK;
    }
    return TENZZA_AGG_ERR_UNSUPPORTED;
}

inline int32_t RunExclusivePrefixU32(const uint32_t *d_in,
                                     uint32_t *d_out,
                                     uint64_t count,
                                     int32_t device_id) {
    TenzzaColumnView src{};
    src.d_data = const_cast<uint32_t *>(d_in);
    src.row_count = count;
    src.dtype = TENZZA_DTYPE_U32;
    src.storage_kind = TENZZA_STORAGE_FLAT;

    TenzzaColumnView dst{};
    dst.d_data = d_out;
    dst.row_count = count;
    dst.dtype = TENZZA_DTYPE_U32;
    dst.storage_kind = TENZZA_STORAGE_FLAT;

    const int32_t rc = tenzza_prim_prefix_sum(&src, nullptr, /*exclusive=*/1u, &dst, device_id);
    if (rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
    if (rc == TENZZA_PRIM_ERR_DEVICE_ALLOC) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    return (rc == TENZZA_PRIM_OK) ? TENZZA_AGG_OK : TENZZA_AGG_ERR_KERNEL_LAUNCH;
}

inline int32_t RunExclusivePrefixU64(const uint64_t *d_in,
                                     uint64_t *d_out,
                                     uint64_t count,
                                     int32_t device_id) {
    TenzzaColumnView src{};
    src.d_data = const_cast<uint64_t *>(d_in);
    src.row_count = count;
    src.dtype = TENZZA_DTYPE_U64;
    src.storage_kind = TENZZA_STORAGE_FLAT;

    TenzzaColumnView dst{};
    dst.d_data = d_out;
    dst.row_count = count;
    dst.dtype = TENZZA_DTYPE_U64;
    dst.storage_kind = TENZZA_STORAGE_FLAT;

    const int32_t rc = tenzza_prim_prefix_sum(&src, nullptr, /*exclusive=*/1u, &dst, device_id);
    if (rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
    if (rc == TENZZA_PRIM_ERR_DEVICE_ALLOC) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    return (rc == TENZZA_PRIM_OK) ? TENZZA_AGG_OK : TENZZA_AGG_ERR_KERNEL_LAUNCH;
}

// ---------------------------------------------------------------------------
// Portable Device Value Accessors, Equality, and Bitmask Packing
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool RemapAggRow(const int32_t *indexed_row_ids, uint64_t &row) {
    if (indexed_row_ids == nullptr) return true;
    const int32_t mapped = indexed_row_ids[row];
    if (mapped < 0) return false;
    row = static_cast<uint64_t>(mapped);
    return true;
}

__device__ __forceinline__ bool ResolveTransientCodeDev(const AggColDev &col,
                                                        uint64_t row,
                                                        uint32_t &code_out) {
    if (col.valid_bits != nullptr && !BitmaskValid(col.valid_bits, row)) return false;
    uint64_t eff = row;
    if (!RemapAggRow(col.indexed_row_ids, eff)) return false;
    if (col.dict_codes == nullptr) return false;
    const uint32_t code = col.dict_codes[eff];
    if (code == 0xFFFFFFFFu || code >= col.dict_cardinality) return false;
    if (col.dict_valid_bits != nullptr && !BitmaskValid(col.dict_valid_bits, code)) return false;
    code_out = code;
    return true;
}

__device__ __forceinline__ bool AggColRowIsValidDev(const AggColDev &col, uint64_t row) {
    if (col.mode == 2u) {
        uint32_t tmp = 0u;
        return ResolveTransientCodeDev(col, row, tmp);
    }
    if (col.mode == 3u) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        return tenzza::storage::internal::ReadFlexStrRowDev(col.flex, row, sym, slen).is_null == 0u;
    }
    uint64_t eff = row;
    if (!RemapAggRow(col.indexed_row_ids, eff)) return false;
    if (col.valid_is_u8 != 0u) {
        return (col.valid_u8 == nullptr) || (col.valid_u8[eff] != 0u);
    }
    return BitmaskValid(col.valid_bits, eff);
}

__device__ __forceinline__ int64_t ReadAggSignedI64Dev(const AggColDev &col, uint64_t eff_row) {
    if (col.fixed_width != 0u) {
        if (col.fixed_width == 1u) {
            return static_cast<int64_t>(static_cast<const int8_t *>(col.data)[eff_row]);
        }
        if (col.fixed_width == 2u) {
            return static_cast<int64_t>(static_cast<const int16_t *>(col.data)[eff_row]);
        }
        if (col.fixed_width == 4u) {
            return static_cast<int64_t>(static_cast<const int32_t *>(col.data)[eff_row]);
        }
        return static_cast<const int64_t *>(col.data)[eff_row];
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8: return static_cast<int64_t>(static_cast<const int8_t *>(col.data)[eff_row]);
    case TENZZA_DTYPE_I16: return static_cast<int64_t>(static_cast<const int16_t *>(col.data)[eff_row]);
    case TENZZA_DTYPE_I32: return static_cast<int64_t>(static_cast<const int32_t *>(col.data)[eff_row]);
    case TENZZA_DTYPE_I64: return static_cast<const int64_t *>(col.data)[eff_row];
    default: return 0LL;
    }
}

__device__ __forceinline__ uint64_t ReadAggUnsignedU64Dev(const AggColDev &col, uint64_t eff_row) {
    if (col.fixed_width != 0u) {
        const int64_t sv = ReadAggSignedI64Dev(col, eff_row);
        switch (col.dtype) {
        case TENZZA_DTYPE_U8: return static_cast<uint64_t>(sv) & 0xFFULL;
        case TENZZA_DTYPE_U16: return static_cast<uint64_t>(sv) & 0xFFFFULL;
        case TENZZA_DTYPE_U32: return static_cast<uint64_t>(sv) & 0xFFFFFFFFULL;
        case TENZZA_DTYPE_U64: return static_cast<uint64_t>(sv);
        case TENZZA_DTYPE_BOOL: return (sv != 0LL) ? 1ULL : 0ULL;
        default: return static_cast<uint64_t>(sv);
        }
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_U8: return static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[eff_row]);
    case TENZZA_DTYPE_U16: return static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[eff_row]);
    case TENZZA_DTYPE_U32: return static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[eff_row]);
    case TENZZA_DTYPE_U64: return static_cast<const uint64_t *>(col.data)[eff_row];
    case TENZZA_DTYPE_BOOL: return (static_cast<const uint8_t *>(col.data)[eff_row] != 0u) ? 1ULL : 0ULL;
    default: return 0ULL;
    }
}

__device__ __forceinline__ double ReadAggNumericAsDoubleDev(const AggColDev &col, uint64_t row) {
    uint64_t eff = row;
    if (!RemapAggRow(col.indexed_row_ids, eff)) return 0.0;
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        return static_cast<double>(ReadAggSignedI64Dev(col, eff));
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
        return static_cast<double>(ReadAggUnsignedU64Dev(col, eff));
    case TENZZA_DTYPE_F32:
        return static_cast<double>(static_cast<const float *>(col.data)[eff]);
    case TENZZA_DTYPE_F64:
        return static_cast<const double *>(col.data)[eff];
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(col.data)[eff];
        constexpr double kTwo64 = 18446744073709551616.0;
        if (v.hi < 0LL) {
            if (v.hi == INT64_MIN && v.lo == 0ULL) return -9223372036854775808.0 * kTwo64;
            tenzza::runtime::semantics::SignedI128 neg{};
            (void)tenzza::runtime::semantics::CheckedNegI128(
                tenzza::runtime::semantics::SignedI128{v.lo, v.hi}, neg);
            return -(static_cast<double>(static_cast<uint64_t>(neg.hi)) * kTwo64 +
                     static_cast<double>(neg.lo));
        }
        return static_cast<double>(static_cast<uint64_t>(v.hi)) * kTwo64 +
               static_cast<double>(v.lo);
    }
    default:
        return 0.0;
    }
}

__device__ __forceinline__ uint32_t AggVarcharDecodedLenDev(const AggColDev &col, uint64_t row) {
    if (col.mode == 1u) {
        uint64_t eff = row;
        if (!RemapAggRow(col.indexed_row_ids, eff)) return 0u;
        if (!BitmaskValid(col.valid_bits, eff)) return 0u;
        const uint32_t off = col.offs[eff];
        return (col.lens != nullptr) ? col.lens[eff] : (col.offs[eff + 1u] - off);
    }
    if (col.mode == 2u) {
        uint32_t code = 0u;
        if (!ResolveTransientCodeDev(col, row, code)) return 0u;
        const uint32_t off = col.offs[code];
        return (col.lens != nullptr) ? col.lens[code] : (col.offs[code + 1u] - off);
    }
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = tenzza::storage::internal::ReadFlexStrRowDev(col.flex, row, sym, slen);
    return tenzza::storage::internal::VNativeRowDecodedLenDev(sp, slen);
}

__device__ __forceinline__ void AggVarcharCopyBytesDev(const AggColDev &col,
                                                       uint64_t row,
                                                       uint8_t *dst,
                                                       uint32_t dst_off) {
    if (col.mode == 1u) {
        uint64_t eff = row;
        if (!RemapAggRow(col.indexed_row_ids, eff)) return;
        const uint32_t off = col.offs[eff];
        const uint32_t len = (col.lens != nullptr) ? col.lens[eff] : (col.offs[eff + 1u] - off);
        if (len == 0u || col.data == nullptr) return;
        const auto *src = static_cast<const uint8_t *>(col.data) + off;
        for (uint32_t i = 0u; i < len; ++i) dst[dst_off + i] = src[i];
        return;
    }
    if (col.mode == 2u) {
        uint32_t code = 0u;
        if (!ResolveTransientCodeDev(col, row, code)) return;
        const uint32_t off = col.offs[code];
        const uint32_t len = (col.lens != nullptr) ? col.lens[code] : (col.offs[code + 1u] - off);
        if (len == 0u || col.data == nullptr) return;
        const auto *src = static_cast<const uint8_t *>(col.data) + off;
        for (uint32_t i = 0u; i < len; ++i) dst[dst_off + i] = src[i];
        return;
    }
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = tenzza::storage::internal::ReadFlexStrRowDev(col.flex, row, sym, slen);
    (void)tenzza::storage::internal::VNativeRowCopyBytesDev(sp, sym, slen, dst, dst_off);
}

// DuckDB-exact equality between two rows of the same AggColDev (NULL == NULL, -0.0 == +0.0, NaN == NaN).
__device__ __forceinline__ bool AggScalarValuesEqualDev(const AggColDev &col,
                                                        uint64_t row_a,
                                                        uint64_t row_b) {
    if (col.mode == 3u) {
        const uint64_t *sym_a = nullptr;
        const uint64_t *sym_b = nullptr;
        const uint8_t *slen_a = nullptr;
        const uint8_t *slen_b = nullptr;
        const auto spa = tenzza::storage::internal::ReadFlexStrRowDev(col.flex, row_a, sym_a, slen_a);
        const auto spb = tenzza::storage::internal::ReadFlexStrRowDev(col.flex, row_b, sym_b, slen_b);
        return tenzza::storage::internal::VNativeSpansEqualDev(spa, sym_a, slen_a, spb, sym_b, slen_b);
    }
    if (col.mode == 2u) {
        uint32_t ca = 0u;
        uint32_t cb = 0u;
        const bool va = ResolveTransientCodeDev(col, row_a, ca);
        const bool vb = ResolveTransientCodeDev(col, row_b, cb);
        if (!va || !vb) return (!va && !vb);
        if (ca == cb) return true;
        const uint32_t oa = col.offs[ca];
        const uint32_t ob = col.offs[cb];
        const uint32_t la = (col.lens != nullptr) ? col.lens[ca] : (col.offs[ca + 1u] - oa);
        const uint32_t lb = (col.lens != nullptr) ? col.lens[cb] : (col.offs[cb + 1u] - ob);
        if (la != lb) return false;
        if (la == 0u) return true;
        const auto *bytes = static_cast<const uint8_t *>(col.data);
        return tenzza::storage::internal::BytesEqUnaligned(bytes + oa, bytes + ob, la);
    }

    const bool va = AggColRowIsValidDev(col, row_a);
    const bool vb = AggColRowIsValidDev(col, row_b);
    if (!va || !vb) return (!va && !vb);

    uint64_t ea = row_a;
    uint64_t eb = row_b;
    (void)RemapAggRow(col.indexed_row_ids, ea);
    (void)RemapAggRow(col.indexed_row_ids, eb);

    if (col.mode == 1u) {
        const uint32_t oa = col.offs[ea];
        const uint32_t ob = col.offs[eb];
        const uint32_t la = (col.lens != nullptr) ? col.lens[ea] : (col.offs[ea + 1u] - oa);
        const uint32_t lb = (col.lens != nullptr) ? col.lens[eb] : (col.offs[eb + 1u] - ob);
        if (la != lb) return false;
        if (la == 0u) return true;
        const auto *bytes = static_cast<const uint8_t *>(col.data);
        return tenzza::storage::internal::BytesEqUnaligned(bytes + oa, bytes + ob, la);
    }

    switch (col.dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        return ReadAggSignedI64Dev(col, ea) == ReadAggSignedI64Dev(col, eb);
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_BOOL:
        return ReadAggUnsignedU64Dev(col, ea) == ReadAggUnsignedU64Dev(col, eb);
    case TENZZA_DTYPE_F32:
        return tenzza::runtime::semantics::FloatEqDuckDB(
            static_cast<const float *>(col.data)[ea], static_cast<const float *>(col.data)[eb]);
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::semantics::DoubleEqDuckDB(
            static_cast<const double *>(col.data)[ea], static_cast<const double *>(col.data)[eb]);
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 a = static_cast<const TenzzaI128 *>(col.data)[ea];
        const TenzzaI128 b = static_cast<const TenzzaI128 *>(col.data)[eb];
        return a.lo == b.lo && a.hi == b.hi;
    }
    default:
        return false;
    }
}

__device__ __forceinline__ void PackBlockValidBits(uint8_t *s_valid,
                                                   uint8_t vf,
                                                   uint64_t block_row,
                                                   uint64_t total_rows,
                                                   uint64_t *dst_valid,
                                                   uint32_t *d_any_null) {
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = vf;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid);
        const uint64_t base_row = word_idx << 6u;
        if (base_row < total_rows) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            const uint64_t rem = total_rows - base_row;
            const uint32_t lim = (rem < 64ULL) ? static_cast<uint32_t>(rem) : 64u;
            bool any_zero = false;
            for (uint32_t b = 0u; b < lim; ++b) {
                if (s_valid[base + b] != 0u) {
                    word |= (1ULL << b);
                } else {
                    any_zero = true;
                }
            }
            if (dst_valid != nullptr) dst_valid[word_idx] = word;
            if (any_zero && d_any_null != nullptr) atomicOr(d_any_null, 1u);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint64_t UpperBoundListOffU32(const uint32_t *__restrict__ offs,
                                                         uint64_t num_groups,
                                                         uint32_t target) {
    uint64_t lo = 0ULL;
    uint64_t hi = num_groups;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (offs[mid] <= target) {
            lo = mid + 1ULL;
        } else {
            hi = mid;
        }
    }
    return (lo > 0ULL) ? (lo - 1ULL) : 0ULL;
}

} // namespace tenzza::agg::t1
