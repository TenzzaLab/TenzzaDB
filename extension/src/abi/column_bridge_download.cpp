// SPDX-License-Identifier: Apache-2.0
// Native GPU VRAM column bridge: GPU -> DuckDB download, StoreRef materialization,
// GPU gather, clone, slice, bitmask compaction, string compression, and VNative predicates.
// Strict -std=c++11; SC-12 invariant: zero dependencies on executor headers.

#include "abi/column_bridge.hpp"
#include "abi/column_bridge_internal.hpp"
#include "abi/engine_loader.hpp"
#include "abi/nested_column_bridge.hpp"

#include "planner/expr_program_lowerer.hpp"
#include "planner/scalar_value.hpp"
#include "tenzza_expr_api.h"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/bit_utils.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/function/create_sort_key.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace duckdb {
namespace tenzza {

namespace {

typedef int32_t (*TenzzaPrimCompressStringFn)(const TenzzaColumnView *, TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaPrimScatterBoolFn)(const TenzzaColumnView *, const uint32_t *, uint64_t,
                                           uint64_t, TenzzaColumnView *, int32_t);

void ResetFailedExtendedPrimitivesLoader();

struct ExtendedPrimitivesLoader {
    std::mutex mu;
    bool initialized;
    bool loaded;
    TenzzaPrimCompressStringFn compress_string;
    TenzzaPrimScatterBoolFn scatter_bool;

    ExtendedPrimitivesLoader()
        : initialized(false), loaded(false), compress_string(nullptr), scatter_bool(nullptr) {
        RegisterEngineLoaderResetCallback(&ResetFailedExtendedPrimitivesLoader);
    }
};

ExtendedPrimitivesLoader &GetExtendedPrimitivesLoader() {
    static ExtendedPrimitivesLoader loader;
    return loader;
}

void ResetFailedExtendedPrimitivesLoader() {
    ExtendedPrimitivesLoader &loader = GetExtendedPrimitivesLoader();
    std::lock_guard<std::mutex> guard(loader.mu);
    if (!loader.loaded) {
        loader.initialized = false;
        loader.compress_string = nullptr;
        loader.scatter_bool = nullptr;
    }
}

void ResolveExtendedPrimitives(TenzzaPrimCompressStringFn &compress_out,
                               TenzzaPrimScatterBoolFn &scatter_out) {
    compress_out = nullptr;
    scatter_out = nullptr;
    const PrimitivesApiTable &api = GetPrimitivesApi();
    if (!api.library_loaded) {
        return;
    }
    ExtendedPrimitivesLoader &loader = GetExtendedPrimitivesLoader();
    std::lock_guard<std::mutex> guard(loader.mu);
    if (!loader.initialized) {
        loader.initialized = true;
        loader.compress_string =
            ResolveEngineSymbol<TenzzaPrimCompressStringFn>("tenzza_prim_compress_string");
        loader.scatter_bool =
            ResolveEngineSymbol<TenzzaPrimScatterBoolFn>("tenzza_prim_scatter_bool");
        loader.loaded =
            (loader.compress_string != nullptr || loader.scatter_bool != nullptr);
    }
    compress_out = loader.compress_string;
    scatter_out = loader.scatter_bool;
}

OrderModifiers NestedKeyOrder() {
    return OrderModifiers(OrderType::ASCENDING, OrderByNullType::NULLS_LAST);
}

} // namespace

namespace {

// Only reference flat, immutable source columns owned by the input table.
// Enqueueing is host-only. The native call synchronizes before returning.
struct FixedSlabReadback {
    TenzzaD2HSpan pending[128];
    uint32_t count = 0;
    const PrimitivesApiTable &api;
    int32_t device;

    FixedSlabReadback(const PrimitivesApiTable &api_p, int32_t device_p)
        : api(api_p), device(device_p) {}

    void Flush() {
        if (!count) return;
        const auto &first = pending[0];
        const int32_t rc = count == 1u
            ? api.memcpy_d2h(first.host_dst, first.device_src, first.bytes, device)
            : api.memcpy_d2h_batch(pending, count, device);
        count = 0;
        CheckPrimStatus(rc, "DownloadTableToCollection:fixed_readback");
    }

    void Add(void *host, const void *device_ptr, uint64_t bytes) {
        if (count == sizeof(pending) / sizeof(pending[0])) Flush();
        pending[count++] = TenzzaD2HSpan{host, device_ptr, bytes};
    }
};

DeviceColumn GatherOrUnpackStoreRefVarcharOnGpu(const LogicalType &logical_type,
                                                   const TenzzaColumnView &src_view,
                                                   const int32_t *d_row_ids_or_null,
                                                   uint64_t out_rows, bool allow_null_sentinel,
                                                   int32_t device_id);
DeviceColumn GatherFixedColumnEagerOnGpu(const LogicalType &logical_type, TenzzaDType dtype,
                                         const TenzzaColumnView &src_view, bool alloc_valid_bits,
                                         const int32_t *d_row_ids_or_null, uint64_t out_rows,
                                         bool allow_null_sentinel, int32_t device_id,
                                         const char *op_tag);
DeviceColumn GatherFlatVarcharColumnEagerOnGpu(const DeviceColumn &src, const int32_t *d_row_ids,
                                               uint64_t out_rows, bool allow_null_sentinel,
                                               int32_t device_id);
bool NeedsValidBitsForGather(const DeviceColumn &src, bool allow_null_sentinel, int32_t device_id);
const DeviceColumn &ResolveDeferredBaseCol(const DeviceColumn &col);
DeviceColumn GatherBaseColumnEagerOnGpu(const DeviceColumn &base, const LogicalType &logical_type,
                                        const int32_t *d_row_ids_or_null, uint64_t out_rows,
                                        bool allow_null_sentinel, int32_t device_id);
DeviceColumn MaterializeTransientFixedToFlatOnGpu(const DeviceColumn &src, int32_t device_id);
DeviceColumn GatherTransientFixedColumnOnGpu(const DeviceColumn &src, const int32_t *d_row_ids,
                                             uint64_t out_rows, bool allow_null_sentinel,
                                             int32_t device_id);

void ReadColumnSlab(const DeviceColumn &col, uint64_t row_offset, uint64_t count,
                    int32_t device_id, HostColumnSlab &out_slab, FixedSlabReadback *batch) {
    out_slab.logical_type = col.logical_type;
    out_slab.dtype = col.dtype;
    out_slab.row_count = count;
    out_slab.slab_base_row = row_offset;
    out_slab.first_valid_word = 0ULL;
    out_slab.check_valid = false;
    out_slab.is_sqlnull = (col.logical_type.id() == LogicalTypeId::SQLNULL);
    out_slab.is_varchar = (col.dtype == TENZZA_DTYPE_VARCHAR);
    out_slab.is_native_nested = false;
    out_slab.storage_kind = col.storage_kind;
    out_slab.fixed_vec_dim = 0u;
    out_slab.varchar_base_off = 0u;
    out_slab.nested_base_off = 0u;
    // Reuse fully overwritten storage across successive slabs. Clearing a
    // fixed-width vector before resize would zero the entire buffer again.
    if (out_slab.is_varchar || out_slab.is_sqlnull || col.IsNativeNested() || !count)
        out_slab.raw_bytes.clear();
    if (!col.has_nulls || col.ValidBitsPtr() == nullptr || out_slab.is_sqlnull || !count)
        out_slab.valid_bits.clear();
    out_slab.varchar_offsets.clear();
    out_slab.varchar_chars.clear();
    out_slab.nested_offsets.clear();
    out_slab.nested_children.clear();
    if (count == 0ULL) {
        return;
    }
    if (row_offset + count > col.row_count) {
        throw InternalException("DownloadColumnSlabToHost out-of-bounds range");
    }
    // A gathered store reference has temporary ownership. Variable-width
    // transfers first need the returned offsets to determine the data span.
    if (batch && (col.IsStoreRef() || col.IsNativeNested() || out_slab.is_varchar)) {
        batch->Flush();
        batch = nullptr;
    }
    if (col.IsNativeNested()) {
        DownloadNativeNestedSlabToHost(col, row_offset, count, device_id, out_slab);
        return;
    }
    if (col.IsTransientDict()) {
        if (row_offset == 0ULL && count == col.row_count) { DeviceColumn flat = MaterializeTransientDictToFlatOnGpu(col, device_id); DownloadColumnSlabToHost(flat, 0ULL, count, device_id, out_slab); }
        else { DeviceBuffer ids = MakeArangeI32OnGpu(static_cast<int64_t>(row_offset), count, device_id); DeviceColumn flat = MaterializeTransientDictToFlatOnGpu(GatherTransientDictColumnOnGpu(col, ids.As<int32_t>(), count, false, device_id), device_id); DownloadColumnSlabToHost(flat, 0ULL, count, device_id, out_slab); }
        return;
    }
    if (col.IsTransientCompressedFixed()) { DeviceColumn flat = MaterializeTransientFixedToFlatOnGpu(col, device_id); DownloadColumnSlabToHost(flat, row_offset, count, device_id, out_slab); return; }
    if (col.IsDeferredLineage()) {
        const DeviceColumn &base = ResolveDeferredBaseCol(col);
        DeviceColumn flat_slice = GatherBaseColumnEagerOnGpu(
            base, col.logical_type, col.indexed_row_ids.As<int32_t>() + row_offset, count,
            col.indexed_allow_null_sentinel, device_id);
        DownloadColumnSlabToHost(flat_slice, 0ULL, count, device_id, out_slab);
        return;
    }
    if (col.IsIndexedStoreRef()) {
        DeviceColumn flat_slice =
            (col.dtype == TENZZA_DTYPE_VARCHAR)
                ? GatherOrUnpackStoreRefVarcharOnGpu(
                      col.logical_type, col.MakeBaseStoreView(),
                      col.indexed_row_ids.As<int32_t>() + row_offset, count,
                      col.indexed_allow_null_sentinel, device_id)
                : GatherFixedColumnEagerOnGpu(
                      col.logical_type, col.dtype, col.MakeBaseStoreView(),
                      NeedsValidBitsForGather(col, col.indexed_allow_null_sentinel, device_id),
                      col.indexed_row_ids.As<int32_t>() + row_offset, count,
                      col.indexed_allow_null_sentinel, device_id,
                      "ReadColumnSlab:indexed_fixed");
        DownloadColumnSlabToHost(flat_slice, 0ULL, count, device_id, out_slab);
        return;
    }
    if (col.IsDirectStoreRef()) {
        DeviceBuffer batch_ids =
            MakeArangeI32OnGpu(static_cast<int64_t>(row_offset), count, device_id);
        DeviceColumn flat_slice =
            (col.dtype == TENZZA_DTYPE_VARCHAR)
                ? GatherOrUnpackStoreRefVarcharOnGpu(col.logical_type, col.MakeBaseStoreView(),
                                                     batch_ids.As<int32_t>(), count, false,
                                                     device_id)
                : GatherFixedColumnEagerOnGpu(
                      col.logical_type, col.dtype, col.MakeBaseStoreView(),
                      NeedsValidBitsForGather(col, false, device_id), batch_ids.As<int32_t>(), count,
                      false, device_id, "ReadColumnSlab:direct_fixed");
        DownloadColumnSlabToHost(flat_slice, 0ULL, count, device_id, out_slab);
        return;
    }
    if (out_slab.is_sqlnull) {
        return;
    }
    const PrimitivesApiTable &api = batch ? batch->api : RequirePrimitivesApi();
    auto read = [&](void *dst, const void *src, uint64_t bytes, const char *name) {
        if (batch) batch->Add(dst, src, bytes);
        else CheckPrimStatus(api.memcpy_d2h(dst, src, bytes, device_id), name);
    };
    out_slab.check_valid = col.has_nulls && !col.valid_bits.Empty();
    if (out_slab.check_valid) {
        out_slab.first_valid_word = row_offset >> 6;
        const uint64_t last_word = (row_offset + count - 1ULL) >> 6;
        const uint64_t num_words = (last_word - out_slab.first_valid_word) + 1ULL;
        out_slab.valid_bits.resize(static_cast<size_t>(num_words));
        const uint64_t *d_valid_ptr = col.valid_bits.As<uint64_t>() + out_slab.first_valid_word;
        read(out_slab.valid_bits.data(), d_valid_ptr, num_words * sizeof(uint64_t),
             "DownloadColumnSlabToHost:valid_bits");
    }
    if (out_slab.is_varchar) {
        if (col.byte_count == 0ULL) {
            return;
        }
        out_slab.varchar_offsets.assign(static_cast<size_t>(count + 1ULL), 0u);
        const uint32_t *d_off_ptr = col.offsets.As<uint32_t>() + row_offset;
        CheckPrimStatus(api.memcpy_d2h(out_slab.varchar_offsets.data(), d_off_ptr,
                                      (count + 1ULL) * sizeof(uint32_t), device_id),
                       "DownloadColumnSlabToHost:varchar_offsets");
        out_slab.varchar_base_off = out_slab.varchar_offsets[0];
        const uint32_t end_off = out_slab.varchar_offsets[static_cast<size_t>(count)];
        const uint32_t span =
            (end_off >= out_slab.varchar_base_off) ? (end_off - out_slab.varchar_base_off) : 0u;
        out_slab.varchar_chars.resize(static_cast<size_t>(span));
        if (span > 0u) {
            const uint8_t *d_char_ptr = col.data.As<uint8_t>() + out_slab.varchar_base_off;
            CheckPrimStatus(api.memcpy_d2h(out_slab.varchar_chars.data(), d_char_ptr, span,
                                          device_id),
                           "DownloadColumnSlabToHost:varchar_data");
        }
        return;
    }
    const uint64_t elem_sz = DTypeElementBytes(col.dtype);
    out_slab.raw_bytes.resize(static_cast<size_t>(count * elem_sz));
    const uint8_t *d_src_ptr = col.data.As<uint8_t>() + (row_offset * elem_sz);
    read(out_slab.raw_bytes.data(), d_src_ptr, count * elem_sz, "DownloadColumnSlabToHost:data");
}

} // namespace

void DownloadColumnSlabToHost(const DeviceColumn &col, uint64_t row_offset, uint64_t count,
                                 int32_t device_id, HostColumnSlab &out_slab) {
    ReadColumnSlab(col, row_offset, count, device_id, out_slab, nullptr);
}

// Copy the active validity bits only. Reads may start between words for
// sliced tables; avoid reading a second word when the tail fits in the first.
static void CopyFixedValidity(const HostColumnSlab &slab, uint64_t offset,
                              uint64_t count, ValidityMask &mask) {
    if (!slab.check_valid) return;
    const uint64_t row = slab.slab_base_row + offset;
    const auto *src = slab.valid_bits.data() + ((row >> 6u) - slab.first_valid_word);
    const uint64_t full = count >> 6u, rem = count & 63u, shift = row & 63u;
    mask.EnsureWritable();
    auto *dst = mask.GetData();
    if (!shift) {
        std::memcpy(dst, src, full * sizeof(uint64_t));
    } else {
        for (uint64_t i = 0; i < full; ++i)
            dst[i] = (src[i] >> shift) | (src[i + 1] << (64u - shift));
    }
    if (rem) {
        uint64_t bits = src[full] >> shift;
        if (shift + rem > 64u) bits |= src[full + 1] << (64u - shift);
        const uint64_t tail = ValidityMask::EntryWithValidBits(rem);
        dst[full] = (dst[full] & ~tail) | (bits & tail);
    }
}

void CopyHostSlabToVector(const HostColumnSlab &slab, uint64_t local_offset, uint64_t count,
                          Vector &dst_vec) {
    if (count == 0ULL) {
        return;
    }
    if (local_offset + count > slab.row_count) {
        throw InternalException("CopyHostSlabToVector out-of-bounds range");
    }
    if (slab.is_native_nested) {
        CopyNativeNestedSlabToVector(slab, local_offset, count, dst_vec);
        return;
    }
    ValidityMask &dst_valid = FlatVector::Validity(dst_vec);
    if (slab.is_sqlnull) {
        dst_valid.SetAllInvalid(static_cast<idx_t>(count));
        return;
    }
    if (!dst_valid.AllValid() && (!slab.check_valid || slab.is_varchar))
        dst_valid.SetAllValid(static_cast<idx_t>(count));
    auto is_row_valid = [&](uint64_t i) -> bool {
        if (!slab.check_valid) {
            return true;
        }
        const uint64_t global_r = slab.slab_base_row + local_offset + i;
        const uint64_t w = (global_r >> 6) - slab.first_valid_word;
        return ((slab.valid_bits[static_cast<size_t>(w)] >> (global_r & 63ULL)) & 1ULL) != 0ULL;
    };
    const ColumnTypeInfo info = ResolveColumnType(slab.logical_type);
    if (!info.Supported() || info.dtype != slab.dtype || dst_vec.GetType() != slab.logical_type)
        throw InternalException("Wrong physical or logical result type for " + slab.logical_type.ToString());
    if (slab.is_varchar) {
        const bool nested = info.encoding == ColumnValueEncoding::NESTED;
        auto *dst = nested ? nullptr : FlatVector::GetData<string_t>(dst_vec);
        for (uint64_t i = 0; i < count; ++i) {
            if (!is_row_valid(i)) {
                FlatVector::SetNull(dst_vec, i, true);
                continue;
            }
            const auto &off = slab.varchar_offsets;
            const uint32_t start = off.empty() ? 0u : off[local_offset + i] - slab.varchar_base_off;
            const uint32_t end = off.empty() ? 0u : off[local_offset + i + 1u] - slab.varchar_base_off;
            if (start > end || end > slab.varchar_chars.size() || (nested && start == end))
                throw InternalException("Invalid variable-width GPU result offsets");
            const char *ptr = start == end ? "" : slab.varchar_chars.data() + start;
            if (nested) {
                CreateSortKeyHelpers::DecodeSortKey(string_t(ptr, end - start), dst_vec, i, NestedKeyOrder());
            } else {
                dst[i] = StringVector::AddStringOrBlob(dst_vec, ptr, end - start);
            }
        }
        return;
    }
    const uint64_t elem_sz = DTypeElementBytes(slab.dtype);
    const uint8_t *base_ptr = slab.raw_bytes.data() + static_cast<size_t>(local_offset * elem_sz);
    CopyFixedValidity(slab, local_offset, count, dst_valid);
    const auto physical = slab.logical_type.InternalType();
    // Both structs store the unsigned low word first, then the signed high word.
    static_assert(sizeof(hugeint_t) == sizeof(TenzzaI128) &&
                  offsetof(hugeint_t, lower) == offsetof(TenzzaI128, lo) &&
                  offsetof(hugeint_t, upper) == offsetof(TenzzaI128, hi),
                  "Incompatible native HUGEINT layout");
    if (info.encoding == ColumnValueEncoding::DECIMAL &&
        (physical == PhysicalType::INT16 || physical == PhysicalType::INT32)) {
        const auto *src = reinterpret_cast<const int64_t *>(base_ptr);
        if (physical == PhysicalType::INT16) {
            auto *dst = FlatVector::GetData<int16_t>(dst_vec);
            for (uint64_t i = 0; i < count; ++i) dst[i] = static_cast<int16_t>(src[i]);
        } else {
            auto *dst = FlatVector::GetData<int32_t>(dst_vec);
            for (uint64_t i = 0; i < count; ++i) dst[i] = static_cast<int32_t>(src[i]);
        }
        return;
    }
    if (slab.dtype == TENZZA_DTYPE_BOOL) {
        auto *dst = FlatVector::GetData<bool>(dst_vec);
        for (uint64_t i = 0; i < count; ++i) dst[i] = base_ptr[i] != 0u;
        if (slab.check_valid) {
            for (uint64_t i = 0; i < count; i += 64u) {
                const uint64_t tail = ValidityMask::EntryWithValidBits(std::min<uint64_t>(64u, count - i));
                ClearFixedNulls<1u>(reinterpret_cast<uint8_t *>(dst + i),
                                    tail & ~dst_valid.GetValidityEntryUnsafe(i >> 6));
            }
        }
        return;
    }
    const auto *src = reinterpret_cast<const TenzzaI128 *>(base_ptr);
    if (info.encoding == ColumnValueEncoding::BIASED_U128) {
        auto *dst = FlatVector::GetData<uhugeint_t>(dst_vec);
        for (uint64_t i = 0; i < count; ++i) dst[i] = UnpackUnsigned128(src[i]);
        return;
    }
    if (info.encoding == ColumnValueEncoding::INTERVAL_FIELDS) {
        auto *dst = FlatVector::GetData<interval_t>(dst_vec);
        for (uint64_t i = 0; i < count; ++i) dst[i] = UnpackTenzzaInterval(src[i]);
        return;
    }
    if (GetTypeIdSize(physical) != elem_sz)
        throw InternalException("Invalid result element size for " + slab.logical_type.ToString());
    std::memcpy(FlatVector::GetData<uint8_t>(dst_vec), base_ptr, static_cast<size_t>(count * elem_sz));
}

void DownloadColumnToVector(const DeviceColumn &col, uint64_t row_offset, uint64_t count,
                               int32_t device_id, Vector &dst_vec) {
    if (count == 0ULL) {
        return;
    }
    HostColumnSlab slab;
    DownloadColumnSlabToHost(col, row_offset, count, device_id, slab);
    CopyHostSlabToVector(slab, 0ULL, count, dst_vec);
}

void DownloadTableToCollection(ClientContext &ctx, const DeviceTable &src,
                                  int32_t device_id, ColumnDataCollection &dst) {
    if (src.row_count == 0ULL) {
        return;
    }
    const size_t ncols = src.columns.size();
    if (dst.ColumnCount() != ncols) {
        throw InternalException("DownloadTableToCollection column count mismatch");
    }

    ColumnDataAppendState append_state;
    dst.InitializeAppend(append_state);
    DataChunk chunk;
    chunk.Initialize(Allocator::Get(ctx), dst.Types());

    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    if (src.has_filter_bitmask) {
        if (src.has_filter_surviving_count && src.filter_surviving_count == 0ULL) {
            return;
        }
        DeviceBuffer d_ids_storage;
        const int32_t *d_ids_ptr = nullptr;
        uint64_t surviving = 0ULL;
        const bool reuse_cached_ids =
            src.device_id == device_id && src.has_filter_surviving_count &&
            !src.filter_surviving_row_ids.Empty() && src.filter_surviving_count <= src.row_count &&
            src.filter_surviving_count * sizeof(uint32_t) <=
                src.filter_surviving_row_ids.SizeBytes();
        if (reuse_cached_ids) {
            d_ids_ptr = src.filter_surviving_row_ids.As<int32_t>();
            surviving = src.filter_surviving_count;
        } else {
            const PrimitivesApiTable &api = RequirePrimitivesApi();
            const uint64_t ids_cap =
                (src.has_filter_surviving_count && src.filter_surviving_count <= src.row_count)
                    ? std::max<uint64_t>(1ULL, src.filter_surviving_count)
                    : src.row_count;
            d_ids_storage.Allocate(ids_cap * sizeof(uint32_t), device_id);
            CheckPrimStatus(api.select_nonzero(nullptr, src.filter_bitmask.As<uint64_t>(),
                                              src.row_count, d_ids_storage.As<uint32_t>(),
                                              &surviving, device_id),
                           "DownloadTableToCollection:select_nonzero");
            d_ids_ptr = d_ids_storage.As<int32_t>();
        }
        const uint64_t slab_cap = batch_cap * 64ULL;
        std::vector<HostColumnSlab> slabs(ncols);
        const vector<idx_t> empty_pm;
        for (uint64_t slab_off = 0ULL; slab_off < surviving; slab_off += slab_cap) {
            CheckQueryCancelled(ctx);
            const uint64_t slab_rows = std::min<uint64_t>(slab_cap, surviving - slab_off);
            const int32_t *slab_ids = d_ids_ptr + slab_off;
            DeviceTable gathered_slab = GatherTableProjected(
                src, empty_pm, nullptr, slab_ids, slab_rows, false, device_id, true);
            if (ncols) {
                const auto &api = RequirePrimitivesApi();
                FixedSlabReadback queue(api, device_id);
                auto *batch =
                    device_id == 0 && api.memcpy_d2h_batch && ncols > 1u ? &queue : nullptr;
                for (size_t c = 0; c < ncols; ++c) {
                    ReadColumnSlab(gathered_slab.columns[c], 0ULL, slab_rows, device_id, slabs[c],
                                   batch);
                }
                queue.Flush();
            }
            for (uint64_t local_off = 0ULL; local_off < slab_rows; local_off += batch_cap) {
                const uint64_t batch = std::min<uint64_t>(batch_cap, slab_rows - local_off);
                chunk.Reset();
                for (size_t c = 0; c < ncols; ++c) {
                    CopyHostSlabToVector(slabs[c], local_off, batch, chunk.data[c]);
                }
                chunk.SetCardinality(static_cast<idx_t>(batch));
                dst.Append(append_state, chunk);
            }
        }
        return;
    }

    size_t deferred_or_store_fixed = 0u;
    for (size_t c = 0u; c < ncols; ++c) {
        const DeviceColumn &sc = src.columns[c];
        if (sc.dtype != TENZZA_DTYPE_VARCHAR && sc.IsStoreRef() && !sc.IsTransientDict() && !sc.IsTransientCompressedFixed()) {
            ++deferred_or_store_fixed;
        }
    }
    const bool batch_materialize_slabs = (deferred_or_store_fixed >= 2u);
    const uint64_t slab_cap = batch_cap * 64ULL;
    std::vector<HostColumnSlab> slabs(ncols);
    std::vector<uint8_t> mat_mask;
    for (uint64_t slab_off = 0ULL; slab_off < src.row_count; slab_off += slab_cap) {
        CheckQueryCancelled(ctx);
        const uint64_t slab_rows = std::min<uint64_t>(slab_cap, src.row_count - slab_off);
        if (ncols) {
            const auto &api = RequirePrimitivesApi();
            FixedSlabReadback queue(api, device_id);
            auto *batch = device_id == 0 && api.memcpy_d2h_batch && ncols > 1u ? &queue : nullptr;
            if (batch_materialize_slabs) {
                DeviceTable mat_slab =
                    MaterializeTableSliceOnGpu(src, slab_off, slab_rows, device_id, &mat_mask);
                for (size_t c = 0u; c < ncols; ++c) {
                    const uint64_t col_off =
                        (c < mat_mask.size() && mat_mask[c] != 0u) ? 0ULL : slab_off;
                    ReadColumnSlab(mat_slab.columns[c], col_off, slab_rows, device_id, slabs[c],
                                   batch);
                }
                queue.Flush();
            } else {
                for (size_t c = 0; c < ncols; ++c)
                    ReadColumnSlab(src.columns[c], slab_off, slab_rows, device_id, slabs[c], batch);
                queue.Flush();
            }
        }
        for (uint64_t local_off = 0ULL; local_off < slab_rows; local_off += batch_cap) {
            const uint64_t batch = std::min<uint64_t>(batch_cap, slab_rows - local_off);
            chunk.Reset();
            for (size_t c = 0; c < ncols; ++c) {
                CopyHostSlabToVector(slabs[c], local_off, batch, chunk.data[c]);
            }
            chunk.SetCardinality(static_cast<idx_t>(batch));
            dst.Append(append_state, chunk);
        }
    }
}

// ============================================================================
// Resident GpuColumnStore Unpack, Gather, Clone, Slice & Bitmask Helpers
// ============================================================================

namespace {

struct GatherBridgeTelemetryAtomics {
    std::atomic<uint64_t> null_free_fixed_gathers{0ULL};
    std::atomic<uint64_t> nullable_fixed_gathers{0ULL};
    std::atomic<uint64_t> table_batched_gathers{0ULL};
    std::atomic<uint64_t> table_batched_columns{0ULL};
    std::atomic<uint64_t> table_batch_syncs{0ULL};
    std::atomic<uint64_t> varchar_flat_single_pass_gathers{0ULL};
    std::atomic<uint64_t> varchar_store_ref_gathers{0ULL};
    std::atomic<uint64_t> late_mat_deferred_cols{0ULL};
    std::atomic<uint64_t> late_mat_row_id_shares{0ULL};
    std::atomic<uint64_t> late_mat_row_id_composes{0ULL};
    std::atomic<uint64_t> late_mat_payload_gather_cols{0ULL};
    std::atomic<uint64_t> late_mat_payload_gather_rows{0ULL};
    std::atomic<uint64_t> late_mat_single_col_materializes{0ULL};
    std::atomic<uint64_t> late_mat_single_col_materialize_rows{0ULL};
};

GatherBridgeTelemetryAtomics &GetGatherBridgeTelemetryAtomics() {
    static GatherBridgeTelemetryAtomics inst;
    return inst;
}

uint64_t NextTableLineageId() {
    static std::atomic<uint64_t> counter(1ULL);
    return counter.fetch_add(1ULL, std::memory_order_relaxed);
}

const DeviceColumn &ResolveDeferredBaseCol(const DeviceColumn &col) {
    if (!col.IsDeferredLineage() || !col.deferred_source || !col.deferred_source->base_table ||
        col.deferred_col_idx >= col.deferred_source->base_table->columns.size()) {
        throw InternalException("Invalid DeferredLineage column reference");
    }
    return col.deferred_source->base_table->columns[col.deferred_col_idx];
}

inline bool CanDeferStoreRefColumn(const DeviceColumn &col) {
    if (!col.IsGpuColumnStoreRef() || col.row_count == 0ULL ||
        col.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    if (col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && col.dtype == TENZZA_DTYPE_I128) {
        return false;
    }
    return col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF ||
           col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
           col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF;
}

inline bool CanDeferFlatColumn(const DeviceColumn &col) {
    return col.IsFlat() && !col.IsNativeNested() &&
           col.logical_type.id() != LogicalTypeId::SQLNULL && col.row_count > 0ULL &&
           col.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
}

inline bool QueryStoreRefViewHasNulls(const TenzzaColumnView &src_view, int32_t device_id) {
    if (device_id != 0) {
        return src_view.has_nulls != 0u;
    }
    const bool is_store_ref =
        (src_view.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF ||
         src_view.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
         src_view.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    if (!is_store_ref) {
        return src_view.has_nulls != 0u;
    }
    const PrimitivesApiTable &api = GetPrimitivesApi();
    if (!api.library_loaded || api.gather == nullptr) {
        return src_view.has_nulls != 0u;
    }
    TenzzaColumnView query_dst;
    std::memset(&query_dst, 0, sizeof(query_dst));
    query_dst.dtype = src_view.dtype;
    query_dst.storage_kind = TENZZA_STORAGE_FLAT;
    query_dst._reserved_m2 = gather_bridge_protocol::kQueryStoreHasNullsTag;
    const int32_t rc = api.gather(&src_view, nullptr, 0ULL, 0u, &query_dst, device_id);
    if (rc != TENZZA_PRIM_OK ||
        (query_dst._reserved_m2 != 0ULL && query_dst._reserved_m2 != 1ULL)) {
        return src_view.has_nulls != 0u;
    }
    return query_dst._reserved_m2 != 0ULL;
}

bool NeedsValidBitsForGather(const DeviceColumn &src, bool allow_null_sentinel,
                             int32_t device_id) {
    if (allow_null_sentinel || src.ValidBitsPtr() != nullptr) {
        return true;
    }
    if (!src.has_nulls) {
        return false;
    }
    if (src.IsGpuColumnStoreRef()) {
        return QueryStoreRefViewHasNulls(src.MakeBaseStoreView(), device_id);
    }
    return true;
}

inline bool IsFixedBatchRootCandidate(const DeviceColumn &root, uint64_t out_rows) {
    if (out_rows == 0ULL || root.row_count == 0ULL) return false;
    if (root.dtype == TENZZA_DTYPE_VARCHAR) return false;
    if (root.logical_type.id() == LogicalTypeId::SQLNULL) return false;
    if (root.IsNativeNested() || root.IsTransientDict() || root.IsTransientCompressedFixed() || root.IsDeferredLineage()) return false;
    if (root.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && root.dtype == TENZZA_DTYPE_I128) {
        return false;
    }
    return root.IsFlat() || root.IsGpuColumnStoreRef();
}

DeviceColumn GatherFixedColumnEagerOnGpu(const LogicalType &logical_type, TenzzaDType dtype,
                                         const TenzzaColumnView &src_view, bool alloc_valid_bits,
                                         const int32_t *d_row_ids_or_null, uint64_t out_rows,
                                         bool allow_null_sentinel, int32_t device_id,
                                         const char *op_tag) {
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    DeviceColumn dst =
        AllocateDeviceColumn(logical_type, dtype, out_rows, 0ULL, alloc_valid_bits, device_id);
    TenzzaColumnView dst_view = dst.MakeMutableView();
    CheckPrimStatus(api.gather(&src_view, d_row_ids_or_null, out_rows,
                               allow_null_sentinel ? 1u : 0u, &dst_view, device_id),
                    op_tag);
    if (dst_view.has_nulls != 0u && dst.valid_bits.Empty()) {
        dst.valid_bits.Allocate(BitmaskWordCount(out_rows) * sizeof(uint64_t), device_id);
        dst_view = dst.MakeMutableView();
        CheckPrimStatus(api.gather(&src_view, d_row_ids_or_null, out_rows,
                                   allow_null_sentinel ? 1u : 0u, &dst_view, device_id),
                        "GatherFixed:nullable_retry");
        GetGatherBridgeTelemetryAtomics().nullable_fixed_gathers.fetch_add(
            1ULL, std::memory_order_relaxed);
    } else if (!alloc_valid_bits) {
        GetGatherBridgeTelemetryAtomics().null_free_fixed_gathers.fetch_add(
            1ULL, std::memory_order_relaxed);
    } else {
        GetGatherBridgeTelemetryAtomics().nullable_fixed_gathers.fetch_add(
            1ULL, std::memory_order_relaxed);
    }
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    return dst;
}

DeviceColumn GatherFlatVarcharColumnEagerOnGpu(const DeviceColumn &src, const int32_t *d_row_ids,
                                               uint64_t out_rows, bool allow_null_sentinel,
                                               int32_t device_id) {
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    const bool alloc_valid_bits = NeedsValidBitsForGather(src, allow_null_sentinel, device_id);
    if (src.byte_count == 0ULL) {
        DeviceColumn dst = AllocateDeviceColumn(src.logical_type, TENZZA_DTYPE_VARCHAR, out_rows,
                                                0ULL, alloc_valid_bits, device_id);
        TenzzaColumnView src_view = src.MakeView();
        TenzzaColumnView dst_view = dst.MakeMutableView();
        CheckPrimStatus(api.gather(&src_view, d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                                   &dst_view, device_id),
                        "GatherColumn(VARCHAR:empty):gather");
        if (dst_view.has_nulls != 0u && dst.valid_bits.Empty()) {
            dst.valid_bits.Allocate(BitmaskWordCount(out_rows) * sizeof(uint64_t), device_id);
            dst_view = dst.MakeMutableView();
            CheckPrimStatus(api.gather(&src_view, d_row_ids, out_rows,
                                       allow_null_sentinel ? 1u : 0u, &dst_view, device_id),
                            "GatherColumn(VARCHAR:empty):gather_nullable_retry");
        }
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        return dst;
    }
    DeviceColumn dst;
    dst.logical_type = src.logical_type;
    dst.dtype = TENZZA_DTYPE_VARCHAR;
    dst.row_count = out_rows;
    dst.byte_count = 0ULL;
    dst.has_nulls = false;
    dst.device_id = device_id;
    dst.storage_kind = TENZZA_STORAGE_FLAT;
    dst.offsets.Allocate((out_rows + 1ULL) * sizeof(uint32_t), device_id);
    dst.lengths.Allocate(out_rows * sizeof(uint32_t), device_id);
    if (alloc_valid_bits) {
        dst.valid_bits.Allocate(BitmaskWordCount(out_rows) * sizeof(uint64_t), device_id);
    }

    const TenzzaColumnView src_view = src.MakeView();
    TenzzaColumnView probe_view = dst.MakeMutableView();
    probe_view.d_data = nullptr;
    probe_view.byte_count = 0ULL;
    probe_view._reserved_m2 = gather_bridge_protocol::kVarcharProbeReqTag;
    int32_t probe_rc = api.gather(&src_view, d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                                  &probe_view, device_id);
    if (probe_rc == TENZZA_PRIM_ERR_OVERFLOW) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: GatherColumn(VARCHAR):probe: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    CheckPrimStatus(probe_rc, "GatherColumn(VARCHAR):probe");
    if (probe_view.has_nulls != 0u && dst.valid_bits.Empty()) {
        dst.valid_bits.Allocate(BitmaskWordCount(out_rows) * sizeof(uint64_t), device_id);
        probe_view = dst.MakeMutableView();
        probe_view.d_data = nullptr;
        probe_view.byte_count = 0ULL;
        probe_view._reserved_m2 = gather_bridge_protocol::kVarcharProbeReqTag;
        probe_rc = api.gather(&src_view, d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                              &probe_view, device_id);
        if (probe_rc == TENZZA_PRIM_ERR_OVERFLOW) {
            throw FlatVarcharOverflowException(
                "NATIVE_PLAN_UNAVAILABLE: GatherColumn(VARCHAR):probe: materialized flat VARCHAR output exceeds 32-bit offset limit");
        }
        CheckPrimStatus(probe_rc, "GatherColumn(VARCHAR):probe_nullable_retry");
    }
    GetGatherBridgeTelemetryAtomics().varchar_flat_single_pass_gathers.fetch_add(
        1ULL, std::memory_order_relaxed);

    const uint64_t total_bytes = probe_view.byte_count;
    if (total_bytes == 0ULL) {
        dst.data.Allocate(16ULL, device_id);
        dst.byte_count = 0ULL;
        dst.row_count = probe_view.row_count;
        dst.has_nulls = (probe_view.has_nulls != 0u);
        return dst;
    }

    dst.data.Allocate(total_bytes, device_id);
    dst.byte_count = total_bytes;
    dst.has_nulls = (probe_view.has_nulls != 0u);
    TenzzaColumnView copy_view = probe_view;
    copy_view.d_data = dst.data.Data();
    copy_view.byte_count = total_bytes;
    CheckPrimStatus(api.gather(&src_view, d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                               &copy_view, device_id),
                    "GatherColumn(VARCHAR):copy");
    dst.row_count = copy_view.row_count;
    dst.byte_count = copy_view.byte_count;
    dst.has_nulls = (copy_view.has_nulls != 0u);
    return dst;
}

DeviceColumn MaterializeTransientFixedToFlatOnGpu(const DeviceColumn &src, int32_t device_id) {
    if (!src.IsTransientCompressedFixed()) return ShareColumn(src);
    if (src.row_count == 0ULL) return AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, false, device_id);
    if (src.data.Empty() || src.dict_cardinality == 0u) throw InternalException("Invalid transient compressed fixed carrier");
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    TenzzaColumnView dv; std::memset(&dv, 0, sizeof(dv));
    dv.d_data = src.data.Data(); dv.d_valid_bits = src.dict_valid_bits.As<uint64_t>(); dv.row_count = src.dict_cardinality;
    dv.dtype = static_cast<int32_t>(src.dtype); dv.storage_kind = TENZZA_STORAGE_FLAT; dv.has_nulls = !src.dict_valid_bits.Empty() ? 1u : 0u;
    const bool nv = src.has_nulls || src.ValidBitsPtr() != nullptr || !src.dict_valid_bits.Empty();
    DeviceColumn dst;
    if (src.IsFixedTransientDict()) {
        if (!src.DictCodesPtr()) throw InternalException("FIXED_DICT_TRANSIENT missing dict_codes");
        dst = GatherFixedColumnEagerOnGpu(src.logical_type, src.dtype, dv, nv, reinterpret_cast<const int32_t *>(src.DictCodesPtr()), src.row_count, nv, device_id, "MaterializeFixedDictTransient");
    } else if (!src.lengths.Empty() && api.repeat_interleave) {
        dst = AllocateDeviceColumn(src.logical_type, src.dtype, src.row_count, 0ULL, nv, device_id);
        TenzzaColumnView tv = dst.MakeMutableView();
        CheckPrimStatus(api.repeat_interleave(&dv, src.lengths.As<uint32_t>(), src.row_count, &tv, device_id), "MaterializeTransientRle:repeat");
        dst.row_count = tv.row_count; dst.has_nulls = (tv.has_nulls != 0u);
    } else if (!src.offsets.Empty() && api.binary_search) {
        DeviceBuffer ar = MakeArangeI32OnGpu(0LL, src.row_count, device_id), rids(src.row_count * sizeof(uint32_t), device_id);
        TenzzaColumnView av, ov; std::memset(&av, 0, sizeof(av)); std::memset(&ov, 0, sizeof(ov));
        av.d_data = ar.Data(); av.row_count = src.row_count; av.dtype = TENZZA_DTYPE_U32; av.storage_kind = TENZZA_STORAGE_FLAT;
        ov.d_data = src.offsets.Data(); ov.row_count = src.dict_cardinality; ov.dtype = TENZZA_DTYPE_U32; ov.storage_kind = TENZZA_STORAGE_FLAT;
        CheckPrimStatus(api.binary_search(&ov, &av, TENZZA_BSEARCH_UPPER_BOUND, rids.As<uint32_t>(), device_id), "MaterializeTransientRle:bsearch");
        dst = GatherFixedColumnEagerOnGpu(src.logical_type, src.dtype, dv, nv, rids.As<int32_t>(), src.row_count, false, device_id, "MaterializeTransientRle:gather");
    } else { throw InternalException("TRANSIENT_RLE missing lengths/offsets or primitive"); }
    if (const uint64_t *sv = src.ValidBitsPtr()) {
        if (dst.valid_bits.Empty()) dst.valid_bits.Allocate(BitmaskWordCount(src.row_count) * sizeof(uint64_t), device_id);
        if (dst.has_nulls) {
            TenzzaColumnView va, vb, vd; std::memset(&va, 0, sizeof(va));
            va.d_valid_bits = dst.valid_bits.As<uint64_t>(); va.row_count = src.row_count; va.dtype = TENZZA_DTYPE_U8; va.storage_kind = TENZZA_STORAGE_FLAT; va.has_nulls = 1u;
            vb = va; vb.d_valid_bits = const_cast<uint64_t *>(sv); vd = va;
            CheckPrimStatus(api.elementwise_where(TENZZA_EW_VALIDITY_AND, nullptr, &va, &vb, 0LL, 0LL, &vd, device_id), "MaterializeTransientFixed:valid_and");
        } else CheckPrimStatus(DeviceMemcpyD2D(api, dst.valid_bits.Data(), sv, BitmaskWordCount(src.row_count) * sizeof(uint64_t), device_id), "MaterializeTransientFixed:valid_copy");
        dst.has_nulls = true;
    }
    return dst;
}
DeviceColumn GatherTransientFixedColumnOnGpu(const DeviceColumn &src, const int32_t *d_row_ids, uint64_t out_rows, bool allow_null_sentinel, int32_t device_id) {
    if (!out_rows) return AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, device_id);
    if (src.IsFixedTransientDict() && d_row_ids && src.DictCodesPtr()) {
        TenzzaColumnView cv; std::memset(&cv, 0, sizeof(cv));
        cv.d_data = const_cast<uint32_t *>(src.DictCodesPtr()); cv.d_valid_bits = const_cast<uint64_t *>(src.ValidBitsPtr());
        cv.row_count = src.row_count; cv.dtype = TENZZA_DTYPE_U32; cv.storage_kind = TENZZA_STORAGE_FLAT; cv.has_nulls = cv.d_valid_bits ? 1u : 0u;
        DeviceColumn gc = GatherFixedColumnEagerOnGpu(LogicalType::UINTEGER, TENZZA_DTYPE_U32, cv, allow_null_sentinel || cv.d_valid_bits != nullptr, d_row_ids, out_rows, allow_null_sentinel, device_id, "GatherFixedDictTransient:codes");
        DeviceColumn out; out.logical_type = src.logical_type; out.dtype = src.dtype; out.row_count = out_rows; out.device_id = device_id;
        out.storage_kind = TENZZA_STORAGE_FIXED_DICT_TRANSIENT; out.data = src.data.Share(); out.dict_valid_bits = src.dict_valid_bits.Share();
        out.dict_cardinality = src.dict_cardinality; out.dict_is_canonical = src.dict_is_canonical; out.dict_is_sorted_lex = src.dict_is_sorted_lex;
        out.dict_codes = std::move(gc.data); out.valid_bits = std::move(gc.valid_bits); out.has_nulls = src.has_nulls || allow_null_sentinel || gc.has_nulls;
        return out;
    }
    DeviceColumn flat = MaterializeTransientFixedToFlatOnGpu(src, device_id);
    return !d_row_ids ? std::move(flat) : GatherFixedColumnEagerOnGpu(flat.logical_type, flat.dtype, flat.MakeView(), NeedsValidBitsForGather(flat, allow_null_sentinel, device_id), d_row_ids, out_rows, allow_null_sentinel, device_id, "GatherTransientFixed:flat");
}

DeviceColumn GatherBaseColumnEagerOnGpu(const DeviceColumn &base, const LogicalType &logical_type,
                                        const int32_t *d_row_ids_or_null, uint64_t out_rows,
                                        bool allow_null_sentinel, int32_t device_id) {
    if (out_rows == 0ULL) {
        return AllocateDeviceColumn(logical_type, base.dtype, 0ULL, 0ULL, true, device_id);
    }
    if (base.row_count == 0ULL) {
        if (allow_null_sentinel) {
            return MakeAllNullColumnOnGpu(logical_type, out_rows, device_id);
        }
        throw InternalException("GatherBaseColumnEagerOnGpu: empty base source");
    }
    if (logical_type.id() == LogicalTypeId::SQLNULL) {
        return MakeAllNullColumnOnGpu(logical_type, out_rows, device_id);
    }
    if (base.IsNativeNested()) {
        DeviceColumn out = GatherNativeNestedColumnOnGpu(base, d_row_ids_or_null, out_rows,
                                                         allow_null_sentinel, device_id);
        out.logical_type = logical_type;
        return out;
    }
    if (base.IsTransientDict()) { DeviceColumn out = GatherTransientDictColumnOnGpu(base, d_row_ids_or_null, out_rows, allow_null_sentinel, device_id); out.logical_type = logical_type; return out; }
    if (base.IsTransientCompressedFixed()) { DeviceColumn out = GatherTransientFixedColumnOnGpu(base, d_row_ids_or_null, out_rows, allow_null_sentinel, device_id); out.logical_type = logical_type; return out; }
    if (base.IsGpuColumnStoreRef()) {
        if (base.dtype == TENZZA_DTYPE_VARCHAR) {
            return GatherOrUnpackStoreRefVarcharOnGpu(logical_type, base.MakeBaseStoreView(),
                                                      d_row_ids_or_null, out_rows,
                                                      allow_null_sentinel, device_id);
        }
        return GatherFixedColumnEagerOnGpu(
            logical_type, base.dtype, base.MakeBaseStoreView(),
            NeedsValidBitsForGather(base, allow_null_sentinel, device_id), d_row_ids_or_null,
            out_rows, allow_null_sentinel, device_id, "GatherBaseColumn:store_fixed");
    }
    if (base.dtype == TENZZA_DTYPE_VARCHAR) {
        DeviceColumn out = GatherFlatVarcharColumnEagerOnGpu(base, d_row_ids_or_null, out_rows,
                                                             allow_null_sentinel, device_id);
        out.logical_type = logical_type;
        return out;
    }
    return GatherFixedColumnEagerOnGpu(
        logical_type, base.dtype, base.MakeView(),
        NeedsValidBitsForGather(base, allow_null_sentinel, device_id), d_row_ids_or_null, out_rows,
        allow_null_sentinel, device_id, "GatherBaseColumn:flat_fixed");
}

struct ComposeCacheKey {
    uint64_t prev_ids_alloc_id;
    uint64_t prev_rows;
    bool prev_sentinel;
    bool operator==(const ComposeCacheKey &o) const {
        return prev_ids_alloc_id == o.prev_ids_alloc_id && prev_rows == o.prev_rows &&
               prev_sentinel == o.prev_sentinel;
    }
};

struct ComposeCacheKeyHash {
    size_t operator()(const ComposeCacheKey &k) const {
        uint64_t h = k.prev_ids_alloc_id ^ (k.prev_rows * 0x9E3779B97F4A7C15ULL);
        if (k.prev_sentinel) h ^= 0x517CC1B727220A95ULL;
        return static_cast<size_t>(h ^ (h >> 32u));
    }
};

struct BatchFlushScope {
    const PrimitivesApiTable &api;
    int32_t device_id;
    uint64_t active_token;

    BatchFlushScope(const PrimitivesApiTable &api_in, int32_t dev_in)
        : api(api_in), device_id(dev_in), active_token(0ULL) {}

    ~BatchFlushScope() {
        if (active_token != 0ULL) {
            TenzzaColumnView dummy_src;
            std::memset(&dummy_src, 0, sizeof(dummy_src));
            dummy_src.dtype = TENZZA_DTYPE_I64;
            dummy_src.storage_kind = TENZZA_STORAGE_FLAT;
            TenzzaColumnView flush_dst = dummy_src;
            flush_dst._reserved_m2 = gather_bridge_protocol::MakeBatchFlushToken(active_token);
            active_token = 0ULL;
            (void)api.gather(&dummy_src, nullptr, 0ULL, 0u, &flush_dst, device_id);
        }
    }

    uint64_t FlushChecked() {
        if (active_token == 0ULL) return 0ULL;
        TenzzaColumnView dummy_src;
        std::memset(&dummy_src, 0, sizeof(dummy_src));
        dummy_src.dtype = TENZZA_DTYPE_I64;
        dummy_src.storage_kind = TENZZA_STORAGE_FLAT;
        TenzzaColumnView flush_dst = dummy_src;
        flush_dst._reserved_m2 = gather_bridge_protocol::MakeBatchFlushToken(active_token);
        active_token = 0ULL;
        CheckPrimStatus(api.gather(&dummy_src, nullptr, 0ULL, 0u, &flush_dst, device_id),
                        "GatherTable:batch_flush");
        return flush_dst._reserved_m2;
    }
};

DeviceColumn GatherOrUnpackStoreRefVarcharOnGpu(const LogicalType &logical_type,
                                                   const TenzzaColumnView &src_view,
                                                   const int32_t *d_row_ids_or_null,
                                                   uint64_t out_rows, bool allow_null_sentinel,
                                                   int32_t device_id) {
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    DeviceColumn dst;
    dst.logical_type = logical_type;
    dst.dtype = TENZZA_DTYPE_VARCHAR;
    dst.row_count = out_rows;
    dst.byte_count = 0ULL;
    dst.has_nulls = false;
    dst.device_id = device_id;
    dst.storage_kind = TENZZA_STORAGE_FLAT;

    dst.offsets.Allocate((out_rows + 1ULL) * sizeof(uint32_t), device_id);
    dst.lengths.Allocate(out_rows * sizeof(uint32_t), device_id);
    const bool alloc_valid_bits =
        allow_null_sentinel || (src_view.d_valid_bits != nullptr) ||
        (src_view.has_nulls != 0u && QueryStoreRefViewHasNulls(src_view, device_id));
    if (alloc_valid_bits) {
        const uint64_t words = BitmaskWordCount(out_rows);
        dst.valid_bits.Allocate(words * sizeof(uint64_t), device_id);
    }
    // Mode A probe: d_data == nullptr computes exact total_bytes (and fills offsets/lengths/valid_bits)
    // and opts in via kVarcharProbeReqTag so Mode B skips duplicate meta work when total_bytes > 0.
    TenzzaColumnView probe_view = dst.MakeMutableView();
    probe_view.d_data = nullptr;
    probe_view.byte_count = 0ULL;
    probe_view._reserved_m2 = gather_bridge_protocol::kVarcharProbeReqTag;
    int32_t probe_rc = api.gather(&src_view, d_row_ids_or_null, out_rows,
                                  allow_null_sentinel ? 1u : 0u, &probe_view, device_id);
    if (probe_rc == TENZZA_PRIM_ERR_OVERFLOW) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: GatherStoreRef(VARCHAR):probe: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    CheckPrimStatus(probe_rc, "GatherStoreRef(VARCHAR):probe");
    if (probe_view.has_nulls != 0u && dst.valid_bits.Empty()) {
        dst.valid_bits.Allocate(BitmaskWordCount(out_rows) * sizeof(uint64_t), device_id);
        probe_view = dst.MakeMutableView();
        probe_view.d_data = nullptr;
        probe_view.byte_count = 0ULL;
        probe_view._reserved_m2 = gather_bridge_protocol::kVarcharProbeReqTag;
        probe_rc = api.gather(&src_view, d_row_ids_or_null, out_rows,
                              allow_null_sentinel ? 1u : 0u, &probe_view, device_id);
        if (probe_rc == TENZZA_PRIM_ERR_OVERFLOW) {
            throw FlatVarcharOverflowException(
                "NATIVE_PLAN_UNAVAILABLE: GatherStoreRef(VARCHAR):probe: materialized flat VARCHAR output exceeds 32-bit offset limit");
        }
        CheckPrimStatus(probe_rc, "GatherStoreRef(VARCHAR):probe_nullable_retry");
    }
    GetGatherBridgeTelemetryAtomics().varchar_store_ref_gathers.fetch_add(
        1ULL, std::memory_order_relaxed);

    const uint64_t total_bytes = probe_view.byte_count;
    if (total_bytes == 0ULL) {
        dst.data.Allocate(16ULL, device_id);
        dst.byte_count = 0ULL;
        dst.row_count = probe_view.row_count;
        dst.has_nulls = (probe_view.has_nulls != 0u);
        return dst;
    }

    dst.data.Allocate(total_bytes, device_id);
    dst.byte_count = total_bytes;
    dst.has_nulls = (probe_view.has_nulls != 0u);
    TenzzaColumnView copy_view = probe_view;
    copy_view.d_data = dst.data.Data();
    copy_view.byte_count = total_bytes;
    CheckPrimStatus(api.gather(&src_view, d_row_ids_or_null, out_rows,
                              allow_null_sentinel ? 1u : 0u, &copy_view, device_id),
                   "GatherStoreRef(VARCHAR):copy");
    dst.row_count = copy_view.row_count;
    dst.byte_count = copy_view.byte_count;
    dst.has_nulls = (copy_view.has_nulls != 0u);
    return dst;
}

} // namespace

GatherBridgeTelemetry GetGatherBridgeTelemetry() {
    const auto &st = GetGatherBridgeTelemetryAtomics();
    GatherBridgeTelemetry out;
    out.null_free_fixed_gathers = st.null_free_fixed_gathers.load(std::memory_order_relaxed);
    out.nullable_fixed_gathers = st.nullable_fixed_gathers.load(std::memory_order_relaxed);
    out.table_batched_gathers = st.table_batched_gathers.load(std::memory_order_relaxed);
    out.table_batched_columns = st.table_batched_columns.load(std::memory_order_relaxed);
    out.table_batch_syncs = st.table_batch_syncs.load(std::memory_order_relaxed);
    out.varchar_flat_single_pass_gathers =
        st.varchar_flat_single_pass_gathers.load(std::memory_order_relaxed);
    out.varchar_store_ref_gathers = st.varchar_store_ref_gathers.load(std::memory_order_relaxed);
    out.late_mat_deferred_cols = st.late_mat_deferred_cols.load(std::memory_order_relaxed);
    out.late_mat_row_id_shares = st.late_mat_row_id_shares.load(std::memory_order_relaxed);
    out.late_mat_row_id_composes = st.late_mat_row_id_composes.load(std::memory_order_relaxed);
    out.late_mat_payload_gather_cols =
        st.late_mat_payload_gather_cols.load(std::memory_order_relaxed);
    out.late_mat_payload_gather_rows =
        st.late_mat_payload_gather_rows.load(std::memory_order_relaxed);
    out.late_mat_single_col_materializes =
        st.late_mat_single_col_materializes.load(std::memory_order_relaxed);
    out.late_mat_single_col_materialize_rows =
        st.late_mat_single_col_materialize_rows.load(std::memory_order_relaxed);
    return out;
}

void ResetGatherBridgeTelemetry() {
    auto &st = GetGatherBridgeTelemetryAtomics();
    st.null_free_fixed_gathers.store(0ULL, std::memory_order_relaxed); st.nullable_fixed_gathers.store(0ULL, std::memory_order_relaxed);
    st.table_batched_gathers.store(0ULL, std::memory_order_relaxed); st.table_batched_columns.store(0ULL, std::memory_order_relaxed);
    st.table_batch_syncs.store(0ULL, std::memory_order_relaxed); st.varchar_flat_single_pass_gathers.store(0ULL, std::memory_order_relaxed);
    st.varchar_store_ref_gathers.store(0ULL, std::memory_order_relaxed); st.late_mat_deferred_cols.store(0ULL, std::memory_order_relaxed);
    st.late_mat_row_id_shares.store(0ULL, std::memory_order_relaxed); st.late_mat_row_id_composes.store(0ULL, std::memory_order_relaxed);
    st.late_mat_payload_gather_cols.store(0ULL, std::memory_order_relaxed); st.late_mat_payload_gather_rows.store(0ULL, std::memory_order_relaxed);
    st.late_mat_single_col_materializes.store(0ULL, std::memory_order_relaxed); st.late_mat_single_col_materialize_rows.store(0ULL, std::memory_order_relaxed);
}

bool IsLateMatLineageEnabled() {
    const char *env = std::getenv("TENZZA_LATE_MAT_LINEAGE");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return !(env[0] == '0' && env[1] == '\0') &&
           std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0 &&
           std::strcmp(env, "off") != 0 && std::strcmp(env, "OFF") != 0;
}

DeviceColumn MaterializeStoreRefToFlatOnGpu(const DeviceColumn &src, int32_t device_id) {
    if (src.IsFlat() || src.IsNativeNested()) {
        return ShareColumn(src);
    }
    if (src.IsTransientDict()) return MaterializeTransientDictToFlatOnGpu(src, device_id);
    if (src.IsTransientCompressedFixed()) return MaterializeTransientFixedToFlatOnGpu(src, device_id);
    if (src.row_count == 0ULL) {
        return AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, false, device_id);
    }
    if (src.IsDeferredLineage()) {
        auto &st = GetGatherBridgeTelemetryAtomics();
        st.late_mat_single_col_materializes.fetch_add(1ULL, std::memory_order_relaxed);
        st.late_mat_single_col_materialize_rows.fetch_add(src.row_count, std::memory_order_relaxed);
        const DeviceColumn &base = ResolveDeferredBaseCol(src);
        return GatherBaseColumnEagerOnGpu(base, src.logical_type,
                                          src.indexed_row_ids.As<int32_t>(), src.row_count,
                                          src.indexed_allow_null_sentinel, device_id);
    }
    if (src.IsIndexedStoreRef()) {
        auto &st = GetGatherBridgeTelemetryAtomics();
        st.late_mat_single_col_materializes.fetch_add(1ULL, std::memory_order_relaxed);
        st.late_mat_single_col_materialize_rows.fetch_add(src.row_count, std::memory_order_relaxed);
        if (src.dtype == TENZZA_DTYPE_VARCHAR) {
            return GatherOrUnpackStoreRefVarcharOnGpu(src.logical_type, src.MakeBaseStoreView(),
                                                      src.indexed_row_ids.As<int32_t>(),
                                                      src.row_count,
                                                      src.indexed_allow_null_sentinel, device_id);
        }
        return GatherFixedColumnEagerOnGpu(
            src.logical_type, src.dtype, src.MakeBaseStoreView(),
            NeedsValidBitsForGather(src, src.indexed_allow_null_sentinel, device_id),
            src.indexed_row_ids.As<int32_t>(), src.row_count, src.indexed_allow_null_sentinel,
            device_id, "MaterializeStoreRefToFlatOnGpu:indexed_fixed");
    }
    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        return GatherOrUnpackStoreRefVarcharOnGpu(src.logical_type, src.MakeBaseStoreView(),
                                                  nullptr, src.row_count, false, device_id);
    }
    return GatherFixedColumnEagerOnGpu(src.logical_type, src.dtype, src.MakeView(),
                                       NeedsValidBitsForGather(src, false, device_id), nullptr,
                                       src.row_count, false, device_id,
                                       "MaterializeStoreRefToFlatOnGpu:fixed");
}

void EnsureFlatOnGpu(DeviceColumn &col, int32_t device_id) {
    if (col.IsStoreRef()) {
        col = MaterializeStoreRefToFlatOnGpu(col, device_id);
    }
}

void EnsureTableFlatOnGpu(DeviceTable &tbl, int32_t device_id) {
    if (tbl.row_count > 0ULL && device_id == 0) {
        size_t batchable = 0u;
        for (size_t c = 0u; c < tbl.columns.size(); ++c) {
            const DeviceColumn &sc = tbl.columns[c];
            if (sc.dtype != TENZZA_DTYPE_VARCHAR && sc.IsStoreRef() && !sc.IsTransientDict() && !sc.IsTransientCompressedFixed()) {
                ++batchable;
            }
        }
        if (batchable >= 2u) {
            DeviceTable flat = MaterializeTableSliceOnGpu(tbl, 0ULL, tbl.row_count, device_id);
            flat.bindings = std::move(tbl.bindings);
            flat.has_filter_bitmask = tbl.has_filter_bitmask;
            flat.filter_bitmask = std::move(tbl.filter_bitmask);
            flat.has_filter_surviving_count = tbl.has_filter_surviving_count;
            flat.filter_surviving_count = tbl.filter_surviving_count;
            flat.filter_surviving_row_ids = std::move(tbl.filter_surviving_row_ids);
            tbl = std::move(flat);
            return;
        }
    }
    for (size_t c = 0; c < tbl.columns.size(); ++c) {
        if (tbl.columns[c].IsStoreRef()) {
            tbl.columns[c] = MaterializeStoreRefToFlatOnGpu(tbl.columns[c], device_id);
        }
    }
    tbl.lineage.reset();
}

DeviceColumn GatherColumn(const DeviceColumn &src, const int32_t *d_row_ids,
                                uint64_t out_rows, bool allow_null_sentinel, int32_t device_id) {
    if (out_rows == 0ULL) {
        return AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, device_id);
    }
    if (src.row_count == 0ULL) {
        if (allow_null_sentinel) {
            return MakeAllNullColumnOnGpu(src.logical_type, out_rows, device_id);
        }
        throw InternalException("GatherColumn: cannot gather non-empty output from empty source");
    }
    if (src.logical_type.id() == LogicalTypeId::SQLNULL) {
        return MakeAllNullColumnOnGpu(src.logical_type, out_rows, device_id);
    }
    if (src.IsNativeNested()) {
        return GatherNativeNestedColumnOnGpu(src, d_row_ids, out_rows, allow_null_sentinel,
                                             device_id);
    }
    if (src.IsTransientDict()) return GatherTransientDictColumnOnGpu(src, d_row_ids, out_rows, allow_null_sentinel, device_id);
    if (src.IsTransientCompressedFixed()) return GatherTransientFixedColumnOnGpu(src, d_row_ids, out_rows, allow_null_sentinel, device_id);

    const PrimitivesApiTable &api = RequirePrimitivesApi();
    const bool late_mat_on = IsLateMatLineageEnabled();

    if (src.IsDeferredLineage()) {
        const DeviceColumn &base = ResolveDeferredBaseCol(src);
        const bool eff_sentinel = src.indexed_allow_null_sentinel || allow_null_sentinel;
        if (d_row_ids != nullptr && src.device_id == device_id && api.compose_row_ids != nullptr) {
            DeviceBuffer composed(out_rows * sizeof(int32_t), device_id);
            CheckPrimStatus(
                api.compose_row_ids(src.indexed_row_ids.As<int32_t>(), src.row_count, d_row_ids,
                                    out_rows, allow_null_sentinel ? 1u : 0u,
                                    composed.As<int32_t>(), device_id),
                "GatherColumn(DeferredLineage:compose)");
            auto &st = GetGatherBridgeTelemetryAtomics();
            st.late_mat_row_id_composes.fetch_add(1ULL, std::memory_order_relaxed);
            if (late_mat_on) {
                DeviceColumn out;
                out.logical_type = src.logical_type;
                out.dtype = src.dtype;
                out.row_count = out_rows;
                out.byte_count = 0ULL;
                out.has_nulls = src.has_nulls || allow_null_sentinel;
                out.device_id = device_id;
                out.storage_kind = TENZZA_STORAGE_FLAT;
                out.deferred_source = src.deferred_source;
                out.deferred_col_idx = src.deferred_col_idx;
                out.indexed_row_ids = std::move(composed);
                out.indexed_allow_null_sentinel = eff_sentinel;
                st.late_mat_deferred_cols.fetch_add(1ULL, std::memory_order_relaxed);
                return out;
            }
            return GatherBaseColumnEagerOnGpu(base, src.logical_type, composed.As<int32_t>(),
                                              out_rows, eff_sentinel, device_id);
        }
        DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(src, device_id);
        return GatherBaseColumnEagerOnGpu(flat, src.logical_type, d_row_ids, out_rows,
                                          allow_null_sentinel, device_id);
    }

    if (src.IsGpuColumnStoreRef()) {
        if (late_mat_on && CanDeferStoreRefColumn(src) && d_row_ids != nullptr &&
            src.device_id == device_id && api.compose_row_ids != nullptr) {
            DeviceColumn out;
            out.logical_type = src.logical_type;
            out.dtype = src.dtype;
            out.row_count = out_rows;
            out.byte_count = 0ULL;
            out.has_nulls = src.has_nulls || allow_null_sentinel;
            out.device_id = device_id;
            out.storage_kind = src.storage_kind;
            out.ref_table_hash = src.ref_table_hash;
            out.ref_table_rows = src.ref_table_rows;
            out.ref_col_idx = src.ref_col_idx;
            out.indexed_row_ids.Allocate(out_rows * sizeof(int32_t), device_id);
            if (src.IsDirectStoreRef()) {
                out.indexed_allow_null_sentinel = allow_null_sentinel;
                CheckPrimStatus(api.compose_row_ids(nullptr, src.ref_table_rows, d_row_ids,
                                                    out_rows, allow_null_sentinel ? 1u : 0u,
                                                    out.indexed_row_ids.As<int32_t>(), device_id),
                                "GatherColumn(IndexedStoreRef:direct)");
            } else {
                out.indexed_allow_null_sentinel =
                    src.indexed_allow_null_sentinel || allow_null_sentinel;
                CheckPrimStatus(
                    api.compose_row_ids(src.indexed_row_ids.As<int32_t>(), src.row_count, d_row_ids,
                                        out_rows, allow_null_sentinel ? 1u : 0u,
                                        out.indexed_row_ids.As<int32_t>(), device_id),
                    "GatherColumn(IndexedStoreRef:compose)");
            }
            auto &st = GetGatherBridgeTelemetryAtomics();
            st.late_mat_deferred_cols.fetch_add(1ULL, std::memory_order_relaxed);
            st.late_mat_row_id_composes.fetch_add(1ULL, std::memory_order_relaxed);
            return out;
        }
        if (src.IsIndexedStoreRef()) {
            if (d_row_ids != nullptr && src.device_id == device_id &&
                api.compose_row_ids != nullptr) {
                DeviceBuffer composed(out_rows * sizeof(int32_t), device_id);
                CheckPrimStatus(
                    api.compose_row_ids(src.indexed_row_ids.As<int32_t>(), src.row_count, d_row_ids,
                                        out_rows, allow_null_sentinel ? 1u : 0u,
                                        composed.As<int32_t>(), device_id),
                    "GatherColumn(IndexedStoreRef:eager_compose)");
                const bool eff_sentinel = src.indexed_allow_null_sentinel || allow_null_sentinel;
                if (src.dtype == TENZZA_DTYPE_VARCHAR) {
                    return GatherOrUnpackStoreRefVarcharOnGpu(src.logical_type,
                                                              src.MakeBaseStoreView(),
                                                              composed.As<int32_t>(), out_rows,
                                                              eff_sentinel, device_id);
                }
                return GatherFixedColumnEagerOnGpu(
                    src.logical_type, src.dtype, src.MakeBaseStoreView(),
                    NeedsValidBitsForGather(src, eff_sentinel, device_id), composed.As<int32_t>(),
                    out_rows, eff_sentinel, device_id, "GatherColumn:indexed_fixed_eager");
            }
            DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(src, device_id);
            return GatherBaseColumnEagerOnGpu(flat, src.logical_type, d_row_ids, out_rows,
                                              allow_null_sentinel, device_id);
        }
        if (src.dtype == TENZZA_DTYPE_VARCHAR) {
            return GatherOrUnpackStoreRefVarcharOnGpu(src.logical_type, src.MakeBaseStoreView(),
                                                      d_row_ids, out_rows, allow_null_sentinel,
                                                      device_id);
        }
        return GatherFixedColumnEagerOnGpu(
            src.logical_type, src.dtype, src.MakeBaseStoreView(),
            NeedsValidBitsForGather(src, allow_null_sentinel, device_id), d_row_ids, out_rows,
            allow_null_sentinel, device_id, "GatherColumn:store_fixed");
    }

    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        return GatherFlatVarcharColumnEagerOnGpu(src, d_row_ids, out_rows, allow_null_sentinel,
                                                 device_id);
    }
    return GatherFixedColumnEagerOnGpu(
        src.logical_type, src.dtype, src.MakeView(),
        NeedsValidBitsForGather(src, allow_null_sentinel, device_id), d_row_ids, out_rows,
        allow_null_sentinel, device_id, "GatherColumn:fixed");
}

namespace {

struct ResolvedMaterializeCol {
    const DeviceColumn *root_col;
    LogicalType logical_type;
    const int32_t *d_ids;
    bool allow_null_sentinel;
    bool use_base_store_view;
    bool is_batch_fixed;
    bool is_passthrough_flat;

    ResolvedMaterializeCol()
        : root_col(nullptr),
          logical_type(LogicalType::INVALID),
          d_ids(nullptr),
          allow_null_sentinel(false),
          use_base_store_view(false),
          is_batch_fixed(false),
          is_passthrough_flat(false) {}
};

void ExecuteMaterializedGatherPlanOnGpu(const std::vector<ResolvedMaterializeCol> &plan,
                                        uint64_t out_rows, int32_t device_id,
                                        bool record_payload_telemetry, DeviceTable &dst) {
    const size_t ncols = plan.size();
    dst.columns.resize(ncols);
    if (ncols == 0u || out_rows == 0ULL) {
        return;
    }

    size_t batch_fixed_count = 0u;
    if (device_id == 0) {
        for (size_t i = 0u; i < ncols; ++i) {
            if (plan[i].is_batch_fixed) {
                ++batch_fixed_count;
            }
        }
    }

    const PrimitivesApiTable &api = RequirePrimitivesApi();
    auto &st = GetGatherBridgeTelemetryAtomics();

    if (batch_fixed_count <= 1u) {
        for (size_t i = 0u; i < ncols; ++i) {
            const ResolvedMaterializeCol &p = plan[i];
            if (p.is_passthrough_flat) {
                dst.columns[i] = ShareColumn(*p.root_col);
                continue;
            }
            dst.columns[i] = GatherBaseColumnEagerOnGpu(*p.root_col, p.logical_type, p.d_ids,
                                                        out_rows, p.allow_null_sentinel, device_id);
            if (record_payload_telemetry) {
                st.late_mat_payload_gather_cols.fetch_add(1ULL, std::memory_order_relaxed);
                st.late_mat_payload_gather_rows.fetch_add(out_rows, std::memory_order_relaxed);
            }
        }
        return;
    }

    struct BatchedFixedColMeta {
        size_t col_idx;
        bool alloc_valid_bits;
    };

    // Declared strictly AFTER `dst` is already allocated by caller so exception unwind flushes
    // the batch stream BEFORE `dst` frees device buffers.
    BatchFlushScope batch_scope(api, device_id);
    std::vector<BatchedFixedColMeta> batched_cols;
    batched_cols.reserve(
        std::min<size_t>(batch_fixed_count, gather_bridge_protocol::kMaxBatchColumns));

    auto finish_batch = [&]() {
        if (batch_scope.active_token == 0ULL) {
            batched_cols.clear();
            return;
        }
        const uint64_t nulls_mask = batch_scope.FlushChecked();
        st.table_batched_gathers.fetch_add(1ULL, std::memory_order_relaxed);
        st.table_batched_columns.fetch_add(batched_cols.size(), std::memory_order_relaxed);
        st.table_batch_syncs.fetch_add(1ULL, std::memory_order_relaxed);
        for (size_t k = 0u; k < batched_cols.size(); ++k) {
            const size_t c = batched_cols[k].col_idx;
            const ResolvedMaterializeCol &p = plan[c];
            const bool has_nulls = ((nulls_mask >> k) & 1ULL) != 0ULL;
            dst.columns[c].row_count = out_rows;
            dst.columns[c].has_nulls = has_nulls;
            if (has_nulls && dst.columns[c].valid_bits.Empty()) {
                dst.columns[c].valid_bits.Allocate(BitmaskWordCount(out_rows) * sizeof(uint64_t),
                                                   device_id);
                const TenzzaColumnView src_view =
                    p.use_base_store_view ? p.root_col->MakeBaseStoreView() : p.root_col->MakeView();
                TenzzaColumnView dst_view = dst.columns[c].MakeMutableView();
                CheckPrimStatus(api.gather(&src_view, p.d_ids, out_rows,
                                           p.allow_null_sentinel ? 1u : 0u, &dst_view, device_id),
                                "GatherTableProjected:fixed_nullable_retry");
                dst.columns[c].row_count = dst_view.row_count;
                dst.columns[c].has_nulls = (dst_view.has_nulls != 0u);
                st.nullable_fixed_gathers.fetch_add(1ULL, std::memory_order_relaxed);
            } else if (!batched_cols[k].alloc_valid_bits) {
                st.null_free_fixed_gathers.fetch_add(1ULL, std::memory_order_relaxed);
            } else {
                st.nullable_fixed_gathers.fetch_add(1ULL, std::memory_order_relaxed);
            }
        }
        batched_cols.clear();
    };

    // Pass 1: asynchronously enqueue all fixed columns (heterogeneous flat + StoreRef + lineage)
    // onto one batch stream.
    for (size_t i = 0u; i < ncols; ++i) {
        const ResolvedMaterializeCol &p = plan[i];
        if (!p.is_batch_fixed) {
            continue;
        }
        if (batched_cols.size() >= gather_bridge_protocol::kMaxBatchColumns) {
            finish_batch();
        }
        const bool alloc_valid_bits =
            NeedsValidBitsForGather(*p.root_col, p.allow_null_sentinel, device_id);
        dst.columns[i] = AllocateDeviceColumn(p.logical_type, p.root_col->dtype, out_rows, 0ULL,
                                              alloc_valid_bits, device_id);
        const TenzzaColumnView src_view =
            p.use_base_store_view ? p.root_col->MakeBaseStoreView() : p.root_col->MakeView();
        TenzzaColumnView dst_view = dst.columns[i].MakeMutableView();
        dst_view._reserved_m2 = (batch_scope.active_token == 0ULL)
                                    ? gather_bridge_protocol::kBatchStartTag
                                    : batch_scope.active_token;
        CheckPrimStatus(api.gather(&src_view, p.d_ids, out_rows, p.allow_null_sentinel ? 1u : 0u,
                                   &dst_view, device_id),
                        "GatherTableProjected:fixed_enqueue");
        if (record_payload_telemetry) {
            st.late_mat_payload_gather_cols.fetch_add(1ULL, std::memory_order_relaxed);
            st.late_mat_payload_gather_rows.fetch_add(out_rows, std::memory_order_relaxed);
        }
        if (gather_bridge_protocol::IsBatchActiveToken(dst_view._reserved_m2)) {
            batch_scope.active_token = dst_view._reserved_m2;
            BatchedFixedColMeta meta;
            meta.col_idx = i;
            meta.alloc_valid_bits = alloc_valid_bits;
            batched_cols.push_back(meta);
        } else {
            if (dst_view.has_nulls != 0u && dst.columns[i].valid_bits.Empty()) {
                dst.columns[i].valid_bits.Allocate(BitmaskWordCount(out_rows) * sizeof(uint64_t),
                                                   device_id);
                dst_view = dst.columns[i].MakeMutableView();
                CheckPrimStatus(api.gather(&src_view, p.d_ids, out_rows,
                                           p.allow_null_sentinel ? 1u : 0u, &dst_view, device_id),
                                "GatherTableProjected:fixed_sync_nullable_retry");
                st.nullable_fixed_gathers.fetch_add(1ULL, std::memory_order_relaxed);
            } else if (!alloc_valid_bits) {
                st.null_free_fixed_gathers.fetch_add(1ULL, std::memory_order_relaxed);
            } else {
                st.nullable_fixed_gathers.fetch_add(1ULL, std::memory_order_relaxed);
            }
            dst.columns[i].row_count = dst_view.row_count;
            dst.columns[i].has_nulls = (dst_view.has_nulls != 0u);
        }
    }

    // Pass 2: materialize non-fixed columns (VARCHAR / nested / transient-dict / SQLNULL / passthrough)
    // overlapping on GPU with queued fixed columns before the single post-table fence.
    for (size_t i = 0u; i < ncols; ++i) {
        const ResolvedMaterializeCol &p = plan[i];
        if (p.is_batch_fixed) {
            continue;
        }
        if (p.is_passthrough_flat) {
            dst.columns[i] = ShareColumn(*p.root_col);
            continue;
        }
        dst.columns[i] = GatherBaseColumnEagerOnGpu(*p.root_col, p.logical_type, p.d_ids, out_rows,
                                                    p.allow_null_sentinel, device_id);
        if (record_payload_telemetry) {
            st.late_mat_payload_gather_cols.fetch_add(1ULL, std::memory_order_relaxed);
            st.late_mat_payload_gather_rows.fetch_add(out_rows, std::memory_order_relaxed);
        }
    }

    finish_batch();
}

} // namespace

DeviceTable GatherTableProjected(const DeviceTable &src,
                                 const vector<idx_t> &proj_map,
                                 const DeviceBuffer *d_row_ids_buf_or_null,
                                 const int32_t *d_row_ids,
                                 uint64_t out_rows,
                                 bool allow_null_sentinel,
                                 int32_t device_id,
                                 bool force_materialize) {
    const size_t n_out = proj_map.empty() ? src.columns.size() : proj_map.size();
    DeviceTable dst;
    dst.row_count = out_rows;
    dst.device_id = device_id;
    dst.bindings.reserve(n_out);
    std::vector<idx_t> src_indices;
    src_indices.reserve(n_out);
    for (size_t i = 0u; i < n_out; ++i) {
        const idx_t sc = proj_map.empty() ? static_cast<idx_t>(i) : proj_map[i];
        src_indices.push_back(sc);
        if (sc < src.bindings.size()) {
            dst.bindings.push_back(src.bindings[sc]);
        }
    }
    if (n_out == 0u) {
        return dst;
    }
    if (out_rows == 0ULL) {
        dst.columns.reserve(n_out);
        for (size_t i = 0u; i < n_out; ++i) {
            const DeviceColumn &scol = src.columns[src_indices[i]];
            dst.columns.push_back(
                AllocateDeviceColumn(scol.logical_type, scol.dtype, 0ULL, 0ULL, true, device_id));
        }
        return dst;
    }

    const PrimitivesApiTable &api = RequirePrimitivesApi();
    auto &st = GetGatherBridgeTelemetryAtomics();
    const bool late_mat_on = IsLateMatLineageEnabled();
    const bool can_compose =
        (d_row_ids != nullptr && src.device_id == device_id && api.compose_row_ids != nullptr);

    // Deduplicated compose_row_ids cache shared across ALL sibling columns from the same base frame.
    std::unordered_map<ComposeCacheKey, DeviceBuffer, ComposeCacheKeyHash> compose_cache;
    auto get_composed_ids = [&](const DeviceColumn &scol, bool &reused_out) -> const DeviceBuffer & {
        ComposeCacheKey key;
        key.prev_ids_alloc_id = scol.indexed_row_ids.AllocId();
        key.prev_rows = scol.row_count;
        key.prev_sentinel = scol.indexed_allow_null_sentinel;
        auto it = compose_cache.find(key);
        if (it != compose_cache.end()) {
            reused_out = true;
            st.late_mat_row_id_shares.fetch_add(1ULL, std::memory_order_relaxed);
            return it->second;
        }
        reused_out = false;
        DeviceBuffer composed(out_rows * sizeof(int32_t), device_id);
        CheckPrimStatus(
            api.compose_row_ids(scol.indexed_row_ids.As<int32_t>(), scol.row_count, d_row_ids,
                                out_rows, allow_null_sentinel ? 1u : 0u, composed.As<int32_t>(),
                                device_id),
            "GatherTableProjected:compose_row_ids");
        st.late_mat_row_id_composes.fetch_add(1ULL, std::memory_order_relaxed);
        auto ins = compose_cache.emplace(key, std::move(composed));
        return ins.first->second;
    };

    const bool tiny_flat_cutoff =
        (!force_materialize && out_rows <= 1024ULL && out_rows * 16ULL < src.row_count);
    const bool defer_active = late_mat_on && !force_materialize && can_compose;

    // Check if any projected column will defer (Class A StoreRef or Class B DeferredLineage).
    size_t defer_count = 0u;
    size_t new_flat_defer_count = 0u;
    bool need_direct_ids_buf = false;
    if (defer_active) {
        for (size_t i = 0u; i < n_out; ++i) {
            const DeviceColumn &scol = src.columns[src_indices[i]];
            if (scol.row_count == 0ULL) continue;
            if (scol.IsDeferredLineage()) {
                if (!tiny_flat_cutoff) ++defer_count;
            } else if (CanDeferStoreRefColumn(scol)) {
                ++defer_count;
                if (scol.IsDirectStoreRef()) need_direct_ids_buf = true;
            } else if (!tiny_flat_cutoff && CanDeferFlatColumn(scol)) {
                ++defer_count;
                ++new_flat_defer_count;
                need_direct_ids_buf = true;
            }
        }
    }

    if (defer_count > 0u) {
        // Prepare ONE shared owning direct row_ids buffer (O(1) Share() if caller passed owning
        // buffer that is not grossly oversized; else ONE D2D trim copy shared across all siblings).
        DeviceBuffer shared_direct_ids;
        bool shared_direct_from_caller = false;
        if (need_direct_ids_buf) {
            const uint64_t need_bytes = out_rows * sizeof(int32_t);
            const uint64_t max_keep_bytes = std::max<uint64_t>(4096ULL, need_bytes * 2ULL);
            if (d_row_ids_buf_or_null != nullptr && !d_row_ids_buf_or_null->Empty() &&
                d_row_ids_buf_or_null->Data() == static_cast<const void *>(d_row_ids) &&
                d_row_ids_buf_or_null->DeviceId() == device_id &&
                d_row_ids_buf_or_null->SizeBytes() >= need_bytes &&
                d_row_ids_buf_or_null->SizeBytes() <= max_keep_bytes) {
                shared_direct_ids = d_row_ids_buf_or_null->Share();
                shared_direct_from_caller = true;
            } else {
                shared_direct_ids.Allocate(need_bytes, device_id);
                CheckPrimStatus(
                    DeviceMemcpyD2D(api, shared_direct_ids.Data(), d_row_ids, need_bytes, device_id),
                    "GatherTableProjected:shared_row_ids_d2d");
            }
        }

        // Snapshot ONLY the projected newly-deferred flat columns into ONE TableLineageSource
        // (dead unprojected source columns are never retained).
        std::shared_ptr<const TableLineageSource> new_flat_source;
        std::vector<uint32_t> new_flat_col_map(n_out, std::numeric_limits<uint32_t>::max());
        if (new_flat_defer_count > 0u) {
            std::shared_ptr<DeviceTable> base_tbl(new DeviceTable());
            base_tbl->row_count = src.row_count;
            base_tbl->device_id = src.device_id;
            base_tbl->columns.reserve(new_flat_defer_count);
            for (size_t i = 0u; i < n_out; ++i) {
                const DeviceColumn &scol = src.columns[src_indices[i]];
                if (scol.row_count > 0ULL && !scol.IsDeferredLineage() &&
                    !CanDeferStoreRefColumn(scol) && !tiny_flat_cutoff &&
                    CanDeferFlatColumn(scol)) {
                    new_flat_col_map[i] = static_cast<uint32_t>(base_tbl->columns.size());
                    base_tbl->columns.push_back(ShareColumn(scol));
                }
            }
            new_flat_source.reset(
                new TableLineageSource(NextTableLineageId(), std::move(base_tbl)));
        }

        dst.columns.reserve(n_out);
        std::shared_ptr<TableLineage> tbl_lineage(new TableLineage());
        bool direct_share_used = shared_direct_from_caller;
        std::unordered_map<uint64_t, uint8_t> recorded_frames;

        auto record_lineage_frame = [&](const std::shared_ptr<const TableLineageSource> &src_ptr,
                                        const DeviceBuffer &ids_buf, bool sentinel) {
            if (!src_ptr) return;
            const uint64_t fkey = src_ptr->lineage_id ^ (ids_buf.AllocId() * 0x9E3779B97F4A7C15ULL);
            if (recorded_frames.emplace(fkey, 1u).second) {
                TableLineage::Frame fr;
                fr.source = src_ptr;
                fr.row_ids = ids_buf.Share();
                fr.allow_null_sentinel = sentinel;
                tbl_lineage->frames.push_back(std::move(fr));
            }
        };

        for (size_t i = 0u; i < n_out; ++i) {
            const DeviceColumn &scol = src.columns[src_indices[i]];
            if (scol.row_count == 0ULL) {
                if (allow_null_sentinel) {
                    dst.columns.push_back(
                        MakeAllNullColumnOnGpu(scol.logical_type, out_rows, device_id));
                    continue;
                }
                throw InternalException(
                    "GatherTableProjected: cannot gather non-empty output from empty source");
            }
            if (scol.IsDeferredLineage() && !tiny_flat_cutoff) {
                bool reused = false;
                const DeviceBuffer &cids = get_composed_ids(scol, reused);
                (void)reused;
                DeviceColumn out;
                out.logical_type = scol.logical_type;
                out.dtype = scol.dtype;
                out.row_count = out_rows;
                out.byte_count = 0ULL;
                out.has_nulls = scol.has_nulls || allow_null_sentinel;
                out.device_id = device_id;
                out.storage_kind = TENZZA_STORAGE_FLAT;
                out.deferred_source = scol.deferred_source;
                out.deferred_col_idx = scol.deferred_col_idx;
                out.indexed_row_ids = cids.Share();
                out.indexed_allow_null_sentinel =
                    scol.indexed_allow_null_sentinel || allow_null_sentinel;
                record_lineage_frame(out.deferred_source, out.indexed_row_ids,
                                     out.indexed_allow_null_sentinel);
                st.late_mat_deferred_cols.fetch_add(1ULL, std::memory_order_relaxed);
                dst.columns.push_back(std::move(out));
                continue;
            }
            if (scol.IsDeferredLineage()) {
                bool reused = false;
                const DeviceBuffer &cids = get_composed_ids(scol, reused);
                (void)reused;
                const DeviceColumn &base = ResolveDeferredBaseCol(scol);
                dst.columns.push_back(GatherBaseColumnEagerOnGpu(
                    base, scol.logical_type, cids.As<int32_t>(), out_rows,
                    scol.indexed_allow_null_sentinel || allow_null_sentinel, device_id));
                st.late_mat_payload_gather_cols.fetch_add(1ULL, std::memory_order_relaxed);
                st.late_mat_payload_gather_rows.fetch_add(out_rows, std::memory_order_relaxed);
                continue;
            }
            if (CanDeferStoreRefColumn(scol)) {
                DeviceColumn out;
                out.logical_type = scol.logical_type;
                out.dtype = scol.dtype;
                out.row_count = out_rows;
                out.byte_count = 0ULL;
                out.has_nulls = scol.has_nulls || allow_null_sentinel;
                out.device_id = device_id;
                out.storage_kind = scol.storage_kind;
                out.ref_table_hash = scol.ref_table_hash;
                out.ref_table_rows = scol.ref_table_rows;
                out.ref_col_idx = scol.ref_col_idx;
                if (scol.IsDirectStoreRef()) {
                    out.indexed_row_ids = shared_direct_ids.Share();
                    out.indexed_allow_null_sentinel = allow_null_sentinel;
                    if (direct_share_used) {
                        st.late_mat_row_id_shares.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                    direct_share_used = true;
                } else {
                    bool reused = false;
                    const DeviceBuffer &cids = get_composed_ids(scol, reused);
                    (void)reused;
                    out.indexed_row_ids = cids.Share();
                    out.indexed_allow_null_sentinel =
                        scol.indexed_allow_null_sentinel || allow_null_sentinel;
                }
                st.late_mat_deferred_cols.fetch_add(1ULL, std::memory_order_relaxed);
                dst.columns.push_back(std::move(out));
                continue;
            }
            if (new_flat_col_map[i] != std::numeric_limits<uint32_t>::max()) {
                DeviceColumn out;
                out.logical_type = scol.logical_type;
                out.dtype = scol.dtype;
                out.row_count = out_rows;
                out.byte_count = 0ULL;
                out.has_nulls = scol.has_nulls || allow_null_sentinel;
                out.device_id = device_id;
                out.storage_kind = TENZZA_STORAGE_FLAT;
                out.deferred_source = new_flat_source;
                out.deferred_col_idx = new_flat_col_map[i];
                out.indexed_row_ids = shared_direct_ids.Share();
                out.indexed_allow_null_sentinel = allow_null_sentinel;
                if (direct_share_used) {
                    st.late_mat_row_id_shares.fetch_add(1ULL, std::memory_order_relaxed);
                }
                direct_share_used = true;
                record_lineage_frame(new_flat_source, out.indexed_row_ids, allow_null_sentinel);
                st.late_mat_deferred_cols.fetch_add(1ULL, std::memory_order_relaxed);
                dst.columns.push_back(std::move(out));
                continue;
            }
            // Non-deferrable column (nested, transient dict, SQLNULL, FIXED_COMP_REF I128, or tiny flat).
            dst.columns.push_back(
                GatherColumn(scol, d_row_ids, out_rows, allow_null_sentinel, device_id));
        }
        if (!tbl_lineage->frames.empty()) {
            dst.lineage = std::move(tbl_lineage);
        }
        return dst;
    }

    // Materialization path: deduplicate compose_row_ids once per lineage group, then execute
    // heterogeneous batched fixed gather + single-pass VARCHAR gathers.
    std::vector<DeviceColumn> fallback_flats;
    fallback_flats.reserve(n_out);
    std::vector<ResolvedMaterializeCol> plan(n_out);

    for (size_t i = 0u; i < n_out; ++i) {
        const DeviceColumn &scol = src.columns[src_indices[i]];
        ResolvedMaterializeCol &p = plan[i];
        p.logical_type = scol.logical_type;

        if (scol.row_count == 0ULL) {
            if (!allow_null_sentinel) {
                throw InternalException(
                    "GatherTableProjected: cannot gather non-empty output from empty source");
            }
            p.root_col = &scol;
            p.d_ids = d_row_ids;
            p.allow_null_sentinel = true;
            p.is_batch_fixed = false;
            continue;
        }
        if (scol.IsDeferredLineage()) {
            const DeviceColumn &base = ResolveDeferredBaseCol(scol);
            if (can_compose) {
                bool reused = false;
                const DeviceBuffer &cids = get_composed_ids(scol, reused);
                (void)reused;
                p.root_col = &base;
                p.d_ids = cids.As<int32_t>();
                p.allow_null_sentinel = scol.indexed_allow_null_sentinel || allow_null_sentinel;
                p.use_base_store_view = false;
                p.is_batch_fixed = IsFixedBatchRootCandidate(base, out_rows);
            } else {
                fallback_flats.push_back(MaterializeStoreRefToFlatOnGpu(scol, device_id));
                const DeviceColumn &fl = fallback_flats.back();
                p.root_col = &fl;
                p.d_ids = d_row_ids;
                p.allow_null_sentinel = allow_null_sentinel;
                p.use_base_store_view = false;
                p.is_batch_fixed = IsFixedBatchRootCandidate(fl, out_rows);
            }
            continue;
        }
        if (scol.IsIndexedStoreRef()) {
            if (can_compose) {
                bool reused = false;
                const DeviceBuffer &cids = get_composed_ids(scol, reused);
                (void)reused;
                p.root_col = &scol;
                p.d_ids = cids.As<int32_t>();
                p.allow_null_sentinel = scol.indexed_allow_null_sentinel || allow_null_sentinel;
                p.use_base_store_view = true;
                p.is_batch_fixed = IsFixedBatchRootCandidate(scol, out_rows);
            } else {
                fallback_flats.push_back(MaterializeStoreRefToFlatOnGpu(scol, device_id));
                const DeviceColumn &fl = fallback_flats.back();
                p.root_col = &fl;
                p.d_ids = d_row_ids;
                p.allow_null_sentinel = allow_null_sentinel;
                p.use_base_store_view = false;
                p.is_batch_fixed = IsFixedBatchRootCandidate(fl, out_rows);
            }
            continue;
        }
        p.root_col = &scol;
        p.d_ids = d_row_ids;
        p.allow_null_sentinel = allow_null_sentinel;
        p.use_base_store_view = scol.IsGpuColumnStoreRef();
        p.is_batch_fixed = IsFixedBatchRootCandidate(scol, out_rows);
    }

    ExecuteMaterializedGatherPlanOnGpu(plan, out_rows, device_id, true, dst);
    return dst;
}

DeviceTable MaterializeTableSliceOnGpu(const DeviceTable &src,
                                       uint64_t row_offset,
                                       uint64_t count,
                                       int32_t device_id,
                                       std::vector<uint8_t> *materialized_mask_out) {
    const size_t ncols = src.columns.size();
    DeviceTable dst;
    dst.row_count = count;
    dst.device_id = device_id;
    dst.bindings = src.bindings;
    if (materialized_mask_out != nullptr) {
        materialized_mask_out->assign(ncols, 0u);
    }
    if (ncols == 0u || count == 0ULL) {
        dst.columns.reserve(ncols);
        for (size_t c = 0u; c < ncols; ++c) {
            dst.columns.push_back(AllocateDeviceColumn(
                src.columns[c].logical_type, src.columns[c].dtype, 0ULL, 0ULL, true, device_id));
        }
        return dst;
    }

    const bool full_table = (row_offset == 0ULL && count == src.row_count);
    DeviceBuffer arange_ids;
    bool have_arange = false;
    auto get_arange = [&]() -> const int32_t * {
        if (full_table) return nullptr;
        if (!have_arange) {
            arange_ids = MakeArangeI32OnGpu(static_cast<int64_t>(row_offset), count, device_id);
            have_arange = true;
        }
        return arange_ids.As<int32_t>();
    };

    std::vector<ResolvedMaterializeCol> plan(ncols);
    for (size_t c = 0u; c < ncols; ++c) {
        const DeviceColumn &scol = src.columns[c];
        ResolvedMaterializeCol &p = plan[c];
        p.logical_type = scol.logical_type;

        if (scol.IsFlat() || scol.IsNativeNested() ||
            scol.logical_type.id() == LogicalTypeId::SQLNULL) {
            p.root_col = &scol;
            if (materialized_mask_out != nullptr || full_table) {
                p.is_passthrough_flat = true;
            } else {
                p.d_ids = get_arange();
                p.allow_null_sentinel = false;
                p.use_base_store_view = false;
                p.is_batch_fixed = IsFixedBatchRootCandidate(scol, count);
            }
            continue;
        }
        if (scol.IsTransientDict() || scol.IsTransientCompressedFixed()) {
            p.root_col = &scol;
            if (materialized_mask_out != nullptr || full_table) {
                p.is_passthrough_flat = true;
            } else {
                p.d_ids = get_arange();
                p.allow_null_sentinel = false;
                p.use_base_store_view = false;
                p.is_batch_fixed = false;
            }
            continue;
        }
        if (materialized_mask_out != nullptr) {
            (*materialized_mask_out)[c] = 1u;
        }
        if (scol.IsDeferredLineage()) {
            const DeviceColumn &base = ResolveDeferredBaseCol(scol);
            p.root_col = &base;
            p.d_ids = scol.indexed_row_ids.As<int32_t>() + row_offset;
            p.allow_null_sentinel = scol.indexed_allow_null_sentinel;
            p.use_base_store_view = false;
            p.is_batch_fixed = IsFixedBatchRootCandidate(base, count);
            continue;
        }
        if (scol.IsIndexedStoreRef()) {
            p.root_col = &scol;
            p.d_ids = scol.indexed_row_ids.As<int32_t>() + row_offset;
            p.allow_null_sentinel = scol.indexed_allow_null_sentinel;
            p.use_base_store_view = true;
            p.is_batch_fixed = IsFixedBatchRootCandidate(scol, count);
            continue;
        }
        // Direct GpuColumnStoreRef
        p.root_col = &scol;
        p.d_ids = get_arange();
        p.allow_null_sentinel = false;
        p.use_base_store_view = true;
        p.is_batch_fixed = IsFixedBatchRootCandidate(scol, count);
    }

    ExecuteMaterializedGatherPlanOnGpu(plan, count, device_id, true, dst);
    if (materialized_mask_out == nullptr) {
        for (size_t c = 0u; c < ncols; ++c) {
            if (dst.columns[c].IsTransientDict()) dst.columns[c] = MaterializeTransientDictToFlatOnGpu(dst.columns[c], device_id);
            else if (dst.columns[c].IsTransientCompressedFixed()) dst.columns[c] = MaterializeTransientFixedToFlatOnGpu(dst.columns[c], device_id);
        }
    }
    return dst;
}

void MaterializeSelectedColsToFlatOnGpu(const DeviceTable &src,
                                        const std::vector<uint8_t> &need_mask,
                                        int32_t device_id,
                                        std::vector<DeviceColumn> &out_cols) {
    const size_t ncols = src.columns.size();
    if (out_cols.size() < ncols) {
        out_cols.resize(ncols);
    }
    std::vector<size_t> sel_indices;
    sel_indices.reserve(ncols);
    for (size_t c = 0u; c < ncols && c < need_mask.size(); ++c) {
        if (need_mask[c] == 0u) continue;
        const DeviceColumn &scol = src.columns[c];
        if (scol.IsFlat() || scol.IsNativeNested() ||
            scol.logical_type.id() == LogicalTypeId::SQLNULL) {
            out_cols[c] = ShareColumn(scol);
            continue;
        }
        if (scol.IsTransientDict()) { out_cols[c] = MaterializeTransientDictToFlatOnGpu(scol, device_id); continue; }
        if (scol.IsTransientCompressedFixed()) { out_cols[c] = MaterializeTransientFixedToFlatOnGpu(scol, device_id); continue; }
        if (src.row_count == 0ULL || scol.row_count == 0ULL) {
            out_cols[c] = AllocateDeviceColumn(scol.logical_type, scol.dtype, 0ULL, 0ULL, false,
                                               device_id);
            continue;
        }
        sel_indices.push_back(c);
    }
    if (sel_indices.empty()) {
        return;
    }

    const uint64_t count = src.row_count;
    std::vector<ResolvedMaterializeCol> plan(sel_indices.size());
    for (size_t i = 0u; i < sel_indices.size(); ++i) {
        const DeviceColumn &scol = src.columns[sel_indices[i]];
        ResolvedMaterializeCol &p = plan[i];
        p.logical_type = scol.logical_type;
        if (scol.IsDeferredLineage()) {
            const DeviceColumn &base = ResolveDeferredBaseCol(scol);
            p.root_col = &base;
            p.d_ids = scol.indexed_row_ids.As<int32_t>();
            p.allow_null_sentinel = scol.indexed_allow_null_sentinel;
            p.use_base_store_view = false;
            p.is_batch_fixed = IsFixedBatchRootCandidate(base, count);
        } else if (scol.IsIndexedStoreRef()) {
            p.root_col = &scol;
            p.d_ids = scol.indexed_row_ids.As<int32_t>();
            p.allow_null_sentinel = scol.indexed_allow_null_sentinel;
            p.use_base_store_view = true;
            p.is_batch_fixed = IsFixedBatchRootCandidate(scol, count);
        } else {
            p.root_col = &scol;
            p.d_ids = nullptr;
            p.allow_null_sentinel = false;
            p.use_base_store_view = true;
            p.is_batch_fixed = IsFixedBatchRootCandidate(scol, count);
        }
    }

    DeviceTable tmp_dst;
    tmp_dst.row_count = count;
    tmp_dst.device_id = device_id;
    ExecuteMaterializedGatherPlanOnGpu(plan, count, device_id, true, tmp_dst);
    for (size_t i = 0u; i < sel_indices.size(); ++i) {
        out_cols[sel_indices[i]] = std::move(tmp_dst.columns[i]);
    }
}

DeviceTable GatherTable(const DeviceTable &src, const int32_t *d_row_ids,
                              uint64_t out_rows, bool allow_null_sentinel, int32_t device_id) {
    const vector<idx_t> empty_pm;
    return GatherTableProjected(src, empty_pm, nullptr, d_row_ids, out_rows, allow_null_sentinel,
                                device_id, true);
}

DeviceColumn CloneDeviceColumn(const DeviceColumn &src, int32_t device_id) {
    if (src.IsDeferredLineage()) {
        if (src.device_id == device_id) {
            return ShareColumn(src);
        }
        DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(src, src.device_id);
        return CloneDeviceColumn(flat, device_id);
    }
    if (src.IsIndexedStoreRef()) {
        DeviceColumn dst;
        dst.logical_type = src.logical_type;
        dst.dtype = src.dtype;
        dst.row_count = src.row_count;
        dst.byte_count = 0ULL;
        dst.has_nulls = src.has_nulls;
        dst.device_id = device_id;
        dst.storage_kind = src.storage_kind;
        dst.ref_table_hash = src.ref_table_hash;
        dst.ref_table_rows = src.ref_table_rows;
        dst.ref_col_idx = src.ref_col_idx;
        dst.indexed_allow_null_sentinel = src.indexed_allow_null_sentinel;
        const uint64_t nbytes = src.row_count * sizeof(int32_t);
        dst.indexed_row_ids.Allocate(nbytes, device_id);
        const PrimitivesApiTable &api = RequirePrimitivesApi();
        if (src.device_id == device_id && api.compose_row_ids != nullptr) {
            CheckPrimStatus(api.compose_row_ids(
                               nullptr, src.ref_table_rows, src.indexed_row_ids.As<int32_t>(),
                               src.row_count, src.indexed_allow_null_sentinel ? 1u : 0u,
                               dst.indexed_row_ids.As<int32_t>(), device_id),
                           "CloneDeviceColumn(IndexedStoreRef)");
        } else if (nbytes > 0ULL) {
            std::vector<int32_t> host_ids(static_cast<size_t>(src.row_count));
            src.indexed_row_ids.CopyToHost(host_ids.data(), nbytes);
            dst.indexed_row_ids.CopyFromHost(host_ids.data(), nbytes);
        }
        return dst;
    }
    if (src.device_id == device_id || src.IsGpuColumnStoreRef()) {
        return ShareColumn(src);
    }
    if (src.row_count == 0ULL) {
        return AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, device_id);
    }
    DeviceBuffer arange = MakeArangeI32OnGpu(0LL, src.row_count, device_id);
    return GatherColumn(src, arange.As<int32_t>(), src.row_count, false, device_id);
}

DeviceTable CloneDeviceTable(const DeviceTable &src, int32_t device_id) {
    if (src.device_id == device_id) {
        return ShareTable(src);
    }
    if (src.has_filter_bitmask) {
        DeviceTable compacted = CompactFilteredTableOnGpu(src, src.device_id);
        return CloneDeviceTable(compacted, device_id);
    }
    if (src.row_count == 0ULL) {
        DeviceTable dst;
        dst.row_count = 0ULL;
        dst.device_id = device_id;
        dst.bindings = src.bindings;
        dst.columns.reserve(src.columns.size());
        for (size_t c = 0; c < src.columns.size(); ++c) {
            dst.columns.push_back(AllocateDeviceColumn(
                src.columns[c].logical_type, src.columns[c].dtype, 0ULL, 0ULL, true, device_id));
        }
        return dst;
    }
    DeviceBuffer arange = MakeArangeI32OnGpu(0LL, src.row_count, device_id);
    const vector<idx_t> empty_pm;
    return GatherTableProjected(src, empty_pm, &arange, arange.As<int32_t>(), src.row_count, false,
                                device_id, true);
}

DeviceTable SliceTable(const DeviceTable &src, uint64_t offset, uint64_t count,
                             int32_t device_id) {
    auto make_empty = [&]() -> DeviceTable {
        DeviceTable empty;
        empty.row_count = 0ULL;
        empty.device_id = device_id;
        empty.bindings = src.bindings;
        empty.columns.reserve(src.columns.size());
        for (size_t c = 0; c < src.columns.size(); ++c) {
            empty.columns.push_back(AllocateDeviceColumn(
                src.columns[c].logical_type, src.columns[c].dtype, 0ULL, 0ULL, true, device_id));
        }
        return empty;
    };
    if (src.row_count == 0ULL || count == 0ULL) {
        return make_empty();
    }
    const vector<idx_t> empty_pm;
    if (src.has_filter_bitmask) {
        if (src.has_filter_surviving_count && src.filter_surviving_count == 0ULL) {
            return make_empty();
        }
        DeviceBuffer d_ids_storage;
        const int32_t *d_ids_ptr = nullptr;
        uint64_t surviving = 0ULL;
        const bool reuse_cached_ids =
            src.device_id == device_id && src.has_filter_surviving_count &&
            !src.filter_surviving_row_ids.Empty() && src.filter_surviving_count <= src.row_count &&
            src.filter_surviving_count * sizeof(uint32_t) <=
                src.filter_surviving_row_ids.SizeBytes();
        if (reuse_cached_ids) {
            d_ids_ptr = src.filter_surviving_row_ids.As<int32_t>();
            surviving = src.filter_surviving_count;
        } else {
            const PrimitivesApiTable &api = RequirePrimitivesApi();
            const uint64_t ids_cap =
                (src.has_filter_surviving_count && src.filter_surviving_count <= src.row_count)
                    ? std::max<uint64_t>(1ULL, src.filter_surviving_count)
                    : src.row_count;
            d_ids_storage.Allocate(ids_cap * sizeof(uint32_t), device_id);
            CheckPrimStatus(api.select_nonzero(nullptr, src.filter_bitmask.As<uint64_t>(),
                                              src.row_count, d_ids_storage.As<uint32_t>(),
                                              &surviving, device_id),
                           "SliceTable:select_nonzero");
            d_ids_ptr = d_ids_storage.As<int32_t>();
        }
        if (offset >= surviving) {
            return make_empty();
        }
        const uint64_t clamped = std::min<uint64_t>(count, surviving - offset);
        return GatherTableProjected(src, empty_pm, nullptr, d_ids_ptr + offset, clamped, false,
                                    device_id, clamped <= 4096ULL);
    }
    if (offset >= src.row_count) {
        return make_empty();
    }
    const uint64_t clamped = std::min<uint64_t>(count, src.row_count - offset);
    if (offset == 0ULL && clamped == src.row_count && src.device_id == device_id) {
        return ShareTable(src);
    }
    if (clamped <= 4096ULL) {
        DeviceBuffer arange = MakeArangeI32OnGpu(static_cast<int64_t>(offset), clamped, device_id);
        return GatherTableProjected(src, empty_pm, &arange, arange.As<int32_t>(), clamped, false,
                                    device_id, true);
    }
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    DeviceTable dst;
    dst.row_count = clamped;
    dst.device_id = device_id;
    dst.bindings = src.bindings;
    dst.columns.reserve(src.columns.size());
    std::unordered_map<uint64_t, DeviceBuffer> sliced_ids_cache;
    DeviceBuffer arange;
    bool have_arange = false;
    auto get_sliced_ids = [&](const DeviceColumn &scol) -> DeviceBuffer {
        const uint64_t aid = scol.indexed_row_ids.AllocId();
        auto it = sliced_ids_cache.find(aid);
        if (it != sliced_ids_cache.end()) {
            GetGatherBridgeTelemetryAtomics().late_mat_row_id_shares.fetch_add(
                1ULL, std::memory_order_relaxed);
            return it->second.Share();
        }
        DeviceBuffer buf(clamped * sizeof(int32_t), device_id);
        CheckPrimStatus(DeviceMemcpyD2D(api, buf.Data(), scol.indexed_row_ids.As<int32_t>() + offset,
                                        clamped * sizeof(int32_t), device_id),
                        "SliceTable:indexed_ids_d2d");
        auto ins = sliced_ids_cache.emplace(aid, std::move(buf));
        return ins.first->second.Share();
    };
    bool direct_arange_shared = false;
    const bool late_mat_on = IsLateMatLineageEnabled();
    for (size_t c = 0; c < src.columns.size(); ++c) {
        const DeviceColumn &scol = src.columns[c];
        if ((scol.IsDeferredLineage() || scol.IsIndexedStoreRef()) && scol.device_id == device_id) {
            DeviceColumn out;
            out.logical_type = scol.logical_type;
            out.dtype = scol.dtype;
            out.row_count = clamped;
            out.byte_count = 0ULL;
            out.has_nulls = scol.has_nulls;
            out.device_id = device_id;
            out.storage_kind = scol.storage_kind;
            out.ref_table_hash = scol.ref_table_hash;
            out.ref_table_rows = scol.ref_table_rows;
            out.ref_col_idx = scol.ref_col_idx;
            out.deferred_source = scol.deferred_source;
            out.deferred_col_idx = scol.deferred_col_idx;
            out.indexed_allow_null_sentinel = scol.indexed_allow_null_sentinel;
            out.indexed_row_ids = get_sliced_ids(scol);
            dst.columns.push_back(std::move(out));
            continue;
        }
        if (!have_arange) {
            arange = MakeArangeI32OnGpu(static_cast<int64_t>(offset), clamped, device_id);
            have_arange = true;
        }
        if (late_mat_on && scol.IsDirectStoreRef() && CanDeferStoreRefColumn(scol) &&
            scol.device_id == device_id) {
            DeviceColumn out;
            out.logical_type = scol.logical_type;
            out.dtype = scol.dtype;
            out.row_count = clamped;
            out.byte_count = 0ULL;
            out.has_nulls = scol.has_nulls;
            out.device_id = device_id;
            out.storage_kind = scol.storage_kind;
            out.ref_table_hash = scol.ref_table_hash;
            out.ref_table_rows = scol.ref_table_rows;
            out.ref_col_idx = scol.ref_col_idx;
            out.indexed_row_ids = arange.Share();
            out.indexed_allow_null_sentinel = false;
            auto &st = GetGatherBridgeTelemetryAtomics();
            st.late_mat_deferred_cols.fetch_add(1ULL, std::memory_order_relaxed);
            if (direct_arange_shared) {
                st.late_mat_row_id_shares.fetch_add(1ULL, std::memory_order_relaxed);
            }
            direct_arange_shared = true;
            dst.columns.push_back(std::move(out));
            continue;
        }
        dst.columns.push_back(
            GatherColumn(scol, arange.As<int32_t>(), clamped, false, device_id));
    }
    return dst;
}

DeviceBuffer PackBoolColumnToBitmaskOnGpu(const DeviceColumn &bool_col, int32_t device_id) {
    if (bool_col.dtype != TENZZA_DTYPE_BOOL) {
        throw InternalException("PackBoolColumnToBitmaskOnGpu requires BOOL column");
    }
    if (bool_col.IsStoreRef()) {
        DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(bool_col, device_id);
        return PackBoolColumnToBitmaskOnGpu(flat, device_id);
    }
    const uint64_t n = bool_col.row_count;
    const uint64_t words = BitmaskWordCount(n);
    DeviceBuffer out_bits(words * sizeof(uint64_t), device_id);
    if (n == 0ULL) {
        return out_bits;
    }

    if (bool_col.data.Empty()) {
        out_bits.Memset(0, words * sizeof(uint64_t));
        return out_bits;
    }

    const PrimitivesApiTable &api = RequirePrimitivesApi();
    if (api.pack_bool_to_bitmask != nullptr) {
        const uint64_t *vbits =
            bool_col.has_nulls ? bool_col.valid_bits.As<uint64_t>() : nullptr;
        CheckPrimStatus(api.pack_bool_to_bitmask(bool_col.data.As<uint8_t>(), vbits, nullptr, n,
                                                out_bits.As<uint64_t>(), 0u, device_id),
                       "PackBoolColumnToBitmaskOnGpu:pack_bool_to_bitmask");
        return out_bits;
    }

    // Legacy fallback if native library lacks `tenzza_prim_pack_bool_to_bitmask`.
    out_bits.Memset(0, words * sizeof(uint64_t));
    DeviceBuffer tmp_u8;
    void *scratch_data = nullptr;
    if (bool_col.data.IsUnique()) {
        scratch_data = bool_col.data.Data();
    } else {
        tmp_u8.Allocate(n, device_id);
        scratch_data = tmp_u8.Data();
    }

    TenzzaColumnView lhs_v;
    std::memset(&lhs_v, 0, sizeof(lhs_v));
    lhs_v.d_data = bool_col.data.Data();
    lhs_v.d_valid_bits = bool_col.has_nulls ? bool_col.valid_bits.As<uint64_t>() : nullptr;
    lhs_v.row_count = n;
    lhs_v.dtype = TENZZA_DTYPE_U8;
    lhs_v.storage_kind = TENZZA_STORAGE_FLAT;
    lhs_v.has_nulls = bool_col.has_nulls ? 1u : 0u;

    TenzzaColumnView rhs_v;
    std::memset(&rhs_v, 0, sizeof(rhs_v));
    rhs_v.d_data = bool_col.data.Data();
    rhs_v.d_valid_bits = out_bits.As<uint64_t>();
    rhs_v.row_count = n;
    rhs_v.dtype = TENZZA_DTYPE_U8;
    rhs_v.storage_kind = TENZZA_STORAGE_FLAT;
    rhs_v.has_nulls = 1u;

    TenzzaColumnView dst_v;
    std::memset(&dst_v, 0, sizeof(dst_v));
    dst_v.d_data = scratch_data;
    dst_v.d_valid_bits = out_bits.As<uint64_t>();
    dst_v.row_count = n;
    dst_v.dtype = TENZZA_DTYPE_U8;
    dst_v.storage_kind = TENZZA_STORAGE_FLAT;
    dst_v.has_nulls = 1u;

    CheckPrimStatus(api.elementwise_where(TENZZA_EW_WHERE, bool_col.data.As<uint8_t>(), &lhs_v,
                                         &rhs_v, 0LL, 0LL, &dst_v, device_id),
                   "PackBoolColumnToBitmaskOnGpu:WHERE");
    return out_bits;
}

DeviceBuffer IntersectBitmasksOnGpu(const DeviceBuffer &lhs, const DeviceBuffer &rhs,
                                       uint64_t row_count, int32_t device_id) {
    const uint64_t words = BitmaskWordCount(row_count);
    DeviceBuffer out_bits(words * sizeof(uint64_t), device_id);
    if (row_count == 0ULL) {
        return out_bits;
    }
    TenzzaColumnView va;
    std::memset(&va, 0, sizeof(va));
    va.d_valid_bits = lhs.As<uint64_t>();
    va.row_count = row_count;
    va.dtype = TENZZA_DTYPE_U8;
    va.storage_kind = TENZZA_STORAGE_FLAT;
    va.has_nulls = 1u;

    TenzzaColumnView vb;
    std::memset(&vb, 0, sizeof(vb));
    vb.d_valid_bits = rhs.As<uint64_t>();
    vb.row_count = row_count;
    vb.dtype = TENZZA_DTYPE_U8;
    vb.storage_kind = TENZZA_STORAGE_FLAT;
    vb.has_nulls = 1u;

    TenzzaColumnView vdst;
    std::memset(&vdst, 0, sizeof(vdst));
    vdst.d_valid_bits = out_bits.As<uint64_t>();
    vdst.row_count = row_count;
    vdst.dtype = TENZZA_DTYPE_U8;
    vdst.storage_kind = TENZZA_STORAGE_FLAT;
    vdst.has_nulls = 1u;

    const PrimitivesApiTable &api = RequirePrimitivesApi();
    CheckPrimStatus(api.elementwise_where(TENZZA_EW_VALIDITY_AND, nullptr, &va, &vb, 0LL, 0LL,
                                         &vdst, device_id),
                   "IntersectBitmasksOnGpu:VALIDITY_AND");
    return out_bits;
}

DeviceTable CompactFilteredTableOnGpu(const DeviceTable &src, int32_t device_id) {
    if (!src.has_filter_bitmask) {
        return ShareTable(src);
    }
    if (src.row_count == 0ULL ||
        (src.has_filter_surviving_count && src.filter_surviving_count == 0ULL)) {
        DeviceTable empty;
        empty.row_count = 0ULL;
        empty.device_id = device_id;
        empty.bindings = src.bindings;
        empty.columns.reserve(src.columns.size());
        for (size_t c = 0; c < src.columns.size(); ++c) {
            empty.columns.push_back(AllocateDeviceColumn(
                src.columns[c].logical_type, src.columns[c].dtype, 0ULL, 0ULL, true, device_id));
        }
        return empty;
    }
    const bool reuse_cached_ids =
        src.device_id == device_id && src.has_filter_surviving_count &&
        !src.filter_surviving_row_ids.Empty() && src.filter_surviving_count <= src.row_count &&
        src.filter_surviving_count * sizeof(uint32_t) <= src.filter_surviving_row_ids.SizeBytes();
    if (reuse_cached_ids) {
        if (src.filter_surviving_count == src.row_count) {
            DeviceTable res = ShareTable(src);
            res.has_filter_bitmask = false;
            res.filter_bitmask.Reset();
            res.has_filter_surviving_count = false;
            res.filter_surviving_count = 0ULL;
            res.filter_surviving_row_ids.Reset();
            return res;
        }
        const vector<idx_t> empty_pm;
        return GatherTableProjected(src, empty_pm, &src.filter_surviving_row_ids,
                                    src.filter_surviving_row_ids.As<int32_t>(),
                                    src.filter_surviving_count, false, device_id, false);
    }
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    const uint64_t ids_cap =
        (src.has_filter_surviving_count && src.filter_surviving_count <= src.row_count)
            ? std::max<uint64_t>(1ULL, src.filter_surviving_count)
            : src.row_count;
    DeviceBuffer d_ids(ids_cap * sizeof(uint32_t), device_id);
    uint64_t surviving = 0ULL;
    CheckPrimStatus(api.select_nonzero(nullptr, src.filter_bitmask.As<uint64_t>(), src.row_count,
                                      d_ids.As<uint32_t>(), &surviving, device_id),
                   "CompactFilteredTableOnGpu:select_nonzero");
    if (surviving == src.row_count) {
        DeviceTable res = ShareTable(src);
        res.has_filter_bitmask = false;
        res.filter_bitmask.Reset();
        res.has_filter_surviving_count = false;
        res.filter_surviving_count = 0ULL;
        res.filter_surviving_row_ids.Reset();
        return res;
    }
    const vector<idx_t> empty_pm;
    return GatherTableProjected(src, empty_pm, &d_ids, d_ids.As<int32_t>(), surviving, false,
                                device_id, false);
}

void EnsureCompactedOnGpu(DeviceTable &tbl, int32_t device_id) {
    if (tbl.has_filter_bitmask) {
        tbl = CompactFilteredTableOnGpu(tbl, device_id);
    }
}

bool TryCompressStringColumnOnGpu(const DeviceColumn &src, const LogicalType &target_type,
                                  TenzzaDType target_dtype, int32_t device_id,
                                  DeviceColumn &dst_out) {
    if (src.dtype != TENZZA_DTYPE_VARCHAR) {
        return false;
    }
    if (target_dtype != TENZZA_DTYPE_U8 && target_dtype != TENZZA_DTYPE_U16 &&
        target_dtype != TENZZA_DTYPE_U32 && target_dtype != TENZZA_DTYPE_U64) {
        return false;
    }
    if (src.row_count == 0ULL) {
        dst_out = AllocateDeviceColumn(target_type, target_dtype, 0ULL, 0ULL, true, device_id);
        return true;
    }
    TenzzaPrimCompressStringFn compress_fn = nullptr;
    TenzzaPrimScatterBoolFn scatter_fn = nullptr;
    ResolveExtendedPrimitives(compress_fn, scatter_fn);
    (void)scatter_fn;
    if (compress_fn == nullptr) {
        return false;
    }

    if (src.IsIndexedStoreRef() || src.IsTransientDict()) {
        DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(src, device_id);
        return TryCompressStringColumnOnGpu(flat, target_type, target_dtype, device_id, dst_out);
    }
    DeviceColumn dst =
        AllocateDeviceColumn(target_type, target_dtype, src.row_count, 0ULL, true, device_id);
    const TenzzaColumnView src_view = src.MakeView();
    TenzzaColumnView dst_view = dst.MakeMutableView();
    const int32_t rc = compress_fn(&src_view, &dst_view, device_id);
    if (rc == TENZZA_PRIM_ERR_OVERFLOW || rc == TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE) {
        return false;
    }
    CheckPrimStatus(rc, "TryCompressStringColumnOnGpu");
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    dst_out = std::move(dst);
    return true;
}

bool TryScatterBoolMaskOnGpu(const DeviceColumn &src_bool, const uint32_t *d_row_ids,
                             uint64_t src_count, uint64_t dst_rows, int32_t device_id,
                             DeviceColumn &dst_out) {
    if (src_bool.dtype != TENZZA_DTYPE_BOOL) {
        return false;
    }
    if (src_bool.IsStoreRef()) {
        DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(src_bool, device_id);
        return TryScatterBoolMaskOnGpu(flat, d_row_ids, src_count, dst_rows, device_id, dst_out);
    }
    if (dst_rows == 0ULL) {
        if (src_count > 0ULL) {
            return false;
        }
        dst_out = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, true,
                                       device_id);
        return true;
    }
    TenzzaPrimCompressStringFn compress_fn = nullptr;
    TenzzaPrimScatterBoolFn scatter_fn = nullptr;
    ResolveExtendedPrimitives(compress_fn, scatter_fn);
    (void)compress_fn;
    if (scatter_fn == nullptr) {
        return false;
    }

    DeviceColumn dst =
        AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, dst_rows, 0ULL, true, device_id);
    const TenzzaColumnView src_view = src_bool.MakeView();
    TenzzaColumnView dst_view = dst.MakeMutableView();
    const int32_t rc =
        scatter_fn(&src_view, d_row_ids, src_count, dst_rows, &dst_view, device_id);
    CheckPrimStatus(rc, "TryScatterBoolMaskOnGpu");
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    dst_out = std::move(dst);
    return true;
}

} // namespace tenzza
} // namespace duckdb
