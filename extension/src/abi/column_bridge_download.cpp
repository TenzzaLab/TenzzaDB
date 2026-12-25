// SPDX-License-Identifier: Apache-2.0
// Native GPU VRAM column bridge: GPU -> DuckDB download, StoreRef materialization,
// GPU gather, clone, slice, bitmask compaction, string compression, and VNative predicates.
// Strict -std=c++11; SC-12 invariant: zero dependencies on executor headers.

#include "abi/column_bridge.hpp"
#include "abi/column_bridge_internal.hpp"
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
#include <cstring>
#include <limits>
#include <mutex>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

typedef int32_t (*TenzzaPrimCompressStringFn)(const TenzzaColumnView *, TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaPrimScatterBoolFn)(const TenzzaColumnView *, const uint32_t *, uint64_t,
                                        uint64_t, TenzzaColumnView *, int32_t);

struct ExtendedPrimitivesLoader {
    std::mutex mu;
    std::string cached_path;
    void *handle;
    TenzzaPrimCompressStringFn compress_string;
    TenzzaPrimScatterBoolFn scatter_bool;

    ExtendedPrimitivesLoader()
        : handle(nullptr), compress_string(nullptr), scatter_bool(nullptr) {}
};

#if !defined(_WIN32)
template <typename FnPtr>
FnPtr ResolveBridgeSym(void *handle, const char *name) {
    if (handle == nullptr || name == nullptr) {
        return nullptr;
    }
    void *raw = dlsym(handle, name);
    FnPtr out = nullptr;
    if (raw != nullptr) {
        std::memcpy(&out, &raw, sizeof(out));
    }
    return out;
}
#endif

void ResolveExtendedPrimitives(TenzzaPrimCompressStringFn &compress_out,
                                  TenzzaPrimScatterBoolFn &scatter_out) {
    compress_out = nullptr;
    scatter_out = nullptr;
    const PrimitivesApiTable &api = GetPrimitivesApi();
    if (!api.library_loaded || api.library_path.empty()) {
        return;
    }
#if !defined(_WIN32)
    static ExtendedPrimitivesLoader loader;
    std::lock_guard<std::mutex> guard(loader.mu);
    if (loader.cached_path != api.library_path) {
        loader.cached_path = api.library_path;
        loader.compress_string = nullptr;
        loader.scatter_bool = nullptr;
        void *h = dlopen(api.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (h != nullptr) {
            loader.handle = h;
            loader.compress_string =
                ResolveBridgeSym<TenzzaPrimCompressStringFn>(h, "tenzza_prim_compress_string");
            loader.scatter_bool =
                ResolveBridgeSym<TenzzaPrimScatterBoolFn>(h, "tenzza_prim_scatter_bool");
        }
    }
    compress_out = loader.compress_string;
    scatter_out = loader.scatter_bool;
#endif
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
        if (row_offset == 0ULL && count == col.row_count) {
            DeviceColumn flat = MaterializeTransientDictToFlatOnGpu(col, device_id);
            DownloadColumnSlabToHost(flat, 0ULL, count, device_id, out_slab);
        } else {
            DeviceBuffer ids = MakeArangeI32OnGpu(static_cast<int64_t>(row_offset), count, device_id);
            DeviceColumn sliced =
                GatherTransientDictColumnOnGpu(col, ids.As<int32_t>(), count, false, device_id);
            DeviceColumn flat = MaterializeTransientDictToFlatOnGpu(sliced, device_id);
            DownloadColumnSlabToHost(flat, 0ULL, count, device_id, out_slab);
        }
        return;
    }
    if (col.IsIndexedStoreRef()) {
        DeviceColumn flat_slice = GatherOrUnpackStoreRefVarcharOnGpu(
            col.logical_type, col.MakeBaseStoreView(),
            col.indexed_row_ids.As<int32_t>() + row_offset, count,
            col.indexed_allow_null_sentinel, device_id);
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
                : GatherColumn(col, batch_ids.As<int32_t>(), count, false, device_id);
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
        for (uint64_t slab_off = 0ULL; slab_off < surviving; slab_off += slab_cap) {
            CheckQueryCancelled(ctx);
            const uint64_t slab_rows = std::min<uint64_t>(slab_cap, surviving - slab_off);
            const int32_t *slab_ids = d_ids_ptr + slab_off;
            for (size_t c = 0; c < ncols; ++c) {
                DeviceColumn gathered =
                    GatherColumn(src.columns[c], slab_ids, slab_rows, false, device_id);
                DownloadColumnSlabToHost(gathered, 0ULL, slab_rows, device_id, slabs[c]);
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

    const uint64_t slab_cap = batch_cap * 64ULL;
    std::vector<HostColumnSlab> slabs(ncols);
    for (uint64_t slab_off = 0ULL; slab_off < src.row_count; slab_off += slab_cap) {
        CheckQueryCancelled(ctx);
        const uint64_t slab_rows = std::min<uint64_t>(slab_cap, src.row_count - slab_off);
        if (ncols) {
            const auto &api = RequirePrimitivesApi();
            FixedSlabReadback queue(api, device_id);
            auto *batch = device_id == 0 && api.memcpy_d2h_batch && ncols > 1u ? &queue : nullptr;
            for (size_t c = 0; c < ncols; ++c)
                ReadColumnSlab(src.columns[c], slab_off, slab_rows, device_id, slabs[c], batch);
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
}

// ============================================================================
// Resident GpuColumnStore Unpack, Gather, Clone, Slice & Bitmask Helpers
// ============================================================================

namespace {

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
    const uint64_t words = BitmaskWordCount(out_rows);
    dst.valid_bits.Allocate(words * sizeof(uint64_t), device_id);
    // Mode A probe: data == nullptr computes exact total_bytes (and fills offsets/lengths/valid_bits).
    TenzzaColumnView probe_view = dst.MakeMutableView();
    probe_view.d_data = nullptr;
    probe_view.byte_count = 0ULL;
    const int32_t probe_rc = api.gather(&src_view, d_row_ids_or_null, out_rows,
                                        allow_null_sentinel ? 1u : 0u, &probe_view, device_id);
    if (probe_rc == TENZZA_PRIM_ERR_OVERFLOW) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: GatherStoreRef(VARCHAR):probe: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    CheckPrimStatus(probe_rc, "GatherStoreRef(VARCHAR):probe");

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
    TenzzaColumnView copy_view = dst.MakeMutableView();
    CheckPrimStatus(api.gather(&src_view, d_row_ids_or_null, out_rows,
                              allow_null_sentinel ? 1u : 0u, &copy_view, device_id),
                   "GatherStoreRef(VARCHAR):copy");
    dst.row_count = copy_view.row_count;
    dst.byte_count = copy_view.byte_count;
    dst.has_nulls = (copy_view.has_nulls != 0u);
    return dst;
}

} // namespace

DeviceColumn MaterializeStoreRefToFlatOnGpu(const DeviceColumn &src, int32_t device_id) {
    if (src.IsFlat() || src.IsNativeNested()) {
        return ShareColumn(src);
    }
    if (src.IsTransientDict()) {
        return MaterializeTransientDictToFlatOnGpu(src, device_id);
    }
    if (src.row_count == 0ULL) {
        return AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, device_id);
    }
    if (src.IsIndexedStoreRef()) {
        return GatherOrUnpackStoreRefVarcharOnGpu(src.logical_type, src.MakeBaseStoreView(),
                                                  src.indexed_row_ids.As<int32_t>(),
                                                  src.row_count, src.indexed_allow_null_sentinel,
                                                  device_id);
    }
    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        return GatherOrUnpackStoreRefVarcharOnGpu(src.logical_type, src.MakeBaseStoreView(),
                                                  nullptr, src.row_count, false, device_id);
    }
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    DeviceColumn dst =
        AllocateDeviceColumn(src.logical_type, src.dtype, src.row_count, 0ULL, true, device_id);
    const TenzzaColumnView src_view = src.MakeView();
    TenzzaColumnView dst_view = dst.MakeMutableView();
    CheckPrimStatus(api.gather(&src_view, nullptr, src.row_count, 0u, &dst_view, device_id),
                   "MaterializeStoreRefToFlatOnGpu:fixed");
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    return dst;
}

void EnsureFlatOnGpu(DeviceColumn &col, int32_t device_id) {
    if (col.IsStoreRef()) {
        col = MaterializeStoreRefToFlatOnGpu(col, device_id);
    }
}

void EnsureTableFlatOnGpu(DeviceTable &tbl, int32_t device_id) {
    for (size_t c = 0; c < tbl.columns.size(); ++c) {
        if (tbl.columns[c].IsStoreRef()) {
            tbl.columns[c] = MaterializeStoreRefToFlatOnGpu(tbl.columns[c], device_id);
        }
    }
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

    if (src.IsNativeNested()) {
        return GatherNativeNestedColumnOnGpu(src, d_row_ids, out_rows, allow_null_sentinel,
                                             device_id);
    }
    if (src.IsTransientDict()) {
        return GatherTransientDictColumnOnGpu(src, d_row_ids, out_rows, allow_null_sentinel,
                                              device_id);
    }

    const PrimitivesApiTable &api = RequirePrimitivesApi();

    if (src.IsGpuColumnStoreRef() && src.dtype == TENZZA_DTYPE_VARCHAR) {
        if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF && d_row_ids != nullptr &&
            src.device_id == device_id) {
            DeviceColumn dict_out;
            if (TryGatherVarcharDictRefToTransientDictOnGpu(src, d_row_ids, out_rows,
                                                            allow_null_sentinel, device_id,
                                                            dict_out)) {
                return dict_out;
            }
        }
        if (d_row_ids != nullptr && src.device_id == device_id &&
            api.compose_row_ids != nullptr) {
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
                                                      out.indexed_row_ids.As<int32_t>(),
                                                      device_id),
                               "GatherColumn(IndexedStoreRef:direct)");
            } else {
                out.indexed_allow_null_sentinel =
                    src.indexed_allow_null_sentinel || allow_null_sentinel;
                CheckPrimStatus(
                    api.compose_row_ids(src.indexed_row_ids.As<int32_t>(), src.row_count,
                                           d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                                           out.indexed_row_ids.As<int32_t>(), device_id),
                    "GatherColumn(IndexedStoreRef:compose)");
            }
            return out;
        }
        if (src.IsIndexedStoreRef()) {
            DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(src, device_id);
            return GatherColumn(flat, d_row_ids, out_rows, allow_null_sentinel, device_id);
        }
        return GatherOrUnpackStoreRefVarcharOnGpu(src.logical_type, src.MakeBaseStoreView(),
                                                  d_row_ids, out_rows, allow_null_sentinel,
                                                  device_id);
    }

    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        if (src.byte_count == 0ULL) {
            DeviceColumn dst = AllocateDeviceColumn(src.logical_type, TENZZA_DTYPE_VARCHAR, out_rows,
                                                       0ULL, true, device_id);
            TenzzaColumnView src_view = src.MakeView();
            TenzzaColumnView dst_view = dst.MakeMutableView();
            CheckPrimStatus(api.gather(&src_view, d_row_ids, out_rows,
                                      allow_null_sentinel ? 1u : 0u, &dst_view, device_id),
                           "GatherColumn(VARCHAR:empty):gather");
            dst.row_count = dst_view.row_count;
            dst.byte_count = dst_view.byte_count;
            dst.has_nulls = (dst_view.has_nulls != 0u);
            return dst;
        }
        // Ensure source has lengths populated (const_cast safe only on local copy if needed).
        const DeviceColumn *src_ptr = &src;
        DeviceColumn tmp_with_lengths;
        if (src.lengths.Empty() && src.row_count > 0ULL) {
            tmp_with_lengths.logical_type = src.logical_type;
            tmp_with_lengths.dtype = TENZZA_DTYPE_VARCHAR;
            tmp_with_lengths.row_count = src.row_count;
            tmp_with_lengths.byte_count = src.byte_count;
            tmp_with_lengths.has_nulls = src.has_nulls;
            tmp_with_lengths.device_id = device_id;
            // Compute lengths directly into a temporary device buffer.
            DeviceBuffer computed_lens(src.row_count * sizeof(uint32_t), device_id);
            TenzzaColumnView in_views[2];
            std::memset(in_views, 0, sizeof(in_views));
            in_views[0].d_data = src.offsets.As<uint32_t>() + 1;
            in_views[0].row_count = src.row_count;
            in_views[0].dtype = TENZZA_DTYPE_U32;
            in_views[0].storage_kind = TENZZA_STORAGE_FLAT;
            in_views[1].d_data = src.offsets.As<uint32_t>();
            in_views[1].row_count = src.row_count;
            in_views[1].dtype = TENZZA_DTYPE_U32;
            in_views[1].storage_kind = TENZZA_STORAGE_FLAT;

            TenzzaColumnView out_v;
            std::memset(&out_v, 0, sizeof(out_v));
            out_v.d_data = computed_lens.Data();
            out_v.row_count = src.row_count;
            out_v.dtype = TENZZA_DTYPE_U32;
            out_v.storage_kind = TENZZA_STORAGE_FLAT;

            TenzzaExprProgramDesc prog;
            std::memset(&prog, 0, sizeof(prog));
            prog.num_instructions = 3;
            prog.output_reg = 2;
            prog.output_dtype = TENZZA_DTYPE_U32;
            prog.num_inputs = 2;
            prog.max_live_regs = 3;
            InitInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_U32);
            InitInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_U32);
            InitInstr(prog.instructions[2], TENZZA_EOP_SUBTRACT, 2, 0, 1, 0, TENZZA_DTYPE_U32);
            RunInternalExprVm(prog, in_views, 2u, out_v, device_id);
            tmp_with_lengths.lengths = std::move(computed_lens);
        }

        // 1. Gather lengths with validity & sentinel handling -> invalid rows get length 0.
        DeviceBuffer dst_lengths(out_rows * sizeof(uint32_t), device_id);
        TenzzaColumnView src_len_v;
        std::memset(&src_len_v, 0, sizeof(src_len_v));
        src_len_v.d_data =
            src.lengths.Empty() ? tmp_with_lengths.lengths.Data() : src.lengths.Data();
        src_len_v.d_valid_bits = src.valid_bits.As<uint64_t>();
        src_len_v.row_count = src.row_count;
        src_len_v.dtype = TENZZA_DTYPE_U32;
        src_len_v.storage_kind = TENZZA_STORAGE_FLAT;
        src_len_v.has_nulls = src.has_nulls ? 1u : 0u;

        TenzzaColumnView dst_len_v;
        std::memset(&dst_len_v, 0, sizeof(dst_len_v));
        dst_len_v.d_data = dst_lengths.Data();
        dst_len_v.row_count = out_rows;
        dst_len_v.dtype = TENZZA_DTYPE_U32;
        dst_len_v.storage_kind = TENZZA_STORAGE_FLAT;
        CheckPrimStatus(api.gather(&src_len_v, d_row_ids, out_rows,
                                  allow_null_sentinel ? 1u : 0u, &dst_len_v, device_id),
                       "GatherColumn(VARCHAR):lengths");

        // 2. Prefix sum gathered lengths on GPU and read back only the final 4-byte total.
        DeviceBuffer d_prefix(out_rows * sizeof(uint32_t), device_id);
        TenzzaColumnView psum_in = dst_len_v;
        psum_in.d_valid_bits = nullptr;
        TenzzaColumnView psum_out;
        std::memset(&psum_out, 0, sizeof(psum_out));
        psum_out.d_data = d_prefix.Data();
        psum_out.row_count = out_rows;
        psum_out.dtype = TENZZA_DTYPE_U32;
        psum_out.storage_kind = TENZZA_STORAGE_FLAT;
        CheckPrimStatus(api.prefix_sum(&psum_in, nullptr, 0u, &psum_out, device_id),
                       "GatherColumn(VARCHAR):prefix_sum");

        uint32_t total_bytes = 0u;
        CheckPrimStatus(api.memcpy_d2h(&total_bytes, d_prefix.As<uint32_t>() + (out_rows - 1ULL),
                                      sizeof(uint32_t), device_id),
                       "GatherColumn(VARCHAR):total_bytes");

        // 3. Allocate exact output VARCHAR buffer and run GPU VARCHAR gather.
        DeviceColumn dst = AllocateDeviceColumn(src.logical_type, TENZZA_DTYPE_VARCHAR, out_rows,
                                                   total_bytes, true, device_id);
        dst.lengths = std::move(dst_lengths);
        TenzzaColumnView src_view = src_ptr->MakeView();
        if (src_view.d_lens == nullptr) {
            src_view.d_lens = tmp_with_lengths.lengths.As<uint32_t>();
        }
        TenzzaColumnView dst_view = dst.MakeMutableView();
        CheckPrimStatus(api.gather(&src_view, d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                                  &dst_view, device_id),
                       "GatherColumn(VARCHAR):gather");
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        return dst;
    }

    // Fixed-width types (1..16 bytes) directly via tenzza_prim_gather.
    DeviceColumn dst =
        AllocateDeviceColumn(src.logical_type, src.dtype, out_rows, 0ULL, true, device_id);
    const TenzzaColumnView src_view = src.MakeView();
    TenzzaColumnView dst_view = dst.MakeMutableView();
    CheckPrimStatus(api.gather(&src_view, d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                              &dst_view, device_id),
                   "GatherColumn:fixed");
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    return dst;
}

DeviceTable GatherTable(const DeviceTable &src, const int32_t *d_row_ids,
                              uint64_t out_rows, bool allow_null_sentinel, int32_t device_id) {
    DeviceTable dst;
    dst.row_count = out_rows;
    dst.device_id = device_id;
    dst.bindings = src.bindings;
    dst.columns.reserve(src.columns.size());
    for (size_t c = 0; c < src.columns.size(); ++c) {
        dst.columns.push_back(
            GatherColumn(src.columns[c], d_row_ids, out_rows, allow_null_sentinel, device_id));
    }
    return dst;
}

DeviceColumn CloneDeviceColumn(const DeviceColumn &src, int32_t device_id) {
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
    return GatherTable(src, arange.As<int32_t>(), src.row_count, false, device_id);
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
        return GatherTable(src, d_ids_ptr + offset, clamped, false, device_id);
    }
    if (offset >= src.row_count) {
        return make_empty();
    }
    const uint64_t clamped = std::min<uint64_t>(count, src.row_count - offset);
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    DeviceTable dst;
    dst.row_count = clamped;
    dst.device_id = device_id;
    dst.bindings = src.bindings;
    dst.columns.reserve(src.columns.size());
    DeviceBuffer arange;
    bool have_arange = false;
    for (size_t c = 0; c < src.columns.size(); ++c) {
        const DeviceColumn &scol = src.columns[c];
        if (scol.IsIndexedStoreRef() && scol.device_id == device_id &&
            api.compose_row_ids != nullptr) {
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
            out.indexed_allow_null_sentinel = scol.indexed_allow_null_sentinel;
            out.indexed_row_ids.Allocate(clamped * sizeof(int32_t), device_id);
            CheckPrimStatus(api.compose_row_ids(
                               nullptr, scol.ref_table_rows,
                               scol.indexed_row_ids.As<int32_t>() + offset, clamped,
                               scol.indexed_allow_null_sentinel ? 1u : 0u,
                               out.indexed_row_ids.As<int32_t>(), device_id),
                           "SliceTable(IndexedStoreRef)");
            dst.columns.push_back(std::move(out));
            continue;
        }
        if (!have_arange) {
            arange = MakeArangeI32OnGpu(static_cast<int64_t>(offset), clamped, device_id);
            have_arange = true;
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
        return GatherTable(src, src.filter_surviving_row_ids.As<int32_t>(),
                              src.filter_surviving_count, false, device_id);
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
    return GatherTable(src, d_ids.As<int32_t>(), surviving, false, device_id);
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

bool TryEvalVNativeEmptyPredToBitmaskOnGpu(const DeviceColumn &col, bool want_non_empty,
                                           int32_t device_id, DeviceBuffer &bitmask_out) {
    if (col.dtype != TENZZA_DTYPE_VARCHAR || !col.IsDirectStoreRef() ||
        col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
        return false;
    }
    if (col.logical_type.id() == LogicalTypeId::VARCHAR) {
        const std::string raw_coll = StringType::GetCollation(col.logical_type);
        std::string low_coll = raw_coll;
        for (size_t i = 0; i < low_coll.size(); ++i) {
            if (low_coll[i] >= 'A' && low_coll[i] <= 'Z') {
                low_coll[i] = static_cast<char>(low_coll[i] - 'A' + 'a');
            }
        }
        if (!low_coll.empty() && low_coll != "binary" && low_coll != "posix" &&
            low_coll != "c") {
            throw NotImplementedException("NON_BINARY_COLLATION: " + raw_coll);
        }
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded ||
        (api.string_eval_compressed_capture == nullptr && api.string_eval_compressed == nullptr)) {
        return false;
    }
    if (col.row_count == 0ULL) {
        bitmask_out.Reset();
        return true;
    }

    const uint64_t words = BitmaskWordCount(col.row_count);
    DeviceBuffer bits(words * sizeof(uint64_t), device_id);

    TenzzaLikePatternDesc pat;
    std::memset(&pat, 0, sizeof(pat));
    pat.total_pattern_bytes = 0u;
    pat.num_segments = 1u;
    pat.collation_is_non_binary = 0u;

    const TenzzaColumnView src_view = col.MakeView();
    TenzzaColumnView dst_view;
    std::memset(&dst_view, 0, sizeof(dst_view));
    dst_view.d_data = nullptr; // Activates S1 Mode A direct bitmask output (zero BOOL alloc).
    dst_view.d_valid_bits = bits.As<uint64_t>();
    dst_view.row_count = col.row_count;
    dst_view.dtype = TENZZA_DTYPE_BOOL;
    dst_view.storage_kind = TENZZA_STORAGE_FLAT;
    dst_view.has_nulls = 0u;

    const int32_t op_kind =
        want_non_empty ? static_cast<int32_t>(TENZZA_STR_OP_NEQ)
                       : static_cast<int32_t>(TENZZA_STR_OP_EQ);
    const int32_t rc = (api.string_eval_compressed_capture != nullptr)
                           ? api.string_eval_compressed_capture(&src_view, op_kind, &pat, nullptr,
                                                           nullptr, &dst_view, device_id)
                           : api.string_eval_compressed(&src_view, op_kind, &pat, nullptr,
                                                        &dst_view, device_id);
    if (rc == TENZZA_STRING_ERR_NON_BINARY_COLLATION) {
        MapStringEngineStatusToDuckDBException(rc, "TryEvalVNativeEmptyPredToBitmaskOnGpu");
    }
    if (rc != TENZZA_STRING_OK) {
        return false;
    }
    bitmask_out = std::move(bits);
    return true;
}

} // namespace tenzza
} // namespace duckdb
