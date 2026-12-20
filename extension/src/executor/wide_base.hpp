// SPDX-License-Identifier: Apache-2.0
// Internal implementation included at the end of column_bridge.cpp. Only
// physical DuckDB vectors use this path, before any query-specific expression.
#pragma once

#include "executor/table_cache_invalidation.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_primitives_api.h"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/object_cache.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include <atomic>
#include <exception>

namespace duckdb {
namespace tenzza {
namespace {

// The versioned table hash is the same as for compressed columns. A distinct
// open lifetime additionally guards against allocator reuse after reopening a
// database at the same path. The DuckDB object contains only a generation ID.
struct WideDatabaseOpen : ObjectCacheEntry {
    uint64_t id;
    decltype(&tenzza_base128_retire) retire;
    explicit WideDatabaseOpen(decltype(retire) retire_p) : retire(retire_p) {
        static std::atomic<uint64_t> next(1u);
        id = next.fetch_add(1u, std::memory_order_relaxed);
    }
    ~WideDatabaseOpen() override { retire(id); }
    static std::string ObjectType() { return "tenzza.base128.open.v1"; }
    std::string GetObjectType() override { return ObjectType(); }
};

struct PhysicalWideRead {
    ClientContext &ctx;
    DuckTableEntry &table;
    const StorageIndex &index;
    const LogicalType &type;
    const PrimitivesApiTable &api;
    uint64_t rows;
    std::exception_ptr failure;

    // One aligned host tile serves even a multi-GiB column. The regular native
    // vector bridge owns all logical packing, including UUID, UINT128 and INTERVAL.
    void Read(void *dst, uint64_t *dst_valid, uint8_t &has_nulls) {
        const uint64_t tile = std::min<uint64_t>(rows, 65536u);
        const uint64_t capacity = std::min<uint64_t>(rows, tile + STANDARD_VECTOR_SIZE);
        const size_t width = sizeof(TenzzaI128);
        std::vector<uint8_t> bytes(capacity * width);
        std::vector<uint64_t> valid(BitmaskWordCount(capacity));
        bool nullable = false;
        uint64_t offset = 0, used = 0;
        auto flush = [&](uint64_t n) {
            CheckPrimStatus(api.memcpy_h2d(static_cast<uint8_t *>(dst) + offset * width,
                                          bytes.data(), n * width, 0), "base128 payload");
            CheckPrimStatus(api.memcpy_h2d(dst_valid + offset / 64u, valid.data(),
                                          BitmaskWordCount(n) * sizeof(uint64_t), 0), "base128 validity");
            offset += n;
            used -= n;
            if (used) {
                std::memmove(bytes.data(), bytes.data() + n * width, used * width);
                std::memmove(valid.data(), valid.data() + n / 64u, BitmaskWordCount(used) * sizeof(uint64_t));
            }
            if (offset < rows) {
                std::fill(bytes.begin() + used * width, bytes.end(), 0u);
                std::fill(valid.begin() + BitmaskWordCount(used), valid.end(), 0ULL);
            }
        };

        vector<StorageIndex> ids{index};
        auto &tx = DuckTransaction::Get(ctx, table.catalog);
        TableScanState scan;
        table.GetStorage().InitializeScan(ctx, tx, scan, ids, nullptr);
        DataChunk chunk;
        chunk.Initialize(ctx, {type});
        AddStorageRgScanFallback(1);
        for (;;) {
            CheckQueryCancelled(ctx);
            chunk.Reset();
            table.GetStorage().Scan(tx, chunk, scan);
            const uint64_t n = chunk.size();
            if (!n) break;
            if (n > capacity - used || n > rows - offset - used)
                throw InternalException("Physical column exceeds its snapshot");
            UploadSingleFixedChunk(chunk.data[0], n, used, type, TENZZA_DTYPE_I128, bytes, valid, nullable);
            used += n;
            if (used >= tile) flush(tile);
        }
        if (offset + used != rows) throw InternalException("Incomplete physical column snapshot");
        if (used) flush(used);
        has_nulls = nullable ? 1u : 0u;
    }

    static int32_t Fill(void *context, void *dst, uint64_t *valid, uint8_t *nullable) {
        auto &reader = *static_cast<PhysicalWideRead *>(context);
        try {
            reader.Read(dst, valid, *nullable);
            return TENZZA_PRIM_OK;
        } catch (...) {
            reader.failure = std::current_exception();
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }
};

bool FetchWidePoints(PhysicalWideRead &reader, const int32_t *selected_ids, uint64_t count,
                     DeviceColumn &out) {
    std::vector<int32_t> selected(count);
    CheckPrimStatus(reader.api.memcpy_d2h(selected.data(), selected_ids, count * sizeof(int32_t), 0),
                   "base128 point identifiers");
    Vector rowids(LogicalType::ROW_TYPE, count);
    auto *ids = FlatVector::GetData<row_t>(rowids);
    for (size_t i = 0; i < count; ++i) {
        if (selected[i] < 0 || static_cast<uint64_t>(selected[i]) >= reader.rows) return false;
        ids[i] = selected[i];
    }
    auto &tx = DuckTransaction::Get(reader.ctx, reader.table.catalog);
    vector<StorageIndex> columns{reader.index};
    DataChunk chunk;
    chunk.Initialize(reader.ctx, {reader.type});
    ColumnFetchState pins;
    AddStorageRgScanFallback(1);
    reader.table.GetStorage().Fetch(tx, chunk, columns, rowids, count, pins);
    if (chunk.size() != count) return false;
    out = UploadVectorToDeviceColumn(chunk.data[0], count, reader.type, 0);
    return true;
}

} // namespace

bool TryLoadWideBaseColumn(ClientContext &ctx, DuckTableEntry &table, uint64_t table_hash,
                           uint64_t rows, const StorageIndex &index, const LogicalType &type,
                           int32_t device_id, DeviceColumn &out,
                           const int32_t *selected_ids, uint64_t selected_rows) {
    const auto col_idx = index.GetPrimaryIndex();
    if (device_id != 0 || !rows || rows > (1ULL << 30) || col_idx >= table.GetStorage().ColumnCount() ||
        (selected_ids && (!selected_rows || selected_rows > STANDARD_VECTOR_SIZE)) ||
        (!selected_ids && selected_rows) ||
        ResolveColumnType(type).ResidentLayout() != ResidentLayout::WIDE_BITS ||
        table.GetColumns().GetColumn(PhysicalIndex(col_idx)).GetType() != type ||
        !IsTableCleanForGpuResidentCache(ctx, table) ||
        table.GetStorage().GetTotalRows() != rows || ComputeVersionedGpuTableHash(table) != table_hash)
        return false;
    CheckQueryCancelled(ctx);
    const auto &api = RequirePrimitivesApi();
    PhysicalWideRead reader{ctx, table, index, type, api, rows, {}};
    if (api.acquire_base128 && api.retire_base128 && api.abi_version == TENZZA_PRIMITIVES_ABI_VERSION &&
        table.ParentCatalog().GetAttached().IsReadOnly()) {
        const auto open = ObjectCache::GetObjectCache(ctx).GetOrCreate<WideDatabaseOpen>(
            WideDatabaseOpen::ObjectType() + "/" + std::to_string(table.ParentCatalog().GetOid()),
            api.retire_base128);
        if (open) {
            TenzzaBase128Lease lease{};
            const int32_t status = api.acquire_base128(table_hash, rows, static_cast<uint32_t>(col_idx),
                open->id, device_id, selected_ids ? nullptr : PhysicalWideRead::Fill, &reader, &lease);
            if (reader.failure) std::rethrow_exception(reader.failure);
            if (status == TENZZA_PRIM_OK) {
                if (!lease.owner || !lease.release) throw InternalException("Invalid base column owner");
                std::shared_ptr<void> pin(lease.owner, lease.release);
                DeviceColumn full;
                full.logical_type = type;
                full.dtype = TENZZA_DTYPE_I128;
                full.device_id = device_id;
                full.row_count = rows;
                full.has_nulls = lease.valid_bits != nullptr;
                full.data = DeviceBuffer::Borrow(lease.values, rows * sizeof(TenzzaI128), device_id, pin);
                if (full.has_nulls)
                    full.valid_bits = DeviceBuffer::Borrow(lease.valid_bits, BitmaskWordCount(rows) * sizeof(uint64_t), device_id, pin);
                SetStorageColLayout(TENZZA_COL_FIXED_128);
                if (selected_ids) out = GatherColumn(full, selected_ids, selected_rows, false, device_id);
                else out = std::move(full);
                return true;
            }
            if (status != 1) CheckPrimStatus(status, "acquire_base128");
        }
    }
    // No room or no optional provider: read only this physical column.
    if (selected_ids) return FetchWidePoints(reader, selected_ids, selected_rows, out);
    DeviceColumn local = AllocateDeviceColumn(type, TENZZA_DTYPE_I128, rows, 0u, true, device_id);
    uint8_t nullable = 0;
    reader.Read(local.data.Data(), local.valid_bits.As<uint64_t>(), nullable);
    local.has_nulls = nullable != 0;
    out = std::move(local);
    return true;
}

} // namespace tenzza
} // namespace duckdb
