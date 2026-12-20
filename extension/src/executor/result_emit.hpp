// SPDX-License-Identifier: Apache-2.0
// Fast Pinned D2H DataChunk result materialization using tenzza_memcpy_d2h_pinned_batch
// with cooperative cancellation checkpoints and automatic fallback to DownloadTableToCollection
// for tiny (<4096 rows), masked, StoreRef, or nested result tables.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"

#include <cstdint>

namespace duckdb {

class ClientContext;
class ColumnDataCollection;

namespace tenzza {

// Transfers a GPU DeviceTable into a DuckDB ColumnDataCollection, accelerating large
// (>= 4096 rows) flat fixed-width and VARCHAR tables via tenzza_memcpy_d2h_pinned_batch
// and checking cancel_token_handle cooperatively between slabs/chunks.
void FastDownloadTableToCollection(ClientContext &ctx,
                                   const DeviceTable &src,
                                   int32_t device_id,
                                   uint64_t cancel_token_handle,
                                   ColumnDataCollection &out_collection);

} // namespace tenzza
} // namespace duckdb
