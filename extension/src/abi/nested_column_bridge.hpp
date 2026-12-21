// SPDX-License-Identifier: Apache-2.0
// M2 Unified IR Column Bridge helpers:
//   - Native Arrow-style NESTED_{LIST,STRUCT,MAP} & FIXED_VECTOR H2D / D2H / Gather / SortKey
//   - TransientDict (VARCHAR_DICT_TRANSIENT) Gather / Canonicalize / Flat Materialization
// Preserves exact IEEE-754 float/double bit patterns without lossy sort-key round-tripping.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"

#include <cstdint>

namespace duckdb {
namespace tenzza {

// Deterministic FNV-1a schema hash for a nested DuckDB LogicalType tree.
uint64_t ComputeNestedSchemaHash(const LogicalType &type);

// Allocates an empty/skeleton native nested or FIXED_VECTOR DeviceColumn matching `logical_type`.
DeviceColumn AllocateEmptyNativeNestedColumn(const LogicalType &logical_type, TenzzaDType dtype,
                                             uint64_t row_count, bool alloc_valid_bits,
                                             int32_t device_id);

// Creates an all-NULL native nested or FIXED_VECTOR DeviceColumn of `row_count` rows on GPU.
DeviceColumn MakeAllNullNativeNestedColumnOnGpu(const LogicalType &logical_type, uint64_t row_count,
                                                int32_t device_id);

// Uploads a DuckDB nested/array Vector directly to GPU as native Arrow-style TenzzaColumnView.
DeviceColumn UploadNativeNestedVectorToDeviceColumn(Vector &src_vec, uint64_t count,
                                                    const LogicalType &logical_type,
                                                    int32_t device_id);

// Uploads column `col_idx` of a ColumnDataCollection directly as a native nested DeviceColumn.
DeviceColumn UploadNativeNestedColumnFromCollection(const ColumnDataCollection &src, idx_t col_idx,
                                                    const LogicalType &logical_type,
                                                    int32_t device_id);

// Recursively downloads a slice [row_offset, row_offset + count) of a native nested column to host.
void DownloadNativeNestedSlabToHost(const DeviceColumn &col, uint64_t row_offset, uint64_t count,
                                    int32_t device_id, HostColumnSlab &out_slab);

// Recursively copies a host native nested slab directly into DuckDB List/Struct/Map/Array Vector.
void CopyNativeNestedSlabToVector(const HostColumnSlab &slab, uint64_t local_offset, uint64_t count,
                                  Vector &dst_vec);

// Gathers a native nested or FIXED_VECTOR column on GPU via `tenzza_prim_gather_nested_column`.
DeviceColumn GatherNativeNestedColumnOnGpu(const DeviceColumn &src, const int32_t *d_row_ids,
                                           uint64_t out_rows, bool allow_null_sentinel,
                                           int32_t device_id);

// Encodes a native nested / FIXED_VECTOR column into canonical binary sort-key FLAT VARCHAR
// via `tenzza_prim_nested_encode_sort_key` strictly for ORDER BY / GROUP BY / JOIN / DISTINCT /
// comparison without mutating or losing raw bit precision in `src`.
DeviceColumn EncodeNativeNestedSortKeyOnGpu(const DeviceColumn &src, int32_t device_id);

// Row-wise multiplex of two native nested columns according to a BOOL selector (valid && true -> lhs).
DeviceColumn MuxNativeNestedColumnsOnGpu(const DeviceColumn &cond_bool,
                                         const DeviceColumn &lhs_nested,
                                         const DeviceColumn &rhs_nested, int32_t device_id);

// Row-wise concatenation of two native nested / FIXED_VECTOR columns with identical schema.
DeviceColumn ConcatNativeNestedColumnsOnGpu(const DeviceColumn &lhs_nested,
                                            const DeviceColumn &rhs_nested, int32_t device_id);

// Materializes a VARCHAR_DICT_TRANSIENT column into FLAT VARCHAR via `tenzza_dict_materialize_flat`.
DeviceColumn MaterializeTransientDictToFlatOnGpu(const DeviceColumn &src, int32_t device_id);

// Canonicalizes a VARCHAR_DICT_TRANSIENT column via `tenzza_dict_canonicalize` (no-op if canonical).
DeviceColumn CanonicalizeTransientDictOnGpu(const DeviceColumn &src, int32_t device_id);

// Gathers a VARCHAR_DICT_TRANSIENT column by gathering only uint32 codes and sharing the dictionary.
DeviceColumn GatherTransientDictColumnOnGpu(const DeviceColumn &src, const int32_t *d_row_ids,
                                            uint64_t out_rows, bool allow_null_sentinel,
                                            int32_t device_id);

// Adopts an engine-allocated native nested or flat TenzzaColumnView (such as outputs from
// `tenzza_agg_string_list_eval` or `tenzza_agg_multi_quantile_mode_eval`) with ref-counted cleanup
// via `free_fn` (e.g., `tenzza_agg_free_nested_output`).
DeviceColumn AdoptNativeNestedColumn(const TenzzaColumnView &raw_view,
                                     const LogicalType &logical_type, int32_t device_id,
                                     void (*free_fn)(TenzzaColumnView *, int32_t));

} // namespace tenzza
} // namespace duckdb
