// SPDX-License-Identifier: Apache-2.0
// Internal shared helpers across GPU column store loader and legacy scan TUs (strict -std=c++11).
#pragma once

#include "runtime/legacy_scans/legacy_scan_decl.hpp"
#include "tqex_tcr_fused_c_api.h"

#include <cstdint>
#include <cstddef>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130

inline uint32_t TqexHostFsstMeasureLen(const uint8_t *p, uint32_t clen, const uint8_t sym_len[256]) {
    uint32_t out = 0;
    for (uint32_t i = 0; i < clen;) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) out += 1u;
            i += 2u;
        } else {
            out += sym_len[c];
            i += 1u;
        }
    }
    return out;
}

inline uint32_t TqexHostFsstDecode(const uint8_t *p, uint32_t clen,
                                   const uint64_t sym_table[256], const uint8_t sym_len[256],
                                   uint8_t *dst) {
    uint32_t pos = 0;
    for (uint32_t i = 0; i < clen;) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) dst[pos++] = p[i + 1u];
            i += 2u;
        } else {
            uint64_t w = sym_table[c];
            const uint32_t L = sym_len[c];
            for (uint32_t k = 0; k < L; ++k) {
                dst[pos++] = static_cast<uint8_t>(w & 0xFFu);
                w >>= 8u;
            }
            i += 1u;
        }
    }
    return pos;
}

bool TqexExtractIntConstant(const Value &v, int64_t &out);
bool TqexExtractSingleIntFilter(const TableFilter &tf, int32_t &pred_op_out, int64_t &val_out);

bool EnsureGpuFixedColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt, uint64_t th,
                                  uint64_t total_rows, StorageIndex col_idx,
                                  const LogicalType &col_type, unsigned workers,
                                  const tqex_gpu_store::GpuColumnStoreAPI *store);
bool EnsureGpuFixedCompColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt,
                                      uint64_t table_hash, uint64_t total_rows,
                                      StorageIndex col_idx, const LogicalType &col_type,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback, unsigned fallback_workers,
                                      size_t read_threads = 20u);
bool EnsureGpuTzdbFixedCompColumn(const TzdbTableHandle &tz, uint64_t table_hash, uint32_t cidx,
                                  const tqex_gpu_store::GpuColumnStoreAPI *store);
bool EnsureGpuTzdbVarcharColumn(const TzdbTableHandle &tz, uint64_t table_hash, uint32_t cidx,
                                const tqex_gpu_store::GpuColumnStoreAPI *store);
bool EnsureGpuVarcharColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt, uint64_t th,
                                    uint64_t total_rows, StorageIndex col_idx,
                                    unsigned workers,
                                    const tqex_gpu_store::GpuColumnStoreAPI *store);
bool EnsureGpuVarcharNativeCompColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt,
                                              uint64_t table_hash, uint64_t total_rows,
                                              StorageIndex col_idx,
                                              const tqex_gpu_store::GpuColumnStoreAPI *store,
                                              bool allow_fallback, unsigned fallback_workers,
                                              size_t read_threads = 20u);
size_t GpuVarcharConcurrentMemCap(ClientContext &ctx, DuckTableEntry &dt,
                                 uint64_t total_rows, size_t max_cols);

#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
