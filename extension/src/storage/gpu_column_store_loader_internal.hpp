// SPDX-License-Identifier: Apache-2.0
// Internal shared helpers across GPU column store loader and legacy scan TUs (strict -std=c++11).
#pragma once

#include "storage/gpu_column_store_loader.hpp"
#include "tenzza_optimizer_hook.hpp"

#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

#ifdef TENZZA_PACKED_VARCHAR_130

struct PreReadTzdbWaveSlab {
    uint32_t rg_begin = 0u;
    uint32_t rg_end = 0u;
    uint8_t *buf = nullptr;
    size_t cap = 0u;
    size_t written = 0u;
    std::vector<uint64_t> offs;
    std::vector<uint8_t> codecs;
    std::vector<uint32_t> cbytes;

    PreReadTzdbWaveSlab() = default;
    PreReadTzdbWaveSlab(const PreReadTzdbWaveSlab &) = delete;
    PreReadTzdbWaveSlab &operator=(const PreReadTzdbWaveSlab &) = delete;
    PreReadTzdbWaveSlab(PreReadTzdbWaveSlab &&o) noexcept
        : rg_begin(o.rg_begin), rg_end(o.rg_end), buf(o.buf), cap(o.cap), written(o.written),
          offs(std::move(o.offs)), codecs(std::move(o.codecs)), cbytes(std::move(o.cbytes)) {
        o.buf = nullptr;
        o.cap = 0u;
        o.written = 0u;
    }
    PreReadTzdbWaveSlab &operator=(PreReadTzdbWaveSlab &&o) noexcept {
        if (this != &o) {
            if (buf) std::free(buf);
            rg_begin = o.rg_begin;
            rg_end = o.rg_end;
            buf = o.buf;
            cap = o.cap;
            written = o.written;
            offs = std::move(o.offs);
            codecs = std::move(o.codecs);
            cbytes = std::move(o.cbytes);
            o.buf = nullptr;
            o.cap = 0u;
            o.written = 0u;
        }
        return *this;
    }
    ~PreReadTzdbWaveSlab() {
        if (buf) std::free(buf);
    }
};

struct PreReadTzdbWaveCache {
    uint32_t cidx = 0u;
    uint32_t pre_end_rg = 0u;
    size_t total_bytes = 0u;
    std::vector<PreReadTzdbWaveSlab> slabs;
    std::vector<std::pair<uint32_t, uint32_t>> rg_loc; // [rg] -> (slab_idx, local_k)

    void Clear() {
        slabs.clear();
        rg_loc.clear();
        pre_end_rg = 0u;
        total_bytes = 0u;
    }
};

bool PreReadTzdbColumnWavesWhileGpuInit(const TzdbTableHandle &tz, uint32_t cidx,
                                        uint64_t expected_rows, size_t max_bytes,
                                        PreReadTzdbWaveCache &out);
bool ServeTzdbWaveFromPreReadOrDisk(const TzdbTableHandle &tz, uint32_t cidx,
                                    PreReadTzdbWaveCache *pre, uint32_t rg_begin, uint32_t rg_end,
                                    uint8_t *dst_pinned_4k, size_t dst_cap,
                                    std::vector<uint64_t> &out_offs,
                                    std::vector<uint8_t> &out_codecs,
                                    std::vector<uint32_t> &out_cbytes,
                                    size_t &out_written, std::string &err);
bool UploadTzdbVarcharColumnWithPreReadUnlocked(const TzdbTableHandle &tz,
                                                const TenzzaColKey &key, uint32_t cidx,
                                                uint64_t total_rows, PreReadTzdbWaveCache *pre,
                                                const TenzzaColumnStoreAPI *store,
                                                bool allow_fallback);

inline uint32_t TenzzaHostFsstMeasureLen(const uint8_t *p, uint32_t clen, const uint8_t sym_len[256]) {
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

inline uint32_t TenzzaHostFsstDecode(const uint8_t *p, uint32_t clen,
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

bool TenzzaExtractIntConstant(const Value &v, int64_t &out);
bool TenzzaExtractSingleIntFilter(const TableFilter &tf, int32_t &pred_op_out, int64_t &val_out);

bool EnsureGpuFixedColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt, uint64_t th,
                                  uint64_t total_rows, StorageIndex col_idx,
                                  const LogicalType &col_type, unsigned workers,
                                  const TenzzaColumnStoreAPI *store);
bool EnsureGpuFixedCompColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt,
                                      uint64_t table_hash, uint64_t total_rows,
                                      StorageIndex col_idx, const LogicalType &col_type,
                                      const TenzzaColumnStoreAPI *store,
                                      bool allow_fallback, unsigned fallback_workers,
                                      size_t read_threads = 20u);
bool EnsureGpuTzdbFixedCompColumn(const TzdbTableHandle &tz, uint64_t table_hash, uint32_t cidx,
                                  const TenzzaColumnStoreAPI *store);
bool EnsureGpuTzdbFixedCompColumnLazyStore(const TzdbTableHandle &tz, uint64_t table_hash,
                                           uint32_t cidx);
bool PrefetchTzdbFixedColumnAndWaitGpu(const TzdbTableHandle &tz, uint64_t table_hash,
                                       uint32_t cidx,
                                       const TenzzaColumnStoreAPI **out_store);
bool EnsureGpuTzdbVarcharNativeCompColumn(const TzdbTableHandle &tz, uint64_t table_hash,
                                          uint32_t cidx,
                                          const TenzzaColumnStoreAPI *store);
bool EnsureGpuTzdbVarcharNativeCompColumnLazyStore(const TzdbTableHandle &tz, uint64_t table_hash,
                                                   uint32_t cidx);
bool PrefetchTzdbVarcharColumnAndWaitGpu(const TzdbTableHandle &tz, uint64_t table_hash,
                                         uint32_t cidx,
                                         const TenzzaColumnStoreAPI **out_store);
bool EnsureGpuVarcharColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt, uint64_t th,
                                    uint64_t total_rows, StorageIndex col_idx,
                                    unsigned workers,
                                    const TenzzaColumnStoreAPI *store);
bool EnsureGpuVarcharNativeCompColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt,
                                              uint64_t table_hash, uint64_t total_rows,
                                              StorageIndex col_idx,
                                              const TenzzaColumnStoreAPI *store,
                                              bool allow_fallback, unsigned fallback_workers,
                                              size_t read_threads = 20u);
size_t GpuVarcharConcurrentMemCap(ClientContext &ctx, DuckTableEntry &dt,
                                 uint64_t total_rows, size_t max_cols);

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
