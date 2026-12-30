// SPDX-License-Identifier: Apache-2.0
// Cold-load budget, upper-bound footprint, and upload-pin changes are licensed under LicenseRef-MITNAR-1.0.
// Unified pure-storage TZDB row-group GPU loader, VRAM budget/metadata/ZoneMap tautology
// pruner, verified min-max metadata extractor, and reusable RG-slice GPU column loaders.
// Strict -std=c++11; ZERO executor/, optimizer/, or planner/ includes (SC-12).

#include "storage/tzdb_gpu_rg_loader.hpp"

#include "abi/engine_loader.hpp"
#include "abi/native_backend.hpp"
#include "abi/primitives_loader.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/tzdb_rg_tristate_prune.hpp"
#include "storage/tzdb_store_internal.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

typedef int (*TenzzaMemGetInfoFn)(size_t *, size_t *);

// Internal non-ABI budget-source metadata carried in TenzzaMemoryArbitratorStats::_pad[0]
// (mirrors engine/runtime/memory_arbitrator.hip; 0 = legacy engine / Metal / unknown).
static const uint8_t kArbBudgetMetaKnownFlag = 0x01u;
static const uint8_t kArbBudgetMetaApiOverrideFlag = 0x02u;
static const uint8_t kArbBudgetMetaEnvVramOnlyFlag = 0x04u;
static const uint8_t kArbBudgetMetaEnvBaseBorrowPermittedFlag = 0x08u;

TenzzaMemGetInfoFn ResolveGpuMemGetInfoFn() {
#if !defined(_WIN32)
    static std::mutex mu;
    static TenzzaMemGetInfoFn fn = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (fn != nullptr) return fn;
    auto lookup = [](void *h) -> void * {
        if (!h) return nullptr;
        void *s = dlsym(h, "hipMemGetInfo");
        return s ? s : dlsym(h, "cudaMemGetInfo");
    };
    void *sym = lookup(RTLD_DEFAULT);
    if (!sym) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!papi.library_path.empty()) sym = lookup(dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD));
    }
    if (!sym) {
        const TenzzaColumnStoreAPI *store = NativeEngineBackend::FastGpuColumnStoreAPI();
        Dl_info info;
        if (store && store->has_col && dladdr(reinterpret_cast<const void *>(store->has_col), &info) != 0 && info.dli_fname) {
            sym = lookup(dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD));
        }
    }
    if (!sym) {
        const char *libs[] = {"libamdhip64.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so"};
        for (size_t i = 0u; i < 4u && !sym; ++i) sym = lookup(dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD));
    }
    if (sym) std::memcpy(&fn, &sym, sizeof(fn));
    return fn;
#else
    return nullptr;
#endif
}

inline uint64_t SatAddU64(uint64_t a, uint64_t b) {
    return (a <= std::numeric_limits<uint64_t>::max() - b)
               ? (a + b)
               : std::numeric_limits<uint64_t>::max();
}

inline uint64_t SatMulU64(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    return (a > std::numeric_limits<uint64_t>::max() / b)
               ? std::numeric_limits<uint64_t>::max()
               : (a * b);
}

inline uint64_t SatAlign256U64(uint64_t x) {
    if (x == 0ULL) return 0ULL;
    if (x > std::numeric_limits<uint64_t>::max() - 255ULL) {
        return std::numeric_limits<uint64_t>::max();
    }
    return (x + 255ULL) & ~255ULL;
}

inline uint64_t ScalePctU64(uint64_t val, uint64_t pct) {
    return SatAddU64(SatMulU64(val / 100ULL, pct), ((val % 100ULL) * pct) / 100ULL);
}

#ifdef __APPLE__
inline uint64_t SatAlignPow2U64(uint64_t x, uint64_t align) {
    if (x == 0ULL) return 0ULL;
    const uint64_t mask = align - 1ULL;
    return (x > std::numeric_limits<uint64_t>::max() - mask)
               ? std::numeric_limits<uint64_t>::max()
               : ((x + mask) & ~mask);
}

// Mirrors engine/metal/metal_memory.mm STORE/QUERY pool rounding, Tier-B idle reuse slack,
// and 16 KiB Apple Silicon UMA page alignment.
inline uint64_t SatMetalStoreAllocU64(uint64_t bytes) {
    if (bytes == 0ULL) return 0ULL;
    const uint64_t min_cap = SatAlign256U64(bytes);
    if (min_cap == std::numeric_limits<uint64_t>::max()) return min_cap;
    return SatAlignPow2U64(SatAddU64(min_cap, SatAddU64(min_cap >> 4u, 4096ULL)), 16384ULL);
}

inline uint64_t SatMetalQueryAllocU64(uint64_t bytes) {
    if (bytes == 0ULL) return 0ULL;
    const uint64_t min_cap = SatAlign256U64(bytes);
    if (min_cap == std::numeric_limits<uint64_t>::max()) return min_cap;
    uint64_t rounded = min_cap;
    if (min_cap <= 4096ULL) {
        rounded = 4096ULL;
    } else if (min_cap <= (4ULL << 20)) {
        rounded = 4096ULL;
        while (rounded < min_cap) rounded <<= 1u;
    } else if (min_cap <= (512ULL << 20)) {
        uint64_t fl = 4ULL << 20;
        while ((fl << 1u) <= min_cap) fl <<= 1u;
        rounded = SatAlignPow2U64(min_cap, fl >> 2u);
    }
    const uint64_t max_reuse = SatAddU64(min_cap, SatAddU64(min_cap >> 2u, 65536ULL));
    return SatAlignPow2U64(std::max<uint64_t>(rounded, max_reuse), 16384ULL);
}

inline uint32_t MetalBitsForCardinalityU64(uint64_t card) {
    if (card <= 1ULL) return 0u;
    uint32_t bw = 0u;
    for (uint64_t v = card - 1ULL; v > 0ULL && bw < 32u; v >>= 1u) ++bw;
    return bw;
}

// Mirrors engine/metal/metal_fixed_comp.mm::decodeTzdbLogicalType.
bool DecodeMetalTzdbFixedSchema(uint8_t logical_type, uint8_t type_width,
                                uint64_t &width_out, bool &is_float_out) {
    is_float_out = false;
    uint64_t expected_w = 0ULL;
    switch (logical_type) {
    case TZDB_TYPE_BOOL: case TZDB_TYPE_UINT8: case TZDB_TYPE_INT8:
        expected_w = 1ULL; break;
    case TZDB_TYPE_UINT16: case TZDB_TYPE_INT16: case TZDB_TYPE_DECIMAL_16:
        expected_w = 2ULL; break;
    case TZDB_TYPE_UINT32: case TZDB_TYPE_INT32: case TZDB_TYPE_DATE: case TZDB_TYPE_DECIMAL_32:
        expected_w = 4ULL; break;
    case TZDB_TYPE_FLOAT:
        expected_w = 4ULL; is_float_out = true; break;
    case TZDB_TYPE_UINT64: case TZDB_TYPE_INT64: case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S: case TZDB_TYPE_TIMESTAMP_MS: case TZDB_TYPE_TIMESTAMP_NS:
    case TZDB_TYPE_DECIMAL_64:
        expected_w = 8ULL; break;
    case TZDB_TYPE_DOUBLE:
        expected_w = 8ULL; is_float_out = true; break;
    default: return false;
    }
    if (type_width != 0u && static_cast<uint64_t>(type_width) != expected_w) return false;
    width_out = expected_w;
    return true;
}

inline bool IsValidTzdbValidityModeMetal(uint8_t mode) {
    return mode == TZDB_VAL_ALL_VALID || mode == TZDB_VAL_ALL_NULL || mode == TZDB_VAL_BITMASK;
}

inline bool IsValidTzdbOuterCodecMetal(uint8_t oc) {
    return oc <= static_cast<uint8_t>(TENZZA_CODEC_LZ4_RANS);
}

inline uint64_t MetalChunkWaveRawBytesU64(uint8_t validity_mode, uint8_t outer_codec,
                                          uint32_t compressed_bytes, uint32_t uncompressed_bytes) {
    if (validity_mode == TZDB_VAL_ALL_NULL) return 0ULL;
    return (outer_codec == static_cast<uint8_t>(TENZZA_CODEC_ZSTD))
               ? static_cast<uint64_t>(std::max<uint32_t>(compressed_bytes, uncompressed_bytes))
               : static_cast<uint64_t>(compressed_bytes);
}

inline uint64_t MetalComputeWaveCapU64(uint64_t max_chunk_bytes) {
    const uint64_t default_wave_cap = 64ULL << 20;
    const uint64_t aligned = SatAddU64(SatAlignPow2U64(max_chunk_bytes, 65536ULL), 4096ULL);
    return std::max<uint64_t>(default_wave_cap, aligned);
}

inline uint64_t MetalChunkMicroBlocksU64(uint64_t ubytes) {
    if (ubytes == 0ULL) return 0ULL;
    const uint64_t blk = static_cast<uint64_t>(TZDB_MICROBLOCK_BYTES);
    return SatAddU64(ubytes, blk - 1ULL) / blk;
}

inline uint64_t MetalLz4MidUpperU64(uint64_t ubytes, uint64_t blocks) {
    return SatAddU64(ubytes, SatAddU64(ubytes / 255ULL, SatMulU64(blocks, 48ULL)));
}

// Conservative peak scratch inside engine/metal/metal_tzdb_codec.mm::tenzza_codec_decompress_batch.
uint64_t BoundMetalOuterDecodeScratchU64(uint64_t outer_blocks, bool has_lz4_rans,
                                         uint64_t lz4_rans_mid_bytes) {
    if (outer_blocks == 0ULL) return 0ULL;
    const uint64_t b_basic = SatAddU64(
        SatMetalQueryAllocU64(
            SatMulU64(outer_blocks, static_cast<uint64_t>(sizeof(TenzzaCodecPageDesc)))),
        SatMetalQueryAllocU64(SatMulU64(outer_blocks, 4ULL)));
    if (!has_lz4_rans) return b_basic;
    const uint64_t b_mid = SatMetalQueryAllocU64(std::max<uint64_t>(16ULL, lz4_rans_mid_bytes));
    const uint64_t b_r = SatAddU64(SatMetalQueryAllocU64(SatMulU64(outer_blocks, 24ULL)),
                                   SatMetalQueryAllocU64(SatMulU64(outer_blocks, 4ULL)));
    return SatAddU64(SatAddU64(b_mid, b_basic), b_r);
}

// Mirrors the streaming wave grouping loop of metal_fixed_comp.mm and metal_varchar_native.mm.
template <typename ChunkT, typename RangeFn>
uint64_t ComputeMetalMaxWaveScratchU64(const ChunkT *chunks, uint32_t num_chunks,
                                       uint64_t target_wave, RangeFn eval_range) {
    uint64_t max_wave_scratch = 0ULL;
    uint32_t rg = 0u;
    while (rg < num_chunks) {
        const uint32_t beg = rg;
        uint64_t est = 0ULL;
        while (rg < num_chunks) {
            const uint64_t raw_b = MetalChunkWaveRawBytesU64(
                chunks[rg].validity_mode, chunks[rg].outer_codec,
                chunks[rg].compressed_bytes, chunks[rg].uncompressed_bytes);
            const uint64_t cb = (chunks[rg].validity_mode == TZDB_VAL_ALL_NULL)
                                    ? 0ULL
                                    : SatAlignPow2U64(raw_b, 4096ULL);
            if (rg > beg && SatAddU64(est, cb) > target_wave) break;
            est = SatAddU64(est, cb);
            ++rg;
        }
        const uint64_t ws = eval_range(beg, rg);
        if (ws > max_wave_scratch) max_wave_scratch = ws;
    }
    return max_wave_scratch;
}

// Conservative peak GPU footprint for Apple Metal TZDB fixed uploaders
// (metal_fixed_comp.mm::uploadTzdbFixedStream/Col + metal_tzdb_codec.mm +
// metal_column_store.mm::installGpuFixedColumn).
uint64_t BoundTzdbFixedColMetalPeakGpuBytesUpper(const TzdbFixedDecodeChunkDesc *chunks,
                                                 uint32_t num_chunks, uint8_t logical_type,
                                                 uint8_t type_width, uint64_t expected_total_rows,
                                                 bool has_stream, bool has_col) {
    const uint64_t fail_closed = std::numeric_limits<uint64_t>::max();
    if (!chunks || num_chunks == 0u || (!has_stream && !has_col)) return fail_closed;
    uint64_t width = 0ULL;
    bool is_float = false;
    if (!DecodeMetalTzdbFixedSchema(logical_type, type_width, width, is_float)) return fail_closed;

    uint64_t total_rows = 0ULL, max_chunk_bytes = 0ULL, all_src_bytes = 0ULL;
    bool any_null = false;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const TzdbFixedDecodeChunkDesc &c = chunks[i];
        if (!IsValidTzdbValidityModeMetal(c.validity_mode)) return fail_closed;
        if (c.validity_mode != TZDB_VAL_ALL_VALID) any_null = true;
        total_rows = SatAddU64(total_rows, static_cast<uint64_t>(c.row_count));
        if (c.row_count > 0u && c.validity_mode != TZDB_VAL_ALL_NULL) {
            if (static_cast<uint64_t>(c.elem_bytes) != width ||
                !IsValidTzdbOuterCodecMetal(c.outer_codec) ||
                c.inner_codec > static_cast<uint8_t>(TZDB_INNER_DICT_BYTE_SPLIT) ||
                c.uncompressed_bytes == 0u ||
                (c.outer_codec == static_cast<uint8_t>(TENZZA_CODEC_NONE) &&
                 c.compressed_bytes != c.uncompressed_bytes) ||
                (c.inner_codec == TZDB_INNER_RAW_FIXED &&
                 static_cast<uint64_t>(c.uncompressed_bytes) <
                     SatMulU64(static_cast<uint64_t>(c.row_count), width))) {
                return fail_closed;
            }
        }
        const uint64_t raw_cb = MetalChunkWaveRawBytesU64(
            c.validity_mode, c.outer_codec, c.compressed_bytes, c.uncompressed_bytes);
        if (raw_cb > max_chunk_bytes) max_chunk_bytes = raw_cb;
        if (c.validity_mode != TZDB_VAL_ALL_NULL) {
            all_src_bytes = SatAddU64(all_src_bytes, static_cast<uint64_t>(c.compressed_bytes));
        }
    }
    if (total_rows == 0ULL && expected_total_rows == 0ULL) return 0ULL;
    if (total_rows != expected_total_rows ||
        total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return fail_closed;
    }

    const uint64_t flat_bytes = SatMulU64(total_rows, width);
    const uint64_t valid_bytes =
        any_null ? SatMulU64((SatAddU64(total_rows, 63ULL)) >> 6u, 8ULL) : 0ULL;
    if (flat_bytes == fail_closed || valid_bytes == fail_closed) return fail_closed;

    // Metal decodes every chunk (including constants/RLE/all-null) into a flat QUERY buffer first;
    // installGpuFixedColumn allocates either dPacked (+ dBounds) or a second flat STORE copy
    // (dStoreFlat, always taken for floats and incompressible columns) BEFORE freeing dFlat.
    const uint64_t d_flat_peak = SatMetalQueryAllocU64(std::max<uint64_t>(16ULL, flat_bytes));
    const uint64_t d_bits_peak = (valid_bytes > 0ULL) ? SatMetalStoreAllocU64(valid_bytes) : 0ULL;
    const uint64_t d_store_final_peak =
        (flat_bytes > 0ULL) ? SatMetalStoreAllocU64(flat_bytes) : 0ULL;
    const uint64_t d_bounds_peak = (!is_float) ? SatMetalQueryAllocU64(256ULL * 24ULL) : 0ULL;

    auto eval_fixed_range = [&](uint32_t beg, uint32_t end) -> uint64_t {
        uint64_t inner_total = 16ULL, outer_blocks = 0ULL, lz4_mid = 0ULL;
        uint64_t tiles = 0ULL, delta_jobs = 0ULL, rle_runs = 0ULL;
        bool has_lz4_rans = false;
        for (uint32_t k = beg; k < end; ++k) {
            const TzdbFixedDecodeChunkDesc &c = chunks[k];
            const uint64_t u = (c.validity_mode == TZDB_VAL_ALL_NULL)
                                   ? 0ULL : static_cast<uint64_t>(c.uncompressed_bytes);
            inner_total = SatAddU64(SatAlignPow2U64(inner_total, 16ULL), u);
            if (u > 0ULL && c.outer_codec != static_cast<uint8_t>(TENZZA_CODEC_NONE)) {
                const uint64_t blks = MetalChunkMicroBlocksU64(u);
                outer_blocks = SatAddU64(outer_blocks, blks);
                if (c.outer_codec == static_cast<uint8_t>(TENZZA_CODEC_LZ4_RANS)) {
                    has_lz4_rans = true;
                    lz4_mid = SatAddU64(lz4_mid, MetalLz4MidUpperU64(u, blks));
                }
            }
            if (c.row_count > 0u) {
                if (c.validity_mode != TZDB_VAL_ALL_NULL &&
                    (c.inner_codec == TZDB_INNER_DELTA_FOR_BP ||
                     c.inner_codec == TZDB_INNER_BYTE_SPLIT)) {
                    ++delta_jobs;
                }
                tiles = SatAddU64(
                    tiles, SatAddU64(static_cast<uint64_t>(c.row_count), 1023ULL) / 1024ULL);
                if (c.validity_mode != TZDB_VAL_ALL_NULL && c.inner_codec == TZDB_INNER_RLE) {
                    const uint64_t max_r = std::min<uint64_t>(
                        static_cast<uint64_t>(c.row_count), u / (width + 4ULL));
                    rle_runs = SatAddU64(rle_runs, std::max<uint64_t>(1ULL, max_r));
                }
            }
        }
        const uint64_t d_inner = SatMetalQueryAllocU64(std::max<uint64_t>(16ULL, inner_total));
        const uint64_t outer_s = BoundMetalOuterDecodeScratchU64(outer_blocks, has_lz4_rans, lz4_mid);
        const uint64_t d_jobs = SatMetalQueryAllocU64(SatMulU64(static_cast<uint64_t>(end - beg), 72ULL));
        const uint64_t d_tiles = (tiles > 0ULL) ? SatMetalQueryAllocU64(SatMulU64(tiles, 16ULL)) : 0ULL;
        const uint64_t d_delta = (delta_jobs > 0ULL) ? SatMetalQueryAllocU64(SatMulU64(delta_jobs, 4ULL)) : 0ULL;
        const uint64_t d_rle = (rle_runs > 0ULL) ? SatMetalQueryAllocU64(SatMulU64(rle_runs, 4ULL)) : 0ULL;
        const uint64_t inner_s = SatAddU64(SatAddU64(d_jobs, d_tiles), SatAddU64(d_delta, d_rle));
        return SatAddU64(d_inner, std::max<uint64_t>(outer_s, inner_s));
    };

    uint64_t peak = 0ULL;
    const uint64_t install_extra = SatAddU64(d_store_final_peak, d_bounds_peak);
    if (has_stream) {
        const uint64_t wave_cap = MetalComputeWaveCapU64(max_chunk_bytes);
        if (wave_cap == fail_closed) return fail_closed;
        const uint64_t target_wave =
            (wave_cap >= (8ULL << 20)) ? (wave_cap - (4ULL << 20)) : wave_cap;
        const uint64_t max_ws =
            ComputeMetalMaxWaveScratchU64(chunks, num_chunks, target_wave, eval_fixed_range);
        // waveBuf stays live through installGpuFixedColumn in uploadTzdbFixedStream.
        const uint64_t base_live =
            SatAddU64(SatMetalQueryAllocU64(wave_cap), SatAddU64(d_flat_peak, d_bits_peak));
        peak = std::max<uint64_t>(peak, SatAddU64(base_live, std::max<uint64_t>(max_ws, install_extra)));
    }
    if (has_col) {
        const uint64_t base_live = SatAddU64(d_flat_peak, d_bits_peak);
        const uint64_t src_copy = (all_src_bytes > 0ULL) ? SatMetalQueryAllocU64(all_src_bytes) : 0ULL;
        const uint64_t decode_extra = SatAddU64(src_copy, eval_fixed_range(0u, num_chunks));
        peak = std::max<uint64_t>(peak, SatAddU64(base_live, std::max<uint64_t>(decode_extra, install_extra)));
    }
    return peak;
}

// Conservative peak GPU footprint for Apple Metal TZDB VARCHAR uploaders
// (metal_varchar_native.mm::uploadTzdbVarcharStream/Col + installDecodedTzdbVarchar +
// metal_tzdb_codec.mm::tenzza_tzdb_decode_varchar_batch).
uint64_t BoundTzdbVarcharColMetalPeakGpuBytesUpper(const TzdbVarcharDecodeChunkDesc *chunks,
                                                   uint32_t num_chunks, uint8_t logical_type,
                                                   uint64_t expected_total_rows,
                                                   bool has_stream, bool has_col) {
    const uint64_t fail_closed = std::numeric_limits<uint64_t>::max();
    if (!chunks || num_chunks == 0u || logical_type != TZDB_TYPE_VARCHAR ||
        (!has_stream && !has_col)) {
        return fail_closed;
    }

    uint64_t total_rows = 0ULL, max_chunk_bytes = 0ULL, all_src_bytes = 0ULL;
    uint64_t est_entries_stream = 0ULL, est_bytes_stream = 0ULL;
    uint64_t est_entries_col = 0ULL, est_bytes_col = 0ULL;
    uint64_t ld_packed_stream = 16ULL, ld_packed_col = 16ULL;

    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const TzdbVarcharDecodeChunkDesc &c = chunks[i];
        if (!IsValidTzdbValidityModeMetal(c.validity_mode)) return fail_closed;
        total_rows = SatAddU64(total_rows, static_cast<uint64_t>(c.row_count));
        if (c.row_count > 0u && c.validity_mode != TZDB_VAL_ALL_NULL) {
            const bool codec_ok =
                (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT ||
                 c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
                 c.inner_codec == TZDB_INNER_VARCHAR_RAW ||
                 c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM);
            const uint64_t raw_min_u = SatAddU64(
                SatMulU64(SatAddU64(static_cast<uint64_t>(c.row_count), 1ULL), 4ULL),
                static_cast<uint64_t>(c.total_dict_bytes));
            if (!codec_ok || !IsValidTzdbOuterCodecMetal(c.outer_codec) ||
                c.uncompressed_bytes == 0u ||
                (c.outer_codec == static_cast<uint8_t>(TENZZA_CODEC_NONE) &&
                 c.compressed_bytes != c.uncompressed_bytes) ||
                (c.inner_codec == TZDB_INNER_VARCHAR_RAW &&
                 static_cast<uint64_t>(c.uncompressed_bytes) < raw_min_u)) {
                return fail_closed;
            }
        }
        const uint64_t raw_cb = MetalChunkWaveRawBytesU64(
            c.validity_mode, c.outer_codec, c.compressed_bytes, c.uncompressed_bytes);
        if (raw_cb > max_chunk_bytes) max_chunk_bytes = raw_cb;
        if (c.validity_mode != TZDB_VAL_ALL_NULL) {
            all_src_bytes = SatAddU64(all_src_bytes, static_cast<uint64_t>(c.compressed_bytes));
        }

        // Exact staging capacity rules of metal_varchar_native.mm::uploadTzdbVarcharStream & Col.
        const uint64_t rows_plus2 = SatAddU64(static_cast<uint64_t>(c.row_count), 2ULL);
        const uint64_t uncomp_plus64 = SatAddU64(static_cast<uint64_t>(c.uncompressed_bytes), 64ULL);
        const uint64_t ce_s = (c.dict_entries > 0u) ? static_cast<uint64_t>(c.dict_entries) : rows_plus2;
        const uint64_t cby_s =
            (c.total_dict_bytes > 0u) ? static_cast<uint64_t>(c.total_dict_bytes) : uncomp_plus64;
        const uint64_t ce_c = std::max<uint64_t>(static_cast<uint64_t>(c.dict_entries), rows_plus2);
        const uint64_t cby_c =
            std::max<uint64_t>(static_cast<uint64_t>(c.total_dict_bytes), uncomp_plus64);
        est_entries_stream = SatAddU64(est_entries_stream, ce_s);
        est_bytes_stream = SatAddU64(est_bytes_stream, cby_s);
        est_entries_col = SatAddU64(est_entries_col, ce_c);
        est_bytes_col = SatAddU64(est_bytes_col, cby_c);

        if (c.row_count > 0u && c.validity_mode != TZDB_VAL_ALL_NULL) {
            const uint64_t n_blks = SatAddU64(static_cast<uint64_t>(c.row_count), 31ULL) >> 5u;
            const uint32_t bw_s = MetalBitsForCardinalityU64(std::max<uint64_t>(ce_s, 2ULL));
            const uint32_t bw_c = MetalBitsForCardinalityU64(std::max<uint64_t>(ce_c, 2ULL));
            if (bw_s > 0u) {
                const uint64_t nb = SatMulU64(SatMulU64(n_blks, static_cast<uint64_t>(bw_s)), 4ULL);
                ld_packed_stream = SatAddU64(ld_packed_stream, SatAlignPow2U64(nb, 16ULL));
            }
            if (bw_c > 0u) {
                const uint64_t nb = SatMulU64(SatMulU64(n_blks, static_cast<uint64_t>(bw_c)), 4ULL);
                ld_packed_col = SatAddU64(ld_packed_col, SatAlignPow2U64(nb, 16ULL));
            }
        }
    }
    if (total_rows == 0ULL && expected_total_rows == 0ULL) return 0ULL;
    if (total_rows != expected_total_rows ||
        total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return fail_closed;
    }

    // Metal always stages >= 4B/row 32-bit codes (dCodes) live across decode and install.
    const uint64_t d_codes_peak =
        SatMetalQueryAllocU64(std::max<uint64_t>(16ULL, SatMulU64(total_rows, 4ULL)));
    const uint64_t valid_bytes = SatMulU64((SatAddU64(total_rows, 63ULL)) >> 6u, 8ULL);
    const uint64_t d_valid_store_peak =
        (valid_bytes > 0ULL) ? SatMetalStoreAllocU64(std::max<uint64_t>(16ULL, valid_bytes)) : 0ULL;

    auto eval_install = [&](uint64_t est_entries, uint64_t est_bytes, uint64_t ld_packed) -> uint64_t {
        // Branch A: fitGlobal -> DictPacked or NativeFsst (both allocate 4B/row remappedCodes).
        const uint64_t g_card = std::min<uint64_t>(65536ULL, SatAddU64(est_entries, 1ULL));
        const uint64_t g_bytes = std::min<uint64_t>(est_bytes, 0x7FFFFFFFULL);
        const uint32_t code_bw = MetalBitsForCardinalityU64(g_card);
        const uint64_t packed_b = SatMulU64(
            SatMulU64(SatAddU64(total_rows, 31ULL) >> 5u, static_cast<uint64_t>(code_bw)), 4ULL);
        const uint64_t dict_store = SatAddU64(
            SatAddU64(SatMetalStoreAllocU64(std::max<uint64_t>(16ULL, g_bytes)),
                      SatMetalStoreAllocU64(std::max<uint64_t>(16ULL, SatMulU64(SatAddU64(g_card, 1ULL), 4ULL)))),
            SatAddU64(SatMetalStoreAllocU64(std::max<uint64_t>(16ULL, SatMulU64(g_card, 4ULL))),
                      SatAddU64(d_valid_store_peak, (packed_b > 0ULL) ? SatMetalStoreAllocU64(packed_b) : 0ULL)));
        // +128 KiB covers extra small STORE buffer page/reuse alignment if FSST wins.
        const uint64_t branch_a = SatAddU64(d_codes_peak, SatAddU64(dict_store, 131072ULL));

        // Branch B: high-cardinality NativeLocalDict (per-RG bitpacked codes + concatenated dict).
        const uint64_t branch_b = SatAddU64(
            SatAddU64(SatMetalStoreAllocU64(ld_packed),
                      SatMetalStoreAllocU64(std::max<uint64_t>(16ULL, est_bytes))),
            SatAddU64(
                SatAddU64(SatMetalStoreAllocU64(std::max<uint64_t>(16ULL, SatMulU64(SatAddU64(est_entries, 1ULL), 4ULL))),
                          SatMetalStoreAllocU64(std::max<uint64_t>(16ULL, SatMulU64(est_entries, 4ULL)))),
                SatAddU64(SatMetalStoreAllocU64(std::max<uint64_t>(16ULL, SatMulU64(static_cast<uint64_t>(num_chunks), 64ULL))),
                          SatMetalStoreAllocU64(16ULL))));
        return std::max<uint64_t>(branch_a, branch_b);
    };

    auto eval_varchar_range = [&](uint32_t beg, uint32_t end, bool use_col_est) -> uint64_t {
        uint64_t inner_total = 16ULL, outer_blocks = 0ULL, lz4_mid = 0ULL, fc_groups = 0ULL;
        bool has_lz4_rans = false;
        for (uint32_t k = beg; k < end; ++k) {
            const TzdbVarcharDecodeChunkDesc &c = chunks[k];
            const uint64_t u = (c.validity_mode == TZDB_VAL_ALL_NULL)
                                   ? 0ULL : static_cast<uint64_t>(c.uncompressed_bytes);
            inner_total = SatAddU64(SatAlignPow2U64(inner_total, 16ULL), u);
            if (u > 0ULL && c.outer_codec != static_cast<uint8_t>(TENZZA_CODEC_NONE)) {
                const uint64_t blks = MetalChunkMicroBlocksU64(u);
                outer_blocks = SatAddU64(outer_blocks, blks);
                if (c.outer_codec == static_cast<uint8_t>(TENZZA_CODEC_LZ4_RANS)) {
                    has_lz4_rans = true;
                    lz4_mid = SatAddU64(lz4_mid, MetalLz4MidUpperU64(u, blks));
                }
            }
            if (c.row_count > 0u && c.validity_mode != TZDB_VAL_ALL_NULL &&
                (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
                 c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM)) {
                const uint64_t rows_plus2 = SatAddU64(static_cast<uint64_t>(c.row_count), 2ULL);
                const uint64_t ce = use_col_est
                                        ? std::max<uint64_t>(static_cast<uint64_t>(c.dict_entries), rows_plus2)
                                        : ((c.dict_entries > 0u) ? static_cast<uint64_t>(c.dict_entries) : rows_plus2);
                fc_groups = SatAddU64(fc_groups, SatAddU64(ce, 15ULL) / 16ULL);
            }
        }
        const uint64_t d_inner = SatMetalQueryAllocU64(std::max<uint64_t>(16ULL, inner_total));
        const uint64_t outer_s = BoundMetalOuterDecodeScratchU64(outer_blocks, has_lz4_rans, lz4_mid);
        const uint64_t d_fc = (fc_groups > 0ULL) ? SatMetalQueryAllocU64(SatMulU64(fc_groups, 64ULL)) : 0ULL;
        return SatAddU64(d_inner, std::max<uint64_t>(outer_s, d_fc));
    };

    uint64_t peak = 0ULL;
    if (has_stream) {
        const uint64_t wave_cap = MetalComputeWaveCapU64(max_chunk_bytes);
        if (wave_cap == fail_closed) return fail_closed;
        const uint64_t staging = SatAddU64(
            SatAddU64(SatMetalQueryAllocU64(wave_cap),
                      SatMetalQueryAllocU64(std::max<uint64_t>(16ULL, est_bytes_stream))),
            SatAddU64(SatMetalQueryAllocU64(std::max<uint64_t>(16ULL, SatMulU64(est_entries_stream, 4ULL))),
                      d_codes_peak));
        const uint64_t target_wave =
            (wave_cap >= (8ULL << 20)) ? (wave_cap - (4ULL << 20)) : wave_cap;
        const uint64_t max_ws = ComputeMetalMaxWaveScratchU64(
            chunks, num_chunks, target_wave,
            [&](uint32_t beg, uint32_t end) { return eval_varchar_range(beg, end, false); });
        const uint64_t install_extra = eval_install(est_entries_stream, est_bytes_stream, ld_packed_stream);
        peak = std::max<uint64_t>(peak, SatAddU64(staging, std::max<uint64_t>(max_ws, install_extra)));
    }
    if (has_col) {
        const uint64_t staging = SatAddU64(
            SatMetalQueryAllocU64(std::max<uint64_t>(16ULL, est_bytes_col)),
            SatAddU64(SatMetalQueryAllocU64(std::max<uint64_t>(16ULL, SatMulU64(est_entries_col, 4ULL))),
                      d_codes_peak));
        const uint64_t src_copy = (all_src_bytes > 0ULL) ? SatMetalQueryAllocU64(all_src_bytes) : 0ULL;
        const uint64_t decode_extra = SatAddU64(src_copy, eval_varchar_range(0u, num_chunks, true));
        const uint64_t install_extra = eval_install(est_entries_col, est_bytes_col, ld_packed_col);
        peak = std::max<uint64_t>(peak, SatAddU64(staging, std::max<uint64_t>(decode_extra, install_extra)));
    }
    return peak;
}
#endif // __APPLE__

// Mirrors engine/runtime/workspace_policy.hpp::ComputeDynamicPoolLimits cold_upload_headroom.
uint64_t ComputeColdUploadHeadroomBytesStorage(uint64_t phys_total_vram) {
    if (phys_total_vram == 0ULL) return 512ULL << 20;
    const uint64_t r_raw = phys_total_vram / 48ULL;
    const uint64_t r_clamped =
        std::max<uint64_t>(128ULL << 20, std::min<uint64_t>(512ULL << 20, r_raw));
    const uint64_t reserve = std::min<uint64_t>(phys_total_vram / 4ULL, r_clamped);
    const uint64_t doubled = SatMulU64(reserve, 2ULL);
    const uint64_t base = std::max<uint64_t>(doubled, phys_total_vram / 12ULL);
    return std::min<uint64_t>(2048ULL << 20, base);
}

uint64_t ParsePositiveEnvU64Storage(const char *name) {
    if (const char *raw = std::getenv(name)) {
        if (raw[0] != '\0' && raw[0] != '-') {
            char *ep = nullptr;
            const unsigned long long v = std::strtoull(raw, &ep, 10);
            if (ep != nullptr && ep != raw && *ep == '\0' && v > 0ULL) {
                return static_cast<uint64_t>(v);
            }
        }
    }
    return 0ULL;
}

uint64_t QueryEnvVramBudgetBytesStorage() {
    const uint64_t mb = ParsePositiveEnvU64Storage("TENZZA_VRAM_BUDGET_MB");
    if (mb == 0ULL) return 0ULL;
    if (mb > (std::numeric_limits<uint64_t>::max() >> 20u)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return mb << 20u;
}

bool QueryArbitratorStatsStorage(TenzzaMemoryArbitratorStats &st_out, int32_t device_id = 0) {
    std::memset(&st_out, 0, sizeof(st_out));
    if (!IsPrimitivesEngineLoadedNow()) return false;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.mem_arbitrator_stats) return false;
    return papi.mem_arbitrator_stats(device_id, &st_out) == TENZZA_PRIM_OK &&
           st_out.effective_budget_bytes > 0ULL;
}

uint64_t QueryGpuTotalVramBytesCached() {
    static std::mutex mu; static uint64_t cached = 0ULL;
    std::lock_guard<std::mutex> lk(mu);
    if (cached > 0ULL) return cached;
    TenzzaDeviceInfo di; std::memset(&di, 0, sizeof(di));
    if (NativeEngineBackend::QueryDeviceInfo(0, di) && di.total_vram_bytes > 0ULL) { cached = di.total_vram_bytes; return cached; }
    TenzzaMemGetInfoFn fn = ResolveGpuMemGetInfoFn();
    size_t fb = 0u, tb = 0u;
    if (fn && fn(&fb, &tb) == 0 && tb > 0u) cached = tb;
    return cached;
}

uint64_t QueryGpuFreeVramBytesLive() {
    TenzzaMemoryArbitratorStats st;
    if (QueryArbitratorStatsStorage(st, 0)) {
        const uint64_t live = SatAddU64(SatAddU64(st.store_live_bytes, st.query_live_bytes),
                                        st.scratch_live_bytes);
        return (st.effective_budget_bytes > live) ? (st.effective_budget_bytes - live) : 0ULL;
    }
    TenzzaMemGetInfoFn fn = ResolveGpuMemGetInfoFn();
    size_t fb = 0u, tb = 0u;
    return (fn && fn(&fb, &tb) == 0 && tb > 0u) ? static_cast<uint64_t>(fb) : 0ULL;
}

ColdStoreBudgetInput CollectColdStoreBudgetInputStorage(int32_t device_id,
                                                        bool allow_env_base_borrowing) {
    ColdStoreBudgetInput in;
    in.env_store_budget_present = (std::getenv("TENZZA_GPU_STORE_BUDGET_BYTES") != nullptr);
    in.env_store_budget_bytes = ParsePositiveEnvU64Storage("TENZZA_GPU_STORE_BUDGET_BYTES");
    in.env_vram_budget_bytes = QueryEnvVramBudgetBytesStorage();
    in.allow_env_base_borrowing = allow_env_base_borrowing;
    TenzzaMemoryArbitratorStats st;
    if (QueryArbitratorStatsStorage(st, device_id)) {
        PopulateColdStoreBudgetFromArbStats(st, in);
    } else {
        in.fallback_total_vram_bytes = QueryGpuTotalVramBytesCached();
        if (in.fallback_total_vram_bytes > 0ULL) {
            in.fallback_free_vram_bytes = QueryGpuFreeVramBytesLive();
        }
    }
    return in;
}

bool IsStoreColResidentStorage(const TenzzaColumnStoreAPI *store, uint64_t table_hash,
                               uint64_t total_rows, uint32_t cidx, bool is_varchar,
                               TenzzaColumnStorageKind *sk_out = nullptr) {
    if (!store || !store->has_col) return false;
    const TenzzaColKey key{table_hash, total_rows, cidx, 0u};
    TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
    if (!MapTzdbStoreLayoutToStorageKind(store->has_col(key), is_varchar, sk)) return false;
    if (sk_out != nullptr) *sk_out = sk;
    return true;
}

enum class ColdUploadPinStatus : uint8_t {
    Pinned = 0,
    NotResident = 1,
    Failed = 2,
};

// RAII pin guard for hot and intermediate columns during cold uploads.
// Verifies column residency both before and immediately after set_table_pinned (no silent invalid
// pins) and unpins ONLY entries whose pinned state transitioned from false to true (preserves user pins).
class ScopedColdUploadPinGuard {
public:
    explicit ScopedColdUploadPinGuard(const TenzzaColumnStoreAPI *store) : store_(store) {}
    ~ScopedColdUploadPinGuard() { ReleaseOwnedPins(); }
    ScopedColdUploadPinGuard(const ScopedColdUploadPinGuard &) = delete;
    ScopedColdUploadPinGuard &operator=(const ScopedColdUploadPinGuard &) = delete;

    ColdUploadPinStatus Pin(uint64_t table_hash, uint64_t total_rows, uint32_t col_idx,
                            bool is_varchar) {
        if (!store_ || !store_->has_col || !store_->set_table_pinned || !store_->pinned_bytes) {
            return ColdUploadPinStatus::Failed;
        }
        const std::pair<uint64_t, uint32_t> key(table_hash, col_idx);
        if (HasTracked(key)) {
            return IsStoreColResidentStorage(store_, table_hash, total_rows, col_idx, is_varchar)
                       ? ColdUploadPinStatus::Pinned
                       : ColdUploadPinStatus::NotResident;
        }
        if (!IsStoreColResidentStorage(store_, table_hash, total_rows, col_idx, is_varchar)) {
            return ColdUploadPinStatus::NotResident;
        }
        const uint64_t before = store_->pinned_bytes();
        uint64_t after = before;
        const int rc = store_->set_table_pinned(table_hash, &col_idx, 1u, 1, &after);
        if (rc != 0) {
            return ColdUploadPinStatus::Failed;
        }
        // Reverify residency immediately after set_table_pinned: SetTablePinned returns 0 with
        // unchanged pinned_bytes if the entry vanished before the store lock was acquired.
        if (!IsStoreColResidentStorage(store_, table_hash, total_rows, col_idx, is_varchar)) {
            return ColdUploadPinStatus::NotResident;
        }
        tracked_pins_.push_back(key);
        if (after > before) {
            owned_pins_.push_back(key);
        }
        return ColdUploadPinStatus::Pinned;
    }

    void ReleaseOwnedPins() {
        if (!store_ || !store_->set_table_pinned) {
            owned_pins_.clear();
            tracked_pins_.clear();
            return;
        }
        for (size_t i = owned_pins_.size(); i > 0u; --i) {
            const uint32_t cid = owned_pins_[i - 1u].second;
            (void)store_->set_table_pinned(owned_pins_[i - 1u].first, &cid, 1u, 0, nullptr);
        }
        owned_pins_.clear();
        tracked_pins_.clear();
    }

private:
    bool HasTracked(const std::pair<uint64_t, uint32_t> &key) const {
        for (size_t i = 0u; i < tracked_pins_.size(); ++i) {
            if (tracked_pins_[i] == key) return true;
        }
        return false;
    }

    const TenzzaColumnStoreAPI *store_;
    std::vector<std::pair<uint64_t, uint32_t>> tracked_pins_;
    std::vector<std::pair<uint64_t, uint32_t>> owned_pins_;
};

void PurgeStaleStoreRefs(const TenzzaColumnStoreAPI *store,
                         std::unordered_map<uint32_t, DeviceColumn> &refs_io) {
    for (auto it = refs_io.begin(); it != refs_io.end();) {
        const DeviceColumn &col = it->second;
        if (col.IsStoreRef() &&
            !IsStoreColResidentStorage(store, col.ref_table_hash, col.ref_table_rows,
                                       col.ref_col_idx, col.dtype == TENZZA_DTYPE_VARCHAR)) {
            it = refs_io.erase(it);
        } else {
            ++it;
        }
    }
}

struct PreexistingHotRef {
    uint32_t map_key;
    uint64_t table_hash;
    uint64_t total_rows;
    uint32_t col_idx;
    bool is_varchar;
};

struct TzdbUploadAdapterCtx {
    ClientContext *client;
    const TzdbTableHandle *tz;
    const TenzzaColumnStoreAPI *store;
    uint64_t table_hash;
};

bool TzdbColdColUploadAdapter(void *raw_ctx, const TzdbGpuColSpec &spec) {
#ifdef TENZZA_PACKED_VARCHAR_130
    auto *ctx = static_cast<TzdbUploadAdapterCtx *>(raw_ctx);
    if (!ctx || !ctx->client || !ctx->tz || !ctx->store) return false;
    CheckQueryCancelled(*ctx->client);
    return spec.is_varchar
               ? EnsureGpuTzdbVarcharNativeCompColumn(*ctx->tz, ctx->table_hash, spec.cidx, ctx->store)
               : EnsureGpuTzdbFixedCompColumn(*ctx->tz, ctx->table_hash, spec.cidx, ctx->store);
#else
    (void)raw_ctx; (void)spec; return false;
#endif
}

bool FetchColdTzdbColsByRowIdsStorage(ClientContext &client, int32_t device_id,
                                      const TzdbTableHandle &tz,
                                      const std::vector<TzdbGpuColSpec> &sel_specs,
                                      const std::vector<uint32_t> &h_rids, uint64_t out_rows,
                                      std::unordered_map<uint32_t, DeviceColumn> &gathered) {
    std::vector<uint32_t> cidxs(sel_specs.size());
    for (size_t i = 0u; i < sel_specs.size(); ++i) cidxs[i] = sel_specs[i].cidx;
    std::string ferr;
    if (out_rows <= static_cast<uint64_t>(STANDARD_VECTOR_SIZE)) {
        DataChunk fetched;
        if (!tz.FetchRowsByIds(h_rids, cidxs, fetched, ferr) || fetched.size() != static_cast<idx_t>(out_rows)) return false;
        for (size_t i = 0u; i < sel_specs.size(); ++i)
            gathered[sel_specs[i].cidx] = UploadVectorToDeviceColumn(fetched.data[i], out_rows, sel_specs[i].logical_type, device_id);
        return true;
    }
    std::vector<uint64_t> rids64(h_rids.begin(), h_rids.end());
    vector<LogicalType> stypes; vector<ColumnBinding> sbinds;
    for (size_t i = 0u; i < sel_specs.size(); ++i) {
        stypes.push_back(tz.duckdb_types()[sel_specs[i].cidx]); sbinds.push_back(ColumnBinding(0, i));
    }
    ColumnDataCollection coll(client, stypes);
    if (!tz.ReadRowsByRowIds(cidxs, stypes, rids64, coll, ferr) || static_cast<uint64_t>(coll.Count()) != out_rows) return false;
    DeviceTable tmp = UploadCollectionToTable(coll, sbinds, device_id);
    for (size_t i = 0u; i < sel_specs.size() && i < tmp.columns.size(); ++i) {
        tmp.columns[i].logical_type = sel_specs[i].logical_type; gathered[sel_specs[i].cidx] = std::move(tmp.columns[i]);
    }
    return true;
}

template <typename T>
bool EvalRangeTautology(T gmin, T gmax, ExpressionType et, T c) {
    switch (et) {
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return gmin >= c;
    case ExpressionType::COMPARE_GREATERTHAN: return gmin > c;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: return gmax <= c;
    case ExpressionType::COMPARE_LESSTHAN: return gmax < c;
    case ExpressionType::COMPARE_EQUAL: return gmin == c && gmax == c;
    case ExpressionType::COMPARE_NOTEQUAL: return gmax < c || gmin > c;
    default: return false;
    }
}

bool TryExtractScalar(const Value &v, bool is_u, uint64_t &u_out, int64_t &s_out) {
    const PhysicalType pt = v.type().InternalType();
    if (is_u) {
        if (pt == PhysicalType::BOOL) { u_out = v.GetValueUnsafe<bool>() ? 1ULL : 0ULL; return true; }
        if (pt == PhysicalType::UINT8) { u_out = v.GetValueUnsafe<uint8_t>(); return true; }
        if (pt == PhysicalType::UINT16) { u_out = v.GetValueUnsafe<uint16_t>(); return true; }
        if (pt == PhysicalType::UINT32) { u_out = v.GetValueUnsafe<uint32_t>(); return true; }
        if (pt == PhysicalType::UINT64) { u_out = v.GetValueUnsafe<uint64_t>(); return true; }
        return false;
    }
    if (pt == PhysicalType::INT8) { s_out = v.GetValueUnsafe<int8_t>(); return true; }
    if (pt == PhysicalType::INT16) { s_out = v.GetValueUnsafe<int16_t>(); return true; }
    if (pt == PhysicalType::INT32) { s_out = v.GetValueUnsafe<int32_t>(); return true; }
    if (pt == PhysicalType::INT64) { s_out = v.GetValueUnsafe<int64_t>(); return true; }
    return false;
}
uint64_t PackBindingKeyStorage(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) | static_cast<uint64_t>(b.column_index);
}
ExpressionType FlipComparisonTypeStorage(ExpressionType et) {
    switch (et) {
    case ExpressionType::COMPARE_LESSTHAN: return ExpressionType::COMPARE_GREATERTHAN;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    case ExpressionType::COMPARE_GREATERTHAN: return ExpressionType::COMPARE_LESSTHAN;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return ExpressionType::COMPARE_LESSTHANOREQUALTO;
    default: return et;
    }
}

void FlattenConjunctionAndStorage(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
            for (size_t i = 0u; i < conj.children.size(); ++i)
                if (conj.children[i]) FlattenConjunctionAndStorage(*conj.children[i], out);
            return;
        }
    }
    out.push_back(&expr);
}
bool WalkNonBinaryCollationStorage(const Expression &expr, std::string &found) {
    if (plan::HasNonBinaryVarcharCollationInType(expr.return_type, found)) return true;
    bool hit = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!hit && WalkNonBinaryCollationStorage(child, found)) hit = true;
    });
    return hit;
}
void CheckNonBinaryCollationStorage(const Expression &expr) {
    std::string col;
    if (WalkNonBinaryCollationStorage(expr, col)) throw NotImplementedException("NON_BINARY_COLLATION: " + col);
}
bool ExprContainsErrorFnStorage(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        CanonicalFuncName(expr.Cast<BoundFunctionExpression>()) == "error") return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprContainsErrorFnStorage(child)) found = true;
    });
    return found;
}

struct PreparedHotStoreRefs {
    std::vector<PreexistingHotRef> active_preexisting;
    std::vector<TzdbGpuColSpec> pinned_hot_specs;
    std::vector<TzdbGpuColSpec> miss_fixed;
    std::vector<TzdbGpuColSpec> miss_str;
    std::vector<TzdbGpuColSpec> miss_wide;
    bool all_hot;
    PreparedHotStoreRefs() : all_hot(false) {}
};

bool ValidateAndPinHotStoreRefs(int32_t device_id, const TenzzaColumnStoreAPI *store,
                                uint64_t table_hash, uint64_t total_rows,
                                const std::vector<TzdbGpuColSpec> &specs, bool split_wide,
                                bool can_upload, ScopedColdUploadPinGuard &pin_guard,
                                std::unordered_map<uint32_t, DeviceColumn> &refs_out,
                                PreparedHotStoreRefs &prep_out) {
    prep_out = PreparedHotStoreRefs();
    if (!store || !store->has_col) {
        PurgeStaleStoreRefs(store, refs_out);
        return false;
    }

    std::unordered_map<uint32_t, TzdbGpuColSpec> spec_by_cidx;
    for (size_t i = 0u; i < specs.size(); ++i) {
        if (!specs[i].is_row_id) spec_by_cidx.emplace(specs[i].cidx, specs[i]);
    }

    // 1. Validate pre-existing StoreRefs before any upload work (no stale refs survive).
    std::vector<PreexistingHotRef> preexisting_hot;
    bool uncovered_stale = false;
    for (auto it = refs_out.begin(); it != refs_out.end();) {
        const DeviceColumn &col = it->second;
        if (!col.IsStoreRef()) {
            ++it;
            continue;
        }
        const bool is_v = (col.dtype == TENZZA_DTYPE_VARCHAR);
        if (!IsStoreColResidentStorage(store, col.ref_table_hash, col.ref_table_rows,
                                       col.ref_col_idx, is_v)) {
            auto sit = spec_by_cidx.find(it->first);
            const bool reloadable = (col.ref_table_hash == table_hash &&
                                     col.ref_table_rows == total_rows &&
                                     sit != spec_by_cidx.end() &&
                                     (!split_wide || sit->second.dtype != TENZZA_DTYPE_I128));
            it = refs_out.erase(it);
            if (!reloadable) uncovered_stale = true;
            continue;
        }
        preexisting_hot.push_back(
            PreexistingHotRef{it->first, col.ref_table_hash, col.ref_table_rows, col.ref_col_idx, is_v});
        ++it;
    }
    if (uncovered_stale) return false;

    // 2. Classify requested specs into hot vs cold without mutating refs_out yet.
    std::vector<std::pair<TzdbGpuColSpec, TenzzaColumnStorageKind>> hot_specs;
    std::unordered_set<uint32_t> checked;
    for (size_t i = 0u; i < specs.size(); ++i) {
        const TzdbGpuColSpec &sp = specs[i];
        if (sp.is_row_id || refs_out.count(sp.cidx) || !checked.insert(sp.cidx).second) continue;
        if (split_wide && sp.dtype == TENZZA_DTYPE_I128) {
            prep_out.miss_wide.push_back(sp);
            continue;
        }
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (IsStoreColResidentStorage(store, table_hash, total_rows, sp.cidx, sp.is_varchar, &sk)) {
            hot_specs.push_back(std::make_pair(sp, sk));
        } else {
            (sp.is_varchar ? prep_out.miss_str : prep_out.miss_fixed).push_back(sp);
        }
    }

    // Fast path: all requested columns already resident; zero cold uploads or pin traffic.
    if (prep_out.miss_fixed.empty() && prep_out.miss_str.empty() && prep_out.miss_wide.empty()) {
        for (size_t i = 0u; i < hot_specs.size(); ++i) {
            const TzdbGpuColSpec &sp = hot_specs[i].first;
            refs_out[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, hot_specs[i].second,
                                                   table_hash, total_rows, sp.cidx, true, device_id);
        }
        prep_out.all_hot = true;
        return true;
    }
    if (!can_upload) {
        PurgeStaleStoreRefs(store, refs_out);
        return false;
    }

    // 3. Pin ALL required hot columns (pre-existing refs_out + hot specs) before cold uploads.
    prep_out.active_preexisting.reserve(preexisting_hot.size());
    for (size_t i = 0u; i < preexisting_hot.size(); ++i) {
        const PreexistingHotRef &pr = preexisting_hot[i];
        const ColdUploadPinStatus pst =
            pin_guard.Pin(pr.table_hash, pr.total_rows, pr.col_idx, pr.is_varchar);
        if (pst == ColdUploadPinStatus::Pinned) {
            prep_out.active_preexisting.push_back(pr);
            continue;
        }
        if (pst == ColdUploadPinStatus::NotResident) {
            refs_out.erase(pr.map_key);
            auto sit = spec_by_cidx.find(pr.map_key);
            if (pr.table_hash == table_hash && pr.total_rows == total_rows &&
                sit != spec_by_cidx.end() &&
                (!split_wide || sit->second.dtype != TENZZA_DTYPE_I128)) {
                (sit->second.is_varchar ? prep_out.miss_str : prep_out.miss_fixed)
                    .push_back(sit->second);
                continue;
            }
        }
        PurgeStaleStoreRefs(store, refs_out);
        return false;
    }

    prep_out.pinned_hot_specs.reserve(hot_specs.size());
    for (size_t i = 0u; i < hot_specs.size(); ++i) {
        const TzdbGpuColSpec &sp = hot_specs[i].first;
        const ColdUploadPinStatus pst =
            pin_guard.Pin(table_hash, total_rows, sp.cidx, sp.is_varchar);
        if (pst == ColdUploadPinStatus::Pinned) {
            prep_out.pinned_hot_specs.push_back(sp);
        } else if (pst == ColdUploadPinStatus::NotResident) {
            // Evicted before pin took effect: reload cleanly as a cold miss.
            (sp.is_varchar ? prep_out.miss_str : prep_out.miss_fixed).push_back(sp);
        } else {
            PurgeStaleStoreRefs(store, refs_out);
            return false;
        }
    }
    return true;
}

bool ReverifyAndCommitStoreRefs(int32_t device_id, const TenzzaColumnStoreAPI *store,
                                uint64_t table_hash, uint64_t total_rows,
                                const std::vector<PreexistingHotRef> &active_preexisting,
                                const std::vector<TzdbGpuColSpec> *const *spec_batches,
                                size_t num_batches,
                                std::unordered_map<uint32_t, DeviceColumn> &refs_out) {
    // Reverify ALL required hot and cold coverage immediately after cold loads (while pinned).
    for (size_t i = 0u; i < active_preexisting.size(); ++i) {
        const PreexistingHotRef &pr = active_preexisting[i];
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (!IsStoreColResidentStorage(store, pr.table_hash, pr.total_rows, pr.col_idx,
                                       pr.is_varchar, &sk)) {
            PurgeStaleStoreRefs(store, refs_out);
            return false;
        }
        auto rit = refs_out.find(pr.map_key);
        if (rit != refs_out.end()) rit->second.storage_kind = sk;
    }

    std::unordered_map<uint32_t, DeviceColumn> staged_refs;
    for (size_t b = 0u; b < num_batches; ++b) {
        if (!spec_batches[b]) continue;
        for (size_t i = 0u; i < spec_batches[b]->size(); ++i) {
            const TzdbGpuColSpec &sp = (*spec_batches[b])[i];
            TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
            if (!IsStoreColResidentStorage(store, table_hash, total_rows, sp.cidx,
                                           sp.is_varchar, &sk)) {
                PurgeStaleStoreRefs(store, refs_out);
                return false;
            }
            staged_refs[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, table_hash,
                                                      total_rows, sp.cidx, true, device_id);
        }
    }
    for (auto it = staged_refs.begin(); it != staged_refs.end(); ++it) {
        refs_out[it->first] = std::move(it->second);
    }
    return true;
}

} // namespace

bool MapTzdbStoreLayoutToStorageKind(int32_t layout, bool is_varchar,
                                     TenzzaColumnStorageKind &out_kind) {
    if (is_varchar) {
        if (layout == TENZZA_COL_VARCHAR_NATIVE_COMP) { out_kind = TENZZA_STORAGE_VARCHAR_NATIVE_REF; return true; }
        if (layout == TENZZA_COL_VARCHAR_DICT) { out_kind = TENZZA_STORAGE_VARCHAR_DICT_REF; return true; }
        return false;
    }
    if (layout == TENZZA_COL_FIXED || layout == TENZZA_COL_FIXED_COMP) {
        out_kind = TENZZA_STORAGE_FIXED_COMP_REF; return true;
    }
    return false;
}

bool EnsureStoreBaseColumnRefsWithUploader(int32_t device_id, const TenzzaColumnStoreAPI *store,
                                           uint64_t table_hash, uint64_t total_rows,
                                           const std::vector<TzdbGpuColSpec> &specs,
                                           ColdColUploadFn upload_fn, void *upload_ctx,
                                           std::unordered_map<uint32_t, DeviceColumn> &refs_out) {
    ScopedColdUploadPinGuard pin_guard(store);
    PreparedHotStoreRefs prep;
    if (!ValidateAndPinHotStoreRefs(device_id, store, table_hash, total_rows, specs, false,
                                    upload_fn != nullptr, pin_guard, refs_out, prep)) {
        return false;
    }
    if (prep.all_hot) return true;

    // Upload cold columns (fixed then varchar), pinning each newly loaded col before the next.
    std::vector<TzdbGpuColSpec> cold_all;
    cold_all.reserve(prep.miss_fixed.size() + prep.miss_str.size());
    for (size_t i = 0u; i < prep.miss_fixed.size(); ++i) cold_all.push_back(prep.miss_fixed[i]);
    for (size_t i = 0u; i < prep.miss_str.size(); ++i) cold_all.push_back(prep.miss_str[i]);

    for (size_t i = 0u; i < cold_all.size(); ++i) {
        if (!upload_fn(upload_ctx, cold_all[i])) {
            PurgeStaleStoreRefs(store, refs_out);
            return false;
        }
        if (i + 1u < cold_all.size()) {
            const ColdUploadPinStatus pst =
                pin_guard.Pin(table_hash, total_rows, cold_all[i].cidx, cold_all[i].is_varchar);
            if (pst != ColdUploadPinStatus::Pinned) {
                PurgeStaleStoreRefs(store, refs_out);
                return false;
            }
        }
    }

    const std::vector<TzdbGpuColSpec> *batches[2] = {&prep.pinned_hot_specs, &cold_all};
    return ReverifyAndCommitStoreRefs(device_id, store, table_hash, total_rows,
                                      prep.active_preexisting, batches, 2u, refs_out);
}

bool EnsureStoreBaseColumnRefsStorage(ClientContext &client, int32_t device_id,
                                      const TzdbTableHandle *tz_or_null,
                                      DuckTableEntry *dt_or_null, const TenzzaColumnStoreAPI *store,
                                      uint64_t table_hash, uint64_t total_rows,
                                      const std::vector<TzdbGpuColSpec> &specs,
                                      std::unordered_map<uint32_t, DeviceColumn> &refs_out) {
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!store || !store->has_col) {
        PurgeStaleStoreRefs(store, refs_out);
        return false;
    }
    if (tz_or_null) {
        TzdbUploadAdapterCtx ctx{&client, tz_or_null, store, table_hash};
        if (!EnsureStoreBaseColumnRefsWithUploader(device_id, store, table_hash, total_rows, specs,
                                                   TzdbColdColUploadAdapter, &ctx, refs_out)) {
            return false;
        }
        SetTzdbStorageStatsMeta(*tz_or_null);
        return true;
    }
    if (!dt_or_null) {
        PurgeStaleStoreRefs(store, refs_out);
        return false;
    }

    ScopedColdUploadPinGuard pin_guard(store);
    PreparedHotStoreRefs prep;
    if (!ValidateAndPinHotStoreRefs(device_id, store, table_hash, total_rows, specs, true, true,
                                    pin_guard, refs_out, prep)) {
        return false;
    }
    if (prep.all_hot) return true;

    if (!prep.miss_fixed.empty() || !prep.miss_str.empty()) {
        CheckQueryCancelled(client);
        std::vector<GpuFixedCompColSpec> fspecs;
        std::vector<StorageIndex> sspecs;
        for (size_t i = 0u; i < prep.miss_fixed.size(); ++i) {
            fspecs.emplace_back(prep.miss_fixed[i].storage_idx, prep.miss_fixed[i].logical_type);
        }
        for (size_t i = 0u; i < prep.miss_str.size(); ++i) {
            sspecs.push_back(prep.miss_str[i].storage_idx);
        }
        const bool loaded =
            sspecs.empty()
                ? EnsureGpuFixedCompColumns(client, *dt_or_null, table_hash, total_rows, fspecs, store, true)
                : fspecs.empty()
                      ? EnsureGpuVarcharNativeCompColumns(client, *dt_or_null, table_hash, total_rows, sspecs, store, true)
                      : EnsureGpuMixedCompColumns(client, *dt_or_null, table_hash, total_rows, fspecs, sspecs, store, true);
        if (!loaded) {
            PurgeStaleStoreRefs(store, refs_out);
            return false;
        }
        if (!prep.miss_wide.empty()) {
            const std::vector<TzdbGpuColSpec> *pin_sets[2] = {&prep.miss_fixed, &prep.miss_str};
            for (size_t b = 0u; b < 2u; ++b) {
                for (size_t i = 0u; i < pin_sets[b]->size(); ++i) {
                    const TzdbGpuColSpec &sp = (*pin_sets[b])[i];
                    if (pin_guard.Pin(table_hash, total_rows, sp.cidx, sp.is_varchar) !=
                        ColdUploadPinStatus::Pinned) {
                        PurgeStaleStoreRefs(store, refs_out);
                        return false;
                    }
                }
            }
        }
    }

    std::unordered_map<uint32_t, DeviceColumn> loaded_wide;
    for (size_t i = 0u; i < prep.miss_wide.size(); ++i) {
        DeviceColumn col;
        if (!TryLoadWideBaseColumn(client, *dt_or_null, table_hash, total_rows,
                                   prep.miss_wide[i].storage_idx, prep.miss_wide[i].logical_type,
                                   device_id, col)) {
            PurgeStaleStoreRefs(store, refs_out);
            return false;
        }
        loaded_wide.emplace(prep.miss_wide[i].cidx, std::move(col));
    }

    const std::vector<TzdbGpuColSpec> *batches[3] = {
        &prep.pinned_hot_specs, &prep.miss_fixed, &prep.miss_str};
    if (!ReverifyAndCommitStoreRefs(device_id, store, table_hash, total_rows,
                                    prep.active_preexisting, batches, 3u, refs_out)) {
        return false;
    }
    for (auto it = loaded_wide.begin(); it != loaded_wide.end(); ++it) {
        refs_out[it->first] = std::move(it->second);
    }
    return true;
#else
    (void)client; (void)device_id; (void)tz_or_null; (void)dt_or_null; (void)store;
    (void)table_hash; (void)total_rows; (void)specs; (void)refs_out;
    return false;
#endif
}

void PopulateColdStoreBudgetFromArbStats(const TenzzaMemoryArbitratorStats &st,
                                         ColdStoreBudgetInput &in_io) {
    in_io.has_arb_stats = true;
    in_io.arb_effective_budget_bytes = st.effective_budget_bytes;
    in_io.arb_total_vram_bytes = st.total_vram_bytes;
    in_io.arb_store_live_bytes = st.store_live_bytes;
    in_io.arb_query_live_bytes = st.query_live_bytes;
    in_io.arb_scratch_live_bytes = st.scratch_live_bytes;
    in_io.arb_budget_source = ColdStoreArbBudgetSource::Unknown;
    in_io.arb_env_base_borrow_permitted = false;

    const uint8_t meta = st._pad[0];
    if ((meta & kArbBudgetMetaKnownFlag) == 0u) {
        return;
    }
    if ((meta & kArbBudgetMetaApiOverrideFlag) != 0u) {
        in_io.arb_budget_source = ColdStoreArbBudgetSource::ApiExplicit;
        return;
    }
    if ((meta & kArbBudgetMetaEnvVramOnlyFlag) != 0u) {
        in_io.arb_budget_source = ColdStoreArbBudgetSource::EnvVramOnly;
        in_io.arb_env_base_borrow_permitted =
            ((meta & kArbBudgetMetaEnvBaseBorrowPermittedFlag) != 0u);
        return;
    }
    in_io.arb_budget_source = ColdStoreArbBudgetSource::AutoDefault;
}

ColdStoreBudgetBounds ResolveColdStoreBudgetBounds(const ColdStoreBudgetInput &in) {
    ColdStoreBudgetBounds out;
    const bool arb_ok = in.has_arb_stats && in.arb_effective_budget_bytes > 0ULL;
    // MemoryArbitrator::SetBudget enforces 75% store share (never 76%).
    const uint64_t arb_cap_75 = arb_ok ? ScalePctU64(in.arb_effective_budget_bytes, 75ULL) : 0ULL;

    if (in.env_store_budget_bytes > 0ULL) {
        // Explicit TENZZA_GPU_STORE_BUDGET_BYTES disables Store().BaseAdmissionLimit() borrowing;
        // if an API budget is also active, Store().Budget() honors the API 75% share, so cap by both.
        uint64_t cap = in.env_store_budget_bytes;
        if (arb_ok) {
            cap = std::min<uint64_t>(cap, arb_cap_75);
        } else if (in.env_vram_budget_bytes > 0ULL) {
            const uint64_t eff = (in.fallback_total_vram_bytes > 0ULL)
                                     ? std::min<uint64_t>(in.fallback_total_vram_bytes,
                                                          in.env_vram_budget_bytes)
                                     : in.env_vram_budget_bytes;
            cap = std::min<uint64_t>(cap, ScalePctU64(eff, 75ULL));
        }
        out.budget_known = (cap > 0ULL);
        out.borrowing_active = false;
        out.store_share_cap_bytes = cap;
        out.effective_admission_cap_bytes = cap;
        return out;
    }

    if (in.env_vram_budget_bytes > 0ULL) {
        if (arb_ok) {
            out.budget_known = true;
            out.store_share_cap_bytes = arb_cap_75;
            // Require explicit affirmative engine metadata proving live API explicit_budget_bytes_ == 0
            // and env-only base borrowing eligibility (never infer from numeric budget equality;
            // 0-initialized stats, old engines, and Metal conservatively disallow borrowing).
            const bool engine_permits_env_borrow =
                in.allow_env_base_borrowing &&
                !in.env_store_budget_present &&
                in.env_store_budget_bytes == 0ULL &&
                in.arb_budget_source == ColdStoreArbBudgetSource::EnvVramOnly &&
                in.arb_env_base_borrow_permitted;
            if (engine_permits_env_borrow) {
                const uint64_t phys = (in.arb_total_vram_bytes > 0ULL)
                                          ? in.arb_total_vram_bytes
                                          : in.fallback_total_vram_bytes;
                const uint64_t reserve = ComputeColdUploadHeadroomBytesStorage(phys);
                const uint64_t cap_base =
                    (phys > 0ULL) ? std::min<uint64_t>(in.arb_effective_budget_bytes, phys)
                                  : in.arb_effective_budget_bytes;
                const uint64_t borrow_cap = (cap_base > reserve) ? (cap_base - reserve) : 0ULL;
                out.borrowing_active = (borrow_cap > out.store_share_cap_bytes);
                out.borrow_reserve_bytes = reserve;
                out.effective_admission_cap_bytes =
                    std::max<uint64_t>(out.store_share_cap_bytes, borrow_cap);
            } else {
                out.borrowing_active = false;
                out.effective_admission_cap_bytes = out.store_share_cap_bytes;
            }
            return out;
        }
        // Without live arbitrator stats, disallow borrowing and use conservative 75% share.
        const uint64_t eff = (in.fallback_total_vram_bytes > 0ULL)
                                 ? std::min<uint64_t>(in.fallback_total_vram_bytes,
                                                      in.env_vram_budget_bytes)
                                 : in.env_vram_budget_bytes;
        const uint64_t cap = ScalePctU64(eff, 75ULL);
        out.budget_known = (cap > 0ULL);
        out.borrowing_active = false;
        out.store_share_cap_bytes = cap;
        out.effective_admission_cap_bytes = cap;
        return out;
    }

    // No env overrides: Store().BaseAdmissionLimit() is disabled (returns 0 without
    // TENZZA_VRAM_BUDGET_MB). Use exact 75% of arbitrator effective budget (no 77% guessing):
    // matches SetBudget() identically for any API cap and stays safely below auto-mode store cap.
    if (arb_ok) {
        out.budget_known = (arb_cap_75 > 0ULL);
        out.borrowing_active = false;
        out.store_share_cap_bytes = arb_cap_75;
        out.effective_admission_cap_bytes = arb_cap_75;
        return out;
    }
    if (in.fallback_total_vram_bytes > 0ULL) {
        const uint64_t auto_eff = ScalePctU64(in.fallback_total_vram_bytes, 78ULL);
        const uint64_t cap = ScalePctU64(auto_eff, 75ULL);
        out.budget_known = (cap > 0ULL);
        out.borrowing_active = false;
        out.store_share_cap_bytes = cap;
        out.effective_admission_cap_bytes = cap;
        return out;
    }
    return out;
}

bool EvaluateColdColVramTight(const ColdStoreBudgetInput &in, uint64_t running_resident_bytes,
                              uint64_t est_col_bytes, uint64_t explicit_budget_override) {
    if (est_col_bytes == std::numeric_limits<uint64_t>::max()) return true;
    const ColdStoreBudgetBounds bounds = ResolveColdStoreBudgetBounds(in);
    if (explicit_budget_override == 0ULL && !bounds.budget_known) return true;

    const uint64_t eff_store =
        in.has_arb_stats ? std::max<uint64_t>(in.arb_store_live_bytes, running_resident_bytes)
                         : running_resident_bytes;
    const uint64_t cap =
        (explicit_budget_override > 0ULL)
            ? (bounds.budget_known
                   ? std::min<uint64_t>(explicit_budget_override, bounds.effective_admission_cap_bytes)
                   : explicit_budget_override)
            : bounds.effective_admission_cap_bytes;
    if (est_col_bytes > cap || eff_store > cap - est_col_bytes) return true;

    if (in.has_arb_stats && in.arb_effective_budget_bytes > 0ULL) {
        const uint64_t live = SatAddU64(SatAddU64(eff_store, in.arb_query_live_bytes),
                                        in.arb_scratch_live_bytes);
        const uint64_t avail =
            (in.arb_effective_budget_bytes > live) ? (in.arb_effective_budget_bytes - live) : 0ULL;
        uint64_t res = std::min<uint64_t>(in.arb_effective_budget_bytes / 6ULL, (1024ULL << 20));
        if (bounds.borrowing_active &&
            (est_col_bytes > bounds.store_share_cap_bytes ||
             eff_store > bounds.store_share_cap_bytes - est_col_bytes)) {
            res = std::max<uint64_t>(res, bounds.borrow_reserve_bytes);
        }
        const uint64_t need = SatAddU64(est_col_bytes, res);
        return avail < need;
    }
    if (in.fallback_total_vram_bytes > 0ULL && in.fallback_free_vram_bytes > 0ULL) {
        const uint64_t res = std::min<uint64_t>(
            (in.fallback_total_vram_bytes < (40ULL << 30)) ? (1536ULL << 20) : (4096ULL << 20),
            in.fallback_total_vram_bytes / 3ULL);
        const uint64_t need = SatAddU64(est_col_bytes, res);
        return in.fallback_free_vram_bytes < need;
    }
    // Uncertain live VRAM headroom: fail closed conservatively.
    return true;
}

bool IsVramTightForColdColStorage(uint64_t running_resident_bytes, uint64_t est_col_bytes,
                                  uint64_t budget_bytes) {
    return EvaluateColdColVramTight(CollectColdStoreBudgetInputStorage(0, false),
                                    running_resident_bytes, est_col_bytes, budget_bytes);
}

bool IsVramTightForColdBaseLoadStorage(int32_t device_id, uint64_t running_resident_bytes,
                                       uint64_t est_col_bytes) {
    return EvaluateColdColVramTight(CollectColdStoreBudgetInputStorage(device_id, true),
                                    running_resident_bytes, est_col_bytes, 0ULL);
}

uint64_t EstimateCoordinatedStoreBudgetBytesStorage() {
    const ColdStoreBudgetBounds b =
        ResolveColdStoreBudgetBounds(CollectColdStoreBudgetInputStorage(0, false));
    // When VRAM budget is completely unqueryable, return conservative 256 MiB floor (never 8 GiB).
    return b.budget_known ? b.store_share_cap_bytes : (256ULL << 20);
}

uint64_t GetStoreResidentBytesSafeStorage(const TenzzaColumnStoreAPI *store) {
    if (!store) return 0ULL;
    if (store->get_storage_stats) {
        TenzzaStorageStats st; std::memset(&st, 0, sizeof(st));
        if (store->get_storage_stats(&st) == 0) return st.resident_bytes;
    }
    return store->resident_bytes ? store->resident_bytes() : 0ULL;
}
void SetTzdbStorageStatsMeta(const TzdbTableHandle &tz) {
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
}
void CollectTouchedTzdbRowGroups(const TzdbTableHandle &tz, const std::vector<uint32_t> &h_rids,
                                 std::vector<uint32_t> &touched_out) {
    touched_out.clear();
    const uint32_t total_rgs = tz.rg_count();
    if (total_rgs == 0u || h_rids.empty()) return;
    const std::vector<uint64_t> &starts = tz.rg_row_starts();
    const std::vector<uint32_t> &counts = tz.rg_row_counts();
    std::vector<uint8_t> seen(total_rgs, 0u);
    uint32_t cur = 0u;
    uint64_t lo = starts[0], hi = lo + counts[0];
    for (size_t i = 0u; i < h_rids.size(); ++i) {
        const uint64_t rid = h_rids[i];
        if (rid < lo || rid >= hi) {
            if (cur + 1u < total_rgs && rid >= starts[cur + 1u] && rid < starts[cur + 1u] + counts[cur + 1u]) ++cur;
            else {
                auto it = std::upper_bound(starts.begin(), starts.end(), rid);
                cur = (it == starts.begin()) ? 0u : static_cast<uint32_t>((it - starts.begin()) - 1);
            }
            lo = starts[cur]; hi = lo + counts[cur];
        }
        if (!seen[cur]) { seen[cur] = 1u; touched_out.push_back(cur); }
    }
}
uint64_t SumTouchedTzdbUncompBytes(const TzdbTableHandle &tz, uint32_t cidx,
                                   const std::vector<uint32_t> &touched) {
    uint64_t total = 0ULL;
    for (size_t k = 0u; k < touched.size(); ++k) {
        const TzdbChunkDesc &cd = tz.chunk(cidx, touched[k]);
        if (cd.validity_mode != TZDB_VAL_ALL_NULL && cd.inner_codec != TZDB_INNER_CONSTANT) total += cd.uncompressed_bytes;
    }
    return total;
}

uint64_t BoundTzdbFixedColGpuBytesUpper(const TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks,
                                        uint8_t type_width, bool is_signed, bool is_floating,
                                        bool stream_upload_available) {
    if (!chunks || num_chunks == 0u) return 0ULL;
    // Conservative upper bound over engine/storage/fixed_comp_tzdb_upload.hip & fixed_comp_upload.hip:
    // sizeof(FixedCompSegDesc) == 88 <= 96, Align256 on payload/valid/segs/rle_prefix, min 256B payload & segs.
    static const uint64_t kFixedCompSegDescUpperBytes = 96ULL;
    static const uint64_t kMinBufBytes = 256ULL;
    static const uint64_t kRleHdrBytes = static_cast<uint64_t>(sizeof(TzdbInnerRleHeader));

    const uint64_t src_w = (type_width > 0u) ? static_cast<uint64_t>(type_width) : 8ULL;
    const bool int_i64_safe = (!is_floating && (is_signed || src_w < 8ULL));

    uint64_t num_segs = 0ULL;
    bool any_bitmask_pre = false;
    bool all_pre_minmax = int_i64_safe;
    int64_t pre_min = std::numeric_limits<int64_t>::max();
    int64_t pre_max = std::numeric_limits<int64_t>::min();
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const TzdbFixedDecodeChunkDesc &c = chunks[i];
        if (c.row_count == 0u) continue;
        ++num_segs;
        if (c.validity_mode == TZDB_VAL_BITMASK) any_bitmask_pre = true;
        if (c.validity_mode != TZDB_VAL_ALL_NULL) {
            if (int_i64_safe && c.has_minmax != 0u && c.min_val <= c.max_val) {
                if (c.min_val < pre_min) pre_min = c.min_val;
                if (c.max_val > pre_max) pre_max = c.max_val;
            } else {
                all_pre_minmax = false;
            }
        }
    }
    if (num_segs == 0ULL) return 0ULL;

    uint64_t eff_w = src_w;
    const bool eff_signed = is_signed;
    if (stream_upload_available && int_i64_safe && all_pre_minmax &&
        pre_min <= pre_max && (is_signed || pre_min >= 0LL)) {
        uint64_t narrow_w = src_w;
        if (pre_min >= -128LL && pre_max <= 127LL) narrow_w = 1ULL;
        else if (pre_min >= -32768LL && pre_max <= 32767LL) narrow_w = 2ULL;
        else if (pre_min >= std::numeric_limits<int32_t>::min() &&
                 pre_max <= std::numeric_limits<int32_t>::max()) narrow_w = 4ULL;
        else narrow_w = 8ULL;
        if (narrow_w < src_w) {
            eff_w = narrow_w;
        }
    }

    uint64_t slot_row_off = 0ULL;
    uint64_t valid_cursor = 0ULL;
    uint64_t total_rle_reserved = 0ULL;
    uint64_t total_rle_max_prefix = 0ULL;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const TzdbFixedDecodeChunkDesc &c = chunks[i];
        if (c.row_count == 0u) continue;
        if (c.validity_mode == TZDB_VAL_ALL_NULL) continue;
        const bool has_bitmask = (c.validity_mode == TZDB_VAL_BITMASK);
        const uint64_t chunk_vbytes =
            has_bitmask ? SatMulU64((static_cast<uint64_t>(c.row_count) + 63ULL) >> 6u, 8ULL)
                        : 0ULL;
        const bool seg_mm_ok = (int_i64_safe && c.has_minmax != 0u && c.min_val <= c.max_val);
        if (c.validity_mode == TZDB_VAL_ALL_VALID &&
            (c.inner_codec == TZDB_INNER_CONSTANT ||
             (stream_upload_available && seg_mm_ok && c.min_val == c.max_val))) {
            continue;
        }
        if (has_bitmask) {
            valid_cursor = SatAddU64(valid_cursor, chunk_vbytes);
            if (stream_upload_available && seg_mm_ok && c.min_val == c.max_val) {
                continue;
            }
        }

        bool rle_guaranteed = false;
        uint64_t chunk_rle_bound = 0ULL;
        uint64_t chunk_max_runs = 0ULL;
        const uint64_t rle_avail =
            (static_cast<uint64_t>(c.uncompressed_bytes) > chunk_vbytes)
                ? (static_cast<uint64_t>(c.uncompressed_bytes) - chunk_vbytes)
                : 0ULL;
        if (stream_upload_available && c.inner_codec == TZDB_INNER_RLE && !is_floating &&
            (seg_mm_ok || (!eff_signed && eff_w == 8ULL)) &&
            (c.outer_codec == TENZZA_CODEC_NONE || c.outer_codec == TENZZA_CODEC_ZSTD) &&
            rle_avail >= kRleHdrBytes && eff_w <= 8ULL) {
            const uint64_t body_bytes = rle_avail - kRleHdrBytes;
            chunk_max_runs = SatAddU64(
                SatAddU64(body_bytes / (src_w + 4ULL), static_cast<uint64_t>(c.row_count) / 65535ULL),
                4ULL);
            chunk_rle_bound = SatAlign256U64(
                SatAddU64(12ULL, SatMulU64(chunk_max_runs, SatAddU64(eff_w, 2ULL))));
            const uint64_t chunk_rle_vram =
                SatAddU64(chunk_rle_bound, SatMulU64(SatAddU64(chunk_max_runs, 1ULL), 4ULL));
            const uint64_t chunk_flat = SatMulU64(static_cast<uint64_t>(c.row_count), eff_w);
            const uint64_t rle_max_pct = (eff_w == 8ULL) ? 70ULL : 65ULL;
            const uint64_t lhs = SatMulU64(chunk_rle_vram, 100ULL);
            const uint64_t rhs = SatMulU64(chunk_flat, rle_max_pct);
            rle_guaranteed =
                (chunk_rle_vram < std::numeric_limits<uint64_t>::max() &&
                 lhs < std::numeric_limits<uint64_t>::max() && lhs < rhs);
        }

        if (rle_guaranteed) {
            total_rle_reserved = SatAddU64(total_rle_reserved, chunk_rle_bound);
            total_rle_max_prefix =
                SatAddU64(total_rle_max_prefix, SatAddU64(chunk_max_runs, 1ULL));
        } else {
            const uint64_t step_rows = (!stream_upload_available && any_bitmask_pre)
                                           ? SatAlign256U64(static_cast<uint64_t>(c.row_count))
                                           : static_cast<uint64_t>(c.row_count);
            slot_row_off = SatAddU64(slot_row_off, step_rows);
        }
    }

    if (slot_row_off == std::numeric_limits<uint64_t>::max()) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t flat_payload =
        (slot_row_off > 0ULL) ? SatAlign256U64(SatMulU64(slot_row_off, eff_w)) : 0ULL;
    const uint64_t alloc_payload =
        std::max<uint64_t>(kMinBufBytes, SatAddU64(flat_payload, total_rle_reserved));
    const uint64_t alloc_valid =
        stream_upload_available
            ? ((valid_cursor > 0ULL) ? SatAlign256U64(valid_cursor) : 0ULL)
            : (any_bitmask_pre ? SatAlign256U64(SatMulU64(slot_row_off >> 6u, 8ULL)) : 0ULL);
    const uint64_t alloc_segs =
        std::max<uint64_t>(kMinBufBytes,
                           SatAlign256U64(SatMulU64(num_segs, kFixedCompSegDescUpperBytes)));
    const uint64_t alloc_rle_prefix =
        (total_rle_max_prefix > 0ULL)
            ? SatAlign256U64(SatMulU64(total_rle_max_prefix, 4ULL))
            : 0ULL;
    return SatAddU64(SatAddU64(alloc_payload, alloc_valid),
                     SatAddU64(alloc_segs, alloc_rle_prefix));
}

uint64_t BoundTzdbVarcharColGpuBytesUpper(const TzdbVarcharDecodeChunkDesc *chunks,
                                          uint32_t num_chunks, bool stream_upload_available) {
    if (!chunks || num_chunks == 0u) return 0ULL;
    // Conservative upper bound over engine/storage/varchar_native_tzdb_upload.hip:
    // sizeof(VarcharNativeSegDesc) == 120 <= 128, 5 Align256 buffers (segs, packed, idx, bytes, weights).
    static const uint64_t kVarcharSegDescUpperBytes = 128ULL;
    static const uint64_t kMinBufBytes = 256ULL;

    uint64_t num_segs = 0ULL;
    uint64_t total_rows = 0ULL;
    uint64_t cap_entries = 0ULL;
    uint64_t cap_bytes = 0ULL;
    uint64_t total_packed_bytes = 0ULL;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const TzdbVarcharDecodeChunkDesc &c = chunks[i];
        if (c.row_count == 0u) continue;
        ++num_segs;
        total_rows = SatAddU64(total_rows, static_cast<uint64_t>(c.row_count));

        uint64_t rg_entries = 1ULL;
        uint64_t rg_bytes = 0ULL;
        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            rg_entries = 1ULL;
            rg_bytes = 0ULL;
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            rg_entries = 2ULL;
            rg_bytes = (c.dict_entries >= 2u) ? static_cast<uint64_t>(c.total_dict_bytes)
                                              : static_cast<uint64_t>(c.uncompressed_bytes);
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
                   c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            if (c.dict_entries > 0u) {
                rg_entries = static_cast<uint64_t>(c.dict_entries);
                rg_bytes = static_cast<uint64_t>(c.total_dict_bytes);
            } else {
                rg_entries = SatAddU64(static_cast<uint64_t>(c.row_count), 1ULL);
                rg_bytes = static_cast<uint64_t>(c.uncompressed_bytes);
            }
        } else {
            rg_entries = SatAddU64(static_cast<uint64_t>(c.row_count), 1ULL);
            rg_bytes = (c.dict_entries > 0u) ? static_cast<uint64_t>(c.total_dict_bytes)
                                             : static_cast<uint64_t>(c.uncompressed_bytes);
        }
        cap_entries = SatAddU64(cap_entries, rg_entries);
        cap_bytes = SatAddU64(cap_bytes, rg_bytes);

        if (stream_upload_available) {
            uint32_t bw = 0u;
            if (rg_entries > 1ULL) {
                for (uint64_t v = rg_entries - 1ULL; v > 0ULL && bw < 32u; v >>= 1u) ++bw;
            }
            if (bw > 0u) {
                const uint64_t total_bits =
                    SatMulU64(static_cast<uint64_t>(c.row_count), static_cast<uint64_t>(bw));
                const uint64_t pbytes =
                    (total_bits == std::numeric_limits<uint64_t>::max())
                        ? std::numeric_limits<uint64_t>::max()
                        : SatMulU64(SatAddU64(total_bits, 31ULL) / 32ULL, 4ULL);
                total_packed_bytes = SatAddU64(total_packed_bytes, pbytes);
            }
        }
    }
    if (num_segs == 0ULL) return 0ULL;

    cap_bytes = SatAddU64(cap_bytes, SatMulU64(num_segs, 16ULL));
    const uint64_t b_segs = std::max<uint64_t>(
        kMinBufBytes, SatAlign256U64(SatMulU64(num_segs, kVarcharSegDescUpperBytes)));
    const uint64_t b_packed =
        stream_upload_available
            ? std::max<uint64_t>(kMinBufBytes, SatAlign256U64(SatAddU64(total_packed_bytes, 16ULL)))
            : std::max<uint64_t>(kMinBufBytes, SatAlign256U64(SatMulU64(total_rows, 4ULL)));
    const uint64_t b_idx =
        std::max<uint64_t>(kMinBufBytes, SatAlign256U64(SatMulU64(cap_entries, 4ULL)));
    const uint64_t b_bytes = std::max<uint64_t>(kMinBufBytes, SatAlign256U64(cap_bytes));
    const uint64_t b_weights =
        std::max<uint64_t>(kMinBufBytes, SatAlign256U64(SatMulU64(cap_entries, 4ULL)));
    return SatAddU64(SatAddU64(b_segs, b_packed), SatAddU64(b_idx, SatAddU64(b_bytes, b_weights)));
}

uint64_t EstimateTzdbFullColGpuBytesStorage(const TzdbTableHandle &tz, uint32_t cidx,
                                            bool is_varchar, bool is_row_id) {
    if (is_row_id) return 0ULL;
    if (cidx >= tz.num_cols()) {
#ifdef __APPLE__
        return std::numeric_limits<uint64_t>::max();
#else
        return 0ULL;
#endif
    }
    const uint32_t nrgs = tz.rg_count();
    if (nrgs == 0u) {
#ifdef __APPLE__
        return (tz.total_rows() > 0ULL) ? std::numeric_limits<uint64_t>::max() : 0ULL;
#else
        return 0ULL;
#endif
    }
    const TzdbColSchema &sc = tz.col_schema(cidx);
    const TenzzaColumnStoreAPI *store = NativeEngineBackend::IsFastScanReadyNow()
                                            ? NativeEngineBackend::FastGpuColumnStoreAPI()
                                            : nullptr;
    if (!is_varchar) {
        std::vector<TzdbFixedDecodeChunkDesc> descs(nrgs);
        for (uint32_t rg = 0u; rg < nrgs; ++rg) {
            tz.FillGpuFixedChunkDesc(cidx, rg, descs[rg]);
        }
#ifdef __APPLE__
        const bool has_stream = (!store || store->upload_tzdb_fixed_stream != nullptr);
        const bool has_col = (!store || (!has_stream && store->upload_tzdb_fixed_col != nullptr));
        return BoundTzdbFixedColMetalPeakGpuBytesUpper(
            &descs[0], nrgs, sc.logical_type, sc.type_width, tz.total_rows(), has_stream, has_col);
#else
        const bool stream_ok = (!store || store->upload_tzdb_fixed_stream != nullptr);
        return BoundTzdbFixedColGpuBytesUpper(
            &descs[0], nrgs, sc.type_width, IsTzdbFixedSigned(sc.logical_type),
            IsTzdbFixedFloating(sc.logical_type), stream_ok);
#endif
    }
    std::vector<TzdbVarcharDecodeChunkDesc> descs(nrgs);
    for (uint32_t rg = 0u; rg < nrgs; ++rg) {
        tz.FillGpuVarcharChunkDesc(cidx, rg, descs[rg]);
    }
#ifdef __APPLE__
    const bool has_stream = (!store || store->upload_tzdb_varchar_stream != nullptr);
    const bool has_col = (!store || (!has_stream && store->upload_tzdb_varchar_col != nullptr));
    return BoundTzdbVarcharColMetalPeakGpuBytesUpper(
        &descs[0], nrgs, sc.logical_type, tz.total_rows(), has_stream, has_col);
#else
    const bool stream_ok = (!store || store->upload_tzdb_varchar_stream != nullptr);
    return BoundTzdbVarcharColGpuBytesUpper(&descs[0], nrgs, stream_ok);
#endif
}

bool ShouldSelectiveFetchColdTzdbColStorage(const TzdbTableHandle &tz, uint32_t cidx,
                                            bool is_varchar, bool is_row_id, uint64_t total_rows,
                                            uint64_t surviving_rows,
                                            uint64_t running_resident_bytes, uint64_t budget_bytes,
                                            uint64_t &est_col_bytes_out) {
    est_col_bytes_out = 0ULL;
    if (is_row_id || surviving_rows == 0ULL || surviving_rows > 65536ULL ||
        surviving_rows * 20ULL >= total_rows) return false;
    est_col_bytes_out = EstimateTzdbFullColGpuBytesStorage(tz, cidx, is_varchar, is_row_id);
    return (surviving_rows <= 32768ULL) ||
           IsVramTightForColdColStorage(running_resident_bytes, est_col_bytes_out, budget_bytes);
}

bool SelectiveFetchColdTzdbColsOnGpu(
    ClientContext &client, int32_t device_id, const TzdbTableHandle &tz,
    const TenzzaColumnStoreAPI *store, uint64_t total_rows,
    const std::vector<TzdbGpuColSpec> &cold_specs, const int32_t *d_row_ids, uint64_t out_rows,
    std::unordered_map<uint32_t, DeviceColumn> &gathered_out,
    std::vector<uint32_t> &remaining_upload_cidxs_out) {
    remaining_upload_cidxs_out.clear();
    if (cold_specs.empty()) return false;
    const uint64_t budget = EstimateCoordinatedStoreBudgetBytesStorage();
    uint64_t run_res = GetStoreResidentBytesSafeStorage(store);
    std::vector<TzdbGpuColSpec> cand_sel; std::vector<uint64_t> cand_est; std::vector<uint32_t> upload_cidxs;
    auto adv = [&](uint64_t eb) { run_res = (eb <= UINT64_MAX - run_res) ? (run_res + eb) : UINT64_MAX; };
    for (size_t i = 0u; i < cold_specs.size(); ++i) {
        const TzdbGpuColSpec &sp = cold_specs[i];
        uint64_t eb = 0ULL;
        if (ShouldSelectiveFetchColdTzdbColStorage(tz, sp.cidx, sp.is_varchar, sp.is_row_id,
                                                   total_rows, out_rows, run_res, budget, eb)) {
            cand_sel.push_back(sp); cand_est.push_back(eb);
        } else {
            adv(eb > 0ULL ? eb : EstimateTzdbFullColGpuBytesStorage(tz, sp.cidx, sp.is_varchar, sp.is_row_id));
            upload_cidxs.push_back(sp.cidx);
        }
    }
    if (cand_sel.empty()) return false;
    std::vector<uint32_t> h_rids(static_cast<size_t>(out_rows), 0u), touched;
    CheckPrimStatus(GetPrimitivesApi().memcpy_d2h(&h_rids[0], d_row_ids,
                                                  out_rows * sizeof(uint32_t), device_id),
                    "MaterializeSelectedStoreCols:rids_d2h");
    if (out_rows > 64ULL) CollectTouchedTzdbRowGroups(tz, h_rids, touched);
    std::vector<TzdbGpuColSpec> sel_specs;
    for (size_t i = 0u; i < cand_sel.size(); ++i) {
        const bool keep =
            (out_rows <= 64ULL) ||
            (touched.size() <= 32u && SumTouchedTzdbUncompBytes(tz, cand_sel[i].cidx, touched) <= (64ULL << 20)) ||
            IsVramTightForColdColStorage(run_res, cand_est[i], budget);
        if (keep) sel_specs.push_back(cand_sel[i]);
        else { adv(cand_est[i]); upload_cidxs.push_back(cand_sel[i].cidx); }
    }
    if (!sel_specs.empty() &&
        !FetchColdTzdbColsByRowIdsStorage(client, device_id, tz, sel_specs, h_rids, out_rows, gathered_out)) {
        return false;
    }
    if (!sel_specs.empty()) SetTzdbStorageStatsMeta(tz);
    remaining_upload_cidxs_out = std::move(upload_cidxs);
    return true;
}

bool TryFetchTinyTzdbRowsToHostCollection(
    ClientContext &client, int32_t device_id, const TzdbTableHandle &tz,
    const TenzzaColumnStoreAPI *store, uint64_t table_hash, uint64_t total_rows,
    const std::vector<TzdbGpuColSpec> &final_specs, const vector<LogicalType> &out_types,
    const void *d_row_ids_u32, uint64_t out_count, const char *d2h_label,
    shared_ptr<ColumnDataCollection> &host_coll_out) {
    if (out_count == 0ULL || out_count > 4096ULL || final_specs.empty() ||
        final_specs.size() != out_types.size()) return false;
    if (final_specs.size() < 8u) {
        bool any_cold = false;
        for (size_t i = 0u; i < final_specs.size(); ++i) {
            if (!final_specs[i].is_row_id &&
                !IsStoreColResidentStorage(store, table_hash, total_rows, final_specs[i].cidx, final_specs[i].is_varchar)) {
                any_cold = true; break;
            }
        }
        if (!any_cold) return false;
    }
    std::vector<uint32_t> col_indices; col_indices.reserve(final_specs.size());
    for (size_t i = 0u; i < final_specs.size(); ++i) {
        if (final_specs[i].is_row_id || final_specs[i].cidx >= tz.num_cols() ||
            tz.duckdb_types()[final_specs[i].cidx] != out_types[i]) return false;
        col_indices.push_back(final_specs[i].cidx);
    }
    std::vector<uint32_t> h_rids(static_cast<size_t>(out_count), 0u);
    CheckPrimStatus(GetPrimitivesApi().memcpy_d2h(&h_rids[0], d_row_ids_u32,
                                                  out_count * sizeof(uint32_t), device_id), d2h_label);
    if (out_count > 64ULL) {
        std::vector<uint32_t> touched; CollectTouchedTzdbRowGroups(tz, h_rids, touched);
        const uint64_t budget = EstimateCoordinatedStoreBudgetBytesStorage();
        const uint64_t cur_res = GetStoreResidentBytesSafeStorage(store);
        uint64_t cold_est = 0ULL, touched_uncomp = 0ULL; std::unordered_set<uint32_t> seen;
        for (size_t i = 0u; i < final_specs.size(); ++i) {
            const TzdbGpuColSpec &sp = final_specs[i];
            if (sp.is_row_id || !seen.insert(sp.cidx).second ||
                IsStoreColResidentStorage(store, table_hash, total_rows, sp.cidx, sp.is_varchar)) continue;
            const uint64_t eb = EstimateTzdbFullColGpuBytesStorage(tz, sp.cidx, sp.is_varchar, sp.is_row_id);
            cold_est = (eb <= UINT64_MAX - cold_est) ? (cold_est + eb) : UINT64_MAX;
            if (touched.size() <= 32u) touched_uncomp += SumTouchedTzdbUncompBytes(tz, sp.cidx, touched);
        }
        if (cold_est > 0ULL && !(touched.size() <= 32u && touched_uncomp <= (64ULL << 20)) &&
            !IsVramTightForColdColStorage(cur_res, cold_est, budget)) return false;
    }
    std::vector<uint64_t> rids64(h_rids.begin(), h_rids.end());
    auto host_coll = make_shared_ptr<ColumnDataCollection>(client, out_types);
    std::string rerr;
    if (!tz.ReadRowsByRowIds(col_indices, out_types, rids64, *host_coll, rerr) ||
        static_cast<uint64_t>(host_coll->Count()) != out_count) return false;
    SetTzdbStorageStatsMeta(tz);
    host_coll_out = std::move(host_coll);
    return true;
}

void PruneTautologicalTzdbPredsStorage(const TzdbTableHandle &tz,
                                       const std::vector<TzdbGpuColSpec> &col_specs,
                                       const vector<ColumnBinding> &col_bindings,
                                       vector<unique_ptr<Expression>> &preds_io) {
    if (preds_io.empty() || tz.rg_count() == 0u) return;
    std::vector<const Expression *> flat;
    for (size_t i = 0u; i < preds_io.size(); ++i) if (preds_io[i]) FlattenConjunctionAndStorage(*preds_io[i], flat);
    for (size_t i = 0u; i < flat.size(); ++i) {
        CheckNonBinaryCollationStorage(*flat[i]);
        if (flat[i]->IsVolatile() || flat[i]->HasSubquery() || ExprContainsErrorFnStorage(*flat[i])) return;
    }
    if (flat.empty()) return;
    TzdbRgTriStateResult ts;
    if (ClassifyTzdbRgsTriStateExprs(tz, col_specs, col_bindings, preds_io, ts) &&
        ts.pruned_rgs == 0u && ts.partial_rgs.empty() && ts.all_match_rows == tz.total_rows()) {
        preds_io.clear(); return;
    }

    std::unordered_map<uint64_t, size_t> bind_to_slot;
    for (size_t i = 0u; i < col_bindings.size() && i < col_specs.size(); ++i) {
        bind_to_slot[PackBindingKeyStorage(col_bindings[i])] = i;
    }
    auto is_widen = [](LogicalTypeId s, LogicalTypeId d) -> bool {
        if (s == LogicalTypeId::TINYINT) return d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
        if (s == LogicalTypeId::SMALLINT) return d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
        if (s == LogicalTypeId::INTEGER) return d == LogicalTypeId::BIGINT;
        if (s == LogicalTypeId::UTINYINT) return d == LogicalTypeId::USMALLINT || d == LogicalTypeId::UINTEGER || d == LogicalTypeId::UBIGINT || d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
        if (s == LogicalTypeId::USMALLINT) return d == LogicalTypeId::UINTEGER || d == LogicalTypeId::UBIGINT || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
        if (s == LogicalTypeId::UINTEGER) return d == LogicalTypeId::UBIGINT || d == LogicalTypeId::BIGINT;
        return false;
    };
    auto resolve_col = [&](const Expression &e, size_t &slot_out, bool &widened) -> bool {
        widened = false;
        const Expression *cur = &e;
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const BoundCastExpression &ce = cur->Cast<BoundCastExpression>();
            if (!ce.try_cast && ce.child && is_widen(ce.child->return_type.id(), ce.return_type.id())) {
                cur = ce.child.get(); widened = true;
            }
        }
        size_t idx = col_specs.size();
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) idx = cur->Cast<BoundReferenceExpression>().index;
        else if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = cur->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) return false;
            auto it = bind_to_slot.find(PackBindingKeyStorage(cr.binding));
            if (it != bind_to_slot.end()) idx = it->second;
        }
        if (idx >= col_specs.size() || col_specs[idx].is_row_id || col_specs[idx].cidx >= tz.num_cols() ||
            col_specs[idx].logical_type != cur->return_type) return false;
        slot_out = idx; return true;
    };

    struct ColBounds { bool valid, is_u; int64_t mins, maxs; uint64_t minu, maxu; };
    std::unordered_map<uint32_t, ColBounds> cache;
    auto get_bounds = [&](uint32_t cidx, const LogicalType &lt) -> const ColBounds & {
        auto it = cache.find(cidx);
        if (it != cache.end()) return it->second;
        ColBounds b = {false, false, 0, 0, 0, 0};
        const LogicalTypeId tid = lt.id();
        const bool is_s = (tid == LogicalTypeId::TINYINT || tid == LogicalTypeId::SMALLINT ||
                           tid == LogicalTypeId::INTEGER || tid == LogicalTypeId::BIGINT ||
                           tid == LogicalTypeId::DATE || tid == LogicalTypeId::TIMESTAMP || tid == LogicalTypeId::TIMESTAMP_TZ);
        const bool is_u = (tid == LogicalTypeId::UTINYINT || tid == LogicalTypeId::USMALLINT ||
                           tid == LogicalTypeId::UINTEGER || tid == LogicalTypeId::UBIGINT || tid == LogicalTypeId::BOOLEAN);
        if (cidx < tz.num_cols() && (is_s || is_u)) {
            bool ok = true, any = false;
            int64_t mns = std::numeric_limits<int64_t>::max(), mxs = std::numeric_limits<int64_t>::min();
            uint64_t mnu = UINT64_MAX, mxu = 0ULL;
            for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) {
                const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
                if (cd.row_count == 0u) continue;
                const TzdbRgZoneMap &zm = cd.zone_map;
                if (cd.validity_mode != TZDB_VAL_ALL_VALID || zm.null_count != 0ULL || zm.has_min_max == 0u ||
                    zm.is_floating != 0u || (is_u != (zm.is_unsigned != 0u))) { ok = false; break; }
                any = true;
                if (is_u) {
                    uint64_t lo = 0ULL, hi = 0ULL;
                    std::memcpy(&lo, &zm.min_i64, 8u); std::memcpy(&hi, &zm.max_i64, 8u);
                    mnu = std::min<uint64_t>(mnu, lo); mxu = std::max<uint64_t>(mxu, hi);
                } else {
                    mns = std::min<int64_t>(mns, zm.min_i64); mxs = std::max<int64_t>(mxs, zm.max_i64);
                }
            }
            if (ok && any) b = ColBounds{true, is_u, mns, mxs, mnu, mxu};
        }
        return cache.insert(std::make_pair(cidx, b)).first->second;
    };
    auto is_taut = [&](size_t slot, bool widened, ExpressionType et, const Value &raw) -> bool {
        if (raw.IsNull()) return false;
        const TzdbGpuColSpec &sp = col_specs[slot];
        const ColBounds &b = get_bounds(sp.cidx, sp.logical_type);
        if (!b.valid) return false;
        Value eff = raw;
        if (widened || raw.type() != sp.logical_type) {
            try {
                Value nar = raw.DefaultCastAs(sp.logical_type), rt = nar.DefaultCastAs(raw.type());
                if (nar.IsNull() || rt.IsNull() || rt != raw) return false;
                eff = std::move(nar);
            } catch (...) { return false; }
        }
        uint64_t u = 0ULL; int64_t s = 0LL;
        if (!TryExtractScalar(eff, b.is_u, u, s)) return false;
        return b.is_u ? EvalRangeTautology(b.minu, b.maxu, et, u) : EvalRangeTautology(b.mins, b.maxs, et, s);
    };

    std::vector<const Expression *> kept;
    bool pruned_any = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        bool taut = false, widened = false;
        size_t slot = 0u;
        if (e->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
            const auto &cmp = e->Cast<BoundComparisonExpression>();
            if (cmp.left && cmp.right) {
                if (resolve_col(*cmp.left, slot, widened) && cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                    taut = is_taut(slot, widened, cmp.GetExpressionType(), cmp.right->Cast<BoundConstantExpression>().value);
                } else if (resolve_col(*cmp.right, slot, widened) && cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                    taut = is_taut(slot, widened, FlipComparisonTypeStorage(cmp.GetExpressionType()), cmp.left->Cast<BoundConstantExpression>().value);
                }
            }
        } else if (e->GetExpressionClass() == ExpressionClass::BOUND_BETWEEN) {
            const auto &bt = e->Cast<BoundBetweenExpression>();
            if (bt.input && bt.lower && bt.upper && resolve_col(*bt.input, slot, widened) &&
                bt.lower->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                bt.upper->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                taut = is_taut(slot, widened, bt.lower_inclusive ? ExpressionType::COMPARE_GREATERTHANOREQUALTO : ExpressionType::COMPARE_GREATERTHAN,
                               bt.lower->Cast<BoundConstantExpression>().value) &&
                       is_taut(slot, widened, bt.upper_inclusive ? ExpressionType::COMPARE_LESSTHANOREQUALTO : ExpressionType::COMPARE_LESSTHAN,
                               bt.upper->Cast<BoundConstantExpression>().value);
            }
        }
        if (taut) pruned_any = true;
        else kept.push_back(e);
    }
    if (!pruned_any) return;
    vector<unique_ptr<Expression>> rebuilt;
    for (size_t i = 0u; i < kept.size(); ++i) rebuilt.push_back(kept[i]->Copy());
    preds_io = std::move(rebuilt);
}

bool TryExtractVerifiedColMinMaxMetadata(ClientContext &client, const ExecNode &agg_node,
                                         const Expression &val_expr, TenzzaDType val_dtype,
                                         const LogicalType &val_logical_type, int64_t &min_out,
                                         int64_t &max_out, bool &is_signed_out) {
    min_out = 0LL; max_out = 0LL; is_signed_out = true;
    bool have_type_fallback = false;
    int64_t fb_min = 0LL, fb_max = 0LL;
    switch (val_dtype) {
    case TENZZA_DTYPE_BOOL: min_out = 0LL; max_out = 1LL; is_signed_out = false; return true;
    case TENZZA_DTYPE_I8: is_signed_out = true; have_type_fallback = true; fb_min = -128LL; fb_max = 127LL; break;
    case TENZZA_DTYPE_U8: is_signed_out = false; have_type_fallback = true; fb_min = 0LL; fb_max = 255LL; break;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_I32: case TENZZA_DTYPE_I64: is_signed_out = true; break;
    case TENZZA_DTYPE_U16: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_U64: is_signed_out = false; break;
    default: return false;
    }

    std::vector<const ExecNode *> proj_chain;
    const ExecNode *cur = (!agg_node.children.empty() && agg_node.children[0]) ? agg_node.children[0].get() : nullptr;
    for (int hop = 0; hop < 6 && cur != nullptr; ++hop) {
        if (cur->kind == ExecNodeKind::SEQ_SCAN) break;
        if (cur->kind == ExecNodeKind::PROJECTION && cur->children.size() == 1u && cur->children[0]) {
            proj_chain.push_back(cur); cur = cur->children[0].get();
        } else if (cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u && cur->children[0]) {
            cur = cur->children[0].get();
        } else { cur = nullptr; break; }
    }

    const Expression *col_expr = &val_expr;
    for (size_t p = 0u; p < proj_chain.size() && col_expr != nullptr; ++p) {
        if (col_expr->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) { col_expr = nullptr; break; }
        const BoundColumnRefExpression &cr = col_expr->Cast<BoundColumnRefExpression>();
        const ExecNode *pn = proj_chain[p];
        const Expression *next_e = nullptr;
        for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size(); ++i) {
            if (pn->output_bindings[i] == cr.binding) { next_e = pn->expressions[i].get(); break; }
        }
        col_expr = next_e;
    }

    if (cur != nullptr && cur->kind == ExecNodeKind::SEQ_SCAN && cur->bind_data &&
        col_expr != nullptr && col_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = col_expr->Cast<BoundColumnRefExpression>();
        const bool use_proj = (cur->table_function.projection_pushdown && !cur->projection_ids.empty());
        uint32_t cidx = std::numeric_limits<uint32_t>::max();
        for (size_t i = 0u; i < cur->output_bindings.size(); ++i) {
            if (use_proj && i >= cur->projection_ids.size()) break;
            if (cur->output_bindings[i] == cr.binding) {
                const idx_t rel = use_proj ? cur->projection_ids[i] : i;
                if (rel < cur->column_ids.size() && !cur->column_ids[rel].IsVirtualColumn()) {
                    cidx = static_cast<uint32_t>(cur->column_ids[rel].GetPrimaryIndex());
                }
                break;
            }
        }

        std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(cur->bind_data.get());
        DuckTableEntry *duck_tbl = nullptr;
        if (IsTableFunctionName(cur->table_function, "seq_scan")) {
            TableScanBindData &bind = cur->bind_data->Cast<TableScanBindData>();
            if (bind.table.IsDuckTable()) {
                duck_tbl = &bind.table.Cast<DuckTableEntry>();
                if (!tz && IsTableCleanForGpuResidentCache(client, *duck_tbl)) tz = TzdbRegistry::Instance().FindForDuckTable(client, *duck_tbl);
            }
        }
        if (tz && cidx < tz->num_cols() && tz->rg_count() > 0u) {
            bool all_ok = true, any_non_null_rg = false;
            int64_t gmin_s = std::numeric_limits<int64_t>::max(), gmax_s = std::numeric_limits<int64_t>::min();
            uint64_t gmin_u = std::numeric_limits<uint64_t>::max(), gmax_u = 0ULL;
            for (uint32_t rg = 0u; rg < tz->rg_count(); ++rg) {
                const TzdbChunkDesc &cd = tz->chunk(cidx, rg);
                if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL || cd.zone_map.null_count >= cd.row_count) continue;
                const TzdbRgZoneMap &zm = cd.zone_map;
                if (zm.has_min_max == 0u || zm.is_floating != 0u || (zm.is_unsigned != 0u) != (!is_signed_out)) { all_ok = false; break; }
                any_non_null_rg = true;
                if (is_signed_out) {
                    if (zm.min_i64 < gmin_s) gmin_s = zm.min_i64;
                    if (zm.max_i64 > gmax_s) gmax_s = zm.max_i64;
                } else {
                    const uint64_t lo = static_cast<uint64_t>(zm.min_i64), hi = static_cast<uint64_t>(zm.max_i64);
                    if (lo < gmin_u) gmin_u = lo;
                    if (hi > gmax_u) gmax_u = hi;
                }
            }
            if (all_ok) {
                if (!any_non_null_rg) { min_out = 0LL; max_out = 0LL; return true; }
                if (is_signed_out && gmin_s <= gmax_s) { min_out = gmin_s; max_out = gmax_s; return true; }
                if (!is_signed_out && gmin_u <= gmax_u) { min_out = static_cast<int64_t>(gmin_u); max_out = static_cast<int64_t>(gmax_u); return true; }
            }
        } else if (duck_tbl != nullptr && IsTableCleanForGpuResidentCache(client, *duck_tbl) && cidx != std::numeric_limits<uint32_t>::max()) {
            unique_ptr<BaseStatistics> stats = duck_tbl->GetStatistics(client, NumericCast<column_t>(cidx));
            if (stats) {
                if (!stats->CanHaveNoNull()) { min_out = 0LL; max_out = 0LL; return true; }
                int64_t mn = 0LL, mx = 0LL;
                if (RowGroupPruner::ExtractFixedStatsMinMax(*stats, val_logical_type, mn, mx)) { min_out = mn; max_out = mx; return true; }
            }
        }
    }
    if (have_type_fallback) { min_out = fb_min; max_out = fb_max; return true; }
    return false;
}

bool VerifyTableStoreRefsResidentStorage(const DeviceTable &tbl) {
#ifdef TENZZA_PACKED_VARCHAR_130
    const TenzzaColumnStoreAPI *st = nullptr;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        const DeviceColumn &col = tbl.columns[c];
        if (!col.IsGpuColumnStoreRef() && !(col.IsTransientDict() && col.ref_table_hash != 0ULL)) continue;
        if (!st) { st = NativeEngineBackend::FastGpuColumnStoreAPI(); if (!st || !st->has_col) return false; }
        if (!IsStoreColResidentStorage(st, col.ref_table_hash, col.ref_table_rows, col.ref_col_idx, col.dtype == TENZZA_DTYPE_VARCHAR)) return false;
    }
#else
    (void)tbl;
#endif
    return true;
}
bool CheckTzdbColsResidentStorage(const TenzzaColumnStoreAPI *store, uint64_t table_hash,
                                  uint64_t total_rows, const std::vector<TzdbGpuColSpec> &specs,
                                  std::vector<TenzzaColumnStorageKind> &kinds_out) {
    kinds_out.clear();
    if (!store || !store->has_col || total_rows == 0ULL ||
        total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    kinds_out.assign(specs.size(), TENZZA_STORAGE_FLAT);
    for (size_t c = 0u; c < specs.size(); ++c) {
        if (specs[c].is_row_id) continue;
        if (!IsStoreColResidentStorage(store, table_hash, total_rows, specs[c].cidx, specs[c].is_varchar, &kinds_out[c])) { kinds_out.clear(); return false; }
    }
    return true;
}

uint64_t EstimateTzdbRgsColdGpuBytes(const TzdbTableHandle &tz,
                                     const std::vector<TzdbGpuColSpec> &specs,
                                     const std::vector<uint32_t> &rg_ids,
                                     uint64_t surviving_rows) {
    if (surviving_rows == 0ULL) return 0ULL;
    const uint64_t vb = SatMulU64(BitmaskWordCount(surviving_rows), sizeof(uint64_t));
    uint64_t total = 0ULL;
    for (size_t c = 0u; c < specs.size(); ++c) {
        const TzdbGpuColSpec &sp = specs[c];
        uint64_t cb = 0ULL;
        if (sp.is_row_id) {
            cb = SatMulU64(surviving_rows, sizeof(int64_t));
        } else if (!sp.is_varchar) {
            cb = SatAddU64(SatMulU64(surviving_rows, DTypeElementBytes(sp.dtype)), vb);
        } else {
            uint64_t ubytes = 0ULL;
            if (sp.cidx < tz.num_cols()) {
                for (size_t i = 0u; i < rg_ids.size(); ++i) {
                    if (rg_ids[i] < tz.rg_count()) {
                        ubytes = SatAddU64(ubytes, tz.chunk(sp.cidx, rg_ids[i]).uncompressed_bytes);
                    }
                }
            }
            const uint64_t str_b = std::max<uint64_t>(SatMulU64(surviving_rows, 32ULL), ubytes);
            cb = SatAddU64(SatAddU64(SatMulU64(surviving_rows, 8ULL), vb), str_b);
        }
        total = SatAddU64(total, cb);
    }
    return total;
}

namespace {
DeviceBuffer BuildTzdbRgSpanBitmaskOnGpu(const std::vector<std::pair<uint64_t, uint64_t>> &spans,
                                         uint64_t table_rows, int32_t device_id) {
    const uint64_t words = BitmaskWordCount(table_rows);
    DeviceBuffer bits(SatMulU64(words, sizeof(uint64_t)), device_id);
    if (table_rows == 0ULL || words == 0ULL) return bits;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (spans.size() <= 8u && papi.HasDeviceMemoryApi()) {
        bits.Memset(0, words * sizeof(uint64_t));
        uint64_t *d_words = bits.As<uint64_t>();
        std::unordered_map<uint64_t, uint64_t> bwords;
        for (size_t s = 0u; s < spans.size(); ++s) {
            const uint64_t lo = spans[s].first, len = spans[s].second;
            if (len == 0ULL || lo >= table_rows) continue;
            const uint64_t hi = std::min<uint64_t>(table_rows, lo + len), w_lo = lo >> 6u, w_hi = (hi - 1ULL) >> 6u;
            const uint32_t b_lo = static_cast<uint32_t>(lo & 63ULL), b_hi = static_cast<uint32_t>((hi - 1ULL) & 63ULL);
            if (w_lo == w_hi) { const uint32_t w = b_hi - b_lo + 1u; bwords[w_lo] |= (w >= 64u) ? ~0ULL : (((1ULL << w) - 1ULL) << b_lo); }
            else {
                bwords[w_lo] |= (~0ULL) << b_lo; bwords[w_hi] |= (b_hi >= 63u) ? ~0ULL : ((1ULL << (b_hi + 1u)) - 1ULL);
                if (w_hi > w_lo + 1ULL)
                    CheckPrimStatus(papi.device_memset(d_words + (w_lo + 1ULL), 0xFF, (w_hi - w_lo - 1ULL) * sizeof(uint64_t), device_id), "BuildTzdbRgSpanBitmaskOnGpu:memset");
            }
        }
        for (auto it = bwords.begin(); it != bwords.end(); ++it) {
            const uint64_t wv = it->second;
            CheckPrimStatus(papi.memcpy_h2d(d_words + it->first, &wv, sizeof(uint64_t), device_id), "BuildTzdbRgSpanBitmaskOnGpu:h2d");
        }
        return bits;
    }
    std::vector<uint64_t> h_bits(static_cast<size_t>(words), 0ULL);
    for (size_t s = 0u; s < spans.size(); ++s) {
        const uint64_t lo = spans[s].first, len = spans[s].second;
        if (len == 0ULL || lo >= table_rows) continue;
        const uint64_t hi = std::min<uint64_t>(table_rows, lo + len), w_lo = lo >> 6u, w_hi = (hi - 1ULL) >> 6u;
        const uint32_t b_lo = static_cast<uint32_t>(lo & 63ULL), b_hi = static_cast<uint32_t>((hi - 1ULL) & 63ULL);
        if (w_lo == w_hi) { const uint32_t w = b_hi - b_lo + 1u; h_bits[static_cast<size_t>(w_lo)] |= (w >= 64u) ? ~0ULL : (((1ULL << w) - 1ULL) << b_lo); }
        else {
            h_bits[static_cast<size_t>(w_lo)] |= (~0ULL) << b_lo; h_bits[static_cast<size_t>(w_hi)] |= (b_hi >= 63u) ? ~0ULL : ((1ULL << (b_hi + 1u)) - 1ULL);
            if (w_hi > w_lo + 1ULL) std::memset(&h_bits[static_cast<size_t>(w_lo + 1ULL)], 0xFF, static_cast<size_t>(w_hi - w_lo - 1ULL) * sizeof(uint64_t));
        }
    }
    bits.CopyFromHost(&h_bits[0], words * sizeof(uint64_t));
    return bits;
}

bool BuildTzdbRgRowIdsOnGpu(const std::vector<std::pair<uint64_t, uint64_t>> &mspans,
                            uint64_t total_rows, int32_t device_id, DeviceBuffer &d_ids_out) {
    d_ids_out.Reset();
    if (total_rows == 0ULL || total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || mspans.empty()) return false;
    if (mspans.size() == 1u) { d_ids_out = MakeArangeI32OnGpu(static_cast<int64_t>(mspans[0].first), mspans[0].second, device_id); return true; }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.fill_spans_u32 != nullptr && mspans.size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        std::vector<uint32_t> hs(mspans.size()), ho(mspans.size()), hl(mspans.size()); uint64_t run = 0ULL;
        for (size_t s = 0u; s < mspans.size(); ++s) { hs[s] = static_cast<uint32_t>(mspans[s].first); ho[s] = static_cast<uint32_t>(run); hl[s] = static_cast<uint32_t>(mspans[s].second); run += mspans[s].second; }
        d_ids_out.Allocate(SatMulU64(run, sizeof(uint32_t)), device_id);
        CheckPrimStatus(papi.fill_spans_u32(&hs[0], &ho[0], &hl[0], static_cast<uint32_t>(mspans.size()), run, d_ids_out.As<uint32_t>(), device_id), "BuildTzdbRgRowIdsOnGpu:fill_spans_u32");
        return run == total_rows;
    }
    std::vector<uint32_t> h_ids; h_ids.reserve(static_cast<size_t>(total_rows));
    for (size_t s = 0u; s < mspans.size(); ++s) for (uint32_t k = 0u; k < static_cast<uint32_t>(mspans[s].second); ++k) h_ids.push_back(static_cast<uint32_t>(mspans[s].first) + k);
    d_ids_out.Allocate(SatMulU64(h_ids.size(), sizeof(uint32_t)), device_id);
    d_ids_out.CopyFromHost(&h_ids[0], static_cast<uint64_t>(h_ids.size()) * sizeof(uint32_t));
    return h_ids.size() == total_rows;
}
} // namespace

bool SliceResidentTzdbRgsToDeviceCols(const TzdbTableHandle &tz, const TenzzaColumnStoreAPI *store,
                                      uint64_t table_hash, uint64_t table_rows,
                                      const std::vector<TzdbGpuColSpec> &specs,
                                      const std::vector<uint32_t> &rg_ids, uint64_t surviving_rows,
                                      int32_t device_id, bool allow_lazy_bitmask,
                                      uint64_t live_headroom_bytes,
                                      std::vector<DeviceColumn> &cols_out,
                                      bool &used_lazy_bitmask_out, DeviceBuffer &bitmask_out) {
    cols_out.clear(); used_lazy_bitmask_out = false; bitmask_out.Reset();
    if (device_id != 0 || tz.total_rows() != table_rows) return false;
    std::vector<TenzzaColumnStorageKind> kinds;
    if (!CheckTzdbColsResidentStorage(store, table_hash, table_rows, specs, kinds) || surviving_rows == 0ULL) return false;
    std::vector<std::pair<uint64_t, uint64_t>> spans, mspans; spans.reserve(rg_ids.size());
    uint64_t sum_rows = 0ULL;
    for (size_t i = 0u; i < rg_ids.size(); ++i) {
        if (rg_ids[i] >= tz.rg_count()) return false;
        const uint32_t rc = tz.row_count(rg_ids[i]);
        const uint64_t lo = tz.row_start(rg_ids[i]);
        if (lo > table_rows || static_cast<uint64_t>(rc) > table_rows - lo) return false;
        if (rc > 0u) { spans.push_back(std::make_pair(lo, static_cast<uint64_t>(rc))); sum_rows += rc; }
    }
    if (sum_rows != surviving_rows || spans.empty()) return false;
    std::sort(spans.begin(), spans.end());
    for (size_t i = 0u; i < spans.size(); ++i) {
        if (!mspans.empty() && spans[i].first < mspans.back().first + mspans.back().second) return false;
        if (!mspans.empty() && mspans.back().first + mspans.back().second == spans[i].first) mspans.back().second += spans[i].second;
        else mspans.push_back(spans[i]);
    }
    bool has_rid = false;
    const uint64_t vb = SatMulU64(BitmaskWordCount(surviving_rows), sizeof(uint64_t));
    const uint64_t v_bpr = (GetPrimitivesApi().compose_row_ids != nullptr) ? 4ULL : 32ULL;
    uint64_t gbytes = SatMulU64(surviving_rows, sizeof(uint32_t));
    for (size_t c = 0u; c < specs.size(); ++c) {
        if (specs[c].is_row_id) { has_rid = true; gbytes = SatAddU64(gbytes, SatMulU64(surviving_rows, sizeof(int64_t))); }
        else gbytes = SatAddU64(gbytes, specs[c].is_varchar ? SatMulU64(surviving_rows, v_bpr) : SatAddU64(SatMulU64(surviving_rows, DTypeElementBytes(specs[c].dtype)), vb));
    }
    const bool hr_known = (live_headroom_bytes != std::numeric_limits<uint64_t>::max());
    const uint64_t bm_bytes = SatMulU64(BitmaskWordCount(table_rows), sizeof(uint64_t));
    const bool gfits = !hr_known || (live_headroom_bytes > 0ULL && gbytes <= live_headroom_bytes / 4ULL);
    const bool bfits = !hr_known || (live_headroom_bytes > 0ULL && bm_bytes <= live_headroom_bytes / 2ULL);
    const bool use_lazy = allow_lazy_bitmask && !has_rid && bfits &&
                          (!gfits || surviving_rows > 16000000ULL || (surviving_rows * 4ULL > table_rows && mspans.size() <= 8u));
    if (!use_lazy && !gfits) return false;
    ScopedColdUploadPinGuard pin_guard(store);
    for (size_t c = 0u; c < specs.size(); ++c) {
        if (specs[c].is_row_id) continue;
        if (pin_guard.Pin(table_hash, table_rows, specs[c].cidx, specs[c].is_varchar) != ColdUploadPinStatus::Pinned) return false;
        if (!IsStoreColResidentStorage(store, table_hash, table_rows, specs[c].cidx, specs[c].is_varchar, &kinds[c])) return false;
    }
    if (use_lazy) {
        cols_out.reserve(specs.size());
        for (size_t c = 0u; c < specs.size(); ++c)
            cols_out.push_back(MakeStoreRefColumn(specs[c].logical_type, specs[c].dtype, kinds[c], table_hash, table_rows, specs[c].cidx, true, device_id));
        bitmask_out = BuildTzdbRgSpanBitmaskOnGpu(mspans, table_rows, device_id);
        used_lazy_bitmask_out = true;
        return true;
    }
    DeviceBuffer d_ids;
    if (!BuildTzdbRgRowIdsOnGpu(mspans, surviving_rows, device_id, d_ids)) return false;
    cols_out.reserve(specs.size());
    for (size_t c = 0u; c < specs.size(); ++c) {
        if (specs[c].is_row_id) {
            std::vector<int64_t> rids(static_cast<size_t>(surviving_rows));
            uint64_t dst = 0ULL;
            for (size_t s = 0u; s < mspans.size(); ++s) {
                const uint64_t lo = mspans[s].first, len = mspans[s].second;
                for (uint64_t r = 0ULL; r < len; ++r) rids[static_cast<size_t>(dst++)] = static_cast<int64_t>(lo + r);
            }
            DeviceColumn col = AllocateDeviceColumn(specs[c].logical_type, TENZZA_DTYPE_I64, surviving_rows, 0ULL, false, device_id);
            col.has_nulls = false; col.data.CopyFromHost(&rids[0], surviving_rows * sizeof(int64_t));
            cols_out.push_back(std::move(col));
        } else {
            DeviceColumn sref = MakeStoreRefColumn(specs[c].logical_type, specs[c].dtype, kinds[c], table_hash, table_rows, specs[c].cidx, true, device_id);
            cols_out.push_back(GatherColumn(sref, d_ids.As<int32_t>(), surviving_rows, false, device_id));
        }
    }
    return true;
}

void CopyTzdbRgValidityBitsRange(const uint64_t *src_bits_or_null, uint64_t src_rows,
                                 uint64_t dst_row_offset, std::vector<uint64_t> &dst_bits,
                                 bool &any_null_out) {
    if (src_bits_or_null == nullptr) {
        for (uint64_t r = 0ULL; r < src_rows; ++r) {
            const uint64_t d = dst_row_offset + r; dst_bits[static_cast<size_t>(d >> 6u)] |= (1ULL << (d & 63u));
        }
        return;
    }
    for (uint64_t r = 0ULL; r < src_rows; ++r) {
        if (((src_bits_or_null[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL) {
            const uint64_t d = dst_row_offset + r; dst_bits[static_cast<size_t>(d >> 6u)] |= (1ULL << (d & 63u));
        } else { any_null_out = true; }
    }
}

bool LoadTzdbColumnRgsToGpu(const TzdbTableHandle &tz, const TzdbGpuColSpec &spec,
                            const std::vector<uint32_t> &rg_ids, uint64_t total_rows,
                            int32_t device_id, DeviceColumn &col_out) {
    uint64_t sum_rows = 0ULL;
    const uint32_t nrgs = tz.rg_count();
    const size_t n_req = rg_ids.size();
    if (n_req > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) return false;
    std::vector<uint64_t> rg_row_offs(n_req, 0ULL);
    for (size_t i = 0u; i < n_req; ++i) {
        if (rg_ids[i] >= nrgs) return false;
        rg_row_offs[i] = sum_rows;
        const uint64_t rc = static_cast<uint64_t>(tz.row_count(rg_ids[i]));
        if (rc > std::numeric_limits<uint64_t>::max() - sum_rows) return false;
        sum_rows += rc;
    }
    if (sum_rows != total_rows) return false;
    if (total_rows == 0ULL) { col_out = AllocateDeviceColumn(spec.logical_type, spec.dtype, 0ULL, 0ULL, true, device_id); return true; }
    if (spec.is_row_id) {
        if (total_rows > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(int64_t))) return false;
        std::vector<int64_t> rids(static_cast<size_t>(total_rows));
        for (size_t i = 0u; i < n_req; ++i) {
            const uint64_t start = tz.row_start(rg_ids[i]), dst = rg_row_offs[i];
            const uint32_t cnt = tz.row_count(rg_ids[i]);
            for (uint32_t r = 0u; r < cnt; ++r) rids[static_cast<size_t>(dst + r)] = static_cast<int64_t>(start + r);
        }
        col_out = AllocateDeviceColumn(spec.logical_type, TENZZA_DTYPE_I64, total_rows, 0ULL, false, device_id);
        col_out.has_nulls = false; col_out.data.CopyFromHost(&rids[0], total_rows * sizeof(int64_t));
        return true;
    }
    if (total_rows > std::numeric_limits<uint64_t>::max() - 63ULL || spec.cidx >= tz.num_cols()) return false;
    const uint64_t valid_words = BitmaskWordCount(total_rows);
    if (valid_words > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(uint64_t))) return false;
    std::vector<uint8_t> comp_buf;
    std::vector<uint64_t> comp_offs;
    std::string err;
    if (!tz.ReadColumnChunks(spec.cidx, &rg_ids[0], static_cast<uint32_t>(n_req), comp_buf, comp_offs, err, false) ||
        comp_offs.size() < n_req) return false;
    const bool parallel_rgs = (n_req >= 4u);
    const bool allow_inner_par = !parallel_rgs;
    std::atomic<bool> failed(false);
    bool any_null = false;
    if (!spec.is_varchar) {
        const uint64_t elem_w = DTypeElementBytes(spec.dtype);
        if (elem_w == 0ULL ||
            static_cast<uint64_t>(tz.col_schema(spec.cidx).type_width) != elem_w ||
            total_rows > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / elem_w)) return false;
        const TzdbColSchema &sc = tz.col_schema(spec.cidx);
        std::vector<uint8_t> h_vals(static_cast<size_t>(total_rows * elem_w), 0u);
        std::vector<std::vector<uint64_t>> rg_valids(n_req);
        std::vector<uint8_t> rg_all_valid(n_req, 1u);
        auto decode_fixed = [&](size_t i) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[i], cnt = tz.row_count(rg);
            if (cnt == 0u) return;
            const TzdbChunkDesc &cd = tz.chunk(spec.cidx, rg);
            uint8_t *dst_ptr = &h_vals[static_cast<size_t>(rg_row_offs[i] * elem_w)];
            if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
                std::memset(dst_ptr, 0, static_cast<size_t>(cnt) * static_cast<size_t>(elem_w));
                rg_valids[i].assign(static_cast<size_t>(BitmaskWordCount(cnt)), 0ULL);
                rg_all_valid[i] = 0u;
                return;
            }
            rg_valids[i].assign(static_cast<size_t>(BitmaskWordCount(cnt)), ~0ULL);
            std::string lerr;
            bool ok = false;
            if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
                ok = tz.DecodeFixedRgCpu(spec.cidx, rg, dst_ptr, &rg_valids[i][0], lerr, false, allow_inner_par);
            } else {
                if (cd.compressed_bytes > 0u &&
                    (comp_offs[i] > comp_buf.size() || cd.compressed_bytes > comp_buf.size() - comp_offs[i])) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
                const uint8_t *csrc = (cd.compressed_bytes > 0u) ? (&comp_buf[static_cast<size_t>(comp_offs[i])]) : nullptr;
                ok = DecodeTzdbFixedChunkCpu(cd, sc, csrc, dst_ptr, &rg_valids[i][0], lerr, allow_inner_par);
            }
            if (!ok) { failed.store(true, std::memory_order_release); return; }
            rg_all_valid[i] = (cd.validity_mode == TZDB_VAL_ALL_VALID) ? 1u : 0u;
        };
        if (parallel_rgs) tzdb_detail::TzdbDecompPool().ParallelFor(n_req, decode_fixed);
        else for (size_t i = 0u; i < n_req; ++i) decode_fixed(i);
        if (failed.load(std::memory_order_acquire)) return false;
        bool all_rgs_valid = true;
        for (size_t i = 0u; i < n_req; ++i) if (rg_all_valid[i] == 0u) { all_rgs_valid = false; break; }
        std::vector<uint64_t> h_valid;
        if (!all_rgs_valid) {
            h_valid.assign(static_cast<size_t>(valid_words), 0ULL);
            for (size_t i = 0u; i < n_req; ++i) {
                const uint32_t cnt = tz.row_count(rg_ids[i]);
                if (cnt == 0u) continue;
                CopyTzdbRgValidityBitsRange(rg_all_valid[i] ? nullptr : &rg_valids[i][0], cnt, rg_row_offs[i], h_valid, any_null);
            }
        }
        col_out = AllocateDeviceColumn(spec.logical_type, spec.dtype, total_rows, 0ULL, any_null, device_id);
        col_out.has_nulls = any_null; col_out.data.CopyFromHost(&h_vals[0], total_rows * elem_w);
        if (any_null) col_out.valid_bits.CopyFromHost(&h_valid[0], valid_words * sizeof(uint64_t));
        return true;
    }
    if (total_rows >= static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(uint32_t))) return false;
    std::vector<std::vector<uint32_t>> rg_offs(n_req);
    std::vector<std::vector<uint8_t>> rg_bytes(n_req);
    std::vector<std::vector<uint64_t>> rg_valids(n_req);
    auto decode_varchar = [&](size_t i) {
        if (failed.load(std::memory_order_acquire)) return;
        const uint32_t rg = rg_ids[i], cnt = tz.row_count(rg);
        if (cnt == 0u) return;
        const TzdbChunkDesc &cd = tz.chunk(spec.cidx, rg);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
            rg_offs[i].assign(static_cast<size_t>(cnt) + 1u, 0u);
            rg_valids[i].assign(static_cast<size_t>(BitmaskWordCount(cnt)), 0ULL);
            return;
        }
        std::string lerr;
        bool ok = false;
        if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
            ok = tz.DecodeVarcharRgCpu(spec.cidx, rg, rg_offs[i], rg_bytes[i], rg_valids[i], lerr, false, allow_inner_par);
        } else {
            if (cd.compressed_bytes > 0u &&
                (comp_offs[i] > comp_buf.size() || cd.compressed_bytes > comp_buf.size() - comp_offs[i])) {
                failed.store(true, std::memory_order_release);
                return;
            }
            const uint8_t *csrc = (cd.compressed_bytes > 0u) ? (&comp_buf[static_cast<size_t>(comp_offs[i])]) : nullptr;
            ok = DecodeTzdbVarcharChunkCpu(cd, csrc, rg_offs[i], rg_bytes[i], rg_valids[i], lerr, allow_inner_par);
        }
        if (!ok || rg_offs[i].size() < static_cast<size_t>(cnt) + 1u) failed.store(true, std::memory_order_release);
    };
    if (parallel_rgs) tzdb_detail::TzdbDecompPool().ParallelFor(n_req, decode_varchar);
    else for (size_t i = 0u; i < n_req; ++i) decode_varchar(i);
    if (failed.load(std::memory_order_acquire)) return false;
    std::vector<uint64_t> rg_byte_offs(n_req, 0ULL);
    uint64_t total_bytes = 0ULL;
    bool all_rgs_valid = true;
    for (size_t i = 0u; i < n_req; ++i) {
        rg_byte_offs[i] = total_bytes;
        const uint32_t cnt = tz.row_count(rg_ids[i]);
        if (cnt == 0u) continue;
        if (rg_bytes[i].size() > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - total_bytes) return false;
        total_bytes += rg_bytes[i].size();
        if (!rg_valids[i].empty()) all_rgs_valid = false;
    }
    std::vector<uint32_t> h_offs(static_cast<size_t>(total_rows) + 1u, 0u);
    std::vector<uint32_t> h_lens(static_cast<size_t>(total_rows), 0u);
    std::vector<uint8_t> h_bytes(static_cast<size_t>(total_bytes));
    auto stitch_varchar = [&](size_t i) {
        const uint32_t cnt = tz.row_count(rg_ids[i]);
        if (cnt == 0u) return;
        const uint64_t row_off = rg_row_offs[i];
        const uint32_t base_b = static_cast<uint32_t>(rg_byte_offs[i]);
        const std::vector<uint32_t> &ro = rg_offs[i];
        for (uint32_t r = 0u; r < cnt; ++r) {
            h_lens[static_cast<size_t>(row_off + r)] = ro[r + 1u] - ro[r];
            h_offs[static_cast<size_t>(row_off + r + 1u)] = base_b + ro[r + 1u];
        }
        if (!rg_bytes[i].empty()) {
            std::memcpy(&h_bytes[static_cast<size_t>(rg_byte_offs[i])], &rg_bytes[i][0], rg_bytes[i].size());
        }
    };
    if (parallel_rgs) tzdb_detail::TzdbDecompPool().ParallelFor(n_req, stitch_varchar);
    else for (size_t i = 0u; i < n_req; ++i) stitch_varchar(i);
    std::vector<uint64_t> h_valid;
    if (!all_rgs_valid) {
        h_valid.assign(static_cast<size_t>(valid_words), 0ULL);
        for (size_t i = 0u; i < n_req; ++i) {
            const uint32_t cnt = tz.row_count(rg_ids[i]);
            if (cnt == 0u) continue;
            CopyTzdbRgValidityBitsRange(rg_valids[i].empty() ? nullptr : &rg_valids[i][0], cnt, rg_row_offs[i], h_valid, any_null);
        }
    }
    col_out = AllocateDeviceColumn(spec.logical_type, TENZZA_DTYPE_VARCHAR, total_rows, total_bytes, any_null, device_id);
    col_out.has_nulls = any_null; col_out.byte_count = total_bytes;
    if (total_bytes > 0ULL) col_out.data.CopyFromHost(&h_bytes[0], total_bytes);
    col_out.offsets.CopyFromHost(&h_offs[0], (total_rows + 1ULL) * sizeof(uint32_t));
    col_out.lengths.CopyFromHost(&h_lens[0], total_rows * sizeof(uint32_t));
    if (any_null) col_out.valid_bits.CopyFromHost(&h_valid[0], valid_words * sizeof(uint64_t));
    return true;
}

} // namespace tenzza
} // namespace duckdb
