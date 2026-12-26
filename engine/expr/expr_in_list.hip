// SPDX-License-Identifier: Apache-2.0
// Pure native GPU GPU Extended Expression Operators:
//   1. `tenzza_expr_eval_in_list`: Large-list `col [NOT] IN (list_col)` with exact
//      SQL 3-valued NULL & DuckDB 1.3.0 total-order float (NaN == NaN, -0.0 == +0.0)
//      semantics across fixed-width, INT128, and FLAT/compressed VARCHAR columns.
//   2. `tenzza_expr_eval_strftime`: 2-pass GPU byte-synthesizing `STRFTIME(DATE|TIMESTAMP, fmt)`
//      producing FLAT VARCHAR with fail-closed specifier validation.
//   3. `tenzza_expr_eval_try_cast_varchar`: GPU `TRY_CAST(VARCHAR AS target)` supporting
//      FLAT, VARCHAR_NATIVE_REF (LocalDict/FSST/Uncomp/Flat), and VARCHAR_DICT_REF inputs
//      across integers, floats, bool, DATE, TIMESTAMP, and DECIMAL64.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "common/text_and_format/printf_and_cast_rules.hpp"
#include "expr/expr_bytecode_vm.hpp"
#include "expr/expr_interval_parse.hpp"
#define TENZZA_EXPR_FAST_ONLY_STRFTIME 1
#include "expr/expr_fast_kernels.hpp"
#include "expr/expr_varchar_cast_helpers.hpp"
#undef TENZZA_EXPR_FAST_ONLY_STRFTIME
#include "tenzza_expr_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/block_fsst_sym_cache.hpp"
#include "storage/column_store_internal.hpp"
#include "storage/vnative_dict_view.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::expr::ext {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddOverflow(size_t a, size_t b, size_t *out) {
    if (b > (std::numeric_limits<size_t>::max() - a)) return true;
    *out = a + b;
    return false;
}

inline bool AddAlignedBytes(size_t &total, size_t raw) {
    const size_t eff = (raw == 0u) ? kScratchAlign : raw;
    if (eff > std::numeric_limits<size_t>::max() - (kScratchAlign - 1u)) return false;
    return !AddOverflow(total, AlignUp(eff), &total);
}

inline bool AddAlignedCount(size_t &total, size_t count, size_t elem_size) {
    size_t raw = 0u;
    if (MulOverflow(count, elem_size, &raw)) return false;
    return AddAlignedBytes(total, raw);
}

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

inline int CachedDeviceCount() {
    static std::atomic<int> cached{0};
    int c = cached.load(std::memory_order_relaxed);
    if (c <= 0) {
        int n = 0;
        if (!HipFail(hipGetDeviceCount(&n)) && n > 0) {
            cached.store(n, std::memory_order_relaxed);
            c = n;
        }
    }
    return c;
}

inline int32_t ValidateDevice(int32_t device_id) {
    if (device_id < 0) return TENZZA_EXPR_ERR_INVALID_ARG;
    const int count = CachedDeviceCount();
    if (count <= 0 || device_id >= count) return TENZZA_EXPR_ERR_INVALID_ARG;
    int cur = -1;
    if (hipGetDevice(&cur) != hipSuccess || cur != device_id) {
        if (HipFail(hipSetDevice(device_id))) return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    return TENZZA_EXPR_OK;
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

using tenzza::runtime::DefaultStreamFence;

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;

    BumpAlloc(uint8_t *ptr, size_t capacity) : base(ptr), cap(capacity), off(0u) {}

    void *AllocBytes(size_t bytes) {
        const size_t aligned = AlignUp(bytes == 0u ? kScratchAlign : bytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }

    template <typename T>
    T *Alloc(size_t count) {
        size_t bytes = 0u;
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr : static_cast<T *>(AllocBytes(bytes));
    }
};

// Wave32/wave64-safe LSB-first validity bitmask packer (256 rows -> 4 uint64_t words).
// MUST be called uniformly by all threads in the block!
__device__ inline void PackBlockValidBits(uint8_t *s_valid, uint8_t valid_flag, uint64_t block_row,
                                          uint64_t total_rows, uint64_t *dst_valid) {
    if (dst_valid == nullptr) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid);
        if ((word_idx << 6u) < total_rows) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            for (uint32_t b = 0u; b < 64u; ++b) {
                if (s_valid[base + b] != 0u) word |= (1ULL << b);
            }
            dst_valid[word_idx] = word;
        }
    }
    __syncthreads();
}

// Unified device view over FLAT, VARCHAR_NATIVE_REF, and VARCHAR_DICT_REF string columns.
struct VarcharSrcDev {
    int32_t is_flex = 0; // 0 = FLAT, 1 = FlexStrColDev, 2 = VARCHAR_DICT_TRANSIENT
    const uint8_t *flat_data = nullptr;
    const uint32_t *flat_offsets = nullptr;
    const uint32_t *flat_lengths = nullptr;
    const uint64_t *flat_valid_bits = nullptr;
    uint64_t flat_byte_count = 0ULL;
    const uint32_t *tdict_codes = nullptr;
    const uint64_t *tdict_valid_bits = nullptr;
    const int32_t *tdict_indexed_row_ids = nullptr;
    uint32_t tdict_cardinality = 0u;
    tenzza::storage::internal::FlexStrColDev flex{};
};

struct VarcharDictInMeta {
    bool eligible = false;
    uint8_t is_global_dict = 0u;
    uint32_t total_entries = 0u;
    std::vector<uint32_t> h_seg_entry_base;
};

inline int32_t ResolveVarcharSrc(const TenzzaColumnView &v, int32_t device_id,
                                 std::vector<std::shared_ptr<void>> &pins, VarcharSrcDev &out,
                                 VarcharDictInMeta *dict_meta = nullptr,
                                 bool allow_transient_dict = false) {
    out = VarcharSrcDev{};
    if (dict_meta != nullptr) *dict_meta = VarcharDictInMeta{};
    if (v.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        if (v.row_count > 0ULL && (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        out.is_flex = 0;
        out.flat_data = static_cast<const uint8_t *>(v.d_data);
        out.flat_offsets = v.d_offs;
        out.flat_lengths = v.d_lens;
        out.flat_valid_bits = v.d_valid_bits;
        out.flat_byte_count = v.byte_count;
        return TENZZA_EXPR_OK;
    }
    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        if (v.row_count == 0ULL) {
            out.is_flex = 0;
            return TENZZA_EXPR_OK;
        }
        if (device_id != 0) return TENZZA_EXPR_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : v.row_count;
        TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry) return TENZZA_EXPR_ERR_INVALID_ARG;
        auto flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get());
        if (flex.kind == 0) return TENZZA_EXPR_ERR_UNSUPPORTED;
        if (dict_meta != nullptr) {
            if (flex.kind == 2 && entry->vdict) {
                const uint64_t ents = static_cast<uint64_t>(entry->vdict->num_unique) + 1ULL;
                if (ents > 0ULL && ents < v.row_count && ents <= (1ULL << 25)) {
                    dict_meta->eligible = true;
                    dict_meta->is_global_dict = 1u;
                    dict_meta->total_entries = static_cast<uint32_t>(ents);
                }
            } else if (flex.kind == 1 && entry->vnative && entry->vnative->num_segs > 0u &&
                       entry->vnative->h_segs.size() == entry->vnative->num_segs) {
                uint64_t total_ents = 0ULL;
                bool all_ld = true;
                for (const auto &seg : entry->vnative->h_segs) {
                    if (!tenzza::storage::IsDecodableDictSeg(
                            seg, entry->vnative->d_fsst_syms, entry->vnative->d_fsst_slens, true)) {
                        all_ld = false;
                        break;
                    }
                    total_ents += static_cast<uint64_t>(seg.num_entries);
                    if (total_ents > (1ULL << 25)) {
                        all_ld = false;
                        break;
                    }
                }
                if (all_ld && total_ents > 0ULL && total_ents < v.row_count) {
                    dict_meta->h_seg_entry_base.resize(entry->vnative->num_segs + 1u, 0u);
                    uint32_t acc = 0u;
                    for (uint32_t i = 0u; i < entry->vnative->num_segs; ++i) {
                        dict_meta->h_seg_entry_base[i] = acc;
                        acc += entry->vnative->h_segs[i].num_entries;
                    }
                    dict_meta->h_seg_entry_base[entry->vnative->num_segs] = acc;
                    dict_meta->eligible = true;
                    dict_meta->is_global_dict = 0u;
                    dict_meta->total_entries = acc;
                }
            }
        }
        pins.push_back(std::move(entry));
        out.is_flex = 1;
        out.flex = flex;
        return TENZZA_EXPR_OK;
    }
    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (v.row_count == 0ULL) {
            out.is_flex = 0;
            return TENZZA_EXPR_OK;
        }
        if (!v.d_dict_codes) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (v.dict_cardinality > 0u &&
            (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        out.is_flex = 2;
        out.flat_data = static_cast<const uint8_t *>(v.d_data);
        out.flat_offsets = v.d_offs;
        out.flat_lengths = v.d_lens;
        out.flat_valid_bits = v.d_valid_bits;
        out.flat_byte_count = v.byte_count;
        out.tdict_codes = v.d_dict_codes;
        out.tdict_valid_bits = v.d_dict_valid_bits;
        out.tdict_indexed_row_ids = v.d_indexed_row_ids;
        out.tdict_cardinality = v.dict_cardinality;
        if (allow_transient_dict && dict_meta != nullptr && v.dict_cardinality > 0u &&
            static_cast<uint64_t>(v.dict_cardinality) < v.row_count &&
            v.dict_cardinality <= (1u << 25u)) {
            dict_meta->eligible = true;
            dict_meta->is_global_dict = 2u;
            dict_meta->total_entries = v.dict_cardinality;
        }
        return TENZZA_EXPR_OK;
    }
    return TENZZA_EXPR_ERR_UNSUPPORTED;
}

__device__ __forceinline__ VarcharNativeRowSpan ReadVarcharSrcRowDev(
    const VarcharSrcDev &src, uint64_t row, const uint64_t *&sym_out, const uint8_t *&slen_out) {
    sym_out = nullptr;
    slen_out = nullptr;
    if (src.is_flex == 1) {
        return tenzza::storage::internal::ReadFlexStrRowDev(src.flex, row, sym_out, slen_out);
    }
    VarcharNativeRowSpan sp{};
    if (src.is_flex == 2) {
        uint64_t src_row = row;
        if (src.tdict_indexed_row_ids != nullptr) {
            const int32_t mapped = src.tdict_indexed_row_ids[row];
            if (mapped < 0) {
                sp.is_null = 1u;
                return sp;
            }
            src_row = static_cast<uint64_t>(mapped);
        }
        if (!tenzza::expr::BitmaskValid(src.flat_valid_bits, src_row)) {
            sp.is_null = 1u;
            return sp;
        }
        const uint32_t code = src.tdict_codes[src_row];
        if (code == 0xFFFFFFFFu || code >= src.tdict_cardinality ||
            !tenzza::expr::BitmaskValid(src.tdict_valid_bits, code)) {
            sp.is_null = 1u;
            return sp;
        }
        const uint32_t off = src.flat_offsets[code];
        const uint32_t len = (src.flat_lengths != nullptr)
                                 ? src.flat_lengths[code]
                                 : ((src.flat_offsets[code + 1u] >= off)
                                        ? (src.flat_offsets[code + 1u] - off)
                                        : 0u);
        sp.len = len;
        sp.ptr = (len > 0u && src.flat_data != nullptr) ? (src.flat_data + off) : nullptr;
        return sp;
    }
    if (!tenzza::expr::BitmaskValid(src.flat_valid_bits, row)) {
        sp.is_null = 1u;
        return sp;
    }
    const uint32_t off = src.flat_offsets[row];
    const uint32_t len = (src.flat_lengths != nullptr)
                             ? src.flat_lengths[row]
                             : ((src.flat_offsets[row + 1ULL] >= off)
                                    ? (src.flat_offsets[row + 1ULL] - off)
                                    : 0u);
    sp.len = len;
    sp.ptr = (len > 0u && src.flat_data != nullptr) ? (src.flat_data + off) : nullptr;
    return sp;
}

// Bit-exact hash matching VNativeRowHash64Dev for both flat and FSST strings.
__device__ __forceinline__ uint64_t HashFlatStr64Dev(const uint8_t *ptr, uint32_t len) {
    if (len == 0u) return 0xBF58476D1CE4E5B9ULL;
    return HashBytes64(ptr, 0u, len);
}

inline size_t NextPow2(size_t n) {
    size_t p = 64u;
    while (p < n && p < (std::numeric_limits<size_t>::max() >> 1u)) p <<= 1u;
    return p;
}

// ===========================================================================
// 1. Large-List `col [NOT] IN (list_col)` (Fixed, I128, & FLAT/Comp VARCHAR)
// ===========================================================================

__device__ __forceinline__ uint64_t EncodeInKey64(uint8_t dtype, uint64_t raw) {
    switch (dtype) {
    case TENZZA_DTYPE_BOOL:
        return (raw != 0ULL) ? 1ULL : 0ULL;
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        return raw ^ 0x8000000000000000ULL;
    case TENZZA_DTYPE_U8:
        return raw & 0xFFULL;
    case TENZZA_DTYPE_U16:
        return raw & 0xFFFFULL;
    case TENZZA_DTYPE_U32:
        return raw & 0xFFFFFFFFULL;
    case TENZZA_DTYPE_U64:
        return raw;
    case TENZZA_DTYPE_F32:
        return static_cast<uint64_t>(
            tenzza::runtime::semantics::FloatTotalOrderKey(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(raw))));
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::semantics::DoubleTotalOrderKey(tenzza::runtime::semantics::BitsToDouble(raw));
    default:
        return raw;
    }
}

__global__ __launch_bounds__(kBlockThreads) void FillConstBoolKernel(
    uint64_t row_count, uint8_t val, uint8_t valid_flag, uint8_t *dst_bool, uint64_t *dst_valid) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            dst_bool[row] = val;
            vf = valid_flag;
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
}

__global__ __launch_bounds__(kBlockThreads) void ExtractFixedListKeysKernel(
    tenzza::expr::ExprDeviceCol list_col, uint64_t list_count, uint64_t *d_keys_out,
    uint32_t *d_meta) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < list_count; i += stride) {
        uint64_t raw = 0ULL;
        bool valid = false;
        tenzza::expr::LoadScalar64FromCol(list_col, i, raw, valid);
        if (!valid) {
            atomicOr(&d_meta[0], 1u);
            continue;
        }
        const uint32_t pos = atomicAdd(&d_meta[1], 1u);
        d_keys_out[pos] = EncodeInKey64(list_col.dtype, raw);
    }
}

__device__ __forceinline__ bool BinarySearchU64(const uint64_t *sorted, uint32_t count,
                                                uint64_t target) {
    uint32_t lo = 0u;
    uint32_t hi = count;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint64_t v = sorted[mid];
        if (v < target) {
            lo = mid + 1u;
        } else if (v > target) {
            hi = mid;
        } else {
            return true;
        }
    }
    return false;
}

__global__ __launch_bounds__(kBlockThreads) void EvalFixedInListKernel(
    tenzza::expr::ExprDeviceCol col, uint64_t row_count, const uint64_t *d_sorted_keys,
    uint32_t num_keys, uint8_t eff_list_has_null, uint8_t is_not_in, uint8_t *dst_bool,
    uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            uint64_t raw = 0ULL;
            bool in_valid = false;
            tenzza::expr::LoadScalar64FromCol(col, row, raw, in_valid);
            if (!in_valid) {
                dst_bool[row] = 0u;
                vf = 0u;
                local_null = 1u;
            } else {
                const uint64_t k = EncodeInKey64(col.dtype, raw);
                const bool found = BinarySearchU64(d_sorted_keys, num_keys, k);
                if (found) {
                    dst_bool[row] = (is_not_in != 0u) ? 0u : 1u;
                    vf = 1u;
                } else if (eff_list_has_null != 0u) {
                    dst_bool[row] = 0u;
                    vf = 0u;
                    local_null = 1u;
                } else {
                    dst_bool[row] = (is_not_in != 0u) ? 1u : 0u;
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

__device__ __forceinline__ uint64_t HashI128Dev(TenzzaI128 v) {
    uint64_t h = v.lo ^ (static_cast<uint64_t>(v.hi) * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 30u;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27u;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31u);
}

__global__ __launch_bounds__(kBlockThreads) void BuildI128InHashKernel(
    const TenzzaI128 *list_data, const uint64_t *list_valid, uint64_t list_count,
    uint32_t *d_ht_idx, size_t cap_mask, uint32_t *d_meta) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < list_count; i += stride) {
        if (!tenzza::expr::BitmaskValid(list_valid, i)) {
            atomicOr(&d_meta[0], 1u);
            continue;
        }
        atomicAdd(&d_meta[1], 1u);
        const uint64_t h = HashI128Dev(list_data[i]);
        size_t slot = static_cast<size_t>(h) & cap_mask;
        const uint32_t tag = static_cast<uint32_t>(i + 1ULL);
        for (;;) {
            const uint32_t prev = atomicCAS(&d_ht_idx[slot], 0u, tag);
            if (prev == 0u) break;
            slot = (slot + 1u) & cap_mask;
        }
    }
}

__global__ __launch_bounds__(kBlockThreads) void EvalI128InListKernel(
    const TenzzaI128 *col_data, const uint64_t *col_valid, uint64_t row_count,
    const TenzzaI128 *list_data, const uint32_t *d_ht_idx, size_t cap_mask,
    uint8_t eff_list_has_null, uint8_t is_not_in, uint8_t *dst_bool, uint64_t *dst_valid,
    uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            if (!tenzza::expr::BitmaskValid(col_valid, row)) {
                dst_bool[row] = 0u;
                vf = 0u;
                local_null = 1u;
            } else {
                const TenzzaI128 v = col_data[row];
                const uint64_t h = HashI128Dev(v);
                size_t slot = static_cast<size_t>(h) & cap_mask;
                bool found = false;
                for (;;) {
                    const uint32_t tag = d_ht_idx[slot];
                    if (tag == 0u) break;
                    const TenzzaI128 cand = list_data[tag - 1u];
                    if (cand.lo == v.lo && cand.hi == v.hi) {
                        found = true;
                        break;
                    }
                    slot = (slot + 1u) & cap_mask;
                }
                if (found) {
                    dst_bool[row] = (is_not_in != 0u) ? 0u : 1u;
                    vf = 1u;
                } else if (eff_list_has_null != 0u) {
                    dst_bool[row] = 0u;
                    vf = 0u;
                    local_null = 1u;
                } else {
                    dst_bool[row] = (is_not_in != 0u) ? 1u : 0u;
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

__global__ __launch_bounds__(kBlockThreads) void BuildVarcharInHashKernel(
    const uint8_t *list_data, const uint32_t *list_offsets, const uint32_t *list_lengths,
    const uint64_t *list_valid, uint64_t list_count, uint32_t *d_ht_idx, uint64_t *d_ht_hash,
    size_t cap_mask, uint32_t *d_meta) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < list_count; i += stride) {
        if (!tenzza::expr::BitmaskValid(list_valid, i)) {
            atomicOr(&d_meta[0], 1u);
            continue;
        }
        atomicAdd(&d_meta[1], 1u);
        const uint32_t off = list_offsets[i];
        const uint32_t len = (list_lengths != nullptr)
                                 ? list_lengths[i]
                                 : ((list_offsets[i + 1ULL] >= off)
                                        ? (list_offsets[i + 1ULL] - off)
                                        : 0u);
        const uint8_t *p = (len > 0u && list_data != nullptr) ? (list_data + off) : nullptr;
        const uint64_t h = HashFlatStr64Dev(p, len);
        size_t slot = static_cast<size_t>(h) & cap_mask;
        const uint32_t tag = static_cast<uint32_t>(i + 1ULL);
        for (;;) {
            const uint32_t prev = atomicCAS(&d_ht_idx[slot], 0u, tag);
            if (prev == 0u) {
                d_ht_hash[slot] = h;
                break;
            }
            slot = (slot + 1u) & cap_mask;
        }
    }
}

__device__ __forceinline__ bool ProbeVarcharInHashDev(
    const VarcharNativeRowSpan &sp, const uint64_t *sym, const uint8_t *slen,
    const uint8_t *list_data, const uint32_t *list_offsets, const uint32_t *list_lengths,
    const uint32_t *d_ht_idx, const uint64_t *d_ht_hash, size_t cap_mask) {
    const uint64_t h = tenzza::storage::internal::VNativeRowHash64Dev(sp, sym, slen);
    size_t slot = static_cast<size_t>(h) & cap_mask;
    for (;;) {
        const uint32_t tag = d_ht_idx[slot];
        if (tag == 0u) return false;
        if (d_ht_hash[slot] == h) {
            const uint32_t lidx = tag - 1u;
            const uint32_t loff = list_offsets[lidx];
            const uint32_t llen = (list_lengths != nullptr)
                                      ? list_lengths[lidx]
                                      : ((list_offsets[lidx + 1u] >= loff)
                                             ? (list_offsets[lidx + 1u] - loff)
                                             : 0u);
            const uint8_t *lptr =
                (llen > 0u && list_data != nullptr) ? (list_data + loff) : nullptr;
            const bool eq =
                (sp.is_fsst != 0u)
                    ? FsstEqualsFlat(sp.ptr, 0u, sp.len, sym, slen, lptr, llen)
                    : ((sp.len == llen) &&
                       (llen == 0u ||
                        tenzza::storage::internal::BytesEqUnaligned(sp.ptr, lptr, llen)));
            if (eq) return true;
        }
        slot = (slot + 1u) & cap_mask;
    }
}

__global__ __launch_bounds__(kBlockThreads) void EvalDictEntriesInListKernel(
    VarcharSrcDev col_src, uint8_t dict_kind, uint32_t total_entries,
    const uint32_t *d_seg_entry_base, const uint8_t *list_data, const uint32_t *list_offsets,
    const uint32_t *list_lengths, const uint32_t *d_ht_idx, const uint64_t *d_ht_hash,
    size_t cap_mask, uint8_t *d_entry_res) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t eid64 = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         eid64 < static_cast<uint64_t>(total_entries); eid64 += stride) {
        const uint32_t eid = static_cast<uint32_t>(eid64);
        VarcharNativeRowSpan sp{};
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        if (dict_kind == 2u) {
            if (eid >= total_entries || !tenzza::expr::BitmaskValid(col_src.tdict_valid_bits, eid)) {
                sp.is_null = 1u;
            } else {
                const uint32_t off = col_src.flat_offsets[eid];
                sp.len = col_src.flat_lengths
                             ? col_src.flat_lengths[eid]
                             : ((col_src.flat_offsets[eid + 1u] >= off)
                                    ? (col_src.flat_offsets[eid + 1u] - off)
                                    : 0u);
                sp.ptr = (sp.len > 0u && col_src.flat_data) ? (col_src.flat_data + off) : nullptr;
            }
        } else if (dict_kind == 1u) {
            if (eid > 0u && eid <= col_src.flex.dict_num_unique) {
                sp.len = col_src.flex.d_dict_len[eid];
                sp.ptr = (sp.len > 0u) ? (col_src.flex.d_dict_bytes + col_src.flex.d_dict_off[eid]) : nullptr;
            }
        } else {
            uint32_t lo = 0u, hi = col_src.flex.vn.num_segs;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (d_seg_entry_base[mid] <= eid) lo = mid; else hi = mid;
            }
            const auto sv = tenzza::storage::VNativeDictSegView::FromColView(
                col_src.flex.vn, col_src.flex.vn.d_segs[lo]);
            sp = sv.ReadEntryRaw(eid - d_seg_entry_base[lo]);
            if (sp.is_fsst != 0u && sv.HasGlobalFsstTables()) { sym = sv.fsst_syms; slen = sv.fsst_slens; }
            else { sp.is_fsst = 0u; }
        }
        d_entry_res[eid] = (sp.is_null != 0u) ? 2u
            : (ProbeVarcharInHashDev(sp, sym, slen, list_data, list_offsets, list_lengths, d_ht_idx, d_ht_hash, cap_mask) ? 1u : 0u);
    }
}

__global__ __launch_bounds__(kBlockThreads) void BroadcastDictInListKernel(
    VarcharSrcDev col_src, uint8_t dict_kind, uint32_t total_entries,
    const uint32_t *d_seg_entry_base, const uint8_t *d_entry_res, uint64_t row_count,
    uint8_t eff_list_has_null, uint8_t is_not_in, uint8_t *dst_bool, uint64_t *dst_valid,
    uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint32_t s_seg_idx;
    __shared__ uint8_t s_seg_uniform;
    __shared__ tenzza::storage::internal::VarcharNativeSegDesc s_seg;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        if (dict_kind == 0u) {
            if (tid == 0u) {
                s_seg_uniform = 0u;
                uint32_t r_in = 0u;
                const uint32_t s0 = tenzza::storage::internal::FindVNativeSegDev(col_src.flex.vn, block_row, r_in);
                if (s0 != 0xFFFFFFFFu) {
                    const auto seg0 = col_src.flex.vn.d_segs[s0];
                    const uint64_t bend = (block_row + kBlockThreads < row_count) ? (block_row + kBlockThreads) : row_count;
                    if (bend <= seg0.row_start + static_cast<uint64_t>(seg0.row_count)) {
                        s_seg_idx = s0; s_seg = seg0; s_seg_uniform = 1u;
                    }
                }
            }
            __syncthreads();
        }
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            uint8_t res = 2u; // 2 = NULL, 1 = found, 0 = not found
            if (dict_kind == 2u) {
                uint64_t sr = row; bool ok_r = true;
                if (col_src.tdict_indexed_row_ids != nullptr) {
                    const int32_t m = col_src.tdict_indexed_row_ids[row];
                    if (m < 0) ok_r = false; else sr = static_cast<uint64_t>(m);
                }
                if (ok_r && tenzza::expr::BitmaskValid(col_src.flat_valid_bits, sr)) {
                    const uint32_t code = col_src.tdict_codes[sr];
                    if (code != 0xFFFFFFFFu && code < total_entries) res = d_entry_res[code];
                }
            } else if (dict_kind == 1u) {
                const uint32_t code = col_src.flex.d_dict_codes[row];
                if (code != 0xFFFFFFFFu) res = d_entry_res[(code < total_entries) ? code : 0u];
            } else {
                uint32_t sidx = 0xFFFFFFFFu, r_in = 0u;
                tenzza::storage::internal::VarcharNativeSegDesc seg{};
                if (s_seg_uniform != 0u) {
                    sidx = s_seg_idx; seg = s_seg; r_in = static_cast<uint32_t>(row - seg.row_start);
                } else {
                    sidx = tenzza::storage::internal::FindVNativeSegDev(col_src.flex.vn, row, r_in);
                    if (sidx != 0xFFFFFFFFu) seg = col_src.flex.vn.d_segs[sidx];
                }
                if (sidx != 0xFFFFFFFFu) {
                    const uint64_t *vw = (seg.valid_kind == TENZZA_VALID_BITMASK && col_src.flex.vn.d_valid_bits)
                        ? (col_src.flex.vn.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
                    if (tenzza::tl::ValidityBitIsValid(seg.valid_kind, vw, r_in)) {
                        const uint32_t code = tenzza::tl::UnpackBitpackedU32(
                            col_src.flex.vn.d_packed ? (col_src.flex.vn.d_packed + seg.packed_off) : nullptr, r_in, seg.bit_width);
                        if (code > 0u && code < seg.num_entries) res = d_entry_res[d_seg_entry_base[sidx] + code];
                    }
                }
            }
            if (res == 2u) {
                dst_bool[row] = 0u;
                local_null = 1u;
            } else if (res == 1u) {
                dst_bool[row] = (is_not_in != 0u) ? 0u : 1u;
                vf = 1u;
            } else if (eff_list_has_null != 0u) {
                dst_bool[row] = 0u;
                local_null = 1u;
            } else {
                dst_bool[row] = (is_not_in != 0u) ? 1u : 0u;
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

__global__ __launch_bounds__(kBlockThreads) void EvalVarcharInListKernel(
    VarcharSrcDev col, uint64_t row_count, const uint8_t *list_data, const uint32_t *list_offsets,
    const uint32_t *list_lengths, const uint32_t *d_ht_idx, const uint64_t *d_ht_hash,
    size_t cap_mask, uint8_t eff_list_has_null, uint8_t is_not_in, uint8_t *dst_bool,
    uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp = ReadVarcharSrcRowDev(col, row, sym, slen);
            if (sp.is_null != 0u) {
                dst_bool[row] = 0u;
                vf = 0u;
                local_null = 1u;
            } else {
                const bool found = ProbeVarcharInHashDev(sp, sym, slen, list_data, list_offsets,
                                                         list_lengths, d_ht_idx, d_ht_hash, cap_mask);
                if (found) {
                    dst_bool[row] = (is_not_in != 0u) ? 0u : 1u;
                    vf = 1u;
                } else if (eff_list_has_null != 0u) {
                    dst_bool[row] = 0u;
                    vf = 0u;
                    local_null = 1u;
                } else {
                    dst_bool[row] = (is_not_in != 0u) ? 1u : 0u;
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

int32_t DispatchEmptyInList(uint64_t row_count, uint8_t eff_list_has_null, uint8_t is_not_in,
                            TenzzaColumnView *dst_out, int32_t device_id) {
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
    if (!sc) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    const uint8_t val = (eff_list_has_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
    const uint8_t vf = (eff_list_has_null != 0u) ? 0u : 1u;
    FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
        row_count, val, vf, static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits);
    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    dst_out->row_count = row_count;
    dst_out->has_nulls = (eff_list_has_null != 0u) ? 1u : 0u;
    return TENZZA_EXPR_OK;
}

// ===========================================================================
// 2. GPU `STRFTIME(DATE|TIMESTAMP, fmt_utf8)` (kernels in expr_fast_kernels.hpp)
// ===========================================================================
using tenzza::expr::strftime::CompileStrftimeFormat;
using tenzza::expr::strftime::StrftimeConstWidthKernel;
using tenzza::expr::strftime::StrftimePass1Kernel;
using tenzza::expr::strftime::StrftimePass2Kernel;
using tenzza::expr::strftime::StrftimeProg;

// ===========================================================================
// 3. GPU `TRY_CAST(VARCHAR AS target)` (DuckDB 1.3.0 Parsing Semantics)
// ===========================================================================

__device__ __forceinline__ bool IsAsciiSpace(uint8_t c) {
    return c == static_cast<uint8_t>(' ') ||
           (c >= static_cast<uint8_t>(0x09u) && c <= static_cast<uint8_t>(0x0Du));
}

__device__ __forceinline__ bool IsAsciiDigit(uint8_t c) {
    return c >= static_cast<uint8_t>('0') && c <= static_cast<uint8_t>('9');
}

__device__ __forceinline__ uint8_t AsciiLower(uint8_t c) {
    return (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(c | 0x20u)
               : c;
}

__device__ __forceinline__ bool MatchCiLiteral(const uint8_t *s, uint32_t len, uint32_t pos,
                                               const char *lit, uint32_t lit_len) {
    if (pos + lit_len > len) return false;
    for (uint32_t i = 0u; i < lit_len; ++i) {
        if (AsciiLower(s[pos + i]) != static_cast<uint8_t>(lit[i])) return false;
    }
    return true;
}

// Exact DuckDB 1.3.0 TryCastStringBool(data, len, result, strict=false): no whitespace trimming.
__device__ inline bool ParseBoolDuckDB(const uint8_t *s, uint32_t len, uint64_t &out) {
    switch (len) {
    case 1u: {
        const uint8_t c = AsciiLower(s[0]);
        if (c == 't' || c == 'y' || c == '1') {
            out = 1ULL;
            return true;
        }
        if (c == 'f' || c == 'n' || c == '0') {
            out = 0ULL;
            return true;
        }
        return false;
    }
    case 2u:
        if (AsciiLower(s[0]) == 'n' && AsciiLower(s[1]) == 'o') {
            out = 0ULL;
            return true;
        }
        return false;
    case 3u:
        if (AsciiLower(s[0]) == 'y' && AsciiLower(s[1]) == 'e' && AsciiLower(s[2]) == 's') {
            out = 1ULL;
            return true;
        }
        return false;
    case 4u:
        if (MatchCiLiteral(s, len, 0u, "true", 4u)) {
            out = 1ULL;
            return true;
        }
        return false;
    case 5u:
        if (MatchCiLiteral(s, len, 0u, "false", 5u)) {
            out = 0ULL;
            return true;
        }
        return false;
    default:
        return false;
    }
}

// Shared exact decimal-digit-stream parser used by DECIMAL64 and integer decimal fallback.
// Parses [+-]? digits [._digits]* [eE [+-]? digits] (already trimmed).
__device__ inline __int128 Pow10I128Dev(uint32_t e) {
    __int128 p = 1;
    for (uint32_t i = 0u; i < e; ++i) p *= 10;
    return p;
}

__device__ inline bool ParseHugeint128DuckDB(const uint8_t *s, uint32_t len, TenzzaI128 &out) {
    uint32_t p = 0u;
    while (p < len && IsAsciiSpace(s[p])) ++p;
    if (p >= len) return false;
    const bool neg = (s[p] == static_cast<uint8_t>('-'));
    if (!neg && len - p >= 2u && s[p] == static_cast<uint8_t>('0') &&
        (AsciiLower(s[p + 1u]) == 'x' || AsciiLower(s[p + 1u]) == 'b')) return false;
    const uint32_t start = (neg || s[p] == static_cast<uint8_t>('+')) ? (p + 1u) : p;
    constexpr __int128 kI128Min = static_cast<__int128>(static_cast<unsigned __int128>(1) << 127u);
    constexpr __int128 kI128Max = ~kI128Min;
    __int128 res = 0, dec = 0; int64_t dec_int = 0LL; uint32_t dec_id = 0u, dec_td = 0u;
    auto flush_dec = [&]() -> bool {
        if (dec_id == 0u) return true;
        if (dec != 0) {
            if (dec_id > 38u) return false;
            const __int128 pw = Pow10I128Dev(dec_id);
            if (dec > kI128Max / pw) return false;
            dec *= pw;
            if (dec > kI128Max - static_cast<__int128>(dec_int)) return false;
            dec += static_cast<__int128>(dec_int);
        } else { dec = static_cast<__int128>(dec_int); }
        dec_td += dec_id; dec_int = 0LL; dec_id = 0u; return true;
    };
    auto on_fin = [&]() -> bool {
        if (!flush_dec()) return false;
        if (dec != 0 && dec_td != 0u) {
            while (dec_td > 38u) { dec /= Pow10I128Dev(38u); dec_td -= 38u; }
            dec /= Pow10I128Dev(dec_td - 1u);
            if (dec >= 5) {
                if (neg) { if (res == kI128Min) return false; --res; }
                else { if (res == kI128Max) return false; ++res; }
            }
        }
        out.lo = static_cast<uint64_t>(static_cast<unsigned __int128>(res));
        out.hi = static_cast<int64_t>(static_cast<unsigned __int128>(res) >> 64u);
        return true;
    };
    auto on_dig = [&](uint8_t d) -> bool {
        if (neg) { if (res < (kI128Min + d) / 10) return false; res = res * 10 - d; }
        else { if (res > (kI128Max - d) / 10) return false; res = res * 10 + d; }
        return true;
    };
    auto on_dec = [&](uint8_t d) -> bool {
        if (dec_int > (INT64_MAX - static_cast<int64_t>(d)) / 10LL && !flush_dec()) return false;
        dec_int = dec_int * 10LL + static_cast<int64_t>(d); ++dec_id;
        return true;
    };
    auto on_exp = [&](int16_t exp_val) -> bool {
        const int32_t e = static_cast<int32_t>(exp_val);
        if (e < -38) { res = 0; dec = 0; dec_int = 0LL; dec_id = 0u; dec_td = 0u; return on_fin(); }
        if (e < 0) {
            const __int128 pw = Pow10I128Dev(static_cast<uint32_t>(-e));
            __int128 rem = res % pw; res /= pw; if (rem < 0) rem = -rem;
            dec = rem; dec_td = static_cast<uint32_t>(-e); dec_int = 0LL; dec_id = 0u;
            return on_fin();
        }
        if (res != 0) {
            if (e > 38) return false;
            const __int128 pw = Pow10I128Dev(static_cast<uint32_t>(e));
            if (res < kI128Min / pw || res > kI128Max / pw) return false;
            res *= pw;
        }
        if (!flush_dec()) return false;
        if (dec == 0) return on_fin();
        const int32_t de = e - static_cast<int32_t>(dec_td);
        __int128 rem = 0;
        if (de < 0) {
            if (de < -38) return false;
            const __int128 pw = Pow10I128Dev(static_cast<uint32_t>(-de));
            rem = dec % pw; dec /= pw; dec_td -= static_cast<uint32_t>(e);
        } else {
            if (de > 38) return false;
            const __int128 pw = Pow10I128Dev(static_cast<uint32_t>(de));
            if (dec > kI128Max / pw) return false;
            dec *= pw; dec_td = 0u;
        }
        if (neg) { if (res < kI128Min + dec) return false; res -= dec; }
        else { if (res > kI128Max - dec) return false; res += dec; }
        dec = rem; return on_fin();
    };
    return tenzza::common::text::printf_cast::RunDuckDbIntCastLoop(s, len, start, on_dig, on_dec, on_exp, on_fin);
}

__device__ inline bool ParseDecimal128DuckDB(const uint8_t *s, uint32_t len, uint8_t width,
                                             uint8_t scale, TenzzaI128 &out) {
    uint32_t p = 0u;
    while (p < len && IsAsciiSpace(s[p])) ++p;
    if (p >= len) return false;
    const bool neg = (s[p] == static_cast<uint8_t>('-'));
    if (!neg && len - p >= 2u && s[p] == static_cast<uint8_t>('0') &&
        (AsciiLower(s[p + 1u]) == 'x' || AsciiLower(s[p + 1u]) == 'b')) return false;
    const uint32_t start = (neg || s[p] == static_cast<uint8_t>('+')) ? (p + 1u) : p;
    __int128 res = 0; const __int128 limit = Pow10I128Dev(width);
    uint8_t dig_cnt = 0u, dec_cnt = 0u, exc_dec = 0u, exp_type = 0u;
    bool round_set = false, should_round = false;
    auto on_dig = [&](uint8_t d) -> bool {
        if (res == 0 && d == 0u) return true;
        if (dig_cnt == static_cast<uint8_t>(width - scale)) return false;
        ++dig_cnt; res = neg ? (res * 10 - d) : (res * 10 + d); return true;
    };
    auto on_dec = [&](uint8_t d) -> bool {
        if (dec_cnt == scale && !round_set) { round_set = true; should_round = (d >= 5u); }
        if (static_cast<uint32_t>(dig_cnt) + static_cast<uint32_t>(dec_cnt) < 38u) {
            ++dec_cnt; res = neg ? (res * 10 - d) : (res * 10 + d);
        }
        return true;
    };
    auto on_fin = [&]() -> bool {
        if (exp_type != 1u && dec_cnt > scale) exc_dec = static_cast<uint8_t>(dec_cnt - scale);
        if (exc_dec != 0u) {
            bool rup = false;
            for (uint8_t i = 0u; i < exc_dec; ++i) { const __int128 m = res % 10; rup = neg ? (m <= -5) : (m >= 5); res /= 10; }
            if (exp_type == 1u && rup) res += neg ? -1 : 1;
            dec_cnt = scale;
        }
        if (exp_type == 0u && round_set && should_round) res += neg ? -1 : 1;
        for (uint8_t i = dec_cnt; i < scale; ++i) res *= 10;
        return neg ? (res > -limit) : (res < limit);
    };
    auto on_exp = [&](int16_t exp16) -> bool {
        int32_t e = static_cast<int32_t>(exp16), dex = (dec_cnt > scale) ? static_cast<int32_t>(dec_cnt - scale) : 0;
        if (e > 0) { exp_type = 1u; if (dex > e) { exc_dec = static_cast<uint8_t>(dex - e); e = 0; } else e -= dex; }
        else if (e < 0) exp_type = 2u;
        if (!on_fin()) return false;
        if (e < 0) {
            bool rup = false;
            for (int32_t i = 0; i < -e; ++i) { const __int128 m = res % 10; rup = neg ? (m <= -5) : (m >= 5); res /= 10; if (res == 0) break; }
            if (rup) res += neg ? -1 : 1;
        } else {
            for (int32_t i = 0; i < e && res != 0; ++i) {
                if (dig_cnt == static_cast<uint8_t>(width - scale) ||
                    (neg ? (res <= (-limit) / 10) : (res >= limit / 10))) return false;
                ++dig_cnt;
                res *= 10;
            }
        }
        return true;
    };
    if (!tenzza::common::text::printf_cast::RunDuckDbIntCastLoop(s, len, start, on_dig, on_dec, on_exp, on_fin)) return false;
    out.lo = static_cast<uint64_t>(static_cast<unsigned __int128>(res));
    out.hi = static_cast<int64_t>(static_cast<unsigned __int128>(res) >> 64u);
    return true;
}

__device__ inline bool ParseDoubleDigitDev(const uint8_t *s, uint32_t len, uint32_t &pos,
                                           int32_t &res) {
    if (pos >= len || !IsAsciiDigit(s[pos])) return false;
    res = static_cast<int32_t>(s[pos++] - static_cast<uint8_t>('0'));
    if (pos < len && IsAsciiDigit(s[pos])) {
        res = res * 10 + static_cast<int32_t>(s[pos++] - static_cast<uint8_t>('0'));
    }
    return true;
}

// Parses DuckDB 1.3.0 date prefix; sets `special_kind` (-1=-inf, +1=+inf, 2=epoch, 0=normal).
__device__ inline bool ParseDatePrefixDuckDB(const uint8_t *s, uint32_t len, uint32_t &pos,
                                             int32_t &days_out, int &special_kind) {
    pos = 0u;
    special_kind = 0;
    while (pos < len && IsAsciiSpace(s[pos])) ++pos;
    if (pos >= len) return false;

    bool yearneg = false;
    if (s[pos] == static_cast<uint8_t>('-')) {
        yearneg = true;
        ++pos;
        if (pos >= len) return false;
    }
    if (!IsAsciiDigit(s[pos])) {
        if (MatchCiLiteral(s, len, pos, "infinity", 8u)) {
            pos += 8u;
            special_kind = yearneg ? -1 : 1;
            days_out = yearneg ? -INT32_MAX : INT32_MAX;
        } else if (MatchCiLiteral(s, len, pos, "epoch", 5u)) {
            pos += 5u;
            special_kind = 2;
            days_out = 0;
        } else {
            return false;
        }
        while (pos < len && IsAsciiSpace(s[pos])) ++pos;
        return pos == len;
    }

    int64_t year = 0LL;
    while (pos < len && IsAsciiDigit(s[pos])) {
        if (year >= 100000000LL) return false;
        year = year * 10LL + static_cast<int64_t>(s[pos++] - static_cast<uint8_t>('0'));
    }
    if (yearneg) year = -year;
    if (pos >= len) return false;

    const uint8_t sep = s[pos++];
    if (sep != static_cast<uint8_t>('-') && sep != static_cast<uint8_t>('/') &&
        sep != static_cast<uint8_t>(' ') && sep != static_cast<uint8_t>('\\')) {
        return false;
    }
    int32_t month = 0;
    if (!ParseDoubleDigitDev(s, len, pos, month)) return false;
    if (pos >= len || s[pos++] != sep) return false;
    int32_t day = 0;
    if (!ParseDoubleDigitDev(s, len, pos, day)) return false;

    if (len - pos >= 5u && IsAsciiSpace(s[pos]) && s[pos + 1u] == static_cast<uint8_t>('(') &&
        AsciiLower(s[pos + 2u]) == 'b' && AsciiLower(s[pos + 3u]) == 'c' &&
        s[pos + 4u] == static_cast<uint8_t>(')')) {
        if (yearneg || year == 0LL) return false;
        year = -year + 1LL;
        pos += 5u;
    }
    if (pos < len && IsAsciiDigit(s[pos])) return false;

    return tenzza::runtime::semantics::MakeDateChecked(year, static_cast<int64_t>(month),
                                           static_cast<int64_t>(day), days_out);
}

__device__ inline bool ParseDateDuckDB(const uint8_t *s, uint32_t len, uint64_t &out) {
    uint32_t pos = 0u;
    int32_t days = 0;
    int special = 0;
    if (!ParseDatePrefixDuckDB(s, len, pos, days, special)) return false;
    out = static_cast<uint64_t>(static_cast<int64_t>(days));
    return true;
}

__device__ inline bool ParseClockDuckDB(const uint8_t *s, uint32_t len, uint32_t &pos, int64_t &time_us) {
    while (pos < len && IsAsciiSpace(s[pos])) ++pos;
    if (pos >= len || !IsAsciiDigit(s[pos])) return false;

    int64_t hh = 0LL;
    int32_t h_digs = 9;
    while (pos < len && IsAsciiDigit(s[pos])) {
        if (h_digs-- > 0) hh = hh * 10LL + static_cast<int64_t>(s[pos++] - static_cast<uint8_t>('0'));
        else return false;
    }
    if (pos >= len || s[pos++] != static_cast<uint8_t>(':')) return false;
    int32_t mm = 0, ss = 0;
    if (pos < len) {
        if (!ParseDoubleDigitDev(s, len, pos, mm) || mm < 0 || mm >= 60) return false;
    }
    if (pos < len) {
        if (s[pos++] != static_cast<uint8_t>(':')) return false;
        if (pos < len) {
            if (!ParseDoubleDigitDev(s, len, pos, ss) || ss < 0 || ss >= 60) return false;
        }
    }
    int64_t frac_us = 0LL;
    if (pos < len && s[pos] == static_cast<uint8_t>('.')) {
        ++pos;
        int64_t mult = 100000LL;
        while (pos < len && IsAsciiDigit(s[pos])) {
            if (mult > 0LL) frac_us += static_cast<int64_t>(s[pos] - static_cast<uint8_t>('0')) * mult;
            ++pos;
            mult /= 10LL;
        }
    }
    time_us = hh * 3600000000LL + static_cast<int64_t>(mm) * 60000000LL +
                            static_cast<int64_t>(ss) * 1000000LL + frac_us;
    return true;
}

__device__ inline bool ParseTimestampDuckDB(const uint8_t *s, uint32_t len, uint64_t &out,
                                            int32_t offset = 0, bool *unsupported = nullptr) {
    uint32_t pos = 0u;
    int32_t days = 0;
    int special = 0;
    if (!ParseDatePrefixDuckDB(s, len, pos, days, special)) return false;
    if (special != 0) {
        if (special == 1) out = static_cast<uint64_t>(INT64_MAX);
        else if (special == -1) out = static_cast<uint64_t>(-INT64_MAX);
        else out = static_cast<uint64_t>(-static_cast<int64_t>(offset) * 1000000LL);
        return true;
    }

    int64_t base_us = 0LL;
    if (!tenzza::runtime::semantics::CheckedMulI64(static_cast<int64_t>(days), tenzza::runtime::semantics::kMicrosPerDay,
                                       base_us)) {
        return false;
    }

    if (pos == len) {
        if (!tenzza::runtime::semantics::CheckedSubI64(base_us, static_cast<int64_t>(offset) * 1000000LL, base_us)) return false;
        if (base_us >= INT64_MAX || base_us <= -INT64_MAX) return false;
        out = static_cast<uint64_t>(base_us);
        return true;
    }

    // Mirror DuckDB 1.3.0 Timestamp::TryConvertTimestampTZ + Time::TryConvertInternal(strict=false)
    if (s[pos] == static_cast<uint8_t>(' ') || s[pos] == static_cast<uint8_t>('T')) ++pos;
    int64_t time_us = 0;
    if (!ParseClockDuckDB(s, len, pos, time_us)) return false;
    if (time_us > tenzza::runtime::semantics::kMicrosPerDay) return false;

    int64_t total_us = 0LL;
    if (!tenzza::runtime::semantics::CheckedAddI64(base_us, time_us, total_us)) return false;

    if (pos < len) {
        if (s[pos] == static_cast<uint8_t>('Z')) {
            ++pos;
            offset = 0;
        } else if (s[pos] == '+' || s[pos] == '-') {
            if (!tenzza::expr::vcast::ParseUtcOffsetDev(s, len, pos, offset)) return false;
        } else if (s[pos] == static_cast<uint8_t>(' ')) {
            ++pos;
            const uint32_t tz_start = pos;
            while (pos < len) {
                const uint8_t c = s[pos];
                const bool ok_c = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                  (c >= '0' && c <= '9') || c == '/' || c == '_' || c == '+' ||
                                  c == '-';
                if (!ok_c) break;
                ++pos;
            }
            const uint32_t tz_len = pos - tz_start;
            if (tz_len != 0u && !(tz_len == 3u && MatchCiLiteral(s, len, tz_start, "utc", 3u))) {
                while (pos < len && IsAsciiSpace(s[pos])) ++pos;
                if (unsupported && pos == len) *unsupported = true;
                return false;
            }
            if (tz_len) offset = 0;
        } else {
            return false;
        }
        while (pos < len && IsAsciiSpace(s[pos])) ++pos;
        if (pos != len) return false;
    }

    if (!tenzza::runtime::semantics::CheckedSubI64(total_us, static_cast<int64_t>(offset) * 1000000LL, total_us)) return false;
    if (total_us >= INT64_MAX || total_us <= -INT64_MAX) return false;
    out = static_cast<uint64_t>(total_us);
    return true;
}

__device__ inline bool ParseTimeTzDuckDB(const uint8_t *text, uint32_t len, int32_t offset, uint64_t &out) {
    uint32_t pos = 0;
    int64_t micros = 0;
    if (ParseClockDuckDB(text, len, pos, micros)) {
        while (pos < len && IsAsciiSpace(text[pos])) ++pos;
        if (pos < len && !tenzza::expr::vcast::ParseUtcOffsetDev(text, len, pos, offset)) return false;
    } else {
        uint64_t stamp = 0;
        if (!ParseTimestampDuckDB(text, len, stamp)) return false;
        const int64_t value = static_cast<int64_t>(stamp);
        if (value == INT64_MAX || value == -INT64_MAX) return false;
        constexpr int64_t day = tenzza::runtime::semantics::kMicrosPerDay;
        micros = value % day;
        if (micros < 0) micros += day;
    }
    constexpr int32_t max_offset = 16 * 3600 - 1;
    if (offset < -max_offset || offset > max_offset) return false;
    out = (static_cast<uint64_t>(micros) << 24u) | static_cast<uint64_t>(max_offset - offset);
    return true;
}

// Streaming FSST decode into a bounded 256-byte stack buffer (trimming leading spaces unless
// `preserve_ws` is set for BOOL). Sets `may_be_valid_ovf = true` iff non-whitespace payload
// exceeds `cap` AND its first byte could begin a valid >256-byte numeric/NaN(...) literal.
__device__ inline bool DecodeFsstForTryCast(const uint8_t *cbytes, uint32_t clen,
                                            const uint64_t *sym, const uint8_t *slen,
                                            bool preserve_ws, uint8_t *buf, uint32_t cap,
                                            uint32_t &out_len, bool &may_be_valid_ovf) {
    out_len = 0u;
    may_be_valid_ovf = false;
    bool skipping_lead = !preserve_ws;
    bool hit_cap = false;
    const uint32_t payload_cap = (!preserve_ws && cap > 1u) ? (cap - 1u) : cap;

    auto emit_byte = [&](uint8_t b) -> bool {
        if (skipping_lead) {
            if (IsAsciiSpace(b)) return true;
            skipping_lead = false;
        }
        if (!hit_cap) {
            if (out_len < payload_cap) {
                buf[out_len++] = b;
                return true;
            }
            hit_cap = true;
        }
        if (!preserve_ws && IsAsciiSpace(b)) {
            if (out_len == payload_cap && out_len < cap) {
                buf[out_len++] = static_cast<uint8_t>(' ');
            }
            return true;
        }
        if (!preserve_ws && out_len > 0u) {
            const uint32_t q = (buf[0] == '+' || buf[0] == '-') ? 1u : 0u;
            if (q + 4u <= out_len && AsciiLower(buf[q]) == 'n' && AsciiLower(buf[q + 1u]) == 'a' &&
                AsciiLower(buf[q + 2u]) == 'n' && buf[q + 3u] == '(') {
                may_be_valid_ovf = true;
            } else if (q < out_len && (IsAsciiDigit(buf[q]) || buf[q] == '.')) {
                bool ok_n = true;
                for (uint32_t k = q; k < out_len; ++k) {
                    const uint8_t ch = buf[k];
                    if (!(IsAsciiDigit(ch) || ch == '.' || ch == '_' || ch == '+' || ch == '-' ||
                          ch == 'e' || ch == 'E')) { ok_n = false; break; }
                }
                if (!ok_n && q + 200u <= out_len) {
                    ok_n = true;
                    for (uint32_t k = q; k < q + 200u; ++k) {
                        if (buf[k] != '0') { ok_n = false; break; }
                    }
                }
                may_be_valid_ovf = ok_n;
            }
        }
        return false;
    };

    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (!emit_byte(cbytes[i + 1u])) return false;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0u; k < L; ++k) {
                if (!emit_byte(static_cast<uint8_t>(w & 0xFFu))) return false;
                w >>= 8u;
            }
            i += 1u;
        }
    }
    return true;
}

__device__ inline bool EvalTryCastOneStr(const uint8_t *ptr, uint32_t len, int32_t target_kind,
                                         int32_t dec_width, int32_t dec_scale, uint8_t out_dtype,
                                         uint64_t &val_out) {
    if (len == 0u || ptr == nullptr) return false;
    switch (target_kind) {
    case TENZZA_TRYCAST_BOOL:
        return ParseBoolDuckDB(ptr, len, val_out);
    case TENZZA_TRYCAST_I8:
    case TENZZA_TRYCAST_I16:
    case TENZZA_TRYCAST_I32:
    case TENZZA_TRYCAST_I64:
    case TENZZA_TRYCAST_U8:
    case TENZZA_TRYCAST_U16:
    case TENZZA_TRYCAST_U32:
    case TENZZA_TRYCAST_U64:
        return tenzza::common::text::printf_cast::ParseIntDuckDB(ptr, len, out_dtype, val_out);
    case TENZZA_TRYCAST_F32:
        return tenzza::common::text::printf_cast::ParseFloatDuckDB(ptr, len, true, val_out);
    case TENZZA_TRYCAST_F64:
        return tenzza::common::text::printf_cast::ParseFloatDuckDB(ptr, len, false, val_out);
    case TENZZA_TRYCAST_DATE:
        return ParseDateDuckDB(ptr, len, val_out);
    case TENZZA_TRYCAST_TIMESTAMP:
        return ParseTimestampDuckDB(ptr, len, val_out);
    case TENZZA_TRYCAST_DECIMAL64:
        return tenzza::common::text::printf_cast::ParseDecimal64DuckDB(
            ptr, len, dec_width, dec_scale, out_dtype, val_out);
    default:
        return false;
    }
}

__device__ inline bool EvalTryCastRowSpanDev(const VarcharNativeRowSpan &sp,
                                             const uint64_t *sym, const uint8_t *slen,
                                             int32_t target_kind, int32_t dec_width,
                                             int32_t dec_scale, uint8_t out_dtype,
                                             uint8_t is_tstz, int32_t default_tz_off_sec,
                                             TenzzaI128 &out128, uint64_t &out64,
                                             bool &row_unsup, bool &row_fsst_ovf) {
    out128 = TenzzaI128{0ULL, 0LL};
    out64 = 0ULL;
    row_unsup = false;
    row_fsst_ovf = false;
    uint8_t dec_buf[256];
    const uint8_t *p = sp.ptr;
    uint32_t plen = sp.len;
    bool dec_ok = (plen > 0u);
    if (dec_ok && sp.is_fsst != 0u) {
        dec_ok = DecodeFsstForTryCast(sp.ptr, sp.len, sym, slen,
                                      target_kind == TENZZA_TRYCAST_BOOL || target_kind == kIntervalCastKind,
                                      dec_buf, sizeof(dec_buf),
                                      plen, row_fsst_ovf);
        if (!dec_ok && target_kind == kIntervalCastKind) row_fsst_ovf = true;
        p = dec_buf;
    }
    if (!dec_ok) return false;
    if (out_dtype == TENZZA_DTYPE_I128) {
        if (target_kind == kIntervalCastKind) return ParseIntervalDuckDB(p, plen, out128);
        if (dec_width > 0) {
            return ParseDecimal128DuckDB(p, plen, static_cast<uint8_t>(dec_width),
                                         static_cast<uint8_t>(dec_scale), out128);
        }
        return ParseHugeint128DuckDB(p, plen, out128);
    }
    if (is_tstz != 0u) {
        if (target_kind == 15) return ParseTimeTzDuckDB(p, plen, default_tz_off_sec, out64);
        return ParseTimestampDuckDB(p, plen, out64, default_tz_off_sec, &row_unsup);
    }
    return EvalTryCastOneStr(p, plen, target_kind, dec_width, dec_scale, out_dtype, out64);
}

__global__ __launch_bounds__(kBlockThreads) void EvalTryCastVarcharKernel(
    VarcharSrcDev src, uint64_t row_count, int32_t target_kind, int32_t dec_width,
    int32_t dec_scale, uint8_t out_dtype, uint8_t strict_mode, uint8_t is_tstz,
    int32_t default_tz_off_sec, const uint64_t *d_filter_bits, void *dst_data,
    uint64_t *dst_valid, uint32_t *d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;
    uint32_t local_parse_err = 0u;
    uint32_t local_unsup = 0u;
    uint32_t local_fsst_ovf = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) || tenzza::expr::BitmaskValid(d_filter_bits, row);
            if (!active) {
                if (out_dtype == TENZZA_DTYPE_I128) {
                    static_cast<TenzzaI128 *>(dst_data)[row] = TenzzaI128{0ULL, 0LL};
                } else {
                    tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, 0ULL);
                }
                local_null = 1u;
            } else {
                const uint64_t *sym = nullptr;
                const uint8_t *slen = nullptr;
                const VarcharNativeRowSpan sp = ReadVarcharSrcRowDev(src, row, sym, slen);
                if (sp.is_null != 0u) {
                    if (out_dtype == TENZZA_DTYPE_I128) {
                        static_cast<TenzzaI128 *>(dst_data)[row] = TenzzaI128{0ULL, 0LL};
                    } else {
                        tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, 0ULL);
                    }
                    local_null = 1u;
                } else {
                    TenzzaI128 out128{0ULL, 0LL};
                    uint64_t out64 = 0ULL;
                    bool row_unsup = false;
                    bool row_fsst_ovf = false;
                    const bool ok = EvalTryCastRowSpanDev(
                        sp, sym, slen, target_kind, dec_width, dec_scale, out_dtype, is_tstz,
                        default_tz_off_sec, out128, out64, row_unsup, row_fsst_ovf);
                    if (out_dtype == TENZZA_DTYPE_I128) {
                        static_cast<TenzzaI128 *>(dst_data)[row] =
                            ok ? out128 : TenzzaI128{0ULL, 0LL};
                    } else {
                        tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, ok ? out64 : 0ULL);
                    }
                    if (ok) {
                        vf = 1u;
                    } else {
                        local_null = 1u;
                        if (row_fsst_ovf) local_fsst_ovf = 1u;
                        if (row_unsup) local_unsup = 1u;
                        if (strict_mode != 0u && !row_fsst_ovf) local_parse_err = 1u;
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(&d_flags[0], 1u);
    const uint32_t err_mask = (local_parse_err != 0u ? 1u : 0u) | (local_unsup != 0u ? 2u : 0u) |
                              (local_fsst_ovf != 0u ? 4u : 0u);
    if (err_mask != 0u) atomicOr(&d_flags[1], err_mask);
}

__global__ __launch_bounds__(kBlockThreads) void TryCastPopcntMaskKernel(
    const uint64_t *__restrict__ d_mask, uint64_t nrows, unsigned long long *__restrict__ d_out) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t nw = (nrows + 63ULL) >> 6u;
    const uint64_t rem = nrows & 63ULL;
    const uint64_t last_m = (rem == 0ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
    uint64_t acc = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; w < nw; w += stride) {
        uint64_t word = d_mask[w];
        if (w + 1ULL == nw) word &= last_m;
        acc += static_cast<uint64_t>(__popcll(word));
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] > 0ULL) atomicAdd(d_out, static_cast<unsigned long long>(s_sum[0]));
}

__global__ __launch_bounds__(kBlockThreads) void EvalDictEntriesTryCastKernel(
    VarcharSrcDev src, uint8_t dict_kind, const uint32_t *__restrict__ d_seg_base,
    uint32_t total_entries, int32_t target_kind, int32_t dec_width, int32_t dec_scale,
    uint8_t out_dtype, uint8_t strict_mode, uint8_t is_tstz, int32_t default_tz_off_sec,
    void *__restrict__ d_entry_vals, uint8_t *__restrict__ d_entry_state) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint32_t s_seg_uniform;
    __shared__ uint32_t s_seg_base;
    __shared__ tenzza::storage::internal::VarcharNativeSegDesc s_seg_desc;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    const uint32_t tid = threadIdx.x;
    const uint32_t stride = gridDim.x * kBlockThreads;
    const bool check_vn = (dict_kind == 0u && src.flex.vn.num_segs > 0u);
    const uint32_t nsegs = check_vn ? src.flex.vn.num_segs : 0u;
    for (uint32_t br = blockIdx.x * kBlockThreads; br < total_entries; br += stride) {
        if (check_vn && src.flex.vn.d_fsst_syms != nullptr) {
            __syncthreads();
            if (tid == 0u) {
                uint32_t lo = 0u, hi = nsegs;
                while (lo + 1u < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    if (d_seg_base[mid] <= br) lo = mid;
                    else hi = mid;
                }
                const uint32_t bend = (br + kBlockThreads < total_entries) ? (br + kBlockThreads)
                                                                           : total_entries;
                const auto seg = src.flex.vn.d_segs[lo];
                if (bend <= d_seg_base[lo + 1u] && tenzza::storage::IsDictFsstSeg(seg) &&
                    seg.has_symtable) {
                    s_seg_uniform = 1u;
                    s_seg_base = d_seg_base[lo];
                    s_seg_desc = seg;
                } else {
                    s_seg_uniform = 0u;
                }
            }
            __syncthreads();
            if (s_seg_uniform != 0u) {
                s_fsst.Load(src.flex.vn.d_fsst_syms, src.flex.vn.d_fsst_slens,
                            s_seg_desc.fsst_seg_id, loaded_fsst_seg);
            }
        }
        const uint32_t eid = br + tid;
        if (eid >= total_entries) continue;
        VarcharNativeRowSpan sp{};
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        if (dict_kind == 1u) {
            if (eid > 0u) {
                sp.len = src.flex.d_dict_len[eid];
                sp.ptr = (sp.len > 0u) ? (src.flex.d_dict_bytes + src.flex.d_dict_off[eid])
                                       : nullptr;
            }
        } else if (dict_kind == 2u) {
            if (!tenzza::expr::BitmaskValid(src.tdict_valid_bits, eid)) {
                sp.is_null = 1u;
            } else {
                const uint32_t off = src.flat_offsets[eid];
                sp.len = src.flat_lengths ? src.flat_lengths[eid]
                                          : (src.flat_offsets[eid + 1u] - off);
                sp.ptr = (sp.len > 0u && src.flat_data) ? (src.flat_data + off) : nullptr;
            }
        } else if (check_vn && src.flex.vn.d_fsst_syms != nullptr && s_seg_uniform != 0u) {
            const uint32_t code = eid - s_seg_base;
            const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
                s_seg_desc, nullptr, src.flex.vn.d_idx, src.flex.vn.d_bytes, nullptr, nullptr,
                src.flex.vn.d_fsst_syms, src.flex.vn.d_fsst_slens);
            if (sv.IsNullCode(code)) {
                sp.is_null = 1u;
            } else {
                sp = sv.ReadEntryRaw(code);
                if (sp.is_fsst != 0u) {
                    sym = s_fsst.sym;
                    slen = s_fsst.slen;
                }
            }
        } else {
            uint32_t lo = 0u, hi = nsegs;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (d_seg_base[mid] <= eid) lo = mid;
                else hi = mid;
            }
            const uint32_t code = eid - d_seg_base[lo];
            const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
                src.flex.vn.d_segs[lo], nullptr, src.flex.vn.d_idx, src.flex.vn.d_bytes, nullptr,
                nullptr, src.flex.vn.d_fsst_syms, src.flex.vn.d_fsst_slens);
            if (sv.IsNullCode(code)) {
                sp.is_null = 1u;
            } else {
                sp = sv.ReadEntryRaw(code);
                if (sp.is_fsst != 0u) {
                    sym = sv.FsstSyms();
                    slen = sv.FsstSlens();
                }
            }
        }
        uint8_t state = 0u;
        TenzzaI128 out128{0ULL, 0LL};
        uint64_t out64 = 0ULL;
        if (sp.is_null == 0u) {
            bool row_unsup = false, row_fsst_ovf = false;
            const bool ok = EvalTryCastRowSpanDev(
                sp, sym, slen, target_kind, dec_width, dec_scale, out_dtype, is_tstz,
                default_tz_off_sec, out128, out64, row_unsup, row_fsst_ovf);
            if (ok) {
                state = 0x80u;
            } else {
                if (row_fsst_ovf) state |= 4u;
                if (row_unsup) state |= 2u;
                if (strict_mode != 0u && !row_fsst_ovf) state |= 1u;
            }
        }
        if (out_dtype == TENZZA_DTYPE_I128) {
            static_cast<TenzzaI128 *>(d_entry_vals)[eid] =
                ((state & 0x80u) != 0u) ? out128 : TenzzaI128{0ULL, 0LL};
        } else {
            static_cast<uint64_t *>(d_entry_vals)[eid] = ((state & 0x80u) != 0u) ? out64 : 0ULL;
        }
        d_entry_state[eid] = state;
    }
}

__device__ __forceinline__ uint32_t FindTryCastVnSegDev(
    const tenzza::storage::internal::VarcharNativeSegDesc *d_segs, uint32_t num_segs,
    uint64_t row) {
    uint32_t lo = 0u, hi = num_segs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint64_t rs = d_segs[mid].row_start;
        if (row < rs) hi = mid;
        else if (row >= rs + static_cast<uint64_t>(d_segs[mid].row_count)) lo = mid + 1u;
        else return mid;
    }
    return 0xFFFFFFFFu;
}

__global__ __launch_bounds__(kBlockThreads) void BroadcastDictTryCastKernel(
    VarcharSrcDev src, uint8_t dict_kind, const uint32_t *__restrict__ d_seg_base,
    uint32_t total_entries, const void *__restrict__ d_entry_vals,
    const uint8_t *__restrict__ d_entry_state, uint64_t row_count, uint8_t out_dtype,
    const uint64_t *__restrict__ d_filter_bits, void *__restrict__ dst_data,
    uint64_t *__restrict__ dst_valid, uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ tenzza::storage::internal::VarcharNativeSegDesc s_seg;
    __shared__ uint32_t s_seg_idx, s_seg_unif;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u, local_err = 0u;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (dict_kind == 0u) {
            __syncthreads();
            if (tid == 0u) {
                const uint64_t bend = (br + kBlockThreads < row_count) ? (br + kBlockThreads) : row_count;
                const uint32_t si = FindTryCastVnSegDev(src.flex.vn.d_segs, src.flex.vn.num_segs, br);
                if (si != 0xFFFFFFFFu &&
                    bend - 1ULL < src.flex.vn.d_segs[si].row_start +
                                      static_cast<uint64_t>(src.flex.vn.d_segs[si].row_count)) {
                    s_seg = src.flex.vn.d_segs[si]; s_seg_idx = si; s_seg_unif = 1u;
                } else { s_seg_unif = 0u; }
            }
            __syncthreads();
        }
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) || tenzza::expr::BitmaskValid(d_filter_bits, row);
            bool has_eid = false; uint32_t eid = 0u;
            if (active) {
                if (dict_kind == 1u) {
                    const uint32_t c = src.flex.d_dict_codes[row];
                    if (c != 0xFFFFFFFFu) { eid = (c < total_entries) ? c : 0u; has_eid = true; }
                } else if (dict_kind == 2u) {
                    uint64_t sr = row; bool ok_r = true;
                    if (src.tdict_indexed_row_ids != nullptr) {
                        const int32_t m = src.tdict_indexed_row_ids[row];
                        if (m < 0) ok_r = false; else sr = static_cast<uint64_t>(m);
                    }
                    if (ok_r && tenzza::expr::BitmaskValid(src.flat_valid_bits, sr)) {
                        const uint32_t c = src.tdict_codes[sr];
                        if (c != 0xFFFFFFFFu && c < total_entries &&
                            tenzza::expr::BitmaskValid(src.tdict_valid_bits, c)) {
                            eid = c; has_eid = true;
                        }
                    }
                } else {
                    const uint32_t si = (s_seg_unif != 0u) ? s_seg_idx
                        : FindTryCastVnSegDev(src.flex.vn.d_segs, src.flex.vn.num_segs, row);
                    if (si != 0xFFFFFFFFu) {
                        const auto seg = (s_seg_unif != 0u) ? s_seg : src.flex.vn.d_segs[si];
                        const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
                        const uint64_t *vw = (seg.valid_kind == TENZZA_VALID_BITMASK && src.flex.vn.d_valid_bits)
                            ? (src.flex.vn.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
                        if (tenzza::tl::ValidityBitIsValid(seg.valid_kind, vw, lr)) {
                            const uint8_t *pk = src.flex.vn.d_packed ? (src.flex.vn.d_packed + seg.packed_off) : nullptr;
                            const uint32_t c = tenzza::tl::UnpackBitpackedU32(pk, lr, seg.bit_width);
                            if (c != 0u && c < seg.num_entries) { eid = d_seg_base[si] + c; has_eid = true; }
                        }
                    }
                }
            }
            const uint8_t st = has_eid ? d_entry_state[eid] : 0u;
            if (has_eid) local_err |= static_cast<uint32_t>(st & 0x7Fu);
            const bool ok = has_eid && ((st & 0x80u) != 0u);
            if (out_dtype == TENZZA_DTYPE_I128) {
                static_cast<TenzzaI128 *>(dst_data)[row] =
                    ok ? static_cast<const TenzzaI128 *>(d_entry_vals)[eid] : TenzzaI128{0ULL, 0LL};
            } else {
                tenzza::expr::StoreScalar64ToCol(
                    dst_data, out_dtype, row,
                    ok ? static_cast<const uint64_t *>(d_entry_vals)[eid] : 0ULL);
            }
            if (ok) vf = 1u; else local_null = 1u;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(&d_flags[0], 1u);
    if (local_err != 0u) atomicOr(&d_flags[1], local_err);
}

} // namespace
} // namespace tenzza::expr::ext

// ===========================================================================
// Pure-C Exported Entrypoints
// ===========================================================================

extern "C" int32_t tenzza_expr_eval_in_list(const TenzzaColumnView *col,
                                             const TenzzaColumnView *list_col,
                                             uint8_t list_has_null, uint8_t is_not_in,
                                             TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::expr::ext;

    if (!col || !dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (dst_out->dtype != TENZZA_DTYPE_BOOL) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (!tenzza::expr::IsValidDType(static_cast<uint8_t>(col->dtype))) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    const uint64_t row_count = col->row_count;
    if (dst_out->row_count != 0ULL && dst_out->row_count != row_count) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (row_count > 0ULL && !dst_out->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;

    TenzzaColumnView list_flat_storage{};
    std::shared_ptr<TenzzaColumnView> list_flat_pin;
    if (list_col != nullptr) {
        if (list_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            if (list_col->dtype != col->dtype || list_col->dtype != TENZZA_DTYPE_VARCHAR) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            if (list_col->row_count > 0ULL) {
                const int32_t drc_list = ValidateDevice(device_id);
                if (drc_list != TENZZA_EXPR_OK) return drc_list;
                const int32_t mrc =
                    tenzza_dict_materialize_flat(list_col, &list_flat_storage, device_id);
                if (mrc != TENZZA_EXPR_OK) return mrc;
                list_flat_pin.reset(
                    new TenzzaColumnView(list_flat_storage),
                    [device_id](TenzzaColumnView *p) {
                        if (!p) return;
                        if (p->d_data) (void)tenzza_device_free(p->d_data, device_id);
                        if (p->d_offs) (void)tenzza_device_free(p->d_offs, device_id);
                        if (p->d_lens) (void)tenzza_device_free(p->d_lens, device_id);
                        if (p->d_valid_bits) (void)tenzza_device_free(p->d_valid_bits, device_id);
                        delete p;
                    });
                list_col = list_flat_pin.get();
            } else {
                list_flat_storage = TenzzaColumnView{};
                list_flat_storage.dtype = TENZZA_DTYPE_VARCHAR;
                list_flat_storage.storage_kind = TENZZA_STORAGE_FLAT;
                list_col = &list_flat_storage;
            }
        }
        if (list_col->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;
        if (list_col->dtype != col->dtype) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (list_col->row_count > 0ULL) {
            if (list_col->dtype == TENZZA_DTYPE_VARCHAR) {
                if (!list_col->d_offs || (list_col->byte_count > 0ULL && !list_col->d_data)) {
                    return TENZZA_EXPR_ERR_INVALID_ARG;
                }
            } else if (!list_col->d_data) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
        }
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_EXPR_OK) return dev_rc;

    if (row_count == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        return TENZZA_EXPR_OK;
    }

    const uint64_t list_count = (list_col != nullptr) ? list_col->row_count : 0ULL;
    if (list_count == 0ULL) {
        return DispatchEmptyInList(row_count, list_has_null != 0u ? 1u : 0u, is_not_in, dst_out,
                                   device_id);
    }
    if (list_count >= kMaxU32) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;

    // --- Path C: VARCHAR IN / NOT IN ---
    if (col->dtype == TENZZA_DTYPE_VARCHAR) {
        std::vector<std::shared_ptr<void>> pins;
        VarcharSrcDev col_src{};
        VarcharDictInMeta dict_meta{};
        const int32_t rrc = ResolveVarcharSrc(*col, device_id, pins, col_src, &dict_meta, true);
        if (rrc != TENZZA_EXPR_OK) return rrc;

        size_t cap_min = 0u;
        if (MulOverflow(static_cast<size_t>(list_count), 2u, &cap_min)) {
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        const size_t cap = NextPow2(cap_min);
        size_t need = 0u;
        if (!AddAlignedCount(need, cap, sizeof(uint32_t)) ||
            !AddAlignedCount(need, cap, sizeof(uint64_t)) ||
            !AddAlignedBytes(need, sizeof(uint32_t) * 4u) ||
            (dict_meta.eligible &&
             (!AddAlignedCount(need, dict_meta.total_entries, sizeof(uint8_t)) ||
              (!dict_meta.is_global_dict &&
               !AddAlignedCount(need, dict_meta.h_seg_entry_base.size(), sizeof(uint32_t)))))) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }

        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_ht_idx = ba.Alloc<uint32_t>(cap);
        uint64_t *d_ht_hash = ba.Alloc<uint64_t>(cap);
        uint32_t *d_meta = ba.Alloc<uint32_t>(4u);
        uint8_t *d_entry_res = dict_meta.eligible ? ba.Alloc<uint8_t>(dict_meta.total_entries) : nullptr;
        uint32_t *d_seg_base = (dict_meta.eligible && !dict_meta.is_global_dict)
                                   ? ba.Alloc<uint32_t>(dict_meta.h_seg_entry_base.size())
                                   : nullptr;
        if (!d_ht_idx || !d_ht_hash || !d_meta || (dict_meta.eligible && !d_entry_res) ||
            (dict_meta.eligible && !dict_meta.is_global_dict && !d_seg_base)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }

        if (HipFail(hipMemsetAsync(d_ht_idx, 0, cap * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_meta, 0, sizeof(uint32_t) * 4u, stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }

        BuildVarcharInHashKernel<<<GridBlocksFor(list_count), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(list_col->d_data), list_col->d_offs, list_col->d_lens,
            list_col->d_valid_bits, list_count, d_ht_idx, d_ht_hash, cap - 1u, d_meta);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        auto *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        const uint8_t eff_null = (list_has_null != 0u || h_meta[0] != 0u) ? 1u : 0u;
        const uint32_t num_non_null = h_meta[1];
        if (num_non_null == 0u) {
            const uint8_t val = (eff_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
            const uint8_t vf = (eff_null != 0u) ? 0u : 1u;
            FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                row_count, val, vf, static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits);
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            dst_out->row_count = row_count;
            dst_out->has_nulls = eff_null;
            return TENZZA_EXPR_OK;
        }

        if (dict_meta.eligible) {
            if (d_seg_base != nullptr &&
                HipFail(hipMemcpyAsync(d_seg_base, dict_meta.h_seg_entry_base.data(),
                                       dict_meta.h_seg_entry_base.size() * sizeof(uint32_t),
                                       hipMemcpyHostToDevice, stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            EvalDictEntriesInListKernel<<<GridBlocksFor(dict_meta.total_entries), kBlockThreads, 0,
                                          stream>>>(
                col_src, dict_meta.is_global_dict, dict_meta.total_entries, d_seg_base,
                static_cast<const uint8_t *>(list_col->d_data), list_col->d_offs, list_col->d_lens,
                d_ht_idx, d_ht_hash, cap - 1u, d_entry_res);
            BroadcastDictInListKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                col_src, dict_meta.is_global_dict, dict_meta.total_entries, d_seg_base, d_entry_res,
                row_count, eff_null, is_not_in, static_cast<uint8_t *>(dst_out->d_data),
                dst_out->d_valid_bits, &d_meta[2]);
        } else {
            EvalVarcharInListKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                col_src, row_count, static_cast<const uint8_t *>(list_col->d_data), list_col->d_offs,
                list_col->d_lens, d_ht_idx, d_ht_hash, cap - 1u, eff_null, is_not_in,
                static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits, &d_meta[2]);
        }
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        if (HipFail(hipMemcpyAsync(&h_meta[2], &d_meta[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        dst_out->row_count = row_count;
        dst_out->has_nulls = (h_meta[2] != 0u) ? 1u : 0u;
        return TENZZA_EXPR_OK;
    }

    // --- Path B: I128 IN / NOT IN ---
    if (col->dtype == TENZZA_DTYPE_I128) {
        if (col->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;
        if (!col->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;

        size_t cap_min = 0u;
        if (MulOverflow(static_cast<size_t>(list_count), 2u, &cap_min)) {
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        const size_t cap = NextPow2(cap_min);
        size_t need = 0u;
        if (!AddAlignedCount(need, cap, sizeof(uint32_t)) ||
            !AddAlignedBytes(need, sizeof(uint32_t) * 4u)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }

        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_ht_idx = ba.Alloc<uint32_t>(cap);
        uint32_t *d_meta = ba.Alloc<uint32_t>(4u);
        if (!d_ht_idx || !d_meta) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_ht_idx, 0, cap * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_meta, 0, sizeof(uint32_t) * 4u, stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }

        BuildI128InHashKernel<<<GridBlocksFor(list_count), kBlockThreads, 0, stream>>>(
            static_cast<const TenzzaI128 *>(list_col->d_data), list_col->d_valid_bits, list_count,
            d_ht_idx, cap - 1u, d_meta);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        auto *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        const uint8_t eff_null = (list_has_null != 0u || h_meta[0] != 0u) ? 1u : 0u;
        if (h_meta[1] == 0u) {
            const uint8_t val = (eff_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
            const uint8_t vf = (eff_null != 0u) ? 0u : 1u;
            FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                row_count, val, vf, static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits);
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            dst_out->row_count = row_count;
            dst_out->has_nulls = eff_null;
            return TENZZA_EXPR_OK;
        }

        EvalI128InListKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
            static_cast<const TenzzaI128 *>(col->d_data), col->d_valid_bits, row_count,
            static_cast<const TenzzaI128 *>(list_col->d_data), d_ht_idx, cap - 1u, eff_null,
            is_not_in, static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits, &d_meta[2]);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        if (HipFail(hipMemcpyAsync(&h_meta[2], &d_meta[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        dst_out->row_count = row_count;
        dst_out->has_nulls = (h_meta[2] != 0u) ? 1u : 0u;
        return TENZZA_EXPR_OK;
    }

    // --- Path A: Fixed-width 64-bit types (BOOL, I8..I64, U8..U64, F32, F64) ---
    std::vector<std::shared_ptr<void>> pins;
    tenzza::expr::ExprDeviceCol col_dc{};
    const int32_t rrc = tenzza::expr::ResolveDeviceCol(*col, row_count, device_id, pins, col_dc);
    if (rrc != TENZZA_EXPR_OK) return rrc;
    if (col->storage_kind == TENZZA_STORAGE_FLAT && !col->d_data) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    const tenzza::expr::ExprDeviceCol list_dc = tenzza::expr::MakeDeviceCol(*list_col);

    size_t sort_temp = 0u;
    if (HipFail(tenzza::runtime::prim::RadixSortKeys(nullptr, sort_temp,
                                             static_cast<const uint64_t *>(nullptr),
                                             static_cast<uint64_t *>(nullptr),
                                             static_cast<size_t>(list_count), false, nullptr))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    const size_t sort_temp_alloc = AlignUp(sort_temp == 0u ? kScratchAlign : sort_temp);

    size_t need = 0u;
    if (!AddAlignedCount(need, static_cast<size_t>(list_count), sizeof(uint64_t)) ||
        !AddAlignedCount(need, static_cast<size_t>(list_count), sizeof(uint64_t)) ||
        !AddAlignedBytes(need, sort_temp_alloc) ||
        !AddAlignedBytes(need, sizeof(uint32_t) * 4u)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint64_t *d_raw_keys = ba.Alloc<uint64_t>(static_cast<size_t>(list_count));
    uint64_t *d_sorted_keys = ba.Alloc<uint64_t>(static_cast<size_t>(list_count));
    void *d_sort_temp = ba.AllocBytes(sort_temp_alloc);
    uint32_t *d_meta = ba.Alloc<uint32_t>(4u);
    if (!d_raw_keys || !d_sorted_keys || !d_sort_temp || !d_meta) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(uint32_t) * 4u, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    ExtractFixedListKeysKernel<<<GridBlocksFor(list_count), kBlockThreads, 0, stream>>>(
        list_dc, list_count, d_raw_keys, d_meta);
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    auto *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const uint8_t eff_null = (list_has_null != 0u || h_meta[0] != 0u) ? 1u : 0u;
    const uint32_t num_non_null = h_meta[1];
    if (num_non_null == 0u) {
        const uint8_t val = (eff_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
        const uint8_t vf = (eff_null != 0u) ? 0u : 1u;
        FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
            row_count, val, vf, static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits);
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        dst_out->row_count = row_count;
        dst_out->has_nulls = eff_null;
        return TENZZA_EXPR_OK;
    }

    size_t exec_temp = sort_temp_alloc;
    if (HipFail(tenzza::runtime::prim::RadixSortKeys(d_sort_temp, exec_temp, d_raw_keys, d_sorted_keys,
                                             static_cast<size_t>(num_non_null), false, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    EvalFixedInListKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
        col_dc, row_count, d_sorted_keys, num_non_null, eff_null, is_not_in,
        static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits, &d_meta[2]);
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    if (HipFail(hipMemcpyAsync(&h_meta[2], &d_meta[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    dst_out->row_count = row_count;
    dst_out->has_nulls = (h_meta[2] != 0u) ? 1u : 0u;
    return TENZZA_EXPR_OK;
}

extern "C" int32_t tenzza_expr_eval_strftime(const TenzzaColumnView *temporal_col,
                                              const char *fmt_utf8, uint32_t fmt_len,
                                              TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::expr::ext;

    if (!temporal_col || !dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (temporal_col->dtype != TENZZA_DTYPE_I32 && temporal_col->dtype != TENZZA_DTYPE_I64) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (dst_out->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;

    StrftimeProg fmt_prog{};
    if (!CompileStrftimeFormat(fmt_utf8, fmt_len, fmt_prog)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (temporal_col->_reserved_m2 != 0ULL) {
        const uint64_t meta = temporal_col->_reserved_m2;
        fmt_prog.temporal_kind = static_cast<uint8_t>(meta & 0x0Fu);
        const bool has_tz = ((meta & 0x10ULL) != 0ULL);
        if (has_tz) {
            const uint16_t enc = static_cast<uint16_t>((meta >> 8u) & 0xFFFFu);
            const int32_t off_min = (enc == 0u) ? 0 : (static_cast<int32_t>(enc) - 1000);
            fmt_prog.tz_offset_secs = off_min * 60;
            const uint8_t tz_id = static_cast<uint8_t>((meta >> 24u) & 0xFFu);
            static const char *kTzNames[] = {
                "", "UTC", "GMT", "Etc/UTC", "Etc/GMT", "Asia/Shanghai", "Asia/Tokyo",
                "Asia/Singapore", "Asia/Kolkata", "Asia/Hong_Kong", "Asia/Seoul",
                "Asia/Taipei", "Asia/Dubai", "Asia/Bangkok"
            };
            if (tz_id < sizeof(kTzNames) / sizeof(kTzNames[0])) {
                const char *nm = kTzNames[tz_id];
                const size_t nlen = std::strlen(nm);
                if (nlen < sizeof(fmt_prog.tz_name)) {
                    std::memcpy(fmt_prog.tz_name, nm, nlen);
                    fmt_prog.tz_name_len = static_cast<uint8_t>(nlen);
                }
            }
        }
        if (fmt_prog.temporal_kind != 0u || has_tz) {
            fmt_prog.const_width = 0u;
        }
    }

    const uint64_t rows = temporal_col->row_count;
    if (dst_out->row_count != 0ULL && dst_out->row_count != rows) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (rows > 0ULL && !dst_out->d_offs) return TENZZA_EXPR_ERR_INVALID_ARG;

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_EXPR_OK) return dev_rc;

    if (rows == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->byte_count = 0ULL;
        dst_out->has_nulls = 0u;
        if (dst_out->d_offs != nullptr) {
            if (HipFail(hipMemset(dst_out->d_offs, 0, sizeof(uint32_t)))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
        }
        return TENZZA_EXPR_OK;
    }
    if (rows >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }

    std::vector<std::shared_ptr<void>> pins;
    tenzza::expr::ExprDeviceCol col_dc{};
    const int32_t rrc = tenzza::expr::ResolveDeviceCol(*temporal_col, rows, device_id, pins, col_dc);
    if (rrc != TENZZA_EXPR_OK) return rrc;
    if (temporal_col->storage_kind == TENZZA_STORAGE_FLAT && !temporal_col->d_data) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }

    const uint32_t grid = GridBlocksFor(rows);
    if (fmt_prog.const_width > 0u && dst_out->d_data != nullptr &&
        rows <= kMaxU32 / static_cast<uint64_t>(fmt_prog.const_width)) {
        const uint64_t fixed_bytes = rows * static_cast<uint64_t>(fmt_prog.const_width);
        if (fixed_bytes <= dst_out->byte_count) {
            DefaultStreamFence fence_cw;
            auto sc_cw = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                              kScratchAlign, device_id);
            if (sc_cw && sc_cw.Ensure(kScratchAlign, 64u, device_id)) {
                hipStream_t stream_cw = sc_cw.stream();
                if (fence_cw.Wait(stream_cw)) {
                    BumpAlloc ba_cw(sc_cw.d_base(), sc_cw.d_cap());
                    uint32_t *d_fb = ba_cw.Alloc<uint32_t>(2u);
                    if (d_fb && !HipFail(hipMemsetAsync(d_fb, 0, sizeof(uint32_t), stream_cw))) {
                        StrftimeConstWidthKernel<<<grid, kBlockThreads, 0, stream_cw>>>(
                            col_dc, fmt_prog, rows, dst_out->d_offs, dst_out->d_lens,
                            dst_out->d_valid_bits, static_cast<uint8_t *>(dst_out->d_data), d_fb);
                        auto *h_fb = reinterpret_cast<uint32_t *>(sc_cw.h_meta());
                        if (!HipFail(hipGetLastError()) &&
                            !HipFail(hipMemcpyAsync(h_fb, d_fb, sizeof(uint32_t),
                                                    hipMemcpyDeviceToHost, stream_cw)) &&
                            !HipFail(hipStreamSynchronize(stream_cw)) && *h_fb == 0u) {
                            dst_out->row_count = rows;
                            dst_out->byte_count = fixed_bytes;
                            dst_out->has_nulls = 0u;
                            return TENZZA_EXPR_OK;
                        }
                    }
                }
            }
        }
    }

    const size_t scan_count = static_cast<size_t>(rows) + 1u;
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_temp,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    const size_t scan_temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);

    size_t need = 0u;
    if (!AddAlignedCount(need, scan_count, sizeof(uint32_t)) ||
        !AddAlignedBytes(need, scan_temp_alloc) || !AddAlignedBytes(need, sizeof(uint32_t) * 2u) ||
        !AddAlignedBytes(need, sizeof(unsigned long long))) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_lens = ba.Alloc<uint32_t>(scan_count);
    void *d_scan_temp = ba.AllocBytes(scan_temp_alloc);
    uint32_t *d_any_null = ba.Alloc<uint32_t>(2u);
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    if (!d_lens || !d_scan_temp || !d_any_null || !d_total_bytes) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    StrftimePass1Kernel<<<grid, kBlockThreads, 0, stream>>>(
        col_dc, fmt_prog, rows, d_lens, dst_out->d_lens, dst_out->d_valid_bits, d_any_null,
        d_total_bytes);
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    struct StrftimeMetaHost {
        uint32_t any_null;
        uint32_t _pad;
        unsigned long long total_bytes;
    };
    auto *h_meta = reinterpret_cast<StrftimeMetaHost *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(&h_meta->any_null, d_any_null, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(&h_meta->total_bytes, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const uint64_t total_bytes = static_cast<uint64_t>(h_meta->total_bytes);
    if (total_bytes > kMaxU32) {
        dst_out->byte_count = total_bytes;
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }
    if (total_bytes > dst_out->byte_count || (total_bytes > 0ULL && dst_out->d_data == nullptr)) {
        dst_out->byte_count = total_bytes;
        return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
    }

    size_t exec_temp = scan_temp_alloc;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_temp, exec_temp, d_lens, dst_out->d_offs,
                                            scan_count, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (total_bytes > 0ULL) {
        StrftimePass2Kernel<<<grid, kBlockThreads, 0, stream>>>(
            col_dc, fmt_prog, rows, dst_out->d_offs, static_cast<uint8_t *>(dst_out->d_data));
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    dst_out->row_count = rows;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = (h_meta->any_null != 0u) ? 1u : 0u;
    return TENZZA_EXPR_OK;
}

extern "C" int32_t tenzza_expr_eval_try_cast_varchar(const TenzzaColumnView *str_col,
                                                      int32_t dst_dtype, int32_t decimal_width,
                                                      int32_t decimal_scale,
                                                      TenzzaColumnView *dst_out,
                                                      int32_t device_id) {
    using namespace tenzza::expr::ext;

    if (!str_col || !dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (str_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;

    const uint8_t strict_mode = ((dst_dtype & 0x100) != 0) ? 1u : 0u;
    const uint8_t is_tstz = ((dst_dtype & 0x200) != 0) ? 1u : 0u;
    const int32_t eff_kind = dst_dtype & 0xFF;
    int32_t default_tz_off_sec = 0;

    switch (eff_kind) {
    case TENZZA_TRYCAST_I8:
    case TENZZA_TRYCAST_I16:
    case TENZZA_TRYCAST_I32:
    case TENZZA_TRYCAST_I64:
    case TENZZA_TRYCAST_U8:
    case TENZZA_TRYCAST_U16:
    case TENZZA_TRYCAST_U32:
    case TENZZA_TRYCAST_U64:
    case TENZZA_TRYCAST_F32:
    case TENZZA_TRYCAST_F64:
    case TENZZA_TRYCAST_BOOL:
        if (dst_out->dtype != eff_kind) return TENZZA_EXPR_ERR_INVALID_ARG;
        break;
    case kIntervalCastKind:
        if (dst_out->dtype != TENZZA_DTYPE_I128 || is_tstz || decimal_width || decimal_scale)
            return TENZZA_EXPR_ERR_INVALID_ARG;
        break;
    case 14: /* Extended TRYCAST I128 (HUGEINT / DECIMAL128; avoids collision with TIMESTAMP=12) */
        if (dst_out->dtype != TENZZA_DTYPE_I128) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (decimal_width != 0 &&
            (decimal_width < 1 || decimal_width > 38 || decimal_scale < 0 ||
             decimal_scale > decimal_width)) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        break;
    case TENZZA_TRYCAST_DATE:
        if (dst_out->dtype != TENZZA_DTYPE_I32) return TENZZA_EXPR_ERR_INVALID_ARG;
        break;
    case 15:
        if (!is_tstz) return TENZZA_EXPR_ERR_INVALID_ARG;
        [[fallthrough]];
    case TENZZA_TRYCAST_TIMESTAMP:
        if (dst_out->dtype != TENZZA_DTYPE_I64) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (is_tstz != 0u) {
            const uint16_t enc = static_cast<uint16_t>(decimal_width & 0xFF) |
                                 (static_cast<uint16_t>(decimal_scale & 0xFF) << 8u);
            const int32_t off_min = (enc == 0u) ? 0 : (static_cast<int32_t>(enc) - 1000);
            default_tz_off_sec = off_min * 60;
        }
        break;
    case TENZZA_TRYCAST_DECIMAL64:
        if (decimal_width < 1 || decimal_width > 18 || decimal_scale < 0 ||
            decimal_scale > decimal_width) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        if (!((dst_out->dtype == TENZZA_DTYPE_I16 && decimal_width <= 4) ||
              (dst_out->dtype == TENZZA_DTYPE_I32 && decimal_width <= 9) ||
              (dst_out->dtype == TENZZA_DTYPE_I64 && decimal_width <= 18))) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
        break;
    default:
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }

    const uint64_t rows = str_col->row_count;
    if (dst_out->row_count != 0ULL && dst_out->row_count != rows) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (rows > 0ULL && !dst_out->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_EXPR_OK) return dev_rc;

    if (rows == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        dst_out->_reserved_m2 = 0ULL;
        return TENZZA_EXPR_OK;
    }

    std::vector<std::shared_ptr<void>> pins;
    VarcharSrcDev src_dev{};
    VarcharDictInMeta dict_meta{};
    const int32_t rrc = ResolveVarcharSrc(*str_col, device_id, pins, src_dev, &dict_meta, true);
    if (rrc != TENZZA_EXPR_OK) return rrc;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, 64u, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(4u);
    if (!d_flags) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 4u, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const auto *d_filter_bits = reinterpret_cast<const uint64_t *>(str_col->_reserved_m2);
    bool ran_dict = false;
    if (dict_meta.eligible && dict_meta.total_entries > 0u) {
        const size_t val_sz = (dst_out->dtype == TENZZA_DTYPE_I128) ? sizeof(TenzzaI128)
                                                                    : sizeof(uint64_t);
        const uint64_t dict_bytes =
            static_cast<uint64_t>(dict_meta.total_entries) * (val_sz + sizeof(uint8_t));
        const auto prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
        const uint64_t max_dict_b = std::min<uint64_t>(
            384ULL << 20,
            std::max<uint64_t>(16ULL << 20, (prof.total_vram_bytes > 0u)
                                                ? (prof.total_vram_bytes / 32u)
                                                : (128ULL << 20)));
        bool use_dict = (dict_bytes <= max_dict_b);
        if (use_dict && d_filter_bits != nullptr && dict_meta.total_entries > 131072u) {
            auto *d_act = reinterpret_cast<unsigned long long *>(d_flags + 2);
            const uint64_t nw = (rows + 63ULL) >> 6u;
            TryCastPopcntMaskKernel<<<GridBlocksFor(nw), kBlockThreads, 0, stream>>>(
                d_filter_bits, rows, d_act);
            unsigned long long h_act = 0ULL;
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(&h_act, d_act, sizeof(h_act), hipMemcpyDeviceToHost,
                                       stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            if (static_cast<uint64_t>(dict_meta.total_entries) >= static_cast<uint64_t>(h_act)) {
                use_dict = false;
            }
        }
        if (use_dict) {
            tenzza::runtime::StreamScopedDeviceBuf b_evals(device_id), b_estate(device_id),
                b_sbase(device_id);
            tenzza::runtime::StreamSyncGuard guard(stream);
            const bool need_sb = (dict_meta.is_global_dict == 0u);
            if (b_evals.Alloc(static_cast<uint64_t>(dict_meta.total_entries) * val_sz) &&
                b_estate.Alloc(static_cast<uint64_t>(dict_meta.total_entries)) &&
                (!need_sb ||
                 (b_sbase.Alloc(dict_meta.h_seg_entry_base.size() * sizeof(uint32_t)) &&
                  !HipFail(hipMemcpyAsync(b_sbase.ptr, dict_meta.h_seg_entry_base.data(),
                                          dict_meta.h_seg_entry_base.size() * sizeof(uint32_t),
                                          hipMemcpyHostToDevice, stream))))) {
                guard.dirty = true;
                EvalDictEntriesTryCastKernel<<<GridBlocksFor(dict_meta.total_entries),
                                               kBlockThreads, 0, stream>>>(
                    src_dev, dict_meta.is_global_dict,
                    need_sb ? b_sbase.As<uint32_t>() : nullptr, dict_meta.total_entries, eff_kind,
                    decimal_width, decimal_scale, static_cast<uint8_t>(dst_out->dtype), strict_mode,
                    is_tstz, default_tz_off_sec, b_evals.ptr, b_estate.As<uint8_t>());
                BroadcastDictTryCastKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
                    src_dev, dict_meta.is_global_dict,
                    need_sb ? b_sbase.As<uint32_t>() : nullptr, dict_meta.total_entries,
                    b_evals.ptr, b_estate.As<uint8_t>(), rows,
                    static_cast<uint8_t>(dst_out->dtype), d_filter_bits, dst_out->d_data,
                    dst_out->d_valid_bits, d_flags);
                if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
                if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u,
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
                guard.dirty = false;
                ran_dict = true;
            }
        }
    }
    if (!ran_dict) {
        EvalTryCastVarcharKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            src_dev, rows, eff_kind, decimal_width, decimal_scale,
            static_cast<uint8_t>(dst_out->dtype), strict_mode, is_tstz, default_tz_off_sec,
            d_filter_bits, dst_out->d_data, dst_out->d_valid_bits, d_flags);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
    }

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());

    dst_out->row_count = rows;
    dst_out->has_nulls = (h_flags[0] != 0u) ? 1u : 0u;
    dst_out->_reserved_m2 = static_cast<uint64_t>(h_flags[1]);
    if ((h_flags[1] & (2u | 4u)) != 0u || (strict_mode != 0u && (h_flags[1] & 1u) != 0u)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    return TENZZA_EXPR_OK;
}
