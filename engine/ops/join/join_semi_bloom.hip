// SPDX-License-Identifier: Apache-2.0
// Pure native GPU Blocked Bloom Filter + Signed-Int ZoneMap Build (tenzza_join_bloom_*),
// CSR hash / sorted-range build kernels, and shared spec-join two-pass infrastructure.
// Exports ONLY:
//   - tenzza_join_bloom_build
//   - tenzza_join_bloom_destroy
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe) via ScratchArenaPool & prim_compat.

#include "expr/expr_bytecode_vm.hpp"
#include "tenzza_join_api.h"
#include "ops/join/join_core_common.hpp"
#include "ops/join/join_key_codec.hpp"
#include "ops/join/join_semi_dedup_hashset.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::join::spec {

using tenzza::join::codec::JoinHashSlot16;
using tenzza::join::codec::JoinKeyColumnDevice;
constexpr uint32_t kMaxCombinedExprCols = 32u;

struct ResidualBundleDev {
    TenzzaExprProgramDesc prog;
    tenzza::expr::ExprProgramMeta meta;
    tenzza::join::core::MultiTableColDev cols[kMaxCombinedExprCols];
    uint32_t num_build_cols;
    uint32_t num_total_cols;
    uint8_t active;
    uint8_t _pad[7];
};

struct JoinKeysBundleDev {
    JoinKeyColumnDevice equi_build[TENZZA_JOIN_MAX_KEYS];
    JoinKeyColumnDevice equi_probe[TENZZA_JOIN_MAX_KEYS];
    uint32_t num_equi;
    uint32_t equi_ndf_mask;

    JoinKeyColumnDevice non_equi_build[TENZZA_JOIN_MAX_KEYS];
    JoinKeyColumnDevice non_equi_probe[TENZZA_JOIN_MAX_KEYS];
    uint8_t non_equi_ops[TENZZA_JOIN_MAX_KEYS];
    uint8_t non_equi_ndf[TENZZA_JOIN_MAX_KEYS];
    uint32_t num_non_equi;

    JoinKeyColumnDevice all_build[TENZZA_JOIN_MAX_KEYS];
    JoinKeyColumnDevice all_probe[TENZZA_JOIN_MAX_KEYS];
    uint8_t all_ops[TENZZA_JOIN_MAX_KEYS];
    uint8_t all_ndf[TENZZA_JOIN_MAX_KEYS];
    uint32_t num_all;
};

struct TwoPassHostMeta {
    uint32_t flags[5]; // [0]=max_chain, [1]=multi_match, [2]=ovf, [3]=aux0, [4]=aux1
    unsigned long long pruned;
    uint64_t total_probe_out;
    uint64_t total_unm_build;
};

struct TwoPassCommonBufs {
    JoinKeysBundleDev *d_kb = nullptr;
    ResidualBundleDev *d_rb = nullptr;
    uint32_t *d_flags = nullptr;
    unsigned long long *d_pruned = nullptr;
    uint64_t *d_pcnt = nullptr;
    uint64_t *d_poff = nullptr;
    uint8_t *d_keep = nullptr;
    int32_t *d_sfirst = nullptr;
    uint32_t *d_bmatched = nullptr;
    uint64_t *d_uflags = nullptr;
    uint64_t *d_uoffs = nullptr;
    void *d_temp = nullptr;
    TwoPassHostMeta *h_meta = nullptr;
    size_t temp_alloc = 0u;
    size_t bm_words = 0u;
};

namespace {

using tenzza::join::core::AlignUp;
using tenzza::join::core::BumpAlloc;
using tenzza::join::core::DefaultStreamFence;
using tenzza::join::core::HipFail;
using tenzza::join::core::ValidateDevice;
using tenzza::join::core::kBlockThreads;
using tenzza::join::core::kScratchAlign;
using ProbeRowIterator = tenzza::runtime::prim::CountingIterator<int32_t>;

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    return tenzza::join::core::MulOvf(a, b, out);
}
inline bool AddRegion(size_t &total, size_t cnt, size_t elem) {
    return tenzza::join::core::AddAligned(total, cnt, elem);
}
inline uint32_t GridBlocksFor(uint64_t items) { return tenzza::join::core::GridFor(items); }
inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need) {
    return tenzza::join::core::LaneFor(need);
}

using tenzza::join::codec::EncodeSortableU64;

__device__ __forceinline__ void BloomInsertDev(uint32_t *words, uint64_t nblocks, uint64_t h) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (!words || nblocks == 0ULL) return;
    uint32_t *base = words + (h % nblocks) * tenzza::join::codec::kBloomBlockWords;
    const uint64_t h2 = tenzza::join::codec::SplitMix64(h ^ 0xA24BAED4963EE407ULL);
    const uint32_t bs[4] = {static_cast<uint32_t>(h & 511u), static_cast<uint32_t>((h >> 16u) & 511u),
                            static_cast<uint32_t>(h2 & 511u), static_cast<uint32_t>((h2 >> 16u) & 511u)};
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t w = bs[i] >> 5u, m = 1u << (bs[i] & 31u);
        if ((base[w] & m) != m) atomicOr(&base[w], m);
    }
#else
    (void)words; (void)nblocks; (void)h;
#endif
}

template <bool kIsMin>
__device__ __forceinline__ void AtomicMinMaxI64(int64_t *addr, int64_t val) {
    auto *u = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_u = *u;
    while (kIsMin ? (val < static_cast<int64_t>(old_u)) : (val > static_cast<int64_t>(old_u))) {
        const unsigned long long prev = atomicCAS(u, old_u, static_cast<unsigned long long>(val));
        if (prev == old_u) return;
        old_u = prev;
    }
}


inline bool IsValidDType(int32_t dt) { return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I128; }
__host__ __device__ inline bool IsSignedIntDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64;
}

inline int32_t ValidateFlatColView(const TenzzaColumnView &v, uint64_t expected_rows) {
    if (v.storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_JOIN_ERR_UNSUPPORTED;
    if (!IsValidDType(v.dtype) || v.row_count != expected_rows) return TENZZA_JOIN_ERR_INVALID_ARG;
    if (expected_rows > 0ULL) {
        if (v.dtype == TENZZA_DTYPE_VARCHAR) {
            if (!v.d_offs || (v.byte_count > 0ULL && !v.d_data)) return TENZZA_JOIN_ERR_INVALID_ARG;
        } else if (!v.d_data) {
            return TENZZA_JOIN_ERR_INVALID_ARG;
        }
    }
    return TENZZA_JOIN_OK;
}

inline JoinKeyColumnDevice MakeKeyColDevice(const TenzzaColumnView &v, uint8_t is_ndf) {
    JoinKeyColumnDevice c{};
    c.data = v.d_data;
    c.valid_bits = v.d_valid_bits;
    c.row_count = v.row_count;
    c.dtype = v.dtype;
    c.has_nulls = (v.d_valid_bits != nullptr) ? 1u : 0u;
    c.is_not_distinct_from = is_ndf;
    c.str.char_arr = (v.dtype == TENZZA_DTYPE_VARCHAR) ? static_cast<const uint8_t *>(v.d_data) : nullptr;
    c.str.offsets = v.d_offs;
    c.str.lengths = v.d_lens;
    return c;
}

// The wide evaluator covers typed comparisons and checked arithmetic. Keep
// unsupported instructions out of the VM rather than interpreting a stale
// register. Fixed-width scalar and string plans have their own shared policy.
inline bool SupportsWideResidual(const TenzzaExprInstr &ins, uint8_t input_type) {
    switch (ins.opcode) {
    case TENZZA_EOP_COLUMN: case TENZZA_EOP_CONSTANT: case TENZZA_EOP_STRING_SLICE_LIT:
    case TENZZA_EOP_REFERENCE: case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL:
    case TENZZA_EOP_LESS_THAN: case TENZZA_EOP_LESS_THAN_OR_EQUAL:
    case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
    case TENZZA_EOP_IS_DISTINCT_FROM: case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
    case TENZZA_EOP_AND: case TENZZA_EOP_OR: case TENZZA_EOP_NOT:
    case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL:
    case TENZZA_EOP_CASE_WHEN: case TENZZA_EOP_COALESCE: case TENZZA_EOP_NULLIF:
    case TENZZA_EOP_ADD: case TENZZA_EOP_SUBTRACT: case TENZZA_EOP_MULTIPLY:
    case TENZZA_EOP_DECIMAL_ADD: case TENZZA_EOP_DECIMAL_SUBTRACT: case TENZZA_EOP_DECIMAL_MULTIPLY:
    case TENZZA_EOP_DECIMAL128_ADD: case TENZZA_EOP_DECIMAL128_SUB: case TENZZA_EOP_DECIMAL128_MUL:
    case TENZZA_EOP_NEG: case TENZZA_EOP_ABS: case TENZZA_EOP_STRING_SUBSTR:
        return true;
    case TENZZA_EOP_DIVIDE: case TENZZA_EOP_INT_DIV: case TENZZA_EOP_MOD:
        return ins.result_type != TENZZA_DTYPE_I128 && input_type != TENZZA_DTYPE_I128;
    case TENZZA_EOP_CAST:
        if (ins.flags & tenzza::expr::cast::kLogicalCast) return false;
        return ins.result_type == TENZZA_DTYPE_I128 ? tenzza::expr::IsSignedIntDType(input_type)
                                                : input_type != TENZZA_DTYPE_I128;
    default:
        return tenzza::expr::IsTemporalOpcode(ins.opcode);
    }
}

// ---------------------------------------------------------------------------
// Blocked Bloom Filter + Signed-Int ZoneMap Build Kernel
// ---------------------------------------------------------------------------

struct BloomBuildKeyColDev {
    const void *data;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    int32_t dtype;
    uint8_t has_nulls;
    uint8_t is_not_distinct_from;
    uint8_t fixed_width; // 0 = flat native dtype width, else 1/2/4/8 for GpuFixedCol
    uint8_t valid_is_u8; // 1 iff valid_u8 is active instead of valid_bits
    uint8_t is_flex_str; // 1 iff flex_str (VARCHAR_NATIVE_REF / VARCHAR_DICT_REF) is active
    uint8_t _pad[3];
    tenzza::storage::internal::FlexStrColDev flex_str;
};

struct BloomBuildMetaDev {
    BloomBuildKeyColDev keys[TENZZA_JOIN_MAX_KEYS];
    uint32_t num_keys;
    uint32_t track_zonemap;
};

__device__ __forceinline__ uint64_t BloomHashBytesFnv1a(const uint8_t *ptr, uint32_t len) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(ptr[i]);
        h *= 0x100000001B3ULL;
    }
    return tenzza::join::codec::SplitMix64(h ^ (static_cast<uint64_t>(len) << 32u));
}

__device__ __forceinline__ uint64_t BloomHashFsstFnv1a(const uint8_t *cbytes, uint32_t clen,
                                                       const uint64_t *sym, const uint8_t *slen) {
    uint64_t h = 0xCBF29CE484222325ULL;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t code = cbytes[i++];
        if (code == 255u) {
            if (i < clen) {
                h ^= static_cast<uint64_t>(cbytes[i++]);
                h *= 0x100000001B3ULL;
                ++n;
            }
        } else {
            const uint8_t L = slen[code];
            uint64_t w = sym[code];
            for (uint8_t j = 0u; j < L; ++j) {
                h ^= static_cast<uint64_t>(w & 0xFFu);
                h *= 0x100000001B3ULL;
                w >>= 8u;
                ++n;
            }
        }
    }
    return tenzza::join::codec::SplitMix64(h ^ (static_cast<uint64_t>(n) << 32u));
}

__device__ __forceinline__ int64_t BloomReadSignedNarrowI64(const void *data, uint8_t width,
                                                            uint64_t row) {
    if (width == 1u) return static_cast<int64_t>(static_cast<const int8_t *>(data)[row]);
    if (width == 2u) return static_cast<int64_t>(static_cast<const int16_t *>(data)[row]);
    if (width == 4u) return static_cast<int64_t>(static_cast<const int32_t *>(data)[row]);
    return static_cast<const int64_t *>(data)[row];
}

__device__ __forceinline__ void EvalBloomBuildKey(const BloomBuildKeyColDev &col, uint64_t row,
                                                  bool &valid_out, uint64_t &hash_out,
                                                  int64_t &signed_val_out) {
    signed_val_out = 0LL;
    if (col.dtype == TENZZA_DTYPE_VARCHAR) {
        if (col.is_flex_str != 0u) {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const auto sp =
                tenzza::storage::internal::ReadFlexStrRowDev(col.flex_str, row, sym, slen);
            if (sp.is_null != 0u) {
                valid_out = false;
                hash_out = 0ULL;
                return;
            }
            valid_out = true;
            if (sp.len == 0u) {
                hash_out = BloomHashBytesFnv1a(nullptr, 0u);
            } else if (sp.is_fsst != 0u && sym != nullptr && slen != nullptr) {
                hash_out = BloomHashFsstFnv1a(sp.ptr, sp.len, sym, slen);
            } else {
                hash_out = BloomHashBytesFnv1a(sp.ptr, sp.len);
            }
            return;
        }
        valid_out = (col.has_nulls == 0u) || tenzza::join::codec::RowIsValid(col.valid_bits, row);
        if (!valid_out) {
            hash_out = 0ULL;
            return;
        }
        const uint32_t off = col.offsets[row];
        const uint32_t len =
            (col.lengths != nullptr) ? col.lengths[row] : (col.offsets[row + 1u] - off);
        const uint8_t *ptr =
            (len > 0u && col.data != nullptr) ? (static_cast<const uint8_t *>(col.data) + off)
                                              : nullptr;
        hash_out = BloomHashBytesFnv1a(ptr, len);
        return;
    }

    if (col.has_nulls == 0u) {
        valid_out = true;
    } else if (col.valid_is_u8 != 0u) {
        valid_out = (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    } else {
        valid_out = tenzza::join::codec::RowIsValid(col.valid_bits, row);
    }
    if (!valid_out) {
        hash_out = 0ULL;
        return;
    }

    if (col.fixed_width != 0u) {
        if (col.dtype == TENZZA_DTYPE_F32) {
            hash_out = tenzza::join::codec::SplitMix64(static_cast<uint64_t>(
                tenzza::runtime::semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row])));
            return;
        }
        if (col.dtype == TENZZA_DTYPE_F64) {
            hash_out = tenzza::join::codec::SplitMix64(
                tenzza::runtime::semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]));
            return;
        }
        const int64_t sv = BloomReadSignedNarrowI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TENZZA_DTYPE_I8:
        case TENZZA_DTYPE_I16:
        case TENZZA_DTYPE_I32:
        case TENZZA_DTYPE_I64:
            signed_val_out = sv;
            hash_out = tenzza::join::codec::SplitMix64(static_cast<uint64_t>(sv));
            return;
        case TENZZA_DTYPE_U8:
            hash_out = tenzza::join::codec::SplitMix64(static_cast<uint64_t>(sv) & 0xFFULL);
            return;
        case TENZZA_DTYPE_U16:
            hash_out = tenzza::join::codec::SplitMix64(static_cast<uint64_t>(sv) & 0xFFFFULL);
            return;
        case TENZZA_DTYPE_U32:
            hash_out = tenzza::join::codec::SplitMix64(static_cast<uint64_t>(sv) & 0xFFFFFFFFULL);
            return;
        case TENZZA_DTYPE_U64:
            hash_out = tenzza::join::codec::SplitMix64(static_cast<uint64_t>(sv));
            return;
        case TENZZA_DTYPE_BOOL:
            hash_out = tenzza::join::codec::SplitMix64(static_cast<uint64_t>(sv != 0LL));
            return;
        default:
            hash_out = 0ULL;
            return;
        }
    }

    switch (col.dtype) {
    case TENZZA_DTYPE_I8:
        signed_val_out = static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
        hash_out = tenzza::join::codec::SplitMix64(static_cast<uint64_t>(signed_val_out));
        return;
    case TENZZA_DTYPE_I16:
        signed_val_out = static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
        hash_out = tenzza::join::codec::SplitMix64(static_cast<uint64_t>(signed_val_out));
        return;
    case TENZZA_DTYPE_I32:
        signed_val_out = static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
        hash_out = tenzza::join::codec::SplitMix64(static_cast<uint64_t>(signed_val_out));
        return;
    case TENZZA_DTYPE_I64:
        signed_val_out = static_cast<const int64_t *>(col.data)[row];
        hash_out = tenzza::join::codec::SplitMix64(static_cast<uint64_t>(signed_val_out));
        return;
    case TENZZA_DTYPE_U8:
        hash_out = tenzza::join::codec::SplitMix64(
            static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row]));
        return;
    case TENZZA_DTYPE_U16:
        hash_out = tenzza::join::codec::SplitMix64(
            static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[row]));
        return;
    case TENZZA_DTYPE_U32:
        hash_out = tenzza::join::codec::SplitMix64(
            static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]));
        return;
    case TENZZA_DTYPE_U64:
        hash_out = tenzza::join::codec::SplitMix64(static_cast<const uint64_t *>(col.data)[row]);
        return;
    case TENZZA_DTYPE_BOOL:
        hash_out = tenzza::join::codec::SplitMix64(
            static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row] != 0u));
        return;
    case TENZZA_DTYPE_F32:
        hash_out = tenzza::join::codec::SplitMix64(static_cast<uint64_t>(
            tenzza::runtime::semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row])));
        return;
    case TENZZA_DTYPE_F64:
        hash_out = tenzza::join::codec::SplitMix64(
            tenzza::runtime::semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]));
        return;
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(col.data)[row];
        hash_out = tenzza::join::codec::CombineHash64(
            tenzza::join::codec::SplitMix64(v.lo),
            tenzza::join::codec::SplitMix64(static_cast<uint64_t>(v.hi)));
        return;
    }
    default:
        hash_out = 0ULL;
        return;
    }
}

inline int32_t ResolveBloomBuildKeyCol(const TenzzaColumnView &v, uint64_t build_rows,
                                       uint8_t is_ndf, int32_t device_id,
                                       std::vector<std::shared_ptr<void>> &pins,
                                       BloomBuildKeyColDev &out) {
    out = BloomBuildKeyColDev{};
    if (!IsValidDType(v.dtype) ||
        (build_rows > 0ULL && v.row_count != 0ULL && v.row_count != build_rows)) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    out.dtype = v.dtype;
    out.is_not_distinct_from = is_ndf ? 1u : 0u;

    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        if (build_rows > 0ULL) {
            if (v.dtype == TENZZA_DTYPE_VARCHAR) {
                if (!v.d_offs || (v.byte_count > 0ULL && !v.d_data)) return TENZZA_JOIN_ERR_INVALID_ARG;
            } else if (!v.d_data) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
        }
        out.data = v.d_data;
        out.offsets = v.d_offs;
        out.lengths = v.d_lens;
        out.valid_bits = v.d_valid_bits;
        out.has_nulls = (v.d_valid_bits != nullptr) ? 1u : 0u;
        return TENZZA_JOIN_OK;
    }

    if (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        if (v.d_indexed_row_ids != nullptr || v.dtype == TENZZA_DTYPE_VARCHAR || v.dtype == TENZZA_DTYPE_I128) {
            return TENZZA_JOIN_ERR_UNSUPPORTED;
        }
        if (build_rows == 0ULL) return TENZZA_JOIN_OK;
        if (device_id != 0) return TENZZA_JOIN_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : build_rows;
        TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry) return TENZZA_JOIN_ERR_INVALID_ARG;
        auto ff = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        if (!ff->d_data || ff->rows < build_rows) return TENZZA_JOIN_ERR_INVALID_ARG;
        if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
            return TENZZA_JOIN_ERR_UNSUPPORTED;
        }
        if ((v.dtype == TENZZA_DTYPE_F32 && ff->width != 4u) ||
            (v.dtype == TENZZA_DTYPE_F64 && ff->width != 8u)) {
            return TENZZA_JOIN_ERR_UNSUPPORTED;
        }
        pins.push_back(std::move(entry));
        pins.push_back(ff);
        out.data = ff->d_data;
        out.valid_u8 = (ff->has_null && ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        out.has_nulls = (out.valid_u8 != nullptr) ? 1u : 0u;
        out.valid_is_u8 = (out.valid_u8 != nullptr) ? 1u : 0u;
        out.fixed_width = ff->width;
        return TENZZA_JOIN_OK;
    }

    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        if (v.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_JOIN_ERR_UNSUPPORTED;
        out.is_flex_str = 1u;
        if (build_rows == 0ULL) return TENZZA_JOIN_OK;
        if (device_id != 0) return TENZZA_JOIN_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : build_rows;
        TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry) return TENZZA_JOIN_ERR_INVALID_ARG;
        const auto flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get(), &v);
        if (flex.kind != 1 && flex.kind != 2) return TENZZA_JOIN_ERR_UNSUPPORTED;
        if (flex.kind == 1) {
            if (!entry->vnative || (v.d_indexed_row_ids == nullptr && entry->vnative->total_rows < build_rows)) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
            out.has_nulls =
                (entry->vnative->has_null || entry->vnative->null_rows > 0ULL ||
                 v.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
        } else {
            if (!entry->vdict || (v.d_indexed_row_ids == nullptr && entry->vdict->total_rows < build_rows)) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
            out.has_nulls =
                (entry->vdict->null_rows > 0ULL || v.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
        }
        pins.push_back(std::move(entry));
        out.flex_str = flex;
        return TENZZA_JOIN_OK;
    }

    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (v.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_JOIN_ERR_UNSUPPORTED;
        if (build_rows == 0ULL) return TENZZA_JOIN_OK;
        TenzzaColumnView flat_v{};
        if (tenzza_dict_materialize_flat(&v, &flat_v, device_id) != TENZZA_EXPR_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        pins.push_back(std::shared_ptr<TenzzaColumnView>(new TenzzaColumnView(flat_v), [device_id](TenzzaColumnView *p) { (void)tenzza_device_free(p->d_data, device_id); (void)tenzza_device_free(p->d_offs, device_id); (void)tenzza_device_free(p->d_lens, device_id); (void)tenzza_device_free(p->d_valid_bits, device_id); delete p; }));
        out.data = flat_v.d_data; out.offsets = flat_v.d_offs; out.lengths = flat_v.d_lens;
        out.valid_bits = flat_v.d_valid_bits; out.has_nulls = (flat_v.d_valid_bits != nullptr) ? 1u : 0u;
        return TENZZA_JOIN_OK;
    }

    return TENZZA_JOIN_ERR_UNSUPPORTED;
}

__global__ void BuildBloomAndZoneMapKernel(const BloomBuildMetaDev *meta, uint64_t build_rows,
                                           uint32_t *d_bloom_words, uint64_t num_blocks,
                                           int64_t *d_minmax_i64, uint32_t *d_has_valid_zm) {
    __shared__ int64_t s_min[kBlockThreads];
    __shared__ int64_t s_max[kBlockThreads];
    __shared__ uint8_t s_has[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    const uint32_t num_keys = meta->num_keys;
    const bool do_zm = (meta->track_zonemap != 0u);
    int64_t lmin = INT64_MAX, lmax = INT64_MIN;
    uint8_t lhas = 0u;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; row < build_rows;
         row += stride) {
        uint64_t h = 0x243F6A8885A308D3ULL;
        bool null_reject = false;
        for (uint32_t k = 0u; k < num_keys; ++k) {
            bool valid = false;
            uint64_t kh = 0ULL;
            int64_t sv = 0LL;
            EvalBloomBuildKey(meta->keys[k], row, valid, kh, sv);
            if (!valid) {
                if (meta->keys[k].is_not_distinct_from == 0u) {
                    null_reject = true;
                    break;
                }
                h = tenzza::join::codec::CombineHash64(
                    h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
            } else {
                if (do_zm && k == 0u) {
                    if (sv < lmin) lmin = sv;
                    if (sv > lmax) lmax = sv;
                    lhas = 1u;
                }
                h = tenzza::join::codec::CombineHash64(h, kh);
            }
        }
        if (!null_reject) {
            if (h == 0ULL) h = 1ULL;
            BloomInsertDev(d_bloom_words, num_blocks, h);
        }
    }
    if (do_zm) {
        s_min[tid] = lmin;
        s_max[tid] = lmax;
        s_has[tid] = lhas;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s && s_has[tid + s] != 0u) {
                if (s_has[tid] == 0u || s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
                if (s_has[tid] == 0u || s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
                s_has[tid] = 1u;
            }
            __syncthreads();
        }
        if (tid == 0u && s_has[0] != 0u) {
            if (s_min[0] < d_minmax_i64[0]) AtomicMinMaxI64<true>(&d_minmax_i64[0], s_min[0]);
            if (s_max[0] > d_minmax_i64[1]) AtomicMinMaxI64<false>(&d_minmax_i64[1], s_max[0]);
            if (*d_has_valid_zm == 0u) atomicOr(d_has_valid_zm, 1u);
        }
    }
}

__global__ void SampleBloomFillKernel(const uint32_t *d_bloom, uint64_t num_blocks,
                                      uint32_t *d_pop_out) {
    __shared__ uint32_t s_pop[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t sample_blocks = (num_blocks < 256ULL) ? num_blocks : 256ULL;
    uint32_t my_pop = 0u;
    if (tid < sample_blocks) {
        const uint64_t bidx = (static_cast<uint64_t>(tid) * num_blocks) / sample_blocks;
        const uint64_t *w64 = reinterpret_cast<const uint64_t *>(
            d_bloom + bidx * static_cast<uint64_t>(tenzza::join::codec::kBloomBlockWords));
        constexpr uint32_t kU64PerBlock = tenzza::join::codec::kBloomBlockWords / 2u;
        for (uint32_t i = 0u; i < kU64PerBlock; ++i) {
            my_pop += static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(w64[i])));
        }
    }
    s_pop[tid] = my_pop;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_pop[tid] += s_pop[tid + s];
        __syncthreads();
    }
    if (tid == 0u) *d_pop_out = s_pop[0];
}


__device__ inline bool HasAnyNullEqui(const JoinKeyColumnDevice *keys, uint32_t count, uint64_t row) {
    for (uint32_t k = 0u; k < count; ++k) {
        if (keys[k].has_nulls && !tenzza::join::codec::KeyRowIsValid(keys[k], row)) {
            return true;
        }
    }
    return false;
}


__global__ void BuildCsrCountKernel(const JoinKeysBundleDev *kb, uint64_t build_rows,
                                    uint64_t cap_mask, uint32_t *d_bkt_counts,
                                    uint64_t *d_build_hashes, uint32_t *d_null_brows,
                                    uint32_t *d_null_cnt, bool track_nulls) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         b < build_rows; b += stride) {
        bool null_reject = false;
        const uint64_t h = tenzza::join::codec::HashMultiKeyRow(kb->equi_build, kb->num_equi,
                                                            kb->equi_ndf_mask, b, null_reject);
        if (null_reject) {
            d_build_hashes[b] = 0ULL;
            if (track_nulls && d_null_cnt) {
                if (d_null_brows) d_null_brows[atomicAdd(d_null_cnt, 1u)] = static_cast<uint32_t>(b);
                else atomicOr(d_null_cnt, 1u);
            }
        } else {
            d_build_hashes[b] = h;
            atomicAdd(&d_bkt_counts[h & cap_mask], 1u);
        }
    }
}

__global__ void BuildCsrScatterKernel(const uint64_t *d_build_hashes, uint64_t build_rows,
                                      uint64_t cap_mask, const uint32_t *d_bkt_offsets,
                                      uint32_t *d_bkt_cursor, JoinHashSlot16 *d_entries) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         b < build_rows; b += stride) {
        const uint64_t h = d_build_hashes[b];
        if (h == 0ULL) continue;
        const uint64_t slot = h & cap_mask;
        const uint32_t pos = d_bkt_offsets[slot] + atomicAdd(&d_bkt_cursor[slot], 1u);
        const uint32_t end = d_bkt_offsets[slot + 1ULL];
        d_entries[pos] = JoinHashSlot16{
            h, static_cast<uint32_t>(b), (pos + 1u < end) ? (pos + 1u) : tenzza::join::codec::kNoNextDup};
    }
}

__global__ void ScatterSemiAntiKernel(uint64_t n, const uint64_t *d_offs,
                                      const int32_t *d_semi_first, bool is_semi,
                                      int32_t *d_p, int32_t *d_b) {
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; p < n;
         p += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t pos = d_offs[p];
        if (d_offs[p + 1ULL] > pos) {
            d_p[pos] = static_cast<int32_t>(p);
            if (d_b) d_b[pos] = (is_semi && d_semi_first) ? d_semi_first[p] : -1;
        }
    }
}

__global__ void CountUnmatchedBuildKernel(const uint32_t *d_bits, uint64_t n, uint64_t *d_out) {
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; b < n;
         b += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        d_out[b] = (((d_bits[b >> 5u] >> (b & 31u)) & 1u) != 0u) ? 0ULL : 1ULL;
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) d_out[n] = 0ULL;
}

__global__ void ScatterUnmatchedBuildKernel(uint64_t n, const uint64_t *d_offs, uint64_t base_off,
                                            int32_t *d_p, int32_t *d_b) {
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; b < n;
         b += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t pos = d_offs[b];
        if (d_offs[b + 1ULL] > pos) { d_p[base_off + pos] = -1; d_b[base_off + pos] = static_cast<int32_t>(b); }
    }
}

__global__ void FillUnmatchedSideKernel(uint64_t n, bool probe_side, int32_t *d_p, int32_t *d_b) {
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        if (probe_side) { d_p[i] = static_cast<int32_t>(i); if (d_b) d_b[i] = -1; }
        else { d_p[i] = -1; d_b[i] = static_cast<int32_t>(i); }
    }
}

__global__ void FillValidBitsAllOneKernel(uint64_t *d_valid, uint64_t n) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; w < nw;
         w += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t rem = n - (w << 6u);
        d_valid[w] = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
    }
}


__global__ void ExtractValidRangeBuildKernel(const JoinKeysBundleDev *kb, uint32_t pkey,
                                             uint64_t build_rows, uint64_t *d_keys,
                                             uint32_t *d_rows, uint32_t *d_vcnt,
                                             uint32_t *d_nrows, uint32_t *d_ncnt, bool global_null) {
    const JoinKeyColumnDevice &bc = kb->all_build[pkey];
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         b < build_rows; b += stride) {
        if (global_null && HasAnyNullEqui(kb->equi_build, kb->num_equi, b)) {
            atomicOr(d_ncnt, 1u);
        } else if (tenzza::join::codec::KeyRowIsValid(bc, b)) {
            const uint32_t pos = atomicAdd(d_vcnt, 1u);
            d_keys[pos] = EncodeSortableU64(bc, b);
            d_rows[pos] = static_cast<uint32_t>(b);
        } else if (d_nrows && d_ncnt) {
            d_nrows[atomicAdd(d_ncnt, 1u)] = static_cast<uint32_t>(b);
        }
    }
}

inline int32_t UploadBundles(const JoinKeysBundleDev &kb_h, const ResidualBundleDev &rb_h,
                             uint8_t *h_meta, JoinKeysBundleDev *d_kb, ResidualBundleDev *d_rb,
                             hipStream_t stream) {
    std::memcpy(h_meta, &kb_h, sizeof(JoinKeysBundleDev));
    if (HipFail(hipMemcpyAsync(d_kb, h_meta, sizeof(JoinKeysBundleDev), hipMemcpyHostToDevice,
                               stream))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (rb_h.active) {
        uint8_t *h_rb = h_meta + AlignUp(sizeof(JoinKeysBundleDev), 64u);
        std::memcpy(h_rb, &rb_h, sizeof(ResidualBundleDev));
        if (HipFail(hipMemcpyAsync(d_rb, h_rb, sizeof(ResidualBundleDev), hipMemcpyHostToDevice,
                                   stream))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    }
    return TENZZA_JOIN_OK;
}

} // namespace

// Cross-TU spec-join build, setup & two-pass drivers consumed by join_skew_probe.hip:
int32_t ResolveSpecKeyCol(const TenzzaColumnView &v, uint64_t expected_rows,
                                 uint8_t is_ndf, int32_t device_id,
                                 std::vector<std::shared_ptr<void>> &pins,
                                 JoinKeyColumnDevice &out) {
    out = JoinKeyColumnDevice{};
    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        const int32_t rc = ValidateFlatColView(v, expected_rows);
        if (rc != TENZZA_JOIN_OK) return rc;
        out = MakeKeyColDevice(v, is_ndf);
        return TENZZA_JOIN_OK;
    }
    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (v.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_JOIN_ERR_UNSUPPORTED;
        if (expected_rows > 0ULL &&
            (!v.d_dict_codes || (v.dict_cardinality > 0u && (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))))) {
            return TENZZA_JOIN_ERR_INVALID_ARG;
        }
        out.row_count = expected_rows; out.dtype = v.dtype; out.is_not_distinct_from = is_ndf ? 1u : 0u;
        out.valid_bits = v.d_valid_bits; out.has_nulls = 1u;
        out.str.char_arr = static_cast<const uint8_t *>(v.d_data); out.str.offsets = v.d_offs;
        out.str.lengths = v.d_lens; out.str.dict_codes = v.d_dict_codes;
        out.str.dict_valid_bits = v.d_dict_valid_bits; out.str.row_valid_bits = v.d_valid_bits;
        out.str.indexed_row_ids = v.d_indexed_row_ids; out.str.dict_cardinality = v.dict_cardinality;
        out.str.encoding_kind = 5u;
        return TENZZA_JOIN_OK;
    }
    if (!IsValidDType(v.dtype) ||
        (expected_rows > 0ULL && v.row_count != 0ULL && v.row_count != expected_rows)) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    out.row_count = expected_rows;
    out.dtype = v.dtype;
    out.is_not_distinct_from = is_ndf ? 1u : 0u;
    if (expected_rows == 0ULL) return TENZZA_JOIN_OK;
    if (device_id != 0) return TENZZA_JOIN_ERR_UNSUPPORTED;
    const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : expected_rows;
    TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
    auto entry = tenzza::storage::internal::Store().Find(ck);
    if (!entry) return TENZZA_JOIN_ERR_INVALID_ARG;

    if (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF &&
        v.d_indexed_row_ids == nullptr && v.dtype != TENZZA_DTYPE_VARCHAR && v.dtype != TENZZA_DTYPE_I128) {
        auto ff = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        if (!ff->d_data || ff->rows != expected_rows) return TENZZA_JOIN_ERR_INVALID_ARG;
        if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
            return TENZZA_JOIN_ERR_UNSUPPORTED;
        }
        if ((v.dtype == TENZZA_DTYPE_F32 && ff->width != 4u) ||
            (v.dtype == TENZZA_DTYPE_F64 && ff->width != 8u)) {
            return TENZZA_JOIN_ERR_UNSUPPORTED;
        }
        pins.push_back(std::move(entry));
        pins.push_back(ff);
        out.data = ff->d_data;
        out.valid_u8 = (ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        out.has_nulls = (out.valid_u8 != nullptr) ? 1u : 0u;
        out.valid_is_u8 = out.has_nulls;
        out.fixed_width = ff->width;
        return TENZZA_JOIN_OK;
    }
    if ((v.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
         v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) && v.dtype == TENZZA_DTYPE_VARCHAR) {
        const auto flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get(), &v);
        if (flex.kind != 1 && flex.kind != 2) return TENZZA_JOIN_ERR_UNSUPPORTED;
        bool any_null = (v.indexed_allow_null_sentinel != 0u);
        if (flex.kind == 1) {
            if (!entry->vnative || (v.d_indexed_row_ids == nullptr && entry->vnative->total_rows != expected_rows)) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
            any_null = any_null || (entry->vnative->has_null != 0u || entry->vnative->null_rows > 0ULL);
            for (uint32_t s = 0u; !any_null && s < entry->vnative->num_segs; ++s) {
                if (entry->vnative->h_segs[s].valid_kind != TENZZA_VALID_ALL_VALID) {
                    any_null = true;
                }
            }
        } else {
            if (!entry->vdict || (v.d_indexed_row_ids == nullptr && entry->vdict->total_rows != expected_rows)) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
            any_null = any_null || (entry->vdict->null_rows > 0ULL);
        }
        pins.push_back(std::move(entry));
        out.str.encoding_kind = 4u;
        out.str.flex = flex;
        out.has_nulls = any_null ? 1u : 0u;
        return TENZZA_JOIN_OK;
    }
    return TENZZA_JOIN_ERR_UNSUPPORTED;
}

int32_t PrepareResidualBundle(const TenzzaExprProgramDesc *prog,
                                     const TenzzaTableDesc *build_table,
                                     const TenzzaTableDesc *probe_table,
                                     ResidualBundleDev &out) {
    std::memset(&out, 0, sizeof(out));
    if (prog == nullptr) return TENZZA_JOIN_OK;
    if (prog->collation_is_non_binary != 0u) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;

    const uint32_t nb = build_table->num_cols;
    const uint32_t np = probe_table->num_cols;
    uint8_t original[TENZZA_EXPR_MAX_INSTRUCTIONS];
    if (!tenzza::join::codec::CompactJoinProgramInputs(*prog, static_cast<uint64_t>(nb) + np,
                                                   out.prog, original)) return TENZZA_JOIN_ERR_INVALID_ARG;
    if (out.prog.num_inputs > kMaxCombinedExprCols) return TENZZA_JOIN_ERR_UNSUPPORTED;
    TenzzaColumnView combined[kMaxCombinedExprCols]{};
    for (uint32_t i = 0u; i < out.prog.num_inputs; ++i) {
        const uint32_t src = original[i];
        const bool build = src < nb;
        const auto &table = build ? *build_table : *probe_table;
        const auto &col = table.cols[build ? src : src - nb];
        const int32_t rc = ValidateFlatColView(col, table.row_count);
        if (rc != TENZZA_JOIN_OK) return rc;
        combined[i] = col;
        combined[i].row_count = 0ULL;
        out.cols[i].col = tenzza::expr::MakeDeviceCol(col);
        out.cols[i].table_idx = build ? 0u : 1u;
        if (build) ++out.num_build_cols;
    }

    TenzzaColumnView dummy_dst{};
    dummy_dst.dtype = TENZZA_DTYPE_BOOL;
    dummy_dst.storage_kind = TENZZA_STORAGE_FLAT;
    uint64_t dummy_rows = 0ULL;
    const int32_t vrc = tenzza::expr::ValidateAndAnalyzeProgram(
        &out.prog, combined, out.prog.num_inputs, nullptr, 0u, &dummy_dst, TENZZA_EXPR_MAX_REGISTERS, true, out.meta,
        dummy_rows);
    if (vrc == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
    if (vrc == TENZZA_EXPR_ERR_UNSUPPORTED || vrc == TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    if (vrc != TENZZA_EXPR_OK) return TENZZA_JOIN_ERR_INVALID_ARG;
    if (out.meta.uses_string_preds != 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
    for (uint16_t pc = 0; pc < out.prog.num_instructions; ++pc) {
        const auto &ins = out.prog.instructions[pc];
        const bool supported = out.meta.uses_int128
            ? SupportsWideResidual(ins, out.meta.src0_dtype[pc])
            : tenzza::join::core::IsSupportedMultiTableOpcode(ins.opcode);
        if (!supported) return TENZZA_JOIN_ERR_UNSUPPORTED;
    }

    out.num_total_cols = out.prog.num_inputs;
    out.active = 1u;
    return TENZZA_JOIN_OK;
}

int32_t BuildCsrHashTable(const JoinKeysBundleDev *d_kb, uint64_t build_rows,
                          uint64_t cap, uint64_t cap_mask, bool is_mark,
                          uint32_t *d_bkt_cnt, uint32_t *d_bkt_off, uint32_t *d_bkt_cur,
                          uint64_t *d_bhashes, JoinHashSlot16 *d_entries, uint32_t *d_null_b,
                          uint32_t *d_null_cnt, void *d_temp, size_t temp_alloc,
                          hipStream_t stream) {
    const size_t cap1 = static_cast<size_t>(cap + 1ULL);
    if (HipFail(hipMemsetAsync(d_bkt_cnt, 0, cap1 * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_bkt_cur, 0, static_cast<size_t>(cap) * sizeof(uint32_t), stream))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    const uint32_t bgrid = GridBlocksFor(build_rows);
    BuildCsrCountKernel<<<bgrid, kBlockThreads, 0, stream>>>(
        d_kb, build_rows, cap_mask, d_bkt_cnt, d_bhashes, d_null_b, d_null_cnt, is_mark);
    size_t exec_bkt = temp_alloc;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_bkt, d_bkt_cnt, d_bkt_off, cap1,
                                                    stream))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    BuildCsrScatterKernel<<<bgrid, kBlockThreads, 0, stream>>>(
        d_bhashes, build_rows, cap_mask, d_bkt_off, d_bkt_cur, d_entries);
    return HipFail(hipGetLastError()) ? TENZZA_JOIN_ERR_KERNEL_LAUNCH : TENZZA_JOIN_OK;
}

int32_t BuildSortedRangeKeys(const JoinKeysBundleDev *d_kb, uint32_t pk_u,
                             uint64_t build_rows, bool is_mark, bool global_null,
                             uint64_t *d_bkin, uint64_t *d_bks, uint32_t *d_brin, uint32_t *d_brs,
                             uint32_t *d_null_b, uint32_t *d_flags, TwoPassHostMeta *h_meta,
                             void *d_temp, size_t temp_alloc, hipStream_t stream,
                             uint32_t &n_vb_out, uint32_t &n_nb_out) {
    const uint32_t bgrid = GridBlocksFor(build_rows);
    ExtractValidRangeBuildKernel<<<bgrid, kBlockThreads, 0, stream>>>(
        d_kb, pk_u, build_rows, d_bkin, d_brin, &d_flags[3], d_null_b,
        is_mark ? &d_flags[4] : nullptr, global_null);
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_meta->flags[3], &d_flags[3], sizeof(uint32_t) * 2u,
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    n_vb_out = h_meta->flags[3];
    n_nb_out = h_meta->flags[4];
    if (n_vb_out > 0u) {
        size_t exec_sort = temp_alloc;
        if (HipFail(tenzza::runtime::prim::RadixSortPairs(d_temp, exec_sort, d_bkin, d_bks, d_brin,
                                                          d_brs, static_cast<size_t>(n_vb_out),
                                                          false, stream))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    }
    return TENZZA_JOIN_OK;
}

int32_t RunPrefixAndCapacityCheck(uint64_t build_rows, uint64_t probe_rows, int32_t join_kind,
                                  int32_t variant, uint64_t effective_cap, bool need_build_matched,
                                  uint64_t *d_probe_counts, uint64_t *d_probe_offsets,
                                  const uint32_t *d_build_matched, uint64_t *d_unm_flags,
                                  uint64_t *d_unm_offsets, const uint32_t *d_flags,
                                  const unsigned long long *d_pruned, void *d_temp,
                                  size_t temp_alloc, TwoPassHostMeta *h_meta,
                                  TenzzaJoinResultDesc *res, hipStream_t stream) {
    size_t exec_prb = temp_alloc;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_prb, d_probe_counts, d_probe_offsets,
                                            static_cast<size_t>(probe_rows + 1ULL), stream))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (need_build_matched) {
        CountUnmatchedBuildKernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, stream>>>(
            d_build_matched, build_rows, d_unm_flags);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        size_t exec_unm = temp_alloc;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_unm, d_unm_flags, d_unm_offsets,
                                                static_cast<size_t>(build_rows + 1ULL), stream))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipMemcpyAsync(&h_meta->total_unm_build, &d_unm_offsets[build_rows],
                                   sizeof(uint64_t), hipMemcpyDeviceToHost, stream))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    } else {
        h_meta->total_unm_build = 0ULL;
    }

    if (HipFail(hipMemcpyAsync(h_meta->flags, d_flags, sizeof(uint32_t) * 5u,
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(&h_meta->total_probe_out, &d_probe_offsets[probe_rows],
                               sizeof(uint64_t), hipMemcpyDeviceToHost, stream))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (d_pruned != nullptr) {
        if (HipFail(hipMemcpyAsync(&h_meta->pruned, d_pruned, sizeof(unsigned long long),
                                   hipMemcpyDeviceToHost, stream))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    } else {
        h_meta->pruned = 0ULL;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

    const uint64_t total_out = h_meta->total_probe_out + h_meta->total_unm_build;
    res->executed_variant = variant;
    res->max_chain_len_observed = h_meta->flags[0];
    res->bloom_pruned_rows = static_cast<uint64_t>(h_meta->pruned);
    res->out_match_count = total_out;

    if (h_meta->flags[2] != 0u) return TENZZA_JOIN_ERR_EXPR_OVERFLOW;
    if (h_meta->flags[1] != 0u) return TENZZA_JOIN_SINGLE_MULTI_MATCH;
    if (total_out == 0ULL) return TENZZA_JOIN_OK;
    if (total_out > effective_cap) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    if (!res->d_probe_row_ids_out) return TENZZA_JOIN_ERR_INVALID_ARG;
    if (join_kind != TENZZA_JOIN_SEMI && join_kind != TENZZA_JOIN_ANTI && !res->d_build_row_ids_out) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    return 1; // Positive sentinel: proceed to Pass 2 scatter.
}

int32_t HandleEmptySideJoin(uint64_t build_rows, uint64_t probe_rows, int32_t join_kind,
                            uint64_t effective_cap, int32_t variant, TenzzaJoinResultDesc *res,
                            int32_t device_id, bool bitmask_out = false) {
    res->executed_variant = variant;
    res->max_chain_len_observed = 0u;
    res->bloom_pruned_rows = 0ULL;

    auto run_fill = [&](uint64_t n, bool probe_side) -> int32_t {
        res->out_match_count = n;
        if (n == 0ULL) return TENZZA_JOIN_OK;
        if (n > effective_cap) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        if (!res->d_probe_row_ids_out ||
            ((!probe_side || join_kind != TENZZA_JOIN_ANTI) && !res->d_build_row_ids_out)) {
            return TENZZA_JOIN_ERR_INVALID_ARG;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        FillUnmatchedSideKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
            n, probe_side, res->d_probe_row_ids_out, res->d_build_row_ids_out);
        return (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream)))
                   ? TENZZA_JOIN_ERR_KERNEL_LAUNCH
                   : TENZZA_JOIN_OK;
    };

    if (probe_rows == 0ULL) {
        if (bitmask_out) { res->out_match_count = 0ULL; return TENZZA_JOIN_OK; }
        return (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL)
                   ? run_fill(build_rows, false)
                   : (res->out_match_count = 0ULL, TENZZA_JOIN_OK);
    }
    if (bitmask_out) {
        if (!res->d_mark_valid_bits_out) return TENZZA_JOIN_ERR_INVALID_ARG;
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const size_t nw = static_cast<size_t>((probe_rows + 63ULL) >> 6u);
        if (join_kind == TENZZA_JOIN_SEMI) {
            if (HipFail(hipMemsetAsync(res->d_mark_valid_bits_out, 0, nw * sizeof(uint64_t), stream))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            res->out_match_count = 0ULL;
        } else {
            FillValidBitsAllOneKernel<<<GridBlocksFor(nw), kBlockThreads, 0, stream>>>(
                res->d_mark_valid_bits_out, probe_rows);
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            res->out_match_count = probe_rows;
        }
        return HipFail(hipStreamSynchronize(stream)) ? TENZZA_JOIN_ERR_KERNEL_LAUNCH : TENZZA_JOIN_OK;
    }
    if (join_kind == TENZZA_JOIN_MARK) {
        if (!res->d_mark_values_out) return TENZZA_JOIN_ERR_INVALID_ARG;
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream) ||
            HipFail(hipMemsetAsync(res->d_mark_values_out, 0, static_cast<size_t>(probe_rows), stream))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (res->d_mark_valid_bits_out) {
            FillValidBitsAllOneKernel<<<GridBlocksFor((probe_rows + 63ULL) >> 6u), kBlockThreads, 0,
                                        stream>>>(res->d_mark_valid_bits_out, probe_rows);
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        res->out_match_count = probe_rows;
        return TENZZA_JOIN_OK;
    }
    if (join_kind == TENZZA_JOIN_INNER || join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_SEMI) {
        res->out_match_count = 0ULL;
        return TENZZA_JOIN_OK;
    }
    return run_fill(probe_rows, true);
}

int32_t PrepareTwoPassCommon(const JoinKeysBundleDev &kb_h, const ResidualBundleDev &rb_h,
                             uint64_t build_rows, uint64_t probe_rows, int32_t join_kind,
                             bool with_pruned, size_t extra_temp, size_t extra_dev,
                             tenzza::runtime::arena_pool::ExecSlotLease &sc, DefaultStreamFence &fence,
                             BumpAlloc &ba_out, TwoPassCommonBufs &c, int32_t device_id,
                             bool probe_only = false, bool single_pass = false) {
    const bool is_mark = (join_kind == TENZZA_JOIN_MARK);
    const bool need_offsets = !is_mark && !probe_only && !single_pass;
    const bool need_first = join_kind == TENZZA_JOIN_SEMI && !probe_only && !single_pass;
    const bool need_bm = (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);
    const size_t prb1 = static_cast<size_t>(probe_rows + 1ULL);
    const size_t bld1 = static_cast<size_t>(build_rows + 1ULL);
    c.bm_words = static_cast<size_t>((build_rows + 31ULL) >> 5u);

    size_t t_prb = 0u, t_unm = 0u;
    if ((probe_only && HipFail(tenzza::runtime::prim::SelectFlagged(
                         nullptr, t_prb, ProbeRowIterator(0), static_cast<uint8_t *>(nullptr),
                         static_cast<int32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
                         static_cast<size_t>(probe_rows), nullptr))) ||
        (need_offsets && HipFail(tenzza::runtime::prim::ExclusiveSum(
                         nullptr, t_prb, static_cast<const uint64_t *>(nullptr),
                         static_cast<uint64_t *>(nullptr), prb1, nullptr))) ||
        (need_bm && HipFail(tenzza::runtime::prim::ExclusiveSum(
                        nullptr, t_unm, static_cast<const uint64_t *>(nullptr),
                        static_cast<uint64_t *>(nullptr), bld1, nullptr)))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    c.temp_alloc = AlignUp(std::max({extra_temp, t_prb, t_unm, kScratchAlign}));
    size_t need_dev = extra_dev + AlignUp(sizeof(JoinKeysBundleDev)) +
                      (rb_h.active ? AlignUp(sizeof(ResidualBundleDev)) : 0u) +
                      kScratchAlign * 4u + c.temp_alloc;
    if ((probe_only && !AddRegion(need_dev, prb1, sizeof(uint8_t))) ||
        (need_offsets && (!AddRegion(need_dev, prb1, sizeof(uint64_t)) ||
                      !AddRegion(need_dev, prb1, sizeof(uint64_t)))) ||
        (need_first && !AddRegion(need_dev, static_cast<size_t>(probe_rows), sizeof(int32_t))) ||
        (need_bm && (!AddRegion(need_dev, c.bm_words, sizeof(uint32_t)) ||
                     !AddRegion(need_dev, bld1, sizeof(uint64_t)) ||
                     !AddRegion(need_dev, bld1, sizeof(uint64_t))))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    const size_t need_host = AlignUp(sizeof(JoinKeysBundleDev), 64u) +
                             AlignUp(sizeof(ResidualBundleDev), 64u) +
                             AlignUp(sizeof(TwoPassHostMeta), 64u);
    sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

    ba_out = BumpAlloc(sc.d_base(), sc.d_cap());
    c.d_kb = ba_out.Alloc<JoinKeysBundleDev>(1u);
    c.d_rb = rb_h.active ? ba_out.Alloc<ResidualBundleDev>(1u) : nullptr;
    c.d_flags = ba_out.Alloc<uint32_t>(5u);
    c.d_pruned = with_pruned ? ba_out.Alloc<unsigned long long>(1u) : nullptr;
    c.d_keep = probe_only ? ba_out.Alloc<uint8_t>(prb1) : nullptr;
    c.d_pcnt = need_offsets ? ba_out.Alloc<uint64_t>(prb1) : nullptr;
    c.d_poff = need_offsets ? ba_out.Alloc<uint64_t>(prb1) : nullptr;
    c.d_sfirst = need_first ? ba_out.Alloc<int32_t>(static_cast<size_t>(probe_rows)) : nullptr;
    c.d_bmatched = need_bm ? ba_out.Alloc<uint32_t>(c.bm_words) : nullptr;
    c.d_uflags = need_bm ? ba_out.Alloc<uint64_t>(bld1) : nullptr;
    c.d_uoffs = need_bm ? ba_out.Alloc<uint64_t>(bld1) : nullptr;
    c.d_temp = ba_out.AllocBytes(c.temp_alloc);
    if (!c.d_kb || (rb_h.active && !c.d_rb) || !c.d_flags || (with_pruned && !c.d_pruned) ||
        !c.d_temp || (probe_only && !c.d_keep) || (need_offsets && (!c.d_pcnt || !c.d_poff)) ||
        (need_first && !c.d_sfirst) ||
        (need_bm && (!c.d_bmatched || !c.d_uflags || !c.d_uoffs))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    const int32_t urc = UploadBundles(kb_h, rb_h, sc.h_meta(), c.d_kb, c.d_rb, stream);
    if (urc != TENZZA_JOIN_OK) return urc;
    if (HipFail(hipMemsetAsync(c.d_flags, 0, sizeof(uint32_t) * 5u, stream)) ||
        (with_pruned && HipFail(hipMemsetAsync(c.d_pruned, 0, sizeof(unsigned long long), stream))) ||
        (need_bm && HipFail(hipMemsetAsync(c.d_bmatched, 0, c.bm_words * sizeof(uint32_t), stream)))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    c.h_meta = reinterpret_cast<TwoPassHostMeta *>(
        sc.h_meta() + AlignUp(sizeof(JoinKeysBundleDev), 64u) + AlignUp(sizeof(ResidualBundleDev), 64u));
    return TENZZA_JOIN_OK;
}

int32_t LaunchScatterSemiAnti(uint64_t probe_rows, const uint64_t *d_poff,
                              const int32_t *d_sfirst, bool is_semi,
                              int32_t *d_probe_out, int32_t *d_build_out,
                              hipStream_t stream) {
    ScatterSemiAntiKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, stream>>>(
        probe_rows, d_poff, d_sfirst, is_semi, d_probe_out, d_build_out);
    return HipFail(hipGetLastError()) ? TENZZA_JOIN_ERR_KERNEL_LAUNCH : TENZZA_JOIN_OK;
}

int32_t FinishUnmatchedAndSync(uint64_t build_rows, bool need_bm, const TwoPassCommonBufs &c,
                               TenzzaJoinResultDesc *res, hipStream_t stream) {
    if (need_bm && c.h_meta->total_unm_build > 0ULL) {
        ScatterUnmatchedBuildKernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, stream>>>(
            build_rows, c.d_uoffs, c.h_meta->total_probe_out, res->d_probe_row_ids_out,
            res->d_build_row_ids_out);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    return HipFail(hipStreamSynchronize(stream)) ? TENZZA_JOIN_ERR_KERNEL_LAUNCH : TENZZA_JOIN_OK;
}

int32_t FinishSinglePassCheckAndUnmatched(uint64_t build_rows, int32_t join_kind, int32_t variant,
                                          uint64_t effective_cap, bool need_bm,
                                          const unsigned long long *d_write_pos,
                                          const TwoPassCommonBufs &c, TenzzaJoinResultDesc *res,
                                          hipStream_t stream) {
    if (need_bm) {
        CountUnmatchedBuildKernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, stream>>>(
            c.d_bmatched, build_rows, c.d_uflags);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        size_t exec_unm = c.temp_alloc;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                c.d_temp, exec_unm, c.d_uflags, c.d_uoffs,
                static_cast<size_t>(build_rows + 1ULL), stream)) ||
            HipFail(hipMemcpyAsync(&c.h_meta->total_unm_build, &c.d_uoffs[build_rows],
                                   sizeof(uint64_t), hipMemcpyDeviceToHost, stream))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    } else {
        c.h_meta->total_unm_build = 0ULL;
    }
    if (HipFail(hipMemcpyAsync(c.h_meta->flags, c.d_flags, sizeof(uint32_t) * 5u,
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(&c.h_meta->total_probe_out, d_write_pos,
                               sizeof(unsigned long long), hipMemcpyDeviceToHost, stream)) ||
        (c.d_pruned != nullptr &&
         HipFail(hipMemcpyAsync(&c.h_meta->pruned, c.d_pruned, sizeof(unsigned long long),
                                hipMemcpyDeviceToHost, stream))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (c.d_pruned == nullptr) c.h_meta->pruned = 0ULL;

    const uint64_t total_out = c.h_meta->total_probe_out + c.h_meta->total_unm_build;
    res->executed_variant = variant;
    res->max_chain_len_observed = c.h_meta->flags[0];
    res->bloom_pruned_rows = static_cast<uint64_t>(c.h_meta->pruned);
    res->out_match_count = total_out;

    if (c.h_meta->flags[2] != 0u) return TENZZA_JOIN_ERR_EXPR_OVERFLOW;
    if (c.h_meta->flags[1] != 0u) return TENZZA_JOIN_SINGLE_MULTI_MATCH;
    if (total_out == 0ULL) return TENZZA_JOIN_OK;
    if (total_out > effective_cap) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    if (!res->d_probe_row_ids_out) return TENZZA_JOIN_ERR_INVALID_ARG;
    if (join_kind != TENZZA_JOIN_SEMI && join_kind != TENZZA_JOIN_ANTI && !res->d_build_row_ids_out) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    return FinishUnmatchedAndSync(build_rows, need_bm, c, res, stream);
}

} // namespace tenzza::join::spec

// Exported Pure-C ABI Entry Points (tenzza_join_bloom_build, tenzza_join_bloom_destroy)
extern "C" {

int32_t tenzza_join_bloom_build(const TenzzaTableDesc *build_table,
                                         const TenzzaJoinKeySpec *keys, uint32_t num_keys,
                                         TenzzaJoinBloomFilterHandle *bloom_out, int32_t device_id) {
    using namespace tenzza::join::spec;
    if (!build_table || !keys || !bloom_out || num_keys == 0u ||
        num_keys > TENZZA_JOIN_MAX_KEYS || build_table->num_cols == 0u || !build_table->cols) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_JOIN_OK) return drc;

    const uint64_t build_rows = build_table->row_count;
    std::vector<std::shared_ptr<void>> pins;
    BloomBuildMetaDev meta_h{};
    uint32_t equi_cnt = 0u;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (keys[k].collation_is_non_binary != 0u) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
        if (keys[k].has_expr_key != 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
        if (keys[k].build_col_idx >= build_table->num_cols) return TENZZA_JOIN_ERR_INVALID_ARG;
        const TenzzaColumnView &v = build_table->cols[keys[k].build_col_idx];
        BloomBuildKeyColDev kdev{};
        const int32_t vrc = ResolveBloomBuildKeyCol(
            v, build_rows, keys[k].is_not_distinct_from, device_id, pins, kdev);
        if (vrc != TENZZA_JOIN_OK) return vrc;
        if (keys[k].cmp_op == TENZZA_JOIN_CMP_EQ) meta_h.keys[equi_cnt++] = kdev;
    }
    if (equi_cnt == 0u) return TENZZA_JOIN_ERR_INVALID_ARG;
    meta_h.num_keys = equi_cnt;
    meta_h.track_zonemap =
        (build_rows > 0ULL && equi_cnt == 1u && IsSignedIntDType(meta_h.keys[0].dtype)) ? 1u : 0u;

    std::memset(bloom_out, 0, sizeof(*bloom_out));
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint64_t block_bytes =
        static_cast<uint64_t>(tenzza::join::codec::kBloomBlockWords) * sizeof(uint32_t);
    const uint64_t max_l2_blocks = std::max<uint64_t>(16ULL, prof.SipBloomMaxBytes() / block_bytes);
    const uint64_t num_blocks =
        std::min<uint64_t>(std::max<uint64_t>(16ULL, (build_rows + 15ULL) / 16ULL), max_l2_blocks);
    size_t bloom_bytes = 0u;
    if (MulOverflow(static_cast<size_t>(num_blocks), static_cast<size_t>(block_bytes), &bloom_bytes)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    uint32_t *d_bloom = nullptr;
    if (HipFail(hipMalloc(&d_bloom, bloom_bytes))) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    auto fail_free = [&](int32_t rc) { (void)hipFree(d_bloom); std::memset(bloom_out, 0, sizeof(*bloom_out)); return rc; };

    const size_t need_dev = AlignUp(sizeof(BloomBuildMetaDev)) + kScratchAlign * 2u;
    const size_t need_host = AlignUp(sizeof(BloomBuildMetaDev), 64u) + 128u;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return fail_free(TENZZA_JOIN_ERR_DEVICE_ALLOC);
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream) || HipFail(hipMemsetAsync(d_bloom, 0, bloom_bytes, stream))) {
        return fail_free(TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    }
    bloom_out->d_bloom_words = d_bloom;
    bloom_out->num_blocks = num_blocks;
    bloom_out->build_row_count = build_rows;
    bloom_out->device_id = device_id;
    if (build_rows == 0ULL) return HipFail(hipStreamSynchronize(stream)) ? fail_free(TENZZA_JOIN_ERR_KERNEL_LAUNCH) : TENZZA_JOIN_OK;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<BloomBuildMetaDev>(1u);
    auto *d_minmax = ba.Alloc<int64_t>(2u);
    auto *d_ctrl = ba.Alloc<uint32_t>(2u); // [0]=has_zm, [1]=sample_pop
    if (!d_meta || !d_minmax || !d_ctrl) return fail_free(TENZZA_JOIN_ERR_DEVICE_ALLOC);

    uint8_t *h_ptr = sc.h_meta();
    std::memcpy(h_ptr, &meta_h, sizeof(BloomBuildMetaDev));
    auto *h_zm = reinterpret_cast<int64_t *>(h_ptr + AlignUp(sizeof(BloomBuildMetaDev), 64u));
    auto *h_ctrl = reinterpret_cast<uint32_t *>(h_zm + 2);
    h_zm[0] = INT64_MAX; h_zm[1] = INT64_MIN; h_ctrl[0] = 0u; h_ctrl[1] = 0u;
    if (HipFail(hipMemcpyAsync(d_meta, h_ptr, sizeof(BloomBuildMetaDev), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_minmax, h_zm, sizeof(int64_t) * 2u, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(d_ctrl, 0, sizeof(uint32_t) * 2u, stream))) {
        return fail_free(TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    }
    BuildBloomAndZoneMapKernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, stream>>>(
        d_meta, build_rows, d_bloom, num_blocks, d_minmax, d_ctrl);
    SampleBloomFillKernel<<<1u, kBlockThreads, 0, stream>>>(d_bloom, num_blocks, d_ctrl + 1u);
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_zm, d_minmax, sizeof(int64_t) * 2u, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(h_ctrl, d_ctrl, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return fail_free(TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    }
    if (meta_h.track_zonemap != 0u && h_ctrl[0] != 0u) {
        bloom_out->has_i64_zonemap = 1u; bloom_out->min_i64 = h_zm[0]; bloom_out->max_i64 = h_zm[1];
    }
    const uint64_t sample_blocks = std::min<uint64_t>(num_blocks, 256ULL);
    const double fill = static_cast<double>(h_ctrl[1]) /
                        static_cast<double>(sample_blocks * static_cast<uint64_t>(tenzza::join::codec::kBloomBlockWords) * 32ULL);
    const double fp = fill * fill * fill * fill;
    bloom_out->bloom_fp_pct = static_cast<uint8_t>(std::min<double>(100.0, fp * 100.0 + 0.5));
    return TENZZA_JOIN_OK;
}

int32_t tenzza_join_bloom_destroy(TenzzaJoinBloomFilterHandle *bloom_inout) {
    using namespace tenzza::join::spec;
    if (!bloom_inout) return TENZZA_JOIN_ERR_INVALID_ARG;
    if (bloom_inout->d_bloom_words != nullptr) {
        int cnt = 0;
        if (!HipFail(hipGetDeviceCount(&cnt)) && bloom_inout->device_id >= 0 && bloom_inout->device_id < cnt) {
            (void)hipSetDevice(bloom_inout->device_id);
        }
        (void)hipFree(bloom_inout->d_bloom_words);
    }
    std::memset(bloom_inout, 0, sizeof(*bloom_inout));
    return TENZZA_JOIN_OK;
}

} // extern "C"
