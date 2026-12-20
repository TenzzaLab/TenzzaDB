// SPDX-License-Identifier: Apache-2.0
// Pure native GPU Sideways Information Passing (SIP) Blocked Bloom + Signed-Int ZoneMap
// probe kernel emitting an LSB-first surviving-row bitmask with 0 false negatives.
// Exports ONLY:
//   - tenzza_join_bloom_probe_bitmask
// Supports FLAT, FIXED_COMP_REF, VARCHAR_NATIVE_REF (LocalDict/FSST/Uncomp/Flat),
// and VARCHAR_DICT_REF probe key columns with exact hash parity against
// tenzza_join_bloom_build (join_semi_bloom_skew.hip).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "tenzza_expr_api.h"
#include "tenzza_join_api.h"
#include "ops/join/join_key_codec.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::join::sip {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;

inline size_t AlignUp(size_t n, size_t a = kScratchAlign) {
    return (n + a - 1u) & ~(a - 1u);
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

inline int32_t ValidateDevice(int32_t dev) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0 || dev < 0 || dev >= count ||
        HipFail(hipSetDevice(dev))) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    return TENZZA_JOIN_OK;
}

inline bool IsValidDType(int32_t dt) {
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I128;
}

__host__ __device__ inline bool IsSignedIntDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64;
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t stream) {
        return !HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming)) &&
               !HipFail(hipEventRecord(ev, nullptr)) &&
               !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev != nullptr) (void)hipEventDestroy(ev);
    }
};

struct StreamSyncGuard {
    hipStream_t stream = nullptr;
    bool dirty = false;
    explicit StreamSyncGuard(hipStream_t st) : stream(st) {}
    ~StreamSyncGuard() {
        if (dirty && stream != nullptr) (void)hipStreamSynchronize(stream);
    }
};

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
    T *Alloc(size_t cnt) {
        if (cnt != 0u && sizeof(T) > (std::numeric_limits<size_t>::max() / cnt)) return nullptr;
        return static_cast<T *>(AllocBytes(cnt * sizeof(T)));
    }
};

struct SipProbeKeyColDev {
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

struct SipProbeMetaDev {
    SipProbeKeyColDev keys[TENZZA_JOIN_MAX_KEYS];
    const uint32_t *d_bloom_words;
    uint64_t num_blocks;
    int64_t min_i64;
    int64_t max_i64;
    uint32_t num_keys;
    uint8_t check_zonemap;
    uint8_t _pad[3];
};

// Exact FNV-1a + SplitMix64 string hash matching tenzza::join::codec::HashAndPrefixString.
__device__ __forceinline__ uint64_t SipHashBytesFnv1a(const uint8_t *ptr, uint32_t len) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(ptr[i]);
        h *= 0x100000001B3ULL;
    }
    return tenzza::join::codec::SplitMix64(h ^ (static_cast<uint64_t>(len) << 32u));
}

__device__ __forceinline__ uint64_t SipHashFsstFnv1a(const uint8_t *cbytes, uint32_t clen,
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

__device__ __forceinline__ int64_t SipReadSignedNarrowI64(const void *data, uint8_t width,
                                                          uint64_t row) {
    if (width == 1u) return static_cast<int64_t>(static_cast<const int8_t *>(data)[row]);
    if (width == 2u) return static_cast<int64_t>(static_cast<const int16_t *>(data)[row]);
    if (width == 4u) return static_cast<int64_t>(static_cast<const int32_t *>(data)[row]);
    return static_cast<const int64_t *>(data)[row];
}

// Evaluates single-key validity, canonical 64-bit hash (bit-exact with HashSingleKeyValue),
// and signed int64 value (populated when col.dtype is I8/I16/I32/I64 and valid).
__device__ __forceinline__ void SipEvalSingleKey(const SipProbeKeyColDev &col, uint64_t row,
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
                hash_out = SipHashBytesFnv1a(nullptr, 0u);
            } else if (sp.is_fsst != 0u && sym != nullptr && slen != nullptr) {
                hash_out = SipHashFsstFnv1a(sp.ptr, sp.len, sym, slen);
            } else {
                hash_out = SipHashBytesFnv1a(sp.ptr, sp.len);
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
        hash_out = SipHashBytesFnv1a(ptr, len);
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
        const int64_t sv = SipReadSignedNarrowI64(col.data, col.fixed_width, row);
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

// Coalesced 256-row block SIP Bloom + ZoneMap probe kernel.
// Safe for in-place aliasing (d_out_bitmask == d_in_filter) and guarantees tail bits >= probe_rows
// in the final uint64_t word are strictly zeroed.
__global__ void ProbeBloomBitmaskKernel(const SipProbeMetaDev *__restrict__ meta,
                                        uint64_t probe_rows,
                                        const uint64_t *__restrict__ d_in_filter,
                                        uint64_t *__restrict__ d_out_bitmask,
                                        unsigned long long *__restrict__ d_surviving_count) {
    __shared__ uint8_t s_pass[kBlockThreads];
    __shared__ uint64_t s_cnt[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t num_keys = meta->num_keys;
    const bool check_zm = (meta->check_zonemap != 0u);
    const int64_t min_i64 = meta->min_i64;
    const int64_t max_i64 = meta->max_i64;
    const uint32_t *bloom_words = meta->d_bloom_words;
    const uint64_t num_blocks = meta->num_blocks;
    const uint64_t num_words = (probe_rows + 63ULL) >> 6u;
    const uint64_t aligned_rows =
        ((probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    uint64_t lane_surv = 0ULL;
    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < aligned_rows;
         blk += block_stride) {
        const uint64_t row = blk + tid;
        uint8_t pass = 0u;
        if (row < probe_rows) {
            bool alive = true;
            if (d_in_filter != nullptr) {
                alive = (((d_in_filter[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL);
            }
            if (alive) {
                uint64_t h = 0x243F6A8885A308D3ULL;
                bool keep = true;
                for (uint32_t k = 0u; k < num_keys; ++k) {
                    bool valid = false;
                    uint64_t kh = 0ULL;
                    int64_t sv = 0LL;
                    SipEvalSingleKey(meta->keys[k], row, valid, kh, sv);
                    if (!valid) {
                        if (meta->keys[k].is_not_distinct_from == 0u) {
                            keep = false;
                            break;
                        }
                        h = tenzza::join::codec::CombineHash64(
                            h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                    } else {
                        if (k == 0u && check_zm && (sv < min_i64 || sv > max_i64)) {
                            keep = false;
                            break;
                        }
                        h = tenzza::join::codec::CombineHash64(h, kh);
                    }
                }
                if (keep) {
                    if (h == 0ULL) h = 1ULL;
                    if (tenzza::join::codec::BloomBlockTest(bloom_words, num_blocks, h)) {
                        pass = 1u;
                    }
                }
            }
        }

        s_pass[tid] = pass;
        __syncthreads();

        if (tid < 4u) {
            const uint64_t word_idx = (blk >> 6u) + tid;
            if (word_idx < num_words) {
                uint64_t word = 0ULL;
                const uint32_t base = tid * 64u;
                for (uint32_t b = 0u; b < 64u; ++b) {
                    if (s_pass[base + b] != 0u) {
                        word |= (1ULL << b);
                    }
                }
                d_out_bitmask[word_idx] = word;
                lane_surv += static_cast<uint64_t>(
                    __popcll(static_cast<unsigned long long>(word)));
            }
        }
        __syncthreads();
    }

    if (d_surviving_count != nullptr) {
        if (tid < 4u) {
            s_cnt[tid] = lane_surv;
        }
        __syncthreads();
        if (tid == 0u) {
            const uint64_t blk_surv = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3];
            if (blk_surv > 0ULL) {
                atomicAdd(d_surviving_count, static_cast<unsigned long long>(blk_surv));
            }
        }
    }
}

int32_t ResolveSipProbeKeyCol(const TenzzaColumnView &v, uint64_t probe_rows, uint8_t is_ndf,
                              int32_t device_id, std::vector<std::shared_ptr<void>> &pins,
                              SipProbeKeyColDev &out) {
    out = SipProbeKeyColDev{};
    if (!IsValidDType(v.dtype) || (probe_rows > 0ULL && v.row_count != 0ULL && v.row_count != probe_rows)) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    out.dtype = v.dtype;
    out.is_not_distinct_from = is_ndf ? 1u : 0u;

    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        if (probe_rows > 0ULL) {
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
        if (probe_rows == 0ULL) return TENZZA_JOIN_OK;
        if (device_id != 0) return TENZZA_JOIN_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : probe_rows;
        TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry) return TENZZA_JOIN_ERR_INVALID_ARG;
        auto ff = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff || !ff->d_data || ff->rows < probe_rows) return TENZZA_JOIN_ERR_INVALID_ARG;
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
        if (probe_rows == 0ULL) return TENZZA_JOIN_OK;
        if (device_id != 0) return TENZZA_JOIN_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : probe_rows;
        TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry) return TENZZA_JOIN_ERR_INVALID_ARG;
        const auto flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get(), &v);
        if (flex.kind != 1 && flex.kind != 2) return TENZZA_JOIN_ERR_UNSUPPORTED;
        if (flex.kind == 1) {
            if (!entry->vnative || (v.d_indexed_row_ids == nullptr && entry->vnative->total_rows < probe_rows)) {
                return TENZZA_JOIN_ERR_INVALID_ARG;
            }
            out.has_nulls =
                (entry->vnative->has_null || entry->vnative->null_rows > 0ULL ||
                 v.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
        } else {
            if (!entry->vdict || (v.d_indexed_row_ids == nullptr && entry->vdict->total_rows < probe_rows)) {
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
        if (probe_rows == 0ULL) return TENZZA_JOIN_OK;
        TenzzaColumnView flat_v{};
        if (tenzza_dict_materialize_flat(&v, &flat_v, device_id) != TENZZA_EXPR_OK) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        pins.push_back(std::shared_ptr<TenzzaColumnView>(
            new TenzzaColumnView(flat_v), [device_id](TenzzaColumnView *p) {
                (void)tenzza_device_free(p->d_data, device_id);
                (void)tenzza_device_free(p->d_offs, device_id);
                (void)tenzza_device_free(p->d_lens, device_id);
                (void)tenzza_device_free(p->d_valid_bits, device_id);
                delete p;
            }));
        out.data = flat_v.d_data;
        out.offsets = flat_v.d_offs;
        out.lengths = flat_v.d_lens;
        out.valid_bits = flat_v.d_valid_bits;
        out.has_nulls = (flat_v.d_valid_bits != nullptr) ? 1u : 0u;
        return TENZZA_JOIN_OK;
    }

    return TENZZA_JOIN_ERR_UNSUPPORTED;
}

} // namespace
} // namespace tenzza::join::sip

extern "C" {

int32_t tenzza_join_bloom_probe_bitmask(const TenzzaJoinBloomFilterHandle *bloom,
                                                 const TenzzaTableDesc *probe_table,
                                                 const TenzzaJoinKeySpec *probe_keys,
                                                 uint32_t num_keys,
                                                 const uint64_t *d_in_filter_bitmask_or_null,
                                                 uint64_t *d_out_bitmask,
                                                 uint64_t *h_surviving_count_out,
                                                 int32_t device_id) {
    using namespace tenzza::join::sip;
    if (h_surviving_count_out != nullptr) *h_surviving_count_out = 0ULL;
    if (!bloom || !probe_table || !probe_keys || num_keys == 0u ||
        num_keys > TENZZA_JOIN_MAX_KEYS || probe_table->num_cols == 0u || !probe_table->cols) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    const uint64_t probe_rows = probe_table->row_count;
    if (probe_rows > 0ULL && !d_out_bitmask) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_JOIN_OK) return drc;

    // Validate all key specs and resolve resident compressed columns outside ExecSlotLease.
    std::vector<std::shared_ptr<void>> pins;
    SipProbeMetaDev meta_h{};
    uint32_t equi_cnt = 0u;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const TenzzaJoinKeySpec &ks = probe_keys[k];
        if (ks.collation_is_non_binary != 0u) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
        if (ks.has_expr_key != 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
        if (ks.probe_col_idx >= probe_table->num_cols) return TENZZA_JOIN_ERR_INVALID_ARG;
        const TenzzaColumnView &v = probe_table->cols[ks.probe_col_idx];
        SipProbeKeyColDev kdev{};
        const int32_t rrc = ResolveSipProbeKeyCol(
            v, probe_rows, ks.is_not_distinct_from, device_id, pins, kdev);
        if (rrc != TENZZA_JOIN_OK) return rrc;
        if (ks.cmp_op == TENZZA_JOIN_CMP_EQ) {
            meta_h.keys[equi_cnt++] = kdev;
        }
    }
    if (equi_cnt == 0u) return TENZZA_JOIN_ERR_INVALID_ARG;

    if (probe_rows == 0ULL) {
        return TENZZA_JOIN_OK;
    }

    const uint64_t num_words = (probe_rows + 63ULL) >> 6u;
    const size_t mask_bytes = static_cast<size_t>(num_words) * sizeof(uint64_t);

    // Empty build table -> O(1) zero bitmask and 0 surviving rows.
    if (bloom->build_row_count == 0ULL) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
        if (!sc) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_out_bitmask, 0, mask_bytes, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        return TENZZA_JOIN_OK;
    }

    if (!bloom->d_bloom_words || bloom->num_blocks == 0ULL) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }

    meta_h.d_bloom_words = static_cast<const uint32_t *>(bloom->d_bloom_words);
    meta_h.num_blocks = bloom->num_blocks;
    meta_h.min_i64 = bloom->min_i64;
    meta_h.max_i64 = bloom->max_i64;
    meta_h.num_keys = equi_cnt;
    meta_h.check_zonemap =
        (bloom->has_i64_zonemap != 0u && equi_cnt == 1u && IsSignedIntDType(meta_h.keys[0].dtype))
            ? 1u
            : 0u;

    const size_t need_dev = AlignUp(sizeof(SipProbeMetaDev)) + kScratchAlign;
    const size_t need_host = AlignUp(sizeof(SipProbeMetaDev), 64u) + 64u;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<SipProbeMetaDev>(1u);
    unsigned long long *d_surv =
        (h_surviving_count_out != nullptr) ? ba.Alloc<unsigned long long>(1u) : nullptr;
    if (!d_meta || (h_surviving_count_out != nullptr && !d_surv)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }

    uint8_t *h_ptr = sc.h_meta();
    std::memcpy(h_ptr, &meta_h, sizeof(SipProbeMetaDev));
    auto *h_surv = reinterpret_cast<unsigned long long *>(
        h_ptr + AlignUp(sizeof(SipProbeMetaDev), 64u));
    if (HipFail(hipMemcpyAsync(d_meta, h_ptr, sizeof(SipProbeMetaDev), hipMemcpyHostToDevice,
                               stream))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (d_surv != nullptr &&
        HipFail(hipMemsetAsync(d_surv, 0, sizeof(unsigned long long), stream))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(probe_rows);
    ProbeBloomBitmaskKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_meta, probe_rows, d_in_filter_bitmask_or_null, d_out_bitmask, d_surv);
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

    if (d_surv != nullptr &&
        HipFail(hipMemcpyAsync(h_surv, d_surv, sizeof(unsigned long long), hipMemcpyDeviceToHost,
                               stream))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    guard.dirty = false;

    if (h_surviving_count_out != nullptr) {
        *h_surviving_count_out = static_cast<uint64_t>(*h_surv);
    }
    return TENZZA_JOIN_OK;
}

} // extern "C"
