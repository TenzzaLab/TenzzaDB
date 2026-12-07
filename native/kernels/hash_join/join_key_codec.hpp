// SPDX-License-Identifier: Apache-2.0
// Frozen cross-module hash join key codec, 16-byte hash slot layout, Blocked Bloom helpers,
// and 3-stage exact verification (hash64 -> fixed keys -> len+Prefix64 -> exact byte eq).
// Portable across NVIDIA CUDA, AMD ROCm HIP (wave32/wave64), and host C++20/C++23 compilers.
#pragma once

#include "include/tqex_hash_join_v2_c_api.h"
#include "runtime/duckdb_semantics.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TQEX_JCODEC_HD __host__ __device__
#define TQEX_JCODEC_DEV __device__
#else
#define TQEX_JCODEC_HD
#define TQEX_JCODEC_DEV
#endif

namespace tqex_join_codec {

constexpr uint32_t kEmptyRowId = 0xFFFFFFFFu;
constexpr uint32_t kNoNextDup = 0xFFFFFFFFu;
constexpr uint32_t kBloomBlockWords = 16u; /* 512 bits = 64-byte L2 cache line */

// Exact 16-byte fixed hash slot enabling 128-bit coalesced device loads.
struct alignas(16) JoinHashSlot16 {
    uint64_t hash64;
    uint32_t build_row_id;
    uint32_t next_dup;
};

static_assert(sizeof(JoinHashSlot16) == 16u, "JoinHashSlot16 must be exactly 16 bytes");
static_assert(alignof(JoinHashSlot16) == 16u, "JoinHashSlot16 must be 16-byte aligned");

// Device-copyable hash table descriptor shared across join core and specialized modules.
struct JoinHashTableDesc {
    JoinHashSlot16 *d_slots;
    uint32_t *d_dup_next;
    uint32_t *d_build_matched_bits;
    uint64_t capacity_mask;
    uint64_t build_rows;
};

// Lightweight encoding-agnostic string accessor supporting Flat, Dictionary, and FSST encodings
// so heterogeneous VARCHAR columns (e.g. FSST vs LocalDict vs Flat vs GlobalDict) hash and
// compare byte-identically without forcing full-column decompression.
struct JoinStringAccessor {
    const uint8_t *char_arr;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint32_t *dict_codes;     // non-null when storage is dict-encoded (row -> dict entry)
    const uint64_t *fsst_symbols;   // non-null when char_arr holds FSST byte codes (<= 255)
    const uint8_t *fsst_sym_lens;   // 256-entry symbol byte lengths for FSST
    uint8_t encoding_kind;          // 0 = flat, 1 = dict_flat, 2 = fsst_flat, 3 = dict_fsst
    uint8_t _pad[7];
};

// Device-copyable single key column view.
struct JoinKeyColumnDevice {
    const void *data;
    const uint64_t *valid_bits;
    uint64_t row_count;
    int32_t dtype;
    uint8_t has_nulls;
    uint8_t is_not_distinct_from;
    uint8_t _pad[2];
    JoinStringAccessor str;
};

// ---------------------------------------------------------------------------
// Bitmask & Hash Mixing Primitives
// ---------------------------------------------------------------------------

TQEX_JCODEC_HD inline bool RowIsValid(const uint64_t *valid_bits, uint64_t row) {
    if (!valid_bits) {
        return true;
    }
    return ((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

TQEX_JCODEC_HD inline bool IsNotDistinctFromBit(uint32_t mask, uint32_t key_idx) {
    if (key_idx >= 32u) {
        return false;
    }
    return ((mask >> key_idx) & 1u) != 0u;
}

TQEX_JCODEC_HD inline uint64_t SplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

TQEX_JCODEC_HD inline uint64_t CombineHash64(uint64_t seed, uint64_t v) {
    return SplitMix64(seed ^ (v + 0x9E3779B97F4A7C15ULL + (seed << 6u) + (seed >> 2u)));
}

// ---------------------------------------------------------------------------
// Heterogeneous String Decoding, Prefix64, Hashing & Exact Byte Comparison
// ---------------------------------------------------------------------------

TQEX_JCODEC_HD inline uint32_t ResolveStringSlotRow(const JoinStringAccessor &acc, uint64_t row) {
    if (acc.dict_codes) {
        return acc.dict_codes[row];
    }
    return static_cast<uint32_t>(row);
}

TQEX_JCODEC_HD inline void GetEncodedStringSpan(const JoinStringAccessor &acc, uint64_t row,
                                                const uint8_t *&ptr_out, uint32_t &len_out) {
    const uint32_t slot = ResolveStringSlotRow(acc, row);
    const uint32_t off = acc.offsets ? acc.offsets[slot] : 0u;
    const uint32_t len =
        acc.lengths ? acc.lengths[slot] : (acc.offsets ? (acc.offsets[slot + 1u] - off) : 0u);
    ptr_out = acc.char_arr ? (acc.char_arr + off) : nullptr;
    len_out = len;
}

// Streaming byte iterator over either flat bytes or FSST-compressed bytes.
struct JoinStringByteCursor {
    const uint8_t *src;
    uint32_t src_len;
    uint32_t src_pos;
    const uint64_t *fsst_syms;
    const uint8_t *fsst_lens;
    uint64_t cur_sym_word;
    uint8_t cur_sym_rem;
    uint8_t cur_sym_idx;
    bool is_fsst;

    TQEX_JCODEC_HD inline void Init(const JoinStringAccessor &acc, uint64_t row) {
        GetEncodedStringSpan(acc, row, src, src_len);
        src_pos = 0u;
        fsst_syms = acc.fsst_symbols;
        fsst_lens = acc.fsst_sym_lens;
        cur_sym_word = 0ULL;
        cur_sym_rem = 0u;
        cur_sym_idx = 0u;
        is_fsst = (acc.encoding_kind == 2u || acc.encoding_kind == 3u) &&
                  (fsst_syms != nullptr) && (fsst_lens != nullptr);
    }

    TQEX_JCODEC_HD inline bool NextByte(uint8_t &byte_out) {
        if (!is_fsst) {
            if (src_pos >= src_len) {
                return false;
            }
            byte_out = src[src_pos++];
            return true;
        }
        if (cur_sym_rem > 0u) {
            byte_out = static_cast<uint8_t>((cur_sym_word >> (cur_sym_idx * 8u)) & 0xFFu);
            ++cur_sym_idx;
            --cur_sym_rem;
            return true;
        }
        if (src_pos >= src_len) {
            return false;
        }
        const uint8_t code = src[src_pos++];
        if (code == 255u) {
            if (src_pos >= src_len) {
                return false;
            }
            byte_out = src[src_pos++];
            return true;
        }
        const uint8_t slen = fsst_lens[code];
        if (slen == 0u) {
            return false;
        }
        cur_sym_word = fsst_syms[code];
        byte_out = static_cast<uint8_t>(cur_sym_word & 0xFFu);
        cur_sym_idx = 1u;
        cur_sym_rem = static_cast<uint8_t>(slen - 1u);
        return true;
    }
};

// Computes exact decoded byte length, 8-byte big-endian Prefix64, and canonical 64-bit hash
// identically across Flat, LocalDict, GlobalDict, and FSST string encodings.
TQEX_JCODEC_HD inline uint64_t HashAndPrefixString(const JoinStringAccessor &acc, uint64_t row,
                                                   uint32_t &decoded_len_out,
                                                   uint64_t &prefix64_out) {
    JoinStringByteCursor cur;
    cur.Init(acc, row);
    uint64_t h = 0xCBF29CE484222325ULL;
    uint64_t prefix = 0ULL;
    uint32_t n = 0u;
    uint8_t b = 0u;
    while (cur.NextByte(b)) {
        h ^= static_cast<uint64_t>(b);
        h *= 0x100000001B3ULL;
        if (n < 8u) {
            prefix |= static_cast<uint64_t>(b) << ((7u - n) * 8u);
        }
        ++n;
    }
    decoded_len_out = n;
    prefix64_out = prefix;
    return SplitMix64(h ^ (static_cast<uint64_t>(n) << 32u));
}

// Fast 3-stage string equality: (len + Prefix64) short-circuit -> exact byte verification.
TQEX_JCODEC_HD inline bool StringsEqualExact(const JoinStringAccessor &lhs, uint64_t lhs_row,
                                             const JoinStringAccessor &rhs, uint64_t rhs_row) {
    const bool lhs_flat = (lhs.encoding_kind <= 1u) || !lhs.fsst_symbols;
    const bool rhs_flat = (rhs.encoding_kind <= 1u) || !rhs.fsst_symbols;
    if (lhs_flat && rhs_flat) {
        const uint8_t *lp = nullptr;
        const uint8_t *rp = nullptr;
        uint32_t ll = 0u;
        uint32_t rl = 0u;
        GetEncodedStringSpan(lhs, lhs_row, lp, ll);
        GetEncodedStringSpan(rhs, rhs_row, rp, rl);
        if (ll != rl) {
            return false;
        }
        uint64_t lp64 = 0ULL;
        uint64_t rp64 = 0ULL;
        const uint32_t pbytes = (ll < 8u) ? ll : 8u;
        for (uint32_t i = 0u; i < pbytes; ++i) {
            lp64 |= static_cast<uint64_t>(lp[i]) << ((7u - i) * 8u);
            rp64 |= static_cast<uint64_t>(rp[i]) << ((7u - i) * 8u);
        }
        if (lp64 != rp64) {
            return false;
        }
        for (uint32_t i = pbytes; i < ll; ++i) {
            if (lp[i] != rp[i]) {
                return false;
            }
        }
        return true;
    }
    JoinStringByteCursor lc;
    JoinStringByteCursor rc;
    lc.Init(lhs, lhs_row);
    rc.Init(rhs, rhs_row);
    uint8_t lb = 0u;
    uint8_t rb = 0u;
    for (;;) {
        const bool l_ok = lc.NextByte(lb);
        const bool r_ok = rc.NextByte(rb);
        if (l_ok != r_ok) {
            return false;
        }
        if (!l_ok) {
            return true;
        }
        if (lb != rb) {
            return false;
        }
    }
}

// ---------------------------------------------------------------------------
// Canonical Multi-Key Hash Encoder & 3-Stage Exact Row Pair Verifier
//   - Canonical float/double hashing: NaN == NaN, -0.0 == +0.0
//   - IS NOT DISTINCT FROM: NULL hashes to fixed sentinel & matches NULL
//   - Standard equi-join: any NULL key marks row non-matchable (has_null_reject=true)
// ---------------------------------------------------------------------------

TQEX_JCODEC_HD inline uint64_t HashSingleKeyValue(const JoinKeyColumnDevice &col, uint64_t row) {
    switch (col.dtype) {
    case TQEX_TCR_I8:
        return SplitMix64(
            static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row])));
    case TQEX_TCR_I16:
        return SplitMix64(static_cast<uint64_t>(
            static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row])));
    case TQEX_TCR_I32:
        return SplitMix64(static_cast<uint64_t>(
            static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row])));
    case TQEX_TCR_I64:
        return SplitMix64(static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]));
    case TQEX_TCR_U8:
        return SplitMix64(static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row]));
    case TQEX_TCR_U16:
        return SplitMix64(static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[row]));
    case TQEX_TCR_U32:
        return SplitMix64(static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]));
    case TQEX_TCR_U64:
        return SplitMix64(static_cast<const uint64_t *>(col.data)[row]);
    case TQEX_TCR_BOOL:
        return SplitMix64(static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row] != 0u));
    case TQEX_TCR_F32:
        return SplitMix64(static_cast<uint64_t>(
            tqex_semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row])));
    case TQEX_TCR_F64:
        return SplitMix64(
            tqex_semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]));
    case TQEX_TCR_I128: {
        const TqexTcrI128 v = static_cast<const TqexTcrI128 *>(col.data)[row];
        return CombineHash64(SplitMix64(v.lo), SplitMix64(static_cast<uint64_t>(v.hi)));
    }
    case TQEX_TCR_VARCHAR: {
        uint32_t dlen = 0u;
        uint64_t pref = 0ULL;
        return HashAndPrefixString(col.str, row, dlen, pref);
    }
    default:
        return 0ULL;
    }
}

TQEX_JCODEC_HD inline uint64_t HashMultiKeyRow(const JoinKeyColumnDevice *keys, uint32_t num_keys,
                                               uint32_t is_ndf_mask, uint64_t row,
                                               bool &has_null_reject_out) {
    uint64_t h = 0x243F6A8885A308D3ULL;
    has_null_reject_out = false;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const bool valid = !keys[k].has_nulls || RowIsValid(keys[k].valid_bits, row);
        const bool ndf = keys[k].is_not_distinct_from != 0u || IsNotDistinctFromBit(is_ndf_mask, k);
        if (!valid) {
            if (!ndf) {
                has_null_reject_out = true;
                return 0ULL;
            }
            h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
        } else {
            h = CombineHash64(h, HashSingleKeyValue(keys[k], row));
        }
    }
    return (h == 0ULL) ? 1ULL : h;
}

TQEX_JCODEC_HD inline bool FixedKeyValuesEqual(const JoinKeyColumnDevice &bcol, uint64_t brow,
                                               const JoinKeyColumnDevice &pcol, uint64_t prow) {
    if (bcol.dtype != pcol.dtype) {
        return false;
    }
    switch (bcol.dtype) {
    case TQEX_TCR_I8:
        return static_cast<const int8_t *>(bcol.data)[brow] ==
               static_cast<const int8_t *>(pcol.data)[prow];
    case TQEX_TCR_I16:
        return static_cast<const int16_t *>(bcol.data)[brow] ==
               static_cast<const int16_t *>(pcol.data)[prow];
    case TQEX_TCR_I32:
        return static_cast<const int32_t *>(bcol.data)[brow] ==
               static_cast<const int32_t *>(pcol.data)[prow];
    case TQEX_TCR_I64:
        return static_cast<const int64_t *>(bcol.data)[brow] ==
               static_cast<const int64_t *>(pcol.data)[prow];
    case TQEX_TCR_U8:
        return static_cast<const uint8_t *>(bcol.data)[brow] ==
               static_cast<const uint8_t *>(pcol.data)[prow];
    case TQEX_TCR_U16:
        return static_cast<const uint16_t *>(bcol.data)[brow] ==
               static_cast<const uint16_t *>(pcol.data)[prow];
    case TQEX_TCR_U32:
        return static_cast<const uint32_t *>(bcol.data)[brow] ==
               static_cast<const uint32_t *>(pcol.data)[prow];
    case TQEX_TCR_U64:
        return static_cast<const uint64_t *>(bcol.data)[brow] ==
               static_cast<const uint64_t *>(pcol.data)[prow];
    case TQEX_TCR_BOOL:
        return (static_cast<const uint8_t *>(bcol.data)[brow] != 0u) ==
               (static_cast<const uint8_t *>(pcol.data)[prow] != 0u);
    case TQEX_TCR_F32:
        return tqex_semantics::FloatEqDuckDB(static_cast<const float *>(bcol.data)[brow],
                                             static_cast<const float *>(pcol.data)[prow]);
    case TQEX_TCR_F64:
        return tqex_semantics::DoubleEqDuckDB(static_cast<const double *>(bcol.data)[brow],
                                              static_cast<const double *>(pcol.data)[prow]);
    case TQEX_TCR_I128: {
        const TqexTcrI128 bv = static_cast<const TqexTcrI128 *>(bcol.data)[brow];
        const TqexTcrI128 pv = static_cast<const TqexTcrI128 *>(pcol.data)[prow];
        return bv.lo == pv.lo && bv.hi == pv.hi;
    }
    default:
        return false;
    }
}

// 3-Stage Exact Row Verification:
//   Stage 1: caller already verified hash64 match
//   Stage 2: check NULL/IS NOT DISTINCT FROM and fixed-width keys first (cheap register ops)
//   Stage 3: check VARCHAR keys via len+Prefix64 short-circuit -> exact byte verification
TQEX_JCODEC_HD inline bool VerifyJoinRowPairExact(const JoinKeyColumnDevice *build_keys,
                                                  uint64_t build_row,
                                                  const JoinKeyColumnDevice *probe_keys,
                                                  uint64_t probe_row, uint32_t num_keys,
                                                  uint32_t is_ndf_mask) {
    // Stage 2: NULL checks & fixed-width keys.
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const bool b_valid =
            !build_keys[k].has_nulls || RowIsValid(build_keys[k].valid_bits, build_row);
        const bool p_valid =
            !probe_keys[k].has_nulls || RowIsValid(probe_keys[k].valid_bits, probe_row);
        const bool ndf = build_keys[k].is_not_distinct_from != 0u ||
                         probe_keys[k].is_not_distinct_from != 0u ||
                         IsNotDistinctFromBit(is_ndf_mask, k);
        if (!b_valid || !p_valid) {
            if (ndf && !b_valid && !p_valid) {
                continue;
            }
            return false;
        }
        if (build_keys[k].dtype != TQEX_TCR_VARCHAR) {
            if (!FixedKeyValuesEqual(build_keys[k], build_row, probe_keys[k], probe_row)) {
                return false;
            }
        }
    }
    // Stage 3: variable-length VARCHAR keys (len + Prefix64 -> exact byte eq).
    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (build_keys[k].dtype != TQEX_TCR_VARCHAR) {
            continue;
        }
        const bool b_valid =
            !build_keys[k].has_nulls || RowIsValid(build_keys[k].valid_bits, build_row);
        const bool p_valid =
            !probe_keys[k].has_nulls || RowIsValid(probe_keys[k].valid_bits, probe_row);
        if (!b_valid && !p_valid) {
            continue; // Already validated as ndf in Stage 2.
        }
        if (!StringsEqualExact(build_keys[k].str, build_row, probe_keys[k].str, probe_row)) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// L2 Cache-Line Blocked Bloom Filter Helpers (512-bit blocks, 4-probe)
// ---------------------------------------------------------------------------

TQEX_JCODEC_HD inline uint64_t BloomBlockIndex(uint64_t hash64, uint64_t num_blocks) {
    return (num_blocks > 0ULL) ? (hash64 % num_blocks) : 0ULL;
}

TQEX_JCODEC_HD inline bool BloomBlockTest(const uint32_t *bloom_words, uint64_t num_blocks,
                                          uint64_t hash64) {
    if (!bloom_words || num_blocks == 0ULL) {
        return true;
    }
    const uint64_t blk = BloomBlockIndex(hash64, num_blocks);
    const uint32_t *base = bloom_words + blk * kBloomBlockWords;
    const uint64_t h2 = SplitMix64(hash64 ^ 0xA24BAED4963EE407ULL);
    const uint32_t b0 = static_cast<uint32_t>(hash64 & 511u);
    const uint32_t b1 = static_cast<uint32_t>((hash64 >> 16u) & 511u);
    const uint32_t b2 = static_cast<uint32_t>(h2 & 511u);
    const uint32_t b3 = static_cast<uint32_t>((h2 >> 16u) & 511u);
    return ((base[b0 >> 5u] >> (b0 & 31u)) & 1u) != 0u &&
           ((base[b1 >> 5u] >> (b1 & 31u)) & 1u) != 0u &&
           ((base[b2 >> 5u] >> (b2 & 31u)) & 1u) != 0u &&
           ((base[b3 >> 5u] >> (b3 & 31u)) & 1u) != 0u;
}

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
TQEX_JCODEC_DEV inline void BloomBlockInsertDevice(uint32_t *bloom_words, uint64_t num_blocks,
                                                   uint64_t hash64) {
    if (!bloom_words || num_blocks == 0ULL) {
        return;
    }
    const uint64_t blk = BloomBlockIndex(hash64, num_blocks);
    uint32_t *base = bloom_words + blk * kBloomBlockWords;
    const uint64_t h2 = SplitMix64(hash64 ^ 0xA24BAED4963EE407ULL);
    const uint32_t b0 = static_cast<uint32_t>(hash64 & 511u);
    const uint32_t b1 = static_cast<uint32_t>((hash64 >> 16u) & 511u);
    const uint32_t b2 = static_cast<uint32_t>(h2 & 511u);
    const uint32_t b3 = static_cast<uint32_t>((h2 >> 16u) & 511u);
    atomicOr(&base[b0 >> 5u], 1u << (b0 & 31u));
    atomicOr(&base[b1 >> 5u], 1u << (b1 & 31u));
    atomicOr(&base[b2 >> 5u], 1u << (b2 & 31u));
    atomicOr(&base[b3 >> 5u], 1u << (b3 & 31u));
}
#endif

} // namespace tqex_join_codec
