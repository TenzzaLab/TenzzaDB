// SPDX-License-Identifier: Apache-2.0
// Pure native GPU GPU Hash Join Build Engine: heterogeneous key materialization,
// multi-table expression validation, stage key/column preparation, and lock-free
// JoinHashSlot16 hash table construction & finalization kernels.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "ops/join/join_build_probe_internal.hpp"
#include "ops/join/join_probe_internal.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "storage/vnative_dict_view.hpp"

namespace tenzza::join::core {
namespace {

// ---------------------------------------------------------------------------
// 2. Heterogeneous Storage Resolution & Computed Key Evaluation
// ---------------------------------------------------------------------------

template <typename T, T kNullSentinel>
__global__ void PackValidNotEqKernel(const T *src, uint64_t rows, uint64_t *vb) {
    TENZZA_HJ_GSTRIDE(w, BitWords(rows)) {
        uint64_t m = 0ULL;
        const uint64_t b = w << 6u, lim = (b + 64ULL < rows) ? (b + 64ULL) : rows;
        for (uint64_t r = b; r < lim; ++r) if (src[r] != kNullSentinel) m |= (1ULL << (r - b));
        vb[w] = m;
    }
}
__global__ void MaterializeFlexStrPass1Kernel(tenzza::storage::internal::FlexStrColDev flex,
                                              uint64_t rows, uint32_t *lens, uint64_t *vb, U64 *tot) {
    TENZZA_HJ_GSTRIDE(w, BitWords(rows)) {
        uint64_t m = 0ULL; U64 wb = 0ULL;
        const uint64_t b = w << 6u, lim = (b + 64ULL < rows) ? (b + 64ULL) : rows;
        for (uint64_t r = b; r < lim; ++r) {
            const uint64_t *sym = nullptr; const uint8_t *sl = nullptr;
            const auto sp = tenzza::storage::internal::ReadFlexStrRowDev(flex, r, sym, sl);
            if (!sp.is_null) {
                m |= (1ULL << (r - b));
                const uint32_t dl = tenzza::storage::internal::VNativeRowDecodedLenDev(sp, sl);
                lens[r] = dl; wb += dl;
            } else { lens[r] = 0u; }
        }
        vb[w] = m;
        if (wb > 0ULL) atomicAdd(tot, wb);
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) lens[rows] = 0u;
}
__global__ void MaterializeFlexStrPass2Kernel(tenzza::storage::internal::FlexStrColDev flex,
                                              uint64_t rows, const uint32_t *offs, uint8_t *chars) {
    TENZZA_HJ_GSTRIDE(r, rows) {
        const uint64_t *sym = nullptr; const uint8_t *sl = nullptr;
        const auto sp = tenzza::storage::internal::ReadFlexStrRowDev(flex, r, sym, sl);
        if (!sp.is_null && sp.len > 0u) {
            (void)tenzza::storage::internal::VNativeRowCopyBytesDev(sp, sym, sl, chars, offs[r]);
        }
    }
}

__global__ void ConvertFixedCompWidthKernel(const void *src, uint8_t src_width, int32_t dst_dtype,
                                            uint64_t rows, void *dst) {
    TENZZA_HJ_GSTRIDE(r, rows) {
        int64_t sv = 0LL;
        if (src_width == 1u) sv = static_cast<int64_t>(static_cast<const int8_t *>(src)[r]);
        else if (src_width == 2u) sv = static_cast<int64_t>(static_cast<const int16_t *>(src)[r]);
        else if (src_width == 4u) sv = static_cast<int64_t>(static_cast<const int32_t *>(src)[r]);
        else sv = static_cast<const int64_t *>(src)[r];

        switch (dst_dtype) {
        case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[r] = (sv != 0LL) ? 1u : 0u; break;
        case TENZZA_DTYPE_I8:   static_cast<int8_t *>(dst)[r] = static_cast<int8_t>(sv); break;
        case TENZZA_DTYPE_I16:  static_cast<int16_t *>(dst)[r] = static_cast<int16_t>(sv); break;
        case TENZZA_DTYPE_I32:  static_cast<int32_t *>(dst)[r] = static_cast<int32_t>(sv); break;
        case TENZZA_DTYPE_I64:  static_cast<int64_t *>(dst)[r] = sv; break;
        case TENZZA_DTYPE_U8:   static_cast<uint8_t *>(dst)[r] = static_cast<uint8_t>(static_cast<uint64_t>(sv)); break;
        case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[r] = static_cast<uint16_t>(static_cast<uint64_t>(sv)); break;
        case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst)[r] = static_cast<uint32_t>(static_cast<uint64_t>(sv)); break;
        case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst)[r] = static_cast<uint64_t>(sv); break;
        default: break;
        }
    }
}

__global__ void InitHashSlotsKernel(JoinHashSlot16 *sl, uint64_t cap) {
    TENZZA_HJ_GSTRIDE(i, cap) { sl[i] = {0ULL, kEmptyRowId, 0u}; }
}
template <bool kDirect>
__global__ void BuildHTKernel(const JoinKeyColumnDevice *bkeys, uint32_t nk, uint32_t ndfm,
                              uint64_t brows, JoinHashSlot16 *sl, uint64_t mask,
                              uint32_t *dup_next, uint64_t *bhashes, uint32_t *b_has_null) {
    TENZZA_HJ_GSTRIDE(b, brows) {
        bool nr = false;
        const uint64_t h = HashMultiKeyRow(bkeys, nk, ndfm, b, nr);
        if constexpr (kDirect) bhashes[b] = h;
        if (nr) { if (b_has_null) atomicOr(b_has_null, 1u); dup_next[b] = kNoNextDup; continue; }
        uint64_t pos = h & mask;
        if constexpr (kDirect) {
            dup_next[b] = atomicExch(&sl[pos].build_row_id, static_cast<uint32_t>(b));
            atomicAdd(&sl[pos].next_dup, 1u);
        } else {
            for (;;) {
                const U64 oh = atomicCAS(reinterpret_cast<U64 *>(&sl[pos].hash64), 0ULL, static_cast<U64>(h));
                if (oh == 0ULL || oh == static_cast<U64>(h)) {
                    dup_next[b] = atomicExch(&sl[pos].build_row_id, static_cast<uint32_t>(b));
                    atomicAdd(&sl[pos].next_dup, 1u);
                    break;
                }
                pos = (pos + 1ULL) & mask;
            }
        }
    }
}
__global__ void FinalizeHTSlotsKernel(JoinHashSlot16 *sl, uint64_t cap, const uint32_t *dup_next,
                                      const uint64_t *dir_hashes, uint32_t *max_chain) {
    TENZZA_HJ_GSTRIDE(i, cap) {
        const uint32_t hd = sl[i].build_row_id;
        if (hd != kEmptyRowId) {
            if (max_chain && sl[i].next_dup > 0u) atomicMax(max_chain, sl[i].next_dup);
            if (dir_hashes) sl[i].hash64 = dir_hashes[hd];
            sl[i].next_dup = dup_next[hd];
        } else { sl[i].next_dup = kNoNextDup; }
    }
}

// Lock-free build-side key deduplication for pure-equi SEMI/ANTI/MARK joins.
// Publishes (h_hi << 32) | (b + 1) in a single atomicCAS so duplicate keys skip
// atomics after checking exact key equality against the first representative.
__global__ void BuildHTDedupKernel(const JoinKeyColumnDevice *bkeys, uint32_t nk, uint32_t ndfm,
                                   uint64_t brows, JoinHashSlot16 *sl, uint64_t mask,
                                   uint32_t *b_has_null) {
    TENZZA_HJ_GSTRIDE(b, brows) {
        bool nr = false;
        const uint64_t h = HashMultiKeyRow(bkeys, nk, ndfm, b, nr);
        if (nr) { if (b_has_null) atomicOr(b_has_null, 1u); continue; }
        const uint32_t h_hi = static_cast<uint32_t>(h >> 32u);
        const uint32_t h_lo = static_cast<uint32_t>(h);
        const U64 claim =
            (static_cast<U64>(h_hi) << 32u) | static_cast<U64>(static_cast<uint32_t>(b) + 1u);
        uint64_t pos = h & mask;
        for (;;) {
            U64 old = __hip_atomic_load(reinterpret_cast<const U64 *>(&sl[pos].hash64),
                                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (old == 0ULL) {
                old = atomicCAS(reinterpret_cast<U64 *>(&sl[pos].hash64), 0ULL, claim);
                if (old == 0ULL) {
                    sl[pos].next_dup = h_lo;
                    break;
                }
            }
            if (static_cast<uint32_t>(old >> 32u) == h_hi) {
                const uint32_t rep = static_cast<uint32_t>(old) - 1u;
                if (VerifyJoinRowPairExact(bkeys, rep, bkeys, b, nk, ndfm)) break;
            }
            pos = (pos + 1ULL) & mask;
        }
    }
}
__global__ void FinalizeHTDedupKernel(JoinHashSlot16 *sl, uint64_t cap, uint32_t *max_chain) {
    TENZZA_HJ_GSTRIDE(i, cap) {
        const uint64_t packed = sl[i].hash64;
        if (packed != 0ULL) {
            const uint32_t rep = static_cast<uint32_t>(packed) - 1u;
            sl[i].hash64 = (packed & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(sl[i].next_dup);
            sl[i].build_row_id = rep;
            sl[i].next_dup = kNoNextDup;
            if (max_chain) atomicMax(max_chain, 1u);
        } else {
            sl[i].build_row_id = kEmptyRowId;
            sl[i].next_dup = kNoNextDup;
        }
    }
}

__global__ void InitInlineDedupSlotsKernel(JoinHashSlot16 *sl, uint64_t cap) {
    TENZZA_HJ_GSTRIDE(i, cap) { sl[i] = {0ULL, kEmptyRowId, kNoNextDup}; }
}

template <bool kDirect>
__global__ void BuildHTInlineKeyKernel(JoinFixedKeyView bkey0, uint64_t brows,
                                       JoinHashSlot16 *sl, uint64_t mask,
                                       uint8_t inline_key_mode, uint32_t *dup_next,
                                       uint64_t *bkeys_dir, uint32_t *b_has_null) {
    const uint64_t cap = mask + 1ULL;
    TENZZA_HJ_GSTRIDE(b, brows) {
        bool nr = false;
        const uint64_t k0 = ReadCanonicalFixedKey64Fast(bkey0, b, nr);
        if constexpr (kDirect) bkeys_dir[b] = nr ? 0ULL : k0;
        if (nr) {
            if (b_has_null) atomicOr(b_has_null, 1u);
            dup_next[b] = kNoNextDup;
            continue;
        }
        if constexpr (kDirect) {
            const uint64_t pos = HashSingleFixedKey(k0) & mask;
            dup_next[b] = atomicExch(&sl[pos].build_row_id, static_cast<uint32_t>(b));
            atomicAdd(&sl[pos].next_dup, 1u);
        } else if (inline_key_mode == 2u && k0 == 0ULL) {
            dup_next[b] = atomicExch(&sl[cap].build_row_id, static_cast<uint32_t>(b));
            atomicAdd(&sl[cap].next_dup, 1u);
        } else {
            const uint64_t tag = EncodeInlineKeyTag(inline_key_mode, k0);
            uint64_t pos = HashSingleFixedKey(k0) & mask;
            for (;;) {
                const U64 oh = atomicCAS(reinterpret_cast<U64 *>(&sl[pos].hash64), 0ULL,
                                         static_cast<U64>(tag));
                if (oh == 0ULL || oh == static_cast<U64>(tag)) {
                    dup_next[b] = atomicExch(&sl[pos].build_row_id, static_cast<uint32_t>(b));
                    atomicAdd(&sl[pos].next_dup, 1u);
                    break;
                }
                pos = (pos + 1ULL) & mask;
            }
        }
    }
}

__global__ void BuildHTInlineKeyDedupKernel(JoinFixedKeyView bkey0, uint64_t brows,
                                            JoinHashSlot16 *sl, uint64_t mask,
                                            uint8_t inline_key_mode, uint32_t *b_has_null,
                                            uint32_t *max_chain) {
    __shared__ uint32_t s_any;
    if (threadIdx.x == 0u) s_any = 0u;
    __syncthreads();
    const uint64_t cap = mask + 1ULL;
    uint32_t local_any = 0u;
    TENZZA_HJ_GSTRIDE(b, brows) {
        bool nr = false;
        const uint64_t k0 = ReadCanonicalFixedKey64Fast(bkey0, b, nr);
        if (nr) {
            if (b_has_null) atomicOr(b_has_null, 1u);
            continue;
        }
        local_any = 1u;
        if (inline_key_mode == 2u && k0 == 0ULL) {
            atomicCAS(&sl[cap].build_row_id, kEmptyRowId, static_cast<uint32_t>(b));
            continue;
        }
        const uint64_t tag = EncodeInlineKeyTag(inline_key_mode, k0);
        uint64_t pos = HashSingleFixedKey(k0) & mask;
        for (;;) {
            U64 old = __hip_atomic_load(reinterpret_cast<const U64 *>(&sl[pos].hash64),
                                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (old == 0ULL) {
                old = atomicCAS(reinterpret_cast<U64 *>(&sl[pos].hash64), 0ULL,
                                static_cast<U64>(tag));
                if (old == 0ULL) {
                    sl[pos].build_row_id = static_cast<uint32_t>(b);
                    break;
                }
            }
            if (old == static_cast<U64>(tag)) break;
            pos = (pos + 1ULL) & mask;
        }
    }
    if (local_any != 0u) atomicOr(&s_any, 1u);
    __syncthreads();
    if (threadIdx.x == 0u && s_any != 0u && max_chain != nullptr) {
        atomicMax(max_chain, 1u);
    }
}

// O(D_dim) build-side dictionary pre-hash + integer-code HT build kernels for dict-encoded VARCHAR.
__global__ void HashBuildDictEntriesKernel(const JoinKeyColumnDevice *d_bk, uint8_t b_dict_mode,
                                           uint32_t b_dict_len, uint64_t *d_bdict_h64) {
    const JoinKeyColumnDevice &bcol = d_bk[0];
    TENZZA_HJ_GSTRIDE(e64, static_cast<uint64_t>(b_dict_len)) {
        const uint32_t e = static_cast<uint32_t>(e64);
        const uint8_t *ep = nullptr;
        uint32_t elen = 0u;
        bool e_null = false;
        if (b_dict_mode == 1u) {
            if (e > 0u) {
                const uint32_t off = bcol.str.offsets[e];
                elen = bcol.str.lengths ? bcol.str.lengths[e] : (bcol.str.offsets[e + 1u] - off);
                ep = (elen > 0u && bcol.str.char_arr) ? (bcol.str.char_arr + off) : nullptr;
            }
        } else if (b_dict_mode == 2u) {
            if (e > 0u) {
                const auto &fl = bcol.str.flex;
                elen = fl.d_dict_len[e];
                ep = (elen > 0u) ? (fl.d_dict_bytes + fl.d_dict_off[e]) : nullptr;
            }
        } else if (b_dict_mode == 3u) {
            if (bcol.str.dict_valid_bits != nullptr && !RowIsValid(bcol.str.dict_valid_bits, e)) {
                e_null = true;
            } else {
                const uint32_t off = bcol.str.offsets[e];
                elen = bcol.str.lengths ? bcol.str.lengths[e] : (bcol.str.offsets[e + 1u] - off);
                ep = (elen > 0u && bcol.str.char_arr) ? (bcol.str.char_arr + off) : nullptr;
            }
        }
        d_bdict_h64[e] = e_null ? 0ULL : HashSingleVarcharSpanJoin(ep, elen, nullptr, nullptr, false);
    }
}

__device__ __forceinline__ bool ReadBuildDictCodeDev(const JoinKeyColumnDevice &bcol,
                                                     uint8_t b_dict_mode, uint32_t b_dict_len,
                                                     uint64_t b, uint32_t &code_out) {
    if (b_dict_mode == 1u) {
        const uint32_t c = bcol.str.dict_codes[b];
        code_out = (c < b_dict_len) ? c : 0u;
        return true;
    }
    if (b_dict_mode == 2u) {
        uint64_t r_id = b;
        if (bcol.str.flex.d_row_ids != nullptr) {
            const int32_t m = bcol.str.flex.d_row_ids[b];
            if (m < 0) return false;
            r_id = static_cast<uint64_t>(m);
        }
        const uint32_t c = bcol.str.flex.d_dict_codes[r_id];
        if (c == 0xFFFFFFFFu) return false;
        code_out = (c < b_dict_len) ? c : 0u;
        return true;
    }
    return ResolveTransientDictCodeJoin(bcol.str, b, code_out) && code_out < b_dict_len;
}

template <bool kDirect>
__global__ void BuildHTDictVarcharKernel(const JoinKeyColumnDevice *d_bk, uint8_t b_dict_mode,
                                         uint32_t b_dict_len, const uint64_t *d_bdict_h64,
                                         uint64_t brows, JoinHashSlot16 *sl, uint64_t mask,
                                         uint32_t *dup_next, uint64_t *bhashes,
                                         uint32_t *b_has_null) {
    const JoinKeyColumnDevice &bcol = d_bk[0];
    TENZZA_HJ_GSTRIDE(b, brows) {
        uint32_t code = 0u;
        uint64_t h = 0ULL;
        const bool ok = ReadBuildDictCodeDev(bcol, b_dict_mode, b_dict_len, b, code);
        if (ok) h = d_bdict_h64[code];
        if constexpr (kDirect) bhashes[b] = h;
        if (h == 0ULL) {
            if (b_has_null) atomicOr(b_has_null, 1u);
            dup_next[b] = kNoNextDup;
            continue;
        }
        uint64_t pos = h & mask;
        if constexpr (kDirect) {
            dup_next[b] = atomicExch(&sl[pos].build_row_id, static_cast<uint32_t>(b));
            atomicAdd(&sl[pos].next_dup, 1u);
        } else {
            for (;;) {
                const U64 oh = atomicCAS(reinterpret_cast<U64 *>(&sl[pos].hash64), 0ULL,
                                         static_cast<U64>(h));
                if (oh == 0ULL || oh == static_cast<U64>(h)) {
                    dup_next[b] = atomicExch(&sl[pos].build_row_id, static_cast<uint32_t>(b));
                    atomicAdd(&sl[pos].next_dup, 1u);
                    break;
                }
                pos = (pos + 1ULL) & mask;
            }
        }
    }
}

__global__ void BuildHTDictVarcharDedupKernel(const JoinKeyColumnDevice *d_bk, uint8_t b_dict_mode,
                                              uint32_t b_dict_len, const uint64_t *d_bdict_h64,
                                              uint64_t brows, JoinHashSlot16 *sl, uint64_t mask,
                                              uint32_t *b_has_null) {
    const JoinKeyColumnDevice &bcol = d_bk[0];
    TENZZA_HJ_GSTRIDE(b, brows) {
        uint32_t code = 0u;
        uint64_t h = 0ULL;
        const bool ok = ReadBuildDictCodeDev(bcol, b_dict_mode, b_dict_len, b, code);
        if (ok) h = d_bdict_h64[code];
        if (h == 0ULL) {
            if (b_has_null) atomicOr(b_has_null, 1u);
            continue;
        }
        const uint32_t h_hi = static_cast<uint32_t>(h >> 32u);
        const uint32_t h_lo = static_cast<uint32_t>(h);
        const U64 claim =
            (static_cast<U64>(h_hi) << 32u) | static_cast<U64>(static_cast<uint32_t>(b) + 1u);
        uint64_t pos = h & mask;
        for (;;) {
            U64 old = __hip_atomic_load(reinterpret_cast<const U64 *>(&sl[pos].hash64),
                                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (old == 0ULL) {
                old = atomicCAS(reinterpret_cast<U64 *>(&sl[pos].hash64), 0ULL, claim);
                if (old == 0ULL) {
                    sl[pos].next_dup = h_lo;
                    break;
                }
            }
            if (static_cast<uint32_t>(old >> 32u) == h_hi) {
                const uint32_t rep = static_cast<uint32_t>(old) - 1u;
                uint32_t rep_code = 0u;
                if ((ReadBuildDictCodeDev(bcol, b_dict_mode, b_dict_len, rep, rep_code) &&
                     rep_code == code) ||
                    VerifyJoinRowPairExact(d_bk, rep, d_bk, b, 1u, 0u)) {
                    break;
                }
            }
            pos = (pos + 1ULL) & mask;
        }
    }
}

} // namespace

int32_t MaterializeColToFlat(const TenzzaColumnView &src, uint64_t rows, OwnedTempPool &pool,
                             TenzzaColumnView &out) {
    out = src;
    if (src.storage_kind == TENZZA_STORAGE_FLAT) return TENZZA_JOIN_OK;
    if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        TENZZA_HJ_CHK(src.dtype != TENZZA_DTYPE_VARCHAR, TENZZA_JOIN_ERR_INVALID_ARG);
        TenzzaColumnView flat_v{};
        const int32_t mrc = tenzza_dict_materialize_flat(&src, &flat_v, pool.device);
        TENZZA_HJ_CHK(mrc != TENZZA_EXPR_OK, TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        if (flat_v.d_data) pool.bufs.push_back(flat_v.d_data);
        if (flat_v.d_offs) pool.bufs.push_back(flat_v.d_offs);
        if (flat_v.d_lens) pool.bufs.push_back(flat_v.d_lens);
        if (flat_v.d_valid_bits) pool.bufs.push_back(flat_v.d_valid_bits);
        out = flat_v;
        return TENZZA_JOIN_OK;
    }
    TenzzaColKey ck{src.store_table_hash, src.store_table_rows ? src.store_table_rows : rows,
                              src.store_col_idx, 0u};
    auto entry = tenzza::storage::internal::Store().Find(ck);
    TENZZA_HJ_CHK(!entry, TENZZA_JOIN_ERR_INVALID_ARG);
    pool.pins.push_back(entry);

    if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        TENZZA_HJ_CHK(src.d_indexed_row_ids != nullptr, TENZZA_JOIN_ERR_UNSUPPORTED);
        const size_t expected_w = FixedWidth(src.dtype);
        TENZZA_HJ_CHK(expected_w == 0u || expected_w > 8u, TENZZA_JOIN_ERR_UNSUPPORTED);
        auto ff = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
        TENZZA_HJ_CHK(!ff, TENZZA_JOIN_ERR_DEVICE_ALLOC);
        TENZZA_HJ_CHK(ff->rows != rows, TENZZA_JOIN_ERR_INVALID_ARG);
        TENZZA_HJ_CHK(ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u,
                    TENZZA_JOIN_ERR_INVALID_ARG);
        if (src.dtype == TENZZA_DTYPE_F32 || src.dtype == TENZZA_DTYPE_F64) {
            TENZZA_HJ_CHK(static_cast<size_t>(ff->width) != expected_w, TENZZA_JOIN_ERR_INVALID_ARG);
        }
        pool.pins.push_back(ff);
        out.storage_kind = TENZZA_STORAGE_FLAT;
        out.row_count = rows;
        out.has_nulls = (ff->has_null || ff->d_valid != nullptr) ? 1u : 0u;
        out.d_valid_bits = nullptr;

        if (rows == 0ULL) {
            out.d_data = nullptr;
        } else if (static_cast<size_t>(ff->width) == expected_w) {
            TENZZA_HJ_CHK(!ff->d_data, TENZZA_JOIN_ERR_INVALID_ARG);
            out.d_data = ff->d_data;
        } else {
            TENZZA_HJ_CHK(!ff->d_data, TENZZA_JOIN_ERR_INVALID_ARG);
            size_t wide_bytes = 0u;
            TENZZA_HJ_CHK(MulOvf(static_cast<size_t>(rows), expected_w, &wide_bytes),
                        TENZZA_JOIN_ERR_INVALID_ARG);
            void *d_wide = pool.AllocBytes(wide_bytes);
            TENZZA_HJ_CHK(!d_wide, TENZZA_JOIN_ERR_DEVICE_ALLOC);
            pool.preparing = true;
            ConvertFixedCompWidthKernel<<<GridFor(rows), kBlockThreads>>>(
                ff->d_data, ff->width, src.dtype, rows, d_wide);
            TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
            out.d_data = d_wide;
        }

        if (ff->d_valid != nullptr && rows > 0ULL) {
            auto *vb = pool.Alloc<uint64_t>(BitWords(rows));
            TENZZA_HJ_CHK(!vb, TENZZA_JOIN_ERR_DEVICE_ALLOC);
            pool.preparing = true;
            PackValidNotEqKernel<uint8_t, 0u><<<GridFor(BitWords(rows)), kBlockThreads>>>(
                ff->d_valid, rows, vb);
            TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
            out.d_valid_bits = vb;
        }
        return TENZZA_JOIN_OK;
    }
    TENZZA_HJ_CHK(src.dtype != TENZZA_DTYPE_VARCHAR, TENZZA_JOIN_ERR_INVALID_ARG);
    const auto flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get(), &src);
    TENZZA_HJ_CHK(flex.kind == 0, TENZZA_JOIN_ERR_UNSUPPORTED);
    if (rows == 0ULL) {
        out = {}; out.dtype = TENZZA_DTYPE_VARCHAR; out.storage_kind = TENZZA_STORAGE_FLAT;
        return TENZZA_JOIN_OK;
    }
    auto *d_len = pool.Alloc<uint32_t>(rows + 1ULL), *d_off = pool.Alloc<uint32_t>(rows + 1ULL);
    auto *d_vb = pool.Alloc<uint64_t>(BitWords(rows));
    auto *d_tot = pool.Alloc<U64>(1u);
    TENZZA_HJ_CHK(!d_len || !d_off || !d_vb || !d_tot, TENZZA_JOIN_ERR_DEVICE_ALLOC);
    pool.preparing = true;
    TENZZA_HJ_CHK(HipFail(hipMemsetAsync(d_tot, 0, sizeof(U64), nullptr)), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    MaterializeFlexStrPass1Kernel<<<GridFor(BitWords(rows)), kBlockThreads>>>(flex, rows, d_len, d_vb, d_tot);
    U64 h_tot = 0ULL; size_t tb = 0u;
    TENZZA_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpy(&h_tot, d_tot, sizeof(h_tot), hipMemcpyDeviceToHost)) ||
                HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, tb, d_len, d_off, static_cast<size_t>(rows) + 1u, nullptr)),
                TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    void *d_tmp = pool.AllocBytes(tb);
    uint8_t *d_ch = h_tot ? pool.Alloc<uint8_t>(h_tot) : nullptr;
    TENZZA_HJ_CHK(!d_tmp || (h_tot && !d_ch), TENZZA_JOIN_ERR_DEVICE_ALLOC);
    TENZZA_HJ_CHK(HipFail(tenzza::runtime::prim::ExclusiveSum(d_tmp, tb, d_len, d_off, static_cast<size_t>(rows) + 1u, nullptr)),
                TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    if (h_tot) MaterializeFlexStrPass2Kernel<<<GridFor(rows), kBlockThreads>>>(flex, rows, d_off, d_ch);
    TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    out.storage_kind = TENZZA_STORAGE_FLAT;
    out.d_data = d_ch; out.d_offs = d_off; out.d_lens = d_len; out.d_valid_bits = d_vb;
    out.row_count = rows; out.byte_count = h_tot; out.has_nulls = 1u;
    return TENZZA_JOIN_OK;
}

int32_t BuildJoinKeyColumnDev(const TenzzaColumnView &col, uint64_t rows, uint8_t is_ndf,
                              OwnedTempPool &pool, JoinKeyColumnDevice &out) {
    out = JoinKeyColumnDevice{};
    out.row_count = rows; out.dtype = col.dtype; out.is_not_distinct_from = is_ndf ? 1u : 0u;
    TENZZA_HJ_CHK(col.dtype < TENZZA_DTYPE_I8 || col.dtype > TENZZA_DTYPE_I128 ||
                (rows > 0ULL && col.row_count != 0ULL && col.row_count != rows), TENZZA_JOIN_ERR_INVALID_ARG);

    if (col.storage_kind == TENZZA_STORAGE_FLAT) {
        if (rows > 0ULL) {
            TENZZA_HJ_CHK((col.dtype == TENZZA_DTYPE_VARCHAR && (!col.d_offs || (col.byte_count > 0ULL && !col.d_data))) ||
                        (col.dtype != TENZZA_DTYPE_VARCHAR && !col.d_data), TENZZA_JOIN_ERR_INVALID_ARG);
        }
        out.data = col.d_data; out.valid_bits = col.d_valid_bits; out.has_nulls = col.d_valid_bits ? 1u : 0u;
        if (col.dtype == TENZZA_DTYPE_VARCHAR) {
            out.str = JoinStringAccessor{};
            out.str.char_arr = static_cast<const uint8_t *>(col.d_data);
            out.str.offsets = col.d_offs;
            out.str.lengths = col.d_lens;
            out.str.encoding_kind = 0u;
        }
        return TENZZA_JOIN_OK;
    }

    if (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        TENZZA_HJ_CHK(col.dtype != TENZZA_DTYPE_VARCHAR, TENZZA_JOIN_ERR_UNSUPPORTED);
        if (rows > 0ULL) {
            TENZZA_HJ_CHK(!col.d_dict_codes, TENZZA_JOIN_ERR_INVALID_ARG);
            TENZZA_HJ_CHK(col.dict_cardinality > 0u &&
                              (!col.d_offs || (col.byte_count > 0ULL && !col.d_data)),
                          TENZZA_JOIN_ERR_INVALID_ARG);
        }
        out.valid_bits = col.d_valid_bits;
        out.has_nulls = 1u;
        out.str = JoinStringAccessor{};
        out.str.char_arr = static_cast<const uint8_t *>(col.d_data);
        out.str.offsets = col.d_offs;
        out.str.lengths = col.d_lens;
        out.str.dict_codes = col.d_dict_codes;
        out.str.dict_valid_bits = col.d_dict_valid_bits;
        out.str.row_valid_bits = col.d_valid_bits;
        out.str.indexed_row_ids = col.d_indexed_row_ids;
        out.str.dict_cardinality = col.dict_cardinality;
        out.str.encoding_kind = 5u;
        return TENZZA_JOIN_OK;
    }

    TenzzaColKey ck{col.store_table_hash, col.store_table_rows ? col.store_table_rows : rows,
                              col.store_col_idx, 0u};
    auto entry = tenzza::storage::internal::Store().Find(ck);
    TENZZA_HJ_CHK(!entry, TENZZA_JOIN_ERR_INVALID_ARG);
    pool.pins.push_back(entry);

    if (col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF &&
        col.dtype != TENZZA_DTYPE_VARCHAR && col.dtype != TENZZA_DTYPE_I128) {
        TENZZA_HJ_CHK(col.d_indexed_row_ids != nullptr, TENZZA_JOIN_ERR_UNSUPPORTED);
        const size_t expected_w = FixedWidth(col.dtype);
        TENZZA_HJ_CHK(expected_w == 0u || expected_w > 8u, TENZZA_JOIN_ERR_UNSUPPORTED);
        auto ff = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
        TENZZA_HJ_CHK(!ff, TENZZA_JOIN_ERR_DEVICE_ALLOC);
        TENZZA_HJ_CHK(ff->rows != rows, TENZZA_JOIN_ERR_INVALID_ARG);
        TENZZA_HJ_CHK(ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u,
                    TENZZA_JOIN_ERR_INVALID_ARG);
        if (col.dtype == TENZZA_DTYPE_F32 || col.dtype == TENZZA_DTYPE_F64) {
            TENZZA_HJ_CHK(static_cast<size_t>(ff->width) != expected_w, TENZZA_JOIN_ERR_INVALID_ARG);
        }
        TENZZA_HJ_CHK(rows > 0ULL && !ff->d_data, TENZZA_JOIN_ERR_INVALID_ARG);
        pool.pins.push_back(ff);
        out.data = ff->d_data;
        out.valid_u8 = (rows > 0ULL && ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        out.has_nulls = (out.valid_u8 != nullptr) ? 1u : 0u;
        out.valid_is_u8 = out.has_nulls;
        out.fixed_width = ff->width;
        return TENZZA_JOIN_OK;
    }

    if (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF && col.dtype == TENZZA_DTYPE_VARCHAR &&
        entry->layout == TENZZA_COL_VARCHAR_DICT && entry->vdict) {
        const auto &vd = *entry->vdict;
        TENZZA_HJ_CHK(col.d_indexed_row_ids == nullptr && vd.total_rows != rows, TENZZA_JOIN_ERR_INVALID_ARG);
        if (col.d_indexed_row_ids != nullptr || (rows > 0ULL && vd.null_rows > 0ULL)) {
            out.str.encoding_kind = 4u;
            out.str.flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get(), &col);
            out.has_nulls = (vd.null_rows > 0ULL || col.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
        } else {
            out.str = JoinStringAccessor{};
            out.str.char_arr = vd.d_dict_bytes;
            out.str.offsets = vd.d_dict_off;
            out.str.lengths = vd.d_dict_len;
            out.str.dict_codes = vd.d_row_codes;
            out.str.dict_cardinality = vd.num_unique;
            out.str.encoding_kind = 1u;
        }
        return TENZZA_JOIN_OK;
    }

    if (col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF && col.dtype == TENZZA_DTYPE_VARCHAR &&
        entry->layout == TENZZA_COL_VARCHAR_NATIVE_COMP && entry->vnative) {
        const auto &vn = *entry->vnative;
        TENZZA_HJ_CHK(col.d_indexed_row_ids == nullptr && vn.total_rows != rows, TENZZA_JOIN_ERR_INVALID_ARG);
        if (rows == 0ULL) {
            out.str.encoding_kind = 0u;
            return TENZZA_JOIN_OK;
        }
        if (col.d_indexed_row_ids == nullptr && vn.num_segs == 1u) {
            const auto &seg = vn.h_segs[0];
            if (tenzza::storage::IsFsstFlatSeg(seg) && tenzza::storage::HasFsstSymtable(seg) &&
                seg.valid_kind != TENZZA_VALID_ALL_NULL) {
                const size_t fb = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                out.str = JoinStringAccessor{};
                out.str.char_arr = vn.d_bytes + seg.bytes_off;
                out.str.offsets = vn.d_fsst_coffs + seg.fsst_row_off;
                out.str.lengths = vn.d_fsst_clens + seg.fsst_row_off;
                out.str.fsst_symbols = vn.d_fsst_syms + fb;
                out.str.fsst_sym_lens = vn.d_fsst_slens + fb;
                out.str.encoding_kind = 2u;
                if (seg.valid_kind == TENZZA_VALID_BITMASK && vn.d_valid_bits) {
                    out.valid_bits = vn.d_valid_bits + (seg.valid_off >> 3u); out.has_nulls = 1u;
                }
                return TENZZA_JOIN_OK;
            }
        }
        const auto flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get(), &col);
        if (flex.kind != 0) {
            bool any_null = (vn.has_null != 0u || vn.null_rows > 0ULL || col.indexed_allow_null_sentinel != 0u);
            for (uint32_t s = 0u; !any_null && s < vn.num_segs; ++s) {
                if (vn.h_segs[s].valid_kind != TENZZA_VALID_ALL_VALID) any_null = true;
            }
            out.str.encoding_kind = 4u;
            out.str.flex = flex;
            out.has_nulls = any_null ? 1u : 0u;
            return TENZZA_JOIN_OK;
        }
    }

    TenzzaColumnView flat{};
    const int32_t mrc = MaterializeColToFlat(col, rows, pool, flat);
    return (mrc != TENZZA_JOIN_OK) ? mrc : BuildJoinKeyColumnDev(flat, rows, is_ndf, pool, out);
}

int32_t EvalComputedKeyExpr(const TenzzaTableDesc &tbl, const TenzzaExprProgramDesc *prog,
                            int32_t dev, OwnedTempPool &pool, TenzzaColumnView &out) {
    TENZZA_HJ_CHK(!prog, TENZZA_JOIN_ERR_INVALID_ARG);
    TENZZA_HJ_CHK(prog->collation_is_non_binary != 0u, TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
    const uint64_t rows = tbl.row_count;
    out = TenzzaColumnView{};
    out.dtype = static_cast<int32_t>(prog->output_dtype); out.storage_kind = TENZZA_STORAGE_FLAT; out.row_count = rows;
    std::vector<TenzzaColumnView> flat_in(tbl.num_cols);
    for (uint32_t i = 0u; i < tbl.num_cols; ++i) {
        const int32_t rc = MaterializeColToFlat(tbl.cols[i], rows, pool, flat_in[i]);
        if (rc != TENZZA_JOIN_OK) return rc;
    }
    if (rows > 0ULL) {
        out.d_valid_bits = pool.Alloc<uint64_t>(BitWords(rows));
        if (prog->output_dtype == TENZZA_DTYPE_VARCHAR) {
            size_t cap = static_cast<size_t>(prog->string_pool_bytes) * static_cast<size_t>(rows) + 4096u;
            for (const auto &c : flat_in) if (c.dtype == TENZZA_DTYPE_VARCHAR) cap += c.byte_count;
            out.byte_count = std::min<size_t>(cap, 256ULL << 20);
            out.d_data = pool.AllocBytes(out.byte_count);
            out.d_offs = pool.Alloc<uint32_t>(rows + 1ULL);
            out.d_lens = pool.Alloc<uint32_t>(rows);
            TENZZA_HJ_CHK(!out.d_data || !out.d_offs || !out.d_lens || !out.d_valid_bits, TENZZA_JOIN_ERR_DEVICE_ALLOC);
        } else {
            const size_t w = FixedWidth(out.dtype);
            TENZZA_HJ_CHK(w == 0u, TENZZA_JOIN_ERR_UNSUPPORTED);
            out.d_data = pool.AllocBytes(static_cast<size_t>(rows) * w);
            TENZZA_HJ_CHK(!out.d_data || !out.d_valid_bits, TENZZA_JOIN_ERR_DEVICE_ALLOC);
        }
    }
    const bool micro = ((prog->flags & tenzza::expr::kProgFlagUsesInt128) != 0u) ||
                       prog->output_dtype == TENZZA_DTYPE_I128 || prog->max_live_regs > tenzza::expr::kExprE3MaxRegs;
    const int32_t rc = micro ? tenzza_expr_eval_microtile(prog, flat_in.data(), tbl.num_cols, nullptr, 0u, &out, dev)
                             : tenzza_expr_eval_vm(prog, flat_in.data(), tbl.num_cols, nullptr, 0u, &out, dev);
    return (rc == TENZZA_EXPR_OK) ? TENZZA_JOIN_OK
         : (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) ? TENZZA_JOIN_ERR_EXPR_OVERFLOW
         : (rc == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) ? TENZZA_JOIN_ERR_NON_BINARY_COLLATION
         : (rc == TENZZA_EXPR_ERR_DEVICE_ALLOC) ? TENZZA_JOIN_ERR_DEVICE_ALLOC
         : (rc == TENZZA_EXPR_ERR_UNSUPPORTED) ? TENZZA_JOIN_ERR_UNSUPPORTED : TENZZA_JOIN_ERR_INVALID_ARG;
}

int32_t ValidateMultiTableExpr(const TenzzaExprProgramDesc *prog,
                               const std::vector<TenzzaColumnView> &cols, int32_t exp_dt,
                               tenzza::expr::ExprProgramMeta &meta) {
    TENZZA_HJ_CHK(!prog, TENZZA_JOIN_ERR_INVALID_ARG);
    TENZZA_HJ_CHK(prog->collation_is_non_binary != 0u, TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
    TENZZA_HJ_CHK(exp_dt >= 0 && static_cast<int32_t>(prog->output_dtype) != exp_dt, TENZZA_JOIN_ERR_INVALID_ARG);
    if (prog->num_instructions == 0u || prog->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if ((prog->flags & tenzza::expr::kProgFlagUsesInt128) != 0u ||
        prog->output_dtype == TENZZA_DTYPE_I128 ||
        prog->max_live_regs > tenzza::expr::kExprE3MaxRegs) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    for (uint16_t pc = 0u; pc < prog->num_instructions; ++pc) {
        const uint8_t op = prog->instructions[pc].opcode;
        if (!IsSupportedMultiTableOpcode(op)) {
            return TENZZA_JOIN_ERR_UNSUPPORTED;
        }
        if (prog->instructions[pc].result_type == TENZZA_DTYPE_I128) {
            return TENZZA_JOIN_ERR_UNSUPPORTED;
        }
    }
    // Validation metadata is indexed by instruction. The device program
    // retains the original indices into the multi-table column descriptor.
    TenzzaExprProgramDesc checked{};
    uint8_t original[TENZZA_EXPR_MAX_INSTRUCTIONS];
    TENZZA_HJ_CHK(!CompactJoinProgramInputs(*prog, cols.size(), checked, original), TENZZA_JOIN_ERR_INVALID_ARG);
    std::vector<TenzzaColumnView> din(checked.num_inputs);
    for (size_t i = 0u; i < din.size(); ++i) {
        din[i] = cols[original[i]]; din[i].row_count = 0ULL; din[i].storage_kind = TENZZA_STORAGE_FLAT;
    }
    TenzzaColumnView ddst{};
    ddst.dtype = static_cast<int32_t>(prog->output_dtype); ddst.storage_kind = TENZZA_STORAGE_FLAT;
    uint64_t drows = 0ULL;
    const int32_t rc = tenzza::expr::ValidateAndAnalyzeProgram(
        &checked, din.data(), static_cast<uint32_t>(din.size()), nullptr, 0u, &ddst,
        tenzza::expr::kExprE3MaxRegs, false, meta, drows);
    if (rc == TENZZA_EXPR_OK && meta.uses_string_preds != 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
    return (rc == TENZZA_EXPR_OK) ? TENZZA_JOIN_OK
         : (rc == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) ? TENZZA_JOIN_ERR_NON_BINARY_COLLATION
         : (rc == TENZZA_EXPR_ERR_UNSUPPORTED || rc == TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE)
               ? TENZZA_JOIN_ERR_UNSUPPORTED : TENZZA_JOIN_ERR_INVALID_ARG;
}

int32_t PrepareStageKeysHost(const TenzzaTableDesc *btbls, uint32_t sidx, uint32_t nbuilds,
                             const std::vector<uint32_t> &bbase, const TenzzaTableDesc &ptbl,
                             const TenzzaJoinPlanDesc &plan, int32_t dev, OwnedTempPool &pool,
                             std::vector<JoinKeyColumnDevice> &bkeys,
                             std::vector<JoinKeyColumnDevice> &pkeys, std::vector<uint8_t> &ptids,
                             std::vector<uint8_t> *tail_ops) {
    TENZZA_HJ_CHK(plan.num_keys == 0u, TENZZA_JOIN_ERR_UNSUPPORTED);
    TENZZA_HJ_CHK(!plan.keys, TENZZA_JOIN_ERR_INVALID_ARG);
    uint32_t equi_count = plan.num_keys;
    if (plan.num_keys > TENZZA_JOIN_MAX_KEYS) {
        TENZZA_HJ_CHK(plan.residual_expr_or_null || plan.bloom_pushdown_or_null, TENZZA_JOIN_ERR_UNSUPPORTED);
        size_t bytes = 0u;
        TENZZA_HJ_CHK(plan.num_keys > bkeys.max_size() || plan.num_keys > pkeys.max_size() ||
                    plan.num_keys > ptids.max_size() || !AddCoreKeyRegions(bytes, plan.num_keys) ||
                    (nbuilds > 1u && !AddAligned(bytes, plan.num_keys, sizeof(uint8_t))) ||
                    (plan.vram_budget_bytes && bytes > plan.vram_budget_bytes), TENZZA_JOIN_ERR_DEVICE_ALLOC);
        if (bytes > tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes) {
            uint64_t total_vram = 0ULL;
            const uint64_t eff_free =
                tenzza::runtime::QueryEffectiveFreeVramBytes(dev, nullptr, &total_vram);
            TENZZA_HJ_CHK(total_vram == 0ULL || eff_free == 0ULL || bytes > eff_free,
                          TENZZA_JOIN_ERR_DEVICE_ALLOC);
        }
        for (uint32_t k = 0; k < plan.num_keys; ++k) {
            const auto op = plan.keys[k].cmp_op;
            TENZZA_HJ_CHK(op > TENZZA_JOIN_CMP_NEQ, TENZZA_JOIN_ERR_INVALID_ARG);
            TENZZA_HJ_CHK(plan.join_kind == TENZZA_JOIN_MARK &&
                        (op != TENZZA_JOIN_CMP_EQ || plan.keys[k].is_not_distinct_from ||
                         IsNotDistinctFromBit(plan.is_not_distinct_from_mask, k)), TENZZA_JOIN_ERR_UNSUPPORTED);
            if (op != TENZZA_JOIN_CMP_EQ) --equi_count;
        }
        if (equi_count != plan.num_keys) {
            TENZZA_HJ_CHK(!tail_ops || !equi_count || plan.enable_zero_mat_agg_sink, TENZZA_JOIN_ERR_UNSUPPORTED);
            tail_ops->resize(plan.num_keys - equi_count);
        }
    }
    const auto &btbl = btbls[sidx];
    bkeys.resize(plan.num_keys); pkeys.resize(plan.num_keys);
    ptids.assign(plan.num_keys, static_cast<uint8_t>(nbuilds));

    uint32_t eq = 0u, next_tail = equi_count;
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        const auto &ks = plan.keys[k];
        TENZZA_HJ_CHK(ks.collation_is_non_binary != 0u, TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
        const bool is_equi = ks.cmp_op == TENZZA_JOIN_CMP_EQ;
        TENZZA_HJ_CHK(!is_equi && (!tail_ops || next_tail >= plan.num_keys), TENZZA_JOIN_ERR_UNSUPPORTED);
        const uint32_t dst = is_equi ? eq++ : next_tail++;
        if (!is_equi) (*tail_ops)[dst - equi_count] = ks.cmp_op;
        // Resolve the original position before stable partitioning. No bit
        // from the old mask can be applied to a different key after this point.
        const uint8_t ndf = (ks.is_not_distinct_from || IsNotDistinctFromBit(plan.is_not_distinct_from_mask, k)) ? 1u : 0u;
        TenzzaColumnView bv{}, pv{}; uint8_t tid = static_cast<uint8_t>(nbuilds); uint64_t prows = ptbl.row_count;
        if (ks.has_expr_key) {
            TENZZA_HJ_CHK(!ks.build_expr_or_null && !ks.probe_expr_or_null, TENZZA_JOIN_ERR_INVALID_ARG);
            if (ks.build_expr_or_null) { const int32_t rc = EvalComputedKeyExpr(btbl, ks.build_expr_or_null, dev, pool, bv); if (rc != TENZZA_JOIN_OK) return rc; }
            else { TENZZA_HJ_CHK(ks.build_col_idx >= btbl.num_cols || !btbl.cols, TENZZA_JOIN_ERR_INVALID_ARG); bv = btbl.cols[ks.build_col_idx]; }
            if (ks.probe_expr_or_null) { const int32_t rc = EvalComputedKeyExpr(ptbl, ks.probe_expr_or_null, dev, pool, pv); if (rc != TENZZA_JOIN_OK) return rc; }
            else { TENZZA_HJ_CHK(ks.probe_col_idx >= ptbl.num_cols || !ptbl.cols, TENZZA_JOIN_ERR_INVALID_ARG); pv = ptbl.cols[ks.probe_col_idx]; }
        } else {
            TENZZA_HJ_CHK(ks.build_col_idx >= btbl.num_cols || !btbl.cols, TENZZA_JOIN_ERR_INVALID_ARG);
            bv = btbl.cols[ks.build_col_idx];
            if (ks.probe_col_idx < ptbl.num_cols && ptbl.cols) pv = ptbl.cols[ks.probe_col_idx];
            else if (sidx > 0u && ks.probe_col_idx >= ptbl.num_cols) {
                const uint32_t si = ks.probe_col_idx - ptbl.num_cols;
                TENZZA_HJ_CHK(si >= bbase[sidx], TENZZA_JOIN_ERR_INVALID_ARG);
                uint32_t ow = 0u; while (ow + 1u < sidx && bbase[ow + 1u] <= si) ++ow;
                pv = btbls[ow].cols[si - bbase[ow]]; tid = static_cast<uint8_t>(ow); prows = btbls[ow].row_count;
            } else return TENZZA_JOIN_ERR_INVALID_ARG;
        }
        TENZZA_HJ_CHK(bv.dtype != pv.dtype, TENZZA_JOIN_ERR_INVALID_ARG);
        int32_t rc = BuildJoinKeyColumnDev(bv, btbl.row_count, ndf, pool, bkeys[dst]);
        if (rc != TENZZA_JOIN_OK) return rc;
        rc = BuildJoinKeyColumnDev(pv, prows, ndf, pool, pkeys[dst]);
        if (rc != TENZZA_JOIN_OK) return rc;
        ptids[dst] = tid;
    }
    return TENZZA_JOIN_OK;
}

int32_t BuildCombinedCols(const TenzzaTableDesc *btbls, uint32_t nbuilds, const TenzzaTableDesc &ptbl,
                          const std::vector<uint8_t> *mat_mask_or_null, OwnedTempPool &pool,
                          std::vector<TenzzaColumnView> &fviews, std::vector<uint8_t> &tidxs,
                          std::vector<MultiTableColDev> &dcols) {
    fviews.clear(); tidxs.clear(); dcols.clear();
    size_t flat_idx = 0u;
    auto push = [&](const TenzzaTableDesc &t, uint8_t tid) -> int32_t {
        TENZZA_HJ_CHK(t.num_cols > 0u && !t.cols, TENZZA_JOIN_ERR_INVALID_ARG);
        for (uint32_t c = 0u; c < t.num_cols; ++c, ++flat_idx) {
            TenzzaColumnView fv = t.cols[c];
            if (fv.row_count == 0ULL) fv.row_count = t.row_count;
            const auto role = mat_mask_or_null && flat_idx < mat_mask_or_null->size() ?
                              (*mat_mask_or_null)[flat_idx] : 0u;
            // Raw grouping keys read zero-copy via BuildJoinKeyColumnDev (FlexStr / narrow fixed).
            if (role == kRawGroupKey && fv.storage_kind != TENZZA_STORAGE_FLAT &&
                fv.dtype != TENZZA_DTYPE_I128) {
                fviews.push_back(fv); tidxs.push_back(tid);
                dcols.push_back({tenzza::expr::MakeDeviceCol(fv), tid, {}});
                continue;
            }
            // Keep the physical width and byte validity for scalar aggregate inputs.
            if ((role & kNeedsFlat) == 0u && (role & kAggPayload) != 0u &&
                fv.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF &&
                (!fv.store_table_rows || fv.store_table_rows == t.row_count)) {
                tenzza::expr::ExprDeviceCol col{};
                if (tenzza::expr::ResolveDeviceCol(fv, t.row_count, pool.device, pool.fixed_pins, col) == TENZZA_EXPR_OK) {
                    fviews.push_back(fv); tidxs.push_back(tid);
                    dcols.push_back({col, tid, {}});
                    continue;
                }
            }
            if ((role & (kNeedsFlat | kAggPayload)) != 0u && fv.storage_kind != TENZZA_STORAGE_FLAT) {
                const int32_t rc = MaterializeColToFlat(t.cols[c], t.row_count, pool, fv);
                if (rc != TENZZA_JOIN_OK) return rc;
            } else if (role == kRawGroupKey && fv.storage_kind != TENZZA_STORAGE_FLAT &&
                       fv.dtype == TENZZA_DTYPE_I128) {
                const int32_t rc = MaterializeColToFlat(t.cols[c], t.row_count, pool, fv);
                if (rc != TENZZA_JOIN_OK) return rc;
            }
            fviews.push_back(fv); tidxs.push_back(tid);
            dcols.push_back({tenzza::expr::MakeDeviceCol(fv), tid, {}});
        }
        return TENZZA_JOIN_OK;
    };
    for (uint32_t s = 0u; s < nbuilds; ++s) { const int32_t rc = push(btbls[s], static_cast<uint8_t>(s)); if (rc != TENZZA_JOIN_OK) return rc; }
    return push(ptbl, static_cast<uint8_t>(nbuilds));
}

int32_t LaunchBuildHashTableAsync(const JoinKeyColumnDevice *d_bk, uint32_t nk, uint32_t ndf_mask,
                                  uint64_t brows, uint64_t ht_cap, bool dedup_build, bool dir_bkt,
                                  JoinHashSlot16 *d_sl, uint32_t *d_dn, uint64_t *d_dh,
                                  uint32_t *d_build_null_or_null, uint32_t *d_max_chain,
                                  hipStream_t st) {
    if (dedup_build) {
        TENZZA_HJ_CHK(!ZeroAsync(d_sl, ht_cap, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        if (brows > 0ULL) {
            BuildHTDedupKernel<<<GridFor(brows), kBlockThreads, 0, st>>>(
                d_bk, nk, ndf_mask, brows, d_sl, ht_cap - 1ULL, d_build_null_or_null);
            FinalizeHTDedupKernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(
                d_sl, ht_cap, d_max_chain);
        }
    } else {
        InitHashSlotsKernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(d_sl, ht_cap);
        if (brows > 0ULL) {
            if (dir_bkt) {
                BuildHTKernel<true><<<GridFor(brows), kBlockThreads, 0, st>>>(
                    d_bk, nk, ndf_mask, brows, d_sl, ht_cap - 1ULL, d_dn, d_dh,
                    d_build_null_or_null);
            } else {
                BuildHTKernel<false><<<GridFor(brows), kBlockThreads, 0, st>>>(
                    d_bk, nk, ndf_mask, brows, d_sl, ht_cap - 1ULL, d_dn, nullptr,
                    d_build_null_or_null);
            }
            FinalizeHTSlotsKernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(
                d_sl, ht_cap, d_dn, d_dh, d_max_chain);
        }
    }
    return TENZZA_JOIN_OK;
}

int32_t LaunchBuildHashTableInlineKeyAsync(const JoinFixedKeyView &bkey0, uint64_t brows,
                                           uint64_t ht_cap, bool dedup_build, bool dir_bkt,
                                           uint8_t inline_key_mode, JoinHashSlot16 *d_sl,
                                           uint32_t *d_dn, uint64_t *d_dh,
                                           uint32_t *d_build_null_or_null,
                                           uint32_t *d_max_chain, hipStream_t st) {
    const uint64_t init_slots = (!dir_bkt && inline_key_mode == 2u) ? (ht_cap + 1ULL) : ht_cap;
    if (dedup_build) {
        InitInlineDedupSlotsKernel<<<GridFor(init_slots), kBlockThreads, 0, st>>>(d_sl, init_slots);
        if (brows > 0ULL) {
            BuildHTInlineKeyDedupKernel<<<GridFor(brows), kBlockThreads, 0, st>>>(
                bkey0, brows, d_sl, ht_cap - 1ULL, inline_key_mode, d_build_null_or_null,
                d_max_chain);
        }
    } else {
        InitHashSlotsKernel<<<GridFor(init_slots), kBlockThreads, 0, st>>>(d_sl, init_slots);
        if (brows > 0ULL) {
            if (dir_bkt) {
                BuildHTInlineKeyKernel<true><<<GridFor(brows), kBlockThreads, 0, st>>>(
                    bkey0, brows, d_sl, ht_cap - 1ULL, inline_key_mode, d_dn, d_dh,
                    d_build_null_or_null);
            } else {
                BuildHTInlineKeyKernel<false><<<GridFor(brows), kBlockThreads, 0, st>>>(
                    bkey0, brows, d_sl, ht_cap - 1ULL, inline_key_mode, d_dn, nullptr,
                    d_build_null_or_null);
            }
            FinalizeHTSlotsKernel<<<GridFor(init_slots), kBlockThreads, 0, st>>>(
                d_sl, init_slots, d_dn, dir_bkt ? d_dh : nullptr, d_max_chain);
        }
    }
    return TENZZA_JOIN_OK;
}

int32_t LaunchBuildHashTableDictVarcharAsync(const JoinKeyColumnDevice *d_bk, uint8_t b_dict_mode,
                                             uint32_t b_dict_len, uint64_t brows, uint64_t ht_cap,
                                             bool dedup_build, bool dir_bkt, uint64_t *d_bdict_h64,
                                             JoinHashSlot16 *d_sl, uint32_t *d_dn, uint64_t *d_dh,
                                             uint32_t *d_build_null_or_null, uint32_t *d_max_chain,
                                             hipStream_t st) {
    if (b_dict_len > 0u) {
        HashBuildDictEntriesKernel<<<GridFor(b_dict_len), kBlockThreads, 0, st>>>(
            d_bk, b_dict_mode, b_dict_len, d_bdict_h64);
    }
    if (dedup_build) {
        TENZZA_HJ_CHK(!ZeroAsync(d_sl, ht_cap, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        if (brows > 0ULL) {
            BuildHTDictVarcharDedupKernel<<<GridFor(brows), kBlockThreads, 0, st>>>(
                d_bk, b_dict_mode, b_dict_len, d_bdict_h64, brows, d_sl, ht_cap - 1ULL,
                d_build_null_or_null);
            FinalizeHTDedupKernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(
                d_sl, ht_cap, d_max_chain);
        }
    } else {
        InitHashSlotsKernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(d_sl, ht_cap);
        if (brows > 0ULL) {
            if (dir_bkt) {
                BuildHTDictVarcharKernel<true><<<GridFor(brows), kBlockThreads, 0, st>>>(
                    d_bk, b_dict_mode, b_dict_len, d_bdict_h64, brows, d_sl, ht_cap - 1ULL, d_dn,
                    d_dh, d_build_null_or_null);
            } else {
                BuildHTDictVarcharKernel<false><<<GridFor(brows), kBlockThreads, 0, st>>>(
                    d_bk, b_dict_mode, b_dict_len, d_bdict_h64, brows, d_sl, ht_cap - 1ULL, d_dn,
                    nullptr, d_build_null_or_null);
            }
            FinalizeHTSlotsKernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(
                d_sl, ht_cap, d_dn, d_dh, d_max_chain);
        }
    }
    return TENZZA_JOIN_OK;
}

void LaunchPackValidNotEqU8Async(const uint8_t *src, uint64_t rows, uint64_t *vb,
                                 hipStream_t st) {
    PackValidNotEqKernel<uint8_t, 0u><<<GridFor(BitWords(rows)), kBlockThreads, 0, st>>>(
        src, rows, vb);
}

} // namespace tenzza::join::core

extern "C" {

uint32_t tenzza_join_abi_version(void) { return TENZZA_JOIN_ABI_VERSION; }

} // extern "C"
