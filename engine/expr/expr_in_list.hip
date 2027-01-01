// SPDX-License-Identifier: Apache-2.0
// Interval cast diagnostics are licensed under LicenseRef-MITNAR-1.0.
// Pure native GPU Extended Expression Operators:
//   1. `tenzza_expr_eval_in_list`: Large-list `col [NOT] IN (list_col)` with exact
//      SQL 3-valued NULL & DuckDB 1.3.0 total-order float (NaN == NaN, -0.0 == +0.0)
//      semantics across fixed-width, INT128, and FLAT/compressed VARCHAR columns.
//   2. `tenzza_expr_eval_strftime`: 2-pass GPU byte-synthesizing `STRFTIME(DATE|TIMESTAMP, fmt)`
//      producing FLAT VARCHAR with fail-closed specifier validation.
//   3. `tenzza_expr_eval_try_cast_varchar`: GPU `TRY_CAST(VARCHAR AS target)` supporting
//      FLAT, VARCHAR_NATIVE_REF (LocalDict/FSST/Uncomp/Flat), and VARCHAR_DICT_REF inputs
//      across integers, floats, bool, DATE, TIMESTAMP, and DECIMAL64.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "common/hash_and_keys/hash_primitives.hpp"
#include "expr/expr_in_list_kernels.hpp"
#define TENZZA_EXPR_FAST_ONLY_STRFTIME 1
#include "expr/expr_fast_kernels.hpp"
#undef TENZZA_EXPR_FAST_ONLY_STRFTIME
#include "runtime/gpu_device_profile.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"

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

using namespace tenzza::expr::ext::in_list_detail;

constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;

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

inline bool MulOverflowU64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > (std::numeric_limits<uint64_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddOverflowU64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > (std::numeric_limits<uint64_t>::max() - a)) return true;
    *out = a + b;
    return false;
}

inline bool AlignUpU64(uint64_t raw, uint64_t *out,
                       uint64_t align = static_cast<uint64_t>(kScratchAlign)) {
    const uint64_t eff = (raw == 0ULL) ? align : raw;
    if (eff > std::numeric_limits<uint64_t>::max() - (align - 1ULL)) return false;
    *out = (eff + (align - 1ULL)) & ~(align - 1ULL);
    return true;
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


struct VNativeInSegTile {
    uint32_t seg_idx;
    uint32_t row_off;
    uint32_t row_cnt;
    uint32_t _pad;
};

constexpr uint32_t kFsstInMaxSmemLits = 32u;
constexpr uint32_t kFsstInMaxSmemBuf = 2048u;
constexpr uint32_t kFsstInMaxPlainLit = 64u;
constexpr uint32_t kFsstInRowTile = 4096u;

__device__ __forceinline__ bool EncodeFsstInLitDev(
    const uint64_t *s_sym, const uint8_t *s_slen, const uint8_t *pat, uint32_t plen,
    uint8_t *dst, uint32_t dst_cap, uint32_t &out_len) {
    uint32_t pos = 0u, elen = 0u;
    while (pos < plen) {
        const uint32_t rem = plen - pos;
        uint32_t best_l = 0u;
        uint8_t best_c = 0u;
        for (uint32_t c = 0u; c < 255u; ++c) {
            const uint32_t sl = static_cast<uint32_t>(s_slen[c]);
            if (sl <= best_l || sl > rem || sl > 8u) continue;
            const uint64_t sw = s_sym[c];
            bool ok = true;
            for (uint32_t j = 0u; j < sl; ++j) {
                if (static_cast<uint8_t>((sw >> (j << 3u)) & 0xFFu) != pat[pos + j]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                best_l = sl;
                best_c = static_cast<uint8_t>(c);
                if (best_l == 8u || best_l == rem) break;
            }
        }
        if (best_l > 0u) {
            if (elen + 1u > dst_cap) return false;
            dst[elen++] = best_c;
            pos += best_l;
        } else {
            if (elen + 2u > dst_cap) return false;
            dst[elen++] = 255u;
            dst[elen++] = pat[pos++];
        }
    }
    out_len = elen;
    return true;
}

__global__ __launch_bounds__(kBlockThreads) void EvalVarcharNativeFsstSegInListKernel(
    tenzza::common::storage_views::VNativeColView vn, const VNativeInSegTile *__restrict__ tiles,
    uint32_t num_tiles, uint64_t total_rows, const uint8_t *__restrict__ list_data,
    const uint32_t *__restrict__ list_offsets, const uint32_t *__restrict__ list_lengths,
    const uint64_t *__restrict__ list_valid, uint64_t list_count,
    const uint32_t *__restrict__ d_ht_idx, const uint64_t *__restrict__ d_ht_hash, size_t cap_mask,
    uint8_t list_has_null, uint8_t is_not_in, uint8_t *__restrict__ dst_bool,
    uint64_t *__restrict__ dst_valid, uint32_t *__restrict__ d_any_null) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint64_t s_enc_hash[kFsstInMaxSmemLits];
    __shared__ uint16_t s_enc_off[kFsstInMaxSmemLits];
    __shared__ uint16_t s_enc_len[kFsstInMaxSmemLits];
    __shared__ uint8_t s_enc_buf[kFsstInMaxSmemBuf];
    __shared__ uint32_t s_enc_meta[5]; // cnt, all_enc, has_empty, min_plen, max_plen

    const uint32_t tid = threadIdx.x;
    uint32_t loaded_fseg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    if (tid < 5u) s_enc_meta[tid] = 0u;
    __syncthreads();

    uint32_t local_null = 0u;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const VNativeInSegTile tile = tiles[t];
        const auto seg = vn.d_segs[tile.seg_idx];
        const bool has_fsst =
            tenzza::common::storage_views::HasFsstSymtable(seg, vn.d_fsst_syms, vn.d_fsst_slens);
        if (has_fsst) {
            const bool reloaded =
                s_fsst.Load(vn.d_fsst_syms, vn.d_fsst_slens, seg.fsst_seg_id, loaded_fseg);
            if (reloaded) {
                if (tid == 0u) {
                    uint32_t cnt = 0u, buf_pos = 0u, all_enc = 1u, has_empty = 0u;
                    uint32_t min_p = 0xFFFFFFFFu, max_p = 0u;
                    if (list_count > 0ULL && list_count <= kFsstInMaxSmemLits) {
                        for (uint32_t i = 0u; i < static_cast<uint32_t>(list_count); ++i) {
                            if (list_valid != nullptr &&
                                !tenzza::runtime::prim::BitmaskRowValid(list_valid, i)) {
                                continue;
                            }
                            const uint32_t loff = list_offsets[i];
                            const uint32_t llen =
                                (list_lengths != nullptr)
                                    ? list_lengths[i]
                                    : ((list_offsets[i + 1u] >= loff)
                                           ? (list_offsets[i + 1u] - loff)
                                           : 0u);
                            if (llen < min_p) min_p = llen;
                            if (llen > max_p) max_p = llen;
                            if (llen == 0u) {
                                has_empty = 1u;
                                continue;
                            }
                            if (llen > kFsstInMaxPlainLit || list_data == nullptr ||
                                cnt >= kFsstInMaxSmemLits) {
                                all_enc = 0u;
                                continue;
                            }
                            uint32_t elen = 0u;
                            if (EncodeFsstInLitDev(s_fsst.sym, s_fsst.slen, list_data + loff, llen,
                                                   s_enc_buf + buf_pos, kFsstInMaxSmemBuf - buf_pos,
                                                   elen)) {
                                s_enc_off[cnt] = static_cast<uint16_t>(buf_pos);
                                s_enc_len[cnt] = static_cast<uint16_t>(elen);
                                s_enc_hash[cnt] = tenzza::common::hash::HashBytes64(
                                    s_enc_buf + buf_pos, elen);
                                buf_pos += elen;
                                ++cnt;
                            } else {
                                all_enc = 0u;
                            }
                        }
                    } else {
                        all_enc = 0u;
                    }
                    s_enc_meta[0] = cnt;
                    s_enc_meta[1] = all_enc;
                    s_enc_meta[2] = has_empty;
                    s_enc_meta[3] = (min_p == 0xFFFFFFFFu) ? 0u : min_p;
                    s_enc_meta[4] = max_p;
                }
                __syncthreads();
            }
        }
        const uint32_t enc_cnt = has_fsst ? s_enc_meta[0] : 0u;
        const uint32_t all_enc = has_fsst ? s_enc_meta[1] : 0u;
        const uint32_t has_empty = has_fsst ? s_enc_meta[2] : 0u;
        const uint32_t min_p = has_fsst ? s_enc_meta[3] : 0u;
        const uint32_t max_p = has_fsst ? s_enc_meta[4] : 0u;

        for (uint32_t k = tid; k < tile.row_cnt; k += kBlockThreads) {
            const uint32_t r = tile.row_off + k;
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            if (abs_row >= total_rows) continue;
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const auto sp = tenzza::storage::internal::ReadVNativeSegRowDev(vn, tile.seg_idx, r,
                                                                            sym, slen);
            if (has_fsst && sp.is_fsst != 0u) {
                sym = s_fsst.sym;
                slen = s_fsst.slen;
            }
            uint8_t out_b = 0u;
            uint8_t out_v = 0u;
            if (sp.is_null != 0u) {
                local_null = 1u;
            } else {
                bool matched = false;
                bool decided = false;
                if (has_fsst && sp.is_fsst != 0u && (enc_cnt > 0u || has_empty != 0u || all_enc != 0u)) {
                    if (sp.len == 0u) {
                        matched = (has_empty != 0u);
                        decided = (all_enc != 0u || matched);
                    } else {
                        const uint64_t ch = tenzza::common::hash::HashBytes64(sp.ptr, sp.len);
                        for (uint32_t e = 0u; e < enc_cnt; ++e) {
                            if (static_cast<uint32_t>(s_enc_len[e]) == sp.len &&
                                s_enc_hash[e] == ch) {
                                const uint8_t *ep = s_enc_buf + s_enc_off[e];
                                bool eq = true;
                                for (uint32_t b = 0u; b < sp.len; ++b) {
                                    if (sp.ptr[b] != ep[b]) { eq = false; break; }
                                }
                                if (eq) {
                                    matched = true;
                                    decided = true;
                                    break;
                                }
                            }
                        }
                        if (!decided && all_enc != 0u &&
                            ((static_cast<uint64_t>(sp.len) << 3u) < static_cast<uint64_t>(min_p) ||
                             sp.len > (max_p << 1u))) {
                            matched = false;
                            decided = true;
                        }
                    }
                }
                if (!decided) {
                    matched = ProbeVarcharInHashDev(sp, sym, slen, list_data, list_offsets,
                                                    list_lengths, d_ht_idx, d_ht_hash, cap_mask);
                }
                if (!matched && list_has_null != 0u) {
                    local_null = 1u;
                } else {
                    out_v = 1u;
                    out_b = (matched != (is_not_in != 0u)) ? 1u : 0u;
                }
            }
            dst_bool[abs_row] = out_b;
            if (out_v != 0u && dst_valid != nullptr) {
                atomicOr(reinterpret_cast<unsigned long long *>(&dst_valid[abs_row >> 6u]),
                         static_cast<unsigned long long>(1ULL << (abs_row & 63u)));
            }
        }
        __syncthreads();
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

struct VarcharDictInMeta {
    bool eligible = false;
    bool col_known_non_null = false;
    bool fsst_seg_eligible = false;
    uint8_t is_global_dict = 0u;
    uint32_t total_entries = 0u;
    std::vector<uint32_t> h_seg_entry_base;
    std::vector<VNativeInSegTile> h_fsst_tiles;
};

__global__ __launch_bounds__(kBlockThreads) void ScanDictInAnyMatchKernel(
    const uint8_t *__restrict__ d_entry_res, uint32_t total_entries,
    uint32_t *__restrict__ d_any_match) {
    __shared__ uint32_t s_match;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_match = 0u;
    __syncthreads();
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_match = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid;
         i < static_cast<uint64_t>(total_entries); i += stride) {
        if (d_entry_res[i] == 1u) {
            local_match = 1u;
            break;
        }
    }
    if (local_match != 0u) atomicOr(&s_match, 1u);
    __syncthreads();
    if (tid == 0u && s_match != 0u) atomicOr(d_any_match, 1u);
}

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
                    dict_meta->col_known_non_null =
                        (entry->vdict->null_rows == 0ULL && v.has_nulls == 0u &&
                         v.d_indexed_row_ids == nullptr &&
                         entry->vdict->total_rows >= v.row_count);
                    dict_meta->is_global_dict = 1u;
                    dict_meta->total_entries = static_cast<uint32_t>(ents);
                }
            } else if (flex.kind == 1 && entry->vnative && entry->vnative->num_segs > 0u &&
                       entry->vnative->h_segs.size() == entry->vnative->num_segs) {
                uint64_t total_ents = 0ULL;
                bool all_ld = true;
                bool no_nulls = (!entry->vnative->has_null && entry->vnative->null_rows == 0ULL &&
                                 v.has_nulls == 0u && v.d_indexed_row_ids == nullptr &&
                                 entry->vnative->total_rows >= v.row_count);
                for (const auto &seg : entry->vnative->h_segs) {
                    if (!tenzza::storage::IsDecodableDictSeg(
                            seg, entry->vnative->d_fsst_syms, entry->vnative->d_fsst_slens, true)) {
                        all_ld = false;
                        break;
                    }
                    if (seg.seg_has_null != 0u || seg.valid_kind != TENZZA_VALID_ALL_VALID) {
                        no_nulls = false;
                    }
                    total_ents += static_cast<uint64_t>(seg.num_entries);
                    if (total_ents > (1ULL << 25)) {
                        all_ld = false;
                        break;
                    }
                }
                if (!all_ld && v.d_indexed_row_ids == nullptr &&
                    entry->vnative->num_fsst_segs > 0u &&
                    entry->vnative->total_rows >= v.row_count) {
                    dict_meta->h_fsst_tiles.reserve(
                        static_cast<size_t>(v.row_count / kFsstInRowTile) +
                        entry->vnative->num_segs + 8u);
                    for (uint32_t s = 0u; s < entry->vnative->num_segs; ++s) {
                        const auto &seg = entry->vnative->h_segs[s];
                        if (seg.row_start >= v.row_count) break;
                        const uint32_t seg_lim = static_cast<uint32_t>(
                            std::min<uint64_t>(seg.row_count, v.row_count - seg.row_start));
                        for (uint32_t o = 0u; o < seg_lim; o += kFsstInRowTile) {
                            dict_meta->h_fsst_tiles.push_back(
                                VNativeInSegTile{s, o, std::min(kFsstInRowTile, seg_lim - o), 0u});
                        }
                    }
                    dict_meta->fsst_seg_eligible = !dict_meta->h_fsst_tiles.empty();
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
                    dict_meta->col_known_non_null = no_nulls;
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

// Deterministic chunked full-string decode & exact flat parse for overflowing FSST
// rows or dictionary entries inside `tenzza_expr_eval_try_cast_varchar`.
// Accounts for total live scratch (metadata arrays + scan temp + decode buffer)
// against MemoryArbitrator headroom before allocating, preventing store evictions
// for splittable work and failing with TENZZA_EXPR_ERR_DEVICE_ALLOC if a single
// overflowing value exceeds safe live headroom.
int32_t ResolveTryCastFsstOverflow(const VarcharSrcDev &src_dev, bool is_dict_mode,
                                   const uint32_t *d_seg_base, uint64_t total_items,
                                   uint64_t total_rows, uint64_t ovf_count, int32_t eff_kind,
                                   int32_t decimal_width, int32_t decimal_scale, uint8_t out_dtype,
                                   uint8_t strict_mode, uint8_t is_tstz, int32_t default_tz_off_sec,
                                   const uint64_t *d_filter_bits, void *dst_or_evals,
                                   uint64_t *dst_valid, uint8_t *d_entry_state, uint32_t *d_flags,
                                   uint32_t *h_flags, uint32_t flag_count, hipStream_t stream,
                                   int32_t device_id) {
    if (ovf_count == 0ULL || total_items == 0ULL) return TENZZA_EXPR_OK;

    constexpr uint64_t kAlignU64 = static_cast<uint64_t>(kScratchAlign);
    constexpr uint64_t kAlignMaskU64 = ~(kAlignU64 - 1ULL);
    constexpr uint64_t kMaxTileOvfItems = 262144ULL;
    constexpr uint64_t kMaxWorkLiveBudget = 64ULL << 20;
    constexpr uint64_t kDefaultSafeLiveBudget = 64ULL << 20;
    constexpr uint64_t kDefaultWorkLiveBudget = 32ULL << 20;
    // Any FSST overflow emitted > kTryCastFsstStackCap (256B), so its aligned decode buffer is >= 512B.
    constexpr uint64_t kMinOvfDecodeBytes =
        ((static_cast<uint64_t>(kTryCastFsstStackCap) + 1ULL) + (kAlignU64 - 1ULL)) & kAlignMaskU64;

    bool have_free = false;
    const uint64_t eff_free =
        tenzza::runtime::QueryEffectiveFreeVramBytes(device_id, nullptr, nullptr, &have_free);

    // Total live budget across ALL concurrent scratch buffers (metadata + scan temp + decode).
    // Overflow-safe proportional reserve; never enforces a lower cap above current headroom.
    const uint64_t safe_live_budget =
        have_free ? ((eff_free / 4ULL) * 3ULL) : kDefaultSafeLiveBudget;
    const uint64_t work_live_budget =
        have_free ? std::min<uint64_t>(safe_live_budget,
                                       std::min<uint64_t>(kMaxWorkLiveBudget, eff_free / 2ULL))
                  : kDefaultWorkLiveBudget;

    auto measure_tile_fixed = [&](uint64_t cap, uint64_t &ids_b, uint64_t &lens_b, uint64_t &offs_b,
                                  uint64_t &scan_b, uint64_t &meta_b,
                                  uint64_t &fixed_b) -> int32_t {
        ids_b = lens_b = offs_b = scan_b = meta_b = fixed_b = 0ULL;
        uint64_t raw_ids = 0ULL;
        uint64_t raw_lens = 0ULL;
        if (MulOverflowU64(cap, sizeof(uint64_t), &raw_ids) || !AlignUpU64(raw_ids, &ids_b) ||
            MulOverflowU64(cap, sizeof(uint32_t), &raw_lens) || !AlignUpU64(raw_lens, &lens_b)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        if (cap > 1ULL) {
            offs_b = lens_b;
            if (cap > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            size_t raw_scan = 0u;
            if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                    nullptr, raw_scan, static_cast<const uint32_t *>(nullptr),
                    static_cast<uint32_t *>(nullptr), static_cast<size_t>(cap), nullptr))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            if (!AlignUpU64(static_cast<uint64_t>(raw_scan), &scan_b)) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
        }
        if (AddOverflowU64(ids_b, lens_b, &meta_b) || AddOverflowU64(meta_b, offs_b, &meta_b) ||
            AddOverflowU64(meta_b, scan_b, &fixed_b)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        return TENZZA_EXPR_OK;
    };

    // Fail fast before allocating if even 1 item's metadata + minimum decode buffer cannot fit.
    uint64_t ids_b = 0ULL, lens_b = 0ULL, offs_b = 0ULL, scan_b = 0ULL, meta_b = 0ULL,
             fixed_b = 0ULL;
    const int32_t min_rc = measure_tile_fixed(1ULL, ids_b, lens_b, offs_b, scan_b, meta_b, fixed_b);
    if (min_rc != TENZZA_EXPR_OK) return min_rc;
    uint64_t min_total_b = 0ULL;
    if (AddOverflowU64(fixed_b, kMinOvfDecodeBytes, &min_total_b) ||
        safe_live_budget < min_total_b) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    // Size tile capacity so metadata + scan temp consume at most 25% of work_live_budget
    // (leaving >= 75% for decode batching) and fixed + min decode fit in work_live_budget.
    const uint64_t max_items = std::min<uint64_t>(ovf_count, kMaxTileOvfItems);
    const uint64_t fixed_budget = work_live_budget / 4ULL;
    uint64_t ovf_cap = std::min<uint64_t>(max_items, std::max<uint64_t>(1ULL, fixed_budget / 16ULL));
    for (;;) {
        const int32_t mrc =
            measure_tile_fixed(ovf_cap, ids_b, lens_b, offs_b, scan_b, meta_b, fixed_b);
        if (mrc != TENZZA_EXPR_OK) return mrc;
        if (ovf_cap == 1ULL) break;
        uint64_t need_min = 0ULL;
        if (fixed_b <= fixed_budget && !AddOverflowU64(fixed_b, kMinOvfDecodeBytes, &need_min) &&
            need_min <= work_live_budget) {
            break;
        }
        uint64_t next_cap = ovf_cap >> 1u;
        if (fixed_budget > scan_b) {
            const uint64_t meta_room = fixed_budget - scan_b;
            const uint64_t est_cap =
                (meta_room >= 3ULL * kAlignU64)
                    ? std::max<uint64_t>(32ULL, (meta_room - 3ULL * kAlignU64) / 16ULL)
                    : 1ULL;
            if (est_cap < ovf_cap && est_cap > next_cap) next_cap = est_cap;
        } else {
            next_cap = 1ULL;
        }
        ovf_cap = std::max<uint64_t>(1ULL, next_cap);
    }

    const uint64_t raw_batch_dec =
        (work_live_budget > fixed_b) ? (work_live_budget - fixed_b) : 0ULL;
    const uint64_t batch_decode_cap =
        std::min<uint64_t>(raw_batch_dec & kAlignMaskU64, kMaxU32 & kAlignMaskU64);
    const uint64_t raw_single_dec =
        (safe_live_budget > meta_b) ? (safe_live_budget - meta_b) : 0ULL;
    const uint64_t max_single_decode_cap = raw_single_dec & kAlignMaskU64;
    if (max_single_decode_cap < kMinOvfDecodeBytes) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    const uint64_t tile_span = (ovf_count <= ovf_cap) ? total_items : ovf_cap;

    tenzza::runtime::StreamScopedDeviceBuf b_ids(device_id, stream);
    tenzza::runtime::StreamScopedDeviceBuf b_lens(device_id, stream);
    tenzza::runtime::StreamScopedDeviceBuf b_offs(device_id, stream);
    tenzza::runtime::StreamScopedDeviceBuf b_scan_temp(device_id, stream);
    tenzza::runtime::StreamScopedDeviceBuf b_dec_buf(device_id, stream);
    if (!b_ids.Alloc(ids_b) || !b_lens.Alloc(lens_b) || (offs_b > 0ULL && !b_offs.Alloc(offs_b))) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    uint64_t scan_temp_alloc = 0ULL;
    uint64_t dec_buf_alloc = 0ULL;
    std::vector<uint32_t> h_lens;

    auto run_batch = [&](uint32_t b_start, uint32_t b_cnt, uint64_t b_bytes) -> int32_t {
        if (b_cnt == 0u) return TENZZA_EXPR_OK;
        if (b_cnt > 1u && (b_offs.ptr == nullptr || b_bytes > kMaxU32)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        uint64_t need_dec = 0ULL;
        if (!AlignUpU64(b_bytes, &need_dec)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

        uint64_t eff_temp = 0ULL;
        if (b_cnt > 1u) {
            size_t need_temp = 0u;
            if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                    nullptr, need_temp, b_lens.As<uint32_t>() + b_start, b_offs.As<uint32_t>(),
                    static_cast<size_t>(b_cnt), nullptr))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            if (!AlignUpU64(static_cast<uint64_t>(need_temp), &eff_temp) ||
                eff_temp > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
        }

        // Enforce total live budget across metadata + scan temp + decode buffer before
        // allocating or growing any scratch buffer; release unused oversized scratch if needed.
        uint64_t next_scan_alloc =
            (b_cnt > 1u) ? std::max<uint64_t>(scan_temp_alloc, eff_temp) : scan_temp_alloc;
        if (eff_temp < scan_temp_alloc) {
            uint64_t check_live = 0ULL;
            if (AddOverflowU64(meta_b, scan_temp_alloc, &check_live) ||
                AddOverflowU64(check_live, std::max<uint64_t>(dec_buf_alloc, need_dec),
                               &check_live) ||
                check_live > safe_live_budget) {
                if (HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                b_scan_temp.MarkSynced();
                b_scan_temp.Reset();
                scan_temp_alloc = 0ULL;
                next_scan_alloc = eff_temp;
            }
        }
        if (need_dec < dec_buf_alloc) {
            uint64_t check_live = 0ULL;
            if (AddOverflowU64(meta_b, next_scan_alloc, &check_live) ||
                AddOverflowU64(check_live, dec_buf_alloc, &check_live) ||
                check_live > safe_live_budget) {
                if (HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                b_dec_buf.MarkSynced();
                b_dec_buf.Reset();
                dec_buf_alloc = 0ULL;
            }
        }
        const uint64_t next_dec_alloc = std::max<uint64_t>(dec_buf_alloc, need_dec);
        uint64_t total_live = 0ULL;
        if (AddOverflowU64(meta_b, next_scan_alloc, &total_live) ||
            AddOverflowU64(total_live, next_dec_alloc, &total_live) ||
            total_live > safe_live_budget) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }

        if (need_dec > dec_buf_alloc) {
            if (dec_buf_alloc > 0ULL) {
                if (HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                b_dec_buf.MarkSynced();
                b_dec_buf.Reset();
                dec_buf_alloc = 0ULL;
            }
            if (!b_dec_buf.Alloc(need_dec)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            dec_buf_alloc = need_dec;
        }

        const uint32_t *batch_offs = nullptr;
        if (b_cnt > 1u) {
            if (eff_temp > scan_temp_alloc) {
                if (scan_temp_alloc > 0ULL) {
                    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                    b_scan_temp.MarkSynced();
                    b_scan_temp.Reset();
                    scan_temp_alloc = 0ULL;
                }
                if (!b_scan_temp.Alloc(eff_temp)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
                scan_temp_alloc = eff_temp;
            }
            size_t exec_temp = static_cast<size_t>(scan_temp_alloc);
            if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                    b_scan_temp.ptr, exec_temp, b_lens.As<uint32_t>() + b_start,
                    b_offs.As<uint32_t>(), static_cast<size_t>(b_cnt), stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            batch_offs = b_offs.As<uint32_t>();
        }
        const uint32_t grid = GridBlocksFor(b_cnt);
        if (is_dict_mode) {
            DecompressAndParseDictFsstOverflowKernel<<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_seg_base, b_ids.As<uint64_t>() + b_start, batch_offs,
                b_lens.As<uint32_t>() + b_start, b_cnt, b_dec_buf.As<uint8_t>(), eff_kind,
                decimal_width, decimal_scale, out_dtype, strict_mode, is_tstz, default_tz_off_sec,
                dst_or_evals, d_entry_state);
        } else {
            DecompressAndParseTryCastOverflowKernel<<<grid, kBlockThreads, 0, stream>>>(
                src_dev, total_rows, b_ids.As<uint64_t>() + b_start, batch_offs,
                b_lens.As<uint32_t>() + b_start, b_cnt, b_dec_buf.As<uint8_t>(), eff_kind,
                decimal_width, decimal_scale, out_dtype, strict_mode, is_tstz, default_tz_off_sec,
                dst_or_evals, dst_valid, d_flags);
        }
        return HipFail(hipGetLastError()) ? TENZZA_EXPR_ERR_KERNEL_LAUNCH : TENZZA_EXPR_OK;
    };

    for (uint64_t tile_start = 0ULL; tile_start < total_items;) {
        const uint64_t tile_end =
            tile_start + std::min<uint64_t>(total_items - tile_start, tile_span);
        if (HipFail(hipMemsetAsync(d_flags + 8u, 0, sizeof(uint32_t) * 4u, stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        const uint32_t cgrid = GridBlocksFor(tile_end - tile_start);
        if (is_dict_mode) {
            CollectDictFsstOverflowKernel<<<cgrid, kBlockThreads, 0, stream>>>(
                src_dev, d_seg_base, static_cast<uint32_t>(tile_start),
                static_cast<uint32_t>(tile_end), out_dtype, dst_or_evals, d_entry_state,
                static_cast<uint32_t>(ovf_cap), b_ids.As<uint64_t>(), b_lens.As<uint32_t>(),
                d_flags);
        } else {
            CollectTryCastFsstOverflowKernel<<<cgrid, kBlockThreads, 0, stream>>>(
                src_dev, tile_start, tile_end, eff_kind, out_dtype, d_filter_bits, dst_valid,
                static_cast<uint32_t>(ovf_cap), b_ids.As<uint64_t>(), b_lens.As<uint32_t>(),
                d_flags);
        }
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * flag_count,
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if ((h_flags[1] & 8u) != 0u) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        const uint32_t tile_cnt = h_flags[8];
        if (tile_cnt > ovf_cap) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        if (tile_cnt == 0u) {
            tile_start = tile_end;
            continue;
        }

        uint64_t tile_bytes = 0ULL;
        std::memcpy(&tile_bytes, h_flags + 10u, sizeof(uint64_t));
        if (tile_cnt == 1u) {
            uint64_t single_aligned = 0ULL;
            if (!AlignUpU64(tile_bytes, &single_aligned) ||
                single_aligned > max_single_decode_cap) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }
            const int32_t brc = run_batch(0u, 1u, tile_bytes);
            if (brc != TENZZA_EXPR_OK) return brc;
        } else if (tile_bytes <= batch_decode_cap && batch_decode_cap >= kAlignU64) {
            const int32_t brc = run_batch(0u, tile_cnt, tile_bytes);
            if (brc != TENZZA_EXPR_OK) return brc;
        } else {
            h_lens.resize(tile_cnt);
            if (HipFail(hipMemcpyAsync(h_lens.data(), b_lens.ptr,
                                       static_cast<size_t>(tile_cnt) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            uint32_t b_start = 0u;
            while (b_start < tile_cnt) {
                const uint64_t first_len = static_cast<uint64_t>(h_lens[b_start]);
                uint64_t first_aligned = 0ULL;
                if (!AlignUpU64(first_len, &first_aligned) ||
                    first_aligned > max_single_decode_cap) {
                    return TENZZA_EXPR_ERR_DEVICE_ALLOC;
                }
                uint32_t b_end = b_start + 1u;
                uint64_t b_bytes = first_len;
                if (first_len <= batch_decode_cap) {
                    while (b_end < tile_cnt) {
                        const uint64_t next_len = static_cast<uint64_t>(h_lens[b_end]);
                        if (next_len > batch_decode_cap - b_bytes) break;
                        b_bytes += next_len;
                        ++b_end;
                    }
                }
                const int32_t brc = run_batch(b_start, b_end - b_start, b_bytes);
                if (brc != TENZZA_EXPR_OK) return brc;
                b_start = b_end;
            }
        }
        tile_start = tile_end;
    }

    if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * flag_count,
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    b_ids.MarkSynced();
    b_lens.MarkSynced();
    b_offs.MarkSynced();
    b_scan_temp.MarkSynced();
    b_dec_buf.MarkSynced();
    return TENZZA_EXPR_OK;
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
    using namespace tenzza::expr::ext::in_list_detail;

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
               !AddAlignedCount(need, dict_meta.h_seg_entry_base.size(), sizeof(uint32_t))))) ||
            (!dict_meta.eligible && dict_meta.fsst_seg_eligible &&
             !AddAlignedCount(need, dict_meta.h_fsst_tiles.size(), sizeof(VNativeInSegTile)))) {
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
        VNativeInSegTile *d_fsst_tiles = (!dict_meta.eligible && dict_meta.fsst_seg_eligible)
                                             ? ba.Alloc<VNativeInSegTile>(dict_meta.h_fsst_tiles.size())
                                             : nullptr;
        if (!d_ht_idx || !d_ht_hash || !d_meta || (dict_meta.eligible && !d_entry_res) ||
            (dict_meta.eligible && !dict_meta.is_global_dict && !d_seg_base) ||
            (!dict_meta.eligible && dict_meta.fsst_seg_eligible && !d_fsst_tiles)) {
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
            // O(|dict|) zero-match short-circuit (100% SQL 3VL NULL-safe):
            // - If eff_null != 0: both NULL rows and non-matching non-NULL rows yield NULL.
            // - If eff_null == 0 && col_known_non_null: every row yields (is_not_in ? TRUE : FALSE).
            // - Otherwise (column may have NULLs and eff_null == 0): BroadcastDictInListKernel
            //   must preserve NULL validity on NULL input rows.
            if (dict_meta.col_known_non_null || eff_null != 0u) {
                ScanDictInAnyMatchKernel<<<GridBlocksFor(dict_meta.total_entries), kBlockThreads, 0,
                                           stream>>>(d_entry_res, dict_meta.total_entries,
                                                     &d_meta[3]);
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(&h_meta[3], &d_meta[3], sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
                if (h_meta[3] == 0u) {
                    const uint8_t val = (eff_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
                    const uint8_t vf = (eff_null != 0u) ? 0u : 1u;
                    FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                        row_count, val, vf, static_cast<uint8_t *>(dst_out->d_data),
                        dst_out->d_valid_bits);
                    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                    }
                    dst_out->row_count = row_count;
                    dst_out->has_nulls = eff_null;
                    return TENZZA_EXPR_OK;
                }
            }
            BroadcastDictInListKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                col_src, dict_meta.is_global_dict, dict_meta.total_entries, d_seg_base, d_entry_res,
                row_count, eff_null, is_not_in, static_cast<uint8_t *>(dst_out->d_data),
                dst_out->d_valid_bits, &d_meta[2]);
        } else if (dict_meta.fsst_seg_eligible && d_fsst_tiles != nullptr) {
            const size_t valid_words = static_cast<size_t>((row_count + 63ULL) >> 6u);
            if ((dst_out->d_valid_bits != nullptr &&
                 HipFail(hipMemsetAsync(dst_out->d_valid_bits, 0,
                                        valid_words * sizeof(uint64_t), stream))) ||
                HipFail(hipMemcpyAsync(d_fsst_tiles, dict_meta.h_fsst_tiles.data(),
                                       dict_meta.h_fsst_tiles.size() * sizeof(VNativeInSegTile),
                                       hipMemcpyHostToDevice, stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            const uint32_t nt = static_cast<uint32_t>(dict_meta.h_fsst_tiles.size());
            const uint32_t tgrid = (nt > 65535u) ? 65535u : nt;
            EvalVarcharNativeFsstSegInListKernel<<<tgrid, kBlockThreads, 0, stream>>>(
                col_src.flex.vn, d_fsst_tiles, nt, row_count,
                static_cast<const uint8_t *>(list_col->d_data), list_col->d_offs,
                list_col->d_lens, list_col->d_valid_bits, list_count, d_ht_idx, d_ht_hash,
                cap - 1u, eff_null, is_not_in, static_cast<uint8_t *>(dst_out->d_data),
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
    tenzza::expr::CompressedFixedColDev col_dev{};
    bool used_comp = false;
    const int32_t rrc = tenzza::expr::ResolveCompressedOrFlatCol(*col, row_count, device_id, pins,
                                                                 col_dev, used_comp);
    if (rrc != TENZZA_EXPR_OK) return rrc;
    if (col->storage_kind == TENZZA_STORAGE_FLAT && !col->d_data) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    const tenzza::expr::ExprDeviceCol list_dc = tenzza::expr::MakeDeviceCol(*list_col);

    size_t sort_temp = 0u;
    int key_sel = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer(
            nullptr, sort_temp, static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            key_sel, static_cast<size_t>(list_count), false, 0u, 64u, nullptr))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    const size_t sort_temp_alloc = AlignUp((sort_temp == 0u ? kScratchAlign : sort_temp) + 4096u);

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
    key_sel = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer(
            d_sort_temp, exec_temp, d_raw_keys, d_sorted_keys, key_sel,
            static_cast<size_t>(num_non_null), false, 0u, 64u, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    const uint64_t *d_final_keys = (key_sel == 0) ? d_raw_keys : d_sorted_keys;

    const uint64_t raw_eval_blocks = (row_count + kBlockThreads - 1ULL) / kBlockThreads;
    const uint64_t max_eval_blocks = used_comp ? 2048ULL : static_cast<uint64_t>(kMaxGridBlocks);
    const uint32_t eval_grid = static_cast<uint32_t>(
        raw_eval_blocks == 0ULL ? 1ULL
                                : (raw_eval_blocks > max_eval_blocks ? max_eval_blocks
                                                                     : raw_eval_blocks));
    if (used_comp) {
        EvalFixedInListKernel<true><<<eval_grid, kBlockThreads, 0, stream>>>(
            col_dev, row_count, d_final_keys, num_non_null, eff_null, is_not_in,
            static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits, &d_meta[2], &d_meta[3]);
    } else {
        EvalFixedInListKernel<false><<<eval_grid, kBlockThreads, 0, stream>>>(
            col_dev, row_count, d_final_keys, num_non_null, eff_null, is_not_in,
            static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits, &d_meta[2], &d_meta[3]);
    }
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    if (HipFail(hipMemcpyAsync(&h_meta[2], &d_meta[2], sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (used_comp && h_meta[3] != 0u) {
        tenzza::expr::ExprDeviceCol flat_dc{};
        const int32_t frc = tenzza::expr::ResolveDeviceCol(*col, row_count, device_id, pins, flat_dc);
        if (frc != TENZZA_EXPR_OK) return frc;
        tenzza::expr::CompressedFixedColDev flat_dev{};
        flat_dev.is_compressed = 0u;
        flat_dev.dtype = flat_dc.dtype;
        flat_dev.has_nulls = flat_dc.has_nulls;
        flat_dev.fixed_width = flat_dc.fixed_width;
        flat_dev.valid_is_u8 = flat_dc.valid_is_u8;
        flat_dev.data = flat_dc.data;
        flat_dev.valid_bits = flat_dc.valid_bits;
        flat_dev.valid_u8 = flat_dc.valid_u8;
        if (HipFail(hipMemsetAsync(&d_meta[2], 0, sizeof(uint32_t) * 2u, stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        EvalFixedInListKernel<false><<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
            flat_dev, row_count, d_final_keys, num_non_null, eff_null, is_not_in,
            static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits, &d_meta[2], &d_meta[3]);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(&h_meta[2], &d_meta[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
    }
    dst_out->row_count = row_count;
    dst_out->has_nulls = (h_meta[2] != 0u) ? 1u : 0u;
    return TENZZA_EXPR_OK;
}

extern "C" int32_t tenzza_expr_eval_strftime(const TenzzaColumnView *temporal_col,
                                              const char *fmt_utf8, uint32_t fmt_len,
                                              TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::expr::ext;
    using namespace tenzza::expr::ext::in_list_detail;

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
    using namespace tenzza::expr::ext::in_list_detail;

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
        if ((dst_out->dtype != TENZZA_DTYPE_I128 && dst_out->dtype != TENZZA_DTYPE_BOOL) ||
            is_tstz || decimal_width || decimal_scale)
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
    // [0..1] validity and parser flags, [2..3] active-row count,
    // [4..5] reverse row index and first interval error category,
    // [6..7] Pass-1 FSST overflow item count, [8..9] per-tile overflow count,
    // [10..11] per-tile decoded byte total.
    constexpr uint32_t flag_count = 12u;
    uint32_t *d_flags = ba.Alloc<uint32_t>(flag_count);
    if (!d_flags) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * flag_count, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const auto *d_filter_bits = reinterpret_cast<const uint64_t *>(str_col->_reserved_m2);
    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
    bool ran_dict = false;
    const bool interval_null_test = eff_kind == kIntervalCastKind && dst_out->dtype == TENZZA_DTYPE_BOOL;
    if (!interval_null_test && dict_meta.eligible && dict_meta.total_entries > 0u) {
        const size_t val_sz = (dst_out->dtype == TENZZA_DTYPE_I128) ? sizeof(TenzzaI128)
                                                                    : sizeof(uint64_t);
        const bool need_sb = (dict_meta.is_global_dict == 0u);
        uint64_t raw_evals = 0ULL, evals_b = 0ULL, estate_b = 0ULL, raw_sbase = 0ULL,
                 sbase_b = 0ULL, dict_need_b = 0ULL;
        bool use_dict =
            !MulOverflowU64(static_cast<uint64_t>(dict_meta.total_entries), val_sz, &raw_evals) &&
            AlignUpU64(raw_evals, &evals_b) &&
            AlignUpU64(static_cast<uint64_t>(dict_meta.total_entries), &estate_b) &&
            (!need_sb ||
             (!MulOverflowU64(static_cast<uint64_t>(dict_meta.h_seg_entry_base.size()),
                              sizeof(uint32_t), &raw_sbase) &&
              AlignUpU64(raw_sbase, &sbase_b))) &&
            !AddOverflowU64(evals_b, estate_b, &dict_need_b) &&
            !AddOverflowU64(dict_need_b, sbase_b, &dict_need_b);
        if (use_dict) {
            const auto prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
            const uint64_t max_dict_b = std::min<uint64_t>(
                384ULL << 20,
                std::max<uint64_t>(16ULL << 20, (prof.total_vram_bytes > 0u)
                                                    ? (prof.total_vram_bytes / 32u)
                                                    : (128ULL << 20)));
            use_dict = (dict_need_b <= max_dict_b);
        }
        if (use_dict) {
            bool have_dict_free = false;
            const uint64_t dict_eff_free = tenzza::runtime::QueryEffectiveFreeVramBytes(
                device_id, nullptr, nullptr, &have_dict_free);
            if (have_dict_free && dict_need_b > (dict_eff_free / 4ULL)) {
                use_dict = false;
            }
        }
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
            tenzza::runtime::StreamScopedDeviceBuf b_evals(device_id, stream),
                b_estate(device_id, stream), b_sbase(device_id, stream);
            tenzza::runtime::StreamSyncGuard guard(stream);
            if (b_evals.Alloc(evals_b) && b_estate.Alloc(estate_b) &&
                (!need_sb ||
                 (b_sbase.Alloc(sbase_b) &&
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
                if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * flag_count,
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
                if (need_sb && (h_flags[1] & 4u) != 0u && (h_flags[1] & 2u) == 0u &&
                    !(strict_mode != 0u && (h_flags[1] & 1u) != 0u)) {
                    if (HipFail(hipMemsetAsync(d_flags + 6u, 0, sizeof(uint64_t), stream))) {
                        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                    }
                    MarkActiveDictFsstOverflowKernel<<<GridBlocksFor(rows), kBlockThreads, 0,
                                                       stream>>>(
                        src_dev, b_sbase.As<uint32_t>(), dict_meta.total_entries,
                        b_estate.As<uint8_t>(), rows, static_cast<uint8_t>(dst_out->dtype),
                        d_filter_bits, b_evals.ptr,
                        reinterpret_cast<unsigned long long *>(d_flags + 6u));
                    if (HipFail(hipGetLastError()) ||
                        HipFail(hipMemcpyAsync(h_flags + 6u, d_flags + 6u, sizeof(uint64_t),
                                               hipMemcpyDeviceToHost, stream)) ||
                        HipFail(hipStreamSynchronize(stream))) {
                        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                    }
                    uint64_t active_entry_ovf_cnt = 0ULL;
                    std::memcpy(&active_entry_ovf_cnt, h_flags + 6u, sizeof(uint64_t));
                    if (active_entry_ovf_cnt > 0ULL) {
                        const int32_t orc = ResolveTryCastFsstOverflow(
                            src_dev, /*is_dict_mode=*/true, b_sbase.As<uint32_t>(),
                            static_cast<uint64_t>(dict_meta.total_entries), rows,
                            active_entry_ovf_cnt, eff_kind, decimal_width, decimal_scale,
                            static_cast<uint8_t>(dst_out->dtype), strict_mode, is_tstz,
                            default_tz_off_sec, nullptr, b_evals.ptr, nullptr,
                            b_estate.As<uint8_t>(), d_flags, h_flags, flag_count, stream,
                            device_id);
                        if (orc != TENZZA_EXPR_OK) return orc;
                        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 6u, stream))) {
                            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                        }
                        BroadcastDictTryCastKernel<<<GridBlocksFor(rows), kBlockThreads, 0,
                                                     stream>>>(
                            src_dev, dict_meta.is_global_dict, b_sbase.As<uint32_t>(),
                            dict_meta.total_entries, b_evals.ptr, b_estate.As<uint8_t>(), rows,
                            static_cast<uint8_t>(dst_out->dtype), d_filter_bits, dst_out->d_data,
                            dst_out->d_valid_bits, d_flags);
                        if (HipFail(hipGetLastError()) ||
                            HipFail(hipMemcpyAsync(h_flags, d_flags,
                                                   sizeof(uint32_t) * flag_count,
                                                   hipMemcpyDeviceToHost, stream)) ||
                            HipFail(hipStreamSynchronize(stream))) {
                            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                        }
                    }
                }
                b_evals.MarkSynced();
                b_estate.MarkSynced();
                b_sbase.MarkSynced();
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
        if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * flag_count,
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if ((h_flags[1] & 4u) != 0u && (h_flags[1] & 2u) == 0u &&
            !(strict_mode != 0u && (h_flags[1] & 1u) != 0u)) {
            uint64_t row_ovf_cnt = 0ULL;
            std::memcpy(&row_ovf_cnt, h_flags + 6u, sizeof(uint64_t));
            if (row_ovf_cnt > 0ULL) {
                const int32_t orc = ResolveTryCastFsstOverflow(
                    src_dev, /*is_dict_mode=*/false, nullptr, rows, rows, row_ovf_cnt, eff_kind,
                    decimal_width, decimal_scale, static_cast<uint8_t>(dst_out->dtype), strict_mode,
                    is_tstz, default_tz_off_sec, d_filter_bits, dst_out->d_data,
                    dst_out->d_valid_bits, nullptr, d_flags, h_flags, flag_count, stream,
                    device_id);
                if (orc != TENZZA_EXPR_OK) return orc;
                h_flags[1] &= ~4u;
            }
        }
    }

    dst_out->row_count = rows;
    dst_out->has_nulls = (h_flags[0] != 0u) ? 1u : 0u;
    dst_out->_reserved_m2 = static_cast<uint64_t>(h_flags[1]) |
                            (static_cast<uint64_t>(h_flags[4] & 3u) << 8u);
    if ((h_flags[1] & 8u) != 0u) {
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }
    if ((h_flags[1] & (2u | 4u)) != 0u || (strict_mode != 0u && (h_flags[1] & 1u) != 0u)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    return TENZZA_EXPR_OK;
}
