// SPDX-License-Identifier: Apache-2.0
// Host FSST symbol-table trainer and GPU deduplicated FSST compaction kernels
// for large TENZZA_COL_VARCHAR_NATIVE_COMP columns.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#pragma once

#include "runtime/prim_compat.hpp"
#include "common/storage_views/vn_dict_view.hpp"
#include "storage/block_fsst_sym_cache.hpp"
#include "storage/varchar_native_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tenzza::storage::internal {
namespace vnative_fsst {

using namespace vnative_detail;

constexpr uint32_t kFsstMaxSyms = 255u;
constexpr uint32_t kFsstEscapeCode = 255u;
constexpr uint32_t kFsstSampleMaxStrings = 8192u;
constexpr uint32_t kFsstSampleMaxPerStr = 512u;
constexpr uint32_t kFsstSampleMaxBytes = 512u << 10; // 512 KiB host training sample

// Non-evicting RAII device buffer used during compaction so compaction can never
// displace resident columns from the GPU column store.
struct CompactNoEvictBuf {
    void *ptr = nullptr;
    size_t bytes = 0u;
    hipStream_t sync_stream = nullptr;

    void Reset() {
        if (ptr) {
            if (sync_stream) (void)hipStreamSynchronize(sync_stream);
            (void)hipFree(ptr);
            ptr = nullptr;
            bytes = 0u;
            sync_stream = nullptr;
        }
    }
    ~CompactNoEvictBuf() { Reset(); }

    template <class T>
    bool Alloc(size_t count, hipStream_t s) {
        Reset();
        const size_t need = std::max<size_t>(16u, Align256(count * sizeof(T)));
        if (hipMalloc(&ptr, need) == hipSuccess) {
            bytes = need;
            sync_stream = s;
            return true;
        }
        (void)hipGetLastError();
        DrainAllIdleScratchPools(0);
        if (hipMalloc(&ptr, need) == hipSuccess) {
            bytes = need;
            sync_stream = s;
            return true;
        }
        (void)hipGetLastError();
        return false;
    }

    template <class T>
    T *As() const {
        return static_cast<T *>(ptr);
    }

    template <class T>
    T *Release() {
        T *p = static_cast<T *>(ptr);
        ptr = nullptr;
        bytes = 0u;
        sync_stream = nullptr;
        return p;
    }
};

// Shared-memory-resident (~5.8 KiB) bucketed longest-match FSST encoder table.
// Multi-byte symbols (len 2..8) are grouped by first byte and sorted by descending
// length so the first match in each bucket is strictly the longest matching symbol.
struct FsstGpuEncoderTable {
    uint64_t bkt_word[256];
    uint64_t bkt_mask[256];
    uint16_t bkt_start[256];
    uint16_t bkt_end[256];
    uint8_t bkt_code[256];
    uint8_t bkt_len[256];
    uint8_t single_code[256];
    uint32_t num_multi;
    uint32_t num_syms;
};

struct TrainedFsstTable {
    uint64_t sym_table[256];
    uint8_t sym_len[256];
    uint8_t sym_utf8_len[256];
    uint64_t sym_has_nl[4];
    FsstGpuEncoderTable enc;
    uint64_t sample_raw_bytes = 0ULL;
    uint64_t sample_fsst_bytes = 0ULL;
};

struct FsstSymEntry {
    uint64_t val = 0ULL;
    uint8_t len = 0u;
};

inline uint64_t FsstLenMask(uint8_t len) {
    return (len >= 8u) ? ~0ULL : ((len == 0u) ? 0ULL : ((1ULL << (static_cast<uint32_t>(len) * 8u)) - 1ULL));
}

inline uint64_t HostLoadUpTo8(const uint8_t *p, uint32_t rem) {
    uint64_t w = 0ULL;
    if (rem >= 8u) {
        std::memcpy(&w, p, 8u);
        return w;
    }
    for (uint32_t k = 0u; k < rem; ++k) {
        w |= static_cast<uint64_t>(p[k]) << (k << 3u);
    }
    return w;
}

inline void BuildEncoderTableFromSyms(const std::vector<FsstSymEntry> &syms,
                                      FsstGpuEncoderTable &enc) {
    std::memset(&enc, 0, sizeof(enc));
    std::memset(enc.single_code, 0xFF, sizeof(enc.single_code));
    enc.num_syms = static_cast<uint32_t>(syms.size());

    struct MultiRec {
        uint8_t b0;
        uint8_t len;
        uint8_t code;
        uint64_t word;
    };
    std::vector<MultiRec> multis;
    multis.reserve(syms.size());

    for (size_t i = 0u; i < syms.size() && i < kFsstMaxSyms; ++i) {
        const uint8_t len = syms[i].len;
        const uint64_t val = syms[i].val;
        const uint8_t code = static_cast<uint8_t>(i);
        if (len == 1u) {
            enc.single_code[static_cast<uint8_t>(val & 0xFFULL)] = code;
        } else if (len >= 2u && len <= 8u) {
            multis.push_back(MultiRec{static_cast<uint8_t>(val & 0xFFULL), len, code, val});
        }
    }

    std::sort(multis.begin(), multis.end(), [](const MultiRec &a, const MultiRec &b) {
        if (a.b0 != b.b0) return a.b0 < b.b0;
        if (a.len != b.len) return a.len > b.len;
        return a.code < b.code;
    });

    enc.num_multi = static_cast<uint32_t>(multis.size());
    uint16_t cur = 0u;
    for (uint32_t b = 0u; b < 256u; ++b) {
        enc.bkt_start[b] = cur;
        while (cur < multis.size() && multis[cur].b0 == static_cast<uint8_t>(b)) {
            enc.bkt_word[cur] = multis[cur].word;
            enc.bkt_mask[cur] = FsstLenMask(multis[cur].len);
            enc.bkt_code[cur] = multis[cur].code;
            enc.bkt_len[cur] = multis[cur].len;
            ++cur;
        }
        enc.bkt_end[b] = cur;
    }
}

// Trains a 255-symbol FSST table over a host string sample using iterative
// longest-match counting and symbol-pair merging (5 generations).
inline bool TrainFsstSymbolTableHost(const uint8_t *sample_bytes,
                                     const uint32_t *sample_offs,
                                     const uint32_t *sample_lens,
                                     uint32_t num_samples,
                                     uint32_t total_sample_bytes,
                                     TrainedFsstTable &out) {
    out = TrainedFsstTable{};
    if (!sample_bytes || !sample_offs || !sample_lens || num_samples == 0u ||
        total_sample_bytes < 1024u) {
        return false;
    }

    std::vector<FsstSymEntry> syms;
    syms.reserve(kFsstMaxSyms);
    FsstGpuEncoderTable cur_enc{};

    constexpr uint32_t kNumGens = 8u;
    constexpr uint32_t kGenPct[kNumGens] = {12u, 24u, 38u, 52u, 68u, 84u, 100u, 100u};

    // Virtual code space: [0..num_syms-1] = table symbols, [256..511] = escaped literal bytes.
    std::vector<uint32_t> count1(512u, 0u);
    std::vector<uint32_t> count2(512u * 512u, 0u);
    std::vector<uint16_t> active_codes;
    active_codes.reserve(512u);

    for (uint32_t gen = 0u; gen < kNumGens; ++gen) {
        BuildEncoderTableFromSyms(syms, cur_enc);
        std::fill(count1.begin(), count1.end(), 0u);
        std::fill(count2.begin(), count2.end(), 0u);

        const uint32_t byte_budget = std::max<uint32_t>(
            4096u, static_cast<uint32_t>((static_cast<uint64_t>(total_sample_bytes) * kGenPct[gen]) /
                                         100ULL));
        uint32_t seen_bytes = 0u;

        for (uint32_t si = 0u; si < num_samples && seen_bytes < byte_budget; ++si) {
            const uint32_t slen = sample_lens[si];
            const uint32_t soff = sample_offs[si];
            if (slen == 0u || soff > total_sample_bytes || slen > total_sample_bytes - soff) {
                continue;
            }
            const uint8_t *p = sample_bytes + soff;
            uint32_t pos = 0u;
            uint32_t prev_vc = 512u;
            while (pos < slen) {
                const uint32_t rem = slen - pos;
                const uint8_t b0 = p[pos];
                const uint32_t b_lo = cur_enc.bkt_start[b0];
                const uint32_t b_hi = cur_enc.bkt_end[b0];
                uint32_t mlen = 0u;
                uint32_t vc = 256u + static_cast<uint32_t>(b0);
                if (b_lo < b_hi && rem >= 2u) {
                    const uint64_t w = HostLoadUpTo8(p + pos, rem);
                    for (uint32_t k = b_lo; k < b_hi; ++k) {
                        const uint32_t cl = static_cast<uint32_t>(cur_enc.bkt_len[k]);
                        if (cl <= rem &&
                            ((w ^ cur_enc.bkt_word[k]) & cur_enc.bkt_mask[k]) == 0ULL) {
                            mlen = cl;
                            vc = static_cast<uint32_t>(cur_enc.bkt_code[k]);
                            break;
                        }
                    }
                }
                if (mlen == 0u) {
                    const uint8_t sc = cur_enc.single_code[b0];
                    if (sc != 255u) {
                        vc = static_cast<uint32_t>(sc);
                    }
                    mlen = 1u;
                }
                count1[vc] += 1u;
                if (prev_vc < 512u) {
                    count2[prev_vc * 512u + vc] += 1u;
                }
                prev_vc = vc;
                pos += mlen;
            }
            seen_bytes += slen;
        }

        auto vc_sym = [&](uint32_t vc) -> FsstSymEntry {
            if (vc < syms.size()) return syms[vc];
            return FsstSymEntry{static_cast<uint64_t>(vc - 256u), 1u};
        };

        active_codes.clear();
        for (uint32_t c = 0u; c < 512u; ++c) {
            if (count1[c] > 0u) active_codes.push_back(static_cast<uint16_t>(c));
        }
        if (active_codes.empty()) return false;

        // Deduplicate candidates by (val << 4 | len) key; sum gains across equivalent splits.
        struct CandKey {
            uint64_t val;
            uint8_t len;
            bool operator==(const CandKey &o) const noexcept { return val == o.val && len == o.len; }
        };
        struct CandKeyHash {
            size_t operator()(const CandKey &k) const noexcept {
                uint64_t h = k.val ^ (static_cast<uint64_t>(k.len) * 0x9E3779B97F4A7C15ULL);
                h ^= h >> 33u;
                h *= 0xFF51AFD7ED558CCDULL;
                return static_cast<size_t>(h ^ (h >> 33u));
            }
        };

        std::unordered_map<CandKey, uint64_t, CandKeyHash> cand_gain;
        cand_gain.reserve(active_codes.size() * 8u);

        for (uint16_t c1_u16 : active_codes) {
            const uint32_t c1 = static_cast<uint32_t>(c1_u16);
            const FsstSymEntry s1 = vc_sym(c1);
            if (s1.len == 0u || s1.len > 8u) continue;
            const uint64_t g1 = static_cast<uint64_t>(count1[c1]) * static_cast<uint64_t>(s1.len);
            // Boncz FSST single-byte weighting: prevent frequent single bytes from being
            // evicted and incurring 2-byte escape penalties on residual bytes.
            const uint64_t eff_g1 = (s1.len == 1u) ? (g1 * 8ULL) : g1;
            cand_gain[CandKey{s1.val, s1.len}] += eff_g1;

            if (s1.len >= 8u) continue;
            const uint32_t *row2 = count2.data() + c1 * 512u;
            for (uint16_t c2_u16 : active_codes) {
                const uint32_t c2 = static_cast<uint32_t>(c2_u16);
                const uint32_t cnt2 = row2[c2];
                if (cnt2 < 2u) continue;
                const FsstSymEntry s2 = vc_sym(c2);
                const uint32_t mlen = static_cast<uint32_t>(s1.len) + static_cast<uint32_t>(s2.len);
                if (s2.len == 0u || mlen > 8u) continue;
                const uint64_t mval = s1.val | (s2.val << (static_cast<uint32_t>(s1.len) * 8u));
                const uint64_t g2 = static_cast<uint64_t>(cnt2) * static_cast<uint64_t>(mlen);
                cand_gain[CandKey{mval, static_cast<uint8_t>(mlen)}] += g2;
            }
        }

        struct ScoredCand {
            uint64_t val;
            uint64_t gain;
            uint8_t len;
        };
        std::vector<ScoredCand> ranked;
        ranked.reserve(cand_gain.size());
        for (const auto &kv : cand_gain) {
            ranked.push_back(ScoredCand{kv.first.val, kv.second, kv.first.len});
        }
        const size_t keep = std::min<size_t>(kFsstMaxSyms, ranked.size());
        if (keep == 0u) return false;
        std::partial_sort(ranked.begin(), ranked.begin() + static_cast<ptrdiff_t>(keep),
                          ranked.end(), [](const ScoredCand &a, const ScoredCand &b) {
                              if (a.gain != b.gain) return a.gain > b.gain;
                              if (a.len != b.len) return a.len > b.len;
                              return a.val < b.val;
                          });

        syms.clear();
        syms.reserve(keep);
        for (size_t i = 0u; i < keep; ++i) {
            syms.push_back(FsstSymEntry{ranked[i].val, ranked[i].len});
        }
    }

    if (syms.empty()) return false;

    // Finalize decoder metadata (bit-exact match with ImportFsstDecoder / FsstDecompressTo).
    std::memset(out.sym_table, 0, sizeof(out.sym_table));
    std::memset(out.sym_len, 0, sizeof(out.sym_len));
    std::memset(out.sym_utf8_len, 0, sizeof(out.sym_utf8_len));
    std::memset(out.sym_has_nl, 0, sizeof(out.sym_has_nl));

    for (size_t c = 0u; c < syms.size() && c < kFsstMaxSyms; ++c) {
        const uint8_t slen = syms[c].len;
        const uint64_t sval = syms[c].val & FsstLenMask(slen);
        out.sym_table[c] = sval;
        out.sym_len[c] = slen;
        uint8_t u8 = 0u;
        bool has_nl = false;
        for (uint8_t j = 0u; j < slen; ++j) {
            const uint8_t b = static_cast<uint8_t>((sval >> (static_cast<uint32_t>(j) * 8u)) & 0xFFULL);
            if ((b & 0xC0u) != 0x80u) ++u8;
            if (b == static_cast<uint8_t>('\n')) has_nl = true;
        }
        out.sym_utf8_len[c] = u8;
        if (has_nl) {
            out.sym_has_nl[c >> 6u] |= (1ULL << (c & 63u));
        }
    }

    BuildEncoderTableFromSyms(syms, out.enc);

    // Measure exact compression ratio across the full host sample.
    uint64_t raw_tot = 0ULL;
    uint64_t comp_tot = 0ULL;
    for (uint32_t si = 0u; si < num_samples; ++si) {
        const uint32_t slen = sample_lens[si];
        const uint32_t soff = sample_offs[si];
        if (slen == 0u || soff > total_sample_bytes || slen > total_sample_bytes - soff) continue;
        const uint8_t *p = sample_bytes + soff;
        raw_tot += static_cast<uint64_t>(slen);
        uint32_t pos = 0u;
        while (pos < slen) {
            const uint32_t rem = slen - pos;
            const uint8_t b0 = p[pos];
            const uint32_t b_lo = out.enc.bkt_start[b0];
            const uint32_t b_hi = out.enc.bkt_end[b0];
            uint32_t mlen = 0u;
            if (b_lo < b_hi && rem >= 2u) {
                const uint64_t w = HostLoadUpTo8(p + pos, rem);
                for (uint32_t k = b_lo; k < b_hi; ++k) {
                    const uint32_t cl = static_cast<uint32_t>(out.enc.bkt_len[k]);
                    if (cl <= rem &&
                        ((w ^ out.enc.bkt_word[k]) & out.enc.bkt_mask[k]) == 0ULL) {
                        mlen = cl;
                        break;
                    }
                }
            }
            if (mlen != 0u) {
                comp_tot += 1ULL;
                pos += mlen;
            } else {
                comp_tot += (out.enc.single_code[b0] != 255u) ? 1ULL : 2ULL;
                pos += 1u;
            }
        }
    }

    out.sample_raw_bytes = raw_tot;
    out.sample_fsst_bytes = comp_tot;
    return (raw_tot > 0ULL && comp_tot < raw_tot);
}

__device__ __forceinline__ uint32_t FsstFindSegByEidDev(const uint32_t *__restrict__ d_seg_prefix,
                                                        uint32_t num_segs, uint32_t eid) {
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_seg_prefix[mid] <= eid) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ uint32_t FsstFindSegByRowDev(
    const VarcharNativeSegDesc *__restrict__ d_segs, uint32_t num_segs, uint64_t row) {
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_segs[mid].row_start <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ uint64_t FsstLoadUpTo8Dev(const uint8_t *p, uint32_t rem) {
    uint64_t w = 0ULL;
    if (rem >= 8u) {
        __builtin_memcpy(&w, p, 8u);
        return w;
    }
    for (uint32_t k = 0u; k < rem; ++k) {
        w |= static_cast<uint64_t>(p[k]) << (k << 3u);
    }
    return w;
}

template <bool kEmit>
__device__ __forceinline__ uint32_t FsstEncodeSpanDev(const uint8_t *ptr, uint32_t len,
                                                      const FsstGpuEncoderTable &s_tbl,
                                                      uint8_t *dst) {
    uint32_t pos = 0u;
    uint32_t out_pos = 0u;
    while (pos < len) {
        const uint32_t rem = len - pos;
        const uint8_t b0 = ptr[pos];
        const uint32_t b_lo = static_cast<uint32_t>(s_tbl.bkt_start[b0]);
        const uint32_t b_hi = static_cast<uint32_t>(s_tbl.bkt_end[b0]);
        uint32_t matched_len = 0u;
        uint8_t matched_code = kFsstEscapeCode;
        if (b_lo < b_hi && rem >= 2u) {
            const uint64_t w = FsstLoadUpTo8Dev(ptr + pos, rem);
            for (uint32_t k = b_lo; k < b_hi; ++k) {
                const uint32_t sl = static_cast<uint32_t>(s_tbl.bkt_len[k]);
                if (sl <= rem && ((w ^ s_tbl.bkt_word[k]) & s_tbl.bkt_mask[k]) == 0ULL) {
                    matched_len = sl;
                    matched_code = s_tbl.bkt_code[k];
                    break;
                }
            }
        }
        if (matched_len != 0u) {
            if constexpr (kEmit) dst[out_pos] = matched_code;
            out_pos += 1u;
            pos += matched_len;
        } else {
            const uint8_t sc = s_tbl.single_code[b0];
            if (sc != kFsstEscapeCode) {
                if constexpr (kEmit) dst[out_pos] = sc;
                out_pos += 1u;
            } else {
                if constexpr (kEmit) {
                    dst[out_pos] = kFsstEscapeCode;
                    dst[out_pos + 1u] = b0;
                }
                out_pos += 2u;
            }
            pos += 1u;
        }
    }
    return out_pos;
}

__global__ void FsstSampleWinnersKernel(
    const VarcharNativeSegDesc *__restrict__ d_old_segs, const uint32_t *__restrict__ d_seg_prefix,
    uint32_t num_old_segs, const uint32_t *__restrict__ d_old_idx,
    const uint8_t *__restrict__ d_old_bytes, const uint32_t *__restrict__ d_winner_old_eid,
    uint32_t base_code, uint32_t uniq_ne, uint32_t sample_cnt, uint32_t max_sample_bytes,
    uint32_t *__restrict__ d_cursor, uint32_t *__restrict__ d_sample_offs,
    uint32_t *__restrict__ d_sample_lens, uint8_t *__restrict__ d_sample_bytes) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < sample_cnt; i += stride) {
        d_sample_offs[i] = 0u;
        d_sample_lens[i] = 0u;
        const uint32_t nc =
            base_code + static_cast<uint32_t>((static_cast<uint64_t>(i) * uniq_ne) / sample_cnt);
        const uint32_t eid = d_winner_old_eid[nc];
        const uint32_t seg_idx = FsstFindSegByEidDev(d_seg_prefix, num_old_segs, eid);
        const uint32_t code = eid - d_seg_prefix[seg_idx];
        const VarcharNativeSegDesc seg = d_old_segs[seg_idx];
        const auto view = tenzza::common::storage_views::VNativeDictView::FromSeg(
            seg, nullptr, d_old_idx, d_old_bytes);
        const auto sp = view.ReadEntryRaw(code);
        if (sp.is_null != 0u || sp.ptr == nullptr || sp.len == 0u) continue;
        const uint32_t take = (sp.len < kFsstSampleMaxPerStr) ? sp.len : kFsstSampleMaxPerStr;
        const uint32_t off = atomicAdd(d_cursor, take);
        if (off <= max_sample_bytes && take <= max_sample_bytes - off) {
            d_sample_offs[i] = off;
            d_sample_lens[i] = take;
            for (uint32_t b = 0u; b < take; ++b) {
                d_sample_bytes[off + b] = sp.ptr[b];
            }
        }
    }
}

__global__ void FsstMeasureWinnersKernel(
    const VarcharNativeSegDesc *__restrict__ d_old_segs, const uint32_t *__restrict__ d_seg_prefix,
    uint32_t num_old_segs, const uint32_t *__restrict__ d_old_idx,
    const uint8_t *__restrict__ d_old_bytes, const uint32_t *__restrict__ d_winner_old_eid,
    const FsstGpuEncoderTable *__restrict__ d_enc_tbl, uint32_t base_code, uint32_t new_num_entries,
    uint32_t *__restrict__ d_entry_clen, uint64_t *__restrict__ d_total_fsst_bytes) {
    __shared__ FsstGpuEncoderTable s_tbl;
    __shared__ uint64_t s_sum[256];
    const uint32_t tx = threadIdx.x;
    s_tbl.bkt_word[tx] = d_enc_tbl->bkt_word[tx];
    s_tbl.bkt_mask[tx] = d_enc_tbl->bkt_mask[tx];
    s_tbl.bkt_start[tx] = d_enc_tbl->bkt_start[tx];
    s_tbl.bkt_end[tx] = d_enc_tbl->bkt_end[tx];
    s_tbl.bkt_code[tx] = d_enc_tbl->bkt_code[tx];
    s_tbl.bkt_len[tx] = d_enc_tbl->bkt_len[tx];
    s_tbl.single_code[tx] = d_enc_tbl->single_code[tx];
    if (tx == 0u) {
        s_tbl.num_multi = d_enc_tbl->num_multi;
        s_tbl.num_syms = d_enc_tbl->num_syms;
    }
    __syncthreads();

    uint64_t loc_bytes = 0ULL;
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t nc = base_code + blockIdx.x * 256u + tx; nc < new_num_entries; nc += stride) {
        const uint32_t eid = d_winner_old_eid[nc];
        const uint32_t seg_idx = FsstFindSegByEidDev(d_seg_prefix, num_old_segs, eid);
        const uint32_t code = eid - d_seg_prefix[seg_idx];
        const VarcharNativeSegDesc seg = d_old_segs[seg_idx];
        const auto view = tenzza::common::storage_views::VNativeDictView::FromSeg(
            seg, nullptr, d_old_idx, d_old_bytes);
        const auto sp = view.ReadEntryRaw(code);
        uint32_t clen = 0u;
        if (sp.is_null == 0u && sp.ptr != nullptr && sp.len > 0u) {
            clen = FsstEncodeSpanDev<false>(sp.ptr, sp.len, s_tbl, nullptr);
        }
        d_entry_clen[nc] = clen;
        loc_bytes += static_cast<uint64_t>(clen);
    }

    s_sum[tx] = loc_bytes;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) s_sum[tx] += s_sum[tx + off];
        __syncthreads();
    }
    if (tx == 0u && s_sum[0] != 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(d_total_fsst_bytes), static_cast<U64>(s_sum[0]));
    }
}

template <bool kBackwards>
__global__ void FsstEncodeWinnersKernel(
    const VarcharNativeSegDesc *__restrict__ d_old_segs, const uint32_t *__restrict__ d_seg_prefix,
    uint32_t num_old_segs, const uint32_t *__restrict__ d_old_idx,
    const uint8_t *__restrict__ d_old_bytes, const uint32_t *__restrict__ d_winner_old_eid,
    const FsstGpuEncoderTable *__restrict__ d_enc_tbl, const uint32_t *__restrict__ d_entry_pos,
    const uint32_t *__restrict__ d_entry_clen, uint32_t base_code, uint32_t new_num_entries,
    uint32_t total_fsst_bytes, uint8_t *__restrict__ d_fsst_bytes, uint32_t *__restrict__ d_err) {
    __shared__ FsstGpuEncoderTable s_tbl;
    const uint32_t tx = threadIdx.x;
    s_tbl.bkt_word[tx] = d_enc_tbl->bkt_word[tx];
    s_tbl.bkt_mask[tx] = d_enc_tbl->bkt_mask[tx];
    s_tbl.bkt_start[tx] = d_enc_tbl->bkt_start[tx];
    s_tbl.bkt_end[tx] = d_enc_tbl->bkt_end[tx];
    s_tbl.bkt_code[tx] = d_enc_tbl->bkt_code[tx];
    s_tbl.bkt_len[tx] = d_enc_tbl->bkt_len[tx];
    s_tbl.single_code[tx] = d_enc_tbl->single_code[tx];
    if (tx == 0u) {
        s_tbl.num_multi = d_enc_tbl->num_multi;
        s_tbl.num_syms = d_enc_tbl->num_syms;
    }
    __syncthreads();

    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t nc = base_code + blockIdx.x * 256u + tx; nc < new_num_entries; nc += stride) {
        const uint32_t pos_v = d_entry_pos[nc];
        const uint32_t expect_len = d_entry_clen[nc];
        if (expect_len == 0u) continue;
        uint32_t coff = 0u;
        if constexpr (kBackwards) {
            if (pos_v > total_fsst_bytes || expect_len > pos_v) {
                atomicOr(d_err, 1u);
                continue;
            }
            coff = total_fsst_bytes - pos_v;
        } else {
            if (pos_v > total_fsst_bytes || expect_len > total_fsst_bytes - pos_v) {
                atomicOr(d_err, 1u);
                continue;
            }
            coff = pos_v;
        }
        const uint32_t eid = d_winner_old_eid[nc];
        const uint32_t seg_idx = FsstFindSegByEidDev(d_seg_prefix, num_old_segs, eid);
        const uint32_t code = eid - d_seg_prefix[seg_idx];
        const VarcharNativeSegDesc seg = d_old_segs[seg_idx];
        const auto view = tenzza::common::storage_views::VNativeDictView::FromSeg(
            seg, nullptr, d_old_idx, d_old_bytes);
        const auto sp = view.ReadEntryRaw(code);
        if (sp.is_null != 0u || sp.ptr == nullptr || sp.len == 0u) {
            atomicOr(d_err, 1u);
            continue;
        }
        const uint32_t wrote = FsstEncodeSpanDev<true>(sp.ptr, sp.len, s_tbl, d_fsst_bytes + coff);
        if (wrote != expect_len) {
            atomicOr(d_err, 1u);
        }
    }
}

template <bool kBackwards>
__global__ void FsstVerifyWinnersKernel(
    const VarcharNativeSegDesc *__restrict__ d_old_segs, const uint32_t *__restrict__ d_seg_prefix,
    uint32_t num_old_segs, const uint32_t *__restrict__ d_old_idx,
    const uint8_t *__restrict__ d_old_bytes, const uint32_t *__restrict__ d_winner_old_eid,
    const uint64_t *__restrict__ d_sym_table, const uint8_t *__restrict__ d_sym_len,
    const uint32_t *__restrict__ d_entry_pos, const uint32_t *__restrict__ d_entry_clen,
    const uint8_t *__restrict__ d_fsst_bytes, uint32_t base_code, uint32_t new_num_entries,
    uint32_t total_fsst_bytes, uint32_t *__restrict__ d_err) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    const uint32_t tx = threadIdx.x;
    s_fsst.LoadSingleShotFromPtrs(d_sym_table, d_sym_len);

    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t nc = base_code + blockIdx.x * 256u + tx; nc < new_num_entries; nc += stride) {
        const uint32_t eid = d_winner_old_eid[nc];
        const uint32_t seg_idx = FsstFindSegByEidDev(d_seg_prefix, num_old_segs, eid);
        const uint32_t code = eid - d_seg_prefix[seg_idx];
        const VarcharNativeSegDesc seg = d_old_segs[seg_idx];
        const auto view = tenzza::common::storage_views::VNativeDictView::FromSeg(
            seg, nullptr, d_old_idx, d_old_bytes);
        const auto sp = view.ReadEntryRaw(code);
        const uint32_t pos_v = d_entry_pos[nc];
        const uint32_t clen = d_entry_clen[nc];
        if (sp.is_null != 0u || sp.ptr == nullptr || sp.len == 0u) {
            if (clen != 0u) atomicOr(d_err, 2u);
            continue;
        }
        uint32_t coff = 0u;
        if constexpr (kBackwards) {
            if (pos_v > total_fsst_bytes || clen > pos_v) {
                atomicOr(d_err, 2u);
                continue;
            }
            coff = total_fsst_bytes - pos_v;
        } else {
            if (pos_v > total_fsst_bytes || clen > total_fsst_bytes - pos_v) {
                atomicOr(d_err, 2u);
                continue;
            }
            coff = pos_v;
        }
        const uint8_t *cp = d_fsst_bytes + coff;
        uint32_t pos = 0u;
        bool ok = true;
        for (uint32_t i = 0u; i < clen && ok;) {
            const uint8_t c = cp[i];
            if (c == kFsstEscapeCode) {
                if (i + 1u >= clen || pos >= sp.len || sp.ptr[pos] != cp[i + 1u]) {
                    ok = false;
                    break;
                }
                ++pos;
                i += 2u;
            } else {
                const uint32_t L = static_cast<uint32_t>(s_fsst.slen[c]);
                if (L == 0u || L > 8u || pos + L > sp.len) {
                    ok = false;
                    break;
                }
                uint64_t w = s_fsst.sym[c];
                for (uint32_t k = 0u; k < L; ++k) {
                    if (sp.ptr[pos + k] != static_cast<uint8_t>(w & 0xFFULL)) {
                        ok = false;
                        break;
                    }
                    w >>= 8u;
                }
                pos += L;
                i += 1u;
            }
        }
        if (!ok || pos != sp.len) {
            atomicOr(d_err, 2u);
        }
    }
}

__global__ void FsstScatterRowsKernel(
    const VarcharNativeSegDesc *__restrict__ d_old_segs, const uint32_t *__restrict__ d_seg_prefix,
    uint32_t num_old_segs, const uint8_t *__restrict__ d_old_packed,
    const uint32_t *__restrict__ d_eid_to_new_code, const uint32_t *__restrict__ d_entry_coff,
    const uint32_t *__restrict__ d_entry_clen, uint32_t base_code, uint64_t total_rows,
    uint32_t *__restrict__ d_fsst_coffs, uint32_t *__restrict__ d_fsst_clens) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x; r < total_rows;
         r += stride) {
        const uint32_t seg_idx = FsstFindSegByRowDev(d_old_segs, num_old_segs, r);
        const VarcharNativeSegDesc seg = d_old_segs[seg_idx];
        uint32_t nc = 0u;
        if (seg.valid_kind != TENZZA_VALID_ALL_NULL && seg.num_entries > 1u) {
            const uint32_t r_in_seg = static_cast<uint32_t>(r - seg.row_start);
            const uint32_t old_code = tenzza::tl::UnpackBitpackedU32(
                d_old_packed + seg.packed_off, r_in_seg, seg.bit_width);
            if (old_code > 0u && old_code < seg.num_entries) {
                nc = d_eid_to_new_code[d_seg_prefix[seg_idx] + old_code];
            }
        }
        if (nc >= base_code) {
            d_fsst_coffs[r] = d_entry_coff[nc];
            d_fsst_clens[r] = d_entry_clen[nc];
        } else {
            d_fsst_coffs[r] = 0u;
            d_fsst_clens[r] = 0u;
        }
    }
}

__global__ void FsstBuildValidBitsKernel(
    const VarcharNativeSegDesc *__restrict__ d_old_segs, const uint32_t *__restrict__ d_seg_prefix,
    uint32_t num_old_segs, const uint8_t *__restrict__ d_old_packed,
    const uint32_t *__restrict__ d_eid_to_new_code, uint64_t total_rows, uint64_t num_words,
    uint64_t *__restrict__ d_valid_bits) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x; w < num_words;
         w += stride) {
        const uint64_t r0 = w << 6u;
        const uint64_t r1 = (r0 + 64ULL < total_rows) ? (r0 + 64ULL) : total_rows;
        uint32_t seg_idx = FsstFindSegByRowDev(d_old_segs, num_old_segs, r0);
        VarcharNativeSegDesc seg = d_old_segs[seg_idx];
        uint64_t word = 0ULL;
        for (uint64_t r = r0; r < r1; ++r) {
            while (r >= seg.row_start + static_cast<uint64_t>(seg.row_count) &&
                   seg_idx + 1u < num_old_segs) {
                ++seg_idx;
                seg = d_old_segs[seg_idx];
            }
            uint32_t nc = 0u;
            if (seg.valid_kind != TENZZA_VALID_ALL_NULL && seg.num_entries > 1u) {
                const uint32_t r_in_seg = static_cast<uint32_t>(r - seg.row_start);
                const uint32_t old_code = tenzza::tl::UnpackBitpackedU32(
                    d_old_packed + seg.packed_off, r_in_seg, seg.bit_width);
                if (old_code > 0u && old_code < seg.num_entries) {
                    nc = d_eid_to_new_code[d_seg_prefix[seg_idx] + old_code];
                }
            }
            if (nc != 0u) {
                word |= (1ULL << static_cast<uint32_t>(r - r0));
            }
        }
        d_valid_bits[w] = word;
    }
}

__global__ void FsstRepackDictCodesKernel(
    const VarcharNativeSegDesc *__restrict__ d_old_segs, const uint32_t *__restrict__ d_seg_prefix,
    uint32_t num_old_segs, const uint8_t *__restrict__ d_old_packed,
    const uint32_t *__restrict__ d_eid_to_new_code, uint64_t total_rows, uint8_t new_bw,
    uint64_t num_words, uint32_t *__restrict__ d_new_packed_words) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    const uint64_t bw64 = static_cast<uint64_t>(new_bw);
    for (uint64_t w_idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         w_idx < num_words; w_idx += stride) {
        const uint64_t bit_lo = w_idx * 32ULL;
        const uint64_t r_first = bit_lo / bw64;
        uint64_t r_last = (bit_lo + 31ULL) / bw64;
        if (r_last >= total_rows) r_last = total_rows - 1ULL;
        uint32_t seg_idx = FsstFindSegByRowDev(d_old_segs, num_old_segs, r_first);
        VarcharNativeSegDesc seg = d_old_segs[seg_idx];
        uint32_t word = 0u;
        for (uint64_t r = r_first; r <= r_last; ++r) {
            while (r >= seg.row_start + static_cast<uint64_t>(seg.row_count) &&
                   seg_idx + 1u < num_old_segs) {
                ++seg_idx;
                seg = d_old_segs[seg_idx];
            }
            uint32_t new_code = 0u;
            if (seg.valid_kind != TENZZA_VALID_ALL_NULL && seg.num_entries > 1u) {
                const uint32_t r_in_seg = static_cast<uint32_t>(r - seg.row_start);
                const uint32_t old_code = tenzza::tl::UnpackBitpackedU32(
                    d_old_packed + seg.packed_off, r_in_seg, seg.bit_width);
                if (old_code > 0u && old_code < seg.num_entries) {
                    new_code = d_eid_to_new_code[d_seg_prefix[seg_idx] + old_code];
                }
            }
            const uint64_t bit_pos = r * bw64;
            if (bit_pos >= bit_lo) {
                word |= (new_code << static_cast<uint32_t>(bit_pos - bit_lo));
            } else {
                word |= (new_code >> static_cast<uint32_t>(bit_lo - bit_pos));
            }
        }
        d_new_packed_words[w_idx] = word;
    }
}

__global__ void FsstAccumWeightsKernel(
    const uint32_t *__restrict__ d_eid_to_new_code, const uint32_t *__restrict__ d_old_weights,
    uint32_t total_old_entries, uint32_t null_w_u32, uint32_t empty_w_u32, uint8_t has_empty,
    uint32_t base_code, uint32_t *__restrict__ d_new_weights) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_new_weights[0] = null_w_u32;
        if (has_empty != 0u) d_new_weights[1] = empty_w_u32;
    }
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t eid = blockIdx.x * 256u + threadIdx.x; eid < total_old_entries; eid += stride) {
        const uint32_t nc = d_eid_to_new_code[eid];
        if (nc >= base_code) {
            const uint32_t w = d_old_weights[eid];
            if (w > 0u) atomicAdd(&d_new_weights[nc], w);
        }
    }
}

// Attempts to replace `col` (currently all-LOCAL_DICT) with a single deduplicated
// TENZZA_VNATIVE_SEG_DICT_FSST or TENZZA_VNATIVE_SEG_FSST segment whose shared d_bytes pool
// stores FSST-compressed unique dictionary entries.
// Returns true iff `col` was atomically compacted and verified 100% lossless.
// Uses strictly non-evicting allocations; on any miss or budget check, leaves `col` untouched.
inline bool TryCompactLocalDictWinnersToFsst(
    GpuVarcharNativeCompCol &col, const uint32_t *d_seg_prefix, uint32_t num_old_segs,
    uint32_t total_old_entries, const uint32_t *d_eid_to_new_code,
    const uint32_t *d_winner_old_eid, bool has_empty, uint32_t base_code,
    uint32_t new_num_entries, uint8_t new_bw, uint64_t new_packed_bytes_u64, uint64_t uniq_ne,
    uint64_t uniq_bytes, uint64_t null_w, uint64_t empty_w, size_t best_non_fsst_vram,
    size_t min_fsst_savings, uint64_t max_seg_bytes, uint64_t max_packed_bytes,
    hipStream_t stream) {
    if (uniq_ne < 64ULL || uniq_bytes < (4ULL << 20) || new_num_entries <= base_code ||
        col.total_rows == 0ULL || col.total_rows > 0x7FFFFFFFULL) {
        return false;
    }

    const size_t valid_words = (null_w > 0ULL) ? static_cast<size_t>((col.total_rows + 63ULL) >> 6u) : 0u;
    const size_t valid_bytes_exact = valid_words * sizeof(uint64_t);
    const size_t b_segs = Align256(sizeof(VarcharNativeSegDesc));
    const size_t b_coffs =
        std::max<size_t>(16u, Align256(static_cast<size_t>(col.total_rows) * sizeof(uint32_t)));
    const size_t b_clens = b_coffs;
    const size_t b_syms = Align256(256u * sizeof(uint64_t));
    const size_t b_slens = Align256(256u * sizeof(uint8_t));
    const size_t b_utf8 = Align256(256u * sizeof(uint8_t));
    const size_t b_nl = Align256(4u * sizeof(uint64_t));
    const size_t b_valid = (valid_bytes_exact > 0u) ? Align256(valid_bytes_exact) : 0u;
    const size_t flat_fsst_fixed_vram =
        b_segs + b_coffs + b_clens + b_syms + b_slens + b_utf8 + b_nl + b_valid;

    const size_t b_packed =
        std::max<size_t>(16u, Align256(static_cast<size_t>(new_packed_bytes_u64) + 16u));
    const size_t b_idx =
        std::max<size_t>(16u, Align256(static_cast<size_t>(new_num_entries) * sizeof(uint32_t)));
    const size_t b_weights = b_idx;
    const size_t dict_fsst_fixed_vram =
        b_segs + b_packed + b_idx + b_weights + b_syms + b_slens + b_utf8 + b_nl;
    const bool use_dict_fsst = (new_bw >= 1u) && (new_packed_bytes_u64 <= max_packed_bytes) &&
                               (dict_fsst_fixed_vram < flat_fsst_fixed_vram);
    const size_t fsst_fixed_vram = use_dict_fsst ? dict_fsst_fixed_vram : flat_fsst_fixed_vram;

    if (fsst_fixed_vram + min_fsst_savings >= best_non_fsst_vram) {
        return false;
    }

    // 1. Sample up to 4096 evenly spaced unique dictionary entries (<= 256 KiB) for FSST training.
    const uint32_t sample_cnt =
        static_cast<uint32_t>(std::min<uint64_t>(uniq_ne, static_cast<uint64_t>(kFsstSampleMaxStrings)));
    CompactNoEvictBuf d_sample_cursor;
    CompactNoEvictBuf d_sample_offs;
    CompactNoEvictBuf d_sample_lens;
    CompactNoEvictBuf d_sample_bytes;
    if (!d_sample_cursor.Alloc<uint32_t>(4u, stream) ||
        !d_sample_offs.Alloc<uint32_t>(sample_cnt, stream) ||
        !d_sample_lens.Alloc<uint32_t>(sample_cnt, stream) ||
        !d_sample_bytes.Alloc<uint8_t>(kFsstSampleMaxBytes, stream)) {
        return false;
    }
    if (hipMemsetAsync(d_sample_cursor.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    const uint32_t sample_grid = std::max<uint32_t>(1u, (sample_cnt + 255u) / 256u);
    FsstSampleWinnersKernel<<<sample_grid, 256u, 0, stream>>>(
        col.d_segs, d_seg_prefix, num_old_segs, col.d_idx, col.d_bytes, d_winner_old_eid,
        base_code, static_cast<uint32_t>(uniq_ne), sample_cnt, kFsstSampleMaxBytes,
        d_sample_cursor.As<uint32_t>(), d_sample_offs.As<uint32_t>(),
        d_sample_lens.As<uint32_t>(), d_sample_bytes.As<uint8_t>());

    uint32_t h_cursor = 0u;
    std::vector<uint32_t> h_sample_offs(sample_cnt, 0u);
    std::vector<uint32_t> h_sample_lens(sample_cnt, 0u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&h_cursor, d_sample_cursor.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipMemcpyAsync(h_sample_offs.data(), d_sample_offs.ptr, sample_cnt * sizeof(uint32_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_sample_lens.data(), d_sample_lens.ptr, sample_cnt * sizeof(uint32_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    const uint32_t copy_sample_bytes = std::min<uint32_t>(h_cursor, kFsstSampleMaxBytes);
    if (copy_sample_bytes < 1024u) {
        return false;
    }
    std::vector<uint8_t> h_sample_bytes(copy_sample_bytes);
    if (hipMemcpyAsync(h_sample_bytes.data(), d_sample_bytes.ptr, copy_sample_bytes,
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    d_sample_cursor.sync_stream = nullptr;
    d_sample_offs.sync_stream = nullptr;
    d_sample_lens.sync_stream = nullptr;
    d_sample_bytes.sync_stream = nullptr;
    d_sample_cursor.Reset();
    d_sample_offs.Reset();
    d_sample_lens.Reset();
    d_sample_bytes.Reset();

    // 2. Train 255-symbol FSST table on host and gate on sample compression ratio.
    TrainedFsstTable trained{};
    if (!TrainFsstSymbolTableHost(h_sample_bytes.data(), h_sample_offs.data(), h_sample_lens.data(),
                                  sample_cnt, copy_sample_bytes, trained)) {
        return false;
    }
    if (trained.sample_raw_bytes == 0ULL ||
        trained.sample_fsst_bytes * 100ULL >= trained.sample_raw_bytes * 88ULL) {
        return false;
    }
    const uint64_t est_fsst_bytes =
        (uniq_bytes / trained.sample_raw_bytes) * trained.sample_fsst_bytes +
        ((uniq_bytes % trained.sample_raw_bytes) * trained.sample_fsst_bytes) /
            trained.sample_raw_bytes;
    // Allow 10% headroom over sample projection before rejecting early.
    const size_t est_vram_floor =
        fsst_fixed_vram + static_cast<size_t>((est_fsst_bytes * 90ULL) / 100ULL);
    if (est_vram_floor + min_fsst_savings >= best_non_fsst_vram) {
        return false;
    }

    // 3. Pass 1 GPU: compute exact FSST compressed byte length for every unique dictionary entry.
    CompactNoEvictBuf d_enc_tbl;
    CompactNoEvictBuf d_entry_clen;
    CompactNoEvictBuf d_entry_coff;
    CompactNoEvictBuf d_total_and_err;
    CompactNoEvictBuf d_scan_tmp;

    size_t scan_tmp_bytes = 0u;
    const hipError_t scan_sz_rc =
        use_dict_fsst
            ? tenzza::runtime::prim::InclusiveSum(
                  nullptr, scan_tmp_bytes, static_cast<const uint32_t *>(nullptr),
                  static_cast<uint32_t *>(nullptr), static_cast<size_t>(new_num_entries), stream)
            : tenzza::runtime::prim::ExclusiveSum(
                  nullptr, scan_tmp_bytes, static_cast<const uint32_t *>(nullptr),
                  static_cast<uint32_t *>(nullptr), static_cast<size_t>(new_num_entries) + 1u,
                  stream);
    if (scan_sz_rc != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    if (!d_enc_tbl.Alloc<FsstGpuEncoderTable>(1u, stream) ||
        !d_entry_clen.Alloc<uint32_t>(static_cast<size_t>(new_num_entries) + 1u, stream) ||
        !d_entry_coff.Alloc<uint32_t>(static_cast<size_t>(new_num_entries) + 1u, stream) ||
        !d_total_and_err.Alloc<uint64_t>(4u, stream) ||
        !d_scan_tmp.Alloc<uint8_t>(std::max<size_t>(256u, scan_tmp_bytes), stream)) {
        return false;
    }
    if (hipMemcpyAsync(d_enc_tbl.ptr, &trained.enc, sizeof(FsstGpuEncoderTable),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemsetAsync(d_entry_clen.ptr, 0, static_cast<size_t>(base_code) * sizeof(uint32_t),
                       stream) != hipSuccess ||
        hipMemsetAsync(d_entry_clen.As<uint32_t>() + new_num_entries, 0, sizeof(uint32_t),
                       stream) != hipSuccess ||
        hipMemsetAsync(d_total_and_err.ptr, 0, 32u, stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }

    const uint32_t win_grid = std::min<uint32_t>(
        4096u, std::max<uint32_t>(1u, static_cast<uint32_t>((uniq_ne + 255ULL) / 256ULL)));
    uint64_t *d_total_fsst_bytes = d_total_and_err.As<uint64_t>();
    uint32_t *d_err = reinterpret_cast<uint32_t *>(d_total_and_err.As<uint8_t>() + 16u);
    FsstMeasureWinnersKernel<<<win_grid, 256u, 0, stream>>>(
        col.d_segs, d_seg_prefix, num_old_segs, col.d_idx, col.d_bytes, d_winner_old_eid,
        d_enc_tbl.As<FsstGpuEncoderTable>(), base_code, new_num_entries,
        d_entry_clen.As<uint32_t>(), d_total_fsst_bytes);

    uint64_t total_fsst_bytes = 0ULL;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&total_fsst_bytes, d_total_fsst_bytes, sizeof(uint64_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }

    if (total_fsst_bytes == 0ULL || total_fsst_bytes > max_seg_bytes) {
        return false;
    }
    const size_t b_bytes =
        std::max<size_t>(16u, Align256(static_cast<size_t>(total_fsst_bytes) + 16u));
    const size_t fsst_vram_bytes = fsst_fixed_vram + b_bytes;
    if (fsst_vram_bytes + min_fsst_savings >= best_non_fsst_vram ||
        fsst_vram_bytes * 100u > best_non_fsst_vram * 88u) {
        return false;
    }

    // 4. Prefix sum of entry compressed lengths -> backwards ends (DICT_FSST) or forward offsets (FSST).
    size_t exec_scan_tmp = d_scan_tmp.bytes;
    const hipError_t scan_rc =
        use_dict_fsst
            ? tenzza::runtime::prim::InclusiveSum(d_scan_tmp.ptr, exec_scan_tmp,
                                                  d_entry_clen.As<uint32_t>(),
                                                  d_entry_coff.As<uint32_t>(),
                                                  static_cast<size_t>(new_num_entries), stream)
            : tenzza::runtime::prim::ExclusiveSum(d_scan_tmp.ptr, exec_scan_tmp,
                                                  d_entry_clen.As<uint32_t>(),
                                                  d_entry_coff.As<uint32_t>(),
                                                  static_cast<size_t>(new_num_entries) + 1u, stream);
    if (scan_rc != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    d_scan_tmp.sync_stream = nullptr;
    d_scan_tmp.Reset();

    // 5. Allocate final FSST resident buffers (strictly non-evicting) and encode + verify.
    CompactNoEvictBuf d_new_segs, d_new_bytes, d_new_packed, d_new_weights;
    CompactNoEvictBuf d_fsst_coffs, d_fsst_clens;
    CompactNoEvictBuf d_fsst_syms, d_fsst_slens, d_fsst_utf8_lens, d_fsst_has_nl, d_valid_bits;

    if (!d_new_segs.Alloc<VarcharNativeSegDesc>(1u, stream) ||
        !d_new_bytes.Alloc<uint8_t>(b_bytes, stream) ||
        (use_dict_fsst &&
         (!d_new_packed.Alloc<uint8_t>(b_packed, stream) ||
          !d_new_weights.Alloc<uint32_t>(new_num_entries, stream))) ||
        (!use_dict_fsst &&
         (!d_fsst_coffs.Alloc<uint32_t>(static_cast<size_t>(col.total_rows), stream) ||
          !d_fsst_clens.Alloc<uint32_t>(static_cast<size_t>(col.total_rows), stream))) ||
        !d_fsst_syms.Alloc<uint64_t>(256u, stream) ||
        !d_fsst_slens.Alloc<uint8_t>(256u, stream) ||
        !d_fsst_utf8_lens.Alloc<uint8_t>(256u, stream) ||
        !d_fsst_has_nl.Alloc<uint64_t>(4u, stream) ||
        (!use_dict_fsst && valid_words > 0u && !d_valid_bits.Alloc<uint64_t>(valid_words, stream))) {
        return false;
    }

    if (hipMemsetAsync(d_new_bytes.As<uint8_t>() + total_fsst_bytes, 0, 16u, stream) != hipSuccess ||
        (use_dict_fsst &&
         (hipMemsetAsync(d_new_packed.As<uint8_t>() + new_packed_bytes_u64, 0, 16u, stream) != hipSuccess ||
          hipMemsetAsync(d_new_weights.ptr, 0,
                         static_cast<size_t>(new_num_entries) * sizeof(uint32_t), stream) !=
              hipSuccess)) ||
        hipMemcpyAsync(d_fsst_syms.ptr, trained.sym_table, 256u * sizeof(uint64_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_fsst_slens.ptr, trained.sym_len, 256u * sizeof(uint8_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_fsst_utf8_lens.ptr, trained.sym_utf8_len, 256u * sizeof(uint8_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_fsst_has_nl.ptr, trained.sym_has_nl, 4u * sizeof(uint64_t), hipMemcpyHostToDevice, stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }

    if (use_dict_fsst) {
        FsstEncodeWinnersKernel<true><<<win_grid, 256u, 0, stream>>>(
            col.d_segs, d_seg_prefix, num_old_segs, col.d_idx, col.d_bytes, d_winner_old_eid,
            d_enc_tbl.As<FsstGpuEncoderTable>(), d_entry_coff.As<uint32_t>(),
            d_entry_clen.As<uint32_t>(), base_code, new_num_entries,
            static_cast<uint32_t>(total_fsst_bytes), d_new_bytes.As<uint8_t>(), d_err);
        FsstVerifyWinnersKernel<true><<<win_grid, 256u, 0, stream>>>(
            col.d_segs, d_seg_prefix, num_old_segs, col.d_idx, col.d_bytes, d_winner_old_eid,
            d_fsst_syms.As<uint64_t>(), d_fsst_slens.As<uint8_t>(), d_entry_coff.As<uint32_t>(),
            d_entry_clen.As<uint32_t>(), d_new_bytes.As<uint8_t>(), base_code, new_num_entries,
            static_cast<uint32_t>(total_fsst_bytes), d_err);
        if (col.d_local_weights != nullptr && total_old_entries > 0u) {
            const uint32_t wgrid = std::min<uint32_t>(
                4096u, std::max<uint32_t>(1u, (total_old_entries + 255u) / 256u));
            FsstAccumWeightsKernel<<<wgrid, 256u, 0, stream>>>(
                d_eid_to_new_code, col.d_local_weights, total_old_entries,
                static_cast<uint32_t>(null_w), static_cast<uint32_t>(empty_w),
                has_empty ? 1u : 0u, base_code, d_new_weights.As<uint32_t>());
        }
        const uint64_t num_packed_words = new_packed_bytes_u64 / 4ULL;
        if (num_packed_words > 0ULL) {
            const uint32_t pgrid = std::min<uint32_t>(
                4096u, std::max<uint32_t>(1u, static_cast<uint32_t>((num_packed_words + 255ULL) / 256ULL)));
            FsstRepackDictCodesKernel<<<pgrid, 256u, 0, stream>>>(
                col.d_segs, d_seg_prefix, num_old_segs, col.d_packed, d_eid_to_new_code,
                col.total_rows, new_bw, num_packed_words, d_new_packed.As<uint32_t>());
        }
    } else {
        FsstEncodeWinnersKernel<false><<<win_grid, 256u, 0, stream>>>(
            col.d_segs, d_seg_prefix, num_old_segs, col.d_idx, col.d_bytes, d_winner_old_eid,
            d_enc_tbl.As<FsstGpuEncoderTable>(), d_entry_coff.As<uint32_t>(),
            d_entry_clen.As<uint32_t>(), base_code, new_num_entries,
            static_cast<uint32_t>(total_fsst_bytes), d_new_bytes.As<uint8_t>(), d_err);
        FsstVerifyWinnersKernel<false><<<win_grid, 256u, 0, stream>>>(
            col.d_segs, d_seg_prefix, num_old_segs, col.d_idx, col.d_bytes, d_winner_old_eid,
            d_fsst_syms.As<uint64_t>(), d_fsst_slens.As<uint8_t>(), d_entry_coff.As<uint32_t>(),
            d_entry_clen.As<uint32_t>(), d_new_bytes.As<uint8_t>(), base_code, new_num_entries,
            static_cast<uint32_t>(total_fsst_bytes), d_err);
        const uint32_t row_grid = std::min<uint32_t>(
            4096u, std::max<uint32_t>(1u, static_cast<uint32_t>((col.total_rows + 255ULL) / 256ULL)));
        FsstScatterRowsKernel<<<row_grid, 256u, 0, stream>>>(
            col.d_segs, d_seg_prefix, num_old_segs, col.d_packed, d_eid_to_new_code,
            d_entry_coff.As<uint32_t>(), d_entry_clen.As<uint32_t>(), base_code, col.total_rows,
            d_fsst_coffs.As<uint32_t>(), d_fsst_clens.As<uint32_t>());
        if (valid_words > 0u) {
            const uint32_t vw_grid = std::min<uint32_t>(
                4096u, std::max<uint32_t>(1u, static_cast<uint32_t>((valid_words + 255u) / 256u)));
            FsstBuildValidBitsKernel<<<vw_grid, 256u, 0, stream>>>(
                col.d_segs, d_seg_prefix, num_old_segs, col.d_packed, d_eid_to_new_code,
                col.total_rows, static_cast<uint64_t>(valid_words), d_valid_bits.As<uint64_t>());
        }
    }

    VarcharNativeSegDesc new_seg{};
    new_seg.row_start = 0ULL;
    new_seg.row_count = static_cast<uint32_t>(col.total_rows);
    // Encoder-only segment kind write (SC-04): emit compacted DICT_FSST or FSST segment.
    new_seg.encoding = use_dict_fsst ? TENZZA_VNATIVE_SEG_DICT_FSST : TENZZA_VNATIVE_SEG_FSST;
    new_seg.bit_width = use_dict_fsst ? new_bw : 0u;
    new_seg.has_symtable = 1u;
    new_seg.seg_has_null = (null_w > 0ULL) ? 1u : 0u;
    new_seg.valid_kind = (null_w == col.total_rows)
                             ? static_cast<uint8_t>(TENZZA_VALID_ALL_NULL)
                             : ((!use_dict_fsst && null_w > 0ULL)
                                    ? static_cast<uint8_t>(TENZZA_VALID_BITMASK)
                                    : static_cast<uint8_t>(TENZZA_VALID_ALL_VALID));
    new_seg.num_entries = use_dict_fsst ? new_num_entries : 0u;
    new_seg.empty_code = (use_dict_fsst && has_empty) ? 1u : 0xFFFFFFFFu;
    new_seg.fsst_seg_id = 0u;
    new_seg.packed_off = 0ULL;
    new_seg.packed_bytes = use_dict_fsst ? static_cast<uint32_t>(new_packed_bytes_u64) : 0u;
    new_seg.idx_off = 0ULL;
    new_seg.idx_count = use_dict_fsst ? new_num_entries : 0u;
    new_seg.bytes_off = 0ULL;
    new_seg.bytes_len = static_cast<uint32_t>(total_fsst_bytes);
    new_seg.weights_off = 0ULL;
    new_seg.fsst_row_off = 0ULL;
    new_seg.valid_off = 0ULL;
    new_seg.valid_bytes = use_dict_fsst ? 0u : static_cast<uint32_t>(valid_bytes_exact);

    uint32_t h_err = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(d_new_segs.ptr, &new_seg, sizeof(VarcharNativeSegDesc),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(&h_err, d_err, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess || h_err != 0u) {
        (void)hipGetLastError();
        return false;
    }

    d_enc_tbl.sync_stream = nullptr;
    d_entry_clen.sync_stream = nullptr;
    d_entry_coff.sync_stream = nullptr;
    d_total_and_err.sync_stream = nullptr;

    (void)hipFree(col.d_segs);
    (void)hipFree(col.d_packed);
    (void)hipFree(col.d_idx);
    (void)hipFree(col.d_bytes);
    (void)hipFree(col.d_local_weights);
    if (col.d_fsst_coffs) (void)hipFree(col.d_fsst_coffs);
    if (col.d_fsst_clens) (void)hipFree(col.d_fsst_clens);
    if (col.d_fsst_syms) (void)hipFree(col.d_fsst_syms);
    if (col.d_fsst_slens) (void)hipFree(col.d_fsst_slens);
    if (col.d_fsst_utf8_lens) (void)hipFree(col.d_fsst_utf8_lens);
    if (col.d_fsst_has_nl) (void)hipFree(col.d_fsst_has_nl);
    if (col.d_valid_bits) (void)hipFree(col.d_valid_bits);

    col.d_segs = d_new_segs.Release<VarcharNativeSegDesc>();
    col.d_packed = use_dict_fsst ? d_new_packed.Release<uint8_t>() : nullptr;
    col.packed_bytes = use_dict_fsst ? static_cast<size_t>(new_packed_bytes_u64) : 0u;
    col.d_idx = use_dict_fsst ? d_entry_coff.Release<uint32_t>() : nullptr;
    col.idx_count = use_dict_fsst ? static_cast<size_t>(new_num_entries) : 0u;
    col.d_bytes = d_new_bytes.Release<uint8_t>();
    col.bytes_len = static_cast<size_t>(total_fsst_bytes);
    col.d_local_weights = use_dict_fsst ? d_new_weights.Release<uint32_t>() : nullptr;
    col.local_weights_bytes = use_dict_fsst ? b_weights : 0u;
    col.d_fsst_coffs = use_dict_fsst ? nullptr : d_fsst_coffs.Release<uint32_t>();
    col.d_fsst_clens = use_dict_fsst ? nullptr : d_fsst_clens.Release<uint32_t>();
    col.d_fsst_syms = d_fsst_syms.Release<uint64_t>();
    col.d_fsst_slens = d_fsst_slens.Release<uint8_t>();
    col.d_fsst_utf8_lens = d_fsst_utf8_lens.Release<uint8_t>();
    col.d_fsst_has_nl = d_fsst_has_nl.Release<uint64_t>();
    col.d_valid_bits = (!use_dict_fsst && valid_words > 0u) ? d_valid_bits.Release<uint64_t>() : nullptr;
    col.valid_bytes = use_dict_fsst ? 0u : b_valid;
    col.num_segs = 1u;
    col.num_fsst_segs = 1u;
    col.total_local_entries = use_dict_fsst ? static_cast<uint64_t>(new_num_entries) : 0ULL;
    col.total_fsst_rows = use_dict_fsst ? 0ULL : col.total_rows;
    col.h_segs.assign(1u, new_seg);
    col.empty_rows = empty_w;
    col.null_rows = null_w;
    col.has_null = (null_w > 0ULL);
    col.vram_bytes = fsst_vram_bytes;
    return true;
}

} // namespace vnative_fsst
} // namespace tenzza::storage::internal
