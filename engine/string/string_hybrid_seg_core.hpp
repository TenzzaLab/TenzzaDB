// SPDX-License-Identifier: Apache-2.0
// Per-segment hybrid LocalDict + SMEM-FSST + Uncompressed + All-Null GPU string dispatch.
// Shared by string_dict_ops.hpp (fused chains) and string_regexp_replace.hpp (regex ops).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero warp-size assumptions).
#pragma once

#include "runtime/gpu_device_profile.hpp"
#include "storage/block_fsst_sym_cache.hpp"
#include "string/string_extended_ops_common.hpp"
#include "string/string_regex_lit_prefilter.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

namespace tenzza::string::ext {

constexpr int64_t kHybridEntryUnsupI64 = -1LL;
constexpr int64_t kHybridEntryFsstLongI64 = -2LL;
constexpr uint8_t kHybridEntryUnsupBool = 2u;
constexpr uint8_t kHybridEntryFsstLongBool = 3u;
constexpr uint8_t kHybridErrUnsup = 1u;
constexpr uint8_t kHybridErrOvf = 2u;
constexpr uint8_t kHybridErrFsstLong = 4u;
constexpr uint32_t kFsstFastStackBytes = 512u;
constexpr uint32_t kRegexMultiReqLitMax = 64u;

struct RegexMultiReqLit {
    RegexReqLit lits[kRegexMultiReqLitMax]{};
    uint8_t count = 0u;
    uint8_t exact_literal_only = 0u;
    uint8_t _pad[2]{};
};

// Provably sound multi-literal alternation extractor over Thompson-NFA RegexProgramDev.
// Handles both single dominator literals (count == 1) and top-level alternations a|b|...|p
// (2 <= count <= 16) where EVERY branch has a mandatory ASCII literal of length >= 2.
template <typename ProgT>
inline bool ExtractRegexMultiReqLitFromProg(const ProgT &prog, RegexMultiReqLit &out) {
    out = RegexMultiReqLit{};
    auto branch_is_pure_lit = [&](uint8_t root_pc, uint8_t *buf_out, uint32_t &len_out) -> bool {
        if (prog.full_match != 0u || prog.anchored_start != 0u) return false;
        constexpr uint8_t kOpC = 0u, kOpSv = 8u, kOpJm = 7u;
        const uint32_t nn = prog.num_insts;
        uint32_t cur = root_pc;
        uint32_t len = 0u;
        uint64_t vis0 = 0ULL, vis1 = 0ULL;
        while (cur < nn) {
            const uint8_t op = prog.insts[cur].op;
            if (op == kOpSv || op == kOpJm) {
                uint64_t &vw = (cur < 64u) ? vis0 : vis1;
                const uint64_t vb = 1ULL << (cur & 63u);
                if ((vw & vb) != 0ULL) return false;
                vw |= vb;
                cur = prog.insts[cur].out1;
                continue;
            }
            if (cur == prog.accept_pc) {
                len_out = len;
                return len >= kRegexReqLitMinLen && len <= 15u;
            }
            if (op != kOpC || len >= 15u || prog.insts[cur].arg > 0xFFu) return false;
            const uint8_t ch = static_cast<uint8_t>(prog.insts[cur].arg);
            if (prog.case_insensitive != 0u && ch >= 0x80u) return false;
            uint64_t &vw = (cur < 64u) ? vis0 : vis1;
            const uint64_t vb = 1ULL << (cur & 63u);
            if ((vw & vb) != 0ULL) return false;
            vw |= vb;
            buf_out[len++] = (prog.case_insensitive != 0u) ? ReqLitAsciiLower(ch) : ch;
            cur = prog.insts[cur].out1;
        }
        return false;
    };
    if (ExtractRegexReqLitFromProg(prog, out.lits[0])) {
        out.count = 1u;
        uint8_t tmp[16]{};
        uint32_t tlen = 0u;
        if (prog.num_insts <= 128u && prog.start_pc < prog.num_insts &&
            branch_is_pure_lit(static_cast<uint8_t>(prog.start_pc), tmp, tlen) &&
            tlen == out.lits[0].len) {
            bool eq = true;
            for (uint32_t j = 0u; j < tlen; ++j) {
                if (tmp[j] != out.lits[0].bytes[j]) { eq = false; break; }
            }
            if (eq) out.exact_literal_only = 1u;
        }
        return true;
    }
    constexpr uint32_t kMaxStates = 128u;
    constexpr uint8_t kOpChar = 0u, kOpSplit = 6u, kOpJmp = 7u, kOpSave = 8u, kOpMatch = 9u;
    const uint32_t n = prog.num_insts;
    if (n == 0u || n > kMaxStates || prog.start_pc >= n || prog.accept_pc >= n) return false;

    auto skip_eps = [&](uint8_t pc) -> uint8_t {
        for (uint32_t steps = 0u; steps < n && pc < n; ++steps) {
            const uint8_t op = prog.insts[pc].op;
            if (op == kOpSave || op == kOpJmp) pc = prog.insts[pc].out1;
            else break;
        }
        return pc;
    };

    // Collect top-level alternation branch roots by unfolding leading OP_SPLITs.
    uint8_t roots[kRegexMultiReqLitMax]{};
    uint32_t nroots = 0u;
    uint8_t work[kRegexMultiReqLitMax * 2u]{};
    uint32_t wp = 0u;
    uint64_t split_vis0 = 0ULL, split_vis1 = 0ULL;
    work[wp++] = skip_eps(static_cast<uint8_t>(prog.start_pc));
    while (wp > 0u) {
        const uint8_t cur = skip_eps(work[--wp]);
        if (cur >= n) return false;
        if (prog.insts[cur].op == kOpSplit) {
            uint64_t &sw = (cur < 64u) ? split_vis0 : split_vis1;
            const uint64_t bit = 1ULL << (cur & 63u);
            if ((sw & bit) != 0ULL) return false; // cyclic split at root
            sw |= bit;
            if (wp + 2u > kRegexMultiReqLitMax * 2u || nroots + wp + 2u > kRegexMultiReqLitMax) {
                return false;
            }
            work[wp++] = prog.insts[cur].out2;
            work[wp++] = prog.insts[cur].out1;
        } else {
            if (nroots >= kRegexMultiReqLitMax) return false;
            roots[nroots++] = cur;
        }
    }
    if (nroots < 2u) return false;

    auto reaches_accept_from = [&](uint8_t start_node, uint32_t skip_pc) -> bool {
        uint64_t v0 = 0ULL, v1 = 0ULL;
        uint8_t st[kMaxStates];
        uint32_t sp = 0u;
        auto push = [&](uint8_t pc) {
            if (pc >= n || pc == skip_pc) return;
            uint64_t &w = (pc < 64u) ? v0 : v1;
            const uint64_t bit = 1ULL << (pc & 63u);
            if ((w & bit) == 0ULL) {
                w |= bit;
                st[sp++] = pc;
            }
        };
        push(start_node);
        while (sp > 0u) {
            const uint8_t pc = st[--sp];
            if (pc == prog.accept_pc) return true;
            const auto &ins = prog.insts[pc];
            if (ins.op == kOpSplit) {
                push(ins.out1);
                push(ins.out2);
            } else if (ins.op != kOpMatch) {
                push(ins.out1);
            }
        }
        return false;
    };

    for (uint32_t b = 0u; b < nroots; ++b) {
        if (!reaches_accept_from(roots[b], kMaxStates)) return false;
        uint8_t best[kRegexReqLitMaxLen]{};
        uint32_t best_len = 0u;
        constexpr uint32_t kMultiSymNfaMaxLen = 15u;
        for (uint32_t s = 0u; s < n; ++s) {
            if (prog.insts[s].op != kOpChar || reaches_accept_from(roots[b], s)) continue;
            uint8_t run[kRegexReqLitMaxLen]{};
            uint32_t rlen = 0u, cur = s;
            uint64_t seen0 = 0ULL, seen1 = 0ULL;
            while (rlen < kMultiSymNfaMaxLen && cur < n && prog.insts[cur].op == kOpChar) {
                uint64_t &sw = (cur < 64u) ? seen0 : seen1;
                const uint64_t sbit = 1ULL << (cur & 63u);
                if ((sw & sbit) != 0ULL) break;
                sw |= sbit;
                run[rlen++] = static_cast<uint8_t>(prog.insts[cur].arg);
                cur = skip_eps(prog.insts[cur].out1);
            }
            if (rlen >= kRegexReqLitMinLen && rlen >= best_len) {
                best_len = rlen;
                std::memcpy(best, run, rlen);
            }
        }
        FinalizeRegexReqLit(best, best_len, prog.case_insensitive != 0u, out.lits[b]);
        if (out.lits[b].len < kRegexReqLitMinLen) {
            out = RegexMultiReqLit{};
            return false;
        }
    }
    out.count = static_cast<uint8_t>(nroots);
    if (nroots <= kRegexMultiReqLitMax && prog.full_match == 0u && prog.anchored_start == 0u) {
        bool all_pure = true;
        for (uint32_t b = 0u; b < nroots; ++b) {
            uint8_t tmp[16]{};
            uint32_t tlen = 0u;
            if (!branch_is_pure_lit(roots[b], tmp, tlen) || tlen != out.lits[b].len) {
                all_pure = false;
                break;
            }
            for (uint32_t j = 0u; j < tlen; ++j) {
                if (tmp[j] != out.lits[b].bytes[j]) {
                    all_pure = false;
                    break;
                }
            }
            if (!all_pure) break;
        }
        if (all_pure) out.exact_literal_only = 1u;
    }
    return true;
}

inline size_t HybridMaxDictMaterializeBytes(int32_t device_id) {
    const auto prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const size_t cap_by_vram =
        (prof.total_vram_bytes > 0u) ? (prof.total_vram_bytes / 32u) : (128ULL << 20);
    const size_t hard_cap =
        (prof.total_vram_bytes >= (20ULL << 30))
            ? (768ULL << 20)
            : ((prof.total_vram_bytes >= (16ULL << 30)) ? (512ULL << 20) : (256ULL << 20));
    return std::min<size_t>(hard_cap, std::max<size_t>(16ULL << 20, cap_by_vram));
}

struct HybridSegSlice {
    uint32_t seg_idx = 0u;
    uint32_t local_start = 0u;
    uint32_t local_count = 0u;
    uint32_t entry_base = 0u;
    uint64_t out_row_base = 0ULL;
};

struct HybridSegPlanHost {
    bool active = false;
    std::vector<HybridSegSlice> h_ld;
    std::vector<HybridSegSlice> h_fsst;
    std::vector<HybridSegSlice> h_uncomp;
    std::vector<HybridSegSlice> h_null;
    std::vector<uint32_t> h_ld_entry_base;
    std::vector<uint8_t> h_stage_bytes;
    uint32_t ld_total_entries = 0u;
    uint32_t ld_max_rows = 0u;
    uint32_t fsst_max_rows = 0u;
    uint32_t uncomp_max_rows = 0u;
    uint32_t null_max_rows = 0u;
    ScopedDeviceBuf d_buf;
    const HybridSegSlice *d_ld = nullptr;
    const HybridSegSlice *d_fsst = nullptr;
    const HybridSegSlice *d_uncomp = nullptr;
    const HybridSegSlice *d_null = nullptr;
    const uint32_t *d_ld_entry_base = nullptr;
    const uint32_t *d_local_weights = nullptr;
    bool all_valid_no_nulls = false;
    bool ld_has_dict_fsst = false;

    explicit HybridSegPlanHost(int32_t dev_id = 0) : d_buf(dev_id) {}
};

inline dim3 HybridBucketGrid(uint32_t num_slices, uint32_t max_local_count) {
    if (num_slices == 0u || max_local_count == 0u) return dim3(0u, 0u, 1u);
    const uint32_t grid_y = std::min<uint32_t>(num_slices, 4096u);
    const uint32_t max_tiles = (max_local_count + kBlockThreads - 1u) / kBlockThreads;
    const uint32_t target_x = (grid_y >= 512u) ? 4u : ((grid_y >= 64u) ? 16u : 128u);
    const uint32_t grid_x = std::max<uint32_t>(1u, std::min<uint32_t>(max_tiles, target_x));
    return dim3(grid_x, grid_y, 1u);
}

inline bool BuildHybridSegPlanHost(const ExtStrInputDev &src,
                                   const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
                                   uint64_t eff_rows, bool strict_ld_ratio_2x,
                                   int32_t device_id, hipStream_t stream,
                                   HybridSegPlanHost &out,
                                   uint64_t max_ld_entries = (1ULL << 25)) {
    out = HybridSegPlanHost(device_id);
    if (eff_rows == 0ULL || !vnative || vnative->num_segs == 0u ||
        vnative->h_segs.size() != vnative->num_segs ||
        (src.kind != kInVNativeNoFsst && src.kind != kInVNativeFsst)) {
        return false;
    }

    const uint64_t r_start = src.row_offset;
    const uint64_t r_end = src.row_offset + eff_rows;
    uint32_t seg_lo = 0u;
    while (seg_lo < vnative->num_segs &&
           vnative->h_segs[seg_lo].row_start +
                   static_cast<uint64_t>(vnative->h_segs[seg_lo].row_count) <=
               r_start) {
        ++seg_lo;
    }

    uint64_t covered = 0ULL;
    uint64_t ld_entries_acc = 0ULL;
    for (uint32_t si = seg_lo; si < vnative->num_segs && vnative->h_segs[si].row_start < r_end;
         ++si) {
        const VarcharNativeSegDesc &seg = vnative->h_segs[si];
        const uint64_t s_lo = std::max<uint64_t>(r_start, seg.row_start);
        const uint64_t s_hi =
            std::min<uint64_t>(r_end, seg.row_start + static_cast<uint64_t>(seg.row_count));
        if (s_hi <= s_lo) continue;
        HybridSegSlice sl{};
        sl.seg_idx = si;
        sl.local_start = static_cast<uint32_t>(s_lo - seg.row_start);
        sl.local_count = static_cast<uint32_t>(s_hi - s_lo);
        sl.out_row_base = s_lo - r_start;
        covered += static_cast<uint64_t>(sl.local_count);

        if (seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            out.h_null.push_back(sl);
            if (sl.local_count > out.null_max_rows) out.null_max_rows = sl.local_count;
            continue;
        }
        if (tenzza::storage::IsDecodableDictSeg(seg, vnative->d_fsst_syms, vnative->d_fsst_slens)) {
            const uint64_t nent = static_cast<uint64_t>(seg.num_entries);
            const bool ratio_ok = strict_ld_ratio_2x
                                      ? (nent > 0ULL && nent * 2ULL <= sl.local_count)
                                      : (nent > 0ULL && nent < sl.local_count);
            if (ratio_ok && ld_entries_acc + nent <= max_ld_entries) {
                sl.entry_base = static_cast<uint32_t>(ld_entries_acc);
                out.h_ld_entry_base.push_back(sl.entry_base);
                ld_entries_acc += nent;
                out.h_ld.push_back(sl);
                if (sl.local_count > out.ld_max_rows) out.ld_max_rows = sl.local_count;
                if (tenzza::storage::IsDictFsstSeg(seg)) out.ld_has_dict_fsst = true;
                continue;
            }
            if (tenzza::storage::IsDictFsstSeg(seg)) {
                out.h_fsst.push_back(sl);
                if (sl.local_count > out.fsst_max_rows) out.fsst_max_rows = sl.local_count;
                continue;
            }
            out.h_uncomp.push_back(sl);
            if (sl.local_count > out.uncomp_max_rows) out.uncomp_max_rows = sl.local_count;
            continue;
        }
        if (tenzza::storage::IsFsstEncodedSeg(seg)) {
            out.h_fsst.push_back(sl);
            if (sl.local_count > out.fsst_max_rows) out.fsst_max_rows = sl.local_count;
            continue;
        }
        out.h_uncomp.push_back(sl);
        if (sl.local_count > out.uncomp_max_rows) out.uncomp_max_rows = sl.local_count;
    }

    if (covered != eff_rows) return false;
    out.ld_total_entries = static_cast<uint32_t>(ld_entries_acc);
    if (!out.h_ld.empty()) out.h_ld_entry_base.push_back(out.ld_total_entries);
    out.d_local_weights = vnative->d_local_weights;

    auto align16 = [](size_t x) -> size_t { return (x + 15u) & ~15u; };
    const size_t off_ld = 0u;
    const size_t sz_ld = out.h_ld.size() * sizeof(HybridSegSlice);
    const size_t off_fsst = align16(off_ld + sz_ld);
    const size_t sz_fsst = out.h_fsst.size() * sizeof(HybridSegSlice);
    const size_t off_uncomp = align16(off_fsst + sz_fsst);
    const size_t sz_uncomp = out.h_uncomp.size() * sizeof(HybridSegSlice);
    const size_t off_null = align16(off_uncomp + sz_uncomp);
    const size_t sz_null = out.h_null.size() * sizeof(HybridSegSlice);
    const size_t off_ebase = align16(off_null + sz_null);
    const size_t sz_ebase = out.h_ld_entry_base.size() * sizeof(uint32_t);
    const size_t total_stage = align16(off_ebase + sz_ebase);

    if (total_stage > 0u) {
        out.h_stage_bytes.assign(total_stage, 0u);
        if (sz_ld > 0u) std::memcpy(out.h_stage_bytes.data() + off_ld, out.h_ld.data(), sz_ld);
        if (sz_fsst > 0u) {
            std::memcpy(out.h_stage_bytes.data() + off_fsst, out.h_fsst.data(), sz_fsst);
        }
        if (sz_uncomp > 0u) {
            std::memcpy(out.h_stage_bytes.data() + off_uncomp, out.h_uncomp.data(), sz_uncomp);
        }
        if (sz_null > 0u) {
            std::memcpy(out.h_stage_bytes.data() + off_null, out.h_null.data(), sz_null);
        }
        if (sz_ebase > 0u) {
            std::memcpy(out.h_stage_bytes.data() + off_ebase, out.h_ld_entry_base.data(),
                        sz_ebase);
        }
        if (!out.d_buf.Alloc(total_stage)) return false;
        if (HipFail(hipMemcpyAsync(out.d_buf.ptr, out.h_stage_bytes.data(), total_stage,
                                   hipMemcpyHostToDevice, stream))) {
            return false;
        }
        const auto *base = static_cast<const uint8_t *>(out.d_buf.ptr);
        if (sz_ld > 0u) out.d_ld = reinterpret_cast<const HybridSegSlice *>(base + off_ld);
        if (sz_fsst > 0u) out.d_fsst = reinterpret_cast<const HybridSegSlice *>(base + off_fsst);
        if (sz_uncomp > 0u) {
            out.d_uncomp = reinterpret_cast<const HybridSegSlice *>(base + off_uncomp);
        }
        if (sz_null > 0u) out.d_null = reinterpret_cast<const HybridSegSlice *>(base + off_null);
        if (sz_ebase > 0u) {
            out.d_ld_entry_base = reinterpret_cast<const uint32_t *>(base + off_ebase);
        }
    }
    bool all_valid = (!vnative->has_null && vnative->null_rows == 0ULL && out.h_null.empty());
    if (all_valid) {
        auto check_all_valid = [&](const std::vector<HybridSegSlice> &slices) {
            for (const auto &sl : slices) {
                const auto &sg = vnative->h_segs[sl.seg_idx];
                if (sg.valid_kind != TENZZA_VALID_ALL_VALID || sg.seg_has_null != 0u) {
                    all_valid = false;
                    return;
                }
            }
        };
        check_all_valid(out.h_ld);
        if (all_valid) check_all_valid(out.h_fsst);
        if (all_valid) check_all_valid(out.h_uncomp);
    }
    out.all_valid_no_nulls = all_valid;
    out.active = true;
    return true;
}

// Race-free validity bitmask writer for arbitrary (possibly unaligned) segment slices.
// Caller MUST pre-zero dst_valid on stream before launching hybrid bucket kernels.
__device__ __forceinline__ void HybridCopyBytesFastDev(uint8_t *dst, const uint8_t *src,
                                                       uint32_t len) {
    uint32_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0ULL;
        __builtin_memcpy(&w, src + i, 8u);
        __builtin_memcpy(dst + i, &w, 8u);
        i += 8u;
    }
    if (i + 4u <= len) {
        uint32_t w = 0u;
        __builtin_memcpy(&w, src + i, 4u);
        __builtin_memcpy(dst + i, &w, 4u);
        i += 4u;
    }
    while (i < len) {
        dst[i] = src[i];
        ++i;
    }
}

__device__ __forceinline__ void PackSliceValidBits(uint8_t s_valid[kBlockThreads], uint8_t vf,
                                                   uint64_t out_base, uint32_t local_off,
                                                   uint32_t local_count, uint64_t *dst_valid) {
    if (dst_valid == nullptr) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = (local_off + tid < local_count) ? vf : 0u;
    __syncthreads();
    if (true) {
        if ((out_base & 63ULL) == 0ULL) {
            if (tid < 4u) {
                const uint32_t base_t = tid * 64u;
                if (local_off + base_t < local_count) {
                    const uint32_t n = (local_count - (local_off + base_t) < 64u)
                                           ? (local_count - (local_off + base_t))
                                           : 64u;
                    uint64_t mask = 0ULL;
                    for (uint32_t b = 0u; b < n; ++b) {
                        if (s_valid[base_t + b] != 0u) mask |= (1ULL << b);
                    }
                    const uint64_t w = (out_base + local_off + base_t) >> 6u;
                    if (n == 64u) {
                        dst_valid[w] = mask;
                    } else if (mask != 0ULL) {
                        atomicOr(reinterpret_cast<unsigned long long *>(&dst_valid[w]),
                                 static_cast<unsigned long long>(mask));
                    }
                }
            }
        } else {
            const uint32_t n_act = (local_off < local_count)
                                       ? ((local_count - local_off < kBlockThreads)
                                              ? (local_count - local_off)
                                              : kBlockThreads)
                                       : 0u;
            if (n_act > 0u && tid < 5u) {
                const uint64_t seg_lo = out_base + static_cast<uint64_t>(local_off);
                const uint64_t seg_hi = seg_lo + static_cast<uint64_t>(n_act);
                const uint64_t w = (seg_lo >> 6u) + static_cast<uint64_t>(tid);
                const uint64_t w_lo = w << 6u;
                if (w_lo < seg_hi) {
                    const uint64_t lo = (seg_lo > w_lo) ? seg_lo : w_lo;
                    const uint64_t hi = (seg_hi < w_lo + 64ULL) ? seg_hi : (w_lo + 64ULL);
                    uint64_t mask = 0ULL;
                    for (uint64_t r = lo; r < hi; ++r) {
                        if (s_valid[static_cast<uint32_t>(r - seg_lo)] != 0u) {
                            mask |= (1ULL << static_cast<uint32_t>(r - w_lo));
                        }
                    }
                    if (lo == w_lo && hi == w_lo + 64ULL) {
                        dst_valid[w] = mask;
                    } else if (mask != 0ULL) {
                        atomicOr(reinterpret_cast<unsigned long long *>(&dst_valid[w]),
                                 static_cast<unsigned long long>(mask));
                    }
                }
            }
        }
    }
    __syncthreads();
}

// Single-pass bounded FSST decompressor operating on __shared__ or global symbol table.
__device__ __forceinline__ bool FsstDecompressBoundedDev(const uint8_t *cptr, uint32_t clen,
                                                         const uint64_t *sym,
                                                         const uint8_t *slen, uint8_t *dst,
                                                         uint32_t cap, uint32_t &out_len) {
    return tenzza::storage::FsstDecompressBounded(cptr, clen, sym, slen, dst, cap, out_len);
}

__device__ __forceinline__ uint8_t HybridFsstReqLitByteMaskDev(uint8_t ch, const RegexReqLit &req) {
    uint8_t m = 0u;
    if (req.icase != 0u) {
        if (ch == 0xC5u || ch == 0xE2u) return 0xFu;
        ch = ReqLitAsciiLower(ch);
    }
    if (ch == req.bytes[0]) m |= 1u;
    if (req.len >= 2u && ch == req.bytes[req.len - 1u]) m |= 2u;
    if (req.len >= 3u && ch == req.bytes[req.len >> 1u]) m |= 4u;
    if (req.len >= 4u && ch == req.bytes[(req.len >> 2u) > 0u ? (req.len >> 2u) : 1u]) m |= 8u;
    return m;
}

__device__ __forceinline__ uint16_t HybridFsstMultiByteMaskDev(uint8_t ch,
                                                               const RegexMultiReqLit &mreq) {
    if (mreq.count > 4u) return 0u;
    uint16_t mask = 0u;
    for (uint32_t b = 0u; b < static_cast<uint32_t>(mreq.count); ++b) {
        mask |= static_cast<uint16_t>(HybridFsstReqLitByteMaskDev(ch, mreq.lits[b])) << (b * 4u);
    }
    return mask;
}

__device__ __forceinline__ uint16_t HybridFsstComputeMultiSymMaskDev(uint64_t sym_w, uint8_t sym_l,
                                                                     const RegexMultiReqLit &mreq) {
    if (mreq.count > 4u) return 0u;
    uint16_t m = 0u;
    const uint32_t L = static_cast<uint32_t>(sym_l);
    for (uint32_t k = 0u; k < L; ++k) {
        m |= HybridFsstMultiByteMaskDev(static_cast<uint8_t>((sym_w >> (k * 8u)) & 0xFFu), mreq);
    }
    return m;
}

__device__ __forceinline__ bool HybridFsstMayContainMultiReqLitDev(const uint8_t *cptr,
                                                                   uint32_t clen,
                                                                   const uint16_t *s_sym_mask,
                                                                   const RegexMultiReqLit &mreq) {
    if (mreq.count == 0u || mreq.count > 4u) return true;
    uint16_t seen = 0u;
    uint32_t i = 0u;
    while (i < clen) {
        const uint8_t c = cptr[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                seen |= HybridFsstMultiByteMaskDev(cptr[i + 1u], mreq);
            }
            i += 2u;
        } else {
            seen |= s_sym_mask[c];
            i += 1u;
        }
    }
    for (uint32_t b = 0u; b < static_cast<uint32_t>(mreq.count); ++b) {
        const uint32_t bl = mreq.lits[b].len;
        const uint16_t need = (bl >= 4u) ? 0xFu : ((bl >= 3u) ? 0x7u : 0x3u);
        if (((seen >> (b * 4u)) & need) == need) return true;
    }
    return false;
}

constexpr uint32_t kHybridFsstSymNfaWave = 4u;
constexpr uint16_t kHybridSymNfaHitBit = 0x8000u;
constexpr uint16_t kHybridSymNfaUtf8FoldBit = 0x8000u;
constexpr uint16_t kHybridSymNfaStateMask = 0x7FFFu;

struct HybridFsstSymNfaOne {
    uint16_t and_m;
    uint16_t gen_m; // bit 15 = saw Unicode case-fold guard byte (0xC5/0xE2 when icase && ci_has_ks)
    uint16_t hit_m; // bit 15 = definite literal match inside this symbol
};

__host__ __device__ __forceinline__ bool CanUseHybridFsstSymNfa(const RegexMultiReqLit &mreq) {
    if (mreq.count < 1u || mreq.count > kRegexMultiReqLitMax) return false;
    for (uint32_t b = 0u; b < static_cast<uint32_t>(mreq.count); ++b) {
        if (mreq.lits[b].len < 1u || mreq.lits[b].len > 15u) return false;
    }
    return true;
}

__device__ __forceinline__ HybridFsstSymNfaOne BuildOneHybridFsstSymNfaDev(
    uint64_t sym_w, uint8_t sym_l, const RegexReqLit &req) {
    const uint32_t plen = static_cast<uint32_t>(req.len);
    const uint16_t accept = static_cast<uint16_t>(1u << (plen - 1u));
    const uint16_t pmask = static_cast<uint16_t>((1u << plen) - 1u);
    uint16_t and_m = pmask;
    uint16_t gen_m = 0u;
    uint16_t hit_m = 0u;
    bool maybe_utf8_fold = false;
    for (uint32_t t = 0u; t < static_cast<uint32_t>(sym_l); ++t) {
        uint8_t b = static_cast<uint8_t>((sym_w >> (t * 8u)) & 0xFFu);
        if (req.icase != 0u) {
            if (req.ci_has_ks != 0u && (b == 0xC5u || b == 0xE2u)) {
                maybe_utf8_fold = true;
            }
            b = ReqLitAsciiLower(b);
        }
        uint16_t cm = 0u;
        for (uint32_t j = 0u; j < plen; ++j) {
            if (b == req.bytes[j]) cm |= static_cast<uint16_t>(1u << j);
        }
        const uint16_t new_and = static_cast<uint16_t>((and_m << 1u) & cm & pmask);
        const uint16_t new_gen = static_cast<uint16_t>(((gen_m << 1u) | 1u) & cm & pmask);
        if ((new_gen & accept) != 0u) hit_m |= kHybridSymNfaHitBit;
        if ((new_and & accept) != 0u && (t + 1u) < plen) {
            hit_m |= static_cast<uint16_t>(1u << (plen - 1u - (t + 1u)));
        }
        and_m = new_and;
        gen_m = new_gen;
    }
    if (maybe_utf8_fold) gen_m |= kHybridSymNfaUtf8FoldBit;
    return HybridFsstSymNfaOne{and_m, gen_m, hit_m};
}

// Evaluates kBatch (1..4) patterns simultaneously with compile-time unrolled registers.
// Returns: 0 = definite NO_MATCH, 1 = definite EXACT_MATCH, 2 = saw Unicode fold byte (verify NFA).
template <uint32_t kBatch>
__device__ __forceinline__ uint8_t HybridFsstSymNfaMatchWaveBatchDev(
    const uint8_t *cptr, uint32_t clen,
    const HybridFsstSymNfaOne s_nfa[kHybridFsstSymNfaWave][256u],
    const uint8_t *s_slen, const RegexMultiReqLit &mreq, uint32_t w_beg) {
    uint32_t plens[kBatch];
    uint16_t accs[kBatch];
    uint16_t st[kBatch];
    #pragma unroll
    for (uint32_t k = 0u; k < kBatch; ++k) {
        plens[k] = static_cast<uint32_t>(mreq.lits[w_beg + k].len);
        accs[k] = static_cast<uint16_t>(1u << (plens[k] - 1u));
        st[k] = 0u;
    }
    bool saw_utf8_fold = false;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cptr[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uint8_t raw_b = cptr[i + 1u];
                #pragma unroll
                for (uint32_t k = 0u; k < kBatch; ++k) {
                    const RegexReqLit &req = mreq.lits[w_beg + k];
                    uint8_t b = raw_b;
                    if (req.icase != 0u) {
                        if (req.ci_has_ks != 0u && (b == 0xC5u || b == 0xE2u)) {
                            saw_utf8_fold = true;
                        }
                        b = ReqLitAsciiLower(b);
                    }
                    uint16_t cm = 0u;
                    const uint32_t plen = plens[k];
                    for (uint32_t j = 0u; j < plen; ++j) {
                        if (b == req.bytes[j]) cm |= static_cast<uint16_t>(1u << j);
                    }
                    st[k] = static_cast<uint16_t>(((st[k] << 1u) | 1u) & cm);
                    if ((st[k] & accs[k]) != 0u) return 1u;
                }
            }
            i += 2u;
        } else {
            const uint32_t sl = static_cast<uint32_t>(s_slen[c]);
            #pragma unroll
            for (uint32_t k = 0u; k < kBatch; ++k) {
                const HybridFsstSymNfaOne tr = s_nfa[k][c];
                if ((tr.hit_m & kHybridSymNfaHitBit) != 0u || (st[k] & tr.hit_m) != 0u) return 1u;
                if ((tr.gen_m & kHybridSymNfaUtf8FoldBit) != 0u) saw_utf8_fold = true;
                st[k] = static_cast<uint16_t>(
                    ((static_cast<uint32_t>(st[k]) << sl) & tr.and_m) |
                    (tr.gen_m & kHybridSymNfaStateMask));
            }
            i += 1u;
        }
    }
    return saw_utf8_fold ? 2u : 0u;
}

__device__ __forceinline__ uint8_t HybridFsstSymNfaMatchWaveDev(
    const uint8_t *cptr, uint32_t clen,
    const HybridFsstSymNfaOne s_nfa[kHybridFsstSymNfaWave][256u],
    const uint8_t *s_slen, const RegexMultiReqLit &mreq, uint32_t w_beg, uint32_t w_cnt) {
    if (w_cnt == 1u) return HybridFsstSymNfaMatchWaveBatchDev<1u>(cptr, clen, s_nfa, s_slen, mreq, w_beg);
    if (w_cnt == 2u) return HybridFsstSymNfaMatchWaveBatchDev<2u>(cptr, clen, s_nfa, s_slen, mreq, w_beg);
    if (w_cnt == 3u) return HybridFsstSymNfaMatchWaveBatchDev<3u>(cptr, clen, s_nfa, s_slen, mreq, w_beg);
    return HybridFsstSymNfaMatchWaveBatchDev<4u>(cptr, clen, s_nfa, s_slen, mreq, w_beg);
}

// Exact literal matcher for uncompressed / boundary tiles when exact_literal_only == 1.
// Returns 0 = NO_MATCH, 1 = EXACT_MATCH, 2 = saw Unicode fold byte (verify NFA).
__device__ __forceinline__ uint8_t MatchAnyExactLitDev(const uint8_t *p, uint32_t len,
                                                       const RegexMultiReqLit &mreq) {
    bool saw_utf8_fold = false;
    for (uint32_t b = 0u; b < static_cast<uint32_t>(mreq.count); ++b) {
        const RegexReqLit &req = mreq.lits[b];
        const uint32_t rlen = static_cast<uint32_t>(req.len);
        if (req.icase != 0u && req.ci_has_ks != 0u) {
            for (uint32_t i = 0u; i < len; ++i) {
                if (p[i] == 0xC5u || p[i] == 0xE2u) { saw_utf8_fold = true; break; }
            }
        }
        if (len < rlen) continue;
        const uint8_t f = req.bytes[0], l = req.bytes[rlen - 1u];
        const uint32_t last_off = rlen - 1u, limit = len - rlen;
        if (req.icase == 0u) {
            for (uint32_t i = 0u; i <= limit; ++i) {
                if (p[i] == f && p[i + last_off] == l) {
                    uint32_t k = 1u;
                    while (k < last_off && p[i + k] == req.bytes[k]) ++k;
                    if (k == last_off) return 1u;
                }
            }
        } else {
            for (uint32_t i = 0u; i <= limit; ++i) {
                if (ReqLitAsciiLower(p[i]) == f && ReqLitAsciiLower(p[i + last_off]) == l) {
                    uint32_t k = 1u;
                    while (k < last_off && ReqLitAsciiLower(p[i + k]) == req.bytes[k]) ++k;
                    if (k == last_off) return 1u;
                }
            }
        }
    }
    return saw_utf8_fold ? 2u : 0u;
}

__host__ __device__ __forceinline__ bool ContainsAnyReqLitDev(const uint8_t *p, uint32_t len,
                                                              const RegexMultiReqLit &mreq) {
    if (mreq.count == 0u) return true;
    for (uint32_t b = 0u; b < static_cast<uint32_t>(mreq.count); ++b) {
        if (ContainsReqLitDev(p, len, mreq.lits[b])) return true;
    }
    return false;
}

__device__ __forceinline__ bool ReadHybridLdEntryWithSegExDev(
    const ExtStrInputDev &src, const VarcharNativeSegDesc &seg, const uint32_t *d_local_weights,
    uint32_t code, const uint8_t *&ptr_out, uint32_t &len_out, bool &is_fsst_out,
    uint32_t &fsst_seg_id_out) {
    ptr_out = nullptr;
    len_out = 0u;
    is_fsst_out = false;
    fsst_seg_id_out = 0xFFFFFFFFu;
    const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
        seg, nullptr, src.d_offsets, src.d_bytes, d_local_weights);
    if (sv.IsNullCode(code) || sv.IsUnreferenced(code)) return false;
    const auto sp = sv.ReadEntryRaw(code);
    if (sp.is_null) return false;
    ptr_out = sp.ptr;
    len_out = sp.len;
    if (sp.is_fsst != 0u) {
        is_fsst_out = true;
        fsst_seg_id_out = sv.fsst_seg_id;
    }
    return true;
}

__device__ __forceinline__ bool ReadHybridLdEntryExDev(
    const ExtStrInputDev &src, const HybridSegSlice *d_ld, const uint32_t *d_ld_entry_base,
    const uint32_t *d_local_weights, uint32_t num_ld, uint32_t eid, const uint8_t *&ptr_out,
    uint32_t &len_out, bool &is_fsst_out, uint32_t &fsst_seg_id_out) {
    uint32_t lo = 0u;
    uint32_t hi = num_ld;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_ld_entry_base[mid] <= eid) lo = mid;
        else hi = mid;
    }
    const uint32_t code = eid - d_ld_entry_base[lo];
    const VarcharNativeSegDesc seg = src.d_segs[d_ld[lo].seg_idx];
    return ReadHybridLdEntryWithSegExDev(src, seg, d_local_weights, code, ptr_out, len_out,
                                         is_fsst_out, fsst_seg_id_out);
}

__device__ __forceinline__ bool ReadHybridLdEntryWithSegDev(const ExtStrInputDev &src,
                                                            const VarcharNativeSegDesc &seg,
                                                            const uint32_t *d_local_weights,
                                                            uint32_t code,
                                                            const uint8_t *&ptr_out,
                                                            uint32_t &len_out) {
    bool is_fsst = false;
    uint32_t fsid = 0xFFFFFFFFu;
    return ReadHybridLdEntryWithSegExDev(src, seg, d_local_weights, code, ptr_out, len_out,
                                         is_fsst, fsid);
}

__device__ __forceinline__ bool ReadHybridLdEntryDev(const ExtStrInputDev &src,
                                                     const HybridSegSlice *d_ld,
                                                     const uint32_t *d_ld_entry_base,
                                                     const uint32_t *d_local_weights,
                                                     uint32_t num_ld, uint32_t eid,
                                                     const uint8_t *&ptr_out, uint32_t &len_out) {
    uint32_t lo = 0u;
    uint32_t hi = num_ld;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_ld_entry_base[mid] <= eid) lo = mid;
        else hi = mid;
    }
    const uint32_t code = eid - d_ld_entry_base[lo];
    const VarcharNativeSegDesc seg = src.d_segs[d_ld[lo].seg_idx];
    return ReadHybridLdEntryWithSegDev(src, seg, d_local_weights, code, ptr_out, len_out);
}

#ifndef TENZZA_HYBRID_SEG_SYMNFA_ONLY
template <typename T>
__global__ void HybridFillNullSlicesKernel(const HybridSegSlice *__restrict__ d_null,
                                           uint32_t num_null, T *__restrict__ dst) {
    __shared__ HybridSegSlice s_sl;
    const uint32_t tid = threadIdx.x;
    for (uint32_t si = blockIdx.y; si < num_null; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) s_sl = d_null[si];
        __syncthreads();
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < s_sl.local_count; off += stride) {
            const uint32_t rel = off + tid;
            if (rel < s_sl.local_count) {
                dst[s_sl.out_row_base + static_cast<uint64_t>(rel)] = static_cast<T>(0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Hybrid Per-Segment I64 Kernels (LocalDict O(|dict|) + SMEM FSST + Uncomp)
// ---------------------------------------------------------------------------

template <typename EvalOp, bool HasDictFsst = false>
__global__ void HybridLdEvalI64Kernel(ExtStrInputDev src,
                                      const HybridSegSlice *__restrict__ d_ld,
                                      const uint32_t *__restrict__ d_ld_entry_base,
                                      const uint32_t *__restrict__ d_local_weights,
                                      uint32_t num_ld, uint32_t total_entries,
                                      typename EvalOp::HostArgs args,
                                      int64_t *__restrict__ d_entry_res) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint32_t s_ebase;
    __shared__ uint32_t s_same_seg;
    __shared__ std::conditional_t<HasDictFsst, tenzza::storage::BlockFsstSymCache, uint32_t> s_fsst;
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    if constexpr (!HasDictFsst) {
        (void)s_fsst;
        (void)loaded_fsst_seg;
    }
    for (uint32_t base = blockIdx.x * kBlockThreads; base < total_entries;
         base += gridDim.x * kBlockThreads) {
        __syncthreads();
        if (tid == 0u) {
            uint32_t lo = 0u;
            uint32_t hi = num_ld;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (d_ld_entry_base[mid] <= base) lo = mid;
                else hi = mid;
            }
            const uint32_t end_e =
                (total_entries - base < kBlockThreads) ? total_entries : (base + kBlockThreads);
            if (end_e <= d_ld_entry_base[lo + 1u]) {
                s_same_seg = 1u;
                s_ebase = d_ld_entry_base[lo];
                s_seg = src.d_segs[d_ld[lo].seg_idx];
            } else {
                s_same_seg = 0u;
            }
        }
        __syncthreads();
        if constexpr (HasDictFsst) {
            if (s_same_seg != 0u &&
                tenzza::storage::HasDictFsstSymtable(s_seg, src.d_fsst_syms, src.d_fsst_slens)) {
                s_fsst.Load(src.d_fsst_syms, src.d_fsst_slens, s_seg.fsst_seg_id, loaded_fsst_seg);
            }
        }
        const uint32_t eid = base + tid;
        if (eid < total_entries) {
            const uint8_t *ptr = nullptr;
            uint32_t len = 0u;
            bool is_fsst = false;
            uint32_t fsid = 0xFFFFFFFFu;
            const bool ok =
                (s_same_seg != 0u)
                    ? ReadHybridLdEntryWithSegExDev(src, s_seg, d_local_weights, eid - s_ebase, ptr,
                                                    len, is_fsst, fsid)
                    : ReadHybridLdEntryExDev(src, d_ld, d_ld_entry_base, d_local_weights, num_ld,
                                             eid, ptr, len, is_fsst, fsid);
            if (ok) {
                bool u = false;
                bool flong = false;
                int64_t v = 0LL;
                if constexpr (HasDictFsst) {
                    if (is_fsst) {
                        const uint64_t *sym =
                            (s_same_seg != 0u && loaded_fsst_seg == fsid)
                                ? s_fsst.sym
                                : (src.d_fsst_syms + static_cast<uint64_t>(fsid) * 256ULL);
                        const uint8_t *slen =
                            (s_same_seg != 0u && loaded_fsst_seg == fsid)
                                ? s_fsst.slen
                                : (src.d_fsst_slens + static_cast<uint64_t>(fsid) * 256ULL);
                        uint8_t dec[kFsstFastStackBytes];
                        uint32_t dl = 0u;
                        if (FsstDecompressBoundedDev(ptr, len, sym, slen, dec, kFsstFastStackBytes,
                                                     dl)) {
                            v = EvalOp::EvalI64(s_op, dec, dl, u);
                        } else {
                            flong = true;
                        }
                    } else {
                        v = EvalOp::EvalI64(s_op, ptr, len, u);
                    }
                } else {
                    v = EvalOp::EvalI64(s_op, ptr, len, u);
                }
                d_entry_res[eid] = flong ? kHybridEntryFsstLongI64 : (u ? kHybridEntryUnsupI64 : v);
            } else {
                d_entry_res[eid] = 0LL;
            }
        }
    }
}

__global__ void HybridLdBroadcastI64Kernel(ExtStrInputDev src,
                                           const HybridSegSlice *__restrict__ d_ld,
                                           uint32_t num_ld,
                                           const int64_t *__restrict__ d_entry_res,
                                           int64_t *__restrict__ dst_i64,
                                           uint64_t *__restrict__ dst_valid,
                                           uint32_t *__restrict__ d_flags) {
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    for (uint32_t si = blockIdx.y; si < num_ld; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_ld[si];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint32_t ebase = s_sl.entry_base;
        const uint64_t out_base = s_sl.out_row_base;
        const uint64_t *vwords = (s_seg.valid_kind == TENZZA_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint8_t *seg_packed = src.d_packed ? (src.d_packed + s_seg.packed_off) : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (rel < local_count) {
                const uint32_t lr = local_start + rel;
                const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                if (tenzza::tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
                    const uint32_t code =
                        tenzza::tl::UnpackBitpackedU32(seg_packed, lr, s_seg.bit_width);
                    if (code != 0u && code < s_seg.num_entries) {
                        vf = 1u;
                        const int64_t v = d_entry_res[ebase + code];
                        if (v == kHybridEntryFsstLongI64) {
                            l_unsup |= kHybridErrFsstLong;
                            dst_i64[out_row] = 0LL;
                        } else if (v < 0LL) {
                            l_unsup |= kHybridErrUnsup;
                            dst_i64[out_row] = 0LL;
                        } else {
                            dst_i64[out_row] = v;
                        }
                    } else {
                        dst_i64[out_row] = 0LL;
                        l_null = 1u;
                    }
                } else {
                    dst_i64[out_row] = 0LL;
                    l_null = 1u;
                }
            }
            PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
        }
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], l_unsup);
}

template <typename EvalOp>
__global__ void HybridUncompI64Kernel(ExtStrInputDev src,
                                      const HybridSegSlice *__restrict__ d_uncomp,
                                      uint32_t num_uncomp, typename EvalOp::HostArgs args,
                                      int64_t *__restrict__ dst_i64,
                                      uint64_t *__restrict__ dst_valid,
                                      uint32_t *__restrict__ d_flags) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    for (uint32_t si = blockIdx.y; si < num_uncomp; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_uncomp[si];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint64_t out_base = s_sl.out_row_base;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (rel < local_count) {
                const uint64_t abs_row =
                    s_seg.row_start + static_cast<uint64_t>(local_start + rel);
                const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                ExtStrRowRawOrFsst sp{};
                if (ReadVNativeRowWithSegDev(src, s_seg, abs_row, sp)) {
                    vf = 1u;
                    bool u = false;
                    dst_i64[out_row] = EvalOp::EvalI64(s_op, sp.ptr, sp.len, u);
                    if (u) l_unsup = 1u;
                } else {
                    dst_i64[out_row] = 0LL;
                    l_null = 1u;
                }
            }
            PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
        }
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], 1u);
}

// ---------------------------------------------------------------------------
// Hybrid Per-Segment BOOL Kernels (LocalDict O(|dict|) + SMEM FSST + Uncomp)
// ---------------------------------------------------------------------------

struct HybridSwarByteTile {
    uint32_t slice_idx = 0u;
    uint32_t start = 0u;
    uint32_t count = 0u;
    uint32_t _pad = 0u;
};

constexpr uint32_t kHybridSwarByteTileSize = 131072u;

__device__ __forceinline__ void HybridSwarMarkLdHitDev(
    const VarcharNativeSegDesc &seg, const uint32_t *idx_buf, const uint32_t *d_local_weights,
    uint32_t entry_base, uint32_t gpos, uint32_t span_len, uint8_t *d_entry_cand) {
    const uint32_t rev = seg.bytes_len - gpos;
    uint32_t lo = 1u;
    uint32_t hi = seg.num_entries;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (idx_buf[mid] < rev) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < seg.num_entries && lo != seg.empty_code) {
        const uint32_t end_off = idx_buf[lo];
        const uint32_t prev_off = idx_buf[lo - 1u];
        if (end_off <= seg.bytes_len && end_off >= rev && rev >= prev_off &&
            (rev - prev_off) >= span_len) {
            if (d_local_weights == nullptr || d_local_weights[seg.weights_off + lo] != 0u) {
                const uint32_t slot = entry_base + lo;
                if (d_entry_cand[slot] == 0u) d_entry_cand[slot] = 1u;
            }
        }
    }
}

__device__ __forceinline__ void HybridSwarMarkUncompHitDev(
    const VarcharNativeSegDesc &seg, const HybridSegSlice &sl, const uint32_t *idx_buf,
    uint32_t gpos, uint32_t span_len, uint8_t *dst_bool) {
    if (seg.row_count == 0u) return;
    if (tenzza::storage::IsUncompInblockSeg(seg)) {
        const uint32_t rev = seg.bytes_len - gpos;
        uint32_t lo = 0u;
        uint32_t hi = seg.row_count;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (idx_buf[mid] < rev) lo = mid + 1u;
            else hi = mid;
        }
        if (lo < seg.row_count) {
            const uint32_t end_off = idx_buf[lo];
            const uint32_t prev_off = (lo > 0u) ? idx_buf[lo - 1u] : 0u;
            if (end_off <= seg.bytes_len && end_off >= rev && rev >= prev_off &&
                (rev - prev_off) >= span_len && lo >= sl.local_start &&
                lo - sl.local_start < sl.local_count) {
                const uint64_t out_row = sl.out_row_base + static_cast<uint64_t>(lo - sl.local_start);
                if (dst_bool[out_row] == 0u) dst_bool[out_row] = 1u;
            }
        }
        return;
    }
    // Fallback flat segment (forward offsets idx_buf[row]..idx_buf[row + 1])
    uint32_t lo = 1u;
    uint32_t hi = seg.row_count + 1u;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (idx_buf[mid] <= gpos) lo = mid + 1u;
        else hi = mid;
    }
    if (lo > 0u && lo <= seg.row_count) {
        const uint32_t row = lo - 1u;
        const uint32_t b0 = idx_buf[row];
        const uint32_t b1 = idx_buf[row + 1u];
        if (b1 <= seg.bytes_len && b0 <= gpos && gpos + span_len <= b1 && row >= sl.local_start &&
            row - sl.local_start < sl.local_count) {
            const uint64_t out_row = sl.out_row_base + static_cast<uint64_t>(row - sl.local_start);
            if (dst_bool[out_row] == 0u) dst_bool[out_row] = 1u;
        }
    }
}

template <bool CaseInsensitive, typename MarkFn>
__device__ __forceinline__ void HybridSwarScanVec16Dev(
    uint4 vec, uint32_t next_x, bool has_next, int64_t vec_seg_byte, uint32_t tile_start,
    uint32_t tile_end, uint32_t max_lit_start, const uint8_t *seg_bytes, const uint8_t *s_pat,
    uint32_t m, uint64_t splat0, uint64_t splat1, uint64_t splat2, uint64_t splat3,
    uint32_t alpha_mask, MarkFn mark_fn) {
    const uint64_t wa = (static_cast<uint64_t>(vec.y) << 32u) | static_cast<uint64_t>(vec.x);
    const uint64_t wb = (static_cast<uint64_t>(vec.w) << 32u) | static_cast<uint64_t>(vec.z);

    if constexpr (CaseInsensitive) {
        uint64_t ua = ReqLitSwarEqZeroMask(wa ^ 0xC5C5C5C5C5C5C5C5ULL) |
                      ReqLitSwarEqZeroMask(wa ^ 0xE2E2E2E2E2E2E2E2ULL);
        while (ua != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(ua)) - 1);
            ua &= (ua - 1ULL);
            const int64_t rp = vec_seg_byte + static_cast<int64_t>(bit >> 3u);
            if (rp >= static_cast<int64_t>(tile_start) && rp < static_cast<int64_t>(tile_end)) {
                mark_fn(static_cast<uint32_t>(rp), 1u);
            }
        }
        uint64_t ub = ReqLitSwarEqZeroMask(wb ^ 0xC5C5C5C5C5C5C5C5ULL) |
                      ReqLitSwarEqZeroMask(wb ^ 0xE2E2E2E2E2E2E2E2ULL);
        while (ub != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(ub)) - 1);
            ub &= (ub - 1ULL);
            const int64_t rp = vec_seg_byte + 8LL + static_cast<int64_t>(bit >> 3u);
            if (rp >= static_cast<int64_t>(tile_start) && rp < static_cast<int64_t>(tile_end)) {
                mark_fn(static_cast<uint32_t>(rp), 1u);
            }
        }
    }

    uint64_t ha = ReqLitSwarByteEq64<CaseInsensitive>(wa, splat0, alpha_mask, 0u);
    uint64_t hb = ReqLitSwarByteEq64<CaseInsensitive>(wb, splat0, alpha_mask, 0u);
    const uint64_t wa1 = (wa >> 8u) | (wb << 56u);
    ha &= ReqLitSwarByteEq64<CaseInsensitive>(wa1, splat1, alpha_mask, 1u);
    const uint64_t wb1 =
        has_next ? ((wb >> 8u) | (static_cast<uint64_t>(next_x) << 56u)) : (wb >> 8u);
    uint64_t mb1 = ReqLitSwarByteEq64<CaseInsensitive>(wb1, splat1, alpha_mask, 1u);
    if (!has_next) mb1 |= 0x8000000000000000ULL;
    hb &= mb1;

    if (ha != 0ULL) {
        if (m >= 3u) {
            ha &= ReqLitSwarByteEq64<CaseInsensitive>((wa >> 16u) | (wb << 48u), splat2,
                                                      alpha_mask, 2u);
        }
        if (ha != 0ULL && m >= 4u) {
            ha &= ReqLitSwarByteEq64<CaseInsensitive>((wa >> 24u) | (wb << 40u), splat3,
                                                      alpha_mask, 3u);
        }
        while (ha != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(ha)) - 1);
            ha &= (ha - 1ULL);
            const int64_t rp = vec_seg_byte + static_cast<int64_t>(bit >> 3u);
            if (rp >= static_cast<int64_t>(tile_start) && rp < static_cast<int64_t>(max_lit_start)) {
                const uint32_t gpos = static_cast<uint32_t>(rp);
                if (ReqLitBytesMatchAtDev<CaseInsensitive>(seg_bytes, gpos, s_pat, m)) {
                    mark_fn(gpos, m);
                }
            }
        }
    }
    if (hb != 0ULL) {
        if (m >= 3u) {
            const uint64_t wb2 =
                has_next ? ((wb >> 16u) | (static_cast<uint64_t>(next_x) << 48u)) : (wb >> 16u);
            uint64_t mb2 = ReqLitSwarByteEq64<CaseInsensitive>(wb2, splat2, alpha_mask, 2u);
            if (!has_next) mb2 |= 0x8080000000000000ULL;
            hb &= mb2;
        }
        if (hb != 0ULL && m >= 4u) {
            const uint64_t wb3 =
                has_next ? ((wb >> 24u) | (static_cast<uint64_t>(next_x) << 40u)) : (wb >> 24u);
            uint64_t mb3 = ReqLitSwarByteEq64<CaseInsensitive>(wb3, splat3, alpha_mask, 3u);
            if (!has_next) mb3 |= 0x8080800000000000ULL;
            hb &= mb3;
        }
        while (hb != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(hb)) - 1);
            hb &= (hb - 1ULL);
            const int64_t rp = vec_seg_byte + 8LL + static_cast<int64_t>(bit >> 3u);
            if (rp >= static_cast<int64_t>(tile_start) && rp < static_cast<int64_t>(max_lit_start)) {
                const uint32_t gpos = static_cast<uint32_t>(rp);
                if (ReqLitBytesMatchAtDev<CaseInsensitive>(seg_bytes, gpos, s_pat, m)) {
                    mark_fn(gpos, m);
                }
            }
        }
    }
}

// High-bandwidth portable coalesced uint4 + 4-byte 64-bit SWAR mandatory-literal pre-filter
// across LocalDict dictionary bytes (IsLd=true) or Uncomp/Flat segment bytes (IsLd=false).
// Zero warp shuffles or warp-size assumptions (wave32/wave64 ROCm & CUDA portable).
template <bool IsLd, bool CaseInsensitive>
__global__ void HybridSwarPrefilterKernel(ExtStrInputDev src,
                                          const HybridSegSlice *__restrict__ d_slices,
                                          const HybridSwarByteTile *__restrict__ d_tiles,
                                          uint32_t num_tiles,
                                          const uint32_t *__restrict__ d_local_weights,
                                          RegexReqLit req, uint8_t *__restrict__ d_cand_out) {
    __shared__ uint8_t s_pat[kRegexReqLitMaxLen];
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    const uint32_t tid = threadIdx.x;
    const uint32_t m = static_cast<uint32_t>(req.len);
    if (tid < m && tid < kRegexReqLitMaxLen) s_pat[tid] = req.bytes[tid];
    __syncthreads();
    if (m < kRegexReqLitMinLen || m > kRegexReqLitMaxLen || !src.d_bytes || !src.d_offsets) return;

    const uint8_t b0 = s_pat[0];
    const uint8_t b1 = s_pat[1];
    const uint8_t b2 = (m >= 3u) ? s_pat[2] : 0u;
    const uint8_t b3 = (m >= 4u) ? s_pat[3] : 0u;
    const uint64_t splat0 = static_cast<uint64_t>(b0) * 0x0101010101010101ULL;
    const uint64_t splat1 = static_cast<uint64_t>(b1) * 0x0101010101010101ULL;
    const uint64_t splat2 = static_cast<uint64_t>(b2) * 0x0101010101010101ULL;
    const uint64_t splat3 = static_cast<uint64_t>(b3) * 0x0101010101010101ULL;
    uint32_t alpha_mask = 0u;
    if constexpr (CaseInsensitive) {
        if (b0 >= 'a' && b0 <= 'z') alpha_mask |= 1u;
        if (b1 >= 'a' && b1 <= 'z') alpha_mask |= 2u;
        if (m >= 3u && b2 >= 'a' && b2 <= 'z') alpha_mask |= 4u;
        if (m >= 4u && b3 >= 'a' && b3 <= 'z') alpha_mask |= 8u;
    }
    const uint8_t *__restrict__ g_bytes = src.d_bytes;
    const bool base_aligned16 = ((reinterpret_cast<uintptr_t>(g_bytes) & 15u) == 0u);

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const HybridSwarByteTile tile = d_tiles[t];
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_slices[tile.slice_idx];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        if (tile.count == 0u || s_seg.bytes_len == 0u) continue;
        if (!CaseInsensitive && s_seg.bytes_len < m) continue;
        const uint32_t max_lit_start =
            (s_seg.bytes_len >= m) ? (s_seg.bytes_len - m + 1u) : 0u;
        const uint32_t scan_limit = CaseInsensitive ? s_seg.bytes_len : max_lit_start;
        if (tile.start >= scan_limit) continue;
        const uint32_t tile_end =
            (tile.count < scan_limit - tile.start) ? (tile.start + tile.count) : scan_limit;
        const uint32_t eff_lit_end = (tile_end < max_lit_start) ? tile_end : max_lit_start;

        const uint8_t *__restrict__ seg_bytes = g_bytes + s_seg.bytes_off;
        const uint32_t *__restrict__ idx_buf = src.d_offsets + s_seg.idx_off;
        auto mark_hit = [&](uint32_t gpos, uint32_t span_len) {
            if constexpr (IsLd) {
                HybridSwarMarkLdHitDev(s_seg, idx_buf, d_local_weights, s_sl.entry_base, gpos,
                                       span_len, d_cand_out);
            } else {
                HybridSwarMarkUncompHitDev(s_seg, s_sl, idx_buf, gpos, span_len, d_cand_out);
            }
        };
        auto scan_scalar_range = [&](uint64_t r_lo, uint64_t r_hi) {
            for (uint64_t abs_p = r_lo + tid; abs_p < r_hi; abs_p += kBlockThreads) {
                const uint32_t gpos = static_cast<uint32_t>(abs_p - s_seg.bytes_off);
                const uint8_t raw = seg_bytes[gpos];
                if constexpr (CaseInsensitive) {
                    if (raw == 0xC5u || raw == 0xE2u) {
                        mark_hit(gpos, 1u);
                        continue;
                    }
                }
                if (gpos < eff_lit_end) {
                    const uint8_t ch0 = CaseInsensitive ? ReqLitAsciiLower(raw) : raw;
                    if (ch0 == b0 && ReqLitBytesMatchAtDev<CaseInsensitive>(seg_bytes, gpos, s_pat, m)) {
                        mark_hit(gpos, m);
                    }
                }
            }
        };

        const uint64_t abs_start = s_seg.bytes_off + static_cast<uint64_t>(tile.start);
        const uint64_t abs_end = s_seg.bytes_off + static_cast<uint64_t>(tile_end);
        const uint64_t abs_seg_end = s_seg.bytes_off + static_cast<uint64_t>(s_seg.bytes_len);
        if (base_aligned16) {
            const uint64_t vec_start = (abs_start + 15ULL) & ~15ULL;
            const uint64_t vec_safe_end = abs_seg_end & ~15ULL;
            const uint64_t vec_stop =
                (abs_end <= vec_safe_end) ? ((abs_end + 15ULL) & ~15ULL) : vec_safe_end;
            if (vec_stop > vec_start) {
                if (vec_start > abs_start) {
                    scan_scalar_range(abs_start, (vec_start < abs_end) ? vec_start : abs_end);
                }
                const uint32_t n_vecs = static_cast<uint32_t>((vec_stop - vec_start) >> 4u);
                const uint4 *__restrict__ src_v =
                    reinterpret_cast<const uint4 *>(g_bytes + vec_start);
                const int64_t vec_seg_base =
                    static_cast<int64_t>(vec_start) - static_cast<int64_t>(s_seg.bytes_off);
                for (uint32_t vi = tid; vi < n_vecs; vi += kBlockThreads) {
                    const uint4 v0 = src_v[vi];
                    const bool has_next = (vi + 1u < n_vecs);
                    const uint32_t next_x = has_next ? src_v[vi + 1u].x : 0u;
                    HybridSwarScanVec16Dev<CaseInsensitive>(
                        v0, next_x, has_next, vec_seg_base + (static_cast<int64_t>(vi) << 4u),
                        tile.start, tile_end, eff_lit_end, seg_bytes, s_pat, m, splat0, splat1,
                        splat2, splat3, alpha_mask, mark_hit);
                }
                if (vec_stop < abs_end) scan_scalar_range(vec_stop, abs_end);
                continue;
            }
        }
        scan_scalar_range(abs_start, abs_end);
    }
}

// Vectorized 16-byte uint4 candidate compaction: skips all-zero 16B words and all-zero 4 KiB
// chunks with zero global atomics, emitting compact matching entry IDs via portable SMEM scan.
__global__ void HybridCompactCandEidsKernel(const uint8_t *__restrict__ d_flags_in,
                                            uint32_t total_entries,
                                            uint32_t *__restrict__ d_cand_eids,
                                            uint32_t *__restrict__ d_cand_cnt) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_any, s_gbase;
    const uint32_t tid = threadIdx.x;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_flags_in) & 15u) == 0u);
    constexpr uint64_t kChunkBytes = static_cast<uint64_t>(kBlockThreads) * 16ULL;
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * kChunkBytes;
    for (uint64_t base64 = static_cast<uint64_t>(blockIdx.x) * kChunkBytes;
         base64 < static_cast<uint64_t>(total_entries); base64 += step) {
        const uint64_t eid0_64 = base64 + static_cast<uint64_t>(tid) * 16ULL;
        uint32_t ws[4]{0u, 0u, 0u, 0u};
        uint32_t cnt = 0u;
        if (eid0_64 < static_cast<uint64_t>(total_entries)) {
            const uint32_t eid0 = static_cast<uint32_t>(eid0_64);
            const uint32_t rem = total_entries - eid0;
            if (aligned16 && rem >= 16u) {
                const uint4 v = reinterpret_cast<const uint4 *>(d_flags_in)[eid0 >> 4u];
                ws[0] = v.x; ws[1] = v.y; ws[2] = v.z; ws[3] = v.w;
            } else {
                const uint32_t n = (rem < 16u) ? rem : 16u;
                for (uint32_t j = 0u; j < n; ++j) {
                    if (d_flags_in[eid0 + j] != 0u) ws[j >> 2u] |= (1u << ((j & 3u) * 8u));
                }
            }
            if ((ws[0] | ws[1] | ws[2] | ws[3]) != 0u) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t w = ws[k];
                    if (w != 0u) {
                        cnt += ((w & 0x000000FFu) != 0u ? 1u : 0u) +
                               ((w & 0x0000FF00u) != 0u ? 1u : 0u) +
                               ((w & 0x00FF0000u) != 0u ? 1u : 0u) +
                               ((w & 0xFF000000u) != 0u ? 1u : 0u);
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0u) s_any = 0u;
        __syncthreads();
        if (cnt != 0u) atomicOr(&s_any, 1u);
        __syncthreads();
        if (s_any == 0u) continue;

        s_scan[tid] = cnt;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        if (tid == kBlockThreads - 1u) {
            const uint32_t total = s_scan[tid];
            s_gbase = (total != 0u) ? atomicAdd(d_cand_cnt, total) : 0u;
        }
        __syncthreads();
        if (cnt != 0u) {
            uint32_t out_pos = s_gbase + s_scan[tid] - cnt;
            const uint32_t eid0 = static_cast<uint32_t>(eid0_64);
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t w = ws[k];
                if (w != 0u) {
                    const uint32_t eb = eid0 + k * 4u;
                    if ((w & 0x000000FFu) != 0u) d_cand_eids[out_pos++] = eb;
                    if ((w & 0x0000FF00u) != 0u) d_cand_eids[out_pos++] = eb + 1u;
                    if ((w & 0x00FF0000u) != 0u) d_cand_eids[out_pos++] = eb + 2u;
                    if ((w & 0xFF000000u) != 0u) d_cand_eids[out_pos++] = eb + 3u;
                }
            }
        }
    }
}

template <typename EvalOp>
__global__ void HybridLdEvalBoolCompactKernel(
    ExtStrInputDev src, const HybridSegSlice *__restrict__ d_ld,
    const uint32_t *__restrict__ d_ld_entry_base, const uint32_t *__restrict__ d_local_weights,
    uint32_t num_ld, const uint32_t *__restrict__ d_cand_eids, uint32_t cand_cnt,
    typename EvalOp::HostArgs args, uint8_t *__restrict__ d_entry_res) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint32_t s_ebase, s_eend;
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    for (uint32_t base = blockIdx.x * kBlockThreads; base < cand_cnt;
         base += gridDim.x * kBlockThreads) {
        __syncthreads();
        if (tid == 0u) {
            const uint32_t e0 = d_cand_eids[base];
            uint32_t lo = 0u, hi = num_ld;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (d_ld_entry_base[mid] <= e0) lo = mid;
                else hi = mid;
            }
            s_ebase = d_ld_entry_base[lo];
            s_eend = d_ld_entry_base[lo + 1u];
            s_seg = src.d_segs[d_ld[lo].seg_idx];
        }
        __syncthreads();
        const uint32_t idx = base + tid;
        if (idx < cand_cnt) {
            const uint32_t ceid = d_cand_eids[idx];
            const uint8_t *ptr = nullptr;
            uint32_t len = 0u;
            const bool ok =
                (ceid >= s_ebase && ceid < s_eend)
                    ? ReadHybridLdEntryWithSegDev(src, s_seg, d_local_weights, ceid - s_ebase,
                                                  ptr, len)
                    : ReadHybridLdEntryDev(src, d_ld, d_ld_entry_base, d_local_weights, num_ld,
                                           ceid, ptr, len);
            if (ok) {
                bool u = false;
                const bool hit = EvalOp::EvalBool(s_op, ptr, len, u);
                d_entry_res[ceid] = u ? kHybridEntryUnsupBool : (hit ? 1u : 0u);
            } else {
                d_entry_res[ceid] = 0u;
            }
        }
    }
}

template <typename EvalOp>
__global__ void HybridUncompBoolCandidatesKernel(ExtStrInputDev src,
                                                 const HybridSegSlice *__restrict__ d_uncomp,
                                                 uint32_t num_uncomp,
                                                 typename EvalOp::HostArgs args,
                                                 RegexReqLit req_lit,
                                                 uint8_t *__restrict__ dst_bool,
                                                 uint64_t *__restrict__ dst_valid,
                                                 uint32_t *__restrict__ d_flags) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint32_t s_cands[kBlockThreads * 2u];
    __shared__ uint32_t s_n;
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    for (uint32_t si = blockIdx.y; si < num_uncomp; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_uncomp[si];
            s_seg = src.d_segs[s_sl.seg_idx];
            s_n = 0u;
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint64_t out_base = s_sl.out_row_base;
        const bool is_ld_ovf = tenzza::storage::IsLocalDictSeg(s_seg);
        const uint64_t *vwords = (s_seg.valid_kind == TENZZA_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        auto flush_cands = [&](uint32_t cur_n, uint32_t take) {
            if (tid < take) {
                const uint32_t crel = s_cands[tid];
                const uint64_t abs_row =
                    s_seg.row_start + static_cast<uint64_t>(local_start + crel);
                const uint64_t out_row = out_base + static_cast<uint64_t>(crel);
                ExtStrRowRawOrFsst sp{};
                if (ReadVNativeRowWithSegDev(src, s_seg, abs_row, sp)) {
                    bool u = false;
                    const bool hit = EvalOp::EvalBool(s_op, sp.ptr, sp.len, u);
                    if (u) l_unsup = 1u;
                    dst_bool[out_row] = hit ? 1u : 0u;
                } else {
                    dst_bool[out_row] = 0u;
                }
            }
            __syncthreads();
            const uint32_t rem = cur_n - take;
            if (rem > 0u) {
                if (tid < rem) s_cands[tid] = s_cands[take + tid];
                __syncthreads();
            }
            if (tid == 0u) s_n = rem;
            __syncthreads();
        };
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (is_ld_ovf) {
                if (rel < local_count) {
                    const uint64_t abs_row =
                        s_seg.row_start + static_cast<uint64_t>(local_start + rel);
                    const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                    ExtStrRowRawOrFsst sp{};
                    if (ReadVNativeRowWithSegDev(src, s_seg, abs_row, sp)) {
                        vf = 1u;
                        bool u = false;
                        const bool hit = ContainsReqLitDev(sp.ptr, sp.len, req_lit) &&
                                         EvalOp::EvalBool(s_op, sp.ptr, sp.len, u);
                        if (u) l_unsup = 1u;
                        dst_bool[out_row] = hit ? 1u : 0u;
                    } else {
                        dst_bool[out_row] = 0u;
                        l_null = 1u;
                    }
                }
                PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
            } else {
                if (rel < local_count) {
                    const uint32_t lr = local_start + rel;
                    const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                    if (tenzza::tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
                        vf = 1u;
                        if (dst_bool[out_row] != 0u) {
                            const uint32_t pos = atomicAdd(&s_n, 1u);
                            s_cands[pos] = rel;
                        }
                    } else {
                        dst_bool[out_row] = 0u;
                        l_null = 1u;
                    }
                }
                __syncthreads();
                const uint32_t cur_n = s_n;
                __syncthreads();
                if (cur_n >= kBlockThreads) flush_cands(cur_n, kBlockThreads);
                PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
            }
        }
        if (!is_ld_ovf) {
            const uint32_t tail_n = s_n;
            __syncthreads();
            if (tail_n > 0u) flush_cands(tail_n, tail_n);
        }
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], 1u);
}

template <typename EvalOp, bool HasDictFsst = false>
__global__ void HybridLdEvalBoolKernel(ExtStrInputDev src,
                                       const HybridSegSlice *__restrict__ d_ld,
                                       const uint32_t *__restrict__ d_ld_entry_base,
                                       const uint32_t *__restrict__ d_local_weights,
                                       uint32_t num_ld, uint32_t total_entries,
                                       typename EvalOp::HostArgs args, RegexMultiReqLit mreq_lit,
                                       uint8_t *__restrict__ d_entry_res) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint32_t s_ebase;
    __shared__ uint32_t s_same_seg;
    __shared__ std::conditional_t<HasDictFsst, tenzza::storage::BlockFsstSymCache, uint32_t> s_fsst;
    __shared__ uint16_t s_sym_mask[HasDictFsst ? 256u : 1u];
    __shared__ HybridFsstSymNfaOne s_fsst_nfa[HasDictFsst ? kHybridFsstSymNfaWave : 1u]
                                             [HasDictFsst ? 256u : 1u];
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    const bool use_sym_nfa = HasDictFsst && CanUseHybridFsstSymNfa(mreq_lit);
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    uint32_t loaded_nfa_wave = 0xFFFFFFFFu;
    if constexpr (!HasDictFsst) {
        (void)s_fsst;
        (void)s_sym_mask;
        (void)s_fsst_nfa;
        (void)loaded_fsst_seg;
        (void)loaded_nfa_wave;
        (void)use_sym_nfa;
    }
    for (uint32_t base = blockIdx.x * kBlockThreads; base < total_entries;
         base += gridDim.x * kBlockThreads) {
        __syncthreads();
        if (tid == 0u) {
            uint32_t lo = 0u;
            uint32_t hi = num_ld;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (d_ld_entry_base[mid] <= base) lo = mid;
                else hi = mid;
            }
            const uint32_t end_e =
                (total_entries - base < kBlockThreads) ? total_entries : (base + kBlockThreads);
            if (end_e <= d_ld_entry_base[lo + 1u]) {
                s_same_seg = 1u;
                s_ebase = d_ld_entry_base[lo];
                s_seg = src.d_segs[d_ld[lo].seg_idx];
            } else {
                s_same_seg = 0u;
            }
        }
        __syncthreads();
        if constexpr (HasDictFsst) {
            if (s_same_seg != 0u &&
                tenzza::storage::HasDictFsstSymtable(s_seg, src.d_fsst_syms, src.d_fsst_slens)) {
                const bool seg_changed = (s_seg.fsst_seg_id != loaded_fsst_seg);
                const uint32_t w0_cnt =
                    (static_cast<uint32_t>(mreq_lit.count) < kHybridFsstSymNfaWave)
                        ? static_cast<uint32_t>(mreq_lit.count)
                        : kHybridFsstSymNfaWave;
                s_fsst.LoadWith(src.d_fsst_syms, src.d_fsst_slens, s_seg.fsst_seg_id,
                                loaded_fsst_seg, [&](uint32_t i, uint64_t sw, uint8_t sl) {
                                    if (use_sym_nfa) {
                                        for (uint32_t b = 0u; b < w0_cnt; ++b) {
                                            s_fsst_nfa[b][i] =
                                                BuildOneHybridFsstSymNfaDev(sw, sl, mreq_lit.lits[b]);
                                        }
                                    } else {
                                        s_sym_mask[i] =
                                            (mreq_lit.count != 0u)
                                                ? HybridFsstComputeMultiSymMaskDev(sw, sl, mreq_lit)
                                                : 0u;
                                    }
                                });
                if (seg_changed && use_sym_nfa) loaded_nfa_wave = 0u;
            }
        }
        const uint32_t eid = base + tid;
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        bool is_fsst = false;
        uint32_t fsid = 0xFFFFFFFFu;
        bool ok = false;
        if (eid < total_entries) {
            ok = (s_same_seg != 0u)
                     ? ReadHybridLdEntryWithSegExDev(src, s_seg, d_local_weights, eid - s_ebase,
                                                     ptr, len, is_fsst, fsid)
                     : ReadHybridLdEntryExDev(src, d_ld, d_ld_entry_base, d_local_weights, num_ld,
                                              eid, ptr, len, is_fsst, fsid);
        }
        uint8_t nfa_res = 0u;
        if constexpr (HasDictFsst) {
            if (use_sym_nfa && s_same_seg != 0u && s_seg.has_symtable != 0u &&
                loaded_fsst_seg == s_seg.fsst_seg_id &&
                loaded_fsst_seg != tenzza::storage::BlockFsstSymCache::kUnloadedSeg) {
                const uint32_t total_lits = static_cast<uint32_t>(mreq_lit.count);
                if (total_lits <= kHybridFsstSymNfaWave) {
                    if (ok && is_fsst && loaded_fsst_seg == fsid) {
                        nfa_res = HybridFsstSymNfaMatchWaveDev(ptr, len, s_fsst_nfa, s_fsst.slen,
                                                               mreq_lit, 0u, total_lits);
                    }
                } else {
                    for (uint32_t w = 0u; w < total_lits; w += kHybridFsstSymNfaWave) {
                        const uint32_t w_cnt = (total_lits - w < kHybridFsstSymNfaWave)
                                                   ? (total_lits - w)
                                                   : kHybridFsstSymNfaWave;
                        if (loaded_nfa_wave != w) {
                            __syncthreads();
                            const uint64_t sw = s_fsst.sym[tid];
                            const uint8_t sl = s_fsst.slen[tid];
                            for (uint32_t b = 0u; b < w_cnt; ++b) {
                                s_fsst_nfa[b][tid] =
                                    BuildOneHybridFsstSymNfaDev(sw, sl, mreq_lit.lits[w + b]);
                            }
                            __syncthreads();
                            loaded_nfa_wave = w;
                        }
                        if (ok && is_fsst && loaded_fsst_seg == fsid && nfa_res != 1u) {
                            const uint8_t wr = HybridFsstSymNfaMatchWaveDev(
                                ptr, len, s_fsst_nfa, s_fsst.slen, mreq_lit, w, w_cnt);
                            if (wr == 1u) nfa_res = 1u;
                            else if (wr == 2u) nfa_res = 2u;
                        }
                    }
                }
            }
        }
        if (eid < total_entries) {
            if (ok) {
                bool u = false;
                bool flong = false;
                bool hit = false;
                if constexpr (HasDictFsst) {
                    if (is_fsst) {
                        const bool use_smem_tbl = (s_same_seg != 0u && loaded_fsst_seg == fsid);
                        if (use_smem_tbl && use_sym_nfa) {
                            if (nfa_res == 1u && mreq_lit.exact_literal_only != 0u) {
                                hit = true;
                            } else if (nfa_res != 0u) {
                                uint8_t dec[kFsstFastStackBytes];
                                uint32_t dl = 0u;
                                if (FsstDecompressBoundedDev(ptr, len, s_fsst.sym, s_fsst.slen,
                                                             dec, kFsstFastStackBytes, dl)) {
                                    hit = EvalOp::EvalBool(s_op, dec, dl, u);
                                } else {
                                    flong = true;
                                }
                            }
                        } else {
                            bool pass_pre = true;
                            if (use_smem_tbl && mreq_lit.count != 0u) {
                                pass_pre =
                                    HybridFsstMayContainMultiReqLitDev(ptr, len, s_sym_mask, mreq_lit);
                            }
                            if (pass_pre) {
                                const uint64_t *sym =
                                    use_smem_tbl
                                        ? s_fsst.sym
                                        : (src.d_fsst_syms + static_cast<uint64_t>(fsid) * 256ULL);
                                const uint8_t *slen =
                                    use_smem_tbl
                                        ? s_fsst.slen
                                        : (src.d_fsst_slens + static_cast<uint64_t>(fsid) * 256ULL);
                                uint8_t dec[kFsstFastStackBytes];
                                uint32_t dl = 0u;
                                if (FsstDecompressBoundedDev(ptr, len, sym, slen, dec,
                                                             kFsstFastStackBytes, dl)) {
                                    if (mreq_lit.exact_literal_only != 0u) {
                                        const uint8_t er = MatchAnyExactLitDev(dec, dl, mreq_lit);
                                        hit = (er == 1u)
                                                  ? true
                                                  : ((er == 2u) ? EvalOp::EvalBool(s_op, dec, dl, u)
                                                                : false);
                                    } else {
                                        hit = ContainsAnyReqLitDev(dec, dl, mreq_lit) &&
                                              EvalOp::EvalBool(s_op, dec, dl, u);
                                    }
                                } else {
                                    flong = true;
                                }
                            }
                        }
                    } else if (mreq_lit.exact_literal_only != 0u) {
                        const uint8_t er = MatchAnyExactLitDev(ptr, len, mreq_lit);
                        hit = (er == 1u)
                                  ? true
                                  : ((er == 2u) ? EvalOp::EvalBool(s_op, ptr, len, u) : false);
                    } else {
                        hit = ContainsAnyReqLitDev(ptr, len, mreq_lit) &&
                              EvalOp::EvalBool(s_op, ptr, len, u);
                    }
                } else if (mreq_lit.exact_literal_only != 0u) {
                    const uint8_t er = MatchAnyExactLitDev(ptr, len, mreq_lit);
                    hit = (er == 1u)
                              ? true
                              : ((er == 2u) ? EvalOp::EvalBool(s_op, ptr, len, u) : false);
                } else {
                    hit = ContainsAnyReqLitDev(ptr, len, mreq_lit) &&
                          EvalOp::EvalBool(s_op, ptr, len, u);
                }
                d_entry_res[eid] = flong ? kHybridEntryFsstLongBool
                                         : (u ? kHybridEntryUnsupBool : (hit ? 1u : 0u));
            } else {
                d_entry_res[eid] = 0u;
            }
        }
    }
}

__global__ void HybridLdBroadcastBoolKernel(ExtStrInputDev src,
                                            const HybridSegSlice *__restrict__ d_ld,
                                            uint32_t num_ld,
                                            const uint8_t *__restrict__ d_entry_res,
                                            uint8_t *__restrict__ dst_bool,
                                            uint64_t *__restrict__ dst_valid,
                                            uint32_t *__restrict__ d_flags) {
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    for (uint32_t si = blockIdx.y; si < num_ld; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_ld[si];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint32_t ebase = s_sl.entry_base;
        const uint64_t out_base = s_sl.out_row_base;
        const uint64_t *vwords = (s_seg.valid_kind == TENZZA_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint8_t *seg_packed = src.d_packed ? (src.d_packed + s_seg.packed_off) : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (rel < local_count) {
                const uint32_t lr = local_start + rel;
                const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                if (tenzza::tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
                    const uint32_t code =
                        tenzza::tl::UnpackBitpackedU32(seg_packed, lr, s_seg.bit_width);
                    if (code != 0u && code < s_seg.num_entries) {
                        vf = 1u;
                        const uint8_t v = d_entry_res[ebase + code];
                        if (v == kHybridEntryFsstLongBool) {
                            l_unsup |= kHybridErrFsstLong;
                            dst_bool[out_row] = 0u;
                        } else if (v > 1u) {
                            l_unsup |= kHybridErrUnsup;
                            dst_bool[out_row] = 0u;
                        } else {
                            dst_bool[out_row] = v;
                        }
                    } else {
                        dst_bool[out_row] = 0u;
                        l_null = 1u;
                    }
                } else {
                    dst_bool[out_row] = 0u;
                    l_null = 1u;
                }
            }
            PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
        }
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], l_unsup);
}

template <typename EvalOp>
__global__ void HybridUncompBoolKernel(ExtStrInputDev src,
                                       const HybridSegSlice *__restrict__ d_uncomp,
                                       uint32_t num_uncomp, typename EvalOp::HostArgs args,
                                       RegexReqLit req_lit,
                                       uint8_t *__restrict__ dst_bool,
                                       uint64_t *__restrict__ dst_valid,
                                       uint32_t *__restrict__ d_flags) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    for (uint32_t si = blockIdx.y; si < num_uncomp; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_uncomp[si];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint64_t out_base = s_sl.out_row_base;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (rel < local_count) {
                const uint64_t abs_row =
                    s_seg.row_start + static_cast<uint64_t>(local_start + rel);
                const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                ExtStrRowRawOrFsst sp{};
                if (ReadVNativeRowWithSegDev(src, s_seg, abs_row, sp)) {
                    vf = 1u;
                    bool u = false;
                    const bool hit = ContainsReqLitDev(sp.ptr, sp.len, req_lit) &&
                                     EvalOp::EvalBool(s_op, sp.ptr, sp.len, u);
                    if (u) l_unsup = 1u;
                    dst_bool[out_row] = hit ? 1u : 0u;
                } else {
                    dst_bool[out_row] = 0u;
                    l_null = 1u;
                }
            }
            PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
        }
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], 1u);
}
#endif // TENZZA_HYBRID_SEG_SYMNFA_ONLY

} // namespace tenzza::string::ext
