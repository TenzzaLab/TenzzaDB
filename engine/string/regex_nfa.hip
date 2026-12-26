// SPDX-License-Identifier: Apache-2.0
// Unified Tier-1 General GPU NFA Regex Operator (MATCHES, FULL_MATCH, EXTRACT, REPLACE).
// Combines host-compiled <=256-state NFA bytecode, automatic SWAR literal prefiltering,
// 256-bit register-only Thompson NFA (for bool predicates), and leftmost-first bounded-state
// PikeVM with Save capture slots (\0..\9) and 2-pass GPU materialization for EXTRACT/REPLACE.
// Consumes FLAT, VARCHAR_NATIVE_REF (incl. FSST), VARCHAR_DICT_REF, and VARCHAR_DICT_TRANSIENT
// directly on GPU with cooperative cancellation checkpoints.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "string/regex_nfa.hpp"
#include "common/text_and_format/unicode_case_strip_lut.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/prim_compat.hpp"
#include "string/string_extended_ops_common.hpp"
#define TENZZA_HYBRID_SEG_SYMNFA_ONLY 1
#include "string/string_hybrid_seg_core.hpp"
#undef TENZZA_HYBRID_SEG_SYMNFA_ONLY
#define TENZZA_DICT_TRANSFORMS_CORE_ONLY 1
#include "string/string_dict_transforms.hpp"
#undef TENZZA_DICT_TRANSFORMS_CORE_ONLY

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::string::nfa {
namespace {

using namespace tenzza::string::ext;

constexpr uint32_t kNfaFsstStackBytes = 4096u;
constexpr uint32_t kNfaFlagOvf = 1u;
constexpr uint32_t kNfaFlagUnsup = 2u;
constexpr uint32_t kNfaFlagCancel = 4u;
constexpr uint32_t kNfaFlagLargeFsst = 8u;

static_assert((sizeof(NfaProgramDev) % sizeof(uint32_t)) == 0u,
              "NfaProgramDev must be 4-byte aligned in size");
static_assert((sizeof(NfaRewriteDev) % sizeof(uint32_t)) == 0u,
              "NfaRewriteDev must be 4-byte aligned in size");

struct NfaMeasureMeta {
    uint32_t flags[2]; // flags[0]: any_null; flags[1]: kNfaFlag*
    unsigned long long total_bytes;
};
static_assert(sizeof(NfaMeasureMeta) == 16u, "unexpected NfaMeasureMeta layout");

__device__ __forceinline__ void LoadNfaProgShared(const NfaProgramDev *__restrict__ d_prog,
                                                  NfaProgramDev &s_prog) {
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t kWords = static_cast<uint32_t>(sizeof(NfaProgramDev) / sizeof(uint32_t));
    auto *dst = reinterpret_cast<uint32_t *>(&s_prog);
    const auto *src = reinterpret_cast<const uint32_t *>(d_prog);
    for (uint32_t i = tid; i < kWords; i += kBlockThreads) dst[i] = src[i];
    __syncthreads();
}

__device__ __forceinline__ void LoadNfaProgAndRewShared(const NfaProgramDev *__restrict__ d_prog,
                                                        const NfaRewriteDev *__restrict__ d_rew,
                                                        NfaProgramDev &s_prog,
                                                        NfaRewriteDev &s_rew) {
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t kPW = static_cast<uint32_t>(sizeof(NfaProgramDev) / sizeof(uint32_t));
    constexpr uint32_t kRW = static_cast<uint32_t>(sizeof(NfaRewriteDev) / sizeof(uint32_t));
    auto *dp = reinterpret_cast<uint32_t *>(&s_prog);
    const auto *sp = reinterpret_cast<const uint32_t *>(d_prog);
    for (uint32_t i = tid; i < kPW; i += kBlockThreads) dp[i] = sp[i];
    auto *dr = reinterpret_cast<uint32_t *>(&s_rew);
    const auto *sr = reinterpret_cast<const uint32_t *>(d_rew);
    for (uint32_t i = tid; i < kRW; i += kBlockThreads) dr[i] = sr[i];
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Zero-Host-Roundtrip GPU FSST-to-FLAT Fallback for >4 KB FSST Rows
// ---------------------------------------------------------------------------

__global__ void NfaFsstFlatMeasureKernel(ExtStrInputDev src, uint64_t row_count,
                                         uint32_t *__restrict__ d_row_len,
                                         uint32_t *__restrict__ d_offsets,
                                         uint64_t *__restrict__ d_valid,
                                         uint32_t *__restrict__ d_flags,
                                         unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_seg;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_offsets[0] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_ovf = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                const uint64_t l64 =
                    (sp.is_fsst != 0u) ? ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens)
                                       : static_cast<uint64_t>(sp.len);
                if (l64 > kMaxU32) {
                    l_ovf = 1u;
                } else {
                    out_len = static_cast<uint32_t>(l64);
                    tbytes += l64;
                }
            }
            d_row_len[row] = out_len;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, d_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_ovf != 0u) atomicOr(&d_flags[1], kNfaFlagOvf);
}

__global__ void NfaFsstFlatWriteKernel(ExtStrInputDev src, uint64_t row_count,
                                       const uint32_t *__restrict__ d_offsets,
                                       const uint32_t *__restrict__ d_row_len,
                                       uint8_t *__restrict__ d_data) {
    __shared__ BlockVNativeSegCache s_seg;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        if (row < row_count && d_row_len[row] > 0u) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp) && sp.len > 0u) {
                (void)CopyExtStrRowSpanDev(sp, d_data + d_offsets[row]);
            }
        }
    }
}

struct OwnedFlatStr {
    ScopedDeviceBuf b_data;
    ScopedDeviceBuf b_offs;
    ScopedDeviceBuf b_lens;
    ScopedDeviceBuf b_valid;
    ExtStrInputDev dev{};
    explicit OwnedFlatStr(int32_t d) : b_data(d), b_offs(d), b_lens(d), b_valid(d) {}
};

int32_t MaterializeFsstInputFlatGpu(const ExtStrInputDev &src_fsst, uint64_t rows,
                                    OwnedFlatStr &flat_out, int32_t device_id) {
    const uint64_t valid_words = NumBitmaskWords(rows);
    if (!flat_out.b_offs.Alloc((rows + 1ULL) * sizeof(uint32_t)) ||
        !flat_out.b_lens.Alloc(rows * sizeof(uint32_t)) ||
        !flat_out.b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    const size_t scan_count = static_cast<size_t>(rows);
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_temp,
                                                    static_cast<const uint32_t *>(nullptr),
                                                    static_cast<uint32_t *>(nullptr), scan_count,
                                                    nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, scan_temp, 1u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<NfaMeasureMeta>(1u);
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    auto *d_offs = flat_out.b_offs.As<uint32_t>();
    auto *d_lens = flat_out.b_lens.As<uint32_t>();
    auto *d_valid = flat_out.b_valid.As<uint64_t>();
    const uint32_t grid = GridBlocksFor(rows);

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    NfaFsstFlatMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
        src_fsst, rows, d_lens, d_offs, d_valid, d_meta->flags, &d_meta->total_bytes);
    size_t exec_temp = temp_alloc;
    auto *hm = reinterpret_cast<NfaMeasureMeta *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(d_temp, exec_temp, d_lens, d_offs + 1,
                                                    scan_count, stream)) ||
        HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    const uint8_t any_null = (hm->flags[0] != 0u) ? 1u : 0u;
    if ((hm->flags[1] & kNfaFlagOvf) != 0u || total_bytes > kMaxExtOutBytes) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    if (total_bytes > 0ULL) {
        if (!flat_out.b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        NfaFsstFlatWriteKernel<<<grid, kBlockThreads, 0, stream>>>(
            src_fsst, rows, d_offs, d_lens, flat_out.b_data.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }

    flat_out.dev = ExtStrInputDev{};
    flat_out.dev.kind = kInFlat;
    flat_out.dev.row_count = rows;
    flat_out.dev.byte_count = total_bytes;
    flat_out.dev.d_bytes = flat_out.b_data.As<uint8_t>();
    flat_out.dev.d_offsets = d_offs;
    flat_out.dev.d_lengths = d_lens;
    flat_out.dev.d_valid_bits = (any_null != 0u) ? d_valid : nullptr;
    flat_out.dev.row_offset = 0ULL;
    return TENZZA_STRING_OK;
}

// ---------------------------------------------------------------------------
// Exact RE2 Unicode Case-Folding Post-Processing & Device Matchers
// ---------------------------------------------------------------------------

inline bool PostProcessNfaProgHost(const TenzzaRegexNfaSpec &spec, NfaProgramDev &prog) {
    NfaParsedOptions opts{};
    (void)ParseNfaOptionsHost(spec, opts);
    bool inline_i_on = false, inline_i_off = false;
    if (!opts.literal_mode && spec.h_pattern != nullptr && spec.pattern_len >= 2u) {
        const char *pat = spec.h_pattern;
        const uint32_t plen = spec.pattern_len;
        for (uint32_t i = 0u; i < plen; ++i) {
            if (pat[i] == '\\') { ++i; continue; }
            if (pat[i] == '[') {
                ++i;
                if (i < plen && pat[i] == '^') ++i;
                if (i < plen && pat[i] == ']') ++i;
                while (i < plen && pat[i] != ']') {
                    if (pat[i] == '\\') { ++i; }
                    else if (pat[i] == '[' && i + 1u < plen && pat[i + 1u] == ':') {
                        i += 2u;
                        while (i + 1u < plen && !(pat[i] == ':' && pat[i + 1u] == ']')) ++i;
                        if (i + 1u < plen) ++i;
                    }
                    ++i;
                }
                continue;
            }
            if (pat[i] == '(' && i + 1u < plen && pat[i + 1u] == '?') {
                uint32_t j = i + 2u;
                if (j < plen && pat[j] != ':' && pat[j] != '=' && pat[j] != '!' &&
                    pat[j] != '<' && pat[j] != '>') {
                    bool clr = false;
                    while (j < plen && pat[j] != ')' && pat[j] != ':') {
                        if (pat[j] == '-') clr = true;
                        else if (pat[j] == 'i') { if (clr) inline_i_off = true; else inline_i_on = true; }
                        ++j;
                    }
                }
                i = j;
            }
        }
    }
    const bool mixed_icase = (opts.icase && inline_i_off) || (!opts.icase && inline_i_on);
    for (uint32_t i = 0u; i < prog.num_insts; ++i) {
        NfaInst &ins = prog.insts[i];
        ins._pad = 0u;
        if (ins.op == kNfaOpUtf8LitIcase) {
            if (ins.arg == static_cast<uint32_t>('i')) {
                ins.arg = 0x0130u; // Turkish İ does not fold to ASCII 'i' in RE2
            } else {
                const uint32_t canon = tenzza::common::text::utf8_case::Re2CaseFoldCanon(ins.arg);
                if (canon < 0x80u) { ins.op = kNfaOpByteIcase; ins.arg = canon; }
                else { ins.arg = canon; }
            }
        } else if (ins.op == kNfaOpClass) {
            if (mixed_icase) return false;
            ins._pad = opts.icase ? 1u : 0u;
        }
    }
    prog._pad = 0u;
    if (prog.full_match == 0u && prog.anchored_start == 0u && prog.num_groups == 0u) {
        auto skip_e = [&](uint32_t pc) -> uint32_t {
            for (uint32_t s = 0u; s < prog.num_insts && pc < prog.num_insts; ++s) {
                const uint8_t op = prog.insts[pc].op;
                if (op == kNfaOpJmp || op == kNfaOpSave) pc = prog.insts[pc].out0;
                else break;
            }
            return pc;
        };
        const uint32_t cpc = skip_e(prog.start_pc);
        if (cpc < prog.num_insts && cpc < 255u && prog.insts[cpc].op >= kNfaOpByte &&
            prog.insts[cpc].op <= kNfaOpClass && skip_e(prog.insts[cpc].out0) == prog.match_pc) {
            prog._pad = static_cast<uint8_t>(cpc + 1u);
        }
    }
    return true;
}

__device__ __forceinline__ bool NfaInstMatchesCpExact(const NfaProgramDev &prog, const NfaInst &ins,
                                                      uint32_t cp) {
    switch (ins.op) {
    case kNfaOpByte:
    case kNfaOpUtf8Lit: return cp == ins.arg;
    case kNfaOpByteIcase:
        if (cp < 0x80u) return NfaAsciiLower(static_cast<uint8_t>(cp)) == static_cast<uint8_t>(ins.arg);
        return (cp == 0x017Fu && ins.arg == static_cast<uint32_t>('s')) ||
               (cp == 0x212Au && ins.arg == static_cast<uint32_t>('k'));
    case kNfaOpUtf8LitIcase:
        return (cp == ins.arg) || (tenzza::common::text::utf8_case::Re2CaseFoldCanon(cp) == ins.arg);
    case kNfaOpAnyNoNl: return cp != static_cast<uint32_t>('\n');
    case kNfaOpAnyNl: return true;
    case kNfaOpClass: {
        const NfaCharClass &cc = prog.classes[ins.arg];
        if (cp < 64u) return ((cc.lo >> cp) & 1ULL) != 0ULL;
        if (cp < 128u) return ((cc.hi >> (cp - 64u)) & 1ULL) != 0ULL;
        if (ins._pad != 0u) {
            if (cp == 0x017Fu) return ((cc.hi >> ('s' - 64u)) & 1ULL) != 0ULL;
            if (cp == 0x212Au) return ((cc.hi >> ('k' - 64u)) & 1ULL) != 0ULL;
        }
        return cc.match_non_ascii != 0u;
    }
    default: return false;
    }
}

__device__ __forceinline__ bool EvalNfaBoolExactDev(const NfaProgramDev &prog, const uint8_t *text,
                                                    uint32_t len) {
    if (!SwarPrefilterMayMatchDev(prog.prefilter, text, len, 0u)) return false;
    uint32_t pos = SwarFindFirstMatchStartDev(prog.prefilter, text, len, 0u);
    const bool anchored = (prog.full_match != 0u) || (prog.anchored_start != 0u);
    if (pos > len || (anchored && pos > 0u)) return false;
    uint64_t curr[4]{};
    const uint32_t m_word = prog.match_pc >> 6u;
    const uint64_t m_bit = 1ULL << (prog.match_pc & 63u);
    while (pos <= len) {
        if (pos == 0u || !anchored) {
            if ((curr[0] | curr[1] | curr[2] | curr[3]) == 0ULL && prog.prefilter.is_match_start != 0u) {
                pos = SwarFindFirstMatchStartDev(prog.prefilter, text, len, pos);
                if (pos > len) return false;
            }
            NfaBitsetAddClosure(prog, curr, prog.start_pc, text, len, pos);
        }
        if ((curr[m_word] & m_bit) != 0ULL) return true;
        if (pos == len) break;
        uint32_t cp = 0u, step = 1u;
        NfaDecodeUtf8Next(text, len, pos, cp, step);
        const uint32_t next_pos = pos + step;
        uint64_t next[4]{};
        for (uint32_t w = 0u; w < 4u; ++w) {
            for (uint64_t bits = curr[w]; bits != 0ULL; bits &= (bits - 1ULL)) {
                const NfaInst &ins = prog.insts[(w << 6u) + SwarCtz64(bits)];
                if (NfaInstMatchesCpExact(prog, ins, cp)) {
                    NfaBitsetAddClosure(prog, next, ins.out0, text, len, next_pos);
                }
            }
        }
        curr[0] = next[0]; curr[1] = next[1]; curr[2] = next[2]; curr[3] = next[3];
        pos = next_pos;
        if (anchored && (curr[0] | curr[1] | curr[2] | curr[3]) == 0ULL) return false;
    }
    return false;
}

template <uint32_t MaxSlots, uint32_t MaxThreads>
__device__ __noinline__ bool EvalNfaPikeFindExactDev(const NfaProgramDev &prog, const uint8_t *text,
                                                     uint32_t len, uint32_t search_start,
                                                     int32_t cap_out[MaxSlots], bool &overflow_out) {
    overflow_out = false;
    const bool anchored = (prog.full_match != 0u) || (prog.anchored_start != 0u);
    if (search_start > len || (anchored && search_start > 0u) ||
        !SwarPrefilterMayMatchDev(prog.prefilter, text, len, search_start)) return false;
    uint32_t pos = SwarFindFirstMatchStartDev(prog.prefilter, text, len, search_start);
    if (pos > len || (anchored && pos > 0u)) return false;
    NfaPikeThread<MaxSlots> bufs[2][MaxThreads];
    uint32_t cur_idx = 0u, curr_n = 0u;
    uint64_t vis_curr[4]{};
    bool best_matched = false;
    int32_t best_cap[MaxSlots], init_cap[MaxSlots];
    for (uint32_t k = 0u; k < MaxSlots; ++k) { best_cap[k] = -1; init_cap[k] = -1; }
    while (pos <= len) {
        if (!best_matched && (pos == 0u || !anchored)) {
            if (curr_n == 0u && prog.prefilter.is_match_start != 0u) {
                pos = SwarFindFirstMatchStartDev(prog.prefilter, text, len, pos);
                if (pos > len) break;
            }
            PikeAddThread<MaxSlots, MaxThreads>(prog, bufs[cur_idx], curr_n, vis_curr,
                                                prog.start_pc, init_cap, text, len, pos, overflow_out);
            if (overflow_out) return false;
        }
        if (curr_n == 0u) {
            if (best_matched || anchored || pos == len) break;
            vis_curr[0] = vis_curr[1] = vis_curr[2] = vis_curr[3] = 0ULL;
            uint32_t sc = 0u, ss = 1u;
            NfaDecodeUtf8Next(text, len, pos, sc, ss);
            pos += ss;
            continue;
        }
        const uint32_t nxt_idx = cur_idx ^ 1u;
        uint32_t next_n = 0u, cp = 0u, step = 1u;
        uint64_t vis_next[4]{};
        if (pos < len) NfaDecodeUtf8Next(text, len, pos, cp, step);
        const uint32_t next_pos = pos + step;
        for (uint32_t ti = 0u; ti < curr_n; ++ti) {
            const NfaPikeThread<MaxSlots> &th = bufs[cur_idx][ti];
            const NfaInst &ins = prog.insts[th.pc];
            if (ins.op == kNfaOpMatch) {
                best_matched = true;
                for (uint32_t k = 0u; k < MaxSlots; ++k) best_cap[k] = th.cap[k];
                break;
            }
            if (pos < len && NfaInstMatchesCpExact(prog, ins, cp)) {
                PikeAddThread<MaxSlots, MaxThreads>(prog, bufs[nxt_idx], next_n, vis_next, ins.out0,
                                                    th.cap, text, len, next_pos, overflow_out);
                if (overflow_out) return false;
            }
        }
        cur_idx = nxt_idx; curr_n = next_n;
        vis_curr[0] = vis_next[0]; vis_curr[1] = vis_next[1];
        vis_curr[2] = vis_next[2]; vis_curr[3] = vis_next[3];
        if (pos == len) break;
        pos = next_pos;
    }
    if (!best_matched) return false;
    for (uint32_t k = 0u; k < MaxSlots; ++k) cap_out[k] = best_cap[k];
    return true;
}

template <bool WriteOut, bool CountUtf8, uint32_t MaxSlots, uint32_t MaxThreads>
__device__ __forceinline__ bool EvalNfaReplaceExactDev(const NfaProgramDev &prog,
                                                       const NfaRewriteDev &rew,
                                                       const uint8_t *text, uint32_t len,
                                                       uint8_t *dst_out, uint64_t &out_len_or_cps,
                                                       bool &unsup_out) {
    unsup_out = false; out_len_or_cps = 0ULL;
    uint32_t out_pos = 0u;
    auto emit_bytes = [&](const uint8_t *src, uint32_t n) {
        if (n == 0u) return;
        if constexpr (WriteOut) {
            for (uint32_t i = 0u; i < n; ++i) dst_out[out_pos + i] = src[i];
            out_pos += n;
        } else if constexpr (CountUtf8) { out_len_or_cps += static_cast<uint64_t>(NfaCountUtf8Cps(src, n)); }
        else { out_len_or_cps += static_cast<uint64_t>(n); }
    };
    if (!SwarPrefilterMayMatchDev(prog.prefilter, text, len, 0u)) {
        emit_bytes(text, len);
        if constexpr (WriteOut) out_len_or_cps = static_cast<uint64_t>(out_pos);
        return true;
    }
    if (prog._pad != 0u) {
        const NfaInst &si = prog.insts[prog._pad - 1u];
        const bool need_na = (si.op == kNfaOpUtf8Lit || si.op == kNfaOpUtf8LitIcase);
        uint32_t pos = 0u, run_s = 0u;
        while (pos < len) {
            if (need_na && text[pos] < 0x80u) { ++pos; continue; }
            uint32_t cp = 0u, step = 1u;
            NfaDecodeUtf8Next(text, len, pos, cp, step);
            if (NfaInstMatchesCpExact(prog, si, cp)) {
                if (pos > run_s) emit_bytes(text + run_s, pos - run_s);
                if constexpr (!WriteOut) {
                    out_len_or_cps += static_cast<uint64_t>(CountUtf8 ? rew.lit_total_cps : rew.lit_total_bytes);
                    if (rew.has_group_ref != 0u) {
                        const uint32_t gc = CountUtf8 ? NfaCountUtf8Cps(text + pos, step) : step;
                        for (uint32_t pi = 0u; pi < rew.num_pieces; ++pi) {
                            if (rew.pieces[pi].is_group != 0u) out_len_or_cps += static_cast<uint64_t>(gc);
                        }
                    }
                } else {
                    for (uint32_t pi = 0u; pi < rew.num_pieces; ++pi) {
                        const NfaRewritePiece &pc = rew.pieces[pi];
                        if (pc.is_group == 0u) emit_bytes(rew.lit_buf + pc.lit_off, pc.lit_len);
                        else emit_bytes(text + pos, step);
                    }
                }
                pos += step; run_s = pos;
                if (rew.global_replace == 0u) break;
            } else { pos += step; }
        }
        if (run_s < len) emit_bytes(text + run_s, len - run_s);
        if constexpr (WriteOut) out_len_or_cps = static_cast<uint64_t>(out_pos);
        return true;
    }
    uint32_t p = 0u, last_end = kNfaNoLastEnd;
    int32_t cap[MaxSlots];
    while (p <= len) {
        bool ovf = false;
        if (!EvalNfaPikeFindExactDev<MaxSlots, MaxThreads>(prog, text, len, p, cap, ovf)) {
            if (ovf) { unsup_out = true; return false; }
            break;
        }
        const uint32_t m0 = (cap[0] >= 0) ? static_cast<uint32_t>(cap[0]) : p;
        const uint32_t m1 = (cap[1] >= 0) ? static_cast<uint32_t>(cap[1]) : m0;
        if (p < m0) emit_bytes(text + p, m0 - p);
        if (m0 == last_end && m0 == m1) {
            if (p >= len) break;
            uint32_t sc = 0u, ss = 1u;
            NfaDecodeUtf8Next(text, len, p, sc, ss);
            emit_bytes(text + p, ss);
            p += ss;
            continue;
        }
        if constexpr (!WriteOut) {
            out_len_or_cps += static_cast<uint64_t>(CountUtf8 ? rew.lit_total_cps : rew.lit_total_bytes);
            if (rew.has_group_ref != 0u) {
                for (uint32_t pi = 0u; pi < rew.num_pieces; ++pi) {
                    const NfaRewritePiece &pc = rew.pieces[pi];
                    if (pc.is_group == 0u) continue;
                    const uint32_t si = static_cast<uint32_t>(pc.slot_pair) * 2u;
                    if (si + 1u < MaxSlots && cap[si] >= 0 && cap[si + 1u] >= cap[si]) {
                        const uint32_t gl = static_cast<uint32_t>(cap[si + 1u] - cap[si]);
                        out_len_or_cps += static_cast<uint64_t>(CountUtf8 ? NfaCountUtf8Cps(text + cap[si], gl) : gl);
                    }
                }
            }
        } else {
            for (uint32_t pi = 0u; pi < rew.num_pieces; ++pi) {
                const NfaRewritePiece &pc = rew.pieces[pi];
                if (pc.is_group == 0u) {
                    emit_bytes(rew.lit_buf + pc.lit_off, pc.lit_len);
                } else {
                    const uint32_t si = static_cast<uint32_t>(pc.slot_pair) * 2u;
                    if (si + 1u < MaxSlots && cap[si] >= 0 && cap[si + 1u] >= cap[si]) {
                        emit_bytes(text + cap[si], static_cast<uint32_t>(cap[si + 1u] - cap[si]));
                    }
                }
            }
        }
        p = m1; last_end = m1;
        if (rew.global_replace == 0u) break;
    }
    if (p < len) emit_bytes(text + p, len - p);
    if constexpr (WriteOut) out_len_or_cps = static_cast<uint64_t>(out_pos);
    return true;
}

// ---------------------------------------------------------------------------
// 1. Mode 0 / 1: REGEXP_MATCHES & REGEXP_FULL_MATCH Kernels (FLAT BOOL)
// ---------------------------------------------------------------------------

inline bool ExtractNfaMultiReqLitHost(const NfaProgramDev &prog, RegexMultiReqLit &out) {
    out = RegexMultiReqLit{};
    const uint32_t n = prog.num_insts;
    if (n == 0u || n > kNfaMaxInsts || prog.start_pc >= n || prog.match_pc >= n) return false;
    auto skip_eps = [&](uint32_t pc) -> uint32_t {
        for (uint32_t s = 0u; s < n && pc < n; ++s) {
            const uint8_t op = prog.insts[pc].op;
            if (op == kNfaOpJmp || op == kNfaOpSave) pc = prog.insts[pc].out0;
            else break;
        }
        return pc;
    };
    uint32_t roots[kRegexMultiReqLitMax]{}, work[kRegexMultiReqLitMax * 2u]{};
    uint32_t nroots = 0u, wp = 0u;
    uint64_t svis[4]{};
    work[wp++] = skip_eps(prog.start_pc);
    while (wp > 0u) {
        const uint32_t cur = skip_eps(work[--wp]);
        if (cur >= n) return false;
        if (prog.insts[cur].op == kNfaOpSplit) {
            const uint64_t bit = 1ULL << (cur & 63u);
            if ((svis[cur >> 6u] & bit) != 0ULL) return false;
            svis[cur >> 6u] |= bit;
            if (wp + 2u > kRegexMultiReqLitMax * 2u || nroots + wp + 2u > kRegexMultiReqLitMax) {
                return false;
            }
            work[wp++] = prog.insts[cur].out1;
            work[wp++] = prog.insts[cur].out0;
        } else {
            if (nroots >= kRegexMultiReqLitMax) return false;
            roots[nroots++] = cur;
        }
    }
    if (nroots == 0u) return false;

    auto reaches_match = [&](uint32_t start_pc, uint32_t skip_pc) -> bool {
        uint64_t vis[4]{};
        uint16_t stk[kNfaMaxInsts];
        uint32_t sp = 0u;
        auto push = [&](uint32_t pc) {
            if (pc >= n || pc == skip_pc) return;
            const uint64_t bit = 1ULL << (pc & 63u);
            if ((vis[pc >> 6u] & bit) == 0ULL) { vis[pc >> 6u] |= bit; stk[sp++] = static_cast<uint16_t>(pc); }
        };
        push(start_pc);
        while (sp > 0u) {
            const uint32_t pc = stk[--sp];
            if (pc == prog.match_pc) return true;
            const NfaInst &ins = prog.insts[pc];
            if (ins.op == kNfaOpSplit) { push(ins.out0); push(ins.out1); }
            else if (ins.op != kNfaOpMatch) { push(ins.out0); }
        }
        return false;
    };

    bool all_pure = (prog.full_match == 0u && prog.anchored_start == 0u);
    for (uint32_t b = 0u; b < nroots; ++b) {
        if (!reaches_match(roots[b], kNfaMaxInsts)) return false;
        uint8_t best[kRegexReqLitMaxLen]{};
        uint32_t best_len = 0u;
        bool best_ci = false;
        for (uint32_t s = 0u; s < n; ++s) {
            const uint8_t sop = prog.insts[s].op;
            if ((sop != kNfaOpByte && sop != kNfaOpByteIcase) || reaches_match(roots[b], s)) {
                continue;
            }
            uint8_t run[kRegexReqLitMaxLen]{};
            uint32_t rlen = 0u, cur = s;
            bool run_ci = false;
            uint64_t seen[4]{};
            while (rlen < 15u && cur < n) {
                const uint8_t op = prog.insts[cur].op;
                if (op != kNfaOpByte && op != kNfaOpByteIcase) break;
                const uint64_t bit = 1ULL << (cur & 63u);
                if ((seen[cur >> 6u] & bit) != 0ULL) break;
                seen[cur >> 6u] |= bit;
                if (op == kNfaOpByteIcase) run_ci = true;
                run[rlen++] = static_cast<uint8_t>(prog.insts[cur].arg);
                cur = skip_eps(prog.insts[cur].out0);
            }
            if (rlen >= kRegexReqLitMinLen && rlen >= best_len) {
                best_len = rlen;
                best_ci = run_ci;
                std::memcpy(best, run, rlen);
            }
        }
        FinalizeRegexReqLit(best, best_len, best_ci, out.lits[b]);
        if (out.lits[b].len < kRegexReqLitMinLen) { out = RegexMultiReqLit{}; return false; }

        if (all_pure) {
            uint32_t cur = skip_eps(roots[b]), plen = 0u;
            bool has_cs_alpha = false, has_ci = false;
            uint64_t vis[4]{};
            while (cur < n && cur != prog.match_pc) {
                const NfaInst &ins = prog.insts[cur];
                if (ins.op != kNfaOpByte && ins.op != kNfaOpByteIcase) { all_pure = false; break; }
                const uint64_t bit = 1ULL << (cur & 63u);
                if ((vis[cur >> 6u] & bit) != 0ULL || plen >= 15u) { all_pure = false; break; }
                vis[cur >> 6u] |= bit;
                const uint8_t ch = static_cast<uint8_t>(ins.arg);
                if (ins.op == kNfaOpByteIcase) has_ci = true;
                else if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) has_cs_alpha = true;
                if (plen >= out.lits[b].len ||
                    (out.lits[b].icase ? ReqLitAsciiLower(ch) : ch) != out.lits[b].bytes[plen]) {
                    all_pure = false;
                    break;
                }
                ++plen;
                cur = skip_eps(ins.out0);
            }
            if (cur != prog.match_pc || plen != out.lits[b].len || (has_ci && has_cs_alpha)) {
                all_pure = false;
            }
        }
    }
    out.count = static_cast<uint8_t>(nroots);
    out.exact_literal_only = all_pure ? 1u : 0u;
    return CanUseHybridFsstSymNfa(out);
}

template <bool HasFsst>
__global__ void NfaBoolRowKernel(ExtStrInputDev src, const NfaProgramDev *__restrict__ d_prog,
                                 const volatile uint32_t *__restrict__ d_abort_flag,
                                 uint64_t row_count, uint8_t *__restrict__ dst_bool,
                                 uint64_t *__restrict__ dst_valid,
                                 uint32_t *__restrict__ d_flags) {
    __shared__ NfaProgramDev s_prog;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;
    LoadNfaProgShared(d_prog, s_prog);

    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            l_err |= kNfaFlagCancel;
            break;
        }

        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                l_null = 1u;
                dst_bool[row] = 0u;
            } else {
                vf = 1u;
                if constexpr (HasFsst) {
                    if (sp.is_fsst != 0u) {
                        const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                        if (dlen > kNfaFsstStackBytes) {
                            l_err |= kNfaFlagLargeFsst;
                            dst_bool[row] = 0u;
                        } else {
                            uint8_t dec_buf[kNfaFsstStackBytes];
                            const uint32_t dec_n = tenzza::tl::FsstDecompressTo(
                                sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                            dst_bool[row] = EvalNfaBoolExactDev(s_prog, dec_buf, dec_n) ? 1u : 0u;
                        }
                    } else {
                        dst_bool[row] = EvalNfaBoolExactDev(s_prog, sp.ptr, sp.len) ? 1u : 0u;
                    }
                } else {
                    dst_bool[row] = EvalNfaBoolExactDev(s_prog, sp.ptr, sp.len) ? 1u : 0u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }

    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
}

// ---------------------------------------------------------------------------
// 2. Mode 2: REGEXP_EXTRACT 2-Pass Kernels (FLAT VARCHAR)
// ---------------------------------------------------------------------------

template <bool HasFsst, uint32_t MaxThreads = 128u>
__global__ void NfaExtractPass1Kernel(ExtStrInputDev src, const NfaProgramDev *__restrict__ d_prog,
                                      uint8_t empty_group_fast,
                                      const volatile uint32_t *__restrict__ d_abort_flag,
                                      uint64_t row_count, uint32_t *__restrict__ d_rel_off,
                                      uint32_t *__restrict__ d_row_len,
                                      uint32_t *__restrict__ dst_offsets,
                                      uint64_t *__restrict__ dst_valid,
                                      uint32_t *__restrict__ d_flags,
                                      unsigned long long *__restrict__ d_total_bytes) {
    __shared__ NfaProgramDev s_prog;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;
    if (empty_group_fast == 0u) LoadNfaProgShared(d_prog, s_prog);

    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t tbytes = 0ULL;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint32_t cap_base =
        (empty_group_fast == 0u) ? (static_cast<uint32_t>(s_prog.extract_slot_pair) * 2u) : 0u;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            l_err |= kNfaFlagCancel;
            break;
        }

        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel_off = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                if (empty_group_fast == 0u) {
                    int32_t cap[4];
                    bool ovf = false;
                    bool found = false;
                    if constexpr (HasFsst) {
                        if (sp.is_fsst != 0u) {
                            const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                            if (dlen > kNfaFsstStackBytes) {
                                l_err |= kNfaFlagLargeFsst;
                            } else {
                                uint8_t dec_buf[kNfaFsstStackBytes];
                                const uint32_t dec_n = tenzza::tl::FsstDecompressTo(
                                    sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                                found = EvalNfaPikeFindExactDev<4u, MaxThreads>(s_prog, dec_buf, dec_n,
                                                                                0u, cap, ovf);
                            }
                        } else {
                            found = EvalNfaPikeFindExactDev<4u, MaxThreads>(s_prog, sp.ptr, sp.len,
                                                                            0u, cap, ovf);
                        }
                    } else {
                        found = EvalNfaPikeFindExactDev<4u, MaxThreads>(s_prog, sp.ptr, sp.len, 0u,
                                                                        cap, ovf);
                    }
                    if (ovf) {
                        l_err |= kNfaFlagUnsup;
                    } else if (found && cap[cap_base] >= 0 && cap[cap_base + 1u] >= cap[cap_base]) {
                        rel_off = static_cast<uint32_t>(cap[cap_base]);
                        out_len = static_cast<uint32_t>(cap[cap_base + 1u] - cap[cap_base]);
                        tbytes += static_cast<uint64_t>(out_len);
                    }
                }
            }
            d_rel_off[row] = rel_off;
            d_row_len[row] = out_len;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }

    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
}

__global__ void NfaExtractPass2Kernel(ExtStrInputDev src,
                                      const uint32_t *__restrict__ d_rel_off,
                                      const uint32_t *__restrict__ d_offsets,
                                      const uint32_t *__restrict__ d_row_len,
                                      const volatile uint32_t *__restrict__ d_abort_flag,
                                      uint64_t row_count, uint8_t *__restrict__ dst_data,
                                      uint32_t *__restrict__ d_cancel_flag) {
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;
    const uint32_t tid = threadIdx.x;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            if (tid == 0u) atomicOr(d_cancel_flag, kNfaFlagCancel);
            break;
        }
        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        if (row < row_count) {
            const uint32_t slen = d_row_len[row];
            if (slen > 0u) {
                ExtStrRowRawOrFsst sp{};
                if (ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                    uint8_t *dp = dst_data + d_offsets[row];
                    const uint32_t rel_off = d_rel_off[row];
                    if (sp.is_fsst != 0u) {
                        ExtFsstDecodeSliceTo(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, rel_off,
                                             slen, dp);
                    } else if (sp.ptr != nullptr) {
                        CopyBytesSimple(dp, sp.ptr + rel_off, slen);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Mode 3: REGEXP_REPLACE 2-Pass Kernels (FLAT VARCHAR) & Fused Length Mode
// ---------------------------------------------------------------------------

template <bool HasFsst, uint32_t MaxSlots, uint32_t MaxThreads>
__global__ void NfaReplacePass1Kernel(ExtStrInputDev src, const NfaProgramDev *__restrict__ d_prog,
                                      const NfaRewriteDev *__restrict__ d_rew,
                                      const volatile uint32_t *__restrict__ d_abort_flag,
                                      uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                      uint32_t *__restrict__ dst_offsets,
                                      uint64_t *__restrict__ dst_valid,
                                      uint32_t *__restrict__ d_flags,
                                      unsigned long long *__restrict__ d_total_bytes) {
    __shared__ NfaProgramDev s_prog;
    __shared__ NfaRewriteDev s_rew;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;
    LoadNfaProgAndRewShared(d_prog, d_rew, s_prog, s_rew);

    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t tbytes = 0ULL;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            l_err |= kNfaFlagCancel;
            break;
        }

        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                uint64_t len64 = 0ULL;
                bool unsup = false;
                bool ok = true;
                if constexpr (HasFsst) {
                    if (sp.is_fsst != 0u) {
                        const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                        if (dlen > kNfaFsstStackBytes) {
                            l_err |= kNfaFlagLargeFsst;
                            ok = false;
                        } else {
                            uint8_t dec_buf[kNfaFsstStackBytes];
                            const uint32_t dec_n = tenzza::tl::FsstDecompressTo(
                                sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                            ok = EvalNfaReplaceExactDev<false, false, MaxSlots, MaxThreads>(
                                s_prog, s_rew, dec_buf, dec_n, nullptr, len64, unsup);
                        }
                    } else {
                        ok = EvalNfaReplaceExactDev<false, false, MaxSlots, MaxThreads>(
                            s_prog, s_rew, sp.ptr, sp.len, nullptr, len64, unsup);
                    }
                } else {
                    ok = EvalNfaReplaceExactDev<false, false, MaxSlots, MaxThreads>(
                        s_prog, s_rew, sp.ptr, sp.len, nullptr, len64, unsup);
                }
                if (unsup) {
                    l_err |= kNfaFlagUnsup;
                } else if (ok) {
                    if (len64 > kMaxU32) {
                        l_err |= kNfaFlagOvf;
                    } else {
                        out_len = static_cast<uint32_t>(len64);
                        tbytes += len64;
                    }
                }
            }
            d_row_len[row] = out_len;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }

    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
}

template <bool HasFsst, uint32_t MaxSlots, uint32_t MaxThreads>
__global__ void NfaReplacePass2Kernel(ExtStrInputDev src, const NfaProgramDev *__restrict__ d_prog,
                                      const NfaRewriteDev *__restrict__ d_rew,
                                      const volatile uint32_t *__restrict__ d_abort_flag,
                                      const uint32_t *__restrict__ d_offsets,
                                      const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                      uint8_t *__restrict__ dst_data,
                                      uint32_t *__restrict__ d_cancel_flag) {
    __shared__ NfaProgramDev s_prog;
    __shared__ NfaRewriteDev s_rew;
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;
    LoadNfaProgAndRewShared(d_prog, d_rew, s_prog, s_rew);

    const uint32_t tid = threadIdx.x;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            if (tid == 0u) atomicOr(d_cancel_flag, kNfaFlagCancel);
            break;
        }

        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        if (row < row_count && d_row_len[row] > 0u) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                uint8_t *dp = dst_data + d_offsets[row];
                uint64_t written = 0ULL;
                bool unsup = false;
                if constexpr (HasFsst) {
                    if (sp.is_fsst != 0u) {
                        uint8_t dec_buf[kNfaFsstStackBytes];
                        const uint32_t dec_n = tenzza::tl::FsstDecompressTo(
                            sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                        (void)EvalNfaReplaceExactDev<true, false, MaxSlots, MaxThreads>(
                            s_prog, s_rew, dec_buf, dec_n, dp, written, unsup);
                    } else {
                        (void)EvalNfaReplaceExactDev<true, false, MaxSlots, MaxThreads>(
                            s_prog, s_rew, sp.ptr, sp.len, dp, written, unsup);
                    }
                } else {
                    (void)EvalNfaReplaceExactDev<true, false, MaxSlots, MaxThreads>(
                        s_prog, s_rew, sp.ptr, sp.len, dp, written, unsup);
                }
            }
        }
    }
}

template <bool HasFsst, bool CountUtf8, uint32_t MaxSlots, uint32_t MaxThreads>
__global__ void NfaReplaceLenKernel(ExtStrInputDev src, const NfaProgramDev *__restrict__ d_prog,
                                    const NfaRewriteDev *__restrict__ d_rew,
                                    const volatile uint32_t *__restrict__ d_abort_flag,
                                    uint64_t row_count, int64_t *__restrict__ dst_i64,
                                    uint64_t *__restrict__ dst_valid,
                                    uint32_t *__restrict__ d_flags) {
    __shared__ NfaProgramDev s_prog;
    __shared__ NfaRewriteDev s_rew;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_seg;
    __shared__ uint32_t s_cancel;
    LoadNfaProgAndRewShared(d_prog, d_rew, s_prog, s_rew);

    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint32_t iter = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u &&
                        tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))
                           ? 1u
                           : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) {
            l_err |= kNfaFlagCancel;
            break;
        }
        LoadBlockVNativeSegCache(src, br, row_count, s_seg);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanCachedDev(src, row, &s_seg, sp)) {
                l_null = 1u;
                dst_i64[row] = 0LL;
            } else {
                vf = 1u;
                uint64_t val64 = 0ULL;
                bool unsup = false;
                bool ok = true;
                if constexpr (HasFsst) {
                    if (sp.is_fsst != 0u) {
                        const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                        if (dlen > kNfaFsstStackBytes) {
                            l_err |= kNfaFlagLargeFsst;
                            ok = false;
                        } else {
                            uint8_t dec_buf[kNfaFsstStackBytes];
                            const uint32_t dec_n = tenzza::tl::FsstDecompressTo(
                                sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                            ok = EvalNfaReplaceExactDev<false, CountUtf8, MaxSlots, MaxThreads>(
                                s_prog, s_rew, dec_buf, dec_n, nullptr, val64, unsup);
                        }
                    } else {
                        ok = EvalNfaReplaceExactDev<false, CountUtf8, MaxSlots, MaxThreads>(
                            s_prog, s_rew, sp.ptr, sp.len, nullptr, val64, unsup);
                    }
                } else {
                    ok = EvalNfaReplaceExactDev<false, CountUtf8, MaxSlots, MaxThreads>(
                        s_prog, s_rew, sp.ptr, sp.len, nullptr, val64, unsup);
                }
                if (unsup) {
                    l_err |= kNfaFlagUnsup;
                    dst_i64[row] = 0LL;
                } else {
                    dst_i64[row] = ok ? static_cast<int64_t>(val64) : 0LL;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
}

// ---------------------------------------------------------------------------
// Dict-Domain Pushdown Functors & Kernels (VNative LocalDict/DICT_FSST/Global/Transient)
// ---------------------------------------------------------------------------

inline uint32_t CountNfaActiveStatesHost(const NfaProgramDev &prog) {
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < prog.num_insts; ++i) {
        const uint8_t op = prog.insts[i].op;
        if (op != kNfaOpJmp && op != kNfaOpSplit && op != kNfaOpSave) ++cnt;
    }
    return cnt;
}

struct NfaBoolDictOp {
    const NfaProgramDev *d_prog;
    const volatile uint32_t *d_abort;
    __device__ __forceinline__ bool operator()(const ExtStrRowRawOrFsst &sp, uint8_t &out_v,
                                               uint8_t &err_m) const {
        if (tenzza::runtime::DeviceCancelFlagTripped(d_abort)) {
            err_m |= static_cast<uint8_t>(kNfaFlagCancel);
            return false;
        }
        if (sp.is_fsst != 0u) {
            uint8_t dec[512];
            uint32_t dn = 0u;
            if (!tenzza::storage::FsstDecompressBounded(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens,
                                                        dec, 512u, dn)) {
                err_m |= kDictEntryStateOvf;
                return false;
            }
            out_v = EvalNfaBoolExactDev(*d_prog, dec, dn) ? 1u : 0u;
        } else {
            out_v = EvalNfaBoolExactDev(*d_prog, sp.ptr, sp.len) ? 1u : 0u;
        }
        return true;
    }
};

__device__ __forceinline__ bool ReadDictEntryFastDev(
    const DictPushdownDev &dp, uint32_t eid, bool check_fsst, uint32_t seg_uniform,
    uint32_t seg_base, const VarcharNativeSegDesc &seg_desc,
    const tenzza::storage::BlockFsstSymCache &s_fsst, ExtStrRowRawOrFsst &sp) {
    if (check_fsst && seg_uniform != 0u) {
        const uint32_t code = eid - seg_base;
        const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
            seg_desc, nullptr, dp.d_idx, dp.d_bytes, dp.d_local_weights, nullptr,
            dp.d_fsst_syms, dp.d_fsst_slens);
        if (sv.IsNullCode(code) || sv.IsUnreferenced(code)) return false;
        const auto rsp = sv.ReadEntryRaw(code);
        if (rsp.is_null) return false;
        sp.ptr = rsp.ptr;
        sp.len = rsp.len;
        if (rsp.is_fsst != 0u) {
            sp.is_fsst = 1u;
            sp.fsst_syms = s_fsst.sym;
            sp.fsst_slens = s_fsst.slen;
        }
        return true;
    }
    return ReadDictEntrySpanDev(dp, eid, sp);
}

__device__ __forceinline__ void ResolveDictUniformFsstTileDev(
    const DictPushdownDev &dp, uint32_t br, uint32_t n, uint32_t nsegs,
    uint32_t &s_seg_uniform, uint32_t &s_seg_base, VarcharNativeSegDesc &s_seg_desc) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t lo = 0u, hi = nsegs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (dp.d_seg_entry_base[mid] <= br) lo = mid;
            else hi = mid;
        }
        const uint32_t bend = (br + kBlockThreads < n) ? (br + kBlockThreads) : n;
        const VarcharNativeSegDesc seg = dp.d_segs[dp.seg_lo + lo];
        if (bend <= dp.d_seg_entry_base[lo + 1u] && tenzza::storage::IsDictFsstSeg(seg) &&
            seg.has_symtable) {
            s_seg_uniform = 1u; s_seg_base = dp.d_seg_entry_base[lo]; s_seg_desc = seg;
        } else {
            s_seg_uniform = 0u;
        }
    }
    __syncthreads();
}

__global__ void DictNfaBoolSymNfaWaveKernel(
    DictPushdownDev dp, const NfaProgramDev *__restrict__ d_prog,
    const RegexMultiReqLit *__restrict__ d_mreq, uint32_t w_beg, uint32_t w_cnt,
    const volatile uint32_t *__restrict__ d_abort, uint8_t *__restrict__ d_entry_vals,
    uint8_t *__restrict__ d_entry_state, uint32_t *__restrict__ d_ovf_count,
    uint32_t *__restrict__ d_cancel_flag) {
    __shared__ NfaProgramDev s_prog;
    __shared__ RegexMultiReqLit s_mreq;
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ HybridFsstSymNfaOne s_nfa[kHybridFsstSymNfaWave][256u];
    __shared__ uint32_t s_seg_uniform, s_seg_base, s_cancel;
    __shared__ VarcharNativeSegDesc s_seg_desc;
    const uint32_t tid = threadIdx.x;
    if (w_beg == 0u) LoadNfaProgShared(d_prog, s_prog);
    constexpr uint32_t kMW = static_cast<uint32_t>(sizeof(RegexMultiReqLit) / sizeof(uint32_t));
    auto *dm = reinterpret_cast<uint32_t *>(&s_mreq);
    const auto *sm = reinterpret_cast<const uint32_t *>(d_mreq);
    for (uint32_t i = tid; i < kMW; i += kBlockThreads) dm[i] = sm[i];
    __syncthreads();

    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    const uint32_t n = dp.total_entries, n_tiles = (n + kBlockThreads - 1u) / kBlockThreads;
    const uint32_t tpb = (n_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t tile_lo = blockIdx.x * tpb;
    const uint32_t tile_hi = (tile_lo + tpb < n_tiles) ? (tile_lo + tpb) : n_tiles;
    const bool check_fsst = (dp.is_global_dict == 0u && dp.has_dict_fsst != 0u);
    const uint32_t nsegs = dp.seg_hi - dp.seg_lo;
    uint32_t l_ovf = 0u, iter = 0u;

    for (uint32_t tile = tile_lo; tile < tile_hi; ++tile, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort)) ? 1u : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) { if (tid == 0u) atomicOr(d_cancel_flag, kNfaFlagCancel); break; }
        const uint32_t br = tile * kBlockThreads;
        if (check_fsst) {
            ResolveDictUniformFsstTileDev(dp, br, n, nsegs, s_seg_uniform, s_seg_base, s_seg_desc);
            if (s_seg_uniform != 0u) {
                s_fsst.LoadWith(dp.d_fsst_syms, dp.d_fsst_slens, s_seg_desc.fsst_seg_id,
                                loaded_fsst_seg, [&](uint32_t sym_i, uint64_t sw, uint8_t sl) {
                                    for (uint32_t k = 0u; k < w_cnt; ++k) {
                                        s_nfa[k][sym_i] = BuildOneHybridFsstSymNfaDev(
                                            sw, sl, s_mreq.lits[w_beg + k]);
                                    }
                                });
            }
        }
        const uint32_t eid = br + tid;
        if (eid < n) {
            if (w_beg > 0u) {
                if (check_fsst && s_seg_uniform != 0u && d_entry_state[eid] == 0x80u &&
                    d_entry_vals[eid] == 0u) {
                    ExtStrRowRawOrFsst sp{};
                    if (ReadDictEntryFastDev(dp, eid, true, 1u, s_seg_base, s_seg_desc, s_fsst, sp) &&
                        sp.is_fsst != 0u) {
                        const uint8_t mr = HybridFsstSymNfaMatchWaveDev(
                            sp.ptr, sp.len, s_nfa, s_fsst.slen, s_mreq, w_beg, w_cnt);
                        if (mr == 1u && s_mreq.exact_literal_only != 0u) d_entry_vals[eid] = 1u;
                        else if (mr != 0u) { d_entry_state[eid] = kDictEntryStateOvf; ++l_ovf; }
                    }
                }
            } else {
                ExtStrRowRawOrFsst sp{};
                if (!ReadDictEntryFastDev(dp, eid, check_fsst, check_fsst ? s_seg_uniform : 0u,
                                          s_seg_base, s_seg_desc, s_fsst, sp)) {
                    d_entry_vals[eid] = 0u; d_entry_state[eid] = 0u;
                } else if (check_fsst && s_seg_uniform != 0u && sp.is_fsst != 0u) {
                    const uint8_t mr = HybridFsstSymNfaMatchWaveDev(
                        sp.ptr, sp.len, s_nfa, s_fsst.slen, s_mreq, 0u, w_cnt);
                    if (mr == 1u && s_mreq.exact_literal_only != 0u) {
                        d_entry_vals[eid] = 1u; d_entry_state[eid] = 0x80u;
                    } else if (mr != 0u) {
                        d_entry_vals[eid] = 0u; d_entry_state[eid] = kDictEntryStateOvf; ++l_ovf;
                    } else {
                        d_entry_vals[eid] = 0u; d_entry_state[eid] = 0x80u;
                    }
                } else if (sp.is_fsst != 0u) {
                    d_entry_vals[eid] = 0u; d_entry_state[eid] = kDictEntryStateOvf; ++l_ovf;
                } else {
                    uint8_t hit = 0u;
                    if (s_mreq.exact_literal_only != 0u) {
                        const uint8_t mr = MatchAnyExactLitDev(sp.ptr, sp.len, s_mreq);
                        hit = (mr == 2u) ? (EvalNfaBoolExactDev(s_prog, sp.ptr, sp.len) ? 1u : 0u) : mr;
                    } else if (ContainsAnyReqLitDev(sp.ptr, sp.len, s_mreq)) {
                        hit = EvalNfaBoolExactDev(s_prog, sp.ptr, sp.len) ? 1u : 0u;
                    }
                    d_entry_vals[eid] = hit; d_entry_state[eid] = 0x80u;
                }
            }
        }
    }
    if (l_ovf != 0u) atomicAdd(d_ovf_count, l_ovf);
}

__global__ void DictNfaBoolExactKernel(DictPushdownDev dp, const NfaProgramDev *__restrict__ d_prog,
                                       const volatile uint32_t *__restrict__ d_abort,
                                       uint8_t *__restrict__ d_entry_vals,
                                       uint8_t *__restrict__ d_entry_state,
                                       uint32_t *__restrict__ d_ovf_count,
                                       uint32_t *__restrict__ d_cancel_flag) {
    __shared__ NfaProgramDev s_prog;
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint32_t s_seg_uniform, s_seg_base, s_cancel;
    __shared__ VarcharNativeSegDesc s_seg_desc;
    LoadNfaProgShared(d_prog, s_prog);
    const uint32_t tid = threadIdx.x;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    const uint32_t n = dp.total_entries, n_tiles = (n + kBlockThreads - 1u) / kBlockThreads;
    const uint32_t tpb = (n_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t tile_lo = blockIdx.x * tpb;
    const uint32_t tile_hi = (tile_lo + tpb < n_tiles) ? (tile_lo + tpb) : n_tiles;
    const bool check_fsst = (dp.is_global_dict == 0u && dp.has_dict_fsst != 0u);
    const uint32_t nsegs = dp.seg_hi - dp.seg_lo;
    uint32_t l_ovf = 0u, iter = 0u;
    for (uint32_t tile = tile_lo; tile < tile_hi; ++tile, ++iter) {
        if (tid == 0u) {
            s_cancel = ((iter & 63u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort)) ? 1u : 0u;
        }
        __syncthreads();
        if (s_cancel != 0u) { if (tid == 0u) atomicOr(d_cancel_flag, kNfaFlagCancel); break; }
        const uint32_t br = tile * kBlockThreads;
        if (check_fsst) {
            ResolveDictUniformFsstTileDev(dp, br, n, nsegs, s_seg_uniform, s_seg_base, s_seg_desc);
            if (s_seg_uniform != 0u) {
                s_fsst.Load(dp.d_fsst_syms, dp.d_fsst_slens, s_seg_desc.fsst_seg_id, loaded_fsst_seg);
            }
        }
        const uint32_t eid = br + tid;
        if (eid < n) {
            ExtStrRowRawOrFsst sp{};
            uint8_t out_v = 0u, state = 0u;
            if (ReadDictEntryFastDev(dp, eid, check_fsst, check_fsst ? s_seg_uniform : 0u,
                                     s_seg_base, s_seg_desc, s_fsst, sp)) {
                if (sp.is_fsst != 0u) {
                    uint8_t dec[512];
                    uint32_t dn = 0u;
                    if (!tenzza::storage::FsstDecompressBounded(sp.ptr, sp.len, sp.fsst_syms,
                                                                sp.fsst_slens, dec, 512u, dn)) {
                        state = kDictEntryStateOvf; ++l_ovf;
                    } else {
                        out_v = EvalNfaBoolExactDev(s_prog, dec, dn) ? 1u : 0u; state = 0x80u;
                    }
                } else {
                    out_v = EvalNfaBoolExactDev(s_prog, sp.ptr, sp.len) ? 1u : 0u; state = 0x80u;
                }
            }
            d_entry_vals[eid] = out_v; d_entry_state[eid] = state;
        }
    }
    if (l_ovf != 0u) atomicAdd(d_ovf_count, l_ovf);
}

template <bool CountUtf8, uint32_t MaxSlots, uint32_t MaxThreads>
struct NfaReplaceLenDictOp {
    const NfaProgramDev *d_prog;
    const NfaRewriteDev *d_rew;
    const volatile uint32_t *d_abort;
    __device__ __forceinline__ bool operator()(const ExtStrRowRawOrFsst &sp, int64_t &out_v,
                                               uint8_t &err_m) const {
        if (tenzza::runtime::DeviceCancelFlagTripped(d_abort)) {
            err_m |= static_cast<uint8_t>(kNfaFlagCancel);
            return false;
        }
        uint64_t val64 = 0ULL;
        bool unsup = false;
        bool ok = false;
        if (sp.is_fsst != 0u) {
            uint8_t dec[512];
            uint32_t dn = 0u;
            if (!tenzza::storage::FsstDecompressBounded(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens,
                                                        dec, 512u, dn)) {
                err_m |= kDictEntryStateOvf;
                return false;
            }
            ok = EvalNfaReplaceExactDev<false, CountUtf8, MaxSlots, MaxThreads>(
                *d_prog, *d_rew, dec, dn, nullptr, val64, unsup);
        } else {
            ok = EvalNfaReplaceExactDev<false, CountUtf8, MaxSlots, MaxThreads>(
                *d_prog, *d_rew, sp.ptr, sp.len, nullptr, val64, unsup);
        }
        if (unsup) {
            err_m |= static_cast<uint8_t>(kNfaFlagUnsup);
            return false;
        }
        out_v = ok ? static_cast<int64_t>(val64) : 0LL;
        return true;
    }
};

template <uint32_t MaxThreads>
__global__ void DictNfaExtractMeasureKernel(DictPushdownDev dp,
                                            const NfaProgramDev *__restrict__ d_prog,
                                            uint8_t empty_group_fast,
                                            const volatile uint32_t *__restrict__ d_abort,
                                            uint32_t *__restrict__ d_erel,
                                            uint32_t *__restrict__ d_elen,
                                            uint8_t *__restrict__ d_eerr,
                                            uint32_t *__restrict__ d_eoff,
                                            unsigned long long *__restrict__ d_total_bytes) {
    __shared__ NfaProgramDev s_prog;
    __shared__ uint64_t s_bytes[kBlockThreads];
    if (empty_group_fast == 0u) LoadNfaProgShared(d_prog, s_prog);
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_eoff[0] = 0u;
    uint64_t l_bytes = 0ULL;
    const uint32_t n = dp.total_entries;
    const uint32_t cap_base =
        (empty_group_fast == 0u) ? (static_cast<uint32_t>(s_prog.extract_slot_pair) * 2u) : 0u;
    for (uint32_t eid = blockIdx.x * kBlockThreads + tid; eid < n;
         eid += gridDim.x * kBlockThreads) {
        uint32_t rel = 0u, olen = 0u;
        uint8_t err = 0u;
        if (tenzza::runtime::DeviceCancelFlagTripped(d_abort)) {
            err = static_cast<uint8_t>(kNfaFlagCancel);
        } else {
            ExtStrRowRawOrFsst sp{};
            if (ReadDictEntrySpanDev(dp, eid, sp) && empty_group_fast == 0u) {
                int32_t cap[4];
                bool ovf = false, found = false;
                if (sp.is_fsst != 0u) {
                    const uint64_t dl = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                    if (dl > kNfaFsstStackBytes) {
                        err = static_cast<uint8_t>(kNfaFlagLargeFsst);
                    } else {
                        uint8_t dec[kNfaFsstStackBytes];
                        const uint32_t dn = tenzza::tl::FsstDecompressTo(
                            sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec, 0u);
                        found = EvalNfaPikeFindExactDev<4u, MaxThreads>(s_prog, dec, dn, 0u, cap,
                                                                        ovf);
                    }
                } else {
                    found = EvalNfaPikeFindExactDev<4u, MaxThreads>(s_prog, sp.ptr, sp.len, 0u, cap,
                                                                    ovf);
                }
                if (ovf) err = static_cast<uint8_t>(kNfaFlagUnsup);
                else if (found && cap[cap_base] >= 0 && cap[cap_base + 1u] >= cap[cap_base]) {
                    rel = static_cast<uint32_t>(cap[cap_base]);
                    olen = static_cast<uint32_t>(cap[cap_base + 1u] - cap[cap_base]);
                    l_bytes += olen;
                }
            }
        }
        d_erel[eid] = rel;
        d_elen[eid] = olen;
        d_eerr[eid] = err;
    }
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

__global__ void DictNfaExtractWriteKernel(DictPushdownDev dp,
                                          const uint32_t *__restrict__ d_erel,
                                          const uint32_t *__restrict__ d_elen,
                                          const uint8_t *__restrict__ d_eerr,
                                          const uint32_t *__restrict__ d_eoff,
                                          uint8_t *__restrict__ d_ebytes) {
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n;
         eid += gridDim.x * kBlockThreads) {
        const uint32_t olen = d_elen[eid];
        if (olen == 0u || d_eerr[eid] != 0u) continue;
        ExtStrRowRawOrFsst sp{};
        if (!ReadDictEntrySpanDev(dp, eid, sp)) continue;
        uint8_t *dst = d_ebytes + d_eoff[eid];
        if (sp.is_fsst != 0u) {
            ExtFsstDecodeSliceTo(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, d_erel[eid], olen,
                                 dst);
        } else if (sp.ptr != nullptr) {
            CopyBytesSimple(dst, sp.ptr + d_erel[eid], olen);
        }
    }
}

template <uint32_t MaxSlots, uint32_t MaxThreads>
__global__ void DictNfaReplaceMeasureKernel(DictPushdownDev dp,
                                            const NfaProgramDev *__restrict__ d_prog,
                                            const NfaRewriteDev *__restrict__ d_rew,
                                            const volatile uint32_t *__restrict__ d_abort,
                                            uint32_t *__restrict__ d_elen,
                                            uint8_t *__restrict__ d_eerr,
                                            uint32_t *__restrict__ d_eoff,
                                            unsigned long long *__restrict__ d_total_bytes) {
    __shared__ NfaProgramDev s_prog;
    __shared__ NfaRewriteDev s_rew;
    __shared__ uint64_t s_bytes[kBlockThreads];
    LoadNfaProgAndRewShared(d_prog, d_rew, s_prog, s_rew);
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_eoff[0] = 0u;
    uint64_t l_bytes = 0ULL;
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + tid; eid < n;
         eid += gridDim.x * kBlockThreads) {
        uint32_t olen = 0u;
        uint8_t err = 0u;
        if (tenzza::runtime::DeviceCancelFlagTripped(d_abort)) {
            err = static_cast<uint8_t>(kNfaFlagCancel);
        } else {
            ExtStrRowRawOrFsst sp{};
            if (ReadDictEntrySpanDev(dp, eid, sp)) {
                uint64_t len64 = 0ULL;
                bool unsup = false, ok = false;
                if (sp.is_fsst != 0u) {
                    const uint64_t dl = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                    if (dl > kNfaFsstStackBytes) {
                        err = static_cast<uint8_t>(kNfaFlagLargeFsst);
                    } else {
                        uint8_t dec[kNfaFsstStackBytes];
                        const uint32_t dn = tenzza::tl::FsstDecompressTo(
                            sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec, 0u);
                        ok = EvalNfaReplaceExactDev<false, false, MaxSlots, MaxThreads>(
                            s_prog, s_rew, dec, dn, nullptr, len64, unsup);
                    }
                } else {
                    ok = EvalNfaReplaceExactDev<false, false, MaxSlots, MaxThreads>(
                        s_prog, s_rew, sp.ptr, sp.len, nullptr, len64, unsup);
                }
                if (unsup) err = static_cast<uint8_t>(kNfaFlagUnsup);
                else if (ok) {
                    if (len64 > kMaxU32) err = static_cast<uint8_t>(kNfaFlagOvf);
                    else { olen = static_cast<uint32_t>(len64); l_bytes += len64; }
                }
            }
        }
        d_elen[eid] = olen;
        d_eerr[eid] = err;
    }
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

template <uint32_t MaxSlots, uint32_t MaxThreads>
__global__ void DictNfaReplaceWriteKernel(DictPushdownDev dp,
                                          const NfaProgramDev *__restrict__ d_prog,
                                          const NfaRewriteDev *__restrict__ d_rew,
                                          const uint32_t *__restrict__ d_elen,
                                          const uint8_t *__restrict__ d_eerr,
                                          const uint32_t *__restrict__ d_eoff,
                                          uint8_t *__restrict__ d_ebytes) {
    __shared__ NfaProgramDev s_prog;
    __shared__ NfaRewriteDev s_rew;
    LoadNfaProgAndRewShared(d_prog, d_rew, s_prog, s_rew);
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n;
         eid += gridDim.x * kBlockThreads) {
        if (d_elen[eid] == 0u || d_eerr[eid] != 0u) continue;
        ExtStrRowRawOrFsst sp{};
        if (!ReadDictEntrySpanDev(dp, eid, sp)) continue;
        uint8_t *dst = d_ebytes + d_eoff[eid];
        uint64_t written = 0ULL;
        bool unsup = false;
        if (sp.is_fsst != 0u) {
            uint8_t dec[kNfaFsstStackBytes];
            const uint32_t dn = tenzza::tl::FsstDecompressTo(
                sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec, 0u);
            (void)EvalNfaReplaceExactDev<true, false, MaxSlots, MaxThreads>(
                s_prog, s_rew, dec, dn, dst, written, unsup);
        } else {
            (void)EvalNfaReplaceExactDev<true, false, MaxSlots, MaxThreads>(
                s_prog, s_rew, sp.ptr, sp.len, dst, written, unsup);
        }
    }
}

inline int32_t RunNfaBoolDictOvfSpillover(const DictPushdownDev &dp,
                                          const NfaProgramDev *d_prog,
                                          const volatile uint32_t *d_abort, uint32_t ovf_n,
                                          uint8_t *d_evals, uint8_t *d_estate, int32_t device_id,
                                          hipStream_t stream) {
    ScopedDeviceBuf b_eids(device_id), b_lens(device_id), b_pos(device_id), b_offs(device_id),
        b_buf(device_id);
    StreamSyncGuard guard(stream);
    if (!b_eids.Alloc(static_cast<uint64_t>(ovf_n) * sizeof(uint32_t)) ||
        !b_lens.Alloc(static_cast<uint64_t>(ovf_n) * sizeof(uint32_t)) ||
        !b_pos.Alloc(sizeof(uint32_t))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(b_pos.ptr, 0, sizeof(uint32_t), stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    DictCollectOvfEidsKernel<0><<<GridBlocksFor(dp.total_entries), kBlockThreads, 0, stream>>>(
        dp, d_estate, b_eids.As<uint32_t>(), b_lens.As<uint32_t>(), b_pos.As<uint32_t>(), ovf_n);
    std::vector<uint32_t> h_lens(ovf_n, 0u);
    uint32_t h_got = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_lens.data(), b_lens.ptr, static_cast<size_t>(ovf_n) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(&h_got, b_pos.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    guard.dirty = false;
    const uint32_t eff_n = (h_got < ovf_n) ? h_got : ovf_n;
    struct OvfBatch { uint32_t lo, cnt; uint64_t bytes; };
    std::vector<OvfBatch> batches;
    uint64_t max_b = 0ULL;
    uint32_t max_c = 0u;
    for (uint32_t i = 0u; i < eff_n;) {
        uint32_t j = i;
        uint64_t acc = 0ULL;
        while (j < eff_n) {
            const uint32_t L = (h_lens[j] == 0xFFFFFFFFu) ? 0u : h_lens[j];
            if (j > i && acc + L > kDictOvfBatchMaxBytes) break;
            acc += L; ++j;
        }
        const uint32_t cnt = j - i;
        batches.push_back(OvfBatch{i, cnt, acc});
        if (acc > max_b) max_b = acc;
        if (cnt > max_c) max_c = cnt;
        i = j;
    }
    if (max_c == 0u) return TENZZA_STRING_OK;
    if (!b_offs.Alloc(static_cast<uint64_t>(max_c) * sizeof(uint64_t)) ||
        (max_b > 0ULL && !b_buf.Alloc(max_b))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    std::vector<uint64_t> h_offs(max_c, 0ULL);
    NfaBoolDictOp op{d_prog, d_abort};
    for (const auto &bt : batches) {
        uint64_t off = 0ULL;
        for (uint32_t k = 0u; k < bt.cnt; ++k) {
            h_offs[k] = off;
            if (h_lens[bt.lo + k] != 0xFFFFFFFFu) off += h_lens[bt.lo + k];
        }
        guard.dirty = true;
        if (HipFail(hipMemcpyAsync(b_offs.ptr, h_offs.data(),
                                   static_cast<size_t>(bt.cnt) * sizeof(uint64_t),
                                   hipMemcpyHostToDevice, stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        DictEvalOvfBatchKernel<uint8_t, NfaBoolDictOp>
            <<<GridBlocksFor(bt.cnt), kBlockThreads, 0, stream>>>(
                dp, op, b_eids.As<uint32_t>() + bt.lo, b_offs.As<uint64_t>(),
                b_lens.As<uint32_t>() + bt.lo, bt.cnt, b_buf.As<uint8_t>(), d_evals, d_estate);
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    return TENZZA_STRING_OK;
}

// ---------------------------------------------------------------------------
// Host Dispatch Helpers
// ---------------------------------------------------------------------------

int32_t DispatchNfaBool(const ExtStrInputDev &src_dev,
                        const std::shared_ptr<GpuVarcharNativeCompCol> &vnative_opt,
                        const std::shared_ptr<GpuVarcharDictCol> &vdict_opt,
                        const NfaProgramDev &h_prog, uint64_t rows, TenzzaColumnView *dst_out,
                        int32_t device_id, bool &need_flat_fsst_out) {
    need_flat_fsst_out = false;
    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();

    // Unified O(|dict|) pushdown (SymNFA compressed-FSST multi-wave + SMEM s_prog exact + spillover).
    {
        const size_t pneed = AlignUp(sizeof(NfaProgramDev)) + AlignUp(sizeof(RegexMultiReqLit)) + 64u;
        DefaultStreamFence fence_d;
        auto sc_d = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(pneed), pneed,
                                                                     device_id);
        if (sc_d && sc_d.Ensure(pneed, kScratchAlign, device_id) && fence_d.Wait(sc_d.stream())) {
            hipStream_t st_d = sc_d.stream();
            DictPushdownHost dph(device_id);
            ScopedDeviceBuf b_evals(device_id), b_estate(device_id), b_data_d(device_id),
                b_valid_d(device_id);
            StreamSyncGuard guard_d(st_d);
            if (PrepareDictPushdownHost(src_dev, vnative_opt, vdict_opt, rows, false, device_id,
                                        st_d, dph, true)) {
                const uint32_t n_ent = dph.dev.total_entries;
                const uint64_t dict_bytes = static_cast<uint64_t>(n_ent) * 2ULL;
                BumpAlloc ba_d(sc_d.d_base(), sc_d.d_cap());
                auto *d_meta_d = ba_d.Alloc<uint32_t>(4u);
                auto *d_prog_d = ba_d.Alloc<NfaProgramDev>(1u);
                auto *d_mreq_d = ba_d.Alloc<RegexMultiReqLit>(1u);
                if (dict_bytes <= MaxDictMaterializeBytes(device_id) && d_meta_d && d_prog_d &&
                    d_mreq_d && b_evals.Alloc(n_ent) && b_estate.Alloc(n_ent) &&
                    b_data_d.Alloc(rows) &&
                    b_valid_d.Alloc(NumBitmaskWords(rows) * sizeof(uint64_t))) {
                    RegexMultiReqLit h_mreq{};
                    const bool use_sym = ExtractNfaMultiReqLitHost(h_prog, h_mreq);
                    guard_d.dirty = true;
                    if (HipFail(hipMemsetAsync(d_meta_d, 0, sizeof(uint32_t) * 4u, st_d)) ||
                        HipFail(hipMemcpyAsync(d_prog_d, &h_prog, sizeof(NfaProgramDev),
                                               hipMemcpyHostToDevice, st_d)) ||
                        (use_sym && HipFail(hipMemcpyAsync(d_mreq_d, &h_mreq,
                                                           sizeof(RegexMultiReqLit),
                                                           hipMemcpyHostToDevice, st_d)))) {
                        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                    }
                    const uint32_t egrid = GridBlocksFor(n_ent);
                    if (use_sym) {
                        for (uint32_t wb = 0u; wb < static_cast<uint32_t>(h_mreq.count);
                             wb += kHybridFsstSymNfaWave) {
                            const uint32_t wc = std::min<uint32_t>(
                                kHybridFsstSymNfaWave, static_cast<uint32_t>(h_mreq.count) - wb);
                            DictNfaBoolSymNfaWaveKernel<<<egrid, kBlockThreads, 0, st_d>>>(
                                dph.dev, d_prog_d, d_mreq_d, wb, wc, d_abort,
                                b_evals.As<uint8_t>(), b_estate.As<uint8_t>(), d_meta_d + 2,
                                d_meta_d + 3);
                        }
                    } else {
                        DictNfaBoolExactKernel<<<egrid, kBlockThreads, 0, st_d>>>(
                            dph.dev, d_prog_d, d_abort, b_evals.As<uint8_t>(),
                            b_estate.As<uint8_t>(), d_meta_d + 2, d_meta_d + 3);
                    }
                    uint32_t h_oc[2] = {0u, 0u};
                    if (HipFail(hipGetLastError()) ||
                        HipFail(hipMemcpyAsync(h_oc, d_meta_d + 2, sizeof(h_oc),
                                               hipMemcpyDeviceToHost, st_d)) ||
                        HipFail(hipStreamSynchronize(st_d))) {
                        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                    }
                    guard_d.dirty = false;
                    if ((h_oc[1] & kNfaFlagCancel) != 0u ||
                        tenzza::runtime::IsActiveThreadCancelled()) {
                        return TENZZA_ERR_CANCELLED;
                    }
                    if (h_oc[0] > 0u) {
                        const int32_t orc = RunNfaBoolDictOvfSpillover(
                            dph.dev, d_prog_d, d_abort, h_oc[0], b_evals.As<uint8_t>(),
                            b_estate.As<uint8_t>(), device_id, st_d);
                        if (orc != TENZZA_STRING_OK) return orc;
                    }
                    guard_d.dirty = true;
                    DictBroadcastUnaryFixedKernel<uint8_t><<<GridBlocksFor(rows), kBlockThreads, 0, st_d>>>(
                        dph.dev, b_evals.As<uint8_t>(), b_estate.As<uint8_t>(), nullptr, rows,
                        b_data_d.As<uint8_t>(), b_valid_d.As<uint64_t>(), d_meta_d);
                    uint32_t h_fl[2] = {0u, 0u};
                    if (HipFail(hipGetLastError()) ||
                        HipFail(hipMemcpyAsync(h_fl, d_meta_d, sizeof(h_fl), hipMemcpyDeviceToHost, st_d)) ||
                        HipFail(hipStreamSynchronize(st_d))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                    guard_d.dirty = false;
                    if ((h_fl[1] & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
                        return TENZZA_ERR_CANCELLED;
                    }
                    if ((h_fl[1] & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                    dst_out->d_data = b_data_d.Release();
                    if (h_fl[0] != 0u) {
                        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid_d.Release());
                        dst_out->has_nulls = 1u;
                    } else { dst_out->d_valid_bits = nullptr; dst_out->has_nulls = 0u; }
                    dst_out->row_count = rows; dst_out->byte_count = rows;
                    return TENZZA_STRING_OK;
                }
            }
        }
    }

    const uint64_t valid_words = NumBitmaskWords(rows);
    ScopedDeviceBuf b_data(device_id), b_valid(device_id);
    if (!b_data.Alloc(rows) || !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, 1u, sizeof(NfaProgramDev))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    NfaProgramDev *d_prog = ba.Alloc<NfaProgramDev>(1u);
    if (!d_flags || !d_prog) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    const uint32_t grid = GridBlocksFor(rows);
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (src_dev.kind == kInVNativeFsst) {
        NfaBoolRowKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, d_abort, rows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(), d_flags);
    } else {
        NfaBoolRowKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, d_abort, rows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(), d_flags);
    }

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    if ((h_flags[1] & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
        return TENZZA_ERR_CANCELLED;
    }
    if ((h_flags[1] & kNfaFlagLargeFsst) != 0u) {
        need_flat_fsst_out = true;
        return TENZZA_STRING_OK;
    }
    if ((h_flags[1] & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    dst_out->d_data = b_data.Release();
    if (h_flags[0] != 0u) {
        dst_out->d_valid_bits = b_valid.As<uint64_t>();
        (void)b_valid.Release();
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = rows;
    dst_out->byte_count = rows;
    return TENZZA_STRING_OK;
}

template <uint32_t MaxThreads>
int32_t DispatchNfaExtractTyped(const ExtStrInputDev &src_dev,
                                const std::shared_ptr<GpuVarcharNativeCompCol> &vnative_opt,
                                const std::shared_ptr<GpuVarcharDictCol> &vdict_opt,
                                const NfaProgramDev &h_prog, uint8_t empty_group_fast,
                                uint64_t rows, TenzzaColumnView *dst_out, int32_t device_id,
                                bool &need_flat_fsst_out) {
    need_flat_fsst_out = false;
    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();

    // O(|dict|) pushdown for VNative LocalDict/DICT_FSST, GlobalDict, TransientDict.
    {
        const size_t pneed = AlignUp(sizeof(NfaProgramDev));
        DefaultStreamFence fence_d;
        auto sc_d = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(pneed), pneed,
                                                                     device_id);
        if (sc_d && sc_d.Ensure(pneed, kScratchAlign, device_id) && fence_d.Wait(sc_d.stream())) {
            hipStream_t st_d = sc_d.stream();
            DictPushdownHost dph(device_id);
            ScopedDeviceBuf b_erel(device_id), b_elen(device_id), b_eerr(device_id),
                b_eoff(device_id), b_etot(device_id), b_escan(device_id), b_ebytes(device_id);
            StreamSyncGuard guard_d(st_d);
            if (PrepareDictPushdownHost(src_dev, vnative_opt, vdict_opt, rows, true, device_id,
                                        st_d, dph, true)) {
                BumpAlloc ba_d(sc_d.d_base(), sc_d.d_cap());
                NfaProgramDev *d_prog_d = ba_d.Alloc<NfaProgramDev>(1u);
                const uint32_t n_ent = dph.dev.total_entries;
                size_t escan_b = 0u;
                unsigned long long h_etot = 0ULL;
                guard_d.dirty = true;
                if (d_prog_d &&
                    (empty_group_fast != 0u ||
                     !HipFail(hipMemcpyAsync(d_prog_d, &h_prog, sizeof(NfaProgramDev),
                                             hipMemcpyHostToDevice, st_d))) &&
                    b_erel.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) &&
                    b_elen.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) &&
                    b_eerr.Alloc(static_cast<uint64_t>(n_ent)) &&
                    b_eoff.Alloc((static_cast<uint64_t>(n_ent) + 1ULL) * sizeof(uint32_t)) &&
                    b_etot.Alloc(sizeof(unsigned long long)) &&
                    !HipFail(hipMemsetAsync(b_etot.ptr, 0, sizeof(unsigned long long), st_d)) &&
                    !HipFail(tenzza::runtime::prim::InclusiveSum(
                        nullptr, escan_b, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>() + 1, n_ent,
                        st_d)) &&
                    b_escan.Alloc(escan_b)) {
                    const uint32_t egrid = GridBlocksFor(n_ent);
                    DictNfaExtractMeasureKernel<MaxThreads><<<egrid, kBlockThreads, 0, st_d>>>(
                        dph.dev, d_prog_d, empty_group_fast, d_abort, b_erel.As<uint32_t>(),
                        b_elen.As<uint32_t>(), b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(),
                        b_etot.As<unsigned long long>());
                    if (!HipFail(hipGetLastError()) &&
                        !HipFail(tenzza::runtime::prim::InclusiveSum(
                            b_escan.ptr, escan_b, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>() + 1,
                            n_ent, st_d)) &&
                        !HipFail(hipMemcpyAsync(&h_etot, b_etot.ptr, sizeof(unsigned long long),
                                                hipMemcpyDeviceToHost, st_d)) &&
                        !HipFail(hipStreamSynchronize(st_d))) {
                        guard_d.dirty = false;
                        const uint64_t db = static_cast<uint64_t>(h_etot);
                        if (db <= MaxDictMaterializeBytes(device_id) && db <= kMaxExtOutBytes) {
                            bool ok_w = true;
                            if (db > 0ULL) {
                                if (!b_ebytes.Alloc(db)) {
                                    ok_w = false;
                                } else {
                                    guard_d.dirty = true;
                                    DictNfaExtractWriteKernel<<<egrid, kBlockThreads, 0, st_d>>>(
                                        dph.dev, b_erel.As<uint32_t>(), b_elen.As<uint32_t>(),
                                        b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                        b_ebytes.As<uint8_t>());
                                    if (HipFail(hipGetLastError()) ||
                                        HipFail(hipStreamSynchronize(st_d))) {
                                        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                                    }
                                    guard_d.dirty = false;
                                }
                            }
                            if (ok_w) {
                                uint32_t derr = 0u;
                                const int32_t brc = BroadcastDictVarcharCoreOutput(
                                    dph.dev, b_ebytes.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                    b_elen.As<uint32_t>(), nullptr, rows, dst_out, device_id, st_d,
                                    b_eerr.As<uint8_t>(), &derr);
                                if (brc != TENZZA_STRING_OK) return brc;
                                if ((derr & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
                                if ((derr & kNfaFlagLargeFsst) != 0u) { need_flat_fsst_out = true; return TENZZA_STRING_OK; }
                                if ((derr & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                                if (derr == 0u) return TENZZA_STRING_OK;
                            }
                        }
                    }
                }
            }
        }
    }

    const uint64_t valid_words = NumBitmaskWords(rows);
    ScopedDeviceBuf b_offsets(device_id), b_lengths(device_id), b_valid(device_id), b_data(device_id);
    if (!b_offsets.Alloc((rows + 1ULL) * sizeof(uint32_t)) || !b_lengths.Alloc(rows * sizeof(uint32_t)) ||
        !b_valid.Alloc(valid_words * sizeof(uint64_t))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    const size_t scan_count = static_cast<size_t>(rows);
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(
            nullptr, scan_temp, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), scan_count, nullptr))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, 1u, sizeof(NfaProgramDev)) ||
        !AddAligned(need, static_cast<size_t>(rows), sizeof(uint32_t)) ||
        !AddAligned(need, scan_temp, 1u)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<NfaMeasureMeta>(1u);
    uint32_t *d_cancel = ba.Alloc<uint32_t>(1u);
    NfaProgramDev *d_prog = ba.Alloc<NfaProgramDev>(1u);
    uint32_t *d_rel_off = ba.Alloc<uint32_t>(static_cast<size_t>(rows));
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || !d_cancel || !d_prog || !d_rel_off || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    auto *d_row_len = b_lengths.As<uint32_t>();
    auto *d_offsets = b_offsets.As<uint32_t>();
    auto *d_valid = b_valid.As<uint64_t>();
    const uint32_t grid = GridBlocksFor(rows);
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
        HipFail(hipMemsetAsync(d_cancel, 0, sizeof(uint32_t), stream)) ||
        (empty_group_fast == 0u &&
         HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice, stream)))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (src_dev.kind == kInVNativeFsst) {
        NfaExtractPass1Kernel<true, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, empty_group_fast, d_abort, rows, d_rel_off, d_row_len, d_offsets,
            d_valid, d_meta->flags, &d_meta->total_bytes);
    } else {
        NfaExtractPass1Kernel<false, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, empty_group_fast, d_abort, rows, d_rel_off, d_row_len, d_offsets,
            d_valid, d_meta->flags, &d_meta->total_bytes);
    }
    size_t exec_temp = temp_alloc;
    auto *hm = reinterpret_cast<NfaMeasureMeta *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(d_temp, exec_temp, d_row_len, d_offsets + 1, scan_count, stream)) ||
        HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    guard.dirty = false;
    const uint8_t any_null = (hm->flags[0] != 0u) ? 1u : 0u;
    const uint32_t err_flags = hm->flags[1];
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if ((err_flags & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    if ((err_flags & kNfaFlagLargeFsst) != 0u) { need_flat_fsst_out = true; return TENZZA_STRING_OK; }
    if ((err_flags & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if ((err_flags & kNfaFlagOvf) != 0u || total_bytes > kMaxExtOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        NfaExtractPass2Kernel<<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_rel_off, d_offsets, d_row_len, d_abort, rows, b_data.As<uint8_t>(), d_cancel);
        auto *h_cancel = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_cancel, d_cancel, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = false;
        if (*h_cancel != 0u || tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    }

    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_lengths.Release());
    if (any_null != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = rows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

int32_t DispatchNfaExtract(const ExtStrInputDev &src_dev,
                           const std::shared_ptr<GpuVarcharNativeCompCol> &vnative_opt,
                           const std::shared_ptr<GpuVarcharDictCol> &vdict_opt,
                           const NfaProgramDev &h_prog, uint8_t empty_group_fast, uint64_t rows,
                           TenzzaColumnView *dst_out, int32_t device_id,
                           bool &need_flat_fsst_out) {
    if (CountNfaActiveStatesHost(h_prog) > 128u) {
        return DispatchNfaExtractTyped<256u>(src_dev, vnative_opt, vdict_opt, h_prog,
                                             empty_group_fast, rows, dst_out, device_id,
                                             need_flat_fsst_out);
    }
    return DispatchNfaExtractTyped<128u>(src_dev, vnative_opt, vdict_opt, h_prog, empty_group_fast,
                                         rows, dst_out, device_id, need_flat_fsst_out);
}

template <uint32_t MaxSlots, uint32_t MaxThreads>
int32_t DispatchNfaReplaceTyped(const ExtStrInputDev &src_dev,
                                const std::shared_ptr<GpuVarcharNativeCompCol> &vnative_opt,
                                const std::shared_ptr<GpuVarcharDictCol> &vdict_opt,
                                const NfaProgramDev &h_prog, const NfaRewriteDev &h_rew,
                                uint32_t replace_out_mode, uint64_t rows, TenzzaColumnView *dst_out,
                                int32_t device_id, bool &need_flat_fsst_out) {
    need_flat_fsst_out = false;
    const uint64_t valid_words = NumBitmaskWords(rows);
    const uint32_t grid = GridBlocksFor(rows);
    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();
    const bool has_fsst = (src_dev.kind == kInVNativeFsst);

    if (replace_out_mode == TENZZA_RXREP_OUT_LENGTH_UTF8 ||
        replace_out_mode == TENZZA_RXREP_OUT_LENGTH_BYTES) {
        const bool count_utf8 = (replace_out_mode == TENZZA_RXREP_OUT_LENGTH_UTF8);
        // O(|dict|) pushdown for length-mode REPLACE (supports 2-pass >512B FSST spillover).
        {
            const size_t pneed = AlignUp(sizeof(NfaProgramDev)) + AlignUp(sizeof(NfaRewriteDev));
            DefaultStreamFence fence_d;
            auto sc_d = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(pneed), pneed,
                                                                         device_id);
            if (sc_d && sc_d.Ensure(pneed, kScratchAlign, device_id) &&
                fence_d.Wait(sc_d.stream())) {
                hipStream_t st_d = sc_d.stream();
                StreamSyncGuard guard_d(st_d);
                BumpAlloc ba_d(sc_d.d_base(), sc_d.d_cap());
                auto *d_prog_d = ba_d.Alloc<NfaProgramDev>(1u);
                auto *d_rew_d = ba_d.Alloc<NfaRewriteDev>(1u);
                if (d_prog_d && d_rew_d &&
                    !HipFail(hipMemcpyAsync(d_prog_d, &h_prog, sizeof(NfaProgramDev),
                                            hipMemcpyHostToDevice, st_d)) &&
                    !HipFail(hipMemcpyAsync(d_rew_d, &h_rew, sizeof(NfaRewriteDev),
                                            hipMemcpyHostToDevice, st_d))) {
                    guard_d.dirty = true;
                    uint32_t derr = 0u;
                    const int32_t drc =
                        count_utf8
                            ? TryEvalUnaryFixedOpOnVNativeDict<int64_t>(
                                  src_dev, vnative_opt, vdict_opt, nullptr, rows,
                                  NfaReplaceLenDictOp<true, MaxSlots, MaxThreads>{
                                      d_prog_d, d_rew_d, d_abort},
                                  derr, dst_out, device_id, st_d)
                            : TryEvalUnaryFixedOpOnVNativeDict<int64_t>(
                                  src_dev, vnative_opt, vdict_opt, nullptr, rows,
                                  NfaReplaceLenDictOp<false, MaxSlots, MaxThreads>{
                                      d_prog_d, d_rew_d, d_abort},
                                  derr, dst_out, device_id, st_d);
                    guard_d.dirty = false;
                    if (drc != kDictPushdownFallback) {
                        if (drc != TENZZA_STRING_OK) return drc;
                        if ((derr & kNfaFlagCancel) != 0u ||
                            tenzza::runtime::IsActiveThreadCancelled()) {
                            return TENZZA_ERR_CANCELLED;
                        }
                        if ((derr & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                        dst_out->byte_count = rows * sizeof(int64_t);
                        return TENZZA_STRING_OK;
                    }
                }
            }
        }
        ScopedDeviceBuf b_i64(device_id);
        ScopedDeviceBuf b_valid(device_id);
        if (!b_i64.Alloc(rows * sizeof(int64_t)) ||
            !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        size_t need = kScratchAlign * 2u;
        if (!AddAligned(need, 1u, sizeof(NfaProgramDev)) ||
            !AddAligned(need, 1u, sizeof(NfaRewriteDev))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        DefaultStreamFence fence;
        auto sc =
            tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
        NfaProgramDev *d_prog = ba.Alloc<NfaProgramDev>(1u);
        NfaRewriteDev *d_rew = ba.Alloc<NfaRewriteDev>(1u);
        if (!d_flags || !d_prog || !d_rew) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
            HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_rew, &h_rew, sizeof(NfaRewriteDev), hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (has_fsst && count_utf8) {
            NfaReplaceLenKernel<true, true, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, d_rew, d_abort, rows, b_i64.As<int64_t>(), b_valid.As<uint64_t>(), d_flags);
        } else if (has_fsst) {
            NfaReplaceLenKernel<true, false, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, d_rew, d_abort, rows, b_i64.As<int64_t>(), b_valid.As<uint64_t>(), d_flags);
        } else if (count_utf8) {
            NfaReplaceLenKernel<false, true, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, d_rew, d_abort, rows, b_i64.As<int64_t>(), b_valid.As<uint64_t>(), d_flags);
        } else {
            NfaReplaceLenKernel<false, false, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, d_rew, d_abort, rows, b_i64.As<int64_t>(), b_valid.As<uint64_t>(), d_flags);
        }
        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = false;
        if ((h_flags[1] & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        if ((h_flags[1] & kNfaFlagLargeFsst) != 0u) { need_flat_fsst_out = true; return TENZZA_STRING_OK; }
        if ((h_flags[1] & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        dst_out->d_data = b_i64.Release();
        if (h_flags[0] != 0u) { dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release()); dst_out->has_nulls = 1u; }
        else { dst_out->d_valid_bits = nullptr; dst_out->has_nulls = 0u; }
        dst_out->row_count = rows; dst_out->byte_count = rows * sizeof(int64_t);
        return TENZZA_STRING_OK;
    }

    // Standard FLAT VARCHAR 2-pass REPLACE: try O(|dict|) pushdown first.
    {
        const size_t pneed = AlignUp(sizeof(NfaProgramDev)) + AlignUp(sizeof(NfaRewriteDev));
        DefaultStreamFence fence_d;
        auto sc_d = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(pneed), pneed, device_id);
        if (sc_d && sc_d.Ensure(pneed, kScratchAlign, device_id) && fence_d.Wait(sc_d.stream())) {
            hipStream_t st_d = sc_d.stream();
            DictPushdownHost dph(device_id);
            ScopedDeviceBuf b_elen(device_id), b_eerr(device_id), b_eoff(device_id),
                b_etot(device_id), b_escan(device_id), b_ebytes(device_id);
            StreamSyncGuard guard_d(st_d);
            if (PrepareDictPushdownHost(src_dev, vnative_opt, vdict_opt, rows, true, device_id, st_d, dph, true)) {
                BumpAlloc ba_d(sc_d.d_base(), sc_d.d_cap());
                auto *d_prog_d = ba_d.Alloc<NfaProgramDev>(1u);
                auto *d_rew_d = ba_d.Alloc<NfaRewriteDev>(1u);
                const uint32_t n_ent = dph.dev.total_entries;
                size_t escan_b = 0u;
                unsigned long long h_etot = 0ULL;
                guard_d.dirty = true;
                if (d_prog_d && d_rew_d &&
                    !HipFail(hipMemcpyAsync(d_prog_d, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice, st_d)) &&
                    !HipFail(hipMemcpyAsync(d_rew_d, &h_rew, sizeof(NfaRewriteDev), hipMemcpyHostToDevice, st_d)) &&
                    b_elen.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) &&
                    b_eerr.Alloc(static_cast<uint64_t>(n_ent)) &&
                    b_eoff.Alloc((static_cast<uint64_t>(n_ent) + 1ULL) * sizeof(uint32_t)) &&
                    b_etot.Alloc(sizeof(unsigned long long)) &&
                    !HipFail(hipMemsetAsync(b_etot.ptr, 0, sizeof(unsigned long long), st_d)) &&
                    !HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, escan_b, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>() + 1, n_ent, st_d)) &&
                    b_escan.Alloc(escan_b)) {
                    const uint32_t egrid = GridBlocksFor(n_ent);
                    DictNfaReplaceMeasureKernel<MaxSlots, MaxThreads><<<egrid, kBlockThreads, 0, st_d>>>(
                        dph.dev, d_prog_d, d_rew_d, d_abort, b_elen.As<uint32_t>(), b_eerr.As<uint8_t>(),
                        b_eoff.As<uint32_t>(), b_etot.As<unsigned long long>());
                    if (!HipFail(hipGetLastError()) &&
                        !HipFail(tenzza::runtime::prim::InclusiveSum(b_escan.ptr, escan_b, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>() + 1, n_ent, st_d)) &&
                        !HipFail(hipMemcpyAsync(&h_etot, b_etot.ptr, sizeof(unsigned long long), hipMemcpyDeviceToHost, st_d)) &&
                        !HipFail(hipStreamSynchronize(st_d))) {
                        guard_d.dirty = false;
                        const uint64_t db = static_cast<uint64_t>(h_etot);
                        if (db <= MaxDictMaterializeBytes(device_id) && db <= kMaxExtOutBytes) {
                            bool ok_w = true;
                            if (db > 0ULL) {
                                if (!b_ebytes.Alloc(db)) { ok_w = false; }
                                else {
                                    guard_d.dirty = true;
                                    DictNfaReplaceWriteKernel<MaxSlots, MaxThreads><<<egrid, kBlockThreads, 0, st_d>>>(
                                        dph.dev, d_prog_d, d_rew_d, b_elen.As<uint32_t>(), b_eerr.As<uint8_t>(),
                                        b_eoff.As<uint32_t>(), b_ebytes.As<uint8_t>());
                                    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(st_d))) {
                                        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                                    }
                                    guard_d.dirty = false;
                                }
                            }
                            if (ok_w) {
                                uint32_t derr = 0u;
                                const int32_t brc = BroadcastDictVarcharCoreOutput(
                                    dph.dev, b_ebytes.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                    b_elen.As<uint32_t>(), nullptr, rows, dst_out, device_id, st_d,
                                    b_eerr.As<uint8_t>(), &derr);
                                if (brc != TENZZA_STRING_OK) return brc;
                                if ((derr & kNfaFlagCancel) != 0u ||
                                    tenzza::runtime::IsActiveThreadCancelled()) {
                                    return TENZZA_ERR_CANCELLED;
                                }
                                if ((derr & kNfaFlagLargeFsst) != 0u) {
                                    need_flat_fsst_out = true;
                                    return TENZZA_STRING_OK;
                                }
                                if ((derr & kNfaFlagUnsup) != 0u) {
                                    return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                                }
                                if ((derr & kNfaFlagOvf) != 0u) {
                                    return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
                                }
                                if (derr == 0u) return TENZZA_STRING_OK;
                            }
                        }
                    }
                }
            }
        }
    }

    // Standard FLAT VARCHAR 2-pass REPLACE.
    ScopedDeviceBuf b_offsets(device_id);
    ScopedDeviceBuf b_lengths(device_id);
    ScopedDeviceBuf b_valid(device_id);
    ScopedDeviceBuf b_data(device_id);
    if (!b_offsets.Alloc((rows + 1ULL) * sizeof(uint32_t)) ||
        !b_lengths.Alloc(rows * sizeof(uint32_t)) ||
        !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    const size_t scan_count = static_cast<size_t>(rows);
    size_t scan_temp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_temp,
                                                    static_cast<const uint32_t *>(nullptr),
                                                    static_cast<uint32_t *>(nullptr), scan_count,
                                                    nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, 1u, sizeof(NfaProgramDev)) ||
        !AddAligned(need, 1u, sizeof(NfaRewriteDev)) || !AddAligned(need, scan_temp, 1u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<NfaMeasureMeta>(1u);
    uint32_t *d_cancel = ba.Alloc<uint32_t>(1u);
    NfaProgramDev *d_prog = ba.Alloc<NfaProgramDev>(1u);
    NfaRewriteDev *d_rew = ba.Alloc<NfaRewriteDev>(1u);
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || !d_cancel || !d_prog || !d_rew || !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    auto *d_row_len = b_lengths.As<uint32_t>();
    auto *d_offsets = b_offsets.As<uint32_t>();
    auto *d_valid = b_valid.As<uint64_t>();

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
        HipFail(hipMemsetAsync(d_cancel, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(NfaProgramDev), hipMemcpyHostToDevice,
                               stream)) ||
        HipFail(hipMemcpyAsync(d_rew, &h_rew, sizeof(NfaRewriteDev), hipMemcpyHostToDevice,
                               stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    if (has_fsst) {
        NfaReplacePass1Kernel<true, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, d_rew, d_abort, rows, d_row_len, d_offsets, d_valid, d_meta->flags,
            &d_meta->total_bytes);
    } else {
        NfaReplacePass1Kernel<false, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, d_rew, d_abort, rows, d_row_len, d_offsets, d_valid, d_meta->flags,
            &d_meta->total_bytes);
    }

    size_t exec_temp = temp_alloc;
    auto *hm = reinterpret_cast<NfaMeasureMeta *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(d_temp, exec_temp, d_row_len, d_offsets + 1,
                                                    scan_count, stream)) ||
        HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    const uint8_t any_null = (hm->flags[0] != 0u) ? 1u : 0u;
    const uint32_t err_flags = hm->flags[1];
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);

    if ((err_flags & kNfaFlagCancel) != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
        return TENZZA_ERR_CANCELLED;
    }
    if ((err_flags & kNfaFlagLargeFsst) != 0u) {
        need_flat_fsst_out = true;
        return TENZZA_STRING_OK;
    }
    if ((err_flags & kNfaFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if ((err_flags & kNfaFlagOvf) != 0u || total_bytes > kMaxExtOutBytes) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (has_fsst) {
            NfaReplacePass2Kernel<true, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, d_rew, d_abort, d_offsets, d_row_len, rows, b_data.As<uint8_t>(),
                d_cancel);
        } else {
            NfaReplacePass2Kernel<false, MaxSlots, MaxThreads><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, d_rew, d_abort, d_offsets, d_row_len, rows, b_data.As<uint8_t>(),
                d_cancel);
        }
        auto *h_cancel = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_cancel, d_cancel, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if (*h_cancel != 0u || tenzza::runtime::IsActiveThreadCancelled()) {
            return TENZZA_ERR_CANCELLED;
        }
    }

    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_lengths.Release());
    if (any_null != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = rows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

int32_t DispatchNfaReplace(const ExtStrInputDev &src_dev,
                           const std::shared_ptr<GpuVarcharNativeCompCol> &vnative_opt,
                           const std::shared_ptr<GpuVarcharDictCol> &vdict_opt,
                           const NfaProgramDev &h_prog, const NfaRewriteDev &h_rew,
                           uint32_t replace_out_mode, uint64_t rows, TenzzaColumnView *dst_out,
                           int32_t device_id, bool &need_flat_fsst_out) {
    const uint32_t active = CountNfaActiveStatesHost(h_prog);
    if (h_rew.num_cap_pairs <= 1u) {
        return (active > 128u)
                   ? DispatchNfaReplaceTyped<2u, 256u>(src_dev, vnative_opt, vdict_opt, h_prog,
                                                       h_rew, replace_out_mode, rows, dst_out,
                                                       device_id, need_flat_fsst_out)
                   : DispatchNfaReplaceTyped<2u, 128u>(src_dev, vnative_opt, vdict_opt, h_prog,
                                                       h_rew, replace_out_mode, rows, dst_out,
                                                       device_id, need_flat_fsst_out);
    }
    if (h_rew.num_cap_pairs <= 4u) {
        return (active > 128u)
                   ? DispatchNfaReplaceTyped<8u, 256u>(src_dev, vnative_opt, vdict_opt, h_prog,
                                                       h_rew, replace_out_mode, rows, dst_out,
                                                       device_id, need_flat_fsst_out)
                   : DispatchNfaReplaceTyped<8u, 128u>(src_dev, vnative_opt, vdict_opt, h_prog,
                                                       h_rew, replace_out_mode, rows, dst_out,
                                                       device_id, need_flat_fsst_out);
    }
    return (active > 96u)
               ? DispatchNfaReplaceTyped<20u, 256u>(src_dev, vnative_opt, vdict_opt, h_prog, h_rew,
                                                    replace_out_mode, rows, dst_out, device_id,
                                                    need_flat_fsst_out)
               : DispatchNfaReplaceTyped<20u, 96u>(src_dev, vnative_opt, vdict_opt, h_prog, h_rew,
                                                   replace_out_mode, rows, dst_out, device_id,
                                                   need_flat_fsst_out);
}

} // namespace

int32_t EvalRegexNfaInternal(const TenzzaColumnView *src_col, const TenzzaRegexNfaSpec *spec,
                             uint64_t slice_row_offset, uint64_t slice_row_count,
                             uint32_t replace_out_mode, TenzzaColumnView *dst_out,
                             int32_t device_id) {
    if (!dst_out) return TENZZA_STRING_ERR_INVALID_ARG;
    if (!src_col || !spec) {
        ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    int32_t out_dtype = TENZZA_DTYPE_BOOL;
    if (spec->op_mode == TENZZA_REGEX_NFA_EXTRACT) {
        out_dtype = TENZZA_DTYPE_VARCHAR;
    } else if (spec->op_mode == TENZZA_REGEX_NFA_REPLACE) {
        out_dtype = (replace_out_mode == TENZZA_RXREP_OUT_VARCHAR) ? TENZZA_DTYPE_VARCHAR
                                                                   : TENZZA_DTYPE_I64;
    }
    ResetOutView(dst_out, out_dtype);

    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

    NfaProgramDev h_prog{};
    NfaRewriteDev h_rew{};
    const int32_t crc = CompileNfaSpecHost(*spec, h_prog, h_rew);
    if (crc != TENZZA_STRING_OK) return crc;
    if (!PostProcessNfaProgHost(*spec, h_prog)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;
    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative_opt;
    std::shared_ptr<GpuVarcharDictCol> vdict_opt;
    ExtStrInputDev src_dev{};
    const int32_t rrc = ResolveStringInput(*src_col, src_dev, pinned, &vnative_opt, &vdict_opt);
    if (rrc != TENZZA_STRING_OK) return rrc;
    uint64_t rows = 0ULL;
    const int32_t sl_rc = ApplySliceToExtStrInput(src_dev, slice_row_offset, slice_row_count, rows);
    if (sl_rc != TENZZA_STRING_OK) return sl_rc;
    if (rows == 0ULL) return TENZZA_STRING_OK;
    if (rows >= std::numeric_limits<size_t>::max() / sizeof(uint32_t)) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    const uint8_t empty_group_fast =
        (spec->op_mode == TENZZA_REGEX_NFA_EXTRACT &&
         static_cast<uint32_t>(spec->extract_group_idx) > h_prog.num_groups) ? 1u : 0u;
    auto run_once = [&](const ExtStrInputDev &cur_src,
                        const std::shared_ptr<GpuVarcharNativeCompCol> &cur_vn,
                        const std::shared_ptr<GpuVarcharDictCol> &cur_dict, bool &need_flat) -> int32_t {
        if (spec->op_mode == TENZZA_REGEX_NFA_MATCHES || spec->op_mode == TENZZA_REGEX_NFA_FULL_MATCH) {
            return DispatchNfaBool(cur_src, cur_vn, cur_dict, h_prog, rows, dst_out, device_id, need_flat);
        }
        if (spec->op_mode == TENZZA_REGEX_NFA_EXTRACT) {
            return DispatchNfaExtract(cur_src, cur_vn, cur_dict, h_prog, empty_group_fast, rows, dst_out, device_id, need_flat);
        }
        return DispatchNfaReplace(cur_src, cur_vn, cur_dict, h_prog, h_rew, replace_out_mode, rows, dst_out, device_id, need_flat);
    };
    bool need_flat_fsst = false;
    int32_t rc = run_once(src_dev, vnative_opt, vdict_opt, need_flat_fsst);
    if (rc == TENZZA_STRING_OK && need_flat_fsst) {
        OwnedFlatStr flat_tmp(device_id);
        const int32_t mrc = MaterializeFsstInputFlatGpu(src_dev, rows, flat_tmp, device_id);
        if (mrc != TENZZA_STRING_OK) return mrc;
        bool ignored = false;
        std::shared_ptr<GpuVarcharNativeCompCol> no_vn;
        std::shared_ptr<GpuVarcharDictCol> no_dict;
        rc = run_once(flat_tmp.dev, no_vn, no_dict, ignored);
    }
    return rc;
}

int32_t ValidateRegexNfaSpecHost(const TenzzaRegexNfaSpec &spec) {
    NfaProgramDev prog{};
    NfaRewriteDev rew{};
    const int32_t rc = CompileNfaSpecHost(spec, prog, rew);
    if (rc != TENZZA_STRING_OK) return rc;
    return PostProcessNfaProgHost(spec, prog) ? TENZZA_STRING_OK : TENZZA_STRING_ERR_UNSUPPORTED_OP;
}

} // namespace tenzza::string::nfa

extern "C" {

int32_t tenzza_string_regex_nfa_validate(const char *h_pattern, uint32_t pattern_len,
                                         const char *h_rewrite_or_null, uint32_t rewrite_len,
                                         const char *h_options_or_null, uint32_t options_len,
                                         uint8_t op_mode, int32_t group_idx) {
    TenzzaRegexNfaSpec spec{};
    spec.op_mode = op_mode; spec.extract_group_idx = group_idx;
    spec.pattern_len = pattern_len; spec.h_pattern = h_pattern;
    spec.h_rewrite_or_null = h_rewrite_or_null; spec.rewrite_len = rewrite_len;
    spec.options_len = options_len; spec.h_options_or_null = h_options_or_null;
    return tenzza::string::nfa::ValidateRegexNfaSpecHost(spec);
}

int32_t tenzza_string_regex_nfa_eval(const TenzzaColumnView *src_col,
                                     const TenzzaRegexNfaSpec *spec, TenzzaColumnView *dst_out,
                                     int32_t device_id) {
    return tenzza::string::nfa::EvalRegexNfaInternal(src_col, spec, 0ULL, 0ULL,
                                                     TENZZA_RXREP_OUT_VARCHAR, dst_out, device_id);
}

} // extern "C"
