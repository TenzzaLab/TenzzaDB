// SPDX-License-Identifier: Apache-2.0
// Extended General GPU String Operators (Zero LibTorch, CUDA & AMD ROCm HIP portable):
//   - tqex_string_concat_v1:        CONCAT, ||, CONCAT_WS (FLAT / VARCHAR_NATIVE_REF / VARCHAR_DICT_REF / scalar)
//   - tqex_string_replace_split_v1: REPLACE, SPLIT_PART (positive & negative indices, UTF-8 empty delim)
//   - tqex_string_regexp_v1:        Bounded Thompson-NFA & RE2-exact PikeVM (REGEXP_MATCHES / FULL_MATCH / EXTRACT)
//   - tqex_string_case_when_v1:     Generic multi-branch VARCHAR CASE WHEN (1..32+ branches, mixed encodings)

#include "string_engine/string_extended_ops_common.hpp"

namespace tqex_string_ext {
namespace {

// ---------------------------------------------------------------------------
// 1. CONCAT / || / CONCAT_WS Kernels
// ---------------------------------------------------------------------------

__global__ void ConcatMeasureKernel(const ExtStrInputDev *__restrict__ d_inputs,
                                    uint32_t num_inputs, uint8_t mode, uint32_t sep_len,
                                    uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                    uint32_t *__restrict__ dst_lengths,
                                    uint64_t *__restrict__ dst_valid,
                                    uint32_t *__restrict__ d_flags,
                                    unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_row_len[row_count] = 0u;

    uint32_t l_null = 0u;
    uint32_t l_ovf = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            if (mode == 1u) {
                // a || b || ...: NULL if any input is NULL
                bool all_valid = true;
                bool row_ovf = false;
                uint64_t sum = 0ULL;
                for (uint32_t i = 0u; i < num_inputs; ++i) {
                    uint64_t l = 0ULL;
                    if (!MeasureExtStrRowLenDev(d_inputs[i], row, l)) {
                        all_valid = false;
                        break;
                    }
                    if (l > kMaxU32 || sum > kMaxU32 - l) {
                        row_ovf = true;
                    } else {
                        sum += l;
                    }
                }
                if (!all_valid) {
                    l_null = 1u;
                    vf = 0u;
                    out_len = 0u;
                } else {
                    vf = 1u;
                    if (row_ovf || sum > kMaxU32) {
                        l_ovf = 1u;
                        out_len = 0u;
                    } else {
                        out_len = static_cast<uint32_t>(sum);
                    }
                }
            } else if (mode == 0u) {
                // CONCAT: NULLs skipped, output never NULL
                vf = 1u;
                bool row_ovf = false;
                uint64_t sum = 0ULL;
                for (uint32_t i = 0u; i < num_inputs; ++i) {
                    uint64_t l = 0ULL;
                    if (MeasureExtStrRowLenDev(d_inputs[i], row, l)) {
                        if (l > kMaxU32 || sum > kMaxU32 - l) {
                            row_ovf = true;
                        } else {
                            sum += l;
                        }
                    }
                }
                if (row_ovf || sum > kMaxU32) {
                    l_ovf = 1u;
                    out_len = 0u;
                } else {
                    out_len = static_cast<uint32_t>(sum);
                }
            } else {
                // CONCAT_WS with non-NULL sep: join non-NULL args with sep; never NULL
                vf = 1u;
                bool row_ovf = false;
                uint64_t sum = 0ULL;
                uint32_t nn = 0u;
                for (uint32_t i = 0u; i < num_inputs; ++i) {
                    uint64_t l = 0ULL;
                    if (MeasureExtStrRowLenDev(d_inputs[i], row, l)) {
                        if (l > kMaxU32 || sum > kMaxU32 - l) {
                            row_ovf = true;
                        } else {
                            sum += l;
                        }
                        ++nn;
                    }
                }
                if (nn > 1u) {
                    const uint64_t sep_tot =
                        static_cast<uint64_t>(nn - 1u) * static_cast<uint64_t>(sep_len);
                    if (sep_tot > kMaxU32 || sum > kMaxU32 - sep_tot) {
                        row_ovf = true;
                    } else {
                        sum += sep_tot;
                    }
                }
                if (row_ovf || sum > kMaxU32) {
                    l_ovf = 1u;
                    out_len = 0u;
                } else {
                    out_len = static_cast<uint32_t>(sum);
                }
            }
            d_row_len[row] = out_len;
            dst_lengths[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_ovf) atomicOr(&d_flags[1], 1u);
}

__global__ void ConcatCopyKernel(const ExtStrInputDev *__restrict__ d_inputs, uint32_t num_inputs,
                                 uint8_t mode, const uint8_t *__restrict__ d_sep, uint32_t sep_len,
                                 const uint32_t *__restrict__ dst_offsets,
                                 const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                 uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t total = d_row_len[row];
        if (total == 0u) continue;
        uint8_t *dp = dst_chars + dst_offsets[row];
        bool written_any = false;
        for (uint32_t i = 0u; i < num_inputs; ++i) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanDev(d_inputs[i], row, sp)) continue;
            if (mode == 2u && written_any && sep_len > 0u) {
                CopyBytesSimple(dp, d_sep, sep_len);
                dp += sep_len;
            }
            dp += CopyExtStrRowSpanDev(sp, dp);
            written_any = true;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. REPLACE and SPLIT_PART Kernels (Raw + Inline Streaming FSST)
// ---------------------------------------------------------------------------

template <bool AllowLargeBuf>
__global__ void ReplaceMeasureKernel(ExtStrInputDev src, const uint8_t *__restrict__ d_from,
                                     uint32_t from_len, uint32_t to_len, uint64_t row_count,
                                     uint32_t *__restrict__ d_row_len,
                                     uint32_t *__restrict__ dst_lengths,
                                     uint64_t *__restrict__ dst_valid,
                                     uint32_t *__restrict__ d_flags,
                                     unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_row_len[row_count] = 0u;

    uint32_t l_null = 0u, l_ovf = 0u, l_unsup = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanDev(src, row, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                bool unsup = false;
                if (!MeasureReplaceRowDev<AllowLargeBuf>(sp, d_from, from_len, to_len, out_len,
                                                         unsup)) {
                    l_ovf = 1u;
                    out_len = 0u;
                } else if (unsup) {
                    l_unsup = 1u;
                    out_len = 0u;
                }
            }
            d_row_len[row] = out_len;
            dst_lengths[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_ovf) atomicOr(&d_flags[1], kExtFlagOvf);
    if (l_unsup) atomicOr(&d_flags[1], kExtFlagUnsup);
}

template <bool AllowLargeBuf>
__global__ void ReplaceCopyKernel(ExtStrInputDev src, const uint8_t *__restrict__ d_from,
                                  uint32_t from_len, const uint8_t *__restrict__ d_to,
                                  uint32_t to_len, const uint32_t *__restrict__ dst_offsets,
                                  const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                  uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        if (d_row_len[row] == 0u) continue;
        ExtStrRowRawOrFsst sp{};
        if (!ReadExtStrRowSpanDev(src, row, sp)) continue;
        CopyReplaceRowDev<AllowLargeBuf>(dst_chars + dst_offsets[row], sp, d_from, from_len, d_to,
                                         to_len);
    }
}

template <bool AllowLargeBuf>
__global__ void SplitPartMeasureKernel(ExtStrInputDev src, const uint8_t *__restrict__ d_delim,
                                       uint32_t delim_len, int64_t part_idx, uint64_t row_count,
                                       uint32_t *__restrict__ d_rel_off,
                                       uint32_t *__restrict__ d_row_len,
                                       uint32_t *__restrict__ dst_lengths,
                                       uint64_t *__restrict__ dst_valid,
                                       uint32_t *__restrict__ d_flags,
                                       unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_row_len[row_count] = 0u;

    uint32_t l_null = 0u, l_ovf = 0u, l_unsup = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel = 0u, out_len = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanDev(src, row, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                bool unsup = false;
                bool ovf = false;
                ComputeSplitPartRowDev<AllowLargeBuf>(sp, d_delim, delim_len, part_idx, rel,
                                                      out_len, unsup, ovf);
                if (ovf) {
                    l_ovf = 1u;
                    rel = 0u;
                    out_len = 0u;
                } else if (unsup) {
                    l_unsup = 1u;
                    rel = 0u;
                    out_len = 0u;
                }
            }
            d_rel_off[row] = rel;
            d_row_len[row] = out_len;
            dst_lengths[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_ovf) atomicOr(&d_flags[1], kExtFlagOvf);
    if (l_unsup) atomicOr(&d_flags[1], kExtFlagUnsup);
}

__global__ void SliceCopyFromInputKernel(ExtStrInputDev src,
                                         const uint32_t *__restrict__ d_rel_off,
                                         const uint32_t *__restrict__ dst_offsets,
                                         const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                         uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t len = d_row_len[row];
        if (len == 0u) continue;
        CopyExtStrRowSliceDev(src, row, d_rel_off[row], len, dst_chars + dst_offsets[row]);
    }
}

// ---------------------------------------------------------------------------
// 3. Bounded Thompson-NFA & RE2-Exact PikeVM Regex Compiler + GPU Kernels
// ---------------------------------------------------------------------------

constexpr uint32_t kRegexMaxStates = 128u;
constexpr uint32_t kRegexMaxClasses = 32u;
constexpr uint32_t kRegexMaxPikeThreads = 64u;
constexpr uint32_t kRegexMaxGroups = 9u;
constexpr uint32_t kRegexMaxRepeatBound = 32u;
constexpr uint32_t kRegexNoCap = 0xFFFFFFFFu;

enum RegexOp : uint8_t {
    RX_CHAR = 0u,
    RX_UTF8_LIT = 1u,
    RX_ANY = 2u,
    RX_CLASS = 3u,
    RX_ANCHOR_START = 4u,
    RX_ANCHOR_END = 5u,
    RX_SPLIT = 6u,
    RX_JMP = 7u,
    RX_SAVE = 8u,
    RX_MATCH = 9u,
};

struct RegexInst {
    uint8_t op = RX_MATCH;
    uint8_t out1 = 0u;
    uint8_t out2 = 0u;
    uint8_t slot = 0u;
    uint32_t arg = 0u; // byte literal, UTF-8 cp, or class index
};

struct RegexCharClass {
    uint64_t lo = 0ULL; // ASCII 0..63
    uint64_t hi = 0ULL; // ASCII 64..127
    uint8_t match_non_ascii = 0u;
    uint8_t _pad[7]{};
};

struct RegexProgramDev {
    uint32_t num_insts = 0u;
    uint32_t num_classes = 0u;
    uint32_t start_pc = 0u;
    uint32_t accept_pc = 0u;
    uint32_t num_groups = 0u;
    uint8_t case_insensitive = 0u;
    uint8_t dotall = 0u;
    uint8_t anchored_start = 0u;
    uint8_t full_match = 0u;
    RegexInst insts[kRegexMaxStates]{};
    RegexCharClass classes[kRegexMaxClasses]{};
};

__host__ __device__ __forceinline__ uint8_t RxAsciiLower(uint8_t c) {
    return (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(c | 0x20u)
               : c;
}

inline void ClassSetBit(RegexCharClass &cc, uint8_t c, bool ci) {
    auto set1 = [&](uint8_t b) {
        if (b < 64u) cc.lo |= (1ULL << b);
        else if (b < 128u) cc.hi |= (1ULL << (b - 64u));
    };
    set1(c);
    if (ci) {
        if (c >= 'a' && c <= 'z') set1(static_cast<uint8_t>(c ^ 0x20u));
        else if (c >= 'A' && c <= 'Z') set1(static_cast<uint8_t>(c | 0x20u));
    }
}

inline void ClassSetRange(RegexCharClass &cc, uint8_t a, uint8_t b, bool ci) {
    for (uint32_t c = a; c <= b; ++c) ClassSetBit(cc, static_cast<uint8_t>(c), ci);
}

inline void ClassAddPredef(RegexCharClass &cc, char esc) {
    RegexCharClass tmp{};
    if (esc == 'd' || esc == 'D') {
        ClassSetRange(tmp, '0', '9', false);
    } else if (esc == 'w' || esc == 'W') {
        ClassSetRange(tmp, '0', '9', false);
        ClassSetRange(tmp, 'A', 'Z', false);
        ClassSetRange(tmp, 'a', 'z', false);
        ClassSetBit(tmp, '_', false);
    } else if (esc == 's' || esc == 'S') {
        // Exact RE2 / DuckDB 1.3.0 \s: \t, \n, \f, \r, ' ' (excludes \v).
        ClassSetBit(tmp, '\t', false);
        ClassSetBit(tmp, '\n', false);
        ClassSetBit(tmp, '\f', false);
        ClassSetBit(tmp, '\r', false);
        ClassSetBit(tmp, ' ', false);
    }
    if (esc == 'D' || esc == 'W' || esc == 'S') {
        cc.lo |= ~tmp.lo;
        cc.hi |= ~tmp.hi;
        cc.match_non_ascii = 1u;
    } else {
        cc.lo |= tmp.lo;
        cc.hi |= tmp.hi;
    }
}

class RegexHostCompiler {
public:
    RegexHostCompiler(const uint8_t *pat, uint32_t len, bool ci, bool dotall, bool extract_mode,
                      int32_t target_group, RegexProgramDev &out)
        : pat_(pat),
          len_(len),
          ci_(ci),
          dotall_(dotall),
          extract_(extract_mode),
          target_group_(target_group),
          prog_(out) {}

    bool Compile() {
        prog_ = RegexProgramDev{};
        prog_.case_insensitive = ci_ ? 1u : 0u;
        prog_.dotall = dotall_ ? 1u : 0u;

        // Fail closed on non-ASCII bytes in pattern when case-insensitive 'i' is requested.
        if (ci_) {
            for (uint32_t i = 0u; i < len_; ++i) {
                if (pat_[i] >= 0x80u) return false;
            }
        }

        uint8_t save0 = 0u;
        const bool wrap_g0 = extract_ && (target_group_ == 0);
        if (wrap_g0) {
            if (!Emit(RegexInst{RX_SAVE, 0u, 0u, 0u, 0u}, save0)) return false;
        }

        Frag body{};
        if (!ParseAlt(body)) return false;
        if (pos_ != len_) return false;

        uint8_t end_pc = 0u;
        if (wrap_g0) {
            uint8_t save1 = 0u;
            if (!Emit(RegexInst{RX_SAVE, 0u, 0u, 1u, 0u}, save1)) return false;
            if (!Emit(RegexInst{RX_MATCH, 0u, 0u, 0u, 0u}, end_pc)) return false;
            prog_.insts[save1].out1 = end_pc;
            Patch(body.outs, save1);
            prog_.insts[save0].out1 = body.start;
            prog_.start_pc = save0;
        } else {
            if (!Emit(RegexInst{RX_MATCH, 0u, 0u, 0u, 0u}, end_pc)) return false;
            Patch(body.outs, end_pc);
            prog_.start_pc = body.start;
        }
        prog_.accept_pc = end_pc;
        prog_.num_groups = group_counter_;

        // Count consuming + match states for PikeVM bounded thread-list guarantee.
        if (extract_) {
            uint32_t active_cap = 0u;
            for (uint32_t i = 0u; i < prog_.num_insts; ++i) {
                const uint8_t op = prog_.insts[i].op;
                if (op == RX_CHAR || op == RX_UTF8_LIT || op == RX_ANY || op == RX_CLASS ||
                    op == RX_MATCH) {
                    ++active_cap;
                }
            }
            if (active_cap > kRegexMaxPikeThreads) return false;
        }

        // Detect top-level unconditional start anchor '^' for unanchored boolean fast path.
        prog_.anchored_start = (!extract_ && prog_.insts[prog_.start_pc].op == RX_ANCHOR_START)
                                   ? 1u
                                   : 0u;
        return true;
    }

private:
    struct OutRef {
        uint8_t pc;
        uint8_t is_out2;
    };
    struct OutList {
        OutRef items[kRegexMaxStates * 2u]{};
        uint32_t count = 0u;
        void Clear() { count = 0u; }
        bool Push(uint8_t pc, uint8_t is_out2) {
            if (count >= kRegexMaxStates * 2u) return false;
            items[count++] = OutRef{pc, is_out2};
            return true;
        }
        bool Append(const OutList &other) {
            if (count + other.count > kRegexMaxStates * 2u) return false;
            for (uint32_t i = 0u; i < other.count; ++i) items[count++] = other.items[i];
            return true;
        }
    };
    struct Frag {
        uint8_t start = 0u;
        uint32_t inst_lo = 0u;
        uint32_t inst_hi = 0u;
        OutList outs{};
    };

    static Frag MakeSingleFrag(uint8_t pc, uint32_t lo, uint32_t hi, uint8_t out_pc,
                               uint8_t is_out2) {
        Frag f{};
        f.start = pc;
        f.inst_lo = lo;
        f.inst_hi = hi;
        f.outs.Push(out_pc, is_out2);
        return f;
    }

    const uint8_t *pat_;
    uint32_t len_;
    uint32_t pos_ = 0u;
    uint32_t depth_ = 0u;
    uint32_t group_counter_ = 0u;
    bool ci_;
    bool dotall_;
    bool extract_;
    int32_t target_group_;
    RegexProgramDev &prog_;

    bool Emit(const RegexInst &inst, uint8_t &pc_out) {
        if (prog_.num_insts >= kRegexMaxStates) return false;
        pc_out = static_cast<uint8_t>(prog_.num_insts);
        prog_.insts[prog_.num_insts++] = inst;
        return true;
    }

    bool AddClass(const RegexCharClass &cc, uint32_t &idx_out) {
        if (prog_.num_classes >= kRegexMaxClasses) return false;
        idx_out = prog_.num_classes;
        prog_.classes[prog_.num_classes++] = cc;
        return true;
    }

    void Patch(const OutList &outs, uint8_t target) {
        for (uint32_t i = 0u; i < outs.count; ++i) {
            const OutRef &o = outs.items[i];
            if (o.is_out2) prog_.insts[o.pc].out2 = target;
            else prog_.insts[o.pc].out1 = target;
        }
    }

    bool CloneFrag(const Frag &src, Frag &dst) {
        const uint32_t cnt = src.inst_hi - src.inst_lo;
        if (cnt == 0u || prog_.num_insts + cnt > kRegexMaxStates) return false;
        const uint32_t new_lo = prog_.num_insts;
        const int32_t delta = static_cast<int32_t>(new_lo) - static_cast<int32_t>(src.inst_lo);
        for (uint32_t i = 0u; i < cnt; ++i) {
            RegexInst inst = prog_.insts[src.inst_lo + i];
            auto shift = [&](uint8_t &target) {
                if (target >= src.inst_lo && target < src.inst_hi) {
                    target = static_cast<uint8_t>(static_cast<int32_t>(target) + delta);
                }
            };
            if (inst.op == RX_CHAR || inst.op == RX_UTF8_LIT || inst.op == RX_ANY ||
                inst.op == RX_CLASS || inst.op == RX_ANCHOR_START || inst.op == RX_ANCHOR_END ||
                inst.op == RX_JMP || inst.op == RX_SAVE) {
                shift(inst.out1);
            } else if (inst.op == RX_SPLIT) {
                shift(inst.out1);
                shift(inst.out2);
            }
            prog_.insts[prog_.num_insts++] = inst;
        }
        dst.start = static_cast<uint8_t>(static_cast<int32_t>(src.start) + delta);
        dst.inst_lo = new_lo;
        dst.inst_hi = prog_.num_insts;
        dst.outs.Clear();
        for (uint32_t i = 0u; i < src.outs.count; ++i) {
            const OutRef &o = src.outs.items[i];
            const uint8_t npc = static_cast<uint8_t>(static_cast<int32_t>(o.pc) + delta);
            if (!dst.outs.Push(npc, o.is_out2)) return false;
            if (o.is_out2) prog_.insts[npc].out2 = 0u;
            else prog_.insts[npc].out1 = 0u;
        }
        return true;
    }

    bool ParseAlt(Frag &out) {
        if (++depth_ > 32u) return false;
        Frag lhs{};
        if (!ParseConcat(lhs)) return false;
        while (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('|')) {
            ++pos_;
            Frag rhs{};
            if (!ParseConcat(rhs)) return false;
            uint8_t sp = 0u;
            if (!Emit(RegexInst{RX_SPLIT, lhs.start, rhs.start, 0u, 0u}, sp)) return false;
            Frag combined{};
            combined.start = sp;
            combined.inst_lo = lhs.inst_lo;
            combined.inst_hi = prog_.num_insts;
            combined.outs = lhs.outs;
            if (!combined.outs.Append(rhs.outs)) return false;
            lhs = combined;
        }
        --depth_;
        out = lhs;
        return true;
    }

    bool ParseConcat(Frag &out) {
        bool has_any = false;
        Frag acc{};
        while (pos_ < len_) {
            const uint8_t ch = pat_[pos_];
            if (ch == static_cast<uint8_t>('|') || ch == static_cast<uint8_t>(')')) break;
            Frag item{};
            if (!ParseQuantified(item)) return false;
            if (!has_any) {
                acc = item;
                has_any = true;
            } else {
                Patch(acc.outs, item.start);
                acc.outs = item.outs;
                acc.inst_hi = item.inst_hi;
            }
        }
        if (!has_any) {
            uint8_t j = 0u;
            const uint32_t lo = prog_.num_insts;
            if (!Emit(RegexInst{RX_JMP, 0u, 0u, 0u, 0u}, j)) return false;
            out = MakeSingleFrag(j, lo, prog_.num_insts, j, 0u);
            return true;
        }
        out = acc;
        return true;
    }

    bool ParseQuantified(Frag &out) {
        Frag atom{};
        if (!ParseAtom(atom)) return false;
        if (pos_ >= len_) {
            out = atom;
            return true;
        }
        const uint8_t q = pat_[pos_];
        if (q == static_cast<uint8_t>('*') || q == static_cast<uint8_t>('+') ||
            q == static_cast<uint8_t>('?')) {
            ++pos_;
            bool lazy = false;
            if (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('?')) {
                lazy = true;
                ++pos_;
            }
            if (pos_ < len_ &&
                (pat_[pos_] == static_cast<uint8_t>('*') ||
                 pat_[pos_] == static_cast<uint8_t>('+') ||
                 pat_[pos_] == static_cast<uint8_t>('?') ||
                 pat_[pos_] == static_cast<uint8_t>('{'))) {
                return false;
            }
            uint8_t sp = 0u;
            if (q == static_cast<uint8_t>('*')) {
                if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
                Patch(atom.outs, sp);
                if (!lazy) {
                    prog_.insts[sp].out1 = atom.start;
                    out = MakeSingleFrag(sp, atom.inst_lo, prog_.num_insts, sp, 1u);
                } else {
                    prog_.insts[sp].out2 = atom.start;
                    out = MakeSingleFrag(sp, atom.inst_lo, prog_.num_insts, sp, 0u);
                }
                return true;
            }
            if (q == static_cast<uint8_t>('+')) {
                if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
                Patch(atom.outs, sp);
                if (!lazy) {
                    prog_.insts[sp].out1 = atom.start;
                    out = MakeSingleFrag(atom.start, atom.inst_lo, prog_.num_insts, sp, 1u);
                } else {
                    prog_.insts[sp].out2 = atom.start;
                    out = MakeSingleFrag(atom.start, atom.inst_lo, prog_.num_insts, sp, 0u);
                }
                return true;
            }
            // '?'
            if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
            out.start = sp;
            out.inst_lo = atom.inst_lo;
            out.inst_hi = prog_.num_insts;
            out.outs = atom.outs;
            if (!lazy) {
                prog_.insts[sp].out1 = atom.start;
                if (!out.outs.Push(sp, 1u)) return false;
            } else {
                prog_.insts[sp].out2 = atom.start;
                if (!out.outs.Push(sp, 0u)) return false;
            }
            return true;
        }
        if (q == static_cast<uint8_t>('{')) {
            ++pos_;
            uint32_t m = 0u, n = 0u;
            bool has_m = false, has_comma = false, has_n = false;
            while (pos_ < len_ && pat_[pos_] >= '0' && pat_[pos_] <= '9') {
                has_m = true;
                m = m * 10u + static_cast<uint32_t>(pat_[pos_] - '0');
                if (m > kRegexMaxRepeatBound) return false;
                ++pos_;
            }
            if (!has_m) return false;
            if (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>(',')) {
                has_comma = true;
                ++pos_;
                while (pos_ < len_ && pat_[pos_] >= '0' && pat_[pos_] <= '9') {
                    has_n = true;
                    n = n * 10u + static_cast<uint32_t>(pat_[pos_] - '0');
                    if (n > kRegexMaxRepeatBound) return false;
                    ++pos_;
                }
            }
            if (pos_ >= len_ || pat_[pos_] != static_cast<uint8_t>('}')) return false;
            ++pos_;
            bool lazy = false;
            if (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('?')) {
                lazy = true;
                ++pos_;
            }
            if (pos_ < len_ &&
                (pat_[pos_] == static_cast<uint8_t>('*') ||
                 pat_[pos_] == static_cast<uint8_t>('+') ||
                 pat_[pos_] == static_cast<uint8_t>('?') ||
                 pat_[pos_] == static_cast<uint8_t>('{'))) {
                return false;
            }
            if (!has_comma) n = m;
            if (has_comma && has_n && n < m) return false;
            if (m == 0u && has_comma && has_n && n == 0u) {
                uint8_t j = 0u;
                const uint32_t lo = prog_.num_insts;
                if (!Emit(RegexInst{RX_JMP, 0u, 0u, 0u, 0u}, j)) return false;
                out = MakeSingleFrag(j, lo, prog_.num_insts, j, 0u);
                return true;
            }
            const Frag proto = atom;
            bool started = false;
            Frag acc{};
            auto append_frag = [&](const Frag &f) {
                if (!started) {
                    acc = f;
                    started = true;
                } else {
                    Patch(acc.outs, f.start);
                    acc.outs = f.outs;
                    acc.inst_hi = f.inst_hi;
                }
            };
            for (uint32_t i = 0u; i < m; ++i) {
                if (i == 0u) {
                    append_frag(atom);
                } else {
                    Frag c{};
                    if (!CloneFrag(proto, c)) return false;
                    append_frag(c);
                }
            }
            if (has_comma && !has_n) {
                Frag tail{};
                if (m == 0u) {
                    tail = atom;
                } else if (!CloneFrag(proto, tail)) {
                    return false;
                }
                uint8_t sp = 0u;
                if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
                Patch(tail.outs, sp);
                Frag star{};
                if (!lazy) {
                    prog_.insts[sp].out1 = tail.start;
                    star = MakeSingleFrag(sp, tail.inst_lo, prog_.num_insts, sp, 1u);
                } else {
                    prog_.insts[sp].out2 = tail.start;
                    star = MakeSingleFrag(sp, tail.inst_lo, prog_.num_insts, sp, 0u);
                }
                append_frag(star);
            } else if (has_comma && has_n) {
                for (uint32_t i = m; i < n; ++i) {
                    Frag opt_body{};
                    if (m == 0u && i == 0u) {
                        opt_body = atom;
                    } else if (!CloneFrag(proto, opt_body)) {
                        return false;
                    }
                    uint8_t sp = 0u;
                    if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
                    Frag opt{};
                    opt.start = sp;
                    opt.inst_lo = opt_body.inst_lo;
                    opt.inst_hi = prog_.num_insts;
                    opt.outs = opt_body.outs;
                    if (!lazy) {
                        prog_.insts[sp].out1 = opt_body.start;
                        if (!opt.outs.Push(sp, 1u)) return false;
                    } else {
                        prog_.insts[sp].out2 = opt_body.start;
                        if (!opt.outs.Push(sp, 0u)) return false;
                    }
                    append_frag(opt);
                }
            }
            out = acc;
            return true;
        }
        out = atom;
        return true;
    }

    bool ParseAtom(Frag &out) {
        if (pos_ >= len_) return false;
        const uint8_t ch = pat_[pos_];
        const uint32_t lo = prog_.num_insts;
        if (ch == static_cast<uint8_t>('*') || ch == static_cast<uint8_t>('+') ||
            ch == static_cast<uint8_t>('?') || ch == static_cast<uint8_t>('{') ||
            ch == static_cast<uint8_t>(')') || ch == static_cast<uint8_t>('|')) {
            return false;
        }
        if (ch == static_cast<uint8_t>('(')) {
            ++pos_;
            bool capturing = true;
            if (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('?')) {
                if (pos_ + 1u < len_ && pat_[pos_ + 1u] == static_cast<uint8_t>(':')) {
                    capturing = false;
                    pos_ += 2u;
                } else {
                    return false;
                }
            }
            uint32_t gid = 0u;
            bool emit_save = false;
            if (capturing) {
                ++group_counter_;
                if (group_counter_ > kRegexMaxGroups) return false;
                gid = group_counter_;
                emit_save = extract_ && (static_cast<int32_t>(gid) == target_group_);
            }
            uint8_t s0 = 0u;
            if (emit_save && !Emit(RegexInst{RX_SAVE, 0u, 0u, 0u, 0u}, s0)) return false;
            Frag inner{};
            if (!ParseAlt(inner)) return false;
            if (pos_ >= len_ || pat_[pos_] != static_cast<uint8_t>(')')) return false;
            ++pos_;
            if (emit_save) {
                uint8_t s1 = 0u;
                if (!Emit(RegexInst{RX_SAVE, 0u, 0u, 1u, 0u}, s1)) return false;
                prog_.insts[s0].out1 = inner.start;
                Patch(inner.outs, s1);
                out = MakeSingleFrag(s0, lo, prog_.num_insts, s1, 0u);
            } else {
                out = inner;
                out.inst_lo = lo;
            }
            return true;
        }
        if (ch == static_cast<uint8_t>('[')) {
            return ParseCharClass(out);
        }
        if (ch == static_cast<uint8_t>('^')) {
            ++pos_;
            uint8_t pc = 0u;
            if (!Emit(RegexInst{RX_ANCHOR_START, 0u, 0u, 0u, 0u}, pc)) return false;
            out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
            return true;
        }
        if (ch == static_cast<uint8_t>('$')) {
            ++pos_;
            uint8_t pc = 0u;
            if (!Emit(RegexInst{RX_ANCHOR_END, 0u, 0u, 0u, 0u}, pc)) return false;
            out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
            return true;
        }
        if (ch == static_cast<uint8_t>('.')) {
            ++pos_;
            uint8_t pc = 0u;
            if (!Emit(RegexInst{RX_ANY, 0u, 0u, 0u, 0u}, pc)) return false;
            out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
            return true;
        }
        if (ch == static_cast<uint8_t>('\\')) {
            ++pos_;
            if (pos_ >= len_) return false;
            const uint8_t esc = pat_[pos_++];
            if (esc == 'd' || esc == 'D' || esc == 'w' || esc == 'W' || esc == 's' || esc == 'S') {
                RegexCharClass cc{};
                ClassAddPredef(cc, static_cast<char>(esc));
                uint32_t cidx = 0u;
                if (!AddClass(cc, cidx)) return false;
                uint8_t pc = 0u;
                if (!Emit(RegexInst{RX_CLASS, 0u, 0u, 0u, cidx}, pc)) return false;
                out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
                return true;
            }
            uint8_t lit = 0u;
            if (esc == 'n') lit = '\n';
            else if (esc == 'r') lit = '\r';
            else if (esc == 't') lit = '\t';
            else if (esc == 'f') lit = '\f';
            else if (esc == 'v') lit = '\v';
            else if (esc >= 0x20u && esc < 0x7Fu &&
                     !((esc >= '0' && esc <= '9') || (esc >= 'A' && esc <= 'Z') ||
                       (esc >= 'a' && esc <= 'z'))) {
                lit = esc;
            } else {
                return false;
            }
            uint8_t pc = 0u;
            const uint8_t eff = ci_ ? RxAsciiLower(lit) : lit;
            if (!Emit(RegexInst{RX_CHAR, 0u, 0u, 0u, static_cast<uint32_t>(eff)}, pc)) return false;
            out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
            return true;
        }
        if (ch < 0x80u) {
            ++pos_;
            uint8_t pc = 0u;
            const uint8_t eff = ci_ ? RxAsciiLower(ch) : ch;
            if (!Emit(RegexInst{RX_CHAR, 0u, 0u, 0u, static_cast<uint32_t>(eff)}, pc)) return false;
            out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
            return true;
        }
        uint32_t cp = 0u;
        const uint32_t step = tqex_utf8_case::DecodeUtf8CodepointForward(pat_ + pos_, len_ - pos_, cp);
        if (step < 2u) return false;
        pos_ += step;
        uint8_t pc = 0u;
        if (!Emit(RegexInst{RX_UTF8_LIT, 0u, 0u, 0u, cp}, pc)) return false;
        out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
        return true;
    }

    bool ReadClassChar(uint8_t &out_ch, bool &is_predef, char &predef_ch) {
        is_predef = false;
        predef_ch = 0;
        if (pos_ >= len_) return false;
        const uint8_t c = pat_[pos_++];
        if (c >= 0x80u) return false; // Fail closed on non-ASCII inside [...]
        if (c != static_cast<uint8_t>('\\')) {
            out_ch = c;
            return true;
        }
        if (pos_ >= len_) return false;
        const uint8_t esc = pat_[pos_++];
        if (esc == 'd' || esc == 'D' || esc == 'w' || esc == 'W' || esc == 's' || esc == 'S') {
            is_predef = true;
            predef_ch = static_cast<char>(esc);
            return true;
        }
        if (esc == 'n') { out_ch = '\n'; return true; }
        if (esc == 'r') { out_ch = '\r'; return true; }
        if (esc == 't') { out_ch = '\t'; return true; }
        if (esc == 'f') { out_ch = '\f'; return true; }
        if (esc == 'v') { out_ch = '\v'; return true; }
        if (esc >= 0x20u && esc < 0x7Fu &&
            !((esc >= '0' && esc <= '9') || (esc >= 'A' && esc <= 'Z') ||
              (esc >= 'a' && esc <= 'z'))) {
            out_ch = esc;
            return true;
        }
        return false;
    }

    bool ParseCharClass(Frag &out) {
        const uint32_t lo = prog_.num_insts;
        ++pos_; // consume '['
        if (pos_ >= len_) return false;
        bool negated = false;
        if (pat_[pos_] == static_cast<uint8_t>('^')) {
            negated = true;
            ++pos_;
        }
        RegexCharClass cc{};
        bool first = true;
        bool closed = false;
        while (pos_ < len_) {
            if (!first && pat_[pos_] == static_cast<uint8_t>(']')) {
                ++pos_;
                closed = true;
                break;
            }
            // Reject POSIX classes [:alpha:]
            if (pat_[pos_] == static_cast<uint8_t>('[') && pos_ + 1u < len_ &&
                pat_[pos_ + 1u] == static_cast<uint8_t>(':')) {
                return false;
            }
            first = false;
            uint8_t c1 = 0u;
            bool p1 = false;
            char pc1 = 0;
            if (!ReadClassChar(c1, p1, pc1)) return false;
            if (p1) {
                if (pos_ + 1u < len_ && pat_[pos_] == static_cast<uint8_t>('-') &&
                    pat_[pos_ + 1u] != static_cast<uint8_t>(']')) {
                    return false;
                }
                ClassAddPredef(cc, pc1);
                continue;
            }
            if (pos_ + 1u < len_ && pat_[pos_] == static_cast<uint8_t>('-') &&
                pat_[pos_ + 1u] != static_cast<uint8_t>(']')) {
                ++pos_; // consume '-'
                uint8_t c2 = 0u;
                bool p2 = false;
                char pc2 = 0;
                if (!ReadClassChar(c2, p2, pc2)) return false;
                if (p2 || c2 < c1) return false;
                ClassSetRange(cc, c1, c2, ci_);
            } else {
                ClassSetBit(cc, c1, ci_);
            }
        }
        if (!closed) return false;
        if (negated) {
            cc.lo = ~cc.lo;
            cc.hi = ~cc.hi;
            cc.match_non_ascii = static_cast<uint8_t>(cc.match_non_ascii ^ 1u);
        }
        uint32_t cidx = 0u;
        if (!AddClass(cc, cidx)) return false;
        uint8_t pc = 0u;
        if (!Emit(RegexInst{RX_CLASS, 0u, 0u, 0u, cidx}, pc)) return false;
        out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
        return true;
    }
};

__device__ __forceinline__ void BitsetSet(uint64_t &lo, uint64_t &hi, uint32_t b) {
    if (b < 64u) lo |= (1ULL << b);
    else hi |= (1ULL << (b - 64u));
}

__device__ __forceinline__ bool BitsetTest(uint64_t lo, uint64_t hi, uint32_t b) {
    return (b < 64u) ? (((lo >> b) & 1ULL) != 0ULL) : (((hi >> (b - 64u)) & 1ULL) != 0ULL);
}

__device__ __forceinline__ bool InstMatchesCp(const RegexProgramDev &prog, const RegexInst &inst,
                                              uint32_t cp, bool valid_utf8) {
    if (inst.op == RX_CHAR) {
        if (cp >= 128u) return false;
        const uint8_t b = prog.case_insensitive ? RxAsciiLower(static_cast<uint8_t>(cp))
                                                : static_cast<uint8_t>(cp);
        return static_cast<uint32_t>(b) == inst.arg;
    }
    if (inst.op == RX_UTF8_LIT) {
        return valid_utf8 && cp == inst.arg;
    }
    if (inst.op == RX_ANY) {
        if (!valid_utf8) return false;
        return (prog.dotall != 0u) ? true : (cp != static_cast<uint32_t>('\n'));
    }
    if (inst.op == RX_CLASS) {
        if (!valid_utf8) return false;
        const RegexCharClass &cc = prog.classes[inst.arg];
        if (cp < 64u) return ((cc.lo >> cp) & 1ULL) != 0ULL;
        if (cp < 128u) return ((cc.hi >> (cp - 64u)) & 1ULL) != 0ULL;
        return cc.match_non_ascii != 0u;
    }
    return false;
}

__device__ __forceinline__ void EpsilonClosureBool(const RegexProgramDev &prog, uint32_t pos,
                                                   uint32_t len, uint64_t &lo, uint64_t &hi) {
    uint64_t pend_lo = lo;
    uint64_t pend_hi = hi;
    while (pend_lo != 0ULL || pend_hi != 0ULL) {
        uint32_t pc = 0u;
        if (pend_lo != 0ULL) {
            pc = static_cast<uint32_t>(__ffsll(static_cast<long long>(pend_lo)) - 1);
            pend_lo &= (pend_lo - 1ULL);
        } else {
            pc = 64u + static_cast<uint32_t>(__ffsll(static_cast<long long>(pend_hi)) - 1);
            pend_hi &= (pend_hi - 1ULL);
        }
        const RegexInst &inst = prog.insts[pc];
        auto push = [&](uint8_t nxt) {
            if (!BitsetTest(lo, hi, nxt)) {
                BitsetSet(lo, hi, nxt);
                BitsetSet(pend_lo, pend_hi, nxt);
            }
        };
        if (inst.op == RX_JMP || inst.op == RX_SAVE) {
            push(inst.out1);
        } else if (inst.op == RX_SPLIT) {
            push(inst.out1);
            push(inst.out2);
        } else if (inst.op == RX_ANCHOR_START) {
            if (pos == 0u) push(inst.out1);
        } else if (inst.op == RX_ANCHOR_END) {
            if (pos == len) push(inst.out1);
        }
    }
}

__device__ __forceinline__ bool EvalRegexBoolDev(const RegexProgramDev &prog, const uint8_t *p,
                                                 uint32_t len, bool &unsup_out) {
    unsup_out = false;
    uint64_t cur_lo = 0ULL, cur_hi = 0ULL;
    BitsetSet(cur_lo, cur_hi, prog.start_pc);
    const bool allow_restart = (prog.full_match == 0u) && (prog.anchored_start == 0u);

    uint32_t pos = 0u;
    for (;;) {
        EpsilonClosureBool(prog, pos, len, cur_lo, cur_hi);
        if (BitsetTest(cur_lo, cur_hi, prog.accept_pc)) {
            if (prog.full_match == 0u || pos == len) return true;
        }
        if (pos >= len) return false;

        uint32_t cp = 0u;
        uint32_t step = tqex_utf8_case::DecodeUtf8CodepointForward(p + pos, len - pos, cp);
        const bool valid_utf8 = (step > 0u);
        if (!valid_utf8) {
            cp = static_cast<uint32_t>(p[pos]);
            step = 1u;
        }
        if (prog.case_insensitive != 0u && (cp == 0x017Fu || cp == 0x212Au)) {
            unsup_out = true;
            return false;
        }

        uint64_t nxt_lo = 0ULL, nxt_hi = 0ULL;
        uint64_t scan_lo = cur_lo, scan_hi = cur_hi;
        while (scan_lo != 0ULL || scan_hi != 0ULL) {
            uint32_t pc = 0u;
            if (scan_lo != 0ULL) {
                pc = static_cast<uint32_t>(__ffsll(static_cast<long long>(scan_lo)) - 1);
                scan_lo &= (scan_lo - 1ULL);
            } else {
                pc = 64u + static_cast<uint32_t>(__ffsll(static_cast<long long>(scan_hi)) - 1);
                scan_hi &= (scan_hi - 1ULL);
            }
            const RegexInst &inst = prog.insts[pc];
            if (inst.op <= RX_CLASS && InstMatchesCp(prog, inst, cp, valid_utf8)) {
                BitsetSet(nxt_lo, nxt_hi, inst.out1);
            }
        }
        pos += step;
        if (allow_restart) BitsetSet(nxt_lo, nxt_hi, prog.start_pc);
        if (nxt_lo == 0ULL && nxt_hi == 0ULL) return false;
        cur_lo = nxt_lo;
        cur_hi = nxt_hi;
    }
}

struct PikeThread {
    uint8_t pc;
    uint32_t cap_s;
    uint32_t cap_e;
};

__device__ __forceinline__ void PikeAddThread(const RegexProgramDev &prog, uint32_t pos,
                                              uint32_t len, uint8_t init_pc, uint32_t init_s,
                                              uint32_t init_e, uint64_t &vis_lo, uint64_t &vis_hi,
                                              PikeThread *list, uint32_t &list_n) {
    uint8_t stk_pc[256];
    uint32_t stk_s[256];
    uint32_t stk_e[256];
    uint32_t sp = 0u;
    stk_pc[sp] = init_pc;
    stk_s[sp] = init_s;
    stk_e[sp] = init_e;
    ++sp;

    while (sp > 0u) {
        --sp;
        const uint8_t pc = stk_pc[sp];
        uint32_t cs = stk_s[sp];
        uint32_t ce = stk_e[sp];
        if (BitsetTest(vis_lo, vis_hi, pc)) continue;
        BitsetSet(vis_lo, vis_hi, pc);

        const RegexInst &inst = prog.insts[pc];
        if (inst.op == RX_JMP) {
            if (sp < 256u) {
                stk_pc[sp] = inst.out1;
                stk_s[sp] = cs;
                stk_e[sp] = ce;
                ++sp;
            }
        } else if (inst.op == RX_SPLIT) {
            // Push out2 first so out1 is popped and explored first (exact RE2 leftmost-first).
            if (sp + 1u < 256u) {
                stk_pc[sp] = inst.out2;
                stk_s[sp] = cs;
                stk_e[sp] = ce;
                ++sp;
                stk_pc[sp] = inst.out1;
                stk_s[sp] = cs;
                stk_e[sp] = ce;
                ++sp;
            }
        } else if (inst.op == RX_SAVE) {
            if (inst.slot == 0u) cs = pos;
            else ce = pos;
            if (sp < 256u) {
                stk_pc[sp] = inst.out1;
                stk_s[sp] = cs;
                stk_e[sp] = ce;
                ++sp;
            }
        } else if (inst.op == RX_ANCHOR_START) {
            if (pos == 0u && sp < 256u) {
                stk_pc[sp] = inst.out1;
                stk_s[sp] = cs;
                stk_e[sp] = ce;
                ++sp;
            }
        } else if (inst.op == RX_ANCHOR_END) {
            if (pos == len && sp < 256u) {
                stk_pc[sp] = inst.out1;
                stk_s[sp] = cs;
                stk_e[sp] = ce;
                ++sp;
            }
        } else if (list_n < kRegexMaxPikeThreads) {
            list[list_n++] = PikeThread{pc, cs, ce};
        }
    }
}

__device__ __forceinline__ void EvalRegexExtractDev(const RegexProgramDev &prog, const uint8_t *p,
                                                    uint32_t len, uint32_t &rel_off,
                                                    uint32_t &out_len, bool &unsup_out) {
    rel_off = 0u;
    out_len = 0u;
    unsup_out = false;

    PikeThread cur[kRegexMaxPikeThreads];
    PikeThread nxt[kRegexMaxPikeThreads];
    uint32_t cur_n = 0u;
    uint64_t vis_lo = 0ULL, vis_hi = 0ULL;
    PikeAddThread(prog, 0u, len, static_cast<uint8_t>(prog.start_pc), kRegexNoCap, kRegexNoCap,
                  vis_lo, vis_hi, cur, cur_n);

    bool matched = false;
    uint32_t best_s = kRegexNoCap;
    uint32_t best_e = kRegexNoCap;

    uint32_t pos = 0u;
    for (;;) {
        uint32_t cp = 0u;
        uint32_t step = 0u;
        bool valid_utf8 = false;
        if (pos < len) {
            step = tqex_utf8_case::DecodeUtf8CodepointForward(p + pos, len - pos, cp);
            valid_utf8 = (step > 0u);
            if (!valid_utf8) {
                cp = static_cast<uint32_t>(p[pos]);
                step = 1u;
            }
            if (prog.case_insensitive != 0u && (cp == 0x017Fu || cp == 0x212Au)) {
                unsup_out = true;
                return;
            }
        }

        uint32_t nxt_n = 0u;
        uint64_t nvis_lo = 0ULL, nvis_hi = 0ULL;
        const uint32_t next_pos = pos + step;
        for (uint32_t ti = 0u; ti < cur_n; ++ti) {
            const PikeThread th = cur[ti];
            const RegexInst &inst = prog.insts[th.pc];
            if (inst.op == RX_MATCH) {
                matched = true;
                best_s = th.cap_s;
                best_e = th.cap_e;
                // Discard all lower-priority threads (RE2 leftmost-first).
                break;
            }
            if (pos < len && inst.op <= RX_CLASS && InstMatchesCp(prog, inst, cp, valid_utf8)) {
                PikeAddThread(prog, next_pos, len, inst.out1, th.cap_s, th.cap_e, nvis_lo, nvis_hi,
                              nxt, nxt_n);
            }
        }

        if (pos >= len) break;
        if (!matched) {
            PikeAddThread(prog, next_pos, len, static_cast<uint8_t>(prog.start_pc), kRegexNoCap,
                          kRegexNoCap, nvis_lo, nvis_hi, nxt, nxt_n);
        } else if (nxt_n == 0u) {
            break;
        }
        for (uint32_t i = 0u; i < nxt_n; ++i) cur[i] = nxt[i];
        cur_n = nxt_n;
        pos = next_pos;
    }

    if (matched && best_s != kRegexNoCap && best_e != kRegexNoCap && best_e >= best_s &&
        best_e <= len) {
        rel_off = best_s;
        out_len = best_e - best_s;
    }
}

// Direct per-row Regex BOOL kernel
template <bool AllowFsst>
__global__ void RegexBoolRowKernel(ExtStrInputDev src, const RegexProgramDev *__restrict__ d_prog,
                                   uint64_t row_count, uint8_t *__restrict__ dst_bool,
                                   uint64_t *__restrict__ dst_valid,
                                   uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ RegexProgramDev s_prog;
    const uint32_t tid = threadIdx.x;
    for (size_t off = static_cast<size_t>(tid) * 4u; off < sizeof(RegexProgramDev);
         off += static_cast<size_t>(kBlockThreads) * 4u) {
        const size_t rem = sizeof(RegexProgramDev) - off;
        if (rem >= 4u) {
            uint32_t w = 0u;
            __builtin_memcpy(&w, reinterpret_cast<const uint8_t *>(d_prog) + off, 4u);
            __builtin_memcpy(reinterpret_cast<uint8_t *>(&s_prog) + off, &w, 4u);
        } else {
            for (size_t k = 0u; k < rem; ++k) {
                reinterpret_cast<uint8_t *>(&s_prog)[off + k] =
                    reinterpret_cast<const uint8_t *>(d_prog)[off + k];
            }
        }
    }
    __syncthreads();

    uint32_t l_null = 0u, l_unsup = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanDev(src, row, sp)) {
                l_null = 1u;
                dst_bool[row] = 0u;
            } else {
                vf = 1u;
                bool unsup = false;
                bool m = false;
                if constexpr (AllowFsst) {
                    if (sp.is_fsst) {
                        const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                        if (dlen > kFsstStackBufBytes) {
                            unsup = true;
                        } else {
                            uint8_t dec_buf[kFsstStackBufBytes];
                            const uint32_t dec_len = tqex_tl::FsstDecompressTo(
                                sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                            m = EvalRegexBoolDev(s_prog, dec_buf, dec_len, unsup);
                        }
                    } else {
                        m = EvalRegexBoolDev(s_prog, sp.ptr, sp.len, unsup);
                    }
                } else {
                    m = EvalRegexBoolDev(s_prog, sp.ptr, sp.len, unsup);
                }
                if (unsup) l_unsup = 1u;
                dst_bool[row] = m ? 1u : 0u;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_unsup) atomicOr(&d_flags[1], 1u);
}

// GlobalDict O(|dict|) Regex BOOL entry + broadcast kernels
__global__ void RegexBoolGlobalDictEntryKernel(const uint8_t *__restrict__ dict_bytes,
                                               const uint32_t *__restrict__ dict_off,
                                               const uint32_t *__restrict__ dict_len,
                                               uint32_t num_unique,
                                               const RegexProgramDev *__restrict__ d_prog,
                                               uint8_t *__restrict__ d_epred) {
    __shared__ RegexProgramDev s_prog;
    const uint32_t tid = threadIdx.x;
    for (size_t off = static_cast<size_t>(tid) * 4u; off < sizeof(RegexProgramDev);
         off += static_cast<size_t>(kBlockThreads) * 4u) {
        const size_t rem = sizeof(RegexProgramDev) - off;
        if (rem >= 4u) {
            uint32_t w = 0u;
            __builtin_memcpy(&w, reinterpret_cast<const uint8_t *>(d_prog) + off, 4u);
            __builtin_memcpy(reinterpret_cast<uint8_t *>(&s_prog) + off, &w, 4u);
        } else {
            for (size_t k = 0u; k < rem; ++k) {
                reinterpret_cast<uint8_t *>(&s_prog)[off + k] =
                    reinterpret_cast<const uint8_t *>(d_prog)[off + k];
            }
        }
    }
    __syncthreads();

    const uint64_t total = static_cast<uint64_t>(num_unique) + 1ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t c = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; c < total;
         c += stride) {
        const uint32_t len = (c > 0ULL) ? dict_len[c] : 0u;
        const uint8_t *p = (len > 0u) ? (dict_bytes + dict_off[c]) : nullptr;
        bool unsup = false;
        const bool m = EvalRegexBoolDev(s_prog, p, len, unsup);
        d_epred[c] = unsup ? 2u : (m ? 1u : 0u);
    }
}

__global__ void RegexBoolGlobalDictBroadcastKernel(const uint32_t *__restrict__ d_row_codes,
                                                   uint64_t row_count, uint32_t num_unique,
                                                   const uint8_t *__restrict__ d_epred,
                                                   uint8_t *__restrict__ dst_bool,
                                                   uint64_t *__restrict__ dst_valid,
                                                   uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_unsup = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint32_t code = d_row_codes[row];
            if (code == 0xFFFFFFFFu) {
                l_null = 1u;
                dst_bool[row] = 0u;
            } else {
                vf = 1u;
                const uint32_t c = (code <= num_unique) ? code : 0u;
                const uint8_t v = d_epred[c];
                if (v == 2u) {
                    l_unsup = 1u;
                    dst_bool[row] = 0u;
                } else {
                    dst_bool[row] = v;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_unsup) atomicOr(&d_flags[1], 1u);
}

// Direct per-row Regex EXTRACT Pass 1 kernel
template <bool AllowFsst>
__global__ void RegexExtractMeasureKernel(ExtStrInputDev src,
                                          const RegexProgramDev *__restrict__ d_prog,
                                          uint8_t empty_group_fast, uint64_t row_count,
                                          uint32_t *__restrict__ d_rel_off,
                                          uint32_t *__restrict__ d_row_len,
                                          uint32_t *__restrict__ dst_lengths,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags,
                                          unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ RegexProgramDev s_prog;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_row_len[row_count] = 0u;
    if (empty_group_fast == 0u) {
        for (size_t off = static_cast<size_t>(tid) * 4u; off < sizeof(RegexProgramDev);
             off += static_cast<size_t>(kBlockThreads) * 4u) {
            const size_t rem = sizeof(RegexProgramDev) - off;
            if (rem >= 4u) {
                uint32_t w = 0u;
                __builtin_memcpy(&w, reinterpret_cast<const uint8_t *>(d_prog) + off, 4u);
                __builtin_memcpy(reinterpret_cast<uint8_t *>(&s_prog) + off, &w, 4u);
            } else {
                for (size_t k = 0u; k < rem; ++k) {
                    reinterpret_cast<uint8_t *>(&s_prog)[off + k] =
                        reinterpret_cast<const uint8_t *>(d_prog)[off + k];
                }
            }
        }
    }
    __syncthreads();

    uint32_t l_null = 0u, l_unsup = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel = 0u, out_len = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (!ReadExtStrRowSpanDev(src, row, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                if (empty_group_fast == 0u) {
                    bool unsup = false;
                    if constexpr (AllowFsst) {
                        if (sp.is_fsst) {
                            const uint64_t dlen =
                                ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                            if (dlen > kFsstStackBufBytes) {
                                unsup = true;
                            } else {
                                uint8_t dec_buf[kFsstStackBufBytes];
                                const uint32_t dec_len = tqex_tl::FsstDecompressTo(
                                    sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                                EvalRegexExtractDev(s_prog, dec_buf, dec_len, rel, out_len, unsup);
                            }
                        } else {
                            EvalRegexExtractDev(s_prog, sp.ptr, sp.len, rel, out_len, unsup);
                        }
                    } else {
                        EvalRegexExtractDev(s_prog, sp.ptr, sp.len, rel, out_len, unsup);
                    }
                    if (unsup) {
                        l_unsup = 1u;
                        rel = 0u;
                        out_len = 0u;
                    }
                }
            }
            d_rel_off[row] = rel;
            d_row_len[row] = out_len;
            dst_lengths[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_unsup) atomicOr(&d_flags[1], 1u);
}

// ---------------------------------------------------------------------------
// 4. Generic Multi-Branch VARCHAR CASE WHEN Kernels
// ---------------------------------------------------------------------------

constexpr uint16_t kCaseNoMatch = 0xFFFFu;

__global__ void CaseWhenMeasureKernel(const ExtBoolInputDev *__restrict__ d_conds,
                                      const ExtStrInputDev *__restrict__ d_vals,
                                      uint32_t num_branches, uint8_t has_else, uint64_t row_count,
                                      uint16_t *__restrict__ d_win_branch,
                                      uint32_t *__restrict__ d_row_len,
                                      uint32_t *__restrict__ dst_lengths,
                                      uint64_t *__restrict__ dst_valid,
                                      uint32_t *__restrict__ d_flags,
                                      unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_row_len[row_count] = 0u;

    uint32_t l_null = 0u, l_ovf = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            uint16_t win = has_else ? static_cast<uint16_t>(num_branches) : kCaseNoMatch;
            for (uint32_t b = 0u; b < num_branches; ++b) {
                if (EvalBoolInputDev(d_conds[b], row)) {
                    win = static_cast<uint16_t>(b);
                    break;
                }
            }
            d_win_branch[row] = win;
            if (win == kCaseNoMatch) {
                l_null = 1u;
            } else {
                uint64_t len64 = 0ULL;
                if (!MeasureExtStrRowLenDev(d_vals[win], row, len64)) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    if (len64 > kMaxU32) {
                        l_ovf = 1u;
                        out_len = 0u;
                    } else {
                        out_len = static_cast<uint32_t>(len64);
                    }
                }
            }
            d_row_len[row] = out_len;
            dst_lengths[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_ovf) atomicOr(&d_flags[1], 1u);
}

__global__ void CaseWhenCopyKernel(const ExtStrInputDev *__restrict__ d_vals,
                                   const uint16_t *__restrict__ d_win_branch,
                                   const uint32_t *__restrict__ dst_offsets,
                                   const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                   uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t len = d_row_len[row];
        if (len == 0u) continue;
        const uint16_t win = d_win_branch[row];
        if (win == kCaseNoMatch) continue;
        CopyExtStrRowBytesDev(d_vals[win], row, dst_chars + dst_offsets[row]);
    }
}

} // namespace
} // namespace tqex_string_ext

extern "C" {

int32_t tqex_string_concat_v1(const TqexTcrColumnView *inputs, uint32_t num_inputs, uint8_t mode,
                              const char *h_sep_or_null, uint32_t sep_len, uint8_t sep_is_null,
                              TqexTcrColumnView *dst_out, int32_t device_id) {
    using namespace tqex_string_ext;
    if (!dst_out) return TQEX_STRING_ERR_INVALID_ARG;
    ResetOutView(dst_out, TQEX_TCR_VARCHAR);
    if (!inputs || num_inputs == 0u) return TQEX_STRING_ERR_INVALID_ARG;
    if (num_inputs > 256u || mode > 2u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    if (mode == 2u && sep_is_null == 0u && sep_len > 0u && !h_sep_or_null) {
        return TQEX_STRING_ERR_INVALID_ARG;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_STRING_OK) return drc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::vector<ExtStrInputDev> h_inputs(num_inputs);
    bool any_zero = false;
    uint64_t total_rows = 0ULL;
    for (uint32_t i = 0u; i < num_inputs; ++i) {
        const int32_t rrc = ResolveStringInput(inputs[i], h_inputs[i], pinned);
        if (rrc != TQEX_STRING_OK) return rrc;
        const uint64_t r = h_inputs[i].row_count;
        if (r == 0ULL) any_zero = true;
        if (r > total_rows) total_rows = r;
    }
    if (any_zero) total_rows = 0ULL;
    if (total_rows == 0ULL) return TQEX_STRING_OK;
    for (uint32_t i = 0u; i < num_inputs; ++i) {
        if (h_inputs[i].row_count != total_rows && h_inputs[i].row_count != 1ULL) {
            return TQEX_STRING_ERR_INVALID_ARG;
        }
    }
    if (total_rows >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    }

    const uint64_t valid_words = NumBitmaskWords(total_rows);
    ScopedTcrBuf b_offsets(device_id);
    ScopedTcrBuf b_lengths(device_id);
    ScopedTcrBuf b_valid(device_id);
    ScopedTcrBuf b_data(device_id);

    if (!b_offsets.Alloc((total_rows + 1ULL) * sizeof(uint32_t)) ||
        !b_lengths.Alloc(total_rows * sizeof(uint32_t))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    // Fast path: CONCAT_WS with NULL separator -> all rows NULL.
    if (mode == 2u && sep_is_null != 0u) {
        if (!b_valid.Alloc(valid_words * sizeof(uint64_t))) return TQEX_STRING_ERR_DEVICE_ALLOC;
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST,
                                                       kScratchAlign, device_id);
        if (!sc) return TQEX_STRING_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TQEX_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(b_offsets.ptr, 0, (total_rows + 1ULL) * sizeof(uint32_t),
                                   stream)) ||
            HipFail(hipMemsetAsync(b_lengths.ptr, 0, total_rows * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(b_valid.ptr, 0, valid_words * sizeof(uint64_t), stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        dst_out->offsets = static_cast<uint32_t *>(b_offsets.Release());
        dst_out->lengths = static_cast<uint32_t *>(b_lengths.Release());
        dst_out->valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->row_count = total_rows;
        dst_out->byte_count = 0ULL;
        dst_out->has_nulls = 1u;
        return TQEX_STRING_OK;
    }

    if (mode == 1u && !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    const size_t scan_count = static_cast<size_t>(total_rows) + 1u;
    size_t scan_temp = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_temp,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, num_inputs, sizeof(ExtStrInputDev)) ||
        (mode == 2u && sep_len > 0u && !AddAligned(need, sep_len, 1u)) ||
        !AddAligned(need, scan_count, sizeof(uint32_t)) || !AddAligned(need, scan_temp, 1u)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    ExtStrInputDev *d_inputs = ba.Alloc<ExtStrInputDev>(num_inputs);
    uint8_t *d_sep = (mode == 2u && sep_len > 0u) ? ba.Alloc<uint8_t>(sep_len) : nullptr;
    uint32_t *d_row_len = ba.Alloc<uint32_t>(scan_count);
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_flags || !d_total_bytes || !d_inputs || (mode == 2u && sep_len > 0u && !d_sep) ||
        !d_row_len || !d_temp) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream)) ||
        HipFail(hipMemcpyAsync(d_inputs, h_inputs.data(), num_inputs * sizeof(ExtStrInputDev),
                               hipMemcpyHostToDevice, stream)) ||
        (mode == 2u && sep_len > 0u &&
         HipFail(hipMemcpyAsync(d_sep, h_sep_or_null, sep_len, hipMemcpyHostToDevice, stream)))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(total_rows);
    ConcatMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_inputs, num_inputs, mode, (mode == 2u) ? sep_len : 0u, total_rows, d_row_len,
        static_cast<uint32_t *>(b_lengths.ptr), static_cast<uint64_t *>(b_valid.ptr), d_flags,
        d_total_bytes);
    if (HipFail(hipGetLastError())) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    struct HostMeta {
        uint32_t any_null;
        uint32_t ovf;
        unsigned long long total_bytes;
    };
    auto *hm = reinterpret_cast<HostMeta *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(&hm->any_null, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(&hm->total_bytes, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if (hm->ovf != 0u || total_bytes > kMaxExtOutBytes) return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    if (total_bytes > 0ULL && !b_data.Alloc(total_bytes)) return TQEX_STRING_ERR_DEVICE_ALLOC;

    guard.dirty = true;
    size_t exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_row_len,
                                            static_cast<uint32_t *>(b_offsets.ptr), scan_count,
                                            stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (total_bytes > 0ULL) {
        ConcatCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_inputs, num_inputs, mode, d_sep, (mode == 2u) ? sep_len : 0u,
            static_cast<const uint32_t *>(b_offsets.ptr), d_row_len, total_rows,
            static_cast<uint8_t *>(b_data.ptr));
        if (HipFail(hipGetLastError())) return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TQEX_STRING_ERR_KERNEL_LAUNCH;
    guard.dirty = false;

    dst_out->data = b_data.Release();
    dst_out->offsets = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->lengths = static_cast<uint32_t *>(b_lengths.Release());
    if (mode == 1u && hm->any_null != 0u) {
        dst_out->valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = total_rows;
    dst_out->byte_count = total_bytes;
    return TQEX_STRING_OK;
}

int32_t tqex_string_replace_split_v1(const TqexTcrColumnView *src_col, uint8_t op_mode,
                                     const char *h_arg1, uint32_t arg1_len,
                                     const char *h_arg2_or_null, uint32_t arg2_len,
                                     int64_t split_part_index, TqexTcrColumnView *dst_out,
                                     int32_t device_id) {
    using namespace tqex_string_ext;
    if (!dst_out) return TQEX_STRING_ERR_INVALID_ARG;
    ResetOutView(dst_out, TQEX_TCR_VARCHAR);
    if (!src_col) return TQEX_STRING_ERR_INVALID_ARG;
    if (op_mode > 1u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    if (arg1_len > 0u && !h_arg1) return TQEX_STRING_ERR_INVALID_ARG;
    if (op_mode == 0u && arg2_len > 0u && !h_arg2_or_null) return TQEX_STRING_ERR_INVALID_ARG;
    if (op_mode == 1u && split_part_index == 0) return TQEX_STRING_ERR_UNSUPPORTED_OP;

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_STRING_OK) return drc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    ExtStrInputDev src_dev{};
    const int32_t rrc = ResolveStringInput(*src_col, src_dev, pinned);
    if (rrc != TQEX_STRING_OK) return rrc;

    const uint64_t rows = src_dev.row_count;
    if (rows == 0ULL) return TQEX_STRING_OK;
    if (rows >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    }

    const uint64_t valid_words = NumBitmaskWords(rows);
    ScopedTcrBuf b_offsets(device_id);
    ScopedTcrBuf b_lengths(device_id);
    ScopedTcrBuf b_valid(device_id);
    ScopedTcrBuf b_data(device_id);
    if (!b_offsets.Alloc((rows + 1ULL) * sizeof(uint32_t)) ||
        !b_lengths.Alloc(rows * sizeof(uint32_t)) ||
        !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    const size_t scan_count = static_cast<size_t>(rows) + 1u;
    size_t scan_temp = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_temp,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = kScratchAlign * 2u;
    if ((arg1_len > 0u && !AddAligned(need, arg1_len, 1u)) ||
        (op_mode == 0u && arg2_len > 0u && !AddAligned(need, arg2_len, 1u)) ||
        (op_mode == 1u && !AddAligned(need, static_cast<size_t>(rows), sizeof(uint32_t))) ||
        !AddAligned(need, scan_count, sizeof(uint32_t)) || !AddAligned(need, scan_temp, 1u)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    uint8_t *d_arg1 = (arg1_len > 0u) ? ba.Alloc<uint8_t>(arg1_len) : nullptr;
    uint8_t *d_arg2 = (op_mode == 0u && arg2_len > 0u) ? ba.Alloc<uint8_t>(arg2_len) : nullptr;
    uint32_t *d_rel_off = (op_mode == 1u) ? ba.Alloc<uint32_t>(static_cast<size_t>(rows)) : nullptr;
    uint32_t *d_row_len = ba.Alloc<uint32_t>(scan_count);
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_flags || !d_total_bytes || (arg1_len > 0u && !d_arg1) ||
        (op_mode == 0u && arg2_len > 0u && !d_arg2) || (op_mode == 1u && !d_rel_off) ||
        !d_row_len || !d_temp) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream)) ||
        (arg1_len > 0u &&
         HipFail(hipMemcpyAsync(d_arg1, h_arg1, arg1_len, hipMemcpyHostToDevice, stream))) ||
        (op_mode == 0u && arg2_len > 0u &&
         HipFail(hipMemcpyAsync(d_arg2, h_arg2_or_null, arg2_len, hipMemcpyHostToDevice,
                                stream)))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(rows);
    const bool allow_large_buf = (src_dev.kind == kInVNativeFsst && arg1_len > kFsstStreamMatchMax);
    if (op_mode == 0u) {
        if (allow_large_buf) {
            ReplaceMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_arg1, arg1_len, arg2_len, rows, d_row_len,
                static_cast<uint32_t *>(b_lengths.ptr), static_cast<uint64_t *>(b_valid.ptr),
                d_flags, d_total_bytes);
        } else {
            ReplaceMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_arg1, arg1_len, arg2_len, rows, d_row_len,
                static_cast<uint32_t *>(b_lengths.ptr), static_cast<uint64_t *>(b_valid.ptr),
                d_flags, d_total_bytes);
        }
    } else {
        if (allow_large_buf) {
            SplitPartMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_arg1, arg1_len, split_part_index, rows, d_rel_off, d_row_len,
                static_cast<uint32_t *>(b_lengths.ptr), static_cast<uint64_t *>(b_valid.ptr),
                d_flags, d_total_bytes);
        } else {
            SplitPartMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_arg1, arg1_len, split_part_index, rows, d_rel_off, d_row_len,
                static_cast<uint32_t *>(b_lengths.ptr), static_cast<uint64_t *>(b_valid.ptr),
                d_flags, d_total_bytes);
        }
    }
    if (HipFail(hipGetLastError())) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    struct HostMeta {
        uint32_t any_null;
        uint32_t err_flags;
        unsigned long long total_bytes;
    };
    auto *hm = reinterpret_cast<HostMeta *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(&hm->any_null, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(&hm->total_bytes, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    if ((hm->err_flags & kExtFlagUnsup) != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if ((hm->err_flags & kExtFlagOvf) != 0u || total_bytes > kMaxExtOutBytes) {
        return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    }
    if (total_bytes > 0ULL && !b_data.Alloc(total_bytes)) return TQEX_STRING_ERR_DEVICE_ALLOC;

    guard.dirty = true;
    size_t exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_row_len,
                                            static_cast<uint32_t *>(b_offsets.ptr), scan_count,
                                            stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (total_bytes > 0ULL) {
        if (op_mode == 0u) {
            if (allow_large_buf) {
                ReplaceCopyKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, d_arg1, arg1_len, d_arg2, arg2_len,
                    static_cast<const uint32_t *>(b_offsets.ptr), d_row_len, rows,
                    static_cast<uint8_t *>(b_data.ptr));
            } else {
                ReplaceCopyKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src_dev, d_arg1, arg1_len, d_arg2, arg2_len,
                    static_cast<const uint32_t *>(b_offsets.ptr), d_row_len, rows,
                    static_cast<uint8_t *>(b_data.ptr));
            }
        } else {
            SliceCopyFromInputKernel<<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_rel_off, static_cast<const uint32_t *>(b_offsets.ptr), d_row_len, rows,
                static_cast<uint8_t *>(b_data.ptr));
        }
        if (HipFail(hipGetLastError())) return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TQEX_STRING_ERR_KERNEL_LAUNCH;
    guard.dirty = false;

    dst_out->data = b_data.Release();
    dst_out->offsets = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->lengths = static_cast<uint32_t *>(b_lengths.Release());
    if (hm->any_null != 0u) {
        dst_out->valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = rows;
    dst_out->byte_count = total_bytes;
    return TQEX_STRING_OK;
}

int32_t tqex_string_regexp_v1(const TqexTcrColumnView *src_col, uint8_t op_mode,
                              const char *h_pattern, uint32_t pattern_len,
                              const char *h_options_or_null, uint32_t options_len,
                              int32_t group_idx, TqexTcrColumnView *dst_out, int32_t device_id) {
    using namespace tqex_string_ext;
    if (!dst_out) return TQEX_STRING_ERR_INVALID_ARG;
    const int32_t out_dtype = (op_mode == 2u) ? TQEX_TCR_VARCHAR : TQEX_TCR_BOOL;
    ResetOutView(dst_out, out_dtype);
    if (!src_col) return TQEX_STRING_ERR_INVALID_ARG;
    if (op_mode > 2u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    if (pattern_len > 0u && !h_pattern) return TQEX_STRING_ERR_INVALID_ARG;
    if (options_len > 0u && !h_options_or_null) return TQEX_STRING_ERR_INVALID_ARG;
    if (op_mode == 2u && (group_idx < 0 || group_idx > static_cast<int32_t>(kRegexMaxGroups))) {
        return TQEX_STRING_ERR_UNSUPPORTED_OP;
    }

    // Parse DuckDB regex options left-to-right; strictly fail closed on unsupported flags.
    bool ci = false;
    bool dotall = false;
    for (uint32_t i = 0u; i < options_len; ++i) {
        const char ch = h_options_or_null[i];
        if (ch == 'i') ci = true;
        else if (ch == 'c') ci = false;
        else if (ch == 's') dotall = true;
        else if (ch == 'p') dotall = false;
        else return TQEX_STRING_ERR_UNSUPPORTED_OP;
    }

    // Compile pattern on host before touching GPU; fail closed on any unsupported construct.
    RegexProgramDev h_prog{};
    RegexHostCompiler compiler(reinterpret_cast<const uint8_t *>(h_pattern), pattern_len, ci,
                               dotall, op_mode == 2u, group_idx, h_prog);
    if (!compiler.Compile()) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    h_prog.full_match = (op_mode == 1u) ? 1u : 0u;

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_STRING_OK) return drc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharDictCol> vdict_opt;
    ExtStrInputDev src_dev{};
    const int32_t rrc = ResolveStringInput(*src_col, src_dev, pinned, nullptr, &vdict_opt);
    if (rrc != TQEX_STRING_OK) return rrc;

    const uint64_t rows = src_dev.row_count;
    if (rows == 0ULL) return TQEX_STRING_OK;
    if (rows >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    }

    const uint64_t valid_words = NumBitmaskWords(rows);
    const uint32_t grid = GridBlocksFor(rows);

    // Mode 0/1: REGEXP_MATCHES / REGEXP_FULL_MATCH -> FLAT BOOL
    if (op_mode == 0u || op_mode == 1u) {
        ScopedTcrBuf b_data(device_id);
        ScopedTcrBuf b_valid(device_id);
        if (!b_data.Alloc(rows * sizeof(uint8_t)) ||
            !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
            return TQEX_STRING_ERR_DEVICE_ALLOC;
        }

        const bool use_global_dict = (vdict_opt != nullptr);
        const size_t dict_entries =
            use_global_dict ? (static_cast<size_t>(vdict_opt->num_unique) + 1u) : 0u;

        size_t need = kScratchAlign * 2u;
        if (!AddAligned(need, 1u, sizeof(RegexProgramDev)) ||
            (use_global_dict && !AddAligned(need, dict_entries, 1u))) {
            return TQEX_STRING_ERR_DEVICE_ALLOC;
        }

        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_STRING_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TQEX_STRING_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
        RegexProgramDev *d_prog = ba.Alloc<RegexProgramDev>(1u);
        uint8_t *d_epred = use_global_dict ? ba.Alloc<uint8_t>(dict_entries) : nullptr;
        if (!d_flags || !d_prog || (use_global_dict && !d_epred)) {
            return TQEX_STRING_ERR_DEVICE_ALLOC;
        }

        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
            HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(RegexProgramDev), hipMemcpyHostToDevice,
                                   stream))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }

        if (use_global_dict) {
            RegexBoolGlobalDictEntryKernel<<<GridBlocksFor(dict_entries), kBlockThreads, 0,
                                             stream>>>(
                vdict_opt->d_dict_bytes, vdict_opt->d_dict_off, vdict_opt->d_dict_len,
                vdict_opt->num_unique, d_prog, d_epred);
            RegexBoolGlobalDictBroadcastKernel<<<grid, kBlockThreads, 0, stream>>>(
                vdict_opt->d_row_codes, rows, vdict_opt->num_unique, d_epred,
                static_cast<uint8_t *>(b_data.ptr), static_cast<uint64_t *>(b_valid.ptr), d_flags);
        } else if (src_dev.kind == kInVNativeFsst) {
            RegexBoolRowKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, rows, static_cast<uint8_t *>(b_data.ptr),
                static_cast<uint64_t *>(b_valid.ptr), d_flags);
        } else {
            RegexBoolRowKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_dev, d_prog, rows, static_cast<uint8_t *>(b_data.ptr),
                static_cast<uint64_t *>(b_valid.ptr), d_flags);
        }
        if (HipFail(hipGetLastError())) return TQEX_STRING_ERR_KERNEL_LAUNCH;

        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if (h_flags[1] != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;

        dst_out->data = b_data.Release();
        if (h_flags[0] != 0u) {
            dst_out->valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        } else {
            dst_out->valid_bits = nullptr;
            dst_out->has_nulls = 0u;
        }
        dst_out->row_count = rows;
        dst_out->byte_count = rows;
        return TQEX_STRING_OK;
    }

    // Mode 2: REGEXP_EXTRACT -> FLAT VARCHAR
    const uint8_t empty_group_fast =
        (static_cast<uint32_t>(group_idx) > h_prog.num_groups) ? 1u : 0u;

    ScopedTcrBuf b_offsets(device_id);
    ScopedTcrBuf b_lengths(device_id);
    ScopedTcrBuf b_valid(device_id);
    ScopedTcrBuf b_data(device_id);
    if (!b_offsets.Alloc((rows + 1ULL) * sizeof(uint32_t)) ||
        !b_lengths.Alloc(rows * sizeof(uint32_t)) ||
        !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    const size_t scan_count = static_cast<size_t>(rows) + 1u;
    size_t scan_temp = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_temp,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, 1u, sizeof(RegexProgramDev)) ||
        !AddAligned(need, static_cast<size_t>(rows), sizeof(uint32_t)) ||
        !AddAligned(need, scan_count, sizeof(uint32_t)) || !AddAligned(need, scan_temp, 1u)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    RegexProgramDev *d_prog = ba.Alloc<RegexProgramDev>(1u);
    uint32_t *d_rel_off = ba.Alloc<uint32_t>(static_cast<size_t>(rows));
    uint32_t *d_row_len = ba.Alloc<uint32_t>(scan_count);
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_flags || !d_total_bytes || !d_prog || !d_rel_off || !d_row_len || !d_temp) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream)) ||
        (empty_group_fast == 0u &&
         HipFail(hipMemcpyAsync(d_prog, &h_prog, sizeof(RegexProgramDev), hipMemcpyHostToDevice,
                                stream)))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    if (src_dev.kind == kInVNativeFsst) {
        RegexExtractMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, empty_group_fast, rows, d_rel_off, d_row_len,
            static_cast<uint32_t *>(b_lengths.ptr), static_cast<uint64_t *>(b_valid.ptr), d_flags,
            d_total_bytes);
    } else {
        RegexExtractMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_prog, empty_group_fast, rows, d_rel_off, d_row_len,
            static_cast<uint32_t *>(b_lengths.ptr), static_cast<uint64_t *>(b_valid.ptr), d_flags,
            d_total_bytes);
    }
    if (HipFail(hipGetLastError())) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    struct HostMeta {
        uint32_t any_null;
        uint32_t unsup;
        unsigned long long total_bytes;
    };
    auto *hm = reinterpret_cast<HostMeta *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(&hm->any_null, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(&hm->total_bytes, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    if (hm->unsup != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if (total_bytes > kMaxExtOutBytes) return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    if (total_bytes > 0ULL && !b_data.Alloc(total_bytes)) return TQEX_STRING_ERR_DEVICE_ALLOC;

    guard.dirty = true;
    size_t exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_row_len,
                                            static_cast<uint32_t *>(b_offsets.ptr), scan_count,
                                            stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (total_bytes > 0ULL) {
        SliceCopyFromInputKernel<<<grid, kBlockThreads, 0, stream>>>(
            src_dev, d_rel_off, static_cast<const uint32_t *>(b_offsets.ptr), d_row_len, rows,
            static_cast<uint8_t *>(b_data.ptr));
        if (HipFail(hipGetLastError())) return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TQEX_STRING_ERR_KERNEL_LAUNCH;
    guard.dirty = false;

    dst_out->data = b_data.Release();
    dst_out->offsets = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->lengths = static_cast<uint32_t *>(b_lengths.Release());
    if (hm->any_null != 0u) {
        dst_out->valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = rows;
    dst_out->byte_count = total_bytes;
    return TQEX_STRING_OK;
}

int32_t tqex_string_case_when_v1(const TqexTcrColumnView *conds, const TqexTcrColumnView *thens,
                                 uint32_t num_branches, const TqexTcrColumnView *else_col_or_null,
                                 uint64_t row_count, TqexTcrColumnView *dst_out,
                                 int32_t device_id) {
    using namespace tqex_string_ext;
    if (!dst_out) return TQEX_STRING_ERR_INVALID_ARG;
    ResetOutView(dst_out, TQEX_TCR_VARCHAR);
    if (!conds || !thens || num_branches == 0u) return TQEX_STRING_ERR_INVALID_ARG;
    if (num_branches > 256u) return TQEX_STRING_ERR_UNSUPPORTED_OP;

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_STRING_OK) return drc;

    if (row_count == 0ULL) return TQEX_STRING_OK;
    if (row_count >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    }

    std::vector<ExtBoolInputDev> h_conds(num_branches);
    for (uint32_t b = 0u; b < num_branches; ++b) {
        const auto &c = conds[b];
        if (c.storage_kind != TQEX_TCR_STORAGE_FLAT ||
            (c.dtype != TQEX_TCR_BOOL && c.dtype != TQEX_TCR_U8)) {
            return TQEX_STRING_ERR_INVALID_ARG;
        }
        if (c.row_count != row_count && c.row_count != 1ULL) return TQEX_STRING_ERR_INVALID_ARG;
        ExtBoolInputDev bd{};
        bd.row_count = c.row_count;
        if (c.row_count == 1ULL && c.has_nulls != 0u && !c.data && !c.valid_bits) {
            bd.const_null = 1u;
        } else {
            if (!c.data) return TQEX_STRING_ERR_INVALID_ARG;
            bd.d_data = static_cast<const uint8_t *>(c.data);
            bd.d_valid_bits = c.valid_bits;
        }
        h_conds[b] = bd;
    }

    const uint8_t has_else = (else_col_or_null != nullptr) ? 1u : 0u;
    const uint32_t num_vals = num_branches + (has_else ? 1u : 0u);
    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::vector<ExtStrInputDev> h_vals(num_vals);
    for (uint32_t b = 0u; b < num_branches; ++b) {
        const int32_t rrc = ResolveStringInput(thens[b], h_vals[b], pinned);
        if (rrc != TQEX_STRING_OK) return rrc;
        if (h_vals[b].row_count != row_count && h_vals[b].row_count != 1ULL) {
            return TQEX_STRING_ERR_INVALID_ARG;
        }
    }
    if (has_else) {
        const int32_t rrc = ResolveStringInput(*else_col_or_null, h_vals[num_branches], pinned);
        if (rrc != TQEX_STRING_OK) return rrc;
        if (h_vals[num_branches].row_count != row_count &&
            h_vals[num_branches].row_count != 1ULL) {
            return TQEX_STRING_ERR_INVALID_ARG;
        }
    }

    const uint64_t valid_words = NumBitmaskWords(row_count);
    ScopedTcrBuf b_offsets(device_id);
    ScopedTcrBuf b_lengths(device_id);
    ScopedTcrBuf b_valid(device_id);
    ScopedTcrBuf b_data(device_id);
    if (!b_offsets.Alloc((row_count + 1ULL) * sizeof(uint32_t)) ||
        !b_lengths.Alloc(row_count * sizeof(uint32_t)) ||
        !b_valid.Alloc(valid_words * sizeof(uint64_t))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    const size_t scan_count = static_cast<size_t>(row_count) + 1u;
    size_t scan_temp = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_temp,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, num_branches, sizeof(ExtBoolInputDev)) ||
        !AddAligned(need, num_vals, sizeof(ExtStrInputDev)) ||
        !AddAligned(need, static_cast<size_t>(row_count), sizeof(uint16_t)) ||
        !AddAligned(need, scan_count, sizeof(uint32_t)) || !AddAligned(need, scan_temp, 1u)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    ExtBoolInputDev *d_conds = ba.Alloc<ExtBoolInputDev>(num_branches);
    ExtStrInputDev *d_vals = ba.Alloc<ExtStrInputDev>(num_vals);
    uint16_t *d_win_branch = ba.Alloc<uint16_t>(static_cast<size_t>(row_count));
    uint32_t *d_row_len = ba.Alloc<uint32_t>(scan_count);
    const size_t temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_flags || !d_total_bytes || !d_conds || !d_vals || !d_win_branch || !d_row_len ||
        !d_temp) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream)) ||
        HipFail(hipMemcpyAsync(d_conds, h_conds.data(), num_branches * sizeof(ExtBoolInputDev),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_vals, h_vals.data(), num_vals * sizeof(ExtStrInputDev),
                               hipMemcpyHostToDevice, stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(row_count);
    CaseWhenMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_conds, d_vals, num_branches, has_else, row_count, d_win_branch, d_row_len,
        static_cast<uint32_t *>(b_lengths.ptr), static_cast<uint64_t *>(b_valid.ptr), d_flags,
        d_total_bytes);
    if (HipFail(hipGetLastError())) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    struct HostMeta {
        uint32_t any_null;
        uint32_t ovf;
        unsigned long long total_bytes;
    };
    auto *hm = reinterpret_cast<HostMeta *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(&hm->any_null, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(&hm->total_bytes, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if (hm->ovf != 0u || total_bytes > kMaxExtOutBytes) return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    if (total_bytes > 0ULL && !b_data.Alloc(total_bytes)) return TQEX_STRING_ERR_DEVICE_ALLOC;

    guard.dirty = true;
    size_t exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_row_len,
                                            static_cast<uint32_t *>(b_offsets.ptr), scan_count,
                                            stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (total_bytes > 0ULL) {
        CaseWhenCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_vals, d_win_branch, static_cast<const uint32_t *>(b_offsets.ptr), d_row_len,
            row_count, static_cast<uint8_t *>(b_data.ptr));
        if (HipFail(hipGetLastError())) return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TQEX_STRING_ERR_KERNEL_LAUNCH;
    guard.dirty = false;

    dst_out->data = b_data.Release();
    dst_out->offsets = static_cast<uint32_t *>(b_offsets.Release());
    dst_out->lengths = static_cast<uint32_t *>(b_lengths.Release());
    if (hm->any_null != 0u) {
        dst_out->valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = row_count;
    dst_out->byte_count = total_bytes;
    return TQEX_STRING_OK;
}

} // extern "C"
