#include "metal_context.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_string_api.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace {
using Column = TenzzaColumnView;
using Pattern = TenzzaLikePatternDesc;
using Slice = TenzzaStringSliceDesc;
using Capture = TenzzaDelimitedCaptureSpec;
using U32 = uint32_t;
using U64 = uint64_t;

constexpr int kInvalid = TENZZA_STRING_ERR_INVALID_ARG;
constexpr int kUnsupported = TENZZA_STRING_ERR_UNSUPPORTED_OP;
constexpr int kAlloc = TENZZA_STRING_ERR_DEVICE_ALLOC;
constexpr int kLaunch = TENZZA_STRING_ERR_KERNEL_LAUNCH;
constexpr int kCollation = TENZZA_STRING_ERR_NON_BINARY_COLLATION;

struct DevBuf {
    void *ptr = nullptr;
    DevBuf() = default;
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    ~DevBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t bytes) {
        if (ptr) { tenzza_device_free(ptr, 0); ptr = nullptr; }
        return !tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) && ptr != nullptr;
    }
    void *release() { return std::exchange(ptr, nullptr); }
    U32 *u32() const { return static_cast<U32 *>(ptr); }
    U64 *u64() const { return static_cast<U64 *>(ptr); }
};

struct StrFastPredArgs {
    U32 rows, op, segments, flags, totalMinLen, isDict, hasLens, hasInMask, intersect, hasValid, hasDictValid, byteCount;
    U32 segOff[16], segLen[16];
    uint8_t pat[128], wild[128];
};
static_assert(sizeof(StrFastPredArgs) == 432);

struct StrCaptureArgs {
    U32 numPrefixes, optPrefixLen, stopChar, flags;
    U32 prefixLens[4];
    uint8_t prefixes[4][32];
    uint8_t optPrefix[16];
    U64 stopLo, stopHi;
    U32 useStopSet, pad;
};
static_assert(sizeof(StrCaptureArgs) == 200);

struct StrBloomTopKArgs {
    U32 rows, cmsMask, htMask, threshold, hasFilter, hasValid, hasLens, byteCount;
};
static_assert(sizeof(StrBloomTopKArgs) == 32);

struct StrSliceAggArgs {
    U32 rows, htMask, xformOp, aggFlags, hasPred, isDict, hasLens, hasValid, hasDictValid, byteCount, sliceIsUtf8, cmsMask;
    U64 minGroupCount;
    int64_t sliceStart, sliceCount;
    StrCaptureArgs cap;
};
static_assert(sizeof(StrSliceAggArgs) == 272);

struct StrSliceCompactOut {
    U32 repIdx, minIdx, maxIdx, pad;
    U64 count, sumLen;
};
static_assert(sizeof(StrSliceCompactOut) == 32);

inline uint8_t asciiLower(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? uint8_t(c + 32u) : c;
}

bool buildFastPredArgs(int op, const Pattern *pat, StrFastPredArgs &out) {
    out = {};
    if (op < 0 || op > 9 || !pat) return false;
    if (pat->num_segments > 16u || pat->total_pattern_bytes > 128u) return false;
    if (pat->total_pattern_bytes && !pat->pattern_bytes) return false;
    const U32 size = pat->total_pattern_bytes;
    const bool like = (op == TENZZA_STR_OP_LIKE_MULTI_PERCENT);
    const bool fold = (pat->case_insensitive != 0u);
    out.op = U32(op);
    out.segments = like ? pat->num_segments : 1u;
    U32 flags = like ? (U32(pat->anchored_start != 0u) | (U32(pat->anchored_end != 0u) << 1u))
                     : (op == TENZZA_STR_OP_PREFIX ? 1u : (op == TENZZA_STR_OP_SUFFIX ? 2u : 0u));
    flags |= (fold ? 4u : 0u) | ((op >= TENZZA_STR_OP_CONTAINS && pat->negated) ? 8u : 0u);
    bool hasWild = false;
    U32 minLen = 0u;
    for (U32 part = 0u; part < out.segments; ++part) {
        U32 off = pat->num_segments ? pat->seg_offsets[part] : 0u;
        U32 len = pat->num_segments ? pat->seg_lengths[part] : size;
        if (off > size || len > size - off) return false;
        out.segOff[part] = off;
        out.segLen[part] = len;
        minLen += len;
    }
    for (U32 i = 0u; i < size; ++i) {
        uint8_t b = pat->pattern_bytes[i];
        out.pat[i] = fold ? asciiLower(b) : b;
        uint8_t w = (like && pat->wildcard_mask) ? pat->wildcard_mask[i] : 0u;
        out.wild[i] = w;
        if (w) hasWild = true;
    }
    if (hasWild) flags |= 16u;
    out.flags = flags;
    out.totalMinLen = minLen;
    return true;
}

bool buildCaptureArgsLocal(const Capture &c, StrCaptureArgs &out) {
    out = {};
    const bool useStopSet = (c.flags & TENZZA_CAPTURE_FLAG_STOP_SET_IN_PREFIX3) != 0u;
    const U32 maxP = useStopSet ? 3u : 4u;
    if (c.num_prefixes == 0u || c.num_prefixes > maxP || c.opt_prefix_len > 16u) return false;
    out.numPrefixes = c.num_prefixes;
    out.optPrefixLen = c.opt_prefix_len;
    out.stopChar = c.stop_char;
    out.flags = c.flags;
    for (U32 i = 0u; i < 4u; ++i) {
        out.prefixLens[i] = c.prefix_lens[i];
        std::memcpy(out.prefixes[i], c.prefixes[i], 32u);
    }
    std::memcpy(out.optPrefix, c.opt_prefix, 16u);
    out.useStopSet = useStopSet ? 1u : 0u;
    if (useStopSet) {
        U32 slen = std::min<U32>(c.prefix_lens[3], 32u);
        for (U32 i = 0u; i < slen; ++i) {
            uint8_t b = c.prefixes[3][i];
            if (b < 64u) out.stopLo |= (1ull << b);
            else if (b < 128u) out.stopHi |= (1ull << (b - 64u));
        }
    }
    return true;
}

inline bool hostIsWs(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

void hostComputeSliceSpan(const uint8_t *data, U32 beg, U32 len, const StrSliceAggArgs &args,
                          U32 &outOff, U32 &outLen) {
    if (args.xformOp == TENZZA_STR_OP_HOST_EXTRACT) {
        const uint8_t *bytes = data + beg;
        U32 relOff = 0u, resLen = len;
        bool matched = false;
        for (U32 p = 0u; p < args.cap.numPrefixes && !matched; ++p) {
            U32 plen = std::min<U32>(args.cap.prefixLens[p], 32u);
            if (len < plen) continue;
            if (plen > 0u && std::memcmp(bytes, args.cap.prefixes[p], plen) != 0) continue;
            U32 first = plen, delim = first;
            if (!args.cap.useStopSet) {
                while (delim < len && bytes[delim] != uint8_t(args.cap.stopChar)) ++delim;
            } else {
                while (delim < len) {
                    uint8_t b = bytes[delim];
                    bool isStop = (b < 64u) ? (((args.cap.stopLo >> b) & 1ull) != 0ull)
                                            : ((b < 128u) && (((args.cap.stopHi >> (b - 64u)) & 1ull) != 0ull));
                    if (isStop) break;
                    ++delim;
                }
            }
            bool delimOpt = (args.cap.flags & 2u) != 0u;
            if (delim > first && (delim < len || delimOpt)) {
                bool hasNl = false;
                for (U32 path = (delim < len) ? (delim + 1u) : len; path < len; ++path) {
                    if (bytes[path] == uint8_t('\n')) { hasNl = true; break; }
                }
                if (!hasNl) {
                    U32 capBegin = first;
                    if (args.cap.optPrefixLen > 0u && (delim - first) > args.cap.optPrefixLen &&
                        std::memcmp(bytes + first, args.cap.optPrefix, args.cap.optPrefixLen) == 0) {
                        capBegin = first + args.cap.optPrefixLen;
                    }
                    relOff = capBegin;
                    resLen = delim - capBegin;
                    matched = true;
                }
            }
        }
        outOff = beg + relOff;
        outLen = resLen;
        return;
    }
    if (args.xformOp == TENZZA_STR_OP_SUBSTRING_UTF8) {
        const uint8_t *text = data + beg;
        int64_t total = 0;
        if (args.sliceIsUtf8) {
            for (U32 i = 0u; i < len; ++i) total += ((text[i] & 0xC0u) != 0x80u);
        } else {
            total = int64_t(len);
        }
        int64_t s = args.sliceStart < 0 ? (total + args.sliceStart) : (args.sliceStart - 1);
        int64_t e = (args.sliceCount < 0 || s >= total - args.sliceCount) ? total : (s + args.sliceCount);
        s = std::clamp<int64_t>(s, 0, total);
        e = std::clamp<int64_t>(e, s, total);
        U32 left = 0u, right = 0u;
        if (args.sliceIsUtf8) {
            auto stepCp = [&](U32 &pos) {
                uint8_t lead = text[pos++];
                if (lead >= 128u) {
                    U32 extra = lead < 224u ? 1u : (lead < 240u ? 2u : 3u);
                    if (lead >= 194u && lead <= 244u && extra <= len - pos) {
                        for (U32 k = 0u; k < extra; ++k) {
                            if ((text[pos] & 192u) != 128u) break;
                            ++pos;
                        }
                    }
                }
            };
            for (int64_t i = 0; i < s && left < len; ++i) stepCp(left);
            right = left;
            for (int64_t i = s; i < e && right < len; ++i) stepCp(right);
        } else {
            left = U32(s);
            right = U32(e);
        }
        outOff = beg + left;
        outLen = right - left;
        return;
    }
    U32 l = 0u, r = len;
    if (args.xformOp == TENZZA_STR_OP_TRIM_WS || args.xformOp == TENZZA_STR_OP_LTRIM_WS) {
        while (l < r && hostIsWs(data[beg + l])) ++l;
    }
    if (args.xformOp == TENZZA_STR_OP_TRIM_WS || args.xformOp == TENZZA_STR_OP_RTRIM_WS) {
        while (r > l && hostIsWs(data[beg + r - 1u])) --r;
    }
    outOff = beg + l;
    outLen = r - l;
}

bool packVarcharSpansToOwned(const uint8_t *srcData, const std::vector<U32> &spanOffs,
                             const std::vector<U32> &spanLens, const std::vector<uint8_t> &validFlags,
                             bool hasNulls, Column &dstOut) {
    const U32 n = U32(spanOffs.size());
    U64 totalBytes = 0ull;
    for (U32 i = 0u; i < n; ++i) totalBytes += spanLens[i];
    if (totalBytes > UINT32_MAX) return false;
    DevBuf dData, dOffs, dLens, dValid;
    if (!dData.alloc(std::max<size_t>(16u, size_t(totalBytes))) ||
        !dOffs.alloc((size_t(n) + 1u) * 4u) ||
        !dLens.alloc(std::max<size_t>(1u, size_t(n)) * 4u)) {
        return false;
    }
    if (hasNulls) {
        size_t vw = (size_t(n) + 63u) / 64u;
        if (!dValid.alloc(std::max<size_t>(1u, vw) * 8u)) return false;
        std::memset(dValid.ptr, 0, vw * 8u);
    }
    auto *outB = static_cast<uint8_t *>(dData.ptr);
    auto *outO = dOffs.u32();
    auto *outL = dLens.u32();
    auto *outV = dValid.u64();
    U32 cur = 0u;
    for (U32 i = 0u; i < n; ++i) {
        outO[i] = cur;
        U32 len = spanLens[i];
        outL[i] = len;
        if (!hasNulls || validFlags[i]) {
            if (len) std::memcpy(outB + cur, srcData + spanOffs[i], len);
            cur += len;
            if (outV) outV[i >> 6u] |= (1ull << (i & 63u));
        }
    }
    outO[n] = cur;
    dstOut = {};
    dstOut.dtype = TENZZA_DTYPE_VARCHAR;
    dstOut.storage_kind = TENZZA_STORAGE_FLAT;
    dstOut.row_count = n;
    dstOut.byte_count = totalBytes;
    dstOut.has_nulls = hasNulls ? 1u : 0u;
    dstOut.d_data = dData.release();
    dstOut.d_offs = static_cast<U32 *>(dOffs.release());
    dstOut.d_lens = static_cast<U32 *>(dLens.release());
    dstOut.d_valid_bits = static_cast<U64 *>(dValid.release());
    return true;
}
} // namespace

namespace m8 {
// Returns 0 on success, <0 on error, >0 to delegate to legacy path.
struct StrByteStreamArgs {
    StrFastPredArgs pred;
    U32 anchorOff;
    U32 anchorLen;
    U32 numWords8;
    U32 alphaMask;
    U32 anchorSeg;
    U32 outMode; // 0=dict raw hitMask, 1=flat finalized outMask (handles neg+valid), 2=flat count directly to totalOut
};

bool tryBuildByteStreamArgs(const Column &col, const StrFastPredArgs &pred, bool monotonicFlat, StrByteStreamArgs &out) {
    const U64 entries = pred.isDict ? U64(col.dict_cardinality) : col.row_count;
    if ((!monotonicFlat && pred.hasLens) || !col.d_offs || !col.d_data) return false;
    if (entries < 4096ull || col.byte_count < 131072ull ||
        entries > UINT32_MAX || col.byte_count > UINT32_MAX) return false;
    if (pred.op != TENZZA_STR_OP_CONTAINS && pred.op != TENZZA_STR_OP_LIKE_MULTI_PERCENT) return false;
    if (pred.segments == 0u || (pred.flags & 3u) != 0u) return false;
    U32 bestOff = 0u, bestLen = 0u, bestSeg = 0u;
    for (U32 s = 0u; s < pred.segments; ++s) {
        U32 sOff = pred.segOff[s];
        U32 sLen = pred.segLen[s];
        if (sLen < 2u || sLen <= bestLen) continue;
        bool hasW = false;
        for (U32 k = 0u; k < sLen; ++k) {
            if (pred.wild[sOff + k]) { hasW = true; break; }
        }
        if (!hasW) { bestOff = sOff; bestLen = sLen; bestSeg = s; }
    }
    if (bestLen < 2u) return false;
    out = {};
    out.pred = pred;
    if (pred.isDict) {
        out.pred.rows = U32(entries);
        out.pred.isDict = 0u;
        out.pred.hasValid = pred.hasDictValid;
    }
    out.anchorOff = bestOff;
    out.anchorLen = bestLen;
    out.anchorSeg = bestSeg;
    out.numWords8 = U32(col.byte_count >> 3u);
    U32 am = 0u;
    if ((pred.flags & 4u) != 0u) {
        for (U32 k = 0u; k < std::min<U32>(3u, bestLen); ++k) {
            uint8_t ch = pred.pat[bestOff + k];
            if (ch >= 'a' && ch <= 'z') am |= (1u << k);
        }
    }
    out.alphaMask = am;
    return true;
}

inline bool hostMatchAt(const uint8_t *data, U32 absOff, const uint8_t *pat,
                        const uint8_t *wild, U32 len, bool fold, bool hasWild) {
    if (!hasWild) {
        if (!fold) return len == 0u || std::memcmp(data + absOff, pat, len) == 0;
        for (U32 i = 0u; i < len; ++i) {
            if (asciiLower(data[absOff + i]) != pat[i]) return false;
        }
        return true;
    }
    for (U32 i = 0u; i < len; ++i) {
        if (wild[i]) continue;
        uint8_t c = fold ? asciiLower(data[absOff + i]) : data[absOff + i];
        if (c != pat[i]) return false;
    }
    return true;
}

inline U32 hostFindSeg(const uint8_t *data, U32 baseOff, U32 size, U32 startPos,
                       const uint8_t *pat, const uint8_t *wild, U32 len, bool fold, bool hasWild) {
    if (len == 0u) return startPos;
    if (len > size - startPos) return 0xFFFFFFFFu;
    const U32 maxPos = size - len;
    if (!hasWild && !fold) {
        const uint8_t first = pat[0];
        const uint8_t last = pat[len - 1u];
        for (U32 pos = startPos; pos <= maxPos; ++pos) {
            if (data[baseOff + pos] == first && data[baseOff + pos + len - 1u] == last) {
                if (len <= 2u || std::memcmp(data + baseOff + pos + 1u, pat + 1u, len - 2u) == 0) {
                    return pos;
                }
            }
        }
        return 0xFFFFFFFFu;
    }
    for (U32 pos = startPos; pos <= maxPos; ++pos) {
        if (hostMatchAt(data, baseOff + pos, pat, wild, len, fold, hasWild)) return pos;
    }
    return 0xFFFFFFFFu;
}

inline bool hostEvalFastPred(const uint8_t *data, U32 baseOff, U32 size, const StrFastPredArgs &args) {
    const bool fold = (args.flags & 4u) != 0u;
    const bool hasWild = (args.flags & 16u) != 0u;
    if (args.op <= 5u) {
        const U32 plen = args.segLen[0];
        const U32 poff = args.segOff[0];
        if (args.op == 0u || args.op == 1u) {
            bool eq = (size == plen) && hostMatchAt(data, baseOff, args.pat + poff, args.wild, plen, fold, false);
            return (args.op == 0u) ? eq : !eq;
        }
        U32 mn = std::min(size, plen);
        int cmp = 0;
        for (U32 i = 0u; i < mn; ++i) {
            uint8_t a = fold ? asciiLower(data[baseOff + i]) : data[baseOff + i];
            uint8_t b = args.pat[poff + i];
            if (a != b) { cmp = (a < b) ? -1 : 1; break; }
        }
        if (cmp == 0) cmp = int(size > plen) - int(size < plen);
        if (args.op == 2u) return cmp < 0;
        if (args.op == 3u) return cmp <= 0;
        if (args.op == 4u) return cmp > 0;
        return cmp >= 0;
    }
    if (args.segments == 0u) return (args.flags & 3u) != 3u || size == 0u;
    if (size < args.totalMinLen) return false;
    U32 pos = 0u;
    for (U32 part = 0u; part < args.segments; ++part) {
        const U32 slen = args.segLen[part];
        const U32 soff = args.segOff[part];
        if (slen > size - pos) return false;
        const bool isFirst = (part == 0u) && ((args.flags & 1u) != 0u);
        const bool isLast = (part + 1u == args.segments) && ((args.flags & 2u) != 0u);
        if (isLast) pos = size - slen;
        if (isFirst && pos != 0u) return false;
        if (isFirst || isLast) {
            if (!hostMatchAt(data, baseOff + pos, args.pat + soff, args.wild + soff, slen, fold, hasWild)) {
                return false;
            }
            pos += slen;
        } else {
            U32 found = hostFindSeg(data, baseOff, size, pos, args.pat + soff, args.wild + soff, slen, fold, hasWild);
            if (found == 0xFFFFFFFFu) return false;
            pos = found + slen;
        }
    }
    return true;
}

int tryFastPredBitmask(const Column &src, const TenzzaStringOpDesc *ops, U32 count,
                       const U64 *inMask, U64 *outMask, uint8_t intersect, bool monotonicFlat) {
    if (src.row_count > UINT32_MAX || src.byte_count > UINT32_MAX) return 1;
    const bool isDict = (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && src.d_dict_codes != nullptr);
    if (src.storage_kind != TENZZA_STORAGE_FLAT && !isDict) return 1;
    if (src.d_indexed_row_ids) return 1;
    StrFastPredArgs allArgs[TENZZA_STRING_MASK_PRED_MAX_OPS]{};
    for (U32 i = 0u; i < count; ++i) {
        if (ops[i].pattern && ops[i].pattern->collation_is_non_binary) return kCollation;
        if (!buildFastPredArgs(ops[i].op_kind, ops[i].pattern, allArgs[i])) return 1;
        allArgs[i].rows = U32(src.row_count);
        allArgs[i].isDict = isDict ? 1u : 0u;
        allArgs[i].hasLens = (src.d_lens != nullptr) ? 1u : 0u;
        allArgs[i].hasValid = (src.d_valid_bits != nullptr) ? 1u : 0u;
        allArgs[i].hasDictValid = (isDict && src.d_dict_valid_bits != nullptr) ? 1u : 0u;
        allArgs[i].byteCount = U32(src.byte_count);
    }
    if (!src.row_count) return 0;

    // Zero-flush UMA O(D) Dictionary LUT path (eliminates 2 GPU flushes per dict string scan!)
    if (isDict && src.dict_cardinality <= 16384u && !m8::specializationsDisabled() &&
        !m8::isPtrPending(src.d_data) && !m8::isPtrPending(src.d_offs) &&
        !m8::isPtrPending(src.d_lens) && !m8::isPtrPending(src.d_dict_valid_bits)) {
        const U32 d = src.dict_cardinality;
        const size_t dMaskWords32 = ((size_t(d) + 63u) / 64u) * 2u;
        const size_t dMaskBytes = std::max<size_t>(8u, dMaskWords32 * 4u);
        DevBuf dictMaskBuf;
        if (!dictMaskBuf.alloc(dMaskBytes)) return kAlloc;
        auto *dMask32 = static_cast<U32 *>(dictMaskBuf.ptr);
        std::memset(dMask32, 0, dMaskBytes);
        const auto *bytes = static_cast<const uint8_t *>(src.d_data);
        for (U32 c = 0u; c < d; ++c) {
            if (src.d_dict_valid_bits && (((src.d_dict_valid_bits[c >> 6u] >> (c & 63u)) & 1ull) == 0ull)) {
                continue;
            }
            const U32 beg = src.d_offs[c];
            const U32 len = src.d_lens ? src.d_lens[c] : (src.d_offs[c + 1u] - beg);
            bool ok = true;
            for (U32 i = 0u; i < count; ++i) {
                bool p = hostEvalFastPred(bytes, beg, len, allArgs[i]);
                if (p == ((allArgs[i].flags & 8u) != 0u)) { ok = false; break; }
            }
            if (ok) dMask32[c >> 5u] |= (1u << (c & 31u));
        }
        const bool codesPending = m8::isPtrPending(src.d_dict_codes) || m8::isPtrPending(src.d_valid_bits) ||
                                  m8::isPtrPending(inMask) || m8::isPtrPending(outMask);
        if (src.row_count <= 32768ull && !codesPending && !m8::shaderValidationEnabled()) {
            const U32 n = U32(src.row_count);
            const U32 nW64 = (n + 63u) / 64u;
            for (U32 w = 0u; w < nW64; ++w) {
                U64 inW = inMask ? inMask[w] : ~0ull;
                if (intersect) inW &= outMask[w];
                if (src.d_valid_bits) inW &= src.d_valid_bits[w];
                const U32 base = w * 64u;
                const U32 rem = std::min<U32>(64u, n - base);
                if (rem < 64u) inW &= (1ull << rem) - 1ull;
                U64 outW = 0ull;
                while (inW) {
                    const U32 b = U32(__builtin_ctzll(inW));
                    inW &= (inW - 1ull);
                    const U32 c = src.d_dict_codes[base + b];
                    if (c < d && ((dMask32[c >> 5u] >> (c & 31u)) & 1u) != 0u) {
                        outW |= (1ull << b);
                    }
                }
                outMask[w] = outW;
            }
            return 0;
        }
        StrFastPredArgs applyArgs = allArgs[0];
        applyArgs.flags = 0u;
        applyArgs.hasInMask = (inMask != nullptr) ? 1u : 0u;
        applyArgs.intersect = (intersect != 0u) ? 1u : 0u;
        const size_t threads = ((src.row_count + 63ull) / 64ull) * 64ull;
        if (!m8::dispatch("str_dict_lut_apply_mask", threads,
                          {src.d_dict_codes, src.d_valid_bits, src.d_dict_valid_bits,
                           dictMaskBuf.ptr, inMask, outMask},
                          &applyArgs, sizeof(StrFastPredArgs))) {
            return kLaunch;
        }
        return 0;
    }
    if (isDict && src.dict_cardinality <= 65536u && src.row_count > U64(src.dict_cardinality) * 4ull) {
        return 1;
    }
    // Zero-flush UMA CPU fast path for small flat string tables
    if (!isDict && src.row_count <= 16384ull && !m8::specializationsDisabled() && !m8::shaderValidationEnabled()) {
        const bool anyPending = m8::isPtrPending(src.d_data) || m8::isPtrPending(src.d_offs) ||
                                m8::isPtrPending(src.d_lens) || m8::isPtrPending(src.d_valid_bits) ||
                                m8::isPtrPending(inMask) || m8::isPtrPending(outMask);
        if (!anyPending) {
            const U32 n = U32(src.row_count);
            const U32 nW64 = (n + 63u) / 64u;
            const auto *bytes = static_cast<const uint8_t *>(src.d_data);
            for (U32 w = 0u; w < nW64; ++w) {
                U64 inW = inMask ? inMask[w] : ~0ull;
                if (intersect) inW &= outMask[w];
                if (src.d_valid_bits) inW &= src.d_valid_bits[w];
                const U32 base = w * 64u;
                const U32 rem = std::min<U32>(64u, n - base);
                if (rem < 64u) inW &= (1ull << rem) - 1ull;
                U64 outW = 0ull;
                while (inW) {
                    const U32 b = U32(__builtin_ctzll(inW));
                    inW &= (inW - 1ull);
                    const U32 r = base + b;
                    const U32 beg = src.d_offs[r];
                    const U32 len = src.d_lens ? src.d_lens[r] : (src.d_offs[r + 1u] - beg);
                    bool ok = true;
                    for (U32 i = 0u; i < count; ++i) {
                        bool p = hostEvalFastPred(bytes, beg, len, allArgs[i]);
                        if (p == ((allArgs[i].flags & 8u) != 0u)) { ok = false; break; }
                    }
                    if (ok) outW |= (1ull << b);
                }
                outMask[w] = outW;
            }
            return 0;
        }
    }

    // Each simdgroup owns an exclusive 32-bit output word (word32 = row >> 5), so in-place
    // read-modify-write when inMask == outMask is 100% race-free with zero extra scratch/flush.
    const size_t threads = ((src.row_count + 63ull) / 64ull) * 64ull;
    DevBuf bsTmpMask;
    {
        m8::BatchScope batch;
        for (U32 i = 0u; i < count; ++i) {
            allArgs[i].hasInMask = (i == 0u && inMask != nullptr) ? 1u : 0u;
            allArgs[i].intersect = (intersect != 0u || i > 0u) ? 1u : 0u;
            StrByteStreamArgs bsArgs{};
            const bool monoFlat = (!src.d_lens || monotonicFlat);
            if (isDict && tryBuildByteStreamArgs(src, allArgs[i], monoFlat, bsArgs)) {
                const size_t dMaskBytes = ((size_t(src.dict_cardinality) + 63u) / 64u) * 8u;
                if (!bsTmpMask.alloc(dMaskBytes)) return kAlloc;
                bsArgs.outMode = 0u;
                bsArgs.pred.hasInMask = 0u;
                bsArgs.pred.intersect = 0u;
                const U32 nTiles = (bsArgs.pred.rows + 511u) / 512u;
                const U32 nG = std::min<U32>(1024u, std::max<U32>(1u, nTiles));
                if (!m8::dispatchGroups("str_bytestream_scan", nG, 256u,
                                        {src.d_data, src.d_offs, src.d_lens, src.d_dict_valid_bits, nullptr, bsTmpMask.ptr},
                                        &bsArgs, sizeof(bsArgs))) return kLaunch;
                if (!m8::dispatch("str_dict_lut_apply_mask", threads,
                                  {src.d_dict_codes, src.d_valid_bits, src.d_dict_valid_bits,
                                   bsTmpMask.ptr, (i == 0u) ? inMask : nullptr, outMask},
                                  &allArgs[i], sizeof(StrFastPredArgs))) return kLaunch;
                continue;
            }
            if (!isDict && i == 0u && !inMask && !intersect && tryBuildByteStreamArgs(src, allArgs[i], monoFlat, bsArgs)) {
                bsArgs.outMode = 1u;
                const U32 nTiles = (bsArgs.pred.rows + 511u) / 512u;
                const U32 nG = std::min<U32>(1024u, std::max<U32>(1u, nTiles));
                if (!m8::dispatchGroups("str_bytestream_scan", nG, 256u,
                                        {src.d_data, src.d_offs, src.d_lens, src.d_valid_bits,
                                         (i == 0u) ? inMask : nullptr, outMask},
                                        &bsArgs, sizeof(bsArgs))) return kLaunch;
                continue;
            }
            if (!m8::dispatch("str_pred_bitmask_fast", threads,
                              {src.d_data ? src.d_data : src.d_offs, src.d_offs, src.d_lens,
                               src.d_valid_bits, isDict ? src.d_dict_codes : nullptr,
                               isDict ? src.d_dict_valid_bits : nullptr,
                               (i == 0u) ? inMask : nullptr, outMask},
                              &allArgs[i], sizeof(StrFastPredArgs))) {
                return kLaunch;
            }
        }
    }
    return 0;
}
} // namespace m8

extern "C" int32_t tenzza_string_local_dict_count_pred(const Column *str_col, int32_t op_kind,
                                                       const Pattern *pattern_or_null,
                                                       U64 *h_count_out, int32_t device_id) {
    if (!str_col || !h_count_out || !pattern_or_null || device_id != 0) return kInvalid;
    *h_count_out = 0ull;
    if (str_col->dtype != TENZZA_DTYPE_VARCHAR) return kInvalid;
    if (pattern_or_null->collation_is_non_binary != 0u) return kCollation;
    if (op_kind < 0 || op_kind > 9) return kUnsupported;
    if (str_col->d_indexed_row_ids) return kUnsupported;

    if ((str_col->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
         str_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) && !str_col->d_indexed_row_ids) {
        int32_t nrc = m8::tryCountNativeVarcharPred(str_col, op_kind, pattern_or_null, h_count_out);
        if (nrc <= 0) return nrc;
    }
    Column resolved = *str_col;
    std::shared_ptr<const m8::VarcharEntry> pin;
    if (resolved.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        resolved.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        pin = m8::pinVarchar(resolved);
        if (!pin) return kUnsupported;
        m8::fillVarcharView(*pin, resolved);
    }
    const bool isDict = (resolved.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                         resolved.d_dict_codes != nullptr);
    if (resolved.storage_kind != TENZZA_STORAGE_FLAT && !isDict) return kUnsupported;
    if (!resolved.row_count) return 0;
    if (resolved.row_count > UINT32_MAX || resolved.byte_count > UINT32_MAX) return kUnsupported;

    StrFastPredArgs args{};
    if (!buildFastPredArgs(op_kind, pattern_or_null, args)) return kUnsupported;
    args.rows = U32(resolved.row_count);
    args.isDict = isDict ? 1u : 0u;
    args.hasLens = (resolved.d_lens != nullptr) ? 1u : 0u;
    args.hasValid = (resolved.d_valid_bits != nullptr) ? 1u : 0u;
    args.hasDictValid = (isDict && resolved.d_dict_valid_bits != nullptr) ? 1u : 0u;
    args.byteCount = U32(resolved.byte_count);

    DevBuf totalBuf;
    if (!totalBuf.alloc(8u)) return kAlloc;
    *totalBuf.u64() = 0ull;

    const bool monoFlat = (!resolved.d_lens || (pin && pin->isMonotonicFlat));
    m8::StrByteStreamArgs bsArgs{};
    if (m8::tryBuildByteStreamArgs(resolved, args, monoFlat, bsArgs)) {
        const U32 nTiles = (bsArgs.pred.rows + 511u) / 512u;
        const U32 nGScan = std::min<U32>(1024u, std::max<U32>(1u, nTiles));
        bsArgs.pred.hasInMask = 0u;
        bsArgs.pred.intersect = 0u;
        if (isDict) {
            const size_t maskBytes = ((size_t(resolved.dict_cardinality) + 63u) / 64u) * 8u;
            DevBuf hitMask;
            if (!hitMask.alloc(maskBytes)) return kAlloc;
            bsArgs.outMode = 0u;
            m8::BatchScope batch;
            if (!m8::dispatchGroups("str_bytestream_scan", nGScan, 256u,
                                    {resolved.d_data, resolved.d_offs, resolved.d_lens,
                                     resolved.d_dict_valid_bits, nullptr, hitMask.ptr},
                                    &bsArgs, sizeof(bsArgs))) return kLaunch;
            const U32 nGLut = std::min<U32>(512u, std::max<U32>(1u, U32((resolved.row_count + 4095ull) / 4096ull)));
            if (!m8::dispatchGroups("str_dict_lut_count", nGLut, 256u,
                                    {resolved.d_dict_codes, resolved.d_valid_bits, resolved.d_dict_valid_bits,
                                     hitMask.ptr, totalBuf.ptr},
                                    &args, sizeof(args))) return kLaunch;
        } else {
            bsArgs.outMode = 2u;
            m8::BatchScope batch;
            if (!m8::dispatchGroups("str_bytestream_scan", nGScan, 256u,
                                    {resolved.d_data, resolved.d_offs, resolved.d_lens,
                                     resolved.d_valid_bits, nullptr, totalBuf.ptr},
                                    &bsArgs, sizeof(bsArgs))) return kLaunch;
        }
    } else {
        const U32 numGroups = std::min<U32>(512u, std::max<U32>(1u, U32((resolved.row_count + 4095ull) / 4096ull)));
        if (!m8::dispatchGroups("str_count_pred_fast", numGroups, 256u,
                                {resolved.d_data ? resolved.d_data : resolved.d_offs,
                                 resolved.d_offs, resolved.d_lens, resolved.d_valid_bits,
                                 isDict ? resolved.d_dict_codes : nullptr,
                                 isDict ? resolved.d_dict_valid_bits : nullptr,
                                 totalBuf.ptr},
                                &args, sizeof(args))) {
            return kLaunch;
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
    *h_count_out = *totalBuf.u64();
    return 0;
}

extern "C" int32_t tenzza_string_local_dict_slice_group_agg(
    const Column *str_col, const TenzzaLocalDictSliceAggSpec *spec,
    U64 *h_out_num_groups, Column *out_key_col, U64 **d_out_counts_u64,
    U64 **d_out_sum_len_u64_or_null, Column *out_min_col_or_null,
    Column *out_max_col_or_null, int32_t device_id) try {
    if (!str_col || !spec || !h_out_num_groups || !out_key_col || !d_out_counts_u64 || device_id != 0) {
        return kInvalid;
    }
    *h_out_num_groups = 0ull;
    *out_key_col = {};
    out_key_col->dtype = TENZZA_DTYPE_VARCHAR;
    out_key_col->storage_kind = TENZZA_STORAGE_FLAT;
    *d_out_counts_u64 = nullptr;
    if (d_out_sum_len_u64_or_null) *d_out_sum_len_u64_or_null = nullptr;
    if (out_min_col_or_null) {
        *out_min_col_or_null = {};
        out_min_col_or_null->dtype = TENZZA_DTYPE_VARCHAR;
        out_min_col_or_null->storage_kind = TENZZA_STORAGE_FLAT;
    }
    if (out_max_col_or_null) {
        *out_max_col_or_null = {};
        out_max_col_or_null->dtype = TENZZA_DTYPE_VARCHAR;
        out_max_col_or_null->storage_kind = TENZZA_STORAGE_FLAT;
    }

    if (spec->collation_is_non_binary != 0u ||
        (spec->slice_or_null && spec->slice_or_null->collation_is_non_binary != 0u) ||
        (spec->pred_op_kind >= 0 && spec->pred_pattern_or_null &&
         spec->pred_pattern_or_null->collation_is_non_binary != 0u)) {
        return kCollation;
    }
    if (str_col->dtype != TENZZA_DTYPE_VARCHAR) return kInvalid;
    const int xop = spec->xform_op_kind;
    if (xop != TENZZA_STR_OP_HOST_EXTRACT && xop != TENZZA_STR_OP_SUBSTRING_UTF8 &&
        xop != TENZZA_STR_OP_TRIM_WS && xop != TENZZA_STR_OP_LTRIM_WS &&
        xop != TENZZA_STR_OP_RTRIM_WS) {
        return kUnsupported;
    }
    constexpr U32 kAllFlags = TENZZA_LD_AGG_FLAG_SUM_LEN_UTF8 | TENZZA_LD_AGG_FLAG_SUM_LEN_BYTES |
                              TENZZA_LD_AGG_FLAG_MIN_SRC | TENZZA_LD_AGG_FLAG_MAX_SRC |
                              TENZZA_LD_AGG_FLAG_FILTER_NEQ_EMPTY;
    if ((spec->agg_flags & ~kAllFlags) != 0u) return kUnsupported;
    if ((spec->agg_flags & TENZZA_LD_AGG_FLAG_SUM_LEN_UTF8) &&
        (spec->agg_flags & TENZZA_LD_AGG_FLAG_SUM_LEN_BYTES)) return kInvalid;
    if (str_col->d_indexed_row_ids) return kUnsupported;

    Column resolved = *str_col;
    std::shared_ptr<const m8::VarcharEntry> pin;
    if (resolved.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        resolved.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        pin = m8::pinVarchar(resolved);
        if (!pin) return kUnsupported;
        m8::fillVarcharView(*pin, resolved);
    }
    const bool isDict = (resolved.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                         resolved.d_dict_codes != nullptr);
    if (resolved.storage_kind != TENZZA_STORAGE_FLAT && !isDict) return kUnsupported;
    if (!resolved.row_count) return 0;
    if (resolved.row_count > UINT32_MAX || resolved.byte_count > UINT32_MAX) return kUnsupported;

    StrSliceAggArgs args{};
    args.rows = U32(resolved.row_count);
    args.xformOp = U32(xop);
    args.aggFlags = spec->agg_flags;
    args.hasPred = (spec->pred_op_kind >= 0) ? 1u : 0u;
    args.isDict = isDict ? 1u : 0u;
    args.hasLens = (resolved.d_lens != nullptr) ? 1u : 0u;
    args.hasValid = (resolved.d_valid_bits != nullptr) ? 1u : 0u;
    args.hasDictValid = (isDict && resolved.d_dict_valid_bits != nullptr) ? 1u : 0u;
    args.byteCount = U32(resolved.byte_count);
    args.minGroupCount = spec->min_group_count;
    if (xop == TENZZA_STR_OP_HOST_EXTRACT) {
        if (!spec->capture_or_null || !buildCaptureArgsLocal(*spec->capture_or_null, args.cap)) return kInvalid;
    } else if (xop == TENZZA_STR_OP_SUBSTRING_UTF8) {
        if (!spec->slice_or_null) return kInvalid;
        args.sliceStart = spec->slice_or_null->start_pos;
        args.sliceCount = spec->slice_or_null->slice_len;
        args.sliceIsUtf8 = spec->slice_or_null->is_utf8 ? 1u : 0u;
    }

    DevBuf predBuf;
    if (args.hasPred) {
        StrFastPredArgs pa{};
        if (!buildFastPredArgs(spec->pred_op_kind, spec->pred_pattern_or_null, pa)) return kUnsupported;
        if (!predBuf.alloc(sizeof(StrFastPredArgs))) return kAlloc;
        std::memcpy(predBuf.ptr, &pa, sizeof(StrFastPredArgs));
    }

    const bool needSumLen = ((spec->agg_flags & (TENZZA_LD_AGG_FLAG_SUM_LEN_UTF8 | TENZZA_LD_AGG_FLAG_SUM_LEN_BYTES)) != 0u) &&
                            d_out_sum_len_u64_or_null != nullptr;
    const bool needMin = ((spec->agg_flags & TENZZA_LD_AGG_FLAG_MIN_SRC) != 0u) && out_min_col_or_null != nullptr;
    const bool needMax = ((spec->agg_flags & TENZZA_LD_AGG_FLAG_MAX_SRC) != 0u) && out_max_col_or_null != nullptr;

    DevBuf htRep, htCount, htSumLen, htMinPfx, htMinRow, htMaxPfx, htMaxRow, nullCntBuf, ovfBuf;
    DevBuf rowHashBuf, rowSpanBuf, cmsBuf;
    if (!nullCntBuf.alloc(8u) || !ovfBuf.alloc(4u)) return kAlloc;

    const bool useCms = (spec->min_group_count >= 256ull && resolved.row_count >= 65536ull);
    U64 htCap = std::clamp<U64>(std::bit_ceil(std::min<U64>(resolved.row_count, 1ull << 20)), 4096ull, 1ull << 21);
    if (useCms) {
        const U32 cmsSize = 131072u; // 512 KB L2-resident CMS!
        if (!rowHashBuf.alloc(size_t(resolved.row_count) * 4u) ||
            !rowSpanBuf.alloc(size_t(resolved.row_count) * 4u) ||
            !cmsBuf.alloc(size_t(cmsSize) * 4u)) return kAlloc;
        args.cmsMask = cmsSize - 1u;
        {
            m8::BatchScope batch;
            if (!m8::fillZero(cmsBuf.ptr, size_t(cmsSize) * 4u) || !m8::fillZero(nullCntBuf.ptr, 8u)) return kLaunch;
            const U32 cmsGroups = std::min<U32>(512u, std::max<U32>(1u, U32((resolved.row_count + 255ull) / 256ull)));
            if (!m8::dispatchGroups("str_slice_cms_hist", cmsGroups, 256u,
                                    {resolved.d_data ? resolved.d_data : resolved.d_offs,
                                     resolved.d_offs, resolved.d_lens, resolved.d_valid_bits,
                                     isDict ? resolved.d_dict_codes : nullptr,
                                     isDict ? resolved.d_dict_valid_bits : nullptr,
                                     rowHashBuf.ptr, cmsBuf.ptr, nullCntBuf.ptr, predBuf.ptr,
                                     rowSpanBuf.ptr},
                                    &args, sizeof(args))) return kLaunch;
        }
        if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
        U32 heavyBuckets = 0u;
        const U32 *cp = cmsBuf.u32();
        for (U32 i = 0u; i < cmsSize; ++i) {
            if (U64(cp[i]) >= spec->min_group_count) ++heavyBuckets;
        }
        // Only at most rows / min_group_count groups can possibly survive -> tiny L2-resident HT!
        U64 maxSurvivors = std::max<U64>(U64(heavyBuckets) * 2ull, resolved.row_count / spec->min_group_count + 64ull);
        htCap = std::clamp<U64>(std::bit_ceil(maxSurvivors * 4ull), 2048ull, 1ull << 20);
    }

    bool built = false;
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (!htRep.alloc(size_t(htCap) * 4u) || !htCount.alloc(size_t(htCap) * 8u)) return kAlloc;
        if (needSumLen && !htSumLen.alloc(size_t(htCap) * 8u)) return kAlloc;
        if (needMin && (!htMinPfx.alloc(size_t(htCap) * 8u) || !htMinRow.alloc(size_t(htCap) * 4u))) return kAlloc;
        if (needMax && (!htMaxPfx.alloc(size_t(htCap) * 8u) || !htMaxRow.alloc(size_t(htCap) * 4u))) return kAlloc;
        args.htMask = U32(htCap - 1ull);
        {
            m8::BatchScope batch;
            if (!m8::fillZero(htRep.ptr, size_t(htCap) * 4u) ||
                !m8::fillZero(htCount.ptr, size_t(htCap) * 8u) ||
                (!useCms && !m8::fillZero(nullCntBuf.ptr, 8u)) ||
                !m8::fillZero(ovfBuf.ptr, 4u)) return kLaunch;
            if (needSumLen && !m8::fillZero(htSumLen.ptr, size_t(htCap) * 8u)) return kLaunch;
            if (needMin && (!m8::fillByte(htMinPfx.ptr, 0xFFu, size_t(htCap) * 8u) ||
                            !m8::fillByte(htMinRow.ptr, 0xFFu, size_t(htCap) * 4u))) return kLaunch;
            if (needMax && (!m8::fillZero(htMaxPfx.ptr, size_t(htCap) * 8u) ||
                            !m8::fillByte(htMaxRow.ptr, 0xFFu, size_t(htCap) * 4u))) return kLaunch;
            const U32 accGroups = std::min<U32>(512u, std::max<U32>(1u, U32((resolved.row_count + 255ull) / 256ull)));
            if (!m8::dispatchGroups("str_slice_group_agg_accum", accGroups, 256u,
                                    {resolved.d_data ? resolved.d_data : resolved.d_offs,
                                     resolved.d_offs, resolved.d_lens, resolved.d_valid_bits,
                                     isDict ? resolved.d_dict_codes : nullptr,
                                     isDict ? resolved.d_dict_valid_bits : nullptr,
                                     htRep.ptr, htCount.ptr, needSumLen ? htSumLen.ptr : nullptr,
                                     needMin ? htMinPfx.ptr : nullptr, needMin ? htMinRow.ptr : nullptr,
                                     needMax ? htMaxPfx.ptr : nullptr, needMax ? htMaxRow.ptr : nullptr,
                                     nullCntBuf.ptr, ovfBuf.ptr, predBuf.ptr,
                                     useCms ? rowHashBuf.ptr : nullptr, useCms ? cmsBuf.ptr : nullptr,
                                     useCms ? rowSpanBuf.ptr : nullptr},
                                    &args, sizeof(args))) {
                return kLaunch;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
        if (*ovfBuf.u32() == 0u) { built = true; break; }
        if (htCap >= (1ull << 23)) return kUnsupported;
        htCap *= 2ull;
    }
    if (!built) return kUnsupported;

    // Compact groups passing min_group_count
    U32 maxOut = U32(std::min<U64>(htCap, 1ull << 20));
    DevBuf outGroups, outTotalBuf;
    if (!outGroups.alloc(size_t(maxOut) * sizeof(StrSliceCompactOut)) || !outTotalBuf.alloc(4u)) return kAlloc;
    *outTotalBuf.u32() = 0u;
    U32 compactCfg[4] = {U32(htCap), maxOut, U32(spec->min_group_count), U32(spec->min_group_count >> 32u)};
    if (!m8::dispatch("str_slice_group_agg_compact", htCap,
                      {htRep.ptr, htCount.ptr, needSumLen ? htSumLen.ptr : nullptr,
                       needMin ? htMinRow.ptr : nullptr, needMax ? htMaxRow.ptr : nullptr,
                       outGroups.ptr, outTotalBuf.ptr},
                      compactCfg, sizeof(compactCfg))) {
        return kLaunch;
    }
    if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
    U32 totalFound = *outTotalBuf.u32();
    if (totalFound > maxOut) {
        maxOut = totalFound;
        if (!outGroups.alloc(size_t(maxOut) * sizeof(StrSliceCompactOut))) return kAlloc;
        *outTotalBuf.u32() = 0u;
        compactCfg[1] = maxOut;
        if (!m8::dispatch("str_slice_group_agg_compact", htCap,
                          {htRep.ptr, htCount.ptr, needSumLen ? htSumLen.ptr : nullptr,
                           needMin ? htMinRow.ptr : nullptr, needMax ? htMaxRow.ptr : nullptr,
                           outGroups.ptr, outTotalBuf.ptr},
                          compactCfg, sizeof(compactCfg))) return kLaunch;
        if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
    }

    const U64 nullCnt = *nullCntBuf.u64();
    const bool emitNullGroup = (nullCnt > 0ull && nullCnt >= spec->min_group_count);
    const U32 G = totalFound + (emitNullGroup ? 1u : 0u);
    if (G == 0u) {
        *h_out_num_groups = 0ull;
        return 0;
    }

    const auto *grps = static_cast<const StrSliceCompactOut *>(outGroups.ptr);
    const auto *srcData = static_cast<const uint8_t *>(resolved.d_data);
    const U32 *srcOffs = resolved.d_offs;
    const U32 *srcLens = resolved.d_lens;

    std::vector<U32> keyOffs(G, 0u), keyLens(G, 0u), minOffs(needMin ? G : 0u, 0u), minLens(needMin ? G : 0u, 0u);
    std::vector<U32> maxOffs(needMax ? G : 0u, 0u), maxLens(needMax ? G : 0u, 0u);
    std::vector<uint8_t> validFlags(G, 1u);

    DevBuf dCounts, dSumLen;
    if (!dCounts.alloc(size_t(G) * 8u)) return kAlloc;
    if (needSumLen && !dSumLen.alloc(size_t(G) * 8u)) return kAlloc;
    U64 *cntPtr = dCounts.u64();
    U64 *sumPtr = needSumLen ? dSumLen.u64() : nullptr;

    for (U32 i = 0u; i < totalFound; ++i) {
        const auto &g = grps[i];
        cntPtr[i] = g.count;
        if (sumPtr) sumPtr[i] = g.sumLen;
        U32 rBeg = srcOffs[g.repIdx];
        U32 rLen = srcLens ? srcLens[g.repIdx] : (srcOffs[g.repIdx + 1u] - rBeg);
        hostComputeSliceSpan(srcData, rBeg, rLen, args, keyOffs[i], keyLens[i]);
        if (needMin) {
            U32 mIdx = (g.minIdx != 0xFFFFFFFFu) ? g.minIdx : g.repIdx;
            minOffs[i] = srcOffs[mIdx];
            minLens[i] = srcLens ? srcLens[mIdx] : (srcOffs[mIdx + 1u] - minOffs[i]);
        }
        if (needMax) {
            U32 mIdx = (g.maxIdx != 0xFFFFFFFFu) ? g.maxIdx : g.repIdx;
            maxOffs[i] = srcOffs[mIdx];
            maxLens[i] = srcLens ? srcLens[mIdx] : (srcOffs[mIdx + 1u] - maxOffs[i]);
        }
    }
    if (emitNullGroup) {
        U32 i = totalFound;
        validFlags[i] = 0u;
        cntPtr[i] = nullCnt;
        if (sumPtr) sumPtr[i] = 0ull;
    }

    if (!packVarcharSpansToOwned(srcData, keyOffs, keyLens, validFlags, emitNullGroup, *out_key_col)) {
        return kAlloc;
    }
    if (needMin && !packVarcharSpansToOwned(srcData, minOffs, minLens, validFlags, emitNullGroup, *out_min_col_or_null)) {
        if (out_key_col->d_data) tenzza_device_free(out_key_col->d_data, 0);
        if (out_key_col->d_offs) tenzza_device_free(out_key_col->d_offs, 0);
        if (out_key_col->d_lens) tenzza_device_free(out_key_col->d_lens, 0);
        if (out_key_col->d_valid_bits) tenzza_device_free(out_key_col->d_valid_bits, 0);
        *out_key_col = {};
        return kAlloc;
    }
    if (needMax && !packVarcharSpansToOwned(srcData, maxOffs, maxLens, validFlags, emitNullGroup, *out_max_col_or_null)) {
        if (out_key_col->d_data) tenzza_device_free(out_key_col->d_data, 0);
        if (out_key_col->d_offs) tenzza_device_free(out_key_col->d_offs, 0);
        if (out_key_col->d_lens) tenzza_device_free(out_key_col->d_lens, 0);
        if (out_key_col->d_valid_bits) tenzza_device_free(out_key_col->d_valid_bits, 0);
        *out_key_col = {};
        if (needMin) {
            if (out_min_col_or_null->d_data) tenzza_device_free(out_min_col_or_null->d_data, 0);
            if (out_min_col_or_null->d_offs) tenzza_device_free(out_min_col_or_null->d_offs, 0);
            if (out_min_col_or_null->d_lens) tenzza_device_free(out_min_col_or_null->d_lens, 0);
            if (out_min_col_or_null->d_valid_bits) tenzza_device_free(out_min_col_or_null->d_valid_bits, 0);
            *out_min_col_or_null = {};
        }
        return kAlloc;
    }

    *d_out_counts_u64 = static_cast<U64 *>(dCounts.release());
    if (needSumLen) *d_out_sum_len_u64_or_null = static_cast<U64 *>(dSumLen.release());
    *h_out_num_groups = G;
    return 0;
} catch (...) {
    return kAlloc;
}

extern "C" int32_t tenzza_string_bloom_topk(const Column *str_col,
                                            const U64 *d_filter_bitmask_or_null,
                                            uint8_t collation_is_non_binary,
                                            TenzzaStringBloomTopKResult *result_inout,
                                            int32_t device_id) try {
    if (collation_is_non_binary != 0u) return kCollation;
    if (!str_col || !result_inout || device_id != 0) return kInvalid;
    if (str_col->dtype != TENZZA_DTYPE_VARCHAR) return kInvalid;

    result_inout->out_count = 0u;
    if (result_inout->limit_k == 0u) return 0;
    if (result_inout->capacity > 0u && (!result_inout->h_winner_row_ids || !result_inout->h_winner_counts)) {
        return kInvalid;
    }

    Column resolved = *str_col;
    std::shared_ptr<const m8::VarcharEntry> pin;
    DevBuf matData, matOffs, matLens, matValid;
    if (resolved.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        resolved.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        pin = m8::pinVarchar(resolved);
        if (!pin) return kInvalid;
        m8::fillVarcharView(*pin, resolved);
    }
    if (resolved.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (resolved.row_count == 0ull) return 0;
        const U64 n = resolved.row_count;
        if (!matOffs.alloc((size_t(n) + 1u) * 4u) || !matLens.alloc(size_t(n) * 4u) ||
            !matValid.alloc(((size_t(n) + 63u) / 64u) * 8u)) return kAlloc;
        Column flatV{};
        flatV.dtype = TENZZA_DTYPE_VARCHAR;
        flatV.storage_kind = TENZZA_STORAGE_FLAT;
        flatV.row_count = n;
        flatV.d_offs = matOffs.u32();
        flatV.d_lens = matLens.u32();
        flatV.d_valid_bits = matValid.u64();
        if (tenzza_prim_gather(&resolved, nullptr, n, 0, &flatV, 0)) return kInvalid;
        if (flatV.byte_count) {
            if (!matData.alloc(flatV.byte_count)) return kAlloc;
            flatV.d_data = matData.ptr;
            if (tenzza_prim_gather(&resolved, nullptr, n, 0, &flatV, 0)) return kInvalid;
        }
        resolved = flatV;
    }
    if (resolved.storage_kind != TENZZA_STORAGE_FLAT) return kInvalid;

    const U64 rows = resolved.row_count;
    if (!rows || U64(result_inout->offset_m) >= rows) return 0;
    if (rows > 0xFFFFFFFEull || resolved.byte_count > UINT32_MAX) return kInvalid;
    if (!resolved.d_offs || (resolved.byte_count && !resolved.d_data)) return kInvalid;

    const U64 targetK = std::min<U64>(U64(result_inout->offset_m) + U64(result_inout->limit_k), rows);
    const U32 cmsSize = U32(std::clamp<U64>(std::bit_ceil(std::min<U64>(rows, 1ull << 19)), 4096ull, 1ull << 19));
    DevBuf rowHash, cmsBuf, oobBuf, ovfBuf, outTotalBuf;
    if (!rowHash.alloc(size_t(rows) * 4u) || !cmsBuf.alloc(size_t(cmsSize) * 4u) ||
        !oobBuf.alloc(4u) || !ovfBuf.alloc(4u) || !outTotalBuf.alloc(4u)) return kAlloc;

    StrBloomTopKArgs args{};
    args.rows = U32(rows);
    args.cmsMask = cmsSize - 1u;
    args.hasFilter = (d_filter_bitmask_or_null != nullptr) ? 1u : 0u;
    args.hasValid = (resolved.d_valid_bits != nullptr) ? 1u : 0u;
    args.hasLens = (resolved.d_lens != nullptr) ? 1u : 0u;
    args.byteCount = U32(resolved.byte_count);

    {
        m8::BatchScope batch;
        if (!m8::fillZero(cmsBuf.ptr, size_t(cmsSize) * 4u) || !m8::fillZero(oobBuf.ptr, 4u)) return kLaunch;
        if (!m8::dispatch("str_bloom_topk_hist", rows,
                          {resolved.d_data ? resolved.d_data : resolved.d_offs,
                           resolved.d_offs, resolved.d_lens, resolved.d_valid_bits,
                           d_filter_bitmask_or_null, rowHash.ptr, cmsBuf.ptr, oobBuf.ptr,
                           nullptr, nullptr},
                          &args, sizeof(args))) return kLaunch;
    }
    if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
    if (*oobBuf.u32() != 0u) return kInvalid;

    // Pick a conservative threshold from the L2-resident CMS histogram (exactness verified after Pass 2!)
    const U32 *cmsPtr = cmsBuf.u32();
    U32 maxCms = 0u;
    std::vector<U32> topCms;
    const size_t sampleK = std::min<size_t>(size_t(cmsSize), std::max<size_t>(size_t(targetK) * 4u, 64u));
    topCms.reserve(sampleK * 2u);
    for (U32 i = 0u; i < cmsSize; ++i) {
        U32 c = cmsPtr[i];
        if (c > maxCms) maxCms = c;
    }
    if (maxCms == 0u) return 0; // no active non-null rows

    U32 threshold = 1u;
    if (rows >= 16384ull && maxCms >= 8u && targetK <= 4096ull) {
        // Collect top bucket frequencies >= 2 to choose an aggressive yet safe heavy-hitter cutoff
        U32 cut = std::max<U32>(2u, maxCms / 256u);
        for (U32 i = 0u; i < cmsSize; ++i) {
            if (cmsPtr[i] >= cut) topCms.push_back(cmsPtr[i]);
        }
        if (topCms.size() >= sampleK) {
            std::nth_element(topCms.begin(), topCms.begin() + sampleK - 1u, topCms.end(), std::greater<U32>());
            threshold = std::max<U32>(2u, topCms[sampleK - 1u] / 2u);
        } else if (!topCms.empty()) {
            threshold = 2u;
        }
    }

    const auto *strBytes = static_cast<const uint8_t *>(resolved.d_data);
    const U32 *strOffs = resolved.d_offs;
    const U32 *strLens = resolved.d_lens;

    struct Cand { U32 rep; U64 cnt; U32 off; U32 len; };
    std::vector<Cand> cands;

    for (int round = 0; round < 2; ++round) {
        U32 activeBuckets = 0u;
        for (U32 i = 0u; i < cmsSize; ++i) {
            if (cmsPtr[i] >= threshold) ++activeBuckets;
        }
        U64 estGroups = (threshold <= 1u)
                            ? std::min<U64>(rows, U64(activeBuckets) * 4ull + 1024ull)
                            : std::min<U64>(rows, U64(activeBuckets) * 2ull + 1024ull);
        U64 htCap = std::clamp<U64>(std::bit_ceil(estGroups * 2ull), 4096ull, 1ull << 24);
        DevBuf htRep, htCount;
        bool htOk = false;
        for (int grow = 0; grow < 5; ++grow) {
            if (!htRep.alloc(size_t(htCap) * 4u) || !htCount.alloc(size_t(htCap) * 8u)) return kAlloc;
            args.htMask = U32(htCap - 1ull);
            args.threshold = threshold;
            {
                m8::BatchScope batch;
                if (!m8::fillZero(htRep.ptr, size_t(htCap) * 4u) ||
                    !m8::fillZero(htCount.ptr, size_t(htCap) * 8u) ||
                    !m8::fillZero(ovfBuf.ptr, 4u)) return kLaunch;
                if (!m8::dispatch("str_bloom_topk_exact", rows,
                                  {resolved.d_data ? resolved.d_data : resolved.d_offs,
                                   resolved.d_offs, resolved.d_lens, rowHash.ptr, cmsBuf.ptr,
                                   htRep.ptr, htCount.ptr, ovfBuf.ptr},
                                  &args, sizeof(args))) return kLaunch;
            }
            if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
            if (*ovfBuf.u32() == 0u) { htOk = true; break; }
            if (htCap >= (1ull << 24)) return kAlloc;
            htCap *= 2ull;
        }
        if (!htOk) return kLaunch;

        U32 maxOut = U32(std::min<U64>(htCap, 1ull << 22));
        DevBuf outReps, outCounts;
        if (!outReps.alloc(size_t(maxOut) * 4u) || !outCounts.alloc(size_t(maxOut) * 8u)) return kAlloc;
        *outTotalBuf.u32() = 0u;
        U32 cCfg[2] = {U32(htCap), maxOut};
        if (!m8::dispatch("str_bloom_topk_compact", htCap,
                          {htRep.ptr, htCount.ptr, outReps.ptr, outCounts.ptr, outTotalBuf.ptr},
                          cCfg, sizeof(cCfg))) return kLaunch;
        if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
        U32 gCount = *outTotalBuf.u32();
        if (gCount > maxOut) {
            maxOut = gCount;
            if (!outReps.alloc(size_t(maxOut) * 4u) || !outCounts.alloc(size_t(maxOut) * 8u)) return kAlloc;
            *outTotalBuf.u32() = 0u;
            cCfg[1] = maxOut;
            if (!m8::dispatch("str_bloom_topk_compact", htCap,
                              {htRep.ptr, htCount.ptr, outReps.ptr, outCounts.ptr, outTotalBuf.ptr},
                              cCfg, sizeof(cCfg))) return kLaunch;
            if (m8::hasPendingWork() && !m8::flush()) return kLaunch;
        }

        const U32 *rp = outReps.u32();
        const U64 *cp = outCounts.u64();
        cands.resize(gCount);
        for (U32 i = 0u; i < gCount; ++i) {
            U32 r = rp[i];
            U32 beg = strOffs[r];
            U32 len = strLens ? strLens[r] : (strOffs[r + 1u] - beg);
            cands[i] = Cand{r, cp[i], beg, len};
        }

        auto candLess = [strBytes](const Cand &a, const Cand &b) {
            if (a.cnt != b.cnt) return a.cnt > b.cnt;
            U32 mn = std::min(a.len, b.len);
            if (mn) {
                int cmp = std::memcmp(strBytes + a.off, strBytes + b.off, mn);
                if (cmp != 0) return cmp < 0;
            }
            if (a.len != b.len) return a.len < b.len;
            return a.rep < b.rep;
        };

        const size_t keepN = std::min<size_t>(cands.size(), size_t(targetK));
        if (keepN > 0u && keepN < cands.size()) {
            std::partial_sort(cands.begin(), cands.begin() + keepN, cands.end(), candLess);
        } else {
            std::sort(cands.begin(), cands.end(), candLess);
        }

        // Exactness certification: since cms[h] >= true_count for all strings, every string
        // with true_count >= threshold is GUARANTEED present in cands!
        if (threshold <= 1u || (cands.size() >= size_t(targetK) && cands[size_t(targetK) - 1u].cnt >= U64(threshold))) {
            break;
        }
        threshold = 1u; // Fall back to exact full pass
    }

    const U64 off = U64(result_inout->offset_m);
    if (off >= cands.size()) {
        result_inout->out_count = 0u;
        return 0;
    }
    const U64 avail = std::min<U64>(U64(result_inout->limit_k), U64(cands.size()) - off);
    if (avail > U64(result_inout->capacity)) {
        result_inout->out_count = U32(avail);
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    for (U64 i = 0ull; i < avail; ++i) {
        result_inout->h_winner_row_ids[i] = cands[size_t(off + i)].rep;
        result_inout->h_winner_counts[i] = cands[size_t(off + i)].cnt;
    }
    result_inout->out_count = U32(avail);
    return 0;
} catch (...) {
    return kAlloc;
}

namespace m8 {
// Fast general 1-key VARCHAR COUNT(*) DESC LIMIT K grouped aggregation via 2-pass Bloom/CMS Top-K.
// Returns 0 on success, <0 on error, >0 to delegate to generic bounded().
int tryFastVarcharTopK(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                       TenzzaAggResultDesc &out) {
    if (plan.num_keys != 1u || plan.num_aggs != 1u || !plan.has_limit) return 1;
    if (plan.keys[0].is_expr || plan.keys[0].col_idx >= input.num_cols) return 1;
    const Column &keyCol = input.cols[plan.keys[0].col_idx];
    if (keyCol.dtype != TENZZA_DTYPE_VARCHAR || keyCol.storage_kind != TENZZA_STORAGE_FLAT ||
        keyCol.d_indexed_row_ids != nullptr) return 1;
    if (plan.aggs[0].agg_op != TENZZA_AGG_OP_COUNT_STAR || plan.aggs[0].has_filter_mask) return 1;
    if (plan.order_by_agg_idx != 0u || (plan.order_desc & 0x01u) == 0u) return 1;
    if (out.out_agg_cols[0].dtype != TENZZA_DTYPE_I64 && out.out_agg_cols[0].dtype != TENZZA_DTYPE_U64) return 1;
    const uint8_t secFlags = plan._pad[0];
    const uint8_t secKeyIdx = plan._pad[1];
    bool secKeyDesc = false;
    bool secNullsFirst = false;
    if ((secFlags & 0x01u) != 0u) {
        if (secKeyIdx != 0u) return 1;
        secKeyDesc = (secFlags & 0x02u) != 0u;
        secNullsFirst = (secFlags & 0x04u) != 0u;
    }
    const U64 rows = input.row_count;
    if (rows < 16384ull || rows > 0xFFFFFFFEull || keyCol.byte_count > UINT32_MAX) return 1;
    const U64 targetK = plan.offset_m + plan.limit_k;
    if (targetK == 0ull || targetK > 4096ull || !keyCol.d_offs) return 1;
    if (keyCol.byte_count && !keyCol.d_data) return 1;

    const U32 cmsSize = U32(std::clamp<U64>(std::bit_ceil(std::min<U64>(rows, 1ull << 19)), 4096ull, 1ull << 19));
    DevBuf rowHash, cmsBuf, oobBuf, ovfBuf, outTotalBuf, nullCntBuf, nullRepBuf;
    if (!rowHash.alloc(size_t(rows) * 4u) || !cmsBuf.alloc(size_t(cmsSize) * 4u) ||
        !oobBuf.alloc(4u) || !ovfBuf.alloc(4u) || !outTotalBuf.alloc(4u) ||
        !nullCntBuf.alloc(8u) || !nullRepBuf.alloc(4u)) return TENZZA_AGG_ERR_DEVICE_ALLOC;

    StrBloomTopKArgs args{};
    args.rows = U32(rows);
    args.cmsMask = cmsSize - 1u;
    args.hasFilter = (plan.d_global_filter_bitmask_or_null != nullptr) ? 1u : 0u;
    args.hasValid = (keyCol.d_valid_bits != nullptr) ? 1u : 0u;
    args.hasLens = (keyCol.d_lens != nullptr) ? 1u : 0u;
    args.byteCount = U32(keyCol.byte_count);

    {
        m8::BatchScope batch;
        if (!m8::fillZero(cmsBuf.ptr, size_t(cmsSize) * 4u) || !m8::fillZero(oobBuf.ptr, 4u) ||
            !m8::fillZero(nullCntBuf.ptr, 8u) || !m8::fillByte(nullRepBuf.ptr, 0xFFu, 4u)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (!m8::dispatch("str_bloom_topk_hist", rows,
                          {keyCol.d_data ? keyCol.d_data : keyCol.d_offs,
                           keyCol.d_offs, keyCol.d_lens, keyCol.d_valid_bits,
                           plan.d_global_filter_bitmask_or_null, rowHash.ptr, cmsBuf.ptr,
                           oobBuf.ptr, nullCntBuf.ptr, nullRepBuf.ptr},
                          &args, sizeof(args))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    if (*oobBuf.u32() != 0u) return 1;

    const U64 nullCnt = *nullCntBuf.u64();
    const U32 nullRep = *nullRepBuf.u32();
    const U32 *cmsPtr = cmsBuf.u32();
    U32 maxCms = 0u;
    for (U32 i = 0u; i < cmsSize; ++i) maxCms = std::max(maxCms, cmsPtr[i]);

    struct Cand { U32 rep; U64 cnt; U32 off; U32 len; bool isNull; };
    std::vector<Cand> cands;
    const auto *strBytes = static_cast<const uint8_t *>(keyCol.d_data);
    const U32 *strOffs = keyCol.d_offs;
    const U32 *strLens = keyCol.d_lens;

    if (maxCms > 0u) {
        U32 threshold = 1u;
        const size_t sampleK = std::min<size_t>(size_t(cmsSize), std::max<size_t>(size_t(targetK) * 4u, 64u));
        if (maxCms >= 8u) {
            std::vector<U32> topCms;
            topCms.reserve(sampleK * 2u);
            U32 cut = std::max<U32>(2u, maxCms / 256u);
            for (U32 i = 0u; i < cmsSize; ++i) {
                if (cmsPtr[i] >= cut) topCms.push_back(cmsPtr[i]);
            }
            if (topCms.size() >= sampleK) {
                std::nth_element(topCms.begin(), topCms.begin() + sampleK - 1u, topCms.end(), std::greater<U32>());
                threshold = std::max<U32>(2u, topCms[sampleK - 1u] / 2u);
            } else if (!topCms.empty()) {
                threshold = 2u;
            }
        }

        for (int round = 0; round < 2; ++round) {
            U32 activeBuckets = 0u;
            for (U32 i = 0u; i < cmsSize; ++i) {
                if (cmsPtr[i] >= threshold) ++activeBuckets;
            }
            U64 estGroups = (threshold <= 1u)
                                ? std::min<U64>(rows, U64(activeBuckets) * 4ull + 1024ull)
                                : std::min<U64>(rows, U64(activeBuckets) * 2ull + 1024ull);
            U64 htCap = std::clamp<U64>(std::bit_ceil(estGroups * 2ull), 4096ull, 1ull << 24);
            DevBuf htRep, htCount, outReps, outCounts, indBuf;
            if (!indBuf.alloc(16u)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            U32 maxOut = 0u;
            U32 cCfg[2] = {0u, 0u};
            bool htOk = false;
            for (int grow = 0; grow < 5; ++grow) {
                maxOut = U32(std::min<U64>(htCap, 1ull << 22));
                if (!htRep.alloc(size_t(htCap) * 4u) || !htCount.alloc(size_t(htCap) * 8u) ||
                    !outReps.alloc(size_t(maxOut) * 4u) || !outCounts.alloc(size_t(maxOut) * 8u)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
                args.htMask = U32(htCap - 1ull);
                args.threshold = threshold;
                cCfg[0] = U32(htCap);
                cCfg[1] = maxOut;
                {
                    m8::BatchScope batch;
                    if (!m8::fillZero(htRep.ptr, size_t(htCap) * 4u) ||
                        !m8::fillZero(htCount.ptr, size_t(htCap) * 8u) ||
                        !m8::fillZero(ovfBuf.ptr, 4u) ||
                        !m8::fillZero(outTotalBuf.ptr, 4u)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    if (!m8::dispatch("str_bloom_topk_exact", rows,
                                      {keyCol.d_data ? keyCol.d_data : keyCol.d_offs,
                                       keyCol.d_offs, keyCol.d_lens, rowHash.ptr, cmsBuf.ptr,
                                       htRep.ptr, htCount.ptr, ovfBuf.ptr},
                                      &args, sizeof(args))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    struct { U32 groups, checkCount, maxAllowed, pad; } indCfg{
                        U32((htCap + 255ull) / 256ull), 0u, 0u, 0u};
                    if (!m8::dispatch("prim_make_indirect_if_zero", 1u,
                                      {ovfBuf.ptr, nullptr, indBuf.ptr},
                                      &indCfg, sizeof(indCfg))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    if (!m8::dispatchIndirect("str_bloom_topk_compact", indBuf.ptr, 256u,
                                              {htRep.ptr, htCount.ptr, outReps.ptr, outCounts.ptr, outTotalBuf.ptr},
                                              cCfg, sizeof(cCfg))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                if (*ovfBuf.u32() == 0u) { htOk = true; break; }
                if (htCap >= (1ull << 24)) return 1;
                htCap *= 2ull;
            }
            if (!htOk) return 1;
            U32 gCount = *outTotalBuf.u32();
            if (gCount > maxOut) {
                maxOut = gCount;
                if (!outReps.alloc(size_t(maxOut) * 4u) || !outCounts.alloc(size_t(maxOut) * 8u)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
                *outTotalBuf.u32() = 0u;
                cCfg[1] = maxOut;
                if (!m8::dispatch("str_bloom_topk_compact", htCap,
                                  {htRep.ptr, htCount.ptr, outReps.ptr, outCounts.ptr, outTotalBuf.ptr},
                                  cCfg, sizeof(cCfg))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }

            const U32 *rp = outReps.u32();
            const U64 *cp = outCounts.u64();
            cands.clear();
            cands.reserve(gCount + (nullCnt > 0ull ? 1u : 0u));
            for (U32 i = 0u; i < gCount; ++i) {
                U32 r = rp[i];
                U32 beg = strOffs[r];
                U32 len = strLens ? strLens[r] : (strOffs[r + 1u] - beg);
                cands.push_back(Cand{r, cp[i], beg, len, false});
            }
            if (nullCnt > 0ull && nullRep != 0xFFFFFFFFu) {
                cands.push_back(Cand{nullRep, nullCnt, 0u, 0u, true});
            }

            auto candLess = [strBytes, secKeyDesc, secNullsFirst](const Cand &a, const Cand &b) {
                if (a.cnt != b.cnt) return a.cnt > b.cnt;
                if (a.isNull != b.isNull) return secNullsFirst ? a.isNull : !a.isNull;
                if (!a.isNull) {
                    U32 mn = std::min(a.len, b.len);
                    int cmp = mn ? std::memcmp(strBytes + a.off, strBytes + b.off, mn) : 0;
                    if (cmp == 0) cmp = (a.len < b.len) ? -1 : (a.len > b.len ? 1 : 0);
                    if (cmp != 0) return secKeyDesc ? (cmp > 0) : (cmp < 0);
                }
                return a.rep < b.rep;
            };
            const size_t keepN = std::min<size_t>(cands.size(), size_t(targetK));
            if (keepN > 0u && keepN < cands.size()) {
                std::partial_sort(cands.begin(), cands.begin() + keepN, cands.end(), candLess);
            } else {
                std::sort(cands.begin(), cands.end(), candLess);
            }
            if (threshold <= 1u || (cands.size() >= size_t(targetK) && cands[size_t(targetK) - 1u].cnt >= U64(threshold))) {
                break;
            }
            threshold = 1u;
        }
    } else if (nullCnt > 0ull && nullRep != 0xFFFFFFFFu) {
        cands.push_back(Cand{nullRep, nullCnt, 0u, 0u, true});
    }

    const U64 off = plan.offset_m;
    const U64 avail = (off < cands.size()) ? std::min<U64>(plan.limit_k, U64(cands.size()) - off) : 0ull;
    if (avail > out.capacity_groups) return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    out.out_num_groups = avail;
    out.executed_variant = TENZZA_AGG_VARIANT_A7_BLOOM_TOPK;
    out.out_agg_cols[0].row_count = avail;
    out.out_agg_cols[0].has_nulls = 0u;
    if (avail == 0ull) {
        if (out.out_key_cols) out.out_key_cols[0].row_count = 0ull;
        return 0;
    }

    DevBuf repBuf;
    U32 *repDst = out.d_rep_row_ids_out;
    if (!repDst) {
        if (!repBuf.alloc(size_t(avail) * 4u)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        repDst = repBuf.u32();
    }
    auto *aggDst = static_cast<U64 *>(out.out_agg_cols[0].d_data);
    for (U64 i = 0ull; i < avail; ++i) {
        repDst[i] = cands[size_t(off + i)].rep;
        aggDst[i] = cands[size_t(off + i)].cnt;
    }
    if (out.out_agg_cols[0].d_valid_bits) {
        const size_t words = size_t((avail + 63ull) / 64ull);
        std::memset(out.out_agg_cols[0].d_valid_bits, 0xFF, words * 8u);
        if (avail & 63ull) {
            out.out_agg_cols[0].d_valid_bits[words - 1u] = (1ull << (avail & 63ull)) - 1ull;
        }
    }
    m8::markValidRowIds(repDst, avail, rows);
    if (out.out_key_cols) {
        int gr = tenzza_prim_gather(&keyCol, reinterpret_cast<const int32_t *>(repDst), avail, 0,
                                    &out.out_key_cols[0], 0);
        if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        if (gr) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    return 0;
}
} // namespace m8
