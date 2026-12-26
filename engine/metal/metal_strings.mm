#include "metal_context.hpp"
#include "metal_varchar_store.hpp"
#include <memory>
#include "tenzza_primitives_api.h"
#include "tenzza_string_api.h"
#include "common/text_and_format/unicode_case_strip_lut.hpp"
#include "common/text_and_format/regex_nfa_ir.hpp"
#include "common/text_and_format/float_format.hpp"
#include "string/string_typed_format.hpp"
#include <algorithm>
#include <string>
#include <vector>
#include <cstring>
#include <utility>

namespace m8 {
int32_t evalDynamicStringOp(const TenzzaColumnView *inputs, uint32_t numInputs, uint8_t mode,
                            const char *sep, uint32_t sepLen, uint8_t sepIsNull,
                            TenzzaColumnView *dstOut, int32_t device);
int32_t evalReverseFlatOp(const TenzzaColumnView *src, TenzzaColumnView *dst, int32_t device);
} // namespace m8

namespace {
using Column = TenzzaColumnView;
using Pattern = TenzzaLikePatternDesc;
using Slice = TenzzaStringSliceDesc;
using Capture = TenzzaDelimitedCaptureSpec;
using U32 = uint32_t;
using U64 = uint64_t;
constexpr int invalid = TENZZA_STRING_ERR_INVALID_ARG;
constexpr int unsupported = TENZZA_STRING_ERR_UNSUPPORTED_OP;
constexpr int allocation = TENZZA_STRING_ERR_DEVICE_ALLOC;
constexpr int launch = TENZZA_STRING_ERR_KERNEL_LAUNCH;
constexpr int small = TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
constexpr int collation = TENZZA_STRING_ERR_NON_BINARY_COLLATION;

struct StrArgs {
    int64_t start, count;
    U32 op, width, segments, flags, base, bytes;
    U32 offsets[16], lengths[16];
};
static_assert(sizeof(StrArgs) == 168);

struct StrCaptureArgs {
    U32 numPrefixes, optPrefixLen, stopChar, flags;
    U32 prefixLens[4];
    uint8_t prefixes[4][32];
    uint8_t optPrefix[16];
    U64 stopLo, stopHi;
    U32 useStopSet, pad;
};
static_assert(sizeof(StrCaptureArgs) == 200);

bool buildCaptureArgs(const Capture &c, StrCaptureArgs &out) {
    out = {};
    const bool useStopSet = (c.flags & TENZZA_CAPTURE_FLAG_STOP_SET_IN_PREFIX3) != 0u;
    const U32 maxP = useStopSet ? 3u : 4u;
    if (c.num_prefixes == 0u || c.num_prefixes > maxP || c.opt_prefix_len > 16u) return false;
    out.numPrefixes = c.num_prefixes;
    out.optPrefixLen = c.opt_prefix_len;
    out.stopChar = c.stop_char;
    out.flags = c.flags;
    for (U32 i = 0; i < 4u; ++i) {
        out.prefixLens[i] = c.prefix_lens[i];
        std::memcpy(out.prefixes[i], c.prefixes[i], 32);
    }
    std::memcpy(out.optPrefix, c.opt_prefix, 16);
    out.useStopSet = useStopSet ? 1u : 0u;
    if (useStopSet) {
        U32 slen = std::min<U32>(c.prefix_lens[3], 32u);
        for (U32 i = 0; i < slen; ++i) {
            uint8_t b = c.prefixes[3][i];
            if (b < 64u) out.stopLo |= (1ull << b);
            else if (b < 128u) out.stopHi |= (1ull << (b - 64u));
        }
    }
    return true;
}

struct Buffer {
    void *ptr = nullptr;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { if (ptr) tenzza_device_free(ptr, 0); }
    bool make(size_t bytes, const void *source = nullptr) {
        if (tenzza_device_alloc(std::max<size_t>(1, bytes), &ptr, 0)) return false;
        if (source && bytes) std::memcpy(ptr, source, bytes);
        return true;
    }
    template<class Value> Value *take() { return static_cast<Value *>(std::exchange(ptr, nullptr)); }
};

bool flat(const Column *src) {
    return src && src->storage_kind == TENZZA_STORAGE_FLAT && src->dtype == TENZZA_DTYPE_VARCHAR &&
           src->row_count < INT32_MAX && src->byte_count <= UINT32_MAX &&
           (!src->row_count || (src->d_offs && (!src->byte_count || src->d_data)));
}

template<bool Upper> const U32 *caseMap() {
    struct Map {
        Buffer storage;
        Map() {
            if (!storage.make(0x110000 * sizeof(U32))) return;
            auto entries = static_cast<U32 *>(storage.ptr);
            for (U32 code = 0; code < 0x110000; ++code)
                entries[code] = tenzza::common::text::utf8_case::LookupUnicodeCase<Upper>(code);
        }
    };
    static const Map map;
    return static_cast<const U32 *>(map.storage.ptr);
}

template<class Run>
int evaluate(const Column &src, Column *dst, bool owned, int type, U32 width, Run run) {
    const U32 rows = U32(src.row_count);
    const size_t maskBytes = ((rows + 63ull) / 64) * 8;
    Buffer data, offsets, lengths, mask, sizes, starts;
    Column result{};
    if (!owned) result = *dst;
    if (owned) {
        result.dtype = type;
        if (src.d_valid_bits && rows && !mask.make(maskBytes)) return allocation;
        result.d_valid_bits = static_cast<U64 *>(mask.ptr);
    } else if (result.dtype != type || result.storage_kind != TENZZA_STORAGE_FLAT) return invalid;
    result.row_count = rows;
    result.has_nulls = rows && src.has_nulls;
    U64 bytes = U64(width) * rows;
    if (!width) {
        size_t entries = size_t(rows) + 1;
        if (owned) {
            if (!offsets.make(entries * 4) || !lengths.make(rows * 4ull)) return allocation;
            result.d_offs = static_cast<U32 *>(offsets.ptr);
            result.d_lens = static_cast<U32 *>(lengths.ptr);
        }
        if (!result.d_offs && rows) return invalid;
        if (!rows) {
            if (result.d_offs) result.d_offs[0] = 0;
        } else {
            if (!sizes.make(entries * 8) || !starts.make(entries * 8)) return allocation;
            static_cast<U64 *>(sizes.ptr)[rows] = 0;
            {
                m8::BatchScope batch;
                if (!run(nullptr, sizes.ptr, nullptr)) return launch;
                Column input{};
                input.dtype = TENZZA_DTYPE_U64;
                input.row_count = entries;
                input.byte_count = entries * 8;
                input.d_data = sizes.ptr;
                Column output = input;
                output.d_data = starts.ptr;
                if (tenzza_prim_prefix_sum(&input, nullptr, 1, &output, 0)) return launch;
            }
            if (m8::hasPendingWork() && !m8::flush()) return launch;
            bytes = static_cast<U64 *>(starts.ptr)[rows];
            if (bytes > UINT32_MAX || (!owned && bytes && (!result.d_data ||
                (result.byte_count && bytes > result.byte_count)))) {
                if (!owned) dst->byte_count = bytes;
                return small;
            }
        }
    }
    if (owned && rows) {
        if (!data.make(bytes)) return allocation;
        result.d_data = data.ptr;
    }
    if (bytes && !result.d_data) return invalid;
    if (width && result.byte_count && result.byte_count < bytes) return small;
    const bool needValidCopy = (result.d_valid_bits && maskBytes && result.d_valid_bits != src.d_valid_bits &&
                                !src.d_indexed_row_ids && src.d_valid_bits != nullptr);
    const bool cpuValidCopyFast = needValidCopy && !m8::isPtrPending(src.d_valid_bits) &&
                                  !m8::isPtrPending(result.d_valid_bits);
    if (cpuValidCopyFast) {
        std::memcpy(result.d_valid_bits, src.d_valid_bits, maskBytes);
    }
    {
        m8::BatchScope batch;
        if (!width && rows) {
            if (!m8::dispatch("str_offsets", size_t(rows) + 1, {sizes.ptr, starts.ptr, result.d_offs, result.d_lens},
                              &rows, sizeof(rows))) return launch;
        }
        if (bytes && !run(result.d_data, nullptr, starts.ptr)) return launch;
        if (result.d_valid_bits && maskBytes && result.d_valid_bits != src.d_valid_bits && !cpuValidCopyFast) {
            if (needValidCopy) {
                U32 nWords = U32(maskBytes / 8u);
                if (!m8::dispatchRW("jr_copy_u64", nWords, {src.d_valid_bits, result.d_valid_bits},
                                    (1u << 1), &nWords, sizeof(nWords))) return launch;
            } else if (src.d_indexed_row_ids && (src.d_valid_bits || src.indexed_allow_null_sentinel)) {
                U32 nWords = (rows + 63u) / 64u;
                if (!m8::dispatch("str_valid_indexed", nWords,
                                  {src.d_indexed_row_ids, src.d_valid_bits, result.d_valid_bits},
                                  &rows, sizeof(rows))) return launch;
            } else {
                if (!m8::fillByte(result.d_valid_bits, 255u, maskBytes)) return launch;
            }
        }
    }
    if (owned) {
        result.d_valid_bits = mask.take<U64>();
        result.d_offs = offsets.take<U32>();
        result.d_lens = lengths.take<U32>();
        result.d_data = data.take<void>();
    }
    result.byte_count = bytes;
    *dst = result;
    return 0;
}

bool resolveStringCol(const Column *src, Column &resolved, std::shared_ptr<const void> &pin,
                      Buffer &flatData, Buffer &flatOffs, Buffer &flatLens, Buffer &flatValid, int device,
                      bool allowIndexedFlat = false) {
    if (!src || src->dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (src->storage_kind == TENZZA_STORAGE_FLAT && (!src->d_indexed_row_ids || allowIndexedFlat)) {
        resolved = *src;
        return true;
    }
    if ((src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || src->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF)) {
        auto vc = m8::pinVarchar(*src);
        if (!vc) return false;
        m8::fillVarcharView(*vc, resolved);
        resolved.d_indexed_row_ids = src->d_indexed_row_ids;
        resolved.indexed_allow_null_sentinel = src->indexed_allow_null_sentinel;
        if (src->d_indexed_row_ids) resolved.row_count = src->row_count;
        pin = std::move(vc);
        if (resolved.storage_kind == TENZZA_STORAGE_FLAT && (!resolved.d_indexed_row_ids || allowIndexedFlat)) return true;
        if (resolved.storage_kind == TENZZA_STORAGE_FLAT && resolved.d_indexed_row_ids) {
            // Materialize indexed flat slice via tenzza_prim_gather (resident UMA -> fast GPU gather)
            U64 n = resolved.row_count;
            if (!flatOffs.make((n + 1) * 4) || !flatLens.make(std::max<U64>(1, n) * 4) ||
                !flatValid.make(((n + 63) / 64) * 8)) return false;
            Column probe{};
            probe.dtype = TENZZA_DTYPE_VARCHAR;
            probe.row_count = n;
            probe.d_offs = static_cast<U32 *>(flatOffs.ptr);
            probe.d_lens = static_cast<U32 *>(flatLens.ptr);
            probe.d_valid_bits = static_cast<U64 *>(flatValid.ptr);
            if (tenzza_prim_gather(src, nullptr, n, 0, &probe, device)) return false;
            if (!flatData.make(probe.byte_count)) return false;
            probe.d_data = flatData.ptr;
            if (probe.byte_count && tenzza_prim_gather(src, nullptr, n, 0, &probe, device)) return false;
            resolved = probe;
            return true;
        }
        return true; // VARCHAR_DICT_TRANSIENT (with or without d_indexed_row_ids)
    }
    if (src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        resolved = *src;
        return true;
    }
    return false;
}

int flatOp(const Column *src, int op, const Pattern *pat, const Slice *slice,
           Column *dst, int device, bool owned = false, const Capture *capture = nullptr) {
    if ((pat && pat->collation_is_non_binary) || (slice && slice->collation_is_non_binary)) return collation;
    if (device || !dst || !src) return invalid;
    if (op == TENZZA_STR_OP_REVERSE) return m8::evalReverseFlatOp(src, dst, device);
    if (op == TENZZA_STR_OP_TRIM_WS || op == TENZZA_STR_OP_LTRIM_WS || op == TENZZA_STR_OP_RTRIM_WS ||
        op == TENZZA_STR_OP_TRIM_CHARS || op == TENZZA_STR_OP_LTRIM_CHARS || op == TENZZA_STR_OP_RTRIM_CHARS) {
        const bool hasChars = (op == TENZZA_STR_OP_TRIM_CHARS || op == TENZZA_STR_OP_LTRIM_CHARS ||
                               op == TENZZA_STR_OP_RTRIM_CHARS);
        if (hasChars && (!pat || (pat->total_pattern_bytes && !pat->pattern_bytes))) return invalid;
        const uint8_t dynMode =
            (op == TENZZA_STR_OP_LTRIM_WS || op == TENZZA_STR_OP_LTRIM_CHARS) ? TENZZA_STR_DYN_LTRIM :
            ((op == TENZZA_STR_OP_RTRIM_WS || op == TENZZA_STR_OP_RTRIM_CHARS) ? TENZZA_STR_DYN_RTRIM :
                                                                                  TENZZA_STR_DYN_TRIM);
        Column dynInputs[2]{};
        dynInputs[0] = *src;
        Buffer charsData, charsOffs;
        if (hasChars) {
            const U32 clen = pat->total_pattern_bytes;
            const U32 offs2[2] = {0u, clen};
            if (!charsOffs.make(sizeof(offs2), offs2)) return allocation;
            if (clen && !charsData.make(clen, pat->pattern_bytes)) return allocation;
            dynInputs[1].dtype = TENZZA_DTYPE_VARCHAR;
            dynInputs[1].storage_kind = TENZZA_STORAGE_FLAT;
            dynInputs[1].row_count = 1ull;
            dynInputs[1].byte_count = clen;
            dynInputs[1].d_data = clen ? charsData.ptr : nullptr;
            dynInputs[1].d_offs = static_cast<U32 *>(charsOffs.ptr);
        }
        Column tmp{};
        int crc = m8::evalDynamicStringOp(dynInputs, hasChars ? 2u : 1u, dynMode,
                                          nullptr, 0u, 0u, &tmp, device);
        if (crc) return crc;
        if (owned) {
            *dst = tmp;
            return 0;
        }
        struct TmpGuard {
            Column &c;
            ~TmpGuard() {
                if (c.d_data) tenzza_device_free(c.d_data, 0);
                if (c.d_offs) tenzza_device_free(c.d_offs, 0);
                if (c.d_lens) tenzza_device_free(c.d_lens, 0);
                if (c.d_valid_bits) tenzza_device_free(c.d_valid_bits, 0);
            }
        } guard{tmp};
        if (dst->dtype != TENZZA_DTYPE_VARCHAR || dst->storage_kind != TENZZA_STORAGE_FLAT) return invalid;
        const U64 rows = tmp.row_count;
        if (rows && !dst->d_offs) return invalid;
        if (tmp.byte_count > dst->byte_count || (tmp.byte_count && !dst->d_data)) {
            dst->byte_count = tmp.byte_count;
            return small;
        }
        if (m8::hasPendingWork() && !m8::flush()) return launch;
        if (tmp.byte_count && tmp.d_data && dst->d_data) std::memcpy(dst->d_data, tmp.d_data, size_t(tmp.byte_count));
        if (dst->d_offs) std::memcpy(dst->d_offs, tmp.d_offs, size_t(rows + 1ull) * 4u);
        if (dst->d_lens && tmp.d_lens && rows) std::memcpy(dst->d_lens, tmp.d_lens, size_t(rows) * 4u);
        if (dst->d_valid_bits && rows) {
            const size_t vb = size_t((rows + 63ull) / 64ull) * 8u;
            if (tmp.d_valid_bits) std::memcpy(dst->d_valid_bits, tmp.d_valid_bits, vb);
            else {
                std::memset(dst->d_valid_bits, 0xFF, vb);
                if (rows & 63ull) dst->d_valid_bits[(rows >> 6u)] = (1ull << (rows & 63ull)) - 1ull;
            }
        }
        dst->row_count = rows;
        dst->byte_count = tmp.byte_count;
        dst->has_nulls = tmp.has_nulls;
        return 0;
    }
    Column resolved{};
    std::shared_ptr<const void> pin;
    Buffer tmpData, tmpOffs, tmpLens, tmpValid;
    if (src->storage_kind != TENZZA_STORAGE_FLAT || src->d_indexed_row_ids) {
        const bool canDirectIdx = (capture == nullptr);
        if (!resolveStringCol(src, resolved, pin, tmpData, tmpOffs, tmpLens, tmpValid, device, canDirectIdx)) return unsupported;
        if (resolved.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            // O(D) Dictionary-Domain String Evaluation!
            if (!resolved.d_dict_codes) return invalid;
            U64 n = resolved.row_count;
            U32 d = resolved.dict_cardinality;
            Column dictCol{};
            dictCol.dtype = TENZZA_DTYPE_VARCHAR;
            dictCol.storage_kind = TENZZA_STORAGE_FLAT;
            dictCol.row_count = d;
            dictCol.byte_count = resolved.byte_count;
            dictCol.d_data = resolved.d_data;
            dictCol.d_offs = resolved.d_offs;
            dictCol.d_lens = resolved.d_lens;
            dictCol.d_valid_bits = const_cast<U64 *>(resolved.d_dict_valid_bits);
            dictCol.has_nulls = resolved.d_dict_valid_bits != nullptr;

            // Resolve per-row codes (handling d_indexed_row_ids and row-level validity)
            Buffer effCodesBuf;
            const int32_t *effCodes = reinterpret_cast<const int32_t *>(resolved.d_dict_codes);
            if (resolved.d_indexed_row_ids || resolved.d_valid_bits) {
                if (n) {
                    if (!effCodesBuf.make(n * 4)) return allocation;
                    Column codesCol{};
                    codesCol.dtype = TENZZA_DTYPE_I32;
                    codesCol.row_count = resolved.d_indexed_row_ids ? src->store_table_rows : n;
                    codesCol.d_data = const_cast<U32 *>(resolved.d_dict_codes);
                    codesCol.d_valid_bits = resolved.d_valid_bits;
                    Column outCodes{};
                    outCodes.dtype = TENZZA_DTYPE_I32;
                    outCodes.row_count = n;
                    outCodes.d_data = effCodesBuf.ptr;
                    Buffer codeValid;
                    if (!codeValid.make(((n + 63) / 64) * 8)) return allocation;
                    outCodes.d_valid_bits = static_cast<U64 *>(codeValid.ptr);
                    const int32_t *rowIds = resolved.d_indexed_row_ids;
                    uint8_t allowNull = resolved.d_indexed_row_ids ? resolved.indexed_allow_null_sentinel : 0;
                    if (tenzza_prim_gather(&codesCol, rowIds, n, allowNull, &outCodes, device)) return launch;
                    // Mark invalid entries as -1 sentinel on CPU/GPU
                    auto *cp = static_cast<int32_t *>(effCodesBuf.ptr);
                    auto *vp = static_cast<const U64 *>(codeValid.ptr);
                    if (outCodes.has_nulls) {
                        if (m8::hasPendingWork() && !m8::flush()) return launch;
                        for (U64 r = 0; r < n; ++r)
                            if (!((vp[r >> 6] >> (r & 63)) & 1ull)) cp[r] = -1;
                    }
                    effCodes = cp;
                }
            }

            bool isFixedOut = (op >= 0 && op <= 9) || op == TENZZA_STR_OP_HASH64 ||
                              op == 10 || op == 11 || op == 23;
            if (isFixedOut) {
                int outType = (op >= 0 && op <= 9) ? TENZZA_DTYPE_BOOL : dst->dtype;
                U32 outW = (outType == TENZZA_DTYPE_BOOL) ? 1u :
                           (outType == TENZZA_DTYPE_I32 || outType == TENZZA_DTYPE_U32) ? 4u : 8u;
                Buffer dVals, dMask;
                if (!dVals.make(std::max<U32>(1u, d) * outW) || !dMask.make(((d + 63ull) / 64) * 8))
                    return allocation;
                Column dictOut{};
                dictOut.dtype = outType;
                dictOut.row_count = d;
                dictOut.d_data = dVals.ptr;
                dictOut.d_valid_bits = static_cast<U64 *>(dMask.ptr);
                int st = flatOp(&dictCol, op, pat, slice, &dictOut, device, false, capture);
                if (st) return st;
                if (owned) {
                    Buffer outD, outV;
                    if (!outD.make(std::max<U64>(1, n) * outW)) return allocation;
                    if (resolved.has_nulls || dictOut.has_nulls) {
                        if (!outV.make(((n + 63) / 64) * 8)) return allocation;
                    }
                    Column res{};
                    res.dtype = outType;
                    res.row_count = n;
                    res.d_data = outD.ptr;
                    res.d_valid_bits = static_cast<U64 *>(outV.ptr);
                    if (tenzza_prim_gather(&dictOut, effCodes, n, 1, &res, device)) return launch;
                    res.d_data = outD.take<void>();
                    res.d_valid_bits = outV.take<U64>();
                    res.byte_count = n * outW;
                    *dst = res;
                    return 0;
                }
                if (tenzza_prim_gather(&dictOut, effCodes, n, 1, dst, device)) return launch;
                dst->byte_count = n * outW;
                return 0;
            }
            // VARCHAR output op on dict: transform D dict entries, then gather to flat output
            Column dictOut{};
            int st = flatOp(&dictCol, op, pat, slice, &dictOut, device, true, capture);
            if (st) return st;
            struct OwnedGuard {
                Column &c;
                ~OwnedGuard() {
                    if (c.d_data) tenzza_device_free(c.d_data, 0);
                    if (c.d_offs) tenzza_device_free(c.d_offs, 0);
                    if (c.d_lens) tenzza_device_free(c.d_lens, 0);
                    if (c.d_valid_bits) tenzza_device_free(c.d_valid_bits, 0);
                }
            } guard{dictOut};
            if (owned) {
                Buffer oOffs, oLens, oMask, oData;
                if (!oOffs.make((n + 1) * 4) || !oLens.make(std::max<U64>(1, n) * 4) ||
                    !oMask.make(((n + 63) / 64) * 8)) return allocation;
                Column res{};
                res.dtype = TENZZA_DTYPE_VARCHAR;
                res.row_count = n;
                res.d_offs = static_cast<U32 *>(oOffs.ptr);
                res.d_lens = static_cast<U32 *>(oLens.ptr);
                res.d_valid_bits = static_cast<U64 *>(oMask.ptr);
                int g1 = tenzza_prim_gather(&dictOut, effCodes, n, 1, &res, device);
                if (g1 == TENZZA_PRIM_ERR_OVERFLOW) return small;
                if (g1) return launch;
                if (!oData.make(res.byte_count)) return allocation;
                res.d_data = oData.ptr;
                if (res.byte_count && tenzza_prim_gather(&dictOut, effCodes, n, 1, &res, device)) return launch;
                res.d_data = oData.take<void>();
                res.d_offs = oOffs.take<U32>();
                res.d_lens = oLens.take<U32>();
                res.d_valid_bits = oMask.take<U64>();
                *dst = res;
                return 0;
            }
            int gr = tenzza_prim_gather(&dictOut, effCodes, n, 1, dst, device);
            if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return small;
            return gr ? launch : 0;
        }
        src = &resolved;
    }
    if (!flat(src)) return invalid;
    if (capture) {
        StrCaptureArgs capArgs{};
        if (!buildCaptureArgs(*capture, capArgs)) return invalid;
        return evaluate(*src, dst, owned, TENZZA_DTYPE_VARCHAR, 0, [&](void *out, void *sizes, void *starts) {
            return m8::dispatch("str_capture", src->row_count,
                {src->d_data ? src->d_data : src->d_offs, src->d_offs, src->d_lens, src->d_valid_bits,
                 out, sizes, starts}, &capArgs, sizeof(capArgs));
        });
    }
    StrArgs args{};
    args.op = op;
    args.bytes = U32(src->byte_count);
    Buffer pattern, wildcard;
    const U32 *lut = nullptr;
    int type = TENZZA_DTYPE_VARCHAR;
    if ((op >= 0 && op <= 9) || op == TENZZA_STR_OP_STRPOS) {
        if (!pat || pat->num_segments > 16 || (pat->total_pattern_bytes && !pat->pattern_bytes)) return invalid;
        U32 size = pat->total_pattern_bytes;
        bool like = op == TENZZA_STR_OP_LIKE_MULTI_PERCENT;
        args.segments = like ? pat->num_segments : 1;
        args.flags = like ? (unsigned(bool(pat->anchored_start)) | (unsigned(bool(pat->anchored_end)) << 1))
                          : op == TENZZA_STR_OP_PREFIX ? 1 : op == TENZZA_STR_OP_SUFFIX ? 2 : 0;
        args.flags |= (pat->case_insensitive ? 4 : 0) | ((op >= TENZZA_STR_OP_CONTAINS && pat->negated) ? 8 : 0);
        for (U32 part = 0; part < args.segments; ++part) {
            U32 offset = pat->num_segments ? pat->seg_offsets[part] : 0;
            U32 length = pat->num_segments ? pat->seg_lengths[part] : size;
            if (offset > size || length > size - offset) return invalid;
            args.offsets[part] = offset;
            args.lengths[part] = length;
        }
        if (!pattern.make(size, pat->pattern_bytes)) return allocation;
        if (like && pat->wildcard_mask && !wildcard.make(size, pat->wildcard_mask)) return allocation;
    }
    if (op >= 0 && op <= 9) {
        type = TENZZA_DTYPE_BOOL;
        args.width = 1;
    } else if (op == TENZZA_STR_OP_HASH64) {
        type = dst->dtype;
        if (type != TENZZA_DTYPE_U64 && type != TENZZA_DTYPE_I64) return invalid;
        args.width = 8;
    } else if (op == 10 || op == 11 || op == 23) {
        type = dst->dtype;
        if (type == TENZZA_DTYPE_I32 || type == TENZZA_DTYPE_U32) args.width = 4;
        else if (type == TENZZA_DTYPE_I64 || type == TENZZA_DTYPE_U64) args.width = 8;
        else return invalid;
    } else if (op == 12 || op == 29 || op == 30) {
        if (!slice) return invalid;
        args.start = slice->start_pos;
        args.count = slice->slice_len;
        args.flags = slice->is_utf8 || op != 12 ? 16 : 0;
    } else if (op == 24 || op == 25) {
        lut = op == 25 ? caseMap<true>() : caseMap<false>();
        if (!lut) return allocation;
    } else if (op != 18 && op != 19) return unsupported;
    return evaluate(*src, dst, owned, type, args.width, [&](void *out, void *sizes, void *starts) {
        return m8::dispatch("str_flat", src->row_count, {src->d_data ? src->d_data : src->d_offs,
            src->d_offs, src->d_lens, src->d_valid_bits, pattern.ptr, wildcard.ptr, lut, out, sizes, starts,
            src->d_indexed_row_ids},
            &args, sizeof(args));
    });
}
}

extern "C" uint32_t tenzza_string_abi_version() { return TENZZA_STRING_ABI_VERSION; }

extern "C" int32_t tenzza_string_lex_dict_eval(const U32 *codes, U64 rows, const Column *dict,
        int32_t op, const Pattern *pattern, const Slice *slice, Column *dst, int32_t device) {
    if (device || !flat(dict) || !dst || rows > INT32_MAX || (rows && !codes)) return invalid;
    if (dst->dtype == TENZZA_DTYPE_VARCHAR) return unsupported;
    Buffer values, validity;
    if (!values.make(8 * dict->row_count) || !validity.make(8 * ((dict->row_count + 63) / 64)))
        return allocation;
    Column mapped{};
    mapped.dtype = dst->dtype;
    mapped.row_count = dict->row_count;
    mapped.d_data = values.ptr;
    mapped.d_valid_bits = static_cast<U64 *>(validity.ptr);
    int status = flatOp(dict, op, pattern, slice, &mapped, device);
    if (status) return status;
    return tenzza_prim_gather(&mapped, reinterpret_cast<const int32_t *>(codes), rows, 1, dst, device)
        ? invalid : 0;
}

extern "C" int32_t tenzza_string_lex_dict_eval_capture(const U32 *codes, U64 rows, const Column *dict,
        int32_t op, const Pattern *pattern, const Slice *slice, const Capture *capture, Column *dst, int32_t device) {
    if (!capture) return tenzza_string_lex_dict_eval(codes, rows, dict, op, pattern, slice, dst, device);
    if (device || !flat(dict) || !dst || rows > INT32_MAX || (rows && !codes)) return invalid;
    if (dst->dtype != TENZZA_DTYPE_VARCHAR) return unsupported;
    Column dictOut{};
    int st = flatOp(dict, op, pattern, slice, &dictOut, device, true, capture);
    if (st) return st;
    struct Guard {
        Column &c;
        ~Guard() {
            if (c.d_data) tenzza_device_free(c.d_data, 0);
            if (c.d_offs) tenzza_device_free(c.d_offs, 0);
            if (c.d_lens) tenzza_device_free(c.d_lens, 0);
            if (c.d_valid_bits) tenzza_device_free(c.d_valid_bits, 0);
        }
    } g{dictOut};
    int gr = tenzza_prim_gather(&dictOut, reinterpret_cast<const int32_t *>(codes), rows, 1, dst, device);
    if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return small;
    return gr ? launch : 0;
}

// bloom_topk, local_dict_count_pred, local_dict_slice_group_agg implemented in metal_string_fast.mm

// tenzza_string_fused_chain implemented in metal_string_chain.mm

namespace {
int castIntToVarchar(const Column *src, Column *dst, bool allocateData, int32_t device) {
    if (device || !src || !dst || src->row_count >= INT32_MAX) return invalid;
    Column resolved = *src;
    std::shared_ptr<void> pin;
    if (resolved.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && !resolved.d_indexed_row_ids) {
        pin = m8::pinFixed(resolved);
        if (!pin) return invalid;
        src = &resolved;
    }
    if (src->storage_kind != TENZZA_STORAGE_FLAT || dst->storage_kind != TENZZA_STORAGE_FLAT ||
        dst->dtype != TENZZA_DTYPE_VARCHAR || !dst->d_offs) return invalid;
    if (allocateData && (dst->d_data || dst->byte_count ||
                         (dst->d_valid_bits && dst->d_valid_bits != src->d_valid_bits))) return invalid;
    if (src->row_count && !src->d_data) return invalid;
    if (src->dtype != TENZZA_DTYPE_BOOL &&
        (src->dtype < TENZZA_DTYPE_I8 || src->dtype > TENZZA_DTYPE_U64)) return unsupported;
    const U32 rows = U32(src->row_count);
    if (!rows) {
        dst->d_offs[0] = 0;
        dst->row_count = 0;
        dst->byte_count = 0;
        dst->has_nulls = 0;
        return 0;
    }
    const size_t entries = size_t(rows) + 1;
    const U32 type = U32(src->dtype);
    Buffer sizes, starts, ownedData;
    if (!sizes.make(entries * 8) || !starts.make(entries * 8)) return allocation;
    static_cast<U64 *>(sizes.ptr)[rows] = 0;
    {
        m8::BatchScope batch;
        if (!m8::dispatch("str_integer", rows, {src->d_data, src->d_valid_bits, nullptr, sizes.ptr, nullptr},
                          &type, sizeof(type))) return launch;
        Column input{};
        input.dtype = TENZZA_DTYPE_U64;
        input.row_count = entries;
        input.byte_count = entries * 8;
        input.d_data = sizes.ptr;
        Column output = input;
        output.d_data = starts.ptr;
        if (tenzza_prim_prefix_sum(&input, nullptr, 1, &output, 0)) return launch;
    }
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    const U64 bytes = static_cast<U64 *>(starts.ptr)[rows];
    if (bytes > UINT32_MAX) {
        dst->byte_count = bytes;
        return small;
    }
    void *outData = dst->d_data;
    if (allocateData) {
        if (bytes) {
            if (!ownedData.make(bytes)) return allocation;
            outData = ownedData.ptr;
        } else {
            outData = nullptr;
        }
    } else if (bytes && (!outData || (dst->byte_count && bytes > dst->byte_count))) {
        dst->byte_count = bytes;
        return small;
    }
    {
        m8::BatchScope batch;
        if (!m8::dispatch("str_offsets", entries, {sizes.ptr, starts.ptr, dst->d_offs, dst->d_lens},
                          &rows, sizeof(rows))) return launch;
        if (bytes && !m8::dispatch("str_integer", rows, {src->d_data, src->d_valid_bits, outData, nullptr, starts.ptr},
                                   &type, sizeof(type))) return launch;
    }
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    if (!allocateData && dst->d_valid_bits && dst->d_valid_bits != src->d_valid_bits) {
        const size_t maskBytes = ((size_t(rows) + 63u) / 64u) * 8u;
        if (src->d_valid_bits) std::memcpy(dst->d_valid_bits, src->d_valid_bits, maskBytes);
        else std::memset(dst->d_valid_bits, 0xFF, maskBytes);
    }
    if (allocateData) dst->d_data = ownedData.take<void>();
    dst->row_count = rows;
    dst->byte_count = bytes;
    dst->has_nulls = src->has_nulls ? 1 : 0;
    return 0;
}
}

extern "C" int32_t tenzza_string_cast_int_to_varchar(const Column *src, Column *dst, int32_t device) {
    return castIntToVarchar(src, dst, false, device);
}

namespace {
int castTypedToVarchar(const Column *src, const TenzzaTextFormat &fmt, Column *dst, int32_t device) {
    if (device || !src || !dst || src->row_count >= INT32_MAX) return invalid;
    if (src->storage_kind != TENZZA_STORAGE_FLAT || src->d_indexed_row_ids ||
        dst->storage_kind != TENZZA_STORAGE_FLAT || dst->dtype != TENZZA_DTYPE_VARCHAR ||
        !tenzza::string::text::ValidFormat(fmt, src->dtype) || !dst->d_offs) {
        return invalid;
    }
    if (dst->d_data || dst->byte_count ||
        (dst->d_valid_bits && dst->d_valid_bits != src->d_valid_bits)) {
        return invalid;
    }
    Column source = *src;
    const U64 rows = source.row_count;
    if (rows) {
        if (fmt.domain == TENZZA_TEXT_BLOB) {
            if (!source.d_offs || (source.byte_count && !source.d_data)) return invalid;
        } else if (!source.d_data) {
            return invalid;
        }
        if (source.has_nulls && !source.d_valid_bits) return invalid;
    }
    if (!rows) {
        dst->d_offs[0] = 0u;
        dst->row_count = 0u;
        dst->byte_count = 0u;
        dst->has_nulls = 0u;
        return 0;
    }
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    if (!source.has_nulls) source.d_valid_bits = nullptr;

    U64 totalBytes = 0ull;
    dst->d_offs[0] = 0u;
    for (U64 r = 0u; r < rows; ++r) {
        U32 outLen = 0u;
        const bool ok = !source.d_valid_bits ||
                        (((source.d_valid_bits[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
        if (ok) {
            const U64 n = tenzza::string::text::FormatRow(source, fmt, r, nullptr);
            if (n > 0xF0000000ull || totalBytes > 0xF0000000ull - n) {
                dst->byte_count = (n > 0xF0000000ull) ? n : (totalBytes + n);
                return small;
            }
            outLen = static_cast<U32>(n);
            totalBytes += n;
        }
        if (dst->d_lens) dst->d_lens[r] = outLen;
        dst->d_offs[r + 1u] = static_cast<U32>(totalBytes);
    }

    Buffer ownedData;
    if (totalBytes > 0ull) {
        if (!ownedData.make(totalBytes)) return allocation;
        auto *outBytes = static_cast<uint8_t *>(ownedData.ptr);
        for (U64 r = 0u; r < rows; ++r) {
            const bool ok = !source.d_valid_bits ||
                            (((source.d_valid_bits[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
            if (ok) {
                (void)tenzza::string::text::FormatRow(source, fmt, r, outBytes + dst->d_offs[r]);
            }
        }
    }
    dst->has_nulls = source.has_nulls ? 1u : 0u;
    dst->d_valid_bits = source.d_valid_bits;
    dst->d_data = totalBytes > 0ull ? ownedData.take<void>() : nullptr;
    dst->row_count = rows;
    dst->byte_count = totalBytes;
    return 0;
}
}

extern "C" int32_t tenzza_string_cast_typed_to_varchar(const Column *src, const TenzzaTextFormat *format,
        Column *dst, int32_t device) {
    if (!format || format->reserved) return invalid;
    if (format->domain == TENZZA_TEXT_INT_OR_BOOL) {
        return castIntToVarchar(src, dst, true, device);
    }
    return castTypedToVarchar(src, *format, dst, device);
}

namespace {
bool materializeAnyVarchar(const Column *src, Column &out, std::vector<std::shared_ptr<const void>> &pins,
                           std::vector<std::unique_ptr<Buffer>> &bufs, int device) {
    if (!src || src->dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (src->storage_kind == TENZZA_STORAGE_FLAT && src->row_count == 1ull &&
        src->has_nulls && !src->d_offs && !src->d_data && !src->d_valid_bits) {
        auto bOff = std::make_unique<Buffer>(), bLen = std::make_unique<Buffer>(), bVal = std::make_unique<Buffer>();
        if (!bOff->make(8) || !bLen->make(4) || !bVal->make(8)) return false;
        std::memset(bOff->ptr, 0, 8);
        std::memset(bLen->ptr, 0, 4);
        std::memset(bVal->ptr, 0, 8);
        out = *src;
        out.d_offs = static_cast<U32 *>(bOff->ptr);
        out.d_lens = static_cast<U32 *>(bLen->ptr);
        out.d_valid_bits = static_cast<U64 *>(bVal->ptr);
        bufs.push_back(std::move(bOff));
        bufs.push_back(std::move(bLen));
        bufs.push_back(std::move(bVal));
        return true;
    }
    if (flat(src) && !src->d_indexed_row_ids) {
        out = *src;
        return true;
    }
    Column resolved{};
    std::shared_ptr<const void> pin;
    auto bD = std::make_unique<Buffer>(), bO = std::make_unique<Buffer>(),
         bL = std::make_unique<Buffer>(), bV = std::make_unique<Buffer>();
    if (!resolveStringCol(src, resolved, pin, *bD, *bO, *bL, *bV, device, false)) return false;
    if (pin) pins.push_back(std::move(pin));
    if (bD->ptr) bufs.push_back(std::move(bD));
    if (bO->ptr) bufs.push_back(std::move(bO));
    if (bL->ptr) bufs.push_back(std::move(bL));
    if (bV->ptr) bufs.push_back(std::move(bV));
    if (resolved.storage_kind == TENZZA_STORAGE_FLAT && !resolved.d_indexed_row_ids) {
        out = resolved;
        return flat(&out);
    }
    if (resolved.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (!resolved.d_dict_codes || !resolved.d_offs) return false;
        U64 n = resolved.row_count;
        if (m8::hasPendingWork() && !m8::flush()) return false;
        auto fO = std::make_unique<Buffer>(), fL = std::make_unique<Buffer>(), fV = std::make_unique<Buffer>();
        if (!fO->make((size_t(n) + 1u) * 4u) || !fL->make(std::max<size_t>(1u, size_t(n)) * 4u) ||
            !fV->make(((size_t(n) + 63u) / 64u) * 8u)) return false;
        std::memset(fV->ptr, 0, ((size_t(n) + 63u) / 64u) * 8u);
        auto *po = static_cast<U32 *>(fO->ptr);
        auto *pl = static_cast<U32 *>(fL->ptr);
        auto *pv = static_cast<U64 *>(fV->ptr);
        po[0] = 0u;
        U64 total = 0ull;
        bool anyNull = false;
        for (U64 r = 0ull; r < n; ++r) {
            U64 rr = r;
            bool ok = true;
            if (resolved.d_indexed_row_ids) {
                int32_t m = resolved.d_indexed_row_ids[r];
                if (m < 0) ok = false;
                else rr = U64(m);
            }
            if (ok && resolved.d_valid_bits && !((resolved.d_valid_bits[rr >> 6u] >> (rr & 63u)) & 1ull)) ok = false;
            U32 code = ok ? resolved.d_dict_codes[rr] : UINT32_MAX;
            if (ok && (code == UINT32_MAX || code >= resolved.dict_cardinality)) ok = false;
            if (ok && resolved.d_dict_valid_bits && !((resolved.d_dict_valid_bits[code >> 6u] >> (code & 63u)) & 1ull)) ok = false;
            if (!ok) {
                anyNull = true;
                pl[r] = 0u;
                po[r + 1u] = U32(total);
            } else {
                pv[r >> 6u] |= (1ull << (r & 63u));
                U32 off = resolved.d_offs[code];
                U32 len = resolved.d_lens ? resolved.d_lens[code] : (resolved.d_offs[code + 1u] - off);
                pl[r] = len;
                total += len;
                if (total > UINT32_MAX) return false;
                po[r + 1u] = U32(total);
            }
        }
        auto fD = std::make_unique<Buffer>();
        if (total && !fD->make(size_t(total))) return false;
        if (total) {
            auto *dstB = static_cast<uint8_t *>(fD->ptr);
            const auto *srcB = static_cast<const uint8_t *>(resolved.d_data);
            for (U64 r = 0ull; r < n; ++r) {
                if (!pl[r]) continue;
                U64 rr = resolved.d_indexed_row_ids ? U64(resolved.d_indexed_row_ids[r]) : r;
                U32 code = resolved.d_dict_codes[rr];
                std::memcpy(dstB + po[r], srcB + resolved.d_offs[code], pl[r]);
            }
        }
        out = {};
        out.dtype = TENZZA_DTYPE_VARCHAR;
        out.storage_kind = TENZZA_STORAGE_FLAT;
        out.row_count = n;
        out.byte_count = total;
        out.has_nulls = anyNull ? 1u : 0u;
        out.d_data = total ? fD->ptr : nullptr;
        out.d_offs = po;
        out.d_lens = pl;
        out.d_valid_bits = anyNull ? pv : nullptr;
        bufs.push_back(std::move(fD));
        bufs.push_back(std::move(fO));
        bufs.push_back(std::move(fL));
        bufs.push_back(std::move(fV));
        return true;
    }
    return false;
}

int combine(const Column *values, U32 count, const Column *conds, const Column *fallback,
            U64 rows, U32 mode, const char *sep, U32 length, Column *dst, int device) {
    if (device || !values || !count || !dst || rows >= INT32_MAX || (length && !sep)) return invalid;
    if (count > 256) return unsupported;
    U32 parts = count + U32(fallback != nullptr);
    std::vector<Column> resolvedVals(parts);
    std::vector<Column> resolvedConds(conds ? count : 0u);
    std::vector<std::shared_ptr<const void>> pins;
    std::vector<std::unique_ptr<Buffer>> bufs;
    for (U32 index = 0; index < parts; ++index) {
        const Column *src = index == count ? fallback : values + index;
        if ((src->row_count != rows && src->row_count != 1) ||
            !materializeAnyVarchar(src, resolvedVals[index], pins, bufs, device)) {
            return unsupported;
        }
        if (conds && index < count) {
            Column cond = conds[index];
            if (cond.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
                auto p = m8::pinFixed(cond);
                if (!p) return unsupported;
                pins.push_back(std::move(p));
            }
            if (cond.storage_kind != TENZZA_STORAGE_FLAT || cond.dtype != TENZZA_DTYPE_BOOL ||
                (rows && !cond.d_data && !(cond.row_count == 1 && cond.has_nulls)) ||
                (cond.row_count != rows && cond.row_count != 1)) return unsupported;
            if (!cond.d_data && cond.row_count == 1 && cond.has_nulls) {
                auto cb = std::make_unique<Buffer>(), cv = std::make_unique<Buffer>();
                if (!cb->make(1) || !cv->make(8)) return allocation;
                std::memset(cb->ptr, 0, 1);
                std::memset(cv->ptr, 0, 8);
                cond.d_data = cb->ptr;
                cond.d_valid_bits = static_cast<U64 *>(cv->ptr);
                bufs.push_back(std::move(cb));
                bufs.push_back(std::move(cv));
            }
            resolvedConds[index] = cond;
        }
    }
    Buffer separator, cursor, seen, valid, bits;
    Column view{};
    view.row_count = rows;
    if (!separator.make(length, sep) || !cursor.make(rows * 8) || !seen.make(rows) || !valid.make(rows))
        return allocation;
    if (mode != 0 && mode != 2) {
        if (!bits.make(((rows + 63) / 64) * 8)) return allocation;
        view.d_valid_bits = static_cast<U64 *>(bits.ptr);
        view.has_nulls = 1;
    }
    return evaluate(view, dst, true, TENZZA_DTYPE_VARCHAR, 0, [&](void *out, void *sizes, void *starts) {
        for (U32 index = 0; index < parts; ++index) {
            const Column &src = resolvedVals[index];
            const Column *cond = conds && index < count ? &resolvedConds[index] : nullptr;
            U32 args[] = {mode, index, length, U32(src.row_count == 1), U32(cond && cond->row_count == 1)};
            if (!m8::dispatch("str_combine", rows, {src.d_data ? src.d_data : src.d_offs, src.d_offs,
                    src.d_lens, src.d_valid_bits, cond ? cond->d_data : nullptr, cond ? cond->d_valid_bits : nullptr,
                    separator.ptr, seen.ptr, valid.ptr, sizes ? sizes : cursor.ptr, out, starts}, args, sizeof(args)))
                return false;
        }
        return !sizes || !bits.ptr || !tenzza_prim_pack_bool_to_bitmask(static_cast<uint8_t *>(valid.ptr),
            nullptr, nullptr, rows, view.d_valid_bits, 0, 0);
    });
}
}

extern "C" int32_t tenzza_string_concat(const Column *inputs, U32 count, uint8_t mode,
        const char *sep, U32 length, uint8_t nullSep, Column *dst, int32_t device) {
    if (!inputs || !count) return invalid;
    if (mode >= TENZZA_STR_DYN_CONTAINS_2COL && mode <= TENZZA_STR_DYN_CAST_EXT) {
        return m8::evalDynamicStringOp(inputs, count, mode, sep, length, nullSep, dst, device);
    }
    if (mode > 2 || count > 256) return unsupported;
    U64 rows = 0;
    for (U32 index = 0; index < count; ++index) rows = std::max(rows, inputs[index].row_count);
    if (mode == 2 && nullSep) mode = 3;
    return combine(inputs, count, nullptr, nullptr, rows, mode, sep, mode == 2 ? length : 0, dst, device);
}

extern "C" int32_t tenzza_string_case_when(const Column *conds, const Column *values, U32 count,
        const Column *fallback, U64 rows, Column *dst, int32_t device) {
    if (!conds) return invalid;
    return combine(values, count, conds, fallback, rows, 4, nullptr, 0, dst, device);
}

extern "C" int32_t tenzza_string_replace_split(const Column *src, uint8_t mode, const char *needle,
        U32 length, const char *replacement, U32 extra, int64_t part, Column *dst, int32_t device) {
    if (mode > TENZZA_REPLACE_LITERAL_WHOLE || (mode == TENZZA_SPLIT_PART && !part)) return unsupported;
    if (mode == TENZZA_SPLIT_PART) extra = 0;
    if (device || !dst || !src || (length && !needle) || (extra && !replacement)) return invalid;
    Column flatSrc{};
    std::vector<std::shared_ptr<const void>> pins;
    std::vector<std::unique_ptr<Buffer>> bufs;
    if (!materializeAnyVarchar(src, flatSrc, pins, bufs, device)) return invalid;
    Buffer pattern, value;
    if (!pattern.make(length, needle) || !value.make(extra, replacement)) return allocation;
    StrArgs args{};
    args.op = TENZZA_STR_OP_REPLACE;
    args.flags = mode;
    args.start = part;
    args.lengths[0] = length;
    args.lengths[1] = extra;
    args.bytes = U32(flatSrc.byte_count);
    return evaluate(flatSrc, dst, true, TENZZA_DTYPE_VARCHAR, 0, [&](void *out, void *sizes, void *starts) {
        return m8::dispatch("str_flat", flatSrc.row_count, {flatSrc.d_data ? flatSrc.d_data : flatSrc.d_offs,
            flatSrc.d_offs, flatSrc.d_lens, flatSrc.d_valid_bits, pattern.ptr, value.ptr, nullptr, out, sizes, starts,
            flatSrc.d_indexed_row_ids},
            &args, sizeof(args));
    });
}

extern "C" int32_t tenzza_string_eval_flat(const Column *src, int32_t op, const Pattern *pat,
        const Slice *slice, Column *dst, int32_t device) {
    return flatOp(src, op, pat, slice, dst, device);
}

extern "C" int32_t tenzza_string_eval_flat_capture(const Column *src, int32_t op, const Pattern *pat,
        const Slice *slice, const Capture *capture, Column *dst, int32_t device) {
    return flatOp(src, op, pat, slice, dst, device, false, capture);
}

extern "C" int32_t tenzza_string_eval_compressed(const Column *src, int32_t op, const Pattern *pat,
        const Slice *slice, Column *dst, int32_t device) {
    return flatOp(src, op, pat, slice, dst, device);
}

extern "C" int32_t tenzza_string_eval_compressed_capture(const Column *src, int32_t op, const Pattern *pat,
        const Slice *slice, const Capture *capture, Column *dst, int32_t device) {
    return tenzza_string_eval_flat_capture(src, op, pat, slice, capture, dst, device);
}

extern "C" int32_t tenzza_string_unicode_case_2pass(const Column *src, uint8_t upper, Column *dst, int32_t device) {
    return flatOp(src, upper ? TENZZA_STR_OP_UPPER_UTF8_BMP : TENZZA_STR_OP_LOWER_UTF8_BMP,
                  nullptr, nullptr, dst, device, true);
}

namespace m8 {
int tryFastPredBitmask(const TenzzaColumnView &src, const TenzzaStringOpDesc *ops, uint32_t count,
                       const uint64_t *inMask, uint64_t *outMask, uint8_t intersect, bool monotonicFlat);
}

extern "C" int32_t tenzza_string_eval_pred_bitmask(const Column *src, const TenzzaStringOpDesc *ops,
        U32 count, const U64 *input, U64 *output, uint8_t intersect, int32_t device) {
    if (device || !src || !ops || !count || count > TENZZA_STRING_MASK_PRED_MAX_OPS ||
        (src->row_count && !output)) return invalid;
    Column resolved{};
    std::shared_ptr<const void> pin;
    Buffer tmpData, tmpOffs, tmpLens, tmpValid;
    const bool wasNativeUnindexed = ((src->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                                      src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) && !src->d_indexed_row_ids);
    if (wasNativeUnindexed) {
        int32_t nrc = m8::tryEvalNativeVarcharPredBitmask(src, ops, count, input, output, intersect);
        if (nrc <= 0) return nrc;
    }
    if (src->storage_kind != TENZZA_STORAGE_FLAT || src->d_indexed_row_ids) {
        if (!resolveStringCol(src, resolved, pin, tmpData, tmpOffs, tmpLens, tmpValid, device)) return unsupported;
        src = &resolved;
    }
    if (!m8::shaderValidationEnabled() && src->row_count <= 4096ull && src->storage_kind == TENZZA_STORAGE_FLAT &&
        !src->d_indexed_row_ids && src->d_offs) {
        bool canUma = true;
        for (U32 oi = 0u; oi < count; ++oi) {
            const auto &op = ops[oi];
            const auto *pat = op.pattern;
            if (!pat || pat->collation_is_non_binary || pat->case_insensitive || pat->wildcard_mask ||
                pat->num_segments > 16u || op.op_kind < 0 || op.op_kind > 9) {
                canUma = false;
                break;
            }
            if (op.op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT) {
                if (pat->num_segments == 0u || pat->num_segments > 2u) { canUma = false; break; }
            }
        }
        if (canUma) {
            if ((m8::isPtrPending(src->d_data) || m8::isPtrPending(src->d_offs) ||
                 m8::isPtrPending(src->d_lens) || m8::isPtrPending(src->d_valid_bits) ||
                 (input && m8::isPtrPending(input)) || (intersect && m8::isPtrPending(output))) &&
                !m8::flush()) {
                return launch;
            }
            const U32 n = U32(src->row_count);
            const U32 words = (n + 63u) / 64u;
            const auto *sData = static_cast<const char *>(src->d_data);
            const U32 *sOffs = src->d_offs;
            const U32 *sLens = src->d_lens;
            const U64 *sValid = src->d_valid_bits;
            for (U32 w = 0u; w < words; ++w) {
                U64 inW = input ? input[w] : ~0ull;
                if (intersect) inW &= output[w];
                U64 outW = 0ull;
                const U32 base = w * 64u;
                const U32 end = std::min<U32>(n, base + 64u);
                for (U32 r = base; r < end; ++r) {
                    const U32 bit = r - base;
                    if (((inW >> bit) & 1ull) == 0ull) continue;
                    if (sValid && (((sValid[w] >> bit) & 1ull) == 0ull)) continue;
                    const U32 beg = sOffs[r];
                    const U32 len = sLens ? sLens[r] : (sOffs[r + 1u] - beg);
                    const char *sp = len ? (sData + beg) : "";
                    bool ok = true;
                    for (U32 oi = 0u; oi < count && ok; ++oi) {
                        const auto &op = ops[oi];
                        const auto *pat = op.pattern;
                        const char *pb = pat->pattern_bytes ? reinterpret_cast<const char *>(pat->pattern_bytes) : "";
                        const U32 plen = pat->total_pattern_bytes;
                        bool m = false;
                        if (op.op_kind == TENZZA_STR_OP_EQ || op.op_kind == TENZZA_STR_OP_NEQ) {
                            m = (len == plen) && (plen == 0u || std::memcmp(sp, pb, plen) == 0);
                            if (op.op_kind == TENZZA_STR_OP_NEQ) m = !m;
                        } else if (op.op_kind == TENZZA_STR_OP_LT || op.op_kind == TENZZA_STR_OP_LE ||
                                   op.op_kind == TENZZA_STR_OP_GT || op.op_kind == TENZZA_STR_OP_GE) {
                            U32 mn = std::min(len, plen);
                            int cmp = mn ? std::memcmp(sp, pb, mn) : 0;
                            if (!cmp) cmp = (len < plen) ? -1 : (len > plen ? 1 : 0);
                            if (op.op_kind == TENZZA_STR_OP_LT) m = cmp < 0;
                            else if (op.op_kind == TENZZA_STR_OP_LE) m = cmp <= 0;
                            else if (op.op_kind == TENZZA_STR_OP_GT) m = cmp > 0;
                            else m = cmp >= 0;
                        } else if (op.op_kind == TENZZA_STR_OP_PREFIX) {
                            m = (len >= plen) && (plen == 0u || std::memcmp(sp, pb, plen) == 0);
                            if (pat->negated) m = !m;
                        } else if (op.op_kind == TENZZA_STR_OP_SUFFIX) {
                            m = (len >= plen) && (plen == 0u || std::memcmp(sp + (len - plen), pb, plen) == 0);
                            if (pat->negated) m = !m;
                        } else if (op.op_kind == TENZZA_STR_OP_CONTAINS) {
                            if (plen == 0u) m = true;
                            else if (len >= plen) {
                                for (U32 i = 0u; i + plen <= len; ++i) {
                                    if (sp[i] == pb[0] && std::memcmp(sp + i, pb, plen) == 0) { m = true; break; }
                                }
                            }
                            if (pat->negated) m = !m;
                        } else if (op.op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT) {
                            U32 pos = 0u;
                            m = true;
                            for (U32 sg = 0u; sg < pat->num_segments; ++sg) {
                                const char *sb = pb + pat->seg_offsets[sg];
                                const U32 sl = pat->seg_lengths[sg];
                                if (sg == 0u && pat->anchored_start) {
                                    if (len < sl || (sl && std::memcmp(sp, sb, sl) != 0)) { m = false; break; }
                                    pos = sl;
                                } else if (sg + 1u == pat->num_segments && pat->anchored_end) {
                                    if (len < pos + sl || (sl && std::memcmp(sp + (len - sl), sb, sl) != 0)) { m = false; break; }
                                    pos = len;
                                } else {
                                    bool found = false;
                                    if (sl == 0u) { found = true; }
                                    else if (len >= pos + sl) {
                                        for (U32 i = pos; i + sl <= len; ++i) {
                                            if (sp[i] == sb[0] && std::memcmp(sp + i, sb, sl) == 0) {
                                                pos = i + sl;
                                                found = true;
                                                break;
                                            }
                                        }
                                    }
                                    if (!found) { m = false; break; }
                                }
                            }
                            if (m && pat->num_segments == 1u && pat->anchored_start && pat->anchored_end) {
                                m = (len == pat->seg_lengths[0]);
                            }
                            if (pat->negated) m = !m;
                        }
                        ok = m;
                    }
                    if (ok) outW |= (1ull << bit);
                }
                output[w] = outW;
            }
            return 0;
        }
    }
    const bool monoFlat = (!src->d_lens) ||
                          (wasNativeUnindexed && pin && static_cast<const m8::VarcharEntry *>(pin.get())->isMonotonicFlat);
    if (int fastRc = m8::tryFastPredBitmask(*src, ops, count, input, output, intersect, monoFlat); fastRc <= 0) {
        return fastRc;
    }
    if (src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (!src->d_dict_codes) return invalid;
        U64 n = src->row_count;
        U32 d = src->dict_cardinality;
        Column dictCol{};
        dictCol.dtype = TENZZA_DTYPE_VARCHAR;
        dictCol.storage_kind = TENZZA_STORAGE_FLAT;
        dictCol.row_count = d;
        dictCol.byte_count = src->byte_count;
        dictCol.d_data = src->d_data;
        dictCol.d_offs = src->d_offs;
        dictCol.d_lens = src->d_lens;
        dictCol.d_valid_bits = const_cast<U64 *>(src->d_dict_valid_bits);
        dictCol.has_nulls = src->d_dict_valid_bits != nullptr;
        Buffer dFlags, dCombined;
        if (!dFlags.make(std::max<U32>(1u, d)) || !dCombined.make(std::max<U32>(1u, d))) return allocation;
        if (d) std::memset(dCombined.ptr, 1, d);
        Column dRes{};
        dRes.dtype = TENZZA_DTYPE_BOOL;
        dRes.row_count = d;
        dRes.d_data = dFlags.ptr;
        for (U32 index = 0; index < count; ++index) {
            if (ops[index].op_kind < 0 || ops[index].op_kind > 9) return invalid;
            int status = flatOp(&dictCol, ops[index].op_kind, ops[index].pattern, nullptr, &dRes, device);
            if (status) return status;
            if (m8::hasPendingWork() && !m8::flush()) return launch;
            auto *f = static_cast<const uint8_t *>(dFlags.ptr);
            auto *c = static_cast<uint8_t *>(dCombined.ptr);
            for (U32 i = 0; i < d; ++i) c[i] &= f[i];
        }
        if (src->d_dict_valid_bits) {
            auto *c = static_cast<uint8_t *>(dCombined.ptr);
            for (U32 i = 0; i < d; ++i)
                if (!((src->d_dict_valid_bits[i >> 6] >> (i & 63)) & 1ull)) c[i] = 0;
        }
        Buffer rowFlags, bits, effCodesBuf;
        size_t bytes = ((n + 63) / 64) * 8;
        if (!rowFlags.make(std::max<U64>(1, n)) || !bits.make(bytes, intersect ? output : nullptr)) return allocation;
        const int32_t *effCodes = reinterpret_cast<const int32_t *>(src->d_dict_codes);
        const U64 *rowValid = src->d_valid_bits;
        Buffer gatheredValid;
        if (src->d_indexed_row_ids && n) {
            if (!effCodesBuf.make(n * 4) || !gatheredValid.make(bytes)) return allocation;
            Column codesCol{};
            codesCol.dtype = TENZZA_DTYPE_I32;
            codesCol.row_count = src->store_table_rows ? src->store_table_rows : n;
            codesCol.d_data = const_cast<U32 *>(src->d_dict_codes);
            codesCol.d_valid_bits = src->d_valid_bits;
            Column outCodes{};
            outCodes.dtype = TENZZA_DTYPE_I32;
            outCodes.row_count = n;
            outCodes.d_data = effCodesBuf.ptr;
            outCodes.d_valid_bits = static_cast<U64 *>(gatheredValid.ptr);
            if (tenzza_prim_gather(&codesCol, src->d_indexed_row_ids, n, src->indexed_allow_null_sentinel, &outCodes, device))
                return launch;
            effCodes = static_cast<const int32_t *>(effCodesBuf.ptr);
            rowValid = outCodes.has_nulls ? static_cast<const U64 *>(gatheredValid.ptr) : nullptr;
        }
        Column dictFlagsCol{};
        dictFlagsCol.dtype = TENZZA_DTYPE_BOOL;
        dictFlagsCol.row_count = d;
        dictFlagsCol.d_data = dCombined.ptr;
        Column rowFlagsCol{};
        rowFlagsCol.dtype = TENZZA_DTYPE_BOOL;
        rowFlagsCol.row_count = n;
        rowFlagsCol.d_data = rowFlags.ptr;
        {
            m8::BatchScope batch;
            if (n && tenzza_prim_gather(&dictFlagsCol, effCodes, n, 1, &rowFlagsCol, device)) return launch;
            if (tenzza_prim_pack_bool_to_bitmask(static_cast<uint8_t *>(rowFlags.ptr), rowValid,
                    input, n, static_cast<U64 *>(bits.ptr), intersect, device)) return launch;
        }
        if (m8::hasPendingWork() && !m8::flush()) return launch;
        if (bytes) std::memcpy(output, bits.ptr, bytes);
        return 0;
    }
    if (!flat(src)) return unsupported;
    Buffer flags, bits;
    size_t bytes = ((src->row_count + 63) / 64) * 8;
    if (!flags.make(src->row_count) || !bits.make(bytes, intersect ? output : nullptr)) return allocation;
    Column result{};
    result.dtype = TENZZA_DTYPE_BOOL;
    result.d_data = flags.ptr;
    {
        m8::BatchScope batch;
        for (U32 index = 0; index < count; ++index) {
            if (ops[index].op_kind < 0 || ops[index].op_kind > 9) return invalid;
            int status = flatOp(src, ops[index].op_kind, ops[index].pattern, nullptr, &result, device);
            if (status) return status;
            if (tenzza_prim_pack_bool_to_bitmask(static_cast<uint8_t *>(flags.ptr), src->d_valid_bits,
                    input, src->row_count, static_cast<U64 *>(bits.ptr), intersect || index, device)) return launch;
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    if (bytes) std::memcpy(output, bits.ptr, bytes);
    return 0;
}

namespace {
using Spec = TenzzaRegexNfaSpec;
Spec regexSpec(uint8_t mode, const char *pattern, U32 length, const char *options, U32 optionSize,
               int group, const char *rewrite = nullptr, U32 rewriteSize = 0) {
    Spec spec{};
    spec.op_mode = mode;
    spec.h_pattern = pattern;
    spec.pattern_len = length;
    spec.h_options_or_null = options;
    spec.options_len = optionSize;
    spec.extract_group_idx = group;
    spec.h_rewrite_or_null = rewrite;
    spec.rewrite_len = rewriteSize;
    return spec;
}

using namespace tenzza::common::text::nfa;
static_assert(offsetof(NfaProgramDev, insts) == 60 && offsetof(NfaProgramDev, classes) == 3136);
static_assert(sizeof(NfaRewriteDev) == 1044);
bool parseAnchoredDelimCapture(const Spec &spec, Capture &out) {
    // General regex -> delimited-capture compiler:
    // Matches ^<prefix_alts>(?:<opt_prefix>)?([^<stop_chars>]+)<stop_delim>(?:.*)?$ with rewrite \1
    if (spec.op_mode != 3u || !spec.h_pattern || !spec.pattern_len || !spec.h_rewrite_or_null || spec.rewrite_len != 2u) return false;
    if (spec.global_replace || spec.case_insensitive || spec.dot_matches_nl || spec.multiline) return false;
    if (spec.h_rewrite_or_null[0] != '\\' || spec.h_rewrite_or_null[1] != '1') return false;
    if (spec.h_options_or_null) {
        for (U32 i = 0u; i < spec.options_len; ++i) {
            char c = spec.h_options_or_null[i];
            if (c == 'i' || c == 's' || c == 'g' || c == 'm') return false;
        }
    }
    const char *p = spec.h_pattern;
    U32 n = spec.pattern_len;
    if (n < 8u || p[0] != '^' || p[n - 1u] != '$') return false;
    U32 pos = 1u, end = n - 1u;
    std::vector<std::string> prefixes{""};
    auto appendLit = [&](char c) -> bool {
        for (auto &s : prefixes) {
            if (s.size() >= 32u) return false;
            s.push_back(c);
        }
        return true;
    };
    auto appendOptChar = [&](char c) -> bool {
        if (prefixes.size() * 2u > 4u) return false;
        size_t oldN = prefixes.size();
        for (size_t i = 0; i < oldN; ++i) {
            std::string dup = prefixes[i];
            if (dup.size() >= 32u) return false;
            dup.push_back(c);
            prefixes.push_back(std::move(dup));
        }
        return true;
    };
    // Parse literal prefix (with optional x? or \esc) up to '('
    while (pos < end && p[pos] != '(') {
        char c = p[pos++];
        if (c == '\\') {
            if (pos >= end) return false;
            c = p[pos++];
        } else if (c == '.' || c == '[' || c == '*' || c == '+' || c == '?' || c == '|' || c == '{') {
            return false;
        }
        if (pos < end && p[pos] == '?') {
            ++pos;
            if (!appendOptChar(c)) return false;
        } else {
            if (!appendLit(c)) return false;
        }
    }
    if (prefixes.empty() || prefixes.size() > 4u) return false;
    for (const auto &s : prefixes) if (s.empty()) return false;
    // Optional non-capturing prefix: (?:<literal>)?
    std::string optPfx;
    if (pos + 3u < end && p[pos] == '(' && p[pos + 1u] == '?' && p[pos + 2u] == ':') {
        pos += 3u;
        while (pos < end && p[pos] != ')') {
            char c = p[pos++];
            if (c == '\\') {
                if (pos >= end) return false;
                c = p[pos++];
            } else if (c == '.' || c == '[' || c == '*' || c == '+' || c == '?' || c == '|' || c == '(') {
                return false;
            }
            if (optPfx.size() >= 16u) return false;
            optPfx.push_back(c);
        }
        if (pos + 1u >= end || p[pos] != ')' || p[pos + 1u] != '?') return false;
        pos += 2u;
    }
    // Capturing group: ([^<stop_chars>]+)
    if (pos + 5u >= end || p[pos] != '(' || p[pos + 1u] != '[' || p[pos + 2u] != '^') return false;
    pos += 3u;
    std::string stops;
    while (pos < end && p[pos] != ']') {
        char c = p[pos++];
        if (c == '\\') {
            if (pos >= end) return false;
            c = p[pos++];
        } else if (c == '-' && !stops.empty() && pos < end && p[pos] != ']') {
            return false;
        }
        if (static_cast<unsigned char>(c) >= 128u || stops.size() >= 32u) return false;
        stops.push_back(c);
    }
    if (stops.empty() || pos + 2u >= end || p[pos] != ']' || p[pos + 1u] != '+' || p[pos + 2u] != ')') return false;
    pos += 3u;
    // Match delimiter + .*$ (required or optional via (?:<delim>.*)?$)
    bool delimOpt = false;
    if (stops.size() == 1u) {
        char expected = stops[0];
        bool wrapped = (pos + 3u < end && p[pos] == '(' && p[pos + 1u] == '?' && p[pos + 2u] == ':');
        if (wrapped) pos += 3u;
        if (pos >= end) return false;
        if (p[pos] == '\\') { ++pos; if (pos >= end) return false; }
        if (p[pos] != expected) return false;
        ++pos;
        if (pos + 2u > end || p[pos] != '.' || p[pos + 1u] != '*') return false;
        pos += 2u;
        if (wrapped) {
            if (pos + 2u > end || p[pos] != ')' || p[pos + 1u] != '?') return false;
            pos += 2u;
            delimOpt = true;
        }
    } else {
        // Accept (?:[<stops>].*)?$ or [<stops>].*$
        if (prefixes.size() > 3u) return false;
        bool wrapped = (pos + 3u < end && p[pos] == '(' && p[pos + 1u] == '?' && p[pos + 2u] == ':');
        if (wrapped) pos += 3u;
        if (pos >= end || p[pos] != '[') return false;
        ++pos;
        std::string tailStops;
        while (pos < end && p[pos] != ']') {
            char c = p[pos++];
            if (c == '\\') { if (pos >= end) return false; c = p[pos++]; }
            tailStops.push_back(c);
        }
        if (pos >= end || p[pos] != ']') return false;
        ++pos;
        std::string s1 = stops, s2 = tailStops;
        std::sort(s1.begin(), s1.end());
        std::sort(s2.begin(), s2.end());
        if (s1 != s2) return false;
        if (pos + 2u > end || p[pos] != '.' || p[pos + 1u] != '*') return false;
        pos += 2u;
        if (wrapped) {
            if (pos + 2u > end || p[pos] != ')' || p[pos + 1u] != '?') return false;
            pos += 2u;
            delimOpt = true;
        }
    }
    if (pos != end) return false;

    out = {};
    out.num_prefixes = U32(prefixes.size());
    for (U32 i = 0u; i < out.num_prefixes; ++i) {
        out.prefix_lens[i] = U32(prefixes[i].size());
        std::memcpy(out.prefixes[i], prefixes[i].data(), prefixes[i].size());
    }
    out.opt_prefix_len = U32(optPfx.size());
    if (!optPfx.empty()) std::memcpy(out.opt_prefix, optPfx.data(), optPfx.size());
    out.flags = delimOpt ? 2u : 0u;
    if (stops.size() == 1u) {
        out.stop_char = static_cast<uint8_t>(stops[0]);
    } else {
        out.flags |= TENZZA_CAPTURE_FLAG_STOP_SET_IN_PREFIX3;
        out.prefix_lens[3] = U32(stops.size());
        std::memcpy(out.prefixes[3], stops.data(), stops.size());
    }
    return true;
}

int regexOp(const Column *src, const Spec *spec, Column *dst, int device, U64 offset, U64 count) {
    if (device || !spec) return invalid;
    NfaProgramDev program{};
    NfaRewriteDev rewrite{};
    int status = CompileNfaSpecHost(*spec, program, rewrite);
    if (status || !src) return status;
    if (!dst || (!count && offset) || offset > src->row_count ||
        count > src->row_count - offset) return invalid;
    Column resolved{};
    std::shared_ptr<const void> pin;
    Buffer tmpData, tmpOffs, tmpLens, tmpValid;
    if (src->storage_kind != TENZZA_STORAGE_FLAT || src->d_indexed_row_ids) {
        if (!resolveStringCol(src, resolved, pin, tmpData, tmpOffs, tmpLens, tmpValid, device)) return invalid;
        src = &resolved;
    }
    // O(|dict|) evaluation for dictionary-encoded VARCHAR columns when evaluating full column
    if (src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && src->d_dict_codes &&
        offset == 0u && count == 0u && src->dict_cardinality > 0u && src->dict_cardinality <= src->row_count) {
        Column dictCol{};
        dictCol.dtype = TENZZA_DTYPE_VARCHAR;
        dictCol.storage_kind = TENZZA_STORAGE_FLAT;
        dictCol.row_count = src->dict_cardinality;
        dictCol.byte_count = src->byte_count;
        dictCol.d_data = src->d_data;
        dictCol.d_offs = src->d_offs;
        dictCol.d_lens = src->d_lens;
        dictCol.d_valid_bits = const_cast<U64 *>(src->d_dict_valid_bits);
        dictCol.has_nulls = src->d_dict_valid_bits != nullptr;
        bool isPred = spec->op_mode < 2;
        Column dictOut{};
        int rc = regexOp(&dictCol, spec, &dictOut, device, 0u, 0u);
        if (rc) return rc;
        struct DictOutGuard {
            Column &c;
            ~DictOutGuard() {
                if (c.d_data) tenzza_device_free(c.d_data, 0);
                if (c.d_offs) tenzza_device_free(c.d_offs, 0);
                if (c.d_lens) tenzza_device_free(c.d_lens, 0);
                if (c.d_valid_bits) tenzza_device_free(c.d_valid_bits, 0);
            }
        } guard{dictOut};
        const U64 n = src->row_count;
        const auto *codes = reinterpret_cast<const int32_t *>(src->d_dict_codes);
        const bool needValid = (src->d_valid_bits != nullptr || dictOut.d_valid_bits != nullptr || src->has_nulls != 0u);
        Buffer oData, oOffs, oLens, oValid;
        Column res{};
        res.dtype = isPred ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_VARCHAR;
        res.storage_kind = TENZZA_STORAGE_FLAT;
        res.row_count = n;
        if (needValid && n && !oValid.make(((n + 63ull) / 64ull) * 8ull)) return allocation;
        res.d_valid_bits = static_cast<U64 *>(oValid.ptr);
        if (isPred) {
            if (n && !oData.make(n)) return allocation;
            res.d_data = oData.ptr;
            int gr = tenzza_prim_gather(&dictOut, codes, n, 1, &res, device);
            if (gr) return launch;
            res.byte_count = n;
        } else {
            if (!oOffs.make((n + 1ull) * 4ull) || (n && !oLens.make(n * 4ull))) return allocation;
            res.d_offs = static_cast<U32 *>(oOffs.ptr);
            res.d_lens = static_cast<U32 *>(oLens.ptr);
            int gr = tenzza_prim_gather(&dictOut, codes, n, 1, &res, device);
            if (gr == TENZZA_PRIM_ERR_OVERFLOW) return small;
            if (gr) return launch;
            if (res.byte_count) {
                if (!oData.make(res.byte_count)) return allocation;
                res.d_data = oData.ptr;
                gr = tenzza_prim_gather(&dictOut, codes, n, 1, &res, device);
                if (gr) return launch;
            }
        }
        if (src->d_valid_bits && res.d_valid_bits && n) {
            if (m8::hasPendingWork() && !m8::flush()) return launch;
            size_t words = size_t((n + 63ull) / 64ull);
            bool anyNull = false;
            for (size_t w = 0; w < words; ++w) {
                const U64 tail = (w + 1u == words && (n & 63ull)) ? ((1ull << (n & 63ull)) - 1ull) : ~0ull;
                res.d_valid_bits[w] &= (src->d_valid_bits[w] & tail);
                if (res.d_valid_bits[w] != tail) anyNull = true;
            }
            res.has_nulls = anyNull ? 1u : 0u;
        }
        res.d_data = oData.take<void>();
        res.d_offs = oOffs.take<U32>();
        res.d_lens = oLens.take<U32>();
        res.d_valid_bits = oValid.take<U64>();
        *dst = res;
        return 0;
    }
    std::vector<std::shared_ptr<const void>> rxPins;
    std::vector<std::unique_ptr<Buffer>> rxBufs;
    Column flatRx{};
    if (src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (!materializeAnyVarchar(src, flatRx, rxPins, rxBufs, device)) return invalid;
        src = &flatRx;
    }
    if (!flat(src)) return invalid;
    // Fast delimited-capture auto-lowering (general regex compiler optimization)
    Capture cap{};
    if (!m8::specializationsDisabled() && offset == 0u && count == 0u &&
        parseAnchoredDelimCapture(*spec, cap)) {
        return flatOp(src, TENZZA_STR_OP_HOST_EXTRACT, nullptr, nullptr, dst, device, true, &cap);
    }
    Column view = *src;
    Buffer shifted, code, pieces, scratch;
    if (count) view.row_count = count;
    if (offset && src->d_valid_bits) {
        if (!shifted.make(((count + 63) / 64) * 8)) return allocation;
        view.d_valid_bits = static_cast<U64 *>(shifted.ptr);
        for (U64 word = 0; word * 64 < count; ++word) {
            U64 start = word * 64 + offset;
            U64 bits = src->d_valid_bits[start / 64] >> (start % 64);
            if (start % 64 && start / 64 + 1 < (src->row_count + 63) / 64)
                bits |= src->d_valid_bits[start / 64 + 1] << (64 - start % 64);
            view.d_valid_bits[word] = bits;
        }
    }
    bool predicate = spec->op_mode < 2;
    U32 slots = predicate ? 0 : spec->op_mode == 2 ? 4 : rewrite.num_cap_pairs * 2;
    U32 stride = 3 * program.num_insts * (slots + 1);
    if (!stride || slots > 20) return unsupported;
    U32 batch = std::min<U32>(U32(view.row_count), (8u << 20) / stride);
    const U32 *lut = caseMap<false>();
    if (!lut || !code.make(sizeof(program), &program) || !pieces.make(sizeof(rewrite), &rewrite) ||
        !scratch.make(size_t(batch) * stride * 4)) return allocation;
    return evaluate(view, dst, true, predicate ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_VARCHAR,
                    predicate ? 1 : 0, [&](void *out, void *sizes, void *starts) {
        for (U32 base = 0; base < view.row_count; base += batch) {
            U32 args[] = {spec->op_mode, base, U32(offset), stride, slots};
            if (!m8::dispatch("str_regex", std::min(batch, U32(view.row_count) - base),
                    {src->d_data ? src->d_data : src->d_offs, src->d_offs, src->d_lens, src->d_valid_bits,
                     code.ptr, pieces.ptr, lut, scratch.ptr, out, sizes, starts}, args, sizeof(args))) return false;
        }
        return true;
    });
}
}

extern "C" int32_t tenzza_string_regex_nfa_validate(const char *pattern, U32 length, const char *rewrite,
        U32 rewriteSize, const char *options, U32 optionSize, uint8_t mode, int32_t group) {
    auto spec = regexSpec(mode, pattern, length, options, optionSize, group, rewrite, rewriteSize);
    return regexOp(nullptr, &spec, nullptr, 0, 0, 0);
}

extern "C" int32_t tenzza_string_regex_nfa_eval(const Column *src, const Spec *spec, Column *dst, int32_t device) {
    return src ? regexOp(src, spec, dst, device, 0, 0) : invalid;
}

extern "C" int32_t tenzza_string_regexp(const Column *src, uint8_t mode, const char *pattern, U32 length,
        const char *options, U32 optionSize, int32_t group, Column *dst, int32_t device) {
    if (mode > 2) return unsupported;
    auto spec = regexSpec(mode, pattern, length, options, optionSize, group);
    return tenzza_string_regex_nfa_eval(src, &spec, dst, device);
}

extern "C" int32_t tenzza_string_regexp_replace(const Column *src, const char *pattern, U32 length,
        const char *rewrite, U32 rewriteSize, const char *options, U32 optionSize, U64 offset, U64 count,
        Column *dst, int32_t device) {
    if (!src || !dst) return invalid;
    uint32_t outMode = TENZZA_RXREP_OUT_VARCHAR;
    if (dst->dtype == TENZZA_DTYPE_I64 &&
        dst->store_table_hash == TENZZA_RXREP_OUT_MODE_MAGIC &&
        (dst->store_col_idx == TENZZA_RXREP_OUT_LENGTH_UTF8 ||
         dst->store_col_idx == TENZZA_RXREP_OUT_LENGTH_BYTES)) {
        outMode = dst->store_col_idx;
    }
    auto spec = regexSpec(3, pattern, length, options, optionSize, 0, rewrite, rewriteSize);
    if (outMode == TENZZA_RXREP_OUT_VARCHAR) {
        return regexOp(src, &spec, dst, device, offset, count);
    }
    Column tmp{};
    int rc = regexOp(src, &spec, &tmp, device, offset, count);
    if (rc) return rc;
    struct TmpGuard {
        Column &c;
        ~TmpGuard() {
            if (c.d_data) tenzza_device_free(c.d_data, 0);
            if (c.d_offs) tenzza_device_free(c.d_offs, 0);
            if (c.d_lens) tenzza_device_free(c.d_lens, 0);
            if (c.d_valid_bits) tenzza_device_free(c.d_valid_bits, 0);
        }
    } guard{tmp};
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    const U64 rows = tmp.row_count;
    Buffer outBuf;
    if (rows && !outBuf.make(size_t(rows) * sizeof(int64_t))) return allocation;
    auto *outLens = static_cast<int64_t *>(outBuf.ptr);
    const auto *sBytes = static_cast<const uint8_t *>(tmp.d_data);
    for (U64 r = 0u; r < rows; ++r) {
        const bool ok = !tmp.d_valid_bits ||
                        (((tmp.d_valid_bits[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
        if (!ok) {
            outLens[r] = 0ll;
            continue;
        }
        const U32 off = tmp.d_offs ? tmp.d_offs[r] : 0u;
        const U32 blen = tmp.d_lens ? tmp.d_lens[r] : (tmp.d_offs ? (tmp.d_offs[r + 1u] - off) : 0u);
        if (outMode == TENZZA_RXREP_OUT_LENGTH_BYTES) {
            outLens[r] = int64_t(blen);
        } else {
            int64_t cps = 0ll;
            if (blen && sBytes) {
                const uint8_t *p = sBytes + off;
                for (U32 i = 0u; i < blen; ++i) {
                    if ((p[i] & 0xC0u) != 0x80u) ++cps;
                }
            }
            outLens[r] = cps;
        }
    }
    Column res{};
    res.dtype = TENZZA_DTYPE_I64;
    res.storage_kind = TENZZA_STORAGE_FLAT;
    res.row_count = rows;
    res.byte_count = rows * sizeof(int64_t);
    res.has_nulls = tmp.has_nulls;
    res.d_data = rows ? outBuf.take<void>() : nullptr;
    res.d_valid_bits = std::exchange(tmp.d_valid_bits, nullptr);
    *dst = res;
    return 0;
}

namespace {
int radix(const Column *src, U64 count, U64 *keys, U64 *prefix, const U32 *lhs, const U32 *rhs,
          int8_t *cmp, uint8_t *exact, uint8_t nonbinary, int device) {
    if (nonbinary) return collation;
    if (device || !flat(src) || count > UINT32_MAX || (count && !keys && !(lhs && rhs && cmp))) return invalid;
    U32 bounds[] = {U32(src->row_count), U32(src->byte_count)};
    Buffer flags;
    U32 state = 0;
    if (!flags.make(4, &state)) return allocation;
    if (!m8::dispatch("str_radix", count, {src->d_data ? src->d_data : src->d_offs, src->d_offs,
            src->d_lens, src->d_valid_bits, keys, prefix, lhs, rhs, cmp, flags.ptr}, bounds, sizeof(bounds)))
        return launch;
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    state = *static_cast<U32 *>(flags.ptr);
    if (state & 2) return invalid;
    if (exact) *exact = !state;
    return 0;
}
}

extern "C" int32_t tenzza_string_radix257_keys(const Column *src, uint8_t nonbinary, U64 *keys,
        U64 *prefix, uint8_t *exact, int32_t device) {
    return radix(src, src ? src->row_count : 0, keys, prefix, nullptr, nullptr, nullptr, exact, nonbinary, device);
}

extern "C" int32_t tenzza_string_radix257_compare(const Column *src, const U32 *lhs, const U32 *rhs,
        U64 count, uint8_t nonbinary, int8_t *cmp, int32_t device) {
    return radix(src, count, nullptr, nullptr, lhs, rhs, cmp, nullptr, nonbinary, device);
}

extern "C" int32_t tenzza_string_pack_short_key128(const Column *str_col,
                                                   const uint64_t *d_filter_bits_or_null,
                                                   uint64_t *d_out_hi,
                                                   uint64_t *d_out_lo,
                                                   uint8_t *h_all_short_out,
                                                   int32_t device) {
    if (device || !str_col || !h_all_short_out || str_col->dtype != TENZZA_DTYPE_VARCHAR) return invalid;
    const U64 rows = str_col->row_count;
    if (!rows) {
        *h_all_short_out = 1u;
        return 0;
    }
    if (!d_out_hi || !d_out_lo || rows > UINT32_MAX) return invalid;

    Column resolved = *str_col;
    std::shared_ptr<const m8::VarcharEntry> pin;
    if ((resolved.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || resolved.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF)) {
        pin = m8::pinVarchar(resolved);
        if (!pin) return invalid;
        m8::fillVarcharView(*pin, resolved);
    }
    const bool isDict = (resolved.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                         resolved.d_dict_codes != nullptr);
    if (resolved.storage_kind != TENZZA_STORAGE_FLAT && !isDict) return unsupported;
    if (resolved.d_indexed_row_ids) return unsupported;

    struct Pack128Args { U32 rows, isDict, hasLens, hasFilter; };
    Pack128Args cfg{U32(rows), U32(isDict), U32(resolved.d_lens != nullptr),
                    U32(d_filter_bits_or_null != nullptr)};
    Buffer exceeded;
    U32 ex = 0u;
    if (!exceeded.make(4, &ex)) return allocation;
    if (!m8::dispatch("str_pack_short_key128", rows,
                      {resolved.d_data ? resolved.d_data : resolved.d_offs,
                       resolved.d_offs, resolved.d_lens, resolved.d_valid_bits,
                       isDict ? resolved.d_dict_codes : nullptr,
                       isDict ? resolved.d_dict_valid_bits : nullptr,
                       d_filter_bits_or_null, d_out_hi, d_out_lo, exceeded.ptr},
                      &cfg, sizeof(cfg))) {
        return launch;
    }
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    *h_all_short_out = (*static_cast<U32 *>(exceeded.ptr) == 0u) ? 1u : 0u;
    return 0;
}
