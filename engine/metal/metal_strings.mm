#include "metal_context.hpp"
#include "metal_varchar_store.hpp"
#include <memory>
#include "tenzza_primitives_api.h"
#include "tenzza_string_api.h"
#include "../string/string_unicode_case_lut.hpp"
#if __has_include("string/regex_nfa.hpp")
#include "string/regex_nfa.hpp"
#endif
#include <algorithm>
#include <cstring>
#include <utility>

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
                entries[code] = tenzza::string::utf8_case::LookupUnicodeCase<Upper>(code);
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
    {
        m8::BatchScope batch;
        if (!width && rows) {
            if (!m8::dispatch("str_offsets", size_t(rows) + 1, {sizes.ptr, starts.ptr, result.d_offs, result.d_lens},
                              &rows, sizeof(rows))) return launch;
        }
        if (bytes && !run(result.d_data, nullptr, starts.ptr)) return launch;
    }
    if (result.d_valid_bits && maskBytes && result.d_valid_bits != src.d_valid_bits) {
        if (src.d_valid_bits) std::memcpy(result.d_valid_bits, src.d_valid_bits, maskBytes);
        else std::memset(result.d_valid_bits, 255, maskBytes);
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
                      Buffer &flatData, Buffer &flatOffs, Buffer &flatLens, Buffer &flatValid, int device) {
    if (!src || src->dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (src->storage_kind == TENZZA_STORAGE_FLAT && !src->d_indexed_row_ids) {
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
        if (resolved.storage_kind == TENZZA_STORAGE_FLAT && !resolved.d_indexed_row_ids) return true;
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
    Column resolved{};
    std::shared_ptr<const void> pin;
    Buffer tmpData, tmpOffs, tmpLens, tmpValid;
    if (src->storage_kind != TENZZA_STORAGE_FLAT || src->d_indexed_row_ids) {
        if (!resolveStringCol(src, resolved, pin, tmpData, tmpOffs, tmpLens, tmpValid, device)) return unsupported;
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
            src->d_offs, src->d_lens, src->d_valid_bits, pattern.ptr, wildcard.ptr, lut, out, sizes, starts},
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

extern "C" int32_t tenzza_string_bloom_topk(const Column *, const U64 *, uint8_t,
        TenzzaStringBloomTopKResult *, int32_t) { return unsupported; }

extern "C" int32_t tenzza_string_local_dict_count_pred(const Column *, int32_t, const Pattern *,
        U64 *, int32_t) { return unsupported; }

extern "C" int32_t tenzza_string_local_dict_slice_group_agg(const Column *, const TenzzaLocalDictSliceAggSpec *,
        U64 *, Column *, U64 **, U64 **, Column *, Column *, int32_t) { return unsupported; }

extern "C" int32_t tenzza_string_fused_chain(const Column *, const TenzzaFusedStringChainDesc *,
        Column *, int32_t) { return unsupported; }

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

extern "C" int32_t tenzza_string_cast_typed_to_varchar(const Column *src, const TenzzaTextFormat *format,
        Column *dst, int32_t device) {
    if (!format || format->reserved) return invalid;
    if (format->domain != TENZZA_TEXT_INT_OR_BOOL) return unsupported;
    return castIntToVarchar(src, dst, true, device);
}

namespace {
int combine(const Column *values, U32 count, const Column *conds, const Column *fallback,
            U64 rows, U32 mode, const char *sep, U32 length, Column *dst, int device) {
    if (device || !values || !count || !dst || rows >= INT32_MAX || (length && !sep)) return invalid;
    if (count > 256) return unsupported;
    U32 parts = count + U32(fallback != nullptr);
    for (U32 index = 0; index < parts; ++index) {
        const Column *src = index == count ? fallback : values + index;
        if (!flat(src) || (src->row_count != rows && src->row_count != 1)) return unsupported;
        if (conds && index < count) {
            const Column &cond = conds[index];
            if (cond.storage_kind != TENZZA_STORAGE_FLAT || cond.dtype != TENZZA_DTYPE_BOOL ||
                (rows && !cond.d_data) || (cond.row_count != rows && cond.row_count != 1)) return unsupported;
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
            const Column &src = index == count ? *fallback : values[index];
            const Column *cond = conds && index < count ? conds + index : nullptr;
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
    if (device || !dst || !flat(src) || (length && !needle) || (extra && !replacement)) return invalid;
    Buffer pattern, value;
    if (!pattern.make(length, needle) || !value.make(extra, replacement)) return allocation;
    StrArgs args{};
    args.op = TENZZA_STR_OP_REPLACE;
    args.flags = mode;
    args.start = part;
    args.lengths[0] = length;
    args.lengths[1] = extra;
    args.bytes = U32(src->byte_count);
    return evaluate(*src, dst, true, TENZZA_DTYPE_VARCHAR, 0, [&](void *out, void *sizes, void *starts) {
        return m8::dispatch("str_flat", src->row_count, {src->d_data ? src->d_data : src->d_offs,
            src->d_offs, src->d_lens, src->d_valid_bits, pattern.ptr, value.ptr, nullptr, out, sizes, starts},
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

extern "C" int32_t tenzza_string_eval_pred_bitmask(const Column *src, const TenzzaStringOpDesc *ops,
        U32 count, const U64 *input, U64 *output, uint8_t intersect, int32_t device) {
    if (device || !src || !ops || !count || count > TENZZA_STRING_MASK_PRED_MAX_OPS ||
        (src->row_count && !output)) return invalid;
    Column resolved{};
    std::shared_ptr<const void> pin;
    Buffer tmpData, tmpOffs, tmpLens, tmpValid;
    if (src->storage_kind != TENZZA_STORAGE_FLAT || src->d_indexed_row_ids) {
        if (!resolveStringCol(src, resolved, pin, tmpData, tmpOffs, tmpLens, tmpValid, device)) return unsupported;
        src = &resolved;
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

#if __has_include("string/regex_nfa.hpp")
using namespace tenzza::string::nfa;
static_assert(offsetof(NfaProgramDev, insts) == 60 && offsetof(NfaProgramDev, classes) == 3136);
static_assert(sizeof(NfaRewriteDev) == 1044);
int regexOp(const Column *src, const Spec *spec, Column *dst, int device, U64 offset, U64 count) {
    if (device || !spec) return invalid;
    NfaProgramDev program{};
    NfaRewriteDev rewrite{};
    int status = CompileNfaSpecHost(*spec, program, rewrite);
    if (status || !src) return status;
    if (!dst || !flat(src) || (!count && offset) || offset > src->row_count ||
        count > src->row_count - offset) return invalid;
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
#else
int regexOp(const Column *, const Spec *, Column *, int, U64, U64) { return unsupported; }
#endif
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
    auto spec = regexSpec(3, pattern, length, options, optionSize, 0, rewrite, rewriteSize);
    return src ? regexOp(src, &spec, dst, device, offset, count) : invalid;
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
    *h_all_short_out = (*static_cast<U32 *>(exceeded.ptr) == 0u) ? 1u : 0u;
    return 0;
}
