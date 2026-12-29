#include "metal_context.hpp"
#include "common/semantics/partition_mask.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_primitives_api.h"
#include <algorithm>
#include <cstring>
#include <vector>
#include <utility>

namespace {
using Column = TenzzaColumnView;
using U32 = uint32_t;
using U64 = uint64_t;
constexpr int invalid = TENZZA_PRIM_ERR_INVALID_ARG;
constexpr int unsupported = TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
constexpr int allocation = TENZZA_PRIM_ERR_DEVICE_ALLOC;
constexpr int launch = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
constexpr int bounds = TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
constexpr int overflow = TENZZA_PRIM_ERR_OVERFLOW;

struct Args {
    U32 count = 0, rows = 0, width = 0, type = 0, mode = 0, pass = 0;
    U64 first = 0, step = 0;
    bool run(const char *name, size_t threads, std::initializer_list<const void *> buffers) const {
        return m8::dispatch(name, threads, buffers, this, sizeof(*this));
    }
    bool runRW(const char *name, size_t threads, std::initializer_list<const void *> buffers,
               uint32_t writeMask) const {
        return m8::dispatchRW(name, threads, buffers, writeMask, this, sizeof(*this));
    }
    bool runGroups(const char *name, size_t groups, std::initializer_list<const void *> buffers) const {
        return m8::dispatchGroups(name, groups, 256, buffers, this, sizeof(*this));
    }
};
static_assert(sizeof(Args) == 40);

struct Scratch {
    void *ptr = nullptr;
    explicit Scratch(size_t bytes) {
        if (bytes && tenzza_device_alloc(bytes, &ptr, 0)) ptr = nullptr;
    }
    Scratch(const Scratch &) = delete;
    Scratch &operator=(const Scratch &) = delete;
    ~Scratch() { if (ptr) tenzza_device_free(ptr, 0); }
    U32 *words() const { return static_cast<U32 *>(ptr); }
};

U32 width(int type) {
    if (type >= 0 && type <= 7) return 1u << (type & 3);
    if (type == TENZZA_DTYPE_F32) return 4;
    if (type == TENZZA_DTYPE_F64) return 8;
    if (type == TENZZA_DTYPE_BOOL) return 1;
    return type == TENZZA_DTYPE_I128 ? 16 : 0;
}

bool flat(const Column *column) { return column && column->storage_kind == TENZZA_STORAGE_FLAT; }
bool compatible(const Column *src, const Column *dst) {
    return flat(src) && flat(dst) && src->dtype == dst->dtype;
}


constexpr U64 kUmaSmallLimit = 4096ull;
constexpr U64 kUmaBitLimit = 16384ull;

inline bool umaValid(const U64 *bits, U64 row) {
    return !bits || (((bits[row >> 6u] >> (row & 63u)) & 1ull) != 0ull);
}

inline U64 umaOrderKey(const uint8_t *data, U64 row, int type, U32 w) {
    U64 v = 0;
    if (w == 1) v = data[row];
    else if (w == 2) { uint16_t t; std::memcpy(&t, data + row * 2, 2); v = t; }
    else if (w == 4) { uint32_t t; std::memcpy(&t, data + row * 4, 4); v = t; }
    else if (w == 8) { std::memcpy(&v, data + row * 8, 8); }
    U64 sign = 1ull << (8u * w - 1u);
    if (type < 4) return v ^ sign;
    if (type != 8 && type != 9) return v;
    U64 mag = v & (sign - 1ull);
    if (mag == 0ull) return sign;
    if (mag > (type == 8 ? 0x7f800000ull : 0x7ff0000000000000ull)) return sign | (sign - 1ull);
    return (v & sign) ? (sign - 1ull - mag) : (sign | mag);
}

int finish(Column *dst, U64 count, const void *flags = nullptr, const U64 *valid = nullptr) {
    dst->row_count = count;
    dst->has_nulls = 0;
    if (!count || (!flags && !valid && !dst->d_valid_bits)) return 0;
    if (count <= kUmaSmallLimit && !m8::inBatch() &&
        !m8::isPtrPending(flags) && !m8::isPtrPending(valid) && !m8::isPtrPending(dst->d_valid_bits)) {
        const auto *f = static_cast<const uint8_t *>(flags);
        U64 words = (count + 63ull) / 64ull;
        bool anyNull = false;
        for (U64 w = 0; w < words; ++w) {
            U64 begin = w * 64ull;
            U64 sz = std::min<U64>(64ull, count - begin);
            U64 full = (sz == 64ull) ? ~0ull : ((1ull << sz) - 1ull);
            U64 res = full;
            if (f) {
                res = 0ull;
                for (U64 b = 0; b < sz; ++b) {
                    if (f[begin + b]) res |= (1ull << b);
                }
            }
            if (valid) res &= valid[w];
            if (dst->d_valid_bits) dst->d_valid_bits[w] = res;
            if (res != full) anyNull = true;
        }
        dst->has_nulls = anyNull ? 1u : 0u;
        return 0;
    }
    if (!flags && !valid && dst->d_valid_bits) {
        Args args{U32(count)};
        if (!args.runRW("prim_pack", (count + 63) / 64, {nullptr, nullptr, nullptr, dst->d_valid_bits, nullptr},
                        (1u << 3)))
            return launch;
        dst->has_nulls = 0;
        return 0;
    }
    Scratch anyNull(4);
    if (!anyNull.ptr) return allocation;
    *anyNull.words() = 0;
    Args args{U32(count)};
    if (!args.runRW("prim_pack", (count + 63) / 64, {flags, valid, nullptr, dst->d_valid_bits, anyNull.ptr},
                    (1u << 3) | (1u << 4)))
        return launch;
    if (m8::inBatch()) {
        dst->has_nulls = 1;
        return 0;
    }
    if (!m8::flush()) return launch;
    dst->has_nulls = *anyNull.words() != 0;
    return 0;
}

int scanCarries(void *blocks, void *resets, U32 numBlocks, int type) {
    if (numBlocks <= 1) return 0;
    U32 parentBlocks = (numBlocks + 255u) / 256u;
    Args args{0, numBlocks, width(type), U32(type)};
    if (parentBlocks == 1) {
        return args.runGroups("prim_carry_scan", 1, {blocks, resets, nullptr, nullptr}) ? 0 : launch;
    }
    Scratch pVals(8ull * parentBlocks), pResets(4ull * parentBlocks);
    if (!pVals.ptr || !pResets.ptr) return allocation;
    {
        m8::BatchScope batch;
        if (!args.runGroups("prim_carry_scan", parentBlocks, {blocks, resets, pVals.ptr, pResets.ptr}))
            return launch;
        int rc = scanCarries(pVals.ptr, pResets.ptr, parentBlocks, type);
        if (rc) return rc;
        if (!args.run("prim_carry_apply", numBlocks, {blocks, pVals.ptr, pResets.ptr})) return launch;
    }
    return 0;
}

int scan(const void *src, void *dst, U64 count, int type, U32 exclusive,
         const U64 *valid = nullptr, const uint8_t *heads = nullptr) {
    if (count <= kUmaSmallLimit && (type >= 0 && type <= 9) && !m8::inBatch() &&
        !m8::isPtrPending(src) && !m8::isPtrPending(valid) && !m8::isPtrPending(heads) && !m8::isPtrPending(dst)) {
        U32 w = width(type);
        if (type == TENZZA_DTYPE_F32) {
            const auto *in = static_cast<const float *>(src);
            auto *out = static_cast<float *>(dst);
            float acc = 0.0f;
            for (U64 i = 0; i < count; ++i) {
                if (heads && heads[i]) acc = 0.0f;
                float v = umaValid(valid, i) ? in[i] : 0.0f;
                if (exclusive) { out[i] = acc; acc += v; }
                else { acc += v; out[i] = acc; }
            }
            return 0;
        } else if (type == TENZZA_DTYPE_F64) {
            const auto *in = static_cast<const double *>(src);
            auto *out = static_cast<double *>(dst);
            double acc = 0.0;
            for (U64 i = 0; i < count; ++i) {
                if (heads && heads[i]) acc = 0.0;
                double v = umaValid(valid, i) ? in[i] : 0.0;
                if (exclusive) { out[i] = acc; acc += v; }
                else { acc += v; out[i] = acc; }
            }
            return 0;
        } else if (w == 4) {
            const auto *in = static_cast<const U32 *>(src);
            auto *out = static_cast<U32 *>(dst);
            U32 acc = 0;
            for (U64 i = 0; i < count; ++i) {
                if (heads && heads[i]) acc = 0;
                U32 v = umaValid(valid, i) ? in[i] : 0u;
                if (exclusive) { out[i] = acc; acc += v; }
                else { acc += v; out[i] = acc; }
            }
            return 0;
        } else if (w == 8) {
            const auto *in = static_cast<const U64 *>(src);
            auto *out = static_cast<U64 *>(dst);
            U64 acc = 0;
            for (U64 i = 0; i < count; ++i) {
                if (heads && heads[i]) acc = 0;
                U64 v = umaValid(valid, i) ? in[i] : 0ull;
                if (exclusive) { out[i] = acc; acc += v; }
                else { acc += v; out[i] = acc; }
            }
            return 0;
        }
    }
    U32 numBlocks = U32((count + 255) / 256);
    Args args{U32(count), numBlocks, width(type), U32(type), exclusive};
    Scratch blocks(8ull * numBlocks), resets(4ull * numBlocks);
    if (!blocks.ptr || !resets.ptr) return allocation;
    m8::BatchScope batch;
    if (!args.runGroups("prim_scan", numBlocks, {src, valid, heads, dst, blocks.ptr, resets.ptr}))
        return launch;
    if (numBlocks > 1) {
        int rc = scanCarries(blocks.ptr, resets.ptr, numBlocks, type);
        if (rc) return rc;
        if (!args.run("prim_apply", count, {dst, blocks.ptr, resets.ptr})) return launch;
    }
    return 0;
}
}

extern "C" uint32_t tenzza_prim_abi_version() { return TENZZA_PRIMITIVES_ABI_VERSION; }

// Nested column primitives implemented in metal_agg_nested.mm

extern "C" int32_t tenzza_prim_elementwise_where(int32_t op, const uint8_t *cond, const Column *lhs,
        const Column *rhs, int64_t first, int64_t step, Column *dst, int32_t device) {
    if (op == tenzza::common::partition_mask::kPackEqualU8) {
        if (device || cond || rhs || step || !tenzza::common::partition_mask::Valid(lhs, first, dst))
            return invalid;
        if (!m8::flushIfAnyPending({dst->d_data})) return launch;
        auto *words = static_cast<U64 *>(dst->d_data);
        words[0] = 0u;
        dst->has_nulls = 0u;
        if (!lhs->row_count) return 0;
        Args args{U32(lhs->row_count)};
        args.first = U64(first);
        if (!args.runRW("prim_pack_equal_u8", dst->row_count - 1u,
                        {lhs->d_data, lhs->d_valid_bits, words, words + 1u}, (1u << 2u) | (1u << 3u)))
            return launch;
        return m8::hasPendingWork() && !m8::flush() ? launch : 0;
    }
    if (device || !flat(dst) || op < 0 || op > TENZZA_EW_VALIDITY_NOT) return invalid;
    const bool validity = op >= TENZZA_EW_VALIDITY_AND;
    const bool copy = op == TENZZA_EW_WHERE || op == TENZZA_EW_CAT;
    if (!validity && !width(dst->dtype)) return unsupported;
    if (op == TENZZA_EW_ARANGE && dst->dtype != TENZZA_DTYPE_I32 && dst->dtype != TENZZA_DTYPE_U32 &&
        dst->dtype != TENZZA_DTYPE_I64 && dst->dtype != TENZZA_DTYPE_U64) return unsupported;
    if (!copy && !validity) lhs = rhs = nullptr;
    if (op == TENZZA_EW_VALIDITY_NOT) rhs = nullptr;
    U64 count = dst->row_count;
    if (copy || validity) {
        if (!flat(lhs) || (op != TENZZA_EW_VALIDITY_NOT && !flat(rhs))) return invalid;
        count = lhs->row_count;
        if (op == TENZZA_EW_CAT) {
            if (count > UINT32_MAX || rhs->row_count > UINT32_MAX - count) return overflow;
            count += rhs->row_count;
        } else if (rhs && rhs->row_count != count) return invalid;
        if (copy && (!compatible(lhs, dst) || !compatible(rhs, dst) ||
            (lhs->row_count && !lhs->d_data) || (rhs->row_count && !rhs->d_data))) return invalid;
    }
    if (count > UINT32_MAX) return overflow;
    if (!count) return finish(dst, 0);
    if ((op == TENZZA_EW_WHERE && !cond) || (validity ? !dst->d_valid_bits : !dst->d_data)) return invalid;
    Scratch flags(count);
    if (!flags.ptr) return allocation;
    Args args{U32(count), lhs ? U32(lhs->row_count) : 0u, width(dst->dtype), U32(dst->dtype), U32(op)};
    args.first = dst->dtype == TENZZA_DTYPE_BOOL ? U64(first != 0) : U64(first);
    args.step = U64(step);
    m8::BatchScope batch;
    if (!args.run("prim_element", count, {op == TENZZA_EW_WHERE ? cond : nullptr,
            copy ? lhs->d_data : nullptr, copy ? rhs->d_data : nullptr, lhs ? lhs->d_valid_bits : nullptr,
            rhs ? rhs->d_valid_bits : nullptr, validity ? nullptr : dst->d_data, flags.ptr})) return launch;
    return finish(dst, count, flags.ptr);
}

extern "C" int32_t tenzza_prim_compress_string(const Column *src, Column *dst, int32_t device) {
    if (device || !src || !flat(dst)) return invalid;
    if (!flat(src) || src->dtype != TENZZA_DTYPE_VARCHAR || dst->dtype < TENZZA_DTYPE_U8 ||
        dst->dtype > TENZZA_DTYPE_U64) return unsupported;
    if (src->row_count > UINT32_MAX) return overflow;
    if (!src->row_count) return finish(dst, 0);
    if (!src->d_offs || (src->byte_count && !src->d_data) || !dst->d_data) return invalid;
    if (src->row_count <= kUmaSmallLimit && !m8::shaderValidationEnabled()) {
        if (!m8::flushIfAnyPending({src->d_data, src->d_offs, src->d_lens, src->d_valid_bits,
                                    dst->d_data, dst->d_valid_bits})) return launch;
        const U32 w = width(dst->dtype);
        const U32 maxLen = std::max<U32>(1u, w - 1u);
        const auto *chars = static_cast<const uint8_t *>(src->d_data);
        auto *outBytes = static_cast<uint8_t *>(dst->d_data);
        const U64 rows = src->row_count;
        for (U64 r = 0; r < rows; ++r) {
            U64 val = 0ull;
            if (umaValid(src->d_valid_bits, r)) {
                U64 start = src->d_offs[r];
                U64 sz = src->d_lens ? U64(src->d_lens[r]) : (U64(src->d_offs[r + 1u]) - start);
                if (start > src->byte_count || sz > src->byte_count - start) return bounds;
                if (sz > maxLen) return overflow;
                if (w == 1u) {
                    val = sz ? (1ull + chars[start]) : 0ull;
                } else {
                    val = sz;
                    for (U32 b = 0; b < sz; ++b) val |= U64(chars[start + b]) << (8u * (w - b - 1u));
                }
            }
            std::memcpy(outBytes + r * w, &val, w);
        }
        return finish(dst, rows, nullptr, src->d_valid_bits);
    }
    Scratch error(4);
    if (!error.ptr) return allocation;
    *error.words() = 0;
    Args args{U32(src->row_count), 0, width(dst->dtype)};
    args.first = src->byte_count;
    if (!args.run("prim_compress", args.count, {src->d_data, src->d_offs, src->d_lens,
            src->d_valid_bits, dst->d_data, error.ptr})) return launch;
    if (!m8::flush()) return launch;
    if (*error.words()) return (*error.words() & 1) ? bounds : overflow;
    return finish(dst, args.count, nullptr, src->d_valid_bits);
}

static int scatterRows(const U32 *ids, const Column *weights, U64 count, U64 bins, Column *dst, bool truth) {
    if (count > UINT32_MAX || bins > UINT32_MAX) return overflow;
    if (!bins) return truth && count ? bounds : finish(dst, 0);
    if (!dst->d_data || (count && (!ids || (weights && !weights->d_data)))) return invalid;
    Scratch heads(4 * bins), links(4 * count), error(4);
    if (!heads.ptr || (count && !links.ptr) || !error.ptr) return allocation;
    std::memset(heads.ptr, 0xff, 4 * bins);
    *error.words() = 0;
    Args args{U32(count), U32(bins), width(dst->dtype), U32(dst->dtype), U32(truth),
              weights ? width(weights->dtype) : 0u};
    if (count && !args.run("prim_link", count, {ids, heads.ptr, links.ptr, error.ptr})) return launch;
    if (!m8::flush()) return launch;
    if (*error.words()) return bounds;
    if (!args.run("prim_bins", bins, {heads.ptr, links.ptr, weights ? weights->d_data : nullptr,
            weights ? weights->d_valid_bits : nullptr, dst->d_data})) return launch;
    return finish(dst, bins);
}

extern "C" int32_t tenzza_prim_scatter_bool(const Column *src, const U32 *ids, U64 count, U64 bins,
        Column *dst, int32_t device) {
    if (device || !flat(src) || !flat(dst) || count > src->row_count) return invalid;
    if (src->dtype != TENZZA_DTYPE_BOOL || dst->dtype != src->dtype) return unsupported;
    return scatterRows(ids, src, count, bins, dst, true);
}

extern "C" int32_t tenzza_prim_histogram_scatter(const U32 *ids, const Column *weights, U64 count,
        U32 bins, Column *dst, int32_t device) {
    if (device || !flat(dst) || (weights && (!flat(weights) || weights->row_count != count))) return invalid;
    const int type = dst->dtype;
    if (type != TENZZA_DTYPE_I32 && type != TENZZA_DTYPE_I64 && type != TENZZA_DTYPE_U32 &&
        type != TENZZA_DTYPE_U64 && !(weights && (type == TENZZA_DTYPE_F32 || type == TENZZA_DTYPE_F64)))
        return unsupported;
    if (weights && weights->dtype != type && !(width(type) == 8 && int(weights->dtype) == type - 1))
        return unsupported;
    return scatterRows(ids, weights, count, bins, dst, false);
}

extern "C" int32_t tenzza_prim_pack_bool_to_bitmask(const uint8_t *data, const U64 *valid,
        const U64 *mask, U64 count, U64 *dst, uint8_t intersect, int32_t device) {
    if (device || (count && (!data || !dst))) return invalid;
    if (count > UINT32_MAX) return overflow;
    if (!count) return 0;
    if (count <= kUmaBitLimit && !m8::inBatch() &&
        !m8::isPtrPending(data) && !m8::isPtrPending(valid) && !m8::isPtrPending(mask) &&
        (!intersect || !m8::isPtrPending(dst))) {
        U64 words = (count + 63ull) / 64ull;
        for (U64 w = 0; w < words; ++w) {
            U64 beg = w * 64ull;
            U64 sz = std::min<U64>(64ull, count - beg);
            U64 res = 0ull;
            for (U64 b = 0; b < sz; ++b) {
                if (data[beg + b]) res |= (1ull << b);
            }
            if (valid) res &= valid[w];
            if (mask) res &= mask[w];
            if (intersect) res &= dst[w];
            dst[w] = res;
        }
        return 0;
    }
    Args args{U32(count)};
    args.mode = intersect;
    return args.runRW("prim_pack", (count + 63) / 64, {data, valid, mask, dst, nullptr}, (1u << 3)) ? 0 : launch;
}

extern "C" int32_t tenzza_prim_prefix_sum(const Column *src, const uint8_t *heads, uint8_t exclusive,
                                          Column *dst, int32_t device) {
    if (device || !compatible(src, dst)) return invalid;
    U64 count = src->row_count;
    if (count > INT32_MAX) return overflow;
    if (!count) return finish(dst, 0);
    if (!src->d_data || !dst->d_data) return invalid;
    if (width(src->dtype) != 4 && width(src->dtype) != 8) return unsupported;
    const bool topLevel = !m8::inBatch();
    int status = 0;
    if (topLevel && count <= kUmaSmallLimit && (src->dtype >= 0 && src->dtype <= 9) &&
        !m8::isPtrPending(src->d_data) && !m8::isPtrPending(src->d_valid_bits) &&
        !m8::isPtrPending(heads) && !m8::isPtrPending(dst->d_data)) {
        status = scan(src->d_data, dst->d_data, count, src->dtype, exclusive, src->d_valid_bits, heads);
        if (!status) status = finish(dst, count, nullptr, src->d_valid_bits);
        return status;
    }
    {
        m8::BatchScope batch;
        status = scan(src->d_data, dst->d_data, count, src->dtype, exclusive, src->d_valid_bits, heads);
        if (!status) status = finish(dst, count, nullptr, src->d_valid_bits);
    }
    if (!status && topLevel && m8::hasPendingWork() && !m8::flush()) return launch;
    return status;
}

extern "C" int32_t tenzza_prim_select_nonzero(const uint8_t *flags, const U64 *mask, U64 count,
                                              U32 *output, U64 *selected, int32_t device) {
    if (device || !selected || (count && ((!flags && !mask) || !output))) return invalid;
    *selected = 0;
    if (!count) return 0;
    if (count > INT32_MAX) return overflow;
    if (count <= kUmaBitLimit && !m8::shaderValidationEnabled()) {
        if (!m8::flushIfAnyPending({flags, mask, output})) return launch;
        U64 outN = 0;
        if (!flags && mask) {
            const U64 fullWords = count >> 6u;
            for (U64 w = 0; w < fullWords; ++w) {
                U64 bits = mask[w];
                const U32 base = U32(w << 6u);
                while (bits) {
                    output[outN++] = base + U32(__builtin_ctzll(bits));
                    bits &= (bits - 1ull);
                }
            }
            const U32 rem = U32(count & 63ull);
            if (rem) {
                U64 bits = mask[fullWords] & ((1ull << rem) - 1ull);
                const U32 base = U32(fullWords << 6u);
                while (bits) {
                    output[outN++] = base + U32(__builtin_ctzll(bits));
                    bits &= (bits - 1ull);
                }
            }
        } else {
            for (U64 i = 0; i < count; ++i) {
                bool ok = (!flags || flags[i] != 0) && umaValid(mask, i);
                if (ok) output[outN++] = U32(i);
            }
        }
        *selected = outN;
        m8::markValidRowIds(output, outN, count);
        return 0;
    }
    Args args{U32(count), U32((count + 1023) / 1024)};
    Scratch offsets(4ull * (args.rows + 1));
    if (!offsets.ptr) return allocation;
    offsets.words()[args.rows] = 0;
    {
        m8::BatchScope batch;
        if (!args.run("prim_select", 256ull * args.rows, {flags, mask, offsets.ptr, output})) return launch;
        int status = scan(offsets.ptr, offsets.ptr, args.rows + 1, TENZZA_DTYPE_U32, 1);
        if (status) return status;
        args.mode = 1;
        if (!args.run("prim_select", 256ull * args.rows, {flags, mask, offsets.ptr, output})) return launch;
    }
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    *selected = offsets.words()[args.rows];
    m8::markValidRowIds(output, *selected, count);
    return 0;
}

extern "C" int32_t tenzza_prim_gather(const Column *src, const int32_t *ids, U64 count,
                                      uint8_t allowNull, Column *dst, int32_t device) {
    Column resolved{};
    std::shared_ptr<const void> pin;
    Scratch dictCodesBuf(0);
    Scratch dictErrBuf(0);
    bool allowFlatNullIds = false;
    if (src && src->storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        resolved = *src;
        pin = m8::pinFixed(resolved);
        if (!pin) return invalid;
        if (src->d_indexed_row_ids) {
            if (ids || count > src->row_count) return unsupported;
            ids = src->d_indexed_row_ids;
            allowNull = src->indexed_allow_null_sentinel;
        }
        src = &resolved;
    } else if (src && ((src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || src->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) ||
                       src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT)) {
        if (device || !dst || dst->storage_kind != TENZZA_STORAGE_FLAT || dst->dtype != TENZZA_DTYPE_VARCHAR)
            return invalid;
        if (count > INT32_MAX) return overflow;
        resolved = *src;
        if ((src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || src->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF)) {
            auto vc = m8::pinVarchar(*src);
            if (!vc) return invalid;
            m8::fillVarcharView(*vc, resolved);
            pin = std::move(vc);
        }
        if (src->d_indexed_row_ids) {
            if (ids || count > src->row_count) return unsupported;
            ids = src->d_indexed_row_ids;
            allowNull = src->indexed_allow_null_sentinel;
        }
        if (!count) {
            dst->byte_count = 0;
            if (dst->d_offs) dst->d_offs[0] = 0;
            return finish(dst, 0);
        }
        if (resolved.storage_kind == TENZZA_STORAGE_FLAT) {
            allowFlatNullIds = true;
            src = &resolved;
        } else {
            // Dictionary-encoded VARCHAR (resident dict or transient dict): resolve row -> dict code
            if (!ids && count > resolved.row_count) return invalid;
            if (!resolved.d_dict_codes) return invalid;
            Column dictCol{};
            dictCol.dtype = TENZZA_DTYPE_VARCHAR;
            dictCol.storage_kind = TENZZA_STORAGE_FLAT;
            dictCol.row_count = resolved.dict_cardinality;
            dictCol.byte_count = resolved.byte_count;
            dictCol.d_data = resolved.d_data;
            dictCol.d_offs = resolved.d_offs;
            dictCol.d_lens = resolved.d_lens;
            dictCol.d_valid_bits = const_cast<U64 *>(resolved.d_dict_valid_bits);
            dictCol.has_nulls = resolved.d_dict_valid_bits != nullptr;
            if (ids == nullptr && !resolved.d_valid_bits) {
                ids = reinterpret_cast<const int32_t *>(resolved.d_dict_codes);
                allowNull = 1;
            } else {
                if (!dictCodesBuf.ptr) {
                    Scratch tmp(count * 4ull);
                    if (!tmp.ptr) return allocation;
                    if (count <= 32768ull && !m8::shaderValidationEnabled() && !m8::inBatch() &&
                        !m8::isPtrPending(ids) && !m8::isPtrPending(resolved.d_dict_codes) &&
                        !m8::isPtrPending(resolved.d_valid_bits)) {
                        auto *outC = static_cast<int32_t *>(tmp.ptr);
                        for (U64 i = 0; i < count; ++i) {
                            U64 idx = ids ? U64(U32(ids[i])) : i;
                            if (idx >= resolved.row_count) {
                                if (!allowNull) return bounds;
                                outC[i] = -1;
                            } else if (!umaValid(resolved.d_valid_bits, idx)) {
                                outC[i] = -1;
                            } else {
                                U32 code = resolved.d_dict_codes[idx];
                                outC[i] = (code == 0xffffffffu) ? -1 : int32_t(code);
                            }
                        }
                    } else {
                        Scratch err(4);
                        if (!err.ptr) return allocation;
                        if (!m8::fillZero(err.ptr, 4)) return launch;
                        Args cargs{U32(count), U32(resolved.row_count), 4, TENZZA_DTYPE_I32, allowNull, U32(ids == nullptr)};
                        if (!cargs.run("prim_dict_codes", count,
                                {resolved.d_dict_codes, resolved.d_valid_bits, ids, tmp.ptr, err.ptr})) return launch;
                        std::swap(dictErrBuf.ptr, err.ptr);
                    }
                    std::swap(dictCodesBuf.ptr, tmp.ptr);
                }
                ids = static_cast<const int32_t *>(dictCodesBuf.ptr);
                allowNull = 1;
            }
            resolved = dictCol;
            src = &resolved;
        }
    }
    if (device || !compatible(src, dst) || (!ids && count > src->row_count)) return invalid;
    if (count > INT32_MAX || src->row_count > UINT32_MAX) return overflow;
    bool strings = src->dtype == TENZZA_DTYPE_VARCHAR;
    if (strings && count && !ids && !allowFlatNullIds) return unsupported;
    if (!count) {
        if (strings) {
            dst->byte_count = 0;
            if (dst->d_offs) dst->d_offs[0] = 0;
        }
        return finish(dst, 0);
    }
    Args args{U32(count), U32(src->row_count), width(src->dtype), U32(src->dtype), allowNull};
    args.pass = ids == nullptr;
    if (!strings && !args.width) return unsupported;
    if (strings ? (!dst->d_offs || (args.rows && !src->d_offs)) :
                  (!dst->d_data || (args.rows && !src->d_data))) return invalid;
    args.first = src->byte_count;
    const bool gatherInputsPending = m8::isPtrPending(src->d_data) || m8::isPtrPending(src->d_valid_bits) ||
        m8::isPtrPending(src->d_offs) || m8::isPtrPending(src->d_lens) || m8::isPtrPending(ids) ||
        m8::isPtrPending(dst->d_data) || m8::isPtrPending(dst->d_valid_bits);
    const U64 gatherUmaLimit = strings ? 32768ull : kUmaSmallLimit;
    if (count <= gatherUmaLimit && !dictErrBuf.ptr && !m8::shaderValidationEnabled() &&
        (strings || (!m8::inBatch() && !gatherInputsPending)) &&
        (!strings ? (dst->d_data != src->d_data) : (dst->d_offs != src->d_offs && dst->d_data != src->d_data))) {
        if (gatherInputsPending && !m8::flush()) return launch;
        bool anyNull = false;
        U64 words = (count + 63ull) / 64ull;
        if (dst->d_valid_bits) std::memset(dst->d_valid_bits, 0, size_t(words) * 8u);
        if (!strings) {
            const auto *sp = static_cast<const uint8_t *>(src->d_data);
            auto *dp = static_cast<uint8_t *>(dst->d_data);
            const U32 w = args.width;
            for (U64 i = 0; i < count; ++i) {
                U64 idx = ids ? U64(U32(ids[i])) : i;
                bool ok = idx < src->row_count;
                if (!ok && !allowNull) return bounds;
                ok = ok && umaValid(src->d_valid_bits, idx);
                if (ok) {
                    if (dst->d_valid_bits) dst->d_valid_bits[i >> 6u] |= (1ull << (i & 63u));
                    std::memcpy(dp + i * w, sp + idx * w, w);
                } else {
                    anyNull = true;
                    std::memset(dp + i * w, 0, w);
                }
            }
            dst->row_count = count;
            dst->has_nulls = anyNull ? 1u : 0u;
            return 0;
        } else {
            U64 total = 0;
            for (U64 i = 0; i < count; ++i) {
                U64 idx = ids ? U64(U32(ids[i])) : i;
                bool ok = idx < src->row_count;
                if (!ok && !allowNull) return bounds;
                ok = ok && umaValid(src->d_valid_bits, idx);
                U32 slen = 0;
                if (ok) {
                    U32 beg = src->d_offs[idx];
                    slen = src->d_lens ? src->d_lens[idx] : (src->d_offs[idx + 1] - beg);
                    if (U64(beg) + slen > src->byte_count) return bounds;
                    if (dst->d_valid_bits) dst->d_valid_bits[i >> 6u] |= (1ull << (i & 63u));
                } else {
                    anyNull = true;
                }
                if (total > UINT32_MAX - slen) return overflow;
                dst->d_offs[i] = U32(total);
                if (dst->d_lens) dst->d_lens[i] = slen;
                total += slen;
            }
            dst->d_offs[count] = U32(total);
            U64 cap = dst->byte_count;
            dst->byte_count = total;
            if (total && dst->d_data) {
                if (!src->d_data || (cap && cap < total)) return bounds;
                const auto *sp = static_cast<const uint8_t *>(src->d_data);
                auto *dp = static_cast<uint8_t *>(dst->d_data);
                for (U64 i = 0; i < count; ++i) {
                    U32 slen = dst->d_offs[i + 1] - dst->d_offs[i];
                    if (!slen) continue;
                    U64 idx = ids ? U64(U32(ids[i])) : i;
                    std::memcpy(dp + dst->d_offs[i], sp + src->d_offs[idx], slen);
                }
            }
            dst->row_count = count;
            dst->has_nulls = anyNull ? 1u : 0u;
            return 0;
        }
    }
    const bool needFlags = dst->d_valid_bits != nullptr || src->d_valid_bits != nullptr || allowNull != 0;
    Scratch flags(needFlags ? count : 0), error(4), lengths(strings ? 4 * (count + 1) : 0);
    if ((needFlags && !flags.ptr) || !error.ptr || (strings && !lengths.ptr)) return allocation;
    if (!m8::fillZero(error.ptr, 4)) return launch;
    if (strings) {
        const bool canOverflow32 = (src->byte_count > UINT32_MAX / count);
        const bool wantIndirectCopy = !canOverflow32 && ((dst->d_data != nullptr && src->d_data != nullptr) || dst->d_lens != nullptr);
        Scratch indBuf(wantIndirectCopy ? 16 : 0);
        Scratch anyNullBuf(needFlags ? 4 : 0);
        if ((wantIndirectCopy && !indBuf.ptr) || (needFlags && !anyNullBuf.ptr)) return allocation;
        U64 capacity = dst->byte_count;
        {
            m8::BatchScope batch;
            if (!args.runRW("prim_gather", count, {src->d_data, src->d_valid_bits, ids, dst->d_data, flags.ptr,
                                                   error.ptr, src->d_offs, src->d_lens, lengths.ptr},
                            (1u << 3) | (1u << 4) | (1u << 5) | (1u << 8))) return launch;
            int status = scan(lengths.ptr, dst->d_offs, count + 1, TENZZA_DTYPE_U32, 1);
            if (status) return status;
            if (wantIndirectCopy) {
                struct { U32 count, groups, hasCap, capBytes, hasDstData, hasDstLens, pad0, pad1; } indCfg{
                    U32(count), U32((count + 255ull) / 256ull),
                    (capacity != 0ull && capacity <= UINT32_MAX) ? 1u : 0u,
                    U32(std::min<U64>(capacity, UINT32_MAX)),
                    (dst->d_data != nullptr && src->d_data != nullptr) ? 1u : 0u,
                    (dst->d_lens != nullptr) ? 1u : 0u, 0u, 0u};
                if (!m8::dispatch("prim_make_indirect_str_copy", 1,
                                  {dictErrBuf.ptr, error.ptr, dst->d_offs, indBuf.ptr},
                                  &indCfg, sizeof(indCfg))) return launch;
                struct { U32 count, hasDstData, hasDstLens, pad; } strCfg{
                    U32(count),
                    (dst->d_data != nullptr && src->d_data != nullptr) ? 1u : 0u,
                    (dst->d_lens != nullptr) ? 1u : 0u, 0u};
                if (!m8::dispatchIndirect("prim_strings_ind", indBuf.ptr, 256,
                                          {src->d_data, ids, src->d_offs, lengths.ptr, dst->d_offs,
                                           dst->d_data, dst->d_lens},
                                          &strCfg, sizeof(strCfg))) return launch;
            }
            if (needFlags) {
                if (!m8::fillZero(anyNullBuf.ptr, 4)) return launch;
                Args packArgs{U32(count)};
                if (!packArgs.runRW("prim_pack", (count + 63) / 64,
                                    {flags.ptr, nullptr, nullptr, dst->d_valid_bits, anyNullBuf.ptr},
                                    (1u << 3) | (1u << 4))) return launch;
            } else if (dst->d_valid_bits) {
                Args packArgs{U32(count)};
                if (!packArgs.runRW("prim_pack", (count + 63) / 64,
                                    {nullptr, nullptr, nullptr, dst->d_valid_bits, nullptr},
                                    (1u << 3))) return launch;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return launch;
        if ((dictErrBuf.ptr && *dictErrBuf.words()) || *error.words()) return bounds;
        U64 total = dst->d_offs[count];
        if (canOverflow32) {
            U64 exact = 0;
            for (U64 row = 0; row < count; ++row) exact += lengths.words()[row];
            if (exact != total) return overflow;
        }
        dst->byte_count = total;
        if (total && dst->d_data) {
            if (!src->d_data || (capacity && capacity < total)) return bounds;
        }
        if (!wantIndirectCopy) {
            if (dst->d_lens) std::memcpy(dst->d_lens, lengths.ptr, 4 * count);
            if (total && dst->d_data) {
                if (!m8::dispatchRW("prim_strings", count, {src->d_data, ids, src->d_offs, lengths.ptr,
                                                             dst->d_offs, dst->d_data},
                                    (1u << 5))) return launch;
            }
        }
        dst->row_count = count;
        dst->has_nulls = needFlags ? (*anyNullBuf.words() != 0u) : 0u;
        return 0;
    }
    {
        m8::BatchScope batch;
        if (!args.runRW("prim_gather", count, {src->d_data, src->d_valid_bits, ids, dst->d_data, flags.ptr,
                                               error.ptr, src->d_offs, src->d_lens, lengths.ptr},
                        (1u << 3) | (1u << 4) | (1u << 5) | (1u << 8))) return launch;
        const bool provablyInBounds = (ids == nullptr || allowNull != 0 ||
                                       m8::isRowIdsValidFor(ids, count, src->row_count));
        if (needFlags) {
            if (provablyInBounds && src->d_valid_bits == nullptr && allowNull == 0 && dst->d_valid_bits != nullptr) {
                Args packArgs{U32(count)};
                if (!packArgs.runRW("prim_pack", (count + 63) / 64,
                                    {nullptr, nullptr, nullptr, dst->d_valid_bits, nullptr},
                                    (1u << 3))) return launch;
                dst->row_count = count;
                dst->has_nulls = 0;
                return 0;
            }
            int rc = finish(dst, count, flags.ptr);
            if (rc) return rc;
            if (!provablyInBounds) {
                if (m8::hasPendingWork() && !m8::flush()) return launch;
                if (*error.words()) return bounds;
                m8::markValidRowIds(ids, count, src->row_count);
            }
            return 0;
        }
        if (provablyInBounds) {
            dst->row_count = count;
            dst->has_nulls = 0;
            return 0;
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    if (*error.words()) return bounds;
    if (ids) m8::markValidRowIds(ids, count, src->row_count);
    dst->row_count = count;
    dst->has_nulls = 0;
    return 0;
}

extern "C" int32_t tenzza_prim_radix_sort(const Column *keys, const U32 *values, U32 mode,
                                          Column *dst, U32 *output, int32_t device) {
    if (device || !compatible(keys, dst) || mode > 3 || (values && !output)) return invalid;
    U64 count = keys->row_count;
    if (count > INT32_MAX) return overflow;
    if (!count) return finish(dst, 0);
    U32 keyWidth = width(keys->dtype);
    if (!keyWidth) return unsupported;
    if (!keys->d_data) return invalid;
    const bool wantKeys = (dst->d_data != nullptr);
    if (keys->row_count && !wantKeys && !output) return invalid;
    const bool rsPending = m8::isPtrPending(keys->d_data) || m8::isPtrPending(keys->d_valid_bits) ||
                           m8::isPtrPending(values) || m8::isPtrPending(dst->d_data) || m8::isPtrPending(output);
    if (count <= 4096ull && keyWidth <= 8u && !m8::inBatch() && !rsPending) {
        const auto *kp = static_cast<const uint8_t *>(keys->d_data);
        const U64 *kv = keys->d_valid_bits;
        const bool desc = (mode & 1u) != 0u;
        const bool nullsLast = ((mode >> 1u) & 1u) != 0u;
        std::vector<U32> perm(static_cast<size_t>(count));
        std::vector<U64> okeys(static_cast<size_t>(count));
        std::vector<uint8_t> oval(static_cast<size_t>(count));
        for (U64 i = 0; i < count; ++i) {
            perm[i] = U32(i);
            bool v = umaValid(kv, i);
            oval[i] = v ? 1u : 0u;
            okeys[i] = v ? umaOrderKey(kp, i, keys->dtype, keyWidth) : 0ull;
        }
        std::stable_sort(perm.begin(), perm.end(), [&](U32 a, U32 b) {
            if (oval[a] != oval[b]) {
                return nullsLast ? (oval[a] > oval[b]) : (oval[a] < oval[b]);
            }
            if (!oval[a]) return false;
            return desc ? (okeys[a] > okeys[b]) : (okeys[a] < okeys[b]);
        });
        std::vector<uint8_t> tmpK;
        const uint8_t *srcK = kp;
        if (keys->d_data == dst->d_data) {
            tmpK.assign(kp, kp + size_t(count) * keyWidth);
            srcK = tmpK.data();
        }
        auto *dstK = static_cast<uint8_t *>(dst->d_data);
        U64 words = (count + 63ull) / 64ull;
        if (dst->d_valid_bits) std::memset(dst->d_valid_bits, 0, size_t(words) * 8u);
        bool anyNull = false;
        for (U64 i = 0; i < count; ++i) {
            U32 r = perm[i];
            if (oval[r]) {
                std::memcpy(dstK + i * keyWidth, srcK + U64(r) * keyWidth, keyWidth);
                if (dst->d_valid_bits) dst->d_valid_bits[i >> 6u] |= (1ull << (i & 63u));
            } else {
                std::memset(dstK + i * keyWidth, 0, keyWidth);
                anyNull = true;
            }
        }
        if (output) {
            if (values) {
                std::vector<U32> tmpV;
                const U32 *srcV = values;
                if (values == output) { tmpV.assign(values, values + size_t(count)); srcV = tmpV.data(); }
                for (U64 i = 0; i < count; ++i) output[i] = srcV[perm[i]];
            } else {
                std::memcpy(output, perm.data(), size_t(count) * 4u);
            }
        }
        dst->row_count = count;
        dst->has_nulls = anyNull ? 1u : 0u;
        return 0;
    }
    Scratch left(count * 4), copy(keys->d_data == dst->d_data ? count * keyWidth : 0);
    if (!left.ptr || (keys->d_data == dst->d_data && !copy.ptr)) return allocation;
    void *sortedIds = left.ptr;
    Scratch right(count > 2048 ? count * 4 : 0);
    U32 numTiles = U32((count + 1023) / 1024);
    Scratch hist(count > 2048 ? 1024ull * numTiles : 0), totals(count > 2048 ? 1024ull : 0);
    if (count > 2048 && (!right.ptr || !hist.ptr || !totals.ptr)) return allocation;
    Scratch payloadOut(output && values == output ? count * 4 : 0);
    if (output && values == output && !payloadOut.ptr) return allocation;
    const bool topLevelSort = !m8::inBatch();
    {
        m8::BatchScope batch;
        if (count <= 2048) {
            Args args{U32(count), 1, keyWidth, U32(keys->dtype), mode};
            if (!args.runGroups("prim_radix_small", 1, {keys->d_data, keys->d_valid_bits, left.ptr}))
                return launch;
        } else {
            U64 activeBytesMask = (keyWidth <= 8u) ? (~0ull) : (~0ull);
            if (keyWidth >= 4u && keyWidth <= 8u && count >= 65536u) {
                Scratch diffBuf(8u);
                if (diffBuf.ptr) {
                    const U32 dmGroups = std::min<U32>(512u, std::max<U32>(1u, U32((count + 255u) / 256u)));
                    Args dArgs{U32(count), dmGroups, keyWidth, U32(keys->dtype), mode};
                    if (m8::fillZero(diffBuf.ptr, 8u) &&
                        dArgs.runGroups("prim_radix_diff_mask", dmGroups,
                                        {keys->d_data, keys->d_valid_bits, diffBuf.ptr}) &&
                        m8::flush()) {
                        activeBytesMask = *static_cast<const U64 *>(diffBuf.ptr);
                    }
                }
            }
            Args args{U32(count), numTiles, keyWidth, U32(keys->dtype), mode};
            void *input = left.ptr, *result = right.ptr;
            U32 totalPasses = keyWidth + (keys->d_valid_bits != nullptr);
            bool isFirstPass = true;
            for (U32 p = 0; p < totalPasses; ++p) {
                if (p < keyWidth && keyWidth <= 8u && (((activeBytesMask >> (p * 8u)) & 0xFFull) == 0ull)) {
                    continue;
                }
                args.pass = p;
                args.mode = isFirstPass ? (mode | 8u) : (mode & ~8u);
                if (!args.runGroups("prim_radix_hist", numTiles,
                        {keys->d_data, keys->d_valid_bits, input, hist.ptr}) ||
                    !args.runGroups("prim_radix_scan_tiles", 256, {hist.ptr, totals.ptr}) ||
                    !args.runGroups("prim_radix_digit_base", 1, {totals.ptr}) ||
                    !args.runGroups("prim_radix_scatter", numTiles,
                        {keys->d_data, keys->d_valid_bits, input, result, hist.ptr, totals.ptr}))
                    return launch;
                std::swap(input, result);
                isFirstPass = false;
            }
            if (isFirstPass) {
                if (!m8::dispatchRW("prim_iota", count, {input}, (1u << 0))) return launch;
            }
            sortedIds = input;
        }
        m8::markValidRowIds(sortedIds, count, count);
        if (wantKeys) {
            Column source = *keys;
            if (copy.ptr) {
                if (!m8::flush()) return launch;
                std::memcpy(copy.ptr, keys->d_data, count * keyWidth);
                source.d_data = copy.ptr;
            }
            int status = tenzza_prim_gather(&source, static_cast<const int32_t *>(sortedIds), count, 0, dst, device);
            if (status) return status;
        }
        if (output) {
            void *dstPay = payloadOut.ptr ? payloadOut.ptr : static_cast<void *>(output);
            if (!m8::dispatchRW("prim_payload", count, {sortedIds, values, dstPay}, (1u << 2))) return launch;
            if (payloadOut.ptr) {
                if (!m8::flush()) return launch;
                std::memcpy(output, payloadOut.ptr, count * 4);
            }
        }
    }
    if (topLevelSort && m8::hasPendingWork() && !m8::flush()) return launch;
    return 0;
}

extern "C" int32_t tenzza_prim_merge_sort(const Column *keys, const U32 *values, U32 mode,
                                          Column *dst, U32 *output, int32_t device) {
    return tenzza_prim_radix_sort(keys, values, mode, dst, output, device);
}

extern "C" int32_t tenzza_prim_compose_row_ids(const int32_t *base, U64 rows, const int32_t *ids,
        U64 count, uint8_t allowNull, int32_t *output, int32_t device) {
    if (device || (count && (!ids || !output))) return invalid;
    if (!count) return 0;
    if (count > INT32_MAX || rows > INT32_MAX) return overflow;
    Args args{U32(count), U32(rows)};
    args.mode = allowNull;
    Scratch error(4);
    if (!error.ptr) return allocation;
    *error.words() = 0;
    if (!args.run("prim_compose", count, {base, ids, output, error.ptr})) return launch;
    if (allowNull == 0 && m8::isRowIdsValidFor(ids, count, rows)) return 0;
    if (!m8::flush()) return launch;
    if (*error.words()) return bounds;
    if (allowNull == 0) m8::markValidRowIds(ids, count, rows);
    return 0;
}

extern "C" int32_t tenzza_prim_fill_spans_u32(const U32 *starts, const U32 *offsets, const U32 *lengths,
        U32 spans, U64 count, U32 *output, int32_t device) {
    if (device || (spans && (!starts || !offsets || !lengths)) || (count && !output)) return invalid;
    if (count > UINT32_MAX) return overflow;
    if (!m8::flushIfAnyPending({starts, offsets, lengths})) return launch;
    U64 total = 0;
    for (U32 span = 0; span < spans; ++span) {
        if (offsets[span] != total || U64(starts[span]) + lengths[span] > UINT32_MAX + 1ull) return bounds;
        total += lengths[span];
    }
    if (total != count) return bounds;
    if (!count) return 0;
    size_t bytes = 4ull * spans;
    Scratch source(bytes), positions(bytes), sizes(bytes);
    if (!source.ptr || !positions.ptr || !sizes.ptr) return allocation;
    std::memcpy(source.ptr, starts, bytes);
    std::memcpy(positions.ptr, offsets, bytes);
    std::memcpy(sizes.ptr, lengths, bytes);
    return m8::dispatch("prim_spans", spans, {source.ptr, positions.ptr, sizes.ptr, output}) ? 0 : launch;
}

extern "C" int32_t tenzza_prim_binary_search(const Column *keys, const Column *needles, int32_t mode,
                                             U32 *output, int32_t device) {
    if (device || !compatible(keys, needles) || mode < 0 || mode > 2) return invalid;
    if (keys->row_count > INT32_MAX || needles->row_count > INT32_MAX) return overflow;
    if (!needles->row_count) return 0;
    if (!output || !needles->d_data || (keys->row_count && !keys->d_data)) return invalid;
    Args args{U32(needles->row_count), U32(keys->row_count), width(keys->dtype), U32(keys->dtype), U32(mode)};
    if (!args.width || args.width > 8 || keys->has_nulls || needles->has_nulls) return unsupported;
    return args.run("prim_search", args.count, {keys->d_data, needles->d_data, output}) ? 0 : launch;
}

extern "C" int32_t tenzza_prim_repeat_interleave(const Column *src, const U32 *repeats, U64 count,
                                                 Column *dst, int32_t device) {
    if (device || !compatible(src, dst) || (src->row_count && !repeats)) return invalid;
    if (count > INT32_MAX || src->row_count > INT32_MAX) return overflow;
    if (!src->row_count) return count ? bounds : finish(dst, 0);
    Args args{U32(count), U32(src->row_count), 4, TENZZA_DTYPE_U32, 1, 1};
    Scratch ends(4ull * args.rows), ids(count * 4);
    if (!ends.ptr || (count && !ids.ptr)) return allocation;
    int status = scan(repeats, ends.ptr, args.rows, TENZZA_DTYPE_U32, 0);
    if (status) return status;
    if (!m8::flush()) return launch;
    if (ends.words()[args.rows - 1] != count) return bounds;
    for (U32 row = 1; row < args.rows; ++row)
        if (ends.words()[row] < ends.words()[row - 1]) return overflow;
    m8::BatchScope batch;
    if (count && !args.run("prim_search", count, {ends.ptr, nullptr, ids.ptr})) return launch;
    return tenzza_prim_gather(src, static_cast<const int32_t *>(ids.ptr), count, 0, dst, device);
}

static int runStarts(const Column *keys, Column *unique, U64 *groups, Scratch &ids) {
    U64 count = keys->row_count;
    Args args{U32(count), 0, width(keys->dtype), U32(keys->dtype)};
    if (!args.width || args.width > 8) return unsupported;
    if (!keys->d_data || !unique->d_data) return invalid;
    Scratch heads(count);
    if (!ids.ptr || !heads.ptr) return allocation;
    {
        m8::BatchScope batch;
        if (!args.run("prim_heads", count, {keys->d_data, keys->d_valid_bits, heads.ptr})) return launch;
        int status = tenzza_prim_select_nonzero(static_cast<uint8_t *>(heads.ptr), nullptr, count, ids.words(), groups, 0);
        if (status) return status;
    }
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    ids.words()[*groups] = U32(count);
    return tenzza_prim_gather(keys, static_cast<int32_t *>(ids.ptr), *groups, 0, unique, 0);
}

extern "C" int32_t tenzza_prim_rle_unique(const Column *keys, Column *unique, U32 *lengths,
                                          U64 *groups, int32_t device) {
    if (device || !compatible(keys, unique) || !groups || (keys->row_count && !lengths)) return invalid;
    *groups = 0;
    if (!keys->row_count) return finish(unique, 0);
    if (keys->row_count > INT32_MAX) return overflow;
    Scratch ids(4 * (keys->row_count + 1));
    int status = runStarts(keys, unique, groups, ids);
    if (status) return status;
    if (!m8::dispatch("prim_lengths", *groups, {ids.ptr, lengths})) return launch;
    if (!m8::inBatch() && m8::hasPendingWork() && !m8::flush()) return launch;
    return 0;
}

extern "C" int32_t tenzza_prim_reduce_by_key(const Column *keys, const Column *values, int32_t kind,
        Column *unique, Column *dst, U64 *groups, int32_t device) {
    if (device || !compatible(keys, unique) || !flat(dst) || !groups || kind < 0 || kind > 4 ||
        (kind && !values) || (values && (!flat(values) || values->row_count != keys->row_count))) return invalid;
    *groups = 0;
    if (!keys->row_count) {
        finish(unique, 0);
        return finish(dst, 0);
    }
    if (!dst->d_data || (kind && !values->d_data)) return invalid;
    if (keys->row_count > INT32_MAX) return overflow;
    int type = kind ? values->dtype : TENZZA_DTYPE_U32;
    Args args{0, 0, width(type), U32(type), U32(kind), width(dst->dtype), U64(dst->dtype)};
    if (!args.width || args.width > 8 || !args.pass) return unsupported;
    bool floating = type == TENZZA_DTYPE_F32 || type == TENZZA_DTYPE_F64;
    bool outFloat = dst->dtype == TENZZA_DTYPE_F32 || dst->dtype == TENZZA_DTYPE_F64;
    if (kind == 4) {
        if (floating || args.pass != 16) return unsupported;
    } else if (kind == 2 || kind == 3) {
        if (dst->dtype != type) return unsupported;
    } else if (floating != outFloat || args.pass < 4 || args.pass > 8 || (floating && args.pass < args.width)) {
        return unsupported;
    }
    Scratch ids(4 * (keys->row_count + 1));
    int status = runStarts(keys, unique, groups, ids);
    if (status) return status;
    Scratch flags(*groups);
    if (!flags.ptr) return allocation;
    m8::BatchScope batch;
    if (!args.run("prim_reduce", *groups, {ids.ptr, values ? values->d_data : nullptr,
            values ? values->d_valid_bits : nullptr, dst->d_data, flags.ptr})) return launch;
    return finish(dst, *groups, flags.ptr);
}
