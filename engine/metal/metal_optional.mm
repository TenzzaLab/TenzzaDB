#include "metal_varchar_store.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_setop_api.h"
#include "tenzza_string_api.h"
#include "tenzza_agg_api.h"
#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

int32_t tenzza_expr_eval_lift(
    const TenzzaExprProgramDesc *,
    const TenzzaExprLiftSpec *,
    const TenzzaColumnView *,
    uint32_t,
    TenzzaColumnView *,
    double *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
int32_t tenzza_expr_eval_aot(
    int32_t,
    const TenzzaColumnView *,
    uint32_t,
    int64_t,
    int64_t,
    TenzzaColumnView *,
    double *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
int32_t tenzza_expr_eval_strftime(
    const TenzzaColumnView *,
    const char *,
    uint32_t,
    TenzzaColumnView *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
namespace {
bool isAsciiWs(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

int32_t buildCanonicalDict(const std::vector<std::string> &entries, const uint64_t *dictValidIn,
                           const uint32_t *srcCodes, uint64_t rowCount, uint64_t *srcValidBits,
                           bool srcHasNulls, bool canBorrowCodes, const int32_t *indexedRowIds,
                           uint64_t baseTableRows, uint8_t allowNullSentinel, uint8_t canonicalize,
                           TenzzaColumnView *dstOut, uint8_t *ownsCodesOut, int32_t device) {
    uint32_t oldD = uint32_t(entries.size());
    std::vector<uint32_t> remap(oldD, 0xffffffffu);
    std::vector<uint8_t> outBytes;
    std::vector<uint32_t> outOffs;
    std::vector<uint32_t> outLens;
    std::vector<uint8_t> outDictValid;
    bool changedCodes = false;
    bool hasDictNulls = false;

    if (canonicalize) {
        std::unordered_map<std::string, uint32_t> dedup;
        dedup.reserve(oldD * 2u + 16u);
        outOffs.reserve(oldD + 1u);
        outLens.reserve(oldD);
        outOffs.push_back(0u);
        for (uint32_t i = 0; i < oldD; ++i) {
            bool valid = !dictValidIn || ((dictValidIn[i >> 6] >> (i & 63)) & 1ull);
            if (!valid) {
                remap[i] = 0xffffffffu;
                changedCodes = true;
                hasDictNulls = true;
                continue;
            }
            auto [it, inserted] = dedup.emplace(entries[i], uint32_t(outLens.size()));
            if (inserted) {
                outBytes.insert(outBytes.end(), entries[i].begin(), entries[i].end());
                outOffs.push_back(uint32_t(outBytes.size()));
                outLens.push_back(uint32_t(entries[i].size()));
            }
            remap[i] = it->second;
            if (remap[i] != i) changedCodes = true;
        }
    } else {
        outOffs.reserve(oldD + 1u);
        outLens.reserve(oldD);
        outOffs.push_back(0u);
        for (uint32_t i = 0; i < oldD; ++i) {
            bool valid = !dictValidIn || ((dictValidIn[i >> 6] >> (i & 63)) & 1ull);
            if (!valid) hasDictNulls = true;
            outBytes.insert(outBytes.end(), entries[i].begin(), entries[i].end());
            outOffs.push_back(uint32_t(outBytes.size()));
            outLens.push_back(uint32_t(entries[i].size()));
            remap[i] = i;
        }
    }

    uint32_t newD = uint32_t(outLens.size());
    void *dData = nullptr, *dOffs = nullptr, *dLens = nullptr, *dCodes = nullptr, *dValid = nullptr, *dDictValid = nullptr;
    auto cleanup = [&]() {
        if (dData) tenzza_device_free(dData, device);
        if (dOffs) tenzza_device_free(dOffs, device);
        if (dLens) tenzza_device_free(dLens, device);
        if (dCodes) tenzza_device_free(dCodes, device);
        if (dValid) tenzza_device_free(dValid, device);
        if (dDictValid) tenzza_device_free(dDictValid, device);
    };
    if (tenzza_device_alloc(std::max<size_t>(16u, outBytes.size()), &dData, device) ||
        tenzza_device_alloc((size_t(newD) + 1u) * 4u, &dOffs, device) ||
        tenzza_device_alloc(std::max<size_t>(1u, newD) * 4u, &dLens, device)) {
        cleanup();
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    if (!outBytes.empty()) std::memcpy(dData, outBytes.data(), outBytes.size());
    std::memcpy(dOffs, outOffs.data(), (size_t(newD) + 1u) * 4u);
    if (newD) std::memcpy(dLens, outLens.data(), size_t(newD) * 4u);

    if (!canonicalize && hasDictNulls && dictValidIn && newD) {
        size_t dw = (size_t(newD) + 63u) / 64u;
        if (tenzza_device_alloc(dw * 8u, &dDictValid, device)) { cleanup(); return TENZZA_EXPR_ERR_DEVICE_ALLOC; }
        std::memcpy(dDictValid, dictValidIn, dw * 8u);
    }

    bool needNewCodes = !canBorrowCodes || changedCodes || indexedRowIds != nullptr;
    uint8_t outHasNulls = srcHasNulls ? 1u : 0u;
    const uint32_t *finalCodes = srcCodes;
    uint64_t *finalValid = srcValidBits;

    if (needNewCodes) {
        if (tenzza_device_alloc(std::max<size_t>(1u, size_t(rowCount)) * 4u, &dCodes, device)) {
            cleanup();
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        size_t vw = (size_t(rowCount) + 63u) / 64u;
        bool allocValid = srcHasNulls || hasDictNulls || (indexedRowIds && allowNullSentinel);
        if (allocValid && rowCount) {
            if (tenzza_device_alloc(vw * 8u, &dValid, device)) { cleanup(); return TENZZA_EXPR_ERR_DEVICE_ALLOC; }
        }
        if (rowCount) {
            // Resolve row codes (optionally via indexedRowIds) then remap via GPU gather!
            void *tmpBaseCodes = nullptr;
            void *tmpBaseValid = nullptr;
            const int32_t *inCodes = reinterpret_cast<const int32_t *>(srcCodes);
            const uint64_t *inRowValid = srcValidBits;
            if (indexedRowIds) {
                if (tenzza_device_alloc(size_t(rowCount) * 4u, &tmpBaseCodes, device) ||
                    tenzza_device_alloc(vw * 8u, &tmpBaseValid, device)) {
                    if (tmpBaseCodes) tenzza_device_free(tmpBaseCodes, device);
                    if (tmpBaseValid) tenzza_device_free(tmpBaseValid, device);
                    cleanup();
                    return TENZZA_EXPR_ERR_DEVICE_ALLOC;
                }
                TenzzaColumnView sc{}, dc{};
                sc.dtype = dc.dtype = TENZZA_DTYPE_I32;
                sc.row_count = baseTableRows;
                sc.d_data = const_cast<uint32_t *>(srcCodes);
                sc.d_valid_bits = srcValidBits;
                dc.row_count = rowCount;
                dc.d_data = tmpBaseCodes;
                dc.d_valid_bits = static_cast<uint64_t *>(tmpBaseValid);
                int32_t grc = tenzza_prim_gather(&sc, indexedRowIds, rowCount, allowNullSentinel, &dc, device);
                if (grc) {
                    tenzza_device_free(tmpBaseCodes, device);
                    tenzza_device_free(tmpBaseValid, device);
                    cleanup();
                    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
                if (dc.has_nulls) {
                    auto *cp = static_cast<int32_t *>(tmpBaseCodes);
                    auto *vp = static_cast<const uint64_t *>(tmpBaseValid);
                    for (uint64_t r = 0; r < rowCount; ++r)
                        if (!((vp[r >> 6] >> (r & 63)) & 1ull)) cp[r] = -1;
                    outHasNulls = 1u;
                }
                inCodes = static_cast<const int32_t *>(tmpBaseCodes);
                inRowValid = dc.has_nulls ? static_cast<const uint64_t *>(tmpBaseValid) : nullptr;
            }
            if (changedCodes) {
                void *dRemap = nullptr;
                if (tenzza_device_alloc(std::max<size_t>(1u, oldD) * 4u, &dRemap, device)) {
                    if (tmpBaseCodes) tenzza_device_free(tmpBaseCodes, device);
                    if (tmpBaseValid) tenzza_device_free(tmpBaseValid, device);
                    cleanup();
                    return TENZZA_EXPR_ERR_DEVICE_ALLOC;
                }
                if (oldD) std::memcpy(dRemap, remap.data(), size_t(oldD) * 4u);
                TenzzaColumnView rc{}, oc{};
                rc.dtype = oc.dtype = TENZZA_DTYPE_I32;
                rc.row_count = oldD;
                rc.d_data = dRemap;
                oc.row_count = rowCount;
                oc.d_data = dCodes;
                oc.d_valid_bits = static_cast<uint64_t *>(dValid);
                int32_t grc = tenzza_prim_gather(&rc, inCodes, rowCount, 1, &oc, device);
                tenzza_device_free(dRemap, device);
                if (grc) {
                    if (tmpBaseCodes) tenzza_device_free(tmpBaseCodes, device);
                    if (tmpBaseValid) tenzza_device_free(tmpBaseValid, device);
                    cleanup();
                    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
                if (dValid && inRowValid) {
                    auto *dv = static_cast<uint64_t *>(dValid);
                    for (size_t w = 0; w < vw; ++w) dv[w] &= inRowValid[w];
                    outHasNulls = 1u;
                } else if (oc.has_nulls) {
                    outHasNulls = 1u;
                }
            } else {
                std::memcpy(dCodes, inCodes, size_t(rowCount) * 4u);
                if (dValid) {
                    if (inRowValid) std::memcpy(dValid, inRowValid, vw * 8u);
                    else std::memset(dValid, 0xFF, vw * 8u);
                }
            }
            if (tmpBaseCodes) tenzza_device_free(tmpBaseCodes, device);
            if (tmpBaseValid) tenzza_device_free(tmpBaseValid, device);
        }
        finalCodes = static_cast<const uint32_t *>(dCodes);
        finalValid = static_cast<uint64_t *>(dValid);
    }

    *dstOut = {};
    dstOut->dtype = TENZZA_DTYPE_VARCHAR;
    dstOut->storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    dstOut->row_count = rowCount;
    dstOut->byte_count = outBytes.size();
    dstOut->has_nulls = outHasNulls;
    dstOut->d_data = dData;
    dstOut->d_offs = static_cast<uint32_t *>(dOffs);
    dstOut->d_lens = static_cast<uint32_t *>(dLens);
    dstOut->d_dict_codes = finalCodes;
    dstOut->d_valid_bits = finalValid;
    dstOut->d_dict_valid_bits = static_cast<const uint64_t *>(dDictValid);
    dstOut->dict_cardinality = newD;
    dstOut->dict_is_canonical = canonicalize ? 1u : 0u;
    if (ownsCodesOut) *ownsCodesOut = needNewCodes ? 1u : 0u;
    return TENZZA_EXPR_OK;
}
} // namespace

int32_t tenzza_expr_eval_transient_dict_string(
    const TenzzaColumnView *srcCol,
    const TenzzaTransientDictOpDesc *ops,
    uint32_t numOps,
    uint8_t canonicalize,
    TenzzaColumnView *dstOut,
    uint8_t *ownsCodesOut,
    int32_t device) try {
    if (device || !srcCol || !ops || !numOps || numOps > 8u || !dstOut) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (srcCol->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_UNSUPPORTED;
    TenzzaColumnView resolved = *srcCol;
    std::shared_ptr<const m8::VarcharEntry> pin;
    uint64_t baseTableRows = srcCol->row_count;
    if ((srcCol->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || srcCol->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF)) {
        pin = m8::pinVarchar(*srcCol);
        if (!pin || !pin->isDict) return TENZZA_EXPR_ERR_UNSUPPORTED;
        m8::fillVarcharView(*pin, resolved);
        baseTableRows = pin->totalRows;
        if (srcCol->d_indexed_row_ids) resolved.row_count = srcCol->row_count;
    } else if (srcCol->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (!resolved.d_dict_codes || !resolved.d_offs) return TENZZA_EXPR_ERR_INVALID_ARG;
    uint32_t d = resolved.dict_cardinality;
    if (d > 65536u) return TENZZA_EXPR_ERR_UNSUPPORTED;

    const auto *bytes = static_cast<const uint8_t *>(resolved.d_data);
    bool allAscii = true;
    for (uint64_t i = 0; i < resolved.byte_count; ++i) {
        if (bytes[i] >= 0x80u) { allAscii = false; break; }
    }
    // Check if any op requires UTF-8 non-ASCII fallback
    for (uint32_t o = 0; o < numOps; ++o) {
        if (!allAscii && (ops[o].op_kind == TENZZA_TDICT_OP_TRIM_WS ||
                          ops[o].op_kind == TENZZA_TDICT_OP_LTRIM_WS ||
                          ops[o].op_kind == TENZZA_TDICT_OP_RTRIM_WS ||
                          ops[o].op_kind == TENZZA_TDICT_OP_LOWER_ASCII ||
                          ops[o].op_kind == TENZZA_TDICT_OP_UPPER_ASCII)) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
    }

    std::vector<std::string> entries(d);
    for (uint32_t i = 0; i < d; ++i) {
        uint32_t s = resolved.d_offs[i];
        uint32_t len = resolved.d_lens ? resolved.d_lens[i] : (resolved.d_offs[i + 1u] - s);
        if (len) entries[i].assign(reinterpret_cast<const char *>(bytes + s), len);
    }

    for (uint32_t o = 0; o < numOps; ++o) {
        const auto &op = ops[o];
        switch (op.op_kind) {
            case TENZZA_TDICT_OP_IDENTITY:
                break;
            case TENZZA_TDICT_OP_LOWER_ASCII:
                for (auto &s : entries)
                    for (char &ch : s) if (ch >= 'A' && ch <= 'Z') ch = char(ch + 32);
                break;
            case TENZZA_TDICT_OP_UPPER_ASCII:
                for (auto &s : entries)
                    for (char &ch : s) if (ch >= 'a' && ch <= 'z') ch = char(ch - 32);
                break;
            case TENZZA_TDICT_OP_TRIM_WS:
            case TENZZA_TDICT_OP_LTRIM_WS:
            case TENZZA_TDICT_OP_RTRIM_WS:
                for (auto &s : entries) {
                    size_t b = 0, e = s.size();
                    if (op.op_kind != TENZZA_TDICT_OP_RTRIM_WS)
                        while (b < e && isAsciiWs(uint8_t(s[b]))) ++b;
                    if (op.op_kind != TENZZA_TDICT_OP_LTRIM_WS)
                        while (e > b && isAsciiWs(uint8_t(s[e - 1]))) --e;
                    if (b || e != s.size()) s = s.substr(b, e - b);
                }
                break;
            case TENZZA_TDICT_OP_SUBSTRING_UTF8:
            case TENZZA_TDICT_OP_SUBSTRING_ASCII: {
                // Delegate exact UTF-8/ASCII DuckDB substring semantics to tenzza_string_eval_flat on D entries!
                std::vector<uint8_t> tmpB;
                std::vector<uint32_t> tmpO(d + 1u, 0u), tmpL(d, 0u);
                for (uint32_t i = 0; i < d; ++i) {
                    tmpO[i] = uint32_t(tmpB.size());
                    tmpL[i] = uint32_t(entries[i].size());
                    tmpB.insert(tmpB.end(), entries[i].begin(), entries[i].end());
                }
                tmpO[d] = uint32_t(tmpB.size());
                void *inD = nullptr, *inO = nullptr, *inL = nullptr;
                void *outD = nullptr, *outO = nullptr, *outL = nullptr;
                size_t capB = std::max<size_t>(16u, tmpB.size());
                if (tenzza_device_alloc(capB, &inD, device) || tenzza_device_alloc((size_t(d) + 1u) * 4u, &inO, device) ||
                    tenzza_device_alloc(std::max<size_t>(1u, d) * 4u, &inL, device) ||
                    tenzza_device_alloc(capB, &outD, device) || tenzza_device_alloc((size_t(d) + 1u) * 4u, &outO, device) ||
                    tenzza_device_alloc(std::max<size_t>(1u, d) * 4u, &outL, device)) {
                    for (void *p : {inD, inO, inL, outD, outO, outL}) if (p) tenzza_device_free(p, device);
                    return TENZZA_EXPR_ERR_DEVICE_ALLOC;
                }
                if (!tmpB.empty()) std::memcpy(inD, tmpB.data(), tmpB.size());
                std::memcpy(inO, tmpO.data(), (size_t(d) + 1u) * 4u);
                if (d) std::memcpy(inL, tmpL.data(), size_t(d) * 4u);
                TenzzaColumnView sv{}, dv{};
                sv.dtype = dv.dtype = TENZZA_DTYPE_VARCHAR;
                sv.row_count = dv.row_count = d;
                sv.byte_count = tmpB.size();
                dv.byte_count = capB;
                sv.d_data = inD; sv.d_offs = static_cast<uint32_t *>(inO); sv.d_lens = static_cast<uint32_t *>(inL);
                dv.d_data = outD; dv.d_offs = static_cast<uint32_t *>(outO); dv.d_lens = static_cast<uint32_t *>(outL);
                TenzzaStringSliceDesc sl{};
                sl.start_pos = op.param0;
                sl.slice_len = op.param1;
                sl.is_utf8 = (op.op_kind == TENZZA_TDICT_OP_SUBSTRING_UTF8) ? 1u : 0u;
                int32_t rc = tenzza_string_eval_flat(&sv, TENZZA_STR_OP_SUBSTRING_UTF8, nullptr, &sl, &dv, device);
                if (!rc) {
                    const auto *ob = static_cast<const char *>(outD);
                    const auto *oo = static_cast<const uint32_t *>(outO);
                    const auto *ol = static_cast<const uint32_t *>(outL);
                    for (uint32_t i = 0; i < d; ++i) entries[i].assign(ob + oo[i], ol[i]);
                }
                for (void *p : {inD, inO, inL, outD, outO, outL}) if (p) tenzza_device_free(p, device);
                if (rc) return TENZZA_EXPR_ERR_UNSUPPORTED;
                break;
            }
            default:
                return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
    }

    const bool canBorrow = (srcCol->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                            !srcCol->d_indexed_row_ids);
    return buildCanonicalDict(entries, resolved.d_dict_valid_bits, resolved.d_dict_codes, resolved.row_count,
                              resolved.d_valid_bits, resolved.has_nulls != 0, canBorrow,
                              srcCol->d_indexed_row_ids, baseTableRows, srcCol->indexed_allow_null_sentinel,
                              canonicalize, dstOut, ownsCodesOut, device);
} catch (...) { return TENZZA_EXPR_ERR_DEVICE_ALLOC; }

int32_t tenzza_dict_canonicalize(
    const TenzzaColumnView *srcDict,
    TenzzaColumnView *dstCanonOut,
    int32_t device) {
    if (device || !srcDict || !dstCanonOut) return TENZZA_EXPR_ERR_INVALID_ARG;
    TenzzaTransientDictOpDesc idOp{TENZZA_TDICT_OP_IDENTITY, 0, 0, 0};
    uint8_t owns = 0;
    return tenzza_expr_eval_transient_dict_string(srcDict, &idOp, 1u, 1u, dstCanonOut, &owns, device);
}

int32_t tenzza_dict_materialize_flat(
    const TenzzaColumnView *srcDict,
    TenzzaColumnView *dstFlatOut,
    int32_t device) {
    if (device || !srcDict || !dstFlatOut) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (srcDict->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
        (srcDict->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_REF && srcDict->storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF)) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (srcDict->row_count && !dstFlatOut->d_offs) return TENZZA_EXPR_ERR_INVALID_ARG;
    int32_t rc = tenzza_prim_gather(srcDict, nullptr, srcDict->row_count, 0, dstFlatOut, device);
    if (rc == TENZZA_PRIM_ERR_INVALID_ARG) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (rc == TENZZA_PRIM_ERR_OVERFLOW) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    if (rc == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
    return rc ? TENZZA_EXPR_ERR_KERNEL_LAUNCH : TENZZA_EXPR_OK;
}
int32_t tenzza_expr_eval_json(
    const TenzzaColumnView *,
    const TenzzaJsonEvalSpec *,
    TenzzaColumnView *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
int32_t tenzza_expr_eval_tzdb_zone(
    const TenzzaColumnView *,
    const TenzzaTzdbEvalSpec *,
    TenzzaColumnView *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
int32_t tenzza_vector_distance_eval(
    const TenzzaColumnView *,
    const TenzzaColumnView *,
    const TenzzaVectorSearchSpec *,
    TenzzaColumnView *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
int32_t tenzza_vector_topk_eval(
    const TenzzaColumnView *,
    const TenzzaVectorSearchSpec *,
    uint32_t *,
    float *,
    uint64_t *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
int32_t tenzza_vector_ivfpq_build(
    const TenzzaColumnView *,
    const TenzzaIvfPqParams *,
    TenzzaIvfPqHandle *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
int32_t tenzza_vector_ivfpq_search(
    TenzzaIvfPqHandle,
    const TenzzaVectorSearchSpec *,
    uint32_t,
    uint32_t *,
    float *,
    uint64_t *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
void tenzza_vector_ivfpq_destroy(
    TenzzaIvfPqHandle) {}
int32_t tenzza_agg_res_fixed_count_topn(
    uint64_t,
    uint64_t,
    uint32_t,
    int32_t,
    int64_t,
    uint32_t,
    TenzzaFixedCountRow *,
    uint32_t *) { return TENZZA_ERR_UNSUPPORTED; }
int32_t tenzza_agg_res_distinct_i64(
    uint64_t,
    uint64_t,
    uint32_t,
    uint64_t *) { return TENZZA_ERR_UNSUPPORTED; }
int32_t tenzza_agg_string_list_eval(
    const TenzzaStringListAggSpec *,
    TenzzaColumnView *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
int32_t tenzza_agg_multi_quantile_mode_eval(
    const TenzzaMultiQuantileModeSpec *,
    TenzzaColumnView *,
    int32_t) { return TENZZA_ERR_UNSUPPORTED; }
void tenzza_agg_free_nested_output(
    TenzzaColumnView *,
    int32_t) {}
