// SPDX-License-Identifier: Apache-2.0
// L2-Partitioned + SIMD-Adjacent-Dedup COUNT(DISTINCT) Dispatcher for Metal 4
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>
#include <vector>

namespace {
using U32 = uint32_t;
using U64 = uint64_t;

struct DistBuf {
    void *ptr = nullptr;
    DistBuf() = default;
    DistBuf(const DistBuf &) = delete;
    DistBuf &operator=(const DistBuf &) = delete;
    DistBuf(DistBuf &&o) noexcept : ptr(std::exchange(o.ptr, nullptr)) {}
    DistBuf &operator=(DistBuf &&o) noexcept {
        if (this != &o) {
            if (ptr) tenzza_device_free(ptr, 0);
            ptr = std::exchange(o.ptr, nullptr);
        }
        return *this;
    }
    ~DistBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t bytes) {
        if (ptr) { tenzza_device_free(ptr, 0); ptr = nullptr; }
        return !tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) && ptr != nullptr;
    }
    U32 *u32() const { return static_cast<U32 *>(ptr); }
};

struct DistL2Cfg {
    U32 rows, groups, numParts, logParts, numHistBlocks, htCap, numWorkers, dtype, flags, pad;
};
static_assert(sizeof(DistL2Cfg) == 40);

inline bool isDistScalar(int dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F64) || dt == TENZZA_DTYPE_BOOL;
}
} // namespace

namespace m8 {

// Returns 0 on success, >0 to fall back to general agg_distinct_ht, <0 on fatal error.
int tryL2PartitionedCountDistinct(const TenzzaColumnView &src,
                                  U32 rows,
                                  U32 groups,
                                  const U64 *aggFilterMask,
                                  const U64 *globalFilterMask,
                                  const U32 *rowGroupBuf, // nullptr if ungrouped (groups == 1)
                                  TenzzaColumnView &dst) {
    if (rows < 65536u || groups == 0u || !dst.d_data) return 1;
    const bool isText = (src.dtype == TENZZA_DTYPE_VARCHAR);
    const bool isCanonDict = isText && src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                             src.dict_is_canonical && src.d_dict_codes != nullptr;
    if (isText && !isCanonDict) return 1;
    if (!isText && (!isDistScalar(src.dtype) || src.storage_kind != TENZZA_STORAGE_FLAT)) return 1;
    if (src.d_indexed_row_ids) return 1;
    if (dst.dtype != TENZZA_DTYPE_I64 && dst.dtype != TENZZA_DTYPE_U64) return 1;

    DistL2Cfg cfg{};
    cfg.rows = rows;
    cfg.groups = groups;
    if (rows >= 8388608u) {
        cfg.numParts = 1024u;
        cfg.logParts = 10u;
    } else if (rows >= 4194304u) {
        cfg.numParts = 512u;
        cfg.logParts = 9u;
    } else if (rows >= 1048576u) {
        cfg.numParts = 256u;
        cfg.logParts = 8u;
    } else {
        cfg.numParts = 128u;
        cfg.logParts = 7u;
    }
    cfg.numHistBlocks = std::min<U32>(256u, std::max<U32>(1u, (rows + 255u) / 256u));
    cfg.dtype = U32(src.dtype);
    cfg.flags = (src.d_valid_bits ? 1u : 0u) |
                (aggFilterMask ? 2u : 0u) |
                (globalFilterMask ? 4u : 0u) |
                (rowGroupBuf ? 8u : 0u) |
                (isCanonDict ? 16u : 0u);

    const size_t histElems = size_t(cfg.numHistBlocks) * size_t(cfg.numParts);
    DistBuf blockHist, blockOff, partOff, gCounts, nextPart, ovf;
    if (!blockHist.alloc(histElems * 4u) || !blockOff.alloc(histElems * 4u) ||
        !partOff.alloc((size_t(cfg.numParts) + 1u) * 4u) ||
        !gCounts.alloc(size_t(groups) * 4u) || !nextPart.alloc(4u) || !ovf.alloc(4u)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    // Pass 1A + 1B: Histogram + Prefix sum (tells us exact surviving tuple count after SIMD adjacent dedup!)
    {
        m8::BatchScope batch;
        if (!m8::dispatchGroups("dist_l2_hist", cfg.numHistBlocks, 256u,
                                {isCanonDict ? nullptr : src.d_data,
                                 isCanonDict ? src.d_dict_codes : nullptr,
                                 src.d_valid_bits, aggFilterMask, globalFilterMask,
                                 rowGroupBuf, blockHist.ptr},
                                &cfg, sizeof(cfg))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (!m8::dispatchGroups("dist_l2_prefix", 1u, 256u,
                                {blockHist.ptr, blockOff.ptr, partOff.ptr},
                                &cfg, sizeof(cfg))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const U32 survived = partOff.u32()[cfg.numParts];
    if (survived == 0u) {
        std::memset(dst.d_data, 0, size_t(groups) * 8u);
        const size_t gMaskBytes = ((size_t(groups) + 63u) / 64u) * 8u;
        if (dst.d_valid_bits) {
            std::memset(dst.d_valid_bits, 0xFF, gMaskBytes);
            if (groups & 63u) dst.d_valid_bits[groups >> 6u] = (1ull << (groups & 63u)) - 1ull;
        }
        dst.row_count = groups;
        dst.has_nulls = 0u;
        return 0;
    }

    // Find max partition count to pick exact zero-overflow htCap!
    U32 maxPartCnt = 0u;
    const U32 *po = partOff.u32();
    for (U32 p = 0u; p < cfg.numParts; ++p) {
        U32 c = po[p + 1u] - po[p];
        if (c > maxPartCnt) maxPartCnt = c;
    }
    U32 htCap = (maxPartCnt <= 1024u)
                    ? 2048u
                    : U32(std::clamp<U64>(std::bit_ceil(U64(maxPartCnt) * 2ull), 2048ull, 131072ull));

    DistBuf tuples, htRep;
    if (!tuples.alloc(size_t(survived) * 16u)) return TENZZA_AGG_ERR_DEVICE_ALLOC;

    bool scattered = false;
    bool ok = false;
    for (int attempt = 0; attempt < 3; ++attempt) {
        cfg.htCap = htCap;
        const size_t perWorkerBytes = size_t(htCap) * 4u;
        cfg.numWorkers = U32(std::clamp<size_t>((8u * 1024u * 1024u) / std::max<size_t>(1u, perWorkerBytes), 12u, 24u));
        if (!htRep.alloc(size_t(cfg.numWorkers) * size_t(htCap) * 4u)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        {
            m8::BatchScope batch;
            if (!scattered) {
                if (!m8::dispatchGroups("dist_l2_scatter", cfg.numHistBlocks, 256u,
                                        {isCanonDict ? nullptr : src.d_data,
                                         isCanonDict ? src.d_dict_codes : nullptr,
                                         src.d_valid_bits, aggFilterMask, globalFilterMask,
                                         rowGroupBuf, blockOff.ptr, tuples.ptr},
                                        &cfg, sizeof(cfg))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                scattered = true;
            }
            if (!m8::fillZero(gCounts.ptr, size_t(groups) * 4u) ||
                !m8::fillZero(nextPart.ptr, 4u) || !m8::fillZero(ovf.ptr, 4u)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (!m8::dispatchGroups("dist_l2_reduce", cfg.numWorkers, 256u,
                                    {partOff.ptr, tuples.ptr, htRep.ptr, nextPart.ptr, gCounts.ptr, ovf.ptr},
                                    &cfg, sizeof(cfg))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (groups >= 4096u) {
                if (!m8::dispatchRW("dist_l2_write_u64", groups, {gCounts.ptr, dst.d_data},
                                    (1u << 1), &groups, sizeof(groups))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (*ovf.u32() == 0u) { ok = true; break; }
        if (htCap >= 131072u) return 1;
        htCap *= 2u;
    }
    if (!ok) return 1;

    if (groups < 4096u) {
        auto *out64 = static_cast<U64 *>(dst.d_data);
        const U32 *gc = gCounts.u32();
        for (U32 g = 0u; g < groups; ++g) out64[g] = gc[g];
    }
    const size_t gMaskBytes = ((size_t(groups) + 63u) / 64u) * 8u;
    if (dst.d_valid_bits) {
        std::memset(dst.d_valid_bits, 0xFF, gMaskBytes);
        if (groups & 63u) dst.d_valid_bits[groups >> 6u] = (1ull << (groups & 63u)) - 1ull;
    }
    dst.row_count = groups;
    dst.has_nulls = 0u;
    return 0;
}

int tryL2PartitionedCountDistinctBatch(const TenzzaTableDesc &input,
                                       const TenzzaAggPlanDesc &plan,
                                       const std::vector<uint32_t> &distOrigIdx,
                                       uint32_t rows,
                                       uint32_t groups,
                                       const uint32_t *rowGroupBuf,
                                       TenzzaAggResultDesc &out,
                                       std::vector<uint8_t> &handledOut) {
    const size_t n = distOrigIdx.size();
    handledOut.assign(n, 0u);
    if (n <= 1u || rows < 65536u || groups == 0u) return 0;

    struct Item {
        size_t idx = 0u;
        const TenzzaColumnView *src = nullptr;
        TenzzaColumnView *dst = nullptr;
        const U64 *aggFilter = nullptr;
        bool isCanonDict = false;
        DistL2Cfg cfg{};
        DistBuf blockHist, blockOff, partOff, gCounts, nextPart, ovf, tuples, htRep;
        U32 survived = 0u;
        U32 htCap = 2048u;
    };
    std::vector<Item> items;
    items.reserve(n);
    for (size_t i = 0u; i < n; ++i) {
        const auto &spec = plan.aggs[distOrigIdx[i]];
        const auto &src = input.cols[spec.value_col_idx];
        auto &dst = out.out_agg_cols[distOrigIdx[i]];
        if (!dst.d_data || src.d_indexed_row_ids) continue;
        if (dst.dtype != TENZZA_DTYPE_I64 && dst.dtype != TENZZA_DTYPE_U64) continue;
        const bool isText = (src.dtype == TENZZA_DTYPE_VARCHAR);
        const bool isCanonDict = isText && src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                                 src.dict_is_canonical && src.d_dict_codes != nullptr;
        if (isText && !isCanonDict) continue;
        if (!isText && (!isDistScalar(src.dtype) || src.storage_kind != TENZZA_STORAGE_FLAT)) continue;
        Item it;
        it.idx = i;
        it.src = &src;
        it.dst = &dst;
        it.aggFilter = spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr;
        it.isCanonDict = isCanonDict;
        it.cfg.rows = rows;
        it.cfg.groups = groups;
        if (rows >= 8388608u) {
            it.cfg.numParts = 1024u;
            it.cfg.logParts = 10u;
        } else if (rows >= 4194304u) {
            it.cfg.numParts = 512u;
            it.cfg.logParts = 9u;
        } else if (rows >= 1048576u) {
            it.cfg.numParts = 256u;
            it.cfg.logParts = 8u;
        } else {
            it.cfg.numParts = 128u;
            it.cfg.logParts = 7u;
        }
        it.cfg.numHistBlocks = std::min<U32>(256u, std::max<U32>(1u, (rows + 255u) / 256u));
        it.cfg.dtype = U32(src.dtype);
        it.cfg.flags = (src.d_valid_bits ? 1u : 0u) |
                       (it.aggFilter ? 2u : 0u) |
                       (plan.d_global_filter_bitmask_or_null ? 4u : 0u) |
                       (rowGroupBuf ? 8u : 0u) |
                       (isCanonDict ? 16u : 0u);
        const size_t histElems = size_t(it.cfg.numHistBlocks) * size_t(it.cfg.numParts);
        if (!it.blockHist.alloc(histElems * 4u) || !it.blockOff.alloc(histElems * 4u) ||
            !it.partOff.alloc((size_t(it.cfg.numParts) + 1u) * 4u) ||
            !it.gCounts.alloc(size_t(groups) * 4u) || !it.nextPart.alloc(4u) || !it.ovf.alloc(4u)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        items.push_back(std::move(it));
    }
    if (items.size() <= 1u) return 0;

    {
        m8::BatchScope batch;
        for (auto &it : items) {
            if (!m8::dispatchGroupsRW("dist_l2_hist", it.cfg.numHistBlocks, 256u,
                                      {it.isCanonDict ? nullptr : it.src->d_data,
                                       it.isCanonDict ? it.src->d_dict_codes : nullptr,
                                       it.src->d_valid_bits, it.aggFilter,
                                       plan.d_global_filter_bitmask_or_null,
                                       rowGroupBuf, it.blockHist.ptr},
                                      (1u << 6), &it.cfg, sizeof(it.cfg))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
        for (auto &it : items) {
            if (!m8::dispatchGroupsRW("dist_l2_prefix", 1u, 256u,
                                      {it.blockHist.ptr, it.blockOff.ptr, it.partOff.ptr},
                                      (1u << 1) | (1u << 2), &it.cfg, sizeof(it.cfg))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const size_t gMaskBytes = ((size_t(groups) + 63u) / 64u) * 8u;
    std::vector<size_t> active;
    for (size_t k = 0u; k < items.size(); ++k) {
        auto &it = items[k];
        it.survived = it.partOff.u32()[it.cfg.numParts];
        if (it.survived == 0u) {
            std::memset(it.dst->d_data, 0, size_t(groups) * 8u);
            if (it.dst->d_valid_bits) {
                std::memset(it.dst->d_valid_bits, 0xFF, gMaskBytes);
                if (groups & 63u) it.dst->d_valid_bits[groups >> 6u] = (1ull << (groups & 63u)) - 1ull;
            }
            it.dst->row_count = groups;
            it.dst->has_nulls = 0u;
            handledOut[it.idx] = 1u;
            continue;
        }
        U32 maxPartCnt = 0u;
        const U32 *po = it.partOff.u32();
        for (U32 p = 0u; p < it.cfg.numParts; ++p) {
            U32 c = po[p + 1u] - po[p];
            if (c > maxPartCnt) maxPartCnt = c;
        }
        it.htCap = (maxPartCnt <= 1024u)
                       ? 2048u
                       : U32(std::clamp<U64>(std::bit_ceil(U64(maxPartCnt) * 2ull), 2048ull, 131072ull));
        it.cfg.htCap = it.htCap;
        const size_t perWorkerBytes = size_t(it.htCap) * 4u;
        it.cfg.numWorkers = U32(std::clamp<size_t>((8u * 1024u * 1024u) / std::max<size_t>(1u, perWorkerBytes), 12u, 24u));
        if (!it.tuples.alloc(size_t(it.survived) * 16u) ||
            !it.htRep.alloc(size_t(it.cfg.numWorkers) * size_t(it.htCap) * 4u)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        active.push_back(k);
    }

    if (!active.empty()) {
        {
            m8::BatchScope batch;
            for (size_t k : active) {
                auto &it = items[k];
                if (!m8::fillZero(it.gCounts.ptr, size_t(groups) * 4u) ||
                    !m8::fillZero(it.nextPart.ptr, 4u) || !m8::fillZero(it.ovf.ptr, 4u)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
            for (size_t k : active) {
                auto &it = items[k];
                if (!m8::dispatchGroupsRW("dist_l2_scatter", it.cfg.numHistBlocks, 256u,
                                          {it.isCanonDict ? nullptr : it.src->d_data,
                                           it.isCanonDict ? it.src->d_dict_codes : nullptr,
                                           it.src->d_valid_bits, it.aggFilter,
                                           plan.d_global_filter_bitmask_or_null,
                                           rowGroupBuf, it.blockOff.ptr, it.tuples.ptr},
                                          (1u << 7), &it.cfg, sizeof(it.cfg))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
            for (size_t k : active) {
                auto &it = items[k];
                if (!m8::dispatchGroupsRW("dist_l2_reduce", it.cfg.numWorkers, 256u,
                                          {it.partOff.ptr, it.tuples.ptr, it.htRep.ptr,
                                           it.nextPart.ptr, it.gCounts.ptr, it.ovf.ptr},
                                          (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5),
                                          &it.cfg, sizeof(it.cfg))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
            if (groups >= 4096u) {
                for (size_t k : active) {
                    auto &it = items[k];
                    if (!m8::dispatchRW("dist_l2_write_u64", groups, {it.gCounts.ptr, it.dst->d_data},
                                        (1u << 1), &groups, sizeof(groups))) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                }
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        for (size_t k : active) {
            auto &it = items[k];
            if (*it.ovf.u32() != 0u) continue;
            if (groups < 4096u) {
                auto *out64 = static_cast<U64 *>(it.dst->d_data);
                const U32 *gc = it.gCounts.u32();
                for (U32 g = 0u; g < groups; ++g) out64[g] = gc[g];
            }
            if (it.dst->d_valid_bits) {
                std::memset(it.dst->d_valid_bits, 0xFF, gMaskBytes);
                if (groups & 63u) it.dst->d_valid_bits[groups >> 6u] = (1ull << (groups & 63u)) - 1ull;
            }
            it.dst->row_count = groups;
            it.dst->has_nulls = 0u;
            handledOut[it.idx] = 1u;
        }
    }
    return 0;
}

} // namespace m8
