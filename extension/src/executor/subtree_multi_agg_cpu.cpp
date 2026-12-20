// SPDX-License-Identifier: Apache-2.0
// Parallel radix-partitioned flat open-addressing CPU fallback executor for
// leaf multi-aggregate & Top-N subtrees. Schema-agnostic, strict -std=c++11.
#include "executor/subtree_multi_agg_internal.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/storage_workers.hpp"
#include "executor/table_cache_invalidation.hpp"
#include "storage/tzdb_duck_bridge.hpp"

#include "tenzza_execution_mode.hpp"
#include "tenzza_optimizer_hook.hpp"
#include "abi/native_backend.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/gpu_upload_lock.hpp"
#ifdef TENZZA_PACKED_VARCHAR_130
#include "storage/duckdb_segment_reader.hpp"
#endif

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>


namespace duckdb {
namespace tenzza {

namespace {

using namespace subtree_multi_agg_detail;

// ============================================================================
// 4b. Parallel Radix-Partitioned Flat Open-Addressing CPU Fallback Executor
//     (Zero std::unordered_map; multi-threaded buffered .tzdb / DuckDB scan)
// ============================================================================

inline uint64_t HashCpuGroupKey64(int64_t k0, int64_t k1, uint8_t null_mask) {
    uint64_t h = static_cast<uint64_t>(k0) * 0x9E3779B97F4A7C15ULL;
    h ^= (static_cast<uint64_t>(k1) + 0xBF58476D1CE4E5B9ULL) + (h << 6u) + (h >> 2u);
    h ^= static_cast<uint64_t>(null_mask) * 0x94D049BB133111EBULL;
    h ^= h >> 30u;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27u;
    return h ? h : 1ULL;
}

inline int64_t ReadTzdbFixedRawI64(const uint8_t *vals, LogicalTypeId tid, uint32_t r) {
    switch (tid) {
    case LogicalTypeId::TINYINT:
        return static_cast<int64_t>(reinterpret_cast<const int8_t *>(vals)[r]);
    case LogicalTypeId::SMALLINT:
        return static_cast<int64_t>(reinterpret_cast<const int16_t *>(vals)[r]);
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
        return static_cast<int64_t>(reinterpret_cast<const int32_t *>(vals)[r]);
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        return reinterpret_cast<const int64_t *>(vals)[r];
    case LogicalTypeId::UTINYINT:
        return static_cast<int64_t>(vals[r]);
    case LogicalTypeId::USMALLINT:
        return static_cast<int64_t>(reinterpret_cast<const uint16_t *>(vals)[r]);
    case LogicalTypeId::UINTEGER:
        return static_cast<int64_t>(reinterpret_cast<const uint32_t *>(vals)[r]);
    default:
        return 0LL;
    }
}

inline void CompactDistinctVec(std::vector<int64_t> &v) {
    if (v.size() <= 1u) {
        return;
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

struct FlatUngroupedAcc {
    uint64_t rows;
    uint64_t lo[TENZZA_RES_MULTI_AGG_MAX_AGGS];
    int64_t hi[TENZZA_RES_MULTI_AGG_MAX_AGGS];
    int64_t cnt[TENZZA_RES_MULTI_AGG_MAX_AGGS];
    std::vector<std::vector<int64_t>> distinct_vals;

    FlatUngroupedAcc() : rows(0ULL) {
        std::memset(lo, 0, sizeof(lo));
        std::memset(hi, 0, sizeof(hi));
        std::memset(cnt, 0, sizeof(cnt));
    }

    void Init(const FragmentSubtreeMultiAggSpec &spec, size_t num_dist) {
        rows = 0ULL;
        for (size_t a = 0; a < spec.aggs.size(); ++a) {
            hi[a] = 0LL;
            cnt[a] = 0LL;
            if (spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_MIN_I64) {
                lo[a] = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            } else if (spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_MAX_I64) {
                lo[a] = static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
            } else {
                lo[a] = 0ULL;
            }
        }
        distinct_vals.assign(num_dist, std::vector<int64_t>());
    }

    void UpdateRow(const FragmentSubtreeMultiAggSpec &spec, const int *agg_dist_idx,
                   uint8_t agg_valid_mask, const int64_t *agg_raw) {
        ++rows;
        const size_t na = spec.aggs.size();
        for (size_t a = 0; a < na; ++a) {
            const auto &as = spec.aggs[a].gpu_agg;
            if (as.kind == TENZZA_MA_AGG_COUNT_STAR || (agg_valid_mask & (1u << a)) == 0u) {
                continue;
            }
            const int64_t raw = agg_raw[a];
            switch (as.kind) {
            case TENZZA_MA_AGG_COUNT_NONNULL:
                lo[a]++;
                break;
            case TENZZA_MA_AGG_SUM_I64:
            case TENZZA_MA_AGG_AVG_I64:
                AddI128Host(lo[a], hi[a], raw);
                cnt[a]++;
                break;
            case TENZZA_MA_AGG_MIN_I64: {
                const int64_t tv = ApplyTransformHost(raw, as.aux_op, as.aux_val);
                if (cnt[a] == 0 || tv < static_cast<int64_t>(lo[a])) {
                    lo[a] = static_cast<uint64_t>(tv);
                }
                cnt[a]++;
                break;
            }
            case TENZZA_MA_AGG_MAX_I64: {
                const int64_t tv = ApplyTransformHost(raw, as.aux_op, as.aux_val);
                if (cnt[a] == 0 || tv > static_cast<int64_t>(lo[a])) {
                    lo[a] = static_cast<uint64_t>(tv);
                }
                cnt[a]++;
                break;
            }
            case TENZZA_MA_AGG_SUM_COND_COUNT:
                if (EvalPredHost(raw, as.aux_op, as.aux_val)) {
                    lo[a]++;
                }
                break;
            case TENZZA_MA_AGG_COUNT_DISTINCT_I64: {
                std::vector<int64_t> &dv = distinct_vals[static_cast<size_t>(agg_dist_idx[a])];
                if (dv.size() >= 4096u && dv.size() == dv.capacity()) {
                    CompactDistinctVec(dv);
                }
                dv.push_back(raw);
                break;
            }
            default:
                break;
            }
        }
    }

    void MergeFrom(const FlatUngroupedAcc &other, const FragmentSubtreeMultiAggSpec &spec,
                   const int *agg_dist_idx) {
        rows += other.rows;
        const size_t na = spec.aggs.size();
        for (size_t a = 0; a < na; ++a) {
            switch (spec.aggs[a].gpu_agg.kind) {
            case TENZZA_MA_AGG_COUNT_NONNULL:
            case TENZZA_MA_AGG_SUM_COND_COUNT:
                lo[a] += other.lo[a];
                break;
            case TENZZA_MA_AGG_SUM_I64:
            case TENZZA_MA_AGG_AVG_I64:
                if (other.cnt[a] > 0) {
                    if (cnt[a] == 0) {
                        lo[a] = other.lo[a];
                        hi[a] = other.hi[a];
                    } else {
                        AddI128PairHost(lo[a], hi[a], other.lo[a], other.hi[a]);
                    }
                    cnt[a] += other.cnt[a];
                }
                break;
            case TENZZA_MA_AGG_MIN_I64:
                if (other.cnt[a] > 0) {
                    if (cnt[a] == 0 || static_cast<int64_t>(other.lo[a]) < static_cast<int64_t>(lo[a])) {
                        lo[a] = other.lo[a];
                    }
                    cnt[a] += other.cnt[a];
                }
                break;
            case TENZZA_MA_AGG_MAX_I64:
                if (other.cnt[a] > 0) {
                    if (cnt[a] == 0 || static_cast<int64_t>(other.lo[a]) > static_cast<int64_t>(lo[a])) {
                        lo[a] = other.lo[a];
                    }
                    cnt[a] += other.cnt[a];
                }
                break;
            case TENZZA_MA_AGG_COUNT_DISTINCT_I64: {
                const size_t ds = static_cast<size_t>(agg_dist_idx[a]);
                std::vector<int64_t> &dv = distinct_vals[ds];
                const std::vector<int64_t> &ov = other.distinct_vals[ds];
                dv.insert(dv.end(), ov.begin(), ov.end());
                break;
            }
            default:
                break;
            }
        }
    }
};

struct FlatKeySlot {
    uint64_t hash; // 0 == empty
    int64_t k0;
    int64_t k1;
    uint32_t acc_idx;
    uint8_t null_mask;
    uint8_t _pad[3];

    FlatKeySlot() : hash(0ULL), k0(0LL), k1(0LL), acc_idx(0u), null_mask(0u) {
        _pad[0] = 0u;
        _pad[1] = 0u;
        _pad[2] = 0u;
    }
};

// Contiguous linear-probing hash table storing keys & dense accumulators with zero per-key mallocs.
struct FlatCpuGroupTable {
    size_t nk;
    size_t na;
    size_t num_dist;
    bool needs_hi;
    std::vector<FlatKeySlot> slots;
    std::vector<uint64_t> group_hashes;
    std::vector<int64_t> key0;
    std::vector<int64_t> key1;
    std::vector<uint8_t> key_null_mask;
    std::vector<uint64_t> rows;
    std::vector<uint64_t> agg_lo;
    std::vector<int64_t> agg_hi;
    std::vector<int64_t> agg_cnt;
    std::vector<std::vector<int64_t>> distinct_vals;

    FlatCpuGroupTable() : nk(0u), na(0u), num_dist(0u), needs_hi(false) {}

    void Init(size_t nk_p, size_t na_p, size_t num_dist_p, bool needs_hi_p,
              size_t init_cap = 256u) {
        nk = nk_p;
        na = na_p;
        num_dist = num_dist_p;
        needs_hi = needs_hi_p;
        size_t cap = 64u;
        while (cap < init_cap) {
            cap <<= 1u;
        }
        slots.assign(cap, FlatKeySlot());
        group_hashes.clear();
        key0.clear();
        key1.clear();
        key_null_mask.clear();
        rows.clear();
        agg_lo.clear();
        agg_hi.clear();
        agg_cnt.clear();
        distinct_vals.clear();
    }

    size_t num_groups() const { return rows.size(); }

    void Rehash(size_t new_cap) {
        std::vector<FlatKeySlot> next(new_cap, FlatKeySlot());
        const size_t mask = new_cap - 1u;
        for (size_t i = 0; i < slots.size(); ++i) {
            const FlatKeySlot &s = slots[i];
            if (s.hash == 0ULL) {
                continue;
            }
            size_t pos = static_cast<size_t>(s.hash) & mask;
            while (next[pos].hash != 0ULL) {
                pos = (pos + 1u) & mask;
            }
            next[pos] = s;
        }
        slots.swap(next);
    }

    uint32_t FindOrInsert(uint64_t h, int64_t k0, int64_t k1, uint8_t null_mask,
                          const FragmentSubtreeMultiAggSpec &spec) {
        if ((rows.size() + 1u) * 5u >= slots.size() * 3u) {
            Rehash(slots.size() * 2u);
        }
        const size_t mask = slots.size() - 1u;
        size_t pos = static_cast<size_t>(h) & mask;
        for (;;) {
            FlatKeySlot &s = slots[pos];
            if (s.hash == 0ULL) {
                const uint32_t idx = static_cast<uint32_t>(rows.size());
                s.hash = h;
                s.k0 = k0;
                s.k1 = k1;
                s.acc_idx = idx;
                s.null_mask = null_mask;
                group_hashes.push_back(h);
                key0.push_back(k0);
                if (nk == 2u) {
                    key1.push_back(k1);
                }
                key_null_mask.push_back(null_mask);
                rows.push_back(0ULL);
                for (size_t a = 0; a < na; ++a) {
                    const int32_t kind = spec.aggs[a].gpu_agg.kind;
                    if (kind == TENZZA_MA_AGG_MIN_I64) {
                        agg_lo.push_back(static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
                    } else if (kind == TENZZA_MA_AGG_MAX_I64) {
                        agg_lo.push_back(static_cast<uint64_t>(std::numeric_limits<int64_t>::min()));
                    } else {
                        agg_lo.push_back(0ULL);
                    }
                    if (needs_hi) {
                        agg_hi.push_back(0LL);
                    }
                    agg_cnt.push_back(0LL);
                }
                for (size_t d = 0; d < num_dist; ++d) {
                    distinct_vals.emplace_back();
                }
                return idx;
            }
            if (s.hash == h && s.k0 == k0 && s.k1 == k1 && s.null_mask == null_mask) {
                return s.acc_idx;
            }
            pos = (pos + 1u) & mask;
        }
    }

    void UpdateGroup(uint32_t g, const FragmentSubtreeMultiAggSpec &spec, const int *agg_dist_idx,
                     uint8_t agg_valid_mask, const int64_t *agg_raw) {
        rows[g]++;
        if (na == 0u) {
            return;
        }
        const size_t base = static_cast<size_t>(g) * na;
        for (size_t a = 0; a < na; ++a) {
            const auto &as = spec.aggs[a].gpu_agg;
            if (as.kind == TENZZA_MA_AGG_COUNT_STAR || (agg_valid_mask & (1u << a)) == 0u) {
                continue;
            }
            const int64_t raw = agg_raw[a];
            const size_t slot = base + a;
            switch (as.kind) {
            case TENZZA_MA_AGG_COUNT_NONNULL:
                agg_lo[slot]++;
                break;
            case TENZZA_MA_AGG_SUM_I64:
            case TENZZA_MA_AGG_AVG_I64:
                AddI128Host(agg_lo[slot], agg_hi[slot], raw);
                agg_cnt[slot]++;
                break;
            case TENZZA_MA_AGG_MIN_I64: {
                const int64_t tv = ApplyTransformHost(raw, as.aux_op, as.aux_val);
                if (agg_cnt[slot] == 0 || tv < static_cast<int64_t>(agg_lo[slot])) {
                    agg_lo[slot] = static_cast<uint64_t>(tv);
                }
                agg_cnt[slot]++;
                break;
            }
            case TENZZA_MA_AGG_MAX_I64: {
                const int64_t tv = ApplyTransformHost(raw, as.aux_op, as.aux_val);
                if (agg_cnt[slot] == 0 || tv > static_cast<int64_t>(agg_lo[slot])) {
                    agg_lo[slot] = static_cast<uint64_t>(tv);
                }
                agg_cnt[slot]++;
                break;
            }
            case TENZZA_MA_AGG_SUM_COND_COUNT:
                if (EvalPredHost(raw, as.aux_op, as.aux_val)) {
                    agg_lo[slot]++;
                }
                break;
            case TENZZA_MA_AGG_COUNT_DISTINCT_I64: {
                std::vector<int64_t> &dv =
                    distinct_vals[static_cast<size_t>(g) * num_dist +
                                  static_cast<size_t>(agg_dist_idx[a])];
                if (dv.size() >= 4096u && dv.size() == dv.capacity()) {
                    CompactDistinctVec(dv);
                }
                dv.push_back(raw);
                break;
            }
            default:
                break;
            }
        }
    }

    void MergePartialGroup(const FlatCpuGroupTable &src, uint32_t sg,
                           const FragmentSubtreeMultiAggSpec &spec, const int *agg_dist_idx) {
        const int64_t k0 = src.key0[sg];
        const int64_t k1 = (nk == 2u) ? src.key1[sg] : 0LL;
        const uint8_t nm = src.key_null_mask[sg];
        const uint32_t dg = FindOrInsert(src.group_hashes[sg], k0, k1, nm, spec);
        rows[dg] += src.rows[sg];
        if (na == 0u) {
            return;
        }
        const size_t sbase = static_cast<size_t>(sg) * na;
        const size_t dbase = static_cast<size_t>(dg) * na;
        for (size_t a = 0; a < na; ++a) {
            const size_t ss = sbase + a;
            const size_t ds = dbase + a;
            switch (spec.aggs[a].gpu_agg.kind) {
            case TENZZA_MA_AGG_COUNT_NONNULL:
            case TENZZA_MA_AGG_SUM_COND_COUNT:
                agg_lo[ds] += src.agg_lo[ss];
                break;
            case TENZZA_MA_AGG_SUM_I64:
            case TENZZA_MA_AGG_AVG_I64:
                if (src.agg_cnt[ss] > 0) {
                    if (agg_cnt[ds] == 0) {
                        agg_lo[ds] = src.agg_lo[ss];
                        agg_hi[ds] = src.agg_hi[ss];
                    } else {
                        AddI128PairHost(agg_lo[ds], agg_hi[ds], src.agg_lo[ss], src.agg_hi[ss]);
                    }
                    agg_cnt[ds] += src.agg_cnt[ss];
                }
                break;
            case TENZZA_MA_AGG_MIN_I64:
                if (src.agg_cnt[ss] > 0) {
                    if (agg_cnt[ds] == 0 ||
                        static_cast<int64_t>(src.agg_lo[ss]) < static_cast<int64_t>(agg_lo[ds])) {
                        agg_lo[ds] = src.agg_lo[ss];
                    }
                    agg_cnt[ds] += src.agg_cnt[ss];
                }
                break;
            case TENZZA_MA_AGG_MAX_I64:
                if (src.agg_cnt[ss] > 0) {
                    if (agg_cnt[ds] == 0 ||
                        static_cast<int64_t>(src.agg_lo[ss]) > static_cast<int64_t>(agg_lo[ds])) {
                        agg_lo[ds] = src.agg_lo[ss];
                    }
                    agg_cnt[ds] += src.agg_cnt[ss];
                }
                break;
            case TENZZA_MA_AGG_COUNT_DISTINCT_I64: {
                const size_t dslot = static_cast<size_t>(agg_dist_idx[a]);
                std::vector<int64_t> &dv = distinct_vals[static_cast<size_t>(dg) * num_dist + dslot];
                const std::vector<int64_t> &sv =
                    src.distinct_vals[static_cast<size_t>(sg) * num_dist + dslot];
                dv.insert(dv.end(), sv.begin(), sv.end());
                if (dv.size() >= 4096u) {
                    CompactDistinctVec(dv);
                }
                break;
            }
            default:
                break;
            }
        }
    }

    void FinalizeDistincts(const FragmentSubtreeMultiAggSpec &spec, const int *agg_dist_idx) {
        if (num_dist == 0u) {
            return;
        }
        const size_t G = rows.size();
        for (size_t g = 0; g < G; ++g) {
            const size_t abase = g * na;
            const size_t dbase = g * num_dist;
            for (size_t a = 0; a < na; ++a) {
                if (spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64) {
                    std::vector<int64_t> &dv = distinct_vals[dbase + static_cast<size_t>(agg_dist_idx[a])];
                    CompactDistinctVec(dv);
                    const uint64_t dc = static_cast<uint64_t>(dv.size());
                    agg_lo[abase + a] = dc;
                    agg_cnt[abase + a] = static_cast<int64_t>(dc);
                    std::vector<int64_t>().swap(dv);
                }
            }
        }
        std::vector<std::vector<int64_t>>().swap(distinct_vals);
    }
};

struct SpillPartition {
    std::vector<uint64_t> hashes;
    std::vector<int64_t> k0s;
    std::vector<int64_t> k1s;
    std::vector<uint8_t> null_masks;
    std::vector<uint8_t> agg_valid_masks;
    std::vector<int64_t> agg_raw_vals;

    void ClearAndFree() {
        std::vector<uint64_t>().swap(hashes);
        std::vector<int64_t>().swap(k0s);
        std::vector<int64_t>().swap(k1s);
        std::vector<uint8_t>().swap(null_masks);
        std::vector<uint8_t>().swap(agg_valid_masks);
        std::vector<int64_t>().swap(agg_raw_vals);
    }
};

void EmitFlatTableIntoCollection(ClientContext &ctx, const FragmentSubtreeMultiAggSpec &spec,
                                 const FlatCpuGroupTable &tbl,
                                 ColumnDataCollection &out_collection) {
    const size_t G = tbl.num_groups();
    if (G == 0u) {
        return;
    }
    const size_t nk = spec.keys.size();
    const size_t na = spec.aggs.size();

    DataChunk out_chunk;
    out_chunk.Initialize(ctx, out_collection.Types());
    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);

    std::vector<int64_t> b_keys(nk * static_cast<size_t>(STANDARD_VECTOR_SIZE));
    std::vector<uint8_t> b_knulls(nk * static_cast<size_t>(STANDARD_VECTOR_SIZE));
    std::vector<uint64_t> b_lo(na * static_cast<size_t>(STANDARD_VECTOR_SIZE));
    std::vector<int64_t> b_hi(na * static_cast<size_t>(STANDARD_VECTOR_SIZE));
    std::vector<int64_t> b_cnt(na * static_cast<size_t>(STANDARD_VECTOR_SIZE));

    for (size_t pos = 0; pos < G;) {
        const size_t batch = std::min<size_t>(static_cast<size_t>(STANDARD_VECTOR_SIZE), G - pos);
        for (size_t r = 0; r < batch; ++r) {
            const size_t g = pos + r;
            if (nk >= 1u) {
                b_keys[r] = tbl.key0[g];
                b_knulls[r] = (tbl.key_null_mask[g] & 1u) ? 1u : 0u;
            }
            if (nk == 2u) {
                b_keys[batch + r] = tbl.key1[g];
                b_knulls[batch + r] = (tbl.key_null_mask[g] & 2u) ? 1u : 0u;
            }
            const size_t abase = g * na;
            for (size_t a = 0; a < na; ++a) {
                const size_t dst = a * batch + r;
                b_hi[dst] = 0LL;
                switch (spec.aggs[a].gpu_agg.kind) {
                case TENZZA_MA_AGG_COUNT_STAR:
                    b_lo[dst] = tbl.rows[g];
                    b_cnt[dst] = static_cast<int64_t>(tbl.rows[g]);
                    break;
                case TENZZA_MA_AGG_COUNT_NONNULL:
                    b_lo[dst] = tbl.agg_lo[abase + a];
                    b_cnt[dst] = static_cast<int64_t>(tbl.agg_lo[abase + a]);
                    break;
                case TENZZA_MA_AGG_SUM_I64:
                case TENZZA_MA_AGG_AVG_I64:
                    b_lo[dst] = (tbl.agg_cnt[abase + a] > 0) ? tbl.agg_lo[abase + a] : 0ULL;
                    b_hi[dst] = (tbl.agg_cnt[abase + a] > 0 && tbl.needs_hi)
                                    ? tbl.agg_hi[abase + a]
                                    : 0LL;
                    b_cnt[dst] = tbl.agg_cnt[abase + a];
                    break;
                case TENZZA_MA_AGG_MIN_I64:
                case TENZZA_MA_AGG_MAX_I64:
                    b_lo[dst] = (tbl.agg_cnt[abase + a] > 0) ? tbl.agg_lo[abase + a] : 0ULL;
                    b_cnt[dst] = tbl.agg_cnt[abase + a];
                    break;
                case TENZZA_MA_AGG_SUM_COND_COUNT:
                    b_lo[dst] = tbl.agg_lo[abase + a];
                    b_cnt[dst] = static_cast<int64_t>(tbl.rows[g]);
                    break;
                case TENZZA_MA_AGG_COUNT_DISTINCT_I64:
                    b_lo[dst] = tbl.agg_lo[abase + a];
                    b_cnt[dst] = tbl.agg_cnt[abase + a];
                    break;
                default:
                    b_lo[dst] = 0ULL;
                    b_cnt[dst] = 0LL;
                    break;
                }
            }
        }

        out_chunk.Reset();
        out_chunk.SetCardinality(static_cast<idx_t>(batch));
        for (size_t k = 0; k < nk; ++k) {
            const auto &ks = spec.keys[k];
            const int64_t *kvals = b_keys.data() + k * batch;
            const uint8_t *knulls = b_knulls.data() + k * batch;
            if (ks.wrapper_kind == SubtreeMultiAggKeyWrapperKind::CASE_MAP) {
                WriteCaseMapKeyColumn(out_chunk, static_cast<idx_t>(k), ks, kvals, knulls, 0u,
                                      static_cast<idx_t>(batch));
            } else {
                const WriteIntegralScalarOp op = {
                    out_chunk.data[k], kvals, knulls,
                    ks.wrapper_kind == SubtreeMultiAggKeyWrapperKind::COMPRESS_INTEGRAL,
                    ks.compress_min_val, 0u, static_cast<idx_t>(batch)};
                DispatchFixedOutputType(ks.output_type.id(), op,
                                        "FragmentSubtreeMultiAgg CPU key");
            }
        }
        for (size_t a = 0; a < na; ++a) {
            const uint64_t *lo = b_lo.data() + a * batch;
            const int64_t *hi = b_hi.data() + a * batch;
            const int64_t *cnt = b_cnt.data() + a * batch;
            WriteAggColumn(out_chunk.data[nk + a], spec.aggs[a], lo, hi, cnt, 0u,
                           static_cast<idx_t>(batch));
        }
        out_collection.Append(append_state, out_chunk);
        pos += batch;
    }
}

} // namespace

namespace subtree_multi_agg_detail {


void ExecuteCpuFallbackIntoCollection(ClientContext &ctx, DuckTableEntry &dt,
                                      const FragmentSubtreeMultiAggSpec &spec,
                                      ColumnDataCollection &out_collection) {
    static const size_t kNumPartitions = 64u;
    static const size_t kLocalPreAggCap = 16384u;

    std::unordered_map<uint32_t, idx_t> oid_to_scan;
    vector<StorageIndex> scan_cols;
    vector<LogicalType> scan_types;
    for (size_t i = 0; i < spec.required_cols.size(); ++i) {
        const auto &c = spec.required_cols[i];
        oid_to_scan[c.storage_oid] = scan_cols.size();
        scan_cols.emplace_back(c.storage_oid);
        scan_types.push_back(c.logical_type);
    }
    const bool pure_count_star = scan_cols.empty();
    if (pure_count_star) {
        const auto &c0 = dt.GetColumn(LogicalIndex(0));
        scan_cols.emplace_back(c0.StorageOid());
        scan_types.push_back(c0.GetType());
    }

    const size_t nf = spec.filters.size();
    const size_t nk = spec.keys.size();
    const size_t na = spec.aggs.size();

    vector<idx_t> filt_cidx(nf);
    vector<idx_t> key_cidx(nk);
    vector<idx_t> agg_cidx(na, 0);
    int agg_dist_idx[TENZZA_RES_MULTI_AGG_MAX_AGGS];
    size_t agg_input_slot[TENZZA_RES_MULTI_AGG_MAX_AGGS];
    size_t num_dist = 0u;
    size_t num_agg_inputs = 0u;
    bool needs_hi = false;
    for (size_t f = 0; f < nf; ++f) {
        filt_cidx[f] = oid_to_scan[spec.filters[f].col_id];
    }
    for (size_t k = 0; k < nk; ++k) {
        key_cidx[k] = oid_to_scan[spec.keys[k].gpu_key.col_id];
    }
    for (size_t a = 0; a < na; ++a) {
        agg_dist_idx[a] = -1;
        agg_input_slot[a] = 0u;
        const int32_t kind = spec.aggs[a].gpu_agg.kind;
        if (kind != TENZZA_MA_AGG_COUNT_STAR) {
            agg_cidx[a] = oid_to_scan[spec.aggs[a].gpu_agg.col_id];
            agg_input_slot[a] = num_agg_inputs++;
        }
        if (kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64) {
            agg_dist_idx[a] = static_cast<int>(num_dist++);
        }
        if (kind == TENZZA_MA_AGG_SUM_I64 || kind == TENZZA_MA_AGG_AVG_I64) {
            needs_hi = true;
        }
    }

    std::shared_ptr<TzdbTableHandle> tz_cpu = FindTzdbForDuckTable(ctx, dt);
    if (tz_cpu) {
        tenzza::SetStorageBackend("tzdb");
        tenzza::SetStorageIoTransport(tenzza::IoTransportKindToName(tz_cpu->transport_kind()));
    }

    // Ultra-fast O(1) path for unfiltered ungrouped COUNT(*) over `.tzdb`.
    if (tz_cpu && pure_count_star && nf == 0u && nk == 0u) {
        bool all_cstar = true;
        for (size_t a = 0; a < na; ++a) {
            if (spec.aggs[a].gpu_agg.kind != TENZZA_MA_AGG_COUNT_STAR) {
                all_cstar = false;
                break;
            }
        }
        if (all_cstar) {
            SubtreeMaterializedResult res;
            res.used_gpu = false;
            res.is_topn_result = false;
            res.num_rows = 1u;
            res.col_stride = 1u;
            if (na > 0u) {
                res.agg_lo_buf.reset(new uint64_t[na]);
                res.agg_hi_buf.reset(new int64_t[na]);
                res.agg_cnt_buf.reset(new int64_t[na]);
                const uint64_t nrows = tz_cpu->total_rows();
                for (size_t a = 0; a < na; ++a) {
                    res.agg_lo_buf[a] = nrows;
                    res.agg_hi_buf[a] = 0LL;
                    res.agg_cnt_buf[a] = static_cast<int64_t>(nrows);
                }
            }
            MaterializeResultIntoCollection(ctx, spec, res, out_collection);
            return;
        }
    }

    const idx_t hw = storage_workers::SessionLimit(ctx);
    const uint64_t est_rows =
        tz_cpu ? tz_cpu->total_rows() : std::max<uint64_t>(1ULL, spec.expected_row_count);
    const uint64_t row_cap = std::max<uint64_t>(1ULL, est_rows / 16384ULL);
    size_t nw = static_cast<size_t>(
        std::max<idx_t>(1, std::min<idx_t>(16, std::min<idx_t>(hw, static_cast<idx_t>(row_cap)))));
    if (tz_cpu && tz_cpu->rg_count() > 0u && nw > tz_cpu->rg_count()) {
        nw = tz_cpu->rg_count();
    }
    if (nw == 0u) {
        nw = 1u;
    }

    struct WorkerState {
        FlatUngroupedAcc ungrouped;
        FlatCpuGroupTable local_ht;
        bool spilled;
        SpillPartition spills[kNumPartitions];

        WorkerState() : spilled(false) {}
    };

    std::vector<WorkerState> workers(nw);
    for (size_t w = 0; w < nw; ++w) {
        if (nk == 0u) {
            workers[w].ungrouped.Init(spec, num_dist);
        } else {
            workers[w].local_ht.Init(nk, na, num_dist, needs_hi, 256u);
        }
    }

    auto ingest_row = [&](WorkerState &ws, int64_t k0, int64_t k1, uint8_t null_mask,
                          uint8_t agg_valid_mask, const int64_t *agg_raw) {
        if (nk == 0u) {
            ws.ungrouped.UpdateRow(spec, agg_dist_idx, agg_valid_mask, agg_raw);
            return;
        }
        const uint64_t h = HashCpuGroupKey64(k0, k1, null_mask);
        if (!ws.spilled) {
            const uint32_t g = ws.local_ht.FindOrInsert(h, k0, k1, null_mask, spec);
            ws.local_ht.UpdateGroup(g, spec, agg_dist_idx, agg_valid_mask, agg_raw);
            if (ws.local_ht.num_groups() >= kLocalPreAggCap) {
                ws.spilled = true;
            }
            return;
        }
        const size_t p = static_cast<size_t>((h >> 58u) & (kNumPartitions - 1u));
        SpillPartition &sp = ws.spills[p];
        sp.hashes.push_back(h);
        sp.k0s.push_back(k0);
        if (nk == 2u) {
            sp.k1s.push_back(k1);
        }
        sp.null_masks.push_back(null_mask);
        if (num_agg_inputs > 0u) {
            sp.agg_valid_masks.push_back(agg_valid_mask);
            for (size_t a = 0; a < na; ++a) {
                if (spec.aggs[a].gpu_agg.kind != TENZZA_MA_AGG_COUNT_STAR) {
                    sp.agg_raw_vals.push_back(agg_raw[a]);
                }
            }
        }
    };

    std::atomic<bool> failed(false);
    std::mutex err_mu;
    std::exception_ptr first_err;
    auto record_error = [&]() {
        if (!failed.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lk(err_mu);
            first_err = std::current_exception();
        }
    };

    tenzza::TenzzaStorageStatsState *parent_stats = tenzza::CurrentStorageStatsState();

    if (tz_cpu) {
        std::atomic<uint32_t> next_rg(0u);
        const uint32_t total_rgs = tz_cpu->rg_count();

        auto tz_scan_worker = [&](size_t wid) {
            tenzza::ScopedStorageStatsContext worker_stats_guard(parent_stats);
            WorkerState &ws = workers[wid];
            try {
                const size_t nc = scan_cols.size();
                struct TzColScratch {
                    bool all_null;
                    bool all_valid;
                    std::vector<uint8_t> vals;
                    std::vector<uint64_t> valid_bits;
                    TzColScratch() : all_null(false), all_valid(true) {}
                };
                std::vector<TzColScratch> cbufs(nc);
                std::vector<uint8_t> comp_buf;
                std::vector<uint64_t> comp_offs;
                std::vector<uint8_t> zstd_inner;

                while (!failed.load(std::memory_order_relaxed)) {
                    if (ctx.interrupted) {
                        throw InterruptException();
                    }
                    const uint32_t rg = next_rg.fetch_add(1u, std::memory_order_relaxed);
                    if (rg >= total_rgs) {
                        break;
                    }
                    const uint32_t rg_rows = tz_cpu->row_count(rg);
                    if (rg_rows == 0u) {
                        continue;
                    }
                    for (size_t c = 0; c < nc; ++c) {
                        const uint32_t cidx = static_cast<uint32_t>(scan_cols[c].GetPrimaryIndex());
                        const TzdbColSchema &sc = tz_cpu->col_schema(cidx);
                        const TzdbChunkDesc &cd = tz_cpu->chunk(cidx, rg);
                        TzColScratch &cs = cbufs[c];
                        if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
                            cs.all_null = true;
                            cs.all_valid = false;
                            continue;
                        }
                        cs.all_null = false;
                        cs.all_valid = (cd.validity_mode == TZDB_VAL_ALL_VALID);
                        cs.vals.resize(static_cast<size_t>(rg_rows) * sc.type_width);
                        uint64_t *vptr = nullptr;
                        if (!cs.all_valid) {
                            cs.valid_bits.assign((rg_rows + 63u) / 64u, 0ULL);
                            vptr = cs.valid_bits.empty() ? nullptr : cs.valid_bits.data();
                        }
                        std::string err;
                        if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
                            if (!tz_cpu->DecodeFixedRgCpu(cidx, rg, cs.vals.data(), vptr, err,
                                                          /*prefer_direct=*/false,
                                                          /*allow_parallel_blocks=*/false)) {
                                throw InvalidInputException(
                                    "subtree cpu fallback tzdb ref decode failed: %s", err.c_str());
                            }
                        } else {
                            if (!tz_cpu->ReadColumnChunks(cidx, &rg, 1u, comp_buf, comp_offs, err,
                                                          /*prefer_direct=*/false)) {
                                throw IOException("subtree cpu fallback tzdb read failed: %s",
                                                  err.c_str());
                            }
                            const uint8_t *src =
                                (cd.compressed_bytes > 0u) ? (comp_buf.data() + comp_offs[0])
                                                           : nullptr;
                            if (!DecodeTzdbFixedChunkCpu(cd, sc, src, cs.vals.data(), vptr, err,
                                                         /*allow_parallel_blocks=*/false,
                                                         &zstd_inner)) {
                                throw InvalidInputException(
                                    "subtree cpu fallback tzdb decode failed: %s", err.c_str());
                            }
                        }
                    }

                    auto col_is_null = [&](size_t ci, uint32_t r) -> bool {
                        const TzColScratch &cs = cbufs[ci];
                        if (cs.all_valid) return false;
                        if (cs.all_null) return true;
                        return (((cs.valid_bits[r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL);
                    };

                    int64_t agg_raw[TENZZA_RES_MULTI_AGG_MAX_AGGS] = {};
                    for (uint32_t r = 0u; r < rg_rows; ++r) {
                        bool pass = true;
                        for (size_t f = 0; f < nf; ++f) {
                            const size_t ci = static_cast<size_t>(filt_cidx[f]);
                            const bool is_null = col_is_null(ci, r);
                            const int32_t op = spec.filters[f].pred_op;
                            if (op == TENZZA_MA_PRED_IS_NULL) {
                                if (!is_null) {
                                    pass = false;
                                    break;
                                }
                                continue;
                            }
                            if (op == TENZZA_MA_PRED_IS_NOT_NULL) {
                                if (is_null) {
                                    pass = false;
                                    break;
                                }
                                continue;
                            }
                            if (is_null) {
                                pass = false;
                                break;
                            }
                            const int64_t v =
                                ReadTzdbFixedRawI64(cbufs[ci].vals.data(), scan_types[ci].id(), r);
                            if (!EvalPredHost(v, op, spec.filters[f].val)) {
                                pass = false;
                                break;
                            }
                        }
                        if (!pass) {
                            continue;
                        }

                        int64_t k0 = 0LL;
                        int64_t k1 = 0LL;
                        uint8_t null_mask = 0u;
                        for (size_t k = 0; k < nk; ++k) {
                            const size_t ci = static_cast<size_t>(key_cidx[k]);
                            const bool is_null = col_is_null(ci, r);
                            int64_t kv = 0LL;
                            bool out_null = is_null;
                            if (!is_null) {
                                const int64_t raw = ReadTzdbFixedRawI64(
                                    cbufs[ci].vals.data(), scan_types[ci].id(), r);
                                kv = ApplyTransformHost(raw, spec.keys[k].gpu_key.transform,
                                                        spec.keys[k].gpu_key.cmp_val);
                            } else if (spec.keys[k].wrapper_kind ==
                                       SubtreeMultiAggKeyWrapperKind::CASE_MAP) {
                                kv = 0LL;
                                out_null = false;
                            }
                            if (k == 0u) {
                                k0 = kv;
                                if (out_null) null_mask |= 1u;
                            } else {
                                k1 = kv;
                                if (out_null) null_mask |= 2u;
                            }
                        }

                        uint8_t agg_valid_mask = 0u;
                        for (size_t a = 0; a < na; ++a) {
                            if (spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_COUNT_STAR) {
                                continue;
                            }
                            const size_t ci = static_cast<size_t>(agg_cidx[a]);
                            if (!col_is_null(ci, r)) {
                                agg_valid_mask |= static_cast<uint8_t>(1u << a);
                                agg_raw[a] = ReadTzdbFixedRawI64(cbufs[ci].vals.data(),
                                                                 scan_types[ci].id(), r);
                            } else {
                                agg_raw[a] = 0LL;
                            }
                        }
                        ingest_row(ws, k0, k1, null_mask, agg_valid_mask, agg_raw);
                    }
                }
            } catch (...) {
                record_error();
            }
        };

        if (nw <= 1u) {
            tz_scan_worker(0u);
        } else {
            vector<std::thread> threads;
            threads.reserve(nw - 1u);
            for (size_t w = 1u; w < nw; ++w) {
                threads.emplace_back(tz_scan_worker, w);
            }
            tz_scan_worker(0u);
            for (size_t w = 0; w < threads.size(); ++w) {
                threads[w].join();
            }
        }
    } else {
        ParallelTableScanState parallel;
        dt.GetStorage().InitializeParallelScan(ctx, parallel);
        auto &tx = DuckTransaction::Get(ctx, dt.catalog);

        auto duck_scan_worker = [&](size_t wid) {
            WorkerState &ws = workers[wid];
            try {
                TableScanState st;
                st.Initialize(scan_cols, &ctx, nullptr);
                DataChunk chunk;
                chunk.Initialize(ctx, scan_types);
                vector<UnifiedVectorFormat> fmts(scan_cols.size());
                int64_t agg_raw[TENZZA_RES_MULTI_AGG_MAX_AGGS] = {};

                while (!failed.load(std::memory_order_relaxed)) {
                    if (ctx.interrupted) {
                        throw InterruptException();
                    }
                    if (!dt.GetStorage().NextParallelScan(ctx, parallel, st)) {
                        break;
                    }
                    for (;;) {
                        chunk.Reset();
                        dt.GetStorage().Scan(tx, chunk, st);
                        const idx_t n = chunk.size();
                        if (n == 0u) {
                            break;
                        }
                        for (idx_t c = 0; c < scan_cols.size(); ++c) {
                            chunk.data[c].ToUnifiedFormat(n, fmts[c]);
                        }
                        for (idx_t row = 0; row < n; ++row) {
                            bool pass = true;
                            for (size_t f = 0; f < nf; ++f) {
                                const idx_t ci = filt_cidx[f];
                                const auto j = fmts[ci].sel->get_index(row);
                                const bool is_null = !fmts[ci].validity.RowIsValid(j);
                                const int32_t op = spec.filters[f].pred_op;
                                if (op == TENZZA_MA_PRED_IS_NULL) {
                                    if (!is_null) {
                                        pass = false;
                                        break;
                                    }
                                    continue;
                                }
                                if (op == TENZZA_MA_PRED_IS_NOT_NULL) {
                                    if (is_null) {
                                        pass = false;
                                        break;
                                    }
                                    continue;
                                }
                                if (is_null) {
                                    pass = false;
                                    break;
                                }
                                const int64_t v =
                                    ReadUnifiedFixedHost(fmts[ci], scan_types[ci].id(), j);
                                if (!EvalPredHost(v, op, spec.filters[f].val)) {
                                    pass = false;
                                    break;
                                }
                            }
                            if (!pass) {
                                continue;
                            }

                            int64_t k0 = 0LL;
                            int64_t k1 = 0LL;
                            uint8_t null_mask = 0u;
                            for (size_t k = 0; k < nk; ++k) {
                                const idx_t ci = key_cidx[k];
                                const auto j = fmts[ci].sel->get_index(row);
                                const bool is_null = !fmts[ci].validity.RowIsValid(j);
                                int64_t kv = 0LL;
                                bool out_null = is_null;
                                if (!is_null) {
                                    const int64_t raw =
                                        ReadUnifiedFixedHost(fmts[ci], scan_types[ci].id(), j);
                                    kv = ApplyTransformHost(raw, spec.keys[k].gpu_key.transform,
                                                            spec.keys[k].gpu_key.cmp_val);
                                } else if (spec.keys[k].wrapper_kind ==
                                           SubtreeMultiAggKeyWrapperKind::CASE_MAP) {
                                    kv = 0LL;
                                    out_null = false;
                                }
                                if (k == 0u) {
                                    k0 = kv;
                                    if (out_null) null_mask |= 1u;
                                } else {
                                    k1 = kv;
                                    if (out_null) null_mask |= 2u;
                                }
                            }

                            uint8_t agg_valid_mask = 0u;
                            for (size_t a = 0; a < na; ++a) {
                                if (spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_COUNT_STAR) {
                                    continue;
                                }
                                const idx_t ci = agg_cidx[a];
                                const auto j = fmts[ci].sel->get_index(row);
                                if (fmts[ci].validity.RowIsValid(j)) {
                                    agg_valid_mask |= static_cast<uint8_t>(1u << a);
                                    agg_raw[a] =
                                        ReadUnifiedFixedHost(fmts[ci], scan_types[ci].id(), j);
                                } else {
                                    agg_raw[a] = 0LL;
                                }
                            }
                            ingest_row(ws, k0, k1, null_mask, agg_valid_mask, agg_raw);
                        }
                    }
                }
            } catch (...) {
                record_error();
            }
        };

        if (nw <= 1u) {
            duck_scan_worker(0u);
        } else {
            vector<std::thread> threads;
            threads.reserve(nw - 1u);
            for (size_t w = 1u; w < nw; ++w) {
                threads.emplace_back(duck_scan_worker, w);
            }
            duck_scan_worker(0u);
            for (size_t w = 0; w < threads.size(); ++w) {
                threads[w].join();
            }
        }
    }

    if (failed.load(std::memory_order_acquire) && first_err) {
        std::rethrow_exception(first_err);
    }

    // Ungrouped merge & emit (1 output row).
    if (nk == 0u) {
        FlatUngroupedAcc &merged = workers[0].ungrouped;
        for (size_t w = 1u; w < nw; ++w) {
            merged.MergeFrom(workers[w].ungrouped, spec, agg_dist_idx);
        }
        SubtreeMaterializedResult res;
        res.used_gpu = false;
        res.is_topn_result = false;
        res.num_rows = 1u;
        res.col_stride = 1u;
        if (na > 0u) {
            res.agg_lo_buf.reset(new uint64_t[na]);
            res.agg_hi_buf.reset(new int64_t[na]);
            res.agg_cnt_buf.reset(new int64_t[na]);
            for (size_t a = 0; a < na; ++a) {
                res.agg_hi_buf[a] = 0LL;
                switch (spec.aggs[a].gpu_agg.kind) {
                case TENZZA_MA_AGG_COUNT_STAR:
                    res.agg_lo_buf[a] = merged.rows;
                    res.agg_cnt_buf[a] = static_cast<int64_t>(merged.rows);
                    break;
                case TENZZA_MA_AGG_COUNT_NONNULL:
                    res.agg_lo_buf[a] = merged.lo[a];
                    res.agg_cnt_buf[a] = static_cast<int64_t>(merged.lo[a]);
                    break;
                case TENZZA_MA_AGG_SUM_I64:
                case TENZZA_MA_AGG_AVG_I64:
                    res.agg_lo_buf[a] = (merged.cnt[a] > 0) ? merged.lo[a] : 0ULL;
                    res.agg_hi_buf[a] = (merged.cnt[a] > 0) ? merged.hi[a] : 0LL;
                    res.agg_cnt_buf[a] = merged.cnt[a];
                    break;
                case TENZZA_MA_AGG_MIN_I64:
                case TENZZA_MA_AGG_MAX_I64:
                    res.agg_lo_buf[a] = (merged.cnt[a] > 0) ? merged.lo[a] : 0ULL;
                    res.agg_cnt_buf[a] = merged.cnt[a];
                    break;
                case TENZZA_MA_AGG_SUM_COND_COUNT:
                    res.agg_lo_buf[a] = merged.lo[a];
                    res.agg_cnt_buf[a] = static_cast<int64_t>(merged.rows);
                    break;
                case TENZZA_MA_AGG_COUNT_DISTINCT_I64: {
                    std::vector<int64_t> &dv =
                        merged.distinct_vals[static_cast<size_t>(agg_dist_idx[a])];
                    CompactDistinctVec(dv);
                    const uint64_t dc = static_cast<uint64_t>(dv.size());
                    res.agg_lo_buf[a] = dc;
                    res.agg_cnt_buf[a] = static_cast<int64_t>(dc);
                    break;
                }
                default:
                    res.agg_lo_buf[a] = 0ULL;
                    res.agg_cnt_buf[a] = 0LL;
                    break;
                }
            }
        }
        MaterializeResultIntoCollection(ctx, spec, res, out_collection);
        return;
    }

    // Fast path for single-worker non-spilled small tables.
    if (nw == 1u && !workers[0].spilled) {
        FlatCpuGroupTable &ht = workers[0].local_ht;
        ht.FinalizeDistincts(spec, agg_dist_idx);
        if (spec.is_topn_count) {
            SubtreeMaterializedResult res;
            res.used_gpu = false;
            res.is_topn_result = true;
            const size_t G = ht.num_groups();
            std::vector<TenzzaFixedCountRow> all_rows(G);
            for (size_t g = 0; g < G; ++g) {
                all_rows[g].key = ht.key0[g];
                all_rows[g].count = ht.rows[g];
                all_rows[g].is_null = (ht.key_null_mask[g] & 1u) ? 1 : 0;
                all_rows[g]._pad = 0;
            }
            SliceTopNCountRows(all_rows, spec.topn_offset, spec.topn_limit, res.topn_rows);
            res.num_rows = res.topn_rows.size();
            MaterializeResultIntoCollection(ctx, spec, res, out_collection);
            return;
        }
        EmitFlatTableIntoCollection(ctx, spec, ht, out_collection);
        return;
    }

    // Index each worker's local_ht groups by radix partition for O(1) partition lookup.
    std::vector<std::vector<std::vector<uint32_t>>> local_part_idx(
        nw, std::vector<std::vector<uint32_t>>(kNumPartitions));
    for (size_t w = 0; w < nw; ++w) {
        const FlatCpuGroupTable &ht = workers[w].local_ht;
        const size_t G = ht.num_groups();
        for (size_t g = 0; g < G; ++g) {
            const size_t p = static_cast<size_t>((ht.group_hashes[g] >> 58u) & (kNumPartitions - 1u));
            local_part_idx[w][p].push_back(static_cast<uint32_t>(g));
        }
    }

    vector<unique_ptr<ColumnDataCollection>> part_cols(spec.is_topn_count ? 0u : kNumPartitions);
    std::vector<std::vector<TenzzaFixedCountRow>> part_topns(spec.is_topn_count ? kNumPartitions : 0u);
    const uint32_t topn_window = spec.topn_offset + spec.topn_limit;

    std::atomic<size_t> next_part(0u);
    failed.store(false, std::memory_order_relaxed);
    first_err = std::exception_ptr();

    auto merge_worker = [&]() {
        try {
            int64_t raw_buf[TENZZA_RES_MULTI_AGG_MAX_AGGS] = {};
            while (!failed.load(std::memory_order_relaxed)) {
                if (ctx.interrupted) {
                    throw InterruptException();
                }
                const size_t p = next_part.fetch_add(1u, std::memory_order_relaxed);
                if (p >= kNumPartitions) {
                    break;
                }
                size_t est_p = 0u;
                bool has_work = false;
                for (size_t w = 0; w < nw; ++w) {
                    const size_t lc = local_part_idx[w][p].size();
                    const size_t sc = workers[w].spills[p].hashes.size();
                    est_p += lc + (sc > 0u ? (sc / 4u + 1u) : 0u);
                    if (lc > 0u || sc > 0u) {
                        has_work = true;
                    }
                }
                if (!has_work) {
                    continue;
                }

                FlatCpuGroupTable part_ht;
                const size_t init_cap = std::min<size_t>(
                    1u << 21u, std::max<size_t>(256u, est_p * 2u));
                part_ht.Init(nk, na, num_dist, needs_hi, init_cap);

                for (size_t w = 0; w < nw; ++w) {
                    const std::vector<uint32_t> &lidx = local_part_idx[w][p];
                    for (size_t i = 0; i < lidx.size(); ++i) {
                        part_ht.MergePartialGroup(workers[w].local_ht, lidx[i], spec, agg_dist_idx);
                    }
                    SpillPartition &sp = workers[w].spills[p];
                    const size_t nsp = sp.hashes.size();
                    for (size_t i = 0; i < nsp; ++i) {
                        const int64_t k0 = sp.k0s[i];
                        const int64_t k1 = (nk == 2u) ? sp.k1s[i] : 0LL;
                        const uint8_t nm = sp.null_masks[i];
                        const uint32_t g = part_ht.FindOrInsert(sp.hashes[i], k0, k1, nm, spec);
                        uint8_t avm = 0u;
                        if (num_agg_inputs > 0u) {
                            avm = sp.agg_valid_masks[i];
                            const int64_t *rsrc =
                                sp.agg_raw_vals.data() + i * num_agg_inputs;
                            for (size_t a = 0; a < na; ++a) {
                                if (spec.aggs[a].gpu_agg.kind != TENZZA_MA_AGG_COUNT_STAR) {
                                    raw_buf[a] = rsrc[agg_input_slot[a]];
                                }
                            }
                        }
                        part_ht.UpdateGroup(g, spec, agg_dist_idx, avm, raw_buf);
                    }
                    sp.ClearAndFree();
                }

                part_ht.FinalizeDistincts(spec, agg_dist_idx);
                if (spec.is_topn_count) {
                    const size_t G = part_ht.num_groups();
                    std::vector<TenzzaFixedCountRow> rows(G);
                    for (size_t g = 0; g < G; ++g) {
                        rows[g].key = part_ht.key0[g];
                        rows[g].count = part_ht.rows[g];
                        rows[g].is_null = (part_ht.key_null_mask[g] & 1u) ? 1 : 0;
                        rows[g]._pad = 0;
                    }
                    SliceTopNCountRows(rows, 0u, topn_window, part_topns[p]);
                } else if (part_ht.num_groups() > 0u) {
                    auto col = make_uniq<ColumnDataCollection>(ctx, out_collection.Types());
                    EmitFlatTableIntoCollection(ctx, spec, part_ht, *col);
                    part_cols[p] = std::move(col);
                }
            }
        } catch (...) {
            record_error();
        }
    };

    if (nw <= 1u) {
        merge_worker();
    } else {
        vector<std::thread> mthreads;
        mthreads.reserve(nw - 1u);
        for (size_t w = 1u; w < nw; ++w) {
            mthreads.emplace_back(merge_worker);
        }
        merge_worker();
        for (size_t w = 0; w < mthreads.size(); ++w) {
            mthreads[w].join();
        }
    }

    if (failed.load(std::memory_order_acquire) && first_err) {
        std::rethrow_exception(first_err);
    }

    if (spec.is_topn_count) {
        std::vector<TenzzaFixedCountRow> all_topn;
        for (size_t p = 0; p < kNumPartitions; ++p) {
            all_topn.insert(all_topn.end(), part_topns[p].begin(), part_topns[p].end());
        }
        SubtreeMaterializedResult res;
        res.used_gpu = false;
        res.is_topn_result = true;
        SliceTopNCountRows(all_topn, spec.topn_offset, spec.topn_limit, res.topn_rows);
        res.num_rows = res.topn_rows.size();
        MaterializeResultIntoCollection(ctx, spec, res, out_collection);
    } else {
        for (size_t p = 0; p < kNumPartitions; ++p) {
            if (part_cols[p] && part_cols[p]->Count() > 0u) {
                out_collection.Combine(*part_cols[p]);
            }
        }
    }
}

} // namespace subtree_multi_agg_detail
} // namespace tenzza
} // namespace duckdb
