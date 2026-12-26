// SPDX-License-Identifier: Apache-2.0
// Resident GPU leaf multi-aggregate & Top-N subtree executor (GPU path,
// result emission, and public ExecuteFragmentSubtreeMultiAgg entrypoint).
// Schema-agnostic, strict -std=c++11, pure native dependency.
#include "executor/subtree_multi_agg_internal.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "tenzza_execution_mode.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

using namespace subtree_multi_agg_detail;

// ============================================================================
// 1. Host Result Helpers & CASE_MAP NULL Group Merging
// ============================================================================

bool FixedCountRowCmp(const TenzzaFixedCountRow &a, const TenzzaFixedCountRow &b) {
    if (a.count != b.count) {
        return a.count > b.count;
    }
    if (a.is_null != b.is_null) {
        return !a.is_null;
    }
    return a.key < b.key;
}

// Merge GPU output rows where a CASE_MAP key column had SQL NULLs (key_null==1 -> key==0).
// Returns false if merging is impossible (CASE_MAP saw NULLs AND COUNT(DISTINCT) is present).
bool FixupCaseMapNullGroups(const FragmentSubtreeMultiAggSpec &spec,
                            SubtreeMaterializedResult &res) {
    const size_t nk = spec.keys.size();
    const size_t na = spec.aggs.size();
    if (nk == 0 || res.num_rows == 0) {
        return true;
    }
    bool has_case_key = false;
    for (size_t k = 0; k < nk; ++k) {
        if (spec.keys[k].wrapper_kind == SubtreeMultiAggKeyWrapperKind::CASE_MAP) {
            has_case_key = true;
            break;
        }
    }
    if (!has_case_key) {
        return true;
    }

    const size_t stride = res.col_stride;
    bool any_case_null = false;
    for (size_t k = 0; k < nk; ++k) {
        if (spec.keys[k].wrapper_kind != SubtreeMultiAggKeyWrapperKind::CASE_MAP) {
            continue;
        }
        const uint8_t *nulls = res.key_nulls_buf.get() + k * stride;
        for (size_t g = 0; g < res.num_rows; ++g) {
            if (nulls[g] != 0u) {
                any_case_null = true;
                break;
            }
        }
        if (any_case_null) {
            break;
        }
    }
    if (!any_case_null) {
        return true;
    }

    for (size_t a = 0; a < na; ++a) {
        if (spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64) {
            return false;
        }
    }

    struct MergedAcc {
        uint64_t lo[TENZZA_RES_MULTI_AGG_MAX_AGGS];
        int64_t hi[TENZZA_RES_MULTI_AGG_MAX_AGGS];
        int64_t cnt[TENZZA_RES_MULTI_AGG_MAX_AGGS];
    };
    std::unordered_map<CpuGroupKey, MergedAcc, CpuGroupKeyHash> merged;
    merged.reserve(res.num_rows);

    for (size_t g = 0; g < res.num_rows; ++g) {
        CpuGroupKey gk;
        for (size_t k = 0; k < nk; ++k) {
            int64_t kv = res.keys_buf[k * stride + g];
            uint8_t kn = res.key_nulls_buf[k * stride + g];
            if (spec.keys[k].wrapper_kind == SubtreeMultiAggKeyWrapperKind::CASE_MAP && kn != 0u) {
                kv = 0LL;
                kn = 0u;
            }
            if (k == 0) {
                gk.k0 = kv;
                if (kn) {
                    gk.null_mask |= 1u;
                }
            } else {
                gk.k1 = kv;
                if (kn) {
                    gk.null_mask |= 2u;
                }
            }
        }
        auto it = merged.find(gk);
        if (it == merged.end()) {
            MergedAcc acc;
            std::memset(&acc, 0, sizeof(acc));
            for (size_t a = 0; a < na; ++a) {
                acc.lo[a] = res.agg_lo_buf[a * stride + g];
                acc.hi[a] = res.agg_hi_buf ? res.agg_hi_buf[a * stride + g] : 0LL;
                acc.cnt[a] = res.agg_cnt_buf[a * stride + g];
            }
            merged.emplace(gk, acc);
        } else {
            auto &acc = it->second;
            for (size_t a = 0; a < na; ++a) {
                const uint64_t lo = res.agg_lo_buf[a * stride + g];
                const int64_t hi = res.agg_hi_buf ? res.agg_hi_buf[a * stride + g] : 0LL;
                const int64_t cnt = res.agg_cnt_buf[a * stride + g];
                switch (spec.aggs[a].gpu_agg.kind) {
                case TENZZA_MA_AGG_COUNT_STAR:
                case TENZZA_MA_AGG_COUNT_NONNULL:
                case TENZZA_MA_AGG_SUM_COND_COUNT:
                    acc.lo[a] += lo;
                    acc.cnt[a] += cnt;
                    break;
                case TENZZA_MA_AGG_SUM_I64:
                case TENZZA_MA_AGG_AVG_I64:
                    if (cnt > 0) {
                        if (acc.cnt[a] == 0) {
                            acc.lo[a] = lo;
                            acc.hi[a] = hi;
                        } else {
                            AddI128PairHost(acc.lo[a], acc.hi[a], lo, hi);
                        }
                        acc.cnt[a] += cnt;
                    }
                    break;
                case TENZZA_MA_AGG_MIN_I64:
                    if (cnt > 0) {
                        if (acc.cnt[a] == 0 ||
                            static_cast<int64_t>(lo) < static_cast<int64_t>(acc.lo[a])) {
                            acc.lo[a] = lo;
                        }
                        acc.cnt[a] += cnt;
                    }
                    break;
                case TENZZA_MA_AGG_MAX_I64:
                    if (cnt > 0) {
                        if (acc.cnt[a] == 0 ||
                            static_cast<int64_t>(lo) > static_cast<int64_t>(acc.lo[a])) {
                            acc.lo[a] = lo;
                        }
                        acc.cnt[a] += cnt;
                    }
                    break;
                default:
                    break;
                }
            }
        }
    }

    const size_t new_g = merged.size();
    res.col_stride = new_g;
    res.num_rows = new_g;
    res.keys_buf.reset(new int64_t[nk * new_g]);
    res.key_nulls_buf.reset(new uint8_t[nk * new_g]);
    if (na > 0) {
        res.agg_lo_buf.reset(new uint64_t[na * new_g]);
        res.agg_hi_buf.reset(new int64_t[na * new_g]);
        res.agg_cnt_buf.reset(new int64_t[na * new_g]);
    }
    size_t idx = 0;
    for (const auto &kv : merged) {
        res.keys_buf[idx] = kv.first.k0;
        res.key_nulls_buf[idx] = (kv.first.null_mask & 1u) ? 1u : 0u;
        if (nk == 2) {
            res.keys_buf[new_g + idx] = kv.first.k1;
            res.key_nulls_buf[new_g + idx] = (kv.first.null_mask & 2u) ? 1u : 0u;
        }
        for (size_t a = 0; a < na; ++a) {
            res.agg_lo_buf[a * new_g + idx] = kv.second.lo[a];
            res.agg_hi_buf[a * new_g + idx] = kv.second.hi[a];
            res.agg_cnt_buf[a * new_g + idx] = kv.second.cnt[a];
        }
        ++idx;
    }
    return true;
}

// ============================================================================
// 3. GPU Execution Orchestration (Dynamic max_out Ladder)
// ============================================================================

std::vector<int> BuildMaxOutLadder(const FragmentSubtreeMultiAggSpec &spec, uint64_t total_rows) {
    const size_t nk = spec.keys.size();
    if (nk == 0) {
        return std::vector<int>(1, 1);
    }

    uint64_t domain_prod = 1ULL;
    bool all_small = true;
    bool any_64bit = false;
    for (size_t k = 0; k < nk; ++k) {
        const uint64_t ub = SubtreeKeyTransformUpperBound(spec.keys[k]);
        if (ub == 0ULL) {
            all_small = false;
        } else if (domain_prod <= 65536ULL) {
            domain_prod *= ub;
        }
        if (spec.keys[k].gpu_key.transform == TENZZA_MA_KEY_IDENTITY) {
            const auto tid = spec.keys[k].col_type.id();
            if (tid == LogicalTypeId::BIGINT || tid == LogicalTypeId::TIMESTAMP ||
                tid == LogicalTypeId::TIMESTAMP_TZ) {
                any_64bit = true;
            }
        }
    }

    const uint64_t max_possible = std::min<uint64_t>(total_rows + 1ULL, 36000000ULL);
    if (all_small && domain_prod <= 65536ULL) {
        const int cap = static_cast<int>(
            std::min<uint64_t>(max_possible, std::max<uint64_t>(domain_prod, 64ULL)));
        return std::vector<int>(1, cap);
    }

    const size_t na = spec.aggs.size();
    bool needs_hi = false;
    for (size_t a = 0; a < na; ++a) {
        if (spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_SUM_I64 ||
            spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_AVG_I64) {
            needs_hi = true;
            break;
        }
    }
    const size_t bytes_per_group = nk * 9u + na * (needs_hi ? 24u : 16u);
    const uint64_t host_cap = (bytes_per_group > 0)
                                  ? std::min<uint64_t>(36000000ULL, (2400ULL << 20) / bytes_per_group)
                                  : 36000000ULL;
    const uint64_t upper_cap =
        std::min<uint64_t>(max_possible, std::max<uint64_t>(host_cap, 24000000ULL));

    std::vector<int> ladder;
    auto push_cap = [&](uint64_t c) {
        const int ci = static_cast<int>(std::min<uint64_t>(c, upper_cap));
        if (ci > 0 && (ladder.empty() || ci > ladder.back())) {
            ladder.push_back(ci);
        }
    };

    if (any_64bit) {
        if (total_rows >= 20000000ULL) {
            push_cap(20000000ULL);
            push_cap(upper_cap);
        } else {
            push_cap(4194304ULL);
            push_cap(upper_cap);
        }
    } else {
        push_cap(1048576ULL);
        push_cap(8388608ULL);
        push_cap(upper_cap);
    }
    if (ladder.empty()) {
        ladder.push_back(static_cast<int>(std::max<uint64_t>(1ULL, upper_cap)));
    }
    return ladder;
}

bool ExecuteGpuSubtree(ClientContext &ctx, DuckTableEntry &dt,
                       const FragmentSubtreeMultiAggSpec &spec, SubtreeMaterializedResult &res) {
    if (SubtreeMultiAggForceCpuFallback()) {
        return false;
    }
    const TenzzaColumnStoreAPI *store = ResolveSubtreeGpuStore();
    if (!store) {
        return false;
    }
    const uint64_t total_rows = TenzzaGetTableTotalRows(ctx, dt);
    if (total_rows == 0ULL || total_rows != spec.expected_row_count) {
        return false;
    }

    if (!EnsureSubtreeColumnsLoaded(ctx, dt, spec.required_cols, store)) {
        return false;
    }
    const uint64_t table_hash = ComputeSubtreeGpuTableHash(dt);

    // Pattern B fast path: tenzza_agg_res_fixed_count_topn
    if (spec.is_topn_count && HasAggResFixedCountTopNApi()) {
        const unsigned window = spec.topn_offset + spec.topn_limit;
        std::vector<TenzzaFixedCountRow> buf(window);
        unsigned written = 0;
        const int rc = DispatchAggResFixedCountTopN(
            table_hash, total_rows, spec.topn_key_storage_oid,
            spec.topn_has_filter_ne ? 1 : 0, spec.topn_filter_ne_val,
            window, buf.data(), &written);
        if (rc == 0) {
            res.used_gpu = true;
            res.is_topn_result = true;
            res.topn_rows.clear();
            if (spec.topn_offset < written) {
                const unsigned end = std::min<unsigned>(written, window);
                res.topn_rows.assign(buf.begin() + spec.topn_offset, buf.begin() + end);
            }
            res.num_rows = res.topn_rows.size();
            return true;
        }
    }

    // Ungrouped unfiltered single COUNT(DISTINCT fixed_col) fast path: tenzza_agg_res_distinct_i64
    if (!spec.is_topn_count && spec.filters.empty() && spec.keys.empty() &&
        spec.aggs.size() == 1 && spec.aggs[0].gpu_agg.kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64 &&
        HasAggResDistinctI64Api()) {
        uint64_t distinct_cnt = 0;
        if (DispatchAggResDistinctI64(table_hash, total_rows,
                                            spec.aggs[0].gpu_agg.col_id, &distinct_cnt) == 0) {
            res.used_gpu = true;
            res.is_topn_result = false;
            res.num_rows = 1;
            res.col_stride = 1;
            res.agg_lo_buf.reset(new uint64_t[1]);
            res.agg_cnt_buf.reset(new int64_t[1]);
            res.agg_lo_buf[0] = distinct_cnt;
            res.agg_cnt_buf[0] = static_cast<int64_t>(distinct_cnt);
            return true;
        }
    }

    // Pattern A (and fallback for Pattern B): tenzza_agg_res_fixed_multi
    std::vector<TenzzaResAggKey> gpu_keys;
    gpu_keys.reserve(spec.keys.size());
    for (size_t k = 0; k < spec.keys.size(); ++k) {
        gpu_keys.push_back(spec.keys[k].gpu_key);
    }
    std::vector<TenzzaResAggSpec> gpu_aggs;
    gpu_aggs.reserve(spec.aggs.size());
    bool needs_hi = false;
    for (size_t a = 0; a < spec.aggs.size(); ++a) {
        gpu_aggs.push_back(spec.aggs[a].gpu_agg);
        if (spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_SUM_I64 ||
            spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_AVG_I64) {
            needs_hi = true;
        }
    }

    const size_t nk = gpu_keys.size();
    const size_t na = gpu_aggs.size();
    const std::vector<int> ladder = BuildMaxOutLadder(spec, total_rows);

    for (size_t li = 0; li < ladder.size(); ++li) {
        const int max_out = ladder[li];
        const size_t stride = static_cast<size_t>(max_out);

        std::unique_ptr<int64_t[]> out_keys;
        std::unique_ptr<uint8_t[]> out_key_nulls;
        std::unique_ptr<uint64_t[]> out_agg_lo;
        std::unique_ptr<int64_t[]> out_agg_hi;
        std::unique_ptr<int64_t[]> out_agg_cnt;

        if (nk > 0) {
            out_keys.reset(new int64_t[nk * stride]);
            out_key_nulls.reset(new uint8_t[nk * stride]);
        }
        if (na > 0) {
            out_agg_lo.reset(new uint64_t[na * stride]);
            if (needs_hi) {
                out_agg_hi.reset(new int64_t[na * stride]);
            }
            out_agg_cnt.reset(new int64_t[na * stride]);
        }

        int out_num_groups = 0;
        const int rc = DispatchAggResFixedMulti(
            table_hash, total_rows,
            spec.filters.empty() ? nullptr : spec.filters.data(),
            static_cast<int>(spec.filters.size()),
            gpu_keys.empty() ? nullptr : gpu_keys.data(),
            static_cast<int>(nk),
            gpu_aggs.empty() ? nullptr : gpu_aggs.data(),
            static_cast<int>(na),
            out_keys.get(), out_key_nulls.get(),
            out_agg_lo.get(), out_agg_hi.get(), out_agg_cnt.get(),
            max_out, &out_num_groups);

        if (rc == 0) {
            const size_t G = static_cast<size_t>(out_num_groups);
            if (spec.is_topn_count) {
                std::vector<TenzzaFixedCountRow> all_rows(G);
                for (size_t g = 0; g < G; ++g) {
                    all_rows[g].key = out_keys[g];
                    all_rows[g].count = out_agg_lo[g];
                    all_rows[g].is_null = out_key_nulls[g] ? 1 : 0;
                    all_rows[g]._pad = 0;
                }
                res.used_gpu = true;
                res.is_topn_result = true;
                SliceTopNCountRows(all_rows, spec.topn_offset, spec.topn_limit, res.topn_rows);
                res.num_rows = res.topn_rows.size();
                return true;
            }

            res.used_gpu = true;
            res.is_topn_result = false;
            res.num_rows = G;
            res.col_stride = stride;
            res.keys_buf = std::move(out_keys);
            res.key_nulls_buf = std::move(out_key_nulls);
            res.agg_lo_buf = std::move(out_agg_lo);
            res.agg_hi_buf = std::move(out_agg_hi);
            res.agg_cnt_buf = std::move(out_agg_cnt);

            if (!FixupCaseMapNullGroups(spec, res)) {
                return false;
            }
            return true;
        }

        if (rc != -2) {
            return false;
        }

        for (size_t ci = 0; ci < spec.required_cols.size(); ++ci) {
            const TenzzaColKey key = {table_hash, total_rows, spec.required_cols[ci].storage_oid, 0u};
            if (!IsResidentFixedLayout(store->has_col(key))) {
                return false;
            }
        }
    }
    return false;
}

// ============================================================================
// 4. Vectorized DuckDB Output Chunk Emission
// ============================================================================

struct WriteMinMaxOp {
    Vector &vec;
    const uint64_t *lo;
    const int64_t *cnt;
    bool compress_integral;
    int64_t compress_min;
    size_t start;
    idx_t count;

    template <class DstT>
    void operator()() const {
        auto *dst = FlatVector::GetData<DstT>(vec);
        auto &validity = FlatVector::Validity(vec);
        for (idx_t r = 0; r < count; ++r) {
            const size_t idx = start + static_cast<size_t>(r);
            if (cnt[idx] == 0) {
                validity.SetInvalid(r);
                dst[r] = DstT(0);
            } else if (compress_integral) {
                const uint64_t diff = lo[idx] - static_cast<uint64_t>(compress_min);
                dst[r] = static_cast<DstT>(diff);
            } else {
                dst[r] = static_cast<DstT>(static_cast<int64_t>(lo[idx]));
            }
        }
    }
};

struct WriteTopNKeyOp {
    Vector &vec;
    const std::vector<TenzzaFixedCountRow> &rows;
    bool compress_integral;
    int64_t compress_min;
    size_t start;
    idx_t count;

    template <class DstT>
    void operator()() const {
        auto *dst = FlatVector::GetData<DstT>(vec);
        auto &validity = FlatVector::Validity(vec);
        for (idx_t r = 0; r < count; ++r) {
            const auto &row = rows[start + static_cast<size_t>(r)];
            if (row.is_null) {
                validity.SetInvalid(r);
                dst[r] = DstT(0);
            } else if (compress_integral) {
                const uint64_t diff =
                    static_cast<uint64_t>(row.key) - static_cast<uint64_t>(compress_min);
                dst[r] = static_cast<DstT>(diff);
            } else {
                dst[r] = static_cast<DstT>(row.key);
            }
        }
    }
};

void EmitTopNChunk(const FragmentSubtreeMultiAggSpec &spec, const SubtreeMaterializedResult &res,
                   size_t start, idx_t count, DataChunk &chunk) {
    chunk.SetCardinality(count);
    for (idx_t c = 0; c < spec.topn_outputs.size(); ++c) {
        const auto &slot = spec.topn_outputs[c];
        auto &vec = chunk.data[c];
        if (slot.is_count) {
            auto *dst = FlatVector::GetData<int64_t>(vec);
            for (idx_t r = 0; r < count; ++r) {
                dst[r] = static_cast<int64_t>(res.topn_rows[start + static_cast<size_t>(r)].count);
            }
            continue;
        }
        const WriteTopNKeyOp op = {vec, res.topn_rows, slot.compress_integral,
                                   slot.compress_min_val, start, count};
        DispatchFixedOutputType(slot.output_type.id(), op, "FragmentSubtreeMultiAgg Top-N key");
    }
}

void EmitMultiAggChunk(const FragmentSubtreeMultiAggSpec &spec,
                       const SubtreeMaterializedResult &res,
                       size_t start, idx_t count, DataChunk &chunk) {
    chunk.SetCardinality(count);
    const size_t stride = res.col_stride;
    const size_t nk = spec.keys.size();
    const size_t na = spec.aggs.size();

    for (size_t k = 0; k < nk; ++k) {
        const auto &ks = spec.keys[k];
        const int64_t *kvals = res.keys_buf.get() + k * stride;
        const uint8_t *knulls = res.key_nulls_buf.get() + k * stride;
        if (ks.wrapper_kind == SubtreeMultiAggKeyWrapperKind::CASE_MAP) {
            WriteCaseMapKeyColumn(chunk, static_cast<idx_t>(k), ks, kvals, knulls, start, count);
        } else {
            const WriteIntegralScalarOp op = {
                chunk.data[k], kvals, knulls,
                ks.wrapper_kind == SubtreeMultiAggKeyWrapperKind::COMPRESS_INTEGRAL,
                ks.compress_min_val, start, count};
            DispatchFixedOutputType(ks.output_type.id(), op, "FragmentSubtreeMultiAgg key");
        }
    }
    for (size_t a = 0; a < na; ++a) {
        const uint64_t *lo = res.agg_lo_buf.get() + a * stride;
        const int64_t *hi = res.agg_hi_buf ? (res.agg_hi_buf.get() + a * stride) : nullptr;
        const int64_t *cnt = res.agg_cnt_buf.get() + a * stride;
        WriteAggColumn(chunk.data[nk + a], spec.aggs[a], lo, hi, cnt, start, count);
    }
}

} // namespace

namespace subtree_multi_agg_detail {


int64_t ReadUnifiedFixedHost(const UnifiedVectorFormat &f, LogicalTypeId tid, idx_t j) {
    switch (tid) {
    case LogicalTypeId::TINYINT: return static_cast<int64_t>(UnifiedVectorFormat::GetData<int8_t>(f)[j]);
    case LogicalTypeId::SMALLINT: return static_cast<int64_t>(UnifiedVectorFormat::GetData<int16_t>(f)[j]);
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: return static_cast<int64_t>(UnifiedVectorFormat::GetData<int32_t>(f)[j]);
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: return UnifiedVectorFormat::GetData<int64_t>(f)[j];
    case LogicalTypeId::UTINYINT: return static_cast<int64_t>(UnifiedVectorFormat::GetData<uint8_t>(f)[j]);
    case LogicalTypeId::USMALLINT: return static_cast<int64_t>(UnifiedVectorFormat::GetData<uint16_t>(f)[j]);
    case LogicalTypeId::UINTEGER: return static_cast<int64_t>(UnifiedVectorFormat::GetData<uint32_t>(f)[j]);
    default: return 0LL;
    }
}

void SliceTopNCountRows(std::vector<TenzzaFixedCountRow> &all_rows, uint32_t offset, uint32_t limit,
                        std::vector<TenzzaFixedCountRow> &out_rows) {
    const size_t window = static_cast<size_t>(offset) + static_cast<size_t>(limit);
    if (all_rows.size() > window) {
        std::partial_sort(all_rows.begin(), all_rows.begin() + static_cast<ptrdiff_t>(window),
                          all_rows.end(), FixedCountRowCmp);
        all_rows.resize(window);
    } else {
        std::sort(all_rows.begin(), all_rows.end(), FixedCountRowCmp);
    }
    out_rows.clear();
    if (offset < all_rows.size()) {
        out_rows.assign(all_rows.begin() + static_cast<ptrdiff_t>(offset), all_rows.end());
    }
}

void WriteCaseMapKeyColumn(DataChunk &chunk, idx_t col_idx, const SubtreeMultiAggKeyOutput &k,
                           const int64_t *src_vals, const uint8_t *src_nulls,
                           size_t start, idx_t count) {
    auto &vec = chunk.data[col_idx];
    if (k.output_type.id() == LogicalTypeId::VARCHAR) {
        auto *dst = FlatVector::GetData<string_t>(vec);
        auto &validity = FlatVector::Validity(vec);
        const bool tn = k.case_true_val.IsNull(), fn = k.case_false_val.IsNull();
        const string ts = tn ? string() : StringValue::Get(k.case_true_val);
        const string fs = fn ? string() : StringValue::Get(k.case_false_val);
        for (idx_t r = 0; r < count; ++r) {
            const size_t idx = start + static_cast<size_t>(r);
            const bool is_t = (!src_nulls || src_nulls[idx] == 0u) && src_vals[idx] != 0LL;
            if (is_t ? tn : fn) validity.SetInvalid(r);
            else dst[r] = StringVector::AddString(vec, is_t ? ts : fs);
        }
        return;
    }
    for (idx_t r = 0; r < count; ++r) {
        const size_t idx = start + static_cast<size_t>(r);
        chunk.SetValue(col_idx, r, ((!src_nulls || src_nulls[idx] == 0u) && src_vals[idx] != 0LL) ? k.case_true_val : k.case_false_val);
    }
}

static inline void NormU128ToExt64(unsigned __int128 v, uint64_t &m, int &e) {
    const uint64_t hi = static_cast<uint64_t>(v >> 64u), lo = static_cast<uint64_t>(v);
    int msb = hi ? (127 - __builtin_clzll(hi)) : (63 - __builtin_clzll(lo));
    if (msb < 64) { m = lo << static_cast<unsigned>(63 - msb); e = msb; return; }
    const unsigned d = static_cast<unsigned>(msb - 63);
    uint64_t q = static_cast<uint64_t>(v >> d);
    const unsigned __int128 half = static_cast<unsigned __int128>(1u) << (d - 1u), rem = v - (static_cast<unsigned __int128>(q) << d);
    if (rem > half || (rem == half && (q & 1ULL))) { if (++q == 0ULL) { q = 1ULL << 63u; ++msb; } }
    m = q; e = msb;
}

double DivI128ByU64ScaleToDoubleExact(uint64_t lo, int64_t hi, uint64_t cnt, uint8_t dec_scale) {
    if (cnt == 0ULL || (hi == 0LL && lo == 0ULL)) return 0.0;
    const bool neg = (hi < 0LL);
    unsigned __int128 mag = (static_cast<unsigned __int128>(static_cast<uint64_t>(hi)) << 64u) | lo;
    if (neg) mag = static_cast<unsigned __int128>(0u) - mag;
    uint64_t nm = 0ULL, dm = 0ULL; int ne = 0, de = 0;
    NormU128ToExt64(mag, nm, ne); NormU128ToExt64(static_cast<unsigned __int128>(cnt), dm, de);
    if (dec_scale > 0u && dec_scale <= 38u) {
        const double sd = Hugeint::Cast<double>(Hugeint::POWERS_OF_TEN[dec_scale]);
        uint64_t sb = 0ULL, pm = 0ULL; int pe = 0; std::memcpy(&sb, &sd, 8u);
        NormU128ToExt64(static_cast<unsigned __int128>(dm) * (((1ULL << 52u) | (sb & 0x000FFFFFFFFFFFFFULL)) << 11u), pm, pe);
        dm = pm; de += (static_cast<int>((sb >> 52u) & 0x7FFu) - 1023) + pe - 126;
    }
    int eq = ne - de - (nm < dm ? 1 : 0);
    const unsigned __int128 num = static_cast<unsigned __int128>(nm) << ((nm >= dm) ? 63u : 64u);
    uint64_t q64 = static_cast<uint64_t>(num / dm);
    const uint64_t rem = static_cast<uint64_t>(num % dm), rhs = dm - rem;
    if (rem > rhs || (rem == rhs && (q64 & 1ULL))) { if (++q64 == 0ULL) { q64 = 1ULL << 63u; ++eq; } }
    const uint64_t sb = neg ? (1ULL << 63u) : 0ULL; uint64_t bits = sb;
    if (eq < -1022) {
        const int sh = -1011 - eq;
        if (sh <= 64) {
            uint64_t sig = (sh == 64) ? 0ULL : (q64 >> static_cast<unsigned>(sh));
            const uint64_t half = 1ULL << static_cast<unsigned>(sh - 1), rsub = (sh == 64) ? q64 : (q64 & ((1ULL << static_cast<unsigned>(sh)) - 1ULL));
            if (rsub > half || (rsub == half && (sig & 1ULL))) ++sig;
            bits = sb | sig;
        }
    } else {
        uint64_t s53 = q64 >> 11u; const uint64_t r11 = q64 & 0x7FFULL;
        if (r11 > 0x400ULL || (r11 == 0x400ULL && (s53 & 1ULL))) { if (++s53 >= (1ULL << 53u)) { s53 >>= 1u; ++eq; } }
        const int bi = eq + 1023;
        bits = (bi >= 2047) ? (sb | 0x7FF0000000000000ULL) : (sb | (static_cast<uint64_t>(bi) << 52u) | (s53 & 0x000FFFFFFFFFFFFFULL));
    }
    double out = 0.0; std::memcpy(&out, &bits, 8u); return out;
}

void WriteAggColumn(Vector &vec, const SubtreeMultiAggAggOutput &a,
                    const uint64_t *lo, const int64_t *hi, const int64_t *cnt,
                    size_t start, idx_t count) {
    auto &validity = FlatVector::Validity(vec);
    const auto kind = a.gpu_agg.kind;
    const auto out_tid = a.output_type.id();

    if (kind == TENZZA_MA_AGG_COUNT_STAR || kind == TENZZA_MA_AGG_COUNT_NONNULL ||
        kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64) {
        auto *dst = FlatVector::GetData<int64_t>(vec);
        for (idx_t r = 0; r < count; ++r) dst[r] = static_cast<int64_t>(lo[start + static_cast<size_t>(r)]);
        return;
    }

    if (kind == TENZZA_MA_AGG_SUM_COND_COUNT || kind == TENZZA_MA_AGG_SUM_I64) {
        const bool null_if_empty = (kind == TENZZA_MA_AGG_SUM_I64) || a.null_on_empty;
        const bool use_hi = (kind == TENZZA_MA_AGG_SUM_I64) && (hi != nullptr);
        if (out_tid == LogicalTypeId::HUGEINT) {
            auto *dst = FlatVector::GetData<hugeint_t>(vec);
            for (idx_t r = 0; r < count; ++r) {
                const size_t idx = start + static_cast<size_t>(r);
                if (null_if_empty && cnt[idx] == 0) { validity.SetInvalid(r); dst[r] = hugeint_t(0); }
                else { dst[r].lower = lo[idx]; dst[r].upper = use_hi ? hi[idx] : 0LL; }
            }
        } else {
            auto *dst = FlatVector::GetData<int64_t>(vec);
            for (idx_t r = 0; r < count; ++r) {
                const size_t idx = start + static_cast<size_t>(r);
                if (null_if_empty && cnt[idx] == 0) { validity.SetInvalid(r); dst[r] = 0LL; }
                else dst[r] = static_cast<int64_t>(lo[idx]);
            }
        }
        return;
    }

    if (kind == TENZZA_MA_AGG_AVG_I64) {
        auto *dst = FlatVector::GetData<double>(vec);
        const bool use_f64 = (a.col_type.id() == LogicalTypeId::SMALLINT);
        for (idx_t r = 0; r < count; ++r) {
            const size_t idx = start + static_cast<size_t>(r);
            if (cnt[idx] == 0) { validity.SetInvalid(r); dst[r] = 0.0; continue; }
            const int64_t h = hi ? hi[idx] : 0LL;
            dst[r] = use_f64 ? (static_cast<double>(static_cast<__int128>((static_cast<unsigned __int128>(static_cast<uint64_t>(h)) << 64) | lo[idx])) / static_cast<double>(cnt[idx]))
                             : DivI128ByU64ScaleToDoubleExact(lo[idx], h, static_cast<uint64_t>(cnt[idx]), 0u);
        }
        return;
    }

    if (kind == TENZZA_MA_AGG_MIN_I64 || kind == TENZZA_MA_AGG_MAX_I64) {
        const WriteMinMaxOp op = {vec, lo, cnt, a.compress_integral, a.compress_min_val, start,
                                  count};
        DispatchFixedOutputType(out_tid, op, "FragmentSubtreeMultiAgg MIN/MAX");
        return;
    }

    throw InternalException("Unsupported aggregate kind in FragmentSubtreeMultiAgg");
}

void MaterializeResultIntoCollection(ClientContext &ctx,
                                     const FragmentSubtreeMultiAggSpec &spec,
                                     const SubtreeMaterializedResult &res,
                                     ColumnDataCollection &out_collection) {
    if (res.num_rows == 0) {
        return;
    }
    DataChunk out_chunk;
    out_chunk.Initialize(ctx, out_collection.Types());
    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);

    for (size_t pos = 0; pos < res.num_rows;) {
        const idx_t batch = static_cast<idx_t>(
            std::min<size_t>(static_cast<size_t>(STANDARD_VECTOR_SIZE), res.num_rows - pos));
        out_chunk.Reset();
        if (res.is_topn_result) {
            EmitTopNChunk(spec, res, pos, batch, out_chunk);
        } else {
            EmitMultiAggChunk(spec, res, pos, batch, out_chunk);
        }
        out_collection.Append(append_state, out_chunk);
        pos += static_cast<size_t>(batch);
    }
}

} // namespace subtree_multi_agg_detail

// ============================================================================
// 5. Public Executor Entrypoint
// ============================================================================

void ExecuteFragmentSubtreeMultiAgg(ExecutionContext &exec_ctx,
                                    const FragmentSubtreeMultiAggSpec &spec,
                                    ColumnDataCollection &out_collection,
                                    bool &used_cpu_fallback_out,
                                    TenzzaClientContextState *hook_state) {
    used_cpu_fallback_out = false;

    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());
    tenzza::SetStorageBackend("duckdb");

    if (!spec.bind_data) {
        throw InternalException("FragmentSubtreeMultiAgg missing table scan bind data");
    }
    auto &bind = spec.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable()) {
        throw InternalException("FragmentSubtreeMultiAgg requires DuckDB table storage");
    }
    auto &dt = bind.table.Cast<DuckTableEntry>();

    subtree_multi_agg_detail::SubtreeMaterializedResult res;
    bool gpu_ok = false;
    try {
        gpu_ok = ExecuteGpuSubtree(exec_ctx.client, dt, spec, res);
    } catch (...) {
        gpu_ok = false;
        res = subtree_multi_agg_detail::SubtreeMaterializedResult();
    }

    if (gpu_ok) {
        used_cpu_fallback_out = false;
        if (hook_state) {
            hook_state->RecordSupportDecision(
                TenzzaExecutionMode::AUTO, "tenzza",
                TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED, "GPU subtree pushdown"), 0);
            hook_state->RecordFragmentExecution("fused", "subtree_grouped_fixed_multi_agg",
                                                "agg.a2_subtree_multi", string());
        }
        subtree_multi_agg_detail::MaterializeResultIntoCollection(exec_ctx.client, spec, res, out_collection);
    } else {
        subtree_multi_agg_detail::ExecuteCpuFallbackIntoCollection(exec_ctx.client, dt, spec, out_collection);
        used_cpu_fallback_out = true;
        if (hook_state) {
            hook_state->RecordCpuFallbackExecution();
            hook_state->RecordExecutionPath("duckdb_fallback", "subtree_cpu_fallback");
        }
    }
}

} // namespace tenzza
} // namespace duckdb
