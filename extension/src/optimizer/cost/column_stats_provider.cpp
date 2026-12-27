// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Observation identity changes: MITNAR-1.0, TenzzaLab 2026.
// The floating-point metadata changes are licensed under LicenseRef-MITNAR-1.0.
// O(1) Plan-Time Column Statistics Provider, Epoch-Invalidated Bounded LRU
// RuntimeStatsCache, and O(N) bottom-up cardinality/NDV/VRAM propagation.
// Strict -std=c++11; ZERO executor/ includes; ZERO cold disk I/O at plan time.

#include "optimizer/cost/column_stats_provider.hpp"

#include "common/duckdb_type_bridge.hpp"
#include "plan/func_alias_canonical.hpp"
#include "storage/local_file_metadata_cache.hpp"
#include "storage/parquet_skip_index.hpp"
#include "storage/table_cache_invalidation.hpp"
#include "storage/tzdb_float_bounds.hpp"
#include "storage/tzdb_skip_index.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/multi_file/multi_file_list.hpp"
#include "duckdb/common/multi_file/multi_file_reader.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"
#include "duckdb/storage/statistics/node_statistics.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "duckdb/storage/statistics/string_stats.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

static const uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
static const uint64_t kFnvPrime = 1099511628211ULL;
static const uint64_t kMaxPropagatedRows = (1ULL << 40);
static const uint64_t kDefaultUnknownScanRows = 10000ULL;
static const int kMaxStatsDfsDepth = 64;

inline void FnvMixU64(uint64_t &h, uint64_t v) {
    for (unsigned b = 0u; b < 8u; ++b) {
        h ^= (v & 0xFFULL);
        h *= kFnvPrime;
        v >>= 8u;
    }
}

inline void FnvMixString(uint64_t &h, const std::string &s) {
    FnvMixU64(h, static_cast<uint64_t>(s.size()));
    for (size_t i = 0u; i < s.size(); ++i) {
        h ^= static_cast<uint64_t>(static_cast<unsigned char>(s[i]));
        h *= kFnvPrime;
    }
}

inline double ClampDouble(double v, double lo, double hi) {
    if (!std::isfinite(v)) return lo;
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline uint32_t ClampU32(uint32_t v, uint32_t lo, uint32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline uint64_t ClampRows(uint64_t rows) {
    return (rows > kMaxPropagatedRows) ? kMaxPropagatedRows : rows;
}

inline uint64_t SaturatingAdd(uint64_t a, uint64_t b) {
    const uint64_t m = std::numeric_limits<uint64_t>::max();
    return (a > m - b) ? m : (a + b);
}

inline uint64_t SaturatingMul(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    const uint64_t m = std::numeric_limits<uint64_t>::max();
    return (a > m / b) ? m : (a * b);
}

inline uint64_t ScaleRowsBySelectivity(uint64_t in_rows, double sel) {
    if (in_rows == 0ULL || !std::isfinite(sel) || sel <= 0.0) return 0ULL;
    if (sel >= 1.0) return ClampRows(in_rows);
    const double raw = static_cast<double>(in_rows) * sel;
    if (!std::isfinite(raw) || raw >= static_cast<double>(kMaxPropagatedRows)) {
        return kMaxPropagatedRows;
    }
    return (raw < 1.0) ? 1ULL : ClampRows(static_cast<uint64_t>(raw + 0.5));
}

inline uint64_t ScaleNdvYao(uint64_t old_ndv, uint64_t in_rows, uint64_t out_rows) {
    if (out_rows == 0ULL || old_ndv == 0ULL) return 0ULL;
    const uint64_t cap = std::min<uint64_t>(old_ndv, out_rows);
    if (in_rows == 0ULL || out_rows >= in_rows) return cap;
    const double d = static_cast<double>(old_ndv);
    const double n = static_cast<double>(in_rows);
    const double keep_prob = ClampDouble(static_cast<double>(out_rows) / n, 0.0, 1.0);
    const double avg_mult = std::max(1.0, n / std::max(1.0, d));
    const double est = d * (1.0 - std::pow(1.0 - keep_prob, avg_mult));
    if (!std::isfinite(est) || est >= static_cast<double>(cap)) return cap;
    if (est < 1.0) return 1ULL;
    return std::min<uint64_t>(static_cast<uint64_t>(est + 0.5), cap);
}

inline uint64_t DefaultNdvForRows(uint64_t est_rows) {
    if (est_rows == 0ULL) return 0ULL;
    return std::max<uint64_t>(1ULL, std::min<uint64_t>(est_rows, est_rows / 10ULL));
}

inline size_t SampledRgIndex(size_t sample_idx, size_t sample_count, size_t total_rgs) {
    if (sample_count >= total_rgs || sample_count <= 1u) return sample_idx;
    return static_cast<size_t>(
        (static_cast<uint64_t>(sample_idx) * (total_rgs - 1u)) / (sample_count - 1u));
}

inline ColumnStatSummary MakeDefaultColumnStat(const LogicalType &col_type, uint64_t est_rows) {
    ColumnStatSummary s;
    s.can_have_no_null = (est_rows > 0ULL);
    uint64_t dom = 0ULL;
    if (TryResolveHardDomainTypeBound(col_type, dom)) {
        s.has_distinct_count = true;
        s.distinct_count = std::min<uint64_t>(est_rows, dom);
        s.exact_ndv_upper_bound = dom;
        s.ndv_trust = DataFeatureTrust::HardDomainBound;
    } else {
        s.distinct_count = DefaultNdvForRows(est_rows);
        s.ndv_trust = DataFeatureTrust::UnverifiedEstimate;
    }
    return s;
}

void FillDefaultColStats(std::vector<ColumnStatSummary> &dst,
                         const vector<LogicalType> &types,
                         uint64_t est_rows) {
    dst.resize(types.size());
    for (size_t i = 0u; i < types.size(); ++i) {
        dst[i] = MakeDefaultColumnStat(types[i], est_rows);
    }
}

uint64_t MaxColNdvOrRows(const std::vector<ColumnStatSummary> &cols, uint64_t est_rows) {
    uint64_t max_ndv = 0ULL;
    for (size_t i = 0u; i < cols.size(); ++i) {
        if (cols[i].distinct_count > max_ndv) max_ndv = cols[i].distinct_count;
    }
    return (max_ndv > 0ULL) ? max_ndv : est_rows;
}

bool IsBoundedCalendarClockType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIME_TZ:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
        return true;
    default:
        return false;
    }
}

void ProjectChildColStats(const ExecNode &child,
                          const vector<idx_t> &proj_map,
                          const vector<LogicalType> &out_types,
                          uint64_t in_rows,
                          uint64_t out_rows,
                          bool scale_ndv,
                          std::vector<ColumnStatSummary> &dst) {
    dst.resize(out_types.size());
    for (size_t i = 0u; i < out_types.size(); ++i) {
        const size_t src = (!proj_map.empty() && i < proj_map.size())
                               ? static_cast<size_t>(proj_map[i])
                               : i;
        if (src < child.est_stats.col_stats.size()) {
            dst[i] = child.est_stats.col_stats[src];
            // Row-filtering, reordering, deduplication, or slicing destroys raw storage RLE runs.
            dst[i].is_rle_encoded_verified = false;
            if (scale_ndv) {
                // Preserve exact mathematical upper bound before applying heuristic Yao scaling.
                if (dst[i].exact_ndv_upper_bound == 0ULL &&
                    (dst[i].ndv_trust == DataFeatureTrust::HardDomainBound ||
                     dst[i].ndv_trust == DataFeatureTrust::StorageMetadataExact) &&
                    dst[i].has_distinct_count && dst[i].distinct_count > 0ULL) {
                    dst[i].exact_ndv_upper_bound = dst[i].distinct_count;
                }
                dst[i].distinct_count = ScaleNdvYao(dst[i].distinct_count, in_rows, out_rows);
            }
        } else {
            dst[i] = MakeDefaultColumnStat(out_types[i], out_rows);
        }
    }
}

void AppendJoinSideColStats(const ExecNode &side,
                            const vector<idx_t> &proj_map,
                            bool nullable_outer_side,
                            std::vector<ColumnStatSummary> &dst) {
    auto push_col = [&](ColumnStatSummary c) {
        c.is_rle_encoded_verified = false;
        c.has_exact_storage_dict_bound = false;
        if (nullable_outer_side) {
            c.can_have_null = true;
            if (c.exact_ndv_upper_bound > 0ULL) {
                c.exact_ndv_upper_bound = SaturatingAdd(c.exact_ndv_upper_bound, 1ULL);
            }
        }
        dst.push_back(c);
    };
    if (proj_map.empty()) {
        for (size_t i = 0u; i < side.est_stats.col_stats.size(); ++i) {
            push_col(side.est_stats.col_stats[i]);
        }
        return;
    }
    for (size_t i = 0u; i < proj_map.size(); ++i) {
        const size_t idx = static_cast<size_t>(proj_map[i]);
        if (idx < side.est_stats.col_stats.size()) push_col(side.est_stats.col_stats[idx]);
    }
}

uint32_t EstimateRowBytes(const vector<LogicalType> &types,
                          const std::vector<ColumnStatSummary> &col_stats) {
    uint32_t total = 0u;
    for (size_t i = 0u; i < types.size(); ++i) {
        const size_t sw = DuckDbScalarByteWidth(types[i]);
        if (sw > 0u) {
            total += static_cast<uint32_t>(sw);
        } else if (types[i].id() == LogicalTypeId::VARCHAR ||
                   types[i].id() == LogicalTypeId::BLOB) {
            const uint32_t avg = (i < col_stats.size() && col_stats[i].avg_str_len > 0u)
                                     ? col_stats[i].avg_str_len
                                     : 16u;
            total += avg + 16u;
        } else {
            total += (types[i].id() == LogicalTypeId::SQLNULL) ? 1u : 16u;
        }
    }
    return (total >= 8u) ? total : 8u;
}

bool ResolveScanPhysicalCol(const ExecNode &scan, size_t out_col_idx, column_t &phys_col_out) {
    const vector<ColumnIndex> &col_ids =
        (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN && !scan.direct_storage.column_ids.empty())
            ? scan.direct_storage.column_ids
            : scan.column_ids;
    const vector<idx_t> &proj_ids = (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN &&
                                     !scan.direct_storage.projection_ids.empty())
                                        ? scan.direct_storage.projection_ids
                                        : scan.projection_ids;
    size_t col_list_idx = out_col_idx;
    if (!proj_ids.empty()) {
        if (out_col_idx >= proj_ids.size()) return false;
        col_list_idx = static_cast<size_t>(proj_ids[out_col_idx]);
    }
    if (!col_ids.empty()) {
        if (col_list_idx >= col_ids.size()) return false;
        const ColumnIndex &cid = col_ids[col_list_idx];
        if (cid.IsRowIdColumn() || cid.IsVirtualColumn() || cid.IsEmptyColumn()) return false;
        phys_col_out = cid.GetPrimaryIndex();
        return true;
    }
    if (out_col_idx < scan.output_types.size()) {
        phys_col_out = static_cast<column_t>(out_col_idx);
        return true;
    }
    return false;
}

const FunctionData *ActiveScanBindData(const ExecNode &scan) {
    return (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN && scan.direct_storage.bind_data)
               ? scan.direct_storage.bind_data.get()
               : scan.bind_data.get();
}

bool TryExtractLocalFilePathFromMultiFileBind(const FunctionData *bind_data,
                                              std::string &local_path_out) {
    const MultiFileBindData *mf = dynamic_cast<const MultiFileBindData *>(bind_data);
    if (mf == nullptr || !mf->file_list || mf->file_list->GetTotalFileCount() != 1u) return false;
    const OpenFileInfo first = mf->file_list->GetFirstFile();
    if (first.path.empty()) return false;
    if (first.path.find("://") != std::string::npos) {
        if (first.path.compare(0u, 7u, "file://") != 0) return false;
        local_path_out = first.path.substr(7u);
        return !local_path_out.empty();
    }
    local_path_out = first.path;
    return true;
}

bool ExtractNumericValueAsDouble(const Value &val, double &out_val) {
    if (val.IsNull()) return false;
    switch (val.type().id()) {
    case LogicalTypeId::BOOLEAN: out_val = BooleanValue::Get(val) ? 1.0 : 0.0; return true;
    case LogicalTypeId::TINYINT: out_val = static_cast<double>(TinyIntValue::Get(val)); return true;
    case LogicalTypeId::SMALLINT: out_val = static_cast<double>(SmallIntValue::Get(val)); return true;
    case LogicalTypeId::INTEGER: out_val = static_cast<double>(IntegerValue::Get(val)); return true;
    case LogicalTypeId::BIGINT: out_val = static_cast<double>(BigIntValue::Get(val)); return true;
    case LogicalTypeId::UTINYINT: out_val = static_cast<double>(UTinyIntValue::Get(val)); return true;
    case LogicalTypeId::USMALLINT: out_val = static_cast<double>(USmallIntValue::Get(val)); return true;
    case LogicalTypeId::UINTEGER: out_val = static_cast<double>(UIntegerValue::Get(val)); return true;
    case LogicalTypeId::UBIGINT: out_val = static_cast<double>(UBigIntValue::Get(val)); return true;
    case LogicalTypeId::FLOAT:
        out_val = static_cast<double>(FloatValue::Get(val));
        return std::isfinite(out_val);
    case LogicalTypeId::DOUBLE:
        out_val = DoubleValue::Get(val);
        return std::isfinite(out_val);
    case LogicalTypeId::DATE: out_val = static_cast<double>(DateValue::Get(val).days); return true;
    case LogicalTypeId::TIME: out_val = static_cast<double>(TimeValue::Get(val).micros); return true;
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
        out_val = static_cast<double>(TimestampValue::Get(val).value);
        return true;
    case LogicalTypeId::DECIMAL:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UHUGEINT:
        try {
            out_val = val.GetValue<double>();
            return std::isfinite(out_val);
        } catch (...) {
            return false;
        }
    default:
        return false;
    }
}

bool ExtractColumnMinMaxAsDouble(const ColumnStatSummary &st, double &min_d, double &max_d) {
    if (!st.has_min_max) return false;
    if (st.is_floating_min_max) {
        min_d = st.min_f64;
        max_d = st.max_f64;
        return std::isfinite(min_d) && std::isfinite(max_d) && max_d >= min_d;
    }
    if (st.is_unsigned_min_max) {
        uint64_t umin = 0ULL;
        uint64_t umax = 0ULL;
        std::memcpy(&umin, &st.min_i64, sizeof(umin));
        std::memcpy(&umax, &st.max_i64, sizeof(umax));
        min_d = static_cast<double>(umin);
        max_d = static_cast<double>(umax);
        return max_d >= min_d;
    }
    min_d = static_cast<double>(st.min_i64);
    max_d = static_cast<double>(st.max_i64);
    return max_d >= min_d;
}

template <typename T>
void SetSignedMinMaxFromBaseStats(const BaseStatistics &bs, ColumnStatSummary &out) {
    out.min_i64 = static_cast<int64_t>(NumericStats::GetMin<T>(bs));
    out.max_i64 = static_cast<int64_t>(NumericStats::GetMax<T>(bs));
    out.min_f64 = static_cast<double>(out.min_i64);
    out.max_f64 = static_cast<double>(out.max_i64);
    out.has_min_max = true;
}

bool TryPopulateFromTzdb(const std::shared_ptr<TzdbTableHandle> &tz,
                         uint32_t phys_col,
                         ColumnStatSummary &out) {
    if (!tz || phys_col >= tz->num_cols()) return false;
    const uint64_t total_rows = tz->total_rows();
    const uint32_t rg_count = tz->rg_count();
    const TzdbColSchema &sc = tz->col_schema(phys_col);

    out = ColumnStatSummary();
    out.has_stats = true;
    out.compressed_bytes = tz->ColumnCompressedBytes(phys_col);
    if (total_rows == 0ULL || rg_count == 0u) {
        out.can_have_null = false;
        out.can_have_no_null = false;
        out.null_ratio = 0.0;
        out.has_distinct_count = true;
        out.distinct_count = 0ULL;
        out.ndv_trust = DataFeatureTrust::StorageMetadataExact;
        return true;
    }

    const bool scan_all_rgs = (rg_count <= 4096u);
    const size_t sample_count = scan_all_rgs ? static_cast<size_t>(rg_count) : 32u;
    uint64_t sampled_rows = 0ULL;
    uint64_t sampled_nulls = 0ULL;
    uint64_t max_rg_ndv = 0ULL;
    uint64_t sum_rg_ndv = 0ULL;
    uint64_t sum_dict_entries = 0ULL;
    uint64_t varchar_uncomp_bytes = 0ULL;
    bool saw_ndv = false;
    bool have_mm = false;
    bool mm_float = false;
    bool mm_unsigned = false;
    int64_t min_i = std::numeric_limits<int64_t>::max();
    int64_t max_i = std::numeric_limits<int64_t>::min();
    uint64_t min_u = std::numeric_limits<uint64_t>::max();
    uint64_t max_u = 0ULL;
    double min_f = std::numeric_limits<double>::max();
    double max_f = -std::numeric_limits<double>::max();
    size_t dict_rgs = 0u;
    size_t rle_rgs = 0u;
    bool all_rgs_dict = scan_all_rgs;
    bool all_rgs_rle = scan_all_rgs;
    const bool floating = IsTzdbFixedFloating(sc.logical_type);
    bool complete_float_bounds = scan_all_rgs;
    bool all_rgs_exact_int_mm = scan_all_rgs && !floating && (sc.logical_type != TZDB_TYPE_VARCHAR);
    bool all_rgs_have_ndv = scan_all_rgs;
    bool all_ascii = (sc.logical_type == TZDB_TYPE_VARCHAR);

    for (size_t s = 0u; s < sample_count; ++s) {
        const uint32_t rg = static_cast<uint32_t>(SampledRgIndex(s, sample_count, rg_count));
        TzdbChunkDesc cd;
        try {
            cd = tz->chunk(phys_col, rg);
        } catch (...) {
            return false;
        }
        const TzdbRgZoneMap &zm = cd.zone_map;
        sampled_rows += cd.row_count;
        sampled_nulls += std::min<uint64_t>(zm.null_count, cd.row_count);
        const bool is_dict_rg =
            (cd.inner_codec == TZDB_INNER_DICT_BP ||
             cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT ||
             cd.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
             cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM);
        const bool is_const_or_null_rg =
            (cd.inner_codec == TZDB_INNER_CONSTANT ||
             cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT ||
             cd.row_count == 0u || zm.null_count >= cd.row_count);
        const bool is_rle_rg = (cd.inner_codec == TZDB_INNER_RLE);
        const uint64_t eff_rg_ndv =
            (zm.distinct_count > 0ULL)
                ? zm.distinct_count
                : ((is_const_or_null_rg && cd.row_count > zm.null_count) ? 1ULL : 0ULL);
        if (eff_rg_ndv > 0ULL) {
            saw_ndv = true;
            max_rg_ndv = std::max<uint64_t>(max_rg_ndv, eff_rg_ndv);
            sum_rg_ndv = SaturatingAdd(sum_rg_ndv, eff_rg_ndv);
        } else if (cd.row_count > zm.null_count) {
            all_rgs_have_ndv = false;
        }
        if (is_dict_rg) {
            ++dict_rgs;
            const uint64_t rg_dict_sz =
                (zm.distinct_count > 0ULL) ? zm.distinct_count
                                           : static_cast<uint64_t>(cd.extra_u32_0);
            if (rg_dict_sz > 0ULL) {
                sum_dict_entries = SaturatingAdd(sum_dict_entries, rg_dict_sz);
            } else {
                all_rgs_dict = false;
            }
        } else if (is_const_or_null_rg) {
            if (cd.row_count > zm.null_count) {
                sum_dict_entries = SaturatingAdd(sum_dict_entries, 1ULL);
            }
        } else {
            all_rgs_dict = false;
        }
        if (is_rle_rg) {
            ++rle_rgs;
        } else if (!is_const_or_null_rg) {
            all_rgs_rle = false;
        }
        if (sc.logical_type == TZDB_TYPE_VARCHAR) {
            if (cd.row_count > zm.null_count && (zm.reserved[0] & TZDB_ZM_FLAG_ALL_ASCII) == 0u) {
                all_ascii = false;
            }
            varchar_uncomp_bytes += cd.uncompressed_bytes;
        } else if (floating) {
            if (cd.row_count <= zm.null_count) continue;
            if (!TzdbFloatBoundsAreComplete(cd)) {
                complete_float_bounds = false;
                continue;
            }
            mm_float = true;
            min_f = have_mm ? std::min(min_f, zm.min_f64) : zm.min_f64;
            max_f = have_mm ? std::max(max_f, zm.max_f64) : zm.max_f64;
            have_mm = true;
        } else if (zm.has_min_max != 0u && !zm.is_floating) {
            if (zm.is_unsigned != 0u) {
                mm_unsigned = true;
                uint64_t lo = 0ULL;
                uint64_t hi = 0ULL;
                std::memcpy(&lo, &zm.min_i64, sizeof(lo));
                std::memcpy(&hi, &zm.max_i64, sizeof(hi));
                min_u = have_mm ? std::min(min_u, lo) : lo;
                max_u = have_mm ? std::max(max_u, hi) : hi;
                have_mm = true;
            } else {
                min_i = have_mm ? std::min(min_i, zm.min_i64) : zm.min_i64;
                max_i = have_mm ? std::max(max_i, zm.max_i64) : zm.max_i64;
                have_mm = true;
            }
        } else if (cd.row_count > zm.null_count) {
            all_rgs_exact_int_mm = false;
        }
    }

    const uint64_t non_null = (sampled_rows > sampled_nulls) ? (sampled_rows - sampled_nulls) : 0ULL;
    out.null_ratio = (sampled_rows > 0ULL)
                         ? ClampDouble(static_cast<double>(sampled_nulls) /
                                           static_cast<double>(sampled_rows),
                                       0.0, 1.0)
                         : 0.0;
    out.can_have_null = (sc.nullable != 0u) && (sampled_nulls > 0ULL || rg_count > sample_count);
    out.can_have_no_null = (non_null > 0ULL);
    out.is_dict_encoded_hint = (dict_rgs * 2u >= sample_count);
    out.is_rle_encoded_verified = scan_all_rgs && all_rgs_rle && (rle_rgs > 0u);
    out.is_all_ascii_hint = all_ascii;
    if (scan_all_rgs && all_rgs_dict && dict_rgs > 0u) {
        out.has_exact_storage_dict_bound = true;
        out.exact_storage_dict_size = sum_dict_entries;
    }

    if (have_mm && (!floating || complete_float_bounds)) {
        out.has_min_max = true;
        out.is_floating_min_max = mm_float;
        out.is_unsigned_min_max = mm_unsigned;
        if (mm_float) {
            out.min_f64 = min_f;
            out.max_f64 = max_f;
        } else if (mm_unsigned) {
            std::memcpy(&out.min_i64, &min_u, sizeof(min_u));
            std::memcpy(&out.max_i64, &max_u, sizeof(max_u));
            out.min_f64 = static_cast<double>(min_u);
            out.max_f64 = static_cast<double>(max_u);
        } else {
            out.min_i64 = min_i;
            out.max_i64 = max_i;
            out.min_f64 = static_cast<double>(min_i);
            out.max_f64 = static_cast<double>(max_i);
        }
    }

    if (saw_ndv) {
        out.has_distinct_count = true;
        const double rg_scale = static_cast<double>(rg_count) / static_cast<double>(sample_count);
        const double ratio = (non_null > 0ULL)
                                 ? static_cast<double>(sum_rg_ndv) / static_cast<double>(non_null)
                                 : 0.0;
        double est_ndv = static_cast<double>(max_rg_ndv);
        if (ratio >= 0.85) {
            est_ndv = static_cast<double>(sum_rg_ndv) * rg_scale;
        } else if (rg_count > 1u) {
            const double avg_rg = static_cast<double>(sum_rg_ndv) / static_cast<double>(sample_count);
            est_ndv = std::max(est_ndv, avg_rg * std::sqrt(static_cast<double>(rg_count)));
        }
        const double non_null_est = static_cast<double>(total_rows) * (1.0 - out.null_ratio);
        const uint64_t cap =
            (!std::isfinite(non_null_est) || non_null_est >= static_cast<double>(total_rows))
                ? std::max<uint64_t>(1ULL, total_rows)
                : std::max<uint64_t>(1ULL, static_cast<uint64_t>(non_null_est + 0.5));
        if (!std::isfinite(est_ndv) || est_ndv >= static_cast<double>(cap)) {
            out.distinct_count = cap;
        } else if (est_ndv < 1.0) {
            out.distinct_count = 1ULL;
        } else {
            out.distinct_count = std::min<uint64_t>(cap, static_cast<uint64_t>(est_ndv + 0.5));
        }
    } else if (!out.can_have_no_null) {
        out.has_distinct_count = true;
        out.distinct_count = 0ULL;
    } else {
        out.distinct_count = DefaultNdvForRows(total_rows);
    }

    // Compute exact mathematical upper bound on global NDV across all verified RGs.
    uint64_t exact_ub = 0ULL;
    auto tighten_ub = [&](uint64_t cand) {
        if (cand == 0ULL) return;
        const uint64_t capped = std::min<uint64_t>(total_rows, cand);
        if (exact_ub == 0ULL || capped < exact_ub) exact_ub = capped;
    };
    const uint64_t null_slot = out.can_have_null ? 1ULL : 0ULL;
    if (all_rgs_exact_int_mm && have_mm && !mm_float) {
        uint64_t diff = std::numeric_limits<uint64_t>::max();
        if (mm_unsigned && max_u >= min_u) {
            diff = max_u - min_u;
        } else if (!mm_unsigned && max_i >= min_i) {
            diff = static_cast<uint64_t>(max_i) - static_cast<uint64_t>(min_i);
        }
        const uint64_t span = (diff == std::numeric_limits<uint64_t>::max()) ? diff : (diff + 1ULL);
        tighten_ub(SaturatingAdd(span, null_slot));
    }
    if (out.has_exact_storage_dict_bound && sum_dict_entries > 0ULL) {
        tighten_ub(SaturatingAdd(sum_dict_entries, null_slot));
    }
    if (all_rgs_have_ndv && sum_rg_ndv > 0ULL) {
        tighten_ub(SaturatingAdd(sum_rg_ndv, null_slot));
    }

    if (sc.logical_type == TZDB_TYPE_BOOL ||
        sc.logical_type == TZDB_TYPE_INT8 ||
        sc.logical_type == TZDB_TYPE_UINT8) {
        const uint64_t dom =
            ((sc.logical_type == TZDB_TYPE_BOOL) ? 2ULL : 256ULL) + null_slot;
        out.ndv_trust = DataFeatureTrust::HardDomainBound;
        out.exact_ndv_upper_bound = (exact_ub > 0ULL) ? std::min<uint64_t>(dom, exact_ub) : dom;
        out.has_distinct_count = true;
        out.distinct_count = std::min<uint64_t>(
            out.distinct_count > 0ULL ? out.distinct_count : total_rows, out.exact_ndv_upper_bound);
    } else if (scan_all_rgs && !out.can_have_no_null) {
        out.ndv_trust = DataFeatureTrust::StorageMetadataExact;
        out.exact_ndv_upper_bound = 1ULL;
    } else if (scan_all_rgs && (out.has_exact_storage_dict_bound || exact_ub > 0ULL)) {
        out.ndv_trust = DataFeatureTrust::StorageMetadataExact;
        out.exact_ndv_upper_bound =
            (exact_ub > 0ULL) ? exact_ub : out.exact_storage_dict_size;
        if (out.exact_ndv_upper_bound > 0ULL && out.distinct_count > out.exact_ndv_upper_bound) {
            out.distinct_count = out.exact_ndv_upper_bound;
        }
    } else {
        out.ndv_trust = DataFeatureTrust::UnverifiedEstimate;
    }

    if (sc.logical_type == TZDB_TYPE_VARCHAR && non_null > 0ULL && varchar_uncomp_bytes > 0ULL) {
        out.avg_str_len = ClampU32(
            static_cast<uint32_t>(std::min<uint64_t>(4096ULL, varchar_uncomp_bytes / non_null)),
            4u, 256u);
        out.max_str_len = std::max<uint32_t>(out.avg_str_len * 2u, 16u);
    }
    return true;
}

bool TryPopulateFromCachedParquetOrVortex(const ExecNode &scan,
                                          column_t phys_col,
                                          const LogicalType &col_type,
                                          ColumnStatSummary &out) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    std::string local_path;
    struct stat st;
    if (!TryExtractLocalFilePathFromMultiFileBind(ActiveScanBindData(scan), local_path) ||
        ::stat(local_path.c_str(), &st) != 0) {
        return false;
    }
    const bool is_vortex = (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN &&
                            scan.direct_storage.expected_backend == StorageBackendKind::VORTEX);
    if (is_vortex) {
        const std::shared_ptr<const VortexCachedMetadata> vmeta =
            LocalFileMetadataCache::Instance().LookupVortex(
                MakeFileMetaCacheKeyFromStat(st, StorageBackendKind::VORTEX));
        if (!vmeta) return false;
        out = MakeDefaultColumnStat(col_type, vmeta->total_row_count);
        out.has_stats = true;
        return true;
    }

    const std::shared_ptr<const ParquetCachedMetadata> meta =
        LocalFileMetadataCache::Instance().LookupParquet(
            MakeFileMetaCacheKeyFromStat(st, StorageBackendKind::PARQUET));
    if (!meta || meta->file_meta.row_groups.empty()) return false;

    const size_t num_rgs = meta->file_meta.row_groups.size();
    const size_t sample_count = (num_rgs > 64u) ? 32u : num_rgs;
    out = ColumnStatSummary();
    out.has_stats = true;
    uint64_t sampled_rows = 0ULL;
    uint64_t sampled_nulls = 0ULL;
    uint64_t max_ndv = 0ULL;
    uint64_t comp_bytes = 0ULL;
    uint64_t uncomp_bytes = 0ULL;
    size_t dict_rgs = 0u;
    bool saw_nulls = false;
    bool saw_ndv = false;
    bool have_mm = false;
    bool mm_float = false;
    int64_t min_i = std::numeric_limits<int64_t>::max();
    int64_t max_i = std::numeric_limits<int64_t>::min();
    double min_f = std::numeric_limits<double>::max();
    double max_f = -std::numeric_limits<double>::max();

    for (size_t s = 0u; s < sample_count; ++s) {
        const duckdb_parquet::RowGroup &rg =
            meta->file_meta.row_groups[SampledRgIndex(s, sample_count, num_rgs)];
        if (phys_col >= rg.columns.size()) return false;
        const duckdb_parquet::ColumnMetaData &cm = rg.columns[phys_col].meta_data;
        if (rg.num_rows > 0) sampled_rows += static_cast<uint64_t>(rg.num_rows);
        if (cm.total_compressed_size > 0) comp_bytes += static_cast<uint64_t>(cm.total_compressed_size);
        if (cm.total_uncompressed_size > 0) uncomp_bytes += static_cast<uint64_t>(cm.total_uncompressed_size);
        for (size_t e = 0u; e < cm.encodings.size(); ++e) {
            if (cm.encodings[e] == duckdb_parquet::Encoding::PLAIN_DICTIONARY ||
                cm.encodings[e] == duckdb_parquet::Encoding::RLE_DICTIONARY) {
                ++dict_rgs;
                break;
            }
        }
        if (!cm.__isset.statistics) continue;
        const duckdb_parquet::Statistics &ps = cm.statistics;
        if (ps.__isset.null_count && ps.null_count >= 0) {
            saw_nulls = true;
            sampled_nulls += static_cast<uint64_t>(ps.null_count);
        }
        if (ps.__isset.distinct_count && ps.distinct_count > 0) {
            saw_ndv = true;
            max_ndv = std::max<uint64_t>(max_ndv, static_cast<uint64_t>(ps.distinct_count));
        }
        const std::string &lo = ps.__isset.min_value ? ps.min_value : ps.min;
        const std::string &hi = ps.__isset.max_value ? ps.max_value : ps.max;
        if (lo.empty() || lo.size() != hi.size()) continue;
        if ((col_type.id() == LogicalTypeId::INTEGER || col_type.id() == LogicalTypeId::DATE) &&
            lo.size() == 4u) {
            int32_t a = 0, b = 0;
            std::memcpy(&a, lo.data(), 4u);
            std::memcpy(&b, hi.data(), 4u);
            min_i = have_mm ? std::min<int64_t>(min_i, a) : a;
            max_i = have_mm ? std::max<int64_t>(max_i, b) : b;
            have_mm = true;
        } else if ((col_type.id() == LogicalTypeId::BIGINT ||
                    col_type.id() == LogicalTypeId::TIMESTAMP) && lo.size() == 8u) {
            int64_t a = 0, b = 0;
            std::memcpy(&a, lo.data(), 8u);
            std::memcpy(&b, hi.data(), 8u);
            min_i = have_mm ? std::min(min_i, a) : a;
            max_i = have_mm ? std::max(max_i, b) : b;
            have_mm = true;
        } else if (col_type.id() == LogicalTypeId::FLOAT && lo.size() == 4u) {
            float a = 0.0f, b = 0.0f;
            std::memcpy(&a, lo.data(), 4u);
            std::memcpy(&b, hi.data(), 4u);
            if (std::isfinite(a) && std::isfinite(b)) {
                mm_float = true;
                min_f = have_mm ? std::min<double>(min_f, a) : static_cast<double>(a);
                max_f = have_mm ? std::max<double>(max_f, b) : static_cast<double>(b);
                have_mm = true;
            }
        } else if (col_type.id() == LogicalTypeId::DOUBLE && lo.size() == 8u) {
            double a = 0.0, b = 0.0;
            std::memcpy(&a, lo.data(), 8u);
            std::memcpy(&b, hi.data(), 8u);
            if (std::isfinite(a) && std::isfinite(b)) {
                mm_float = true;
                min_f = have_mm ? std::min(min_f, a) : a;
                max_f = have_mm ? std::max(max_f, b) : b;
                have_mm = true;
            }
        }
    }
    const double scale = static_cast<double>(num_rgs) / static_cast<double>(sample_count);
    const double scaled_comp = static_cast<double>(comp_bytes) * scale;
    out.compressed_bytes =
        (!std::isfinite(scaled_comp) ||
         scaled_comp >= static_cast<double>(std::numeric_limits<uint64_t>::max()))
            ? std::numeric_limits<uint64_t>::max()
            : static_cast<uint64_t>(scaled_comp);
    out.is_dict_encoded_hint = (dict_rgs * 2u >= sample_count);
    if (saw_nulls && sampled_rows > 0ULL) {
        out.null_ratio = ClampDouble(
            static_cast<double>(sampled_nulls) / static_cast<double>(sampled_rows), 0.0, 1.0);
        out.can_have_null = (sampled_nulls > 0ULL || num_rgs > sample_count);
        out.can_have_no_null = (sampled_nulls < sampled_rows);
    }
    if (have_mm) {
        out.has_min_max = true;
        out.is_floating_min_max = mm_float;
        out.min_i64 = mm_float ? 0 : min_i;
        out.max_i64 = mm_float ? 0 : max_i;
        out.min_f64 = mm_float ? min_f : static_cast<double>(min_i);
        out.max_f64 = mm_float ? max_f : static_cast<double>(max_i);
    }
    out.has_distinct_count = saw_ndv;
    out.distinct_count = saw_ndv ? std::min<uint64_t>(meta->total_row_count, max_ndv)
                                 : DefaultNdvForRows(meta->total_row_count);
    uint64_t pq_dom = 0ULL;
    if (TryResolveHardDomainTypeBound(col_type, pq_dom)) {
        out.has_distinct_count = true;
        out.ndv_trust = DataFeatureTrust::HardDomainBound;
        out.exact_ndv_upper_bound = pq_dom;
        out.distinct_count = std::min<uint64_t>(out.distinct_count > 0ULL ? out.distinct_count : meta->total_row_count, pq_dom);
    } else {
        out.ndv_trust = DataFeatureTrust::UnverifiedEstimate;
    }
    if (col_type.id() == LogicalTypeId::VARCHAR && sampled_rows > sampled_nulls &&
        uncomp_bytes > 0ULL) {
        out.avg_str_len = ClampU32(
            static_cast<uint32_t>(std::min<uint64_t>(4096ULL, uncomp_bytes / (sampled_rows - sampled_nulls))),
            4u, 256u);
        out.max_str_len = std::max<uint32_t>(out.avg_str_len * 2u, 16u);
    }
    return true;
#else
    (void)scan; (void)phys_col; (void)col_type; (void)out;
    return false;
#endif
}

bool HasUncommittedLocalStorage(ClientContext *ctx, DuckTableEntry &dt) {
    if (ctx == nullptr) return false;
    try {
        return LocalStorage::Get(*ctx, dt.catalog).Find(dt.GetStorage());
    } catch (...) {
        return false;
    }
}

bool TryPopulateFromDuckDbBaseStats(ClientContext *ctx,
                                    const ExecNode &scan,
                                    column_t phys_col,
                                    uint64_t est_rows,
                                    ColumnStatSummary &out) {
    if (ctx == nullptr || scan.kind != ExecNodeKind::SEQ_SCAN || !scan.bind_data) return false;
    // Hold BaseStatistics mutably because DuckDB 1.3.0 GetDistinctCount() is non-const.
    unique_ptr<BaseStatistics> bs;
    if (scan.table_function.statistics != nullptr) {
        try {
            bs = scan.table_function.statistics(*ctx, scan.bind_data.get(), phys_col);
        } catch (...) {
            bs.reset();
        }
    } else {
        TableScanBindData *ts = dynamic_cast<TableScanBindData *>(scan.bind_data.get());
        DuckTableEntry *dt = (ts != nullptr) ? dynamic_cast<DuckTableEntry *>(&ts->table) : nullptr;
        if (dt != nullptr && !HasUncommittedLocalStorage(ctx, *dt)) {
            try {
                bs = dt->GetStatistics(*ctx, phys_col);
            } catch (...) {
                bs.reset();
            }
        }
    }
    if (!bs) return false;

    out = ColumnStatSummary();
    out.has_stats = true;
    out.can_have_null = bs->CanHaveNull();
    out.can_have_no_null = bs->CanHaveNoNull();
    out.null_ratio = !out.can_have_no_null ? 1.0 : (!out.can_have_null ? 0.0 : 0.05);

    const StatisticsType stype = BaseStatistics::GetStatsType(bs->GetType());
    if (stype == StatisticsType::NUMERIC_STATS && bs->CanHaveNoNull() &&
        NumericStats::HasMinMax(*bs)) {
        switch (bs->GetType().InternalType()) {
        case PhysicalType::BOOL: SetSignedMinMaxFromBaseStats<bool>(*bs, out); break;
        case PhysicalType::INT8: SetSignedMinMaxFromBaseStats<int8_t>(*bs, out); break;
        case PhysicalType::INT16: SetSignedMinMaxFromBaseStats<int16_t>(*bs, out); break;
        case PhysicalType::INT32: SetSignedMinMaxFromBaseStats<int32_t>(*bs, out); break;
        case PhysicalType::INT64: SetSignedMinMaxFromBaseStats<int64_t>(*bs, out); break;
        case PhysicalType::UINT8: SetSignedMinMaxFromBaseStats<uint8_t>(*bs, out); break;
        case PhysicalType::UINT16: SetSignedMinMaxFromBaseStats<uint16_t>(*bs, out); break;
        case PhysicalType::UINT32: SetSignedMinMaxFromBaseStats<uint32_t>(*bs, out); break;
        case PhysicalType::UINT64: {
            const uint64_t lo = NumericStats::GetMin<uint64_t>(*bs);
            const uint64_t hi = NumericStats::GetMax<uint64_t>(*bs);
            std::memcpy(&out.min_i64, &lo, sizeof(lo));
            std::memcpy(&out.max_i64, &hi, sizeof(hi));
            out.min_f64 = static_cast<double>(lo);
            out.max_f64 = static_cast<double>(hi);
            out.is_unsigned_min_max = true;
            out.has_min_max = true;
            break;
        }
        case PhysicalType::FLOAT:
            out.min_f64 = static_cast<double>(NumericStats::GetMin<float>(*bs));
            out.max_f64 = static_cast<double>(NumericStats::GetMax<float>(*bs));
            out.is_floating_min_max = true;
            out.has_min_max = std::isfinite(out.min_f64) && std::isfinite(out.max_f64);
            break;
        case PhysicalType::DOUBLE:
            out.min_f64 = NumericStats::GetMin<double>(*bs);
            out.max_f64 = NumericStats::GetMax<double>(*bs);
            out.is_floating_min_max = true;
            out.has_min_max = std::isfinite(out.min_f64) && std::isfinite(out.max_f64);
            break;
        case PhysicalType::INT128:
            out.min_f64 = Hugeint::Cast<double>(NumericStats::GetMin<hugeint_t>(*bs));
            out.max_f64 = Hugeint::Cast<double>(NumericStats::GetMax<hugeint_t>(*bs));
            out.is_floating_min_max = true;
            out.has_min_max = std::isfinite(out.min_f64) && std::isfinite(out.max_f64);
            break;
        default:
            break;
        }
    } else if (stype == StatisticsType::STRING_STATS && StringStats::HasMaxStringLength(*bs)) {
        const uint32_t max_len = StringStats::MaxStringLength(*bs);
        out.has_max_str_len = true;
        out.max_str_len = max_len;
        out.avg_str_len = ClampU32(max_len / 2u, 4u, 64u);
    }

    const idx_t raw_ndv = bs->GetDistinctCount();
    if (raw_ndv > 0) {
        out.has_distinct_count = true;
        const uint64_t ndv = static_cast<uint64_t>(raw_ndv);
        out.distinct_count = (est_rows > 0ULL && ndv > est_rows) ? est_rows : ndv;
    } else if (!out.can_have_no_null) {
        out.has_distinct_count = true;
        out.distinct_count = 0ULL;
    } else if (out.has_min_max && !out.is_floating_min_max && !out.is_unsigned_min_max &&
               out.max_i64 >= out.min_i64) {
        const uint64_t diff =
            static_cast<uint64_t>(out.max_i64) - static_cast<uint64_t>(out.min_i64);
        const uint64_t span =
            (diff == std::numeric_limits<uint64_t>::max()) ? diff : (diff + 1ULL);
        out.distinct_count = (est_rows > 0ULL) ? std::min<uint64_t>(est_rows, span) : 0ULL;
    } else {
        out.distinct_count = DefaultNdvForRows(est_rows);
    }
    // DuckDB HLL / BaseStatistics distinct_count guesses are ALWAYS UnverifiedEstimate
    // unless the SQL column type itself carries a hard finite mathematical domain or
    // the exact integer storage zonemap [min, max] span itself proves NDV <= 32768.
    uint64_t duck_dom = 0ULL;
    if (TryResolveHardDomainTypeBound(bs->GetType(), duck_dom)) {
        out.ndv_trust = DataFeatureTrust::HardDomainBound;
        out.exact_ndv_upper_bound = duck_dom;
        out.has_distinct_count = true;
        out.distinct_count = std::min<uint64_t>(
            out.distinct_count > 0ULL ? out.distinct_count : est_rows, duck_dom);
    } else {
        out.ndv_trust = DataFeatureTrust::UnverifiedEstimate;
        if (out.has_min_max && !out.is_floating_min_max) {
            static const uint64_t kExactZonemapNdvCap = 32768ULL;
            const uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
            uint64_t diff = kMaxU64;
            bool valid_range = false;
            if (out.is_unsigned_min_max) {
                uint64_t lo = 0ULL;
                uint64_t hi = 0ULL;
                std::memcpy(&lo, &out.min_i64, sizeof(lo));
                std::memcpy(&hi, &out.max_i64, sizeof(hi));
                if (hi >= lo) {
                    diff = hi - lo;
                    valid_range = true;
                }
            } else if (out.max_i64 >= out.min_i64) {
                diff = static_cast<uint64_t>(out.max_i64) - static_cast<uint64_t>(out.min_i64);
                valid_range = true;
            }
            if (valid_range) {
                const uint64_t span = (diff < kMaxU64) ? (diff + 1ULL) : kMaxU64;
                const uint64_t bound =
                    (span < kMaxU64 && out.can_have_null) ? (span + 1ULL) : span;
                if (bound > 0ULL && bound <= kExactZonemapNdvCap) {
                    out.ndv_trust = DataFeatureTrust::StorageMetadataExact;
                    out.exact_ndv_upper_bound = bound;
                    if (out.distinct_count > bound) {
                        out.distinct_count = bound;
                    }
                }
            }
        }
    }
    return true;
}

const ColumnStatSummary *ResolveExprColStat(const Expression &expr, const ExecNode &child) {
    const Expression *cur = &expr;
    for (int d = 0; d < 4 && cur != nullptr &&
                    cur->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++d) {
        cur = cur->Cast<BoundCastExpression>().child.get();
    }
    if (cur == nullptr || cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return nullptr;
    }
    const BoundColumnRefExpression &ref = cur->Cast<BoundColumnRefExpression>();
    if (ref.depth != 0) return nullptr;
    for (size_t i = 0u; i < child.output_bindings.size() && i < child.est_stats.col_stats.size();
         ++i) {
        if (child.output_bindings[i] == ref.binding) return &child.est_stats.col_stats[i];
    }
    return nullptr;
}

double EstimateRangeCmpSelectivity(ExpressionType cmp_type,
                                   const ColumnStatSummary *col_st,
                                   const Value &const_val,
                                   uint64_t in_rows) {
    const uint64_t ndv = (col_st != nullptr && col_st->distinct_count > 0ULL)
                             ? col_st->distinct_count
                             : std::max<uint64_t>(1ULL, DefaultNdvForRows(in_rows));
    const double eq_sel = ClampDouble(1.0 / static_cast<double>(ndv), 1e-6, 1.0);
    double min_d = 0.0, max_d = 0.0, val_d = 0.0;
    const bool has_bounds = (col_st != nullptr && ExtractColumnMinMaxAsDouble(*col_st, min_d, max_d) &&
                             ExtractNumericValueAsDouble(const_val, val_d));

    if (cmp_type == ExpressionType::COMPARE_EQUAL ||
        cmp_type == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
        return (has_bounds && (val_d < min_d || val_d > max_d)) ? 1e-4 : eq_sel;
    }
    if (cmp_type == ExpressionType::COMPARE_NOTEQUAL ||
        cmp_type == ExpressionType::COMPARE_DISTINCT_FROM) {
        return ClampDouble(1.0 - eq_sel, 1e-4, 1.0);
    }
    if (!has_bounds) return 0.33;
    const double span = max_d - min_d;
    if (!std::isfinite(span)) return 0.33;
    const bool is_lt = (cmp_type == ExpressionType::COMPARE_LESSTHAN ||
                        cmp_type == ExpressionType::COMPARE_LESSTHANOREQUALTO);
    const bool is_gt = (cmp_type == ExpressionType::COMPARE_GREATERTHAN ||
                        cmp_type == ExpressionType::COMPARE_GREATERTHANOREQUALTO);
    if (span <= 0.0) {
        if (cmp_type == ExpressionType::COMPARE_LESSTHAN) return (min_d < val_d) ? 1.0 : 1e-4;
        if (cmp_type == ExpressionType::COMPARE_LESSTHANOREQUALTO) return (min_d <= val_d) ? 1.0 : 1e-4;
        if (cmp_type == ExpressionType::COMPARE_GREATERTHAN) return (max_d > val_d) ? 1.0 : 1e-4;
        if (cmp_type == ExpressionType::COMPARE_GREATERTHANOREQUALTO) return (max_d >= val_d) ? 1.0 : 1e-4;
        return 0.33;
    }
    if (is_lt) return (val_d < min_d) ? 1e-4 : ((val_d >= max_d) ? 1.0 : ClampDouble((val_d - min_d) / span, 1e-4, 1.0));
    if (is_gt) return (val_d > max_d) ? 1e-4 : ((val_d <= min_d) ? 1.0 : ClampDouble((max_d - val_d) / span, 1e-4, 1.0));
    return 0.33;
}

ExpressionType FlipComparisonType(ExpressionType et) {
    if (et == ExpressionType::COMPARE_LESSTHAN) return ExpressionType::COMPARE_GREATERTHAN;
    if (et == ExpressionType::COMPARE_LESSTHANOREQUALTO) return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    if (et == ExpressionType::COMPARE_GREATERTHAN) return ExpressionType::COMPARE_LESSTHAN;
    if (et == ExpressionType::COMPARE_GREATERTHANOREQUALTO) return ExpressionType::COMPARE_LESSTHANOREQUALTO;
    return et;
}

double EstimateNullSelectivity(const ColumnStatSummary *cs, bool is_null_pred) {
    double null_s = 0.05;
    if (cs != nullptr) {
        null_s = !cs->can_have_null ? 1e-4 : (!cs->can_have_no_null ? 1.0 : ClampDouble(cs->null_ratio, 1e-4, 1.0));
    }
    return is_null_pred ? null_s : ClampDouble(1.0 - null_s, 1e-4, 1.0);
}

double EstimateTableFilterSelectivity(const TableFilter &tf,
                                      const ColumnStatSummary *col_st,
                                      uint64_t in_rows,
                                      int depth) {
    if (depth > 16) return 0.5;
    switch (tf.filter_type) {
    case TableFilterType::CONSTANT_COMPARISON: {
        const ConstantFilter &cf = tf.Cast<ConstantFilter>();
        return EstimateRangeCmpSelectivity(cf.comparison_type, col_st, cf.constant, in_rows);
    }
    case TableFilterType::IS_NULL: return EstimateNullSelectivity(col_st, true);
    case TableFilterType::IS_NOT_NULL: return EstimateNullSelectivity(col_st, false);
    case TableFilterType::IN_FILTER: {
        const double k = static_cast<double>(tf.Cast<InFilter>().values.size());
        return (col_st != nullptr && col_st->distinct_count > 0ULL)
                   ? ClampDouble(k / static_cast<double>(col_st->distinct_count), 1e-4, 1.0)
                   : ClampDouble(k * 0.05, 0.01, 0.85);
    }
    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &af = tf.Cast<ConjunctionAndFilter>();
        double prod = 1.0;
        for (size_t i = 0u; i < af.child_filters.size(); ++i) {
            if (af.child_filters[i]) prod *= EstimateTableFilterSelectivity(*af.child_filters[i], col_st, in_rows, depth + 1);
        }
        return ClampDouble(prod, 1e-6, 1.0);
    }
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionOrFilter &of = tf.Cast<ConjunctionOrFilter>();
        double miss = 1.0;
        for (size_t i = 0u; i < of.child_filters.size(); ++i) {
            if (of.child_filters[i]) {
                miss *= (1.0 - ClampDouble(EstimateTableFilterSelectivity(*of.child_filters[i], col_st, in_rows, depth + 1), 0.0, 1.0));
            }
        }
        return ClampDouble(1.0 - miss, 1e-6, 1.0);
    }
    case TableFilterType::OPTIONAL_FILTER: {
        const OptionalFilter &opt = tf.Cast<OptionalFilter>();
        return opt.child_filter ? EstimateTableFilterSelectivity(*opt.child_filter, col_st, in_rows, depth + 1) : 1.0;
    }
    default:
        return 0.5;
    }
}

double EstimateFilterExprSelectivity(const Expression &expr, const ExecNode &child, int depth) {
    if (depth > 32) return 0.25;
    const uint64_t in_rows = child.est_stats.est_rows;
    const ExpressionClass cls = expr.GetExpressionClass();

    if (cls == ExpressionClass::BOUND_CONSTANT) {
        const Value &v = expr.Cast<BoundConstantExpression>().value;
        if (v.IsNull()) return 0.0;
        return (v.type().id() == LogicalTypeId::BOOLEAN) ? (BooleanValue::Get(v) ? 1.0 : 0.0) : 1.0;
    }
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        const bool is_and = (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND);
        double acc = 1.0;
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (!conj.children[i]) continue;
            const double s = EstimateFilterExprSelectivity(*conj.children[i], child, depth + 1);
            acc *= is_and ? s : (1.0 - ClampDouble(s, 0.0, 1.0));
        }
        return ClampDouble(is_and ? acc : (1.0 - acc), 1e-6, 1.0);
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_NOT && op.children.size() == 1u && op.children[0]) {
            return ClampDouble(1.0 - EstimateFilterExprSelectivity(*op.children[0], child, depth + 1), 1e-4, 1.0);
        }
        if ((et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
            op.children.size() == 1u && op.children[0]) {
            return EstimateNullSelectivity(ResolveExprColStat(*op.children[0], child),
                                           et == ExpressionType::OPERATOR_IS_NULL);
        }
        if ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) &&
            op.children.size() >= 2u && op.children[0]) {
            const ColumnStatSummary *cs = ResolveExprColStat(*op.children[0], child);
            const double k = static_cast<double>(op.children.size() - 1u);
            const double in_sel = (cs != nullptr && cs->distinct_count > 0ULL)
                                      ? ClampDouble(k / static_cast<double>(cs->distinct_count), 1e-4, 1.0)
                                      : ClampDouble(k * 0.05, 0.01, 0.85);
            return (et == ExpressionType::COMPARE_IN) ? in_sel : ClampDouble(1.0 - in_sel, 1e-4, 1.0);
        }
        return 0.25;
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) return 0.25;
        const ExpressionType et = cmp.GetExpressionType();
        if (cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            return EstimateRangeCmpSelectivity(et, ResolveExprColStat(*cmp.left, child),
                                               cmp.right->Cast<BoundConstantExpression>().value, in_rows);
        }
        if (cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            return EstimateRangeCmpSelectivity(FlipComparisonType(et), ResolveExprColStat(*cmp.right, child),
                                               cmp.left->Cast<BoundConstantExpression>().value, in_rows);
        }
        if (et == ExpressionType::COMPARE_EQUAL || et == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            const ColumnStatSummary *ls = ResolveExprColStat(*cmp.left, child);
            const ColumnStatSummary *rs = ResolveExprColStat(*cmp.right, child);
            const uint64_t def = std::max<uint64_t>(1ULL, DefaultNdvForRows(in_rows));
            const uint64_t lndv = (ls != nullptr && ls->distinct_count > 0ULL) ? ls->distinct_count : def;
            const uint64_t rndv = (rs != nullptr && rs->distinct_count > 0ULL) ? rs->distinct_count : def;
            return ClampDouble(1.0 / static_cast<double>(std::max<uint64_t>(lndv, rndv)), 1e-6, 1.0);
        }
        return (et == ExpressionType::COMPARE_NOTEQUAL || et == ExpressionType::COMPARE_DISTINCT_FROM) ? 0.9 : 0.33;
    }
    if (cls == ExpressionClass::BOUND_BETWEEN) {
        const BoundBetweenExpression &btw = expr.Cast<BoundBetweenExpression>();
        if (btw.input && btw.lower && btw.upper &&
            btw.lower->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            btw.upper->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const ColumnStatSummary *cs = ResolveExprColStat(*btw.input, child);
            double min_d = 0.0, max_d = 0.0, lo_d = 0.0, hi_d = 0.0;
            if (cs != nullptr && ExtractColumnMinMaxAsDouble(*cs, min_d, max_d) &&
                ExtractNumericValueAsDouble(btw.lower->Cast<BoundConstantExpression>().value, lo_d) &&
                ExtractNumericValueAsDouble(btw.upper->Cast<BoundConstantExpression>().value, hi_d)) {
                if (hi_d < lo_d || hi_d < min_d || lo_d > max_d) return 1e-4;
                const double span = max_d - min_d;
                if (!std::isfinite(span)) return 0.25;
                if (span <= 0.0) return 1.0;
                const double overlap = std::min(max_d, hi_d) - std::max(min_d, lo_d);
                return std::isfinite(overlap) ? ClampDouble(overlap / span, 1e-4, 1.0) : 0.25;
            }
        }
        return 0.25;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const std::string cname = CanonicalFuncName(expr.Cast<BoundFunctionExpression>());
        if (cname == "prefix" || cname == "regexp_matches" || cname == "regexp_full_match") return 0.08;
        if (cname == "~~" || cname == "like_escape" || cname == "like") return 0.10;
        if (cname == "~~*" || cname == "ilike_escape" || cname == "ilike" ||
            cname == "suffix" || cname == "contains") return 0.12;
        if (cname == "!~~" || cname == "not_like_escape" ||
            cname == "!~~*" || cname == "not_ilike_escape") return 0.88;
    }
    return 0.25;
}

// A cache hit is eligible for BuildSideMeasured. Stop at an input whose
// semantics we cannot identify cheaply, including opaque bound configuration.
bool HashExpressionFingerprint(uint64_t &h, const Expression &expr, int depth) {
    if (depth > 16 || expr.return_type.id() == LogicalTypeId::TIMESTAMP_TZ) return false;
    FnvMixU64(h, static_cast<uint64_t>(expr.GetExpressionClass()));
    FnvMixU64(h, static_cast<uint64_t>(expr.GetExpressionType()));
    FnvMixU64(h, static_cast<uint64_t>(expr.return_type.id()));
    if (expr.return_type.id() == LogicalTypeId::DECIMAL || expr.return_type.IsNested())
        FnvMixString(h, expr.return_type.ToString());
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_FUNCTION: {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.function.stability != FunctionStability::CONSISTENT || fn.bind_info) return false;
        FnvMixString(h, CanonicalFuncName(fn));
        break;
    }
    case ExpressionClass::BOUND_AGGREGATE: {
        const auto &ba = expr.Cast<BoundAggregateExpression>();
        if (ba.function.stability != FunctionStability::CONSISTENT || ba.bind_info) return false;
        FnvMixString(h, CanonicalFuncName(ba));
        FnvMixU64(h, ba.IsDistinct());
        FnvMixU64(h, ba.children.size());
        FnvMixU64(h, ba.filter ? 1ULL : 0ULL);
        if (ba.order_bys) {
            for (const auto &order : ba.order_bys->orders) {
                FnvMixU64(h, static_cast<uint64_t>(order.type));
                FnvMixU64(h, static_cast<uint64_t>(order.null_order));
            }
        }
        break;
    }
    case ExpressionClass::BOUND_CONSTANT: {
        const Value &v = expr.Cast<BoundConstantExpression>().value;
        FnvMixU64(h, v.IsNull());
        if (!v.IsNull()) {
            if (v.type().IsNested()) return false;
            FnvMixString(h, v.ToString());
        }
        return true;
    }
    case ExpressionClass::BOUND_COLUMN_REF: {
        const auto &ref = expr.Cast<BoundColumnRefExpression>();
        FnvMixU64(h, ref.binding.table_index);
        FnvMixU64(h, ref.binding.column_index);
        FnvMixU64(h, ref.depth);
        return true;
    }
    case ExpressionClass::BOUND_REF:
        FnvMixU64(h, expr.Cast<BoundReferenceExpression>().index);
        return true;
    case ExpressionClass::BOUND_BETWEEN: {
        const auto &b = expr.Cast<BoundBetweenExpression>();
        FnvMixU64(h, b.lower_inclusive);
        FnvMixU64(h, b.upper_inclusive);
        break;
    }
    case ExpressionClass::BOUND_CAST:
        FnvMixU64(h, expr.Cast<BoundCastExpression>().try_cast);
        break;
    case ExpressionClass::BOUND_CASE:
    case ExpressionClass::BOUND_COMPARISON:
    case ExpressionClass::BOUND_CONJUNCTION:
    case ExpressionClass::BOUND_OPERATOR:
        break;
    default:
        return false;
    }
    bool ok = true;
    size_t n = 0;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok) ok = HashExpressionFingerprint(h, child, depth + 1);
        ++n;
    });
    FnvMixU64(h, n);
    return ok;
}

bool HashTableFilterFingerprint(uint64_t &h, const TableFilter &tf, int depth) {
    if (depth > 16) return false;
    FnvMixU64(h, static_cast<uint64_t>(tf.filter_type));
    switch (tf.filter_type) {
    case TableFilterType::CONSTANT_COMPARISON: {
        const ConstantFilter &cf = tf.Cast<ConstantFilter>();
        FnvMixU64(h, static_cast<uint64_t>(cf.comparison_type));
        FnvMixU64(h, cf.constant.IsNull() ? 1ULL : 0ULL);
        FnvMixU64(h, static_cast<uint64_t>(cf.constant.type().id()));
        if (!cf.constant.IsNull()) {
            FnvMixString(h, cf.constant.ToString());
        }
        break;
    }
    case TableFilterType::IN_FILTER: {
        const InFilter &inf = tf.Cast<InFilter>();
        FnvMixU64(h, static_cast<uint64_t>(inf.values.size()));
        for (size_t i = 0u; i < inf.values.size(); ++i) {
            FnvMixU64(h, inf.values[i].IsNull() ? 1ULL : 0ULL);
            FnvMixU64(h, static_cast<uint64_t>(inf.values[i].type().id()));
            if (!inf.values[i].IsNull()) {
                FnvMixString(h, inf.values[i].ToString());
            }
        }
        break;
    }
    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &af = tf.Cast<ConjunctionAndFilter>();
        FnvMixU64(h, static_cast<uint64_t>(af.child_filters.size()));
        for (size_t i = 0u; i < af.child_filters.size(); ++i) {
            if (!af.child_filters[i] || !HashTableFilterFingerprint(h, *af.child_filters[i], depth + 1)) return false;
        }
        break;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionOrFilter &of = tf.Cast<ConjunctionOrFilter>();
        FnvMixU64(h, static_cast<uint64_t>(of.child_filters.size()));
        for (size_t i = 0u; i < of.child_filters.size(); ++i) {
            if (!of.child_filters[i] || !HashTableFilterFingerprint(h, *of.child_filters[i], depth + 1)) return false;
        }
        break;
    }
    case TableFilterType::OPTIONAL_FILTER: {
        const OptionalFilter &opt = tf.Cast<OptionalFilter>();
        return opt.child_filter && HashTableFilterFingerprint(h, *opt.child_filter, depth + 1);
    }
    case TableFilterType::IS_NULL:
    case TableFilterType::IS_NOT_NULL:
        break;
    default:
        return false;
    }
    return true;
}

uint64_t ComputeNodeStageFingerprint(const ExecNode &node, uint64_t table_hash) {
    // Zero propagates through parents. Chunk payloads have no cheap content
    // identity and a correlated/CTE scan depends on state outside this subtree.
    if (node.kind == ExecNodeKind::CHUNK_GET || node.kind == ExecNodeKind::CTE_REF ||
        node.kind == ExecNodeKind::DELIM_GET || node.kind == ExecNodeKind::DELIM_JOIN) return 0ULL;
    uint64_t h = kFnvOffsetBasis;
    FnvMixU64(h, static_cast<uint64_t>(node.kind));
    FnvMixU64(h, static_cast<uint64_t>(node.original_type));
    FnvMixU64(h, table_hash);
    if (node.kind == ExecNodeKind::SEQ_SCAN || node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        const vector<ColumnIndex> &cids =
            (node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN && !node.direct_storage.column_ids.empty())
                ? node.direct_storage.column_ids
                : node.column_ids;
        FnvMixU64(h, static_cast<uint64_t>(cids.size()));
        for (size_t i = 0u; i < cids.size(); ++i) {
            const uint64_t flags = (cids[i].IsRowIdColumn() ? 1ULL : 0ULL) |
                                   (cids[i].IsVirtualColumn() ? 2ULL : 0ULL) |
                                   (cids[i].IsEmptyColumn() ? 4ULL : 0ULL);
            FnvMixU64(h, flags);
            FnvMixU64(h, static_cast<uint64_t>(cids[i].GetPrimaryIndex()));
        }
        const vector<idx_t> &pids =
            (node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN && !node.direct_storage.projection_ids.empty())
                ? node.direct_storage.projection_ids
                : node.projection_ids;
        FnvMixU64(h, static_cast<uint64_t>(pids.size()));
        for (size_t i = 0u; i < pids.size(); ++i) {
            FnvMixU64(h, static_cast<uint64_t>(pids[i]));
        }
        const TableFilterSet *tfs =
            (node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN && node.direct_storage.table_filters)
                ? node.direct_storage.table_filters.get()
                : node.table_filters.get();
        if (tfs != nullptr) {
            FnvMixU64(h, static_cast<uint64_t>(tfs->filters.size()));
            for (map<idx_t, unique_ptr<TableFilter>>::const_iterator it = tfs->filters.begin();
                 it != tfs->filters.end(); ++it) {
                FnvMixU64(h, static_cast<uint64_t>(it->first));
                if (!it->second || !HashTableFilterFingerprint(h, *it->second, 0)) return 0ULL;
            }
        } else {
            FnvMixU64(h, 0ULL);
        }
    }
    FnvMixU64(h, static_cast<uint64_t>(node.projection_map.size()));
    for (size_t i = 0u; i < node.projection_map.size(); ++i) {
        FnvMixU64(h, static_cast<uint64_t>(node.projection_map[i]));
    }
    FnvMixU64(h, static_cast<uint64_t>(node.output_types.size()));
    for (size_t i = 0u; i < node.output_types.size(); ++i) {
        FnvMixU64(h, static_cast<uint64_t>(node.output_types[i].id()));
    }
    FnvMixU64(h, node.children.size());
    for (const auto &child : node.children) {
        if (!child || !child->est_stats.stage_fingerprint) return 0ULL;
        FnvMixU64(h, child->est_stats.stage_fingerprint);
    }
    auto hash_exprs = [&](const vector<unique_ptr<Expression>> &items) {
        FnvMixU64(h, items.size());
        for (const auto &e : items) if (!e || !HashExpressionFingerprint(h, *e, 0)) return false;
        return true;
    };
    if (!hash_exprs(node.groups) || !hash_exprs(node.expressions)) return 0ULL;
    FnvMixU64(h, node.expression_rows.size());
    for (const auto &row : node.expression_rows) if (!hash_exprs(row)) return 0ULL;
    FnvMixU64(h, node.orders.size());
    for (const auto &order : node.orders) {
        FnvMixU64(h, static_cast<uint64_t>(order.type));
        FnvMixU64(h, static_cast<uint64_t>(order.null_order));
        if (!order.expression || !HashExpressionFingerprint(h, *order.expression, 0)) return 0ULL;
    }
    FnvMixU64(h, node.join_conditions.size());
    for (const auto &cond : node.join_conditions) {
        FnvMixU64(h, static_cast<uint64_t>(cond.comparison));
        if (!cond.left || !cond.right || !HashExpressionFingerprint(h, *cond.left, 0) ||
            !HashExpressionFingerprint(h, *cond.right, 0)) return 0ULL;
    }
    FnvMixU64(h, node.join_predicate ? 1ULL : 0ULL);
    if (node.join_predicate && !HashExpressionFingerprint(h, *node.join_predicate, 0)) return 0ULL;
    for (const auto *map : {&node.left_projection_map, &node.right_projection_map}) {
        FnvMixU64(h, map->size());
        for (idx_t col : *map) FnvMixU64(h, col);
    }
    if (node.kind == ExecNodeKind::COMPARISON_JOIN || node.kind == ExecNodeKind::ANY_JOIN ||
        node.kind == ExecNodeKind::DELIM_JOIN || node.kind == ExecNodeKind::ASOF_JOIN) {
        FnvMixU64(h, static_cast<uint64_t>(node.join_type));
    }
    if (node.kind == ExecNodeKind::LIMIT || node.kind == ExecNodeKind::TOP_N) {
        FnvMixU64(h, node.has_limit ? static_cast<uint64_t>(node.limit_val) : 0ULL);
        FnvMixU64(h, node.has_offset ? static_cast<uint64_t>(node.offset_val) : 0ULL);
    }
    if (node.kind == ExecNodeKind::SET_OP) FnvMixU64(h, node.setop_all ? 1ULL : 0ULL);
    FnvMixU64(h, node.grouping_sets.size());
    for (const auto &keys : node.grouping_sets) {
        FnvMixU64(h, keys.size());
        for (idx_t key : keys) FnvMixU64(h, key);
    }
    FnvMixU64(h, node.grouping_functions.size());
    for (const auto &keys : node.grouping_functions) {
        FnvMixU64(h, keys.size());
        for (idx_t key : keys) FnvMixU64(h, key);
    }
    return (h == 0ULL) ? 1ULL : h;
}

uint64_t CombineGroupKeyNdvs(const std::vector<uint64_t> &key_ndvs, uint64_t in_rows) {
    if (in_rows == 0ULL) return 0ULL;
    if (key_ndvs.empty()) return 1ULL;
    std::vector<uint64_t> sorted = key_ndvs;
    std::sort(sorted.begin(), sorted.end(), std::greater<uint64_t>());
    double est = static_cast<double>(std::max<uint64_t>(1ULL, sorted[0]));
    double weight = 0.75;
    for (size_t i = 1u; i < sorted.size(); ++i) {
        est *= std::pow(static_cast<double>(std::max<uint64_t>(1ULL, sorted[i])), weight);
        weight *= 0.5;
        if (!std::isfinite(est) || est >= static_cast<double>(in_rows)) return in_rows;
    }
    if (!std::isfinite(est) || est >= static_cast<double>(in_rows)) return in_rows;
    return std::min<uint64_t>(in_rows, static_cast<uint64_t>(std::max(1.0, est + 0.5)));
}

uint64_t EstimateExprNdv(const Expression &expr, const ExecNode &child, uint64_t in_rows) {
    if (in_rows == 0ULL) return 0ULL;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        return expr.Cast<BoundConstantExpression>().value.IsNull() ? 0ULL : 1ULL;
    }
    const ColumnStatSummary *cs = ResolveExprColStat(expr, child);
    if (cs != nullptr && cs->distinct_count > 0ULL) return std::min<uint64_t>(in_rows, cs->distinct_count);
    return (expr.return_type.id() == LogicalTypeId::BOOLEAN)
               ? std::min<uint64_t>(in_rows, 2ULL)
               : DefaultNdvForRows(in_rows);
}

void PropagateJoinStats(const ExecNode &node, EstimatedNodeStats &st) {
    if (node.children.size() < 2u || !node.children[0] || !node.children[1]) return;
    const ExecNode &lhs = *node.children[0];
    const ExecNode &rhs = *node.children[1];
    const uint64_t l_rows = lhs.est_stats.est_rows;
    const uint64_t r_rows = rhs.est_stats.est_rows;

    uint64_t inner_rows = 0ULL;
    uint64_t ndv_l = std::max<uint64_t>(1ULL, DefaultNdvForRows(l_rows));
    uint64_t ndv_r = std::max<uint64_t>(1ULL, DefaultNdvForRows(r_rows));
    if (node.kind == ExecNodeKind::ASOF_JOIN) {
        inner_rows = (l_rows == 0ULL || r_rows == 0ULL) ? 0ULL : std::min<uint64_t>(l_rows, r_rows);
        ndv_l = std::max<uint64_t>(1ULL, l_rows);
        ndv_r = std::max<uint64_t>(1ULL, r_rows);
    } else if (l_rows > 0ULL && r_rows > 0ULL) {
        std::vector<uint64_t> l_ndvs, r_ndvs;
        for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
            const ExecJoinCondSpec &jc = node.join_conditions[i];
            if (jc.comparison == ExpressionType::COMPARE_EQUAL ||
                jc.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
                if (jc.left) l_ndvs.push_back(EstimateExprNdv(*jc.left, lhs, l_rows));
                if (jc.right) r_ndvs.push_back(EstimateExprNdv(*jc.right, rhs, r_rows));
            }
        }
        const uint64_t cap = ClampRows(SaturatingMul(l_rows, r_rows));
        if (!l_ndvs.empty() && !r_ndvs.empty()) {
            ndv_l = std::max<uint64_t>(1ULL, CombineGroupKeyNdvs(l_ndvs, l_rows));
            ndv_r = std::max<uint64_t>(1ULL, CombineGroupKeyNdvs(r_ndvs, r_rows));
            const double raw = (static_cast<double>(l_rows) * static_cast<double>(r_rows)) /
                               static_cast<double>(std::max<uint64_t>(ndv_l, ndv_r));
            if (!std::isfinite(raw) || raw >= static_cast<double>(cap)) {
                inner_rows = cap;
            } else if (raw < 1.0) {
                inner_rows = 1ULL;
            } else {
                inner_rows = std::min<uint64_t>(cap, ClampRows(static_cast<uint64_t>(raw + 0.5)));
            }
        } else {
            inner_rows = ScaleRowsBySelectivity(cap, 0.20);
        }
        if (node.join_predicate && inner_rows > 0ULL) {
            inner_rows = ScaleRowsBySelectivity(inner_rows, 0.50);
        }
    }

    const uint64_t semi = (l_rows == 0ULL || r_rows == 0ULL) ? 0ULL
                              : std::min<uint64_t>(l_rows, ScaleRowsBySelectivity(l_rows, ClampDouble(
                                    static_cast<double>(ndv_r) / static_cast<double>(ndv_l), 0.01, 1.0)));
    const uint64_t rsemi = (l_rows == 0ULL || r_rows == 0ULL) ? 0ULL
                               : std::min<uint64_t>(r_rows, ScaleRowsBySelectivity(r_rows, ClampDouble(
                                     static_cast<double>(ndv_l) / static_cast<double>(ndv_r), 0.01, 1.0)));
    switch (node.join_type) {
    case JoinType::INNER: st.est_rows = inner_rows; break;
    case JoinType::LEFT: st.est_rows = std::max<uint64_t>(l_rows, inner_rows); break;
    case JoinType::RIGHT: st.est_rows = std::max<uint64_t>(r_rows, inner_rows); break;
    case JoinType::OUTER: st.est_rows = ClampRows(std::max<uint64_t>(inner_rows, std::max<uint64_t>(l_rows, r_rows))); break;
    case JoinType::SEMI: st.est_rows = semi; break;
    case JoinType::ANTI: st.est_rows = (l_rows >= semi) ? (l_rows - semi) : 0ULL; break;
    case JoinType::RIGHT_SEMI: st.est_rows = rsemi; break;
    case JoinType::RIGHT_ANTI: st.est_rows = (r_rows >= rsemi) ? (r_rows - rsemi) : 0ULL; break;
    default: st.est_rows = l_rows; break;
    }
    st.est_ndv = (st.est_rows == 0ULL) ? 0ULL
                     : std::max<uint64_t>(1ULL, std::min<uint64_t>(st.est_rows, std::max(ndv_l, ndv_r)));

    st.col_stats.reserve(node.output_types.size());
    const bool left_nullable_outer =
        (node.join_type == JoinType::RIGHT || node.join_type == JoinType::OUTER);
    const bool right_nullable_outer =
        (node.join_type == JoinType::LEFT || node.join_type == JoinType::OUTER ||
         node.join_type == JoinType::SINGLE);
    if (node.join_type != JoinType::RIGHT_SEMI && node.join_type != JoinType::RIGHT_ANTI) {
        AppendJoinSideColStats(lhs, node.left_projection_map, left_nullable_outer, st.col_stats);
    }
    if (node.join_type != JoinType::SEMI && node.join_type != JoinType::ANTI &&
        node.join_type != JoinType::MARK) {
        AppendJoinSideColStats(rhs, node.right_projection_map, right_nullable_outer, st.col_stats);
    }
    if (node.join_type == JoinType::MARK) {
        st.col_stats.push_back(MakeDefaultColumnStat(LogicalType::BOOLEAN, st.est_rows));
    }
    while (st.col_stats.size() < node.output_types.size()) {
        st.col_stats.push_back(MakeDefaultColumnStat(node.output_types[st.col_stats.size()], st.est_rows));
    }
    if (st.col_stats.size() > node.output_types.size()) st.col_stats.resize(node.output_types.size());
}

void PropagateStatsPostOrder(ClientContext *ctx,
                             ExecNode &node,
                             const ColumnStatsProvider &provider,
                             const RuntimeStatsCache &rt_cache,
                             int depth) {
    if (depth > kMaxStatsDfsDepth) return;
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) PropagateStatsPostOrder(ctx, *node.children[c], provider, rt_cache, depth + 1);
    }

    const uint64_t pre_table_hash = node.est_stats.source_table_hash;
    const uint64_t pre_epoch = node.est_stats.source_committed_epoch;
    const bool pre_populated = node.est_stats.populated;
    const DataFeatureTrust pre_row_trust = node.est_stats.row_count_trust;
    const uint64_t pre_exact_row_ub = node.est_stats.exact_row_upper_bound;
    EstimatedNodeStats st;
    uint64_t table_hash = 0ULL;
    uint64_t committed_epoch = 0ULL;

    if (node.kind == ExecNodeKind::SEQ_SCAN || node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        provider.ResolveScanIdentity(ctx, node, table_hash, committed_epoch);
        if (table_hash == 0ULL && pre_table_hash != 0ULL && !ActiveScanBindData(node)) {
            table_hash = pre_table_hash;
            committed_epoch = pre_epoch;
        }
    } else if (!node.children.empty()) {
        bool any_unidentified_child = false;
        for (size_t c = 0u; c < node.children.size(); ++c) {
            if (!node.children[c]) continue;
            const uint64_t ch_th = node.children[c]->est_stats.source_table_hash;
            const uint64_t ch_ep = node.children[c]->est_stats.source_committed_epoch;
            if (ch_th == 0ULL && ch_ep == 0ULL &&
                node.children[c]->est_stats.row_count_trust ==
                    DataFeatureTrust::UnverifiedEstimate) {
                any_unidentified_child = true;
            }
            if (table_hash == 0ULL) {
                table_hash = ch_th;
                committed_epoch = ch_ep;
            } else if (ch_th != 0ULL) {
                FnvMixU64(table_hash, ch_th);
                FnvMixU64(committed_epoch, ch_ep);
            }
        }
        if (any_unidentified_child) {
            table_hash = 0ULL;
            committed_epoch = 0ULL;
        }
    } else {
        table_hash = pre_table_hash;
        committed_epoch = pre_epoch;
    }

    st.source_table_hash = table_hash;
    st.source_committed_epoch = committed_epoch;
    st.stage_fingerprint = ComputeNodeStageFingerprint(node, table_hash);

    switch (node.kind) {
    case ExecNodeKind::EMPTY_RESULT:
        st.est_rows = 0ULL;
        st.est_ndv = 0ULL;
        st.row_count_trust = DataFeatureTrust::HardDomainBound;
        st.exact_row_upper_bound = 0ULL;
        FillDefaultColStats(st.col_stats, node.output_types, 0ULL);
        break;
    case ExecNodeKind::DUMMY_SCAN:
        st.est_rows = 1ULL;
        st.est_ndv = 1ULL;
        st.row_count_trust = DataFeatureTrust::HardDomainBound;
        st.exact_row_upper_bound = 1ULL;
        FillDefaultColStats(st.col_stats, node.output_types, 1ULL);
        break;
    case ExecNodeKind::CHUNK_GET:
        st.est_rows = ClampRows(node.inline_collection
                                    ? static_cast<uint64_t>(node.inline_collection->Count())
                                    : (node.has_estimated_cardinality ? node.estimated_cardinality : 1ULL));
        st.est_ndv = st.est_rows;
        if (node.inline_collection) {
            st.row_count_trust = DataFeatureTrust::StorageMetadataExact;
            st.exact_row_upper_bound = st.est_rows;
        }
        FillDefaultColStats(st.col_stats, node.output_types, st.est_rows);
        break;
    case ExecNodeKind::EXPRESSION_GET:
        st.est_rows = ClampRows(std::max<uint64_t>(1ULL, static_cast<uint64_t>(node.expression_rows.size())));
        st.est_ndv = st.est_rows;
        st.row_count_trust = DataFeatureTrust::HardDomainBound;
        st.exact_row_upper_bound = st.est_rows;
        FillDefaultColStats(st.col_stats, node.output_types, st.est_rows);
        break;
    case ExecNodeKind::DELIM_GET:
    case ExecNodeKind::CTE_REF:
        st.est_rows = ClampRows(node.has_estimated_cardinality ? node.estimated_cardinality : 1024ULL);
        st.est_ndv = DefaultNdvForRows(st.est_rows);
        FillDefaultColStats(st.col_stats, node.output_types, st.est_rows);
        break;
    case ExecNodeKind::SEQ_SCAN:
    case ExecNodeKind::DIRECT_STORAGE_SCAN: {
        uint64_t exact_scan_rows = 0ULL;
        const bool has_exact_rows = provider.HasExactScanRowCount(ctx, node, exact_scan_rows);
        const uint64_t base_rows =
            ClampRows(has_exact_rows ? exact_scan_rows : provider.EstimateScanRowCount(ctx, node));
        if (has_exact_rows) {
            st.row_count_trust = DataFeatureTrust::StorageMetadataExact;
            st.exact_row_upper_bound = base_rows;
        } else if (!ActiveScanBindData(node) && pre_populated && pre_row_trust != DataFeatureTrust::UnverifiedEstimate) {
            st.row_count_trust = pre_row_trust;
            st.exact_row_upper_bound = (pre_exact_row_ub > 0ULL) ? pre_exact_row_ub : base_rows;
        }
        st.col_stats.resize(node.output_types.size());
        for (size_t i = 0u; i < node.output_types.size(); ++i) {
            if (!provider.QueryScanColumnStats(ctx, node, i, st.col_stats[i]) &&
                !ActiveScanBindData(node) && pre_populated && i < node.est_stats.col_stats.size() &&
                node.est_stats.col_stats[i].has_stats) {
                st.col_stats[i] = node.est_stats.col_stats[i];
            }
        }
        double sel = 1.0;
        const TableFilterSet *tfs =
            (node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN && node.direct_storage.table_filters)
                ? node.direct_storage.table_filters.get()
                : node.table_filters.get();
        if (tfs != nullptr) {
            const bool is_direct = (node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN);
            for (map<idx_t, unique_ptr<TableFilter>>::const_iterator it = tfs->filters.begin();
                 it != tfs->filters.end(); ++it) {
                if (!it->second) continue;
                const idx_t filter_key = it->first;
                const ColumnStatSummary *cs = nullptr;
                ColumnStatSummary unprojected_stat;
                if (is_direct) {
                    // DIRECT_STORAGE_SCAN table_filters are keyed directly by physical column index.
                    const column_t target_phys = static_cast<column_t>(filter_key);
                    for (size_t out_i = 0u; out_i < st.col_stats.size(); ++out_i) {
                        column_t out_phys = 0u;
                        if (ResolveScanPhysicalCol(node, out_i, out_phys) &&
                            out_phys == target_phys) {
                            cs = &st.col_stats[out_i];
                            break;
                        }
                    }
                    if (cs == nullptr) {
                        const LogicalType ftype =
                            (filter_key < node.direct_storage.returned_types.size())
                                ? node.direct_storage.returned_types[filter_key]
                                : LogicalType::SQLNULL;
                        provider.QueryScanPhysicalColumnStats(
                            ctx, node, target_phys, ftype, unprojected_stat);
                        cs = &unprojected_stat;
                    }
                } else {
                    // SEQ_SCAN table_filters are keyed by rel_col index into node.column_ids.
                    if (!node.projection_ids.empty()) {
                        for (size_t out_i = 0u;
                             out_i < node.projection_ids.size() && out_i < st.col_stats.size();
                             ++out_i) {
                            if (node.projection_ids[out_i] == filter_key) {
                                cs = &st.col_stats[out_i];
                                break;
                            }
                        }
                    } else if (filter_key < st.col_stats.size()) {
                        cs = &st.col_stats[filter_key];
                    }
                    if (cs == nullptr && filter_key < node.column_ids.size()) {
                        const ColumnIndex &cid = node.column_ids[filter_key];
                        if (!cid.IsRowIdColumn() && !cid.IsVirtualColumn() &&
                            !cid.IsEmptyColumn()) {
                            const column_t phys_col = cid.GetPrimaryIndex();
                            const LogicalType ftype =
                                (phys_col < node.scan_returned_types.size())
                                    ? node.scan_returned_types[phys_col]
                                    : LogicalType::SQLNULL;
                            provider.QueryScanPhysicalColumnStats(
                                ctx, node, phys_col, ftype, unprojected_stat);
                            cs = &unprojected_stat;
                        }
                    }
                }
                sel *= EstimateTableFilterSelectivity(*it->second, cs, base_rows, 0);
            }
            sel = ClampDouble(sel, 1e-6, 1.0);
        }
        st.est_rows = ScaleRowsBySelectivity(base_rows, sel);
        if (sel < 1.0) {
            for (size_t i = 0u; i < st.col_stats.size(); ++i) {
                if (st.col_stats[i].exact_ndv_upper_bound == 0ULL &&
                    (st.col_stats[i].ndv_trust == DataFeatureTrust::HardDomainBound ||
                     st.col_stats[i].ndv_trust == DataFeatureTrust::StorageMetadataExact) &&
                    st.col_stats[i].has_distinct_count && st.col_stats[i].distinct_count > 0ULL) {
                    st.col_stats[i].exact_ndv_upper_bound = st.col_stats[i].distinct_count;
                }
                st.col_stats[i].distinct_count = ScaleNdvYao(st.col_stats[i].distinct_count, base_rows, st.est_rows);
            }
        }
        st.est_ndv = MaxColNdvOrRows(st.col_stats, st.est_rows);
        break;
    }
    case ExecNodeKind::FILTER: {
        if (node.children.empty() || !node.children[0]) break;
        const ExecNode &child = *node.children[0];
        double sel = 1.0;
        for (size_t e = 0u; e < node.expressions.size(); ++e) {
            if (node.expressions[e]) sel *= EstimateFilterExprSelectivity(*node.expressions[e], child, 0);
        }
        st.est_rows = ScaleRowsBySelectivity(child.est_stats.est_rows, ClampDouble(sel, 0.0, 1.0));
        st.row_count_trust = child.est_stats.row_count_trust;
        st.exact_row_upper_bound = child.est_stats.exact_row_upper_bound;
        ProjectChildColStats(child, node.projection_map, node.output_types,
                             child.est_stats.est_rows, st.est_rows, true, st.col_stats);
        st.est_ndv = MaxColNdvOrRows(st.col_stats, st.est_rows);
        break;
    }
    case ExecNodeKind::PROJECTION: {
        if (node.children.empty() || !node.children[0]) break;
        const ExecNode &child = *node.children[0];
        st.est_rows = child.est_stats.est_rows;
        st.row_count_trust = child.est_stats.row_count_trust;
        st.exact_row_upper_bound = child.est_stats.exact_row_upper_bound;
        st.col_stats.resize(node.output_types.size());
        for (size_t i = 0u; i < node.output_types.size(); ++i) {
            if (i < node.expressions.size() && node.expressions[i]) {
                const ColumnStatSummary *cs = ResolveExprColStat(*node.expressions[i], child);
                if (cs != nullptr) {
                    st.col_stats[i] = *cs;
                    if (node.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
                        st.col_stats[i].is_rle_encoded_verified = false;
                        st.col_stats[i].has_exact_storage_dict_bound = false;
                        st.col_stats[i].is_dict_encoded_hint = false;
                        bool has_try_cast = false;
                        const Expression *cur_e = node.expressions[i].get();
                        for (int d = 0; d < 4 && cur_e != nullptr &&
                                        cur_e->GetExpressionClass() == ExpressionClass::BOUND_CAST;
                             ++d) {
                            const BoundCastExpression &bc = cur_e->Cast<BoundCastExpression>();
                            if (bc.try_cast) has_try_cast = true;
                            cur_e = bc.child.get();
                        }
                        if (has_try_cast) {
                            st.col_stats[i].can_have_null = true;
                            if (st.col_stats[i].exact_ndv_upper_bound == 0ULL &&
                                st.col_stats[i].ndv_trust != DataFeatureTrust::UnverifiedEstimate &&
                                st.col_stats[i].has_distinct_count &&
                                st.col_stats[i].distinct_count > 0ULL) {
                                st.col_stats[i].exact_ndv_upper_bound =
                                    st.col_stats[i].distinct_count;
                            }
                            if (st.col_stats[i].exact_ndv_upper_bound > 0ULL) {
                                st.col_stats[i].exact_ndv_upper_bound =
                                    SaturatingAdd(st.col_stats[i].exact_ndv_upper_bound, 1ULL);
                            }
                        }
                    }
                    uint64_t dom = 0ULL;
                    if (TryResolveHardDomainTypeBound(node.output_types[i], dom)) {
                        st.col_stats[i].ndv_trust = DataFeatureTrust::HardDomainBound;
                        st.col_stats[i].exact_ndv_upper_bound =
                            (st.col_stats[i].exact_ndv_upper_bound > 0ULL)
                                ? std::min<uint64_t>(st.col_stats[i].exact_ndv_upper_bound, dom)
                                : dom;
                        st.col_stats[i].has_distinct_count = true;
                        st.col_stats[i].distinct_count =
                            std::min<uint64_t>(st.col_stats[i].distinct_count, dom);
                    }
                    continue;
                }
                if (node.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                    const Value &v = node.expressions[i]->Cast<BoundConstantExpression>().value;
                    ColumnStatSummary s;
                    s.has_stats = true;
                    s.can_have_null = v.IsNull();
                    s.can_have_no_null = !v.IsNull();
                    s.null_ratio = v.IsNull() ? 1.0 : 0.0;
                    s.has_distinct_count = true;
                    s.distinct_count = v.IsNull() ? 0ULL : (st.est_rows > 0ULL ? 1ULL : 0ULL);
                    s.ndv_trust = DataFeatureTrust::HardDomainBound;
                    s.exact_ndv_upper_bound = 1ULL;
                    double num_d = 0.0;
                    if (ExtractNumericValueAsDouble(v, num_d)) {
                        s.has_min_max = true;
                        s.is_floating_min_max = true;
                        s.min_f64 = num_d;
                        s.max_f64 = num_d;
                    } else if (!v.IsNull() && v.type().id() == LogicalTypeId::VARCHAR) {
                        s.has_max_str_len = true;
                        s.max_str_len = static_cast<uint32_t>(StringValue::Get(v).size());
                        s.avg_str_len = std::max<uint32_t>(1u, s.max_str_len);
                    }
                    st.col_stats[i] = s;
                    continue;
                }
                if (node.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_CASE) {
                    const BoundCaseExpression &ce = node.expressions[i]->Cast<BoundCaseExpression>();
                    bool all_lit = !ce.case_checks.empty();
                    for (size_t k = 0u; all_lit && k < ce.case_checks.size(); ++k) {
                        if (!ce.case_checks[k].then_expr ||
                            ce.case_checks[k].then_expr->GetExpressionClass() !=
                                ExpressionClass::BOUND_CONSTANT) {
                            all_lit = false;
                        }
                    }
                    if (all_lit && ce.else_expr &&
                        ce.else_expr->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                        all_lit = false;
                    }
                    if (all_lit) {
                        ColumnStatSummary s = MakeDefaultColumnStat(node.output_types[i], st.est_rows);
                        const uint64_t b = static_cast<uint64_t>(ce.case_checks.size()) + 1ULL;
                        s.has_stats = true;
                        s.has_distinct_count = true;
                        s.ndv_trust = DataFeatureTrust::HardDomainBound;
                        s.exact_ndv_upper_bound = b;
                        s.distinct_count = std::min<uint64_t>(st.est_rows, b);
                        st.col_stats[i] = s;
                        continue;
                    }
                }
                if (node.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                    const BoundFunctionExpression &fn =
                        node.expressions[i]->Cast<BoundFunctionExpression>();
                    const std::string cname = CanonicalFuncName(fn);
                    std::string part;
                    bool temporal_ok = false;
                    if (cname != "extract" && cname != "date_part" && fn.children.size() == 1u &&
                        fn.children[0] && IsBoundedCalendarClockType(fn.children[0]->return_type)) {
                        part = cname;
                        temporal_ok = true;
                    } else if ((cname == "extract" || cname == "date_part") &&
                               fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
                               IsBoundedCalendarClockType(fn.children[1]->return_type) &&
                               fn.children[0]->GetExpressionClass() ==
                                   ExpressionClass::BOUND_CONSTANT) {
                        const Value &pv = fn.children[0]->Cast<BoundConstantExpression>().value;
                        if (!pv.IsNull() && pv.type().id() == LogicalTypeId::VARCHAR) {
                            part = StringUtil::Lower(pv.ToString());
                            temporal_ok = true;
                        }
                    }
                    uint64_t pb = 0ULL;
                    if (temporal_ok) {
                        if (part == "quarter" || part == "qtr" || part == "quarters") pb = 5ULL;
                        else if (part == "dow" || part == "dayofweek" || part == "isodow") pb = 8ULL;
                        else if (part == "month" || part == "mon" || part == "months") pb = 13ULL;
                        else if (part == "hour" || part == "hours") pb = 26ULL;
                        else if (part == "day" || part == "days" || part == "dayofmonth") pb = 32ULL;
                        else if (part == "week" || part == "wk" || part == "weeks" || part == "weekofyear") pb = 55ULL;
                        else if (part == "minute" || part == "min" || part == "minutes" ||
                                 part == "second" || part == "sec" || part == "seconds") pb = 61ULL;
                        else if (part == "doy" || part == "dayofyear") pb = 367ULL;
                    }
                    if (pb > 0ULL) {
                        ColumnStatSummary s = MakeDefaultColumnStat(node.output_types[i], st.est_rows);
                        s.has_stats = true;
                        s.has_distinct_count = true;
                        s.ndv_trust = DataFeatureTrust::HardDomainBound;
                        s.exact_ndv_upper_bound = pb;
                        s.distinct_count = std::min<uint64_t>(st.est_rows, pb);
                        st.col_stats[i] = s;
                        continue;
                    }
                }
            }
            st.col_stats[i] = MakeDefaultColumnStat(node.output_types[i], st.est_rows);
        }
        st.est_ndv = MaxColNdvOrRows(st.col_stats, st.est_rows);
        break;
    }
    case ExecNodeKind::CROSS_PRODUCT: {
        const uint64_t l = (node.children.size() > 0u && node.children[0]) ? node.children[0]->est_stats.est_rows : 0ULL;
        const uint64_t r = (node.children.size() > 1u && node.children[1]) ? node.children[1]->est_stats.est_rows : 0ULL;
        st.est_rows = ClampRows(SaturatingMul(l, r));
        st.est_ndv = st.est_rows;
        if (node.children.size() > 0u && node.children[0]) AppendJoinSideColStats(*node.children[0], vector<idx_t>(), false, st.col_stats);
        if (node.children.size() > 1u && node.children[1]) AppendJoinSideColStats(*node.children[1], vector<idx_t>(), false, st.col_stats);
        while (st.col_stats.size() < node.output_types.size()) {
            st.col_stats.push_back(MakeDefaultColumnStat(node.output_types[st.col_stats.size()], st.est_rows));
        }
        if (st.col_stats.size() > node.output_types.size()) st.col_stats.resize(node.output_types.size());
        break;
    }
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::DELIM_JOIN:
    case ExecNodeKind::ASOF_JOIN:
        PropagateJoinStats(node, st);
        break;
    case ExecNodeKind::AGGREGATE: {
        const ExecNode *child = (!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr;
        const uint64_t in_rows = (child != nullptr) ? child->est_stats.est_rows : 0ULL;
        if (node.groups.empty()) {
            st.est_rows = (node.has_grouping_sets && !node.grouping_sets.empty())
                              ? static_cast<uint64_t>(node.grouping_sets.size())
                              : 1ULL;
        } else if (node.has_grouping_sets && !node.grouping_sets.empty()) {
            uint64_t total = 0ULL;
            for (size_t gs = 0u; gs < node.grouping_sets.size(); ++gs) {
                const GroupingSet &gset = node.grouping_sets[gs];
                if (gset.empty()) {
                    total = SaturatingAdd(total, 1ULL);
                } else if (in_rows > 0ULL && child != nullptr) {
                    std::vector<uint64_t> ndvs;
                    for (GroupingSet::const_iterator it = gset.begin(); it != gset.end(); ++it) {
                        if (*it < node.groups.size() && node.groups[*it]) {
                            ndvs.push_back(EstimateExprNdv(*node.groups[*it], *child, in_rows));
                        }
                    }
                    total = SaturatingAdd(total, CombineGroupKeyNdvs(ndvs, in_rows));
                }
            }
            st.est_rows = ClampRows(total);
        } else if (in_rows > 0ULL && child != nullptr) {
            std::vector<uint64_t> ndvs;
            for (size_t g = 0u; g < node.groups.size(); ++g) {
                if (node.groups[g]) ndvs.push_back(EstimateExprNdv(*node.groups[g], *child, in_rows));
            }
            st.est_rows = CombineGroupKeyNdvs(ndvs, in_rows);
        }
        st.est_ndv = st.est_rows;
        st.col_stats.resize(node.output_types.size());
        for (size_t i = 0u; i < node.output_types.size(); ++i) {
            const ColumnStatSummary *cs = (i < node.groups.size() && node.groups[i] && child != nullptr)
                                              ? ResolveExprColStat(*node.groups[i], *child)
                                              : nullptr;
            if (cs != nullptr) {
                st.col_stats[i] = *cs;
                st.col_stats[i].is_rle_encoded_verified = false;
                st.col_stats[i].has_exact_storage_dict_bound = false;
                st.col_stats[i].distinct_count = std::min<uint64_t>(st.col_stats[i].distinct_count, st.est_rows);
            } else {
                st.col_stats[i] = MakeDefaultColumnStat(node.output_types[i], st.est_rows);
            }
        }
        break;
    }
    case ExecNodeKind::DISTINCT: {
        if (node.children.empty() || !node.children[0]) break;
        const ExecNode &child = *node.children[0];
        const uint64_t in_rows = child.est_stats.est_rows;
        std::vector<uint64_t> ndvs;
        if (!node.expressions.empty()) {
            for (size_t i = 0u; i < node.expressions.size(); ++i) {
                if (node.expressions[i]) ndvs.push_back(EstimateExprNdv(*node.expressions[i], child, in_rows));
            }
        } else {
            for (size_t i = 0u; i < child.est_stats.col_stats.size(); ++i) {
                ndvs.push_back(child.est_stats.col_stats[i].distinct_count);
            }
        }
        st.est_rows = (in_rows == 0ULL) ? 0ULL : CombineGroupKeyNdvs(ndvs, in_rows);
        st.est_ndv = st.est_rows;
        ProjectChildColStats(child, vector<idx_t>(), node.output_types, in_rows, st.est_rows, false, st.col_stats);
        for (size_t i = 0u; i < st.col_stats.size(); ++i) {
            st.col_stats[i].has_exact_storage_dict_bound = false;
            st.col_stats[i].distinct_count = std::min<uint64_t>(st.col_stats[i].distinct_count, st.est_rows);
        }
        break;
    }
    case ExecNodeKind::LIMIT:
    case ExecNodeKind::TOP_N: {
        if (node.children.empty() || !node.children[0]) break;
        const ExecNode &child = *node.children[0];
        uint64_t rows = child.est_stats.est_rows;
        if (node.has_offset && node.offset_val > 0) {
            const uint64_t off = static_cast<uint64_t>(node.offset_val);
            rows = (rows > off) ? (rows - off) : 0ULL;
        }
        if (node.has_limit && node.limit_val >= 0) {
            const uint64_t lim = static_cast<uint64_t>(node.limit_val);
            rows = std::min<uint64_t>(rows, lim);
            st.row_count_trust = DataFeatureTrust::HardDomainBound;
            st.exact_row_upper_bound =
                (child.est_stats.row_count_trust != DataFeatureTrust::UnverifiedEstimate &&
                 child.est_stats.exact_row_upper_bound > 0ULL)
                    ? std::min<uint64_t>(child.est_stats.exact_row_upper_bound, lim)
                    : lim;
        } else {
            st.row_count_trust = child.est_stats.row_count_trust;
            st.exact_row_upper_bound = child.est_stats.exact_row_upper_bound;
        }
        st.est_rows = rows;
        st.est_ndv = std::min<uint64_t>(rows, child.est_stats.est_ndv);
        ProjectChildColStats(child, node.projection_map, node.output_types,
                             child.est_stats.est_rows, rows, true, st.col_stats);
        break;
    }
    case ExecNodeKind::ORDER_BY: {
        if (node.children.empty() || !node.children[0]) break;
        const ExecNode &child = *node.children[0];
        st.est_rows = child.est_stats.est_rows;
        st.est_ndv = child.est_stats.est_ndv;
        st.row_count_trust = child.est_stats.row_count_trust;
        st.exact_row_upper_bound = child.est_stats.exact_row_upper_bound;
        ProjectChildColStats(child, node.projection_map, node.output_types,
                             st.est_rows, st.est_rows, false, st.col_stats);
        for (size_t i = 0u; i < st.col_stats.size(); ++i) {
            st.col_stats[i].has_exact_storage_dict_bound = false;
        }
        break;
    }
    case ExecNodeKind::SET_OP: {
        const uint64_t l = (node.children.size() > 0u && node.children[0]) ? node.children[0]->est_stats.est_rows : 0ULL;
        const uint64_t r = (node.children.size() > 1u && node.children[1]) ? node.children[1]->est_stats.est_rows : 0ULL;
        if (node.original_type == LogicalOperatorType::LOGICAL_INTERSECT) {
            const uint64_t m = std::min<uint64_t>(l, r);
            st.est_rows = node.setop_all ? m : ScaleRowsBySelectivity(m, 0.5);
        } else if (node.original_type == LogicalOperatorType::LOGICAL_EXCEPT) {
            const uint64_t ov = std::min<uint64_t>(l, r) / 2ULL;
            st.est_rows = (r == 0ULL) ? l : ((l > ov) ? (l - ov) : 0ULL);
        } else {
            const uint64_t sum = ClampRows(SaturatingAdd(l, r));
            st.est_rows = node.setop_all ? sum : std::max<uint64_t>(std::max<uint64_t>(l, r), ScaleRowsBySelectivity(sum, 0.80));
        }
        st.est_ndv = st.est_rows;
        FillDefaultColStats(st.col_stats, node.output_types, st.est_rows);
        break;
    }
    case ExecNodeKind::WINDOW: {
        if (node.children.empty() || !node.children[0]) break;
        const ExecNode &child = *node.children[0];
        const uint64_t in_rows = child.est_stats.est_rows;
        uint64_t out_rows = in_rows;
        if (node.has_qualify_topk && node.qualify_k >= 0 && in_rows > 0ULL) {
            uint64_t parts = 1ULL;
            if (node.qualify_window_expr_idx < node.expressions.size() &&
                node.expressions[node.qualify_window_expr_idx] &&
                node.expressions[node.qualify_window_expr_idx]->GetExpressionClass() ==
                    ExpressionClass::BOUND_WINDOW) {
                const BoundWindowExpression &w =
                    node.expressions[node.qualify_window_expr_idx]->Cast<BoundWindowExpression>();
                if (!w.partitions.empty()) {
                    std::vector<uint64_t> pndvs;
                    for (size_t p = 0u; p < w.partitions.size(); ++p) {
                        if (w.partitions[p]) pndvs.push_back(EstimateExprNdv(*w.partitions[p], child, in_rows));
                    }
                    parts = std::max<uint64_t>(1ULL, CombineGroupKeyNdvs(pndvs, in_rows));
                }
            }
            out_rows = std::min<uint64_t>(in_rows, SaturatingMul(parts, static_cast<uint64_t>(node.qualify_k)));
        }
        st.est_rows = out_rows;
        st.est_ndv = std::min<uint64_t>(out_rows, child.est_stats.est_ndv);
        ProjectChildColStats(child, vector<idx_t>(), node.output_types,
                             in_rows, out_rows, out_rows < in_rows, st.col_stats);
        for (size_t i = 0u; i < st.col_stats.size(); ++i) {
            st.col_stats[i].has_exact_storage_dict_bound = false;
        }
        break;
    }
    case ExecNodeKind::MATERIALIZED_CTE: {
        const ExecNode *oc = (node.children.size() >= 2u && node.children[1])
                                 ? node.children[1].get()
                                 : ((!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr);
        if (oc != nullptr) {
            st.est_rows = oc->est_stats.est_rows;
            st.est_ndv = oc->est_stats.est_ndv;
            st.col_stats = oc->est_stats.col_stats;
        }
        while (st.col_stats.size() < node.output_types.size()) {
            st.col_stats.push_back(MakeDefaultColumnStat(node.output_types[st.col_stats.size()], st.est_rows));
        }
        break;
    }
    }

    uint64_t observed_vram = 0ULL;
    const bool is_join_breaker =
        (node.kind == ExecNodeKind::COMPARISON_JOIN || node.kind == ExecNodeKind::ANY_JOIN ||
         node.kind == ExecNodeKind::CROSS_PRODUCT || node.kind == ExecNodeKind::DELIM_JOIN ||
         node.kind == ExecNodeKind::ASOF_JOIN);
    // Join build sinks record build-side rows rather than join output cardinality, so only
    // apply output-cardinality breaker feedback to non-join pipeline breakers (e.g. AGGREGATE).
    if (IsExecNodePipelineBreaker(node.kind) && !is_join_breaker) {
        ObservedBreakerStats obs;
        if (rt_cache.Lookup(BreakerStatsKey(st.source_table_hash, st.source_committed_epoch,
                                            st.stage_fingerprint), obs)) {
            st.from_runtime_aqe = true;
            st.row_count_trust = DataFeatureTrust::BuildSideMeasured;
            st.exact_row_upper_bound = ClampRows(obs.actual_rows);
            st.est_rows = ClampRows(obs.actual_rows);
            st.est_ndv = (obs.actual_ndv > 0ULL) ? std::min<uint64_t>(st.est_rows, obs.actual_ndv)
                                                 : std::min<uint64_t>(st.est_rows, st.est_ndv);
            observed_vram = obs.actual_vram_bytes;
            for (size_t i = 0u; i < st.col_stats.size(); ++i) {
                st.col_stats[i].distinct_count = std::min<uint64_t>(st.col_stats[i].distinct_count, st.est_rows);
            }
        }
    }

    st.est_row_bytes = EstimateRowBytes(node.output_types, st.col_stats);
    st.est_vram_bytes = (observed_vram > 0ULL) ? observed_vram : EstimateBreakerVramBytes(node, st);
    st.populated = true;
    node.est_stats = st;
    node.phys_plan.exec_node = &node;
    node.phys_plan.estimated_rows = st.est_rows;
    node.phys_plan.estimated_vram_bytes = st.est_vram_bytes;
    node.phys_plan.is_pipeline_breaker = IsExecNodePipelineBreaker(node.kind);
}

} // namespace

// ============================================================================
// RuntimeStatsCache
// ============================================================================

const size_t RuntimeStatsCache::kDefaultMaxEntries;

RuntimeStatsCache::RuntimeStatsCache(size_t max_entries) : max_entries_(max_entries) {}
RuntimeStatsCache::~RuntimeStatsCache() {}

RuntimeStatsCache &RuntimeStatsCache::Instance() {
    static RuntimeStatsCache g_instance(kDefaultMaxEntries);
    return g_instance;
}

void RuntimeStatsCache::EvictExcessLocked() {
    while (lru_.size() > max_entries_) {
        map_.erase(lru_.back().key);
        lru_.pop_back();
    }
}

void RuntimeStatsCache::RecordObservedBreakerStats(const BreakerStatsKey &key,
                                                   const ObservedBreakerStats &stats) {
    if (!key.table_hash || !key.stage_fingerprint) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (max_entries_ == 0u) return;
    EntryMap::iterator it = map_.find(key);
    if (it != map_.end()) {
        ObservedBreakerStats merged = stats;
        if (merged.observation_count == 0ULL) {
            merged.observation_count = it->second->stats.observation_count + 1ULL;
        }
        it->second->stats = merged;
        lru_.splice(lru_.begin(), lru_, it->second);
        return;
    }
    Entry entry;
    entry.key = key;
    entry.stats = stats;
    if (entry.stats.observation_count == 0ULL) entry.stats.observation_count = 1ULL;
    lru_.push_front(entry);
    map_[key] = lru_.begin();
    EvictExcessLocked();
}

bool RuntimeStatsCache::Lookup(const BreakerStatsKey &key, ObservedBreakerStats &out) const {
    if (!key.table_hash || !key.stage_fingerprint) return false;
    std::lock_guard<std::mutex> lk(mu_);
    EntryMap::iterator it = map_.find(key);
    if (it == map_.end()) return false;
    lru_.splice(lru_.begin(), lru_, it->second);
    out = it->second->stats;
    return true;
}

size_t RuntimeStatsCache::InvalidateTable(uint64_t table_hash) {
    std::lock_guard<std::mutex> lk(mu_);
    size_t removed = 0u;
    for (LruList::iterator it = lru_.begin(); it != lru_.end();) {
        if (it->key.table_hash == table_hash) {
            map_.erase(it->key);
            it = lru_.erase(it);
            ++removed;
        } else {
            ++it;
        }
    }
    return removed;
}

void RuntimeStatsCache::Clear() {
    std::lock_guard<std::mutex> lk(mu_);
    map_.clear();
    lru_.clear();
}

size_t RuntimeStatsCache::Size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_.size();
}

size_t RuntimeStatsCache::MaxEntries() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_entries_;
}

void RuntimeStatsCache::SetMaxEntries(size_t max_entries) {
    std::lock_guard<std::mutex> lk(mu_);
    max_entries_ = max_entries;
    EvictExcessLocked();
}

// ============================================================================
// ColumnStatsProvider
// ============================================================================

const size_t ColumnStatsProvider::kDefaultMaxCachedColumns;

ColumnStatsProvider::ColumnStatsProvider(size_t max_cached_columns)
    : max_cached_columns_(max_cached_columns) {}

void ColumnStatsProvider::ClearCache() {
    std::lock_guard<std::mutex> lk(cache_mu_);
    cache_map_.clear();
    cache_lru_.clear();
}

bool ColumnStatsProvider::LookupCachedColumn(const ColCacheKey &key,
                                             ColumnStatSummary &out) const {
    std::lock_guard<std::mutex> lk(cache_mu_);
    ColEntryMap::iterator it = cache_map_.find(key);
    if (it == cache_map_.end()) return false;
    cache_lru_.splice(cache_lru_.begin(), cache_lru_, it->second);
    out = it->second->summary;
    return true;
}

void ColumnStatsProvider::StoreCachedColumn(const ColCacheKey &key,
                                            const ColumnStatSummary &summary) const {
    std::lock_guard<std::mutex> lk(cache_mu_);
    if (max_cached_columns_ == 0u) return;
    ColEntryMap::iterator it = cache_map_.find(key);
    if (it != cache_map_.end()) {
        it->second->summary = summary;
        cache_lru_.splice(cache_lru_.begin(), cache_lru_, it->second);
        return;
    }
    CachedColEntry e;
    e.key = key;
    e.summary = summary;
    cache_lru_.push_front(e);
    cache_map_[key] = cache_lru_.begin();
    while (cache_lru_.size() > max_cached_columns_) {
        cache_map_.erase(cache_lru_.back().key);
        cache_lru_.pop_back();
    }
}

void ColumnStatsProvider::ResolveScanIdentity(ClientContext *ctx,
                                              const ExecNode &scan,
                                              uint64_t &table_hash_out,
                                              uint64_t &committed_epoch_out) const {
    table_hash_out = 0ULL;
    committed_epoch_out = 0ULL;
    const FunctionData *bind_ptr = ActiveScanBindData(scan);
    if (bind_ptr == nullptr) return;

    const std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(bind_ptr);
    if (tz) {
        table_hash_out = tz->table_hash();
        uint64_t ep = kFnvOffsetBasis;
        FnvMixU64(ep, static_cast<uint64_t>(tz->mtime_sec()));
        FnvMixU64(ep, static_cast<uint64_t>(tz->mtime_nsec()));
        FnvMixU64(ep, tz->file_size());
        FnvMixU64(ep, tz->total_rows());
        committed_epoch_out = ep;
        return;
    }
    const TableScanBindData *ts = dynamic_cast<const TableScanBindData *>(bind_ptr);
    if (ts != nullptr) {
        DuckTableEntry *dt = dynamic_cast<DuckTableEntry *>(&ts->table);
        if (dt != nullptr) {
            if (HasUncommittedLocalStorage(ctx, *dt)) {
                return;
            }
            uint64_t th = kFnvOffsetBasis;
            FnvMixString(th, dt->name);
            FnvMixU64(th, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&dt->GetStorage())));
            table_hash_out = th;
            committed_epoch_out = ComputeVersionedGpuTableHash(*dt);
            return;
        }
    }
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    std::string local_path;
    if (TryExtractLocalFilePathFromMultiFileBind(bind_ptr, local_path)) {
        uint64_t th = kFnvOffsetBasis;
        FnvMixString(th, local_path);
        table_hash_out = th;
        struct stat st;
        if (::stat(local_path.c_str(), &st) == 0) {
            const FileMetaCacheKey k = MakeFileMetaCacheKeyFromStat(st, StorageBackendKind::PARQUET);
            uint64_t ep = kFnvOffsetBasis;
            FnvMixU64(ep, k.size);
            FnvMixU64(ep, static_cast<uint64_t>(k.mtime_sec));
            FnvMixU64(ep, static_cast<uint64_t>(k.mtime_nsec));
            committed_epoch_out = ep;
        }
    }
#endif
}

bool ColumnStatsProvider::HasExactScanRowCount(ClientContext *ctx,
                                               const ExecNode &scan,
                                               uint64_t &exact_rows_out) const {
    exact_rows_out = 0ULL;
    const FunctionData *bind_ptr = ActiveScanBindData(scan);
    const std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(bind_ptr);
    if (tz) {
        exact_rows_out = tz->total_rows();
        return true;
    }
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    std::string local_path;
    struct stat st;
    if (TryExtractLocalFilePathFromMultiFileBind(bind_ptr, local_path) &&
        ::stat(local_path.c_str(), &st) == 0) {
        const std::shared_ptr<const ParquetCachedMetadata> pmeta =
            LocalFileMetadataCache::Instance().LookupParquet(
                MakeFileMetaCacheKeyFromStat(st, StorageBackendKind::PARQUET));
        if (pmeta) {
            exact_rows_out = pmeta->total_row_count;
            return true;
        }
        const std::shared_ptr<const VortexCachedMetadata> vmeta =
            LocalFileMetadataCache::Instance().LookupVortex(
                MakeFileMetaCacheKeyFromStat(st, StorageBackendKind::VORTEX));
        if (vmeta) {
            exact_rows_out = vmeta->total_row_count;
            return true;
        }
    }
#endif
    if (bind_ptr != nullptr) {
        const TableScanBindData *ts = dynamic_cast<const TableScanBindData *>(bind_ptr);
        DuckTableEntry *dt = (ts != nullptr) ? dynamic_cast<DuckTableEntry *>(&ts->table) : nullptr;
        if (dt != nullptr && !HasUncommittedLocalStorage(ctx, *dt)) {
            exact_rows_out = static_cast<uint64_t>(dt->GetStorage().GetTotalRows());
            return true;
        }
    }
    return false;
}

uint64_t ColumnStatsProvider::EstimateScanRowCount(ClientContext *ctx,
                                                   const ExecNode &scan) const {
    uint64_t exact_rows = 0ULL;
    if (HasExactScanRowCount(ctx, scan, exact_rows)) return exact_rows;
    const FunctionData *bind_ptr = ActiveScanBindData(scan);
    if (bind_ptr != nullptr && ctx != nullptr && scan.table_function.cardinality != nullptr) {
        try {
            unique_ptr<NodeStatistics> ns = scan.table_function.cardinality(*ctx, bind_ptr);
            if (ns && ns->has_estimated_cardinality) return static_cast<uint64_t>(ns->estimated_cardinality);
        } catch (...) {
        }
    }
    return scan.has_estimated_cardinality ? scan.estimated_cardinality : kDefaultUnknownScanRows;
}

bool ColumnStatsProvider::QueryScanPhysicalColumnStats(ClientContext *ctx,
                                                       const ExecNode &scan,
                                                       column_t phys_col,
                                                       const LogicalType &col_type,
                                                       ColumnStatSummary &out) const {
    const uint64_t est_rows = EstimateScanRowCount(ctx, scan);
    uint64_t table_hash = 0ULL;
    uint64_t committed_epoch = 0ULL;
    ResolveScanIdentity(ctx, scan, table_hash, committed_epoch);
    const ColCacheKey ckey = {table_hash, committed_epoch, static_cast<uint64_t>(phys_col)};
    if (table_hash != 0ULL && LookupCachedColumn(ckey, out)) return out.has_stats;

    const std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(ActiveScanBindData(scan));
    if ((tz && phys_col < tz->num_cols() &&
         TryPopulateFromTzdb(tz, static_cast<uint32_t>(phys_col), out)) ||
        TryPopulateFromCachedParquetOrVortex(scan, phys_col, col_type, out) ||
        TryPopulateFromDuckDbBaseStats(ctx, scan, phys_col, est_rows, out)) {
        if (table_hash != 0ULL) StoreCachedColumn(ckey, out);
        return true;
    }

    out = MakeDefaultColumnStat(col_type, est_rows);
    return false;
}

bool ColumnStatsProvider::QueryScanColumnStats(ClientContext *ctx,
                                               const ExecNode &scan,
                                               size_t out_col_idx,
                                               ColumnStatSummary &out) const {
    const LogicalType col_type = (out_col_idx < scan.output_types.size())
                                     ? scan.output_types[out_col_idx]
                                     : LogicalType::SQLNULL;
    column_t phys_col = 0u;
    if (!ResolveScanPhysicalCol(scan, out_col_idx, phys_col)) {
        out = MakeDefaultColumnStat(col_type, EstimateScanRowCount(ctx, scan));
        return false;
    }
    return QueryScanPhysicalColumnStats(ctx, scan, phys_col, col_type, out);
}

bool TryResolveHardDomainTypeBound(const LogicalType &col_type, uint64_t &domain_bound_out) {
    switch (col_type.id()) {
    case LogicalTypeId::BOOLEAN:
        domain_bound_out = 3ULL; // false, true, NULL
        return true;
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::UTINYINT:
        domain_bound_out = 257ULL; // 256 values + NULL
        return true;
    default:
        return false;
    }
}

void PropagatePlanStats(ClientContext *ctx,
                        ExecNode &root,
                        const ColumnStatsProvider &provider,
                        const RuntimeStatsCache &rt_cache) {
    PropagateStatsPostOrder(ctx, root, provider, rt_cache, 0);
}

} // namespace tenzza
} // namespace duckdb
