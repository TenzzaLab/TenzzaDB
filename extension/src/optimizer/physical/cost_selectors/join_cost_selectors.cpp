// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Relational key and representative changes: MITNAR-1.0, TenzzaLab 2026.
// Phase-2 Cost-Based Selectors 1 & 2 (strict -std=c++11; ZERO executor/ includes):
//   - Selector 1: JoinOrder (build-side swap) & ResidualBuildGroup grouping
//   - Selector 2: JoinStrategy, ZeroMat Join-Agg / SIP / Delim / Residual / Dict-Key
//     matching & policy selection, Tier1Base fail-closed forced-variant enforcement,
//     and AqeFallbackPolicy pre-authorization (Slice S-4E).

#include "optimizer/physical/physical_plan_selector.hpp"

#include "common/duckdb_type_bridge.hpp"
#include "optimizer/cost/gpu_cost_profile.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/gpu_cost_model.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

namespace duckdb {
namespace tenzza {
namespace physical_selectors {

namespace {

static const int kMaxJoinWalkDepth = 128;
static const uint64_t kDefaultL2Bytes = (4ULL << 20);
static const uint64_t kDefaultSmemBytes = 49152ULL;

std::shared_ptr<TzdbTableHandle> ResolveMultiRgTzdbForScan(const ExecNode *scan) {
    if (scan == nullptr || scan->kind != ExecNodeKind::SEQ_SCAN || !scan->bind_data) {
        return std::shared_ptr<TzdbTableHandle>();
    }
    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan->bind_data.get());
    if (!tz) {
        const TableScanBindData *ts = dynamic_cast<const TableScanBindData *>(scan->bind_data.get());
        if (ts != nullptr && ts->table.IsDuckTable()) {
            DuckTableEntry &dt = const_cast<TableCatalogEntry &>(ts->table).Cast<DuckTableEntry>();
            tz = TzdbRegistry::Instance().FindForDuckTable(dt);
        }
    }
    if (!tz || tz->rg_count() < 2u || tz->total_rows() == 0ULL) {
        return std::shared_ptr<TzdbTableHandle>();
    }
    return tz;
}

uint64_t NodeEstRows(const ExecNode &node) {
    uint64_t est = 0ULL;
    bool have = false;
    if (node.est_stats.populated) {
        est = node.est_stats.est_rows;
        have = true;
    } else if (node.has_estimated_cardinality) {
        est = node.estimated_cardinality;
        have = true;
    }
    if (have) {
        // Companion `.tzdb` over a 0-row DuckDB metadata stub reports 0 rows in DuckDB storage;
        // consult the cached TZDB handle only when no pushed-down filters could explain est == 0.
        if (est == 0ULL && node.kind == ExecNodeKind::SEQ_SCAN && node.bind_data &&
            (!node.table_filters || node.table_filters->filters.empty()) &&
            node.expressions.empty()) {
            const std::shared_ptr<TzdbTableHandle> tz = ResolveMultiRgTzdbForScan(&node);
            if (tz) return tz->total_rows();
        }
        return est;
    }
    if (node.kind == ExecNodeKind::EMPTY_RESULT) return 0ULL;
    if (node.kind == ExecNodeKind::DUMMY_SCAN) return 1ULL;
    return 65536ULL;
}

uint32_t NodeEstRowBytes(const ExecNode &node) {
    if (node.est_stats.populated && node.est_stats.est_row_bytes >= 8u) {
        return node.est_stats.est_row_bytes;
    }
    uint32_t sum = 0u;
    for (size_t i = 0u; i < node.output_types.size(); ++i) {
        const size_t w = DuckDbScalarByteWidth(node.output_types[i]);
        sum += (w > 0u) ? static_cast<uint32_t>(w) : 24u;
    }
    return (sum >= 8u) ? sum : 16u;
}

bool IsEquiComparison(ExpressionType cmp) {
    return cmp == ExpressionType::COMPARE_EQUAL ||
           cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM;
}

bool IsRangeComparison(ExpressionType cmp) {
    return cmp == ExpressionType::COMPARE_LESSTHAN ||
           cmp == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
           cmp == ExpressionType::COMPARE_GREATERTHAN ||
           cmp == ExpressionType::COMPARE_GREATERTHANOREQUALTO;
}

bool HasAnyEquiCondition(const ExecNode &node) {
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        if (IsEquiComparison(node.join_conditions[i].comparison)) return true;
    }
    return false;
}

bool HasAnyRangeCondition(const ExecNode &node) {
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        if (IsRangeComparison(node.join_conditions[i].comparison)) return true;
    }
    return false;
}

bool HasNonEquiOrResidualPredicate(const ExecNode &node) {
    if (node.kind == ExecNodeKind::ANY_JOIN || node.join_predicate != nullptr) return true;
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        if (!IsEquiComparison(node.join_conditions[i].comparison)) return true;
    }
    return false;
}

bool IsScalarFixedWidthEquiKeyType(const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
        return true;
    case LogicalTypeId::DECIMAL:
        return lt.InternalType() != PhysicalType::INT128;
    default:
        return false;
    }
}

bool HasScalarFixedWidthEquiKey(const ExecNode &node) {
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        const ExecJoinCondSpec &cond = node.join_conditions[i];
        if (!IsEquiComparison(cond.comparison)) continue;
        if (cond.left && cond.right && cond.left->return_type == cond.right->return_type &&
            IsScalarFixedWidthEquiKeyType(cond.left->return_type)) {
            return true;
        }
    }
    return false;
}

bool HasBinaryVarcharEquiKey(const ExecNode &node) {
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        const ExecJoinCondSpec &cond = node.join_conditions[i];
        if (!IsEquiComparison(cond.comparison) || !cond.left || !cond.right) continue;
        const LogicalType &lt = cond.left->return_type;
        const LogicalType &rt = cond.right->return_type;
        if (lt.id() == LogicalTypeId::VARCHAR && rt.id() == LogicalTypeId::VARCHAR &&
            StringType::GetCollation(lt).empty() && StringType::GetCollation(rt).empty()) {
            return true;
        }
    }
    return false;
}

bool HasNarrow32EquiKey(const ExecNode &node) {
    if (node.join_conditions.size() != 1u) return false;
    const ExecJoinCondSpec &cond = node.join_conditions[0];
    if (!IsEquiComparison(cond.comparison) || !cond.left || !cond.right) return false;
    const size_t w = DuckDbScalarByteWidth(cond.left->return_type);
    return w > 0u && w <= 4u && cond.left->return_type == cond.right->return_type;
}

struct UnifiedJoinSipCost {
    double direct_ms;
    double sip_ms;
    bool sip_cheaper;

    UnifiedJoinSipCost() : direct_ms(0.0), sip_ms(0.0), sip_cheaper(false) {}
};

bool IsValuePreservingWideningCast(const LogicalType &src, const LogicalType &dst) {
    if (src == dst) return true;
    auto signed_w = [](LogicalTypeId id) -> int {
        switch (id) {
        case LogicalTypeId::TINYINT: return 1;
        case LogicalTypeId::SMALLINT: return 2;
        case LogicalTypeId::INTEGER: return 4;
        case LogicalTypeId::BIGINT: return 8;
        default: return 0;
        }
    };
    auto unsigned_w = [](LogicalTypeId id) -> int {
        switch (id) {
        case LogicalTypeId::UTINYINT: return 1;
        case LogicalTypeId::USMALLINT: return 2;
        case LogicalTypeId::UINTEGER: return 4;
        case LogicalTypeId::UBIGINT: return 8;
        default: return 0;
        }
    };
    const int sw_s = signed_w(src.id()), sw_d = signed_w(dst.id());
    if (sw_s > 0 && sw_d >= sw_s) return true;
    const int uw_s = unsigned_w(src.id()), uw_d = unsigned_w(dst.id());
    if (uw_s > 0 && uw_d >= uw_s) return true;
    if (uw_s > 0 && sw_d > uw_s) return true;
    if (src.id() == LogicalTypeId::FLOAT && dst.id() == LogicalTypeId::DOUBLE) return true;
    if (src.id() == LogicalTypeId::DECIMAL && dst.id() == LogicalTypeId::DECIMAL &&
        src.InternalType() != PhysicalType::INT128 && dst.InternalType() != PhysicalType::INT128 &&
        DecimalType::GetScale(src) == DecimalType::GetScale(dst) &&
        DecimalType::GetWidth(dst) >= DecimalType::GetWidth(src)) {
        return true;
    }
    return false;
}

const Expression *StripValuePreservingCasts(const Expression *cur) {
    for (int d = 0; d < 4 && cur != nullptr &&
                    cur->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++d) {
        const BoundCastExpression &ce = cur->Cast<BoundCastExpression>();
        if (ce.try_cast || !ce.child ||
            !IsValuePreservingWideningCast(ce.child->return_type, ce.return_type)) {
            break;
        }
        cur = ce.child.get();
    }
    return cur;
}

const ColumnStatSummary *ResolveJoinKeyColStat(const Expression &expr, const ExecNode *child) {
    if (child == nullptr) return nullptr;
    const Expression *cur = StripValuePreservingCasts(&expr);
    if (cur == nullptr) return nullptr;
    const size_t n = child->est_stats.col_stats.size();
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return nullptr;
        for (size_t i = 0u; i < child->output_bindings.size() && i < n; ++i) {
            if (child->output_bindings[i] == cr.binding) return &child->est_stats.col_stats[i];
        }
    } else if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = cur->Cast<BoundReferenceExpression>().index;
        if (idx < n) return &child->est_stats.col_stats[static_cast<size_t>(idx)];
    }
    return nullptr;
}

bool ExtractColStatBoundsF64(const ColumnStatSummary &st, double &lo_out, double &hi_out) {
    if (!st.has_min_max) return false;
    if (st.is_floating_min_max) {
        lo_out = st.min_f64;
        hi_out = st.max_f64;
    } else if (st.is_unsigned_min_max) {
        uint64_t lo_u = 0ULL, hi_u = 0ULL;
        std::memcpy(&lo_u, &st.min_i64, sizeof(lo_u));
        std::memcpy(&hi_u, &st.max_i64, sizeof(hi_u));
        lo_out = static_cast<double>(lo_u);
        hi_out = static_cast<double>(hi_u);
    } else {
        lo_out = static_cast<double>(st.min_i64);
        hi_out = static_cast<double>(st.max_i64);
    }
    return std::isfinite(lo_out) && std::isfinite(hi_out) && hi_out >= lo_out;
}

bool TraceProbeExprToTzdbColIdx(const Expression &expr,
                                const std::vector<const ExecNode *> &chain,
                                const ExecNode &scan_node,
                                uint32_t &cidx_out) {
    const Expression *cur = StripValuePreservingCasts(&expr);
    for (size_t h = 0u; h < chain.size(); ++h) {
        if (cur == nullptr) return false;
        const ExecNode &st = *chain[h];
        if (st.kind == ExecNodeKind::PROJECTION) {
            size_t slot = st.expressions.size();
            if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
                if (cr.depth != 0) return false;
                for (size_t i = 0u; i < st.output_bindings.size() && i < st.expressions.size(); ++i) {
                    if (st.output_bindings[i] == cr.binding) { slot = i; break; }
                }
            } else if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                slot = static_cast<size_t>(cur->Cast<BoundReferenceExpression>().index);
            }
            if (slot >= st.expressions.size() || !st.expressions[slot]) return false;
            cur = StripValuePreservingCasts(st.expressions[slot].get());
        } else if (st.kind == ExecNodeKind::FILTER && !st.projection_map.empty() &&
                   cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t idx = cur->Cast<BoundReferenceExpression>().index;
            if (idx >= st.projection_map.size()) return false;
            // Handled cleanly below when column bindings match scan_node.output_bindings.
            return false;
        }
    }
    if (cur == nullptr) return false;
    size_t scan_slot = scan_node.output_bindings.size();
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        for (size_t i = 0u; i < scan_node.output_bindings.size(); ++i) {
            if (scan_node.output_bindings[i] == cr.binding) { scan_slot = i; break; }
        }
    } else if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        scan_slot = static_cast<size_t>(cur->Cast<BoundReferenceExpression>().index);
    }
    if (scan_slot >= scan_node.output_bindings.size()) return false;
    const idx_t rel = scan_node.projection_ids.empty()
                          ? static_cast<idx_t>(scan_slot)
                          : (scan_slot < scan_node.projection_ids.size()
                                 ? scan_node.projection_ids[scan_slot]
                                 : static_cast<idx_t>(scan_node.column_ids.size()));
    if (rel >= scan_node.column_ids.size()) return false;
    const ColumnIndex &ci = scan_node.column_ids[rel];
    if (ci.IsVirtualColumn() || ci.IsRowIdColumn() || ci.IsEmptyColumn()) return false;
    cidx_out = static_cast<uint32_t>(ci.GetPrimaryIndex());
    return true;
}

// Estimates the fraction of probe row-groups surviving ZoneMap min/max pruning (F5) over a
// multi-RG `.tzdb` probe table using O(1) cached column statistics and sampled RG ZoneMaps.
// Returns 1.0 when probe is not a multi-RG `.tzdb` or build bounds cover all probe RGs (e.g.,
// unfiltered FK->PK joins against full-range dimension tables), keeping direct-probe wins intact.
double EstimateMultiRgTzdbZoneMapKeepRatio(const ExecNode &join_node,
                                           bool build_is_left,
                                           uint64_t build_rows,
                                           const ExecNode *build_child,
                                           const ExecNode *probe_root,
                                           uint64_t &eff_probe_rows_io) {
    if (probe_root == nullptr) return 1.0;
    std::vector<const ExecNode *> chain;
    const ExecNode *cur = probe_root;
    for (int hop = 0; hop < 4 && cur != nullptr; ++hop) {
        if (cur->kind == ExecNodeKind::SEQ_SCAN) break;
        if ((cur->kind == ExecNodeKind::PROJECTION || cur->kind == ExecNodeKind::FILTER) &&
            cur->children.size() == 1u && cur->children[0]) {
            chain.push_back(cur);
            cur = cur->children[0].get();
            continue;
        }
        return 1.0;
    }
    const std::shared_ptr<TzdbTableHandle> tz = ResolveMultiRgTzdbForScan(cur);
    if (!tz) return 1.0;
    eff_probe_rows_io = std::max<uint64_t>(eff_probe_rows_io, tz->total_rows());

    if (build_rows == 0ULL) return 0.0;

    const uint32_t rg_count = tz->rg_count();
    const uint32_t sample_count = std::min<uint32_t>(rg_count, 32u);
    double best_keep = 1.0;
    for (size_t k = 0u; k < join_node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = join_node.join_conditions[k];
        if (!IsEquiComparison(cond.comparison) || !cond.left || !cond.right) continue;
        const Expression &bexpr = build_is_left ? *cond.left : *cond.right;
        const Expression &pexpr = build_is_left ? *cond.right : *cond.left;
        const bool is_ndf = (cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM);
        const ColumnStatSummary *bstat = ResolveJoinKeyColStat(bexpr, build_child);
        if (bstat == nullptr) continue;
        if (!is_ndf && bstat->has_stats && !bstat->can_have_no_null) return 0.0;

        double b_lo = 0.0, b_hi = 0.0;
        if (!ExtractColStatBoundsF64(*bstat, b_lo, b_hi)) continue;
        uint32_t cidx = 0u;
        if (!TraceProbeExprToTzdbColIdx(pexpr, chain, *cur, cidx) || cidx >= tz->num_cols()) {
            continue;
        }
        const uint8_t zt = tz->col_schema(cidx).logical_type;
        if (zt == TZDB_TYPE_VARCHAR || zt == TZDB_TYPE_HUGEINT) continue;
        uint32_t surv = 0u;
        for (uint32_t s = 0u; s < sample_count; ++s) {
            const uint32_t rg = (sample_count >= rg_count || sample_count <= 1u)
                                    ? s
                                    : static_cast<uint32_t>(
                                          (static_cast<uint64_t>(s) * (rg_count - 1u)) /
                                          (sample_count - 1u));
            const TzdbChunkDesc &cd = tz->chunk(cidx, rg);
            const TzdbRgZoneMap &zm = cd.zone_map;
            if (is_ndf && bstat->can_have_null && zm.null_count > 0ULL) {
                ++surv;
                continue;
            }
            if (zm.has_min_max == 0u) {
                if (zm.null_count < cd.row_count) ++surv;
                continue;
            }
            bool overlap = true;
            if (!bstat->is_floating_min_max && !bstat->is_unsigned_min_max &&
                zm.is_floating == 0u && zm.is_unsigned == 0u) {
                if (zm.max_i64 < zm.min_i64) {
                    ++surv;
                    continue;
                }
                overlap = !(b_hi < static_cast<double>(zm.min_i64) ||
                            b_lo > static_cast<double>(zm.max_i64)) &&
                          !(bstat->max_i64 < zm.min_i64 || bstat->min_i64 > zm.max_i64);
            } else {
                double z_lo = 0.0, z_hi = 0.0;
                if (zm.is_floating != 0u) {
                    z_lo = zm.min_f64;
                    z_hi = zm.max_f64;
                } else if (zm.is_unsigned != 0u) {
                    uint64_t lo_u = 0ULL, hi_u = 0ULL;
                    std::memcpy(&lo_u, &zm.min_i64, sizeof(lo_u));
                    std::memcpy(&hi_u, &zm.max_i64, sizeof(hi_u));
                    z_lo = static_cast<double>(lo_u);
                    z_hi = static_cast<double>(hi_u);
                } else {
                    z_lo = static_cast<double>(zm.min_i64);
                    z_hi = static_cast<double>(zm.max_i64);
                }
                if (std::isfinite(z_lo) && std::isfinite(z_hi) && z_hi >= z_lo) {
                    overlap = !(b_hi < z_lo || b_lo > z_hi);
                }
            }
            if (overlap) ++surv;
        }
        const double col_keep =
            static_cast<double>(surv) / static_cast<double>(std::max<uint32_t>(1u, sample_count));
        if (col_keep < best_keep) best_keep = col_keep;
    }
    return best_keep;
}

// Evaluates Direct Probe vs SIP (ZoneMap RG Pruning + Bloom) + Probe on a single unified
// latency-cost scale (ms): HBM read/write materialization bytes / est_hbm_bw + L2-miss lookup
// amplification + kernel launches.
UnifiedJoinSipCost EvaluateUnifiedJoinSipCostMs(const GpuHardwareCostProfile &hw,
                                                uint64_t build_rows,
                                                uint64_t probe_rows,
                                                uint32_t build_bpr,
                                                uint32_t probe_bpr,
                                                uint32_t num_keys,
                                                bool sip_type_ok,
                                                bool unfiltered_l2_inner_build,
                                                double zm_rg_keep_ratio) {
    UnifiedJoinSipCost res;
    if (probe_rows == 0ULL || (build_rows == 0ULL && (!sip_type_ok || zm_rg_keep_ratio >= 1.0))) {
        res.direct_ms = 0.02;
        res.sip_ms = 0.04;
        res.sip_cheaper = false;
        return res;
    }
    const double hbm_bytes_per_ms = std::max(50.0, hw.est_hbm_bw_gbps) * 1.0e6;
    const double l2_bytes = static_cast<double>(
        (hw.l2_cache_bytes > 0ULL) ? hw.l2_cache_bytes : kDefaultL2Bytes);
    const double smem_bytes = static_cast<double>(
        (hw.max_shared_mem_bytes > 0u) ? hw.max_shared_mem_bytes : kDefaultSmemBytes);
    const double b_rows = static_cast<double>(build_rows);
    const double p_rows = static_cast<double>(probe_rows);
    const double key_bytes = static_cast<double>(std::max<uint32_t>(1u, num_keys)) * 8.0;
    const double b_w = static_cast<double>(std::max<uint32_t>(4u, build_bpr));
    const double p_w = static_cast<double>(std::max<uint32_t>(4u, probe_bpr));

    const double ht_bytes = b_rows * (32.0 + key_bytes);
    const double l2_budget = l2_bytes * 0.75;
    double build_pen = 1.15;
    if (ht_bytes > l2_budget) {
        build_pen = 1.15 + 1.85 * (1.0 - (l2_budget / ht_bytes));
    }
    const double build_ms =
        (ht_bytes * build_pen + b_rows * b_w * 0.50) / hbm_bytes_per_ms + 0.035;

    double probe_lookup_b = 8.0;
    if (build_rows <= 4096ULL && ht_bytes <= smem_bytes * 2.0) {
        probe_lookup_b = 2.0;
    } else if (ht_bytes > l2_budget) {
        const double l2_hit = std::max(0.0, std::min(1.0, l2_budget / ht_bytes));
        probe_lookup_b = l2_hit * 8.0 + (1.0 - l2_hit) * 64.0;
    }
    const double probe_per_row_b = key_bytes + probe_lookup_b + p_w + 16.0;
    res.direct_ms = build_ms + (p_rows * probe_per_row_b) / hbm_bytes_per_ms + 0.035;

    const double bloom_bytes = std::max(4096.0, (b_rows * 10.0) / 8.0);
    const bool bloom_in_l2 = (bloom_bytes <= l2_bytes);
    const double bloom_overhead_ms =
        (b_rows * 16.0 + p_rows * (bloom_in_l2 ? 4.0 : 12.0)) / hbm_bytes_per_ms + 0.002;
    // Unfiltered L2-resident INNER builds without ZoneMap RG pruning yield no static pruning
    // selectivity, so SIP adds pure Bloom build+probe overhead over Direct Probe.
    double est_sel = 1.0;
    if (sip_type_ok && !unfiltered_l2_inner_build) {
        est_sel = std::max(0.01, std::min(0.75, b_rows / p_rows));
    }
    res.sip_ms = build_ms + bloom_overhead_ms +
                 (p_rows * est_sel * probe_per_row_b) / hbm_bytes_per_ms + 0.035;

    // Multi-RG `.tzdb` ZoneMap RG pruning (F5): skips entire non-overlapping probe row-groups
    // BEFORE reading probe storage/HBM, costing only O(build_rows) min/max extraction.
    if (sip_type_ok && zm_rg_keep_ratio < 1.0) {
        const double keep = std::max(0.0, std::min(1.0, zm_rg_keep_ratio));
        const double zm_sip_ms =
            (build_rows == 0ULL)
                ? 0.02
                : (build_ms + (b_rows * 16.0) / hbm_bytes_per_ms + 0.015 +
                   (p_rows * keep * probe_per_row_b) / hbm_bytes_per_ms + 0.035);
        res.sip_ms = unfiltered_l2_inner_build ? zm_sip_ms : std::min(res.sip_ms, zm_sip_ms);
    }
    res.sip_cheaper = (res.sip_ms < res.direct_ms);
    return res;
}

bool IsSemiAntiDedupType(JoinType jt) {
    return jt == JoinType::SEMI || jt == JoinType::ANTI || jt == JoinType::RIGHT_SEMI ||
           jt == JoinType::RIGHT_ANTI || jt == JoinType::MARK;
}

// Outer joins (`LEFT`/`RIGHT`/`OUTER`) must preserve all probe rows even on misses,
// so semi-join Bloom pushdown (`SIP`) cannot prune probe-side rows and only adds
// build+probe overhead; restrict SIP strictly to row-pruning join types.
bool IsSipEligibleJoinType(JoinType jt) {
    return jt == JoinType::INNER || jt == JoinType::SEMI || jt == JoinType::RIGHT_SEMI ||
           jt == JoinType::ANTI || jt == JoinType::RIGHT_ANTI;
}

// Returns true when `node` is a bare base-table scan (with optional projection) carrying
// zero filter predicates. An unfiltered L2-resident INNER build table (e.g., an unfiltered
// dimension table in a FK join) has no static evidence of selective key pruning, so building
// and probing a SIP Bloom filter adds pure overhead over probing the L2-resident hash table.
bool IsUnfilteredBaseScanSubtree(const ExecNode *node) {
    const ExecNode *cur = node;
    for (int hop = 0; hop < 4 && cur != nullptr; ++hop) {
        if (cur->kind == ExecNodeKind::SEQ_SCAN ||
            cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            const bool has_tfilters =
                (cur->table_filters != nullptr && !cur->table_filters->filters.empty()) ||
                (cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN &&
                 cur->direct_storage.table_filters != nullptr &&
                 !cur->direct_storage.table_filters->filters.empty());
            return !has_tfilters && cur->expressions.empty();
        }
        if (cur->kind == ExecNodeKind::PROJECTION && cur->children.size() == 1u &&
            cur->children[0]) {
            cur = cur->children[0].get();
            continue;
        }
        return false;
    }
    return false;
}

bool IsBuildOnLeftByJoinType(const ExecNode &node) {
    if (node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI) {
        return true;
    }
    if (node.join_type == JoinType::INNER || node.kind == ExecNodeKind::CROSS_PRODUCT) {
        return node.phys_plan.swap_join_sides;
    }
    return false;
}

bool IsTier2OnlyJoinForcedVariant(const std::string &fv) {
    return fv == "join.j1_broadcast" || fv == "join.j1_smem_broadcast" ||
           fv == "join.j4_semi_bloom" || fv == "join.j7_sort_merge_range" ||
           fv == "join.j7_range_sort_merge" || fv == "join.partitioned_zeromat";
}

bool IsDisjunctiveOrEquiPredicate(const Expression *pred) {
    if (pred == nullptr ||
        pred->GetExpressionClass() != ExpressionClass::BOUND_CONJUNCTION) {
        return false;
    }
    if (pred->type == ExpressionType::CONJUNCTION_AND) {
        const BoundConjunctionExpression &top_and = pred->Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < top_and.children.size(); ++i) {
            if (IsDisjunctiveOrEquiPredicate(top_and.children[i].get())) return true;
        }
        return false;
    }
    if (pred->type != ExpressionType::CONJUNCTION_OR) return false;
    const BoundConjunctionExpression &or_expr = pred->Cast<BoundConjunctionExpression>();
    if (or_expr.children.size() < 2u || or_expr.children.size() > 8u) return false;
    for (size_t i = 0u; i < or_expr.children.size(); ++i) {
        if (!or_expr.children[i]) return false;
        const Expression &br = *or_expr.children[i];
        if (br.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
            if (IsEquiComparison(br.type)) continue;
            return false;
        }
        if (br.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
            br.type == ExpressionType::CONJUNCTION_AND) {
            const BoundConjunctionExpression &and_expr = br.Cast<BoundConjunctionExpression>();
            bool has_eq = false;
            for (size_t j = 0u; j < and_expr.children.size(); ++j) {
                if (and_expr.children[j] &&
                    and_expr.children[j]->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
                    IsEquiComparison(and_expr.children[j]->type)) {
                    has_eq = true;
                    break;
                }
            }
            if (has_eq) continue;
        }
        return false;
    }
    return true;
}

bool IsCorrelatedSemiAntiDelimFlattenable(const ExecNode &node) {
    if (node.kind != ExecNodeKind::DELIM_JOIN || node.duplicate_eliminated_columns.empty() ||
        node.children.size() != 2u || !node.children[0] || !node.children[1]) {
        return false;
    }
    return node.join_type == JoinType::SEMI || node.join_type == JoinType::ANTI ||
           node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI;
}

void AppendUniqueJoinStrategy(std::vector<JoinStrategy> &vec, JoinStrategy s) {
    for (size_t i = 0u; i < vec.size(); ++i) {
        if (vec[i] == s) return;
    }
    vec.push_back(s);
}

void StampJoinDispatchAndGate(ExecNode &node,
                              DataFeatureTrust build_trust,
                              bool is_disj_or = false,
                              bool has_range = false) {
    if (node.kind == ExecNodeKind::ASOF_JOIN) {
        node.phys_plan.join_dispatch = JoinDispatchKind::AsofJoin;
    } else if (node.kind == ExecNodeKind::DELIM_JOIN) {
        node.phys_plan.join_dispatch = JoinDispatchKind::DelimJoin;
    } else if (node.phys_plan.join_strategy == JoinStrategy::HashJoinZeroMatStar) {
        node.phys_plan.join_dispatch = JoinDispatchKind::ZeroMatStar;
    } else if (node.phys_plan.join_strategy == JoinStrategy::HashJoinSipPushdown ||
               node.phys_plan.use_sip_bloom) {
        node.phys_plan.join_dispatch = JoinDispatchKind::SipHash;
    } else if (node.phys_plan.join_strategy == JoinStrategy::HashJoinPartitioned) {
        node.phys_plan.join_dispatch = JoinDispatchKind::PartitionedHash;
    } else if (is_disj_or) {
        node.phys_plan.join_dispatch = JoinDispatchKind::DisjunctiveEqui;
    } else if (node.phys_plan.join_strategy == JoinStrategy::NestedLoopOrRangeJoin &&
               (has_range || node.phys_plan.selected_variant == "join.j7_sort_merge_range")) {
        node.phys_plan.join_dispatch = JoinDispatchKind::RangeSortMerge;
    } else if (node.phys_plan.residual_build_group_id > 0u) {
        node.phys_plan.join_dispatch = JoinDispatchKind::ResidualRewrite;
    } else {
        node.phys_plan.join_dispatch = JoinDispatchKind::StandardHashJoin;
    }
    node.phys_plan.data_feature_trust = build_trust;
    node.phys_plan.owner_component = OwnerComponent::OptimizerRoute;
    node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
}

void RunSelector1Recursive(ExecNode &node,
                           const GpuHardwareCostProfile &hw,
                           ExecutionTier tier,
                           uint32_t &next_residual_group_id,
                           PhysicalPlanSelectionReport &report,
                           int depth) {
    if (depth > kMaxJoinWalkDepth) return;
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            RunSelector1Recursive(*node.children[c], hw, tier, next_residual_group_id, report,
                                  depth + 1);
        }
    }

    node.phys_plan.swap_join_sides = false;
    node.phys_plan.residual_build_group_id = 0u;

    const bool is_join =
        node.kind == ExecNodeKind::COMPARISON_JOIN || node.kind == ExecNodeKind::ANY_JOIN ||
        node.kind == ExecNodeKind::CROSS_PRODUCT || node.kind == ExecNodeKind::DELIM_JOIN ||
        node.kind == ExecNodeKind::ASOF_JOIN;
    if (!is_join || node.children.size() < 2u || !node.children[0] || !node.children[1]) {
        return;
    }
    if (node.original_type == LogicalOperatorType::LOGICAL_POSITIONAL_JOIN) {
        return;
    }

    const ExecNode &lhs = *node.children[0];
    const ExecNode &rhs = *node.children[1];
    const uint64_t left_rows = NodeEstRows(lhs);
    const uint64_t right_rows = NodeEstRows(rhs);
    const uint32_t left_bpr = NodeEstRowBytes(lhs);
    const uint32_t right_bpr = NodeEstRowBytes(rhs);
    const uint32_t num_keys =
        std::max<uint32_t>(1u, static_cast<uint32_t>(node.join_conditions.size()));

    // Selector 1a: Cost-guided build-side swap strictly on symmetric join types
    // (`INNER` and `CROSS_PRODUCT` ONLY, matching `aqe_fallback.allow_side_swap`).
    const bool is_inner_or_cross =
        (node.kind == ExecNodeKind::CROSS_PRODUCT) ||
        (node.kind == ExecNodeKind::COMPARISON_JOIN && node.join_type == JoinType::INNER);
    if (is_inner_or_cross &&
        ShouldSwapJoinBuildSideForGpu(hw, left_rows, right_rows, left_bpr, right_bpr, num_keys)) {
        node.phys_plan.swap_join_sides = true;
        ++report.joins_swapped;
    }

    // Selector 1b: ResidualBuildGroup assignment strictly under Tier2Spec.
    if (tier == ExecutionTier::Tier2Spec && HasNonEquiOrResidualPredicate(node)) {
        const bool build_is_left = IsBuildOnLeftByJoinType(node);
        const ExecNode &probe_child = build_is_left ? rhs : lhs;
        const uint64_t build_rows = build_is_left ? left_rows : right_rows;
        const uint64_t probe_rows = build_is_left ? right_rows : left_rows;

        if (ShouldUseResidualJoinBuildGroupRewrite(hw, build_rows, probe_rows) ||
            probe_child.phys_plan.residual_build_group_id > 0u) {
            if (probe_child.phys_plan.residual_build_group_id > 0u) {
                node.phys_plan.residual_build_group_id =
                    probe_child.phys_plan.residual_build_group_id;
            } else {
                ++next_residual_group_id;
                node.phys_plan.residual_build_group_id = next_residual_group_id;
                ++report.residual_build_groups;
            }
        }
    }
}

void RunSelector2Recursive(ExecNode &node,
                           const GpuHardwareCostProfile &hw,
                           ExecutionTier tier,
                           const std::string &forced_variant,
                           PhysicalPlanSelectionReport &report,
                           int depth) {
    if (depth > kMaxJoinWalkDepth) return;
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            RunSelector2Recursive(*node.children[c], hw, tier, forced_variant, report, depth + 1);
        }
    }

    node.phys_plan.use_sip_bloom = false;
    node.opt_prefer_sip_pushdown = false;
    if (tier == ExecutionTier::Tier1Base) {
        node.opt_prefer_zeromat_star = false;
        node.phys_plan.dict_meta.can_lift_join_on_codes = false;
    }

    const bool is_join =
        node.kind == ExecNodeKind::COMPARISON_JOIN || node.kind == ExecNodeKind::ANY_JOIN ||
        node.kind == ExecNodeKind::CROSS_PRODUCT || node.kind == ExecNodeKind::DELIM_JOIN ||
        node.kind == ExecNodeKind::ASOF_JOIN;
    if (!is_join) return;

    node.phys_plan.execution_tier = tier;
    if (tier == ExecutionTier::Tier1Base && IsTier2OnlyJoinForcedVariant(forced_variant)) {
        report.ok = false;
        report.error = "INELIGIBLE_FORCED_VARIANT: '" + forced_variant +
                       "' is a Tier-2 specialization and cannot run under Tier1Base";
    }

    AqeFallbackPolicy &aqe = node.phys_plan.aqe_fallback;
    aqe.allowed_join_strategies.clear();
    aqe.allow_hash_partition_fallback = true;
    aqe.allow_spill_to_host = true;
    aqe.allow_morsel_chunking = true;
    aqe.allow_tier1_downgrade = true;
    aqe.allow_side_swap = false;
    aqe.allow_runtime_sip = false;

    const uint64_t l2 = (hw.l2_cache_bytes > 0ULL) ? hw.l2_cache_bytes : kDefaultL2Bytes;
    uint64_t proven_build_bound = 0ULL;
    const DataFeatureTrust build_trust = ResolveDataFeatureTrust(node, &proven_build_bound);
    const bool build_trusted = (build_trust != DataFeatureTrust::UnverifiedEstimate);

    // 0. LOGICAL_POSITIONAL_JOIN (Tier-1 positional alignment)
    if (node.original_type == LogicalOperatorType::LOGICAL_POSITIONAL_JOIN) {
        node.phys_plan.join_strategy = JoinStrategy::NestedLoopOrRangeJoin;
        node.phys_plan.selected_variant = "join.j5_range_nlj";
        node.phys_plan.shape_encoding_policy = "scan_filter_proj";
        node.phys_plan.distribution_policy = "tier1_general";
        AppendUniqueJoinStrategy(aqe.allowed_join_strategies, JoinStrategy::NestedLoopOrRangeJoin);
        aqe.vram_trigger_bytes = std::max<uint64_t>(l2, node.phys_plan.estimated_vram_bytes * 2ULL);
        aqe.row_count_trigger = std::max<uint64_t>(65536ULL, NodeEstRows(node) * 2ULL);
        StampJoinDispatchAndGate(node, build_trust);
        return;
    }

    // 1. ASOF_JOIN (Tier-1 J8 radix sort + binary search)
    if (node.kind == ExecNodeKind::ASOF_JOIN) {
        node.phys_plan.join_strategy = JoinStrategy::AsofJoin;
        node.phys_plan.selected_variant = "join.j8_asof";
        node.phys_plan.shape_encoding_policy = "scan_filter_proj";
        node.phys_plan.distribution_policy = "tier1_general";
        AppendUniqueJoinStrategy(aqe.allowed_join_strategies, JoinStrategy::AsofJoin);
        aqe.vram_trigger_bytes = std::max<uint64_t>(l2, node.phys_plan.estimated_vram_bytes * 2ULL);
        aqe.row_count_trigger = std::max<uint64_t>(65536ULL, NodeEstRows(node) * 2ULL);
        StampJoinDispatchAndGate(node, build_trust);
        return;
    }

    // 2. DELIM_JOIN (correlated delim-distinct sink + optional Tier-2 flatten/SIP)
    if (node.kind == ExecNodeKind::DELIM_JOIN) {
        node.phys_plan.join_strategy = JoinStrategy::DelimJoin;
        node.phys_plan.selected_variant = "join.j2_chained";
        node.phys_plan.shape_encoding_policy = "scan_filter_proj";
        node.phys_plan.distribution_policy = "tier1_general";
        AppendUniqueJoinStrategy(aqe.allowed_join_strategies, JoinStrategy::DelimJoin);
        AppendUniqueJoinStrategy(aqe.allowed_join_strategies, JoinStrategy::HashJoinMaterialized);
        AppendUniqueJoinStrategy(aqe.allowed_join_strategies, JoinStrategy::HashJoinPartitioned);
        aqe.allow_side_swap = (node.join_type == JoinType::INNER);
        if (tier == ExecutionTier::Tier2Spec) {
            node.phys_plan.dict_meta.can_lift_join_on_codes = HasBinaryVarcharEquiKey(node);
            if (node.phys_plan.dict_meta.can_lift_join_on_codes) {
                node.phys_plan.shape_encoding_policy = "local_dict";
            }
            if (forced_variant.empty()) {
                const bool flattenable = IsCorrelatedSemiAntiDelimFlattenable(node);
                aqe.allow_runtime_sip = HasAnyEquiCondition(node);
                if (flattenable && build_trusted) {
                    node.phys_plan.use_sip_bloom = aqe.allow_runtime_sip;
                    node.opt_prefer_sip_pushdown = aqe.allow_runtime_sip;
                    if (aqe.allow_runtime_sip) {
                        node.phys_plan.distribution_policy = "sip_bloom_filtered";
                    }
                }
                if (aqe.allow_runtime_sip) {
                    AppendUniqueJoinStrategy(aqe.allowed_join_strategies,
                                             JoinStrategy::HashJoinSipPushdown);
                }
            }
        }
        aqe.vram_trigger_bytes = std::max<uint64_t>(l2, node.phys_plan.estimated_vram_bytes * 2ULL);
        aqe.row_count_trigger = std::max<uint64_t>(65536ULL, NodeEstRows(node) * 2ULL);
        StampJoinDispatchAndGate(node, build_trust);
        return;
    }

    // 3. CROSS_PRODUCT / ANY_JOIN / pure non-equi COMPARISON_JOIN
    const bool has_equi =
        (node.kind == ExecNodeKind::COMPARISON_JOIN) && HasAnyEquiCondition(node);
    if (!has_equi) {
        const bool is_disj_or =
            (tier == ExecutionTier::Tier2Spec) && forced_variant.empty() &&
            IsDisjunctiveOrEquiPredicate(node.join_predicate.get());
        const bool has_range =
            (node.kind == ExecNodeKind::COMPARISON_JOIN) && HasAnyRangeCondition(node);
        node.phys_plan.join_strategy = JoinStrategy::NestedLoopOrRangeJoin;
        node.phys_plan.shape_encoding_policy = "scan_filter_proj";
        node.phys_plan.distribution_policy = "tier1_general";
        if (tier == ExecutionTier::Tier2Spec && has_range &&
            forced_variant != "join.j5_range_nlj") {
            node.phys_plan.selected_variant = "join.j7_sort_merge_range";
        } else {
            node.phys_plan.selected_variant = "join.j5_range_nlj";
        }
        aqe.allow_side_swap = (node.kind == ExecNodeKind::CROSS_PRODUCT);
        AppendUniqueJoinStrategy(aqe.allowed_join_strategies, JoinStrategy::NestedLoopOrRangeJoin);
        if (is_disj_or) {
            AppendUniqueJoinStrategy(aqe.allowed_join_strategies,
                                     JoinStrategy::HashJoinMaterialized);
        }
        aqe.vram_trigger_bytes = std::max<uint64_t>(l2, node.phys_plan.estimated_vram_bytes * 2ULL);
        aqe.row_count_trigger = std::max<uint64_t>(65536ULL, NodeEstRows(node) * 2ULL);
        StampJoinDispatchAndGate(node, build_trust, is_disj_or, has_range);
        return;
    }

    // 4. Equi COMPARISON_JOIN
    uint64_t left_rows = 65536ULL;
    uint64_t right_rows = 65536ULL;
    uint32_t left_bpr = 16u;
    uint32_t right_bpr = 16u;
    if (node.children.size() >= 2u && node.children[0] && node.children[1]) {
        left_rows = NodeEstRows(*node.children[0]);
        right_rows = NodeEstRows(*node.children[1]);
        left_bpr = NodeEstRowBytes(*node.children[0]);
        right_bpr = NodeEstRowBytes(*node.children[1]);
    }
    const bool build_is_left = IsBuildOnLeftByJoinType(node);
    const uint64_t build_rows = build_is_left ? left_rows : right_rows;
    const uint64_t probe_rows = build_is_left ? right_rows : left_rows;
    const uint32_t build_bpr = build_is_left ? left_bpr : right_bpr;
    const uint32_t probe_bpr = build_is_left ? right_bpr : left_bpr;
    // Law 3 Conservative Gate: for static Class-B SIP / SMEM gating, never let heuristic
    // filter selectivity shrink build_rows below exact_row_upper_bound unless BuildSideMeasured.
    const uint64_t checked_build_rows =
        (build_trusted && build_trust != DataFeatureTrust::BuildSideMeasured &&
         proven_build_bound > 0ULL)
            ? std::max<uint64_t>(build_rows, proven_build_bound)
            : build_rows;
    const uint32_t num_keys =
        std::max<uint32_t>(1u, static_cast<uint32_t>(node.join_conditions.size()));
    const bool scalar_fixed_equi = HasScalarFixedWidthEquiKey(node);
    const bool semi_anti_dedup = IsSemiAntiDedupType(node.join_type);
    const bool replayable = ast_analysis::JoinKeysAreReplayable(node);
    const bool row_id_lookup = replayable && forced_variant.empty() &&
                               ast_analysis::LowerRowIdLookup(node, node.phys_plan.row_id_lookup);
    const bool sip_type_ok = replayable && !row_id_lookup && IsSipEligibleJoinType(node.join_type);
    const bool has_residual = HasNonEquiOrResidualPredicate(node);

    const uint64_t build_entry_bytes = static_cast<uint64_t>(build_bpr) + 16ULL;
    const uint64_t build_ht_bytes = cost_detail::ScaleBytesU64(
        cost_detail::SaturatingMulU64(std::max<uint64_t>(1ULL, build_rows), build_entry_bytes),
        2.2);
    const uint64_t checked_build_ht_bytes = cost_detail::ScaleBytesU64(
        cost_detail::SaturatingMulU64(std::max<uint64_t>(1ULL, checked_build_rows),
                                      build_entry_bytes),
        2.2);

    const uint64_t smem_cap =
        std::max<uint64_t>(static_cast<uint64_t>(hw.max_shared_mem_bytes), kDefaultSmemBytes);
    const bool smem_broadcast_ok =
        (tier == ExecutionTier::Tier2Spec) && !semi_anti_dedup && !has_residual &&
        checked_build_rows > 0ULL && checked_build_rows <= 4096ULL &&
        checked_build_ht_bytes <= cost_detail::SaturatingMulU64(smem_cap, 4ULL);

    const bool part_zeromat_ok =
        ShouldUsePartitionedZeroMatJoin(hw, build_rows, build_bpr, probe_rows);
    const bool radix_j3_preferred =
        part_zeromat_ok || (build_ht_bytes > (l2 / 2ULL) && probe_rows >= 65536ULL);

    const ExecNode *build_child_ptr =
        (node.children.size() >= 2u)
            ? (build_is_left ? node.children[0].get() : node.children[1].get())
            : nullptr;
    const ExecNode *probe_child_ptr =
        (node.children.size() >= 2u)
            ? (build_is_left ? node.children[1].get() : node.children[0].get())
            : nullptr;
    const bool unfiltered_l2_inner_build =
        (node.join_type == JoinType::INNER) && IsUnfilteredBaseScanSubtree(build_child_ptr) &&
        (build_ht_bytes <= l2);

    uint64_t eff_probe_rows = probe_rows;
    double zm_rg_keep_ratio = 1.0;
    if (forced_variant.empty() && (tier == ExecutionTier::Tier2Spec) && sip_type_ok &&
        (unfiltered_l2_inner_build || checked_build_rows == 0ULL)) {
        zm_rg_keep_ratio = EstimateMultiRgTzdbZoneMapKeepRatio(
            node, build_is_left, checked_build_rows, build_child_ptr, probe_child_ptr,
            eff_probe_rows);
    }

    // Unified latency-cost evaluation: compare SIP (ZoneMap RG Pruning + Bloom) + Probe vs
    // Direct Probe on the same millisecond scale (preserving conservative L2-unfiltered guards).
    const UnifiedJoinSipCost sip_cost = EvaluateUnifiedJoinSipCostMs(
        hw, checked_build_rows, eff_probe_rows, build_bpr, probe_bpr, num_keys, sip_type_ok,
        unfiltered_l2_inner_build, zm_rg_keep_ratio);

    const bool zm_rg_pruning_wins = (zm_rg_keep_ratio < 0.85) && sip_cost.sip_cheaper;
    const bool suppress_unfiltered_l2_sip = unfiltered_l2_inner_build && !zm_rg_pruning_wins;

    const bool bloom_sip_beneficial =
        scalar_fixed_equi &&
        !ShouldBypassHeavyJoinSetupForSmallBranch(hw, checked_build_rows, eff_probe_rows,
                                                  num_keys) &&
        EvaluateSipPushdownBenefit(hw, checked_build_rows, eff_probe_rows);

    // Law 3 Conservative Gate: static HashJoinSipPushdown is Class B (DataFeatureDependent)
    // and MUST NOT activate on UnverifiedEstimate or unverified filter-shrunk build counts.
    const bool sip_beneficial =
        forced_variant.empty() && (tier == ExecutionTier::Tier2Spec) && sip_type_ok &&
        build_trusted && !suppress_unfiltered_l2_sip && sip_cost.sip_cheaper &&
        (zm_rg_pruning_wins || bloom_sip_beneficial);

    node.phys_plan.use_sip_bloom = sip_beneficial;
    node.opt_prefer_sip_pushdown = sip_beneficial;
    if (sip_beneficial) ++report.sip_blooms_selected;

    // Dict join-key lifting strictly under Tier2Spec (cleared by Selector 5 if DictPropagation disabled).
    if (tier == ExecutionTier::Tier2Spec) {
        if (HasBinaryVarcharEquiKey(node)) {
            node.phys_plan.dict_meta.can_lift_join_on_codes = true;
        }
    } else {
        node.phys_plan.dict_meta.can_lift_join_on_codes = false;
    }

    // Strategy selection strictly honors Tier1Base (zero J1/J4/J7/SIP/ZeroMat leakage).
    if (tier == ExecutionTier::Tier1Base) {
        if (has_residual) {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
            node.phys_plan.selected_variant =
                (forced_variant == "join.j5_range_nlj") ? "join.j5_range_nlj"
                                                        : "join.j6_skew_coop";
        } else if (radix_j3_preferred) {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinPartitioned;
            node.phys_plan.selected_variant = "join.j3_radix_partitioned";
        } else {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
            node.phys_plan.selected_variant = "join.j2_chained";
        }
        // Honor Tier-1 general forced variants cleanly.
        if (forced_variant == "join.j2_chained" || forced_variant == "join.j2_chained_probe") {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
            node.phys_plan.selected_variant = forced_variant;
        } else if (forced_variant == "join.j3_radix_partitioned") {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinPartitioned;
            node.phys_plan.selected_variant = "join.j3_radix_partitioned";
        } else if (forced_variant == "join.j5_range_nlj") {
            node.phys_plan.join_strategy = JoinStrategy::NestedLoopOrRangeJoin;
            node.phys_plan.selected_variant = "join.j5_range_nlj";
        } else if (forced_variant == "join.j6_skew_coop") {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
            node.phys_plan.selected_variant = "join.j6_skew_coop";
        }
        node.phys_plan.shape_encoding_policy =
            HasNarrow32EquiKey(node) ? "packed_narrow_key32" : "scan_filter_proj";
        node.phys_plan.distribution_policy = "tier1_general";
        node.phys_plan.unified_cost_selected_ms = sip_cost.direct_ms;
        node.phys_plan.unified_cost_alt_ms = sip_cost.sip_ms;
        node.phys_plan.unified_cost_alt_strategy = "sip_bloom_probe";
    } else {
        if (node.opt_prefer_zeromat_star && build_trusted && !has_residual &&
            forced_variant.empty()) {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinZeroMatStar;
            node.phys_plan.fusion_boundary = GpuFusionBoundaryKind::FUSION_JOIN_PROBE_EXPR_AGG;
            node.phys_plan.fusion_kind = FusionBoundaryPlanKind::JoinProbeExprAgg;
            node.phys_plan.selected_variant =
                part_zeromat_ok ? "join.partitioned_zeromat"
                                : (smem_broadcast_ok ? "join.j1_broadcast" : "join.j2_chained");
        } else if (smem_broadcast_ok && forced_variant != "join.j2_chained" &&
                   forced_variant != "join.j2_chained_probe" &&
                   forced_variant != "join.j3_radix_partitioned") {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
            node.phys_plan.selected_variant = "join.j1_broadcast";
        } else if (sip_beneficial && forced_variant.empty()) {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinSipPushdown;
            node.phys_plan.selected_variant =
                radix_j3_preferred ? "join.j3_radix_partitioned" : "join.j2_chained";
        } else if (radix_j3_preferred) {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinPartitioned;
            node.phys_plan.selected_variant = "join.j3_radix_partitioned";
        } else {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
            node.phys_plan.selected_variant = "join.j2_chained";
        }

        // Honor explicit Tier-2/Tier-1 join forced_variant overrides.
        if (!forced_variant.empty()) {
            if (forced_variant == "join.j1_broadcast" ||
                forced_variant == "join.j1_smem_broadcast") {
                node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
                node.phys_plan.selected_variant = forced_variant;
            } else if (forced_variant == "join.j2_chained" ||
                       forced_variant == "join.j2_chained_probe") {
                node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
                node.phys_plan.selected_variant = forced_variant;
            } else if (forced_variant == "join.j3_radix_partitioned") {
                node.phys_plan.join_strategy = JoinStrategy::HashJoinPartitioned;
                node.phys_plan.selected_variant = "join.j3_radix_partitioned";
            } else if (forced_variant == "join.j4_semi_bloom") {
                node.phys_plan.join_strategy = JoinStrategy::HashJoinSipPushdown;
                node.phys_plan.selected_variant = "join.j4_semi_bloom";
            } else if (forced_variant == "join.j5_range_nlj") {
                node.phys_plan.join_strategy = JoinStrategy::NestedLoopOrRangeJoin;
                node.phys_plan.selected_variant = "join.j5_range_nlj";
            } else if (forced_variant == "join.j6_skew_coop") {
                node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
                node.phys_plan.selected_variant = "join.j6_skew_coop";
            } else if (forced_variant == "join.j7_sort_merge_range" ||
                       forced_variant == "join.j7_range_sort_merge") {
                node.phys_plan.join_strategy = JoinStrategy::NestedLoopOrRangeJoin;
                node.phys_plan.selected_variant = "join.j7_sort_merge_range";
            } else if (forced_variant == "join.partitioned_zeromat") {
                node.phys_plan.join_strategy = JoinStrategy::HashJoinZeroMatStar;
                node.phys_plan.fusion_boundary = GpuFusionBoundaryKind::FUSION_JOIN_PROBE_EXPR_AGG;
                node.phys_plan.fusion_kind = FusionBoundaryPlanKind::JoinProbeExprAgg;
                node.opt_prefer_zeromat_star = true;
                node.phys_plan.selected_variant = "join.partitioned_zeromat";
            }
        }

        // Stamp explicit two-layer taxonomy & unified SIP vs Direct Probe costs.
        if (node.phys_plan.join_strategy == JoinStrategy::HashJoinZeroMatStar) {
            node.phys_plan.shape_encoding_policy = "zeromat_shape";
            node.phys_plan.distribution_policy = "zeromat_dim_bounded";
        } else if (node.phys_plan.dict_meta.can_lift_join_on_codes) {
            node.phys_plan.shape_encoding_policy = "local_dict";
        } else if (HasNarrow32EquiKey(node)) {
            node.phys_plan.shape_encoding_policy = "packed_narrow_key32";
        } else {
            node.phys_plan.shape_encoding_policy = "scan_filter_proj";
        }

        if (node.phys_plan.join_strategy != JoinStrategy::HashJoinZeroMatStar) {
            if (sip_beneficial ||
                node.phys_plan.join_strategy == JoinStrategy::HashJoinSipPushdown) {
                node.phys_plan.distribution_policy = "sip_bloom_filtered";
                node.phys_plan.unified_cost_selected_ms = sip_cost.sip_ms;
                node.phys_plan.unified_cost_alt_ms = sip_cost.direct_ms;
                node.phys_plan.unified_cost_alt_strategy = "direct_probe";
            } else {
                node.phys_plan.distribution_policy =
                    suppress_unfiltered_l2_sip
                        ? "sip_suppressed_unfiltered_l2"
                        : (radix_j3_preferred ? "radix_partitioned_j3" : "tier1_general");
                node.phys_plan.unified_cost_selected_ms = sip_cost.direct_ms;
                node.phys_plan.unified_cost_alt_ms = sip_cost.sip_ms;
                node.phys_plan.unified_cost_alt_strategy = "sip_bloom_probe";
            }
        }
    }

    // Pre-authorized fail-closed AqeFallbackPolicy:
    // `allow_side_swap` is STRICTLY true ONLY for INNER / CROSS (NEVER SEMI/ANTI/LEFT/RIGHT/MARK).
    aqe.allow_side_swap = (node.join_type == JoinType::INNER);
    aqe.allow_runtime_sip =
        (tier == ExecutionTier::Tier2Spec) && sip_type_ok && !suppress_unfiltered_l2_sip &&
        HasAnyEquiCondition(node) && forced_variant.empty();
    aqe.vram_trigger_bytes = std::max<uint64_t>(l2, build_ht_bytes * 2ULL);
    aqe.row_count_trigger = std::max<uint64_t>(65536ULL, build_rows * 4ULL);

    AppendUniqueJoinStrategy(aqe.allowed_join_strategies, JoinStrategy::HashJoinMaterialized);
    AppendUniqueJoinStrategy(aqe.allowed_join_strategies, JoinStrategy::HashJoinPartitioned);
    if (has_residual) {
        AppendUniqueJoinStrategy(aqe.allowed_join_strategies, JoinStrategy::NestedLoopOrRangeJoin);
    }
    if (tier == ExecutionTier::Tier2Spec) {
        if (sip_type_ok && HasAnyEquiCondition(node)) {
            AppendUniqueJoinStrategy(aqe.allowed_join_strategies,
                                     JoinStrategy::HashJoinSipPushdown);
        }
        if (!has_residual) {
            AppendUniqueJoinStrategy(aqe.allowed_join_strategies,
                                     JoinStrategy::HashJoinZeroMatStar);
        }
    }
    StampJoinDispatchAndGate(node, build_trust);
    if (row_id_lookup) node.phys_plan.join_dispatch = JoinDispatchKind::RowIdPointLookup;
}

} // namespace

void RunSelector1JoinOrderAndResidualGroup(ExecNode &root,
                                           const GpuHardwareCostProfile &hw,
                                           ExecutionTier tier,
                                           PhysicalPlanSelectionReport &report) {
    uint32_t next_residual_group_id = 0u;
    RunSelector1Recursive(root, hw, tier, next_residual_group_id, report, 0);
}

void RunSelector2JoinStrategyAndSip(ExecNode &root,
                                    const GpuHardwareCostProfile &hw,
                                    ExecutionTier tier,
                                    const std::string &forced_variant,
                                    PhysicalPlanSelectionReport &report) {
    RunSelector2Recursive(root, hw, tier, forced_variant, report, 0);
}

} // namespace physical_selectors
} // namespace tenzza
} // namespace duckdb
