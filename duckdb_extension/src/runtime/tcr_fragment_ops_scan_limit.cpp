// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU operators for:
//   - F11: Unsorted Scan + Filter + LIMIT [OFFSET] per-RG early-stop on multi-RG `.tzdb` tables
//   - F12: Filter + inline E3 expression sort key + Top-N / Order-By via
//          `tqex_sort_v2_multi_key_expr_filtered_v1`
// Strict -std=c++11.

#include "runtime/tcr_fragment_ops_scan_limit.hpp"

#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "runtime/c_abi_bridge.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/table_cache_invalidation.hpp"
#include "runtime/tcr_fragment_ops_agg_ext.hpp"
#include "runtime/tcr_primitives_api.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"
#include "tqex/execution/row_group_pruner.hpp"
#include "tqex_gpu_column_store_c_api.h"
#include "tqex_tzdb_format.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table/table_scan.hpp"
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
#include "duckdb/storage/data_table.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tqex {

// Defined in tcr_fragment_executor.cpp & tcr_fragment_ops_a.cpp.
bool IsHostBackedTcrTable(const TcrDeviceTable &tbl);
void EnsureHostTableUploadedToGpu(TcrExecRuntimeState &state, TcrDeviceTable &tbl);
TcrDeviceTable ExecuteProjectionNodeWithInput(TcrExecRuntimeState &state, const TcrExecNode &node,
                                              TcrDeviceTable input);

namespace {

inline uint64_t PackColumnBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}

TcrDeviceTable MakeEmptyScanLimitTable(const vector<LogicalType> &types,
                                       const vector<ColumnBinding> &bindings, int32_t device_id) {
    TcrDeviceTable empty;
    empty.row_count = 0ULL;
    empty.device_id = device_id;
    empty.bindings = bindings;
    empty.columns.reserve(types.size());
    for (size_t c = 0u; c < types.size(); ++c) {
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[c], dt)) {
            dt = TQEX_TCR_I64;
        }
        empty.columns.push_back(AllocateDeviceColumn(types[c], dt, 0ULL, 0ULL, true, device_id));
    }
    return empty;
}

bool IsTableReadOnlyCheckpointed(ClientContext &client, DuckTableEntry &dt) {
    return IsTableCleanForGpuResidentCache(client, dt);
}

// ============================================================================
// F11 Helpers: Per-RG `.tzdb` ZoneMap Pruning & Batch Decode -> GPU Upload
// ============================================================================

struct EarlyStopColSpec {
    idx_t rel_col_idx;
    uint32_t tzdb_col_idx;
    bool is_row_id;
    bool is_varchar;
    LogicalType logical_type;
    TqexTcrDType dtype;

    EarlyStopColSpec()
        : rel_col_idx(0),
          tzdb_col_idx(0u),
          is_row_id(false),
          is_varchar(false),
          logical_type(LogicalType::BIGINT),
          dtype(TQEX_TCR_I64) {}
};

struct EarlyStopZmPred {
    enum Kind { CMP = 0, IS_NULL = 1, IS_NOT_NULL = 2, IN_LIST = 3 };
    Kind kind;
    uint32_t tzdb_col_idx;
    LogicalType col_type;
    ExpressionType cmp_type;
    Value cmp_val;
    std::vector<Value> in_vals;

    EarlyStopZmPred()
        : kind(CMP),
          tzdb_col_idx(0u),
          col_type(LogicalType::BIGINT),
          cmp_type(ExpressionType::COMPARE_EQUAL) {}
};

void FlattenAndConjuncts(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (conj.children[i]) {
                FlattenAndConjuncts(*conj.children[i], out);
            }
        }
        return;
    }
    out.push_back(&expr);
}

ExpressionType FlipComparisonDir(ExpressionType t) {
    switch (t) {
    case ExpressionType::COMPARE_LESSTHAN:
        return ExpressionType::COMPARE_GREATERTHAN;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    case ExpressionType::COMPARE_GREATERTHAN:
        return ExpressionType::COMPARE_LESSTHAN;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        return ExpressionType::COMPARE_LESSTHANOREQUALTO;
    default:
        return t;
    }
}

void ExtractZmPredsFromExprs(const vector<unique_ptr<Expression>> &exprs,
                             const vector<ColumnBinding> &scan_out_bindings,
                             const std::vector<EarlyStopColSpec> &scan_out_specs,
                             std::vector<EarlyStopZmPred> &out_preds) {
    std::unordered_map<uint64_t, size_t> bind_to_slot;
    bind_to_slot.reserve(scan_out_bindings.size());
    for (size_t i = 0u; i < scan_out_bindings.size() && i < scan_out_specs.size(); ++i) {
        bind_to_slot[PackColumnBindingKey(scan_out_bindings[i])] = i;
    }

    auto resolve_col = [&](const Expression &e, size_t &slot_out) -> bool {
        if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                bind_to_slot.find(PackColumnBindingKey(cr.binding));
            if (it != bind_to_slot.end() && !scan_out_specs[it->second].is_row_id) {
                slot_out = it->second;
                return true;
            }
            return false;
        }
        if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
            if (br.index < scan_out_specs.size() && !scan_out_specs[br.index].is_row_id) {
                slot_out = static_cast<size_t>(br.index);
                return true;
            }
            return false;
        }
        return false;
    };

    std::vector<const Expression *> flat;
    for (size_t i = 0u; i < exprs.size(); ++i) {
        if (exprs[i]) {
            FlattenAndConjuncts(*exprs[i], flat);
        }
    }

    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (!e || e->IsVolatile() || e->HasSubquery() || ExprContainsErrorFunction(*e)) {
            continue;
        }
        if (e->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
            const BoundComparisonExpression &cmp = e->Cast<BoundComparisonExpression>();
            if (!cmp.left || !cmp.right) {
                continue;
            }
            size_t slot = 0u;
            if (resolve_col(*cmp.left, slot) &&
                cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const Value &v = cmp.right->Cast<BoundConstantExpression>().value;
                if (!v.IsNull() && v.type() == scan_out_specs[slot].logical_type) {
                    EarlyStopZmPred p;
                    p.kind = EarlyStopZmPred::CMP;
                    p.tzdb_col_idx = scan_out_specs[slot].tzdb_col_idx;
                    p.col_type = scan_out_specs[slot].logical_type;
                    p.cmp_type = cmp.type;
                    p.cmp_val = v;
                    out_preds.push_back(std::move(p));
                }
            } else if (resolve_col(*cmp.right, slot) &&
                       cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const Value &v = cmp.left->Cast<BoundConstantExpression>().value;
                if (!v.IsNull() && v.type() == scan_out_specs[slot].logical_type) {
                    EarlyStopZmPred p;
                    p.kind = EarlyStopZmPred::CMP;
                    p.tzdb_col_idx = scan_out_specs[slot].tzdb_col_idx;
                    p.col_type = scan_out_specs[slot].logical_type;
                    p.cmp_type = FlipComparisonDir(cmp.type);
                    p.cmp_val = v;
                    out_preds.push_back(std::move(p));
                }
            }
        } else if (e->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
            const BoundOperatorExpression &op = e->Cast<BoundOperatorExpression>();
            const ExpressionType et = op.GetExpressionType();
            if ((et == ExpressionType::OPERATOR_IS_NULL ||
                 et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
                op.children.size() == 1u && op.children[0]) {
                size_t slot = 0u;
                if (resolve_col(*op.children[0], slot)) {
                    EarlyStopZmPred p;
                    p.kind = (et == ExpressionType::OPERATOR_IS_NULL)
                                 ? EarlyStopZmPred::IS_NULL
                                 : EarlyStopZmPred::IS_NOT_NULL;
                    p.tzdb_col_idx = scan_out_specs[slot].tzdb_col_idx;
                    p.col_type = scan_out_specs[slot].logical_type;
                    out_preds.push_back(std::move(p));
                }
            } else if (et == ExpressionType::COMPARE_IN && op.children.size() >= 2u &&
                       op.children[0]) {
                size_t slot = 0u;
                if (resolve_col(*op.children[0], slot)) {
                    bool all_const = true;
                    std::vector<Value> vals;
                    vals.reserve(op.children.size() - 1u);
                    for (size_t c = 1u; c < op.children.size(); ++c) {
                        if (!op.children[c] ||
                            op.children[c]->GetExpressionClass() !=
                                ExpressionClass::BOUND_CONSTANT) {
                            all_const = false;
                            break;
                        }
                        const Value &v = op.children[c]->Cast<BoundConstantExpression>().value;
                        if (v.IsNull() || v.type() != scan_out_specs[slot].logical_type) {
                            all_const = false;
                            break;
                        }
                        vals.push_back(v);
                    }
                    if (all_const && !vals.empty()) {
                        EarlyStopZmPred p;
                        p.kind = EarlyStopZmPred::IN_LIST;
                        p.tzdb_col_idx = scan_out_specs[slot].tzdb_col_idx;
                        p.col_type = scan_out_specs[slot].logical_type;
                        p.in_vals = std::move(vals);
                        out_preds.push_back(std::move(p));
                    }
                }
            }
        }
    }
}

void CopyValidityBitsRange(const uint64_t *src_bits_or_null, uint64_t src_rows,
                           uint64_t dst_row_offset, std::vector<uint64_t> &dst_bits,
                           bool &any_null_out) {
    if (src_bits_or_null == nullptr) {
        for (uint64_t r = 0ULL; r < src_rows; ++r) {
            const uint64_t d = dst_row_offset + r;
            dst_bits[static_cast<size_t>(d >> 6u)] |= (1ULL << (d & 63u));
        }
        return;
    }
    for (uint64_t r = 0ULL; r < src_rows; ++r) {
        const bool valid = ((src_bits_or_null[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL;
        if (valid) {
            const uint64_t d = dst_row_offset + r;
            dst_bits[static_cast<size_t>(d >> 6u)] |= (1ULL << (d & 63u));
        } else {
            any_null_out = true;
        }
    }
}

bool LoadTzdbRgBatchColumnToGpu(const TzdbTableHandle &tz, const EarlyStopColSpec &spec,
                                const std::vector<uint32_t> &rg_ids, uint64_t total_rows,
                                int32_t device_id, TcrDeviceColumn &col_out) {
    if (total_rows == 0ULL) {
        col_out = AllocateDeviceColumn(spec.logical_type, spec.dtype, 0ULL, 0ULL, true, device_id);
        return true;
    }
    if (spec.is_row_id) {
        std::vector<int64_t> h_rids(static_cast<size_t>(total_rows));
        uint64_t dst = 0ULL;
        for (size_t i = 0u; i < rg_ids.size(); ++i) {
            const uint32_t rg = rg_ids[i];
            const uint64_t start = tz.row_start(rg);
            const uint32_t cnt = tz.row_count(rg);
            for (uint32_t r = 0u; r < cnt; ++r) {
                h_rids[static_cast<size_t>(dst++)] =
                    static_cast<int64_t>(start + static_cast<uint64_t>(r));
            }
        }
        col_out = AllocateDeviceColumn(spec.logical_type, TQEX_TCR_I64, total_rows, 0ULL, false,
                                       device_id);
        col_out.has_nulls = false;
        col_out.data.CopyFromHost(&h_rids[0], total_rows * sizeof(int64_t));
        return true;
    }

    const uint64_t valid_words = BitmaskWordCount(total_rows);
    std::vector<uint64_t> h_valid(static_cast<size_t>(valid_words), 0ULL);
    bool any_null = false;
    std::string err;

    if (!spec.is_varchar) {
        const uint64_t elem_w = TcrDTypeElementBytes(spec.dtype);
        const TzdbColSchema &sc = tz.col_schema(spec.tzdb_col_idx);
        if (elem_w == 0ULL || static_cast<uint64_t>(sc.type_width) != elem_w) {
            return false;
        }
        std::vector<uint8_t> h_vals(static_cast<size_t>(total_rows * elem_w), 0u);
        uint64_t row_off = 0ULL;
        for (size_t i = 0u; i < rg_ids.size(); ++i) {
            const uint32_t rg = rg_ids[i];
            const uint32_t cnt = tz.row_count(rg);
            if (cnt == 0u) {
                continue;
            }
            const TzdbChunkDesc &cd = tz.chunk(spec.tzdb_col_idx, rg);
            std::vector<uint64_t> rg_valid(static_cast<size_t>(BitmaskWordCount(cnt)), ~0ULL);
            if (!tz.DecodeFixedRgCpu(spec.tzdb_col_idx, rg,
                                     &h_vals[static_cast<size_t>(row_off * elem_w)],
                                     &rg_valid[0], err, false, true)) {
                return false;
            }
            if (cd.validity_mode == TZDB_VAL_ALL_VALID) {
                CopyValidityBitsRange(nullptr, cnt, row_off, h_valid, any_null);
            } else {
                CopyValidityBitsRange(&rg_valid[0], cnt, row_off, h_valid, any_null);
            }
            row_off += cnt;
        }
        col_out = AllocateDeviceColumn(spec.logical_type, spec.dtype, total_rows, 0ULL, any_null,
                                       device_id);
        col_out.has_nulls = any_null;
        col_out.data.CopyFromHost(&h_vals[0], total_rows * elem_w);
        if (any_null) {
            col_out.valid_bits.CopyFromHost(&h_valid[0], valid_words * sizeof(uint64_t));
        }
        return true;
    }

    // VARCHAR column: decode each RG and concatenate offsets, lengths, bytes, and validity bits.
    std::vector<uint32_t> h_offs;
    std::vector<uint32_t> h_lens;
    std::vector<uint8_t> h_bytes;
    h_offs.reserve(static_cast<size_t>(total_rows) + 1u);
    h_lens.reserve(static_cast<size_t>(total_rows));
    h_offs.push_back(0u);
    uint64_t row_off = 0ULL;
    uint64_t byte_off = 0ULL;

    for (size_t i = 0u; i < rg_ids.size(); ++i) {
        const uint32_t rg = rg_ids[i];
        const uint32_t cnt = tz.row_count(rg);
        if (cnt == 0u) {
            continue;
        }
        std::vector<uint32_t> rg_offs;
        std::vector<uint8_t> rg_bytes;
        std::vector<uint64_t> rg_valid;
        if (!tz.DecodeVarcharRgCpu(spec.tzdb_col_idx, rg, rg_offs, rg_bytes, rg_valid, err, false,
                                   true)) {
            return false;
        }
        if (rg_offs.size() < static_cast<size_t>(cnt) + 1u) {
            return false;
        }
        if (byte_off + static_cast<uint64_t>(rg_bytes.size()) >
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint32_t base_b = static_cast<uint32_t>(byte_off);
        for (uint32_t r = 0u; r < cnt; ++r) {
            const uint32_t len = rg_offs[r + 1u] - rg_offs[r];
            h_lens.push_back(len);
            h_offs.push_back(base_b + rg_offs[r + 1u]);
        }
        if (!rg_bytes.empty()) {
            h_bytes.insert(h_bytes.end(), rg_bytes.begin(), rg_bytes.end());
            byte_off += static_cast<uint64_t>(rg_bytes.size());
        }
        if (rg_valid.empty()) {
            CopyValidityBitsRange(nullptr, cnt, row_off, h_valid, any_null);
        } else {
            CopyValidityBitsRange(&rg_valid[0], cnt, row_off, h_valid, any_null);
        }
        row_off += cnt;
    }

    col_out = AllocateDeviceColumn(spec.logical_type, TQEX_TCR_VARCHAR, total_rows, byte_off,
                                   any_null, device_id);
    col_out.has_nulls = any_null;
    col_out.byte_count = byte_off;
    if (byte_off > 0ULL) {
        col_out.data.CopyFromHost(&h_bytes[0], byte_off);
    }
    col_out.offsets.CopyFromHost(&h_offs[0], (total_rows + 1ULL) * sizeof(uint32_t));
    col_out.lengths.CopyFromHost(&h_lens[0], total_rows * sizeof(uint32_t));
    if (any_null) {
        col_out.valid_bits.CopyFromHost(&h_valid[0], valid_words * sizeof(uint64_t));
    }
    return true;
}

bool ApplyFilterMaskAndCompact(TcrExecRuntimeState &state, TcrDeviceTable &tbl,
                               const vector<unique_ptr<Expression>> &preds) {
    if (tbl.row_count == 0ULL || preds.empty()) {
        return true;
    }
    TcrDeviceColumn pred_col =
        EvaluateConjunctionOnGpu(state, tbl, preds, ExprLoweringSite::WHERE_FILTER);
    if (pred_col.dtype != TQEX_TCR_BOOL) {
        pred_col = CastColumnOnGpu(state, pred_col, LogicalType::BOOLEAN);
    }
    TcrDeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
    tbl.has_filter_bitmask = true;
    tbl.filter_bitmask = std::move(fbits);
    tbl.has_filter_surviving_count = false;
    tbl.filter_surviving_count = 0ULL;
    tbl.filter_surviving_row_ids.Reset();
    EnsureCompactedOnGpu(tbl, state.device_id);
    return true;
}

// ============================================================================
// F12 Helpers: Inline E3 Expression Sort Key Lowering & Projection Peeling
// ============================================================================

bool IsBareColRefExpr(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    return cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF;
}

bool IsSafeWideningNonThrowingCast(const LogicalType &src, const LogicalType &dst) {
    if (src == dst) {
        return true;
    }
    const LogicalTypeId sid = src.id();
    const LogicalTypeId did = dst.id();
    const bool src_signed = (sid == LogicalTypeId::TINYINT || sid == LogicalTypeId::SMALLINT ||
                             sid == LogicalTypeId::INTEGER || sid == LogicalTypeId::BIGINT ||
                             sid == LogicalTypeId::HUGEINT);
    const bool src_unsigned = (sid == LogicalTypeId::UTINYINT || sid == LogicalTypeId::USMALLINT ||
                               sid == LogicalTypeId::UINTEGER || sid == LogicalTypeId::UBIGINT ||
                               sid == LogicalTypeId::UHUGEINT);
    const bool src_float = (sid == LogicalTypeId::FLOAT || sid == LogicalTypeId::DOUBLE);
    const bool src_numeric = src_signed || src_unsigned || src_float ||
                             sid == LogicalTypeId::DECIMAL || sid == LogicalTypeId::BOOLEAN;
    if (did == LogicalTypeId::VARCHAR) {
        return src_numeric || sid == LogicalTypeId::DATE || sid == LogicalTypeId::TIMESTAMP ||
               sid == LogicalTypeId::TIMESTAMP_SEC || sid == LogicalTypeId::TIMESTAMP_MS ||
               sid == LogicalTypeId::TIMESTAMP_NS || sid == LogicalTypeId::VARCHAR;
    }
    if (did == LogicalTypeId::BOOLEAN) {
        return src_numeric;
    }
    if (did == LogicalTypeId::DOUBLE) {
        return src_numeric;
    }
    if (did == LogicalTypeId::FLOAT) {
        return src_signed || src_unsigned || sid == LogicalTypeId::FLOAT ||
               sid == LogicalTypeId::BOOLEAN;
    }
    if (sid == LogicalTypeId::TINYINT) {
        return did == LogicalTypeId::SMALLINT || did == LogicalTypeId::INTEGER ||
               did == LogicalTypeId::BIGINT || did == LogicalTypeId::HUGEINT;
    }
    if (sid == LogicalTypeId::SMALLINT) {
        return did == LogicalTypeId::INTEGER || did == LogicalTypeId::BIGINT ||
               did == LogicalTypeId::HUGEINT;
    }
    if (sid == LogicalTypeId::INTEGER) {
        return did == LogicalTypeId::BIGINT || did == LogicalTypeId::HUGEINT;
    }
    if (sid == LogicalTypeId::BIGINT) {
        return did == LogicalTypeId::HUGEINT;
    }
    if (sid == LogicalTypeId::UTINYINT) {
        return did == LogicalTypeId::USMALLINT || did == LogicalTypeId::UINTEGER ||
               did == LogicalTypeId::UBIGINT || did == LogicalTypeId::UHUGEINT ||
               did == LogicalTypeId::SMALLINT || did == LogicalTypeId::INTEGER ||
               did == LogicalTypeId::BIGINT || did == LogicalTypeId::HUGEINT;
    }
    if (sid == LogicalTypeId::USMALLINT) {
        return did == LogicalTypeId::UINTEGER || did == LogicalTypeId::UBIGINT ||
               did == LogicalTypeId::UHUGEINT || did == LogicalTypeId::INTEGER ||
               did == LogicalTypeId::BIGINT || did == LogicalTypeId::HUGEINT;
    }
    if (sid == LogicalTypeId::UINTEGER) {
        return did == LogicalTypeId::UBIGINT || did == LogicalTypeId::UHUGEINT ||
               did == LogicalTypeId::BIGINT || did == LogicalTypeId::HUGEINT;
    }
    if (sid == LogicalTypeId::UBIGINT) {
        return did == LogicalTypeId::UHUGEINT || did == LogicalTypeId::HUGEINT;
    }
    if (sid == LogicalTypeId::DATE && did == LogicalTypeId::TIMESTAMP) {
        return true;
    }
    if (sid == LogicalTypeId::TIMESTAMP && did == LogicalTypeId::DATE) {
        return true;
    }
    return false;
}

bool IsGuaranteedNonThrowingProjExprRec(const Expression &expr, int depth) {
    if (depth > 32 || expr.IsVolatile() || expr.HasSubquery() || ExprContainsErrorFunction(expr)) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_CONSTANT) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &cj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < cj.children.size(); ++i) {
            if (!cj.children[i] || !IsGuaranteedNonThrowingProjExprRec(*cj.children[i], depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        return cmp.left && cmp.right &&
               IsGuaranteedNonThrowingProjExprRec(*cmp.left, depth + 1) &&
               IsGuaranteedNonThrowingProjExprRec(*cmp.right, depth + 1);
    }
    if (cls == ExpressionClass::BOUND_BETWEEN) {
        const BoundBetweenExpression &bt = expr.Cast<BoundBetweenExpression>();
        return bt.input && bt.lower && bt.upper &&
               IsGuaranteedNonThrowingProjExprRec(*bt.input, depth + 1) &&
               IsGuaranteedNonThrowingProjExprRec(*bt.lower, depth + 1) &&
               IsGuaranteedNonThrowingProjExprRec(*bt.upper, depth + 1);
    }
    if (cls == ExpressionClass::BOUND_CASE) {
        const BoundCaseExpression &cs = expr.Cast<BoundCaseExpression>();
        for (size_t i = 0u; i < cs.case_checks.size(); ++i) {
            if (!cs.case_checks[i].when_expr || !cs.case_checks[i].then_expr ||
                !IsGuaranteedNonThrowingProjExprRec(*cs.case_checks[i].when_expr, depth + 1) ||
                !IsGuaranteedNonThrowingProjExprRec(*cs.case_checks[i].then_expr, depth + 1)) {
                return false;
            }
        }
        return !cs.else_expr || IsGuaranteedNonThrowingProjExprRec(*cs.else_expr, depth + 1);
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et != ExpressionType::OPERATOR_NOT && et != ExpressionType::OPERATOR_IS_NULL &&
            et != ExpressionType::OPERATOR_IS_NOT_NULL && et != ExpressionType::OPERATOR_COALESCE &&
            et != ExpressionType::COMPARE_IN && et != ExpressionType::COMPARE_NOT_IN) {
            return false;
        }
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (!op.children[i] || !IsGuaranteedNonThrowingProjExprRec(*op.children[i], depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (cls == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child || !IsGuaranteedNonThrowingProjExprRec(*ce.child, depth + 1)) {
            return false;
        }
        if (ce.try_cast) {
            return true;
        }
        return IsSafeWideningNonThrowingCast(ce.child->return_type, ce.return_type);
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i] || !IsGuaranteedNonThrowingProjExprRec(*fn.children[i], depth + 1)) {
                return false;
            }
        }
        const std::string ln = StringUtil::Lower(fn.function.name);
        const LogicalTypeId ret_id = fn.return_type.id();
        const bool ret_float = (ret_id == LogicalTypeId::FLOAT || ret_id == LogicalTypeId::DOUBLE);
        if (ret_float && (ln == "+" || ln == "-" || ln == "*" || ln == "/" || ln == "abs" ||
                          ln == "sign" || ln == "floor" || ln == "ceil" || ln == "ceiling" ||
                          ln == "trunc")) {
            return true;
        }
        if (ln == "&" || ln == "|" || ln == "xor" || ln == "~" || ln == ">>" || ln == "greatest" ||
            ln == "least" || ln == "coalesce" || ln == "nullif" || ln == "isnull" ||
            ln == "isnotnull" || ln == "not" || ln == "hash" || ln == "md5" || ln == "sha256") {
            return true;
        }
        if (ln == "length" || ln == "strlen" || ln == "octet_length" || ln == "bit_length" ||
            ln == "char_length" || ln == "character_length" || ln == "ascii" || ln == "unicode" ||
            ln == "lower" || ln == "lcase" || ln == "upper" || ln == "ucase" || ln == "trim" ||
            ln == "ltrim" || ln == "rtrim" || ln == "btrim" || ln == "substr" ||
            ln == "substring" || ln == "left" || ln == "right" || ln == "prefix" ||
            ln == "suffix" || ln == "contains" || ln == "strpos" || ln == "instr" ||
            ln == "position" || ln == "concat" || ln == "concat_ws" || ln == "||" ||
            ln == "replace" || ln == "reverse" || ln == "~~" || ln == "!~~" || ln == "~~*" ||
            ln == "!~~*" || ln == "like_escape" || ln == "ilike_escape" || ln == "glob") {
            return true;
        }
        if ((ln == "regexp_replace" || ln == "regexp_matches" || ln == "regexp_extract") &&
            fn.children.size() >= 2u && fn.children[1] &&
            fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            return true;
        }
        if (ln == "year" || ln == "month" || ln == "day" || ln == "hour" || ln == "minute" ||
            ln == "second" || ln == "dayofweek" || ln == "dow" || ln == "dayofyear" ||
            ln == "doy" || ln == "week" || ln == "quarter" || ln == "epoch") {
            return true;
        }
        if ((ln == "date_trunc" || ln == "datetrunc" || ln == "date_part" || ln == "datepart" ||
             ln == "extract") &&
            !fn.children.empty() && fn.children[0] &&
            fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            return true;
        }
        return false;
    }
    return false;
}

bool IsGuaranteedNonThrowingProjExpr(const Expression &expr) {
    return IsGuaranteedNonThrowingProjExprRec(expr, 0);
}

bool IsWarmResidentOrNonTzdbScan(TcrExecRuntimeState &state, const TcrExecNode &scan_node) {
    if (scan_node.kind != TcrExecNodeKind::SEQ_SCAN || !scan_node.bind_data) {
        return true;
    }
    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (!tz && scan_node.table_function.name == "seq_scan") {
        TableScanBindData &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            DuckTableEntry &dt = bind.table.Cast<DuckTableEntry>();
            if (IsTableReadOnlyCheckpointed(state.exec_ctx.client, dt)) {
                tz = FindTzdbForDuckTable(state.exec_ctx.client, dt);
            }
        }
    }
    if (!tz) {
        return true;
    }
    const tqex_gpu_store::GpuColumnStoreAPI *store =
        NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (state.device_id != 0 || store == nullptr || store->has_col == nullptr) {
        return false;
    }
    const bool use_proj_ids = !scan_node.projection_ids.empty();
    for (size_t i = 0u; i < scan_node.output_bindings.size(); ++i) {
        const idx_t rel_col = use_proj_ids ? scan_node.projection_ids[i] : static_cast<idx_t>(i);
        if (rel_col >= scan_node.column_ids.size()) {
            return false;
        }
        const ColumnIndex &ci = scan_node.column_ids[rel_col];
        if (ci.IsRowIdColumn()) {
            continue;
        }
        if (ci.IsVirtualColumn()) {
            return false;
        }
        const tqex_gpu_store::ColKey ck{
            tz->table_hash(), tz->total_rows(), static_cast<uint32_t>(ci.GetPrimaryIndex()), 0u};
        if (store->has_col(ck) == tqex_gpu_store::COL_ABSENT) {
            return false;
        }
    }
    return true;
}

// Evaluates a FILTER node beneath Top-N into a lazy 1-bit/row `filter_bitmask` table without
// eagerly compacting wide payload columns (e.g. compressed VARCHAR store-refs).
bool TryCountBitmaskSetBitsScanLimitOnGpu(TcrExecRuntimeState &state,
                                          const TcrDeviceBuffer &bitmask, uint64_t row_count,
                                          uint64_t &count_out) {
    count_out = 0ULL;
    if (row_count == 0ULL || bitmask.Empty()) {
        return true;
    }
    if (row_count >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggV2()) {
        return false;
    }

    TqexTcrColumnView in_view;
    std::memset(&in_view, 0, sizeof(in_view));
    in_view.data = bitmask.Data();
    in_view.valid_bits = bitmask.As<uint64_t>();
    in_view.row_count = row_count;
    in_view.dtype = TQEX_TCR_U8;
    in_view.storage_kind = TQEX_TCR_STORAGE_FLAT;
    in_view.has_nulls = 1u;

    TqexTcrTableDesc in_desc;
    std::memset(&in_desc, 0, sizeof(in_desc));
    in_desc.num_cols = 1u;
    in_desc.row_count = row_count;
    in_desc.cols = &in_view;

    TqexGroupAggSpec agg_spec;
    std::memset(&agg_spec, 0, sizeof(agg_spec));
    agg_spec.agg_op = TQEX_GAGG_OP_COUNT;
    agg_spec.value_col_idx = 0u;
    agg_spec.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;

    TqexGroupAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TQEX_GAGG_VARIANT_A0_TREE_RLE;
    plan.num_keys = 0u;
    plan.num_aggs = 1u;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.aggs = &agg_spec;

    TcrDeviceColumn out_cnt =
        AllocateDeviceColumn(LogicalType::BIGINT, TQEX_TCR_I64, 1ULL, 0ULL, true, state.device_id);
    TqexTcrColumnView out_view = out_cnt.MakeMutableView();
    TcrDeviceBuffer d_rep(sizeof(uint32_t), state.device_id);

    TqexGroupAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));
    res_desc.capacity_groups = 1ULL;
    res_desc.d_rep_row_ids_out = d_rep.As<uint32_t>();
    res_desc.out_agg_cols = &out_view;

    const int32_t rc = api.grouped_agg_v2_eval(&in_desc, &plan, &res_desc, state.device_id);
    if (rc != TQEX_GAGG_OK || res_desc.out_num_groups != 1ULL) {
        return false;
    }
    state.RecordKernelLaunch(1ULL);

    int64_t cnt_val = 0LL;
    out_cnt.data.CopyToHost(&cnt_val, sizeof(int64_t));
    count_out = (cnt_val > 0LL) ? static_cast<uint64_t>(cnt_val) : 0ULL;
    return true;
}

bool TryExecuteLazyFilterForTopN(TcrExecRuntimeState &state, const TcrExecNode &flt_node,
                                 TcrDeviceTable &out_table) {
    if (flt_node.kind != TcrExecNodeKind::FILTER || flt_node.children.size() != 1u ||
        !flt_node.children[0] || flt_node.expressions.empty()) {
        return false;
    }
    for (size_t i = 0u; i < flt_node.expressions.size(); ++i) {
        if (flt_node.expressions[i] && ExprContainsErrorFunction(*flt_node.expressions[i])) {
            return false;
        }
    }
    const TcrExecNode &flt_child = *flt_node.children[0];
    if (flt_child.kind != TcrExecNodeKind::SEQ_SCAN ||
        !IsWarmResidentOrNonTzdbScan(state, flt_child)) {
        return false;
    }

    TcrDeviceTable scan_tbl = ExecuteTcrExecNode(state, flt_child);
    if (IsHostBackedTcrTable(scan_tbl)) {
        EnsureHostTableUploadedToGpu(state, scan_tbl);
    }
    if (scan_tbl.row_count == 0ULL) {
        out_table =
            MakeEmptyScanLimitTable(flt_node.output_types, flt_node.output_bindings, state.device_id);
        return true;
    }

    TcrDeviceColumn pred_col;
    if (scan_tbl.has_filter_bitmask) {
        try {
            pred_col = EvaluateConjunctionOnGpu(state, scan_tbl, flt_node.expressions,
                                                ExprLoweringSite::WHERE_FILTER);
        } catch (const OutOfRangeException &) {
            EnsureCompactedOnGpu(scan_tbl, state.device_id);
            if (scan_tbl.row_count == 0ULL) {
                out_table = MakeEmptyScanLimitTable(flt_node.output_types, flt_node.output_bindings,
                                                    state.device_id);
                return true;
            }
            pred_col = EvaluateConjunctionOnGpu(state, scan_tbl, flt_node.expressions,
                                                ExprLoweringSite::WHERE_FILTER);
        } catch (const ConversionException &) {
            EnsureCompactedOnGpu(scan_tbl, state.device_id);
            if (scan_tbl.row_count == 0ULL) {
                out_table = MakeEmptyScanLimitTable(flt_node.output_types, flt_node.output_bindings,
                                                    state.device_id);
                return true;
            }
            pred_col = EvaluateConjunctionOnGpu(state, scan_tbl, flt_node.expressions,
                                                ExprLoweringSite::WHERE_FILTER);
        }
    } else {
        pred_col = EvaluateConjunctionOnGpu(state, scan_tbl, flt_node.expressions,
                                            ExprLoweringSite::WHERE_FILTER);
    }
    if (pred_col.IsStoreRef()) {
        EnsureFlatOnGpu(pred_col, state.device_id);
    }
    if (pred_col.dtype != TQEX_TCR_BOOL) {
        pred_col = CastColumnOnGpu(state, pred_col, LogicalType::BOOLEAN);
    }
    TcrDeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
    state.RecordKernelLaunch(1ULL);
    if (scan_tbl.has_filter_bitmask) {
        fbits = IntersectBitmasksOnGpu(scan_tbl.filter_bitmask, fbits, scan_tbl.row_count,
                                       state.device_id);
        state.RecordKernelLaunch(1ULL);
    }

    if (flt_node.projection_map.empty()) {
        out_table = std::move(scan_tbl);
        out_table.bindings = flt_node.output_bindings;
    } else {
        out_table = TcrDeviceTable();
        out_table.row_count = scan_tbl.row_count;
        out_table.device_id = state.device_id;
        out_table.bindings = flt_node.output_bindings;
        out_table.columns.reserve(flt_node.projection_map.size());
        for (size_t i = 0u; i < flt_node.projection_map.size(); ++i) {
            out_table.columns.push_back(std::move(scan_tbl.columns[flt_node.projection_map[i]]));
        }
    }
    uint64_t surv_cnt = 0ULL;
    const bool counted =
        (out_table.row_count >= 65536ULL) &&
        TryCountBitmaskSetBitsScanLimitOnGpu(state, fbits, out_table.row_count, surv_cnt);
    out_table.has_filter_bitmask = true;
    out_table.filter_bitmask = std::move(fbits);
    out_table.has_filter_surviving_count = counted;
    out_table.filter_surviving_count = counted ? surv_cnt : 0ULL;
    out_table.filter_surviving_row_ids.Reset();
    return true;
}

bool InlineSingleProjLayer(unique_ptr<Expression> &expr_ptr, const TcrExecNode &proj_node) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        for (size_t i = 0u; i < proj_node.output_bindings.size() && i < proj_node.expressions.size();
             ++i) {
            if (proj_node.output_bindings[i] == cr.binding) {
                if (!proj_node.expressions[i]) {
                    return false;
                }
                expr_ptr = proj_node.expressions[i]->Copy();
                return true;
            }
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        if (br.index < proj_node.expressions.size() && proj_node.expressions[br.index]) {
            expr_ptr = proj_node.expressions[br.index]->Copy();
            return true;
        }
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !InlineSingleProjLayer(child, proj_node)) {
            ok = false;
        }
    });
    return ok;
}

bool TryResolveDirectSlotInTable(const Expression &expr, const TcrDeviceTable &tbl,
                                 idx_t &slot_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        return tbl.FindColumnByBinding(cr.binding, slot_out);
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < tbl.columns.size()) {
            slot_out = br.index;
            return true;
        }
    }
    return false;
}

bool TryLowerOrderExprToCompactProgram(const Expression &expr, const TcrDeviceTable &base_table,
                                       std::vector<idx_t> &compact_base_slots,
                                       std::unordered_map<idx_t, uint32_t> &base_to_compact,
                                       LoweredExprProgram &lowered_out) {
    ExprLoweringOptions opts;
    opts.site = ExprLoweringSite::PROJECTION;
    lowered_out = ExprProgramLowerer::LowerExpression(expr, opts);
    if (!lowered_out.ok || lowered_out.uses_int128 || lowered_out.produces_varchar ||
        !lowered_out.string_ops.empty() || lowered_out.program.collation_is_non_binary != 0u) {
        return false;
    }
    const uint8_t out_dt = lowered_out.program.output_dtype;
    if (out_dt == TQEX_TCR_I128 || out_dt == TQEX_TCR_VARCHAR) {
        return false;
    }
    if (lowered_out.program.num_instructions == 0u ||
        lowered_out.program.num_instructions > TQEX_EXPR_MAX_INSTRUCTIONS) {
        return false;
    }

    // Map each lowered input into `compact_base_slots` (which stays <= 255 columns).
    std::vector<uint8_t> slot_remap(lowered_out.inputs.size(), 0u);
    for (size_t i = 0u; i < lowered_out.inputs.size(); ++i) {
        const ExprInputColumn &inp = lowered_out.inputs[i];
        idx_t base_slot = 0;
        if (inp.is_bound_ref) {
            if (inp.ref_index >= base_table.columns.size()) {
                return false;
            }
            base_slot = inp.ref_index;
        } else if (!base_table.FindColumnByBinding(inp.binding, base_slot)) {
            return false;
        }
        if (base_table.columns[base_slot].dtype == TQEX_TCR_I128 ||
            base_table.columns[base_slot].dtype == TQEX_TCR_VARCHAR) {
            return false;
        }
        std::unordered_map<idx_t, uint32_t>::const_iterator it = base_to_compact.find(base_slot);
        uint32_t compact_idx = 0u;
        if (it != base_to_compact.end()) {
            compact_idx = it->second;
        } else {
            if (compact_base_slots.size() >= 255u) {
                return false;
            }
            compact_idx = static_cast<uint32_t>(compact_base_slots.size());
            compact_base_slots.push_back(base_slot);
            base_to_compact[base_slot] = compact_idx;
        }
        slot_remap[i] = static_cast<uint8_t>(compact_idx);
    }

    for (uint16_t pc = 0u; pc < lowered_out.program.num_instructions; ++pc) {
        TqexExprInstr &ins = lowered_out.program.instructions[pc];
        if (ins.opcode == TQEX_EOP_COLUMN) {
            if (ins.src0_reg >= slot_remap.size()) {
                return false;
            }
            ins.src0_reg = slot_remap[ins.src0_reg];
        }
    }
    return true;
}

// Core F12 execution over `base_table` using `order_exprs` (1-to-1 with `node.orders`).
// If `peeled_proj_or_null != nullptr`, gathers winning rows from `base_table` and evaluates
// `peeled_proj_or_null` ONLY on the winning rows.
bool ExecuteFusedExprSortCore(TcrExecRuntimeState &state, const TcrExecNode &node,
                              const TcrDeviceTable &base_table,
                              const std::vector<const Expression *> &order_exprs,
                              const TcrExecNode *peeled_proj_or_null, TcrDeviceTable &out_table,
                              bool allow_all_plain_topn = false) {
    if (order_exprs.empty() || order_exprs.size() != node.orders.size() ||
        order_exprs.size() > TQEX_SORT_V2_MAX_KEYS) {
        return false;
    }
    if (!GetNativeAnalyticalApi().HasSortV2MultiKeyExprFiltered()) {
        return false;
    }
    if (IsHostBackedTcrTable(base_table)) {
        return false;
    }

    const bool is_topn = (node.kind == TcrExecNodeKind::TOP_N);
    const bool force_full_sort = (state.forced_variant == "sort.v2_multi_key_gpu");
    const bool use_topn_mode = is_topn && !force_full_sort;

    auto record_sort_variant = [&]() {
        if (use_topn_mode) {
            state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        } else {
            state.RecordVariant("sort.v2_multi_key_gpu", "sort_v2_multi_key");
        }
    };

    const uint64_t offset_m =
        (is_topn && node.has_offset && node.offset_val > 0LL)
            ? static_cast<uint64_t>(node.offset_val)
            : 0ULL;
    const uint64_t limit_k =
        (is_topn && node.has_limit && node.limit_val >= 0LL)
            ? static_cast<uint64_t>(node.limit_val)
            : base_table.row_count;

    if (base_table.row_count == 0ULL || (is_topn && limit_k == 0ULL)) {
        record_sort_variant();
        out_table =
            MakeEmptyScanLimitTable(node.output_types, node.output_bindings, state.device_id);
        return true;
    }
    if (is_topn && offset_m >= base_table.row_count) {
        // Fall back to standard path so peeled expressions (e.g. checked overflow) preserve exact
        // DuckDB error parity even when OFFSET exceeds input row_count.
        return false;
    }

    std::vector<idx_t> compact_base_slots;
    std::unordered_map<idx_t, uint32_t> base_to_compact;
    std::vector<TqexSortKeySpec> key_specs(order_exprs.size());
    std::vector<LoweredExprProgram> lowered_progs(order_exprs.size());
    std::vector<uint8_t> is_expr_key(order_exprs.size(), 0u);
    bool any_expr_key = false;

    for (size_t k = 0u; k < order_exprs.size(); ++k) {
        const Expression *oe = order_exprs[k];
        if (!oe || ExprContainsErrorFunction(*oe)) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*oe);

        std::memset(&key_specs[k], 0, sizeof(TqexSortKeySpec));
        uint32_t fl = (node.orders[k].type == OrderType::DESCENDING) ? TQEX_TCR_ORDER_DESC
                                                                     : TQEX_TCR_ORDER_ASC;
        if (node.orders[k].null_order == OrderByNullType::NULLS_LAST ||
            node.orders[k].null_order == OrderByNullType::ORDER_DEFAULT) {
            fl |= TQEX_TCR_ORDER_NULLS_LAST;
        } else {
            fl |= TQEX_TCR_ORDER_NULLS_FIRST;
        }
        key_specs[k].order_flags = fl;

        idx_t direct_slot = 0;
        if (IsBareColRefExpr(*oe) && TryResolveDirectSlotInTable(*oe, base_table, direct_slot)) {
            std::unordered_map<idx_t, uint32_t>::const_iterator it =
                base_to_compact.find(direct_slot);
            uint32_t cidx = 0u;
            if (it != base_to_compact.end()) {
                cidx = it->second;
            } else {
                if (compact_base_slots.size() >= 255u) {
                    return false;
                }
                cidx = static_cast<uint32_t>(compact_base_slots.size());
                compact_base_slots.push_back(direct_slot);
                base_to_compact[direct_slot] = cidx;
            }
            key_specs[k].col_idx = cidx;
            is_expr_key[k] = 0u;
        } else {
            if (!TryLowerOrderExprToCompactProgram(*oe, base_table, compact_base_slots,
                                                   base_to_compact, lowered_progs[k])) {
                return false;
            }
            is_expr_key[k] = 1u;
            any_expr_key = true;
        }
    }

    if (!any_expr_key && !(allow_all_plain_topn && is_topn)) {
        return false;
    }
    if (compact_base_slots.empty() && !any_expr_key) {
        return false;
    }

    // When a lazy filter bitmask is highly selective (< 12.5% surviving), compact ONLY the
    // surviving row IDs and referenced key/expr-input columns so Top-K never starves sampling or
    // rescans millions of filtered-out rows.
    bool used_compacted_filter = false;
    TcrDeviceBuffer d_surv_ids;
    uint64_t eff_rows = base_table.row_count;
    const uint64_t *d_filter =
        base_table.has_filter_bitmask ? base_table.filter_bitmask.As<uint64_t>() : nullptr;

    if (base_table.has_filter_bitmask && base_table.row_count > 0ULL) {
        bool has_surv_cnt = base_table.has_filter_surviving_count;
        uint64_t surv_cnt = base_table.filter_surviving_count;
        if (!has_surv_cnt && base_table.row_count >= 65536ULL) {
            has_surv_cnt = TryCountBitmaskSetBitsScanLimitOnGpu(
                state, base_table.filter_bitmask, base_table.row_count, surv_cnt);
        }
        if (has_surv_cnt && surv_cnt == 0ULL) {
            record_sort_variant();
            out_table =
                MakeEmptyScanLimitTable(node.output_types, node.output_bindings, state.device_id);
            return true;
        }
        if (has_surv_cnt && surv_cnt * 8ULL < base_table.row_count) {
            uint64_t actual_surv = 0ULL;
            const bool reuse_cached_ids =
                base_table.device_id == state.device_id &&
                !base_table.filter_surviving_row_ids.Empty() &&
                surv_cnt <= base_table.row_count &&
                surv_cnt * sizeof(uint32_t) <= base_table.filter_surviving_row_ids.SizeBytes();
            if (reuse_cached_ids) {
                d_surv_ids = base_table.filter_surviving_row_ids.Share();
                actual_surv = surv_cnt;
            } else {
                d_surv_ids.Allocate(std::max<uint64_t>(1ULL, surv_cnt) * sizeof(uint32_t),
                                    state.device_id);
                const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
                CheckTcrStatus(
                    papi.select_nonzero(nullptr, base_table.filter_bitmask.As<uint64_t>(),
                                        base_table.row_count, d_surv_ids.As<uint32_t>(),
                                        &actual_surv, state.device_id),
                    "ExecuteFusedExprSortCore:compact_selective_filter");
                state.RecordKernelLaunch(1ULL);
            }
            if (actual_surv == 0ULL) {
                record_sort_variant();
                out_table = MakeEmptyScanLimitTable(node.output_types, node.output_bindings,
                                                    state.device_id);
                return true;
            }
            eff_rows = actual_surv;
            d_filter = nullptr;
            used_compacted_filter = true;
        }
    }

    // Build compact GPU table view containing ONLY referenced key/expr input columns.
    TcrDeviceTable compact_table;
    compact_table.row_count = eff_rows;
    compact_table.device_id = state.device_id;
    compact_table.columns.reserve(compact_base_slots.size());
    for (size_t i = 0u; i < compact_base_slots.size(); ++i) {
        if (used_compacted_filter) {
            compact_table.columns.push_back(
                GatherTcrColumn(base_table.columns[compact_base_slots[i]],
                                d_surv_ids.As<int32_t>(), eff_rows, false, state.device_id));
        } else {
            compact_table.columns.push_back(
                ShareTcrColumn(base_table.columns[compact_base_slots[i]]));
        }
    }

    // Sync `num_inputs` on every lowered program to `compact_table.columns.size()`, and track
    // which compact columns feed inline E3 expressions (which require non-indexed inputs).
    std::vector<uint8_t> compact_used_by_expr(compact_table.columns.size(), 0u);
    std::vector<const TqexExprProgramDesc *> prog_ptrs(order_exprs.size(), nullptr);
    for (size_t k = 0u; k < order_exprs.size(); ++k) {
        if (is_expr_key[k] != 0u) {
            lowered_progs[k].program.num_inputs =
                static_cast<uint8_t>(compact_table.columns.size());
            prog_ptrs[k] = &lowered_progs[k].program;
            for (uint16_t pc = 0u; pc < lowered_progs[k].program.num_instructions; ++pc) {
                const TqexExprInstr &ins = lowered_progs[k].program.instructions[pc];
                if (ins.opcode == TQEX_EOP_COLUMN &&
                    ins.src0_reg < compact_used_by_expr.size()) {
                    compact_used_by_expr[ins.src0_reg] = 1u;
                }
            }
        }
    }

    for (size_t c = 0u; c < compact_table.columns.size(); ++c) {
        TcrDeviceColumn &col = compact_table.columns[c];
        if (col.IsIndexedStoreRef() &&
            (compact_used_by_expr[c] != 0u || !col.CanUseIndexedFlexStr())) {
            EnsureFlatOnGpu(col, state.device_id);
        }
    }

    std::vector<TqexTcrColumnView> compact_views;
    compact_views.reserve(compact_table.columns.size());
    for (size_t c = 0u; c < compact_table.columns.size(); ++c) {
        compact_views.push_back(compact_table.columns[c].MakeViewAllowIndexed());
    }
    TqexTcrTableDesc compact_desc;
    std::memset(&compact_desc, 0, sizeof(compact_desc));
    compact_desc.num_cols = static_cast<uint32_t>(compact_views.size());
    compact_desc.row_count = compact_table.row_count;
    compact_desc.cols = compact_views.empty() ? nullptr : &compact_views[0];

    const uint64_t out_cap =
        use_topn_mode ? ((offset_m >= eff_rows) ? 0ULL : std::min<uint64_t>(limit_k, eff_rows - offset_m))
                      : eff_rows;

    TqexSortPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.stable_tiebreak = 1u;
    plan.has_limit = use_topn_mode ? 1u : 0u;
    plan.limit_k = use_topn_mode ? out_cap : 0ULL;
    plan.offset_m = use_topn_mode ? offset_m : 0ULL;
    plan.keys = &key_specs[0];

    TcrDeviceBuffer d_out_ids(std::max<uint64_t>(1ULL, out_cap) * sizeof(uint32_t),
                              state.device_id);
    uint64_t out_count = 0ULL;

    const int32_t rc = TryDispatchSortV2MultiKeyExprFiltered(
        compact_desc, plan, &prog_ptrs[0], d_filter, d_out_ids.As<uint32_t>(), &out_count,
        state.device_id);
    if (rc == TQEX_SORT_ERR_UNSUPPORTED) {
        // Clean fail-closed fallback (e.g. checked arithmetic overflow or unsupported opcode) ->
        // caller runs standard EvalExpr + SortV2 for exact DuckDB OutOfRangeException parity.
        return false;
    }
    ThrowOnSortV2Status(rc);

    record_sort_variant();
    state.RecordKernelLaunch(1ULL);

    if (out_count == 0ULL) {
        out_table =
            MakeEmptyScanLimitTable(node.output_types, node.output_bindings, state.device_id);
        return true;
    }

    if (used_compacted_filter) {
        TcrDeviceColumn surv_id_col;
        surv_id_col.logical_type = LogicalType::UINTEGER;
        surv_id_col.dtype = TQEX_TCR_U32;
        surv_id_col.row_count = eff_rows;
        surv_id_col.has_nulls = false;
        surv_id_col.device_id = state.device_id;
        surv_id_col.data = d_surv_ids.Share();
        TcrDeviceColumn mapped_ids = GatherTcrColumn(
            surv_id_col, d_out_ids.As<int32_t>(), out_count, false, state.device_id);
        state.RecordKernelLaunch(1ULL);
        d_out_ids = std::move(mapped_ids.data);
    }

    if (peeled_proj_or_null != nullptr) {
        // Gather ONLY the winning `out_count` rows of `base_table`, then apply `peeled_proj`.
        TcrDeviceTable winning_base = GatherTcrTable(base_table, d_out_ids.As<int32_t>(), out_count,
                                                     false, state.device_id);
        TcrDeviceTable projected = ExecuteProjectionNodeWithInput(state, *peeled_proj_or_null,
                                                                  std::move(winning_base));
        if (!node.projection_map.empty()) {
            TcrDeviceTable mapped;
            mapped.row_count = projected.row_count;
            mapped.device_id = state.device_id;
            mapped.bindings = node.output_bindings;
            mapped.columns.reserve(node.projection_map.size());
            for (size_t i = 0u; i < node.projection_map.size(); ++i) {
                mapped.columns.push_back(ShareTcrColumn(projected.columns[node.projection_map[i]]));
            }
            projected = std::move(mapped);
        } else {
            projected.bindings = node.output_bindings;
        }
        if (is_topn && !use_topn_mode) {
            if (offset_m >= projected.row_count) {
                out_table = MakeEmptyScanLimitTable(node.output_types, node.output_bindings,
                                                    state.device_id);
            } else {
                const uint64_t take = std::min<uint64_t>(limit_k, projected.row_count - offset_m);
                EnsureHostTableUploadedToGpu(state, projected);
                out_table = SliceTcrTable(projected, offset_m, take, state.device_id);
                out_table.bindings = node.output_bindings;
            }
        } else {
            out_table = std::move(projected);
        }
        return true;
    }

    TcrDeviceTable sorted;
    sorted.row_count = out_count;
    sorted.device_id = state.device_id;
    sorted.bindings = node.output_bindings;
    if (node.projection_map.empty()) {
        sorted.columns.reserve(base_table.columns.size());
        for (size_t c = 0u; c < base_table.columns.size(); ++c) {
            sorted.columns.push_back(GatherTcrColumn(base_table.columns[c],
                                                     d_out_ids.As<int32_t>(), out_count, false,
                                                     state.device_id));
        }
    } else {
        sorted.columns.reserve(node.projection_map.size());
        for (size_t i = 0u; i < node.projection_map.size(); ++i) {
            const idx_t src_c = node.projection_map[i];
            sorted.columns.push_back(GatherTcrColumn(base_table.columns[src_c],
                                                     d_out_ids.As<int32_t>(), out_count, false,
                                                     state.device_id));
        }
    }

    if (is_topn && !use_topn_mode) {
        if (offset_m >= sorted.row_count) {
            out_table =
                MakeEmptyScanLimitTable(node.output_types, node.output_bindings, state.device_id);
        } else {
            const uint64_t take = std::min<uint64_t>(limit_k, sorted.row_count - offset_m);
            out_table = SliceTcrTable(sorted, offset_m, take, state.device_id);
            out_table.bindings = node.output_bindings;
        }
    } else {
        out_table = std::move(sorted);
    }
    return true;
}

} // namespace

// ============================================================================
// F11 Public Entrypoint: Unsorted Scan + Filter + LIMIT [OFFSET] Per-RG Early-Stop
// ============================================================================

bool TryExecuteEarlyStopScanLimit(TcrExecRuntimeState &state, const TcrExecNode &limit_node,
                                  TcrDeviceTable &out_table) {
    if (limit_node.kind != TcrExecNodeKind::LIMIT || limit_node.children.size() != 1u ||
        !limit_node.children[0]) {
        return false;
    }
    if (!limit_node.has_limit || limit_node.limit_val < 0LL) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "scan.tcr_filtered" &&
        state.forced_variant != "expr.e3_bytecode_vm" &&
        state.forced_variant != "expr.e4_microtile" && state.forced_variant != "str.s2_tcr_flat") {
        return false;
    }

    const uint64_t lim = static_cast<uint64_t>(limit_node.limit_val);
    const uint64_t off = (limit_node.has_offset && limit_node.offset_val > 0LL)
                             ? static_cast<uint64_t>(limit_node.offset_val)
                             : 0ULL;
    if (off > std::numeric_limits<uint64_t>::max() - lim) {
        return false;
    }
    const uint64_t target_rows = off + lim;

    // Match: LIMIT -> [PROJECTION* (0..4)] -> [FILTER* (0..4)] -> SEQ_SCAN(.tzdb)
    std::vector<const TcrExecNode *> proj_chain;
    std::vector<const TcrExecNode *> filter_chain;
    const TcrExecNode *cur = limit_node.children[0].get();
    while (cur != nullptr && cur->kind == TcrExecNodeKind::PROJECTION && proj_chain.size() < 4u &&
           cur->children.size() == 1u && cur->children[0]) {
        proj_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    while (cur != nullptr && cur->kind == TcrExecNodeKind::FILTER && filter_chain.size() < 4u &&
           cur->children.size() == 1u && cur->children[0]) {
        filter_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != TcrExecNodeKind::SEQ_SCAN || !cur->bind_data) {
        return false;
    }
    const TcrExecNode &scan_node = *cur;
    if (!scan_node.table_function.projection_pushdown) {
        return false;
    }

    // Resolve multi-RG `.tzdb` handle.
    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (!tz && scan_node.table_function.name == "seq_scan") {
        TableScanBindData &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            DuckTableEntry &dt = bind.table.Cast<DuckTableEntry>();
            if (IsTableReadOnlyCheckpointed(state.exec_ctx.client, dt)) {
                tz = FindTzdbForDuckTable(state.exec_ctx.client, dt);
            }
        }
    }
    if (!tz || tz->rg_count() < 2u || tz->total_rows() == 0ULL) {
        return false;
    }

    // Check for any throwing scalar `error(...)` in projections/filters.
    for (size_t i = 0u; i < scan_node.expressions.size(); ++i) {
        if (scan_node.expressions[i] && ExprContainsErrorFunction(*scan_node.expressions[i])) {
            return false;
        }
    }
    for (size_t i = 0u; i < filter_chain.size(); ++i) {
        for (size_t j = 0u; j < filter_chain[i]->expressions.size(); ++j) {
            if (filter_chain[i]->expressions[j] &&
                ExprContainsErrorFunction(*filter_chain[i]->expressions[j])) {
                return false;
            }
        }
    }
    for (size_t i = 0u; i < proj_chain.size(); ++i) {
        for (size_t j = 0u; j < proj_chain[i]->expressions.size(); ++j) {
            if (proj_chain[i]->expressions[j] &&
                ExprContainsErrorFunction(*proj_chain[i]->expressions[j])) {
                return false;
            }
        }
    }

    // Fast path for LIMIT 0: 0 row groups read!
    if (lim == 0ULL) {
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
        state.RecordVariant("scan.tcr_filtered", "tcr_filtered_scan");
        state.RecordKernelLaunch(1ULL);
        out_table = MakeEmptyScanLimitTable(limit_node.output_types, limit_node.output_bindings,
                                            state.device_id);
        return true;
    }

    // Collect all required scan `rel_col` indices (both table_filters and projected scan outputs).
    const bool use_proj_ids = !scan_node.projection_ids.empty();
    const size_t n_scan_out = scan_node.output_bindings.size();
    std::vector<idx_t> scan_out_rel_cols;
    scan_out_rel_cols.reserve(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        const idx_t rel_col = use_proj_ids ? scan_node.projection_ids[i] : static_cast<idx_t>(i);
        if (rel_col >= scan_node.column_ids.size()) {
            return false;
        }
        scan_out_rel_cols.push_back(rel_col);
    }

    std::vector<EarlyStopColSpec> batch_cols;
    std::unordered_map<idx_t, size_t> rel_to_batch_slot;

    auto register_rel_col = [&](idx_t rel_col) -> bool {
        if (rel_to_batch_slot.find(rel_col) != rel_to_batch_slot.end()) {
            return true;
        }
        if (rel_col >= scan_node.column_ids.size()) {
            return false;
        }
        const ColumnIndex &ci = scan_node.column_ids[rel_col];
        EarlyStopColSpec sp;
        sp.rel_col_idx = rel_col;
        if (ci.IsRowIdColumn()) {
            sp.is_row_id = true;
            sp.tzdb_col_idx = 0xFFFFFFFFu;
            sp.logical_type = LogicalType::BIGINT;
            sp.dtype = TQEX_TCR_I64;
        } else if (ci.IsVirtualColumn()) {
            return false;
        } else {
            const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (cidx >= tz->num_cols()) {
                return false;
            }
            const uint8_t tz_lt = tz->col_schema(cidx).logical_type;
            if (tz_lt == TZDB_TYPE_HUGEINT) {
                return false;
            }
            const LogicalType &lt = tz->duckdb_types()[cidx];
            std::string coll;
            if (HasNonBinaryVarcharCollationInType(lt, coll)) {
                return false;
            }
            TqexTcrDType dt = TQEX_TCR_I64;
            if (!TryMapLogicalTypeToBridgeDType(lt, dt) || dt == TQEX_TCR_I128) {
                return false;
            }
            sp.tzdb_col_idx = cidx;
            sp.logical_type = lt;
            sp.dtype = dt;
            sp.is_varchar = (tz_lt == TZDB_TYPE_VARCHAR || dt == TQEX_TCR_VARCHAR);
        }
        rel_to_batch_slot[rel_col] = batch_cols.size();
        batch_cols.push_back(sp);
        return true;
    };

    if (scan_node.table_filters) {
        for (const auto &entry : scan_node.table_filters->filters) {
            if (entry.second && !register_rel_col(entry.first)) {
                return false;
            }
        }
    }
    for (size_t i = 0u; i < scan_out_rel_cols.size(); ++i) {
        if (!register_rel_col(scan_out_rel_cols[i])) {
            return false;
        }
    }

    // Fall back cleanly if ALL required non-rowid columns are ALREADY resident in GpuColumnStore
    // (avoiding extra disk reads on warm VRAM-resident tables).
    const tqex_gpu_store::GpuColumnStoreAPI *store =
        NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (state.device_id == 0 && store != nullptr && store->has_col != nullptr) {
        bool any_cold = false;
        bool any_non_rowid = false;
        for (size_t i = 0u; i < batch_cols.size(); ++i) {
            if (batch_cols[i].is_row_id) {
                continue;
            }
            any_non_rowid = true;
            const tqex_gpu_store::ColKey ck{
                tz->table_hash(), tz->total_rows(), batch_cols[i].tzdb_col_idx, 0u};
            if (store->has_col(ck) == tqex_gpu_store::COL_ABSENT) {
                any_cold = true;
                break;
            }
        }
        if (any_non_rowid && !any_cold) {
            return false;
        }
    }

    // Build `scan_out_specs` (1-to-1 with `scan_node.output_bindings`) for residual filter pruning.
    std::vector<EarlyStopColSpec> scan_out_specs;
    scan_out_specs.reserve(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        scan_out_specs.push_back(batch_cols[rel_to_batch_slot[scan_out_rel_cols[i]]]);
    }

    std::vector<EarlyStopZmPred> extra_zm_preds;
    if (!scan_node.expressions.empty()) {
        ExtractZmPredsFromExprs(scan_node.expressions, scan_node.output_bindings, scan_out_specs,
                                extra_zm_preds);
    }
    if (!filter_chain.empty()) {
        // Bottom filter sits directly on `scan_node`.
        ExtractZmPredsFromExprs(filter_chain.back()->expressions, scan_node.output_bindings,
                                scan_out_specs, extra_zm_preds);
    }

    // ZoneMap-prune all row groups with zero disk data reads.
    const uint32_t total_rgs = tz->rg_count();
    std::vector<uint32_t> surviving_rgs;
    surviving_rgs.reserve(total_rgs);
    uint32_t pruned_rgs = 0u;

    for (uint32_t rg = 0u; rg < total_rgs; ++rg) {
        if (tz->row_count(rg) == 0u) {
            ++pruned_rgs;
            continue;
        }
        bool keep = true;
        if (scan_node.table_filters) {
            for (const auto &entry : scan_node.table_filters->filters) {
                if (!entry.second) {
                    continue;
                }
                const EarlyStopColSpec &sp = batch_cols[rel_to_batch_slot[entry.first]];
                if (sp.is_row_id) {
                    continue;
                }
                const TzdbColSchema &sc = tz->col_schema(sp.tzdb_col_idx);
                const TzdbChunkDesc &cd = tz->chunk(sp.tzdb_col_idx, rg);
                if (!RowGroupPruner::EvalTableFilterOnTzdbChunk(*entry.second, sc, cd,
                                                                sp.logical_type)) {
                    keep = false;
                    break;
                }
            }
        }
        if (keep) {
            for (size_t k = 0u; k < extra_zm_preds.size(); ++k) {
                const EarlyStopZmPred &p = extra_zm_preds[k];
                const TzdbColSchema &sc = tz->col_schema(p.tzdb_col_idx);
                const TzdbChunkDesc &cd = tz->chunk(p.tzdb_col_idx, rg);
                if (p.kind == EarlyStopZmPred::CMP) {
                    if (!RowGroupPruner::EvalTzdbComparisonValue(sc, cd, p.cmp_type, p.cmp_val,
                                                                 p.col_type)) {
                        keep = false;
                        break;
                    }
                } else if (p.kind == EarlyStopZmPred::IS_NULL) {
                    if (cd.zone_map.null_count == 0ULL) {
                        keep = false;
                        break;
                    }
                } else if (p.kind == EarlyStopZmPred::IS_NOT_NULL) {
                    if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL ||
                        cd.zone_map.null_count >= cd.row_count) {
                        keep = false;
                        break;
                    }
                } else {
                    bool any_m = false;
                    for (size_t j = 0u; j < p.in_vals.size(); ++j) {
                        if (RowGroupPruner::EvalTzdbComparisonValue(
                                sc, cd, ExpressionType::COMPARE_EQUAL, p.in_vals[j], p.col_type)) {
                            any_m = true;
                            break;
                        }
                    }
                    if (!any_m) {
                        keep = false;
                        break;
                    }
                }
            }
        }
        if (keep) {
            surviving_rgs.push_back(rg);
        } else {
            ++pruned_rgs;
        }
    }

    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
    if (pruned_rgs > 0u) {
        AddStorageRgPruned(static_cast<int64_t>(pruned_rgs));
    }

    if (surviving_rgs.empty()) {
        state.RecordVariant("scan.tcr_filtered", "tcr_filtered_scan");
        state.RecordKernelLaunch(1ULL);
        out_table = MakeEmptyScanLimitTable(limit_node.output_types, limit_node.output_bindings,
                                            state.device_id);
        return true;
    }

    // Build GPU expressions for `scan_node.table_filters` referencing `batch_cols` slots.
    vector<unique_ptr<Expression>> tf_exprs;
    if (scan_node.table_filters) {
        for (const auto &entry : scan_node.table_filters->filters) {
            if (!entry.second) {
                continue;
            }
            const size_t bslot = rel_to_batch_slot[entry.first];
            unique_ptr<Expression> ref =
                make_uniq<BoundReferenceExpression>(batch_cols[bslot].logical_type, bslot);
            unique_ptr<Expression> fexpr = entry.second->ToExpression(*ref);
            tf_exprs.push_back(std::move(fexpr));
        }
    }

    // Incrementally load RGs in small batches (1 RG first, growing up to 4 RGs if empty),
    // evaluate filters + projections on GPU, and STOP IMMEDIATELY once accumulated >= offset + limit.
    std::vector<TcrDeviceTable> accum_tables;
    uint64_t accumulated_rows = 0ULL;
    size_t rg_cursor = 0u;
    size_t batch_rgs = 1u;

    while (rg_cursor < surviving_rgs.size() && accumulated_rows < target_rows) {
        CheckQueryCancelled(state.exec_ctx.client);
        const size_t batch_end = std::min(rg_cursor + batch_rgs, surviving_rgs.size());
        std::vector<uint32_t> cur_rgs(surviving_rgs.begin() + rg_cursor,
                                      surviving_rgs.begin() + batch_end);
        rg_cursor = batch_end;

        uint64_t batch_rows = 0ULL;
        for (size_t i = 0u; i < cur_rgs.size(); ++i) {
            batch_rows += static_cast<uint64_t>(tz->row_count(cur_rgs[i]));
        }
        if (batch_rows == 0ULL) {
            continue;
        }

        // Load only the required columns for this RG batch onto GPU VRAM.
        TcrDeviceTable batch_raw;
        batch_raw.row_count = batch_rows;
        batch_raw.device_id = state.device_id;
        batch_raw.columns.reserve(batch_cols.size());
        for (size_t c = 0u; c < batch_cols.size(); ++c) {
            TcrDeviceColumn col;
            if (!LoadTzdbRgBatchColumnToGpu(*tz, batch_cols[c], cur_rgs, batch_rows,
                                            state.device_id, col)) {
                return false;
            }
            batch_raw.columns.push_back(std::move(col));
        }
        AddStorageRgLoaded(static_cast<int64_t>(cur_rgs.size()));
        state.RecordKernelLaunch(1ULL);

        // 1. Apply scan table_filters on GPU.
        if (!tf_exprs.empty()) {
            ApplyFilterMaskAndCompact(state, batch_raw, tf_exprs);
        }
        if (batch_raw.row_count == 0ULL) {
            if (batch_rgs < 4u) {
                batch_rgs *= 2u;
            }
            continue;
        }

        // 2. Project scan batch to `scan_node.output_bindings` and apply residual `scan_node.expressions`.
        TcrDeviceTable stage;
        stage.row_count = batch_raw.row_count;
        stage.device_id = state.device_id;
        stage.bindings = scan_node.output_bindings;
        stage.columns.reserve(n_scan_out);
        for (size_t i = 0u; i < n_scan_out; ++i) {
            const size_t bslot = rel_to_batch_slot[scan_out_rel_cols[i]];
            TcrDeviceColumn c = ShareTcrColumn(batch_raw.columns[bslot]);
            if (i < scan_node.output_types.size() && c.logical_type != scan_node.output_types[i]) {
                c = CastColumnOnGpu(state, c, scan_node.output_types[i]);
            }
            stage.columns.push_back(std::move(c));
        }
        if (!scan_node.expressions.empty()) {
            ApplyFilterMaskAndCompact(state, stage, scan_node.expressions);
            if (stage.row_count == 0ULL) {
                if (batch_rgs < 4u) {
                    batch_rgs *= 2u;
                }
                continue;
            }
        }

        // 3. Apply stacked `FILTER` nodes from bottom to top.
        for (size_t f = filter_chain.size(); f > 0u; --f) {
            const TcrExecNode &flt = *filter_chain[f - 1u];
            ApplyFilterMaskAndCompact(state, stage, flt.expressions);
            if (stage.row_count == 0ULL) {
                break;
            }
            if (!flt.projection_map.empty()) {
                TcrDeviceTable mapped;
                mapped.row_count = stage.row_count;
                mapped.device_id = state.device_id;
                mapped.bindings = flt.output_bindings;
                mapped.columns.reserve(flt.projection_map.size());
                for (size_t p = 0u; p < flt.projection_map.size(); ++p) {
                    mapped.columns.push_back(ShareTcrColumn(stage.columns[flt.projection_map[p]]));
                }
                stage = std::move(mapped);
            } else {
                stage.bindings = flt.output_bindings;
            }
        }
        if (stage.row_count == 0ULL) {
            if (batch_rgs < 4u) {
                batch_rgs *= 2u;
            }
            continue;
        }

        // 4. Trim surplus rows in this batch before evaluating projections (exact LIMIT early-stop).
        const uint64_t remaining_need = target_rows - accumulated_rows;
        if (stage.row_count > remaining_need) {
            stage = SliceTcrTable(stage, 0ULL, remaining_need, state.device_id);
        }

        // 5. Apply stacked `PROJECTION` nodes from bottom to top on GPU.
        for (size_t p = proj_chain.size(); p > 0u; --p) {
            const TcrExecNode &proj = *proj_chain[p - 1u];
            TcrDeviceTable projected;
            projected.row_count = stage.row_count;
            projected.device_id = state.device_id;
            projected.bindings = proj.output_bindings;
            projected.columns.reserve(proj.expressions.size());
            for (size_t e = 0u; e < proj.expressions.size(); ++e) {
                CheckNonBinaryCollationOrThrow(*proj.expressions[e]);
                TcrDeviceColumn ec =
                    EvaluateExprOnGpu(state, stage, *proj.expressions[e],
                                      ExprLoweringSite::PROJECTION);
                if (e < proj.output_types.size() && ec.logical_type != proj.output_types[e]) {
                    ec = CastColumnOnGpu(state, ec, proj.output_types[e]);
                }
                projected.columns.push_back(std::move(ec));
            }
            stage = std::move(projected);
        }

        accumulated_rows += stage.row_count;
        accum_tables.push_back(std::move(stage));
    }

    if (accumulated_rows <= off) {
        out_table = MakeEmptyScanLimitTable(limit_node.output_types, limit_node.output_bindings,
                                            state.device_id);
    } else {
        TcrDeviceTable combined = ConcatTcrTablesOnGpu(
            state, accum_tables, limit_node.output_types, limit_node.output_bindings);
        const uint64_t final_count = std::min<uint64_t>(lim, combined.row_count - off);
        out_table = SliceTcrTable(combined, off, final_count, state.device_id);
        out_table.bindings = limit_node.output_bindings;
    }

    state.RecordVariant("scan.tcr_filtered", "tcr_filtered_scan");
    return true;
}

// ============================================================================
// F12 Public Entrypoints: Filter + Inline E3 Expr Sort Key + Top-N / Order-By
// ============================================================================

bool TryExecuteFusedExprSortTopN(TcrExecRuntimeState &state, const TcrExecNode &node,
                                 TcrDeviceTable &out_table,
                                 TcrDeviceTable *fallback_child_table_out,
                                 bool *has_fallback_child_out) {
    if (has_fallback_child_out != nullptr) {
        *has_fallback_child_out = false;
    }
    if ((node.kind != TcrExecNodeKind::TOP_N && node.kind != TcrExecNodeKind::ORDER_BY) ||
        node.orders.empty() || node.orders.size() > TQEX_SORT_V2_MAX_KEYS ||
        node.children.size() != 1u || !node.children[0]) {
        return false;
    }
    if (!GetNativeAnalyticalApi().HasSortV2MultiKeyExprFiltered()) {
        return false;
    }

    const TcrExecNode &child = *node.children[0];
    const bool is_topn = (node.kind == TcrExecNodeKind::TOP_N);
    const bool sort_variant_ok =
        state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu" ||
        state.forced_variant == "sort.v2_multi_key_gpu";

    // Direct `TOP_N -> FILTER -> ...` without intervening PROJECTION: evaluate FILTER lazily into
    // a 1-bit/row bitmask to avoid eager compaction of wide payload columns before Top-N!
    if (child.kind == TcrExecNodeKind::FILTER && is_topn && sort_variant_ok) {
        std::vector<const Expression *> order_ptrs;
        order_ptrs.reserve(node.orders.size());
        for (size_t k = 0u; k < node.orders.size(); ++k) {
            if (!node.orders[k].expression || ExprContainsErrorFunction(*node.orders[k].expression)) {
                return false;
            }
            const Expression &oe = *node.orders[k].expression;
            if (!IsBareColRefExpr(oe)) {
                ExprLoweringOptions opts;
                opts.site = ExprLoweringSite::PROJECTION;
                const LoweredExprProgram probe = ExprProgramLowerer::LowerExpression(oe, opts);
                if (!probe.ok || probe.uses_int128 || probe.produces_varchar ||
                    !probe.string_ops.empty() || probe.program.collation_is_non_binary != 0u ||
                    probe.program.output_dtype == TQEX_TCR_I128 ||
                    probe.program.output_dtype == TQEX_TCR_VARCHAR) {
                    return false;
                }
            }
            order_ptrs.push_back(&oe);
        }
        TcrDeviceTable lazy_filtered;
        if (!TryExecuteLazyFilterForTopN(state, child, lazy_filtered)) {
            return false;
        }
        if (ExecuteFusedExprSortCore(state, node, lazy_filtered, order_ptrs, nullptr, out_table,
                                     true)) {
            return true;
        }
        if (fallback_child_table_out != nullptr && has_fallback_child_out != nullptr) {
            *fallback_child_table_out = std::move(lazy_filtered);
            *has_fallback_child_out = true;
        }
        return false;
    }

    if (child.kind != TcrExecNodeKind::PROJECTION || child.children.size() != 1u ||
        !child.children[0]) {
        return false;
    }

    // Inline references to `child` (the PROJECTION) into copies of `node.orders[k].expression`.
    std::vector<unique_ptr<Expression>> inlined_storage;
    std::vector<const Expression *> inlined_ptrs;
    inlined_storage.reserve(node.orders.size());
    inlined_ptrs.reserve(node.orders.size());
    std::vector<uint8_t> proj_slot_is_order_key(child.expressions.size(), 0u);
    bool any_non_bare = false;

    for (size_t k = 0u; k < node.orders.size(); ++k) {
        if (!node.orders[k].expression) {
            return false;
        }
        // Track which projection slots are directly referenced as sort keys.
        const Expression &orig = *node.orders[k].expression;
        if (orig.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const ColumnBinding &cb = orig.Cast<BoundColumnRefExpression>().binding;
            for (size_t p = 0u; p < child.output_bindings.size() && p < child.expressions.size();
                 ++p) {
                if (child.output_bindings[p] == cb) {
                    proj_slot_is_order_key[p] = 1u;
                    break;
                }
            }
        } else if (orig.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t idx = orig.Cast<BoundReferenceExpression>().index;
            if (idx < proj_slot_is_order_key.size()) {
                proj_slot_is_order_key[idx] = 1u;
            }
        }

        unique_ptr<Expression> cp = orig.Copy();
        if (!InlineSingleProjLayer(cp, child)) {
            return false;
        }
        if (ExprContainsErrorFunction(*cp)) {
            return false;
        }
        if (!IsBareColRefExpr(*cp)) {
            ExprLoweringOptions opts;
            opts.site = ExprLoweringSite::PROJECTION;
            const LoweredExprProgram probe = ExprProgramLowerer::LowerExpression(*cp, opts);
            if (!probe.ok || probe.uses_int128 || probe.produces_varchar ||
                !probe.string_ops.empty() || probe.program.collation_is_non_binary != 0u ||
                probe.program.output_dtype == TQEX_TCR_I128 ||
                probe.program.output_dtype == TQEX_TCR_VARCHAR) {
                return false;
            }
            any_non_bare = true;
        }
        inlined_ptrs.push_back(cp.get());
        inlined_storage.push_back(std::move(cp));
    }

    // Preserve exact DuckDB error parity: peel `child` PROJECTION whenever every non-sort-key
    // payload expression in `child` is provably non-throwing (allowing late materialization of
    // non-throwing computed payload expressions ONLY on the K + M winning rows!).
    bool any_computed_payload = false;
    for (size_t p = 0u; p < child.expressions.size(); ++p) {
        if (!child.expressions[p]) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*child.expressions[p]);
        if (proj_slot_is_order_key[p] != 0u) {
            continue;
        }
        if (!IsGuaranteedNonThrowingProjExpr(*child.expressions[p])) {
            return false;
        }
        if (!IsBareColRefExpr(*child.expressions[p])) {
            any_computed_payload = true;
        }
    }

    const TcrExecNode &under_proj = *child.children[0];
    const bool allow_all_plain_topn =
        is_topn && sort_variant_ok &&
        (any_computed_payload || under_proj.kind == TcrExecNodeKind::FILTER);
    if (!any_non_bare && !allow_all_plain_topn) {
        return false;
    }

    // Execute the child beneath PROJECTION (evaluating FILTER lazily into a 1-bit/row bitmask
    // when Top-N is active so wide payload columns are NEVER eagerly compacted before Top-N!).
    TcrDeviceTable base_table;
    if (!(is_topn && TryExecuteLazyFilterForTopN(state, under_proj, base_table))) {
        base_table = ExecuteTcrExecNode(state, under_proj);
    }
    if (IsHostBackedTcrTable(base_table)) {
        if (fallback_child_table_out != nullptr && has_fallback_child_out != nullptr) {
            *fallback_child_table_out =
                ExecuteProjectionNodeWithInput(state, child, std::move(base_table));
            *has_fallback_child_out = true;
        }
        return false;
    }

    if (ExecuteFusedExprSortCore(state, node, base_table, inlined_ptrs, &child, out_table,
                                 allow_all_plain_topn)) {
        return true;
    }

    // Clean runtime fallback (e.g. checked arithmetic overflow inside inline E3 sort key):
    // reuse `base_table` without re-scanning so caller's standard EvalExpr + SortV2 executes
    // and raises the exact DuckDB OutOfRangeException.
    if (fallback_child_table_out != nullptr && has_fallback_child_out != nullptr) {
        *fallback_child_table_out =
            ExecuteProjectionNodeWithInput(state, child, std::move(base_table));
        *has_fallback_child_out = true;
    }
    return false;
}

bool TryExecuteFusedExprSortOnTable(TcrExecRuntimeState &state, const TcrExecNode &node,
                                    const TcrDeviceTable &input, TcrDeviceTable &out_table) {
    if ((node.kind != TcrExecNodeKind::TOP_N && node.kind != TcrExecNodeKind::ORDER_BY) ||
        node.orders.empty() || node.orders.size() > TQEX_SORT_V2_MAX_KEYS) {
        return false;
    }
    std::vector<const Expression *> order_ptrs;
    order_ptrs.reserve(node.orders.size());
    for (size_t k = 0u; k < node.orders.size(); ++k) {
        if (!node.orders[k].expression) {
            return false;
        }
        order_ptrs.push_back(node.orders[k].expression.get());
    }
    return ExecuteFusedExprSortCore(state, node, input, order_ptrs, nullptr, out_table);
}

} // namespace tqex
} // namespace duckdb
