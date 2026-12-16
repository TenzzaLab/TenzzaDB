// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU relational execution operators (Part B):
//   Hash / Range / NLJ Joins (J1..J6 + Bloom pushdown + all 8 SQL join kinds),
//   Correlated DelimJoin / DelimGet, Materialized CTE / CTERef,
//   Window Functions (TcrWindow), and Bag/Set Operations (TcrSetOps).
// Strict -std=c++11.

#include "planner/fragment_tpch_ops.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_fragment_executor.hpp"
#include "runtime/tcr_primitives_api.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tqex {

// Host-backed tiny table helpers (defined in tcr_fragment_executor.cpp & tcr_fragment_ops_a.cpp).
bool IsHostBackedTcrTable(const TcrDeviceTable &tbl);
shared_ptr<ColumnDataCollection> GetHostBackedCollection(const TcrExecRuntimeState &state,
                                                         const TcrDeviceTable &tbl);
TcrDeviceTable MakeHostBackedTcrTable(TcrExecRuntimeState &state,
                                      shared_ptr<ColumnDataCollection> collection,
                                      const vector<ColumnBinding> &bindings);
void EnsureHostTableUploadedToGpu(TcrExecRuntimeState &state, TcrDeviceTable &tbl);
bool TryExecuteHostProjectionOnCollection(TcrExecRuntimeState &state, const TcrExecNode &node,
                                          const ColumnDataCollection &in_coll,
                                          const vector<ColumnBinding> &in_bindings,
                                          ColumnDataCollection &out_collection);

namespace {

shared_ptr<ColumnDataCollection> TryProjectHostCollectionByMap(
    ClientContext &client, const shared_ptr<ColumnDataCollection> &in_coll,
    const vector<idx_t> &proj_map, const vector<LogicalType> &expected_types) {
    if (!in_coll) {
        return shared_ptr<ColumnDataCollection>();
    }
    const vector<LogicalType> &src_types = in_coll->Types();
    if (proj_map.empty()) {
        if (src_types.size() != expected_types.size()) {
            return shared_ptr<ColumnDataCollection>();
        }
        for (size_t c = 0u; c < expected_types.size(); ++c) {
            if (src_types[c] != expected_types[c]) {
                return shared_ptr<ColumnDataCollection>();
            }
        }
        return in_coll;
    }
    if (proj_map.size() != expected_types.size()) {
        return shared_ptr<ColumnDataCollection>();
    }
    for (size_t i = 0u; i < proj_map.size(); ++i) {
        if (proj_map[i] >= src_types.size() || src_types[proj_map[i]] != expected_types[i]) {
            return shared_ptr<ColumnDataCollection>();
        }
    }
    shared_ptr<ColumnDataCollection> out_coll =
        make_shared_ptr<ColumnDataCollection>(client, expected_types);
    if (in_coll->Count() == 0u) {
        return out_coll;
    }
    ColumnDataScanState scan_state;
    in_coll->InitializeScan(scan_state);
    DataChunk src_chunk;
    in_coll->InitializeScanChunk(src_chunk);
    DataChunk out_chunk;
    out_chunk.InitializeEmpty(expected_types);
    ColumnDataAppendState append_state;
    out_coll->InitializeAppend(append_state);
    while (in_coll->Scan(scan_state, src_chunk)) {
        for (size_t i = 0u; i < proj_map.size(); ++i) {
            out_chunk.data[i].Reference(src_chunk.data[proj_map[i]]);
        }
        out_chunk.SetCardinality(src_chunk.size());
        out_coll->Append(append_state, out_chunk);
    }
    return out_coll;
}

TcrDeviceTable MakeEmptyTableFromSchemaB(const vector<LogicalType> &types,
                                         const vector<ColumnBinding> &bindings,
                                         int32_t device_id) {
    TcrDeviceTable tbl;
    tbl.row_count = 0ULL;
    tbl.device_id = device_id;
    tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[i], dt)) {
            throw NotImplementedException("Unsupported column type in empty GPU table: " +
                                          types[i].ToString());
        }
        tbl.columns.push_back(AllocateDeviceColumn(types[i], dt, 0ULL, 0ULL, true, device_id));
    }
    return tbl;
}

const char *JoinVariantEnumToId(int32_t variant_enum) {
    switch (variant_enum) {
    case TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST:
        return "join.j1_smem_broadcast";
    case TQEX_JOIN_VARIANT_J2_CHAINED_PROBE:
        return "join.j2_chained_probe";
    case TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED:
        return "join.j3_radix_partitioned";
    case TQEX_JOIN_VARIANT_J4_SEMI_BLOOM:
        return "join.j4_semi_bloom";
    case TQEX_JOIN_VARIANT_J5_RANGE_NLJ:
        return "join.j5_range_nlj";
    case TQEX_JOIN_VARIANT_J6_SKEW_COOP:
        return "join.j6_skew_coop";
    default:
        return "join.j2_chained_probe";
    }
}

const char *JoinVariantEnumToFamily(int32_t variant_enum) {
    switch (variant_enum) {
    case TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST:
        return "hash_join_smem_broadcast";
    case TQEX_JOIN_VARIANT_J2_CHAINED_PROBE:
        return "hash_join_chained_probe";
    case TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED:
        return "hash_join_radix_partitioned";
    case TQEX_JOIN_VARIANT_J4_SEMI_BLOOM:
        return "hash_join_semi_bloom";
    case TQEX_JOIN_VARIANT_J5_RANGE_NLJ:
        return "hash_join_range_nlj";
    case TQEX_JOIN_VARIANT_J6_SKEW_COOP:
        return "hash_join_skew_coop";
    default:
        return "hash_join_chained_probe";
    }
}

bool TryParseForcedJoinVariant(const std::string &forced, int32_t &out_hint) {
    if (forced == "join.j1_smem_broadcast") {
        out_hint = TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST;
        return true;
    }
    if (forced == "join.j2_chained_probe") {
        out_hint = TQEX_JOIN_VARIANT_J2_CHAINED_PROBE;
        return true;
    }
    if (forced == "join.j3_radix_partitioned") {
        out_hint = TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED;
        return true;
    }
    if (forced == "join.j4_semi_bloom") {
        out_hint = TQEX_JOIN_VARIANT_J4_SEMI_BLOOM;
        return true;
    }
    if (forced == "join.j5_range_nlj") {
        out_hint = TQEX_JOIN_VARIANT_J5_RANGE_NLJ;
        return true;
    }
    if (forced == "join.j6_skew_coop") {
        out_hint = TQEX_JOIN_VARIANT_J6_SKEW_COOP;
        return true;
    }
    return false;
}

uint8_t FlipRangeOp(uint8_t cmp_op) {
    switch (cmp_op) {
    case TQEX_JOIN_CMP_LT:
        return static_cast<uint8_t>(TQEX_JOIN_CMP_GT);
    case TQEX_JOIN_CMP_LE:
        return static_cast<uint8_t>(TQEX_JOIN_CMP_GE);
    case TQEX_JOIN_CMP_GT:
        return static_cast<uint8_t>(TQEX_JOIN_CMP_LT);
    case TQEX_JOIN_CMP_GE:
        return static_cast<uint8_t>(TQEX_JOIN_CMP_LE);
    default:
        return cmp_op;
    }
}

struct ScopedJoinBloomFilter {
    TqexJoinBloomFilterHandle handle;
    bool active;

    ScopedJoinBloomFilter() : active(false) {
        std::memset(&handle, 0, sizeof(handle));
    }
    ~ScopedJoinBloomFilter() {
        if (active) {
            const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
            if (api.hash_join_v2_destroy_bloom != nullptr) {
                (void)api.hash_join_v2_destroy_bloom(&handle);
            }
            active = false;
        }
    }

    ScopedJoinBloomFilter(const ScopedJoinBloomFilter &) = delete;
    ScopedJoinBloomFilter &operator=(const ScopedJoinBloomFilter &) = delete;
};

struct ScopedDelimStackGuard {
    std::vector<const TcrDeviceTable *> &stack;

    ScopedDelimStackGuard(std::vector<const TcrDeviceTable *> &st, const TcrDeviceTable *tbl)
        : stack(st) {
        stack.push_back(tbl);
    }
    ~ScopedDelimStackGuard() {
        if (!stack.empty()) {
            stack.pop_back();
        }
    }
};

void SetJoinInstr(TqexExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1,
                  uint8_t s2, uint8_t rtype, int64_t imm_i64 = 0LL) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = rtype;
    ins.imm_i64 = imm_i64;
}

// Appends projected columns from `src` (applying `proj_map` if non-empty) gathered via `d_ids`.
void AppendProjectedGatheredCols(const TcrDeviceTable &src, const vector<idx_t> &proj_map,
                                 const int32_t *d_ids, uint64_t out_rows,
                                 bool allow_null_sentinel, int32_t device_id,
                                 TcrDeviceTable &dst) {
    if (proj_map.empty()) {
        for (size_t c = 0; c < src.columns.size(); ++c) {
            dst.columns.push_back(
                GatherTcrColumn(src.columns[c], d_ids, out_rows, allow_null_sentinel, device_id));
        }
    } else {
        for (size_t i = 0; i < proj_map.size(); ++i) {
            const idx_t src_c = proj_map[i];
            dst.columns.push_back(GatherTcrColumn(src.columns[src_c], d_ids, out_rows,
                                                  allow_null_sentinel, device_id));
        }
    }
}

void AppendProjectedClonedCols(const TcrDeviceTable &src, const vector<idx_t> &proj_map,
                               int32_t /*device_id*/, TcrDeviceTable &dst) {
    if (proj_map.empty()) {
        for (size_t c = 0; c < src.columns.size(); ++c) {
            dst.columns.push_back(ShareTcrColumn(src.columns[c]));
        }
    } else {
        for (size_t i = 0; i < proj_map.size(); ++i) {
            dst.columns.push_back(ShareTcrColumn(src.columns[proj_map[i]]));
        }
    }
}

inline uint64_t PackBindingKeyB(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(b.column_index);
}

bool CollectJoinColRefBindings(const Expression &expr,
                               std::unordered_set<uint64_t> &bindings_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        bindings_out.insert(PackBindingKeyB(cr.binding));
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_LAMBDA || cls == ExpressionClass::BOUND_LAMBDA_REF ||
        cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !CollectJoinColRefBindings(child, bindings_out)) {
            ok = false;
        }
    });
    return ok;
}

struct LateProbePayloadOverride {
    const TcrDeviceTable *orig_lhs;
    const TcrDeviceBuffer *d_lhs_orig_ids;
    uint64_t lhs_compacted_rows;
    const TcrDeviceTable *orig_rhs;
    const TcrDeviceBuffer *d_rhs_orig_ids;
    uint64_t rhs_compacted_rows;

    LateProbePayloadOverride()
        : orig_lhs(nullptr),
          d_lhs_orig_ids(nullptr),
          lhs_compacted_rows(0ULL),
          orig_rhs(nullptr),
          d_rhs_orig_ids(nullptr),
          rhs_compacted_rows(0ULL) {}
};

TcrDeviceBuffer MapCompactedJoinRowIdsOnGpu(TcrExecRuntimeState &state,
                                            const TcrDeviceBuffer &d_orig_ids, uint64_t orig_count,
                                            const int32_t *d_match_ids, uint64_t match_count) {
    TcrDeviceBuffer d_mapped;
    if (match_count == 0ULL) {
        return d_mapped;
    }
    d_mapped.Allocate(match_count * sizeof(int32_t), state.device_id);
    TqexTcrColumnView src_v;
    std::memset(&src_v, 0, sizeof(src_v));
    src_v.data = d_orig_ids.Data();
    src_v.row_count = orig_count;
    src_v.dtype = TQEX_TCR_I32;
    src_v.storage_kind = TQEX_TCR_STORAGE_FLAT;

    TqexTcrColumnView dst_v;
    std::memset(&dst_v, 0, sizeof(dst_v));
    dst_v.data = d_mapped.Data();
    dst_v.row_count = match_count;
    dst_v.dtype = TQEX_TCR_I32;
    dst_v.storage_kind = TQEX_TCR_STORAGE_FLAT;

    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    CheckTcrStatus(
        papi.gather(&src_v, d_match_ids, match_count, 0u, &dst_v, state.device_id),
        "ExecuteJoinNode:map_late_probe_ids");
    state.RecordKernelLaunch(1ULL);
    return d_mapped;
}

// Core join executor shared by COMPARISON_JOIN, ANY_JOIN, CROSS_PRODUCT, and DELIM_JOIN.
TcrDeviceTable ExecuteJoinOnTables(TcrExecRuntimeState &state, const TcrExecNode &node,
                                   const TcrDeviceTable &lhs_table,
                                   const TcrDeviceTable &rhs_table,
                                   const LateProbePayloadOverride *late_override = nullptr) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoinV2()) {
        throw NotImplementedException(
            "Zero-LibTorch hash_join_v2 symbols unavailable in libtqex_rocm_fast.so");
    }

    TqexJoinKind join_kind = TQEX_JOIN_INNER;
    bool flipped_sides = false;
    if (!TryMapDuckDbJoinType(node.join_type, join_kind, flipped_sides)) {
        throw NotImplementedException("Unsupported SQL JoinType in GPU executor");
    }

    int32_t forced_join_hint = TQEX_JOIN_VARIANT_AUTO;
    const bool has_forced_join = TryParseForcedJoinVariant(state.forced_variant, forced_join_hint);

    // For INNER joins, prefer putting the smaller relation on the build side (also enables J1
    // SMEM broadcast whenever either side has <= 4096 rows).
    bool inner_swapped = false;
    if (join_kind == TQEX_JOIN_INNER && !flipped_sides &&
        lhs_table.row_count < rhs_table.row_count) {
        if (!has_forced_join || forced_join_hint == TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST ||
            forced_join_hint == TQEX_JOIN_VARIANT_J2_CHAINED_PROBE ||
            forced_join_hint == TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED) {
            inner_swapped = true;
        }
    }
    const bool swapped = flipped_sides || inner_swapped;

    // Logical probe = LHS (unless swapped -> RHS); logical build = RHS (unless swapped -> LHS).
    const TcrDeviceTable &probe_src = swapped ? rhs_table : lhs_table;
    const TcrDeviceTable &build_src = swapped ? lhs_table : rhs_table;

    // Build working copies that hold original columns (for inline residual indexing) plus
    // any pre-evaluated join key expressions appended at the end.
    TcrDeviceTable probe_work;
    probe_work.row_count = probe_src.row_count;
    probe_work.device_id = state.device_id;
    probe_work.bindings = probe_src.bindings;

    TcrDeviceTable build_work;
    build_work.row_count = build_src.row_count;
    build_work.device_id = state.device_id;
    build_work.bindings = build_src.bindings;

    // Keep lightweight views into source columns plus owned evaluated key columns.
    std::vector<TcrDeviceColumn> extra_probe_keys;
    std::vector<TcrDeviceColumn> extra_build_keys;
    std::vector<TqexTcrColumnView> probe_views;
    std::vector<TqexTcrColumnView> build_views;
    probe_views.reserve(probe_src.columns.size() + node.join_conditions.size());
    build_views.reserve(build_src.columns.size() + node.join_conditions.size());
    for (size_t c = 0; c < probe_src.columns.size(); ++c) {
        probe_views.push_back(probe_src.columns[c].MakeView());
    }
    for (size_t c = 0; c < build_src.columns.size(); ++c) {
        build_views.push_back(build_src.columns[c].MakeView());
    }

    if (node.join_conditions.size() > TQEX_HASH_JOIN_MAX_KEYS) {
        throw NotImplementedException("GPU join exceeds 16 join key conditions");
    }

    std::vector<TqexJoinKeySpec> key_specs;
    key_specs.reserve(node.join_conditions.size());
    extra_probe_keys.reserve(node.join_conditions.size());
    extra_build_keys.reserve(node.join_conditions.size());

    uint32_t num_equi = 0u;
    uint32_t num_non_equi = 0u;
    uint32_t ndf_mask = 0u;

    for (size_t k = 0; k < node.join_conditions.size(); ++k) {
        const TcrExecJoinCondSpec &cond = node.join_conditions[k];
        CheckNonBinaryCollationOrThrow(*cond.left);
        CheckNonBinaryCollationOrThrow(*cond.right);

        TqexJoinRangeOp range_op = TQEX_JOIN_CMP_EQ;
        bool is_ndf = false;
        if (!TryMapDuckDbComparisonToJoinRangeOp(cond.comparison, range_op, is_ndf)) {
            throw NotImplementedException("Unsupported join comparison operator");
        }

        // Evaluate condition left on lhs_table and right on rhs_table.
        TcrDeviceColumn l_key =
            EvaluateExprOnGpu(state, lhs_table, *cond.left, ExprLoweringSite::JOIN_RESIDUAL);
        TcrDeviceColumn r_key =
            EvaluateExprOnGpu(state, rhs_table, *cond.right, ExprLoweringSite::JOIN_RESIDUAL);

        if (l_key.dtype != r_key.dtype) {
            r_key = CastColumnOnGpu(state, r_key, l_key.logical_type);
        }

        uint8_t cmp_u8 = static_cast<uint8_t>(range_op);
        if (swapped) {
            cmp_u8 = FlipRangeOp(cmp_u8);
            extra_build_keys.push_back(std::move(l_key));
            extra_probe_keys.push_back(std::move(r_key));
        } else {
            extra_probe_keys.push_back(std::move(l_key));
            extra_build_keys.push_back(std::move(r_key));
        }

        const uint32_t p_idx = static_cast<uint32_t>(probe_views.size());
        const uint32_t b_idx = static_cast<uint32_t>(build_views.size());
        probe_views.push_back(extra_probe_keys.back().MakeView());
        build_views.push_back(extra_build_keys.back().MakeView());

        TqexJoinKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.build_col_idx = b_idx;
        ks.probe_col_idx = p_idx;
        ks.is_not_distinct_from = is_ndf ? 1u : 0u;
        ks.cmp_op = cmp_u8;
        key_specs.push_back(ks);

        if (cmp_u8 == TQEX_JOIN_CMP_EQ) {
            ++num_equi;
        } else {
            ++num_non_equi;
        }
        if (is_ndf) {
            ndf_mask |= (1u << static_cast<uint32_t>(k));
        }
    }

    // Native join kernels require cols != nullptr when num_cols > 0 (and at least 1 dummy col
    // for pure CROSS_PRODUCT if a side has 0 columns).
    TcrDeviceColumn dummy_probe_col;
    TcrDeviceColumn dummy_build_col;
    if (probe_views.empty()) {
        dummy_probe_col = MakeConstantColumnOnGpu(
            Value::TINYINT(0), LogicalType::TINYINT, probe_src.row_count, state.device_id);
        probe_views.push_back(dummy_probe_col.MakeView());
    }
    if (build_views.empty()) {
        dummy_build_col = MakeConstantColumnOnGpu(
            Value::TINYINT(0), LogicalType::TINYINT, build_src.row_count, state.device_id);
        build_views.push_back(dummy_build_col.MakeView());
    }

    // Handle optional residual join_predicate (inline in GPU kernel when possible, or post-join
    // GPU filter on INNER / CROSS_PRODUCT when expression uses string ops / I128 / >32 cols).
    TqexExprProgramDesc residual_prog;
    bool has_inline_residual = false;
    bool post_filter_residual = false;
    if (node.join_predicate) {
        CheckNonBinaryCollationOrThrow(*node.join_predicate);
        // Inline residual uses combined [0..build_src_cols-1], [build_src_cols..total-1];
        // Note: build_views/probe_views may have appended key columns, so build a descriptor
        // view only over the original source columns when checking inline lowering.
        const bool can_inline =
            (build_views.size() == build_src.columns.size() ||
             build_src.columns.size() + probe_src.columns.size() <= 32u) &&
            TryLowerJoinResidualProgram(*node.join_predicate, build_src, probe_src, residual_prog);
        if (can_inline && build_views.size() == build_src.columns.size()) {
            has_inline_residual = true;
        } else if (can_inline) {
            // Adjust probe column indices for appended extra build key columns.
            const uint8_t orig_b = static_cast<uint8_t>(build_src.columns.size());
            const uint8_t new_b = static_cast<uint8_t>(build_views.size());
            const size_t total_v = build_views.size() + probe_views.size();
            if (total_v <= 32u) {
                for (uint16_t pc = 0; pc < residual_prog.num_instructions; ++pc) {
                    TqexExprInstr &ins = residual_prog.instructions[pc];
                    if (ins.opcode == TQEX_EOP_COLUMN && ins.src0_reg >= orig_b) {
                        ins.src0_reg = static_cast<uint8_t>((ins.src0_reg - orig_b) + new_b);
                    }
                }
                residual_prog.num_inputs = static_cast<uint8_t>(total_v);
                has_inline_residual = true;
            }
        }
        if (!has_inline_residual) {
            if (join_kind == TQEX_JOIN_INNER) {
                post_filter_residual = true;
            } else {
                throw NotImplementedException(
                    "Complex non-inline residual predicate on outer/semi/anti/mark/single join");
            }
        }
    }

    // Decide Core (J1/J2/J3) vs Spec (J4/J5/J6) routing.
    bool use_spec = false;
    int32_t variant_hint = TQEX_JOIN_VARIANT_AUTO;
    if (has_forced_join) {
        variant_hint = forced_join_hint;
        if (forced_join_hint == TQEX_JOIN_VARIANT_J4_SEMI_BLOOM ||
            forced_join_hint == TQEX_JOIN_VARIANT_J5_RANGE_NLJ ||
            forced_join_hint == TQEX_JOIN_VARIANT_J6_SKEW_COOP) {
            use_spec = true;
        } else {
            // Forced Core variant (J1/J2/J3): must have >= 1 equi key and 0 non-equi keys.
            if (num_equi == 0u || num_non_equi > 0u) {
                throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant);
            }
            use_spec = false;
        }
    } else {
        if (num_equi == 0u || num_non_equi > 0u || join_kind == TQEX_JOIN_SEMI ||
            join_kind == TQEX_JOIN_ANTI || join_kind == TQEX_JOIN_MARK) {
            use_spec = true;
        } else {
            use_spec = false;
        }
    }

    // Materialize resident GpuColumnStore refs ONLY where required by the target join kernel:
    //  - J4/J5/J6 (`use_spec`) requires FLAT views on key columns and inline residual inputs.
    //  - J1/J2/J3 (`!use_spec`) natively consumes compressed VARCHAR_NATIVE_REF / VARCHAR_DICT_REF
    //    keys, while FIXED_COMP_REF keys are unpacked width-safely via EnsureFlatOnGpu to handle
    //    auto-narrowed GpuFixedCol widths (1/2/4B). Non-key payload columns remain zero-copy refs!
    std::vector<TcrDeviceColumn> residual_flat_holders;
    const size_t base_probe_cols = probe_src.columns.size();
    const size_t base_build_cols = build_src.columns.size();
    for (size_t k = 0; k < extra_probe_keys.size(); ++k) {
        if (extra_probe_keys[k].IsStoreRef() &&
            (use_spec || extra_probe_keys[k].storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF)) {
            EnsureFlatOnGpu(extra_probe_keys[k], state.device_id);
            probe_views[base_probe_cols + k] = extra_probe_keys[k].MakeView();
        }
    }
    for (size_t k = 0; k < extra_build_keys.size(); ++k) {
        if (extra_build_keys[k].IsStoreRef() &&
            (use_spec || extra_build_keys[k].storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF)) {
            EnsureFlatOnGpu(extra_build_keys[k], state.device_id);
            build_views[base_build_cols + k] = extra_build_keys[k].MakeView();
        }
    }
    if (has_inline_residual) {
        residual_flat_holders.reserve(base_build_cols + base_probe_cols);
        for (size_t c = 0; c < base_build_cols; ++c) {
            if (build_src.columns[c].IsStoreRef()) {
                residual_flat_holders.push_back(
                    MaterializeStoreRefToFlatOnGpu(build_src.columns[c], state.device_id));
                build_views[c] = residual_flat_holders.back().MakeView();
            }
        }
        for (size_t c = 0; c < base_probe_cols; ++c) {
            if (probe_src.columns[c].IsStoreRef()) {
                residual_flat_holders.push_back(
                    MaterializeStoreRefToFlatOnGpu(probe_src.columns[c], state.device_id));
                probe_views[c] = residual_flat_holders.back().MakeView();
            }
        }
        for (size_t k = 0; k < extra_build_keys.size(); ++k) {
            if (extra_build_keys[k].IsStoreRef()) {
                EnsureFlatOnGpu(extra_build_keys[k], state.device_id);
                build_views[base_build_cols + k] = extra_build_keys[k].MakeView();
            }
        }
        for (size_t k = 0; k < extra_probe_keys.size(); ++k) {
            if (extra_probe_keys[k].IsStoreRef()) {
                EnsureFlatOnGpu(extra_probe_keys[k], state.device_id);
                probe_views[base_probe_cols + k] = extra_probe_keys[k].MakeView();
            }
        }
    }

    TqexTcrTableDesc build_desc;
    std::memset(&build_desc, 0, sizeof(build_desc));
    build_desc.num_cols = static_cast<uint32_t>(build_views.size());
    build_desc.row_count = build_src.row_count;
    build_desc.cols = &build_views[0];

    TqexTcrTableDesc probe_desc;
    std::memset(&probe_desc, 0, sizeof(probe_desc));
    probe_desc.num_cols = static_cast<uint32_t>(probe_views.size());
    probe_desc.row_count = probe_src.row_count;
    probe_desc.cols = &probe_views[0];

    // Build optional Blocked Bloom & ZoneMap pushdown filter for J4 SEMI/ANTI/MARK or forced J4.
    ScopedJoinBloomFilter bloom;
    const bool want_bloom =
        use_spec && num_equi > 0u &&
        (variant_hint == TQEX_JOIN_VARIANT_J4_SEMI_BLOOM ||
         (variant_hint == TQEX_JOIN_VARIANT_AUTO &&
          (join_kind == TQEX_JOIN_SEMI || join_kind == TQEX_JOIN_ANTI ||
           join_kind == TQEX_JOIN_MARK)));
    if (want_bloom) {
        const int32_t brc = api.hash_join_v2_build_bloom(
            &build_desc, &key_specs[0], static_cast<uint32_t>(key_specs.size()), &bloom.handle,
            state.device_id);
        if (brc == TQEX_JOIN_OK) {
            bloom.active = true;
            state.RecordKernelLaunch(1ULL);
        } else if (variant_hint == TQEX_JOIN_VARIANT_J4_SEMI_BLOOM) {
            ThrowOnJoinV2Status(brc);
        }
    }

    TqexJoinPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.join_kind = static_cast<int32_t>(join_kind);
    plan.variant_hint = variant_hint;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.is_not_distinct_from_mask = ndf_mask;
    plan.keys = key_specs.empty() ? nullptr : &key_specs[0];
    plan.residual_expr_or_null = has_inline_residual ? &residual_prog : nullptr;
    plan.bloom_pushdown_or_null = bloom.active ? &bloom.handle : nullptr;

    // Allocate output buffers with automatic resize on TQEX_JOIN_ERR_BUFFER_TOO_SMALL.
    const bool is_mark = (join_kind == TQEX_JOIN_MARK);
    const bool is_semi_anti = (join_kind == TQEX_JOIN_SEMI || join_kind == TQEX_JOIN_ANTI);
    uint64_t cap_pairs = is_mark
                             ? probe_src.row_count
                             : std::max<uint64_t>(
                                   64ULL, std::max<uint64_t>(probe_src.row_count,
                                                             build_src.row_count) *
                                              2ULL);

    TcrDeviceBuffer d_probe_ids;
    TcrDeviceBuffer d_build_ids;
    TcrDeviceBuffer d_mark_vals;
    TcrDeviceBuffer d_mark_valid;
    TqexJoinResultDesc res;
    std::memset(&res, 0, sizeof(res));

    for (int attempt = 0; attempt < 8; ++attempt) {
        std::memset(&res, 0, sizeof(res));
        res.capacity_pairs = cap_pairs;
        if (is_mark) {
            if (probe_src.row_count > 0ULL) {
                d_mark_vals.Allocate(probe_src.row_count, state.device_id);
                d_mark_valid.Allocate(BitmaskWordCount(probe_src.row_count) * sizeof(uint64_t),
                                      state.device_id);
                res.d_mark_values_out = d_mark_vals.As<uint8_t>();
                res.d_mark_valid_bits_out = d_mark_valid.As<uint64_t>();
            }
        } else if (cap_pairs > 0ULL) {
            d_probe_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
            d_build_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
            res.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
            res.d_build_row_ids_out = d_build_ids.As<int32_t>();
        }

        const int32_t rc =
            use_spec ? api.hash_join_v2_spec_eval(&build_desc, &probe_desc, &plan, &res,
                                                  state.device_id)
                     : api.hash_join_v2_core_eval(&build_desc, &probe_desc, &plan, &res,
                                                  state.device_id);
        if (rc == TQEX_JOIN_ERR_BUFFER_TOO_SMALL) {
            uint64_t next_cap = std::max<uint64_t>(res.out_match_count, cap_pairs * 2ULL);
            if (next_cap <= cap_pairs) {
                ThrowOnJoinV2Status(rc);
            }
            cap_pairs = next_cap;
            continue;
        }
        if (rc != TQEX_JOIN_OK) {
            ThrowOnJoinV2Status(rc);
        }
        break;
    }

    state.RecordVariant(JoinVariantEnumToId(res.executed_variant),
                        JoinVariantEnumToFamily(res.executed_variant));
    state.RecordKernelLaunch(1ULL);

    const uint64_t out_n = res.out_match_count;

    // 1. MARK join output: [projected LHS cols..., mark_bool_col].
    if (is_mark) {
        TcrDeviceTable out;
        out.row_count = lhs_table.row_count;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        AppendProjectedClonedCols(lhs_table, node.left_projection_map, state.device_id, out);

        TcrDeviceColumn mark_col;
        mark_col.logical_type = LogicalType::BOOLEAN;
        mark_col.dtype = TQEX_TCR_BOOL;
        mark_col.row_count = lhs_table.row_count;
        mark_col.has_nulls = (lhs_table.row_count > 0ULL);
        mark_col.device_id = state.device_id;
        mark_col.data = std::move(d_mark_vals);
        mark_col.valid_bits = std::move(d_mark_valid);
        out.columns.push_back(std::move(mark_col));
        return out;
    }

    // 2. SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI output: ONLY surviving probe side!
    if (is_semi_anti) {
        TcrDeviceTable out;
        out.row_count = out_n;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        if (flipped_sides) {
            if (late_override != nullptr && late_override->orig_rhs != nullptr &&
                late_override->d_rhs_orig_ids != nullptr) {
                TcrDeviceBuffer d_mapped = MapCompactedJoinRowIdsOnGpu(
                    state, *late_override->d_rhs_orig_ids, late_override->rhs_compacted_rows,
                    d_probe_ids.As<int32_t>(), out_n);
                AppendProjectedGatheredCols(*late_override->orig_rhs, node.right_projection_map,
                                            d_mapped.As<int32_t>(), out_n, false, state.device_id,
                                            out);
            } else {
                AppendProjectedGatheredCols(rhs_table, node.right_projection_map,
                                            d_probe_ids.As<int32_t>(), out_n, false,
                                            state.device_id, out);
            }
        } else {
            if (late_override != nullptr && late_override->orig_lhs != nullptr &&
                late_override->d_lhs_orig_ids != nullptr) {
                TcrDeviceBuffer d_mapped = MapCompactedJoinRowIdsOnGpu(
                    state, *late_override->d_lhs_orig_ids, late_override->lhs_compacted_rows,
                    d_probe_ids.As<int32_t>(), out_n);
                AppendProjectedGatheredCols(*late_override->orig_lhs, node.left_projection_map,
                                            d_mapped.As<int32_t>(), out_n, false, state.device_id,
                                            out);
            } else {
                AppendProjectedGatheredCols(lhs_table, node.left_projection_map,
                                            d_probe_ids.As<int32_t>(), out_n, false,
                                            state.device_id, out);
            }
        }
        return out;
    }

    // 3. INNER / LEFT / RIGHT / FULL / SINGLE output: [projected LHS..., projected RHS...].
    const int32_t *d_lhs_ids = swapped ? d_build_ids.As<int32_t>() : d_probe_ids.As<int32_t>();
    const int32_t *d_rhs_ids = swapped ? d_probe_ids.As<int32_t>() : d_build_ids.As<int32_t>();
    const bool lhs_nullable = (join_kind == TQEX_JOIN_RIGHT || join_kind == TQEX_JOIN_FULL);
    const bool rhs_nullable = (join_kind == TQEX_JOIN_LEFT || join_kind == TQEX_JOIN_FULL ||
                               join_kind == TQEX_JOIN_SINGLE);

    if (post_filter_residual && out_n > 0ULL) {
        // Materialize all LHS + RHS columns temporarily so full GPU residual predicate can bind.
        TcrDeviceTable combined;
        combined.row_count = out_n;
        combined.device_id = state.device_id;
        combined.bindings.reserve(lhs_table.bindings.size() + rhs_table.bindings.size());
        combined.columns.reserve(lhs_table.columns.size() + rhs_table.columns.size());
        for (size_t c = 0; c < lhs_table.columns.size(); ++c) {
            combined.bindings.push_back(lhs_table.bindings[c]);
            combined.columns.push_back(
                GatherTcrColumn(lhs_table.columns[c], d_lhs_ids, out_n, false, state.device_id));
        }
        for (size_t c = 0; c < rhs_table.columns.size(); ++c) {
            combined.bindings.push_back(rhs_table.bindings[c]);
            combined.columns.push_back(
                GatherTcrColumn(rhs_table.columns[c], d_rhs_ids, out_n, false, state.device_id));
        }

        TcrDeviceColumn pred = EvaluateExprOnGpu(state, combined, *node.join_predicate,
                                                 ExprLoweringSite::JOIN_RESIDUAL);
        if (pred.IsStoreRef()) {
            EnsureFlatOnGpu(pred, state.device_id);
        }
        TcrDeviceBuffer d_sel_ids(out_n * sizeof(uint32_t), state.device_id);
        uint64_t final_n = 0ULL;
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        CheckTcrStatus(papi.select_nonzero(pred.data.As<uint8_t>(), pred.valid_bits.As<uint64_t>(),
                                           out_n, d_sel_ids.As<uint32_t>(), &final_n,
                                           state.device_id),
                       "ExecuteJoinNode:post_filter_select_nonzero");
        state.RecordKernelLaunch(1ULL);

        TcrDeviceTable out;
        out.row_count = final_n;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        const size_t lhs_cnt = lhs_table.columns.size();
        if (node.left_projection_map.empty()) {
            for (size_t c = 0; c < lhs_cnt; ++c) {
                out.columns.push_back(GatherTcrColumn(combined.columns[c], d_sel_ids.As<int32_t>(),
                                                      final_n, false, state.device_id));
            }
        } else {
            for (size_t i = 0; i < node.left_projection_map.size(); ++i) {
                out.columns.push_back(GatherTcrColumn(combined.columns[node.left_projection_map[i]],
                                                      d_sel_ids.As<int32_t>(), final_n, false,
                                                      state.device_id));
            }
        }
        if (node.right_projection_map.empty()) {
            for (size_t c = 0; c < rhs_table.columns.size(); ++c) {
                out.columns.push_back(GatherTcrColumn(combined.columns[lhs_cnt + c],
                                                      d_sel_ids.As<int32_t>(), final_n, false,
                                                      state.device_id));
            }
        } else {
            for (size_t i = 0; i < node.right_projection_map.size(); ++i) {
                out.columns.push_back(GatherTcrColumn(
                    combined.columns[lhs_cnt + node.right_projection_map[i]],
                    d_sel_ids.As<int32_t>(), final_n, false, state.device_id));
            }
        }
        return out;
    }

    TcrDeviceTable out;
    out.row_count = out_n;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    if (late_override != nullptr && late_override->orig_lhs != nullptr &&
        late_override->d_lhs_orig_ids != nullptr && !lhs_nullable) {
        TcrDeviceBuffer d_mapped_lhs = MapCompactedJoinRowIdsOnGpu(
            state, *late_override->d_lhs_orig_ids, late_override->lhs_compacted_rows, d_lhs_ids,
            out_n);
        AppendProjectedGatheredCols(*late_override->orig_lhs, node.left_projection_map,
                                    d_mapped_lhs.As<int32_t>(), out_n, false, state.device_id, out);
    } else {
        AppendProjectedGatheredCols(lhs_table, node.left_projection_map, d_lhs_ids, out_n,
                                    lhs_nullable, state.device_id, out);
    }
    if (late_override != nullptr && late_override->orig_rhs != nullptr &&
        late_override->d_rhs_orig_ids != nullptr && !rhs_nullable) {
        TcrDeviceBuffer d_mapped_rhs = MapCompactedJoinRowIdsOnGpu(
            state, *late_override->d_rhs_orig_ids, late_override->rhs_compacted_rows, d_rhs_ids,
            out_n);
        AppendProjectedGatheredCols(*late_override->orig_rhs, node.right_projection_map,
                                    d_mapped_rhs.As<int32_t>(), out_n, false, state.device_id, out);
    } else {
        AppendProjectedGatheredCols(rhs_table, node.right_projection_map, d_rhs_ids, out_n,
                                    rhs_nullable, state.device_id, out);
    }
    return out;
}

bool TryExtractConstantInt64(const Expression &expr, int64_t &out_val) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull()) {
        return false;
    }
    switch (c.return_type.id()) {
    case LogicalTypeId::TINYINT:
        out_val = TinyIntValue::Get(c.value);
        return true;
    case LogicalTypeId::SMALLINT:
        out_val = SmallIntValue::Get(c.value);
        return true;
    case LogicalTypeId::INTEGER:
        out_val = IntegerValue::Get(c.value);
        return true;
    case LogicalTypeId::BIGINT:
        out_val = BigIntValue::Get(c.value);
        return true;
    default:
        return false;
    }
}

bool TryExtractWindowDefaultBits(const Expression &expr, const LogicalType &val_type,
                                 TqexTcrDType val_dtype, int64_t &out_bits) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull()) {
        return false;
    }
    Value v = c.value;
    if (v.type() != val_type) {
        v = v.DefaultCastAs(val_type);
    }
    switch (val_dtype) {
    case TQEX_TCR_BOOL:
        out_bits = BooleanValue::Get(v) ? 1LL : 0LL;
        return true;
    case TQEX_TCR_I8:
        out_bits = static_cast<int64_t>(TinyIntValue::Get(v));
        return true;
    case TQEX_TCR_I16:
        out_bits = static_cast<int64_t>(SmallIntValue::Get(v));
        return true;
    case TQEX_TCR_I32:
        out_bits = (val_type.id() == LogicalTypeId::DATE)
                       ? static_cast<int64_t>(DateValue::Get(v).days)
                       : static_cast<int64_t>(IntegerValue::Get(v));
        return true;
    case TQEX_TCR_I64:
        if (val_type.id() == LogicalTypeId::DECIMAL) {
            if (val_type.InternalType() == PhysicalType::INT16) {
                out_bits = static_cast<int64_t>(SmallIntValue::Get(v));
            } else if (val_type.InternalType() == PhysicalType::INT32) {
                out_bits = static_cast<int64_t>(IntegerValue::Get(v));
            } else {
                out_bits = BigIntValue::Get(v);
            }
            return true;
        }
        out_bits = BigIntValue::Get(v);
        return true;
    case TQEX_TCR_F32: {
        const float f = FloatValue::Get(v);
        uint32_t b = 0u;
        std::memcpy(&b, &f, sizeof(b));
        out_bits = static_cast<int64_t>(b);
        return true;
    }
    case TQEX_TCR_F64: {
        const double d = DoubleValue::Get(v);
        std::memcpy(&out_bits, &d, sizeof(d));
        return true;
    }
    default:
        return false;
    }
}

enum : uint64_t { kRowIdPointLookupMaxBuildRows = 65536ULL };

struct RowIdProbeCandidate {
    size_t probe_side;
    size_t build_side;
    size_t cond_idx;
    const TcrExecNode *proj_node;
    const TcrExecNode *scan_node;
    std::shared_ptr<TzdbTableHandle> tz;
    std::vector<uint32_t> scan_col_indices;

    RowIdProbeCandidate()
        : probe_side(0u),
          build_side(1u),
          cond_idx(0u),
          proj_node(nullptr),
          scan_node(nullptr) {}
};

std::shared_ptr<TzdbTableHandle> TryResolveTzdbHandleForScan(TcrExecRuntimeState &state,
                                                             const TcrExecNode &scan_node) {
    if (scan_node.kind != TcrExecNodeKind::SEQ_SCAN || !scan_node.bind_data) {
        return std::shared_ptr<TzdbTableHandle>();
    }
    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (tz) {
        return tz;
    }
    if (scan_node.table_function.name == "seq_scan") {
        TableScanBindData &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            DuckTableEntry &dt = bind.table.Cast<DuckTableEntry>();
            std::shared_ptr<TzdbTableHandle> companion =
                FindTzdbForDuckTable(state.exec_ctx.client, dt);
            if (companion &&
                static_cast<uint64_t>(dt.GetStorage().GetTotalRows()) == companion->total_rows()) {
                return companion;
            }
        }
    }
    return std::shared_ptr<TzdbTableHandle>();
}

bool TryMatchRowIdProbeSide(TcrExecRuntimeState &state, const TcrExecNode &join_node,
                            size_t probe_side, RowIdProbeCandidate &out_cand) {
    if (probe_side >= join_node.children.size() || !join_node.children[probe_side]) {
        return false;
    }
    const TcrExecNode *probe_root = join_node.children[probe_side].get();
    const TcrExecNode *proj_node = nullptr;
    const TcrExecNode *scan_node = probe_root;
    if (probe_root->kind == TcrExecNodeKind::PROJECTION) {
        if (probe_root->children.size() != 1u || !probe_root->children[0]) {
            return false;
        }
        if (probe_root->expressions.size() != probe_root->output_bindings.size() ||
            probe_root->expressions.size() != probe_root->output_types.size()) {
            return false;
        }
        for (size_t i = 0; i < probe_root->expressions.size(); ++i) {
            if (!probe_root->expressions[i] || probe_root->expressions[i]->IsVolatile() ||
                ExprContainsErrorFunction(*probe_root->expressions[i])) {
                return false;
            }
        }
        proj_node = probe_root;
        scan_node = probe_root->children[0].get();
    }
    if (!scan_node || scan_node->kind != TcrExecNodeKind::SEQ_SCAN) {
        return false;
    }
    if (!scan_node->table_function.projection_pushdown) {
        return false;
    }
    if ((scan_node->table_filters && !scan_node->table_filters->filters.empty()) ||
        !scan_node->expressions.empty()) {
        return false;
    }
    if (scan_node->column_ids.empty()) {
        return false;
    }

    std::shared_ptr<TzdbTableHandle> tz = TryResolveTzdbHandleForScan(state, *scan_node);
    if (!tz) {
        return false;
    }

    const bool use_proj_ids = !scan_node->projection_ids.empty();
    const size_t scan_out_cols =
        use_proj_ids ? scan_node->projection_ids.size() : scan_node->column_ids.size();
    if (scan_out_cols == 0u || scan_node->output_bindings.size() != scan_out_cols ||
        scan_node->output_types.size() != scan_out_cols) {
        return false;
    }

    std::vector<uint32_t> scan_col_indices;
    scan_col_indices.reserve(scan_out_cols);
    std::vector<ColumnBinding> scan_rowid_bindings;
    std::vector<idx_t> scan_rowid_slots;

    for (size_t i = 0; i < scan_out_cols; ++i) {
        const idx_t rel_idx =
            use_proj_ids ? scan_node->projection_ids[i] : static_cast<idx_t>(i);
        if (rel_idx >= scan_node->column_ids.size()) {
            return false;
        }
        const ColumnIndex &ci = scan_node->column_ids[rel_idx];
        if (!ci.GetChildIndexes().empty()) {
            return false;
        }
        TqexTcrDType bridge_dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(scan_node->output_types[i], bridge_dt)) {
            return false;
        }
        if (ci.IsRowIdColumn()) {
            if (scan_node->output_types[i].id() != LogicalTypeId::BIGINT &&
                scan_node->output_types[i].id() != LogicalTypeId::UBIGINT) {
                return false;
            }
            scan_col_indices.push_back(TzdbTableHandle::kRowIdColSentinel);
            scan_rowid_bindings.push_back(scan_node->output_bindings[i]);
            scan_rowid_slots.push_back(static_cast<idx_t>(i));
        } else if (ci.IsEmptyColumn()) {
            scan_col_indices.push_back(TzdbTableHandle::kEmptyColSentinel);
        } else if (ci.IsVirtualColumn()) {
            return false;
        } else {
            const idx_t primary_idx = ci.GetPrimaryIndex();
            if (primary_idx >= tz->num_cols()) {
                return false;
            }
            const uint32_t cidx = static_cast<uint32_t>(primary_idx);
            if (scan_node->output_types[i].InternalType() !=
                tz->duckdb_types()[cidx].InternalType()) {
                return false;
            }
            scan_col_indices.push_back(cidx);
        }
    }
    if (scan_rowid_bindings.empty()) {
        return false;
    }

    std::vector<ColumnBinding> probe_rowid_bindings;
    std::vector<idx_t> probe_rowid_slots;
    if (proj_node != nullptr) {
        for (size_t i = 0; i < proj_node->expressions.size(); ++i) {
            const Expression &pe = *proj_node->expressions[i];
            bool is_rowid_passthrough = false;
            if (pe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const ColumnBinding &b = pe.Cast<BoundColumnRefExpression>().binding;
                for (size_t r = 0; r < scan_rowid_bindings.size(); ++r) {
                    if (scan_rowid_bindings[r] == b) {
                        is_rowid_passthrough = true;
                        break;
                    }
                }
            } else if (pe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t slot = pe.Cast<BoundReferenceExpression>().index;
                for (size_t r = 0; r < scan_rowid_slots.size(); ++r) {
                    if (scan_rowid_slots[r] == slot) {
                        is_rowid_passthrough = true;
                        break;
                    }
                }
            }
            if (is_rowid_passthrough) {
                probe_rowid_bindings.push_back(proj_node->output_bindings[i]);
                probe_rowid_slots.push_back(static_cast<idx_t>(i));
            }
        }
        if (probe_rowid_bindings.empty()) {
            return false;
        }
    } else {
        probe_rowid_bindings = scan_rowid_bindings;
        probe_rowid_slots = scan_rowid_slots;
    }

    for (size_t k = 0; k < join_node.join_conditions.size(); ++k) {
        const TcrExecJoinCondSpec &cond = join_node.join_conditions[k];
        if (cond.comparison != ExpressionType::COMPARE_EQUAL || !cond.left || !cond.right) {
            continue;
        }
        const Expression &probe_expr = (probe_side == 0u) ? *cond.left : *cond.right;
        bool matches_rowid = false;
        if (probe_expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const ColumnBinding &b = probe_expr.Cast<BoundColumnRefExpression>().binding;
            for (size_t r = 0; r < probe_rowid_bindings.size(); ++r) {
                if (probe_rowid_bindings[r] == b) {
                    matches_rowid = true;
                    break;
                }
            }
        } else if (probe_expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t slot = probe_expr.Cast<BoundReferenceExpression>().index;
            for (size_t r = 0; r < probe_rowid_slots.size(); ++r) {
                if (probe_rowid_slots[r] == slot) {
                    matches_rowid = true;
                    break;
                }
            }
        }
        if (matches_rowid) {
            out_cand.probe_side = probe_side;
            out_cand.build_side = 1u - probe_side;
            out_cand.cond_idx = k;
            out_cand.proj_node = proj_node;
            out_cand.scan_node = scan_node;
            out_cand.tz = std::move(tz);
            out_cand.scan_col_indices = std::move(scan_col_indices);
            return true;
        }
    }
    return false;
}

bool TrySelectRowIdProbeCandidate(TcrExecRuntimeState &state, const TcrExecNode &node,
                                  RowIdProbeCandidate &out_cand) {
    if (node.kind != TcrExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u ||
        node.join_conditions.empty()) {
        return false;
    }
    if (node.join_type == JoinType::SEMI) {
        if (TryMatchRowIdProbeSide(state, node, 0u, out_cand)) {
            return true;
        }
        return TryMatchRowIdProbeSide(state, node, 1u, out_cand);
    }
    if (node.join_type == JoinType::RIGHT_SEMI) {
        if (TryMatchRowIdProbeSide(state, node, 1u, out_cand)) {
            return true;
        }
        return TryMatchRowIdProbeSide(state, node, 0u, out_cand);
    }
    if (node.join_type == JoinType::INNER) {
        RowIdProbeCandidate c0;
        RowIdProbeCandidate c1;
        const bool m0 = TryMatchRowIdProbeSide(state, node, 0u, c0);
        const bool m1 = TryMatchRowIdProbeSide(state, node, 1u, c1);
        if (m0 && !m1) {
            out_cand = std::move(c0);
            return true;
        }
        if (m1 && !m0) {
            out_cand = std::move(c1);
            return true;
        }
        if (m0 && m1) {
            if (c1.tz->total_rows() > c0.tz->total_rows() ||
                (c1.tz->total_rows() == c0.tz->total_rows() &&
                 c1.scan_col_indices.size() > c0.scan_col_indices.size())) {
                out_cand = std::move(c1);
            } else {
                out_cand = std::move(c0);
            }
            return true;
        }
    }
    return false;
}

bool TryExtractUniqueBuildRowIds(TcrExecRuntimeState &state, const TcrDeviceTable &build_table,
                                 const Expression &build_expr, uint64_t total_rows,
                                 std::vector<uint64_t> &unique_rids_out) {
    unique_rids_out.clear();
    if (build_table.row_count == 0ULL) {
        return true;
    }
    CheckNonBinaryCollationOrThrow(build_expr);
    TcrDeviceColumn key_col =
        EvaluateExprOnGpu(state, build_table, build_expr, ExprLoweringSite::JOIN_RESIDUAL);
    if (key_col.row_count != build_table.row_count) {
        return false;
    }

    const LogicalTypeId tid = key_col.logical_type.id();
    if (tid == LogicalTypeId::SQLNULL) {
        return true;
    }
    if (tid == LogicalTypeId::TINYINT || tid == LogicalTypeId::SMALLINT ||
        tid == LogicalTypeId::INTEGER || tid == LogicalTypeId::UTINYINT ||
        tid == LogicalTypeId::USMALLINT || tid == LogicalTypeId::UINTEGER) {
        key_col = CastColumnOnGpu(state, key_col, LogicalType::BIGINT);
    } else if (tid != LogicalTypeId::BIGINT && tid != LogicalTypeId::UBIGINT) {
        return false;
    }

    if (key_col.dtype != TQEX_TCR_I64 && key_col.dtype != TQEX_TCR_U64) {
        return false;
    }
    if (key_col.IsStoreRef()) {
        EnsureFlatOnGpu(key_col, state.device_id);
    }

    const uint64_t n = key_col.row_count;
    std::vector<uint64_t> h_valid;
    const bool check_valid = !key_col.valid_bits.Empty();
    if (check_valid) {
        const uint64_t vwords = BitmaskWordCount(n);
        h_valid.resize(static_cast<size_t>(vwords), 0ULL);
        key_col.valid_bits.CopyToHost(h_valid.data(), vwords * sizeof(uint64_t));
    }
    auto is_row_valid = [&](uint64_t i) -> bool {
        if (!check_valid) {
            return true;
        }
        return ((h_valid[static_cast<size_t>(i >> 6u)] >> (i & 63ULL)) & 1ULL) != 0ULL;
    };

    unique_rids_out.reserve(static_cast<size_t>(n));
    if (key_col.dtype == TQEX_TCR_U64) {
        std::vector<uint64_t> h_vals(static_cast<size_t>(n), 0ULL);
        key_col.data.CopyToHost(h_vals.data(), n * sizeof(uint64_t));
        for (uint64_t i = 0ULL; i < n; ++i) {
            if (!is_row_valid(i)) {
                continue;
            }
            const uint64_t rid = h_vals[static_cast<size_t>(i)];
            if (rid < total_rows) {
                unique_rids_out.push_back(rid);
            }
        }
    } else {
        std::vector<int64_t> h_vals(static_cast<size_t>(n), 0LL);
        key_col.data.CopyToHost(h_vals.data(), n * sizeof(int64_t));
        for (uint64_t i = 0ULL; i < n; ++i) {
            if (!is_row_valid(i)) {
                continue;
            }
            const int64_t rid = h_vals[static_cast<size_t>(i)];
            if (rid >= 0LL && static_cast<uint64_t>(rid) < total_rows) {
                unique_rids_out.push_back(static_cast<uint64_t>(rid));
            }
        }
    }

    if (unique_rids_out.size() > 1u) {
        std::sort(unique_rids_out.begin(), unique_rids_out.end());
        unique_rids_out.erase(std::unique(unique_rids_out.begin(), unique_rids_out.end()),
                              unique_rids_out.end());
    }
    return true;
}

} // namespace

// ============================================================================
// Join, Correlated DelimJoin / DelimGet, Materialized CTE / CTERef
// ============================================================================

TcrDeviceTable ExecuteJoinNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    RowIdProbeCandidate cand;
    if (TrySelectRowIdProbeCandidate(state, node, cand)) {
        // Evaluate the build side first: when it returns <= 65536 rows (e.g. DuckDB's
        // LateMaterialization TOP_N/LIMIT SEMI join or selective INNER join on rowid), point-fetch
        // ONLY the matching row IDs from `.tzdb` and feed the tiny probe subset into the existing
        // GPU join executor for 100% exact semantics (including extra conditions & predicates).
        TcrDeviceTable build_table = ExecuteTcrExecNode(state, *node.children[cand.build_side]);
        EnsureHostTableUploadedToGpu(state, build_table);
        EnsureCompactedOnGpu(build_table, state.device_id);

        auto finish_join = [&](TcrDeviceTable &probe_table) -> TcrDeviceTable {
            if (cand.probe_side == 0u) {
                return ExecuteJoinOnTables(state, node, probe_table, build_table);
            }
            return ExecuteJoinOnTables(state, node, build_table, probe_table);
        };

        auto record_empty_rowid_join_variant = [&]() {
            if (node.join_type == JoinType::SEMI || node.join_type == JoinType::RIGHT_SEMI) {
                state.RecordVariant("join.j4_semi_bloom", "hash_join_semi_bloom");
            } else {
                state.RecordVariant("join.j1_smem_broadcast", "hash_join_smem_broadcast");
            }
        };

        if (build_table.row_count == 0ULL) {
            SetStorageBackend("tzdb");
            SetStorageIoTransport(IoTransportKindToName(cand.tz->transport_kind()));
            if (state.forced_variant.empty()) {
                record_empty_rowid_join_variant();
                return MakeEmptyTableFromSchemaB(node.output_types, node.output_bindings,
                                                 state.device_id);
            }
            const TcrExecNode &probe_root = *node.children[cand.probe_side];
            TcrDeviceTable empty_probe = MakeEmptyTableFromSchemaB(
                probe_root.output_types, probe_root.output_bindings, state.device_id);
            return finish_join(empty_probe);
        }

        if (build_table.row_count <= kRowIdPointLookupMaxBuildRows) {
            const TcrExecJoinCondSpec &cond = node.join_conditions[cand.cond_idx];
            const Expression &build_expr = (cand.probe_side == 0u) ? *cond.right : *cond.left;
            std::vector<uint64_t> unique_rids;
            if (TryExtractUniqueBuildRowIds(state, build_table, build_expr, cand.tz->total_rows(),
                                            unique_rids)) {
                if (unique_rids.empty()) {
                    SetStorageBackend("tzdb");
                    SetStorageIoTransport(IoTransportKindToName(cand.tz->transport_kind()));
                    if (state.forced_variant.empty()) {
                        record_empty_rowid_join_variant();
                        return MakeEmptyTableFromSchemaB(node.output_types, node.output_bindings,
                                                         state.device_id);
                    }
                    const TcrExecNode &probe_root = *node.children[cand.probe_side];
                    TcrDeviceTable empty_probe = MakeEmptyTableFromSchemaB(
                        probe_root.output_types, probe_root.output_bindings, state.device_id);
                    return finish_join(empty_probe);
                }

                shared_ptr<ColumnDataCollection> probe_coll =
                    make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client,
                                                          cand.scan_node->output_types);
                std::string read_err;
                if (cand.tz->ReadRowsByRowIds(cand.scan_col_indices, cand.scan_node->output_types,
                                              unique_rids, *probe_coll, read_err) &&
                    static_cast<uint64_t>(probe_coll->Count()) ==
                        static_cast<uint64_t>(unique_rids.size())) {
                    SetStorageBackend("tzdb");
                    SetStorageIoTransport(IoTransportKindToName(cand.tz->transport_kind()));

                    // Zero-GPU-roundtrip host-direct fast path for tiny RowID SEMI/RIGHT_SEMI
                    // point-lookup joins: keep wide tiny results (<= 4096 rows) on host so
                    // downstream projections / tiny sorts / root output avoid hundreds of
                    // synchronous per-column H2D + D2H CUDA transfers.
                    const bool is_probe_semi =
                        (node.join_type == JoinType::SEMI && cand.probe_side == 0u) ||
                        (node.join_type == JoinType::RIGHT_SEMI && cand.probe_side == 1u);
                    if (is_probe_semi && unique_rids.size() <= 4096ULL &&
                        node.join_conditions.size() == 1u && !node.join_predicate &&
                        (state.forced_variant.empty() ||
                         state.forced_variant == "join.j4_semi_bloom")) {
                        CheckNonBinaryCollationOrThrow(*cond.left);
                        CheckNonBinaryCollationOrThrow(*cond.right);
                        shared_ptr<ColumnDataCollection> cur_coll = probe_coll;
                        bool host_ok = true;
                        if (cand.proj_node != nullptr) {
                            shared_ptr<ColumnDataCollection> proj_coll =
                                make_shared_ptr<ColumnDataCollection>(
                                    state.exec_ctx.client, cand.proj_node->output_types);
                            if (TryExecuteHostProjectionOnCollection(
                                    state, *cand.proj_node, *cur_coll,
                                    cand.scan_node->output_bindings, *proj_coll)) {
                                cur_coll = proj_coll;
                            } else {
                                host_ok = false;
                            }
                        }
                        if (host_ok) {
                            const vector<idx_t> &pmap = (cand.probe_side == 0u)
                                                            ? node.left_projection_map
                                                            : node.right_projection_map;
                            shared_ptr<ColumnDataCollection> out_coll =
                                TryProjectHostCollectionByMap(state.exec_ctx.client, cur_coll,
                                                              pmap, node.output_types);
                            if (out_coll &&
                                out_coll->ColumnCount() == node.output_bindings.size()) {
                                state.RecordVariant("join.j4_semi_bloom", "hash_join_semi_bloom");
                                state.RecordKernelLaunch(1ULL);
                                return MakeHostBackedTcrTable(state, out_coll,
                                                              node.output_bindings);
                            }
                        }
                    }

                    TcrDeviceTable probe_table = UploadCollectionToTcrTable(
                        *probe_coll, cand.scan_node->output_bindings, state.device_id);
                    if (cand.proj_node != nullptr) {
                        TcrDeviceTable proj_table;
                        proj_table.row_count = probe_table.row_count;
                        proj_table.device_id = state.device_id;
                        proj_table.bindings = cand.proj_node->output_bindings;
                        proj_table.columns.reserve(cand.proj_node->expressions.size());
                        for (size_t i = 0; i < cand.proj_node->expressions.size(); ++i) {
                            proj_table.columns.push_back(EvaluateExprOnGpu(
                                state, probe_table, *cand.proj_node->expressions[i],
                                ExprLoweringSite::PROJECTION));
                        }
                        probe_table = std::move(proj_table);
                    }
                    return finish_join(probe_table);
                }
            }
        }

        // Fallthrough when build_table exceeds threshold or point-lookup was inapplicable:
        // reuse the already-evaluated build_table so zero work is wasted.
        TcrDeviceTable probe_table = ExecuteTcrExecNode(state, *node.children[cand.probe_side]);
        EnsureHostTableUploadedToGpu(state, probe_table);
        EnsureCompactedOnGpu(probe_table, state.device_id);
        return finish_join(probe_table);
    }

    TcrDeviceTable lhs = ExecuteTcrExecNode(state, *node.children[0]);
    TcrDeviceTable rhs = ExecuteTcrExecNode(state, *node.children[1]);
    EnsureHostTableUploadedToGpu(state, lhs);
    EnsureHostTableUploadedToGpu(state, rhs);

    // Lazy-bitmask-aware late payload materialization for large SEMI / ANTI / INNER probes:
    // compact ONLY the join-key columns referenced by `join_conditions`, probe the hash table,
    // and gather wide unreferenced payload columns ONLY for the surviving matched rows.
    const bool join_type_late_probe_ok =
        !node.join_predicate && !node.join_conditions.empty() &&
        (node.join_type == JoinType::SEMI || node.join_type == JoinType::ANTI ||
         node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI ||
         node.join_type == JoinType::INNER);
    if (join_type_late_probe_ok) {
        int late_side = -1;
        if ((node.join_type == JoinType::SEMI || node.join_type == JoinType::ANTI) &&
            lhs.has_filter_bitmask && lhs.row_count >= 100000ULL && lhs.columns.size() >= 2u) {
            late_side = 0;
        } else if ((node.join_type == JoinType::RIGHT_SEMI ||
                    node.join_type == JoinType::RIGHT_ANTI) &&
                   rhs.has_filter_bitmask && rhs.row_count >= 100000ULL &&
                   rhs.columns.size() >= 2u) {
            late_side = 1;
        } else if (node.join_type == JoinType::INNER) {
            if (lhs.has_filter_bitmask && !rhs.has_filter_bitmask && lhs.row_count >= 100000ULL &&
                lhs.row_count >= rhs.row_count && lhs.columns.size() >= 2u) {
                late_side = 0;
            } else if (rhs.has_filter_bitmask && !lhs.has_filter_bitmask &&
                       rhs.row_count >= 100000ULL && rhs.row_count > lhs.row_count &&
                       rhs.columns.size() >= 2u) {
                late_side = 1;
            }
        }

        if (late_side >= 0) {
            TcrDeviceTable &probe_orig = (late_side == 0) ? lhs : rhs;
            TcrDeviceTable &build_tbl = (late_side == 0) ? rhs : lhs;
            std::unordered_set<uint64_t> key_binds;
            bool binds_ok = true;
            for (size_t k = 0u; k < node.join_conditions.size() && binds_ok; ++k) {
                const Expression *pexpr = (late_side == 0) ? node.join_conditions[k].left.get()
                                                           : node.join_conditions[k].right.get();
                if (!pexpr || !CollectJoinColRefBindings(*pexpr, key_binds)) {
                    binds_ok = false;
                }
            }
            std::vector<size_t> key_col_idxs;
            if (binds_ok && !key_binds.empty()) {
                for (size_t c = 0u; c < probe_orig.bindings.size(); ++c) {
                    if (key_binds.find(PackBindingKeyB(probe_orig.bindings[c])) !=
                        key_binds.end()) {
                        key_col_idxs.push_back(c);
                    }
                }
            }
            if (binds_ok && !key_col_idxs.empty() &&
                key_col_idxs.size() < probe_orig.columns.size()) {
                EnsureCompactedOnGpu(build_tbl, state.device_id);
                const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
                TcrDeviceBuffer d_surv_ids(probe_orig.row_count * sizeof(uint32_t),
                                           state.device_id);
                uint64_t surviving = 0ULL;
                CheckTcrStatus(papi.select_nonzero(nullptr, probe_orig.filter_bitmask.As<uint64_t>(),
                                                   probe_orig.row_count, d_surv_ids.As<uint32_t>(),
                                                   &surviving, state.device_id),
                               "ExecuteJoinNode:late_probe_select_nonzero");
                state.RecordKernelLaunch(1ULL);
                if (surviving == probe_orig.row_count) {
                    probe_orig.has_filter_bitmask = false;
                    probe_orig.filter_bitmask.Reset();
                    return ExecuteJoinOnTables(state, node, lhs, rhs);
                }

                TcrDeviceTable thin_probe;
                thin_probe.row_count = surviving;
                thin_probe.device_id = state.device_id;
                thin_probe.bindings.reserve(key_col_idxs.size());
                thin_probe.columns.reserve(key_col_idxs.size());
                for (size_t i = 0u; i < key_col_idxs.size(); ++i) {
                    const size_t c = key_col_idxs[i];
                    thin_probe.bindings.push_back(probe_orig.bindings[c]);
                    if (surviving == 0ULL) {
                        thin_probe.columns.push_back(AllocateDeviceColumn(
                            probe_orig.columns[c].logical_type, probe_orig.columns[c].dtype, 0ULL,
                            0ULL, true, state.device_id));
                    } else {
                        thin_probe.columns.push_back(GatherTcrColumn(
                            probe_orig.columns[c], d_surv_ids.As<int32_t>(), surviving, false,
                            state.device_id));
                    }
                }

                LateProbePayloadOverride ov;
                if (late_side == 0) {
                    ov.orig_lhs = &lhs;
                    ov.d_lhs_orig_ids = &d_surv_ids;
                    ov.lhs_compacted_rows = surviving;
                    return ExecuteJoinOnTables(state, node, thin_probe, rhs, &ov);
                }
                ov.orig_rhs = &rhs;
                ov.d_rhs_orig_ids = &d_surv_ids;
                ov.rhs_compacted_rows = surviving;
                return ExecuteJoinOnTables(state, node, lhs, thin_probe, &ov);
            }
        }
    }

    EnsureCompactedOnGpu(lhs, state.device_id);
    EnsureCompactedOnGpu(rhs, state.device_id);
    return ExecuteJoinOnTables(state, node, lhs, rhs);
}

TcrDeviceTable ExecuteDelimJoinNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    const size_t producer_idx = node.delim_flipped ? 1u : 0u;
    const size_t consumer_idx = node.delim_flipped ? 0u : 1u;

    // 1. Evaluate the delim-producing child.
    TcrDeviceTable producer_table = ExecuteTcrExecNode(state, *node.children[producer_idx]);
    EnsureHostTableUploadedToGpu(state, producer_table);
    EnsureCompactedOnGpu(producer_table, state.device_id);

    // 2. Evaluate duplicate_eliminated_columns on the producer and deduplicate on GPU.
    TcrDeviceTable raw_delim;
    raw_delim.row_count = producer_table.row_count;
    raw_delim.device_id = state.device_id;
    std::vector<idx_t> all_delim_cols;
    raw_delim.columns.reserve(node.duplicate_eliminated_columns.size());
    raw_delim.bindings.reserve(node.duplicate_eliminated_columns.size());
    all_delim_cols.reserve(node.duplicate_eliminated_columns.size());
    for (size_t i = 0; i < node.duplicate_eliminated_columns.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*node.duplicate_eliminated_columns[i]);
        raw_delim.columns.push_back(EvaluateExprOnGpu(
            state, producer_table, *node.duplicate_eliminated_columns[i],
            ExprLoweringSite::GROUP_BY_KEY));
        raw_delim.bindings.push_back(ColumnBinding(0, i));
        all_delim_cols.push_back(static_cast<idx_t>(i));
    }

    TcrDeviceTable dedup_delim = DeduplicateTableOnGpu(state, raw_delim, all_delim_cols);

    // 3. Push deduplicated delim table onto the execution stack and evaluate consumer child.
    TcrDeviceTable consumer_table;
    {
        ScopedDelimStackGuard guard(state.delim_stack, &dedup_delim);
        consumer_table = ExecuteTcrExecNode(state, *node.children[consumer_idx]);
    }
    EnsureHostTableUploadedToGpu(state, consumer_table);
    EnsureCompactedOnGpu(consumer_table, state.device_id);

    // 4. Execute outer join between LHS (child 0) and RHS (child 1).
    if (node.delim_flipped) {
        return ExecuteJoinOnTables(state, node, consumer_table, producer_table);
    }
    return ExecuteJoinOnTables(state, node, producer_table, consumer_table);
}

TcrDeviceTable ExecuteDelimGetNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    if (state.delim_stack.empty() || state.delim_stack.back() == nullptr) {
        throw InternalException("DELIM_GET executed without active DELIM_JOIN context");
    }
    const TcrDeviceTable &active_delim = *state.delim_stack.back();
    TcrDeviceTable out = ShareTcrTable(active_delim);
    if (out.columns.size() != node.output_bindings.size()) {
        throw InternalException("DELIM_GET column count mismatch with active delim table");
    }
    for (size_t c = 0; c < out.columns.size() && c < node.output_types.size(); ++c) {
        if (out.columns[c].logical_type != node.output_types[c]) {
            out.columns[c] = CastColumnOnGpu(state, out.columns[c], node.output_types[c]);
        }
    }
    out.bindings = node.output_bindings;
    return out;
}

TcrDeviceTable ExecuteMaterializedCteNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable body = ExecuteTcrExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, body);

    bool had_prev = false;
    TcrDeviceTable prev_entry;
    std::unordered_map<idx_t, TcrDeviceTable>::iterator it = state.cte_tables.find(node.cte_index);
    if (it != state.cte_tables.end()) {
        had_prev = true;
        prev_entry = std::move(it->second);
    }
    state.cte_tables[node.cte_index] = std::move(body);

    try {
        TcrDeviceTable res = ExecuteTcrExecNode(state, *node.children[1]);
        if (had_prev) {
            state.cte_tables[node.cte_index] = std::move(prev_entry);
        } else {
            state.cte_tables.erase(node.cte_index);
        }
        return res;
    } catch (...) {
        if (had_prev) {
            state.cte_tables[node.cte_index] = std::move(prev_entry);
        } else {
            state.cte_tables.erase(node.cte_index);
        }
        throw;
    }
}

TcrDeviceTable ExecuteCteRefNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    std::unordered_map<idx_t, TcrDeviceTable>::const_iterator it =
        state.cte_tables.find(node.cte_index);
    if (it == state.cte_tables.end()) {
        throw InternalException("CTE_REF references unmaterialized CTE index");
    }
    TcrDeviceTable out = ShareTcrTable(it->second);
    out.bindings = node.output_bindings;
    return out;
}

// ============================================================================
// Window Functions (TcrWindow)
// ============================================================================

TcrDeviceTable ExecuteWindowNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, input);
    EnsureCompactedOnGpu(input, state.device_id);

    TcrDeviceTable out;
    out.row_count = input.row_count;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(input.columns.size() + node.expressions.size());
    for (size_t c = 0; c < input.columns.size(); ++c) {
        out.columns.push_back(ShareTcrColumn(input.columns[c]));
    }

    for (size_t w = 0; w < node.expressions.size(); ++w) {
        if (node.expressions[w]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) {
            throw InternalException("Non-window expression inside WINDOW node");
        }
        const BoundWindowExpression &wexpr =
            node.expressions[w]->Cast<BoundWindowExpression>();
        CheckNonBinaryCollationOrThrow(wexpr);

        std::string fail_reason;
        const TqexTcrWindowFrameKind frame_kind = ClassifyWindowFrame(wexpr, fail_reason);
        if (frame_kind == TQEX_WIN_FRAME_UNSUPPORTED) {
            throw NotImplementedException("Unsupported GPU window frame: " + fail_reason);
        }
        const bool is_first_value = (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE);
        const bool is_last_value = (wexpr.type == ExpressionType::WINDOW_LAST_VALUE);
        TqexTcrWindowFunc func_kind = TQEX_WIN_ROW_NUMBER;
        if (!is_first_value && !is_last_value &&
            !TryMapWindowFunctionKind(wexpr, func_kind, fail_reason)) {
            throw NotImplementedException("Unsupported GPU window function: " + fail_reason);
        }
        if (wexpr.partitions.size() > TQEX_TCR_RA_MAX_KEYS ||
            wexpr.orders.size() > TQEX_TCR_RA_MAX_KEYS) {
            throw NotImplementedException("GPU window exceeds 16 partition/order keys");
        }

        if (input.row_count == 0ULL) {
            TqexTcrDType out_dt = TQEX_TCR_I64;
            if (!TryMapLogicalTypeToBridgeDType(wexpr.return_type, out_dt)) {
                throw NotImplementedException("Unsupported window output type: " +
                                              wexpr.return_type.ToString());
            }
            out.columns.push_back(
                AllocateDeviceColumn(wexpr.return_type, out_dt, 0ULL, 0ULL, true, state.device_id));
            continue;
        }

        // Native GPU FIRST_VALUE / LAST_VALUE across FULL_PARTITION, ROWS UNBOUNDED..CURRENT,
        // and RANGE UNBOUNDED..CURRENT (supports all scalar types + VARCHAR + RESPECT NULLS).
        if (is_first_value || is_last_value) {
            if (wexpr.children.empty()) {
                throw InternalException("FIRST_VALUE/LAST_VALUE missing required input child");
            }
            TcrDeviceColumn vcol =
                EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
            TcrDeviceColumn dst;
            if (is_last_value && frame_kind == TQEX_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT) {
                // In ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW, LAST_VALUE is the current row.
                dst = ShareTcrColumn(vcol);
                state.RecordVariant("window.tcr_native_gpu", "tcr_window");
            } else {
                TcrDeviceTable work;
                work.row_count = input.row_count;
                work.device_id = state.device_id;

                TqexTcrWindowSpec base_spec;
                std::memset(&base_spec, 0, sizeof(base_spec));
                base_spec.frame_kind = static_cast<int32_t>(frame_kind);
                base_spec.num_partition_keys = static_cast<uint32_t>(wexpr.partitions.size());
                base_spec.num_order_keys = static_cast<uint32_t>(wexpr.orders.size());
                for (size_t p = 0; p < wexpr.partitions.size(); ++p) {
                    base_spec.partition_col_idxs[p] = static_cast<uint32_t>(work.columns.size());
                    work.columns.push_back(EvaluateExprOnGpu(state, input, *wexpr.partitions[p],
                                                             ExprLoweringSite::PROJECTION));
                }
                for (size_t o = 0; o < wexpr.orders.size(); ++o) {
                    base_spec.order_col_idxs[o] = static_cast<uint32_t>(work.columns.size());
                    uint32_t fl = (wexpr.orders[o].type == OrderType::DESCENDING)
                                      ? TQEX_TCR_ORDER_DESC
                                      : TQEX_TCR_ORDER_ASC;
                    if (wexpr.orders[o].null_order == OrderByNullType::NULLS_LAST ||
                        wexpr.orders[o].null_order == OrderByNullType::ORDER_DEFAULT) {
                        fl |= TQEX_TCR_ORDER_NULLS_LAST;
                    } else {
                        fl |= TQEX_TCR_ORDER_NULLS_FIRST;
                    }
                    base_spec.order_flags[o] = fl;
                    work.columns.push_back(EvaluateExprOnGpu(
                        state, input, *wexpr.orders[o].expression, ExprLoweringSite::PROJECTION));
                }
                if (work.columns.empty()) {
                    work.columns.push_back(MakeConstantColumnOnGpu(
                        Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
                }
                EnsureTableFlatOnGpu(work, state.device_id);

                // Step 1: ROW_NUMBER() within each partition -> strictly increasing 1..part_len.
                TqexTcrWindowSpec rn_spec = base_spec;
                rn_spec.func_kind = static_cast<int32_t>(TQEX_WIN_ROW_NUMBER);
                TcrDeviceColumn rn_col = AllocateDeviceColumn(
                    LogicalType::UBIGINT, TQEX_TCR_U64, input.row_count, 0ULL, false,
                    state.device_id);
                {
                    std::vector<TqexTcrColumnView> work_views;
                    const TqexTcrTableDesc work_desc = work.BuildTableDesc(work_views);
                    TqexTcrColumnView rn_view = rn_col.MakeMutableView();
                    DispatchTcrWindow(work_desc, rn_spec, rn_view, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                    rn_col.row_count = rn_view.row_count;
                    rn_col.has_nulls = false;
                }

                // Step 2: Pack (rn << 32) | orig_row_id into U64 so MIN picks p_start and MAX
                // picks the exact last row of the frame (p_end - 1 or peer_end - 1).
                TcrDeviceColumn orig_rid_col;
                orig_rid_col.logical_type = LogicalType::INTEGER;
                orig_rid_col.dtype = TQEX_TCR_I32;
                orig_rid_col.row_count = input.row_count;
                orig_rid_col.has_nulls = false;
                orig_rid_col.device_id = state.device_id;
                orig_rid_col.data = MakeArangeI32OnGpu(0LL, input.row_count, state.device_id);
                state.RecordKernelLaunch(1ULL);

                const int64_t kShift32Mul = static_cast<int64_t>(1ULL << 32u);
                TqexExprProgramDesc pack_prog;
                std::memset(&pack_prog, 0, sizeof(pack_prog));
                pack_prog.num_instructions = 6u;
                pack_prog.output_reg = 5u;
                pack_prog.output_dtype = TQEX_TCR_U64;
                pack_prog.num_inputs = 2u;
                pack_prog.max_live_regs = 6u;
                SetJoinInstr(pack_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_U64);
                SetJoinInstr(pack_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, TQEX_TCR_I32);
                SetJoinInstr(pack_prog.instructions[2], TQEX_EOP_CAST, 2, 1, 0, 0, TQEX_TCR_U64);
                SetJoinInstr(pack_prog.instructions[3], TQEX_EOP_CONSTANT, 3, 0, 0, 0, TQEX_TCR_U64,
                             kShift32Mul);
                SetJoinInstr(pack_prog.instructions[4], TQEX_EOP_MULTIPLY, 4, 0, 3, 0,
                             TQEX_TCR_U64);
                SetJoinInstr(pack_prog.instructions[5], TQEX_EOP_ADD, 5, 4, 2, 0, TQEX_TCR_U64);
                std::vector<const TcrDeviceColumn *> pack_ins;
                pack_ins.push_back(&rn_col);
                pack_ins.push_back(&orig_rid_col);
                TcrDeviceColumn packed_col =
                    RunCompiledProgramOnGpu(state, pack_prog, pack_ins, LogicalType::UBIGINT);

                // Step 3: Window MIN (FIRST_VALUE) or MAX (LAST_VALUE) over packed U64.
                TqexTcrWindowSpec mm_spec = base_spec;
                mm_spec.func_kind =
                    static_cast<int32_t>(is_first_value ? TQEX_WIN_MIN : TQEX_WIN_MAX);
                mm_spec.value_col_idx = static_cast<uint32_t>(work.columns.size());
                work.columns.push_back(std::move(packed_col));
                TcrDeviceColumn win_packed = AllocateDeviceColumn(
                    LogicalType::UBIGINT, TQEX_TCR_U64, input.row_count, 0ULL, true,
                    state.device_id);
                {
                    std::vector<TqexTcrColumnView> work_views;
                    const TqexTcrTableDesc work_desc = work.BuildTableDesc(work_views);
                    TqexTcrColumnView wp_view = win_packed.MakeMutableView();
                    DispatchTcrWindow(work_desc, mm_spec, wp_view, state.device_id);
                    state.RecordVariant("window.tcr_native_gpu", "tcr_window");
                    state.RecordKernelLaunch(1ULL);
                    win_packed.row_count = wp_view.row_count;
                    win_packed.has_nulls = (wp_view.has_nulls != 0u);
                }

                // Step 4: Unpack lower 32 bits -> exact target row IDs and gather `vcol`.
                TqexExprProgramDesc unpack_prog;
                std::memset(&unpack_prog, 0, sizeof(unpack_prog));
                unpack_prog.num_instructions = 4u;
                unpack_prog.output_reg = 3u;
                unpack_prog.output_dtype = TQEX_TCR_I32;
                unpack_prog.num_inputs = 1u;
                unpack_prog.max_live_regs = 4u;
                SetJoinInstr(unpack_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0,
                             TQEX_TCR_U64);
                SetJoinInstr(unpack_prog.instructions[1], TQEX_EOP_CONSTANT, 1, 0, 0, 0,
                             TQEX_TCR_U64, kShift32Mul);
                SetJoinInstr(unpack_prog.instructions[2], TQEX_EOP_MOD, 2, 0, 1, 0, TQEX_TCR_U64);
                SetJoinInstr(unpack_prog.instructions[3], TQEX_EOP_CAST, 3, 2, 0, 0, TQEX_TCR_I32);
                std::vector<const TcrDeviceColumn *> unpack_ins(1u, &win_packed);
                TcrDeviceColumn target_rids =
                    RunCompiledProgramOnGpu(state, unpack_prog, unpack_ins, LogicalType::INTEGER);

                dst = GatherTcrColumn(vcol, target_rids.data.As<int32_t>(), input.row_count, false,
                                      state.device_id);
                state.RecordKernelLaunch(1ULL);
            }

            TqexTcrDType expected_dt = dst.dtype;
            TryMapLogicalTypeToBridgeDType(wexpr.return_type, expected_dt);
            if (dst.dtype != expected_dt) {
                dst = CastColumnOnGpu(state, dst, wexpr.return_type);
            } else {
                dst.logical_type = wexpr.return_type;
            }
            out.columns.push_back(std::move(dst));
            continue;
        }

        TcrDeviceTable work;
        work.row_count = input.row_count;
        work.device_id = state.device_id;

        TqexTcrWindowSpec spec;
        std::memset(&spec, 0, sizeof(spec));
        spec.func_kind = static_cast<int32_t>(func_kind);
        spec.frame_kind = static_cast<int32_t>(frame_kind);
        spec.num_partition_keys = static_cast<uint32_t>(wexpr.partitions.size());
        spec.num_order_keys = static_cast<uint32_t>(wexpr.orders.size());

        for (size_t p = 0; p < wexpr.partitions.size(); ++p) {
            spec.partition_col_idxs[p] = static_cast<uint32_t>(work.columns.size());
            work.columns.push_back(EvaluateExprOnGpu(state, input, *wexpr.partitions[p],
                                                     ExprLoweringSite::PROJECTION));
        }
        for (size_t o = 0; o < wexpr.orders.size(); ++o) {
            spec.order_col_idxs[o] = static_cast<uint32_t>(work.columns.size());
            uint32_t fl = (wexpr.orders[o].type == OrderType::DESCENDING) ? TQEX_TCR_ORDER_DESC
                                                                          : TQEX_TCR_ORDER_ASC;
            if (wexpr.orders[o].null_order == OrderByNullType::NULLS_LAST ||
                wexpr.orders[o].null_order == OrderByNullType::ORDER_DEFAULT) {
                fl |= TQEX_TCR_ORDER_NULLS_LAST;
            } else {
                fl |= TQEX_TCR_ORDER_NULLS_FIRST;
            }
            spec.order_flags[o] = fl;
            work.columns.push_back(EvaluateExprOnGpu(state, input, *wexpr.orders[o].expression,
                                                     ExprLoweringSite::PROJECTION));
        }

        const bool needs_val =
            (func_kind != TQEX_WIN_ROW_NUMBER && func_kind != TQEX_WIN_RANK &&
             func_kind != TQEX_WIN_DENSE_RANK && func_kind != TQEX_WIN_COUNT_STAR);
        uint8_t decimal_post_scale = 0u;
        TqexTcrDType val_dtype = TQEX_TCR_I64;
        LogicalType val_ltype = LogicalType::BIGINT;
        TcrDeviceColumn indirect_lag_val_col;
        bool use_indirect_lag_lead = false;

        if (needs_val) {
            if (wexpr.children.empty()) {
                throw InternalException("Window function missing required input child");
            }
            TcrDeviceColumn vcol =
                EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
            val_ltype = wexpr.children[0]->return_type;
            if (val_ltype.id() == LogicalTypeId::DECIMAL) {
                const uint8_t dec_s = DecimalType::GetScale(val_ltype);
                if (func_kind == TQEX_WIN_AVG && dec_s > 0u) {
                    decimal_post_scale = dec_s;
                } else if (func_kind == TQEX_WIN_SUM_F64 && dec_s > 0u) {
                    vcol = CastColumnOnGpu(state, vcol, LogicalType::DOUBLE);
                    val_ltype = LogicalType::DOUBLE;
                }
            }
            val_dtype = vcol.dtype;
            if (func_kind == TQEX_WIN_LAG || func_kind == TQEX_WIN_LEAD) {
                spec.lag_lead_offset = 1LL;
                if (wexpr.offset_expr) {
                    if (wexpr.offset_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                        wexpr.offset_expr->Cast<BoundConstantExpression>().value.IsNull()) {
                        state.RecordVariant("window.tcr_native_gpu", "tcr_window");
                        out.columns.push_back(MakeAllNullColumnOnGpu(
                            wexpr.return_type, input.row_count, state.device_id));
                        continue;
                    }
                    int64_t off_v = 1LL;
                    if (!TryExtractConstantInt64(*wexpr.offset_expr, off_v)) {
                        throw NotImplementedException("Non-constant LAG/LEAD offset unsupported");
                    }
                    spec.lag_lead_offset = off_v;
                }
                const bool def_is_const_null =
                    !wexpr.default_expr ||
                    (wexpr.default_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                     wexpr.default_expr->Cast<BoundConstantExpression>().value.IsNull());
                int64_t def_bits = 0LL;
                const bool direct_fixed_ok =
                    (val_dtype != TQEX_TCR_VARCHAR) &&
                    (def_is_const_null ||
                     (val_dtype != TQEX_TCR_I128 &&
                      TryExtractWindowDefaultBits(*wexpr.default_expr, val_ltype, val_dtype,
                                                  def_bits)));
                if (direct_fixed_ok) {
                    if (!def_is_const_null) {
                        spec.has_default_value = 1u;
                        spec.default_i64_or_bits = def_bits;
                    }
                    spec.value_col_idx = static_cast<uint32_t>(work.columns.size());
                    work.columns.push_back(std::move(vcol));
                } else {
                    // Indirect row-ID LAG/LEAD supporting VARCHAR, I128/DECIMAL38, and
                    // general default expressions while preserving NULL source values.
                    use_indirect_lag_lead = true;
                    indirect_lag_val_col = std::move(vcol);
                    TcrDeviceColumn orig_rid_col;
                    orig_rid_col.logical_type = LogicalType::INTEGER;
                    orig_rid_col.dtype = TQEX_TCR_I32;
                    orig_rid_col.row_count = input.row_count;
                    orig_rid_col.has_nulls = false;
                    orig_rid_col.device_id = state.device_id;
                    orig_rid_col.data = MakeArangeI32OnGpu(0LL, input.row_count, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                    spec.has_default_value = 1u;
                    spec.default_i64_or_bits = -1LL;
                    spec.value_col_idx = static_cast<uint32_t>(work.columns.size());
                    work.columns.push_back(std::move(orig_rid_col));
                }
            } else {
                spec.value_col_idx = static_cast<uint32_t>(work.columns.size());
                work.columns.push_back(std::move(vcol));
            }
        }

        if (work.columns.empty()) {
            work.columns.push_back(MakeConstantColumnOnGpu(
                Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
        }

        if (use_indirect_lag_lead) {
            EnsureTableFlatOnGpu(work, state.device_id);
            TcrDeviceColumn src_rids = AllocateDeviceColumn(
                LogicalType::INTEGER, TQEX_TCR_I32, input.row_count, 0ULL, true, state.device_id);
            std::vector<TqexTcrColumnView> work_views;
            const TqexTcrTableDesc work_desc = work.BuildTableDesc(work_views);
            TqexTcrColumnView rids_view = src_rids.MakeMutableView();
            DispatchTcrWindow(work_desc, spec, rids_view, state.device_id);
            state.RecordVariant("window.tcr_native_gpu", "tcr_window");
            state.RecordKernelLaunch(1ULL);
            src_rids.row_count = rids_view.row_count;
            src_rids.has_nulls = (rids_view.has_nulls != 0u);

            TcrDeviceColumn gathered = GatherTcrColumn(
                indirect_lag_val_col, src_rids.data.As<int32_t>(), input.row_count, true,
                state.device_id);
            state.RecordKernelLaunch(1ULL);

            TcrDeviceColumn dst;
            const bool def_is_const_null =
                !wexpr.default_expr ||
                (wexpr.default_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                 wexpr.default_expr->Cast<BoundConstantExpression>().value.IsNull());
            if (def_is_const_null) {
                dst = std::move(gathered);
            } else {
                TcrDeviceColumn def_col = EvaluateExprOnGpu(
                    state, input, *wexpr.default_expr, ExprLoweringSite::PROJECTION);
                if (def_col.logical_type != gathered.logical_type) {
                    def_col = CastColumnOnGpu(state, def_col, gathered.logical_type);
                }
                if (def_col.IsStoreRef()) {
                    EnsureFlatOnGpu(def_col, state.device_id);
                }
                if (gathered.IsStoreRef()) {
                    EnsureFlatOnGpu(gathered, state.device_id);
                }

                TqexExprProgramDesc inb_prog;
                std::memset(&inb_prog, 0, sizeof(inb_prog));
                inb_prog.num_instructions = 3u;
                inb_prog.output_reg = 2u;
                inb_prog.output_dtype = TQEX_TCR_BOOL;
                inb_prog.num_inputs = 1u;
                inb_prog.max_live_regs = 3u;
                SetJoinInstr(inb_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_I32);
                SetJoinInstr(inb_prog.instructions[1], TQEX_EOP_CONSTANT, 1, 0, 0, 0, TQEX_TCR_I32,
                             0LL);
                SetJoinInstr(inb_prog.instructions[2], TQEX_EOP_GREATER_THAN_OR_EQUAL, 2, 0, 1, 0,
                             TQEX_TCR_BOOL);
                std::vector<const TcrDeviceColumn *> inb_ins(1u, &src_rids);
                TcrDeviceColumn in_bounds =
                    RunCompiledProgramOnGpu(state, inb_prog, inb_ins, LogicalType::BOOLEAN);

                TqexExprProgramDesc mux_prog;
                std::memset(&mux_prog, 0, sizeof(mux_prog));
                mux_prog.num_instructions = 4u;
                mux_prog.output_reg = 3u;
                mux_prog.output_dtype = static_cast<uint8_t>(gathered.dtype);
                mux_prog.num_inputs = 3u;
                mux_prog.max_live_regs = 4u;
                if (gathered.dtype == TQEX_TCR_I128) {
                    mux_prog.flags |= TQEX_EXPR_PROG_FLAG_USES_INT128;
                }
                if (gathered.dtype == TQEX_TCR_VARCHAR) {
                    mux_prog.flags |= TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
                }
                SetJoinInstr(mux_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_BOOL);
                SetJoinInstr(mux_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0,
                             static_cast<uint8_t>(gathered.dtype));
                SetJoinInstr(mux_prog.instructions[2], TQEX_EOP_COLUMN, 2, 2, 0, 0,
                             static_cast<uint8_t>(def_col.dtype));
                SetJoinInstr(mux_prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 0, 1, 2,
                             static_cast<uint8_t>(gathered.dtype));
                std::vector<const TcrDeviceColumn *> mux_ins;
                mux_ins.push_back(&in_bounds);
                mux_ins.push_back(&gathered);
                mux_ins.push_back(&def_col);
                dst = RunCompiledProgramOnGpu(state, mux_prog, mux_ins, gathered.logical_type);
            }

            TqexTcrDType expected_dt = dst.dtype;
            TryMapLogicalTypeToBridgeDType(wexpr.return_type, expected_dt);
            if (dst.dtype != expected_dt) {
                dst = CastColumnOnGpu(state, dst, wexpr.return_type);
            } else {
                dst.logical_type = wexpr.return_type;
            }
            out.columns.push_back(std::move(dst));
            continue;
        }

        TqexTcrDType kernel_out_dtype = TQEX_TCR_I64;
        switch (func_kind) {
        case TQEX_WIN_ROW_NUMBER:
        case TQEX_WIN_RANK:
        case TQEX_WIN_DENSE_RANK:
        case TQEX_WIN_COUNT:
        case TQEX_WIN_COUNT_STAR:
            kernel_out_dtype = TQEX_TCR_I64;
            break;
        case TQEX_WIN_SUM_I128:
            kernel_out_dtype = TQEX_TCR_I128;
            break;
        case TQEX_WIN_SUM_F64:
        case TQEX_WIN_AVG:
            kernel_out_dtype = TQEX_TCR_F64;
            break;
        case TQEX_WIN_LAG:
        case TQEX_WIN_LEAD:
        case TQEX_WIN_MIN:
        case TQEX_WIN_MAX:
            kernel_out_dtype = val_dtype;
            break;
        default:
            throw NotImplementedException("Unsupported window function kind");
        }

        EnsureTableFlatOnGpu(work, state.device_id);
        TcrDeviceColumn dst = AllocateDeviceColumn(wexpr.return_type, kernel_out_dtype,
                                                   input.row_count, 0ULL, true, state.device_id);
        std::vector<TqexTcrColumnView> work_views;
        const TqexTcrTableDesc work_desc = work.BuildTableDesc(work_views);
        TqexTcrColumnView dst_view = dst.MakeMutableView();

        DispatchTcrWindow(work_desc, spec, dst_view, state.device_id);
        state.RecordVariant("window.tcr_native_gpu", "tcr_window");
        state.RecordKernelLaunch(1ULL);

        dst.row_count = dst_view.row_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        if (decimal_post_scale > 0u) {
            dst = ScaleDecimalF64OnGpu(state, dst, decimal_post_scale);
        }
        TqexTcrDType expected_dt = dst.dtype;
        TryMapLogicalTypeToBridgeDType(wexpr.return_type, expected_dt);
        if (dst.dtype != expected_dt) {
            dst = CastColumnOnGpu(state, dst, wexpr.return_type);
        } else {
            dst.logical_type = wexpr.return_type;
        }
        out.columns.push_back(std::move(dst));
    }

    return out;
}

// ============================================================================
// Set Operations (UNION / INTERSECT / EXCEPT [ALL])
// ============================================================================

TcrDeviceTable ExecuteSetOpNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable lhs = ExecuteTcrExecNode(state, *node.children[0]);
    TcrDeviceTable rhs = ExecuteTcrExecNode(state, *node.children[1]);
    EnsureHostTableUploadedToGpu(state, lhs);
    EnsureHostTableUploadedToGpu(state, rhs);
    EnsureCompactedOnGpu(lhs, state.device_id);
    EnsureCompactedOnGpu(rhs, state.device_id);

    const size_t ncols = node.output_types.size();
    if (ncols == 0 || ncols > TQEX_TCR_RA_MAX_KEYS || lhs.columns.size() != ncols ||
        rhs.columns.size() != ncols) {
        throw NotImplementedException("GPU SetOp column count unsupported (must be 1..16)");
    }

    for (size_t c = 0; c < ncols; ++c) {
        CheckNonBinaryCollationInTypeOrThrow(node.output_types[c]);
        if (lhs.columns[c].logical_type != node.output_types[c]) {
            lhs.columns[c] = CastColumnOnGpu(state, lhs.columns[c], node.output_types[c]);
        }
        if (rhs.columns[c].logical_type != node.output_types[c]) {
            rhs.columns[c] = CastColumnOnGpu(state, rhs.columns[c], node.output_types[c]);
        }
    }

    TqexTcrSetOpKind kind = TQEX_SETOP_UNION;
    if (!TryMapSetOpKind(node.original_type, node.setop_all, kind)) {
        throw NotImplementedException("Unsupported SQL set operation kind");
    }

    TqexTcrSetOpSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.setop_kind = static_cast<int32_t>(kind);
    spec.num_cols = static_cast<uint32_t>(ncols);

    const uint64_t cap = lhs.row_count + rhs.row_count;
    TcrDeviceBuffer d_out_side(cap, state.device_id);
    TcrDeviceBuffer d_out_ids(cap * sizeof(uint32_t), state.device_id);

    TqexTcrSetOpResult res;
    std::memset(&res, 0, sizeof(res));
    res.capacity_rows = cap;
    res.d_out_side = d_out_side.As<uint8_t>();
    res.d_out_row_ids = d_out_ids.As<uint32_t>();

    EnsureTableFlatOnGpu(lhs, state.device_id);
    EnsureTableFlatOnGpu(rhs, state.device_id);

    std::vector<TqexTcrColumnView> lhs_views;
    std::vector<TqexTcrColumnView> rhs_views;
    const TqexTcrTableDesc lhs_desc = lhs.BuildTableDesc(lhs_views);
    const TqexTcrTableDesc rhs_desc = rhs.BuildTableDesc(rhs_views);

    DispatchTcrSetOp(lhs_desc, rhs_desc, spec, res, state.device_id);
    state.RecordVariant("setop.tcr_native_gpu", "tcr_setop");
    state.RecordKernelLaunch(1ULL);

    const uint64_t out_n = res.out_row_count;
    if (out_n == 0ULL) {
        return MakeEmptyTableFromSchemaB(node.output_types, node.output_bindings, state.device_id);
    }

    // Build GPU side predicate (side == 0) and masked LHS / RHS gather index vectors.
    TcrDeviceColumn side_col;
    side_col.logical_type = LogicalType::UTINYINT;
    side_col.dtype = TQEX_TCR_U8;
    side_col.row_count = out_n;
    side_col.device_id = state.device_id;
    side_col.data = std::move(d_out_side);

    TcrDeviceColumn rid_col;
    rid_col.logical_type = LogicalType::INTEGER;
    rid_col.dtype = TQEX_TCR_I32;
    rid_col.row_count = out_n;
    rid_col.device_id = state.device_id;
    rid_col.data = std::move(d_out_ids);

    // is_lhs = (side == 0)
    TqexExprProgramDesc is_lhs_prog;
    std::memset(&is_lhs_prog, 0, sizeof(is_lhs_prog));
    is_lhs_prog.num_instructions = 3;
    is_lhs_prog.output_reg = 2;
    is_lhs_prog.output_dtype = TQEX_TCR_BOOL;
    is_lhs_prog.num_inputs = 1;
    is_lhs_prog.max_live_regs = 3;
    SetJoinInstr(is_lhs_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_U8);
    SetJoinInstr(is_lhs_prog.instructions[1], TQEX_EOP_CONSTANT, 1, 0, 0, 0, TQEX_TCR_U8, 0LL);
    SetJoinInstr(is_lhs_prog.instructions[2], TQEX_EOP_EQUAL, 2, 0, 1, 0, TQEX_TCR_BOOL);
    std::vector<const TcrDeviceColumn *> side_in(1, &side_col);
    TcrDeviceColumn is_lhs_col =
        RunCompiledProgramOnGpu(state, is_lhs_prog, side_in, LogicalType::BOOLEAN);

    // lhs_idx = CASE WHEN is_lhs THEN rid ELSE -1 END
    TqexExprProgramDesc mask_lhs_prog;
    std::memset(&mask_lhs_prog, 0, sizeof(mask_lhs_prog));
    mask_lhs_prog.num_instructions = 4;
    mask_lhs_prog.output_reg = 3;
    mask_lhs_prog.output_dtype = TQEX_TCR_I32;
    mask_lhs_prog.num_inputs = 2;
    mask_lhs_prog.max_live_regs = 4;
    SetJoinInstr(mask_lhs_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_BOOL);
    SetJoinInstr(mask_lhs_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, TQEX_TCR_I32);
    SetJoinInstr(mask_lhs_prog.instructions[2], TQEX_EOP_CONSTANT, 2, 0, 0, 0, TQEX_TCR_I32, -1LL);
    SetJoinInstr(mask_lhs_prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 0, 1, 2, TQEX_TCR_I32);

    // rhs_idx = CASE WHEN is_lhs THEN -1 ELSE rid END
    TqexExprProgramDesc mask_rhs_prog = mask_lhs_prog;
    SetJoinInstr(mask_rhs_prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 0, 2, 1, TQEX_TCR_I32);

    std::vector<const TcrDeviceColumn *> idx_in;
    idx_in.push_back(&is_lhs_col);
    idx_in.push_back(&rid_col);
    TcrDeviceColumn lhs_idx_col =
        RunCompiledProgramOnGpu(state, mask_lhs_prog, idx_in, LogicalType::INTEGER);
    TcrDeviceColumn rhs_idx_col =
        RunCompiledProgramOnGpu(state, mask_rhs_prog, idx_in, LogicalType::INTEGER);

    TcrDeviceTable out;
    out.row_count = out_n;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(ncols);

    for (size_t c = 0; c < ncols; ++c) {
        TcrDeviceColumn lg = GatherTcrColumn(lhs.columns[c], lhs_idx_col.data.As<int32_t>(), out_n,
                                             true, state.device_id);
        TcrDeviceColumn rg = GatherTcrColumn(rhs.columns[c], rhs_idx_col.data.As<int32_t>(), out_n,
                                             true, state.device_id);

        TqexExprProgramDesc mux_prog;
        std::memset(&mux_prog, 0, sizeof(mux_prog));
        mux_prog.num_instructions = 4;
        mux_prog.output_reg = 3;
        mux_prog.output_dtype = static_cast<uint8_t>(lg.dtype);
        mux_prog.num_inputs = 3;
        mux_prog.max_live_regs = 4;
        if (lg.dtype == TQEX_TCR_I128) {
            mux_prog.flags |= TQEX_EXPR_PROG_FLAG_USES_INT128;
        }
        if (lg.dtype == TQEX_TCR_VARCHAR) {
            mux_prog.flags |= TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
        }
        SetJoinInstr(mux_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_BOOL);
        SetJoinInstr(mux_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0,
                     static_cast<uint8_t>(lg.dtype));
        SetJoinInstr(mux_prog.instructions[2], TQEX_EOP_COLUMN, 2, 2, 0, 0,
                     static_cast<uint8_t>(rg.dtype));
        SetJoinInstr(mux_prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 0, 1, 2,
                     static_cast<uint8_t>(lg.dtype));

        std::vector<const TcrDeviceColumn *> mux_in;
        mux_in.push_back(&is_lhs_col);
        mux_in.push_back(&lg);
        mux_in.push_back(&rg);
        out.columns.push_back(
            RunCompiledProgramOnGpu(state, mux_prog, mux_in, node.output_types[c]));
    }

    return out;
}

} // namespace tqex
} // namespace duckdb
