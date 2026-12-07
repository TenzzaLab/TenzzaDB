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

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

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
                               int32_t device_id, TcrDeviceTable &dst) {
    if (proj_map.empty()) {
        for (size_t c = 0; c < src.columns.size(); ++c) {
            dst.columns.push_back(CloneTcrColumn(src.columns[c], device_id));
        }
    } else {
        for (size_t i = 0; i < proj_map.size(); ++i) {
            dst.columns.push_back(CloneTcrColumn(src.columns[proj_map[i]], device_id));
        }
    }
}

// Core join executor shared by COMPARISON_JOIN, ANY_JOIN, CROSS_PRODUCT, and DELIM_JOIN.
TcrDeviceTable ExecuteJoinOnTables(TcrExecRuntimeState &state, const TcrExecNode &node,
                                   const TcrDeviceTable &lhs_table,
                                   const TcrDeviceTable &rhs_table) {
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
            AppendProjectedGatheredCols(rhs_table, node.right_projection_map,
                                        d_probe_ids.As<int32_t>(), out_n, false, state.device_id,
                                        out);
        } else {
            AppendProjectedGatheredCols(lhs_table, node.left_projection_map,
                                        d_probe_ids.As<int32_t>(), out_n, false, state.device_id,
                                        out);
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
    AppendProjectedGatheredCols(lhs_table, node.left_projection_map, d_lhs_ids, out_n,
                                lhs_nullable, state.device_id, out);
    AppendProjectedGatheredCols(rhs_table, node.right_projection_map, d_rhs_ids, out_n,
                                rhs_nullable, state.device_id, out);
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

} // namespace

// ============================================================================
// Join, Correlated DelimJoin / DelimGet, Materialized CTE / CTERef
// ============================================================================

TcrDeviceTable ExecuteJoinNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable lhs = ExecuteTcrExecNode(state, *node.children[0]);
    TcrDeviceTable rhs = ExecuteTcrExecNode(state, *node.children[1]);
    return ExecuteJoinOnTables(state, node, lhs, rhs);
}

TcrDeviceTable ExecuteDelimJoinNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    const size_t producer_idx = node.delim_flipped ? 1u : 0u;
    const size_t consumer_idx = node.delim_flipped ? 0u : 1u;

    // 1. Evaluate the delim-producing child.
    TcrDeviceTable producer_table = ExecuteTcrExecNode(state, *node.children[producer_idx]);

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
    TcrDeviceTable out = CloneTcrTable(active_delim, state.device_id);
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
    TcrDeviceTable out = CloneTcrTable(it->second, state.device_id);
    out.bindings = node.output_bindings;
    return out;
}

// ============================================================================
// Window Functions (TcrWindow)
// ============================================================================

TcrDeviceTable ExecuteWindowNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);

    TcrDeviceTable out;
    out.row_count = input.row_count;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(input.columns.size() + node.expressions.size());
    for (size_t c = 0; c < input.columns.size(); ++c) {
        out.columns.push_back(CloneTcrColumn(input.columns[c], state.device_id));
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
        TqexTcrWindowFunc func_kind = TQEX_WIN_ROW_NUMBER;
        if (!TryMapWindowFunctionKind(wexpr, func_kind, fail_reason)) {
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
            spec.value_col_idx = static_cast<uint32_t>(work.columns.size());
            work.columns.push_back(std::move(vcol));
        }

        if (func_kind == TQEX_WIN_LAG || func_kind == TQEX_WIN_LEAD) {
            spec.lag_lead_offset = 1LL;
            if (wexpr.offset_expr) {
                int64_t off_v = 1LL;
                if (!TryExtractConstantInt64(*wexpr.offset_expr, off_v)) {
                    throw NotImplementedException("Non-constant LAG/LEAD offset unsupported");
                }
                spec.lag_lead_offset = off_v;
            }
            if (wexpr.default_expr) {
                int64_t def_bits = 0LL;
                if (TryExtractWindowDefaultBits(*wexpr.default_expr, val_ltype, val_dtype,
                                                def_bits)) {
                    spec.has_default_value = 1u;
                    spec.default_i64_or_bits = def_bits;
                }
            }
        }

        if (work.columns.empty()) {
            work.columns.push_back(MakeConstantColumnOnGpu(
                Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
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
