// SPDX-License-Identifier: Apache-2.0
// Standalone strict -std=c++11 unit test for declarative KernelRegistry and KernelSelector.

#include "runtime/kernel_registry.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace duckdb::tqex;

namespace {

int g_failures = 0;

void Expect(bool cond, const char *msg, int line) {
    if (!cond) {
        std::cerr << "FAIL [line " << line << "]: " << msg << "\n";
        ++g_failures;
    }
}

#define CHECK(cond, msg) Expect((cond), (msg), __LINE__)

void SetForceEnv(const char *val) {
#if defined(_WIN32)
    _putenv_s("TQEX_FORCE_PHYSICAL_VARIANT", val ? val : "");
#else
    if (val == nullptr) {
        unsetenv("TQEX_FORCE_PHYSICAL_VARIANT");
    } else {
        setenv("TQEX_FORCE_PHYSICAL_VARIANT", val, 1);
    }
#endif
}

bool TiePred(const KernelCostFeatures &f) {
    return f.vram_budget_bytes == 777777ULL;
}

double TieCost(const KernelCostFeatures &) {
    return 0.01;
}

void TestBuiltinCatalogAndThreadSafety() {
    std::vector<std::thread> workers;
    for (int i = 0; i < 4; ++i) {
        workers.push_back(std::thread([]() {
            KernelRegistry::Instance().EnsureBuiltinRegistered();
        }));
    }
    for (size_t i = 0; i < workers.size(); ++i) {
        workers[i].join();
    }

    KernelRegistry &reg = KernelRegistry::Instance();
    CHECK(reg.RegisteredClassCount() == 10, "expected all 10 logical op classes registered");
    CHECK(reg.RegisteredClassCount() <= static_cast<size_t>(TQEX_LOGICAL_OP_CLASS_COUNT),
          "logical op classes must remain <= 10");
    CHECK(reg.VariantCount() >= 41, "expected >= 41 builtin physical variants");

    // Verify all 10 LogicalOpClass enums have >= 1 descriptor.
    for (uint8_t c = 0; c < static_cast<uint8_t>(TQEX_LOGICAL_OP_CLASS_COUNT); ++c) {
        const LogicalOpClass cls = static_cast<LogicalOpClass>(c);
        CHECK(!reg.ListByClass(cls).empty(), LogicalOpClassToName(cls));
    }

    // Verify all named specialized variants exist.
    const char *specialized[] = {
        "scan.compressed_fixed",
        "scan.sparse_rg",
        "agg.a0_tree_rle",
        "agg.a1_smem_direct",
        "agg.a4_global_hash",
        "agg.a5_radix_partitioned",
        "str.s1_compressed",
        "str.s2_tcr_flat",
        "expr.e1_lift",
        "expr.e3_bytecode_vm",
        "join.j1_broadcast",
        "join.j2_chained",
        "sort.radix_topn",
        "window.tcr_native",
        "setop.tcr_native",
        "limit.unordered_fast",
    };
    for (size_t i = 0; i < sizeof(specialized) / sizeof(specialized[0]); ++i) {
        PhysicalKernelDescriptor desc;
        CHECK(reg.FindById(specialized[i], desc), specialized[i]);
        CHECK(desc.variant_id == specialized[i], "variant_id round-trip mismatch");
    }

    // Verify backwards-compatible coverage of all legacy operator_family names.
    const char *legacy_families[] = {
        "tcr_stage_graph",
        "tcr_linear_aggregate_scan",
        "tcr_join_ungrouped_aggregate",
        "tcr_persistent_join_decimal_agg",
        "tcr_ungrouped_aggregate_scan",
        "tcr_grouped_aggregate_scan",
        "tcr_filtered_scan",
        "tcr_ordered_filtered_scan",
        "tcr_constant_row",
        "tcr_empty_result",
        "tcr_expression_get",
        "storage_pruned_empty",
        "point_select_fixed",
        "streaming_sparse_filtered_scan",
        "storage_minmax",
        "ungrouped_fixed_aggregate",
        "ungrouped_fixed_distinct",
        "streaming_fixed_integer_sum",
        "ungrouped_string_distinct",
        "filtered_string_contains_count",
        "filtered_string_contains_grouped_agg",
        "streaming_text_min",
        "grouped_string_key_agg",
        "grouped_string_count_topn",
        "grouped_string_distinct_agg",
        "grouped_fixed_length_avg_topn",
        "streaming_length_avg",
        "grouped_fixed_count_topn",
        "subtree_grouped_fixed_multi_agg",
        "selective_grouped_topn",
        "grouped_pair_heavy_agg",
        "grouped_fixed_distinct_topn",
        "grouped_composite_string_count_topn",
        "streaming_numeric_count",
        "streaming_fixed_distinct",
        "streaming_pair_stats",
        "streaming_temporal_count",
        "streaming_sparse_fixed_count",
        "streaming_compact_count",
        "streaming_compact_case",
        "filtered_order_topn",
    };
    for (size_t i = 0; i < sizeof(legacy_families) / sizeof(legacy_families[0]); ++i) {
        const std::string vid = reg.DefaultVariantForLegacyFamily(legacy_families[i]);
        CHECK(!vid.empty(), legacy_families[i]);
        PhysicalKernelDescriptor desc;
        CHECK(reg.FindById(vid, desc), "default variant must resolve via FindById");
        CHECK(desc.operator_family == legacy_families[i],
              "default variant must preserve legacy operator_family name");
    }

    // Reject empty ID, invalid enum class, and duplicate/conflicting registration.
    PhysicalKernelDescriptor bad_empty;
    bad_empty.op_class = LogicalOpClass::SCAN_FILTER;
    CHECK(!reg.Register(bad_empty), "empty variant_id must be rejected");

    PhysicalKernelDescriptor bad_class;
    bad_class.variant_id = "test.invalid_class";
    bad_class.op_class = static_cast<LogicalOpClass>(99);
    CHECK(!reg.Register(bad_class), "out-of-range LogicalOpClass must be rejected");

    PhysicalKernelDescriptor dup;
    dup.variant_id = "agg.a1_smem_direct";
    dup.op_class = LogicalOpClass::HASH_JOIN;
    CHECK(!reg.Register(dup), "conflicting duplicate variant_id must be rejected");
}

void TestCostModelSelection() {
    SetForceEnv(nullptr);

    // GROUPED_AGG: low NDV -> smem direct, medium -> global hash, high -> radix partitioned, CPU -> global hash.
    {
        KernelCostFeatures low_ndv;
        low_ndv.row_count = 10000000ULL;
        low_ndv.ndv_estimate = 256ULL;
        low_ndv.is_compressed_storage = true;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::GROUPED_AGG, low_ndv);
        CHECK(r.found && !r.forced, "low NDV grouped agg must succeed unforced");
        CHECK(r.variant_id == "agg.a1_smem_direct", "low NDV must select agg.a1_smem_direct");
    }
    {
        KernelCostFeatures med_ndv;
        med_ndv.row_count = 10000000ULL;
        med_ndv.ndv_estimate = 200000ULL;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::GROUPED_AGG, med_ndv);
        CHECK(r.found && !r.forced, "medium NDV grouped agg must succeed");
        CHECK(r.variant_id == "agg.a4_global_hash", "medium NDV must select agg.a4_global_hash");
    }
    {
        KernelCostFeatures high_ndv;
        high_ndv.row_count = 10000000ULL;
        high_ndv.ndv_estimate = 5000000ULL;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::GROUPED_AGG, high_ndv);
        CHECK(r.found && !r.forced, "high NDV grouped agg must succeed");
        CHECK(r.variant_id == "agg.a5_radix_partitioned",
              "high NDV must select agg.a5_radix_partitioned");
    }
    {
        KernelCostFeatures cpu_grouped;
        cpu_grouped.row_count = 100000ULL;
        cpu_grouped.ndv_estimate = 32ULL;
        cpu_grouped.is_cpu_device = true;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::GROUPED_AGG, cpu_grouped);
        CHECK(r.found && !r.forced, "CPU grouped agg must succeed");
        CHECK(r.variant_id == "agg.a4_global_hash", "CPU grouped agg must select CPU-capable variant");
    }

    // UNGROUPED_AGG: compressed GPU -> tree_rle, CPU -> tcr_ungrouped.
    {
        KernelCostFeatures comp;
        comp.row_count = 10000000ULL;
        comp.is_compressed_storage = true;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::UNGROUPED_AGG, comp);
        CHECK(r.found && r.variant_id == "agg.a0_tree_rle",
              "compressed ungrouped agg must select agg.a0_tree_rle");
    }
    {
        KernelCostFeatures cpu_un;
        cpu_un.row_count = 100000ULL;
        cpu_un.is_cpu_device = true;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::UNGROUPED_AGG, cpu_un);
        CHECK(r.found && r.variant_id == "agg.u4_tcr_ungrouped",
              "CPU ungrouped agg must select agg.u4_tcr_ungrouped");
    }

    // SCAN_FILTER: sparse vs dense compressed vs CPU.
    {
        KernelCostFeatures sparse;
        sparse.row_count = 10000000ULL;
        sparse.selectivity = 0.01;
        sparse.is_compressed_storage = true;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::SCAN_FILTER, sparse);
        CHECK(r.found && r.variant_id == "scan.sparse_rg",
              "highly selective scan must select scan.sparse_rg");
    }
    {
        KernelCostFeatures dense;
        dense.row_count = 10000000ULL;
        dense.selectivity = 0.80;
        dense.is_compressed_storage = true;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::SCAN_FILTER, dense);
        CHECK(r.found && r.variant_id == "scan.compressed_fixed",
              "broad compressed scan must select scan.compressed_fixed");
    }

    // STRING_OP: compressed GPU vs flat CPU.
    {
        KernelCostFeatures comp_str;
        comp_str.row_count = 1000000ULL;
        comp_str.is_compressed_storage = true;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::STRING_OP, comp_str);
        CHECK(r.found && r.variant_id == "str.s1_compressed",
              "compressed string op must select str.s1_compressed");
    }
    {
        KernelCostFeatures cpu_str;
        cpu_str.row_count = 1000000ULL;
        cpu_str.is_cpu_device = true;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::STRING_OP, cpu_str);
        CHECK(r.found && r.variant_id == "str.s2_tcr_flat",
              "CPU string op must select str.s2_tcr_flat");
    }

    // EXPR_EVAL, HASH_JOIN, SORT_TOPN, WINDOW, SET_OP, LIMIT_OFFSET.
    {
        KernelCostFeatures simple_expr;
        simple_expr.row_count = 100000ULL;
        CHECK(KernelSelector::Select(LogicalOpClass::EXPR_EVAL, simple_expr).variant_id ==
                  "expr.e1_lift",
              "simple expr must select expr.e1_lift");

        KernelCostFeatures complex_expr;
        complex_expr.row_count = 100000ULL;
        complex_expr.has_complex_expr = true;
        CHECK(KernelSelector::Select(LogicalOpClass::EXPR_EVAL, complex_expr).variant_id ==
                  "expr.e3_bytecode_vm",
              "complex expr must select expr.e3_bytecode_vm");

        KernelCostFeatures small_join;
        small_join.row_count = 1000000ULL;
        small_join.ndv_estimate = 4096ULL;
        CHECK(KernelSelector::Select(LogicalOpClass::HASH_JOIN, small_join).variant_id ==
                  "join.j1_broadcast",
              "small build join must select join.j1_broadcast");

        KernelCostFeatures big_join;
        big_join.row_count = 10000000ULL;
        big_join.ndv_estimate = 2000000ULL;
        CHECK(KernelSelector::Select(LogicalOpClass::HASH_JOIN, big_join).variant_id ==
                  "join.j2_chained",
              "large build join must select join.j2_chained");

        KernelCostFeatures topn;
        topn.row_count = 1000000ULL;
        topn.limit_k = 10ULL;
        CHECK(KernelSelector::Select(LogicalOpClass::SORT_TOPN, topn).variant_id ==
                  "sort.radix_topn",
              "bounded GPU Top-N must select sort.radix_topn");

        KernelCostFeatures win;
        win.row_count = 10000ULL;
        CHECK(KernelSelector::Select(LogicalOpClass::WINDOW, win).variant_id ==
                  "window.tcr_native",
              "WINDOW must select window.tcr_native");

        KernelCostFeatures setop;
        setop.row_count = 10000ULL;
        CHECK(KernelSelector::Select(LogicalOpClass::SET_OP, setop).variant_id ==
                  "setop.tcr_native",
              "SET_OP must select setop.tcr_native");

        KernelCostFeatures unord_lim;
        unord_lim.limit_k = 10ULL;
        unord_lim.has_order_by = false;
        CHECK(KernelSelector::Select(LogicalOpClass::LIMIT_OFFSET, unord_lim).variant_id ==
                  "limit.unordered_fast",
              "unordered LIMIT must select limit.unordered_fast");

        KernelCostFeatures ord_lim;
        ord_lim.limit_k = 10ULL;
        ord_lim.has_order_by = true;
        CHECK(KernelSelector::Select(LogicalOpClass::LIMIT_OFFSET, ord_lim).variant_id ==
                  "limit.tcr_slice",
              "ordered LIMIT must select limit.tcr_slice");
    }
}

void TestForcedVariantFailClosed() {
    KernelCostFeatures gpu_grouped;
    gpu_grouped.row_count = 1000000ULL;
    gpu_grouped.ndv_estimate = 64ULL;

    // 1. Valid forced override via env (with whitespace) overrides cost model.
    SetForceEnv("  agg.a5_radix_partitioned \t");
    CHECK(KernelSelector::ActiveForcedVariantEnv() == "agg.a5_radix_partitioned",
          "ActiveForcedVariantEnv must trim whitespace");
    {
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::GROUPED_AGG, gpu_grouped);
        CHECK(r.found && r.forced, "valid forced variant must succeed");
        CHECK(r.variant_id == "agg.a5_radix_partitioned",
              "forced variant must override lowest-cost variant");
        CHECK(r.operator_family == "grouped_pair_heavy_agg",
              "forced variant must return descriptor operator_family");
    }

    // 2. Unknown variant ID strictly fails closed.
    SetForceEnv("nonexistent_variant_xyz");
    {
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::GROUPED_AGG, gpu_grouped);
        CHECK(!r.found && r.forced, "unknown forced variant must fail closed");
        CHECK(r.fail_reason == "UNKNOWN_PHYSICAL_VARIANT: nonexistent_variant_xyz",
              "unknown forced variant fail_reason mismatch");
    }
    {
        const KernelSelectionResult r =
            KernelSelector::SelectForLegacyFamily("tcr_grouped_aggregate_scan", gpu_grouped);
        CHECK(!r.found && r.forced, "SelectForLegacyFamily unknown variant must fail closed");
        CHECK(r.fail_reason == "UNKNOWN_PHYSICAL_VARIANT: nonexistent_variant_xyz",
              "SelectForLegacyFamily unknown fail_reason mismatch");
    }

    // 3. Wrong class strictly fails closed.
    SetForceEnv("join.j1_broadcast");
    {
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::GROUPED_AGG, gpu_grouped);
        CHECK(!r.found && r.forced, "wrong-class forced variant must fail closed");
        CHECK(r.fail_reason == "INELIGIBLE_FORCED_VARIANT: join.j1_broadcast",
              "wrong-class fail_reason mismatch");
    }

    // 4. Ineligible predicate (GPU-only on CPU, or high NDV on SMEM direct) strictly fails closed.
    SetForceEnv("agg.a1_smem_direct");
    {
        KernelCostFeatures cpu_f = gpu_grouped;
        cpu_f.is_cpu_device = true;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::GROUPED_AGG, cpu_f);
        CHECK(!r.found && r.forced, "GPU-only forced variant on CPU must fail closed");
        CHECK(r.fail_reason == "INELIGIBLE_FORCED_VARIANT: agg.a1_smem_direct",
              "CPU ineligibility fail_reason mismatch");
    }
    {
        KernelCostFeatures huge_ndv = gpu_grouped;
        huge_ndv.ndv_estimate = 500000ULL;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::GROUPED_AGG, huge_ndv);
        CHECK(!r.found && r.forced, "exceeded NDV forced variant must fail closed");
        CHECK(r.fail_reason == "INELIGIBLE_FORCED_VARIANT: agg.a1_smem_direct",
              "NDV ineligibility fail_reason mismatch");
    }

    SetForceEnv(nullptr);
}

void TestTieBreakingPriorityAndLexical() {
    SetForceEnv(nullptr);
    KernelRegistry &reg = KernelRegistry::Instance();

    PhysicalKernelDescriptor z_hi;
    z_hi.variant_id = "test.tie_z_hi";
    z_hi.op_class = LogicalOpClass::WINDOW;
    z_hi.operator_family = "test_tie";
    z_hi.tier = KernelTierKind::TCR_NATIVE;
    z_hi.priority = 500;
    z_hi.supports_cpu = true;
    z_hi.is_eligible = TiePred;
    z_hi.estimate_cost_us = TieCost;

    PhysicalKernelDescriptor a_hi = z_hi;
    a_hi.variant_id = "test.tie_a_hi";

    PhysicalKernelDescriptor a_lo = z_hi;
    a_lo.variant_id = "test.tie_0_lo";
    a_lo.priority = 100;

    CHECK(reg.Register(a_lo), "register tie_0_lo");
    CHECK(reg.Register(z_hi), "register tie_z_hi");

    KernelCostFeatures tie_f;
    tie_f.vram_budget_bytes = 777777ULL;
    // Equal cost: priority 500 beats priority 100.
    CHECK(KernelSelector::Select(LogicalOpClass::WINDOW, tie_f).variant_id == "test.tie_z_hi",
          "higher priority must break equal-cost ties");

    // Equal cost and equal priority: lexical variant_id breaks ties.
    CHECK(reg.Register(a_hi), "register tie_a_hi");
    CHECK(KernelSelector::Select(LogicalOpClass::WINDOW, tie_f).variant_id == "test.tie_a_hi",
          "lexical variant_id must break equal-cost equal-priority ties");
    CHECK(reg.RegisteredClassCount() == 10, "class count must remain 10 after custom variants");
}

} // namespace

int main() {
    TestBuiltinCatalogAndThreadSafety();
    TestCostModelSelection();
    TestForcedVariantFailClosed();
    TestTieBreakingPriorityAndLexical();
    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " assertion(s) failed\n";
        return 1;
    }
    std::cout << "OK: all KernelRegistry and KernelSelector C++11 unit tests passed\n";
    return 0;
}
