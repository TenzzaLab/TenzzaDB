// SPDX-License-Identifier: Apache-2.0
// Declarative 1:M Physical Kernel Registry & Cost-Model Selector (strict -std=c++11).
// Maps <= 10 logical operator classes onto multiple specialized physical variants,
// preserving backwards-compatible operator_family telemetry while emitting physical_variant.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// Bounded set of logical relational operator classes (strictly <= 10).
enum class LogicalOpClass : uint8_t {
    SCAN_FILTER = 0,
    EXPR_EVAL = 1,
    STRING_OP = 2,
    GROUPED_AGG = 3,
    UNGROUPED_AGG = 4,
    HASH_JOIN = 5,
    SORT_TOPN = 6,
    WINDOW = 7,
    SET_OP = 8,
    LIMIT_OFFSET = 9,
};

enum { TENZZA_LOGICAL_OP_CLASS_COUNT = 10 };

inline const char *LogicalOpClassToName(LogicalOpClass cls) {
    switch (cls) {
    case LogicalOpClass::SCAN_FILTER:
        return "SCAN_FILTER";
    case LogicalOpClass::EXPR_EVAL:
        return "EXPR_EVAL";
    case LogicalOpClass::STRING_OP:
        return "STRING_OP";
    case LogicalOpClass::GROUPED_AGG:
        return "GROUPED_AGG";
    case LogicalOpClass::UNGROUPED_AGG:
        return "UNGROUPED_AGG";
    case LogicalOpClass::HASH_JOIN:
        return "HASH_JOIN";
    case LogicalOpClass::SORT_TOPN:
        return "SORT_TOPN";
    case LogicalOpClass::WINDOW:
        return "WINDOW";
    case LogicalOpClass::SET_OP:
        return "SET_OP";
    case LogicalOpClass::LIMIT_OFFSET:
        return "LIMIT_OFFSET";
    default:
        return "UNKNOWN";
    }
}

enum class KernelTierKind : uint8_t {
    COMPRESSED_FAST = 0,
    FUSED_AOT = 1,
    NATIVE_PIPELINE = 2,
    CPU_FALLBACK = 3,
};

inline const char *KernelTierKindToName(KernelTierKind tier) {
    switch (tier) {
    case KernelTierKind::COMPRESSED_FAST:
        return "fused";
    case KernelTierKind::FUSED_AOT:
        return "fused";
    case KernelTierKind::NATIVE_PIPELINE:
        return "native_pipeline";
    case KernelTierKind::CPU_FALLBACK:
        return "cpu_fallback";
    default:
        return "none";
    }
}

struct KernelCostFeatures {
    uint64_t row_count;
    uint64_t ndv_estimate;
    double selectivity;
    double avg_str_len;
    uint32_t key_count;
    uint32_t agg_count;
    uint64_t limit_k;
    uint64_t vram_budget_bytes;
    bool has_nulls;
    bool has_string_key;
    bool has_complex_expr;
    bool is_compressed_storage;
    bool has_order_by;
    bool is_cpu_device;
    bool has_distinct;

    KernelCostFeatures()
        : row_count(0),
          ndv_estimate(0),
          selectivity(1.0),
          avg_str_len(0.0),
          key_count(0),
          agg_count(0),
          limit_k(0),
          vram_budget_bytes(0),
          has_nulls(false),
          has_string_key(false),
          has_complex_expr(false),
          is_compressed_storage(false),
          has_order_by(false),
          is_cpu_device(false),
          has_distinct(false) {}
};

typedef bool (*KernelPredicateFn)(const KernelCostFeatures &features);
typedef double (*KernelCostFn)(const KernelCostFeatures &features);

struct PhysicalKernelDescriptor {
    std::string variant_id;
    LogicalOpClass op_class;
    std::string operator_family;
    KernelTierKind tier;
    int32_t priority;
    bool supports_cpu;
    bool supports_compressed;
    bool is_specialization;
    KernelPredicateFn is_eligible;
    KernelCostFn estimate_cost_us;
    std::string description;

    PhysicalKernelDescriptor()
        : op_class(LogicalOpClass::SCAN_FILTER),
          tier(KernelTierKind::COMPRESSED_FAST),
          priority(0),
          supports_cpu(false),
          supports_compressed(false),
          is_specialization(false),
          is_eligible(nullptr),
          estimate_cost_us(nullptr) {}
};

struct KernelSelectionResult {
    bool found;
    bool forced;
    std::string variant_id;
    std::string operator_family;
    LogicalOpClass op_class;
    KernelTierKind tier;
    double estimated_cost_us;
    std::string fail_reason;

    KernelSelectionResult()
        : found(false),
          forced(false),
          op_class(LogicalOpClass::SCAN_FILTER),
          tier(KernelTierKind::COMPRESSED_FAST),
          estimated_cost_us(0.0) {}
};

class KernelRegistry {
public:
    static KernelRegistry &Instance();

    // Registers a physical variant descriptor; returns false on empty ID or conflicting duplicate.
    bool Register(const PhysicalKernelDescriptor &desc);

    // Ensures all built-in operator descriptors are registered exactly once (thread-safe).
    void EnsureBuiltinRegistered();

    // Lookup and enumeration helpers.
    bool FindById(const std::string &variant_id, PhysicalKernelDescriptor &out) const;
    std::vector<PhysicalKernelDescriptor> ListByClass(LogicalOpClass op_class) const;
    std::vector<PhysicalKernelDescriptor> ListAll() const;
    size_t RegisteredClassCount() const;
    size_t VariantCount() const;

    // Backwards-compatible mapping from legacy operator_family name to a default variant ID.
    std::string DefaultVariantForLegacyFamily(const std::string &operator_family) const;

private:
    KernelRegistry();
    KernelRegistry(const KernelRegistry &) = delete;
    KernelRegistry &operator=(const KernelRegistry &) = delete;
};

class KernelSelector {
public:
    // Selects the lowest-cost eligible variant for `op_class`.
    // Honors `forced_override` (or env `TENZZA_FORCE_VARIANT` when override is empty):
    // fails closed cleanly with found=false and non-empty fail_reason on unknown/ineligible IDs.
    static KernelSelectionResult Select(LogicalOpClass op_class,
                                        const KernelCostFeatures &features,
                                        const std::string &forced_override = std::string());

    // Resolves a legacy operator_family string to a registered descriptor while still honoring
    // TENZZA_FORCE_VARIANT fail-closed override validation.
    static KernelSelectionResult SelectForLegacyFamily(
        const std::string &operator_family, const KernelCostFeatures &features,
        const std::string &forced_override = std::string());

    // Reads active test-only TENZZA_FORCE_VARIANT override from environment (trimmed).
    static std::string ActiveForcedVariantEnv();
};

} // namespace tenzza
} // namespace duckdb
