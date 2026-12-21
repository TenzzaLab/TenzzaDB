// SPDX-License-Identifier: Apache-2.0
// Cost-Model Physical Kernel Selector with fail-closed TENZZA_FORCE_VARIANT
// override support (strict -std=c++11).

#include "planner/kernel_registry.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

std::string TrimAscii(const std::string &input) {
    size_t start = 0;
    while (start < input.size()) {
        const char ch = input[start];
        if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n' && ch != '\v' && ch != '\f') {
            break;
        }
        ++start;
    }
    size_t end = input.size();
    while (end > start) {
        const char ch = input[end - 1];
        if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n' && ch != '\v' && ch != '\f') {
            break;
        }
        --end;
    }
    return input.substr(start, end - start);
}

bool IsSpecializationsDisabledEnvLocal() {
    const char *raw = std::getenv("TENZZA_DISABLE_SPECIALIZATIONS");
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    if (raw[0] == '1' && raw[1] == '\0') {
        return true;
    }
    std::string trimmed = TrimAscii(std::string(raw));
    for (size_t i = 0; i < trimmed.size(); ++i) {
        if (trimmed[i] >= 'A' && trimmed[i] <= 'Z') {
            trimmed[i] = static_cast<char>(trimmed[i] - 'A' + 'a');
        }
    }
    return trimmed == "1" || trimmed == "true" || trimmed == "yes" || trimmed == "on";
}

bool IsDescriptorEligible(const PhysicalKernelDescriptor &desc,
                          const KernelCostFeatures &features) {
    if (features.is_cpu_device && !desc.supports_cpu) {
        return false;
    }
    if (desc.is_eligible != nullptr && !desc.is_eligible(features)) {
        return false;
    }
    return true;
}

double EvaluateCostUs(const PhysicalKernelDescriptor &desc,
                      const KernelCostFeatures &features) {
    if (desc.estimate_cost_us == nullptr) {
        return 1000.0;
    }
    const double cost = desc.estimate_cost_us(features);
    if (std::isnan(cost)) {
        return std::numeric_limits<double>::infinity();
    }
    return cost;
}

bool IsBetterCandidate(double cand_cost, const PhysicalKernelDescriptor &cand,
                       double best_cost, const PhysicalKernelDescriptor &best) {
    if (cand_cost != best_cost) {
        return cand_cost < best_cost;
    }
    if (cand.priority != best.priority) {
        return cand.priority > best.priority;
    }
    return cand.variant_id < best.variant_id;
}

KernelSelectionResult MakeSuccessResult(const PhysicalKernelDescriptor &desc,
                                        bool forced, double cost_us) {
    KernelSelectionResult res;
    res.found = true;
    res.forced = forced;
    res.variant_id = desc.variant_id;
    res.operator_family = desc.operator_family;
    res.op_class = desc.op_class;
    res.tier = desc.tier;
    res.estimated_cost_us = cost_us;
    return res;
}

} // namespace

std::string KernelSelector::ActiveForcedVariantEnv() {
    const char *raw = std::getenv("TENZZA_FORCE_VARIANT");
    if (raw == nullptr || raw[0] == '\0') {
        return std::string();
    }
    return TrimAscii(std::string(raw));
}

KernelSelectionResult KernelSelector::Select(LogicalOpClass op_class,
                                             const KernelCostFeatures &features,
                                             const std::string &forced_override) {
    KernelRegistry &registry = KernelRegistry::Instance();
    registry.EnsureBuiltinRegistered();

    const bool spec_disabled = IsSpecializationsDisabledEnvLocal();
    const std::string forced_id = forced_override.empty()
                                      ? ActiveForcedVariantEnv()
                                      : TrimAscii(forced_override);
    if (!forced_id.empty()) {
        KernelSelectionResult fail;
        fail.found = false;
        fail.forced = true;
        fail.op_class = op_class;

        PhysicalKernelDescriptor desc;
        if (!registry.FindById(forced_id, desc)) {
            fail.fail_reason = "UNKNOWN_PHYSICAL_VARIANT: " + forced_id;
            return fail;
        }
        if (spec_disabled && desc.is_specialization) {
            fail.fail_reason = "INELIGIBLE_FORCED_VARIANT: " + forced_id +
                               " (disabled by TENZZA_DISABLE_SPECIALIZATIONS=1)";
            return fail;
        }
        if (desc.op_class != op_class || !IsDescriptorEligible(desc, features)) {
            fail.fail_reason = "INELIGIBLE_FORCED_VARIANT: " + forced_id;
            return fail;
        }
        return MakeSuccessResult(desc, true, EvaluateCostUs(desc, features));
    }

    const std::vector<PhysicalKernelDescriptor> candidates =
        registry.ListByClass(op_class);
    bool have_best = false;
    double best_cost = std::numeric_limits<double>::infinity();
    PhysicalKernelDescriptor best_desc;

    for (size_t i = 0; i < candidates.size(); ++i) {
        const PhysicalKernelDescriptor &cand = candidates[i];
        if (spec_disabled && cand.is_specialization) {
            continue;
        }
        if (!IsDescriptorEligible(cand, features)) {
            continue;
        }
        const double cand_cost = EvaluateCostUs(cand, features);
        if (!have_best || IsBetterCandidate(cand_cost, cand, best_cost, best_desc)) {
            have_best = true;
            best_cost = cand_cost;
            best_desc = cand;
        }
    }

    if (!have_best) {
        KernelSelectionResult fail;
        fail.found = false;
        fail.forced = false;
        fail.op_class = op_class;
        fail.fail_reason = std::string("NO_ELIGIBLE_PHYSICAL_VARIANT: ") +
                           LogicalOpClassToName(op_class);
        return fail;
    }

    return MakeSuccessResult(best_desc, false, best_cost);
}

KernelSelectionResult KernelSelector::SelectForLegacyFamily(
    const std::string &operator_family, const KernelCostFeatures &features,
    const std::string &forced_override) {
    KernelRegistry &registry = KernelRegistry::Instance();
    registry.EnsureBuiltinRegistered();

    const std::string forced_id = forced_override.empty()
                                      ? ActiveForcedVariantEnv()
                                      : TrimAscii(forced_override);
    const std::string default_id =
        registry.DefaultVariantForLegacyFamily(operator_family);
    PhysicalKernelDescriptor default_desc;
    const bool has_default =
        !default_id.empty() && registry.FindById(default_id, default_desc);

    if (!forced_id.empty()) {
        const bool spec_disabled = IsSpecializationsDisabledEnvLocal();
        PhysicalKernelDescriptor forced_desc;
        if (!registry.FindById(forced_id, forced_desc)) {
            KernelSelectionResult fail;
            fail.found = false;
            fail.forced = true;
            if (has_default) {
                fail.op_class = default_desc.op_class;
            }
            fail.fail_reason = "UNKNOWN_PHYSICAL_VARIANT: " + forced_id;
            return fail;
        }
        if (spec_disabled && forced_desc.is_specialization) {
            KernelSelectionResult fail;
            fail.found = false;
            fail.forced = true;
            fail.op_class = has_default ? default_desc.op_class : forced_desc.op_class;
            fail.fail_reason = "INELIGIBLE_FORCED_VARIANT: " + forced_id +
                               " (disabled by TENZZA_DISABLE_SPECIALIZATIONS=1)";
            return fail;
        }
        if (!has_default) {
            KernelSelectionResult fail;
            fail.found = false;
            fail.forced = true;
            fail.op_class = forced_desc.op_class;
            fail.fail_reason = "INELIGIBLE_FORCED_VARIANT: " + forced_id;
            return fail;
        }
        return Select(default_desc.op_class, features, forced_id);
    }

    if (!has_default) {
        KernelSelectionResult fail;
        fail.found = false;
        fail.forced = false;
        fail.fail_reason = operator_family.empty()
                               ? std::string("EMPTY_LEGACY_OPERATOR_FAMILY")
                               : std::string("UNKNOWN_LEGACY_OPERATOR_FAMILY: ") +
                                     operator_family;
        return fail;
    }

    return MakeSuccessResult(default_desc, false,
                             EvaluateCostUs(default_desc, features));
}

} // namespace tenzza
} // namespace duckdb
