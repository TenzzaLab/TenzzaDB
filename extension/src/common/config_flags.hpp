// SPDX-License-Identifier: Apache-2.0
// Pure leaf configuration flags, execution-tier resolution, and canonical
// optimizer rule disable-list parsing/formatting (strict -std=c++11).
// ZERO includes of plan/, optimizer/, planner/, executor/, storage/, or abi/.
#pragma once

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

enum class ExecutionTier : uint8_t {
    Tier1Base = 0,
    Tier2Spec = 1,
};

inline const char *ExecutionTierToName(ExecutionTier tier) {
    switch (tier) {
    case ExecutionTier::Tier1Base:
        return "Tier1Base";
    case ExecutionTier::Tier2Spec:
        return "Tier2Spec";
    }
    return "Tier2Spec";
}

namespace config_detail {

inline std::string TrimAsciiWhitespace(const std::string &input) {
    size_t start = 0u;
    while (start < input.size() &&
           std::isspace(static_cast<unsigned char>(input[start])) != 0) {
        ++start;
    }
    size_t end = input.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(input[end - 1u])) != 0) {
        --end;
    }
    return input.substr(start, end - start);
}

inline const char *const *CanonicalOptimizerRuleTable(size_t &count_out) {
    static const char *const kRules[13] = {
        // 10 Logical rules
        "CanonicalizeFuncAliases",
        "ExpandScalarMacros",
        "StripCompressShells",
        "FoldSmallChunkGetToIn",
        "InlineLogicalCse",
        "CollapseTrivialProjections",
        "FilterProvenance",
        "LeftJoinIsNullToAnti",
        "PushJoinBelowOuterJoin",
        "FunctionalDependencyStrip",
        // 3 Physical rules
        "DagCteAndRollupShare",
        "DictPropagation",
        "SubtreeMultiAggRecognize",
    };
    count_out = sizeof(kRules) / sizeof(kRules[0]);
    return kRules;
}

inline std::string ValidOptimizerRuleListMessage() {
    size_t count = 0u;
    const char *const *rules = CanonicalOptimizerRuleTable(count);
    std::string joined;
    for (size_t i = 0u; i < count; ++i) {
        if (i > 0u) {
            joined += ", ";
        }
        joined += rules[i];
    }
    return joined;
}

inline bool TryLookupCanonicalOptimizerRule(const std::string &token,
                                            std::string &canonical_out) {
    const std::string lowered = StringUtil::Lower(token);
    size_t count = 0u;
    const char *const *rules = CanonicalOptimizerRuleTable(count);
    for (size_t i = 0u; i < count; ++i) {
        if (lowered == StringUtil::Lower(std::string(rules[i]))) {
            canonical_out = rules[i];
            return true;
        }
    }
    return false;
}

} // namespace config_detail

inline bool IsTruthyEnvString(const char *raw) {
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    const std::string trimmed = config_detail::TrimAsciiWhitespace(std::string(raw));
    if (trimmed.empty()) {
        return false;
    }
    if (trimmed.size() == 1u && trimmed[0] == '1') {
        return true;
    }
    std::string lowered = trimmed;
    for (size_t i = 0u; i < lowered.size(); ++i) {
        lowered[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(lowered[i])));
    }
    return lowered == "true" || lowered == "yes" || lowered == "on";
}

inline ExecutionTier ResolveEnvExecutionTier() {
    return IsTruthyEnvString(std::getenv("TENZZA_DISABLE_SPECIALIZATIONS"))
               ? ExecutionTier::Tier1Base
               : ExecutionTier::Tier2Spec;
}

inline ExecutionTier ResolveClientExecutionTier(const ClientContext &ctx,
                                                bool native_thread_tier1 = false) {
    if (native_thread_tier1 || ResolveEnvExecutionTier() == ExecutionTier::Tier1Base) {
        return ExecutionTier::Tier1Base;
    }
    Value value;
    if (ctx.TryGetCurrentSetting("tenzza_disable_specializations", value) &&
        !value.IsNull() && BooleanValue::Get(value)) {
        return ExecutionTier::Tier1Base;
    }
    return ExecutionTier::Tier2Spec;
}

inline bool IsSpecializationsDisabledFromEnvOrContext(const ClientContext &ctx) {
    return ResolveClientExecutionTier(ctx, false) == ExecutionTier::Tier1Base;
}

// Resolves the active execution tier for `ctx`.
// Note: `common/` is a pure leaf and intentionally does not include `abi/` or
// `tenzza_optimizer_hook.hpp`. Non-leaf callers pass any active thread/caller
// Tier1Base override via `caller_or_tls_tier1`.
inline ExecutionTier ResolveExecutionTier(const ClientContext &ctx,
                                          bool caller_or_tls_tier1 = false) {
    return ResolveClientExecutionTier(ctx, caller_or_tls_tier1);
}

inline void ParseAndValidateDisabledRules(const std::string &raw,
                                          std::vector<std::string> &out_rules) {
    const std::string trimmed_all = config_detail::TrimAsciiWhitespace(raw);
    if (trimmed_all.empty()) {
        out_rules.clear();
        return;
    }

    std::vector<std::string> parsed;
    size_t pos = 0u;
    while (true) {
        const size_t comma = trimmed_all.find(',', pos);
        const std::string segment = (comma == std::string::npos)
                                        ? trimmed_all.substr(pos)
                                        : trimmed_all.substr(pos, comma - pos);
        const std::string token = config_detail::TrimAsciiWhitespace(segment);
        if (token.empty()) {
            throw InvalidInputException(
                "invalid tenzza_disable_rule '%s': empty rule token; valid rules are: %s",
                raw, config_detail::ValidOptimizerRuleListMessage());
        }
        std::string canonical;
        if (!config_detail::TryLookupCanonicalOptimizerRule(token, canonical)) {
            throw InvalidInputException(
                "unknown tenzza_disable_rule '%s'; valid rules are: %s",
                token, config_detail::ValidOptimizerRuleListMessage());
        }
        parsed.push_back(canonical);
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1u;
    }

    std::sort(parsed.begin(), parsed.end());
    parsed.erase(std::unique(parsed.begin(), parsed.end()), parsed.end());
    out_rules.swap(parsed);
}

inline std::string FormatCanonicalDisabledRules(const std::vector<std::string> &rules) {
    if (rules.empty()) {
        return std::string();
    }
    std::vector<std::string> sorted = rules;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    std::string csv;
    for (size_t i = 0u; i < sorted.size(); ++i) {
        if (i > 0u) {
            csv.push_back(',');
        }
        csv += sorted[i];
    }
    return csv;
}

inline std::vector<std::string> GetCanonicalDisabledRules(const ClientContext &ctx) {
    std::vector<std::string> rules;
    Value value;
    SettingLookupResult lookup = ctx.TryGetCurrentSetting("tenzza_disable_rule", value);
    if (lookup && !value.IsNull()) {
        const std::string raw = value.ToString();
        if (lookup.GetScope() == SettingScope::LOCAL || !raw.empty()) {
            ParseAndValidateDisabledRules(raw, rules);
            return rules;
        }
    }
    const char *env_raw = std::getenv("TENZZA_DISABLE_RULE");
    if (env_raw != nullptr && env_raw[0] != '\0') {
        ParseAndValidateDisabledRules(std::string(env_raw), rules);
    }
    return rules;
}

inline bool IsRuleDisabled(const ClientContext &ctx, const char *rule_name) {
    if (rule_name == nullptr || rule_name[0] == '\0') {
        return false;
    }
    const std::vector<std::string> disabled = GetCanonicalDisabledRules(ctx);
    if (disabled.empty()) {
        return false;
    }
    std::string target;
    if (!config_detail::TryLookupCanonicalOptimizerRule(std::string(rule_name), target)) {
        target = StringUtil::Lower(std::string(rule_name));
        for (size_t i = 0u; i < disabled.size(); ++i) {
            if (StringUtil::Lower(disabled[i]) == target) {
                return true;
            }
        }
        return false;
    }
    return std::binary_search(disabled.begin(), disabled.end(), target);
}

inline bool IsVerifyPlanInvariantsEnabled(const ClientContext &ctx) {
    if (IsTruthyEnvString(std::getenv("TENZZA_VERIFY_PLAN_INVARIANTS"))) {
        return true;
    }
    Value value;
    if (ctx.TryGetCurrentSetting("tenzza_verify_plan_invariants", value) &&
        !value.IsNull() && BooleanValue::Get(value)) {
        return true;
    }
    return false;
}

enum class TenzzaSchedulerPolicy : uint8_t {
    AUTO = 0,
    CPU = 1,
    GPU = 2,
};

inline const char *TenzzaSchedulerPolicyName(TenzzaSchedulerPolicy policy) {
    switch (policy) {
    case TenzzaSchedulerPolicy::AUTO:
        return "auto";
    case TenzzaSchedulerPolicy::CPU:
        return "cpu";
    case TenzzaSchedulerPolicy::GPU:
        return "gpu";
    }
    return "auto";
}

inline TenzzaSchedulerPolicy ParseTenzzaSchedulerPolicy(const std::string &raw) {
    const std::string normalized =
        StringUtil::Lower(config_detail::TrimAsciiWhitespace(raw));
    if (normalized == "auto") {
        return TenzzaSchedulerPolicy::AUTO;
    }
    if (normalized == "cpu") {
        return TenzzaSchedulerPolicy::CPU;
    }
    if (normalized == "gpu") {
        return TenzzaSchedulerPolicy::GPU;
    }
    throw InvalidInputException(
        "invalid tenzza_scheduler '%s'; expected auto, cpu, or gpu", raw);
}

inline TenzzaSchedulerPolicy ResolveEnvTenzzaSchedulerPolicy() {
    const char *env_raw = std::getenv("TENZZA_SCHEDULER");
    if (env_raw == nullptr || env_raw[0] == '\0') {
        return TenzzaSchedulerPolicy::AUTO;
    }
    return ParseTenzzaSchedulerPolicy(std::string(env_raw));
}

inline TenzzaSchedulerPolicy ResolveTenzzaSchedulerPolicy(const ClientContext &ctx) {
    Value value;
    SettingLookupResult lookup = ctx.TryGetCurrentSetting("tenzza_scheduler", value);
    if (lookup && !value.IsNull() && lookup.GetScope() == SettingScope::LOCAL) {
        return ParseTenzzaSchedulerPolicy(value.ToString());
    }
    const char *env_raw = std::getenv("TENZZA_SCHEDULER");
    if (env_raw != nullptr && env_raw[0] != '\0') {
        return ParseTenzzaSchedulerPolicy(std::string(env_raw));
    }
    if (lookup && !value.IsNull()) {
        return ParseTenzzaSchedulerPolicy(value.ToString());
    }
    return TenzzaSchedulerPolicy::AUTO;
}

} // namespace tenzza
} // namespace duckdb
