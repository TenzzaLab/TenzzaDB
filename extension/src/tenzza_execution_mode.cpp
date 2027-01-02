// SPDX-License-Identifier: Apache-2.0
#include "tenzza_execution_mode.hpp"
#include "tenzza_optimizer_hook.hpp"
#include "abi/primitives_loader.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"

#include <cctype>
#include <cstdlib>
#include <stdexcept>

#ifndef TENZZA_DEFAULT_AUTO_DOWNLOAD
#define TENZZA_DEFAULT_AUTO_DOWNLOAD 1
#endif

namespace duckdb {
namespace tenzza {

namespace {

void ValidateExecutionMode(ClientContext &context, SetScope scope, Value &parameter) {
    (void)context;
    (void)scope;
    ParseTenzzaExecutionMode(parameter.ToString());
}

void ValidateRequired(ClientContext &context, SetScope scope, Value &parameter) {
    (void)context;
    (void)scope;
    (void)parameter;
}

void ValidateDevice(ClientContext &context, SetScope scope, Value &parameter) {
    (void)context;
    (void)scope;
    NormalizeTenzzaDevice(parameter.ToString());
}

void ValidateFusionPolicy(ClientContext &context, SetScope scope, Value &parameter) {
    (void)context;
    (void)scope;
    ParseTenzzaFusionPolicy(parameter.ToString());
}

void ValidateSchedulerPolicy(ClientContext &context, SetScope scope, Value &parameter) {
    (void)context;
    (void)scope;
    if (parameter.IsNull()) {
        throw InvalidInputException(
            "invalid tenzza_scheduler 'NULL'; expected auto, cpu, or gpu");
    }
    const TenzzaSchedulerPolicy parsed = ParseTenzzaSchedulerPolicy(parameter.ToString());
    const string canonical(TenzzaSchedulerPolicyName(parsed));
    if (parameter.ToString() != canonical) {
        parameter = Value(canonical);
    }
}

void ValidateProfile(ClientContext &context, SetScope scope, Value &parameter) {
    (void)context;
    (void)scope;
    const bool enable = !parameter.IsNull() && BooleanValue::Get(parameter);
    // Preserve strict lazy GPU init: only sync engine switch if engine is already loaded.
    if (IsPrimitivesEngineLoadedNow()) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.profiler_set_enabled != nullptr) {
            (void)papi.profiler_set_enabled((enable || IsTenzzaProfileEnvEnabled()) ? 1 : 0);
        }
    }
}

void ValidateAutoDownload(ClientContext &context, SetScope scope, Value &parameter) {
    (void)context;
    (void)scope;
    (void)parameter;
}

string ParseIndexedDevice(const string &raw, const string &normalized, const string &prefix) {
    const string suffix = normalized.substr(prefix.size());
    if (suffix.empty()) {
        throw InvalidInputException(
            "invalid tenzza_device '%s'; expected auto, cpu, gpu, cuda:N, or gpu:N", raw);
    }
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(suffix[i]))) {
            throw InvalidInputException(
                "invalid tenzza_device '%s'; expected auto, cpu, gpu, cuda:N, or gpu:N", raw);
        }
    }
    try {
        size_t pos = 0;
        const long long parsed = std::stoll(suffix, &pos, 10);
        if (pos != suffix.size() || parsed < 0 || parsed > NumericLimits<int32_t>::Maximum()) {
            throw std::out_of_range("GPU device index out of range");
        }
        return prefix + std::to_string(parsed);
    } catch (const std::exception &exception) {
        throw InvalidInputException("invalid tenzza_device '%s': %s", raw, exception.what());
    }
}

} // namespace

TenzzaExecutionMode ParseTenzzaExecutionMode(const string &value) {
    const auto normalized = StringUtil::Lower(value);
    if (normalized == "duckdb") {
        return TenzzaExecutionMode::DUCKDB;
    }
    if (normalized == "gpu") {
        return TenzzaExecutionMode::GPU;
    }
    if (normalized == "auto") {
        return TenzzaExecutionMode::AUTO;
    }
    throw InvalidInputException(
        "invalid tenzza_execution_mode '%s'; expected auto, duckdb, or gpu", value);
}

const char *TenzzaExecutionModeName(TenzzaExecutionMode mode) {
    switch (mode) {
    case TenzzaExecutionMode::DUCKDB:
        return "duckdb";
    case TenzzaExecutionMode::GPU:
        return "gpu";
    case TenzzaExecutionMode::AUTO:
        return "auto";
    }
    throw InternalException("unknown Tenzza execution mode");
}

TenzzaExecutionMode GetTenzzaExecutionMode(ClientContext &context) {
    Value value;
    if (!context.TryGetCurrentSetting("tenzza_execution_mode", value) || value.IsNull()) {
        return TenzzaExecutionMode::AUTO;
    }
    return ParseTenzzaExecutionMode(value.ToString());
}

string NormalizeTenzzaDevice(const string &value) {
    const auto normalized = StringUtil::Lower(value);
    if (normalized == "auto" || normalized == "cpu" || normalized == "gpu") {
        return normalized;
    }
    if (StringUtil::StartsWith(normalized, "cuda:")) {
        return ParseIndexedDevice(value, normalized, "cuda:");
    }
    if (StringUtil::StartsWith(normalized, "gpu:")) {
        return ParseIndexedDevice(value, normalized, "gpu:");
    }
    throw InvalidInputException(
        "invalid tenzza_device '%s'; expected auto, cpu, gpu, cuda:N, or gpu:N", value);
}

string GetTenzzaDevice(ClientContext &context) {
    Value value;
    if (!context.TryGetCurrentSetting("tenzza_device", value) || value.IsNull()) {
        return "auto";
    }
    return NormalizeTenzzaDevice(value.ToString());
}

bool IsTenzzaRequired(ClientContext &context) {
    Value value;
    return context.TryGetCurrentSetting("tenzza_required", value) && !value.IsNull() &&
           BooleanValue::Get(value);
}

TenzzaFusionPolicy ParseTenzzaFusionPolicy(const string &value) {
    const auto normalized = StringUtil::Lower(value);
    if (normalized == "off") {
        return TenzzaFusionPolicy::OFF;
    }
    if (normalized == "auto") {
        return TenzzaFusionPolicy::AUTO;
    }
    if (normalized == "on") {
        return TenzzaFusionPolicy::ON;
    }
    throw InvalidInputException(
        "invalid tenzza_expression_fusion '%s'; expected auto, on, or off", value);
}

const char *TenzzaFusionPolicyName(TenzzaFusionPolicy policy) {
    switch (policy) {
    case TenzzaFusionPolicy::OFF:
        return "off";
    case TenzzaFusionPolicy::AUTO:
        return "auto";
    case TenzzaFusionPolicy::ON:
        return "on";
    }
    throw InternalException("unknown Tenzza expression fusion policy");
}

TenzzaFusionPolicy GetTenzzaFusionPolicy(ClientContext &context) {
    Value value;
    if (!context.TryGetCurrentSetting("tenzza_expression_fusion", value) || value.IsNull()) {
        return TenzzaFusionPolicy::AUTO;
    }
    return ParseTenzzaFusionPolicy(value.ToString());
}

TenzzaSchedulerPolicy GetTenzzaSchedulerPolicy(ClientContext &context) {
    return ResolveTenzzaSchedulerPolicy(context);
}

bool IsTenzzaProfileEnvEnabled() {
    const char *raw = std::getenv("TENZZA_PROFILE");
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    if (raw[0] == '1' && raw[1] == '\0') {
        return true;
    }
    const string lowered = StringUtil::Lower(string(raw));
    return lowered == "true" || lowered == "yes" || lowered == "on";
}

bool IsTenzzaProfileEnabled(ClientContext &context) {
    if (IsTenzzaProfileEnvEnabled()) {
        return true;
    }
    Value value;
    return context.TryGetCurrentSetting("tenzza_profile", value) && !value.IsNull() &&
           BooleanValue::Get(value);
}

bool IsTenzzaOfflineEnvEnabled() {
    const char *raw = std::getenv("TENZZA_OFFLINE");
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    if (raw[0] == '1' && raw[1] == '\0') {
        return true;
    }
    const string lowered = StringUtil::Lower(string(raw));
    return lowered == "true" || lowered == "yes" || lowered == "on";
}

bool IsTenzzaAutoDownloadEnabled(ClientContext &context) {
    if (IsTenzzaOfflineEnvEnabled()) {
        return false;
    }
    Value value;
    if (context.TryGetCurrentSetting("tenzza_auto_download", value) && !value.IsNull()) {
        return BooleanValue::Get(value);
    }
    return TENZZA_DEFAULT_AUTO_DOWNLOAD != 0;
}

ExecutionTier ResolveTenzzaEnvExecutionTier() {
    return ResolveEnvExecutionTier();
}

ExecutionTier ResolveTenzzaExecutionTier(const ClientContext &client) {
    bool caller_or_tls_tier1 = IsNativeTier1BaseThreadActive();
    if (!caller_or_tls_tier1 && client.registered_state) {
        auto hook_state =
            client.registered_state->Get<TenzzaClientContextState>("tenzza_optimizer_hook");
        if (hook_state && hook_state->IsCallerTier1BaseActive()) {
            caller_or_tls_tier1 = true;
        }
    }
    return ResolveClientExecutionTier(client, caller_or_tls_tier1);
}

void RegisterTenzzaExecutionOptions(DatabaseInstance &database) {
    auto &config = DBConfig::GetConfig(database);
    config.AddExtensionOption("tenzza_execution_mode",
                              "Whole-query engine: auto, duckdb, or gpu",
                              LogicalType::VARCHAR, Value("auto"), ValidateExecutionMode);
    config.AddExtensionOption("tenzza_required",
                              "Fail at prepare time when the complete query cannot run in Tenzza",
                              LogicalType::BOOLEAN, Value::BOOLEAN(false), ValidateRequired);
    config.AddExtensionOption("tenzza_device",
                              "Native execution device: auto, cpu, gpu, cuda:N, or gpu:N",
                              LogicalType::VARCHAR, Value("auto"), ValidateDevice);
    config.AddExtensionOption("tenzza_expression_fusion",
                              "Expression fusion policy: auto, on, or off",
                              LogicalType::VARCHAR, Value("auto"), ValidateFusionPolicy);
    config.AddExtensionOption("tenzza_scheduler",
                              "Dual-scheduler policy: auto, cpu, or gpu",
                              LogicalType::VARCHAR, Value("auto"), ValidateSchedulerPolicy);
    config.AddExtensionOption("tenzza_profile",
                              "Enable per-operator GPU execution profiling (EXPLAIN ANALYZE / JSON)",
                              LogicalType::BOOLEAN, Value::BOOLEAN(false), ValidateProfile);
    config.AddExtensionOption(
        "tenzza_auto_download",
        "Automatically download and verify the GPU compute engine on first eligible query",
        LogicalType::BOOLEAN, Value::BOOLEAN(TENZZA_DEFAULT_AUTO_DOWNLOAD != 0),
        ValidateAutoDownload);
}

} // namespace tenzza
} // namespace duckdb
