// SPDX-License-Identifier: Apache-2.0
#include "tqex_execution_mode.hpp"
#include "tqex/resident_column_page_cache.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "tqex_optimizer_hook.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"

namespace duckdb {
namespace tqex {

namespace {

void ValidateExecutionMode(ClientContext &context, SetScope scope, Value &parameter) {
    ParseTqexExecutionMode(parameter.ToString());
    GetOrCreateTqexState(context)->MarkHookOptIn();
}

void ValidateRequired(ClientContext &context, SetScope scope, Value &parameter) {
    GetOrCreateTqexState(context)->MarkHookOptIn();
}

void ValidateDevice(ClientContext &context, SetScope scope, Value &parameter) {
    NormalizeTqexDevice(parameter.ToString());
    GetOrCreateTqexState(context)->MarkHookOptIn();
}

void ValidateFusionPolicy(ClientContext &context, SetScope scope, Value &parameter) {
    ParseTqexFusionPolicy(parameter.ToString());
    GetOrCreateTqexState(context)->MarkHookOptIn();
}

void ValidateGroupedUpdatePolicy(ClientContext &context, SetScope scope,
                                 Value &parameter) {
    ParseTqexGroupedUpdatePolicy(parameter.ToString());
    GetOrCreateTqexState(context)->MarkHookOptIn();
}

void ValidateCudaGraphPolicy(ClientContext &context, SetScope scope,
                             Value &parameter) {
    ParseTqexCudaGraphPolicy(parameter.ToString());
    GetOrCreateTqexState(context)->MarkHookOptIn();
}

void ValidateStringDictionaryCachePolicy(ClientContext &context,
                                         SetScope scope,
                                         Value &parameter) {
    const auto policy =
        ParseResidentVarcharDictionaryPolicy(parameter.ToString());
    auto state = GetOrCreateTqexState(context);
    state->MarkHookOptIn();
    state->RecordResidentVarcharDictionaryPolicy(policy);
}

void ValidateResidentColumnPagePolicy(ClientContext &context,
                                      SetScope scope,
                                      Value &parameter) {
    const auto policy =
        ParseResidentColumnPagePolicy(parameter.ToString());
    auto state = GetOrCreateTqexState(context);
    state->MarkHookOptIn();
    state->RecordResidentColumnPagePolicy(policy);
}

} // namespace

TqexExecutionMode ParseTqexExecutionMode(const string &value) {
    const auto normalized = StringUtil::Lower(value);
    if (normalized == "duckdb") {
        return TqexExecutionMode::DUCKDB;
    }
    if (normalized == "tqex-gpu" || normalized == "gpu") {
        return TqexExecutionMode::TQEX_GPU;
    }
    if (normalized == "tqex-hybrid" || normalized == "hybrid") {
        return TqexExecutionMode::TQEX_HYBRID;
    }
    if (normalized == "auto") {
        return TqexExecutionMode::AUTO;
    }
    throw InvalidInputException(
        "invalid tqex_execution_mode '%s'; expected duckdb, auto, gpu (tqex-gpu), or hybrid (tqex-hybrid)",
        value);
}

const char *TqexExecutionModeName(TqexExecutionMode mode) {
    switch (mode) {
    case TqexExecutionMode::DUCKDB:
        return "duckdb";
    case TqexExecutionMode::TQEX_GPU:
        return "tqex-gpu";
    case TqexExecutionMode::TQEX_HYBRID:
        return "tqex-hybrid";
    case TqexExecutionMode::AUTO:
        return "auto";
    }
    throw InternalException("unknown TQEX execution mode");
}

TqexExecutionMode GetTqexExecutionMode(ClientContext &context) {
    Value value;
    if (!context.TryGetCurrentSetting("tqex_execution_mode", value) || value.IsNull()) {
        return TqexExecutionMode::AUTO;
    }
    return ParseTqexExecutionMode(value.ToString());
}

string NormalizeTqexDevice(const string &value) {
    const auto normalized = StringUtil::Lower(value);
    if (normalized == "auto" || normalized == "cpu") {
        return normalized;
    }
    if (!StringUtil::StartsWith(normalized, "cuda:")) {
        throw InvalidInputException("invalid tqex_device '%s'; expected auto, cpu, or cuda:N", value);
    }
    try {
        const auto parsed = std::stoll(normalized.substr(5));
        if (parsed < 0 || parsed > NumericLimits<int32_t>::Maximum()) {
            throw std::out_of_range("CUDA device index out of range");
        }
        return "cuda:" + std::to_string(parsed);
    } catch (const std::exception &exception) {
        throw InvalidInputException("invalid tqex_device '%s': %s", value, exception.what());
    }
}

string GetTqexDevice(ClientContext &context) {
    Value value;
    if (!context.TryGetCurrentSetting("tqex_device", value) || value.IsNull()) {
        return "auto";
    }
    return NormalizeTqexDevice(value.ToString());
}

bool IsTqexRequired(ClientContext &context) {
    Value value;
    return context.TryGetCurrentSetting("tqex_required", value) && !value.IsNull() &&
           BooleanValue::Get(value);
}

TqexFusionPolicy ParseTqexFusionPolicy(const string &value) {
    const auto normalized = StringUtil::Lower(value);
    if (normalized == "off") {
        return TqexFusionPolicy::OFF;
    }
    if (normalized == "auto") {
        return TqexFusionPolicy::AUTO;
    }
    if (normalized == "required") {
        return TqexFusionPolicy::REQUIRED;
    }
    throw InvalidInputException(
        "invalid tqex_expression_fusion '%s'; expected off, auto, or required", value);
}

const char *TqexFusionPolicyName(TqexFusionPolicy policy) {
    switch (policy) {
    case TqexFusionPolicy::OFF:
        return "off";
    case TqexFusionPolicy::AUTO:
        return "auto";
    case TqexFusionPolicy::REQUIRED:
        return "required";
    }
    throw InternalException("unknown TQEX expression fusion policy");
}

TqexFusionPolicy GetTqexFusionPolicy(ClientContext &context) {
    Value value;
    if (!context.TryGetCurrentSetting("tqex_expression_fusion", value) || value.IsNull()) {
        return TqexFusionPolicy::AUTO;
    }
    return ParseTqexFusionPolicy(value.ToString());
}

TqexFusionPolicy ParseTqexGroupedUpdatePolicy(const string &value) {
    const auto normalized = StringUtil::Lower(value);
    if (normalized == "off") {
        return TqexFusionPolicy::OFF;
    }
    if (normalized == "auto") {
        return TqexFusionPolicy::AUTO;
    }
    if (normalized == "required") {
        return TqexFusionPolicy::REQUIRED;
    }
    throw InvalidInputException(
        "invalid tqex_grouped_update_many '%s'; expected off, auto, or required",
        value);
}

TqexFusionPolicy GetTqexGroupedUpdatePolicy(ClientContext &context) {
    Value value;
    if (!context.TryGetCurrentSetting("tqex_grouped_update_many", value) ||
        value.IsNull()) {
        return TqexFusionPolicy::AUTO;
    }
    return ParseTqexGroupedUpdatePolicy(value.ToString());
}

TqexFusionPolicy ParseTqexCudaGraphPolicy(const string &value) {
    const auto normalized = StringUtil::Lower(value);
    if (normalized == "off") {
        return TqexFusionPolicy::OFF;
    }
    if (normalized == "auto") {
        return TqexFusionPolicy::AUTO;
    }
    if (normalized == "required") {
        return TqexFusionPolicy::REQUIRED;
    }
    throw InvalidInputException(
        "invalid tqex_cuda_graph '%s'; expected off, auto, or required",
        value);
}

TqexFusionPolicy GetTqexCudaGraphPolicy(ClientContext &context) {
    Value value;
    if (!context.TryGetCurrentSetting("tqex_cuda_graph", value) ||
        value.IsNull()) {
        return TqexFusionPolicy::AUTO;
    }
    return ParseTqexCudaGraphPolicy(value.ToString());
}

void RegisterTqexExecutionOptions(DatabaseInstance &database) {
    auto &config = DBConfig::GetConfig(database);
    config.AddExtensionOption("tqex_execution_mode",
                              "Whole-query engine: duckdb, tqex-gpu, tqex-hybrid, or auto",
                              LogicalType::VARCHAR, Value("auto"), ValidateExecutionMode);
    config.AddExtensionOption("tqex_required",
                              "Fail at prepare time when the complete query cannot run in TQEX",
                              LogicalType::BOOLEAN, Value::BOOLEAN(false), ValidateRequired);
    config.AddExtensionOption("tqex_device",
                              "Native device: auto, cpu, or cuda:N",
                              LogicalType::VARCHAR, Value("auto"), ValidateDevice);
    config.AddExtensionOption(
        "tqex_expression_fusion",
        "Fixed-width WHERE/SELECT fusion policy: off, auto, or required",
        LogicalType::VARCHAR, Value("auto"), ValidateFusionPolicy);
    config.AddExtensionOption(
        "tqex_grouped_update_many",
        "Compatible grouped COUNT/SUM/AVG batch-update policy: off, auto, or required",
        LogicalType::VARCHAR, Value("auto"), ValidateGroupedUpdatePolicy);
    config.AddExtensionOption(
        "tqex_cuda_graph",
        "Resident grouped Top-N CUDA Graph policy: off, auto, or required",
        LogicalType::VARCHAR, Value("auto"), ValidateCudaGraphPolicy);
    config.AddExtensionOption(
        "tqex_string_dictionary_cache",
        "Resident exact-binary VARCHAR dictionary cache policy: off, auto, or required",
        LogicalType::VARCHAR, Value("auto"),
        ValidateStringDictionaryCachePolicy);
    config.AddExtensionOption(
        "tqex_execution_cache",
        "Allow aggregate batches, join results and stage scans to be retained across executions",
        LogicalType::BOOLEAN, Value::BOOLEAN(true));
    config.AddExtensionOption(
        "tqex_resident_column_cache",
        "Resident immutable column page cache policy: off, gpu, or all",
        LogicalType::VARCHAR, Value("gpu"),
        ValidateResidentColumnPagePolicy);
}

} // namespace tqex
} // namespace duckdb
