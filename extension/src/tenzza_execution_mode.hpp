// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/config_flags.hpp"
#include "duckdb/common/common.hpp"

namespace duckdb {

class ClientContext;
class DatabaseInstance;

namespace tenzza {

enum class TenzzaExecutionMode : uint8_t {
    DUCKDB,
    GPU,
    AUTO,
};

enum class TenzzaFusionPolicy : uint8_t {
    OFF,
    AUTO,
    ON,
};

TenzzaExecutionMode ParseTenzzaExecutionMode(const string &value);
const char *TenzzaExecutionModeName(TenzzaExecutionMode mode);
TenzzaExecutionMode GetTenzzaExecutionMode(ClientContext &context);
string NormalizeTenzzaDevice(const string &value);
string GetTenzzaDevice(ClientContext &context);
bool IsTenzzaRequired(ClientContext &context);
TenzzaFusionPolicy ParseTenzzaFusionPolicy(const string &value);
const char *TenzzaFusionPolicyName(TenzzaFusionPolicy policy);
TenzzaFusionPolicy GetTenzzaFusionPolicy(ClientContext &context);
TenzzaSchedulerPolicy GetTenzzaSchedulerPolicy(ClientContext &context);
bool IsTenzzaProfileEnvEnabled();
bool IsTenzzaProfileEnabled(ClientContext &context);
bool IsTenzzaOfflineEnvEnabled();
bool IsTenzzaAutoDownloadEnabled(ClientContext &context);
ExecutionTier ResolveTenzzaEnvExecutionTier();
ExecutionTier ResolveTenzzaExecutionTier(const ClientContext &client);
void RegisterTenzzaExecutionOptions(DatabaseInstance &database);

} // namespace tenzza
} // namespace duckdb
