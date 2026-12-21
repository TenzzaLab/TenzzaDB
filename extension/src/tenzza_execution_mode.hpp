// SPDX-License-Identifier: Apache-2.0
#pragma once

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
bool IsTenzzaProfileEnvEnabled();
bool IsTenzzaProfileEnabled(ClientContext &context);
bool IsTenzzaSpecializationsDisabledEnv();
bool IsTenzzaSpecializationsDisabled(const ClientContext &client);
void RegisterTenzzaExecutionOptions(DatabaseInstance &database);

} // namespace tenzza
} // namespace duckdb
