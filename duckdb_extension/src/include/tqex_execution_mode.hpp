// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/common.hpp"

namespace duckdb {

class ClientContext;
class DatabaseInstance;

namespace tqex {

enum class TqexExecutionMode : uint8_t {
    DUCKDB,
    TQEX_GPU,
    TQEX_HYBRID,
    AUTO,
};

enum class TqexFusionPolicy : uint8_t {
    OFF,
    AUTO,
    REQUIRED,
};

TqexExecutionMode ParseTqexExecutionMode(const string &value);
const char *TqexExecutionModeName(TqexExecutionMode mode);
TqexExecutionMode GetTqexExecutionMode(ClientContext &context);
string NormalizeTqexDevice(const string &value);
string GetTqexDevice(ClientContext &context);
bool IsTqexRequired(ClientContext &context);
TqexFusionPolicy ParseTqexFusionPolicy(const string &value);
const char *TqexFusionPolicyName(TqexFusionPolicy policy);
TqexFusionPolicy GetTqexFusionPolicy(ClientContext &context);
TqexFusionPolicy ParseTqexGroupedUpdatePolicy(const string &value);
TqexFusionPolicy GetTqexGroupedUpdatePolicy(ClientContext &context);
TqexFusionPolicy ParseTqexCudaGraphPolicy(const string &value);
TqexFusionPolicy GetTqexCudaGraphPolicy(ClientContext &context);
void RegisterTqexExecutionOptions(DatabaseInstance &database);

} // namespace tqex
} // namespace duckdb
