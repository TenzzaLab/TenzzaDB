// SPDX-License-Identifier: Apache-2.0
#define DUCKDB_EXTENSION_MAIN

#include "tenzza_extension.hpp"
#include "tenzza_execution_mode.hpp"
#include "tenzza_optimizer_hook.hpp"
#include "abi/engine_installer.hpp"
#include "abi/engine_loader.hpp"
#include "abi/native_backend.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "common/config_flags.hpp"
#include "abi/explain_analyze.hpp"
#include "executor/physical_gpu_fragment.hpp"
#include "tenzza_primitives_api.h"
#include "storage/tenzza_pin_functions.hpp"
#include "planner/plan_json_serializer.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/iceberg_reader.hpp"
#include "executor/ops_m6_longtail.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/vortex_table_function.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#ifdef TENZZA_DUCKDB_EXTENSION_LOADER_API
#include "duckdb/main/extension/extension_loader.hpp"
#endif
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/planner.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>

#ifndef DUCKDB_AMALGAMATION
#include "duckdb/common/enums/optimizer_type.hpp"
#endif

namespace duckdb {

namespace {

struct TenzzaPlanFunctionData : public TableFunctionData {
	string query;
	bool enable_optimizer = true;
	bool finished = false;
	double duckdb_frontend_ms = 0;
	double tenzza_convert_ms = 0;
	ClientConfig original_config;
	set<OptimizerType> original_disabled_optimizers;

	void PrepareConnection(ClientContext &context) {
		original_config = context.config;
		original_disabled_optimizers = DBConfig::GetConfig(context).options.disabled_optimizers;

		context.config.enable_optimizer = enable_optimizer;

		auto disabled_optimizers = DBConfig::GetConfig(context).options.disabled_optimizers;
		disabled_optimizers.insert(OptimizerType::IN_CLAUSE);
		disabled_optimizers.insert(OptimizerType::COMPRESSED_MATERIALIZATION);
		DBConfig::GetConfig(context).options.disabled_optimizers = disabled_optimizers;
	}

	void CleanupConnection(ClientContext &context) const {
		DBConfig::GetConfig(context).options.disabled_optimizers = original_disabled_optimizers;
		context.config = original_config;
	}

	unique_ptr<LogicalOperator> ExtractPlan(ClientContext &context) {
		tenzza::TenzzaInternalPlanningGuard internal_planning(tenzza::GetOrCreateTenzzaState(context));
		PrepareConnection(context);
		unique_ptr<LogicalOperator> plan;
		try {
			Parser parser(context.GetParserOptions());
			parser.ParseQuery(query);
			if (parser.statements.size() != 1) {
				throw BinderException("tenzza_plan_json expects exactly one SQL statement");
			}

			Planner planner(context);
			planner.CreatePlan(std::move(parser.statements[0]));
			D_ASSERT(planner.plan);

			plan = std::move(planner.plan);
			if (context.config.enable_optimizer) {
				Optimizer optimizer(*planner.binder, context);
				plan = optimizer.Optimize(std::move(plan));
			}

			plan->ResolveOperatorTypes();
			ColumnBindingResolver resolver;
			ColumnBindingResolver::Verify(*plan);
			resolver.VisitOperator(*plan);
		} catch (...) {
			CleanupConnection(context);
			throw;
		}
		CleanupConnection(context);
		return plan;
	}
};

static unique_ptr<FunctionData> TenzzaPlanBind(ClientContext &context, TableFunctionBindInput &input,
                                               vector<LogicalType> &return_types, vector<string> &names) {
	if (input.inputs[0].IsNull()) {
		throw BinderException("tenzza_plan_json cannot be called with a NULL SQL parameter");
	}

	auto result = make_uniq<TenzzaPlanFunctionData>();
	result->query = input.inputs[0].ToString();

	auto optimizer_param = input.named_parameters.find("enable_optimizer");
	if (optimizer_param != input.named_parameters.end()) {
		result->enable_optimizer = BooleanValue::Get(optimizer_param->second);
	} else {
		result->enable_optimizer = context.config.enable_optimizer;
	}

	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("plan_json");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("duckdb_frontend_ms");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("tenzza_convert_ms");
	return std::move(result);
}

static void TenzzaPlanFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
	auto &data = data_p.bind_data->CastNoConst<TenzzaPlanFunctionData>();
	if (data.finished) {
		return;
	}

	output.SetCardinality(1);
	auto frontend_start = std::chrono::steady_clock::now();
	auto plan = data.ExtractPlan(context);
	auto frontend_end = std::chrono::steady_clock::now();
	data.duckdb_frontend_ms = std::chrono::duration<double, std::milli>(frontend_end - frontend_start).count();

	auto convert_start = std::chrono::steady_clock::now();
	auto serialized = tenzza::PlanJsonSerializer::CreatePlanJson(*plan);
	auto convert_end = std::chrono::steady_clock::now();
	data.tenzza_convert_ms = std::chrono::duration<double, std::milli>(convert_end - convert_start).count();
	output.SetValue(0, 0, serialized);
	output.SetValue(1, 0, Value::DOUBLE(data.duckdb_frontend_ms));
	output.SetValue(2, 0, Value::DOUBLE(data.tenzza_convert_ms));

	data.finished = true;
}

static void RegisterTenzzaPlanFunctions(const Connection &con) {
	auto &catalog = Catalog::GetSystemCatalog(*con.context);
	TableFunction tenzza_plan_json("tenzza_plan_json", {LogicalType::VARCHAR}, TenzzaPlanFunction, TenzzaPlanBind);
	tenzza_plan_json.named_parameters["enable_optimizer"] = LogicalType::BOOLEAN;
	CreateTableFunctionInfo info(tenzza_plan_json);
	catalog.CreateTableFunction(*con.context, info);
}

static void ValidateMorselRows(ClientContext &context, SetScope scope, Value &parameter) {
	(void)context;
	(void)scope;
	if (!parameter.IsNull() && parameter.GetValue<int64_t>() < 0LL) {
		throw InvalidInputException("tenzza_morsel_rows must be >= 0 (0 = auto)");
	}
}

static void ValidateDisableSpecializations(ClientContext &context, SetScope scope, Value &parameter) {
	(void)context;
	(void)scope;
	(void)parameter;
}

static void ValidateDisableRule(ClientContext &context, SetScope scope, Value &parameter) {
	(void)context;
	(void)scope;
	const std::string raw = parameter.IsNull() ? std::string() : parameter.ToString();
	std::vector<std::string> parsed;
	tenzza::ParseAndValidateDisabledRules(raw, parsed);
	const std::string canonical = tenzza::FormatCanonicalDisabledRules(parsed);
	if (parameter.IsNull() || raw != canonical) {
		parameter = Value(canonical);
	}
}

static void ValidateVerifyPlanInvariants(ClientContext &context, SetScope scope, Value &parameter) {
	(void)context;
	(void)scope;
	(void)parameter;
}

struct TenzzaAdmissionStatsBindData : public TableFunctionData {
	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<TenzzaAdmissionStatsBindData>();
	}
	bool Equals(const FunctionData & /*other*/) const override {
		return true;
	}
};

struct TenzzaAdmissionStatsGlobalState : public GlobalTableFunctionState {
	bool finished = false;
};

static unique_ptr<FunctionData> TenzzaAdmissionStatsBind(ClientContext & /*context*/,
                                                         TableFunctionBindInput & /*input*/,
                                                         vector<LogicalType> &return_types,
                                                         vector<string> &names) {
	// Exact 8-column TenzzaAdmissionStats schema.
	return_types = {
	    LogicalType::UBIGINT,
	    LogicalType::UBIGINT,
	    LogicalType::UBIGINT,
	    LogicalType::UBIGINT,
	    LogicalType::UBIGINT,
	    LogicalType::UBIGINT,
	    LogicalType::UBIGINT,
	    LogicalType::UBIGINT,
	};
	names = {
	    "fast_lane_admitted",
	    "heavy_lane_admitted",
	    "morsel_spill_admitted",
	    "queued_waiters",
	    "total_wait_events",
	    "cancelled_while_waiting",
	    "active_grants",
	    "reserved_vram_bytes",
	};
	return make_uniq<TenzzaAdmissionStatsBindData>();
}

static unique_ptr<GlobalTableFunctionState> TenzzaAdmissionStatsInit(
    ClientContext & /*context*/, TableFunctionInitInput & /*input*/) {
	return make_uniq<TenzzaAdmissionStatsGlobalState>();
}

static void TenzzaAdmissionStatsFunction(ClientContext & /*context*/, TableFunctionInput &input,
                                         DataChunk &output) {
	auto &gstate = input.global_state->Cast<TenzzaAdmissionStatsGlobalState>();
	if (gstate.finished) {
		return;
	}
	TenzzaAdmissionStats st;
	std::memset(&st, 0, sizeof(st));
	// Strictly observer-safe: never triggers dlopen when libtenzza_engine is not yet loaded.
	const bool any_loaded = tenzza::NativeEngineBackend::IsEngineLoadedNow() ||
	                        tenzza::IsPrimitivesEngineLoadedNow() ||
	                        tenzza::IsAnalyticalEngineLoadedNow();
	if (any_loaded) {
		const tenzza::PrimitivesApiTable &papi = tenzza::GetPrimitivesApi();
		if (papi.admission_stats != nullptr) {
			(void)papi.admission_stats(0, &st);
		}
	}
	output.SetCardinality(1);
	output.SetValue(0, 0, Value::UBIGINT(st.fast_lane_admitted));
	output.SetValue(1, 0, Value::UBIGINT(st.heavy_lane_admitted));
	output.SetValue(2, 0, Value::UBIGINT(st.morsel_spill_admitted));
	output.SetValue(3, 0, Value::UBIGINT(st.queued_waiters));
	output.SetValue(4, 0, Value::UBIGINT(st.total_wait_events));
	output.SetValue(5, 0, Value::UBIGINT(st.cancelled_while_waiting));
	output.SetValue(6, 0, Value::UBIGINT(st.active_grants));
	output.SetValue(7, 0, Value::UBIGINT(st.reserved_vram_bytes));
	gstate.finished = true;
}

static void RegisterTenzzaAdmissionStatsFunction(const Connection &con) {
	auto &catalog = Catalog::GetSystemCatalog(*con.context);
	TableFunction fn("tenzza_admission_stats", {}, TenzzaAdmissionStatsFunction,
	                 TenzzaAdmissionStatsBind, TenzzaAdmissionStatsInit);
	CreateTableFunctionInfo info(fn);
	catalog.CreateTableFunction(*con.context, info);
}

} // namespace

static void LoadTenzza(DatabaseInstance &database) {
    static std::mutex load_mu;
    std::lock_guard<std::mutex> lock(load_mu);
    tenzza::RegisterDefaultPhysicalFragmentFactory();
    if (DBConfig::GetConfig(database).options.set_variables.count("tenzza_execution_mode") > 0) {
        return;
    }
    tenzza::RegisterTenzzaExecutionOptions(database);
    DBConfig::GetConfig(database).AddExtensionOption(
        "tenzza_morsel_rows",
        "Morsel row batch size for streaming GPU execution (0 = auto/adaptive resident fast path)",
        LogicalType::BIGINT, Value::BIGINT(0), ValidateMorselRows);
    DBConfig::GetConfig(database).AddExtensionOption(
        "tenzza_disable_specializations",
        "Bypass Tier-2 specializations and force Tier-1 general GPU execution (AC-M4.5)",
        LogicalType::BOOLEAN, Value::BOOLEAN(false), ValidateDisableSpecializations);
    DBConfig::GetConfig(database).AddExtensionOption(
        "tenzza_disable_rule",
        "Comma-separated list of Tenzza optimizer/planner rule names to disable (empty = all enabled)",
        LogicalType::VARCHAR, Value(""), ValidateDisableRule);
    DBConfig::GetConfig(database).AddExtensionOption(
        "tenzza_verify_plan_invariants",
        "Enable strict logical/physical plan invariant verification after each optimizer rule",
        LogicalType::BOOLEAN, Value::BOOLEAN(false), ValidateVerifyPlanInvariants);
    Connection con(database);
    tenzza::TenzzaInternalPlanningGuard internal_planning(
        tenzza::GetOrCreateTenzzaState(*con.context));
    con.BeginTransaction();
    RegisterTenzzaPlanFunctions(con);
    tenzza::RegisterTenzzaStatusFunction(con);
    tenzza::RegisterTenzzaEngineInstallerFunctions(con);
    tenzza::RegisterTenzzaSchedulerStatsFunction(con);
    tenzza::RegisterTenzzaStorageStatsFunction(con);
    tenzza::RegisterTenzzaExplainAnalyzeFunctions(con);
    RegisterTenzzaAdmissionStatsFunction(con);
    tenzza::RegisterTenzzaPinFunctions(con);
    tenzza::RegisterReadVortexTableFunction(con);
    tenzza::RegisterTzdbTableFunctions(con);
    tenzza::RegisterReadIcebergTableFunction(con);
    tenzza::RegisterM6LongTailFunctions(con);
    con.Commit();
    // Register OptimizerExtension last under internal planning guard so all options and
    // catalog table functions are visible before any user connection activates the hook.
    tenzza::RegisterTenzzaOptimizerHook(con);
    // Keep extension LOAD fast and strictly lazy: initialize the GPU runtime on demand
    // on the first query that uses the GPU (opt-in eager warmup via BENCH_TENZZA_EAGER_WARMUP=1).
    const char *eager_env = std::getenv("BENCH_TENZZA_EAGER_WARMUP");
    if (eager_env && eager_env[0] == '1') {
        string warm_error;
        (void)tenzza::NativeEngineBackend::WarmFastScan(0, warm_error);
    }
}

#ifndef TENZZA_EXTENSION_NAME_IDENT
#define TENZZA_EXTENSION_NAME_IDENT tenzza
#endif
#ifndef TENZZA_EXTENSION_NAME_STR
#define TENZZA_EXTENSION_NAME_STR "tenzza"
#endif

#define TENZZA_CAT2(a, b) a##b
#define TENZZA_CAT(a, b) TENZZA_CAT2(a, b)
#define TENZZA_CPP_EXTENSION_ENTRY_IMPL(name, loader) DUCKDB_CPP_EXTENSION_ENTRY(name, loader)
#define TENZZA_CPP_EXTENSION_ENTRY(name, loader) TENZZA_CPP_EXTENSION_ENTRY_IMPL(name, loader)

#ifdef TENZZA_DUCKDB_EXTENSION_LOADER_API
void TenzzaExtension::Load(ExtensionLoader &loader) {
    LoadTenzza(loader.GetDatabaseInstance());
}
#else
void TenzzaExtension::Load(DuckDB &db) {
    LoadTenzza(*db.instance);
}
#endif

std::string TenzzaExtension::Name() {
	return TENZZA_EXTENSION_NAME_STR;
}

} // namespace duckdb

extern "C" {

#ifdef TENZZA_DUCKDB_EXTENSION_LOADER_API
TENZZA_CPP_EXTENSION_ENTRY(TENZZA_EXTENSION_NAME_IDENT, loader) {
	duckdb::LoadTenzza(loader.GetDatabaseInstance());
}
#else
DUCKDB_EXTENSION_API void TENZZA_CAT(TENZZA_EXTENSION_NAME_IDENT, _init)(duckdb::DatabaseInstance &db) {
	duckdb::DuckDB db_wrapper(db);
	db_wrapper.LoadExtension<duckdb::TenzzaExtension>();
}

DUCKDB_EXTENSION_API const char *TENZZA_CAT(TENZZA_EXTENSION_NAME_IDENT, _version)() {
	return duckdb::DuckDB::LibraryVersion();
}
#endif
}

#ifndef DUCKDB_EXTENSION_MAIN
#error DUCKDB_EXTENSION_MAIN not defined
#endif
