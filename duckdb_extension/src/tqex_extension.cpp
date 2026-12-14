#define DUCKDB_EXTENSION_MAIN

#include "tqex_planner_extension.hpp"
#include "tqex_execution_mode.hpp"
#include "tqex_plan_generator.hpp"
#include "tqex_optimizer_hook.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"
#include "runtime/tenzza_pin_functions.hpp"
#include "storage/vortex_table_function.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#ifdef TQEX_DUCKDB_EXTENSION_LOADER_API
#include "duckdb/main/extension/extension_loader.hpp"
#endif
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/planner.hpp"

#include <chrono>
#include <mutex>

#ifndef DUCKDB_AMALGAMATION
#include "duckdb/common/enums/optimizer_type.hpp"
#endif

namespace duckdb {

namespace {

struct TqexPlanFunctionData : public TableFunctionData {
	string query;
	bool enable_optimizer = true;
	bool finished = false;
	double duckdb_frontend_ms = 0;
	double tqex_convert_ms = 0;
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
		tqex::TqexInternalPlanningGuard internal_planning(tqex::GetOrCreateTqexState(context));
		PrepareConnection(context);
		unique_ptr<LogicalOperator> plan;
		try {
			Parser parser(context.GetParserOptions());
			parser.ParseQuery(query);
			if (parser.statements.size() != 1) {
				throw BinderException("get_tqex_plan_json expects exactly one SQL statement");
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

static unique_ptr<FunctionData> TqexPlanBind(ClientContext &context, TableFunctionBindInput &input,
                                             vector<LogicalType> &return_types, vector<string> &names) {
	if (input.inputs[0].IsNull()) {
		throw BinderException("get_tqex_plan_json cannot be called with a NULL SQL parameter");
	}

	auto result = make_uniq<TqexPlanFunctionData>();
	result->query = input.inputs[0].ToString();

	auto optimizer_param = input.named_parameters.find("enable_optimizer");
	if (optimizer_param != input.named_parameters.end()) {
		result->enable_optimizer = BooleanValue::Get(optimizer_param->second);
	} else {
		result->enable_optimizer = context.config.enable_optimizer;
	}

	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("tqex_plan_json");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("duckdb_frontend_ms");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("tqex_convert_ms");
	return std::move(result);
}

static void TqexPlanFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
	auto &data = data_p.bind_data->CastNoConst<TqexPlanFunctionData>();
	if (data.finished) {
		return;
	}

	output.SetCardinality(1);
	auto frontend_start = std::chrono::steady_clock::now();
	auto plan = data.ExtractPlan(context);
	auto frontend_end = std::chrono::steady_clock::now();
	data.duckdb_frontend_ms = std::chrono::duration<double, std::milli>(frontend_end - frontend_start).count();

	auto convert_start = std::chrono::steady_clock::now();
	auto serialized = tqex::TqexPlanGenerator::CreatePlanJson(*plan);
	auto convert_end = std::chrono::steady_clock::now();
	data.tqex_convert_ms = std::chrono::duration<double, std::milli>(convert_end - convert_start).count();
	output.SetValue(0, 0, serialized);
	output.SetValue(1, 0, Value::DOUBLE(data.duckdb_frontend_ms));
	output.SetValue(2, 0, Value::DOUBLE(data.tqex_convert_ms));

	data.finished = true;
}

static void RegisterTqexPlanFunctions(const Connection &con) {
	auto &catalog = Catalog::GetSystemCatalog(*con.context);
	TableFunction get_tqex_plan_json("get_tqex_plan_json", {LogicalType::VARCHAR}, TqexPlanFunction, TqexPlanBind);
	get_tqex_plan_json.named_parameters["enable_optimizer"] = LogicalType::BOOLEAN;
	CreateTableFunctionInfo info(get_tqex_plan_json);
	catalog.CreateTableFunction(*con.context, info);
}

} // namespace

static void LoadTqexPlanner(DatabaseInstance &database) {
    static std::mutex load_mu;
    std::lock_guard<std::mutex> lock(load_mu);
    if (DBConfig::GetConfig(database).options.set_variables.count("tqex_execution_mode") > 0) {
        return;
    }
    tqex::RegisterTqexExecutionOptions(database);
    Connection con(database);
    tqex::RegisterTqexOptimizerHook(con);
    con.BeginTransaction();
    RegisterTqexPlanFunctions(con);
    tqex::RegisterTqexHookStatusFunction(con);
    tqex::RegisterTqexStorageStatsFunction(con);
    tqex::RegisterTenzzaPinFunctions(con);
    tqex::RegisterReadVortexTableFunction(con);
    tqex::RegisterTzdbTableFunctions(con);
    con.Commit();
    // Keep extension LOAD fast and strictly lazy: initialize the GPU runtime on demand
    // on the first query that uses the GPU (opt-in eager warmup via BENCH_TQEX_EAGER_WARMUP=1).
    const char *eager_env = std::getenv("BENCH_TQEX_EAGER_WARMUP");
    if (eager_env && eager_env[0] == '1') {
        string warm_error;
        (void)tqex::NativeAggregateBackend::WarmFastScan(0, warm_error);
    }
}

#ifdef TQEX_DUCKDB_EXTENSION_LOADER_API
void TqexPlannerExtension::Load(ExtensionLoader &loader) {
    LoadTqexPlanner(loader.GetDatabaseInstance());
}
#else
void TqexPlannerExtension::Load(DuckDB &db) {
    LoadTqexPlanner(*db.instance);
}
#endif

std::string TqexPlannerExtension::Name() {
	return "tqex_planner";
}

} // namespace duckdb

extern "C" {

#ifdef TQEX_DUCKDB_EXTENSION_LOADER_API
DUCKDB_CPP_EXTENSION_ENTRY(tqex_planner, loader) {
	duckdb::LoadTqexPlanner(loader.GetDatabaseInstance());
}
#else
DUCKDB_EXTENSION_API void tqex_planner_init(duckdb::DatabaseInstance &db) {
	duckdb::DuckDB db_wrapper(db);
	db_wrapper.LoadExtension<duckdb::TqexPlannerExtension>();
}

DUCKDB_EXTENSION_API const char *tqex_planner_version() {
	return duckdb::DuckDB::LibraryVersion();
}
#endif
}

#ifndef DUCKDB_EXTENSION_MAIN
#error DUCKDB_EXTENSION_MAIN not defined
#endif
