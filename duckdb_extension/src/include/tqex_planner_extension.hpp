#pragma once

#include "duckdb.hpp"

namespace duckdb {

class TqexPlannerExtension : public Extension {
public:
#ifdef TQEX_DUCKDB_EXTENSION_LOADER_API
	void Load(ExtensionLoader &loader) override;
#else
	void Load(DuckDB &db) override;
#endif
	std::string Name() override;
};

} // namespace duckdb
