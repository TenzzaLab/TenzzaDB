// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb.hpp"

namespace duckdb {

class TenzzaExtension : public Extension {
public:
#ifdef TENZZA_DUCKDB_EXTENSION_LOADER_API
	void Load(ExtensionLoader &loader) override;
#else
	void Load(DuckDB &db) override;
#endif
	std::string Name() override;
};

} // namespace duckdb
