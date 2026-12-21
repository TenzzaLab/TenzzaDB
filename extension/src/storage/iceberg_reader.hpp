#pragma once

#include "duckdb/main/connection.hpp"

namespace duckdb {
namespace tenzza {

void RegisterReadIcebergTableFunction(const Connection &con);

}
}
