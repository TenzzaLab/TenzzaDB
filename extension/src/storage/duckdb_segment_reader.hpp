// SPDX-License-Identifier: Apache-2.0
// Umbrella header for DuckDB 1.3.0 persistent segment readers (file view, fixed, VARCHAR).
// Strict -std=c++11; zero patches to third_party/duckdb; fail-closed on unsupported encodings.
#pragma once

#include "storage/duckdb_segment_file_view.hpp"
#include "storage/duckdb_segment_fixed_reader.hpp"
#include "storage/duckdb_segment_varchar_reader.hpp"
