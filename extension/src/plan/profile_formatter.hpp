// SPDX-License-Identifier: Apache-2.0
// Pure GPU EXPLAIN ANALYZE profile snapshot formatters (JSON, hierarchical UTF-8
// tree report, and compact summary). Strict -std=c++11.
// SC-12 pure plan/ leaf: includes ONLY common/telemetry_and_profile.hpp + STL
// (ZERO executor/, optimizer/, or planner/ includes).
#pragma once

#include "common/telemetry_and_profile.hpp"

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

// Appends a JSON-escaped, double-quoted string literal to `out`.
void AppendJsonEscaped(std::string &out, const std::string &raw);

// Splits a comma-separated list of disabled optimizer rules into trimmed tokens.
std::vector<std::string> SplitDisabledRulesCsv(const std::string &csv);

// Appends a serialized AqeTriggerRecord JSON object to `out`.
void AppendAqeTriggerJson(std::string &out, const AqeTriggerRecord &tr);

// Recursively renders one profiler tree node and its children into `oss`.
void RenderProfileTreeNode(const std::vector<TenzzaProfilerNodeRecord> &nodes,
                           const std::unordered_map<uint32_t, std::vector<size_t>> &children_map,
                           size_t idx, const std::string &prefix, bool is_last,
                           bool is_root, bool compact, std::ostringstream &oss);

// Formats a structured profile snapshot as AC-M2.3 + white-box telemetry JSON.
std::string FormatGpuProfileJson(const GpuProfileSnapshot &snapshot);

// Formats a structured profile snapshot as a hierarchical UTF-8 operator tree report.
std::string FormatGpuProfileText(const GpuProfileSnapshot &snapshot);

// Formats a concise GPU operator tree summary suitable for DuckDB EXPLAIN ANALYZE ParamsToString.
std::string FormatGpuProfileCompactSummary(const GpuProfileSnapshot &snapshot);

// Returns a valid empty JSON profile document when no query has been profiled yet.
std::string EmptyGpuProfileJson();

} // namespace tenzza
} // namespace duckdb
