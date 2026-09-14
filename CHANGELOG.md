# Changelog

All notable project changes will be documented here. The current package version is a development snapshot; the project has not published a stable release or Git tag yet.

## Unreleased

- Added SQL-first DuckDB execution modes and required-native support reporting.
- Added the first childless whole-query TQEX execution root for constant and empty-result plans.
- Added canonical ClickBench verification and TPC-H dbgen/query harnesses.
- Added a typed, validated native stage graph and the first childless SF1 CPU scan/join/group/order proof through canonical TPC-H Q12.
- Added LibTorch dispatcher primitives and a streaming native C ABI.
- Added English-first project documentation and Apache-2.0 licensing.
- Completed the ClickBench 1M required-native development matrix in pure-GPU and hybrid modes.
- Answer unfiltered ungrouped `MIN`/`MAX` from storage statistics only when every row group is
  exact, so deletes can no longer leak stale counts or bounds into query results.
