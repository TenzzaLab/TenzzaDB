# Changelog

All notable project changes will be documented here. The current package version is a development snapshot; the project has not published a stable release or Git tag yet.

## Unreleased

- Replaced the per-morsel full-domain `argsort` in native numeric group discovery with a
  `searchsorted` prefix-sum splice and ascending-value dense ids, and raised the grouped numeric
  morsel target to 4M rows. Full-scale ClickBench Q16 (`GROUP BY UserID`) moves from 0.788x to
  1.194x against DuckDB; the report is `docs/benchmarks/2026-11-06-clickbench-near-1x-grouping.md`.
- Staged VARCHAR scan columns with one sized copy instead of a per-row `vector::insert`, and kept
  selective numeric-key grouping on the serial scan schedule when a pushed numeric predicate leaves
  few rows. Q8 improves from 0.100x to 0.227x and Q43 crosses 1x, without changing the 11/43
  DuckDB 2x gate count.
- Added SQL-first DuckDB execution modes and required-native support reporting.
- Added the first childless whole-query TQEX execution root for constant and empty-result plans.
- Added canonical ClickBench verification and TPC-H dbgen/query harnesses.
- Added a typed, validated native stage graph and the first childless SF1 CPU scan/join/group/order proof through canonical TPC-H Q12.
- Added LibTorch dispatcher primitives and a streaming native C ABI.
- Added English-first project documentation and Apache-2.0 licensing.
- Completed the ClickBench 1M required-native development matrix in pure-GPU and hybrid modes.
- Answer unfiltered ungrouped `MIN`/`MAX` from storage statistics only when every row group is
  exact, so deletes can no longer leak stale counts or bounds into query results.
- Extended the dense filtered resident replay input from the multi-key COUNT window to the single-key
  COUNT window, including resident string predicates, and taught native batch compaction to project
  dictionary code-only VARCHAR sidecars instead of rejecting them as invalid raw pages. ClickBench 1M
  warm PASS moves from 17/43 to 25/43 on the same build with no oracle or fallback regressions.
- Relaxed the grouped-DISTINCT window admission so SUM/AVG carriers accept INT64 as well as INT32
  (the native grouped Top-N v2 kernel already supported both), and derived per-type declared
  accumulation bounds so oversized data declines the pipeline instead of overflowing. ClickBench
  integer columns are BIGINT, so Q10 previously never reached `GROUPED_DISTINCT_WINDOW_REPLAY`; it now
  drops from 17-21 ms to 2-4 ms and passes both gates with exact oracle rows.
- Admitted ungrouped `COUNT(DISTINCT)` to the pristine prepared-ungrouped program. The shape getter
  previously rejected `TQEX_AGGREGATE_KIND_COUNT_DISTINCT` outright, so Q5 re-ran its distinct reduction on
  the general path on every replay. The kernel now freezes the count at prepare time (the reduction length
  is data dependent, so it can never live in a captured replay body) and requires `PRISTINE_ONLY`, so a
  mutable selection declines instead of publishing a stale value. ClickBench Q5 `COUNT(DISTINCT UserID)`
  drops from 3.8-9.3 ms to 0.8-1.5 ms and passes both gates (2.03-3.92x legacy, 6.57-7.81x DuckDB); a
  per-query admission A/B over all 43 queries shows only Q5 changes, with an identical result digest.
