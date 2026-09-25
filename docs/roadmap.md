# Roadmap

The completion target is 65 canonical SQL queries—ClickBench 43 plus TPC-H 22—running with zero DuckDB fallback in both TQEX modes.

## Completed foundation

- SQL CLI/API and connection-local whole-query modes.
- Required-native prepare-time errors and stable support reporting.
- Childless `PhysicalTqexExecution` for constant and empty-result plans.
- Generic LibTorch multi-aggregate C ABI and childless hybrid scan/aggregate plans for `COUNT`, `SUM`, `MIN`, `MAX`, and `AVG`.
- Resident `NativeBatch` admission plus ATen fixed-width comparison/IN/null filters, reused by downstream aggregation without a second H2D copy.
- Removal of the child-driven AVG splice; public modes are whole-query exclusive.
- ClickBench 1M oracle: 43/43 PASS through the legacy Python migration path.
- Canonical TPC-H dbgen/query harness: 22/22 DuckDB baseline PASS.
- Required-native correctness coverage: ClickBench 1M 43/43 and TPC-H SF1 Q1–Q22, in both pure-GPU and hybrid modes with zero mismatch and zero fallback. The TPC-H evidence includes one full single-connection all-22 run per mode; no SF1 correctness queries remain.
- LibTorch dispatcher kernels, streaming C ABI, and RTX 4090 tests.
- Device-resident INT32/INT64/VARCHAR group-key encoding with stable dense IDs across morsels. VARCHAR uses an exact base-257 LibTorch radix dictionary derived from the original TQEX TCR categories/inverse design; NULL and empty strings remain distinct.
- Exact 2–8 component tuple grouping with independent per-component NULL validity, resident dense IDs, late selected-window export, and old-TQEX-derived VARCHAR components. Current mixed and fixed-width SQL coverage includes ClickBench Q12, Q15, Q17, Q31–Q33, Q36, and Q41–Q43.
- Exact INT64-carrier DECIMAL add/subtract/multiply expressions plus bounded full-order composite grouping; this is the generic Q1 path, not a query-ID specialization.
- Bounded persistent numeric hash join with resident post-join string/expression filtering and exact DECIMAL aggregation. Q14 now uses it instead of the legacy per-hash-group join and supports bounded joined-result replay; Q19 uses the generic streaming predicate path with duplicate/NULL semantics.
- A validated stage-graph slice now composes filtered scan, persistent hash build/probe, resident boolean/expression evaluation, exact VARCHAR grouping, grouped SUM, final ordering, and projection; canonical Q12 is its first SF1 CPU proof, not a query-ID specialization.
- Build-output SEMI stages now accumulate exact matched-build bitmaps across streamed probe morsels and project bounded resident windows; canonical Q4 is the first SF1 CPU EXISTS proof and preserves duplicate-build/duplicate-probe/NULL semantics.
- Generic chained multi-hash stage graphs now cover canonical Q3 and Q10 at SF1, including composite mixed-type grouping, exact DECIMAL(38) aggregation, and the hidden minimum-date state needed for Q3's SQL tie order.
- Apache-2.0 and English-first repository documentation baseline.

## Native operator migration

1. TQEX-owned DuckDB-native/Parquet scan adapters.
2. Typed expressions, filter, and projection.
3. Extend the ungrouped aggregate slice to expressions, decimal, distinct, then grouped aggregation.
4. Order, top-N, limit, offset, and result streaming.
5. Inner/left/semi/anti/mark/delim/nested-loop joins.
6. CTE and correlated-subquery execution state.
7. Retire the Python plan executor after 65-query parity.

## Runtime modes

- Pure GPU: every relational operator has a CUDA implementation; bounded out-of-core scans prevent VRAM-sized assumptions.
- Hybrid: native CPU/GPU fragment placement, bounded exchanges, pinned buffers, stream/event dependencies, late materialization, and admission control.
- Auto: choose an entire engine before execution; never splice DuckDB and TQEX operators.

## Scale gates

| Gate | Purpose |
|---|---|
| ClickBench 1M | Current 43-query correctness and dual-baseline >=2x acceptance gate in both native modes |
| TPC-H SF1 | Current 22-query correctness and dual-baseline >=2x acceptance gate in both native modes |
| ClickBench 10M | Deferred optional scaling evidence after 1M acceptance |
| TPC-H SF10 | Deferred optional scaling and memory-pressure evidence after SF1 acceptance |

Queries are debugged with focused unit/synthetic cases and then admitted to the 1M/SF1 full-query matrix. Larger 10M/SF10 runs may follow in cautious batches, but they are not required for the current release and cannot replace missing 1M/SF1 evidence. The known-unsafe all-query ClickBench 100M verifier remains out of scope.

## Performance gate

Benchmark identical SQL, data, warm-ups, timed runs, hotness, and result materialization against the master-era Python TQEX adapter and a separately timed DuckDB CPU runner. DuckDB oracle execution is independent and cannot be reused as a zero-cost timing sample. External ClickHouse and Sirius comparisons remain useful follow-up evidence, but they do not replace either required baseline. Reports must include native support/fallback counters and cannot combine partial DuckDB execution with TQEX timings.

The C++/LibTorch/ATen acceptance datasets are ClickBench 1M and TPC-H SF1.
Pure GPU and hybrid are reported separately. Every one of the 43 or 22 queries
must be at least 2x faster than both required baselines; an aggregate mean or a
fast subset cannot hide a slow, unsupported, mismatched, OOM, or timed-out
query. All runs are capped at 8 CPU cores, and every DuckDB connection is
capped at 6 GB with an explicit spill directory. Current acceptance is not yet
complete. The [2026-09-24 refresh](benchmarks/2026-09-24-remote-baseline.md)
records full dual-mode ClickBench 1M and TPC-H SF1 correctness and timings.
ClickBench still misses the per-query dual-baseline 2x gate; the
[CASE COUNT optimization report](benchmarks/2026-09-24-clickbench-case-count.md)
separates controlled implementation improvements from full-matrix gate counts.
TPC-H remains below the DuckDB gate on most queries, and its pinned Python
baseline reports `BASELINE_UNSUPPORTED` because it has no canonical TPC-H SQL
runner. Current optimization work prioritizes ClickBench.
