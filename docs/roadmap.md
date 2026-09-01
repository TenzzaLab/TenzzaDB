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
- Required-native development coverage: ClickBench 1M 37/43 and TPC-H SF1 2/22 (Q6 and Q14), in both pure-GPU and hybrid modes with zero mismatch and zero fallback.
- LibTorch dispatcher kernels, streaming C ABI, and RTX 4090 tests.
- Device-resident INT32/INT64/VARCHAR group-key encoding with stable dense IDs across morsels. VARCHAR uses an exact base-257 LibTorch radix dictionary derived from the original TQEX TCR categories/inverse design; NULL and empty strings remain distinct.
- Exact 2–8 component tuple grouping with independent per-component NULL validity, resident dense IDs, late selected-window export, and old-TQEX-derived VARCHAR components. Current mixed and fixed-width SQL coverage includes ClickBench Q12, Q15, Q17, Q31–Q33, Q36, and Q41–Q43.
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
| ClickBench 1M | First complete 43-query correctness gate in both native modes |
| TPC-H SF1 | First complete 22-query correctness gate in both native modes |
| ClickBench 10M | Required native correctness and >=2x-vs-Python gate |
| TPC-H SF10 | Required native correctness, >=2x-vs-Python, and memory-pressure gate |

The gates are sequential. A query is debugged with focused unit/synthetic cases, then admitted to the 1M/SF1 full-query matrix. Only a fully green development matrix is promoted to cautious, batched 10M/SF10 runs. The project does not run ClickBench 100M or TPC-H above SF10.

## Performance gate

Benchmark identical SQL, data, hotness, and result materialization against DuckDB, ClickHouse, and Sirius. Reports must include native support/fallback counters and cannot combine partial DuckDB execution with TQEX timings.

The final C++/LibTorch/ATen acceptance gate is at least 2x versus legacy Python
TQEX at the maximum required scales: ClickBench 10M and TPC-H SF10. Pure GPU
and hybrid are reported separately under the same
SQL/data/device/hotness/result-materialization rules. A 1M or small-SF result is
only a development regression signal and cannot satisfy final acceptance. All
runs are capped at 8 CPU cores and each DuckDB connection is capped at 6 GB with an explicit spill directory. Both
the native and legacy Python runs must complete and match the oracle; OOM,
timeout, or extrapolated timings do not count as a 2x result.
