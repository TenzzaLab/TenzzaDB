# TQEX Documentation

The top-level [README](../README.md) is the authoritative product overview and shortest path to a working SQL query. Use this page to find the detailed guide for your task.

## Use TQEX

| Goal | Guide |
|---|---|
| Build the repository and run the first SQL query | [Quickstart](../README.md#quickstart) |
| Use the CLI, Python API, modes, devices, and status fields | [SQL interface](sql-interface.md) |
| Understand a native-plan rejection or runtime failure | [Troubleshooting](troubleshooting.md) |
| See verified correctness and performance status | [Benchmark methodology and results](benchmarks.md) |

TQEX accepts SQL. Query IDs are benchmark selectors, not a separate production API.

## Understand the engine

- [Architecture](architecture.md) explains whole-query ownership, DuckDB frontend integration, immutable native plans, childless physical execution, and the current/target CPU-GPU runtime boundary.
- [Roadmap](roadmap.md) records the remaining native runtime and all-query performance milestones.
- [Source layout](../src/README.md) maps the migration-era Python engine retained under `src/`.

The shortest source path through a native query is:

```text
tqex/connection.py
  -> duckdb_extension/src/tqex_optimizer_hook.cpp
  -> duckdb_extension/src/tqex/native_plan.cpp
  -> duckdb_extension/src/tqex/native_stage_graph.cpp
  -> duckdb_extension/src/tqex/physical_tqex_execution.cpp
  -> native/include/ + native/src/
```

## Develop and contribute

- [Contributing](../CONTRIBUTING.md) covers setup, component ownership, the native operator workflow, tests, profiling, evidence, and data safety.
- [Repository guidelines](../AGENTS.md) contain concise constraints for coding agents working in this checkout.
- [Implementation notes](implementation-notes/) retain focused, dated engineering evidence that is still useful after a change lands.

For an operator change, begin with its generic DuckDB plan shape, define or reuse a device-neutral C ABI, implement the hot path with LibTorch/ATen tensor semantics, add the matching C API test, then prove required-native end-to-end correctness before profiling. Avoid query-ID and SQL-text specialization.

## Workloads and performance

- [Benchmark methodology](benchmarks.md) defines timing ownership, independent baselines, residency, resource limits, failure rules, and the full-query acceptance gate.
- [`benchmarks/`](benchmarks/) contains dated human-readable and machine-readable evidence. A focused result never substitutes for the complete ClickBench 43-query or TPC-H 22-query report.
- `test_workloads/TPCH/` is the historical ClickBench path and also hosts native C API/integration tests.
- `test_workloads/tpch/` is the canonical TPC-H path.

The current acceptance datasets are ClickBench 1M and TPC-H SF1, separately in pure-GPU and hybrid modes, with at most 8 CPU cores and a 6 GB limit for every DuckDB connection. ClickBench 10M and TPC-H SF10 are deferred scaling studies.

## Project and community

- [Changelog](../CHANGELOG.md)
- [Support](../SUPPORT.md)
- [Security policy](../SECURITY.md)
- [Code of conduct](../CODE_OF_CONDUCT.md)
- [Citation](../CITATION.cff)
- [Apache License 2.0](../LICENSE)

English documentation is authoritative. [README.zh-CN.md](../README.zh-CN.md) provides a stable Chinese summary without duplicating volatile benchmark details.
