# SQL-Native Dual-Workload Engine Design

**Status:** Approved by the user's autonomous-execution directive and clarified requirements
**Date:** 2026-08-30
**Scope:** SQL input, whole-query engine selection, LibTorch C++ execution, CPU/GPU hybrid scheduling, ClickBench, TPC-H, scale validation, and open-source documentation

## 1. Product contract

TQEX accepts SQL. DuckDB is the parser, binder, catalog, and logical optimizer. Query execution is whole-query exclusive:

| Mode | Contract |
|---|---|
| `duckdb` | DuckDB executes the complete query on CPU. TQEX does not replace any operator. |
| `tqex-gpu` | DuckDB optimizes the SQL, then the complete supported plan is replaced by one childless `PhysicalTqexExecution`. All relational compute runs in the TQEX LibTorch CUDA backend. CPU may orchestrate I/O and transfers, but it does not execute relational operators. |
| `tqex-hybrid` | The complete plan is owned by `PhysicalTqexExecution`. TQEX partitions its own native fragment DAG between LibTorch CPU and CUDA workers and inserts explicit exchange operators. DuckDB operators do not execute inside the query. |
| `auto` | At prepare time, choose either the untouched DuckDB plan or the complete TQEX plan. Execution never mixes the two engines and never switches after output begins. |

`tqex_required=true` makes failure to lower the complete query a prepare-time error. It is the acceptance mode for workload migration. CPU work inside `tqex-hybrid` is native TQEX/LibTorch CPU work and is not a DuckDB fallback.

The former child-driven native `AVG` integration scaffold has been removed now that the childless whole-query root covers ungrouped AVG and related aggregate shapes.

## 2. Completion requirements

The project is complete only when all of the following hold:

1. The public interface accepts arbitrary SQL text or a SQL file; query IDs are benchmark selectors only.
2. All 43 ClickBench SQL statements pass a DuckDB oracle in `tqex_required=true` with zero DuckDB fallback.
3. All 22 standard TPC-H SQL statements pass a DuckDB oracle in `tqex_required=true` with zero DuckDB fallback.
4. Both `tqex-gpu` and `tqex-hybrid` pass the same correctness suites.
5. TPC-H SF1 completes on the RTX 4090 in both TQEX modes.
6. ClickBench 1M completes all 43 queries in both TQEX modes.
7. At ClickBench 1M and TPC-H SF1, the migrated C++/LibTorch/ATen path is at least 2x faster than both the master-era Python TQEX adapter and a separately timed DuckDB CPU runner under identical SQL, data, result validation, warm-up/run count, hotness, and result-materialization rules. Pure GPU and hybrid are reported separately. Every query must clear both thresholds; an aggregate average cannot hide an unsupported, mismatched, OOM, timed-out, or slow query. The independent DuckDB oracle is not reused as the timed DuckDB baseline.
8. Every engine and benchmark process uses at most 8 CPU cores; reports record the configured core cap.
9. ClickHouse and Sirius comparisons remain follow-up competitive evidence on the agreed RTX 4090 configuration; they do not replace either required acceptance baseline.
10. Every benchmark report records commit IDs, versions, hardware, data source, row count/SF, load rules, cold/hot state, fallback counters, result-validation status, and exact commands.
11. The repository has English-first, verified, top-tier open-source documentation and an Apache-2.0 license. A Chinese README is optional and links back to the English source of truth.

## 3. Architecture

```text
SQL / SQL file
      |
      v
DuckDB Parser -> Binder -> Optimizer -> optimized LogicalOperator tree
      |                                 |
      | duckdb mode                     | TQEX capability + cost analysis
      v                                 v
DuckDB CPU plan             immutable NativePlan + placement constraints
                                          |
                                          v
                              childless PhysicalTqexExecution
                                          |
                                          v
                        query-owned NativeRuntime / Fragment DAG
                          /                              \
                LibTorch CPU workers             LibTorch CUDA workers
                          \                              /
                           bounded Exchange + Residency
                                          |
                                          v
                                DuckDB DataChunk results
```

### 3.1 Frontend and engine selection

The optimizer extension captures a deep copy of the optimized logical plan and the original SQL. `OnFinalizePrepare` performs capability analysis and chooses one engine for the complete query. Native lowering produces an immutable plan stored on `PhysicalTqexExecution`; execution never reads connection-global “last plan” state.

Selection happens before the DuckDB CPU root is discarded:

1. `duckdb`: keep the original root.
2. `tqex-gpu` / `tqex-hybrid`: lower the full plan or fail.
3. `auto`: lower the full plan only when supported and admitted; otherwise keep the original root.

Runtime native failures return a clear query error. They do not execute a partially consumed DuckDB plan.

### 3.2 Native plan IR

`NativePlan` mirrors optimized relational semantics without DuckDB execution objects:

- scan and pushed predicates;
- filter and projection;
- ungrouped and grouped aggregation;
- inner, left, semi, anti, mark, delim, cross, and nested-loop joins;
- order, top-N, limit, offset;
- CTE producer/consumer and materialized subquery state;
- values/empty result;
- typed expression trees and output schema.

Each node contains cardinality/width estimates, required columns, output types, nullability, device capabilities, and memory estimates. Lowering is a strict whitelist. Unsupported semantics are reported with a stable reason code and logical-plan path.

### 3.3 Physical execution root

`PhysicalTqexExecution` is a childless DuckDB source. It owns:

- immutable `NativePlan`;
- query mode and placement plan;
- native scan bindings;
- a query-scoped memory reservation;
- fragment scheduler, stream pool, and cancellation token;
- result chunk reader and profiling counters.

The root initializes TQEX once, executes the complete native DAG, and emits DuckDB-compatible `DataChunk`s. It does not retain or execute DuckDB physical children.

### 3.4 Storage and scan adapters

Initial scans use a TQEX-owned adapter over DuckDB-native table storage and Parquet. Reusing DuckDB catalog/storage metadata is allowed; invoking a DuckDB physical scan pipeline is not. Scan adapters produce bounded native morsels and preserve DuckDB physical carriers:

- `DATE`: signed days;
- `TIMESTAMP`: signed microseconds;
- DECIMAL: width/scale-aware integer carrier;
- VARCHAR: offsets/chars/validity or dictionary representation;
- fixed-width values plus validity bitmap.

The scan manager supports column pruning, row-group/segment statistics, async host reads, pinned staging, and cancellation. Current SF1/ClickBench 1M acceptance and deferred larger-scale studies must not require full GPU materialization.

### 3.5 Native operator catalog

The production C++ backend contains reusable operators rather than query-specific kernels:

1. scan/decode and validity handling;
2. filter/select and late-materialized row IDs;
3. projection/expression evaluation;
4. ungrouped/grouped `COUNT`, `SUM`, `MIN`, `MAX`, `AVG`, distinct aggregates;
5. hash/radix/sort aggregation;
6. hash, nested-loop, semi, anti, mark, left, and delim joins;
7. sort, top-N, limit, offset;
8. CTE/subquery materialization;
9. result conversion.

Required scalar semantics for ClickBench and TPC-H include arithmetic, comparison, boolean three-valued logic, `CASE`, casts, `LIKE`, regex replacement, string length/substring/prefix/suffix, date comparisons, `extract`, `date_trunc`, `IN`, and correlated-subquery lowering.

## 4. Pure GPU and hybrid execution

### 4.1 Pure GPU

All relational operators use CUDA kernels. CPU threads perform orchestration, storage I/O, and pinned-memory staging only. Data exceeding VRAM is processed in bounded splits. GPU mode rejects any plan containing a CPU-only native operator.

### 4.2 Hybrid

Hybrid mode is still one TQEX engine. The optimizer partitions `NativePlan` into fragments and assigns each fragment to native CPU or GPU using:

- supported device implementations;
- estimated rows and row width;
- predicate selectivity;
- current CPU/GPU residency;
- transfer bytes and reuse count;
- GPU reservation headroom;
- join build/probe size;
- group cardinality and state size;
- expected spill/rehydration cost.

Placement is centralized and explainable; handwritten per-query device maps are forbidden.

### 4.3 Exchange and backpressure

`NativeExchange` connects fragments with bounded queues and explicit ownership. It uses:

- fixed-size morsels;
- pinned host buffers;
- a plan-owned CUDA stream pool;
- CUDA events for producer/consumer dependencies;
- admission-controlled in-flight bytes;
- cancellation-safe draining;
- immutable column views or owned buffers, never shared in-place mutation.

Useful ideas from `heterogeneous_sql.zip` are retained: morsel streaming, GPU foreign-key/index replicas, late CPU payload gather by surviving row ID, local/final aggregation, and broadcast/repartition choices. The prototype’s unbounded Python queues, `CUDA_LAUNCH_BLOCKING=1`, per-call streams, deep-copy benchmarking, and mutable shared columns are explicitly rejected.

### 4.4 Large-table residency strategy

For the current gates and deferred larger-scale studies, hybrid mode can keep compact join/filter keys and row IDs on GPU while payload columns remain in host/DuckDB storage. After GPU filtering/joining, surviving row IDs drive late payload fetch into bounded GPU batches. Residency decisions are query-plan-owned and recorded in profiling output.

## 5. Workload and data layout

### 5.1 ClickBench

- Source: official ClickBench compatible CSV.
- Development gate: 100K rows.
- Completion/performance gate: 1M rows; 10M is deferred optional scaling evidence.
- SQL: the canonical 43-query corpus.
- Oracle: DuckDB with tie-aware validation only where SQL ordering is under-specified.

### 5.2 TPC-H

- SQL: the canonical 22 queries from DuckDB’s TPC-H extension source.
- Generator: DuckDB `dbgen` from the pinned DuckDB 1.3 source.
- Development gates: SF0.01 and SF0.1.
- Completion/performance gate: SF1; SF10 is deferred optional scaling evidence.
- Oracle: DuckDB on the same generated database and transaction snapshot.

The legacy hand-written Python `queries/Q1.py..Q22.py` files are not acceptance inputs. They remain reference material until removed.

## 6. SQL interface

The installable CLI exposes:

```text
python -m tqex sql --database PATH --mode duckdb|tqex-gpu|tqex-hybrid|auto \
                   [--require-native] [--format table|csv|json] \
                   (--query SQL | --file query.sql)
```

The Python API is a thin driver around the same DuckDB connection:

```python
from tqex import connect

con = connect("benchmark.duckdb", mode="tqex-gpu", require_native=True)
rows = con.execute("SELECT count(*) FROM hits").fetchall()
```

The CLI/API do not parse SQL themselves. They set connection options, load the extension, execute SQL, and expose native profiling/support information.

## 7. Observability and verification

`tqex_status()` and `EXPLAIN TQEX` report per query:

- selected engine and mode;
- support decision/reason;
- native plan and fragment placements;
- rows/bytes per fragment;
- CPU/GPU compute time;
- H2D/D2H bytes and time;
- peak host/GPU reservations;
- spill/rehydration counts;
- DuckDB fallback count;
- runtime error state.

Required-native verification asserts:

- selected engine is TQEX;
- full plan lowering succeeded;
- zero DuckDB physical children;
- zero DuckDB fallback;
- all output rows/types/nulls match the oracle.

## 8. Migration sequence

1. Add execution-mode options, stable support decisions, required-native errors, SQL CLI/API, and real TPC-H harness.
2. Introduce `NativePlan`, full-plan lowerer, and childless `PhysicalTqexExecution` with values/empty/scan/count vertical slices.
3. Generalize streaming aggregate ABI and grouped aggregation.
4. Port expressions, filter, projection, order/top-N/limit.
5. Port join kinds, subquery/delim semantics, and CTEs.
6. Add pure-GPU scan/runtime and pass all 65 SQL queries at small scale.
7. Add internal CPU/GPU fragments, bounded exchange, late materialization, and cost placement.
8. Enforce the per-query >=2x gate against both the master-era Python TQEX adapter and separately timed DuckDB CPU while validating TPC-H SF1 and ClickBench 1M with an 8-core CPU cap.
9. Optimize the complete workloads against Sirius and ClickHouse using the same benchmark contract.
10. Retire the Python plan executor after correctness and performance parity gates pass. The child-driven AVG scaffold was already deleted at the ungrouped-aggregate milestone.

## 9. Repository and documentation standard

English is the source-of-truth language. `README.zh-CN.md` may summarize and link to English docs.

Root community files:

- `README.md`;
- `LICENSE` with the unmodified Apache License 2.0 text;
- `CONTRIBUTING.md`;
- `CODE_OF_CONDUCT.md`;
- `SECURITY.md`;
- `SUPPORT.md`;
- `CITATION.cff`;
- `CHANGELOG.md`;
- `.github/ISSUE_TEMPLATE/*` and `PULL_REQUEST_TEMPLATE.md`.

Technical docs cover architecture, SQL/API, build, workload preparation, support matrix, benchmark methodology, troubleshooting, release process, and roadmap. Every runnable command is checked automatically or explicitly marked environment-dependent. README performance claims link to dated, machine-readable reports.

## 10. Risks and safeguards

| Risk | Safeguard |
|---|---|
| Partial fallback hides missing native work | Required-native mode and whole-query engine counters |
| Python and C++ semantic divergence | DuckDB oracle tests; retire Python path after parity |
| A correct native port regresses versus Python or DuckDB | Same-SQL/data/hotness/materialization gate at ClickBench 1M and TPC-H SF1 requiring every query to be at least 2x faster than both baselines in both TQEX modes with at most 8 CPU cores |
| Current or deferred larger datasets exceed VRAM | Bounded scan/exchange, admission control, host residency, late materialization |
| Hybrid transfer dominates compute | Costed placement, residency reuse, explicit byte telemetry |
| TPC-H DECIMAL/date/string errors | Typed carriers and focused null/overflow tests |
| Runtime native failure after DuckDB root removal | Clear failure, no unsafe replay; retry is a new query |
| Documentation overstates progress | Current-vs-target support matrix and verified examples only |

## 11. Non-goals

- Reusing handwritten query-specific Python pipelines as the production executor.
- Mixing DuckDB physical operators inside a TQEX query.
- Runtime partial fallback after native execution starts.
- Requiring all data to fit in GPU memory.
- Claiming benchmark leadership outside the documented hardware/data/hotness rules.
