# Architecture

TQEX is a SQL frontend plus a whole-query native execution engine. DuckDB parses, binds, catalogs, and optimizes SQL. Execution then belongs entirely to DuckDB or entirely to TQEX.

## Execution modes

| Mode | Owner | Current behavior |
|---|---|---|
| `duckdb` | DuckDB CPU | Complete and used as the correctness oracle. |
| `auto` | One engine selected at prepare time | Uses childless TQEX for fully supported plans; otherwise keeps DuckDB. |
| `tqex-gpu` | TQEX LibTorch CUDA | Required-native; fixed-width scan staging plus supported filter/expression/aggregate compute run through resident CUDA ATen batches. |
| `tqex-hybrid` | TQEX LibTorch CPU/CUDA runtime | Adds childless ungrouped scan/aggregate plans backed by the generic LibTorch aggregate ABI. Fragment scheduling is the active roadmap. |

No final TQEX plan may contain DuckDB physical children. Runtime failure after native execution starts is an error, not a partial fallback.
Mode, required-native behavior, and `tqex_device=auto|cpu|cuda:N` are connection-local settings. This keeps concurrent connections independent and avoids process-global device environment switches.

## Frontend and plan selection

The DuckDB optimizer extension captures the optimized `LogicalOperator` tree. The native lowerer returns either:

- an immutable, fully supported `NativePlan`; or
- a stable support decision containing a reason code and plan path.

`OnFinalizePrepare` then keeps the original DuckDB root or replaces it with one childless `PhysicalTqexExecution`. Prepared statements store the immutable native plan on their physical root; execution does not consult connection-global “last plan” state.

The former child-driven `TQEX_NATIVE_AVG` splice has been deleted. `auto` either installs the same childless root accepted by required-native mode or leaves the DuckDB plan untouched.

The current ungrouped-aggregate slice invokes a copied DuckDB `seq_scan` table-function binding as a storage adapter, with an empty DuckDB filter set, then admits bounded morsels into resident `NativeBatch` objects. Fixed-width predicates and offsets+bytes string predicates update the batch selection through ATen before expression and aggregate kernels consume the same resident columns. Unsupported filter types return `NATIVE_OPERATOR_UNAVAILABLE`. The plan has no DuckDB physical child.

Supported fixed-width predicates and scalar projections also share a device-neutral fused-program ABI. `tqex_expression_fusion=off|auto|required` chooses between the original separate ATen programs and a registered fused provider. The generic CPU `at::parallel_for` row loop remains experimental. A production-qualified filtered-linear CPU provider recognizes one same-column INT32 comparison plus an affine projection consumed by SUM/COUNT, then performs comparison, validity, selection, SUM, and COUNT in one parallel loop without materializing selection or projection tensors. CUDA and ROCm currently retain the original ATen path; future accelerator fusion plugs in through an AOTInductor/provider handle without changing SQL lowering or `NativeBatch` tensor contracts.

Canonical TPC-H Q14 is the first native join-aggregate slice. A fail-closed lowerer recognizes only the `part`/`lineitem` inner-equality shape and September 1995 ship-date window. The executor keeps a capped `part` build batch, streams bounded `lineitem` probe morsels, applies the date filter, projects the resident hash join, appends the `PROMO%` predicate as an ATen boolean column, and updates two exact affine DECIMAL sums before producing the final ratio. The path has no DuckDB physical child and is verified at SF1 in CPU, pure-CUDA, and hybrid-CUDA configurations.

Sparse grouped TOP-N plans use a persistent ATen group-key encoder. Fixed-width keys use resident unique/searchsorted state; VARCHAR keys translate the original TQEX TCR categories/inverse design into an exact seven-byte base-257 LibTorch radix dictionary. Stable dense IDs never move across morsels, while a separate lexicographic index preserves exact byte equality and keeps NULL distinct from a valid empty string. Grouped aggregates and TOP-N remain resident, and only the final bounded VARCHAR output window is exported after sorting. This path covers ClickBench Q9-Q11, Q13, Q14, Q16, Q34, and Q37-Q39 while preserving the earlier dense-key Q8 path.

Composite grouping uses a separate 1–8 component C ABI. It performs exact stable tuple grouping over INT32/INT64 physical carriers, preserves independent NULL validity for every component, and keeps append-only dense tuple IDs across morsels. Mixed keys apply the original TQEX TCR/base-257 algorithm to VARCHAR components with raw-byte verification and type-aware selected-window export. DuckDB compression projections and `LogicalGet::projection_ids` are resolved back to physical scan slots before admission. Resident expression keys cover checked INTEGER subtraction and `date_trunc('minute', TIMESTAMP)`; positive numeric residual AND/OR filters run before grouping. Aggregate or key sorting stays resident, and only the final bounded tuple window is exported. Current SQL coverage is ClickBench Q12, Q15, Q17, Q31-Q33, Q36, and Q41-Q43.

Grouped string aggregates keep one old-TQEX-derived active-subset MIN state per VARCHAR aggregate and share the numeric dense group domain. Q22 and Q23 combine selected-only string MIN, COUNT, COUNT DISTINCT, positive/negated contains, and a global 64 MiB output guard. Q24 uses a narrow resident URL/EventTime/rowid scan and late-fetches only the final ten wide rows; the 105 payload columns never enter the GPU candidate pipeline.

Read-only, auto-commit Q6-shaped plans may retain one complete set of raw resident morsels across SQL executions. The cache is connection-owned by identity, keyed by table/column layout, backend library, and device, capped at 4 GiB, and discarded on mismatch or incomplete construction. Every hit resets the ATen selection tensor before applying the current query's filter, so cached data never preserves a previous predicate. Writable databases, explicit transactions, unsupported shapes, and over-budget inputs fail open to the normal streaming scan path.

## Native runtime target

```text
PhysicalTqexExecution
  -> NativePlan
  -> fragment DAG
       -> native scans and expressions
       -> LibTorch CPU workers
       -> LibTorch CUDA workers
       -> bounded NativeExchange
  -> result chunk reader
```

The production operator catalog must cover scan, filter, projection, grouped/ungrouped aggregates, joins, order/top-N/limit, CTEs, subquery-lowered joins, and result conversion for all ClickBench and TPC-H SQL.

## Pure GPU

Pure GPU mode runs all relational compute through CUDA kernels. CPU threads may perform storage I/O, pinned-memory staging, scheduling, and result delivery. Data larger than VRAM is processed in bounded splits; pure GPU does not mean full GPU residency.

## CPU-GPU hybrid

Hybrid mode is one TQEX engine. A costed placement pass partitions `NativePlan` into CPU/GPU fragments based on support, cardinality, row width, selectivity, residency, transfer bytes, memory headroom, join build size, and group state size.

Fragments communicate through bounded queues, pinned host buffers, plan-owned CUDA streams, and explicit events. TQEX reuses the strongest idea from the supplied `heterogeneous_sql` prototype—GPU key/row-ID residency plus late host payload gather—but rejects unbounded Python queues, per-call streams, `CUDA_LAUNCH_BLOCKING=1`, shared mutable columns, and hand-written query placement.

## Scale strategy

- Development: ClickBench 100K/1M and TPC-H SF0.01/SF0.1/SF1.
- Maximum completion scales: ClickBench 10M and TPC-H SF10 on RTX 4090.
- Every engine and benchmark is capped at 8 CPU cores; GPU modes may use CPU only for bounded I/O, staging, and orchestration.

## Current source map

- `duckdb_extension/src/tqex_optimizer_hook.cpp`: optimizer/finalize hook and whole-query selection.
- `duckdb_extension/src/tqex/`: immutable native-plan foundation, LibTorch backend loader, and childless execution root, loaded through the source-built Python driver.
- `native/`: LibTorch dispatcher kernels plus streaming AVG-compatible and generic multi-aggregate C ABIs.
- `tqex/`: thin SQL Python API/CLI.
- `test_workloads/tpch/`: canonical dbgen, 22 SQL source, and oracle verifier.
- `test_workloads/TPCH/`: legacy location that currently hosts the ClickBench runner and historical hand-written TPC-H code.

The full design and acceptance contract live in [the SQL-native engine design](superpowers/specs/2026-08-30-sql-native-dual-workload-engine-design.md).
