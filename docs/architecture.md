# Architecture

## Maintainability migration

The [engine modularity design](superpowers/specs/2026-09-08-engine-modularity.md)
defines the ongoing split of frontend lowering, execution coordination, storage
adapters, resident cache ownership, native operator bindings and workload tools.
The physical root should coordinate general operators; benchmark query numbers
and schema names must not choose production implementations.

The first extracted module is
`duckdb_extension/src/include/tqex/execution/host_column_buffer.hpp`: a typed,
plan-independent storage staging buffer. Its lifetime may extend beyond one
physical root when immutable ordered input is cached. The remaining large
execution/lowering/binding files are still migration work, not a finished
architecture cleanup. Migrated C++ follows the root `.clang-format` configuration
(development formatter: clang-format 18.1.8); vendored/build/data trees are excluded.

`execution/scan_lifecycle.hpp` now owns the shared primary-scan initialization
decision. It depends only on the lightweight `native_plan_kind.hpp`, not the
large lowering structures. Global and local scan state creation use the same
policy, including resident replay. A single already ordered input run reuses
its order; multiple runs still pass through the merge ordering path.

Benchmark temporal wire adaptation lives in
`test_workloads/TPCH/legacy_result_normalization.py`. It decodes the pinned
Python engine's temporal carriers from oracle types, independently of query IDs
or schema names, and does not normalize native output or alter timed execution.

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

Canonical TPC-H Q14 is the first native join-aggregate slice. A fail-closed lowerer recognizes only the `part`/`lineitem` inner-equality shape and September 1995 ship-date window. The executor now builds the bounded persistent ATen hash state, streams filtered `lineitem` probe morsels, projects resident probe payloads followed by `p_type`, appends the `PROMO%` predicate, and updates two exact affine DECIMAL sums before producing the ratio. This replaces the former host loop that invoked an exact-match kernel sequence twice for every equal hash group. The path has no DuckDB physical child and is verified at SF1 in CPU, pure-CUDA, and hybrid-CUDA configurations.

TPC-H Q19 extends that foundation with the generic persistent hash-join state: bounded `part` build morsels are finalized once, `lineitem` probe morsels remain streaming, and the resident joined batch feeds byte-exact string predicates, a typed boolean expression program, and one exact DECIMAL affine sum. The plan is childless and passes SF1 CPU, pure-GPU, and hybrid-CUDA oracle tests, including duplicate build keys, NULLs, and no-match results.

TPC-H Q1 uses generic INT64-carrier DECIMAL add/subtract/multiply instructions, composite TCR/base-257 VARCHAR grouping, selected grouped finalization, and ATen multi-key ordering. Internal DuckDB compression projections are resolved to public VARCHAR output types. Full no-limit output is intentionally capped at 4,096 active groups with a recoverable error and independent 64 MiB temporary/final VARCHAR budgets. The path passes the SF1 CPU, pure-GPU, and hybrid-CUDA oracle gates.

TPC-H Q12 is the first consumer of the typed native stage graph. The lowerer validates a shape-driven scan/evaluate/hash-build/hash-probe/group/update/order/project DAG without matching a query ID, SQL text, schema name, or fixed literal. The physical path keeps filtered join payloads and exact byte-oriented VARCHAR grouping in LibTorch/ATen, finalizes the two `HUGEINT` sums from signed INT128 carriers, and exports only the selected result window. Canonical SF1 passes as childless CPU, pure-GPU, and hybrid-CUDA execution with zero DuckDB fallback; synthetic duplicate/boundary/NULL cases and arbitrary bound-literal variants exercise the same generic path.

TPC-H Q4 extends the graph with build-output SEMI/EXISTS. The bounded candidate side is persisted once, streamed probe morsels update an exact resident matched-build bitmap, and finalization creates append-order resident windows without materializing the complete matched-ID set on the host. Repeated probe matches are idempotent; duplicate build rows remain separate SQL rows; NULL equality never matches. The selected VARCHAR payload then feeds the same bounded group-key, `COUNT(*)`, order, and projection stages. Canonical SF1 passes childless CPU, pure-GPU, and hybrid-CUDA execution with zero fallback; adversarial duplicate/NULL/byte-string/empty cases exercise the same generic path.

TPC-H Q3 and Q10 compose generic chained multi-hash graphs rather than query-specific pipelines. Their joins feed exact mixed-type composite grouping and signed INT128 DECIMAL aggregation; Q3 also carries a hidden minimum-date aggregate through final ordering so SQL ties remain exact. Both queries pass canonical SF1 in childless CPU, pure-GPU, and hybrid-CUDA configurations with zero fallback.

Sparse grouped TOP-N plans use a persistent ATen group-key encoder. Fixed-width keys use resident unique/searchsorted state; VARCHAR keys translate the original TQEX TCR categories/inverse design into an exact seven-byte base-257 LibTorch radix dictionary. Stable dense IDs never move across morsels, while a separate lexicographic index preserves exact byte equality and keeps NULL distinct from a valid empty string. Grouped aggregates and TOP-N remain resident, and only the final bounded VARCHAR output window is exported after sorting. This path covers ClickBench Q9-Q11, Q13, Q14, Q16, Q34, and Q37-Q39 while preserving the earlier dense-key Q8 path.

Composite grouping uses a separate 1–8 component C ABI. It performs exact stable tuple grouping over INT32/INT64 physical carriers, preserves independent NULL validity for every component, and keeps append-only dense tuple IDs across morsels. Mixed keys apply the original TQEX TCR/base-257 algorithm to VARCHAR components with raw-byte verification and type-aware selected-window export. DuckDB compression projections and `LogicalGet::projection_ids` are resolved back to physical scan slots before admission. Resident expression keys cover checked INTEGER subtraction and `date_trunc('minute', TIMESTAMP)`; positive numeric residual AND/OR filters run before grouping. Aggregate or key sorting stays resident, and only the final bounded tuple window is exported. Current SQL coverage is ClickBench Q12, Q15, Q17, Q31-Q33, Q36, and Q41-Q43.

Grouped string aggregates keep one old-TQEX-derived active-subset MIN state per VARCHAR aggregate and share the numeric dense group domain. Q22 and Q23 combine selected-only string MIN, COUNT, COUNT DISTINCT, positive/negated contains, and a global 64 MiB output guard. Q24 uses a narrow resident URL/EventTime/rowid scan and late-fetches only the final ten wide rows; the 105 payload columns never enter the GPU candidate pipeline.

Prepared row Top-N retains immutable sort scores and can use a bounded prefix
of the full input ordering. Eligible CUDA programs enable this prefix by
default, subject to the existing shape, capture and memory-budget checks.
Each execution consumes the current selection. A prefix is complete only when
it contains the full `LIMIT + OFFSET` window; otherwise the complete program
recomputes the result. After the first miss, that prepared state permanently
uses the complete path. This caches input ordering and execution strategy,
not query results, and preserves stable ties and NULL ordering.

`TQEX_ROW_TOPN_PREFIX` is a diagnostic override read when preparing a new native
state: `0` forces the complete path, `1` enables the prefix explicitly, and
unknown values disable it. CPU defaults to the complete path; `1` permits CPU
experiments without implying performance qualification. Prefix storage and
both Graph pools remain covered by admission accounting. Rejected prefix
admission retains the complete Graph, and disabling a published prefix after
a miss keeps its ownership and memory charge stable until state destruction.

The ClickBench 1M development gate now covers all 43 SQL statements in both required modes. Unordered grouped LIMIT, UTF-8 length/domain transforms, canonical HAVING/AVG, selection-scoped VARCHAR CASE, and bounded tie/offset validation complete the remaining shapes without introducing DuckDB execution fallback.

Read-only, auto-commit Q6-shaped plans may retain one complete set of raw resident morsels across SQL executions. Q14 additionally retains the filtered, joined raw payload batches after warm-up, allowing later executions to skip the DuckDB scan, host-to-device admission, hash build, and probe. Its key includes table identity, physical columns and types, join layout, key types, filter program, backend library, and device. Before and after every replay, appended predicate/expression columns are truncated and the selection is reset. The joined-result cache has an independent hit/byte status, a conservative Q14 payload bound, a 4 GiB cap, and connection-owned lifetime. Writable databases, explicit transactions, unsupported shapes, mismatches, incomplete construction, and over-budget inputs use the normal streaming path.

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
- Deferred scaling-study targets: ClickBench 10M and TPC-H SF10 on RTX 4090.
- Every engine and benchmark is capped at 8 CPU cores; GPU modes may use CPU only for bounded I/O, staging, and orchestration.

## Current source map

- `duckdb_extension/src/tqex_optimizer_hook.cpp`: optimizer/finalize hook and whole-query selection.
- `duckdb_extension/src/tqex/`: immutable native-plan foundation, LibTorch backend loader, and childless execution root, loaded through the source-built Python driver.
- `native/`: LibTorch dispatcher kernels plus streaming AVG-compatible and generic multi-aggregate C ABIs.
- `tqex/`: thin SQL Python API/CLI.
- `test_workloads/tpch/`: canonical dbgen, 22 SQL source, and oracle verifier.
- `test_workloads/TPCH/`: legacy location that currently hosts the ClickBench runner and historical hand-written TPC-H code.

The full design and acceptance contract live in [the SQL-native engine design](superpowers/specs/2026-08-30-sql-native-dual-workload-engine-design.md).
