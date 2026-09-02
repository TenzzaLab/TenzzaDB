# Pinned origin/main Performance Baseline Design

## Purpose

The dual-baseline benchmark must execute the historical Python TQEX implementation from the actual `origin/main` source tree. The pinned baseline for this performance wave is commit `2fffdf55aca706b506e179a08e465dca895da50d`. Current-branch Python adapters are migration tools and must never be reported as the master-era baseline.

The baseline is eligible for the ClickBench 1M gate only. The pinned commit contains the canonical 43-query ClickBench SQL list and its single-table SQL runner, but it does not contain a canonical TPC-H SQL runner. Its hand-written TPC-H query functions are not an identical-SQL baseline. Canonical TPC-H Q1-Q22 therefore report `BASELINE_UNSUPPORTED`, with no legacy timing or speedup, and cannot pass acceptance.

## Isolation and provenance

The current benchmark starts one long-lived subprocess with `python -I`. A small client in the current checkout owns the process and JSON-lines protocol. The worker inserts only the detached pinned worktree into `sys.path`, imports `config` from that worktree, redirects historical stdout logging to stderr, and then imports the pinned TQEX modules. Mutable metadata, table storage, and DuckDB temporary files live outside the pinned source tree.

If the historical unconditional `import cudf` cannot load RAPIDS, the worker inserts a process-local `cudf` compatibility module backed by pandas. It implements only the storage-loader chain `from_pandas(...).astype('category').cat.codes.values_host` and `.cat.categories.to_pandas()`. This work occurs during excluded one-time residency construction, never in a timed query, and the handshake records `cudf_backend=pandas-compat-excluded-load`. The pinned worktree is not modified.

At startup the client resolves the requested worktree HEAD and requires it to equal the requested full SHA. The worker independently reports its Git SHA, the absolute paths of imported historical modules, its 43-query SQL digest, planner-extension SHA-256, Python/package versions, and observed resource settings. Any SHA mismatch, current-checkout import, malformed handshake, or early process exit fails before measurement. Reports use `origin-main-python-tqex@<full-sha>` rather than an unqualified master-era label.

## Residency and timing

ClickBench initialization uses the pinned implementation to load or reuse a source-digest-bound `hits` database. It then creates one `Table_Manager`, one full `SELECT * FROM hits` base context on the requested device, and one planner session. This is the same workload-wide residency shape used by `origin/main`: the full table becomes resident before the query loop.

Initialization and residency are never timed. For each repeated request the worker clones the already-resident base context before starting the clock, plans the supplied canonical SQL through the pinned planner session, executes the pinned plan, synchronizes CUDA, materializes a DataFrame, converts it to Python tuple rows, synchronizes again, and stops the clock. JSON serialization and pipe transfer are also excluded. Warmups and timed samples reuse the same process, table buffer, base context, and planner session.

The timing scope is:

`origin_main_sql_plan_execute_materialize_to_python_tuples_from_workload_resident_context_excluding_init_clone_and_protocol_transport`

## Protocol

Protocol version 1 uses exactly one JSON object per stdout line. The worker emits one `ready` response, accepts repeated `execute` requests containing `id`, `qid`, and `sql`, and accepts `shutdown`. Successful results contain exact schema labels, normalized rows, elapsed seconds, component timings, support status, and the pinned SHA. Query failures contain a stable phase, exception type, and message without killing the service. Decimal, date, datetime, bytes, NaN, and infinity values use tagged JSON encodings rather than lossy string coercion.

For TPC-H, the worker starts without loading a historical database and returns `BASELINE_UNSUPPORTED` for every canonical request with reason `ORIGIN_MAIN_HAS_NO_CANONICAL_TPCH_SQL_RUNNER`. The parent continues native and DuckDB measurement but leaves legacy samples, median, and speedup empty.

## Resource contract

The worker restricts its Linux CPU affinity to at most eight available cores before importing numerical libraries. It also sets BLAS/OpenMP thread variables and PyTorch intra-op/inter-op threads to at most eight. The pinned planner connection is configured with at most eight threads and DuckDB `memory_limit='6GB'`; the observed values are returned in the handshake and revalidated by the parent. The 6 GB value is the repository's DuckDB allocator limit, not a claim that CUDA virtual address space or total process RSS is capped.

## Benchmark integration and failure semantics

`benchmark_native_vs_python.py` uses the pinned worker for the legacy role. Acceptance requires an explicit pinned worktree and full expected SHA. A legacy response is classified as `SUPPORTED`, `BASELINE_UNSUPPORTED`, or `ERROR`. Only a correct, finite `SUPPORTED` median may produce a speedup. Unsupported, mismatched, timed-out, or failed queries remain explicit and make the per-query gate fail.

The report records the requested and observed SHA, protocol version, SQL digest, source digest, runtime versions, worker timing scope, and residency policy. The current in-process ClickBench and TPC-H adapter classes are removed from the performance path rather than relabeled.

## Verification

Unit tests cover handshake/SHA rejection, typed JSON round trips, repeated requests through one worker, schema-label comparison policy, unsupported TPC-H behavior, and report acceptance. A fake pinned source tree proves that setup happens once and that repeated execution does not rebuild residency. An opt-in integration smoke uses the real pinned worktree and planner extension to execute ClickBench Q1 repeatedly on CUDA, requiring equal rows, finite samples, the exact pinned SHA, and one workload residency setup.

The focused unit command is:

```bash
.venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_origin_main_baseline.py \
  test_workloads/TPCH/test_benchmark_native_vs_python.py
```
