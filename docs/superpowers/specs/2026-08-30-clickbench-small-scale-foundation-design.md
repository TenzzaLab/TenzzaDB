# ClickBench Small-Scale Foundation Design

## Scope

This is the first independently verifiable slice of the larger TQEX goal. It makes an official, reduced-row ClickBench run reproducible on a 24 GiB RTX 4090 and removes the current eager full-table GPU load from the query path. It deliberately does not claim the later LibTorch rewrite, transparent DuckDB execution hook, or performance leadership work is complete.

## Problem

The current checkout cannot reproduce a benchmark from scratch: it has no input data, Python environment, DuckDB build inputs, or extension artifact. The runner also builds its reusable context with `SELECT * FROM hits`, so all 105 columns are copied to the GPU before DuckDB's scan requirements are known. This defeats projection pushdown and contributed to the recorded Q21-Q24 out-of-memory failures.

The DuckDB extension currently returns an optimized logical plan as JSON. That is useful as an interim frontend, but it is not the Sirius-style end state: Sirius captures a logical plan in an optimizer hook, decides support while generating the physical plan, replaces the CPU subtree with a GPU physical operator, and preserves DuckDB CPU fallback for unsupported plans.

## Chosen Approach

Use incremental vertical slices instead of a big-bang C++ rewrite:

1. Stream a deterministic prefix of the official ClickBench CSV gzip into an ignored local CSV. This keeps the data distribution real while bounding storage and GPU memory.
2. Treat the DuckDB scan node as the source of truth for GPU residency. A pure planner utility extracts table and source-column identifiers from the exported plan.
3. Keep a CPU catalog context for the interim JSON planner session, but build a separate GPU execution context containing only the source columns needed by that query. Preserve the original source-column identifiers so the executor can map DuckDB scan output order correctly.
4. Run each query's three hot iterations against one query-specific resident context, then release it before the next query.
5. Verify selected scan, aggregate, filter/group/order, and string paths against a DuckDB oracle before expanding to all 43 queries.

This approach is preferred over translating every Python operator immediately because a C++ executor that still eagerly loads every column would preserve the dominant memory-bound architectural defect. It is preferred over tuning the current Python path because the new scan contract is also the boundary the later LibTorch runtime and DuckDB physical operator will consume.

## Components and Interfaces

### Official small-data preparation

`test_workloads/TPCH/prepare_clickbench.py` exposes:

```python
prepare_clickbench_sample(source: str, output: Path, rows: int, force: bool = False) -> int
```

`source` accepts a local plain CSV, local gzip, or HTTP(S) gzip. The function uses the standard library CSV parser, writes atomically, validates the ClickBench column count, and returns the number of records written. Its CLI defaults to the official ClickBench CSV URL and never silently overwrites an existing output.

### Scan requirements

`src/planner/scan_requirements.py` exposes:

```python
@dataclass(frozen=True)
class ScanRequirement:
    table_name: str
    source_column_ids: tuple[int, ...]

def collect_scan_requirements(plan: dict) -> tuple[ScanRequirement, ...]
```

Traversal is deterministic and validates malformed or unsupported scan identifiers early. Multiple scans remain separate in the returned tuple so a later join-capable execution context can distinguish aliases; the first slice rejects conflicting repeated scans of the same base table instead of guessing.

### Plan-aware execution context

`Table_Manager.create_new_context_from_plan(plan: dict, device: str)` loads the cached CPU table, selects source columns in DuckDB scan order, transfers only those columns to `device`, and records the source identifiers on `DB_Context.scan_column_ids`. A zero-column `COUNT(*)` scan carries one narrow sentinel column solely to preserve row cardinality.

`TqexPlanExecutor._table_scan()` consults `scan_column_ids` to map the original DuckDB identifiers to the resident columns. Existing contexts without this metadata retain the current behavior for backward compatibility.

### Runner lifecycle

The runner creates one CPU schema context for `TqexPlannerSession`. For each query it obtains the plan, creates a query-specific GPU context, executes the requested hot runs, and releases the context. Planning remains part of each measured query run; the unmeasured setup plan is used only to determine residency and is reported separately when verbose output is enabled.

The verifier uses the same residency path so correctness and benchmark execution cannot silently diverge.

## Error Handling

- Missing extension, input CSV, database storage, CUDA device, or ABI mismatch is reported by a preflight diagnostic with the exact path or version involved.
- A sample request with `rows < 1`, a truncated input, or the wrong column count fails before replacing an existing output.
- Invalid scan identifiers fail during requirement collection, before any GPU transfer.
- Unsupported plan shapes remain explicit failures in this slice. DuckDB CPU fallback belongs to the later native optimizer-hook slice and must not be simulated by silently running a different benchmark path.

## Verification

1. Standard-library unit tests cover local CSV/gzip sampling, atomic overwrite behavior, row limits, and malformed records.
2. Pure unit tests cover nested plan traversal, scan order, zero-column scans, invalid identifiers, and repeated scans.
3. Context/executor tests prove that non-contiguous source identifiers map to the correct resident columns and that legacy contexts still work.
4. The DuckDB extension is built against DuckDB 1.3.0 and loaded by `duckdb==1.3.0`.
5. On the detected RTX 4090, reduced official datasets run all 43 original queries and match the DuckDB oracle, with tie-aware validation for under-specified `LIMIT`/`OFFSET` boundaries.
6. Peak allocated/reserved CUDA memory and cold/hot runtimes are recorded with dataset row count, driver, Torch, and DuckDB versions.

## Evolution to the Final Architecture

The scan requirement and residency interfaces become inputs to a typed C++ execution IR. The later DuckDB extension will follow the Sirius pattern: optimizer hook captures the optimized logical plan, a single capability-aware physical-plan generator lowers supported operators, a `PhysicalTqexExecution` operator drives the LibTorch runtime, and unsupported plans retain DuckDB's original CPU physical plan. Python then remains only in data preparation, oracle verification, and benchmark orchestration.

## LibTorch Filter Vertical Slice

The first runtime migration uses a pure LibTorch shared library rather than a pybind module. C++ operators are registered through `TORCH_LIBRARY` and loaded through the PyTorch dispatcher, so the same implementation dispatches to CPU or CUDA tensors without a custom CUDA kernel or Python-object ownership boundary. The initial contract contains mask-to-index, one-dimensional filter, and row gather primitives; numeric `Column` filtering/indexing and string mask-to-index consume that contract.

Python fallback remains transitional for developer environments that have not built the shared library. Correctness and benchmark gates set `TQEX_REQUIRE_LIBTORCH=1`, which converts a missing or ABI-incompatible library into a hard failure. This proves the migrated path is active rather than silently measuring the legacy implementation.
