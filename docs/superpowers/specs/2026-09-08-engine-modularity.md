# Engine modularity and workload-independent execution

## Objective

Maintain the full ClickBench 1M dual-mode 2x performance goal while making TQEX
a maintainable SQL engine. Prefer native LibTorch/ATen; custom Triton kernels
must be reusable tensor operators, used only after native alternatives fail.

The current execution coordinator has about 14,300 lines; lowering has 25,300;
native backend bindings have 9,000. Splitting files alone is insufficient:
ownership, dependencies and capability selection need explicit boundaries.

## Boundaries

- `tqex/`: public Python connection and CLI; no workload-specific production pipelines.
- Extension frontend: DuckDB binding adapters, expression lowering, relational
  lowering and capability validation. Unsupported SQL returns stable reasons.
- Extension execution: query context, scan adapters, typed host staging,
  resident cache admission, operator drivers and selected result materialization.
  The physical root coordinates these components and remains childless.
- Native runtime: batch/selection/validity contracts, memory ownership and
  reusable tensor operators, behind the existing C ABI.
- Backend bindings: module loading and operator-family wrappers. Loading and
  capability discovery belong to preparation, not per-morsel hot paths.
- Workloads and experiments: canonical SQL, oracles, tie policies, acceptance
  ledgers and performance qualification. Benchmark identifiers do not select
  production algorithms.

Dependencies point from public/frontend to execution to native contracts.
Native tensor code must not import DuckDB or workload modules. Legacy Python
paths remain available; migrate through compatibility boundaries, not broad renames.

## Generality

Choose implementations from operator semantics, types, nullability, bounds,
ordering, dictionary lineage and device capabilities. A specialized kernel is
allowed for a general operator shape, with a proven eligibility predicate and
a generic implementation or explicit unsupported outcome. SQL text, table/column
names and benchmark query numbers must not act as dispatch keys.

Audit existing query-named types and literals individually. Renaming them is
not proof of generality. Preserve existing SQL semantics and add renamed-schema,
different-constant, NULL, duplicate, skew, empty-input and boundary tests.

## Migration and formatting

1. Restore in-flight ordered-residency correctness and test cache transitions.
2. Extract self-contained host column staging and shared scan lifecycle logic.
3. Separate cache ownership/admission and operator execution states/drivers.
4. Split lowering and backend wrappers by operator family with explicit shared
   types. Remove circular ownership and duplicate capability checks.
5. Standardize formatting and developer checks across owned C++ and Python.
   Exclude vendored, generated, build and data directories; format migrated
   modules first so moves and behavioral changes remain reviewable.
6. Audit workload-specific admission and generalize proven implementations,
   using synthetic semantic tests as well as ClickBench/TPC-H regressions.

Keep original user changes. Each migration must build and pass the relevant
native and SQL boundaries; measure latency-sensitive changes. Do not claim the
project is normalized when only an initial module has moved.

## Acceptance

Behavioral invariants: SQL input, whole-query ownership, immutable prepared
plans, snapshot-safe caches, zero required-native fallback, bounded memory,
correct CPU/CUDA results and C++23 canary. Performance remains per-query against
both baselines in both native modes; architectural cleanup does not weaken it.
