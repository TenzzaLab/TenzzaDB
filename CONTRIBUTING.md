# Contributing

Thanks for improving TQEX. By submitting a contribution, you agree that it is licensed under Apache-2.0.

## Start here

TQEX accepts SQL and gives each complete query to exactly one engine. Keep these boundaries intact:

- SQL is the public input; do not add production hand-written query pipelines.
- A native query has one childless `PhysicalTqexExecution`; never splice DuckDB physical operators into TQEX execution.
- Unsupported `--require-native` plans fail with a stable support reason instead of silently falling back.
- Native relational execution uses C++20 LibTorch/ATen. Do not expose LibTorch objects through the C ABI.
- Keep changes small, update the relevant documentation, and do not add a dependency without a concrete need.

The main components are:

| Area | Start with | Responsibility |
|---|---|---|
| Public SQL API | `tqex/connection.py`, `tqex/cli.py` | Connection settings, CLI, result/status delivery |
| DuckDB integration | `duckdb_extension/src/tqex_optimizer_hook.cpp` | Capture the optimized plan and choose one whole-query engine |
| Native lowering | `duckdb_extension/src/tqex/native_plan.cpp`, `native_stage_graph.cpp` | Validate generic plan shapes and create immutable native plans |
| Physical execution | `duckdb_extension/src/tqex/physical_tqex_execution.cpp` | Execute childless plans, manage morsels/residency, stream results |
| Tensor operators | `native/include/`, `native/src/` | Device-neutral C ABI plus CPU/CUDA LibTorch/ATen implementation |
| Legacy baseline | `src/` | Master-era Python engine retained for migration and comparison |
| ClickBench | `test_workloads/TPCH/` | Historical path for ClickBench data, SQL, native tests, and benchmark tools |
| TPC-H | `test_workloads/tpch/` | Canonical data generation, 22 SQL statements, oracle, and query tests |

Read the [documentation index](docs/README.md), [architecture](docs/architecture.md), and [SQL interface](docs/sql-interface.md) before changing an execution boundary.

## Set up and build

Use Python 3.11+ and the pinned versions in `requirements.txt`:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install cmake ninja pytest
```

The DuckDB extension uses version-matched source checkouts:

```bash
git clone --depth 1 --branch v1.3.0 https://github.com/duckdb/duckdb.git third_party/duckdb
git clone --depth 1 --branch v1.3.0 https://github.com/duckdb/extension-ci-tools.git third_party/extension-ci-tools
```

Build both native layers:

```bash
make -C native
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
```

The production backend uses C++20. Run the warning-clean C++23 canary for language-level or toolchain-sensitive changes:

```bash
make -C native canary-cxx23
```

## Native operator workflow

When adding or optimizing an operator:

1. Start from the optimized DuckDB plan shape, not a query ID, SQL string, table name, or fixed benchmark literal.
2. Reuse the original TQEX tensor algorithm where it already defines exact semantics, especially for VARCHAR/group-key code, then express the production path in LibTorch/ATen.
3. Prefer batched tensor operations, masks, gather/scatter, sorting, reductions, and segmented state over host row loops or per-row branches. A host loop or scalar branch in a hot path needs measured justification.
4. Keep the C ABI device-neutral and put public declarations in `native/include/` with implementations in `native/src/`.
5. Add or update the matching `test_libtorch_*_c_api.py` test, then exercise the generic lowering with required-native, exact DuckDB oracle comparison, and zero fallback.
6. For fusion or a new fast path, retain an equivalent unfused path for A/B validation and enable the optimization automatically only after it wins on the intended plan shape.
7. Use Nsight Systems/NVTX when kernel launches, synchronizations, transfers, or tiny morsels are suspected; record the exact SQL, data scale, mode, device, hotness, and result materialization scope.

Avoid overfitting synthetic edge cases before the canonical query works, but do test the semantic boundaries needed to keep a generic operator exact: NULL behavior, duplicates, empty results, ordering/ties, and hash/fingerprint collisions when applicable.

## Verification

Run the smallest relevant test first. Native changes should include the matching C API test; lowering changes should include a required-native plan/execution test.

```bash
make -C native test
.venv/bin/python -m pytest -q \
  test/test_sql_cli.py \
  test/test_duckdb_tqex_bridge.py
.venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_duckdb_execution_modes.py \
  test_workloads/TPCH/test_duckdb_whole_query_execution.py
```

For TPC-H frontend or stage-graph work, also run the focused query test and the harness contracts:

```bash
.venv/bin/python -m pytest -q \
  test_workloads/tpch/test_prepare_tpch.py \
  test_workloads/tpch/test_tpch_harness.py
```

For repository-facing changes:

```bash
.venv/bin/python -m pytest -q \
  test/test_documentation.py \
  test/test_sql_cli.py \
  test/test_duckdb_tqex_bridge.py
```

GPU-required tests set `TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0` and must run with real GPU access.

## Workload evidence

The current acceptance datasets are ClickBench 1M (all 43 queries) and TPC-H SF1 (all 22 queries). Pure GPU and hybrid are gated separately. Every query must:

- match an independent DuckDB oracle with zero native fallback;
- be at least 2x faster than the master-era Python TQEX baseline when that baseline is available;
- be at least 2x faster than an independently timed DuckDB CPU connection;
- use at most 8 CPU cores, with every DuckDB connection limited to 6 GB and an explicit `.duckdb-tmp/` spill directory.

Use identical SQL, source rows, warm-ups, timed runs, residency/hotness, and result materialization for all runners. Pure-GPU timings assume input is resident before the timed region and must report zero scan admission or host-to-device append time. Report query IDs, mode, device, scale, selected engine, support reason, oracle result, fallback count, and memory/transfer observations.

ClickBench 10M and TPC-H SF10 are deferred scaling studies, not the current acceptance gate. Run larger studies in bounded batches only. Never run the all-query ClickBench 100M verifier or TPC-H above SF10 through repository verifiers.

## Data and change safety

Do not commit `.venv/`, `native/build/`, extension builds, generated CSV files, DuckDB databases, benchmark storage, `.duckdb-tmp/`, profiler captures, or machine-specific paths. Preserve legacy mixed-case paths unless a dedicated migration accounts for imports, documentation, and compatibility.

Use intent-first commit subjects and useful trailers when they add evidence:

```text
Keep SQL-only benchmark docs aligned with the current execution path

Tested: documentation and SQL contract tests
Scope-risk: narrow
Not-tested: GPU runtime, documentation-only change
```
