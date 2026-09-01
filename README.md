# TQEX

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![CI](https://github.com/TenzzaLab/TQEX/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TQEX/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.3.0-yellow.svg)](requirements.txt)

**SQL-first whole-query execution with DuckDB and LibTorch on CPU and GPU.**

[简体中文](README.zh-CN.md) · [Architecture](docs/architecture.md) · [SQL interface](docs/sql-interface.md) · [Benchmarks](docs/benchmarks.md) · [Roadmap](docs/roadmap.md)

This English README is the authoritative source of truth. `README.zh-CN.md` is an optional translation.

This repository ships a source-only Python package. The wheel does not bundle the DuckDB extension or the LibTorch native library. Build them locally, then let `tqex.connect()` discover the extension in the repo build tree or point `TQEX_DUCKDB_EXTENSION` at a built `tqex_planner.duckdb_extension` file.

TQEX uses DuckDB for SQL parsing, binding, catalog access, and logical optimization. At prepare time, one engine owns the complete query:

- `duckdb`: the complete DuckDB CPU plan;
- `tqex-gpu`: one childless TQEX plan whose relational compute runs in LibTorch CUDA;
- `tqex-hybrid`: one childless TQEX plan owned by TQEX and placed on a LibTorch CPU or CUDA backend; mixed CPU-GPU fragments and explicit exchanges are the next runtime milestone;
- `auto`: whole-query selection between DuckDB and TQEX—never a cross-engine operator splice.

The public input is SQL. Query IDs exist only to select bundled benchmark SQL.

## Status

TQEX is under active migration from a Python plan orchestrator to a complete C++/LibTorch backend. The support matrix distinguishes verified behavior from the target architecture.

| Capability | Status | Evidence |
|---|---|---|
| SQL API and CLI | Verified | `tqex.connect(...)`, `python -m tqex sql` |
| Whole-query mode/required-native contract | Verified | `test_duckdb_execution_modes.py` |
| Childless `PhysicalTqexExecution` | Verified for constants, empty results, ungrouped/linear/DECIMAL aggregates, and bounded grouped aggregate + sort over native scan bindings | native DuckDB plan tests |
| ClickBench 43 at 1M | 43/43 oracle PASS through the legacy Python migration path | [dated report](docs/benchmarks/2026-08-30-rtx4090-clickbench-1m.md) |
| Canonical TPC-H 22 harness | 22/22 PASS in DuckDB, required-native pure-GPU, and required-native hybrid modes | `test_workloads/tpch/` |
| LibTorch native primitives/C ABI | Verified on CPU and RTX 4090 | `native/`, native tests |
| Historical performance slices | ClickBench 1M Q2/Q3/Q5/Q21 and TPC-H SF10 Q6 have recorded speedups versus legacy Python, but the reports predate the timed DuckDB baseline and do not satisfy the current all-query gate | [benchmark index](docs/benchmarks.md) |
| Focused current performance | TPC-H SF1 Q14 resident pure-GPU: 4.970 ms versus DuckDB CPU 10.592 ms (2.131x); the master-era Python Q14 is unsupported, so this is a DuckDB-gate pass, not dual-baseline or 22-query acceptance | [dated artifact](docs/benchmarks/2026-09-02-tpch-q14-resident-performance.json) |
| Complete ClickBench native execution | 1M correctness complete; performance pending | All 43 SQL statements pass required-native pure-GPU and hybrid execution at 1M with zero mismatch and zero fallback. A current 43-query report proving every query is at least 2x faster than both the master-era Python adapter and DuckDB has not been published yet |
| Complete TPC-H native execution | 22/22 SF1 correctness; performance pending | One full single-connection Q1–Q22 run passes in each of required-native pure-GPU and hybrid CUDA modes on an RTX 4090. Every query matches the DuckDB oracle, has no DuckDB physical child, and reports zero fallback. No queries remain for SF1 correctness. This does not claim that the workload is at least 2x faster than both baselines; see the [machine-readable matrix](docs/benchmarks/2026-09-01-tpch-sf1-dual-mode-native-support.json) |
| Current acceptance scale | ClickBench 1M (all 43) and TPC-H SF1 (all 22), separately in pure GPU and hybrid; every query must clear 2x versus both baselines with at most 8 CPU cores | [benchmark contract](docs/benchmarks.md) |

The former child-driven native `AVG` splice has been removed. Every public TQEX mode now uses a childless whole-query root; CPU work in hybrid mode belongs to TQEX, not DuckDB fallback. Today, a hybrid query is placed on one TQEX-owned LibTorch CPU or CUDA backend. Per-fragment CPU-GPU scheduling and bounded exchanges remain target architecture and are not yet claimed as implemented. The current scan adapter uses DuckDB's table-function binding only for storage reads. Supported fixed-width and byte-oriented string predicates execute on resident LibTorch/ATen batches; unsupported semantics are rejected rather than delegated to DuckDB. Read-only, auto-commit Q6-shaped plans can cache raw morsels on the selected ATen device. Q14 can cache the filtered joined result after warm-up, then rerun only its resident prefix predicate and two exact DECIMAL aggregates. Both caches are connection-owned, bounded, and bypassed for writable connections.

A focused SF1 Q6 development run using the safe resident large-morsel configuration measured 2.377 ms versus 4.496 ms for DuckDB CPU, or 1.891x. It did not clear the required 2x gate. The filter CUDA Graph path is disabled because Q5-to-Q6 state pollution made it unsafe, so it is not performance evidence. A separate DECIMAL CUDA Graph experiment regressed performance and was reverted; neither result is a full-workload performance claim.

A focused SF1 Q14 resident pure-GPU run measured a 4.970 ms median versus 10.592 ms for an independently timed DuckDB CPU connection, or 2.131x. Migrating Q14 from the legacy per-hash-group join to the persistent ATen join reduced a profiled query from roughly 2.14 million kernel launches to 744; resident joined-result replay reduced it further to 269. The master-era Python adapter cannot execute Q14's `prefix` function, so the legacy gate remains unavailable and the complete performance objective remains open.

## Architecture

```text
SQL / SQL file
      |
      v
DuckDB parser -> binder -> optimizer
      |
      v
whole-query engine selection
      |                         |
      v                         v
DuckDB CPU plan         immutable TQEX NativePlan
                                  |
                                  v
                       childless PhysicalTqexExecution
                                  |
                    +-------------+-------------+
                    |                           |
             LibTorch CPU                 LibTorch CUDA
                    +-- target: bounded exchange --+
                                  |
                                  v
                           DuckDB result chunks
```

See [docs/architecture.md](docs/architecture.md) for current and target boundaries, the hybrid runtime, and why partial DuckDB/TQEX execution is forbidden.

Current acceptance is ClickBench 1M and TPC-H SF1. Larger 10M/SF10 studies are deferred scaling evidence, not release requirements; use bounded batches and the documented memory controls rather than treating larger runs as prohibited or as substitutes for the current gate. Do not launch the known-unsafe all-query ClickBench 100M verifier.

## Quickstart

### Prerequisites

- Linux
- Python 3.11+
- CMake, Ninja, and a C++20 compiler
- DuckDB 1.3 source dependencies under `third_party/`
- NVIDIA GPU/CUDA for `tqex-gpu` and CUDA tests; CPU-only development remains supported
- The documented CLI entrypoint is `python -m tqex`; the repository does not depend on an installed `tqex` wrapper.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install cmake ninja pytest
```

Build the native backend and DuckDB extensions:

```bash
make -C native
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
```

The production LibTorch backend defaults to C++20. Maintainers can run the isolated forward-compatibility canary with `make -C native canary-cxx23`; the canary is not a separate runtime mode or a performance claim.

Execute user SQL through DuckDB mode:

```bash
.venv/bin/python -m tqex sql \
  --mode duckdb \
  --cpu-threads 8 \
  --query "SELECT 40 + 2 AS answer"
```

Execute a SQL file:

```bash
.venv/bin/python -m tqex sql \
  --database benchmark.duckdb \
  --mode auto \
  --format json \
  --file query.sql
```

During native migration, require complete TQEX lowering explicitly:

```bash
.venv/bin/python -m tqex sql \
  --mode tqex-gpu \
  --device cuda:0 \
  --read-only \
  --require-native \
  --show-status \
  --query "SELECT 42"
```

Unsupported complete plans fail at prepare time with a stable support reason. They never run partially in DuckDB.
`--device auto` is connection-local: hybrid mode tries CUDA and then LibTorch CPU, while pure-GPU plans never downgrade to CPU. Use `cpu` or `cuda:N` for an explicit placement target.
`--fusion off|auto|required` selects the connection-local fixed-width WHERE/SELECT fusion policy. Both fused and unfused paths remain available for A/B verification. On CPU, `auto` selects the qualified filtered-linear provider for a same-column INT32 comparison plus affine SUM/COUNT plan; its 5M-row development gate measured 2.399x versus unfused ATen. Other numeric types and the generic scalar-loop provider still require `required`. CUDA and ROCm continue through the unfused ATen path until portable AOT providers meet the same gate.

Public connections default to at most 8 CPU threads and a 6 GB DuckDB memory limit. For workload runs, also pass `--temp-directory .duckdb-tmp/<run-name>` so spills stay bounded and out of source control. The current correctness and performance acceptance datasets are ClickBench 1M and TPC-H SF1; larger 10M/SF10 experiments are deferred.

## Workloads

### ClickBench

Prepare a bounded prefix of the official ClickBench data:

```bash
.venv/bin/python test_workloads/TPCH/prepare_clickbench.py \
  --sample-rows 1000000 \
  --output test_workloads/TPCH/generate_data/hits-small-1000000.csv \
  --force
```

Run and verify the 43 canonical SQL queries:

```bash
TQEX_REQUIRE_LIBTORCH=1 .venv/bin/python test_workloads/TPCH/verify_clickbench.py \
  --device cuda:0 \
  --queries all \
  --database test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb \
  --hits-csv test_workloads/TPCH/generate_data/hits-small-1000000.csv \
  --oracle-db test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb
```

### TPC-H

Generate a canonical DuckDB database using the pinned local `tpch` extension:

```bash
.venv/bin/python -m test_workloads.tpch.prepare_tpch \
  --scale-factor 1 \
  --database /tmp/tpch-sf1.duckdb
```

Verify all 22 canonical SQL queries in DuckDB baseline mode:

```bash
.venv/bin/python -m test_workloads.tpch.verify_tpch \
  --database /tmp/tpch-sf1.duckdb \
  --mode duckdb \
  --queries all
```

Use `--mode tqex-gpu --require-native` to generate the native support-gap matrix. Completion requires the same 22 queries to pass at SF1 in both TQEX modes, then separately clear the all-query dual-baseline performance gate.

## Verification

```bash
make -C native test
.venv/bin/python -m pytest -q \
  test/test_sql_cli.py \
  test_workloads/TPCH/test_duckdb_execution_modes.py \
  test_workloads/TPCH/test_duckdb_whole_query_execution.py \
  test_workloads/tpch/test_prepare_tpch.py \
  test_workloads/tpch/test_tpch_harness.py
```

GPU-required tests use `TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0` and must run outside restricted GPU sandboxes.

## Documentation and community

- [Architecture](docs/architecture.md)
- [SQL interface](docs/sql-interface.md)
- [Benchmark methodology](docs/benchmarks.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Roadmap](docs/roadmap.md)
- [Contributing](CONTRIBUTING.md)
- [Support](SUPPORT.md)
- [Security](SECURITY.md)
- [Changelog](CHANGELOG.md)
- [Citation](CITATION.cff)

TQEX is licensed under the [Apache License 2.0](LICENSE).
