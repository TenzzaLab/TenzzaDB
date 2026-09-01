# TQEX

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.3.0-yellow.svg)](requirements.txt)

**SQL-first whole-query execution with DuckDB and LibTorch on CPU and GPU.**

[简体中文](README.zh-CN.md) · [Architecture](docs/architecture.md) · [SQL interface](docs/sql-interface.md) · [Benchmarks](docs/benchmarks.md) · [Roadmap](docs/roadmap.md)

This English README is the authoritative source of truth. `README.zh-CN.md` is an optional translation.

This repository ships a source-only Python package. The wheel does not bundle the DuckDB extension or the LibTorch native library. Build them locally, then let `tqex.connect()` discover the extension in the repo build tree or point `TQEX_DUCKDB_EXTENSION` at a built `tqex_planner.duckdb_extension` file.

TQEX uses DuckDB for SQL parsing, binding, catalog access, and logical optimization. At prepare time, one engine owns the complete query:

- `duckdb`: the complete DuckDB CPU plan;
- `tqex-gpu`: one childless TQEX plan whose relational compute runs in LibTorch CUDA;
- `tqex-hybrid`: one childless TQEX plan scheduled across TQEX's own LibTorch CPU/GPU fragments;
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
| Canonical TPC-H 22 harness | 22/22 PASS in DuckDB mode; native support gaps are machine-readable | `test_workloads/tpch/` |
| LibTorch native primitives/C ABI | Verified on CPU and RTX 4090 | `native/`, native tests |
| C++ vs legacy Python development signal | ClickBench 1M Q2: 22.50x, Q3: 11.57x, Q5: 6.76x, Q21: 3.78x on RTX 4090; these are provisional small-scale regressions, not final 2x acceptance | [machine-readable result](docs/benchmarks/clickbench-1m-native-vs-python.json) |
| TPC-H SF10 Q6 performance slice | **Verified:** 12.99x in `tqex-gpu` and 15.09x in `tqex-hybrid` versus legacy Python under the same warm-residency, 8-core, RTX 4090 contract | [machine-readable evidence](docs/benchmarks/tpch-sf10-q6-native-vs-python.json) |
| Complete ClickBench native execution | In progress | Current ClickBench 1M SQL required-native support: GPU 37/43, hybrid 37/43, zero mismatch and zero fallback. Q1-Q8, Q20, Q21, and Q30 also pass on official 10M; Q9-Q17, Q20-Q27, Q30-Q34, Q36-Q39, and Q41-Q43 are the current passing set. The remaining Q18, Q19, Q28, Q29, Q35, and Q40 are fail-closed |
| Complete TPC-H native execution | In progress | SF1 required-native coverage is 2/22: canonical Q6 and Q14 pass in pure GPU and hybrid modes with zero fallback. Q6 also passes SF10; [Q14 remains at the SF1 validation stage](docs/benchmarks/tpch-q14-sf1-native-support.json) |
| TPC-H SF10 and ClickBench 10M | Maximum correctness and final >=2x-vs-Python scale gates; all runs cap CPU use at 8 cores | [design spec](docs/superpowers/specs/2026-08-30-sql-native-dual-workload-engine-design.md) |

The former child-driven native `AVG` splice has been removed. Every public TQEX mode now uses a childless whole-query root; CPU work in hybrid mode belongs to TQEX, not DuckDB fallback. The current scan adapter uses DuckDB's table-function binding only for storage reads. Supported fixed-width and byte-oriented string predicates execute on resident LibTorch/ATen batches; unsupported semantics are rejected rather than delegated to DuckDB. For read-only, auto-commit Q6-shaped plans, a bounded 4 GiB single-entry cache keeps raw morsels on the selected ATen device after warm-up and resets their selection masks before reuse. Other plans and writable connections continue through the streaming scan path.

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
                    +------ bounded exchange ---+
                                  |
                                  v
                           DuckDB result chunks
```

See [docs/architecture.md](docs/architecture.md) for current and target boundaries, the hybrid runtime, and why partial DuckDB/TQEX execution is forbidden.

## Quickstart

### Prerequisites

- Linux
- Python 3.11+
- CMake, Ninja, and a C++ compiler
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

Public connections default to at most 8 CPU threads and a 6 GB DuckDB memory limit. For workload runs, also pass `--temp-directory .duckdb-tmp/<run-name>` so spills stay bounded and out of source control. Development correctness is completed at ClickBench 1M and TPC-H SF1 before any query is promoted to the final 10M/SF10 gates.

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
  --scale-factor 0.01 \
  --database /tmp/tpch-sf001.duckdb
```

Verify all 22 canonical SQL queries in DuckDB baseline mode:

```bash
.venv/bin/python -m test_workloads.tpch.verify_tpch \
  --database /tmp/tpch-sf001.duckdb \
  --mode duckdb \
  --queries all
```

Use `--mode tqex-gpu --require-native` to generate the native support-gap matrix. Completion requires the same 22 queries to pass at SF10 in both TQEX modes.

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
