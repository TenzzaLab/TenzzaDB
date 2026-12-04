# TQEX

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![CI](https://github.com/TenzzaLab/TQEX/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TQEX/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.3.0-yellow.svg)](requirements.txt)

**A SQL-first query engine that uses DuckDB as its frontend and LibTorch/ATen as its C++ CPU/GPU execution backend.**

[简体中文](README.zh-CN.md) · [Documentation](docs/README.md) · [Architecture](docs/architecture.md) · [Benchmarks](docs/benchmarks.md) · [Contributing](CONTRIBUTING.md)

This English README is the authoritative source of truth. [README.zh-CN.md](README.zh-CN.md) is an optional translation.

TQEX accepts SQL, lets DuckDB parse, bind, catalog, and logically optimize it, then gives the complete query to exactly one engine. A native query becomes one childless `PhysicalTqexExecution` backed by C++20 LibTorch/ATen; TQEX never splices DuckDB physical operators into a native plan.

## Quickstart

TQEX is currently a source-only Python package. Use Linux, Python 3.11+, CMake, Ninja, a C++20 compiler, and a matching CUDA or ROCm toolchain for `tqex-gpu`:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install cmake ninja pytest
git clone --depth 1 --branch v1.3.0 https://github.com/duckdb/duckdb.git third_party/duckdb
git clone --depth 1 --branch v1.3.0 https://github.com/duckdb/extension-ci-tools.git third_party/extension-ci-tools
```

Build the native backend and DuckDB extension:

```bash
make -C native
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
```

On Linux with ROCm-enabled LibTorch and the HIP toolchain (CMake 3.21+), `make -C native` builds `libtqex_rocm_fast.so` beside `libtqex_libtorch.so`, including when upgrading an old OFF cache. Keep both in `native/build`; no library path overrides are needed. For a reference build, pass `TQEX_ROCM_STRING_KERNELS=OFF` to make or export it in the environment. A subsequent ordinary ROCm make enables the kernels again.

On Linux the extension resolves DuckDB symbols from the host wheel. Linking a private copy of DuckDB into the extension gives built-in functions a different identity and can disable native scans even when query results still match.

Run SQL through the complete DuckDB CPU plan:

```bash
.venv/bin/python -m tqex sql \
  --mode duckdb \
  --cpu-threads 8 \
  --query "SELECT 40 + 2 AS answer"
```

Require the complete native CUDA path and display its execution status:

```bash
.venv/bin/python -m tqex sql \
  --mode tqex-gpu \
  --device cuda:0 \
  --read-only \
  --require-native \
  --show-status \
  --query "SELECT 42 AS answer"
```

The wheel does not bundle the DuckDB extension or LibTorch native library. `tqex.connect()` discovers a repository build, or `TQEX_DUCKDB_EXTENSION` can name a built `tqex_planner.duckdb_extension` file. See the [SQL interface](docs/sql-interface.md) for SQL files, result formats, the Python API, and connection settings.

## How it works

```text
SQL / SQL file
      |
      v
DuckDB parser -> binder -> logical optimizer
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
                         C++ LibTorch / ATen
                           |              |
                          CPU            CUDA
                                  |
                                  v
                         DuckDB result chunks
```

The public input is SQL. Query IDs only select bundled benchmark SQL. Unsupported `--require-native` plans fail at prepare time with a stable support reason instead of falling back after execution starts. Read the [architecture guide](docs/architecture.md) for the lowering, runtime, and ownership contracts.

### Execution modes

| Mode | Complete-query owner | Current behavior |
|---|---|---|
| `duckdb` | DuckDB | Executes the complete DuckDB CPU plan and provides the independent baseline. |
| `tqex-gpu` | TQEX | Executes supported relational compute through LibTorch CUDA; it never downgrades to CPU. |
| `tqex-hybrid` | TQEX | Owns one childless plan currently placed on a LibTorch CPU or CUDA backend. Per-fragment CPU-GPU placement and bounded exchanges are not yet claimed as implemented. |
| `auto` | DuckDB or TQEX | Selects one whole-query engine at prepare time; it does not create a cross-engine operator tree. |

## Verified status

TQEX is migrating the legacy Python plan orchestrator to the C++/LibTorch backend. Correctness coverage and performance acceptance are deliberately reported separately:

| Workload | Required-native correctness | Current performance gate |
|---|---|---|
| ClickBench 1M | 43/43 in both `tqex-gpu` and `tqex-hybrid`, matching the DuckDB oracle with zero fallback | Open: every query must reach at least 2x versus both the master-era Python TQEX baseline and DuckDB CPU |
| TPC-H SF1 | 22/22 in both `tqex-gpu` and `tqex-hybrid`, matching the DuckDB oracle with zero fallback | Open: every query must reach at least 2x versus both required baselines |

The [benchmark methodology and result index](docs/benchmarks.md) distinguish the current all-query gate from dated development slices, including Q6/Q10/Q14 profiling. Historical ClickBench reports through the legacy Python migration path remain evidence, not current native performance acceptance. ClickBench 10M and TPC-H SF10 are deferred scaling studies; do not run the known-unsafe all-query ClickBench 100M verifier.

Pure-GPU performance measurements use a warm-resident-data contract: untimed setup may populate the selected CUDA device, while timed samples must prove that no scan admission or host-to-device append is charged. Runtime support for bounded streaming is a separate execution capability. All acceptance runs use at most eight CPU cores and a 6 GB limit per DuckDB connection.

## Project layout

```text
TQEX/
├── tqex/                    # Public Python SQL API and `python -m tqex` CLI
├── duckdb_extension/        # DuckDB optimizer hook, native lowering, and childless root
│   └── src/tqex/            # NativePlan, stage graph, backend bridge, physical execution
├── native/                  # C++20 LibTorch/ATen operators and C ABI
│   ├── include/             # Public C ABI declarations
│   └── src/                 # Tensor operator implementations
├── src/                     # Legacy Python engine retained for migration/baselines
├── test_workloads/TPCH/     # Historical path containing ClickBench tools and native tests
├── test_workloads/tpch/     # Canonical TPC-H data, SQL, oracle, and query tests
├── test/                    # Public contracts plus inherited profiling experiments
├── docs/                    # Architecture, SQL, benchmarks, roadmap, troubleshooting
└── third_party/             # Version-matched DuckDB extension build dependencies
```

Key entry points:

- `tqex/connection.py` and `tqex/cli.py`: public SQL connection and CLI;
- `duckdb_extension/src/tqex_optimizer_hook.cpp`: whole-query selection and prepare finalization;
- `duckdb_extension/src/tqex/native_plan.cpp`: generic DuckDB-plan lowering;
- `duckdb_extension/src/tqex/native_stage_graph.cpp`: typed native stage graph;
- `duckdb_extension/src/tqex/physical_tqex_execution.cpp`: childless execution root;
- `native/include/` and `native/src/`: device-neutral C ABI and LibTorch/ATen operators.

## Workloads

ClickBench uses the historical `test_workloads/TPCH/` path; canonical TPC-H uses `test_workloads/tpch/`. The current acceptance datasets are ClickBench 1M and TPC-H SF1.

```bash
# Prepare a bounded ClickBench input.
.venv/bin/python test_workloads/TPCH/prepare_clickbench.py \
  --sample-rows 1000000 \
  --output test_workloads/TPCH/generate_data/hits-small-1000000.csv \
  --force

# Generate canonical TPC-H SF1 data.
.venv/bin/python -m test_workloads.tpch.prepare_tpch \
  --scale-factor 1 \
  --database /tmp/tpch-sf1.duckdb
```

Use the commands in the [benchmark guide](docs/benchmarks.md) to verify all 43 or 22 queries and produce machine-readable reports. Do not replace complete-query SQL with production hand-written query pipelines.

## Development

Run the smallest relevant test first, then the boundary suite:

```bash
make -C native test
.venv/bin/python -m pytest -q \
  test/test_sql_cli.py \
  test/test_duckdb_tqex_bridge.py \
  test_workloads/TPCH/test_duckdb_execution_modes.py \
  test_workloads/TPCH/test_duckdb_whole_query_execution.py
```

GPU-required tests set `TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0` and need real GPU access. The production backend uses C++20; maintainers can run `make -C native canary-cxx23` as the warning-clean forward-compatibility canary.

Start with [Contributing](CONTRIBUTING.md) for the component map, native operator workflow, verification expectations, and evidence rules.

## Documentation and community

- [Documentation index](docs/README.md)
- [Architecture](docs/architecture.md)
- [SQL interface](docs/sql-interface.md)
- [Benchmark methodology](docs/benchmarks.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Roadmap](docs/roadmap.md)
- [Support](SUPPORT.md)
- [Security](SECURITY.md)
- [Changelog](CHANGELOG.md)
- [Citation](CITATION.cff)

TQEX is maintained by TenzzaLab and licensed under the [Apache License 2.0](LICENSE).
