# TenzzaDB Documentation

The top-level [README](../README.md) is the authoritative project overview for **TenzzaDB** and the shortest path from zero to a verified GPU SQL query. Use this index to jump directly to the guide you need.

## Use TenzzaDB

| Goal | Guide |
|---|---|
| Build from source and run your first SQL query | [Quickstart](../README.md#quickstart) |
| Use the `tenzza` CLI, Python API (`tenzza.enable()` / `tenzza.connect()`), modes, defaults, and 26-column `tenzza_status()` | [SQL Interface](sql-interface.md) |
| Check every supported GPU/CPU operator, encoding, 12 pure-C11 ABI headers, `kernel_tier`, and `operator_family` | [Operator Support Matrix](operator-support-matrix.md) |
| Resolve build, CUDA/ROCm, `--read-only`, or `--require-native` issues | [Troubleshooting](troubleshooting.md) |

SQL is the only public query interface. Benchmark query IDs only select bundled canonical SQL and never choose specialized production paths.

## Understand the Engine

- [Architecture](architecture.md) covers DuckDB 1.3.0 integration, the **4-Tier Performance Architecture**, the **EXPR `E0`–`E5` Six-Tier Ladder**, the **12 Pure-C11 ABI Headers** (`engine/include/tenzza_*.h`), the **7-Pillar `verification/` Platform**, DuckDB protocol reuse + ~350-LOC GPU governance layers, and zero-cost Apple Silicon Metal / UMA architectural boundaries.
- [Operator Support Matrix](operator-support-matrix.md) provides 1-to-1 coverage of all 12 pure-C11 ABI headers (`engine/include/tenzza_*.h`), the pure 27-slot `TenzzaColumnStoreAPI` vtable, the 5 active TileLang AOT kernels (`engine/tilelang/`), supported compressed encodings, 26-column `tenzza_status()`, 9-column `tenzza_storage_stats()`, and `--require-native` failure codes.
- [Roadmap](roadmap.md) documents the M1–M7 v2 Clean-Cut implementation roadmap and the post-M7 **M8 Apple Silicon Mac (Metal 4 / UMA)** roadmap alongside permanent non-scope boundaries.

## Extend & Contribute

- [Extending TenzzaDB with a New GPU Kernel or Physical Variant](extending-kernels.md) gives the step-by-step workflow to author a TileLang PrimFunc or portable HIP kernel, regenerate dual-backend CUDA/ROCm sources, register general topology/encoding matching + telemetry, and pass all CI guards (`check_anti_hack.py`, `check_rocm_portability.py`, `check_code_hygiene.py`, `check_tilelang_codegen.py`) and 4-tier verification gates.
- [Contributing](../CONTRIBUTING.md) covers repository conventions, root `Makefile` targets, CI lint guards, verification expectations, and commit/data hygiene.
- [Repository Guidelines](../AGENTS.md) provide concise engineering rules for automated agents working in this repository.
- [Implementation Notes](implementation-notes/) retain focused historical engineering notes.

## Verification & Benchmarks

- [Benchmark Methodology & Multi-Workload Verification](benchmarks.md) covers the 7-pillar `verification/` platform (`differential/`, `plan_fuzz/`, `variants/`, `chaos/`, `generalization/`, `workloads/`, `perf_gate/`), TPC-H SF1 22/22, ClickBench 100M, and `ClickBench/random/` vs ClickHouse widening verification.
- [Drop-In ClickBench Suite](../benchmarks/clickbench/README.md) documents the `ClickHouse/ClickBench`-compatible runner, 3-stage tie-aware SQL oracle (`verify_oracle.py`), and `run_random_vs_clickhouse.py`.
- Validated official ClickBench 100M & `ClickBench/random/` result JSONs live under [`benchmarks/clickbench/results/`](../benchmarks/clickbench/results/).

## Project & Community

- [Changelog](../CHANGELOG.md)
- [Support](../SUPPORT.md)
- [Security Policy](../SECURITY.md)
- [Code of Conduct](../CODE_OF_CONDUCT.md)
- [Citation](../CITATION.cff)
- [Apache License 2.0](../LICENSE)

English documentation is authoritative. [README.zh-CN.md](../README.zh-CN.md) provides a Chinese overview without duplicating volatile per-query tables.
