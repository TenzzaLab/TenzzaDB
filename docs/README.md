# TenzzaDB Documentation

The top-level [README](../README.md) is the authoritative project overview for **TenzzaDB *(formerly TQEX)*** and the shortest path from zero to a verified GPU SQL query. Use this index to jump directly to the guide you need.

## Use TenzzaDB

| Goal | Guide |
|---|---|
| Build from source and run your first SQL query | [Quickstart](../README.md#quickstart-zero-to-query) |
| Run TenzzaDB on a Google Colab GPU with zero local setup | [Colab Quickstart Notebook](../notebooks/tqex_gpu_quickstart.ipynb) |
| Use the `tenzza` / `tqex` CLI, Python API, modes, defaults, and 72-column status snapshot | [SQL Interface](sql-interface.md) |
| Check every supported GPU/CPU operator, encoding, `kernel_tier`, and `operator_family` | [Operator Support Matrix](operator-support-matrix.md) |
| Resolve build, CUDA/ROCm, `--read-only`, or `--require-native` issues | [Troubleshooting](troubleshooting.md) |

SQL is the only public query interface. Benchmark query IDs only select bundled canonical SQL and never choose specialized production paths.

## Understand the Engine

- [Architecture](architecture.md) walks through DuckDB 1.3.0 integration, the Kernel Selection Optimizer, Oracle-verified Two-Tier Kernel Fusion (`fused` vs `tcr_pipeline`), the Adaptive GPU Column Store (`COL_FIXED` + ZoneMaps, `COL_VARCHAR_DICT`, raw GPU FSST), and `duckdb_fallback`.
- [Operator Support Matrix](operator-support-matrix.md) provides 1-to-1 coverage of every resident C ABI operator in `native/include/tqex_gpu_column_store_c_api.h`, every TileLang/streaming fused fast path, every `NativePlanKind`, `--read-only` residency rules, and `--require-native` failure codes.
- [Roadmap](roadmap.md) documents completed milestones alongside honest open roadmap work (including multi-fragment hybrid CPU-GPU exchange and `aarch64` hardware benchmarks).
- [Legacy Python Engine Archive](../legacy/README.md) documents the retired pre-native Python prototype moved under `legacy/` (zero active imports).

## Extend & Contribute

- [Extending TenzzaDB with a New Fused GPU Kernel](extending-kernels.md) gives the step-by-step workflow to author a TileLang PrimFunc or portable HIP kernel, regenerate dual-backend CUDA/ROCm sources, register general topology/encoding matching + telemetry, and pass all verification gates.
- [Contributing](../CONTRIBUTING.md) covers repository conventions, root `Makefile` targets, CI lint guards (`check_anti_hack.py`, `check_rocm_portability.py`, `check_tilelang_codegen.py`), verification expectations, and commit/data hygiene.
- [Repository Guidelines](../AGENTS.md) provide concise constraints for automated engineering agents working in this repository.
- [Implementation Notes](implementation-notes/) retain focused engineering notes (e.g., [2026-08-31-fused-where-select.md](implementation-notes/2026-08-31-fused-where-select.md)).

## Verification & Benchmarks

- [Benchmark Methodology & Multi-Workload Verification](benchmarks.md) covers Random Schema/SQL Differential Fuzzing, Ad-hoc Parquet SQL, TPC-H SF1 22/22, ClickBench 100M, and `ClickBench/random/` vs ClickHouse widening verification.
- [Drop-In ClickBench Suite](../benchmarks/clickbench/README.md) documents the `ClickHouse/ClickBench`-compatible runner, 3-stage tie-aware SQL oracle (`verify_oracle.py`), and `run_random_vs_clickhouse.py`.
- [ClickBench 100M GPU SOTA Hot Run Report](benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md) records the pre-compression baseline (`0.225 s` RTX 4090 / `0.308 s` Colab A100-80GB); validated Run 2 (`2026-12-06`) official-protocol (`8.1018 s` Cold / `0.1966 s` Hot on RTX 4090; `6.058 s` warm / `18.670 s` cold-disk on AMD MI300X) and `ClickBench/random/` vs ClickHouse (`31.054 s` vs `49.379 s`, `widening = 1.75×`, `level = "production"`) artifacts live under `benchmarks/clickbench/results/20261206/`, while historical pre-schema JSON dumps are archived under `docs/benchmarks/archive/`.

## Project & Community

- [Changelog](../CHANGELOG.md)
- [Support](../SUPPORT.md)
- [Security Policy](../SECURITY.md)
- [Code of Conduct](../CODE_OF_CONDUCT.md)
- [Citation](../CITATION.cff)
- [Apache License 2.0](../LICENSE)

English documentation is authoritative. [README.zh-CN.md](../README.zh-CN.md) provides a Chinese overview without duplicating volatile per-query tables.
