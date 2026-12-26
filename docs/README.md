# TenzzaDB Documentation

The top-level [README](../README.md) is the authoritative project overview for **TenzzaDB** — a lightweight, VRAM-friendly GPU runtime extension for DuckDB (**Apple Silicon Metal 4 · NVIDIA CUDA · AMD ROCm**) designed for open-lakehouse cold/hot analytics and AI agents' 29x trial-and-error loops. Use this index to jump straight to the guide you need.

## Use TenzzaDB

| Goal | Guide |
|---|---|
| Drop-in SQL / Python / AI Agent quickstart & source build | [Quickstart](../README.md#30-second-drop-in-start) |
| Use `tenzza sql` CLI, `tenzza.enable()` / `tenzza.connect()`, 26-column observer-safe `tenzza_status()`, `tenzza_reclaim()`, and Wave A VRAM / remote-cache settings | [SQL Interface](sql-interface.md) |
| Check every supported GPU/CPU operator, compressed encoding, 12 pure-C11 ABI headers, `kernel_tier`, and `operator_family` | [Operator Support Matrix](operator-support-matrix.md) |
| Diagnose `LAZY_READY` / `MISSING_ENGINE_LIBRARY` / `NO_GPU_DEVICE`, PyTorch/vLLM GPU coexistence, Metal 4 / CUDA / ROCm builds, or `--require-native` issues | [Troubleshooting](troubleshooting.md) |

Standard DuckDB SQL is the only public query interface — zero custom syntax and zero proprietary format lock-in. Benchmark query IDs only select bundled canonical SQL and never choose specialized production paths.

## Understand the Engine

- [Architecture](architecture.md) covers DuckDB integration, the **4-Tier Performance Architecture**, the **EXPR `E0`–`E5` Six-Tier Ladder**, the **12 Pure-C11 ABI Headers** (`engine/include/tenzza_*.h`), the **7-Pillar `verification/` Platform**, DuckDB protocol reuse + GPU governance layers, and Apple Silicon Metal 4 / UMA boundaries.
- [Operator Support Matrix](operator-support-matrix.md) provides 1-to-1 coverage of all 12 pure-C11 ABI headers (`engine/include/tenzza_*.h`), the pure 27-slot `TenzzaColumnStoreAPI` vtable, offline TileLang AOT kernels (`engine/tilelang/`), supported compressed encodings, 26-column `tenzza_status()`, 9-column `tenzza_storage_stats()`, 8-column `tenzza_admission_stats()`, and `--require-native` failure codes.
- [Roadmap](roadmap.md) tracks the v2 foundation baseline (CUDA, ROCm, and Apple Silicon Metal 4) and the **vNext Wave A–D** evolution alongside permanent non-scope boundaries.

## Extend & Contribute

- [Extending TenzzaDB with a New GPU Kernel or Physical Variant](extending-kernels.md) gives the step-by-step workflow to author a TileLang PrimFunc or portable HIP/Metal kernel, regenerate dual-backend sources, register general topology/encoding matching + telemetry, and pass all CI guards (`check_anti_hack.py`, `check_rocm_portability.py`, `check_code_hygiene.py`, `check_tilelang_codegen.py`) and 4-tier verification gates.
- [Contributing](../CONTRIBUTING.md) covers repository conventions, root `Makefile` targets, CI lint guards, verification expectations, and commit/data hygiene.
- [Repository Guidelines](../AGENTS.md) provide concise engineering rules for automated agents working in this repository.
- [Implementation Notes](implementation-notes/) retain focused historical engineering notes.

## Verification, Benchmarks & Release Staging

- [Benchmark Methodology & Multi-Workload Verification](benchmarks.md) covers the 7-pillar `verification/` platform (`differential/`, `plan_fuzz/`, `variants/`, `chaos/`, `generalization/`, `workloads/`, `perf_gate/`), verified ClickBench 100M, `ClickBench/random/` vs ClickHouse, committed v2 RTX 4090 results (`aa38b26`/`f88fb7d`/`eb4e125`), Apple Silicon M5 Metal 4 live verification (`2d686d6`: `11/11` `ctest`, ClickBench 10M, TPC-H SF10, Random 30Q @ 10M), VRAM/binary footprint transparency, and clearly separated Wave A–B engineering targets.
- [Drop-In ClickBench Suite](../benchmarks/clickbench/README.md) documents the `ClickHouse/ClickBench`-compatible runner, 3-stage tie-aware SQL oracle (`verify_oracle.py`), and `run_random_vs_clickhouse.py`.
- Validated official ClickBench 100M & `ClickBench/random/` result JSONs live under [`benchmarks/clickbench/results/`](../benchmarks/clickbench/results/).
- [GitHub About & Website Staging Blueprint](github-about-and-website-staging.md) holds the locally staged GitHub `About` copy, the real zero-build bilingual static site architecture for canonical sibling repo `TenzzaLab/tenzzadb-website` (`index.html`, `styles.css`, `site.js`, `mascot*.webp`), stale `/website/` cleanup plan, and the mandatory `WA-10` Release-Staging Truthfulness Gate checklist.

## Project & Community

- [Changelog](../CHANGELOG.md)
- [Support](../SUPPORT.md)
- [Security Policy](../SECURITY.md)
- [Code of Conduct](../CODE_OF_CONDUCT.md)
- [Citation](../CITATION.cff)
- [Apache License 2.0](../LICENSE)

English documentation is authoritative. [README.zh-CN.md](../README.zh-CN.md) provides a Chinese overview without duplicating volatile per-query tables.
