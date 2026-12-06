# Roadmap

TQEX has evolved from its early Python/LibTorch prototype into a general-purpose GPU analytical SQL engine built on DuckDB 1.3.0, Oracle-verified Two-Tier Kernel Fusion, and an Adaptive GPU Column Store. This roadmap separates completed architecture from honest open engineering milestones.

---

## Completed Milestones

- **Whole-Query DuckDB 1.3.0 Integration & Public CLI**: Childless `PhysicalTqexExecution`, thin `tqex.connect()` driver, `.venv/bin/tqex sql` console entrypoint, 72-column `tqex_hook_status()` with `kernel_tier` and `operator_family`, zero self-wipe, zero prepared-statement leak, and actionable CLI recovery hints.
- **Oracle-Verified Two-Tier Kernel Fusion (`fused` + `tcr_pipeline`)**:
  - **Tier 1 (`fused`)**: 25 AOT-compiled TileLang kernels (dual-backend CUDA `.cu` & AMD ROCm `.hip`, zero runtime Python/TVM dependency) and 16 resident GPU column-store operators (`tqex_gpu_column_store_c_api.h`) organized strictly by general SQL operator family, compiling cleanly into zero-LibTorch `libtqex_rocm_fast.so`.
  - **Tier 2 (`tcr_pipeline`)**: AST-driven join-aggregate lowerers (zero table/column/literal hardcoding), typed multi-hash `STAGE_GRAPH` pipelines (INNER / LEFT / SEMI / ANTI / MARK / EXISTS), exact 128-bit `DECIMAL` arithmetic, and composite 1–8 key grouping with exact NULL vs `''` semantics.
- **Adaptive GPU Column Store & Out-of-Box Scale**: Lazy `--read-only` VRAM residency for `COL_FIXED` (+ 64K-row ZoneMaps), automatic streaming GPU global dictionaries (`COL_VARCHAR_DICT`), raw GPU-decoded FSST (`COL_VARCHAR_COMP`), late payload materialization, multi-GPU SM auto-detection, and full-scale default capacity caps (`"tuned": "no"`).
- **Multi-Workload Verification & Governance**:
  - ClickBench 100M (43/43 PASS, `0.225 s` RTX 4090 / `0.308 s` Colab A100-80GB SOTA baseline) plus drop-in `benchmarks/clickbench/` suite, 3-stage tie-aware SQL oracle, and `ClickBench/random/` vs ClickHouse widening harness.
  - TPC-H SF1 **22/22 PASS** in both `tqex-gpu` and `tqex-hybrid` with zero fallbacks.
  - Deterministic Random Schema & SQL Differential Fuzzer (`test/test_random_sql_fuzz.py`) and CI purity guards (`check_anti_hack.py`, `check_rocm_portability.py`, `check_tilelang_codegen.py`).
  - Pre-native Python engine retired cleanly to [`legacy/`](../legacy/README.md).

---

## Active Engineering Roadmap

### 1. Multi-Fragment Hybrid CPU-GPU Execution & Bounded Exchange
- **Current status**: `tqex-hybrid` executes a single childless native plan on the selected GPU or CPU backend; per-fragment CPU-GPU placement and bounded `NativeExchange` queues are **not yet implemented**.
- **Goal**: Add a costed fragment-placement pass over `NativePlan` / `STAGE_GRAPH` that partitions operators across GPU and CPU workers based on cardinality, selectivity, VRAM headroom, and transfer bytes, connected by bounded pinned-memory queues and explicit stream/event synchronization.

### 2. `aarch64` Hardware Verification & Official ClickBench Submission Readiness
- **Current status**: Verified on x86_64 Linux hosts (NVIDIA RTX 4090, Google Colab A100) and AMD ROCm Linux builds; native **`aarch64` hardware benchmarking** (e.g., Grace Hopper GH200 / ARM64 servers required for upstream ClickBench cross-architecture portability) is **not yet completed**.
- **Goal**: Validate clean `make setup && make build && make test` and full ClickBench 100M runs on `aarch64` Linux hardware.

### 3. Broader SQL Coverage in Tier 1 & Tier 2
- Extend native lowering and GPU operators to cover SQL shapes that currently fall back cleanly to DuckDB under `--mode auto`:
  - Analytical window functions (`OVER (PARTITION BY ... ORDER BY ...)`)
  - Non-recursive and recursive CTE materialization / sharing
  - General unbounded `ORDER BY` and multi-way outer/anti join optimization on GPU
  - Broader expression fusion across CUDA/ROCm for arbitrary arithmetic, `CASE`, regex/prefix/suffix, and temporal extract expressions.

### 4. TPC-H Performance Acceleration (Tier 1 Fused Join-Aggregate Kernels)
- Extend the zero-LibTorch TileLang / resident GPU column-store operators from single-table analytical scans to multi-table star/snowflake joins and `DECIMAL(18/38)` aggregations so TPC-H SF1/SF10/SF100 reach the same memory-bandwidth efficiency already demonstrated on ClickBench 100M.

### 5. Out-of-Core Streaming, Multi-GPU Scaling & Prebuilt Packaging
- Out-of-core GPU streaming and automatic VRAM spilling for datasets exceeding single-GPU memory without sacrificing warm resident speed.
- Multi-GPU partitioned execution over NVLink / xGMI.
- Prebuilt binary wheels and versioned GitHub Releases bundling `tqex_planner.duckdb_extension` and `libtqex_rocm_fast.so` for common CUDA and ROCm toolchains.
