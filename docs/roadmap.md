# Roadmap

**TenzzaDB *(formerly TQEX)*** has evolved from its early Python/LibTorch prototype into a general-purpose GPU analytical SQL engine built on DuckDB 1.3.0, Oracle-verified Two-Tier Kernel Fusion, and an Adaptive GPU Column Store. This roadmap separates completed architecture from honest open engineering milestones.

---

## Completed Milestones

- **Whole-Query DuckDB 1.3.0 Integration & Public CLI**: Childless `PhysicalTqexExecution`, thin `tqex.connect()` driver, `.venv/bin/tenzza sql` & `.venv/bin/tqex sql` console entrypoints, 72-column `tqex_hook_status()` with `kernel_tier` and `operator_family`, zero self-wipe, zero prepared-statement leak, and actionable CLI recovery hints.
- **Oracle-Verified Two-Tier Kernel Fusion (`fused` + `tcr_pipeline`) & Leaf GPU Subtree Pushdown**:
  - **Tier 1 (`fused`)**: 25 AOT-compiled TileLang kernels (dual-backend CUDA `.cu` & AMD ROCm `.hip`, zero runtime Python/TVM dependency) and **17** resident GPU column-store operators (`tqex_gpu_column_store_c_api.h`, including `res_grouped_fixed_multi_agg`) organized strictly by general SQL operator family, compiling cleanly into zero-LibTorch `libtqex_rocm_fast.so`.
  - **General Single-Table Leaf GPU Subtree Pushdown (`LogicalTqexSubtree` / `PhysicalTqexSubtree`)**: Under `--mode auto` (`!require_native`), complex DuckDB plans (CTEs, Window functions, `UNION ALL`, `INTERSECT`, `JOIN`, `HAVING`) automatically offload `>= 100K`-row read-only fixed-column leaf aggregations and single-key `COUNT(*)` Top-N onto the resident GPU column store (`subtree_grouped_fixed_multi_agg`, `FAST_ONLY`, zero LibTorch, fail-safe CPU fallback), cutting `ClickBench/random/` wall time from `60.583 s` to **`36.474 s`** (beating 32-core ClickHouse `52.268 s` by **`1.43x`** and reducing widening from `4.78x` to **`2.28x`**).
  - **Tier 2 (`tcr_pipeline`)**: AST-driven join-aggregate lowerers (zero table/column/literal hardcoding), typed multi-hash `STAGE_GRAPH` pipelines (INNER / LEFT / SEMI / ANTI / MARK / EXISTS), exact 128-bit `DECIMAL` arithmetic, and composite 1–8 key grouping with exact NULL vs `''` semantics.
- **Adaptive GPU Column Store & Out-of-Box Scale**: Lazy `--read-only` VRAM residency for `COL_FIXED` (+ 64K-row ZoneMaps), automatic streaming GPU global dictionaries (`COL_VARCHAR_DICT`), raw GPU-decoded FSST (`COL_VARCHAR_COMP`), late payload materialization, multi-GPU SM auto-detection, and full-scale default capacity caps (`"tuned": "no"`).
- **Multi-Workload Verification & Governance**:
  - ClickBench 100M official protocol (RTX 4090 24 GB: **`0.251 s`** hot / **`4.88 ms`** shifted geomean, 43/43 Oracle PASS, 43/43 `FAST_ONLY`, **`28.1x`** faster than same-machine 32-core ClickHouse `7.055 s`; Colab A100-80GB SOTA baseline `0.308 s` / `5.56 ms` & post-refactor auto-SM-8.0 `0.330 s` / `6.02 ms`), plus validated head-to-head `ClickBench/random/` (`20261112`) vs 32-core ClickHouse (**90/90 ok**, `random_gap = 0.5634`, `1.77x` faster shifted geomean, **Challenger PASS `widening = 2.28x`**).
  - TPC-H SF1 **22/22 PASS** in both `tqex-gpu` and `tqex-hybrid` with zero fallbacks (plus SF0.01 CPU CI 22/22 PASS).
  - Deterministic Random Schema & SQL Differential Fuzzer (`test/test_random_sql_fuzz.py`, including GPU subtree pushdown coverage) and CI purity guards (`check_anti_hack.py`, `check_rocm_portability.py`, `check_tilelang_codegen.py`).
  - Pre-native Python engine retired cleanly to [`legacy/`](../legacy/README.md).

---

## Active Engineering Roadmap

### 1. Multi-Fragment Hybrid CPU-GPU Execution & GPU-to-GPU Join/Window Exchange
- **Current status**: Single-table leaf GPU subtree pushdown (`LogicalTqexSubtree` / `PhysicalTqexSubtree`) is now shipped and verified under `--mode auto`, while `tqex-hybrid` executes a single childless native plan on the selected GPU or CPU backend. General **multi-fragment GPU-to-GPU join/window exchange** and costed CPU-GPU fragment placement over bounded `NativeExchange` queues are **not yet implemented**.
- **Goal**: Add a costed fragment-placement pass over `NativePlan` / `STAGE_GRAPH` and multi-operator GPU pipelines so joins, window functions, and intermediate CTEs exchange GPU-resident buffers directly across fragments without host round-trips, alongside bounded pinned-memory CPU-GPU queues and explicit stream/event synchronization.

### 2. `aarch64` Hardware Verification & Official ClickBench Submission Readiness
- **Current status**: Verified on x86_64 Linux hosts (NVIDIA RTX 4090, Google Colab A100) and AMD ROCm Linux builds; native **`aarch64` hardware benchmarking** (e.g., Grace Hopper GH200 / ARM64 servers required for upstream ClickBench cross-architecture portability) is **not yet completed**.
- **Goal**: Validate clean `make setup && make build && make test` and full ClickBench 100M runs on `aarch64` Linux hardware.

### 3. Broader SQL Coverage & `ClickBench/random/` Production Gate (`<= 2.0x` Widening)
- Extend native GPU lowering and `LogicalTqexSubtree` pushdown beyond fixed-column leaf aggregations to cover remaining SQL shapes (bringing `ClickBench/random/` widening from `2.28x` Challenger PASS under the `<= 2.0x` Production gate):
  - Native GPU analytical window functions (`OVER (PARTITION BY ... ORDER BY ...)`) and non-leaf CTE sharing
  - String-key / `LIKE` / regex / `COALESCE` / arithmetic expressions inside GPU subtree pushdown
  - General unbounded `ORDER BY` and multi-way outer/anti join optimization on GPU
  - Broader expression fusion across CUDA/ROCm for arbitrary arithmetic, `CASE`, regex/prefix/suffix, and temporal extract expressions.

### 4. TPC-H Performance Acceleration (Tier 1 Fused Join-Aggregate Kernels)
- Extend the zero-LibTorch TileLang / resident GPU column-store operators from single-table analytical scans to multi-table star/snowflake joins and `DECIMAL(18/38)` aggregations so TPC-H SF1/SF10/SF100 reach the same memory-bandwidth efficiency already demonstrated on ClickBench 100M.

### 5. Out-of-Core Streaming, Multi-GPU Scaling & Prebuilt Packaging
- Out-of-core GPU streaming and automatic VRAM spilling for datasets exceeding single-GPU memory without sacrificing warm resident speed.
- Multi-GPU partitioned execution over NVLink / xGMI.
- Prebuilt binary wheels and versioned GitHub Releases bundling `tqex_planner.duckdb_extension` and `libtqex_rocm_fast.so` for common CUDA and ROCm toolchains.
