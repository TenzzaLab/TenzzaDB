# Roadmap

**TenzzaDB *(formerly TQEX)*** has evolved from its early Python/LibTorch prototype into a general-purpose, single-GPU analytical SQL engine built as a DuckDB 1.3.0 extension with Oracle-verified Two-Tier Kernel Fusion, compressed GPU execution (`P0 + P1 + P2`), and an Adaptive GPU Column Store. This roadmap separates delivered milestones from Next-Gen Architecture & P3 Roadmap work and permanent non-scope boundaries.

---

## Completed Milestones

- **Whole-Query DuckDB 1.3.0 Integration & Public CLI**: Childless `PhysicalTqexExecution`, thin `tqex.connect()` driver, `.venv/bin/tenzza sql` & `.venv/bin/tqex sql` console entrypoints, unchanged 72-column `tqex_hook_status()` (`kernel_tier` + `operator_family`), dedicated 7-column `tqex_storage_stats()` diagnostic table function, zero self-wipe, zero prepared-statement leak, and actionable CLI recovery hints.
- **Cold Run System Optimization & GPU Compressed Computation (`P0 + P1 + P2`)**:
  - **P0 — Zero-Pin Pruning, Predicate-First Late Materialization, `GpuSparseRgCache` & Exact Unordered-`LIMIT`**: `< 1 ms` zero-patch `RowGroupPruner` over `RowGroup::GetStatistics(col)`, cost/selectivity-ordered predicate-first chaining (`fixed/ZoneMap -> <> '' -> LIKE -> NOT LIKE -> payload`), Top-K ZoneMap-ordered RowGroup pruning with strict `>` / `<` tie safety, unified-LRU per-RowGroup `GpuSparseRgCache` (zero query-result caching), and 2-path exact unordered `GROUP BY ... LIMIT K [OFFSET M]` (aggregate-free early-stop vs 2-pass RowGroup-pruned global counting).
  - **P1 — Pre-Warmed `4 × 32 MiB` `PinnedRingPool` & `COL_VARCHAR_NATIVE_COMP`**: Pre-warmed 128 MiB pinned slab partitioned into 4 independently lockable 32 MiB slots with 4 dedicated disjoint streams/events, 8-thread parallel persistent segment reading, ping-pong async H2D, `LocalDict` with GPU-precomputed `local_entry_weights`, register-only early-exit `FSST` kernels with separate byte `STRLEN` (`sym_len[256]`) vs UTF-8 codepoint `LENGTH` (`sym_utf8_len[256]`) and `sym_has_newline[4]`, backwards in-block `Uncompressed` VARCHAR with per-segment `> 4 KB` overflow fail-closed, exact upper-bound heavy-hitter sketches, and optional exact byte-verified lazy GPU 64-bit hash side-index.
  - **P2 — `COL_FIXED_COMP`, 2-Tier GPU Execution, Single-Instance Store & Lock-Free LRU**: Persistent `Constant`, `RLE` (with trailing `run_length == 0` and strict `!seg_has_null` absorbed-NULL guards), 4-mode `BitPacking` (`CONSTANT`, `CONSTANT_DELTA`, `FOR`, `DELTA_FOR`, unaligned-safe wave32/wave64 warp unpack), and `Uncompressed` + per-segment validity bitmasks (clean per-RowGroup fail-closed for `ALP`/`ROARING`/transient); Tier A direct compressed & per-segment RLE run-skipping kernels + Tier B `0.3–1.0 ms` GPU warp-unpack (`lazy_flat`) / 2M-row VRAM scratch tile streaming unified with `LogicalTqexSubtree`; single-instance `FastGpuColumnStoreAPI()`, global lock hierarchy (`upload_stripes[ascending] -> PinnedRingPool -> Scratch().mu -> Store().mu`, out-of-lock `hipFree`), and unified `TQEX_GPU_STORE_BUDGET_BYTES` LRU accounting.
- **Oracle-Verified Two-Tier Kernel Fusion (`fused` + `tcr_pipeline`) & Leaf GPU Subtree Pushdown**:
  - **Tier 1 (`fused`)**: 25 AOT-compiled TileLang kernels (dual-backend CUDA `.cu` & AMD ROCm `.hip`, zero runtime Python/TVM dependency) and **21** resident GPU column-store operators (**41** C ABI symbols in `tqex_gpu_column_store_c_api.h`) compiling cleanly into zero-LibTorch `libtqex_rocm_fast.so`.
  - **General Single-Table Leaf GPU Subtree Pushdown (`LogicalTqexSubtree` / `PhysicalTqexSubtree`)**: Under `--mode auto` (`!require_native`), complex DuckDB plans (CTEs, Window functions, `UNION ALL`, `INTERSECT`, `JOIN`, `HAVING`) automatically offload `>= 100K`-row read-only fixed-column leaf aggregations and single-key `COUNT(*)` Top-N onto the unified `COL_FIXED_COMP` / `COL_FIXED` GPU column store (`subtree_grouped_fixed_multi_agg`, `FAST_ONLY`, zero LibTorch, fail-safe CPU fallback), cutting `ClickBench/random/` wall time from `60.583 s` to **`36.474 s`** (beating 32-core ClickHouse `52.268 s` by **`1.43x`** and reducing widening from `4.78x` to **`2.28x`**).
  - **Tier 2 (`tcr_pipeline`)**: AST-driven join-aggregate lowerers (zero table/column/literal hardcoding), typed multi-hash `STAGE_GRAPH` pipelines (INNER / LEFT / SEMI / ANTI / MARK / EXISTS), exact 128-bit `DECIMAL` arithmetic, and composite 1–8 key grouping with exact NULL vs `''` semantics.
- **Multi-Workload Verification & Governance**:
  - ClickBench 100M official protocol (RTX 4090 24 GB baseline: **`0.251 s`** hot / **`4.88 ms`** shifted geomean, 43/43 Oracle PASS, 43/43 `FAST_ONLY`, **`28.1x`** faster than same-machine 32-core ClickHouse `7.055 s`; Colab A100-80GB SOTA baseline `0.308 s` / `5.56 ms` & post-refactor auto-SM-8.0 `0.330 s` / `6.02 ms`; post-P0+P1+P2 multi-GPU Cold+Hot results synced after final acceptance runs), plus validated head-to-head `ClickBench/random/` (`20261112`) vs 32-core ClickHouse (**90/90 ok**, `random_gap = 0.5634`, `1.77x` faster shifted geomean, **Challenger PASS `widening = 2.28x`**).
  - TPC-H SF1 **22/22 PASS** in both `tqex-gpu` and `tqex-hybrid` with zero fallbacks (plus SF0.01 CPU CI 22/22 PASS).
  - Deterministic Random Schema & SQL Differential Fuzzer (`test/test_random_sql_fuzz.py`) and CI purity guards (`check_anti_hack.py`, `check_rocm_portability.py`, `check_tilelang_codegen.py`).
  - Pre-native Python engine retired cleanly to [`legacy/`](../legacy/README.md).

---

## Next-Gen Architecture & P3 Roadmap

### 1. Async Storage I/O (`io_uring`), Direct Parquet / Vortex GPU Reader & `cuFile` GPUDirect Storage
- **`io_uring` Asynchronous Disk I/O**: Replace synchronous pread/buffer-pool block fetches during cold scans with batched `io_uring` async prefetch overlapped directly with `PinnedRingPool` DMA rings.
- **Direct Parquet / Vortex GPU Reader + Cascaded GPU Block Decompression**: Accelerate direct `read_parquet(...)` and Vortex tables without pre-ingesting into `.duckdb`, streaming compressed Parquet/Vortex column pages directly to VRAM for GPU-side RLE/BitPacking/Dictionary/LZ4/Snappy/Zstd/FSST cascaded decompression.
- **GPUDirect Storage (`cuFile`)**: Optional direct NVMe-to-VRAM DMA path on supported Linux kernels and enterprise GPUs to bypass host page-cache copies entirely on cold scans.

### 2. Multi-Stream `ScratchArenaPool`, Unified `Fragment IR` / `KernelRegistry` & Multi-Fragment Hybrid CPU-GPU Execution
- **Multi-Stream `ScratchArenaPool`**: Replace the single serialized `GpuScratchArena` (`Scratch().mu`) with a pooled multi-stream arena allocator so high-QPS concurrent workloads (`parallel=4..16`) execute independent GPU kernels concurrently without arena serialization.
- **Unified `Fragment IR` & `KernelRegistry`**: Consolidate Tier 1 fused operators, `LogicalTqexSubtree` pushdown, and Tier 2 `STAGE_GRAPH` dispatch behind one declarative `Fragment IR` and costed `KernelRegistry` to simplify adding new operators and eliminate duplicated lowering logic.
- **Multi-Fragment Hybrid CPU-GPU Execution & GPU-to-GPU Join/Window Exchange**: Add a costed fragment-placement pass over `Fragment IR` / `STAGE_GRAPH` so multi-way joins, window functions, and intermediate CTEs exchange GPU-resident buffers directly across fragments without host round-trips, alongside bounded pinned-memory CPU-GPU queues.

### 3. Writable-Table Incremental Cache Invalidation, Query Cancellation & Clean OOM-to-CPU Fallback
- **Writable-Table Incremental Cache Invalidation**: Track per-RowGroup commit versions / row-group epochs so writable DuckDB tables can safely benefit from `COL_FIXED_COMP` / `COL_VARCHAR_NATIVE_COMP` residency while automatically invalidating only modified RowGroups on `INSERT`/`UPDATE`/`DELETE`.
- **Cooperative Query Cancellation & Clean OOM-to-CPU Fallback**: Propagate `ClientContext::interrupted` cleanly into long-running GPU upload/kernel loops, and recover gracefully from mid-execution VRAM OOM (`hipErrorMemoryAllocation`) by releasing transient scratch allocations and falling back cleanly to exact DuckDB CPU execution under `--mode auto`.

### 4. Broader SQL Coverage, `ClickBench/random/` Production Gate (`<= 2.0x`) & TPC-H Tier 1 Acceleration
- Extend native GPU lowering and `LogicalTqexSubtree` pushdown beyond fixed-column leaf aggregations to bring `ClickBench/random/` widening from `2.28x` (Challenger PASS) under the `<= 2.0x` Production gate:
  - Native GPU analytical window functions (`OVER (PARTITION BY ... ORDER BY ...)`) and non-leaf CTE sharing
  - String-key / `LIKE` / regex / `COALESCE` / arithmetic expressions inside GPU subtree pushdown
  - General unbounded `ORDER BY` and multi-way outer/anti join optimization on GPU
- Extend Tier 1 zero-LibTorch TileLang / compressed GPU column-store kernels to multi-table star/snowflake joins and `DECIMAL(18/38)` aggregations so TPC-H SF1/SF10/SF100 match ClickBench memory-bandwidth efficiency.

### 5. `aarch64` Hardware Verification & Prebuilt Packaging
- **`aarch64` Hardware Verification**: Validate clean `make setup && make build && make test` and full ClickBench 100M runs on `aarch64` Linux hardware (e.g., Grace Hopper GH200 / ARM64 servers required for upstream ClickBench cross-architecture portability).
- **Prebuilt Releases**: Publish prebuilt binary wheels and versioned GitHub Releases bundling `tqex_planner.duckdb_extension` and `libtqex_rocm_fast.so` for common CUDA and ROCm toolchains.

---

## Permanent Non-Scope

To keep TenzzaDB lightweight, embeddable, and maintainable, the following remain explicitly **out of scope**:

- **Single-GPU DuckDB Extension Only**: TenzzaDB is designed strictly as an in-process single-GPU DuckDB extension — not a distributed cluster engine or multi-node MPP database.
- **No Custom GPU-to-NVMe Spill Engine**: Tight VRAM budgets are handled via unified LRU eviction (`TQEX_GPU_STORE_BUDGET_BYTES`), 2M-row VRAM scratch tile streaming, and clean CPU fallback — TenzzaDB will not build a custom GPU-to-NVMe external spill storage engine.
- **No Standalone Database Daemon**: TenzzaDB runs embedded inside DuckDB client processes (`tqex.connect()` / `tenzza sql` / `LOAD 'tqex_planner'`), never as an always-on standalone database server daemon.
