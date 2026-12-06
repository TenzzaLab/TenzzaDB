# Architecture

**TenzzaDB *(formerly TQEX)*** is a general-purpose GPU analytical SQL engine combining **DuckDB 1.3.0** (SQL frontend, catalog, logical optimization, and transparent CPU fallback) with **Oracle-verified Two-Tier Kernel Fusion**, a **Kernel Selection Optimizer**, and an **Adaptive GPU Column Store** supporting both **NVIDIA CUDA** and **AMD ROCm HIP**. *(Internal extension, C ABI, and telemetry symbols retain the `tqex` prefix.)*

For the complete 1-to-1 list of supported C ABI operators, dispatchers, encodings, and `operator_family` telemetry names, see the [Operator Support Matrix](operator-support-matrix.md). To add a new fused GPU kernel, see [Extending Kernels](extending-kernels.md).

---

## High-Level Execution Flow

```mermaid
flowchart TD
    SQL["Standard SQL (CLI / Python API / SQL File)"]
    DUCK_FE["DuckDB 1.3.0 Frontend (Parser, Binder, Catalog, Logical Optimizer)"]
    HOOK["TenzzaDB Optimizer Hook & Kernel Selection Optimizer (tqex_optimizer_hook.cpp, native_plan.cpp)"]
    DECISION{"Whole-Query Native Support?"}
    SUBTREE{"mode=auto & >=100K-row Eligible Leaf Subtree?"}
    FALLBACK["DuckDB 1.3.0 CPU Plan (kernel_tier: duckdb_fallback, operator_family: duckdb)"]
    LEAF_GPU["DuckDB Plan + Childless PhysicalTqexSubtree Leaf (kernel_tier: fused, subtree_grouped_fixed_multi_agg)"]
    ROOT["Childless PhysicalTqexExecution (0 DuckDB physical children)"]
    TIER1["Tier 1: fused (AOT TileLang .cu/.hip + Resident GPU Column Store + Streaming GPU/Storage Fast Paths)"]
    TIER2["Tier 2: tcr_pipeline (Composable TCR/ATen Ops, AST-Driven Joins & Multi-Hash Stage Graphs)"]
    STORE["Adaptive GPU Column Store (COL_FIXED + 64K ZoneMaps, COL_VARCHAR_DICT, COL_VARCHAR_COMP Raw FSST)"]
    OUT["DuckDB Result Chunks + 72-Column tqex_hook_status()"]
    ORACLE["DuckDB 1.3.0 SQL Oracle (Tie-Aware Verifier & Random SQL Differential Fuzzer)"]

    SQL --> DUCK_FE
    DUCK_FE --> HOOK
    HOOK --> DECISION
    DECISION -->|"--mode duckdb or unsupported under --mode auto"| SUBTREE
    SUBTREE -->|"No (or --mode duckdb / <100K rows)"| FALLBACK
    SUBTREE -->|"Yes (CTE/Window/UNION/INTERSECT/JOIN/HAVING leaves)"| LEAF_GPU
    DECISION -->|"Supported (or fail closed under --require-native)"| ROOT
    ROOT -->|"Matching topology, types, encodings & --read-only residency"| TIER1
    ROOT -->|"General multi-stage / CPU / writable / fallback-free native"| TIER2
    TIER1 <--> STORE
    LEAF_GPU <--> STORE
    FALLBACK --> OUT
    LEAF_GPU --> OUT
    TIER1 --> OUT
    TIER2 --> OUT
    OUT -.->|"Continuous Oracle Differential Verification"| ORACLE
```

---

## Core Architectural Contracts

### 1. Whole-Query Engine Ownership & `--mode auto` GPU Subtree Pushdown

DuckDB 1.3.0 parses, binds, resolves catalog metadata, and runs logical optimization. `duckdb_extension/src/tqex_optimizer_hook.cpp` inspects the optimized `LogicalOperator` tree and lowers it into either:

- an immutable, fully supported `NativePlan` installed behind a single **childless** `PhysicalTqexExecution` (`native_physical_children == 0`); or
- a structured `TqexSupportDecision` (`TqexSupportCode` + reason + plan path).

TenzzaDB never splices DuckDB physical operators underneath `PhysicalTqexExecution`. Under `--mode tqex-gpu`, `--mode tqex-hybrid`, and `--require-native`, strict whole-query ownership is enforced: unsupported plans fail closed before execution with a stable support code (such as `NATIVE_PLAN_UNAVAILABLE`, `UNSUPPORTED_EXPRESSION`, or `GPU_IMPLEMENTATION_UNAVAILABLE`) and zero silent fallback.

Under `--mode auto` (when `!require_native` and whole-query lowering declines a complex top-level topology such as CTEs, analytical Window functions, `UNION ALL`, `INTERSECT`, multi-way `JOIN`, or complex `HAVING`), `TryPushDownGpuSubtrees` (`duckdb_extension/src/tqex/logical_tqex_subtree.cpp`) walks the post-optimizer logical plan and replaces eligible `>= 100K`-row read-only DuckDB leaf aggregations and single-key `COUNT(*)` Top-N subtrees with **childless** `LogicalTqexSubtree` / `PhysicalTqexSubtree` leaf sources:

- **Zero LibTorch (`FAST_ONLY`) & Shared VRAM**: `PhysicalTqexSubtree` shares the exact same `ComputeGpuTableHash` and resident `COL_FIXED` GPU column store as whole-query fused operators, dispatching Pattern A leaf multi-aggregations to `res_grouped_fixed_multi_agg`, ungrouped `COUNT(DISTINCT)` to `res_distinct_i64`, and Pattern B single-key `TOP_N` over `GROUP BY k -> COUNT(*)` to `res_fixed_count_topn`.
- **Fail-safe & Observable**: Successful GPU subtree execution reports `kernel_tier = "fused"`, `operator_family = "subtree_grouped_fixed_multi_agg"`. If VRAM or cardinality caps (`rc == -2`) are exceeded, `PhysicalTqexSubtree` falls back cleanly to an exact in-process CPU scan (`subtree_cpu_fallback`). Plans without eligible leaf subtrees run untouched in DuckDB (`kernel_tier = "duckdb_fallback"`, `operator_family = "duckdb"`). Controlled via `TQEX_GPU_SUBTREE_PUSHDOWN` (default `1`) and `TQEX_GPU_SUBTREE_MIN_ROWS` (default `100000`).

Prepared statements store their immutable `NativePlan` (or `PhysicalTqexSubtree` leaves) directly on their physical plan. Execution telemetry (`selected_engine`, `kernel_tier`, `operator_family`) is refreshed cleanly across TenzzaDB-native, GPU-subtree, and DuckDB-fallback `EXECUTE` calls without leaking stale state or self-wiping on `SELECT * FROM tqex_hook_status()`.

### 2. Oracle-Verified Two-Tier Kernel Fusion (M:N Over SQL Operators)

Analytical SQL queries span a spectrum from memory-bandwidth-bound scans/aggregations over 100M+ rows to multi-way joins, subqueries, and decimal arithmetic. Rather than forcing every query into either a rigid monolithic kernel or dozens of small per-operator tensor launches, TenzzaDB maps SQL operators **M:N** across two complementary native tiers inside `PhysicalTqexExecution`:

#### Tier 1 (`kernel_tier = "fused"`): Coarse-Grained AOT TileLang & GPU Column-Store Kernels

- **25 AOT-compiled TileLang kernels** authored once in `native/tilelang/tcr_fused_ops.py` and lowered ahead-of-time via `native/tilelang/generate_kernels.py` into both `native/src/tqex_tl_tcr_generated_cuda.cu` (NVIDIA CUDA) and `native/src/tqex_tl_tcr_generated_hip.hip` (AMD ROCm HIP). There is **zero** runtime Python, TVM, or TileLang dependency in the compiled C++ libraries.
- **17 resident GPU column-store operators** (`native/include/tqex_gpu_column_store_c_api.h`, organized strictly by general SQL operator family across `tqex_gpu_column_store.hip`, `tqex_gpu_grouped_distinct_pair.hip`, `tqex_gpu_string_grouped_agg.hip`, `tqex_gpu_filtered_topn_grouped.hip`, and `tqex_gpu_grouped_multi_agg.hip`) plus **8 streaming pinned-async TileLang APIs** (`native/include/tqex_tcr_fused_c_api.h`) and **streaming GPU / storage metadata fast paths** (`duckdb_extension/src/tqex/execution/*.inc`).
- **Zero-LibTorch fast library**: All TileLang and resident GPU column-store kernels compile into both `libtqex_rocm_fast.so` (zero LibTorch linkage) and `libtqex_libtorch.so`. Queries executing purely through Tier 1 run in `FAST_ONLY` mode without loading LibTorch.
- **Strict AMD ROCm & CUDA portability**: All hand-written `.hip` sources compile for both CUDA and AMD ROCm through `native/src/tqex_gpu_compat.hpp`, avoid CUDA-only warp-sync intrinsics and 32-bit warp masks (wave32/wave64 safe), avoid device spin-wait locks, and are guarded by `scripts/ci/check_rocm_portability.py`.

#### Tier 2 (`kernel_tier = "tcr_pipeline"`): Fine-Grained Composable TCR Operators & Stage Graphs

When a supported query uses multi-table joins, complex expressions, exact `DECIMAL` arithmetic, writable / `:memory:` tables, or CPU execution (`--mode tqex-hybrid --device cpu`), `PhysicalTqexExecution` executes through composable C++20 TCR / ATen operators (`native/src/tqex_*_c_api.cpp`):

- **Typed Stage Graph (`STAGE_GRAPH`)**: `duckdb_extension/src/tqex/native_stage_graph.cpp` validates a shape-driven DAG of scans, filters, persistent hash build/probe stages (INNER / LEFT / SEMI / ANTI / MARK / EXISTS), resident expression/decimal evaluation, composite 1–8 key grouping (using exact base-257 TCR VARCHAR dictionaries where NULL and `''` remain distinct), multi-key ordering, Top-N/limit/offset, and late materialization.
- **AST-Driven Join-Aggregate Lowering (`PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE` / `JOIN_UNGROUPED_AGGREGATE`)**: `duckdb_extension/src/tqex/native_plan.cpp` extracts table scans, join keys, column bindings, range/date bounds, string prefixes, ratios, and boolean expression trees purely from the DuckDB logical plan AST — with **zero** hardcoded table names, physical column indices, or query literals (enforced by `scripts/ci/check_anti_hack.py`).
- **Prepared Replay & Expression Fusion**: Read-only resident replay caches (`column_page_cache`, `lex_dictionary_cache`, `stage_scan_cache`, `joined_result_cache`, `aggregate_batch_cache`) and optional CPU filtered-linear expression fusion (`--fusion auto|required`) accelerate repeated execution while keeping the unfused TCR path available as an exact semantic reference.

### 3. Adaptive GPU Column Store & Encodings

`duckdb_extension/src/tqex/execution/gpu_column_store_loader.inc` lazily populates the VRAM column store (`native/src/tqex_gpu_column_store.hip`) on `--read-only` checkpointed DuckDB tables, keyed by `(table_hash, row_count, col_idx)` and bounded by an LRU VRAM manager:

- **`COL_FIXED` + 64K-Row ZoneMaps**: Contiguous 1B/2B/4B/8B device buffers for `TINYINT`, `SMALLINT`, `INTEGER`, `DATE`, `BIGINT`, `TIMESTAMP`, and `TIMESTAMP_TZ`, optional validity bitmaps (allocated only when NULLs exist), and host-side per-64K-row `(min, max)` ZoneMaps enabling O(1) block pruning for point lookups, filtered Top-N, and selective grouped Top-N.
- **`COL_VARCHAR_DICT` (Automatic Streaming GPU Global Dictionary)**: Streams DuckDB persistent dictionary segments, raw FSST segments, or flat UTF-8 rows directly into lock-free GPU global dictionaries (`dict_builder_*`), turning string grouping, distinct counting, and substring matching into integer-code operations and 256-entry Boyer-Moore-Horspool dictionary bitmask scans.
- **`COL_VARCHAR_COMP` (Zero-CPU-Decode Raw FSST + Segment Dictionaries)**: Uploads compressed FSST streams and symbol tables directly to GPU for device-side decoding and substring filtering without decompressing strings on the CPU.
- **`COL_VARCHAR_FLAT`**: Contiguous UTF-8 bytes, offsets, and per-row lengths for flat uncompressed strings.
- **Late Payload Materialization**: Narrow candidate pipelines (e.g., `res_filtered_topn`, `res_point_select_i64`) compute winning row IDs on GPU and deep-copy wide projected payload columns from DuckDB storage only for the final `LIMIT + OFFSET` rows.

### 4. Kernel Selection Optimizer & Out-of-Box Capacity Defaults

- **Priority Dispatch**: Inside `PhysicalTqexExecution::GetData`, the Kernel Selection Optimizer evaluates exact storage metadata fast paths (`storage_pruned_empty`, `storage_minmax`), resident GPU column-store operators (`tl_fused_scan.inc`, `gpu_grouped_distinct_pair_scan.inc`, `gpu_string_grouped_scan.inc`, `gpu_filtered_topn_grouped_scan.inc`), streaming GPU fused operators (`numeric_count_scan.inc`, `fused_length_avg_scan.inc`, `int_distinct_scan.inc`, `fixed_scan_reduce.inc`, `compact_count_scan.inc`, `compact_case_scan.inc`, `pair_stats_scan.inc`, `streamed_text_min_scan.inc`, `sparse_fixed_count_scan.inc`, `sparse_filtered_scan.inc`), and finally the composable `tcr_pipeline` executor.
- **Zero Tuning Required (`"tuned": "no"`)**: Virtual admission ceilings (see [Operator Support Matrix §7](operator-support-matrix.md#7-out-of-box-engine-capacity-defaults-tuned-no)) default to full-scale capacities (up to 268M groups/rows, 40–64 GiB virtual caps) so 100M-row queries execute out-of-the-box without custom `TQEX_*` tuning environment variables.
- **Multi-GPU SM Auto-Detection**: `native/Makefile` and `native/CMakeLists.txt` automatically detect the attached GPU compute capability via PyTorch / `nvidia-smi` (falling back to multi-arch `75;80;86;89;90` when building without an attached GPU, while honoring explicit `CUDA_ARCH_LIST`).

### 5. Execution Modes & Roadmap Boundary

| Mode | Current Scope |
|---|---|
| `duckdb` | Complete DuckDB 1.3.0 CPU execution and independent SQL correctness oracle. |
| `auto` *(default)* | Whole-query ownership first (childless `PhysicalTqexExecution` in `fused` or `tcr_pipeline`); when whole-query lowering declines a complex query (CTE, Window, `UNION ALL`, `INTERSECT`, `JOIN`, `HAVING`), offloads eligible `>= 100K`-row read-only leaf aggregations/Top-N onto GPU via childless `PhysicalTqexSubtree` (`subtree_grouped_fixed_multi_agg`), falling back cleanly to DuckDB CPU (`duckdb_fallback`) otherwise. |
| `tqex-gpu` | Required-native whole-query GPU execution across CUDA / AMD ROCm (`cuda:N`); preserves childless `PhysicalTqexExecution` and never silently downgrades to CPU. |
| `tqex-hybrid` | Childless whole-query native execution placed on the selected GPU or CPU device. General multi-fragment GPU-to-GPU / CPU-GPU join & window exchange remains on the [Roadmap](roadmap.md). |

---

## Source Map

| Path | Responsibility |
|---|---|
| `tqex/connection.py`, `tqex/cli.py` | Thin DuckDB 1.3.0 connection driver, Linux `RTLD_GLOBAL` symbol export, `tenzza` / `tqex` console CLI, recovery hints |
| `duckdb_extension/src/tqex_optimizer_hook.cpp` | Whole-query engine selection, prepare/execute hooks, 72-column `tqex_hook_status()` (`kernel_tier`, `operator_family`) |
| `duckdb_extension/src/tqex/native_plan.cpp` | General AST-driven DuckDB logical-plan lowering |
| `duckdb_extension/src/tqex/native_stage_graph.cpp` | Typed multi-stage DAG validator and descriptor model |
| `duckdb_extension/src/tqex/physical_tqex_execution.cpp` | Childless whole-query physical execution root and Kernel Selection Optimizer dispatch |
| `duckdb_extension/src/tqex/logical_tqex_subtree.cpp` | Post-optimizer `--mode auto` leaf GPU subtree pushdown (`LogicalTqexSubtree` / childless `PhysicalTqexSubtree`) |
| `duckdb_extension/src/tqex/execution/` | Resident GPU loaders (`gpu_column_store_loader.inc`), fused fast paths (`*.inc`), prepared window/cache helpers |
| `native/include/` | Device-neutral C ABI declarations (zero LibTorch/DuckDB C++ objects across the boundary) |
| `native/src/` | Portable CUDA/ROCm GPU column store & fused operators (`*.hip`), AOT TileLang kernels (`tqex_tl_tcr_generated*`), C++20 TCR/ATen operators |
| `native/tilelang/` | TileLang PrimFunc definitions (`tcr_fused_ops.py`), dual-backend AOT generator (`generate_kernels.py`), and kernel unit tests (`test_tcr_fused_ops.py`) |
| `scripts/ci/` | Anti-hack, ROCm portability, and TileLang codegen synchronization lint guards |
| `benchmarks/clickbench/` | Drop-in `ClickHouse/ClickBench`-compatible suite, 3-stage tie-aware SQL oracle (`verify_oracle.py`), and `ClickBench/random/` widening harness |
| `legacy/` | Retired pre-native Python engine prototype (archived; zero active imports) |
