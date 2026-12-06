# Architecture

**TenzzaDB *(formerly TQEX)*** is a general-purpose GPU analytical SQL engine combining **DuckDB 1.3.0** (SQL frontend, catalog, logical optimization, and transparent CPU fallback) with **Oracle-verified Two-Tier Kernel Fusion**, a **Kernel Selection Optimizer**, and a **Compressed Adaptive GPU Column Store** supporting both **NVIDIA CUDA** and **AMD ROCm HIP**. *(Internal extension, C ABI, and telemetry symbols retain the `tqex` prefix.)*

For the complete 1-to-1 list of supported C ABI operators, dispatchers, DuckDB 1.3.0 compression encodings, and `operator_family` telemetry names, see the [Operator Support Matrix](operator-support-matrix.md). To add a new fused GPU kernel, see [Extending Kernels](extending-kernels.md).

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
    PRUNE["P0 Host RowGroupPruner (<1 ms zero-pin stats) + Predicate-First Late Materialization"]
    RING["P1 Pre-Warmed 4x32 MiB PinnedRingPool + 8-Thread Parallel Persistent Segment Reader"]
    TIER1["Tier 1: fused (AOT TileLang .cu/.hip + Compressed GPU Column Store + Streaming Fast Paths)"]
    TIER2["Tier 2: tcr_pipeline (Composable TCR/ATen Ops, AST-Driven Joins & Multi-Hash Stage Graphs)"]
    STORE["Single-Instance Adaptive GPU Column Store (COL_FIXED_COMP 2-Tier, COL_VARCHAR_NATIVE_COMP, GpuSparseRgCache, COL_FIXED, COL_VARCHAR_DICT)"]
    OUT["DuckDB Result Chunks + 72-Column tqex_hook_status() + 7-Column tqex_storage_stats()"]
    ORACLE["DuckDB 1.3.0 SQL Oracle (Tie-Aware Verifier & Random SQL Differential Fuzzer)"]

    SQL --> DUCK_FE
    DUCK_FE --> HOOK
    HOOK --> DECISION
    DECISION -->|"--mode duckdb or unsupported under --mode auto"| SUBTREE
    SUBTREE -->|"No (or --mode duckdb / <100K rows)"| FALLBACK
    SUBTREE -->|"Yes (CTE/Window/UNION/INTERSECT/JOIN/HAVING leaves)"| LEAF_GPU
    DECISION -->|"Supported (or fail closed under --require-native)"| ROOT
    ROOT -->|"Matching topology, types, encodings & --read-only residency"| PRUNE
    PRUNE --> RING
    RING --> TIER1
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

- **Zero LibTorch (`FAST_ONLY`) & Unified Compressed VRAM**: `PhysicalTqexSubtree` routes through the same single-instance `FastGpuColumnStoreAPI()`, global `ScopedGpuUploadStripes`, `ComputeGpuTableHash`, and resident `COL_FIXED_COMP` / `COL_FIXED` GPU column store as whole-query fused operators — dispatching Pattern A leaf multi-aggregations to `res_grouped_fixed_multi_agg`, ungrouped `COUNT(DISTINCT)` to `res_distinct_i64`, and Pattern B single-key `TOP_N` over `GROUP BY k -> COUNT(*)` to `res_fixed_count_topn`.
- **Fail-safe & Observable**: Successful GPU subtree execution reports `kernel_tier = "fused"`, `operator_family = "subtree_grouped_fixed_multi_agg"`. If VRAM or cardinality caps (`rc == -2`) are exceeded, `PhysicalTqexSubtree` falls back cleanly to an exact in-process CPU scan (`subtree_cpu_fallback`). Plans without eligible leaf subtrees run untouched in DuckDB (`kernel_tier = "duckdb_fallback"`, `operator_family = "duckdb"`). Controlled via `TQEX_GPU_SUBTREE_PUSHDOWN` (default `1`) and `TQEX_GPU_SUBTREE_MIN_ROWS` (default `100000`).

Prepared statements store their immutable `NativePlan` (or `PhysicalTqexSubtree` leaves) directly on their physical plan. Execution telemetry (`selected_engine`, `kernel_tier`, `operator_family`) is refreshed cleanly across TenzzaDB-native, GPU-subtree, and DuckDB-fallback `EXECUTE` calls without leaking stale state or self-wiping on `SELECT * FROM tqex_hook_status()` or `SELECT * FROM tqex_storage_stats()`.

### 2. Oracle-Verified Two-Tier Kernel Fusion (M:N Over SQL Operators)

Analytical SQL queries span a spectrum from memory-bandwidth-bound scans/aggregations over 100M+ rows to multi-way joins, subqueries, and decimal arithmetic. Rather than forcing every query into either a rigid monolithic kernel or dozens of small per-operator tensor launches, TenzzaDB maps SQL operators **M:N** across two complementary native tiers inside `PhysicalTqexExecution`:

#### Tier 1 (`kernel_tier = "fused"`): Coarse-Grained AOT TileLang & Compressed GPU Column-Store Kernels

- **25 AOT-compiled TileLang kernels** authored once in `native/tilelang/tcr_fused_ops.py` and lowered ahead-of-time via `native/tilelang/generate_kernels.py` into both `native/src/tqex_tl_tcr_generated_cuda.cu` (NVIDIA CUDA) and `native/src/tqex_tl_tcr_generated_hip.hip` (AMD ROCm HIP). There is **zero** runtime Python, TVM, or TileLang dependency in the compiled C++ libraries.
- **21 resident GPU column-store operators** (`native/include/tqex_gpu_column_store_c_api.h`, 41 C ABI symbols total, organized strictly by general SQL operator family across `tqex_gpu_column_store.hip`, `tqex_gpu_fixed_comp.hip`, `tqex_gpu_varchar_native.hip`, `tqex_gpu_sparse_rg.hip`, `tqex_gpu_grouped_distinct_pair.hip`, `tqex_gpu_string_grouped_agg.hip`, `tqex_gpu_filtered_topn_grouped.hip`, and `tqex_gpu_grouped_multi_agg.hip`) plus **8 streaming pinned-async TileLang APIs** (`native/include/tqex_tcr_fused_c_api.h`) and **streaming GPU / storage metadata fast paths** (`duckdb_extension/src/tqex/execution/*.inc`).
- **Zero-LibTorch fast library**: All TileLang, `PinnedRingPool`, and resident GPU column-store kernels compile into both `libtqex_rocm_fast.so` (zero LibTorch linkage) and `libtqex_libtorch.so`. Queries executing purely through Tier 1 run in `FAST_ONLY` mode without loading LibTorch.
- **Strict AMD ROCm & CUDA portability**: All hand-written `.hip` sources compile for both CUDA and AMD ROCm through `native/src/tqex_gpu_compat.hpp` (including `hipStreamWaitEvent` and `hipEventQuery` compat wrappers), avoid CUDA-only warp-sync intrinsics and 32-bit warp masks (wave32/wave64 safe), avoid device spin-wait locks, and are guarded by `scripts/ci/check_rocm_portability.py`.

#### Tier 2 (`kernel_tier = "tcr_pipeline"`): Fine-Grained Composable TCR Operators & Stage Graphs

When a supported query uses multi-table joins, complex expressions, exact `DECIMAL` arithmetic, writable / `:memory:` tables, or CPU execution (`--mode tqex-hybrid --device cpu`), `PhysicalTqexExecution` executes through composable C++20 TCR / ATen operators (`native/src/tqex_*_c_api.cpp`):

- **Typed Stage Graph (`STAGE_GRAPH`)**: `duckdb_extension/src/tqex/native_stage_graph.cpp` validates a shape-driven DAG of scans, filters, persistent hash build/probe stages (INNER / LEFT / SEMI / ANTI / MARK / EXISTS), resident expression/decimal evaluation, composite 1–8 key grouping (using exact base-257 TCR VARCHAR dictionaries where NULL and `''` remain distinct), multi-key ordering, Top-N/limit/offset, and late materialization.
- **AST-Driven Join-Aggregate Lowering (`PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE` / `JOIN_UNGROUPED_AGGREGATE`)**: `duckdb_extension/src/tqex/native_plan.cpp` extracts table scans, join keys, column bindings, range/date bounds, string prefixes, ratios, and boolean expression trees purely from the DuckDB logical plan AST — with **zero** hardcoded table names, physical column indices, or query literals (enforced by `scripts/ci/check_anti_hack.py`).
- **Prepared Replay & Expression Fusion**: Read-only resident replay caches (`column_page_cache`, `lex_dictionary_cache`, `stage_scan_cache`, `joined_result_cache`, `aggregate_batch_cache`) and optional CPU filtered-linear expression fusion (`--fusion auto|required`) accelerate repeated execution while keeping the unfused TCR path available as an exact semantic reference.

---

## Cold Run System Optimization & GPU Compressed Computation (`P0 + P1 + P2`)

Persistent DuckDB 1.3.0 analytical tables store the overwhelming majority of values compressed on disk (`BitPacking`, `RLE`, `Constant`, `Dictionary`, `FSST`). Rather than scanning and CPU-decompressing entire tables before uploading flat buffers to VRAM, TenzzaDB's **P0 + P1 + P2** pipeline prunes RowGroups in sub-millisecond host metadata passes, streams persistent compressed segments directly over pre-warmed pinned DMA rings, and computes directly on compressed fixed and string representations in GPU memory — delivering cold-run and hot-run acceleration with **zero query-result caching** and **zero patches to `third_party/duckdb`**.

### P0: `< 1 ms` Zero-Pin `RowGroupPruner`, Predicate-First Late Materialization, `GpuSparseRgCache` & Exact Unordered-`LIMIT`

Implemented in `duckdb_extension/src/tqex/execution/row_group_pruner.hpp`, `gpu_filtered_topn_grouped_scan.inc`, `gpu_string_grouped_scan.inc`, and `native/src/tqex_gpu_sparse_rg.hip`:

1. **Zero-Patch, `< 1 ms` Zero-Pin `RowGroupPruner`**:
   - Obtains `RowGroupCollection &` cleanly from an RG-0 filter-column `TableScanState` (`rg0->GetCollection()`) with zero modifications to `third_party/duckdb`, then evaluates `RowGroup::GetStatistics(col_primary_idx)` across all RowGroups with **zero data block pins** on pruned RowGroups.
   - Enforces strict soundness invariants: checks `NumericStats::HasMinMax(stats)` before reading min/max bounds, verifies `rg->GetCommittedRowCount() == rg->count` (failing closed when uncommitted rows exist), uses dynamic `rg->start` / `rg->count` (never assuming a fixed 122,880-row group size), never falsely prunes all-NULL RowGroups under `IS NULL` (prunes only when `!CanHaveNull()`), prunes `IS NOT NULL` only when `!CanHaveNoNull()`, and conservatively retains RowGroups for `OR`, `LIKE`, non-monotonic, or unknown predicates.
2. **Cost/Selectivity-Ordered Predicate-First & Selective Row-ID Late Materialization**:
   - Evaluates filters in strict ascending cost order: (1) fixed / ZoneMap predicates → (2) cheap string emptiness/length filters (`<> ''`) → (3) positive `LIKE` → (4) `NOT LIKE` → (5) late payload materialization (`MIN`, `COUNT(DISTINCT)`, secondary `GROUP BY` strings) only on surviving RowGroups/rows.
   - For selective contains-grouped aggregations whose secondary predicates or payload columns are not yet VRAM-resident, `TryGpuContainsGrouped` pairs `ResFilteredTopN`'s unordered row-ID collector mode (`num_order_keys == 0`, up to `65536` matching row IDs) with direct segment-batched secondary filtering and winning Top-K payload fetches (falling back seamlessly to full-VRAM `res_contains_grouped_agg` on overflow or warm residency).
3. **Top-K ZoneMap-Ordered RowGroup Pruning (`OrderRowGroupsForTopK`)**:
   - For filtered `ORDER BY fixed_col [ASC|DESC] LIMIT K [OFFSET M]` without `GROUP BY`, orders surviving RowGroups by `rg_min` (ASC) or `rg_max` (DESC), pins only the earliest RowGroups via `RowGroupCollection::InitializeScanInRowGroup`, and terminates once `K + M` matching rows exist and the next RowGroup satisfies strict `rg_min > running_kth` (ASC) or `rg_max < running_kth` (DESC) — using strict `>` / `<` (never `>=` / `<=`) to preserve 100% tie safety across secondary sort keys.
4. **Per-RowGroup Sparse Resident Cache (`GpuSparseRgCache`)**:
   - Keyed by `SparseRgKey{table_hash, row_count, col_idx, rg_idx}` and managed under the same LRU eviction budget as full-column entries (`native/src/tqex_gpu_column_store_internal.hpp`). Selective queries load only surviving RowGroups into VRAM on cold runs (`r[0]`) and hit those surviving RowGroups on hot runs (`r[1]/r[2]`); a subsequent query touching different RowGroups lazily uploads only its missing RowGroups with zero stale state and zero query-result caching.
5. **2-Path Exact Unordered `GROUP BY ... LIMIT K [OFFSET M]`** *(strictly no `ORDER BY`, no `HAVING`)*:
   - **Path 1 — Aggregate-Free (`grouped_aggregate_free = true`, e.g., `SELECT DISTINCT ... LIMIT K [OFFSET M]`)**: stops scanning RowGroups as soon as `K + M` distinct keys are materialized (for both fixed-only and fixed+string keys), with a safe unprojected internal `COUNT(*)` sentinel in `native_plan.cpp` so fallback paths never index empty aggregate arrays.
   - **Path 2 — Aggregate-Bearing (e.g., `GROUP BY k0, s0, COUNT(*) LIMIT K`)**: Pass 1 streams from RowGroup 0 until `K + M` distinct seed keys are collected; Pass 2 invokes `RowGroupPruner` with `fixed_key IN (seeds)` (preserving `CanHaveNull()` RowGroups whenever any seed has a NULL fixed key), filters overlapping RowGroups on the compressed fixed key first (skipping string loads on non-matching RowGroups/rows), and computes exact global aggregates across the entire table.

### P1: Pre-Warmed `PinnedRingPool` & GPU Native Compressed Strings (`COL_VARCHAR_NATIVE_COMP`)

Implemented in `native/src/tqex_fast_pool.{hpp,hip}`, `duckdb_extension/src/tqex/execution/duckdb_segment_reader.hpp`, `native/src/tqex_tl_runtime.hpp`, and `native/src/tqex_gpu_varchar_native.hip`:

1. **Pre-Warmed `4 × 32 MiB` `PinnedRingPool`, `DirectReadOnlyFileView` & Parallel Segment Reading**:
   - Partitions `tqex_fast_pool`'s pre-warmed `128 MiB` pinned host slab (initialized inside `WarmPool(0)` alongside `WarmScratchArena(0)` during `LOAD 'tqex_planner'`, completely outside `r[0]`) into **4 independently lockable `32 MiB` ring slots** paired with **4 dedicated non-blocking `hipStream_t` + `hipEvent_t` handles** (100% disjoint from legacy `Lease` streams/events).
   - On local read-only checkpointed `SingleFileStorageManager` databases, `DirectReadOnlyFileView` (`duckdb_segment_reader.hpp`) maps persisted data blocks via a process-cached POSIX `mmap` view with parallel page prefaulting and fail-closed WAL/header/first-block DuckDB `Checksum()` guards (falling back transparently to `BufferManager::Pin`), eliminating `pread`/jemalloc/unpin bottlenecks while overlapping parallel segment staging with ping-pong async H2D transfers (`<= 32 MiB` chunked slices) and concurrent mixed fixed+VARCHAR column loads.
2. **`COL_VARCHAR_NATIVE_COMP` (`ColLayout = 5`)**:
   - **`COMPRESSION_DICTIONARY` (`LocalDict`)**: Uploads raw bitpacked `uint32_t` codes (zero CPU unpack), `idx_buf`, backwards dictionary byte pool, and `empty_code`; computes **`local_entry_weights[entries]`** on GPU on the upload stream so predicates (`LIKE`, `<> ''`, `STRLEN`, `LENGTH`, URL host extraction) evaluate once per unique local dictionary entry on both cold and hot runs.
   - **`COMPRESSION_FSST`**: Uploads raw bitpacked compressed lengths (decoded and prefix-summed into `coffs` on GPU), compressed bytes, optional validity bitmap (`NULL` vs `""`, including `dict_size == 0` uncompacted blocks and `has_symtable == false`), 2 KB `sym_table[256]`, separate **`sym_len[256]`** (byte length for **`STRLEN`**) and **`sym_utf8_len[256]`** (non-continuation byte count `(b & 0xC0) != 0x80` for UTF-8 codepoint **`LENGTH`**, with escaped `255 + x` adding `((x & 0xC0) != 0x80) ? 1 : 0`), plus a 32-byte **`sym_has_newline[4]`** bitmask for early-exit URL host extraction.
   - **Register-Only Early-Exit FSST Kernels**: Pin the 2 KB symbol table in `__shared__` memory; substring matching (`FsstContainsRegOnly`) runs a register-only sliding-window matcher without local-memory spill or 256 MiB global decode writeback; `FsstExtractHostEarlyExit` stops at the first `'/'` after scheme whenever no newline-bearing symbol appears; `FsstPrefix64` compares 8-byte decoded prefixes before full decode.
   - **`COMPRESSION_UNCOMPRESSED` VARCHAR (Backwards In-Block Layout)**: Reads DuckDB's backwards in-block string bytes directly (`d_bytes + bytes_len - offsets[i]`), null-checks `seg->GetSegmentState()` before checking `on_disk_blocks`, and fails closed **per-segment** when external `> 4 KB` overflow strings (`offsets[i] < 0`) appear — preserving native compressed GPU execution on all non-overflow segments in the column.
   - **Heavy-Hitter Sketches & Lazy Byte-Verified GPU Hash Side-Index**: High-cardinality string Top-K uses exact upper-bound sketches (Cascaded 2-Level L2 Blocked Bloom Top-K) directly on compressed segments, with an optional lazy GPU-computed 64-bit string/host hash side-index (`lazy_hash_idx`, built on GPU without CPU `GpuDictBuilder`) guarded by **exact byte verification** on candidate/top-K strings to prevent 64-bit hash collisions.

### P2: Zero-CPU-Decompression Fixed Columns (`COL_FIXED_COMP`), 2-Tier GPU Execution & Concurrency Invariants

Implemented in `duckdb_extension/src/tqex/execution/duckdb_segment_reader.hpp`, `gpu_upload_lock.{hpp,cpp}`, `native/src/tqex_gpu_fixed_comp.hip`, and `native/src/tqex_gpu_column_store_internal.hpp`:

1. **`COL_FIXED_COMP` (`ColLayout = 6`) & Isolated DuckDB 1.3.0 Segment Reader**:
   - All persistent DuckDB 1.3.0 segment layout parsing is isolated behind one strict `-std=c++11`, bounds-checked module (`duckdb_segment_reader.hpp`) with zero modifications to `third_party/duckdb`:
     - **`COMPRESSION_CONSTANT`**: 0 payload bytes (value from `NumericStats::GetMin<T>`); supports all-valid, all-NULL, and mixed-NULL (`ValidityColumnData`).
     - **`COMPRESSION_RLE`**: SoA values + `uint16_t` `run_lengths[]` with trailing `run_length == 0` guard (multiples of 65,535), split `> 65,535` runs, and a strict **`!seg_has_null` guard** — RLE run-weight shortcuts (`COUNT += run_len`, `SUM += val * run_len`, 1 hash probe per run) are strictly disabled when `seg->stats.statistics.CanHaveNull()` is true so absorbed SQL `NULL`s in DuckDB RLE runs never miscount; nullable RLE segments intersect per-segment validity bitmasks row-by-row.
     - **`COMPRESSION_BITPACKING`**: Downwards group metadata (`2048`-row groups) supporting all 4 persisted `BitpackingMode`s (`CONSTANT=2`, `CONSTANT_DELTA=3`, `DELTA_FOR=4`, `FOR=5`) with unsigned wrapping arithmetic across 1/2/4/8-byte signed/unsigned types and byte-safe unaligned wave32/wave64 warp unpacking.
     - **`COMPRESSION_UNCOMPRESSED`**: Raw fixed values + per-segment `CONSTANT` / `UNCOMPRESSED` packed `uint64_t` validity bitmaps uploaded directly via `PinnedRingPool` (multi-column parallel async H2D via `EnsureGpuFixedCompColumns`), importing DuckDB `BaseStatistics` ZoneMaps directly (eliminating CPU `rg->Scan()`, `ComputeFixedMinMaxBlocks`, and `NarrowCopyFixed`).
     - **Fail-Closed Encodings**: `COMPRESSION_ALP`, `COMPRESSION_ALPRD`, `COMPRESSION_ROARING` validity, or transient non-checkpointed segments fail closed cleanly per-RowGroup to `rg->Scan()`, incrementing `rg_scan_fallback_count`.
2. **2-Tier GPU Execution Model for `COL_FIXED_COMP`**:
   - **Tier A — Direct Compressed & Per-Segment RLE Kernels**: Operate directly on compressed `Constant` / `RLE` / `BitPacking` / `Uncompressed` segments with zero decompression buffers (`res_fixed_reduce`, including `LINEAR_AGGREGATE_SCAN`, `res_distinct_i64`, `res_fixed_count_topn`, `res_point_select_i64`, and per-segment RLE `(key, distinct)` run-skipping in `res_fixed_grouped_distinct_i64` for mixed RLE+BitPacking columns under the `!seg_has_null` invariant).
   - **Tier B — On-Demand GPU Warp-Unpack & 2M-Tile Streaming**: For multi-column random-access `owner_row_id` kernels with misaligned segment boundaries (`res_pair_heavy_agg`, `res_grouped_fixed_multi_agg`, `res_filtered_topn`, `res_selective_grouped_topn`, unified with `LogicalTqexSubtree`), compressed segments cross PCIe once (zero CPU decompression) and unpack purely in VRAM via a `0.3–1.0 ms` GPU warp-unpack kernel into a narrowed `lazy_flat` cache (published orphan-free via `AttachLazyFlat`), or stream through **2M-row VRAM scratch tiles** when `flat_bytes` exceeds one-third of the store budget.
3. **Single-Instance Store Routing, Global Lock Hierarchy & Unified LRU Budget**:
   - **Single-Instance `FastGpuColumnStoreAPI()`**: All extension consumers (`NativeAggregateBackend::GpuColumnStoreAPI()`, `LogicalTqexSubtree::ResolveSubtreeGpuStore()`, `duckdb_storage_stats.cpp`, and `TryGpuLinearAggregateScan`) route through one static process-wide `FastGpuColumnStoreAPI()` resolved from `libtqex_rocm_fast.so`, eliminating `RTLD_LOCAL` split-brain singletons between `libtqex_rocm_fast.so` and `libtqex_libtorch.so`.
   - **Strict Global Lock Order**: Enforced identically across all translation units (`gpu_upload_lock.{hpp,cpp}`, `gpu_column_store_loader.inc`, `logical_tqex_subtree.cpp`, `tqex_fast_pool.hip`, `tqex_gpu_column_store*.hip`):
     ```text
     upload_stripes[ascending_idx] -> PinnedRingPool::slot_mu -> Scratch().mu -> Store().mu
     ```
     - `PinnedSlotLease` anti-deadlock rules: never acquire a ring slot while holding `Scratch().mu`; hold at most one ring slot per thread; synchronize `hipEvent_t` / `hipStream_t` strictly outside `slot_mu`.
     - **`Store().mu` is strictly metadata-only**: `EvictForLocked`, `Insert`, `InsertSparseRg`, `AttachLazyFlat`, `AttachLazyHashIndex`, and `Clear` never call `hipFree` or issue DMA under `Store().mu`; evicted `shared_ptr` handles are collected into a local `garbage` vector and destroyed strictly outside the lock. In-flight async H2D/kernel streams hold local `shared_ptr` pins until completion to prevent use-after-free.
   - **Unified `TQEX_GPU_STORE_BUDGET_BYTES` LRU Accounting**: `GpuStoreManager` tracks all 4 VRAM object classes — full-column entries (`cols`), sparse per-RowGroup slices (`sparse_rgs`), Tier-B lazy flat caches (`lazy_flat`), and lazy string hash side-indexes (`lazy_hash_idx`) — under one LRU clock (`tick`), one `used_bytes`, and one `eviction_count` (evicting detachable lazy sub-artifacts before compressed base columns), guaranteeing `resident_bytes <= TQEX_GPU_STORE_BUDGET_BYTES`.

---

## Adaptive GPU Column Store & Encodings Summary

`duckdb_extension/src/tqex/execution/gpu_column_store_loader.inc` lazily populates the single-instance VRAM column store on `--read-only` checkpointed DuckDB tables, keyed by `(table_hash, row_count, col_idx)` (full columns) or `(table_hash, row_count, col_idx, rg_idx)` (sparse RowGroup slices):

- **`COL_FIXED_COMP`** *(default compressed fixed layout)*: Persistent `Constant`, `RLE`, 4-mode `BitPacking`, and `Uncompressed` fixed segments + per-segment validity bitmaps + DuckDB storage ZoneMaps with 2-tier GPU execution (Tier A direct / Tier B lazy GPU warp-unpack or 2M-tile streaming).
- **`COL_VARCHAR_NATIVE_COMP`** *(default compressed VARCHAR layout)*: Native persistent `LocalDict` (with GPU-precomputed `local_entry_weights`), `FSST` (`sym_len`, `sym_utf8_len`, `sym_has_newline`), backwards in-block `Uncompressed`, and per-segment fallback flat segments, plus optional exact byte-verified `lazy_hash_idx`.
- **`GpuSparseRgCache`**: Per-RowGroup sparse `COL_FIXED_COMP` and `COL_VARCHAR_NATIVE_COMP` slices uploaded only for RowGroups surviving `RowGroupPruner` / `OrderRowGroupsForTopK`.
- **`COL_FIXED` + 64K-Row ZoneMaps**: Dense contiguous 1B/2B/4B/8B fixed fallback / Tier-B materialized representation (`d_data`, optional `d_valid`, per-64K `(min, max)` ZoneMaps).
- **`COL_VARCHAR_DICT` / `COL_VARCHAR_COMP` / `COL_VARCHAR_FLAT`**: Preserved legacy/fallback resident string representations (streaming GPU global dictionary via `dict_builder_*`, raw FSST+dict, and contiguous flat UTF-8).
- **Late Payload Materialization**: Narrow candidate pipelines (`res_filtered_topn`, `res_sparse_filtered_topn`, `res_point_select_i64`) compute winning row IDs on GPU and deep-copy wide projected payload columns from DuckDB storage only for the final `LIMIT + OFFSET` rows.

---

## Observability: `tqex_hook_status()` & `tqex_storage_stats()`

TenzzaDB exposes two complementary, read-only SQL table functions — both exempted in `PlanContainsStatusFunction` and `PhysicalPlanContainsStatusFunction` (`tqex_optimizer_hook.cpp`) so querying either never wipes prior telemetry or triggers a fallback under `--mode tqex-gpu` / `--require-native`:

1. **72-Column `tqex_hook_status()`** *(schema unchanged, 100% backwards-compatible)*: Reports whole-query engine selection (`requested_mode`, `selected_engine`, `support_code`, `native_physical_children`, `cpu_fallback_executions`), cache metrics, and white-box `kernel_tier` + `operator_family`.
2. **7-Column `tqex_storage_stats()`** (`duckdb_extension/src/tqex/execution/duckdb_storage_stats.{hpp,cpp}`): Reports per-query storage pruning/compression counters reset at query start (`rg_pruned`, `rg_loaded`, `col_layout`, `compressed_segs_loaded`, `rg_scan_fallback_count`) alongside live single-instance VRAM store telemetry (`eviction_count`, `resident_bytes`) read from `FastGpuColumnStoreAPI()->get_storage_stats(...)`.

---

## Kernel Selection Optimizer & Out-of-Box Capacity Defaults

- **Priority Dispatch**: Inside `PhysicalTqexExecution::GetData`, the Kernel Selection Optimizer evaluates exact storage metadata fast paths (`storage_pruned_empty`, `storage_minmax`), compressed & sparse resident GPU column-store operators (`tl_fused_scan.inc`, `gpu_grouped_distinct_pair_scan.inc`, `gpu_string_grouped_scan.inc`, `gpu_filtered_topn_grouped_scan.inc`, `TryGpuLinearAggregateScan`), streaming GPU fused operators (`numeric_count_scan.inc`, `fused_length_avg_scan.inc`, `int_distinct_scan.inc`, `fixed_scan_reduce.inc`, `compact_count_scan.inc`, `compact_case_scan.inc`, `pair_stats_scan.inc`, `streamed_text_min_scan.inc`, `sparse_fixed_count_scan.inc`, `sparse_filtered_scan.inc`), and finally the composable `tcr_pipeline` executor.
- **Zero Tuning Required (`"tuned": "no"`)**: Virtual admission ceilings (see [Operator Support Matrix §7](operator-support-matrix.md#7-out-of-box-engine-capacity-defaults-tuned-no)) default to full-scale capacities (up to 268M groups/rows, 40–64 GiB virtual caps) so 100M-row queries execute out-of-the-box without custom `TQEX_*` tuning environment variables.
- **Multi-GPU SM Auto-Detection**: `native/Makefile` and `native/CMakeLists.txt` automatically detect the attached GPU compute capability via PyTorch / `nvidia-smi` (falling back to multi-arch `75;80;86;89;90` when building without an attached GPU, while honoring explicit `CUDA_ARCH_LIST`).

### Execution Modes & Roadmap Boundary

| Mode | Current Scope |
|---|---|
| `duckdb` | Complete DuckDB 1.3.0 CPU execution and independent SQL correctness oracle. |
| `auto` *(default)* | Whole-query ownership first (childless `PhysicalTqexExecution` in `fused` or `tcr_pipeline`, with P0+P1+P2 compressed GPU execution on `--read-only` checkpointed tables); when whole-query lowering declines a complex query (CTE, Window, `UNION ALL`, `INTERSECT`, `JOIN`, `HAVING`), offloads eligible `>= 100K`-row read-only leaf aggregations/Top-N onto GPU via childless `PhysicalTqexSubtree` (`subtree_grouped_fixed_multi_agg`), falling back cleanly to DuckDB CPU (`duckdb_fallback`) otherwise. Direct `read_parquet(...)` and writable/uncheckpointed tables fail closed cleanly to standard execution with zero stale cache. |
| `tqex-gpu` | Required-native whole-query GPU execution across CUDA / AMD ROCm (`cuda:N`); preserves childless `PhysicalTqexExecution` and never silently downgrades to CPU. |
| `tqex-hybrid` | Childless whole-query native execution placed on the selected GPU or CPU device. General multi-fragment GPU-to-GPU / CPU-GPU join & window exchange remains on the [Roadmap](roadmap.md). |

---

## Source Map

| Path | Responsibility |
|---|---|
| `tqex/connection.py`, `tqex/cli.py` | Thin DuckDB 1.3.0 connection driver, Linux `RTLD_GLOBAL` symbol export, `tenzza` / `tqex` console CLI, recovery hints |
| `duckdb_extension/src/tqex_optimizer_hook.cpp` | Whole-query engine selection, prepare/execute hooks, 72-column `tqex_hook_status()` (`kernel_tier`, `operator_family`), status/storage-stats hook exemption |
| `duckdb_extension/src/tqex/native_plan.cpp` | General AST-driven DuckDB logical-plan lowering (including aggregate-free & aggregate-bearing unordered `GROUP BY ... LIMIT K [OFFSET M]`) |
| `duckdb_extension/src/tqex/native_stage_graph.cpp` | Typed multi-stage DAG validator and descriptor model |
| `duckdb_extension/src/tqex/physical_tqex_execution.cpp` | Childless whole-query physical execution root, Kernel Selection Optimizer dispatch, and compressed `LINEAR_AGGREGATE_SCAN` fast path |
| `duckdb_extension/src/tqex/logical_tqex_subtree.cpp` | Post-optimizer `--mode auto` leaf GPU subtree pushdown unified on `COL_FIXED_COMP` / `FastGpuColumnStoreAPI()` |
| `duckdb_extension/src/tqex/execution/` | Isolated DuckDB 1.3.0 persistent segment reader (`duckdb_segment_reader.hpp`), zero-pin `RowGroupPruner` (`row_group_pruner.hpp`), global stripe lock (`gpu_upload_lock.{hpp,cpp}`), 7-col `tqex_storage_stats()` (`duckdb_storage_stats.{hpp,cpp}`), compressed/sparse GPU loaders (`gpu_column_store_loader.inc`), fused fast paths (`*.inc`) |
| `native/include/` | Device-neutral C ABI declarations (`tqex_gpu_column_store_c_api.h`, `tqex_tcr_fused_c_api.h`; zero LibTorch/DuckDB C++ objects across the boundary) |
| `native/src/` | Pre-warmed `PinnedRingPool` (`tqex_fast_pool.{hpp,hip}`), lock-free `GpuStoreManager` (`tqex_gpu_column_store*.{hpp,hip}`), `COL_FIXED_COMP` (`tqex_gpu_fixed_comp.hip`), `COL_VARCHAR_NATIVE_COMP` (`tqex_gpu_varchar_native.hip`), `GpuSparseRgCache` (`tqex_gpu_sparse_rg.hip`), register-only FSST device helpers (`tqex_tl_runtime.hpp`), AOT TileLang kernels (`tqex_tl_tcr_generated*`), C++20 TCR/ATen operators |
| `native/tilelang/` | TileLang PrimFunc definitions (`tcr_fused_ops.py`), dual-backend AOT generator (`generate_kernels.py`), and kernel unit tests (`test_tcr_fused_ops.py`) |
| `scripts/ci/` | Anti-hack, ROCm portability, and TileLang codegen synchronization lint guards |
| `benchmarks/clickbench/` | Drop-in `ClickHouse/ClickBench`-compatible suite, 3-stage tie-aware SQL oracle (`verify_oracle.py`), and `ClickBench/random/` widening harness |
| `legacy/` | Retired pre-native Python engine prototype (archived; zero active imports) |
