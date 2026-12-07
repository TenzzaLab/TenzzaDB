# Operator Support Matrix

This matrix is the 1-to-1 reference for every execution tier, DuckDB 1.3.0 compression encoding, resident GPU column-store operator, TileLang / streaming fused fast path, composable TCR pipeline plan kind, storage diagnostic surface, and DuckDB fallback path in **TenzzaDB *(formerly TQEX)***. Every `kernel_tier`, `operator_family`, C ABI symbol, and dispatcher name below matches the production C++ / CUDA / HIP implementation verbatim. *(Internal C ABI, DuckDB extension, and telemetry symbols retain the `tqex` prefix.)*

For architectural context, see [Architecture](architecture.md). To inspect these fields live on any SQL query, use `tenzza sql --show-status` (or `tqex sql --show-status`), `SELECT * FROM tqex_hook_status()`, and `SELECT * FROM tqex_storage_stats()` as documented in [SQL Interface](sql-interface.md).

---

## 1. Execution Tiers (`kernel_tier`), Hook Telemetry & `tqex_storage_stats()`

TenzzaDB maps SQL operators across a **Three-Tier Execution Architecture** (Tier 1: Compressed-Domain Native Fast Kernels; Tier 2: Declarative TileLang AOT Fused Templates & Bytecode/Micro-Tile Expr Engine; Tier 3: Zero-LibTorch Native TCR Primitives & Composable RA on CUB/rocPRIM, with legacy ATen/LibTorch frozen strictly for CPU-only CI and secondary oracle verification).

Every executed query records three white-box execution columns in the backwards-compatible **73-column** `tqex_hook_status()` snapshot (indices 70–72: `kernel_tier`, `operator_family`, and additive column 73 `physical_variant`):

| `kernel_tier` | `selected_engine` | `operator_family` / `physical_variant` | Meaning |
|---|---|---|---|
| `fused` | `tqex` | Specific fused operator family (see §3–§5, §8–§10) + exact `KernelRegistry` `physical_variant` | Executed via Tier 1 (compressed-domain fast kernels over `COL_FIXED_COMP` / `COL_VARCHAR_NATIVE_COMP` / `GpuSparseRgCache`, `S1`/`S4`/`S5`, `E1`, `A0..A3`/`A7`/`A8`, `J1`/`J4`) or Tier 2 (28 AOT TileLang `.cu`/`.hip` templates, `E2`/`E3`/`E4`, `S2`/`S3`) inside a childless `PhysicalTqexExecution` / `PhysicalGpuFragmentSource` (`native_physical_children = 0`, `cpu_fallback_executions = 0`) or via `--mode auto` `FragmentPushdown` (`subtree_grouped_fixed_multi_agg`, `FAST_ONLY`, zero LibTorch). |
| `tcr_pipeline` | `tqex` | Default `NativePlanKind` / composable RA family (see §6, §8, §10) + exact `physical_variant` | Executed via Tier 3 zero-LibTorch Native TCR primitives & composable RA (`A4..A6`, `J2`/`J3`/`J5`/`J6`, GPU `Sort`, `TcrWindow`, `TcrSetOps`) on GPU, or frozen CPU-only ATen/LibTorch operators (`--mode tqex-hybrid --device cpu`). |
| `duckdb_fallback` | `duckdb` | `duckdb` or `subtree_cpu_fallback` (`physical_variant = "duckdb"`) | Executed by DuckDB 1.3.0 CPU (either `--mode duckdb` was requested, `--mode auto` declined native lowering without `--require-native`, or a leaf fragment triggered its fail-safe in-process CPU fallback `subtree_cpu_fallback`). |
| `none` | `none`, `tqex`, or `duckdb` | `""` (empty string) | No query has executed yet, or only a `PREPARE` statement ran without `EXECUTE`. |

### Dedicated 9-Column `tqex_storage_stats()` Table Function

Registered in `duckdb_extension/src/tqex_extension.cpp` and implemented in `duckdb_extension/src/tqex/execution/duckdb_storage_stats.cpp` via race-free connection-local `ScopedStorageStatsContext` (propagated into parallel loader worker threads under `parallel=4`), `SELECT * FROM tqex_storage_stats()` returns 1 row × 9 read-only columns for deterministic verification of pluggable storage backends, async I/O transports, compressed GPU execution, RowGroup pruning, fail-closed fallbacks, and unified VRAM LRU eviction:

| Column | SQL Type | Scope & Meaning |
|---|---|---|
| `rg_pruned` | `BIGINT` | RowGroups pruned by `< 1 ms` zero-pin `RowGroupPruner` / `OrderRowGroupsForTopK` / Parquet Footer+ColumnIndex pruning in the most recent native query. |
| `rg_loaded` | `BIGINT` | Sparse RowGroup slices uploaded into `GpuSparseRgCache` (or read via Parquet/Vortex adapters) in the most recent native query. |
| `col_layout` | `VARCHAR` | Active `ColLayout` name (`COL_FIXED_COMP`, `COL_VARCHAR_NATIVE_COMP`, `COL_FIXED`, `COL_VARCHAR_DICT`, `COL_VARCHAR_COMP`, `COL_VARCHAR_FLAT`, or `COL_ABSENT`). |
| `compressed_segs_loaded` | `BIGINT` | Persistent compressed storage segments uploaded directly to GPU without CPU decompression in the most recent native query. |
| `rg_scan_fallback_count` | `BIGINT` | Count of RowGroups or overflow segments that failed closed cleanly to `rg->Scan()` (expected `0` on supported persistent encodings, `> 0` on `ALP`, `ROARING` validity, or `> 4 KB` VARCHAR overflow). |
| `eviction_count` | `BIGINT` | Cumulative LRU evictions across full columns, `GpuSparseRgCache` slices, and lazy sub-artifacts, read live from `FastGpuColumnStoreAPI()->get_storage_stats(...)`. |
| `resident_bytes` | `BIGINT` | Live VRAM bytes currently tracked under `TQEX_GPU_STORE_BUDGET_BYTES` across all 4 VRAM object classes (`cols`, `sparse_rgs`, `lazy_flat`, `lazy_hash_idx`). |
| `storage_backend` | `VARCHAR` | Active pluggable `CompressedStorageSource` backend (`duckdb`, `parquet`, or `vortex`). |
| `io_transport` | `VARCHAR` | Active `AsyncIoTransport` path (`gds` via runtime `libcufile.so.0`, `io_uring`, or POSIX `pread` pool fallback). |

**Observability invariants** (enforced in `duckdb_extension/src/tqex_optimizer_hook.cpp` and `test/test_sql_cli.py`):

1. **Zero self-wipe**: `SELECT * FROM tqex_hook_status()` and `SELECT * FROM tqex_storage_stats()` are both exempted in `PlanContainsStatusFunction` and `PhysicalPlanContainsStatusFunction` — neither resets `kernel_tier` or `operator_family`, calling `conn.status()` twice consecutively returns identical snapshots, and querying `tqex_storage_stats()` works safely under `--mode tqex-gpu` and `--require-native`.
2. **Zero prepared-statement leak**: Interleaving `EXECUTE` across a TenzzaDB-native prepared statement and a DuckDB-fallback prepared statement refreshes `selected_engine`, `kernel_tier`, and `operator_family` accurately on every execution without leaking prior state.
3. **Whole-query ownership & `--mode auto` leaf subtree pushdown**: Whole-query native plans execute completely inside one childless `PhysicalTqexExecution` (`native_physical_children == 0`) — TenzzaDB never splices DuckDB physical children underneath `PhysicalTqexExecution`, and `--mode tqex-gpu`, `--mode tqex-hybrid`, and `--require-native` strictly require whole-query ownership. Under `--mode auto` (when `!require_native` and whole-query lowering declines a complex query such as CTE, Window, `UNION ALL`, `INTERSECT`, `JOIN`, or `HAVING`), TenzzaDB may replace eligible `>= 100K`-row read-only leaf aggregations/Top-N inside the DuckDB plan with childless `LogicalTqexSubtree` / `PhysicalTqexSubtree` sources (`subtree_grouped_fixed_multi_agg`), backed by a fail-safe CPU fallback (`subtree_cpu_fallback`).

---

## 2. Encodings, Adaptive GPU Column Store & `--read-only` Residency

### 2.1 Column Layouts (`tqex_gpu_store::ColLayout`) & `GpuSparseRgCache`

Defined in `native/include/tqex_gpu_column_store_c_api.h` and populated on demand by `duckdb_extension/src/runtime/exec_resident_loader.cpp` (backed by single-instance `FastGpuColumnStoreAPI()` and unified LRU accounting under `TQEX_GPU_STORE_BUDGET_BYTES`):

| Layout / Cache | Types Supported | Representation & Acceleration |
|---|---|---|
| `COL_FIXED_COMP` | `TINYINT`..`BIGINT`, `UTINYINT`..`UINTEGER`, `DATE`, `TIMESTAMP`, `TIMESTAMP_TZ` (native persistent `Constant` / `RLE` / 4-mode `BitPacking` / `Uncompressed` segments) | Default zero-CPU-decompression fixed-width layout: uploads persistent segments + per-segment validity bitmasks + DuckDB storage ZoneMaps directly into VRAM via the pre-warmed `4 × 32 MiB` `PinnedRingPool`. Supports **2-tier GPU execution**: Tier A direct compressed & per-segment RLE run-skipping kernels (gated on `!seg_has_null`), and Tier B on-demand `0.3–1.0 ms` GPU warp-unpack (`lazy_flat`, published orphan-free via `AttachLazyFlat`) or 2M-row VRAM scratch tile streaming for random-access `owner_row_id` kernels. Shared directly with `LogicalTqexSubtree`. |
| `COL_VARCHAR_NATIVE_COMP` | `VARCHAR` (native persistent `LocalDict` / `FSST` / backwards in-block `Uncompressed` segments) | Default zero-CPU-unpack native compressed VARCHAR layout: raw bitpacked `LocalDict` codes + GPU-precomputed `local_entry_weights`, raw `FSST` symbol tables (`sym_table[256]`, byte `sym_len[256]` for `STRLEN`, UTF-8 codepoint `sym_utf8_len[256]` for `LENGTH`, `sym_has_newline[4]` for early-exit host extraction) + bitpacked compressed lengths decoded on GPU, backwards-offset in-block `Uncompressed` segments (`d_bytes + bytes_len - offsets[i]`), per-segment validity bitmasks, register-only early-exit FSST kernels, exact upper-bound heavy-hitter sketches, and optional exact byte-verified lazy GPU 64-bit hash side-index (`lazy_hash_idx`) under unified LRU accounting. |
| `GpuSparseRgCache` *(per-RowGroup slice cache)* | Surviving RowGroups of `COL_FIXED_COMP` or `COL_VARCHAR_NATIVE_COMP` | Keyed by `SparseRgKey{table_hash, row_count, col_idx, rg_idx}` inside `GpuStoreManager` (sharing one LRU clock, one `used_bytes`, and one `eviction_count` with full columns; zero query-result caching). Loaded strictly for RowGroups surviving `< 1 ms` `RowGroupPruner` / `OrderRowGroupsForTopK`. |
| `COL_FIXED` | `TINYINT` (1B), `SMALLINT` (2B), `INTEGER` / `DATE` (4B), `BIGINT` / `TIMESTAMP` / `TIMESTAMP_TZ` (8B) | Dense contiguous device array (`d_data`), optional 1-byte validity bitmap (`d_valid` allocated only when `has_null != 0`), plus host-side **64K-row block ZoneMap** (`h_blk_min`, `h_blk_max`). Used as Tier-B materialized `lazy_flat` or fail-closed `rg->Scan()` fallback layout. |
| `COL_VARCHAR_FLAT` | `VARCHAR` | Contiguous UTF-8 byte buffer (`bytes`, `ends`), non-empty row index list (`ne_row_ids`), and per-row byte lengths (`row_len`). |
| `COL_VARCHAR_COMP` | `VARCHAR` (raw DuckDB Dictionary & FSST segments) | Legacy zero-CPU-decode compressed upload (`VarcharCompUpload`) decoded directly in GPU kernels (`tcr_res_fsst_contains_mask`, `tcr_fused_fsst_*`). |
| `COL_VARCHAR_DICT` | `VARCHAR` (automatic streaming GPU global dictionary) | Lock-free, spin-free GPU global dictionary built incrementally via `dict_builder_*` (`tcr_res_dict_count_u32`, `tcr_res_dict_contains_bits`, `tcr_res_dict_bitmask_count`). Preserved for fallback/compatibility without forcing cold global dictionary builds on Bucket B/C queries. |
| `COL_ABSENT` | Any | Column (or sparse RowGroup slice) not currently resident in the GPU column store. |

### 2.2 DuckDB 1.3.0 Persistent Compression Encoding Support Matrix

Isolated in `duckdb_extension/src/tqex/execution/duckdb_segment_reader.hpp` (strict `-std=c++11`, zero patches to `third_party/duckdb`, bounds-checked per segment):

| DuckDB 1.3.0 Storage Encoding | Target Column Type | GPU Compressed Layout | Execution & Safety Notes |
|---|---|---|---|
| `COMPRESSION_CONSTANT` | Fixed (`1/2/4/8B`) & Validity | `COL_FIXED_COMP` (0 payload bytes) | Value from `NumericStats::GetMin<T>`; handles all-valid, all-NULL (`!CanHaveNoNull()`), and mixed-NULL via `ValidityColumnData`. |
| `COMPRESSION_RLE` | Fixed (`1/2/4/8B`) | `COL_FIXED_COMP` | SoA values + `uint16_t` `run_lengths[]`; guards trailing `run_length == 0` entries and split `> 65,535` runs. RLE run-weight shortcuts are **strictly gated on `!seg_has_null`** so absorbed SQL `NULL`s never miscount. |
| `COMPRESSION_BITPACKING` | Fixed (`1/2/4/8B` signed/unsigned) | `COL_FIXED_COMP` | Supports all 4 persisted `BitpackingMode`s (`CONSTANT=2`, `CONSTANT_DELTA=3`, `DELTA_FOR=4`, `FOR=5`) with downwards 2048-row metadata, unsigned wrapping arithmetic, and byte-safe unaligned wave32/wave64 warp unpack. |
| `COMPRESSION_DICTIONARY` (`LocalDict`) | `VARCHAR` | `COL_VARCHAR_NATIVE_COMP` | Uploads raw bitpacked codes (zero CPU unpack) + `idx_buf` + backwards dict bytes + `empty_code`; GPU precomputes `local_entry_weights[entries]` on the upload stream. |
| `COMPRESSION_FSST` | `VARCHAR` | `COL_VARCHAR_NATIVE_COMP` | Uploads raw bitpacked compressed lengths + `cbytes` + 2 KB `sym_table[256]` + exact byte `sym_len[256]` (`STRLEN`) + UTF-8 codepoint `sym_utf8_len[256]` (`LENGTH`) + `sym_has_newline[4]`; handles `dict_size == 0`, `has_symtable == false`, and `NULL` vs `""`. |
| `COMPRESSION_UNCOMPRESSED` | Fixed, Validity & In-Block `VARCHAR` | `COL_FIXED_COMP` / `COL_VARCHAR_NATIVE_COMP` | Fixed & validity bitmasks upload directly via `PinnedRingPool`. In-block `VARCHAR` reads backwards offsets (`d_bytes + bytes_len - offsets[i]`) with `seg->GetSegmentState()` null-check. |
| `> 4 KB` External Overflow `VARCHAR` (`offsets[i] < 0` or `on_disk_blocks`) | `VARCHAR` | **Fail-Closed Per-Segment** (`rg->Scan()`) | Fails closed only for the overflowing segment (materialized into `TQEX_VNATIVE_SEG_FALLBACK_FLAT`), increments `rg_scan_fallback_count`, and preserves compressed GPU segments across all other RowGroups. |
| `COMPRESSION_ALP` / `COMPRESSION_ALPRD` / `COMPRESSION_ROARING` (validity) / `ZSTD` / `DICT_FSST` / `CHIMP` / `PATAS` / Transient Segments | Any | **Fail-Closed Per-RowGroup** (`rg->Scan()`) | Cleanly falls back to `rg->Scan()` (`COL_FIXED` / `COL_VARCHAR_FLAT` or standard execution), increments `rg_scan_fallback_count`, and preserves 100% DuckDB oracle parity. |

### 2.3 `--read-only` Persistent GPU Column-Store Residency Semantics

All compressed/resident GPU column-store fast paths (`duckdb_extension/src/runtime/exec_resident_loader.cpp`, `legacy_scans/tl_fused_scan_{a,b}.cpp`, `legacy_scans/gpu_grouped_distinct_pair_scan.cpp`, `legacy_scans/gpu_string_grouped_scan_{a,b}.cpp`, `legacy_scans/gpu_filtered_topn_grouped_scan.cpp`, `legacy_scans/numeric_count_scan.cpp`, `legacy_scans/fused_length_avg_scan.cpp`, `exec_dispatch.cpp`, and `fragment_subtree_multi_agg_{match,exec}.cpp`) check `TqexIsReadOnlyCheckpointedTable(ctx, dt)` / `IsReadOnlyCheckpointedTable(ctx, dt)` (`dt.ParentCatalog().GetAttached().IsReadOnly()` and checkpointed persistent row groups):

- **With `--read-only` (`read_only=True`) on a checkpointed DuckDB database**:
  - The first query touching a column lazily uploads compressed segments into the single-instance LRU-managed VRAM column store (`FastGpuColumnStoreAPI()`, bounded by `TQEX_GPU_STORE_BUDGET_BYTES`) keyed by `(table_hash, row_count, col_idx)` (or `(table_hash, row_count, col_idx, rg_idx)` for `GpuSparseRgCache`).
  - Subsequent queries on the same connection (or persistent server process) reuse resident `COL_FIXED_COMP`, `COL_VARCHAR_NATIVE_COMP`, `GpuSparseRgCache` slices, `lazy_flat`, `COL_FIXED`, `COL_VARCHAR_DICT`, and storage ZoneMap metadata directly in VRAM with **zero disk/CPU scan and zero H2D transfer** (and zero query-result caching).
  - Storage-statistics fast paths (`storage_minmax`, `storage_pruned_empty`), `RowGroupPruner`, and read-only resident caches (`column_page_cache`, `lex_dictionary_cache`, `stage_scan_cache`, `joined_result_cache`) also activate only on read-only checkpointed tables.
- **Without `--read-only` (default `read_only=False`, writable, uncheckpointed WAL, or `:memory:` database)**:
  - Persistent GPU column-store upload and read-only storage fast paths are bypassed so concurrent or subsequent DML writes (`INSERT`/`UPDATE`/`DELETE` without `CHECKPOINT`) can never observe stale resident data.
  - Queries execute cleanly via streaming fused / `tcr_pipeline` operators (or fall back cleanly to DuckDB under `--mode auto`) with zero errors and zero stale cache.
- **Pluggable Lakehouse Storage (`ParquetDirectAdapter` & `VortexDirectAdapter`)**:
  - `StorageSourceFactory` (`duckdb_extension/src/storage/storage_source_factory.{hpp,cpp}`) dispatches `LOGICAL_GET` across `DuckDBSegmentAdapter`, `ParquetDirectAdapter` (local Parquet `DATA_PAGE_V1/V2`, `< 1 ms` Footer/ColumnIndex pruning, `PLAIN`/`RLE_DICTIONARY`/`DELTA_BINARY_PACKED`, GPU `SNAPPY`/`LZ4_RAW`/`libnvcomp` decompression via `native/runtime/gpu_codec.hip`; strict fail-closed on remote FS, `hive_partitioning`, `union_by_name`, encrypted, nested `LIST`/`STRUCT`/`MAP`, `INT96`), and `VortexDirectAdapter` (`read_vortex('<path>.vortex')` parsing Linux Foundation `vortex-data` `VTXF` FlatBuffers + FastLanes/FSST directly into `COL_FIXED_COMP` / `COL_VARCHAR_NATIVE_COMP`, failing closed cleanly on `UNSUPPORTED_VORTEX_LAYOUT`).
- **Multi-Stream `ScratchArenaPool` & Diagnostic Toggles**: `ScratchArenaPool` (`native/runtime/scratch_arena_pool.{hpp,hip}`, `TQEX_GPU_EXEC_SLOTS` default `6`, `>= 2` Fast Lane anti-HOL slots + Heavy Lane VRAM-budget-accounted dynamic borrow + Single-Flight upload coalescing) enables concurrent multi-stream GPU execution with zero deadlocks. Set `TQEX_GPU_COLUMN_STORE=0` to disable the resident GPU column store for A/B profiling, `TQEX_GPU_STORE_BUDGET_BYTES=<bytes>` (`>= 268435456`, i.e., 256 MiB) to cap unified VRAM residency, `TQEX_FORCE_PHYSICAL_VARIANT=<variant_id>` for fail-closed differential oracle testing, or `TQEX_GPU_SUBTREE_PUSHDOWN=0` / `TQEX_GPU_SUBTREE_MIN_ROWS` / `TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK=1` for `--mode auto` fragment pushdown diagnostics.

### 2.4 `--require-native` Failure Behavior & `support_code` Contract

When `--require-native` (`SET tqex_required=true`) is active, TenzzaDB enforces a **fail-closed** contract at prepare/execution time — it never silently falls back to DuckDB CPU (`cpu_fallback_executions` remains `0`, CLI exits with code `1`).

Defined in `duckdb_extension/src/include/tqex_support.hpp`:

| `support_code` | Trigger Condition | Behavior under `--mode auto` | Behavior under `--require-native` |
|---|---|---|---|
| `SUPPORTED` | Complete plan lowered to childless `PhysicalTqexExecution` | Executes on TenzzaDB (`fused` or `tcr_pipeline`) | Executes on TenzzaDB (`fused` or `tcr_pipeline`) |
| `MODE_DUCKDB` | `--mode duckdb` requested | Executes on DuckDB (`duckdb_fallback`) | N/A (`duckdb` mode explicitly selects DuckDB) |
| `NATIVE_PLAN_UNAVAILABLE` | Top-level plan topology is outside native lowering (e.g., window function, recursive CTE, unsupported `ORDER BY` without `LIMIT`, table function `range()`) | Falls back to DuckDB (`duckdb_fallback`, exit `0`) | Fails closed with `NATIVE_PLAN_UNAVAILABLE` (exit `1`) |
| `UNSUPPORTED_LOGICAL_OPERATOR` | Logical operator node has no native lowering (including direct `read_parquet(...)`) | Falls back to DuckDB (`duckdb_fallback`) | Fails closed with `UNSUPPORTED_LOGICAL_OPERATOR` (exit `1`) |
| `UNSUPPORTED_EXPRESSION` | Scalar/filter/aggregate expression not lowered natively | Falls back to DuckDB (`duckdb_fallback`) | Fails closed with `UNSUPPORTED_EXPRESSION` (exit `1`) |
| `UNSUPPORTED_TYPE` | Column or expression type unsupported by native operator | Falls back to DuckDB (`duckdb_fallback`) | Fails closed with `UNSUPPORTED_TYPE` (exit `1`) |
| `NATIVE_OPERATOR_UNAVAILABLE` | Required native C ABI / operator missing for requested shape | Falls back to DuckDB (`duckdb_fallback`) | Fails closed with `NATIVE_OPERATOR_UNAVAILABLE` (exit `1`) |
| `GPU_IMPLEMENTATION_UNAVAILABLE` | `--mode tqex-gpu` requested without GPU implementation or CUDA/ROCm device | Falls back to DuckDB under `auto` | Fails closed (exit `1`) with hint to use `--mode tqex-hybrid --device cpu` or `--mode auto` |
| `BACKEND_UNAVAILABLE` | Native shared library (`libtqex_libtorch.so` / `libtqex_rocm_fast.so`) unavailable or invalid device index | Falls back to DuckDB under `auto` | Fails closed (exit `1`) |
| `EXECUTION_NOT_WIRED` | Lowered shape not wired to physical executor | Falls back to DuckDB | Fails closed (exit `1`) |
| `MEMORY_ADMISSION_REJECTED` | Estimated operator memory exceeds safety/admission budget | Falls back to DuckDB | Fails closed (exit `1`) |
| `NOT_EVALUATED` | Initial status before any SQL statement is planned | `kernel_tier="none"`, `operator_family=""` | `kernel_tier="none"`, `operator_family=""` |

---

## 3. Resident GPU Column Store C ABI (1-to-1 Coverage of `tqex_gpu_column_store_c_api.h`)

Entrypoint: `extern "C" const tqex_gpu_store::GpuColumnStoreAPI *tqex_gpu_column_store_v1()` (`native/include/tqex_gpu_column_store_c_api.h`, routed process-wide via `NativeAggregateBackend::FastGpuColumnStoreAPI()`) — **47 C ABI symbols total** (1 entrypoint + 25 store/compressed-upload/sparse-RG/dictionary/codec/arena-pool/invalidation/pinning/diagnostics functions + 21 `res_*` resident GPU operators; 100% covered below).

### 3.1 Store Management, Compressed Uploads, Sparse RowGroups, Codec, Arena Pool, Incremental Invalidation, Pinning & Streaming GPU Global Dictionary Builder (25 C ABI Functions)

| C ABI Member (`GpuColumnStoreAPI`) | Implementation File | Role & Supported Encodings |
|---|---|---|
| `has_col` | `native/src/tqex_gpu_column_store.hip` | Returns `ColLayout` (`COL_ABSENT`, `COL_FIXED`, `COL_VARCHAR_FLAT`, `COL_VARCHAR_COMP`, `COL_VARCHAR_DICT`, `COL_VARCHAR_NATIVE_COMP`, `COL_FIXED_COMP`) for a `ColKey{table_hash, row_count, col_idx}`. |
| `upload_fixed` | `native/src/tqex_gpu_column_store.hip` | Uploads 1B/2B/4B/8B fixed-width column (`COL_FIXED`) + optional validity mask and builds the 64K-row block ZoneMap (`h_blk_min`/`h_blk_max`). |
| `upload_varchar_flat` | `native/src/tqex_gpu_column_store.hip` | Uploads contiguous UTF-8 `VARCHAR` column (`COL_VARCHAR_FLAT`) with non-empty row indices and per-row lengths. |
| `upload_varchar_comp` | `native/src/tqex_gpu_column_store.hip` | Uploads raw DuckDB dictionary + FSST-compressed `VARCHAR` segments (`COL_VARCHAR_COMP`) without CPU FSST decoding. |
| `upload_fixed_comp` | `native/src/tqex_gpu_fixed_comp.hip` | Uploads native persistent compressed fixed-width segments (`COL_FIXED_COMP`: `Constant`, `RLE`, 4-mode `BitPacking`, `Uncompressed`) + per-segment validity bitmasks + storage ZoneMaps directly to VRAM via `PinnedRingPool`. |
| `upload_varchar_native_comp` | `native/src/tqex_gpu_varchar_native.hip` | Uploads native persistent compressed `VARCHAR` segments (`COL_VARCHAR_NATIVE_COMP`: raw bitpacked `LocalDict` with GPU-precomputed `local_entry_weights`, `FSST`, backwards in-block `Uncompressed`, fallback flat) + per-segment validity bitmasks via `PinnedRingPool`. |
| `has_sparse_rg` | `native/src/tqex_gpu_sparse_rg.hip` | Returns `ColLayout` (`COL_ABSENT`, `COL_FIXED_COMP`, `COL_VARCHAR_NATIVE_COMP`) for a cached per-RowGroup sparse VRAM slice keyed by `SparseRgKey{table_hash, row_count, col_idx, rg_idx}`. |
| `upload_sparse_rg_fixed` | `native/src/tqex_gpu_fixed_comp.hip` | Uploads compressed fixed-width segments for a single surviving RowGroup into the unified LRU-managed `GpuSparseRgCache`. |
| `upload_sparse_rg_varchar` | `native/src/tqex_gpu_sparse_rg.hip` | Uploads native compressed `VARCHAR` segments for a single surviving RowGroup into the unified LRU-managed `GpuSparseRgCache`. |
| `get_storage_stats` | `native/src/tqex_gpu_column_store.hip` | Populates `TqexGpuStorageStats` (`eviction_count`, `resident_bytes`, `last_col_layout`, `compressed_segs_loaded`) live from the single-instance `GpuStoreManager` backing `tqex_storage_stats()`. |
| `gpu_decompress_batch` | `native/runtime/gpu_codec.hip` (`tqex_gpu_decompress_batch_v1`, `tqex_gpu_codec_probe_v1`) | Batched outer block codec decompression (`SNAPPY`, `LZ4_RAW`, optional dynamic `libnvcomp.so` `ZSTD`/`GZIP`) into host or VRAM buffers with strict per-tag bounds checking (`native/include/tqex_gpu_codec_c_api.h`). |
| `arena_pool_stats` | `native/runtime/scratch_arena_pool.hip` (`tqex_gpu_arena_pool_stats_v1`) | Populates `TqexArenaPoolStats` (`total_slots`, `fast_slots`, `heavy_slots`, `active_*_slots`, `max_concurrent_active`, wait latencies, dynamic borrow bytes, and `single_flight_coalesced`) from the multi-stream `ScratchArenaPool`. |
| `clear_all` | `native/src/tqex_gpu_column_store.hip` | Releases all resident GPU columns, `GpuSparseRgCache` slices, and lazy sub-artifacts strictly outside `Store().mu` and resets VRAM residency accounting. |
| `invalidate_table` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_column_store_internal.hpp` | Incrementally evicts only resident columns and `GpuSparseRgCache` slices matching `table_hash` (freeing GPU memory outside `Store().mu`), preserving unrelated sibling tables GPU-resident on DML mutations. |
| `evict_to_free` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_column_store_internal.hpp` | Reclaims at least `target_free_bytes` of unpinned LRU resident columns and sparse RowGroup slices outside `Store().mu` during GPU VRAM OOM recovery. |
| `set_table_pinned` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_column_store_internal.hpp` | Explicitly marks resident columns/slices of `table_hash` (all or specific `col_ids`) as pinned (`<= 80%` of unified VRAM store budget, fail-closed `-2` on overflow) or unpinned; pinned entries are immune to LRU/`evict_to_free` eviction while still evicted by DML `invalidate_table`. |
| `pinned_bytes` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_column_store_internal.hpp` | Returns live total VRAM bytes currently pinned across full columns and `GpuSparseRgCache` slices. |
| `resident_bytes` | `native/src/tqex_gpu_column_store.hip` | Returns total live GPU bytes occupied by resident columns, `GpuSparseRgCache` slices, and lazy sub-artifacts under `TQEX_GPU_STORE_BUDGET_BYTES`. |
| `dict_builder_create` | `native/src/tqex_gpu_column_store.hip` | Creates a streaming GPU global dictionary builder (`COL_VARCHAR_DICT`) for `total_rows`. |
| `dict_builder_push_dict_seg` | `native/src/tqex_gpu_column_store.hip` | Streams a DuckDB persistent dictionary-compressed row-group segment directly into the GPU global dictionary. |
| `dict_builder_push_fsst_seg` | `native/src/tqex_gpu_column_store.hip` | Streams raw FSST-compressed blocks + 256-entry symbol table directly to GPU for device-side decode and dictionary insertion. |
| `dict_builder_push_flat_rows` | `native/src/tqex_gpu_column_store.hip` | Streams uncompressed UTF-8 flat rows into the GPU global dictionary. |
| `dict_builder_mark_nulls` | `native/src/tqex_gpu_column_store.hip` | Records NULL row IDs and empty-string row counts in the dictionary builder so NULL and `''` stay strictly distinct. |
| `dict_builder_finish` | `native/src/tqex_gpu_column_store.hip` | Finalizes dense `uint32_t` global codes and commits the `COL_VARCHAR_DICT` column into the resident store. |
| `dict_builder_destroy` | `native/src/tqex_gpu_column_store.hip` | Destroys an active or aborted dictionary builder and releases temporary staging buffers. |

### 3.2 Resident GPU TCR Operators (All 21 `res_*` C ABI Operators)

Every operator below executes with **`kernel_tier = "fused"`**, zero LibTorch dependency (compiled into both `libtqex_rocm_fast.so` and `libtqex_libtorch.so`), full CUDA + AMD ROCm HIP wave32/wave64 portability, and requires a `--read-only` checkpointed DuckDB table for VRAM residency.

| # | C ABI Operator (`GpuColumnStoreAPI`) | Implementation File | Extension Dispatcher (`duckdb_extension/src/runtime/`) | Exact `operator_family` | SQL Pattern | Types & Encodings |
|---:|---|---|---|---|---|---|
| 1 | `res_fixed_reduce` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_fixed_comp.hip` | `legacy_scans/tl_fused_scan_a.cpp` (`TryTlFixedScanReduce`), `exec_dispatch.cpp` (`TryGpuLinearAggregateScan`) | `ungrouped_fixed_aggregate` | `SELECT COUNT(*) [WHERE col <op> val]`, `SUM(c0)`, `AVG(c0)`, `SUM(c0), AVG(c0), AVG(c1)`, `MIN(c0), MAX(c0)`, and affine `LINEAR_AGGREGATE_SCAN` (`SUM(c + k)`) | `TINYINT`..`BIGINT`, `DATE`, `TIMESTAMP`; Tier A direct `COL_FIXED_COMP` (zero CPU unpack) or `COL_FIXED`; exact 128-bit sums (`RES_OP_FILTER_COUNT`, `RES_OP_REDUCE_1COL`, `RES_OP_REDUCE_2COL`, `RES_OP_MINMAX`); TileLang `tcr_res_*` kernels |
| 2 | `res_distinct_i64` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_fixed_comp.hip` | `legacy_scans/tl_fused_scan_a.cpp` (`TryTlDistinctI64Scan`), `fragment_subtree_multi_agg_exec.cpp` | `ungrouped_fixed_distinct`, `subtree_grouped_fixed_multi_agg` | `SELECT COUNT(DISTINCT col)` | `TINYINT`..`BIGINT`, `DATE`, `TIMESTAMP`; Tier A direct `COL_FIXED_COMP` or `COL_FIXED` |
| 3 | `res_string_distinct` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_varchar_native.hip` | `legacy_scans/tl_fused_scan_a.cpp` (`TryTlStringDistinctScan`) | `ungrouped_string_distinct` | `SELECT COUNT(DISTINCT str_col)` | `VARCHAR`; native `COL_VARCHAR_NATIVE_COMP` (LocalDict + direct FSST + backwards Uncompressed), `COL_VARCHAR_DICT`, `COL_VARCHAR_COMP`, `COL_VARCHAR_FLAT` |
| 4 | `res_string_contains_count` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_varchar_native.hip` | `legacy_scans/tl_fused_scan_b.cpp` (`TryTlStringContainsCountScan`) | `filtered_string_contains_count` | `SELECT COUNT(*) FROM t WHERE str_col [NOT] LIKE '%lit%'` | `VARCHAR`; `COL_VARCHAR_NATIVE_COMP` (`local_entry_weights` + register-only early-exit FSST NFA), `COL_VARCHAR_DICT` (`tcr_res_dict_contains_bits` + `tcr_res_dict_bitmask_count`), `COL_VARCHAR_COMP`, `COL_VARCHAR_FLAT` |
| 5 | `res_fixed_count_topn` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_fixed_comp.hip` | `legacy_scans/numeric_count_scan.cpp` (`TryNumericStream`), `fragment_subtree_multi_agg_exec.cpp` | `grouped_fixed_count_topn`, `subtree_grouped_fixed_multi_agg` | `SELECT k, COUNT(*) FROM t [WHERE k <> val] GROUP BY k ORDER BY COUNT(*) DESC LIMIT K` (or full dense domain) | `TINYINT`..`BIGINT`; Tier A direct `COL_FIXED_COMP` (with RLE run-weight acceleration when `!seg_has_null` + L2 sketch) or `COL_FIXED` (`tcr_res_dense_count_i8`) |
| 6 | `res_fixed_len_avg_topn` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_varchar_native.hip` | `legacy_scans/fused_length_avg_scan.cpp` (`TryFusedLengths`) | `grouped_fixed_length_avg_topn` | `SELECT k, AVG(LENGTH(s)), COUNT(*) FROM t WHERE s <> '' GROUP BY k [HAVING COUNT(*) > N] ORDER BY AVG(...) DESC/ASC LIMIT K` | Key `TINYINT`..`BIGINT` (`COL_FIXED_COMP` / `COL_FIXED`) + `VARCHAR` (`COL_VARCHAR_NATIVE_COMP` / `COL_VARCHAR_DICT` / `COL_VARCHAR_COMP` / `COL_VARCHAR_FLAT`); TileLang `tcr_res_dense_len_avg_i32` |
| 7 | `res_string_key_agg` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_varchar_native.hip` | `legacy_scans/tl_fused_scan_a.cpp` (`TryTlStringKeyAggScan`) | `grouped_string_key_agg` | `SELECT [URL_HOST_EXTRACT(s) \| s], AVG(STRLEN(s) \| LENGTH(s)), COUNT(*), [MIN(s)] FROM t [WHERE s <> ''] GROUP BY 1 [HAVING COUNT(*) > N] ORDER BY ... LIMIT K` | `VARCHAR`; `COL_VARCHAR_NATIVE_COMP` (`local_entry_weights` + `FsstExtractHostEarlyExit` with `sym_has_newline[4]` + exact byte-verified `lazy_hash_idx`), `COL_VARCHAR_DICT`, `COL_VARCHAR_COMP`, `COL_VARCHAR_FLAT` |
| 8 | `res_string_count_topn` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_varchar_native.hip` | `legacy_scans/tl_fused_scan_b.cpp` (`TryTlStringCountTopNScan`) | `grouped_string_count_topn` | `SELECT s, COUNT(*) FROM t [WHERE s <> ''] GROUP BY s ORDER BY COUNT(*) DESC LIMIT K` | `VARCHAR`; `COL_VARCHAR_NATIVE_COMP` (`local_entry_weights` + Cascaded 2-Level L2 Blocked Bloom Top-K + exact byte-verified `lazy_hash_idx`), `COL_VARCHAR_DICT` (`tcr_res_dict_count_u32`), `COL_VARCHAR_COMP`, `COL_VARCHAR_FLAT` |
| 9 | `res_fixed_grouped_distinct_i64` | `native/src/tqex_gpu_grouped_distinct_pair.hip`, `tqex_gpu_fixed_comp.hip` | `legacy_scans/gpu_grouped_distinct_pair_scan.cpp` (`TryResIntDistinctScan` via `int_distinct_scan.cpp`) | `grouped_fixed_distinct_topn` | `SELECT k, [COUNT(*)], COUNT(DISTINCT d), [SUM(v)], [AVG(v)] FROM t GROUP BY k ORDER BY COUNT(DISTINCT d) DESC \| COUNT(*) DESC LIMIT K` | `TINYINT`..`BIGINT`; Tier A `COL_FIXED_COMP` with **per-segment RLE run-skipping** (gated on `!seg_has_null`) + Tier B `lazy_flat` / `COL_FIXED`; runtime `hipDeviceAttributeL2CacheSize`-budgeted inline distinct |
| 10 | `res_pair_heavy_agg` | `native/src/tqex_gpu_grouped_distinct_pair.hip` | `legacy_scans/gpu_grouped_distinct_pair_scan.cpp` (`TryResPairHeavyScan` via `tl_fused_scan_a.cpp`) | `grouped_pair_heavy_agg` | `SELECT k0, k1, COUNT(*), [SUM(v0)], [AVG(v1)] FROM t [WHERE s <> ''] GROUP BY k0, k1 ORDER BY COUNT(*) DESC LIMIT K` | `TINYINT`..`BIGINT` (`COL_FIXED_COMP` Tier B GPU warp-unpack / `COL_FIXED`) + optional non-empty `VARCHAR` filter (`COL_VARCHAR_NATIVE_COMP` / `COL_VARCHAR_DICT` / `COL_VARCHAR_COMP` / `COL_VARCHAR_FLAT`); cascaded 2-level L2 blocked 64-bit Bloom + spin-free exact agg |
| 11 | `res_composite_str_count_topn` | `native/src/tqex_gpu_string_grouped_agg.hip` | `legacy_scans/gpu_string_grouped_scan_a.cpp` (`TryGpuCompositeStrCount`) | `grouped_composite_string_count_topn`, `grouped_fixed_count_topn` | `SELECT [i0[, i1]], s, COUNT(*) FROM t [WHERE s <> ''] GROUP BY ... [ORDER BY COUNT(*) DESC] LIMIT K [OFFSET M]` (incl. `EXTRACT(minute)` / `DATE_TRUNC('minute')` and 2-path exact unordered `GROUP BY ... LIMIT K [OFFSET M]`) | `VARCHAR` (`COL_VARCHAR_NATIVE_COMP` / `COL_VARCHAR_DICT`) + 0–2 fixed keys (`COL_FIXED_COMP` / `COL_FIXED`, `ResIntTransform`); supports Path 1 aggregate-free early-stop and Path 2 2-pass RowGroup-pruned global counting |
| 12 | `res_str_distinct_group_agg` | `native/src/tqex_gpu_string_grouped_agg.hip` | `legacy_scans/gpu_string_grouped_scan_a.cpp` (`TryGpuStrDistinctGroup`) | `grouped_string_distinct_agg` | `SELECT [i0,] s, COUNT(DISTINCT d) FROM t [WHERE s <> ''] GROUP BY ... ORDER BY COUNT(DISTINCT d) DESC LIMIT K` | `VARCHAR` (`COL_VARCHAR_NATIVE_COMP` / `COL_VARCHAR_DICT`) + optional fixed key + `BIGINT`/`INTEGER` distinct column (`COL_FIXED_COMP` / `COL_FIXED`) |
| 13 | `res_contains_grouped_agg` | `native/src/tqex_gpu_string_grouped_agg.hip` | `legacy_scans/gpu_string_grouped_scan_b.cpp` (`TryGpuContainsGrouped`) | `filtered_string_contains_grouped_agg` | `SELECT s_key, COUNT(*), [MIN(s0)], [MIN(s1)], [COUNT(DISTINCT d)] FROM t WHERE s1 [NOT] LIKE '%lit1%' [AND s2 [NOT] LIKE '%lit2%'] [AND s_key <> ''] GROUP BY s_key ORDER BY COUNT(*) DESC LIMIT K` | `VARCHAR` (`COL_VARCHAR_NATIVE_COMP` / `COL_VARCHAR_DICT`) + optional fixed `distinct_col` (`COL_FIXED_COMP` / `COL_FIXED`); cost-ordered predicate-first late materialization (`<> ''` -> `LIKE` -> `NOT LIKE` -> payload `MIN`/`DISTINCT`) |
| 14 | `res_point_select_i64` | `native/src/tqex_gpu_filtered_topn_grouped.hip`, `tqex_gpu_fixed_comp.hip` | `legacy_scans/gpu_filtered_topn_grouped_scan.cpp` (`TryGpuPointSelect`) | `point_select_fixed` | `SELECT <cols> FROM t WHERE col = const` | `TINYINT`..`BIGINT`, `DATE`, `TIMESTAMP` (`RowGroupPruner` + `GpuSparseRgCache` / Tier A `COL_FIXED_COMP` / `COL_FIXED` + 64K-row ZoneMap pruning); late materialization of projected columns via DuckDB storage fetch |
| 15 | `res_filtered_topn` | `native/src/tqex_gpu_filtered_topn_grouped.hip` | `legacy_scans/gpu_filtered_topn_grouped_scan.cpp` (`TryGpuFilteredTopN`) | `filtered_order_topn` | `SELECT <cols> FROM t WHERE [up to 4 fixed preds] [AND s [NOT] LIKE '%lit%'] [AND s2 <> ''] ORDER BY k0 [DESC/ASC][, k1 DESC/ASC] LIMIT K [OFFSET O]` (`K+O <= 1024`) | Fixed predicates (`RP_EQ`..`RP_IN`, up to 8 `IN` values) on `COL_FIXED_COMP` / `COL_FIXED`, optional `COL_VARCHAR_NATIVE_COMP` / `COL_VARCHAR_DICT` `LIKE` / `<> ''` filter, 1–2 fixed or native compressed string order keys (LocalDict min-K + 8B-prefix early-exit FSST compare); late-fetches wide payload columns for winning row IDs only |
| 16 | `res_selective_grouped_topn` | `native/src/tqex_gpu_filtered_topn_grouped.hip` | `legacy_scans/gpu_filtered_topn_grouped_scan.cpp` (`TryGpuSelectiveGrouped`) | `selective_grouped_topn` | `SELECT [i0..i2], [s0[, s1] \| CASE WHEN c0=v0 AND c1=v1 THEN s0 ELSE '' END], COUNT(*) FROM t WHERE [up to 8 fixed preds] [AND s <> ''] GROUP BY ... ORDER BY COUNT(*) DESC \| i0 ASC LIMIT K [OFFSET O]` | Up to 8 fixed predicates (`COL_FIXED_COMP` Tier B / `COL_FIXED` + ZoneMap pruning), 0–3 integer keys (`ResIntTransform`), 0–2 `COL_VARCHAR_NATIVE_COMP` / `COL_VARCHAR_DICT` keys, optional conditional `CASE WHEN` string key |
| 17 | `res_grouped_fixed_multi_agg` | `native/src/tqex_gpu_grouped_multi_agg.hip` | `fragment_subtree_multi_agg_exec.cpp` (`LogicalGpuFragment` / `PhysicalGpuFragmentSource`) | `subtree_grouped_fixed_multi_agg` | General leaf grouped/ungrouped multi-aggregate over fixed/temporal columns: `0..8` fixed filters (`=`, `<>`, `<`, `<=`, `>`, `>=`, `IS [NOT] NULL`), `0..2` keys (identity, UTC hour/minute, Gregorian day/month/year, conditional `CASE`), `0..8` aggs (`COUNT(*)`, `COUNT(col)`, exact 128-bit `SUM`/`AVG`, `MIN`/`MAX`, `SUM(CASE ...)`, `COUNT(DISTINCT)`) | `TINYINT`..`BIGINT`, `UTINYINT`..`UINTEGER`, `DATE`, `TIMESTAMP`, `TIMESTAMP_TZ` (`COL_FIXED_COMP` Tier B GPU warp-unpack / 2M-tile streaming & `COL_FIXED`); direct-indexed SMEM/global paths (`S <= 64` / `S <= 65536`), adaptive lock-free tagged owner-row hash table (`1<<20`..`1<<26`), small-domain 64-bit bitmask + lock-free 64-bit `COUNT(DISTINCT)`, `Scratch().mu` lock, RAII VRAM cleanup, fail-closed `-2` |
| 18 | `res_sparse_selective_grouped` | `native/src/tqex_gpu_sparse_rg.hip` | `legacy_scans/gpu_filtered_topn_grouped_scan.cpp` (`TryGpuSelectiveGrouped`) | `selective_grouped_topn` | RowGroup-pruned selective grouped Top-N over sparse per-RowGroup slices (`rg_ids[num_rgs]`) | Sparse `COL_FIXED_COMP` + `COL_VARCHAR_NATIVE_COMP` slices in `GpuSparseRgCache` under unified LRU |
| 19 | `res_sparse_contains_grouped` | `native/src/tqex_gpu_sparse_rg.hip` | `legacy_scans/gpu_string_grouped_scan_b.cpp` (`TryGpuContainsGrouped`) | `filtered_string_contains_grouped_agg` | Predicate-first substring-filtered grouped aggregation (`COUNT(*)`, `MIN`, `COUNT(DISTINCT)`) over surviving sparse RowGroup slices (`rg_ids[num_rgs]`) | Sparse `COL_FIXED_COMP` + `COL_VARCHAR_NATIVE_COMP` slices in `GpuSparseRgCache` under unified LRU |
| 20 | `res_sparse_filtered_topn` | `native/src/tqex_gpu_sparse_rg.hip` | `legacy_scans/gpu_filtered_topn_grouped_scan.cpp` (`TryGpuFilteredTopN`) | `filtered_order_topn` | Top-K ZoneMap-ordered filtered Top-N (strict `>` / `<` tie safety) over earliest surviving sparse RowGroup slices (`rg_ids[num_rgs]`) | Sparse `COL_FIXED_COMP` + `COL_VARCHAR_NATIVE_COMP` slices in `GpuSparseRgCache` under unified LRU |
| 21 | `res_fixed_len_avg_topn_v2` | `native/src/tqex_gpu_column_store.hip`, `tqex_gpu_varchar_native.hip` | `legacy_scans/fused_length_avg_scan.cpp` (`TryFusedLengths`) | `grouped_fixed_length_avg_topn` | `SELECT k, AVG(STRLEN(s) \| LENGTH(s)), COUNT(*) FROM t WHERE s <> '' GROUP BY k [HAVING COUNT(*) > N] ORDER BY AVG(...) DESC/ASC LIMIT K` with explicit `byte_length` mode (`1` = byte `STRLEN` via `sym_len`, `0` = UTF-8 codepoint `LENGTH` via `sym_utf8_len`) | Key `TINYINT`..`BIGINT` (`COL_FIXED_COMP` / `COL_FIXED`) + `VARCHAR` (`COL_VARCHAR_NATIVE_COMP` / `COL_VARCHAR_DICT` / `COL_VARCHAR_COMP` / `COL_VARCHAR_FLAT`) |

### 3.3 General GPU Subtree Pushdown under `--mode auto` (`FragmentPushdown` / `PhysicalGpuFragmentSource`)

Implemented in `duckdb_extension/src/planner/fragment_pushdown.{hpp,cpp}` and `duckdb_extension/src/runtime/fragment_subtree_multi_agg_{match,exec}.cpp`, invoked by `duckdb_extension/src/tqex_optimizer_hook.cpp` strictly when `mode="auto"`, `!require_native`, and whole-query lowering declined the top-level plan (e.g., complex DuckDB-only functions above large leaf subtrees). Unified with whole-query execution through `FastGpuColumnStoreAPI()`, global `ScopedGpuUploadStripes`, and native `COL_FIXED_COMP` / `COL_FIXED` residency:

| Subtree Pattern / Fast Path | Resident C ABI Operator(s) | `kernel_tier` / `operator_family` | Scope & Execution Guarantees |
|---|---|---|---|
| **Pattern A**: Leaf `Aggregate` over `[GET -> (FILTER \| PROJECTION)*]` | `res_grouped_fixed_multi_agg` | `fused` / `subtree_grouped_fixed_multi_agg` | Read-only checkpointed DuckDB tables with `>= 100K` rows (`TQEX_GPU_SUBTREE_MIN_ROWS`); `0..8` fixed filters, `0..2` fixed/temporal/`CASE` keys (preserving exact SQL NULL semantics for `CASE` keys), `0..8` aggs (128-bit `SUM`/`AVG`, `MIN`/`MAX`, `SUM(CASE ...)`, small-domain bitmask + lock-free 64-bit `COUNT(DISTINCT)`). Shares `COL_FIXED_COMP` natively via `duckdb_segment_reader.hpp` (`FAST_ONLY`, zero LibTorch). |
| **Ungrouped `COUNT(DISTINCT)` fast path**: Unfiltered ungrouped single `COUNT(DISTINCT fixed_col)` | `res_distinct_i64` | `fused` / `subtree_grouped_fixed_multi_agg` | Direct single-column GPU distinct count inside complex CTE/subquery/window plans without invoking multi-agg hash tables. |
| **Pattern B**: Leaf `TOP_N` over `GROUP BY k -> COUNT(*)` (`ORDER BY COUNT(*) DESC LIMIT K [OFFSET O]`) | `res_fixed_count_topn` (fallback: `res_grouped_fixed_multi_agg` + `partial_sort`) | `fused` / `subtree_grouped_fixed_multi_agg` | Optional `k <> val` filter; handles tens of millions of distinct `BIGINT` keys directly on `COL_FIXED_COMP` / `COL_FIXED` using L2-resident upper-bound sketches. |
| **Fail-safe CPU fallback**: VRAM exhaustion, capacity overflow (`rc == -2`), evicted column, or device error | In-process `ExecuteCpuFallbackScan` | `duckdb_fallback` / `subtree_cpu_fallback` | Guarantees 100% query completion and exact DuckDB parity without crashing or returning partial results. |

**Environment knobs**: `TQEX_GPU_SUBTREE_PUSHDOWN` (`1` default, `0` disables subtree pushdown), `TQEX_GPU_SUBTREE_MIN_ROWS` (`100000` default minimum base-table rows), `TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK` (`1` forces the fail-safe CPU fallback path for testing), `TQEX_GPU_STORE_BUDGET_BYTES` (unified VRAM LRU budget, minimum `256 MiB`), and `TQEX_GPU_COLUMN_STORE=0` (disables both resident store and subtree pushdown).

---

## 4. TileLang Streaming Fused C ABI (`tqex_tcr_fused_c_api.h`) & 28 AOT Kernels

When a query runs without a resident column hit (e.g., streaming path or explicit `TQEX_GPU_COLUMN_STORE=0`), `duckdb_extension/src/runtime/legacy_scans/tl_fused_scan_*.cpp` dispatches directly to the 8 pinned-async double-buffered TileLang C ABI tables exported in `native/include/tqex_tcr_fused_c_api.h` (`native/src/tqex_tcr_fused_api.hip`, `native/src/tqex_tcr_string_fused_api.hip`):

| Exported C ABI Function | Extension Dispatcher (`legacy_scans/tl_fused_scan_{a,b}.cpp`) | `kernel_tier` | Exact `operator_family` | SQL Pattern & Encodings |
|---|---|---|---|---|
| `tqex_tl_fixed_reduce_v1()` | `TryTlFixedScanReduce` | `fused` | `ungrouped_fixed_aggregate` | Streaming pinned-async 64K-row fixed reductions (`FIXED_FILTER_COUNT_I16`, `FIXED_REDUCE_1COL_I16`, `FIXED_REDUCE_2COL_I16`, `FIXED_REDUCE_1COL_I64_128`, `FIXED_REDUCE_2COL_I64_128`, `FIXED_MINMAX_I32`) |
| `tqex_tl_distinct_i64_v1()` | `TryTlDistinctI64Scan` | `fused` | `ungrouped_fixed_distinct` | Streaming pinned-async `COUNT(DISTINCT int64)` over fixed-width integer/temporal columns |
| `tqex_tl_pair_heavy_v1()` | `TryTlPairHeavyScan` | `fused` | `grouped_pair_heavy_agg` | Streaming 2-stage heavy-hitter grouped pair `(k0, k1)` -> `COUNT(*)`, `SUM`, `AVG` (resident path via `TryResPairHeavyScan` tried first) |
| `tqex_tl_string_distinct_v1()` | `TryTlStringDistinctScan` | `fused` | `ungrouped_string_distinct` | Streaming exact `COUNT(DISTINCT VARCHAR)` supporting both flat UTF-8 slots and raw GPU-decoded FSST slots (`FsstBatchSlot`) |
| `tqex_tl_string_key_agg_v1()` | `TryTlStringKeyAggScan` | `fused` | `grouped_string_key_agg` | Streaming fused string transform (URL host extraction) + length + grouped hash-agg + prefix-guarded string `MIN` + `HAVING` (flat & GPU FSST slots) |
| `tqex_tl_string_contains_v1()` | `TryTlStringContainsCountScan`, `TryTlStreamedTextGroupedScan` | `fused` | `filtered_string_contains_count`, `filtered_string_contains_grouped_agg` | TileLang shared-memory Boyer-Moore-Horspool `[NOT] LIKE '%lit%'` count-only or mask filter (flat & GPU FSST slots) |
| `tqex_tl_small_grouped_agg_v1()` | `TryTlStreamedTextGroupedScan` | `fused` | `filtered_string_contains_grouped_agg` | GPU small-group aggregator (`<= 65,536` surviving rows): optional 2nd `[NOT] LIKE` + `VARCHAR` key + `COUNT(*)` + 0–2 `MIN(VARCHAR)` + optional `COUNT(DISTINCT int64)` |
| `tqex_tl_string_count_topn_v1()` | `TryTlStringCountTopNScan` | `fused` | `grouped_string_count_topn` | Lock-free zero-spin weighted `GROUP BY VARCHAR ORDER BY COUNT(*) DESC LIMIT K` (flat & GPU FSST slots) |

**All 28 AOT-lowered TileLang PrimFuncs** (`native/tilelang/tcr_fused_ops.py` -> `native/src/tqex_tl_tcr_generated_{cuda.cu,hip.hip}` + `tqex_tl_tcr_generated.hpp`):

- **Streaming fixed/distinct/Bloom (8)**: `tcr_fused_filter_count_i16`, `tcr_fused_reduce_1col_i16`, `tcr_fused_reduce_2col_i16`, `tcr_fused_reduce_1col_i64_exact128`, `tcr_fused_reduce_2col_i64_exact128`, `tcr_fused_minmax_i32`, `tcr_fused_distinct_insert_i64`, `tcr_fused_bloom2_mark_pair`.
- **Streaming string & GPU FSST (7)**: `tcr_fused_string_hash_batch`, `tcr_fused_extract_host_and_len`, `tcr_fused_contains_count`, `tcr_fused_contains_mask`, `tcr_fused_fsst_contains_count`, `tcr_fused_fsst_strlen_batch`, `tcr_fused_fsst_decode_batch`.
- **Resident GPU column-store kernels (10)**: `tcr_res_filter_count_i8`, `tcr_res_reduce_1col_i8`, `tcr_res_reduce_2col_i8_i16`, `tcr_res_reduce_1col_i32`, `tcr_res_dense_count_i8`, `tcr_res_dense_len_avg_i32`, `tcr_res_dict_count_u32`, `tcr_res_dict_contains_bits`, `tcr_res_dict_bitmask_count`, `tcr_res_fsst_contains_mask`.
- **Expr Engine `E2` AOT Fused Templates (3)**: `tl_expr_cond_affine_f64`, `tl_expr_date_trunc_min_i64`, `tl_expr_decimal_revenue_i64`.

---

## 5. Streaming Fused & Storage Metadata Fast Paths (`runtime/exec_*.cpp` & `runtime/legacy_scans/*.cpp`)

All dispatchers below execute with **`kernel_tier = "fused"`** and are tried in priority order inside `exec_dispatch.cpp` / `exec_grouped_agg.cpp` / `exec_filter_scan.cpp` / `exec_topn_window.cpp` (and their `legacy_scans/*.cpp` helpers) on read-only checkpointed DuckDB tables when the corresponding GPU/storage preconditions match:

| Source File & Dispatcher | `kernel_tier` | Exact `operator_family` | SQL Pattern | Types / Encodings & `--read-only` Semantics |
|---|---|---|---|---|
| `runtime/exec_filter_scan.cpp` (`FilteredScanCanPruneToEmpty` / `filtered_scan_pruned_empty`) | `fused` | `storage_pruned_empty` | `SELECT <cols> FROM t WHERE <unsatisfiable range/eq>` | Exact DuckDB segment ZoneMap statistics prove 0 matching rows; returns empty chunk in O(1) (`--read-only` table stats). |
| `runtime/exec_dispatch.cpp` (`TryGetUngroupedMinMaxStorageValues` / `fast_min_max_from_storage`) | `fused` | `storage_minmax` | `SELECT MIN(c), MAX(c) FROM t` (unfiltered ungrouped min/max) | Exact storage statistics for fixed/temporal columns when no NULL/filter ambiguity exists (`--read-only` checkpointed table). |
| `runtime/exec_dispatch.cpp` (`TryGpuLinearAggregateScan`) | `fused` | `ungrouped_fixed_aggregate` | Unfiltered `LINEAR_AGGREGATE_SCAN` (`SUM(col + const)` affine reductions) | Uploads `COL_FIXED_COMP` via `FastGpuColumnStoreAPI()` and evaluates `SUM(x + c) = SUM(x) + c * COUNT(x)` via `res_fixed_reduce(RES_OP_REDUCE_1COL)` (`--read-only` + GPU device 0). |
| `runtime/legacy_scans/numeric_count_scan.cpp` (`TryNumericStream`) | `fused` | `grouped_fixed_count_topn` (resident) / `streaming_numeric_count` (streaming) | `SELECT k, COUNT(*) FROM t [WHERE k <> val] GROUP BY k [ORDER BY COUNT(*) DESC LIMIT K]` | `SMALLINT`, `INTEGER`, `BIGINT`; resident `COL_FIXED_COMP` `res_fixed_count_topn` first (`--read-only`), else streaming GPU `tqex_numeric_count` (`native/src/tqex_rocm_numeric_count.hip`). |
| `runtime/legacy_scans/fused_length_avg_scan.cpp` (`TryFusedLengths`) | `fused` | `grouped_fixed_length_avg_topn` (resident) / `streaming_length_avg` (streaming) | `SELECT k, AVG(STRLEN(s) \| LENGTH(s)), COUNT(*) FROM t WHERE s <> '' GROUP BY k [HAVING ...] ORDER BY ... LIMIT K` | `TINYINT`..`BIGINT` (`COL_FIXED_COMP`) + `VARCHAR` (`COL_VARCHAR_NATIVE_COMP`); resident `res_fixed_len_avg_topn_v2` (byte vs UTF-8) first, else streaming GPU `tqex_length_avg` (`native/src/tqex_rocm_length_avg.hip`). Requires `--read-only` + GPU device 0. |
| `runtime/legacy_scans/int_distinct_scan.cpp` (`TryIntDistinctStream`) | `fused` | `grouped_fixed_distinct_topn` (resident) / `streaming_fixed_distinct` (streaming) | `SELECT k, [COUNT(*)], COUNT(DISTINCT d), [SUM(v)], [AVG(v)] FROM t GROUP BY k ORDER BY ... LIMIT K` | `TINYINT`..`BIGINT`; tries resident `TryResIntDistinctScan` (`COL_FIXED_COMP` per-segment RLE `res_fixed_grouped_distinct_i64`) first, else streaming GPU `tqex_int_distinct` (`native/src/tqex_rocm_int_distinct.hip`). Requires `--read-only` + GPU device 0. |
| `runtime/legacy_scans/fixed_scan_reduce.cpp` (`TryFixedIntegerSum`) | `fused` | `streaming_fixed_integer_sum` | Unfiltered `SELECT SUM(c0), [COUNT(c0)], [AVG(c0)] ...` over integer columns | `SMALLINT`, `INTEGER`, `BIGINT` -> exact `HUGEINT` / `BIGINT` sums (`native/src/tqex_rocm_fixed_scan_reduce.hip`). Requires `--read-only` + GPU device 0. |
| `runtime/legacy_scans/fixed_scan_reduce.cpp` (`TryFixedTemporalCount`) | `fused` | `streaming_temporal_count` | `SELECT DATE_TRUNC('minute', ts), COUNT(*) FROM t [WHERE ...] GROUP BY 1 ORDER BY 1 ASC` | `TIMESTAMP` (`BIGINT` microseconds) grouped minute histogram (`native/src/tqex_rocm_fixed_scan_reduce.hip`). Requires `--read-only` + GPU device 0. |
| `runtime/legacy_scans/compact_count_scan.cpp` (`CompactCountAdmitted` + `RunCompactCount`) | `fused` | `streaming_compact_count` | Grouped `COUNT(*)` / `COUNT(DISTINCT)` Top-N over compact `VARCHAR` + optional integer/minute keys (`<= 128M` rows) | Raw packed `VARCHAR` + fixed integer/timestamp keys (`native/src/tqex_rocm_compact_count.hip`). Requires `--read-only` + GPU device 0. |
| `runtime/legacy_scans/compact_case_scan.cpp` (`CompactCaseAdmitted` -> `RunCompactCount`) | `fused` | `streaming_compact_case` | `SELECT ..., CASE WHEN c0 = 0 AND c1 = 0 THEN s ELSE '' END, COUNT(*) FROM t WHERE ... GROUP BY ... ORDER BY COUNT(*) DESC LIMIT K [OFFSET O]` | 2–N fixed integer keys + conditional `VARCHAR` key + regular `VARCHAR` key (`native/include/tqex_compact_case_key.hpp`, `tqex_rocm_compact_count.hip`). Requires `--read-only` + GPU device 0. |
| `runtime/legacy_scans/pair_stats_scan.cpp` (`TryPairStatsScan`) | `fused` | `streaming_pair_stats` | `SELECT k0, k1, COUNT(*), SUM(v0), AVG(v1) FROM t WHERE s <> '' GROUP BY k0, k1 ORDER BY COUNT(*) DESC LIMIT K` | 2 fixed keys + 3 aggregates with pushed non-empty string filter (`native/src/tqex_rocm_pair_stats.hip`). Requires `--read-only` + GPU device 0. |
| `runtime/legacy_scans/streamed_text_min_scan.cpp` (`TryStreamedTextMinScan`) | `fused` | `streaming_text_min` | `SELECT s_key, COUNT(*), MIN(s0), [MIN(s1)] FROM t WHERE s1 [NOT] LIKE ... AND s2 [NOT] LIKE ... GROUP BY s_key ORDER BY COUNT(*) DESC LIMIT K` | Streamed segmented `VARCHAR` dual-contains filter + grouped `MIN` + `COUNT(*)` (`native/src/tqex_rocm_string_kernels.hip`). Requires `--read-only` + GPU device 0. |
| `runtime/legacy_scans/sparse_fixed_count_scan.cpp` (`TrySparseFixedKeyCount`) | `fused` | `streaming_sparse_fixed_count` | Selective filtered `SELECT k, COUNT(*) FROM t WHERE <selective preds> GROUP BY k ORDER BY COUNT(*) DESC LIMIT K` | `TINYINT`, `SMALLINT`, `INTEGER`, `BIGINT`, `DATE`; sparse GPU count Top-N (`native/src/tqex_rocm_count_topn.hip`). Requires `--read-only` + GPU device 0. |
| `runtime/legacy_scans/sparse_filtered_scan.cpp` (`TrySparseParallelScan`) | `fused` | `streaming_sparse_filtered_scan` | Selective `SELECT <1..4 fixed cols> FROM t WHERE col = const` (when not handled by resident `TryGpuPointSelect`) | `INTEGER`, `BIGINT` with single pushed equality filter and exact storage range bounds (`--read-only` table). |

---

## 6. Composable TCR Pipeline (`tcr_pipeline`) & DuckDB Fallback (`duckdb_fallback`)

When a supported native query runs on CPU (`--mode tqex-hybrid --device cpu`), on a writable / `:memory:` table, or through a multi-stage relational topology (joins, decimals, complex expressions, CTE/subquery-lowered stage graphs such as all 22 TPC-H queries), `PhysicalTqexExecution` initializes telemetry via `RecordNativeQueryExecution(plan.kind)` (`NativePlanKindDefaultOperatorFamily` in `duckdb_extension/src/tqex_optimizer_hook.cpp`):

| `NativePlanKind` (`native_plan_kind.hpp`) | `kernel_tier` | Exact `operator_family` | SQL Topology & Capabilities |
|---|---|---|---|
| `STAGE_GRAPH` | `tcr_pipeline` | `tcr_stage_graph` | General multi-stage relational DAG: filtered scans, chained persistent hash joins (INNER / LEFT / SEMI / ANTI / MARK / EXISTS), resident boolean/arithmetic/decimal/string evaluation, composite mixed-type grouping (1–8 keys, exact TCR base-257 VARCHAR dictionary), exact signed 128-bit `DECIMAL` aggregation, multi-key ordering, Top-N/limit/offset, late materialization. Covers full TPC-H multi-join & subquery shapes (Q2–Q5, Q7–Q13, Q15–Q18, Q20–Q22). |
| `LINEAR_AGGREGATE_SCAN` | `tcr_pipeline` | `tcr_linear_aggregate_scan` | Filtered scan + affine/linear numeric projection + ungrouped `SUM` / `COUNT` / `AVG` (including exact `DECIMAL` expressions and optional CPU filtered-linear expression fusion via `--fusion auto\|required`; unfiltered read-only integer affine sums use Tier 1 `ungrouped_fixed_aggregate` first). |
| `JOIN_UNGROUPED_AGGREGATE` | `tcr_pipeline` | `tcr_join_ungrouped_aggregate` | Generic 2-table inner equality hash join + post-join predicates + ungrouped numeric/decimal aggregation. |
| `PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE` | `tcr_pipeline` | `tcr_persistent_join_decimal_agg` | AST-driven persistent hash-join build + streaming probe + parameterized string/range/boolean predicate expression program + exact `DECIMAL` affine sums and post-aggregate ratios (zero hardcoded table/column/literal names; covers generalized join-ratio and multi-branch OR-filtered join aggregates). |
| `UNGROUPED_AGGREGATE_SCAN` | `tcr_pipeline` | `tcr_ungrouped_aggregate_scan` | General filtered scan + expressions + ungrouped `COUNT`, `COUNT(DISTINCT)`, `SUM`, `AVG`, `MIN`, `MAX` over fixed, decimal, temporal, and `VARCHAR` columns (also supports prepared ungrouped replay when read-only resident cache is warm). |
| `GROUPED_AGGREGATE_SCAN` | `tcr_pipeline` | `tcr_grouped_aggregate_scan` | General single-key and 1–8 component composite `GROUP BY` (integers, dates, timestamps, `VARCHAR` with exact NULL vs `''` semantics, expressions such as `DATE_TRUNC('minute', ...)` and conditional `CASE WHEN`), grouped `COUNT`/`SUM`/`AVG`/`MIN`/`MAX`/`COUNT(DISTINCT)`, `HAVING`, `ORDER BY`, `LIMIT`/`OFFSET`, and bounded full-group output. |
| `FILTERED_SCAN` | `tcr_pipeline` | `tcr_filtered_scan` | General `SELECT <cols/exprs> FROM t WHERE <predicates> [LIMIT K]` over resident `NativeBatch` morsels. |
| `ORDERED_FILTERED_SCAN` | `tcr_pipeline` | `tcr_ordered_filtered_scan` | General `SELECT <cols> FROM t [WHERE ...] ORDER BY <keys> LIMIT K [OFFSET O]` with bounded Top-N prefix acceleration and late payload materialization. |
| `CONSTANT_ROW` | `tcr_pipeline` | `tcr_constant_row` | Constant scalar queries without a base-table scan (e.g., `SELECT 40 + 2 AS answer`). |
| `EMPTY_RESULT` | `tcr_pipeline` | `tcr_empty_result` | Logically proven empty result plans (e.g., `LIMIT 0` or contradictory constant filter). |
| *(default / expression get)* | `tcr_pipeline` | `tcr_expression_get` | Constant `VALUES` / `EXPRESSION_GET` plans lowered without a table scan. |
| *(DuckDB fallback / `--mode duckdb`)* | `duckdb_fallback` | `duckdb` (or `subtree_cpu_fallback`) | Any SQL executed by DuckDB 1.3.0 CPU (explicit `--mode duckdb`, `--mode auto` on unsupported shapes or direct `read_parquet(...)` without eligible GPU leaf subtrees, or a `PhysicalTqexSubtree` fail-safe CPU fallback). |
| *(unexecuted / `PREPARE` only)* | `none` | `""` | Connection initialized or `PREPARE` completed before any `EXECUTE`. |

---

## 7. Out-of-Box Engine Capacity Defaults (`"tuned": "no"`)

All native admission/reservation ceilings default to safe full-scale values so 100M-row workloads run out-of-the-box without setting custom `TQEX_*` environment variables. All limits are virtual ceilings (never eagerly allocated) and remain overridable via environment variables:

| Environment Variable | Production Default | Hard Ceiling | Source File |
|---|---:|---:|---|
| `TQEX_GPU_STORE_BUDGET_BYTES` | Auto (`total_vram - 7 GiB` on `>= 16 GiB` GPUs, else `2/3` VRAM) | Device VRAM (min `256 MiB`) | `native/src/tqex_gpu_column_store_internal.hpp` |
| `TQEX_NATIVE_GROUPED_MAX_GROUPS` | `268,435,456` | `268,435,456` | `duckdb_extension/src/tqex/native_plan.cpp` |
| `TQEX_VARCHAR_DICTIONARY_MAX_ROWS` | `268,435,456` | `268,435,456` | `duckdb_extension/src/tqex/physical_tqex_execution.cpp` |
| `TQEX_VARCHAR_DICTIONARY_MAX_STRING_BYTES` | `40 GiB` | `64 GiB` | `duckdb_extension/src/tqex/physical_tqex_execution.cpp` |
| `TQEX_VARCHAR_DICTIONARY_RESERVATION_BYTES` | `40 GiB` | `64 GiB` | `duckdb_extension/src/tqex/physical_tqex_execution.cpp` |
| `TQEX_VARCHAR_DICTIONARY_RESIDENT_CAP_BYTES` | `48 GiB` | `64 GiB` | `duckdb_extension/src/tqex/physical_tqex_execution.cpp` |
| `TQEX_NATIVE_RESIDENT_CACHE_BYTES` | `64 GiB` | `64 GiB` | `duckdb_extension/src/tqex/physical_tqex_execution.cpp` |
| `TQEX_STRING_CASE_DICTIONARY_RESULT_BYTES` | `1 GiB` | `16 GiB` | `duckdb_extension/src/tqex/physical_tqex_execution.cpp` |
| `TQEX_RESIDENT_TOTAL_LIVE_BYTES` | `128 GiB` | `128 GiB` | `duckdb_extension/src/include/tqex/resident_varchar_dictionary_cache.hpp` |
| `TQEX_RESIDENT_CACHE_CAP_BYTES` | `64 GiB` | `64 GiB` | `duckdb_extension/src/include/tqex/resident_varchar_dictionary_cache.hpp` |
| `TQEX_RESIDENT_EXECUTION_HEADROOM_BYTES` | `8 GiB` | `16 GiB` | `duckdb_extension/src/include/tqex/resident_varchar_dictionary_cache.hpp` |

---

## 8. Declarative `KernelRegistry` & Native Zero-Copy TCR Primitives C ABI (`tqex_tcr_primitives_c_api.h`)

The DuckDB extension exposes a declarative 1:M `KernelRegistry` and `KernelSelector` bounded to 10 logical operator classes (`SCAN_FILTER`, `EXPR_EVAL`, `STRING_OP`, `GROUPED_AGG`, `UNGROUPED_AGG`, `HASH_JOIN`, `SORT_TOPN`, `WINDOW`, `SET_OP`, `LIMIT_OFFSET`), preserving all backwards-compatible `operator_family` telemetry strings while emitting additive column 73 (`physical_variant`) in `tqex_hook_status()` and honoring fail-closed `TQEX_FORCE_PHYSICAL_VARIANT` overrides for differential oracle testing.

Zero-LibTorch native GPU primitives live in `libtqex_rocm_fast.so` (backed by portable CUB/rocPRIM collectives through device-TU-only `native/runtime/tcr_prim_compat.hpp` and `ScratchArenaPool`):

| Exported C ABI Function (`native/include/tqex_tcr_primitives_c_api.h`) | Category | Key Semantics |
|---|---|---|
| `tqex_tcr_primitives_abi_version_v1` | ABI Probe | Returns `TQEX_TCR_PRIMITIVES_ABI_VERSION` (`1`) |
| `tqex_tcr_gather_v1` | Core 1 — Gather | Fixed widths (`I8..F64`, `BOOL`), `gather_or_null` negative sentinel + LSB-first validity bitmask, and `VARCHAR` length/offset/byte gather |
| `tqex_tcr_select_nonzero_v1` | Core 2 — Select | Compacts `uint8_t` flags or LSB-first `uint64_t` bitmasks into `uint32_t` row IDs |
| `tqex_tcr_prefix_sum_v1` | Core 3 — Prefix Sum | Inclusive/exclusive and segmented prefix sums over `I32`/`U32`/`I64`/`U64`/`F64` |
| `tqex_tcr_radix_sort_v1` | Core 4 — Radix Sort | Order-preserving signed/float bit transforms (`NaN > +Inf`, `-0.0 == +0.0`, `ASC`/`DESC`, `NULLS FIRST`/`LAST`) |
| `tqex_tcr_merge_sort_v1` | Core 5 — Merge Sort | Strict DuckDB 1.3.0 total-order comparator (`NaN > +Inf`, `-0.0 == +0.0`, `NULLS FIRST`/`LAST`, stable tie-breaking) |
| `tqex_tcr_rle_unique_v1` | Adv 6 — RLE / Unique | Canonical `NaN == NaN`, `-0.0 == +0.0`, `NULL == NULL` run-length encoding and unique key compaction |
| `tqex_tcr_binary_search_v1` | Adv 7a — Binary Search | `LOWER_BOUND`, `UPPER_BOUND`, `BUCKETIZE_RIGHT` in DuckDB total order |
| `tqex_tcr_repeat_interleave_v1` | Adv 7b — Repeat Interleave | Inclusive prefix-sum + parallel `upper_bound` fixed-column & bitmask expansion |
| `tqex_tcr_reduce_by_key_v1` | Adv 8 — Reduce-By-Key | Validity-aware `COUNT`, `SUM`, carry-safe 128-bit `SUM_I128`, and DuckDB total-order `MIN`/`MAX` (`NaN > +Inf`) |
| `tqex_tcr_histogram_scatter_v1` | Adv 9 — Histogram / Scatter | Bounds-checked `bincount` and wave32/wave64-safe atomic `scatter_add` (`I64`/`U64`/`F64`) |
| `tqex_tcr_elementwise_where_v1` | Adv 10 — Elementwise / Bitmask | `WHERE`, `ARANGE`, `CAT`, `FILL`, and tail-masked `VALIDITY_AND`/`VALIDITY_OR`/`VALIDITY_NOT` |
| `tqex_tcr_device_alloc_v1` / `tqex_tcr_device_free_v1` / `tqex_tcr_device_vram_stats_v1` | Device Memory & Tracking | Portable HIP/CUDA device buffer allocation, deallocation, `TQEX_GPU_VRAM_LIMIT_MB` enforcement, and live/peak VRAM byte accounting (`libtqex_rocm_fast.so` only) |
| `tqex_tcr_memcpy_h2d_v1` / `tqex_tcr_memcpy_d2h_v1` | Device Transfer | Synchronous host-to-device & device-to-host copies (`libtqex_rocm_fast.so` only) |
| `tqex_tcr_device_memset_v1` / `tqex_tcr_device_sync_v1` | Device Control | Synchronous device byte fill & device synchronization (`libtqex_rocm_fast.so` only) |

---

## 9. General 5-Layer GPU String Engine (`tqex_string_engine_c_api.h`) & 4-Variant GPU Expr Engine (`tqex_expr_engine_c_api.h`)

All 5 String Engine layers (`S1..S5`) and all 4 Expr Engine variants (`E1..E4`) live exclusively inside zero-LibTorch `libtqex_rocm_fast.so`, enforce DuckDB 1.3.0 semantics (`native/runtime/duckdb_semantics.hpp`), and strictly fail closed on non-binary string collations (`TQEX_STRING_ERR_NON_BINARY_COLLATION` / `TQEX_EXPR_ERR_NON_BINARY_COLLATION`):

| Exported C ABI Function | Header | Layer / Variant & Semantics |
|---|---|---|
| `tqex_string_engine_abi_version_v1` | `native/include/tqex_string_engine_c_api.h` | ABI Probe — returns `TQEX_STRING_ENGINE_ABI_VERSION` (`1`) |
| `tqex_string_eval_compressed_v1` | `native/include/tqex_string_engine_c_api.h` | `S1` Compressed — O(\|dict\|) `LocalDict`, 2 KB `__shared__` `FSST` (`STRLEN`, UTF-8 `LENGTH`, `sym_has_nl[4]` host extract, register-only streaming matcher) |
| `tqex_string_tcr_flat_eval_v1` | `native/include/tqex_string_engine_c_api.h` | `S2` TCR Flat — coalesced byte-parallel Head+Tail prefilter, `bucketize` cross-row boundary filter, multi-`%` Step-Like, DuckDB 1.3.0 UTF-8 `SUBSTRING` |
| `tqex_string_radix257_keys_v1` | `native/include/tqex_string_engine_c_api.h` | `S3` Radix-257 — Base-257 7-byte order-preserving key (`0 = EOS`, embedded `\x00` safe) + 8-byte big-endian `Prefix64` sentinel |
| `tqex_string_radix257_compare_v1` | `native/include/tqex_string_engine_c_api.h` | `S3` Radix-257 — exact byte-for-byte tie-breaker for strings `> 7` bytes |
| `tqex_string_lex_dict_eval_v1` | `native/include/tqex_string_engine_c_api.h` | `S4` Exact-Lex Dict — order-preserving `int32` codes (`0=NULL`, `1=""`) + O(log U) range comparisons + bounded Predicate/Transform LUTs |
| `tqex_string_bloom_topk_v1` | `native/include/tqex_string_engine_c_api.h` | `S5` Bloom Top-K — 2-level L2 Blocked Bloom heavy-hitter filter + exact hash verification + late `LIMIT + OFFSET` RowID materialization |
| `tqex_expr_engine_abi_version_v1` | `native/include/tqex_expr_engine_c_api.h` | ABI Probe — returns `TQEX_EXPR_ENGINE_ABI_VERSION` (`1`) |
| `tqex_expr_eval_lift_v1` | `native/include/tqex_expr_engine_c_api.h` | `E1` Lift — algebraic linearity `SUM(a*x+b*y+c)`, strictly `!seg_has_null`-gated RLE per-run lift, dictionary-domain lift |
| `tqex_expr_eval_aot_v1` | `native/include/tqex_expr_engine_c_api.h` | `E2` TileLang AOT — fused conditional-affine `CASE WHEN`, temporal `EXTRACT`/`DATE_TRUNC`, checked `DECIMAL` revenue |
| `tqex_expr_eval_vm_v1` | `native/include/tqex_expr_engine_c_api.h` | `E3` Bytecode VM — `< 2 KB` `__shared__` program, 64-bit `reg[16]` + 3-valued `valid_mask` + VARCHAR slices + atomic overflow -> `OutOfRangeException` |
| `tqex_expr_eval_microtile_v1` | `native/include/tqex_expr_engine_c_api.h` | `E4` 64K Micro-Tile — `< 4 MiB` L2 VRAM evaluator for `INT128`/`DECIMAL(38,s)`, wide 64-reg DAGs, and streaming multi-stage `VARCHAR` |

---

## 10. Multi-Variant GPU GroupBy (`A0..A8`), Complex Join (`J1..J6`), Multi-Key GPU Sort & Native TCR Composable RA (`TcrWindow` / `TcrSetOps`)

All 4 operator-engine C ABIs below are pure C (`<stdint.h>`, `<stddef.h>`), compile exclusively into zero-LibTorch `libtqex_rocm_fast.so`, honor DuckDB 1.3.0 semantics (`native/runtime/duckdb_semantics.hpp`), enforce mandatory non-binary collation guards (`COLLATE NOCASE` -> fail-closed), and register under the 10 bounded `LogicalOpClass`es in `KernelRegistry` (`SCAN_FILTER`, `EXPR_EVAL`, `STRING_OP`, `GROUPED_AGG`, `UNGROUPED_AGG`, `HASH_JOIN`, `SORT_TOPN`, `WINDOW`, `SET_OP`, `LIMIT_OFFSET`).

### 10.1 Exported Public C ABI Surface (All 4 Headers)

| Exported C ABI Function | Header | Subsystem & Semantics |
|---|---|---|
| `tqex_grouped_agg_v2_abi_version_v1` | `native/include/tqex_grouped_agg_v2_c_api.h` | ABI Probe — returns `TQEX_GROUPED_AGG_V2_ABI_VERSION` (`1`) |
| `tqex_grouped_agg_v2_eval_v1` | `native/include/tqex_grouped_agg_v2_c_api.h` | Evaluates 9-variant GPU GroupBy / ungrouped aggregation (`A0..A8`), 1..16 mixed keys (fixed + `VARCHAR` + `ExprProgram`), 1..16 aggregates (`COUNT(*)`, `COUNT`, carry-safe 128-bit `SUM_I128`, `SUM_F64`, `AVG`, `MIN`/`MAX`, 3-tier `COUNT(DISTINCT)` excluding `NULL`s, Welford `VAR_SAMP`/`VAR_POP`/`STDDEV_SAMP`/`STDDEV_POP`, `FILTER` bitmasks, `NaN == NaN` grouping) |
| `tqex_hash_join_v2_abi_version_v1` | `native/include/tqex_hash_join_v2_c_api.h` | ABI Probe — returns `TQEX_HASH_JOIN_V2_ABI_VERSION` (`1`) |
| `tqex_hash_join_v2_core_eval_v1` | `native/include/tqex_hash_join_v2_c_api.h` | Core Join Engine (`J1` SMEM broadcast, `J2` lock-free chained probe, `J3` streaming radix-partitioned join) across 1..16 mixed keys (including heterogeneous string encodings `FSST`/`LocalDict`/`Flat`/`GlobalDict` + `ExprProgram` keys) and all 8 join kinds (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE` raising `TQEX_JOIN_SINGLE_MULTI_MATCH` -> DuckDB `InvalidInputException`) |
| `tqex_hash_join_v2_chained_probe_v1` | `native/include/tqex_hash_join_v2_c_api.h` | Multi-way chained star/snowflake probe (up to 8 build tables) with optional zero-materialization `Probe -> Expr -> Agg` sink (`enable_zero_mat_agg_sink`) |
| `tqex_hash_join_v2_spec_eval_v1` | `native/include/tqex_hash_join_v2_c_api.h` | Specialized Join Engine (`J4` `SEMI`/`ANTI`/`MARK` walking full duplicate build chains with inline residual `ExprProgram` + Bloom/ZoneMap pushdown, `J5` Sort-Range binary search & bounded GPU `NESTED_LOOP_JOIN`, `J6` skew-resilient warp-cooperative chain probe for chains `> 64` + 2-pass chunked scatter) |
| `tqex_hash_join_v2_build_bloom_v1` | `native/include/tqex_hash_join_v2_c_api.h` | Builds a device-resident 512-bit cache-line L2 Blocked Bloom filter + optional `I64` ZoneMap handle (`TqexJoinBloomFilterHandle`) for probe-side `RowGroupPruner`/`ScanFilter` pushdown |
| `tqex_hash_join_v2_destroy_bloom_v1` | `native/include/tqex_hash_join_v2_c_api.h` | Releases device memory owned by a `TqexJoinBloomFilterHandle` |
| `tqex_sort_v2_abi_version_v1` | `native/include/tqex_sort_v2_c_api.h` | ABI Probe — returns `TQEX_SORT_V2_ABI_VERSION` (`1`) |
| `tqex_sort_v2_multi_key_v1` | `native/include/tqex_sort_v2_c_api.h` | General unbounded multi-key mixed-type GPU `Sort` & bounded `TopN` (`LIMIT`/`OFFSET`) across 1..16 keys (`INT`, `DECIMAL(38,s)`, `FLOAT`/`DOUBLE` `NaN > +Inf` & `-0.0 == +0.0`, `DATE`/`TIMESTAMP`, `VARCHAR` Exact-Lex or Base-257 + tie-breaker, per-key `ASC`/`DESC`, `NULLS FIRST`/`NULLS LAST`, stable row-ID tie-breaking) |
| `tqex_tcr_ra_abi_version_v1` | `native/include/tqex_tcr_ra_c_api.h` | ABI Probe — returns `TQEX_TCR_RA_ABI_VERSION` (`1`) |
| `tqex_tcr_window_eval_v1` | `native/include/tqex_tcr_ra_c_api.h` | Native zero-LibTorch `TcrWindow` (`ROW_NUMBER`, `RANK`, `DENSE_RANK`, `LAG`/`LEAD`, partitioned `SUM`/`AVG`/`MIN`/`MAX`/`COUNT`/`COUNT(*)`) re-scattered into input row order via inverse permutation |
| `tqex_tcr_setop_eval_v1` | `native/include/tqex_tcr_ra_c_api.h` | Native zero-LibTorch `TcrSetOps` (`UNION`, `UNION ALL`, `INTERSECT`, `INTERSECT ALL`, `EXCEPT`, `EXCEPT ALL`) with exact bag multiplicity via `tcr_rle_unique` (`NULL == NULL`, `NaN == NaN`) |
| `tqex_tcr_ra_filter_project_v1` | `native/include/tqex_tcr_ra_c_api.h` | Composable zero-LibTorch TCR filter/projection stage returning compacted surviving input row IDs |

### 10.2 Multi-Variant `GroupBy` (`A0..A8`), `Complex Join` (`J1..J6`), `TcrWindow` & `TcrSetOps` Semantics

| Engine | Variant / Operator | Strategy, Bounds & Fail-Closed Guarantees |
|---|---|---|
| **GroupBy (`A0..A8`)** | `A0` (`TQEX_GAGG_VARIANT_A0_TREE_RLE`) | Ungrouped (`num_keys == 0`) tree reduction and `!seg_has_null`-gated RLE run-weighted reduction |
| **GroupBy (`A0..A8`)** | `A1` (`TQEX_GAGG_VARIANT_A1_SMEM_DIRECT`) | Direct-indexed shared-memory histogram + warp-replicated accumulators for `NDV <= 32` |
| **GroupBy (`A0..A8`)** | `A2` (`TQEX_GAGG_VARIANT_A2_SMEM_SPILL`) | 2-level SMEM heavy-hitter table + warp-adjacent coalescing + adaptive mid-scan spill to `A4`/`A5` (zero rescan) |
| **GroupBy (`A0..A8`)** | `A3` (`TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG`) | Strictly `!seg_has_null`-gated RLE run pre-aggregation and `LocalDict` entry pre-aggregation |
| **GroupBy (`A0..A8`)** | `A4` (`TQEX_GAGG_VARIANT_A4_GLOBAL_HASH`) | Lock-free 64-bit open-addressing multi-key hash table + carry-safe 128-bit accumulators + `owner_row_id` exact byte verification + `Prefix64` string `MIN`/`MAX` |
| **GroupBy (`A0..A8`)** | `A5` (`TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED`) | Tight-VRAM streaming RowGroup/tile radix-partitioned GroupBy reducing one `<= 2–4 MiB` L2 partition at a time inside `ScratchArenaPool` (0 OOM under 256 MiB budget) |
| **GroupBy (`A0..A8`)** | `A6` (`TQEX_GAGG_VARIANT_A6_SORT_RADIX257`) | Sort + Base-257 7-byte exact string radix + `tcr_reduce_by_key` |
| **GroupBy (`A0..A8`)** | `A7` (`TQEX_GAGG_VARIANT_A7_BLOOM_TOPK`) | 2-level L2 Blocked Bloom Top-K heavy-hitter pruning + exact verification |
| **GroupBy (`A0..A8`)** | `A8` (`TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT`) | 2-path exact unordered `GROUP BY ... LIMIT K [OFFSET M]` (early-stop Path 1 + exact RowGroup-pruned global Path 2) |
| **Complex Join (`J1..J6`)** | `J1` (`TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST`) | SMEM/L1 small-build broadcast (`<= 4,096` rows), 16-byte slots `(hash64, build_row_id, next_dup)`, 3-stage exact check (`hash64 -> fixed -> len+Prefix64 -> exact bytes`) |
| **Complex Join (`J1..J6`)** | `J2` (`TQEX_JOIN_VARIANT_J2_CHAINED_PROBE`) | Lock-free chained probe up to 8-way star/snowflake with optional zero-materialization `Probe -> Expr -> Agg` sink |
| **Complex Join (`J1..J6`)** | `J3` (`TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED`) | Streaming radix-partitioned hash join for large builds under tight VRAM budgets |
| **Complex Join (`J1..J6`)** | `J4` (`TQEX_JOIN_VARIANT_J4_SEMI_BLOOM`) | `SEMI`/`ANTI`/`MARK` walking **full duplicate build chains** with inline `Expr VM` non-equi residual + Build Blocked Bloom & ZoneMap pushdown |
| **Complex Join (`J1..J6`)** | `J5` (`TQEX_JOIN_VARIANT_J5_RANGE_NLJ`) | Non-equi/range Sort-Range binary search + bounded GPU `NESTED_LOOP_JOIN` (0-equi-key scalar subqueries) |
| **Complex Join (`J1..J6`)** | `J6` (`TQEX_JOIN_VARIANT_J6_SKEW_COOP`) | Skew-resilient warp-cooperative chain probe (`chain_len > 64`) + 2-pass chunked scatter (0 OOM) + RowID late materialization; `SINGLE` join raises `TQEX_JOIN_SINGLE_MULTI_MATCH` (`InvalidInputException`) on `> 1` match and emits `NULL` on `0` matches |
| **GPU Sort (`Sort v2`)** | `tqex_sort_v2_multi_key_v1` | General unbounded multi-key mixed-type GPU `Sort` + bounded `TopN` (`INT`/`DECIMAL(38,s)`/`FLOAT`/`DATE`/`VARCHAR`, `NaN > +Inf`, `-0.0 == +0.0`, `ASC`/`DESC`, `NULLS FIRST`/`LAST`, fail-closed on non-binary collation) |
| **Native `TcrWindow`** | 3 Explicit Framing Modes & Fail-Closed Clauses | **(1)** `TQEX_WIN_FRAME_FULL_PARTITION` (no `ORDER BY` or `UNBOUNDED PRECEDING..FOLLOWING`), **(2)** `TQEX_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT` (row-by-row segmented `tcr_prefix_sum`), **(3)** `TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT` (peer-group broadcast via `tcr_rle_unique` on `(partition_keys, order_keys)` so tied peers receive identical totals); `NaN == NaN` & `NULL == NULL` partitioning; **strict fail-closed (`TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME`)** on `GROUPS`, bounded `n PRECEDING/FOLLOWING`, `EXCLUDE`, `IGNORE NULLS`, `FILTER`, and non-binary collations |
| **Native `TcrSetOps`** | `UNION [ALL]`, `INTERSECT [ALL]`, `EXCEPT [ALL]` | Exact set & bag multiplicity via `tcr_rle_unique` (`min(c_L, c_R)` for `INTERSECT ALL`, `max(0, c_L - c_R)` for `EXCEPT ALL`, `NULL == NULL`, `NaN == NaN`, fail-closed on non-binary collations/unsupported types) |
