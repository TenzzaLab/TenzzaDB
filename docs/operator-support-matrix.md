# Operator Support Matrix

This matrix is the 1-to-1 reference for every execution tier, resident GPU column-store operator, TileLang / streaming fused fast path, composable TCR pipeline plan kind, and DuckDB fallback path in **TenzzaDB *(formerly TQEX)***. Every `kernel_tier`, `operator_family`, C ABI symbol, and dispatcher name below matches the production C++ / CUDA / HIP implementation verbatim. *(Internal C ABI, DuckDB extension, and telemetry symbols retain the `tqex` prefix.)*

For architectural context, see [Architecture](architecture.md). To inspect these fields live on any SQL query, use `tenzza sql --show-status` (or `tqex sql --show-status`) or `SELECT * FROM tqex_hook_status()` as documented in [SQL Interface](sql-interface.md).

---

## 1. Execution Tiers (`kernel_tier`) & Telemetry Semantics

Every executed query records two columns in the 72-column `tqex_hook_status()` snapshot (indices 70–71):

| `kernel_tier` | `selected_engine` | `operator_family` | Meaning |
|---|---|---|---|
| `fused` | `tqex` | Specific fused operator family (see §3–§5) | Executed either inside a single childless `PhysicalTqexExecution` (whole-query AOT TileLang / resident GPU column-store kernel, streaming GPU fused fast path, or exact storage metadata fast path; `native_physical_children = 0`, `cpu_fallback_executions = 0`) or via childless `PhysicalTqexSubtree` leaf pushdown under `--mode auto` (`subtree_grouped_fixed_multi_agg`, `FAST_ONLY`, zero LibTorch). |
| `tcr_pipeline` | `tqex` | Default `NativePlanKind` family (see §6) | Executed inside a single childless `PhysicalTqexExecution` through composable TCR / persistent ATen operators and stage graphs (`native_physical_children = 0`, `cpu_fallback_executions = 0`). |
| `duckdb_fallback` | `duckdb` | `duckdb` or `subtree_cpu_fallback` | Executed by DuckDB 1.3.0 CPU (either `--mode duckdb` was requested, `--mode auto` declined native lowering without `--require-native`, or a `PhysicalTqexSubtree` leaf triggered its fail-safe in-process CPU fallback `subtree_cpu_fallback`). |
| `none` | `none`, `tqex`, or `duckdb` | `""` (empty string) | No query has executed yet, or only a `PREPARE` statement ran without `EXECUTE`. |

**Observability invariants** (enforced in `duckdb_extension/src/tqex_optimizer_hook.cpp` and `test/test_sql_cli.py`):

1. **Zero self-wipe**: `SELECT * FROM tqex_hook_status()` and `SELECT * FROM tqex_storage_stats()` never reset `kernel_tier` or `operator_family`; calling `conn.status()` twice consecutively returns identical snapshots, and querying `tqex_storage_stats()` works safely under `--mode tqex-gpu` and `--require-native`.
2. **Zero prepared-statement leak**: Interleaving `EXECUTE` across a TenzzaDB-native prepared statement and a DuckDB-fallback prepared statement refreshes `selected_engine`, `kernel_tier`, and `operator_family` accurately on every execution without leaking prior state.
3. **Whole-query ownership & `--mode auto` leaf subtree pushdown**: Whole-query native plans execute completely inside one childless `PhysicalTqexExecution` (`native_physical_children == 0`) — TenzzaDB never splices DuckDB physical children underneath `PhysicalTqexExecution`, and `--mode tqex-gpu`, `--mode tqex-hybrid`, and `--require-native` strictly require whole-query ownership. Under `--mode auto` (when `!require_native` and whole-query lowering declines a complex query such as CTE, Window, `UNION ALL`, `INTERSECT`, `JOIN`, or `HAVING`), TenzzaDB may replace eligible `>= 100K`-row read-only leaf aggregations/Top-N inside the DuckDB plan with childless `LogicalTqexSubtree` / `PhysicalTqexSubtree` sources (`subtree_grouped_fixed_multi_agg`), backed by a fail-safe CPU fallback (`subtree_cpu_fallback`).

---

## 2. Encodings, Adaptive GPU Column Store & `--read-only` Residency

### 2.1 Column Layouts (`tqex_gpu_store::ColLayout`)

Defined in `native/include/tqex_gpu_column_store_c_api.h` and populated on demand by `duckdb_extension/src/tqex/execution/gpu_column_store_loader.inc`:

| Layout Enum | Types Supported | Representation & Acceleration |
|---|---|---|
| `COL_FIXED` | `TINYINT` (1B), `SMALLINT` (2B), `INTEGER` / `DATE` (4B), `BIGINT` / `TIMESTAMP` / `TIMESTAMP_TZ` (8B) | Dense contiguous device array (`d_data`), optional 1-byte validity bitmap (`d_valid` allocated only when `has_null != 0`), plus host-side **64K-row block ZoneMap** (`h_blk_min`, `h_blk_max`) built on upload for O(1) block pruning in `res_point_select_i64`, `res_filtered_topn`, and `res_selective_grouped_topn`. |
| `COL_VARCHAR_FLAT` | `VARCHAR` | Contiguous UTF-8 byte buffer (`bytes`, `ends`), non-empty row index list (`ne_row_ids`), and per-row byte lengths (`row_len`). |
| `COL_VARCHAR_COMP` | `VARCHAR` (raw DuckDB Dictionary & FSST segments) | Zero-CPU-decode compressed upload (`VarcharCompUpload`): DuckDB segment dictionaries (`dict_bytes`, `dict_ends`, `dict_weights`) plus raw FSST symbol tables and compressed byte streams (`fsst_cbytes`, `fsst_sym_table`, `fsst_sym_len`) decoded directly in GPU kernels (`tcr_res_fsst_contains_mask`, `tcr_fused_fsst_*`). |
| `COL_VARCHAR_DICT` | `VARCHAR` (automatic streaming GPU global dictionary) | Lock-free, spin-free GPU global dictionary built incrementally via `dict_builder_*` directly from DuckDB persistent dictionary, FSST, or flat segments. Stores dense `uint32_t` per-row codes + unique byte arena + exact lengths, enabling O(1) integer-code grouping, distinct counting, and 256-entry Boyer-Moore-Horspool dictionary matching (`tcr_res_dict_count_u32`, `tcr_res_dict_contains_bits`, `tcr_res_dict_bitmask_count`). |
| `COL_VARCHAR_NATIVE_COMP` | `VARCHAR` (native persistent LocalDict / FSST / in-block Uncompressed segments) | Zero-CPU-unpack native compressed VARCHAR representation: raw bitpacked LocalDict codes + GPU-precomputed `local_entry_weights`, raw FSST symbol tables (`sym_table`, `sym_len`, `sym_utf8_len`, `sym_has_newline`) + bitpacked compressed lengths, backwards-offset in-block uncompressed segments, per-segment validity bitmasks, and optional lazy GPU 64-bit hash side-index (`lazy_hash_idx`) under unified LRU accounting. |
| `COL_FIXED_COMP` | `TINYINT`..`BIGINT`, `UTINYINT`..`UINTEGER`, `DATE`, `TIMESTAMP`, `TIMESTAMP_TZ` (native persistent Constant / RLE / BitPacking / Uncompressed segments) | Zero-CPU-decompression fixed-width storage: uploads persistent `Constant`, `RLE`, 4-mode `BitPacking` (`CONSTANT`, `CONSTANT_DELTA`, `FOR`, `DELTA_FOR`), and `Uncompressed` segments + per-segment validity bitmaps + DuckDB storage ZoneMaps directly into VRAM, supporting 2-tier GPU execution (Tier A direct compressed/RLE kernels + Tier B lazy GPU warp-unpack `lazy_flat` under unified LRU accounting). |
| `COL_ABSENT` | Any | Column not currently resident in the GPU column store. |

### 2.2 `--read-only` Persistent GPU Column-Store Residency Semantics

All resident GPU column-store fast paths (`gpu_column_store_loader.inc`, `tl_fused_scan.inc`, `gpu_grouped_distinct_pair_scan.inc`, `gpu_string_grouped_scan.inc`, `gpu_filtered_topn_grouped_scan.inc`, `numeric_count_scan.inc`, `fused_length_avg_scan.inc`, and `logical_tqex_subtree.cpp`) check `TqexIsReadOnlyCheckpointedTable(ctx, dt)` / `IsReadOnlyCheckpointedTable(ctx, dt)` (`dt.ParentCatalog().GetAttached().IsReadOnly()` and checkpointed persistent row groups):

- **With `--read-only` (`read_only=True`) on a checkpointed DuckDB database**:
  - The first query touching a column lazily uploads it into the LRU-managed VRAM column store (`tqex_gpu_column_store.hip`) keyed by `(table_hash, row_count, col_idx)`.
  - Subsequent queries on the same connection (or persistent server process) reuse resident `COL_FIXED`, `COL_VARCHAR_DICT`, `COL_VARCHAR_COMP`, and 64K-row ZoneMap metadata directly in VRAM with **zero disk/CPU scan and zero H2D transfer** (and zero query-result caching).
  - Storage-statistics fast paths (`storage_minmax`, `storage_pruned_empty`) and read-only resident caches (`column_page_cache`, `lex_dictionary_cache`, `stage_scan_cache`, `joined_result_cache`) also activate only on read-only checkpointed tables.
- **Without `--read-only` (default `read_only=False`, writable or `:memory:` database)**:
  - Persistent GPU column-store upload and read-only storage fast paths are bypassed so concurrent or subsequent DML writes can never observe stale resident data.
  - Queries still execute natively on GPU/CPU through the streaming `tcr_pipeline` operators (or fall back to DuckDB under `--mode auto`).
- **Diagnostic toggles**: Set `TQEX_GPU_COLUMN_STORE=0` to disable the resident GPU column store (and GPU subtree pushdown) for A/B profiling while retaining streaming fused and `tcr_pipeline` execution. For leaf GPU subtree pushdown under `--mode auto`, use `TQEX_GPU_SUBTREE_PUSHDOWN=0` to disable subtree pushdown, `TQEX_GPU_SUBTREE_MIN_ROWS` (default `100000`) to set the minimum base-table row threshold, or `TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK=1` to exercise the fail-safe CPU fallback path.

### 2.3 `--require-native` Failure Behavior & `support_code` Contract

When `--require-native` (`SET tqex_required=true`) is active, TenzzaDB enforces a **fail-closed** contract at prepare/execution time — it never silently falls back to DuckDB CPU (`cpu_fallback_executions` remains `0`, CLI exits with code `1`).

Defined in `duckdb_extension/src/include/tqex_support.hpp`:

| `support_code` | Trigger Condition | Behavior under `--mode auto` | Behavior under `--require-native` |
|---|---|---|---|
| `SUPPORTED` | Complete plan lowered to childless `PhysicalTqexExecution` | Executes on TenzzaDB (`fused` or `tcr_pipeline`) | Executes on TenzzaDB (`fused` or `tcr_pipeline`) |
| `MODE_DUCKDB` | `--mode duckdb` requested | Executes on DuckDB (`duckdb_fallback`) | N/A (`duckdb` mode explicitly selects DuckDB) |
| `NATIVE_PLAN_UNAVAILABLE` | Top-level plan topology is outside native lowering (e.g., window function, recursive CTE, unsupported `ORDER BY` without `LIMIT`, table function `range()`) | Falls back to DuckDB (`duckdb_fallback`, exit `0`) | Fails closed with `NATIVE_PLAN_UNAVAILABLE` (exit `1`) |
| `UNSUPPORTED_LOGICAL_OPERATOR` | Logical operator node has no native lowering | Falls back to DuckDB (`duckdb_fallback`) | Fails closed with `UNSUPPORTED_LOGICAL_OPERATOR` (exit `1`) |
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

Entrypoint: `extern "C" const tqex_gpu_store::GpuColumnStoreAPI *tqex_gpu_column_store_v1()` (`native/include/tqex_gpu_column_store_c_api.h`) — **41 C ABI symbols total** (1 entrypoint + 19 store/dictionary/sparse/diagnostics functions + 21 `res_*` resident GPU operators; 100% covered below).

### 3.1 Store Management, Compressed Uploads, Sparse RowGroups, Diagnostics & Streaming GPU Global Dictionary Builder (19 C ABI Functions)

| C ABI Member (`GpuColumnStoreAPI`) | Implementation File | Role & Supported Encodings |
|---|---|---|
| `has_col` | `native/src/tqex_gpu_column_store.hip` | Returns `ColLayout` (`COL_ABSENT`, `COL_FIXED`, `COL_VARCHAR_FLAT`, `COL_VARCHAR_COMP`, `COL_VARCHAR_DICT`, `COL_VARCHAR_NATIVE_COMP`, `COL_FIXED_COMP`) for a `ColKey{table_hash, row_count, col_idx}`. |
| `upload_fixed` | `native/src/tqex_gpu_column_store.hip` | Uploads 1B/2B/4B/8B fixed-width column (`COL_FIXED`) + optional validity mask and builds the 64K-row block ZoneMap (`h_blk_min`/`h_blk_max`). |
| `upload_varchar_flat` | `native/src/tqex_gpu_column_store.hip` | Uploads contiguous UTF-8 `VARCHAR` column (`COL_VARCHAR_FLAT`) with non-empty row indices and per-row lengths. |
| `upload_varchar_comp` | `native/src/tqex_gpu_column_store.hip` | Uploads raw DuckDB dictionary + FSST-compressed `VARCHAR` segments (`COL_VARCHAR_COMP`) without CPU FSST decoding. |
| `upload_fixed_comp` | `native/src/tqex_gpu_fixed_comp.hip` | Uploads native persistent compressed fixed-width segments (`COL_FIXED_COMP`: `Constant`, `RLE`, 4-mode `BitPacking`, `Uncompressed`) + per-segment validity bitmasks + storage ZoneMaps directly to VRAM via `PinnedRingPool`. |
| `upload_varchar_native_comp` | `native/src/tqex_gpu_varchar_native.hip` | Uploads native persistent compressed `VARCHAR` segments (`COL_VARCHAR_NATIVE_COMP`: raw bitpacked `LocalDict`, `FSST`, backwards in-block `Uncompressed`, fallback flat) + per-segment validity bitmasks via `PinnedRingPool`. |
| `has_sparse_rg` | `native/src/tqex_gpu_sparse_rg.hip` | Returns `ColLayout` (`COL_ABSENT`, `COL_FIXED_COMP`, `COL_VARCHAR_NATIVE_COMP`) for a cached per-RowGroup sparse VRAM slice keyed by `(table_hash, row_count, col_idx, rg_idx)`. |
| `upload_sparse_rg_fixed` | `native/src/tqex_gpu_fixed_comp.hip` | Uploads compressed fixed-width segments for a single surviving RowGroup into the unified LRU-managed sparse RowGroup cache. |
| `upload_sparse_rg_varchar` | `native/src/tqex_gpu_sparse_rg.hip` | Uploads native compressed `VARCHAR` segments for a single surviving RowGroup into the unified LRU-managed sparse RowGroup cache. |
| `get_storage_stats` | `native/src/tqex_gpu_column_store.hip` | Populates `TqexGpuStorageStats` (`eviction_count`, `resident_bytes`, `last_col_layout`, `compressed_segs_loaded`) live from the single-instance `GpuStoreManager` backing `tqex_storage_stats()`. |
| `clear_all` | `native/src/tqex_gpu_column_store.hip` | Releases all resident GPU columns and sparse RowGroup slices outside `Store().mu` and resets VRAM residency accounting. |
| `resident_bytes` | `native/src/tqex_gpu_column_store.hip` | Returns total live GPU bytes occupied by resident columns, sparse RowGroup slices, and lazy sub-artifacts (LRU eviction ceiling managed internally). |
| `dict_builder_create` | `native/src/tqex_gpu_column_store.hip` | Creates a streaming GPU global dictionary builder (`COL_VARCHAR_DICT`) for `total_rows`. |
| `dict_builder_push_dict_seg` | `native/src/tqex_gpu_column_store.hip` | Streams a DuckDB persistent dictionary-compressed row-group segment directly into the GPU global dictionary. |
| `dict_builder_push_fsst_seg` | `native/src/tqex_gpu_column_store.hip` | Streams raw FSST-compressed blocks + 256-entry symbol table directly to GPU for device-side decode and dictionary insertion. |
| `dict_builder_push_flat_rows` | `native/src/tqex_gpu_column_store.hip` | Streams uncompressed UTF-8 flat rows into the GPU global dictionary. |
| `dict_builder_mark_nulls` | `native/src/tqex_gpu_column_store.hip` | Records NULL row IDs and empty-string row counts in the dictionary builder so NULL and `''` stay strictly distinct. |
| `dict_builder_finish` | `native/src/tqex_gpu_column_store.hip` | Finalizes dense `uint32_t` global codes and commits the `COL_VARCHAR_DICT` column into the resident store. |
| `dict_builder_destroy` | `native/src/tqex_gpu_column_store.hip` | Destroys an active or aborted dictionary builder and releases temporary staging buffers. |

### 3.2 Resident GPU TCR Operators (All 21 `res_*` C ABI Operators)

Every operator below executes with **`kernel_tier = "fused"`**, zero LibTorch dependency (compiled into both `libtqex_rocm_fast.so` and `libtqex_libtorch.so`), full CUDA + AMD ROCm HIP wave32/wave64 portability, and requires a `--read-only` checkpointed DuckDB table for VRAM residency.

| # | C ABI Operator (`GpuColumnStoreAPI`) | Implementation File | Extension Dispatcher (`duckdb_extension/src/tqex/execution/`) | Exact `operator_family` | SQL Pattern | Types & Encodings |
|---:|---|---|---|---|---|---|
| 1 | `res_fixed_reduce` | `native/src/tqex_gpu_column_store.hip` | `tl_fused_scan.inc` (`TryTlFixedScanReduce`) | `ungrouped_fixed_aggregate` | `SELECT COUNT(*) [WHERE col <op> val]`, `SUM(c0)`, `AVG(c0)`, `SUM(c0), AVG(c0), AVG(c1)`, `MIN(c0), MAX(c0)` | `TINYINT`, `SMALLINT`, `INTEGER`, `BIGINT`, `DATE`, `TIMESTAMP`; `COL_FIXED`; exact 128-bit sums (`RES_OP_FILTER_COUNT`, `RES_OP_REDUCE_1COL`, `RES_OP_REDUCE_2COL`, `RES_OP_MINMAX`); uses TileLang `tcr_res_*` kernels |
| 2 | `res_distinct_i64` | `native/src/tqex_gpu_column_store.hip` | `tl_fused_scan.inc` (`TryTlDistinctI64Scan`) | `ungrouped_fixed_distinct` | `SELECT COUNT(DISTINCT col)` | `TINYINT`, `SMALLINT`, `INTEGER`, `BIGINT`, `DATE`, `TIMESTAMP`; `COL_FIXED` |
| 3 | `res_string_distinct` | `native/src/tqex_gpu_column_store.hip` | `tl_fused_scan.inc` (`TryTlStringDistinctScan`) | `ungrouped_string_distinct` | `SELECT COUNT(DISTINCT str_col)` | `VARCHAR`; automatic `COL_VARCHAR_DICT`, `COL_VARCHAR_COMP` (FSST+dict), `COL_VARCHAR_FLAT` |
| 4 | `res_string_contains_count` | `native/src/tqex_gpu_column_store.hip` | `tl_fused_scan.inc` (`TryTlStringContainsCountScan`) | `filtered_string_contains_count` | `SELECT COUNT(*) FROM t WHERE str_col [NOT] LIKE '%lit%'` | `VARCHAR`; `COL_VARCHAR_DICT` (TileLang `tcr_res_dict_contains_bits` + `tcr_res_dict_bitmask_count`), `COL_VARCHAR_COMP` (raw FSST `tcr_res_fsst_contains_mask`), `COL_VARCHAR_FLAT` |
| 5 | `res_fixed_count_topn` | `native/src/tqex_gpu_column_store.hip` | `numeric_count_scan.inc` (`TryNumericStream`) | `grouped_fixed_count_topn` | `SELECT k, COUNT(*) FROM t [WHERE k <> val] GROUP BY k ORDER BY COUNT(*) DESC LIMIT K` (or full dense domain) | `TINYINT`, `SMALLINT`, `INTEGER`, `BIGINT`; `COL_FIXED`; TileLang `tcr_res_dense_count_i8` + L2-resident upper-bound sketch |
| 6 | `res_fixed_len_avg_topn` | `native/src/tqex_gpu_column_store.hip` | `fused_length_avg_scan.inc` (`TryFusedLengths`) | `grouped_fixed_length_avg_topn` | `SELECT k, AVG(LENGTH(s)), COUNT(*) FROM t WHERE s <> '' GROUP BY k [HAVING COUNT(*) > N] ORDER BY AVG(...) DESC/ASC LIMIT K` | Key `TINYINT`/`SMALLINT`/`INTEGER`/`BIGINT` (`COL_FIXED`) + `VARCHAR` (`COL_VARCHAR_DICT` / `COL_VARCHAR_COMP` / `COL_VARCHAR_FLAT`); TileLang `tcr_res_dense_len_avg_i32` |
| 7 | `res_string_key_agg` | `native/src/tqex_gpu_column_store.hip` | `tl_fused_scan.inc` (`TryTlStringKeyAggScan`) | `grouped_string_key_agg` | `SELECT [URL_HOST_EXTRACT(s) \| s], AVG(LENGTH(s)), COUNT(*), [MIN(s)] FROM t [WHERE s <> ''] GROUP BY 1 [HAVING COUNT(*) > N] ORDER BY ... LIMIT K` | `VARCHAR`; `COL_VARCHAR_DICT`, `COL_VARCHAR_COMP`, `COL_VARCHAR_FLAT`; SWAR host extraction + byte/UTF-8 length |
| 8 | `res_string_count_topn` | `native/src/tqex_gpu_column_store.hip` | `tl_fused_scan.inc` (`TryTlStringCountTopNScan`) | `grouped_string_count_topn` | `SELECT s, COUNT(*) FROM t [WHERE s <> ''] GROUP BY s ORDER BY COUNT(*) DESC LIMIT K` | `VARCHAR`; automatic `COL_VARCHAR_DICT` (TileLang `tcr_res_dict_count_u32`), `COL_VARCHAR_COMP`, `COL_VARCHAR_FLAT` |
| 9 | `res_fixed_grouped_distinct_i64` | `native/src/tqex_gpu_grouped_distinct_pair.hip` | `gpu_grouped_distinct_pair_scan.inc` (`TryResIntDistinctScan` via `int_distinct_scan.inc`) | `grouped_fixed_distinct_topn` | `SELECT k, [COUNT(*)], COUNT(DISTINCT d), [SUM(v)], [AVG(v)] FROM t GROUP BY k ORDER BY COUNT(DISTINCT d) DESC \| COUNT(*) DESC LIMIT K` | `TINYINT`, `SMALLINT`, `INTEGER`, `BIGINT`; `COL_FIXED`; runtime `hipDeviceAttributeL2CacheSize`-budgeted inline distinct |
| 10 | `res_pair_heavy_agg` | `native/src/tqex_gpu_grouped_distinct_pair.hip` | `gpu_grouped_distinct_pair_scan.inc` (`TryResPairHeavyScan` via `tl_fused_scan.inc`) | `grouped_pair_heavy_agg` | `SELECT k0, k1, COUNT(*), [SUM(v0)], [AVG(v1)] FROM t [WHERE s <> ''] GROUP BY k0, k1 ORDER BY COUNT(*) DESC LIMIT K` | `TINYINT`..`BIGINT` keys/values (`COL_FIXED`) + optional non-empty `VARCHAR` filter (`COL_VARCHAR_DICT` / `COL_VARCHAR_COMP` / `COL_VARCHAR_FLAT`); cascaded 2-level L2-resident blocked 64-bit Bloom + spin-free exact aggregation |
| 11 | `res_composite_str_count_topn` | `native/src/tqex_gpu_string_grouped_agg.hip` | `gpu_string_grouped_scan.inc` (`TryGpuCompositeStrCount`) | `grouped_composite_string_count_topn` | `SELECT [i0[, i1]], s, COUNT(*) FROM t [WHERE s <> ''] GROUP BY ... [ORDER BY COUNT(*) DESC] LIMIT K` (including `EXTRACT(minute FROM ts)` / `DATE_TRUNC('minute', ts)` transforms & unordered `LIMIT`) | `VARCHAR` (`COL_VARCHAR_DICT`) + 0–2 fixed keys (`COL_FIXED`, `ResIntTransform`: identity / extract-minute / date-trunc-minute); L2 heavy-prefix sketch + witness-guided exact Top-N |
| 12 | `res_str_distinct_group_agg` | `native/src/tqex_gpu_string_grouped_agg.hip` | `gpu_string_grouped_scan.inc` (`TryGpuStrDistinctGroup`) | `grouped_string_distinct_agg` | `SELECT [i0,] s, COUNT(DISTINCT d) FROM t [WHERE s <> ''] GROUP BY ... ORDER BY COUNT(DISTINCT d) DESC LIMIT K` | `VARCHAR` (`COL_VARCHAR_DICT`) + optional fixed key + `BIGINT`/`INTEGER` distinct column (`COL_FIXED`) |
| 13 | `res_contains_grouped_agg` | `native/src/tqex_gpu_string_grouped_agg.hip` | `gpu_string_grouped_scan.inc` (`TryGpuContainsGrouped`) | `filtered_string_contains_grouped_agg` | `SELECT s_key, COUNT(*), [MIN(s0)], [MIN(s1)], [COUNT(DISTINCT d)] FROM t WHERE s1 [NOT] LIKE '%lit1%' [AND s2 [NOT] LIKE '%lit2%'] [AND s_key <> ''] GROUP BY s_key ORDER BY COUNT(*) DESC LIMIT K` | `VARCHAR` (`COL_VARCHAR_DICT`) + optional fixed `distinct_col` (`COL_FIXED`); sparse-first dictionary bitmap filter + grouped aggregation |
| 14 | `res_point_select_i64` | `native/src/tqex_gpu_filtered_topn_grouped.hip` | `gpu_filtered_topn_grouped_scan.inc` (`TryGpuPointSelect`) | `point_select_fixed` | `SELECT <cols> FROM t WHERE col = const` | `TINYINT`..`BIGINT`, `DATE`, `TIMESTAMP` predicate column (`COL_FIXED` + **64K-row ZoneMap block pruning**); late materialization of projected columns via DuckDB storage fetch |
| 15 | `res_filtered_topn` | `native/src/tqex_gpu_filtered_topn_grouped.hip` | `gpu_filtered_topn_grouped_scan.inc` (`TryGpuFilteredTopN`) | `filtered_order_topn` | `SELECT <cols> FROM t WHERE [up to 4 fixed preds] [AND s [NOT] LIKE '%lit%'] [AND s2 <> ''] ORDER BY k0 [DESC/ASC][, k1 DESC/ASC] LIMIT K [OFFSET O]` (`K+O <= 1024`) | Fixed predicates (`RP_EQ`..`RP_IN`, up to 8 `IN` values) on `COL_FIXED` + **64K-row ZoneMap pruning**, optional `COL_VARCHAR_DICT` `LIKE` / `<> ''` filter, 1–2 fixed or `COL_VARCHAR_DICT` order keys; late-fetches wide payload columns for winning row IDs only |
| 16 | `res_selective_grouped_topn` | `native/src/tqex_gpu_filtered_topn_grouped.hip` | `gpu_filtered_topn_grouped_scan.inc` (`TryGpuSelectiveGrouped`) | `selective_grouped_topn` | `SELECT [i0..i2], [s0[, s1] \| CASE WHEN c0=v0 AND c1=v1 THEN s0 ELSE '' END], COUNT(*) FROM t WHERE [up to 8 fixed preds] [AND s <> ''] GROUP BY ... ORDER BY COUNT(*) DESC \| i0 ASC LIMIT K [OFFSET O]` | Up to 8 fixed predicates (`COL_FIXED` + **64K-row ZoneMap pruning**), 0–3 integer keys (`ResIntTransform` including `DATE_TRUNC('minute', ...)` / `EXTRACT(minute FROM ...)`), 0–2 `COL_VARCHAR_DICT` keys, optional conditional `CASE WHEN` string key |
| 17 | `res_grouped_fixed_multi_agg` | `native/src/tqex_gpu_grouped_multi_agg.hip` | `logical_tqex_subtree.cpp` (`LogicalTqexSubtree` / `PhysicalTqexSubtree`) | `subtree_grouped_fixed_multi_agg` | General leaf grouped/ungrouped multi-aggregate over fixed/temporal columns: `0..8` fixed filters (`=`, `<>`, `<`, `<=`, `>`, `>=`, `IS [NOT] NULL`), `0..2` keys (identity, UTC hour/minute, Gregorian day/month/year, conditional `CASE`), `0..8` aggs (`COUNT(*)`, `COUNT(col)`, exact 128-bit `SUM`/`AVG`, `MIN`/`MAX`, `SUM(CASE ...)`, `COUNT(DISTINCT)`) | `TINYINT`..`BIGINT`, `UTINYINT`..`UINTEGER` (widened losslessly), `DATE`, `TIMESTAMP`, `TIMESTAMP_TZ` (`COL_FIXED` + 64K-row ZoneMap pruning); direct-indexed SMEM/global paths (`S <= 64` / `S <= 65536`), adaptive lock-free tagged owner-row hash table (auto-retry `1<<20`..`1<<26`), small-domain 64-bit bitmask + lock-free 64-bit `COUNT(DISTINCT)`, `Scratch().mu` concurrency lock, RAII VRAM cleanup, fail-closed `-2` |
| 18 | `res_sparse_selective_grouped` | `native/src/tqex_gpu_sparse_rg.hip` | `gpu_filtered_topn_grouped_scan.inc` (`TryGpuSelectiveGrouped`) | `selective_grouped_topn` | RowGroup-pruned selective grouped Top-N over sparse per-RowGroup slices (`rg_ids[num_rgs]`) | Sparse `COL_FIXED_COMP` + `COL_VARCHAR_NATIVE_COMP` RowGroup slices cached under unified LRU |
| 19 | `res_sparse_contains_grouped` | `native/src/tqex_gpu_sparse_rg.hip` | `gpu_string_grouped_scan.inc` (`TryGpuContainsGrouped`) | `filtered_string_contains_grouped_agg` | Predicate-first substring-filtered grouped aggregation (`COUNT(*)`, `MIN`, `COUNT(DISTINCT)`) over surviving sparse RowGroup slices (`rg_ids[num_rgs]`) | Sparse `COL_FIXED_COMP` + `COL_VARCHAR_NATIVE_COMP` RowGroup slices cached under unified LRU |
| 20 | `res_sparse_filtered_topn` | `native/src/tqex_gpu_sparse_rg.hip` | `gpu_filtered_topn_grouped_scan.inc` (`TryGpuFilteredTopN`) | `filtered_order_topn` | Top-K ZoneMap-ordered filtered Top-N over earliest surviving sparse RowGroup slices (`rg_ids[num_rgs]`) | Sparse `COL_FIXED_COMP` + `COL_VARCHAR_NATIVE_COMP` RowGroup slices cached under unified LRU |
| 21 | `res_fixed_len_avg_topn_v2` | `native/src/tqex_gpu_column_store.hip` | `fused_length_avg_scan.inc` (`TryFusedLengths`) | `grouped_fixed_length_avg_topn` | `SELECT k, AVG(STRLEN(s) \| LENGTH(s)), COUNT(*) FROM t WHERE s <> '' GROUP BY k [HAVING COUNT(*) > N] ORDER BY AVG(...) DESC/ASC LIMIT K` with explicit `byte_length` mode (`1` = byte `STRLEN`, `0` = UTF-8 codepoint `LENGTH`) | Key `TINYINT`..`BIGINT` (`COL_FIXED_COMP` / `COL_FIXED`) + `VARCHAR` (`COL_VARCHAR_NATIVE_COMP` / `COL_VARCHAR_DICT` / `COL_VARCHAR_COMP` / `COL_VARCHAR_FLAT`) |

### 3.3 General GPU Subtree Pushdown under `--mode auto` (`LogicalTqexSubtree` / `PhysicalTqexSubtree`)

Implemented in `duckdb_extension/src/include/tqex/logical_tqex_subtree.hpp` and `duckdb_extension/src/tqex/logical_tqex_subtree.cpp`, invoked by `duckdb_extension/src/tqex_optimizer_hook.cpp` strictly when `mode="auto"`, `!require_native`, and whole-query lowering declined the top-level plan (e.g., CTEs, Window functions, `UNION ALL`, `INTERSECT`, `JOIN`, or `HAVING`):

| Subtree Pattern / Fast Path | Resident C ABI Operator(s) | `kernel_tier` / `operator_family` | Scope & Execution Guarantees |
|---|---|---|---|
| **Pattern A**: Leaf `Aggregate` over `[GET -> (FILTER \| PROJECTION)*]` | `res_grouped_fixed_multi_agg` | `fused` / `subtree_grouped_fixed_multi_agg` | Read-only checkpointed DuckDB tables with `>= 100K` rows (`TQEX_GPU_SUBTREE_MIN_ROWS`); `0..8` fixed filters, `0..2` fixed/temporal/`CASE` keys (preserving exact SQL NULL semantics for `CASE` keys), `0..8` aggs (128-bit `SUM`/`AVG`, `MIN`/`MAX`, `SUM(CASE ...)`, small-domain bitmask + lock-free 64-bit `COUNT(DISTINCT)`). Single-pass multi-column VRAM upload and lock-free parallel DuckDB chunk emission (`FAST_ONLY`, zero LibTorch). |
| **Ungrouped `COUNT(DISTINCT)` fast path**: Unfiltered ungrouped single `COUNT(DISTINCT fixed_col)` | `res_distinct_i64` | `fused` / `subtree_grouped_fixed_multi_agg` | Direct single-column GPU distinct count inside complex CTE/subquery/window plans without invoking multi-agg hash tables. |
| **Pattern B**: Leaf `TOP_N` over `GROUP BY k -> COUNT(*)` (`ORDER BY COUNT(*) DESC LIMIT K [OFFSET O]`) | `res_fixed_count_topn` (fallback: `res_grouped_fixed_multi_agg` + `partial_sort`) | `fused` / `subtree_grouped_fixed_multi_agg` | Optional `k <> val` filter; handles tens of millions of distinct `BIGINT` keys in ~20 ms using L2-resident upper-bound sketches. |
| **Fail-safe CPU fallback**: VRAM exhaustion, capacity overflow (`rc == -2`), evicted column, or device error | In-process `ExecuteCpuFallbackScan` | `duckdb_fallback` / `subtree_cpu_fallback` | Guarantees 100% query completion and exact DuckDB parity without crashing or returning partial results. |

**Environment knobs**: `TQEX_GPU_SUBTREE_PUSHDOWN` (`1` default, `0` disables subtree pushdown), `TQEX_GPU_SUBTREE_MIN_ROWS` (`100000` default minimum base-table rows), `TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK` (`1` forces the fail-safe CPU fallback path for testing), and `TQEX_GPU_COLUMN_STORE=0` (disables both resident store and subtree pushdown).

---

## 4. TileLang Streaming Fused C ABI (`tqex_tcr_fused_c_api.h`) & 25 AOT Kernels

When a query runs without a resident column hit (e.g., cold first pass when streaming is selected or explicit non-resident streaming path), `tl_fused_scan.inc` dispatches directly to the 8 pinned-async double-buffered TileLang C ABI tables exported in `native/include/tqex_tcr_fused_c_api.h` (`native/src/tqex_tcr_fused_api.hip`, `native/src/tqex_tcr_string_fused_api.hip`):

| Exported C ABI Function | Extension Dispatcher (`tl_fused_scan.inc`) | `kernel_tier` | Exact `operator_family` | SQL Pattern & Encodings |
|---|---|---|---|---|
| `tqex_tl_fixed_reduce_v1()` | `TryTlFixedScanReduce` | `fused` | `ungrouped_fixed_aggregate` | Streaming pinned-async 64K-row fixed reductions (`FIXED_FILTER_COUNT_I16`, `FIXED_REDUCE_1COL_I16`, `FIXED_REDUCE_2COL_I16`, `FIXED_REDUCE_1COL_I64_128`, `FIXED_REDUCE_2COL_I64_128`, `FIXED_MINMAX_I32`) |
| `tqex_tl_distinct_i64_v1()` | `TryTlDistinctI64Scan` | `fused` | `ungrouped_fixed_distinct` | Streaming pinned-async `COUNT(DISTINCT int64)` over fixed-width integer/temporal columns |
| `tqex_tl_pair_heavy_v1()` | `TryTlPairHeavyScan` | `fused` | `grouped_pair_heavy_agg` | Streaming 2-stage heavy-hitter grouped pair `(k0, k1)` -> `COUNT(*)`, `SUM`, `AVG` (resident path via `TryResPairHeavyScan` tried first) |
| `tqex_tl_string_distinct_v1()` | `TryTlStringDistinctScan` | `fused` | `ungrouped_string_distinct` | Streaming exact `COUNT(DISTINCT VARCHAR)` supporting both flat UTF-8 slots and raw GPU-decoded FSST slots (`FsstBatchSlot`) |
| `tqex_tl_string_key_agg_v1()` | `TryTlStringKeyAggScan` | `fused` | `grouped_string_key_agg` | Streaming fused string transform (URL host extraction) + length + grouped hash-agg + prefix-guarded string `MIN` + `HAVING` (flat & GPU FSST slots) |
| `tqex_tl_string_contains_v1()` | `TryTlStringContainsCountScan`, `TryTlStreamedTextGroupedScan` | `fused` | `filtered_string_contains_count`, `filtered_string_contains_grouped_agg` | TileLang shared-memory Boyer-Moore-Horspool `[NOT] LIKE '%lit%'` count-only or mask filter (flat & GPU FSST slots) |
| `tqex_tl_small_grouped_agg_v1()` | `TryTlStreamedTextGroupedScan` | `fused` | `filtered_string_contains_grouped_agg` | GPU small-group aggregator (`<= 65,536` surviving rows): optional 2nd `[NOT] LIKE` + `VARCHAR` key + `COUNT(*)` + 0–2 `MIN(VARCHAR)` + optional `COUNT(DISTINCT int64)` |
| `tqex_tl_string_count_topn_v1()` | `TryTlStringCountTopNScan` | `fused` | `grouped_string_count_topn` | Lock-free zero-spin weighted `GROUP BY VARCHAR ORDER BY COUNT(*) DESC LIMIT K` (flat & GPU FSST slots) |

**All 25 AOT-lowered TileLang PrimFuncs** (`native/tilelang/tcr_fused_ops.py` -> `native/src/tqex_tl_tcr_generated_{cuda.cu,hip.hip}` + `tqex_tl_tcr_generated.hpp`):

- **Streaming fixed/distinct/Bloom (8)**: `tcr_fused_filter_count_i16`, `tcr_fused_reduce_1col_i16`, `tcr_fused_reduce_2col_i16`, `tcr_fused_reduce_1col_i64_exact128`, `tcr_fused_reduce_2col_i64_exact128`, `tcr_fused_minmax_i32`, `tcr_fused_distinct_insert_i64`, `tcr_fused_bloom2_mark_pair`.
- **Streaming string & GPU FSST (7)**: `tcr_fused_string_hash_batch`, `tcr_fused_extract_host_and_len`, `tcr_fused_contains_count`, `tcr_fused_contains_mask`, `tcr_fused_fsst_contains_count`, `tcr_fused_fsst_strlen_batch`, `tcr_fused_fsst_decode_batch`.
- **Resident GPU column-store kernels (10)**: `tcr_res_filter_count_i8`, `tcr_res_reduce_1col_i8`, `tcr_res_reduce_2col_i8_i16`, `tcr_res_reduce_1col_i32`, `tcr_res_dense_count_i8`, `tcr_res_dense_len_avg_i32`, `tcr_res_dict_count_u32`, `tcr_res_dict_contains_bits`, `tcr_res_dict_bitmask_count`, `tcr_res_fsst_contains_mask`.

---

## 5. Streaming Fused & Storage Metadata Fast Paths (`physical_tqex_execution.cpp` & `execution/*.inc`)

All dispatchers below execute with **`kernel_tier = "fused"`** and are tried in priority order inside `PhysicalTqexExecution::GetData` (and its `.inc` helpers) on read-only checkpointed DuckDB tables when the corresponding GPU/storage preconditions match:

| Source File & Dispatcher | `kernel_tier` | Exact `operator_family` | SQL Pattern | Types / Encodings & `--read-only` Semantics |
|---|---|---|---|---|
| `physical_tqex_execution.cpp` (`FilteredScanCanPruneToEmpty` / `filtered_scan_pruned_empty`) | `fused` | `storage_pruned_empty` | `SELECT <cols> FROM t WHERE <unsatisfiable range/eq>` | Exact DuckDB segment ZoneMap statistics prove 0 matching rows; returns empty chunk in O(1) (`--read-only` table stats). |
| `physical_tqex_execution.cpp` (`TryGetUngroupedMinMaxStorageValues` / `fast_min_max_from_storage`) | `fused` | `storage_minmax` | `SELECT MIN(c), MAX(c) FROM t` (unfiltered ungrouped min/max) | Exact storage statistics for fixed/temporal columns when no NULL/filter ambiguity exists (`--read-only` checkpointed table). |
| `execution/numeric_count_scan.inc` (`TryNumericStream`) | `fused` | `grouped_fixed_count_topn` (resident) / `streaming_numeric_count` (streaming) | `SELECT k, COUNT(*) FROM t [WHERE k <> val] GROUP BY k [ORDER BY COUNT(*) DESC LIMIT K]` | `SMALLINT`, `INTEGER`, `BIGINT`; resident `res_fixed_count_topn` first, else streaming GPU `tqex_numeric_count` (`native/src/tqex_rocm_numeric_count.hip`). Requires `--read-only` + GPU device 0. |
| `execution/fused_length_avg_scan.inc` (`TryFusedLengths`) | `fused` | `grouped_fixed_length_avg_topn` (resident) / `streaming_length_avg` (streaming) | `SELECT k, AVG(LENGTH(s)), COUNT(*) FROM t WHERE s <> '' GROUP BY k [HAVING ...] ORDER BY ... LIMIT K` | `TINYINT`..`BIGINT` key + raw `VARCHAR` (Flat / Dict / FSST); resident `res_fixed_len_avg_topn` first, else streaming GPU `tqex_length_avg` (`native/src/tqex_rocm_length_avg.hip`). Requires `--read-only` + GPU device 0. |
| `execution/int_distinct_scan.inc` (`TryIntDistinctStream`) | `fused` | `grouped_fixed_distinct_topn` (resident) / `streaming_fixed_distinct` (streaming) | `SELECT k, [COUNT(*)], COUNT(DISTINCT d), [SUM(v)], [AVG(v)] FROM t GROUP BY k ORDER BY ... LIMIT K` | `TINYINT`..`BIGINT`; tries resident `TryResIntDistinctScan` (`res_fixed_grouped_distinct_i64`) first, else streaming GPU `tqex_int_distinct` (`native/src/tqex_rocm_int_distinct.hip`). Requires `--read-only` + GPU device 0. |
| `execution/fixed_scan_reduce.inc` (`TryFixedIntegerSum`) | `fused` | `streaming_fixed_integer_sum` | Unfiltered `SELECT SUM(c0), [COUNT(c0)], [AVG(c0)] ...` over integer columns | `SMALLINT`, `INTEGER`, `BIGINT` -> exact `HUGEINT` / `BIGINT` sums (`native/src/tqex_rocm_fixed_scan_reduce.hip`). Requires `--read-only` + GPU device 0. |
| `execution/fixed_scan_reduce.inc` (`TryFixedTemporalCount`) | `fused` | `streaming_temporal_count` | `SELECT DATE_TRUNC('minute', ts), COUNT(*) FROM t [WHERE ...] GROUP BY 1 ORDER BY 1 ASC` | `TIMESTAMP` (`BIGINT` microseconds) grouped minute histogram (`native/src/tqex_rocm_fixed_scan_reduce.hip`). Requires `--read-only` + GPU device 0. |
| `execution/compact_count_scan.inc` (`CompactCountAdmitted` + `RunCompactCount`) | `fused` | `streaming_compact_count` | Grouped `COUNT(*)` / `COUNT(DISTINCT)` Top-N over compact `VARCHAR` + optional integer/minute keys (`<= 128M` rows) | Raw packed `VARCHAR` + fixed integer/timestamp keys (`native/src/tqex_rocm_compact_count.hip`). Requires `--read-only` + GPU device 0. |
| `execution/compact_case_scan.inc` (`CompactCaseAdmitted` -> `RunCompactCount`) | `fused` | `streaming_compact_case` | `SELECT ..., CASE WHEN c0 = 0 AND c1 = 0 THEN s ELSE '' END, COUNT(*) FROM t WHERE ... GROUP BY ... ORDER BY COUNT(*) DESC LIMIT K [OFFSET O]` | 2–N fixed integer keys + conditional `VARCHAR` key + regular `VARCHAR` key (`native/include/tqex_compact_case_key.hpp`, `tqex_rocm_compact_count.hip`). Requires `--read-only` + GPU device 0. |
| `execution/pair_stats_scan.inc` (`TryPairStatsScan`) | `fused` | `streaming_pair_stats` | `SELECT k0, k1, COUNT(*), SUM(v0), AVG(v1) FROM t WHERE s <> '' GROUP BY k0, k1 ORDER BY COUNT(*) DESC LIMIT K` | 2 fixed keys + 3 aggregates with pushed non-empty string filter (`native/src/tqex_rocm_pair_stats.hip`). Requires `--read-only` + GPU device 0. |
| `execution/streamed_text_min_scan.inc` (`TryStreamedTextMinScan`) | `fused` | `streaming_text_min` | `SELECT s_key, COUNT(*), MIN(s0), [MIN(s1)] FROM t WHERE s1 [NOT] LIKE ... AND s2 [NOT] LIKE ... GROUP BY s_key ORDER BY COUNT(*) DESC LIMIT K` | Streamed segmented `VARCHAR` dual-contains filter + grouped `MIN` + `COUNT(*)` (`native/src/tqex_rocm_string_kernels.hip`). Requires `--read-only` + GPU device 0. |
| `execution/sparse_fixed_count_scan.inc` (`TrySparseFixedKeyCount`) | `fused` | `streaming_sparse_fixed_count` | Selective filtered `SELECT k, COUNT(*) FROM t WHERE <selective preds> GROUP BY k ORDER BY COUNT(*) DESC LIMIT K` | `TINYINT`, `SMALLINT`, `INTEGER`, `BIGINT`, `DATE`; sparse GPU count Top-N (`native/src/tqex_rocm_count_topn.hip`). Requires `--read-only` + GPU device 0. |
| `execution/sparse_filtered_scan.inc` (`TrySparseParallelScan`) | `fused` | `streaming_sparse_filtered_scan` | Selective `SELECT <1..4 fixed cols> FROM t WHERE col = const` (when not handled by resident `TryGpuPointSelect`) | `INTEGER`, `BIGINT` with single pushed equality filter and exact storage range bounds (`--read-only` table). |

---

## 6. Composable TCR Pipeline (`tcr_pipeline`) & DuckDB Fallback (`duckdb_fallback`)

When a supported native query runs on CPU (`--mode tqex-hybrid --device cpu`), on a writable / `:memory:` table, or through a multi-stage relational topology (joins, decimals, complex expressions, CTE/subquery-lowered stage graphs such as all 22 TPC-H queries), `PhysicalTqexExecution` initializes telemetry via `RecordNativeQueryExecution(plan.kind)` (`NativePlanKindDefaultOperatorFamily` in `duckdb_extension/src/tqex_optimizer_hook.cpp`):

| `NativePlanKind` (`native_plan_kind.hpp`) | `kernel_tier` | Exact `operator_family` | SQL Topology & Capabilities |
|---|---|---|---|
| `STAGE_GRAPH` | `tcr_pipeline` | `tcr_stage_graph` | General multi-stage relational DAG: filtered scans, chained persistent hash joins (INNER / LEFT / SEMI / ANTI / MARK / EXISTS), resident boolean/arithmetic/decimal/string evaluation, composite mixed-type grouping (1–8 keys, exact TCR base-257 VARCHAR dictionary), exact signed 128-bit `DECIMAL` aggregation, multi-key ordering, Top-N/limit/offset, late materialization. Covers full TPC-H multi-join & subquery shapes (Q2–Q5, Q7–Q13, Q15–Q18, Q20–Q22). |
| `LINEAR_AGGREGATE_SCAN` | `tcr_pipeline` | `tcr_linear_aggregate_scan` | Filtered scan + affine/linear numeric projection + ungrouped `SUM` / `COUNT` / `AVG` (including exact `DECIMAL` expressions and optional CPU filtered-linear expression fusion via `--fusion auto\|required`). |
| `JOIN_UNGROUPED_AGGREGATE` | `tcr_pipeline` | `tcr_join_ungrouped_aggregate` | Generic 2-table inner equality hash join + post-join predicates + ungrouped numeric/decimal aggregation. |
| `PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE` | `tcr_pipeline` | `tcr_persistent_join_decimal_agg` | AST-driven persistent hash-join build + streaming probe + parameterized string/range/boolean predicate expression program + exact `DECIMAL` affine sums and post-aggregate ratios (zero hardcoded table/column/literal names; covers generalized join-ratio and multi-branch OR-filtered join aggregates). |
| `UNGROUPED_AGGREGATE_SCAN` | `tcr_pipeline` | `tcr_ungrouped_aggregate_scan` | General filtered scan + expressions + ungrouped `COUNT`, `COUNT(DISTINCT)`, `SUM`, `AVG`, `MIN`, `MAX` over fixed, decimal, temporal, and `VARCHAR` columns (also supports prepared ungrouped replay when read-only resident cache is warm). |
| `GROUPED_AGGREGATE_SCAN` | `tcr_pipeline` | `tcr_grouped_aggregate_scan` | General single-key and 1–8 component composite `GROUP BY` (integers, dates, timestamps, `VARCHAR` with exact NULL vs `''` semantics, expressions such as `DATE_TRUNC('minute', ...)` and conditional `CASE WHEN`), grouped `COUNT`/`SUM`/`AVG`/`MIN`/`MAX`/`COUNT(DISTINCT)`, `HAVING`, `ORDER BY`, `LIMIT`/`OFFSET`, and bounded full-group output. |
| `FILTERED_SCAN` | `tcr_pipeline` | `tcr_filtered_scan` | General `SELECT <cols/exprs> FROM t WHERE <predicates> [LIMIT K]` over resident `NativeBatch` morsels. |
| `ORDERED_FILTERED_SCAN` | `tcr_pipeline` | `tcr_ordered_filtered_scan` | General `SELECT <cols> FROM t [WHERE ...] ORDER BY <keys> LIMIT K [OFFSET O]` with bounded Top-N prefix acceleration and late payload materialization. |
| `CONSTANT_ROW` | `tcr_pipeline` | `tcr_constant_row` | Constant scalar queries without a base-table scan (e.g., `SELECT 40 + 2 AS answer`). |
| `EMPTY_RESULT` | `tcr_pipeline` | `tcr_empty_result` | Logically proven empty result plans (e.g., `LIMIT 0` or contradictory constant filter). |
| *(default / expression get)* | `tcr_pipeline` | `tcr_expression_get` | Constant `VALUES` / `EXPRESSION_GET` plans lowered without a table scan. |
| *(DuckDB fallback / `--mode duckdb`)* | `duckdb_fallback` | `duckdb` (or `subtree_cpu_fallback`) | Any SQL executed by DuckDB 1.3.0 CPU (explicit `--mode duckdb`, `--mode auto` on unsupported shapes without eligible GPU leaf subtrees, or a `PhysicalTqexSubtree` fail-safe CPU fallback). |
| *(unexecuted / `PREPARE` only)* | `none` | `""` | Connection initialized or `PREPARE` completed before any `EXECUTE`. |

---

## 7. Out-of-Box Engine Capacity Defaults (`"tuned": "no"`)

All 10 native admission/reservation ceilings default to safe full-scale values so 100M-row workloads run out-of-the-box without setting custom `TQEX_*` environment variables. All limits are virtual ceilings (never eagerly allocated) and remain overridable via environment variables:

| Environment Variable | Production Default | Hard Ceiling | Source File |
|---|---:|---:|---|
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
