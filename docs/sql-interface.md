# SQL Interface

Standard SQL is the only public query language in **TenzzaDB *(formerly TQEX)***. The primary **`tenzza`** Python package (`import tenzza`) hooks directly into standard `duckdb.connect()` calls (`tenzza.enable()`) or attaches per connection (`tenzza.load(con)` / `tenzza.connect(...)`) returning a genuine `duckdb.DuckDBPyConnection`, alongside the `tenzza sql` CLI and the backwards-compatible `tqex` Python shim (`tqex.connect()` / `tqex sql`). Neither package parses SQL itself or dispatches query-ID-specific pipelines. *(Internal DuckDB extension settings, C ABI symbols, and raw table-function telemetry columns retain the `tqex` prefix for backwards compatibility.)*

The wheel is currently source-only and does not bundle `tqex_planner.duckdb_extension` or the zero-LibTorch native GPU/CPU shared library (`libtqex_rocm_fast.so`). Build them with `make setup && make build`; `tenzza.enable()` / `tenzza.connect()` / `tqex.connect()` automatically discover the repository build at `duckdb_extension/build/release/extension/tqex_planner/tqex_planner.duckdb_extension`, or you can override the path with `TENZZA_DUCKDB_EXTENSION` / `TQEX_DUCKDB_EXTENSION` or `extension_path=`.

On AMD ROCm systems, PyTorch names HIP devices `cuda:N` (e.g., `--device cuda:0`). See [2026-11-18 ROCm execution notes](benchmarks/2026-11-18-clickbench-rocm-first-execution.md) and [Troubleshooting](troubleshooting.md#amd-rocm-hip-builds) for ROCm build details.

---

## CLI (`tenzza sql`, `tqex sql` & `python -m tqex sql`)

`make setup` installs both editable console entrypoints at `.venv/bin/tenzza` (`tenzza = "tenzza.cli:main"`) and `.venv/bin/tqex` (`tqex = "tqex.cli:main"`). Both accept modes `auto`, `gpu`, `hybrid`, and `duckdb` (plus legacy aliases `tqex-gpu` and `tqex-hybrid`). `tenzza sql --show-status` normalizes `"selected_engine": "tenzza"`, while the legacy `tqex sql` / `python -m tqex sql` shim preserves `"selected_engine": "tqex"`.

Run an inline query on GPU over a checkpointed DuckDB database and inspect white-box telemetry:

```bash
.venv/bin/tenzza sql \
  --database analytics.duckdb \
  --mode tqex-gpu \
  --device cuda:0 \
  --read-only \
  --require-native \
  --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

Query local Parquet or Linux Foundation Vortex (`VTXF`) files directly via `read_parquet(...)` or `read_vortex(...)`:

```bash
# Direct Parquet query (ParquetDirectAdapter + GPU SNAPPY/LZ4_RAW decompression)
.venv/bin/tenzza sql \
  --mode auto \
  --device cuda:0 \
  --show-status \
  --query "SELECT region_id, COUNT(*) AS cnt FROM read_parquet('events.parquet') GROUP BY region_id ORDER BY cnt DESC LIMIT 5"

# Direct Vortex query (VortexDirectAdapter reading FastLanes + FSST VTXF files)
.venv/bin/tenzza sql \
  --mode auto \
  --device cuda:0 \
  --show-status \
  --query "SELECT COUNT(*) FROM read_vortex('test/fixtures/sample_fastlanes_fsst.vortex')"
```

Run a UTF-8 SQL file (or `--file -` for stdin) and emit machine-readable JSON:

```bash
.venv/bin/python -m tqex sql \
  --database analytics.duckdb \
  --mode auto \
  --read-only \
  --format json \
  --show-status \
  --file query.sql
```

Output formats are `table` (default), `csv`, and `json` on `stdout`. `--show-status` prints the **73-column** `tqex_hook_status()` JSON snapshot (including additive column 73 **`physical_variant`**) merged with live storage telemetry (`storage_backend`, `io_transport`, `rg_pruned`, `rg_loaded`) from **`tqex_storage_stats()`** to `stderr`, keeping `stdout` clean and parseable.

### Consequential Defaults

| Flag / Argument | Default | Effect & Important Semantics |
|---|---|---|
| `--database` / `database` | `:memory:` | Target DuckDB file or in-memory database. |
| `--mode` / `mode` | `auto` | Whole-query engine selection: `auto`, `gpu`, `hybrid`, or `duckdb` (legacy aliases `tqex-gpu` and `tqex-hybrid` remain accepted). |
| `--device` / `device` | `auto` | Target device: `auto`, `cpu`, or `cuda:N` (covers both NVIDIA CUDA and AMD ROCm HIP). |
| `--cpu-threads` / `cpu_threads` | `8` | Per-connection DuckDB thread cap (`1..8`; values outside `1..8` are rejected). |
| `--memory-limit` / `memory_limit` | `6GB` | Per-connection DuckDB memory limit (`<positive int>(KB\|MB\|GB\|TB)`). |
| `--temp-directory` / `temp_directory` | `None` | Optional explicit DuckDB disk spill directory. |
| `--read-only` / `read_only` | `False` | **Important**: Passing `--read-only` (`read_only=True`) on a checkpointed DuckDB database enables **persistent compressed GPU column-store residency** (`COL_FIXED_COMP`, `COL_VARCHAR_NATIVE_COMP`, `GpuSparseRgCache`) and read-only storage fast paths (`storage_minmax`, `storage_pruned_empty`) across queries. Writable connections (`read_only=False`) bypass persistent VRAM caching to prevent stale reads after DML writes. |
| `--require-native` / `require_native` | `False` | Sets `tqex_required=true`; unsupported SQL fails closed with exit code `1` instead of falling back to DuckDB. |
| `--fusion` / `fusion` | `auto` | Fixed-width CPU expression fusion policy: `off`, `auto`, or `required`. |
| `--extension` / `extension_path` | `None` | Explicit path to `tqex_planner.duckdb_extension` (overrides `TQEX_DUCKDB_EXTENSION` and repo discovery). |
| `--format` | `table` | `stdout` result rendering: `table`, `csv`, or `json`. |
| `--show-status` | `False` | Emit the 73-column `tqex_hook_status()` JSON snapshot merged with `tqex_storage_stats()` (`storage_backend`, `io_transport`, `rg_pruned`, `rg_loaded`) to `stderr`. |

---

## Python API (`tenzza` Primary & `tqex` Compatibility Shim)

Keep using standard `import duckdb` and `duckdb.connect(...)`:

```python
import duckdb
import tenzza

tenzza.enable(mode="auto", device="cuda:0")  # call tenzza.disable() to restore stock duckdb

with duckdb.connect("analytics.duckdb", read_only=True) as con:
    # con is a genuine duckdb.DuckDBPyConnection
    tenzza.pin(con, "events", columns=["region_id", "amount"])
    rows = con.execute(
        "SELECT region_id, COUNT(*) AS cnt FROM events GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
    ).fetchall()
    status = tenzza.status(con)          # selected_engine="tenzza"
    storage = tenzza.storage_stats(con)
    tenzza.unpin(con, "events")
```

For per-connection attach without patching `duckdb.connect`, use `tenzza.load(con, mode="auto", device="cuda:0")` or `tenzza.connect("analytics.duckdb", mode="gpu", device="cuda:0", read_only=True)` (both return a genuine `duckdb.DuckDBPyConnection`). SQL callers can also invoke `CALL tenzza_pin('events')`, `CALL tenzza_pin('events', ['region_id', 'amount'])`, and `CALL tenzza_unpin('events')` directly (protected from LRU/OOM eviction and capped at `<= 80%` of the unified VRAM store budget, with automatic DML invalidation). Both table functions return a single row `(table_name, pinned_columns, pinned_bytes, status)`, where `pinned_columns` is the number of columns targeted by the pin/unpin operation and `pinned_bytes` is the store-wide pinned byte total after the call.

The legacy `tqex.connect()` wrapper remains supported for backwards compatibility:

```python
import tqex

with tqex.connect(
    "analytics.duckdb",
    mode="tqex-gpu",
    device="cuda:0",
    read_only=True,
    require_native=True,
    cpu_threads=8,
    memory_limit="6GB",
) as con:
    rows = con.execute(
        "SELECT region_id, COUNT(*) AS cnt FROM events GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
    ).fetchall()
    status = con.status()
    storage = con.storage_stats()
    print(
        status["kernel_tier"],
        status["operator_family"],
        status["physical_variant"],
        storage["storage_backend"],
        storage["io_transport"],
    )
```

`tqex.connect()` promotes the loaded Python `duckdb` wheel symbols with `RTLD_GLOBAL` on Linux (so the C++ extension shares the exact DuckDB built-in function registry rather than linking a duplicate copy), loads `tqex_planner.duckdb_extension`, and configures connection-local settings (`tqex_execution_mode`, `tqex_device`, `tqex_required`, `tqex_expression_fusion`). Both `con.status()` (`SELECT * FROM tqex_hook_status()`) and `con.storage_stats()` (`SELECT * FROM tqex_storage_stats()`) are read-only and never reset execution telemetry.

---

## Execution Modes & Fallback Semantics

| Mode | Owner | Behavior |
|---|---|---|
| `auto` | TenzzaDB or DuckDB | Lowers whole-query supported SQL to a childless root (`PhysicalTqexExecution` / `PhysicalGpuFragmentSource`, `fused` or `tcr_pipeline`); for complex queries declined by whole-query lowering, unified bottom-up `FragmentPushdown` offloads eligible leaf sources (`PhysicalGpuFragmentSource`) and streaming GPU fragment operators (`PhysicalGpuFragmentOperator`) with exact `native_physical_children` accounting, otherwise runs untouched on DuckDB CPU (`duckdb_fallback`). |
| `tqex-gpu` | TenzzaDB (GPU) | Enforces strict whole-query ownership on CUDA / AMD ROCm (`cuda:N`, zero-LibTorch `libtqex_rocm_fast.so`, `native_physical_children == 0`); never silently downgrades to CPU. |
| `tqex-hybrid` | TenzzaDB (GPU or CPU) | Runs a complete childless whole-query native plan on the selected GPU or CPU backend (`--device cpu` or `--device cuda:N`). |
| `duckdb` | DuckDB 1.3.0 | Runs the untouched DuckDB CPU plan (independent baseline and correctness oracle). |

Whole-query native plans never splice DuckDB physical children underneath a whole-query root (`native_physical_children == 0`); `--mode auto` fragment pushdown is strictly disabled under `tqex-gpu`, `tqex-hybrid`, and `--require-native`.

---

## Representative CLI Failure & Recovery States

The CLI renders concise, actionable errors on `stderr` without raw Python tracebacks:

| Scenario | Exit Code | Observable Output & Recovery Guidance |
|---|---:|---|
| Missing `tqex_planner.duckdb_extension` | `1` | Prints the attempted extension path(s) and recovery command: `Build it with make build (or make -C duckdb_extension), or set TQEX_DUCKDB_EXTENSION to an existing build.` |
| `--mode tqex-gpu` on CPU-only host / `--device cpu` / unavailable GPU | `1` | Reports the unavailable GPU device and suggests `--mode tqex-hybrid --device cpu` for native CPU execution or `--mode auto` to allow DuckDB fallback. |
| `--require-native` on unsupported SQL pattern | `1` | Exits `1` with zero `stdout` rows, printing `NATIVE_PLAN_UNAVAILABLE` and the exact support reason (e.g., `UNSUPPORTED_EXPRESSION`), with zero silent fallback. |
| Unknown or ineligible `TQEX_FORCE_PHYSICAL_VARIANT` | `1` | Fails closed under `--require-native` with `UNSUPPORTED_OPERATION` and `UNKNOWN_PHYSICAL_VARIANT` / `INELIGIBLE_FORCED_VARIANT`. |
| `--mode auto` on unsupported SQL pattern | `0` | Emits valid query rows on `stdout`; `--show-status` reports `"selected_engine": "duckdb"`, `"kernel_tier": "duckdb_fallback"`, `"operator_family": "duckdb"`, `"physical_variant": "duckdb"`. |
| GPU VRAM OOM under `--mode auto` vs `--mode tqex-gpu` | `0` (`auto`) / `1` (`tqex-gpu`) | Evicts unpinned LRU GPU cache once and retries; if OOM persists, `--mode auto` falls back cleanly to DuckDB CPU inside the active transaction (`support_code="MEMORY_ADMISSION_REJECTED"`, `cpu_fallback_executions >= 1`, `0` VRAM leak), while `--mode tqex-gpu` / `--require-native` fails closed with `OutOfMemoryException("GPU_VRAM_OOM: ...")`. |
| Query cancellation (`con.interrupt()` or HTTP `X-Query-Timeout-Ms`) | `InterruptException` / HTTP `408` | Aborts GPU execution cleanly with `0` VRAM leak; subsequent queries on the connection or HTTP server pool continue unaffected. |

---

## White-Box Observability: 73-Column `tqex_hook_status()` & 9-Column `tqex_storage_stats()`

### 1. 73-Column `tqex_hook_status()` (`connection.status()`)

Preserves all 72 legacy columns and appends additive column 73 **`physical_variant`** (`VARCHAR`, index 72) identifying the exact `KernelRegistry` physical kernel variant selected:

```json
{
  "requested_mode": "tqex-gpu",
  "selected_engine": "tqex",
  "support_code": "SUPPORTED",
  "kernel_tier": "fused",
  "operator_family": "filtered_string_contains_grouped_agg",
  "physical_variant": "str.s3_contains_grouped",
  "native_physical_children": 0,
  "cpu_fallback_executions": 0,
  "storage_backend": "duckdb",
  "io_transport": "pread",
  "rg_pruned": 0,
  "rg_loaded": 2
}
```

Key fields include:

- **Execution tier, operator family & physical variant (columns 70–72)**:
  - `kernel_tier`: `"fused"` (Tier 1 compressed-domain fast kernels & Tier 2 AOT TileLang / Expr VM / Micro-Tile / `--mode auto` fragment pushdown), `"tcr_pipeline"` (Tier 3 zero-LibTorch native TCR composable RA on GPU or frozen CPU ATen path), `"duckdb_fallback"` (DuckDB CPU or `subtree_cpu_fallback`), or `"none"` (pre-execution or `PREPARE`-only).
  - `operator_family`: exact general SQL operator family name (e.g., `ungrouped_fixed_aggregate`, `grouped_fixed_count_topn`, `filtered_string_contains_grouped_agg`, `filtered_order_topn`, `subtree_grouped_fixed_multi_agg`, `tcr_stage_graph`, `duckdb`, or `""` when `"none"`). See the [Operator Support Matrix](operator-support-matrix.md) for every possible value.
  - `physical_variant` *(column 73, index 72)*: exact `KernelRegistry` variant identifier (e.g., `agg.a0_tree_rle`, `agg.a1_smem_direct`, `agg.a4_global_hash`, `str.s1_compressed`, `scan.compressed_fixed`, `sort.radix_topn`, `window.tcr_native`, `setop.tcr_native`, `duckdb`, or `""`).
- **Whole-query ownership & support diagnostics**: `requested_mode`, `selected_engine`, `support_code`, `support_message`, `support_plan_path`, `native_physical_children`, `native_query_plans`, `native_query_executions`, `cpu_fallback_executions`, `last_error`, `last_native_error`.
- **Resource & timing telemetry**: `max_cpu_cores` (8), `native_scan_time_ns`, `native_append_time_ns`, `native_compute_time_ns`, `expression_fusion_policy`, `expression_fusion_selected`.
- **Residency & replay cache counters**: `stage_scan_cache_*`, `joined_result_cache_*`, `aggregate_batch_cache_*`, `lex_dictionary_cache_*`, `column_page_cache_*`, and `cuda_graph_*`.

### 2. Race-Free 9-Column `tqex_storage_stats()` (`connection.storage_stats()`)

Connection-local (`ScopedStorageStatsContext`, race-free under concurrent queries) read-only storage telemetry:

| Column | Type | Meaning |
|---|---|---|
| `rg_pruned` | `BIGINT` | RowGroups pruned via `< 1 ms` zero-pin stats / Footer / ColumnIndex pruning |
| `rg_loaded` | `BIGINT` | RowGroups loaded into `GpuSparseRgCache` or direct storage adapters |
| `col_layout` | `VARCHAR` | Active `ColLayout` (`COL_FIXED_COMP`, `COL_VARCHAR_NATIVE_COMP`, `COL_FIXED`, `COL_ABSENT`, ...) |
| `compressed_segs_loaded` | `BIGINT` | Persistent compressed segments uploaded directly without CPU decompression |
| `rg_scan_fallback_count` | `BIGINT` | Per-RowGroup / overflow fail-closed fallback counter (`0` on supported encodings) |
| `eviction_count` | `BIGINT` | Live cumulative VRAM LRU evictions from `FastGpuColumnStoreAPI()` |
| `resident_bytes` | `BIGINT` | Live VRAM bytes resident under `TQEX_GPU_STORE_BUDGET_BYTES` |
| `storage_backend` | `VARCHAR` | Active pluggable storage backend (`duckdb`, `parquet`, or `vortex`) |
| `io_transport` | `VARCHAR` | Active `AsyncIoTransport` path (`gds`, `io_uring`, or `pread`) |

**Telemetry invariants**:
- Calling `connection.status()` or `connection.storage_stats()` repeatedly returns identical snapshots (zero self-wipe).
- Interleaving `PREPARE` and `EXECUTE` across TenzzaDB-native and DuckDB-fallback statements updates `selected_engine`, `kernel_tier`, `operator_family`, and `physical_variant` cleanly on every `EXECUTE`.

### 3. Native `EXPLAIN` & `EXPLAIN ANALYZE` GPU Telemetry

Both `EXPLAIN` and `EXPLAIN ANALYZE` (default text and `FORMAT JSON`) surface native GPU execution metadata directly on `TQEX_GPU_FRAGMENT_ROOT` / `TQEX_GPU_FRAGMENT_SOURCE` and `TQEX_EXECUTION` nodes without external tools:

- Plan-time (`EXPLAIN`): `engine` (`TenzzaDB GPU`), `mode`, `backend`, `children`, `nodes`, `operator_family`, `variant`, `storage`.
- Runtime (`EXPLAIN ANALYZE`): adds `gpu_kernels`, `gpu_time_ms`, `rg_pruned` / `rg_loaded` (when storage pruning occurred), and `oom_cpu_fallback: true` (if `auto` mode failed over to DuckDB CPU on GPU VRAM OOM).

### 4. Writable Tables & Incremental GPU Cache Coherence

Persistent writable `.duckdb` tables that have been checkpointed (`CHECKPOINT`) can execute on GPU while remaining strictly coherent under concurrent DML/DDL:

- `INSERT` / `UPDATE` / `DELETE` / `CREATE TABLE` invalidate **only** the mutated table's cached GPU columns while preserving unmodified sibling tables GPU-resident.
- Broad DDL (`ALTER` / `DROP` / `COPY` / `VACUUM` / `DETACH`) invalidates the active database cache cleanly; `CHECKPOINT` restores clean resident caching on the next query.
- Set `TQEX_GPU_VRAM_LIMIT_MB` to cap live GPU VRAM allocation cleanly for capacity testing, or `BENCH_TQEX_QUERY_TIMEOUT_MS` / `X-Query-Timeout-Ms` on `tenzza_http_server` for request-level cancellation (`HTTP 408`).

### 5. Read-Only Direct Storage Block Checksum Policy (`DirectReadOnlyFileView`)

On `--read-only` checkpointed DuckDB files, `DirectReadOnlyFileView` (`duckdb_extension/src/tqex/execution/duckdb_segment_reader.hpp`) reads compressed persistent blocks directly via read-only `mmap` with a transparent, configurable DuckDB checksum verification policy:

- **Default (`TQEX_DIRECT_VERIFY_ALL_BLOCKS` unset or `0` / `false` / `no` / `off`)**: Verifies the 8-byte DuckDB checksum on the first accessed persistent block (`VerifyFirstBlock`) to confirm file layout and header integrity while maximizing read-only cold-disk NVMe throughput on subsequent blocks.
- **Strict per-block opt-in (`TQEX_DIRECT_VERIFY_ALL_BLOCKS=1` / `true` / `yes` / `on`, case-insensitive, evaluated dynamically)**: Verifies the 8-byte DuckDB checksum lock-free on **every** accessed persistent block (no per-block mutex contention across parallel reader threads). On any mismatch, `DirectReadOnlyFileView` marks the view invalid and fails closed to DuckDB's `BufferManager::Pin`, which raises DuckDB's authoritative checksum error instead of silently returning corrupted data.

---

## Out-of-Box Full-Scale Capacity Defaults (`"tuned": "no"`) & Diagnostic Knobs

All native admission/reservation ceilings default to full-scale values so 100M-row queries run out-of-the-box with **zero** custom `TQEX_*` tuning environment variables. All ceilings are virtual admission limits (never eagerly allocated RAM) and remain overridable via environment variables:

- `TQEX_GPU_EXEC_SLOTS`: multi-stream `ScratchArenaPool` slot count (`4..8`, default `6`, reserving `>= 2` Fast Lane slots)
- `TQEX_GPU_STORE_BUDGET_BYTES`: unified VRAM LRU budget (auto `total_vram - 7 GiB` on `>= 16 GiB` GPUs; min `256 MiB`)
- `TQEX_NATIVE_GROUPED_MAX_GROUPS`: default `268,435,456` (max `268,435,456`)
- `TQEX_VARCHAR_DICTIONARY_MAX_ROWS`: default `268,435,456` (max `268,435,456`)
- `TQEX_VARCHAR_DICTIONARY_MAX_STRING_BYTES`: default `40 GiB` (max `64 GiB`)
- `TQEX_VARCHAR_DICTIONARY_RESERVATION_BYTES`: default `40 GiB` (max `64 GiB`)
- `TQEX_VARCHAR_DICTIONARY_RESIDENT_CAP_BYTES`: default `48 GiB` (max `64 GiB`)
- `TQEX_NATIVE_RESIDENT_CACHE_BYTES`: default `64 GiB` (max `64 GiB`)
- `TQEX_STRING_CASE_DICTIONARY_RESULT_BYTES`: default `1 GiB` (max `16 GiB`)
- `TQEX_RESIDENT_TOTAL_LIVE_BYTES`: default `128 GiB` (max `128 GiB`)
- `TQEX_RESIDENT_CACHE_CAP_BYTES`: default `64 GiB` (max `64 GiB`)
- `TQEX_RESIDENT_EXECUTION_HEADROOM_BYTES`: default `8 GiB` (max `16 GiB`)

Diagnostic/integrity knobs: `TQEX_DIRECT_VERIFY_ALL_BLOCKS=1` (strict lock-free per-block DuckDB checksum verification on read-only direct `mmap` reads; default unset/`0` verifies the first accessed block via `VerifyFirstBlock`), `TQEX_GPU_COLUMN_STORE=0` (disable resident VRAM column store for A/B profiling), `TQEX_FORCE_PHYSICAL_VARIANT=<variant_id>` (test-only fail-closed variant forcing for Level-1 oracle verification; unset in normal execution), and `TQEX_GPU_SUBTREE_PUSHDOWN=0` / `TQEX_GPU_SUBTREE_MIN_ROWS` (default `100000`).
