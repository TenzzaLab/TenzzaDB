# SQL Interface

Standard DuckDB SQL is the only public query language in **TenzzaDB** — zero new SQL syntax and zero proprietary storage lock-in. You can load TenzzaDB directly in SQL (`INSTALL tenzza; LOAD tenzza;` in Wave A releases), from Python via `tenzza.enable()` / `tenzza.load(con)` / `tenzza.connect(...)` (returning a genuine `duckdb.DuckDBPyConnection`, with zero external Python tensor runtime dependencies), or via the `tenzza sql` CLI.

When building locally from source (`make setup && make build`), `tenzza.enable()` and `tenzza.connect()` auto-discover `extension/build/release/extension/tenzza/tenzza.duckdb_extension` and `engine/build/libtenzza_engine.{so,dylib}` via `$ORIGIN` / `@loader_path` and packaged candidate paths with zero manual `LD_LIBRARY_PATH`. Override discovery explicitly via `TENZZA_EXTENSION_PATH`, `TENZZA_ENGINE_LIBRARY`, or `extension_path=`.

---

## Drop-In SQL & Python Entrypoints

### Direct DuckDB SQL (Wave A Distribution Target)

```sql
-- macOS Apple Silicon (self-contained Metal 4) / Linux Community thin bridge:
INSTALL tenzza FROM community;
LOAD tenzza;

-- Linux full CUDA / ROCm engine package (official extension repo):
-- INSTALL tenzza FROM 'https://ext.tenzzadb.io'; LOAD tenzza;

SELECT * FROM tenzza_status();    -- observer-safe < 0.05 ms check (0 dlopen when lazy-unloaded)
SELECT * FROM tenzza_reclaim();   -- Wave A: trim idle scratch/codec/slab pools back to 0 B
```

### Python API (`import tenzza`)

Keep using standard `import duckdb`, `duckdb.sql(...)`, and `duckdb.connect(...)`:

```python
import duckdb
import tenzza

tenzza.enable(mode="auto", device="auto")  # call tenzza.disable() to restore stock duckdb

# Wave A: tenzza.enable() accelerates duckdb.sql(...) default connection as well as duckdb.connect(...)
top_regions = duckdb.sql(
    "SELECT region_id, COUNT(*) AS cnt FROM read_parquet('events.parquet') GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
).fetchall()

with duckdb.connect("analytics.duckdb", read_only=True) as con:
    # con is a genuine duckdb.DuckDBPyConnection
    tenzza.pin(con, "events", columns=["region_id", "amount"])
    rows = con.execute(
        "SELECT region_id, COUNT(*) AS cnt FROM events GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
    ).fetchall()
    status = tenzza.status(con)          # 26-column dict
    storage = tenzza.storage_stats(con)  # 9-column dict
    tenzza.unpin(con, "events")
```

For per-connection attach without patching global `duckdb.connect`, use `tenzza.load(con, mode="auto", device="auto")` or `tenzza.connect("analytics.duckdb", mode="gpu", device="auto", read_only=True)`.

> **Wave A Python UX Cleanups (`WA-05`)**: In Wave A, `tenzza.enable()` and `tenzza.connect()` remove the artificial `6GB` default `memory_limit` clamp (`memory_limit=None` defers to DuckDB's native host-scaled limit unless passed explicitly), stop mutating process-global `OMP_NUM_THREADS`/`MKL_NUM_THREADS` environment variables (protecting co-resident PyTorch/NumPy thread pools), and hook `duckdb.default_connection()` / `duckdb.sql()`.

---

## CLI (`tenzza sql` & `python -m tenzza sql`)

`make setup` installs the console entrypoint `.venv/bin/tenzza` (`tenzza = "tenzza.cli:main"`). Execution modes are `auto` (default), `gpu`, and `duckdb`.

```bash
# Query a checkpointed DuckDB database on GPU and emit telemetry to stderr
.venv/bin/tenzza sql \
  --database analytics.duckdb \
  --mode gpu \
  --device auto \
  --read-only \
  --require-native \
  --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"

# Query local Parquet or Vortex directly without pre-loading
.venv/bin/tenzza sql \
  --mode auto \
  --device auto \
  --show-status \
  --query "SELECT region_id, COUNT(*) AS cnt FROM read_parquet('events.parquet') GROUP BY region_id ORDER BY cnt DESC LIMIT 5"

.venv/bin/tenzza sql \
  --mode auto \
  --device auto \
  --show-status \
  --query "SELECT COUNT(*) FROM read_vortex('tests/fixtures/sample_fastlanes_fsst.vortex')"

# Execute a UTF-8 SQL file (or --file - for stdin) as machine-readable JSON
.venv/bin/python -m tenzza sql \
  --database analytics.duckdb \
  --mode auto \
  --read-only \
  --format json \
  --show-status \
  --file query.sql
```

Output formats are `table` (default), `csv`, and `json` on `stdout`. `--show-status` prints the **26-column** `tenzza_status()` JSON snapshot merged with live storage telemetry (`storage_backend`, `io_transport`, `rg_pruned`, `rg_loaded`) from **`tenzza_storage_stats()`** to `stderr`, keeping `stdout` clean and parseable.

### CLI & Connection Defaults

| Flag / Argument | Default | Effect & Semantics |
|---|---|---|
| `--database` / `--db` / `database` | `:memory:` | Target DuckDB file or in-memory database. |
| `--mode` / `mode` | `auto` | Execution mode: `auto` (GPU with silent DuckDB CPU fallback), `gpu` (strict GPU execution), or `duckdb` (stock DuckDB CPU). |
| `--device` / `device` | `auto` | Target device: `auto`, `cpu`, `gpu`, `cuda:N`, `gpu:N`, or `metal:N` (covers NVIDIA CUDA, AMD ROCm HIP, and Apple Silicon Metal; regex `^(?:auto\|cpu\|gpu\|(?:cuda\|gpu\|metal):\d+)$`). |
| `--cpu-threads` / `cpu_threads` | Host cores (`os.cpu_count()`) | Per-connection DuckDB thread count (dynamically bounded by host CPU cores or `TENZZA_MAX_CPU_THREADS`; never hardcoded to 8). |
| `--memory-limit` / `memory_limit` | `6GB` *(v2)* -> `None` *(Wave A)* | Per-connection DuckDB memory limit (`<positive int>(KB\|MB\|GB\|TB)`). Wave A removes the `6GB` clamp so DuckDB uses its native host-scaled default unless explicitly overridden. |
| `--temp-directory` / `temp_directory` | `None` | Optional explicit DuckDB disk spill directory. |
| `--read-only` / `read_only` | `False` | Opening a checkpointed `.duckdb` file read-only enables persistent compressed GPU column-store residency (`COL_FIXED_COMP`, `COL_VARCHAR_NATIVE_COMP`) and storage pruning fast paths. |
| `--require-native` / `require_native` | `False` | Sets `tenzza_required=true`; unsupported SQL fails closed with exit code `1` instead of falling back to DuckDB. |
| `--fusion` / `fusion` | `auto` | Expression fusion policy (`tenzza_expression_fusion`): `auto`, `on`, or `off`. |
| `--extension` / `extension_path` | `None` | Explicit path to `tenzza.duckdb_extension` (overrides `TENZZA_EXTENSION_PATH` and candidate search). |
| `--format` | `table` | `stdout` result rendering: `table`, `csv`, or `json`. |
| `--show-status` | `False` | Emit 26-column `tenzza_status()` merged with `tenzza_storage_stats()` fields to `stderr`. |

---

## SQL Settings & Table Functions

### Core Active Extension Settings (v2 Baseline)

| Setting | Default | Semantics |
|---|---|---|
| `tenzza_execution_mode` | `'auto'` | `'auto'` (GPU + silent DuckDB CPU fallback) \| `'gpu'` (strict GPU) \| `'duckdb'` (CPU bypass). |
| `tenzza_required` | `false` | When `true`, fail closed instead of falling back to DuckDB CPU. |
| `tenzza_device` | `'auto'` | `'auto'` \| `'cpu'` \| `'gpu'` \| `'cuda:N'` \| `'gpu:N'` \| `'metal:N'`. |
| `tenzza_expression_fusion` | `'auto'` | `'auto'` \| `'on'` \| `'off'`. |
| `tenzza_morsel_rows` | `0` | `0` = automatic adaptive VRAM-resident fast path; `> 0` = explicit morsel row size override. |
| `tenzza_disable_specializations` | `false` | Forces pure Tier-1 general GPU execution (bypassing Tier-2 fast paths for generalization testing). |
| `tenzza_disable_rule` | `''` | Comma-separated canonical optimizer rule names to disable for A/B debugging. |
| `tenzza_verify_plan_invariants` | `false` | Enables release-active optimizer invariant verification checks. |

### Wave A SQL Additions (Good GPU Citizen, Lazy Startup & Remote Lakehouse)

These controls are specified in Wave A (`WA-01..WA-08`) and roll out across the Wave A implementation slices:

| Control (`SET` Option / Table Function) | Default | Behavior & Rationale |
|---|---|---|
| `SELECT * FROM tenzza_reclaim([target_mb])` | On-demand (`target_mb = 0`) | **Observer-safe VRAM reclaim**: When `libtenzza_engine` is not yet loaded, returns `(freed_bytes=0, remaining_live_bytes=0, remaining_idle_bytes=0)` with **0 `dlopen`**. When loaded, invokes `tenzza_mem_reclaim` across all 7 unified pools (`0` or omitted trims all idle scratch/codec/slab/arena pools to `0 B`). Returns `(freed_bytes UBIGINT, remaining_live_bytes UBIGINT, remaining_idle_bytes UBIGINT)`. |
| `SET tenzza_min_gpu_rows = <N>` | `4096` | Minimum estimated base-scan rows required before waking the GPU runtime in `'auto'` mode (`0` disables tiny-table bypass; ignored in `'gpu'` mode). Childless DDL, `DESCRIBE`, `SHOW`, and catalog queries bypass GPU wake with 0 `dlopen`; CTAS (`CREATE TEMP TABLE ... AS`) and allowlisted `COPY ... TO '*.parquet'` unwrap their child query normally. |
| `SET tenzza_idle_trim_ms = <ms>` | `5000` (5 s) | Auto-trims all 6 non-store idle pools (`MemoryArbitrator`, `ScratchArenaPool`, `FastPool`, `CodecWorkspacePool`, `ZstdScratchPool`, `LocalDict`/`TzdbCodec`) back to `0 B` after quiescence (`0` = trim immediately on query end; `-1` = retain warm slabs for benchmark runs; `TENZZA_IDLE_TRIM_MS` env fallback). |
| `SET tenzza_vram_headroom_ratio = <ratio>` | `0.85` | Caps TenzzaDB's active + cached VRAM footprint to this fraction of *live free + own reclaimable* VRAM while always preserving `min(10% total_vram, 1 GiB)` headroom for sibling PyTorch/vLLM processes (`TENZZA_VRAM_HEADROOM_RATIO` env fallback). |
| `SET tenzza_remote_io_concurrency = <N>` | `8` | Per-worker `FileHandle` pool size for concurrent DuckDB `FileSystem` Range-GETs over `s3://`, `gs://`, `https://`, `hf://`, and `DuckLake` (`FILE_FLAGS_READ \| FILE_FLAGS_PARALLEL_ACCESS`). |
| `SET tenzza_remote_cache_dir = '<path>'` | `${XDG_CACHE_HOME:-~/.cache}/tenzza/remote_cache` | Multi-process-safe (`flock()` + atomic rename) NVMe compressed-chunk cache directory. Only strongly validated remote responses (`ETag` or `Last-Modified` + `Content-Length`) are cached to disk. |
| `SET tenzza_remote_cache_max_bytes = <bytes>` | `4294967296` (4 GiB) | Hard `flock()`-coordinated LRU disk cap for the remote compressed chunk cache (`0` disables disk caching completely). |

*Wave B planned settings*: `tenzza_filter_cache_mb` (default `512`, L2 async-safe `FilterBitmapCache` cap) and `tenzza_temp_relay` (default `true`, L3 `ClientContextState` `TEMP TABLE` VRAM relay).

### Active Table & Copy Functions

- **Observability & Governance**: `tenzza_status()` (26-col), `tenzza_storage_stats()` (9-col), `tenzza_admission_stats()` (8-col), `tenzza_reclaim([target_mb])` *(Wave A)*, `tenzza_warmup()` (explicit opt-in runtime pre-warm), `tenzza_plan_json(sql [, enable_optimizer := true])`.
- **VRAM Pinning**: `CALL tenzza_pin(table_name [, col_list])`, `CALL tenzza_unpin(table_name [, col_list])` (`<= 80%` VRAM store budget, automatically invalidated on DML).
- **Storage & Export**: `read_vortex(path)`, `COPY ... TO '...' (FORMAT tenzza|tzdb)`, allowlisted GPU `COPY ... TO '*.parquet' (FORMAT PARQUET, COMPRESSION ZSTD|LZ4|SNAPPY|UNCOMPRESSED)` *(Wave A — fails closed to DuckDB CPU on unsupported options/modes such as `PARTITION_BY`, `PER_THREAD_OUTPUT`, `FILE_SIZE_BYTES`, `RETURN_STATS`, or encryption)*, and `.tzdb` helpers (`tenzza_scan_tzdb`, `tenzza_write_tzdb`, `tenzza_append_tzdb`, `tenzza_tzdb_info`, `tenzza_tzdb_substream_stats`).

---

## Execution Modes & Fallback Semantics

| Mode | Owner | Behavior |
|---|---|---|
| `auto` *(default)* | TenzzaDB or DuckDB | Lowers whole-query supported SQL to GPU; for complex queries declined by whole-query lowering, unified bottom-up `FragmentPushdown` offloads eligible leaf sources and streaming GPU operators; on unsupported shapes, tiny tables (`< tenzza_min_gpu_rows`, Wave A), missing GPU/library, or VRAM pressure, falls back silently to DuckDB CPU (`selected_engine="duckdb"`, `kernel_tier="duckdb_fallback"`, `0` stderr noise). |
| `gpu` | TenzzaDB (GPU) | Enforces strict GPU execution on CUDA / AMD ROCm / Apple Silicon Metal 4; never silently downgrades to CPU. |
| `duckdb` | DuckDB CPU | Runs unmodified DuckDB CPU execution (independent baseline and correctness oracle). |

---

## Representative Failure & Recovery States

| Scenario | Exit Code | Observable Output & Recovery Guidance |
|---|---:|---|
| Missing `tenzza.duckdb_extension` | `1` | Prints attempted extension path(s) and recovery command (`INSTALL tenzza ...`, `make build`, or `TENZZA_EXTENSION_PATH`). |
| No GPU or missing `libtenzza_engine.{so,dylib}` under `--mode auto` vs `--mode gpu` | `0` (`auto`) / `1` (`gpu`) | `auto` falls back silently to DuckDB CPU (`tenzza_status()` reports `NO_GPU_DEVICE` or `MISSING_ENGINE_LIBRARY` with remediation); `gpu` / `--require-native` exits `1` with explicit install/device instructions. |
| `--require-native` on unsupported SQL pattern | `1` | Exits `1` with zero `stdout` rows, printing `support_code` and `support_message` with recovery hint (`SET tenzza_execution_mode='auto'`). |
| Unknown or ineligible `TENZZA_FORCE_VARIANT` | `1` | Fails closed with `UNSUPPORTED_OPERATION`. |
| External PyTorch/vLLM VRAM spike or OOM (`--mode auto` vs `--mode gpu`) | `0` (`auto`) / `1` (`gpu`) | Drains all idle pools + evicts unpinned LRU cache and retries with halved morsels; if budget remains exceeded, `auto` falls back cleanly to DuckDB CPU (`0` VRAM leak, `0` sibling OOM), while `gpu` / `--require-native` raises `OutOfMemoryException`. |
| Remote S3/GCS/HF auth failure (`401`/`403`) or timeout *(Wave A)* | `1` | Propagates DuckDB `httpfs`/`FileSystem` exception verbatim; cleans partial temp files atomically; never caches failed or unvalidated responses. |
| Query cancellation (`con.interrupt()` / `Ctrl+C` / HTTP timeout) | `InterruptException` / HTTP `408` | Aborts GPU execution cleanly with `0` VRAM leak; subsequent queries continue unaffected. |

---

## White-Box Observability: 26-Column `tenzza_status()` & 9-Column `tenzza_storage_stats()`

Both functions are strictly **read-only / observer-safe**: calling either repeatedly never triggers `dlopen` when lazy-unloaded, never creates a GPU context, never increments `captured_plans`, `native_query_executions`, or `cpu_fallback_executions`, and never overwrites `last_plan_json` or `selected_engine`.

### 1. 26-Column `tenzza_status()` (`tenzza.status(con)`)

Before the first GPU-eligible query triggers `dlopen`, Wave A `tenzza_status()` performs a `< 0.05 ms` observer-safe OS device presence + engine-library probe and reports one of three crisp pre-load states in `support_code` / `support_message`:
- **`LAZY_READY`**: GPU device and `libtenzza_engine.{so,dylib}` are present; GPU runtime remains unloaded (`engine_loaded = false`, `0 B` VRAM) until a GPU-eligible query runs.
- **`MISSING_ENGINE_LIBRARY`**: A GPU device is present, but `libtenzza_engine.{so,dylib}` was not found in candidate paths (`support_message` prints exact `pip install tenzza` / `INSTALL tenzza FROM 'https://ext.tenzzadb.io'` / `make build` remediation).
- **`NO_GPU_DEVICE`**: No visible CUDA, ROCm, or Metal GPU device detected (`auto` mode runs transparently on DuckDB CPU).

| Idx | Column | SQL Type | Meaning |
|---:|---|---|---|
| `0` | `extension_version` | `VARCHAR` | TenzzaDB / DuckDB library version string |
| `1` | `execution_mode` | `VARCHAR` | Active `tenzza_execution_mode` (`auto`, `duckdb`, `gpu`) |
| `2` | `required` | `BOOLEAN` | Active `tenzza_required` setting |
| `3` | `device` | `VARCHAR` | Normalized `tenzza_device` (`auto`, `cpu`, `gpu`, `cuda:N`, `gpu:N`, `metal:N`) |
| `4` | `engine_loaded` | `BOOLEAN` | `true` iff `libtenzza_engine.{so,dylib}` is loaded |
| `5` | `gpu_available` | `BOOLEAN` | `true` iff active GPU probe succeeded |
| `6` | `gpu_device_count` | `UINTEGER` | Visible GPU count (`0` if CPU-only) |
| `7` | `active_cpu_threads` | `UINTEGER` | Current DuckDB `maximum_threads` |
| `8` | `max_cpu_cores` | `UINTEGER` | Dynamic host cores (`hardware_concurrency()`, respecting `TENZZA_MAX_CPU_THREADS`) |
| `9` | `native_query_executions` | `UBIGINT` | Cumulative native GPU executions |
| `10` | `cpu_fallback_executions` | `UBIGINT` | Cumulative CPU fallback executions |
| `11` | `native_physical_children` | `UBIGINT` | Physical DuckDB child operators handed off |
| `12` | `selected_engine` | `VARCHAR` | `"tenzza"` or `"duckdb"` |
| `13` | `physical_variant` | `VARCHAR` | Selected `KernelRegistry` physical variant (e.g. `agg.l2_radix`, `gpu_fragment`) |
| `14` | `kernel_tier` | `VARCHAR` | Executed tier (`tier1`, `tier2`, `tilelang`, `jit`, `duckdb_fallback`, `none`) |
| `15` | `operator_family` | `VARCHAR` | Executed operator family |
| `16` | `support_code` | `VARCHAR` | Support / observer classification (`SUPPORTED`, `LAZY_READY`, `MISSING_ENGINE_LIBRARY`, `NO_GPU_DEVICE`, `NATIVE_PLAN_UNAVAILABLE`, etc.) |
| `17` | `support_message` | `VARCHAR` | Human-readable support / fallback / install remediation diagnostic |
| `18` | `expression_fusion_policy` | `VARCHAR` | Active `tenzza_expression_fusion` policy (`auto`, `on`, `off`) |
| `19` | `expression_fusion_selected` | `BOOLEAN` | `true` iff expression fusion was selected on last query |
| `20` | `captured_plans` | `UBIGINT` | Optimizer-captured plan count |
| `21` | `last_plan_json` | `VARCHAR` | Serialized plan JSON from `PlanJsonSerializer` |
| `22` | `native_scan_time_ns` | `UBIGINT` | Last native scan nanoseconds |
| `23` | `native_append_time_ns` | `UBIGINT` | Last native append nanoseconds |
| `24` | `native_compute_time_ns` | `UBIGINT` | Last native compute nanoseconds |
| `25` | `last_error` | `VARCHAR` | Last error message |

### 2. Race-Free 9-Column `tenzza_storage_stats()` (`tenzza.storage_stats(con)`)

`rg_pruned`, `rg_loaded`, `col_layout`, `compressed_segs_loaded`, `rg_scan_fallback_count`, `eviction_count`, `resident_bytes`, `storage_backend` (`duckdb`/`parquet`/`vortex`/`tzdb`; Wave A adds `ducklake`/`iceberg`), and `io_transport` (`gds`/`io_uring`/`pread`; Wave A adds `duckdb_fs`).

---

## Environment Variables (`TENZZA_*`)

- **Discovery & Runtime**: `TENZZA_ENGINE_LIBRARY`, `TENZZA_EXTENSION_PATH`, `TENZZA_DEVICE`, `TENZZA_PROFILE`, `TENZZA_MAX_CPU_THREADS`, `TENZZA_IO_TRANSPORT`, `TENZZA_PROJECT_ROOT`, `TENZZA_DATA_DIR`, `TENZZA_PYTHON`.
- **VRAM & Good-GPU-Citizen Governance**: `TENZZA_IDLE_TRIM_MS` *(Wave A)*, `TENZZA_VRAM_HEADROOM_RATIO` *(Wave A)*, `TENZZA_GPU_STORE_BUDGET_BYTES`, `TENZZA_GPU_PIN_BUDGET_BYTES`, `TENZZA_GPU_VRAM_LIMIT_MB`, `TENZZA_GPU_EXEC_SLOTS`, `TENZZA_NATIVE_GROUPED_MAX_GROUPS`, `BENCH_TENZZA_EAGER_WARMUP` (opt-in benchmark pre-warm only).
- **Diagnostics & Testing**: `TENZZA_FORCE_VARIANT` (Level-1 oracle forcing), `TENZZA_DISABLE_SPECIALIZATIONS`, `TENZZA_DIRECT_VERIFY_ALL_BLOCKS=1` (strict lock-free per-block DuckDB checksum check), `TENZZA_GPU_SUBTREE_PUSHDOWN`, `TENZZA_GPU_SUBTREE_MIN_ROWS`, `TENZZA_GPU_SUBTREE_FORCE_CPU_FALLBACK`, `TENZZA_TEST_FORCE_GPU_OOM_BYTES`, `TENZZA_LOCK_ORDER_STRICT`, `TENZZA_TEST_DEVICE`.
