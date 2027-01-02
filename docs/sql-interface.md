# SQL Interface

Standard SQL is the only public query language in **TenzzaDB**. You can load TenzzaDB directly in any stock DuckDB CLI, C++, or Python session via `LOAD tenzza;` (supporting DuckDB `v1.3.0` and `v2.0.1`), or use the **`tenzza`** Python package (`python/tenzza/`, zero external Python tensor runtime dependencies) via `tenzza.enable()`, `tenzza.load(con)`, `tenzza.connect(...)`, and the `tenzza sql` CLI.

Build the pure-native GPU engine (`engine/build/libtenzza_engine.{so,dylib}`) and DuckDB extension (`extension/build/release/extension/tenzza/tenzza.duckdb_extension`) with `make setup && make build` (or single-file embedded builds via `-DTENZZA_EMBED_ENGINE=ON`). `LOAD tenzza;` and `tenzza.enable()` auto-discover the engine via `$TENZZA_ENGINE_LIBRARY`, the extension directory, the user engine cache (`~/.tenzza/engines/v1.6/<backend>/`), and repo paths with zero manual `LD_LIBRARY_PATH`.

---

## Native DuckDB `LOAD tenzza;` (Default-On Lazy Mode)

```sql
LOAD tenzza;  -- defaults to tenzza_execution_mode = 'auto', tenzza_auto_download = true

SELECT region_id, SUM(amount), COUNT(*) FROM events GROUP BY region_id;
SELECT * FROM tenzza_engine_info();
```

- **Strict lazy initialization**: `LOAD tenzza;` registers extension options and SQL functions with **zero eager `dlopen()` and zero GPU driver initialization** (opt-in eager warmup is available via `BENCH_TENZZA_EAGER_WARMUP=1`).
- **Zero-overhead non-analytical paths**: DDL/DML/admin statements, catalog queries (`pragma_*`, `duckdb_*`), scalar-only queries (`SELECT 1`), cold `PREPARE` in `auto` mode, and read-only observer functions (`tenzza_status()`, `tenzza_engine_info()`, `tenzza_storage_stats()`, `tenzza_scheduler_stats()`, `tenzza_admission_stats()`) stay strictly 0-`dlopen` on CPU.
- **First eligible analytical query & structured `support_code` diagnostics**: On the first eligible analytical query, TenzzaDB probes local sidecar libraries (or, if none exist and `tenzza_auto_download = true` with supported GPU hardware, runs a verified single-flight download). Under `tenzza_execution_mode = 'auto'`, any engine/hardware unavailability falls back cleanly to DuckDB CPU and records a structured `support_code` in `tenzza_status()`: `NO_GPU_DEVICE`, `DRIVER_UNSUPPORTED`, `ENGINE_NOT_INSTALLED`, `ENGINE_DOWNLOAD_FAILED`, or `ENGINE_ABI_MISMATCH`.

---

## Engine Discovery & Auto-Installer (`tenzza_engine_info()` & `tenzza_install_engine(...)`)

Both functions are hook-exempt in logical and physical optimizer stages. `tenzza_engine_info()` is strictly **observer-safe** (`0` `dlopen`, `0` GPU driver init, `0` network I/O).

### 1. `SELECT * FROM tenzza_engine_info()` (10 Columns)

| Idx | Column | SQL Type | Meaning |
|---:|---|---|---|
| `0` | `engine_mode` | `VARCHAR` | `"embedded"`, `"sidecar"`, or `"not_installed"` |
| `1` | `backend` | `VARCHAR` | Active or passively detected backend (`"cuda"`, `"rocm"`, `"metal"`, or `"none"`) |
| `2` | `readiness_code` | `VARCHAR` | `"UNPROBED"`, `"READY"`, `"NO_GPU_DEVICE"`, `"ENGINE_NOT_INSTALLED"`, `"ENGINE_DOWNLOAD_FAILED"`, `"ENGINE_ABI_MISMATCH"`, or `"DRIVER_UNSUPPORTED"` |
| `3` | `engine_loaded` | `BOOLEAN` | `true` iff the native engine is loaded (or embedded engine activated) |
| `4` | `engine_path` | `VARCHAR` | Loaded or locally discovered sidecar path, `"<embedded>"`, or `""` |
| `5` | `expected_abi` | `VARCHAR` | Extension expected C ABI version (`"<major>.<minor>"`, e.g. `"1.6"`) |
| `6` | `loaded_abi` | `VARCHAR` | Loaded engine C ABI version (`""` if not yet loaded) |
| `7` | `device_name` | `VARCHAR` | Cached GPU device name (empty until engine probed) |
| `8` | `total_vram_bytes` | `UBIGINT` | Cached total GPU VRAM in bytes (`0` until engine probed) |
| `9` | `install_hint` | `VARCHAR` | Actionable install or recovery hint (empty when ready or unprobed embedded) |

### 2. `CALL tenzza_install_engine(...)` (4 Named Parameters, 5 Return Columns)

```sql
CALL tenzza_install_engine();
CALL tenzza_install_engine(backend := 'cuda', force := true);
CALL tenzza_install_engine(local_path := '/path/to/libtenzza_engine.so.gz', verify_checksum := true);
```

- **Named parameters** (all optional):
  - `backend` (`VARCHAR`, default `'auto'`): `'auto'`, `'cuda'`, `'rocm'`, or `'metal'`.
  - `local_path` (`VARCHAR`, default `NULL`): local `.so`/`.dylib` or `.gz` path for strictly offline installation (zero network I/O).
  - `force` (`BOOLEAN`, default `false`): reinstall/overwrite an existing cached sidecar. If a sidecar library is already loaded in-process, TenzzaDB never calls `dlclose()` on active CUDA/HIP handles and returns `status = 'INSTALLED_RESTART_REQUIRED'` with `active_in_session = false`.
  - `verify_checksum` (`BOOLEAN`, default `true`): when `local_path` is set, verifies optional adjacent `.sha256` and 256-byte `.sig` sidecars if present. Passing `verify_checksum := false` without `local_path` raises `InvalidInputException` — remote downloads always enforce both SHA-256 and RSA-2048 signature verification.
- **Return columns**:

| Idx | Column | SQL Type | Values / Meaning |
|---:|---|---|---|
| `0` | `status` | `VARCHAR` | `"INSTALLED"`, `"ALREADY_INSTALLED"`, `"ALREADY_EMBEDDED"`, `"INSTALLED_RESTART_REQUIRED"`, or `"NO_GPU_DEVICE"` |
| `1` | `backend` | `VARCHAR` | Target backend (`"cuda"`, `"rocm"`, `"metal"`, `"embedded"`, or `""`) |
| `2` | `abi_version` | `VARCHAR` | Expected C ABI version (e.g. `"1.6"`) |
| `3` | `installed_path` | `VARCHAR` | Installed cache path, `"<embedded>"`, or `""` |
| `4` | `active_in_session` | `BOOLEAN` | `true` iff the engine is active in the current session without restart |

- **Security & Fail-Closed Guarantees**:
  - **Hardware pre-probe before network**: `ProbeGpuHardware()` checks NVIDIA CUDA >= 12.0 (`libcuda.so.1`), AMD ROCm (`libamdhip64.so` on `{gfx90a, gfx942, gfx1100}`), or Apple Silicon `arm64` strictly before any HTTP request; CPU-only hosts return `NO_GPU_DEVICE` with zero network traffic.
  - **Cryptographic verification before decompression or `dlopen()`**: remote fetches use DuckDB `HTTPUtil` (autoloading `httpfs` for `https://` when `autoload_known_extensions = true`, respecting `enable_external_access`), enforce capped byte limits (`512 MiB` compressed / `2 GiB` decompressed defaults) and `120 s` timeout, verify **both SHA-256 and a 256-byte RSA-2048 signature** over the compressed `.gz` bytes (embedded release key or `TENZZA_ENGINE_PUBKEY_PATH`), validate ELF/Mach-O magic bytes during streaming `GZipFileSystem` decompression, and commit via `O_CREAT | O_EXCL | O_NOFOLLOW`, `fsync`, and atomic `rename` under an in-process mutex + cross-process POSIX `flock` (`.install.lock`).
  - **Safe cache & override rules**: cache path resolves `$TENZZA_CACHE_DIR/engines` -> `~/.tenzza/engines` -> `$XDG_CACHE_HOME/tenzza/engines` -> UID-owned private `/tmp/tenzza-<uid>/engines` (rejecting symlinks or group/world-writable directories). Explicit `TENZZA_ENGINE_LIBRARY` fails closed without falling back to cached libraries; ABI mismatch (`tenzza_prim_abi_version() != TENZZA_ABI_VERSION`) fails closed with `ENGINE_ABI_MISMATCH`. Session auto-download failures latch per connection until cleared by `CALL tenzza_install_engine(...)`; `Ctrl-C` / `context.interrupted` cancels immediately.

---

## CLI (`tenzza sql` & `python -m tenzza sql`)

`make setup` installs the editable console entrypoint `.venv/bin/tenzza` (`tenzza = "tenzza.cli:main"`). Execution modes are `auto` (default), `gpu`, and `duckdb`.

Run an inline query on GPU over a checkpointed DuckDB database and inspect telemetry:

```bash
.venv/bin/tenzza sql \
  --database analytics.duckdb \
  --mode gpu \
  --device auto \
  --read-only \
  --require-native \
  --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

Query local Parquet or Vortex (`VTXF`) files directly via `read_parquet(...)` or `read_vortex(...)`:

```bash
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
```

Run a UTF-8 SQL file (or `--file -` for stdin) and emit machine-readable JSON:

```bash
.venv/bin/python -m tenzza sql \
  --database analytics.duckdb \
  --mode auto \
  --read-only \
  --format json \
  --show-status \
  --file query.sql
```

Output formats are `table` (default), `csv`, and `json` on `stdout`. `--show-status` prints a single JSON line to `stderr` merging the **26-column** `tenzza_status()` snapshot, the **9-column** `tenzza_storage_stats()` fields, and **9 GPU-Scheduler telemetry fields** (`scheduler_policy`, `active_scheduler`, `gpu_scheduler_waves_executed`, `gpu_scheduler_subpages_read`, `gpu_scheduler_subpages_skipped`, `gpu_scheduler_coalesced_ios`, `gpu_scheduler_spill_bytes`, `gpu_scheduler_unspill_bytes`, `gpu_scheduler_io_transport`) from **`tenzza_scheduler_stats()`**, keeping `stdout` clean and parseable. Note that `storage_backend` and `io_transport` in `--show-status` JSON come from `tenzza_storage_stats()`, whereas `gpu_scheduler_io_transport` reports the active `GpuScheduler` transport, and `kernel_tier` includes `fused` for fused/wave execution.

The CLI writes one JSON object per row in a JSON array. Repeated column names receive the first available numeric suffix while preserving all original names. For example, `amount, amount, amount_1` becomes `amount, amount_2, amount_1`. Non-finite numbers use the strings `"NaN"`, `"inf"` and `"-inf"`, including inside nested values. SQL `NULL` stays JSON `null`.

### Consequential Defaults

| Flag / Argument | Default | Effect & Semantics |
|---|---|---|
| `--database` / `--db` / `database` | `:memory:` | Target DuckDB file or in-memory database. |
| `--mode` / `mode` | `auto` | Execution mode: `auto` (GPU with clean DuckDB CPU fallback), `gpu` (strict GPU execution), or `duckdb` (stock DuckDB CPU). |
| `--device` / `device` | `auto` | Target device: `auto`, `cpu`, `gpu`, `cuda:N`, or `gpu:N` (covers NVIDIA CUDA and AMD ROCm HIP; regex `^(?:auto\|cpu\|gpu\|(?:cuda\|gpu):\d+)$`). |
| `--cpu-threads` / `cpu_threads` | Host cores (`os.cpu_count()`) | Per-connection DuckDB thread count (dynamically bounded by host CPU cores or `TENZZA_MAX_CPU_THREADS`; never hardcoded to 8). |
| `--memory-limit` / `memory_limit` | `6GB` | Per-connection DuckDB memory limit (`<positive int>(KB\|MB\|GB\|TB)`). |
| `--temp-directory` / `temp_directory` | `None` | Optional explicit DuckDB disk spill directory. |
| `--read-only` / `read_only` | `False` | Opening a checkpointed `.duckdb` file read-only enables persistent compressed GPU column-store residency (`COL_FIXED_COMP`, `COL_VARCHAR_NATIVE_COMP`) and storage pruning fast paths. |
| `--require-native` / `require_native` | `False` | Sets `tenzza_required=true`; unsupported SQL fails closed with exit code `1` instead of falling back to DuckDB. |
| `--fusion` / `fusion` | `auto` | Expression fusion policy (`tenzza_expression_fusion`): `auto`, `on`, or `off`. |
| `--scheduler` / `scheduler` | `None` (inherits `TENZZA_SCHEDULER` / `auto`) | Dual-scheduler policy (`tenzza_scheduler`): `auto`, `cpu`, or `gpu`. Omitting it preserves `TENZZA_SCHEDULER` without issuing `SET`; passing an explicit value sets `tenzza_scheduler` at `SettingScope::LOCAL`. |
| `--extension` / `extension_path` | `None` | Explicit path to `tenzza.duckdb_extension` (overrides `TENZZA_EXTENSION_PATH` and repo discovery). |
| `--format` | `table` | `stdout` result rendering: `table`, `csv`, or `json`. |
| `--show-status` | `False` | Emit JSON execution status (26-col `tenzza_status()`), storage stats (9-col `tenzza_storage_stats()`), and 9 `tenzza_scheduler_stats()` telemetry keys to `stderr`. |

---

## Python API (`import tenzza`)

Keep using standard `import duckdb` and `duckdb.connect(...)`:

```python
import duckdb
import tenzza

tenzza.enable(mode="auto", device="auto", scheduler=None)  # call tenzza.disable() to restore stock duckdb

with duckdb.connect("analytics.duckdb", read_only=True) as con:
    # con is a genuine duckdb.DuckDBPyConnection
    tenzza.pin(con, "events", columns=["region_id", "amount"])
    rows = con.execute(
        "SELECT region_id, COUNT(*) AS cnt FROM events GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
    ).fetchall()
    status = tenzza.status(con)               # 26-column TenzzaStatus dict, selected_engine="tenzza"
    storage = tenzza.storage_stats(con)       # 9-column dict
    sched = tenzza.scheduler_stats(con)       # 16-column TenzzaSchedulerStats dict (0 dlopen)
    tenzza.unpin(con, "events")
```

For per-connection attach without patching global `duckdb.connect`, use `tenzza.load(con, mode="auto", device="auto", scheduler=None)` or `tenzza.connect("analytics.duckdb", mode="gpu", device="auto", scheduler="gpu", read_only=True)` (both return a genuine `duckdb.DuckDBPyConnection`). The package exports `SCHEDULER_VALUES` (`("auto", "cpu", "gpu")`), `SCHEDULER_STATS_COLUMNS` (exact 16 column names), `TenzzaSchedulerStats`, and `tenzza.scheduler_stats(con)`. Passing `scheduler=None` (the default on `connect`, `enable`, and `load`) inherits `TENZZA_SCHEDULER` or `"auto"` without issuing `SET`; passing an invalid string raises `ValueError`.

### SQL Functions & Extension Settings

- **Extension Settings**:
  - `tenzza_execution_mode`: `'auto'` (default) | `'gpu'` | `'duckdb'`
  - `tenzza_required`: `false` (default) | `true`
  - `tenzza_device`: `'auto'` (default) | `'cpu'` | `'gpu'` | `'cuda:N'` | `'gpu:N'`
  - `tenzza_expression_fusion`: `'auto'` (default) | `'on'` | `'off'`
  - `tenzza_scheduler`: `'auto'` (default) | `'cpu'` | `'gpu'` (case-insensitive; session `SET` at `SettingScope::LOCAL` overrides `TENZZA_SCHEDULER`; invalid values throw `InvalidInputException` with clean same-session recovery; dynamically re-evaluated on every `PREPARE`/`EXECUTE`)
  - `tenzza_auto_download`: `true` (default, controlled at build time by `TENZZA_DEFAULT_AUTO_DOWNLOAD`; overridden to `false` by `TENZZA_OFFLINE=1`) | `false`
  - `tenzza_profile`: `false` (default) | `true`
  - `tenzza_morsel_rows`: `0` (default = auto) | `> 0`
  - `tenzza_disable_specializations`: `false` (default) | `true`
  - `tenzza_disable_rule`: `''` (default = all enabled) | comma-separated canonical optimizer rule names
  - `tenzza_verify_plan_invariants`: `false` (default) | `true`
- **SQL Scalar, Table & Copy Functions**:
  - `tenzza_status()` — read-only 26-column execution telemetry (untouched)
  - `tenzza_storage_stats()` — read-only 9-column storage & VRAM cache telemetry
  - `tenzza_scheduler_stats()` — read-only, observer-safe, hook-exempt 16-column dual-scheduler telemetry (0 `dlopen`)
  - `tenzza_engine_info()` — read-only, observer-safe, hook-exempt 10-column engine mode/readiness/ABI/VRAM status (0 `dlopen`, 0 network)
  - `CALL tenzza_install_engine([backend := 'auto', local_path := NULL, force := false, verify_checksum := true])` — hook-exempt explicit online/offline verified GPU engine installer (5 columns)
  - `tenzza_admission_stats()` — read-only, observer-safe 8-column GPU admission telemetry (0 `dlopen`)
  - `SELECT tenzza_warmup()` — **scalar** SQL function (not a table function) for idempotent zero-table-scan GPU runtime pre-warm
  - `CALL tenzza_pin(table_name [, ['col1', 'col2']])` / `CALL tenzza_unpin(table_name [, ['col1', 'col2']])` — explicit VRAM pinning (`col_list` is a `VARCHAR[]` list; `<= 80%` VRAM store budget, auto-invalidated on DML)
  - `tenzza_scan_tzdb(path)` — direct DuckDB/CPU table-function reader (hook-exempt; does not dispatch to GPU or `GpuScheduler`). To query `.tzdb` files on GPU / `GpuScheduler`, attach them as companion sidecars (`<db_stem>.<table_name>.tzdb` alongside a checkpointed DuckDB shell table opened `read_only=True`).
  - `tenzza_write_tzdb(tzdb_path, table_name, source_sql [, outer_codec])` (executes `source_sql` on a separate internal connection — use persistent tables or table functions like `range(...)`, not session `TEMP TABLE`s), `tenzza_append_tzdb(tzdb_path, source_sql [, outer_codec])`, `tenzza_delete_tzdb(tzdb_path, predicate_sql)`, `tenzza_compact_tzdb(tzdb_path)`, `tenzza_tzdb_info(tzdb_path)` (8 columns, column 8 `has_subpage_index`), `tenzza_tzdb_substream_stats(tzdb_path, col_name)`
  - `tenzza_plan_json(sql [, enable_optimizer := true])`
  - `read_vortex(path)`
  - `COPY ... TO 'path.tzdb' (FORMAT TENZZA [, CODEC '...'] [, SUBPAGE_INDEX true|false] [, SKIP_INDEX true|false])`

---

## Dual-Scheduler Controls & Option Interaction Matrix

`SET tenzza_scheduler = 'auto' | 'cpu' | 'gpu'` (and environment variable `TENZZA_SCHEDULER`, overridden by session-local `SET` at `SettingScope::LOCAL`) selects between TenzzaDB's warm-resident **`CpuScheduler`** (`GpuPipelineExecutor` + `GpuColumnStore`) and its GPU-driven **`GpuScheduler`** (Wave-Sliced Persistent Worker for cold/out-of-core `.tzdb` Scan+Agg, SIP Bloom Join, and tight-VRAM Spill Agg). Prepared statements (`PREPARE` / `EXECUTE`) re-evaluate the effective policy dynamically on every `EXECUTE` without stale cached routing.

| `tenzza_execution_mode` | `tenzza_device` | `tenzza_scheduler` | `tenzza_required` | Behavior |
|---|---|---|---|---|
| `duckdb` | any | any | any | Pure DuckDB CPU (Tenzza hook bypassed; `active_scheduler = 'none'`). |
| `auto` / `gpu` | `cpu` | `cpu` / `auto` | `false` / `true` | Existing CPU-device behavior; `GpuScheduler` is never invoked. |
| `auto` / `gpu` *(SQL `SET`; Python `connect(mode="gpu", device="cpu")` raises `ValueError`)* | `cpu` | `gpu` | `false` | Deterministic fallback to `CpuScheduler` / CPU device (`gpu_fallback_to_cpu_count += 1`, `last_fallback_reason = "[OWNER:AQE_RUNTIME] cpu_device_selected"`). |
| `auto` / `gpu` *(SQL `SET`)* | `cpu` | `gpu` | `true` | Existing `NATIVE_PLAN_UNAVAILABLE` fail-closed contract. |
| `auto` / `gpu` | `auto` / `gpu` / `cuda:N` | `cpu` | `false` / `true` | 100% existing **`CpuScheduler`** (`LogicalTzdbCpuSource` + `GpuPipelineExecutor` + `GpuColumnStore`); zero `GpuScheduler` sessions created. |
| `auto` / `gpu` | `auto` / `gpu` / `cuda:N` | `gpu` | `false` / `true` | Bypasses `IsSmallTzdbCpuPlanEligible` for `.tzdb` plans. Eligible `GpuScanAgg` / `GpuSipProbe` / `GpuSpillAgg` execute on **`GpuScheduler`** (`active_scheduler = 'gpu'`, `selected_engine = 'tenzza'`). Non-wave operators (`WINDOW`, `ASOF_JOIN`, `SET_OP`, in-memory non-`.tzdb` tables) route natively to **`CpuScheduler`** (`active_scheduler = 'cpu'`, **`selected_engine = 'tenzza'`, `cpu_fallback_executions = 0`**, succeeds under `tenzza_required=true` / `--require-native`, increments `gpu_fallback_to_cpu_count`, and records `[OWNER:...]` in `last_fallback_reason`). |
| `auto` / `gpu` | `auto` / `gpu` / `cuda:N` | `auto` *(default)* | `false` / `true` | **3-Way Precedence**: (1) small cold `.tzdb` plans before `libtenzza_engine.so` loads stay on `LogicalTzdbCpuSource`; (2) hot-resident or fits-in-headroom `.tzdb` columns (`cold_col_bytes <= live_store_headroom_bytes`) execute on **`CpuScheduler` + `GpuColumnStore`** (preserving `resident_bytes > 0` and hot-run throughput); (3) cold out-of-core `.tzdb` (`cold_col_bytes > live_store_headroom_bytes`) or tight-VRAM high-NDV spill automatically routes to **`GpuScheduler`** with strictly transient `DeviceChunkTable` VRAM (`0` eviction churn, `0` OOM). |

---

## `.tzdb` vNext Sub-Page Format Controls & Compatibility

- **GPU & `GpuScheduler` Querying (Companion Sidecar Attachment)**:
  - `tenzza_scan_tzdb(path)` is a direct DuckDB/CPU table-function reader (hook-exempt; it does not dispatch to GPU or `GpuScheduler`).
  - To query `.tzdb` files on GPU / `GpuScheduler`, place the `.tzdb` file as a companion sidecar (`<db_stem>.<table_name>.tzdb` alongside a checkpointed DuckDB shell table opened `read_only=True`) and query the table directly via standard SQL.
- **Writer Controls**:
  - `COPY ... TO 'path.tzdb' (FORMAT TENZZA, SUBPAGE_INDEX true|false)` explicitly enables or disables the additive 16-way Sub-Page directory (`TZDB_FOOTER_FLAG_SUBPAGE_INDEX = 16u`, 7,680 rows per sub-page, 6 `TzdbSubPageLayoutKind`s `0..5`).
  - `TENZZA_TZDB_EMIT_SUBPAGE_INDEX=0|1` sets the process-wide default for `COPY` and `tenzza_write_tzdb` when `SUBPAGE_INDEX` is not passed explicitly (unset defaults to **`true`**). `tenzza_write_tzdb` runs `source_sql` on a separate internal connection (use persistent tables or table functions such as `range(...)`, not session `TEMP TABLE`s).
  - Every row group enforces a per-RG **`<= +2%` size-inflation gate** (falling back to `TZDB_SP_LAYOUT_WHOLE_RG` when sub-page-aligned outer framing would inflate `compressed_bytes` by `> 2%`), while preserving `superblock.flags == 0` and `has_agg_stats == false`. Tiny sub-250 KiB files carry a fixed ~4 KiB footer/directory alignment floor (multi-MB files measure `< +0.01%`).
- **Inspection (`tenzza_tzdb_info(path)` — 8 Columns)**:
  - Columns: `column_name`, `logical_type`, `num_rgs`, `compressed_bytes`, `uncompressed_bytes`, `inner_codecs`, `outer_codecs`, and column 8 **`has_subpage_index` (`BOOLEAN`)**.
- **Append & Compaction Inheritance**:
  - `tenzza_append_tzdb` and `PinDeltaView` (after `tenzza_delete_tzdb`) inherit the base file's `has_subpage_index` flag (`false` stays `false` on legacy files; `true` emits sub-page metadata for appended RGs).
  - Explicit `tenzza_compact_tzdb(path)` applies `base.has_subpage_index || TzdbDefaultEmitSubPageIndex()`, allowing legacy `.tzdb` files to upgrade cleanly to vNext on compaction.
- **Backward & Forward Compatibility**:
  - **Backward compatibility (guaranteed)**: Current TenzzaDB opens and queries all legacy v1/v2 `.tzdb` files (`has_subpage_index = false`) bit-identically across `cpu`, `gpu`, and `auto` (with O(1) span slicing for uncompressed `RAW_FIXED`/`FOR_BP`/`BYTE_SPLIT` and clean `WHOLE_RG` handling for framed chunks).
  - **Forward compatibility note**: Older TenzzaDB binaries built prior to `.tzdb` vNext reject files written with `TZDB_FOOTER_FLAG_SUBPAGE_INDEX` set (`"unsupported tzdb footer flags"`). Pass `SUBPAGE_INDEX false` or `TENZZA_TZDB_EMIT_SUBPAGE_INDEX=0` when producing archives for legacy readers.

---

## Execution Modes & Fallback Semantics

| Mode | Owner | Behavior |
|---|---|---|
| `auto` *(default)* | TenzzaDB or DuckDB | Lowers whole-query supported SQL to GPU; for complex queries declined by whole-query lowering, unified bottom-up `FragmentPushdown` offloads eligible leaf sources and streaming GPU operators, otherwise executes untouched on DuckDB CPU (`selected_engine="duckdb"`, `kernel_tier="duckdb_fallback"`). |
| `gpu` | TenzzaDB (GPU) | Enforces strict GPU execution on CUDA / AMD ROCm (`libtenzza_engine.so`); never silently downgrades to CPU. |
| `duckdb` | DuckDB 1.3.0 | Runs unmodified DuckDB CPU execution (independent baseline and correctness oracle). |

---

## Representative Failure & Recovery States

| Scenario | Exit Code | Observable Output & Recovery Guidance |
|---|---:|---|
| Missing `tenzza.duckdb_extension` | `1` | Prints attempted extension path(s) and recovery command (`make build`, `make -C extension`, or set `TENZZA_EXTENSION_PATH`). |
| `--mode gpu` on CPU-only host / `--device cpu` / unavailable GPU | `1` | Reports unavailable GPU device and suggests `--mode auto` or `--mode duckdb --device cpu`. |
| `--require-native` on unsupported SQL pattern | `1` | Exits `1` with zero `stdout` rows, printing `support_code` and `support_message` with recovery hint (`SET tenzza_execution_mode='auto'`). |
| Unknown or ineligible `TENZZA_FORCE_VARIANT` | `1` | Fails closed with `UNSUPPORTED_OPERATION`. |
| GPU VRAM OOM under `--mode auto` vs `--mode gpu` | `0` (`auto`) / `1` (`gpu`) | Evicts unpinned LRU cache and retries once; if OOM persists, `auto` falls back cleanly to DuckDB CPU in-transaction (`0` VRAM leak), while `gpu` / `--require-native` raises `OutOfMemoryException`. |
| Query cancellation (`con.interrupt()` / HTTP timeout) | `InterruptException` / HTTP `408` | Aborts GPU execution cleanly with `0` VRAM leak; subsequent queries continue unaffected. |

---

## White-Box Observability: 26-Column `tenzza_status()`, 9-Column `tenzza_storage_stats()` & 16-Column `tenzza_scheduler_stats()`

All three telemetry functions are strictly **read-only / non-mutating** and exempt from the optimizer hook in both logical and physical stages: calling them repeatedly (including under `--mode gpu --require-native`) never increments `captured_plans`, `native_query_executions`, or `cpu_fallback_executions`, never overwrites `last_plan_json` or `selected_engine`, and never triggers `dlopen` of `libtenzza_engine.{so,dylib}`.

### 1. 26-Column `tenzza_status()` (`tenzza.status(con)`)

| Idx | Column | SQL Type | Meaning |
|---:|---|---|---|
| `0` | `extension_version` | `VARCHAR` | TenzzaDB / DuckDB library version string |
| `1` | `execution_mode` | `VARCHAR` | Active `tenzza_execution_mode` (`auto`, `duckdb`, `gpu`) |
| `2` | `required` | `BOOLEAN` | Active `tenzza_required` setting |
| `3` | `device` | `VARCHAR` | Normalized `tenzza_device` (`auto`, `cpu`, `gpu`, `cuda:N`, `gpu:N`) |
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
| `14` | `kernel_tier` | `VARCHAR` | Executed tier (`tier1`, `tier2`, `tilelang`, `fused`, `duckdb_fallback`, `none`) |
| `15` | `operator_family` | `VARCHAR` | Executed operator family |
| `16` | `support_code` | `VARCHAR` | Support classification (`SUPPORTED`, `NATIVE_PLAN_UNAVAILABLE`, `NO_GPU_DEVICE`, `ENGINE_NOT_INSTALLED`, `ENGINE_DOWNLOAD_FAILED`, `ENGINE_ABI_MISMATCH`, `DRIVER_UNSUPPORTED`, etc.) |
| `17` | `support_message` | `VARCHAR` | Human-readable support / fallback diagnostic |
| `18` | `expression_fusion_policy` | `VARCHAR` | Active `tenzza_expression_fusion` policy (`auto`, `on`, `off`) |
| `19` | `expression_fusion_selected` | `BOOLEAN` | `true` iff expression fusion was selected on last query |
| `20` | `captured_plans` | `UBIGINT` | Optimizer-captured plan count |
| `21` | `last_plan_json` | `VARCHAR` | Serialized plan JSON from `PlanJsonSerializer` |
| `22` | `native_scan_time_ns` | `UBIGINT` | Last native scan nanoseconds |
| `23` | `native_append_time_ns` | `UBIGINT` | Last native append nanoseconds |
| `24` | `native_compute_time_ns` | `UBIGINT` | Last native compute nanoseconds |
| `25` | `last_error` | `VARCHAR` | Last error message |

### 2. Race-Free 9-Column `tenzza_storage_stats()` (`tenzza.storage_stats(con)`)

`rg_pruned`, `rg_loaded`, `col_layout`, `compressed_segs_loaded`, `rg_scan_fallback_count`, `eviction_count`, `resident_bytes`, `storage_backend` (`duckdb`/`parquet`/`vortex`/`tzdb`), and `io_transport` (`gds`/`io_uring`/`pread`).

### 3. Per-Connection 16-Column `tenzza_scheduler_stats()` (`tenzza.scheduler_stats(con)`)

Stored per connection in `TenzzaClientContextState` (zero cross-connection data races), observer-safe, hook-exempt, and **0 `dlopen`** before engine initialization (26-column `tenzza_status()` remains untouched):

| Idx | Column | SQL Type | Scope & Initial Value |
|---:|---|---|---|
| `0` | `scheduler_policy` | `VARCHAR` | Current effective session/env policy (`"auto"`, `"cpu"`, `"gpu"`) |
| `1` | `active_scheduler` | `VARCHAR` | Last executed query's scheduler (`"none"` initially, `"cpu"`, or `"gpu"`) |
| `2` | `gpu_scheduler_available` | `BOOLEAN` | Lock-free cached availability probe (`false` before engine loads; never triggers `dlopen`) |
| `3` | `io_transport` | `VARCHAR` | Last `GpuScheduler` transport (`"none"` initially, `"io_uring"`, `"pread"`, `"gds"`, `"metal_uma"`) |
| `4` | `gpu_queries_executed` | `UBIGINT` | Connection-cumulative count of queries executed on `GpuScheduler` (`0`) |
| `5` | `cpu_queries_executed` | `UBIGINT` | Connection-cumulative count of queries executed on `CpuScheduler` (`0`) |
| `6` | `gpu_fallback_to_cpu_count` | `UBIGINT` | Connection-cumulative count of `tenzza_scheduler='gpu'` requests routed to `CpuScheduler` (`0`) |
| `7` | `last_fallback_reason` | `VARCHAR` | Last `gpu -> cpu` routing reason with `[OWNER:...]` tag (`""` initially / cleared on `gpu` hit) |
| `8` | `waves_executed` | `UBIGINT` | Last-query time-sliced wave count executed by `GpuScheduler` (`0`) |
| `9` | `subpages_read` | `UBIGINT` | Last-query sub-pages read from storage (`0`) |
| `10` | `subpages_skipped` | `UBIGINT` | Last-query zero-hit / Bloom-pruned sub-pages skipped (`0`) |
| `11` | `coalesced_ios` | `UBIGINT` | Last-query merged contiguous sub-page I/O operations (`0`) |
| `12` | `ring_wait_us` | `UBIGINT` | Last-query microseconds waiting on the mapped SQ/CQ ring (`0`) |
| `13` | `spill_bytes` | `UBIGINT` | Last-query bytes spilled via `OP_SPILL_SLAB` (`0`) |
| `14` | `unspill_bytes` | `UBIGINT` | Last-query bytes restored via `OP_UNSPILL_SLAB` (`0`) |
| `15` | `vram_pool_bytes` | `UBIGINT` | Last-query peak transient `DeviceChunkTable` VRAM slab pool leased (`0`) |

---

## Environment Variables (`TENZZA_*`)

- **Discovery, Auto-Installer, Scheduler & Runtime**: `TENZZA_ENGINE_LIBRARY`, `TENZZA_EXTENSION_PATH`, `TENZZA_CACHE_DIR`, `TENZZA_OFFLINE` (`1`/`true` disables auto-download), `TENZZA_ENGINE_REPO_URL`, `TENZZA_ENGINE_RELEASE`, `TENZZA_ENGINE_PUBKEY_PATH`, `TENZZA_DOWNLOAD_TIMEOUT_SEC`, `TENZZA_MAX_COMPRESSED_ENGINE_BYTES`, `TENZZA_MAX_DECOMPRESSED_ENGINE_BYTES`, `TENZZA_QUIET`, `BENCH_TENZZA_EAGER_WARMUP`, `TENZZA_DEVICE`, `TENZZA_SCHEDULER` (`auto`/`cpu`/`gpu`, overridden by session `SET tenzza_scheduler`), `TENZZA_TZDB_EMIT_SUBPAGE_INDEX` (`0`/`1`, default `1`), `TENZZA_PROFILE`, `TENZZA_MAX_CPU_THREADS`, `TENZZA_IO_TRANSPORT`, `TENZZA_PROJECT_ROOT`, `TENZZA_DATA_DIR`, `TENZZA_PYTHON`.
- **VRAM & Concurrency**: `TENZZA_VRAM_BUDGET_MB`, `TENZZA_GPU_STORE_BUDGET_BYTES`, `TENZZA_GPU_PIN_BUDGET_BYTES`, `TENZZA_GPU_VRAM_LIMIT_MB`, `TENZZA_GPU_EXEC_SLOTS`, `TENZZA_NATIVE_GROUPED_MAX_GROUPS`.
- **Diagnostics & Testing**: `TENZZA_FORCE_VARIANT` (Level-1 oracle forcing), `TENZZA_DIRECT_VERIFY_ALL_BLOCKS=1` (strict lock-free per-block DuckDB checksum check), `TENZZA_GPU_SUBTREE_PUSHDOWN`, `TENZZA_GPU_SUBTREE_MIN_ROWS`, `TENZZA_GPU_SUBTREE_FORCE_CPU_FALLBACK`, `TENZZA_TEST_FORCE_GPU_OOM_BYTES`, `TENZZA_LOCK_ORDER_STRICT`, `TENZZA_TEST_DEVICE`.
