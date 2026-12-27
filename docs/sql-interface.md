# SQL Interface

Standard SQL is the only public query language in **TenzzaDB**. The **`tenzza`** Python package (`python/tenzza/`, zero external Python tensor runtime dependencies) hooks directly into standard `duckdb.connect()` calls (`tenzza.enable()`) or attaches per connection (`tenzza.load(con)` / `tenzza.connect(...)`) returning a genuine `duckdb.DuckDBPyConnection`, alongside the `tenzza sql` CLI.

Build the pure-native GPU engine (`engine/build/libtenzza_engine.so`) and DuckDB 1.3.0 extension (`extension/build/release/extension/tenzza/tenzza.duckdb_extension`) with `make setup && make build`. `tenzza.enable()` / `tenzza.connect()` auto-discover the built artifacts via `$ORIGIN`/package paths with zero manual `LD_LIBRARY_PATH`, or you can override paths with `TENZZA_EXTENSION_PATH`, `TENZZA_ENGINE_LIBRARY`, or `extension_path=`.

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

Output formats are `table` (default), `csv`, and `json` on `stdout`. `--show-status` prints the **26-column** `tenzza_status()` JSON snapshot merged with live storage telemetry (`storage_backend`, `io_transport`, `rg_pruned`, `rg_loaded`) from **`tenzza_storage_stats()`** to `stderr`, keeping `stdout` clean and parseable.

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
| `--extension` / `extension_path` | `None` | Explicit path to `tenzza.duckdb_extension` (overrides `TENZZA_EXTENSION_PATH` and repo discovery). |
| `--format` | `table` | `stdout` result rendering: `table`, `csv`, or `json`. |
| `--show-status` | `False` | Emit 26-column `tenzza_status()` merged with `tenzza_storage_stats()` fields to `stderr`. |

---

## Python API (`import tenzza`)

Keep using standard `import duckdb` and `duckdb.connect(...)`:

```python
import duckdb
import tenzza

tenzza.enable(mode="auto", device="auto")  # call tenzza.disable() to restore stock duckdb

with duckdb.connect("analytics.duckdb", read_only=True) as con:
    # con is a genuine duckdb.DuckDBPyConnection
    tenzza.pin(con, "events", columns=["region_id", "amount"])
    rows = con.execute(
        "SELECT region_id, COUNT(*) AS cnt FROM events GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
    ).fetchall()
    status = tenzza.status(con)          # 26-column dict, selected_engine="tenzza"
    storage = tenzza.storage_stats(con)  # 9-column dict
    tenzza.unpin(con, "events")
```

For per-connection attach without patching global `duckdb.connect`, use `tenzza.load(con, mode="auto", device="auto")` or `tenzza.connect("analytics.duckdb", mode="gpu", device="auto", read_only=True)` (both return a genuine `duckdb.DuckDBPyConnection`).

### SQL Functions & Extension Settings

- **Extension Settings (4 active settings)**:
  - `tenzza_execution_mode`: `'auto'` (default) | `'gpu'` | `'duckdb'`
  - `tenzza_required`: `false` (default) | `true`
  - `tenzza_device`: `'auto'` (default) | `'cpu'` | `'gpu'` | `'cuda:N'` | `'gpu:N'`
  - `tenzza_expression_fusion`: `'auto'` (default) | `'on'` | `'off'`
- **SQL Table & Copy Functions**:
  - `tenzza_status()` — read-only 26-column execution telemetry
  - `tenzza_storage_stats()` — read-only 9-column storage & VRAM cache telemetry
  - `tenzza_warmup()` — idempotent zero-table-scan GPU runtime pre-warm
  - `CALL tenzza_pin(table_name [, col_list])` / `CALL tenzza_unpin(table_name [, col_list])` — explicit VRAM pinning (`<= 80%` VRAM store budget, auto-invalidated on DML)
  - `tenzza_scan_tzdb(path)`, `tenzza_write_tzdb(tzdb_path, table_name, source_sql [, outer_codec])`, `tenzza_append_tzdb(tzdb_path, source_sql [, outer_codec])`, `tenzza_tzdb_info(tzdb_path)`, `tenzza_tzdb_substream_stats(tzdb_path, col_name)`
  - `tenzza_plan_json(sql [, enable_optimizer := true])`
  - `read_vortex(path)`
  - `COPY ... TO '...' (FORMAT tenzza|tzdb)`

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

## White-Box Observability: 26-Column `tenzza_status()` & 9-Column `tenzza_storage_stats()`

Both functions are strictly **read-only / non-mutating**: calling either repeatedly never increments `captured_plans`, `native_query_executions`, or `cpu_fallback_executions`, and never overwrites `last_plan_json` or `selected_engine`.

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
| `14` | `kernel_tier` | `VARCHAR` | Executed tier (`tier1`, `tier2`, `tilelang`, `duckdb_fallback`, `none`) |
| `15` | `operator_family` | `VARCHAR` | Executed operator family |
| `16` | `support_code` | `VARCHAR` | Support classification (`SUPPORTED`, `NATIVE_PLAN_UNAVAILABLE`, etc.) |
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

---

## Environment Variables (`TENZZA_*`)

- **Discovery & Runtime**: `TENZZA_ENGINE_LIBRARY`, `TENZZA_EXTENSION_PATH`, `TENZZA_DEVICE`, `TENZZA_PROFILE`, `TENZZA_MAX_CPU_THREADS`, `TENZZA_IO_TRANSPORT`, `TENZZA_PROJECT_ROOT`, `TENZZA_DATA_DIR`, `TENZZA_PYTHON`.
- **VRAM & Concurrency**: `TENZZA_GPU_STORE_BUDGET_BYTES`, `TENZZA_GPU_PIN_BUDGET_BYTES`, `TENZZA_GPU_VRAM_LIMIT_MB`, `TENZZA_GPU_EXEC_SLOTS`, `TENZZA_NATIVE_GROUPED_MAX_GROUPS`.
- **Diagnostics & Testing**: `TENZZA_FORCE_VARIANT` (Level-1 oracle forcing), `TENZZA_DIRECT_VERIFY_ALL_BLOCKS=1` (strict lock-free per-block DuckDB checksum check), `TENZZA_GPU_SUBTREE_PUSHDOWN`, `TENZZA_GPU_SUBTREE_MIN_ROWS`, `TENZZA_GPU_SUBTREE_FORCE_CPU_FALLBACK`, `TENZZA_TEST_FORCE_GPU_OOM_BYTES`, `TENZZA_LOCK_ORDER_STRICT`, `TENZZA_TEST_DEVICE`.
