# SQL Interface

Standard SQL is the only public query language in **TenzzaDB *(formerly TQEX)***. The `tqex` Python package is a thin DuckDB 1.3.0 connection driver and CLI (`tenzza` / `tqex`); it never parses SQL itself or dispatches query-ID-specific pipelines. *(Internal Python package, DuckDB extension, mode flags, environment variables, and telemetry columns retain the `tqex` prefix for compatibility.)*

The wheel is currently source-only and does not bundle `tqex_planner.duckdb_extension` or the native GPU/CPU shared libraries (`libtqex_rocm_fast.so`, `libtqex_libtorch.so`). Build them with `make setup && make build`; `tqex.connect()` automatically discovers the repository build at `duckdb_extension/build/release/extension/tqex_planner/tqex_planner.duckdb_extension`, or you can override the path with `TQEX_DUCKDB_EXTENSION` or `extension_path=`.

On AMD ROCm systems, PyTorch names HIP devices `cuda:N` (e.g., `--device cuda:0`). See [2026-11-18 ROCm execution notes](benchmarks/2026-11-18-clickbench-rocm-first-execution.md) and [Troubleshooting](troubleshooting.md#amd-rocm-hip-builds) for ROCm build details.

---

## CLI (`tenzza sql`, `tqex sql` & `python -m tqex sql`)

`make setup` installs both editable console entrypoints at `.venv/bin/tenzza` and `.venv/bin/tqex` (via `[project.scripts]` `tenzza = "tqex.cli:main"` and `tqex = "tqex.cli:main"` in `pyproject.toml`). `.venv/bin/tenzza sql`, `.venv/bin/tqex sql`, and `.venv/bin/python -m tqex sql` execute the identical CLI.

Run an inline query on GPU and inspect white-box telemetry:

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

Output formats are `table` (default), `csv`, and `json` on `stdout`. `--show-status` prints the 72-column JSON status snapshot to `stderr` so `stdout` stays clean and parseable.

### Consequential Defaults

| Flag / Argument | Default | Effect & Important Semantics |
|---|---|---|
| `--database` / `database` | `:memory:` | Target DuckDB file or in-memory database. |
| `--mode` / `mode` | `auto` | Whole-query engine selection: `auto`, `tqex-gpu`, `tqex-hybrid`, or `duckdb`. |
| `--device` / `device` | `auto` | Target device: `auto`, `cpu`, or `cuda:N` (covers both NVIDIA CUDA and AMD ROCm HIP). |
| `--cpu-threads` / `cpu_threads` | `8` | Per-connection DuckDB thread cap and LibTorch intra-op thread refresh (`1..8`; values outside `1..8` are rejected). |
| `--memory-limit` / `memory_limit` | `6GB` | Per-connection DuckDB memory limit (`<positive int>(KB\|MB\|GB\|TB)`). |
| `--temp-directory` / `temp_directory` | `None` | Optional explicit DuckDB disk spill directory. |
| `--read-only` / `read_only` | `False` | **Important**: Passing `--read-only` (`read_only=True`) on a checkpointed DuckDB database enables **persistent GPU column-store residency** (`COL_FIXED` + 64K-row ZoneMaps, `COL_VARCHAR_DICT`, raw GPU FSST) and read-only storage fast paths (`storage_minmax`, `storage_pruned_empty`) across queries. Writable connections (`read_only=False`) bypass persistent VRAM caching to prevent stale reads after DML writes. |
| `--require-native` / `require_native` | `False` | Sets `tqex_required=true`; unsupported SQL fails closed with exit code `1` instead of falling back to DuckDB. |
| `--fusion` / `fusion` | `auto` | Fixed-width CPU expression fusion policy: `off`, `auto`, or `required`. |
| `--extension` / `extension_path` | `None` | Explicit path to `tqex_planner.duckdb_extension` (overrides `TQEX_DUCKDB_EXTENSION` and repo discovery). |
| `--format` | `table` | `stdout` result rendering: `table`, `csv`, or `json`. |
| `--show-status` | `False` | Emit the `tqex_hook_status()` JSON snapshot to `stderr`. |

---

## Python API (`tqex.connect`)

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
    print(status["kernel_tier"], status["operator_family"])
```

`tqex.connect()` promotes the loaded Python `duckdb` wheel symbols with `RTLD_GLOBAL` on Linux (so the C++ extension shares the exact DuckDB built-in function registry rather than linking a duplicate copy), loads `tqex_planner.duckdb_extension`, and configures connection-local settings (`tqex_execution_mode`, `tqex_device`, `tqex_required`, `tqex_expression_fusion`).

---

## Execution Modes & Fallback Semantics

| Mode | Owner | Behavior |
|---|---|---|
| `auto` | TenzzaDB or DuckDB | Lowers whole-query supported SQL to childless `PhysicalTqexExecution` (`fused` or `tcr_pipeline`); for complex queries declined by whole-query lowering (CTEs, Windows, `UNION ALL`, `INTERSECT`, `JOIN`, `HAVING`), offloads eligible `>= 100K`-row read-only leaf aggregations/Top-N onto GPU via childless `PhysicalTqexSubtree` (`subtree_grouped_fixed_multi_agg`, fail-safe CPU fallback), otherwise runs untouched on DuckDB CPU (`duckdb_fallback`). |
| `tqex-gpu` | TenzzaDB (GPU) | Enforces strict whole-query ownership on CUDA / AMD ROCm (`cuda:N`, childless `PhysicalTqexExecution`); never silently downgrades to CPU. |
| `tqex-hybrid` | TenzzaDB (GPU or CPU) | Runs a complete childless whole-query native plan on the selected GPU or CPU backend (`--device cpu` or `--device cuda:N`). |
| `duckdb` | DuckDB 1.3.0 | Runs the untouched DuckDB CPU plan (independent baseline and correctness oracle). |

Whole-query native plans never splice DuckDB physical children underneath `PhysicalTqexExecution` (`native_physical_children == 0`); `--mode auto` leaf GPU subtree pushdown (`PhysicalTqexSubtree`) is itself childless and strictly disabled under `tqex-gpu`, `tqex-hybrid`, and `--require-native`.

---

## Representative CLI Failure & Recovery States

The CLI renders concise, actionable errors on `stderr` without raw Python tracebacks:

| Scenario | Exit Code | Observable Output & Recovery Guidance |
|---|---:|---|
| Missing `tqex_planner.duckdb_extension` | `1` | Prints the attempted extension path(s) and recovery command: `Build it with make build (or make -C duckdb_extension), or set TQEX_DUCKDB_EXTENSION to an existing build.` |
| `--mode tqex-gpu` on CPU-only host / `--device cpu` / unavailable GPU | `1` | Reports the unavailable GPU device and suggests `--mode tqex-hybrid --device cpu` for native CPU execution or `--mode auto` to allow DuckDB fallback. |
| `--require-native` on unsupported SQL pattern | `1` | Exits `1` with zero `stdout` rows, printing `NATIVE_PLAN_UNAVAILABLE` and the exact support reason (e.g., `UNSUPPORTED_EXPRESSION`), with zero silent fallback. |
| `--mode auto` on unsupported SQL pattern | `0` | Emits valid query rows on `stdout`; `--show-status` reports `"selected_engine": "duckdb"`, `"kernel_tier": "duckdb_fallback"`, `"operator_family": "duckdb"`. |

---

## White-Box Observability: 72-Column `tqex_hook_status()`

`connection.status()` (and `--show-status`) reads `SELECT * FROM tqex_hook_status()`, returning a 72-column snapshot without mutating execution telemetry:

```json
{
  "requested_mode": "tqex-gpu",
  "selected_engine": "tqex",
  "support_code": "SUPPORTED",
  "kernel_tier": "fused",
  "operator_family": "filtered_string_contains_grouped_agg",
  "native_physical_children": 0,
  "cpu_fallback_executions": 0
}
```

Key fields include:

- **Execution tier & operator identity (columns 70–71)**:
  - `kernel_tier`: `"fused"` (AOT TileLang / resident GPU column store / streaming GPU or storage fast path / `--mode auto` `PhysicalTqexSubtree` leaf pushdown), `"tcr_pipeline"` (composable TCR/ATen operator or stage graph), `"duckdb_fallback"` (DuckDB CPU or `subtree_cpu_fallback`), or `"none"` (pre-execution or `PREPARE`-only).
  - `operator_family`: exact general SQL operator family name (e.g., `ungrouped_fixed_aggregate`, `grouped_fixed_count_topn`, `filtered_string_contains_grouped_agg`, `filtered_order_topn`, `subtree_grouped_fixed_multi_agg`, `tcr_stage_graph`, `duckdb`, or `""` when `"none"`). See the [Operator Support Matrix](operator-support-matrix.md) for every possible value.
- **Whole-query ownership & support diagnostics**: `requested_mode`, `selected_engine`, `support_code`, `support_message`, `support_plan_path`, `native_physical_children`, `native_query_plans`, `native_query_executions`, `cpu_fallback_executions`, `last_error`, `last_native_error`.
- **Resource & timing telemetry**: `max_cpu_cores` (8), `native_scan_time_ns`, `native_append_time_ns`, `native_compute_time_ns`, `expression_fusion_policy`, `expression_fusion_selected`.
- **Residency & replay cache counters**: `stage_scan_cache_*`, `joined_result_cache_*`, `aggregate_batch_cache_*`, `lex_dictionary_cache_*`, `column_page_cache_*`, and `cuda_graph_*`.

**Telemetry invariants**:
- Calling `connection.status()` repeatedly returns identical snapshots (zero self-wipe).
- Interleaving `PREPARE` and `EXECUTE` across TenzzaDB-native and DuckDB-fallback statements updates `selected_engine`, `kernel_tier`, and `operator_family` cleanly on every `EXECUTE` with zero stale-state bleed-over.

---

## Out-of-Box Full-Scale Capacity Defaults (`"tuned": "no"`)

All 10 native admission/reservation ceilings default to full-scale values so 100M-row queries run out-of-the-box with **zero** custom `TQEX_*` tuning environment variables. All ceilings are virtual admission limits (never eagerly allocated RAM) and remain overridable via environment variables:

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

Set `TQEX_GPU_COLUMN_STORE=0` only when explicitly benchmarking or debugging without persistent VRAM column residency; for `--mode auto` leaf GPU subtree pushdown, optional controls are `TQEX_GPU_SUBTREE_PUSHDOWN=0` (disable) and `TQEX_GPU_SUBTREE_MIN_ROWS` (default `100000`).
