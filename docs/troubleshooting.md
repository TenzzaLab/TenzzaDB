# Troubleshooting

Troubleshooting guide for **TenzzaDB** across Linux NVIDIA CUDA, Linux AMD ROCm, macOS Apple Silicon Metal 4, and CPU-only fallback hosts.

---

## Diagnosing Pre-Load States via Observer-Safe `tenzza_status()`

Inspecting `tenzza_status()` is strictly read-only and never triggers `dlopen` or GPU context creation when the engine is lazy-unloaded (`< 0.05 ms` observer probe in Wave A):

```sql
SELECT execution_mode, engine_loaded, gpu_available, gpu_device_count,
       selected_engine, support_code, support_message
FROM tenzza_status();
```

| `support_code` | Meaning & Recommended Action |
|---|---|
| **`LAZY_READY`** | **Healthy idle state.** A compatible GPU and `libtenzza_engine.{so,dylib}` are both present, but the GPU runtime has not been woken yet (`engine_loaded = false`, `0 B` VRAM). Metadata queries (`DESCRIBE`, `SHOW`, `duckdb_tables()`), childless DDL, and tiny tables (`< tenzza_min_gpu_rows`, default `4096`) intentionally stay on DuckDB CPU without waking the GPU. Run a larger query or `SET tenzza_min_gpu_rows = 0;` (or `SET tenzza_execution_mode = 'gpu';`) to force GPU wake. |
| **`MISSING_ENGINE_LIBRARY`** | A GPU device was detected, but `libtenzza_engine.{so,dylib}` could not be located in the candidate search paths (`$TENZZA_ENGINE_LIBRARY`, extension sibling directory, `~/.tenzza/lib/<abi_tag>/`, Python `tenzza` wheel directory, or dev `engine/build/`). Install the matching engine package (`pip install tenzza` or `INSTALL tenzza FROM 'https://ext.tenzzadb.io'` once Wave A binaries publish), build locally via `make build`, or point `TENZZA_ENGINE_LIBRARY` to the compiled library. Under `mode='auto'`, queries continue silently on DuckDB CPU. |
| **`NO_GPU_DEVICE`** | No visible NVIDIA CUDA (`/dev/nvidiactl`), AMD ROCm (`/dev/kfd`), or Apple Metal GPU was found (`CUDA_VISIBLE_DEVICES=""`, `HIP_VISIBLE_DEVICES=""`, or CPU-only host). Under `mode='auto'`, TenzzaDB silently runs stock DuckDB CPU with zero errors; under `mode='gpu'` or `--require-native`, execution fails loudly — switch to `SET tenzza_execution_mode = 'auto';` or `--mode duckdb --device cpu`. |

---

## GPU Coexistence with PyTorch / vLLM & VRAM Reclamation (`tenzza_reclaim()`)

TenzzaDB is designed to share a GPU politely with co-resident training, evaluation, or inference processes (PyTorch, vLLM, desktop Metal apps):

- **Release idle GPU pools immediately on demand** (Wave A):
  ```sql
  SELECT * FROM tenzza_reclaim();       -- trim all 6 non-store idle pools back to 0 B (observer-safe if unloaded)
  SELECT * FROM tenzza_reclaim(1024);   -- request reclaiming at least 1024 MiB (also evicts unpinned LRU store columns)
  ```
- **Tune idle auto-trim & headroom** (Wave A):
  ```sql
  SET tenzza_idle_trim_ms = 5000;          -- default 5 s; use 0 for immediate trim after every query, -1 for warm benchmarks
  SET tenzza_vram_headroom_ratio = 0.85;   -- cap active + cached footprint to 85% of live free + own reclaimable VRAM
  ```
  Interim environment equivalents: `TENZZA_IDLE_TRIM_MS` and `TENZZA_VRAM_HEADROOM_RATIO`.
- **Inspect pinned & resident VRAM**: Run `SELECT * FROM tenzza_storage_stats();` and `SELECT * FROM tenzza_admission_stats();`. If you previously called `CALL tenzza_pin(...)`, release pinned columns with `CALL tenzza_unpin('table_name');` so TenzzaDB can yield VRAM when a sibling GPU job spikes.
- **PyTorch / NumPy CPU thread pools slowed down?** In Wave A (`WA-05`), `tenzza.enable()` and `tenzza.connect()` no longer mutate process-global `OMP_NUM_THREADS` / `MKL_NUM_THREADS` and no longer impose a `6GB` default DuckDB `memory_limit`. On v2 baseline builds prior to `WA-S3`, pass explicit `memory_limit=` or `cpu_threads=` as needed.

---

## `tenzza.duckdb_extension` is missing

Until Wave A prebuilt Community Extension and PyPI binaries are published, build all native layers from the repository root:

```bash
make setup
make build
# Or rebuild only the DuckDB extension:
env PATH="$PWD/.venv/bin:$PATH" GEN=ninja make -C extension
```

The build writes `extension/build/release/extension/tenzza/tenzza.duckdb_extension` and `engine/build/libtenzza_engine.{so,dylib}`. If running outside the checkout, use the editable install from `make setup` or set `TENZZA_EXTENSION_PATH` / `TENZZA_ENGINE_LIBRARY`.

---

## Extension build fails (`third_party/` missing or ABI mismatch)

`make setup` clones stock DuckDB (`v1.3.0` on the v2 baseline; latest stable in Wave A `WA-09`) into `third_party/duckdb` and `third_party/extension-ci-tools`. If either directory is missing or out of sync:

```bash
make setup
make build
```

Because loadable C++ DuckDB extensions bind strictly to the exact DuckDB C++ ABI (zero patches to `third_party/duckdb`), your installed `duckdb` Python package or CLI version must match the exact DuckDB version the extension was compiled against (`duckdb==<exact_ver>`). Mixing mismatched `duckdb` versions causes ABI or missing-symbol errors on `LOAD`.

---

## CUDA SM architecture auto-detection & `CUDA_ARCH_LIST`

`engine/Makefile` and `engine/CMakeLists.txt` detect the local GPU natively via `nvidia-smi --query-gpu=compute_cap` / `nvcc` / `hipconfig` with **zero external Python tensor runtime dependencies**.

- **Build for a specific GPU SM** (e.g., A100 `8.0`, RTX 4090 `8.9`, H100 `9.0`, T4 `7.5`):
  ```bash
  make build CUDA_ARCH_LIST=8.9
  # Multi-architecture release fatbin:
  make build-release-fatbin
  ```
- **Stale CMake cache after switching GPU or toolkit**: run `make clean && make build`.

---

## AMD ROCm HIP builds

On Linux with an AMD ROCm HIP toolchain (`hipconfig` / `/opt/rocm`), `make -C engine` automatically configures `TENZZA_GPU_BACKEND_ROCM` and builds `engine/build/libtenzza_engine.so` linking only `hip::host` + standard system libraries (zero third-party tensor runtime dependencies).

- Address AMD GPUs with `--device auto`, `--device gpu:0`, or `--device cuda:0`.
- Before committing any `.hip` or GPU header changes, run `.venv/bin/python scripts/ci/check_rocm_portability.py` (included in `make lint`).

---

## Apple Silicon Metal 4 (`macOS arm64` / `libtenzza_engine.dylib`)

- On macOS `arm64`, `engine/cmake/backend_metal.cmake` builds `libtenzza_engine.dylib` (and in Wave A `TENZZA_EMBED_METAL_ENGINE=ON` embeds Metal 4 into a single self-contained `tenzza.duckdb_extension` for `duckdb/community-extensions`).
- **Verify zero non-system dynamic dependencies**: run `otool -L engine/build/libtenzza_engine.dylib` (or on the self-contained `.duckdb_extension`) and confirm only Apple system frameworks (`Metal`, `Foundation`, `libSystem`, `libc++`) appear.
- **Unified Memory pressure**: Metal 4 enforces `device.recommendedMaxWorkingSetSize` as its ceiling and trims cached `MTLBuffer` pools automatically on macOS memory-pressure warnings (`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` in Wave A) or via `SELECT * FROM tenzza_reclaim();`.

---

## Remote Lakehouse (`s3://`, `gs://`, `https://`, `hf://`, `DuckLake`) & NVMe Cache (Wave A)

- **Authentication (`401`/`403`) or TLS/proxy errors**: TenzzaDB does not maintain its own cloud credential stack — it inherits DuckDB's `FileSystem`, `httpfs`, and `SecretManager` (`CREATE SECRET ...`). Verify the same query succeeds under `SET tenzza_execution_mode = 'duckdb';` first.
- **Remote cache not populating on repeat runs**: By design (`WA-07`), TenzzaDB writes remote chunks to `tenzza_remote_cache_dir` **only** when the server returns a strong validator (`ETag` or `Last-Modified` + `Content-Length`). Dynamic/unvalidated endpoints bypass disk caching to prevent silent stale reads.
- **Disable or relocate disk cache**: `SET tenzza_remote_cache_max_bytes = 0;` disables NVMe caching; `SET tenzza_remote_cache_dir = '/fast/nvme/tenzza_cache';` moves the `flock()`-coordinated cache directory; `SET tenzza_remote_io_concurrency = 8;` tunes the per-worker `FileHandle` pool.
- **DuckLake query ran on CPU under `mode='auto'`**: TenzzaDB intentionally fails closed to `DUCKDB_MVCC_STREAM` when a DuckLake table uses **inlined data**, active **deletion files**, or **non-identity `field_id` schema evolution** so results remain Bit-Exact.

---

## Offline TileLang Codegen (`CODEGEN_PYTHON`)

The runtime `.venv` is intentionally **100% free of external Python tensor runtimes**. To run byte-exact TileLang codegen verification (`--verify-codegen`) or regenerate `engine/tilelang/generated_kernels.{hpp,cu,hip}`, point `CODEGEN_PYTHON` to an isolated virtualenv that has `tilelang` installed:

```bash
make lint REQUIRE_CODEGEN=0                                          # pure CPU AST sync in .venv
make lint REQUIRE_CODEGEN=1 CODEGEN_PYTHON=.venv-codegen/bin/python  # byte-exact TileLang verify
```

---

## `--mode gpu` fails on CPU-only host or unavailable GPU

`--mode gpu` never silently downgrades to CPU. If no CUDA/ROCm/Metal GPU is visible (`CUDA_VISIBLE_DEVICES=""` or invalid `--device gpu:99`), `tenzza sql` exits with code `1`. Use `--mode auto` (allows silent DuckDB CPU fallback) or `--mode duckdb --device cpu`.

Verify GPU visibility with TenzzaDB's built-in pure-native GPU probe:

```bash
nvidia-smi
.venv/bin/python -c "from tenzza._probe import gpu_device_count, is_gpu_available; print(gpu_device_count(), is_gpu_available())"
```

---

## Unsupported SQL under `--require-native`

When `--require-native` (`SET tenzza_required=true`) is set, unsupported shapes fail closed at prepare time instead of falling back. Inspect diagnostics:

```sql
SELECT execution_mode, selected_engine, support_code, support_message, kernel_tier, operator_family, physical_variant
FROM tenzza_status();
```

Switch to `SET tenzza_execution_mode='auto'; SET tenzza_required=false;` to allow clean DuckDB CPU fallback.

---

## Dynamic CPU Threads, Memory Limit & Concurrent Connections

- CPU threads default dynamically to host cores (`os.cpu_count()` / `std::thread::hardware_concurrency()`); override with `--cpu-threads` or `TENZZA_MAX_CPU_THREADS`.
- On the v2 baseline, `--memory-limit` defaults to `6GB` (override e.g. `--memory-limit 16GB` with `--temp-directory /tmp/tenzza-spill`); Wave A (`WA-05`) removes the `6GB` clamp (`memory_limit=None`) so DuckDB scales automatically to host RAM unless explicitly configured.
- DuckDB disallows two simultaneous connections with different thread configurations to the same database file in the same process; close any loader/oracle connection before opening a new connection with different `threads`.

---

## WSL2 GPU bridge errors

Errors such as `dxgkio_create_allocation`, `WSL Relay: write failed`, or `GPU access blocked by the operating system` indicate a Windows/WSL GPU bridge issue. From Windows PowerShell:

```powershell
wsl --shutdown
wsl --update
```

Re-enter WSL and verify GPU visibility via `nvidia-smi` and `.venv/bin/python -c "from tenzza._probe import is_gpu_available; print(is_gpu_available())"`.
