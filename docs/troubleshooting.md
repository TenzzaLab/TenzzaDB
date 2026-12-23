# Troubleshooting

Troubleshooting guide for **TenzzaDB**.

## `tenzza.duckdb_extension` is missing

TenzzaDB is currently built from source (`python/tenzza/` does not bundle precompiled `.duckdb_extension` or `libtenzza_engine.so` binaries yet). Build all native layers from the repo root:

```bash
make setup
make build
# Or rebuild only the DuckDB extension:
env PATH="$PWD/.venv/bin:$PATH" GEN=ninja make -C extension
```

The build writes `extension/build/release/extension/tenzza/tenzza.duckdb_extension` and `engine/build/libtenzza_engine.so`. If running outside the checkout, use the editable install from `make setup` or set `TENZZA_EXTENSION_PATH` / `TENZZA_ENGINE_LIBRARY`.

---

## Extension build fails (`third_party/` missing or ABI mismatch)

`make setup` clones stock DuckDB `v1.3.0` into `third_party/duckdb` and `third_party/extension-ci-tools`. If either directory is missing or out of sync:

```bash
make setup
make build
```

The extension compiles strictly against `duckdb==1.3.0` (`-std=c++11`, zero patches to `third_party/duckdb`) and resolves symbols from the host DuckDB wheel (`RTLD_GLOBAL` on Linux). Mixing a different `duckdb` Python package version will cause ABI/symbol errors.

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

## Offline TileLang Codegen (`CODEGEN_PYTHON`)

The runtime `.venv` is intentionally **100% free of external Python tensor runtimes**. To run byte-exact TileLang codegen verification (`--verify-codegen`) or regenerate `engine/tilelang/generated_kernels.{hpp,cu,hip}`, point `CODEGEN_PYTHON` to an isolated virtualenv that has `tilelang` installed:

```bash
make lint REQUIRE_CODEGEN=0                                          # pure CPU AST sync in .venv
make lint REQUIRE_CODEGEN=1 CODEGEN_PYTHON=.venv-codegen/bin/python  # byte-exact 5/5 TileLang verify
```

---

## `--mode gpu` fails on CPU-only host or unavailable GPU

`--mode gpu` never silently downgrades to CPU. If no CUDA/ROCm GPU is visible (`CUDA_VISIBLE_DEVICES=""` or invalid `--device gpu:99`), `tenzza sql` exits with code `1`. Use `--mode auto` (allows DuckDB CPU fallback) or `--mode duckdb --device cpu`.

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

Switch to `SET tenzza_execution_mode='auto'; SET tenzza_required=false;` to allow clean DuckDB 1.3.0 fallback.

---

## Dynamic CPU Threads, Memory Limit & Concurrent Connections

- CPU threads default dynamically to host cores (`os.cpu_count()` / `std::thread::hardware_concurrency()`); override with `--cpu-threads` or `TENZZA_MAX_CPU_THREADS`.
- `--memory-limit` defaults to `6GB` (e.g., `--memory-limit 16GB` with `--temp-directory /tmp/tenzza-spill`).
- DuckDB disallows two simultaneous connections with different thread configurations to the same database file in the same process; close any loader/oracle connection before opening a new connection with different `threads`.

---

## WSL2 GPU bridge errors

Errors such as `dxgkio_create_allocation`, `WSL Relay: write failed`, or `GPU access blocked by the operating system` indicate a Windows/WSL GPU bridge issue. From Windows PowerShell:

```powershell
wsl --shutdown
wsl --update
```

Re-enter WSL and verify GPU visibility via `nvidia-smi` and `.venv/bin/python -c "from tenzza._probe import is_gpu_available; print(is_gpu_available())"`.
