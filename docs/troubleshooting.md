# Troubleshooting

Troubleshooting guide for **TenzzaDB *(formerly TQEX)***. *(Internal package, DuckDB extension, and environment variable names retain the `tqex` prefix.)*

## TQEX DuckDB extension is missing

TenzzaDB is distributed as a source-only package (`tqex`) and does not bundle `tqex_planner.duckdb_extension` or the native GPU/CPU libraries. If you see:

```text
TQEX DuckDB extension (tqex_planner.duckdb_extension) is missing.
```

Build both native layers from the repository root:

```bash
make setup
make build
# Or rebuild just the DuckDB extension:
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
```

The build writes `duckdb_extension/build/release/extension/tqex_planner/tqex_planner.duckdb_extension`. If you run `tenzza` / `tqex` from outside the repository checkout, either use the editable install created by `make setup` or set `TQEX_DUCKDB_EXTENSION=/path/to/tqex_planner.duckdb_extension`.

---

## DuckDB extension build fails (`third_party/` missing or ABI mismatch)

`make setup` clones the exact pinned DuckDB v1.3.0 sources into `third_party/duckdb` and `third_party/extension-ci-tools`. If either directory is missing or out of sync:

```bash
make setup
make build
```

Or clone them manually at tag `v1.3.0`:

```bash
git clone --depth 1 --branch v1.3.0 https://github.com/duckdb/duckdb.git third_party/duckdb
git clone --depth 1 --branch v1.3.0 https://github.com/duckdb/extension-ci-tools.git third_party/extension-ci-tools
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
```

The extension is built strictly against `duckdb==1.3.0` and resolves DuckDB symbols from the host Python wheel (`RTLD_GLOBAL` on Linux). Mixing a different `duckdb` Python package version will cause ABI/symbol errors.

---

## CUDA SM architecture auto-detection & `CUDA_ARCH_LIST`

`native/Makefile` and `native/CMakeLists.txt` automatically detect the active GPU compute capability via `torch.cuda.get_device_capability(0)` (falling back to `nvidia-smi --query-gpu=compute_cap`, and to multi-arch `75;80;86;89;90` if no GPU is attached at build time).

- **Cross-compiling or building for a specific GPU** (e.g., A100 SM 8.0, RTX 4090 SM 8.9, H100 SM 9.0, T4 SM 7.5):

```bash
make build CUDA_ARCH_LIST=8.0
# Or multiple architectures:
make -C native CUDA_ARCH_LIST="8.0;8.9;9.0"
```

- **CPU-only build (skipping CUDA kernels)**:

```bash
make setup CPU=1
make -C native CUDA_ARCH_LIST=""
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
```

- **Stale CMake cache after switching GPU or PyTorch wheel**: run `make clean && make build`.

---

## AMD ROCm HIP builds

On Linux with ROCm-enabled PyTorch and the HIP toolchain (CMake 3.21+), `make -C native` automatically enables `TQEX_ROCM_STRING_KERNELS=ON` and builds both `libtqex_rocm_fast.so` (zero LibTorch) and `libtqex_libtorch.so` inside `native/build/`.

- PyTorch on ROCm still addresses AMD GPUs as `cuda:0` (`--device cuda:0`).
- To disable query-local GPU kernels for an A/B reference build, pass `TQEX_ROCM_STRING_KERNELS=OFF` to `make -C native`. A subsequent ordinary `make -C native` re-enables them automatically.
- Before committing any `.hip` or GPU header changes, run `.venv/bin/python scripts/ci/check_rocm_portability.py` (included in `make lint`).

---

## `--mode tqex-gpu` fails on CPU-only host or unavailable GPU

`--mode tqex-gpu` never silently downgrades to CPU. If no CUDA/ROCm GPU is visible (`CUDA_VISIBLE_DEVICES=""`, invalid `--device cuda:99`, or CPU-only wheel), `tenzza sql` / `tqex sql` exits with code `1` and suggests:

- Native CPU execution: `--mode tqex-hybrid --device cpu`
- Automatic whole-query engine selection with DuckDB fallback: `--mode auto`

Verify GPU visibility before running GPU workloads:

```bash
nvidia-smi
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)"
```

---

## `NATIVE_PLAN_UNAVAILABLE` under `--require-native`

When `--require-native` is set, any SQL shape without a complete native lowering (for example, window functions, recursive CTEs, or unbounded `ORDER BY` without `LIMIT`) fails closed at prepare time instead of falling back. Inspect the exact support reason and path:

```sql
SELECT requested_mode, selected_engine, support_code, support_message, support_plan_path, kernel_tier, operator_family
FROM tqex_hook_status();
```

Use `--mode auto` (without `--require-native`) to allow unsupported queries to fall back cleanly to DuckDB 1.3.0 (`kernel_tier = "duckdb_fallback"`), or consult [docs/operator-support-matrix.md](operator-support-matrix.md) to check supported shapes.

---

## Persistent GPU column store not activating (`--read-only` residency)

Persistent GPU column-store residency (`COL_FIXED`, `COL_VARCHAR_DICT`, `COL_VARCHAR_COMP`, 64K-row ZoneMaps) and storage metadata fast paths (`storage_minmax`, `storage_pruned_empty`) activate **only on `--read-only` checkpointed DuckDB tables**.

If repeated GPU queries on your database run in `tcr_pipeline` instead of `fused`:

1. Run `CHECKPOINT;` once after loading data into the `.duckdb` file so row groups are persisted to disk.
2. Open the database with `--read-only` (`tqex.connect(db, mode="tqex-gpu", device="cuda:0", read_only=True)`).
3. Verify `TQEX_GPU_COLUMN_STORE` is not set to `0`.
4. Confirm with `--show-status` that `kernel_tier` reports `"fused"` and `operator_family` matches the expected entry in [docs/operator-support-matrix.md](operator-support-matrix.md).

---

## DuckDB CPU thread cap, memory limit & spill directory

- `--cpu-threads` accepts `1..8` (default `8`). Values outside `1..8` are rejected before opening DuckDB.
- `--memory-limit` defaults to `6GB` (format `<positive int>(KB|MB|GB|TB)`, e.g., `--memory-limit 16GB`). For large analytical queries or concurrent fallback workloads, pass a larger `--memory-limit` together with `--temp-directory /tmp/tqex-spill`.
- DuckDB disallows two simultaneous connections with different thread configurations to the same database file in the same process; close any oracle/loader connection before opening `tqex.connect()` on the same file.

---

## WSL2 GPU bridge errors

Errors such as `dxgkio_create_allocation`, `WSL Relay: write failed`, `GPU access blocked by the operating system`, or sudden `Out of memory: Killed process` usually indicate a Windows/WSL GPU bridge or host RAM issue. From Windows PowerShell:

```powershell
wsl --shutdown
wsl --update
```

Re-enter WSL and run a minimal probe before launching large workloads:

```bash
nvidia-smi
.venv/bin/python -c "import torch; x = torch.arange(1024, device='cuda:0'); print((x * x).sum().item())"
```
