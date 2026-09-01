# Troubleshooting

## `NATIVE_PLAN_UNAVAILABLE`

This is expected while an operator or expression is not yet available in the complete native plan. Inspect support details:

```sql
SELECT requested_mode, selected_engine, support_code, support_message, support_plan_path
FROM tqex_hook_status();
```

Use `--mode duckdb` for the complete DuckDB baseline, or `--mode auto` during migration. Do not remove `--require-native` from correctness gates merely to hide a support gap.

## TQEX DuckDB extension is missing

The published wheel does not bundle the DuckDB extension or the native library. Build them locally, then point `TQEX_DUCKDB_EXTENSION` at the generated extension file or rely on the repo-local default search path.

The pinned build must produce `duckdb_extension/build/release/extension/tqex_planner/tqex_planner.duckdb_extension`:

```bash
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
```

The canonical generator and query source intentionally avoid downloading an ABI-mismatched extension.

## DuckDB extension does not build

Make sure both DuckDB source checkouts exist locally:

```bash
git clone --depth 1 --branch v1.3.0 https://github.com/duckdb/duckdb.git third_party/duckdb
git clone --depth 1 --branch v1.3.0 https://github.com/duckdb/extension-ci-tools.git third_party/extension-ci-tools
```

Then rebuild:

```bash
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
```

The extension is built against DuckDB 1.3.0. A different Python package version or a different local DuckDB checkout can break the ABI.

## Native backend is missing

Build the shared library before running the native tests:

```bash
make -C native
```

If you need the run to fail rather than silently using the Python fallback, set:

```bash
TQEX_REQUIRE_LIBTORCH=1
```

## Queries fail in benchmark mode

Use debug mode to inspect the query-specific plan and timings:

```bash
.venv/bin/python test_workloads/TPCH/main.py \
  --format debug \
  --queries 29 \
  --database CLICKBENCH_1M \
  --device cuda:0
```

If the GPU run runs out of memory, retry with isolated workers:

```bash
.venv/bin/python test_workloads/TPCH/main.py \
  --format clickbench \
  --isolate-runs \
  --device cuda:0
```

## Verification mismatches

Use the DuckDB oracle verifier rather than comparing benchmark output by hand:

```bash
TQEX_REQUIRE_LIBTORCH=1 .venv/bin/python test_workloads/TPCH/verify_clickbench.py \
  --device cuda:0 \
  --queries 1,29 \
  --database CLICKBENCH_1M \
  --hits-csv test_workloads/TPCH/generate_data/hits-small-1000000.csv \
  --oracle-db test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb
```

## WSL was killed or the GPU became unavailable

An abrupt Python exit with an `Out of memory: Killed process ...` kernel record is a host-memory failure, not an ordinary DuckDB crash. Do not rerun the same workload unchanged. TQEX caps current workload connections at 6 GB, 8 CPU threads, and explicit `.duckdb-tmp/` spill storage; ClickBench above 10M and TPC-H above SF10 are rejected. Finish the full 1M/SF1 matrix first, then run 10M/SF10 in small query batches.

Errors such as `dxgkio_create_allocation`, `WSL Relay: write failed`, `GPU access blocked by the operating system`, or vsock failures indicate a WSL/Windows GPU bridge problem. From Windows PowerShell:

```powershell
wsl --shutdown
wsl --update
```

Re-enter WSL and verify both layers before a benchmark:

```bash
nvidia-smi
.venv/bin/python -c "import torch; x=torch.arange(1024,device='cuda:0'); print((x*x).sum().item())"
```

If either probe fails, restart Windows and update the Windows NVIDIA driver. Never use a large benchmark as the GPU health check.
