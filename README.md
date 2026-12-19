<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tenzzadb-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/tenzzadb-hero-light.svg">
  <img alt="TenzzaDB" src="docs/assets/tenzzadb-hero-light.svg" width="560">
</picture>

**Single-GPU analytical SQL engine built as a native DuckDB extension.**<br/>
Runs standard DuckDB SQL on NVIDIA CUDA and AMD ROCm GPUs, with automatic CPU fallback.

[![License](https://img.shields.io/badge/license-Apache--2.0-0ea5e9.svg)](LICENSE)
[![CI](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.3.0-facc15.svg)](requirements.txt)
[![GPU](https://img.shields.io/badge/GPU-CUDA%20%7C%20ROCm-10b981.svg)](docs/architecture.md)
[![Python](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](pyproject.toml)

[Website](https://tenzzalab.github.io/tenzzadb-website/) · [Quickstart](#quickstart) · [SQL Support](#sql--operator-support) · [Architecture](#architecture) · [Self-Evolution](#self-evolving-kernel-optimization) · [Roadmap](#current-scope--roadmap) · [简体中文](README.zh-CN.md)

</div>

---

```python
import duckdb
import tenzza

tenzza.enable()

con = duckdb.connect("analytics.duckdb", read_only=True)
con.execute("SELECT region_id, SUM(amount), COUNT(*) FROM events GROUP BY region_id").fetchall()
```

TenzzaDB hooks into DuckDB's optimizer to execute analytical SQL natively on an NVIDIA or AMD GPU in a zero-LibTorch runtime (`libtqex_rocm_fast.so`), falling back to DuckDB CPU with identical semantics whenever a query is unsupported.

- **Keep `import duckdb`**: `tenzza.enable()` hooks standard `duckdb.connect()` and returns a native `duckdb.DuckDBPyConnection`.
- **Portable CUDA & ROCm**: One engine for NVIDIA (`sm_75`–`sm_90`) and AMD (`gfx90a`/`gfx942`/`gfx1100`) GPUs, with automatic VRAM OOM-to-CPU fallback under `mode="auto"`.
- **Full & partial GPU offload**: Runs supported queries end-to-end on GPU, offloads heavy leaf aggregations/Top-N subtrees in complex plans, and preserves MVCC cache coherence on writable tables with cooperative `con.interrupt()` cancellation.
- **Self-evolving agent skill (`tenzza-evolve`)**: Ships with [`.agents/skills/tenzza-evolve/SKILL.md`](.agents/skills/tenzza-evolve/SKILL.md) so coding agents can profile your SQL workload, synthesize faster kernels, and verify exact DuckDB parity.

## Quickstart

**Requirements:** Linux `x86_64` · Python `3.11+` · DuckDB `1.3.0` · NVIDIA CUDA (`sm_75`–`sm_90`: RTX 4090, H20, H100, A100) or AMD ROCm (`gfx90a`/`gfx942`/`gfx1100`: MI300X, MI325X) · CPU-only hosts supported via `make setup CPU=1`.

> No local GPU? Open [`notebooks/tqex_gpu_quickstart.ipynb`](notebooks/tqex_gpu_quickstart.ipynb) in Google Colab.

### 1. Build from source

```bash
git clone https://github.com/TenzzaLab/TenzzaDB.git
cd TenzzaDB
make setup        # CPU-only host: make setup CPU=1
make build        # auto-detects local CUDA or ROCm GPU (multi-arch: make build-release-fatbin)
```

### 2. Query DuckDB, Parquet, or Vortex from Python

TenzzaDB caches accessed columns automatically in a **unified VRAM LRU cache** (including direct `read_parquet` / `read_vortex` scans and writable DuckDB tables with incremental per-table MVCC invalidation). Pin hot tables or columns explicitly when you want them protected from eviction (`<= 80%` VRAM cap):

```python
import duckdb
import tenzza

tenzza.enable()   # optional: mode="auto", device="cuda:0"; call tenzza.disable() to restore stock duckdb

# Query a DuckDB database (and inspect execution telemetry)
con = duckdb.connect("analytics.duckdb", read_only=True)
tenzza.pin(con, "events", columns=["url", "amount"])  # optional: pin hot columns (tenzza.unpin to release)
rows = con.execute("""
    SELECT url, COUNT(*) AS hits, SUM(amount) AS revenue
    FROM events WHERE url LIKE '%checkout%'
    GROUP BY url ORDER BY hits DESC LIMIT 5
""").fetchall()
print(rows, tenzza.status(con))

# Or query Parquet / Vortex files directly with zero pre-loading
con_mem = duckdb.connect()
print(con_mem.execute("SELECT status, COUNT(*) FROM read_parquet('logs/*.parquet') GROUP BY status").fetchall())
```

<details>
<summary>Sample database generator, per-connection attach &amp; SQL pin helpers</summary>

```python
# Create a sample checkpointed database
import duckdb

con = duckdb.connect("analytics.duckdb")
con.execute("""
CREATE OR REPLACE TABLE events AS
SELECT
    CAST(i AS BIGINT) AS event_id,
    CAST(i % 16 AS INTEGER) AS region_id,
    CAST((i * 37) % 10000 AS BIGINT) AS amount,
    CASE WHEN i % 4 = 0 THEN 'https://shop.example.com/checkout/cart'
         WHEN i % 4 = 1 THEN 'https://shop.example.com/checkout/pay'
         ELSE 'https://docs.example.com/guide' END AS url
FROM range(200000) t(i);
CHECKPOINT;
""")
con.close()
```

```python
# Per-connection attach (without hooking global duckdb.connect)
con = duckdb.connect("analytics.duckdb", read_only=True, config={"allow_unsigned_extensions": "true"})
tenzza.load(con, mode="auto", device="cuda:0")

# Or one-line helper returning a native duckdb.DuckDBPyConnection
con = tenzza.connect("analytics.duckdb", mode="auto", device="cuda:0", read_only=True)
```

In SQL, pinning is also available via `CALL tenzza_pin('events')`, `CALL tenzza_pin('events', ['url', 'amount'])`, and `CALL tenzza_unpin('events')`.

</details>

### 3. CLI

```bash
.venv/bin/tenzza sql --database analytics.duckdb --read-only --format table --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

Supports `--file query.sql` (`-` for stdin), `--format table|csv|json`, and `--show-status` (JSON telemetry on `stderr`).

### Execution Modes

| Mode | Behavior | When to use |
|---|---|---|
| `auto` *(default)* | Runs supported queries or heavy subtrees on GPU; falls back cleanly to DuckDB CPU on unsupported shapes or VRAM OOM. | Production & ad-hoc SQL |
| `gpu` | Requires whole-query GPU execution; raises an error instead of falling back to CPU. | Benchmarking & strict verification |
| `hybrid` | Runs a whole-query native plan on GPU or CPU (`device="cpu"` supported). | CPU-only hosts & debugging |
| `duckdb` | Runs unmodified DuckDB CPU execution. | Baseline comparison |

Options: `device` (`auto`, `cuda:0` on both NVIDIA & AMD, or `cpu`), `memory_limit` (default `6GB`), `EXPLAIN` / `EXPLAIN ANALYZE` (prints native GPU operator metadata & timing), and legacy aliases (`import tqex`, `tqex-gpu`, `tqex-hybrid`). See [docs/sql-interface.md](docs/sql-interface.md) for the full API reference.

## SQL & Operator Support

| Category | GPU-Accelerated Today |
|---|---|
| Scans & Filters | Numeric/date/timestamp/bool scans, comparisons, `BETWEEN`, `IN`, `IS [NOT] NULL`, ZoneMap row-group pruning, direct `read_parquet` (SNAPPY/LZ4 GPU codec) & `read_vortex` |
| Strings | Equality, `LIKE` / `NOT LIKE` (substring & multi-`%`), `LENGTH`, `OCTET_LENGTH`, `SUBSTRING`, dictionary/FSST/DICT_FSST & Base-257 radix strings |
| Aggregations | `COUNT(*)`, `COUNT(col)`, `COUNT(DISTINCT col)`, `SUM`, `AVG`, `MIN`, `MAX`, `STDDEV`/`VAR`, up to 16-key `GROUP BY`, tight-VRAM radix-partitioned GroupBy |
| Ordering & Limits | Unbounded multi-key mixed-type `ORDER BY`, `ORDER BY ... LIMIT [OFFSET]`, grouped Top-N, unordered `LIMIT` early stop |
| Joins, Windows & Set Ops | `INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI`/`MARK`/`SINGLE`/`EXISTS` joins (up to 8-way), `CASE` & bytecode-VM expressions, exact 128-bit `DECIMAL`, `ROW_NUMBER`/`RANK`/`DENSE_RANK`/`LAG`/`LEAD`/running windows, `UNION`/`INTERSECT`/`EXCEPT` (`ALL`) |
| Complex Queries (`mode="auto"`) | Bottom-up `FragmentPushdown` offloads eligible leaf sources and streaming fragments to GPU while DuckDB finishes outer plans |

Exhaustive operator and C ABI reference: [docs/operator-support-matrix.md](docs/operator-support-matrix.md).

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="TenzzaDB execution pipeline inside DuckDB" src="docs/assets/architecture-light.svg" width="900">
</picture>
</div>

1. **DuckDB Optimizer Hook & `FragmentPushdown`**: DuckDB parses, binds, and optimizes logically; TenzzaDB routes plans via `KernelRegistry` to whole-query GPU execution, partial GPU fragment offload, or stock DuckDB CPU.
2. **Zero-LibTorch AOT Portable Kernels**: Three execution tiers — compressed-domain fast kernels, 28 AOT TileLang `.cu`/`.hip` templates + Expr bytecode VM, and CUB/rocPRIM relational primitives — compile ahead of time into `libtqex_rocm_fast.so` for both CUDA and ROCm.
3. **Unified VRAM Column Cache**: Stores columns in compact fixed-width (`COL_FIXED_COMP` with zone maps) and compressed string (`COL_VARCHAR_NATIVE_COMP`) layouts with automatic LRU eviction, explicit pinning, and per-table MVCC invalidation on DML.

Deep dive: [docs/architecture.md](docs/architecture.md).

## Self-Evolving Kernel Optimization

TenzzaDB ships with [`.agents/skills/tenzza-evolve/SKILL.md`](.agents/skills/tenzza-evolve/SKILL.md) so coding agents (Claude Code, Codex, Antigravity, etc.) can automatically optimize TenzzaDB for your workload and GPU.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/self-evo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/self-evo-light.svg">
  <img alt="TenzzaDB self-evolving GPU kernel optimization loop" src="docs/assets/self-evo-light.svg" width="900">
</picture>
</div>

**Example on TPC-H SF10** (swap in your own `.duckdb` file for production workloads):

```bash
.venv/bin/python -m test_workloads.tpch.prepare_tpch --database tpch-sf10.duckdb --scale-factor 10
.venv/bin/python -m test_workloads.tpch.verify_tpch  --database tpch-sf10.duckdb --mode gpu --device cuda:0
```

Then prompt your coding agent:

```text
Use the tenzza-evolve skill (.agents/skills/tenzza-evolve/SKILL.md) to profile
tpch-sf10.duckdb and evolve a faster GPU kernel for the top bottleneck on my local GPU.
```

- Profiles hotspots (`scripts/evolve/profile_workload.py`) and develops portable CUDA/ROCm kernels in isolated Git worktrees.
- Red-teams edge cases (skew, NULLs, NaN/Inf, wide strings) and permanently locks regressions into tests.
- Verifies every candidate via the trusted-base gate (`scripts/evolve/verify_candidate.py`): clean build & anti-hack lint, DuckDB oracle parity, unseen renamed SQL generalization, and verified GPU speedup before leaving a single branch for review.

## Current Scope & Roadmap

- **Scope**: Single-node, single-GPU execution; datasets larger than VRAM stream automatically through the LRU cache (pinned residency capped at `<= 80%`).
- **Roadmap**: Per-row-group partial DML invalidation · broader sliding window frames (`GROUPS` / `n PRECEDING`) & built-in GPU ZSTD decoding · `aarch64` / Grace Hopper GH200 verification · prebuilt Python wheels (`pip install tenzza`) & signed DuckDB Community Extension (`INSTALL tenzza FROM community`).

Full tracker: [docs/roadmap.md](docs/roadmap.md).

## Development & Contributing

```bash
make lint               # static anti-hack, ROCm portability, and TileLang codegen sync checks
make test               # native C ABI tests and Python test suites
make verify-packaging   # portable $ORIGIN RPATH, zero-LibTorch isolation, and ABI checks
```

- Contributing & kernel guide: [CONTRIBUTING.md](CONTRIBUTING.md) · [docs/extending-kernels.md](docs/extending-kernels.md)
- Reference docs: [SQL interface](docs/sql-interface.md) · [Troubleshooting](docs/troubleshooting.md) · [Docs index](docs/README.md)
- Policies: [SUPPORT.md](SUPPORT.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) · [CITATION.cff](CITATION.cff)

<details>
<summary>Citation (BibTeX)</summary>

```bibtex
@software{tenzzadb2026,
  title   = {TenzzaDB: A Portable Single-GPU Analytical SQL Engine for DuckDB},
  author  = {{TenzzaLab}},
  year    = {2026},
  url     = {https://github.com/TenzzaLab/TenzzaDB},
  license = {Apache-2.0}
}
```

</details>

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright TenzzaLab.
