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

[Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [SQL Support](#sql--operator-support) · [Architecture](#architecture) · [Self-Evolution](#self-evolving-kernel-optimization) · [Roadmap](#current-scope--roadmap) · [简体中文](README.zh-CN.md)

</div>

---

```python
import duckdb
import tenzza

tenzza.enable()

con = duckdb.connect("analytics.duckdb", read_only=True)
con.execute("SELECT region_id, SUM(amount), COUNT(*) FROM events GROUP BY region_id").fetchall()
```

TenzzaDB hooks into DuckDB's optimizer. Supported queries execute natively on an NVIDIA or AMD GPU in a zero-LibTorch runtime (`libtqex_rocm_fast.so`); unsupported queries fall back to DuckDB on CPU with identical SQL semantics.

- **Keep `import duckdb`**: `tenzza.enable()` attaches the extension to standard `duckdb.connect()` calls and returns a native `duckdb.DuckDBPyConnection`.
- **NVIDIA and AMD**: One portable engine targeting both CUDA (`sm_75`–`sm_90`: RTX 4090, H20, H100, A100) and ROCm (`gfx90a`/`gfx942`/`gfx1100`: Instinct MI300X, MI325X).
- **Full and partial offload**: Supported queries run end-to-end on GPU; complex queries offload heavy leaf aggregations and Top-N subtrees to GPU while DuckDB finishes the outer plan.
- **Production-ready extension behavior**: Authoritative MVCC writable-table incremental cache invalidation (`INSERT`/`UPDATE`/`DELETE` invalidate only the mutated table), cooperative `con.interrupt()` cancellation, automatic VRAM OOM-to-CPU fallback under `mode="auto"`, and native `EXPLAIN` / `EXPLAIN ANALYZE` GPU profiling.
- **Self-evolving agent skill (`tenzza-evolve`)**: Ships with an agent skill (`.agents/skills/tenzza-evolve/SKILL.md`) so coding agents can profile your SQL workload, synthesize faster CUDA/ROCm kernels, and verify correctness against DuckDB before handing you a branch to merge.
- **Inspectable execution**: Check exact engine selection, execution tier, physical variant, and fallback counts via `tenzza.status(con)`, `tenzza.storage_stats(con)`, `EXPLAIN ANALYZE`, or CLI `--show-status`.

## Benchmarks

### ClickBench 100M (43 queries)

On the official 99,997,497-row ClickBench dataset, TenzzaDB finishes all 43 hot queries in **0.158 s** on a single AMD MI300X, **0.197 s** on a single NVIDIA RTX 4090, **0.219 s** on a single NVIDIA H20, **0.223 s** on a single NVIDIA H100 SXM5, and **0.254 s** on a single AMD MI325X, using default settings (`mode="auto"`, untuned) with all 43 results verified against DuckDB. On hot queries, a single GPU runs **9.8× faster** than ClickHouse on 192 vCPUs (**1.545 s**), **19× faster** than DuckDB on 192 vCPUs (**3.011 s**), and **160× faster** than DuckDB on a 16-vCPU cloud node (**25.354 s**).

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/clickbench-hot-comparison-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/clickbench-hot-comparison-light.svg">
  <img alt="ClickBench 100M hot run total latency comparison" src="docs/assets/clickbench-hot-comparison-light.svg" width="900">
</picture>
</div>

| System | Hardware | Hot (43Q) | Shifted Geomean | Cold (43Q) | Load Time |
|---|---|---:|---:|---:|---:|
| **TenzzaDB** | 1× AMD Instinct MI300X 192 GB (ROCm 7.2) | **0.158 s** | **3.39 ms** | 18.67 s* | 83.88 s |
| **TenzzaDB** | 1× NVIDIA RTX 4090 24 GB (CUDA 13.1) | **0.197 s** | **4.24 ms** | **8.10 s** | |
| **TenzzaDB** | 1× NVIDIA H20 96 GB (CUDA 12.8) | **0.219 s** | **4.29 ms** | 101.76 s* | 154.89 s |
| **TenzzaDB** | 1× NVIDIA H100 SXM5 80 GB (CUDA 13.0) | **0.223 s** | **4.76 ms** | **25.76 s** | **76.40 s** |
| **TenzzaDB** | 1× AMD Instinct MI325X 256 GB (ROCm 10.0) | **0.254 s** | **5.27 ms** | **19.66 s** | **46.56 s** |
| intent-gizmosql (ClickBench #1, tuned) | AWS c8g.metal-48xl, 192 vCPU | 0.519 s | 8.55 ms | 26.40 s | |
| elosdb (ClickBench #1, untuned) | AWS c8g.metal-48xl, 192 vCPU | 0.584 s | 9.73 ms | 25.75 s | 28 s |
| Sirius (ClickBench GPU #1) | Lambda GH200 96 GB | 1.075 s | 14.21 ms | 216.62 s | 22 s |
| ClickHouse | AWS c8g.metal-48xl, 192 vCPU | 1.545 s | 24.21 ms | 77.26 s | 109 s |
| DuckDB | AWS c8g.metal-48xl, 192 vCPU | 3.011 s | 35.05 ms | 195.45 s | 95 s |
| StarRocks | AWS c8g.metal-48xl, 192 vCPU | 5.309 s | 75.95 ms | 78.80 s | 297 s |
| Apache Doris | AWS c7a.metal-48xl, 192 vCPU | 5.650 s | 73.35 ms | 35.61 s | 152 s |
| Polars (Parquet) | AWS c8g.metal-48xl, 192 vCPU | 5.910 s | 84.48 ms | 177.52 s | 6 s |
| Apache DataFusion (Parquet) | AWS c8g.metal-48xl, 192 vCPU | 8.497 s | 129.70 ms | 173.66 s | 4 s |
| DuckDB (standard cloud) | AWS c6a.4xlarge, 16 vCPU | 25.354 s | 219.11 ms | 115.08 s | 111 s |

*Reference & cold-run note*: All non-TenzzaDB rows are official upstream ClickBench leaderboard results (fastest untuned run per engine, except `intent-gizmosql`). On `2026-12-13`, we recorded two full untuned zero-LibTorch cloud GPU runs with compressed-domain GPU execution (`COL_FIXED_COMP` / `COL_VARCHAR_NATIVE_COMP`) and genuine cold disk (`drop_caches=3` before every query, `43/43` live DuckDB 1.3.0 oracle PASS, `0` fallbacks): **DigitalOcean AMD Instinct MI325X 256 GB** (ROCm 10.0, 20 vCPU EPYC 9575F, [JSON](benchmarks/clickbench/results/20261213/digitalocean-mi325x-256gb.json)) achieves **`19.66 s`** Cold Total, **`0.254 s`** Hot Total (`5.27 ms` shifted geomean), and **`46.56 s`** Load Time (`23.65 GB`), beating every listed system on both Cold and Hot simultaneously; **DigitalOcean NVIDIA H100 SXM5 80 GB** (CUDA 13.0, 20 vCPU Xeon 8468, [JSON](benchmarks/clickbench/results/20261213/digitalocean-h100-80gb.json)) achieves **`0.223 s`** Hot Total (`4.76 ms` shifted geomean, **2.33×** faster than `intent-gizmosql`, **4.83×** faster than `Sirius` GH200, and **6.73×** faster than `Sirius` H100), **`25.76 s`** Cold Total (`BENCH_DURABLE=yes`), and **`76.40 s`** Load Time (`23.77 GB`). On MI300X, compressed-domain cold execution drops cold total from the `113.00 s` pre-compression baseline ([JSON](benchmarks/clickbench/results/20261206/digitalocean-mi300x-192gb.json)) to **`18.67 s`** with genuine `drop_caches=3` (`6.06 s` warm OS page cache, Hot `0.283 s`), and local RTX 4090 cold total reaches **`8.10 s`** (`0.197 s` Hot, [JSON](benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json), warm OS page cache in WSL2, faster cold and 34.5× faster hot than same-machine 32-core ClickHouse). The H20 row reflects the pre-compression baseline ([JSON](benchmarks/clickbench/results/20261206/autodl-h20-96gb.json)).

### Generalization (Unseen Queries, TPC-H, Fuzzing)

To verify that performance is not tied to the 43 ClickBench queries, we run upstream `ClickBench/random/` (30 unseen LLM-generated queries × 3 repeats, 4 concurrent workers on 100M rows) against 32-core ClickHouse on the same workstation:

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/random-speedup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/random-speedup-light.svg">
  <img alt="Per-query speedup across 30 unseen ClickBench/random queries" src="docs/assets/random-speedup-light.svg" width="900">
</picture>
</div>

| Suite | Result |
|---|---|
| `ClickBench/random/` (30 unseen queries, 100M rows, RTX 4090) | **31.05 s** vs **49.38 s** on 32-core ClickHouse (**1.59×** wall time, **2.37×** shifted geomean, faster on **23/30** queries up to **24.7×** median, widening **1.75× ≤ 2.0×** Production PASS, 0 crashes/timeouts) · [JSON report](benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json) |
| TPC-H SF1 & SF10 | **22 / 22** queries match DuckDB natively on GPU (zero LibTorch runtime) |
| Random schema, SQL fuzzer & writable MVCC suite | 0 mismatches against DuckDB across arbitrary schemas, NULLs, UTF-8, URLs, concurrent DML/prepared statements, cancellation, and OOM fallback |

CI runs static anti-hack, ROCm portability, and TileLang codegen sync checks rejecting any benchmark name, query ID, or dataset constant in engine code. To reproduce locally:

```bash
make bench-clickbench                       # bounded ClickBench smoke benchmark
make bench-clickbench DB=/path/to/hits.db   # full 100M ClickBench run
```

Full methodology and reports: [docs/benchmarks.md](docs/benchmarks.md) · [benchmarks/clickbench/README.md](benchmarks/clickbench/README.md).

## Requirements

| Component | Supported |
|---|---|
| OS | Linux (x86_64) |
| Python & DuckDB | Python 3.11+, DuckDB 1.3.0 |
| NVIDIA GPUs | CUDA (`sm_75` to `sm_90`: Turing, Ampere, Ada Lovelace, Hopper; tested on RTX 4090, H20, H100, A100) |
| AMD GPUs | ROCm (`gfx90a`, `gfx942`, `gfx1100`; tested on Instinct MI300X with ROCm 7.2 and MI325X with ROCm 10.0) |
| CPU-only hosts | Supported via `make setup CPU=1` for development, CI, and CPU fallback testing |

## Quickstart

> No local GPU? Open [`notebooks/tqex_gpu_quickstart.ipynb`](notebooks/tqex_gpu_quickstart.ipynb) in Google Colab.

### 1. Build from source

```bash
git clone https://github.com/TenzzaLab/TenzzaDB.git
cd TenzzaDB
make setup        # CPU-only host: make setup CPU=1
make build        # auto-detects local CUDA or ROCm GPU architecture (multi-arch: make build-release-fatbin)
```

### 2. Query DuckDB from Python

Create a sample checkpointed database (or point to an existing `.duckdb` file):

```python
import duckdb

con = duckdb.connect("analytics.duckdb")
con.execute("""
CREATE OR REPLACE TABLE events AS
SELECT
    CAST(i AS BIGINT)                 AS event_id,
    CAST(i % 16 AS INTEGER)           AS region_id,
    CAST((i * 37) % 10000 AS BIGINT)  AS amount,
    CASE WHEN i % 4 = 0 THEN 'https://shop.example.com/checkout/cart'
         WHEN i % 4 = 1 THEN 'https://shop.example.com/checkout/pay'
         ELSE 'https://docs.example.com/guide' END AS url
FROM range(200000) t(i);
CHECKPOINT;
""")
con.close()
```

Enable TenzzaDB and keep calling `duckdb.connect()` normally:

```python
import duckdb
import tenzza

tenzza.enable()   # optional: mode="auto", device="cuda:0"; call tenzza.disable() to restore stock duckdb

con = duckdb.connect("analytics.duckdb", read_only=True)
rows = con.execute("""
    SELECT url, COUNT(*) AS hits, SUM(amount) AS revenue
    FROM events
    WHERE url LIKE '%checkout%'
    GROUP BY url
    ORDER BY hits DESC
    LIMIT 5
""").fetchall()

print(rows)
print(tenzza.status(con))   # execution engine, kernel tier, physical variant, fallback count
```

If you prefer not to hook `duckdb.connect` globally, attach per connection or open directly:

```python
# Per-connection attach
con = duckdb.connect("analytics.duckdb", read_only=True, config={"allow_unsigned_extensions": "true"})
tenzza.load(con, mode="auto", device="cuda:0")

# Or one-line helper (returns a genuine duckdb.DuckDBPyConnection)
con = tenzza.connect("analytics.duckdb", mode="auto", device="cuda:0", read_only=True)
```

### 3. Querying Parquet / Vortex & Managing VRAM Cache (LRU + Pin)

Query Parquet, Vortex (`read_vortex(...)`), or DuckDB tables directly with zero manual pre-loading. TenzzaDB manages GPU memory automatically with a **unified VRAM LRU cache**: accessed columns and row groups stay resident in VRAM across queries, and least-recently-used entries are evicted automatically when the VRAM budget fills up. Writable checkpointed DuckDB tables also run on GPU with automatic per-table cache invalidation on `INSERT`/`UPDATE`/`DELETE`.

```python
import duckdb
import tenzza

tenzza.enable()

con = duckdb.connect()
print(con.execute("SELECT status, COUNT(*) FROM read_parquet('logs/*.parquet') GROUP BY status").fetchall())
```

For latency-sensitive hot tables or columns that should never be evicted by large ad-hoc scans, pin them explicitly in GPU memory (capped safely at `<= 80%` of the VRAM store budget, and releasable anytime):

```python
con = duckdb.connect("analytics.duckdb", read_only=True)

tenzza.pin(con, "events")                            # pin the whole table in VRAM
tenzza.pin(con, "events", columns=["url", "amount"]) # or pin specific hot columns only
tenzza.unpin(con, "events")                          # return to automatic LRU eviction
```

The same controls are available directly in SQL via `CALL tenzza_pin('events')`, `CALL tenzza_pin('events', ['url', 'amount'])`, and `CALL tenzza_unpin('events')`.

### 4. CLI usage

```bash
.venv/bin/tenzza sql \
  --database analytics.duckdb \
  --mode auto \
  --device cuda:0 \
  --read-only \
  --format table \
  --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

- Pass `--file query.sql` (or `--file -` for stdin) instead of `--query`.
- `--format` supports `table`, `csv`, and `json` on `stdout`.
- `--show-status` prints execution telemetry as JSON to `stderr`:

```json
{
  "selected_engine": "tenzza",
  "kernel_tier": "fused",
  "cpu_fallback_executions": 0
}
```

## Execution Modes & Options

| Mode | Behavior | When to use |
|---|---|---|
| `auto` *(default)* | Runs supported queries or heavy subtrees on GPU; falls back cleanly to DuckDB CPU on unsupported shapes or VRAM OOM. | Production & ad-hoc SQL workloads |
| `gpu` | Requires whole-query GPU execution; raises an error instead of silently falling back to CPU. | Benchmarking & strict GPU verification |
| `hybrid` | Runs a whole-query native plan on the configured GPU or CPU backend (`device="cpu"` supported). | CPU-only hosts & backend debugging |
| `duckdb` | Runs unmodified DuckDB CPU execution. | Baseline comparison & correctness checking |

*(Legacy aliases `tqex-gpu` → `gpu` and `tqex-hybrid` → `hybrid`, as well as `import tqex`, remain supported for backwards compatibility.)*

Key options (Python kwargs / CLI flags):
- `device` / `--device`: `auto` (default, picks GPU when available), `cuda:0` (`cuda:N` selects GPU index on both NVIDIA CUDA and AMD ROCm), or `cpu`.
- `tenzza.pin()` / `tenzza.unpin()`: explicitly pins or unpins hot tables and columns inside the VRAM LRU cache (`<= 80%` budget cap).
- `EXPLAIN` / `EXPLAIN ANALYZE`: displays native `TenzzaDB GPU` operator metadata, `operator_family`, `variant`, `gpu_kernels`, `gpu_time_ms`, and RowGroup pruning directly in DuckDB text or JSON plans.
- `memory_limit` / `--memory-limit`: host DuckDB memory cap (default `6GB`).

## SQL & Operator Support

| Category | GPU-Accelerated Today |
|---|---|
| Scans & Filters | Integer/float/date/timestamp/boolean scans, `=`, `!=`, `<`, `<=`, `>`, `>=`, `BETWEEN`, `IN`, `IS [NOT] NULL`, ZoneMap row-group pruning, direct local `read_parquet` (SNAPPY/LZ4 GPU codec) & `read_vortex` |
| Strings | Equality, `LIKE` / `NOT LIKE` substring and multi-`%` pattern matching, `LENGTH`, `OCTET_LENGTH`, `SUBSTRING`, dictionary-encoded, FSST-compressed, and Base-257 radix strings |
| Aggregations | `COUNT(*)`, `COUNT(col)`, `COUNT(DISTINCT col)`, `SUM`, `AVG`, `MIN`, `MAX`, `STDDEV`/`VAR`, single- and multi-key `GROUP BY` (up to 16 keys), tight-VRAM radix-partitioned GroupBy |
| Ordering & Limits | Unbounded multi-key mixed-type GPU `ORDER BY`, `ORDER BY ... LIMIT [OFFSET]`, grouped Top-N, unordered `LIMIT` early stop |
| Joins, Windows & Set Ops | `INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE`, `EXISTS` joins (chained up to 8-way), `CASE` & bytecode-VM expressions, exact 128-bit `DECIMAL` (passes all 22 TPC-H queries), `ROW_NUMBER`/`RANK`/`DENSE_RANK`/`LAG`/`LEAD`/partitioned running window aggregates, `UNION`/`INTERSECT`/`EXCEPT` (`ALL`) |
| Complex Queries (`mode="auto"`) | Unified bottom-up `FragmentPushdown` offloads eligible leaf sources and streaming fragments to GPU while DuckDB executes outer plans |
| Production Hardening | Writable-table MVCC incremental cache invalidation, cooperative `con.interrupt()` / HTTP timeout cancellation, automatic VRAM OOM-to-CPU fallback (`mode="auto"`), native `EXPLAIN ANALYZE` GPU profiling |
| Unsupported Shapes | Transparently fall back to DuckDB 1.3.0 CPU with identical semantics |

For the exhaustive operator and C ABI reference, see [docs/operator-support-matrix.md](docs/operator-support-matrix.md).

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="TenzzaDB execution pipeline inside DuckDB" src="docs/assets/architecture-light.svg" width="900">
</picture>
</div>

1. **DuckDB Optimizer Hook & `FragmentPushdown`**: DuckDB parses, binds, resolves catalog metadata, and runs logical optimization. TenzzaDB inspects the optimized logical plan and routes it via `KernelRegistry` to whole-query GPU execution, partial GPU fragment offload, or stock DuckDB CPU execution.
2. **Zero-LibTorch AOT-Compiled Portable GPU Kernels**: Three execution tiers — compressed-domain fast kernels, 28 AOT TileLang `.cu`/`.hip` templates + Expr bytecode VM, and CUB/rocPRIM composable relational primitives — compile ahead of time into one portable `libtqex_rocm_fast.so` for NVIDIA CUDA and AMD ROCm (no runtime JIT or Python overhead per query).
3. **Unified VRAM Column Cache (LRU + Pin + MVCC Coherence)**: Accessed columns and row groups stay cached in GPU memory in compact fixed-width (`COL_FIXED_COMP`, with min/max zone maps) and dictionary/FSST-compressed string (`COL_VARCHAR_NATIVE_COMP`) layouts. Least-recently-used entries evict automatically under the VRAM budget, pinned tables or columns stay resident across large ad-hoc scans, and DML statements invalidate only modified tables cleanly.

Deep dive: [docs/architecture.md](docs/architecture.md).

## Self-Evolving Kernel Optimization

TenzzaDB ships with a built-in agent skill (`.agents/skills/tenzza-evolve/SKILL.md`) that lets coding agents (Claude Code, Codex, Antigravity, etc.) optimize TenzzaDB for your own SQL workload and GPU automatically.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/self-evo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/self-evo-light.svg">
  <img alt="TenzzaDB self-evolving GPU kernel optimization loop" src="docs/assets/self-evo-light.svg" width="900">
</picture>
</div>

### Example: evolving TenzzaDB on TPC-H

**1. Prepare a workload database and check the baseline** (here TPC-H SF10; swap in your own `.duckdb` file for production queries):

```bash
.venv/bin/python -m test_workloads.tpch.prepare_tpch \
  --database tpch-sf10.duckdb \
  --scale-factor 10

.venv/bin/python -m test_workloads.tpch.verify_tpch \
  --database tpch-sf10.duckdb \
  --mode gpu \
  --device cuda:0
```

**2. Run the `tenzza-evolve` skill in your coding agent:**

```text
Use the tenzza-evolve skill (.agents/skills/tenzza-evolve/SKILL.md) to profile
tpch-sf10.duckdb and evolve a faster GPU kernel for the top bottleneck on my local GPU.
```

**3. What the skill does before handing you a branch to merge:**

- Profiles hotspots (`scripts/evolve/profile_workload.py`), writes candidate portable CUDA/ROCm kernels in isolated Git worktrees, and registers them into `KernelRegistry`.
- Red-teams edge cases (data skew, NULLs, NaN/Inf, wide strings) and permanently adds any minimized bug to the regression suite.
- Runs the trusted-base verifier (`scripts/evolve/verify_candidate.py`) from the unmodified base repo across 4 gates: clean CUDA/ROCm build & lint, DuckDB oracle parity, unseen renamed SQL generalization (no forced flags or benchmark hardcoding), and real-GPU speedup with zero regressions.
- Rejects any candidate that touches CI guards, verifiers, DuckDB sources, or existing tests, auto-cleans failed worktrees, and leaves a single verified branch ready for your `git diff` review.

## Current Scope & Roadmap

**Current boundaries**
- Single-node, single-GPU execution (multi-GPU and distributed clusters are out of scope).
- Pinned VRAM residency is capped at `<= 80%` of the active GPU store budget; datasets larger than VRAM stream through the LRU cache automatically.

**Roadmap**
- **Per-row-group partial invalidation**: refine table-level DML invalidation down to modified row groups only.
- **Broader native GPU coverage**: bounded sliding window frames (`GROUPS` / `n PRECEDING`), built-in GPU ZSTD decoding without external `libnvcomp`, and expanded multi-fragment CPU-GPU pipelining.
- **`aarch64` hardware verification**: end-to-end verification on ARM64 Linux / Grace Hopper GH200 servers.
- **Packaging & distribution**: prebuilt Python wheels (`pip install tenzza`) and signed DuckDB Community Extension distribution (`INSTALL tenzza FROM community; LOAD tenzza;`).

Full tracker: [docs/roadmap.md](docs/roadmap.md).

## Development & Contributing

```bash
make lint               # static anti-hack, ROCm portability, and TileLang codegen sync checks
make test               # native C ABI tests and Python test suites
make verify-packaging   # portable $ORIGIN RPATH, zero-LibTorch isolation, and ABI checks
```

- Contributing guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Adding a portable CUDA + ROCm kernel: [docs/extending-kernels.md](docs/extending-kernels.md)
- Additional docs: [SQL interface](docs/sql-interface.md) · [Troubleshooting](docs/troubleshooting.md) · [Docs index](docs/README.md)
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
