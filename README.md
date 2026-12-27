<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tenzzadb-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/tenzzadb-hero-light.svg">
  <img alt="TenzzaDB" src="docs/assets/tenzzadb-hero-light.svg" width="560">
</picture>

**Speed up DuckDB SQL 10x+ with 1 line of Python — no rewrite, no migration.**<br/>
Millisecond Parquet & local analytics for analysts and AI agents using your idle **NVIDIA**, **AMD**, or *(upcoming)* **Apple** GPU — pure native C++, exact DuckDB results.

[![License](https://img.shields.io/badge/license-MITNAR--1.0-0ea5e9.svg)](LICENSE)
[![CI](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.3.0-facc15.svg)](pyproject.toml)
[![GPUs](https://img.shields.io/badge/GPUs-NVIDIA%20%7C%20AMD%20%7C%20Apple%20Silicon-10b981.svg)](docs/architecture.md)
[![Runtime](https://img.shields.io/badge/Runtime-Pure%20Native%20C%2B%2B%20%7C%20Zero%20Heavy%20Deps-6366f1.svg)](docs/architecture.md)
[![Python](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](pyproject.toml)

[Website](https://tenzzalab.github.io/tenzzadb-website/) · [Quickstart](#quickstart) · [Why TenzzaDB](#why-tenzzadb) · [SQL Support](#sql--operator-support) · [Architecture](#architecture) · [Self-Evolution](#self-evolving-kernel-optimization) · [Roadmap](#scope--roadmap) · [简体中文](README.zh-CN.md)

</div>

---

```python
import duckdb
import tenzza

tenzza.enable()

con = duckdb.connect("analytics.duckdb", read_only=True)
con.execute("SELECT region_id, SUM(amount), COUNT(*) FROM events GROUP BY region_id").fetchall()
```

- **Keep `import duckdb`**: `tenzza.enable()` hooks stock `duckdb.connect()` and returns an unmodified `duckdb.DuckDBPyConnection` — keep your SQL, Parquet, Arrow, Polars, and ADBC workflows intact.
- **Use hardware you already own**: Accelerates queries on NVIDIA (`sm_75`–`sm_90`) and AMD (`gfx90a`/`gfx942`/`gfx1100`) GPUs today, with native Apple Silicon Metal support on the v2 roadmap.
- **Automatic CPU fallback with exact semantics**: Under default `mode="auto"`, unsupported query shapes or tight VRAM fall back cleanly to stock DuckDB CPU with identical results.
- **Useful for local AI agents**: Coding and data agents (Claude Code, Codex, Antigravity, Cursor) already run DuckDB against logs, Parquet datasets, and eval tables; adding `tenzza.enable()` or running `tenzza sql --show-status` cuts multi-query exploration loops without risking broken SQL.

<details>
<summary>Optional <code>AGENTS.md</code> / <code>CLAUDE.md</code> snippet for local coding agents</summary>

```markdown
When analyzing large local DuckDB / Parquet / Vortex files in Python, add `import tenzza; tenzza.enable()`
before `duckdb.connect()` (or run `tenzza sql --show-status`) so scans, regex filters, joins, and
aggregations accelerate on the local GPU with automatic DuckDB CPU fallback.
```

</details>

---

## Quickstart

**Requirements:** Linux `x86_64` · Python `3.11+` · DuckDB `1.3.0` · NVIDIA (`sm_75`–`sm_90`: RTX 4090, A100, H20, H100) or AMD (`gfx90a`/`gfx942`/`gfx1100`: MI300X, MI325X) GPU · CPU-only hosts supported via `make setup CPU=1` · *(macOS `arm64` / Apple Silicon Metal backend in progress)*.

### 1. Build from source

```bash
git clone https://github.com/TenzzaLab/TenzzaDB.git
cd TenzzaDB
make setup        # CPU-only host: make setup CPU=1
make build        # auto-detects local CUDA or ROCm GPU (multi-arch: make build-release-fatbin)
```

### 2. Query DuckDB, Parquet, or Vortex from Python

Accessed columns are cached automatically in a **unified VRAM LRU cache** (supporting direct `read_parquet` / `read_vortex` scans and writable DuckDB tables with incremental MVCC invalidation). Hot tables or columns can be pinned explicitly (`<= 80%` VRAM cap):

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
| --- | --- | --- |
| `auto` *(default)* | Runs supported queries or heavy subtrees on GPU; falls back cleanly to DuckDB CPU on unsupported shapes or VRAM pressure. | Production & ad-hoc SQL |
| `gpu` | Requires whole-query GPU execution; raises an error instead of falling back to CPU. | Benchmarking & strict verification |
| `duckdb` | Runs unmodified DuckDB CPU execution. | Baseline comparison & parity checks |

Options: `device` (`auto`, `cuda:0`, `gpu:0`, or `cpu`), `EXPLAIN` / `EXPLAIN ANALYZE` (native GPU operator breakdown & timing). See [docs/sql-interface.md](docs/sql-interface.md) for the full API reference.

---

## Why TenzzaDB

Most GPU analytical engines ask you to migrate into a separate server, rewrite SQL into a DataFrame API, or lock into one GPU vendor. TenzzaDB takes a different set of engineering tradeoffs:

1. **In-Process DuckDB Extension**: Runs inside your DuckDB connection with zero standalone server daemon and full compatibility with `.arrow()`, Polars, ADBC, Parquet, and Vortex.
2. **Compute Directly on Compressed Data**: Transfers compact encoded columns (`Bitpack`, `RLE`, `FSST`, `LocalDict`, `TransientDict`) over PCIe and executes filters, transforms, and aggregations directly on compressed/dictionary data on GPU — keeping entire query pipelines GPU-resident without CPU↔GPU ping-pong.
3. **Portable Pure Native C++ Runtime**: Compiles a single self-contained native library (`libtenzza_engine.so`) across NVIDIA CUDA and AMD ROCm with zero heavy runtime dependencies, structured around a 12-header pure-C ABI and unified-memory-aware boundaries for upcoming Apple Silicon Metal (`libtenzza_engine.dylib`).
4. **General-Purpose Performance Floor & Parity Testing**: Combines fast general GPU operators (branch-free CUB/rocPRIM primitives + micro-tiled bytecode VM), encoding-aware operator fusion (`TinyAlu`, `ZeroMat`, `L2Radix`, SWAR strings), offline TileLang kernels, and planned pure-C++ async JIT — backed by CI anti-hack checks and tens of thousands of differential, plan-fuzz, and chaos tests against DuckDB.
5. **Open Lakehouse & Self-Evolving Kernels**: Direct GPU scans over DuckDB, Parquet, and Vortex (with Apache Iceberg, GPUDirect Storage, and GPU vector search on the roadmap), plus the built-in `tenzza-evolve` agent skill for workload-specific kernel optimization.

### Comparison

| Capability | **TenzzaDB** | Stock DuckDB | RAPIDS / cuDF | Standalone GPU DBs |
| --- | --- | --- | --- | --- |
| **Integration** | 1-line DuckDB extension (`tenzza.enable()`) | Embedded | Separate DataFrame / Polars API | Separate server cluster |
| **GPU Hardware** | **NVIDIA + AMD** *(Apple Silicon planned)* | CPU only | NVIDIA only | Primarily NVIDIA |
| **Runtime Footprint** | **Pure native C++ `.so` (zero heavy deps)** | Single binary | Heavy CUDA / Python stack | Heavy JVM / C++ daemon |
| **Compute on Compressed Data** | **Yes** (Bitpack / RLE / FSST / Dict) | CPU compressed | Mostly flat / decompress-first | Partial |
| **Exceeds VRAM / Unsupported SQL** | **Streaming / LRU eviction + DuckDB fallback** | Disk spill | OOM-prone / partial fallback | Strict SQL subset |
| **Open Formats & Zero-Copy** | **DuckDB / Parquet / Vortex** *(Iceberg planned)* + `.arrow()` | Yes | Parquet / Arrow | Proprietary storage-first |

### When It Makes Sense

Dedicated GPUs sitting idle for low-concurrency dashboards rarely justify their cost. TenzzaDB fits best where GPU compute is either already available or heavily utilized:

- **Existing Local GPUs**: Workstations, AI dev boxes, and *(with upcoming Metal support)* Apple Silicon Macs where the GPU is otherwise idle during local DuckDB/Parquet analysis or agent workflows.
- **Elastic GPU Pools & AI Data Prep**: Stateless scans over Parquet/Vortex/Iceberg with fast cold start, borrowing off-peak Kubernetes GPU nodes for heavy SQL cleaning, deduplication, regex filtering, joins, and vector filtering.
- **Sustained High-Throughput Analytics**: Workloads (attribution, quant backtesting, observability, multi-user BI) where a single GPU replaces multiple distributed CPU nodes and removes cross-node shuffle overhead.

Reproducible, zero-tuning (`"tuned": "no"`) ClickBench 100M and random-SQL benchmarks: [docs/benchmarks.md](docs/benchmarks.md) · [benchmarks/clickbench/README.md](benchmarks/clickbench/README.md).

---

## SQL & Operator Support

| Category | GPU-Accelerated Capabilities |
| --- | --- |
| **Scans & Filters** | Numeric/date/timestamp/bool scans, comparisons, `BETWEEN`, `IN`, `IS [NOT] NULL`, ZoneMap row-group pruning, direct `read_parquet` (SNAPPY/LZ4 GPU codec) & `read_vortex` |
| **Strings & Regex** | Equality, `LIKE` / `NOT LIKE` (substring & multi-`%`), regex pre-filtering & NFA matching, `LENGTH`, `OCTET_LENGTH`, `SUBSTRING`, `LOWER`/`UPPER`, dictionary/FSST/DICT_FSST & Base-257 radix strings |
| **Aggregations** | `COUNT(*)`, `COUNT(col)`, `COUNT(DISTINCT col)`, `SUM`, `AVG`, `MIN`, `MAX`, `STDDEV`/`VAR`/`CORR`, `QUANTILE`, up to 16-key `GROUP BY`, `L2Radix` high-cardinality GroupBy & bitmask distinct |
| **Ordering & Limits** | Unbounded multi-key mixed-type `ORDER BY`, `ORDER BY ... LIMIT [OFFSET]`, grouped Top-N, late-materialized `TOP_N` over `JOIN`, unordered `LIMIT` early stop |
| **Joins, Windows & Set Ops** | `INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI`/`MARK`/`SINGLE`/`EXISTS` joins (up to 8-way), `TinyAlu` + bytecode-VM expressions, exact 128-bit `DECIMAL`, `ROW_NUMBER`/`RANK`/`DENSE_RANK`/`LAG`/`LEAD`/running windows, `UNION`/`INTERSECT`/`EXCEPT` (`ALL`) |
| **Complex Plans (`mode="auto"`)** | Bottom-up `FragmentPushdown` offloads eligible leaf sources and streaming fragments to GPU while DuckDB finishes outer plans |

Full operator and C ABI reference: [docs/operator-support-matrix.md](docs/operator-support-matrix.md).

---

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="TenzzaDB execution pipeline inside DuckDB" src="docs/assets/architecture-light.svg" width="900">
</picture>
</div>

1. **DuckDB Optimizer Hook & GPU-Aware Planning**: DuckDB parses, binds, and optimizes logically; TenzzaDB routes whole queries or heavy subtrees onto GPU over a 12-header pure-C ABI, or falls back transparently to DuckDB CPU.
2. **4-Tier Portable Compute Engine (Pure Native C++, Zero Heavy Dependencies)**:
   - *Tier 1 — General Operators*: Branch-free CUB/rocPRIM tensor primitives + micro-tiled bytecode VM for a solid universal performance floor.
   - *Tier 2 — Direct Compressed-Column & Orthogonal Fusion*: `TinyAlu`, `FixedCompCursor`, `TransientDict`, `L2Radix`, `ZeroMat` star joins, and SWAR string kernels.
   - *Tier 3 — Offline Build-Time AOT (TileLang)*: Dense tile/vector kernels generated offline into pure `.cu`/`.hip` and verified byte-exact in CI.
   - *Tier 4 — Online Pure-C++ Async JIT (`NVRTC`/`hipRTC`, v2 roadmap)*: Non-blocking background compilation for deeply nested long-tail expressions.
3. **Unified VRAM Memory & Compressed Column Store**: Compact fixed-width and string encodings with ZoneMaps, LRU arbitration, explicit pinning, and cooperative `con.interrupt()` cancellation.

Deep dive: [docs/architecture.md](docs/architecture.md).

---

## Self-Evolving Kernel Optimization

TenzzaDB ships with [`.agents/skills/tenzza-evolve/SKILL.md`](.agents/skills/tenzza-evolve/SKILL.md) so coding agents (Claude Code, Codex, Antigravity, etc.) can profile your workload and evolve portable GPU kernels automatically.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/self-evo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/self-evo-light.svg">
  <img alt="TenzzaDB self-evolving GPU kernel optimization loop" src="docs/assets/self-evo-light.svg" width="900">
</picture>
</div>

- Profiles hotspots (`scripts/evolve/profile_workload.py`) and develops portable CUDA/ROCm kernels in isolated Git worktrees.
- Red-teams edge cases (skew, NULLs, NaN/Inf, wide strings) and locks minimized regressions into tests.
- Verifies every candidate via the trusted-base gate (`scripts/evolve/verify_candidate.py`): clean build & anti-hack lint, DuckDB oracle parity, unseen renamed SQL generalization, and measured GPU speedup.

---

## Scope & Roadmap

- **Current Scope**: Single-node, single-GPU DuckDB extension on Linux `x86_64` (NVIDIA & AMD GPUs); datasets larger than VRAM stream through the unified cache with automatic eviction and clean CPU fallback.
- **Active v2 Roadmap**:
  - **Core Engine**: Unified `MemoryArbitrator` + Host Spill, `VARCHAR_DICT_TRANSIENT` & native nested columns (`LIST`/`STRUCT`/`MAP`), Morsel streaming pipeline, `GpuPostOptimizer` + `DagCteCache`, `GpuAdmissionGate` + `< 2 ms` device-flag cancellation, built-in GPU `EXPLAIN ANALYZE`.
  - **SQL & Lakehouse**: Full SQL Window framing (`RANGE`/`GROUPS`/`EXCLUDE`), `STRING_AGG`/`LIST_AGG`, Range & ASOF Join, writable `.tzdb` Delta/Delete-Vector/Compaction, **Apache Iceberg** + **GPUDirect Storage (GDS)**, GPU `JSON`, IANA TZDB `TIMESTAMPTZ`, GPU vector search (`FLOAT[D]` + Filtered Top-K / IVF-PQ ANN), and pure-C++ `libnvrtc`/`libhiprtc` async Whole-Stage JIT.
  - **Apple Silicon Mac (`macOS arm64` / Metal)**: Native `metal-cpp` backend (`libtenzza_engine.dylib`) using Apple Silicon Unified Memory (zero-copy `H2D/D2H = 0 ms`, Metal 4 / MSL runtime compilation).
  - **Distribution**: Prebuilt Python wheels (`pip install tenzza`) and signed DuckDB Community Extension (`INSTALL tenzza FROM community`).

Full tracker: [docs/roadmap.md](docs/roadmap.md).

---

## Development & Contributing

```bash
make lint               # static anti-hack, ROCm portability, hygiene, and TileLang codegen sync checks
make verify-quick       # fast unit, C ABI, differential, plan-fuzz, and regression gate
make verify-packaging   # portable $ORIGIN RPATH, zero-heavy-dependency, and C ABI checks
```

- Contributing & kernel guide: [CONTRIBUTING.md](CONTRIBUTING.md) · [docs/extending-kernels.md](docs/extending-kernels.md)
- Reference docs: [SQL interface](docs/sql-interface.md) · [Benchmarks](docs/benchmarks.md) · [Troubleshooting](docs/troubleshooting.md) · [Docs index](docs/README.md)
- Policies: [SUPPORT.md](SUPPORT.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) · [CITATION.cff](CITATION.cff)

<details>
<summary>Citation (BibTeX)</summary>

```bibtex
@software{tenzzadb2026,
  title   = {TenzzaDB: A Portable Single-GPU Analytical SQL Engine for DuckDB},
  author  = {{TenzzaLab}},
  year    = {2026},
  url     = {https://github.com/TenzzaLab/TenzzaDB},
  license = {MITNAR-1.0}
}
```

</details>

## License

Original material is available under [MITNAR-1.0](LICENSE). AI-assisted development is allowed. Training models on the work and AI replication require separate permission. See [NOTICE](NOTICE) for prior grants and exceptions. Copyright TenzzaLab.
