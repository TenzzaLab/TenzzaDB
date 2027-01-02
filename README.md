<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tenzzadb-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/tenzzadb-hero-light.svg">
  <img alt="TenzzaDB" src="docs/assets/tenzzadb-hero-light.svg" width="520">
</picture>

## Make DuckDB 10×+ faster with one line of Python.

**GPU acceleration for DuckDB on your Mac, NVIDIA, and AMD.**

[![CI](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.3.0%20%7C%202.0.1-facc15.svg)](extension_config.cmake)
[![Python](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](pyproject.toml)
[![GPUs](https://img.shields.io/badge/GPU-Apple%20Silicon%20%7C%20NVIDIA%20%7C%20AMD-10b981.svg)](#supported-platforms)
[![License](https://img.shields.io/badge/license-MITNAR--1.0-0ea5e9.svg)](LICENSE)

[Website](https://tenzzalab.github.io/tenzzadb-website/) · [Documentation](docs/README.md) · [Benchmarks](#benchmarks) · [FAQ](#faq) · [简体中文](README.zh-CN.md)

</div>

TenzzaDB turns the GPU you already have into a DuckDB accelerator. Keep your SQL, your files, and your tools. Load the native DuckDB extension (`LOAD tenzza;`) or add one line of Python, and your analytics run 10×+ faster with exactly the same results.

```sql
LOAD tenzza;  -- default-on lazy tenzza_execution_mode = 'auto' (zero eager GPU load until first eligible query)

SELECT region_id, SUM(amount), COUNT(*) FROM events GROUP BY region_id;
```

```python
import duckdb
import tenzza

tenzza.enable()  # that's it: every duckdb.connect() now runs on the GPU

con = duckdb.connect("analytics.duckdb", read_only=True)
con.sql("SELECT region_id, SUM(amount), COUNT(*) FROM events GROUP BY region_id").show()
```

## Why TenzzaDB

- **10×+ faster, zero rewrites.** Same SQL, same `duckdb` API, same DuckDB and Parquet files. Arrow, Polars, and pandas keep working. You add one line; DuckDB gets a GPU.
- **Runs on the GPU you own.** Apple Silicon Macs, NVIDIA, and AMD, from one codebase. On a Mac, the CPU and GPU share memory, so your laptop becomes a GPU database with zero copies.
- **Exactly DuckDB's answers.** Every result matches DuckDB, verified row by row on every operator. Queries never fail because of the GPU: whatever it doesn't cover runs on DuckDB itself.
- **Beats ClickHouse, not just DuckDB.** Faster than ClickHouse on ClickBench and on LLM-written queries it has never seen, on the same machine.
- **Computes on compressed data.** Columns stay compressed in GPU memory and are filtered, joined, and aggregated in place, so far more data fits and far less moves.
- **Lightweight.** One native library, no PyTorch, RAPIDS, or JVM. No server to run, no cluster to manage.
- **Built for AI agents.** Agents fire off dozens of DuckDB queries per question. TenzzaDB makes every round faster and keeps the loop running.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/clickbench-hot-comparison-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/clickbench-hot-comparison-light.svg">
  <img alt="ClickBench 100M rows, hot run: TenzzaDB on one GPU compared with the fastest published systems" src="docs/assets/clickbench-hot-comparison-light.svg" width="860">
</picture>
<br><sub>ClickBench, 100M rows, hot run: one GPU against the fastest published systems. <a href="#benchmarks">Full results</a></sub>
</div>

## Install

| Platform | Requirements |
| --- | --- |
| **macOS** | Apple Silicon Mac (M1 or later), Xcode command-line tools, Python 3.11+ |
| **Linux + NVIDIA** | `x86_64`, CUDA toolkit, GPU `sm_75`–`sm_90` (T4, A100, RTX 4090, H20, H100, ...), Python 3.11+ |
| **Linux + AMD** | `x86_64`, ROCm, GPU `gfx90a` / `gfx942` / `gfx1100` (MI210, MI300X, MI325X, RX 7900, ...), Python 3.11+ |

```bash
git clone https://github.com/TenzzaLab/TenzzaDB.git
cd TenzzaDB
make setup   # creates .venv with DuckDB 1.3.0 and the tenzza package
make build   # picks Metal on macOS, CUDA or ROCm on Linux
```

No supported GPU? `make setup CPU=1` builds a CPU-only package that runs everything on DuckDB.

### Packaging, Dual DuckDB & Custom Repo Publishing

- **Split vs embedded builds**: By default, `tenzza.duckdb_extension` stays thin and lazily loads `libtenzza_engine.{so,dylib}` at runtime (with verified auto-download on first eligible GPU query, or explicit `CALL tenzza_install_engine(...)`). Build a single-file embedded extension with `make -C engine build-static` and `-DTENZZA_EMBED_ENGINE=ON`.
- **Self-contained Linux extension**: `extension/Makefile` defaults to `-DEXTENSION_STATIC_BUILD=ON` on Linux so stock DuckDB CLI and Python load `tenzza.duckdb_extension` directly without `RTLD_GLOBAL`.
- **Dual DuckDB `v1.3.0` / `v2.0.1` support**: Root `extension_config.cmake` builds `tenzza` cleanly against both DuckDB `v1.3.0` (C++11) and `v2.0.1` (C++17).
- **Signed custom repository publishing**: `scripts/build/sign_and_publish_repo.py` signs `.duckdb_extension` binaries in place (RSA-2048), generates `/.well-known/duckdb-extension-repo.json`, and publishes signed sidecar engine archives.

## Usage

### Native DuckDB SQL (`LOAD tenzza;`)

```sql
LOAD tenzza;  -- activates lazy tenzza_execution_mode = 'auto' (0 eager GPU load)

SELECT url, COUNT(*) AS hits, SUM(amount) AS revenue
FROM events WHERE url LIKE '%checkout%'
GROUP BY url ORDER BY hits DESC LIMIT 5;

SELECT * FROM tenzza_engine_info();      -- observer-safe engine/ABI/GPU status (0 dlopen)
CALL tenzza_install_engine();            -- explicit verified download (or local_path := '/path/to/libtenzza_engine.so')
```

### Python

```python
import duckdb
import tenzza

tenzza.enable()  # options: mode="auto" | "gpu" | "duckdb", device="cuda:0"

con = duckdb.connect("analytics.duckdb", read_only=True)
tenzza.pin(con, "events", columns=["url", "amount"])  # optional: keep hot columns in GPU memory

con.sql("""
    SELECT url, COUNT(*) AS hits, SUM(amount) AS revenue
    FROM events WHERE url LIKE '%checkout%'
    GROUP BY url ORDER BY hits DESC LIMIT 5
""").show()

print(tenzza.status(con))  # what ran on the GPU, and why anything fell back

# Parquet and Vortex files work directly, with no loading step
duckdb.sql("SELECT status, COUNT(*) FROM read_parquet('logs/*.parquet') GROUP BY status").show()
```

### Command line & HTTP server

```bash
.venv/bin/tenzza sql --database analytics.duckdb --read-only --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events GROUP BY url ORDER BY hits DESC LIMIT 5"

# Optional minimal zero-GIL C++ HTTP/1.1 TSV server (configured via TENZZA_SERVER_* env vars)
make build-server && TENZZA_SERVER_DB=analytics.duckdb TENZZA_SERVER_PORT=8000 ./engine/server/build/tenzza_server
```

### Execution modes

| Mode | What it does |
| --- | --- |
| `auto` *(default)* | Runs everything it can on the GPU and the rest on DuckDB's CPU engine. |
| `gpu` | Requires full GPU execution and raises an error instead of falling back. Great for benchmarks and tests. |
| `duckdb` | Plain DuckDB, for baselines and A/B comparisons. |

<details>
<summary>More: sample data, per-connection loading, SQL pinning, <code>EXPLAIN ANALYZE</code></summary>

```python
# Create a small sample database
import duckdb
con = duckdb.connect("analytics.duckdb")
con.execute("""
CREATE OR REPLACE TABLE events AS
SELECT i::BIGINT AS event_id, (i % 16)::INTEGER AS region_id, ((i * 37) % 10000)::BIGINT AS amount,
       CASE WHEN i % 4 = 0 THEN 'https://shop.example.com/checkout/cart'
            WHEN i % 4 = 1 THEN 'https://shop.example.com/checkout/pay'
            ELSE 'https://docs.example.com/guide' END AS url
FROM range(200000) t(i);
CHECKPOINT;
""")
con.close()
```

```python
# Load into one connection without hooking duckdb.connect() globally
con = duckdb.connect("analytics.duckdb", read_only=True, config={"allow_unsigned_extensions": "true"})
tenzza.load(con, mode="auto", device="cuda:0")

# Or get a ready-to-use connection in one call
con = tenzza.connect("analytics.duckdb", mode="auto", device="cuda:0", read_only=True)
```

```sql
CALL tenzza_pin('events', ['url', 'amount']);   -- pinned data uses at most 80% of the GPU memory budget
CALL tenzza_unpin('events');
EXPLAIN ANALYZE SELECT ...;                     -- per-operator GPU timing, rows, and fallback reasons
```

Every option is documented in the [SQL interface reference](docs/sql-interface.md).

</details>

## Benchmarks

### ClickBench on a single GPU

Every number below comes from a result file in [`benchmarks/clickbench/results/`](benchmarks/clickbench/results/), measured with default settings (`"tuned": "no"`). All 43 queries returned the same results as DuckDB.

| GPU (ClickBench, 100M rows, 43 queries) | Hot run | Cold run | Load | Result file |
| --- | ---: | ---: | ---: | --- |
| AMD Instinct MI325X 256 GB | **0.196 s** | 10.47 s | 14.0 s | [JSON](benchmarks/clickbench/results/20261214/digitalocean-mi325x-256gb.json) |
| NVIDIA GeForce RTX 4090 24 GB | **0.197 s** | 8.10 s ¹ | — | [JSON](benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json) |
| NVIDIA H100 SXM5 80 GB | **0.291 s** | 20.39 s | 19.3 s | [JSON](benchmarks/clickbench/results/20261215/digitalocean-h100-80gb.json) |

<sub>¹ The local workstation runs WSL2, which cannot drop the OS page cache, so its cold run started from a warm cache. The cloud cold runs cleared the cache (`drop_caches=3`) before every query.</sub>

### Head to head with ClickHouse on the same machine

ClickBench's queries are well known, so we also run [`ClickBench/random/`](https://github.com/ClickHouse/ClickBench): 30 LLM-written queries the engine was never tuned for. Same RTX 4090 workstation, same data, current `main`, against ClickHouse 26.12 with 32 threads:

| Workload | TenzzaDB (1× RTX 4090) | ClickHouse 26.12 (32 threads) | TenzzaDB |
| --- | ---: | ---: | ---: |
| ClickBench, 43 queries, hot run | **0.307 s** | 7.321 s | **23.8× faster** |
| `ClickBench/random/`, 30 unseen queries × 3, wall time | **21.7 s** | 51.5 s | **2.4× faster** |
| `ClickBench/random/`, geometric mean | | | **3.0× faster** |
| `ClickBench/random/`, queries won | **28 / 30** | 2 / 30 | |

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/random-speedup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/random-speedup-light.svg">
  <img alt="Per-query speedup of TenzzaDB over ClickHouse on 30 unseen ClickBench/random queries" src="docs/assets/random-speedup-light.svg" width="860">
</picture>
</div>

All 90 executions on both systems succeeded and the run passed ClickBench/random's production widening check ([result file](benchmarks/clickbench/results/20261228/random-vs-clickhouse-local-rtx4090.json)). TPC-H SF1 runs 22/22 queries natively on the GPU with results identical to DuckDB. Reproduction steps for every number are in [docs/benchmarks.md](docs/benchmarks.md).

## Correctness

Speed only matters if the answer is right, so most of our engineering goes into proving it:

- **DuckDB is the reference.** Every GPU result is compared row by row with stock DuckDB 1.3.0, including NULLs, empty strings, NaN/Inf, duplicate ties, and overflow edges.
- **Differential and plan fuzzing.** Generated schemas and SQL run across six data profiles: uniform, skewed, NULL-heavy, empty, wide, and non-finite.
- **Fast paths can't hide bugs.** With `TENZZA_DISABLE_SPECIALIZATIONS=1`, every query must return the same result through the general operators.
- **Blind red-team rounds.** An independent agent writes new datasets and queries without seeing our fixes. Every confirmed case joins a permanent regression bank in [`verification/workloads/general_bank/`](verification/workloads/general_bank/).
- **No benchmark tuning.** A CI check rejects production code that names benchmark queries, tables, columns, or literals.
- **GPU safety.** `compute-sanitizer` memcheck, racecheck, and synccheck runs (`make verify-gpu-safety`), plus chaos tests for cancellation and GPU memory pressure.

## Supported platforms

| Platform | Backend | Tested on |
| --- | --- | --- |
| macOS arm64, Apple Silicon | Metal (`libtenzza_engine.dylib`) | Apple M5 (MacBook Air) |
| Linux x86_64 + NVIDIA (`sm_75`–`sm_90`) | CUDA (`libtenzza_engine.so`) | RTX 4090, A100, H20, H100 |
| Linux x86_64 + AMD (`gfx90a`, `gfx942`, `gfx1100`) | ROCm / HIP (`libtenzza_engine.so`) | MI300X, MI325X |
| Any machine without a supported GPU | DuckDB CPU | — |

SQL coverage includes scans and filters, `LIKE` and regex, `GROUP BY` with up to 16 keys, `COUNT(DISTINCT)`, quantiles, all standard join types, `ORDER BY ... LIMIT`, window functions, set operations, exact 128-bit `DECIMAL`, and direct `read_parquet` / `read_vortex` scans. The full list is in the [operator support matrix](docs/operator-support-matrix.md).

## FAQ

**Will TenzzaDB ever give me a different answer than DuckDB?**
No. DuckDB 1.3.0 is the reference for every GPU operator, and anything the GPU doesn't support runs on DuckDB itself. See [Correctness](#correctness).

**Do I need to change my SQL or convert my data?**
No. Use the same SQL on your existing DuckDB files, or query Parquet and Vortex files directly.

**What if my data is bigger than GPU memory?**
Columns stay compressed on the GPU, so far more data fits than its raw size suggests. Beyond that, data streams through the GPU cache with automatic eviction, and you can pin the hottest columns.

**How do I know what ran on the GPU?**
`tenzza.status(con)` and `EXPLAIN ANALYZE` show each operator, its timing, and the reason for any fallback. Use `mode="gpu"` to turn any fallback into an error.

**Which DuckDB version does it support?**
DuckDB `v1.3.0` (pinned by `make setup`) and DuckDB `v2.0.1` via root `extension_config.cmake`.

**How do I use it outside Python?**
Run `LOAD tenzza;` directly in stock DuckDB CLI/C++/SQL, use the `tenzza sql` command or `tenzza_server` (`make build-server`), or connect through Python and hand results to anything that speaks Arrow.

## Roadmap

Prebuilt wheels (`pip install tenzza`) and a DuckDB community extension · Apache Iceberg and GPUDirect Storage · GPU JSON and vector search · asynchronous whole-stage JIT. See [docs/roadmap.md](docs/roadmap.md).

## Contributing

Bug reports, benchmark reports, and pull requests are all welcome. Before you open a PR:

```bash
make lint           # anti-benchmark-tuning, portability, code hygiene, codegen sync
make verify-quick   # unit, C ABI, differential, and plan-fuzz tests (about 2 minutes)
```

Read [CONTRIBUTING.md](CONTRIBUTING.md) for the design rules, [docs/architecture.md](docs/architecture.md) for engine internals, [docs/extending-kernels.md](docs/extending-kernels.md) for writing new GPU kernels, and [SUPPORT.md](SUPPORT.md) for where to ask questions. Report security issues privately as described in [SECURITY.md](SECURITY.md). Release notes are in [CHANGELOG.md](CHANGELOG.md).

<details>
<summary>Citation</summary>

```bibtex
@software{tenzzadb2026,
  title   = {TenzzaDB: GPU Acceleration for DuckDB},
  author  = {{TenzzaLab}},
  year    = {2026},
  url     = {https://github.com/TenzzaLab/TenzzaDB},
  license = {MITNAR-1.0}
}
```

</details>

## License

Original material is licensed under [MITNAR-1.0](LICENSE). AI-assisted development is allowed. Training models on this work and AI replication require separate permission. See [NOTICE](NOTICE) for earlier grants and exceptions. Copyright TenzzaLab.
