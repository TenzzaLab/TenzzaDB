<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tenzzadb-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/tenzzadb-hero-light.svg">
  <img alt="TenzzaDB" src="docs/assets/tenzzadb-hero-light.svg" width="560">
</picture>

**PyTorch has CUDA. Now DuckDB has Tenzza.**<br/>
A lightweight, VRAM-friendly GPU runtime extension for DuckDB (**Apple Silicon Metal 4 · NVIDIA CUDA · AMD ROCm**).<br/>
One line (`INSTALL`/`LOAD` or `tenzza.enable()`) wakes the idle GPU already on your desk or in your AI cluster — zero SQL rewrite, zero data migration, exact DuckDB results, built for AI agents' 29x trial-and-error loops.

[![License](https://img.shields.io/badge/license-Apache--2.0-0ea5e9.svg)](LICENSE)
[![CI](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml)
[![DuckDB](https://img.shields.io/badge/DuckDB-Extension-facc15.svg)](pyproject.toml)
[![GPUs](https://img.shields.io/badge/GPUs-Apple%20Silicon%20Metal%204%20%7C%20CUDA%20%7C%20ROCm-10b981.svg)](docs/architecture.md)
[![Runtime](https://img.shields.io/badge/Runtime-Pure%20Native%20C%2B%2B%20%7C%20Good%20GPU%20Citizen-6366f1.svg)](docs/architecture.md)
[![Python](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](pyproject.toml)

[Website](https://tenzzalab.github.io/tenzzadb-website/) · [30-Second Start](#30-second-drop-in-start) · [Why TenzzaDB](#why-tenzzadb) · [Verified Benchmarks](#verified-benchmarks) · [SQL Support](#execution-modes--sql-support) · [Architecture](#architecture) · [Roadmap](#scope--roadmap) · [简体中文](README.zh-CN.md)

</div>

---

<a id="quickstart"></a>
## 30-Second Drop-In Start

### 1. Working Today — Build from Source & Run Unchanged DuckDB SQL

Build once on **Apple Silicon macOS (Metal 4)** or **Linux x86-64 (NVIDIA CUDA / AMD ROCm)** (or CPU-only via `make setup CPU=1`), then keep using standard `import duckdb` or the built-in CLI:

```bash
git clone https://github.com/TenzzaLab/TenzzaDB.git && cd TenzzaDB
make setup        # CPU-only host: make setup CPU=1
make build        # auto-detects Apple Metal 4, NVIDIA CUDA, or AMD ROCm
```

```python
import duckdb
import tenzza

tenzza.enable()  # optional: mode="auto", device="auto"; tenzza.disable() restores stock duckdb

# Query local Parquet, Vortex, or checkpointed DuckDB tables unchanged (Polars / Arrow / Python)
con = duckdb.connect("analytics.duckdb", read_only=True)
tenzza.pin(con, "events", columns=["url", "amount"])  # optional: pin hot columns (<= 80% store cap)
df = con.execute("""
    SELECT url, COUNT(*) AS hits, SUM(amount) AS revenue
    FROM events WHERE url LIKE '%checkout%'
    GROUP BY url ORDER BY hits DESC LIMIT 5
""").pl()
print(df, tenzza.status(con))
```

```bash
# Built-in CLI (works today on DuckDB tables, Parquet, and Vortex)
.venv/bin/tenzza sql --read-only --format table --show-status --query \
  "SELECT event_type, COUNT(*) AS hits FROM read_parquet('events.parquet') GROUP BY ALL ORDER BY hits DESC LIMIT 20"
```

### 2. Upcoming 1-Line Distribution (`Wave A — In Progress`)

> **Truthfulness Notice**: Prebuilt DuckDB Community Extensions (`INSTALL tenzza FROM community`), the official Extension Repo (`https://ext.tenzzadb.io`), and PyPI wheels (`pip install tenzza`) are **Wave A** distribution targets currently in progress and gated on clean-room HTTP 200 verification ([staging checklist](docs/github-about-and-website-staging.md)). Until Wave A binaries publish, use the working source build above.

```sql
-- [Wave A Target] macOS Apple Silicon (Metal 4 self-contained) & Linux thin bridge:
INSTALL tenzza FROM community;
LOAD tenzza;

-- [Wave A Target] Linux full NVIDIA CUDA / AMD ROCm engine package:
-- INSTALL tenzza FROM 'https://ext.tenzzadb.io'; LOAD tenzza;

-- [Wave A Target] Unchanged SQL over Parquet, DuckLake, Iceberg, S3, or HuggingFace:
SELECT event_type, COUNT(*) AS hits
FROM 'events.parquet'
GROUP BY ALL
ORDER BY hits DESC
LIMIT 20;
```

```python
# [Wave A Target] pip install tenzza (compact CUDA/Metal wheel; also hooks module-level duckdb.sql)
import duckdb, tenzza
tenzza.enable()
df = duckdb.sql("SELECT status, COUNT(*) AS cnt FROM read_parquet('logs/*.parquet') GROUP BY 1 ORDER BY 2 DESC").pl()
```

### 3. AI Coding & Data Agents (`AGENTS.md` / `CLAUDE.md` / DuckDB MCP)

<details>
<summary>Copy-paste snippet for Claude Code, Codex, Cursor, Antigravity, or DuckDB MCP</summary>

```markdown
When querying large local Parquet, Vortex, or DuckDB datasets, enable TenzzaDB today via
`import tenzza; tenzza.enable()` (Python) or `.venv/bin/tenzza sql --read-only --format json --show-status`
(CLI) — and `LOAD tenzza;` in DuckDB SQL / MCP once Wave A Community packages publish — so scans,
filters, joins, and aggregations run on the local GPU with silent DuckDB CPU fallback on unsupported shapes.
```

</details>

---

## Why TenzzaDB

Traditional GPU databases fail because they force teams to buy dedicated GPU servers, rewrite SQL into custom DataFrame APIs, or migrate data into proprietary storage. TenzzaDB flips every assumption:

1. **Zero Hardware Procurement — Wake Idle GPUs You Already Own**
   Every **Apple Silicon** MacBook ships with a unified-memory Metal GPU, and AI/ML teams already have **NVIDIA CUDA** (RTX 4090, A100, H100) and **AMD ROCm** (MI300X, MI325X) GPUs sitting idle between training, eval, and inference jobs. `LOAD tenzza;` accelerates standard DuckDB SQL in-process with zero new syntax, zero data migration, and zero proprietary lock-in.
2. **Lightweight & Good GPU Citizen (Coexists with PyTorch / vLLM)**
   - **Compressed-domain compute**: Keeps columns encoded (`BitPacking`, `RLE`, `FSST`, `LocalDict`, `TransientDict`) across PCIe and VRAM so the working set stays compact (**3x–6x** smaller than flat uncompressed columns) while avoiding CPU↔GPU ping-pong.
   - **Polite VRAM governance (Wave A)**: Unifies all 7 scratch/codec/slab/store pools under live free-VRAM headroom (`tenzza_vram_headroom_ratio = 0.85`), eliminates startup pre-warm, trims idle scratch pools back to `0 B` automatically (`tenzza_idle_trim_ms = 5000`) or on demand (`SELECT * FROM tenzza_reclaim()`), and yields LRU caches cooperatively when sibling PyTorch/vLLM processes need memory — never OOM-killing co-resident jobs.
   - **Fast lazy startup & slim footprint (Wave A targets)**: `< 10 ms` lazy `LOAD tenzza;` with zero `dlopen`/GPU context for `DESCRIBE`, `SHOW`, catalog queries, or tiny tables (`< tenzza_min_gpu_rows`), plus fatbin compression and symbol stripping (`libtenzza_engine.so` / `libtenzza_engine.dylib`) with zero heavy dependencies (no LibTorch, cuDF, Arrow runtime, or LLVM).
3. **Fast Cold Run & Fast Hot Run Directly on Open Lakehouse Formats**
   On fast NVMe or high-bandwidth object storage, CPU decompression and string decoding dominate cold Parquet queries. TenzzaDB streams compressed pages over PCIe (or zero-copy `mmap` on Apple Silicon UMA) directly into GPU batch decompression and compressed-domain operators — supporting DuckDB, `.tzdb`, local Parquet, and Vortex today, and expanding in Wave A via DuckDB's native `FileSystem` & `SecretManager` (`httpfs`) to `s3://`, `gs://`, `https://`, `hf://`, **DuckLake**, **Apache Iceberg**, multi-process-safe NVMe/VRAM caching, and GPU `COPY ... TO '*.parquet'`.
4. **Built for AI Agents' 29x Fuzzy Trial-and-Error Loops**
   Autonomous data agents issue an order of magnitude more exploratory queries than human analysts: schema profiling, typo probes returning 0 rows, fuzzy value discovery, iterative threshold tweaks, and chained `TEMP TABLE` drill-downs. TenzzaDB pairs DuckDB-exact semantics and silent `auto` CPU fallback today with Wave B agent accelerators: single-pass GPU `SUMMARIZE`, dictionary-domain fuzzy probing (`ILIKE`/`REGEX`/`jaro_winkler_similarity`/`damerau_levenshtein`), `< 1 ms` sound Bloom/Trigram 0-row short-circuit, and 3-tier cross-query reuse (parameterized JIT, filter-bitmap cache, and `TEMP TABLE` VRAM relay).

### Comparison

| Capability | **TenzzaDB** | Stock DuckDB | RAPIDS / cuDF | Sirius / Standalone GPU DBs |
| --- | --- | --- | --- | --- |
| **Integration** | 1-line DuckDB extension (`LOAD tenzza;` / `tenzza.enable()`) | Embedded | Separate DataFrame / Polars API | Linux-only CUDA extension or separate server |
| **GPU Hardware** | **Apple Silicon Metal 4 + NVIDIA CUDA + AMD ROCm** | CPU only | NVIDIA Linux only | Primarily NVIDIA Linux |
| **Good GPU Citizen** | **Unified VRAM headroom, idle auto-trim & `tenzza_reclaim()` (Wave A)** | CPU RAM | Eager RMM pool; heavy VRAM | Flat/decompress-first or dedicated VRAM |
| **Compute on Compressed Data** | **Yes** (`BitPacking` / `RLE` / `FSST` / `LocalDict` / `TransientDict`) | CPU compressed | Mostly flat / decompress-first | Mostly flat / partial |
| **Exceeds VRAM / Unsupported SQL** | **Streaming / LRU eviction + silent DuckDB CPU fallback (`auto`)** | Disk spill | OOM-prone / partial fallback | Fallback bounce or strict SQL subset |
| **Open Lakehouse Formats** | **DuckDB / Parquet / Vortex** (+ Wave A `s3://`/`hf://`/DuckLake/Iceberg) + `.arrow()`/Polars | Yes | Parquet / Arrow | Partial / proprietary storage-first |

---

## Verified Benchmarks

Every number below is empirically measured from committed, reproducible artifacts with `"tuned": "no"` (zero custom tuning env vars) and live independent DuckDB 1.3.0 oracle verification. Planned Wave A–B engineering targets are kept strictly separate in [docs/benchmarks.md](docs/benchmarks.md).

### ClickBench 100M Official Protocol (43 / 43 Queries, 99,997,497 Rows)

| System / Hardware & Cache Mode | Cold Total | Hot Total | Hot Shifted GM | Notes & Artifact |
| --- | ---: | ---: | ---: | --- |
| **TenzzaDB `auto` — AMD Instinct MI325X 256 GB** *(ROCm 10.0, Genuine Cold Disk `43/43 drop_caches=3`)* | **10.47 s** *(11.94 s incl. startup)* | **0.196 s** | **4.36 ms** | `7.84 GB` on disk, `452.76 QPS` (10 conn × 600 s, `0.000` err), 43/43 double-pass Oracle PASS ([JSON](benchmarks/clickbench/results/20261214/digitalocean-mi325x-256gb.json)) |
| **TenzzaDB `auto` — NVIDIA H100 SXM5 80 GB** *(CUDA 13.0, Genuine Cold Disk `43/43 drop_caches=3`)* | **20.39 s** *(24.86 s incl. startup)* | **0.291 s** | **6.38 ms** | `7.84 GB` on disk, `323.28 QPS` (10 conn × 600 s, `0.000` err), 43/43 double-pass Oracle PASS ([JSON](benchmarks/clickbench/results/20261215/digitalocean-h100-80gb.json)) |
| **TenzzaDB `auto` — Local NVIDIA RTX 4090 24 GB** *(CUDA 13.1, Warm OS cache / WSL2)* | **8.10 s** *(persistent: 2.32 s)* | **0.197 s** *(persistent: 0.250 s)* | **4.24 ms** | Persistent 43Q peak VRAM `17.2 GB` (`0` OOM); **34.5x faster** hot total than same-machine 32-core ClickHouse ([JSON](benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json)) |
| **TenzzaDB `auto` — AMD Instinct MI300X 192 GB** *(ROCm 7.2.4, Warm / Genuine Cold Disk)* | **6.06 s** / **18.67 s** | **0.280 s** / **0.283 s** | **5.87 / 5.94 ms** | 43/43 Oracle PASS on both warm OS cache and `drop_caches=3` ([ClickBench README](benchmarks/clickbench/README.md)) |
| **ClickHouse `26.12.1.1868`** *(Same machine as RTX 4090, 32 logical cores, Warm OS cache)* | 9.07 s | 6.780 s | 49.14 ms | Reference baseline ([JSON](benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json)) |

### Generalization, v2 Push-Based Pipeline & Live Apple Silicon M5 Metal 4 Verification

- **Upstream `ClickBench/random/` (`20261112`, 30 unseen LLM SQL queries × 3 repeats × 4 concurrent workers = 90 executions on RTX 4090)**: TenzzaDB (`mode="auto"`) finishes in **`31.054 s`** (`90/90 ok`, 0 errors) vs same-machine 32-core ClickHouse **`49.379 s`** — **`1.59x` faster** wall time, **`2.37x` faster** shifted geomean (`random_gap = 0.4213`), widening **`1.75x <= 2.0x`** (**Production PASS**, wins 23/30 queries; [JSON](benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json)).
- **v2 Push-Based Pipeline RTX 4090 100M Verification**: ClickBench 43Q **`250.39 ms`** (`tenzza_server` TSV 5x-min) / **`256.54 ms`** (Python `tenzza.connect()` 5x-min; commit `aa38b26`, and **`257.33 ms`** best-sum / `263.05 ms` median-sum with `0` fallbacks, `0` evictions, `0` host scalar rows at commit `f88fb7d`), Poison-Corpus Differential Fuzzer **`54/54` PASS** on CUDA (`DS=0` & `DS=1`, commit `eb4e125`), **`11/11` `ctest` PASS**, and zero-hack general execution verified under `TENZZA_DISABLE_SPECIALIZATIONS=1`.
- **Apple Silicon M5 Metal 4 Live Verified (`engine/metal/` -> `libtenzza_engine.dylib`, `macOS arm64` UMA, commit `2d686d6`)**:
  - **Build, ABI & Safety**: `0` warnings under `-Werror`, exact **`184` C ABI exports**, **`11/11` `ctest` PASS**, and **`MTL_SHADER_VALIDATION=1` `3/3` new M5 regression tests PASS** (`0` shader validation faults).
  - **Benchmarks (vs 10-thread DuckDB CPU)**: **ClickBench 43Q @ 10M** `43/43` PASS at **`4.74x` Total** (`2.05x` Pure GM, `CB_Q14` `13.56 ms`); **TPC-H SF10** `22/22` PASS at **`2.06x` Total / `2.42x` Pure GM** (**`Q21` `85.5–101.6 ms`** vs `2,488 ms` prior); **Random 30Q @ 10M** **`30/30` PASS** (`1.44x` Total / `2.06x` Pure GM, `R02` `DS=0` & `DS=1`).

Full methodology, VRAM & binary footprint transparency, and Wave A/B targets: [docs/benchmarks.md](docs/benchmarks.md) · [benchmarks/clickbench/README.md](benchmarks/clickbench/README.md).

---

## Execution Modes & SQL Support

| Mode | Behavior | When to use |
| --- | --- | --- |
| `auto` *(default)* | Runs supported queries or heavy subtrees on GPU; falls back silently to DuckDB CPU on unsupported shapes, tiny tables (`< tenzza_min_gpu_rows`, Wave A), no GPU, or tight VRAM. | Production, interactive analysis & AI agents |
| `gpu` | Requires whole-query GPU execution; raises an explicit error with remediation instead of falling back to CPU. | Benchmarking & strict GPU verification |
| `duckdb` | Runs unmodified DuckDB CPU execution. | Baseline comparison & parity checks |

| Category | GPU-Accelerated Capabilities |
| --- | --- |
| **Scans & Filters** | Numeric/date/timestamp/bool scans, comparisons, `BETWEEN`, `IN`, `IS [NOT] NULL`, ZoneMap row-group pruning, direct local `read_parquet` & `read_vortex` (+ Wave A remote `s3://`/`gs://`/`https://`/`hf://`/`DuckLake`/Iceberg & GPU `COPY ... TO '*.parquet'`) |
| **Strings & Regex** | Equality, `LIKE` / `NOT LIKE` (substring & multi-`%`), unified Thompson NFA regex, 2-pass Unicode case, `LENGTH`, `OCTET_LENGTH`, `SUBSTRING`, `LOWER`/`UPPER`, dictionary/FSST/`DICT_FSST` & Base-257 radix strings (+ Wave B dict-domain fuzzy probing) |
| **Aggregations** | `COUNT(*)`, `COUNT(col)`, `COUNT(DISTINCT col)`, `SUM`, `AVG`, `MIN`, `MAX`, `STDDEV`/`VAR`/`CORR`, `QUANTILE`/`MODE`, `STRING_AGG`/`LIST_AGG`, up to 16-key `GROUP BY`, `L2Radix` high-cardinality GroupBy & bitmask distinct (+ Wave B single-pass `SUMMARIZE`) |
| **Ordering & Limits** | Unbounded multi-key mixed-type `ORDER BY`, `ORDER BY ... LIMIT [OFFSET]`, grouped Top-N, late-materialized `TOP_N` over `JOIN`, unordered `LIMIT` early stop |
| **Joins, Windows & Set Ops** | `INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI`/`MARK`/`SINGLE`/`EXISTS` joins, Range & `ASOF` joins, `TinyAlu` + 87-opcode bytecode VM + async JIT expressions, exact 128-bit `DECIMAL`, full SQL Windows (`RANGE`/`GROUPS`/`EXCLUDE`/`IGNORE NULLS`/`FILTER`), `UNION`/`INTERSECT`/`EXCEPT` (`ALL`) |
| **Complex Plans (`mode="auto"`)** | Bottom-up `FragmentPushdown` offloads eligible leaf sources and streaming fragments to GPU while DuckDB completes outer plans |

Full SQL settings (including Wave A `tenzza_reclaim()`, `tenzza_idle_trim_ms`, `tenzza_vram_headroom_ratio`, `tenzza_min_gpu_rows`, and remote cache controls): [docs/sql-interface.md](docs/sql-interface.md) · [docs/operator-support-matrix.md](docs/operator-support-matrix.md).

---

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="TenzzaDB execution pipeline inside DuckDB" src="docs/assets/architecture-light.svg" width="900">
</picture>
</div>

1. **DuckDB Optimizer Hook & GPU-Aware Planning**: DuckDB owns parsing, binding, catalog/auth (`FileSystem`, `SecretManager`), and logical optimization. TenzzaDB inspects plans over an acyclic 7-directory extension layout (`common/` -> `plan/` -> `{optimizer/, planner/, storage/, abi/}` -> `executor/`), routing whole queries or heavy subtrees onto GPU via 12 pure-C11 ABI headers (`184` exports) or falling back cleanly to DuckDB CPU.
2. **4-Tier Portable Compute Engine (Pure Native C++, Zero Heavy Dependencies)**:
   - *Tier 1 — General Operators*: Branch-free CUB/rocPRIM/MSL tensor primitives + 87-opcode micro-tiled bytecode VM for a cliff-free universal performance floor.
   - *Tier 2 — Direct Compressed-Column & Orthogonal Fusion*: `TinyAlu`, `FixedComp` cursors, `LocalDict`/`TransientDict`, `L2Radix`, `ZeroMat` star joins, and SWAR string kernels.
   - *Tier 3 — Offline Build-Time AOT (TileLang)*: Dense tile/vector kernels generated offline into pure `.cu`/`.hip` and verified byte-exact in CI.
   - *Tier 4 — Runtime Pure-C++ Async JIT (`NVRTC`/`hipRTC`/MSL)*: Non-blocking compilation for deeply nested expressions with 0 ms Tier-1/2 cold fallback.
3. **Unified Good-GPU-Citizen Memory & Compressed Column Store**: Compiles into one portable native library (`libtenzza_engine.so` on Linux CUDA/ROCm; `libtenzza_engine.dylib` on macOS Apple Silicon Metal 4) with ZoneMaps, LRU arbitration, explicit pinning, cooperative cancellation, and Wave A unified idle auto-trim.

Deep dive: [docs/architecture.md](docs/architecture.md).

---

## Self-Evolving Kernel Optimization

TenzzaDB ships with [`.agents/skills/tenzza-evolve/SKILL.md`](.agents/skills/tenzza-evolve/SKILL.md) so coding agents can profile real workloads and evolve portable GPU kernels automatically.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/self-evo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/self-evo-light.svg">
  <img alt="TenzzaDB self-evolving GPU kernel optimization loop" src="docs/assets/self-evo-light.svg" width="900">
</picture>
</div>

- Profiles hotspots (`scripts/evolve/profile_workload.py`) and develops portable CUDA/ROCm/Metal kernels in isolated Git worktrees.
- Red-teams edge cases (skew, NULLs, NaN/Inf, wide UTF-8 strings) and locks minimized regressions into tests.
- Verifies every candidate via the trusted-base gate (`scripts/evolve/verify_candidate.py`): clean build & anti-hack lint, DuckDB oracle parity, unseen renamed SQL generalization, and measured GPU speedup.

---

## Scope & Roadmap

TenzzaDB evolves in four incremental waves on top of the v2 push-based pipeline & Apple Silicon Metal 4 foundation (with **no** GPU vector index / point-lookup vector search — VRAM stays 100% reserved for compressed columnar OLAP and agent exploration):

- **Wave A (Foundation, Packaging & Remote Cold Run)**: Unified 7-pool `PoolReclaimRegistry` + live VRAM headroom + `tenzza_idle_trim_ms` auto-trim + `tenzza_reclaim()`; fatbin compression & link-time extension stripping; `< 10 ms` lazy `LOAD tenzza;` & observer-safe 26-column `tenzza_status()`; DuckDB `FileSystem`/`SecretManager` remote `s3://`/`gs://`/`https://`/`hf://`/`DuckLake` Cold Run + multi-process-safe NVMe/VRAM cache; allowlisted GPU `COPY ... TO '*.parquet'`; DuckDB latest-stable ABI & dual-track Community Extension / `ext.tenzzadb.io` / PyPI distribution.
- **Wave B (29x AI Agent Fuzzy Trial-and-Error Engine)**: Single-pass GPU fused `SUMMARIZE`; unique-dictionary-domain fuzzy probing (`ILIKE`/`LIKE`/`REGEX`/`jaro*`/`damerau_levenshtein`) + `DISTINCT ... LIMIT K` early stop; `< 1 ms` sound Bloom/Trigram 0-row short-circuit & streaming `LIMIT K`; 3-tier cross-query reuse (L1 parameterized JIT, L2 async-safe `FilterBitmapCache`, L3 `TEMP TABLE` VRAM relay); `UNNEST`, `RECURSIVE_CTE`, `SAMPLE`, flat `LIST` lambdas, and native DuckDB `json` extension path extraction.
- **Wave C (Wide Backtesting, LLM UDF Subtree Pushdown & AI Zero-Copy)**: Window Sort Sharing, guaranteed inner-subtree GPU pushdown beneath outer volatile/LLM UDFs (`flock`/`ai`), `DLPack` / `Arrow C Device Interface` zero-copy export, and broad Apple Silicon UMA `newBufferWithBytesNoCopy` expansion.
- **Wave D (Multi-Agent Concurrency, What-If & Single-Node Multi-GPU)**: Millisecond `client.interrupted` preemption, per-query VRAM quotas, true multi-stream concurrency, base+delta What-If overlays, Phase-4 single-node multi-GPU (`2x–8x` NVLink/xGMI), and native Windows CUDA builds.

Full tracker & permanent non-scope boundaries: [docs/roadmap.md](docs/roadmap.md).

---

## Developer & Build from Source

<details open>
<summary>Build from source (Linux CUDA / AMD ROCm / macOS Apple Silicon / CPU-only) &amp; CLI usage</summary>

**Requirements**: Python `3.11+` · DuckDB `1.3.0` (v2 baseline; upgrading to latest stable in Wave A) · NVIDIA CUDA (`sm_75`–`sm_90`), AMD ROCm (`gfx90a`/`gfx942`/`gfx1100`), or Apple Silicon Metal 4 (`macOS arm64`) · CPU-only hosts supported via `make setup CPU=1`.

```bash
git clone https://github.com/TenzzaLab/TenzzaDB.git
cd TenzzaDB
make setup        # CPU-only host: make setup CPU=1
make build        # auto-detects local CUDA, ROCm, or Apple Metal (multi-arch: make build-release-fatbin)
```

This builds `engine/build/libtenzza_engine.so` (or `libtenzza_engine.dylib` on macOS) and `extension/build/release/extension/tenzza/tenzza.duckdb_extension`.

```bash
# Run SQL via the built-in CLI
.venv/bin/tenzza sql --database analytics.duckdb --read-only --format table --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

```python
# Per-connection attach (without hooking global duckdb.connect)
con = duckdb.connect("analytics.duckdb", read_only=True, config={"allow_unsigned_extensions": "true"})
tenzza.load(con, mode="auto", device="auto")

# Or one-line helper returning a native duckdb.DuckDBPyConnection
con = tenzza.connect("analytics.duckdb", mode="auto", device="auto", read_only=True)
```

In SQL, explicit column pinning is available via `CALL tenzza_pin('events')`, `CALL tenzza_pin('events', ['url', 'amount'])`, and `CALL tenzza_unpin('events')`.

</details>

```bash
make lint               # static anti-hack, ROCm portability, hygiene, and TileLang codegen sync checks
make verify-quick       # fast unit, C ABI, differential, plan-fuzz, and regression gate
make verify-packaging   # portable $ORIGIN RPATH, zero-heavy-dependency, and C ABI checks
```

- Contributing & kernel guide: [CONTRIBUTING.md](CONTRIBUTING.md) · [docs/extending-kernels.md](docs/extending-kernels.md)
- Reference docs: [SQL interface](docs/sql-interface.md) · [Benchmarks](docs/benchmarks.md) · [Troubleshooting](docs/troubleshooting.md) · [Docs index](docs/README.md) · [Release staging blueprint](docs/github-about-and-website-staging.md)
- Policies: [SUPPORT.md](SUPPORT.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) · [CITATION.cff](CITATION.cff)

<details>
<summary>Citation (BibTeX)</summary>

```bibtex
@software{tenzzadb2026,
  title   = {TenzzaDB: A Portable GPU Runtime Extension for DuckDB},
  author  = {{TenzzaLab}},
  year    = {2026},
  url     = {https://github.com/TenzzaLab/TenzzaDB},
  license = {Apache-2.0}
}
```

</details>

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright TenzzaLab.
