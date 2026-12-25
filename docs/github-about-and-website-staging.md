# GitHub `About`, `TenzzaLab/tenzzadb-website` Staging Spec & `WA-10` Truthfulness Gate

> **Staging Status: STRICTLY LOCAL-ONLY (`WA-S6`)**
> Do **NOT** apply GitHub `About` edits, merge `work/wa-s6` into public `main`, push to any remote, or deploy `TenzzaLab/tenzzadb-website` until **every item** in the [`WA-10` Release-Staging Truthfulness Gate Checklist](#4-wa-10-release-staging-truthfulness-gate-checklist) passes at `WA-DELIVERY`.

---

## 1. GitHub Repository `About` Copy (Exact Staged Payload)

Target repository: `https://github.com/TenzzaLab/TenzzaDB`

- **Description** *(244 chars, <= 350-char GitHub limit)*:
  ```text
  Lightweight, VRAM-friendly GPU runtime extension for DuckDB (Apple Silicon Metal 4 · NVIDIA CUDA · AMD ROCm). One line (LOAD tenzza;) turns your idle Mac or AI cluster GPU into a fast cold & hot Parquet/DuckLake engine for AI agents' 29x loops.
  ```
- **Website URL**:
  - Staging / GitHub Pages URL: `https://tenzzalab.github.io/tenzzadb-website/`
  - Custom domain (switch once DNS + TLS return HTTP 200): `https://tenzzadb.io`
- **Topics** *(14 curated topics, <= 20-topic GitHub limit)*:
  ```text
  duckdb, duckdb-extension, gpu, cuda, rocm, apple-silicon, metal, olap, parquet, ducklake, iceberg, ai-agents, analytics, cpp
  ```
- **Social Preview Headline / Tagline**:
  > *"PyTorch has CUDA. Now DuckDB has Tenzza — wake the idle GPU already on your desk or in your AI cluster."*

---

## 2. Sibling Repository `TenzzaLab/tenzzadb-website` (Astro) Component & Data Staging Spec

The canonical website source lives in the **separate sibling repository `TenzzaLab/tenzzadb-website`** (Astro static site), **never** inside `/website/` of this repository.

### 2.1 Component Architecture & Section Contract

```text
TenzzaLab/tenzzadb-website/
├── src/
│   ├── components/
│   │   ├── TruthfulnessBanner.astro       # Build-time guard: hides/marks pre-release install commands unless PUBLIC_RELEASE_LIVE=true
│   │   ├── HeroDropInTabs.astro           # Interactive one-click copy tabs x platform selector
│   │   ├── AgentLoopTimeline.astro        # 29x AI Agent trial-and-error workflow timeline (explicitly labeled illustrative Wave B vs measured)
│   │   ├── GoodGpuCitizenDiagram.astro    # Compressed-domain PCIe/UMA + 7-pool PoolReclaimRegistry + PyTorch/vLLM coexistence diagram
│   │   └── HardwareScoreboard.astro       # Measured multi-GPU scoreboard driven 100% by src/data/benchmarks.json
│   ├── data/
│   │   ├── installCommands.ts             # Platform x entrypoint copy snippets synced with README.md
│   │   └── benchmarks.json                # Typed schema-validated telemetry exported from TenzzaDB/benchmarks/clickbench/results/
│   └── pages/
│       ├── index.astro                    # English primary landing page
│       └── zh-cn/index.astro              # Simplified Chinese mirror synced with README.zh-CN.md
```

### 2.2 Per-Component Content & Truthfulness Contract

1. **`HeroDropInTabs.astro` (Interactive One-Line Drop-In Tabs)**
   - **Hero Headline**: *"PyTorch has CUDA. Now DuckDB has Tenzza."*
   - **Subheadline**: *"Wake the idle GPU already in your MacBook or AI cluster — zero new hardware, zero SQL rewrite, zero data migration."*
   - **Entrypoint Tabs**:
     - `DuckDB SQL`:
       - `macOS Apple Silicon (Metal 4)`: `INSTALL tenzza FROM community; LOAD tenzza;`
       - `Linux NVIDIA CUDA`: `INSTALL tenzza FROM 'https://ext.tenzzadb.io'; LOAD tenzza;` *(or thin bridge via `community` + engine wheel)*
       - `Linux AMD ROCm`: `INSTALL tenzza FROM 'https://ext.tenzzadb.io'; LOAD tenzza;`
     - `Python & Polars`: `pip install tenzza` -> `import duckdb, tenzza; tenzza.enable(); duckdb.sql("SELECT ... FROM 'events.parquet'").pl()`
     - `Claude Code / Codex / MCP`: 3-line `AGENTS.md` / DuckDB MCP drop-in snippet matching `README.md`.
   - **Truthfulness Guard (`TruthfulnessBanner.astro`)**: Reads `import.meta.env.PUBLIC_RELEASE_LIVE`. While `false` (staging preview), renders an explicit staging banner linking to source builds and blocks production deploy workflows.

2. **`AgentLoopTimeline.astro` (29x AI Agent Trial-and-Error Timeline)**
   - Visualizes the canonical 6-stage exploratory loop on `s3://acme-lake/events_100m.parquet` from the accepted architecture discussion:
     - `Step 0`: `LOAD tenzza; DESCRIBE ...` -> Wave A `< 10 ms` lazy init (`0` GPU wake, `LAZY_READY`).
     - `Step 1`: `SUMMARIZE SELECT * FROM ...` -> Wave A remote `FileSystem` coalesced Range-GET + NVMe cache + Wave B single-pass GPU `SUMMARIZE`.
     - `Step 2`: Typo probe returning 0 rows -> Wave B `< 1 ms` sound Bloom/Trigram 0-row short-circuit (`0` false negatives).
     - `Step 3`: `ILIKE` / `jaro_winkler_similarity` enum discovery -> Wave B unique-dictionary-domain fuzzy probing.
     - `Step 4–15`: Iterative threshold & group-by tweaks -> Wave B L1 parameterized JIT (`0` recompiles) + L2 async-safe `FilterBitmapCache`.
     - `Step 16+`: `CREATE TEMP TABLE failed_traces AS ...` -> Wave B L3 `TEMP TABLE` VRAM relay (`0` repeated H2D bytes) + Wave A GPU `COPY ... TO 's3://.../curated.parquet'`.
   - **Mandatory Labeling Rule**: Every Wave A / Wave B step latency that is not yet backed by a committed JSON artifact MUST render an explicit `Target (Wave A)` / `Target (Wave B — Illustrative)` badge and MUST NEVER be styled as an already-measured benchmark result.

3. **`GoodGpuCitizenDiagram.astro` (Compressed-Domain + Coexistence Visual)**
   - Shows the 4 pillars side-by-side:
     - Compressed pages across PCIe / Apple Silicon UMA zero-copy `mmap` -> GPU batch decompression & compressed-domain compute (`3x–6x` effective VRAM amplification vs flat columns).
     - Unified 7-pool `PoolReclaimRegistry` (`MemoryArbitrator`, `ScratchArenaPool`, `FastPool`, `CodecWorkspacePool`, `ZstdScratchPool`, `LocalDict`/`TzdbCodec`, `ColumnStore` LRU) with zero startup pre-warm.
     - Live free-VRAM headroom (`tenzza_vram_headroom_ratio = 0.85`), idle auto-trim (`tenzza_idle_trim_ms = 5000`), and on-demand `SELECT * FROM tenzza_reclaim()`.
     - Cooperative LRU yield alongside PyTorch / vLLM + silent `auto` DuckDB CPU fallback (`0` sibling OOMs, `0` broken SQL).

4. **`HardwareScoreboard.astro` & `src/data/benchmarks.json` Contract**
   - Every card in `src/data/benchmarks.json` MUST include `"status": "measured" | "pending_wave_a_run"`, `"artifact_path"`, `"drop_caches"`, and `"oracle_verified"` so the Astro build fails CI if any `"pending_wave_a_run"` entry tries to display a fabricated numeric latency.
   - Initial verified `"status": "measured"` dataset (exact figures from `TenzzaDB/benchmarks/clickbench/results/` & repo commit `b80c773`):

```json
{
  "schema_version": 1,
  "cards": [
    {
      "id": "mi325x-clickbench-100m",
      "platform": "AMD Instinct MI325X 256 GB (ROCm 10.0)",
      "workload": "ClickBench 100M (43/43, tuned=no)",
      "status": "measured",
      "drop_caches": true,
      "cold_total_s": 10.4734,
      "cold_incl_startup_s": 11.9354,
      "hot_total_s": 0.1960,
      "hot_shifted_gm_ms": 4.36,
      "concurrent_qps": 452.762,
      "data_size_gb": 7.84,
      "startup_time_s": 0.034,
      "oracle_verified": "43/43 double-pass DuckDB 1.3.0 PASS",
      "artifact_path": "benchmarks/clickbench/results/20261214/digitalocean-mi325x-256gb.json"
    },
    {
      "id": "h100-clickbench-100m",
      "platform": "NVIDIA H100 SXM5 80 GB (CUDA 13.0)",
      "workload": "ClickBench 100M (43/43, tuned=no)",
      "status": "measured",
      "drop_caches": true,
      "cold_total_s": 20.3916,
      "cold_incl_startup_s": 24.8636,
      "hot_total_s": 0.2908,
      "hot_shifted_gm_ms": 6.38,
      "concurrent_qps": 323.280,
      "data_size_gb": 7.84,
      "startup_time_s": 0.104,
      "oracle_verified": "43/43 double-pass DuckDB 1.3.0 PASS",
      "artifact_path": "benchmarks/clickbench/results/20261215/digitalocean-h100-80gb.json"
    },
    {
      "id": "rtx4090-clickbench-100m",
      "platform": "NVIDIA RTX 4090 24 GB (CUDA 13.1, WSL2)",
      "workload": "ClickBench 100M (43/43, tuned=no)",
      "status": "measured",
      "drop_caches": false,
      "cold_total_s": 8.1018,
      "persistent_cold_total_s": 2.3225,
      "hot_total_s": 0.1966,
      "persistent_hot_total_s": 0.2499,
      "hot_shifted_gm_ms": 4.24,
      "persistent_peak_vram_gb": 17.2,
      "vs_same_machine_clickhouse_hot_x": 34.5,
      "oracle_verified": "43/43 DuckDB 1.3.0 PASS (0 fallbacks)",
      "artifact_path": "benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json",
      "secondary_sources": [
        "benchmarks/clickbench/README.md",
        "benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json"
      ]
    },
    {
      "id": "rtx4090-random-30q",
      "platform": "NVIDIA RTX 4090 24 GB vs ClickHouse 26.12 (32 cores)",
      "workload": "ClickBench/random/ (30 unseen LLM SQL x 3 x 4 workers = 90 execs)",
      "status": "measured",
      "tenzza_wall_s": 31.054,
      "clickhouse_wall_s": 49.379,
      "random_gm_speedup_x": 2.37,
      "widening_ratio": 1.75,
      "verdict": "Production PASS (<= 2.0x)",
      "artifact_path": "benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json"
    },
    {
      "id": "mi300x-clickbench-100m",
      "platform": "AMD Instinct MI300X 192 GB (ROCm 7.2.4)",
      "workload": "ClickBench 100M (43/43, tuned=no)",
      "status": "measured",
      "drop_caches": true,
      "cold_total_s": 18.670,
      "warm_os_cold_total_s": 6.058,
      "hot_total_s": 0.283,
      "warm_os_hot_total_s": 0.280,
      "hot_shifted_gm_ms": 5.94,
      "oracle_verified": "43/43 DuckDB 1.3.0 PASS",
      "artifact_path": "benchmarks/clickbench/README.md"
    },
    {
      "id": "apple-m5-metal4-tpch-sf10",
      "platform": "Apple Silicon M5 (macOS arm64, Metal 4 UMA)",
      "workload": "TPC-H SF10 Compressed Residency",
      "status": "measured",
      "pure_gm_speedup_x": 5.16,
      "evictions": 0,
      "oracle_verified": "ctest 9/9, MTL_SHADER_VALIDATION=1 0 errors, 184 C ABI syms",
      "artifact_path": "git:b80c773"
    },
    {
      "id": "apple-m5-clickbench-parquet-cold",
      "platform": "Apple Silicon M5 (macOS arm64, Metal 4 UMA)",
      "workload": "ClickBench 100M & Cold Parquet Suite",
      "status": "pending_wave_a_run",
      "notes": "Populate strictly from committed M5 JSON artifacts at WA-DELIVERY; do not render unverified numbers."
    }
  ]
}
```

---

## 3. Stale Untracked `/home/hzhang/code/TQEX/website/` Cleanup Note (Execute at `WA-DELIVERY`)

- **Background**: The primary development checkout at `/home/hzhang/code/TQEX/website/` holds stale untracked Astro build remnants (`.astro/`, `dist/`, `node_modules/`). It is **not** tracked in Git (ignored via `/website/` in `.gitignore`) and is **not** the canonical Astro source (which lives in `TenzzaLab/tenzzadb-website`).
- **Execution Window**: **Do NOT remove during `WA-S6`.** Execute cleanly during **`WA-DELIVERY`** once `WA-S7c` packaging completes and `TenzzaLab/tenzzadb-website` staging is verified:
  1. Confirm zero tracked files exist under `/home/hzhang/code/TQEX/website/` (`git -C /home/hzhang/code/TQEX ls-files website` returns empty).
  2. Confirm no unique uncommitted source files exist outside build remnants (`.astro/`, `dist/`, `node_modules/`).
  3. Remove the stale untracked directory `/home/hzhang/code/TQEX/website/` and verify `git -C /home/hzhang/code/TQEX status --short` remains clean.

---

## 4. `WA-10` Release-Staging Truthfulness Gate Checklist

Every gate below is **mandatory (GO / NO-GO)** before pushing any branch, merging `work/wa-s6` into public `main`, updating GitHub `About`, or deploying `TenzzaLab/tenzzadb-website` with `PUBLIC_RELEASE_LIVE=true`:

| # | Gate | Exact Verification Command / Signal | Status |
|---|---|---|---|
| **1** | **DuckDB Community Extension (`osx_arm64` & `linux_amd64`) HTTP 200 + Clean-Room Smoke** | `curl -fsSI` on Community Extension repository metadata/artifact URLs returns **HTTP 200**; clean-room `duckdb` CLI succeeds with `INSTALL tenzza FROM community; LOAD tenzza; SELECT support_code FROM tenzza_status();` (`< 10 ms`, `LAZY_READY` / `MISSING_ENGINE_LIBRARY` / `NO_GPU_DEVICE`, `0` network I/O on `LOAD`; `osx_arm64 <= 18 MB .gz`, `linux_amd64 <= 15 MB .gz`). | `[ ] Pending WA-09` |
| **2** | **Official Extension Repo (`https://ext.tenzzadb.io`) HTTP 200 + Clean-Room Smoke** | `curl -fsSI https://ext.tenzzadb.io/...` returns **HTTP 200** for full multi-SM CUDA (`sm_75;80;86;89;90+compute_90`) and AMD ROCm (`tenzza-rocm`, `gfx90a;942;1100`) artifacts; clean-room `duckdb` CLI passes `INSTALL tenzza FROM 'https://ext.tenzzadb.io'; LOAD tenzza;` and runs a GPU Parquet query with `selected_engine = 'tenzza'`. | `[ ] Pending WA-09` |
| **3** | **PyPI (`pip install tenzza`) HTTP 200 + Clean-Room Venv Smoke** | `curl -fsSI https://pypi.org/project/tenzza/` returns **HTTP 200**; compact CUDA wheel `< 100 MB` with exact `duckdb==<exact_ver>` pin and zero mandatory `pandas`/`sqlglot`; clean-room `python -m venv` + `pip install tenzza` succeeds and executes `import duckdb, tenzza; tenzza.enable(); duckdb.sql("SELECT 1").fetchall()` cleanly (no `6GB` clamp, untouched `OMP_NUM_THREADS`/`MKL_NUM_THREADS`). | `[ ] Pending WA-09` |
| **4** | **Zero Unverified Benchmark Numbers** | Every numeric figure in `README.md`, `README.zh-CN.md`, `docs/benchmarks.md`, and `TenzzaLab/tenzzadb-website/src/data/benchmarks.json` maps 1-to-1 to a committed reproducible artifact (`status == "measured"`), with Wave A–D targets explicitly labeled as planned targets. | `[x] Verified (WA-S6)` |
| **5** | **Repo Documentation, Lint & Line-Ending Gates** | `PYTHONPATH=python:. .venv/bin/python -m pytest -v tests/test_documentation.py`, `make lint REQUIRE_CODEGEN=0`, and `git diff --check` all pass with `0` failures and `crlf=0`. | `[x] Verified (WA-S6)` |
| **6** | **Stale `/home/hzhang/code/TQEX/website/` Removed** | Stale untracked build remnants deleted at `WA-DELIVERY` and confirmed absent before public release tag. | `[ ] Pending WA-DELIVERY` |
| **7** | **Public Release Publish (Only After Gates 1–6 PASS)** | Merge `work/wa-s6` into `main`, apply Section 1 GitHub `About` description + topics, and deploy `TenzzaLab/tenzzadb-website` with `PUBLIC_RELEASE_LIVE=true`. | `[ ] Blocked on Gates 1–6` |
