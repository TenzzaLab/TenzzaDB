# GitHub `About`, `TenzzaLab/tenzzadb-website` Staging Spec & `WA-10` Truthfulness Gate

> **Staging Status: LOCAL-ONLY UNTIL RELEASE APPROVAL**
> `README.md`, `README.zh-CN.md`, and `TenzzaLab/tenzzadb-website` (`feat/agent-era-rewrite`) are written to be **100% truthful if published today** — working source-build commands are presented upfront while all Wave A prebuilt install commands (`INSTALL tenzza FROM community`, `ext.tenzzadb.io`, `pip install tenzza`) are explicitly badged as **`Wave A (In Progress)`**. Do **NOT** drop the `Wave A (In Progress)` badges or claim live prebuilt packages until **every item** in the [`WA-10` Release-Staging Truthfulness Gate Checklist](#4-wa-10-release-staging-truthfulness-gate-checklist) passes at `WA-DELIVERY`.

---

## 1. GitHub Repository `About` Copy (Exact Staged Payload)

Target repository: `https://github.com/TenzzaLab/TenzzaDB`

- **Description** *(244 chars, <= 350-char GitHub limit)*:
  ```text
  Lightweight, VRAM-friendly GPU runtime extension for DuckDB (Apple Silicon Metal 4 · NVIDIA CUDA · AMD ROCm). One line (LOAD tenzza;) turns your idle Mac or AI cluster GPU into a fast cold & hot Parquet/DuckLake engine for AI agents' 29x loops.
  ```
- **Website URL**:
  - GitHub Pages URL: `https://tenzzalab.github.io/tenzzadb-website/`
  - Custom domain (switch once DNS + TLS return HTTP 200): `https://tenzzadb.io`
- **Topics** *(14 curated topics, <= 20-topic GitHub limit)*:
  ```text
  duckdb, duckdb-extension, gpu, cuda, rocm, apple-silicon, metal, olap, parquet, ducklake, iceberg, ai-agents, analytics, cpp
  ```
- **Social Preview Headline / Tagline**:
  > *"PyTorch has CUDA. Now DuckDB has Tenzza — wake the idle GPU already on your desk or in your AI cluster."*

---

## 2. Sibling Repository `TenzzaLab/tenzzadb-website` (Zero-Build Static Bilingual Architecture)

The canonical website source lives in the **separate sibling repository `TenzzaLab/tenzzadb-website`** (deployed directly via **GitHub Pages** with **zero build step**, zero bundler, and zero npm runtime dependencies), **never** inside `/website/` of this repository.

### 2.1 Real Static File Layout

```text
TenzzaLab/tenzzadb-website/
├── index.html          # Bilingual (data-en / data-zh) 5-view static HTML5 app (#/, #/design, #/storage, #/example, #/performance)
├── styles.css          # Responsive typography, light/dark CSS tokens, tab/pillar/timeline/scoreboard styles
├── site.js             # Hash router + aliases, EN/中文 switcher, light/dark theme persistence, keyboard tabs, clipboard copy
├── mascot.webp         # Original TenzzaDB red-panda mascot (light theme)
├── mascot-dark.webp    # Original TenzzaDB red-panda mascot (dark theme)
├── inter-latin.woff2   # Local Inter variable font (zero third-party CDN requests)
├── FONT-LICENSE.txt    # Inter font license
└── README.md           # Local preview command (python3 -m http.server) and verified benchmark provenance
```

### 2.2 Section & Truthfulness Contract (`feat/agent-era-rewrite`)

1. **Hero & Core Narrative (`EN` + `中文`)**:
   - Tagline: **"PyTorch has CUDA. Now DuckDB has Tenzza."** / **「PyTorch 有 CUDA，现在 DuckDB 有了 Tenzza。」**
   - Positioning: Wake the idle GPU already on your desk (**Apple Silicon MacBook Metal 4**) or in your AI cluster (**NVIDIA CUDA · AMD ROCm**) — zero new hardware, zero SQL rewrite, zero data migration.
   - Preserves `mascot.webp` / `mascot-dark.webp`, `inter-latin.woff2`, light/dark toggle (`localStorage`), and `EN` / `中文` toggle (`data-en` / `data-zh` pairs with zero child-clobbering nodes).
2. **Interactive Drop-In Quickstart Tabs (`DuckDB SQL`, `Python & Polars`, `AI Agent / MCP`)**:
   - Keyboard-accessible (`role="tablist"`, `ArrowLeft`/`ArrowRight`/`Home`/`End`) with one-click clipboard copy (`aria-live="polite"` feedback).
   - **Truthfulness Split**: Each tab presents **`Working Today · Source Build`** (`git clone && make setup && make build`, `import tenzza; tenzza.enable()`, `.venv/bin/tenzza sql`, `AGENTS.md` instructions) side-by-side with **`Wave A (In Progress)`** 1-line installs (`INSTALL tenzza FROM community; LOAD tenzza;`, `INSTALL tenzza FROM 'https://ext.tenzzadb.io'; LOAD tenzza;`, `pip install tenzza`) so visitors never hit a 404 command.
3. **Why TenzzaDB — 5 Product Pillars & 6-Step AI Agent 29x Loop**:
   - Covers (1) Zero-Procurement Idle GPU Wakeup (`184`-symbol pure-C11 ABI, Metal 4 + CUDA + ROCm, zero PyTorch/cuDF/Arrow bloat), (2) Good GPU Citizen (`3x–6x` compressed-domain VRAM amplification + Wave A unified 7-pool reclaim & idle auto-trim), (3) Cold Run & Hot Run Both Fast (ZoneMap/Bloom pruning, `io_uring`/DMA, Apple UMA zero-copy `mmap`), (4) AI Agents' 29x Trial-and-Error Loops (6-step workflow `LOAD/DESCRIBE` -> `SUMMARIZE` -> 0-row short-circuit -> dict-domain fuzzy probing -> L1/L2 iterative drill-down -> L3 `TEMP TABLE` relay), and (5) 100% DuckDB Bit-Exact Semantics & Anti-Hack Verified (`54/54` Poison-Corpus Differential Fuzzer PASS on NVIDIA CUDA `git:eb4e125`, live Apple Silicon M5 Metal 4 `11/11` `ctest` + `MTL_SHADER_VALIDATION=1` `0` faults `git:2d686d6`, `TENZZA_DISABLE_SPECIALIZATIONS=1`), plus explicit permanent non-scope (no GPU vector indexing, no proprietary format lock-in).
   - Every Wave A/B capability carries an explicit `Wave A Target` / `Wave B Target` badge distinct from `Measured` / `Working Today` items.
4. **Empirically Verified Hardware Scoreboard (`#/performance` & Home Preview)**:
   - Every numeric figure maps 1-to-1 to a committed `TenzzaDB` artifact or live hardware verification commit (`status == "measured"`), summarized in the schema-checked manifest below:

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
      "id": "rtx4090-v2-push-pipeline-100m",
      "platform": "NVIDIA RTX 4090 24 GB (v2 Push-Based Pipeline)",
      "workload": "ClickBench 43Q 100M + Poison Fuzzer + Anti-Hack",
      "status": "measured",
      "clickbench_43q_server_5xmin_ms": 250.39,
      "clickbench_43q_python_5xmin_ms": 256.54,
      "clickbench_43q_best_sum_ms_f88fb7d": 257.33,
      "poison_fuzzer_cuda": "54/54 PASS (DS=0 & DS=1, git:eb4e125)",
      "ctest": "11/11 PASS",
      "anti_hack": "TENZZA_DISABLE_SPECIALIZATIONS=1 verified",
      "artifact_path": "git:aa38b26",
      "secondary_sources": [
        "git:f88fb7d",
        "git:eb4e125"
      ]
    },
    {
      "id": "rtx4090-random-30q-concurrent",
      "platform": "NVIDIA RTX 4090 24 GB vs ClickHouse 26.12 (32 cores)",
      "workload": "ClickBench/random/ (30 unseen LLM SQL x 3 x 4 workers = 90 execs)",
      "status": "measured",
      "tenzza_wall_s": 31.054,
      "clickhouse_wall_s": 49.379,
      "wall_speedup_x": 1.59,
      "random_gm_speedup_x": 2.37,
      "widening_ratio": 1.75,
      "wins": "23/30",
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
      "in_memory_hot_total_s": 0.158207,
      "hot_shifted_gm_ms": 5.94,
      "oracle_verified": "43/43 DuckDB 1.3.0 PASS",
      "artifact_path": "benchmarks/clickbench/results/20261206/digitalocean-mi300x-192gb.json",
      "secondary_sources": [
        "benchmarks/clickbench/README.md"
      ]
    },
    {
      "id": "apple-m5-metal4-live",
      "platform": "Apple Silicon M5 (macOS arm64, Metal 4 UMA)",
      "workload": "CTest + Metal Shader Validation + ClickBench 10M + TPC-H SF10 + Random 30Q @ 10M",
      "status": "measured",
      "metal_shader_validation": "MTL_SHADER_VALIDATION=1 3/3 new M5 regression tests PASS (0 faults)",
      "ctest": "11/11 PASS",
      "c_abi_exports": 184,
      "build_warnings": "0 (-Werror)",
      "clickbench_10m_total_speedup_x": 4.74,
      "clickbench_10m_pure_gm_speedup_x": 2.05,
      "clickbench_10m_cb_q14_ms": 13.56,
      "tpch_sf10_total_speedup_x": 2.06,
      "tpch_sf10_pure_gm_speedup_x": 2.42,
      "tpch_sf10_q21_ms_range": "85.5-101.6",
      "random_30q_10m": "30/30 PASS (1.44x Total / 2.06x Pure GM, R02 DS=0 & DS=1)",
      "artifact_path": "git:2d686d6"
    },
    {
      "id": "apple-m5-clickbench-100m-parquet-cold",
      "platform": "Apple Silicon M5 (macOS arm64, Metal 4 UMA)",
      "workload": "ClickBench 100M & Remote Cold Parquet Suite",
      "status": "pending_wave_a_run",
      "notes": "Populate strictly from committed M5 100M JSON artifacts at WA-DELIVERY; do not render unverified numbers."
    }
  ]
}
```

---

## 3. Stale Untracked `/home/hzhang/code/TQEX/website/` Cleanup Note (Execute at `WA-DELIVERY`)

- **Background**: The primary development checkout at `/home/hzhang/code/TQEX/website/` holds legacy untracked build remnants (`.astro/`, `dist/`, `node_modules/`). It is **not** tracked in Git (ignored via `/website/` in `.gitignore`) and is **not** the canonical website source (which is the zero-build static bilingual site in sibling repo `TenzzaLab/tenzzadb-website`).
- **Execution Window**: Execute cleanly during **`WA-DELIVERY`** once `WA-S7c` packaging completes:
  1. Confirm zero tracked files exist under `/home/hzhang/code/TQEX/website/` (`git -C /home/hzhang/code/TQEX ls-files website` returns empty).
  2. Confirm no unique uncommitted source files exist outside build remnants (`.astro/`, `dist/`, `node_modules/`).
  3. Remove the stale untracked directory `/home/hzhang/code/TQEX/website/` and verify `git -C /home/hzhang/code/TQEX status --short` remains clean.

---

## 4. `WA-10` Release-Staging Truthfulness Gate Checklist

Every gate below is **mandatory (GO / NO-GO)** before removing the `Wave A (In Progress)` labels from `README.md`, `README.zh-CN.md`, or `TenzzaLab/tenzzadb-website`, updating GitHub `About` to claim live 1-line installs, or tagging the Wave A public release:

| # | Gate | Exact Verification Command / Signal | Status |
|---|---|---|---|
| **1** | **DuckDB Community Extension (`osx_arm64` & `linux_amd64`) HTTP 200 + Clean-Room Smoke** | `curl -fsSI` on Community Extension repository metadata/artifact URLs returns **HTTP 200**; clean-room `duckdb` CLI succeeds with `INSTALL tenzza FROM community; LOAD tenzza; SELECT support_code FROM tenzza_status();` (`< 10 ms`, `LAZY_READY` / `MISSING_ENGINE_LIBRARY` / `NO_GPU_DEVICE`, `0` network I/O on `LOAD`; `osx_arm64 <= 18 MB .gz`, `linux_amd64 <= 15 MB .gz`). | `[ ] Pending WA-09` |
| **2** | **Official Extension Repo (`https://ext.tenzzadb.io`) HTTP 200 + Clean-Room Smoke** | `curl -fsSI https://ext.tenzzadb.io/...` returns **HTTP 200** for full multi-SM CUDA (`sm_75;80;86;89;90+compute_90`) and AMD ROCm (`tenzza-rocm`, `gfx90a;942;1100`) artifacts; clean-room `duckdb` CLI passes `INSTALL tenzza FROM 'https://ext.tenzzadb.io'; LOAD tenzza;` and runs a GPU Parquet query with `selected_engine = 'tenzza'`. | `[ ] Pending WA-09` |
| **3** | **PyPI (`pip install tenzza`) HTTP 200 + Clean-Room Venv Smoke** | `curl -fsSI https://pypi.org/project/tenzza/` returns **HTTP 200**; compact CUDA wheel `< 100 MB` with exact `duckdb==<exact_ver>` pin and zero mandatory `pandas`/`sqlglot`; clean-room `python -m venv` + `pip install tenzza` succeeds and executes `import duckdb, tenzza; tenzza.enable(); duckdb.sql("SELECT 1").fetchall()` cleanly (no `6GB` clamp, untouched `OMP_NUM_THREADS`/`MKL_NUM_THREADS`). | `[ ] Pending WA-09` |
| **4** | **Zero Unverified Benchmark Numbers & Honest Install Labeling** | Every numeric figure in `README.md`, `README.zh-CN.md`, `docs/benchmarks.md`, and `TenzzaLab/tenzzadb-website/index.html` maps 1-to-1 to a committed artifact or live verified commit (`status == "measured"`), and all Wave A/B installs & accelerators remain explicitly badged until live. | `[x] Verified (side-wa-s6)` |
| **5** | **Repo Documentation, Lint & Website Static/HTTP Gates** | `PYTHONPATH=python:. .venv/bin/python -m pytest -v tests/test_documentation.py`, `make lint REQUIRE_CODEGEN=0`, `git diff --check` (`crlf=0`), `node --check site.js`, and local HTTP 200 verification on `tenzzadb-website` all pass with `0` failures. | `[x] Verified (side-wa-s6)` |
| **6** | **Stale `/home/hzhang/code/TQEX/website/` Removed** | Stale untracked build remnants deleted at `WA-DELIVERY` and confirmed absent before public release tag. | `[ ] Pending WA-DELIVERY` |
| **7** | **Public Release Flip (Only After Gates 1–6 PASS)** | Remove `Wave A (In Progress)` staging badges across `README.md`, `README.zh-CN.md`, and `TenzzaLab/tenzzadb-website`, apply Section 1 GitHub `About` description + topics, and publish `tenzzadb-website` to GitHub Pages `main`. | `[ ] Blocked on Gates 1–6` |
