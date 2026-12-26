# Roadmap

**TenzzaDB** is evolving from a source-built single-GPU DuckDB extension into the **Agent-Era DuckDB GPU Runtime Extension** — a lightweight, VRAM-friendly, zero-SQL-rewrite acceleration layer (`INSTALL tenzza; LOAD tenzza;` / `tenzza.enable()`) across **Apple Silicon Metal 4**, **NVIDIA CUDA**, and **AMD ROCm**.

---

## 1. Completed & Closing Foundation Baseline (v2 Clean-Cut + Apple Silicon Metal 4)

The v2 structural pipeline refactor and unified multi-backend engine establish the permanent architectural foundation:

- **12 Pure-C11 ABI Headers (`engine/include/tenzza_*.h`)**: Vendor-type-free C11 ABI (`184` exported `tenzza_*` symbols, `27`-slot pure `TenzzaColumnStoreAPI` storage vtable) decoupling the strict `-std=c++11` DuckDB extension from the C++20/CUDA/ROCm/Metal compute backends, with zero heavy runtime dependencies (zero LibTorch, cuDF, or TVM).
- **Acyclic 7-Directory Extension & Push-Based 23-Kind Pipeline**: Strict `common/` -> `plan/` -> `{optimizer/, planner/, storage/, abi/}` -> `executor/` DAG, modular rule-based logical/physical optimizer (`< 300 us` median planning), `MemoryArbitrator` + `HostSpillManager`, `MorselPipeline`, `GpuAdmissionGate`, `< 2 ms` cooperative cancellation, and native GPU `EXPLAIN ANALYZE`.
- **4-Tier Compute Engine + 7-Pillar Verification**: Cliff-free Tier-1 general operators (87-opcode EXPR VM, 2-pass Unicode case, Thompson NFA regex, full SQL Windows, Range/ASOF Joins), Tier-2 compressed-domain fusion (`TinyAlu`, `FixedComp`, `LocalDict`/`TransientDict`, `L2Radix`, `ZeroMat`), offline TileLang AOT kernels, and pure-C++ async JIT (`NVRTC`/`hipRTC`/MSL) — hardened by `54/54` Poison-Corpus Differential Fuzzer parity on both NVIDIA CUDA and Apple Silicon M5 Metal 4 plus `TENZZA_DISABLE_SPECIALIZATIONS=1` anti-hack verification.
- **Apple Silicon Mac (`macOS arm64` / Metal 4 & UMA — `libtenzza_engine.dylib`, Live Verified at `2d686d6`)**: Native Objective-C++ / MSL backend under `engine/metal/` compiling to `libtenzza_engine.dylib` (`0` warnings under `-Werror`, exact `184` C ABI exports) with zero-copy `.tzdb` `mmap`, `MTLIOCommandQueue`, GPU codecs, and compressed residency — live verified with **`54/54` Poison-Corpus Differential Fuzzer PASS** under `MTL_SHADER_VALIDATION=1` (`0` faults), **`11/11` `ctest` PASS**, **ClickBench 43Q @ 10M `4.74x` Total** (`2.05x` Pure GM, `43/43` PASS), **TPC-H SF10 `2.06x` Total / `2.42x` Pure GM** (`Q21` `85.5 ms`, `22/22` PASS), and **Random 30Q @ 10M `30/30` PASS** (`1.44x` Total / `2.06x` Pure GM).

---

## 2. vNext Evolution Roadmap (Waves A–D)

Each wave delivers an independently verifiable, zero-new-syntax milestone on top of the v2 foundation.

### Wave A — Lightweight Good-GPU-Citizen Foundation, Distribution & Open-Lakehouse Cold Run (`WA-01..WA-10`)
- **Good GPU Citizen & Unified 7-Pool VRAM Governance (`WA-01`, `WA-02`)**:
  - Unify all 7 device/pinned pools (`MemoryArbitrator`, `ScratchArenaPool`, `FastPool`, `CodecWorkspacePool`, `ZstdScratchPool`, `LocalDict`/`TzdbCodec`, `ColumnStore` LRU) under `PoolReclaimRegistry`.
  - Eliminate automatic startup pre-warm; demand-size `FastPool` ring slots starting at `8 MiB`; replace static baseline VRAM assumptions with live free-VRAM headroom (`tenzza_vram_headroom_ratio = 0.85`, preserving `min(10%, 1 GiB)` for sibling PyTorch/vLLM processes).
  - Add safe-teardown lazy idle auto-trim (`SET tenzza_idle_trim_ms = 5000`, `0` immediate, `-1` warm), on-demand observer-safe SQL `SELECT * FROM tenzza_reclaim([target_mb])`, and Apple Silicon Metal 4 `recommendedMaxWorkingSetSize` + macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` parity.
- **Toolkit-Calibrated Binary Slimming & Safe Link-Time Strip (`WA-03`)**:
  - Enable CUDA fatbin compression (`--compress-mode=size` Zstd on CUDA 12.8+ targeting `<= 42 MB`; `-Xfatbin=-compress-all` LZ4 on CUDA 12.0 targeting `<= 65 MB` hard / `<= 55 MB` goal), `--version-script` + `-Wl,-Bsymbolic` + `-fvisibility=hidden`/`TENZZA_API`, lossless template deduplication, and link-time `-Wl,-s` on `tenzza.duckdb_extension` strictly **before** DuckDB's 512-byte metadata footer.
- **`< 10 ms` Lazy Startup, Pre-Gate & Clean Python UX (`WA-04`, `WA-05`)**:
  - Guarantee `< 10 ms` cold `LOAD tenzza;` (`0` `dlopen`, `0` GPU threads, `0 B` VRAM) and O(N) `ShouldWakeGpuRuntime()` bypassing childless DDL, `DESCRIBE`/`SHOW`, catalog queries, and `< tenzza_min_gpu_rows` (`4096`) while cleanly unwrapping CTAS and eligible `COPY TO PARQUET`.
  - Keep exact 26-column `tenzza_status()` observer-safe (`< 0.05 ms` pre-`dlopen` `LAZY_READY` / `MISSING_ENGINE_LIBRARY` / `NO_GPU_DEVICE`).
  - Remove default `6GB` `memory_limit` clamp and process-global `OMP_NUM_THREADS`/`MKL_NUM_THREADS` env mutation from `tenzza.enable()`/`tenzza.connect()`, and hook `duckdb.sql()` default connection.
- **Remote Lakehouse Cold Run, Multi-Process NVMe Cache & GPU `COPY TO PARQUET` (`WA-06`, `WA-07`, `WA-08`)**:
  - Reuse DuckDB `FileSystem` + `SecretManager` (`httpfs`) via per-worker `FileHandle` pools (`tenzza_remote_io_concurrency = 8`) to accelerate `s3://`, `gs://`, `https://`, `hf://`, **DuckLake** (failing closed on inlined data, deletion files, or non-identity `field_id` schema evolution), and remote **Apache Iceberg** with coalesced pruned Range-GETs directly into GPU decompression.
  - Add bounded multi-process-safe (`flock()` + atomic rename) NVMe + VRAM compressed cache (`tenzza_remote_cache_dir`, `tenzza_remote_cache_max_bytes = 4 GiB`) caching strictly strongly validated (`ETag` or `Last-Modified` + `Content-Length`) remote objects.
  - Add allowlisted GPU `COPY ... TO '*.parquet'` (`UNCOMPRESSED`/`SNAPPY`/`LZ4`/`ZSTD`, local & remote, atomic `use_tmp_file`, 0-row Parquet parity) failing closed on unsupported options/modes.
- **DuckDB Latest-Stable ABI & Dual-Track Distribution (`WA-09`, `WA-10`)**:
  - Upgrade to latest stable DuckDB ABI with exact `duckdb==<exact_ver>` wheel pins (removing mandatory `pandas`/`sqlglot` runtime deps) and mandatory full test verification under `EXTENSION_STATIC_BUILD=1`.
  - Ship self-contained `osx_arm64` Apple Silicon Metal 4 extension (`<= 18 MB .gz`) to `duckdb/community-extensions`, plus `linux_amd64` thin Community bridge (`<= 15 MB .gz`, 0 network calls at `LOAD`), compact PyPI CUDA wheel (`< 100 MB`, `sm_80;89;90+compute_90`), and full multi-SM CUDA / AMD ROCm (`tenzza-rocm`) packages on `https://ext.tenzzadb.io` & GitHub Releases.
  - Apply the rewritten `README.md`, `README.zh-CN.md`, GitHub `About`, and `TenzzaLab/tenzzadb-website` strictly after the [`WA-10` Release-Staging Truthfulness Gate](github-about-and-website-staging.md) verifies live HTTP 200 endpoints and clean-room install smoke tests.

### Wave B — 29x AI Agent Fuzzy Trial-and-Error Engine (`WB-01..WB-08`)
- **Single-Pass GPU Fused `SUMMARIZE` (`WB-01`)**: Recognize DuckDB's real `UNNEST(list_value) -> PROJECTION -> 0-group AGGREGATE -> <scan>` plan and execute the wide profile scan in **1 GPU compressed pass** with exact `CAST(... AS VARCHAR)`, sample `stddev` (`N - 1`), and `DECIMAL(9, 2)` `null_percentage`.
- **Dictionary-Domain Fuzzy Probing & `DISTINCT ... LIMIT K` Early Stop (`WB-02`)**: Evaluate `ILIKE`, `LIKE`, `REGEX`, `jaro_similarity`, `jaro_winkler_similarity`, and UTF-8 OSA `damerau_levenshtein` directly over unique dictionary entries (`|D| << N`) with early-stop `DISTINCT ... LIMIT K`. *(Hard lock: `levenshtein` remains strictly `ALLOWED_MASKED_HOST` CPU calibration sentinel until post-R8 governance lift.)*
- **`< 1 ms` Sound 0-Row Short-Circuit & Streaming `LIMIT K` (`WB-03`)**: Opportunistic Split-Block Bloom + ASCII Trigram skip summaries governed by a strict 5-class soundness preconditions matrix (`0` false negatives on a 500-query randomized soundness fuzzer), plus unordered `LIMIT K` early-stop morsel halts.
- **3-Tier Cross-Query Reuse (`WB-04`, `WB-05`, `WB-06`)**:
  - *L1*: Full parameterized JIT/AOT constant buffers across numeric, temporal, decimal, string, and `IN (...)` literals (`0` JIT recompiles on parameter sweeps).
  - *L2*: Async-safe epoch-keyed `FilterBitmapCache` (`tenzza_filter_cache_mb`) with stream-sync RAII leases and conjunctive-prefix reuse (`WHERE A` -> `WHERE A AND B`).
  - *L3*: `ClientContextState`-managed `TEMP TABLE` VRAM relay (`tenzza_temp_relay`) with transactional `QueryEnd`/`TransactionRollback` lifecycle, ABA-immune monotonic UIDs, and pre-`DUCKDB`-return DDL/DML invalidation (`0` repeated H2D bytes across chained drill-downs).
- **Agent Long-Tail Operators & Native DuckDB `json` Extension (`WB-07`, `WB-08`)**: GPU `UNNEST`, `RECURSIVE_CTE`, `SAMPLE` (`BERNOULLI`/`SYSTEM`/`RESERVOIR` with deterministic GPU `REPEATABLE(seed)`), flat `LIST` lambdas (`list_transform`/`list_filter`/`list_contains`/`list_aggregate`), and native `LogicalType::JSON()` extraction (`->`, `->>`, `BIGINT` array index, RFC-quoted safe `->` chain folding, `json_value` with exact DuckDB `WriteVal` semantics, `json_exists`, `json_type`, with full Metal 4 parity).

### Wave C — Wide Backtesting, Outer LLM UDF Co-Execution & AI Zero-Copy Pipelines
- **Window Sort Sharing & Extreme Late Materialization**: Share identical partition/order sorts across multiple window expressions and defer wide text/feature projection materialization.
- **Outer Volatile / LLM UDF Subtree Pushdown Guarantee**: When third-party LLM extensions (`flock` / `ai`) wrap a heavy filter/JSON/regex/Top-K query, push the entire inner relational subtree 100% to GPU without whole-tree CPU fallback.
- **`DLPack` / `Arrow C Device Interface` Zero-Copy Bridge**: Export GPU query results directly into PyTorch/CuPy/Polars without host copies, and accelerate Arrow/Polars replacement scans directly.
- **Broad Apple Silicon UMA Zero-Copy**: Expand `newBufferWithBytesNoCopy` beyond `.tzdb` onto general DuckDB, Parquet, and Arrow buffers on macOS `arm64`.

### Wave D — Multi-Agent High Concurrency, What-If Overlays & Single-Node Multi-GPU
- **DuckDB Agent Mode Millisecond Preemption & Multi-Stream Concurrency**: Wire `client.interrupted` hard timeouts to millisecond kernel preemption with per-query VRAM quotas and true multi-stream concurrency.
- **Resident Base + Lightweight Delta Overlays**: Serve in-transaction What-If `UPDATE`/`DELETE` mutations without falling back to full CPU scans.
- **Single-Node Multi-GPU & Windows CUDA**: Phase-4 `2x–8x` NVLink/xGMI `MultiGpuExchangeSink` for single-node TB-scale workloads, plus native Windows CUDA extension packaging and `aarch64` Linux GPU (e.g. GH200) validation.

---

## 3. Permanent Non-Scope

To keep TenzzaDB lightweight, embeddable, VRAM-friendly, and zero-friction, the following remain explicitly **out of scope**:

- **No GPU Vector Indexing or Large-Scale Point-Lookup Vector Search**: High-dimensional vectors and graph indexes consume large amounts of VRAM and perform disk-friendly point lookups that conflict with GPU bandwidth-bound columnar OLAP; VRAM stays 100% dedicated to compressed columnar scans and batch Agent exploration (use DuckDB CPU / `vss` or dedicated vector databases for ANN point retrieval).
- **No New SQL Syntax or Proprietary Format Lock-In**: Zero custom DDL/DML clauses, zero manual secondary-index syntax, and zero mandatory `.tzdb` conversion (`.tzdb` remains an optional/transparent acceleration layer).
- **No Custom Cloud Auth, Catalog, MCP, or Wire Protocol Stack**: 100% reuse of DuckDB's `FileSystem`, `SecretManager`, `httpfs`, `ducklake`, `json`, `.arrow()`, Polars, ADBC, and community MCP ecosystem (`engine/server/tenzza_server` remains a minimal HTTP/1.1 + `/health` harness for ClickBench compatibility).
- **No Distributed Multi-Node MPP Cluster Scheduler**: TenzzaDB stays an in-process single-node DuckDB extension.
- **No Silent Network Downloads at `LOAD` Time & No Persistent Background Daemon (Wave A/B)**: Short-lived CLI loops rely on `< 10 ms` lazy init + multi-process-safe NVMe cache `mmap`; Community extensions never perform hidden network I/O during `LOAD tenzza;`.
- **No Heavy Runtime Dependencies or Patches to `third_party/duckdb/`**: Zero third-party ML/tensor frameworks, Python, or TVM linked into `libtenzza_engine.{so,dylib}` or `tenzza.duckdb_extension`; extension compiles strictly against stock DuckDB public headers.
