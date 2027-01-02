# TenzzaDB Engineering & Architectural Constitution

Authoritative repository guidelines for **TenzzaDB** (v2 Clean-Cut Architecture). Read this file first, then read the nearest owner guide before modifying a subsystem:
- Extension (`common/`, `compat/`, `plan/`, `optimizer/`, `planner/`, `executor/`, `storage/`, `abi/`): `extension/AGENTS.md`
- GPU/Metal Compute Engine (`include/`, `common/`, `runtime/`, `storage/`, `pipeline/`, `expr/`, `string/`, `ops/`, `metal/`, `tilelang/`): `engine/AGENTS.md`
- Public Architecture Guide (always present in tracked checkouts & CI): `docs/architecture.md`
- Optional Local Target Blueprint (`Arch.md` at repo root): local-only end-to-end target architecture blueprint excluded from git via `.git/info/exclude` (never commit or track `Arch.md`). Local git worktrees may symlink repo-root `Arch.md` from the primary checkout when present; clean clones and CI checkouts without `Arch.md` gracefully skip it and rely on tracked `docs/architecture.md`.

---

## 1. Six Runtime `OwnerComponent` Layers + Logical Storage/I/O Layer

Every layer owns **exactly one** responsibility. Any correctness diff, routing regression, VRAM eviction, or performance cliff MUST map unambiguously to a single owner. Never use downstream fallback probing to mask upstream bugs. The **6 runtime `OwnerComponent` tags** (`extension/src/plan/exec_ir.hpp`) are paired with the **logical Storage/I/O & Pure-ABI Bridge layer** (which sits outside the `SC-09` 5-dir LOC cap):

| Layer | Paths | Sole Responsibility | Owner Tag |
| --- | --- | --- | --- |
| **1. Capability & IR Contract** | `extension/src/plan/` | GPU/Metal admission (`gpu_capability_contract.hpp`) & immutable physical IR (`exec_ir.hpp`, `expr_exec_plan.hpp`, `pipeline_ir.hpp`). | `[OWNER:PLAN_ADMIT]` |
| **2. Optimizer & Cost Policy** | `extension/src/optimizer/` | Single static route selection, unified cost model, conservative AOT gating (`ShapeOrEncodingOnly` vs `DataFeatureDependent`), & `AqeFallbackPolicy` bounds. | `[OWNER:OPTIMIZER_ROUTE]` |
| **3. Planner & Lowering** | `extension/src/planner/` | One-time deterministic lowering into complete `PhysicalExprPlan` & `GpuPipelineGraph` (all AST matching and structural rewrites live here). | `[OWNER:PLANNER_LOWER]` |
| **4. Runtime AQE** | `extension/src/executor/aqe_runtime.*` *(pinned in `executor/` per `SC-18c`)* | **ONLY** permitted runtime adaptation inside `executor/`: live VRAM headroom sizing/spill, dual-scheduler selection (`SelectActiveScheduler`), & measured cardinality/skew/SMEM-overflow transitions. | `[OWNER:AQE_RUNTIME]` |
| **5. Deterministic Executor** | `extension/src/executor/` | Scheduler + 3-Facet Operators + table-driven `ExprOp` execution following the stamped plan (NULLs, `filter_bitmask`, `StoreRef` pins, ABI calls). | `[OWNER:EXECUTOR_EXEC]` |
| **6. Native Compute Engine** | `engine/` | Tri-platform (CUDA / ROCm HIP / Apple Metal) kernel semantics, DuckDB 1.3.0 bit-level parity, `MemoryArbitrator`, `GpuScheduler`, and hardware throughput. | `[OWNER:ENGINE_KERNEL]` |
| **Logical Layer: Storage/I/O & Pure-ABI Bridge** | `extension/src/storage/`, `engine/storage/`, `extension/src/abi/` | `.tzdb` (`TZDB0001` vNext), DuckDB/Parquet/Vortex adapters, compressed column store, exact storage metadata, & pure-C11 dynamic loader/morsel/emit/upload-download bridges (outside `SC-09` 5-dir LOC cap). | `[OWNER:STORAGE_IO]` |

Every error, fallback, and AQE transition MUST expose its owner tag and decision telemetry (`<op>_dispatch`, `aot_gate_class`, `data_feature_trust`, `AqeTriggerRecord`) in `tenzza.status()` and `EXPLAIN ANALYZE`.

---

## 2. Core Architectural Iron Laws

1. **Executor Zero-`Try*` & Zero-Static-Estimates (`SC-19a`, `SC-19b`)**:
   - `extension/src/executor/` MUST contain **zero** `Try[A-Z]*` route-probing chains (`if (TryA) else if (TryB)`). Route selection happens once in `optimizer/` + `planner/`. If a stamped plan fails a static precondition at execution time, fail fast with `[OWNER:PLANNER_LOWER]` / `[OWNER:PLAN_ADMIT]` — never slide silently into another branch.
   - `extension/src/executor/` MUST contain **zero** direct reads of static planner guesses (`estimated_cardinality`, `est_ndv`, `est_max_ndv`, static `selectivity`), except read-only formatting in `extension/src/abi/explain_analyze.{hpp,cpp}`.
2. **Executor Minimalist Model — Scheduler + AQE + 3-Facet Operators + Table-Driven `ExprOp`**:
   - **Scheduler (`GpuPipelineExecutor`)**: drives `GpuPipelineGraph`, manages `PipelineStreamContext` (stream ring), `PipelineBufferRegistry` (ref-counted VRAM & 0-leak abort drain), cancellation, and breaker hooks.
   - **AQE (`AqeRuntimeDriver`)**: the **only** dynamic decision maker in `executor/`, fed strictly by live measured runtime metrics (`MemoryArbitrator` headroom, measured row/byte counts, measured build cardinality, SMEM/hash overflow).
   - **3-Facet Physical Operators**: every physical operator is a focused, single-purpose unit exposing: (a) **Dataflow Facet** (`Source` / `Transform` / `Sink`, dispatched once per pipeline/morsel — zero per-row virtual overhead; cross-operator GPU fusion is a first-class `FusedStageOp`), (b) **Descriptor Facet** (`OperatorDescriptor`: pure declarative metadata read by `plan/` & `optimizer/`), and (c) optional **AQE Facet** (`IAqeAdaptable`, implemented only by memory/skew-sensitive breakers).
   - **Table-Driven `ExprOp`**: `planner/` pre-compiles every admitted expression to `PhysicalExprPlan`; `executor/` runs a flat `op_table[op.kind]` dispatch with zero runtime AST probing.
3. **General-First Performance & Conservative Data-Feature AOT (`SC-19c`)**:
   - General fallback operators (`A4`/`A5`, `E3`/`E4`/`E5`, double-buffered sort/window/join) MUST be cliff-free and fast on arbitrary unseen distributions (`TENZZA_DISABLE_SPECIALIZATIONS=1` must stay exact, 0-eviction, and healthy).
   - **`AotGateClass::ShapeOrEncodingOnly` (Permissive)**: pure query/expression shape or exact storage-encoding AOTs (`TinyAlu`, `CondAffineSum`, `DecimalDiscountRevenue`, `LinearSumLift`, `ExtractYear`, `DateTruncMin`, `SortTinyAluTopN`, verified `RleEvalLift`, metadata-exact `DictDomainLift`, structural rewrites) may activate on shape match alone.
   - **`AotGateClass::DataFeatureDependent` (Strictly Conservative)**: any AOT/fast-path sensitive to NDV, selectivity, skew, string length, or value span (`AggTinyAlu`, `A1 SMEM`, `A2`, `ZeroMat StarJoinAgg`, `A7 Bloom/CMS`, `LocalDictTopN`, chunked `MAD`, `MODE` range histogram) MUST **never** activate on `DataFeatureTrust::UnverifiedEstimate`. Activate ONLY with `HardDomainBound`, `StorageMetadataExact`, `BuildSideMeasured`, or zero-cliff bounded AQE; when uncertain, default conservatively to the general cliff-free path.
4. **Single-Source Semantics (SSOT), Single VRAM Truth, & Zero Unexpected Host Leaks**:
   - DuckDB 1.3.0 semantic rules (casts, `printf`, 80-bit `AVG`, RE2 Unicode casefold, `strip_accents`, UTC offsets, `-0.0`/`+0.0`, `NaN`/`±Inf`, `NULL` vs `""`) MUST live as single-source pure C++20 headers in `engine/common/` — never duplicate divergent copies across paths. Every overflow-checked op MUST respect `filter_bitmask`.
   - All GPU memory sizing and reclamation MUST go through `MemoryArbitrator` (zero raw `hipMemGetInfo` bypasses outside `engine/runtime/` and `engine/storage/`); every `StoreRef` access MUST hold `ScopedStoreRefPinGuard`; prefer `DoubleBuffer` radix sorts and streaming chunking to maintain **0 evictions** under budget.
   - Zero unexpected `host_scalar_rows`: admitted GPU leaves MUST NOT silently fall back to host CPU evaluation. Keep `levenshtein`/`editdist3` strictly `ALLOWED_MASKED_HOST` as the Red-Team calibration sentinel.
5. **Hardware-Agnostic Tri-Platform Parity (CUDA / ROCm HIP / Apple Metal UMA)**:
   - Never hardcode single-GPU specs (RTX 4090) or fixed 8-core CPU caps (`std::thread::hardware_concurrency()` / `TENZZA_MAX_CPU_THREADS`).
   - Keep `engine/common/` pure host-compilable C++20 (`-Wall -Wextra -Werror`, zero CUDA/HIP intrinsics, `SC-12`); keep `.hip` portable via `gpu_compat.hpp`/`prim_compat.hpp`; keep `engine/metal/` synchronized with UMA `flush()` fences and `#ifndef __APPLE__` capability guards where Metal support is deferred.

---

## 3. Project Layout

- `Makefile`: `setup`, `build`, `build-release-fatbin`, `build-server`, `verify-packaging`, `lint`, 4-tier verification pyramid (`verify-quick`, `verify-full`, `verify-nightly`, `verify-weekly`), `bench-clickbench`, `clean`.
- `extension_config.cmake`: root DuckDB extension load config (`duckdb_extension_load(tenzza ...)`) supporting both DuckDB `v1.3.0` (C++11) and `v2.0.1` (C++17) builds.
- `engine/`: native C++20 CUDA / ROCm HIP / Apple Metal compute library (`libtenzza_engine.so` / `.dylib` + `make -C engine build-static` -> `libtenzza_engine_static.a`) + `engine/server/` (`tenzza_server`) + `engine/tests/` (C++23 canary). Details in `engine/AGENTS.md`.
- `extension/`: DuckDB `v1.3.0` (C++11) / `v2.0.1` (C++17) extension (`tenzza.duckdb_extension`, strict `-std=c++11` source floor, `EXTENSION_STATIC_BUILD=ON` Linux default, `TENZZA_BUILD_TESTS` gate, zero patches to `third_party/duckdb/`), structured as `extension/src/{common,compat,plan,optimizer,planner,executor,storage,abi}/` + 12 `ctest` targets in `extension/tests/`. Details in `extension/AGENTS.md`.
- `python/tenzza/`: pure-Python DuckDB-first package (`tenzza.enable`, `load`, `connect`, `status`, `storage_stats`, `scheduler_stats`, `pin`, `unpin`, `tenzza sql` CLI; zero external Python tensor runtimes).
- `verification/`: 7-pillar verification suite + `workloads/general_bank/` (Red-Team owned — Blue-Team read-only).
- `tests/`: core Python contract, CLI, permanent static architecture invariants (`tests/test_arch_invariants.py`, enforcing `SC-01..SC-19d`: `SC-01` 12-header / 27-slot / 199-export C ABI freeze, `SC-02` RAII & FSST smem, `SC-04` SSOT semantics & `VarcharNative` allowlist, `SC-07` `disable_specializations` containment, `SC-08` canonical function aliases, `SC-09` `45,000` `executor/**` & `112,000` 5-dir LOC caps, `SC-12` acyclic include DAG & pure-host `engine/common/` C++20 `-Werror`, `SC-18c` stream-0/TLS hygiene & pinned `aqe_runtime.*`, `SC-19a/b/c/d` zero `Try*` / zero static estimates / conservative AOT / engine SSOT & `MemoryArbitrator` VRAM truth), runtime invariants (`tests/test_arch_runtime_invariants.py`), Poison Corpus differential fuzzer, C ABI tests (`tests/c_abi/`), TileLang tests, and doc lockstep (`tests/test_documentation.py`).
- `scripts/` & `docker/`: CI guards (`scripts/ci/{check_anti_hack,check_rocm_portability,check_code_hygiene,check_tilelang_codegen}.py`), packaging/signing scripts (`scripts/build/verify_packaging.py --mode split|embedded`, `scripts/build/sign_and_publish_repo.py`), AlmaLinux 8 release builder (`docker/Dockerfile.manylinux_2_28`, `GLIBC <= 2.28`, `GLIBCXX <= 3.4.25`), and evolution/chart scripts.
- `benchmarks/clickbench/` & `docs/`: drop-in benchmark harness, oracle verifier, and project documentation.

### Native `LOAD tenzza;` & Packaging Entrypoints (Program C)

- **Central ABI Engine Loader (`extension/src/abi/engine_loader.{hpp,cpp}`)**: sole owner of `libtenzza_engine.{so,dylib}` handle lifecycle and symbol dispatch (`ResolveEngineSymbol`, `ResolveEngineSymbolIfLoaded`, `ResetFailedEngineLoaders`, never `dlclose()` an active GPU handle) — zero ad-hoc engine `dlopen`/`dlsym`/`RTLD_DEFAULT` elsewhere in `extension/src/`.
- **199-Symbol Static Embedded Table (`extension/src/abi/embedded_symbol_table.cpp`)**: exact 199-symbol ASCII-sorted static dispatch table (`LookupEmbeddedEngineSymbol` / cold-safe `LookupEmbeddedEngineSymbolColdSafe`) for `TENZZA_EMBED_ENGINE=ON` single-file builds linking `libtenzza_engine_static.a`.
- **Verified Engine Auto-Fetcher (`extension/src/abi/engine_installer.{hpp,cpp}`)**: default-on lazy `LOAD tenzza;` (`tenzza_execution_mode = 'auto'`, `tenzza_auto_download = true`, zero eager GPU load), hardware/driver pre-probe (`ProbeGpuHardware`), single-flight `flock`-serialized SHA-256 + RSA-2048 verified download (`EnsureEngineReady`), `CALL tenzza_install_engine(...)`, and observer-safe 10-column `tenzza_engine_info()`.
- **RTTI-Free Cross-DSO Host Casts (`extension/src/compat/duckdb_host_cast.hpp`)**: pure-leaf checked downcasts for DuckDB host types under Linux `EXTENSION_STATIC_BUILD=ON` (`-fvisibility=hidden -Wl,--exclude-libs,ALL`).
- **Dual DuckDB `v1.3.0` / `v2.0.1` & Signed Repo Tooling**: root `extension_config.cmake` + `extension/CMakeLists.txt` C++11/17 standard floor + `TENZZA_BUILD_TESTS`; verify split/embedded artifacts with `scripts/build/verify_packaging.py --mode split|embedded`, sign/publish repos with `scripts/build/sign_and_publish_repo.py`, and build portable Linux releases with `docker/Dockerfile.manylinux_2_28`.

---

## 4. Setup, Build, & 4-Tier Verification Pyramid

Use Linux `x86_64` (or macOS ARM64 for Metal), Python 3.11+, and minimal `requirements.txt` (zero external Python tensor runtimes):

```bash
make setup              # minimal .venv + editable tenzza + pinned DuckDB v1.3.0
make build              # builds engine/ (C++20, 0-warn), extension/ (C++11, ninja), tenzza_server
make verify-packaging   # verifies $ORIGIN RPATH, 0 heavy DT_NEEDED, exact 199 tenzza_* exports (12 headers, 27 ColumnStore slots)
make lint REQUIRE_CODEGEN=0  # anti-hack, ROCm portability, code hygiene, TileLang AST sync, SC-01..SC-19d arch invariants
make lint REQUIRE_CODEGEN=1 CODEGEN_PYTHON=.venv-codegen/bin/python  # byte-exact 8/8 TileLang verify
make -C engine canary-cxx23  # 0-warning C++23 check over all 12 headers + tenzza_server + canary
```

Climb the 4-tier verification pyramid serially (wrapping GPU tests with `flock /tmp/tenzza_gpu_test.lock` and ensuring no shadow `extension/build/**/libtenzza_engine.so`):

```bash
make verify-quick    # Tier 1 (~1-2m): tests/, smoke differential, plan_fuzz, variants
make verify-full     # Tier 2 (~10m): 12 ctests, tests/, 6-profile differential, chaos, generalization, TPC-H
make verify-nightly  # Tier 3 (~30-45m): verify-full + SQLGlot mutations, guided fuzz, 3-way cover, ddmin
make verify-weekly   # Tier 4 (~60m): 1M-row multi-thread scaling + 100M perf_gate
```

Exercise the public API (`import tenzza; tenzza.enable()` or `.venv/bin/tenzza sql --show-status`); never add production hand-written query pipelines.

---

## 5. Hard Hygiene, Red/Blue Trust Boundaries, & `dev-team` Discipline

1. **Zero-Allowlist Hygiene (`scripts/ci/check_code_hygiene.py` & `SC-09` in `tests/test_arch_invariants.py`)**: Hard `<= 2,500` LOC cap (soft `<= 1,500`) on every `.h/.hpp/.cpp/.hip/.cu/.py` file; `extension/src/executor/**` recursive total **`<= 45,000` LOC** and combined 5-dir (`common+plan+optimizer+planner+executor`) **`<= 112,000` LOC**; `engine/common/**` files `<= 1,500` LOC (`printf_and_cast_rules.hpp <= 1,500`); `0` `.inc`, `0` CR (`\r`), `0` opaque `_a/_b/_c` suffixes, `0` legacy prefixes, `0` external Python tensor imports, `0` hardcoded 8-core caps.
2. **Anti-Hack Purity (`scripts/ci/check_anti_hack.py`)**: Zero benchmark names, sprint-numbered wave labels, query IDs, or table/column/literal hardcodes in production code (`engine/`, `extension/src/`, `python/tenzza/`).
3. **Strict Blind-SQL Zero-Leakage, Protected Paths, & Two-Phase C ABI Policy (`SC-01`)**: Never list, read, stat, grep, or touch any `*_sealed/` directory. Blue-Team never edits `verification/**`, `scripts/ci/**`, or `third_party/duckdb/**`. For `engine/include/tenzza_*.h`: locked at **`199`** `tenzza_*` exports (`12` headers, `27` `TenzzaColumnStoreAPI` slots) following Phase 4 strictly additive standalone `extern "C"` functions and enum/flag constants with **0** existing struct `sizeof`/layout edits, `*_abi_version() == 1`, and 100% `TZDB0001` backward compatibility (updated in lockstep across all 12 headers, CUDA/HIP, Metal, `engine/tests/canary_cxx23.cpp`, `scripts/build/verify_packaging.py`, `tests/test_arch_invariants.py`, `tests/test_documentation.py`, `AGENTS.md`, `engine/AGENTS.md`, `extension/AGENTS.md`, and `docs/*`).
4. **Single-GPU & Build Serialization**: Never run concurrent builds or concurrent GPU jobs on the local GPU; parallel workers edit strictly disjoint write sets in isolated worktrees.
5. **`dev-team` Delivery Protocol**: Slice size `<= 15` files, isolated git worktree/branch, mandatory fresh Independent Code Review `PASS (0 P0, 0 P1)` before merging each slice, Whole-Result Independent Delivery Review before milestone promotion. Keep `TZDB0001` binary compatibility and `tests/test_documentation.py` passing.
6. **Git Hygiene**: Never commit local-only `Arch.md` (excluded via `.git/info/exclude`), `.venv*`, `build*`, `website/`, datasets (`*.duckdb`, `*.tzdb`, `*.parquet`, `*.csv.gz`), or `.pyc`. Never run `git push` or force-push without explicit user approval.
