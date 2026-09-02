# Resident VARCHAR Dictionary Cache Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a connection-owned, snapshot-keyed exact-binary-lex VARCHAR dictionary cache and use authoritative resident INT32 codes to accelerate ClickBench Q34, Q26, and Q23 without changing SQL or engine ownership.

**Architecture:** A new LibTorch/ATen C ABI builds immutable `ROWID -> lex code` and `code -> raw VARCHAR` tensors. DuckDB lowering requests hidden ROWID for eligible base columns; a connection-owned registry atomically publishes read-only snapshot entries; group, sort, and grouped-MIN consumers bind and validate one immutable dictionary domain or remain on the current raw exact path.

**Tech Stack:** C++20/C++23, LibTorch/ATen, DuckDB 1.3.0 extension, Python 3.11+ pytest/ctypes, CUDA/Nsight Systems.

**Spec:** `docs/superpowers/specs/2026-09-02-resident-varchar-dictionary-cache-design.md`

## Global Constraints

- Public input is SQL; no QID, SQL-text, table-name, or literal matching.
- Complete queries remain childless and owned entirely by DuckDB, `tqex-gpu`, or `tqex-hybrid`.
- Production native code is C++20/LibTorch/ATen; C++23 canary remains warning-clean.
- The MVP cache admits only autocommit base `seq_scan` columns from immutable/read-only DuckDB attachments with binary collation.
- Explicit physical ROWID is mandatory; scan ordinal and morsel order are never row identity.
- Authoritative codes carry `dictionary_id`, cardinality, and `GLOBAL_EXACT_BINARY_LEX_V1`; domain mismatch fails closed to raw exact execution.
- All DuckDB connections use at most eight CPU threads and 6 GB memory; all resident caches leave at least 2 GiB query headroom.
- Auto remains disabled until the Q34/Q26/Q23 A/B promotion gate passes.

---

### Task 1: Authoritative dictionary provenance in resident batches

**Files:**
- Modify: `native/include/tqex_batch_c_api.h`
- Modify: `native/src/tqex_batch_internal.hpp`
- Modify: `native/src/tqex_batch_c_api.cpp`
- Modify: `test_workloads/TPCH/test_libtorch_batch_c_api.py`

**Interfaces:**
- Produces: `TqexDictionaryDomain {uint64_t id; int64_t cardinality; int32_t semantics;}` and batch helpers that attach, read, propagate, or clear authoritative provenance.
- Consumes: existing optional batch-local `dictionary_codes` without changing its legacy behavior.

- [ ] **Step 1: Write failing CPU tests for domain metadata.** Add ctypes coverage proving legacy codes have semantics `NONE`, authoritative attach requires INT32 codes of row cardinality, projection/gather preserves the same ID, and a transform clears it.
- [ ] **Step 2: Run the focused red test.** Run `.venv/bin/python -m pytest -q test_workloads/TPCH/test_libtorch_batch_c_api.py -k dictionary_domain`; expect missing v6 symbols/metadata assertions.
- [ ] **Step 3: Implement batch ABI v6.** Add semantics constants `NONE=0`, `BATCH_LOCAL_HINT=1`, `GLOBAL_EXACT_BINARY_LEX_V1=2`; store domain ID/cardinality/semantics in `TqexBatchColumn`; expose attach/query/clear C functions without exposing LibTorch objects.
- [ ] **Step 4: Preserve metadata only through identity operations.** Projection, `index_select`, and join payload gathers copy domain metadata; arithmetic, CASE, string transforms, and concatenation clear it.
- [ ] **Step 5: Run focused CPU and real-CUDA tests.** Run the batch test normally and with `-k cuda` outside the sandbox; both must pass.
- [ ] **Step 6: Commit.** Commit subject: `Track authoritative VARCHAR dictionary domains` with `Tested:` and `Scope-risk:` trailers.

### Task 2: Tensorized exact-lex dictionary C ABI

**Files:**
- Create: `native/include/tqex_string_tcr_internal.hpp`
- Create: `native/src/tqex_string_tcr_internal.cpp`
- Create: `native/include/tqex_string_dictionary_c_api.h`
- Create: `native/src/tqex_string_dictionary_c_api.cpp`
- Modify: `native/CMakeLists.txt`
- Create: `test_workloads/TPCH/test_libtorch_string_dictionary_c_api.py`

**Interfaces:**
- Produces: ABI v1 opaque state with `create_bounded`, `build_update_batch`, `finalize`, sidecar `attach_batch`, `export_selected`, phase/metric getters, and destroy.
- Consumes: Task 1 authoritative-domain attachment helpers and explicit INT64 ROWID/VARCHAR batch slots.

- [ ] **Step 1: Write red state-machine and exactness tests.** Cover out-of-order multi-morsel ROWIDs, duplicate/missing/negative ROWID rejection, expected-row mismatch, NULL versus valid empty, NUL, `0xff`, UTF-8, 6/7/8/14-byte prefixes, long duplicates, arbitrary attach order, selected duplicate codes, and decode round-trip.
- [ ] **Step 2: Write red budget/atomicity tests.** Assert exact requested budget succeeds, requested-minus-one rejects before allocation, retry succeeds, incomplete state is unpublished, update-after-finalize rejects, and injected post-publication failure poisons.
- [ ] **Step 3: Run red tests.** Run `.venv/bin/python -m pytest -q test_workloads/TPCH/test_libtorch_string_dictionary_c_api.py`; expect the new library symbols to be absent.
- [ ] **Step 4: Implement reusable TCR primitives.** Provide checked geometric arenas, vectorized base-257 seven-byte words, bounded 64-byte exact-equality tiles, packed-offset construction, and selected byte gather. Permit only morsel/radix/tile/chunk loops.
- [ ] **Step 5: Implement private BUILDING state.** Append full/pristine VARCHAR and non-NULL ROWID tensors after old/new-overlap preflight; retain exact raw TCR and validity with linear payload accounting.
- [ ] **Step 6: Implement atomic finalize.** Stage sorted unique categories, exact lex ranks, sorted ROWIDs, row codes/validity, fingerprints, and lookup metadata; validate expected coverage and duplicate ROWIDs; publish all final tensors in one swap.
- [ ] **Step 7: Implement immutable attach/export.** `attach_batch` validates ROWID hits and writes authoritative resident INT32 codes/domain onto the existing VARCHAR column sidecar; it reports `4 * rows` materialized bytes for the live ledger. Selected export owns compact host TCR until destroy and enforces 4096-row/64-MiB limits.
- [ ] **Step 8: Run CPU, real-CUDA, C++20, and C++23 tests.** Run the new pytest file, `make -C native`, and `make -C native canary-cxx23`.
- [ ] **Step 9: Commit.** Commit subject: `Add exact-lex VARCHAR dictionary state`.

### Task 3: Backend loader and typed wrapper

**Files:**
- Modify: `duckdb_extension/src/include/tqex/native_aggregate_backend.hpp`
- Modify: `duckdb_extension/src/tqex/native_aggregate_backend.cpp`
- Create: `test_workloads/TPCH/test_native_string_dictionary_backend.py`

**Interfaces:**
- Produces: `NativeStringDictionaryProgram`, RAII selected export, create/update/finalize/attach/export/metrics wrapper methods, and a backend requirement bit.
- Consumes: Task 2 ABI v1.

- [ ] **Step 1: Write loader/version/fail-closed tests.** Test full symbol loading, old-library rejection only when the requirement is set, CPU/CUDA availability, error propagation, and RAII destruction.
- [ ] **Step 2: Run red tests.** Expect wrapper methods and requirement flag to be missing.
- [ ] **Step 3: Implement conditional symbol loading.** Load all ABI v1 functions as one required surface; reject partial libraries with a stable support reason.
- [ ] **Step 4: Implement typed wrappers.** Convert selected views to existing host component buffers, preserve dictionary ID/cardinality, and account actual current/peak payload without exposing LibTorch through the extension ABI.
- [ ] **Step 5: Build extension and run tests.** Run `env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension` and the new backend test.
- [ ] **Step 6: Commit.** Commit subject: `Load resident VARCHAR dictionary programs`.

### Task 4: Connection-owned snapshot registry

**Files:**
- Create: `duckdb_extension/src/include/tqex/resident_varchar_dictionary_cache.hpp`
- Create: `duckdb_extension/src/tqex/resident_varchar_dictionary_cache.cpp`
- Modify: `duckdb_extension/CMakeLists.txt`
- Modify: `duckdb_extension/src/include/tqex_optimizer_hook.hpp`
- Modify: `duckdb_extension/src/tqex_optimizer_hook.cpp`
- Create: `test_workloads/TPCH/test_resident_varchar_dictionary_cache.py`

**Interfaces:**
- Produces: typed `ResidentVarcharDictionaryKey`, registry `Acquire/BeginBuild/Publish/Abort`, pinned immutable handles, LRU eviction, shared byte ledger, and status counters/reasons.
- Consumes: Task 3 program wrapper and `TqexClientContextState` lifecycle.

- [ ] **Step 1: Write key and lifecycle tests.** Cover read-only eligibility, table/physical-column/collation/device/library/ABI key changes, prepared reuse, connection teardown, active pin protection, and same-key single-flight.
- [ ] **Step 2: Write budget tests.** Cover 4-GiB resident cap, 2-GiB headroom, reservation-before-build, unpinned LRU eviction, exact budget/budget-minus-one, and unchanged bytes across ten hits.
- [ ] **Step 3: Implement typed immutable-read-only snapshot keys.** Use catalog/table/storage identity and bound physical column/collation; reject mutable attachments, virtual/generated/nested columns, non-binary collation, sampling, and non-`seq_scan` sources.
- [ ] **Step 4: Implement registry publication.** Hold the mutex only for lookup/reservation/publish/evict; private builders perform scan/GPU work unlocked; failures wake waiters without publishing.
- [ ] **Step 5: Integrate connection teardown and status.** Destroy registry entries before backend/CUDA teardown and expose hit/miss/build/rejection/eviction/resident/peak/requested bytes and stable reason.
- [ ] **Step 6: Run cache tests and extension build.** All tests must pass without GPU memory growth across repeated hits.
- [ ] **Step 7: Commit.** Commit subject: `Own VARCHAR dictionaries by connection snapshot`.

### Task 5: Lowering and physical build/attach flow

**Files:**
- Modify: `duckdb_extension/src/include/tqex/native_plan.hpp`
- Modify: `duckdb_extension/src/tqex/native_plan.cpp`
- Modify: `duckdb_extension/src/tqex/physical_tqex_execution.cpp`
- Modify: `test_workloads/TPCH/test_duckdb_native_ordered_filtered_scan_plan.py`
- Modify: `test_workloads/TPCH/test_duckdb_native_grouped_plan.py`

**Interfaces:**
- Produces: `NativeVarcharDictionaryRequest {scan/stage, output source, ROWID source, physical column, binary collation}` and first-query raw build / later-query authoritative VARCHAR-sidecar attach flow.
- Consumes: Tasks 3-4 registry/program interfaces.

- [ ] **Step 1: Write renamed-schema structural plan tests.** Require hidden physical ROWID only for direct eligible base VARCHAR columns and reject expressions, casts, non-binary collation, writable attachments, and missing ROWID provenance without QID/name matching.
- [ ] **Step 2: Write cold-build/warm-hit execution tests.** First execution must use raw exact output and publish at full EOF; second prepared execution must report hit and attach codes; cancellation and partial scan must publish nothing.
- [ ] **Step 3: Implement lowering requests.** Resolve DuckDB logical to physical column IDs, add hidden ROWID to scan projection, and set backend/cache requirements while preserving public output schema.
- [ ] **Step 4: Implement physical build and attach.** On miss, feed private builders while existing raw operators execute; commit only after every requested full scan reaches EOF. On hit, validate every handle/domain before the first morsel, then attach codes to each VARCHAR sidecar via explicit ROWID. The materialized sidecar costs four bytes per row in the active-batch ledger; an attach failure after execution starts is a stable query error, never a raw-path switch.
- [ ] **Step 5: Include cache in the 6-GiB live ledger.** Count registry-owned tensors once and aliases zero times; enforce shared headroom before every active batch/operator allocation.
- [ ] **Step 6: Run plan/execution/boundary tests.** Run the two focused files plus SQL CLI/bridge and whole-query ownership suites.
- [ ] **Step 7: Commit.** Commit subject: `Attach cached VARCHAR codes by ROWID`.

### Task 6: Q34 single-group consumer and promotion gate

**Files:**
- Modify: `native/src/tqex_group_key_c_api.cpp`
- Modify: `duckdb_extension/src/tqex/native_aggregate_backend.cpp`
- Modify: `test_workloads/TPCH/test_libtorch_group_key_c_api.py`
- Modify: `test_workloads/TPCH/test_duckdb_native_grouped_plan.py`

**Interfaces:**
- Produces: authoritative-code group encode reading the VARCHAR sidecar, with query-dense IDs and `dense_to_dictionary_code` final decode.
- Consumes: Task 1 domain metadata, Task 2 selected dictionary export, Task 5 attached code slots.

- [ ] **Step 1: Write domain-bound group tests.** Cover filtered sparse categories, multiple morsels, domain mismatch, NULL/empty, output decode, and exact raw fallback.
- [ ] **Step 2: Implement code-to-query-dense tensor encoding.** Use numeric unique/inverse on selected valid codes, retain the domain and dense-to-global mapping, and decode only selected output groups.
- [ ] **Step 3: Run ClickBench Q34 cache-off/cold/warm exactness.** Pure-GPU and hybrid must match DuckDB with zero fallback.
- [ ] **Step 4: Benchmark and profile.** Use two warmups/seven samples; require warm hit at least 2.0x over cache-off and at least 50% fewer launches before enabling Q34 auto.
- [ ] **Step 5: Commit.** Commit subject: `Group cached VARCHAR lex codes`.

### Task 7: Q26 dictionary-code persistent Top-N

**Files:**
- Modify: `native/src/tqex_sort_c_api.cpp`
- Modify: `duckdb_extension/src/tqex/physical_tqex_execution.cpp`
- Modify: `test_workloads/TPCH/test_libtorch_sort_c_api.py`
- Modify: `test_workloads/TPCH/test_duckdb_native_ordered_filtered_scan_plan.py`

**Interfaces:**
- Produces: domain-bound stable Top-N over the VARCHAR sidecar INT32 tensor and selected raw decode.
- Consumes: Task 5 code attachment and Task 2 selected export.

- [ ] **Step 1: Write code-sort parity tests.** Cover ASC/DESC, NULLS FIRST/LAST, offset, stable duplicate ties, mismatch, and raw fallback.
- [ ] **Step 2: Implement the dictionary fast path.** Stable sort/Top-K authoritative lex codes, preserve input-row stability, and decode only the final selected codes.
- [ ] **Step 3: Verify ClickBench Q25-Q27 in both modes.** All rows and nondeterministic-window policies must pass with zero fallback.
- [ ] **Step 4: Benchmark and profile Q26.** Require at least 1.25x over cache-off, no p95 regression, and lower launch/sync counts before auto promotion.
- [ ] **Step 5: Commit.** Commit subject: `Sort cached VARCHAR lex codes`.

### Task 8: Q23 grouped MIN and SearchPhrase grouping

**Files:**
- Modify: `native/src/tqex_grouped_string_min_c_api.cpp`
- Modify: `duckdb_extension/src/tqex/native_aggregate_backend.cpp`
- Modify: `test_workloads/TPCH/test_libtorch_grouped_string_min_c_api.py`
- Modify: `test_workloads/TPCH/test_duckdb_native_composite_grouped_plan.py`

**Interfaces:**
- Produces: domain-bound grouped `amin` on lex code with selected winning-category decode.
- Consumes: Task 6 SearchPhrase group encoding and Task 2 URL/Title dictionary export.

- [ ] **Step 1: Write code-MIN exactness tests.** Cover cross-morsel winner changes, long equal strings, NULL-only groups, valid empty, domain mismatch, and raw fallback.
- [ ] **Step 2: Implement grouped code extrema.** Store one authoritative domain per state, scatter-reduce selected valid codes with `amin`, and export winners through the dictionary state.
- [ ] **Step 3: Verify Q23 pure-GPU/hybrid.** LIKE remains raw; SearchPhrase grouping and URL/Title MIN use their own exact domains; COUNT DISTINCT UserID remains numeric.
- [ ] **Step 4: Benchmark and profile.** Require Q23 warm hit at least 2.0x over cache-off, no p95 regression, at least 50% fewer launches, and no increase in scalar D2H/sync before auto promotion.
- [ ] **Step 5: Commit.** Commit subject: `Reduce grouped VARCHAR lex codes`.

### Task 9: DISTINCT, composite grouping, documentation, and full gates

**Files:**
- Modify: `native/src/tqex_string_distinct_c_api.cpp`
- Modify: `native/src/tqex_composite_group_key_c_api.cpp`
- Modify: matching C API tests
- Modify: `docs/benchmarks.md`
- Create: `docs/benchmarks/2026-09-02-resident-varchar-dictionary-cache.json`

**Interfaces:**
- Produces: domain-bound code DISTINCT/composite components and final promotion evidence.
- Consumes: Tasks 1-8.

- [ ] **Step 1: Write domain-mismatch red tests.** Mixed dictionaries must be rejected before DISTINCT pre-dedup or composite tuple encoding; same-domain codes must equal raw exact results.
- [ ] **Step 2: Implement code consumers with raw fallback.** Use code bitsets/unique for DISTINCT and exact INT32 components for composite tuples while retaining per-component domains for output decode.
- [ ] **Step 3: Run native, extension, C++23, all-22, and all-43 correctness gates.** Both native modes must remain childless with zero fallback.
- [ ] **Step 4: Run isolated cache-off/cold/warm Q34/Q26/Q23 benchmarks.** Timed samples must all report full column hits and stable resident bytes; apply every promotion threshold from the spec without weakening it.
- [ ] **Step 5: Record honest evidence.** The JSON report includes samples, cache status/bytes, Nsight launch/sync/D2H, device, scale, oracle, and `MET/NOT_MET`; README changes only if a stable project-level claim changes.
- [ ] **Step 6: Commit and push.** Commit subject: `Reuse resident VARCHAR lex dictionaries`; push only after all required gates pass.
