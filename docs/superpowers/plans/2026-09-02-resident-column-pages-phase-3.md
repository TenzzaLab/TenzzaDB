# Resident Column Pages Phase 3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a connection-owned, budgeted registry for immutable 2M-row column pages without integrating it into physical execution.

**Architecture:** A focused registry stores snapshot-qualified page keys, manifests, opaque RAII page payloads, committed shared-ledger reservations, and page-level LRU state. Move-only build leases stage complete multi-column page sets and publish them atomically; scan handles hold strong entry references that pin pages against eviction.

**Tech Stack:** DuckDB extension C++, C++20/C++23, CMake/CTest, Python pytest source and runtime contracts

**Spec:** `docs/superpowers/specs/2026-09-02-resident-column-pages-design.md`

## Global Constraints

- Do not modify `native_aggregate_backend` or `physical_tqex_execution` during this phase.
- Keep the registry connection-owned through `TqexClientContextState`.
- Use exactly 2,097,152 rows per non-final manifest page.
- Share the existing 4 GiB resident, 2 GiB execution-headroom, and 6 GiB total-live ledger.
- Publish a manifest and all staged pages atomically; partial builds remain invisible.
- Page handles use RAII with an injected native destroy callback and lifetime anchor.
- Preserve `Q6_SCAN` as a temporary enum alias while adding `COLUMN_PAGE`.
- The setting accepts only `off`, `gpu`, or `all` and defaults to `gpu`.
- Build focused registry tests as both C++20 and C++23.
- Commit with TenzzaLab authorship and do not push.

---

### Task 1: Lock Registry and Policy Contracts

**Files:**
- Create: `test_workloads/TPCH/test_resident_column_page_cache.py`
- Create: `duckdb_extension/src/include/tqex/resident_column_page_cache.hpp`
- Create: `duckdb_extension/src/tqex/resident_column_page_cache.cpp`
- Modify: `duckdb_extension/CMakeLists.txt`

**Interfaces:**
- Consumes: `ResidentCacheLedger`, `ResidentCacheReservation`, and opaque `tqex_column_page` from batch ABI v7.
- Produces: source/runtime tests for typed keys, 2M manifests, policy parsing, RAII payload destruction, atomic build publication, pinning, LRU, and shared-ledger rejection.

- [x] Add Python source-contract assertions for snapshot, manifest, domain, page key, policy, reason, metrics, handle, lease, and registry types.
- [x] Add a C++ test main in the registry source that builds fake opaque payloads with a counting destroy callback.
- [x] Cover an incomplete two-column build that cannot publish, then a complete build that acquires every page in deterministic column/page order.
- [x] Cover a pinned page surviving LRU pressure while an unpinned page is evicted under a small shared ledger.
- [x] Cover an external `VARCHAR_DICTIONARY` reservation preventing a `COLUMN_PAGE` admission without exceeding the shared cap.
- [x] Add CMake C++20 and C++23 test executables from the same registry source.
- [x] Run the focused Python test and confirm it fails before the registry implementation is complete.

### Task 2: Implement Keys, Payload, Manifest, and Registry

**Files:**
- Create: `duckdb_extension/src/include/tqex/resident_column_page_cache.hpp`
- Create: `duckdb_extension/src/tqex/resident_column_page_cache.cpp`
- Modify: `duckdb_extension/src/include/tqex/resident_varchar_dictionary_cache.hpp`

**Interfaces:**
- Consumes: `ResidentCacheLedger::TryReserve` and batch ABI v7 page metadata supplied by future backend integration.
- Produces: `ResidentColumnPagePayload`, `ResidentColumnPageScanHandle`, `ResidentColumnPageBuildLease`, and `ResidentColumnPageRegistry`.

- [x] Define snapshot, manifest, domain, and ordinal page keys with equality and stable hash implementations.
- [x] Validate manifests so all non-final pages are exactly `TQEX_RESIDENT_COLUMN_PAGE_ROWS`, the final page is bounded and non-zero, and row totals agree.
- [x] Implement payload RAII that invokes exactly one destroy callback while retaining an optional backend lifetime anchor.
- [x] Implement `Acquire` as all-or-nothing manifest/page lookup that returns strong pinned entry handles and updates page/column/query-byte metrics.
- [x] Implement `BeginBuild`, page staging with exact `COLUMN_PAGE` reservations, single-flight waiting, atomic publish, abort, and destructor cleanup.
- [x] Implement page-level LRU eviction of only unpinned entries and clean budget rejection when no victim exists.
- [x] Add `COLUMN_PAGE` to `ResidentCacheClass` while retaining `Q6_SCAN = COLUMN_PAGE` for current physical code.
- [x] Run both registry test executables.

### Task 3: Wire Connection Ownership, Policy, and Status

**Files:**
- Modify: `duckdb_extension/src/include/tqex_optimizer_hook.hpp`
- Modify: `duckdb_extension/src/tqex_optimizer_hook.cpp`
- Modify: `duckdb_extension/src/tqex_execution_mode.cpp`
- Modify: `test_workloads/TPCH/test_resident_varchar_dictionary_cache.py`
- Test: `test_workloads/TPCH/test_resident_column_page_cache.py`

**Interfaces:**
- Consumes: `ResidentColumnPageRegistry::BeginQuery` and `Metrics`.
- Produces: lazy connection registry ownership, `tqex_resident_column_cache`, and `column_page_cache_*` hook status fields.

- [x] Add a lazy `GetOrCreateResidentColumnPageRegistry` using the same connection ledger as the VARCHAR dictionary registry.
- [x] Clear the page registry before `ClearTqexResidentCache`, dictionary-registry reset, and ledger reset in the client-state destructor.
- [x] Reset page-query metrics at each native query and merge registry metrics into `TqexHookSnapshot`.
- [x] Append stable hook-status fields for hit/reason, hit/miss/build/rejection/eviction counts, page/column counts, resident/query/peak/requested/available/headroom bytes, and policy.
- [x] Register `tqex_resident_column_cache` with default `gpu` and validate `off|gpu|all`.
- [x] Run focused status/default/lifecycle tests against the rebuilt extension.

### Task 4: Verify and Commit

**Files:**
- Modify: only the files listed in Tasks 1-3 and this plan.

**Interfaces:**
- Consumes: completed registry and client-state wiring.
- Produces: one verified TenzzaLab commit with no physical execution integration.

- [x] Run `git diff --check` over the Phase 3 paths.
- [x] Run `.venv/bin/python -m pytest -q test_workloads/TPCH/test_resident_column_page_cache.py test_workloads/TPCH/test_resident_varchar_dictionary_cache.py`.
- [x] Build the DuckDB extension and run the C++20 registry executable.
- [x] Build and run the C++23 registry executable.
- [x] Confirm no Phase 3 diff touches `native_aggregate_backend` or `physical_tqex_execution`.
- [ ] Commit only the Phase 3 paths with `Tested:`, `Scope-risk:`, and `Not-tested:` trailers; do not push.
