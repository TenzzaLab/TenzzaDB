# Resident Column Pages Phase 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add batch ABI v7 immutable native column-page capture/attachment and vectorized selected-column host gather without integrating an execution cache.

**Architecture:** An opaque page owns shallow ATen tensor references copied from one raw batch column. A new query batch shallow-attaches those tensors into a local column descriptor, while selected export gathers fixed-width or TCR VARCHAR payloads through vectorized ATen operations and copies dense results to caller-provided host buffers.

**Tech Stack:** C++20/C++23, LibTorch ATen, C ABI, Python `ctypes`, `unittest`

**Spec:** `docs/superpowers/specs/2026-09-02-resident-column-pages-design.md`

## Global Constraints

- Modify only `native/include/tqex_batch_c_api.h`, `native/src/tqex_batch_internal.hpp`, `native/src/tqex_batch_c_api.cpp`, and `test_workloads/TPCH/test_libtorch_batch_c_api.py`, plus this approved spec and plan.
- Preserve opaque ownership across the C ABI; never expose LibTorch objects.
- Page capture and attachment must not copy resident payload.
- Page storage is immutable; selection and dictionary metadata remain batch-local.
- Gather must use vectorized ATen operations and no per-row C++ loops.
- Compile the production backend as C++20 and keep the C++23 canary warning-clean.
- Commit with TenzzaLab authorship after verification and do not push.

---

### Task 1: Lock the ABI Contract with Focused Tests

**Files:**
- Modify: `test_workloads/TPCH/test_libtorch_batch_c_api.py`

**Interfaces:**
- Consumes: existing `tqex_batch_create`, numeric/string add, selection, dictionary, and destroy APIs.
- Produces: ctypes declarations and failing tests for ABI version 7, page capture/metadata/attach/destroy, and selected export/gather.

- [ ] Add ctypes definitions for `tqex_column_page`, `tqex_batch_column_export`, page functions, export preflight, and gather.
- [ ] Add CPU tests proving numeric and VARCHAR round trips, selection and explicit-index gather, alias lifetime after source destruction, local metadata mutation, row-count/device rejection, and malformed capacities.
- [ ] Add a CUDA-conditional subprocess test proving page and alias teardown completes before process shutdown.
- [ ] Run `.venv/bin/python -m pytest -q test_workloads/TPCH/test_libtorch_batch_c_api.py` and confirm the new symbols/version fail before implementation.

### Task 2: Implement Opaque Immutable Pages

**Files:**
- Modify: `native/include/tqex_batch_c_api.h`
- Modify: `native/src/tqex_batch_internal.hpp`
- Modify: `native/src/tqex_batch_c_api.cpp`
- Test: `test_workloads/TPCH/test_libtorch_batch_c_api.py`

**Interfaces:**
- Consumes: `TqexBatchColumn` tensors and existing batch device/row-count contracts.
- Produces: `tqex_batch_capture_column_page`, page metadata functions, `tqex_batch_attach_column_page`, and `tqex_column_page_destroy`.

- [ ] Bump `TQEX_BATCH_C_API_VERSION` to `7u` and declare opaque page ownership plus metadata functions.
- [ ] Store page row count/device/scalar type, immutable raw tensor descriptors, and checked logical resident bytes in `tqex_batch_internal.hpp`.
- [ ] Implement capture validation, stripping dictionary metadata while shallow-copying raw tensors.
- [ ] Implement attachment validation and shallow local-descriptor insertion without altering either page or source batch.
- [ ] Run the focused CPU page tests and fix contract failures.

### Task 3: Implement Vectorized Selected Export and Gather

**Files:**
- Modify: `native/include/tqex_batch_c_api.h`
- Modify: `native/src/tqex_batch_c_api.cpp`
- Test: `test_workloads/TPCH/test_libtorch_batch_c_api.py`

**Interfaces:**
- Consumes: a batch column slot and either current selection or caller-provided resident INT64 row indices.
- Produces: `tqex_batch_export_column_metadata` and `tqex_batch_gather_column` for dense fixed-width or offsets/bytes VARCHAR host output.

- [ ] Declare a C export metadata struct containing scalar type, row count, and VARCHAR byte count, plus selection-mode constants.
- [ ] Implement checked resident row-index resolution with `nonzero` or one host-to-device index transfer.
- [ ] Preflight selected shape and VARCHAR byte length using ATen gathers and reductions.
- [ ] Gather values/validity or TCR offsets/bytes with ATen and copy each dense tensor once to caller buffers.
- [ ] Reject invalid slots, modes, indices, and insufficient capacities before writing output.
- [ ] Run all focused batch C API tests.

### Task 4: Verify Portability and Lifecycle

**Files:**
- Test: `test_workloads/TPCH/test_libtorch_batch_c_api.py`

**Interfaces:**
- Consumes: the completed ABI v7 implementation.
- Produces: verified CPU/CUDA lifecycle behavior and warning-clean C++20/C++23 builds.

- [ ] Run the focused Python test file on CPU.
- [ ] Run its CUDA-conditional cases when `TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:N` and real GPU access are available; otherwise record the skip.
- [ ] Run `make -C native test` for the C++20 production boundary.
- [ ] Run the repository's C++23 canary target or equivalent configured canary command.
- [ ] Inspect the scoped diff for LibTorch leakage, row loops, ownership ambiguity, and unrelated changes.
- [ ] Commit the spec, plan, four scoped implementation files, and tests with an intent-first subject and `Tested:`/`Not-tested:` trailers under TenzzaLab authorship; do not push.
