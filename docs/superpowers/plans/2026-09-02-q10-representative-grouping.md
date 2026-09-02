# Q10 Representative Grouping Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the structural seven-key revenue template group by its schema-proven numeric identity and return the other six SQL group columns through a bounded resident representative-payload state.

**Architecture:** DuckDB catalog primary keys and equality-join lineage prove the determinant. The existing group-key encoder produces dense IDs from the identity slot; a new LibTorch/ATen C ABI captures one exact payload row per dense ID, validates runtime equality when requested, and exports only selected final payload. Q10 is the first consumer; Q3, Q18, and ClickBench key propagation remain separate follow-up plans after this reusable slice is qualified.

**Tech Stack:** C++20, C++23 canary, LibTorch/ATen, DuckDB 1.3.0 extension API, Python 3.11+, pytest, Nsight Systems.

**Spec:** `docs/superpowers/specs/2026-09-02-schema-proven-representative-grouping-design.md`

## Global Constraints

- SQL is the only public query input; no QID, SQL-text, table-name, column-name, or fixed-literal matching in the optimizer.
- DuckDB owns parsing, binding, catalog, and logical optimization; the accepted plan is a childless TQEX whole-query plan.
- Query execution uses C++ LibTorch/ATen only; Python is test/build tooling.
- Production native code is C++20 and must remain warning-clean in the C++23 canary.
- Tensor hot paths contain no row-count-dependent host loop and no per-row host branch; at most eight fixed component metadata iterations are allowed.
- VARCHAR equality is exact raw bytes; NULL differs from valid empty string and valid zero.
- DuckDB connections use at most eight CPU threads and 6 GB memory during the SF1 gate.
- TPC-H SF1 and ClickBench 1M remain the current acceptance scales; no 10M/SF10 claim is required.
- Existing full-key composite grouping remains the native fallback when determinant proof is unavailable.

## File responsibilities

- `test_workloads/tpch/schema_constraints.py`: canonical TPC-H primary-key installation and catalog verification used only by data preparation.
- `test_workloads/tpch/prepare_tpch.py`: dbgen orchestration and call into constraint installation.
- `native/include/tqex_representative_payload_c_api.h`: stable opaque C ABI; no LibTorch type crosses it.
- `native/src/tqex_representative_payload_c_api.cpp`: bounded tensor arenas, representative capture, exact validation, export, and metrics.
- `test_workloads/TPCH/test_libtorch_representative_payload_c_api.py`: independent CPU/CUDA ABI contract.
- `native/CMakeLists.txt`: build the representative implementation into `libtqex_libtorch`.
- `duckdb_extension/src/include/tqex/native_aggregate_backend.hpp`: C++ RAII wrapper and function-pointer surface.
- `duckdb_extension/src/tqex/native_aggregate_backend.cpp`: dynamic symbol loading, validation, and wrapper methods.
- `duckdb_extension/src/include/tqex/native_stage_graph.hpp`: identity/payload/mode plan contract.
- `duckdb_extension/src/tqex/native_stage_graph.cpp`: constructors and graph validation.
- `duckdb_extension/test/native_stage_graph_validator_test.cpp`: validator contracts.
- `duckdb_extension/src/tqex/physical_tqex_execution.cpp`: lifecycle, tensor capture, budget accounting, final selected export.
- `duckdb_extension/src/tqex/native_plan.cpp`: catalog FD extraction and structural seven-key template selection.
- `test_workloads/tpch/test_q10_stage_graph_plan.py`: generic renamed-schema/provenance/source guards.
- `test_workloads/tpch/test_q10_stage_graph_execution.py`: synthetic and SF1 CPU/CUDA exactness.
- `docs/benchmarks/`: dated Q10 master/DuckDB/native/Nsight evidence.

---

### Task 1: Preserve canonical TPC-H primary keys

**Files:**
- Create: `test_workloads/tpch/schema_constraints.py`
- Modify: `test_workloads/tpch/prepare_tpch.py`
- Modify: `test_workloads/tpch/test_prepare_tpch.py`

**Interfaces:**
- Produces: `TPCH_PRIMARY_KEYS: dict[str, tuple[str, ...]]`
- Produces: `install_tpch_primary_keys(connection: duckdb.DuckDBPyConnection) -> None`
- Produces: `read_tpch_primary_keys(connection) -> dict[str, tuple[str, ...]]`

- [ ] **Step 1: Write the failing catalog test**

```python
def test_prepare_tpch_installs_all_primary_keys(tmp_path):
    database = prepare_tpch(tmp_path / "tpch.duckdb", scale_factor=0.01)
    connection = duckdb.connect(str(database), read_only=True)
    try:
        assert read_tpch_primary_keys(connection) == TPCH_PRIMARY_KEYS
    finally:
        connection.close()
```

- [ ] **Step 2: Run the focused test and confirm it fails**

Run:

```bash
.venv/bin/python -m pytest -q \
  test_workloads/tpch/test_prepare_tpch.py::test_prepare_tpch_installs_all_primary_keys
```

Expected: failure because `duckdb_constraints()` contains no PRIMARY KEY rows.

- [ ] **Step 3: Add the canonical manifest and installer**

```python
TPCH_PRIMARY_KEYS = {
    "region": ("r_regionkey",),
    "nation": ("n_nationkey",),
    "part": ("p_partkey",),
    "supplier": ("s_suppkey",),
    "customer": ("c_custkey",),
    "orders": ("o_orderkey",),
    "partsupp": ("ps_partkey", "ps_suppkey"),
    "lineitem": ("l_orderkey", "l_linenumber"),
}

def install_tpch_primary_keys(connection):
    existing = read_tpch_primary_keys(connection)
    for table, columns in TPCH_PRIMARY_KEYS.items():
        if existing.get(table) == columns:
            continue
        quoted = ", ".join(f'"{column}"' for column in columns)
        connection.execute(f'ALTER TABLE "{table}" ADD PRIMARY KEY ({quoted})')
```

`read_tpch_primary_keys` must query `duckdb_constraints()` by table name,
constraint type, and ordered column list. A conflicting existing primary key
raises `RuntimeError`; it is never replaced.

- [ ] **Step 4: Install constraints immediately after dbgen**

In `prepare_tpch`, call `install_tpch_primary_keys(connection)` after
`CALL dbgen(...)` and before `CHECKPOINT`.

- [ ] **Step 5: Run preparation tests**

```bash
.venv/bin/python -m pytest -q test_workloads/tpch/test_prepare_tpch.py
```

Expected: all pass.

- [ ] **Step 6: Commit the loader slice**

```bash
git add test_workloads/tpch/schema_constraints.py \
  test_workloads/tpch/prepare_tpch.py \
  test_workloads/tpch/test_prepare_tpch.py
git commit -m "Preserve TPC-H primary keys"
```

---

### Task 2: Implement the representative-payload C ABI

**Files:**
- Create: `native/include/tqex_representative_payload_c_api.h`
- Create: `native/src/tqex_representative_payload_c_api.cpp`
- Create: `test_workloads/TPCH/test_libtorch_representative_payload_c_api.py`
- Modify: `native/CMakeLists.txt`

**Interfaces:**
- Produces: opaque `tqex_representative_payload_state`
- Produces: C ABI version `TQEX_REPRESENTATIVE_PAYLOAD_C_API_VERSION 1u`
- Consumes: resident `tqex_batch_state`, dense INT64 group-id slot, payload slots

- [ ] **Step 1: Write failing CPU tests for the public ABI**

The test loader must declare these exact functions:

```c
int32_t tqex_representative_payload_state_create_bounded(
    const int32_t *scalar_types, int32_t payload_count,
    int32_t validation_mode, int32_t device_index,
    int64_t max_groups, int64_t max_string_bytes,
    int64_t max_live_payload_bytes,
    tqex_representative_payload_state **state,
    char *error, size_t error_capacity);

int32_t tqex_representative_payload_state_capture_batch(
    tqex_representative_payload_state *state,
    const tqex_batch_state *batch, int32_t group_id_slot,
    const int32_t *payload_slots, int32_t payload_count,
    int64_t active_group_count, int64_t max_call_live_payload_bytes,
    char *error, size_t error_capacity);

int32_t tqex_representative_payload_state_finalize_validation(
    tqex_representative_payload_state *state,
    char *error, size_t error_capacity);
```

Tests must cover first discovery, cross-morsel reuse, selected rows, numeric
payload, raw VARCHAR, NULL versus empty, embedded NUL, and a deferred mismatch
reported only by finalize.

- [ ] **Step 2: Run tests and confirm missing-symbol failure**

```bash
TQEX_TEST_LIBTORCH_REQUIRED=1 .venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_libtorch_representative_payload_c_api.py
```

Expected: failure loading `tqex_representative_payload_*` symbols.

- [ ] **Step 3: Add the header, source, and CMake entry**

Use these scalar codes:

```c
TQEX_REPRESENTATIVE_SCALAR_INT32 = 1,
TQEX_REPRESENTATIVE_SCALAR_INT64 = 2,
TQEX_REPRESENTATIVE_SCALAR_BOOL = 5,
TQEX_REPRESENTATIVE_SCALAR_STRING = 6,
```

Use validation modes `PROVEN = 1` and `RUNTIME_EXACT = 2`.

- [ ] **Step 4: Implement tensorized capture**

The implementation sequence is fixed:

```text
selected rows
  -> selected dense group ids
  -> scatter_reduce(amin) first row for new ids
  -> index_select representative payload
  -> append geometric arenas
  -> gather representative for all selected rows
  -> tensor validity/value/raw-byte comparison
  -> resident violation OR
```

VARCHAR copying/comparison must form row owners, byte offsets, source
positions, and destination positions with `cumsum`, `repeat_interleave`,
`index_select`, and `index_copy_`. No loop may scale with row or byte count.

- [ ] **Step 5: Add bounded metrics and export**

Expose fixed-width and string selected-window export plus:

```c
int64_t tqex_representative_payload_active_group_count(...);
int64_t tqex_representative_payload_current_string_bytes(...);
int64_t tqex_representative_payload_current_live_payload_bytes(...);
int64_t tqex_representative_payload_peak_live_payload_bytes(...);
void tqex_representative_payload_state_destroy(...);
```

Preflight exact budget and minus-one rejection. A post-publication exception
poisons the state; a pre-mutation budget rejection leaves it reusable.

- [ ] **Step 6: Run the full CPU ABI file**

```bash
make -C native
.venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_libtorch_representative_payload_c_api.py
```

Expected: all CPU tests pass; CUDA tests skip inside the sandbox.

- [ ] **Step 7: Run real CUDA parity outside the sandbox**

```bash
TQEX_TEST_LIBTORCH_REQUIRED=1 .venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_libtorch_representative_payload_c_api.py \
  -k cuda
```

Expected: CPU/CUDA dense payload, validation, and export results are identical.

- [ ] **Step 8: Commit the standalone ABI**

```bash
git add native/include/tqex_representative_payload_c_api.h \
  native/src/tqex_representative_payload_c_api.cpp native/CMakeLists.txt \
  test_workloads/TPCH/test_libtorch_representative_payload_c_api.py
git commit -m "Add resident representative payload state"
```

---

### Task 3: Load the representative ABI in the DuckDB extension

**Files:**
- Modify: `duckdb_extension/src/include/tqex/native_aggregate_backend.hpp`
- Modify: `duckdb_extension/src/tqex/native_aggregate_backend.cpp`
- Test: `test_workloads/TPCH/test_libtorch_representative_payload_c_api.py`

**Interfaces:**
- Consumes: Task 2 C symbols
- Produces: `NativeRepresentativePayloadProgram`
- Produces: `CreateRepresentativePayload`, `CaptureRepresentativePayload`, `FinalizeRepresentativePayloadValidation`, export, and metric methods

- [ ] **Step 1: Add compile-time API shape assertions to the Python source contract test**

Assert that the wrapper header names the RAII class and every method, and that
the backend source loads the versioned symbols only when
`requirements.representative_payload` is true.

- [ ] **Step 2: Add the requirements bit and RAII class**

```cpp
struct NativeAggregateBackendRequirements {
    // existing fields
    bool representative_payload = false;
};

class NativeRepresentativePayloadProgram {
public:
    ~NativeRepresentativePayloadProgram();
    tqex_representative_payload_state *State() const;
private:
    tqex_representative_payload_state *state;
    RepresentativeDestroyFunction destroy;
};
```

- [ ] **Step 3: Load, version-check, and wrap the C ABI**

Failure messages must identify `representative payload`, the missing feature,
and the library path. The extension must not expose an ATen or LibTorch object
through its public C boundary.

- [ ] **Step 4: Build the extension and load it in a focused test**

```bash
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
.venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_libtorch_representative_payload_c_api.py
```

- [ ] **Step 5: Commit the loader wrapper**

```bash
git add duckdb_extension/src/include/tqex/native_aggregate_backend.hpp \
  duckdb_extension/src/tqex/native_aggregate_backend.cpp \
  test_workloads/TPCH/test_libtorch_representative_payload_c_api.py
git commit -m "Load representative payload programs"
```

---

### Task 4: Extend the StageGraph contract and runtime

**Files:**
- Modify: `duckdb_extension/src/include/tqex/native_stage_graph.hpp`
- Modify: `duckdb_extension/src/tqex/native_stage_graph.cpp`
- Modify: `duckdb_extension/test/native_stage_graph_validator_test.cpp`
- Modify: `duckdb_extension/src/tqex/physical_tqex_execution.cpp`

**Interfaces:**
- Consumes: Task 3 wrapper
- Produces: `NativeRepresentativePayloadMode`
- Produces: identity/payload-aware `NativeGroupEncodeStageSpec`
- Produces: selected representative payload export during `FinalizeOutput`

- [ ] **Step 1: Add failing validator cases**

Add cases for empty identity, overlapping identity/payload, payload with mode
NONE, unsupported payload physical type, undeclared node input, and valid
INT64-identity/VARCHAR-payload configuration.

- [ ] **Step 2: Add the enum and delegating constructor**

```cpp
enum class NativeRepresentativePayloadMode : uint8_t {
    NONE,
    PROVEN_DETERMINANT,
    RUNTIME_EXACT,
};
```

Keep the old constructor source-compatible by mapping all old `key_slots` to
`identity_key_slots`, an empty payload list, and mode NONE.

- [ ] **Step 3: Implement validator rules and run the validator executable**

```bash
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
duckdb_extension/build/release/extension/tqex_planner/tqex_stage_graph_validator_test
```

Expected: every negative case fails for its declared reason and the valid graph
passes.

- [ ] **Step 4: Integrate lifecycle and update order**

In `InitializeGroups`, create the identity group encoder and optional
representative program. In `UpdateGroups`, execute identity encode, capture,
then grouped aggregate update. In `FinalizeOutput`, finalize validation before
ordering or exporting public values.

- [ ] **Step 5: Integrate memory accounting**

`GroupPayload`, `GroupPeakPayload`, and `RequireLive` must include current and
peak representative arena bytes, capture workspace, and old/new growth overlap.
No cache, hash, grouped state, or prepared literal may be omitted.

- [ ] **Step 6: Export selected identity and payload components**

Final output maps each requested group component to either identity export or
representative export, using the same selected dense-id order from FINAL_ORDER.
Only final bounded rows cross to DuckDB values.

- [ ] **Step 7: Run native and extension boundary suites**

```bash
make -C native test
.venv/bin/python -m pytest -q \
  test/test_sql_cli.py test/test_duckdb_tqex_bridge.py \
  test_workloads/TPCH/test_duckdb_execution_modes.py \
  test_workloads/TPCH/test_duckdb_whole_query_execution.py
```

- [ ] **Step 8: Commit StageGraph integration**

```bash
git add duckdb_extension/src/include/tqex/native_stage_graph.hpp \
  duckdb_extension/src/tqex/native_stage_graph.cpp \
  duckdb_extension/test/native_stage_graph_validator_test.cpp \
  duckdb_extension/src/tqex/physical_tqex_execution.cpp
git commit -m "Carry representative payloads through StageGraph"
```

---

### Task 5: Derive catalog functional dependencies and enable Q10

**Files:**
- Modify: `duckdb_extension/src/tqex/native_plan.cpp`
- Modify: `test_workloads/tpch/test_q10_stage_graph_plan.py`
- Modify: `test_workloads/tpch/test_q10_stage_graph_execution.py`

**Interfaces:**
- Consumes: Task 1 catalog constraints and Task 4 plan/runtime contract
- Produces: `TryDeriveRepresentativeGrouping(...)`
- Produces: seven-key revenue template with one identity and six payload slots

- [ ] **Step 1: Add failing renamed-schema plan tests**

Synthetic tables must declare primary keys on the determinant tables. Assert
the prepared support message reports representative grouping and that source
guards still reject QID, canonical table names, canonical column names, and
fixed date/string literals.

- [ ] **Step 2: Add full-key fallback tests**

Create the same logical query without primary keys and assert it remains
required-native but selects the existing full composite key. Add a payload
conflict case under RUNTIME_EXACT and assert a stable native validation error.

- [ ] **Step 3: Implement catalog unique-key extraction**

Read `TableCatalogEntry::GetConstraints()`, accept only PRIMARY KEY or non-null
UNIQUE constraints, and map their logical columns to physical scan positions.
Store table/catalog identity with the prepared decision so a rebind cannot
reuse stale proof.

- [ ] **Step 4: Implement FD closure**

Build equality classes from INNER join conditions. Seed each unique key with
all direct columns from its table row. Propagate through equality into a target
whose complete unique key is covered. Enumerate group-key subsets (maximum
eight keys), choose the smallest closure covering all group expressions, and
prefer fixed-width numeric identities.

- [ ] **Step 5: Select the representative template**

For the existing seven-key revenue shape, use the derived entity key as the
identity and the other six group slots as payload. If closure fails, preserve
the existing seven-key composite plan without changing support.

- [ ] **Step 6: Run Q10 synthetic and SF1 CPU tests**

```bash
.venv/bin/python -m pytest -q \
  test_workloads/tpch/test_q10_stage_graph_plan.py \
  test_workloads/tpch/test_q10_stage_graph_execution.py \
  -k 'not cuda'
```

- [ ] **Step 7: Run Q10 real CUDA tests**

```bash
.venv/bin/python -m pytest -q \
  test_workloads/tpch/test_q10_stage_graph_execution.py
```

Expected: CPU, pure-GPU, and hybrid match DuckDB exactly; child count and
fallback count remain zero.

- [ ] **Step 8: Commit the Q10 rule**

```bash
git add duckdb_extension/src/tqex/native_plan.cpp \
  test_workloads/tpch/test_q10_stage_graph_plan.py \
  test_workloads/tpch/test_q10_stage_graph_execution.py
git commit -m "Use schema-proven grouping for Q10 templates"
```

---

### Task 6: Qualify performance and affected-query behavior

**Files:**
- Modify: `docs/benchmarks.md`
- Create: `docs/benchmarks/2026-09-02-tpch-q10-representative-grouping.json`
- Modify: `README.md` only if the result changes a stable project-level claim

**Interfaces:**
- Consumes: Tasks 1-5 complete build
- Produces: machine-readable Q10 native/master/DuckDB and Nsight evidence

- [ ] **Step 1: Run focused Q10 schema-v4 benchmark**

```bash
.venv/bin/python test_workloads/TPCH/benchmark_native_vs_python.py \
  --workload tpch \
  --database test_workloads/tpch/tpch-sf1.duckdb \
  --scale-factor 1 --queries 10 \
  --native-mode tqex-gpu --device cuda:0 \
  --baseline-mode python --warmups 1 --runs 5 \
  --threshold 2.0 --require-native \
  --results-json /tmp/tpch-q10-representative.json
```

- [ ] **Step 2: Capture one warm resident Q10 with Nsight Systems**

Use a CUDA-profiler-API capture range around one post-warmup execution. Record
`cudaLaunchKernel`, `cudaStreamSynchronize`, `cudaMemcpyAsync`, total GPU kernel
time, stage-cache hit/bytes, and wall time. Do not commit `.nsys-rep` files.

- [ ] **Step 3: Compare against both baselines**

Record:

- isolated main `2fffdf55` canonical-date, GPU-LIMIT median 4.713 ms;
- independently timed DuckDB CPU median from the same run;
- current native samples and medians;
- exact oracle status and zero fallback.

If Q10 remains below 2x DuckDB, report `NOT_MET` and use the profile to choose
the next template or AOTInductor stage. Do not weaken the gate.

- [ ] **Step 4: Run affected TPC-H cross-query correctness**

```bash
.venv/bin/python -m test_workloads.tpch.verify_tpch \
  --database test_workloads/tpch/tpch-sf1.duckdb \
  --mode tqex-gpu --device cuda:0 --require-native \
  --queries 1,3,7,9,10,16,18,20

.venv/bin/python -m test_workloads.tpch.verify_tpch \
  --database test_workloads/tpch/tpch-sf1.duckdb \
  --mode tqex-hybrid --device cuda:0 --require-native \
  --queries 1,3,7,9,10,16,18,20
```

- [ ] **Step 5: Run final build and documentation checks**

```bash
make -C native
make -C native canary-cxx23
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
.venv/bin/python -m pytest -q test/test_documentation.py
git diff --check
```

- [ ] **Step 6: Commit and push the qualification checkpoint**

```bash
git add docs/benchmarks.md \
  docs/benchmarks/2026-09-02-tpch-q10-representative-grouping.json \
  README.md
git commit -m "Qualify representative grouping on Q10"
git push origin dev/duckdb-integration
```

The commit Lore must state exact tested queries, hardware, medians, launch
counts, fallback status, scope risk, and every untested full-workload gate.

---

## Plan self-review

- Spec coverage: constraint preservation, FD derivation, representative C ABI,
  StageGraph runtime, Q10 template, tensor rules, budgets, CUDA, Nsight, and
  dual-baseline evidence are each assigned to a task.
- Deferred by scope: Q3/Q18 enablement, ClickBench WatchID installation and
  optimization, systematic 65-query profiler automation, README/project-layout
  restructuring, and AOTInductor provider implementation each require a
  separate follow-up plan after Q10 infrastructure is proven.
- Type consistency: `NativeRepresentativePayloadMode`,
  `NativeRepresentativePayloadProgram`, and the representative C ABI names are
  consistent across Tasks 2-5.
- Fallback consistency: lack of determinant proof preserves the existing full
  native composite plan; runtime validation never falls back to DuckDB.

