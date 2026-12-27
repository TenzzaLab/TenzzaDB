# Extension Owner Guidelines (`extension/`)

Subsystem contract for the DuckDB 1.3.0 C++11 extension (`extension/src/` and `extension/tests/`). Complements root `AGENTS.md`.

---

## 1. Internal Acyclic Architecture & Layer Boundaries (`SC-12`)

Data and control flow strictly top-down — **zero reverse includes** (enforced by `tests/test_arch_invariants.py`):

```text
DuckDB LogicalPlan
  -> extension/src/plan/       [OWNER:PLAN_ADMIT]      Capability admission & pure Physical IR
  -> extension/src/optimizer/  [OWNER:OPTIMIZER_ROUTE] Static route, cost, conservative AOT, AQE policy
  -> extension/src/planner/    [OWNER:PLANNER_LOWER]   One-time PhysicalExprPlan & GpuPipelineGraph lowering
  -> extension/src/executor/   [OWNER:EXECUTOR_EXEC]   Scheduler + AQE + 3-Facet Operators + ExprOp Table
       |-> aqe_runtime.*       [OWNER:AQE_RUNTIME]     ONLY runtime adaptive decision maker
       |-> abi/                Pure-C11 dynamic loader bridge to libtenzza_engine (184 symbols)
       `-> storage/            [OWNER:STORAGE_IO]      .tzdb / DuckDB / Parquet / Vortex adapters
```

- **Hard Include Rules**: `plan/` never includes `optimizer/`, `planner/`, or `executor/`. Neither `plan/`, `optimizer/`, nor `planner/` ever includes `executor/`. `executor/` NEVER includes `optimizer/`.
- **Compiler Standard**: Strict `-std=c++11`, `0` warnings on modified lines, **0 patches to `third_party/duckdb/`**.
- **LOC Budget**: `extension/src/executor/` recursive total `.cpp` + `.hpp` MUST remain **`<= 55,000` LOC** (refactor target **`<= 52,000` LOC**); every file `<= 2,500` LOC (soft target `<= 1,500`), pure LF (`0` CR).

---

## 2. Executor Minimalist Contract: Scheduler + AQE + 3-Facet Operators

Inside `extension/src/executor/`, **nothing except three clean components is permitted**:

1. **Scheduler (`pipeline_executor.{hpp,cpp}`)**:
   - Drives `GpuPipelineGraph` stages and breakers.
   - Owns `PipelineStreamContext` (async stream ring; zero default-stream stalls), `PipelineBufferRegistry` (ref-counted VRAM buffers, multi-slot sync before free, 0-leak abort drain), cancellation, and breaker callbacks.
2. **Runtime Adaptation — AQE Only (`aqe_runtime.{hpp,cpp}`)**:
   - The **sole** runtime decision maker in `executor/`.
   - Consumes **only measured runtime observations** (`MemoryArbitrator` live headroom, measured post-filter row/byte counts, measured join build cardinality, SMEM/hash overflow signals).
   - Every transition MUST be authorized by `PhysicalNodePlan::aqe_fallback` and emit an `AqeTriggerRecord` for `EXPLAIN ANALYZE` attribution (`[OWNER:AQE_RUNTIME]`).
3. **3-Facet Physical Operators & Table-Driven `ExprOp`**:
   - **Dataflow Facet**: every physical operator implements `GpuSource` (`Produce`), `GpuOperator` (`Process`), and/or `GpuSink` (`Consume` + `Finalize`), dispatched at pipeline/morsel granularity (zero per-row virtual dispatch). Whole-stage GPU fusion (`E5 JIT` / fused AOT) is exposed as a first-class `FusedStageOp`.
   - **Descriptor Facet**: every operator variant publishes a pure declarative `OperatorDescriptor` (supported shapes/encodings, `AotGateClass`, required `DataFeatureTrust`, cost/memory model hooks) read exclusively by `plan/` and `optimizer/`.
   - **Optional AQE Facet (`IAqeAdaptable`)**: implemented only by memory/skew-sensitive breakers (`HashAgg`, `Window`, `JoinProbe`, `SetOp`, `Sort/TopN`). Pure operators (`Filter`, `Projection`, `TinyAlu`) omit it and are structurally deterministic.
   - **Table-Driven `ExprOp`**: `planner/expr_compiler/physical_expr_planner.{hpp,cpp}` compiles every admitted expression once into `PhysicalExprPlan` (`extension/src/plan/expr_exec_plan.hpp`). `executor/` executes compiled ops via a flat `op_table[op.kind]` dispatch — **zero runtime AST matching**.

---

## 3. Non-Negotiable `extension/` Iron Laws (`SC-19a/b/c`)

1. **Zero `Try*` in `extension/src/executor/` (`SC-19a`)**:
   - **0** `Try[A-Z]*` function definitions or declarations and **0** `if (TryA) else if (TryB)` route-probing chains inside `extension/src/executor/`.
   - Operator dispatch is a single exhaustive switch/table lookup over the concrete strategy stamped by `optimizer/` + `planner/`. If a stamped plan violates a static precondition, fail fast with `[OWNER:PLANNER_LOWER]` or `[OWNER:PLAN_ADMIT]`.
2. **Zero Static Estimates in `extension/src/executor/` (`SC-19b`)**:
   - **0** references to `estimated_cardinality`, `has_estimated_cardinality`, `est_ndv`, `est_max_ndv`, or static `selectivity` inside `extension/src/executor/` (sole read-only exception: `explain_analyze.{hpp,cpp}`).
3. **Conservative Data-Feature AOT Gate in `optimizer/` (`SC-19c`)**:
   - Every AOT/fast-path MUST declare `AotGateClass::ShapeOrEncodingOnly` or `AotGateClass::DataFeatureDependent`.
   - `DataFeatureDependent` strategies MUST reject `DataFeatureTrust::UnverifiedEstimate` and activate ONLY on `HardDomainBound`, `StorageMetadataExact`, `BuildSideMeasured`, or zero-cliff bounded AQE; default conservatively to general cliff-free paths (`HashGroupedGlobal`/`Partitioned`, `HashJoinMaterialized`, `E3`/`E4`/`E5`).
4. **Bitmask, Pinning, Host-Scalar, & Metal Admission Safety**:
   - Every `StoreRef` consumer MUST hold `ScopedStoreRefPinGuard`.
   - Every overflow-checked expression/cast MUST intersect `input.filter_bitmask` so masked-out rows never throw spurious errors.
   - Zero unexpected `host_scalar_rows` (`TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1`); keep `levenshtein`/`editdist3` strictly `ALLOWED_MASKED_HOST`.
   - Any CUDA/ROCm-only capability not yet implemented in `engine/metal/` MUST be guarded with `#ifndef __APPLE__` in `extension/src/plan/gpu_capability_contract.hpp`.

---

## 4. Adding a New Operator or Expression Checklist

1. Declare capability & backend support in `extension/src/plan/gpu_capability_contract.hpp` (`#ifndef __APPLE__` if Metal deferred) and IR spec in `exec_ir.hpp` / `expr_exec_plan.hpp`.
2. Register `AotGateClass`, `DataFeatureTrust`, and cost/memory model in `extension/src/optimizer/physical/`.
3. Lower AST & pre-extract all literal/regex/cast metadata once in `extension/src/planner/`.
4. Implement the deterministic Facet or `ExprOp` handler in `extension/src/executor/` (0 `Try*`, 0 static estimates; attach `IAqeAdaptable` only if live VRAM/skew adaptation is required).
5. Add unit + differential tests and verify:
   ```bash
   make build && rm -f extension/build/libtenzza_engine.so extension/build/release/extension/tenzza/libtenzza_engine.so
   make lint REQUIRE_CODEGEN=0
   flock /tmp/tenzza_gpu_test.lock ctest --test-dir extension/build/release/extension/tenzza --output-on-failure
   flock /tmp/tenzza_gpu_test.lock PYTHONPATH=python:. .venv/bin/python -m pytest -q \
     tests/test_arch_runtime_invariants.py tests/test_shape_first_aqe_no_cliff.py \
     verification/variants/test_dispatch_cliffs.py verification/generalization/test_antihack_metamorphic_and_host_leak.py \
     tests/test_poison_corpus_differential_fuzzer.py
   ```
