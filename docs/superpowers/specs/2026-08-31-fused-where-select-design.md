# Fused WHERE and SELECT Expression Design

## Goal

Execute supported fixed-width `WHERE` predicates and `SELECT` scalar expressions inside the LibTorch C++ backend without materializing one ATen tensor per SQL operator. Prepared native plans should compile once and reuse the fused executor across subsequent executions.

## Scope

The first production slice covers BOOL, INT32, INT64, FLOAT32, FLOAT64, DATE, and TIMESTAMP inputs with SQL validity. It accepts the existing native comparison, null-check, `IN`, boolean, arithmetic, comparison, cast, `CASE WHEN`, year extraction, and minute truncation instruction families when their scalar types are supported. String predicates, joins, sorting, row compaction, and aggregate state updates remain separate execution boundaries.

No public Python API changes are required. Python remains a thin SQL/CLI surface. DuckDB C++ continues parsing, binding, optimizing, and lowering SQL into an immutable `NativePlan`.

## Architecture

`PrepareTqexPlan` creates the existing filter and expression programs for compatibility, then creates a combined `NativeFusedExpressionProgram` from the same copied clauses, instructions, output specifications, and input type metadata. The fused program is owned by the prepared native plan.

At morsel execution, one backend call receives the resident `NativeBatch`, filter input slots, and expression input slots. It intersects the batch selection and appends projection outputs. If a plan has unsupported fused semantics, preparation retains the existing separate `ApplyFilter` and `ApplyExpression` path. Required-native behavior is unchanged because fusion is an optimization inside the TQEX engine, not a new engine fallback.

### CPU

The CPU implementation runs one parallel row loop. Each worker reuses scratch registers while evaluating the topologically ordered filter clauses and postfix expression slices. Values and validity travel together, preserving three-valued boolean logic, integer divide-by-zero nulling, casts, and `CASE` behavior. No intermediate ATen tensors are allocated.

### Accelerator providers

The core fused program is device-neutral and owns only typed SQL IR plus LibTorch tensor slot contracts. The first implementation provides the CPU single-loop backend. CUDA, ROCm, and future accelerators use the existing unfused ATen path until a matching fused provider is registered. The intended portable provider is an AOTInductor artifact compiled for the active PyTorch device backend and loaded by the C++ runtime; NVIDIA-only NVRTC code must not become a core dependency or change the plan ABI.

Prepared plans cache a provider handle by device type, architecture, PyTorch version, IR fingerprint, and nullability contract. A missing provider is a normal `auto` outcome, not an execution failure. A future `required` fusion policy fails during preparation when no matching provider exists.

## Fusion Policy

- `off`: always use the existing separate ATen filter and expression programs.
- `auto`: use only a production-qualified fused provider; otherwise use the existing path.
- `required`: require a fused provider and fail during preparation if unavailable.

The policy is connection-local so fused and unfused A/B runs can share one process without global environment changes. The generic CPU scalar-loop provider is experimental and selected only by `required`. A narrower filtered-linear provider combines one same-column INT32 comparison, an affine projection, and SUM/COUNT in one CPU loop; an alternating 5M-row prepared-query gate measured 2.399x versus unfused ATen, so that exact provider is eligible for `auto`.

## Correctness and Safety

- The fused evaluator must match the existing filter and expression C APIs byte-for-byte for values, validity, and selection.
- Unsupported opcodes, types, non-finite embedded literals, excessive inputs/outputs, and malformed programs are rejected during creation.
- Provider compilation or launch failure is an execution error after the fused path is selected; it must not silently switch within a prepared execution.
- CPU execution remains available when the plan is placed on CPU. Accelerator-specific code stays behind the provider boundary.
- The implementation caps fused-program inputs, outputs, and instruction count to bound scratch state and provider artifacts.

## Verification

Unit tests compile the C API independently and compare fused results against expected SQL null semantics on CPU. Existing native plan tests exercise `off`, `auto`, and `required` policy behavior and verify that fusion does not change supported-query results or engine fallback contracts. Accelerator tests remain provider-specific and must cover CUDA and ROCm separately when those providers are added.

## Acceptance

- Supported fixed-width filter/projection programs execute through one fused backend call per resident morsel.
- Repeated prepared executions reuse the same fused program/provider handle.
- Existing filter-only, expression-only, grouped, ordered, and aggregate results remain correct.
- The native C API suite and focused DuckDB execution-mode tests pass.
- Documentation identifies CPU as the first fused provider and records accelerator-provider work separately.
