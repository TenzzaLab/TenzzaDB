# Fused WHERE/SELECT implementation handoff

This change preserves two complete scalar execution paths inside the same childless TQEX engine.

- `tqex_expression_fusion=off` uses the existing `ApplyFilter` followed by `ApplyExpression` ATen programs.
- `auto` selects only production-qualified fused providers; the filtered-linear CPU provider now qualifies.
- `required` proves that a fused provider was prepared; lack of a provider is a prepare-time support failure.

The prepared `NativePlan` always retains the original filter and expression programs. It may additionally own a `NativeFusedExpressionProgram` built from copied filter clauses and expression bytecode. One shared morsel helper chooses the path and maps appended projection slots back into the plan runtime inputs. `tqex_hook_status()` reports both `expression_fusion_policy` and `expression_fusion_selected` for A/B evidence.

The generic CPU fused provider evaluates fixed-width WHERE clauses and SELECT postfix slices in one `at::parallel_for` row loop. It is correct but remains experimental: the original 5M-row probe measured 0.273 seconds fused versus 0.037 seconds through vectorized ATen.

The optimized provider recognizes a same-column INT32 comparison whose affine projection is consumed by SUM/COUNT. It folds the projection coefficients into the linear aggregate specs and performs comparison, input validity, existing selection, SUM, and COUNT in one parallel loop. Two alternating 20-execution runs of `SELECT SUM(a * 2 + 1) FROM fusion_bench WHERE a >= 1000000` produced a combined 0.011681-second fused median versus 0.0280195 seconds unfused, a 2.399x speedup. Both returned `24000000000000`. Other numeric types remain `required`-only until separately benchmarked.
The exact samples are stored in [`docs/benchmarks/fused-where-select-cpu-development.json`](../benchmarks/fused-where-select-cpu-development.json).

Device portability is intentional: the fused-program ABI contains typed SQL IR and LibTorch tensor slots, not CUDA source or driver handles. CUDA, ROCm/AMD, and future accelerators retain the unfused ATen path until an AOTInductor-style provider is added. Provider cache keys must include device type/architecture, PyTorch version, IR fingerprint, and nullability contract.

Focused verification:

```bash
make -C native
.venv/bin/python -m unittest -v \
  test_workloads.TPCH.test_libtorch_filter_c_api \
  test_workloads.TPCH.test_libtorch_expression_c_api \
  test_workloads.TPCH.test_libtorch_fused_expression_c_api
.venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_duckdb_execution_modes.py \
  test_workloads/TPCH/test_duckdb_native_aggregate_plan.py
```

The optimized implementation is included directly in the shared `dev/duckdb-integration` integration commit. The isolated `codex/fused-where-select` branch remains only as reviewable development history; do not merge its temporary snapshot commit separately.
