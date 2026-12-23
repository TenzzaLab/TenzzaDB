## Intent

Explain why this change is needed and which SQL/operator/runtime boundary it affects.

## Scope

- Execution modes affected:
- Workloads/queries affected:
- Native fallback/support-code changes:

## Verification

- [ ] Focused unit/integration tests
- [ ] DuckDB extension build
- [ ] Pure-native C ABI & extension unit tests
- [ ] CUDA-required tests, or an explicit reason they were not run
- [ ] Relevant ClickBench/TPC-H oracle queries
- [ ] Documentation commands verified

Commands and results:

```text
paste exact commands and concise results
```

## Benchmark impact

State dataset/SF, hardware, cold/hot/pinned rules, before/after numbers, and fallback counters. Write `Not benchmarked` when performance is unaffected.

## Lore

Use an intent-first commit subject and add useful trailers such as `Constraint:`, `Rejected:`, `Confidence:`, `Scope-risk:`, `Tested:`, and `Not-tested:`.
