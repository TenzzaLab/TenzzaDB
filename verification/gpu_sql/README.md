# TQEX GPU SQL differential verification

Run in a TQEX checkout with its Python 3.11+ environment and DuckDB 1.3.0. Use a separate native checkout if the candidate evaluator protects test paths. Point TQEX_SQL_NATIVE_ROOT at the checkout containing both the Python driver and built extension and library. A new output directory is required for every run.

```sh
export TQEX_SQL_NATIVE_ROOT=/absolute/path/to/built/checkout
python -m pip install -r verification/gpu_sql/requirements-extra.txt
TQEX_TEST_DUCKDB_NATIVE_DEVICE=cpu python -m pytest -q test/test_gpu_sql*.py
python -m verification.gpu_sql --device cpu --suite full --profiles all --sqlglot --mutations 16 --out reports/cpu
python -m verification.gpu_sql --device cuda:0 --suite smoke --out reports/smoke
```

Use an explicit device to require a GPU. The default auto setting follows the repository test resolver and may use CPU. PyTorch uses cuda:N for both CUDA and HIP. Use a new report per device. SQLGlot is optional for the core tests. It enables AST construction, mutation and deeper reduction.

## Campaigns

| Entry | Scope |
|---|---|
| make test | All gpu_sql pytest contracts alongside repository tests, with native smoke on a GPU host |
| make verify-gpu-sql | Full fixed and generated SQL for three profiles. SQL_ARGS and SQL_OUT override arguments and output location |
| make verify-sql-nightly | Seeded SQLGlot, mutation, 3-way coverage, feedback and bounded reduction. Override SQL_DEVICE and SQL_SEED |
| make verify-sql-weekly | Large inputs, 1/2/4/8 threads, memory policies, paired physical routes and concurrency |

The last two are local entry points for a GPU scheduler. The repository CI job runs the CPU contracts and seeded generation. No remote workers are provisioned. Start with a small fixture before expanding a Cartesian matrix of profiles, sizes, seeds, modes, threads, affinity and budgets.

```sh
python -m verification.gpu_sql --device cuda:0 --seeds 71747 --rows 257 --rounds 6 \
  --families joins,aggregates,windows,expressions,targeted,pipelines --profiles skew,nulls \
  --threads 1,4 --cores 2 --budgets 0,256 --modes strict --cover-strength 3 \
  --sqlglot --mutations 12 --guided 4 --out reports/first
python -m verification.gpu_sql --device cuda:0 --history reports/first --guided 8 \
  --seeds 17 --mutations 16 --profiles skew,nulls --out reports/next
python -m verification.gpu_sql --device cuda:0 --physical --families throughput \
  --suite fixed --rows 4097 --out reports/routes
python -m verification.gpu_sql --device cuda:0 --sanitizer memcheck --modes strict \
  --suite fixed --families throughput --rows 4097 --timeout 300 --out reports/memcheck
```

Use --query-seed to keep SQL fixed across different data seeds, --only to filter generator IDs and --repeat to reuse the session. Explicit mutation, covering and physical panels are additional workloads. The covering panel varies join kind, aggregation, NULL semantics and requested store budget on the first thread, affinity and mode selection. Each risk query gets at least two executions to observe cold and warm paths. A covered combination needs at least one verified native witness. A budget setting by itself does not establish eviction or spill. Physical batches use their own modes, settings and schedules. Use --clients for synchronized independent connections on the ordinary workload. NVIDIA sanitizer options also include racecheck, initcheck and synccheck.

## Generation and truth

- The full type panel crosses 33 input types with ten SQL operator templates and renamed columns. Recursive typed expressions, multi-input joins, grouped states, ordered windows, set operations, equivalent rewrites and chained pipelines extend the panel. The variance family is fixed. The optional throughput family uses bounded outputs.
- The CPU session evaluates SQL and any independent formulation on an immutable checkpointed database. Unexpected reference conflicts fail. DuckDB 1.3.0 BLOB/UUID and residual semi/anti join discrepancies are logged as cpu_variance with the independent answer used for the comparison. Review these separately. Python scalar conversion can lose time precision, so temporal tests include explicit epoch or component projections.
- Typed results preserve NULLs, duplicates and nested values. ordered=True means total order. An index tuple such as (0, 2) identifies equal-key groups. Floating bag comparison uses one-to-one matching. Specific numerical cases use exact rational or attainable reduction results. Run python -m verification.gpu_sql.numeric for controlled answer and telemetry faults.
- Use --seed-dir for trusted single-query .sql files and --duckdb-test-dir for DuckDB's test/sql directory. Only bounded, validated SELECT trees are mutated. SQLLogicTest setup statements are ignored. Passing seeds depend on the generated schema. The runner records SQL, license, source line and parent history. A mutation always gets a new CPU answer.
- --target accepts a JSON file or inline object. fixture.json contains requested and measured values. Match and NULL fractions use probe rows, hot keys use matched probes, and selectivity uses joined pairs. Aggregate input rows take precedence over conflicting filter targets. Infeasible targets are reported under unmet. UTF-8 witnesses use logical offsets around large boundaries, with bounded physical strings.

```sh
python -m verification.gpu_sql --device cuda:0 --families targeted --rounds 6 \
  --target '{"join":{"build_rows":100000,"probe_rows":1000000,"match_ratio":0.8,"duplicate_per_matched_build_key":4,"hot_key_ratio":0.3},"filter":{"target_selectivity":0.2},"aggregate":{"input_rows":640000,"groups":32},"data":{"null_ratio":0.1,"distribution":"zipf","ordering":"reverse","correlation":"negative"}}' \
  --require-coverage --out reports/target
```

## Reading the evidence

manifest.json records hardware and source hashes. A native process verifies imported modules, loaded images on Linux, thread limits and policy readback. Each seed folder contains cases.json, fixture.json, oracle.jsonl and per-process results.jsonl, summaries and binding proofs. Execution and fetch are timed together. Encoding, verification and telemetry are outside the timer.

summary.json reports correctness separately from fallback, host participation and execution-path misses. A strict successful query needs a childless native plan. A case can require zero reported host operator rows. A declared capability boundary can be explicitly rejected in strict mode. Unexpected errors, invalid references, missing rows, mismatches, failed workers or broken physical assertions fail the run. --require-coverage additionally enforces measured targets, requested combination coverage, physical contrasts and at least one eligible native result per round.

coverage.json includes a source inventory, parsed SQL signatures, the current captured TQEX plan, primary variants, runtime state and optional code evidence. The native denominator excludes reported host work, storage fallback, CPU plans and unverified worker images. Compare native_nonempty_inputs and native_nonempty_inputs_and_results against generated in sql.type_matrix. A successful empty-table plan can bypass every data-dependent kernel. A reported primary variant cannot prove every kernel or all-GPU execution. Unavailable counters remain unknown. TCR peak bytes are cumulative per process. To attach instrumented code evidence place cpu.lcov or gpu.lcov in the round's code-coverage directory then call verification.gpu_sql.coverage.summarize_coverage(out, root) with pathlib paths.

corpus.json holds witnesses. The next round samples novelty per time cost, rare or expensive paths, and uniform exploration with probabilities 0.6, 0.2 and 0.2. A common observation clock is used, falling back to sample counts. guided.jsonl stores decisions, seeds and actual newly observed tokens, guided.json records failures including the initial round. Timing-dependent selection can change across machines. Reproduce the recorded round parameters or replay its failure bundle.

## Failures and performance

Use --reduce 2 --reduce-trials 32 to bound automatic shrinkage. On failure, retain the original fixture, case and worker traces. Pass the original failures.json to --replay to re-run saved statements even without a reduction. The original fixture.db must remain in its seed directory. Existing mutation cases may gain an independent residual-join reference on replay. A reduction folder has the SQL, fixture, expected result, configuration, signatures and attempt history. Compact cases may also produce repro.sql and regression.test. Run only locally trusted replay bundles. Replaying a fixed candidate should exit successfully with original_failure_reproduced false.

```sh
python -m verification.gpu_sql --device cuda:0 --replay /path/to/reduction-000 --out reports/replay
for version in base candidate; do
  python -m verification.gpu_sql --root "/builds/$version" --device cuda:0 \
    --families throughput --suite fixed --threads 1,4,8 --rows 1048576 --modes strict \
    --repeat 6 --out "reports/$version"
done
python -m verification.gpu_sql.performance --baseline reports/base --candidate reports/candidate --out reports/performance.json
```

Keep the device idle apart from the measurement. Compare both run orders for release decisions. The first observation is warmup by default. The report separates path changes, invalid samples, non-native and comparable native pairs. A route change fails the paired gate even when fallback disappears. A zero return code says nothing about untested hardware or unobserved paths.

## Open-source foundations

Direct dependencies are [DuckDB](https://duckdb.org/docs/current/dev/sqllogictest/intro) and optional [SQLGlot](https://github.com/tobymao/sqlglot). The method draws on [SQLancer query plan guidance](https://github.com/sqlancer/sqlancer/blob/main/docs/QueryPlanGuidance.md), [Velox operator fuzzing](https://velox-lib.io/docs/develop/testing/fuzzer.html) and [RAPIDS workload qualification](https://docs.nvidia.com/spark-rapids/user-guide/latest/qualification/overview.html). [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) runs externally when selected.
