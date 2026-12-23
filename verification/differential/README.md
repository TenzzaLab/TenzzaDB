# TenzzaDB GPU SQL Differential Verification

Use `--families adversarial --suite fixed` for the complete residual comparator matrix,
overlapping OR branches, calendar boundaries and partition analytics. `--suite random`
rotates comparators and varies skew, calendar units, group counts and quantiles by seed.
Inputs use bounded `src.rid` prefixes; use at least 8192 rows for full fixture density.
SQL parity alone does not establish that a specific rewrite or physical codec ran.

Run in a TenzzaDB checkout with its Python 3.11+ environment and DuckDB 1.3.0. Point `TENZZA_SQL_NATIVE_ROOT` at the checkout containing both `python/tenzza/` and built `extension/` + `engine/` artifacts. A new output directory is required for every run.

```bash
export TENZZA_SQL_NATIVE_ROOT=/absolute/path/to/built/checkout
python -m pip install -r verification/differential/requirements-extra.txt
TENZZA_TEST_DEVICE=cpu python -m pytest -q tests/test_gpu_sql*.py
python -m verification.differential --device cpu --suite full --profiles all --sqlglot --mutations 16 --out reports/cpu
python -m verification.differential --device cuda:0 --suite smoke --out reports/smoke
```

Use an explicit GPU device (`cuda:0` or `gpu`) to require native GPU execution. The default `auto` setting resolves via `verification.core.gpu_probe` (`tenzza._probe`) with zero PyTorch dependency. Any GPU run that executes `0` native GPU cases fails closed via `require_gpu_executed()`.

| Entry point | Scope |
|---|---|
| `make test` | Differential pytest contracts alongside core repository tests |
| `python -m verification.differential --device cuda:0 --suite smoke` | Fast GPU differential smoke campaign |
| `python -m verification.differential --device cuda:0 --physical --cover-strength 2` | Paired physical variant/policy verification & combinatorial coverage |

## Targeted Generation, Coverage, Replay & Performance Pairing

```bash
python -m verification.differential --device cuda:0 --families targeted --rounds 6 \
  --target '{"join":{"build_rows":100000,"probe_rows":1000000,"match_ratio":0.8,"duplicate_per_matched_build_key":4,"hot_key_ratio":0.3},"filter":{"target_selectivity":0.2},"aggregate":{"input_rows":640000,"groups":32},"data":{"null_ratio":0.1,"distribution":"zipf","ordering":"reverse","correlation":"negative"}}' \
  --out reports/targeted
```

`coverage.json` records a source inventory, parsed SQL signatures, captured `last_plan_json`, primary variants, runtime state, and optional external LCOV code coverage (`code-coverage/{cpu,gpu}.lcov`).

```bash
python -m verification.differential --device cuda:0 --replay /path/to/reduction-000 --out reports/replay
python -m verification.differential --root "/builds/$version" --device cuda:0 \
  --families throughput --suite fixed --threads 1,4 --rows 1048576 --modes strict --repeat 4 --out reports/base
python -m verification.differential.performance --baseline reports/base --candidate reports/candidate --out reports/performance.json
```
