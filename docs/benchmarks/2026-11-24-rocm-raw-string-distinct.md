# ROCm exact raw VARCHAR DISTINCT: full ClickBench Q6

Against `76cc21279068316c35091234e02e6a9329411600`, the median TQEX time
falls from 5347.00 to 3326.57 ms (37.8%, 1.61x). **Still slower than DuckDB**:
the CPU median for the candidate runs was 368.45 ms. No other query is scored here.

| Order | Native library | TQEX ms | DuckDB ms |
|---:|:---|---:|---:|
| 1 | baseline | 5347.00 | 370.34 |
| 2 | candidate | 3412.38 | 368.15 |
| 3 | candidate | 3257.01 | 368.45 |
| 4 | baseline | 5330.53 | 364.79 |
| 5 | baseline | 5396.70 | 371.58 |
| 6 | candidate | 3326.57 | 401.33 |

## What changed

Raw string distinct now uses the existing ROCm kernels to hash complete strings,
find one representative per byte-equal value, and pack the surviving strings.
This avoids per-byte 64-bit intermediate arrays and, on successful bounded
hash probes, three stable sorts per run. The same operation deduplicates merged
runs. When every row is selected, reuse the input byte and offset tensors instead
of gathering an identical copy. A primary collision between unequal strings,
probe exhaustion, or a run exceeding the table row bound uses the existing
sort-based path for the entire run. NULL/selection filtering remains upstream.
No SQL-specific dispatch, prepared dictionary, or state surviving the query.

## Verification and reproduction

One gfx1100 host, one read-only 99,997,497-row database, DuckDB 1.3.0, at most
8 CPU cores, 6 GB DuckDB limit. Only the native shared library was switched;
the planner extension was identical. Every sample starts a fresh process, zero
warmups, one run, first SQL through Python result rows. This does not claim
the OS file cache was cold. All six exact-result oracles passed with native
execution, no CPU fallback, dictionary/page/graph policies off and zero cache
evidence. The speed gate correctly reports FAIL on all six.

With both builds available, set `TQEX_LIBTORCH_LIBRARY` to the respective library,
`TQEX_DUCKDB_EXTENSION` to the common extension, `PYTHONPATH` to the source tree,
`DB` to the full database and `TQEX_BENCHMARK_MEMORY_LIMIT=6GB`. For each row above run:

```sh
python -c 'import ctypes, duckdb.duckdb as lib, runpy; ctypes.CDLL(lib.__file__, mode=ctypes.RTLD_GLOBAL); runpy.run_module("test_workloads.TPCH.benchmark_native_vs_duckdb", run_name="__main__")' \
  --database "$DB" --queries 6 --device cuda:0 --native-mode tqex-gpu --require-native \
  --strict-first-execution --warmups 0 --runs 1 --threshold 1 --results-json "$SAMPLE.json"
```

The 17 tests in `test_workloads.TPCH.test_libtorch_string_distinct_c_api`
passed against the actual candidate shared library, including constructed
equal-primary/non-equal-byte keys, empty input, NULL-only input, empty string,
embedded NUL, UTF-8, cross-batch duplicates, selection and dictionary paths.
