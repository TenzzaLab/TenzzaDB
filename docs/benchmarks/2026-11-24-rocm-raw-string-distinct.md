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

## Follow-up: fold a repeated input before packing

For a direct, unfiltered, single raw VARCHAR DISTINCT, the serial scanner
can discard duplicate copies of the first value in each DuckDB vector. Three
probes decide whether to attempt folding; an exact validity and string
comparison decides each removal. Keep the first row, including when it is NULL.
The surviving rows still go through the same GPU DISTINCT, including cross-vector
merges. No preprocessing, row counts, dictionary or aggregate result is reused.
Do not apply this to filters, transformed inputs, multiple aggregates, or cache
builds/replays. This optimization only targets chunks with repeated values.

Relative to `412d27c`, same database and protocol as above; switch **only the
planner extension** and hold the native library fixed. Scan and append timings
below are existing serial-path counters; they do not isolate PCIe transfer.

| Order | Extension | TQEX ms | DuckDB ms |
|---:|:---|---:|---:|
| 1 | baseline | 3315.44 | 380.49 |
| 2 | candidate | 2440.64 | 370.72 |
| 3 | candidate | 2438.19 | 372.33 |
| 4 | baseline | 3358.17 | 371.37 |
| 5 | baseline | 3285.11 | 375.08 |
| 6 | candidate | 2507.06 | 374.60 |

Median 3315.44 -> 2440.64 ms (-26.4%); scan 660.79 -> 665.43 ms;
append 1144.82 -> 558.06 ms (includes folding). All six strict-first-execution
oracles passed, without cache evidence or CPU fallback. Q6 still loses to
DuckDB (candidate CPU median 372.33 ms). No new score for other queries.
`python -m unittest test_workloads.TPCH.test_native_raw_string_distinct_fold`
checks the built extension against DuckDB on a skewed mixed column including
embedded NUL and common prefixes, multiple aggregates, filtered input, all
NULL, all unique, and empty input. Set both artifact environment variables as above.

## Follow-up: overlap the folded scan with the GPU consumer

On large native table scans (at least 4 Mi rows), the same direct raw DISTINCT
shape can now use independent DuckDB local scan states. Workers fold each
vector and copy the surviving strings into owned chunks before the scan
buffer can be reused. A bounded queue feeds one caller doing morsel packing
and exact GPU aggregation. With eight configured threads at most seven scan
producers are used. This is overlap, not fewer input partitions or a dictionary.

Against `c227582`, switch only planner extensions; same strict protocol:

| Order | Extension | TQEX ms | DuckDB ms |
|---:|:---|---:|---:|
| 1 | baseline | 2418.19 | 372.04 |
| 2 | candidate | 1851.35 | 368.54 |
| 3 | candidate | 1755.10 | 359.12 |
| 4 | baseline | 2417.37 | 369.65 |
| 5 | baseline | 2418.79 | 369.41 |
| 6 | candidate | 1795.33 | 361.97 |

Q6 median 2418.19 -> 1795.33 ms (-25.8%). All exact oracles passed; none
of the runs won the DuckDB speed gate. The parallel path does not separately
time scan/append, so its zero counters are not evidence of zero transfer or
packing cost. The SQL regression suite also checks two 4,200,001-row cases
with long, embedded-NUL keys recurring across many partitions. One input is
highly skewed; the other has dispersed keys with few local repeats.

Priority-query regression check on this candidate (three fresh processes per
query in rotated order, same strict settings, ratios of medians):

| Query | TQEX median ms | DuckDB median ms | DuckDB/TQEX | Wins |
|---|---:|---:|---:|---:|
| Q29 | 3664.84 | 9670.26 | 2.639x | 3/3 |
| Q34 | 1292.35 | 1996.06 | 1.545x | 3/3 |
| Q35 | 1276.57 | 2205.23 | 1.727x | 3/3 |

All nine passed the oracle with zero cache evidence and no CPU fallback.
These queries do not use the new single-DISTINCT path: their wins confirm
existing performance and are not additional speedups attributed to this patch.

## Follow-up: membership-only GPU hash table

Two diagnostic runs of `2a49205` spent 958/1087 ms in 12 batch flushes
and another 162/165 ms in final DISTINCT. Workers handed off 48,891 chunks
containing 22,596,441 rows after folding. The flush timer includes upload and
native updates; it is not a GPU-only measurement. One merge trace showed a
6.40M-row final input, beyond the old 4 Mi-row representative-table bound.
A separate candidate changing only the CPU fold sample was rejected: 1824.86
vs 1757.18 ms medians (three trials each). That change is not included.

For raw DISTINCT only, mark the successful inserter of each exact value with
one Boolean. This operator does not need the earliest input position. Slots
refer to immutable input rows; length and full bytes decide equality. A
different value with the same hash continues probing. Up to 8 Mi rows use a
table of at most 64 MiB plus at most 8 MiB for the winner mask. If any row
exhausts 128 probes or the row bound is exceeded, ignore the mask and use the
existing sort-based algorithm for the entire run. Other users of ordered
representatives retain the previous kernel.

Only the native library is switched; fixed `2a49205` planner, same strict
protocol as above, no instrumentation in either timed library:

| Order | Library | TQEX ms | DuckDB ms |
|---:|:---|---:|---:|
| 1 | baseline | 1773.86 | 373.39 |
| 2 | candidate | 1071.91 | 374.29 |
| 3 | candidate | 998.13 | 365.24 |
| 4 | baseline | 1811.25 | 365.12 |
| 5 | baseline | 1822.10 | 370.78 |
| 6 | candidate | 1001.49 | 369.26 |

Median 1811.25 -> 1001.49 ms (-44.7%); still 2.71x the paired DuckDB median.
All six exact oracles passed, with no cache evidence and zero CPU fallback.
Both test modules above passed (18 tests), including 90 distinct keys sharing
one primary hash and 193 such keys to force a full-run retry. No other SQL
performance is attributed to this change.
