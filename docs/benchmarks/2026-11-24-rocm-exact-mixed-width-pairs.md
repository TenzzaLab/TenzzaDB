# Exact mixed-width integer group keys on ROCm

Full ClickBench strict first SQL execution against `da6d4d0`, 99,997,497
rows on one gfx1100 host. Median Q33 went from 5981.37 to 3185.60 ms
(-46.7%), Q32 from 2153.90 to 1790.17 ms (-16.9%). Neither beats DuckDB.

For an INT64/INT32 pair in either order, the wide component is one exact
word; the narrow component multiplied by four plus the two validity bits is
another. Both inputs are already widened and canonicalized to zero for NULL.
This is injective even at signed extrema and does not depend on observed
ranges. Local grouping compares the two words; on each sorted run, a HIP
kernel uses a lexicographic lower bound and checks both words before
returning the previously assigned group ID. Discovery order and aggregate
updates do not change. No changes to CPU, packed ranges, truncated fingerprint
tests, query text, data preparation, or cross-query caches.

Only the native shared library was changed. Three samples per build per SQL,
one fresh process per sample in the order below, 0 warmups, 8 CPU cores,
DuckDB 1.3.0, 6 GB limit. Times are milliseconds from SQL to Python rows.

| Order | Library | Q32 native | Q32 DuckDB | Q33 native | Q33 DuckDB |
|---:|:---|---:|---:|---:|---:|
| 1 | base | 2073.35 | 345.21 | 5952.38 | 1997.01 |
| 2 | candidate | 1816.08 | 346.63 | 3185.60 | 2062.70 |
| 3 | candidate | 1790.17 | 343.40 | 3234.95 | 2158.83 |
| 4 | base | 2153.90 | 349.63 | 6011.40 | 2077.31 |
| 5 | base | 2322.95 | 345.81 | 5981.37 | 1996.96 |
| 6 | candidate | 1756.94 | 351.85 | 3020.60 | 1984.52 |

All twelve runs passed the bounded composite-group Top-N oracle, with no
cache evidence or CPU fallback. Ties on the final ordering key are not
required to have a deterministic output order. All twelve failed the speed
gate. For reproduction use the strict benchmark command in the raw-string
DISTINCT report dated 2026-11-24 with `--queries 32` or `--queries 33`, a
fixed planner and the appropriate `TQEX_LIBTORCH_LIBRARY` per run.

`python -m unittest test_workloads.TPCH.test_libtorch_composite_group_key_c_api`
on the candidate: 61 passed, two skipped. The mixed-width regression checks
CPU/GPU dense-key order and per-group counts for both key orders, extrema,
NULL/zero, repeated wide keys, filtering and multiple runs.

## Follow-up: preserve sorted runs

Against `d7f4b88`, keep the first row of each local exact pair from the
stable sort. Assign dense IDs in discovery order as before, but publish
the new entries in the already available lexicographic order. Merge sorted
runs on device with rocPRIM, carrying the dense ID as payload. Use the
existing sort fallback outside the supported size or scratch bound. All
index state is built during the current query.

Same strict first-execution protocol and interleaved order, milliseconds:

| Library | Q32 native | Q32 DuckDB | Q33 native | Q33 DuckDB |
|:---|---:|---:|---:|---:|
| base | 1793.15 | 340.69 | 3150.06 | 1978.04 |
| candidate | 1945.41 | 355.33 | 2427.78 | 2050.76 |
| candidate | 1697.41 | 358.47 | 2416.57 | 2016.09 |
| base | 1816.64 | 345.61 | 3023.43 | 2035.91 |
| base | 1938.81 | 345.98 | 3041.39 | 2027.50 |
| candidate | 1744.30 | 349.79 | 2440.89 | 2023.80 |

Q33: 3041.39 -> 2427.78 ms (-20.2%), still 404 ms above DuckDB.
Q32: 1816.64 -> 1744.30 ms (-4.0%), with overlapping samples; no
repeatable Q32 speedup claimed for this change. All twelve passed the
bounded Top-N oracle, with zero cache evidence and no CPU fallback.
Composite key suite: 62 passed, two skipped, including a nine-batch shuffled
key regression comparing the complete dense-key order and counts to CPU.
