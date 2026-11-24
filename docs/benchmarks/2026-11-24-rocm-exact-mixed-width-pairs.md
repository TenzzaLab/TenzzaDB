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

## Follow-up: bulk integer conversion at scan handoff

Baseline `37f9785`. A diagnostic build on Q33 spent 532/534 ms appending
scan chunks and 1693/1687 ms flushing 24 morsels; 863/862 ms of the flush
was composite encoding. These two instrumented runs are not timing samples.
For an identity selection with no validity mask and more than one DuckDB
standard vector, append converted integers into the reserved tail in a single
range insertion. The signed/unsigned conversion semantics are unchanged.
Short, selected and nullable inputs keep the existing loop. There is no
query inspection, preliminary scan, dictionary, or change to group identity.

Same full-scale, strict first-execution protocol as above. Only the planner
extension changed. Times below are milliseconds, chronological within each
arm. Q33 used ABBA/BAAB and Q32 BAAB/ABBA (A = baseline).

| SQL / arm | Native samples | Native median | DuckDB median | Wins vs DuckDB |
|:--|:--|--:|--:|--:|
| Q33 base | 2319.86, 2385.19, 2398.12, 2386.56 | 2385.87 | 2038.98 | 0/4 |
| Q33 bulk | 1992.35, 1992.75, 2045.08, 2004.14 | 1998.44 | 2009.86 | 2/4 |
| Q32 base | 1731.93, 1714.91, 1880.61, 1793.88 | 1762.91 | 343.25 | 0/4 |
| Q32 bulk | 1828.56, 1811.37, 1778.58, 1722.12 | 1794.98 | 353.11 | 0/4 |

Q33 latency fell 16.2%; every candidate was faster than every baseline,
but only half beat the paired DuckDB run. Q32's median was 1.8% slower with
overlapping samples, not a Q32 improvement. An earlier unrestricted range
insertion was not retained: Q33 2372.70 -> 2024.86 ms, Q32 1729.47 ->
1780.96 ms (six samples per arm). All 40 samples across the two experiments
passed the bounded composite-group Top-N oracle, with native execution,
zero CPU fallbacks, and cache/graph policies off and counters zero.

Fixed native library SHA-256: `7cb7f9bb454e1cfaa0985ff5b626638eb1917ebe15343ca16d39cb245cc16f4e`.
Baseline planner `301066e5554696c3f6be7da21e89a63dea6ca02d256bf04464ec7381fbf8d764`;
retained planner `1d9ff7a8aa70f5d00225e958bdf35378061c708d8e855157a9ed88ddc8913fc5`.
For reproduction, alternate `TQEX_DUCKDB_EXTENSION` with the same native
library and invoke the strict benchmark separately for each sample. The
standalone `duckdb_extension/test/host_column_widen_test.cpp` fixture checks
all six conversions, including extrema, conversion across a whole coalesced
vector, and a following non-identity selection with a repeated row and NULL.
It returned zero against the benchmark's DuckDB 1.3.0 runtime.
