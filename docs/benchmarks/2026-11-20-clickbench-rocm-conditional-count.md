# ROCm: exact conditional string group counts

Q40 previously paid for intermediate scalar/string transforms and dense group
encoding after storage filtering. The new path packs the surviving rows'
signed integer keys, validity bits and two input strings in scan workers.
A HIP kernel evaluates the supported CASE expression, and the GPU hash table
compares entire normalized keys and updates counts. Only winning keys are
decoded. The planner removes a duplicate native comparison only when the
actual scan owns the same exact signed-integer/date predicate. Other filters
remain in force. Admission checks the lowered plan, never the query ID or SQL
text. No dictionary build, prepared answers or state from previous SQL.

## Same-host strict first execution

Rebuilt both arms on a fresh gfx1100 instance with ROCm 7.2.1, ROCm PyTorch
2.9.1 and DuckDB 1.3.0. Baseline: `86c3731`. Use the HIP build flags in the
[build notes](2026-11-18-clickbench-rocm-first-execution.md), including the
loadable planner extension. Pin both the extension and backend for each arm.
The read-only database uses the official DuckDB hits schema, with the original
Parquet shards inserted in ascending order. Each arm uses the same file.
Eight CPU threads, 6 GB DuckDB limit. Each run is a fresh process with
`--device cuda:0 --native-mode tqex-gpu --queries 40 --require-native
--warmups 0 --runs 1 --strict-first-execution --threshold 1`. No trace in
timed samples. Includes scan and returning Python rows; not cold filesystem
latency. Run order: old, new, new, old, old, new.

| Input | Old TQEX (ms) | New TQEX (ms) | DuckDB paired with new (ms) |
| --- | --- | --- | --- |
| 10M | 2034.65, 1427.96, 1477.29 | 161.34, 165.46, 160.89 | 38.79, 43.06, 50.54 |
| 18M | 1323.33, 1421.11, 1319.20 | 127.36, 127.66, 125.03 | 38.93, 41.07, 48.61 |

10M medians: 1477.29 to 161.34 ms (9.16x). The independent SQL oracle
accepted each 10-row bounded result. Zero DuckDB physical children, CPU
fallbacks, reported cache hits or graph replays. **No speed gate passed.**
The separately traced run reported `complete rows_read=600288 key=conditional`.
18M medians: 1323.33 to 127.36 ms (10.39x), with the same oracle and residency
checks. The 18M run crosses the threshold for owned GPU keys but its extra
eight shards do not add any surviving rows for this query: the traced scan
also returned 600,288 rows. This is not a scaling result for more selected rows.
The new backend allocates its arena directly through HIP: Torch allocator
numbers do not measure total device memory. No 100M or leaderboard claim.

## Regression coverage

GPU SQL tests compare complete group sets (including NULL, empty and embedded
NUL strings), reordered keys, date boundaries, residual OR and empty outputs
against DuckDB. Shared key normalization is independently checked against
SQLite. The HIP C API rejects invalid conditional key extents and indices;
existing exact collision, budget retry, mixed pair and minute-key tests also
passed on this instance.

## Materialize only the requested OFFSET window

Q40 ranks 1,010 groups but returns only ranks 1,001 through 1,010. With the
optional compact-window API the backend still counts all groups and applies
the same ranking and tie comparison, but only copies and decodes the requested
keys. Older libraries retain the full-prefix materialization behavior. The
change applies to compact counts with offsets, not to a particular SQL.
Same protocol and run order; the control is the direct-count build `73698ac`.

| Input | Direct count control (ms) | With window readback (ms) | Paired DuckDB (ms) |
| --- | --- | --- | --- |
| 10M | 169.75, 162.02, 166.36 | 102.11, 103.76, 102.18 | 38.46, 40.03, 33.51 |
| 18M | 128.41, 127.75, 125.20 | 104.99, 104.11, 102.02 | 39.16, 40.56, 40.83 |

Window readback alone reduced median latency by 38.6% at 10M and 18.5% at
18M. All twelve results passed the bounded SQL oracle, none used DuckDB
physical children or CPU fallback, and none beat DuckDB. Both scales were
tested on the same instance as the direct-count experiment above.

## First-execution device check

A separate monotonic-clock trace located a further startup cost in backend
preparation: about 4 ms to open the shared library and, in one traced 10M
process, 29.1 ms between entry to the string CASE availability check and the
next health check. The former created an INT32 tensor containing one on the
requested device and reduced that single value before reading it. The new
check still fills on the device and synchronously reads the value, but checks
it directly against one. The ABI, device-error reporting, and actual query
operators are unchanged. No code or allocation moved outside the timed SQL.

Same protocol as above, same released extension in both arms. Old backend is
from `f114a69`; new backend changes only the string CASE availability check.
Uninstrumented old/new/new/old/old/new, one fresh process per sample:

| Input | Old TQEX (ms) | New TQEX (ms) | Paired DuckDB for new (ms) |
| --- | --- | --- | --- |
| 10M | 101.04, 100.60, 104.10 | 80.78, 80.62, 84.31 | 43.03, 36.27, 40.42 |
| 18M | 103.19, 102.73, 104.14 | 83.95, 84.58, 88.47 | 38.50, 38.74, 50.77 |

Median reduction: 20.1% at 10M and 18.0% at 18M. All twelve results passed
the independent bounded SQL oracle, with zero DuckDB physical children and
CPU fallbacks. None passed the speed gate. The string CASE C API suite
passed on gfx1100 (9 tests, 3 subtests), including explicit GPU availability
and rejection of an out-of-range GPU index; both grouped SQL tests also passed.

## Use the submitting thread's HIP stream

Compact count pushes are synchronous at the packet boundary, including the
error path. Use `hipStreamPerThread` on the thread executing the push rather
than creating and destroying up to eight private HIP streams per SQL. The
table, counters and key bytes still belong exclusively to this execution.
Table sizing and exact comparisons are unchanged. In a separate create/destroy
probe, reducing the row bound from 10M to 1M reduced the slot array from 384
to 48 MiB but saved only about 3 ms. No capacity change was adopted.

Old = `ea10fcd`. Same fresh-process protocol, hardware, data, and extension
as above. Q40 run order was old/new/new/old/old/new at each size:

| Rows | Old TQEX (ms) | New TQEX (ms) | Paired DuckDB for new (ms) |
| --- | --- | --- | --- |
| 10M | 81.96, 80.21, 80.62 | 71.95, 74.81, 73.22 | 32.84, 38.87, 40.25 |
| 18M | 81.58, 89.13, 87.02 | 78.45, 79.68, 73.70 | 41.69, 39.55, 36.59 |

Medians fell 9.2% and 9.8%; no Q40 run beat DuckDB. Q34/Q35 also use the
changed backend, so each ran in old/new/new/old order at both sizes:

| Rows | Query | Old TQEX (ms) | New TQEX (ms) | Paired DuckDB for new (ms) |
| --- | --- | --- | --- | --- |
| 10M | Q34 | 120.96, 123.28 | 115.62, 113.51 | 144.21, 142.54 |
| 18M | Q34 | 166.01, 165.26 | 158.11, 160.85 | 203.36, 206.66 |
| 10M | Q35 | 123.44, 127.84 | 115.12, 116.69 | 166.15, 161.73 |
| 18M | Q35 | 167.92, 168.71 | 162.52, 161.22 | 241.34, 242.01 |

All 28 measurements passed the result oracle. Eight targeted GPU tests
passed, including concurrent producers, owned keys, budget retry, minute
and conditional keys, and exact output windows.
