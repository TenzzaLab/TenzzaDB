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
