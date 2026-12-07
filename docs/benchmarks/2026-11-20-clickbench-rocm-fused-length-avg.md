# Full-table first SQL: integer-grouped UTF-8 length averages

Q28 went from 4011.54 to 607.14 ms (6.61x). Paired DuckDB median for the
new arm: 674.25 ms. All six new samples beat their own DuckDB sample, by
1.10x to 1.13x. This is one original query on the full table, not a leaderboard score.

| Sample | Old TQEX / DuckDB (ms) | New TQEX / DuckDB (ms) |
| --- | --- | --- |
| 1 | 4356.85 / 669.96 | 608.87 / 676.70 |
| 2 | 4011.54 / 670.20 | 602.23 / 673.01 |
| 3 | 3959.30 / 667.71 | 606.86 / 667.53 |
| 4 | | 629.54 / 709.99 |
| 5 | | 607.42 / 675.50 |
| 6 | | 595.77 / 665.00 |

Same gfx1100, ROCm 7.2.1, DuckDB 1.3.0, same 99,997,497-row read-only
database as the [count experiment](2026-11-20-clickbench-rocm-full-scale-count.md).
Eight CPU threads, 6 GB DuckDB. One process per original SQL, scan through
Python tuple materialization: `--device cuda:0 --native-mode tqex-gpu
--require-native --queries 28 --warmups 0 --runs 1 --strict-first-execution
--threshold 1`. A/B/B/A/A/B then three extra B processes. The oracle can warm
the filesystem. No trace or build during timed samples. Control `f776402`;
incremental HIP backend SHA-256 `75a903bef9085a3bf5aa6cfdcdb583b5e086dbf35b23b0fc8d5a6acc3f77c06c`,
extension `4934a17c1cd5f9b88683604614a42a841a83c9589fee58bbfaf45c36687fcda0` for B.

The operator recognizes an already lowered group by a signed 32-bit integer,
with a nonempty-string predicate, an average of UTF-8 character length, count,
HAVING and bounded average-ordered output. Each worker sends raw string bytes,
row ends and complete grouping keys to a query-local GPU table. One kernel
filters, counts non-continuation bytes and accumulates integer sums/counts.
NULL group keys have a separate representation. A final kernel ranks the HAVING
survivors. Nothing is keyed by QID; there is no dictionary build or cross-SQL
result, and all work is inside the timed SQL. Eight 8 MiB byte buffers per side
preserve the original 64 MiB string payload bound; row metadata, hash state and
ranking scratch are additional allocations. This is not a peak memory claim.

At most 2^27 input rows, 2^20 slots, 256 probes and 1024 qualifying groups.
Outside the supported shape, under insufficient headroom, or after exhausting a
bound, the executor retains the original native route. The fresh scan cursor
allows an exact retry; a health or data error is not accepted as a partial result.
With the old backend and new extension the correct result took 3798.47 ms.

All nine timed results matched the exact schema and 25 oracle rows; strict
cache counters, graph replays, DuckDB physical children and CPU fallback
executions stayed zero. A separate trace saw 100 qualifying groups. SQL tests
checked NULL, empty strings, embedded NUL, Unicode, signed integer extremes,
HAVING, OFFSET, empty output and a rescan on 1025 qualifying groups. The two
existing compact-pair tests also passed. Separate single-pair checks, TQEX /
DuckDB: Q29 3545.90 / 9516.68 ms; Q34 1548.17 / 2079.57 ms; Q35 1328.60 /
2062.85 ms. These are not before/after measurements for those queries.

[Per-process validation and timings](2026-11-20-clickbench-rocm-fused-length-avg.json).
