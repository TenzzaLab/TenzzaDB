# Full-table first SQL: SMALLINT group counts

Q8 improved from **393.97 to 46.96 ms** (8.39x), but paired DuckDB took
**6.26 ms** and won all three pairs. This is not a leaderboard submission.

| Run | Old TQEX / DuckDB (ms) | New TQEX / DuckDB (ms) |
| --- | --- | --- |
| 1 | 385.42 / 5.16 | 46.47 / 5.84 |
| 2 | 402.82 / 5.71 | 47.81 / 6.26 |
| 3 | 393.97 / 6.81 | 46.96 / 6.52 |

The diagnostic plan had one SMALLINT scan column, storage-owned filtering,
and no residual filter program. The modified extension widens signed input
values for the existing exact GPU integer-count API and limits hash storage
according to the key width. SQL without LIMIT must return the whole result:
the executor requests one extra candidate and discards the partial counts
if the result would exceed the 1024-row output window. NULL remains distinct
from zero. No predicate removed, dictionary built, state shared between SQLs,
or query ID inspected. The old full-domain planning restrictions remain:
the existing unbounded ordered grouping lowerer requires a recognized
zero-based compression domain. This does not enable previously rejected SQL.

Same [full database and protocol](2026-11-20-clickbench-rocm-numeric-count.md):
99,997,497 rows, gfx1100, ROCm 7.2.1, DuckDB 1.3.0, eight threads and 6 GB
DuckDB memory. Control `8acda2a`, identical backend in both arms. New
incrementally linked extension SHA-256 `17356ecc820e5fc896b07d1352ae8eb95e6f2e53e61d084585a885af0589198c`.
Order A/B/B/A/A/B, one original SQL per new process, zero warmups, one run,
`--strict-first-execution --require-native --threshold 1`. Includes scan and
return to Python; the oracle can warm the filesystem. No tracing or build
during timing. All six results returned the exact 18 reference rows. No
DuckDB physical children, CPU fallback, reported cache reuse or graph replay.

Regression tests covered the supported narrow unbounded SQL, signed values,
NULL and zero, bounded wider SMALLINT inputs with tied counts, and existing
BIGINT windows and native rescan. Wider unbounded SMALLINT fixtures with 1024
or 1025 groups were rejected by the existing planner before execution; those
are not evidence of exercising the unbounded retry branch. Single-run checks:
Q2 42.18 / 4.96 ms (still slower); Q16 82.81 / 324.02 ms (still faster).
[Per-process checks and timings](2026-11-20-clickbench-rocm-smallint-count.json).
