# Exact unordered pair counts with a bounded group set

For a direct, unfiltered BIGINT and binary VARCHAR `GROUP BY` with only
`COUNT(*)`, no ordering or HAVING, zero offset and a limit of at most 16,
read one vector in the query snapshot. If it contains K distinct pairs,
freeze those keys. Scan the full snapshot with an integer membership
predicate in storage before materializing the string column. Compare the
complete nullable pairs before sending matching rows to the existing ROCm
compact counter. The GPU counts every matching row; the seed vector is
not counted separately. Unordered SQL permits any K distinct groups, but
their counts must be exact. If the seed is insufficient or the small
counter exceeds its resource budget, use the ordinary compact path.

## Strict first execution

Baseline `aefdff0`; both arms use the same HIP library. ClickBench full
99,997,497 rows, AMD gfx1100, DuckDB 1.3.0 CPU with 8 threads and a 6 GB
memory limit. Each sample is a fresh process, zero warmups, measuring SQL
through Python result tuples. No instrumentation in the timed samples.

| Query | Prior TQEX median (ms) | Candidate TQEX median (ms) | Candidate-paired DuckDB median (ms) | Wins vs prior TQEX | Wins vs DuckDB |
|---|---:|---:|---:|---:|---:|
| Q18 | 379.01 | 60.67 | 597.73 | 6/6 | 6/6 |

All 12 timed samples passed the exact unordered grouped-result oracle and
the native-only checks: zero DuckDB physical children, CPU fallbacks and
cache reuse. Latency fell 84.0%, with a 9.85x speedup against the paired
CPU median. A separate diagnostic confirmed that 44 rows reached the GPU
counter; the numeric predicate still covers the full snapshot. The group
set is selected within the timed execution and is not retained or reused.

The three ROCm compact-pair regressions cover NULL and embedded-NUL keys,
integer extrema, duplicate seed keys, insufficient groups, overflow of
the small counter, offsets, and exact counts including rows beyond the seed.

SHA-256 (baseline extension, candidate extension, common HIP library):

```text
3d04e2755de8a3ecfea460084afa0bae6c83d2a352bce6daceea5c20d19d4b2f
67c60772612cd53a87dcdf7df61427865dacb7aab0d40fec51175bdea39e2bcb
10009ab10bc738e71b779e63200860431bed6f2d1d701d58b163688d0dc6e0b7
```
