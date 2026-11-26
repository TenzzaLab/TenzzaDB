# Query-local staging for ROCm compact DISTINCT

Allocate one bounded device staging region per SQL execution and give each
scan worker its own slice. Ordinary packets reuse that slice instead of
allocating separate slab, code, and row-position buffers on the first push.
Oversized packets retain the original allocation path. Synchronization, exact
pair equality, NULL handling, and ranking are unchanged. The region is freed
with the query; it never holds reusable state for another query.

## Interleaved first-execution comparison

Baseline `242c3dd`, same planner binary for both libraries. Full ClickBench
(99,997,497 rows), gfx1100, DuckDB 1.3.0, 8 threads and 6 GB. Each sample
uses a fresh process and no warmups. Time is measured from SQL execution
through fetching Python rows. All 42 samples passed the exact oracle and
reported zero CPU fallback and no cache use. The test varies which library
runs first.

| Query | Baseline TQEX median (ms) | Candidate TQEX median (ms) | Paired DuckDB median (ms) | Candidate wins vs baseline | Candidate wins vs DuckDB |
|---|---:|---:|---:|---:|---:|
| Q11 | 121.00 | 117.56 | 111.95 | 7/9 | 1/9 |
| Q12 | 127.85 | 125.81 | 120.82 | 7/9 | 3/9 |
| Q14 | 272.66 | 259.25 | 676.76 | 2/3 | 3/3 |

Q11 and Q12 improved over the prior implementation but did not reach
repeatable CPU parity. Q14 retained its existing lead. The ROCm compact-count
suite passed all five tests, including concurrent workers with small and
oversized DISTINCT packets, duplicate values, and all-NULL groups.

## Full target audit

An independent three-pass audit of the candidate, with query order reversed
in the second pass, passed all 33 exact-oracle and strict-execution checks.
All samples are included, including the slower Q11 and Q12 observations.

| Query | TQEX median (ms) | DuckDB median (ms) | TQEX wins |
|---|---:|---:|---:|
| Q09 | 110.40 | 394.79 | 3/3 |
| Q10 | 156.99 | 546.69 | 3/3 |
| Q11 | 134.90 | 104.65 | 0/3 |
| Q12 | 123.93 | 118.21 | 0/3 |
| Q13 | 233.20 | 340.56 | 3/3 |
| Q14 | 252.18 | 631.47 | 3/3 |
| Q17 | 400.87 | 784.83 | 3/3 |
| Q18 | 380.45 | 612.99 | 3/3 |
| Q19 | 613.26 | 1392.50 | 3/3 |
| Q22 | 508.54 | 456.51 | 0/3 |
| Q24 | 110.02 | 97.54 | 0/3 |

SHA-256 (planner, baseline HIP library, candidate HIP library):

```text
d263d7be2bf456820b45a1bcdb55df953f16383c5af8e97f055f006c4591233c
529f8e0ffe069aeba8d2f033a887a0adb9808d14105333299847324ae83959b1
10009ab10bc738e71b779e63200860431bed6f2d1d701d58b163688d0dc6e0b7
```
