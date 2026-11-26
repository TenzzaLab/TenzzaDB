# Bounded SIMD tail for late-fetch substring filters

The existing AVX2 storage matcher now uses a 16-byte check to cover short
strings and the tail of the 32-byte loop. Loads stay inside the string,
overlapping positions already checked are masked out, and each candidate
still requires full byte equality. Fewer than 16 remaining positions use
the existing scalar matcher if they cannot be covered by the bounded load.
The scan, GPU Top-N, and rowid fetch use the same paths as before.

## Strict first execution

Baseline `fd690f0`. Full ClickBench (99,997,497 rows), AMD gfx1100 and
EPYC 9334, DuckDB 1.3.0, 8 threads and 6 GB. Same host and data, one new
process per sample, zero warmups, SQL through full Python result rows.
Nine interleaved pairs with the order alternating. The candidate binary
contains only the substring-tail change, not the DISTINCT experiment.

| Query | Prior TQEX median (ms) | Candidate TQEX median (ms) | Candidate-paired DuckDB median (ms) | Wins vs prior TQEX | Wins vs DuckDB |
|---|---:|---:|---:|---:|---:|
| Q24 | 102.07 | 100.03 | 96.32 | 8/9 | 2/9 |

All 18 samples passed the exact oracle, with no DuckDB physical children,
CPU fallback, or execution-cache reuse. The late-fetch regression passed
for scalar and SIMD tails, embedded NULs, end-of-string matches, ASC and
DESC, ties, OFFSET, and empty results. This saves about 2 ms against the
previous TQEX build; it does not establish parity with DuckDB.

SHA-256 (baseline extension, candidate extension, common HIP library):

```text
f5aea5344880ed6582da27a9642254d0b2f8c893c80c380affc113f062a450db
1721ac88d17974dc8f8b10139d267daf5a47cab326b0761a4ef9f760e667594f
c5a67610b4231a4a81d68cabcafb6473e9cfd0856d2614f50d370939ba57b354
```
