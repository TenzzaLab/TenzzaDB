# Exact SIMD substring matching for late-fetch Top-N

On Linux x86-64 with AVX2, late-fetch Top-N accelerates copied storage
predicates bound to DuckDB's bytewise `contains` with a literal needle.
Compare the first and last bytes at 32 possible positions, then compare all
bytes before accepting a match. DuckDB's expression executor handles NULLs;
its scalar matcher handles the tail. Other functions, collations, platforms,
and non-late-fetch plans are unchanged. No predicate results are retained.

## Strict first execution

99,997,497 ClickBench rows, AMD gfx1100 and EPYC 9334, DuckDB 1.3.0,
8 threads, 6 GB. Same instance and data as `f7d8e6a`, with the same HIP
library. One fresh process per sample, zero warmups, SQL through Python
result rows, no diagnostics enabled during timing.

| Query | Baseline TQEX median (ms) | Candidate TQEX median (ms) | Candidate-paired DuckDB median (ms) | Candidate wins vs baseline | Candidate wins vs DuckDB |
|---|---:|---:|---:|---:|---:|
| Q24 | 112.89 | 106.50 | 102.01 | 8/9 | 0/9 |

All 18 samples passed the exact oracle, with no native physical children,
CPU fallback, or cache use. The 356.29 ms baseline observation remains in
the reported samples. Without that pair, the candidate wins seven of eight
pairs. The change reduces latency but does not establish CPU parity.

The trace confirmed AVX2 admission. The late-fetch regression passed for ASC
and DESC, ties, OFFSET, empty results, embedded NULs, and matches spanning
SIMD block boundaries.

All 11 target queries also passed the strict correctness check. That sweep
did not reproduce the prior Q13 and Q18 speedups over DuckDB. Both queries
also ran slower than DuckDB on `f7d8e6a` in two additional interleaved pairs
each, with the candidate faster than the baseline in all four pairs. Those
samples are not used to claim improvements to either query.

SHA-256 (baseline extension, candidate extension, common HIP library):

```text
d263d7be2bf456820b45a1bcdb55df953f16383c5af8e97f055f006c4591233c
3d04e2755de8a3ecfea460084afa0bae6c83d2a352bce6daceea5c20d19d4b2f
10009ab10bc738e71b779e63200860431bed6f2d1d701d58b163688d0dc6e0b7
```
