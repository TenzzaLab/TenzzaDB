# Exact adjacent run folding for compact DISTINCT

For the compact filtered `COUNT(DISTINCT)` path, each scan worker probes
256 already-loaded rows before enabling adjacent run folding. The probe
requires at least half the rows to be duplicates. Workers that do not
meet that threshold pack the original rows. If the observed saving drops
below one quarter after 4,096 rows, they switch to the original encoder.

For an adjacent run, packing verifies complete equality of the group
string bytes, optional integer key, DISTINCT input and validity flags,
and keeps the smallest rowid for tie handling. A NULL-only group still
has a representative. The GPU performs final exact deduplication across
chunks and workers. The probe reads no data outside the normal scan;
there is no prescan, dictionary build or cross-query state.

## Strict first execution

Baseline `90f46d5`. Full ClickBench (99,997,497 rows), AMD gfx1100,
DuckDB 1.3.0, 8 threads and 6 GB. Nine interleaved pairs per query, fresh
process for every sample, zero warmups, SQL through Python result rows.

| Query | Prior TQEX median (ms) | Candidate TQEX median (ms) | Candidate-paired DuckDB median (ms) | Wins vs prior TQEX | Wins vs DuckDB |
|---|---:|---:|---:|---:|---:|
| Q11 | 110.87 | 102.47 | 106.03 | 9/9 | 9/9 |
| Q12 | 115.54 | 106.43 | 115.78 | 9/9 | 9/9 |
| Q14 | 243.79 | 243.75 | 571.96 | 5/9 | 9/9 |

All 54 samples passed the exact oracle with zero CPU fallback, DuckDB
physical children and execution-cache reuse. Nine storage predicate
regressions passed, including long binary keys with embedded NULs, NULL
integer keys and DISTINCT values, and high- and low-repetition inputs.
Earlier versions without the short admission probe slowed Q14; those
versions are not included.

SHA-256 (baseline extension, candidate extension, common HIP library):

```text
1721ac88d17974dc8f8b10139d267daf5a47cab326b0761a4ef9f760e667594f
f67221fc2275e2eedda381b3272bc9f00adf9a84d4cd3df9b97e13c4d37f6cd7
c5a67610b4231a4a81d68cabcafb6473e9cfd0856d2614f50d370939ba57b354
```
