# Smaller initial table for filtered compact COUNT

When an exact storage predicate filters a single binary VARCHAR group in
the owned-key compact COUNT path, first use a device memory budget just
below the existing 2 GiB threshold for the next slot tier. This uses the
16M-slot tier instead of sizing the table against the unfiltered row count.
The scan reads the same snapshot and counts every qualifying row. Key
equality, the rowid-based tie order, and the row bound are unchanged. A
budget or probe-limit retry releases the first attempt and uses the original
compact budget before considering the ordinary TQEX path.

Baseline `c33d0bb`, same gfx1100 instance, full 99,997,497 ClickBench rows,
DuckDB 1.3.0 CPU (8 threads, 6 GB), common HIP library. Each sample was one
fresh process, zero warmups, timing SQL execution through Python result
materialization. Diagnostics were excluded. Both run orders were tested.

| Query | Prior TQEX median (ms) | Candidate TQEX median (ms) | Candidate-paired DuckDB median (ms) | Wins vs prior TQEX | Wins vs DuckDB |
|---|---:|---:|---:|---:|---:|
| Q13 | 224.27 | 218.99 | 317.45 | 10/12 | 12/12 |

This is a 2.4% reduction versus the previous TQEX build, not a fix for the
cause of the earlier variable Q13 samples. Both versions beat DuckDB in
all sampled comparisons. The 24 exact oracles and strict-native checks
passed; six storage-predicate and three compact-pair tests also passed.

SHA-256 (candidate extension and common HIP library):

```text
1cfd5a0b60a12191de5d9de1af9cce16992aef891f8f58aaa454c42e94c94319
10009ab10bc738e71b779e63200860431bed6f2d1d701d58b163688d0dc6e0b7
```
