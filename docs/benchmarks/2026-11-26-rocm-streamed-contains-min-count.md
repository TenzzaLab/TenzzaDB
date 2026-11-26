# Streaming exact substring filters for small MIN/COUNT windows

For a supported binary VARCHAR `MIN` and `COUNT(*)` window, keep the
group-key comparison in storage and move a verified DuckDB built-in
literal `contains` predicate on the MIN input to the GPU. Scan workers
pack bounded batches and reuse their device buffers during the query.
The kernel tests full byte equality at each possible match position and
rejects SQL NULL. Only matches enter the existing GPU grouping, exact
lexicographic MIN, and ranking stage. There is no persisted state or
preparatory scan in the timed protocol. Oversized batches or output,
unavailable symbols, and unsupported shapes retain the original path.

## Strict first execution

Baseline `c34ea05`. Full ClickBench 99,997,497 rows on AMD gfx1100;
DuckDB 1.3.0 CPU with 8 threads and 6 GB. Each sample is a fresh process,
zero warmups, timing SQL through complete Python rows, including scan,
packing, transfer, filtering and aggregation. Timed samples exclude
diagnostic flags and alternate the baseline/candidate order.

| Query | Prior TQEX median (ms) | Candidate TQEX median (ms) | Candidate-paired DuckDB median (ms) | Wins vs prior TQEX | Wins vs DuckDB |
|---|---:|---:|---:|---:|---:|
| Q22 | 487.99 | 438.37 | 469.21 | 9/9 | 9/9 |

Latency fell 10.2% versus the prior TQEX build. All 18 samples matched
the exact SQL oracle, with zero CPU fallback, DuckDB physical children,
or execution-cache reuse. An isolated diagnostic on the prototype
confirmed that 1,038 rows reached the small-window aggregation. Seven
grouped storage-predicate tests passed, including exact binary matching,
case sensitivity, embedded NUL, SQL NULL, offsets, no matches, and a
dense match set that exceeds the small-window limit.

SHA-256 (baseline planner, baseline HIP, candidate planner, candidate HIP):

```text
1cfd5a0b60a12191de5d9de1af9cce16992aef891f8f58aaa454c42e94c94319
10009ab10bc738e71b779e63200860431bed6f2d1d701d58b163688d0dc6e0b7
f5aea5344880ed6582da27a9642254d0b2f8c893c80c380affc113f062a450db
c5a67610b4231a4a81d68cabcafb6473e9cfd0856d2614f50d370939ba57b354
```
